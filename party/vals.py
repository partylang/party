"""Small shared pieces of the lowering stage."""
import ast
import copy
import collections
import os

from .nodes import Match, MatchAs, MatchStar
from .typesys import INT, CompileError, mangle

# Object layout, see rt.py.
LEN, ITEMS, FIELDS, MESSAGE, C_SLOTS = 16, 32, 32, 40, 48
# A generator: [count][9][state][body][resume point][mode][passed in][drop][result][parameters and kept values ...]
G_STATE, G_BODY, G_PC, G_MODE, G_SENT, G_DROP, G_RESULT, G_FRAME = 16, 24, 32, 40, 48, 56, 64, 72


class Val:
    """The result of an expression: a register, its type, and who owns it."""
    __slots__ = ("reg", "type", "owned", "const")

    def __init__(self, reg, type, owned=False, const=None):
        self.reg, self.type, self.owned, self.const = reg, type, owned, const


class FuncInfo:
    """One compiled function: a runtime function, or a user function for one
    combination of argument types."""

    def __init__(self, node, params, ret, symbol, rt=False, cls=None):
        self.node, self.name, self.params, self.ret = node, node.name, params, ret
        self.symbol, self.rt, self.cls = symbol, rt, cls
        self.module = None
        self.tmpl = None
        self.gen = False            # a generator function: calling it makes a generator, `ret` is its GenT
        self.state = "new"


class Template:
    """A user function or method as written. It is compiled once per
    combination of argument types it is called with."""

    def __init__(self, node, params, ret, defaults, cls=None):
        self.node, self.name = node, node.name
        self.params = params        # [(name, annotated type or None)]
        self.ret = ret              # annotated type or None
        self.defaults = defaults    # name -> expression
        self.cls = cls              # the class, for a method
        self.module = None          # where it was defined: names are looked up there
        self.captures = []          # for a lambda or nested def: outer variables it uses, passed as leading parameters
        self.nested_name = None     # for a nested def: its own name, so it can call itself
        self.gen = False            # the body contains `yield`: a generator function
        self.vararg = False         # the last parameter is *args: it gets the extra arguments as a tuple
        self.instances = []


class Undecorate(ast.NodeTransformer):
    """A decorated def becomes what Python defines it to be: the plain
    function, then `name = decorator(function)`. Defs in classes are left
    alone (decorated methods are refused later)."""

    def visit_ClassDef(self, node):
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if not node.decorator_list:
            return node
        hidden = f"_{node.name}__undecorated"
        value = ast.Name(hidden, ast.Load())
        for decorator in reversed(node.decorator_list):
            value = ast.Call(decorator, [value], [])
        assign = ast.Assign([ast.Name(node.name, ast.Store())], value)
        plain = ast.FunctionDef(name=hidden, args=node.args, body=node.body, decorator_list=[],
                                returns=node.returns, type_params=[])
        for made in (plain, assign):
            ast.copy_location(made, node)
            ast.fix_missing_locations(made)
        return [plain, assign]


class PrepareMatch(ast.NodeTransformer):
    """`match subject:` first puts the subject in a variable, so that the
    patterns can look at it as often as they need."""

    def visit_Match(self, node):
        self.generic_visit(node)
        name = f"match__{node.lineno}_{node.col_offset}"
        assign = ast.Assign([ast.Name(name, ast.Store())], node.subject)
        node.subject = ast.Name(name, ast.Load())
        for made in (assign, node.subject):
            ast.copy_location(made, node)
        return [ast.fix_missing_locations(assign), ast.fix_missing_locations(node)]


def call(name, *args):
    return ast.Call(ast.Name(name, ast.Load()), list(args), [])


def name_of(text, store=False):
    return ast.Name(text, ast.Store() if store else ast.Load())


class ExceptStar(ast.NodeTransformer):
    """try / except* becomes an ordinary try. An exception group that
    arrives is taken apart: every except* clause gets the exceptions of its
    type as a new group, and what no clause took is raised again. An
    exception that is not a group is handled by the first clause of its type,
    wrapped in a group of one."""

    def visit_TryStar(self, node):
        self.generic_visit(node)
        uid = f"{node.lineno}_{node.col_offset}"
        group, rest, hit, one, item = (f"{w}__{uid}" for w in ("group", "rest", "hit", "one", "item"))
        whole = [ast.Assign([name_of(rest, True)], ast.Attribute(name_of(group), "exceptions", ast.Load()))]
        naked = []
        for h in node.handlers:
            def chosen(negate, h=h):
                test = call("isinstance", name_of(item), h.type)
                if negate:
                    test = ast.UnaryOp(ast.Not(), test)
                loop = ast.comprehension(name_of(item, True), name_of(rest), [test], 0)
                return ast.ListComp(name_of(item), [loop])

            message = ast.Attribute(name_of(group), "message", ast.Load())
            bind = [ast.Assign([name_of(h.name, True)], call("ExceptionGroup", message, name_of(hit)))] if h.name else []
            whole += [ast.Assign([name_of(hit, True)], chosen(False)),
                      ast.Assign([name_of(rest, True)], chosen(True)),
                      ast.If(name_of(hit), bind + h.body, [])]
            alone = ast.List([name_of(one)], ast.Load())
            bind = [ast.Assign([name_of(h.name, True)], call("ExceptionGroup", ast.Constant(""), alone))] if h.name else []
            naked.append(ast.ExceptHandler(h.type, one, bind + copy.deepcopy(h.body)))
        again = call("ExceptionGroup", ast.Attribute(name_of(group), "message", ast.Load()), name_of(rest))
        whole.append(ast.If(name_of(rest), [ast.Raise(again, None)], []))
        handlers = [ast.ExceptHandler(name_of("ExceptionGroup"), group, whole)] + naked
        made = ast.Try(node.body, handlers, node.orelse, node.finalbody)
        return ast.fix_missing_locations(ast.copy_location(made, node))


class TemplateStrings(ast.NodeTransformer):
    """t"..." becomes Template([the text parts], [Interpolation(value, source, conversion, format spec), ...])."""

    def visit_TemplateStr(self, node):
        self.generic_visit(node)
        strings, parts, text = [], [], ""
        for value in node.values:
            if isinstance(value, ast.Constant):
                text += value.value
                continue
            strings.append(ast.Constant(text))
            text = ""
            conversion = ast.Constant(chr(value.conversion) if value.conversion != -1 else None)
            spec = value.format_spec if value.format_spec is not None else ast.Constant("")
            parts.append(call("Interpolation", value.value, ast.Constant(value.str), conversion, spec))
        strings.append(ast.Constant(text))
        made = call("Template", ast.List(strings, ast.Load()), ast.List(parts, ast.Load()))
        return ast.fix_missing_locations(ast.copy_location(made, node))


def narrowed_by(test):
    """{variable: class name} that holds whenever `test` is true: isinstance(x, C), alone or joined by `and`."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        found = {}
        for value in test.values:
            found.update(narrowed_by(value))
        return found
    if isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and test.func.id == "isinstance" \
            and len(test.args) == 2 and all(isinstance(a, ast.Name) for a in test.args):
        return {test.args[0].id: test.args[1].id}
    return {}


class AsClass(ast.NodeTransformer):
    def __init__(self, known):
        self.known = known

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.known:
            made = call("__cast", node, name_of(self.known[node.id]))
            return ast.fix_missing_locations(ast.copy_location(made, node))
        return node


class Narrow(ast.NodeTransformer):
    """After `if isinstance(x, Circle):`, x is a Circle in the branch: its
    fields and methods are those of Circle, not only those of the class the
    variable was declared or inferred as."""

    def within(self, test, nodes):
        known = narrowed_by(test)
        stored = {n.id for st in nodes for n in ast.walk(st) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
        known = {name: cls for name, cls in known.items() if name not in stored}
        return [AsClass(known).visit(st) for st in nodes] if known else nodes

    def visit_If(self, node):
        self.generic_visit(node)
        node.body = self.within(node.test, node.body)
        return node

    def visit_IfExp(self, node):
        self.generic_visit(node)
        node.body = self.within(node.test, [node.body])[0]
        return node

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.And):    # isinstance(x, C) and x.field > 0
            for i in range(1, len(node.values)):
                before = ast.BoolOp(ast.And(), node.values[:i]) if i > 1 else node.values[0]
                node.values[i] = self.within(before, [node.values[i]])[0]
        return node


# ---- what belongs to a class and not to its instances ----------------------
# A constant in a class body, a @staticmethod and a @classmethod become a
# module-level variable or function named Class__name, and Class.name and
# self.name are pointed at it.

def decorated_as(item, name):
    return isinstance(item, ast.FunctionDef) and len(item.decorator_list) == 1 \
        and isinstance(item.decorator_list[0], ast.Name) and item.decorator_list[0].id == name


class Renamed(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def visit_Name(self, node):
        if node.id in self.names:
            return ast.copy_location(ast.Name(self.names[node.id], node.ctx), node)
        return node


def lift_class_level(tree):
    tables, body = {}, []
    for st in tree.body:
        body.append(st)
        if not isinstance(st, ast.ClassDef):
            continue
        base = st.bases[0].id if len(st.bases) == 1 and isinstance(st.bases[0], ast.Name) else None
        table = tables[st.name] = dict(tables.get(base, {}))
        fields = {n.attr for n in ast.walk(st) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                  and isinstance(n.value, ast.Name) and n.value.id == "self"}
        for name in fields:
            table.pop(name, None)       # the instances have their own
        kept, lifted = [], []
        for item in st.body:
            target = value = None
            if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                target, value = item.targets[0].id, item.value
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.value is not None:
                target, value = item.target.id, item.value
            if target is not None and target not in fields and not target.startswith("__"):
                made = ast.Assign([name_of(f"{st.name}__{target}", True)], Renamed(dict(table)).visit(value))
                table[target] = f"{st.name}__{target}"
            elif decorated_as(item, "staticmethod") or (decorated_as(item, "classmethod") and item.args.args):
                args, fn_body = item.args, item.body
                if decorated_as(item, "classmethod"):   # cls is this class
                    args = copy.copy(args)
                    cls_name, args.args = args.args[0].arg, args.args[1:]
                    fn_body = [Renamed({cls_name: st.name}).visit(part) for part in fn_body]
                made = ast.FunctionDef(name=f"{st.name}__{item.name}", args=args, body=fn_body, decorator_list=[],
                                       returns=item.returns, type_params=[])
                table[item.name] = made.name
            else:
                kept.append(item)
                continue
            lifted.append(ast.fix_missing_locations(ast.copy_location(made, item)))
        st.body = kept or [ast.copy_location(ast.Pass(), st)]
        body += lifted
    tree.body = body
    if not any(tables.values()):
        return tree

    class Use(ast.NodeTransformer):
        def __init__(self):
            self.cls, self.me, self.stored = None, None, [set()]

        def visit_ClassDef(self, node):
            outer, self.cls = self.cls, node.name
            self.generic_visit(node)
            self.cls = outer
            return node

        def visit_FunctionDef(self, node):
            outer = self.me
            if self.cls is not None and outer is None and node.args.args:
                self.me = node.args.args[0].arg         # a method: its first parameter is the instance
            self.stored.append(set())
            self.generic_visit(node)
            changed = self.stored.pop()
            if changed:     # Class.count += 1 inside a function changes a module variable
                declare = ast.Global(sorted(changed))
                node.body.insert(0, ast.fix_missing_locations(ast.copy_location(declare, node)))
            self.me = outer
            return node

        def visit_Attribute(self, node):
            self.generic_visit(node)
            if not isinstance(node.value, ast.Name):
                return node
            owner = self.cls if node.value.id == self.me else node.value.id
            target = tables.get(owner, {}).get(node.attr)
            if target is None:
                return node
            if not isinstance(node.ctx, ast.Load) and len(self.stored) > 1:
                self.stored[-1].add(target)
            return ast.copy_location(ast.Name(target, node.ctx), node)

    return Use().visit(tree)


# ---- async ----------------------------------------------------------------
# A coroutine is compiled as a generator: `async def` becomes `def`, `await x`
# becomes `yield from x`, and what reaches the event loop (party/lib/asyncio.py)
# through those yields is how long the coroutine wants to wait.

LOOP = "asyncio__"      # the name the rewritten code uses for Party's asyncio module


def loop_call(name, *args):
    return ast.Call(ast.Attribute(name_of(LOOP), name, ast.Load()), list(args), [])


class Async(ast.NodeTransformer):
    def __init__(self, tree):
        self.count = 0
        self.used = False
        # names for asyncio's functions in this file: asyncio.run, or run after `from asyncio import run`
        self.modules = {a.asname or a.name for n in tree.body if isinstance(n, ast.Import)
                        for a in n.names if a.name == "asyncio"}
        self.direct = {a.asname or a.name: a.name for n in tree.body
                       if isinstance(n, ast.ImportFrom) and n.module == "asyncio" for a in n.names}

    def fresh(self, what):
        self.count += 1
        return f"{what}__{self.count}"

    def which(self, node):
        """'gather', 'run' ... if node calls that function of asyncio."""
        if not isinstance(node, ast.Call):
            return None
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in self.modules:
            return f.attr
        if isinstance(f, ast.Name) and f.id in self.direct:
            return self.direct[f.id]
        return None

    def gathered(self, call_node, wanted):
        """asyncio.gather(...), with its results (wanted) or only for what the coroutines do."""
        args = call_node.args
        if len(args) == 1 and isinstance(args[0], ast.Starred):    # gather(*tasks): a list
            return loop_call("_gather_list" if wanted else "_gather_list_quiet", args[0].value)
        if wanted:
            return loop_call("gather", *args)
        return loop_call("_gather_quiet", *[loop_call("_quiet", a) for a in args])

    def awaited(self, value, wanted):
        """What `await value` yields from."""
        if self.which(value) == "gather":
            return self.gathered(value, wanted)
        return value

    # -- expressions: an await inside a larger expression is taken out in front of its statement

    def hoist(self, node, pre):
        if node is None:
            return None
        outer = self

        class Hoist(ast.NodeTransformer):
            def visit_Await(self, n):
                name = outer.fresh("awaited")
                value = outer.awaited(self.visit(n.value), True)
                pre.append(ast.Assign([name_of(name, True)], ast.YieldFrom(value)))
                return name_of(name)

            def guarded(self, n):
                if any(isinstance(x, ast.Await) for x in ast.walk(n)):
                    raise CompileError("await inside and/or, a conditional expression, a comprehension or a lambda "
                                       "is not supported: await into a variable first", n)
                return n

            visit_BoolOp = visit_IfExp = visit_ListComp = visit_SetComp = visit_DictComp = guarded
            visit_GeneratorExp = visit_Lambda = guarded

        return Hoist().visit(node)

    # -- statements

    def body(self, stmts, value_tasks):
        out = []
        for st in stmts:
            out += self.statement(st, value_tasks)
        return [ast.fix_missing_locations(ast.copy_location(made, stmts[0])) if not hasattr(made, "lineno") else
                ast.fix_missing_locations(made) for made in out] if stmts else []

    def statement(self, st, value_tasks):
        pre = []
        at = lambda made: ast.copy_location(made, st)      # noqa: E731
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return [self.visit(st)]
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Await):      # await x, result unused
            value = self.awaited(self.hoist(st.value.value, pre), False)
            return [at(p) for p in pre] + [at(ast.Expr(ast.YieldFrom(value)))]
        if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return)) and isinstance(st.value, ast.Await):
            value = ast.YieldFrom(self.awaited(self.hoist(st.value.value, pre), True))
            if isinstance(st, ast.Return):      # return await x
                name = self.fresh("awaited")
                return [at(p) for p in pre] + [at(ast.Assign([name_of(name, True)], value)), at(ast.Return(name_of(name)))]
            st.value = value
            return [at(p) for p in pre] + [st]
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) \
                and self.which(st.value) == "create_task" and st.targets[0].id not in value_tasks:
            st.value = loop_call("_task_quiet", *st.value.args)       # nobody reads this task's result
            return [st]
        if isinstance(st, ast.Expr) and self.which(st.value) == "create_task":
            return [at(ast.Expr(loop_call("_task_quiet", *st.value.args)))]
        if isinstance(st, ast.While):
            test = self.hoist(st.test, pre)
            inner = self.body(st.body, value_tasks)
            if pre:     # the condition awaits: it is worked out again at the top of every round
                leave = ast.If(ast.UnaryOp(ast.Not(), test), [ast.Break()], [])
                return [at(ast.While(ast.Constant(True), pre + [leave] + inner, []))]
            st.test, st.body = test, inner
            return [st]
        if isinstance(st, ast.If):
            st.test = self.hoist(st.test, pre)
            st.body, st.orelse = self.body(st.body, value_tasks), self.body(st.orelse, value_tasks)
        elif isinstance(st, (ast.For, ast.AsyncFor)):
            # async for walks through an asynchronous generator; one that only yields is a generator like any other
            st = at(ast.For(st.target, self.hoist(st.iter, pre), self.body(st.body, value_tasks),
                            self.body(st.orelse, value_tasks)))
        elif isinstance(st, ast.With):
            for item in st.items:
                item.context_expr = self.hoist(item.context_expr, pre)
            st.body = self.body(st.body, value_tasks)
        elif isinstance(st, ast.AsyncWith):
            return self.async_with(st, 0, value_tasks)
        elif isinstance(st, ast.Try):
            st.body, st.orelse = self.body(st.body, value_tasks), self.body(st.orelse, value_tasks)
            st.finalbody = self.body(st.finalbody, value_tasks)
            for h in st.handlers:
                h.body = self.body(h.body, value_tasks)
        elif isinstance(st, Match):
            st.subject = self.hoist(st.subject, pre)
            for case in st.cases:
                case.body = self.body(case.body, value_tasks)
        else:
            st = self.hoist(st, pre)
        return [at(p) for p in pre] + [st]

    def async_with(self, st, index, value_tasks):
        """async with m as x: body  is  x = await m.__aenter__(), the body, then await m.__aexit__(...)"""
        if index == len(st.items):
            return self.body(st.body, value_tasks)
        pre, item = [], st.items[index]
        manager = self.fresh("manager")
        pre.append(ast.Assign([name_of(manager, True)], self.hoist(item.context_expr, pre)))
        enter = ast.YieldFrom(ast.Call(ast.Attribute(name_of(manager), "__aenter__", ast.Load()), [], []))
        pre.append(ast.Assign([item.optional_vars], enter) if item.optional_vars is not None else ast.Expr(enter))
        nothing = [call("__nothing") for _ in range(3)]
        leave = ast.Expr(ast.YieldFrom(ast.Call(ast.Attribute(name_of(manager), "__aexit__", ast.Load()), nothing, [])))
        guarded = ast.Try(self.async_with(st, index + 1, value_tasks), [], [], [leave])
        return [ast.copy_location(made, st) for made in pre + [guarded]]

    def visit_AsyncFunctionDef(self, node):
        self.used = True
        # tasks whose result is read: `x = await task`, as opposed to a bare `await task`
        bare = {id(n.value) for n in ast.walk(node) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Await)}
        value_tasks = {n.value.id for n in ast.walk(node) if isinstance(n, ast.Await) and id(n) not in bare
                       and isinstance(n.value, ast.Name)}
        inner = self.body(node.body, value_tasks)
        if not any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in walk_scope(inner)):
            # a coroutine that never waits is still a coroutine: it must not run before it is awaited
            inner.append(ast.If(ast.Constant(False), [ast.Expr(ast.Yield(ast.Constant(0.0)))], []))
        made = ast.FunctionDef(name=node.name, args=node.args, body=inner, decorator_list=node.decorator_list,
                               returns=None, type_params=[])
        return ast.fix_missing_locations(ast.copy_location(made, node))

    def visit_Expr(self, node):         # asyncio.run(main()) as a statement: the result is not needed
        self.generic_visit(node)
        if self.which(node.value) == "run":
            self.used = True
            node.value = ast.copy_location(loop_call("_run_quiet", *node.value.args), node.value)
            ast.fix_missing_locations(node)
        return node

    def visit_Call(self, node):         # the other uses of asyncio's functions go to Party's module too
        self.generic_visit(node)
        name = self.which(node)
        if name is not None:
            self.used = True
            return ast.fix_missing_locations(ast.copy_location(loop_call(name, *node.args), node))
        return node


def without_async(tree):
    worker = Async(tree)
    tree = worker.visit(tree)
    if worker.used:
        bring = ast.Import([ast.alias("asyncio", LOOP)])
        tree.body.insert(0, ast.fix_missing_locations(ast.copy_location(bring, tree.body[0])))
    return tree


# Names that come from one of Party's own modules without being imported.
IMPLICIT = {"ExceptionGroup": "_groups", "Template": "_templates", "Interpolation": "_templates"}


def prepare(tree):
    """Everything that is done to a syntax tree before it is lowered."""
    # `from __future__ import ...` asks for what this Python does anyway
    tree.body = [st for st in tree.body if not (isinstance(st, ast.ImportFrom) and st.module == "__future__")]
    tree = without_async(tree)
    tree = lift_class_level(tree)
    tree = Undecorate().visit(tree)
    tree = PrepareMatch().visit(tree)
    tree = ExceptStar().visit(tree)
    tree = Narrow().visit(tree)
    if hasattr(ast, "TemplateStr"):
        tree = TemplateStrings().visit(tree)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} & set(IMPLICIT)
    own = {n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    own |= {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names}
    for name in sorted(used - own, reverse=True):
        bring = ast.ImportFrom(IMPLICIT[name], [ast.alias(name)], 0)
        tree.body.insert(0, ast.fix_missing_locations(ast.copy_location(bring, tree.body[0])))
    return without_nonlocals(tree)


# ---- nonlocal -------------------------------------------------------------
# A variable that an inner function changes with `nonlocal` cannot be copied
# into that function, the way other outer variables are. It is moved into a
# one-item list, a cell, that both functions hold: every `x` becomes
# `x__cell[0]`. This is done on the syntax tree, before anything else sees it.

def scope_of(fn):
    """(names local to a def or lambda, names it declares nonlocal, the defs and lambdas directly inside it)."""
    a = fn.args
    params = {p.arg for p in a.posonlyargs + a.args + a.kwonlyargs}
    params |= {p.arg for p in (a.vararg, a.kwarg) if p is not None}
    body = fn.body if isinstance(fn.body, list) else [fn.body]
    nodes = list(walk_scope(body))
    declared = {name for n in nodes if isinstance(n, ast.Nonlocal) for name in n.names}
    nested = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.Lambda))]
    return (params | stored_names(body)) - declared, declared, nested


def cells_needed(fn):
    """Names that this function, or one inside it, changes in a function around it."""
    local, declared, nested = scope_of(fn)
    out = set(declared)
    for inner in nested:
        out |= cells_needed(inner) - local
    return out


class IntoCells(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def cell(self, name, node):
        return ast.copy_location(ast.Name(name + "__cell", ast.Load()), node)

    def visit_Name(self, node):
        if node.id not in self.names:
            return node
        return ast.copy_location(ast.Subscript(self.cell(node.id, node), ast.Constant(0), node.ctx), node)

    def store(self, node, target, value):
        """x = value: the first one fills the cell, later ones replace what is in it."""
        call = ast.Call(ast.Name("__cell_set", ast.Load()), [self.cell(target.id, node), self.visit(value)], [])
        return ast.fix_missing_locations(ast.copy_location(ast.Expr(call), node))

    def visit_Assign(self, node):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in self.names:
            return self.store(node, node.targets[0], node.value)
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name) and node.target.id in self.names and node.value is not None:
            return self.store(node, node.target, node.value)
        return self.generic_visit(node)

    def visit_Nonlocal(self, node):
        node.names = [name for name in node.names if name not in self.names]
        return node if node.names else ast.copy_location(ast.Pass(), node)

    def inner(self, node):
        names = self.names - scope_of(node)[0]      # a name the inner function makes its own is another variable
        if names:
            worker = IntoCells(names)
            if isinstance(node.body, list):
                node.body = [made for st in node.body for made in as_list(worker.visit(st))]
            else:
                node.body = worker.visit(node.body)
        return node

    visit_FunctionDef = visit_Lambda = inner


def as_list(made):
    return made if isinstance(made, list) else [made]


def box_nonlocals(fn):
    """Rewrite one def, and the defs inside it, so that no `nonlocal` is left."""
    local, _, nested = scope_of(fn)
    boxed = set()
    for inner in nested:
        boxed |= cells_needed(inner)
    boxed &= local
    if boxed:
        a = fn.args
        params = {p.arg for p in a.posonlyargs + a.args + a.kwonlyargs}
        worker = IntoCells(boxed)
        body = [made for st in fn.body for made in as_list(worker.visit(st))]
        first = []
        for name in sorted(boxed):      # a parameter starts in its cell; anything else gets there at its first assignment
            start = [ast.Name(name, ast.Load())] if name in params else []
            first.append(ast.Assign([ast.Name(name + "__cell", ast.Store())], ast.List(start, ast.Load())))
        fn.body = [ast.fix_missing_locations(ast.copy_location(st, fn)) for st in first] + body
    for n in walk_scope(fn.body):
        if isinstance(n, ast.FunctionDef):
            box_nonlocals(n)


def without_nonlocals(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef)):
            for st in node.body:
                if isinstance(st, ast.FunctionDef):
                    box_nonlocals(st)
    return tree


def system_constants(tree):
    """The whole-number constants of a system module: names the top of the file gives a number
    once and nothing gives another. They are put in the code as numbers, not read from memory."""
    values, times = {}, collections.Counter()

    def number(n):
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            v = number(n.operand)
            return None if v is None else -v
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value
        return None

    for st in tree.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1:
            target, value = st.targets[0], st.value
            if isinstance(target, ast.Name):
                pairs = [(target, value)]
            elif isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
                pairs = list(zip(target.elts, value.elts))
            else:
                pairs = []
            for t, v in pairs:
                if isinstance(t, ast.Name):
                    times[t.id] += 1
                    if number(v) is not None:
                        values[t.id] = number(v)
    for n in ast.walk(tree):
        if isinstance(n, ast.Global):
            for name in n.names:
                values.pop(name, None)
    return {name: v for name, v in values.items() if times[name] == 1}


class Module:
    """One source file: the program itself, a file it imports, or one of
    Party's own versions of a standard library module (party/lib)."""

    def __init__(self, name, path, source, builtins, native=False, main=False):
        self.name, self.path, self.native, self.main = name, path, native, main
        # A system module is typed Party Python that may also reach memory and the C library
        # directly (the intrinsics of rt.py): what a cup's native front is written in.
        self.system = source.lstrip().startswith("# party: system")
        self.tree = prepare(ast.parse(source, path))
        self.consts = system_constants(self.tree) if self.system else {}
        if self.system:                 # Python lets a later function take an earlier one's name; here it is always a slip
            seen = {}
            for node in self.tree.body:
                if isinstance(node, ast.FunctionDef):
                    if node.name in seen:
                        raise CompileError(f"{node.name}() is already defined on line {seen[node.name]}", node)
                    seen[node.name] = node.lineno
        self.lines = source.splitlines()
        self.filename = os.path.basename(path)
        self.prefix = "" if main else mangle(name).replace(".", "$") + "$"
        self.funcs = {}                                         # name -> Template
        self.classes = collections.ChainMap({}, builtins)       # name -> ClassInfo
        self.globals = {}                                       # name -> type
        self.imports = {}                                       # name -> Module
        self.aliases = {}                                       # name -> (Module, name): from m import variable
        self.state = "new"


class Slot:
    """A virtual method: one entry in the class records of a hierarchy."""

    def __init__(self, index, name, types, ret):
        self.index, self.name, self.types, self.ret = index, name, types, ret


class Scope:
    """What is being lowered right now: one def, or the module body."""

    def __init__(self, info, fn, names):
        self.info, self.fn, self.local_names = info, fn, names
        self.locals = {}        # name -> VReg
        self.all_locals = []    # every local register ever made, for cleanup
        self.hidden = []        # heap objects held by for loops
        self.loops = []         # (continue label, break label, number of enclosing trys)
        self.tries = []         # enclosing try blocks: their `finally` body, or None
        self.try_recs = []      # ... and for each its (handler record, handler label): a `yield` sets them aside
        self.handling = []      # exceptions being handled, for a bare `raise`
        self.ret = fn.new(info.ret if info else INT)
        self.exit = None
        self.dry = False        # first of two passes: only there to find the types of variables
        self.seeds = {}         # variable types found by the dry pass
        self.shadowed = set()   # names that currently belong to a comprehension or handler

    @property
    def rt(self):
        return self.info is not None and self.info.rt


def walk_scope(stmts):
    """Like ast.walk, but does not descend into nested scopes."""
    stack = list(stmts)
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(n))


def stored_names(stmts):
    """Names assigned in these statements, minus the ones declared global."""
    names, declared_global = set(), set()
    for n in walk_scope(stmts):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
        elif isinstance(n, ast.FunctionDef):    # a nested def is a local variable holding a function
            names.add(n.name)
        elif isinstance(n, (MatchAs, MatchStar)) and n.name:    # names a pattern binds
            names.add(n.name)
        elif isinstance(n, ast.Global):
            declared_global.update(n.names)
    return names - declared_global


def local_names(node):
    args = {a.arg for a in node.args.posonlyargs + node.args.args}
    if node.args.vararg:
        args.add(node.args.vararg.arg)
    declared_global = {name for n in walk_scope(node.body) if isinstance(n, ast.Global) for name in n.names}
    return (args | stored_names(node.body)) - declared_global


def target_names(target):
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for t in target.elts for name in target_names(t)]
    return []
