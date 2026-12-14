"""Small shared pieces of the lowering stage."""
import ast
import copy
import collections
import os

from .typesys import INT, mangle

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


# Names that come from one of PArty's own modules without being imported.
IMPLICIT = {"ExceptionGroup": "_groups", "Template": "_templates", "Interpolation": "_templates"}


def prepare(tree):
    """Everything that is done to a syntax tree before it is lowered."""
    # `from __future__ import ...` asks for what this Python does anyway
    tree.body = [st for st in tree.body if not (isinstance(st, ast.ImportFrom) and st.module == "__future__")]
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


class Module:
    """One source file: the program itself, a file it imports, or one of
    PArty's own versions of a standard library module (party/lib)."""

    def __init__(self, name, path, source, builtins, native=False, main=False):
        self.name, self.path, self.native, self.main = name, path, native, main
        self.tree = prepare(ast.parse(source, path))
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
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:    # names a pattern binds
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
