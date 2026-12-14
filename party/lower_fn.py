"""Lowering of functions used as values: function names, lambdas, nested
defs, and the built-ins that take a function (sorted, map, filter ...).

A function value's type names the function, so calling through a variable is
a direct call and a function that receives another one is compiled for
exactly that one, like any other argument type. A lambda or nested def that
uses variables of the function around it gets their values when it is made;
because Python would look them up when it is called, that is only allowed
for variables that never change afterwards.
"""
import ast
import copy

from .typesys import BOOL, CompileError, FnT, is_ref, resolve, show
from .vals import FIELDS, Val, stored_names, walk_scope

# built-in functions that can be passed around: each has a wrapper in lib/_fn.py
WRAPPED = ("len", "int", "str", "float", "bool", "abs", "ord", "chr", "repr", "sum", "sorted", "list", "min",
           "max", "reversed", "round")
STR_FUNCS = ("lower", "upper", "strip", "lstrip", "rstrip", "split", "isdigit", "isalpha", "isalnum", "isspace")


def changing_names(node):
    """Names that a function assigns more than once (or in a loop)."""
    counts = {}

    def visit(stmts, weight):
        for st in stmts:
            for n in walk_scope([st]):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    counts[n.id] = counts.get(n.id, 0) + weight
                elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                    counts[n.target.id] = counts.get(n.target.id, 0) + 2
                elif isinstance(n, (ast.For, ast.While, ast.ListComp, ast.DictComp, ast.GeneratorExp)):
                    inner = n.body if isinstance(n, (ast.For, ast.While)) else []
                    visit(inner, 2)
                    targets = [n.target] if isinstance(n, ast.For) else \
                        [g.target for g in getattr(n, "generators", [])]
                    for t in targets:
                        for name in ast.walk(t):
                            if isinstance(name, ast.Name):
                                counts[name.id] = counts.get(name.id, 0) + 2

    visit(node.body, 1)
    for a in node.args.posonlyargs + node.args.args:
        counts[a.arg] = counts.get(a.arg, 0) + 1
    return {name for name, count in counts.items() if count > 1}


class FnMixin:
    def fn_ref(self, tmpl):
        """A plain function as a value."""
        return Val(self.const(0), FnT(tmpl))

    def helper(self, name, node):
        mod = self.find_module("_fn", node)
        if mod.state == "new":
            self.lower_module(mod)
        return mod.funcs[name]

    def closure_template(self, node, body, args, name, nested=None):
        """The template for a lambda or a nested def, made once per place in the source."""
        cache = self.__dict__.setdefault("closures", {})
        if id(node) in cache:
            return cache[id(node)]
        own = {a.arg for a in args.posonlyargs + args.args} | stored_names(body)
        if nested:
            own.add(nested)
        used = sorted({n.id for st in body for n in ast.walk(st)
                       if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)})
        captures = [name_ for name_ in used if name_ not in own and name_ in self.s.local_names]
        new_args = copy.copy(args)
        new_args.args = [ast.arg(arg=c) for c in captures] + list(args.args)
        fn = ast.FunctionDef(name=name, args=new_args, body=body, decorator_list=[], returns=None, type_params=[])
        ast.copy_location(fn, node)
        ast.fix_missing_locations(fn)
        tmpl = cache[id(node)] = self.template(fn)
        tmpl.captures, tmpl.nested_name = captures, nested
        return tmpl

    def check_captures(self, tmpl, node, what="function"):
        """The outer variables a function uses are copied when it is made:
        refuse the ones for which Python could see a later change."""
        s = self.s
        if tmpl.captures and not getattr(self, "immediate", False):
            scope_node = s.info.node if s.info is not None else None
            changing = changing_names(scope_node) if scope_node is not None else set(tmpl.captures)
            changing |= s.shadowed
            for name in tmpl.captures:
                if name in changing:
                    raise CompileError(
                        f"this {what} uses '{name}', which changes later; PArty copies such values when the "
                        f"{what} is made, and Python would see the change", node)

    def closure(self, tmpl, node):
        """The value of a lambda or nested def here: the function plus the
        current values of the outer variables it uses."""
        self.check_captures(tmpl, node)
        if not tmpl.captures:
            return self.fn_ref(tmpl)
        vals = [self.expr(ast.copy_location(ast.Name(c, ast.Load()), node)) for c in tmpl.captures]
        types = [v.type for v in vals]
        mask = self.lazy(lambda: sum(1 << i for i, t in enumerate(types) if is_ref(t)))
        typ = FnT(tmpl, list(zip(tmpl.captures, types)))
        rec = self.rt("record_new", self.const(len(vals)), mask, typ=typ)
        for i, v in enumerate(vals):
            self.emit("store", srcs=[self.own(v), rec], extra=(FIELDS + 8 * i, 8))
        return Val(rec, typ, owned=True)

    def expr_Lambda(self, n):
        body = [ast.copy_location(ast.Return(n.body), n.body)]
        tmpl = self.closure_template(n, body, n.args, f"lambda_{n.lineno}_{n.col_offset}")
        return self.closure(tmpl, n)

    def stmt_FunctionDef(self, n):
        """A def inside a function: a local variable that holds a function."""
        if self.s.info is None and not self.s.rt:
            raise CompileError("a def inside if/for/while at module level is not supported; "
                               "define it at the top level", n)
        if n.decorator_list:
            raise CompileError("decorators are not supported", n)
        tmpl = self.closure_template(n, n.body, n.args, n.name, nested=n.name)
        self.assign_name(ast.copy_location(ast.Name(n.name, ast.Store()), n), self.closure(tmpl, n))

    def call_fn(self, fv, n):
        """Call a function value with the arguments of call node n."""
        t = resolve(fv.type)
        tmpl = t.tmpl
        caps = [self.field(fv.reg, i, ctype) for i, (_, ctype) in enumerate(t.captures)]
        result = self.call_template(tmpl, caps + self.bind_args(tmpl, n, skip=len(caps)), n)
        self.release(fv)
        return result

    def fn_variable(self, name):
        """The function value held by the variable `name`, or None."""
        s = self.s
        if name in s.local_names:
            reg = s.locals.get(name)
            if reg is not None and isinstance(resolve(reg.type), FnT):
                return Val(reg, reg.type)
            return None
        if not s.rt and name in self.globals and isinstance(resolve(self.globals[name]), FnT):
            return self.load_global(self.cur, name)
        if name in self.cur.aliases:
            mod, real = self.cur.aliases[name]
            if isinstance(resolve(mod.globals[real]), FnT):
                return self.load_global(mod, real)
        return None

    def self_call(self, name, n):
        """A nested def calling itself: pass its own captured values along."""
        info = self.s.info
        tmpl = info.tmpl if info is not None else None
        if tmpl is None or tmpl.nested_name != name:
            return None
        caps = [Val(self.s.locals[c], self.s.locals[c].type) for c in tmpl.captures]
        return self.call_template(tmpl, caps + self.bind_args(tmpl, n, skip=len(caps)), n)

    def fn_arg(self, node, immediate=True):
        """Evaluate an argument that must be a function. `immediate` says the
        function is only used before this call returns, which makes it safe
        for it to use variables that change later."""
        self.immediate = immediate
        try:
            v = self.expr(node)
        finally:
            self.immediate = False
        if not isinstance(resolve(v.type), FnT):
            raise CompileError(f"expected a function here, got {show(v.type)}", node)
        return v

    def keyword(self, n, name):
        for kw in n.keywords:
            if kw.arg == name:
                return kw.value
        return None

    def reverse_val(self, n):
        node = self.keyword(n, "reverse")
        if node is None:
            return Val(self.const(0, BOOL), BOOL)
        v = self.expr(node)
        if resolve(v.type) is not BOOL:
            raise CompileError("reverse= must be True or False", n)
        return v

    def check_keywords(self, n, *allowed):
        for kw in n.keywords:
            if kw.arg not in allowed:
                raise CompileError(f"{kw.arg}= is not supported here", n)

    def builtin_map(self, n):
        if len(n.args) != 2 or n.keywords:
            raise CompileError("map() takes a function and one sequence", n)
        fn = self.fn_arg(n.args[0])
        return self.call_template(self.helper("map_list", n), [fn, self.new_list(n.args[1])], n)

    def builtin_filter(self, n):
        if len(n.args) != 2 or n.keywords:
            raise CompileError("filter() takes a function and one sequence", n)
        fn = self.fn_arg(n.args[0])
        return self.call_template(self.helper("filter_list", n), [fn, self.new_list(n.args[1])], n)
