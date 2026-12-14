"""Small shared pieces of the lowering stage."""
import ast
import collections
import os

from .typesys import INT, mangle

# Object layout, see rt.py.
LEN, ITEMS, FIELDS, MESSAGE, C_SLOTS = 16, 32, 32, 40, 48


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


class Module:
    """One source file: the program itself, a file it imports, or one of
    PArty's own versions of a standard library module (party/lib)."""

    def __init__(self, name, path, source, builtins, native=False, main=False):
        self.name, self.path, self.native, self.main = name, path, native, main
        self.tree = Undecorate().visit(ast.parse(source, path))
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
