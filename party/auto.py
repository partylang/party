"""Picking the functions of a program that a hybrid binary can compile.

A hybrid binary runs its program on CPython. Some top-level functions can be
swapped for Party-compiled versions without the program noticing: those that
only compute. This module finds them, by rules that err on the side of
leaving a function to CPython:

- no I/O, no global state: the function only uses its parameters, local
  variables, a known set of built-ins, `math`, module constants, and other
  functions that pass these rules
- lists passed in are only read (the compiled function gets a copy)
- no try/with (an error Party raises where Python would not, such as integer
  overflow, must leave the function so that the Python version can take over)
- only ASCII string literals, and no `is` between values
- a function that returns a value returns one on every path: where Python
  would give None by falling off the end (a search that finds nothing),
  compiled code has no None to give

At run time a compiled function is used only when the arguments have exactly
the types it was compiled for, and if it raises anything the Python function
runs instead (see autorun.py).
"""
import ast

from .ir import MOST_PARAMS
from .nodes import Match

ALLOWED = {"len", "range", "abs", "min", "max", "sum", "sorted", "reversed", "enumerate", "zip", "int", "str",
           "float", "bool", "list", "dict", "any", "all", "map", "filter", "ord", "round", "repr"}
READERS = {"len", "sum", "min", "max", "sorted", "enumerate", "zip", "any", "all", "reversed", "list", "map",
           "filter"}
READ_METHODS = {"index", "count", "copy"}
SCALARS = ("int", "bool", "str", "float")
FORBIDDEN = (ast.Try, ast.With, ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await, ast.Import,
             ast.ImportFrom, ast.ClassDef, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Delete,
             ast.NamedExpr, ast.Starred, ast.Set, ast.SetComp, Match)


def type_name(node):
    """'int', 'list[str]' ... for an annotation, '' for none, None if Party cannot pass it."""
    if node is None:
        return ""
    if isinstance(node, ast.Name) and node.id in SCALARS:
        return node.id
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "list" \
            and isinstance(node.slice, ast.Name) and node.slice.id in SCALARS:
        return f"list[{node.slice.id}]"
    return None


def own(fn):
    """The statements and expressions of `fn` itself, not of functions defined inside it."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


def leaves(loop):
    """Can a `break` end this loop? (One inside a loop within it ends that one.)"""
    stack = list(loop.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Break):
            return True
        if not isinstance(node, (ast.For, ast.While, ast.FunctionDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))
    return False


def always_returns(body):
    """Do these statements always end in a return or a raise? Errs on the side of no."""
    for st in body:
        if isinstance(st, (ast.Return, ast.Raise)):
            return True
        if isinstance(st, ast.If) and st.orelse and always_returns(st.body) and always_returns(st.orelse):
            return True
        if isinstance(st, ast.While) and isinstance(st.test, ast.Constant) and st.test.value is True and not leaves(st):
            return True
        if isinstance(st, (ast.For, ast.While)) and st.orelse and always_returns(st.orelse) and not leaves(st):
            return True
    return False


def problem(fn, functions, constants, has_math, arrays=()):
    """Why this function must stay with CPython, or None. Also returns what it calls.
    `arrays` are parameters that the rules for list parameters do not apply to (see arrays.py)."""
    a = fn.args
    if fn.decorator_list or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or len(a.args) > MOST_PARAMS:
        return f"its signature (decorators, *args, keyword-only or more than {MOST_PARAMS} parameters)", set()
    if any(not isinstance(d, ast.Constant) for d in a.defaults):
        return "a default value that is not a literal", set()
    kinds = ["" if p.arg in arrays else type_name(p.annotation) for p in a.args]
    if None in kinds or type_name(fn.returns) is None:
        return "a parameter or result type that cannot cross into compiled code", set()
    returns = [node for node in own(fn) if isinstance(node, ast.Return)]
    valued = [r for r in returns if r.value is not None and not (isinstance(r.value, ast.Constant) and r.value.value is None)]
    if valued and (len(valued) != len(returns) or not always_returns(fn.body)):
        return "it can end without returning a value, where Python gives None", set()
    lists = {p.arg for p, kind in zip(a.args, kinds) if kind.startswith("list")}
    local = {p.arg for p in a.args}
    parent = {}
    for node in ast.walk(fn):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)) and node is not fn:
            local.update(p.arg for p in node.args.args)
            if isinstance(node, ast.FunctionDef):
                local.add(node.name)
    calls = set()
    for node in ast.walk(fn):
        if isinstance(node, FORBIDDEN):
            return f"a {type(node).__name__.lower()} statement or expression", set()
        if isinstance(node, ast.Constant) and isinstance(node.value, (bytes, complex, type(...))):
            return "a literal Party does not have", set()
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and not node.value.isascii():
            return "a string literal that is not ASCII", set()
        if isinstance(node, ast.Compare) and any(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
            sides = [node.left] + node.comparators
            if not any(isinstance(x, ast.Constant) and x.value is None for x in sides):
                return "`is` between two values", set()
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math" \
                and "math" not in local:
            if not has_math:
                return "the name 'math'", set()
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in local:
            if node.id in functions:
                calls.add(node.id)
            elif node.id == "math" and has_math and isinstance(parent.get(node), ast.Attribute):
                pass
            elif node.id not in ALLOWED and node.id not in constants:
                return f"the name '{node.id}'", set()
        if isinstance(node, ast.Name) and node.id in lists:
            if not isinstance(node.ctx, ast.Load):
                return f"assigning to its list parameter '{node.id}'", set()
            up = parent.get(node)
            above = parent.get(up)
            reading = (
                (isinstance(up, ast.Subscript) and up.value is node and isinstance(up.ctx, ast.Load))
                or (isinstance(up, ast.Call) and node in up.args and isinstance(up.func, ast.Name)
                    and (up.func.id in READERS or up.func.id in functions))
                or (isinstance(up, (ast.For, ast.comprehension)) and up.iter is node)
                or isinstance(up, ast.Compare)
                or (isinstance(up, ast.Attribute) and up.attr in READ_METHODS and isinstance(above, ast.Call)
                    and above.func is up))
            if not reading:
                return f"a use of its list parameter '{node.id}' that could change or keep the list", set()
    return None, calls


def works(fn):
    """Does a call do enough to be worth leaving the interpreter for?"""
    return any(isinstance(n, (ast.For, ast.While, ast.ListComp, ast.DictComp, ast.GeneratorExp))
               for n in ast.walk(fn))


def constants_of(tree, functions):
    """{NAME: its statement} for every NAME = literal that is assigned exactly once in the whole file."""
    stores = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            stores[node.id] = stores.get(node.id, 0) + 1
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                stores[name] = stores.get(name, 0) + 2
    constants = {}
    for st in tree.body:
        if not (isinstance(st, ast.Assign) and len(st.targets) == 1):
            continue
        target, value = st.targets[0], st.value
        if isinstance(target, ast.Name):
            pairs = [(target, value, st)]
        elif isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
            pairs = [(t, v, None) for t, v in zip(target.elts, value.elts)]     # A, B = 0, 1
        else:
            continue
        for t, v, whole in pairs:
            if isinstance(t, ast.Name) and isinstance(v, ast.Constant) and type(v.value) in (int, float, str, bool):
                text = v.value
                if stores.get(t.id) == 1 and t.id not in functions and not (isinstance(text, str) and not text.isascii()):
                    constants[t.id] = whole or ast.fix_missing_locations(ast.Assign([ast.Name(t.id, ast.Store())], v, lineno=st.lineno, col_offset=0))
    return constants


def plan(source):
    """(source of a module holding the functions to compile, names worth calling
    from Python, {name: why not} for the others), or None if there is nothing to do."""
    tree = ast.parse(source)
    functions = {st.name: st for st in tree.body if isinstance(st, ast.FunctionDef)}
    has_math = any(isinstance(st, ast.Import) and [a.name for a in st.names] == ["math"] and not st.names[0].asname
                   for st in tree.body)
    constants = constants_of(tree, functions)
    reasons, calls = {}, {}
    for name, fn in functions.items():
        why, called = problem(fn, functions, constants, has_math)
        if why:
            reasons[name] = why
        else:
            calls[name] = called
    changed = True
    while changed:      # a function that calls one left to CPython stays there too
        changed = False
        for name in list(calls):
            blocked = [c for c in calls[name] if c not in calls]
            if blocked:
                reasons[name] = f"it calls {blocked[0]}(), which stays with CPython"
                del calls[name]
                changed = True
    if not calls:
        return None
    busy = {name for name in calls if works(functions[name]) or name in calls[name]}
    changed = True
    while changed:      # ... and one that calls a busy function is worth compiling as well
        changed = False
        for name in calls:
            if name not in busy and calls[name] & busy:
                busy.add(name)
                changed = True
    parts = ["import math"] if has_math else []
    parts += [ast.unparse(st) for st in constants.values()]
    parts += [ast.unparse(functions[name]) for name in functions if name in calls]
    return "\n\n".join(parts) + "\n", sorted(busy), reasons
