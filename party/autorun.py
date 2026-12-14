"""Run-time half of automatic compilation in hybrid binaries (see auto.py).

`run` executes a program on CPython after putting a guard in front of each
function that was also compiled by PArty. The guard uses the compiled version
when the arguments have exactly the types it was compiled for; in every other
case, and whenever the compiled version raises, the Python function runs, so
the program sees what it would have seen without PArty.
"""
import ast
import functools

INT_MIN, INT_MAX = -2 ** 63, 2 ** 63 - 1


def fits(value, kind):
    t = type(value)
    if kind == "int":
        return t is int and INT_MIN <= value <= INT_MAX
    if kind == "str":
        return t is str and value.isascii()
    if kind == "float":
        return t is float
    if kind == "bool":
        return t is bool
    if kind.startswith("list["):
        inner = kind[5:-1]
        return t is list and all(fits(item, inner) for item in value)
    return False


def guard(python_fn, compiled, kinds):
    count = len(kinds)

    @functools.wraps(python_fn)
    def call(*args, **kwargs):
        if not kwargs and len(args) == count:
            for value, kind in zip(args, kinds):
                if not fits(value, kind):
                    break
            else:
                try:
                    return compiled(*args)
                except Exception:   # overflow, recursion too deep, anything: Python decides what happens
                    pass
        return python_fn(*args, **kwargs)

    call.__party_compiled__ = compiled
    return call


def run(source, path, names, namespace):
    """Execute `source` as the main program; `names` are the functions to guard."""
    tree = ast.parse(source, path)
    try:
        from party import accel
        module = accel.CompiledModule(None)     # the compiled functions are inside this very binary
        specs = module._manifest["functions"]
    except Exception:
        module, specs = None, {}

    def fast(name):
        def decorate(fn):
            return guard(fn, module.__dict__[name], specs[name]["types"])
        return decorate

    namespace["__party_fast__"] = fast
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names and node.name in specs:
            marker = ast.Call(ast.Name("__party_fast__", ast.Load()), [ast.Constant(node.name)], [])
            node.decorator_list.insert(0, ast.copy_location(marker, node))
    ast.fix_missing_locations(tree)
    exec(compile(tree, path, "exec"), namespace)
