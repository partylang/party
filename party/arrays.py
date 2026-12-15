"""Functions that work on NumPy arrays, compiled when they are first called.

A loop over a NumPy array in plain Python is slow: every element becomes an
object on its way in and out. This module lets a boosted program (boost.py)
keep such loops as they are written:

    def longest_rise(prices: np.ndarray) -> int:
        best = run = 1
        for i in range(1, len(prices)):
            run = run + 1 if prices[i] > prices[i - 1] else 1
            if run > best:
                best = run
        return best

What kind of array a parameter gets is only known when the function is
called, so that is when it is compiled: once for each combination of element
type (float64, float32, int64, int32, uint8) and number of dimensions (one or
two) it is called with, and kept on disk after that. The function is rewritten for that
combination into the Python that Party compiles, with lists for arrays, and
checked by the same rules as every other function Party picks by itself
(auto.py).

What an array may be used for in such a function: reading and writing its
items (`a[i]`, `a[i, j]`, `a[i][j]`), `len`, `.shape[0]`, `.shape[1]`,
`.size`, going through it with `for`, `enumerate` and `zip`, `sum`, `min`,
`max` and `sorted` of one dimension, a row of two dimensions as an array of
one, passing it to another function of the module, and returning it. New
arrays come from `np.zeros`, `np.ones`, `np.empty`, their `_like` forms and
`.copy()`. `np.sqrt` and `np.abs` of a number, and `np.inf`, `np.nan`,
`np.pi` and `np.e`, are understood. Anything else that touches an array or
NumPy (slices, arithmetic on whole arrays, other NumPy functions) leaves the
function to CPython: those already run in NumPy's own compiled code.

The compiled code works on a copy of each array. When a call ends well, the
arrays it wrote into get their numbers back; when it raises, nothing was
changed and the Python function runs, so that NumPy decides what a division
by zero or an overflow gives. A number that Python would hand back as a NumPy
number (numpy.float64, numpy.int64, numpy.bool_) comes back as one.

At run time the compiled version is used when every array is a plain
numpy.ndarray of one of those types with one or two dimensions and at least
one item, and the other arguments have the types the function declares.

NumPy computes with float32, int32 and uint8 numbers its own way: a float32
sum is rounded to a float32 at every step, also when the other number is one
of Python's, and the integers wrap around. For functions that get such arrays
the kind of every number is worked out at every place in the function
(Narrow), and each operation is compiled the way NumPy does it, or, where
that cannot be told, the function stays with CPython for those arrays. These
are the rules of NumPy 2; with NumPy 1 only float64 and int64 are compiled.

Handing arrays over costs a few microseconds a call. For arrays of a few
numbers the first calls are timed, compiled and in Python by turns, and the
faster way is kept (dispatcher).
"""
import ast
import copy
import os
import sys
import threading
import time

from . import auto
from .ir import MOST_PARAMS

CODES = {"<f8": "d", "<i8": "q"}
NARROW_CODES = {"<f4": "f", "<i4": "i", "|u1": "B"}      # with NumPy 2 and later, whose rules for them these are
NAMES = {"d": "float64", "q": "int64", "f": "float32", "i": "int32", "B": "uint8"}
ELEMENT = {"d": "f8", "q": "i8", "f": "f4", "i": "i4", "B": "u1"}      # the kind of number an item is
FLOATING = "df"
WORDS = {c + n: NAMES[c] + ("[:]" if n == "1" else "[:, :]") for c in NAMES for n in "12"}
LISTS = {c + n: ("list[%s]" if n == "1" else "list[list[%s]]") % ("float" if c in FLOATING else "int") for c in NAMES for n in "12"}
# A number is one of these while the function runs. Python's own: pf a float, px a float that a
# float32 holds exactly (0.0, 0.5, inf), pi an int, pn a small int written in the source, pb a bool,
# py a number of which only that much is known. NumPy's: f8 f4 i8 i4 u1, b1 for what a comparison
# gives, n8 for a float64 or int64 of which only that much is known. "?" is anything.
PYTHONS = frozenset(("pf", "px", "pi", "pn", "pb", "py"))
NARROW = frozenset(("f4", "i4", "u1"))
ATOM_NAMES = {"f8": "float64", "f4": "float32", "i8": "int64", "i4": "int32", "u1": "uint8", "b1": "bool_"}
ATOM_TYPES = {"f8": "float", "f4": "float", "i8": "int", "i4": "int", "u1": "int"}
MAKERS = {"zeros": 0, "empty": 0, "ones": 1}
CONSTANTS = ("inf", "nan", "pi", "e")
NUMBERS = ("int", "float", "bool")
WHOLE = ("floor", "ceil", "trunc", "gcd", "lcm", "factorial", "isqrt", "comb", "perm")
TRUTHS = ("isnan", "isinf", "isfinite")
P, N, E = "P", "N", "E"         # a plain Python number, a NumPy number, one or the other
ARRAY = "the numbers of an array"

HELPERS = {
    "__party_sum_d": "def __party_sum_d(a: list[float]) -> float:\n    t = 0.0\n    for x in a:\n        t = t + x\n    return t\n",
    "__party_sum_q": "def __party_sum_q(a: list[int]) -> int:\n    t = 0\n    for x in a:\n        t = t + x\n    return t\n",
    "__party_sum_f": "def __party_sum_f(a: list[float]) -> float:\n    t = 0.0\n    for x in a:\n        t = __party_single(t + x)\n    return t\n",
    "__party_sum_i": "def __party_sum_i(a: list[int]) -> int:\n    t = 0\n    for x in a:\n        t = __party_i4(t + x)\n    return t\n",
    "__party_sum_B": "def __party_sum_B(a: list[int]) -> int:\n    t = 0\n    for x in a:\n        t = __party_u1(t + x)\n    return t\n",
    # NumPy lets an int32 or a uint8 wrap around where it does not fit. Compiled code does not:
    # it raises, and the call goes back to Python and NumPy.
    "__party_i4": "def __party_i4(x: int) -> int:\n    if x < -2147483648 or x > 2147483647:\n        raise OverflowError('does not fit in an int32')\n    return x\n",
    "__party_u1": "def __party_u1(x: int) -> int:\n    if x < 0 or x > 255:\n        raise OverflowError('does not fit in a uint8')\n    return x\n",
}
NEEDS = {"__party_sum_i": "__party_i4", "__party_sum_B": "__party_u1"}
# An array of two dimensions as one list: the number of columns first, then the rows one after the
# other. Item [i, j] is at i * columns + j + 1. The checks NumPy makes on i and j are made here.
HELPERS.update({
    "__party_cell": "def __party_cell(i: int, j: int, n: int, m: int) -> int:\n    if i < 0:\n        i += n\n    if j < 0:\n        j += m\n"
                    "    if i < 0 or i >= n or j < 0 or j >= m:\n        raise IndexError('index out of range')\n    return i * m + j + 1\n",
    "__party_row": "def __party_row(i: int, n: int, m: int) -> int:\n    if i < 0:\n        i += n\n    if i < 0 or i >= n:\n"
                   "        raise IndexError('index out of range')\n    return i * m + 1\n",
    "__party_rowcell": "def __party_rowcell(at: int, j: int, m: int) -> int:\n    if j < 0:\n        j += m\n    if j < 0 or j >= m:\n"
                       "        raise IndexError('index out of range')\n    return at + j\n",
    "__party_flat_d0": "def __party_flat_d0(n: int, m: int) -> list[float]:\n    if n <= 0 or m <= 0:\n        raise ValueError('an array of no items')\n    return [float(m)] + [0.0] * (n * m)\n",
    "__party_flat_d1": "def __party_flat_d1(n: int, m: int) -> list[float]:\n    if n <= 0 or m <= 0:\n        raise ValueError('an array of no items')\n    return [float(m)] + [1.0] * (n * m)\n",
    "__party_flat_q0": "def __party_flat_q0(n: int, m: int) -> list[int]:\n    if n <= 0 or m <= 0:\n        raise ValueError('an array of no items')\n    return [m] + [0] * (n * m)\n",
    "__party_flat_q1": "def __party_flat_q1(n: int, m: int) -> list[int]:\n    if n <= 0 or m <= 0:\n        raise ValueError('an array of no items')\n    return [m] + [1] * (n * m)\n",
})
for _c, _t in (("d", "float"), ("q", "int")):
    for _v in (0, 1):
        _value = f"{_v}.0" if _c == "d" else str(_v)
        HELPERS[f"__party_new1_{_c}{_v}"] = (
            f"def __party_new1_{_c}{_v}(n: int) -> list[{_t}]:\n    if n <= 0:\n        raise ValueError('an array of no items')\n"
            f"    return [{_value}] * n\n")
        HELPERS[f"__party_new2_{_c}{_v}"] = (
            f"def __party_new2_{_c}{_v}(n: int, m: int) -> list[list[{_t}]]:\n    if n <= 0 or m <= 0:\n"
            f"        raise ValueError('an array of no items')\n    return [[{_value}] * m for _ in range(n)]\n")


def stored_as(code):
    """'d' for the kinds kept as floats, 'q' for the kinds kept as ints."""
    return "d" if code in FLOATING else "q"


class Refused(Exception):
    """This function, for these arrays, stays with CPython. The message says why."""


def join(a, b):
    if a is None:
        return b
    if b is None or a == b:
        return a
    return E


class Instance:
    """One function rewritten for one combination of arrays."""

    def __init__(self, name, kinds):
        self.name = name
        self.kinds = kinds
        self.fn = None              # the rewritten function
        self.writes = {i for i, k in enumerate(kinds) if k in WORDS}    # until it is known: every array
        self.result = None          # ("none",) ("scalar", class) ("param", i) ("new", kind)
        self.uses = set()           # helpers, plain functions and other instances it calls, by name
        self.strict = True          # it handles NumPy's numbers: the rules that follow from that apply
        self.numpy = None           # "float32" ...: the NumPy number it returns, where that is not float64 or int64
        self.atoms = frozenset("?")     # the kinds of number it can return


class Module:
    """What arrays.py needs to know about one source file."""

    def __init__(self, source):
        self.tree = ast.parse(source)
        self.functions = {st.name: st for st in self.tree.body if isinstance(st, ast.FunctionDef)}
        self.np, self.typing, self.direct = set(), set(), set()
        self.has_math = False
        for st in self.tree.body:
            if isinstance(st, ast.Import):
                for a in st.names:
                    if a.name == "numpy":
                        self.np.add(a.asname or "numpy")
                    elif a.name == "numpy.typing" and a.asname:
                        self.typing.add(a.asname)
                    elif a.name == "math" and not a.asname:
                        self.has_math = True
            elif isinstance(st, ast.ImportFrom) and st.module in ("numpy", "numpy.typing"):
                for a in st.names:
                    if a.name in ("ndarray", "NDArray"):
                        self.direct.add(a.asname or a.name)
        self.constants = auto.constants_of(self.tree, self.functions)
        self.candidates = {name for name, fn in self.functions.items() if self.np and self.about_arrays(fn)}
        changed = bool(self.candidates)
        while changed:              # ... and a function that calls one of them
            changed = False
            for name, fn in self.functions.items():
                if name not in self.candidates and any(isinstance(n, ast.Name) and n.id in self.candidates
                                                       for st in fn.body for n in ast.walk(st)):
                    self.candidates.add(name)
                    changed = True
        # The functions that handle NumPy's numbers: they declare an array or use NumPy, or call one
        # that does. The others are in `candidates` only because a parameter does not say what it is.
        self.numeric = {name for name, fn in self.functions.items() if self.np and self.uses_numpy(fn)}
        changed = bool(self.numeric)
        while changed:
            changed = False
            for name, fn in self.functions.items():
                if name not in self.numeric and any(isinstance(n, ast.Name) and n.id in self.numeric for st in fn.body for n in ast.walk(st)):
                    self.numeric.add(name)
                    changed = True
        self.instances = {}
        self.classes = {}
        self.plain = None
        # Functions that methods.py makes out of methods: the lists they take in place of the object's
        # attributes may be changed, and into the ones that hold its numbers no NumPy number may go.
        self.writable = {}          # function name -> names of such parameters
        self.packed = {}            # function name -> the ones that hold its bools and strings
        # An attribute that is an int or a float may hold a NumPy number or one of Python's, and a method
        # may put either into it. Which it is, for each, is kept in a list of ints beside the numbers.
        self.tagged = {}            # function name -> the parameters that hold such attributes
        self.tags = {}              # function name -> ({(parameter, index): index of its tag}, the parameter the tags are in)

    def is_array(self, node):
        """Is this annotation a NumPy array?"""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                node = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return False
        if isinstance(node, ast.Subscript):
            node = node.value
        if isinstance(node, ast.Name):
            return node.id in self.direct
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return (node.attr == "ndarray" and node.value.id in self.np) or (node.attr == "NDArray" and node.value.id in self.typing)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name):
            return node.attr == "NDArray" and node.value.attr == "typing" and node.value.value.id in self.np
        return False

    def about_arrays(self, fn):
        """Could this function work on arrays? One that declares an array or uses NumPy, and, in a file
        that imports NumPy, one with a parameter that does not say what it is."""
        return any(p.annotation is None for p in fn.args.args) or self.uses_numpy(fn)

    def uses_numpy(self, fn):
        if any(self.is_array(p.annotation) for p in fn.args.args) or self.is_array(fn.returns):
            return True
        return any(isinstance(n, ast.Name) and n.id in self.np for st in fn.body for n in ast.walk(st))

    def busy(self):
        """The functions that do enough for a call into compiled code to pay: those that loop, or go
        through something with sum(), min(), max() or sorted(), and those that call one of them."""
        def loops(fn):
            return auto.works(fn) or any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("sum", "min", "max", "sorted", "any", "all")
                and len(n.args) == 1 for n in ast.walk(fn))
        found = {name for name, fn in self.functions.items() if loops(fn)}
        changed = True
        while changed:
            changed = False
            for name, fn in self.functions.items():
                if name not in found and any(isinstance(n, ast.Name) and (n.id in found or n.id == name) and isinstance(n.ctx, ast.Load)
                                             for st in fn.body for n in ast.walk(st)):
                    found.add(name)
                    changed = True
        return found

    def takes(self, fn):
        """For each parameter: "array", "open" (it does not say: an array or a number, whatever it is
        called with), the type it declares, or None for a type Party cannot pass."""
        state = self.writable.get(fn.name, ())
        return ["open" if p.annotation is None else "array" if self.is_array(p.annotation) else
                ast.unparse(p.annotation) if p.arg in state else auto.type_name(p.annotation) for p in fn.args.args]

    def plain_functions(self):
        """{name: what it calls} for the other functions of the file that Party can compile as they are."""
        if self.plain is None:
            rest = {name: fn for name, fn in self.functions.items() if name not in self.candidates}
            calls = {}
            for name, fn in rest.items():
                why, called = auto.problem(fn, rest, self.constants, self.has_math)
                if not why:
                    calls[name] = called
            changed = True
            while changed:
                changed = False
                for name in list(calls):
                    if any(c not in calls for c in calls[name]):
                        del calls[name]
                        changed = True
            self.plain = calls
        return self.plain

    def instance(self, name, kinds, flat=False):
        """The function `name` rewritten for these arrays (a kind such as "d1" for every parameter
        that is an array, None for the others). With `flat`, arrays of two dimensions are kept as
        one list and not as a list of rows. Raises Refused."""
        key = (name, kinds, flat)
        found = self.instances.get(key)
        if found is not None:
            if isinstance(found, Refused):
                raise found
            return found            # also one that is still being made: a function that calls itself
        fn = self.functions[name]
        made = self.instances[key] = Instance(name + "__" + "_".join(k or "x" for k in kinds) + ("__f" if flat else ""), kinds)
        if len(kinds) != len(fn.args.args):
            self.instances[key] = Refused("it is called with another number of arguments")
            raise self.instances[key]
        try:
            Rewriter(self, fn, made, flat=flat).run()
        except Refused as why:
            self.instances[key] = why
            raise
        return made

    def scalar_class(self, name, classes):
        """P, N or E for what the plain function `name` returns when its arguments are of these classes."""
        key = (name, classes)
        if key not in self.classes:
            self.classes[key] = E       # while it is being worked out: a function that calls itself
            fn = self.functions[name]
            look = Classes(self, fn, {}, dict(zip((p.arg for p in fn.args.args), classes)))
            look.run()
            out = None
            for cls in look.returned():
                out = join(out, cls)
            self.classes[key] = out or P
        return self.classes[key]

    def derived(self, name, kinds):
        """(source, name of the compiled function, positions of the arrays it writes into, what it
        returns, whether it handles NumPy's numbers, whether arrays of two dimensions are kept as
        one list) for a call of `name` from Python with these arguments. Raises Refused."""
        try:        # as one list if every use of them allows it: no list for every row to make and to copy
            return self.put_together(name, kinds, True) + (True,)
        except Refused:
            return self.put_together(name, kinds, False) + (False,)

    def put_together(self, name, kinds, flat):
        root = self.instance(name, kinds, flat)
        result = root.result
        export = root
        if result[0] == "scalar":
            if result[1] == P:
                result = ("plain",)
            elif result[1] == N:
                result = ("numpy", root.numpy)
            else:                   # some returns give a NumPy number and some a plain one: say which
                export = Instance(root.name + "__t", kinds)
                Rewriter(self, self.functions[name], export, tagged=True, flat=flat).run()
                result = ("tagged", root.numpy)
        parts, seen, todo = [], set(), [export]
        plain = self.plain_functions()
        while todo:
            item = todo.pop()
            if item.name in seen:
                continue
            seen.add(item.name)
            parts.append(ast.unparse(item.fn))
            for used in sorted(item.uses, key=lambda u: u.name if isinstance(u, Instance) else u):      # the same order every run: the text decides whether it is compiled again
                if isinstance(used, Instance):
                    todo.append(used)
                elif used in HELPERS:
                    for helper in (used, NEEDS.get(used)):
                        if helper and helper not in seen:
                            seen.add(helper)
                            parts.append(HELPERS[helper].rstrip("\n"))
                elif used not in seen:
                    stack = [used]
                    while stack:
                        one = stack.pop()
                        if one in seen:
                            continue
                        if one not in plain:
                            raise Refused(f"it calls {one}(), which stays with CPython")
                        seen.add(one)
                        parts.append(ast.unparse(self.functions[one]))
                        stack.extend(plain[one])
        head = ["import math"] + [ast.unparse(st) for st in self.constants.values()]
        return "\n\n".join(head + parts) + "\n", export.name, sorted(root.writes), result, root.strict


def index_parts(node):
    """The index expressions of a subscript: [i] for a[i], [i, j] for a[i, j]."""
    return list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]


class Scope:
    """Which names of a function are arrays. Shared by the rewriting and by the look at what is returned."""

    def __init__(self, module, fn, kinds):
        self.module, self.fn = module, fn
        self.arrays = {}            # name -> kind
        self.origin = {}            # name -> position of the parameter its numbers belong to, or None
        self.rows = set()           # names that are a row of an array of two dimensions
        self.row_base = {}          # such a name -> the array it is a row of; None if of more than one
        self.flat = False           # arrays of two dimensions as one list (set by the Rewriter)
        self.params = [p.arg for p in fn.args.args]
        self.types = None           # name -> "int", "float" or "bool"; "?" when it is not one thing
        self.given = {}             # the same for the parameters that are numbers
        self.kinds = kinds
        self.items = {}             # a parameter that is a list of numbers -> "int", "float" or "bool"
        for p in fn.args.args:
            said = auto.type_name(p.annotation) or ""
            if said.startswith("list[") and said[5:-1] in NUMBERS:
                self.items[p.arg] = said[5:-1]
        for p, kind in zip(fn.args.args, kinds):
            said = kind if kind not in WORDS else None
            said = ATOM_TYPES.get(said, said) or auto.type_name(p.annotation)
            if said in NUMBERS:
                self.given[p.arg] = said
        for i, (p, kind) in enumerate(zip(self.params, kinds)):
            if kind in WORDS:
                self.arrays[p] = kind
                self.origin[p] = i

    def kind(self, node):
        """The kind of an expression that is an array, or None: a name, or a row of two dimensions."""
        if isinstance(node, ast.Name):
            return self.arrays.get(node.id)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and not isinstance(node.slice, (ast.Slice, ast.Tuple)):
            whole = self.arrays.get(node.value.id)
            if whole and whole[1] == "2":
                return whole[0] + "1"
        return None

    def base(self, node):
        """The name an array expression belongs to."""
        return node.id if isinstance(node, ast.Name) else node.value.id

    def numpy_call(self, node):
        """'zeros' for np.zeros(...), or None."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) \
                and node.func.value.id in self.module.np:
            return node.func.attr
        return None

    def element_type(self, call):
        """'d' or 'q' for the dtype= of a call that makes an array."""
        chosen = "d"
        for kw in call.keywords:
            if kw.arg != "dtype":
                raise Refused(f"np.{call.func.attr}() with {kw.arg}=")
            v = kw.value
            name = v.id if isinstance(v, ast.Name) else v.attr if isinstance(v, ast.Attribute) and self.numpy_owner(v) else None
            chosen = {"float": "d", "float64": "d", "int": "q", "int64": "q", "float32": "f", "int32": "i", "uint8": "B"}.get(name)
            if chosen is None or (chosen in "fiB" and isinstance(v, ast.Name)):
                raise Refused("an array of a type Party does not compile")
        return chosen

    def numpy_owner(self, node):
        return isinstance(node.value, ast.Name) and node.value.id in self.module.np

    def made(self, value):
        """(kind, origin, is a row) if this expression gives an array, or None."""
        direct = self.kind(value)
        if direct and isinstance(value, ast.Subscript):
            return direct, self.origin.get(value.value.id), True
        call = self.numpy_call(value)
        if call in MAKERS and len(value.args) == 1:
            shape = value.args[0]
            two = isinstance(shape, ast.Tuple)
            if two and len(shape.elts) != 2:
                raise Refused("an array of more than two dimensions")
            return self.element_type(value) + ("2" if two else "1"), None, False
        if call and call.endswith("_like") and call[:-5] in MAKERS and len(value.args) == 1 and not value.keywords:
            like = self.kind(value.args[0])
            if like:
                return like, None, False
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "copy" \
                and not value.args and not value.keywords:
            like = self.kind(value.func.value)
            if like:
                return like, None, False
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in self.module.candidates \
                and value.func.id not in self.arrays and not value.keywords:
            try:
                callee = self.module.instance(value.func.id, self.call_kinds(value.func.id, value.args), self.flat)
            except Refused:
                return None
            if callee.result and callee.result[0] == "new":
                return callee.result[1], None, False
        return None

    def add(self, name, found):
        kind, origin, row = found
        if name in self.arrays:
            if self.arrays[name] != kind or self.origin.get(name) != origin:
                raise Refused(f"'{name}' is more than one array")
            return False
        self.arrays[name] = kind
        self.origin[name] = origin
        if row:
            self.rows.add(name)
        return True

    def find(self):
        """Fills in the arrays that the function makes or takes rows of."""
        changed = True
        while changed:
            changed = False
            for node in auto.own(self.fn):
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    found = self.made(node.value)
                    if found:
                        changed |= self.add(node.targets[0].id, found)
                        if found[2]:
                            self.belongs(node.targets[0].id, node.value.value.id)
                elif isinstance(node, (ast.For, ast.comprehension)):
                    for target, source in self.pairs(node.target, node.iter):
                        whole = self.arrays.get(source.id) if isinstance(source, ast.Name) else None
                        if whole and whole[1] == "2" and isinstance(target, ast.Name):
                            changed |= self.add(target.id, (whole[0] + "1", self.origin.get(source.id), True))
                            self.belongs(target.id, source.id)

    def belongs(self, row, base):
        self.row_base[row] = base if self.row_base.get(row, base) == base else None

    def call_kinds(self, name, args):
        """What a call of another function of the file passes it: the kind of every array, and the
        type of every number that goes to a parameter which does not say what it is."""
        fn = self.module.functions[name]
        takes = self.module.takes(fn)
        if len(takes) != len(args):
            raise Refused(f"a call of {name}() with another number of arguments")
        kinds = []
        for arg, how in zip(args, takes):
            kind = self.kind(arg)
            if kind or how != "open":
                kinds.append(kind)
                continue
            said = self.type_of(arg)
            if said not in NUMBERS:
                raise Refused(f"it passes {name}() something Party cannot tell the type of")
            kinds.append(said)
        return tuple(kinds)

    def type_of(self, node):
        """"int", "float" or "bool" for an expression that is certainly that, else None."""
        if self.types is None:
            self.types = {}
            for _ in range(20):
                before = dict(self.types)
                for st in auto.own(self.fn):
                    if isinstance(st, ast.Assign):
                        for t in st.targets:
                            self.note(t, st.value)
                    elif isinstance(st, ast.AnnAssign) and st.value is not None:
                        self.note(st.target, st.value)
                    elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                        self.say(st.target.id, self.type_of(ast.BinOp(st.target, st.op, st.value)))
                    elif isinstance(st, (ast.For, ast.comprehension)):
                        for target, source in self.pairs(st.target, st.iter):
                            if isinstance(target, ast.Name):
                                self.say(target.id, self.item_type(source))
                        if isinstance(st.iter, ast.Call) and isinstance(st.iter.func, ast.Name) and st.iter.func.id == "enumerate" \
                                and isinstance(st.target, ast.Tuple) and isinstance(st.target.elts[0], ast.Name):
                            self.say(st.target.elts[0].id, "int")
                if self.types == before:
                    break
        if isinstance(node, ast.Constant):
            return type(node.value).__name__ if type(node.value) in (int, float, bool) else None
        if isinstance(node, ast.Name):
            if node.id in self.given:
                return self.given[node.id]
            found = self.types.get(node.id)
            return found if found in NUMBERS else None
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "shape" and self.kind(node.value.value):
                return "int"
            if isinstance(node.value, ast.Name) and node.value.id in self.items and not isinstance(node.slice, ast.Slice):
                return self.items[node.value.id]        # an item of a list parameter that says what it holds
            name = node.value
            parts = index_parts(node)
            if isinstance(name, ast.Subscript):
                parts = index_parts(name) + parts
                name = name.value
            if isinstance(name, ast.Name) and name.id in self.arrays and len(parts) == int(self.arrays[name.id][1]) \
                    and not any(isinstance(part, ast.Slice) for part in parts):
                return "float" if self.arrays[name.id][0] in FLOATING else "int"
            return None
        if isinstance(node, ast.BinOp):
            a, b = self.type_of(node.left), self.type_of(node.right)
            if a is None or b is None:
                return None
            if isinstance(node.op, ast.Div) or "float" in (a, b):
                return "float"
            return "int" if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)) else None
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return "bool"
            inner = self.type_of(node.operand)
            return "int" if inner == "bool" else inner
        if isinstance(node, ast.Compare):
            return "bool"
        if isinstance(node, ast.IfExp):
            a, b = self.type_of(node.body), self.type_of(node.orelse)
            return a if a == b else None
        if isinstance(node, ast.Attribute):
            if self.kind(node.value) and node.attr in ("size", "ndim"):
                return "int"
            if isinstance(node.value, ast.Name) and (node.value.id == "math" or node.value.id in self.module.np) and node.attr in CONSTANTS + ("tau",):
                return "float"
            return None
        if isinstance(node, ast.Call) and not node.keywords:
            f, args = node.func, node.args
            if isinstance(f, ast.Name):
                if f.id in ("len", "int", "ord") or (f.id == "round" and len(args) == 1):
                    return "int"
                if f.id in ("float", "bool"):
                    return f.id
                if f.id == "abs" and len(args) == 1:
                    inner = self.type_of(args[0])
                    return "int" if inner == "bool" else inner
                if f.id in ("min", "max") and len(args) > 1:
                    found = {self.type_of(a) for a in args}
                    return found.pop() if len(found) == 1 else None
                if f.id in ("min", "max", "sum") and len(args) == 1 and self.kind(args[0]):
                    return "float" if self.kind(args[0])[0] in FLOATING else "int"
                if f.id in self.module.functions and f.id not in self.module.candidates:
                    said = auto.type_name(self.module.functions[f.id].returns)
                    return said if said in NUMBERS else None
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                if f.value.id == "math":
                    return "int" if f.attr in WHOLE else "bool" if f.attr in TRUTHS else "float"
                if f.value.id in self.module.np and f.attr == "sqrt":
                    return "float"
                if f.value.id in self.module.np and f.attr in ("abs", "fabs") and len(args) == 1:
                    return self.type_of(args[0])
        return None

    def item_type(self, source):
        """The type of what a loop over this gives, if that is certain."""
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Name) and source.func.id == "range":
            return "int"
        kind = self.kind(source)
        if kind and kind[1] == "1":
            return "float" if kind[0] in FLOATING else "int"
        return None

    def note(self, target, value):
        if isinstance(target, ast.Name):
            self.say(target.id, self.type_of(value))
        elif isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
            for t, v in zip(target.elts, value.elts):
                self.note(t, v)
        elif isinstance(target, ast.Tuple):     # rows, columns = g.shape: ints; anything else taken apart: not known
            shape = isinstance(value, ast.Attribute) and value.attr == "shape" and bool(self.kind(value.value))
            for t in target.elts:
                if isinstance(t, ast.Name):
                    self.say(t.id, "int" if shape else None)

    def say(self, name, said):
        if name in self.arrays or name in self.given:
            return
        have = self.types.get(name)
        if said is None:
            if have is None and name not in self.types:
                self.types[name] = None         # not known yet: a later round may tell
            return
        if have is None:
            self.types[name] = said
        elif have != said:
            self.types[name] = "?"

    @staticmethod
    def pairs(target, source):
        """(target, what it goes through) for a loop: also inside enumerate() and zip()."""
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Name) and isinstance(target, ast.Tuple):
            if source.func.id == "enumerate" and len(source.args) == 1 and len(target.elts) == 2:
                return [(target.elts[1], source.args[0])]
            if source.func.id == "zip" and len(source.args) == len(target.elts):
                return list(zip(target.elts, source.args))
        return [(target, source)]


class Classes:
    """Works out, for a function, whether each number it handles is a plain Python number (P), a
    NumPy number (N) or one or the other depending on the path taken (E). An item read from an array
    is a NumPy number, and so is the result of arithmetic with one; a literal, a length or the result
    of int(), float() or a math function is a plain one. Every assignment to a name counts, wherever
    it is, and the items of a list are all taken to be of one class. Saying E too often only makes a
    result come back as a NumPy number that Python would have handed back plain."""

    kind = Scope.kind           # an expression that is an array: needs only self.arrays

    def __init__(self, module, fn, arrays, given, scope=None):
        self.module, self.fn, self.arrays, self.scope = module, fn, arrays, scope
        self.names = dict(given)        # name -> class of the number it holds
        self.depth = {}                 # name -> 1 for a list of numbers, 2 for a list of lists
        self.parent = {}                # cells: one for the numbers inside each list
        self.cells = {}
        self.changed = False
        for p in fn.args.args:
            if p.arg not in arrays:
                self.names.setdefault(p.arg, P)
                said = auto.type_name(p.annotation) or (ast.unparse(p.annotation) if p.annotation is not None else "")
                if said.startswith("list"):
                    self.depth[p.arg] = said.count("list[")
                    self.cells[("name", p.arg)] = E if p.arg in module.tagged.get(fn.name, ()) else P

    def root(self, c):
        while c in self.parent:
            c = self.parent[c]
        return c

    def merge(self, a, b):
        a, b = self.root(a), self.root(b)
        if a == b:
            return a
        if b == ARRAY:
            a, b = b, a
        both = join(self.cells.get(a), self.cells.get(b))
        self.parent[b] = a
        if a != ARRAY:
            self.cells[a] = both
        self.changed = True
        return a

    def put(self, c, cls):
        c = self.root(c)
        if c == ARRAY or cls is None:
            return
        both = join(self.cells.get(c), cls)
        if both != self.cells.get(c):
            self.cells[c] = both
            self.changed = True

    def inside(self, c):
        """The class of the numbers in a cell; E for something that is not known to be a list."""
        if c is None:
            return E
        c = self.root(c)
        return N if c == ARRAY else self.cells.get(c)

    def bind(self, target, value):
        cls, c, depth = value
        if isinstance(target, ast.Name):
            name = target.id
            if name in self.arrays:
                return
            if depth:
                if self.depth.get(name, 0) < depth:
                    self.depth[name] = depth
                    self.changed = True
                self.merge(("name", name), c)
            else:
                both = join(self.names.get(name), cls)
                if both != self.names.get(name):
                    self.names[name] = both
                    self.changed = True
        elif isinstance(target, (ast.Tuple, ast.List)):
            for t in target.elts:       # taken apart: each part is one level down, or unknown
                self.bind(t, (self.inside(c), c, depth - 1) if depth > 1 else (self.inside(c) if depth else E, None, 0))
        elif isinstance(target, ast.Subscript):
            _, holder, held = self.expr(target.value)
            if held:
                if depth:
                    self.merge(holder, c)
                else:
                    self.put(holder, cls)

    def items(self, node):
        """What a loop over this expression gives; a list of those for enumerate() and zip()."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "range":
                return P, None, 0
            if node.func.id == "enumerate" and len(node.args) == 1:
                return [(P, None, 0), self.items(node.args[0])]
            if node.func.id == "zip":
                return [self.items(a) for a in node.args]
        return self.down(self.expr(node))

    def down(self, value):
        """An item of a list or an array."""
        _, c, depth = value
        if depth > 1:
            return None, c, depth - 1
        return (self.inside(c) if depth else E), None, 0

    def loop(self, target, node):
        got = self.items(node)
        if isinstance(got, list):
            if isinstance(target, ast.Tuple) and len(target.elts) == len(got):
                for t, one in zip(target.elts, got):
                    self.bind(t, one if isinstance(one, tuple) else (E, None, 0))
            else:
                self.bind(target, (E, None, 0))
        else:
            self.bind(target, got)

    @staticmethod
    def arithmetic(classes):
        for cls in (N, E, P):
            if cls in classes:
                return cls
        return None

    def collect(self, c, value):
        """Puts a value into the list whose cell is c. Returns the depth of the list."""
        cls, inner, depth = value
        if depth:
            self.merge(c, inner)
        else:
            self.put(c, cls)
        return depth + 1

    def expr(self, node):
        """(class if it is a number, cell of its numbers if it is a list or an array, how deep)."""
        if isinstance(node, ast.Constant):
            return P, None, 0
        if isinstance(node, ast.Name):
            if node.id in self.arrays:
                return None, ARRAY, int(self.arrays[node.id][1])
            depth = self.depth.get(node.id, 0)
            if depth:
                return None, ("name", node.id), depth
            return self.names.get(node.id), None, 0
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
                return P, None, 0
            value = self.expr(node.value)
            if value[2] and isinstance(node.slice, ast.Tuple):      # a[i, j]
                return self.inside(value[1]), None, 0
            if value[2] and isinstance(node.slice, ast.Slice):
                return value
            return self.down(value)
        if isinstance(node, ast.BinOp):
            left, right = self.expr(node.left), self.expr(node.right)
            if left[2] or right[2]:         # a list repeated, or two put together
                c = left[1] if left[2] else right[1]
                if left[2] and right[2]:
                    c = self.merge(left[1], right[1])
                return None, c, max(left[2], right[2])
            return self.arithmetic((left[0], right[0])), None, 0
        if isinstance(node, ast.UnaryOp):
            return (P, None, 0) if isinstance(node.op, ast.Not) else (self.expr(node.operand)[0], None, 0)
        if isinstance(node, ast.Compare):
            return self.arithmetic([self.expr(x)[0] for x in [node.left] + node.comparators]), None, 0
        if isinstance(node, ast.BoolOp):
            out = None
            for v in node.values:
                out = join(out, self.expr(v)[0])
            return out, None, 0
        if isinstance(node, ast.IfExp):
            a, b = self.expr(node.body), self.expr(node.orelse)
            if a[2] and b[2]:
                return None, self.merge(a[1], b[1]), max(a[2], b[2])
            return join(a[0], b[0]), None, 0
        if isinstance(node, (ast.List, ast.Tuple)):
            c, depth = ("made", id(node)), 1
            for e in node.elts:
                depth = max(depth, self.collect(c, self.expr(e)))
            return None, c, depth
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            for gen in node.generators:
                self.loop(gen.target, gen.iter)
            c = ("made", id(node))
            return None, c, self.collect(c, self.expr(node.elt))
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.Attribute):
            return P, None, 0           # math.pi, np.inf, a.size
        return E, None, 0

    def call(self, node):
        f, args = node.func, node.args
        if isinstance(f, ast.Name):
            name = f.id
            if name in ("len", "int", "float", "bool", "ord", "str", "repr", "round", "any", "all", "range"):
                return P, None, 0
            if name == "abs" and len(args) == 1:
                return self.expr(args[0])[0], None, 0
            if name in ("min", "max", "sum") and len(args) == 1:
                return self.down(self.expr(args[0]))[0], None, 0
            if name in ("min", "max"):
                out = None
                for a in args:
                    out = join(out, self.expr(a)[0])
                return out, None, 0
            if name in ("sorted", "list", "reversed") and len(args) == 1:
                value = self.expr(args[0])
                return (None, value[1], 1) if value[2] else (None, ("made", id(node)), 1)
            if name in self.module.candidates:
                try:
                    result = self.module.instance(name, self.scope.call_kinds(name, args), self.scope.flat).result
                except (Refused, AttributeError):       # also when looking at a function that has no arrays of its own
                    return E, None, 0
                if result is None:          # the function being looked at, calling itself: nothing is known yet
                    return None, None, 0
                if result[0] == "scalar":
                    return result[1], None, 0
                return (None, ARRAY, int(result[1][1])) if result[0] == "new" else (E, None, 0)
            if name in self.module.functions:
                return self.module.scalar_class(name, tuple(self.expr(a)[0] or P for a in args)), None, 0
            return E, None, 0
        if isinstance(f, ast.Attribute):
            if isinstance(f.value, ast.Name) and f.value.id == "math":
                return P, None, 0
            if isinstance(f.value, ast.Name) and f.value.id in self.module.np:
                return (N, None, 0) if f.attr in ("sqrt", "abs", "fabs") else (E, None, 0)
            holder = self.expr(f.value)
            if holder[2]:
                if f.attr in ("append", "insert") and args:
                    self.collect(holder[1], self.expr(args[-1]))
                    return P, None, 0
                if f.attr == "extend" and args:
                    more = self.expr(args[0])
                    if more[2]:
                        self.merge(holder[1], more[1])
                    else:
                        self.put(holder[1], E)
                    return P, None, 0
                if f.attr == "pop":
                    return self.down(holder)
                if f.attr == "copy":
                    return holder
                if f.attr in ("index", "count"):
                    return P, None, 0
        return E, None, 0

    def run(self):
        for _ in range(40):
            self.changed = False
            for node in auto.own(self.fn):
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        self.assign(t, node.value)
                elif isinstance(node, ast.AnnAssign) and node.value is not None:
                    self.bind(node.target, self.expr(node.value))
                elif isinstance(node, ast.AugAssign):
                    target, value = self.expr(node.target), self.expr(node.value)
                    if target[2]:           # a list made longer
                        if value[2]:
                            self.merge(target[1], value[1])
                    else:
                        self.bind(node.target, (self.arithmetic((target[0], value[0])), None, 0))
                elif isinstance(node, ast.For):
                    self.loop(node.target, node.iter)
                elif isinstance(node, ast.Expr):
                    self.expr(node.value)
            if not self.changed:
                break

    def assign(self, target, value):
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
            for t, v in zip(target.elts, value.elts):       # a, b = x, y
                self.assign(t, v)
        else:
            self.bind(target, self.expr(value))

    def returns(self):
        return [node for node in auto.own(self.fn) if isinstance(node, ast.Return) and node.value is not None
                and not (isinstance(node.value, ast.Constant) and node.value.value is None)]

    def returned(self):
        """The class of each `return value` of the function, in the order of returns()."""
        return [self.expr(node.value)[0] or P for node in self.returns()]


def exact_single(value):
    """Does a float32 hold this float exactly?"""
    import struct
    try:
        return value != value or struct.unpack("f", struct.pack("f", value))[0] == value
    except OverflowError:
        return False


FLOAT_ATOMS = frozenset(("pf", "px", "f8", "f4"))
BITS = (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)


def promoted(a, b):
    """The kind of number NumPy gives for an operation on two numbers of these kinds; None where
    that depends on what is not known. Python's own numbers take the kind of a NumPy number they
    meet, except that a Python float turns a NumPy integer into a float64."""
    weak_a, weak_b = a in PYTHONS, b in PYTHONS
    if weak_a and weak_b:
        if "py" in (a, b):
            return "py"
        return "pf" if (a in FLOAT_ATOMS or b in FLOAT_ATOMS) else "pi"
    if weak_a or weak_b:
        weak, other = (a, b) if weak_a else (b, a)
        if other == "n8":
            return "n8"
        if other in ("f8", "f4"):
            return other
        if weak == "py":
            return None
        if weak in ("pf", "px"):
            return "f8"
        return "i8" if other == "b1" else other
    if "n8" in (a, b):
        other = b if a == "n8" else a
        return "f8" if other in ("f8", "f4") else "n8" if other == "n8" else None
    if "f8" in (a, b):
        return "f8"
    if "f4" in (a, b):
        return "f4" if (b if a == "f4" else a) in ("f4", "u1", "b1") else "f8"
    for kind in ("i8", "i4", "u1", "b1"):
        if kind in (a, b):
            return kind
    return None


class Narrow:
    """Which kind of number every value of a function is, at every place in it: needed where arrays
    of float32, int32 or uint8 are involved, because NumPy does the arithmetic of those its own way.
    A float32 sum is rounded to a float32 after every step, also when the other number is one of
    Python's; an int32 or a uint8 wraps around. The result is, for every operation, how the compiled
    code has to do it (`recipes`), or that it cannot: then the function stays with CPython for these
    arrays. Unlike Classes, this follows the order of the statements: `t = 0.0` followed by a loop
    that adds float32 items leaves `t` a float32 if the loop is sure to run."""

    def __init__(self, rewriter, lenient=False):
        self.module, self.scope, self.look, self.fn = rewriter.module, rewriter.scope, rewriter.look, rewriter.original
        self.lenient = lenient          # only asked what the function returns: nothing is refused
        self.items = {}                 # cell of a list -> the kinds of number in it
        self.alias = {}                 # a name given sorted(a), list(a) ...: the kind of the items of a
        self.recipes = {}               # id of an expression or statement -> how to compute it; None: it cannot be
        self.returned = frozenset()     # the kinds of number the function can return
        self.changed = False
        self.loops = []
        stores = {}
        for node in auto.own(self.fn):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                stores[node.id] = stores.get(node.id, 0) + 1
        self.positive = set()           # names that hold the length of an array, which is never 0
        for node in auto.own(self.fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                for name, value in Rewriter.simple(node.targets[0], node.value) or self.shape_pair(node):
                    if stores.get(name) == 1 and (value is None or self.is_length(value)):
                        self.positive.add(name)

    def shape_pair(self, node):
        target, value = node.targets[0], node.value
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Attribute) and value.attr == "shape" and self.scope.kind(value.value):
            return [(t.id, None) for t in target.elts if isinstance(t, ast.Name)]
        return []

    def is_length(self, node):
        scope = self.scope
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len" and len(node.args) == 1:
            return bool(scope.kind(node.args[0]))
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            return bool(scope.kind(node.value.value))
        return isinstance(node, ast.Attribute) and node.attr == "size" and bool(scope.kind(node.value))

    # ---- the walk over the statements

    def run(self):
        start = {}
        for p, kind in zip(self.fn.args.args, self.scope.kinds):
            if kind in WORDS:
                continue
            said = kind or auto.type_name(p.annotation)
            start[p.arg] = frozenset((kind,)) if kind in ATOM_TYPES else frozenset(({"float": "pf", "int": "pi", "bool": "pb"}.get(said, "?"),))
        for _ in range(12):
            self.changed = False
            self.returned = frozenset()
            self.block(self.fn.body, dict(start))
            if not self.changed:
                break

    @staticmethod
    def joined(envs):
        envs = [e for e in envs if e is not None]
        if not envs:
            return None
        out = {}
        for env in envs:
            for name, atoms in env.items():
                out[name] = out.get(name, frozenset()) | atoms
        return out

    def block(self, body, env):
        for st in body:
            if env is None:
                break
            env = self.statement(st, env)
        return env

    def statement(self, st, env):
        if isinstance(st, ast.Assign):
            pairs = []
            for target in st.targets:
                simple = Rewriter.simple(target, st.value)
                pairs += [(ast.Name(name, ast.Store()), value) for name, value in simple] if simple and isinstance(target, ast.Tuple) else [(target, st.value)]
            values = [(target, value, self.expr(value, env)) for target, value in pairs]
            for target, value, atoms in values:
                self.bind(target, value, atoms, env)
        elif isinstance(st, ast.AnnAssign) and st.value is not None:
            self.bind(st.target, st.value, self.expr(st.value, env), env)
        elif isinstance(st, ast.AugAssign):
            atoms = self.binary(st, st.op, self.expr(st.target, env), self.expr(st.value, env))
            self.bind(st.target, None, atoms, env)
        elif isinstance(st, (ast.For, ast.While)):
            return self.loop(st, env)
        elif isinstance(st, ast.If):
            self.expr(st.test, env)
            return self.joined([self.block(st.body, dict(env)), self.block(st.orelse, dict(env))])
        elif isinstance(st, ast.Return):
            if st.value is not None and not self.scope.kind(st.value):
                self.returned |= self.expr(st.value, env)
            return None
        elif isinstance(st, ast.Raise):
            return None
        elif isinstance(st, ast.Break):
            self.loops[-1][0].append(dict(env))
            return None
        elif isinstance(st, ast.Continue):
            self.loops[-1][1].append(dict(env))
            return None
        elif isinstance(st, ast.Expr):
            self.expr(st.value, env)
        elif isinstance(st, ast.Assert):
            self.expr(st.test, env)
        return env

    def loop(self, st, env):
        once = False
        if isinstance(st, ast.For):
            once = self.runs(st.iter)
        else:
            self.expr(st.test, env)
        head = dict(env)
        for _ in range(8):
            inside = dict(head)
            if isinstance(st, ast.For):
                self.targets(st.target, st.iter, inside)
            else:
                self.expr(st.test, inside)
            self.loops.append(([], []))
            out = self.block(st.body, inside)
            breaks, continues = self.loops.pop()
            again = self.joined([env, out] + continues)
            if again == head:
                break
            head = again
        normal = self.joined(([] if once else [env]) + [out] + continues)
        if st.orelse and normal is not None:
            normal = self.block(st.orelse, normal)
        return self.joined([normal] + breaks)

    def runs(self, source):
        """Is a loop over this sure to run at least once? Arrays are never empty here."""
        scope = self.scope
        if scope.kind(source):
            return True
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Name) and not source.keywords:
            if source.func.id in ("enumerate", "zip") and source.args:
                return all(self.runs(a) for a in source.args)
            if source.func.id == "range" and len(source.args) == 1:
                bound = source.args[0]
                return self.is_length(bound) or (isinstance(bound, ast.Name) and bound.id in self.positive)
        return False

    def targets(self, target, source, env):
        for one, what in Scope.pairs(target, source):
            if isinstance(one, ast.Name) and one.id not in self.scope.arrays:
                env[one.id] = self.elements(what, env)
            elif isinstance(one, ast.Tuple):
                for t in one.elts:
                    if isinstance(t, ast.Name):
                        env[t.id] = frozenset("?")
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Name) and source.func.id == "enumerate" \
                and isinstance(target, ast.Tuple) and isinstance(target.elts[0], ast.Name):
            env[target.elts[0].id] = frozenset(("pi",))

    def bind(self, target, value, atoms, env):
        look = self.look
        if isinstance(target, ast.Name):
            name = target.id
            if name in self.scope.arrays:
                return
            if look.depth.get(name):
                self.put(look.root(("name", name)), self.elements(value, env) if value is not None else atoms)
                if value is not None and isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
                        and value.func.id in ("sorted", "list", "reversed") and value.args and self.scope.kind(value.args[0]):
                    self.alias[name] = ELEMENT[self.scope.kind(value.args[0])[0]]
            else:
                env[name] = atoms
        elif isinstance(target, ast.Subscript):
            holder = look.expr(target.value)
            if holder[2] and look.root(holder[1]) != ARRAY:
                self.put(look.root(holder[1]), self.elements(value, env) if value is not None and look.expr(value)[2] else atoms)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for t in target.elts:
                self.bind(t, None, frozenset("?"), env)

    def put(self, cell, atoms):
        have = self.items.get(cell, frozenset())
        if not atoms <= have:
            self.items[cell] = have | atoms
            self.changed = True

    def elements(self, node, env):
        """The kinds of the numbers in something that holds numbers: an array, a list, a range."""
        scope, look = self.scope, self.look
        kind = scope.kind(node)
        if kind:
            return frozenset((ELEMENT[kind[0]],))
        if isinstance(node, ast.Name):
            if node.id in self.alias:
                return frozenset((self.alias[node.id],))
            return self.items.get(look.root(("name", node.id)), frozenset())
        if isinstance(node, (ast.List, ast.Tuple)):
            out = frozenset()
            for e in node.elts:
                out |= self.elements(e, env) if look.expr(e)[2] else self.expr(e, env)
            return out
        if isinstance(node, ast.BinOp):
            out = frozenset()
            for side in (node.left, node.right):
                if look.expr(side)[2]:
                    out |= self.elements(side, env)
            return out
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            inner = dict(env)
            for gen in node.generators:
                self.targets(gen.target, gen.iter, inner)
                for test in gen.ifs:
                    self.expr(test, inner)
            return self.elements(node.elt, inner) if look.expr(node.elt)[2] else self.expr(node.elt, inner)
        if isinstance(node, ast.IfExp):
            return self.elements(node.body, env) | self.elements(node.orelse, env)
        if isinstance(node, ast.Subscript):
            return self.elements(node.value, env)
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                if f.id == "range":
                    return frozenset(("pi",))
                if f.id in ("sorted", "list", "reversed") and len(node.args) == 1:
                    return self.elements(node.args[0], env)
            elif isinstance(f, ast.Attribute) and f.attr == "copy":
                return self.elements(f.value, env)
        return frozenset("?")

    # ---- expressions

    def expr(self, node, env):
        """The kinds of number this expression can give, here."""
        scope = self.scope
        if isinstance(node, ast.Constant):
            v = node.value
            if type(v) is bool:
                return frozenset(("pb",))
            if type(v) is int:
                return frozenset(("pn" if abs(v) <= 16777216 else "pi",))
            if type(v) is float:
                return frozenset(("px" if exact_single(v) else "pf",))
            return frozenset("?")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            constant = self.module.constants.get(node.id)
            return self.expr(constant.value, env) if constant is not None else frozenset("?")
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
                return frozenset(("pi",))
            for part in index_parts(node):
                if not isinstance(part, ast.Slice):
                    self.expr(part, env)
            if self.look.expr(node)[2]:         # a row, a slice: not a number
                return frozenset("?")
            return self.elements(node.value, env) or frozenset("?")
        if isinstance(node, ast.BinOp):
            if self.look.expr(node)[2]:
                self.elements(node, env)
                return frozenset("?")
            return self.binary(node, node.op, self.expr(node.left, env), self.expr(node.right, env))
        if isinstance(node, ast.UnaryOp):
            inner = self.expr(node.operand, env)
            if isinstance(node.op, ast.Not):
                return frozenset(("pb",))
            wraps = inner & frozenset(("i4", "u1"))
            if len(wraps) == 1 and not isinstance(node.op, ast.UAdd):
                self.note(node, ("range", next(iter(wraps)), False, False) if len(inner) == 1 else None)
            return inner
        if isinstance(node, ast.Compare):
            sides = [self.expr(x, env) for x in [node.left] + node.comparators]
            return self.compare(node, sides)
        if isinstance(node, ast.BoolOp):
            out = frozenset()
            for v in node.values:
                out |= self.expr(v, env)
            return out
        if isinstance(node, ast.IfExp):
            self.expr(node.test, env)
            return self.expr(node.body, env) | self.expr(node.orelse, env)
        if isinstance(node, ast.Attribute):
            if scope.kind(node.value) and node.attr in ("size", "ndim"):
                return frozenset(("pi",))
            if isinstance(node.value, ast.Name) and (node.value.id == "math" or node.value.id in self.module.np):
                return frozenset(("px" if node.attr in ("inf", "nan") else "pf",))
            return frozenset("?")
        if isinstance(node, ast.Call):
            return self.call(node, env)
        if isinstance(node, (ast.List, ast.Tuple, ast.ListComp, ast.GeneratorExp)):
            self.elements(node, env)
        return frozenset("?")

    def note(self, node, recipe):
        """Remembers how an operation is to be done. One that was found impossible stays so."""
        key = id(node)
        if key in self.recipes and self.recipes[key] != recipe:
            have = self.recipes[key]
            if have is None or recipe is None or have[:2] != recipe[:2]:
                recipe = None
            else:       # the same way, with more of its operands to convert
                recipe = have[:2] + tuple(a or b for a, b in zip(have[2:], recipe[2:]))
        self.recipes[key] = recipe

    def binary(self, node, op, left, right):
        both = left | right
        if not (both & NARROW):
            if "?" in both:
                return frozenset("?")
            out = set()
            for a in left:
                for b in right:
                    kind = promoted(a, b)
                    if isinstance(op, ast.Div) and kind not in (None, "py", "n8") and kind not in FLOAT_ATOMS:
                        kind = "pf" if (a in PYTHONS and b in PYTHONS) else "f8"
                    out.add(kind or "?")
            return frozenset(out)
        if "?" in both:
            self.note(node, None)
            return frozenset("?")
        out, ways = set(), set()
        for a in left:
            for b in right:
                kind = promoted(a, b)
                if kind is None or kind in ("b1", "py", "n8"):
                    ways.add(None)
                    continue
                if isinstance(op, ast.Div) and kind not in FLOAT_ATOMS:
                    kind = "pf" if (a in PYTHONS and b in PYTHONS) else "f8"
                if kind == "f4" and isinstance(op, (ast.FloorDiv, ast.Mod, ast.Pow) + BITS):
                    ways.add(None)      # NumPy rounds inside these: not the same as rounding after them
                    continue
                out.add(kind)
                ways.add("single" if kind == "f4" else kind if kind in ("i4", "u1") else "plain")
        if None in ways or len(ways) != 1:
            self.note(node, None)
            return frozenset(out) or frozenset("?")
        way = ways.pop()
        if way == "single":         # what is not a float32 yet becomes one first
            self.note(node, ("single", "", bool(left & {"pf", "pi", "py"}), bool(right & {"pf", "pi", "py"})))
        elif way in ("i4", "u1"):   # one of Python's ints that does not fit: NumPy raises
            self.note(node, ("range", way, bool(left & {"pi", "pn"}), bool(right & {"pi", "pn"})))
        else:
            self.note(node, ("plain", "", False, False))
        return frozenset(out)

    def compare(self, node, sides):
        every = frozenset().union(*sides)
        if every <= PYTHONS:
            return frozenset(("pb",))
        result = frozenset(("b1",)) if not any(s & PYTHONS for s in sides) else frozenset(("pb", "b1"))
        if not (every & NARROW):
            return result
        if "?" in every:
            self.note(node, None)
            return result
        # float32 against one of Python's numbers: NumPy turns that one into a float32 first.
        need = [set() for _ in sides]
        for i in range(len(sides) - 1):
            for a in sides[i]:
                for b in sides[i + 1]:
                    single = promoted(a, b) == "f4" and not (a in PYTHONS and b in PYTHONS)
                    for at, kind in ((i, a), (i + 1, b)):
                        if kind in ("pf", "pi", "py"):          # rounding would change it
                            need[at].add(single)
                        elif kind in ("f8", "i8", "i4", "n8") and single:
                            need[at].add(None)
        if any(len(n) > 1 or None in n for n in need):
            self.note(node, None)
            return result
        self.note(node, ("compare", "") + tuple(True in n for n in need))
        return result

    def call(self, node, env):
        scope, f, args = self.scope, node.func, node.args
        given = [self.expr(a, env) if not self.look.expr(a)[2] else None for a in args]
        for kw in node.keywords:
            self.expr(kw.value, env)
        if isinstance(f, ast.Name):
            name = f.id
            if name in ("len", "int", "ord") or (name == "round" and len(args) == 1):
                return frozenset(("pi",))
            if name == "float":
                return frozenset(("pf",))
            if name in ("bool", "any", "all"):
                return frozenset(("pb",))
            if name == "abs" and len(args) == 1 and given[0] is not None:
                if "i4" in given[0]:
                    self.note(node, ("range", "i4", False, False) if given[0] == {"i4"} else None)
                return given[0]
            if name in ("min", "max", "sum") and len(args) == 1 and given[0] is None:
                inside = self.elements(args[0], env)
                if name != "sum" and "f4" in inside and inside & {"pf", "pi", "py", "?"}:
                    self.note(node, None)       # a float32 compared with a Python number that is not one
                if name == "sum" and not scope.kind(args[0]) and inside & NARROW:
                    self.note(node, None)
                return inside or frozenset("?")
            if name in ("min", "max") and len(args) > 1 and None not in given:
                every = frozenset().union(*given)
                if every & NARROW and ("?" in every or ("f4" in every and every & {"pf", "pi", "py"})):
                    self.note(node, None)
                return every
            if name in self.module.candidates and name not in scope.arrays:
                if any(g is not None and g & NARROW for g in given):
                    self.note(node, None)       # a float32 handed on as a number: the other function would not know
                try:
                    callee = self.module.instance(name, scope.call_kinds(name, args), scope.flat)
                except Refused:
                    return frozenset("?")
                return callee.atoms if callee.result and callee.result[0] == "scalar" else frozenset("?")
            if name in self.module.functions:
                if any(g is None or not g <= PYTHONS for g in given):
                    if any(g is not None and g & NARROW for g in given):
                        self.note(node, None)
                    return frozenset("?")
                said = auto.type_name(self.module.functions[name].returns)
                return frozenset(({"float": "pf", "int": "pi", "bool": "pb"}.get(said, "py"),))
            return frozenset("?")
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            if f.value.id == "math":
                return frozenset(("pi" if f.attr in WHOLE else "pb" if f.attr in TRUTHS else "pf",))
            if f.value.id in self.module.np and len(args) == 1 and given[0] is not None:
                inner = given[0]
                if f.attr == "sqrt":
                    if inner == {"f4"}:
                        self.note(node, ("single", "", False, False))
                        return inner
                    if inner & {"f4", "u1", "?"}:
                        self.note(node, None)
                    return frozenset(("f8",))
                if f.attr in ("abs", "fabs"):
                    if inner & NARROW:
                        self.note(node, ("range", "i4", False, False) if inner == {"i4"} else ("plain", "", False, False) if len(inner) == 1 else None)
                        return inner
                    return frozenset("n8" if a in PYTHONS else a for a in inner)
        if isinstance(f, ast.Attribute):
            holder = self.look.expr(f.value)
            if holder[2] and self.look.root(holder[1]) != ARRAY:
                cell = self.look.root(holder[1])
                if f.attr in ("append", "insert") and args:
                    self.put(cell, self.elements(args[-1], env) if given[-1] is None else given[-1])
                elif f.attr == "extend" and args:
                    self.put(cell, self.elements(args[0], env))
                elif f.attr == "pop":
                    return self.items.get(cell, frozenset()) or frozenset("?")
                elif f.attr in ("index", "count"):
                    return frozenset(("pi",))
        return frozenset("?")


def call(name, *args):
    return ast.Call(ast.Name(name, ast.Load()), list(args), [])


class Rewriter(ast.NodeTransformer):
    """Turns one function into the Python that Party compiles, for one combination of arrays."""

    def __init__(self, module, fn, instance, tagged=False, flat=False):
        self.module, self.original, self.instance, self.tagged = module, fn, instance, tagged
        self.flat = flat            # arrays of two dimensions are one list: columns first, then row after row
        self.scope = Scope(module, fn, instance.kinds)
        self.scope.flat = flat
        self.tags = {}              # id of a `return value` -> 1 if it gives a NumPy number
        self.written = set()        # positions of the parameters whose arrays it writes into
        self.look = None            # the classes of the numbers of the function as it was written
        self.before = {}            # id of a statement of the copy -> the statement it was copied from
        self.shadowed = set()       # names that get a second name, x__np, which is 1 while x holds a NumPy number
        self.strict = True
        self.narrow = False         # float32, int32 or uint8 numbers are involved: `types` says how to compute with them
        self.types = None
        self.origin_of = {}         # id of any node of the copy -> the node it was copied from

    def run(self):
        fn, inst, scope = self.original, self.instance, self.scope
        for p, kind, takes in zip(fn.args.args, inst.kinds, self.module.takes(fn)):
            if takes is None:
                raise Refused(f"the type of its parameter '{p.arg}'")
            if (takes == "array" and kind not in WORDS) or (takes == "open" and not kind) or (takes not in ("array", "open") and kind):
                raise Refused(f"what it is given for '{p.arg}'")
        scope.find()
        # A function with no array in sight, in a file that happens to import NumPy, only ever sees
        # Python's own numbers: what NumPy's numbers rule out (text, round() to digits, sum()) is fine there.
        self.strict = inst.strict = bool(scope.arrays) or fn.name in self.module.numeric
        self.narrow = any(kind[0] in NARROW_CODES.values() for kind in scope.arrays.values())
        if self.narrow and not self.strict:
            raise Refused("arrays it does not say it works on")
        for _ in range(4):          # a function that calls itself: what it returns depends on what it returns
            before, inst.result = inst.result, self.result()
            if inst.result == before:
                break
        if self.strict:
            self.types = Narrow(self, lenient=not self.narrow)
            try:
                self.types.run()
                inst.atoms = self.types.returned or frozenset("?")
            except RecursionError:
                raise
            except Exception:
                if self.narrow:
                    raise Refused("a statement Party cannot follow the kinds of number through")
                inst.atoms = frozenset("?")
            if self.narrow and inst.result[0] == "scalar":
                numpy = inst.atoms - PYTHONS
                if numpy - set(ATOM_NAMES) or len(numpy) > 1:
                    raise Refused("it cannot tell what kind of NumPy number it returns")
                inst.numpy = ATOM_NAMES[next(iter(numpy))] if numpy else None
        new = copy.deepcopy(fn)
        for at, node in zip(auto.own(new), auto.own(fn)):       # the same walk over the copy: which statement is which
            if id(node) in self.tags:
                self.tags[id(at)] = self.tags[id(node)]
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.Return)):
                self.before[id(at)] = node
        for at, node in zip(ast.walk(new), ast.walk(fn)):
            self.origin_of[id(at)] = node
        if self.tagged or fn.name in self.module.tags:
            self.shadowed = self.shadows()
        new.name = inst.name
        new.returns = None
        opening = []
        for p, kind in zip(new.args.args, inst.kinds):
            if kind:
                whole = kind in WORDS and kind[1] == "2" and self.flat
                p.annotation = ast.parse(LISTS[kind[0] + "1"] if whole else LISTS.get(kind, kind), mode="eval").body
                if whole:
                    opening += self.measured(p.arg)
        new.body = opening + self.statements(new.body)
        ast.fix_missing_locations(new)
        known = dict(self.module.plain_functions())
        known.update((used.name if isinstance(used, Instance) else used, None) for used in inst.uses)
        known[inst.name] = None
        known["__party_single"] = None          # the compiler's own: round to a float32
        why, _ = auto.problem(new, known, self.module.constants, True, arrays=set(scope.arrays) | self.module.writable.get(fn.name, set()))
        if why:
            raise Refused(why)
        inst.fn = new
        inst.writes = self.written

    def result(self):
        """What the function hands back, from the function as it was written."""
        scope = self.scope
        look = self.look = Classes(self.module, self.original, scope.arrays, {}, scope)
        look.run()
        for name in self.module.packed.get(self.original.name, ()):
            if look.inside(("name", name)) in (N, E):
                raise Refused("it puts a NumPy number into an attribute of the object (write float(...) or int(...) around it)")
        returns = look.returns()
        kinds = set()
        for node, cls in zip(returns, look.returned() if self.strict else [P] * len(returns)):
            if isinstance(node.value, ast.Name) and node.value.id in scope.arrays:
                name = node.value.id
                if name in scope.rows:
                    raise Refused("it returns a row of an array")
                origin = scope.origin.get(name)
                kinds.add(("new", scope.arrays[name]) if origin is None else
                          ("param", origin) if name == scope.params[origin] else ("row",))
            elif scope.kind(node.value) or scope.made(node.value):
                raise Refused("it returns an array that it does not keep under a name")
            else:
                kinds.add(("scalar", cls or P))
                self.tags[id(node)] = 0 if (cls or P) == P else 1
        if not kinds:
            return ("none",)
        every = [node for node in auto.own(self.original) if isinstance(node, ast.Return)]
        if len(every) != len(returns) or not auto.always_returns(self.original.body):
            raise Refused("it can end without returning a value, where Python gives None")
        if ("row",) in kinds:
            raise Refused("it returns a row of an array")
        if all(k[0] == "scalar" for k in kinds):
            classes = {k[1] for k in kinds}
            return ("scalar", P if classes == {P} else N if classes == {N} else E)
        if len(kinds) == 1:
            return kinds.pop()
        raise Refused("it returns an array on one path and something else on another")

    # ---- which kind of number a name holds, followed while the compiled code runs
    #
    # Whether `best` is a NumPy number at the end of
    #     best = 0.0
    #     for x in a:
    #         if x > best:
    #             best = x
    # depends on the numbers. So the compiled function keeps `best__np` next to it, set at every
    # assignment, and hands it back with the result.

    def flag(self, node, seen=None):
        """An expression that is 1 when `node`, as the function was written, gives a NumPy number.
        Where that cannot be followed it says 1. Names it relies on are added to `seen`."""
        cls, _, depth = self.look.expr(node)
        if depth or cls == N:
            return ast.Constant(1)
        if cls != E:
            return ast.Constant(0)
        if isinstance(node, ast.Name) and node.id in self.shadowed:
            if seen is not None:
                seen.add(node.id)
            return ast.Name(node.id + "__np", ast.Load())
        tag = self.tag_of(node)
        if tag is not None:         # one of the object's numbers: its tag says which kind it is now
            return ast.Subscript(ast.Name(tag[1], ast.Load()), ast.Constant(tag[0]), ast.Load())
        chosen = self.choice(node)
        if chosen is not None:          # one of two values, picked by a test that can be made again
            test, yes, no = chosen
            yes, no = self.flag(yes, seen), self.flag(no, seen)
            if isinstance(yes, ast.Constant) and isinstance(no, ast.Constant) and yes.value == no.value:
                return yes
            return ast.IfExp(self.visit(copy.deepcopy(test)), yes, no)
        if isinstance(node, ast.BinOp):
            parts = [node.left, node.right]
        elif isinstance(node, ast.UnaryOp):
            parts = [node.operand]
        elif isinstance(node, ast.Compare):
            parts = [node.left] + node.comparators
        elif isinstance(node, ast.IfExp):
            parts = [node.body, node.orelse]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1:
            parts = node.args
        else:
            return ast.Constant(1)
        out = ast.Constant(0)
        for part in parts:
            one = self.flag(part, seen)
            if isinstance(one, ast.Constant):
                if one.value:
                    return one
            elif isinstance(out, ast.Constant):
                out = one
            else:
                out = ast.BinOp(out, ast.BitOr(), one)
        return out

    def choice(self, node):
        """(test, value if it holds, value if not) for an expression that hands back one of two
        values as it is: `a if t else b`, `a or b`, `a and b`, `max(a, b)`, `min(a, b)`. None for
        anything else, and where making the test a second time could do something: call a function
        of the file."""
        def again(*parts):
            return not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.module.functions
                           for part in parts for n in ast.walk(part))
        if isinstance(node, ast.IfExp) and again(node.test):
            return node.test, node.body, node.orelse
        if isinstance(node, ast.BoolOp) and len(node.values) == 2 and again(node.values[0]):
            first, second = node.values
            return (first, first, second) if isinstance(node.op, ast.Or) else (first, second, first)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max") and len(node.args) == 2 \
                and not node.keywords and again(*node.args) and not any(self.look.expr(a)[2] for a in node.args):
            first, second = node.args       # the second wins only when it is strictly greater (max) or smaller (min)
            return ast.Compare(second, [ast.Gt() if node.func.id == "max" else ast.Lt()], [first]), second, first
        return None

    def tag_of(self, node):
        """(index, parameter) of the tag of the attribute that `node` reads or sets, in a function made
        of a method; None for anything else."""
        tags = self.module.tags.get(self.original.name)
        if tags and isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Constant):
            at = tags[0].get((node.value.id, node.slice.value))
            if at is not None:
                return at, tags[1]
        return None

    def shadows(self):
        """The names whose kind of number is followed: those that can be either, are only ever given a
        value by a plain assignment, and that a returned value, or one put into an attribute of an
        object, depends on."""
        look, scope = self.look, self.scope
        sites, stores = {}, {}
        for node in auto.own(self.original):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                stores[node.id] = stores.get(node.id, 0) + 1
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    for name, value in self.simple(target, node.value):
                        sites.setdefault(name, []).append(value)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                sites.setdefault(node.target.id, []).append(node.value)
        self.shadowed = {name for name, values in sites.items()
                         if look.names.get(name) == E and not look.depth.get(name) and name not in scope.arrays
                         and name not in scope.params and len(values) == stores.get(name)}
        needed, todo = set(), set()
        for node in look.returns():
            self.flag(node.value, todo)
        for node in auto.own(self.original):
            if isinstance(node, (ast.Assign, ast.AugAssign)) and any(self.tag_of(t) for t in (node.targets if isinstance(node, ast.Assign) else [node.target])):
                self.flag(node.value, todo)
        while todo:
            name = todo.pop()
            if name not in needed:
                needed.add(name)
                for value in sites[name]:
                    self.flag(value, todo)
        return needed

    @staticmethod
    def simple(target, value):
        """(name, value) for `name = value`, and for each pair of `a, b = x, y`."""
        if isinstance(target, ast.Name):
            return [(target.id, value)]
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts) \
                and all(isinstance(t, ast.Name) for t in target.elts):
            return [(t.id, v) for t, v in zip(target.elts, value.elts)]
        return []

    def followed(self, node, made):
        """The statements `made` for an assignment, and before them the one that keeps the __np names
        right: before, because it may read what the assignment is about to change."""
        made = made if isinstance(made, list) else [made]
        before = self.before.get(id(node))
        if before is None:
            return made
        first = []
        for target in (before.targets if isinstance(before, ast.Assign) else [before.target]):
            tag = self.tag_of(target)
            if tag is not None:         # an attribute of an object gets a number: its tag says which kind
                kind = self.flag(before.value)
                mine = ast.Subscript(ast.Name(tag[1], ast.Load()), ast.Constant(tag[0]), ast.Load())
                if isinstance(before, ast.AugAssign):
                    if isinstance(kind, ast.Constant) and not kind.value:
                        continue        # a plain number added to it: it stays what it was
                    kind = kind if isinstance(kind, ast.Constant) else ast.BinOp(mine, ast.BitOr(), kind)
                first.append(ast.Assign([ast.Subscript(ast.Name(tag[1], ast.Load()), ast.Constant(tag[0]), ast.Store())], kind))
            elif isinstance(target, (ast.Tuple, ast.List)) and any(self.tag_of(t) for t in target.elts):
                raise Refused("it sets attributes of the object several at a time")
        if not self.shadowed:
            return first + made
        if isinstance(before, ast.AugAssign):
            name = before.target.id if isinstance(before.target, ast.Name) else None
            if name in self.shadowed:
                more = self.flag(before.value)
                if not (isinstance(more, ast.Constant) and not more.value):
                    value = more if isinstance(more, ast.Constant) else ast.BinOp(ast.Name(name + "__np", ast.Load()), ast.BitOr(), more)
                    first.append(ast.Assign([ast.Name(name + "__np", ast.Store())], value))
            return first + made
        for target in before.targets:
            pairs = [(name, value) for name, value in self.simple(target, before.value) if name in self.shadowed]
            if len(pairs) == 1:
                first.append(ast.Assign([ast.Name(pairs[0][0] + "__np", ast.Store())], self.flag(pairs[0][1])))
            elif pairs:         # a, b = b, a: both at once
                first.append(ast.Assign([ast.Tuple([ast.Name(name + "__np", ast.Store()) for name, _ in pairs], ast.Store())],
                                        ast.Tuple([self.flag(value) for _, value in pairs], ast.Load())))
        return first + made

    def how(self, node):
        """How NumPy's rules say this operation is to be computed: None if nothing special. Raises
        Refused where it cannot be done the same."""
        if not self.narrow:
            return None
        before = self.origin_of.get(id(node))
        if before is None or id(before) not in self.types.recipes:
            return None
        recipe = self.types.recipes[id(before)]
        if recipe is None:
            raise Refused("arithmetic that NumPy does its own way for these arrays, which Party cannot tell apart here")
        return None if recipe[0] == "plain" else recipe

    def computed(self, recipe, make, operands):
        """make(operands), done the way `recipe` says: operands turned into float32 first and the result
        rounded to one, or checked to fit an int32 or a uint8."""
        if recipe is None:
            return make(operands)
        way, kind, flags = recipe[0], recipe[1], recipe[2:]
        if way == "compare":
            return make([call("__party_single", call("float", x)) if f else x for x, f in zip(operands, flags)])
        if way == "single":
            return call("__party_single", make([call("__party_single", call("float", x)) if f else x for x, f in zip(operands, flags)]))
        helper = "__party_" + kind
        self.use(helper)
        return call(helper, make([call(helper, x) if f else x for x, f in zip(operands, flags)]))

    def visit_BinOp(self, node):
        recipe = self.how(node)
        return self.computed(recipe, lambda ops: ast.BinOp(ops[0], node.op, ops[1]), [self.visit(node.left), self.visit(node.right)])

    def visit_UnaryOp(self, node):
        recipe = self.how(node)
        return self.computed(recipe, lambda ops: ast.UnaryOp(node.op, ops[0]), [self.visit(node.operand)])

    def visit_Compare(self, node):
        recipe = self.how(node)
        return self.computed(recipe, lambda ops: ast.Compare(ops[0], node.ops, ops[1:]),
                             [self.visit(x) for x in [node.left] + node.comparators])

    def statements(self, body):
        out = []
        for st in body:
            got = self.visit(st)
            out.extend(got if isinstance(got, list) else [got])
        return out

    def wrote(self, name):
        origin = self.scope.origin.get(name)
        if origin is not None:
            self.written.add(origin)

    def use(self, what):
        self.instance.uses.add(what)

    # ---- arrays

    def array(self, node):
        """An expression that is an array, rewritten: the name, or the row."""
        if self.flat and (isinstance(node, ast.Subscript) or node.id in self.scope.rows):
            raise Refused("a row of an array used as a whole")      # there is no list for a row when the array is one list
        if isinstance(node, ast.Name):
            return node
        return ast.Subscript(node.value, self.visit(node.slice), ast.Load())

    # ---- arrays of two dimensions as one list (self.flat)

    def whole(self, name):
        return self.flat and self.scope.arrays.get(name, "  ")[1] == "2"

    def base(self, row):
        """The array a row belongs to, when arrays are one list; None for a name that is not a row then."""
        if not self.flat or row not in self.scope.rows:
            return None
        base = self.scope.row_base.get(row)
        if base is None:
            raise Refused(f"'{row}' is a row of more than one array")
        return base

    @staticmethod
    def size(name, which):
        return ast.Name(f"{name}__{'nm'[which]}", ast.Load())

    def measured(self, name):
        """The statements that set name__m and name__n from a list that holds such an array."""
        return [ast.Assign([ast.Name(name + "__m", ast.Store())], call("int", ast.Subscript(ast.Name(name, ast.Load()), ast.Constant(0), ast.Load()))),
                ast.Assign([ast.Name(name + "__n", ast.Store())],
                           ast.BinOp(ast.BinOp(call("len", ast.Name(name, ast.Load())), ast.Sub(), ast.Constant(1)), ast.FloorDiv(), self.size(name, 1)))]

    @staticmethod
    def plain_index(node):
        """Cheap to compute twice: a name, a number, or one operation on those."""
        leaf = (ast.Name, ast.Constant)
        return isinstance(node, leaf) or (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult))
                                          and isinstance(node.left, leaf) and isinstance(node.right, leaf))

    def cell(self, name, i, j):
        """Where item [i, j] is in the list: worked out in place when both are within the array (the
        usual case), by a function that follows NumPy for the rest (a negative index, one too far)."""
        self.use("__party_cell")
        n, m = self.size(name, 0), self.size(name, 1)
        if not (self.plain_index(i) and self.plain_index(j)):
            return call("__party_cell", i, j, n, m)
        inside = ast.BoolOp(ast.And(), [ast.Compare(ast.Constant(0), [ast.LtE(), ast.Lt()], [copy.deepcopy(i), self.size(name, 0)]),
                                        ast.Compare(ast.Constant(0), [ast.LtE(), ast.Lt()], [copy.deepcopy(j), self.size(name, 1)])])
        direct = ast.BinOp(ast.BinOp(ast.BinOp(copy.deepcopy(i), ast.Mult(), self.size(name, 1)), ast.Add(), copy.deepcopy(j)), ast.Add(), ast.Constant(1))
        return ast.IfExp(inside, direct, call("__party_cell", i, j, n, m))

    def in_row(self, row, base, j):
        self.use("__party_rowcell")
        start = ast.Name(row + "__o", ast.Load())
        if not self.plain_index(j):
            return call("__party_rowcell", start, j, self.size(base, 1))
        inside = ast.Compare(ast.Constant(0), [ast.LtE(), ast.Lt()], [copy.deepcopy(j), self.size(base, 1)])
        return ast.IfExp(inside, ast.BinOp(start, ast.Add(), copy.deepcopy(j)),
                         call("__party_rowcell", ast.Name(row + "__o", ast.Load()), j, self.size(base, 1)))

    def flat_loop(self, node):
        """A loop over the rows of an array, or over the items of a row, when arrays are one list:
        a loop over a range, with the row or the item found from the number. None for any other loop."""
        scope, it, target = self.scope, node.iter, node.target
        counted = isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "enumerate" and len(it.args) == 1 \
            and not it.keywords and isinstance(target, ast.Tuple) and len(target.elts) == 2 and all(isinstance(t, ast.Name) for t in target.elts)
        source = it.args[0] if counted else it
        inner = target.elts[1] if counted else target
        if not isinstance(source, ast.Name) or not isinstance(inner, ast.Name):
            return None
        name = source.id
        if self.whole(name):
            if self.base(inner.id) != name:
                raise Refused(f"a loop over its array '{name}' that Party does not compile")
            number = target.elts[0].id if counted else inner.id + "__i"
            first = ast.Assign([ast.Name(inner.id + "__o", ast.Store())],
                               ast.BinOp(ast.BinOp(ast.Name(number, ast.Load()), ast.Mult(), self.size(name, 1)), ast.Add(), ast.Constant(1)))
            bound = self.size(name, 0)
        elif self.base(name):
            base = self.base(name)
            number = target.elts[0].id if counted else name + "__k"
            first = ast.Assign([ast.Name(inner.id, ast.Store())],
                               ast.Subscript(ast.Name(base, ast.Load()),
                                             ast.BinOp(ast.Name(name + "__o", ast.Load()), ast.Add(), ast.Name(number, ast.Load())), ast.Load()))
            bound = self.size(base, 1)
        else:
            return None
        return ast.For(ast.Name(number, ast.Store()), call("range", bound), [first] + self.statements(node.body), self.statements(node.orelse))

    def item(self, node, ctx):
        """An item of an array, rewritten, or None if `node` is not one: a[i], a[i, j], a[i][j]."""
        scope = self.scope
        if not isinstance(node, ast.Subscript):
            return None
        if isinstance(node.value, ast.Name) and node.value.id in scope.arrays:
            name, parts = node.value.id, index_parts(node)
        elif isinstance(node.value, ast.Subscript) and isinstance(node.value.value, ast.Name) and node.value.value.id in scope.arrays:
            name, parts = node.value.value.id, index_parts(node.value) + index_parts(node)
        else:
            return None
        if any(isinstance(p, (ast.Slice, ast.Starred)) for p in parts):
            raise Refused(f"a slice of its array '{name}'")
        if len(parts) != int(scope.arrays[name][1]):
            if len(parts) < int(scope.arrays[name][1]):
                raise Refused(f"a use of a row of its array '{name}' that Party does not compile")
            raise Refused(f"more indexes than its array '{name}' has dimensions")
        if not isinstance(ctx, ast.Load):
            self.wrote(name)
        if self.whole(name):
            return ast.Subscript(ast.Name(name, ast.Load()), self.cell(name, self.visit(parts[0]), self.visit(parts[1])), ctx)
        base = self.base(name)
        if base:
            return ast.Subscript(ast.Name(base, ast.Load()), self.in_row(name, base, self.visit(parts[0])), ctx)
        out = ast.Name(name, ast.Load())
        for i, part in enumerate(parts):
            out = ast.Subscript(out, self.visit(part), ctx if i == len(parts) - 1 else ast.Load())
        return out

    def stored(self, target, value):
        """The value to put into an item: NumPy turns what goes into a float64 array into a float."""
        name = target
        while isinstance(name, ast.Subscript):
            name = name.value
        code = self.scope.arrays[name.id][0]        # for a row kept as part of one list, `name` is the array: the same kind
        if code == "d":
            return call("float", value)
        if code == "f":             # what goes into a float32 array is rounded to a float32
            return call("__party_single", call("float", value))
        if code in "iB":            # NumPy lets what does not fit wrap around: left to NumPy
            helper = "__party_i4" if code == "i" else "__party_u1"
            self.use(helper)
            return call(helper, value)
        return value

    def new_array(self, value):
        """The expression for np.zeros(...) and the like, x.copy(), a row, or a call that gives an array."""
        scope = self.scope
        direct = scope.kind(value)
        if direct:
            return self.array(value)
        made = scope.numpy_call(value)
        if made in MAKERS:
            kind = scope.element_type(value) + ("2" if isinstance(value.args[0], ast.Tuple) else "1")
            helper = f"__party_new{kind[1]}_{stored_as(kind[0])}{MAKERS[made]}"
            self.use(helper)
            shape = value.args[0]
            return call(helper, *[self.visit(e) for e in (shape.elts if isinstance(shape, ast.Tuple) else [shape])])
        if made and made.endswith("_like"):
            like = value.args[0]
            kind = scope.kind(like)
            helper = f"__party_new{kind[1]}_{stored_as(kind[0])}{MAKERS[made[:-5]]}"
            self.use(helper)
            whole = self.array(like)
            if kind[1] == "1":
                return call(helper, call("len", whole))
            return call(helper, call("len", whole), call("len", ast.Subscript(copy.deepcopy(whole), ast.Constant(0), ast.Load())))
        if isinstance(value.func, ast.Attribute) and value.func.attr == "copy":
            whole = self.array(value.func.value)
            if scope.kind(value.func.value)[1] == "1":
                return ast.Call(ast.Attribute(whole, "copy", ast.Load()), [], [])
            row = ast.Name("__party_row", ast.Load())
            return ast.ListComp(ast.Call(ast.Attribute(row, "copy", ast.Load()), [], []),
                                [ast.comprehension(ast.Name("__party_row", ast.Store()), whole, [], 0)])
        return self.visit_Call(value)

    # ---- statements

    def visit_FunctionDef(self, node):
        if self.strict:
            raise Refused("a function defined inside it")
        return self.generic_visit(node)

    def visit_Lambda(self, node):
        if self.strict:
            raise Refused("a lambda")
        return self.generic_visit(node)

    def visit_JoinedStr(self, node):
        if self.strict:
            raise Refused("text made from its numbers")
        return self.generic_visit(node)

    def visit_Assign(self, node):
        return self.followed(node, self.assignment(node))

    def assignment(self, node):
        scope = self.scope
        if len(node.targets) != 1:
            return self.generic_visit(node)
        target, value = node.targets[0], node.value
        if isinstance(target, ast.Tuple) and len(target.elts) == 2 and isinstance(value, ast.Attribute) and value.attr == "shape" \
                and scope.kind(value.value) and scope.kind(value.value)[1] == "2" and all(isinstance(t, ast.Name) for t in target.elts):
            if self.flat and isinstance(value.value, ast.Name):
                return [ast.Assign([target.elts[0]], self.size(value.value.id, 0)), ast.Assign([target.elts[1]], self.size(value.value.id, 1))]
            whole = self.array(value.value)
            return [ast.Assign([target.elts[0]], call("len", whole)),
                    ast.Assign([target.elts[1]], call("len", ast.Subscript(copy.deepcopy(whole), ast.Constant(0), ast.Load())))]
        if isinstance(target, ast.Name) and target.id in scope.arrays:
            if not scope.made(value):
                raise Refused(f"'{target.id}' is an array in one place and something else in another")
            if self.flat and (target.id in scope.rows or scope.arrays[target.id][1] == "2"):
                return self.flat_assignment(target.id, value)
            return ast.Assign([target], self.new_array(value))
        put = self.item(target, ast.Store())
        if put is not None:
            return ast.Assign([put], self.stored(put, self.visit(value)))
        return self.generic_visit(node)

    def flat_assignment(self, name, value):
        """name = a row of an array, or name = a new array of two dimensions, when arrays are one list."""
        scope = self.scope

        def given(n, m, made):
            return [ast.Assign([ast.Name(name + "__n", ast.Store())], n), ast.Assign([ast.Name(name + "__m", ast.Store())], m),
                    ast.Assign([ast.Name(name, ast.Store())], made)]
        if name in scope.rows:
            base = self.base(name)
            if not (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == base):
                raise Refused(f"'{name}' is given a row in a way Party does not compile")
            self.use("__party_row")
            return ast.Assign([ast.Name(name + "__o", ast.Store())], call("__party_row", self.visit(value.slice), self.size(base, 0), self.size(base, 1)))
        kind = scope.arrays[name]
        made = scope.numpy_call(value)
        if made in MAKERS:
            helper = f"__party_flat_{stored_as(kind[0])}{MAKERS[made]}"
            self.use(helper)
            rows, columns = value.args[0].elts
            return given(self.visit(rows), self.visit(columns), call(helper, self.size(name, 0), self.size(name, 1)))
        like = value.args[0] if made else value.func.value if isinstance(value.func, ast.Attribute) else None
        if like is not None:
            if not (isinstance(like, ast.Name) and self.whole(like.id)):
                raise Refused(f"'{name}' is made in a way Party does not compile")
            if made:
                helper = f"__party_flat_{stored_as(kind[0])}{MAKERS[made[:-5]]}"
                self.use(helper)
                return given(self.size(like.id, 0), self.size(like.id, 1), call(helper, self.size(name, 0), self.size(name, 1)))
            return given(self.size(like.id, 0), self.size(like.id, 1), ast.Call(ast.Attribute(ast.Name(like.id, ast.Load()), "copy", ast.Load()), [], []))
        return [ast.Assign([ast.Name(name, ast.Store())], self.visit_Call(value))] + self.measured(name)       # from another function

    def visit_AugAssign(self, node):
        recipe = self.how(node)
        put = self.item(node.target, ast.Store())
        if put is not None:
            base = put
            while isinstance(base, ast.Subscript):
                base = base.value
            if recipe is None and self.scope.arrays[base.id][0] in "dq":
                return ast.AugAssign(put, node.op, self.stored(put, self.visit(node.value)))
            now = copy.deepcopy(put)        # a[i] op= v, written out: a[i] = (a[i] op v), computed NumPy's way
            now.ctx = ast.Load()
            value = self.computed(recipe, lambda ops: ast.BinOp(ops[0], node.op, ops[1]), [now, self.visit(node.value)])
            return ast.Assign([put], self.stored(put, value))
        if recipe is not None and isinstance(node.target, ast.Name):
            value = self.computed(recipe, lambda ops: ast.BinOp(ops[0], node.op, ops[1]),
                                  [ast.Name(node.target.id, ast.Load()), self.visit(node.value)])
            return self.followed(node, ast.Assign([ast.Name(node.target.id, ast.Store())], value))
        return self.followed(node, self.generic_visit(node))

    def visit_For(self, node):
        if self.flat:
            over_rows = self.flat_loop(node)
            if over_rows is not None:
                return over_rows
        node.iter = self.source(node.iter)
        node.target = self.target(node.target)
        node.body = self.statements(node.body)
        node.orelse = self.statements(node.orelse)
        return node

    def visit_comprehension(self, node):
        node.iter = self.source(node.iter)
        node.target = self.target(node.target)
        node.ifs = [self.visit(i) for i in node.ifs]
        return node

    def visit_If(self, node):
        node.test = self.visit(node.test)
        node.body = self.statements(node.body)
        node.orelse = self.statements(node.orelse)
        return node

    def visit_While(self, node):
        node.test = self.visit(node.test)
        node.body = self.statements(node.body)
        node.orelse = self.statements(node.orelse)
        return node

    def target(self, node):
        """The target of a loop: a name that is a row stays as it is."""
        if isinstance(node, ast.Name) and node.id in self.scope.rows:
            return node
        if isinstance(node, ast.Tuple):
            node.elts = [self.target(e) for e in node.elts]
            return node
        return self.visit(node)

    def source(self, node):
        """What a loop goes through: an array, or enumerate() or zip() of arrays, or anything else."""
        if self.scope.kind(node):
            if self.flat and isinstance(node, ast.Name) and self.whole(node.id):
                raise Refused(f"a loop over its array '{node.id}' that Party does not compile")
            return self.array(node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("enumerate", "zip") and not node.keywords:
            node.args = [self.source(a) for a in node.args]
            return node
        return self.visit(node)

    def visit_Return(self, node):
        scope = self.scope
        if node.value is None:
            return node
        if isinstance(node.value, ast.Name) and node.value.id in scope.arrays:
            if scope.origin.get(node.value.id) is not None:
                return ast.Return(None)         # the caller has this array already
            return node
        before = self.before.get(id(node))
        value = self.visit(node.value)
        if self.tagged and before is not None:
            value = ast.Tuple([value, self.flag(before.value)], ast.Load())
        return ast.Return(value)

    # ---- expressions

    def visit_Name(self, node):
        if node.id in self.scope.arrays:
            raise Refused(f"a use of its array '{node.id}' that Party does not compile")
        if node.id in self.module.np:
            raise Refused("a use of NumPy that Party does not compile")
        return node

    def visit_Subscript(self, node):
        scope = self.scope
        if isinstance(node.value, ast.Attribute) and node.value.attr == "shape" and scope.kind(node.value.value):
            which = node.slice.value if isinstance(node.slice, ast.Constant) else None
            measured = self.flat_length(node.value.value, which)
            if measured is not None:
                return measured
            whole, kind = self.array(node.value.value), scope.kind(node.value.value)
            if which == 0:
                return call("len", whole)
            if which == 1 and kind[1] == "2":
                return call("len", ast.Subscript(whole, ast.Constant(0), ast.Load()))
            raise Refused("a use of .shape that Party does not compile")
        got = self.item(node, node.ctx)
        if got is not None:
            return got
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        scope = self.scope
        kind = scope.kind(node.value)
        if kind:
            if node.attr == "ndim":
                return ast.Constant(int(kind[1]))
            if node.attr == "size" and self.flat and isinstance(node.value, ast.Name):
                if self.whole(node.value.id):
                    return ast.BinOp(self.size(node.value.id, 0), ast.Mult(), self.size(node.value.id, 1))
                if self.base(node.value.id):
                    return self.size(self.base(node.value.id), 1)
            whole = self.array(node.value)
            if node.attr == "size":
                if kind[1] == "1":
                    return call("len", whole)
                return ast.BinOp(call("len", whole), ast.Mult(), call("len", ast.Subscript(copy.deepcopy(whole), ast.Constant(0), ast.Load())))
            if node.attr == "ndim":
                return ast.Constant(int(kind[1]))
            raise Refused(f"a use of its array '{scope.base(node.value)}' that Party does not compile (.{node.attr})")
        if isinstance(node.value, ast.Name) and node.value.id in self.module.np:
            if node.attr in CONSTANTS:
                return ast.Attribute(ast.Name("math", ast.Load()), node.attr, ast.Load())
            raise Refused(f"np.{node.attr}")
        return self.generic_visit(node)

    def flat_length(self, node, which):
        """len() of an array of two dimensions or of a row, or .shape[which] of one, when arrays are
        one list: the number kept beside the list. None for anything else."""
        if not self.flat:
            return None
        if isinstance(node, ast.Name):
            if self.whole(node.id) and which in (0, 1):
                return self.size(node.id, which)
            base = self.base(node.id)
            return self.size(base, 1) if base and which == 0 else None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and self.whole(node.value.id) and which == 0 \
                and not isinstance(node.slice, (ast.Slice, ast.Tuple)):
            return self.size(node.value.id, 1)          # len(g[i]): every row is as long
        return None

    def visit_Call(self, node):
        scope = self.scope
        f = node.func
        recipe = self.how(node)
        if isinstance(f, ast.Name) and f.id == "len" and len(node.args) == 1 and not node.keywords and scope.kind(node.args[0]):
            measured = self.flat_length(node.args[0], 0)
            if measured is not None:
                return measured
        made = scope.numpy_call(node)
        if made:
            if made in ("sqrt", "abs", "fabs") and len(node.args) == 1 and not node.keywords:
                if scope.kind(node.args[0]):
                    raise Refused(f"np.{made}() of a whole array")
                value = self.visit(node.args[0])
                if made == "sqrt":
                    return self.computed(recipe, lambda ops: ast.Call(ast.Attribute(ast.Name("math", ast.Load()), "sqrt", ast.Load()), ops, []), [value])
                return self.computed(recipe, lambda ops: call("abs", ops[0]), [value])
            if made in MAKERS or (made.endswith("_like") and made[:-5] in MAKERS):
                raise Refused(f"np.{made}() that is not given a name of its own")
            raise Refused(f"np.{made}()")
        if isinstance(f, ast.Attribute) and scope.kind(f.value):
            raise Refused(f"a use of its array '{scope.base(f.value)}' that Party does not compile (.{f.attr}())")
        if isinstance(f, ast.Name) and f.id not in scope.arrays:
            name = f.id
            kinds = [scope.kind(a) for a in node.args]
            if name in self.module.candidates:
                if node.keywords:
                    raise Refused(f"a call of {name}() with keywords")
                callee = self.module.instance(name, scope.call_kinds(name, node.args), self.flat)
                self.use(callee)
                for i, (arg, kind) in enumerate(zip(node.args, kinds)):
                    if kind and i in callee.writes:
                        self.wrote(scope.base(arg))
                return ast.Call(ast.Name(callee.name, ast.Load()), [self.array(a) if k else self.visit(a) for a, k in zip(node.args, kinds)], [])
            if any(kinds):
                if node.keywords:
                    raise Refused(f"{name}() of an array, with keywords")
                if name == "sum" and len(node.args) == 1:
                    helper = "__party_sum_" + kinds[0][0]
                    self.use(helper)
                    if kinds[0][1] != "1":
                        raise Refused("sum() of an array of two dimensions")
                    return call(helper, self.array(node.args[0]))
                if name == "len" and len(node.args) == 1:
                    return call("len", self.array(node.args[0]))
                if name in ("min", "max", "sorted", "list", "any", "all", "reversed") and len(node.args) == 1 and kinds[0][1] == "1":
                    return call(name, self.array(node.args[0]))
                if name in ("enumerate", "zip"):
                    return self.source(node)
                which = next(scope.base(a) for a, k in zip(node.args, kinds) if k)
                raise Refused(f"{name}() of its array '{which}'")
            if self.strict:         # NumPy's numbers do these another way than Python's own
                if name == "sum":
                    raise Refused("sum() of something that is not an array")
                if name == "round" and len(node.args) + len(node.keywords) > 1:
                    raise Refused("round() to a number of digits")
                if name in ("str", "repr"):
                    raise Refused("text made from its numbers")
            if name in self.module.functions:
                self.use(name)
            if name == "abs" and recipe is not None and len(node.args) == 1:
                return self.computed(recipe, lambda ops: call("abs", ops[0]), [self.visit(node.args[0])])
        return self.generic_visit(node)


# ---- at run time ----------------------------------------------------------

def install(module, source, path, shown, folder, every=False):
    """Puts a compiled version, made at the first call, in front of every function of `module` that
    could work on arrays and does enough for that to pay (with `every`: also the ones that do not).
    `folder` is where the compiled parts are kept, `shown` what the file is called in reports.
    Returns the names of the functions."""
    if "numpy" not in source:
        return []
    import types
    about = Module(source)
    done = []
    for name in sorted(about.candidates if every else about.candidates & about.busy()):
        plain = module.__dict__.get(name)
        fn = about.functions[name]
        a = fn.args
        if not isinstance(plain, types.FunctionType) or plain.__module__ != module.__name__:
            continue
        if fn.decorator_list or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or len(a.args) > MOST_PARAMS or None in about.takes(fn):
            continue
        setattr(module, name, dispatcher(plain, about, name, path, shown, folder, trial=not every))
        done.append(name)
    return done


INT_MIN, INT_MAX = -2 ** 63, 2 ** 63 - 1


SMALL = 256         # arrays of up to this many numbers in all: is handing them over worth it? Measured.
TRIALS = 6          # calls that are timed for that, half of them compiled and half in Python
QUICK = 0.0001      # larger arrays are measured too when a compiled call takes less than this many seconds
RESTING = 20        # calls in a row that Python answered before a function is left alone for a while


def dispatcher(plain, about, name, path, shown, folder, trial=True):
    """The function that stands in front of `plain`.

    Handing arrays to compiled code costs a few microseconds a call, whatever their size. For a
    function that is called on a handful of numbers that can be more than the loop cost in Python,
    and such a function may be called a million times. So for small arrays the first calls are
    timed, compiled and in Python by turns (each call still runs once, one way or the other), and
    after that the faster way is used for arrays of about that size. Larger arrays are timed the
    same way when the compiled call turns out to be quick: a function that looks at forty numbers of
    eight thousand costs more to hand over than to run, and a quick compiled call means the Python
    one cannot take long either. `trial=False` leaves all of that out."""
    import functools
    from .autorun import fits
    takes = about.takes(about.functions[name])
    count = len(takes)
    table, said, codes = {}, set(), {}
    trials = {}             # (kinds, size class) -> True: compiled is faster, False: Python is, a list: still timing
    clock = time.perf_counter
    lock = threading.Lock()

    def report(text):
        if text not in said:
            said.add(text)
            print(f"[party] {shown}: {text}", file=sys.stderr, flush=True)

    def build(key):
        with lock:
            if key in table:
                return table[key]
            arrays = [k for k in key if k in WORDS]
            what = ", ".join(WORDS[k] for k in arrays) if arrays else "numbers"
            began = time.perf_counter()
            try:
                from . import accel
                derived, export, writes, result, strict, flat = about.derived(name, key)
                stem = os.path.splitext(os.path.basename(path))[0]
                copy_path = os.path.join(folder, f"{stem}__{name}__{'_'.join(k or 'x' for k in key)}.py")
                try:
                    with open(copy_path, encoding="utf-8") as f:
                        same = f.read() == derived
                except OSError:
                    same = False
                if not same:
                    with open(copy_path, "w", encoding="utf-8") as f:
                        f.write(derived)
                library = accel.load(copy_path)
                spec = library._manifest["functions"].get(export)
                if spec is None:
                    raise Refused(library._manifest.get("skipped", {}).get(export, "Party could not compile it"))
                scalar = spec["rspec"][1] if result[0] == "tagged" else spec["rspec"]
                if result[0] in ("plain", "numpy", "tagged") and scalar not in ("int", "float", "bool") and (strict or result[0] != "plain"):
                    raise Refused("it returns something that is neither a number nor an array")
                if result[0] == "new" and spec["rspec"] != accel_list(result[1][0] + "1" if flat else result[1]):
                    raise Refused("the array it returns is not of one type")
                if result[0] in ("none", "param") and spec["rspec"] != "none":
                    raise Refused("it returns something on a path where Python gives None")
                kinds = [k if k in WORDS else None for k in key]
                fast = guarded(library._array_caller(export, kinds, writes, result, flat), writes, [i for i, k in enumerate(kinds) if k])
                report(f"compiled {name} for {what} ({time.perf_counter() - began:.2f} s)")
            except Refused as why:
                fast = None
                report(f"{name} stays with CPython for {what} ({why})")
            except Exception as e:      # the compiler, the assembler, the disk: Python runs the function
                fast = None
                report(f"{name} stays with CPython for {what} ({(str(e).splitlines() or [type(e).__name__])[0][:160]})")
            table[key] = fast
            return fast

    rest = [0, 0]           # calls still to pass straight on to Python; calls in a row that ended there

    @functools.wraps(plain)
    def call(*args, **kwargs):
        # Working out what the arguments are costs a microsecond, also when the answer is "Python".
        # After twenty such calls in a row the next thousand go straight there.
        if rest[0]:
            rest[0] -= 1
            return plain(*args, **kwargs)
        if trial:
            if rest[1] >= RESTING:
                rest[0], rest[1] = 1000, 0
            rest[1] += 1
        if not kwargs and len(args) == count:
            numpy = sys.modules.get("numpy")
            array = numpy.ndarray if numpy is not None else None
            key = []
            size = -1
            for v, how in zip(args, takes):
                t = type(v)
                if how == "array" or (how == "open" and t is array):
                    if t is not array or array is None:
                        break
                    size = v.size if size < 0 else size + v.size
                    code = codes.get(v.dtype.str)
                    dims = v.ndim
                    if code is None:
                        if not codes:
                            codes.update(CODES)
                            if numpy.__version__.split(".")[0].isdigit() and int(numpy.__version__.split(".")[0]) >= 2:
                                codes.update(NARROW_CODES)
                            code = codes.get(v.dtype.str)
                    if code is None:
                        if v.dtype.kind in "fiub":
                            report(f"{name} stays with CPython for arrays of {v.dtype.name} (Party compiles {', '.join(sorted(set(NAMES[c] for c in codes.values())))})")
                        break
                    if (dims != 1 and dims != 2) or v.size == 0:
                        break
                    key.append(code + ("1" if dims == 1 else "2"))
                elif how == "open":
                    if t is int and INT_MIN <= v <= INT_MAX:
                        key.append("int")
                    elif t is float:
                        key.append("float")
                    elif t is bool:
                        key.append("bool")
                    else:
                        break
                elif fits(v, how):
                    key.append(None)
                else:
                    break
            else:
                key = tuple(key)
                fast = table[key] if key in table else build(key)
                if fast is not None:
                    if trial and size >= 0:
                        where = (key, size.bit_length())
                        state = trials.get(where)
                        if type(state) is list and state[0] >= TRIALS:     # timed often enough: the faster way from here on
                            state = trials[where] = state[1] < state[2]
                        if state is not True:
                            if state is False:
                                counts[1] += 1
                                return plain(*args, **kwargs)
                            if size > SMALL and (state is None or state[0] < 0):
                                # Larger arrays: two compiled calls first (the very first is slow for other
                                # reasons). Only if one was quick is Python given its turns.
                                began = clock()
                                try:
                                    result = fast(args)
                                except Exception:
                                    counts[1] += 1
                                    return plain(*args, **kwargs)
                                took = clock() - began
                                counts[0] += 1
                                if state is None:
                                    trials[where] = [-1, took, float("inf")]
                                else:
                                    best = min(took, state[1])
                                    trials[where] = [1, best, float("inf")] if best < QUICK else True
                                return result
                            if state is None:
                                state = trials[where] = [0, float("inf"), float("inf")]
                            turn = state[0]
                            state[0] = turn + 1
                            began = clock()
                            if turn % 2:
                                counts[1] += 1
                                result = plain(*args, **kwargs)
                                state[2] = min(state[2], clock() - began)
                                return result
                            try:
                                result = fast(args)
                                state[1] = min(state[1], clock() - began)
                                counts[0] += 1
                                return result
                            except Exception:
                                counts[1] += 1
                                return plain(*args, **kwargs)
                    try:
                        result = fast(args)
                        counts[0] += 1
                        rest[1] = 0
                        return result
                    except Exception:       # overflow, a zero divisor, anything: Python and NumPy decide what happens
                        pass
        counts[1] += 1
        return plain(*args, **kwargs)

    counts = [0, 0]                 # calls answered by compiled code, and by Python
    call.__party_arrays__ = table
    call.__party_calls__ = counts
    call.__party_trials__ = trials
    return call


def accel_list(kind):
    item = "float" if kind[0] in FLOATING else "int"
    return ["list", item] if kind[1] == "1" else ["list", ["list", item]]


def guarded(caller, writes, array_at):
    """The compiled function works on copies, so it must not be used where Python's would see one
    array through another, or would be refused the write."""
    if not writes:
        return caller

    def call(args):
        numpy = sys.modules["numpy"]
        for i in writes:
            if not args[i].flags.writeable:
                raise ValueError("an array that cannot be written to")
            for j in array_at:
                if j != i and numpy.may_share_memory(args[i], args[j]):
                    raise ValueError("two arrays that share their numbers")
        return caller(args)

    return call
