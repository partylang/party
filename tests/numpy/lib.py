"""Checks party/numpy/_lib.py against NumPy itself, function by function.

    PARTY_NUMPY_LIB_ON=numpy python tests/numpy/lib.py [name ...]

Every case is a function of (xp, f): xp is the module to make arrays with and f
the function under test. It is run once with NumPy and its function, and once
with the module _lib.py runs on and _lib's function; the two results must have
the same values, dtypes, shapes and types, or raise the same kind of exception.
One line is printed per function, `name: same/total`, then the total. A name in
_lib.__all__ with no case counts as one failure. Each plain function's signature
is compared with NumPy's as one more check. PARTY_NUMPY_LIB_FILE names another
copy of _lib.py to check.
"""
import importlib.util
import inspect
import io
import itertools
import math
import os
import random
import struct
import sys
import tempfile
import warnings
import zipfile

import numpy

HERE = os.path.dirname(os.path.abspath(__file__))
ON_NUMPY = os.environ.get("PARTY_NUMPY_LIB_ON") == "numpy"
CASES = {}          # name -> [(case, expects an exception, tolerance)]


def C(name, *cases, close=0.0):
    """Cases for one function that NumPy answers with a value. `close` is a relative tolerance, 0 for exact."""
    CASES.setdefault(name, []).extend((case, False, close) for case in cases)


def R(name, *cases):
    """Cases for one function that NumPy answers with an exception."""
    CASES.setdefault(name, []).extend((case, True, 0.0) for case in cases)


def load_lib():
    """The module under test: by path when it runs on NumPy, from the cup otherwise."""
    if ON_NUMPY:
        path = os.environ.get("PARTY_NUMPY_LIB_FILE") or os.path.join(HERE, "..", "..", "party", "numpy", "_lib.py")
        spec = importlib.util.spec_from_file_location("party_numpy_lib", path)
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        return lib
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    from party.numpy import _lib
    return _lib


PLAIN = {bool: "bool", int: "int64", float: "float64", complex: "complex128"}


def norm(x):
    """A result as plain Python data that says its type, dtype, shape and values."""
    if hasattr(x, "dtype") and hasattr(x, "shape") and hasattr(x, "tolist"):
        what = "array" if type(x).__name__ == "ndarray" else "scalar"
        return (what, str(x.dtype), tuple(x.shape), x.tolist())
    if type(x) in PLAIN and not ON_NUMPY:       # the cup may give plain Python numbers where NumPy gives its scalars
        return ("scalar", PLAIN[type(x)], (), x)
    if isinstance(x, (tuple, list)):
        return (type(x).__name__, [norm(v) for v in x])
    if isinstance(x, dict):
        return ("dict", [(norm(k), norm(v)) for k, v in sorted(x.items())])
    if x is None or isinstance(x, (bool, int, float, complex, str, bytes)):
        return (type(x).__name__, x)
    if type(x).__name__.startswith("dtype") or type(x).__name__.endswith("DType"):
        return ("dtype", str(x))
    if isinstance(x, type):
        return ("type", x.__name__)
    return (type(x).__name__, repr(x))


def same(a, b, tol):
    """Whether two normalized results agree: exactly, or numbers within the relative tolerance `tol`."""
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if type(a) is not type(b) or len(a) != len(b):
            return False
        if a and a[0] in ("array", "scalar") and len(a) == 4 and "32" in str(a[1]) and tol:
            tol = max(tol, 2e-6)                # single precision keeps about seven digits
        return all(same(x, y, tol) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    if isinstance(a, (float, complex)):
        if a == b or (a != a and b != b):
            return True
        if isinstance(a, complex):
            return same(a.real, b.real, tol) and same(a.imag, b.imag, tol) or \
                (tol > 0 and abs(a - b) <= tol * max(abs(a), abs(b)))
        return tol > 0 and math.isclose(a, b, rel_tol=tol, abs_tol=tol * 1e-3)
    return a == b


def outcome(case, xp, f):
    """What a case gives: ("ok", normalized result) or ("raise", name of the exception type)."""
    try:
        return ("ok", norm(case(xp, f)))
    except Exception as e:
        return ("raise", type(e).__name__)


def signature(f):
    """A function's arguments as (name, kind, default) triples, or None when Python cannot tell."""
    try:
        params = inspect.signature(f).parameters.values()
    except (TypeError, ValueError):
        return None
    return [(p.name, p.kind.name, repr(p.default)) for p in params]


def check(name, lib):
    """(how many checks of one function agree with NumPy, how many there are, what went wrong)."""
    ref, ours = getattr(numpy, name), getattr(lib, name)
    good = total = 0
    wrong = []
    if inspect.isfunction(ours) and not isinstance(ref, numpy.ufunc) and signature(ref) is not None:
        total += 1
        if signature(ref) == signature(ours):
            good += 1
        else:
            wrong.append(f"signature {inspect.signature(ours)} is not NumPy's {inspect.signature(ref)}")
    for i, (case, raises, tol) in enumerate(CASES.get(name, ())):
        total += 1
        want, got = outcome(case, numpy, ref), outcome(case, lib.np, ours)
        if (want[0] == "raise") != raises:
            wrong.append(f"case {i}: bad case, NumPy gave {str(want)[:200]}")
        elif want[0] == got[0] and (same(want[1], got[1], tol) if want[0] == "ok" else want[1] == got[1]):
            good += 1
        else:
            wrong.append(f"case {i}: NumPy {str(want)[:300]}\n      here  {str(got)[:300]}")
    if name not in CASES:
        total += 1
        wrong.append("no case")
    return good, total, wrong


def main(names=None, only_with_cases=False):
    """Run the checks, print one line per function and the total; return how many checks differ."""
    warnings.simplefilter("ignore")
    lib = load_lib()
    names = names or (sorted(CASES) if only_with_cases else list(lib.__all__))
    good = total = 0
    for name in names:
        g, t, wrong = check(name, lib)
        good, total = good + g, total + t
        print(f"{name}: {g}/{t}")
        for line in wrong:
            print("   ", line)
    close = sorted(name for name in names if any(tol for _, _, tol in CASES.get(name, ())))
    print(f"total: {good}/{total} checks the same as NumPy, over {len(names)} names")
    print("compared within a tolerance, not exactly:", " ".join(close) or "none")
    return total - good


# ================================================================ broadcasting

C("broadcast_shapes",
  lambda xp, f: f((2, 1), (3,)), lambda xp, f: f(), lambda xp, f: f(5, (1,)), lambda xp, f: f((0,), (1,)),
  lambda xp, f: f((1, 2), (3, 1), (3, 2)))
R("broadcast_shapes", lambda xp, f: f((2,), (3,)), lambda xp, f: f((1, 2), (3, 1), (3, 4)))
C("broadcast_to",
  lambda xp, f: f(xp.array([1, 2, 3]), (2, 3)), lambda xp, f: f(xp.array(-0.0), (2,)), lambda xp, f: f(1.5, 3),
  lambda xp, f: f(xp.zeros((3, 1), dtype=xp.float32), (2, 3, 4)), lambda xp, f: f(xp.array([True]), (0,)))
R("broadcast_to", lambda xp, f: f(xp.array([1, 2, 3]), (2,)), lambda xp, f: f(xp.array([1, 2]), ()),
  lambda xp, f: f(xp.array([1]), (-1,)))
C("broadcast_arrays",
  lambda xp, f: f(xp.array([1, 2, 3]), xp.array([[1.0], [2.0]])), lambda xp, f: f(), lambda xp, f: f(3, xp.zeros((2, 0))))
R("broadcast_arrays", lambda xp, f: f(xp.zeros(2), xp.zeros(3)))
C("atleast_3d",
  lambda xp, f: f(1.0), lambda xp, f: f(xp.arange(3)), lambda xp, f: f(xp.ones((2, 3))), lambda xp, f: f(xp.ones((2, 3, 4, 5))),
  lambda xp, f: f(1, xp.arange(2)), lambda xp, f: f())
C("take_along_axis",
  lambda xp, f: f(xp.array([[3, 1, 2], [9, 7, 8]]), xp.array([[1, 2, 0], [1, 2, 0]]), axis=1),
  lambda xp, f: f(xp.array([[3., 1, 2], [9, 7, 8]]), xp.array([[1], [-1]]), axis=1),
  lambda xp, f: f(xp.array([[3., 1, 2], [9, 7, 8]]), xp.array([[1, 0, 1]]), axis=0),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), xp.array([[[0], [2], [1]]]), axis=-1),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), xp.array([[[0, 1, 2, 2]], [[1, 1, 0, 0]]]), axis=1),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), xp.array([5, 0, 2]), axis=None),
  lambda xp, f: f(xp.zeros((2, 0)), xp.zeros((2, 0), dtype=xp.int64), axis=1),
  lambda xp, f: f(xp.array([True, False]), xp.array([1, 1, 0])))
R("take_along_axis",
  lambda xp, f: f(xp.arange(6).reshape(2, 3), xp.array([[3]]), axis=1),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), xp.array([0]), axis=1),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), xp.array([[0.5]]), axis=1),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), xp.array([[0]]), axis=2))


# ================================================================ making and reshaping arrays

# ---------------------------------------------------------------- grids and index makers

C("meshgrid",
  lambda xp, f: f(xp.arange(3), xp.arange(2.0)),
  lambda xp, f: f(xp.arange(3), xp.arange(2.0), indexing='ij'),
  lambda xp, f: f(xp.arange(3), xp.arange(2.0), sparse=True),
  lambda xp, f: f(xp.arange(3), xp.arange(2.0), xp.array([True, False]), sparse=True, indexing='ij'),
  lambda xp, f: f(xp.arange(3, dtype=xp.int32), xp.arange(2, dtype=xp.float32), xp.arange(4), copy=False),
  lambda xp, f: f(xp.arange(3)), lambda xp, f: f(), lambda xp, f: f(1.5, xp.array([[1, 2], [3, 4]])),
  lambda xp, f: f(xp.zeros(0), xp.arange(2)), lambda xp, f: f([1, 2], [3.0, xp.nan, xp.inf], [5]))
R("meshgrid", lambda xp, f: f(xp.arange(3), indexing='ji'))
C("indices",
  lambda xp, f: f((2, 3)), lambda xp, f: f((2, 3), sparse=True), lambda xp, f: f((2, 3, 4), dtype=xp.float32),
  lambda xp, f: f(()), lambda xp, f: f((), sparse=True), lambda xp, f: f((0, 2)), lambda xp, f: f([3], dtype=xp.int32),
  lambda xp, f: f((2, 2), dtype=bool))
R("indices", lambda xp, f: f(3), lambda xp, f: f((-1, 2)))
C("ix_",
  lambda xp, f: f([0, 1], [2, 4]), lambda xp, f: f(xp.array([True, False, True]), xp.arange(2)),
  lambda xp, f: f([], [1.5, 2.5], xp.array([1], dtype=xp.int32)), lambda xp, f: f(), lambda xp, f: f(xp.arange(3.0)))
R("ix_", lambda xp, f: f([[0, 1]]), lambda xp, f: f(1))
C("mgrid",
  lambda xp, f: f[0:5], lambda xp, f: f[0:5, 0:3], lambda xp, f: f[-1:1:5j], lambda xp, f: f[0:1:0.25, 1:3],
  lambda xp, f: f[0:2:3j, 0:4:2], lambda xp, f: f[:3, :2, :2], lambda xp, f: f[0.0:2], lambda xp, f: f[1:2:1j],
  lambda xp, f: f[2:8:2], lambda xp, f: f[0:0], lambda xp, f: f[0:3, 5:5], lambda xp, f: f[0.5:3.5, 0:2])
C("ogrid",
  lambda xp, f: f[0:5], lambda xp, f: f[0:5, 0:3], lambda xp, f: f[-1:1:5j], lambda xp, f: f[0:1:0.25, 1:3],
  lambda xp, f: f[0:2:3j, 0:4:2, :2], lambda xp, f: f[0:0, 1:2])
C("r_",
  lambda xp, f: f[1, 2, 3], lambda xp, f: f[xp.array([1, 2, 3]), 0, 0, xp.array([4.5, 5])], lambda xp, f: f[0:5],
  lambda xp, f: f[-1:1:6j, [0] * 3, 5, 6], lambda xp, f: f[1:10:2, 0.5],
  lambda xp, f: f['-1', xp.array([[0, 1, 2], [3, 4, 5]]), xp.array([[0, 1, 2], [3, 4, 5]])],
  lambda xp, f: f['0,2', [1, 2, 3], [4, 5, 6]], lambda xp, f: f['0,2,0', [1, 2, 3], [4, 5, 6]],
  lambda xp, f: f['1,2,0', [1, 2, 3], [4, 5, 6]], lambda xp, f: f['0,3,1', xp.arange(4).reshape(2, 2), xp.arange(4).reshape(2, 2)], lambda xp, f: f['0,3,0', [1, 2], xp.zeros((3, 1, 1))], lambda xp, f: f['2,3,-2', [1, 2], [3, 4]],
  lambda xp, f: f[xp.array([1, 2], dtype=xp.int8), 5], lambda xp, f: f[xp.array([1, 2], dtype=xp.float32), 2.5],
  lambda xp, f: f[xp.array([True]), 2], lambda xp, f: f[xp.array([[1, 2]]), xp.array([[3, 4]])], lambda xp, f: f[2.5],
  lambda xp, f: f[xp.zeros(0), 1], lambda xp, f: len(f), lambda xp, f: f[1:4, xp.float32(2)])
R("r_", lambda xp, f: f[1, '0'], lambda xp, f: f['x', 1], lambda xp, f: f['1,q', 1], lambda xp, f: f[()],
  lambda xp, f: f[xp.zeros((2, 2)), xp.zeros(3)])
C("c_",
  lambda xp, f: f[xp.array([1, 2, 3]), xp.array([4, 5, 6])], lambda xp, f: f[xp.array([[1, 2, 3]]), 0, 0, xp.array([[4, 5, 6]])],
  lambda xp, f: f[1:4, 2.0:5.0], lambda xp, f: f[[1.5, 2], xp.zeros((2, 3), dtype=xp.float32)], lambda xp, f: f[0:3],
  lambda xp, f: f[xp.zeros((2, 2, 2)), xp.ones((2, 2, 1))], lambda xp, f: len(f))
R("c_", lambda xp, f: f[xp.arange(3), xp.arange(2)])
C("s_", lambda xp, f: f[1:5], lambda xp, f: f[1:5, ::2], lambda xp, f: f[3], lambda xp, f: f[..., None, 2],
  lambda xp, f: xp.arange(10)[f[2::3]])
C("index_exp", lambda xp, f: f[1:5], lambda xp, f: f[1:5, ::2], lambda xp, f: f[3], lambda xp, f: f[..., None, 2],
  lambda xp, f: xp.arange(10)[f[2::3]])
C("ndindex",
  lambda xp, f: list(f(2, 3)), lambda xp, f: list(f((2, 3))), lambda xp, f: list(f()), lambda xp, f: list(f(0, 2)),
  lambda xp, f: list(f(3)), lambda xp, f: next(f(2, 2, 2)), lambda xp, f: list(f(())), lambda xp, f: (it := f(2), next(it), next(it))[1:])
R("ndindex", lambda xp, f: f(-1), lambda xp, f: f(2, -3), lambda xp, f: next(f(0)))
C("ndenumerate",
  lambda xp, f: list(f(xp.array([[1, 2], [3, 4]]))), lambda xp, f: list(f(xp.array(1.5))), lambda xp, f: list(f(xp.zeros((0, 2)))),
  lambda xp, f: list(f(xp.arange(3, dtype=xp.float32))), lambda xp, f: list(f([True, False])),
  lambda xp, f: list(f(xp.arange(8, dtype=xp.int32).reshape(2, 2, 2)))[5], lambda xp, f: next(f([xp.nan])))
R("ndenumerate", lambda xp, f: next(f(xp.zeros(0))))
C("fromfunction",
  lambda xp, f: f(lambda i, j: i + j, (3, 3)), lambda xp, f: f(lambda i, j: i * j, (2, 3), dtype=int),
  lambda xp, f: f(lambda i: i ** 2, (4,), dtype=xp.float32), lambda xp, f: f(lambda i, j, k=1: i + j + k, (2, 2), k=10),
  lambda xp, f: f(lambda: 7, ()), lambda xp, f: f(lambda i, j: i == j, (2, 0)), lambda xp, f: f(lambda i, j, k: i + j + k, (2, 1, 2)))
R("fromfunction", lambda xp, f: f(lambda i: i, (2, 2)), lambda xp, f: f(lambda i: i, (-1,)))
C("fromiter",
  lambda xp, f: f((x * x for x in range(5)), float), lambda xp, f: f(iter(range(10)), xp.int32, count=4),
  lambda xp, f: f([], xp.float32), lambda xp, f: f([1, 0, 2], bool), lambda xp, f: f(range(3), dtype=xp.int64, count=3),
  lambda xp, f: f([1.5, float("nan"), float("inf")], xp.float64), lambda xp, f: f(iter([1, 2, 3]), int, 0))
R("fromiter", lambda xp, f: f(range(3), float, count=5), lambda xp, f: f(5, float), lambda xp, f: f([[1, 2], [3, 4]], float),
  lambda xp, f: f(range(3)))

# ---------------------------------------------------------------- triangles and diagonals

C("tri",
  lambda xp, f: f(3), lambda xp, f: f(3, 5), lambda xp, f: f(3, 5, 2), lambda xp, f: f(3, 5, -1, dtype=int),
  lambda xp, f: f(4, k=-10), lambda xp, f: f(4, k=10, dtype=bool), lambda xp, f: f(0), lambda xp, f: f(2, 0),
  lambda xp, f: f(3, M=2, k=1, dtype=xp.float32), lambda xp, f: f(xp.int32(2), xp.int64(3)), lambda xp, f: f(-2, 3))
R("tri", lambda xp, f: f("a"), lambda xp, f: f(None))
C("tril",
  lambda xp, f: f(xp.arange(12).reshape(3, 4)), lambda xp, f: f(xp.arange(12.0).reshape(3, 4), 1),
  lambda xp, f: f(xp.arange(12).reshape(4, 3), k=-1), lambda xp, f: f(xp.arange(24, dtype=xp.float32).reshape(2, 3, 4)),
  lambda xp, f: f(xp.ones((3, 3), dtype=bool), -1), lambda xp, f: f(xp.arange(3)), lambda xp, f: f(xp.zeros((0, 3))),
  lambda xp, f: f([[1, 2], [3, 4]], 5), lambda xp, f: f(xp.array([[xp.nan, xp.inf], [-xp.inf, 1]])),
  lambda xp, f: f(xp.arange(9, dtype=xp.int32).reshape(3, 3), -5))
R("tril", lambda xp, f: f(xp.array(3)))
C("triu",
  lambda xp, f: f(xp.arange(12).reshape(3, 4)), lambda xp, f: f(xp.arange(12.0).reshape(3, 4), 1),
  lambda xp, f: f(xp.arange(12).reshape(4, 3), k=-1), lambda xp, f: f(xp.arange(24, dtype=xp.float32).reshape(2, 3, 4)),
  lambda xp, f: f(xp.ones((3, 3), dtype=bool), -1), lambda xp, f: f(xp.arange(3)), lambda xp, f: f(xp.zeros((0, 3))),
  lambda xp, f: f([[1, 2], [3, 4]], 5), lambda xp, f: f(xp.array([[xp.nan, xp.inf], [-xp.inf, 1]])),
  lambda xp, f: f(xp.arange(9, dtype=xp.int32).reshape(3, 3), -5))
R("triu", lambda xp, f: f(xp.array(3)))
C("tril_indices",
  lambda xp, f: f(4), lambda xp, f: f(4, 2), lambda xp, f: f(3, -1, 5), lambda xp, f: f(3, m=2), lambda xp, f: f(0),
  lambda xp, f: f(3, k=-5), lambda xp, f: f(2, k=5))
R("tril_indices", lambda xp, f: f("a"))
C("triu_indices",
  lambda xp, f: f(4), lambda xp, f: f(4, 2), lambda xp, f: f(3, -1, 5), lambda xp, f: f(3, m=2), lambda xp, f: f(0),
  lambda xp, f: f(3, k=-5), lambda xp, f: f(2, k=5))
R("triu_indices", lambda xp, f: f("a"))
C("tril_indices_from",
  lambda xp, f: f(xp.zeros((3, 3))), lambda xp, f: f(xp.zeros((2, 4)), k=1), lambda xp, f: f(xp.zeros((4, 2), dtype=xp.int32), -1),
  lambda xp, f: f(xp.zeros((0, 0))))
R("tril_indices_from", lambda xp, f: f(xp.zeros(3)), lambda xp, f: f(xp.zeros((2, 2, 2))))
C("triu_indices_from",
  lambda xp, f: f(xp.zeros((3, 3))), lambda xp, f: f(xp.zeros((2, 4)), k=1), lambda xp, f: f(xp.zeros((4, 2), dtype=xp.int32), -1),
  lambda xp, f: f(xp.zeros((0, 0))))
R("triu_indices_from", lambda xp, f: f(xp.zeros(3)), lambda xp, f: f(xp.zeros((2, 2, 2))))
C("mask_indices",
  lambda xp, f: f(3, lambda m, k: xp.where(xp.arange(3).reshape(3, 1) <= xp.arange(3) - k, m, 0)),
  lambda xp, f: f(3, lambda m, k: xp.where(xp.arange(3).reshape(3, 1) <= xp.arange(3) - k, m, 0), 1),
  lambda xp, f: f(0, lambda m, k: m), lambda xp, f: f(2, lambda m, k: m * 0))
R("mask_indices", lambda xp, f: f(-1, lambda m, k: m))
C("diag_indices", lambda xp, f: f(3), lambda xp, f: f(2, 3), lambda xp, f: f(0), lambda xp, f: f(4, ndim=1), lambda xp, f: f(2, 0))
R("diag_indices", lambda xp, f: f("a"))
C("diag_indices_from",
  lambda xp, f: f(xp.zeros((3, 3))), lambda xp, f: f(xp.zeros((2, 2, 2), dtype=xp.float32)), lambda xp, f: f(xp.zeros((0, 0))))
R("diag_indices_from", lambda xp, f: f(xp.zeros(3)), lambda xp, f: f(xp.zeros((2, 3))), lambda xp, f: f(xp.zeros((2, 2, 3))))
C("diagonal",
  lambda xp, f: f(xp.arange(12).reshape(3, 4)), lambda xp, f: f(xp.arange(12.0).reshape(3, 4), 1),
  lambda xp, f: f(xp.arange(12).reshape(3, 4), -1), lambda xp, f: f(xp.arange(12).reshape(3, 4), offset=7),
  lambda xp, f: f(xp.arange(12).reshape(4, 3), -7), lambda xp, f: f(xp.arange(24, dtype=xp.float32).reshape(2, 3, 4)),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 1, 1, 2), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), -1, -1, 0),
  lambda xp, f: f(xp.arange(24, dtype=xp.int32).reshape(2, 3, 4), 0, 2, 1), lambda xp, f: f(xp.zeros((0, 3))),
  lambda xp, f: f(xp.eye(3, dtype=bool)), lambda xp, f: f([[1, 2], [3, 4]]), lambda xp, f: f(xp.arange(16).reshape(2, 2, 2, 2), 0, 1, 3),
  lambda xp, f: f(xp.array([[xp.nan, 1], [2, xp.inf]]), axis1=1, axis2=0))
R("diagonal", lambda xp, f: f(xp.arange(3)), lambda xp, f: f(xp.zeros((2, 2)), 0, 0, 0), lambda xp, f: f(xp.zeros((2, 2)), 0, 0, 2),
  lambda xp, f: f(xp.zeros((2, 2)), axis1=-3), lambda xp, f: f(xp.zeros((2, 2, 2)), 0, 1, -2))
C("diagflat",
  lambda xp, f: f([1, 2, 3]), lambda xp, f: f(xp.array([[1.5, 2], [3, 4]])), lambda xp, f: f([1, 2], 1), lambda xp, f: f([1, 2], k=-2),
  lambda xp, f: f(xp.array([], dtype=xp.float32)), lambda xp, f: f(5), lambda xp, f: f(xp.array([True, False]), -1),
  lambda xp, f: f(xp.zeros(0), 2), lambda xp, f: f(xp.array([1, 2], dtype=xp.int32)), lambda xp, f: f([xp.nan, xp.inf], 1))
R("diagflat", lambda xp, f: f([1, 2], "a"))


def _filled(a, *args, **kwargs):
    """A case for fill_diagonal: the array `a` makes, after the call."""
    def case(xp, f):
        arr = a(xp)
        return f(arr, *args, **kwargs), arr
    return case


C("fill_diagonal",
  _filled(lambda xp: xp.zeros((3, 3)), 5), _filled(lambda xp: xp.zeros((3, 3), dtype=xp.int32), 2.7),
  _filled(lambda xp: xp.zeros((5, 3)), 4), _filled(lambda xp: xp.zeros((5, 3)), 4, wrap=True),
  _filled(lambda xp: xp.zeros((7, 2)), [1, 2, 3], wrap=True), _filled(lambda xp: xp.zeros((3, 5)), [1, 2, 3, 4]),
  _filled(lambda xp: xp.zeros((2, 2, 2), dtype=xp.float32), 1), _filled(lambda xp: xp.zeros((3, 3, 3, 3), dtype=bool), True),
  _filled(lambda xp: xp.zeros((0, 0)), 1), _filled(lambda xp: xp.arange(12.0).reshape(3, 4), float("nan")),
  _filled(lambda xp: xp.ones((4, 4), dtype=xp.int64), [[7, 8], [9, 10]]), _filled(lambda xp: xp.zeros((3, 3)), [1, 2]),
  _filled(lambda xp: xp.zeros((2, 6)), 3, wrap=True),
  lambda xp, f: (a := xp.zeros((4, 3)), f(a.T, [1, 2, 3]), a)[2])
R("fill_diagonal", _filled(lambda xp: xp.zeros(3), 1), _filled(lambda xp: xp.zeros((2, 2, 3)), 1), lambda xp, f: f([[1, 2], [3, 4]], 0))
C("vander",
  lambda xp, f: f([1, 2, 3, 5]), lambda xp, f: f(xp.array([1.5, 2, 3]), 4), lambda xp, f: f([1, 2, 3], increasing=True),
  lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.float32), 5, True), lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.int32), 2),
  lambda xp, f: f([1, 2], 0), lambda xp, f: f([1, 2], 1), lambda xp, f: f([]), lambda xp, f: f(xp.array([True, False]), 3),
  lambda xp, f: f([xp.nan, xp.inf, -1.25], 4), lambda xp, f: f(xp.array([0.1, 0.7, 1.3, 2.9]), 9))
R("vander", lambda xp, f: f(3), lambda xp, f: f([[1, 2]]))

# ---------------------------------------------------------------- number ranges

C("logspace",
  lambda xp, f: f(0, 3, 4), lambda xp, f: f(0, 1), lambda xp, f: f(0, 3, 4, endpoint=False), lambda xp, f: f(0, 3, 4, base=2),
  lambda xp, f: f(1.0, 2.0, 7, base=xp.e), lambda xp, f: f(0, 3, 4, dtype=int), lambda xp, f: f(0, 3, 4, dtype=xp.float32),
  lambda xp, f: f(xp.array([0, 1]), xp.array([2, 3]), 3), lambda xp, f: f(xp.array([0, 1]), xp.array([2, 3]), 3, axis=1),
  lambda xp, f: f(0, 2, 3, base=xp.array([2, 10])), lambda xp, f: f(0, 2, 3, base=[[2], [3]], axis=-1),
  lambda xp, f: f(0, 3, 0), lambda xp, f: f(0, 3, 1), lambda xp, f: f(-2.5, 2.5, 11), lambda xp, f: f(0, xp.inf, 3))
R("logspace", lambda xp, f: f(0, 3, -1), lambda xp, f: f(0, 3, 2.5))
C("geomspace",
  lambda xp, f: f(1, 1000, 4), lambda xp, f: f(1, 1000, 3, endpoint=False), lambda xp, f: f(1, 256, 9, dtype=int),
  lambda xp, f: f(1000, 1, 4), lambda xp, f: f(-1000, -1, 4), lambda xp, f: f(1.0, 2.0), lambda xp, f: f(1, 8, 4, dtype=xp.float32),
  lambda xp, f: f(xp.array([1, 2]), xp.array([8, 16]), 4), lambda xp, f: f(xp.array([1.0, 2.0]), 16, 5, axis=1),
  lambda xp, f: f(xp.float32(1), xp.float32(10), 5), lambda xp, f: f(1, 10, 0), lambda xp, f: f(1, 10, 1), lambda xp, f: f(3, 3, 2),
  lambda xp, f: f(xp.array([-1, 2.0]), xp.array([-8, 32.0]), 4, axis=-1), lambda xp, f: f(1e-300, 1e300, 7))
R("geomspace", lambda xp, f: f(0, 10, 3), lambda xp, f: f(1, 0, 3), lambda xp, f: f(1, 10, -1))

# ---------------------------------------------------------------- moving elements around

C("roll",
  lambda xp, f: f(xp.arange(10), 2), lambda xp, f: f(xp.arange(10), -2), lambda xp, f: f(xp.arange(10.0).reshape(2, 5), 1),
  lambda xp, f: f(xp.arange(10).reshape(2, 5), 1, axis=0), lambda xp, f: f(xp.arange(10).reshape(2, 5), -1, axis=1),
  lambda xp, f: f(xp.arange(10).reshape(2, 5), (1, 1), axis=(1, 0)), lambda xp, f: f(xp.arange(10).reshape(2, 5), (2, 1), axis=(1, 1)),
  lambda xp, f: f(xp.arange(24, dtype=xp.float32).reshape(2, 3, 4), 1, axis=(0, 1, 2)),
  lambda xp, f: f(xp.arange(24, dtype=xp.int32).reshape(2, 3, 4), (1, 2, 3), axis=-1), lambda xp, f: f(xp.arange(5), 12),
  lambda xp, f: f(xp.zeros((0, 3)), 1, axis=0), lambda xp, f: f(xp.array([True, False, False]), 1), lambda xp, f: f(xp.array(5), 3),
  lambda xp, f: f([1, 2, 3], 1), lambda xp, f: f(xp.arange(6).reshape(2, 3), (1, 2)), lambda xp, f: f(xp.arange(4), 0),
  lambda xp, f: f(xp.array([xp.nan, 1, xp.inf]), 1, 0), lambda xp, f: f(xp.arange(6).reshape(2, 3), 1, [0, 1]))
R("roll", lambda xp, f: f(xp.arange(10), 1, axis=1), lambda xp, f: f(xp.arange(10).reshape(2, 5), (1, 2, 3), axis=(0, 1)),
  lambda xp, f: f(xp.arange(10).reshape(2, 5), [[1, 2]], axis=0), lambda xp, f: f(xp.array(5), 1, 0))
C("rollaxis",
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 2), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 0, 3),
  lambda xp, f: f(xp.arange(24.0).reshape(2, 3, 4), 1, -1), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), -1, 1),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 1, 1), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 1, 2),
  lambda xp, f: f(xp.zeros((2, 0, 3), dtype=xp.float32), 2, 0), lambda xp, f: f(xp.arange(3), 0, 1))
R("rollaxis", lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 3), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 0, 4),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 0, -4), lambda xp, f: f([1, 2], 0))
C("fliplr",
  lambda xp, f: f(xp.arange(6).reshape(2, 3)), lambda xp, f: f(xp.arange(24.0).reshape(2, 3, 4)), lambda xp, f: f([[1, 2], [3, 4]]),
  lambda xp, f: f(xp.zeros((2, 0))), lambda xp, f: f(xp.array([[True, False]])), lambda xp, f: f(xp.arange(6, dtype=xp.float32).reshape(3, 2)))
R("fliplr", lambda xp, f: f(xp.arange(3)), lambda xp, f: f(1))
C("flipud",
  lambda xp, f: f(xp.arange(6).reshape(2, 3)), lambda xp, f: f(xp.arange(24.0).reshape(2, 3, 4)), lambda xp, f: f([1, 2, 3]),
  lambda xp, f: f(xp.zeros((0, 2))), lambda xp, f: f(xp.array([True, False])), lambda xp, f: f(xp.arange(6, dtype=xp.int32).reshape(3, 2)))
R("flipud", lambda xp, f: f(1))
C("rot90",
  lambda xp, f: f(xp.arange(6).reshape(2, 3)), lambda xp, f: f(xp.arange(6).reshape(2, 3), 2), lambda xp, f: f(xp.arange(6.0).reshape(2, 3), 3),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), 4), lambda xp, f: f(xp.arange(6).reshape(2, 3), -1), lambda xp, f: f(xp.arange(6).reshape(2, 3), 5),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 1, (1, 2)), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 1, (2, 0)),
  lambda xp, f: f(xp.arange(24, dtype=xp.float32).reshape(2, 3, 4), 3, (-1, 0)), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), 2, axes=(0, -1)),
  lambda xp, f: f([[1, 2], [3, 4]]), lambda xp, f: f(xp.zeros((0, 2))), lambda xp, f: f(xp.array([[True, False]]), k=3),
  lambda xp, f: f(xp.arange(4).reshape(2, 2), 1, [1, 0]), lambda xp, f: f(xp.arange(4, dtype=xp.int32).reshape(2, 2), xp.int64(1)))
R("rot90", lambda xp, f: f(xp.arange(3)), lambda xp, f: f(xp.zeros((2, 2)), 1, (0, 0)), lambda xp, f: f(xp.zeros((2, 2)), 1, (0, 2)),
  lambda xp, f: f(xp.zeros((2, 2)), 1, (0, 1, 2)), lambda xp, f: f(xp.zeros((2, 2)), 1, (0, -2)), lambda xp, f: f(xp.array(1)))
C("resize",
  lambda xp, f: f(xp.arange(4), (2, 3)), lambda xp, f: f(xp.arange(4.0), 10), lambda xp, f: f(xp.arange(6).reshape(2, 3), (2, 2)),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), (3, 4)), lambda xp, f: f(xp.zeros(0), (2, 2)), lambda xp, f: f(xp.arange(3, dtype=xp.float32), (0,)),
  lambda xp, f: f(5, (2, 2)), lambda xp, f: f([1, 2, 3], ()), lambda xp, f: f(xp.array([True, False]), (3,)), lambda xp, f: f([1, 2, 3], xp.int64(5)),
  lambda xp, f: f(xp.arange(3, dtype=xp.int32), [2, 2]), lambda xp, f: f(xp.arange(4), (2, 0, 3)))
R("resize", lambda xp, f: f(xp.arange(4), (-1, 2)), lambda xp, f: f(xp.arange(4), -1))
C("append",
  lambda xp, f: f([1, 2, 3], [[4, 5, 6], [7, 8, 9]]), lambda xp, f: f(xp.arange(6).reshape(2, 3), [[7, 8, 9]], axis=0),
  lambda xp, f: f(xp.arange(6.0).reshape(2, 3), xp.array([[7], [8]]), axis=1), lambda xp, f: f(xp.arange(6).reshape(2, 3), 1.5),
  lambda xp, f: f(xp.zeros(0), xp.zeros(0)), lambda xp, f: f(xp.array([1, 2], dtype=xp.int32), xp.array([3], dtype=xp.float32)),
  lambda xp, f: f(xp.array([True]), [False, True]), lambda xp, f: f(xp.zeros((2, 3, 4)), xp.ones((2, 3, 1)), axis=-1), lambda xp, f: f(1, 2),
  lambda xp, f: f(xp.array([1.0, xp.nan]), xp.inf))
R("append", lambda xp, f: f(xp.arange(6).reshape(2, 3), [7, 8, 9], axis=0), lambda xp, f: f(xp.arange(6).reshape(2, 3), [[7, 8]], axis=0),
  lambda xp, f: f(xp.arange(3), [1], axis=1))
C("insert",
  lambda xp, f: f(xp.arange(6), 1, 99), lambda xp, f: f(xp.arange(6).reshape(3, 2), 1, 6), lambda xp, f: f(xp.arange(6).reshape(3, 2), 1, 6, axis=1),
  lambda xp, f: f(xp.arange(6).reshape(3, 2), [1], [[7], [8], [9]], axis=1), lambda xp, f: f(xp.arange(6).reshape(3, 2), 1, [7, 8, 9], axis=1),
  lambda xp, f: f(xp.arange(6.0), [2, 2], [7.5, 8.5]), lambda xp, f: f(xp.arange(6), slice(2, 4), [7, 8]), lambda xp, f: f(xp.arange(6), [2, 2], [7.9, False]),
  lambda xp, f: f(xp.arange(8).reshape(2, 4), (1, 3), 999, axis=1), lambda xp, f: f(xp.arange(8).reshape(2, 4), [3, 1, -1], [[1], [2]], axis=1),
  lambda xp, f: f(xp.arange(8, dtype=xp.float32).reshape(2, 4), [0, 2], xp.array([[10, 20, 30, 40], [50, 60, 70, 80]]), axis=0),
  lambda xp, f: f(xp.arange(4), -1, 9), lambda xp, f: f(xp.arange(4), 4, 9), lambda xp, f: f(xp.arange(4), [], []), lambda xp, f: f(xp.zeros(0), 0, 1.5),
  lambda xp, f: f(xp.arange(4), xp.array([True, False, True, False]), [8, 9]), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), [1, 3], 7, axis=-1),
  lambda xp, f: f(xp.arange(24, dtype=xp.int32).reshape(2, 3, 4), 1, xp.arange(8).reshape(2, 4), axis=1), lambda xp, f: f(xp.array(5), 0, 1),
  lambda xp, f: f(xp.array([True, False]), 1, 0), lambda xp, f: f([1, 2, 3], slice(None), 0), lambda xp, f: f(xp.arange(5.0), [0, 5, 2], [1.5, xp.inf, xp.nan]),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), [0, 1], [1, 2], axis=1), lambda xp, f: f(xp.arange(3), xp.int64(1), xp.array([7, 8])),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), [1, 2], xp.array([[[5]]])), lambda xp, f: f(xp.arange(6.0).reshape(2, 3), slice(0, 2), xp.array([[[5], [6]]]), axis=1))
R("insert", lambda xp, f: f(xp.arange(4), 5, 9), lambda xp, f: f(xp.arange(4), -5, 9), lambda xp, f: f(xp.arange(4), [[1, 2]], 9),
  lambda xp, f: f(xp.arange(4), 1, 9, axis=1), lambda xp, f: f(xp.arange(4), [1, 9], 0), lambda xp, f: f(xp.arange(6).reshape(2, 3), 2, [[1], [2]]), lambda xp, f: f(xp.arange(5), 1, xp.inf),
  lambda xp, f: f(xp.arange(4), xp.array([[True, False]]), 9))
C("delete",
  lambda xp, f: f(xp.arange(6), 1), lambda xp, f: f(xp.arange(12).reshape(3, 4), 1, 0), lambda xp, f: f(xp.arange(12.0).reshape(3, 4), slice(None, None, 2), 1),
  lambda xp, f: f(xp.arange(12).reshape(3, 4), [1, 3, 5]), lambda xp, f: f(xp.arange(12).reshape(3, 4), [0, -1], axis=1),
  lambda xp, f: f(xp.arange(6), xp.array([True, False, True, False, False, True])), lambda xp, f: f(xp.arange(6), slice(4, 1, -1)),
  lambda xp, f: f(xp.arange(6), slice(1, 1)), lambda xp, f: f(xp.arange(6), []), lambda xp, f: f(xp.arange(6), -1), lambda xp, f: f(xp.arange(6), [2, 2, 2]),
  lambda xp, f: f(xp.arange(24, dtype=xp.float32).reshape(2, 3, 4), 1, -2), lambda xp, f: f(xp.arange(24, dtype=xp.int32).reshape(2, 3, 4), [[0, 1], [2, 3]], 2),
  lambda xp, f: f(xp.array([True, False, True]), 0), lambda xp, f: f(xp.array(5), 0), lambda xp, f: f([1.5, xp.nan, xp.inf], [0]),
  lambda xp, f: f(xp.arange(6), xp.array([1])), lambda xp, f: f(xp.arange(6), xp.int64(-2)), lambda xp, f: f(xp.zeros((2, 0)), slice(None), 0),
  lambda xp, f: f(xp.arange(6), slice(None)), lambda xp, f: f(xp.arange(10), slice(1, 9, 3)))
R("delete", lambda xp, f: f(xp.arange(6), 6), lambda xp, f: f(xp.arange(6), -7), lambda xp, f: f(xp.arange(6), [1, 7]), lambda xp, f: f(xp.arange(6), 1, 1),
  lambda xp, f: f(xp.arange(6), xp.array([True, False])), lambda xp, f: f(xp.arange(6), 1.5), lambda xp, f: f(xp.arange(6), [1.0, 2.0]),
  lambda xp, f: f(xp.arange(6), True), lambda xp, f: f(xp.array(5), 0, 0))
C("trim_zeros",
  lambda xp, f: f(xp.array([0, 0, 1, 2, 0, 3, 0])), lambda xp, f: f(xp.array([0, 0, 1.5, 2, 0, 3, 0]), 'f'), lambda xp, f: f(xp.array([0, 0, 1, 2, 0, 3, 0]), 'B'),
  lambda xp, f: f([0, 1, 2, 0]), lambda xp, f: f((0, 1, 2, 0), 'b'), lambda xp, f: f(xp.zeros(3)), lambda xp, f: f(xp.zeros(0)), lambda xp, f: f(xp.array([1, 2])),
  lambda xp, f: f(xp.array([[0, 0, 0], [0, 1, 0], [0, 2, 3], [0, 0, 0]])), lambda xp, f: f(xp.array([[0, 0, 0], [0, 1, 0], [0, 2, 3], [0, 0, 0]]), axis=0),
  lambda xp, f: f(xp.array([[0, 0, 0], [0, 1, 0], [0, 2, 3], [0, 0, 0]], dtype=xp.float32), 'f', axis=-1),
  lambda xp, f: f(xp.array([[0, 0, 0], [0, 1, 0], [0, 2, 3], [0, 0, 0]], dtype=xp.int32), 'b', axis=(0, 1)), lambda xp, f: f(xp.zeros((2, 3))),
  lambda xp, f: f(xp.array([False, True, False])), lambda xp, f: f(xp.array(0)), lambda xp, f: f(xp.array([0, xp.nan, 0, xp.inf, 0.0])),
  lambda xp, f: f(xp.zeros((2, 3, 4)), axis=1), lambda xp, f: f(xp.array([0, 1, 0]), axis=()))
R("trim_zeros", lambda xp, f: f(xp.array([0, 1]), 'x'), lambda xp, f: f(xp.array([0, 1]), axis=1), lambda xp, f: f(xp.array([0, 1]), 5))

# ---------------------------------------------------------------- splitting and joining

C("array_split",
  lambda xp, f: f(xp.arange(8), 3), lambda xp, f: f(xp.arange(9.0), 4), lambda xp, f: f(xp.arange(8), [3, 5, 6, 10]), lambda xp, f: f(xp.arange(12).reshape(3, 4), 2),
  lambda xp, f: f(xp.arange(12).reshape(3, 4), 3, axis=1), lambda xp, f: f(xp.arange(12).reshape(3, 4), [1, 1], -1), lambda xp, f: f(xp.arange(3), 5),
  lambda xp, f: f(xp.arange(24, dtype=xp.float32).reshape(2, 3, 4), 2, axis=-2), lambda xp, f: f([1, 2, 3, 4, 5], 2), lambda xp, f: f(xp.zeros(0), 2),
  lambda xp, f: f(xp.arange(6), xp.array([2, 4])), lambda xp, f: f(xp.arange(6), []), lambda xp, f: f(xp.array([True, False, True]), [1]),
  lambda xp, f: f(xp.arange(6, dtype=xp.int32), [4, 2]), lambda xp, f: f(xp.arange(6), [-2]))
R("array_split", lambda xp, f: f(xp.arange(8), 0), lambda xp, f: f(xp.arange(8), -1), lambda xp, f: f(xp.arange(8), 2, axis=1), lambda xp, f: f(xp.array(1), 1))
C("hsplit",
  lambda xp, f: f(xp.arange(16.0).reshape(4, 4), 2), lambda xp, f: f(xp.arange(16).reshape(4, 4), [3, 6]), lambda xp, f: f(xp.arange(6), 3),
  lambda xp, f: f(xp.arange(8).reshape(2, 2, 2), 2), lambda xp, f: f(xp.arange(6, dtype=xp.float32), [1, 4]), 
  lambda xp, f: f(xp.zeros((2, 0)), 1), lambda xp, f: f(xp.array([True, False]), 2))
R("hsplit", lambda xp, f: f([[1, 2], [3, 4]], 2), lambda xp, f: f(xp.arange(6), 4), lambda xp, f: f(xp.array(1), 1), lambda xp, f: f(xp.arange(6), 0))
C("vsplit",
  lambda xp, f: f(xp.arange(16.0).reshape(4, 4), 2), lambda xp, f: f(xp.arange(16).reshape(4, 4), [3, 6]), lambda xp, f: f(xp.arange(8).reshape(2, 2, 2), 2),
  lambda xp, f: f(xp.arange(6, dtype=xp.int32).reshape(3, 2), 3), lambda xp, f: f([[1, 2], [3, 4]], [1]), lambda xp, f: f(xp.zeros((0, 2)), 1))
R("vsplit", lambda xp, f: f(xp.arange(6), 2), lambda xp, f: f(xp.arange(6).reshape(3, 2), 2))
C("dsplit",
  lambda xp, f: f(xp.arange(16.0).reshape(2, 2, 4), 2), lambda xp, f: f(xp.arange(16).reshape(2, 2, 4), [3, 6]),
  lambda xp, f: f(xp.arange(16, dtype=xp.float32).reshape(1, 2, 2, 4), 2), lambda xp, f: f([[[1, 2]]], [1]), lambda xp, f: f(xp.zeros((1, 1, 0)), 3))
R("dsplit", lambda xp, f: f(xp.arange(6).reshape(3, 2), 2), lambda xp, f: f(xp.arange(6).reshape(1, 2, 3), 2))
C("dstack",
  lambda xp, f: f((xp.array([1, 2, 3]), xp.array([2, 3, 4]))), lambda xp, f: f([xp.array([[1], [2], [3]]), xp.array([[2.5], [3], [4]])]),
  lambda xp, f: f((xp.zeros((2, 3, 1)), xp.ones((2, 3, 2), dtype=xp.float32))), lambda xp, f: f([1, 2]), lambda xp, f: f([xp.arange(3)]),
  lambda xp, f: f((xp.array([True]), xp.array([2], dtype=xp.int32))), lambda xp, f: f([xp.zeros((0,)), xp.zeros((0,))]),
  lambda xp, f: f((xp.zeros((2, 2, 2, 2)), xp.ones((2, 2, 1, 2)))))
R("dstack", lambda xp, f: f((xp.zeros(2), xp.zeros(3))), lambda xp, f: f([]))
C("unstack",
  lambda xp, f: f(xp.arange(6).reshape(2, 3)), lambda xp, f: f(xp.arange(6.0).reshape(2, 3), axis=1), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), axis=-1),
  lambda xp, f: f(xp.arange(3, dtype=xp.float32)), lambda xp, f: f(xp.zeros((0, 2))), lambda xp, f: f(xp.array([[True, False]]), axis=-2))
R("unstack", lambda xp, f: f(xp.array(1)), lambda xp, f: f(xp.arange(3), axis=1), lambda xp, f: f(xp.arange(3), 0))
C("block",
  lambda xp, f: f([[xp.ones((2, 2)), xp.zeros((2, 3))], [xp.zeros((1, 2)), xp.ones((1, 3))]]), lambda xp, f: f([1, 2, 3]),
  lambda xp, f: f([xp.array([1, 2]), xp.array([3.5])]), lambda xp, f: f([[xp.array([1, 2])], [xp.array([3, 4])]]), lambda xp, f: f(xp.arange(3)),
  lambda xp, f: f(5), lambda xp, f: f([[1, 2], [3, 4]]), lambda xp, f: f([[[1]], [[2]]]), lambda xp, f: f([xp.zeros((2, 2, 2)), xp.ones((2, 2, 1))]),
  lambda xp, f: f([[xp.array(1, dtype=xp.int32), xp.zeros((1, 2), dtype=xp.float32)]]), lambda xp, f: f([[xp.array([True])], [xp.array([False])]]),
  lambda xp, f: f([[xp.zeros((2, 0))], [xp.zeros((1, 0))]]), lambda xp, f: f([[[xp.arange(2)], [xp.arange(2)]], [[xp.arange(2)], [xp.arange(2)]]]),
  lambda xp, f: f([[xp.eye(2), xp.array([[5.0], [6.0]])]]))
R("block", lambda xp, f: f([[1, 2], [3]][0:0]), lambda xp, f: f([1, [2]]), lambda xp, f: f([[1], 2]), lambda xp, f: f(([1, 2], [3, 4])), lambda xp, f: f([(1, 2)]),
  lambda xp, f: f([[]]), lambda xp, f: f([xp.zeros((2, 2)), xp.zeros((3, 3))]), lambda xp, f: f([[xp.zeros((2, 2))], [xp.zeros((3, 3))]]))
C("concat",
  lambda xp, f: f((xp.arange(3), xp.arange(2.0))), lambda xp, f: f([xp.zeros((2, 2)), xp.ones((2, 1))], axis=1),
  lambda xp, f: f([xp.zeros((2, 2), dtype=xp.float32), xp.ones((1, 2), dtype=xp.int32)]), lambda xp, f: f([xp.zeros((2, 2)), xp.ones((2, 1))], axis=-1),
  lambda xp, f: f([xp.array([True]), xp.zeros(0)]))
R("concat", lambda xp, f: f([xp.zeros((2, 2)), xp.ones((2, 1))]), lambda xp, f: f([]))
C("permute_dims",
  lambda xp, f: f(xp.arange(6).reshape(2, 3)), lambda xp, f: f(xp.arange(24.0).reshape(2, 3, 4), (1, 2, 0)), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), axes=(-1, 0, 1)),
  lambda xp, f: f(xp.arange(3, dtype=xp.float32)), lambda xp, f: f(xp.array(1)))
R("permute_dims", lambda xp, f: f(xp.arange(6).reshape(2, 3), (0, 0)), lambda xp, f: f(xp.arange(6).reshape(2, 3), (0, 1, 2)))
C("matrix_transpose",
  lambda xp, f: f(xp.arange(6).reshape(2, 3)), lambda xp, f: f(xp.arange(24.0).reshape(2, 3, 4)), lambda xp, f: f([[1, 2], [3, 4]]),
  lambda xp, f: f(xp.zeros((0, 2), dtype=xp.float32)), lambda xp, f: f(xp.array([[True, False]])))
R("matrix_transpose", lambda xp, f: f(xp.arange(3)), lambda xp, f: f(1))
C("kron",
  lambda xp, f: f([1, 10, 100], [5, 6, 7]), lambda xp, f: f(xp.eye(2), xp.ones((2, 2))), lambda xp, f: f(xp.arange(6.0).reshape(2, 3), xp.array([1, 2])),
  lambda xp, f: f(xp.array([1, 2]), xp.arange(6).reshape(2, 3)), lambda xp, f: f(xp.arange(8).reshape(2, 2, 2), xp.arange(4, dtype=xp.float32).reshape(2, 2)),
  lambda xp, f: f(2, 3), lambda xp, f: f(2.5, xp.arange(3)), lambda xp, f: f(xp.arange(3), 2), lambda xp, f: f(xp.array([True, False]), xp.array([True, True])),
  lambda xp, f: f(xp.zeros((0, 2)), xp.ones((2, 2))), lambda xp, f: f(xp.array([1, 2], dtype=xp.int32), xp.array([[1.5, xp.nan], [xp.inf, 0]])),
  lambda xp, f: f(xp.array([[0.1, 0.2], [0.3, 0.7]]), xp.array([[1.1, 1.3], [1.7, 1.9]])), lambda xp, f: f(xp.ones((2, 1, 2)), xp.arange(3)))
R("kron", lambda xp, f: f("a", [1, 2]))

# ---------------------------------------------------------------- padding


def _stamp(vector, widths, axis, kwargs):
    """A padding function for pad's callable mode: writes a value into the padded ends."""
    value = kwargs.get("value", 10)
    vector[:widths[0]] = value
    if widths[1]:
        vector[-widths[1]:] = value + axis


_A = lambda xp: xp.array([1, 2, 3, 4, 5])
_M = lambda xp: xp.arange(12.0).reshape(3, 4)
_T = lambda xp: xp.arange(24, dtype=xp.int32).reshape(2, 3, 4)
C("pad",
  lambda xp, f: f(_A(xp), 2), lambda xp, f: f(_A(xp), (2, 3), 'constant', constant_values=(4, 6)), lambda xp, f: f(_M(xp), ((1, 2), (0, 3)), constant_values=((1, 2), (3, 4))),
  lambda xp, f: f(_M(xp), 1, constant_values=xp.nan), lambda xp, f: f(_T(xp), ((1, 0), (0, 2), (3, 1)), constant_values=7.9), lambda xp, f: f(_A(xp), 0),
  lambda xp, f: f(xp.array(5), 0), lambda xp, f: f(xp.zeros((0, 3)), ((1, 1), (2, 0))), lambda xp, f: f(xp.array([True, False]), 1, constant_values=True),
  lambda xp, f: f(_M(xp).astype(xp.float32), [(1,), (2,)]), lambda xp, f: f(_M(xp), {1: 2}), lambda xp, f: f(_T(xp), {0: (1, 0), -1: (0, 2)}, 'edge'),
  lambda xp, f: f([[1, 2], [3, 4]], [1, 2]), lambda xp, f: f(_A(xp), xp.array([[2, 1]])),
  lambda xp, f: f(_A(xp), (2, 3), 'edge'), lambda xp, f: f(_M(xp), ((1, 2), (2, 1)), 'edge'), lambda xp, f: f(_T(xp), 1, mode='edge'),
  lambda xp, f: f(xp.array([True, False]), 2, 'edge'), lambda xp, f: f(xp.zeros((0, 3)), ((0, 0), (1, 1)), 'edge'), lambda xp, f: f(xp.array([[xp.nan, 1], [xp.inf, 2]]), 1, 'edge'),
  lambda xp, f: f(_A(xp), (2, 3), 'reflect'), lambda xp, f: f(_A(xp), (2, 3), 'reflect', reflect_type='odd'), lambda xp, f: f(_A(xp), (11, 13), 'reflect'),
  lambda xp, f: f(_A(xp), (11, 13), 'reflect', reflect_type='odd'), lambda xp, f: f(_M(xp), ((4, 5), (7, 9)), 'reflect'), lambda xp, f: f(_T(xp), ((1, 2), (5, 0), (2, 9)), 'reflect'),
  lambda xp, f: f(xp.array([7]), 3, 'reflect'), lambda xp, f: f(xp.array([1, 2]), 5, 'reflect'), lambda xp, f: f(xp.array([True, False, False]), 4, 'reflect', reflect_type='odd'),
  lambda xp, f: f(_M(xp).astype(xp.float32), ((2, 0), (0, 6)), 'reflect', reflect_type='odd'), lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.uint8), 4, 'reflect', reflect_type='odd'),
  lambda xp, f: f(_A(xp), (2, 3), 'symmetric'), lambda xp, f: f(_A(xp), (2, 3), 'symmetric', reflect_type='odd'), lambda xp, f: f(_A(xp), (11, 13), 'symmetric'),
  lambda xp, f: f(_A(xp), (11, 13), 'symmetric', reflect_type='odd'), lambda xp, f: f(_M(xp), ((4, 5), (7, 9)), 'symmetric'), lambda xp, f: f(_T(xp), ((1, 2), (5, 0), (2, 9)), 'symmetric'),
  lambda xp, f: f(xp.array([7.5]), 3, 'symmetric'), lambda xp, f: f(xp.array([[1, 2]]), 3, 'symmetric', reflect_type='odd'),
  lambda xp, f: f(_A(xp), (2, 3), 'wrap'), lambda xp, f: f(_A(xp), (11, 13), 'wrap'), lambda xp, f: f(_M(xp), ((4, 5), (7, 9)), 'wrap'), lambda xp, f: f(_T(xp), ((1, 2), (5, 0), (2, 9)), 'wrap'),
  lambda xp, f: f(xp.array([7]), 3, 'wrap'), lambda xp, f: f(xp.array([True, False, False]), (0, 4), 'wrap'),
  lambda xp, f: f(_A(xp), (2, 3), 'maximum'), lambda xp, f: f(_A(xp), (2, 3), 'minimum', stat_length=2), lambda xp, f: f(_M(xp), ((1, 2), (2, 1)), 'maximum', stat_length=((1, 2), (3, 1))),
  lambda xp, f: f(_A(xp), (2, 3), 'mean'), lambda xp, f: f(_A(xp), (2, 3), 'mean', stat_length=(2, 3)), lambda xp, f: f(_M(xp) * 0.1, ((1, 2), (2, 1)), 'mean', stat_length=3),
  lambda xp, f: f(_T(xp), 1, 'mean'), lambda xp, f: f(_T(xp), 2, 'median'), lambda xp, f: f(_A(xp), (2, 3), 'median', stat_length=(2, 4)),
  lambda xp, f: f(xp.array([1.5, xp.nan, 2, 7, 3]), 2, 'median'), lambda xp, f: f(xp.array([1.5, xp.nan, 2, 7, 3]), 2, 'median', stat_length=2),
  lambda xp, f: f(xp.array([[True, False, False]]), 1, 'mean'), lambda xp, f: f(_M(xp).astype(xp.float32) / 3, 2, 'median', stat_length=((2, 3), (4, 1))),
  lambda xp, f: f(xp.array([1, 2, 4, 8], dtype=xp.int32), 3, 'mean', stat_length=3), lambda xp, f: f(_M(xp), 1, 'minimum', stat_length=100),
  lambda xp, f: f(_A(xp), (2, 3), 'linear_ramp'), lambda xp, f: f(_A(xp), (2, 3), 'linear_ramp', end_values=(5, -4)), lambda xp, f: f(_M(xp), ((1, 2), (3, 1)), 'linear_ramp', end_values=1.5),
  lambda xp, f: f(_T(xp), ((2, 0), (0, 3), (1, 4)), 'linear_ramp', end_values=((0, 1), (2, 3), (4, 5))), lambda xp, f: f(_M(xp).astype(xp.float32) * 0.3, 3, 'linear_ramp', end_values=0.7),
  lambda xp, f: f(_A(xp), 2, 'empty').shape, lambda xp, f: f(_M(xp), ((1, 2), (0, 3)), 'empty').dtype, lambda xp, f: f(_M(xp), ((1, 2), (0, 3)), 'empty')[1:-2, :4],
  lambda xp, f: f(_A(xp), 2, _stamp), lambda xp, f: f(_M(xp), ((1, 2), (0, 3)), _stamp, value=3), lambda xp, f: f(_T(xp), 1, _stamp, value=-1))
R("pad",
  lambda xp, f: f(_A(xp), 1.5), lambda xp, f: f(_A(xp), -1), lambda xp, f: f(_A(xp), (1, -1)), lambda xp, f: f(_A(xp), ((1, 2), (3, 4))), lambda xp, f: f(_A(xp), 1, 'nope'),
  lambda xp, f: f(_A(xp), 1, 'edge', constant_values=1), lambda xp, f: f(_A(xp), 1, 'constant', reflect_type='odd'), lambda xp, f: f(xp.zeros((0, 3)), 1, 'edge'),
  lambda xp, f: f(xp.zeros(0), 1, 'reflect'), lambda xp, f: f(_A(xp), 1, 'maximum', stat_length=0), lambda xp, f: f(_A(xp), 1, 'mean', stat_length=-1),
  lambda xp, f: f(_A(xp), xp.array([1], dtype=xp.uint8)), lambda xp, f: f(_M(xp), {0: "a"}), lambda xp, f: f(_M(xp), {5: 1}), lambda xp, f: f(_M(xp), 1, constant_values=((1, 2, 3),)))

# ---------------------------------------------------------------- copying with a change of type

C("astype",
  lambda xp, f: f(xp.array([1.7, -2.2]), int), lambda xp, f: f(xp.arange(3), xp.float32), lambda xp, f: f(xp.arange(3), xp.int64, copy=False),
  lambda xp, f: f(xp.array([0, 1, 2]), bool), lambda xp, f: f(xp.zeros((2, 0)), xp.int32), lambda xp, f: f(xp.array(1.5), int, device="cpu"),
  lambda xp, f: (a := xp.arange(3), f(a, xp.int64, copy=False) is a)[1], lambda xp, f: (a := xp.arange(3), f(a, xp.int64) is a)[1],
  lambda xp, f: (a := xp.arange(3), f(a, xp.float64, copy=False) is a)[1], lambda xp, f: f(xp.array([True, False]), xp.float64))
R("astype", lambda xp, f: f([1, 2], int), lambda xp, f: f(xp.arange(3), int, device="gpu"), lambda xp, f: f(xp.arange(3), "nope"), lambda xp, f: f(xp.arange(3)))


def _copied(dst, src, **kwargs):
    """A case for copyto: the array `dst` makes, after `src` was copied into it."""
    def case(xp, f):
        arr = dst(xp)
        return f(arr, src(xp), **kwargs), arr
    return case


C("copyto",
  _copied(lambda xp: xp.zeros(3), lambda xp: [1, 2, 3]), _copied(lambda xp: xp.zeros((2, 3)), lambda xp: xp.arange(3)), _copied(lambda xp: xp.zeros(3), lambda xp: 7),
  _copied(lambda xp: xp.zeros(3, dtype=xp.float32), lambda xp: xp.array([0.1, 0.2, 1e300])), _copied(lambda xp: xp.zeros(3, dtype=xp.int32), lambda xp: xp.arange(3, dtype=xp.int64)),
  _copied(lambda xp: xp.zeros(3, dtype=int), lambda xp: xp.array([1.7, -2.2, 3.5]), casting='unsafe'), _copied(lambda xp: xp.zeros(3), lambda xp: xp.array([True, False, True])),
  _copied(lambda xp: xp.arange(6.0).reshape(2, 3), lambda xp: -1, where=[True, False, True]),
  _copied(lambda xp: xp.arange(6).reshape(2, 3), lambda xp: xp.array([[10], [20]]), where=False), _copied(lambda xp: xp.zeros(3, dtype=bool), lambda xp: True),
  _copied(lambda xp: xp.zeros((2, 0)), lambda xp: 1), _copied(lambda xp: xp.zeros(3, dtype=xp.int64) + 2 ** 60 + 1, lambda xp: 5, where=[True, False, False]),
  _copied(lambda xp: xp.zeros(2, dtype=xp.float32), lambda xp: xp.array([1, 2], dtype=xp.int64), casting='same_kind'),
  _copied(lambda xp: xp.zeros(2, dtype=xp.int64), lambda xp: xp.array([1, 2], dtype=xp.int32), casting='safe'),
  _copied(lambda xp: xp.zeros(2), lambda xp: xp.array([1.5, xp.nan]), casting='no'), _copied(lambda xp: xp.zeros(3), lambda xp: xp.inf),
  _copied(lambda xp: xp.zeros(2, dtype=xp.int8), lambda xp: 100), _copied(lambda xp: xp.zeros(2, dtype=xp.int8), lambda xp: -128, casting='no'),
  _copied(lambda xp: xp.zeros(2), lambda xp: 2 ** 70, casting='safe'), _copied(lambda xp: xp.zeros(2, dtype=xp.int32), lambda xp: 2.5, casting='unsafe'),
  _copied(lambda xp: xp.zeros(2, dtype=bool), lambda xp: 300, casting='unsafe'), _copied(lambda xp: xp.zeros(2, dtype=xp.int64), lambda xp: 7, casting='equiv'),
  _copied(lambda xp: xp.zeros(2, dtype=xp.float32), lambda xp: True, casting='safe'), _copied(lambda xp: xp.zeros(2, dtype=xp.int64), lambda xp: xp.array([1, 2], dtype=xp.uint8), casting='same_kind'))
R("copyto",
  _copied(lambda xp: xp.zeros(3, dtype=int), lambda xp: xp.array([1.7, -2.2, 3.5])), _copied(lambda xp: xp.zeros(3, dtype=int), lambda xp: 1.5),
  _copied(lambda xp: xp.zeros(3), lambda xp: xp.arange(2)), _copied(lambda xp: xp.zeros(3, dtype=xp.float32), lambda xp: xp.arange(3.0), casting='safe'),
  _copied(lambda xp: xp.zeros(3, dtype=xp.float32), lambda xp: xp.arange(3.0), casting='no'), _copied(lambda xp: xp.zeros(3), lambda xp: 1, casting='nope'),
  lambda xp, f: f([0, 0], [1, 2]), _copied(lambda xp: xp.zeros(3, dtype=bool), lambda xp: xp.arange(3)),
  _copied(lambda xp: xp.zeros(2, dtype=xp.int8), lambda xp: xp.array([1, 2], dtype=xp.uint8), casting='safe'),
  _copied(lambda xp: xp.zeros(2, dtype=xp.uint8), lambda xp: xp.array([1, 2], dtype=xp.int8)),
  _copied(lambda xp: xp.zeros(2, dtype=xp.uint8), lambda xp: xp.array([1, 2], dtype=xp.int64), casting='same_kind'),
  _copied(lambda xp: xp.zeros(2, dtype=xp.int8), lambda xp: 300), _copied(lambda xp: xp.zeros(2, dtype=xp.uint8), lambda xp: -1, casting='unsafe'),
  _copied(lambda xp: xp.zeros(2, dtype=xp.float32), lambda xp: 3, casting='equiv'), _copied(lambda xp: xp.zeros(2, dtype=xp.int8), lambda xp: True, casting='no'),
  _copied(lambda xp: xp.zeros(2, dtype=bool), lambda xp: 1), _copied(lambda xp: xp.zeros(2), lambda xp: 1j))
C("asarray_chkfinite",
  lambda xp, f: f([1, 2, 3]), lambda xp, f: f([1.5, 2], dtype=xp.float32), lambda xp, f: f(xp.arange(6).reshape(2, 3)), lambda xp, f: f(1.5), lambda xp, f: f([]),
  lambda xp, f: f([True, False]), lambda xp, f: f(xp.arange(3, dtype=xp.int32), dtype=float), lambda xp, f: (a := xp.arange(3.0), f(a) is a)[1])
R("asarray_chkfinite", lambda xp, f: f([1, xp.nan]), lambda xp, f: f([xp.inf]), lambda xp, f: f(xp.array([[1.0, -xp.inf]], dtype=xp.float32)), lambda xp, f: f("a", dtype=float))


# ================================================================ picking, placing, sorting and sets

def ix_changed(make, change):
    """A case that makes an array, lets `change` alter it in place, and gives back (what change returned, the array)."""
    def case(xp, f):
        a = make(xp)
        return change(xp, f, a), a
    return case


def ix_parted(make, kth, **kw):
    """A case for partition: what NumPy promises about the result, not the order inside the two sides."""
    def case(xp, f):
        r = f(make(xp), kth, **kw)
        flat = r.reshape(-1).tolist() if r.ndim == 1 else None
        k = kth if isinstance(kth, int) else kth[0]
        rows = [flat] if flat is not None else xp.moveaxis(r, kw.get("axis", -1), -1).reshape(-1, r.shape[kw.get("axis", -1)]).tolist()
        return str(r.dtype), r.shape, [(row[k], sorted(row[:k]), sorted(row[k:])) for row in rows]
    return case


def ix_argparted(make, kth, **kw):
    """A case for argpartition: the indices are a permutation that puts the kth element in its sorted place."""
    def case(xp, f):
        a = xp.asarray(make(xp))
        r = f(a, kth, **kw)
        dtype = str(r.dtype)
        a = numpy.asarray(a.tolist()).reshape(a.shape)          # the comparison itself is done with NumPy's own tools
        r = numpy.asarray(r.tolist(), dtype=numpy.intp).reshape(r.shape)
        axis = kw.get("axis", -1)
        if axis is None:
            a, axis = a.reshape(-1), 0
        picked = numpy.moveaxis(numpy.take_along_axis(a, r, axis) if a.ndim else a.reshape(1), axis, -1)
        rows = picked.reshape(-1, picked.shape[-1]).tolist()
        index_rows = numpy.moveaxis(r, axis, -1).reshape(-1, r.shape[axis]).tolist()
        return dtype, r.shape, [sorted(row) for row in index_rows], \
            [(row[kth], sorted(row[:kth]), sorted(row[kth:])) for row in rows]
    return case


C("unravel_index",
  lambda xp, f: f(5, (2, 3)), lambda xp, f: f(xp.array(5), (2, 3)), lambda xp, f: f([1, 5], (2, 3), order="F"),
  lambda xp, f: f(xp.array([], dtype=xp.int64), (2, 3)), lambda xp, f: f(0, ()), lambda xp, f: f(True, (2, 3)),
  lambda xp, f: f(xp.array([1, 2], dtype=xp.int32), 6), lambda xp, f: f(xp.array([[0, 23], [7, 12]]), (2, 3, 4)),
  lambda xp, f: f(xp.array([[0, 23], [7, 12]]), (2, 3, 4), "F"), lambda xp, f: f(xp.arange(6), shape=(6, 1)),
  lambda xp, f: f(indices=xp.array([True, False]), shape=(1, 2)), lambda xp, f: f(xp.zeros(0, dtype=xp.int64), (0, 3)),
  lambda xp, f: f(xp.uint8(3), xp.array([2, 2])))
R("unravel_index",
  lambda xp, f: f(7, (2, 3)), lambda xp, f: f(-1, (2, 3)), lambda xp, f: f(1.5, (2, 3)), lambda xp, f: f(1, (2, 3), order="K"),
  lambda xp, f: f([], (2, 3)), lambda xp, f: f([0, 0], ()), lambda xp, f: f(0, (0,)), lambda xp, f: f(xp.array([0.0]), (2,)),
  lambda xp, f: f(1, ()), lambda xp, f: f(3, [2, 2.0]))
C("ravel_multi_index",
  lambda xp, f: f(([1, 0], [2, 1]), (2, 3)), lambda xp, f: f((1, 2), (2, 3)),
  lambda xp, f: f(([1, 5], [3, -1]), (2, 3), mode="wrap"), lambda xp, f: f(([1, 5], [3, -1]), (2, 3), mode=("clip", "wrap")),
  lambda xp, f: f(([1, 5], [3, -1]), (2, 3), mode="clip"), lambda xp, f: f(([1], [2]), (2, 3), order="F"),
  lambda xp, f: f(xp.array([[1, 0], [2, 1]]), (2, 3)), lambda xp, f: f(([[1, 0]], [2]), (2, 3)), lambda xp, f: f((), ()),
  lambda xp, f: f((xp.array([1, 0], dtype=xp.int32), xp.array([[3], [0]]), 2), (2, 4, 3), order="F"),
  lambda xp, f: f((xp.zeros(0, dtype=xp.int64), xp.zeros(0, dtype=xp.int64)), (2, 3)), lambda xp, f: f(([4],), 5),
  lambda xp, f: f(multi_index=([True], [False]), dims=(2, 2)),
  lambda xp, f: f((xp.zeros(0, dtype=xp.int64), xp.zeros(0, dtype=xp.int64)), (0, 3), mode="clip"))
R("ravel_multi_index",
  lambda xp, f: f(([1, 0], [3, 1]), (2, 3)), lambda xp, f: f(([1.0], [2]), (2, 3)), lambda xp, f: f(([1], [2], [3]), (2, 3)),
  lambda xp, f: f(([1], [2]), (2, 3), mode="x"), lambda xp, f: f(([1], [2]), (2, 3), mode=("clip",)),
  lambda xp, f: f(([-1], [2]), (2, 3)), lambda xp, f: f(([1, 2], [0, 1, 2]), (3, 3)), lambda xp, f: f(([0], [0]), (0, 3), mode="wrap"),
  lambda xp, f: f(([0], [0]), (2, 3.0)), lambda xp, f: f(([0], [0]), (2, 3), order="K"))
C("flatnonzero",
  lambda xp, f: f(xp.array([[0, 1], [2, 0]])), lambda xp, f: f(5), lambda xp, f: f(0.0), lambda xp, f: f(xp.zeros((2, 0))),
  lambda xp, f: f(xp.array([0.0, xp.nan, -0.0, xp.inf], dtype=xp.float32)), lambda xp, f: f(xp.array([[[True, False], [False, True]]])),
  lambda xp, f: f([]))
C("extract",
  lambda xp, f: f([1, 0, 1], [4, 5, 6]), lambda xp, f: f(xp.array([[True, False], [False, True]]), xp.arange(4).reshape(2, 2)),
  lambda xp, f: f([1, 0], [4, 5, 6]), lambda xp, f: f(1, 5), lambda xp, f: f(xp.arange(6.0) > 2.5, xp.arange(6.0).reshape(1, 2, 3)),
  lambda xp, f: f([], xp.array([], dtype=xp.float32)), lambda xp, f: f(xp.array([0.0, xp.nan]), xp.array([1, 2], dtype=xp.int32)))
R("extract", lambda xp, f: f([0, 0, 0, 1], [4, 5, 6]))

C("place",
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, a > 2, [9, 8])),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, a > 2, [1.5])),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, a > 9, [])),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [1, 0, 0, 0, 0, 2], [7])),
  ix_changed(lambda xp: xp.arange(6.0).reshape(2, 3), lambda xp, f, a: f(a, [[0, 1, 1, 1, 0, 1]], [7, 8, 9])),
  ix_changed(lambda xp: xp.zeros((2, 2, 2), dtype=xp.float32), lambda xp, f, a: f(a, xp.arange(8).reshape(2, 2, 2) % 3 == 0, xp.array([xp.nan, xp.inf, 2.5], dtype=xp.float32))),
  ix_changed(lambda xp: xp.array([True, False, True]), lambda xp, f, a: f(a, [True, True, False], [0, 5])),
  ix_changed(lambda xp: xp.zeros((0,), dtype=xp.int32), lambda xp, f, a: f(a, [], [1])),
  ix_changed(lambda xp: xp.arange(4, dtype=xp.int32), lambda xp, f, a: f(arr=a, mask=[1, 1, 1, 1], vals=xp.array([[10, 20], [30, 40], [50, 60]], dtype=xp.int8))),
  ix_changed(lambda xp: xp.arange(4.0), lambda xp, f, a: f(a, [0, 1, 1, 0], xp.array([True, False]))))
R("place",
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, a > 2, [])),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [1, 0], [7])),
  lambda xp, f: f([1, 2], [1, 0], [7]),
  ix_changed(lambda xp: xp.zeros(4, dtype=xp.float32), lambda xp, f, a: f(a, [1, 0, 0, 1], xp.array([1.5, 2.5]))),
  ix_changed(lambda xp: xp.arange(4, dtype=xp.int32), lambda xp, f, a: f(a, [1, 0, 0, 1], xp.array([1, 2]))))
C("put",
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [0, -1, 7], [1.9, 2.9], mode="wrap")),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [0, 7, -9], [9, 8, 7], mode="clip")),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [0, 1], [])),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [[0, 1], [0, 2]], [[5, 6], [7, 8]])),
  ix_changed(lambda xp: xp.arange(3), lambda xp, f, a: f(a, [True], [9])),
  ix_changed(lambda xp: xp.arange(3.0), lambda xp, f, a: f(a, 2, xp.nan)),
  ix_changed(lambda xp: xp.zeros((2, 2), dtype=xp.bool_), lambda xp, f, a: f(a, [1, 2], [5, 0])),
  ix_changed(lambda xp: xp.zeros((2, 2, 2), dtype=xp.float32), lambda xp, f, a: f(a, xp.array([-1, -8, 3]), xp.array([1.5, xp.inf]))),
  ix_changed(lambda xp: xp.arange(5, dtype=xp.int32), lambda xp, f, a: f(a, [], [1, 2])),
  ix_changed(lambda xp: xp.arange(5, dtype=xp.int32), lambda xp, f, a: f(a, [4, 0], 7)),
  ix_changed(lambda xp: xp.arange(5, dtype=xp.int32), lambda xp, f, a: f(a, ind=xp.array([1, 2, 3], dtype=xp.int32), v=[1, 2, 3, 4, 5], mode="raise")),
  ix_changed(lambda xp: xp.array(4.0), lambda xp, f, a: f(a, 0, 2.5)))
R("put",
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [0, 7], [9])),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [-7], [9])),
  ix_changed(lambda xp: xp.arange(3), lambda xp, f, a: f(a, [0], [9], mode="x")),
  lambda xp, f: f([1, 2, 3], [0], [1]),
  ix_changed(lambda xp: xp.zeros(0), lambda xp, f, a: f(a, [0], [9])))
C("putmask",
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, a > 2, [9, 8])),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, a > 2, [1.7, -2.5])),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, a > 2, [])),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [1, 0, 0, 0, 0, 2], 5)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, a > 1, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])),
  ix_changed(lambda xp: xp.arange(4.0), lambda xp, f, a: f(a, mask=a > 1, values=xp.inf)),
  ix_changed(lambda xp: xp.zeros((2, 1, 2), dtype=xp.float32), lambda xp, f, a: f(a, xp.array([[[True, False]], [[False, True]]]), xp.array([xp.nan, 2.0, 3.0], dtype=xp.float32))),
  ix_changed(lambda xp: xp.zeros(3), lambda xp, f, a: f(a, [True, True, False], xp.array([7, 8], dtype=xp.int32))),
  ix_changed(lambda xp: xp.array([True, False]), lambda xp, f, a: f(a, [True, True], [0, 3])),
  ix_changed(lambda xp: xp.zeros((0, 3), dtype=xp.int32), lambda xp, f, a: f(a, xp.zeros((0, 3), dtype=xp.bool_), 1)),
  ix_changed(lambda xp: xp.array(4.0), lambda xp, f, a: f(a, True, 2.5)))
R("putmask",
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [True, False, True], 5)),
  lambda xp, f: f([1, 2], [1, 0], [7]),
  ix_changed(lambda xp: xp.zeros(2, dtype=xp.int32), lambda xp, f, a: f(a, [True, False], xp.array([1.5]))))
C("put_along_axis",
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([0, 5]), 9, axis=None)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([[0], [2]]), [[9.7], [8]], axis=1)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([[0, 1]]), [[9, 8]], axis=1)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([[0, 1, 1]]), 7, axis=0)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([[-1], [-3]]), xp.array([[1], [2]]), -1)),
  ix_changed(lambda xp: xp.zeros((2, 3, 4), dtype=xp.float32), lambda xp, f, a: f(a, xp.array([[[0], [1], [3]]]), xp.array([xp.nan, 1.5, xp.inf]).reshape(1, 3, 1), axis=2)),
  ix_changed(lambda xp: xp.zeros((2, 3, 4)), lambda xp, f, a: f(a, xp.array([[[2, 1, 0, 0]], [[0, 0, 1, 2]]], dtype=xp.int32), xp.arange(8.0).reshape(2, 1, 4), axis=-2)),
  ix_changed(lambda xp: xp.zeros((2, 3), dtype=xp.bool_), lambda xp, f, a: f(arr=a, indices=xp.array([[1], [1]]), values=5, axis=1)),
  ix_changed(lambda xp: xp.zeros((2, 0)), lambda xp, f, a: f(a, xp.zeros((2, 0), dtype=xp.int64), 1.0, axis=1)),
  ix_changed(lambda xp: xp.arange(4, dtype=xp.int32), lambda xp, f, a: f(a, xp.array([3, 0]), xp.array([7, 8]), axis=0)))
R("put_along_axis",
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([[3]]), 7, axis=1)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([0]), 7, axis=1)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, [[0]], 7, axis=1)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([[0.0]]), 7, axis=1)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([[0]]), [1, 2, 3], axis=1)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([[0]]), 7, axis=5)),
  ix_changed(lambda xp: xp.arange(6).reshape(2, 3), lambda xp, f, a: f(a, xp.array([[0]]), 7, axis=None)))

C("select",
  lambda xp, f: f([xp.arange(6) < 3, xp.arange(6) > 3], [xp.arange(6), xp.arange(6) ** 2]),
  lambda xp, f: f([xp.arange(6) < 3, xp.arange(6) < 5], [xp.arange(6), xp.arange(6) ** 2], default=-1.5),
  lambda xp, f: f([xp.array([True, False])], [1], 2), lambda xp, f: f([xp.array([True, False])], [1.5]),
  lambda xp, f: f([xp.array([[True], [False]]), xp.array([False, True, True])], [xp.array([1, 2, 3], dtype=xp.int32), 7]),
  lambda xp, f: f([xp.array(True)], [xp.array([1.0, 2.0], dtype=xp.float32)], xp.float32(0)),
  lambda xp, f: f([xp.array([True, False])], [xp.array([1.0, 2.0], dtype=xp.float32)], 0.5),
  lambda xp, f: f([xp.zeros((0, 2), dtype=xp.bool_)], [xp.zeros((0, 2), dtype=xp.int32)]),
  lambda xp, f: f([xp.array([False, False]), xp.array([False, True])], [xp.array([True, True]), xp.array([False, False])], default=True),
  lambda xp, f: f(condlist=[xp.array([True, False, True])], choicelist=[xp.array([xp.nan, 1.0, xp.inf])], default=xp.array([1, 2, 3])),
  lambda xp, f: f([True, False], [1, 2]), lambda xp, f: f([xp.array([True, False])], [xp.array([1, 2], dtype=xp.int8)], xp.array([[7], [8]], dtype=xp.int8)),
  lambda xp, f: f((xp.arange(24).reshape(2, 3, 4) % 2 == 0,), (xp.arange(24.0).reshape(2, 3, 4),), -1))
R("select",
  lambda xp, f: f([xp.array([True])], []), lambda xp, f: f([], []), lambda xp, f: f([xp.array([1, 0])], [xp.array([1, 2])]),
  lambda xp, f: f([xp.array([True, False]), xp.array([True, False, True])], [1, 2]))
C("piecewise",
  lambda xp, f: f(xp.linspace(-2.5, 2.5, 6), [xp.linspace(-2.5, 2.5, 6) < 0, xp.linspace(-2.5, 2.5, 6) >= 0], [-1, 1]),
  lambda xp, f: f(xp.linspace(-2.5, 2.5, 6), [xp.linspace(-2.5, 2.5, 6) < 0, xp.linspace(-2.5, 2.5, 6) >= 0], [lambda v: -v, lambda v: v]),
  lambda xp, f: f(xp.arange(6), [xp.arange(6) < 2], [lambda v: v * 10, lambda v: -v]),
  lambda xp, f: f(xp.arange(6), xp.arange(6) < 2, [5]), lambda xp, f: f(2.0, [True, False], [1, 2]),
  lambda xp, f: f(xp.array(3), [False, True], [lambda v: v + 1, lambda v: v * 2]),
  lambda xp, f: f(xp.arange(6.0, dtype=xp.float32).reshape(2, 3), [xp.arange(6).reshape(2, 3) % 2 == 0], [lambda v, k, p=0: v * k + p, xp.nan], 3, p=1),
  lambda xp, f: f(xp.arange(4), [xp.arange(4) < 1, xp.arange(4) > 2], [1.9, 2.9, 3.9]),
  lambda xp, f: f(xp.zeros(0), [xp.zeros(0, dtype=xp.bool_)], [lambda v: v + 1]),
  lambda xp, f: f(xp.array([True, False]), [xp.array([True, False])], [False, True]),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), [xp.arange(24).reshape(2, 3, 4) > 11, xp.arange(24).reshape(2, 3, 4) < 3], [lambda v: v - 100, 7]))
R("piecewise",
  lambda xp, f: f(xp.arange(3), [xp.arange(3) < 1], [1, 2, 3]),
  lambda xp, f: f(xp.arange(3), [xp.arange(3) < 1, xp.arange(3) > 1], [1]))
C("choose",
  lambda xp, f: f([0, 1, 2, 1], [[1, 2, 3, 4], [10, 20, 30, 40], [5.5, 6, 7, 8]]),
  lambda xp, f: f([0, 3, -1], [[1, 2, 7], [3, 4, 8]], mode="wrap"), lambda xp, f: f([0, 3, -1], [[1, 2, 7], [3, 4, 8]], mode="clip"),
  lambda xp, f: f([True, False], [[1, 2], [3, 4]]), lambda xp, f: f(1, [10, 20]), lambda xp, f: f([[0], [1]], [[1, 2], [3, 4]]),
  lambda xp, f: f([0, 1], [1, 2.5]), lambda xp, f: f(xp.array([0, 1]), (xp.int32(3), xp.array([1, 2], dtype=xp.int8))),
  lambda xp, f: f([0, 1], [True, 2.5]), lambda xp, f: f(xp.zeros((0,), dtype=xp.int64), [1, 2]),
  lambda xp, f: f([0, 1], [1, xp.array([1, 2], dtype=xp.int8)]), lambda xp, f: f([0, 1], [1.5, xp.array([1, 2], dtype=xp.float32)]),
  lambda xp, f: f(xp.array([[1, 0], [0, 1]], dtype=xp.int32), [xp.array([xp.nan, xp.inf]), xp.zeros((2, 2, 2), dtype=xp.float32)]),
  lambda xp, f: f(xp.array([1, 0]), [xp.array([True, False]), xp.array([False, False])]),
  lambda xp, f: (lambda out: (f([1, 0], [[1, 2], [3, 4]], out=out), out))(xp.zeros(2)),
  lambda xp, f: f(a=xp.array(0), choices=[xp.arange(3), 5], out=None, mode="raise"))
R("choose",
  lambda xp, f: f([0, 3], [[1, 2], [3, 4]]), lambda xp, f: f([0.0, 1], [[1, 2], [3, 4]]), lambda xp, f: f([0, 1], []),
  lambda xp, f: f([0, 1], [[1, 2], [3, 4]], mode="x"), lambda xp, f: f([0, 1], [[1, 2, 3], [3, 4, 5]]), lambda xp, f: f([-1], [[1], [2]]))
C("compress",
  lambda xp, f: f([0, 1], [[1, 2], [3, 4], [5, 6]], axis=0), lambda xp, f: f([True, False, True], [[1, 2], [3, 4], [5, 6]]),
  lambda xp, f: f([0.0, 2.5], [1, 2]), lambda xp, f: f([1, 1], [[1, 2], [3, 4]], axis=-1), lambda xp, f: f([], [1, 2]),
  lambda xp, f: f([1], 3), lambda xp, f: f(xp.array([True, False, True, True]), xp.arange(24.0, dtype=xp.float32).reshape(2, 3, 4), axis=2),
  lambda xp, f: f(xp.array([False, True]), xp.arange(24, dtype=xp.int32).reshape(2, 3, 4), axis=-2),
  lambda xp, f: f(xp.array([True]), xp.zeros((0, 2)), axis=1), lambda xp, f: f(xp.array([xp.nan, 0.0]), xp.array([True, False])),
  lambda xp, f: (lambda out: (f([1, 0, 1], xp.arange(3.0), out=out), out))(xp.zeros(2)),
  lambda xp, f: f(condition=[0, 1], a=xp.array([[1, xp.inf], [xp.nan, 4]]), axis=1, out=None))
R("compress",
  lambda xp, f: f([0, 0, 0, 1], [[1, 2], [3, 4], [5, 6]], axis=0), lambda xp, f: f([[1]], [1, 2]), lambda xp, f: f(1, [1, 2]),
  lambda xp, f: f([1], [[1, 2], [3, 4]], axis=2))

C("apply_along_axis",
  lambda xp, f: f(lambda v: xp.sum(v), 0, xp.arange(6).reshape(2, 3)), lambda xp, f: f(lambda v: v[::-1], -1, xp.arange(6.0).reshape(2, 3)),
  lambda xp, f: f(lambda v: v.reshape(-1, 1) * v, 0, xp.arange(6).reshape(3, 2)), lambda xp, f: f(len, 0, xp.zeros((0, 3))),
  lambda xp, f: f(lambda v, k, p=1: v * k + p, 1, [[1, 2], [3, 4]], 2, p=5), lambda xp, f: f(lambda v: 1.5, 0, xp.arange(3)),
  lambda xp, f: f(lambda v: xp.sort(v), 1, xp.array([[[3, 1], [2, 9]], [[0, 5], [8, 4]]], dtype=xp.float32)),
  lambda xp, f: f(lambda v: xp.max(v) - xp.min(v), -2, xp.arange(24, dtype=xp.int32).reshape(2, 3, 4)),
  lambda xp, f: f(lambda v: v[:2], 0, xp.arange(24).reshape(2, 3, 4)[::-1]),
  lambda xp, f: f(lambda v: xp.any(v), 1, xp.array([[True, False], [False, False]])),
  lambda xp, f: f(func1d=lambda v: xp.mean(v), axis=1, arr=xp.array([[1.0, xp.nan], [xp.inf, 2.0]])))
R("apply_along_axis",
  lambda xp, f: f(len, 1, xp.zeros((0, 3))), lambda xp, f: f(len, 2, xp.zeros((2, 3))), lambda xp, f: f(lambda v: 1.5, 0, xp.array(3)))
C("apply_over_axes",
  lambda xp, f: f(xp.sum, xp.arange(24).reshape(2, 3, 4), [0, 2]), lambda xp, f: f(xp.sum, xp.arange(24).reshape(2, 3, 4), -1),
  lambda xp, f: f(xp.cumsum, xp.arange(6.0).reshape(2, 3), (0, 1)),
  lambda xp, f: f(lambda a, ax: xp.max(a, axis=ax, keepdims=True), xp.array([[1.5, xp.nan], [xp.inf, 0.0]], dtype=xp.float32), [1, 0]),
  lambda xp, f: f(xp.mean, xp.arange(5, dtype=xp.int32), 0), lambda xp, f: f(xp.sum, xp.zeros((2, 0, 3)), [-2]),
  lambda xp, f: f(xp.any, xp.array([[True, False], [False, False]]), (1,)), lambda xp, f: f(func=xp.prod, a=xp.arange(1, 7).reshape(1, 2, 3), axes=[2, 1, 0]))
R("apply_over_axes",
  lambda xp, f: f(xp.sum, [[1, 2]], 0), lambda xp, f: f(lambda a, ax: a[None], xp.arange(4), 0),
  lambda xp, f: f(xp.sum, xp.arange(4), 3))


def ix_decorated(xp, f):
    @f(otypes=[xp.float32], doc="twice")
    def twice(x):
        """two times x"""
        return 2 * x
    return twice(xp.arange(3)), twice.__name__, twice.__doc__


def ix_counted(xp, f, cache):
    calls = []
    out = f(lambda x: calls.append(1) or x + 1, cache=cache)(xp.arange(4))
    return out, len(calls)


C("vectorize",
  lambda xp, f: f(lambda a, b: a - b if a > b else a + b)([1, 2, 3, 4], 2),
  lambda xp, f: f(lambda a, b: a - b if a > b else a + b)(xp.array([[1.5], [2.5]], dtype=xp.float32), xp.array([1, 2, 3], dtype=xp.int32)),
  lambda xp, f: f(lambda x: x * 0.5)(3), lambda xp, f: f(lambda x: x > 1)(xp.arange(4).reshape(2, 2)),
  lambda xp, f: f(lambda x: (x, x * 2.0))(xp.arange(3)), lambda xp, f: f(lambda x: x + 1, otypes="d")(xp.arange(3)),
  lambda xp, f: f(lambda x: x + 1, otypes=[xp.int32])(xp.zeros((0, 2))), lambda xp, f: f(lambda x: (x, -x), otypes="?d")([0, 1]),
  lambda xp, f: f(lambda x: (x, -x), otypes=[xp.float32, xp.int64])(xp.zeros(0)),
  lambda xp, f: f(lambda p, x: sum(c * x ** i for i, c in enumerate(p)), excluded=["p"])(p=[1, 2, 3], x=[0, 1, 2]),
  lambda xp, f: f(lambda p, x: sum(c * x ** i for i, c in enumerate(p)), excluded={0})([1, 2, 3], xp.array([0.5, 1.5])),
  lambda xp, f: f(lambda x, k=2: x * k)(xp.arange(3), k=xp.array([[1], [10]])), lambda xp, f: f(lambda: 7)(),
  lambda xp, f: f(lambda x: xp.isnan(x))(xp.array([1.0, xp.nan, xp.inf])), lambda xp, f: f(lambda x: not x)(xp.array([True, False])),
  lambda xp, f: f(lambda x: x, otypes=[xp.float64])(xp.arange(24).reshape(2, 3, 4)),
  lambda xp, f: ix_counted(xp, f, True), lambda xp, f: ix_counted(xp, f, False), ix_decorated,
  lambda xp, f: (lambda v: (v.__name__, v.__doc__, v.cache, v.signature, sorted(v.excluded)))(f(abs, excluded=["x"], doc="size")),
  lambda xp, f: f(lambda v: xp.sum(v), signature="(n)->()")(xp.arange(6.0).reshape(2, 3)),
  lambda xp, f: f(lambda a, b: xp.dot(a, b), signature="(n),(n)->()")(xp.arange(6.0).reshape(2, 3), xp.arange(3.0)),
  lambda xp, f: f(lambda v: v[::-1], signature="(n)->(n)")(xp.arange(24, dtype=xp.int32).reshape(2, 3, 4)),
  lambda xp, f: f(lambda v: (xp.min(v), xp.max(v)), signature="(n)->(),()")(xp.array([[3, 1, 2], [9, 7, 8]])),
  lambda xp, f: f(lambda a, b: xp.concatenate([a, b]), signature="(n),(m)->(k)")(xp.arange(2), xp.arange(6).reshape(2, 3)),
  lambda xp, f: f(lambda m: xp.matmul(m, m), signature=" (n, n) -> (n,n)", otypes=[xp.float32])(xp.arange(8).reshape(2, 2, 2)),
  lambda xp, f: f(lambda v: v * 2, signature="(n)->(n)", otypes=[xp.float64])(xp.zeros((0, 3))),
  lambda xp, f: f(lambda v, w: xp.sum(v) * w, signature="(n),()->()")(xp.arange(3.0), xp.array([1.0, xp.nan])))
R("vectorize",
  lambda xp, f: f(3), lambda xp, f: f(lambda x: x, otypes=5), lambda xp, f: f(lambda x: x, otypes="d!"),
  lambda xp, f: f(lambda x: x)(xp.zeros(0)), lambda xp, f: f(lambda x: x, signature="(n)->")(xp.zeros(3)),
  lambda xp, f: f(lambda a, b: a, signature="(n),(n)->()")(xp.zeros(3), xp.zeros(4)),
  lambda xp, f: f(lambda a: a, signature="(n)->()")(xp.zeros(3), xp.zeros(3)),
  lambda xp, f: f(lambda a: a, signature="(n)->()")(3.0),
  lambda xp, f: f(lambda a: (a, a), signature="(n)->(n)")(xp.zeros(3)),
  lambda xp, f: f(lambda v: v * 2, signature="(n)->(n)")(xp.zeros((0, 3))),
  lambda xp, f: f(lambda v: v[:1], signature="(n)->(k)", otypes="d")(xp.zeros((0, 3))),
  lambda xp, f: f(lambda a, b: a + b)(xp.zeros(2), xp.zeros(3)))

C("lexsort",
  lambda xp, f: f((xp.array([9, 4, 0, 4, 0, 2, 1]), xp.array([1, 5, 1, 4, 3, 4, 4]))), lambda xp, f: f((1, 2)),
  lambda xp, f: f(xp.array([[3, 1, 2], [1, 1, 0]])), lambda xp, f: f([[1.0, xp.nan, 0.5]]), lambda xp, f: f(xp.array([3, 1, 2])),
  lambda xp, f: f((xp.array([[3, 1, 2], [0, 0, 0]], dtype=xp.float32), xp.array([[1, 1, 0], [2, 1, 2]], dtype=xp.int32)), axis=0),
  lambda xp, f: f((xp.array([[3, 1, 2], [0, 0, 0]], dtype=xp.float32), xp.array([[1, 1, 0], [2, 1, 2]], dtype=xp.int32)), axis=-1),
  lambda xp, f: f([xp.arange(24).reshape(2, 3, 4) % 3, xp.arange(24).reshape(2, 3, 4) % 2], axis=1),
  lambda xp, f: f((xp.array([True, False, True, False]), xp.array([1.0, xp.inf, -xp.inf, xp.inf]))),
  lambda xp, f: f((xp.zeros(0), xp.zeros(0))), lambda xp, f: f(keys=(xp.zeros((2, 0)),), axis=0),
  lambda xp, f: f([[1, 1, 1, 1], [2, 2, 2, 2]]))
R("lexsort",
  lambda xp, f: f(()), lambda xp, f: f(([1, 2], [1, 2, 3])), lambda xp, f: f(([2, 1],), axis=1))
C("partition",
  ix_parted(lambda xp: xp.array([3, 1, 2]), 1), ix_parted(lambda xp: [7, 3, 9, 1, 5, 8, 2, 6, 4, 0], 4), ix_parted(lambda xp: [7.5, 3, 9, 1, 5], -2),
  ix_parted(lambda xp: xp.array([[3, 1, 2], [9, 7, 8]], dtype=xp.float32), 0), ix_parted(lambda xp: xp.array([[3, 1, 2], [9, 7, 8]], dtype=xp.int32), 1, axis=0),
  ix_parted(lambda xp: [[3, 1, 2], [9, 7, 8]], 3, axis=None), ix_parted(lambda xp: (xp.arange(24).reshape(2, 3, 4) * 7) % 11, 2, axis=-1),
  ix_parted(lambda xp: (xp.arange(24).reshape(2, 3, 4) * 7) % 11, 1, axis=1), ix_parted(lambda xp: xp.array([True, False, True, False]), 2),
  ix_parted(lambda xp: xp.array([xp.inf, 1.0, -xp.inf, 0.5]), 1), ix_parted(lambda xp: [3, 1, 2], [0, 2]),
  lambda xp, f: f([3.0, xp.nan, 1.0, 2.0], 3)[3], lambda xp, f: f(xp.zeros((2, 0)), 0), lambda xp, f: f(xp.array([]), 0),
  lambda xp, f: f(xp.zeros((0, 3)), 5, axis=0), lambda xp, f: f(a=[5], kth=0, axis=-1, kind="introselect", order=None),
  lambda xp, f: f([3, 1, 2], xp.int64(1))[1])
R("partition",
  lambda xp, f: f([3, 1, 2], 5), lambda xp, f: f([3, 1, 2], -4), lambda xp, f: f([3, 1, 2], 1.0), lambda xp, f: f(xp.array(3), 0),
  lambda xp, f: f([3, 1, 2], True), lambda xp, f: f([3, 1], 0, axis=2), lambda xp, f: f([3, 1, 2], 1, kind="x"), lambda xp, f: f([3, 1, 2], [0.5]))
C("argpartition",
  ix_argparted(lambda xp: xp.array([3, 1, 2]), 1), ix_argparted(lambda xp: [7, 3, 9, 1, 5, 8, 2, 6, 4, 0], 4), ix_argparted(lambda xp: [7.5, 3, 9, 1, 5], 3),
  ix_argparted(lambda xp: xp.array([[3, 1, 2], [9, 7, 8]], dtype=xp.float32), 0), ix_argparted(lambda xp: xp.array([[3, 1, 2], [9, 7, 8]], dtype=xp.int32), 1, axis=0),
  ix_argparted(lambda xp: [[3, 1, 2], [9, 7, 8]], 3, axis=None), ix_argparted(lambda xp: (xp.arange(24).reshape(2, 3, 4) * 7) % 11, 2, axis=-1),
  ix_argparted(lambda xp: (xp.arange(24).reshape(2, 3, 4) * 7) % 11, 1, axis=1), ix_argparted(lambda xp: xp.array([xp.inf, 1.0, -xp.inf, 0.5]), 1),
  lambda xp, f: f(xp.array(3), 0), lambda xp, f: f(xp.zeros((2, 0)), 0), lambda xp, f: f([5.0], 0),
  lambda xp, f: f([3.0, xp.nan, 1.0, 2.0], 3)[3], lambda xp, f: f(a=[5], kth=0, axis=-1, kind="introselect", order=None))
R("argpartition",
  lambda xp, f: f([3.0, 1, 2], 7), lambda xp, f: f([3.0, 1, 2], 1, axis=3), lambda xp, f: f([3, 1, 2], 1.0), lambda xp, f: f([3, 1, 2], True),
  lambda xp, f: f([3, 1, 2], 1, kind="x"))
C("sort_complex",
  lambda xp, f: f([3, 1, 2]), lambda xp, f: f(xp.array([3, 1], dtype=xp.int8)), lambda xp, f: f(xp.array([3, 1], dtype=xp.float32)),
  lambda xp, f: f([[3, 1], [2, 0]]), lambda xp, f: f([1 + 2j, 1 - 1j, 0]), lambda xp, f: f(xp.array([True, False])), lambda xp, f: f([]),
  lambda xp, f: f(xp.array([3, 1], dtype=xp.uint16)), lambda xp, f: f(xp.array([3, 1], dtype=xp.int32)),
  lambda xp, f: f(xp.array([[[2.5, xp.inf, -1.0]]])), lambda xp, f: f(a=xp.zeros((2, 0))))
R("sort_complex", lambda xp, f: f(xp.array(3)))

C("unique",
  lambda xp, f: f([1, 1, 2, 2, 3, 3]), lambda xp, f: f(xp.array([[1, 1], [2, 3]])), lambda xp, f: f(5), lambda xp, f: f([]),
  lambda xp, f: f(xp.array([3.5, 1.0, xp.nan, 3.5, xp.nan, -xp.inf, xp.inf])),
  lambda xp, f: f(xp.array([3.5, 1.0, xp.nan, 3.5, xp.nan, -xp.inf]), equal_nan=False),
  lambda xp, f: f(xp.array([3.5, 1.0, xp.nan, 3.5, xp.nan, 1.0], dtype=xp.float32), return_index=True, return_inverse=True, return_counts=True),
  lambda xp, f: f(xp.array([3.5, 1.0, xp.nan, 3.5, xp.nan, 1.0]), True, True, True, equal_nan=False),
  lambda xp, f: f(xp.array([[2, 1, 2], [3, 1, 2]], dtype=xp.int32), return_inverse=True), lambda xp, f: f([2, 1, 2, 0], return_index=True),
  lambda xp, f: f([2, 1, 2, 0], return_counts=True), lambda xp, f: f(xp.array([True, False, True]), return_counts=True, return_index=True),
  lambda xp, f: f(xp.array([[1, 0, 0], [1, 0, 0], [2, 3, 4]]), axis=0), lambda xp, f: f(xp.array([[1, 0, 0], [1, 0, 0], [2, 3, 4]]), axis=1),
  lambda xp, f: f(xp.array([[1, 0, 0], [1, 0, 0], [2, 3, 4], [0, 9, 9]]), True, True, True, axis=0),
  lambda xp, f: f(xp.array([[1.5, 0, 0, 1.5], [1, 2, 2, 1], [2, 3, 3, 2]], dtype=xp.float32), True, True, True, axis=-1),
  lambda xp, f: f(xp.array([[[1, 2], [1, 2]], [[1, 2], [1, 2]], [[0, 2], [1, 2]]]), return_inverse=True, axis=0),
  lambda xp, f: f(xp.array([[[1, 2], [1, 2]], [[1, 2], [1, 2]], [[0, 2], [1, 2]]]), return_counts=True, axis=1),
  lambda xp, f: f(xp.array([[[1, 2], [1, 2]], [[1, 2], [1, 2]], [[0, 2], [1, 2]]]), return_index=True, axis=2),
  lambda xp, f: f(xp.array([[1.0, xp.nan], [1.0, xp.nan], [0.0, 2.0]]), return_counts=True, axis=0),
  lambda xp, f: f(xp.array([[True, False], [True, False]]), axis=0), lambda xp, f: f(xp.zeros((3, 0)), return_counts=True, axis=0),
  lambda xp, f: f(xp.zeros((0, 3)), return_inverse=True, axis=0), lambda xp, f: f(xp.zeros((0, 3), dtype=xp.int32), axis=1),
  lambda xp, f: f([3, 1, 3], axis=0), lambda xp, f: f([3, 1, 3], return_inverse=True, axis=-1),
  lambda xp, f: f(xp.array(2.5), True, True, True), lambda xp, f: f(xp.array([], dtype=xp.int32), True, True, True),
  lambda xp, f: xp.sort(f([4, 1, 4, 2], sorted=False)), lambda xp, f: f(ar=[1, 1], return_index=False, return_inverse=False, return_counts=False, axis=None, equal_nan=True, sorted=True),
  lambda xp, f: f([1 + 1j, 1 - 1j, 1 + 1j, 0], return_counts=True))
R("unique",
  lambda xp, f: f([1, 2], axis=1), lambda xp, f: f(xp.zeros((2, 2)), axis=2), lambda xp, f: f(xp.zeros((2, 2)), axis=-3), lambda xp, f: f(3, axis=0))
C("unique_all",
  lambda xp, f: f([1, 1, 2]), lambda xp, f: f(xp.array([[2.5, xp.nan], [xp.nan, 2.5]])), lambda xp, f: f(xp.array([3, 1, 3], dtype=xp.int32)),
  lambda xp, f: f(xp.array([[[True]], [[False]]])), lambda xp, f: f(xp.zeros(0, dtype=xp.float32)), lambda xp, f: f(7.0),
  lambda xp, f: (lambda r: (r.values, r.indices, r.inverse_indices, r.counts))(f([5, 4, 5])))
C("unique_counts",
  lambda xp, f: f([1, 1, 2]), lambda xp, f: f(xp.array([[2.5, xp.nan], [xp.nan, 2.5]])), lambda xp, f: f(xp.array([3, 1, 3], dtype=xp.int32)),
  lambda xp, f: f(xp.array([[[True]], [[False]]])), lambda xp, f: f(xp.zeros(0, dtype=xp.float32)), lambda xp, f: f(7.0),
  lambda xp, f: (lambda r: (r.values, r.counts))(f([5, 4, 5])))
C("unique_inverse",
  lambda xp, f: f([1, 1, 2]), lambda xp, f: f(xp.array([[2.5, xp.nan], [xp.nan, 2.5]])), lambda xp, f: f(xp.array([3, 1, 3], dtype=xp.int32)),
  lambda xp, f: f(xp.array([[[True]], [[False]]])), lambda xp, f: f(xp.zeros(0, dtype=xp.float32)), lambda xp, f: f(7.0),
  lambda xp, f: (lambda r: (r.values, r.inverse_indices))(f([5, 4, 5])))
C("unique_values",
  lambda xp, f: xp.sort(f([1, 1, 2])), lambda xp, f: xp.sort(f(xp.array([[2.5, xp.nan], [xp.nan, 2.5]]))),
  lambda xp, f: xp.sort(f(xp.array([3, 1, 3], dtype=xp.int32))), lambda xp, f: xp.sort(f(xp.array([[[True]], [[False]]]))),
  lambda xp, f: f(xp.zeros(0, dtype=xp.float32)), lambda xp, f: f(7.0), lambda xp, f: xp.sort(f(xp.array([xp.inf, -xp.inf, xp.inf], dtype=xp.float32))))
C("isin",
  lambda xp, f: f([[0, 2], [4, 6]], [1, 2, 4, 8]), lambda xp, f: f([[0, 2], [4, 6]], [1, 2, 4, 8], invert=True), lambda xp, f: f(2, [1, 2]),
  lambda xp, f: f([1.5, xp.nan, xp.inf, -0.0], [xp.nan, xp.inf, 0.0]), lambda xp, f: f(xp.arange(5), []), lambda xp, f: f(xp.arange(5), [], invert=True),
  lambda xp, f: f([], [1, 2]), lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.int32), xp.array([2.0, 3.5], dtype=xp.float32)),
  lambda xp, f: f(xp.array([True, False]), [1]), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), xp.array([[3, 30], [17, 5]]), kind="table"),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), xp.array([[3, 30], [17, 5]]), kind="sort", assume_unique=True),
  lambda xp, f: f(xp.arange(100) * 1.5, xp.arange(50) * 3.0), lambda xp, f: f(xp.array(2.5, dtype=xp.float32), xp.array([2.5])),
  lambda xp, f: f(element=xp.array([5, 5, 1]), test_elements=xp.array([5]), assume_unique=False, invert=False, kind=None))
R("isin", lambda xp, f: f([1], [1], kind="x"), lambda xp, f: f([1.0], [1.0], kind="table"))
C("intersect1d",
  lambda xp, f: f([1, 3, 4, 3], [3, 1, 2, 1]), lambda xp, f: f([1, 3, 4, 3], [3, 1, 2, 1], return_indices=True),
  lambda xp, f: f([1, 3, 4], [3, 1, 2], assume_unique=True), lambda xp, f: f([4, 3, 1], [3, 1, 2], assume_unique=True, return_indices=True),
  lambda xp, f: f(xp.array([[1.5, 2.5], [2.5, xp.inf]], dtype=xp.float32), xp.array([xp.inf, 2.5, 7])), lambda xp, f: f([], [1, 2]),
  lambda xp, f: f(xp.array([[1, 2], [2, 9]], dtype=xp.int32), xp.array([[[9]], [[2]]]), return_indices=True),
  lambda xp, f: f([1.0, xp.nan], [xp.nan, 1.0]), lambda xp, f: f(xp.array([True, False]), xp.array([True, True])),
  lambda xp, f: f(xp.zeros(0, dtype=xp.int32), xp.zeros(0, dtype=xp.int32), return_indices=True), lambda xp, f: f(3, 3),
  lambda xp, f: f(ar1=[1, 2], ar2=[2, 3], assume_unique=False, return_indices=False))
C("union1d",
  lambda xp, f: f([-1, 0, 1], [-2, 0, 2]), lambda xp, f: f([[1, 2], [3, 4]], [2.5]), lambda xp, f: f([], []), lambda xp, f: f(3, 1),
  lambda xp, f: f(xp.array([1.0, xp.nan, xp.inf], dtype=xp.float32), xp.array([xp.nan, -xp.inf], dtype=xp.float32)),
  lambda xp, f: f(xp.array([True]), xp.array([False, True])), lambda xp, f: f(xp.array([3, 1], dtype=xp.int32), xp.array([[[1, 7]]], dtype=xp.int64)),
  lambda xp, f: f(ar1=xp.arange(3), ar2=xp.zeros((0, 2), dtype=xp.int64)))
C("setdiff1d",
  lambda xp, f: f([1, 2, 3, 2, 4, 1], [3, 4, 5, 6]), lambda xp, f: f([4, 2, 1, 3], [3, 4], assume_unique=True),
  lambda xp, f: f([[1.5, xp.nan], [xp.inf, 2.0]], [xp.inf, 9]), lambda xp, f: f([], [1]), lambda xp, f: f([1, 2], []),
  lambda xp, f: f(xp.array([3, 1, 1], dtype=xp.int32), xp.array([1.0], dtype=xp.float32)), lambda xp, f: f(xp.array([True, False]), xp.array([True])),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4) % 5, xp.array([[0], [3]])), lambda xp, f: f(5, 5),
  lambda xp, f: f(ar1=[2, 1], ar2=[1], assume_unique=False))
C("setxor1d",
  lambda xp, f: f([1, 2, 3, 2, 4], [2, 3, 5, 7, 5]), lambda xp, f: f([1, 2, 3], [2, 3, 5], assume_unique=True), lambda xp, f: f([], []),
  lambda xp, f: f([[1.5, xp.inf], [xp.inf, 2.0]], [xp.inf, 9]), lambda xp, f: f([], [1]), lambda xp, f: f(xp.array([True, False]), xp.array([True])),
  lambda xp, f: f(xp.array([3, 1, 1], dtype=xp.int32), xp.array([1.0], dtype=xp.float32)), lambda xp, f: f(5, 4),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4) % 5, xp.array([[0], [30]])), lambda xp, f: f(ar1=[2, 1], ar2=[1], assume_unique=False))

C("bincount",
  lambda xp, f: f([1, 1, 3]), lambda xp, f: f([1, 1, 3], minlength=6), lambda xp, f: f([1, 1, 3], weights=[0.5, 1, 2]), lambda xp, f: f([]),
  lambda xp, f: f([], minlength=3), lambda xp, f: f([], weights=[]), lambda xp, f: f([True, False]), lambda xp, f: f([1, 2], weights=[True, True]),
  lambda xp, f: f(xp.array([1, 2], dtype=xp.uint64)), lambda xp, f: f([1, 2], weights=xp.array([1, 2], dtype=xp.float32)),
  lambda xp, f: f(xp.array([0, 5, 0, 5, 5], dtype=xp.int32), xp.array([0.1, 0.2, 0.3, 0.4, 0.5]), 3),
  lambda xp, f: f(xp.array([2, 2, 2, 2, 0, 0]), weights=xp.array([1e16, 1.0, -1e16, 1.0, xp.nan, 1.0])),
  lambda xp, f: f(xp.array([0, 1]), weights=xp.array([xp.inf, -xp.inf])), lambda xp, f: f(xp.arange(50) % 7, weights=xp.arange(50) * 0.1),
  lambda xp, f: f(xp.array([3], dtype=xp.int8), minlength=xp.int64(2)), lambda xp, f: f([1, 2], weights=[3, 4]))
R("bincount",
  lambda xp, f: f([1.0]), lambda xp, f: f([-1]), lambda xp, f: f([[1]]), lambda xp, f: f(3), lambda xp, f: f([1], minlength=-1),
  lambda xp, f: f([1, 2], weights=[1]), lambda xp, f: f([1, 2], weights=[1, 2j]), lambda xp, f: f(xp.zeros(0), minlength=2),
  lambda xp, f: f(xp.zeros((0, 2), dtype=xp.int64)), lambda xp, f: f([1], None, None), lambda xp, f: f([1], minlength=2.0))
C("digitize",
  lambda xp, f: f(0.5, [0, 1, 2]), lambda xp, f: f([0.5, 2, -1], [2, 1, 0]), lambda xp, f: f([[0.5, 1]], [0, 1, 1, 2], right=True),
  lambda xp, f: f([0.5], []), lambda xp, f: f([0.5], [3]), lambda xp, f: f([1, 5], xp.array([1, 1, 1])),
  lambda xp, f: f(xp.array([1, 2], dtype=xp.int32), [1.5]), lambda xp, f: f([xp.nan, xp.inf, -xp.inf], [0.0, 1.0]),
  lambda xp, f: f(xp.array([0.2, 6.4, 3.0, 1.6], dtype=xp.float32), xp.array([0.0, 1.0, 2.5, 4.0, 10.0])),
  lambda xp, f: f(xp.array([0.2, 6.4, 3.0, 1.6]), xp.array([10.0, 4.0, 2.5, 1.0, 0.0]), right=True),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4), xp.array([5, 10, 10, 20], dtype=xp.int32)), lambda xp, f: f([], [1, 2]),
  lambda xp, f: f(xp.array([True, False]), [0.5]), lambda xp, f: f(x=[1, 2, 3], bins=[3, 2, 2, 1], right=False),
  lambda xp, f: f([0.5, 2, xp.nan], [0.0, 1.0, xp.nan]), lambda xp, f: f(xp.float32(0.5), [0, 1]))
R("digitize",
  lambda xp, f: f([0.5], [0, 2, 1]), lambda xp, f: f([0.5], [[0, 1]]), lambda xp, f: f([0.5], [1.0, 1.0, 2.0, 1.0]),
  lambda xp, f: f([0.5], [1.0, 1.0, 0.0, 1.0]), lambda xp, f: f([0.5], 1), lambda xp, f: f([1j], [0, 1]))
C("packbits",
  lambda xp, f: f([1, 0, 1]), lambda xp, f: f(xp.array(1)), lambda xp, f: f([[1, 0, 1], [0, 0, 5]], axis=0),
  lambda xp, f: f([[1, 0, 1], [0, 0, 5]], axis=-1, bitorder="little"), lambda xp, f: f(xp.zeros((2, 0), dtype=xp.bool_), axis=1),
  lambda xp, f: f(xp.zeros((2, 0), dtype=xp.bool_)), lambda xp, f: f(xp.zeros((0, 3), dtype=xp.bool_), axis=1),
  lambda xp, f: f(xp.arange(24).reshape(2, 3, 4) % 3 == 0), lambda xp, f: f(xp.arange(24).reshape(2, 3, 4) % 3 == 0, axis=1),
  lambda xp, f: f(xp.arange(40, dtype=xp.int32).reshape(2, 20) % 3, axis=1, bitorder="little"), lambda xp, f: f(xp.arange(17) % 2, None, "big"),
  lambda xp, f: f(xp.array([-1, 0, 2], dtype=xp.int8), axis=-1))
R("packbits", lambda xp, f: f([1.0]), lambda xp, f: f([]), lambda xp, f: f([1], bitorder="x"), lambda xp, f: f([1], axis=1))
C("unpackbits",
  lambda xp, f: f(xp.array([3, 128], dtype=xp.uint8)), lambda xp, f: f(xp.array(3, dtype=xp.uint8)),
  lambda xp, f: f(xp.array([[3], [128]], dtype=xp.uint8), axis=1, count=5), lambda xp, f: f(xp.array([3], dtype=xp.uint8), count=-3),
  lambda xp, f: f(xp.array([3], dtype=xp.uint8), count=12, bitorder="little"), lambda xp, f: f(xp.array([], dtype=xp.uint8)),
  lambda xp, f: f(xp.array([3], dtype=xp.uint8), count=0), lambda xp, f: f(xp.array([[3], [1]], dtype=xp.uint8), count=3),
  lambda xp, f: f(xp.array([[3], [1]], dtype=xp.uint8), axis=0), lambda xp, f: f(xp.arange(24, dtype=xp.uint8).reshape(2, 3, 4) * 11, axis=1),
  lambda xp, f: f(xp.arange(24, dtype=xp.uint8).reshape(2, 3, 4) * 11, axis=-1, count=-7, bitorder="little"),
  lambda xp, f: f(xp.arange(24, dtype=xp.uint8).reshape(2, 3, 4) * 11, None, 40), lambda xp, f: f(xp.zeros((2, 0), dtype=xp.uint8), axis=0))
R("unpackbits",
  lambda xp, f: f(xp.array([3], dtype=xp.int64)), lambda xp, f: f(xp.array([3], dtype=xp.uint8), count=-12), lambda xp, f: f(xp.array([True])),
  lambda xp, f: f(xp.array([3], dtype=xp.uint8), bitorder="x"), lambda xp, f: f(xp.array([3], dtype=xp.uint8), axis=1))


# ================================================================ array arithmetic

def _mrand(xp, shape, dtype="float64", seed=0):
    """A made-up array of the given shape and dtype, the same every time."""
    rng = random.Random(seed)
    count = 1
    for n in shape:
        count *= n
    if dtype == "bool":
        values = [rng.random() < 0.5 for _ in range(count)]
    elif dtype.startswith("int"):
        values = [rng.randint(-9, 9) for _ in range(count)]
    else:
        values = [rng.uniform(-3, 3) for _ in range(count)]
    return xp.array(values, dtype=dtype).reshape(shape)


_MNAN, _MINF = float("nan"), float("inf")

# ---- diff
C("diff",
  lambda xp, f: f(xp.array([1, 4, 9, 16])),
  lambda xp, f: f(xp.array([1.5, 4, 9, 16], dtype=xp.float32), n=2),
  lambda xp, f: f(_mrand(xp, (3, 4)), axis=0),
  lambda xp, f: f(_mrand(xp, (3, 4), "int32"), axis=-1),
  lambda xp, f: f(_mrand(xp, (2, 3, 4)), n=2, axis=1),
  lambda xp, f: f(_mrand(xp, (2, 3, 4)), n=5, axis=-2),
  lambda xp, f: f(xp.array([True, False, False, True])),
  lambda xp, f: f(xp.array([True, False, False, True]), n=2),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f(xp.zeros((0, 3)), axis=0),
  lambda xp, f: f([1, 2, 4], n=0),
  lambda xp, f: f(xp.array([1, 2, 4]), prepend=0),
  lambda xp, f: f(xp.array([1, 2, 4]), append=xp.array([7, 11]), prepend=0.5),
  lambda xp, f: f(_mrand(xp, (2, 3)), axis=0, prepend=0, append=1),
  lambda xp, f: f(_mrand(xp, (2, 3)), axis=1, prepend=xp.zeros((2, 2))),
  lambda xp, f: f(xp.array([1.0, _MINF, _MNAN, 2.0])),
  lambda xp, f: f(xp.array([1, 200], dtype=xp.uint8)),
  lambda xp, f: f([[1, 2], [4, 8]]))
R("diff",
  lambda xp, f: f(5),
  lambda xp, f: f(xp.array([1, 2]), n=-1),
  lambda xp, f: f(xp.array([1, 2]), axis=1),
  lambda xp, f: f(xp.array([1, 2]), axis=-2),
  lambda xp, f: f(_mrand(xp, (2, 3)), prepend=xp.zeros((3, 3)), axis=1))

# ---- ediff1d
C("ediff1d",
  lambda xp, f: f(xp.array([1, 2, 4, 7])),
  lambda xp, f: f(_mrand(xp, (2, 3))),
  lambda xp, f: f(xp.array([1.5, 2, 4], dtype=xp.float32), to_end=9),
  lambda xp, f: f(xp.array([1, 2, 4]), to_begin=xp.array([[0, 0], [1, 1]]), to_end=[8, 9]),
  lambda xp, f: f(xp.array([1, 2], dtype=xp.int32), to_begin=xp.array(7)),
  lambda xp, f: f(xp.array([1.0, 2.0]), to_begin=3),
  lambda xp, f: f(5),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f(xp.array([3.0]), to_end=[1.0]),
  lambda xp, f: f(xp.array([_MNAN, 1.0, _MINF])))
R("ediff1d",
  lambda xp, f: f(xp.array([1, 2, 4]), to_end=1.5),
  lambda xp, f: f(xp.array([1, 2, 4]), to_begin=xp.array([0.5])),
  lambda xp, f: f(xp.array([True, False, True])))

# ---- gradient
C("gradient",
  lambda xp, f: f(xp.array([1.0, 2, 4, 7, 11, 16])),
  lambda xp, f: f(xp.array([1, 2, 4, 7, 11, 16])),
  lambda xp, f: f(xp.array([1.0, 2, 4, 7, 11, 16], dtype=xp.float32)),
  lambda xp, f: f(xp.array([1.0, 2, 4, 7, 11, 16], dtype=xp.float32), 0.3),
  lambda xp, f: f(xp.array([1, 2, 4, 7, 11, 16], dtype=xp.int32), 2),
  lambda xp, f: f(xp.array([1.0, 2, 4, 7, 11, 16]), xp.array([0.0, 1, 1.5, 3.5, 4, 6])),
  lambda xp, f: f(xp.array([1.0, 2, 4, 7, 11, 16]), xp.array([0, 1, 2, 3, 4, 5])),
  lambda xp, f: f(xp.array([1.0, 2, 4, 7, 11, 16]), xp.array([0.0, 1, 1.5, 3.5, 4, 6]), edge_order=2),
  lambda xp, f: f(xp.array([1.0, 2, 4, 7, 11, 16]), 0.7, edge_order=2),
  lambda xp, f: f(_mrand(xp, (4, 5))),
  lambda xp, f: f(_mrand(xp, (4, 5)), axis=0),
  lambda xp, f: f(_mrand(xp, (4, 5)), 2.0, 0.5),
  lambda xp, f: f(_mrand(xp, (4, 5)), xp.array([0.0, 1, 3, 4]), 0.5, edge_order=2),
  lambda xp, f: f(_mrand(xp, (3, 4, 5)), axis=(-1, 0)),
  lambda xp, f: f(_mrand(xp, (3, 4, 5), "float32"), 2.0, axis=1),
  lambda xp, f: f(_mrand(xp, (3, 4, 5)), xp.array([0.0, 1, 3, 7]), xp.array([1.0, 2, 3, 4, 6]), axis=(1, 2)),
  lambda xp, f: f(xp.array([1.0, _MNAN, 3.0, _MINF, 5.0])),
  lambda xp, f: f(5.0),
  lambda xp, f: f(xp.array([3.0, 5.0])))
R("gradient",
  lambda xp, f: f(xp.array([1.0, 2, 4]), axis=1),
  lambda xp, f: f(xp.array([1.0, 2, 4]), xp.array([1.0])),
  lambda xp, f: f(xp.array([1.0, 2, 4]), xp.array([[1.0, 2, 3]])),
  lambda xp, f: f(xp.array([1.0, 2, 4]), 1.0, 2.0),
  lambda xp, f: f(xp.array([1.0, 2, 4]), edge_order=3),
  lambda xp, f: f(xp.array([1.0]),),
  lambda xp, f: f(xp.array([1.0, 2.0]), edge_order=2),
  lambda xp, f: f(_mrand(xp, (3, 3)), axis=(0, 0)),
  lambda xp, f: f(xp.array([True, False, True])))

# ---- trapezoid
C("trapezoid",
  lambda xp, f: f(xp.array([1.0, 2, 4, 7])),
  lambda xp, f: f(xp.array([1, 2, 4, 7])),
  lambda xp, f: f(xp.array([1, 2, 4, 7], dtype=xp.float32), dx=0.5),
  lambda xp, f: f(xp.array([1.0, 2, 4, 7]), x=xp.array([0.0, 1, 3, 3.5])),
  lambda xp, f: f(_mrand(xp, (3, 4)), axis=0),
  lambda xp, f: f(_mrand(xp, (3, 4)), x=xp.array([0.0, 1, 3, 3.5])),
  lambda xp, f: f(_mrand(xp, (3, 4)), x=xp.array([0.0, 1, 3]), axis=0),
  lambda xp, f: f(_mrand(xp, (3, 4)), x=_mrand(xp, (3, 4), seed=1), axis=-2),
  lambda xp, f: f(_mrand(xp, (2, 3, 4), "int32"), dx=2, axis=1),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f(xp.array([5.0])),
  lambda xp, f: f(xp.array([1.0, _MNAN, 3.0])),
  lambda xp, f: f(xp.array([True, False, True])),
  lambda xp, f: f([1, 2, 3], x=[1, 2]))
R("trapezoid",
  lambda xp, f: f(xp.array([1, 2, 3]), axis=3),
  lambda xp, f: f(5),
  lambda xp, f: f(_mrand(xp, (3, 4)), x=xp.array([0.0, 1, 3, 3.5, 4.0])))

# ---- cumulative_sum, cumulative_prod
for _name in ("cumulative_sum", "cumulative_prod"):
    C(_name,
      lambda xp, f: f(xp.array([1, 2, 3, 4])),
      lambda xp, f: f(xp.array([1.5, 2, 3], dtype=xp.float32)),
      lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.int32), include_initial=True),
      lambda xp, f: f(xp.array([True, False, True]), include_initial=True),
      lambda xp, f: f(xp.array(5)),
      lambda xp, f: f(_mrand(xp, (3, 4)), axis=0),
      lambda xp, f: f(_mrand(xp, (3, 4)), axis=-1, include_initial=True),
      lambda xp, f: f(_mrand(xp, (2, 3, 4), "int64"), axis=1, include_initial=True),
      lambda xp, f: f(xp.array([1.5, 2.5, 3]), dtype=xp.float32, include_initial=True),
      lambda xp, f: f(xp.array([1.5, 2.5, 3]), dtype=xp.int32),
      lambda xp, f: f(xp.array([100, 100, 100], dtype=xp.int32), dtype=xp.int8),
      lambda xp, f: f(xp.array([])),
      lambda xp, f: f(xp.zeros((0, 3)), axis=0, include_initial=True),
      lambda xp, f: f(xp.array([1.0, _MNAN, _MINF])),
      lambda xp, f: (lambda o: (f(xp.array([1.0, 2, 3]), out=o), o))(xp.zeros(3)))
    R(_name,
      lambda xp, f: f(_mrand(xp, (2, 3))),
      lambda xp, f: f(xp.array([1, 2]), axis=1),
      lambda xp, f: f(xp.array([1, 2]), 0))

# ---- ptp
C("ptp",
  lambda xp, f: f(xp.array([3, 1, 9, 4])),
  lambda xp, f: f(xp.array([3.5, 1, 9], dtype=xp.float32)),
  lambda xp, f: f(_mrand(xp, (3, 4)), axis=0),
  lambda xp, f: f(_mrand(xp, (3, 4), "int32"), axis=-1, keepdims=True),
  lambda xp, f: f(_mrand(xp, (2, 3, 4)), axis=1),
  lambda xp, f: f(_mrand(xp, (2, 3, 4)), keepdims=True),
  lambda xp, f: f(xp.array([1.0, _MNAN, 3])),
  lambda xp, f: f(xp.array([1.0, _MINF, -_MINF])),
  lambda xp, f: f(5),
  lambda xp, f: f(xp.array([1, 200], dtype=xp.uint8)),
  lambda xp, f: (lambda o: (f(_mrand(xp, (3, 4)), axis=0, out=o), o))(xp.zeros(4)))
R("ptp",
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f(xp.array([True, False])),
  lambda xp, f: f(xp.array([1, 2]), axis=1))

# ---- unwrap
C("unwrap",
  lambda xp, f: f(xp.array([0.0, 1, 2, 3, 4, 5, 6, 0.5, 1.5, 9, 2])),
  lambda xp, f: f(xp.array([0.0, 3.5, -3.0, 6.0, 0.1], dtype=xp.float32)),
  lambda xp, f: f(xp.array([0, 7, 15, 3, 30]), period=8),
  lambda xp, f: f(xp.array([0, 7, 15, 3, 30]), period=7),
  lambda xp, f: f(xp.array([0, 7, 15, 3, 30], dtype=xp.int32)),
  lambda xp, f: f(_mrand(xp, (3, 5)) * 3, axis=0),
  lambda xp, f: f(_mrand(xp, (3, 5)) * 3, discont=1.0, axis=-1),
  lambda xp, f: f(_mrand(xp, (2, 3, 5)) * 4, axis=1, period=2.5),
  lambda xp, f: f(xp.array([0.0, _MNAN, 7.0, 1.0])),
  lambda xp, f: f(xp.array([0.0, 180.0, 359.0, 2.0, -180.0]), period=360),
  lambda xp, f: f(xp.array([1.0])),
  lambda xp, f: f(xp.array([])))
R("unwrap",
  lambda xp, f: f(5),
  lambda xp, f: f(xp.array([1.0, 7.0]), axis=1),
  lambda xp, f: f(xp.array([1.0, 7.0]), None, -1, 3.0))

# ---- cross
C("cross",
  lambda xp, f: f(xp.array([1, 2, 3]), xp.array([4, 5, 6])),
  lambda xp, f: f(xp.array([1.5, 2, 3], dtype=xp.float32), xp.array([4, 5, 6], dtype=xp.int32)),
  lambda xp, f: f(_mrand(xp, (4, 3)), _mrand(xp, (4, 3), seed=1)),
  lambda xp, f: f(_mrand(xp, (4, 3)), _mrand(xp, (3,), seed=1)),
  lambda xp, f: f(_mrand(xp, (3, 4)), _mrand(xp, (4, 3), seed=1), axisa=0),
  lambda xp, f: f(_mrand(xp, (3, 4)), _mrand(xp, (4, 3), seed=1), axisa=0, axisc=0),
  lambda xp, f: f(_mrand(xp, (2, 3, 4)), _mrand(xp, (2, 3, 4), seed=1), axis=1),
  lambda xp, f: f(_mrand(xp, (2, 3, 4)), _mrand(xp, (2, 3, 4), seed=1), axis=-2),
  lambda xp, f: f(_mrand(xp, (2, 1, 3)), _mrand(xp, (5, 3), seed=1)),
  lambda xp, f: f(xp.zeros((0, 3)), xp.zeros((0, 3))),
  lambda xp, f: f(xp.array([1.0, _MNAN, 3]), xp.array([_MINF, 5, 6])),
  lambda xp, f: f(xp.array([100, 100, 100], dtype=xp.int8), xp.array([3, 2, 1], dtype=xp.int8)),
  lambda xp, f: f([1, 2, 3], [3.0, 2, 1]))
R("cross",
  lambda xp, f: f(xp.array([1, 2]), xp.array([3, 4])),
  lambda xp, f: f(xp.array([1, 2, 3]), xp.array([3, 4, 5]), axisa=1),
  lambda xp, f: f(1, xp.array([1, 2, 3])),
  lambda xp, f: f(xp.ones((2, 3)), xp.ones((4, 3))),
  lambda xp, f: f(xp.ones((2, 3)), xp.ones((2, 3)), axisc=2),
  lambda xp, f: f(xp.array([True, False, True]), xp.array([True, True, False])))

# ---- tensordot
C("tensordot",
  lambda xp, f: f(_mrand(xp, (3, 4, 5)), _mrand(xp, (4, 5, 2), seed=1)),
  lambda xp, f: f(_mrand(xp, (3, 4, 5)), _mrand(xp, (5, 2), seed=1), axes=1),
  lambda xp, f: f(_mrand(xp, (3, 4)), _mrand(xp, (2, 5), seed=1), axes=0),
  lambda xp, f: f(_mrand(xp, (3, 4, 5)), _mrand(xp, (4, 3, 2), seed=1), axes=([0, 1], [1, 0])),
  lambda xp, f: f(_mrand(xp, (3, 4, 5)), _mrand(xp, (4, 3, 2), seed=1), axes=((-3, 1), (-2, 0))),
  lambda xp, f: f(_mrand(xp, (3, 4, 5)), _mrand(xp, (2, 4), seed=1), axes=(1, 1)),
  lambda xp, f: f(_mrand(xp, (3, 4), "int32"), _mrand(xp, (3, 4), "int32", seed=1)),
  lambda xp, f: f(_mrand(xp, (3, 4), "float32"), _mrand(xp, (4, 2), "float32", seed=1), 1),
  lambda xp, f: f(_mrand(xp, (3, 4), "int64"), _mrand(xp, (4, 2), "float32", seed=1), 1),
  lambda xp, f: f(_mrand(xp, (3, 4), "bool"), _mrand(xp, (4, 2), "bool", seed=1), 1),
  lambda xp, f: f(xp.array([1, 2]), xp.array([3, 4]), 1),
  lambda xp, f: f(2, 3, 0),
  lambda xp, f: f(xp.array([1.0, 2]), xp.array([3.0, 4, 5]), 0),
  lambda xp, f: f(xp.zeros((0, 3)), xp.zeros((3, 2)), 1),
  lambda xp, f: f(xp.zeros((2, 0)), xp.zeros((0, 2)), 1),
  lambda xp, f: f([[1, 2], [3, 4]], [[1.0, 0], [0, 1]]))
R("tensordot",
  lambda xp, f: f(xp.array([1, 2]), xp.array([1, 2, 3])),
  lambda xp, f: f(xp.ones((2, 3)), xp.ones((3, 2)), axes=([0, 0], [1, 1])),
  lambda xp, f: f(xp.ones((2, 3)), xp.ones((4, 2)), axes=1),
  lambda xp, f: f(xp.ones((2, 3)), xp.ones((3, 2)), axes=([0, 1], [0])))

# ---- vdot
C("vdot",
  lambda xp, f: f(xp.array([1, 2, 3]), xp.array([4, 5, 6])),
  lambda xp, f: f(_mrand(xp, (50,)), _mrand(xp, (50,), seed=1)),
  lambda xp, f: f(_mrand(xp, (7,), "float32"), _mrand(xp, (7,), "float32", seed=1)),
  lambda xp, f: f(_mrand(xp, (7,), "int32"), _mrand(xp, (7,), "int32", seed=1)),
  lambda xp, f: f(_mrand(xp, (7,), "int32"), _mrand(xp, (7,), "float32", seed=1)),
  lambda xp, f: f(_mrand(xp, (2, 3)), _mrand(xp, (3, 2), seed=1)),
  lambda xp, f: f(_mrand(xp, (2, 3, 2)), _mrand(xp, (12,), seed=1)),
  lambda xp, f: f(xp.array([True, False]), xp.array([True, True])),
  lambda xp, f: f(2, 3),
  lambda xp, f: f(xp.array([]), xp.array([])),
  lambda xp, f: f(xp.array([1.0, _MNAN]), xp.array([_MINF, 1.0])))
R("vdot",
  lambda xp, f: f(xp.array([1, 2]), xp.array([1, 2, 3])),
  lambda xp, f: f(a=xp.array([1, 2]), b=xp.array([1, 2])))

# ---- vecdot, matvec, vecmat
C("vecdot",
  lambda xp, f: f(xp.array([1, 2, 3]), xp.array([4, 5, 6])),
  lambda xp, f: f(_mrand(xp, (40,)), _mrand(xp, (40,), seed=1)),
  lambda xp, f: f(_mrand(xp, (5, 3)), _mrand(xp, (5, 3), seed=1)),
  lambda xp, f: f(_mrand(xp, (5, 30)), _mrand(xp, (30,), seed=1)),
  lambda xp, f: f(_mrand(xp, (4, 1, 6), "float32"), _mrand(xp, (3, 6), "float32", seed=1)),
  lambda xp, f: f(_mrand(xp, (3, 4)), _mrand(xp, (3, 4), seed=1), axis=0),
  lambda xp, f: f(_mrand(xp, (3, 4, 2)), _mrand(xp, (3, 4, 2), seed=1), axis=-2),
  lambda xp, f: f(_mrand(xp, (2, 3), "int32"), _mrand(xp, (3,), "int32", seed=1)),
  lambda xp, f: f(_mrand(xp, (2, 3), "int64"), _mrand(xp, (3,), "float32", seed=1)),
  lambda xp, f: f(xp.array([True, False, True]), xp.array([True, True, False])),
  lambda xp, f: f(xp.zeros((0, 3)), xp.zeros(3)),
  lambda xp, f: f(xp.zeros((2, 0)), xp.zeros((2, 0))),
  lambda xp, f: f(xp.array([1.0, _MNAN]), xp.array([_MINF, 1.0])))
R("vecdot",
  lambda xp, f: f(1, 2),
  lambda xp, f: f(xp.ones(3), xp.ones(4)),
  lambda xp, f: f(xp.ones((2, 3)), xp.ones((3, 2)), axis=0),
  lambda xp, f: f(xp.ones((2, 3)), xp.ones((4, 3))))
C("matvec",
  lambda xp, f: f(_mrand(xp, (3, 4)), _mrand(xp, (4,), seed=1)),
  lambda xp, f: f(_mrand(xp, (5, 3, 4)), _mrand(xp, (4,), seed=1)),
  lambda xp, f: f(_mrand(xp, (3, 4)), _mrand(xp, (5, 4), seed=1)),
  lambda xp, f: f(_mrand(xp, (2, 1, 3, 4), "float32"), _mrand(xp, (5, 4), "float32", seed=1)),
  lambda xp, f: f(_mrand(xp, (2, 3, 4), "int32"), _mrand(xp, (2, 4), "int32", seed=1)),
  lambda xp, f: f(_mrand(xp, (3, 4), "bool"), _mrand(xp, (4,), "bool", seed=1)),
  lambda xp, f: f(xp.ones((0, 3)), xp.ones(3)),
  lambda xp, f: f(xp.ones((0, 2, 3)), xp.ones(3)))
R("matvec",
  lambda xp, f: f(xp.ones((2, 3)), xp.ones(2)),
  lambda xp, f: f(xp.ones(3), xp.ones(3)),
  lambda xp, f: f(xp.ones((2, 3)), 5),
  lambda xp, f: f(xp.ones((2, 2, 3)), xp.ones((4, 3))))
C("vecmat",
  lambda xp, f: f(_mrand(xp, (3,)), _mrand(xp, (3, 4), seed=1)),
  lambda xp, f: f(_mrand(xp, (5, 3)), _mrand(xp, (3, 4), seed=1)),
  lambda xp, f: f(_mrand(xp, (3,)), _mrand(xp, (5, 3, 4), seed=1)),
  lambda xp, f: f(_mrand(xp, (2, 1, 3), "float32"), _mrand(xp, (5, 3, 4), "float32", seed=1)),
  lambda xp, f: f(_mrand(xp, (2, 3), "int32"), _mrand(xp, (2, 3, 4), "int32", seed=1)),
  lambda xp, f: f(_mrand(xp, (3,), "bool"), _mrand(xp, (3, 4), "bool", seed=1)),
  lambda xp, f: f(xp.ones((0, 3)), xp.ones((3, 2))))
R("vecmat",
  lambda xp, f: f(xp.ones(2), xp.ones((3, 2))),
  lambda xp, f: f(xp.ones(3), xp.ones(3)),
  lambda xp, f: f(5, xp.ones((2, 3))))

# ---- einsum: exact where no sum of floats is involved, within a tolerance where NumPy's own loops add up floats
C("einsum",
  lambda xp, f: f("ij,jk->ik", _mrand(xp, (3, 4), "int64"), _mrand(xp, (4, 2), "int64", seed=1)),
  lambda xp, f: f("ij,jk", _mrand(xp, (3, 4), "int32"), _mrand(xp, (4, 2), "int32", seed=1)),
  lambda xp, f: f("ij,j", _mrand(xp, (3, 4), "bool"), _mrand(xp, (4,), "bool", seed=1)),
  lambda xp, f: f("ii", xp.arange(9).reshape(3, 3)),
  lambda xp, f: f("ii->i", _mrand(xp, (3, 3))),
  lambda xp, f: f("iij->j", xp.arange(12).reshape(2, 2, 3)),
  lambda xp, f: f("iji->j", xp.arange(12).reshape(2, 3, 2)),
  lambda xp, f: f("iii", xp.arange(27).reshape(3, 3, 3)),
  lambda xp, f: f("ij->ji", _mrand(xp, (3, 4))),
  lambda xp, f: f("ba", xp.arange(6).reshape(2, 3)),
  lambda xp, f: f("i,j->ij", _mrand(xp, (3,)), _mrand(xp, (4,), seed=1)),
  lambda xp, f: f("i,j", _mrand(xp, (3,), "float32"), _mrand(xp, (4,), "float32", seed=1)),
  lambda xp, f: f("i,i", xp.array([1, 2, 3]), xp.array([4, 5, 6])),
  lambda xp, f: f("i,i,i", xp.array([1, 2]), xp.array([3, 4]), xp.array([5, 6])),
  lambda xp, f: f("ij->", xp.arange(6).reshape(2, 3)),
  lambda xp, f: f("ij->i", xp.arange(6, dtype=xp.int32).reshape(2, 3)),
  lambda xp, f: f("...", 3),
  lambda xp, f: f("", 2),
  lambda xp, f: f(",", 2, 3),
  lambda xp, f: f("i,", xp.ones(3), 2.0),
  lambda xp, f: f("i...->...", xp.arange(6).reshape(2, 3)),
  lambda xp, f: f("...i,...i", xp.arange(6).reshape(2, 3), xp.arange(3)),
  lambda xp, f: f("...ij->...ji", _mrand(xp, (2, 3, 4))),
  lambda xp, f: f("ij..., jk... -> ik...", _mrand(xp, (2, 3, 5), "int64"), _mrand(xp, (3, 4, 1), "int64", seed=1)),
  lambda xp, f: f("ij,ij->i", xp.arange(3).reshape(1, 3), xp.arange(12).reshape(4, 3)),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), [0, 1], xp.arange(3), [1], [0]),
  lambda xp, f: f(xp.arange(4).reshape(2, 2), [0, 0]),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), [0, Ellipsis]),
  lambda xp, f: f("i,j", xp.array([1, 2]), xp.array([3, 4]), dtype=xp.float32, casting="unsafe"),
  lambda xp, f: f("i,i", xp.array([1, 2], dtype=xp.int32), xp.array([3, 4], dtype=xp.int32), dtype=xp.float64, order="C"),
  lambda xp, f: f("i,i->", xp.array([100, 100], dtype=xp.int8), xp.array([2, 2], dtype=xp.int8)),
  lambda xp, f: f("ij,kl->ijkl", xp.arange(4).reshape(2, 2), xp.arange(6).reshape(2, 3)),
  lambda xp, f: f("ijk,jil->kl", _mrand(xp, (3, 4, 5), "int64"), _mrand(xp, (4, 3, 2), "int64", seed=1)),
  lambda xp, f: f("i->", xp.array([])),
  lambda xp, f: f("ij,jk", xp.zeros((2, 0)), xp.zeros((0, 3))),
  lambda xp, f: (lambda o: (f("i,i->i", xp.array([1.0, 2]), xp.array([3.0, 4]), out=o), o))(xp.zeros(2)),
  lambda xp, f: f("Ab,bC->AC", xp.arange(6).reshape(2, 3), xp.arange(6).reshape(3, 2)))
C("einsum",
  lambda xp, f: f("ij,jk->ik", _mrand(xp, (3, 4)), _mrand(xp, (4, 2), seed=1)),
  lambda xp, f: f("ij,jk", _mrand(xp, (3, 4), "float32"), _mrand(xp, (4, 2), "float32", seed=1)),
  lambda xp, f: f("ij,j", _mrand(xp, (3, 4)), _mrand(xp, (4,), seed=1)),
  lambda xp, f: f("i,i", _mrand(xp, (30,)), _mrand(xp, (30,), seed=1)),
  lambda xp, f: f("ii", _mrand(xp, (4, 4))),
  lambda xp, f: f("ij->", _mrand(xp, (3, 4), "float32")),
  lambda xp, f: f("ij->j", _mrand(xp, (3, 4))),
  lambda xp, f: f("ijk,jil->kl", _mrand(xp, (3, 4, 5)), _mrand(xp, (4, 3, 2), seed=1)),
  lambda xp, f: f("bij,bjk->bik", _mrand(xp, (2, 3, 4)), _mrand(xp, (2, 4, 5), seed=1)),
  lambda xp, f: f("...ij,...jk->...ik", _mrand(xp, (2, 3, 4)), _mrand(xp, (4, 5), seed=1)),
  lambda xp, f: f("ij,ij->", _mrand(xp, (3, 4)), _mrand(xp, (3, 4), seed=1)),
  lambda xp, f: f("ij,ij->i", _mrand(xp, (1, 4)), _mrand(xp, (3, 4), seed=1)),
  lambda xp, f: f("i,ij,j", _mrand(xp, (3,)), _mrand(xp, (3, 4), seed=1), _mrand(xp, (4,), seed=2)),
  lambda xp, f: f("ij,jk,kl->il", _mrand(xp, (2, 3)), _mrand(xp, (3, 4), seed=1), _mrand(xp, (4, 5), seed=2), optimize=True),
  lambda xp, f: f("ij,j", _mrand(xp, (3, 4), "int32"), _mrand(xp, (4,), "float32", seed=1)),
  lambda xp, f: f(_mrand(xp, (3, 4)), [0, 1], _mrand(xp, (4, 5), seed=1), [1, 2]),
  close=1e-12)
R("einsum",
  lambda xp, f: f(),
  lambda xp, f: f("i,i"),
  lambda xp, f: f("ii", xp.ones((2, 3))),
  lambda xp, f: f("i,i", xp.array([1, 2, 3]), xp.array([1, 2])),
  lambda xp, f: f("ij,jk->il", xp.ones((2, 3)), xp.ones((3, 4))),
  lambda xp, f: f("ij", xp.ones(3)),
  lambda xp, f: f("i", xp.ones((2, 3))),
  lambda xp, f: f("i->ii", xp.ones(3)),
  lambda xp, f: f("ij,jk", xp.ones((2, 3))),
  lambda xp, f: f("ij", xp.ones((2, 3)), xp.ones(2)),
  lambda xp, f: f("i%", xp.ones(3)),
  lambda xp, f: f("i.->i", xp.ones(3)),
  lambda xp, f: f("......", xp.ones(2)),
  lambda xp, f: f("i->->", xp.ones(3)),
  lambda xp, f: f("i...->", xp.ones((2, 3))),
  lambda xp, f: f(xp.ones(3), [60]),
  lambda xp, f: f("ij,jk", xp.ones((2, 3)), xp.ones((3, 4)), foo=1))

# ---- correlate, convolve: a float kernel of up to 11 elements is only close (NumPy's build fuses multiply and add there)
for _name in ("correlate", "convolve"):
    C(_name,
      lambda xp, f: f(xp.array([1, 2, 3]), xp.array([0, 1, 5])),
      lambda xp, f: f(xp.array([1, 2, 3, 4, 5]), xp.array([2, 1]), "same"),
      lambda xp, f: f(xp.array([1, 2, 3, 4, 5]), xp.array([2, 1, 4]), "full"),
      lambda xp, f: f(xp.array([2, 1, 4]), xp.array([1, 2, 3, 4, 5]), "valid"),
      lambda xp, f: f(xp.array([2, 1, 4]), xp.array([1, 2, 3, 4, 5]), "same"),
      lambda xp, f: f(xp.array([2, 1, 4, 3]), xp.array([1, 2, 3, 4, 5]), "full"),
      lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.int32), xp.array([1, 2], dtype=xp.int32), mode=1),
      lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.int32), xp.array([1, 2]), mode=2),
      lambda xp, f: f(xp.array([True, False, True, True]), xp.array([True, False])),
      lambda xp, f: f(xp.array([True, False, True, True]), xp.array([False, True, True]), "full"),
      lambda xp, f: f(xp.array([3]), xp.array([4])),
      lambda xp, f: f(_mrand(xp, (40,)), _mrand(xp, (15,), seed=1)),
      lambda xp, f: f(_mrand(xp, (40,)), _mrand(xp, (15,), seed=1), "same"),
      lambda xp, f: f(_mrand(xp, (15,)), _mrand(xp, (40,), seed=1), "full"),
      lambda xp, f: f(_mrand(xp, (40,), "float32"), _mrand(xp, (12,), "float32", seed=1), "valid"),
      lambda xp, f: f(_mrand(xp, (30,), "int64"), _mrand(xp, (12,), "int64", seed=1), "same"),
      lambda xp, f: f(xp.array([1.0, 2, 3]), xp.array([1.0])),
      lambda xp, f: f([1, 2, 3], [0, 1, 0.5], "same"))
    C(_name,
      lambda xp, f: f(_mrand(xp, (40,)), _mrand(xp, (5,), seed=1)),
      lambda xp, f: f(_mrand(xp, (40,)), _mrand(xp, (11,), seed=1), "same"),
      lambda xp, f: f(_mrand(xp, (4,)), _mrand(xp, (40,), seed=1), "full"),
      lambda xp, f: f(_mrand(xp, (40,), "float32") + 4, _mrand(xp, (3,), "float32", seed=1) + 4, "full"),
      lambda xp, f: f(_mrand(xp, (20,), "int32"), _mrand(xp, (3,), seed=1), "same"),
      lambda xp, f: f(xp.array([1.0, _MNAN, 3, _MINF, 5]), xp.array([1.0, 0.5])),
      close=1e-12)
    R(_name,
      lambda xp, f: f(xp.array([]), xp.array([1])),
      lambda xp, f: f(xp.array([1]), xp.array([])),
      lambda xp, f: f(xp.array([[1, 2]]), xp.array([1])),
      lambda xp, f: f(xp.array([1, 2]), xp.array([1, 2]), "bad"),
      lambda xp, f: f(xp.array([1, 2]), xp.array([1, 2]), 3))
C("convolve", lambda xp, f: f(2, 3), lambda xp, f: f(xp.array([1, 2, 3]), 2.5))
R("correlate", lambda xp, f: f(1, xp.array([1, 2])))

# ---- interp: only close, because NumPy's build fuses the multiply and add of slope * (x - x0) + y0
C("interp",
  lambda xp, f: f(2.5, xp.array([1.0, 2, 3]), xp.array([3.0, 2, 0])),
  lambda xp, f: f(xp.array(1.5), xp.array([1, 2]), xp.array([3, 4])),
  lambda xp, f: f(xp.array([0, 1, 1.5, 2.72, 3.14, 5]), xp.array([1, 2, 3]), xp.array([3, 2, 0])),
  lambda xp, f: f(xp.array([0, 1, 1.5, 2.72, 3.14, 5]), xp.array([1, 2, 3]), xp.array([3, 2, 0]), left=-9, right=9.5),
  lambda xp, f: f(_mrand(xp, (4, 5)), xp.array([-2.0, -1, 0.5, 2.5]), xp.array([1.0, 3, -2, 0.5])),
  lambda xp, f: f(_mrand(xp, (2, 3, 4), "float32"), xp.array([-2.0, 0.5, 2.5], dtype=xp.float32), xp.array([1, 3, -2], dtype=xp.int32)),
  lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.int32), xp.array([0, 4]), xp.array([True, False])),
  lambda xp, f: f(xp.array([0.5, _MNAN, 1.5, _MINF, -_MINF]), xp.array([0.0, 1, 2]), xp.array([1.0, 5, 2])),
  lambda xp, f: f(xp.array([0.5, 1.0, 1.5, 2.0]), xp.array([0.0, 1, 2]), xp.array([1.0, _MINF, 2])),
  lambda xp, f: f(xp.array([0.5, 1.0, 1.5, 2.0]), xp.array([0.0, 1, 2]), xp.array([_MINF, _MINF, 2])),
  lambda xp, f: f(xp.array([0.5, 1.0, 1.5]), xp.array([0.0, 1, _MINF]), xp.array([1.0, 3, 2])),
  lambda xp, f: f(xp.array([0.0, 1.0, 2.0, _MNAN]), xp.array([1.0]), xp.array([5.0])),
  lambda xp, f: f(xp.array([0.0, 1.0, 2.0]), xp.array([1.0]), xp.array([5.0]), left=-1, right=7),
  lambda xp, f: f(xp.array([]), xp.array([1.0, 2]), xp.array([5.0, 6])),
  lambda xp, f: f(xp.array([0.5, 1.5, 9, -3.2]), xp.array([1, 2, 3]), xp.array([1, 5, 2]), period=2),
  lambda xp, f: f(xp.array([-180, -170, -185, 185, -10, -5, 0, 365]), xp.array([190, -190, 350, -350]), xp.array([5, 10, 3, 4]), period=360),
  lambda xp, f: f(xp.array([0.5, 1.5]), xp.array([1.0, 2, 3]), xp.array([1.0, 5, 2]), left=0, right=0, period=-2.5),
  lambda xp, f: f([1, 2], [1, 2, 3], [1, 2, 3]),
  close=1e-12)
R("interp",
  lambda xp, f: f(1, xp.array([]), xp.array([])),
  lambda xp, f: f(1, xp.array([1, 2]), xp.array([1])),
  lambda xp, f: f(1, xp.array([[1, 2]]), xp.array([[1, 2]])),
  lambda xp, f: f(1, 1, 1),
  lambda xp, f: f(1, xp.array([1, 2]), xp.array([1, 2]), period=0),
  lambda xp, f: f(1, xp.array([[1, 2]]), xp.array([1, 2]), period=3),
  lambda xp, f: f(1, xp.array([1, 2]), xp.array([1, 2, 3]), period=3))

# ---- cov, corrcoef
C("cov",
  lambda xp, f: f(_mrand(xp, (3, 8))),
  lambda xp, f: f(_mrand(xp, (3, 8), "float32")),
  lambda xp, f: f(_mrand(xp, (3, 8), "int32")),
  lambda xp, f: f(_mrand(xp, (40, 30))),
  lambda xp, f: f(_mrand(xp, (8, 3)), rowvar=False),
  lambda xp, f: f(_mrand(xp, (8,))),
  lambda xp, f: f(_mrand(xp, (8,)), _mrand(xp, (8,), seed=1)),
  lambda xp, f: f(_mrand(xp, (2, 8)), _mrand(xp, (3, 8), "int64", seed=1)),
  lambda xp, f: f(_mrand(xp, (8, 2)), _mrand(xp, (8, 3), seed=1), rowvar=False),
  lambda xp, f: f(_mrand(xp, (3, 8)), bias=True),
  lambda xp, f: f(_mrand(xp, (3, 8)), ddof=0),
  lambda xp, f: f(_mrand(xp, (3, 8)), ddof=2, bias=True),
  lambda xp, f: f(_mrand(xp, (3, 8)), fweights=xp.array([1, 2, 1, 3, 1, 1, 2, 4])),
  lambda xp, f: f(_mrand(xp, (3, 8)), aweights=xp.array([1.0, 0.5, 1, 0.25, 1, 2, 2, 4])),
  lambda xp, f: f(_mrand(xp, (3, 8)), fweights=xp.array([1, 2, 1, 3, 1, 1, 2, 4]), aweights=xp.array([1.0, 0.5, 1, 0.25, 1, 2, 2, 4])),
  lambda xp, f: f(_mrand(xp, (3, 8)), ddof=0, aweights=xp.array([1.0, 0.5, 1, 0.25, 1, 2, 2, 4])),
  lambda xp, f: f(_mrand(xp, (3, 8)), dtype=xp.float32),
  lambda xp, f: f(_mrand(xp, (3, 8)), dtype=xp.float32, aweights=xp.array([1.0, 0.5, 1, 0.25, 1, 2, 2, 4])),
  lambda xp, f: f(_mrand(xp, (3, 8), "bool")),
  lambda xp, f: f(xp.array([[1.0, 2, _MNAN, 4], [1, 2, 3, 5]])),
  lambda xp, f: f(xp.array([[1.0, 2, _MINF, 4], [1, 2, 3, 5]])),
  lambda xp, f: f(xp.array([5.0])),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f(xp.zeros((0, 3))),
  lambda xp, f: f(xp.array([[1.0, 2, 3]])),
  lambda xp, f: f([[1, 2, 3], [4, 5, 7]]))
R("cov",
  lambda xp, f: f(xp.ones((2, 2)), ddof=1.5),
  lambda xp, f: f(xp.ones((2, 2, 2))),
  lambda xp, f: f(xp.ones((2, 2)), xp.ones((2, 2, 2))),
  lambda xp, f: f(xp.array([1.0, 2, 3]), fweights=xp.array([1, 2.5, 1])),
  lambda xp, f: f(xp.array([1.0, 2, 3]), fweights=xp.array([[1, 2, 1]])),
  lambda xp, f: f(xp.array([1.0, 2, 3]), fweights=xp.array([1, 2])),
  lambda xp, f: f(xp.array([1.0, 2, 3]), fweights=xp.array([1, -2, 1])),
  lambda xp, f: f(xp.array([1.0, 2, 3]), aweights=xp.array([[1, 2, 1]])),
  lambda xp, f: f(xp.array([1.0, 2, 3]), aweights=xp.array([1, 2])),
  lambda xp, f: f(xp.array([1.0, 2, 3]), aweights=xp.array([1, -2, 1])),
  lambda xp, f: f(xp.array([1.0, 2, 3]), aweights=xp.array([0, 0, 0])),
  lambda xp, f: f(xp.ones((2, 3)), xp.ones((2, 4))),
  lambda xp, f: f(xp.ones((2, 3)), None, True, False, None, None, None, xp.float32))
C("corrcoef",
  lambda xp, f: f(_mrand(xp, (3, 8))),
  lambda xp, f: f(_mrand(xp, (3, 8), "float32")),
  lambda xp, f: f(_mrand(xp, (3, 8), "int32")),
  lambda xp, f: f(_mrand(xp, (8, 3)), rowvar=False),
  lambda xp, f: f(_mrand(xp, (8,)), _mrand(xp, (8,), seed=1)),
  lambda xp, f: f(_mrand(xp, (2, 8)), _mrand(xp, (3, 8), seed=1)),
  lambda xp, f: f(_mrand(xp, (3, 8)), dtype=xp.float32),
  lambda xp, f: f(xp.array([1.0, 2, 3])),
  lambda xp, f: f(xp.array([[1.0, 2, 3], [1, 2, 3]])),
  lambda xp, f: f(xp.array([[1.0, 2, 3], [2, 2, 2]])),
  lambda xp, f: f(xp.array([[1.0, 2, _MNAN], [1, 2, 3]])),
  lambda xp, f: f(xp.array([5.0])),
  lambda xp, f: f(xp.zeros((0, 3))),
  lambda xp, f: f([[1, 2, 3], [4, 5, 7]]))
R("corrcoef",
  lambda xp, f: f(xp.ones((2, 2, 2))),
  lambda xp, f: f(xp.ones((2, 3)), xp.ones((2, 4))),
  lambda xp, f: f(xp.ones((2, 3)), None, True, xp.float32))

# ---- angle, real, imag, iscomplex, isreal, iscomplexobj, isrealobj, real_if_close
C("angle",
  lambda xp, f: f(1.0),
  lambda xp, f: f(-1.0, deg=True),
  lambda xp, f: f(1 + 1j),
  lambda xp, f: f(1 + 1j, deg=True),
  lambda xp, f: f(xp.array([1.0, -2, 0, -0.0, _MNAN, _MINF])),
  lambda xp, f: f(xp.array([1.0, -2, 0], dtype=xp.float32), deg=True),
  lambda xp, f: f(xp.array([1, -2, 0])),
  lambda xp, f: f(xp.array([1, -2, 0], dtype=xp.int32), True),
  lambda xp, f: f(_mrand(xp, (2, 3, 4))),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f([[1, -1], [0, 2]]))
C("angle", lambda xp, f: f(xp.array([1 + 1j, -1j, -2.0, 3 - 4j])), lambda xp, f: f(xp.array([1 + 1j, -1j, -2.0, 3 - 4j]), deg=True))
R("angle", lambda xp, f: f("a"), lambda xp, f: f())
for _name in ("real", "imag"):
    C(_name,
      lambda xp, f: f(1.5),
      lambda xp, f: f(3),
      lambda xp, f: f(1 + 2j),
      lambda xp, f: f(xp.array([1.0, 2, _MNAN])),
      lambda xp, f: f(xp.array([1, 2], dtype=xp.int32)),
      lambda xp, f: f(xp.array([1.5], dtype=xp.float32)),
      lambda xp, f: f(xp.array([True, False])),
      lambda xp, f: f(_mrand(xp, (2, 3, 4))),
      lambda xp, f: f(xp.array(2.5)),
      lambda xp, f: f(xp.array([])),
      lambda xp, f: f([1, 2]),
      lambda xp, f: f(xp.array([1 + 2j, 3 - 4j])))
    R(_name, lambda xp, f: f(), lambda xp, f: f(1, 2))
for _name in ("iscomplex", "isreal"):
    C(_name,
      lambda xp, f: f(1.5),
      lambda xp, f: f(1 + 2j),
      lambda xp, f: f(1 + 0j),
      lambda xp, f: f(xp.array([1.0, 2, _MNAN])),
      lambda xp, f: f(xp.array([1, 2], dtype=xp.int32)),
      lambda xp, f: f(xp.array([True, False])),
      lambda xp, f: f(_mrand(xp, (2, 3, 4), "float32")),
      lambda xp, f: f(xp.array(2.5)),
      lambda xp, f: f(xp.array([])),
      lambda xp, f: f([1, 2]),
      lambda xp, f: f(xp.array([1 + 2j, 3 + 0j, 0j])))
    R(_name, lambda xp, f: f(), lambda xp, f: f(1, 2))
for _name in ("iscomplexobj", "isrealobj"):
    C(_name,
      lambda xp, f: f(1.5),
      lambda xp, f: f(1 + 0j),
      lambda xp, f: f(xp.array([1.0, 2])),
      lambda xp, f: f(xp.array([1, 2], dtype=xp.int32)),
      lambda xp, f: f(xp.array([True])),
      lambda xp, f: f(xp.zeros((2, 0, 3), dtype=xp.float32)),
      lambda xp, f: f([1, 2j]),
      lambda xp, f: f([1, 2]),
      lambda xp, f: f(xp.array([1 + 0j])))
    R(_name, lambda xp, f: f(), lambda xp, f: f(1, 2))
C("real_if_close",
  lambda xp, f: f(1.5),
  lambda xp, f: f(xp.array([1.0, 2, _MNAN])),
  lambda xp, f: f(xp.array([1, 2], dtype=xp.int32)),
  lambda xp, f: f(xp.array([1.5], dtype=xp.float32)),
  lambda xp, f: f(xp.array([True, False])),
  lambda xp, f: f(_mrand(xp, (2, 3, 4))),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f([1, 2]),
  lambda xp, f: f(xp.array([2.1 + 4e-14j, 5.2 + 3e-15j])),
  lambda xp, f: f(xp.array([2.1 + 4e-13j, 5.2 + 3e-15j])),
  lambda xp, f: f(xp.array([2.1 + 4e-13j, 5.2 + 3e-15j]), tol=1e-9),
  lambda xp, f: f(xp.array([2.1 + 4e-13j, 5.2 + 3e-15j]), tol=5000),
  lambda xp, f: f(xp.array([2.1 + 1e-5j, 5.2]).astype("complex64")),
  lambda xp, f: f(xp.array([2.1 + 1e-6j, 5.2]).astype("complex64"), 0.5))
R("real_if_close", lambda xp, f: f(), lambda xp, f: f(xp.array([1j]), tol="a"))

# ---- nan_to_num, isposinf, isneginf, fix, isscalar, iterable
C("nan_to_num",
  lambda xp, f: f(_MNAN),
  lambda xp, f: f(_MINF),
  lambda xp, f: f(5),
  lambda xp, f: f(2.5),
  lambda xp, f: f(xp.array([1.0, _MNAN, _MINF, -_MINF, -0.0])),
  lambda xp, f: f(xp.array([1.0, _MNAN, _MINF, -_MINF], dtype=xp.float32)),
  lambda xp, f: f(xp.array([1.0, _MNAN, _MINF, -_MINF], dtype=xp.float16)),
  lambda xp, f: f(xp.array([1.0, _MNAN, _MINF, -_MINF]), nan=-1, posinf=99, neginf=-99.5),
  lambda xp, f: f(xp.array([1.0, _MNAN, _MINF, -_MINF], dtype=xp.float32), nan=xp.float64(0.1), posinf=1e10),
  lambda xp, f: f(xp.array([1, 2], dtype=xp.int32)),
  lambda xp, f: f(xp.array([True, False])),
  lambda xp, f: f(xp.array([[1.0, _MNAN], [_MINF, 4]]).reshape(1, 2, 2), neginf=0),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f(xp.array(_MNAN)),
  lambda xp, f: f([1.0, _MNAN]),
  lambda xp, f: (lambda a: (f(a, copy=False), a))(xp.array([1.0, _MNAN, _MINF])),
  lambda xp, f: (lambda a: (f(a), a))(xp.array([1.0, _MNAN, _MINF])),
  lambda xp, f: f(xp.array([complex(_MNAN, 1), complex(2, _MINF), complex(-_MINF, _MNAN), 1 + 2j])),
  lambda xp, f: f(complex(_MNAN, _MINF)))
R("nan_to_num", lambda xp, f: f(), lambda xp, f: f(xp.array([1.0]), bad=1))
for _name in ("isposinf", "isneginf"):
    C(_name,
      lambda xp, f: f(_MINF),
      lambda xp, f: f(-_MINF),
      lambda xp, f: f(2),
      lambda xp, f: f(xp.array([1.0, _MNAN, _MINF, -_MINF, -0.0])),
      lambda xp, f: f(xp.array([1.0, _MNAN, _MINF, -_MINF], dtype=xp.float32)),
      lambda xp, f: f(xp.array([1, 2], dtype=xp.int32)),
      lambda xp, f: f(xp.array([True, False])),
      lambda xp, f: f(xp.array([[_MINF, 1.0], [-_MINF, _MNAN]]).reshape(2, 1, 2)),
      lambda xp, f: f(xp.array([])),
      lambda xp, f: f([_MINF, 1]),
      lambda xp, f: (lambda o: (f(xp.array([_MINF, 1.0, -_MINF]), o), o))(xp.zeros(3, dtype=xp.bool_)),
      lambda xp, f: (lambda o: (f(xp.array([_MINF, 1.0, -_MINF]), out=o), o))(xp.zeros(3)))
    R(_name, lambda xp, f: f(1j), lambda xp, f: f(xp.array([1 + 0j])), lambda xp, f: f())
C("fix",
  lambda xp, f: f(-2.5),
  lambda xp, f: f(3),
  lambda xp, f: f(xp.array([2.1, 2.9, -2.1, -2.9, -0.5, _MNAN, _MINF])),
  lambda xp, f: f(xp.array([2.5, -2.5], dtype=xp.float32)),
  lambda xp, f: f(xp.array([1, -2], dtype=xp.int32)),
  lambda xp, f: f(xp.array([1, -2])),
  lambda xp, f: f(_mrand(xp, (2, 3, 4))),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f([1.5, -1.5]),
  lambda xp, f: (lambda o: (f(xp.array([1.5, -1.5]), o), o))(xp.zeros(2)))
R("fix", lambda xp, f: f(), lambda xp, f: f("a"))
C("isscalar",
  lambda xp, f: f(3.1), lambda xp, f: f(3), lambda xp, f: f(True), lambda xp, f: f(1j), lambda xp, f: f("ab"), lambda xp, f: f(b"ab"),
  lambda xp, f: f(None), lambda xp, f: f([3.1]), lambda xp, f: f((1,)), lambda xp, f: f(xp.array(1)), lambda xp, f: f(xp.array([1])),
  lambda xp, f: f(xp.sum(xp.array([1.0, 2]))), lambda xp, f: f(xp.array([1, 2])[0]), lambda xp, f: f(xp.float64),
  lambda xp, f: f(__import__("fractions").Fraction(1, 2)), lambda xp, f: f(__import__("decimal").Decimal(1)),
  lambda xp, f: f(type("S", (str,), {})("x")), lambda xp, f: f({}), lambda xp, f: f(memoryview(b"a")))
R("isscalar", lambda xp, f: f(), lambda xp, f: f(1, 2))
C("iterable",
  lambda xp, f: f([1, 2]), lambda xp, f: f(2), lambda xp, f: f("ab"), lambda xp, f: f(xp.array([1])), lambda xp, f: f(xp.array(1)),
  lambda xp, f: f(xp.zeros((2, 0))), lambda xp, f: f(None), lambda xp, f: f(iter([])), lambda xp, f: f({}), lambda xp, f: f(3.5),
  lambda xp, f: f(range(0)))
R("iterable", lambda xp, f: f(), lambda xp, f: f(1, 2))

# ---- sinc, i0, windows
C("sinc",
  lambda xp, f: f(0.5),
  lambda xp, f: f(0),
  lambda xp, f: f(xp.array([0.0, 0.5, 1, -1.5, 100.25, _MNAN, _MINF, -0.0])),
  lambda xp, f: f(xp.array([0.0, 0.5, 1, -1.5], dtype=xp.float32)),
  lambda xp, f: f(xp.array([0, 1, 2])),
  lambda xp, f: f(xp.array([0, 1, 2], dtype=xp.int32)),
  lambda xp, f: f(xp.array([True, False])),
  lambda xp, f: f(_mrand(xp, (2, 3, 4))),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f([[0, 0.25]]))
R("sinc", lambda xp, f: f("a"), lambda xp, f: f())
C("i0",
  lambda xp, f: f(1.0),
  lambda xp, f: f(0),
  lambda xp, f: f(xp.array([0.0, 0.5, 3.0, 8.0, 8.5, 20, 100, -4, -30, _MNAN, _MINF])),
  lambda xp, f: f(xp.array([0.0, 0.5, 3.0, 8.0, 8.5, 20, -4], dtype=xp.float32)),
  lambda xp, f: f(xp.array([0, 1, 9, -12])),
  lambda xp, f: f(xp.array([0, 1, 9], dtype=xp.int32)),
  lambda xp, f: f(xp.array([True, False])),
  lambda xp, f: f(_mrand(xp, (2, 3, 4)) * 5),
  lambda xp, f: f(xp.array([])),
  lambda xp, f: f([[1, 10]]))
R("i0", lambda xp, f: f(1j), lambda xp, f: f())
for _name in ("bartlett", "blackman", "hamming", "hanning"):
    C(_name,
      lambda xp, f: f(0), lambda xp, f: f(1), lambda xp, f: f(2), lambda xp, f: f(5), lambda xp, f: f(12), lambda xp, f: f(51),
      lambda xp, f: f(4.0), lambda xp, f: f(-3), lambda xp, f: f(6.5), lambda xp, f: f(xp.array(7)), lambda xp, f: f(True))
    R(_name, lambda xp, f: f(), lambda xp, f: f("a"))
C("kaiser",
  lambda xp, f: f(0, 5), lambda xp, f: f(1, 2), lambda xp, f: f(2, 3.5), lambda xp, f: f(5, 0), lambda xp, f: f(12, 14),
  lambda xp, f: f(51, 8.6), lambda xp, f: f(4.0, 1), lambda xp, f: f(6, -3), lambda xp, f: f(7, 40), lambda xp, f: f(xp.array(7), 0.5))
R("kaiser", lambda xp, f: f(5), lambda xp, f: f("a", 1))

C("array_equiv",
  lambda xp, f: f(xp.array([1, 2]), xp.array([1, 2])), lambda xp, f: f(xp.array([1, 2]), xp.array([1, 3])),
  lambda xp, f: f(xp.array([1, 2]), xp.array([[1, 2], [1, 2]])), lambda xp, f: f(xp.array([1, 2]), xp.array([[1, 2, 1, 2], [1, 2, 1, 2]])),
  lambda xp, f: f(xp.array([1.0, float("nan")]), xp.array([1.0, float("nan")])), lambda xp, f: f(3, xp.full((2, 3, 4), 3.0)),
  lambda xp, f: f(xp.array([1, 2], dtype=xp.int32), xp.array([1.0, 2.0], dtype=xp.float32)), lambda xp, f: f([True, False], [1, 0]),
  lambda xp, f: f(xp.zeros((0,)), xp.zeros((3, 0))), lambda xp, f: f(xp.zeros((0,)), 5.0), lambda xp, f: f(xp.zeros((2, 0)), xp.zeros((3, 1))),
  lambda xp, f: f(xp.array(2.0), xp.array(2)), lambda xp, f: f([[1], [2]], [[1, 1, 1], [2, 2, 2]]))


# ================================================================ element by element

EW_FLOATS = [0.0, -0.0, 1.0, -1.5, 2.5, 0.1, -0.3, 0.75, 100.0, -7.25, 1e-310, 1e300, -1e300,
             float("inf"), float("-inf"), float("nan")]
EW_SECOND = [2.0, -1.0, -0.0, 0.0, float("nan"), 3.0, 0.3, -0.25, float("inf"), 2.5, 1.0, -1e300, 5.0,
             float("inf"), 1.0, 1.0]
EW_WHOLES = [0, 1, -1, 2, 7, -8, 100, -128, 127, 12, -30, 64]
EW_OTHERS = [3, 0, 5, -2, 7, 12, -128, -128, 1, 18, 45, -1]
EW_FLOAT_DTYPES = ["float64", "float32", "float16"]
EW_WHOLE_DTYPES = ["int64", "int32", "int8"]


def ew_signs(a):
    """Whether each element of an array has its sign bit set, as a flat list."""
    return [math.copysign(1.0, v) < 0 for v in numpy.asarray(a.tolist(), dtype=float).reshape(-1).tolist()]


def ew_one(name, values=EW_FLOATS, dtypes=EW_FLOAT_DTYPES, close=0.0):
    """Cases for a one-input function: 1-D, 2-D, 3-D, 0-d and empty arrays of each dtype."""
    for dt in dtypes:
        C(name,
          lambda xp, f, dt=dt: f(xp.array(values, dtype=dt)),
          lambda xp, f, dt=dt: f(xp.reshape(xp.array(values[:12], dtype=dt), (3, 4))),
          lambda xp, f, dt=dt: f(xp.reshape(xp.array(values[:12], dtype=dt), (2, 3, 2))),
          lambda xp, f, dt=dt: f(xp.array(values[3], dtype=dt)),
          lambda xp, f, dt=dt: f(xp.zeros((2, 0), dtype=dt)), close=close)


def ew_two(name, first=EW_FLOATS, second=EW_SECOND, dtypes=EW_FLOAT_DTYPES, close=0.0):
    """Cases for a two-input function: the same shapes, broadcasting, and mixed dtypes."""
    for dt in dtypes:
        C(name,
          lambda xp, f, dt=dt: f(xp.array(first, dtype=dt), xp.array(second, dtype=dt)),
          lambda xp, f, dt=dt: f(xp.reshape(xp.array(first[:12], dtype=dt), (3, 4)), xp.array(second[:4], dtype=dt)),
          lambda xp, f, dt=dt: f(xp.reshape(xp.array(first[:12], dtype=dt), (2, 3, 2)),
                                 xp.reshape(xp.array(second[:3], dtype=dt), (3, 1))),
          lambda xp, f, dt=dt: f(xp.array(first[3], dtype=dt), xp.array(second[3], dtype=dt)),
          lambda xp, f, dt=dt: f(xp.array(first, dtype=dt), second[5]),
          lambda xp, f, dt=dt: f(first[4], xp.array(second, dtype=dt)),
          lambda xp, f, dt=dt: f(xp.zeros((2, 0), dtype=dt), xp.ones((1,), dtype=dt)), close=close)


def ew_mixed(name, close=0.0):
    """Cases for how a two-input function mixes dtypes and plain Python numbers."""
    C(name,
      lambda xp, f: f(xp.array([1, 2, 3], dtype="int8"), xp.array([2, 1, 3], dtype="uint8")),
      lambda xp, f: f(xp.array([1, 2, 3], dtype="int8"), xp.array([2.5, 1, 3], dtype="float32")),
      lambda xp, f: f(xp.array([1, 2, 3], dtype="int64"), xp.array([2.5, 1, 3], dtype="float32")),
      lambda xp, f: f(xp.array([1, 2, 3], dtype="int16"), xp.array([2, 1, 3], dtype="int16")),
      lambda xp, f: f(xp.array([1, 2, 3], dtype="int8"), 2),
      lambda xp, f: f(xp.array([1.5, 2, 3], dtype="float32"), 2.5),
      lambda xp, f: f(xp.array([1.5, 2, 3], dtype="float32"), 2),
      lambda xp, f: f(xp.array([True, False]), xp.array([True, True])),
      lambda xp, f: f(xp.array([True, False]), xp.array([1, 2], dtype="int8")),
      lambda xp, f: f(3, 2), lambda xp, f: f(1.5, 2), lambda xp, f: f([1, 2, 3], [3.0, 2.0, 1.0]), close=close)


def ew_type_error(f, *args):
    """ "TypeError" when f(*args) raises one, NumPy's private subclasses of it included."""
    try:
        f(*args)
    except TypeError:
        return "TypeError"


# ---- float functions of one input
for ew_name in ("cbrt", "exp2", "arcsinh", "arccosh", "arctanh", "asinh", "acosh", "atanh"):
    ew_one(ew_name)
    ew_one(ew_name, EW_WHOLES, ["int64", "int32", "int8", "bool"])
    C(ew_name, lambda xp, f: f(0.5), lambda xp, f: f(2), lambda xp, f: f(True), lambda xp, f: f([1.0, 2.0, 0.25]),
      lambda xp, f: f(xp.linspace(-3.0, 3.0, 4001)), lambda xp, f: f(xp.linspace(-40.0, 900.0, 4001)),
      lambda xp, f: f(xp.linspace(-3.0, 3.0, 4001).astype("float16")))
    # float32 only: NumPy calls C's exp2f, asinhf, acoshf, atanhf, which round differently from the double ones here
    C(ew_name, lambda xp, f: f(xp.linspace(-3.0, 3.0, 4001).astype("float32")),
      lambda xp, f: f(xp.linspace(-40.0, 120.0, 4001).astype("float32")), close=0.0 if ew_name == "cbrt" else 1e-12)
    R(ew_name, lambda xp, f: f("a"), lambda xp, f: f(None))
C("arctanh", lambda xp, f: f(xp.array([1.0, -1.0, 1.5, -2.0, 0.999999, -1e-20])))
C("exp2", lambda xp, f: f(xp.array([1023.0, 1024.0, 2000.0, -1074.0, -1075.0, -2000.0, 0.5, 10.0])),
  lambda xp, f: f(xp.array([127.0, 128.0, -149.0, -150.0, 10.0], dtype="float32")))
for ew_name in ("deg2rad", "rad2deg", "degrees", "radians", "spacing", "signbit"):
    ew_one(ew_name)
    ew_one(ew_name, EW_WHOLES, ["int64", "int32", "int16", "int8", "bool"])
    ew_one(ew_name, [0, 1, 2, 7, 100, 255, 128, 3, 9, 10, 11, 12], ["uint8"])
    C(ew_name, lambda xp, f: f(0.5), lambda xp, f: f(-2), lambda xp, f: f(True), lambda xp, f: f([1.0, -2.0, 0.25]))
    R(ew_name, lambda xp, f: f("a"), lambda xp, f: f(1j))
C("spacing", lambda xp, f: f(xp.array([1.7976931348623157e308, -1.7976931348623157e308, 5e-324, -5e-324, 2.2250738585072014e-308, 1.0, -1.0])),
  lambda xp, f: f(xp.array([3.4028235e38, 1e-45, -1e-45, 1.1754944e-38, 1.0, 16777216.0], dtype="float32")))
C("signbit", lambda xp, f: f(xp.array([-0.0, 0.0])), lambda xp, f: f(-xp.array([float("nan")])),
  lambda xp, f: f(xp.array([-5e-324, 5e-324])))
ew_one("modf")
ew_one("modf", EW_WHOLES, ["int64", "int32", "int8", "bool"])
C("modf", lambda xp, f: f(2.75), lambda xp, f: f(-3), lambda xp, f: f(True),
  lambda xp, f: [ew_signs(v) for v in f(xp.array([-1.0, -0.5, 0.5, float("-inf"), -0.0]))],
  lambda xp, f: f(xp.array([1e16 + 2, 123456.789, -123456.789, 4503599627370497.5])))
R("modf", lambda xp, f: f("a"), lambda xp, f: f(1j))
ew_one("frexp")
ew_one("frexp", EW_WHOLES, ["int64", "int32", "int8", "bool"])
C("frexp", lambda xp, f: f(8.0), lambda xp, f: f(-3), lambda xp, f: f(True),
  lambda xp, f: f(xp.array([5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 1e-320])),
  lambda xp, f: f(xp.array([1e-45, 3.4028235e38, 1.1754944e-38], dtype="float32")))
R("frexp", lambda xp, f: f("a"), lambda xp, f: f(1j))

# ---- float functions of two inputs
for ew_name in ("copysign", "heaviside", "nextafter", "logaddexp"):
    ew_two(ew_name)
    ew_two(ew_name, EW_WHOLES, EW_OTHERS, ["int64", "int32", "int8", "bool"])
    ew_mixed(ew_name)
    R(ew_name, lambda xp, f: f(xp.zeros(2), xp.zeros(3)), lambda xp, f: f(1.0, 1j), lambda xp, f: f("a", 1.0))
ew_two("logaddexp2")
ew_two("logaddexp2", EW_WHOLES, EW_OTHERS, ["int64", "int32", "int8", "bool"])
ew_mixed("logaddexp2")
# float32 only: logaddexp2 goes through exp2, see above
C("logaddexp2", lambda xp, f: f(xp.linspace(-30, 30, 4001).astype("float32"), xp.linspace(25, -35, 4001).astype("float32")), close=1e-12)
R("logaddexp2", lambda xp, f: f(xp.zeros(2), xp.zeros(3)), lambda xp, f: f(1.0, 1j))
C("logaddexp", lambda xp, f: f(xp.array([-1000.0, 1000.0, 710.0, -745.0, 3.0]), xp.array([-1000.5, 999.0, 710.0, -745.0, 3.0])),
  lambda xp, f: f(xp.array([-100.0, 88.0, 3.0, 0.1], dtype="float32"), xp.array([-100.5, 87.0, 3.0, 0.2], dtype="float32")),
  lambda xp, f: f(xp.linspace(-30, 30, 101), xp.linspace(25, -35, 101)),
  lambda xp, f: f(xp.linspace(-30, 30, 101).astype("float32"), xp.linspace(25, -35, 101).astype("float32")))
C("logaddexp2", lambda xp, f: f(xp.array([-1000.0, 1000.0, 1023.0, -1074.0, 3.0]), xp.array([-1000.5, 999.0, 1023.0, -1074.0, 3.0])),
  lambda xp, f: f(xp.linspace(-30, 30, 4001), xp.linspace(25, -35, 4001)),
  lambda xp, f: f(xp.linspace(-30, 30, 4001).astype("float16"), xp.linspace(25, -35, 4001).astype("float16")))
C("copysign", lambda xp, f: f(xp.array([1.0, float("nan"), float("inf"), 0.0]), xp.array([-0.0, -1.0, -xp.array(float("nan")), -5e-324])),
  lambda xp, f: ew_signs(f(xp.array([float("nan"), 0.0, 2.0]), xp.array([-1.0, -0.0, -xp.array(float("nan"))]))))
C("nextafter", lambda xp, f: f(xp.array([0.0, -0.0, 0.0, 1.0, 1.0, float("inf"), 1.7976931348623157e308, 5e-324, -5e-324]),
                                xp.array([-0.0, 0.0, -1.0, 2.0, 0.0, 0.0, float("inf"), 0.0, 0.0])),
  lambda xp, f: f(xp.array([1.0, 3.4028235e38, 1e-45, 0.0], dtype="float32"), xp.array([2.0, float("inf"), 0.0, -1.0], dtype="float32")),
  lambda xp, f: ew_signs(f(xp.array([0.0, -0.0, 5e-324, -5e-324]), xp.array([-0.0, 0.0, 0.0, 0.0]))))
C("heaviside", lambda xp, f: f(xp.array([-1.5, 0.0, -0.0, 2.0, float("nan")]), 0.5), lambda xp, f: f(0.0, float("nan")))

EW_POWERS = [2, -1, 0, 3, 10, -5, 1, 2, 1100, -1100, 60, 100, -2000, 5, 1, 1]
for ew_dt in EW_FLOAT_DTYPES:
    C("ldexp",
      lambda xp, f, dt=ew_dt: f(xp.array(EW_FLOATS, dtype=dt), xp.array(EW_POWERS)),
      lambda xp, f, dt=ew_dt: f(xp.reshape(xp.array(EW_FLOATS[:12], dtype=dt), (3, 4)), xp.array(EW_POWERS[:4], dtype="int32")),
      lambda xp, f, dt=ew_dt: f(xp.reshape(xp.array(EW_FLOATS[:12], dtype=dt), (2, 3, 2)), xp.array([[3], [-2], [0]], dtype="int8")),
      lambda xp, f, dt=ew_dt: f(xp.array(-1.5, dtype=dt), xp.array(3)),
      lambda xp, f, dt=ew_dt: f(xp.array(EW_FLOATS, dtype=dt), 4),
      lambda xp, f, dt=ew_dt: f(2.5, xp.array(EW_POWERS)),
      lambda xp, f, dt=ew_dt: f(xp.zeros((2, 0), dtype=dt), xp.ones((1,), dtype="int64")))
C("ldexp",
  lambda xp, f: f(xp.array([1.5, -2.0, 0.1]), xp.array([3, -2, 1024], dtype="int32")),
  lambda xp, f: f(xp.array([1.5, -2.0, 0.1], dtype="float32"), xp.array([3, -2, 127], dtype="int8")),
  lambda xp, f: f(xp.array([1, -2, 3], dtype="int8"), xp.array([3, -2, 1], dtype="int8")),
  lambda xp, f: f(xp.array([1, -2, 3]), xp.array([[3], [-2]])),
  lambda xp, f: f(xp.array([True, False]), xp.array([True, True])),
  lambda xp, f: f(1.5, 2), lambda xp, f: f(3, 2), lambda xp, f: f(xp.array([1.0, -1.0, 5e-324]), xp.array([2000, 5000, 2000])),
  lambda xp, f: f(xp.array([1.0, 3.0]), xp.array([-1074, -1075])),
  lambda xp, f: f(xp.array([1.0, 3.0, 1.0], dtype="float32"), xp.array([-149, -150, 128])),
  lambda xp, f: f(xp.zeros((0, 3)), xp.zeros((3,), dtype="int64")))
R("ldexp", lambda xp, f: f(xp.array([1.0]), xp.array([1.0])), lambda xp, f: f(1.0, 2.0),
  lambda xp, f: f(xp.array([1.0]), xp.array([1], dtype="uint64")), lambda xp, f: f(xp.zeros(2), xp.zeros(3, dtype="int64")),
  lambda xp, f: f(1j, 2))

# ---- functions that keep whole numbers whole
for ew_name in ("fmod", "divmod", "fmax", "fmin"):
    ew_two(ew_name)
    ew_two(ew_name, EW_WHOLES, EW_OTHERS, ["int64", "int32", "int8"])
    ew_two(ew_name, [0, 1, 2, 7, 100, 255, 128, 3, 9, 10, 11, 12], [3, 0, 5, 2, 7, 12, 128, 200, 1, 18, 45, 1], ["uint8"])
    ew_two(ew_name, [True, False] * 6, [True, True, False] * 4, ["bool"])
    ew_mixed(ew_name)
    R(ew_name, lambda xp, f: f(xp.zeros(2), xp.zeros(3)))
    C(ew_name, lambda xp, f: ew_type_error(f, "a", 1.0))
C("fmod", lambda xp, f: f(xp.array([-7, 7, -7, 7, 0, -9223372036854775807 - 1]), xp.array([3, -3, -3, 3, 5, -1])),
  lambda xp, f: f(xp.array([5.5, -5.5, 1e300, -1e-20, 7.0]), xp.array([2.0, 2.0, 7.0, 1.0, float("inf")])),
  lambda xp, f: f(xp.array([5.5, -5.5, 1e30, -1e-20, 0.1], dtype="float32"), xp.array([2.0, 2.0, 7.0, 1.0, 0.03], dtype="float32")),
  lambda xp, f: ew_signs(f(xp.array([-4.0, 4.0, -0.0]), xp.array([2.0, -2.0, 1.0]))))
C("fmax", lambda xp, f: f(xp.array([float("nan"), 1.0, float("nan")]), xp.array([2.0, float("nan"), float("nan")])))
C("fmin", lambda xp, f: f(xp.array([float("nan"), 1.0, float("nan")]), xp.array([2.0, float("nan"), float("nan")])))
C("divmod", lambda xp, f: f(7, 2), lambda xp, f: f(-7.5, 2))

ew_two("float_power", [0.0, 1.0, -1.5, 2.5, 0.1, 100.0, -7.0, 4.0, 2.0, 9.0, -0.0, float("inf"), float("nan")],
       [2.0, -1.0, 2.0, 0.5, 3.0, -0.5, 3.0, 0.5, 10.0, -2.0, -1.0, 0.0, 0.0])
ew_two("float_power", [0, 1, -1, 2, 7, -8, 10, 3, 5, 12, 30, 64], [3, 0, 5, -2, 7, 2, -1, -3, 1, 3, 2, -1], ["int64", "int32", "int8"])
ew_mixed("float_power")
C("float_power", lambda xp, f: f(xp.array([1 + 2j, -1j]), 2), lambda xp, f: f(2, 0.5))
R("float_power", lambda xp, f: f(xp.zeros(2), xp.zeros(3)), lambda xp, f: f("a", 1.0))
ew_two("pow", [0.0, 1.0, -1.5, 2.5, 0.1, 100.0, -7.0, 4.0, 2.0, 9.0, -0.0, float("inf"), float("nan")],
       [2.0, -1.0, 2.0, 0.5, 3.0, -0.5, 3.0, 0.5, 10.0, -2.0, -1.0, 0.0, 0.0])
C("pow", lambda xp, f: f(xp.array([1, 2, 3]), 2), lambda xp, f: f(2, 10))
R("pow", lambda xp, f: f(xp.array([1, 2, 3]), -2))

# ---- whole-number functions
for ew_name in ("gcd", "lcm"):
    ew_two(ew_name, EW_WHOLES, EW_OTHERS, ["int64", "int32", "int16", "int8"])
    ew_two(ew_name, [0, 1, 2, 7, 100, 255, 128, 3, 9, 10, 11, 12], [3, 0, 5, 2, 7, 12, 128, 200, 1, 18, 45, 1], ["uint8", "uint64"])
    C(ew_name,
      lambda xp, f: f(xp.array([12, 18, -30, 0, 0, 17]), xp.array([18, 12, 45, 5, 0, 5])),
      lambda xp, f: f(12, 18), lambda xp, f: f(xp.array([4, 6, 8], dtype="int8"), 6),
      lambda xp, f: f(xp.array([4, 6, 8], dtype="int8"), xp.array([6, 4, 12], dtype="uint8")),
      lambda xp, f: f(xp.array([True, False]), xp.array([4, 6], dtype="int8")),
      lambda xp, f: f(xp.array([-9223372036854775807 - 1, 9223372036854775807]), xp.array([6, 7])),
      lambda xp, f: f([12, 20], [[8], [50]]),
      lambda xp, f: ew_type_error(f, xp.array([1.0]), xp.array([2.0])),
      lambda xp, f: ew_type_error(f, xp.array([True]), xp.array([False])),
      lambda xp, f: ew_type_error(f, 1.5, 2))
    R(ew_name, lambda xp, f: f(xp.array([1, 2]), xp.array([1, 2, 3])))
for ew_name in ("left_shift", "right_shift", "bitwise_left_shift", "bitwise_right_shift"):
    ew_two(ew_name, EW_WHOLES, [3, 0, 5, 2, 7, 1, 1, 7, 1, 8, 9, -1], ["int64", "int32", "int16", "int8"])
    ew_two(ew_name, [0, 1, 2, 7, 100, 255, 128, 3, 9, 10, 11, 12], [3, 0, 5, 2, 7, 1, 7, 8, 1, 9, 200, 1], ["uint8", "uint64"])
    ew_two(ew_name, [True, False] * 6, [True, True, False] * 4, ["bool"])
    C(ew_name,
      lambda xp, f: f(xp.array([1, -1, 5, -9223372036854775807 - 1, 9223372036854775807]), xp.array([62, 63, 64, 63, 63])),
      lambda xp, f: f(xp.array([1, -1, 5, -8, 127], dtype="int8"), xp.array([6, 7, 8, -1, 7], dtype="int8")),
      lambda xp, f: f(xp.array([1, 255, 5, 128], dtype="uint8"), xp.array([7, 7, 8, 9], dtype="uint8")),
      lambda xp, f: f(xp.array([1, 2**63, 2**64 - 1], dtype="uint64"), xp.array([63, 63, 64], dtype="uint64")),
      lambda xp, f: f(5, 2), lambda xp, f: f(xp.array([4, 6, 8], dtype="int8"), 2),
      lambda xp, f: f(xp.array([4, 6, 8], dtype="int8"), xp.array([1, 2, 3], dtype="uint8")),
      lambda xp, f: f(True, True), lambda xp, f: f([1, 2], [[1], [2]]))
    R(ew_name, lambda xp, f: f(xp.array([1.0]), xp.array([1])), lambda xp, f: f(1, 1.5),
      lambda xp, f: f(xp.array([1, 2]), xp.array([1, 2, 3])),
      lambda xp, f: f(xp.array([1], dtype="uint64"), xp.array([1], dtype="int64")))
for ew_name in ("invert", "bitwise_not", "bitwise_invert", "bitwise_count"):
    ew_one(ew_name, EW_WHOLES, ["int64", "int32", "int16", "int8"])
    ew_one(ew_name, [0, 1, 2, 7, 100, 255, 128, 3, 9, 10, 11, 12], ["uint8", "uint16", "uint64"])
    ew_one(ew_name, [True, False] * 6, ["bool"])
    C(ew_name, lambda xp, f: f(5), lambda xp, f: f(-1), lambda xp, f: f(True), lambda xp, f: f([1, 2, 255]),
      lambda xp, f: f(xp.array([-9223372036854775807 - 1, 9223372036854775807, -1])),
      lambda xp, f: f(xp.array([2**64 - 1, 2**63, 0], dtype="uint64")))
    R(ew_name, lambda xp, f: f(1.5), lambda xp, f: f(xp.array([1.0, 2.0])), lambda xp, f: f("a"), lambda xp, f: f(1j))

# ---- complex conjugate
for ew_name in ("conj", "conjugate"):
    ew_one(ew_name)
    ew_one(ew_name, EW_WHOLES, ["int64", "int32", "int8"])
    ew_one(ew_name, [True, False] * 6, ["bool"])
    C(ew_name,
      lambda xp, f: f(xp.array([1 + 2j, -3.5j, 0j, complex(float("inf"), -0.0), complex(float("nan"), 2.0)])),
      lambda xp, f: f(xp.array([[1 + 2j, -3.5j], [2.5, -1 - 1j]], dtype="complex64")),
      lambda xp, f: f(1 + 2j), lambda xp, f: f(2.5), lambda xp, f: f(3), lambda xp, f: f(True),
      lambda xp, f: f(xp.array(1 - 1j)), lambda xp, f: f(xp.zeros((0, 2), dtype="complex128")),
      lambda xp, f: ew_signs(f(xp.array([1 + 0j, 1 - 0j])).imag))
    R(ew_name, lambda xp, f: f("a"))

# ---- names that are other names
C("acos", lambda xp, f: f(xp.array([-1.0, 0.0, 0.5, 1.0, 2.0])), lambda xp, f: f(0.5), lambda xp, f: f(xp.array([0.5], dtype="float32")))
C("asin", lambda xp, f: f(xp.array([-1.0, 0.0, 0.5, 1.0, 2.0])), lambda xp, f: f(0.5), lambda xp, f: f(xp.array([0.5], dtype="float32")))
C("atan", lambda xp, f: f(xp.array([-1.0, 0.0, 0.5, 1e300, float("inf")])), lambda xp, f: f(0.5), lambda xp, f: f(xp.array([1, 2])))
C("atan2", lambda xp, f: f(xp.array([-1.0, 0.0, 0.5, -0.0]), xp.array([2.0, -1.0, 0.0, -1.0])), lambda xp, f: f(1.0, -1.0),
  lambda xp, f: f(xp.array([[1.0], [2.0]], dtype="float32"), xp.array([1.0, -2.0, 0.0], dtype="float32")))
R("atan2", lambda xp, f: f(xp.zeros(2), xp.zeros(3)))
R("acos", lambda xp, f: f("a"))
R("asin", lambda xp, f: f("a"))
R("atan", lambda xp, f: f("a"))

# ---- limits of the number types
EW_FINFO = ("bits eps epsneg max min tiny smallest_normal smallest_subnormal precision resolution "
            "maxexp minexp nexp nmant iexp machep negep dtype").split()
for ew_dt in ("float64", "float32", "float16"):
    C("finfo", lambda xp, f, dt=ew_dt: [getattr(f(dt), name) for name in EW_FINFO],
      lambda xp, f, dt=ew_dt: [getattr(f(xp.dtype(dt)), name) for name in EW_FINFO],
      lambda xp, f, dt=ew_dt: (repr(f(dt)), str(f(dt))),
      lambda xp, f, dt=ew_dt: f(xp.zeros(1, dtype=dt)[0]).max,
      lambda xp, f, dt=ew_dt: f(getattr(xp, dt)).eps)
C("finfo", lambda xp, f: f(float).dtype, lambda xp, f: f(1.5).eps, lambda xp, f: f(complex).max, lambda xp, f: f(1j).dtype,
  lambda xp, f: f("complex64").dtype, lambda xp, f: f(xp.float64) is f(float), lambda xp, f: f("f4") is f(xp.float32),
  lambda xp, f: f(xp.complex128) is f(xp.float64))
R("finfo", lambda xp, f: f(xp.int64), lambda xp, f: f(int), lambda xp, f: f(None), lambda xp, f: f("abc"),
  lambda xp, f: f(xp.bool_), lambda xp, f: f(1), lambda xp, f: f([1.0]))
for ew_dt in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
    C("iinfo", lambda xp, f, dt=ew_dt: [getattr(f(dt), name) for name in "min max bits kind key dtype".split()],
      lambda xp, f, dt=ew_dt: (repr(f(xp.dtype(dt))), str(f(getattr(xp, dt)))),
      lambda xp, f, dt=ew_dt: f(xp.zeros(1, dtype=dt)[0]).max)
C("iinfo", lambda xp, f: f(int).max, lambda xp, f: f(7).min, lambda xp, f: type(f(int).max).__name__)
R("iinfo", lambda xp, f: f(float), lambda xp, f: f(1.5), lambda xp, f: f(xp.float32), lambda xp, f: f(xp.bool_), lambda xp, f: f("abc"))

# ---- whole numbers as strings
C("base_repr",
  lambda xp, f: [f(n) for n in (0, 1, 5, 255, -6, 2**70)], lambda xp, f: [f(n, 16) for n in (0, 10, 255, -4096)],
  lambda xp, f: [f(n, 36, 3) for n in (0, 35, 36, -1295)], lambda xp, f: f(0, padding=2), lambda xp, f: f(7, base=3, padding=1),
  lambda xp, f: f(xp.array(10)[()], 5), lambda xp, f: f(6.9), lambda xp, f: f(-0.5))
R("base_repr", lambda xp, f: f(5, 37), lambda xp, f: f(5, 1), lambda xp, f: f("a"))
C("binary_repr",
  lambda xp, f: [f(n) for n in (0, 1, 5, 255, -6, -1, 2**70)], lambda xp, f: [f(n, 8) for n in (0, 1, 5, 255, -6, -1, -128, 127)],
  lambda xp, f: [f(n, width=w) for n, w in ((0, 0), (0, 3), (-1, 1), (-2, 2), (-3, 3), (-128, 8), (-129, 9), (3, 2), (-5, 4))],
  lambda xp, f: f(xp.array(10)[()], 6), lambda xp, f: f(True), lambda xp, f: f(-3, 20))
R("binary_repr", lambda xp, f: f(5, 2), lambda xp, f: f(-5, 3), lambda xp, f: f(1.5), lambda xp, f: f("a"), lambda xp, f: f(-128, 7))


# ================================================================ statistics

NAN, INF = float("nan"), float("inf")


def st_case(name, case, close=0.0):
    """Add one case of a grid: under R when NumPy itself raises for it, under C otherwise."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            case(numpy, getattr(numpy, name))
        except Exception:
            R(name, case)
        else:
            C(name, case, close=close)


# a spread of inputs: dtypes, dimensions, NaN and inf, all-NaN slices, empty arrays
ST_DATA = {
    "f64": lambda xp: xp.array([[1.5, NAN, 3.0, -2.0], [NAN, NAN, NAN, NAN], [4.0, 0.5, INF, 1.0]]),
    "f64b": lambda xp: xp.array([[0.1, 0.7, 0.3, 0.2, 0.9], [1.1, -4.5, 2.5, 1e-3, 7.0]]),
    "f32": lambda xp: xp.array([[1.5, NAN, 3.25], [-INF, 0.1, 2.0]], dtype=xp.float32),
    "i64": lambda xp: xp.array([[3, -1, 4], [1, -5, 9], [2, 6, 5], [3, 5, 8]]),
    "i32": lambda xp: xp.array([7, 3, 3, 9, -2, 0, 11], dtype=xp.int32),
    "bool": lambda xp: xp.array([[True, False, True], [False, False, True]]),
    "0d": lambda xp: xp.array(2.5),
    "0dnan": lambda xp: xp.array(NAN),
    "1d": lambda xp: xp.array([2.0, NAN, -1.0, 8.0, 0.25, NAN, 3.0]),
    "1dodd": lambda xp: xp.array([5.0, 1.0, 4.0, 2.0, 3.0]),
    "allnan": lambda xp: xp.array([NAN, NAN]),
    "3d": lambda xp: xp.where(xp.arange(24).reshape(2, 3, 4) % 5 == 0, NAN, xp.arange(24.0).reshape(2, 3, 4) * 0.37 - 3),
    "3df32": lambda xp: (xp.arange(60).reshape(3, 4, 5) % 7 * 1.3).astype(xp.float32),
    "empty": lambda xp: xp.zeros((0,)),
    "empty2": lambda xp: xp.zeros((2, 0)),
    "list": lambda xp: [[1.0, NAN], [3.0, 4.0]],
}
ST_AXES = (None, 0, 1, -1, -2, 2, (0, 1), (0, -1), (0, 0), 3)

for st_name in ("nanmin", "nanmax", "nansum", "nanprod", "nanmean", "nanvar", "nanstd", "nanmedian"):
    for st_make, st_axis, st_keep in itertools.product(ST_DATA.values(), ST_AXES, (None, True, False)):
        st_kw = {} if st_keep is None else {"keepdims": st_keep}
        st_case(st_name, lambda xp, f, make=st_make, axis=st_axis, kw=st_kw: f(make(xp), axis=axis, **kw))
for st_name in ("nanargmin", "nanargmax"):
    for st_make, st_axis, st_keep in itertools.product(ST_DATA.values(), (None, 0, 1, -1, 2, 3), (None, True)):
        st_kw = {} if st_keep is None else {"keepdims": st_keep}
        st_case(st_name, lambda xp, f, make=st_make, axis=st_axis, kw=st_kw: f(make(xp), axis=axis, **kw))
for st_name in ("nancumsum", "nancumprod"):
    for st_make, st_axis in itertools.product(ST_DATA.values(), (None, 0, 1, -1, 2, 3)):
        st_case(st_name, lambda xp, f, make=st_make, axis=st_axis: f(make(xp), axis=axis))
        st_case(st_name, lambda xp, f, make=st_make, axis=st_axis: f(make(xp), axis, xp.float32))
    C(st_name,
      lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.int32), dtype=xp.float64),
      lambda xp, f: (o := xp.zeros(3), f(xp.array([1.0, NAN, 3.0]), out=o), o)[-1],
      lambda xp, f: f(3.0), lambda xp, f: f(NAN))


def st_out(xp, f, a, shape, dtype=None, **kw):
    """Call f with an out array of the given shape; give back what it returned and the array."""
    out = xp.zeros(shape, dtype=dtype or xp.float64)
    return f(a, out=out, **kw), out


# dtype=, out=, initial=, where=: the sums are short, so masking and casting first rounds as NumPy's own loops do
for st_name in ("nansum", "nanprod"):
    C(st_name,
      lambda xp, f: f(ST_DATA["f64"](xp), axis=1, dtype=xp.float32),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=0, dtype=xp.float64),
      lambda xp, f: f(ST_DATA["i32"](xp)),
      lambda xp, f: f(ST_DATA["i32"](xp), dtype=xp.int32),
      lambda xp, f: f(ST_DATA["bool"](xp), axis=0),
      lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (3,), axis=1),
      lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (3, 1), axis=1, keepdims=True),
      lambda xp, f: f(ST_DATA["f64b"](xp), initial=10.5),
      lambda xp, f: f(ST_DATA["f64b"](xp), axis=0, initial=0.1),
      lambda xp, f: f(ST_DATA["f64b"](xp), axis=1, initial=0.1, keepdims=True),
      lambda xp, f: f(ST_DATA["f64b"](xp), axis=-1, initial=3),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=1, initial=2),
      lambda xp, f: f(ST_DATA["i64"](xp), initial=2.5),
      lambda xp, f: f(ST_DATA["empty"](xp), initial=4.0),
      lambda xp, f: f(ST_DATA["3d"](xp), axis=(0, 2), initial=0.7),
      lambda xp, f: f(ST_DATA["3d"](xp), axis=(0, 1), initial=0.7),
      lambda xp, f: f(ST_DATA["3d"](xp), axis=(1, 2), initial=0.7, keepdims=True),
      lambda xp, f: f(ST_DATA["3d"](xp), axis=1, initial=0.7),
      lambda xp, f: f(ST_DATA["3df32"](xp) + 0.1, axis=(2, 0), initial=0.7),
      lambda xp, f: f(xp.sin(xp.arange(3000.0)) + 1, initial=0.3),
      lambda xp, f: f((xp.sin(xp.arange(3000.0)) + 1).reshape(3, 1000), axis=1, initial=0.3),
      lambda xp, f: f((xp.sin(xp.arange(3000.0)) + 1).reshape(3, 1000), axis=0, initial=0.3),
      lambda xp, f: f((xp.sin(xp.arange(3000.0)) + 1).reshape(3, 10, 100), axis=(0, 2), initial=0.3),
      lambda xp, f: f((xp.sin(xp.arange(3000.0)) + 1).reshape(30, 100, 1), axis=0, initial=0.3),
      lambda xp, f: f((xp.sin(xp.arange(3000.0)) + 1).reshape(3000, 1), axis=0, initial=0.3, keepdims=True),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=0, where=ST_DATA["i64"](xp) > 2, keepdims=True),
      lambda xp, f: f(5), lambda xp, f: f(NAN), lambda xp, f: f([]))
    # where=: the elements left out are summed as zeros (or multiplied as ones), which rounds differently in the last bit
    C(st_name,
      lambda xp, f: f(ST_DATA["f64"](xp), axis=1, where=xp.array([True, False, True, True])),
      lambda xp, f: f(ST_DATA["f64"](xp), where=ST_DATA["f64"](xp) > 1, initial=2.0),
      lambda xp, f: f(xp.sin(xp.arange(300.0)) + 1.5, where=xp.arange(300) % 7 != 3), close=1e-13)
for st_name in ("nanmin", "nanmax"):
    C(st_name,
      lambda xp, f: f(ST_DATA["f64"](xp), axis=1, initial=2.0),
      lambda xp, f: f(ST_DATA["f64"](xp), axis=0, initial=-100.0, keepdims=True),
      lambda xp, f: f(ST_DATA["f32"](xp), initial=0.1),
      lambda xp, f: f(ST_DATA["f32"](xp), axis=1, initial=xp.array(0.1)[()]),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=1, initial=4),
      lambda xp, f: f(ST_DATA["i64"](xp), initial=2.5),
      lambda xp, f: f(ST_DATA["allnan"](xp), initial=3.0),
      lambda xp, f: f(ST_DATA["allnan"](xp), initial=NAN),
      lambda xp, f: f(ST_DATA["1d"](xp), initial=NAN),
      lambda xp, f: f(ST_DATA["empty"](xp), initial=1.0),
      lambda xp, f: f(ST_DATA["f64"](xp), axis=1, where=xp.array([True, False, True, True]), initial=2.5),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=0, where=ST_DATA["i64"](xp) > 2, initial=4),
      lambda xp, f: f(ST_DATA["f64"](xp), where=xp.array(False), initial=7.0),
      lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (4,), axis=0),
      lambda xp, f: st_out(xp, f, ST_DATA["i64"](xp), (4, 1), xp.int64, axis=1, keepdims=True),
      lambda xp, f: f(7), lambda xp, f: f(xp.array([INF, -INF, NAN])), lambda xp, f: f(xp.array([[True, False]]), axis=1))
    R(st_name, lambda xp, f: f(ST_DATA["f64"](xp), where=xp.array([True, False, True, True])),
      lambda xp, f: f(ST_DATA["i64"](xp), where=ST_DATA["i64"](xp) > 2),
      lambda xp, f: f(xp.zeros((0, 3)), axis=0))
for st_name in ("nanargmin", "nanargmax"):
    C(st_name,
      lambda xp, f: st_out(xp, f, ST_DATA["f64b"](xp), (5,), xp.int64, axis=0),
      lambda xp, f: f(xp.array([[NAN, 2.0, 2.0], [1.0, NAN, 1.0]]), axis=1),
      lambda xp, f: f(xp.array([INF, NAN, INF])), lambda xp, f: f(xp.array([-INF, NAN, -INF])),
      lambda xp, f: f(4.0), lambda xp, f: f(xp.array([3, 1, 1, 3], dtype=xp.int32)))
    R(st_name, lambda xp, f: f(xp.array([[NAN, NAN], [1.0, 2.0]]), axis=1), lambda xp, f: f(NAN),
      lambda xp, f: f(xp.array([[NAN, 1.0], [NAN, 2.0]]), axis=0, keepdims=True))
C("nanmean",
  lambda xp, f: f(ST_DATA["f64"](xp), axis=1, dtype=xp.float32),
  lambda xp, f: f(ST_DATA["f32"](xp), axis=0, dtype=xp.float64),
  lambda xp, f: f(ST_DATA["i64"](xp), axis=0, dtype=xp.float32),
  lambda xp, f: f(ST_DATA["i32"](xp), dtype=xp.float32),
  lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (4,), axis=0),
  lambda xp, f: st_out(xp, f, ST_DATA["f32"](xp), (2, 1), xp.float32, axis=-1, keepdims=True),
  lambda xp, f: st_out(xp, f, ST_DATA["i64"](xp), (3,), axis=0),
  lambda xp, f: f(ST_DATA["f32"](xp), axis=0, where=xp.array([[True], [False]]), keepdims=True),
  lambda xp, f: f(ST_DATA["i64"](xp), axis=1, where=ST_DATA["i64"](xp) > 2),
  lambda xp, f: f(ST_DATA["i64"](xp), where=xp.array(False)),
  lambda xp, f: f(ST_DATA["bool"](xp), axis=0, where=xp.array([True, False, True])),
  lambda xp, f: f(7), lambda xp, f: f(xp.array([INF, -INF])), lambda xp, f: f(xp.array([INF, 1.0, NAN])))
C("nanmean",        # where=: the elements left out are summed as zeros, which rounds differently in the last bit
  lambda xp, f: f(ST_DATA["f64"](xp), axis=1, where=xp.array([True, False, True, True])),
  lambda xp, f: f(ST_DATA["f64"](xp), where=ST_DATA["f64"](xp) > 1),
  lambda xp, f: f(xp.sin(xp.arange(300.0)) + 1.5, where=xp.arange(300) % 7 != 3), close=1e-13)
R("nanmean",
  lambda xp, f: f(ST_DATA["f64"](xp), dtype=xp.int64),
  lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (4,), xp.int64, axis=0),
  lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (5,), axis=0))
for st_name in ("nanvar", "nanstd"):
    C(st_name,
      lambda xp, f: f(ST_DATA["f64"](xp), axis=1, ddof=1),
      lambda xp, f: f(ST_DATA["f64"](xp), axis=0, ddof=1, keepdims=True),
      lambda xp, f: f(ST_DATA["f64"](xp), ddof=20),
      lambda xp, f: f(ST_DATA["f64b"](xp), axis=1, ddof=0.5),
      lambda xp, f: f(ST_DATA["f64b"](xp), axis=1, correction=1),
      lambda xp, f: f(ST_DATA["f32"](xp), axis=0, dtype=xp.float64),
      lambda xp, f: f(ST_DATA["f32"](xp), ddof=1),
      lambda xp, f: f(ST_DATA["f64"](xp), axis=1, dtype=xp.float32),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=0, ddof=1),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=1, ddof=3),
      lambda xp, f: f(ST_DATA["i64"](xp), ddof=50),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=0, dtype=xp.float32, keepdims=True),
      lambda xp, f: f(ST_DATA["i32"](xp), correction=1),
      lambda xp, f: f(ST_DATA["bool"](xp), axis=1, ddof=1),
      lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (4,), axis=0),
      lambda xp, f: st_out(xp, f, ST_DATA["i64"](xp), (4, 1), axis=1, keepdims=True),
      lambda xp, f: f(ST_DATA["f64b"](xp), axis=1, mean=xp.array([[0.5], [1.0]])),
      lambda xp, f: f(ST_DATA["f64"](xp), axis=0, mean=xp.array([[2.0, 0.5, 3.0, 0.0]]), keepdims=True),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=1, mean=xp.array([[2.0], [1.0], [4.0], [5.0]])),
      lambda xp, f: f(xp.array([1.0, NAN]), ddof=1), lambda xp, f: f(xp.array([1, 2]), ddof=3),
      lambda xp, f: f(7), lambda xp, f: f(xp.array([INF, 1.0])))
    C(st_name,      # where=: the elements left out are summed as zeros, which rounds differently in the last bit
      lambda xp, f: f(ST_DATA["f64"](xp), axis=1, where=xp.array([True, False, True, True])),
      lambda xp, f: f(ST_DATA["f64"](xp), where=ST_DATA["f64"](xp) > 1, ddof=1),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=1, where=ST_DATA["i64"](xp) > 2),
      lambda xp, f: f(ST_DATA["i64"](xp), axis=0, where=ST_DATA["i64"](xp) > 2, ddof=1, keepdims=True),
      lambda xp, f: f(xp.sin(xp.arange(300.0)) + 1.5, where=xp.arange(300) % 7 != 3), close=1e-13)
    R(st_name,
      lambda xp, f: f(ST_DATA["f64"](xp), ddof=1, correction=1),
      lambda xp, f: f(ST_DATA["i64"](xp), ddof=1, correction=1),
      lambda xp, f: f(ST_DATA["f64"](xp), dtype=xp.int64),
      lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (4,), xp.int32, axis=0))
C("nanmedian",
  lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (4,), axis=0),
  lambda xp, f: st_out(xp, f, ST_DATA["f64"](xp), (3, 1), axis=1, keepdims=True),
  lambda xp, f: st_out(xp, f, ST_DATA["1d"](xp), ()),
  lambda xp, f: f(ST_DATA["1d"](xp), overwrite_input=True),
  lambda xp, f: f(xp.array([[1e308, 1.7e308, NAN], [1.7e308, NAN, NAN]]), axis=1),
  lambda xp, f: f(xp.array([1.7e308, NAN, 1.6e308])),
  lambda xp, f: f(xp.array([-INF, INF])), lambda xp, f: f(xp.array([[INF, INF, NAN, 1.0]]), axis=1),
  lambda xp, f: f(xp.where(xp.arange(1400) % 9 == 0, NAN, xp.arange(1400.0) * 0.7 % 13).reshape(2, 700), axis=1),
  lambda xp, f: f(xp.where(xp.arange(1400) % 9 == 0, NAN, xp.arange(1400.0) * 0.7 % 13).reshape(2, 700), axis=0),
  lambda xp, f: f(xp.arange(11, dtype=xp.int32).reshape(1, 11) * 3 % 7, axis=1),
  lambda xp, f: f(xp.array([[2 ** 62, 2 ** 62 + 2], [1, 4]]), axis=1),
  lambda xp, f: f(7), lambda xp, f: f(xp.array([True, True, False])))

# quantiles: every method on every kind of input and of q
ST_METHODS = ("inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf", "hazen",
              "weibull", "linear", "median_unbiased", "normal_unbiased", "lower", "higher", "midpoint", "nearest")
ST_Q = {
    "half": lambda xp: 0.5, "zero": lambda xp: 0, "one": lambda xp: 1.0, "float": lambda xp: 0.37,
    "list": lambda xp: [0.0, 0.25, 0.5, 0.9, 1.0], "f32": lambda xp: xp.array([0.1, 0.5, 0.75], dtype=xp.float32),
    "0d": lambda xp: xp.array(0.3), "2d": lambda xp: xp.array([[0.2, 0.4], [0.6, 1.0]]), "empty": lambda xp: xp.zeros(0),
    "scalar": lambda xp: xp.array([0.75])[0],
}
ST_QDATA = {name: ST_DATA[name] for name in ("f64", "f64b", "f32", "i64", "i32", "0d", "1d", "1dodd", "3d", "3df32", "list")}
for st_name, st_scale in (("quantile", 1), ("percentile", 100), ("nanquantile", 1), ("nanpercentile", 100)):
    for st_make, st_q, st_method in itertools.product(ST_QDATA.values(), ST_Q.values(), ST_METHODS):
        for st_axis in (None, 0, -1):
            st_case(st_name, lambda xp, f, make=st_make, q=st_q, method=st_method, axis=st_axis, scale=st_scale:
                    f(make(xp), xp.asarray(q(xp)) * scale if scale != 1 and not isinstance(q(xp), (int, float))
                      else q(xp) * scale, axis=axis, method=method))
    for st_make, st_axis, st_keep in itertools.product(ST_DATA.values(), ST_AXES, (None, True)):
        st_kw = {} if st_keep is None else {"keepdims": st_keep}
        st_case(st_name, lambda xp, f, make=st_make, axis=st_axis, kw=st_kw, scale=st_scale:
                f(make(xp), 0.3 * scale, axis=axis, **kw))
        st_case(st_name, lambda xp, f, make=st_make, axis=st_axis, kw=st_kw, scale=st_scale:
                f(make(xp), [0.3 * scale, 0.5 * scale], axis=axis, method="higher", **kw))
    C(st_name,
      lambda xp, f, s=st_scale: st_out(xp, f, ST_DATA["f64b"](xp), (5,), q=0.4 * s, axis=0),
      lambda xp, f, s=st_scale: st_out(xp, f, ST_DATA["f64b"](xp), (2, 1, 5), q=[0.4 * s, 0.5 * s], axis=0, keepdims=True),
      lambda xp, f, s=st_scale: st_out(xp, f, ST_DATA["f64b"](xp), (), q=0.4 * s),
      lambda xp, f, s=st_scale: st_out(xp, f, ST_DATA["i64"](xp), (4,), q=0.5 * s, axis=1, method="lower"),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 0.5 * s, overwrite_input=True),
      lambda xp, f, s=st_scale: f(xp.array([1.0, INF, INF, 2.0]), [0.2 * s, 0.9 * s]),
      lambda xp, f, s=st_scale: f(xp.array([-INF, INF]), 0.5 * s),
      lambda xp, f, s=st_scale: f(xp.array([3, 1, 2]), xp.array([0, 1]) * s),
      lambda xp, f, s=st_scale: f(xp.array([3, 1, 2]), 1 * s),
      lambda xp, f, s=st_scale: f(xp.array([[NAN, NAN], [1.5, 2.5]], dtype=xp.float32), xp.array([0.65 * s])[0], axis=1),
      lambda xp, f, s=st_scale: f(xp.array([[1.5, 2.5], [NAN, NAN]], dtype=xp.float32), xp.array([0.65 * s])[0], axis=1),
      lambda xp, f, s=st_scale: f(xp.array([[NAN, 3.5], [1.5, 2.5]], dtype=xp.float32), xp.array(0.65 * s), axis=0),
      # weights, for the one method that takes them
      lambda xp, f, s=st_scale: f(xp.array([4.0, 1.0, 3.0, 2.0]), 0.5 * s, weights=[1, 2, 3, 4], method="inverted_cdf"),
      lambda xp, f, s=st_scale: f(xp.array([4.0, 1.0, 3.0, 2.0]), [0.0, 0.3 * s, 1.0 * s], weights=[0, 2, 0.5, 4],
                                  method="inverted_cdf"),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 0.6 * s, axis=1, weights=xp.arange(10.0).reshape(2, 5) % 4,
                                  method="inverted_cdf"),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 0.6 * s, weights=xp.arange(10.0).reshape(2, 5) % 4,
                                  method="inverted_cdf"),
      lambda xp, f, s=st_scale: f(ST_DATA["f64"](xp), [0.5 * s, 0.1 * s], axis=1, weights=xp.arange(12.0).reshape(3, 4) % 5,
                                  method="inverted_cdf"),
      lambda xp, f, s=st_scale: f(ST_DATA["f32"](xp), xp.array([0.5 * s], dtype=xp.float32), axis=0,
                                  weights=xp.arange(6.0).reshape(2, 3) + 1, method="inverted_cdf", keepdims=True),
      lambda xp, f, s=st_scale: f(xp.arange(24.0).reshape(2, 3, 4) % 7, [0.1 * s, 0.6 * s], axis=(2, 0),
                                  weights=xp.arange(24.0).reshape(2, 3, 4) % 5 + 1, method="inverted_cdf"))
    if not st_name.startswith("nan"):
        # weights along the axis only: NumPy's NaN-skipping functions raise IndexError for these, the plain ones answer
        C(st_name,
          lambda xp, f, s=st_scale: f(ST_DATA["i64"](xp), [0.2 * s, 0.7 * s], axis=0, weights=xp.array([1, 0, 2, 1]),
                                      method="inverted_cdf"),
          lambda xp, f, s=st_scale: f(ST_DATA["i64"](xp), 0.7 * s, axis=1, weights=xp.array([0.5, 0.2, 2]),
                                      method="inverted_cdf", keepdims=True),
          lambda xp, f, s=st_scale: f(xp.arange(24.0).reshape(2, 3, 4) % 7, [0.1 * s, 0.6 * s], axis=(2, 0),
                                      weights=xp.arange(8.0).reshape(4, 2) + 1, method="inverted_cdf"),
          lambda xp, f, s=st_scale: f(ST_DATA["f32"](xp), xp.array([0.5 * s], dtype=xp.float32), axis=1,
                                      weights=xp.array([1.0, 2.0, 1.0]), method="inverted_cdf"),
          lambda xp, f, s=st_scale: f(ST_DATA["f64"](xp), [0.5 * s, 0.1 * s], axis=1, weights=xp.array([1.0, 2.0, 1.0, 3.0]),
                                      method="inverted_cdf"))
    R(st_name,
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 1.5 * s),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), [0.5 * s, -0.1 * s]),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), NAN),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 0.5 * s, method="cubic"),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), xp.zeros((1, 1, 1))),
      lambda xp, f, s=st_scale: f(ST_DATA["bool"](xp), 0.5 * s),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 0.5 * s, weights=xp.ones((2, 5))),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 0.5 * s, weights=xp.ones(5), method="inverted_cdf"),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 0.5 * s, axis=1, weights=xp.ones(4), method="inverted_cdf"),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 0.5 * s, axis=1, weights=-xp.ones(5), method="inverted_cdf"),
      lambda xp, f, s=st_scale: f(ST_DATA["f64b"](xp), 0.5 * s, axis=1, weights=xp.zeros(5), method="inverted_cdf"))

# histograms
ST_SAMPLES = {
    "f64": lambda xp: xp.array([0.1, 0.7, 0.3, 0.2, 0.9, 1.1, -4.5, 2.5, 1e-3, 7.0, 2.5, 0.3]),
    "f32": lambda xp: xp.array([1.5, 2.25, 3.0, -2.0, 0.1, 0.1, 9.5], dtype=xp.float32),
    "i64": lambda xp: xp.array([3, -1, 4, 1, -5, 9, 2, 6, 5, 3, 5, 8]),
    "i32": lambda xp: xp.array([[7, 3, 3], [9, -2, 0]], dtype=xp.int32),
    "bool": lambda xp: xp.array([True, False, True, True]),
    "same": lambda xp: xp.array([2.0, 2.0, 2.0]),
    "one": lambda xp: xp.array([5]),
    "0d": lambda xp: xp.array(1.5),
    "empty": lambda xp: xp.zeros(0),
    "3d": lambda xp: xp.arange(24.0).reshape(2, 3, 4) * 0.37 % 5,
    "big": lambda xp: xp.sin(xp.arange(3000.0)) * 10,
    "bigint": lambda xp: xp.arange(500) * 37 % 101,
    "wide": lambda xp: xp.array([-2 ** 62, 2 ** 62, 5]),
    "nan": lambda xp: xp.array([1.0, NAN, 2.0]),
    "inf": lambda xp: xp.array([1.0, INF, 2.0]),
    "list": lambda xp: [1, 2, 2, 3, 3, 3],
}
ST_BINS = {
    "default": lambda xp: {}, "three": lambda xp: {"bins": 3}, "one": lambda xp: {"bins": 1},
    "range": lambda xp: {"bins": 4, "range": (0.0, 5.0)}, "intrange": lambda xp: {"bins": 5, "range": (0, 10)},
    "narrow": lambda xp: {"range": (2, 2)}, "edges": lambda xp: {"bins": [-5.0, 0.0, 0.3, 2.5, 10.0]},
    "intedges": lambda xp: {"bins": xp.array([0, 1, 2, 3, 6])}, "f32edges": lambda xp: {"bins": xp.array([0, 2.5, 3], dtype=xp.float32)},
    "twoedges": lambda xp: {"bins": [0, 100]}, "density": lambda xp: {"bins": 4, "density": True},
    "density_edges": lambda xp: {"bins": [-5.0, 0.0, 0.5, 2.5, 10.0], "density": True},
    "zero": lambda xp: {"bins": 0}, "float": lambda xp: {"bins": 2.5}, "unsorted": lambda xp: {"bins": [1, 0, 2]},
    "2d": lambda xp: {"bins": [[1, 2], [3, 4]]}, "badrange": lambda xp: {"range": (3, 1)}, "infrange": lambda xp: {"range": (0, INF)},
    "what": lambda xp: {"bins": "what"},
}
for st_make, st_bins in itertools.product(ST_SAMPLES.values(), ST_BINS.values()):
    st_case("histogram", lambda xp, f, make=st_make, bins=st_bins: f(make(xp), **bins(xp)))
    st_case("histogram_bin_edges", lambda xp, f, make=st_make, bins=st_bins:
            f(make(xp), **{k: v for k, v in bins(xp).items() if k != "density"}))
for st_make, st_how in itertools.product(ST_SAMPLES.values(), ("auto", "fd", "doane", "scott", "stone", "rice", "sturges", "sqrt")):
    st_case("histogram_bin_edges", lambda xp, f, make=st_make, how=st_how: f(make(xp), bins=how))
    st_case("histogram_bin_edges", lambda xp, f, make=st_make, how=st_how: f(make(xp), bins=how, range=(0.5, 6)))
    st_case("histogram", lambda xp, f, make=st_make, how=st_how: f(make(xp), bins=how))
    st_case("histogram", lambda xp, f, make=st_make, how=st_how: f(make(xp), bins=how, range=(-1, 3), density=True))
ST_WEIGHTS = {
    "f64": lambda xp: xp.arange(12.0) * 0.3 + 0.1, "f32": lambda xp: (xp.arange(12) * 0.3 + 0.1).astype(xp.float32),
    "i64": lambda xp: xp.arange(12) % 5, "i32": lambda xp: (xp.arange(12) % 5).astype(xp.int32),
    "bool": lambda xp: xp.arange(12) % 3 == 0, "short": lambda xp: xp.ones(3),
}
for st_w, st_bins in itertools.product(ST_WEIGHTS.values(), ST_BINS.values()):
    for st_key in ("f64", "i64"):
        st_case("histogram", lambda xp, f, key=st_key, w=st_w, bins=st_bins: f(ST_SAMPLES[key](xp), weights=w(xp), **bins(xp)))
C("histogram",
  lambda xp, f: f(xp.sin(xp.arange(150000.0)) * 3, bins=7, weights=xp.cos(xp.arange(150000.0))),
  lambda xp, f: f(xp.sin(xp.arange(150000.0)) * 3, bins=[-3, -1, 0.5, 3], weights=xp.cos(xp.arange(150000.0))),
  lambda xp, f: f(xp.sin(xp.arange(70000.0)), bins=5, density=True),
  lambda xp, f: f(ST_SAMPLES["f64"](xp), 4, (0, 3), True, xp.arange(12.0)))
for st_bins in ST_BINS.values():
    st_case("histogram", lambda xp, f, bins=st_bins: f(ST_SAMPLES["f64"](xp), weights=xp.arange(12.0) * (1 + 2j) - 3j, **bins(xp)))
    st_case("histogram", lambda xp, f, bins=st_bins: f(ST_SAMPLES["i64"](xp), weights=(xp.arange(12.0) * (1 + 2j) - 3j).astype(xp.complex64), **bins(xp)))
    st_case("histogram", lambda xp, f, bins=st_bins: f(ST_SAMPLES["f32"](xp), weights=(xp.arange(7) % 4).astype(xp.uint8), **bins(xp)))
    st_case("histogram", lambda xp, f, bins=st_bins: f(ST_SAMPLES["f32"](xp), weights=(xp.arange(7) % 4 + 2 ** 40).astype(xp.uint64), **bins(xp)))
R("histogram", lambda xp, f: f(ST_SAMPLES["f64"](xp), bins="auto", weights=xp.ones(12)),
  lambda xp, f: f(xp.array([0.0, 1e-320]), bins=10 ** 6))
R("histogram_bin_edges", lambda xp, f: f(ST_SAMPLES["f64"](xp), bins="auto", weights=xp.ones(12)),
  lambda xp, f: f(ST_SAMPLES["f64"](xp), weights=xp.ones(3)))

ST_POINTS = {
    "f64": lambda xp: xp.array([[0.1, 0.7, 3.0], [0.2, 0.9, 1.1], [-4.5, 2.5, 1e-3], [7.0, 2.5, 0.3], [0.2, 0.9, 1.1]]),
    "i64": lambda xp: xp.array([[3, -1], [4, 1], [-5, 9], [2, 6], [5, 3], [5, 8]]),
    "f32": lambda xp: xp.array([[1.5, 2.25], [3.0, -2.0], [0.1, 0.1]], dtype=xp.float32),
    "1d": lambda xp: xp.array([1.0, 2.0, 2.5, 7.0]),
    "seq": lambda xp: [xp.array([1.0, 2.0, 2.5]), xp.array([0, 5, 2])],
    "empty": lambda xp: xp.zeros((0, 2)),
    "nan": lambda xp: xp.array([[1.0, NAN], [2.0, 3.0], [0.0, 1.0]]),
    "3d": lambda xp: xp.zeros((2, 2, 2)),
}
ST_DBINS = {
    "default": lambda xp: {}, "three": lambda xp: {"bins": 3}, "each": lambda xp: {"bins": (2, 3)}, "each3": lambda xp: {"bins": [2, 3, 2]},
    "edges": lambda xp: {"bins": [xp.array([-5.0, 0.0, 2.0, 8.0]), xp.array([-3.0, 1.0, 9.0])]},
    "mixed": lambda xp: {"bins": [2, xp.array([-3, 1, 9])]},
    "range": lambda xp: {"bins": 2, "range": [(0, 5), (-1, 4)]}, "range3": lambda xp: {"range": [(0, 5), None, (0, 2)]},
    "density": lambda xp: {"bins": 3, "density": True}, "density_edges": lambda xp: {"bins": [[-5.0, 0.0, 8.0], [-3.0, 1.0, 9.0]], "density": True},
    "zero": lambda xp: {"bins": 0}, "float": lambda xp: {"bins": 2.5}, "unsorted": lambda xp: {"bins": [[1, 0], [0, 1]]},
    "one_range": lambda xp: {"range": [(0, 1)]},
}
for st_make, st_bins in itertools.product(ST_POINTS.values(), ST_DBINS.values()):
    st_case("histogramdd", lambda xp, f, make=st_make, bins=st_bins: f(make(xp), **bins(xp)))
C("histogramdd",
  lambda xp, f: f(ST_POINTS["f64"](xp), bins=2, weights=xp.array([0.5, 1.5, 2.0, 0.25, 1.0])),
  lambda xp, f: f(ST_POINTS["i64"](xp), bins=(2, 3), weights=xp.arange(6), density=True),
  lambda xp, f: f(ST_POINTS["i64"](xp), 3, [(0, 6), (0, 9)], True, xp.arange(6.0)))
R("histogramdd", lambda xp, f: f(ST_POINTS["f64"](xp), bins=2, weights=xp.arange(5.0) * 1j),
  lambda xp, f: f(ST_POINTS["f64"](xp), bins=2, weights=xp.ones(4)))
ST_XY = {
    "f64": lambda xp: (xp.array([0.1, 0.7, 3.0, 0.2, 0.9, 1.1]), xp.array([-4.5, 2.5, 1e-3, 7.0, 2.5, 0.3])),
    "i64": lambda xp: (xp.array([3, -1, 4, 1, -5, 9]), xp.array([2, 6, 5, 3, 5, 8])),
    "mixed": lambda xp: (xp.array([1.5, 2.25, 3.0], dtype=xp.float32), [1, 2, 2]),
    "empty": lambda xp: (xp.zeros(0), xp.zeros(0)),
    "uneven": lambda xp: (xp.zeros(3), xp.zeros(4)),
}
ST_XYBINS = {
    "default": lambda xp: {}, "four": lambda xp: {"bins": 4}, "each": lambda xp: {"bins": (2, 3)},
    "shared": lambda xp: {"bins": xp.array([-5.0, 0.0, 1.0, 10.0])}, "shared_list": lambda xp: {"bins": [-5, 0, 1, 10]},
    "edges": lambda xp: {"bins": [xp.array([-5.0, 0.0, 10.0]), xp.array([-5.0, 0.0, 3.0, 8.0])]},
    "mixed": lambda xp: {"bins": [3, xp.array([-5.0, 0.0, 3.0, 8.0])]},
    "range": lambda xp: {"bins": 3, "range": [[0, 4], [0, 6]]}, "density": lambda xp: {"bins": 3, "density": True},
    "weights": lambda xp: {"bins": 2, "weights": xp.arange(6.0) * 0.5}, "zero": lambda xp: {"bins": 0},
}
for st_make, st_bins in itertools.product(ST_XY.values(), ST_XYBINS.values()):
    st_case("histogram2d", lambda xp, f, make=st_make, bins=st_bins: f(*make(xp), **bins(xp)))


# ================================================================ polynomials and files

def poly1d_for(f, coeffs, **kw):
    """A poly1d of the same library as the function f: NumPy's own, or the one under test."""
    return (numpy.poly1d if f is getattr(numpy, f.__name__, None) else f.__globals__["poly1d"])(coeffs, **kw)


# ---- polynomials. Exact unless a tolerance is given: poly of a matrix, roots and polyfit go through
# this file's own eigenvalue and least-squares code, where NumPy calls LAPACK.

C("poly",
  lambda xp, f: f([1, 2, 3]), lambda xp, f: f([]), lambda xp, f: f(xp.array([0.5, -1.5, 0.25])),
  lambda xp, f: f(xp.array([0.5, -1.5, 3.0], dtype=xp.float32)), lambda xp, f: f(xp.array([True, False])),
  lambda xp, f: f(xp.array([2, -7], dtype=xp.int32)),
  lambda xp, f: f([0.0]), lambda xp, f: f([xp.nan, 1.0]), lambda xp, f: f([xp.inf, 1.0]),
  lambda xp, f: f([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]), lambda xp, f: f(xp.array([1j, -1j])),
  lambda xp, f: f(xp.array([1 + 2j, 3.0])), lambda xp, f: f(xp.array([1 + 2j, 1 - 2j, 0.5])),
  lambda xp, f: f(xp.zeros((0,), dtype=xp.int64)), lambda xp, f: f(poly1d_for(f, [1, -3, 2])))
C("poly",
  lambda xp, f: f(xp.array([[1., 2.], [3., 4.]])), lambda xp, f: f(xp.array([[2, 0, 0], [0, 3, 4], [0, 4, 9]])),
  lambda xp, f: f(xp.array([[0., -1.], [1., 0.]])), lambda xp, f: f(xp.array([[4.]])),
  lambda xp, f: f(xp.array([[1., 2., 0.5, 3.], [0.25, 1., 7., 1.], [2., 1., 1., 0.], [5., 0., 1., 2.]])),
  lambda xp, f: f(xp.array([[1., 2.], [3., 4.]], dtype=xp.float32)), close=1e-11)
R("poly", lambda xp, f: f(5.0), lambda xp, f: f(xp.array(2)), lambda xp, f: f(xp.zeros((2, 2, 2))), lambda xp, f: f(xp.zeros((2, 3))), lambda xp, f: f(xp.zeros((0, 0))))


C("roots",
  lambda xp, f: f([2, -4]), lambda xp, f: f([5]), lambda xp, f: f([]), lambda xp, f: f([0, 0]),
  lambda xp, f: f([0, 3, 6, 0, 0]), lambda xp, f: f(xp.array([2, -4], dtype=xp.float32)),
  lambda xp, f: f(xp.array([True, True])), lambda xp, f: f(xp.array([4, 2], dtype=xp.int32)),
  lambda xp, f: f([0.0, 0.0, 7.0, 0.0]), lambda xp, f: f(poly1d_for(f, [2.0, 1.0])))


def in_order(found):
    """(dtype, roots sorted by real part and then imaginary part): LAPACK and this file's own
    eigenvalue code find the same roots in different orders."""
    return str(found.dtype), sorted(found.tolist(), key=lambda z: (round(z.real, 6), z.imag))


# roots: this file's own QR iteration against LAPACK's, so close (1e-11; 2e-5 in single precision) and sorted
C("roots",
  lambda xp, f: in_order(f([1, -3, 2])), lambda xp, f: in_order(f([1, 0, 1])), lambda xp, f: in_order(f([0, 0, 1, -3, 2, 0, 0])),
  lambda xp, f: in_order(f(xp.array([1, 0, -4], dtype=xp.int32))), lambda xp, f: in_order(f([1, -1, 1, -1])),
  lambda xp, f: in_order(f([1., -15., 85., -225., 274., -120.])), lambda xp, f: in_order(f([2., 0., 0., 0., -32.])),
  lambda xp, f: in_order(f([1., 2., 3., 4., 5., 6., 7.])), lambda xp, f: in_order(f([3.5, -0.25, 1e3, 7.0])),
  lambda xp, f: in_order(f([1e-3, 2.0, -1e3])), lambda xp, f: in_order(f([1, 0, 0, 0, 0, 0, 0, 0, -1])),
  lambda xp, f: in_order(f([1, 0, 0, 2, 0])), lambda xp, f: in_order(f(xp.array([True, False, True, True]))),
  lambda xp, f: in_order(f([0.5, 0, -3, 0.25, 0, 1, -0.75, 2, 4, -1, 0.125])), close=1e-11)
C("roots",
  lambda xp, f: in_order(f(xp.array([1., -3., 2.], dtype=xp.float32))), lambda xp, f: in_order(f(xp.array([1., 0., 1.], dtype=xp.float32))),
  lambda xp, f: in_order(f(xp.array([2., 1., -5., 0.5], dtype=xp.float32))), close=2e-5)
R("roots", lambda xp, f: f(3.0), lambda xp, f: f(xp.ones((2, 2))), lambda xp, f: f(xp.ones((2, 2, 2))))

C("polyval",
  lambda xp, f: f([1, 2, 3], 2), lambda xp, f: f([1, 2, 3], 2.5), lambda xp, f: f([1.5, -2, 0.25], xp.array([0., 1., -2.5, 1e3])),
  lambda xp, f: f(xp.array([1.5, -2, 0.25], dtype=xp.float32), xp.array([0., 1., -2.5], dtype=xp.float32)),
  lambda xp, f: f([1, 2, 3], xp.array([1, 2, 3], dtype=xp.int32)), lambda xp, f: f([1, 2, 3], xp.array([True, False])),
  lambda xp, f: f([3, 0, 1], xp.arange(6.).reshape(2, 3)), lambda xp, f: f([3, 0, 1], xp.arange(24).reshape(2, 3, 4)),
  lambda xp, f: f([1, 2], xp.zeros((0,))), lambda xp, f: f([], xp.array([1., 2.])), lambda xp, f: f([], 3),
  lambda xp, f: f([1., 2., 3.], xp.array([xp.nan, xp.inf, -xp.inf])), lambda xp, f: f([1, 2, 3], [4, 5]),
  lambda xp, f: f(xp.array([[1, 2], [3, 4]]), xp.array([1., 2.])),
  lambda xp, f: f(poly1d_for(f, [1, 2, 3]), 0.5), lambda xp, f: f([1, 2, 3], poly1d_for(f, [1, 1])).coeffs,
  lambda xp, f: f([0.1, 0.2, 0.3, 0.4, 0.5], xp.linspace(-2, 2, 9)), lambda xp, f: f(xp.array([1, 2], dtype=xp.int32), xp.float32(1.5)))
R("polyval", lambda xp, f: f(xp.ones((2, 3)), xp.ones(4)), lambda xp, f: f(xp.array(2.0), 3.0))

C("polyadd",
  lambda xp, f: f([1, 2], [9, 5, 4]), lambda xp, f: f([9, 5, 4], [1, 2]), lambda xp, f: f([1, 2], [3, 4]),
  lambda xp, f: f(1, 2), lambda xp, f: f(1.5, [1, 2, 3]), lambda xp, f: f(xp.array([1, 2], dtype=xp.int32), xp.array([0.5], dtype=xp.float32)),
  lambda xp, f: f(xp.array([True, False]), xp.array([True])), lambda xp, f: f([], [1, 2]), lambda xp, f: f([], []),
  lambda xp, f: f(xp.array([1., xp.nan]), xp.array([xp.inf])), lambda xp, f: f(poly1d_for(f, [1, 2]), [9, 5, 4]).coeffs,
  lambda xp, f: f([1., 2.], poly1d_for(f, [1, 2], variable="z")).variable, lambda xp, f: f(xp.ones((2, 2)), xp.ones((2, 2))),
  lambda xp, f: f(xp.array([1, 2], dtype=xp.float32), xp.array([1, 2, 3], dtype=xp.float32)))
R("polyadd", lambda xp, f: f(xp.ones((2, 3)), xp.ones((3, 2))))
C("polysub",
  lambda xp, f: f([1, 2], [9, 5, 4]), lambda xp, f: f([9, 5, 4], [1, 2]), lambda xp, f: f([1, 2], [3, 4]),
  lambda xp, f: f(1, 2), lambda xp, f: f(1.5, [1, 2, 3]), lambda xp, f: f(xp.array([1, 2], dtype=xp.int32), xp.array([0.5], dtype=xp.float32)),
  lambda xp, f: f([], [1, 2]), lambda xp, f: f([], []), lambda xp, f: f(xp.array([1., xp.nan]), xp.array([xp.inf])),
  lambda xp, f: f(poly1d_for(f, [1, 2]), [9, 5, 4]).coeffs, lambda xp, f: f([2., 3.], poly1d_for(f, [1, 2])).coeffs,
  lambda xp, f: f(xp.array([1, 2], dtype=xp.float32), xp.array([1, 2, 3], dtype=xp.float32)),
  lambda xp, f: f(xp.array([5, 1], dtype=xp.int64), xp.array([7], dtype=xp.int32)))
R("polysub", lambda xp, f: f(xp.ones((2, 3)), xp.ones((3, 2))), lambda xp, f: f(xp.array([True, False]), xp.array([True])))

C("polymul",
  lambda xp, f: f([1, 2, 3], [9, 5, 1]), lambda xp, f: f([1, 2], [3]), lambda xp, f: f(2, 3), lambda xp, f: f([0, 0, 1, 2], [0, 3]),
  lambda xp, f: f(xp.array([1.5, 2, 3], dtype=xp.float32), xp.array([0.5, 1], dtype=xp.float32)),
  lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.int32), xp.array([4, 5], dtype=xp.int32)),
  lambda xp, f: f(xp.array([1, 2, 3], dtype=xp.int32), xp.array([0.5, 1.])), lambda xp, f: f([0], [1, 2]), lambda xp, f: f([], [1, 2]),
  lambda xp, f: f([1., xp.nan], [1., 2.]), lambda xp, f: f([0.1, 0.2, 0.3], [0.7, -0.4, 0.9, 1.1]),
  lambda xp, f: f(poly1d_for(f, [1, 2, 3]), [9, 5, 1]).coeffs, lambda xp, f: f([1, 1], poly1d_for(f, [1, -1])).coeffs)
R("polymul", lambda xp, f: f(xp.ones((2, 2)), [1, 2]))

C("polydiv",
  lambda xp, f: f([3.0, 5.0, 2.0], [2.0, 1.0]), lambda xp, f: f([1, -3, 2], [1, -1]), lambda xp, f: f([1, 2, 3], [4, 5, 6, 7]),
  lambda xp, f: f([1., 0., 0., -1.], [1., -1.]), lambda xp, f: f(xp.array([3, 5, 2], dtype=xp.float32), xp.array([2, 1], dtype=xp.float32)),
  lambda xp, f: f(xp.array([3, 5, 2], dtype=xp.int32), xp.array([2, 1], dtype=xp.int32)), lambda xp, f: f(6, 3), lambda xp, f: f([6., 4.], 2),
  lambda xp, f: f([1., 2., 3.], [0.]), lambda xp, f: f([1., xp.nan, 3.], [1., 2.]), lambda xp, f: f([0.1, 0.2, 0.3, 0.4, 0.5], [0.7, -0.4, 0.9]),
  lambda xp, f: f(xp.array([True, True]), xp.array([True])),
  lambda xp, f: [p.coeffs for p in f(poly1d_for(f, [3.0, 5.0, 2.0]), [2.0, 1.0])],
  lambda xp, f: [p.coeffs for p in f([1, -3, 2], poly1d_for(f, [1, -1]))])
R("polydiv", lambda xp, f: f([], [1.]), lambda xp, f: f([1., 2.], []))

C("polyder",
  lambda xp, f: f([1, 1, 1, 1]), lambda xp, f: f([1, 1, 1, 1], 2), lambda xp, f: f([1, 1, 1, 1], 3), lambda xp, f: f([1, 1, 1, 1], 4),
  lambda xp, f: f([1, 1, 1, 1], 7), lambda xp, f: f([1, 2, 3], 0), lambda xp, f: f(xp.array([0.5, 1.5, -2.], dtype=xp.float32)),
  lambda xp, f: f(xp.array([3, 2, 1], dtype=xp.int32)), lambda xp, f: f(xp.array([True, True, False])), lambda xp, f: f([]),
  lambda xp, f: f([5.]), lambda xp, f: f([1., xp.nan, xp.inf, 2.]), lambda xp, f: f([1, 2, 3], m=1.9),
  lambda xp, f: f(poly1d_for(f, [1, 2, 3])).coeffs, lambda xp, f: f(poly1d_for(f, [1, 2, 3]), 0).coeffs)
R("polyder", lambda xp, f: f([1, 2], -1), lambda xp, f: f(3.0))

C("polyint",
  lambda xp, f: f([1, 1, 1]), lambda xp, f: f([1, 1, 1], 2), lambda xp, f: f([6, 2], 3), lambda xp, f: f([1, 2, 3], 0),
  lambda xp, f: f([1, 1, 1], 1, 5), lambda xp, f: f([1, 1, 1], 2, [5, 7]), lambda xp, f: f([1, 1, 1], 3, 2.5), lambda xp, f: f([1, 1, 1], 2, [1, 2, 3]),
  lambda xp, f: f(xp.array([0.5, 1.5, -2.], dtype=xp.float32)), lambda xp, f: f(xp.array([3, 2, 1], dtype=xp.int32)),
  lambda xp, f: f(xp.array([True, False])), lambda xp, f: f([]), lambda xp, f: f([1., xp.nan, xp.inf]), lambda xp, f: f([1, 2], k=xp.array([3])),
  lambda xp, f: f(poly1d_for(f, [1, 2, 3])).coeffs, lambda xp, f: f(poly1d_for(f, [1, 2, 3]), 0).coeffs,
  lambda xp, f: f([0.1, 0.2, 0.3, 0.4], 2, k=[0.5, 0.25]))
R("polyint", lambda xp, f: f([1, 2], -1), lambda xp, f: f([1, 2], 3, [1, 2]), lambda xp, f: f(3.0))

FIT_X = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0]
FIT_Y = [1.0, 2.7, 5.8, 6.6, 7.5, 13.1, 15.0, 21.3]
FIT_Y2 = [[1.0, 3.0], [2.7, 2.5], [5.8, 1.0], [6.6, -0.5], [7.5, 0.25], [13.1, -3.0], [15.0, -2.0], [21.3, -6.5]]
FIT_W = [1.0, 0.5, 2.0, 1.0, 1.5, 0.25, 1.0, 3.0]
# polyfit is solved here by a Jacobi singular value decomposition and in NumPy by LAPACK: close, not exact
C("polyfit",
  lambda xp, f: f(FIT_X, FIT_Y, 1), lambda xp, f: f(FIT_X, FIT_Y, 2), lambda xp, f: f(FIT_X, FIT_Y, 3), lambda xp, f: f(FIT_X, FIT_Y, 0),
  lambda xp, f: f(xp.array(FIT_X), xp.array(FIT_Y2), 2), lambda xp, f: f(FIT_X, FIT_Y, 2, w=FIT_W),
  lambda xp, f: f(xp.array(FIT_X), xp.array(FIT_Y2), 1, w=xp.array(FIT_W)), lambda xp, f: f(FIT_X, FIT_Y, 2, full=True),
  lambda xp, f: f(FIT_X, FIT_Y2, 3, full=True), lambda xp, f: f(FIT_X, FIT_Y, 2, cov=True), lambda xp, f: f(FIT_X, FIT_Y, 1, cov="unscaled"),
  lambda xp, f: f(FIT_X, FIT_Y2, 2, cov=True), lambda xp, f: f(FIT_X, FIT_Y, 2, w=FIT_W, cov=True),
  lambda xp, f: f(xp.array(FIT_X, dtype=xp.float32), xp.array(FIT_Y, dtype=xp.float32), 1),
  lambda xp, f: f(xp.array(FIT_X, dtype=xp.float32), xp.array(FIT_Y, dtype=xp.float32), 2, full=True),
  lambda xp, f: f(xp.arange(6), xp.array([3, 1, 4, 1, 5, 9], dtype=xp.int32), 2), lambda xp, f: f(xp.arange(5), xp.array([True, False, True, True, False]), 1),
  lambda xp, f: f(FIT_X, FIT_Y, 2, rcond=1e-3, full=True), lambda xp, f: f(FIT_X, FIT_Y, 2.0),
  lambda xp, f: f([0., 1.], [1., 3.], 2, full=True), lambda xp, f: f([0., 1., 2.], [1., 3., 2.], 2, full=True)[2:],
  lambda xp, f: f([1., 1., 1., 1.], [1., 2., 3., 4.], 1, full=True)[1:], lambda xp, f: f(FIT_X, FIT_Y, 5),
  close=1e-9)
R("polyfit",
  lambda xp, f: f(FIT_X, FIT_Y, -1), lambda xp, f: f(xp.ones((2, 2)), xp.ones((2, 2)), 1), lambda xp, f: f([], [], 1),
  lambda xp, f: f(FIT_X, xp.ones((8, 2, 2)), 1), lambda xp, f: f(FIT_X, FIT_Y[:-1], 1), lambda xp, f: f(FIT_X, 2.0, 1),
  lambda xp, f: f(FIT_X, FIT_Y, 1, w=xp.ones((8, 1))), lambda xp, f: f(FIT_X, FIT_Y, 1, w=FIT_W[:-1]),
  lambda xp, f: f([0., 1., 2.], [1., 3., 2.], 2, cov=True))

C("poly1d",
  lambda xp, f: f([1, 2, 3]).coeffs, lambda xp, f: f([0, 0, 1, 2]).coeffs, lambda xp, f: f([0, 0]).coeffs, lambda xp, f: f([]).coeffs,
  lambda xp, f: f(5).coeffs, lambda xp, f: f(xp.array([1.5, 2], dtype=xp.float32)).coeffs, lambda xp, f: f([1, 2, 3], True).coeffs,
  lambda xp, f: f([1, 2, 3], r=True, variable="z").variable, lambda xp, f: f(f([1, 2, 3], variable="y")).variable,
  lambda xp, f: f(f([1, 2, 3], variable="y"), variable="t").variable, lambda xp, f: f(f([1, 2, 3])).coeffs,
  lambda xp, f: (f([1, 2, 3]).order, f([1, 2, 3]).o, len(f([1, 2, 3])), len(f([0]))),
  lambda xp, f: [f([1, 2, 3]).c, f([1, 2, 3]).coef, f([1, 2, 3]).coefficients], lambda xp, f: f([2, -4]).roots, lambda xp, f: f([2, -4]).r,
  lambda xp, f: str(f([1, 2, 3])), lambda xp, f: str(f([1.5, -2.25, 0, 1e-7, 123456.789])), lambda xp, f: str(f([0])), lambda xp, f: str(f([-1, 0, 0])),
  lambda xp, f: str(f([3, 0, -1, 0], variable="t")), lambda xp, f: str(f(xp.arange(1, 31))), lambda xp, f: str(f([1.0, -1.0])),
  lambda xp, f: str(f(xp.array([1 + 2j, 3j, 2.5]))), lambda xp, f: str(f([7])), lambda xp, f: str(f(xp.array([0.5, 0.25], dtype=xp.float32))),
  lambda xp, f: str(f([1, 10 ** 11, -1])), lambda xp, f: str(f(xp.arange(-40, 40) * 1.5)),
  lambda xp, f: repr(f([1, 2, 3])), lambda xp, f: repr(f([1.5, 2.0])), lambda xp, f: repr(f(xp.array([1, 2], dtype=xp.int32))),
  lambda xp, f: f([1, 2, 3])(2), lambda xp, f: f([1, 2, 3])(0.5), lambda xp, f: f([1, 2, 3])(xp.array([0., 1., 2.])),
  lambda xp, f: f([1, 2, 3])(f([1, 1])).coeffs, lambda xp, f: (-f([1, 2, 3])).coeffs, lambda xp, f: (+f([1, 2, 3])).coeffs,
  lambda xp, f: (f([1, 2, 3]) * 2).coeffs, lambda xp, f: (2.5 * f([1, 2, 3])).coeffs, lambda xp, f: (f([1, 2, 3]) * f([1, -1])).coeffs,
  lambda xp, f: (f([1, 2, 3]) * [1, -1]).coeffs, lambda xp, f: ([1, -1] * f([1, 2, 3])).coeffs, lambda xp, f: (f([1, 2, 3]) + 1).coeffs,
  lambda xp, f: (1 + f([1, 2, 3])).coeffs, lambda xp, f: (f([1, 2, 3]) + f([4, 5, 6, 7])).coeffs, lambda xp, f: (f([1, 2, 3]) + [1, 1]).coeffs,
  lambda xp, f: (f([1, 2, 3]) - 1).coeffs, lambda xp, f: (1 - f([1, 2, 3])).coeffs, lambda xp, f: (f([1, 2, 3]) - f([1, 2, 3])).coeffs,
  lambda xp, f: ([5, 5, 5, 5] - f([1, 2, 3])).coeffs, lambda xp, f: (f([1, 2, 3]) / 2).coeffs, lambda xp, f: (f([2, 4]) / xp.float64(4)).coeffs,
  lambda xp, f: [p.coeffs for p in f([1, -3, 2]) / f([1, -1])], lambda xp, f: [p.coeffs for p in f([1, -3, 2]) / [1, 1]],
  lambda xp, f: [p.coeffs for p in [1, -3, 2] / f([1, 1])], lambda xp, f: (6 / f([2])).coeffs,
  lambda xp, f: (f([1, 1]) ** 3).coeffs, lambda xp, f: (f([1, 1]) ** 0).coeffs, lambda xp, f: (f([1.5, -1]) ** 2).coeffs,
  lambda xp, f: bool(f([1, 2]) == f([1, 2])), lambda xp, f: bool(f([1, 2]) == f([1, 3])), lambda xp, f: f([1, 2]) == f([1, 2, 3]),
  lambda xp, f: bool(f([1, 2]) != f([1, 3])), lambda xp, f: f([1, 2]) != f([1, 2]), lambda xp, f: f([1, 2]) == 5, lambda xp, f: f([1, 2]) != "x",
  lambda xp, f: [f([1, 2, 3])[i] for i in (0, 1, 2, 3, -1)], lambda xp, f: [f([1.5, 2])[i] for i in (0, 1, 2, 3, -1)],
  lambda xp, f: list(f([1, 2, 3])), lambda xp, f: f([1, 2, 3]).deriv().coeffs, lambda xp, f: f([1, 2, 3]).deriv(2).coeffs,
  lambda xp, f: f([1, 2, 3]).deriv(m=0).coeffs, lambda xp, f: f([1, 2, 3]).integ().coeffs, lambda xp, f: f([1, 2, 3]).integ(2, 1).coeffs,
  lambda xp, f: f([1, 2, 3]).integ(m=2, k=[1, 2]).coeffs, lambda xp, f: poly1d_set(f([1, 2, 3]), 1, 9).coeffs,
  lambda xp, f: poly1d_set(f([1, 2, 3]), 5, 4).coeffs, lambda xp, f: str(poly1d_set(f([1, 2, 3]), 2, 0)),
  lambda xp, f: f([1, 2, 3]).__hash__, lambda xp, f: f(xp.array([True, True])).coeffs)
C("poly1d", lambda xp, f: in_order(f([1, -3, 2]).roots), lambda xp, f: in_order(f([1, 0, 1]).r), lambda xp, f: f([[1., 2.], [3., 4.]], True).coeffs, close=1e-11)
R("poly1d",
  lambda xp, f: f(xp.ones((2, 2))), lambda xp, f: f([1, 1]) ** -1, lambda xp, f: f([1, 1]) ** 1.5, lambda xp, f: f([1, 1]) ** [2],
  lambda xp, f: poly1d_set(f([1, 2, 3]), -1, 9), lambda xp, f: setattr(f([1, 2, 3]), "coeffs", xp.array([1])),
  lambda xp, f: setattr(f([1, 2, 3]), "order", 5), lambda xp, f: hash(f([1, 2])), lambda xp, f: f([1, 2]) < f([1, 3]))


def poly1d_set(p, key, value):
    """The polynomial after p[key] = value."""
    p[key] = value
    return p


# ---- .npy and .npz files: the bytes written are compared with NumPy's, and arrays are read from bytes NumPy wrote

SAVE_ARRAYS = [
    lambda xp: xp.array([1.5, -2.0, xp.nan, xp.inf]), lambda xp: xp.arange(6, dtype=xp.float32).reshape(2, 3),
    lambda xp: xp.arange(24).reshape(2, 3, 4), lambda xp: xp.array([[1, -2], [3, 4]], dtype=xp.int32),
    lambda xp: xp.array([1, -2, 3], dtype=xp.int8), lambda xp: xp.array([1, 2, 255], dtype=xp.uint8),
    lambda xp: xp.array([1, 2, 65535], dtype=xp.uint16), lambda xp: xp.array([[True, False], [False, True]]),
    lambda xp: xp.array(3.25), lambda xp: xp.array(7), lambda xp: xp.zeros((0,)), lambda xp: xp.zeros((2, 0, 3), dtype=xp.int32),
    lambda xp: xp.ones((1, 2, 1, 2, 1, 2, 1, 2), dtype=xp.float32), lambda xp: xp.array([1 + 2j, -3.5j]),
    lambda xp: [[1, 2], [3, 4]], lambda xp: 2.5, lambda xp: xp.arange(1000.0), lambda xp: xp.zeros((123456789, 0)),
    lambda xp: xp.array([1.5, 2.5], dtype=xp.float16), lambda xp: xp.array([2 ** 63, 1], dtype=xp.uint64),
]


def saved_bytes(f, arr):
    """What f writes into an open binary file for one array."""
    out = io.BytesIO()
    f(out, arr)
    return out.getvalue()


def saved_file(f, arr, name):
    """(names in the directory, bytes of the first) after f(path, arr) in a fresh directory."""
    with tempfile.TemporaryDirectory() as folder:
        f(os.path.join(folder, name), arr)
        names = sorted(os.listdir(folder))
        with open(os.path.join(folder, names[0]), "rb") as fid:
            return names, fid.read()


C("save", *[lambda xp, f, make=make: saved_bytes(f, make(xp)) for make in SAVE_ARRAYS])
C("save",
  lambda xp, f: saved_file(f, xp.arange(5.0), "a"), lambda xp, f: saved_file(f, xp.arange(5), "b.npy"),
  lambda xp, f: saved_file(f, xp.arange(5), "c.txt"), lambda xp, f: saved_bytes(f, xp.arange(3)[::-1]),
  lambda xp, f: saved_bytes(f, xp.arange(6).reshape(2, 3)[:, 1:]), lambda xp, f: f(io.BytesIO(), xp.arange(3), allow_pickle=False))
R("save", lambda xp, f: f(os.path.join(tempfile.gettempdir(), "no-such-folder-party", "x.npy"), xp.arange(3)),
  lambda xp, f: f(io.StringIO(), xp.arange(3)))


def npy_bytes(arr, version=None):
    """The bytes NumPy writes for an array in .npy format."""
    out = io.BytesIO()
    numpy.lib.format.write_array(out, numpy.asanyarray(arr), version=version)
    return out.getvalue()


def npz_bytes(compressed=False, **arrays):
    """The bytes NumPy writes for arrays in .npz format."""
    out = io.BytesIO()
    (numpy.savez_compressed if compressed else numpy.savez)(out, **arrays)
    return out.getvalue()


def loaded_file(f, data, name):
    """What f reads from a file of the given bytes, by its path."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, name)
        with open(path, "wb") as fid:
            fid.write(data)
        return f(path)


def whole_archive(z):
    """Everything an opened .npz archive says about itself."""
    with z:
        return (z.files, list(z), len(z), [z[name] for name in z.files], [z[name + ".npy"] for name in z.files],
                "a" in z, "zz" in z, sorted(z.keys()), [v for v in z.values()], [k for k, v in z.items()],
                z.get("zz", 5), z.get(z.files[0]), z.f.a, sorted(dir(z.f)))


LOAD_BYTES = [npy_bytes(make(numpy)) for make in SAVE_ARRAYS[:16]] + [
    npy_bytes(numpy.asfortranarray(numpy.arange(6.0).reshape(2, 3))), npy_bytes(numpy.asfortranarray(numpy.arange(24, dtype="i4").reshape(2, 3, 4))),
    npy_bytes(numpy.arange(5.0), version=(2, 0)), npy_bytes(numpy.arange(5, dtype="i2"), version=(3, 0)), npy_bytes(numpy.arange(40000.0).reshape(200, 200)),
]
ARCHIVE = npz_bytes(a=numpy.arange(3), b=numpy.array([[1.5, 2.5]], dtype="f4"), c=numpy.array(True), d=numpy.zeros((0, 2)))
C("load", *[lambda xp, f, data=data: f(io.BytesIO(data)) for data in LOAD_BYTES])
C("load",
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(4, dtype=">f8")))).astype(xp.float64),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.array([[1, -2], [3, 4]], dtype=">i4")))).astype(xp.int32),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(4, dtype=">u2")))).astype(xp.uint16),
  lambda xp, f: loaded_file(f, npy_bytes(numpy.arange(7.0)), "x.npy"), lambda xp, f: loaded_file(f, npy_bytes(numpy.arange(7)), "noext"),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(3.0))), allow_pickle=True, encoding="latin1", max_header_size=200),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(3.0)) + npy_bytes(numpy.arange(2)))),
  lambda xp, f: (lambda fid: [f(fid), f(fid)])(io.BytesIO(npy_bytes(numpy.arange(3.0)) + npy_bytes(numpy.arange(2)))),
  lambda xp, f: whole_archive(f(io.BytesIO(ARCHIVE))), lambda xp, f: whole_archive(f(io.BytesIO(npz_bytes(True, a=numpy.arange(100.0), b=numpy.ones((3, 3)))))),
  lambda xp, f: whole_archive(loaded_file(f, ARCHIVE, "x.npz")), lambda xp, f: f(io.BytesIO(npz_bytes())).files,
  lambda xp, f: f(io.BytesIO(npz_bytes(arr_0=numpy.arange(2))))["arr_0"], lambda xp, f: repr(f(io.BytesIO(ARCHIVE))),
  lambda xp, f: with_text_member(f), lambda xp, f: writable(f(io.BytesIO(npy_bytes(numpy.arange(3.0))))))
R("load",
  lambda xp, f: f(io.BytesIO(b"")), lambda xp, f: f(io.BytesIO(b"not an array file at all")), lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(10.0))[:-8])),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(10.0))[:20])), lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(10.0))[:7])),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.array([1, "a", None], dtype=object)))), lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(3))), encoding="utf8"),
  lambda xp, f: f(io.BytesIO(ARCHIVE))["zz"], lambda xp, f: (lambda z: z.f.zz)(f(io.BytesIO(ARCHIVE))), lambda xp, f: f(os.path.join(tempfile.gettempdir(), "no-such-file-party.npy")),
  lambda xp, f: f(io.BytesIO(b"\x93NUMPY\x09\x00" + npy_bytes(numpy.arange(3))[8:])), lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(3.0))), max_header_size=10),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(3)).replace(b"'shape': (3,)", b"'shape': [3 ]"))),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(3)).replace(b"'shape'", b"'shapo'"))),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(3)).replace(b"False", b"0    "))),
  lambda xp, f: f(io.BytesIO(npy_bytes(numpy.arange(3)).replace(b"{'descr'", b"('descr'"))),
  lambda xp, f: f(io.BytesIO(b"PK\x03\x04 but not a zip")))


def with_text_member(f):
    """What an archive gives for a member that is not an array: its bytes."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("notes.txt", "hello")
        archive.writestr("a.npy", npy_bytes(numpy.arange(2)))
    z = f(io.BytesIO(out.getvalue()))
    return z.files, z["notes.txt"], z["a"]


def writable(a):
    """The array after one of its elements is set: a loaded array can be changed."""
    a[0] = 5
    return a


def archive_members(data):
    """(names, bytes, compression) of the members of a .npz archive, and the arrays NumPy reads from it."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [(info.filename, archive.read(info), info.compress_type) for info in archive.infolist()]
    with numpy.load(io.BytesIO(data)) as z:
        return members, [z[name] for name in z.files]


def written_archive(f, *args, **kwds):
    """What f writes into an open binary file, taken apart."""
    out = io.BytesIO()
    f(out, *args, **kwds)
    return archive_members(out.getvalue())


def written_archive_file(f, name, *args, **kwds):
    """(names in the directory, what the archive holds) after f(path, ...) in a fresh directory."""
    with tempfile.TemporaryDirectory() as folder:
        f(os.path.join(folder, name), *args, **kwds)
        names = sorted(os.listdir(folder))
        with open(os.path.join(folder, names[0]), "rb") as fid:
            return names, archive_members(fid.read())


for archive_writer in ("savez", "savez_compressed"):
    C(archive_writer,
      lambda xp, f: written_archive(f, xp.arange(3), xp.array([[1.5, 2.5]], dtype=xp.float32)),
      lambda xp, f: written_archive(f, a=xp.arange(3), b=xp.array([True, False]), c=xp.array(2.5), d=xp.zeros((0, 3), dtype=xp.int32)),
      lambda xp, f: written_archive(f, xp.arange(3.0), x=[[1, 2], [3, 4]], y=7), lambda xp, f: written_archive(f),
      lambda xp, f: written_archive(f, xp.arange(5000.0), xp.zeros(100000, dtype=xp.uint8), allow_pickle=False),
      lambda xp, f: written_archive(f, arr_1=xp.arange(2), zeros=xp.zeros(3)),
      lambda xp, f: written_archive_file(f, "out", xp.arange(3)), lambda xp, f: written_archive_file(f, "out.npz", a=xp.arange(3.0)),
      lambda xp, f: written_archive_file(f, "out.dat", xp.arange(3)))
    R(archive_writer, lambda xp, f: written_archive(f, xp.arange(3), arr_0=xp.arange(2)),
      lambda xp, f: f(os.path.join(tempfile.gettempdir(), "no-such-folder-party", "x.npz"), xp.arange(3)))

# ---- text files

TEXT_TABLES = [
    lambda xp: xp.array([1.5, -2.0, 1e-300, 123456789.125]), lambda xp: xp.array([[1.5, -2.0], [xp.nan, xp.inf], [-xp.inf, 0.1]]),
    lambda xp: xp.arange(6).reshape(2, 3), lambda xp: xp.array([0.1, 0.2, 3.0], dtype=xp.float32), lambda xp: xp.array([[1, -2], [3, 4]], dtype=xp.int32),
    lambda xp: xp.array([True, False]), lambda xp: xp.zeros((0,)), lambda xp: xp.zeros((0, 3)), lambda xp: xp.zeros((3, 0)), lambda xp: [[1, 2], [3, 4]],
    lambda xp: xp.array([[1 + 2j, -3.5j], [0.5 - 1j, 2]]),
]


def text_written(f, X, binary=False, **kw):
    """What f writes into an open text (or binary) file."""
    out = io.BytesIO() if binary else io.StringIO()
    f(out, X, **kw)
    return out.getvalue()


def text_file_written(f, X, **kw):
    """The bytes of the file f writes by its path."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "out.txt")
        f(path, X, **kw)
        with open(path, "rb") as fid:
            return fid.read()


C("savetxt", *[lambda xp, f, make=make: text_written(f, make(xp)) for make in TEXT_TABLES])
C("savetxt",
  lambda xp, f: text_written(f, xp.arange(6).reshape(2, 3), fmt="%d"), lambda xp, f: text_written(f, xp.arange(6.).reshape(2, 3), fmt="%.3f", delimiter=","),
  lambda xp, f: text_written(f, xp.arange(6.).reshape(2, 3), fmt=["%d", "%.2e", "%8.3f"]), lambda xp, f: text_written(f, xp.arange(6.).reshape(2, 3), fmt=("%g", "%g", "%s"), delimiter="\t"),
  lambda xp, f: text_written(f, xp.arange(6.).reshape(2, 3), fmt="%d - %.1f - %g"), lambda xp, f: text_written(f, xp.arange(4.), newline="\r\n"),
  lambda xp, f: text_written(f, xp.arange(4.), header="a b\nc", footer="the end\nreally", comments="// "),
  lambda xp, f: text_written(f, xp.arange(4.), header="h", footer="f"), lambda xp, f: text_written(f, xp.arange(4.), fmt="%5.1f", header="h", comments=""),
  lambda xp, f: text_written(f, xp.array([[1.5, 2.5]]), binary=True), lambda xp, f: text_written(f, xp.array([[1.5, 2.5]]), binary=True, header="h", encoding="utf8"),
  lambda xp, f: text_file_written(f, xp.arange(6.).reshape(3, 2)), lambda xp, f: text_file_written(f, xp.arange(3), fmt="%d", header="café", encoding="utf8"),
  lambda xp, f: text_written(f, xp.array([[1 + 2j, -3.5j]]), fmt="%.2f"), lambda xp, f: text_written(f, xp.array([[1 + 2j, -3.5j]]), fmt="%.1f %.1f / %.1f %.1f"),
  lambda xp, f: text_written(f, xp.array([1.5, 2.5]), fmt="%s"), lambda xp, f: text_written(f, xp.array([[True, False]]), fmt="%d"),
  lambda xp, f: text_written(f, xp.array([1, 2]), fmt="%05d", delimiter="x"), lambda xp, f: text_written(f, xp.array([[0.1, 0.25]], dtype=xp.float32), fmt="%.10f"))
R("savetxt",
  lambda xp, f: text_written(f, xp.array(1.5)), lambda xp, f: text_written(f, xp.zeros((2, 2, 2))), lambda xp, f: text_written(f, xp.arange(6.).reshape(2, 3), fmt="%d %d"),
  lambda xp, f: text_written(f, xp.arange(6.).reshape(2, 3), fmt=["%d", "%d"]), lambda xp, f: text_written(f, xp.arange(3.), fmt=5),
  lambda xp, f: f(5, xp.arange(3.)), lambda xp, f: text_written(f, xp.arange(3.), fmt="no marks"), lambda xp, f: text_written(f, xp.array([xp.nan]), fmt="%d"),
  lambda xp, f: text_written(f, xp.array([[1 + 2j, 3j]]), fmt="%f %f %f"))


def text_file_read(f, text, **kw):
    """What f reads from a text file by its path."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "in.txt")
        with open(path, "w") as fid:
            fid.write(text)
        return f(path, **kw)


TEXT_TABLE = ["1 2 3", "4 5 6", "7.5 8.25 -9e2"]
C("loadtxt",
  lambda xp, f: f(TEXT_TABLE), lambda xp, f: f(["1,2", "", "3,4"], delimiter=","), lambda xp, f: f(["  1   2  ", "\t3\t4"]),
  *[lambda xp, f, k=k, lines=lines: f(lines, ndmin=k) for k in (0, 1, 2) for lines in ([], ["5"], ["5 6"], ["5", "6"], TEXT_TABLE)],
  lambda xp, f: f(TEXT_TABLE, usecols=(2, 0, 2)), lambda xp, f: f(TEXT_TABLE, usecols=-1), lambda xp, f: f(TEXT_TABLE, usecols=[1]), lambda xp, f: f(TEXT_TABLE, usecols=(0, -2), unpack=True),
  lambda xp, f: f(TEXT_TABLE, usecols=(2, 0), converters={2: lambda s: float(s) * 10}), lambda xp, f: f(TEXT_TABLE, converters={-1: lambda s: float(s) * 10}),
  lambda xp, f: f(TEXT_TABLE, converters=lambda s: float(s) + 1), lambda xp, f: f(["1 2", "3 4"], converters={0: lambda s: "7"}),
  lambda xp, f: f(["1 2", "3 4"], converters={0: lambda s: float(s.decode()) + 0.5}, encoding="bytes"),
  lambda xp, f: f(["1 2 # x", "# all", "3 4"]), lambda xp, f: f(["1 2 // x", "% all", "3 4"], comments=["//", "%"]), lambda xp, f: f(["1 2", "3 4"], comments=None),
  lambda xp, f: f(["1 2 ! x", "3 4"], comments="!"), lambda xp, f: f([b"1 2 # c"], comments=b"#"),
  lambda xp, f: f(["# c", "1 2", "", "3 4", "5 6"], max_rows=2), lambda xp, f: f(["# c", "x y", "", "3 4", "5 6"], skiprows=2), lambda xp, f: f(["3 4"], max_rows=0),
  lambda xp, f: f(["# c", "x y", "", "3 4", "5 6", "7 8"], skiprows=3, max_rows=1), lambda xp, f: f(["1 2"], skiprows=5),
  lambda xp, f: f(["1 -2", "+3 4"], dtype=int), lambda xp, f: f(["1 -2", "+3 4"], dtype=xp.int32), lambda xp, f: f(["1 0", "0 5"], dtype=bool),
  lambda xp, f: f(["0.1 2e3", "nan -inf"], dtype=xp.float32), lambda xp, f: f(["1 2"], dtype=None), lambda xp, f: f(["1 2"], dtype="float32"),
  lambda xp, f: f(["1 255"], dtype=xp.uint8), lambda xp, f: f(["-128 127"], dtype=xp.int8), lambda xp, f: f(["NaN INF -Infinity 1e-400 1E5 .5 5."]),
  lambda xp, f: f(["1+2j 3", "4j -1-1j"], dtype=complex), lambda xp, f: f([b"1 2", b"3 4"]), lambda xp, f: f([" 1 , 2 "], delimiter=","),
  lambda xp, f: f(["1\t2", "3\t4"], delimiter="\t"), lambda xp, f: f(["1;2", "3;4"], delimiter=b";"), lambda xp, f: f(['"1","2"'], delimiter=",", quotechar='"'),
  lambda xp, f: f(io.StringIO("1 2\n3 4\n")), lambda xp, f: f(io.BytesIO(b"1 2\n3 4\n")), lambda xp, f: f(["1 2\r\n", "3 4\r\n"]), lambda xp, f: f(io.StringIO("1 2\n3 4")),
  lambda xp, f: f(TEXT_TABLE, unpack=True), lambda xp, f: f(["1 2 3"], unpack=True), lambda xp, f: f(TEXT_TABLE, unpack=True, ndmin=2), lambda xp, f: f(["5", "6"], unpack=True, ndmin=2),
  lambda xp, f: f(l for l in ["1 2", "3 4"]), lambda xp, f: f(["# a", "# b"]), lambda xp, f: f(["1 2 3", "4 5"], usecols=(0, 1)),
  lambda xp, f: f([], usecols=(0, 1)), lambda xp, f: f([], usecols=(0, 1), ndmin=2), lambda xp, f: f([], dtype=xp.int32, ndmin=1),
  lambda xp, f: text_file_read(f, "1 2\n3 4\n"), lambda xp, f: text_file_read(f, "# h\n1,2\n\n3,4", delimiter=",", dtype=xp.int64),
  lambda xp, f: f(["0.1", "0.2", "1e-5", "123456789.123456789", "2.2250738585072014e-308", "1.7976931348623157e308", "4.9e-324"]))
R("loadtxt",
  lambda xp, f: f(["1,2", "   ", "3,4"], delimiter=","), lambda xp, f: f(["1 2", "3"]), lambda xp, f: f(TEXT_TABLE, usecols=5), lambda xp, f: f(TEXT_TABLE, converters={7: float}),
  lambda xp, f: f(["3 4"], skiprows=-1), lambda xp, f: f(["1.0 2"], dtype=int), lambda xp, f: f(["300"], dtype=xp.int8), lambda xp, f: f(["True"], dtype=bool),
  lambda xp, f: f(["1_0"]), lambda xp, f: f(["0x10"]), lambda xp, f: f(["1::2"], delimiter="::"), lambda xp, f: f(["1  2"], delimiter=" "), lambda xp, f: f(["1,2,"], delimiter=","),
  lambda xp, f: f(["1"], ndmin=3), lambda xp, f: f(5), lambda xp, f: f(["-1 2"], dtype=xp.uint8), lambda xp, f: f(["9223372036854775808"], dtype=xp.int64),
  lambda xp, f: f(["1e3"], dtype=xp.int64), lambda xp, f: f(["1,,3"], delimiter=","), lambda xp, f: f(["1 2\n3 4"]), lambda xp, f: f(["1 2"], comments=""),
  lambda xp, f: f(["1 2"], max_rows=1.5), lambda xp, f: f(["1 x"]), lambda xp, f: f(os.path.join(tempfile.gettempdir(), "no-such-file-party.txt")))

TEXT_GAPS = ["1 2 3", "4 5 6", "7.5 N/A -9e2"]
C("genfromtxt",
  lambda xp, f: f(TEXT_TABLE), lambda xp, f: f(TEXT_GAPS), lambda xp, f: f(["1,2,3", "4,,6", "7,x,"], delimiter=","), lambda xp, f: f(["1,2", "", "3,4"], delimiter=","),
  *[lambda xp, f, k=k, lines=lines: f(lines, ndmin=k) for k in (0, 1, 2) for lines in (["5"], ["5 6"], ["5", "6"], TEXT_TABLE)],
  lambda xp, f: f(["# h", "1 2 # c", "3 4"]), lambda xp, f: f(["% h", "1 2 % c", "3 4"], comments="%"), lambda xp, f: f(["1 2", "3 4"], comments=None),
  lambda xp, f: f(["junk", "more junk", "1 2", "3 4"], skip_header=2), lambda xp, f: f(["1 2", "3 4", "end", "of file"], skip_footer=2),
  lambda xp, f: f(["h", "1 2", "3 4", "5 6", "t"], skip_header=1, skip_footer=1), lambda xp, f: f(TEXT_TABLE, usecols=(2, 0)), lambda xp, f: f(TEXT_TABLE, usecols=-1),
  lambda xp, f: f(TEXT_TABLE, usecols=(0, -1), unpack=True), lambda xp, f: f(TEXT_TABLE, unpack=True), lambda xp, f: f(TEXT_TABLE, max_rows=2), lambda xp, f: f(["# c", "", "1 2", "3 4", "5 6"], max_rows=1),
  lambda xp, f: f(["1 2", "x 4"], dtype=int), lambda xp, f: f(["1 2.7", "3 4"], dtype=xp.int32), lambda xp, f: f(["1 2", "3 4"], dtype=xp.float32),
  lambda xp, f: f(["TRUE false", "x True"], dtype=bool), lambda xp, f: f(["1 2", "3 4"], dtype=None), lambda xp, f: f(["1 2.5", "3 4"], dtype=None, usecols=1),
  lambda xp, f: f(["1.5 2", "3 nan"], dtype=None), lambda xp, f: f(["1+2j 3j"], dtype=complex), lambda xp, f: f(["1,2", ",4"], delimiter=",", filling_values=-5),
  lambda xp, f: f(["1,2", ",x"], delimiter=",", filling_values=[10, 20]), lambda xp, f: f(["1,N/A", "3,4"], delimiter=",", missing_values="N/A", filling_values=0.5, loose=False),
  lambda xp, f: f(["1,2", "-,4"], delimiter=",", missing_values=["-"], loose=False), lambda xp, f: f(["1,2", "?,?"], delimiter=",", missing_values={1: "?", 0: ["?", "x"]}, loose=False),
  lambda xp, f: f(["1 2", "3", "5 6"], invalid_raise=False), lambda xp, f: f(["1 2", "3 4", "5"], skip_footer=1), lambda xp, f: f(["1 2", "3 4 5", "6 7", "8"], skip_footer=2, invalid_raise=False),
  lambda xp, f: f([" 1 , 2 ", "3,4 "], delimiter=",", autostrip=True), lambda xp, f: f(["123456", "789012"], delimiter=2), lambda xp, f: f(["123456", "789012"], delimiter=[1, 3, 2]),
  lambda xp, f: f([b"1 2", b"3 4"]), lambda xp, f: f(io.StringIO("1 2\n3 4\n")), lambda xp, f: f(io.BytesIO(b"1,2\n3,4\n"), delimiter=","), lambda xp, f: f(["1 2\r\n", "3 4\r\n"]),
  lambda xp, f: text_file_read(f, "# h\n1,2\n\n3,4", delimiter=","), lambda xp, f: f([]), lambda xp, f: f(["# only"]),
  lambda xp, f: f([], usecols=1), lambda xp, f: f([], usecols=(0, 2), dtype=xp.int32, ndmin=2), lambda xp, f: f(l for l in ["1 2", "3 4"]),
  lambda xp, f: f(["1 2", "3 4"], converters={1: lambda s: float(s) * 2}), lambda xp, f: f(["1\t2\t", "3\t\t4"], delimiter="\t"), lambda xp, f: f(["1 2 3"], usecols=(0, 2), dtype=xp.int64),
  lambda xp, f: f(["0.1 inf", "-inf 1e400"]), lambda xp, f: f(["1;2", "3;4"], delimiter=b";", comments=b"#"))
R("genfromtxt",
  lambda xp, f: f(["1 2", "3"]), lambda xp, f: f(TEXT_TABLE, max_rows=1, skip_footer=1), lambda xp, f: f(TEXT_TABLE, max_rows=0), lambda xp, f: f(5),
  lambda xp, f: f(["1 x"], loose=False), lambda xp, f: f(TEXT_TABLE, converters=[float]), lambda xp, f: f(TEXT_TABLE, ndmin=3), lambda xp, f: f(TEXT_TABLE, usecols=(0, 7)),
  lambda xp, f: f(os.path.join(tempfile.gettempdir(), "no-such-file-party.txt")))

C("fromstring",
  lambda xp, f: f("1 2 3", sep=" "), lambda xp, f: f("1,2, 3", sep=","), lambda xp, f: f("1, 2,3.5", sep=", "), lambda xp, f: f("", sep=" "),
  lambda xp, f: f("1 2 3", sep=" ", count=2), lambda xp, f: f("1 2 3", dtype=int, sep=" "), lambda xp, f: f("1 2 3", dtype=xp.float32, sep=" "),
  lambda xp, f: f("  1.5\n2e3\tnan  -inf ", sep=" "), lambda xp, f: f("7", xp.int32, sep=","), lambda xp, f: f("1 2 3", sep=" ", count=3))
R("fromstring", lambda xp, f: f("1 2", sep=""), lambda xp, f: f("1.5 2", dtype=int, sep=" "), lambda xp, f: f("1 x 3", sep=" "),
  lambda xp, f: f("1,2", sep=" "))


# ================================================================ arrays as text

# ---------------------------------------------------------------- numbers and arrays as text (all compared exactly)

def text_peer(f, name):
    """The function called `name` from the module that the function under test `f` is from."""
    if getattr(numpy, f.__name__, None) is f:
        return getattr(numpy, name)
    return getattr(f, "__wrapped__", f).__globals__[name]


def text_tried(f, *args, **kwargs):
    """What a call gives, or the name of the exception type it raises."""
    try:
        return f(*args, **kwargs)
    except Exception as e:
        return type(e).__name__


def text_scalar(xp, value, dtype):
    """A number of the module's own scalar type for a dtype name; a plain float for float64."""
    return value if dtype == "float64" else xp.array(value, dtype=xp.dtype(dtype))[()]


TEXT_SPECIAL = [0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e23, 5e-324, 9007199254740993.0, 1e22, 0.1,
                0.5, 1.5, 2.5, 0.25, 1e16, 1e-5, 0.0001, 999999.5, 9.5, 99.99, 2.0 ** -1022, 1.7976931348623157e308]


def text_random_float(rnd):
    """A float drawn from many magnitudes: any bit pattern, powers of two, short decimals, whole numbers, edge values."""
    c = rnd.random()
    if c < 0.3:
        return struct.unpack("d", struct.pack("Q", rnd.getrandbits(64)))[0]
    if c < 0.45:
        return rnd.choice([1, -1]) * 2.0 ** rnd.randint(-1074, 1023)
    if c < 0.65:
        return round(rnd.uniform(-1000, 1000), rnd.randint(0, 6))
    if c < 0.75:
        return float(rnd.randint(-10 ** 6, 10 ** 6))
    if c < 0.9:
        return float(f"{rnd.randint(1, 9999)}e{rnd.randint(-320, 305)}")
    return rnd.choice(TEXT_SPECIAL)


def text_float_sweep(xp, f, seed, dtype, count, positional):
    """The texts of `count` random numbers of one dtype, each with a random choice of the arguments."""
    rnd = random.Random(seed)
    out = []
    for _ in range(count):
        x = text_scalar(xp, text_random_float(rnd), dtype)
        kw = {}
        if rnd.random() < 0.6:
            kw["precision"] = rnd.choice([0, 1, 2, 3, 5, 8, 17, 30])
        if rnd.random() < 0.4:
            kw["unique"] = rnd.choice([True, False])
        if rnd.random() < 0.5:
            kw["trim"] = rnd.choice("k.0-")
        if rnd.random() < 0.3:
            kw["sign"] = rnd.choice([True, False])
        if rnd.random() < 0.3:
            kw["pad_left"] = rnd.choice([0, 1, 3, 8])
        if rnd.random() < 0.3:
            kw["min_digits"] = rnd.choice([0, 1, 3, 8, 20])
        if positional and rnd.random() < 0.3:
            kw["fractional"] = rnd.choice([True, False])
        if positional and rnd.random() < 0.3:
            kw["pad_right"] = rnd.choice([0, 1, 3, 8])
        if not positional and rnd.random() < 0.3:
            kw["exp_digits"] = rnd.choice([0, 1, 2, 3, 4, 5, 7])
        out.append(text_tried(f, x, **kw))
    return out


for text_dtype in ("float64", "float32", "float16"):
    C("format_float_positional",
      lambda xp, f, d=text_dtype: text_float_sweep(xp, f, 11, d, 600, True),
      lambda xp, f, d=text_dtype: [f(text_scalar(xp, v, d)) for v in TEXT_SPECIAL[:20]],
      lambda xp, f, d=text_dtype: [f(text_scalar(xp, 2.0 ** k, d)) for k in range(-24, 16)])
    C("format_float_scientific",
      lambda xp, f, d=text_dtype: text_float_sweep(xp, f, 12, d, 600, False),
      lambda xp, f, d=text_dtype: [f(text_scalar(xp, v, d)) for v in TEXT_SPECIAL[:20]],
      lambda xp, f, d=text_dtype: [f(text_scalar(xp, 2.0 ** k, d)) for k in range(-24, 16)])

C("format_float_positional",
  lambda xp, f: [f(2.0 ** k) for k in range(-1074, 1024, 7)],
  lambda xp, f: f(1.5, precision=5, unique=False),
  lambda xp, f: f(1.5, precision=5),
  lambda xp, f: f(1.5, min_digits=5),
  lambda xp, f: f(0.1, min_digits=20),
  lambda xp, f: f(0.3, min_digits=20, trim="-"),
  lambda xp, f: f(123.456, precision=2, fractional=False),
  lambda xp, f: f(123456.0, precision=2, fractional=False, unique=False),
  lambda xp, f: f(0.000123456, precision=2, fractional=False),
  lambda xp, f: [f(v, precision=0) for v in (0.5, 1.5, 2.5, 0.4999, 9.5, 99.5)],
  lambda xp, f: [f(v, precision=2, unique=False) for v in (0.0001, 0.006, 0.005, 0.015, 0.996, 1e-300)],
  lambda xp, f: [f(1.0, trim=t) for t in "k.0-"],
  lambda xp, f: [f(1.25, precision=1, unique=False, trim=t) for t in "k.0-"],
  lambda xp, f: f(-1.5, pad_left=5, pad_right=5, sign=True),
  lambda xp, f: f(1.0, pad_left=5, pad_right=5, trim="-"),
  lambda xp, f: [f(v, sign=True, pad_left=8, pad_right=3) for v in (xp.nan, xp.inf, -xp.inf, 0.0, -0.0)],
  lambda xp, f: [f(v) for v in (1, True, 10 ** 20, xp.array(0.1, dtype=xp.float32), xp.array(7))],
  lambda xp, f: f(1e23, min_digits=0),
  lambda xp, f: f(5e-324),
  lambda xp, f: f(5e-324, unique=False, precision=1080))
R("format_float_positional",
  lambda xp, f: f("1.5"),
  lambda xp, f: f(None),
  lambda xp, f: f(1 + 2j),
  lambda xp, f: f(xp.array([1.5, 2.5])),
  lambda xp, f: f(1.5, unique=False),
  lambda xp, f: f(1.5, precision=-1),
  lambda xp, f: f(1.5, pad_left=-1),
  lambda xp, f: f(1.5, pad_right=-1),
  lambda xp, f: f(1.5, min_digits=-1),
  lambda xp, f: f(1.5, precision=3, min_digits=5),
  lambda xp, f: f(1.5, precision=0, fractional=False),
  lambda xp, f: f(1.5, trim="x"))
C("format_float_scientific",
  lambda xp, f: [f(2.0 ** k) for k in range(-1074, 1024, 7)],
  lambda xp, f: f(1.5, precision=5, unique=False),
  lambda xp, f: f(1.5, precision=5),
  lambda xp, f: f(1.5, min_digits=5),
  lambda xp, f: f(0.1, min_digits=20),
  lambda xp, f: [f(1.0, trim=t) for t in "k.0-"],
  lambda xp, f: [f(1.0001, precision=3, unique=False, trim=t) for t in "k.0-"],
  lambda xp, f: [f(604171.0, precision=1, trim=t) for t in "k.0-"],
  lambda xp, f: [f(v, exp_digits=n) for v in (1.0, 1.5e-7, 1e100, 1e-300) for n in (0, 1, 2, 3, 5, 7)],
  lambda xp, f: [f(v, precision=0) for v in (5.5, 6.5, 9.9996, 0.95, 9.5e22)],
  lambda xp, f: [f(v, precision=3) for v in (123456789.0, 9.9996, 0.00099995)],
  lambda xp, f: f(-1.5, pad_left=5, sign=True),
  lambda xp, f: [f(v, sign=True, pad_left=8) for v in (xp.nan, xp.inf, -xp.inf, 0.0, -0.0)],
  lambda xp, f: [f(v) for v in (1, True, 10 ** 20, xp.array(0.1, dtype=xp.float32), xp.array(7))],
  lambda xp, f: f(5e-324, unique=False, precision=30))
R("format_float_scientific",
  lambda xp, f: f("1.5"),
  lambda xp, f: f(None),
  lambda xp, f: f(1 + 2j),
  lambda xp, f: f(xp.array([1.5, 2.5])),
  lambda xp, f: f(1.5, unique=False),
  lambda xp, f: f(1.5, precision=-1),
  lambda xp, f: f(1.5, pad_left=-1),
  lambda xp, f: f(1.5, exp_digits=-1),
  lambda xp, f: f(1.5, min_digits=-1),
  lambda xp, f: f(1.5, precision=3, min_digits=5),
  lambda xp, f: f(1.5, trim="x"))


TEXT_DTYPES = ["float64", "float64", "float64", "float32", "float16", "int64", "int32", "uint8", "uint64", "bool",
               "complex128", "complex64"]


def text_random_array(xp, rnd):
    """A random array: any of the printable dtypes, none to four dimensions, values of like or mixed magnitudes."""
    c = rnd.random()
    shape = (() if c < 0.1 else (rnd.randint(1, 30),) if c < 0.5 else (rnd.randint(1, 8), rnd.randint(1, 12))
             if c < 0.8 else (rnd.randint(1, 4), rnd.randint(1, 4), rnd.randint(1, 8)) if c < 0.95
             else (rnd.randint(1, 3), rnd.randint(1, 3), rnd.randint(1, 3), rnd.randint(1, 5)))
    n = 1
    for m in shape:
        n *= m
    dtype = rnd.choice(TEXT_DTYPES)
    alike, scale = rnd.random() < 0.5, 10.0 ** rnd.randint(-6, 9)
    odd = [float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 1e8, 0.0001, 99999999.0, 1e6, 999999.9, 1000.0, 1e16]

    def one():
        c = rnd.random()
        if c > 0.93:
            return rnd.choice(odd[:5] if alike else odd)
        if alike:
            return rnd.uniform(-1, 1) * scale
        if c < 0.25:
            return rnd.uniform(-1, 1) * 10.0 ** rnd.randint(-12, 12)
        if c < 0.5:
            return round(rnd.uniform(-1000, 1000), rnd.randint(0, 6))
        if c < 0.7:
            return float(rnd.randint(-100, 100))
        return rnd.uniform(0, 1)

    if dtype.startswith("float"):
        data = [one() for _ in range(n)]
    elif dtype.startswith("complex"):
        data = [complex(one(), one()) for _ in range(n)]
    elif dtype == "bool":
        data = [rnd.random() < 0.5 for _ in range(n)]
    elif dtype.startswith("uint"):
        data = [rnd.randint(0, 255 if dtype == "uint8" else 2 ** 64 - 1) for _ in range(n)]
    else:
        data = [rnd.randint(-10 ** rnd.randint(0, 9), 10 ** rnd.randint(0, 9)) for _ in range(n)]
    return xp.array(data, dtype=xp.dtype(dtype)).reshape(shape)


def text_array_sweep(xp, f, seed, count, every_keyword):
    """The texts of `count` random arrays, each with a random choice of the arguments."""
    rnd = random.Random(seed)
    out = []
    for _ in range(count):
        a = text_random_array(xp, rnd)
        kw = {}
        if rnd.random() < 0.3:
            kw["precision"] = rnd.choice([0, 1, 2, 3, 5, 12])
        if rnd.random() < 0.3:
            kw["suppress_small"] = rnd.choice([True, False])
        if rnd.random() < 0.3:
            kw["max_line_width"] = rnd.choice([10, 20, 40, 75, 120])
        if every_keyword:
            if rnd.random() < 0.3:
                kw["separator"] = rnd.choice([", ", ",", " ", "  ", " ; ", ""])
            if rnd.random() < 0.2:
                kw["prefix"] = rnd.choice(["", "array(", "xxxxxxxxxx"])
            if rnd.random() < 0.2:
                kw["suffix"] = rnd.choice(["", ")", "yyyyy"])
            if rnd.random() < 0.3:
                kw["threshold"] = rnd.choice([0, 3, 10, 50, 1000])
            if rnd.random() < 0.3:
                kw["edgeitems"] = rnd.choice([0, 1, 2, 3, 5])
            if rnd.random() < 0.3:
                kw["sign"] = rnd.choice(["-", "+", " "])
            if rnd.random() < 0.4:
                kw["floatmode"] = rnd.choice(["fixed", "unique", "maxprec", "maxprec_equal"])
        out.append(text_tried(f, a, **kw))
    return out


def text_with(f, a, **options):
    """What `f(a)` gives while its module's print options are changed to `options`."""
    with text_peer(f, "printoptions")(**options):
        return f(a)


TEXT_ARRAYS = [
    lambda xp: xp.array([1.0, 2.5, -3.25]),
    lambda xp: xp.array([1.0, 2.0, 3.0]),
    lambda xp: xp.array([0.1, 0.123456789012, 1e-5]),
    lambda xp: xp.array([1e-10, 1.0, 1e10]),
    lambda xp: xp.array([1.5, xp.nan, xp.inf, -xp.inf, -0.0]),
    lambda xp: xp.array([xp.nan, xp.inf]),
    lambda xp: xp.array([99999999.0, 1.0]),
    lambda xp: xp.array([100000000.0, 1.0]),
    lambda xp: xp.array([0.0001, 0.1]),
    lambda xp: xp.array([0.00009, 0.09]),
    lambda xp: xp.array([1.0, 1000.0]),
    lambda xp: xp.array([1.0, 1000.5]),
    lambda xp: xp.array([1.0, 1001.0]),
    lambda xp: xp.array([0.1, 0.0001, 999999.9], dtype=xp.float32),
    lambda xp: xp.array([0.1, 1000000.0], dtype=xp.float32),
    lambda xp: xp.array([3.4e38, 1e-38], dtype=xp.float32),
    lambda xp: xp.array([0.1, 999.0, 1000.0], dtype=xp.float16),
    lambda xp: xp.array([1.0, 0.333251953125], dtype=xp.float16),
    lambda xp: xp.array([1, -20, 300]),
    lambda xp: xp.array([1, 20, 300], dtype=xp.int32),
    lambda xp: xp.array([0, 255], dtype=xp.uint8),
    lambda xp: xp.array([2 ** 63 - 1, -2 ** 63]),
    lambda xp: xp.array([2 ** 64 - 1, 0], dtype=xp.uint64),
    lambda xp: xp.array([True, False, True]),
    lambda xp: xp.array([1 + 2j, -3.5 - 0.25j, 1e-3j]),
    lambda xp: xp.array([complex(xp.nan, xp.inf), complex(-xp.inf, -0.0), 1.5 + 0j]),
    lambda xp: xp.array([1 + 2j, 1e10 - 1e-10j], dtype=xp.complex64),
    lambda xp: xp.array(1.5),
    lambda xp: xp.array(-0.0),
    lambda xp: xp.array(xp.nan),
    lambda xp: xp.array(1e16),
    lambda xp: xp.array(1e-5),
    lambda xp: xp.array(0.1, dtype=xp.float32),
    lambda xp: xp.array(1000000.0, dtype=xp.float32),
    lambda xp: xp.array(1000.0, dtype=xp.float16),
    lambda xp: xp.array(7),
    lambda xp: xp.array(7, dtype=xp.uint8),
    lambda xp: xp.array(True),
    lambda xp: xp.array(1 + 2j),
    lambda xp: xp.array(2j),
    lambda xp: xp.array(complex(-0.0, 2.0)),
    lambda xp: xp.array(complex(0.0, xp.nan)),
    lambda xp: xp.array(complex(xp.nan, xp.nan)),
    lambda xp: xp.array(complex(1e20, -xp.inf), dtype=xp.complex64),
    lambda xp: xp.array([]),
    lambda xp: xp.array([], dtype=xp.int64),
    lambda xp: xp.array([], dtype=xp.float32),
    lambda xp: xp.zeros((0, 3)),
    lambda xp: xp.zeros((2, 0, 3), dtype=xp.int32),
    lambda xp: xp.zeros((1, 0), dtype=xp.bool_),
    lambda xp: xp.arange(12).reshape(3, 4),
    lambda xp: xp.arange(24.0).reshape(2, 3, 4) / 7,
    lambda xp: xp.arange(120).reshape(2, 3, 4, 5),
    lambda xp: xp.arange(40.0) * 1.5,
    lambda xp: xp.linspace(0, 1, 30),
    lambda xp: xp.linspace(-1e5, 1e5, 23).reshape(23, 1),
    lambda xp: xp.arange(1001),
    lambda xp: xp.arange(2000.0) / 3,
    lambda xp: xp.arange(2400).reshape(40, 60),
    lambda xp: xp.arange(3000.0).reshape(3, 10, 100) - 1500.5,
    lambda xp: xp.arange(1500, dtype=xp.int32).reshape(1500, 1),
    lambda xp: xp.arange(1002) % 2 == 0,
    lambda xp: (xp.arange(1200) * (1 + 0.5j)).reshape(2, 600),
    lambda xp: xp.array([[1.5, 2.25], [1e-3, 4.0]], dtype=xp.float32),
]

for text_name in ("array2string", "array_repr", "array_str"):
    C(text_name,
      lambda xp, f: [text_tried(f, make(xp)) for make in TEXT_ARRAYS],
      lambda xp, f: [text_tried(f, make(xp), 30, 3, True) for make in TEXT_ARRAYS],
      lambda xp, f: [text_tried(f, make(xp), max_line_width=120, precision=12) for make in TEXT_ARRAYS],
      lambda xp, f: [text_with(f, make(xp), precision=4, linewidth=50, threshold=20, edgeitems=2)
                     for make in TEXT_ARRAYS],
      lambda xp, f: [text_with(f, make(xp), nanstr="NaN!", infstr="oo", sign="+", suppress=True)
                     for make in TEXT_ARRAYS],
      lambda xp, f: [text_with(f, make(xp), floatmode=mode, sign=" ", precision=3) for make in TEXT_ARRAYS
                     for mode in ("fixed", "unique", "maxprec", "maxprec_equal")],
      lambda xp, f: text_with(f, xp.arange(6.0).reshape(2, 3), formatter={"float_kind": lambda x: f"<{x:.1f}>"}),
      lambda xp, f: text_with(f, xp.arange(6), formatter={"all": lambda x: "x" * int(x + 1)}, linewidth=12),
      lambda xp, f: f(xp.array(["a", "bc"])))
    R(text_name,
      lambda xp, f: f([1, 2]),
      lambda xp, f: f(3),
      lambda xp, f: f(xp.array([1.5, 2.5]), precision=-1),
      lambda xp, f: f(xp.array([1.5, 2.5]), precision=1.5))

C("array2string",
  lambda xp, f: text_array_sweep(xp, f, 21, 1500, True),
  lambda xp, f: [f(make(xp), separator=", ", prefix="array(", suffix=")") for make in TEXT_ARRAYS],
  lambda xp, f: [f(make(xp), threshold=5, edgeitems=e) for make in TEXT_ARRAYS for e in (0, 1, 4)],
  lambda xp, f: [f(a, threshold=5, edgeitems=-1) for a in (xp.arange(10), xp.arange(12.0).reshape(3, 4) / 7)],
  lambda xp, f: [f(xp.array([1, -2, 30]), sign=s) for s in "-+ "] + [f(xp.array([1, 2, 30]), sign=s) for s in "-+ "],
  lambda xp, f: [f(xp.array([1.5, xp.nan, -2.25]), sign=s, floatmode=m) for s in "-+ "
                 for m in ("fixed", "unique", "maxprec", "maxprec_equal")],
  lambda xp, f: f(xp.array([1.5, 2.5]), precision=-1, floatmode="unique"),
  lambda xp, f: f(xp.array([1, 2]), precision=-1),
  lambda xp, f: f(xp.array([1.123456789, 2.5]), precision=xp.array(3)[()]),
  lambda xp, f: f(xp.array([1.5, 2.5]), threshold=1.5, edgeitems=1),
  lambda xp, f: f(xp.arange(3.0), formatter={"float_kind": lambda x: "%.2f" % x}),
  lambda xp, f: f(xp.arange(3), formatter={"int": lambda x: hex(x)}),
  lambda xp, f: f(xp.arange(3), formatter={"int_kind": lambda x: "k", "int": lambda x: "i", "float": lambda x: "f"}),
  lambda xp, f: f(xp.arange(3), formatter={"all": lambda x: "a", "int": None, "float_kind": lambda x: "f"}),
  lambda xp, f: f(xp.arange(3.0), formatter={"all": lambda x: "a", "float": lambda x: "f"}),
  lambda xp, f: f(xp.array([True, False]), formatter={"bool": lambda x: "T" if x else "F"}),
  lambda xp, f: f(xp.array([1 + 2j, 3j]), formatter={"complex_kind": lambda x: "c"}),
  lambda xp, f: f(xp.array([1 + 2j, 3j]), formatter={"complexfloat": lambda x: "cf", "float_kind": lambda x: "f"}),
  lambda xp, f: f(xp.array(["a", "b"]), formatter={"str_kind": lambda x: "s"}),
  lambda xp, f: f(xp.array([1.5, 2.5]), formatter={"float_kind": lambda x: "a\nbb"}),
  lambda xp, f: f(xp.arange(6).reshape(2, 3), formatter={"all": lambda x: "a\nbb"}),
  lambda xp, f: f(xp.arange(8), formatter={"all": lambda x: "long\nword" * 2}, max_line_width=30),
  lambda xp, f: f(xp.arange(2000).reshape(2, 1000), formatter={"all": lambda x: "<%d>" % x}),
  lambda xp, f: f(xp.arange(100.0), max_line_width=1),
  lambda xp, f: f(xp.arange(30).reshape(2, 15), max_line_width=24, prefix="p" * 10, suffix="s" * 5))
R("array2string",
  lambda xp, f: f(xp.array([1.5, 2.5]), threshold="a"),
  lambda xp, f: f(xp.array([1.5, 2.5]), threshold=float("nan")),
  lambda xp, f: f(xp.array([1.5, 2.5]), sign="x"),
  lambda xp, f: f(xp.array([1.5, 2.5]), floatmode="x"),
  lambda xp, f: f(xp.array([1.5, 2.5]), formatter={"float_kind": lambda x: ""}))
C("array_repr",
  lambda xp, f: text_array_sweep(xp, f, 22, 1000, False),
  lambda xp, f: [f(xp.arange(n, dtype=xp.int32)) for n in range(10, 30)],
  lambda xp, f: [f(xp.arange(n, dtype=xp.float32), w) for n in (5, 11, 12) for w in range(30, 60)],
  lambda xp, f: text_with(f, xp.arange(3), override_repr=lambda a: "mine"))
C("array_str",
  lambda xp, f: text_array_sweep(xp, f, 23, 1000, False),
  lambda xp, f: [f(text_scalar_array) for text_scalar_array in
                 [xp.array(v, dtype=xp.dtype(d)) for d in ("float64", "float32", "float16")
                  for v in TEXT_SPECIAL + [999.0, 1000.0, 999999.0, 1000000.0, 123456.7, 9.99e-5, 0.00010001]]],
  lambda xp, f: [f(xp.array(complex(a, b), dtype=xp.dtype(d))) for d in ("complex128", "complex64")
                 for a in (0.0, -0.0, 1.5, 1e20, 1e-7, xp.nan, xp.inf, -xp.inf) for b in (0.0, -0.0, 2.0, -1e6, 1e-9,
                                                                                         xp.nan, xp.inf, -xp.inf)])


def text_set_then_show(xp, f, *args, **options):
    """The print options and an array's texts after set_printoptions(**options); the old options are put back."""
    get = text_peer(f, "get_printoptions")
    before = get()
    a = xp.array([[1.123456789, 1e-10, xp.nan], [-xp.inf, 1234.5, 0.0]])
    try:
        f(*args, **options)
        return get(), text_peer(f, "array_repr")(a), text_peer(f, "array_str")(a), text_peer(f, "array2string")(a)
    finally:
        f(**before)


def text_block_then_show(xp, f, *args, **options):
    """What a printoptions block gives, an array's text inside it, and the options once it is left."""
    a = xp.arange(40.0).reshape(2, 20) / 3
    with f(*args, **options) as inside:
        text = text_peer(f, "array_repr")(a)
    shown = {key: value for key, value in inside.items() if key != "formatter"}
    return shown, text, text_peer(f, "get_printoptions")()


C("get_printoptions",
  lambda xp, f: f(),
  lambda xp, f: list(f()),
  lambda xp, f: (f().update(precision=1), f())[1],
  lambda xp, f: text_block_then_show(xp, text_peer(f, "printoptions"), precision=3, sign="+")[2] == f())
C("set_printoptions",
  lambda xp, f: text_set_then_show(xp, f),
  lambda xp, f: text_set_then_show(xp, f, precision=3),
  lambda xp, f: text_set_then_show(xp, f, precision=3, threshold=4, edgeitems=1, linewidth=30, suppress=1,
                                   nanstr="NA", infstr="INF", sign="+", floatmode="fixed"),
  lambda xp, f: text_set_then_show(xp, f, 2, 5, 1, 40, True, "n", "i", None, " ", "maxprec_equal"),
  lambda xp, f: text_set_then_show(xp, f, floatmode="unique", suppress=0, threshold=1e9),
  lambda xp, f: text_set_then_show(xp, f, legacy=False),
  lambda xp, f: text_set_then_show(xp, f, formatter={"float_kind": lambda x: "f"})[1:],
  lambda xp, f: text_set_then_show(xp, f, override_repr=lambda a: "mine")[1:],
  lambda xp, f: (text_set_then_show(xp, f, precision=3), text_peer(f, "get_printoptions")())[1])
R("set_printoptions",
  lambda xp, f: f(precision=1.5),
  lambda xp, f: f(precision="a"),
  lambda xp, f: f(threshold="a"),
  lambda xp, f: f(threshold=float("nan")),
  lambda xp, f: f(sign="x"),
  lambda xp, f: f(floatmode="x"),
  lambda xp, f: f(colour="blue"))
C("printoptions",
  lambda xp, f: text_block_then_show(xp, f),
  lambda xp, f: text_block_then_show(xp, f, precision=2),
  lambda xp, f: text_block_then_show(xp, f, 3, 10, 2, 40),
  lambda xp, f: text_block_then_show(xp, f, precision=2, suppress=True, threshold=5, floatmode="fixed", sign=" "),
  lambda xp, f: text_block_then_show(xp, f, formatter={"all": lambda x: "e"}),
  lambda xp, f: (text_tried(text_block_then_show, xp, f, floatmode="x"), text_peer(f, "get_printoptions")()))
R("printoptions",
  lambda xp, f: text_block_then_show(xp, f, sign="x"),
  lambda xp, f: text_block_then_show(xp, f, precision="a"),
  lambda xp, f: text_block_then_show(xp, f, colour="blue"))


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:] or None) else 0)
