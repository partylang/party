"""Checks party/numpy/_ma.py against numpy.ma, name by name.

    path/to/python tests/numpy/ma.py [name ...]        (a name as it is printed: masked_where, MaskedArray.sum)
    PARTY_NUMPY_LIB_ON=numpy path/to/python tests/numpy/ma.py        its logic on NumPy's arrays, apart from the cup's

A case is a function of (np, ma): an array module and its masked arrays. It is run with both libraries, and the results
must have the same type, dtype, shape, mask, fill value, printed text and bytes (those under the mask too), or be the
same class of exception. CLOSE names what is compared to a tolerance, and why. One line is printed per name,
`name: same/total`, then the total. A public name of numpy.ma that _ma does not have counts as one failure.
"""
import copy
import inspect
import operator
import os
import pickle
import sys
import warnings

import numpy
import numpy.ma

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import party.numpy
from party.numpy import _ma

HERE = numpy if os.environ.get("PARTY_NUMPY_LIB_ON") == "numpy" else party.numpy
CASES = {}
MODULES = {"core", "extras"}            # numpy.ma's own files, which are not names for users
CLOSE = {       # sums taken in another order, or done by linear algebra: the last digits may differ
    "cov": 1e-13, "corrcoef": 1e-13, "polyfit": 1e-9, "var": 1e-14, "std": 1e-14, "MaskedArray.var": 1e-14, "MaskedArray.std": 1e-14,
}

SETS = {"unique", "union1d", "intersect1d", "setxor1d", "setdiff1d", "isin", "in1d"}    # which masked element stands for all is the sort's choice


def C(name, *cases):
    CASES.setdefault(name, []).extend(cases)


ARRAYS = [
    lambda np, ma: ma.array([1, 2, 3, 4], mask=[0, 1, 0, 0]),
    lambda np, ma: ma.array([1.5, -2.0, 0.0, 4.25], mask=[0, 0, 1, 0]),
    lambda np, ma: ma.array([1.5, -2.0, 0.0, 4.25]),
    lambda np, ma: ma.array(np.arange(12.0).reshape(3, 4) / 7 - 0.5, mask=[[0, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 1]]),
    lambda np, ma: ma.array(np.arange(12).reshape(3, 4), mask=np.arange(12).reshape(3, 4) % 5 == 0, fill_value=-1),
    lambda np, ma: ma.array([[3, 1], [2, 2]], mask=True),
    lambda np, ma: ma.array([np.nan, 1.0, np.inf, -0.0, 3.0], mask=[0, 0, 0, 0, 1]),
    lambda np, ma: ma.array([1.5, 2.5, 0.1], mask=[0, 1, 0], dtype=np.float32, fill_value=7),
    lambda np, ma: ma.array([3, 200, 7], mask=[1, 0, 0], dtype=np.uint8),
    lambda np, ma: ma.array([True, False, True], mask=[0, 0, 1]),
    lambda np, ma: ma.array([1 + 2j, -1.0, 3j], mask=[0, 1, 0]),
    lambda np, ma: ma.array(5.0), lambda np, ma: ma.array(5, mask=True), lambda np, ma: ma.array([], dtype=float),
    lambda np, ma: np.array([1.0, -4.0, 2.0, 0.5]), lambda np, ma: [1, 2, 3, 4],
    lambda np, ma: ma.array([4, 1, 3, 1, 9], mask=[0, 0, 0, 0, 0]), lambda np, ma: ma.array([1, 2, 3, 4], mask=[0, 1, 0, 0], hard_mask=True),
    lambda np, ma: ma.array(np.arange(24).reshape(2, 3, 4) % 7, mask=np.arange(24).reshape(2, 3, 4) % 3 == 1),
]
MASKED_ONES = [a for i, a in enumerate(ARRAYS) if i not in (14, 15)]
PARTNERS = [        # (left, right) that go together
    (0, 1), (1, 0), (1, 2), (2, 14), (14, 1), (0, 15), (15, 0), (3, 3), (3, 4), (4, 3), (3, 1), (1, 3), (4, 0), (0, 17), (17, 0), (6, 6), (7, 7),
    (8, 8), (9, 9), (10, 10), (11, 1), (1, 11), (12, 0), (0, 12), (11, 11), (11, 12), (13, 13), (16, 16), (18, 4), (18, 0), (5, 5), (0, 3), (2, 2), (0, 7),
]
NUMBERS = [2, 0, -1, 0.5, 3.0, 1j, True]


def on(name, arrays, *calls):
    """Each call, a function of (the function, the array), on each array."""
    C(name, *[lambda np, ma, a=a, call=call: call(getattr(ma, name), a(np, ma)) for a in arrays for call in calls])


def method(name, *calls, arrays=MASKED_ONES):
    """The same for a method."""
    C(f"MaskedArray.{name}", *[lambda np, ma, a=a, call=call: call(getattr(a(np, ma), name)) for a in arrays for call in calls])


# ---------------------------------------------------------------- making, masks and fill values

DATA = [lambda np: [1, 2, 3], lambda np: [[1.5, 2], [3, 4]], lambda np: 5, lambda np: np.arange(4.0), lambda np: [True, False], lambda np: (), lambda np: np.array(2.5)]
OPTIONS = [{}, {"mask": True}, {"mask": False}, {"mask": [1]}, {"mask": [0, 1, 0]}, {"mask": [0, 1]}, {"mask": [1, 0, 0, 1]}, {"mask": None}, {"dtype": "float32"},
           {"dtype": int}, {"fill_value": 9}, {"fill_value": "x"}, {"ndmin": 3}, {"copy": True}, {"hard_mask": True}, {"shrink": False}, {"keep_mask": False},
           {"fill_value": 1e30, "dtype": "int8"}]
for _name in ("array", "masked_array", "MaskedArray"):
    C(_name, *[lambda np, ma, d=d, o=o, n=_name: getattr(ma, n)(d(np), **o) for d in DATA for o in OPTIONS])
    C(_name, *[lambda np, ma, a=a, o=o, n=_name: getattr(ma, n)(a(np, ma), **o) for a in ARRAYS for o in OPTIONS])
C("array", *[lambda np, ma, d=d: ma.array(d(ma.masked)) for d in (lambda m: [1, m, 3], lambda m: [1.5, m], lambda m: [m, m], lambda m: [[1, m], [3, 4]], lambda m: (m, 2))],
  lambda np, ma: ma.array([1, ma.masked], dtype=int), lambda np, ma: ma.array([1, ma.masked], dtype="float32"))
C("array", lambda np, ma: ma.array([ma.array([1, 2], mask=[0, 1]), ma.array([3, 4])]), lambda np, ma: ma.array([ma.array([1, 2]), [3, 4]]),
  lambda np, ma: ma.array([np.arange(2), ma.array([1, 2], mask=[1, 0])]), lambda np, ma: sharing(np, ma, False), lambda np, ma: sharing(np, ma, True))
for _name in ("asarray", "asanyarray"):
    on(_name, ARRAYS, lambda f, a: f(a), lambda f, a: f(a, dtype=float), lambda f, a: f(a) is a)


def sharing(np, ma, copied):
    """Whether changes to an array made from another reach the other."""
    x = np.arange(4.0)
    y = ma.array(x, mask=[0, 1, 0, 0])
    z = ma.array(y, copy=copied)
    z[0] = 9
    z[1] = 7
    z[2] = ma.masked
    return x, y, z, y.sharedmask, z.sharedmask


for _name in ("getdata", "getmask", "getmaskarray", "is_masked", "isMaskedArray", "isMA", "isarray", "is_mask", "compressed", "filled", "ndim", "shape", "size",
              "default_fill_value", "minimum_fill_value", "maximum_fill_value", "count_masked", "copy", "ravel", "nonzero", "harden_mask", "soften_mask",
              "flatnotmasked_contiguous", "flatnotmasked_edges", "notmasked_contiguous", "notmasked_edges", "clump_masked", "clump_unmasked"):
    on(_name, ARRAYS, lambda f, a: f(a))
on("filled", ARRAYS, lambda f, a: f(a, 3), lambda f, a: f(a, -2.5), lambda f, a: f(a, "x"))
on("size", ARRAYS, lambda f, a: f(a, 0))
on("count_masked", ARRAYS, lambda f, a: f(a, 0))
on("notmasked_contiguous", ARRAYS, lambda f, a: f(a, 0), lambda f, a: f(a, 1))
on("notmasked_edges", ARRAYS, lambda f, a: f(a, 0), lambda f, a: f(a, 1))
C("is_mask", lambda np, ma: ma.is_mask(np.array([True])), lambda np, ma: ma.is_mask(None), lambda np, ma: ma.is_mask([True]))
for _name in ("default_fill_value", "minimum_fill_value", "maximum_fill_value"):
    C(_name, *[lambda np, ma, n=_name, d=d: getattr(ma, n)(np.dtype(d)) for d in
               ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float16", "float32", "float64", "complex64", "complex128")])
C("common_fill_value", lambda np, ma: ma.common_fill_value(ma.array([1]), ma.array([2])), lambda np, ma: ma.common_fill_value(ma.array([1]), ma.array([2], fill_value=3)),
  lambda np, ma: ma.common_fill_value(ma.array([1.0]), [2.0]))


def filled_with(np, ma, a, value):
    ma.set_fill_value(a, value)
    return a, a.fill_value


C("set_fill_value", *[lambda np, ma, a=a, v=v: filled_with(np, ma, a(np, ma), v) for a in MASKED_ONES for v in (3, -1.5, None, "x", 1e30, True)], lambda np, ma: ma.set_fill_value([1], 2))
MASKS = [lambda np: [1, 0, 1], lambda np: np.array([True, False, False]), lambda np: np.array([False] * 3), lambda np: [0, 2, 0], lambda np: [[1, 0, 0], [0, 0, 1]], lambda np: True]
C("make_mask", *[lambda np, ma, m=m, o=o: ma.make_mask(m(np), **o) for m in MASKS for o in ({}, {"shrink": False}, {"copy": True}, {"dtype": float})], lambda np, ma: ma.make_mask(ma.nomask))
C("make_mask_none", lambda np, ma: ma.make_mask_none((2, 3)), lambda np, ma: ma.make_mask_none(2, dtype=float))
C("make_mask_descr", lambda np, ma: ma.make_mask_descr(np.dtype("float32")), lambda np, ma: ma.make_mask_descr("int8"))
C("mask_or", *[lambda np, ma, m=m, n=n, o=o: ma.mask_or(np.asarray(m(np), dtype=bool), np.asarray(n(np), dtype=bool), **o) for m in MASKS for n in MASKS for o in ({}, {"shrink": False})],
  lambda np, ma: ma.mask_or(ma.nomask, ma.nomask), lambda np, ma: ma.mask_or(ma.nomask, np.array([True, False])), lambda np, ma: ma.mask_or(np.array([False]), ma.nomask),
  lambda np, ma: ma.mask_or(np.array([1]), np.array([True])))
C("flatten_mask", lambda np, ma: ma.flatten_mask(np.array([True, False])), lambda np, ma: ma.flatten_mask(np.array([[True, False], [False, False]])))
C("masked_print_option", lambda np, ma: str(ma.masked_print_option), printed_as := lambda np, ma: shown_as(np, ma), lambda np, ma: (ma.masked_print_option.enabled(), ma.masked_print_option.display()))


def shown_as(np, ma):
    """Arrays printed with another mark, and with the mark switched off."""
    option, out = ma.masked_print_option, []
    try:
        option.set_display("N/A")
        out.append(str(ma.array([1, 22], mask=[1, 0])))
        option.enable(0)
        out.append(str(ma.array([1, 22], mask=[1, 0])))
    finally:
        option.set_display("--")
        option.enable(1)
    return out


# ---------------------------------------------------------------- functions of elements

UNARY = ("abs", "absolute", "angle", "arccos", "arccosh", "arcsin", "arcsinh", "arctan", "arctanh", "around", "ceil", "conjugate", "cos", "cosh", "exp", "fabs", "floor", "log",
         "log10", "log2", "logical_not", "negative", "sin", "sinh", "sqrt", "tan", "tanh")
for _name in UNARY:
    on(_name, ARRAYS, lambda f, a: f(a))
    C(_name, *[lambda np, ma, n=_name, x=x: getattr(ma, n)(x) for x in (0.5, -2.0, 2, 1 + 1j)], lambda np, ma, n=_name: str(getattr(ma, n))[:20])
BINARY = ("add", "subtract", "multiply", "divide", "true_divide", "floor_divide", "remainder", "mod", "fmod", "arctan2", "hypot", "equal", "not_equal", "less", "less_equal",
          "greater", "greater_equal", "logical_and", "logical_or", "logical_xor", "bitwise_and", "bitwise_or", "bitwise_xor", "maximum", "minimum", "power")
for _name in BINARY:
    C(_name, *[lambda np, ma, n=_name, p=p: getattr(ma, n)(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma)) for p in PARTNERS])
    C(_name, *[lambda np, ma, n=_name, a=a, x=x: getattr(ma, n)(a(np, ma), x) for a in ARRAYS for x in NUMBERS])
    C(_name, *[lambda np, ma, n=_name, a=a, x=x: getattr(ma, n)(x, a(np, ma)) for a in ARRAYS[:4] for x in NUMBERS], lambda np, ma, n=_name: getattr(ma, n)(ma.masked, 3),
      lambda np, ma, n=_name: getattr(ma, n)([1, 2], ma.masked), lambda np, ma, n=_name: getattr(ma, n)(3, 4))
C("power", lambda np, ma: ma.power(2, 3, 4))
for _name in ("add", "multiply", "logical_and", "logical_or", "maximum", "minimum", "subtract"):
    on(_name, ARRAYS, lambda f, a: f.reduce(a), lambda f, a: f.reduce(a, axis=0), lambda f, a: f.reduce(a, axis=1))
    C(_name, *[lambda np, ma, n=_name, p=p: getattr(ma, n).outer(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma)) for p in PARTNERS if 11 not in p and 12 not in p])
for _name in ("add", "multiply", "subtract"):
    on(_name, ARRAYS, lambda f, a: f.accumulate(a), lambda f, a: f.accumulate(a, axis=1))
for _name in ("alltrue", "sometrue"):
    on(_name, ARRAYS, lambda f, a: f(a), lambda f, a: f(a, axis=1))
for _name in ("left_shift", "right_shift"):
    on(_name, ARRAYS, lambda f, a: f(a, 2), lambda f, a: f(a, [1, 0, 2, 1]))

# ---------------------------------------------------------------- masking by value

for _name in ("masked_equal", "masked_not_equal", "masked_greater", "masked_greater_equal", "masked_less", "masked_less_equal", "masked_object", "masked_values"):
    on(_name, ARRAYS, lambda f, a: f(a, 2), lambda f, a: f(a, 1.5), lambda f, a: f(a, 1, copy=False))
for _name in ("masked_inside", "masked_outside"):
    on(_name, ARRAYS, lambda f, a: f(a, 1, 3), lambda f, a: f(a, 3, 1.5))
for _name in ("masked_invalid", "fix_invalid"):
    on(_name, ARRAYS, lambda f, a: f(a), lambda f, a: f(a, copy=False))
on("fix_invalid", ARRAYS, lambda f, a: f(a, fill_value=0), lambda f, a: f(a, mask=True))
C("masked_where", *[lambda np, ma, a=a, c=c, o=o: ma.masked_where(c(np, ma), a(np, ma), copy=o) for a in ARRAYS for o in (True, False) for c in (
    lambda np, ma: [1, 0, 0, 1], lambda np, ma: True, lambda np, ma: False, lambda np, ma: ma.array([1, 0, 0, 0], mask=[0, 1, 0, 0]))])


def both_masks(np, ma, make):
    """A view's mask and the original's, after masking without a copy."""
    x = make(np, ma)
    y = ma.masked_where([0, 0, 1, 0], x, copy=False)
    y[0] = ma.masked
    return x, y


C("masked_where", lambda np, ma: both_masks(np, ma, ARRAYS[0]), lambda np, ma: both_masks(np, ma, ARRAYS[2]))

# ---------------------------------------------------------------- reductions

AXES = (None, 0, 1, -1, (0, 1), 5)
for _name in ("sum", "prod", "product", "mean", "var", "std", "min", "max", "amin", "amax", "ptp", "all", "any", "count"):
    on(_name, ARRAYS, *[lambda f, a, x=x: f(a, axis=x) for x in AXES], lambda f, a: f(a, axis=0, keepdims=True), lambda f, a: f(a))
for _name in ("sum", "prod", "mean", "var", "std", "cumsum", "cumprod"):
    on(_name, ARRAYS, lambda f, a: f(a, axis=0, dtype="float32"), lambda f, a: f(a, dtype=float))
for _name in ("var", "std"):
    on(_name, ARRAYS, lambda f, a: f(a, ddof=1), lambda f, a: f(a, axis=0, ddof=1), lambda f, a: f(a, axis=-1, ddof=3))
for _name in ("cumsum", "cumprod", "argmin", "argmax", "anom", "anomalies", "argsort", "sort", "median"):
    on(_name, ARRAYS, lambda f, a: f(a, axis=None), lambda f, a: f(a, axis=0), lambda f, a: f(a, axis=-1), lambda f, a: f(a, axis=7))
on("median", ARRAYS, lambda f, a: f(a), lambda f, a: f(a, axis=0, keepdims=True), lambda f, a: f(a, axis=(0, 1)))
for _name in ("argmin", "argmax", "argsort", "sort"):
    on(_name, ARRAYS, lambda f, a: f(a), lambda f, a: f(a, axis=0, fill_value=2))
for _name in ("argsort", "sort"):
    on(_name, ARRAYS, lambda f, a: f(a, axis=-1, endwith=False), lambda f, a: f(a, axis=0, kind="stable"))
    C(_name, lambda np, ma, n=_name: getattr(ma, n)(ma.array([2, 1]), stable=True))
for _name in ("sum", "prod", "mean", "var", "std", "min", "max", "all", "any", "ptp"):
    C(_name, *[lambda np, ma, n=_name, a=a, out=out: into(np, ma, n, a, out) for a in (3, 4) for out in ("plain", "masked", "whole")])


def into(np, ma, name, a, out):
    """A reduction with out=."""
    out = {"plain": lambda: np.zeros(4), "masked": lambda: ma.zeros(4), "whole": lambda: np.zeros(4, dtype=int)}[out]()
    result = getattr(ARRAYS[a](np, ma), name)(axis=0, out=out)
    return result is out, out


C("average", *[lambda np, ma, a=a, x=x, w=w: ma.average(a(np, ma), axis=x, weights=w, returned=True) for a in ARRAYS for x in (None, 0, -1) for w in (None, [1, 2, 3, 4], [1, 2, 1], [0.5, 1])],
  lambda np, ma: ma.average(ARRAYS[3](np, ma), axis=0, keepdims=True), lambda np, ma: ma.average(ARRAYS[3](np, ma), weights=ARRAYS[4](np, ma)))
on("cov", ARRAYS, lambda f, a: f(a), lambda f, a: f(a, rowvar=False), lambda f, a: f(a, bias=True), lambda f, a: f(a, ddof=0), lambda f, a: f(a, allow_masked=False), lambda f, a: f(a, ddof=1.5))
C("cov", *[lambda np, ma, p=p: ma.cov(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma)) for p in ((0, 1), (1, 2), (3, 4), (2, 14))])
on("corrcoef", ARRAYS[:8], lambda f, a: f(a), lambda f, a: f(a, rowvar=False))
on("trace", ARRAYS, lambda f, a: f(a), lambda f, a: f(a, 1), lambda f, a: f(a, dtype=float))

# ---------------------------------------------------------------- shape

for _name in ("diagonal", "transpose", "squeeze", "diag", "diagflat", "atleast_1d", "atleast_2d", "atleast_3d", "unique", "ediff1d", "vander", "compress_rows", "compress_cols", "compress_rowcols",
              "compress_nd", "mask_rows", "mask_cols", "mask_rowcols", "empty_like", "ones_like", "zeros_like", "masked_all_like", "hsplit", "shrink_mask"):
    if _name in numpy.ma.__all__ and _name not in ("empty_like", "masked_all_like", "hsplit"):
        on(_name, ARRAYS, lambda f, a: f(a))
for _name in ("empty_like", "masked_all_like"):     # whose values are whatever was in memory
    on(_name, ARRAYS, lambda f, a: (f(a).shape, f(a).dtype, f(a).mask))
for _name in ("compress_rowcols", "compress_nd", "mask_rowcols"):
    on(_name, ARRAYS, lambda f, a: f(a, 0), lambda f, a: f(a, 1))
on("diag", ARRAYS, lambda f, a: f(a, 1))
on("hsplit", ARRAYS, lambda f, a: f(a, 2))
on("expand_dims", ARRAYS, lambda f, a: f(a, 0), lambda f, a: f(a, -1), lambda f, a: f(a, 9))
on("reshape", ARRAYS, lambda f, a: f(a, (2, 2)), lambda f, a: f(a, -1), lambda f, a: f(a, (2, -1)), lambda f, a: f(a, (-1, 1), order="F"))
on("resize", ARRAYS, lambda f, a: f(a, (3, 3)), lambda f, a: f(a, 5))
on("repeat", ARRAYS, lambda f, a: f(a, 2), lambda f, a: f(a, 2, axis=0))
on("swapaxes", ARRAYS, lambda f, a: f(a, 0, 1), lambda f, a: f(a, 0, 0))
on("diff", ARRAYS, lambda f, a: f(a), lambda f, a: f(a, 2), lambda f, a: f(a, axis=0), lambda f, a: f(a, 0), lambda f, a: f(a, -1), lambda f, a: f(a, prepend=0), lambda f, a: f(a, append=0))
on("clip", ARRAYS, lambda f, a: f(a, 1, 3), lambda f, a: f(a, None, 2), lambda f, a: f(a, 1, 2, fill_value=8))
on("round", ARRAYS, lambda f, a: f(a), lambda f, a: f(a, 1))
on("round_", ARRAYS[:4], lambda f, a: f(a))
on("ediff1d", ARRAYS, lambda f, a: f(a, to_end=9), lambda f, a: f(a, to_begin=[7, 8], to_end=9))
on("unique", ARRAYS, lambda f, a: f(a, return_index=True, return_inverse=True))
on("vander", ARRAYS, lambda f, a: f(a, 2))
on("take", ARRAYS, lambda f, a: f(a, [0, 1]), lambda f, a: f(a, 1), lambda f, a: f(a, [0, 1], axis=-1), lambda f, a: f(a, [9]), lambda f, a: f(a, [9, -1], mode="wrap"), lambda f, a: f(a, [9, -1], mode="clip"))
C("take", lambda np, ma: ma.take(ARRAYS[1](np, ma), ma.array([0, 1], mask=[0, 1])), lambda np, ma: ma.take(ARRAYS[2](np, ma), ma.array([0, 1], mask=[0, 1])))
on("compress", ARRAYS, lambda f, a: f([1, 0, 1], a), lambda f, a: f([True, False], a, axis=0))
for _name in ("concatenate", "vstack", "row_stack", "hstack", "column_stack", "dstack", "stack"):
    C(_name, *[lambda np, ma, n=_name, p=p: getattr(ma, n)((ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma))) for p in PARTNERS])
for _name in ("concatenate", "stack"):
    C(_name, *[lambda np, ma, n=_name, x=x: getattr(ma, n)([ARRAYS[3](np, ma)] * 2, axis=x) for x in (0, 1, 2, -1)])
C("append", *[lambda np, ma, p=p, x=x: ma.append(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma), axis=x) for p in PARTNERS for x in (None, 0)])
for _name in ("intersect1d", "setxor1d", "setdiff1d", "union1d", "isin", "in1d"):      # not with nan, nor with a hard mask, whose elements NumPy loses in sorting
    C(_name, *[lambda np, ma, n=_name, p=p: getattr(ma, n)(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma)) for p in PARTNERS if 6 not in p and 17 not in p])
for _name in ("intersect1d", "setxor1d", "setdiff1d", "isin", "in1d"):
    C(_name, *[lambda np, ma, n=_name, p=p: getattr(ma, n)(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma), assume_unique=True) for p in ((0, 1), (1, 2), (2, 14), (14, 0))])
for _name in ("isin", "in1d"):
    C(_name, lambda np, ma, n=_name: getattr(ma, n)(ARRAYS[4](np, ma), [1, 2, 7], invert=True))
for _name in ("dot", "inner", "innerproduct", "outer", "outerproduct", "correlate", "convolve", "allequal", "allclose"):
    C(_name, *[lambda np, ma, n=_name, p=p: getattr(ma, n)(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma)) for p in PARTNERS if 18 not in p])
C("dot", *[lambda np, ma, p=p: ma.dot(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma).T, strict=True) for p in ((0, 1), (3, 4), (4, 3), (3, 1))],
  lambda np, ma: ma.dot(ARRAYS[3](np, ma), ARRAYS[4](np, ma).T), lambda np, ma: ma.dot(2, ARRAYS[4](np, ma)), lambda np, ma: ma.dot(ARRAYS[3](np, ma), ARRAYS[4](np, ma).T, out=ma.zeros((3, 3))))
for _name in ("correlate", "convolve"):
    C(_name, *[lambda np, ma, n=_name, m=m, q=q: getattr(ma, n)(ARRAYS[1](np, ma), ma.array([1.0, 2.0], mask=[0, 1]), mode=m, propagate_mask=q) for m in ("full", "same", "valid") for q in (True, False)])
for _name, _key in (("allequal", "fill_value"), ("allclose", "masked_equal")):
    C(_name, *[lambda np, ma, n=_name, k=_key, p=p: getattr(ma, n)(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma), **{k: False}) for p in PARTNERS if 18 not in p])
C("where", *[lambda np, ma, p=p: ma.where(ARRAYS[p[0]](np, ma) > 1 if p[0] not in (10, 15) else True, ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma)) for p in PARTNERS if 18 not in p],
  lambda np, ma: ma.where([True, False], ma.masked, [1, 2]), lambda np, ma: ma.where([True, False], [1.5, 2], ma.masked), lambda np, ma: ma.where([True, False], 1),
  lambda np, ma: ma.where(ARRAYS[4](np, ma)), lambda np, ma: ma.where(True, ma.masked, ma.masked), lambda np, ma: ma.where([1, 0, 0], ma.array(1, mask=True), 3.5))
C("choose", lambda np, ma: ma.choose([0, 1, 1], [[1, 2, 3], [10, 20, 30]]), lambda np, ma: ma.choose(ma.array([0, 1, 1], mask=[1, 0, 0]), [[1, 2, 3], ma.array([10, 20, 30], mask=[0, 0, 1])]),
  lambda np, ma: ma.choose([0, 2], [[1, 2], [3, 4]], mode="wrap"), lambda np, ma: ma.choose([0, 2], [[1, 2], [3, 4]], mode="clip"), lambda np, ma: ma.choose([0, 2], [[1, 2], [3, 4]]),
  lambda np, ma: ma.choose([0, 1, 0], [ma.masked, [1, 2, 3]]))


def changed(change):
    """The array, and one that shares its memory, after a change."""
    def case(np, ma, a):
        x = a(np, ma)
        y = x[:]
        result = change(np, ma, x)
        return x, y, None if result is x else result
    return case


C("put", *[lambda np, ma, a=a, c=c: changed(c)(np, ma, a) for a in ARRAYS[:8] + ARRAYS[14:15] + ARRAYS[16:] for c in (
    lambda np, ma, x: ma.put(x, [0, 2], [9, 8]), lambda np, ma, x: ma.put(x, [0, 1], ma.array([9, 8], mask=[0, 1])), lambda np, ma, x: ma.put(x, [0, 1, 2], 5), lambda np, ma, x: ma.put(x, [40], 5),
    lambda np, ma, x: ma.put(x, [40, -1], [5, 6], mode="wrap"))])
C("putmask", *[lambda np, ma, a=a, c=c: changed(c)(np, ma, a) for a in (ARRAYS[0], ARRAYS[1], ARRAYS[2], ARRAYS[17], ARRAYS[3]) for c in (
    lambda np, ma, x: ma.putmask(x, [1, 0, 1, 0], 9), lambda np, ma, x: ma.putmask(x, [1, 1, 0, 0], ma.array([9, 8, 7, 6], mask=[0, 1, 0, 1])))])
MAKERS = {"arange": [(3,), (1, 2, 0.25)], "empty": [((0, 2),)], "ones": [(3,), ((2, 1),)], "zeros": [(3,), ((2, 1),)], "identity": [(2,)], "indices": [((2, 3),)]}
for _name, _args in MAKERS.items():
    C(_name, *[lambda np, ma, n=_name, a=a, o=o: getattr(ma, n)(*a, **o) for a in _args for o in ({}, {"fill_value": 5}, {"hardmask": True}, {"dtype": "float32"})])
C("frombuffer", lambda np, ma: ma.frombuffer(b"\1\2\3\4", dtype=np.int16), lambda np, ma: ma.frombuffer(b"\1\2\3", dtype=np.int16))
C("fromfunction", lambda np, ma: ma.fromfunction(lambda i, j: i + j, (2, 3)), lambda np, ma: ma.fromfunction(lambda i: i * 2, (3,), dtype=int))
C("masked_all", lambda np, ma: (ma.masked_all((2, 2)).mask, ma.masked_all(3, dtype=int).dtype, str(ma.masked_all((2, 2)))))
C("mr_", lambda np, ma: ma.mr_[ma.array([1, 2], mask=[0, 1]), 0, 3:5], lambda np, ma: ma.mr_[1:4], lambda np, ma: ma.mr_[[1, 2], [3.5]])
C("ndenumerate", *[lambda np, ma, a=a, c=c: list(ma.ndenumerate(a(np, ma), compressed=c)) for a in MASKED_ONES for c in (True, False)])
C("polyfit", lambda np, ma: ma.polyfit(ma.array([0.0, 1, 2, 3, 4], mask=[0, 0, 1, 0, 0]), ma.array([1.0, 2, 9, 5, 8]), 1),
  lambda np, ma: ma.polyfit(np.arange(5.0), ma.array([1.0, 2, 9, 5, 8], mask=[0, 0, 0, 1, 0]), 2, w=[1, 2, 1, 1, 1]), lambda np, ma: ma.polyfit([1, 2], [[[1]]], 1),
  lambda np, ma: ma.polyfit(np.arange(3.0), ma.array([[1.0, 2], [3, 4], [5, 6]], mask=[[0, 1], [0, 0], [0, 0]]), 1), lambda np, ma: ma.polyfit([1.0, 2], [1.0, 2], 1, w=[1]))
on("apply_along_axis", MASKED_ONES, *[lambda f, a, x=x: f(lambda row: row.sum(), x, a) for x in (0, 1, -1)], lambda f, a: f(lambda row: row[:2] * 2, 0, a), lambda f, a: f(lambda row, k: row[0] + k, -1, a, 3))
C("apply_over_axes", *[lambda np, ma, a=a, x=x: ma.apply_over_axes(ma.sum, a(np, ma), x) for a in (ARRAYS[3], ARRAYS[4], ARRAYS[18]) for x in (0, [0, 1], -1)])
C("masked", lambda np, ma: ma.masked, lambda np, ma: ma.masked + 1, lambda np, ma: ma.masked == 1, lambda np, ma: -ma.masked, lambda np, ma: ma.masked.sum(),
  lambda np, ma: ma.array([1, 2, 3], mask=[0, 1, 0])[1] is ma.masked, lambda np, ma: pickle.loads(pickle.dumps(ma.masked)) is ma.masked, lambda np, ma: copy.deepcopy(ma.masked) is ma.masked,
  lambda np, ma: setattr(ma.masked, "mask", 1), lambda np, ma: f"{ma.masked}", lambda np, ma: float(ma.masked), lambda np, ma: int(ma.masked), lambda np, ma: bool(ma.masked),
  lambda np, ma: operator.iadd(ma.masked, 1), lambda np, ma: ma.masked.dtype, lambda np, ma: ma.masked.copy() is ma.masked, lambda np, ma: ma.masked.shape, lambda np, ma: ma.masked.__setitem__((), 1))
C("masked_singleton", lambda np, ma: ma.masked_singleton is ma.masked)
C("MAError", lambda np, ma: ma.MAError.__mro__[1].__name__)
C("MaskError", lambda np, ma: issubclass(ma.MaskError, ma.MAError))
C("MaskType", lambda np, ma: ma.MaskType is np.bool_)
C("bool_", lambda np, ma: ma.bool_ is np.bool_)
C("nomask", lambda np, ma: (bool(ma.nomask), ma.nomask is np.False_, ma.array([1]).mask is ma.nomask))
C("ids", lambda np, ma: twins(np, ma))


def twins(np, ma):
    x = ma.array([1, 2], mask=[0, 1])
    return len(ma.ids(x)), ma.ids(x) == ma.ids(x), ma.ids(x) == ma.ids(x.copy())


# ---------------------------------------------------------------- the class: operators, indexing, printing

OPERATORS = ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "and_", "or_", "xor", "lshift", "rshift", "matmul", "eq", "ne", "lt", "le", "gt", "ge")
for _name in OPERATORS:
    _op = getattr(operator, _name)
    C(f"MaskedArray {_name}", *[lambda np, ma, op=_op, p=p: op(ARRAYS[p[0]](np, ma), ARRAYS[p[1]](np, ma)) for p in PARTNERS if p[0] != 15],
      *[lambda np, ma, op=_op, a=a, x=x: op(a(np, ma), x) for a in MASKED_ONES for x in NUMBERS], *[lambda np, ma, op=_op, a=a, x=x: op(x, a(np, ma)) for a in MASKED_ONES for x in NUMBERS],
      lambda np, ma, op=_op: op(ARRAYS[0](np, ma), "text"), lambda np, ma, op=_op: op(ARRAYS[0](np, ma), None), lambda np, ma, op=_op: op(np.arange(4), ARRAYS[0](np, ma)),
      lambda np, ma, op=_op: op(np.float64(2), ARRAYS[0](np, ma)), lambda np, ma, op=_op: op(ARRAYS[0](np, ma), [1, 2, 3, 4]), lambda np, ma, op=_op: op(ARRAYS[0](np, ma), np.arange(3)))
for _name in ("iadd", "isub", "imul", "itruediv", "ifloordiv", "ipow"):
    _op = getattr(operator, _name)
    C(f"MaskedArray {_name}", *[lambda np, ma, op=_op, p=p: changed(lambda np, ma, x: op(x, ARRAYS[p[1]](np, ma)))(np, ma, ARRAYS[p[0]]) for p in PARTNERS if p[0] not in (14, 15)],
      *[lambda np, ma, op=_op, a=a, x=x: changed(lambda np, ma, y: op(y, x))(np, ma, a) for a in MASKED_ONES for x in NUMBERS])
for _name in ("neg", "pos", "abs", "invert"):
    C(f"MaskedArray {_name}", *[lambda np, ma, op=getattr(operator, _name), a=a: op(a(np, ma)) for a in MASKED_ONES])
for _name in (float, int, complex, bool, len, list, str, repr, operator.index):
    C(f"{_name.__name__} of a MaskedArray", *[lambda np, ma, f=_name, a=a: f(a(np, ma)) for a in MASKED_ONES + [
        lambda np, ma: ma.array([7]), lambda np, ma: ma.array([7], mask=True), lambda np, ma: ma.array([[2.5]]), lambda np, ma: ma.array(3)]])
C("repr of a MaskedArray", *[lambda np, ma, a=a: repr(a(np, ma)) for a in (
    lambda np, ma: ma.arange(3000), lambda np, ma: ma.array(np.arange(3000), mask=np.arange(3000) % 2 == 0), lambda np, ma: ma.array(np.arange(40000).reshape(200, 200), mask=np.eye(200)),
    lambda np, ma: ma.array(np.arange(60) / 7, mask=np.arange(60) % 4 == 0), lambda np, ma: ma.array(np.arange(60).reshape(1, 60), mask=np.arange(60) % 4 == 0),
    lambda np, ma: ma.zeros((2, 0)), lambda np, ma: ma.array([1e-9, 1e9], mask=[0, 1]), lambda np, ma: ma.array([1e-9, 1e9]), lambda np, ma: ma.array([1, 2], dtype="int8", mask=True))])
INDICES = [0, -1, 1, slice(1, 3), slice(None, None, 2), Ellipsis, None, [0, 2], [True, False, True, False], (0, 1), (slice(None), 1), (0, slice(1, 3)), (1, 2), 40, (), "a"]
C("MaskedArray getitem", *[lambda np, ma, a=a, i=i: a(np, ma)[i] for a in MASKED_ONES for i in INDICES], lambda np, ma: ARRAYS[0](np, ma)[ma.array([1, 0, 0, 1], mask=[0, 1, 0, 0]) == 1],
  lambda np, ma: ARRAYS[0](np, ma)[ARRAYS[0](np, ma) > 1], lambda np, ma: ARRAYS[0](np, ma)[np.array([0, 1])])
VALUES = [lambda np, ma: 9, lambda np, ma: ma.masked, lambda np, ma: 2.5, lambda np, ma: np.array([7]), lambda np, ma: ma.array([8], mask=[1]), lambda np, ma: ma.array(8), lambda np, ma: [1, 2], lambda np, ma: np.nan]
C("MaskedArray setitem", *[lambda np, ma, a=a, i=i, v=v: changed(lambda np, ma, x: x.__setitem__(i, v(np, ma)))(np, ma, a) for a in MASKED_ONES for i in INDICES for v in VALUES],
  *[lambda np, ma, a=a: changed(lambda np, ma, x: x.__setitem__(x > 1, 0))(np, ma, a) for a in (ARRAYS[0], ARRAYS[2], ARRAYS[17])],
  *[lambda np, ma, a=a: changed(lambda np, ma, x: x.__setitem__(slice(None), [1, ma.masked, 3, 4]))(np, ma, a) for a in (ARRAYS[0], ARRAYS[2], ARRAYS[17])])


def set_mask(value):
    return changed(lambda np, ma, x: setattr(x, "mask", value(np, ma)))


C("MaskedArray.mask", *[lambda np, ma, a=a, v=v: set_mask(v)(np, ma, a) for a in MASKED_ONES for v in (
    lambda np, ma: True, lambda np, ma: False, lambda np, ma: ma.nomask, lambda np, ma: ma.masked, lambda np, ma: [1, 0, 0, 1], lambda np, ma: [1, 0], lambda np, ma: 1)])
C("MaskedArray.flat", *[lambda np, ma, a=a: list(a(np, ma).flat) for a in MASKED_ONES], *[lambda np, ma, a=a, i=i: a(np, ma).flat[i] for a in MASKED_ONES for i in (0, 1, slice(1, 3), [0, 1], 99)],
  *[lambda np, ma, a=a, v=v: changed(lambda np, ma, x: x.flat.__setitem__(0, v))(np, ma, a) for a in MASKED_ONES for v in (3, 2.5)],
  *[lambda np, ma, a=a: changed(lambda np, ma, x: setattr(x, "flat", 5))(np, ma, a) for a in MASKED_ONES])
for _name in ("data", "shape", "dtype", "ndim", "size", "nbytes", "itemsize", "strides", "T", "mT", "real", "imag", "hardmask", "sharedmask", "recordmask", "fill_value", "baseclass"):
    C(f"MaskedArray.{_name}", *[lambda np, ma, n=_name, a=a: getattr(a(np, ma), n) for a in MASKED_ONES])
for _name in ("compressed", "count", "copy", "filled", "flatten", "nonzero", "tolist", "tobytes", "unshare_mask", "shrink_mask", "harden_mask", "soften_mask", "squeeze", "ravel", "view", "conj",
              "conjugate", "iscontiguous", "get_fill_value", "toflex", "torecords", "transpose", "diagonal", "item", "tofile", "resize"):
    if not _name.startswith("to") or _name in ("tolist", "tobytes"):
        method(_name, lambda f: f())
method("tolist", lambda f: f(9))
method("tobytes", lambda f: f(1))
method("item", lambda f: f(0), lambda f: f(1))
method("reshape", lambda f: f(2, 2), lambda f: f((4, 1)), lambda f: f(-1))
method("astype", lambda f: f(float), lambda f: f("int32"), lambda f: f("float32"), lambda f: f(complex), lambda f: f(bool))
method("view", lambda f: f("int64"), lambda f: f(fill_value=3))
method("sort", lambda f: (f(), f.__self__), lambda f: (f(axis=0), f.__self__), lambda f: (f(endwith=False), f.__self__), lambda f: (f(fill_value=2), f.__self__))
method("argsort", lambda f: f(), lambda f: f(axis=0))
method("searchsorted", lambda f: f(2))
method("partition", lambda f: f(1) and None)
method("clip", lambda f: f(1, 2))
method("fill", lambda f: (f(3), f.__self__))
method("sum", lambda f: f(), lambda f: f(0), lambda f: f(axis=0, keepdims=True))
method("mean", lambda f: f(), lambda f: f(0), lambda f: f(axis=0, keepdims=True))
method("var", lambda f: f(), lambda f: f(0), lambda f: f(axis=0, mean=0.5))
method("std", lambda f: f(), lambda f: f(0))
method("dot", lambda f: f([1, 2, 3, 4]))
C("MaskedArray.shape", lambda np, ma: changed(lambda np, ma, x: setattr(x, "shape", (2, 2)))(np, ma, ARRAYS[0]), lambda np, ma: changed(lambda np, ma, x: setattr(x, "shape", (2, 3)))(np, ma, ARRAYS[0]))
C("pickle of a MaskedArray", *[lambda np, ma, a=a: pickle.loads(pickle.dumps(a(np, ma))) for a in MASKED_ONES])
C("deepcopy of a MaskedArray", *[lambda np, ma, a=a: copy.deepcopy(a(np, ma)) for a in MASKED_ONES])
C("in a MaskedArray", *[lambda np, ma, a=a: 2 in a(np, ma) for a in MASKED_ONES])


def subclassed(np, ma):
    """A subclass of MaskedArray stays one."""
    class Mine(ma.MaskedArray):
        pass
    x = Mine([1, 2, 3], mask=[0, 1, 0])
    return [type(v).__name__ for v in (x, x + 1, 1 + x, x[1:], x.copy(), ma.sin(x), ma.array(x), ma.asarray(x), ma.concatenate([x, [1]]), x.sum(), x == 1, x.reshape(3, 1), ma.sort(x))]


C("subclass of MaskedArray", subclassed)


# ---------------------------------------------------------------- comparing

def plain(x, close, hidden=True):
    """A result as data that can be compared between the libraries; `hidden` elements of the data too."""
    if type(x).__name__ == "MaskedConstant":
        return "masked"
    if isinstance(x, (numpy.ma.MaskedArray, _ma.MaskedArray)):
        mask = None if x.mask is (numpy.ma if isinstance(x, numpy.ma.MaskedArray) else _ma).nomask else plain(x.mask, 0)
        data = x._data if hidden else x.filled(0)
        return type(x).__name__, plain(data, close), mask, plain(x.fill_value, 0), x.hardmask, "" if close else str(x)
    if isinstance(x, (numpy.ndarray, party.numpy.ndarray, numpy.generic, party.numpy.generic)):
        kind = "array" if isinstance(x, (numpy.ndarray, party.numpy.ndarray)) else "scalar"
        values = numpy.array(x.tolist(), dtype=x.dtype.name).reshape(x.shape)
        if values.dtype.kind in "fc":                           # all nans are one
            values = numpy.where(numpy.isnan(values), numpy.nan, values).astype(values.dtype)
        return kind, x.dtype.name, tuple(x.shape), Near(values, close) if close else values.tobytes()
    if isinstance(x, (tuple, list)):
        return (type(x).__name__, *(plain(v, close, hidden) for v in x))
    if isinstance(x, (numpy.dtype, party.numpy.dtype)):
        return "dtype", x.name
    if isinstance(x, type):
        return x.__name__
    if isinstance(x, slice) and x.stop is not None:         # NumPy has Python's numbers in some and its own in others
        return "slice", int(x.start), int(x.stop)
    return type(x).__name__, repr(x)


class Near:
    """Numbers that are equal to others within a tolerance."""

    def __init__(self, values, close):
        self.values, self.close = values, max(close, 1e-6) if values.dtype.itemsize < 8 else close

    def __eq__(self, other):
        return numpy.allclose(self.values, other.values, rtol=self.close, atol=self.close, equal_nan=True)

    def __repr__(self):
        return str(self.values.tolist())


def outcome(case, np, ma, close, hidden):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return plain(case(np, ma), close, hidden)
        except Exception as e:
            return "raised " + type(e).__name__.replace("UFuncTypeError", "TypeError").replace("UFuncNoLoopError", "TypeError").replace("_TypeError", "TypeError")


def readable(x):
    if isinstance(x, tuple):
        if len(x) == 4 and isinstance(x[3], bytes):
            return x[0], x[1], x[2], (numpy.frombuffer(x[3], x[1]).tolist() if x[1] != "object" else x[3])
        return tuple(readable(v) for v in x)
    return x


def check(name):
    """(same, total, what differs) for one name."""
    if name in numpy.ma.__all__ and not hasattr(_ma, name):
        return 0, 1, ["  not there"]
    results, close = [], CLOSE.get(name, 0)
    for case in CASES.get(name, ()):
        results.append((outcome(case, numpy, numpy.ma, close, name not in SETS), outcome(case, HERE, _ma, close, name not in SETS)))
    reference = getattr(numpy.ma, name, None)
    if inspect.isfunction(reference):
        results.append((str(inspect.signature(reference)), str(inspect.signature(getattr(_ma, name)))))
    if not CASES.get(name):
        results.append(("a case", "none"))
    wrong = [f"  {i}: NumPy {str(readable(a))[:330]}\n     here  {str(readable(b))[:330]}" for i, (a, b) in enumerate(results) if a != b]
    return len(results) - len(wrong), len(results), wrong


if __name__ == "__main__":
    good = total = 0
    with numpy.errstate(all="ignore"):
        for name in sys.argv[1:] or sorted(set(numpy.ma.__all__) - MODULES) + sorted(set(CASES) - set(numpy.ma.__all__)):
            same, count, wrong = check(name)
            good, total = good + same, total + count
            print(f"{name}: {same}/{count}", *wrong, sep="\n")
    print(f"total: {good}/{total}")
    print("answered by NumPy itself:", sorted(party.numpy.fallbacks) or "nothing")
    sys.exit(good != total)
