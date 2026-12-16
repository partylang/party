"""Checks party/numpy/_polynomial.py against numpy.polynomial, name by name.

    path/to/python tests/numpy/polynomial.py [name ...]        (a name as it is printed: chebyshev.chebval, Legendre.fit)

Every case is a function of (np, m): an array module and a polynomial module or class. It is run with both libraries
and the results must be the same bytes, dtype, shape, type and text, or the same class of exception. Results of
eigenvalues and of least squares are compared to a tolerance, because the last digits are the linear algebra's and not
this module's: CLOSE says which and how close. One line is printed per name, `name: same/total`, then the total.
"""
import inspect
import os
import pickle
import sys
import warnings

import numpy
import numpy.polynomial

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import party.numpy
from party.numpy import _polynomial

# PARTY_NUMPY_LIB_ON=numpy runs the module on NumPy's arrays: its logic, apart from the cup's arrays
HERE = numpy if os.environ.get("PARTY_NUMPY_LIB_ON") == "numpy" else party.numpy

BASES = {"polynomial": "poly", "chebyshev": "cheb", "legendre": "leg", "laguerre": "lag", "hermite": "herm", "hermite_e": "herme"}
CLASSES = ("Polynomial", "Chebyshev", "Legendre", "Laguerre", "Hermite", "HermiteE")
SERIES_CLASSES = (numpy.polynomial._polybase.ABCPolyBase, _polynomial.ABCPolyBase)
CLOSE = {"fit": 1e-9, "roots": 1e-6, "gauss": 1e-9, "companion": 1e-15}

SERIES = [
    lambda np: [1], lambda np: [0], lambda np: [1, 2], lambda np: [0, 0, 1], lambda np: [1, 2, 3, 0, 0], lambda np: [0, 0, 0],
    lambda np: [1.5, -2.25, 3.0, 0.1], lambda np: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], lambda np: np.array([1, 2, 3], dtype=np.float32),
    lambda np: np.array([0.1, 0.7, -0.3, 0.9, 2.1], dtype=np.float32), lambda np: [1 + 2j, 3, 0.5j], lambda np: np.array([3, 1, 2], dtype=np.int8),
    lambda np: np.array([0.5, 1.5], dtype=np.float16), lambda np: np.array([1 + 1j, 0.1], dtype=np.complex64), lambda np: 5, lambda np: -0.0,
    lambda np: [1e300, 1e-300, 7], lambda np: np.arange(1, 13) / 7,
]
BAD = [lambda np: [], lambda np: [[1, 2], [3, 4]], lambda np: [True, False], lambda np: "abc"]
STACKS = [lambda np: np.arange(12.0).reshape(4, 3) / 7, lambda np: np.arange(24).reshape(2, 3, 4), lambda np: np.ones((3, 2), dtype=np.float32) / 3]
POINTS = [
    lambda np: 2, lambda np: 0.3, lambda np: -1.7, lambda np: 1 + 1j, lambda np: np.float32(0.3), lambda np: [0.1, 0.2, -0.9], lambda np: np.linspace(-1, 1, 11),
    lambda np: np.arange(6).reshape(2, 3), lambda np: np.array(0.4), lambda np: np.linspace(-2, 2, 5).astype(np.float32), lambda np: np.array([]),
    lambda np: np.array([np.nan, np.inf, 1.0]), lambda np: (1, 2), lambda np: np.array([1 + 2j, 0.5]),
]
PAIR = [(a, b) for a in range(len(SERIES)) for b in range(0, len(SERIES), 2)]


def of_one(short, many, *args, **kwargs):
    return [lambda np, f, c=c: f(c(np), *args, **kwargs) for c in many]


def data(np):
    x = np.linspace(-1, 2, 25)
    return x, x ** 3 - 2 * x + 0.5


def two(np):
    x = np.linspace(-0.9, 0.9, 6).reshape(2, 3)
    return x, x * 0.5 + 0.1


GENERAL = {          # cases for each basis's function of this name
    "line": [lambda np, f, a=a: f(*a) for a in ((1, 2), (1, 0), (0.5, 3), (0, 0), (1j, 2))],
    "add": [lambda np, f, p=p: f(SERIES[p[0]](np), SERIES[p[1]](np)) for p in PAIR] + [lambda np, f, c=c: f(c(np), [1, 2]) for c in BAD],
    "mulx": of_one("mulx", SERIES + BAD),
    "pow": [lambda np, f, c=c, n=n: f(c(np), n) for c in SERIES for n in (0, 1, 2, 3, 5)]
    + [lambda np, f, a=a: f([1, 2], *a) for a in ((-1,), (1.5,), (17,), (17, None), (5, 4), (2.0,), ("a",))],
    "val": [lambda np, f, x=x, c=c: f(x(np), c(np)) for x in POINTS for c in SERIES[:-2] + STACKS]
    + [lambda np, f, c=c: f(np.arange(3.0), c(np), tensor=False) for c in STACKS] + [lambda np, f: f(np.arange(4.0), [1, 2, 3], tensor=False)],
    "val2d": [lambda np, f, c=c: f(*two(np), c(np)) for c in STACKS] + [lambda np, f: f([1, 2], [1, 2, 3], [[1]]), lambda np, f: f(0.5, 2, [[1, 2], [3, 4]]),
                                                                         lambda np, f: f([0.5], [2], [1, 2])],
    "val3d": [lambda np, f, c=c: f(*two(np), two(np)[0] * 2, c(np)) for c in STACKS[1:2]] + [lambda np, f: f([1, 2], [1, 2, 3], [1], [[[1]]])],
    "valnd": [lambda np, f: f((two(np)[0],), [1, 2, 3]), lambda np, f: f([two(np)[0]] * 3, STACKS[1](np)), lambda np, f: f(([1], [1, 2], [1], [1]), [[[[1]]]])],
    "grid2d": [lambda np, f, c=c: f([1, 2, 3], [0.5, 0.25], c(np)) for c in STACKS],
    "grid3d": [lambda np, f: f([1, 2, 3], [0.5, 0.25], [1, 1], STACKS[1](np))],
    "der": [lambda np, f, c=c, m=m: f(c(np), m) for c in SERIES + STACKS for m in (0, 1, 2, 4)]
    + [lambda np, f, a=a: f(STACKS[0](np), **a) for a in ({"axis": 1}, {"axis": -1, "m": 2}, {"scl": 2}, {"scl": 0.1, "m": 3}, {"axis": 5}, {"m": -1}, {"m": 1.5}, {"axis": 0.5}, {"scl": 1j})],
    "int": [lambda np, f, c=c, m=m: f(c(np), m) for c in SERIES + STACKS for m in (0, 1, 2, 4)]
    + [lambda np, f, a=a: f(STACKS[0](np), **a) for a in (
        {"axis": 1}, {"axis": -1, "m": 2}, {"scl": 2}, {"scl": 0.1, "m": 3, "k": [1, 2, 3]}, {"k": 5}, {"k": [1, 2]}, {"lbnd": -1}, {"lbnd": 0.3, "k": [0.5]},
        {"m": -1}, {"m": 0.5}, {"axis": 5}, {"axis": 0.5}, {"lbnd": [1]}, {"scl": [1]})],
    "fromroots": of_one("fromroots", SERIES[:13] + BAD) + [lambda np, f: f([3, 1, 2]), lambda np, f: f(np.arange(9) / 5)],
    "vander": [lambda np, f, x=x, n=n: f(x(np), n) for x in POINTS for n in (0, 1, 3, 8)] + [lambda np, f: f([1], -1), lambda np, f: f([1], 1.5)],
    "vander2d": [lambda np, f: f(*two(np), [2, 3]), lambda np, f: f([1, 2], [3, 4], [1, 0]), lambda np, f: f([1, 2], [3, 4], [1]), lambda np, f: f([1, 2], [3, 4], [1, 2, 3])],
    "vander3d": [lambda np, f: f(*two(np), two(np)[1], [2, 1, 3]), lambda np, f: f([1], [2], [3], [1, 2])],
    "fit": [lambda np, f, a=a, k=k: f(*data(np), a, **k) for a in (0, 3, 5, [0, 1, 3], [3, 1], 2.5, -1, [], [[1]]) for k in ({}, {"full": True}, {"rcond": 1e-3})]
    + [lambda np, f: f(*data(np), 2, w=np.arange(25)), lambda np, f: f(*data(np), 2, w=[1, 2]), lambda np, f: f(*data(np), 2, w=[[1]]), lambda np, f: f([], [], 1),
       lambda np, f: f([1, 2], [1, 2, 3], 1), lambda np, f: f([[1]], [1], 1), lambda np, f: f([1], 1, 1), lambda np, f: f([1, 2, 3], np.eye(3), 1),
       lambda np, f: f([1, 2, 3], np.eye(3), [0, 1], full=True), lambda np, f: f(data(np)[0] * 1j, data(np)[1], 2), lambda np, f: f([1, 1, 1], [1, 2, 3], 2),
       lambda np, f: f(np.arange(5, dtype=np.float32), np.arange(5, dtype=np.float32), 1)],
    "trim": of_one("trim", SERIES + BAD) + [lambda np, f, t=t: f([1, 0.5, 1e-3, 0], t) for t in (0, 1e-2, 2, -1)],
    "companion": of_one("companion", SERIES + BAD),
    "roots": of_one("roots", SERIES[:13] + SERIES[17:] + BAD) + [lambda np, f: f([-6, 11, -6, 1]), lambda np, f: f([1, 0, 1])],
    "gauss": [lambda np, f, n=n: f(n) for n in (1, 2, 3, 7, 20, 0, -1, 1.5)],
    "weight": of_one("weight", [p for i, p in enumerate(POINTS) if i not in (5, 12)]),
    "2poly": of_one("2poly", SERIES + BAD), "poly2": of_one("poly2", SERIES + BAD),
}
GENERAL["sub"], GENERAL["mul"], GENERAL["div"] = [GENERAL["add"]] * 3
OTHER = {
    "polyvalfromroots": [lambda np, f, x=x, r=r: f(x(np), r(np)) for x in POINTS for r in SERIES[:8] + STACKS[:1]]
    + [lambda np, f: f(np.arange(3.0), STACKS[0](np), tensor=False), lambda np, f: f(np.arange(3.0), [1, 2, 3], tensor=False)],
    "chebpts1": [lambda np, f, n=n: f(n) for n in (1, 2, 5, 12, 0, 1.5)], "chebpts2": [lambda np, f, n=n: f(n) for n in (1, 2, 5, 12, 2.5)],
    "chebinterpolate": [lambda np, f, n=n: f(lambda x: x ** 3 + 1, n) for n in (0, 1, 4, 9, -1, 1.5, [1])] + [lambda np, f: f(lambda x, a: x * a, 3, (2,))],
    "as_series": [lambda np, f, a=a: f([s(np) for s in a]) for a in ([SERIES[2], SERIES[4]], [SERIES[8], SERIES[10]], [SERIES[8], SERIES[2]], *[[b] for b in BAD], SERIES)]
    + [lambda np, f: f([[1, 0, 0], [0, 0]], trim=False)],
    "trimseq": [lambda np, f, s=s: f(s(np)) for s in SERIES if s(numpy) is not None and numpy.ndim(s(numpy))] + [lambda np, f: f([]), lambda np, f: f([0, 0])],
    "trimcoef": GENERAL["trim"], "getdomain": of_one("getdomain", SERIES + BAD),
    "mapparms": [lambda np, f, a=a: f(*a) for a in (((-1, 1), (0, 4)), ((0.0, 1.0), (1.0, 0.0)), ((1j, 2), (0, 1)), ((1, 1), (0, 1)), ((1,), (2,)))],
    "mapdomain": [lambda np, f, x=x: f(x(np), (-1, 1), (0, 5)) for x in POINTS],
    "format_float": [lambda np, f, x=x, p=p: f(x, parens=p) for p in (False, True) for x in (
        1.0, 0.1, 1e-9, 1e8, 1e7, 123456.789, float("nan"), float("inf"), -2.5, 3, 1 / 3, 1 + 2j, 1e-4, 0.0)] + [lambda np, f: f(np.float32(0.1)), lambda np, f: f(np.int64(4)), lambda np, f: f(np.float64(1) / 3)],
}


def same_or_text(x, y, close):
    """Whether two results agree; numbers may differ by `close` of the largest of them."""
    if isinstance(x, tuple) and isinstance(y, tuple):
        return len(x) == len(y) and all(same_or_text(a, b, close) for a, b in zip(x, y))
    if not isinstance(x, numpy.ndarray) or not isinstance(y, numpy.ndarray):
        return type(x) is type(y) and x == y
    if x.dtype != y.dtype or x.shape != y.shape:
        return False
    if x.dtype.itemsize < 8 or x.dtype == numpy.complex64:
        close = max(close, 1e-5)
    return numpy.allclose(x, y, rtol=close, atol=close * max(1.0, numpy.abs(x[numpy.isfinite(x)]).max(initial=0)), equal_nan=True)


def plain(x, close=0):
    """A result as data that can be compared between the libraries: bytes when it must be exact."""
    if isinstance(x, SERIES_CLASSES):
        return type(x).__name__, plain(x.coef, close), plain(x.domain, close), plain(x.window, close), x.symbol
    if isinstance(x, (tuple, list)):
        return (type(x).__name__, *(plain(v, close) for v in x))
    if hasattr(x, "dtype") and hasattr(x, "tobytes"):
        kind = type(x).__name__ if x.shape == () else "ndarray"
        if close:
            return kind, numpy.array(x.tolist(), dtype=x.dtype.name).reshape(x.shape)
        values = numpy.array(x.tolist(), dtype=x.dtype.name).reshape(x.shape)
        if values.dtype.kind in "fc":                  # all nans are one
            values = numpy.where(numpy.isnan(values), numpy.nan, values).astype(values.dtype)
        return kind, x.dtype.name, tuple(x.shape), values.tobytes()
    return type(x).__name__, repr(x)


def outcome(run, close):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return plain(run(), close)
        except Exception as e:
            return "raised", type(e).__name__.replace("UFuncTypeError", "TypeError")      # of which it is a kind


def compare(cases, np_and_f, close):
    """(same, total, what differs) for cases run with both libraries."""
    good, wrong = 0, []
    for i, case in enumerate(cases):
        a, b = [outcome(lambda: case(np, f), close) for np, f in np_and_f]
        if same_or_text(a, b, close):
            good += 1
        else:
            wrong.append(f"  {i}: NumPy {str(readable(a))[:300]}\n     here  {str(readable(b))[:300]}")
    return good, len(cases), wrong


def readable(x):
    if isinstance(x, tuple):
        if len(x) == 4 and isinstance(x[3], bytes):
            return x[1], x[2], numpy.frombuffer(x[3], x[1]).tolist()
        return tuple(readable(v) for v in x)
    return x


# ---------------------------------------------------------------- the classes

def some(np, C):
    """A few series of a class."""
    return [C([1, 2, 3]), C([0.5]), C([1.5, -2, 0, 4.25], domain=[0, 2]), C([1, 2, 3], window=[-2, 2]), C([1 + 1j, 2]), C([1, 2, 3], symbol="t"),
            C([0, 1.5, 0]), C([1e10, -1e-9, 1 / 3]), C(np.arange(14) / 3), C([1, -2, 3], domain=[-3, 1], symbol="var_1")]


OTHERS = [2, 0.5, -1.5, 1j, [1, 2], (0.5, 1, 2), [1, 2, 3, 4, 5], "a", None, 0, [0]]


def every(run):
    """One case per sample series."""
    return [lambda np, C, i=i: run(some(np, C)[i]) for i in range(10)]


def operators(op):
    return [lambda np, C, i=i, o=o: op(some(np, C)[i], o) for i in (0, 2, 4, 8) for o in OTHERS] \
        + [lambda np, C, i=i, o=o: op(o, some(np, C)[i]) for i in (0, 2, 4, 8) for o in OTHERS] \
        + [lambda np, C, i=i, j=j: op(some(np, C)[i], some(np, C)[j]) for i in range(10) for j in range(10)] \
        + [lambda np, C: op(np.arange(3.0), some(np, C)[0]), lambda np, C: op(some(np, C)[0], np.arange(3.0)), lambda np, C: op(some(np, C)[0], np.float64(2)),
           lambda np, C: op(np.float64(2), some(np, C)[0])]


def printed(text):
    def case(np, C, i):
        out = []
        for options in ({}, {"precision": 3}, {"linewidth": 20}, {"floatmode": "fixed", "precision": 4}, {"sign": "+"}):
            with np.printoptions(**options):
                out.append(text(some(np, C)[i]))
        return out
    return [lambda np, C, i=i: case(np, C, i) for i in range(10)]


def sub_series(np, C):
    """A subclass keeps its class through arithmetic."""
    class Mine(C):
        pass
    return type(Mine([1, 2]) + 1).__name__, type(Mine([1, 2]).deriv()).__name__, Mine([1, 2]) == C([1, 2]), repr(Mine([1]))


CLASS_CASES = {
    "new": [lambda np, C, a=a, k=k: C(a, **k) for a in ([1, 2], [1, 2, 0], 3, [], [[1]], "a") for k in (
        {}, {"domain": [0, 1]}, {"window": [0, 1]}, {"domain": [1]}, {"window": [1, 2, 3]}, {"symbol": "y"}, {"symbol": "2y"}, {"symbol": ""}, {"symbol": 3})],
    "+": operators(lambda a, b: a + b), "-": operators(lambda a, b: a - b), "*": operators(lambda a, b: a * b), "/": operators(lambda a, b: a / b),
    "//": operators(lambda a, b: a // b), "%": operators(lambda a, b: a % b), "divmod": operators(divmod),
    "==": operators(lambda a, b: (bool(a == b), bool(a != b)) if isinstance(a, SERIES_CLASSES) and isinstance(b, SERIES_CLASSES) else None),
    "**": [lambda np, C, i=i, n=n: some(np, C)[i] ** n for i in range(8) for n in (0, 1, 3, -1, 1.5)] + [lambda np, C: C([1, 2]) ** 101],
    "unary": every(lambda p: (-p, +p, len(p), list(p), p.degree(), p.copy(), p.mapparms())),
    "call": [lambda np, C, i=i, x=x: some(np, C)[i](x(np)) for i in range(10) for x in POINTS],
    "of a series": [lambda np, C: some(np, C)[0](C([0, 1])), lambda np, C: some(np, C)[2](some(np, C)[0])],
    "deriv": [lambda np, C, i=i, m=m: some(np, C)[i].deriv(m) for i in range(10) for m in (0, 1, 2, 7, -1)],
    "integ": [lambda np, C, i=i, a=a: some(np, C)[i].integ(**a) for i in range(10) for a in ({}, {"m": 2}, {"m": 2, "k": [1, 2]}, {"lbnd": 0.5}, {"k": [1, 2]})],
    "roots": every(lambda p: p.roots()),
    "linspace": [lambda np, C, i=i, a=a: some(np, C)[i].linspace(**a) for i in range(10) for a in ({}, {"n": 7}, {"n": 4, "domain": [0, 9]})],
    "trim": every(lambda p: p.trim()) + every(lambda p: p.trim(1e-3)) + every(lambda p: p.trim(-1)),
    "truncate": [lambda np, C, i=i, n=n: some(np, C)[i].truncate(n) for i in (0, 1, 8) for n in (1, 2, 50, 0, 1.5)],
    "cutdeg": [lambda np, C, i=i, n=n: some(np, C)[i].cutdeg(n) for i in (0, 1, 8) for n in (0, 1, 50, -1, 1.5)],
    "convert": every(lambda p: p.convert()) + every(lambda p: p.convert(domain=[0, 1])) + every(lambda p: p.convert(domain=[0, 1], window=[1, 3])),
    "cast": [lambda np, C, i=i: C.cast(some(np, C)[i]) for i in range(10)] + [lambda np, C: C.cast(some(np, C)[0], domain=[0, 2], window=[1, 2])],
    "fit": [lambda np, C, k=k, d=d: C.fit(*data(np), d, **k) for d in (1, 4, [0, 2]) for k in (
        {}, {"domain": [-1, 1]}, {"domain": []}, {"window": [0, 1]}, {"full": True}, {"symbol": "z"}, {"w": [1.0] * 25})] + [lambda np, C: C.fit([1, 1], [1, 2], 0)],
    "fromroots": [lambda np, C, k=k, r=r: C.fromroots(r, **k) for r in ([1, 2, 3], [0.5], [1j, -1j], []) for k in (
        {}, {"domain": None}, {"domain": [0, 4]}, {"window": [0, 1]}, {"symbol": "q"})],
    "identity": [lambda np, C, k=k: C.identity(**k) for k in ({}, {"domain": [0, 3]}, {"window": [1, 2]}, {"symbol": "s"})],
    "basis": [lambda np, C, n=n: C.basis(n) for n in (0, 1, 5, -1, 1.5)] + [lambda np, C: C.basis(2, domain=[0, 1], window=[0, 2], symbol="b")],
    "repr": printed(repr), "str": printed(str), "ascii": printed(lambda p: format(p, "ascii")), "unicode": printed(lambda p: format(p, "unicode")),
    "format": [lambda np, C: format(C([1]), ""), lambda np, C: format(C([1]), "bad")], "latex": printed(lambda p: p._repr_latex_()),
    "pickle": every(lambda p: pickle.loads(pickle.dumps(p))), "has_same": [lambda np, C, i=i, n=n: bool(getattr(some(np, C)[i], "has_same" + n)(some(np, C)[0]))
                                                                               for i in range(10) for n in ("coef", "domain", "window", "type")],
    "subclass": [sub_series], "constants": [lambda np, C: (C.domain, C.window, C.basis_name, C.maxpower, C.__name__, C([1]).symbol, C.__hash__)],
}
CLASS_CLOSE = {"roots": 1e-6, "fit": 1e-9}


def between(np, P):
    """A series taken round all the classes."""
    p = P.Chebyshev([1, 2, 3, 0.5], domain=[0, 3])
    out = [p]
    for name in CLASSES:
        p = p.convert(kind=getattr(P, name))
        out += [p, getattr(P, name).cast(out[0])]
    return out


def mixed(np, P, a, b):
    return getattr(P, a)([1, 2]) + getattr(P, b)([1, 2])


def style(np, P, name):
    try:
        P.set_default_printstyle(name)
        return [str(getattr(P, c)([1, 2, 3])) for c in CLASSES]
    finally:
        P.set_default_printstyle("unicode")


def everything():
    """(printed name, cases, what each library runs them with, tolerance) for all there is."""
    libraries = (numpy, numpy.polynomial), (HERE, _polynomial)
    for module, prefix in BASES.items():
        for name in getattr(numpy.polynomial, module).__all__:
            if name in CLASSES:
                continue
            short = "2poly" if name.endswith("2poly") else "poly2" if name.startswith("poly2") else name.removeprefix(prefix)
            pairs = [(np, getattr(getattr(P, module), name, None)) for np, P in libraries]
            if not callable(pairs[0][1]):
                cases = [lambda np, f: f]
            else:
                cases = OTHER.get(name) or GENERAL.get(short, [])
                cases = cases + [lambda np, f: str(inspect.signature(f))]
            yield f"{module}.{name}", cases, pairs, CLOSE.get(short, 0)
    for name in numpy.polynomial.polyutils.__all__:
        yield f"polyutils.{name}", OTHER[name], [(np, getattr(P.polyutils, name, None)) for np, P in libraries], 0
    for name in CLASSES:
        for what, cases in CLASS_CASES.items():
            yield f"{name}.{what}", cases, [(np, getattr(P, name)) for np, P in libraries], CLASS_CLOSE.get(what, 0)
    yield "Chebyshev.interpolate", [lambda np, P, k=k: P.Chebyshev.interpolate(lambda x: x ** 3, 4, **k) for k in ({}, {"domain": [0, 2]})], libraries, 0
    yield "between classes", [between] + [lambda np, P, a=a, b=b: mixed(np, P, a, b) for a in CLASSES for b in CLASSES], libraries, 0
    yield "set_default_printstyle", [lambda np, P, s=s: style(np, P, s) for s in ("ascii", "unicode", "other")], libraries, 0


if __name__ == "__main__":
    good = total = 0
    for name, cases, pairs, close in everything():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        same, count, wrong = compare(cases, pairs, close) if pairs[1][1] is not None else (0, 1, ["  not there"])
        if not cases:
            same, count, wrong = 0, 1, ["  no case"]
        good, total = good + same, total + count
        print(f"{name}: {same}/{count}", *wrong, sep="\n")
    print(f"total: {good}/{total}")
    print("answered by NumPy itself:", sorted(party.numpy.fallbacks) or "nothing")
    sys.exit(good != total)
