#!/usr/bin/env python3
"""party.numpy's linalg against NumPy's, to the last bit.

Every case is the same call on both, with the same numbers in the same places
in memory. `identical` means the same dtype, shape and kind of result (array or
scalar) and the same bytes (any nan counts as any other nan), or the same
exception with the same message. `close` means only that the numbers agree to
1e-9 of the largest one (1e-4 in single precision); the report names such
cases, so nothing passes as identical that is not. Run it with a Python that
has NumPy:

    path/to/python tests/numpy/linalg.py [--speed]
"""
import math
import os
import sys
import time
import warnings

import numpy as real

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import party.numpy as cup       # noqa: E402
import party.numpy._linalg as mine      # noqa: E402

TALLY = {}              # function -> [identical, close, different]
SHOWN = {}
KINDS = ("float32", "float64", "complex64", "complex128")
rng = real.random.default_rng(7)


class In:
    """An argument of a case: an array, and how to look at it (a slice, a transpose), so that both sides get it laid out alike.

    Accelerate's dot products round differently for data that starts elsewhere between two multiples of 64 bytes, so
    NumPy's own answer for the same numbers changes from one array to the next. Both sides get data that starts alike."""

    def __init__(self, base, view=None):
        self.base, self.view = real.ascontiguousarray(base) if real.ndim(base) else real.asarray(base), view

    start = 0

    def cup(self):
        a = cup.array(self.base)
        self.start = cup._f_address(a) % 128
        return self.view(a) if self.view else a

    def real(self):
        room = real.empty(self.base.nbytes + 256, dtype="uint8")
        at = (self.start - room.ctypes.data) % 128
        a = room[at:at + self.base.nbytes].view(self.base.dtype).reshape(self.base.shape)
        a[...] = self.base
        return self.view(a) if self.view else a


def given(x, side):
    if isinstance(x, In):
        return getattr(x, side)()
    if isinstance(x, (list, tuple)):
        return type(x)(given(v, side) for v in x)
    return x


def parts(x):
    """A result as a list of plain parts."""
    if isinstance(x, (tuple, list)):
        return [type(x).__name__, *(q for v in x for q in parts(v))]
    if isinstance(x, real.ndarray):
        return [("array", x)]
    if isinstance(x, cup.ndarray):
        return [("array", real.array(x) if x.size else real.zeros(x.shape, x.dtype.name))]
    if isinstance(x, real.generic):
        return [("scalar", real.asarray(x))]
    if isinstance(x, cup.generic):
        return [("scalar", real.asarray(x.item(), dtype=x.dtype.name))]
    return [(type(x).__name__, x)]


def outcome(call):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return call(), None
    except Exception as e:
        kind = next(c for c in type(e).__mro__ if not c.__name__.startswith(("_", "UFunc")))        # NumPy's own are TypeErrors
        return None, (kind.__name__, str(e))


def same_bytes(a, b):
    if a.tobytes() == b.tobytes():
        return True
    if a.dtype.kind not in "fc":
        return False
    if a.dtype.kind == "c":
        half = real.float32 if a.dtype == real.complex64 else real.float64
        a, b = real.ascontiguousarray(a).reshape(-1).view(half), real.ascontiguousarray(b).reshape(-1).view(half)
    nan = real.isnan(a)
    return real.array_equal(nan, real.isnan(b)) and real.where(nan, 0, a).tobytes() == real.where(nan, 0, b).tobytes()


def near(a, b):
    """The largest difference, as a part of the largest number; None when the two do not have the same infs and nans."""
    if not real.array_equal(real.isfinite(a), real.isfinite(b)):
        return None
    ok = real.isfinite(a)
    top = real.abs(a[ok]).max(initial=0)
    return float(real.abs(a[ok] - b[ok]).max(initial=0) / (top or 1))


def judge(theirs, ours):
    """0 identical, 1 close, 2 different; and what is not the same."""
    if theirs[1] or ours[1]:
        return (0, "") if theirs[1] == ours[1] else (2, f"numpy {theirs[1] or 'answers'}, party {ours[1] or 'answers'}")
    a, b = parts(theirs[0]), parts(ours[0])
    if len(a) != len(b):
        return 2, f"numpy {len(a)} parts, party {len(b)}"
    worst, said = 0, ""
    for x, y in zip(a, b):
        if isinstance(x, str) or not isinstance(x[1], real.ndarray):
            if x != y:
                return 2, f"numpy {x!r}, party {y!r}"
            continue
        if x[0] != y[0] or not isinstance(y[1], real.ndarray) or x[1].dtype != y[1].dtype or x[1].shape != y[1].shape:
            describe = [f"{p[0]} {getattr(p[1], 'dtype', '')} {getattr(p[1], 'shape', '')}" for p in (x, y)]
            return 2, f"numpy {describe[0]}, party {describe[1]}"
        if same_bytes(x[1], y[1]):
            continue
        off = near(x[1], y[1]) if x[1].dtype.kind in "fc" else None
        limit = 1e-4 if x[1].dtype.name in ("float16", "float32", "complex64") else 1e-9
        if off is None or off > limit:
            return 2, f"numpy {x[1].ravel()[:4]}, party {y[1].ravel()[:4]}"
        worst, said = 1, f"off by {off:.1e}"
    return worst, said


def case(name, *args, label="", theirs=None, ours=None, **kwargs):
    """One call, on both sides."""
    theirs, ours = theirs or getattr(real.linalg, name), ours or getattr(mine, name)
    p, k = given(args, "cup"), {name: given(v, "cup") for name, v in kwargs.items()}
    q, j = given(args, "real"), {name: given(v, "real") for name, v in kwargs.items()}
    b, a = outcome(lambda: ours(*p, **k)), outcome(lambda: theirs(*q, **j))
    grade, said = judge(a, b)
    TALLY.setdefault(name, [0, 0, 0])[grade] += 1
    if grade and SHOWN.setdefault(name, 0) < 4:
        SHOWN[name] += 1
        shapes = [f"{x.base.dtype}{x.base.shape}" if isinstance(x, In) else type(x).__name__ if isinstance(x, list) else repr(x) for x in args]
        print(f"  {('', 'close', 'DIFFERENT')[grade]}: {name}({', '.join(shapes)}{', ' if kwargs else ''}{', '.join(f'{k}={v}' for k, v in kwargs.items() if not isinstance(v, In))}) {label}: {said}")
    return grade


def report():
    total = [0, 0, 0]
    for name, (same, close, other) in TALLY.items():
        print(f"{name}: {same} identical / {close} close / {other} different of {same + close + other}")
        total = [t + n for t, n in zip(total, (same, close, other))]
    print(f"total: {total[0]} identical / {total[1]} close / {total[2]} different of {sum(total)}")
    print(f"handed to NumPy: {sorted(cup.fallbacks) or 'nothing'}")
    return 1 if total[2] or cup.fallbacks else 0


# ---------------------------------------------------------------- the matrices

def numbers(shape, kind, whole=False):
    if kind in ("int64", "int8", "bool"):
        return rng.integers(0, 2 if kind == "bool" else 9, shape).astype(kind)
    a = rng.standard_normal(shape)
    if whole:
        a = real.round(a * 3)
    if kind[0] == "c":
        a = a + 1j * (rng.standard_normal(shape) if not whole else real.round(rng.standard_normal(shape) * 3))
    return a.astype(kind)


VIEWS = {
    "transposed": lambda a: a.swapaxes(-1, -2),
    "every other": lambda a: a[..., ::2, 1::2],
    "backwards": lambda a: a[..., ::-1, ::-1],
    "backwards rows": lambda a: a[..., ::-1, :],
}


def matrices(m, n, kind):
    """Inputs whose matrices are m by n, in several layouts and stacks."""
    yield "", In(numbers((m, n), kind))
    yield "transposed", In(numbers((n, m), kind), VIEWS["transposed"])
    yield "every other", In(numbers((2 * m, 2 * n), kind), VIEWS["every other"])
    yield "backwards", In(numbers((m, n), kind), VIEWS["backwards"])
    yield "stack", In(numbers((3, m, n), kind))
    yield "stack, turned", In(numbers((n, 2, m, 3), kind), lambda a: a.transpose(3, 1, 2, 0))
    yield "stack of none", In(numbers((0, m, n), kind))


def hermitian(n, kind, stack=()):
    a = numbers((*stack, n, n), kind)
    return (a + a.conj().swapaxes(-1, -2)) / 2 if kind not in ("int64", "int8", "bool") else a | a.swapaxes(-1, -2)


def positive(n, kind, stack=()):
    a = numbers((*stack, n, n), kind).astype("complex128" if kind[0] == "c" else "float64")
    return (a @ a.conj().swapaxes(-1, -2) + real.eye(n) * n).astype(kind)


def bad_ones(kind):
    """Square matrices that are singular, nearly so, or not numbers throughout."""
    one = real.ones((3, 3), kind)
    yield "ones", one
    yield "zeros", one * 0
    yield "whole numbers", numbers((4, 4), kind, whole=True)
    yield "rank 2", (numbers((5, 2), kind) @ numbers((2, 5), kind)).astype(kind)
    h = real.array([[1 / (i + j + 1) for j in range(9)] for i in range(9)]).astype(kind)
    yield "Hilbert", h
    yield "huge and tiny", (real.diag([1e-30, 1.0, 1e30]) + 1e-3).astype(kind)
    yield "a nan", real.where(real.eye(3) > 0, real.nan, one).astype(kind)
    yield "an inf", real.where(real.eye(3) > 0, real.inf, one).astype(kind)
    yield "negative zero", (-one * 0)
    yield "rotation", real.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).astype(kind)
    yield "Jordan", (real.eye(4) * 2 + real.eye(4, k=1)).astype(kind)
    yield "stack with a singular one", real.stack([real.eye(3), real.ones((3, 3)), real.eye(3) * 2]).astype(kind)
    yield "stack with a nan", real.stack([real.eye(3), real.full((3, 3), real.nan), real.eye(3) * 2]).astype(kind)


SQUARE = ("inv", "det", "slogdet", "eigvals", "eig", "eigvalsh", "eigh", "cholesky")
ANY = ("svd", "svdvals", "qr", "pinv", "matrix_rank", "cond", "matrix_norm")
ORDERS = (None, "fro", "nuc", 1, -1, 2, -2, math.inf, -math.inf)


def square_cases():
    for kind in (*KINDS, "int64", "bool", "float16"):
        for n in (0, 1, 2, 3, 4, 5, 8, 17, 40):
            for label, a in matrices(n, n, kind):
                for name in SQUARE[:5]:
                    case(name, a, label=label)
            for stack in ((), (3,), (2, 2)):
                h = In(hermitian(n, kind, stack)) if kind != "float16" else In(real.eye(max(n, 1), dtype=kind))
                for uplo in "LUl":
                    case("eigvalsh", h, UPLO=uplo)
                    case("eigh", h, uplo)
                if kind not in ("bool", "float16"):
                    case("cholesky", In(positive(n, kind, stack)))
                    case("cholesky", In(positive(n, kind, stack)), upper=True)
            case("eigh", In(numbers((n, n), kind)), label="not symmetric")
            case("cholesky", In(positive(2 * n, "float64"), VIEWS["every other"]), label="not positive definite or not symmetric")
    for kind in KINDS:
        for label, a in bad_ones(kind):
            for name in (*SQUARE, *ANY[:-1]):
                if name == "eigvals" or name == "eig" or name != "qr" or "nan" not in label:
                    case(name, In(a), label=label)
            for p in ORDERS:
                case("cond", In(a), p, label=label)
    for name in (*SQUARE, *ANY):
        for shape in ((), (3,), (2, 3)):
            if name not in ANY or shape != (2, 3):
                case(name, In(real.ones(shape)), label="wrong shape")
    case("eigh", In(real.eye(2)), "X")
    case("eigvalsh", In(real.eye(2)), "X")
    case("det", In(real.eye(3) * 1e150), label="overflows")
    case("det", In(real.eye(3) * 1e-150), label="underflows")
    for n in (150, 400):            # large enough for LAPACK's blocked and threaded code
        for kind in ("float64", "complex128"):
            a = numbers((n, n), kind)
            for name in ("inv", "det", "slogdet", "eigvals", "eig"):
                case(name, In(a))
            case("eigh", In(hermitian(n, kind)))
            case("cholesky", In(positive(n, kind)))
            for name in ("svd", "qr", "pinv"):
                case(name, In(a[:, :n - 30]))


def rectangular_cases():
    for kind in (*KINDS, "int64", "float16"):
        for m, n in ((0, 0), (0, 3), (3, 0), (1, 1), (1, 4), (4, 1), (2, 2), (2, 5), (5, 2), (3, 3), (9, 4), (4, 9), (40, 12), (12, 40)):
            for label, a in matrices(m, n, kind):
                case("svd", a, label=label)
                case("svd", a, full_matrices=False, label=label)
                case("svd", a, compute_uv=False, label=label)
                case("svdvals", a, label=label)
                for mode in ("reduced", "complete", "r", "raw"):
                    case("qr", a, mode=mode, label=label)
                case("pinv", a, label=label)
                case("pinv", a, rtol=0.1, label=label)
                case("pinv", a, rtol=None, label=label)
                case("matrix_rank", a, label=label)
                case("matrix_rank", a, tol=1.0, label=label)
                case("matrix_rank", a, rtol=0.2, label=label)
                for p in ORDERS if m == n else (None, 2, -2):
                    case("cond", a, p, label=label)
                for p in ORDERS:
                    case("matrix_norm", a, ord=p, label=label)
                    case("matrix_norm", a, ord=p, keepdims=True, label=label)
        for n in (1, 3, 6):
            for stack in ((), (3,)):
                if kind == "float16":
                    continue
                h = In(hermitian(n, kind, stack))
                case("svd", h, hermitian=True)
                case("svd", h, hermitian=True, compute_uv=False)
                case("pinv", h, hermitian=True)
                case("matrix_rank", h, hermitian=True)
    for mode in ("f", "full", "e", "economic", "foo"):
        case("qr", In(numbers((4, 3), "float64")), mode)
    case("pinv", In(real.ones((2, 2))), 0.1, rtol=0.1)
    case("pinv", In(numbers((3, 4, 2), "float64")), In(real.array([0.1, 0.5, 0.9])), label="one rcond each")
    case("matrix_rank", In(real.ones((2, 2))), 0.1, rtol=0.1)
    case("matrix_rank", In(numbers((3, 4, 2), "float64")), In(real.array([0.1, 0.5, 5.0])), label="one tol each")
    case("cond", In(real.ones((2, 2))), 3)


def equation_cases():
    for kind in (*KINDS, "int64"):
        for other in (kind, "float64", "complex64", "float32", "int64"):
            for n in (0, 1, 2, 3, 6, 20):
                a = numbers((n, n), kind) + (real.eye(n) * 20).astype(kind)
                case("solve", In(a), In(numbers(n, other)))
                for k in (0, 1, 4):
                    case("solve", In(a), In(numbers((n, k), other)))
                    case("solve", In(a, VIEWS["transposed"]), In(numbers((k, n), other), VIEWS["transposed"]), label="transposed")
                case("solve", In(a), In(numbers(2 * n, other), lambda b: b[::2]), label="every other")
                case("solve", In(a), In(numbers(n, other), lambda b: b[::-1]), label="backwards")
                stack = real.stack([a, a + real.eye(n, dtype=kind)])
                case("solve", In(stack), In(numbers(n, other)))
                case("solve", In(stack), In(numbers((2, n, 3), other)))
                case("solve", In(stack), In(numbers((4, 1, n, 3), other)))
                case("solve", In(a), In(numbers((3, n, 2), other)))
                case("solve", In(stack[:, None]), In(numbers((5, n, 2), other)))
                case("solve", In(stack[:0]), In(numbers((n, 2), other)))
    bad = ((2, 2), (3,)), ((2, 2), (3, 1)), ((2, 2), ()), ((2, 3), (2,)), ((4, 2, 2), (4, 2)), ((4, 2, 2), (3, 2, 2)), \
        ((4, 5, 2, 2), (3, 2, 2)), ((2, 2, 2), (3, 2, 1)), ((2, 2), (2,)), ((2, 2), (2, 2)), ((3,), (3,))
    for a, b in bad:
        case("solve", In(real.ones(a)), In(real.ones(b)))
    for kind in KINDS:
        for label, a in bad_ones(kind):
            case("solve", In(a), In(real.ones(a.shape[-1])), label=label)

    for kind in (*KINDS, "int64"):
        for other in (kind, "float64", "complex64"):
            for m, n in ((0, 0), (0, 3), (3, 0), (1, 1), (4, 4), (6, 3), (3, 6), (30, 8), (8, 30), (60, 60)):
                a = numbers((m, n), kind)
                case("lstsq", In(a), In(numbers(m, other)))
                case("lstsq", In(numbers((n, m), kind), VIEWS["transposed"]), In(numbers((4, m), other), VIEWS["transposed"]))
                for k in (0, 1, 3):
                    case("lstsq", In(a), In(numbers((m, k), other)))
                    case("lstsq", In(a), In(numbers((m, k), other)), rcond=0.3)
                if m and n:
                    case("lstsq", In(real.concatenate([a, a[:, :1]], 1)), In(numbers(m, other)), rcond=-1)
        for label, a in bad_ones(kind if kind != "int64" else "float64"):
            case("lstsq", In(a), In(real.ones(a.shape[0])), label=label)
    for a, b in (((3, 2), (2,)), ((2, 3, 2), (2,)), ((3, 2), (3, 2, 2)), ((3,), (3,)), ((3, 2), ())):
        case("lstsq", In(real.ones(a)), In(real.ones(b)))
    case("lstsq", In(real.ones((3, 2))), In(real.ones(3)), rcond=[1, 2])

    for kind in (*KINDS, "int64"):
        a = numbers((2, 3, 6), kind)
        case("tensorsolve", In(a), In(numbers((2, 3), kind)))
        case("tensorsolve", In(numbers((2, 6, 3), kind)), In(numbers((2, 3), kind)), axes=(1,))
        case("tensorsolve", In(numbers((4, 2, 2), kind)), In(numbers(4, kind)))
        case("tensorinv", In(numbers((4, 6, 8, 3), kind)), ind=2)
        case("tensorinv", In(numbers((24, 8, 3), kind)), ind=1)
    case("tensorsolve", In(a), In(real.ones(5)))
    case("tensorsolve", In(real.eye(6).reshape(2, 3, 2, 3)), In(real.ones((2, 3))), axes=(5,))
    case("tensorinv", In(real.eye(4).reshape(2, 2, 2, 2)), ind=0)
    case("tensorinv", In(real.eye(4).reshape(2, 2, 2, 2)), ind=3)

    for kind in (*KINDS, "int64", "bool"):
        for n in (1, 2, 3, 7):
            for power in (0, 1, 2, 3, 4, 5, 6, 7, 10, -1, -2, -3, -5):
                case("matrix_power", In(numbers((n, n), kind)), power)
                case("matrix_power", In(numbers((2, n, n), kind), VIEWS["transposed"]), power)
    case("matrix_power", In(real.ones((2, 2))), 1.5)
    case("matrix_power", In(real.ones((2, 2))), -1)
    case("matrix_power", In(real.ones((2, 3))), 2)


def norm_cases():
    for kind in (*KINDS, "int64", "bool", "float16"):
        for shape in ((0,), (1,), (5,), (7,), (33,), (1000,)):
            for view in (None, lambda a: a[::-1], lambda a: a[::2]):
                x = In(numbers(shape, kind), view)
                for ord in (None, 1, 2, 3, 0, 0.5, -1, -2, -2.5, math.inf, -math.inf, "fro", "nuc"):
                    case("norm", x, ord)
                    case("norm", x, ord, axis=0, keepdims=True)
                    case("vector_norm", x, ord=ord if ord is not None else 2)
        for view in (None, lambda a: a.T, lambda a: a[:, ::-1], lambda a: a.transpose(1, 0, 2), lambda a: a[::2]):
            x = In(numbers((4, 5, 6), kind), view)
            for axis in (None, 0, 1, -1, (0,), (0, 1), (2, 0), (-1, -2)):
                for ord in (None, 1, 2, -2, 3, math.inf, -math.inf, "fro", "nuc", -1):
                    for keep in (False, True):
                        case("norm", x, ord, axis=axis, keepdims=keep)
            for axis in (None, 0, -1, (0, 1), (2, 0), (0, 1, 2)):
                for ord in (1, 2, 3, 0, math.inf):
                    for keep in (False, True):
                        case("vector_norm", x, axis=axis, ord=ord, keepdims=keep)
        case("norm", In(numbers((), kind)))
        case("vector_norm", In(numbers((), kind)))
        case("norm", In(numbers((30, 40), kind)))
        case("norm", In(numbers((30, 40), kind), lambda a: a.T))
        case("norm", In(numbers((30, 40), kind), lambda a: a[:, ::3]))
        case("norm", In(numbers((30, 40), kind)), keepdims=True)
    two = In(real.ones((2, 2)))
    for ord, axis in (("x", None), ("fro", 0), (None, "a"), (None, (0, 0)), (None, (0, 3)), (None, 3), (2, (0, 1, 2)), (None, 1.0)):
        case("norm", two, ord, axis=axis)
    case("norm", In(real.ones((2, 2, 2))), 2)
    case("norm", In(real.asarray(1.0)), 2)
    case("vector_norm", two, axis=(0, 0))
    case("vector_norm", two, axis=(0, 2))


def product_cases():
    for kind in (*KINDS, "int64"):
        a, b, c, d = (In(numbers(s, kind)) for s in ((7, 30), (30, 5), (5, 40), (40, 3)))
        for chain in ([a, b], [a, b, c], [a, b, c, d], [b, c, d], [In(numbers(30, kind)), b, c], [a, b, In(numbers(5, kind))],
                      [In(numbers(30, kind)), b, In(numbers(5, kind))], [In(numbers(7, kind)), a, b, c, In(numbers(40, kind))]):
            case("multi_dot", chain)
        case("outer", In(numbers(5, kind)), In(numbers(7, kind)))
        case("outer", In(numbers(5, kind)), In(numbers(7, "float32")))
        for shape in ((4, 4), (3, 5), (2, 4, 4), (2, 3, 5, 4)):
            x = In(numbers(shape, kind))
            case("matrix_transpose", x)
            for offset in (0, 1, -2, 9):
                case("diagonal", x, offset=offset)
                case("trace", x, offset=offset)
            case("trace", x, dtype="float32")
        for p, q, axis in (((3,), (3,), -1), ((4, 3), (4, 3), -1), ((3, 4), (3, 4), 0), ((2, 4, 3), (4, 3), -1), ((2,), (3,), -1), ((2,), (2,), -1)):
            case("cross", In(numbers(p, kind)), In(numbers(q, kind)), axis=axis)
        for p, q in (((3, 4), (4, 2)), ((4,), (4,)), ((2, 3, 4), (4, 5)), ((2, 3, 4), (2, 4, 5)), ((3, 4), (3, 4)), ((4,), (4, 2))):
            case("matmul", In(numbers(p, kind)), In(numbers(q, kind)))
        for p, q, axes in (((3, 4), (3, 4), 2), ((3, 4), (4, 5), 1), ((2,), (3,), 0), ((2, 3, 4), (4, 3, 5), ((1, 2), (1, 0))), ((3, 4), (3, 4), 1)):
            case("tensordot", In(numbers(p, kind)), In(numbers(q, kind)), axes=axes)
        for p, q, axis in (((5,), (5,), -1), ((3, 5), (3, 5), -1), ((3, 5), (3, 5), 0), ((2, 3, 5), (5,), -1), ((3, 5), (3, 4), -1), ((3, 3), (2, 3), -1)):
            case("vecdot", In(numbers(p, kind)), In(numbers(q, kind)), axis=axis)
        layouts = (None, VIEWS["transposed"], VIEWS["backwards"], lambda a: a[..., ::2, :], lambda a: a[..., :, ::2])
        for m, n, p in ((1, 1, 1), (1, 1, 4), (4, 1, 1), (1, 6, 1), (1, 6, 4), (4, 6, 1), (4, 1, 6), (2, 2, 2), (6, 4, 8), (40, 30, 20), (0, 3, 2), (3, 0, 2)):
            for left in layouts:
                for right in layouts:
                    sides = []
                    for view, shape in ((left, (m, n)), (right, (n, p))):
                        base = {1: shape[::-1], 3: (2 * shape[0], shape[1]), 4: (shape[0], 2 * shape[1])}.get(layouts.index(view), shape)
                        sides.append((base, view))
                    for ahead in ((), (3,)):
                        case("matmul", *(In(numbers((*ahead, *base), kind), view) for base, view in sides), label="layouts")
                    case("multi_dot", [In(numbers(base, kind), view) for base, view in sides], label="layouts")
        for n in (1, 2, 5, 33):
            for step in (1, 2, -1):
                x, y = (In(numbers(abs(step) * n, kind), lambda a, step=step: a[::step]) for _ in range(2))
                for name, values in (("matmul", (x, y)), ("vecdot", (x, y)), ("multi_dot", ([x, y],))):
                    case(name, *values, label="rows with steps")
                case("matmul", In(numbers((4, n), kind)), y, label="rows with steps")
                case("matmul", x, In(numbers((n, 4), kind)), label="rows with steps")
                case("multi_dot", [In(numbers((4, n), kind)), y], label="rows with steps")
                case("multi_dot", [x, In(numbers((n, 4), kind))], label="rows with steps")
    case("multi_dot", [In(real.ones((3, 3)))])
    case("multi_dot", [In(real.ones((3, 3))), In(real.ones((2, 3)))])
    case("multi_dot", [In(real.ones((3, 3))), In(real.ones((2, 3))), In(real.ones((3, 3)))])
    case("multi_dot", [In(real.ones((2, 3, 3))), In(real.ones((2, 3))), In(real.ones((3, 3)))])
    case("outer", In(real.ones((3, 3))), In(real.ones((3, 3))))
    case("matrix_transpose", In(real.ones(3)))
    case("diagonal", In(real.ones(3)))
    case("trace", In(real.ones(3)))


def names():
    for name in real.linalg.__all__:
        TALLY.setdefault("names", [0, 0, 0])[0 if hasattr(mine, name) and name in mine.__all__ else 2] += 1


# ---------------------------------------------------------------- speed

def best(call, seconds=0.25):
    """The fastest of many runs, in microseconds."""
    fastest, until = math.inf, time.perf_counter() + seconds
    while time.perf_counter() < until:
        for _ in range(3):
            start = time.perf_counter()
            call()
            fastest = min(fastest, time.perf_counter() - start)
    return fastest * 1e6


def speed():
    print(f"\n{'best of many, microseconds':34}{'numpy':>11}{'party':>11}{'party is':>12}")
    shapes = ((3, 3), (10, 10), (100, 100), (500, 500), (1000, 3, 3))
    for name in ("solve", "inv", "det", "svd", "eigh", "qr", "cholesky", "eig", "norm"):
        for shape in shapes:
            a = positive(shape[-1], "float64", shape[:-2])
            args = [In(a)] + ([In(numbers(shape[-1], "float64"))] if name == "solve" else [])
            q, p = given(args, "cup"), given(args, "real")
            theirs, ours = getattr(real.linalg, name), getattr(mine, name)
            t, o = best(lambda: theirs(*p)), best(lambda: ours(*q))
            print(f"{name + ' ' + ' x '.join(map(str, shape)):34}{t:11.1f}{o:11.1f}{t / o:11.2f}x")


if __name__ == "__main__":
    names()
    square_cases()
    rectangular_cases()
    equation_cases()
    norm_cases()
    product_cases()
    status = report()
    if "--speed" in sys.argv:
        speed()
    sys.exit(status)
