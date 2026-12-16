"""torch.linalg, and the functions on matrices that torch has at its top, on the LAPACK of Apple's Accelerate.

PyTorch on a Mac calls the same library. Each function here calls the routine PyTorch's calls, in the
numbers' own precision, with the same arguments and with the matrices in the same order in memory (LAPACK
reads them column by column; what comes back is left that way, as PyTorch leaves it), so the answers are the
same to the last bit. The gradients are by the formulas PyTorch uses.

What comes from one factorisation belongs together, and so does its gradient: the tensors of one answer
have one place in the graph (`_several`), where the gradients of all of them arrive together.
"""
import builtins as _b
import collections as _collections
import ctypes as _ct
import functools as _functools
import math as _math

from . import _ops
from . import _tensor as _t
from ._ops import _dim, cat, matmul
from ._tensor import Tensor, _made, _np, _wrap, float32, float64, int32, int64, where

__all__ = [
    "LinAlgError", "cholesky", "cholesky_ex", "cond", "cross", "det", "diagonal", "eig", "eigh", "eigvals", "eigvalsh", "householder_product", "inv",
    "inv_ex", "ldl_factor", "ldl_factor_ex", "ldl_solve", "lstsq", "lu", "lu_factor", "lu_factor_ex", "lu_solve", "matmul", "matrix_exp", "matrix_norm",
    "matrix_power", "matrix_rank", "matrix_sqrth", "multi_dot", "norm", "pinv", "polar", "qr", "slogdet", "solve", "solve_ex", "solve_triangular", "svd",
    "svdvals", "tensorinv", "tensorsolve", "vander", "vecdot", "vector_norm",
]
_STATE, inf = _t._STATE, _math.inf


class LinAlgError(RuntimeError):
    """What a matrix cannot be: singular when it is to be inverted, not positive definite, and so on."""


# ---- calling LAPACK --------------------------------------------------------------------------------------

_accelerate = _ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
_LETTER = {"float32": "s", "float64": "d", "complex64": "c", "complex128": "z"}
_REAL = {"float32": "float32", "float64": "float64", "complex64": "float32", "complex128": "float64"}


def _room(shape, kind):
    """A new array that starts on 64 bytes, as PyTorch's do: Accelerate rounds differently for data that starts elsewhere."""
    kind, size = _np.dtype(kind), _math.prod(shape)
    spare = 64 // kind.itemsize
    a = _np.zeros(size + spare, kind)
    at = -_np._f_address(a) % 64 // kind.itemsize
    return a[at:at + size].reshape(shape)


def _columns(a, rows=None):
    """The matrices of `a` as LAPACK reads them, copied: [matrix][column][row], with `rows` rows if more are asked for."""
    m, n = a.shape[-2:]
    out = _room((_math.prod(a.shape[:-2]), n, _b.max(m, rows or m)), a.dtype)
    if a.size:
        out[:, :, :m] = a.swapaxes(-1, -2).reshape(-1, n, m)
    return out


def _matrices(x, ahead):
    """LAPACK's matrices as they stand in memory, seen row by row, with the dimensions `ahead` of them."""
    return x.reshape(tuple(ahead) + x.shape[1:]).swapaxes(-1, -2)


@_functools.lru_cache(maxsize=None)
def _routine(name):
    fn = _accelerate[name + "_"]
    fn.restype = None
    return fn


def _run(name, kind, count, *args):
    """Calls a routine of LAPACK or BLAS (named without the letter for the kind of number) for each of `count` matrices.

    An argument is a letter, a whole number or a float, an array with one part for each matrix, an array in a
    tuple (the same for all), or None. Returns what each call left in `info`."""
    real = kind.name in ("float32", "float64")
    name = {"orgqr": "ungqr", "ormqr": "unmqr", "syevd": "heevd"}.get(name, name) if not real else name
    call, info = _routine(_LETTER[kind.name] + name), _np.zeros(count, "int32")
    number = _ct.c_float if _REAL[kind.name] == "float32" else _ct.c_double
    given, steps, kept = [], [], []
    for a in args + ((info,) if name != "trsm" else ()):
        step = 0
        if a is None:
            at = None
        elif isinstance(a, (_np.ndarray, tuple)):
            at = _np._f_address(a[0] if isinstance(a, tuple) else a)
            step = 0 if isinstance(a, tuple) else a.nbytes // _b.max(count, 1)
        else:
            cell = _ct.c_char(a) if isinstance(a, bytes) else _ct.c_int32(a) if isinstance(a, int) else (number * 2)(a)
            kept.append(cell)
            at = _ct.addressof(cell)
        given.append(at)
        steps.append(step)
    for i in range(count):
        call(*[None if at is None else _ct.c_void_p(at + i * step) for at, step in zip(given, steps)])
    return info


def _work(answer):
    """The size of workspace a routine asks for: a float, which may have been rounded down."""
    v = _np.real(answer)[:1]
    return _b.max(1, _math.ceil(float(_np.nextafter(v, _np.asarray(inf, v.dtype))[0])))


def _working(name, kind, count, *args):
    """_run for a routine that takes a workspace and its size last: it is asked first how much it would like."""
    asked = _room((2,), kind)
    _run(name, kind, 1, *args, (asked,), -1)
    size = _work(asked)
    if name == "geqrf":
        size = _b.max(args[1], size)
    return _run(name, kind, count, *args, (_room((size,), kind),), size)


# ---- errors -----------------------------------------------------------------------------------------------

def _numbers(t, name, low=True):
    if t.dtype.category < 2:
        raise NotImplementedError(f"{name}: Expected a floating point or complex tensor as input. Got {_t._LONG[t.dtype.name]}")
    if t.dtype.name == "float16" and low:
        raise NotImplementedError(f"{name}: Low precision dtypes not supported. Got {_t._LONG[t.dtype.name]}")


def _matrix(t, name):
    if t.ndim < 2:
        raise RuntimeError(f"{name}: The input tensor A must have at least 2 dimensions.")


def _square(t, name):
    _matrix(t, name)
    if t.shape[-1] != t.shape[-2]:
        raise RuntimeError(f"{name}: A must be batches of square matrices, but they are {t.shape[-2]} by {t.shape[-1]} matrices")


_WRONG = (
    ("inv", "The diagonal element {i} is zero, the inversion could not be completed because the input matrix is singular."),
    ("solve", "The solver failed because the input matrix is singular."),
    ("cholesky", "The factorization could not be completed because the input is not positive-definite (the leading minor of order {i} is not positive-definite)."),
    ("svd", "The algorithm failed to converge because the input matrix is ill-conditioned or has too many repeated singular values (error code: {i})."),
    ("eig", "The algorithm failed to converge because the input matrix is ill-conditioned or has too many repeated eigenvalues (error code: {i})."),
)


def _check(info, name, single):
    """Raises PyTorch's error for the first matrix a routine failed on."""
    bad = _np.nonzero(info)[0].tolist() if info.size else ()
    if not bad:
        return
    i, where_ = int(info[bad[0]]), "" if single else f": (Batch element {bad[0]})"
    if i < 0:
        raise LinAlgError(f"{name}{where_}: The algorithm failed to converge because the input matrix contained non-finite values.")
    if "lu_factor" in name or "ldl" in name:
        raise RuntimeError(f"{name}{where_}: U[{i},{i}] is zero and using it on lu_solve would result in a division by zero. If you still want to perform "
                           "the factorization, consider calling linalg.lu(A, pivot) or linalg.lu_factor_ex(A, pivot)")
    raise LinAlgError(f"{name}{where_}: " + next(text for part, text in _WRONG if part in name).format(i=i))


def _wide(a, ahead):
    """a with the dimensions `ahead` of its matrices."""
    shape = tuple(ahead) + a.shape[-2:]
    return a if a.shape == shape else _np.broadcast_to(a, shape)


def _ahead(*shapes):
    try:
        return tuple(_np.broadcast_shapes(*shapes))
    except ValueError:
        raise RuntimeError("The size of the batches must match: " + " and ".join(str(list(s)) for s in shapes)) from None


# ---- several tensors from one factorisation ----------------------------------------------------------------

def _several(name, parents, arrays, back):
    """The arrays as tensors. `back(grads, outs)` gives the gradient of each parent from those of the results: for each
    array its gradient, None where it has none, and the result itself as a tensor with its history.

    In the graph they are one tensor, a row of all their numbers, from which each is cut."""
    if not _STATE["grad"] or not _b.any(p._wants for p in parents):
        return [_wrap(a) for a in arrays]
    kind = _np.result_type(*[a.dtype for a in arrays])
    laid = []                       # each: is it column by column, where it starts and stops, its shape in that order, is it real beside complex ones
    rows, at = [], 0
    for a in arrays:
        turned = a.ndim >= 2 and not _np._f_in_order(a) and _np._f_in_order(a.swapaxes(-1, -2))
        row = a.swapaxes(-1, -2) if turned else a
        laid.append((turned, at, at + a.size, tuple(row.shape), kind.kind == "c" != a.dtype.kind))
        rows.append(_np._ordered(row).reshape(-1).astype(kind))
        at += a.size
    total = at

    def cut(t, place):
        turned, start, stop, shape, real = place
        t = t[start:stop].reshape(shape)
        t = _t.real(t) if real else t
        return t.transpose(-1, -2) if turned else t

    def joint(g, o):
        grads = [cut(g, p) if p[2] > p[1] and _b.bool(_np.any(g._a[p[1]:p[2]] != 0)) else None for p in laid]
        if _b.all(x is None for x in grads):
            return [_ops.zeros_like(p) if p._wants else None for p in parents]
        return back(grads, [cut(o, p) for p in laid])
    whole = _made(_np.concatenate(rows), name, tuple(parents), joint, keep=True)

    def part(a, place):
        turned, start, stop, _, _ = place
        return _made(a, name, (whole,), lambda g: (_placed(g.transpose(-1, -2) if turned else g, start, stop, total, whole.dtype),))
    return [part(a, p) for a, p in zip(arrays, laid)]


def _placed(g, start, stop, total, kind):
    """A row of zeros with the numbers of g from `start` on."""
    row = g.reshape(-1)
    return cat([_ops.zeros(start, dtype=kind), row.to(kind), _ops.zeros(total - stop, dtype=kind)])


def _mH(t):
    t = t.transpose(-2, -1)
    return t.conj() if t.dtype.category == 3 else t


def _size(a):
    """How large each number of an array is."""
    return _np.hypot(_np.ascontiguousarray(a.real), _np.ascontiguousarray(a.imag)) if a.dtype.kind == "c" else _np.absolute(a)


def _laid_by_columns(t):
    """t, with each matrix column by column in memory: which way a product goes, and so how it rounds, depends on that."""
    return t.mT.contiguous().mT


def _eps(t):
    return float(_np.finfo(_np.dtype(_REAL[t._a.dtype.name])).eps)


def _given(result, out):
    if out is None:
        return result
    if isinstance(result, tuple):
        return type(result)(*[_t._replace(o, r) for o, r in zip(out, result)])
    return _t._replace(out, result)


def _kinds(name, *fields):
    return _collections.namedtuple(name, fields, module="torch.return_types")


# ---- LU, and what comes from it: solve, inv, det -------------------------------------------------------------

_LuFactor, _LuFactorEx, _Lu, _LuUnpack = (_kinds("linalg_lu_factor", "LU", "pivots"), _kinds("linalg_lu_factor_ex", "LU", "pivots", "info"),
                                          _kinds("linalg_lu", "P", "L", "U"), _kinds("lu_unpack", "P", "L", "U"))
_InvEx, _SolveEx, _Slogdet = _kinds("linalg_inv_ex", "inverse", "info"), _kinds("linalg_solve_ex", "result", "info"), _kinds("linalg_slogdet", "sign", "logabsdet")


def _getrf(a):
    """(the factors, the pivots, what went wrong) of the matrices of an array."""
    m, n = a.shape[-2:]
    x = _columns(a)
    pivots, info = _np.zeros((x.shape[0], _b.min(m, n)), "int32"), _np.zeros(x.shape[0], "int32")
    if x.size:
        info = _run("getrf", a.dtype, x.shape[0], m, n, x, m, pivots)
    return x, pivots, info


def _getrs(x, pivots, b, letter):
    """Solves with the factors `x`; b, columns, is changed into the answer. One set of factors may serve many."""
    count, rights, n = b.shape
    if not b.size:
        return
    if x.shape[0] == 1:
        x, pivots = (x,), (pivots,)
    _run("getrs", b.dtype, count, letter, n, rights, x, n, pivots, b, n)


def _solved(x, pivots, ahead, b, left, adjoint):
    """The array X for which A X = B (X A = B when not `left`), A given by its factors."""
    b = _wide(b, _ahead(ahead, b.shape[:-2]))
    shape = b.shape
    if not left:
        b, adjoint = b.swapaxes(-1, -2).conj(), not adjoint
    made = _columns(b)
    count = made.shape[0]
    if x.shape[0] not in (1, count):
        places = _np.broadcast_to(_np.arange(x.shape[0]).reshape(tuple(ahead)), shape[:-2]).reshape(-1)
        fits = _room((count,) + x.shape[1:], x.dtype)
        fits[:] = x[places]
        x, pivots = fits, _np.ascontiguousarray(pivots[places])
    _getrs(x, pivots, made, b"N" if not adjoint else b"C" if b.dtype.kind == "c" else b"T")
    made = made.reshape(shape[:-2] + made.shape[1:])
    return made.swapaxes(-1, -2) if left else made.conj() if made.dtype.kind == "c" else made


def lu_factor_ex(A, *, pivot=True, check_errors=False, out=None):
    _matrix(A, "torch.lu_factor")
    _numbers(A, "torch.linalg.lu_factor")
    if not pivot:
        raise RuntimeError("linalg.lu_factor: LU without pivoting is not implemented on the CPU")
    x, pivots, info = _getrf(A._a)
    if check_errors:
        _check(info, "torch.linalg.lu_factor_ex", A.ndim == 2)
    ahead, k = A._a.shape[:-2], pivots.shape[-1]
    places = _wrap(pivots.reshape(ahead + (k,)))

    def back(grads, outs):
        P, L, U = lu_unpack(outs[0], places)
        g = grads[0]
        return (_lu_back(g.narrow(-1, 0, k), g.narrow(-2, 0, k), P, L, U),)
    LU, = _several("LinalgLuFactorExBackward0", (A,), [_matrices(x, ahead)], back)
    return _given(_LuFactorEx(LU, places, _wrap(info.reshape(ahead))), out)


def lu_factor(A, *, pivot=True, out=None):
    LU, pivots, info = lu_factor_ex(A, pivot=pivot)
    _check(info._a.reshape(-1), "torch.linalg.lu_factor", A.ndim == 2)
    return _given(_LuFactor(LU, pivots), out)


def _permutation(pivots, m):
    """The matrices P for which A = P L U."""
    k = pivots.shape[-1]
    rows = []
    for swaps in pivots.reshape(-1, k).tolist():
        order = list(range(m))
        for i, j in enumerate(swaps):
            if not 0 < j <= m:
                raise RuntimeError("pivots passed to lu_unpack must be between 1 and LU.size(-2) inclusive.Did you properly pass the result of lu_factor?")
            order[i], order[j - 1] = order[j - 1], order[i]
        rows.append(order)
    return _np.array(rows, dtype="int64").reshape(tuple(pivots.shape[:-1]) + (m,))


def lu_unpack(LU_data, LU_pivots, unpack_data=True, unpack_pivots=True, *, out=None):
    _matrix(LU_data, "torch.lu_unpack")
    if unpack_pivots and LU_pivots.dtype is not int32:
        raise RuntimeError("torch.lu_unpack: LU_pivots is expected to be a contiguous tensor of torch.int32 dtype.\n"
                           "Note: this function is intended to be used with the output produced by torch.linalg.lu_factor")
    m, n = LU_data.shape[-2:]
    k, P = _b.min(m, n), _ops.zeros(0, dtype=LU_data.dtype)
    if unpack_pivots:
        if tuple(LU_pivots.shape) != tuple(LU_data.shape[:-2]) + (k,):
            raise ValueError(f"Expected LU_pivots to have shape {list(LU_data.shape[:-2]) + [k]} but got {list(LU_pivots.shape)} instead.")
        order = _permutation(LU_pivots._a, m)
        P = _ops.zeros(tuple(LU_data.shape[:-2]) + (m, m), dtype=LU_data.dtype)
        if P.numel():
            P.scatter_(-2, _wrap(order[..., None, :]), 1.0)
    if not unpack_data:
        none = _ops.zeros(0, dtype=LU_data.dtype)
        return _given(_LuUnpack(P, none, none.clone()), out)
    low = LU_data if m >= n else LU_data.narrow(-1, 0, m)
    high = LU_data if m <= n else LU_data.narrow(-2, 0, n)
    L = low.tril(-1) + _ops.eye(m, k, dtype=LU_data.dtype)
    return _given(_LuUnpack(P, L, high.triu()), out)


def lu(A, *, pivot=True, out=None):
    _matrix(A, "linalg.lu")
    _numbers(A, "linalg.lu")
    if not pivot:
        raise RuntimeError("linalg.lu_factor: LU without pivoting is not implemented on the CPU")
    x, pivots, _ = _getrf(A._a)
    ahead = A._a.shape[:-2]
    with _t.no_grad():
        P, L, U = lu_unpack(_wrap(_matrices(x, ahead)), _wrap(pivots.reshape(ahead + (pivots.shape[-1],))))
    L, U = _several("LinalgLuBackward0", (A,), [L._a, U._a], lambda g, o: (_lu_back(g[0], g[1], P, o[0], o[1]),))
    return _given(_Lu(P, L, U), out)


def _lu_back(gL, gU, P, L, U):
    """The gradient of a matrix from those of its factors."""
    m, n = L.shape[-2], U.shape[-1]
    k = _b.min(m, n)
    if m == n:
        g = None if gL is None else matmul(_mH(L), gL).tril(-1)
        if gU is not None:
            high = matmul(gU, _mH(U)).triu()
            g = high if g is None else g + high
        g = solve_triangular(_mH(U), g, upper=False, left=False)
        g = solve_triangular(_mH(L), g, upper=True, unitriangular=True)
    elif m < n:
        g = None if gL is None else matmul(_mH(L), gL)
        if gU is not None:
            high = matmul(gU.triu(), _mH(U))
            g = -high if g is None else g - high
        g = solve_triangular(_mH(U.narrow(-1, 0, k)), g.tril(-1), upper=False, left=False)
        if gU is not None:
            g = cat([g + gU.narrow(-1, 0, k).triu(), gU.narrow(-1, k, n - k)], -1)
        g = solve_triangular(_mH(L), g, upper=True, unitriangular=True)
        if gU is None:
            g = cat([g, _ops.zeros_like(U.narrow(-1, k, n - k))], -1)
    else:
        g = None if gU is None else matmul(gU, _mH(U))
        if gL is not None:
            low = matmul(_mH(L), gL.tril(-1))
            g = -low if g is None else g - low
        g = solve_triangular(_mH(L.narrow(-2, 0, k)), g.triu(), upper=True, unitriangular=True)
        if gL is not None:
            g = cat([g + gL.narrow(-2, 0, k).tril(-1), gL.narrow(-2, k, m - k)], -2)
        g = solve_triangular(_mH(U), g, upper=False, left=False)
        if gL is None:
            g = cat([g, _ops.zeros_like(L.narrow(-2, k, m - k))], -2)
    return matmul(P, g)


def lu_solve(LU, pivots, B, *, left=True, adjoint=False, out=None):
    _numbers(LU, "torch.linalg.lu_solve")
    if LU.dtype is not B.dtype:
        raise RuntimeError(f"linalg.lu_solve: Expected LU and B to have the same dtype, but found LU of type {_t._LONG[LU.dtype.name]} and B of type {_t._LONG[B.dtype.name]} instead")
    if pivots.dtype is not int32:
        raise RuntimeError("linalg.lu_solve: pivots should be a Tensor of scalar type torch.int32")
    _square(LU, "torch.linalg.lu_solve")
    _goes(LU, B, left, "linalg.lu_solve")
    if tuple(LU.shape[:-1]) != tuple(pivots.shape):
        raise RuntimeError(f"linalg.lu_solve: Expected LU.shape[:-1] and pivots.shape to be the same, but got pivots with shape {list(pivots.shape)} instead")
    n = LU.shape[-1]
    if pivots._a.size and not (_b.bool((pivots._a > 0).all()) and _b.bool((pivots._a <= n).all())):
        raise RuntimeError("Pivots given to lu_solve must all be greater or equal to 1. Did you properly pass the result of lu_factor?")
    made = _solved(_columns(LU._a), _np.ascontiguousarray(pivots._a.reshape(-1, n)), LU._a.shape[:-2], B._a, left, adjoint)

    def back(g, X):
        gLU = None
        if LU._wants:
            P, L, U = lu_unpack(LU, pivots)
            if left != adjoint:
                R = solve_triangular(_mH(U), matmul(-(g if left else _mH(g)), _mH(X) if left else X), upper=False)
                low = solve_triangular(_mH(L), matmul(R, _mH(U)), upper=True, unitriangular=True).tril(-1)
                gLU = low + R.triu()
            else:
                R = matmul(matmul(matmul(-P.mT, X if left else _mH(X)), _mH(g) if left else g), P)
                R = solve_triangular(_mH(L), R, upper=True, left=False, unitriangular=True)
                gLU = R.tril(-1) + solve_triangular(_mH(U), matmul(_mH(L), R), upper=False, left=False).triu()
            gLU = _t._reduce_to(gLU, LU.shape)
        return gLU, _t._reduce_to(lu_solve(LU, pivots, g, left=left, adjoint=not adjoint), B.shape) if B._wants else None
    return _given(_made(made, "LinalgLuSolveBackward0", (LU, B), back, (LU,), keep=True), out)


def _goes(A, B, left, name):
    """Do the shapes of A X = B (X A = B) go together?"""
    _square(A, name)
    _matrix(B, name)
    if (A.shape[-2] != B.shape[-2]) if left else (A.shape[-1] != B.shape[-1]):
        raise RuntimeError(f"{name}: Incompatible shapes of A and B for the equation {'AX = B' if left else 'XA = B'} "
                           f"({A.shape[-2]}x{A.shape[-1]} and {B.shape[-2]}x{B.shape[-1]})")


def _is_row(A, B):
    """Is B a vector for each matrix of A, and not a matrix?"""
    return B.ndim == 1 or A.ndim - 1 == B.ndim and tuple(B.shape) == tuple(A.shape[:-1])


def _solve(A, B, left):
    _numbers(A, "linalg.solve")
    if A.dtype is not B.dtype:
        raise RuntimeError(f"linalg.solve: Expected A and B to have the same dtype, but found A of type {_t._LONG[A.dtype.name]} and B of type {_t._LONG[B.dtype.name]} instead")
    row = _is_row(A, B)
    b = B._a[..., None] if row else B._a
    _goes(A, _wrap(b), left or row, "linalg.solve")
    if row and not left:
        raise RuntimeError("linalg.solve: Vector broadcasting of the left hand side is not supported for left=False. In this case linalg.solve is equivalent to B / A.squeeze(-1)")
    x, pivots, info = _getrf(A._a)
    ahead = A._a.shape[:-2]
    made = _solved(x, pivots, ahead, b, left, False)
    made = made[..., 0] if row else made

    def back(g, X):
        g, X = (t.unsqueeze(-1) if row else t for t in (g, X))
        if _STATE["grad"]:
            gB = solve(_mH(A), g, left=left)
        else:
            gB = _wrap(_solved(x, pivots, ahead, g._a, left, True))
        gA = None
        if A._wants:
            gA = _t._reduce_to(matmul(-gB, _mH(X)) if left else matmul(-_mH(X), gB), A.shape)
        return gA, _t._reduce_to(gB.squeeze(-1) if row else gB, B.shape) if B._wants else None
    return _made(made, "LinalgSolveExBackward0", (A, B), back, (A,), keep=True), info


def solve_ex(A, B, *, left=True, check_errors=False, out=None):
    made, info = _solve(A, B, left)
    if check_errors:
        _check(info, "torch.linalg.solve_ex", A.ndim == 2)
    return _given(_SolveEx(made, _wrap(info.reshape(A._a.shape[:-2]))), out)


def solve(A, B, *, left=True, out=None):
    made, info = _solve(A, B, left)
    _check(info, "torch.linalg.solve", A.ndim == 2)
    return _given(made, out)


def _inverse(A):
    _square(A, "linalg.inv")
    _numbers(A, "linalg.inv")
    x, pivots, info = _getrf(A._a)
    n = A.shape[-1]
    made = _solved(x, pivots, A._a.shape[:-2], _np.broadcast_to(_np.eye(n, dtype=A._a.dtype), A._a.shape), True, False)
    return _made(made, "LinalgInvExBackward0", (A,), lambda g, o: (-matmul(_mH(o), matmul(g, _mH(o))),), keep=True), info


def inv_ex(A, *, check_errors=False, out=None):
    made, info = _inverse(A)
    if check_errors:
        _check(info, "linalg.inv_ex", A.ndim == 2)
    return _given(_InvEx(made, _wrap(info.reshape(A._a.shape[:-2]))), out)


def inv(A, *, out=None):
    made, info = _inverse(A)
    _check(info, "linalg.inv", A.ndim == 2)
    return _given(made, out)


def _factored(A):
    """The factors of A for its determinant: those of A turned, when A is real and its numbers lie in row order."""
    turned = A.dtype.category == 2 and _np._f_in_order(A._a)
    x, pivots, _ = _getrf(A._a.swapaxes(-1, -2) if turned else A._a)
    n, ahead = A.shape[-1], A._a.shape[:-2]
    swaps = (pivots != _np.arange(1, n + 1)).sum(-1) % 2 * -2 + 1
    return x, pivots, turned, _matrices(x, ahead), swaps.reshape(ahead)


def _diagonal(d):
    """Matrices with the rows of d on their diagonals."""
    return _ops.diag_embed(d)


def det(A, *, out=None):
    _square(A, "linalg.det")
    _numbers(A, "linalg.det")
    x, pivots, turned, LU, swaps = _factored(A)
    n, ahead = A.shape[-1], A._a.shape[:-2]
    line = _np._ordered(_wrap(LU).diagonal(0, -2, -1)._a)
    made = _np.asarray(swaps * _np.asarray(_np.prod(line, axis=-1)), A._a.dtype)

    def back(g, o):
        if not A.numel():
            return (_ops.zeros_like(A),)
        if n == 1:
            return (g.unsqueeze(-1).unsqueeze(-1).expand(A.shape),)
        d = _diagonal((g * (o.conj() if o.dtype.category == 3 else o)).unsqueeze(-1).expand(tuple(ahead) + (n,)))
        if not _STATE["grad"]:
            safe = x.copy()
            at = _np.arange(n)
            on = safe[:, at, at]
            safe[:, at, at] = _np.where(on == 0, _np.asarray(_eps(A), x.dtype), on)
            return (_wrap(_solved(safe, pivots, ahead, d._a, True, not turned)),)
        flat, gs, ds = A.reshape(-1, n, n), g.reshape(-1), d.reshape(-1, n, n)
        low = (o.abs() < 100.0 * _eps(A)).reshape(-1).tolist()
        return (_ops.stack([_singular_back(m, gi) if flag else solve(_mH(m), di) for m, gi, di, flag in zip(flat, gs, ds, low)]).reshape(A.shape),)
    return _given(_made(made, "LinalgDetBackward0", (A,), back, (A,), keep=True), out)


def _singular_back(A, g):
    """The gradient of the determinant of a matrix that has none to speak of, from its singular values."""
    U, S, Vh = svd(A)
    a = (det(U) * det(Vh)) * g if A.dtype.category < 3 else (det(U) * det(Vh)).conj() * g
    return matmul(U * (a.unsqueeze(-1) * _ops._others(S, 0)).unsqueeze(-2), Vh)


def slogdet(A, *, out=None):
    _square(A, "linalg.slogdet")
    _numbers(A, "linalg.slogdet")
    x, pivots, turned, LU, swaps = _factored(A)
    n, ahead, wide = A.shape[-1], A._a.shape[:-2], A.dtype.category == 3
    line = _wrap(_np._ordered(_wrap(LU).diagonal(0, -2, -1)._a))
    size = _wrap(_np.asarray(_size(line._a)))
    signs = where(size == 0, 0.0, line / where(size == 0, 1.0, size)) if wide else line.sign()
    sign = _np.asarray(_np.asarray(_np.prod(signs._a, axis=-1)) * swaps, A._a.dtype)
    log = size.log().sum(-1)._a

    def back(grads, outs):
        gs, g = grads
        if wide:
            turn = None if gs is None else _t.mul(_ops.complex(_ops.zeros_like(outs[1]), (gs.conj() * outs[0]).imag), -1)
            g = turn if g is None else g.to(A.dtype) if turn is None else g.to(A.dtype) + turn
        if g is None:
            return (_ops.zeros_like(A),)
        d = _diagonal(g.unsqueeze(-1).expand(tuple(ahead) + (n,)))
        return (solve(_mH(A), d) if _STATE["grad"] else _wrap(_solved(x, pivots, ahead, d._a, True, not turned)),)
    return _given(_Slogdet(*_several("LinalgSlogdetBackward0", (A,), [sign, log], back)), out)


def logdet(A):
    _square(A, "logdet")
    sign, log = slogdet(A)
    return sign.log() + log if A.dtype.category == 3 else where(sign == -1.0, _math.nan, log)


# ---- triangular systems ----------------------------------------------------------------------------------------

def solve_triangular(A, B, *, upper, left=True, unitriangular=False, out=None):
    """X for which A X = B (X A = B), reading only the upper or the lower triangle of A."""
    _goes(A, B, left, "linalg.solve_triangular")
    if A.dtype is not B.dtype:
        raise RuntimeError(f"linalg.solve_triangular: Expected A and B to have the same dtype, but found A of type {A.dtype} and B of type {B.dtype} instead")
    ahead = _ahead(A._a.shape[:-2], B._a.shape[:-2])
    x = _columns(_wide(B._a, ahead))
    if x.size:
        count, n, m = x.shape
        a, size = _wide(A._a, ahead), A._a.shape[-1]
        by_rows = a is A._a and _np._f_in_order(a)          # (as PyTorch does, A is read as it lies)
        if by_rows:
            laid = _room((count, size, size), a.dtype)
            laid[:] = a.reshape(-1, size, size)
        else:
            laid = _columns(a)
        _run("trsm", a.dtype, count, b"L" if left else b"R", b"U" if upper != by_rows else b"L", b"T" if by_rows else b"N", b"U" if unitriangular else b"N",
             m, n, 1.0, laid, size, x, m)

    def back(g, X):
        gB = solve_triangular(_mH(A), g, upper=not upper, left=left, unitriangular=unitriangular)
        gA = None
        if A._wants:
            gA = matmul(-gB, _mH(X)) if left else matmul(-_mH(X), gB)
            gA = _t._reduce_to(gA.triu(int(unitriangular)) if upper else gA.tril(-int(unitriangular)), A.shape)
        return gA, _t._reduce_to(gB, B.shape) if B._wants else None
    return _given(_made(_matrices(x, ahead), "LinalgSolveTriangularBackward0", (A, B), back, (A,), keep=True), out)


_TriangularSolve = _kinds("triangular_solve", "solution", "cloned_coefficient")


def triangular_solve(b, A, upper=True, transpose=False, unitriangular=False, *, out=None):
    _matrix(b, "torch.triangular_solve")
    _matrix(A, "torch.triangular_solve")
    _goes(A, b, True, "triangular_solve")
    ahead = _ahead(A._a.shape[:-2], b._a.shape[:-2])
    wide = _ops.expand(A, ahead + tuple(A._a.shape[-2:]))
    x, laid = _columns(_wide(b._a, ahead)), _columns(wide._a)
    if x.size:
        count, n, m = x.shape
        _run("trsm", x.dtype, count, b"L", b"U" if upper else b"L", b"T" if transpose else b"N", b"U" if unitriangular else b"N", m, n, 1.0, laid, m, x, m)

    def back(g, X):
        conj = (lambda t: t.conj()) if A.dtype.category == 3 else (lambda t: t)
        gb = triangular_solve(g, conj(A), upper, not transpose, unitriangular).solution
        gA = matmul(-conj(X), gb.mT) if transpose else matmul(-gb, _mH(X))
        gA = gA.triu(int(unitriangular)) if upper else gA.tril(-int(unitriangular))
        return _t._reduce_to(gb, b.shape), _t._reduce_to(gA, A.shape)
    return _given(_TriangularSolve(_made(_matrices(x, ahead), "TriangularSolveBackward0", (b, A), back, (A,), keep=True), wide.clone()), out)


# ---- Cholesky's factorisation ----------------------------------------------------------------------------------------

_CholeskyEx = _kinds("linalg_cholesky_ex", "L", "info")


def _cholesky(A, upper):
    _square(A, "linalg.cholesky")
    _numbers(A, "linalg.cholesky")
    n, ahead = A.shape[-1], A._a.shape[:-2]
    with _t.no_grad():
        half = _wrap(A._a).triu() if upper else _wrap(A._a).tril()
    x = _columns(half._a)
    info = _run("potrf", x.dtype, x.shape[0], b"U" if upper else b"L", n, x, n) if x.size else _np.zeros(x.shape[0], "int32")
    with _t.no_grad():
        made = _wrap(x)                     # (its columns are rows here)
        made = (made.tril() if upper else made.triu())._a

    def back(g, L):
        L, g = (_mH(L), _mH(g)) if upper else (L, g)
        g = matmul(_mH(L), g).tril()
        g = 0.5 * (g + _mH(g.tril(-1)))
        g = solve_triangular(_mH(L), g, upper=True)
        return (solve_triangular(L, g, upper=False, left=False),)
    return _made(_matrices(made, ahead), "LinalgCholeskyExBackward0", (A,), back, keep=True), info


def cholesky_ex(A, *, upper=False, check_errors=False, out=None):
    made, info = _cholesky(A, upper)
    if check_errors:
        _check(info, "linalg.cholesky_ex", A.ndim == 2)
    return _given(_CholeskyEx(made, _wrap(info.reshape(A._a.shape[:-2]))), out)


def cholesky(A, *, upper=False, out=None):
    made, info = _cholesky(A, upper)
    _check(info, "linalg.cholesky", A.ndim == 2)
    return _given(made, out)


def cholesky_inverse(input, upper=False, *, out=None):
    """The inverse of the matrix whose Cholesky factor `input` is."""
    _square(input, "cholesky_inverse")
    n, ahead = input.shape[-1], input._a.shape[:-2]
    x = _columns(input._a)
    if x.size:
        _check(_run("potri", x.dtype, x.shape[0], b"U" if upper else b"L", n, x, n), "cholesky_inverse", input.ndim == 2)
        with _t.no_grad():
            half = _wrap(x)
            x = (half.tril() + _mH(half.tril(-1)) if upper else half.triu() + _mH(half.triu(1)))._a

    def back(g, o):
        both = g + _mH(g)
        both = matmul(o, matmul(both, o))
        return (-matmul(input, both) if upper else -matmul(both, input),)
    return _given(_made(_matrices(x, ahead), "CholeskyInverseBackward0", (input,), back, (input,), keep=True), out)


def cholesky_solve(B, L, upper=False, *, out=None):
    """X for which A X = B, L being the Cholesky factor of A."""
    _matrix(B, "cholesky_solve: b")
    _matrix(L, "cholesky_solve: u")
    _goes(L, B, True, "cholesky_solve")
    ahead = _ahead(L._a.shape[:-2], B._a.shape[:-2])
    x, a = (_columns(_wide(t._a, ahead)) for t in (B, L))
    if x.size:
        count, n, m = x.shape
        _run("potrs", x.dtype, count, b"U" if upper else b"L", m, n, a, m, x, m)

    def back(g, X):
        gB = cholesky_solve(g, L, upper)
        gL = None
        if L._wants:
            both = matmul(gB, _mH(X))
            both = both + _mH(both)
            gL = _t._reduce_to(-matmul(L, both) if upper else -matmul(both, L), L.shape)
        return _t._reduce_to(gB, B.shape) if B._wants else None, gL
    return _given(_made(_matrices(x, ahead), "CholeskySolveBackward0", (B, L), back, (L,), keep=True), out)


# ---- QR, and products of reflections -------------------------------------------------------------------------------------

_Qr, _Geqrf = _kinds("linalg_qr", "Q", "R"), _kinds("geqrf", "a", "tau")


def _geqrf(x, m):
    """(tau): the reflections that make the columns x triangular; x is changed into them."""
    count, n = x.shape[:2]
    tau = _room((count, _b.min(m, n)), x.dtype)
    if x.size:
        _working("geqrf", x.dtype, count, m, n, x, m, tau)
    return tau


def geqrf(input, *, out=None):
    _matrix(input, "torch.geqrf")
    _numbers(input, "torch.geqrf")
    x, ahead = _columns(input._a), input._a.shape[:-2]
    tau = _geqrf(x, input.shape[-2])

    def back(*_):
        raise RuntimeError("derivative for geqrf is not implemented")
    return _given(_Geqrf(*_several("GeqrfBackward0", (input,), [_matrices(x, ahead), tau.reshape(ahead + (tau.shape[-1],))], back)), out)


def qr(A, mode="reduced", *, out=None):
    _matrix(A, "linalg.qr")
    _numbers(A, "linalg.qr")
    if mode not in ("reduced", "complete", "r"):
        raise RuntimeError(f"qr received unrecognized mode '{mode}' but expected one of 'reduced' (default), 'r', or 'complete'")
    m, n = A.shape[-2:]
    k, ahead = _b.min(m, n), A._a.shape[:-2]
    x = _columns(A._a)
    count = x.shape[0]
    tau = _geqrf(x, m)
    down = k if mode != "complete" else m
    with _t.no_grad():
        R = _room((count, n, down), x.dtype)
        R[:] = _wrap(x[:, :, :down]).tril()._a
    if mode == "r":
        def refuse(*_):
            raise RuntimeError("The derivative of linalg.qr depends on Q, which is not computed when mode='r'. Please use linalg.qr(A, mode='reduced') "
                               "if you are going to differentiate through linalg.qr.")
        R, = _several("LinalgQrBackward0", (A,), [_matrices(R, ahead)], refuse)
        return _given(_Qr(_ops.zeros(0, dtype=A.dtype), R), out)
    Q = _room((count, down, m), x.dtype)
    Q[:, :_b.min(n, down)] = x[:, :_b.min(n, down)]
    if Q.size:
        if k:
            _working("orgqr", x.dtype, count, m, down, k, Q, m, tau)
        else:
            Q[:] = _np.eye(m, dtype=x.dtype)

    def back(grads, outs):
        (gQ, gR), (Q, R) = grads, outs
        if mode == "complete" and m > n:
            raise RuntimeError("The QR decomposition is not differentiable when mode='complete' and nrows > ncols.")
        g = None if gR is None else matmul(gR, _mH(R))
        if gQ is not None:
            turn = matmul(_mH(Q), gQ)
            g = -turn if g is None else g - turn
        if m >= n:
            g = g.triu()
            g = matmul(Q, _halved(g + _mH(g), True))
            g = g if gQ is None else g + gQ
            return (solve_triangular(_mH(R), g, upper=False, left=False),)
        g = matmul(Q, _halved((-g - _mH(-g)).tril(), False))
        g = solve_triangular(_mH(R.narrow(-1, 0, m)), g, upper=False, left=False)
        g = cat([g, _ops.zeros(tuple(g.shape[:-1]) + (n - m,), dtype=g.dtype)], -1)
        return (g if gR is None else g + matmul(Q, gR),)
    return _given(_Qr(*_several("LinalgQrBackward0", (A,), [_matrices(Q, ahead), _matrices(R, ahead)], back)), out)


def _halved(g, real):
    """g with half of the real (or else the imaginary) part of its diagonal."""
    if g.dtype.category < 3 and not real:
        return g
    line = g.diagonal(0, -2, -1)
    part = line if g.dtype.category < 3 else _ops.complex(_t.real(line), _ops.zeros_like(_t.real(line))) if real else _ops.complex(_ops.zeros_like(_t.real(line)), line.imag)
    return g - _diagonal(part * 0.5)


def _reflections(input, tau, name):
    _matrix(input, name)
    if input.ndim - tau.ndim != 1:
        raise RuntimeError(f"{name}: Expected tau to have one dimension less than input, but got tau.ndim equal to {tau.ndim} and input.ndim is equal to {input.ndim}")
    if tuple(tau.shape[:-1]) != tuple(input.shape[:-2]):
        raise RuntimeError(f"{name}: Expected batch dimensions of tau to be equal to input.shape[:-2], but got {list(tau.shape[:-1])}")
    if tau.dtype is not input.dtype:
        raise RuntimeError(f"{name}: tau dtype {tau.dtype} does not match input dtype {input.dtype}")


def _taus(tau, count):
    out = _room((count, tau.shape[-1]), tau._a.dtype)
    out[:] = tau._a.reshape(count, -1) if out.size else 0
    return out


def householder_product(input, tau, *, out=None):
    """The matrix that the reflections of geqrf make one after the other."""
    name = "torch.linalg.householder_product"
    _matrix(input, name)
    m, n = input.shape[-2:]
    if m < n:
        raise RuntimeError(f"{name}: input.shape[-2] must be greater than or equal to input.shape[-1]")
    if tau.ndim and n < tau.shape[-1]:
        raise RuntimeError(f"{name}: input.shape[-1] must be greater than or equal to tau.shape[-1]")
    _reflections(input, tau, name)
    x, ahead = _columns(input._a), input._a.shape[:-2]
    if x.size:
        _working("orgqr", x.dtype, x.shape[0], m, n, tau.shape[-1], x, m, _taus(tau, x.shape[0]))
    return _given(_made(_matrices(x, ahead), "LinalgHouseholderProductBackward0", (input, tau), lambda g, o: _reflections_back(g, o, input, tau, False),
                        (input, tau), keep=True), out)


def _reflect(K, at, v, t, left):
    """K after the reflection I - t v v^H on its rows (its columns) from `at` on."""
    dim = -2 if left else -1
    n = K.shape[dim]
    part, v = K.narrow(dim, at, n - at), v.narrow(-2, at, n - at)
    part = part - matmul(t.unsqueeze(-1) * v, matmul(_mH(v), part)) if left else part - matmul(matmul(part, t.unsqueeze(-1) * v), _mH(v))
    return cat([K.narrow(dim, 0, at), part], dim) if at else part


def _reflections_back(g, result, input, tau, backwards):
    """The gradients of the reflections and their sizes; `backwards` when they were applied from the last to the first."""
    if not input.numel() or not tau.numel():
        return _ops.zeros_like(input), _ops.zeros_like(tau)
    m, k = input.shape[-2], tau.shape[-1]
    low = input.tril(-1) + _ops.eye(m, input.shape[-1], dtype=input.dtype)
    first = low.narrow(-1, 0, k)
    sigma = tau / (tau * _t.real(first * first.conj()).sum(-2) - 1.0 if input.dtype.category == 3 else tau * (first * first).sum(-2) - 1.0)
    order = list(range(k))[::-1] if backwards else list(range(k))
    v, t, s = ([x.narrow(-1, i, 1) for i in range(k)] for x in (low, tau, sigma))
    conj = (lambda x: x.conj()) if input.dtype.category == 3 else (lambda x: x)
    K = _reflect(matmul(result, _mH(g)), order[0], v[order[0]], s[order[0]], not backwards)
    gv, gt = [None] * k, [None] * k
    for at, i in enumerate(order):
        vi = v[i].narrow(-2, i, m - i)
        vK, Kv = matmul(_mH(vi), K.narrow(-2, i, m - i)), matmul(K.narrow(-1, i, m - i), vi)
        size = t[i].unsqueeze(-1)
        gv[i] = (conj(-size * vK).squeeze(-2) - (size * Kv).squeeze(-1)).unsqueeze(-1)
        gt[i] = -conj(matmul(vK.narrow(-1, i, m - i), vi)).squeeze(-1)
        if at + 1 < k:
            j = order[at + 1]
            K = _reflect(K, j, v[j], s[j], not backwards)
            K = _reflect(K, i, v[i], t[i], backwards)
    if k < input.shape[-1]:
        gv.append(_ops.zeros_like(input.narrow(-1, k, input.shape[-1] - k)))
    return cat(gv, -1).tril(-1), cat(gt, -1)


def ormqr(input, tau, other, left=True, transpose=False, *, out=None):
    """The product of the reflections of geqrf and another matrix."""
    _reflections(input, tau, "torch.ormqr")
    _matrix(other, "torch.ormqr")
    side = other.shape[-2 if left else -1]
    if side != input.shape[-2]:
        raise RuntimeError(f"torch.ormqr: other.shape[{-2 if left else -1}] must be equal to input.shape[-2]")
    if _b.min(side, input.shape[-1]) != tau.shape[-1]:
        raise RuntimeError(f"torch.ormqr: tau.shape[-1] must be equal to min(other.shape[{-2 if left else -1}], input.shape[-1])")
    if tuple(other.shape[:-2]) != tuple(input.shape[:-2]):
        raise RuntimeError(f"torch.ormqr: Expected batch dimensions of other to be equal to input.shape[:-2], but got {list(other.shape[:-2])}")
    (m, n), ahead = other.shape[-2:], other._a.shape[:-2]
    x, a = _columns(other._a), _columns(input._a)
    if x.size and a.size:
        letter = b"N" if not transpose else b"C" if input.dtype.category == 3 else b"T"
        _working("ormqr", x.dtype, x.shape[0], b"L" if left else b"R", letter, m, n, tau.shape[-1], a, side, _taus(tau, x.shape[0]), x, m)

    def back(g, o):
        gi = gt = None
        if input._wants or tau._wants:
            if left != transpose:
                gi, gt = _reflections_back(_mH(g) if transpose else g, _mH(o) if transpose else o, input, tau, False)
            else:
                gi, gt = _reflections_back(o if transpose else _mH(o), g if transpose else _mH(g), input, tau, True)
        return gi, gt, ormqr(input, tau, g, left, not transpose) if other._wants else None
    return _given(_made(_matrices(x, ahead), "OrmqrBackward0", (input, tau, other), back, (input, tau), keep=True), out)


# ---- eigenvalues ---------------------------------------------------------------------------------------------------------------

_Eig, _Eigh = _kinds("linalg_eig", "eigenvalues", "eigenvectors"), _kinds("linalg_eigh", "eigenvalues", "eigenvectors")


def _geev(A, vectors):
    _square(A, "linalg.eig")
    _numbers(A, "linalg.eig")
    if A.numel() and not _b.bool(_np.isfinite(A._a).all()):
        raise RuntimeError("torch.linalg.eig: input tensor should not contain infs or NaNs.")
    n, ahead = A.shape[-1], A._a.shape[:-2]
    x = _columns(A._a)
    count, kind = x.shape[0], x.dtype
    real = A.dtype.category == 2
    V = _room((count, n, n), kind) if vectors else None
    tail = (b"N", b"V" if vectors else b"N", n, x, n)
    if real:
        w = _room((count, 2, n), kind)
        if x.size:
            # the real parts of a matrix's eigenvalues, then the imaginary ones
            asked = _room((2,), kind)
            _geev_real(kind, 1, tail, w, n, V, asked, -1)
            size = _work(asked)
            info = _geev_real(kind, count, tail, w, n, V, _room((size,), kind), size)
        values = _np.zeros((count, n), A.dtype.to_complex().np)
        values.real[...], values.imag[...] = w[:, 0], w[:, 1]
        if vectors:
            V = _pairs(V, w[:, 1], values.dtype)
    else:
        values = _room((count, n), kind)
        if x.size:
            rest = (_room((2 * n,), _REAL[kind.name]),)
            asked = _room((2,), kind)
            args = tail + (values, None, 1, V, n if vectors else 1)
            _run("geev", kind, 1, *args, (asked,), -1, rest)
            size = _work(asked)
            info = _run("geev", kind, count, *args, (_room((size,), kind),), size, rest)
    if x.size:
        _check(info, "linalg.eig", A.ndim == 2)
    return values.reshape(ahead + (n,)), None if V is None else _matrices(V, ahead)


def _geev_real(kind, count, tail, w, n, V, work, size):
    info = _np.zeros(count, "int32")
    for i in range(count):
        one = tuple(a[i:i + 1] if isinstance(a, _np.ndarray) else a for a in tail)
        info[i] = int(_run("geev", kind, 1, *one, w[i, 0], w[i, 1], None, 1, None if V is None else V[i:i + 1], n if V is not None else 1, (work,), size)[0])
    return info


def _pairs(V, imag, kind):
    """LAPACK's eigenvectors of real matrices as complex numbers: of two conjugate ones it leaves the real and the imaginary part."""
    out = _np.zeros(V.shape, kind)
    for i, parts in enumerate(imag.tolist()):
        j = 0
        while j < len(parts):
            if parts[j] == 0:
                out.real[i, j] = V[i, j]
                j += 1
            else:
                out.real[i, j], out.imag[i, j] = V[i, j], V[i, j + 1]
                out.real[i, j + 1], out.imag[i, j + 1] = V[i, j], -V[i, j + 1]
                j += 2
    return out


def eig(A, *, out=None):
    w, V = _geev(A, True)
    wide = A.dtype.category == 3

    def back(grads, outs):
        g = _eig_back(grads, outs, False)
        return (g if wide else _t.real(g),)
    return _given(_Eig(*_several("LinalgEigBackward0", (A,), [w, V], back)), out)


def eigvals(A, *, out=None):
    if A._wants and _STATE["grad"]:
        return _given(eig(A).eigenvalues, out)
    return _given(_wrap(_geev(A, False)[0]), out)


def _eig_back(grads, outs, hermitian):
    (gL, gV), (L, V) = grads, outs
    Vh = _mH(V)
    if gV is None:
        return matmul(V * gL.unsqueeze(-2), Vh) if hermitian else solve(Vh, gL.unsqueeze(-1) * Vh)
    turn = matmul(Vh, gV)
    line = turn.diagonal(0, -2, -1)
    if V.dtype.category == 3 and not _ops.allclose(line.imag, _ops.zeros_like(line.imag), rtol=1e-2, atol=1e-2):
        raise RuntimeError(f"{'linalg_eigh_backward' if hermitian else 'linalg_eig_backward'}: The eigenvectors in the complex case are specified up to multiplication by "
                           "e^{i phi}. The specified loss function depends on this quantity, so it is ill-defined.")
    if hermitian:
        turn = 0.5 * (turn - _mH(turn))
    else:
        turn = turn - matmul(Vh, V * _t.real(line).unsqueeze(-2))
    L = L.conj() if L.dtype.category == 3 else L
    one = _ops.eye(L.shape[-1], dtype=L.dtype)
    g = turn / (L.unsqueeze(-2) - L.unsqueeze(-1) + one)
    if gL is not None:
        g = _ops.where(_ops.eye(L.shape[-1], dtype=_t.bool_), _diagonal(gL.to(g.dtype)), g)
    return matmul(V, matmul(g, Vh)) if hermitian else solve(Vh, matmul(g, Vh))


def _syevd(A, UPLO, vectors):
    _square(A, "linalg.eigh")
    if len(UPLO) != 1 or UPLO.upper() not in ("U", "L"):
        raise RuntimeError(f"Expected UPLO argument to be 'L' or 'U', but got {UPLO}")
    _numbers(A, "linalg.eigh")
    n, ahead = A.shape[-1], A._a.shape[:-2]
    x = _columns(A._a)
    count, kind, small = x.shape[0], x.dtype, _REAL[x.dtype.name]
    w = _room((count, n), small)
    if x.size:
        real = A.dtype.category == 2
        head = (b"V" if vectors else b"N", UPLO.upper().encode(), n, x, n, w)
        asked, floats, whole = _room((2,), kind), _room((2,), small), _np.zeros(2, "int32")
        _run("syevd", kind, 1, *head, (asked,), -1, *(() if real else ((floats,), -1)), (whole,), -1)
        size, more, least = _work(asked), _work(floats) if not real else 0, _b.max(1, int(whole[0]))
        info = _run("syevd", kind, count, *head, (_room((size,), kind),), size, *(() if real else ((_room((more,), small),), more)), (_np.zeros(least, "int32"),), least)
        _check(info, "linalg.eigh", A.ndim == 2)
    return w.reshape(ahead + (n,)), _matrices(x, ahead)


def eigh(A, UPLO="L", *, out=None):
    w, V = _syevd(A, UPLO, True)
    return _given(_Eigh(*_several("LinalgEighBackward0", (A,), [w, V], lambda g, o: (_eig_back(g, o, True),))), out)


def eigvalsh(A, UPLO="L", *, out=None):
    if A._wants and _STATE["grad"]:
        return _given(eigh(A, UPLO).eigenvalues, out)
    return _given(_wrap(_syevd(A, UPLO, False)[0]), out)


# ---- singular values -------------------------------------------------------------------------------------------------------------

_Svd = _kinds("linalg_svd", "U", "S", "Vh")


def _gesdd(A, job):
    """(U, S, Vh) as arrays; job is LAPACK's: A for all the vectors, S for those that go with a singular value, N for none."""
    _matrix(A, "linalg.svd")
    _numbers(A, "linalg.svd")
    m, n = A.shape[-2:]
    k, ahead = _b.min(m, n), A._a.shape[:-2]
    x = _columns(A._a)
    count, kind, small = x.shape[0], x.dtype, _REAL[x.dtype.name]
    S = _room((count, k), small)
    U = Vh = None
    if job != b"N":
        across, down = (m, n) if job == b"A" else (k, k)
        U, Vh = _room((count, across, m), kind), _room((count, n, down), kind)
    if x.size:
        most = _b.max(m, n)
        rest = () if A.dtype.category == 2 else ((_room((_b.max(1, 7 * k if job == b"N" else k * _b.max(5 * k + 7, 2 * most + 2 * k + 1)),), small),),)
        whole = (_np.zeros(8 * k, "int32"),)
        head = (job, m, n, x, m, S, U, m if U is not None else 1, Vh, down if U is not None else 1)
        asked = _room((2,), kind)
        _run("gesdd", kind, 1, *head, (asked,), -1, *rest, whole)
        size = _work(asked)
        _check(_run("gesdd", kind, count, *head, (_room((size,), kind),), size, *rest, whole), "linalg.svd", A.ndim == 2)
    elif job == b"A":
        U[:], Vh[:] = _np.eye(m, dtype=kind), _np.eye(n, dtype=kind)
    S = S.reshape(ahead + (k,))
    return (None, S, None) if U is None else (_matrices(U, ahead), S, _matrices(Vh, ahead))


def svd(A, full_matrices=True, *, driver=None, out=None):
    if driver is not None:
        raise RuntimeError("torch.linalg.svd: keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER backend.")
    arrays = _gesdd(A, b"A" if full_matrices else b"S")
    k = arrays[1].shape[-1]

    def back(grads, outs):
        (gU, gS, gVh), (U, S, Vh) = grads, outs
        if full_matrices:
            U, Vh = U.narrow(-1, 0, k), Vh.narrow(-2, 0, k)
            gU, gVh = gU if gU is None else gU.narrow(-1, 0, k), gVh if gVh is None else gVh.narrow(-2, 0, k)
        return (_svd_back(gU, gS, gVh, U, S, Vh),)
    return _given(_Svd(*_several("LinalgSvdBackward0", (A,), list(arrays), back)), out)


def _svd_back(gU, gS, gVh, U, S, Vh):
    m, n = U.shape[-2], Vh.shape[-1]
    if gU is None and gVh is None:
        return matmul(U, gS.unsqueeze(-1) * Vh) if m >= n else matmul(U * gS.unsqueeze(-2), Vh)
    wide = U.dtype.category == 3
    skew = lambda X: X - _mH(X)
    u = None if gU is None else skew(matmul(_mH(U), gU))
    v = None if gVh is None else skew(matmul(Vh, _mH(gVh)))
    if wide:
        a, b = (_ops.zeros_like(S) if x is None else x.diagonal(0, -2, -1).imag for x in (u, v))
        if not _ops.allclose(a, -b, rtol=1e-2, atol=1e-2):
            raise RuntimeError("svd_backward: The singular vectors in the complex case are specified up to multiplication by e^{i phi}. "
                               "The specified loss function depends on this phase term, making it ill-defined.")
    squares = S * S
    E = squares.unsqueeze(-2) - squares.unsqueeze(-1) + _ops.eye(S.shape[-1], dtype=S.dtype)
    if gU is None:
        g = S.unsqueeze(-1) * (v / E)
    elif gVh is None:
        g = u / E * S.unsqueeze(-2)
    else:
        g = (u * S.unsqueeze(-2) + S.unsqueeze(-1) * v) / E
    if gS is not None:
        g = g + _diagonal(gS)
    if wide and gU is not None and gVh is not None:
        g = g + _diagonal(u.diagonal(0, -2, -1) / (2.0 * S))
    if m > n and gU is not None:
        g, rest = matmul(U, g), gU / S.unsqueeze(-2)
        return matmul(g + rest - matmul(U, matmul(_mH(U), rest)), Vh)
    if m < n and gVh is not None:
        g, rest = matmul(g, Vh), gVh / S.unsqueeze(-1)
        return matmul(U, g + rest - matmul(matmul(rest, _mH(Vh)), Vh))
    return matmul(U, matmul(g, Vh)) if m >= n else matmul(matmul(U, g), Vh)


def svdvals(A, *, driver=None, out=None):
    if driver is not None:
        raise RuntimeError("torch.linalg.svd: keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER backend.")
    if A._wants and _STATE["grad"]:
        return _given(svd(A, False).S, out)
    return _given(_wrap(_gesdd(A, b"N")[1]), out)


_OldSvd = _kinds("svd", "U", "S", "V")


def _old_svd(input, some=True, compute_uv=True, *, out=None):
    """torch.svd: the V it gives is turned the other way round."""
    if compute_uv:
        U, S, Vh = svd(input, not some)
        return _given(_OldSvd(U, S, _mH(Vh)), out)
    (m, n), ahead = input.shape[-2:], tuple(input.shape[:-2])
    return _given(_OldSvd(_ops.zeros(ahead + (m, m), dtype=input.dtype), svdvals(input), _ops.zeros(ahead + (n, n), dtype=input.dtype)), out)


_Polar = _kinds("linalg_polar", "U", "H")


def polar(A, *, out=None):
    """A as a matrix with orthonormal columns times a symmetric one."""
    _matrix(A, "linalg.polar")
    _numbers(A, "linalg.polar")
    if A.shape[-2] < A.shape[-1]:
        raise RuntimeError(f"linalg.polar: input must have at least as many rows as columns, but got {A.shape[-2]} by {A.shape[-1]} matrices")
    with _t.no_grad():
        Up, S, Vh = svd(_wrap(A._a), False)
        H = matmul(_mH(Vh), _laid_by_columns(S.unsqueeze(-1) * Vh))
        H, U = 0.5 * (H + _mH(H)), matmul(Up, Vh)

    def back(grads, outs):
        (gU, gH), (U, H) = grads, outs
        s, Q = eigh(H)
        s, made = s.clamp(min=0), None

        def balance(C):
            return matmul(matmul(Q, matmul(matmul(_mH(Q), C), Q) / (s.unsqueeze(-1) + s.unsqueeze(-2))), _mH(Q))
        if gU is not None:
            C = matmul(_mH(U), gU)
            made = matmul(matmul(gU - matmul(U, C), Q) / s.unsqueeze(-2), _mH(Q)) + matmul(U, balance(C - _mH(C)))
        if gH is not None:
            more = matmul(A, balance(gH + _mH(gH)))
            made = more if made is None else made + more
        return (made,)
    return _given(_Polar(*_several("LinalgPolarBackward0", (A,), [_np._ordered(U._a), _np._ordered(H._a)], back)), out)


# ---- least squares and pseudo-inverses ------------------------------------------------------------------------------------------------

_Lstsq = _kinds("linalg_lstsq", "solution", "residuals", "rank", "singular_values")


def _tolerances(A, atol, rtol):
    """The absolute and the relative tolerance, as tensors of float64."""
    least = _eps(A) * _b.max(A.shape[-1], A.shape[-2])
    tensor = lambda v: v if isinstance(v, Tensor) else _ops.full((), _b.float(v), dtype=float64)
    if rtol is None:
        rtol = tensor(least) if atol is None else where(atol > 0, 0.0, tensor(least)) if isinstance(atol, Tensor) else tensor(0.0 if atol > 0 else least)
    return tensor(0.0 if atol is None else atol), tensor(rtol)


def pinv(A, *, atol=None, rtol=None, hermitian=False, out=None):
    """The pseudo-inverse: what is under the tolerance counts as 0."""
    _matrix(A, "linalg.pinv")
    _numbers(A, "linalg.pinv")
    atol, rtol = _tolerances(A, atol, rtol)
    with _t.no_grad():
        a = _wrap(A._a)
        if not a.numel():
            made = _ops.zeros(tuple(A.shape[:-2]) + (A.shape[-1], A.shape[-2]), dtype=A.dtype)
        elif hermitian:
            S, U = eigh(a)
            size = S.abs()
            tol = _t.maximum(atol.unsqueeze(-1), rtol.unsqueeze(-1) * size.amax(-1, True))
            made = matmul(U * where(size > tol, S.reciprocal(), 0.0).to(A.dtype).unsqueeze(-2), _mH(U))
        else:
            U, S, V = _old_svd(a)
            tol = _t.maximum(atol.unsqueeze(-1), rtol.unsqueeze(-1) * S.narrow(-1, 0, 1))
            made = matmul(V * where(S > tol, S.reciprocal(), 0.0).to(A.dtype).unsqueeze(-2), _mH(U))
    return _given(_made(made._a, "LinalgPinvBackward0", (A,), lambda g, o: (_pinv_back(g, o, A),), (A,), keep=True), out)


def _pinv_back(g, P, A):
    m, n = A.shape[-2:]
    Ph, gh = _mH(P), _mH(g)
    if m <= n:
        K = matmul(gh, P)
        KP = matmul(K, Ph)
        return -_mH(matmul(P, K)) + KP - matmul(matmul(A, P), KP) + matmul(matmul(Ph, P), gh - matmul(K, A))
    K = matmul(P, gh)
    PK = matmul(Ph, K)
    return -_mH(matmul(K, P)) + matmul(matmul(gh - matmul(A, K), P), Ph) + PK - matmul(matmul(PK, P), A)


def pinverse(input, rcond=1e-15):
    return pinv(input, atol=0.0, rtol=rcond)


def lstsq(A, B, rcond=None, *, driver=None, out=None):
    name = "torch.linalg.lstsq"
    _matrix(A, name)
    if B.ndim < 1:
        raise RuntimeError(f"{name}: other must have at least 1 dimension.")
    if A.dtype is not B.dtype:
        raise RuntimeError(f"{name}: Expected input and other to have the same dtype, but got input's dtype {_t._LONG[A.dtype.name]} and other's dtype {_t._LONG[B.dtype.name]}")
    if not 0 <= A.ndim - B.ndim <= 1:
        raise RuntimeError(f"{name}: input.dim() must be greater or equal to other.dim() and (input.dim() - other.dim()) <= 1")
    _numbers(A, name)
    driver = "gelsy" if driver is None else driver.lower()
    if driver not in ("gels", "gelsy", "gelsd", "gelss"):
        raise RuntimeError(f"{name}: parameter `driver` should be one of (gels, gelsy, gelsd, gelss)")
    row = _is_row(A, B)
    b = B._a[..., None] if row else B._a
    m, n = A.shape[-2:]
    if m != b.shape[-2]:
        raise RuntimeError(f"{name}: input.size(-2) should match other.size({-1 if row else -2})")
    rcond = _eps(A) * _b.max(m, n) if rcond is None else _b.float(rcond)
    kind, small, k, long = A._a.dtype, _REAL[A._a.dtype.name], _b.min(m, n), _b.max(1, m, n)
    ahead = _ahead(A._a.shape[:-2], b.shape[:-2])
    own = A._a.shape[:-2]
    x, y = _columns(_wide(A._a, ahead)), _columns(_wide(b, ahead), long)
    count, rights = y.shape[0], y.shape[1]
    ranks, values = _np.zeros(count, "int32"), _room((count, k), small)
    if x.size and y.size:
        wide, head = A.dtype.category == 3, (m, n, rights, x, m, y, long)
        limit = _b.float(_np.asarray(rcond, small))
        if driver == "gels":
            info = _working("gels", kind, count, b"N", *head)
        elif driver == "gelsy":
            rest = ((_room((_b.max(1, 2 * n),), small),),) if wide else ()
            asked, pivots = _room((2,), kind), _np.zeros((count, _b.max(1, n)), "int32")
            _run("gelsy", kind, 1, *head, pivots, limit, ranks, (asked,), -1, *rest)
            size = _work(asked)
            info = _run("gelsy", kind, count, *head, pivots, limit, ranks, (_room((size,), kind),), size, *rest)
        else:
            asked, floats, whole = _room((2,), kind), _room((2,), small), _np.zeros(2, "int32")
            tail = lambda f, w: ((f,) if wide else ()) + ((w,) if driver == "gelsd" else ())
            f = (_room((_b.max(1, 5 * k),), small),) if driver == "gelss" else (floats,)
            _run(driver, kind, 1, *head, values, limit, ranks, (asked,), -1, *tail(f, (whole,)))
            size = _work(asked)
            f = f if driver == "gelss" else (_room((_b.max(1, int(floats[0])),), small),)
            info = _run(driver, kind, count, *head, values, limit, ranks, (_room((size,), kind),), size, *tail(f, (_np.zeros(_b.max(1, int(whole[0])), "int32"),)))
        bad = _np.nonzero(info)[0].tolist()
        if bad:
            raise LinAlgError(f"{name}: " + ("" if A.ndim == 2 else f"(Batch element {bad[0]}): ") + "The least squares solution could not be computed because the "
                              f"input matrix does not have full rank (error code: {int(info[bad[0]])}).")
    elif m == 0:
        y[:] = 0
    whole = _matrices(y, ahead)
    solution, left = whole[..., :n, :], None
    if m > n and driver != "gelsy" and (driver == "gels" or _b.bool((ranks == n).all())):
        with _t.no_grad():
            off = _wrap(whole[..., n:, :])
            left = (_t.real(off * off.conj()) if A.dtype.category == 3 else off.pow(2)).sum(-2)._a
    rank = _wrap(ranks.astype("int64").reshape(ahead) if own == ahead else ranks.astype("int64").reshape(ahead)) if driver != "gels" else _ops.zeros(0, dtype=int64)
    spread = _wrap(values.reshape(ahead + (k,))) if driver in ("gelsd", "gelss") else _ops.zeros(0, dtype=_t._as_dtype(small))
    solution = solution[..., 0] if row else solution
    arrays = [solution] + ([left] if left is not None else [])

    def back(grads, outs):
        up = (lambda t: t.unsqueeze(-1)) if row else (lambda t: t)
        down = (lambda t: t.squeeze(-1)) if row else (lambda t: t)
        gX, gL = up(grads[0]) if grads[0] is not None else None, grads[1] if len(grads) > 1 else None
        b, gA, gB = up(B), None, None
        if gX is not None:
            P = pinv(A)
            if A._wants:
                gA = _pinv_back(matmul(gX, _mH(b)), P, A)
            if B._wants:
                gB = down(matmul(_mH(P), gX))
        if gL is not None:
            X = up(outs[0])
            r, gL = matmul(A, X) - b, gL.unsqueeze(-2)
            if A._wants:
                more = 2 * matmul(gL * r, _mH(X))
                gA = more if gA is None else gA + more
            if B._wants:
                more = down(-2 * gL * r)
                gB = more if gB is None else gB + more
        return (_t._reduce_to(gA, A.shape) if A._wants else None, _t._reduce_to(gB, B.shape) if B._wants else None)
    made = _several("LinalgLstsqBackward0", (A, B), arrays, back)
    return _given(_Lstsq(made[0], made[1] if left is not None else _ops.zeros(0, dtype=_t._as_dtype(small)), rank, spread), out)


# ---- symmetric factorisations that need not be positive -----------------------------------------------------------------------------------

_Ldl, _LdlEx = _kinds("linalg_ldl_factor", "LD", "pivots"), _kinds("linalg_ldl_factor_ex", "LD", "pivots", "info")


def ldl_factor_ex(A, *, hermitian=False, check_errors=False, out=None):
    _square(A, "torch.linalg.ldl_factor_ex")
    _numbers(A, "torch.linalg.ldl_factor_ex")
    n, ahead = A.shape[-1], A._a.shape[:-2]
    with _t.no_grad():
        x = _columns(_wrap(A._a).tril()._a)
    count = x.shape[0]
    pivots, info = _np.zeros((count, n), "int32"), _np.zeros(count, "int32")
    if x.size:
        info = _working("hetrf" if hermitian and A.dtype.category == 3 else "sytrf", x.dtype, count, b"L", n, x, n, pivots)
    if check_errors:
        _check(info, "torch.linalg.ldl_factor_ex", A.ndim == 2)
    return _given(_LdlEx(_wrap(_matrices(x, ahead)), _wrap(pivots.reshape(ahead + (n,))), _wrap(info.reshape(ahead))), out)


def ldl_factor(A, *, hermitian=False, out=None):
    LD, pivots, info = ldl_factor_ex(A, hermitian=hermitian)
    _check(info._a.reshape(-1), "torch.linalg.ldl_factor", A.ndim == 2)
    return _given(_Ldl(LD, pivots), out)


def ldl_solve(LD, pivots, B, *, hermitian=False, out=None):
    _goes(LD, B, True, "torch.linalg.ldl_solve")
    if tuple(pivots.shape) != tuple(LD.shape[:-1]):
        raise RuntimeError(f"torch.linalg.ldl_solve: Expected LD.shape[:-1] and pivots.shape to be the same, but got pivots with shape {list(pivots.shape)} instead")
    if pivots.dtype.category != 1:
        raise RuntimeError(f"torch.linalg.ldl_solve: Expected pivots to be integers. Got {_t._LONG[pivots.dtype.name]}")
    if LD.dtype is not B.dtype:
        raise RuntimeError(f"torch.linalg.ldl_solve: LD dtype{_t._LONG[LD.dtype.name]} does not match b dtype {_t._LONG[B.dtype.name]}")
    n, ahead = LD.shape[-1], _ahead(LD._a.shape[:-2], B._a.shape[:-2])
    x, a = (_columns(_wide(t._a, ahead)) for t in (B, LD))
    places = _np.ascontiguousarray(_np.broadcast_to(pivots._a, ahead + (n,)).reshape(-1, n)).astype("int32")
    if x.size:
        _run("hetrs" if hermitian and LD.dtype.category == 3 else "sytrs", x.dtype, x.shape[0], b"L", n, x.shape[1], a, n, places, x, n)
    return _given(_wrap(_matrices(x, ahead)), out)


# ---- products -----------------------------------------------------------------------------------------------------------------------------------

def matrix_power(A, n, *, out=None):
    _square(A, "linalg.matrix_power")
    if n == 0:
        return _given(_ops.expand(_ops.eye(A.shape[-1], dtype=A.dtype), tuple(A.shape)).clone(), out)
    if n == 1:
        return _given(A.clone(), out)
    if n < 0:
        A, n = inv(A), -n
    if n == 3:
        return _given(matmul(matmul(A, A), A), out)
    power = result = None
    while n:
        power = A if power is None else matmul(power, power)
        n, odd = divmod(n, 2)
        if odd:
            result = power if result is None else matmul(result, power)
    return _given(result, out)


def multi_dot(tensors, *, out=None):
    """The product of several matrices, in the order that takes the fewest multiplications."""
    tensors = list(tensors)
    count = len(tensors)
    if count < 2:
        raise RuntimeError(f"multi_dot(): expected at least 2 tensors but got {count}")
    first, last = tensors[0], tensors[-1]
    if first.ndim not in (1, 2):
        raise RuntimeError(f"multi_dot(): the first tensor must be 1D or 2D but got {first.ndim}D")
    if last.ndim not in (1, 2):
        raise RuntimeError(f"multi_dot(): the last tensor must be 1D or 2D but got {last.ndim}D")
    shape = ([first.shape[0]] if first.ndim == 2 else []) + ([last.shape[-1]] if last.ndim == 2 else [])
    tensors[0] = first if first.ndim == 2 else first.unsqueeze(0)
    tensors[-1] = last if last.ndim == 2 else last.unsqueeze(-1)
    for i, x in enumerate(tensors):
        if x.ndim != 2:
            raise RuntimeError(f"multi_dot(): tensor {i} must be 2D but got {x.ndim}D")
        if x.dtype is not first.dtype:
            raise RuntimeError(f"multi_dot(): all tensors must have be the same dtype but tensor 0 is {first.dtype} and tensor {i} {x.dtype}")
        if i and tensors[i - 1].shape[1] != x.shape[0]:
            raise RuntimeError(f"multi_dot(): tensors {i - 1} and {i} with shapes {list(tensors[i - 1].shape)} and {list(x.shape)} cannot be multiplied")
    p = [x.shape[0] for x in tensors] + [tensors[-1].shape[1]]
    if count == 3:
        a, b, c, d = p
        x, y, z = tensors
        made = _ops.mm(x, _ops.mm(y, z)) if a * c * (b + d) > b * d * (a + c) else _ops.mm(_ops.mm(x, y), z)
        return _given(made.reshape(shape), out)
    cost, cut = {(i, i): 0 for i in range(count)}, {}
    for length in range(1, count):
        for i in range(count - length):
            j = i + length
            cost[i, j], cut[i, j] = _b.min((cost[i, k] + cost[k + 1, j] + p[i] * p[k + 1] * p[j + 1], k) for k in range(i, j))

    def product(i, j):
        return tensors[i] if i == j else _ops.mm(product(i, cut[i, j]), product(cut[i, j] + 1, j))
    return _given(product(0, count - 1).reshape(shape), out)


def chain_matmul(*matrices, out=None):
    for x in matrices:
        if x.ndim != 2:
            raise RuntimeError(f"Tensor dimension is {x.ndim}, expected 2 instead.")
    if not matrices:
        raise RuntimeError("chain_matmul(): Expected one or more matrices")
    return _given(matrices[0].clone() if len(matrices) == 1 else multi_dot(matrices), out)


def vecdot(x, y, *, dim=-1, out=None):
    _numbers(x, "linalg.vecdot", False)
    if x.dtype is not y.dtype:
        raise RuntimeError(f"linalg.vecdot: Expected x and y to have the same dtype, but found x of type {_t._LONG[x.dtype.name]} and y of type {_t._LONG[y.dtype.name]} instead")
    return _given(vdot(x, y) if x.ndim == y.ndim == 1 else _conjugated(x, y, lambda p, q: (p * q).sum(dim), lambda g: g.unsqueeze(dim)), out)


def _conjugated(x, y, product, open_):
    """product(x conjugated, y); `open_` gives a gradient of the result the shape of the operands."""
    if x.dtype.category < 3:
        return product(x, y)
    with _t.no_grad():
        made = product(_wrap(x._a).conj(), _wrap(y._a))

    def back(g):
        g = open_(g)
        return _t._reduce_to(g.conj() * y, x.shape), _t._reduce_to(g * x, y.shape)
    return _made(made._a, "VdotBackward0", (x, y), back, (x, y))


def vdot(input, other, *, out=None):
    return _given(_conjugated(input, other, _ops.dot, lambda g: g), out)


def vander(x, *, N=None):
    """The powers 0 to N - 1 of each number, in a row."""
    shape = tuple(x.shape)
    n = (shape[-1] if shape else 1) if N is None else N
    if n <= 1:
        raise RuntimeError("N must be greater than 1.")
    x = x.reshape(shape + (1,)) if shape else x.reshape(1, 1)
    x = x.to(int64) if x.dtype.category < 2 else x
    return cat([_ops.ones(tuple(x.shape), dtype=x.dtype), _ops.expand(x, tuple(x.shape[:-1]) + (n - 1,)).cumprod(-1)], -1)


def cross(input, other, *, dim=-1, out=None):
    if input.ndim != other.ndim:
        raise RuntimeError("linalg.cross: inputs must have the same number of dimensions.")
    d = _dim(dim, input.ndim)
    if input.shape[d] != 3 or other.shape[d] != 3:
        raise RuntimeError(f"linalg.cross: inputs dimension {dim} must have length 3. Got {input.shape[d]} and {other.shape[d]}")
    a, b = _ops.broadcast_tensors(input, other)
    if a.dtype is not b.dtype or a.dtype.category != 2 or a.dtype.name == "float16":
        return _given(_ops.cross(a, b, d), out)
    from ._special import _together
    x, y = ([_np._ordered(part._a).reshape(-1) for part in t.unbind(d)] for t in (a, b))
    shape = tuple(n for i, n in enumerate(a.shape) if i != d)
    made = _np.stack([_together(x[i], y[j], -(x[j] * y[i])).reshape(shape) for i, j in ((1, 2), (2, 0), (0, 1))], axis=d)
    made = _made(made, "LinalgCrossBackward0", (a, b), lambda g: (cross(b, g, dim=d), cross(g, a, dim=d)), (a, b))
    return _given(made, out)


def diagonal(A, *, offset=0, dim1=-2, dim2=-1):
    return _ops.diagonal(A, offset, dim1, dim2)


def tensorinv(A, ind=2, *, out=None):
    if ind <= 0:
        raise RuntimeError(f"Expected a strictly positive integer for 'ind', but got {ind}")
    first, rest = tuple(A.shape[:ind]), tuple(A.shape[ind:])
    a, b = _math.prod(rest), _math.prod(first)
    if a != b:
        raise RuntimeError(f"Expected self to satisfy the requirement prod(self.shape[ind:]) == prod(self.shape[:ind]), but got {a} != {b}")
    made, info = _inverse(A.reshape(a, a))
    _check(info, "inv", True)
    return _given(made.reshape(rest + first), out)


def tensorsolve(A, B, dims=None, *, out=None):
    if dims is not None:
        dims = [dims] if isinstance(dims, int) else list(dims)
        A = A.movedim(dims, list(range(A.ndim - len(dims), A.ndim)))
    shape = tuple(A.shape[B.ndim:])
    a, b = _math.prod(shape), B.numel()
    if a != b:
        raise RuntimeError(f"Expected self to satisfy the requirement prod(self.shape[other.ndim:]) == prod(self.shape[:other.ndim]), but got {a} != {b}")
    return _given(solve(A.reshape(a, a), B.flatten()).reshape(shape), out)


# ---- the exponential and the square root of a matrix ---------------------------------------------------------------------------------------------

def _mix(powers, weights):
    """The sum of the matrices, each times its weight, each product and sum rounded once."""
    kind = powers[0]._a.dtype
    if kind.kind == "c":
        total = powers[0] * 0
        for x, w in zip(powers, weights):
            total = total + x * w
        return total
    total = _np.zeros(powers[0]._a.shape, kind)
    for x, w in zip(powers, weights):
        total = _t._fused(0, total, _np._ordered(x._a), None, w)
    return _wrap(total)


_T12 = ((9.0198e-16, 0.46932117595418237389, -0.20099424927047284052, -0.04623946134063071740),
        (5.31597895759871264183, 1.19926790417132231573, 0.01179296240992997031, 0.01108844528519167989),
        (0.18188869982170434744, 0.05502798439925399070, 0.09351590770535414968, 0.00610700528898058230),
        (-2.0861320e-13, -0.13181061013830184015, -0.02027855540589259079, -0.00675951846863086359))
_T18 = ((0., -1.00365581030144618291e-01, -8.02924648241156932449e-03, -8.92138498045729985177e-04, 0.),
        (0., 3.97849749499645077844e-01, 1.36783778460411720168e+00, 4.98289622525382669416e-01, -6.37898194594723280150e-04),
        (-1.09676396052962061844e+01, 1.68015813878906206114e+00, 5.71779846478865511061e-02, -6.98210122488052056106e-03, 3.34975017086070470649e-05),
        (-9.04316832390810593223e-02, -6.76404519071381882256e-02, 6.75961301770459654925e-02, 2.95552570429315521194e-02, -1.39180257516060693404e-05),
        (0., 0., -9.23364619367118555360e-02, -1.69364939002081722752e-02, -1.40086798182036094347e-05))
_THETAS = {"float32": (1.192092800768788e-07, 5.978858893805233e-04, 5.116619363445086e-02, 5.800524627688768e-01, 1.461661507209034e+00, 3.010066362817634e+00),
           "float64": (2.220446049250313e-16, 2.580956802971767e-08, 3.397168839976962e-04, 4.991228871115323e-02, 2.996158913811580e-01, 1.090863719290036e+00)}


def _powers(a, count):
    out = [_ops.expand(_ops.eye(a.shape[-1], dtype=a.dtype), tuple(a.shape)), a]
    if count > 2:
        out.append(matmul(a, a))
    if count > 3:
        out.append(matmul(a, out[2]))
    if count > 4:
        out.append(matmul(out[3], out[3]))
    return out


def _taylor(a, degree):
    """The series of the exponential up to this degree (Bader, Blanes and Casas's way, with few products)."""
    if degree == 1:
        return _ops.eye(a.shape[-1], dtype=a.dtype) + a
    if degree == 2:
        one, a, a2 = _powers(a, 3)
        return one + a + a2 / 2.0
    if degree in (4, 8):
        P = _powers(a, 3)
    if degree == 4:
        P.append(matmul(P[2], _mix(P, (1 / 2.0, 1 / 6.0, 1 / 24.0))))
        return _mix(P, (1.0, 1.0, 0.0, 1.0))
    if degree == 8:
        number = _np.dtype(_REAL[a._a.dtype.name]).type
        root, x3 = number(0.1330413469565007072504e+2), number(2. / 3.)
        k = lambda v: _b.float(number(v))
        root, x3 = _b.float(root), _b.float(x3)
        x1, x2 = k(x3 * ((1. + root) / 88.)), k(x3 * ((1. + root) / 352.))
        x4, x5, x6 = k((-271. + 29. * root) / (315. * x3)), k((-11. + 11. * root) / (1260. * x3)), k((-99. + 11. * root) / (5040. * x3))
        x7, y2 = k((89. - root) / (5040. * x3 * x3)), k((857. - 58. * root) / 630.)
        P.append(matmul(P[2], _mix(P[1:3], (x1, x2))))
        P.append(matmul(_mix(P[2:4], (x3, 1.0)), _mix(P[:4], (x4, x5, x6, x7))))
        return _mix(P, (1.0, 1.0, y2, 0.0, 1.0))
    if degree == 12:
        P = _powers(a, 4)
        B = [_mix(P, row) for row in _T12]
        B[2] = B[2] + matmul(B[3], B[3])
        return B[0] + matmul(B[1] + B[2], B[2])
    P = _powers(a, 5)
    B = [_mix(P, row) for row in _T18]
    B[3] = B[3] + matmul(B[0], B[4])
    return B[1] + matmul(B[2] + B[3], B[3])


def _exponential(a):
    thetas = _THETAS[_REAL[a._a.dtype.name]]
    flat = a.reshape(-1, a.shape[-2], a.shape[-1])
    size = flat.abs().sum(-2).amax(-1)
    if flat.shape[0] == 1 and _b.float(size) < (edge := _b.float(_np.asarray(thetas[4], size._a.dtype))):
        for degree, most in zip((1, 2, 4, 8, 12), thetas):
            if _b.float(size) <= (_b.float(_np.asarray(most, size._a.dtype)) if degree < 12 else edge):
                return _taylor(flat, degree).reshape(a.shape)
    times = _t.ceil(_t.log2(size / thetas[5])).clamp(min=0)         # larger ones are halved, and the answer squared
    made = _taylor(flat * _t.pow(2, -times).reshape(-1, 1, 1), 18)
    times = [int(v) if v == v else 0 for v in times.tolist()]
    for k in range(1, _b.max(times, default=0) + 1):
        at = [i for i, v in enumerate(times) if v >= k]
        if len(at) == flat.shape[0]:
            made = matmul(made, made)
        else:
            part = made._a[_np.array(at)]
            made._a[_np.array(at)] = matmul(_wrap(part), _wrap(part))._a
    return made.reshape(a.shape)


def matrix_exp(A):
    _square(A, "linalg.matrix_exp")
    _numbers(A, "linalg.matrix_exp")
    n = A.shape[-1]
    if n == 0:
        return A.clone()
    if n == 1:
        return A.exp()
    with _t.no_grad():
        made = _exponential(_wrap(A._a))

    def back(g):                    # the corner of the exponential of a matrix of matrices
        turned = _mH(A)
        none = _ops.zeros_like(turned)
        whole = cat([cat([turned, g], -1), cat([none, turned], -1)], -2)
        return (matrix_exp(whole).narrow(-2, 0, n).narrow(-1, n, n),)
    return _made(_np._ordered(made._a), "LinalgMatrixExpBackward0", (A,), back, (A,))


def matrix_sqrth(A):
    """The square root of a symmetric matrix; what is negative in it counts as 0."""
    _square(A, "linalg.matrix_sqrth")
    _numbers(A, "linalg.matrix_sqrth")
    if not A.shape[-1]:
        return A.clone()
    with _t.no_grad():
        values, vectors = eigh(_wrap(A._a))
        roots = values.clamp(min=0).sqrt()
        made = matmul(vectors * roots.unsqueeze(-2), _mH(vectors))
        made = 0.5 * (made + _mH(made))

    def back(g):
        w, V = eigh(A)
        r = w.clamp(min=0).sqrt()
        pairs = r.unsqueeze(-1) + r.unsqueeze(-2)
        slope = where(pairs == 0, 0.0, 1.0 / where(pairs == 0, 1.0, pairs))
        inner = matmul(matmul(_mH(V), 0.5 * (g + _mH(g))), V) * slope
        return (matmul(matmul(V, inner), _mH(V)),)
    return _made(_np._ordered(made._a), "LinalgMatrixSqrthBackward0", (A,), back, (A,))


# ---- norms ---------------------------------------------------------------------------------------------------------------------------------------------

def _added(a, squares):
    """The sum of the rows of `a` along its first dimension, one after the other; of their squares, each square added before the rounding."""
    if not a.shape[0]:
        return _np.zeros(a.shape[1:], a.dtype)
    if not squares:
        return _np.cumsum(a, axis=0)[-1]
    if a.shape[0] > 4096:
        return _np.cumsum(a * a, axis=0)[-1]        # (the last bit may differ: each square is rounded here)
    from ._special import _together
    total = _np.zeros(a.shape[1:], a.dtype).reshape(-1)
    for row in a.reshape(a.shape[0], -1):
        row = _np._ordered(row)
        total = _together(row, row, total)
    return total.reshape(a.shape[1:])


def _length(a, axes):
    """The square root of the sum of squares over these dimensions, added in PyTorch's order."""
    nd = a.ndim
    if len(axes) == nd and not _np._f_in_order(a):          # of everything: in the order it lies in memory
        turned = a.transpose(sorted(range(nd), key=lambda d: -a.strides[d]))
        a = turned if _np._f_in_order(turned) else a
    last = [nd - 1 - i for i in range(len(axes))]
    rest = [d for d in range(nd) if d not in axes]
    if sorted(axes, reverse=True) == last and _np._f_in_order(a) and a.dtype.kind == "f" and a.dtype.name != "float16":
        rows = a.reshape([a.shape[d] for d in rest] + [-1])     # along the last dimension: eight (four) sums side by side
        lanes = 8 if a.dtype.itemsize == 4 else 4
        n = rows.shape[-1]
        cut = n - n % lanes
        sides = _np.moveaxis(rows[..., :cut].reshape(rows.shape[:-1] + (cut // lanes, lanes)), -2, 0)
        sums = _added(sides * sides, False) if cut else _np.zeros(rows.shape[:-1] + (lanes,), a.dtype)
        total = sums[..., 0]
        for j in range(1, lanes):
            total = total + sums[..., j]
        from ._special import _together
        plain = cut + 4 if lanes == 8 and n - cut >= 4 else cut     # four left-over float32 go together, each square rounded
        total = _np.asarray(total)
        for j in range(cut, n):
            side = _np.asarray(rows[..., j])
            total = total + side * side if j < plain else _np.asarray(_together(_np.ascontiguousarray(side), _np.ascontiguousarray(side), _np.ascontiguousarray(total)))
        return _np.sqrt(_np.asarray(total)).reshape([a.shape[d] for d in rest])
    size = _size(a) if a.dtype.kind == "c" else a
    wide = size.astype("float32") if size.dtype.name == "float16" else size
    moved = _np.ascontiguousarray(wide.transpose(list(axes) + rest)).reshape([-1] + [a.shape[d] for d in rest])
    return _np.sqrt(_np.asarray(_added(moved, True))).astype(size.dtype)


def vector_norm(x, ord=2, dim=None, keepdim=False, *, dtype=None, out=None):
    _numbers(x, "linalg.vector_norm", False)
    if isinstance(ord, complex):
        raise RuntimeError("linalg.vector_norm: Expected a non-complex scalar as the order of norm.")
    ord = _b.float(ord)
    if dtype is not None:
        wanted = _t._as_dtype(dtype)
        if wanted.category < 2 or (wanted.category == 3) != (x.dtype.category == 3):
            raise RuntimeError(f"linalg.vector_norm: dtype should be floating point or complex like the input. Got {_t._LONG[wanted.name]}")
        x = x.to(wanted)
    axes = _ops._axes(dim, x.ndim)
    shape = tuple(x._a.shape)
    if (ord < 0 or ord == inf) and not x.numel() and _b.any(not shape[d] for d in axes):
        raise RuntimeError(f"linalg.vector_norm cannot compute the {ord:g} norm on an empty tensor because the operation does not have an identity")
    a = x._a
    if _b.all(shape[d] == 1 for d in axes) if shape else True:
        made = (a != 0).astype(x.dtype.to_real().np) if ord == 0 else _size(a)
        made = made.reshape([n for d, n in enumerate(shape) if d not in axes])
    elif ord == 2:
        made = _length(a, axes)
    else:
        rest = [d for d in range(len(shape)) if d not in axes]
        size = _size(a)
        small = size.dtype
        if abs(ord) == inf:
            made = _np.max(size, axis=axes) if ord > 0 else _np.min(size, axis=axes)
        else:
            if ord == 0:
                size = (size != 0).astype(small)
            size = size.astype("float32") if small.name == "float16" else size
            size = _np.power(size, _np.asarray(ord, size.dtype)) if ord not in (0, 1) else size
            made = _added(_np.ascontiguousarray(size.transpose(list(axes) + rest)).reshape([-1] + [shape[d] for d in rest]), False)
            made = _np.power(made, _np.asarray(1.0 / ord, size.dtype)) if ord not in (0, 1) else made
            made = _np.asarray(made).astype(small)
    made = _np.asarray(made)
    if keepdim:
        made = made.reshape([1 if d in axes else n for d, n in enumerate(shape)])

    def back(g, o):
        return (_norm_back(_ops._open(g, shape, axes, keepdim), x, ord, _ops._open(o, shape, axes, keepdim), axes),)
    result = _made(made, "LinalgVectorNormBackward0", (x,), back, (x,), keep=True) if ord != 0 else _wrap(made)
    return _given(result, out)


def _norm_back(g, x, p, norm, axes):
    """The gradient of a norm, with the dimensions it went over still there."""
    if p == 1:
        return _sgn(x) * g
    if p == 2:
        return g * (x / norm).masked_fill(norm == 0, 0)
    size = x.abs()
    if abs(p) == inf:
        mask = (size == norm) | size.isnan()
        return _sgn(x) * ((g / mask.sum(axes, True)) * mask)
    if p < 1:
        return _sgn(x) * size.pow(p - 1).masked_fill(x == 0, 0) * g * norm.pow(1 - p)
    scale = (g / norm.pow(p - 1)).masked_fill(norm == 0, 0)
    return (_sgn(x) * size.pow(p - 1) if p < 2 else x * size.pow(p - 2)) * scale


def _sgn(x):
    if x.dtype.category < 3:
        return x.sign()
    size = _np.asarray(_size(x._a))
    made = _np.where(size == 0, _np.asarray(0, x._a.dtype), x._a / _np.where(size == 0, _np.asarray(1, size.dtype), size))

    def back(g, o):
        long = x.abs()
        return ((g / long - _ops.complex(_t.real(g / o), _ops.zeros_like(long)) * o / long).masked_fill(long == 0, 0),)
    return _made(_np.asarray(made), "SgnBackward0", (x,), back, (x,), keep=True)


def _last_two(A, dim):
    """The order of the dimensions that puts these two last, and the way back."""
    rest = [d for d in range(A.ndim) if d not in dim]
    order = rest + list(dim)
    return order, [order.index(d) for d in range(A.ndim)]


def matrix_norm(A, ord="fro", dim=(-2, -1), keepdim=False, *, dtype=None, out=None):
    _matrix(A, "linalg.matrix_norm")
    _numbers(A, "linalg.matrix_norm", ord in (2, -2, "nuc"))
    if isinstance(dim, int) or len(dim) != 2:
        raise RuntimeError(f"linalg.matrix_norm: dim must be a 2-tuple. Got {dim}")
    first, second = (_dim(d, A.ndim) for d in dim)
    if first == second:
        raise RuntimeError(f"linalg.matrix_norm: dims must be different. Got ({first}, {second})")
    if isinstance(ord, str) and ord not in ("fro", "nuc") or not isinstance(ord, str) and abs(ord) not in (1, 2, inf):
        raise RuntimeError(f"linalg.matrix_norm: Order {ord} not supported.")
    if ord == "fro":
        return vector_norm(A, 2, (first, second), keepdim, dtype=dtype, out=out)
    if ord in ("nuc", 2, -2):
        A = A if dtype is None else A.to(dtype)
        order, back = _last_two(A, (first, second))
        S = svdvals(A.permute(order))
        made = S.sum(-1, keepdim) if ord == "nuc" else _most(S, -1, ord > 0, keepdim)
        return _given(made.unsqueeze(-1).permute(back) if keepdim else made, out)
    if abs(ord) == inf:
        first, second = second, first
    if not keepdim and first < second:
        second -= 1
    return _given(_most(vector_norm(A, 1, first, keepdim, dtype=dtype), second, ord > 0, keepdim), out)


def _most(x, dim, largest, keepdim):
    if not x.shape[dim] and largest:
        d = _dim(dim, x.ndim)
        return _ops.zeros([1 if i == d else n for i, n in enumerate(x.shape) if keepdim or i != d], dtype=x.dtype)
    return x.amax(dim, keepdim) if largest else x.amin(dim, keepdim)


def norm(A, ord=None, dim=None, keepdim=False, *, dtype=None, out=None):
    dims = None if dim is None else (dim,) if isinstance(dim, int) else tuple(dim)
    if dims is not None:
        if len(dims) not in (1, 2):
            raise RuntimeError(f"linalg.norm: If dim is specified, it must be of length 1 or 2. Got {list(dims)}")
    elif ord is not None and A.ndim not in (1, 2):
        raise RuntimeError(f"linalg.norm: If dim is not specified but ord is, the input must be 1D or 2D. Got {A.ndim}D.")
    if ord is not None and (len(dims) == 2 if dims is not None else A.ndim == 2) or isinstance(ord, str):
        return matrix_norm(A, ord, (0, 1) if dims is None else dims, keepdim, dtype=dtype, out=out)
    return vector_norm(A, 2 if ord is None else ord, dims, keepdim, dtype=dtype, out=out)


def cond(A, p=None, *, out=None):
    """How much solving with A can magnify an error."""
    _matrix(A, "linalg.cond")
    p = 2 if p is None else p
    if isinstance(p, str) and p not in ("fro", "nuc") or not isinstance(p, str) and abs(p) not in (1, 2, inf):
        raise ValueError(f"linalg.cond got an invalid norm type: {p}")
    if p not in (2, -2):
        _square(A, f"linalg.cond(ord={p})")
    if not A.numel():
        return _given(_ops.zeros(tuple(A.shape[:-2]), dtype=A.dtype.to_real()), out)
    if p in (2, -2, "nuc"):
        S = svdvals(A)
        if p == "nuc":
            return _given(S.sum(-1) * S.reciprocal().sum(-1), out)
        high, low = S.narrow(-1, 0, 1), S.narrow(-1, S.shape[-1] - 1, 1)
        return _given((low / high if p == -2 else high / low).squeeze(-1), out)
    inverse, info = inv_ex(A)
    inverse = inverse.masked_fill((info > 0).unsqueeze(-1).unsqueeze(-1), inf)
    return _given((matrix_norm(A, p) * matrix_norm(inverse, p)).nan_to_num(inf, inf, -inf), out)


def matrix_rank(A, *, atol=None, rtol=None, tol=None, hermitian=False, out=None):
    """How many singular values are larger than the tolerance."""
    _matrix(A, "torch.linalg.matrix_rank")
    if tol is not None:
        atol, rtol = tol, 0.0
    atol, rtol = _tolerances(A, atol, rtol)
    if not A.numel():
        return _given(_ops.zeros(tuple(A.shape[:-2]), dtype=int64), out)
    with _t.no_grad():
        S = eigvalsh(A).abs() if hermitian else svdvals(A)
        most = S.amax(-1, True) if hermitian else S.narrow(-1, 0, 1)
        return _given((S > _t.maximum(atol.unsqueeze(-1), rtol.unsqueeze(-1) * most)).sum(-1), out)


# ---- the older names ---------------------------------------------------------------------------------------------------------------------------------------

def _old_lu_solve(b, LU_data, LU_pivots, *, out=None):
    return lu_solve(LU_data, LU_pivots, b, out=out)


def _old_lu(A, pivot=True, get_infos=False, out=None):
    LU, pivots, info = lu_factor_ex(A, pivot=pivot)
    return (LU, pivots, info) if get_infos else (LU, pivots)


def _low_rank_basis(A, q, niter, M):
    """A basis of what A does to a few random vectors, sharpened `niter` times."""
    from . import randn
    product = (lambda x: matmul(A, x)) if M is None else (lambda x: matmul(A, x) - matmul(M, x))
    turned = (lambda x: matmul(_mH(A), x)) if M is None else (lambda x: matmul(_mH(A), x) - matmul(_mH(M), x))
    X = product(randn(A.shape[-1], q, dtype=A.dtype))
    Q = qr(X).Q
    for _ in range(niter):
        Q = qr(turned(Q)).Q
        Q = qr(product(Q)).Q
    return Q


def svd_lowrank(A, q=6, niter=2, M=None):
    """The largest q singular values of a large matrix and their vectors, by a few random ones."""
    q = 6 if q is None else q
    m, n = A.shape[-2:]
    if M is not None:
        M = _ops.expand(M, tuple(A.shape))
        A = A - M
    if m < n:
        A = _mH(A)
    Q = _low_rank_basis(A, q, niter, None)
    U, S, Vh = svd(matmul(_mH(Q), A), False)
    V, U = _mH(Vh), matmul(Q, U)
    return (V, S, U) if m < n else (U, S, V)


def pca_lowrank(A, q=None, center=True, niter=2):
    m, n = A.shape[-2:]
    if q is None:
        q = _b.min(6, m, n)
    elif not 0 <= q <= _b.min(m, n):
        raise ValueError(f"q(={q}) must be non-negative integer and not greater than min(m, n)={_b.min(m, n)}")
    if niter < 0:
        raise ValueError(f"niter(={niter}) must be non-negative integer")
    return svd_lowrank(A - A.mean(-2, True) if center else A, q, niter)


def lobpcg(A, k=None, B=None, X=None, n=None, iK=None, niter=None, tol=None, largest=None, method=None, tracker=None, ortho_iparams=None, ortho_fparams=None, ortho_bparams=None):
    """The k largest (or smallest) eigenvalues of a symmetric matrix, or of A against B, and their vectors. PyTorch looks
    for them step by step; here all of them are worked out, which gives the same up to its tolerance."""
    _square(A, "lobpcg")
    m, k = A.shape[-1], (1 if X is None else X.shape[-1]) if k is None else k
    if m < 3 * k:
        raise ValueError(f"LPBPCG algorithm is not applicable when the number of A rows (={m}) is smaller than 3 x the number of requested eigenpairs (={k})")
    if B is None:
        values, vectors = eigh(A)
    else:
        L_ = cholesky(B)
        half = solve_triangular(L_, A, upper=False)
        values, vectors = eigh(solve_triangular(_mH(L_), half, upper=True, left=False))
        vectors = solve_triangular(_mH(L_), vectors, upper=True)
    if largest is None or largest:
        return values[..., m - k:].flip(-1), vectors[..., m - k:].flip(-1)
    return values[..., :k], vectors[..., :k]


def _removed(name, instead):
    def fn(*args, **kwargs):
        raise RuntimeError(f"This function was deprecated since version 1.9 and is now removed. `torch.{name}` is deprecated in favor of `torch.linalg.{instead}`.")
    fn.__name__ = name
    return fn


# what torch, and a tensor as methods, have of this: the name there and the function
top = {"cholesky_inverse": cholesky_inverse, "cholesky_solve": cholesky_solve, "det": det, "geqrf": geqrf, "inverse": inv, "logdet": logdet,
       "lu_solve": _old_lu_solve, "lu_unpack": lu_unpack, "matrix_exp": matrix_exp, "matrix_power": matrix_power, "orgqr": householder_product, "ormqr": ormqr,
       "pinverse": pinverse, "slogdet": slogdet, "svd": _old_svd, "triangular_solve": triangular_solve, "vdot": vdot, "lu": _old_lu,
       "chain_matmul": chain_matmul, "svd_lowrank": svd_lowrank, "pca_lowrank": pca_lowrank, "lobpcg": lobpcg,
       "symeig": _removed("symeig", "eigh"), **{name: _removed(name, name) for name in ("cholesky", "qr", "solve", "eig", "lstsq", "matrix_rank")}}
