"""numpy.linalg for party.numpy, on the LAPACK of Apple's Accelerate framework.

NumPy on a Mac calls the same library. Here each function calls the routine
NumPy's calls, with the same arguments, the same workspace and the matrices in
the same order (LAPACK reads them column by column), so what comes back is the
same to the last bit. As in NumPy the work is done in float64 or complex128
whatever the input, and the answer is rounded to the input's precision at the
end. A stack of matrices is copied as a whole; the loop over it, and those
over LAPACK's answers, are compiled (the first half of _fftcore.py).
"""
import builtins as _b
import collections as _collections
import ctypes as _ct
import functools as _functools
import math as _math
import operator as _operator
import os as _os
import warnings as _warnings

import party.numpy as np
from party import accel as _accel

__all__ = [
    "matrix_power", "solve", "tensorsolve", "tensorinv", "inv", "cholesky", "eigvals", "eigvalsh", "pinv", "slogdet",
    "det", "svd", "svdvals", "eig", "eigh", "lstsq", "norm", "qr", "cond", "matrix_rank", "LinAlgError", "multi_dot",
    "trace", "diagonal", "cross", "outer", "tensordot", "matmul", "matrix_transpose", "matrix_norm", "vector_norm",
    "vecdot",
]

_core = _accel.load(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_fftcore.py"))
_accelerate = _ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")

EigResult = _collections.namedtuple("EigResult", "eigenvalues eigenvectors")
EighResult = _collections.namedtuple("EighResult", "eigenvalues eigenvectors")
QRResult = _collections.namedtuple("QRResult", "Q R")
SlogdetResult = _collections.namedtuple("SlogdetResult", "sign logabsdet")
SVDResult = _collections.namedtuple("SVDResult", "U S Vh")


class LinAlgError(ValueError):
    """What a matrix cannot be: singular when inverted, not square where it has to be, and so on."""


_SINGULAR = "Singular matrix"
_NOT_POSITIVE = "Matrix is not positive definite"
_NO_EIGENVALUES = "Eigenvalues did not converge"
_NO_SVD = "SVD did not converge"


# ---------------------------------------------------------------- kinds of number, and checks

_F4, _F8, _C8, _C16 = (np.dtype(name) for name in ("float32", "float64", "complex64", "complex128"))


def _kinds(*arrays):
    """(the dtype to work in, the dtype of the result) for these arrays."""
    single, wide = True, False
    for a in arrays:
        dt = a.dtype
        if dt is _F8:
            single = False
        elif dt is _C16:
            single, wide = False, True
        elif dt is _C8:
            wide = True
        elif dt.kind == "f" and dt is not _F4:
            raise TypeError(f"array type {dt.name} is unsupported in linalg")
        elif dt is not _F4:
            single = False
    if wide:
        return _C16, _C8 if single else _C16
    return _F8, _F4 if single else _F8


def _real(dt):
    return _F4 if dt is _C8 else _F8 if dt is _C16 else dt


def _complex(dt):
    return _C8 if dt is _F4 else _C16 if dt is _F8 else dt


def _need_matrices(a):
    if a.ndim < 2:
        raise LinAlgError(f"{a.ndim}-dimensional array given. Array must be at least two-dimensional")


def _need_square(a):
    shape = a.shape
    if len(shape) < 2:
        _need_matrices(a)
    if shape[-1] != shape[-2]:
        raise LinAlgError("Last 2 dimensions of the array must be square")


def _need_2d(*arrays):
    for a in arrays:
        if a.ndim != 2:
            raise LinAlgError(f"{a.ndim}-dimensional array given. Array must be two-dimensional")


def _need_finite(a):
    if not np.isfinite(a).all():
        raise LinAlgError("Array must not contain infs or NaNs")


# ---------------------------------------------------------------- calls to LAPACK

_BIG = 1 << 15          # from this many bytes of matrices on, other threads may run Python while LAPACK works


def _natives():
    """The functions of the compiled code that CPython calls directly."""
    get = _ct.PyDLL(_core._lib._name).pyx_natives
    get.restype, get.argtypes = _ct.py_object, [_ct.c_int64] * 2
    sample = np._n_new((1,), _F8._t)
    return get(id(sample), np._f_address(sample))


_address, _aim, _call, _ = _natives()
# what _call does, by number; of the first four there is a way to call them that lets other threads run Python
_STACK, _DETERMINANTS, _COMPLEX_DETERMINANTS, _GEMM = range(4)
_DOTS, _ONE_BY_ONE, _GEMV, _AXPY, _LENGTH, _CLEAR_TRIANGLE, _EIGENVALUES, _EIGENVECTORS = range(4, 12)
_free = [_ct.CFUNCTYPE(_ct.c_int64, *[_ct.c_int64] * count)(_core.entry(which)) for which, count in enumerate((3, 7, 7, 13))]


def _compute(which, big, *args):
    return _free[which](*args) if big else _call(which, *args)


@_functools.lru_cache(maxsize=None)
def _routine(name):
    """Where LAPACK's routine `name` is. These are the versions with 64-bit whole numbers, the ones NumPy is linked to."""
    return _ct.cast(_accelerate[name + "$NEWLAPACK$ILP64"], _ct.c_void_p).value


class _At(int):
    """An address in a _Room, an argument that LAPACK is to be given as it is. It keeps the memory alive."""


class _Room:
    """Memory for LAPACK, in parts that lie one after the other as NumPy lays them out. That is not for
    tidiness: Accelerate takes other paths for data that starts on 16 bytes, and they round differently."""

    def __init__(self, **sizes):
        self.bytes = sum(sizes.values())
        memory = _ct.create_string_buffer(self.bytes + 64)
        at = _ct.addressof(memory) + 63 & -64
        for name, size in sizes.items():
            place = _At(at)
            place.memory = memory
            setattr(self, name, place)
            at += size

    def first(self, name, kind=_ct.c_double):
        return int(kind.from_address(getattr(self, name)).value)


class _Call:
    """A LAPACK routine with its arguments and all its memory, for matrices of one size: made once, used again.

    An argument is a letter, a whole number (LAPACK is given where a copy of either is) or an address in a
    _Room; the last, `info`, is added here. `into` and `out` say what is copied to that memory before a call
    and away from it after: (address, lines, numbers in a line, bytes of a number; negative: an identity
    matrix is put there). LAPACK's matrices have their columns one after the other, so a line of one is a
    column. `check`: how many doubles of the first matrix have to be finite, for the routines that may not
    come back from an inf."""

    def __init__(self, name, *args, into=(), out=(), check=0):
        self.cells = (_ct.c_int64 * 84)()
        self.base = _ct.addressof(self.cells)
        cells = self.cells
        for i, a in enumerate(args):
            if type(a) is _At:
                cells[i] = a
            else:
                cells[i] = self.base + (16 + i) * 8
                cells[16 + i] = ord(a) if type(a) is str else a
        cells[len(args)] = self.base + 31 * 8
        for i, move in enumerate((*into, *out)):
            cells[32 + i * 8:36 + i * 8] = move
        cells[80:84] = _routine(name), len(into), len(out), check
        self.held = args
        self.flag = _ct.create_string_buffer(1)
        self.flag_at = _ct.addressof(self.flag)
        self.big = sum(lines * n * abs(size) for _, lines, n, size in into)

    def run(self, count=1):
        """Calls it for each matrix of the stacks aimed at; returns where it failed: a byte for each matrix, or None."""
        if count == 1:
            return b"\1" if _compute(_STACK, self.big > _BIG, self.base, 1, self.flag_at) else None
        failed = _ct.create_string_buffer(_b.max(count, 1))
        bad = _compute(_STACK, self.big * count > _BIG, self.base, count, _ct.addressof(failed))
        return failed.raw[:count] if bad else None

    def ask(self):
        """Calls it as it is, with nothing copied: how LAPACK is asked what workspace it would like."""
        self.cells[81:84] = 0, 0, 0
        self.run()


_idle = {}          # one call that is not in use for each way of making one: (function, its arguments)


def _take(key):
    """The call that key[0](*key[1:]) makes, or the one left from before."""
    return _idle.pop(key, None) or key[0](*key[1:])


def _leave(key, call):
    """Keeps a call for the next time: small ones by the hundred, and one large one."""
    if call.big >= 1 << 20 or len(_idle) > 200:
        for other, kept in list(_idle.items()):
            if kept.big >= 1 << 20 or len(_idle) > 200:
                _idle.pop(other, None)
    if call.big < 1 << 26:
        _idle[key] = call


def _lapack(key, count, turned, *arrays):
    """Has LAPACK do `count` matrices. `arrays` are what is copied to its memory and away from it, in the order the call
    was made with; those whose bit in `turned` is set are matrices as NumPy has them, the others rows of numbers."""
    call = _take(key)
    _aim(call.base, turned, *arrays)
    failed = call.run(count)
    _leave(key, call)
    return failed


def _check(failed, message):
    if failed:
        raise LinAlgError(message)


def _like(work, *shape):
    """New arrays for LAPACK's answers."""
    return np._n_new(shape, work._t)


def _ready(a, work):
    """(a as dtype `work` with at most one dimension ahead of its matrices, how many matrices)."""
    if a.dtype is not work:
        a = np._n_cast(a, work._t)
    if a.ndim == 2:
        return a, 1
    if a.ndim > 3:
        a = a.reshape((_math.prod(a.shape[:-2]),) + a.shape[-2:])
    return a, a.shape[0]


def _given(x, shape, result):
    """An answer in its shape, as dtype `result`; a single number as a scalar."""
    if x.dtype is not result:
        x = x.astype(result)
    if x.shape == shape:
        return x
    return x.reshape(shape) if shape else x[0]


def _letter(work):
    """What LAPACK's names start with for this kind of number."""
    return "z" if work is _C16 else "d"


def _largest(x, axis=-1, keepdims=False):
    """The largest along an axis of numbers that are not negative; 0 where there are none."""
    if x.shape[axis]:
        return x.max(axis=axis, keepdims=keepdims)
    return x.sum(axis=axis, keepdims=keepdims)


# ---------------------------------------------------------------- products
# np.matmul and np.dot as NumPy does them for floats and complex numbers: which routine of BLAS is
# called depends on the shapes and on how the numbers lie in memory, and each rounds in its own way.

_ROWS, _COLUMNS, _NO_TRANS, _TRANS = 101, 102, 111, 112
_ONES = {t: (_ct.c_float * 4 if t == 12 else _ct.c_double * 4)(1) for t in (10, 11, 12, 13)}    # a complex 1 and a 0


def _blas_kind(a, b):
    """The dtype to multiply a and b as, when BLAS does that; else None."""
    dt = a.dtype if a.dtype is b.dtype else np.result_type(a.dtype, b.dtype)
    return dt if 10 <= dt._t < 14 else None


class _Table:
    """Addresses for the compiled loops, which are given where this table is."""

    def __init__(self, *addresses):
        self.memory = (_ct.c_int64 * len(addresses))(*addresses)
        self.at = _ct.addressof(self.memory)


def _places(a, core, ahead):
    """(a table with the address of each matrix (or row: the last `core` dimensions) of `a` in a stack of shape
    `ahead`, the steps inside one)."""
    if not ahead:
        return _Table(_address(a)), a.strides
    if a.shape[:a.ndim - core] != ahead:
        a = np._stretch(a, ahead + a.shape[a.ndim - core:])
    at = np.array([_address(a)], dtype=np.int64)
    for n, step in zip(ahead, a.strides):
        at = (at[:, None] + np.arange(n) * step).reshape(-1)
    table = _Table()
    table.memory, table.at = at, _address(at)
    return table, a.strides[len(ahead):]


def _fits(slow, fast, across, size):
    """Can BLAS read a matrix with these steps, its rows `across` numbers long?"""
    return fast == size and slow % size == 0 and slow // size >= across


def matmul(x1, x2, /):
    """The matrix product."""
    a, b = np.asarray(x1), np.asarray(x2)
    work = _blas_kind(a, b) if a.ndim and b.ndim else None
    if work is None:
        return np._multiplied(a, b) if a.ndim and b.ndim else np.matmul(a, b)
    a, b = a.astype(work, copy=False), b.astype(work, copy=False)
    row, column = a.ndim == 1, b.ndim == 1
    if row:
        a = a[None, :]
    if column:
        b = b[:, None]
    (m, n), p, size = a.shape[-2:], b.shape[-1], work.itemsize
    if b.shape[-2] != n:
        raise ValueError("matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature "
                         f"(n?,k),(k,m?)->(n?,m?) (size {b.shape[-2]} is different from {n})")
    ahead = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    out = np.zeros(ahead + (m, p), dtype=work)
    if out.size and n:
        _multiply(a, b, out, ahead, work, size)
    shape = ahead + (() if row else (m,)) + (() if column else (p,))
    return out.reshape(shape) if shape else out.reshape(-1)[0]


def _multiply(a, b, out, ahead, work, size):
    (m, n), p, kind = a.shape[-2:], b.shape[-1], work._t
    if m > 1 and n > 1 and p > 1:           # BLAS reads matrices whose rows or columns are without gaps
        a, b = (x if _fits(*x.strides[-2:], x.shape[-1], size) or _fits(*x.strides[:-3:-1], x.shape[-2], size)
                else _without_gaps(x) for x in (a, b))
    (xs, (am, an)), (ys, (bn, bp)) = _places(a, 2, ahead), _places(b, 2, ahead)
    count, one, z = _math.prod(ahead), _ct.addressof(_ONES[kind]), _address(out)
    px, py = xs.at, ys.at
    a_rows, b_rows = _fits(am, an, n, size), _fits(bn, bp, p, size)
    a_fits, b_fits = a_rows or _fits(an, am, m, size), b_rows or _fits(bp, bn, n, size)
    if m == 1 and p == 1:
        an, bn = (an, bn) if n > 1 else (0, 0)
        _call(_DOTS, kind, 0, px, an, py, bn, n, z, count)
    elif n > 1 and m == 1 and b_fits and _fits(an, size, 1, size):
        columns = _fits(bp, bn, n, size)
        _call(_GEMV, kind, _COLUMNS if columns else _ROWS, _TRANS, n, p, py, (bp if columns else bn) // size, px, an // size,
                   z, p * size, count, one)
    elif n > 1 and p == 1 and a_fits and _fits(bn, size, 1, size):
        _call(_GEMV, kind, _COLUMNS if a_rows else _ROWS, _TRANS, n, m, px, (am if a_rows else an) // size, py, bn // size,
                   z, m * size, count, one)
    elif m == 1 or n == 1 or p == 1:
        _call(_ONE_BY_ONE, kind, px, am, an, py, bn, bp, z, m, n, p, count)
    else:
        _compute(_GEMM, m * n * p * count > _BIG, kind, _NO_TRANS if a_rows else _TRANS, _NO_TRANS if b_rows else _TRANS, m, p, n,
                   px, (am if a_rows else an) // size, py, (bn if b_rows else bp) // size, z, count, one)


def _without_gaps(x):
    """A copy of the matrices in x, row by row or column by column, whichever they are nearer to."""
    if abs(x.strides[-2]) < abs(x.strides[-1]):
        return x.swapaxes(-1, -2).copy().swapaxes(-1, -2)
    return x.copy()


def _dot(a, b, out=None):
    """np.dot, which chooses in its own way."""
    a, b = np.asarray(a), np.asarray(b)
    work = _blas_kind(a, b)
    if work is None or not 0 < a.ndim < 3 or not 0 < b.ndim < 3:
        return np.dot(a, b, out=out)
    n = a.shape[-1]
    if b.shape[0] != n:
        shapes = [f"({','.join(map(str, x.shape))}{',' if x.ndim == 1 else ''})" for x in (a, b)]
        raise ValueError(f"shapes {shapes[0]} and {shapes[1]} not aligned: {n} (dim {a.ndim - 1}) != {b.shape[0]} (dim 0)")
    a, b = (x if min(x.strides) > 0 else _row(x) if x.ndim == 1 else x.copy() for x in (a.astype(work, copy=False), b.astype(work, copy=False)))
    shape, size, kind = a.shape[:-1] + b.shape[1:], work.itemsize, work._t
    done = np.zeros(shape or (1,), dtype=work)
    if done.size and n:
        z = _address(done)
        if a.size == 1 or b.size == 1:
            many, single = (b, a) if a.size == 1 else (a, b)
            if many.size == 1:
                done[...] = _times(many, single, work)
            else:
                _call(_AXPY, kind, many.size, _address(single), _address(many), max(
                    st for st, length in zip(many.strides, many.shape) if length > 1) // size, z)
        elif (a.ndim == 1 or a.shape[0] == 1) and (b.ndim == 1 or b.shape[1] == 1):
            _dot_into(kind, a, b, n, z)
        elif b.ndim == 1 or (b.shape[1] == 1 and n > 1):
            _gemv_into(kind, _NO_TRANS, a, b, b.strides[0] // size, z, size)
        elif a.ndim == 1 or a.shape[0] == 1:
            _gemv_into(kind, _TRANS, b, a, a.strides[-1] // size, z, size)
        else:
            (x, tx, lda), (y, ty, ldb) = _side(a, size), _side(b, size)
            table = _Table(_address(x), _address(y))
            px = table.at
            _compute(_GEMM, done.size * n > _BIG, kind, tx, ty, a.shape[0], b.shape[1], n, px, lda, px + 8, ldb, z, 1, _ct.addressof(_ONES[kind]))
    done = done if shape else done[0]
    if out is None:
        return done
    out[...] = done
    return out


def _times(x, y, work):
    """The product of two single numbers as NumPy's C code has it."""
    plain = np.multiply(x.reshape(-1), y.reshape(-1))
    if work.kind != "c":
        return plain[0]
    out = np.zeros(1, dtype=work)
    table, size = _Table(_address(y), _address(x)), work.itemsize
    place = table.at
    _call(_ONE_BY_ONE, work._t, place, size, size, place + 8, size, size, _address(out), 1, 1, 1, 1)
    for part, first in ((out.real, plain.real), (out.imag, plain.imag)):        # (that loop adds to 0, which takes the sign off a zero)
        if part[0] == 0:
            part[0] = first[0]
    return out[0]


def _dot_into(kind, a, b, n, z):
    table = _Table(_address(a), _address(b))
    place = table.at
    _call(_DOTS, kind, 0, place, a.strides[-1], place + 8, b.strides[0], n, z, 1)


def _side(x, size):
    """A matrix as gemm reads it: (x or a copy of it, is it column by column, the step from one row or column to the next)."""
    m, n = x.shape
    if x.strides == (size, m * size) and m > 1 and n > 1:
        return x, _TRANS, m
    if x.strides != (n * size, size):
        x = x.copy()
    return x, _TRANS if m == 1 or n == 1 else _NO_TRANS, m if m == 1 or n == 1 else n


def _gemv_into(kind, trans, matrix, vector, step, z, size):
    m, n = matrix.shape
    columns = matrix.strides == (size, m * size)
    if not columns and matrix.strides != (n * size, size):
        matrix = matrix.copy()
    table = _Table(_address(matrix), _address(vector))
    place = table.at
    _call(_GEMV, kind, _COLUMNS if columns else _ROWS, trans, m, n, place, m if columns else n, place + 8, step, z, 0, 1,
               _ct.addressof(_ONES[kind]))


# ---------------------------------------------------------------- systems of equations and inverses

def _shapes_message(*shapes):
    """The end of what NumPy says when the stacks of two arguments do not go together: what each was read as."""
    def dims(shape, core):
        return "(" + ",".join([str(n) for n in shape] + ["newaxis"] * core) + ("," if len(shape) + core == 1 else "") + ")"
    parts = " ".join(f"{dims(shape, 0)}->{dims(shape[:len(shape) - core], len(asked))}" for shape, core, asked in shapes)
    return f"operands could not be broadcast together with remapped shapes [original->remapped]: {parts}"


def _stacked(a, b, core):
    """The dimensions ahead of the matrices `a` and of `b`, whose last `core` dimensions are its own, broadcast together."""
    try:
        return np.broadcast_shapes(a.shape[:-2], b.shape[:b.ndim - core])
    except ValueError:
        asked = b.shape[b.ndim - core:]
        what = _shapes_message((a.shape, 2, asked), (b.shape, core, asked))
        wanted = ",".join(str(n) for n in asked) + ("," if core == 1 else "")
        raise ValueError(f"{what}  and requested shape ({wanted})") from None


def solve(a, b):
    """The x for which a @ x = b."""
    a = np._native(a)
    _need_square(a)
    b = np._native(b)
    work, result = _kinds(a, b)
    vector = b.ndim == 1
    n = a.shape[-1]
    name, signature = ("solve1", "(m,m),(m)->(m)") if vector else ("solve", "(m,m),(m,n)->(m,n)")
    if b.ndim == 0:
        raise ValueError(f"solve: Input operand 1 does not have enough dimensions (has 0, gufunc core with signature {signature} requires 2)")
    if b.shape[0 if vector else -2] != n:
        raise ValueError(f"{name}: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature "
                         f"{signature} (size {b.shape[0 if vector else -2]} is different from {n})")
    ahead = a.shape[:-2]
    if vector:
        b = b[:, None]
    elif b.shape[:-2] != ahead:
        ahead = _stacked(a, b, 2)
        a, b = (x if x.shape[:-2] == ahead else np._stretch(x, ahead + x.shape[-2:]) for x in (a, b))
    x = _like(work, *ahead, n, b.shape[-1])
    if x.size:
        a, count = _ready(a, work)
        b, _ = _ready(b, work)
        _check(_lapack((_gesv, _letter(work), n, b.shape[-1], False), count, 7, a, b, _ready(x, work)[0]), _SINGULAR)
    return _given(x, ahead + (n,) if vector else x.shape, result)


def _gesv(letter, n, rights, identity):
    """Solves a x = b. `identity`: b is not given but is the identity matrix."""
    size = 16 if letter == "z" else 8
    room = _Room(a=n * n * size, b=n * rights * size, pivots=n * 8)
    return _Call(letter + "gesv", n, rights, room.a, n, room.pivots, room.b, n,
                 into=((room.a, n, n, size), (room.b, rights, n, -size if identity else size)), out=((room.b, rights, n, size),))


def _inverses(a, work):
    """The inverses of the matrices in `a`, and where there was none."""
    n = a.shape[-1]
    out = _like(work, *a.shape)
    if not out.size:
        return out, None
    a, count = _ready(a, work)
    return out, _lapack((_gesv, _letter(work), n, n, True), count, 7, a, a, _ready(out, work)[0])


def inv(a):
    """The matrix that gives the identity when multiplied by a."""
    a = np._native(a)
    _need_square(a)
    work, result = _kinds(a)
    out, failed = _inverses(a, work)
    _check(failed, _SINGULAR)
    return _given(out, a.shape, result)


def tensorsolve(a, b, axes=None):
    """The x for which tensordot(a, x, x.ndim) = b."""
    a, b = np._native(a), np._native(b)
    nd = a.ndim
    if axes is not None:
        order = list(range(nd))
        for k in axes:
            order.remove(k)
            order.insert(nd, k)
        a = a.transpose(order)
    shape = a.shape[-(nd - b.ndim):]
    n = _math.prod(shape)
    if a.size != n ** 2:
        raise LinAlgError("Input arrays must satisfy the requirement " + " " * 12
                          + "prod(a.shape[b.ndim:]) == prod(a.shape[:b.ndim])")
    return solve(a.reshape(n, n), b.ravel()).reshape(shape)


def tensorinv(a, ind=2):
    """The inverse of `a` for tensordot(a, b, ind)."""
    a = np._native(a)
    if ind <= 0:
        raise ValueError("Invalid ind argument.")
    return inv(a.reshape(_math.prod(a.shape[ind:]), -1)).reshape(a.shape[ind:] + a.shape[:ind])


def matrix_power(a, n):
    """`a` multiplied by itself n times; its inverse, for a negative n."""
    a = np._native(a)
    _need_square(a)
    try:
        n = _operator.index(n)
    except TypeError as e:
        raise TypeError("exponent must be an integer") from e
    if n == 0:
        out = np.empty(a.shape, a.dtype)
        out[...] = np.eye(a.shape[-2], dtype=a.dtype)
        return out
    if n < 0:
        a, n = inv(a), -n
    if n == 3:
        return matmul(matmul(a, a), a)
    power = result = None
    while n > 0:
        power = a if power is None else matmul(power, power)
        n, odd = divmod(n, 2)
        if odd:
            result = power if result is None else matmul(result, power)
    return result


# ---------------------------------------------------------------- factorisations

def cholesky(a, /, *, upper=False):
    """The triangular matrix whose product with its conjugate transpose is a."""
    a = np._native(a)
    _need_square(a)
    work, result = _kinds(a)
    out = _like(work, *a.shape)
    if out.size:
        a, count = _ready(a, work)
        n = a.shape[-1]
        _check(_lapack((_potrf, _letter(work), n, "U" if upper else "L"), count, 3, a, _ready(out, work)[0]), _NOT_POSITIVE)
        _call(_CLEAR_TRIANGLE, _address(out), n, n, count, work.itemsize, 1 if upper else 0)
    return _given(out, out.shape, result)


def _potrf(letter, n, uplo):
    size = 16 if letter == "z" else 8
    room = _Room(a=n * n * size)
    a = room.a, n, n, size
    return _Call(letter + "potrf", uplo, n, room.a, n, into=(a,), out=(a,))


def qr(a, mode="reduced"):
    """`a` as the product of a matrix with orthonormal columns and an upper triangular one."""
    if mode not in ("reduced", "complete", "r", "raw"):
        if mode in ("f", "full"):
            _warnings.warn("The 'full' option is deprecated in favor of 'reduced'.\n"
                           "For backward compatibility let mode default.", DeprecationWarning, stacklevel=2)
            mode = "reduced"
        elif mode in ("e", "economic"):
            _warnings.warn("The 'economic' option is deprecated.", DeprecationWarning, stacklevel=2)
            mode = "economic"
        else:
            raise ValueError(f"Unrecognized mode '{mode}'")
    a = np._native(a)
    _need_matrices(a)
    work, result = _kinds(a)
    ahead, (m, n) = a.shape[:-2], a.shape[-2:]
    least = _b.min(m, n)
    raw, tau = _like(work, *ahead, n, m), np.zeros(ahead + (least,), dtype=work)      # LAPACK's matrix is `raw` turned
    if raw.size:
        x, count = _ready(a, work)
        _lapack((_geqrf, _letter(work), m, n), count, 1, x, _ready(raw, work)[0], _ready(tau[..., None, :], work)[0])
    if mode == "raw":
        return _given(raw, raw.shape, result), _given(tau, tau.shape, result)
    factors = raw.swapaxes(-1, -2)
    if mode == "economic":
        return np._n_cast(factors, result._t)
    if mode == "r":
        return _upper(factors[..., :least, :], work, result)
    wide = m if mode == "complete" and m > n else least
    q = _like(work, *ahead, m, wide)
    if q.size:
        x = _ready(raw[..., :wide, :], work)[0] if raw.size else np.zeros((1, 1), dtype=work)
        _lapack((_orgqr, _letter(work), m, n, wide), q.size // (m * wide), 4, x, _ready(tau[..., None, :], work)[0] if least else x,
                _ready(q, work)[0])
    return QRResult(_given(q, q.shape, result), _upper(factors[..., :wide, :], work, result))


def _upper(x, work, result):
    """A copy of the matrices in x with zeros below the diagonal."""
    x = np._n_cast(x, work._t)
    if x.size:
        m, n = x.shape[-2:]
        _call(_CLEAR_TRIANGLE, _address(x), m, n, x.size // (m * n), work.itemsize, 1)
    return _given(x, x.shape, result)


def _geqrf(letter, m, n):
    size, least, name = 16 if letter == "z" else 8, _b.min(m, n), letter + "geqrf"
    room, asked = _Room(a=m * n * size, tau=least * size), _Room(work=16)
    _Call(name, m, n, room.a, m, room.tau, asked.work, -1).ask()
    length = _b.max(1, n, asked.first("work"))
    a = room.a, n, m, size
    return _Call(name, m, n, room.a, m, room.tau, _Room(work=length * size).work, length,
                 into=(a,), out=(a, (room.tau, 1, least, size)))


def _orgqr(letter, m, n, wide):
    size, least, name = 16 if letter == "z" else 8, _b.min(m, n), "zungqr" if letter == "z" else "dorgqr"
    room, asked = _Room(q=wide * m * size, tau=least * size), _Room(work=16)
    _Call(name, m, wide, least, room.q, m, room.tau, asked.work, -1).ask()
    length = asked.first("work") if letter == "z" else _b.max(1, n, asked.first("work"))
    return _Call(name, m, wide, least, room.q, m, room.tau, _Room(work=length * size).work, length,
                 into=((room.q, _b.min(n, wide), m, size), (room.tau, 1, least, size)), out=((room.q, wide, m, size),))


# ---------------------------------------------------------------- eigenvalues

def _geev(a, vectors):
    """(the eigenvalues, the eigenvectors or None) of the matrices in `a`."""
    _need_square(a)
    work, result = _kinds(a)
    n, out = a.shape[-1], _complex(result)
    w = _like(_C16, *a.shape[:-1])
    v = _like(_C16, *a.shape) if vectors else None
    if a.size:
        x, count = _ready(a, work)
        key = _geev_call, _letter(work), n, vectors
        if work is _C16:
            failed = _lapack(key, count, 5, x, _ready(w[..., None, :], _C16)[0], *((_ready(v, _C16)[0],) if vectors else ()))
        else:
            parts, rows = _like(_F8, count, 2, n), _like(_F8, count, n, n) if vectors else None
            failed = _lapack(key, count, 1, x, parts, *((rows,) if vectors else ()))
        if failed:
            _need_finite(a)
            raise LinAlgError(_NO_EIGENVALUES)
        if work is _F8:
            _call(_EIGENVALUES, _address(parts), n, count, _address(w))
            if vectors:
                _call(_EIGENVECTORS, _address(rows), _address(parts), n, count, _address(v))
    return _given(w, w.shape, out), _given(v, v.shape, out) if vectors else None


def _geev_call(letter, n, vectors):
    size, job, name = 16 if letter == "z" else 8, "V" if vectors else "N", letter + "geev"
    square, asked = n * n * size if vectors else 0, _Room(work=16)
    if letter == "z":
        room = _Room(a=n * n * size, w=n * size, v=square, more=2 * n * 8)
        before = "N", job, n, room.a, n, room.w, room.v, n, room.v, n
        after, out = (room.more,), [(room.w, 1, n, size)]
    else:
        room = _Room(a=n * n * size, re=n * size, im=n * size, v=square)
        before = "N", job, n, room.a, n, room.re, room.im, room.v, n, room.v, n
        after, out = (), [(room.re, 2, n, size)]
    if vectors:
        out.append((room.v, n, n, size))
    _Call(name, *before, asked.work, -1, *after).ask()
    length = _b.max(1, asked.first("work"))
    return _Call(name, *before, _Room(work=length * size).work, length, *after, into=((room.a, n, n, size),), out=out, check=n * n * size // 8)


def eigvals(a):
    """The eigenvalues of a square matrix, as complex numbers."""
    return _geev(np._native(a), False)[0]


def eig(a):
    """The eigenvalues and the right eigenvectors (the columns) of a square matrix, as complex numbers."""
    return EigResult(*_geev(np._native(a), True))


def _syevd(a, uplo, vectors):
    uplo = uplo.upper()
    if uplo not in ("L", "U"):
        raise ValueError("UPLO argument must be 'L' or 'U'")
    a = np._native(a)
    _need_square(a)
    work, result = _kinds(a)
    w = _like(_F8, *a.shape[:-1])
    v = _like(work, *a.shape) if vectors else None
    if a.size:
        x, count = _ready(a, work)
        answers = (_ready(w[..., None, :], _F8)[0], _ready(v, work)[0]) if vectors else (_ready(w[..., None, :], _F8)[0],)
        _check(_lapack((_syevd_call, _letter(work), a.shape[-1], vectors, uplo), count, 5, x, *answers), _NO_EIGENVALUES)
    return _given(w, w.shape, _real(result)), _given(v, v.shape, result) if vectors else None


def _syevd_call(letter, n, vectors, uplo):
    wide = letter == "z"
    size, name = 16 if wide else 8, "zheevd" if wide else "dsyevd"
    room, asked = _Room(a=n * n * size, w=n * 8), _Room(work=16, floats=8, whole=8)
    before = "V" if vectors else "N", uplo, n, room.a, n, room.w
    _Call(name, *before, asked.work, -1, *((asked.floats, -1) if wide else ()), asked.whole, -1).ask()
    length, floats, whole = asked.first("work"), asked.first("floats"), asked.first("whole", _ct.c_int64)
    more = _Room(work=length * size, floats=floats * 8, whole=whole * 8)
    a = room.a, n, n, size
    return _Call(name, *before, more.work, length, *((more.floats, floats) if wide else ()), more.whole, whole,
                 into=(a,), out=((room.w, 1, n, 8), a) if vectors else ((room.w, 1, n, 8),))


def eigvalsh(a, UPLO="L"):
    """The eigenvalues of a symmetric or Hermitian matrix, smallest first."""
    return _syevd(a, UPLO, False)[0]


def eigh(a, UPLO="L"):
    """The eigenvalues, smallest first, and the eigenvectors (the columns) of a symmetric or Hermitian matrix."""
    return EighResult(*_syevd(a, UPLO, True))


# ---------------------------------------------------------------- singular values

def _gesdd(a, job):
    """(u, s, vh, where it failed) for a stack of matrices; u and vh are None without vectors.
    `job` is LAPACK's: N for the singular values only, S for the vectors that go with them, A for all."""
    work, _ = _kinds(a)
    ahead, (m, n) = a.shape[:-2], a.shape[-2:]
    least = _b.min(m, n)
    s = _like(_F8, *ahead, least)
    u = vh = None
    if job != "N":
        across, down = (m, n) if job == "A" else (least, least)
        u, vh = _like(work, *ahead, m, across), _like(work, *ahead, down, n)
    if not a.size:
        if job == "A":          # LAPACK leaves these as they were
            u[...], vh[...] = np.eye(m, dtype=work), np.eye(n, dtype=work)
        return u, s, vh, None
    x, count = _ready(a, work)
    vectors = () if job == "N" else (_ready(u, work)[0], _ready(vh, work)[0])
    return u, s, vh, _lapack((_gesdd_call, _letter(work), job, m, n), count, 13, x, _ready(s[..., None, :], _F8)[0], *vectors)


def _gesdd_call(letter, job, m, n):
    size, least, name, wide = 16 if letter == "z" else 8, _b.min(m, n), letter + "gesdd", letter == "z"
    across, down = {"N": (0, 0), "S": (least, least), "A": (m, n)}[job]
    floats = 16 * least * (7 if job == "N" else 5 * least + 5) if wide else 0
    room = _Room(a=m * n * size, s=least * 8, u=across * m * size, vh=n * down * size, floats=floats, whole=8 * least * 8)
    before = job, m, n, room.a, m, room.s, room.u, m, room.vh, _b.max(1, down)
    after, asked = (room.floats, room.whole) if wide else (room.whole,), _Room(work=16)
    _Call(name, *before, asked.work, -1, *after).ask()
    length = _b.max(1, asked.first("work"))
    vectors = ((room.u, across, m, size), (room.vh, n, down, size)) if job != "N" else ()
    return _Call(name, *before, _Room(work=length * size).work, length, *after,
                 into=((room.a, n, m, size),), out=((room.s, 1, least, 8), *vectors), check=m * n * size // 8)


def svd(a, full_matrices=True, compute_uv=True, hermitian=False):
    """`a` as u * s @ vh: the singular values s, largest first, between two matrices with orthonormal columns and rows."""
    a = np._native(a)
    if hermitian:
        if not compute_uv:
            return np.sort(np.absolute(eigvalsh(a)))[..., ::-1]
        s, u = eigh(a)
        signs = np.copysign(1.0, s)
        s = np.absolute(s)
        order = np.argsort(s)[..., ::-1]
        signs, s = np.take_along_axis(signs, order, axis=-1), np.take_along_axis(s, order, axis=-1)
        u = np.take_along_axis(u, order[..., None, :], axis=-1)
        return SVDResult(u, s, (u * signs[..., None, :]).conjugate().swapaxes(-1, -2))
    _need_matrices(a)
    result = _kinds(a)[1]
    u, s, vh, failed = _gesdd(a, "N" if not compute_uv else "A" if full_matrices else "S")
    _check(failed, _NO_SVD)
    s = _given(s, s.shape, _real(result))
    return SVDResult(_given(u, u.shape, result), s, _given(vh, vh.shape, result)) if compute_uv else s


def svdvals(x, /):
    """The singular values of a matrix, largest first."""
    return svd(x, compute_uv=False)


def _values_or_nan(x):
    """The singular values of each matrix of x; nan for a matrix that has an inf or a nan."""
    _, s, _, failed = _gesdd(x, "N")
    _spoil(s, failed, 1)
    return _given(s, s.shape, _real(_kinds(x)[1]))


def _spoil(x, failed, core):
    """Puts nan in the parts of a stack (each of `core` dimensions) where LAPACK failed."""
    if failed:
        x.reshape((len(failed),) + x.shape[x.ndim - core:])[np.array([f == 1 for f in failed])] = np.nan


def cond(x, p=None):
    """How much solving with the matrix x can magnify an error: its norm times that of its inverse."""
    x = np._native(x)
    if x.size == 0 and _math.prod(x.shape[-2:]) == 0:
        raise LinAlgError("cond is not defined on empty arrays")
    if p is None or p in (2, -2):
        _need_matrices(x)
        s = _values_or_nan(x)
        r = s[..., -1] / s[..., 0] if p == -2 else s[..., 0] / s[..., -1]
    else:
        _need_square(x)
        work, result = _kinds(x)
        inverse, failed = _inverses(x, work)
        _spoil(inverse, failed, 2)
        if p == "nuc":
            r = _values_or_nan(x).sum(axis=-1) * _values_or_nan(inverse).sum(axis=-1)
        else:
            r = norm(x, p, axis=(-2, -1)) * norm(inverse, p, axis=(-2, -1))
        r = r.astype(_real(result), copy=False)
    unknown = np.isnan(r)
    if unknown.any():
        unknown = unknown & ~np.isnan(x).any(axis=(-2, -1))
        if r.ndim:
            r[unknown] = np.inf
        elif unknown:
            r = r.dtype.type(np.inf)
    return r


def matrix_rank(A, tol=None, hermitian=False, *, rtol=None):
    """How many singular values of A are larger than `tol`."""
    if rtol is not None and tol is not None:
        raise ValueError("`tol` and `rtol` can't be both set.")
    A = np._native(A)
    if A.ndim < 2:
        return int(not (A == 0).all())
    s = svd(A, compute_uv=False, hermitian=hermitian)
    if tol is None:
        rtol = _b.max(A.shape[-2:]) * np.finfo(s.dtype).eps if rtol is None else np.asarray(rtol)[..., None]
        tol = _largest(s, keepdims=True) * rtol
    else:
        tol = np.asarray(tol)[..., None]
    return (s > tol).sum(axis=-1)


_NOT_GIVEN = type("_NoValueType", (), {"__repr__": lambda self: "<no value>"})()


def pinv(a, rcond=None, hermitian=False, *, rtol=_NOT_GIVEN):
    """The pseudo-inverse of a, from its singular values larger than rcond times the largest."""
    a = np._native(a)
    if rcond is not None and rtol is not _NOT_GIVEN:
        raise ValueError("`rtol` and `rcond` can't be both set.")
    if rcond is None:
        if rtol is _NOT_GIVEN:
            rcond = 1e-15
        elif rtol is None:
            rcond = _b.max(a.shape[-2:]) * np.finfo(a.dtype).eps
        else:
            rcond = rtol
    rcond = np.asarray(rcond)
    if a.size == 0 and _math.prod(a.shape[-2:]) == 0:
        m, n = a.shape[-2:]
        return np.empty(a.shape[:-2] + (n, m), dtype=a.dtype)
    u, s, vh = svd(a.conjugate(), full_matrices=False, hermitian=hermitian)
    large = s > rcond[..., None] * s.max(axis=-1, keepdims=True)
    s = np.where(large, 1 / s, np.zeros(1, dtype=s.dtype))
    return matmul(vh.swapaxes(-1, -2), (u * s[..., None, :]).swapaxes(-1, -2))


# ---------------------------------------------------------------- determinants

def _getrf(letter, n):
    size = 16 if letter == "z" else 8
    room = _Room(a=n * n * size, pivots=n * 8)
    call = _Call(letter + "getrf", n, n, room.a, n, room.pivots, into=((room.a, n, n, size),))
    call.pivots = room.pivots
    return call


def _logs(a, work, *answers):
    """Runs the compiled loop over the determinants of `a`, for the sign, the logarithm and the determinant."""
    x, count = _ready(a, work)
    if not count:
        return
    n = a.shape[-1]
    key = _getrf, _letter(work), n
    call = _take(key)
    _aim(call.base, 1, x)
    sign, log, det = (0 if x is None else _address(x) for x in answers)
    _compute(_COMPLEX_DETERMINANTS if work is _C16 else _DETERMINANTS, call.big * count > _BIG,
             call.base, count, n, call.pivots, sign, log, det)
    _leave(key, call)


def slogdet(a):
    """The sign of the determinant of a and the logarithm of its size."""
    a = np._native(a)
    _need_square(a)
    work, result = _kinds(a)
    ahead = a.shape[:-2]
    sign, log = _like(work, *(ahead or (1,))), _like(_F8, *(ahead or (1,)))
    if a.shape[-1]:
        _logs(a, work, sign, log, None)
    else:
        sign[...], log[...] = 1, 0
    return SlogdetResult(_given(sign, ahead, result), _given(log, ahead, _real(result)))


def det(a):
    """The determinant of a square matrix."""
    a = np._native(a)
    _need_square(a)
    work, result = _kinds(a)
    ahead = a.shape[:-2]
    out = _like(work, *(ahead or (1,)))
    if a.shape[-1]:
        _logs(a, work, None, None, out)
    else:
        out[...] = 1
    return _given(out, ahead, result)


# ---------------------------------------------------------------- least squares

def lstsq(a, b, rcond=None):
    """The x that makes a @ x closest to b: (x, the sums of squares left over, the rank of a, its singular values)."""
    a, b = np._native(a), np._native(b)
    vector = b.ndim == 1
    if vector:
        b = b[:, None]
    _need_2d(a, b)
    (m, n), rights = a.shape, b.shape[-1]
    if m != b.shape[0]:
        raise LinAlgError("Incompatible dimensions")
    work, result = _kinds(a, b)
    if rcond is None:
        rcond = np.finfo(np.float64).eps * _b.max(n, m)
    rcond = np.asarray(rcond)
    if rcond.size != 1:
        raise ValueError("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()")
    least, ldb, size = _b.min(m, n), _b.max(1, m, n), work.itemsize
    y = np.zeros((_b.max(1, rights), ldb), dtype=work)          # LAPACK does not take a b without columns
    if rights and m:
        y[:rights, :m] = b.T
    s = _like(_F8, 1, least)
    if not np.isfinite(a).all():
        raise LinAlgError("SVD did not converge in Linear Least Squares")
    wide, name, lines = work is _C16, _letter(work) + "gelsd", y.shape[0]
    room = _Room(a=m * n * size, b=ldb * lines * size, s=least * 8, rank=8, small=8)
    _ct.c_double.from_address(room.small).value = float(rcond.reshape(-1)[0])
    before = m, n, lines, room.a, _b.max(1, m), room.b, ldb, room.s, room.small, room.rank
    asked = _Room(work=16, floats=8, whole=8)
    _Call(name, *before, asked.work, -1, *((asked.floats,) if wide else ()), asked.whole).ask()
    length, floats = asked.first("work"), asked.first("floats") if wide else 0
    more = _Room(work=length * size, floats=floats * 8, whole=asked.first("whole", _ct.c_int64) * 8)
    call = _Call(name, *before, more.work, length, *((more.floats,) if wide else ()), more.whole,
                 into=((room.a, n, m, size), (room.b, lines, ldb, size)), out=((room.b, lines, ldb, size), (room.s, 1, least, 8)))
    a = _ready(a, work)[0]
    _aim(call.base, 1, a, y, y, s)
    _check(call.run(), "SVD did not converge in Linear Least Squares")
    rank = room.first("rank", _ct.c_int64)
    real = _real(result)
    left = np.array([], dtype=real)
    if rank == n and m > n:
        add = _core.complex_squares if work is _C16 else _core.squares
        left = np.array([add(_address(y) + (i * m + n) * size, m - n) for i in range(rights)], dtype=_F8).astype(real)
    out = y[:rights, :n].T.astype(result) if m else np.zeros((n, rights), dtype=result)
    return out[:, 0] if vector else out, left, np.int32(rank), s[0].astype(real, copy=False)


# ---------------------------------------------------------------- norms

def _in_memory_order(x):
    """All numbers of x in one row, in the order they have in memory (ravel's order K)."""
    strides = x.strides
    return _row(x.transpose(sorted(range(x.ndim), key=lambda d: -abs(strides[d]))))


def _row(x):
    """A copy of the numbers of x in one row that starts on 64 bytes, as NumPy's copies do: Accelerate's dot
    products round differently for other starts."""
    room = np._n_new((x.size + 32,), x.dtype._t)
    first = -_address(room) % 64 // x.itemsize
    out = room[first:first + x.size]
    out[...] = x.reshape(-1)
    return out


def _along(x, axes, reduce, keepdims):
    """reduce(x, axes, keepdims=True) done with x turned to the order it has in memory: the order NumPy adds in."""
    strides = x.strides
    order = sorted(range(x.ndim), key=lambda d: -abs(strides[d]))
    back = [order.index(d) for d in range(x.ndim)]
    out = reduce(x.transpose(order), tuple(back[a] for a in axes)).transpose(back)
    if keepdims:
        return out
    shape = [n for d, n in enumerate(out.shape) if d not in axes]
    return out.reshape(shape) if shape else out.reshape(-1)[0]


def _add(x, axes):
    return x.sum(axis=axes, keepdims=True)


def _add_sizes(x, axes):
    return _add(np.absolute(x), axes)


def _add_squares(x, axes):
    return _add((x.conj() * x).real, axes)


def _of_singular_values(x, rows, columns, reduce):
    return reduce(svd(np.moveaxis(x, (rows, columns), (-2, -1)), compute_uv=False))


def norm(x, ord=None, axis=None, keepdims=False):
    """The size of a vector or a matrix, in the sense of `ord`."""
    x = np.asarray(x)
    if x.dtype._t == 14:
        if x.dtype.char in "gG":
            return np._wide.lengthened(norm(np._wide.to_native(x), ord, axis, keepdims))
        if x.dtype.kind == "O":
            return _norm_of_objects(x, ord, axis, keepdims)
        x = np._wide.to_native(x) if x.dtype._twin is not None else x.astype(float)
    if x.dtype.kind not in "fc":
        x = x.astype(float)
    nd = x.ndim
    if axis is None and (ord is None or (ord in ("f", "fro") and nd == 2) or (ord == 2 and nd == 1)):
        if np._n_ordered(x) is not x:
            x = _in_memory_order(x)
        kind = x.dtype._t
        if kind == 9:           # float16, which BLAS does not have
            x = x.reshape(-1)
            out = np.sqrt(np.dot(x, x))
        else:
            answer = np._n_new((4,), 10 + (kind & 1))
            _call(_LENGTH, kind, _address(x), x.itemsize, x.size, _address(answer))
            out = answer[0]
        return out.reshape(nd * [1]) if keepdims else out
    if axis is None:
        axis = tuple(range(nd))
    elif not isinstance(axis, tuple):
        try:
            axis = (int(axis),)
        except Exception as e:
            raise TypeError("'axis' must be None, an integer or a tuple of integers") from e
    if len(axis) == 1:
        return _vector_norm(x, ord, axis, keepdims)
    if len(axis) == 2:
        return _matrix_norm(x, ord, axis, keepdims)
    raise ValueError("Improper number of dimensions to norm.")


def _norm_of_objects(x, ord, axis, keepdims):
    """The norm of objects that can be multiplied and added."""
    if axis is None and ord in (None, "fro", "f", 2):
        flat = x.ravel(order="K")
        out = np.sqrt(flat.dot(flat))
        return np.asarray(out, dtype=object).reshape(x.ndim * [1]) if keepdims else out
    if x.ndim == 1 and axis is None:
        axis = 0
    if not isinstance(axis, (int, np.integer)):
        if x.ndim == 2 and axis is None and ord in (1, -1, np.inf, -np.inf):
            sums = abs(x).sum(axis=0 if ord in (1, -1) else 1)
            return (sums.max if ord > 0 else sums.min)()
        return norm(x.astype(float), ord, axis, keepdims)
    if ord in (None, 2):
        return np.sqrt(np.add.reduce((x.conj() * x).real, axis=axis, keepdims=keepdims))
    sizes = abs(x)
    if ord in (np.inf, -np.inf):
        return (sizes.max if ord > 0 else sizes.min)(axis=axis, keepdims=keepdims)
    if ord == 0:
        return (x != 0).astype(object).sum(axis=axis, keepdims=keepdims)
    total = np.add.reduce(sizes if ord == 1 else sizes ** ord, axis=axis, keepdims=keepdims)
    return total if ord == 1 else total ** (1 / ord)


def _vector_norm(x, ord, axis, keepdims):
    if isinstance(ord, str):        # the names are for matrices
        raise ValueError(f"Invalid norm order '{ord}' for vectors")
    axis = _axis(axis[0], x.ndim)
    if ord is None or ord == 2:
        return np.sqrt(_along(x, (axis,), _add_squares, keepdims))
    if ord == 0:
        return _along((x != 0).astype(x.real.dtype), (axis,), _add, keepdims)
    if ord == np.inf:
        return _largest(np.absolute(x), axis, keepdims)
    if ord == -np.inf:
        return np.absolute(x).min(axis=axis, keepdims=keepdims)
    if ord == 1:
        return _along(x, (axis,), _add_sizes, keepdims)

    def add_powers(x, axes):
        size = np.absolute(x)
        return _add((size ** ord).astype(size.dtype, copy=False), axes)
    out = _along(x, (axis,), add_powers, keepdims)
    return out ** np.reciprocal(out.dtype.type(ord))


def _matrix_norm(x, ord, axis, keepdims):
    nd = x.ndim
    rows, columns = _axis(axis[0], nd), _axis(axis[1], nd)
    if rows == columns:
        raise ValueError("Duplicate axes given.")
    if ord == 2:
        out = _of_singular_values(x, rows, columns, _largest)
    elif ord == -2:
        out = _of_singular_values(x, rows, columns, lambda s: s.min(axis=-1))
    elif ord == "nuc":
        out = _of_singular_values(x, rows, columns, lambda s: s.sum(axis=-1))
    elif ord in (None, "fro", "f"):
        out = np.sqrt(_along(x, (rows, columns), _add_squares, False))
    elif ord in (1, -1, np.inf, -np.inf):
        add, pick = (rows, columns) if abs(ord) == 1 else (columns, rows)       # adds down one, picks along the other
        sums = _along(x, (add,), _add_sizes, False)
        pick -= pick > add
        out = _largest(sums, pick) if ord > 0 else sums.min(axis=pick)
    else:
        raise ValueError("Invalid norm order for matrices.")
    if keepdims:
        shape = list(x.shape)
        shape[axis[0]] = shape[axis[1]] = 1
        out = out.reshape(shape)
    return out


def _axis(axis, nd):
    axis = _operator.index(axis)
    if not -nd <= axis < nd:
        raise np.exceptions.AxisError(axis, nd)
    return axis % nd


def matrix_norm(x, /, *, keepdims=False, ord="fro"):
    """The norm of each matrix in the last two dimensions of x."""
    return norm(x, axis=(-2, -1), keepdims=keepdims, ord=ord)


def vector_norm(x, /, *, axis=None, keepdims=False, ord=2):
    """The norm of x as vectors: of all of it, or along one or several axes."""
    x = np._native(x)
    shape, nd = x.shape, x.ndim
    if axis is None:
        axes, along, x = range(nd), 0, x.reshape(-1)
    elif isinstance(axis, tuple):
        axes, along = [_axis(a, nd) for a in axis], 0
        if len(set(axes)) != len(axes):
            raise ValueError("repeated axis")
        rest = [d for d in range(nd) if d not in axes]
        x = x.transpose(axes + rest).reshape([_math.prod(shape[d] for d in axes)] + [shape[d] for d in rest])
    else:
        axes, along = (axis,), axis
    out = norm(x, axis=along, ord=ord)
    if keepdims:
        kept = {_axis(a, nd) for a in axes}
        out = out.reshape([1 if d in kept else n for d, n in enumerate(shape)])
    return out


# ---------------------------------------------------------------- products of several matrices, and the rest

def multi_dot(arrays, *, out=None):
    """The product of several matrices, in the order that takes the fewest multiplications."""
    count = len(arrays)
    if count < 2:
        raise ValueError("Expecting at least two arrays.")
    if count == 2:
        return _dot(arrays[0], arrays[1], out=out)
    arrays = [np.asarray(a) for a in arrays]
    row, column = arrays[0].ndim == 1, arrays[-1].ndim == 1
    if row:
        arrays[0] = arrays[0].reshape(1, -1)
    if column:
        arrays[-1] = arrays[-1].reshape(1, -1).T
    _need_2d(*arrays)
    done = _product(arrays, _cuts(arrays), 0, count - 1, out)
    if row and column:
        return done[0, 0]
    return done.ravel() if row or column else done


def _cuts(arrays):
    """For each run of matrices i to j, after which one to cut it in two so that multiplying takes the fewest steps."""
    count = len(arrays)
    sizes = [a.shape[0] for a in arrays] + [arrays[-1].shape[1]]
    if count == 3:
        a, b, c, d = sizes
        return {(0, 2): 1 if a * c * (b + d) < b * d * (a + c) else 0, (0, 1): 0, (1, 2): 1}
    cost, cut = {(i, i): 0.0 for i in range(count)}, {}
    for length in range(1, count):
        for i in range(count - length):
            j = i + length
            cost[i, j] = _math.inf
            for k in range(i, j):
                steps = cost[i, k] + cost[k + 1, j] + sizes[i] * sizes[k + 1] * sizes[j + 1]
                if steps < cost[i, j]:
                    cost[i, j], cut[i, j] = steps, k
    return cut


def _product(arrays, cut, i, j, out=None):
    if i == j:
        return arrays[i]
    k = cut[i, j]
    return _dot(_product(arrays, cut, i, k), _product(arrays, cut, k + 1, j), out=out)


def outer(x1, x2, /):
    """Every product of a number of x1 and one of x2."""
    x1, x2 = np.asarray(x1), np.asarray(x2)
    if x1.ndim != 1 or x2.ndim != 1:
        raise ValueError(f"Input arrays must be one-dimensional, but they are x1.ndim={x1.ndim} and x2.ndim={x2.ndim}.")
    return x1[:, None] * x2[None, :]


def diagonal(x, /, *, offset=0):
    """The diagonal of each matrix in the last two dimensions of x."""
    x = np.asarray(x)
    if x.ndim < 2:
        raise ValueError("diag requires an array of at least two dimensions")
    return np.diagonal(x, offset, axis1=-2, axis2=-1)


def trace(x, /, *, offset=0, dtype=None):
    """The sum of the diagonal of each matrix in the last two dimensions of x."""
    return diagonal(x, offset=offset).sum(axis=-1, dtype=dtype)


def cross(x1, x2, /, *, axis=-1):
    """The cross product of three-dimensional vectors."""
    x1, x2 = np.asarray(x1), np.asarray(x2)
    if x1.shape[axis] != 3 or x2.shape[axis] != 3:
        raise ValueError("Both input arrays must be (arrays of) 3-dimensional vectors, "
                         f"but they are {x1.shape[axis]} and {x2.shape[axis]} dimensional instead.")
    return np.cross(x1, x2, axis=axis)


def tensordot(x1, x2, /, *, axes=2):
    """The sums of products over some axes of x1 and of x2."""
    a, b = np.asarray(x1), np.asarray(x2)
    try:
        of_a, of_b = axes
    except TypeError:
        of_a, of_b = range(-axes, 0), range(axes)
    of_a, of_b = ([x] if isinstance(x, int) else list(x) for x in (of_a, of_b))
    if len(of_a) != len(of_b) or any(a.shape[i] != b.shape[j] for i, j in zip(of_a, of_b)):
        raise ValueError("shape-mismatch for sum")
    of_a, of_b = [i % _b.max(a.ndim, 1) for i in of_a], [j % _b.max(b.ndim, 1) for j in of_b]
    rest_a, rest_b = [i for i in range(a.ndim) if i not in of_a], [j for j in range(b.ndim) if j not in of_b]
    shape_a, shape_b = [a.shape[i] for i in rest_a], [b.shape[j] for j in rest_b]
    n = _math.prod(a.shape[i] for i in of_a)
    left = a.transpose(rest_a + of_a).reshape(_math.prod(shape_a), n)
    right = b.transpose(of_b + rest_b).reshape(n, _math.prod(shape_b))
    return _dot(left, right).reshape(shape_a + shape_b)


def matrix_transpose(x, /):
    """x with its last two dimensions swapped."""
    return np.matrix_transpose(x)


def vecdot(x1, x2, /, *, axis=-1):
    """The dot product along one axis, x1 conjugated."""
    a, b = np.asarray(x1), np.asarray(x2)
    if not a.ndim or not b.ndim:
        return np.vecdot(a, b, axis=axis)
    a, b = np.moveaxis(a, axis, -1), np.moveaxis(b, axis, -1)
    n = a.shape[-1]
    if b.shape[-1] != n:
        raise ValueError("vecdot: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n),(n)->() "
                         f"(size {b.shape[-1]} is different from {n})")
    try:
        ahead = np.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    except ValueError:
        raise ValueError(_shapes_message((a.shape, 1, ()), (b.shape, 1, ())) + "  and requested shape ()") from None
    work = _blas_kind(a, b)
    if work is None:
        return np.vecdot(a, b)
    a, b = a.astype(work, copy=False), b.astype(work, copy=False)
    out = np.zeros(ahead or (1,), dtype=work)
    if out.size and n:
        (xs, (sx,)), (ys, (sy,)) = _places(a, 1, ahead), _places(b, 1, ahead)
        sx, sy = (sx, sy) if n > 1 else (0, 0)
        _call(_DOTS, work._t, 1 if work.kind == "c" else 0, xs.at, sx, ys.at, sy, n, _address(out), out.size)
    return out if ahead else out[0]
