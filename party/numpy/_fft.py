"""numpy.fft for party.numpy.

NumPy's transforms are those of pocketfft. The ones here take a length apart the
same way and do the same operations on the same twiddle factors, so they give the
same numbers to the last bit, two at a time: the plans are in _fftcore.py (Python
that Party compiles), the passes in _fftcore.s. This file is NumPy's interface on
top: lengths, axes, norms, dtypes and `out`.
"""
import builtins as _b
import ctypes as _ct
import functools as _functools
import operator as _operator
import os as _os
import threading as _threading
import warnings as _warnings
import weakref as _weakref

import party.numpy as np
from party import accel as _accel

__all__ = ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft", "rfftn", "irfftn", "rfft2", "irfft2", "fft2", "ifft2",
           "fftn", "ifftn", "fftshift", "ifftshift", "fftfreq", "rfftfreq"]

_core = _accel.load(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_fftcore.py"))
_F2, _F4, _F8, _C8, _C16 = (np.dtype(name) for name in ("float16", "float32", "float64", "complex64", "complex128"))
_BIG = 1 << 14          # from this many numbers on, other threads may run Python during a transform


def _entries(which, count):
    """One of the compiled transforms, as (called with the interpreter's lock held, called without)."""
    takes = [_ct.c_int64] * count
    return tuple(make(_ct.c_int64, *takes)(_core.entry(which)) for make in (_ct.PYFUNCTYPE, _ct.CFUNCTYPE))


_complex_to_complex, _real_to_complex, _complex_to_real = _entries(4, 12), _entries(5, 11), _entries(6, 11)


def _natives():
    """The functions of the compiled code that CPython calls directly."""
    get = _ct.PyDLL(_core._lib._name).pyx_natives
    get.restype, get.argtypes = _ct.py_object, [_ct.c_int64] * 2
    sample = np._n_new((1,), _F8._t)
    return get(id(sample), np._f_address(sample))


_address, _, _, _simple = _natives()


class _Plan:
    """What the compiled code needs for one length and one kind of number, with the memory one transform at a time uses."""
    __slots__ = ("at", "lock", "__weakref__")

    def __init__(self, n, real, half):
        self.at = _core.plan(n, real, half)
        self.lock = _threading.Lock()
        _weakref.finalize(self, _core.forget, self.at).atexit = False


_plans = {}


def _plan(*key):
    """The plan for (length, bytes of a real number, of real numbers?, for calls without the interpreter's lock?)."""
    plan = _plans.get(key)
    if plan is None:
        if len(_plans) >= 64:
            for old in list(_plans)[:32]:
                _plans.pop(old, None)
        plan = _plans[key] = _Plan(*key[:3])
    return plan


_OTHER_WAY = {"backward": "forward", None: "forward", "ortho": "ortho", "forward": "backward"}


def _swapped(norm):
    """The norm a transform has when it is done in the other direction."""
    try:
        return _OTHER_WAY[norm]
    except KeyError:
        raise _not_a_norm(norm) from None


def _not_a_norm(norm):
    return ValueError(f'Invalid norm value {norm}; should be "backward", "ortho" or "forward".')


@_functools.lru_cache(maxsize=256)
def _factor(n, norm, real):
    """What a transform of n numbers is multiplied by, rounded as NumPy rounds it: as a number of kind `real`."""
    one = np.dtype(real).type
    return float(np.reciprocal(np.sqrt(one(n)) if norm == "ortho" else one(n)))


_FORWARD, _BACKWARD, _REAL, _REAL_BACK = range(4)
_NAMES = {_FORWARD: "fft", _BACKWARD: "ifft", _REAL_BACK: "irfft"}


def _transform(a, n, axis, way, norm, out=None):
    """Transforms of `a` along an axis: of n numbers each, cut off or with zeros added."""
    if a.dtype.char in "gG" and out is None:
        return np._wide.lengthened(_transform(np._wide.to_native(a), n, axis, way, norm))
    if a.ndim > 1 and out is None and np._turned(a, "K") and -a.ndim <= axis < a.ndim:
        return _transform(a.T, n, a.ndim - 1 - axis % a.ndim, way, norm).T
    if n < 1:
        raise ValueError(f"Invalid number of FFT data points ({n}) specified.")
    if way in (_BACKWARD, _REAL_BACK):
        norm = _swapped(norm)
    kind = a.dtype
    real = _F4 if kind is _F4 or kind is _C8 else _F2 if kind is _F2 else _F8
    if norm is None or norm == "backward":
        factor, single = 1.0, False
    elif norm == "ortho" or norm == "forward":
        factor = _factor(n, norm, real.name)
        single = real is _F4 and (kind is _F4) == (way == _REAL)        # else NumPy works in float64 and rounds
    else:
        raise _not_a_norm(norm)
    n = _operator.index(n)
    count = n // 2 + 1 if way == _REAL else n
    nd, shape = a.ndim, a.shape
    if axis != -1 or not nd:
        axis = _operator.index(axis)
        if not -nd <= axis < nd:
            raise np.exceptions.AxisError(axis, nd)
        axis %= nd
    else:
        axis = nd - 1
    if way == _REAL and kind.kind == "c":
        raise TypeError(f"ufunc 'rfft_n_{'odd' if n % 2 else 'even'}' not supported for the input types, and the inputs could "
                        "not be safely coerced to any supported types according to the casting rule ''safe''")
    if way == _REAL_BACK:
        works_in, gives = _C8 if single else _C16, _F4 if single else _F8
        result = real
    else:
        gives = _C8 if single else _C16
        works_in = gives if way != _REAL else _F4 if single else _F8
        result = _C16 if real is _F8 else _C8
    dims = shape[:axis] + (count,) + shape[axis + 1:]
    if out is None:
        z = np._n_new(dims, gives._t)
    else:
        z = _checked(out, dims, axis, gives, _NAMES.get(way) or ("rfft_n_odd" if n % 2 else "rfft_n_even"))
    if kind is not works_in:
        a = np._n_cast(a, works_in._t)
    if z.size:
        if not shape[axis]:
            a = np.zeros(shape[:axis] + (1,) + shape[axis + 1:], dtype=works_in)
        _run(a, z, n, axis, way, factor, single)
    if out is None:
        return z if gives is result else z.astype(result)
    if z is not out:
        out[...] = z
    return out


def _checked(out, dims, axis, gives, name):
    """Where to put a result that is to go to `out`: there, or in a new array when `out` is of another kind."""
    shape = getattr(out, "shape", None)
    if shape is not None and (len(shape) != len(dims) or shape[axis] != dims[axis]):
        raise ValueError("output array has wrong shape.")
    if not isinstance(out, np.ndarray):
        raise TypeError("return arrays must be of ArrayType")
    if not np.can_cast(gives, out.dtype, "same_kind"):
        raise TypeError(f"Cannot cast ufunc '{name}' output from dtype('{gives.name}') to dtype('{out.dtype.name}') "
                        "with casting rule 'same_kind'")
    if shape != dims:
        raise ValueError(f"non-broadcastable output operand with shape {shape} doesn't match the broadcast shape {dims}")
    return out if out.dtype is gives else np._n_new(dims, gives._t)


def _one(a, way):
    """The transform of all of one row of numbers, not scaled or by its length, unless it is long: what is asked for
    most, without the rest. None when it is something else."""
    n = a.size
    if a.ndim != 1 or not 0 < n <= _BIG or a.dtype._t == 14:
        return None
    kind = a.dtype
    narrow = kind is _F4 or kind is _C8 or kind is _F2
    if way == _FORWARD or way == _BACKWARD:
        if way == _BACKWARD and narrow:
            return None
        if kind is not _C16:
            a = np._n_cast(a, 13)
        count, gives = n, 13
    elif way == _REAL:
        if kind is not _F8:
            if kind.kind == "c":
                return None
            a = np._n_cast(a, 11)
        count, gives = n // 2 + 1, 13
    else:
        if kind is not _C16 or n == 1:
            return None
        n = count = 2 * n - 2
        gives = 11
    z = np._n_new((count,), gives)
    _simple(_plan(n, 8, 1 if way >= _REAL else 0, False).at, np._n_ordered(a), z, way, 1.0 if way == _FORWARD or way == _REAL else 1.0 / n)
    return np._n_cast(z, 12) if narrow else z


def _run(a, z, n, axis, way, factor, single):
    """Calls the compiled transform for every row of `a` along an axis."""
    steps, out_steps, shape = a.strides, z.strides, a.shape
    x, to = _address(a), _address(z)
    step, out_step, have = steps[axis], out_steps[axis], shape[axis]
    rows, rest = [1, 0, 0], ()
    if len(shape) > 1:
        rest = _merged([(shape[d], steps[d], out_steps[d]) for d in range(len(shape)) if d != axis and shape[d] != 1])
        if rest:
            rows = rest.pop()
    big = n * rows[0] > _BIG
    plan = _plan(n, 4 if single else 8, 1 if way >= _REAL else 0, big)
    number = (_ct.c_float if single else _ct.c_double)(factor)
    tail = rows[0], rows[1], rows[2], _ct.addressof(number), factor != 1.0
    with plan.lock:
        for at, out_at in _corners(rest):
            if way == _REAL:
                _real_to_complex[big](plan.at, x + at, step, have, to + out_at, out_step, *tail)
            elif way == _REAL_BACK:
                _complex_to_real[big](plan.at, x + at, step, have, to + out_at, out_step, *tail)
            else:
                _complex_to_complex[big](plan.at, x + at, step, have, to + out_at, out_step, *tail, way == _FORWARD)


def _merged(dims):
    """Dimensions (length, step, output step), with neighbours that are one long row in both arrays made one."""
    out = []
    for n, step, out_step in dims:
        if out and out[-1][1] == n * step and out[-1][2] == n * out_step:
            out[-1] = (out[-1][0] * n, step, out_step)
        else:
            out.append((n, step, out_step))
    return out


def _corners(dims):
    """Where each combination of indices of these dimensions is, in both arrays."""
    places = [(0, 0)]
    for n, step, out_step in dims:
        places = [(at + i * step, out_at + i * out_step) for at, out_at in places for i in range(n)]
    return places


# ---------------------------------------------------------------- along one axis

def fft(a, n=None, axis=-1, norm=None, out=None):
    """The discrete Fourier transform along one axis."""
    a = np._native(a)
    if n is None and norm is None and out is None and axis == -1:
        done = _one(a, _FORWARD)
        if done is not None:
            return done
    return _transform(a, a.shape[axis] if n is None else n, axis, _FORWARD, norm, out)


def ifft(a, n=None, axis=-1, norm=None, out=None):
    """The inverse of fft."""
    a = np._native(a)
    if n is None and norm is None and out is None and axis == -1:
        done = _one(a, _BACKWARD)
        if done is not None:
            return done
    return _transform(a, a.shape[axis] if n is None else n, axis, _BACKWARD, norm, out)


def rfft(a, n=None, axis=-1, norm=None, out=None):
    """The transform of real numbers: the first n // 2 + 1 results of fft, the others being their conjugates."""
    a = np._native(a)
    if n is None and norm is None and out is None and axis == -1:
        done = _one(a, _REAL)
        if done is not None:
            return done
    return _transform(a, a.shape[axis] if n is None else n, axis, _REAL, norm, out)


def irfft(a, n=None, axis=-1, norm=None, out=None):
    """The inverse of rfft: n real numbers."""
    a = np._native(a)
    if n is None and norm is None and out is None and axis == -1:
        done = _one(a, _REAL_BACK)
        if done is not None:
            return done
    return _transform(a, (a.shape[axis] - 1) * 2 if n is None else n, axis, _REAL_BACK, norm, out)


def hfft(a, n=None, axis=-1, norm=None, out=None):
    """The transform of a signal whose second half is the conjugate of the first: n real numbers."""
    a = np._native(a)
    if n is None:
        n = (a.shape[axis] - 1) * 2
    return irfft(np.conjugate(a), n, axis, norm=_swapped(norm), out=out)


def ihfft(a, n=None, axis=-1, norm=None, out=None):
    """The inverse of hfft."""
    a = np._native(a)
    if n is None:
        n = a.shape[axis]
    done = rfft(a, n, axis, norm=_swapped(norm), out=out)
    if out is None:
        return np.conjugate(done)
    out[...] = np.conjugate(done)
    return out


# ---------------------------------------------------------------- along several

def _lengths(a, s, axes, back=False):
    """(the length along each axis, the axes) for a transform along several. `back`: the last is for irfft."""
    given = s is not None
    if given:
        s = list(s)
    elif axes is None:
        s = list(a.shape)
    else:
        s = []
        for axis in axes:
            if not -a.ndim <= axis < a.ndim:
                raise IndexError(f"index {axis} is out of bounds for axis 0 with size {a.ndim}")
            s.append(a.shape[axis])
    if axes is None:
        if given:
            _warnings.warn("`axes` should not be `None` if `s` is not `None` (Deprecated in NumPy 2.0). In a future version of "
                           "NumPy, this will raise an error and `s[i]` will correspond to the size along the transformed axis "
                           "specified by `axes[i]`. To retain current behaviour, pass a sequence [0, ..., k-1] to `axes` for an "
                           "array of dimension k.", DeprecationWarning, stacklevel=4)
        axes = list(range(-len(s), 0))
    if len(s) != len(axes):
        raise ValueError("Shape and axes have different lengths.")
    if back and not given:
        s[-1] = (a.shape[axes[-1]] - 1) * 2
    if _b.any(n is None for n in s):
        _warnings.warn("Passing an array containing `None` values to `s` is deprecated in NumPy 2.0 and will raise an error in a "
                       "future version of NumPy. To use the default behaviour of the corresponding 1-D transform, pass the value "
                       "matching the default for its `n` parameter. To use the default behaviour for every axis, the `s` argument "
                       "can be omitted.", DeprecationWarning, stacklevel=4)
    return [a.shape[axis] if n is not None and n == -1 else n for n, axis in zip(s, axes)], axes


def _along(a, s, axes, transform, norm, out):
    a = np._native(a)
    s, axes = _lengths(a, s, axes)
    for n, axis in zip(reversed(s), reversed(axes)):
        a = transform(a, n, axis, norm, out)
    return a


def fftn(a, s=None, axes=None, norm=None, out=None):
    """The transform along several axes, or all of them."""
    return _along(a, s, axes, fft, norm, out)


def ifftn(a, s=None, axes=None, norm=None, out=None):
    """The inverse of fftn."""
    return _along(a, s, axes, ifft, norm, out)


def fft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """The transform along two axes."""
    return _along(a, s, axes, fft, norm, out)


def ifft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """The inverse of fft2."""
    return _along(a, s, axes, ifft, norm, out)


def _rfftn(a, s, axes, norm, out):
    a = np._native(a)
    s, axes = _lengths(a, s, axes)
    a = rfft(a, s[-1], axes[-1], norm, out)
    for n, axis in zip(reversed(s[:-1]), reversed(axes[:-1])):
        a = fft(a, n, axis, norm, out)
    return a


def _irfftn(a, s, axes, norm, out):
    a = np._native(a)
    s, axes = _lengths(a, s, axes, back=True)
    for n, axis in zip(s[:-1], axes[:-1]):
        a = ifft(a, n, axis, norm)
    return irfft(a, s[-1], axes[-1], norm, out)


def rfftn(a, s=None, axes=None, norm=None, out=None):
    """The transform of real numbers along several axes: rfft along the last one, fft along the others."""
    return _rfftn(a, s, axes, norm, out)


def irfftn(a, s=None, axes=None, norm=None, out=None):
    """The inverse of rfftn."""
    return _irfftn(a, s, axes, norm, out)


def rfft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """The transform of real numbers along two axes."""
    return _rfftn(a, s, axes, norm, out)


def irfft2(a, s=None, axes=(-2, -1), norm=None, out=None):
    """The inverse of rfft2."""
    return _irfftn(a, s, axes, norm, out)


# ---------------------------------------------------------------- frequencies

def _shifted(x, axes, half):
    x = np.asarray(x)
    if axes is None:
        axes = tuple(range(x.ndim))
        shift = [half(n) for n in x.shape]
    elif isinstance(axes, (int, np.integer)):
        shift = half(x.shape[axes])
    else:
        shift = [half(x.shape[axis]) for axis in axes]
    return np.roll(x, shift, axes)


def fftshift(x, axes=None):
    """x with the frequency zero moved to the middle."""
    return _shifted(x, axes, lambda n: n // 2)


def ifftshift(x, axes=None):
    """The inverse of fftshift."""
    return _shifted(x, axes, lambda n: -(n // 2))


def _spaced(n, d, device, negative):
    """The frequencies of a transform of n numbers taken every d; `negative`: those of the second half too."""
    if not isinstance(n, (int, np.integer)):
        raise ValueError("n should be an integer")
    each = 1.0 / (n * d)
    if device not in (None, "cpu"):
        raise ValueError(f'Device not understood. Only "cpu" is allowed, but received: {device}')
    if not negative:
        return np.arange(0, n // 2 + 1, dtype=int) * each
    if n < 0:
        raise ValueError("negative dimensions are not allowed")
    out = np.empty(n, dtype=int)
    positive = (n - 1) // 2 + 1
    out[:positive] = np.arange(0, positive, dtype=int)
    out[positive:] = np.arange(-(n // 2), 0, dtype=int)
    return out * each


def fftfreq(n, d=1.0, device=None):
    """The frequency of each result of fft, for numbers taken every d."""
    return _spaced(n, d, device, True)


def rfftfreq(n, d=1.0, device=None):
    """The frequency of each result of rfft, for numbers taken every d."""
    return _spaced(n, d, device, False)
