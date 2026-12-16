"""torch.fft, on the transforms of party.numpy's fft.

PyTorch on a Mac and NumPy use the same library for this (pocketfft); PyTorch works in the numbers' own precision.
What it does around the transforms is here: which of its three transforms each function is (complex to complex, real to
complex, complex to real), over which dimensions in which order, and where the factor of `norm` goes.
"""
import math as _math

from . import _ops
from . import _tensor as _t
from ._tensor import Tensor, _made, _np
from ..numpy import _fft as _engine

__all__ = ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft", "fft2", "ifft2", "rfft2", "irfft2", "hfft2", "ihfft2", "fftn", "ifftn", "rfftn", "irfftn",
           "hfftn", "ihfftn", "fftfreq", "rfftfreq", "fftshift", "ifftshift"]


# ---- the three transforms ----------------------------------------------------------------------------

_FORWARD, _BACKWARD, _REAL, _REAL_BACK = range(4)           # the ways of party.numpy's transforms
_GIVES = {"float32": "complex64", "float64": "complex128", "complex64": "float32", "complex128": "float64"}


def _factor(norm, n, a):
    """What the numbers are multiplied by, in their precision: 0 nothing, 1 one over the square root of their number, 2 one over it."""
    if norm == 0:
        return 1.0
    one = _np.float32 if a.dtype.name in ("complex64", "float32") else _np.float64
    return float(one(1) / (one(n) if norm == 2 else one(_np.sqrt(one(n)))))


def _length(a, dims):
    return _math.prod(a.shape[d] for d in dims)


def _along(way, a, d, factor=1.0, n=None):
    """One transform along dimension d, its numbers times `factor`. n: how many numbers a real result has."""
    n = a.shape[d] if n is None else n
    kind = a.dtype if way < _REAL else _np.dtype(_GIVES[a.dtype.name])
    made = _np.empty([(n // 2 + 1 if way == _REAL else n) if i == d else size for i, size in enumerate(a.shape)], kind)
    if made.size:
        _engine._run(_np._ordered(a), made, n, d, way, factor, a.dtype.name in ("complex64", "float32"))
    return made


def _complex_to_complex(t, dims, norm, forward):
    if not dims:
        return t.clone()
    a = t._a
    scale = _factor(norm, _length(a, dims), a)
    for d in dims:
        a, scale = _along(_FORWARD if forward else _BACKWARD, a, d, scale), 1.0
    return _made(a, "FftC2CBackward0", (t,), lambda g: (_complex_to_complex(g, dims, norm, not forward),))


def _real_to_complex(t, dims, norm, onesided):
    a, last = t._a, dims[-1]
    n = a.shape[last]
    made = _along(_REAL, a, last, _factor(norm, _length(a, dims), a))
    for d in dims[:-1]:
        made = _along(_FORWARD, made, d)
    if not onesided and n > 2:
        made = _mirrored(made, dims, n)

    def back(g):
        if onesided and n - g.shape[last] > 0:
            g = _ops.cat([g, _ops.zeros([n - g.shape[last] if i == last else size for i, size in enumerate(g.shape)], dtype=g.dtype)], last)
        return (_t.real(_complex_to_complex(g, dims, norm, False)),)
    return _made(made, "FftR2CBackward0", (t,), back)


def _mirrored(half, dims, n):
    """The whole of a real row's transform from its first half: what is missing is the conjugate of what is there."""
    last = dims[-1]
    rest = half[(slice(None),) * last + (slice(n - n // 2 - 1, 0, -1),)]
    for d in dims[:-1]:
        rest = _np.take(rest, (-_np.arange(half.shape[d])) % half.shape[d], axis=d)
    return _np.concatenate([half, _np.conjugate(rest)], axis=last)


def _complex_to_real(t, dims, norm, n):
    a, last = t._a, dims[-1]
    count = n * _length(a, dims[:-1])
    for d in dims[:-1]:
        a = _along(_BACKWARD, a, d)
    made = _along(_REAL_BACK, a, last, _factor(norm, count, a), n)

    def back(g):
        g = _real_to_complex(g, dims, norm, True)
        twice = n - g.shape[last]
        if twice > 0:
            parts = g.split([1, twice, g.shape[last] - 1 - twice], last)
            g = _ops.cat([parts[0], parts[1] * 2, parts[2]], last)
        return (g,)
    return _made(made, "FftC2RBackward0", (t,), back)


# ---- their arguments -------------------------------------------------------------------------------------

def _norm(norm, forward):
    if norm is None or norm == "backward":
        return 0 if forward else 2
    if norm == "forward":
        return 2 if forward else 0
    if norm == "ortho":
        return 1
    raise RuntimeError(f'Invalid normalization mode: "{norm}"')


def _floats(t, wide=False):
    """t as floats, or as complex numbers when `wide`."""
    d = t.dtype if t.dtype.category >= 2 else _t._STATE["float"]
    if d.name == "float16":
        raise NotImplementedError("Unsupported dtype Half")
    return t.to(d.to_complex() if wide else d)


def _wrapped(d, nd):
    if not -nd <= d < nd:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-nd or -1}, {max(nd - 1, 0)}], but got {d})" if nd else "Dimension specified as -1 but tensor has no dimensions")
    return d % nd


def _sized(t, dims, sizes):
    """t cut, or filled up with zeros, to these sizes."""
    for d, n in zip(dims, sizes):
        have = t.shape[d]
        if have > n:
            t = t.narrow(d, 0, n)
        elif have < n:
            t = _ops.cat([t, _ops.zeros([n - have if i == d else size for i, size in enumerate(t.shape)], dtype=t.dtype)], d)
    return t


def _count(n):
    if n < 1:
        raise RuntimeError(f"Invalid number of data points ({n}) specified")
    return n


def _dims_and_sizes(t, s, dim):
    nd = t.ndim
    s, dim = ((x,) if isinstance(x, int) else x for x in (s, dim))
    if dim is not None:
        dim = [_wrapped(d, nd) for d in dim]
        if len(set(dim)) != len(dim):
            raise RuntimeError("FFT dims must be unique")
    if s is not None:
        if dim is not None and len(dim) != len(s):
            raise RuntimeError("When given, dim and shape arguments must have the same length")
        if len(s) > nd:
            raise RuntimeError(f"Got shape with {len(s)} values but input tensor only has {nd} dimensions.")
        dim = list(range(nd - len(s), nd)) if dim is None else dim
        s = [t.shape[d] if n == -1 else n for n, d in zip(s, dim)]
    else:
        dim = list(range(nd)) if dim is None else dim
        s = [t.shape[d] for d in dim]
    for n in s:
        _count(n)
    return dim, s


def _given(result, out):
    return result if out is None else _t._replace(out, result)


# ---- along one dimension ------------------------------------------------------------------------------------

def _from_real(name, t, n, dim, norm, forward, onesided):
    if t.dtype.category == 3:
        raise TypeError(f"{name} expects a real input tensor, but got {_t._LONG[t.dtype.name]}")
    t, d = _floats(t), _wrapped(dim, t.ndim)
    t = _sized(t, (d,), (_count(t.shape[d] if n is None else n),))
    made = _real_to_complex(t, (d,), _norm(norm, forward), onesided)
    return made if forward else made.conj()


def _to_real(t, n, dim, norm, forward):
    t, d = _floats(t, True), _wrapped(dim, t.ndim)
    size = _count(2 * (t.shape[d] - 1) if n is None else n)
    t = _sized(t, (d,), (size // 2 + 1,))
    return _complex_to_real(t.conj() if forward else t, (d,), _norm(norm, forward), size)


def _either(name, forward):
    def fn(input, n=None, dim=-1, norm=None, *, out=None):
        if input.dtype.category < 3:
            return _given(_from_real(name, input, n, dim, norm, forward, False), out)
        d = _wrapped(dim, input.ndim)
        input = _sized(input, (d,), (_count(input.shape[d] if n is None else n),))
        return _given(_complex_to_complex(input, (d,), _norm(norm, forward), forward), out)
    fn.__name__ = name
    return fn


fft, ifft = _either("fft", True), _either("ifft", False)


def rfft(input, n=None, dim=-1, norm=None, *, out=None):
    return _given(_from_real("rfft", input, n, dim, norm, True, True), out)


def ihfft(input, n=None, dim=-1, norm=None, *, out=None):
    return _given(_from_real("ihfft", input, n, dim, norm, False, True), out)


def irfft(input, n=None, dim=-1, norm=None, *, out=None):
    return _given(_to_real(input, n, dim, norm, False), out)


def hfft(input, n=None, dim=-1, norm=None, *, out=None):
    return _given(_to_real(input, n, dim, norm, True), out)


# ---- along several --------------------------------------------------------------------------------------------

def _several(name, forward):
    def fn(input, s=None, dim=None, norm=None, *, out=None):
        dims, sizes = _dims_and_sizes(input, s, dim)
        return _given(_complex_to_complex(_sized(_floats(input, True), dims, sizes), dims, _norm(norm, forward), forward), out)
    fn.__name__ = name
    return fn


fftn, ifftn = _several("fftn", True), _several("ifftn", False)


def _one_at_least(name, dims):
    if not dims:
        raise RuntimeError(f"{name} must transform at least one axis")


def rfftn(input, s=None, dim=None, norm=None, *, out=None):
    if input.dtype.category == 3:
        raise TypeError(f"rfftn expects a real-valued input tensor, but got {_t._LONG[input.dtype.name]}")
    dims, sizes = _dims_and_sizes(input, s, dim)
    _one_at_least("rfftn", dims)
    return _given(_real_to_complex(_sized(_floats(input), dims, sizes), dims, _norm(norm, True), True), out)


def ihfftn(input, s=None, dim=None, norm=None, *, out=None):
    dims, sizes = _dims_and_sizes(input, s, dim)
    _one_at_least("ihfftn", dims)
    mode = _norm(norm, False)
    made = _real_to_complex(_sized(_floats(input), dims, sizes), dims[-1:], mode, True).conj()
    return _given(_complex_to_complex(made, dims[:-1], mode, False) if len(dims) > 1 else made, out)


def _half_sizes(name, input, s, dim):
    """The dimensions, the sizes the input is brought to, and how long the last dimension is afterwards."""
    dims, sizes = _dims_and_sizes(input, s, dim)
    _one_at_least(name, dims)
    s = (s,) if isinstance(s, int) else s
    last = _count(2 * (input.shape[dims[-1]] - 1) if s is None or s[-1] == -1 else sizes[-1])
    return dims, sizes[:-1] + [last // 2 + 1], last


def irfftn(input, s=None, dim=None, norm=None, *, out=None):
    dims, sizes, last = _half_sizes("irfftn", input, s, dim)
    return _given(_complex_to_real(_sized(_floats(input, True), dims, sizes), dims, _norm(norm, False), last), out)


def hfftn(input, s=None, dim=None, norm=None, *, out=None):
    dims, sizes, last = _half_sizes("hfftn", input, s, dim)
    mode, x = _norm(norm, True), _sized(_floats(input, True), dims, sizes)
    x = _complex_to_complex(x, dims[:-1], mode, True) if len(dims) > 1 else x
    return _given(_complex_to_real(x.conj(), dims[-1:], mode, last), out)


def _two_of(name, general):
    def fn(input, s=None, dim=(-2, -1), norm=None, *, out=None):
        return general(input, s, dim, norm, out=out)
    fn.__name__ = name
    return fn


fft2, ifft2, rfft2, irfft2, hfft2, ihfft2 = (_two_of(f.__name__[:-1] + "2", f) for f in (fftn, ifftn, rfftn, irfftn, hfftn, ihfftn))


# ---- the frequencies, and putting the middle in the middle -------------------------------------------------------

def fftfreq(n, d=1.0, *, out=None, dtype=None, layout=None, device=None, requires_grad=False):
    places = _ops.cat([_ops.arange((n + 1) // 2), _ops.arange(-(n // 2), 0)]).to(dtype or _t._STATE["float"]) * (1.0 / (n * d))
    return _given(places.requires_grad_() if requires_grad else places, out)


def rfftfreq(n, d=1.0, *, out=None, dtype=None, layout=None, device=None, requires_grad=False):
    places = _ops.arange(n // 2 + 1).to(dtype or _t._STATE["float"]) * (1.0 / (n * d))
    return _given(places.requires_grad_() if requires_grad else places, out)


def _all_or(t, dim):
    return list(range(t.ndim)) if dim is None else [_wrapped(d, t.ndim) for d in ((dim,) if isinstance(dim, int) else dim)]


def fftshift(input, dim=None):
    dims = _all_or(input, dim)
    return input.roll([input.shape[d] // 2 for d in dims], dims)


def ifftshift(input, dim=None):
    dims = _all_or(input, dim)
    return input.roll([(input.shape[d] + 1) // 2 for d in dims], dims)
