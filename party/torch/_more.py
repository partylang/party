"""What PyTorch has at its top, on its tensors and in torch.nn.utils beyond the core: functions and methods.

The core (_tensor.py, _ops.py) has what most programs use. Here is the rest: more functions of one number,
more reductions and shapes, windows and the short-time transform, the functions of torch.nn.functional that
torch also has at its top (with other arguments there), re-parametrised modules, and the settings that change
nothing here. The matrices are in _linalg.py, the special functions in _special.py, the transforms in _fft.py.

`install()` puts all of it on party.torch: the functions at its top, the methods on Tensor, the modules.
"""
import builtins as _b
import collections as _collections
import contextlib as _contextlib
import copy as _copy
import functools as _functools
import itertools as _itertools
import math as _math
import sys as _sys
import types as _types
import warnings as _warnings

import party.torch as torch

from . import _fft, _linalg, _ops, _rng, _special
from . import _tensor as _t
from ._linalg import _kinds
from ._ops import _dim, _window, cat, expand, full, stack, zeros, zeros_like
from ._tensor import Tensor, _made, _np, _reduce_to, _wrap, bool_, float32, float64, int32, int64, where

F = torch.nn.functional
_STATE, inf, nan = _t._STATE, _math.inf, _math.nan
_F4, _F8 = _np.dtype("float32"), _np.dtype("float64")


def _given(result, out):
    """The result, put into `out` when the caller gave one."""
    return _linalg._given(result, out)


def _with_out(fn):
    """fn, with the argument `out`."""
    @_functools.wraps(fn)
    def wrapped(*args, out=None, **kwargs):
        return _given(fn(*args, **kwargs), out)
    return wrapped


# ---- item by item ----------------------------------------------------------------------------------------

_two, _pick, _N, _bare = _special._two, _special._pick, _special._N, _special._bare

logit, sinc, lgamma, digamma, erfinv, polygamma, igamma, igammac, i0, xlogy, mvlgamma = (
    _special.logit, _special.sinc, _special.lgamma, _special.digamma, _special.erfinv, _special.polygamma, _special.igamma, _special.igammac,
    _special.i0, _special.xlogy, _special.mvlgamma)

hypot = _two("hypot", _special._hypot, lambda g, a, b, o: g * a / o, lambda g, a, b, o: g * b / o, numbers=False)
copysign = _two("copysign", lambda x, y: _N(_np.copysign(x.a, y.a)), lambda g, a, b, o: g * (o / a).masked_fill(a == 0, 0), lambda g, a, b, o: zeros_like(g))
_next = _two("nextafter", lambda x, y: _N(_np.nextafter(x.a, y.a)), lambda g, a, b, o: where(a != b, g, 0.0), lambda g, a, b, o: zeros_like(g), numbers=False)


def nextafter(input, other, *, out=None):
    for t in (input, other):
        if isinstance(t, Tensor) and t.dtype.category < 2:
            raise NotImplementedError("nextafter not implemented for 'Long'")
    return _next(input, other, out=out)


def _ignoring_nan(name, pick, general, before):
    """fmax and fmin: a number beats what is not one. `before(a, b)`: does a come first?"""
    floats = _two(name, lambda x, y: _N(pick(x.a, y.a)),
                  lambda g, a, b, o: where(a == b, g / 2, g).masked_fill(~(before(a, b) | (a == b) | _not_a_number(b)), 0),
                  lambda g, a, b, o: where(a == b, g / 2, g).masked_fill(before(a, b) | _not_a_number(b), 0), numbers=False)

    def fn(input, other, *, out=None):
        _both_tensors(name, other)
        return (floats if _t.result_type(input, other).category >= 2 else general)(input, other, out=out)
    fn.__name__ = name
    return fn


def _both_tensors(name, other, argument="other"):
    if not isinstance(other, Tensor):
        raise TypeError(f"{name}(): argument '{argument}' (position 2) must be Tensor, not {type(other).__name__}")


def _not_a_number(x):
    return x.isnan() if isinstance(x, Tensor) else x != x


fmax, fmin = _ignoring_nan("fmax", _np.fmax, _t.maximum, lambda a, b: a > b), _ignoring_nan("fmin", _np.fmin, _t.minimum, lambda a, b: a < b)


def _run_length(*arrays):
    """How many numbers PyTorch's innermost loop takes at once: the last dimensions, as far as all operands lie there alike."""
    shape = _np.broadcast_shapes(*[a.shape for a in arrays])
    run, kinds = 1, None
    for back in range(1, len(shape) + 1):
        if shape[-back] == 1:
            continue
        here = [len(a.shape) >= back and a.shape[-back] != 1 for a in arrays]
        if kinds is not None and here != kinds:
            break
        run, kinds = run * shape[-back], here
    return run


def _log_of_two_powers(name, power, power_one, scale, base):
    """log(e^a + e^b), or with 2 for e."""
    power, one, log = _special._sleef(power), _special._libm(power_one), _special._sleef("log1p")

    def odds(power, log, fused):
        def fn(a, b):
            most = _pick((a.a != a.a) | (b.a != b.a), nan, _pick(a.a >= b.a, a, b))
            made = log(power(-abs(a - b)))
            made = most + made if scale == 1.0 else most + made * made.k(scale) if fused else most + +(made * made.k(scale))
            return _pick((a.a == b.a) & _np.isinf(a.a), a, made)
        return fn
    whole, rest = odds(power, log, False), odds(one, _special._log1p, True)      # (the compiler puts a product and a sum together in the second)

    def op(input, other, *, out=None):
        run = _run_length(*[x._a for x in (input, other) if isinstance(x, Tensor)])

        def compute(a, b):
            step = 32 // a.a.itemsize
            if run % step == 0:
                return whole(a, b)
            tail = _np.arange(a.a.size) % run >= run - run % step
            return _special._ways([a, b], (lambda a, b: tail, rest), (None, whole))
        return _two(name, compute, lambda g, a, b, o: g / (1 + base(b - a)), lambda g, a, b, o: g / (1 + base(a - b)), numbers=False)(input, other, out=out)
    op.__name__ = name
    return op


logaddexp = _log_of_two_powers("logaddexp", "exp", "exp", 1.0, _t.exp)
logaddexp2 = _log_of_two_powers("logaddexp2", "exp2", "exp2", 1.0 / _math.log(2), lambda x: _t.pow(2, x))


def _whole(name, pick):
    """A function of two whole numbers."""
    def fn(input, other, *, out=None):
        _both_tensors(name, other)
        d = _t.result_type(input, other)
        if d.category != 1:
            raise NotImplementedError(f'"{name}_cpu" not implemented for \'{_t._LONG[d.name]}\'')
        return _given(_wrap(_np.asarray(pick(_t._operand(input, d), _t._operand(other, d))).astype(d.np)), out)
    fn.__name__ = name
    return fn


gcd, lcm = _whole("gcd", _np.gcd), _whole("lcm", _np.lcm)


@_with_out
def heaviside(input, values):
    _both_tensors("heaviside", values, "values")
    if input.dtype is not values.dtype:
        raise RuntimeError("heaviside is not yet implemented for tensors with different dtypes.")
    if input.dtype.category == 3:
        raise RuntimeError("heaviside is not yet implemented for complex tensors.")
    a = input._a
    return _wrap(_np.where(a == 0, values._a, (a > 0).astype(a.dtype)))


@_with_out
def ldexp(input, other):
    _both_tensors("ldexp", other)
    d = input.dtype if input.dtype.category >= 2 else _STATE["float"]
    if other.dtype.category >= 2:
        return input * _t.pow(2.0, other)
    scale = _wrap(_np.asarray(_special._two_to(other._a)))
    made = (input._a.astype(_F8) * scale._a).astype(d.np)
    return _made(made, "LdexpBackward0", (input,), lambda g: (_reduce_to(g * scale.to(g.dtype), input.shape),))


_Frexp = _kinds("frexp", "mantissa", "exponent")


@_with_out
def frexp(input):
    if input.dtype.category != 2:
        raise RuntimeError("torch.frexp() only supports floating-point dtypes")
    wide = input._a.dtype.name == "float16"
    mantissa, exponent = _special._parted(input._a.astype(_F4) if wide else input._a)
    exponent = _wrap(_np.asarray(exponent).astype("int32"))
    return _Frexp(_made(_np.asarray(mantissa).astype(input._a.dtype), "FrexpBackward0", (input,), lambda g: (g / exponent.exp2(),)), exponent)


@_with_out
def float_power(input, exponent):
    wide = _t.result_type(input, exponent).category == 3
    up = lambda x: x.to(_t.complex128 if wide else float64) if isinstance(x, Tensor) else x
    made = _t.pow(up(input), up(exponent))
    return made


@_with_out
def frac(input):
    if input.dtype.category != 2:
        raise NotImplementedError(f"\"frac\" not implemented for '{_t._LONG[input.dtype.name]}'")
    return _made(_np.asarray(input._a - _np.trunc(input._a)), "FracBackward0", (input,), lambda g: (g,))


@_with_out
def deg2rad(input):
    return _turned(input, "deg2rad", 0.017453292519943295769236907684886)


@_with_out
def rad2deg(input):
    return _turned(input, "rad2deg", 57.295779513082320876798154814105)


def _turned(input, name, scale):
    if input.dtype.category == 3:
        raise NotImplementedError(f"{name} is not supported for complex tensors.")
    return input * scale


def positive(input):
    if input.dtype is bool_:
        raise NotImplementedError("The `+` operator, on a bool tensor is not supported.")
    return input


@_with_out
def angle(input):
    a = input._a
    if input.dtype.category < 3:
        a = a if input.dtype.category == 2 else a.astype(_STATE["float"].np)
        made = _np.where(_np.isnan(a), a, _np.where(a < 0, a.dtype.type(_math.pi), a.dtype.type(0)))
        return _made(made, "AngleBackward0", (input,), lambda g: (zeros_like(input),))
    made = _np.arctan2(_np.ascontiguousarray(a.imag), _np.ascontiguousarray(a.real))

    def back(g):
        size = _np.hypot(_np.ascontiguousarray(a.real), _np.ascontiguousarray(a.imag))
        return (where(input == 0, 0.0, g * input / _wrap(size).pow(2) * 1j),)
    return _made(made, "AngleBackward0", (input,), back, (input,))


@_with_out
def polar(abs, angle):
    _both_tensors("polar", angle, "angle")
    for t in (abs, angle):
        if t.dtype.category != 2:
            raise NotImplementedError(f"Expected both inputs to be Half, Float or Double tensors but got {_t._LONG[abs.dtype.name]} and {_t._LONG[angle.dtype.name]}")
    if abs.dtype is not angle.dtype:
        raise RuntimeError(f"Expected object of scalar type {_t._LONG[abs.dtype.name]} but got scalar type {_t._LONG[angle.dtype.name]} for second argument")
    shape = _np.broadcast_shapes(abs._a.shape, angle._a.shape)
    turn = _N(_np._ordered(angle._a).reshape(-1))
    sine, cosine = (x.a.reshape(angle._a.shape) for x in _special._sin_cos(turn))
    out = _np.zeros(shape, abs.dtype.to_complex().np)
    out.real[...], out.imag[...] = abs._a * cosine, abs._a * sine

    def back(g, o):
        return _reduce_to(_t.real(g.conj() * _linalg._sgn(o)), abs.shape), _reduce_to(_t.real(g.conj() * (o * 1j)), angle.shape)
    return _made(out, "PolarBackward0", (abs, angle), back, keep=True)


@_with_out
def isposinf(input):
    return _wrap(_np.asarray(input._a == inf)) if input.dtype.category >= 2 else zeros(tuple(input.shape), dtype=bool_)


@_with_out
def isneginf(input):
    return _wrap(_np.asarray(input._a == -inf)) if input.dtype.category >= 2 else zeros(tuple(input.shape), dtype=bool_)


def isreal(input):
    return input.imag == 0 if input.dtype.category == 3 else torch.ones(tuple(input.shape), dtype=bool_)


# ---- complex numbers and the marks they carry ----------------------------------------------------------------

@_with_out
def conj_physical(input):
    return input.conj() if input.dtype.category == 3 else input


def _itself(input):
    """What PyTorch does with a conjugate or a negative it has put off; here nothing is put off."""
    return input


resolve_conj = resolve_neg = _itself


def sgn(input, *, out=None):
    """The sign; of a complex number, the number of size 1 with its direction."""
    return _given(_linalg._sgn(input), out) if input.dtype.category == 3 else _t.sgn(input, out=out)


def is_conj(input):
    return False


is_neg = is_inference = is_distributed = is_conj


def imag(input):
    if input.dtype.category < 3:
        raise TypeError("imag is not implemented for tensors with non-complex dtypes.")
    a = input._a
    return _made(_np.imag(a), "ImagBackward0", (input,), lambda g: (_ops.complex(zeros_like(g), g),), view=input)


def view_as_real(input):
    """The real and the imaginary part of each number side by side, in the same memory."""
    if input.dtype.category < 3:
        raise TypeError("view_as_real is only supported for complex tensors")
    a = input._a
    half = input.dtype.to_real()
    seen = _np._n_window(a, 0, list(a.shape) + [2], list(a.strides) + [half.itemsize], half.np._t)
    return _made(seen, "ViewAsRealBackward0", (input,), lambda g: (view_as_complex(g.contiguous()),), view=input)


def view_as_complex(input):
    if input.dtype.category != 2:
        raise NotImplementedError(f"view_as_complex is only supported for half, float and double tensors, but got a tensor of scalar type: {_t._LONG[input.dtype.name]}")
    a = input._a
    if not a.ndim:
        raise RuntimeError("Input tensor must have one or more dimensions")
    if a.shape[-1] != 2:
        raise RuntimeError("Tensor must have a last dimension of size 2")
    if a.strides[-1] != a.itemsize:
        raise RuntimeError("Tensor must have a last dimension with stride 1")
    if _b.any(s % (2 * a.itemsize) for s in a.strides[:-1]):
        raise RuntimeError("Tensor must have a stride divisible by 2 for all but last dimension")
    seen = _np._n_window(a, 0, list(a.shape[:-1]), list(a.strides[:-1]), input.dtype.to_complex().np._t)
    return _made(seen, "ViewAsComplexBackward0", (input,), lambda g: (view_as_real(g.contiguous()),), view=input)


# ---- sums and other reductions ------------------------------------------------------------------------------------

@_with_out
def logcumsumexp(input, dim):
    """The logarithm of the running sum of the exponentials."""
    if input.dtype.category != 2:
        raise NotImplementedError(f"\"logcumsumexp_out_cpu\" not implemented for '{_t._LONG[input.dtype.name]}'")
    d = _dim(dim, input.ndim)
    if not input.ndim or not input.numel():
        return input.clone()
    moved = _np.moveaxis(input._a, d, 0)
    rows, shape = moved.astype(_F8).reshape(moved.shape[0], -1), moved.shape        # (PyTorch adds float32 numbers up as float64)
    total, made = None, _np.zeros(rows.shape, _F8)
    for i, x in enumerate(rows):
        if total is None:
            total = x
        else:
            low, high = _np.minimum(x, total), _np.maximum(x, total)
            total = _np.where((low != high) | _np.isfinite(low) | _np.isnan(low), _np.log1p(_np.exp(low - high)) + high, x)
        made[i] = total
    made = _np.ascontiguousarray(_np.moveaxis(made.reshape(shape), 0, d)).astype(input._a.dtype)

    def back(g, o):
        least = float(_np.finfo(g._a.dtype).min)
        back_up = lambda x: logcumsumexp(x.flip(d), d).flip(d)
        size = g.abs().log()
        up, down = where(g > 0, size, least), where(g < 0, size, least)
        return ((back_up(up - o) + input).exp() - (back_up(down - o) + input).exp(),)
    return _made(made, "LogcumsumexpBackward0", (input,), back, (input,), keep=True)


def _steps_of(y, x, dim):
    """The distances between the points x, so shaped that they go with y."""
    if x.ndim == 1:
        if x.shape[0] != y.shape[dim]:
            raise RuntimeError("trapezoid: There must be one `x` value for each sample point")
        x = x.reshape([-1 if i == dim else 1 for i in range(y.ndim)])
    elif x.ndim < y.ndim:
        x = x.reshape((1,) * (y.ndim - x.ndim) + tuple(x.shape))
    n = x.shape[dim]
    return x.narrow(dim, 1, n - 1) - x.narrow(dim, 0, n - 1)


def _trapezoid_arguments(name, y, x, dx, dim):
    if x is not None and dx is not None:
        raise TypeError(f"{name}() received an invalid combination of arguments")
    if y.dtype is bool_ or x is not None and x.dtype is bool_:
        raise NotImplementedError(f"{name}: received a bool input for `x` or `y`, but bool is not supported")
    return _dim(dim, y.ndim), 1.0 if dx is None else float(dx)


def trapezoid(y, x=None, *, dx=None, dim=-1):
    """The area under the points y by the trapezium rule."""
    d, dx = _trapezoid_arguments("trapezoid", y, x, dx, dim)
    n = y.shape[d]
    if not n:
        return zeros([size for i, size in enumerate(y.shape) if i != d], dtype=y.dtype)
    if x is None:
        return (y.sum(d) - (y.select(d, 0) + y.select(d, -1)) * 0.5) * dx
    return ((y.narrow(d, 0, n - 1) + y.narrow(d, 1, n - 1)) * _steps_of(y, x, d)).sum(d) / 2.0


def trapz(y, x=None, *, dx=None, dim=-1):
    return trapezoid(y, x, dx=dx, dim=dim)


def cumulative_trapezoid(y, x=None, *, dx=None, dim=-1):
    d, dx = _trapezoid_arguments("cumulative_trapezoid", y, x, dx, dim)
    n = _b.max(y.shape[d] - 1, 0)
    both = y.narrow(d, 0, n) + y.narrow(d, y.shape[d] - n, n)
    return (dx / 2.0 * both).cumsum(d) if x is None else (both * _steps_of(y, x, d)).cumsum(d) / 2.0


@_with_out
def renorm(input, p, dim, maxnorm):
    """Each slice along `dim` whose norm is larger than maxnorm, scaled down to it."""
    if p <= 0:
        raise RuntimeError("renorm: non-positive-norm not supported")
    if maxnorm < 0:
        raise RuntimeError(f"renorm: expected maxnorm to be >= 0 but got {maxnorm}")
    if input.ndim < 2:
        raise RuntimeError(f"renorm: input needs at least 2 dimensions, got {input.ndim} dimensions")
    d = _dim(dim, input.ndim)
    rest = [i for i in range(input.ndim) if i != d]
    with _t.no_grad():
        norm = _linalg.vector_norm(_wrap(input._a), p, rest, True)
        made = _wrap(input._a) * where(norm > maxnorm, maxnorm / (norm + 1e-7), 1.0)

    def back(g):
        norm = _linalg.vector_norm(input, p, rest, True)
        part = _linalg._norm_back((input * g).sum(rest, True), input, float(p), norm, rest)
        over = (norm + 1e-7).reciprocal()
        return (where(norm > maxnorm, maxnorm * over * (g - over * part), g),)
    return _made(made._a, "RenormBackward0", (input,), back, (input,))


@_with_out
def histc(input, bins=100, min=0, max=0):
    """How many numbers fall into each of `bins` equal parts of [min, max]."""
    if input.dtype.category != 2:
        raise NotImplementedError(f"\"histogram_cpu\" not implemented for '{_t._LONG[input.dtype.name]}'")
    if bins <= 0:
        raise RuntimeError(f"torch.histc(): bins must be > 0, but got {bins}")
    a = _np._ordered(input._a).reshape(-1)
    low, high = float(min), float(max)
    if low == high and a.size:
        low, high = float(a.min()), float(a.max())
    if not (_math.isfinite(low) and _math.isfinite(high)):
        raise RuntimeError(f"torch.histc(): range of [{low}, {high}] is not finite")
    if low == high:
        low, high = low - 1, high + 1
    if low > high:
        raise RuntimeError("torch.histc(): max must be larger than min")
    kind = a.dtype.type
    low, high = float(kind(low)), float(kind(high))
    a = a[(a >= low) & (a <= high)]
    place = ((a - low) * kind(bins) / kind(kind(high) - kind(low))).astype("int64")
    return _wrap(_np.bincount(_np.minimum(place, bins - 1), minlength=bins).astype(input._a.dtype))


_Histogram, _Histogramdd = _kinds("histogram", "hist", "bin_edges"), _kinds("histogramdd", "hist", "bin_edges")


def histogramdd(input, bins, range=None, weight=None, density=False):
    """How many points (the last dimension) fall into each box of a grid, and the edges of the boxes."""
    if input.dtype.category != 2:
        raise NotImplementedError(f"\"histogram_cpu\" not implemented for '{_t._LONG[input.dtype.name]}'")
    if input.ndim < 2:
        raise RuntimeError("torch.histogramdd: input tensor should have at least 2 dimensions")
    n = input.shape[-1]
    points = _np._ordered(input._a).reshape(-1, n)
    bins = [bins] * n if isinstance(bins, int) else list(bins)
    if len(bins) != n:
        raise RuntimeError(f"torch.histogramdd: the size of bins must be equal to the innermost dimension of the input, but got {len(bins)} and {n}")
    if range is not None and len(range) != 2 * n:
        raise RuntimeError(f"torch.histogramdd: for a {n}-dimensional histogram range should have {2 * n} elements, but got {len(range)}")
    edges, inside, place, shape = [], _np.ones(points.shape[0], "bool"), _np.zeros(points.shape[0], "int64"), []
    for k, b in enumerate(bins):
        column = points[:, k]
        if isinstance(b, Tensor):
            edge = b._a
        else:
            if b <= 0:
                raise RuntimeError("torch.histogramdd(): bins must be > 0")
            low, high = (range[2 * k], range[2 * k + 1]) if range is not None else (float(column.min()), float(column.max())) if column.size else (0.0, 1.0)
            if low > high:
                raise RuntimeError("torch.histogramdd: min should not exceed max")
            if low == high:
                low, high = low - 0.5, high + 0.5
            edge = _ops.linspace(low, high, b + 1, dtype=input.dtype)._a
        edges.append(_wrap(edge))
        count = edge.size - 1
        inside = inside & (column >= edge[0]) & (column <= edge[-1])
        place = place * count + _np.minimum(_np.searchsorted(edge, column, side="right") - 1, count - 1)
        shape.append(count)
    weights = None if weight is None else _np._ordered(weight._a).reshape(-1)[inside]
    made = _np.bincount(place[inside], weights, minlength=_math.prod(shape)).astype(input._a.dtype).reshape(shape)
    made = _wrap(made)
    if density:
        made = made / made.sum()
        for k, edge in enumerate(edges):
            made = made / edge.diff().reshape([-1 if i == k else 1 for i in _b.range(n)])
    return _Histogramdd(made, tuple(edges))


def histogram(input, bins=100, *, range=None, weight=None, density=False, out=None):
    if weight is not None and tuple(weight.shape) != tuple(input.shape):
        raise RuntimeError("torch.histogram(): if weight tensor is provided it should have the same shape as the input tensor")
    made = histogramdd(input.reshape(-1, 1), [bins], range, weight, density)
    return _given(_Histogram(made.hist, made.bin_edges[0]), out)


def cov(input, *, correction=1, fweights=None, aweights=None):
    """How the variables (the rows) vary together."""
    if input.ndim > 2:
        raise RuntimeError(f"cov(): expected input to have two or fewer dimensions but got an input with {input.ndim} dimensions")
    if input.dtype is bool_:
        raise NotImplementedError("cov(): bool dtype is not supported for input")
    x = input.reshape(1, -1) if input.ndim < 2 else input
    n, w = x.shape[1], None
    for name, t, kind in (("fweights", fweights, 1), ("aweights", aweights, 2)):
        if t is None:
            continue
        if t.ndim > 1:
            raise RuntimeError(f"cov(): expected {name} to have one or fewer dimensions but got {name} with {t.ndim} dimensions")
        if t.dtype.category != kind:
            raise RuntimeError(f"cov(): expected {name} to have {'integral' if kind == 1 else 'floating point'} dtype but got {name} with {_t._LONG[t.dtype.name]} dtype")
        if t.numel() != n:
            raise RuntimeError(f"cov(): expected {name} to have the same numel as there are observations in the input but got {t.numel()} != {n}")
        if n and _b.bool((t < 0).any()):
            raise RuntimeError(f"cov(): {name} cannot be negative")
        w = t if w is None else w * t
    total = n if w is None else w.sum()
    if w is not None and not _b.bool(total != 0):
        raise RuntimeError("cov(): weights sum to zero, can't be normalized")
    count = _wrap(_np.asarray(n, "int64")) if w is None else total
    mean = (x if w is None else x * w).sum(1) / count
    if w is None:
        free = n - correction
    elif correction == 0:
        free = total
    elif aweights is None:
        free = total - correction
    else:
        free = 0 if fweights is None and n == 1 and correction == 1 else total - correction * (w * aweights).sum() / total
    if _b.bool(free <= 0):
        _warnings.warn("cov(): degrees of freedom is <= 0. Correction should be strictly less than the number of observations.")
        free = 0
    if n == 1 and (fweights is not None) != (aweights is not None):
        x = zeros_like(x if x.dtype.category >= 2 else x.to(float32))
    else:
        x = x - mean.unsqueeze(1)
    right = (x if w is None else x * w).t()
    right = right.to(x.dtype)
    made = _ops.mm(x, right) if x.dtype.category < 3 else _of_complex(x, right)
    return _t.true_divide(made, free if isinstance(free, Tensor) else _wrap(_np.asarray(free, "int64"))).squeeze()


def _of_complex(x, y):
    """x @ y.conj()"""
    with _t.no_grad():
        made = _ops.mm(_wrap(x._a), _wrap(y._a).conj())
    return _made(made._a, "MmBackward0", (x, y), lambda g: (_ops.mm(g, y.t()), _ops.mm(g.t().conj(), x).t()), (x, y))


def corrcoef(input):
    if input.ndim > 2:
        raise RuntimeError(f"corrcoef(): expected input to have two or fewer dimensions but got an input with {input.ndim} dimensions")
    c = cov(input)
    if not c.ndim:
        return c / c
    d = c.diagonal()
    size = (_t.real(d) if d.dtype.category == 3 else d).sqrt()
    c = c / size.reshape(-1, 1) / size.reshape(1, -1)
    if c.dtype.category == 3:
        return _ops.complex(_t.real(c).clamp(-1, 1), c.imag.clamp(-1, 1))
    return c.clamp(-1, 1)


def _picked(name, input, d, places, keepdim, node):
    """The numbers at `places` (one for each row along d), and the places."""
    values = input.gather(d, places)
    return _ops._pair(name, values if keepdim else values.squeeze(d), places if keepdim else places.squeeze(d))


def mode(input, dim=-1, keepdim=False, *, out=None):
    """The number that occurs most along a dimension (the smallest of several), and the last place it has."""
    d = _dim(dim, input.ndim)
    if not input.ndim:
        return _given(_ops._pair("mode", input.clone(), zeros((), dtype=int64)), out)
    if not input.shape[d]:
        raise IndexError(f"mode(): Expected reduction dim {d} to have non-zero size.")
    moved = _np.moveaxis(input._a, d, -1)
    rows = moved.reshape(-1, moved.shape[-1])
    order = _np.argsort(rows, axis=-1, kind="stable")
    ranked = _np.take_along_axis(rows, order, axis=-1)
    n = rows.shape[-1]
    last = _np.ones(rows.shape, "bool")                 # where a run of equal numbers ends, and how long it is
    last[:, :-1] = ranked[:, 1:] != ranked[:, :-1]
    at = _np.broadcast_to(_np.arange(n), rows.shape)
    before = _np.where(last, at, -1)
    ends = _np.full(rows.shape, -1, "int64")
    ends[:, 1:] = _np.maximum.accumulate(before, axis=-1)[:, :-1]
    best = _np.argmax(_np.where(last, at - ends, 0), axis=-1)
    places = _np.take_along_axis(order, best[:, None], axis=-1).reshape(moved.shape[:-1] + (1,))
    return _given(_picked("mode", input, d, _wrap(_np.ascontiguousarray(_np.moveaxis(places, -1, d))), keepdim, "ModeBackward0"), out)


def nanmedian(input, dim=None, keepdim=False, *, out=None):
    """The median of what is a number."""
    if dim is None:
        a = input._a.reshape(-1)
        good = a[~_np.isnan(a)] if a.dtype.kind == "f" else a
        if not good.size:
            return full((), nan, dtype=input.dtype)
        value = _np.sort(good)[(good.size - 1) // 2]
        return _ops._even(input, _np.asarray(value, a.dtype), tuple(_b.range(input.ndim)), False, "NanmedianBackward0")
    d = _dim(dim, input.ndim)
    if not input.ndim:
        return _given(_ops._pair("nanmedian", input.clone(), zeros((), dtype=int64)), out)
    order = input.argsort(d)
    count = input.isnan().logical_not().sum(d, True) if input.dtype.category >= 2 else full([1 if i == d else n for i, n in enumerate(input.shape)], input.shape[d])
    places = order.gather(d, _t.floor_divide((count - 1).clamp(min=0), 2))
    return _given(_picked("nanmedian", input, d, places, keepdim, "NanmedianBackward0"), out)


@_with_out
def nanquantile(input, q, dim=None, keepdim=False, *, interpolation="linear"):
    if input.dtype not in (float32, float64):
        raise RuntimeError("nanquantile() input tensor must be either float or double dtype")
    if interpolation not in ("linear", "lower", "higher", "midpoint", "nearest"):
        raise RuntimeError(f"nanquantile() interpolation must be one of linear, lower, higher, midpoint or nearest, but got {interpolation}")
    q = q if isinstance(q, Tensor) else torch.tensor(q, dtype=input.dtype)
    if q.dtype is not input.dtype:
        raise RuntimeError("nanquantile() q tensor must be same dtype as the input tensor")
    if not _b.bool(((q >= 0) & (q <= 1)).all()):
        raise RuntimeError("nanquantile() q must be in the range [0, 1] but got " + str(q.tolist()))
    x, d = (input.reshape(-1), 0) if dim is None else (input, _dim(dim, input.ndim))
    ranked = x.sort(d).values.movedim(d, -1)
    row = q.reshape(-1)
    rank = (row * (ranked.isnan().logical_not().sum(-1, True) - 1)).clamp(min=0)
    if interpolation in ("lower", "higher", "nearest"):
        rank = {"lower": _t.floor, "higher": _t.ceil, "nearest": _t.round}[interpolation](rank)
    low = rank.to(int64)
    made = ranked.gather(-1, low)
    if interpolation in ("linear", "midpoint"):
        share = _ops.full_like(rank, 0.5) if interpolation == "midpoint" else rank - low
        made = _t.lerp(made, ranked.gather(-1, rank.ceil().to(int64)), share)
    made = made.movedim(-1, 0) if q.ndim else made.squeeze(-1)
    if keepdim:
        made = made.reshape(tuple(q.shape) + (1,) * input.ndim) if dim is None else made.unsqueeze(d + q.ndim)
    return made


def gradient(input, *, spacing=None, dim=None, edge_order=1):
    """How fast the numbers change along each dimension, from their neighbours on both sides."""
    if edge_order not in (1, 2):
        raise RuntimeError("torch.gradient only supports edge_order=1 and edge_order=2.")
    dims = list(_b.range(input.ndim)) if dim is None else [_dim(d, input.ndim) for d in ((dim,) if isinstance(dim, int) else dim)]
    if len(set(dims)) != len(dims):
        raise RuntimeError("dim appears multiple times in the list of dims")
    if spacing is None or isinstance(spacing, (int, float)):
        spacing = [1.0 if spacing is None else spacing] * len(dims)
    elif isinstance(spacing, Tensor):
        spacing = [spacing.item() if not spacing.ndim else spacing] * len(dims)
    if len(spacing) != len(dims):
        raise RuntimeError("torch.gradient expected spacing to be unspecified, a scalar or it's spacing and dim arguments to have the same length, but got a "
                           f"spacing argument of length {len(spacing)} and a dim argument of length {len(dims)}.")
    made = []
    for d, step in zip(dims, spacing):
        n = input.shape[d]
        if n < edge_order + 1:
            raise RuntimeError("torch.gradient expected each dimension size to be at least edge_order+1")
        at = lambda i, count=1: input.narrow(d, i % n, count)
        if not isinstance(step, Tensor):
            middle = (at(2, n - 2) - at(0, n - 2)) / step / 2 if n > 2 else input.narrow(d, 0, 0) / step
            if edge_order == 1:
                first, last = (at(1) - at(0)) / step, (at(-1) - at(-2)) / step
            else:
                first = (at(0) * -1.5 + at(1) * 2 + at(2) * -0.5) / step
                last = (at(-3) * 0.5 + at(-2) * -2 + at(-1) * 1.5) / step
        else:
            gaps = step.diff(1, 0)
            shape = [-1 if i == d else 1 for i in _b.range(input.ndim)]
            h1, h2 = gaps[:-1], gaps[1:]
            a, b, c = ((-h2 / (h1 * (h1 + h2))).reshape(shape), ((h2 - h1) / (h1 * h2)).reshape(shape), (h1 / (h2 * (h1 + h2))).reshape(shape))
            middle = a * at(0, n - 2) + b * at(1, n - 2) + c * at(2, n - 2) if n > 2 else input.narrow(d, 0, 0) / 1.0
            if edge_order == 1:
                first, last = (at(1) - at(0)) / gaps[0], (at(-1) - at(-2)) / gaps[-1]
            else:
                p, r = gaps[0], gaps[1]
                first = -(2.0 * p + r) / (p * (p + r)) * at(0) + (p + r) / (p * r) * at(1) + -p / (r * (p + r)) * at(2)
                p, r = gaps[-1], gaps[-2]
                last = p / (r * (p + r)) * at(-3) + -(p + r) / (p * r) * at(-2) + (2 * p + r) / (p * (p + r)) * at(-1)
        made.append(cat([first, middle, last], d))
    return tuple(made)


# ---- numbers put and taken by their places ----------------------------------------------------------------------------

def _gathered_up(out, places, values, pick):
    """out[p] = pick(out[p], v) for every place and value, one after the other where a place comes more than once."""
    order = _np.argsort(places, kind="stable")
    ranked = places[order]
    first = _np.searchsorted(ranked, ranked, side="left")
    turn = _np.arange(ranked.size) - first
    for k in _b.range(int(turn.max()) + 1 if turn.size else 0):
        now = order[turn == k]
        at = places[now]
        out[at] = pick(out[at], values[now])
    return out


def _reduced(name, input, d, index, src, reduce, include_self, put, pull):
    """scatter_reduce and index_reduce. `put(t, values)` adds the values at their places to t, `pull(t)` takes what is there."""
    places = put(None, None)                # where each value goes, in the flattened tensor
    flat, values = _np._ordered(input._a).reshape(-1).copy(), _np._ordered(src._a).reshape(-1)
    start = {"prod": 1, "mean": 0, "sum": 0}.get(reduce)
    pick = {"prod": _np.multiply, "amax": _np.maximum, "amin": _np.minimum, "mean": _np.add, "sum": _np.add}[reduce]
    if not include_self and values.size:
        if start is None:
            info = _np.finfo(flat.dtype) if flat.dtype.kind == "f" else None
            start = (-inf if info else _np.iinfo(flat.dtype).min) if reduce == "amax" else (inf if info else _np.iinfo(flat.dtype).max)
        flat[places] = start
    made = _gathered_up(flat, places, values, pick).reshape(input._a.shape)
    ones = _ops.ones_like(input)

    def counted():
        n = put(ones if include_self else zeros_like(input), _ops.ones_like(src))
        return where(n == 0, 1, n)
    if reduce == "mean":
        with _t.no_grad():
            n = counted()
            made = (_wrap(made) / n)._a if input.dtype.category >= 2 else _t.floor_divide(_wrap(made), n)._a

    def back(g, o):
        if reduce in ("mean", "sum"):
            n = counted() if reduce == "mean" else None
            mine, theirs = (g, pull(g)) if n is None else (g / n, pull(g) / pull(n))
        elif reduce == "prod":
            again = lambda t, v: _reduced(name, t, d, index, v, reduce, include_self, put, pull)
            whole = input.masked_fill(input == 0, 1)
            mine = g * again(whole, src) / whole
            zero = src == 0
            alone = zero & (pull(put(zeros_like(input), zero.to(input.dtype))) == 1)
            theirs = where(alone, pull(g * again(input, src.masked_fill(alone, 1))), pull(g * o) / src.masked_fill(zero, 1))
        else:
            here, there = (input == o).to(input.dtype), (src == pull(o)).to(input.dtype)
            share = g / put(here, there)
            mine, theirs = here * share, there * pull(share)
        if not include_self:
            gone = _np.zeros(flat.size, "bool")
            gone[places] = True
            mine = mine.masked_fill(_wrap(gone.reshape(input._a.shape)), 0)
        return mine, theirs
    return _made(made, name, (input, src), back, (input, src), keep=True)


def _reduction(reduce, names):
    if reduce not in names:
        raise RuntimeError(f"reduce argument must be either {', '.join(names[:-1])} or {names[-1]}, got {reduce}.")


def scatter_reduce(input, dim, index, src, reduce, *, include_self=True):
    _reduction(reduce, ("sum", "prod", "mean", "amax", "amin"))
    d = _dim(dim, input.ndim)
    places = _ops._gather_places(input._a.shape or (1,), d, _ops._check_index("scatter_reduce", input, d, index)).reshape(-1)
    if src.ndim and src._a.shape != index._a.shape:
        src = src[tuple(slice(0, n) for n in index.shape)]
    put = lambda t, v: places if t is None else t.scatter_add(d, index, v)
    return _reduced("ScatterReduceBackward0", input, d, index, src, reduce, include_self, put, lambda t: t.gather(d, index))


@_with_out
def index_reduce(input, dim, index, source, reduce, *, include_self=True):
    _reduction(reduce, ("prod", "mean", "amax", "amin"))
    if input.dtype is not source.dtype:
        raise RuntimeError("index_reduce(): self and source expected to have the same dtype, but got (self) " + str(input.dtype) + " and (source) " + str(source.dtype))
    d = _dim(dim, input.ndim)
    if index.numel() and (int(index.min()) < 0 or int(index.max()) >= (input.shape[d] if input.ndim else 1)):
        raise IndexError("index out of range in self")
    places = _ops._rows_at(input, d, index).reshape(-1) if input.ndim else _np.zeros(index.numel(), "int64")
    put = lambda t, v: places if t is None else t.index_add(d, index, v)
    return _reduced("IndexReduceBackward0", input, d, index, source, reduce, include_self, put, lambda t: t.index_select(d, index))


def put(input, index, source, accumulate=False):
    """input with the numbers of source at these places of the flattened tensor."""
    if index.dtype is not int64:
        raise RuntimeError("put_(): Expected a long tensor for index, but got " + _t._LONG[index.dtype.name])
    if source.dtype is not input.dtype:
        raise RuntimeError(f"put_(): self and source expected to have the same dtype, but got self.dtype = {input.dtype} and source.dtype = {source.dtype}")
    if index.numel() != source.numel():
        raise RuntimeError(f"put_(): Expected source and index to have the same number of elements, but got source.numel() = {source.numel()}, index.numel() = {index.numel()}")
    n, a = input.numel(), index._a
    if a.size and (int(a.min()) < -n or int(a.max()) >= n):
        raise IndexError("out of range: tried to access index out of the range of the tensor")
    return _ops._put_at(input, _np._ordered(_np.asarray(a + (a < 0) * n)), source.reshape(tuple(index.shape)), accumulate, "PutBackward0")


@_with_out
def nonzero_static(input, *, size, fill_value=-1):
    """The places of `size` numbers that are not 0, filled up with fill_value."""
    if size < 0:
        raise RuntimeError(f"nonzero_static: 'size' must be an non-negative integer")
    found = _ops.nonzero(input)
    return cat([found[:size], full((_b.max(size - found.shape[0], 0), input.ndim), fill_value, dtype=int64)])


# ---- shapes ---------------------------------------------------------------------------------------------------------------

def as_strided(input, size, stride, storage_offset=None):
    """Any window on the tensor's memory; the gradient of a number that shows in several places is their sum."""
    size, stride = list(size), list(stride)
    if len(size) != len(stride):
        raise RuntimeError("mismatch in length of strides and shape")
    if _b.any(s < 0 for s in stride):
        raise RuntimeError("as_strided: Negative strides are not supported at the moment")
    here = storage_offset_of(input)
    at = here if storage_offset is None else storage_offset
    if at < 0:
        raise RuntimeError(f"Tensor: invalid storage offset {at}")
    reach = at + _b.sum((n - 1) * s for n, s in zip(size, stride)) + 1 if _b.all(size) else 0
    room = _root(input)._a.size
    if reach > room:
        raise RuntimeError(f"setStorage: sizes {size}, strides {stride}, storage offset {at}, and itemsize {input.itemsize} requiring a storage size of "
                           f"{reach * input.itemsize} are out of bounds for storage of size {room * input.itemsize}")
    item, shape, steps = input.itemsize, input._a.shape, input._a.strides

    def back(g):
        mine = _places(shape, [s // item for s in steps], here)
        seen = _places(size, stride, at)
        whole = _ops._add_at(g, (room,), seen)
        return (whole[_wrap(mine)] if mine.size else zeros(tuple(shape), dtype=g.dtype),)
    return _window(input, size, [s * item for s in stride], "AsStridedBackward0", back, (at - here) * item)


def _places(shape, steps, start):
    """Where in memory each number of a window lies, counted in numbers."""
    at = _np.full([1] * len(shape), start, "int64")
    for k, (n, s) in enumerate(zip(shape, steps)):
        at = at + (_np.arange(n) * s).reshape([-1 if i == k else 1 for i in _b.range(len(shape))])
    return _np._ordered(_np.asarray(_np.broadcast_to(at, tuple(shape)) if at.shape != tuple(shape) else at))


def _root(t):
    """The tensor whose memory t is a window on."""
    while t._base is not None:
        t = t._base
    return t


def storage_offset_of(input):
    """How far into its memory a tensor starts, counted in numbers."""
    return (_np._f_address(input._a) - _np._f_address(_root(input)._a)) // input.itemsize


def _into_window(window):
    """The function that puts numbers into a window of a copy: select_scatter from select, and so on."""
    def fn(input, src, *args, **kwargs):
        places = window(_wrap(_np.arange(input.numel()).reshape(tuple(input.shape))), *args, **kwargs)
        if tuple(places.shape) != tuple(src.shape):
            raise RuntimeError(f"expected src to have a size equal to the slice of self. src size = {list(src.shape)}, slice size = {list(places.shape)}")
        return _ops._put_at(input, _np._ordered(places._a), src, node="ScatterBackward0")
    return _with_out(fn)


def _slice(input, dim=0, start=None, end=None, step=1):
    d = _dim(dim, input.ndim)
    if step <= 0:
        raise RuntimeError("slice step must be positive")
    return input[(slice(None),) * d + (slice(start, end, step),)]


select_scatter, slice_scatter = _into_window(_ops.select), _into_window(_slice)
diagonal_scatter = _into_window(_ops.diagonal)
as_strided_scatter = _into_window(lambda t, size, stride, storage_offset=None: as_strided(t, size, stride, storage_offset))


def _copied(view):
    """The function that gives a copy where `view` gives a window: select_copy from select, and so on."""
    def fn(input, *args, **kwargs):
        made = view(input, *args, **kwargs)
        return tuple(x.clone() for x in made) if isinstance(made, tuple) else made.clone()
    return _with_out(fn)


(alias_copy, as_strided_copy, detach_copy, diagonal_copy, expand_copy, narrow_copy, permute_copy, select_copy, slice_copy, split_copy, squeeze_copy, t_copy,
 transpose_copy, unbind_copy, unfold_copy, unsqueeze_copy, view_copy, view_as_complex_copy, view_as_real_copy) = (_copied(f) for f in (
     _itself, as_strided, lambda t: t.detach(), _ops.diagonal, _ops.expand, _ops.narrow, _ops.permute, _ops.select, _slice, _ops.split, _ops.squeeze, _ops.t,
     _ops.transpose, _ops.unbind, _ops.unfold, _ops.unsqueeze, _ops.view, view_as_complex, view_as_real))
split_with_sizes_copy = split_copy
unsafe_chunk, unsafe_split, unsafe_split_with_sizes = _ops.chunk, _ops.split, _ops.split


def _split_along(name, least, place):
    def fn(input, indices_or_sections):
        if input.ndim < least:
            raise RuntimeError(f"torch.{name} requires a tensor with at least {least} dimension{'s' if least > 1 else ''}, but got a tensor with {input.ndim} dimensions!")
        d = place(input)
        if isinstance(indices_or_sections, int) and (indices_or_sections <= 0 or input.shape[d] % indices_or_sections):
            raise RuntimeError(f"torch.{name} attempted to split along dimension {d}, but the size of the dimension {input.shape[d]} is not divisible by the "
                               f"split_size {indices_or_sections}!")
        return _ops.tensor_split(input, indices_or_sections, d)
    fn.__name__ = name
    return fn


hsplit, vsplit, dsplit = _split_along("hsplit", 1, lambda t: 0 if t.ndim == 1 else 1), _split_along("vsplit", 2, lambda t: 0), _split_along("dsplit", 3, lambda t: 2)


def diagflat(input, offset=0):
    return _ops.diag(input.reshape(-1), offset)


def block_diag(*tensors):
    """The matrices one after the other along the diagonal of a large one."""
    tensors = [torch.atleast_2d(t) for t in tensors] or [zeros(1, 0)]
    for i, t in enumerate(tensors):
        if t.ndim > 2:
            raise RuntimeError(f"torch.block_diag: Input tensors must have 2 or fewer dimensions. Input {i} has {t.ndim} dimensions")
    kind = _functools.reduce(_t.promote_types, [t.dtype for t in tensors])
    width, left, rows = _b.sum(t.shape[1] for t in tensors), 0, []
    for t in tensors:
        h, w = t.shape
        rows.append(cat([zeros(h, left, dtype=kind), t.to(kind), zeros(h, width - left - w, dtype=kind)], 1))
        left += w
    return cat(rows, 0)


def combinations(input, r=2, with_replacement=False):
    if input.ndim != 1:
        raise RuntimeError(f"Expect a 1D vector, but got shape {list(input.shape)}")
    if r < 0:
        raise RuntimeError(f"Expect a non-negative number, but got {r}")
    if not r:
        return zeros(0, dtype=input.dtype)
    pick = _itertools.combinations_with_replacement if with_replacement else _itertools.combinations
    places = list(pick(_b.range(input.numel()), r))
    return input[_wrap(_np.array(places, dtype="int64").reshape(-1, r))]


def vander(x, N=None, increasing=False):
    """The powers of each number, the highest first (or last, when `increasing`)."""
    if x.ndim != 1:
        raise RuntimeError("x must be a one-dimensional tensor.")
    n = x.numel() if N is None else N
    if n < 0:
        raise RuntimeError("N must be non-negative.")
    x = x if x.dtype.category >= 2 else x.to(int64)
    if not n:
        return zeros(x.numel(), 0, dtype=x.dtype)
    grown = expand(x.unsqueeze(1), (x.numel(), n - 1)).cumprod(1)
    one = torch.ones(x.numel(), 1, dtype=x.dtype)
    return cat([one, grown], 1) if increasing else cat([grown.flip(1), one], 1)


def unravel_index(indices, shape):
    """The place in a tensor of this shape that each whole number is in its flattened form."""
    if indices.dtype.category != 1:
        raise ValueError(f"expected 'indices' to be integer dtype, but got {indices.dtype}")
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    made = []
    for n in reversed(shape):
        made.append(indices % n)
        indices = _t.floor_divide(indices, n)
    return tuple(reversed(made))


def range_(start=0, end=None, step=1, *, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False):
    """torch.range, which has the end in it too."""
    _warnings.warn("torch.range is deprecated and will be removed in a future release because its behavior is inconsistent with Python's range builtin. "
                   "Instead, use torch.arange, which produces values in [start, end).")
    start, end = (0, start) if end is None else (start, end)
    if step == 0:
        raise RuntimeError("step must be nonzero")
    if (end - start) * step < 0:
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    d = _ops._kind(dtype)
    count = int(_math.floor((end - start) / step)) + 1
    return _ops._leaf((start + _np.arange(count).astype(_F8) * step).astype(d.np), requires_grad)


def empty_permuted(size, physical_layout, *, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False):
    """A tensor whose dimensions lie in memory in this order."""
    size, order = list(size), list(physical_layout)
    if sorted(order) != list(_b.range(len(size))):
        raise RuntimeError("Number of dimensions in size does not match the length of the physical_layout" if len(order) != len(size) else "Duplicate dim not allowed")
    back = [order.index(d) for d in _b.range(len(size))]
    return _ops._leaf(_np.zeros([size[d] for d in order], _ops._kind(dtype).np).transpose(back), requires_grad)


def empty_strided(size, stride, *, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False):
    size, stride = list(size), list(stride)
    room = _b.sum((n - 1) * s for n, s in zip(size, stride)) + 1 if _b.all(size) else 0
    made = as_strided(zeros(room, dtype=dtype), size, stride)
    return _ops._leaf(made._a, requires_grad)


def is_same_size(input, other):
    return tuple(input.shape) == tuple(other.shape)


def is_nonzero(input):
    if input.numel() != 1:
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous" if input.numel() else "Boolean value of Tensor with no values is ambiguous")
    return _b.bool(input.item())


def frombuffer(buffer, *, dtype, count=-1, offset=0, requires_grad=False):
    """The numbers in a Python buffer, as a tensor."""
    d = _t._as_dtype(dtype)
    view = memoryview(buffer).cast("B")
    if not len(view):
        raise ValueError("both buffer length (0) and count (-1) must not be 0")
    if not 0 <= offset < len(view):
        raise ValueError(f"offset ({offset} bytes) must be non-negative and no greater than buffer length ({len(view)} bytes) minus 1")
    left = len(view) - offset
    if count < 0 and left % d.itemsize:
        raise ValueError(f"buffer length ({left} bytes) after offset ({offset} bytes) must be a multiple of element size ({d.itemsize})")
    count = left // d.itemsize if count < 0 else count
    if count * d.itemsize > left:
        raise ValueError(f"requested buffer length ({count} * {d.itemsize} bytes) after offset ({offset} bytes) must not be greater than actual buffer length ({len(view)} bytes)")
    return _ops._leaf(_np.frombuffer(view, d.np, count, offset), requires_grad)


def from_file(filename, shared=None, size=0, *, dtype=None, layout=None, device=None, pin_memory=False, requires_grad=False):
    if shared:
        raise NotImplementedError("party.torch's from_file reads the file; it does not map it into memory (shared=True)")
    d = _ops._kind(dtype)
    with open(filename, "rb") as file:
        data = file.read(size * d.itemsize)
    if len(data) < size * d.itemsize:
        raise RuntimeError(f"the file {filename} is too small for {size} numbers")
    return frombuffer(bytearray(data), dtype=d, requires_grad=requires_grad) if size else zeros(0, dtype=d)


# ---- matrices -----------------------------------------------------------------------------------------------------------------

def _scaled_sum(input, made, beta, alpha):
    made = made if alpha == 1 else made * alpha
    return made + 0 if beta == 0 else (input if beta == 1 else input * beta) + made


@_with_out
def addbmm(input, batch1, batch2, *, beta=1, alpha=1):
    """input + the sum of the products of two rows of matrices."""
    if batch1.ndim != 3 or batch2.ndim != 3:
        raise RuntimeError("batch1 must be a 3D tensor")
    if batch1.shape[0] != batch2.shape[0] or batch1.shape[2] != batch2.shape[1]:
        raise RuntimeError("Incompatible matrix sizes for bmm")
    total = _scaled_sum(input, _ops.mm(batch1[0], batch2[0]), beta, alpha) if batch1.shape[0] else input * beta
    for i in _b.range(1, batch1.shape[0]):
        total = _scaled_sum(total, _ops.mm(batch1[i], batch2[i]), 1, alpha)
    return total


@_with_out
def addmv(input, mat, vec, *, beta=1, alpha=1):
    if mat.ndim != 2 or vec.ndim != 1 or input.ndim > 1:
        raise RuntimeError(f"vector + matrix @ vector expected, got {input.ndim}, {mat.ndim}, {vec.ndim}")
    return _scaled_sum(input, _ops.mv(mat, vec), beta, alpha)


@_with_out
def addr(input, vec1, vec2, *, beta=1, alpha=1):
    if vec1.ndim != 1 or vec2.ndim != 1:
        raise RuntimeError(f"addr: Expected 1-D argument vec1, but got {vec1.ndim}-D")
    made = (vec1 if alpha == 1 else vec1 * alpha).reshape(-1, 1) * vec2
    return made + 0 if beta == 0 else (input if beta == 1 else input * beta) + made


def norm_except_dim(v, pow=2, dim=0):
    """The norm of each slice along `dim` (-1: of the whole)."""
    if dim == -1:
        return v.norm(pow)
    d = _dim(dim, v.ndim)
    return _linalg.vector_norm(v, pow, [i for i in _b.range(v.ndim) if i != d], True) if v.ndim > 1 else v.abs()


def frobenius_norm(input, dim, keepdim=False, *, out=None):
    return _given(_linalg.vector_norm(input, 2, dim, keepdim), out)


def nuclear_norm(input, dim=(-2, -1), keepdim=False, *, out=None):
    dim, keepdim = ((-2, -1), dim) if isinstance(dim, _b.bool) else (dim, keepdim)
    return _given(_linalg.matrix_norm(input, "nuc", dim, keepdim), out)




def segment_reduce(data, reduce, *, lengths=None, indices=None, offsets=None, axis=0, unsafe=False, initial=None):
    """The sum, mean, largest, smallest or product of each stretch along a dimension; a stretch has a length, or ends where the next offset is."""
    if (lengths is None) == (offsets is None) or indices is not None:
        raise RuntimeError("segment_reduce(): expected exactly one of lengths and offsets")
    if reduce not in ("sum", "mean", "max", "min", "prod"):
        raise RuntimeError(f"segment_reduce(): unsupported reduction {reduce}")
    d = _dim(axis, data.ndim)
    cuts = [0] + list(_itertools.accumulate(lengths.tolist())) if lengths is not None else offsets.tolist()
    if not unsafe and (cuts[0] != 0 or cuts[-1] != data.shape[d] or sorted(cuts) != cuts):
        raise RuntimeError("segment_reduce(): the segments have to cover the dimension they are along")
    start = {"sum": 0.0, "mean": nan, "max": -inf, "min": inf, "prod": 1.0}[reduce] if initial is None else initial
    pick = {"sum": _ops.sum, "mean": _ops.mean, "max": _ops.amax, "min": _ops.amin, "prod": _ops.prod}[reduce]
    rest = [n for i, n in enumerate(data.shape) if i != d]
    made = [pick(data.narrow(d, a, b - a), d) if b > a else full(rest, start, dtype=data.dtype) for a, b in zip(cuts, cuts[1:])]
    return stack(made, d) if made else zeros([0 if i == d else n for i, n in enumerate(data.shape)], dtype=data.dtype)


# ---- windows, and the transform of a signal in pieces -----------------------------------------------------------------------

def _window_of(shape):
    """A window function from `shape(places, n)`, which gives its n numbers from the places 0 to n - 1."""
    def fn(window_length, periodic=True, *args, dtype=None, layout=None, device=None, pin_memory=False, requires_grad=False, **kwargs):
        d = _ops._kind(dtype)
        if d.category < 2:
            raise RuntimeError(f"{fn.__name__} expects floating point dtypes, got: {d}")
        if window_length < 0:
            raise RuntimeError(f"{fn.__name__} requires non-negative window_length, got window_length={window_length}")
        if window_length < 2:
            made = torch.ones(window_length, dtype=d)
        else:
            n = window_length + _b.bool(periodic)
            made = shape(_ops.arange(n, dtype=d), n, *args, **kwargs).narrow(0, 0, window_length)
        return made.requires_grad_() if requires_grad else made
    return fn


def _hamming(x, n, alpha=0.54, beta=0.46):
    return (x * (_math.pi * 2.0 / (n - 1))).cos() * -beta + alpha


def _bartlett(x, n):
    x = x * (2.0 / (n - 1))
    half = ((n - 1) >> 1) + 1
    return cat([x[:half], x[half:] * -1 + 2])


def _blackman(x, n):
    x = x * (_math.pi / (n - 1))
    return (x * 4).cos() * 0.08 - (x * 2).cos() * 0.5 + 0.42


def _kaiser(x, n, beta=12.0):
    a = _np._ordered(x._a)
    wide = a.astype(_F4) if a.dtype.name == "float16" else a
    half = wide.dtype.type((n - 1) / 2.0)
    part = (wide - half) / half
    inner = _N(wide.dtype.type(beta) * _np.sqrt(_np.absolute(1 - part * part)))
    return _wrap((_special._i0(inner).a / _special._i0(inner.full(beta)).a).astype(a.dtype))


hamming_window, bartlett_window, blackman_window, kaiser_window = (_window_of(f) for f in (_hamming, _bartlett, _blackman, _kaiser))
hann_window = _window_of(lambda x, n: _hamming(x, n, 0.5, 0.5))
for _name in ("hamming_window", "bartlett_window", "blackman_window", "kaiser_window", "hann_window"):
    globals()[_name].__name__ = _name


def stft(input, n_fft, hop_length=None, win_length=None, window=None, center=True, pad_mode="reflect", normalized=False, onesided=None, return_complex=None,
         align_to_window=None):
    """The transform of each of many overlapping pieces of a signal."""
    if center and align_to_window is not None:
        raise RuntimeError("stft align_to_window should only be set when center = false.")
    hop, width = n_fft // 4 if hop_length is None else hop_length, n_fft if win_length is None else win_length
    wide = input.dtype.category == 3 or window is not None and window.dtype.category == 3
    if not (wide if return_complex is None else return_complex) and return_complex is None:
        raise RuntimeError("stft requires the return_complex parameter be given for real inputs, and will further require that return_complex=True in a future PyTorch release.")
    if input.dtype.category < 2:
        raise NotImplementedError("stft: expected a tensor of floating point or complex values")
    if input.ndim not in (1, 2):
        raise RuntimeError("stft: expected a 1D or 2D tensor")
    x = input if input.ndim == 2 else input.unsqueeze(0)
    if center:
        x = _padded(x, n_fft // 2, pad_mode)
    length = x.shape[1]
    if not 0 < n_fft <= length:
        raise RuntimeError(f"stft: expected 0 < n_fft < {length}, but got n_fft={width}")
    if hop <= 0:
        raise RuntimeError(f"stft: expected hop_length > 0, but got hop_length={hop}")
    if not 0 < width <= n_fft:
        raise RuntimeError(f"stft: expected 0 < win_length <= n_fft, but got win_length={width}")
    if window is not None and tuple(window.shape) != (width,):
        raise RuntimeError(f"stft: expected a 1D window tensor of size equal to win_length={width}, but got window with size {list(window.shape)}")
    if width < n_fft:
        window = _centred(torch.ones(width, dtype=input.dtype) if window is None else window, n_fft)
    if not center and align_to_window:
        x = _padded(x, (n_fft - width) // 2, pad_mode)
    pieces = x.unfold(1, n_fft, hop)
    if window is not None:
        pieces = pieces * window
    wide = pieces.dtype.category == 3
    one_side = not wide if onesided is None else onesided
    mode = 1 if normalized else 0
    if wide:
        if one_side:
            raise RuntimeError("Cannot have onesided output if window or input is complex")
        made = _fft._complex_to_complex(pieces, (2,), mode, True)
    else:
        made = _fft._real_to_complex(pieces, (2,), mode, one_side)
    made = made.transpose(1, 2)
    made = made.squeeze(0) if input.ndim == 1 else made
    return made if return_complex or return_complex is None else view_as_real(made.contiguous())


def _padded(x, n, mode):
    """The signals x with n more numbers at both ends."""
    length = x.shape[1]
    if mode != "reflect" or n >= length:
        return F.pad(x.unsqueeze(0), (n, n), mode).squeeze(0)
    places = _np.absolute(_np.arange(-n, length + n))
    return x.index_select(1, _wrap(_np.where(places >= length, 2 * (length - 1) - places, places)))


def _centred(window, n):
    """The window with as many zeros on both sides as it takes to be n long."""
    left = (n - window.shape[0]) // 2
    return cat([zeros(left, dtype=window.dtype), window, zeros(n - window.shape[0] - left, dtype=window.dtype)])


def _laid_over(pieces, hop, length):
    """The overlapping pieces (the last dimension) added up where they belong."""
    rows, count, n = pieces.shape
    places = (_np.arange(count) * hop).reshape(-1, 1) + _np.arange(n) + (_np.arange(rows) * length).reshape(-1, 1, 1)
    return _ops._add_at(pieces, (rows, length), _np._ordered(_np.asarray(places)))


def istft(input, n_fft, hop_length=None, win_length=None, window=None, center=True, normalized=False, onesided=None, length=None, return_complex=False):
    """The signal whose stft this is."""
    hop, width = n_fft // 4 if hop_length is None else hop_length, n_fft if win_length is None else win_length
    if input.dtype.category < 3:
        raise TypeError("istft requires a complex-valued input tensor matching the output from stft with return_complex=True.")
    if not input.numel():
        raise RuntimeError("istft: input tensor cannot be empty.")
    if input.ndim not in (2, 3):
        raise RuntimeError(f"istft: expected a tensor with 3 or 4 dimensions, but got {input.ndim + 1}")
    count, size = input.shape[-1], input.shape[-2]
    one_side = size != n_fft if onesided is None else onesided
    if size != (n_fft // 2 + 1 if one_side else n_fft):
        raise RuntimeError(f"istft: expected the frequency dimension (3rd to the last) of the input tensor to match n_fft{' / 2 + 1' if one_side else ''} when onesided={_b.bool(one_side)}, but got {size}")
    if not 0 < hop <= width:
        raise RuntimeError("istft: expected 0 < hop_length <= win_length")
    if not 0 < width <= n_fft:
        raise RuntimeError("istft: expected 0 < win_length <= n_fft")
    if window is not None and tuple(window.shape) != (width,):
        raise RuntimeError("istft: Invalid window shape. window has to be 1D and length of `win_length`")
    window = torch.ones(width, dtype=input.dtype.to_real()) if window is None else window
    window = _centred(window, n_fft) if width != n_fft else window
    x = (input if input.ndim == 3 else input.unsqueeze(0)).transpose(1, 2)
    mode = 1 if normalized else 2
    if return_complex:
        if one_side:
            raise RuntimeError("Cannot have onesided output if window or input is complex")
        x = _fft._complex_to_complex(x, (2,), mode, False)
    else:
        if window.dtype.category == 3:
            raise RuntimeError("Complex windows are incompatible with return_complex=False")
        x = _fft._complex_to_real(x if one_side else x[..., :n_fft // 2 + 1], (2,), mode, n_fft)
    whole = n_fft + hop * (count - 1)
    y = _laid_over(x * window.reshape(1, 1, -1), hop, whole)
    weight = _laid_over(expand(window.pow(2), (1, count, n_fft)).contiguous(), hop, whole)
    start = n_fft // 2 if center else 0
    end = start + length if length is not None else -(n_fft // 2) if center else whole
    y, weight = y[:, start:end], weight[:, start:end]
    if _b.bool(weight.abs().min() < 1e-11):
        raise RuntimeError("istft: window overlap add min: 1")
    y = y / weight
    y = y.squeeze(0) if input.ndim == 2 else y
    if end > whole:
        _warnings.warn("The length of signal is shorter than the length parameter. Result is being padded with zeros in the tail. "
                       "Please check your center and hop_length settings.")
        y = F.pad(y, (0, end - whole))
    return y


def _signal_windows():
    """torch.signal.windows: the same windows and some more, by other formulas."""
    def window(shape):
        def fn(M, *, sym=True, dtype=None, layout=None, device=None, requires_grad=False, **kwargs):
            d = _ops._kind(dtype)
            if M < 0:
                raise ValueError(f"{fn.__name__} requires non-negative window length, got M={M}")
            if d not in (float32, float64):
                raise ValueError(f"{fn.__name__} expects float32 or float64 dtypes, got: {d}")
            made = shape(M, sym, d, **kwargs) if M else zeros(0, dtype=d)
            return made.requires_grad_() if requires_grad else made
        return fn

    def line(start, end, M, d):
        return _ops.linspace(start, end, M, dtype=d)

    def positive(name, value):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got: {value} instead.")

    def exponential(M, sym, d, center=None, tau=1.0):
        positive("Tau", tau)
        if sym and center is not None:
            raise ValueError("Center must be None for symmetric windows")
        center = (M if not sym and M > 1 else M - 1) / 2.0 if center is None else center
        return (line(-center / tau, (-center + (M - 1)) / tau, M, d).abs() * -1).exp()

    def cosine(M, sym, d):
        k = _math.pi / (M + 1 if not sym and M > 1 else M)
        return _t.sin(line(0.5 * k, (0.5 + (M - 1)) * k, M, d))

    def gaussian(M, sym, d, std=1.0):
        positive("Standard deviation", std)
        start, k = -(M if not sym and M > 1 else M - 1) / 2.0, 1 / (std * _math.sqrt(2))
        return _t.exp(-line(start * k, (start + (M - 1)) * k, M, d) ** 2)

    def kaiser(M, sym, d, beta=12.0):
        if beta < 0:
            raise ValueError(f"beta must be non-negative, got: {beta} instead.")
        if M == 1:
            return torch.ones(1, dtype=d)
        beta = torch.tensor(beta, dtype=d)
        k = -2.0 * beta / (M if not sym else M - 1)
        end = _t.minimum(beta, beta + (M - 1) * k)
        return i0(_t.sqrt(beta * beta - _t.pow(line(beta, end, M, d), 2))) / i0(beta)

    def general_cosine(M, sym, d, a=None):
        if not isinstance(a, _collections.abc.Iterable):
            raise TypeError("Coefficients must be a list/tuple")
        a = list(a)
        if not a:
            raise ValueError("Coefficients cannot be empty")
        if M == 1:
            return torch.ones(1, dtype=d)
        k = 2 * _math.pi / (M if not sym else M - 1)
        x = line(0, (M - 1) * k, M, d)
        weights = torch.tensor([(-1) ** i * w for i, w in enumerate(a)], dtype=d)
        return (weights.unsqueeze(-1) * _t.cos(_ops.arange(len(a), dtype=d).unsqueeze(-1) * x)).sum(0)

    def bartlett(M, sym, d):
        if M == 1:
            return torch.ones(1, dtype=d)
        k = 2 / (M if not sym else M - 1)
        return 1 - line(-1, -1 + (M - 1) * k, M, d).abs()
    general_hamming = lambda M, sym, d, alpha=0.54: general_cosine(M, sym, d, [alpha, 1.0 - alpha])
    made = {"exponential": exponential, "cosine": cosine, "gaussian": gaussian, "kaiser": kaiser, "general_cosine": general_cosine, "bartlett": bartlett,
            "general_hamming": general_hamming, "hamming": general_hamming, "hann": lambda M, sym, d: general_hamming(M, sym, d, 0.5),
            "blackman": lambda M, sym, d: general_cosine(M, sym, d, [0.42, 0.5, 0.08]),
            "nuttall": lambda M, sym, d: general_cosine(M, sym, d, [0.3635819, 0.4891775, 0.1365995, 0.0106411])}
    module = _module("signal.windows")
    for name, shape in made.items():
        fn = window(shape)
        fn.__name__ = name
        setattr(module, name, fn)
    return module


# ---- what torch has at its top of torch.nn.functional ---------------------------------------------------------------------------
# The functions are the same; their arguments are in another order there, and how a loss is reduced is a number.

_HOW = ("none", "mean", "sum")

(adaptive_avg_pool1d, affine_grid_generator, bilinear, celu, celu_, channel_shuffle, conv1d, conv2d, conv3d, conv_tbc, conv_transpose1d, conv_transpose2d,
 conv_transpose3d, cosine_similarity, hardshrink, native_channel_shuffle, pairwise_distance, pdist, pixel_shuffle, pixel_unshuffle, prelu, rms_norm, rrelu, rrelu_,
 selu, selu_, threshold, threshold_) = (getattr(F, _n) for _n in """adaptive_avg_pool1d affine_grid bilinear celu celu_ channel_shuffle conv1d conv2d conv3d conv_tbc
 conv_transpose1d conv_transpose2d conv_transpose3d cosine_similarity hardshrink native_channel_shuffle pairwise_distance pdist pixel_shuffle pixel_unshuffle prelu
 rms_norm rrelu rrelu_ selu selu_ threshold threshold_""".split())


def convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    n = weight.ndim - 2
    if transposed:
        return getattr(F, f"conv_transpose{n}d")(input, weight, bias, stride, padding, output_padding, groups, dilation)
    return getattr(F, f"conv{n}d")(input, weight, bias, stride, padding, dilation, groups)


def constant_pad_nd(input, pad, value=0):
    return F.pad(input, list(pad), "constant", value)


def _pool(name):
    fn = getattr(F, name)

    def pooled(input, kernel_size, stride=(), padding=0, dilation=1, ceil_mode=False):
        return fn(input, kernel_size, stride if stride or stride == 0 else None, padding, dilation, ceil_mode)
    pooled.__name__ = name
    return pooled


max_pool1d, max_pool2d, max_pool3d, max_pool1d_with_indices = (_pool(_n) for _n in ("max_pool1d", "max_pool2d", "max_pool3d", "max_pool1d_with_indices"))


def avg_pool1d(input, kernel_size, stride=(), padding=0, ceil_mode=False, count_include_pad=True):
    return F.avg_pool1d(input, kernel_size, stride if stride or stride == 0 else None, padding, ceil_mode, count_include_pad)


def adaptive_max_pool1d(input, output_size):
    return tuple(F.adaptive_max_pool1d(input, output_size, return_indices=True))


_SAMPLING, _PADDING = ("bilinear", "nearest", "bicubic"), ("zeros", "border", "reflection")


def grid_sampler(input, grid, interpolation_mode, padding_mode, align_corners):
    return F.grid_sample(input, grid, _SAMPLING[interpolation_mode], _PADDING[padding_mode], align_corners)


grid_sampler_2d = grid_sampler_3d = grid_sampler


def batch_norm(input, weight, bias, running_mean, running_var, training, momentum, eps, cudnn_enabled):
    return F.batch_norm(input, running_mean, running_var, weight, bias, training, momentum, eps)


def instance_norm(input, weight, bias, running_mean, running_var, use_input_stats, momentum, eps, cudnn_enabled):
    return F.instance_norm(input, running_mean, running_var, weight, bias, use_input_stats, momentum, eps)


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-05, cudnn_enable=True):
    return F.layer_norm(input, normalized_shape, weight, bias, eps)


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-05, cudnn_enabled=True):
    return F.group_norm(input, num_groups, weight, bias, eps)


def embedding(weight, input, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    return F.embedding(input, weight, None if padding_idx == -1 else padding_idx, None, 2.0, scale_grad_by_freq, sparse)


def embedding_renorm_(weight, input, max_norm, norm_type):
    """The rows of weight that `input` names, scaled down to the length max_norm where they are longer."""
    with _t.no_grad():
        for row in torch.unique(input.reshape(-1)).tolist():
            size = float(_linalg.vector_norm(weight[row], norm_type))
            if size > max_norm:
                weight[row] *= max_norm / (size + 1e-7)
    return weight


def embedding_bag(weight, input, offsets, scale_grad_by_freq=False, mode=0, sparse=False, per_sample_weights=None, include_last_offset=False, padding_idx=None):
    """(the bags, the bag of each index, how many each bag holds, the places of the largest for mode 2)"""
    made = F.embedding_bag(input, weight, offsets, None, 2, scale_grad_by_freq, ("sum", "mean", "max")[mode], sparse, per_sample_weights, include_last_offset, padding_idx)
    starts = offsets.tolist()
    count = len(starts) - _b.bool(include_last_offset)
    ends = starts[1:count] + [input.numel() if not include_last_offset else starts[-1]]
    bag = [b for b, (a, z) in enumerate(zip(starts, ends)) for _ in _b.range(a, z)]
    counted = [1] * input.numel() if padding_idx is None else (input != padding_idx).to(int64).tolist()
    size = [_b.sum(counted[a:z]) for a, z in zip(starts, ends)]
    largest = _ops.full((count, weight.shape[1]), 0, dtype=int64) if mode == 2 else _ops.tensor(size, dtype=int64)
    if mode == 2:
        for b, (a, z) in enumerate(zip(starts, ends)):
            if z > a:
                largest[b] = input[a:z][weight[input[a:z]].argmax(0)]
    return made, _ops.tensor(bag, dtype=int64), _ops.tensor(size, dtype=int64), largest


def _dropping(fn, changed=None):
    def drop(input, p, train):
        return fn(input, p, train)

    def drop_(input, p, train):
        return _t._replace(input, fn(_ops._alias(input) if _STATE["grad"] else input, p, train))
    return drop, drop_


def _by_feature(input, p, train):
    """Dropout of whole channels, the second dimension."""
    if not train or p == 0 or not input.numel():
        return input
    if input.ndim < 2:
        raise RuntimeError("Feature dropout requires at least 2 dimensions in the input")
    if p == 1:
        return input * zeros((), dtype=input.dtype)
    noise = zeros(tuple(input.shape[:2]) + (1,) * (input.ndim - 2), dtype=input.dtype).bernoulli_(1 - p) / (1 - p)
    return input * noise


dropout, dropout_ = _dropping(F.dropout)
alpha_dropout, alpha_dropout_ = _dropping(F.alpha_dropout)
feature_alpha_dropout, feature_alpha_dropout_ = _dropping(F.feature_alpha_dropout)
feature_dropout, feature_dropout_ = _dropping(_by_feature)


def binary_cross_entropy_with_logits(input, target, weight=None, pos_weight=None, reduction=0):
    return F.binary_cross_entropy_with_logits(input, target, weight, reduction=_HOW[reduction], pos_weight=pos_weight)


def hinge_embedding_loss(input, target, margin=1.0, reduction=0):
    return F.hinge_embedding_loss(input, target, margin, reduction=_HOW[reduction])


def margin_ranking_loss(input1, input2, target, margin=0.0, reduction=0):
    return F.margin_ranking_loss(input1, input2, target, margin, reduction=_HOW[reduction])


def cosine_embedding_loss(input1, input2, target, margin=0.0, reduction=0):
    return F.cosine_embedding_loss(input1, input2, target, margin, reduction=_HOW[reduction])


def triplet_margin_loss(anchor, positive, negative, margin=1.0, p=2, eps=1e-06, swap=False, reduction=0):
    return F.triplet_margin_loss(anchor, positive, negative, margin, p, eps, swap, reduction=_HOW[reduction])


def kl_div(input, target, reduction=0, *, log_target=False):
    return F.kl_div(input, target, reduction=_HOW[reduction], log_target=log_target)


def poisson_nll_loss(input, target, log_input, full, eps, reduction):
    return F.poisson_nll_loss(input, target, log_input, full, eps=eps, reduction=_HOW[reduction])


def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction=0, zero_infinity=False):
    return F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank, _HOW[reduction], zero_infinity)


def _cell(name, parts, step):
    """One step of a recurrent network: `step(x, h, state)` from the two products of the weights."""
    def cell(input, hx, w_ih, w_hh, b_ih=None, b_hh=None):
        state = hx if isinstance(hx, (tuple, list)) else (hx,)
        return step(F.linear(input, w_ih, b_ih), F.linear(state[0], w_hh, b_hh), state, parts)
    cell.__name__ = name
    return cell


def _lstm_step(x, h, state, parts):
    enter, forget, new, leave = (x + h).chunk(4, 1)
    c = forget.sigmoid() * state[1] + enter.sigmoid() * new.tanh()
    return leave.sigmoid() * c.tanh(), c


def _gru_step(x, h, state, parts):
    (rx, zx, nx), (rh, zh, nh) = x.chunk(3, 1), h.chunk(3, 1)
    z = (zh + zx).sigmoid()
    n = (nx + (rh + rx).sigmoid() * nh).tanh()
    return (state[0] - n) * z + n


lstm_cell, gru_cell = _cell("lstm_cell", 4, _lstm_step), _cell("gru_cell", 3, _gru_step)
rnn_tanh_cell, rnn_relu_cell = _cell("rnn_tanh_cell", 1, lambda x, h, s, p: (x + h).tanh()), _cell("rnn_relu_cell", 1, lambda x, h, s, p: (x + h).relu())


def _recurrent(name, kind, **more):
    """A recurrent network as a function of its weights: torch.nn's module, with these weights in it."""
    def fn(input, *rest):
        packed = isinstance(rest[0], Tensor) and isinstance(rest[1], (Tensor, tuple, list)) and isinstance(rest[2], (tuple, list)) and not isinstance(rest[2], _b.bool)
        if packed:
            sizes, hx, params, has_biases, num_layers, p, train, both = rest
            batch_first = False
        else:
            hx, params, has_biases, num_layers, p, train, both, batch_first = rest
        first = hx[0] if isinstance(hx, (tuple, list)) else hx
        size = hx[1].shape[-1] if isinstance(hx, (tuple, list)) else first.shape[-1]
        extra = {"proj_size": first.shape[-1]} if size != first.shape[-1] else {}
        was = _rng.get_rng_state()                  # (the module draws weights that are not wanted)
        module = getattr(torch.nn, kind)(
            input.shape[-1], size, num_layers, bias=_b.bool(has_biases), batch_first=_b.bool(batch_first), dropout=p, bidirectional=_b.bool(both), **more, **extra)
        _rng.set_rng_state(was)
        for key, weight in zip(list(module._flat_weights_names), params):
            del module._parameters[key]
            module.__dict__[key] = weight
        module.train(_b.bool(train))
        data = torch.nn.utils.rnn.PackedSequence(input, sizes) if packed else input
        out, state = module(data, tuple(hx) if isinstance(hx, list) else hx)
        out = out.data if packed else out
        return (out,) + tuple(state) if isinstance(state, tuple) else (out, state)
    fn.__name__ = name
    return fn


lstm, gru = _recurrent("lstm", "LSTM"), _recurrent("gru", "GRU")
rnn_tanh, rnn_relu = _recurrent("rnn_tanh", "RNN", nonlinearity="tanh"), _recurrent("rnn_relu", "RNN", nonlinearity="relu")


def poisson(input, generator=None):
    """Whole numbers drawn with these means, as floats."""
    if input.dtype.category != 2:
        raise NotImplementedError(f"\"poisson_cpu\" not implemented for '{_t._LONG[input.dtype.name]}'")
    if input.numel() and not _b.bool((input >= 0).all()):
        raise RuntimeError("invalid Poisson rate, expected rate to be non-negative")
    g = _rng.default_generator if generator is None else generator
    u = lambda: _rng._uniform_double(g)
    return _wrap(_np.array([_one_poisson(m, u) for m in input._a.reshape(-1).tolist()], dtype=input._a.dtype).reshape(input._a.shape))


def _one_poisson(mean, u):
    if mean < 10:
        if mean == 0:
            return 0
        limit, product, k = _math.exp(-mean), 1.0, 0
        while True:
            product *= u()
            if product <= limit:
                return k
            k += 1
    root, log = _math.sqrt(mean), _math.log(mean)       # Hoermann's way for larger means: throwing at a hat over the distribution
    b = 0.931 + 2.53 * root
    a = -0.059 + 0.02483 * b
    width, edge = 1.1239 + 1.1328 / (b - 3.4), 0.9277 - 3.6224 / (b - 2)
    while True:
        x = u() - 0.5
        y = u()
        s = 0.5 - abs(x)
        k = _math.floor((2 * a / s + b) * x + mean + 0.43)
        if s >= 0.07 and y <= edge:
            return k
        if k < 0 or s < 0.013 and y > s:
            continue
        if _math.log(y) + _math.log(width) - _math.log(a / (s * s) + b) <= -mean + k * log - _math.lgamma(k + 1):
            return k


def binomial(count, prob, generator=None):
    """How many of `count` tries succeed, each with the chance `prob`."""
    if count.dtype.category != 2 or prob.dtype is not count.dtype:
        raise ValueError("binomial only supports floating-point dtypes for count, got: " + str(count.dtype))
    g = _rng.default_generator if generator is None else generator
    u = lambda: _rng._uniform_double(g)
    n, p = torch.broadcast_tensors(count, prob)
    return _wrap(_np.array([_one_binomial(c, q, u) for c, q in zip(n.reshape(-1).tolist(), p.reshape(-1).tolist())], dtype=count._a.dtype).reshape(n._a.shape))


def _one_binomial(count, p, u):
    if count <= 0 or p <= 0:
        return 0.0
    if p >= 1:
        return count
    if p > 0.5:
        return count - _one_binomial(count, 1 - p, u)
    if p != p:
        return nan
    if count * p < 10:
        total, k = 0.0, 0                           # the distances between the successes
        while True:
            total += _math.ceil(_math.log(u()) / _math.log1p(-p))
            if total > count:
                return k
            k += 1
    spread = _math.sqrt(count * p * (1 - p))
    b = 1.15 + 2.53 * spread
    a = -0.0873 + 0.0248 * b + 0.01 * p
    c, edge, alpha = count * p + 0.5, 0.92 - 4.2 / b, (2.83 + 5.1 / b) * spread
    r = p / (1 - p)
    m = _math.floor((count + 1) * p)
    tails = (0.0810614667953272, 0.0413406959554092, 0.0276779256849983, 0.02079067210376509, 0.0166446911898211, 0.0138761288230707, 0.0118967099458917,
             0.0104112652619720, 0.00925546218271273, 0.00833056343336287)

    def tail(k):
        if k <= 9:
            return tails[int(k)]
        square = (k + 1) * (k + 1)
        return (1.0 / 12 - (1.0 / 360 - 1.0 / 1260 / square) / square) / (k + 1)
    while True:
        x = u() - 0.5
        v = u()
        s = 0.5 - abs(x)
        k = _math.floor((2 * a / s + b) * x + c)
        if s >= 0.07 and v <= edge:
            return k
        if k < 0 or k > count:
            continue
        v = _math.log(v * alpha / (a / (s * s) + b))
        if v <= ((m + 0.5) * _math.log((m + 1) / (r * (count - m + 1))) + (count + 1) * _math.log((count - m + 1) / (count - k + 1))
                 + (k + 0.5) * _math.log(r * (count - k + 1) / (k + 1)) + tail(m) + tail(count - m) - tail(k) - tail(count - k)):
            return k


# ---- torch.nn.utils: weights worked out from other weights --------------------------------------------------------------------------

def _module(name, **names):
    """A module of party.torch that has no file of its own, so that it can be imported too."""
    full_name = "party.torch." + name
    made = _types.ModuleType(full_name)
    made.__dict__.update(names)
    _sys.modules[full_name] = made
    return made


def _weight_from(v, g, dim):
    """The weight whose slices have the directions of v's and the lengths g."""
    return v * (g / norm_except_dim(v, 2, dim))


class _Before:
    """What the older weight_norm and spectral_norm do before a module is called: work its weight out anew."""

    def __init__(self, name, work):
        self.name, self.work = name, work

    def __call__(self, module, inputs):
        setattr(module, self.name, self.work(module))


def _the_hook(module, name, kind):
    for key, hook in module._forward_pre_hooks.items():
        if isinstance(hook, _Before) and hook.name == name and hook.kind == kind:
            return key, hook
    return None, None


def weight_norm(module, name="weight", dim=0):
    """Splits a weight into its length (name_g) and its direction (name_v)."""
    _warnings.warn("`torch.nn.utils.weight_norm` is deprecated in favor of `torch.nn.utils.parametrizations.weight_norm`.", FutureWarning, stacklevel=2)
    if _the_hook(module, name, "weight_norm")[1] is not None:
        raise RuntimeError(f"Cannot register two weight_norm hooks on the same parameter {name}")
    dim = -1 if dim is None else dim
    weight = getattr(module, name)
    del module._parameters[name]
    module.register_parameter(name + "_g", torch.nn.Parameter(norm_except_dim(weight, 2, dim).data))
    module.register_parameter(name + "_v", torch.nn.Parameter(weight.data))
    hook = _Before(name, lambda m: _weight_from(getattr(m, name + "_v"), getattr(m, name + "_g"), dim))
    hook.kind = "weight_norm"
    setattr(module, name, hook.work(module))
    module.register_forward_pre_hook(hook)
    return module


def remove_weight_norm(module, name="weight"):
    key, hook = _the_hook(module, name, "weight_norm")
    if hook is None:
        raise ValueError(f"weight_norm of '{name}' not found in {module}")
    weight = hook.work(module)
    delattr(module, name)
    del module._parameters[name + "_g"], module._parameters[name + "_v"], module._forward_pre_hooks[key]
    setattr(module, name, torch.nn.Parameter(weight.data))
    return module


def _as_table(weight, dim):
    """The weight as a matrix whose rows are its slices along dim."""
    if dim:
        weight = weight.permute([dim] + [d for d in _b.range(weight.ndim) if d != dim])
    return weight.reshape(weight.shape[0], -1)


def _sharpened(table, u, v, times, eps):
    """The directions in which a matrix stretches most, made better `times` times; u and v are changed."""
    with _t.no_grad():
        for _ in _b.range(times):
            v.copy_(F.normalize(_ops.mv(table.t(), u), dim=0, eps=eps))
            u.copy_(F.normalize(_ops.mv(table, v), dim=0, eps=eps))


def spectral_norm(module, name="weight", n_power_iterations=1, eps=1e-12, dim=None):
    """Keeps a weight divided by its largest singular value."""
    if n_power_iterations <= 0:
        raise ValueError(f"Expected n_power_iterations to be positive, but got n_power_iterations={n_power_iterations}")
    if _the_hook(module, name, "spectral_norm")[1] is not None:
        raise RuntimeError(f"Cannot register two spectral_norm hooks on the same parameter {name}")
    dim = (1 if type(module).__name__.startswith("ConvTranspose") else 0) if dim is None else dim
    weight = module._parameters[name]
    if weight is None:
        raise ValueError(f"`SpectralNorm` cannot be applied as parameter `{name}` is None")
    with _t.no_grad():
        h, w = _as_table(weight, dim).shape
        u, v = (F.normalize(zeros(n, dtype=weight.dtype).normal_(0, 1), dim=0, eps=eps) for n in (h, w))
    del module._parameters[name]
    module.register_parameter(name + "_orig", weight)
    setattr(module, name, weight.data)
    module.register_buffer(name + "_u", u)
    module.register_buffer(name + "_v", v)

    def work(m, train=None):
        whole, u, v = getattr(m, name + "_orig"), getattr(m, name + "_u"), getattr(m, name + "_v")
        table = _as_table(whole, dim)
        if m.training if train is None else train:
            _sharpened(table, u, v, n_power_iterations, eps)
            u, v = u.clone(), v.clone()
        return whole / _ops.dot(u, _ops.mv(table, v))
    hook = _Before(name, work)
    hook.kind = "spectral_norm"
    module.register_forward_pre_hook(hook)
    return module


def remove_spectral_norm(module, name="weight"):
    key, hook = _the_hook(module, name, "spectral_norm")
    if hook is None:
        raise ValueError(f"spectral_norm of '{name}' not found in {module}")
    with _t.no_grad():
        weight = hook.work(module, False)
    delattr(module, name)
    del module._buffers[name + "_u"], module._buffers[name + "_v"], module._parameters[name + "_orig"], module._forward_pre_hooks[key]
    module.register_parameter(name, torch.nn.Parameter(weight.detach()))
    return module


def skip_init(module_cls, *args, **kwargs):
    """The module, without the random numbers its weights start with: these are zeros."""
    if not issubclass(module_cls, torch.nn.Module):
        raise RuntimeError(f"Expected a Module; got {module_cls}")
    kwargs.pop("device", None)
    was = _rng.get_rng_state()
    module = module_cls(*args, **kwargs)
    _rng.set_rng_state(was)
    with _t.no_grad():
        for p in module.parameters():
            p.zero_()
    return module


def fuse_conv_bn_weights(conv_w, conv_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b, transpose=False):
    """The weight and the bias of one convolution that does what a convolution and the batch norm after it do."""
    conv_b = zeros_like(bn_rm) if conv_b is None else conv_b
    bn_w = _ops.ones_like(bn_rm) if bn_w is None else bn_w
    bn_b = zeros_like(bn_rm) if bn_b is None else bn_b
    over = _t.rsqrt(bn_rv + bn_eps)
    shape = [1, -1] + [1] * (conv_w.ndim - 2) if transpose else [-1, 1] + [1] * (conv_w.ndim - 2)
    weight = conv_w * (bn_w * over).reshape(shape).to(conv_w.dtype)
    bias = (conv_b - bn_rm) * over * bn_w + bn_b
    return torch.nn.Parameter(weight, conv_w.requires_grad), torch.nn.Parameter(bias.to(conv_b.dtype), conv_b.requires_grad)


def fuse_conv_bn_eval(conv, bn, transpose=False):
    if conv.training or bn.training:
        raise AssertionError("Fusion only for eval!")
    made = _copy.deepcopy(conv)
    made.weight, made.bias = fuse_conv_bn_weights(made.weight, made.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias, transpose)
    return made


def fuse_linear_bn_weights(linear_w, linear_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b):
    linear_b = zeros_like(bn_rm) if linear_b is None else linear_b
    scale = bn_w * _t.rsqrt(bn_rv + bn_eps)
    weight, bias = linear_w * scale.unsqueeze(-1).to(linear_w.dtype), ((linear_b - bn_rm) * scale + bn_b).to(linear_b.dtype)
    return torch.nn.Parameter(weight, linear_w.requires_grad), torch.nn.Parameter(bias, linear_b.requires_grad)


def fuse_linear_bn_eval(linear, bn):
    if linear.training or bn.training:
        raise AssertionError("Fusion only for eval!")
    if not (linear.out_features == bn.num_features or bn.num_features == 1):
        raise AssertionError("To fuse, linear.out_features == bn.num_features or bn.num_features == 1")
    made = _copy.deepcopy(linear)
    made.weight, made.bias = fuse_linear_bn_weights(made.weight, made.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias)
    return made


def functional_call(module, parameters_and_buffers, args=None, kwargs=None, *, tie_weights=True, strict=False):
    """What the module gives with these tensors in place of its own."""
    if isinstance(parameters_and_buffers, (tuple, list)):
        parameters_and_buffers = {k: v for part in parameters_and_buffers for k, v in part.items()}
    own = dict(_itertools.chain(module.named_parameters(remove_duplicate=False), module.named_buffers(remove_duplicate=False)))
    unknown = [k for k in parameters_and_buffers if k not in own]
    if strict and (unknown or len(parameters_and_buffers) < len(own)):
        raise RuntimeError(f"Error(s) in running functional_call for {type(module).__name__}: Unexpected or missing keys {unknown or sorted(set(own) - set(parameters_and_buffers))}")
    given = {}
    for key, value in parameters_and_buffers.items():
        given[key] = value
        if tie_weights and key in own:
            given.update({k: value for k, v in own.items() if v is own[key] and k not in parameters_and_buffers})
    places = []
    for key, value in given.items():
        path, _, name = key.rpartition(".")
        part = module.get_submodule(path)
        for held in (part._parameters, part._buffers):
            if name in held:
                places.append((held, name, held[name]))
                held[name] = value
    try:
        return module(*(() if args is None else args if isinstance(args, tuple) else (args,)), **(kwargs or {}))
    finally:
        for held, name, value in places:
            held[name] = value


def convert_conv2d_weight_memory_format(module, memory_format):
    """Changes nothing here: there is one memory format."""
    return module


convert_conv3d_weight_memory_format = convert_conv2d_weight_memory_format

_CACHE = {"on": 0, "made": {}}


@_contextlib.contextmanager
def cached():
    """While it lasts, a weight that is worked out from others is worked out once."""
    _CACHE["on"] += 1
    try:
        yield
    finally:
        _CACHE["on"] -= 1
        if not _CACHE["on"]:
            _CACHE["made"].clear()


class ParametrizationList(torch.nn.ModuleList):
    """The modules a weight is put through, and what it is made from: `original`, or original0, original1 ..."""

    def __init__(self, modules, original, unsafe=False):
        if not len(modules):
            raise ValueError("ParametrizationList requires one or more modules.")
        super().__init__(modules)
        self.unsafe = unsafe
        new = original
        with _t.no_grad():
            for module in reversed(self):
                if hasattr(module, "right_inverse"):
                    try:
                        new = module.right_inverse(new)
                    except NotImplementedError:
                        pass
        if not isinstance(new, (Tensor, tuple, list)):
            raise ValueError(f"'right_inverse' must return a Tensor or a Sequence of tensors (list, tuple...). Got {type(new).__name__}")
        self.is_tensor = isinstance(new, Tensor)
        self.ntensors = 1 if self.is_tensor else len(new)
        wants = original.requires_grad
        if self.is_tensor:
            if isinstance(original, torch.nn.Parameter):
                self.original = original
                original.data = new.data if new is not original else original.data
            else:
                self.register_buffer("original", new)
        else:
            for i, part in enumerate(new):
                part = torch.nn.Parameter(part.detach(), wants) if isinstance(original, torch.nn.Parameter) else part
                (self.register_parameter if isinstance(part, torch.nn.Parameter) else self.register_buffer)(f"original{i}", part)
        if not unsafe:
            made = self()
            if made.dtype is not original.dtype:
                raise ValueError(f"Registering a parametrization may not change the dtype of the tensor, unless `unsafe` flag is enabled.\nunparametrized dtype: "
                                 f"{original.dtype}\nparametrized dtype: {made.dtype}")
            if tuple(made.shape) != tuple(original.shape):
                raise ValueError(f"Registering a parametrization may not change the shape of the tensor, unless `unsafe` flag is enabled.\nunparametrized shape: "
                                 f"{original.shape}\nparametrized shape: {made.shape}")

    def _originals(self):
        return (self.original,) if self.is_tensor else tuple(getattr(self, f"original{i}") for i in _b.range(self.ntensors))

    def right_inverse(self, value):
        with _t.no_grad():
            for module in reversed(self):
                if not hasattr(module, "right_inverse"):
                    raise RuntimeError(f"parametrization {type(module).__name__} does not implement right_inverse.")
                value = module.right_inverse(value)
            for mine, new in zip(self._originals(), (value,) if self.is_tensor else value):
                mine.copy_(new)

    def forward(self):
        made = self[0](*self._originals())
        for module in list(self)[1:]:
            made = module(made)
        return made


def is_parametrized(module, tensor_name=None):
    lists = module._modules.get("parametrizations")
    if lists is None or not isinstance(lists, torch.nn.ModuleDict):
        return False
    return len(lists) > 0 if tensor_name is None else tensor_name in lists


def type_before_parametrizations(module):
    return type(module).__bases__[0] if is_parametrized(module) else type(module)


def register_parametrization(module, tensor_name, parametrization, *, unsafe=False):
    """From here on, module.<tensor_name> is what `parametrization` makes of the tensor that was there."""
    parametrization.train(module.training)
    if is_parametrized(module, tensor_name):
        lists = module.parametrizations[tensor_name]
        if not unsafe:
            now = getattr(module, tensor_name)
            new = parametrization(now)
            if not isinstance(new, Tensor):
                raise ValueError(f"A parametrization must return a tensor. Got {type(new).__name__}.")
            if new.dtype is not now.dtype:
                raise ValueError(f"Registering a parametrization may not change the dtype of the tensor, unless the `unsafe` flag is enabled.\nmodule.{tensor_name}.dtype: "
                                 f"{now.dtype}\nparametrization(module.{tensor_name}).dtype: {new.dtype}")
            if tuple(new.shape) != tuple(now.shape):
                raise ValueError(f"Registering a parametrization may not change the shape of the tensor, unless the `unsafe` flag is enabled.\nmodule.{tensor_name}.shape: "
                                 f"{now.shape}\nparametrization(module.{tensor_name}).shape: {new.shape}")
            if hasattr(parametrization, "right_inverse"):
                lists_value = parametrization.right_inverse(now)
                for other in reversed(lists):
                    lists_value = other.right_inverse(lists_value) if hasattr(other, "right_inverse") else lists_value
                with _t.no_grad():
                    for mine, part in zip(lists._originals(), (lists_value,) if lists.is_tensor else lists_value):
                        mine.copy_(part)
        lists.append(parametrization)
        lists.unsafe |= unsafe
        return module
    if tensor_name not in module._parameters and tensor_name not in module._buffers:
        raise ValueError(f"Module '{module}' does not have a parameter, a buffer, or a parametrized element with name '{tensor_name}'")
    original = getattr(module, tensor_name)
    made = ParametrizationList([parametrization], original, unsafe)
    module._parameters.pop(tensor_name, None)
    module._buffers.pop(tensor_name, None)
    if not is_parametrized(module):
        was = type(module)
        module.__class__ = type("Parametrized" + was.__name__, (was,), {"__reduce_ex__": _refuse_pickle})
        module.parametrizations = torch.nn.ModuleDict()

    def get(self):
        if not _CACHE["on"]:
            return self.parametrizations[tensor_name]()
        key = id(self), tensor_name
        if key not in _CACHE["made"]:
            _CACHE["made"][key] = self.parametrizations[tensor_name]()
        return _CACHE["made"][key]
    setattr(type(module), tensor_name, property(get, lambda self, value: self.parametrizations[tensor_name].right_inverse(value)))
    module.parametrizations[tensor_name] = made
    return module


def _refuse_pickle(self, protocol):
    raise RuntimeError("Serialization of parametrized modules is only supported through state_dict().")


def remove_parametrizations(module, tensor_name, leave_parametrized=True):
    if not is_parametrized(module, tensor_name):
        raise ValueError(f"Module {module} does not have a parametrization on {tensor_name}")
    lists = module.parametrizations[tensor_name]
    original = lists.original if lists.is_tensor else None
    if leave_parametrized:
        with _t.no_grad():
            value = getattr(module, tensor_name)
        if original is not None:
            original.data = value.detach().clone()
        else:
            wants = _b.any(p.requires_grad for p in lists._originals())
            original = torch.nn.Parameter(value.detach().clone(), wants)
    elif original is None:
        raise ValueError("Cannot leave unparametrized (`leave_parametrized=False`) a tensor that is parametrized in terms of a sequence of tensors.")
    delattr(type(module), tensor_name)
    del module.parametrizations[tensor_name]
    (module.register_parameter if isinstance(original, torch.nn.Parameter) else module.register_buffer)(tensor_name, original)
    if not is_parametrized(module):
        del module._modules["parametrizations"]
        module.__class__ = type(module).__bases__[0]
    return module


def transfer_parametrizations_and_params(from_module, to_module, tensor_name=None):
    if is_parametrized(from_module):
        for name in list(from_module.parametrizations) if tensor_name is None else [tensor_name]:
            for part in from_module.parametrizations[name]:
                register_parametrization(to_module, name, part)
            lists = from_module.parametrizations[name]
            for i, p in enumerate(lists._originals()):
                setattr(to_module.parametrizations[name], "original" if lists.is_tensor else f"original{i}", p)
    return to_module


class _WeightNorm(torch.nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.dim = -1 if dim is None else dim

    def forward(self, weight_g, weight_v):
        return _weight_from(weight_v, weight_g, self.dim)

    def right_inverse(self, weight):
        return norm_except_dim(weight, 2, self.dim), weight


class _SpectralNorm(torch.nn.Module):
    def __init__(self, weight, n_power_iterations=1, dim=0, eps=1e-12):
        super().__init__()
        nd = weight.ndim
        if not -nd <= dim < nd:
            raise IndexError(f"Dimension out of range (expected to be in range of [-{nd}, {nd - 1}] but got {dim})")
        if n_power_iterations <= 0:
            raise ValueError(f"Expected n_power_iterations to be positive, but got n_power_iterations={n_power_iterations}")
        self.dim, self.eps = dim % nd, eps
        if nd > 1:
            self.n_power_iterations = n_power_iterations
            table = _as_table(weight, self.dim)
            h, w = table.shape
            self.register_buffer("_u", F.normalize(zeros(h, dtype=weight.dtype).normal_(0, 1), dim=0, eps=eps))
            self.register_buffer("_v", F.normalize(zeros(w, dtype=weight.dtype).normal_(0, 1), dim=0, eps=eps))
            self._power(table, 15)

    def _power(self, table, times):
        with _t.no_grad():
            for _ in _b.range(times):
                self._u.copy_(F.normalize(_ops.mv(table, self._v), dim=0, eps=self.eps))
                self._v.copy_(F.normalize(_ops.mv(table.t(), self._u), dim=0, eps=self.eps))

    def forward(self, weight):
        if weight.ndim == 1:
            return F.normalize(weight, dim=0, eps=self.eps)
        table = _as_table(weight, self.dim)
        if self.training:
            self._power(table, self.n_power_iterations)
        return weight / _ops.dot(self._u.clone(), _ops.mv(table, self._v.clone()))

    def right_inverse(self, value):
        return value


class _Orthogonal(torch.nn.Module):
    """Makes an orthogonal matrix of any one: by the matrix exponential, Cayley's map, or reflections."""

    def __init__(self, weight, orthogonal_map, *, use_trivialization=True):
        super().__init__()
        self.shape, self.orthogonal_map = tuple(weight.shape), orthogonal_map
        if use_trivialization:
            self.register_buffer("base", None)

    def forward(self, X):
        n, k = X.shape[-2:]
        turned = n < k
        if turned:
            X, n, k = X.mT, k, n
        one = _ops.eye(n, dtype=X.dtype)
        if self.orthogonal_map == "householder":
            A = X
            size = 2.0 / (1.0 + A.tril(-1).pow(2).sum(-2))
            Q = _linalg.householder_product(A, size)
            Q = Q * A.diagonal(0, -2, -1).sign().unsqueeze(-2)
        else:
            X = X.tril()
            if n != k:
                X = cat([X, zeros(tuple(X.shape[:-1]) + (n - k,), dtype=X.dtype)], -1)
            A = X - X.mT
            if self.orthogonal_map == "matrix_exp":
                Q = _linalg.matrix_exp(A)
            else:
                Q = _linalg.solve(one + A * -0.5, one + A * 0.5)
            Q = Q[..., :k] if n != k else Q
        if getattr(self, "base", None) is not None:
            Q = _ops.matmul(self.base, Q)
        return Q.mT if turned else Q

    def right_inverse(self, Q):
        if tuple(Q.shape) != self.shape:
            raise ValueError(f"Expected a matrix or batch of matrices of shape {self.shape}. Got a tensor of shape {tuple(Q.shape)}.")
        turned = Q.shape[-2] < Q.shape[-1]
        Q = Q.mT if turned else Q
        n, k = Q.shape[-2:]
        if not hasattr(self, "base"):
            if self.orthogonal_map != "householder":
                raise NotImplementedError("It is not possible to assign to the matrix exponential or the Cayley parametrizations when use_trivialization=False.")
            A, tau = _linalg.geqrf(Q)
            line = A.diagonal(0, -2, -1).sign()
            line = where(tau == 0.0, line * -1, line)
            A = A - _ops.diag_embed(A.diagonal(0, -2, -1)) if n == k else A.tril(-1) + A.triu(1)
            full_ = _ops.zeros(tuple(A.shape), dtype=A.dtype)
            at = _ops.arange(k)
            full_[..., at, at] = line
            return (A + full_).mT if turned else A + full_
        if n == k:
            if not _orthogonal_already(Q):
                Q = _made_orthogonal(Q)
            else:
                Q = Q.clone()
        else:
            more = zeros(tuple(Q.shape[:-1]) + (n - k,), dtype=Q.dtype).normal_()
            Q = _made_orthogonal(cat([Q, more], -1))
        self.base = Q
        start = _ops.zeros(self.shape, dtype=Q.dtype)
        at = _ops.arange(_b.min(self.shape[-2:]))
        start[..., at, at] = -1.0 if self.orthogonal_map == "householder" else 0.0
        return start


def _orthogonal_already(Q):
    n, k = Q.shape[-2:]
    apart = _ops.matmul(Q.mT, Q) - _ops.eye(k, dtype=Q.dtype)
    return _b.bool((apart.abs() < 10.0 * n * float(_np.finfo(Q._a.dtype).eps)).all())


def _made_orthogonal(A):
    X, tau = _linalg.geqrf(A)
    return _linalg.householder_product(X, tau) * X.diagonal(0, -2, -1).sign().unsqueeze(-2)


def _checked_tensor(module, name):
    weight = getattr(module, name, None)
    if not isinstance(weight, Tensor):
        raise ValueError(f"Module '{module}' has no parameter or buffer with name '{name}'")
    return weight


def _parametrized_weight_norm(module, name="weight", dim=0):
    _checked_tensor(module, name)
    register_parametrization(module, name, _WeightNorm(dim), unsafe=True)

    def older(state_dict, prefix, *rest):
        for old, new in (("_g", "original0"), ("_v", "original1")):
            if f"{prefix}{name}{old}" in state_dict:
                state_dict[f"{prefix}parametrizations.{name}.{new}"] = state_dict.pop(f"{prefix}{name}{old}")
    module._register_load_state_dict_pre_hook(older)
    return module


def _parametrized_spectral_norm(module, name="weight", n_power_iterations=1, eps=1e-12, dim=None):
    weight = _checked_tensor(module, name)
    dim = (1 if type(module).__name__.startswith("ConvTranspose") else 0) if dim is None else dim
    return register_parametrization(module, name, _SpectralNorm(weight, n_power_iterations, dim, eps))


def orthogonal(module, name="weight", orthogonal_map=None, *, use_trivialization=True):
    """Keeps a weight orthogonal while it is learned."""
    weight = _checked_tensor(module, name)
    if weight.ndim < 2:
        raise ValueError(f"Expected a matrix or batch of matrices. Got a tensor of {weight.ndim} dimensions.")
    if orthogonal_map is None:
        orthogonal_map = "matrix_exp" if weight.shape[-2] == weight.shape[-1] or weight.dtype.category == 3 else "householder"
    if orthogonal_map not in ("matrix_exp", "cayley", "householder"):
        raise ValueError(f'orthogonal_map has to be one of "matrix_exp", "cayley", "householder". Got: {orthogonal_map}')
    return register_parametrization(module, name, _Orthogonal(weight, orthogonal_map, use_trivialization=use_trivialization), unsafe=True)


# ---- settings, most of which change nothing here ------------------------------------------------------------------------------------------

_SETTINGS = {"matmul": "highest", "deterministic": "default", "anomaly": False, "warn": False, "autocast": {"cpu": [False, _t.bfloat16], "cuda": [False, _t.float16]}, "cache": True}


def get_float32_matmul_precision():
    return _SETTINGS["matmul"]


def set_float32_matmul_precision(precision):
    if precision not in ("highest", "high", "medium"):
        raise RuntimeError(f'{precision} is not one of "highest", "high", or "medium"; the current precision stays {_SETTINGS["matmul"]}')
    _SETTINGS["matmul"] = precision


def get_deterministic_debug_mode():
    return {"default": 0, "warn": 1, "error": 2}[_SETTINGS["deterministic"]]


def set_deterministic_debug_mode(debug_mode):
    mode = ("default", "warn", "error")[debug_mode] if isinstance(debug_mode, int) else debug_mode
    if mode not in ("default", "warn", "error"):
        raise RuntimeError(f"invalid value of debug_mode, expected one of `default`, `warn`, `error`, but got {debug_mode}")
    _SETTINGS["deterministic"] = mode


def use_deterministic_algorithms(mode, *, warn_only=False):
    """Remembered, and that is all: everything here is deterministic."""
    _SETTINGS["deterministic"] = ("warn" if warn_only else "error") if mode else "default"


def are_deterministic_algorithms_enabled():
    return _SETTINGS["deterministic"] != "default"


def is_deterministic_algorithms_warn_only_enabled():
    return _SETTINGS["deterministic"] == "warn"


def set_warn_always(b):
    _SETTINGS["warn"] = _b.bool(b)


def is_warn_always_enabled():
    return _SETTINGS["warn"]


def set_anomaly_enabled(mode, check_nan=True):
    """Remembered, and that is all."""
    _SETTINGS["anomaly"] = _b.bool(mode)


def is_anomaly_enabled():
    return _SETTINGS["anomaly"]


def is_anomaly_check_nan_enabled():
    return True


def is_inference_mode_enabled():
    return not _STATE["grad"]


def set_flush_denormal(mode):
    """Numbers too small for their exponent are always kept here: says that it could not be done when that is not what is asked for."""
    return not mode


def get_default_device():
    """Where new tensors go."""
    return _t._STATE["device"] or _t._CPU


def set_default_device(device):
    """Makes new tensors go to the CPU, or to "meta"."""
    where = None if device is None else _t.device(device)
    _t._on_meta(where)
    _t._set_default_device(where)


def get_device(input):
    return -1


def is_vulkan_available():
    return False


def compiled_with_cxx11_abi():
    return True


def init_num_threads():
    pass


def set_default_tensor_type(t):
    name = t if isinstance(t, str) else t.__name__
    _t.set_default_dtype(_LEGACY[name.rpartition(".")[2]].kind)


class autocast(_contextlib.ContextDecorator):
    """torch.autocast. What it would choose a dtype for stays in the dtype of its operands here: on a processor the narrower
    dtypes save no time. It remembers what is asked for, and says once that it changes nothing."""

    def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        if not isinstance(device_type, str):
            raise ValueError(f"Expected `device_type` of type `str`, got: `{type(device_type)}`")
        self.device, self.fast_dtype = device_type, dtype or _SETTINGS["autocast"].get(device_type, [False, _t.float16])[1]
        self._enabled = _b.bool(enabled)
        if enabled and device_type == "cpu":
            _warnings.warn("party.torch's autocast leaves every operation in the dtype of its operands", stacklevel=2)

    def __enter__(self):
        self._was = list(_SETTINGS["autocast"].get(self.device, [False, None]))
        _SETTINGS["autocast"][self.device] = [self._enabled, self.fast_dtype]
        return self

    def __exit__(self, *exc):
        _SETTINGS["autocast"][self.device] = self._was
        return False


def is_autocast_enabled(device_type="cuda"):
    return _SETTINGS["autocast"].get(device_type, [False])[0]


def set_autocast_enabled(device_type, enabled=None):
    device_type, enabled = ("cuda", device_type) if enabled is None else (device_type, enabled)
    _SETTINGS["autocast"].setdefault(device_type, [False, _t.float16])[0] = _b.bool(enabled)


def get_autocast_dtype(device_type):
    return _SETTINGS["autocast"].get(device_type, [False, _t.float16])[1]


def set_autocast_dtype(device_type, dtype):
    _SETTINGS["autocast"].setdefault(device_type, [False, None])[1] = dtype


def is_autocast_cpu_enabled():
    return is_autocast_enabled("cpu")


def get_autocast_cpu_dtype():
    return get_autocast_dtype("cpu")


def get_autocast_gpu_dtype():
    return get_autocast_dtype("cuda")


def set_autocast_cpu_enabled(enabled):
    set_autocast_enabled("cpu", enabled)


def set_autocast_cpu_dtype(dtype):
    set_autocast_dtype("cpu", dtype)


def set_autocast_gpu_dtype(dtype):
    set_autocast_dtype("cuda", dtype)


def is_autocast_cache_enabled():
    return _SETTINGS["cache"]


def set_autocast_cache_enabled(enabled):
    _SETTINGS["cache"] = _b.bool(enabled)


def clear_autocast_cache():
    pass


class GradScaler:
    """torch.GradScaler: makes a loss larger so that small gradients in float16 are not lost, and the gradients smaller again before a step."""

    def __init__(self, device="cuda", init_scale=2.0 ** 16, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000, enabled=True):
        self._enabled = _b.bool(enabled) and str(device) == "cpu"
        if enabled and not self._enabled:
            _warnings.warn(f"torch.{device}.amp.GradScaler is enabled, but {str(device).upper()} is not available.  Disabling.")
        self._scale, self._growth, self._backoff, self._interval, self._good = init_scale, growth_factor, backoff_factor, growth_interval, 0
        self._seen = {}

    def scale(self, outputs):
        if not self._enabled:
            return outputs
        return outputs * self._scale if isinstance(outputs, Tensor) else type(outputs)(self.scale(x) for x in outputs)

    def unscale_(self, optimizer):
        if not self._enabled:
            return
        if id(optimizer) in self._seen:
            raise RuntimeError("unscale_() has already been called on this optimizer since the last update().")
        bad = False
        with _t.no_grad():
            for group in optimizer.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        bad = bad or not _b.bool(p.grad.isfinite().all())
                        p.grad.mul_(1.0 / self._scale)
        self._seen[id(optimizer)] = bad

    def step(self, optimizer, *args, **kwargs):
        if not self._enabled:
            return optimizer.step(*args, **kwargs)
        if id(optimizer) not in self._seen:
            self.unscale_(optimizer)
        return None if self._seen[id(optimizer)] else optimizer.step(*args, **kwargs)

    def update(self, new_scale=None):
        if not self._enabled:
            return
        if new_scale is not None:
            self._scale = float(new_scale)
        elif _b.any(self._seen.values()):
            self._scale, self._good = self._scale * self._backoff, 0
        else:
            self._good += 1
            if self._good == self._interval:
                self._scale, self._good = self._scale * self._growth, 0
        self._seen.clear()

    def get_scale(self):
        return self._scale if self._enabled else 1.0

    def is_enabled(self):
        return self._enabled

    def state_dict(self):
        return {"scale": self._scale, "growth_factor": self._growth, "backoff_factor": self._backoff, "growth_interval": self._interval,
                "_growth_tracker": self._good} if self._enabled else {}

    def load_state_dict(self, state):
        if self._enabled:
            self._scale, self._growth, self._backoff, self._interval, self._good = (state[k] for k in ("scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"))


# ---- functions of functions --------------------------------------------------------------------------------------------------------------------

def checkpoint(function, *args, use_reentrant=None, preserve_rng_state=True, context_fn=None, determinism_check="default", debug=False, early_stop=True,
               respect_saved_tensors_hooks=None, **kwargs):
    """torch.utils.checkpoint: calls the function. It keeps what its gradient needs, so it saves no memory here."""
    return function(*args, **kwargs)


def checkpoint_sequential(functions, segments, input, use_reentrant=None, **kwargs):
    for fn in functions.children() if isinstance(functions, torch.nn.Sequential) else functions:
        input = fn(input)
    return input


def vmap(func, in_dims=0, out_dims=0, randomness="error", *, chunk_size=None):
    """func for each slice of its arguments along in_dims, the results put together along out_dims: one call after the other."""
    def spread(arg, dim):
        """(how many slices, the function that gives the i-th)"""
        if dim is None:
            return None, lambda i: arg
        if isinstance(arg, Tensor):
            d = _dim(dim, arg.ndim)
            return arg.shape[d], lambda i: arg.select(d, i)
        items = arg.items() if isinstance(arg, dict) else enumerate(arg)
        parts = {k: spread(v, dim[k] if isinstance(dim, (tuple, list, dict)) else dim) for k, v in items}
        counts = {n for n, _ in parts.values() if n is not None}
        if len(counts) > 1:
            raise ValueError(f"vmap: Expected all tensors to have the same size in the mapped dimension, got sizes {sorted(counts)} for the mapped dimension")
        pick = lambda i: {k: p[1](i) for k, p in parts.items()}
        return (counts.pop() if counts else None), pick if isinstance(arg, dict) else lambda i: type(arg)(pick(i).values()) if type(arg) in (tuple, list) else type(arg)(*pick(i).values())

    def together(results, dim):
        first = results[0]
        if isinstance(first, Tensor):
            if dim is None:
                return first
            made = stack(results, 0)
            return made if dim == 0 else made.movedim(0, dim)
        if isinstance(first, dict):
            return {k: together([r[k] for r in results], dim[k] if isinstance(dim, dict) else dim) for k in first}
        if isinstance(first, (tuple, list)):
            dims = dim if isinstance(dim, (tuple, list)) else [dim] * len(first)
            made = [together([r[k] for r in results], dims[k]) for k in _b.range(len(first))]
            return type(first)(made) if type(first) in (tuple, list) else type(first)(*made)
        raise ValueError(f"vmap({getattr(func, '__name__', func)}, ...): `{getattr(func, '__name__', func)}` must only return Tensors, got type {type(first)} as a return.")

    @_functools.wraps(func)
    def mapped(*args, **kwargs):
        dims = in_dims if isinstance(in_dims, (tuple, list)) else (in_dims,) * len(args)
        if len(dims) != len(args):
            raise ValueError(f"vmap: in_dims is not compatible with the structure of inputs. in_dims has {len(dims)} elements but inputs has {len(args)}")
        count, pick = spread(tuple(args), tuple(dims))
        more, pick_more = spread(kwargs, 0) if kwargs else (None, lambda i: {})
        count = more if count is None else count
        if count is None:
            raise ValueError("vmap: at least one of the inputs must be mapped over a dimension")
        return together([func(*pick(i), **pick_more(i)) for i in _b.range(count)], out_dims)
    return mapped


class _Context:
    """What an autograd.Function keeps from its forward for its backward."""

    def __init__(self, needs):
        self.needs_input_grad, self.saved_tensors = needs, ()
        self._fixed, self._zeros = (), True

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors

    def mark_non_differentiable(self, *tensors):
        self._fixed = tuple(id(t) for t in tensors)

    def mark_dirty(self, *tensors):
        pass

    def set_materialize_grads(self, value):
        self._zeros = value


class Function:
    """torch.autograd.Function: an operation whose gradient is written by hand, in its backward."""

    @staticmethod
    def forward(*args, **kwargs):
        raise NotImplementedError("You must implement the forward function for custom autograd.Function.")

    @staticmethod
    def backward(ctx, *grads):
        raise NotImplementedError("Implementing the backward or vjp function is required to use your custom autograd.Function with backward mode AD.")

    @classmethod
    def apply(cls, *args, **kwargs):
        recorded = _STATE["grad"] and _b.any(isinstance(a, Tensor) and a._wants for a in args)
        ctx = _Context(tuple(recorded and isinstance(a, Tensor) and a._wants for a in args))
        apart = "setup_context" in {name for kind in cls.__mro__ if kind is not Function for name in vars(kind)}
        with _t.no_grad():
            made = cls.forward(*args, **kwargs) if apart else cls.forward(ctx, *args, **kwargs)
            if apart:
                cls.setup_context(ctx, args, made)
        if not recorded:
            return made
        outs = list(made) if isinstance(made, (tuple, list)) else [made]
        at = [i for i, o in enumerate(outs) if isinstance(o, Tensor) and o.dtype.category >= 2 and id(o) not in ctx._fixed]
        parents = [a for a in args if isinstance(a, Tensor)]
        node = cls.__name__ + "Backward"

        def back(grads):
            given = [None] * len(outs)
            for i, g in zip(at, grads):
                given[i] = g
            if ctx._zeros:
                given = [zeros_like(o) if g is None and isinstance(o, Tensor) else g for g, o in zip(given, shapes)]
            found = cls.backward(ctx, *given)
            found = found if isinstance(found, (tuple, list)) else (found,)
            if len(found) < len(args) or _b.any(g is not None for g in found[len(args):]):
                raise RuntimeError(f"function {node} returned an incorrect number of gradients (expected {len(args)}, got {len(found)})")
            return [g for a, g in zip(args, found) if isinstance(a, Tensor)]
        shapes = [_t._share(o) if isinstance(o, Tensor) else None for o in outs]
        arrays = [outs[i]._a for i in at]
        new = [_made(arrays[0], node, tuple(parents), lambda g: back([g]))] if len(at) == 1 else _linalg._several(node, parents, arrays, lambda g, o: back(g)) if at else []
        for i, o in zip(at, new):
            outs[i] = o
        return type(made)(outs) if isinstance(made, (tuple, list)) else outs[0]


def _as_tuple(x):
    return (x,) if isinstance(x, Tensor) else tuple(x)


def _given_back(x, single):
    return x[0] if single else tuple(x)


def _called(func, inputs, create_graph):
    """(the inputs as places to ask gradients at, the outputs, is there one of each)"""
    asked = [x.view_as(x) if create_graph and x._wants else x.detach().requires_grad_() for x in _as_tuple(inputs)]
    with _t.enable_grad():
        made = func(*asked)
    if not isinstance(made, Tensor) and not (isinstance(made, (tuple, list)) and _b.all(isinstance(o, Tensor) for o in made)):
        raise TypeError("The outputs of the user-provided function must be either a Tensor or a tuple of Tensors")
    return asked, _as_tuple(made), isinstance(inputs, Tensor), isinstance(made, Tensor)


def _gradients(outs, asked, seeds, create_graph):
    """The gradients at `asked`, zeros where there is none."""
    with _t.enable_grad():
        pairs = [(o, s) for o, s in zip(outs, seeds) if o._wants]
        if not pairs:
            return [zeros_like(x) for x in asked]
        found = _t.grad([o for o, _ in pairs], asked, [s for _, s in pairs], retain_graph=True, create_graph=create_graph, allow_unused=True)
    return [zeros_like(x) if g is None else g if create_graph else g.detach() for g, x in zip(found, asked)]


def jacobian(func, inputs, create_graph=False, strict=False, vectorize=False, strategy="reverse-mode"):
    """How every number func gives changes with every number of its inputs."""
    asked, outs, one_in, one_out = _called(func, inputs, create_graph)
    rows = []
    for o in outs:
        parts = [[] for _ in asked]
        for k in _b.range(o.numel()):
            seed = zeros(o.numel(), dtype=o.dtype)
            seed[k] = 1.0
            for part, g in zip(parts, _gradients([o], asked, [seed.reshape(tuple(o.shape))], create_graph)):
                part.append(g)
        rows.append(_given_back([stack(part).reshape(tuple(o.shape) + tuple(x.shape)) if part else zeros(tuple(o.shape) + tuple(x.shape)) for part, x in zip(parts, asked)], one_in))
    return _given_back(rows, one_out)


def _one_number(made):
    if not isinstance(made, Tensor) or made.numel() != 1:
        raise RuntimeError("The Tensor returned by the function given to hessian should contain a single element")
    return made.reshape(())


def hessian(func, inputs, create_graph=False, strict=False, vectorize=False, outer_jacobian_strategy="reverse-mode"):
    one = isinstance(inputs, Tensor)

    def slope(*xs):
        with _t.enable_grad():
            made = jacobian(lambda *ys: _one_number(func(*ys)), xs[0] if one else xs, create_graph=True)
        return made
    return jacobian(slope, inputs, create_graph=create_graph)


def vjp(func, inputs, v=None, create_graph=False, strict=False):
    asked, outs, one_in, one_out = _called(func, inputs, create_graph)
    if v is None and (len(outs) != 1 or outs[0].numel() != 1):
        raise RuntimeError("The vector v can only be None if the user-provided function returns a single Tensor with a single element.")
    seeds = [_ops.ones_like(outs[0])] if v is None else _as_tuple(v)
    found = _gradients(outs, asked, seeds, create_graph)
    return _given_back(outs if create_graph else [o.detach() for o in outs], one_out), _given_back(found, one_in)


def jvp(func, inputs, v=None, create_graph=False, strict=False):
    """(what func gives, how it changes when the inputs go in the direction v): a gradient of a gradient."""
    asked, outs, _, one_out = _called(func, inputs, create_graph)
    if v is None and (len(asked) != 1 or asked[0].numel() != 1):
        raise RuntimeError("The vector v can only be None if the input to the user-provided function is a single Tensor with a single element.")
    v = [_ops.ones_like(asked[0])] if v is None else _as_tuple(v)
    dummies = [zeros_like(o).requires_grad_() for o in outs]
    back = _gradients(outs, asked, dummies, True)
    found = _gradients(back, dummies, v, create_graph)
    return _given_back(outs if create_graph else [o.detach() for o in outs], one_out), _given_back(found, one_out)


def vhp(func, inputs, v=None, create_graph=False, strict=False):
    asked, outs, one_in, _ = _called(func, inputs, create_graph)
    v = [_ops.ones_like(asked[0])] if v is None else _as_tuple(v)
    slopes = _gradients([_one_number(outs[0]) if len(outs) == 1 else _one_number(outs)], asked, [torch.ones((), dtype=outs[0].dtype)], True)
    found = _gradients(slopes, asked, v, create_graph)
    return outs[0] if create_graph else outs[0].detach(), _given_back(found, one_in)


hvp = vhp           # (a second derivative is the same from both sides)


class detect_anomaly(_contextlib.ContextDecorator):
    """torch.autograd.detect_anomaly: nothing is looked for here."""

    def __init__(self, check_nan=True):
        self._mode = True

    def __enter__(self):
        self._was = _SETTINGS["anomaly"]
        _SETTINGS["anomaly"] = self._mode

    def __exit__(self, *exc):
        _SETTINGS["anomaly"] = self._was
        return False


class set_detect_anomaly(detect_anomaly):
    def __init__(self, mode, check_nan=True):
        self._mode, self._was = _b.bool(mode), _SETTINGS["anomaly"]
        _SETTINGS["anomaly"] = self._mode

    def __enter__(self):
        pass


def cond(pred, true_fn, false_fn, operands=()):
    return (true_fn if pred else false_fn)(*operands)


def while_loop(cond_fn, body_fn, carried_inputs):
    state = tuple(carried_inputs)
    while cond_fn(*state):
        state = body_fn(*state)
        state = state if isinstance(state, tuple) else tuple(state) if isinstance(state, list) else (state,)
    return state


def sym_not(a):
    return not a


def sym_max(a, b):
    return _b.max(a, b)


def sym_min(a, b):
    return _b.min(a, b)


def sym_sum(args):
    return _b.sum(args)


def sym_ite(b, t, f):
    return t if b else f


def sym_int(a):
    return _b.int(a)


def sym_float(a):
    return _b.float(a)


sym_sqrt = _math.sqrt


def is_storage(obj):
    return False


def typename(obj):
    """The name of a thing's type with its module."""
    if isinstance(obj, Tensor):
        return obj.type()
    kind = obj if isinstance(obj, type) or callable(obj) and hasattr(obj, "__qualname__") else type(obj)
    module = getattr(kind, "__module__", "") or ""
    return kind.__qualname__ if module in ("", "builtins") else f"{module}.{kind.__qualname__}"


def assert_close(actual, expected, *, allow_subclasses=True, rtol=None, atol=None, equal_nan=False, check_device=True, check_dtype=True, check_layout=True,
                 check_stride=False, msg=None):
    """Raises an AssertionError that says where two tensors, numbers, or sequences or mappings of them are apart."""
    if (rtol is None) != (atol is None):
        raise ValueError(f"Both 'rtol' and 'atol' must be either specified or unspecified, but got no {'rtol' if rtol is None else 'atol'}")

    def fail(text):
        raise AssertionError(text if msg is None else msg(text) if callable(msg) else msg)
    again = lambda a, b: assert_close(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan, check_dtype=check_dtype, msg=msg)
    if isinstance(actual, dict) and isinstance(expected, dict):
        if actual.keys() != expected.keys():
            fail("The keys of the mappings do not match")
        for k in expected:
            again(actual[k], expected[k])
        return
    if isinstance(actual, (tuple, list)) and isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            fail(f"The length of the sequences mismatch: {len(actual)} != {len(expected)}")
        for a, b in zip(actual, expected):
            again(a, b)
        return
    one = not isinstance(actual, Tensor)
    if one != (not isinstance(expected, Tensor)):
        raise TypeError(f"No comparison pair was able to handle inputs of type {type(actual)} and {type(expected)}.")
    a, b = (torch.tensor(x, dtype=float64 if isinstance(x, float) else None) if one else x.detach() for x in (actual, expected))
    if tuple(a.shape) != tuple(b.shape):
        fail(f"The values for attribute 'shape' do not match: {a.shape} != {b.shape}.")
    if check_dtype and a.dtype is not b.dtype:
        fail(f"The values for attribute 'dtype' do not match: {a.dtype} != {b.dtype}.")
    if rtol is None:
        near = {"float16": (1e-3, 1e-5), "float32": (1.3e-6, 1e-5), "complex64": (1.3e-6, 1e-5), "float64": (1e-7, 1e-7), "complex128": (1e-7, 1e-7)}
        rtol, atol = (_b.max(near.get(x.dtype.name, (0.0, 0.0))[i] for x in (a, b)) for i in (0, 1))
    d = _t.promote_types(a.dtype, b.dtype)
    a, b = a.to(d), b.to(d)
    ok = _ops.isclose(a, b, rtol, atol, equal_nan) if d.category >= 2 else (a.to(float64) - b.to(float64)).abs() <= atol + rtol * b.to(float64).abs()
    if not _b.bool(ok.all()):
        wrong = int((~ok).sum())
        apart = (a - b if d is not bool_ else a ^ b).abs().to(float64) if d.category < 3 else (a - b).abs().to(float64)
        fail(f"{'Scalars' if one else 'Tensor-likes'} are not close!\n\nMismatched elements: {wrong} / {ok.numel()} ({100 * wrong / ok.numel():.1f}%)\n"
             f"Greatest absolute difference: {float(apart.max())} (up to {atol} allowed)")


def cross(input, other, dim=None, *, out=None):
    if dim is None:
        dim = next((i for i, n in enumerate(input.shape) if n == 3), None)
        if dim is None:
            raise RuntimeError("no dimension of size 3 in input")
    return _linalg.cross(input, other, dim=dim, out=out)


def fill(input, value):
    """A tensor like this one, with `value` everywhere."""
    if not isinstance(value, Tensor):
        return _made(_ops.full_like(input, value)._a, "FillBackward0", (input,), lambda g: (zeros_like(g),))
    made = _np.array(_np.broadcast_to(value._a, input._a.shape), dtype=input._a.dtype)
    return _made(made, "FillBackward0", (input, value), lambda g: (zeros_like(g), g.sum().reshape(value.shape)))


# ---- more methods of a tensor ------------------------------------------------------------------------------------------------------------------------

def _sum_to_size(self, *size):
    size = tuple(size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size)
    if len(size) > self.ndim or _b.any(n not in (1, have) for n, have in zip(reversed(size), reversed(tuple(self.shape)))):
        raise RuntimeError(f"size {{{list(size)}}} is not expandable to size {{{list(self.shape)}}}.")
    return _reduce_to(self, size)


def _each(self, fn):
    """apply_: every number replaced by what a Python function makes of it."""
    self._a[...] = _np.array([fn(x) for x in self._a.reshape(-1).tolist()], dtype=self._a.dtype).reshape(self._a.shape)
    self._version[0] += 1
    return self


def _each_of_two(self, tensor, fn):
    other = _np.broadcast_to(tensor._a, self._a.shape).reshape(-1).tolist()
    self._a[...] = _np.array([fn(x, y) for x, y in zip(self._a.reshape(-1).tolist(), other)], dtype=self._a.dtype).reshape(self._a.shape)
    self._version[0] += 1
    return self


def _each_of_three(self, x, y, fn):
    rows = [_np.broadcast_to(t._a, self._a.shape).reshape(-1).tolist() for t in (self, x, y)]
    self._a[...] = _np.array([fn(*v) for v in zip(*rows)], dtype=self._a.dtype).reshape(self._a.shape)
    self._version[0] += 1
    return self


def _fill_diagonal(self, fill_value, wrap=False):
    if self.ndim < 2:
        raise RuntimeError("dimensions must larger than 1")
    if self.ndim > 2 and len(set(self.shape)) != 1:
        raise RuntimeError("all dimensions of input must be of equal length")
    n = _b.min(self.shape)
    at = [_np.arange(n)] * self.ndim
    made = _ops.index_put(_ops._alias(self), tuple(_wrap(p) for p in at), torch.tensor(fill_value, dtype=self.dtype))
    if wrap and self.ndim == 2 and self.shape[0] > self.shape[1] + 1:
        places = _np.arange(0, self.numel(), self.shape[1] + 1)
        made = _ops._put_at(_ops._alias(self), places, fill_value)
    return _t._replace(self, made)


def _resize(self, *size, memory_format=None):
    """The tensor with another shape, and as many of its numbers as that has room for."""
    size = [int(n) for n in (size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size)]
    if self._wants:
        raise RuntimeError("cannot resize variables that require grad")
    need, have = _math.prod(size), _np._ordered(self._a).reshape(-1)
    if need <= have.size and _np._f_in_order(self._a):
        self._a = have[:need].reshape(size)
        return self
    made = _np.zeros(need, self._a.dtype)
    made[:_b.min(need, have.size)] = have[:need]
    self._a = made.reshape(size)
    return self


def _new(self, *args, **kwargs):
    """The legacy constructor: a tensor of this one's dtype."""
    return _legacy(self.dtype, *args)


def _legacy(kind, *args):
    """What torch.FloatTensor(...) and t.new(...) do: shapes as separate numbers, or data."""
    if not args:
        return zeros(0, dtype=kind)
    first = args[0]
    if isinstance(first, _t.Size):
        return zeros(tuple(first), dtype=kind)
    if _b.all(isinstance(n, int) and not isinstance(n, _b.bool) for n in args):
        return zeros(*args, dtype=kind)
    if len(args) == 1 and isinstance(first, Tensor):
        if first.dtype is not kind and kind is not None:
            raise TypeError(f"expected {_type_name(kind)} (got {first.type()})")
        return _t._share(first)
    if len(args) == 1 and isinstance(first, (list, tuple, _np.ndarray, _b.range)):
        return torch.tensor(first, dtype=kind)
    raise TypeError(f"new(): invalid arguments {tuple(type(a).__name__ for a in args)}")


def _type_name(kind):
    return "torch." + next(name for name, made in _LEGACY.items() if made.kind is kind)


class _LegacyType(type):
    """torch.FloatTensor and the others: they make tensors of one dtype, and know them."""

    def __call__(cls, *args, dtype=None, device=None):
        return _legacy(cls.kind, *args)

    def __instancecheck__(cls, thing):
        return isinstance(thing, Tensor) and thing.dtype is cls.kind

    def __repr__(cls):
        return f"<class 'torch.{cls.__name__}'>"


_LEGACY = {name: _LegacyType(name, (), {"kind": kind, "dtype": kind, "__module__": "torch"}) for name, kind in (
    ("FloatTensor", float32), ("DoubleTensor", float64), ("HalfTensor", _t.float16), ("LongTensor", int64), ("IntTensor", int32), ("ShortTensor", _t.int16),
    ("CharTensor", _t.int8), ("ByteTensor", _t.uint8), ("BoolTensor", bool_))}


def _tensor_class_init(self, *args, dtype=None, device=None):
    """torch.Tensor(...), which takes a shape as separate numbers, or data."""
    if args and isinstance(args[0], Tensor):
        self._a = args[0]._a
    elif args and args[0] is not None:
        self._a = _legacy(_ops._kind(dtype), *args)._a
    else:
        self._a = zeros(0, dtype=dtype)._a


_type_before = Tensor.type


def _tensor_type(self, dtype=None, non_blocking=False, **kwargs):
    """The name of the tensor's type, or the tensor as another, given as a dtype, a legacy type or its name."""
    if isinstance(dtype, str):
        name = dtype.rpartition(".")[2]
        if name not in _LEGACY:
            raise ValueError(f"invalid type: '{dtype}'")
        dtype = _LEGACY[name]
    return _type_before(self, dtype.kind if isinstance(dtype, _LegacyType) else dtype)


def _set(self, source=None, storage_offset=0, size=None, stride=None):
    """Makes the tensor look at another one's memory."""
    if source is None:
        self._a = _np.zeros([0], self._a.dtype)
        return self
    if source.dtype is not self.dtype:
        raise RuntimeError(f"Could not set tensor of type {source.dtype} to a tensor of type {self.dtype}")
    if size is not None:
        source = as_strided(source, size, _row_steps(size) if stride is None else stride, storage_offset)
    self._a = source._a
    return self


def _row_steps(size):
    """The steps of a tensor of this size whose numbers lie in row order."""
    return [_math.prod(size[i + 1:]) for i in _b.range(len(size))]


def _is_set_to(self, tensor):
    return _np._f_address(self._a) == _np._f_address(tensor._a) and tuple(self.shape) == tuple(tensor.shape) and self._a.strides == tensor._a.strides


def _no_cuda(self, *args, **kwargs):
    raise AssertionError("Torch not compiled with CUDA enabled")


def _pinned(self, device=None):
    return self


# methods that are functions of torch, by the same name
_METHODS = """addbmm addmv addr angle as_strided as_strided_scatter conj_physical copysign corrcoef cov deg2rad diagflat diagonal_scatter digamma dsplit erfinv
float_power fmax fmin frac frexp gcd hardshrink heaviside histc histogram hsplit hypot i0 igamma igammac index_reduce is_conj is_distributed is_inference is_neg
is_nonzero is_same_size isneginf isposinf isreal istft lcm ldexp lgamma logaddexp logaddexp2 logcumsumexp logit mode mvlgamma nanmedian nanquantile narrow_copy
nextafter nonzero_static polygamma positive prelu put rad2deg renorm resolve_conj resolve_neg scatter_reduce select_scatter sinc slice_scatter split_with_sizes stft
unsafe_chunk unsafe_split unsafe_split_with_sizes vsplit xlogy""".split()
# the same, in place
_IN_PLACE = """addbmm addmv addr conj_physical copysign deg2rad digamma erfinv float_power frac gcd heaviside hypot i0 igamma igammac index_reduce lcm ldexp lgamma logit
mvlgamma nextafter polygamma put rad2deg renorm sinc xlogy arccos arccosh arcsin arcsinh arctan arctan2 arctanh bitwise_left_shift bitwise_right_shift greater
greater_equal less less_equal not_equal scatter_reduce""".split()
# in-place functions torch has at its top, which are the methods
_TOP_IN_PLACE = """abs_ acos_ acosh_ addmv_ arccos_ arccosh_ arcsin_ arcsinh_ arctan_ arctanh_ asin_ asinh_ atan_ atanh_ ceil_ clamp_ clamp_max_ clamp_min_ clip_ conj_physical_
cos_ cosh_ deg2rad_ detach_ erf_ erfc_ exp2_ exp_ expm1_ fill_ fix_ floor_ frac_ gcd_ i0_ index_put_ lcm_ ldexp_ log10_ log1p_ log2_ log_ logit_ nan_to_num_ neg_ negative_
rad2deg_ reciprocal_ relu_ round_ rsqrt_ sigmoid_ sin_ sinc_ sinh_ sqrt_ square_ tan_ tanh_ trunc_ xlogy_ zero_ as_strided_""".split()


def _in_place_reshape(fn):
    """fn (as_strided, swapaxes ...) done to the tensor itself."""
    def op(self, *args):
        made = fn(_ops._alias(self) if self._wants and _STATE["grad"] else _t._share(self), *args)
        self._a, self._wants, self.grad_fn = made._a, made._wants, made.grad_fn
        return self
    return op


def _install_methods():
    here = globals()
    for name in _METHODS:
        setattr(Tensor, name, here[name] if name in here else getattr(torch, name))
    for name in _IN_PLACE:
        setattr(Tensor, name + "_", _ops._in_place(name + "_", getattr(Tensor, name)))
    for name, fn in _linalg.top.items():
        if name not in ("lu", "lobpcg", "chain_matmul", "svd_lowrank", "pca_lowrank", "lu_unpack", "eig", "symeig", "solve", "lstsq", "matrix_rank"):
            setattr(Tensor, name, fn)
    for name in ("eig", "symeig", "solve", "lstsq"):
        setattr(Tensor, name, _linalg.top[name])
    Tensor.lu = lambda self, pivot=True, get_infos=False: _linalg._old_lu(self, pivot, get_infos)
    Tensor.polygamma, Tensor.polygamma_ = lambda self, n: polygamma(n, self), _ops._in_place("polygamma_", lambda self, n: polygamma(n, self))
    Tensor.gcd, Tensor.lcm = (lambda self, other: gcd(self, other)), (lambda self, other: lcm(self, other))
    Tensor.cross = cross
    Tensor.sgn, Tensor.sgn_ = sgn, _ops._in_place("sgn_", sgn)
    Tensor.adjoint = lambda self: _linalg._mH(self)
    Tensor.mH, Tensor.H = property(_linalg._mH), property(_hermitian)
    Tensor.imag = property(imag)
    Tensor.is_cpu = property(lambda self: True)
    for name in "ipu maia meta mkldnn mps mtia nested sparse_csr vulkan xla xpu".split():
        setattr(Tensor, "is_" + name, property(lambda self: False))
    Tensor.volatile = property(lambda self: False)
    Tensor.layout, Tensor.name, Tensor.output_nr = property(lambda self: torch.strided), property(lambda self: None), property(lambda self: 0)
    Tensor.grad_dtype = property(lambda self: self.dtype if self.grad_fn is None else None)
    Tensor.retains_grad = property(lambda self: self.grad_fn is not None and self.grad_fn.kept is not None)
    Tensor.storage_offset = storage_offset_of
    Tensor.data_ptr = Tensor.const_data_ptr = lambda self: _np._f_address(self._a)
    Tensor.dim_order = lambda self, ambiguity_check=False: tuple(sorted(_b.range(self.ndim), key=lambda d: (-self._a.strides[d], d)))
    Tensor.share_memory_, Tensor.pin_memory, Tensor.to_dense, Tensor.dequantize = _itself, _pinned, (lambda self, dtype=None, masked_grad=None: self if dtype is None else self.to(dtype)), _itself
    Tensor.is_shared, Tensor.is_pinned, Tensor.is_set_to, Tensor.is_coalesced = (lambda self: False), (lambda self, device=None: False), _is_set_to, _not_sparse
    Tensor.apply_, Tensor.map_, Tensor.map2_, Tensor.fill_diagonal_ = _each, _each_of_two, _each_of_three, _fill_diagonal
    Tensor.sum_to_size, Tensor.new, Tensor.set_, Tensor.cuda = _sum_to_size, _new, _set, _no_cuda
    Tensor.resize_, Tensor.resize_as_ = _resize, lambda self, other, memory_format=None: _resize(self, tuple(other.shape))
    Tensor.resize = lambda self, *size: self.reshape(*size)
    Tensor.resize_as = lambda self, other: self.reshape(tuple(other.shape))
    Tensor.new_empty_strided = lambda self, size, stride, dtype=None, **more: empty_strided(size, stride, dtype=dtype or self.dtype)
    Tensor.as_subclass = _as_subclass
    Tensor.module_load = lambda self, other, assign=False: other.detach() if assign else self.detach().clone().copy_(other)
    Tensor.reinforce = _reinforce
    Tensor.swapdims_, Tensor.as_strided_ = _in_place_reshape(_ops.transpose), _in_place_reshape(as_strided)
    Tensor.chalf = Tensor.bfloat16 = _no_dtype
    Tensor.type, Tensor.__init__ = _tensor_type, _tensor_class_init
    Tensor.__reversed__ = lambda self: self.flip(0) if self.ndim else self
    Tensor.__nonzero__, Tensor.__long__ = Tensor.__bool__, Tensor.__int__
    Tensor.__div__, Tensor.__idiv__ = Tensor.__truediv__, Tensor.__itruediv__
    Tensor.__rdiv__ = Tensor.__rtruediv__


def _hermitian(self):
    if self.ndim not in (0, 2):
        raise RuntimeError(f"tensor.H is only supported on matrices (2-D tensors). Got {self.ndim}-D tensor. For batches of matrices, consider using tensor.mH")
    return _linalg._mH(self) if self.ndim else self


def _not_sparse(self):
    raise RuntimeError("is_coalesced expected sparse coordinate tensor layout but got Strided")


def _no_dtype(self, *args, **kwargs):
    raise NotImplementedError("party.torch does not have this dtype yet")


def _reinforce(self, reward):
    raise RuntimeError("reinforce() was removed.\nUse torch.distributions instead.")


def _as_subclass(self, cls):
    made = cls.__new__(cls)
    made._a = self._a
    made._wants, made.grad_fn = self._wants, self.grad_fn
    return made


# ---- putting it all where it belongs --------------------------------------------------------------------------------------------------------------------

# what is here for torch.nn.utils, torch.autograd and others, and not at the top of torch
_ELSEWHERE = set("""storage_offset_of range_ weight_norm remove_weight_norm spectral_norm remove_spectral_norm skip_init fuse_conv_bn_weights fuse_conv_bn_eval
fuse_linear_bn_weights fuse_linear_bn_eval convert_conv2d_weight_memory_format convert_conv3d_weight_memory_format cached ParametrizationList is_parametrized
type_before_parametrizations register_parametrization remove_parametrizations transfer_parametrizations_and_params orthogonal functional_call Function jacobian
hessian vjp jvp vhp hvp detect_anomaly set_detect_anomaly checkpoint checkpoint_sequential assert_close Tensor cat stack expand full zeros zeros_like where float32
float64 int32 int64 bool_""".split())
__all__ = [_n for _n, _v in list(globals().items()) if not _n.startswith("_") and _n not in _ELSEWHERE and callable(_v)
           and getattr(_v, "__module__", "").startswith("party.torch")]
__all__ += ["adjoint", "range", "split_with_sizes"]


def install():
    """Puts everything on party.torch: call it once, when the core and torch.nn are there."""
    here = globals()
    for name in __all__:
        setattr(torch, name, range_ if name == "range" else _linalg._mH if name == "adjoint" else here.get(name) or getattr(_ops, name))
    for name, fn in _linalg.top.items():
        setattr(torch, name, fn)
    for name, kind in _LEGACY.items():
        setattr(torch, name, kind)
    for name in ("clamp_max", "clamp_min"):
        setattr(torch, name, _with_out(getattr(Tensor, name)))
    _install_methods()
    for name in _TOP_IN_PLACE:
        setattr(torch, name, getattr(Tensor, name))
    torch.is_signed = lambda input: input.dtype.is_signed
    torch.resize_as_ = Tensor.resize_as_
    torch.sym_sqrt = _math.sqrt
    torch.has_lapack, torch.has_mkl, torch.has_openmp, torch.has_spectral = True, False, True, True
    for name in ("ModuleDict", "ParameterDict", "BufferDict"):
        if hasattr(torch.nn, name):
            setattr(torch, name, getattr(torch.nn, name))
    _install_modules()


def _install_modules():
    for name, module in (("linalg", _linalg), ("special", _special), ("fft", _fft)):
        setattr(torch, name, _module(name, **{n: getattr(module, n) for n in module.__all__}))
        getattr(torch, name).__all__ = list(module.__all__)
    torch.special.Tensor = torch.fft.Tensor = Tensor
    for name, names in (("clip_grad", "clip_grad_norm clip_grad_norm_ clip_grads_with_norm_ clip_grad_value_ get_total_norm"), ("convert_parameters", "parameters_to_vector vector_to_parameters"),
                        ("fusion", "fuse_conv_bn_eval fuse_conv_bn_weights fuse_linear_bn_eval fuse_linear_bn_weights"), ("init", "skip_init")):
        setattr(torch.nn.utils, name, _module("nn.utils." + name, **{n: globals().get(n) or getattr(torch.nn.utils, n) for n in names.split()}))
    torch.nn.utils.stateless = _module("nn.utils.stateless", functional_call=functional_call)
    utils, parametrized = torch.nn.utils, dict(cached=cached, ParametrizationList=ParametrizationList, is_parametrized=is_parametrized,
                                               type_before_parametrizations=type_before_parametrizations, register_parametrization=register_parametrization,
                                               remove_parametrizations=remove_parametrizations,
                                               transfer_parametrizations_and_params=transfer_parametrizations_and_params)
    utils.parametrize = _module("nn.utils.parametrize", **parametrized)
    utils.parametrizations = _module("nn.utils.parametrizations", orthogonal=orthogonal, weight_norm=_parametrized_weight_norm, spectral_norm=_parametrized_spectral_norm)
    for fn in (weight_norm, remove_weight_norm, spectral_norm, remove_spectral_norm, skip_init, fuse_conv_bn_eval, fuse_conv_bn_weights, fuse_linear_bn_eval,
               fuse_linear_bn_weights, convert_conv2d_weight_memory_format):
        setattr(utils, fn.__name__, fn)
    utils.convert_conv3d_weight_memory_format = convert_conv3d_weight_memory_format
    for name, thing in (("Function", Function), ("detect_anomaly", detect_anomaly), ("set_detect_anomaly", set_detect_anomaly), ("inference_mode", torch.inference_mode), ("Variable", Tensor),
                        ("functional", _module("autograd.functional", jacobian=jacobian, hessian=hessian, vjp=vjp, jvp=jvp, vhp=vhp, hvp=hvp))):
        if not hasattr(torch.autograd, name):
            setattr(torch.autograd, name, thing)
    _sys.modules["party.torch.autograd"], _sys.modules["party.torch.cuda"] = torch.autograd, torch.cuda        # (`from torch.autograd import Function`)
    torch.cuda.amp = _module("cuda.amp", autocast=_functools.partial(autocast, "cuda"), GradScaler=GradScaler)
    torch.utils.checkpoint = _module("utils.checkpoint", checkpoint=checkpoint, checkpoint_sequential=checkpoint_sequential)
    torch.amp = _module("amp", autocast=autocast, GradScaler=GradScaler, is_autocast_available=lambda device_type: device_type == "cpu")
    torch.testing = _module("testing", assert_close=assert_close)
    torch.signal = _module("signal")
    torch.signal.windows = _signal_windows()
    torch.default_generator = _rng.default_generator
    torch.random = _module("random", default_generator=_rng.default_generator, manual_seed=torch.manual_seed, seed=torch.seed, initial_seed=torch.initial_seed,
                           get_rng_state=torch.get_rng_state, set_rng_state=torch.set_rng_state, fork_rng=fork_rng)
    torch.return_types = _module("return_types", **{v.__name__: v for m in (_linalg, globals()) for v in (vars(m) if m is _linalg else m).values()
                                                    if isinstance(v, type) and issubclass(v, tuple) and v.__module__ == "torch.return_types"})
    torch.version = _module("version", __version__=torch.__version__, cuda=None, debug=False, git_version="", hip=None, rocm=None, xpu=None)
    torch.cpu = _module("cpu", is_available=lambda: True, device_count=lambda: 1, current_device=lambda: "cpu", synchronize=lambda device=None: None)
    torch.functional = _module("functional", **{n: getattr(torch, n) for n in (
        "atleast_1d", "atleast_2d", "atleast_3d", "block_diag", "broadcast_shapes", "broadcast_tensors", "cartesian_prod", "cdist", "chain_matmul", "einsum", "lu", "meshgrid",
        "norm", "split", "stft", "tensordot", "unique", "unique_consecutive", "unravel_index")})


@_contextlib.contextmanager
def fork_rng(devices=None, enabled=True, _caller="fork_rng", _devices_kw="devices", device_type="cuda"):
    """Leaves the random numbers afterwards as they were before."""
    state = _rng.get_rng_state()
    try:
        yield
    finally:
        if enabled:
            _rng.set_rng_state(state)
