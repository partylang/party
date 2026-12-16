"""Tensors made from tensors: constructors, reductions, shapes, indexing and matrices.

What is item by item is in _tensor.py, with the tensor itself. Here, as there,
every operation keeps the function for its gradient, and those functions are
written with tensor operations so that they can be differentiated again.
"""
import builtins as _b
import collections as _collections
import math as _math

from .. import numpy as _np
from . import _tensor as _t
from ._tensor import (Size, Tensor, _as_dtype, _cast, _made, _reduce_to, _replace, _share, _wrap, bool_, float16, float32,
                      int64, uint8, where)

_STATE = _t._STATE


# ---- making tensors ------------------------------------------------------------------------

def _dims(size):
    """The shape given as several numbers, or as one tuple or list."""
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        size = size[0]
    out = []
    for d in size:
        d = d.__index__()
        if d < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {d}: {list(size)}")
        out.append(d)
    return out


def _leaf(a, requires_grad):
    t = _wrap(a)
    if requires_grad:
        t.requires_grad = True
    return t


def _plain(data):
    """A nested list with its tensors turned into arrays."""
    if isinstance(data, Tensor):
        return data._a if data._a.ndim else data._a[()]
    if isinstance(data, (list, tuple, range)):
        return [_plain(x) for x in data]
    return data


def _tensor_here(data, *, dtype=None, device=None, requires_grad=False, pin_memory=False):
    if hasattr(data, "_storage_bytes"):
        return _seen_as(data, dtype)
    if isinstance(data, Tensor):
        a = data._a.copy()
    else:
        if isinstance(data, (str, bytes)):
            raise TypeError(f"new(): invalid data type '{type(data).__name__}'")
        plain = _plain(data)
        try:
            a = _np.array(plain)
        except ValueError as e:
            raise ValueError("expected sequence of equal length at every dimension") from e
        except OverflowError as e:
            raise RuntimeError("Overflow when unpacking long long") from e
        if dtype is None and not isinstance(data, (_np.ndarray, _np.generic)) and not hasattr(data, "__array_interface__"):
            scalars = isinstance(data, Tensor)
            if a.dtype.name == "float64" and not scalars:
                first = plain
                while isinstance(first, list) and first:
                    first = first[0]
                if not isinstance(first, (_np.ndarray, _np.generic)):
                    a = a.astype(_STATE["float"].np)
            elif a.dtype.name == "complex128":
                a = a.astype(_STATE["float"].to_complex().np)
    if dtype is not None:
        d = _as_dtype(dtype)
        if a.dtype is not d.np:
            a = a.astype(d.np)
    return _leaf(a, requires_grad)


def tensor(*args, device=None, **kwargs):
    made = _tensor_here(*args, **kwargs)
    return _t._meta(made.shape, made.dtype, made.requires_grad) if _t._on_meta(device) else made


def _seen_as(storage, dtype):
    """The bytes of a storage, where they are, read as numbers of this kind; what does not fill a whole one is left out."""
    kind = _t.int64 if dtype is None else _as_dtype(dtype)
    raw = storage._storage_bytes()
    return _wrap(raw[:raw.size // kind.itemsize * kind.itemsize].view(kind.np))


def as_tensor(data, dtype=None, device=None):
    if hasattr(data, "_storage_bytes"):
        return _seen_as(data, dtype)
    if isinstance(data, Tensor):
        return data if dtype is None else data.to(dtype)
    if isinstance(data, _np.ndarray) and (dtype is None or _as_dtype(dtype).np is data.dtype):
        return _wrap(data)
    return tensor(data, dtype=dtype)


asarray = as_tensor


def from_numpy(a):
    return _wrap(_np.asarray(a))


def scalar_tensor(value, *, dtype=None):
    return full((), value, dtype=dtype or _STATE["float"])


def _kind(dtype):
    return _STATE["float"] if dtype is None else _as_dtype(dtype)


def _named_size(size, named):
    """torch.zeros(size=(2, 3)), with the sizes by name."""
    if size or list(named) != ["size"]:
        raise TypeError(f"got an unexpected keyword argument '{next(k for k in named if k != 'size' or size)}'")
    return (tuple(named["size"]),)


def zeros(*size, out=None, dtype=None, layout=None, device=None, pin_memory=False, requires_grad=False, **named):
    if named:
        size = _named_size(size, named)
    if _t._on_meta(device):
        return _t._meta(_dims(size), _kind(dtype), requires_grad)
    return _leaf(_np.zeros(_dims(size), _kind(dtype).np), requires_grad)


def ones(*size, out=None, dtype=None, layout=None, device=None, pin_memory=False, requires_grad=False, **named):
    if named:
        size = _named_size(size, named)
    if _t._on_meta(device):
        return _t._meta(_dims(size), _kind(dtype), requires_grad)
    return _leaf(_np.ones(_dims(size), _kind(dtype).np), requires_grad)


def empty(*size, out=None, dtype=None, layout=None, device=None, pin_memory=False, requires_grad=False, memory_format=None, **named):
    if named:
        size = _named_size(size, named)
    if _t._on_meta(device):
        return _t._meta(_dims(size), _kind(dtype), requires_grad)
    return _leaf(_np.zeros(_dims(size), _kind(dtype).np), requires_grad)


def full(size, fill_value, *, out=None, dtype=None, layout=None, device=None, requires_grad=False):
    if _t._on_meta(device):
        return _t._meta(_dims((size,)) if not isinstance(size, _b.int) else [size], _t._of_number(fill_value) if dtype is None else _as_dtype(dtype), requires_grad)
    fill_value = fill_value.item() if isinstance(fill_value, Tensor) else fill_value
    d = _t._of_number(fill_value) if dtype is None else _as_dtype(dtype)
    return _leaf(_np.full(_dims((size,)) if not isinstance(size, _b.int) else [size], _t._operand(fill_value, d), d.np), requires_grad)


def _like(make):
    def fn(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
        return make(tuple(input._a.shape), dtype=dtype or input.dtype, device=device or input.device, requires_grad=requires_grad)
    return fn


zeros_like, ones_like = _like(zeros), _like(ones)


def empty_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    """A tensor like this one whose numbers lie in memory in the same order too: the order in which random ones are drawn."""
    a, d = input._a, input.dtype if dtype is None else _as_dtype(dtype)
    if _np._f_in_order(a) or not a.size or _t._is_meta(input) or device is not None:
        return empty(tuple(a.shape), dtype=d, device=device or input.device, requires_grad=requires_grad)
    order = sorted(range(a.ndim), key=lambda i: (-a.strides[i], i))
    back = [0] * a.ndim
    for place, i in enumerate(order):
        back[i] = place
    return _leaf(_np.zeros([a.shape[i] for i in order], d.np).transpose(back), requires_grad)


def full_like(input, fill_value, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    return full(tuple(input._a.shape), fill_value, dtype=dtype or input.dtype, device=device, requires_grad=requires_grad)


def _arange_here(start=0, end=None, step=1, *, out=None, dtype=None, layout=None, device=None, requires_grad=False):
    if end is None:
        start, end = 0, start
    start, end, step = (x.item() if isinstance(x, Tensor) else x for x in (start, end, step))
    whole = not _b.any(isinstance(x, _b.float) for x in (start, end, step))
    d = (int64 if whole else _STATE["float"]) if dtype is None else _as_dtype(dtype)
    if step == 0:
        raise RuntimeError("step must be nonzero")
    if (end - start) * step < 0:
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    if whole:
        a = _np.arange(start, end, step).astype(d.np)
    else:
        count = _math.ceil((end - start) / step)
        a = (start + _np.arange(count).astype("float64") * step).astype(d.np)
    return _leaf(a, requires_grad)


def arange(*args, device=None, **kwargs):
    made = _arange_here(*args, **kwargs)
    return _t._meta(made.shape, made.dtype, made.requires_grad) if _t._on_meta(device) else made


def _linspace_here(start, end, steps, *, out=None, dtype=None, layout=None, device=None, requires_grad=False):
    d = _kind(dtype)
    start, end = (x.item() if isinstance(x, Tensor) else x for x in (start, end))
    if steps < 0:
        raise RuntimeError("number of steps must be non-negative")
    if steps == 1:
        return _leaf(_np.full([1], start, d.np), requires_grad)
    lo, hi = _np.asarray(start, d.np), _np.asarray(end, d.np)
    if d.category < 2:
        step = (end - start) / (steps - 1)
        at = _np.arange(steps)
        return _leaf(_np.where(at < steps // 2, start + step * at, end - step * (steps - 1 - at)).astype(d.np), requires_grad)
    low, high, step = (_b.float(x) for x in (lo, hi, (hi - lo) / _np.asarray(steps - 1, d.np)))
    half = steps // 2               # from each end to the middle, so that both ends are exact
    return _leaf(_np.array([_fma(step, i, low) if i < half else _fma(-step, steps - 1 - i, high) for i in range(steps)], dtype=d.np), requires_grad)


def linspace(*args, device=None, **kwargs):
    made = _linspace_here(*args, **kwargs)
    return _t._meta(made.shape, made.dtype, made.requires_grad) if _t._on_meta(device) else made


_fma = getattr(_math, "fma", lambda a, b, c: a * b + c)


def logspace(start, end, steps, base=10.0, *, dtype=None, device=None, requires_grad=False):
    d = _kind(dtype)
    return _leaf(_np.power(_np.asarray(base, "float64"), linspace(start, end, steps, dtype=_t.float64)._a).astype(d.np), requires_grad)


def eye(n, m=None, *, out=None, dtype=None, layout=None, device=None, requires_grad=False):
    return _leaf(_np.eye(n, n if m is None else m, dtype=_kind(dtype).np), requires_grad)


def complex(real, imag):
    out = _np.zeros(_np.broadcast_shapes(real._a.shape, imag._a.shape), real.dtype.to_complex().np)
    _np.real(out)[...] = real._a
    _np.imag(out)[...] = imag._a
    return _made(out, "ComplexBackward0", (real, imag), lambda g: (_reduce_to(g.real, real.shape), _reduce_to(g.imag, imag.shape)))


# ---- one number, or one for each row ------------------------------------------------------------

def _axes(dim, nd):
    """The dimensions to reduce, each counted from 0; all of them for None (and for an empty tuple)."""
    if dim is None or (isinstance(dim, (tuple, list)) and not dim):
        return tuple(range(nd))
    out = []
    for d in dim if isinstance(dim, (tuple, list)) else (dim,):
        out.append(_dim(d, nd))
    if len(set(out)) != len(out):
        raise RuntimeError(f"dim {out[0]} appears multiple times in the list of dims")
    return tuple(out)


def _dim(d, nd):
    d = d.__index__()
    n = nd or 1
    if not -n <= d < n:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-n}, {n - 1}], but got {d})")
    return d % n


def _open(g, shape, axes, keepdim):
    """A reduced gradient with the reduced dimensions put back, as ones."""
    if keepdim or not shape:
        return g
    return g.reshape([1 if i in axes else n for i, n in enumerate(shape)])


def _array(x):
    return x if type(x) is _np.ndarray else _np.asarray(x)


def _adds(t):
    """Whole numbers are added up and multiplied as 64-bit ones."""
    return int64.np if t.dtype.category < 2 else None


def _total(a, axes, keepdim):
    """a (float32 or float64) summed over `axes`, the numbers added in PyTorch's order."""
    mask = 0
    for i in axes:
        mask |= 1 << i
    made = _t._sum(a, mask, _threads())
    return made.reshape([1 if i in axes else n for i, n in enumerate(a.shape)]) if keepdim else made


def _threads():
    from . import get_num_threads
    global _threads
    _threads = get_num_threads
    return get_num_threads()


def _add_up(a, axes, keepdim, whole=None):
    if a.dtype.name in ("float32", "float64") and a.ndim:
        return _total(a, axes, keepdim)
    return _array(_np.sum(a, axis=axes, keepdims=keepdim, dtype=whole))


def sum(input, dim=None, keepdim=False, *, dtype=None, out=None):
    a, shape = input._a, input._a.shape
    axes = _axes(dim, a.ndim)
    if dtype is not None:
        input = input.to(dtype)
        a = input._a
    result = _add_up(a, axes, keepdim, _adds(input)) if shape else a.astype(_adds(input) or a.dtype)
    return _made(result, "SumBackward1" if dim is not None else "SumBackward0", (input,), lambda g: (_open(g, shape, axes, keepdim).expand(shape),))


def mean(input, dim=None, keepdim=False, *, dtype=None, out=None):
    if dtype is not None:
        input = input.to(dtype)
    if input.dtype.category < 2:
        raise NotImplementedError(f"mean(): could not infer output dtype. Input dtype must be either a floating point or complex dtype. Got: {_t._LONG[input.dtype.name]}")
    a, shape = input._a, input._a.shape
    axes = _axes(dim, a.ndim)
    count = _math.prod(shape[i] for i in axes) if shape else 1
    result = _add_up(a, axes, keepdim) if shape else a
    result = result / _np.asarray(count, a.dtype)
    return _made(result, "MeanBackward1" if dim is not None else "MeanBackward0", (input,), lambda g: (_open(g, shape, axes, keepdim).expand(shape) / count,))


def prod(input, dim=None, keepdim=False, *, dtype=None):
    if dtype is not None:
        input = input.to(dtype)
    a, shape = input._a, input._a.shape
    axes = _axes(dim, a.ndim)
    result = _array(_np.prod(a, axis=axes, keepdims=keepdim, dtype=_adds(input))) if shape else a.astype(_adds(input) or a.dtype)

    def back(g):
        if not shape:
            return (g,)
        if dim is None:
            return ((g * _t._conj_of(_others(input.reshape(-1), 0))).reshape(shape),)
        return (_open(g, shape, axes, keepdim) * _t._conj_of(_others(input, axes[0])),)
    return _made(result, "ProdBackward1" if dim is not None else "ProdBackward0", (input,), back, (input,))


def _others(x, dim):
    """For each number along dim, the product of all the others."""
    n = x.shape[dim]
    if not n:
        return x
    one = ones_like(x.narrow(dim, 0, 1))
    before = cat([one, x.narrow(dim, 0, n - 1)], dim).cumprod(dim)
    after = cat([one, x.narrow(dim, 1, n - 1).flip(dim)], dim).cumprod(dim).flip(dim)
    return before * after


_MinMax = {}


def _pair(name, values, indices):
    if name not in _MinMax:
        _MinMax[name] = _collections.namedtuple(name, ["values", "indices"])
    return _MinMax[name](values, indices)


def _extreme(name, pick, arg):
    def whole(input, dim=None, keepdim=False, *, out=None):
        if isinstance(dim, Tensor):
            return (_t.maximum if name == "max" else _t.minimum)(input, dim)
        a = input._a
        if dim is None:
            if not a.size:
                raise RuntimeError(f"{name}(): Expected reduction dim to be specified for input.numel() == 0. Specify the reduction dim with the 'dim' argument.")
            return _even(input, _array(pick(a)), tuple(range(a.ndim)), False, name.capitalize() + "Backward1")
        d = _dim(dim, a.ndim)
        if not a.ndim:
            return _pair(name, input.clone(), zeros((), dtype=int64))
        if not a.shape[d]:
            raise IndexError(f"{name}(): Expected reduction dim {d} to have non-zero size.")
        places = _array(arg(a, axis=d, keepdims=True))
        kept = _np._f_take_flat(_np._ordered(a).reshape(-1), _gather_places(a.shape, d, places))
        index = _wrap(places)
        values = _made(kept if keepdim else kept.reshape(_without(a.shape, d)), name.capitalize() + "Backward0", (input,),
                       lambda g: (zeros_like(input).scatter_add(d, index, g if keepdim else g.unsqueeze(d)),))
        return _pair(name, values, index if keepdim else _wrap(places.reshape(_without(a.shape, d))))
    whole.__name__ = name
    return whole


def _without(shape, d):
    return tuple(shape[:d]) + tuple(shape[d + 1:])


def _even(input, result, axes, keepdim, node):
    """The result of a smallest or largest whose gradient is shared evenly by all that equal it."""
    shape = input._a.shape

    def back(g, o):
        same = input.isnan() if _b.bool(o._a.size == 1 and _np.isnan(o._a).any()) else input == _open(o, shape, axes, keepdim)
        return ((_open(g, shape, axes, keepdim) / same.sum(axes, True)) * same if axes else g,)
    return _made(result, node, (input,), back, (input,), keep=True)


max, min = _extreme("max", _np.max, _np.argmax), _extreme("min", _np.min, _np.argmin)


def amax(input, dim=(), keepdim=False):
    axes = _axes(dim, input._a.ndim)
    return _even(input, _array(_np.max(input._a, axis=axes, keepdims=keepdim)) if input._a.ndim else input._a.copy(), axes, keepdim, "AmaxBackward0")


def amin(input, dim=(), keepdim=False):
    axes = _axes(dim, input._a.ndim)
    return _even(input, _array(_np.min(input._a, axis=axes, keepdims=keepdim)) if input._a.ndim else input._a.copy(), axes, keepdim, "AminBackward0")


def aminmax(input, *, dim=None, keepdim=False):
    return _collections.namedtuple("aminmax", ["min", "max"])(amin(input, () if dim is None else dim, keepdim), amax(input, () if dim is None else dim, keepdim))


def _place(arg):
    def fn(input, dim=None, keepdim=False):
        a = input._a
        if not a.size and dim is None:
            raise IndexError(f"{arg.__name__}(): Expected reduction dim to be specified for input.numel() == 0.")
        if dim is None or not a.ndim:
            out = _array(arg(a))
            return _wrap(out.reshape((1,) * a.ndim) if keepdim else out)
        return _wrap(_array(arg(a, axis=_dim(dim, a.ndim), keepdims=keepdim)))
    fn.__name__ = arg.__name__
    return fn


argmax, argmin = _place(_np.argmax), _place(_np.argmin)


def _truth(test):
    def fn(input, dim=None, keepdim=False):
        out = _array(test(input._a, axis=_axes(dim, input._a.ndim), keepdims=keepdim)) if input._a.ndim else input._a != 0
        return _wrap(out.astype(uint8.np) if input.dtype is uint8 else out)
    fn.__name__ = test.__name__
    return fn


any, all = _truth(_np.any), _truth(_np.all)


def count_nonzero(input, dim=None):
    return (input != 0).sum(dim)


def var(input, dim=None, unbiased=None, keepdim=False, *, correction=None):
    if isinstance(dim, _b.bool):
        dim, unbiased = None, dim
    correction = correction if correction is not None else 0 if unbiased is False else 1
    if input.dtype.category < 2:
        raise RuntimeError("std and var only support floating point and complex dtypes")
    shape = input._a.shape
    axes = _axes(dim, len(shape))
    count = _math.prod(shape[i] for i in axes) if shape else 1
    wide = input._a.astype("float64") if input.dtype.category == 2 else input._a
    centre = _np.sum(wide, axis=axes, keepdims=True) / count if shape else wide
    apart = wide - centre
    total = _np.sum(apart * apart if input.dtype.category == 2 else _np.absolute(apart) ** 2, axis=axes, keepdims=keepdim) if shape else wide * 0
    free = count - correction
    result = _np.asarray(_np.divide(total, _b.max(free, 0))).astype(input.dtype.to_real().np)
    return _made(result, "VarBackward0", (input,), lambda g: ((2.0 / free if free else nan) * _open(g, shape, axes, keepdim) * (input - input.mean(axes, True)),), (input,))


nan, inf, pi, e = _math.nan, _math.inf, _math.pi, _math.e


def std(input, dim=None, unbiased=None, keepdim=False, *, correction=None):
    v = var(input, dim, unbiased, keepdim, correction=correction)
    shape = input._a.shape
    if isinstance(dim, _b.bool):
        dim = None
    axes = _axes(dim, len(shape))
    root = _np.sqrt(v._a)
    if not v._wants:
        return _wrap(root)
    free = (_math.prod(shape[i] for i in axes) if shape else 1) - (correction if correction is not None else 0 if unbiased is False or isinstance(dim, _b.bool) and not dim else 1)
    del v

    def back(g, o):
        g = (g / (o * 2)).masked_fill(o == 0, 0)
        return ((2.0 / free if free else nan) * _open(g, shape, axes, keepdim) * (input - input.mean(axes, True)),)
    return _made(root, "StdBackward0", (input,), back, (input,), keep=True)


def var_mean(input, dim=None, unbiased=None, keepdim=False, *, correction=None):
    return var(input, dim, unbiased, keepdim, correction=correction), mean(input, dim, keepdim)


def std_mean(input, dim=None, unbiased=None, keepdim=False, *, correction=None):
    return std(input, dim, unbiased, keepdim, correction=correction), mean(input, dim, keepdim)


def median(input, dim=None, keepdim=False):
    """The lower of the two middle numbers, as PyTorch has it."""
    if dim is None:
        flat = input.reshape(-1)
        if _b.bool(isnan_any(flat)):
            return full((), nan, dtype=input.dtype)
        return flat[flat.argsort()[(flat.numel() - 1) // 2]]
    d = _dim(dim, input.ndim)
    order = input.argsort(d).narrow(d, (input.shape[d] - 1) // 2, 1)
    values = input.gather(d, order)
    return _pair("median", values if keepdim else values.squeeze(d), order if keepdim else order.squeeze(d))


def isnan_any(x):
    return x.isnan().any() if x.dtype.category >= 2 else False


def cumsum(input, dim, *, dtype=None, out=None):
    if dtype is not None:
        input = input.to(dtype)
    d = _dim(dim, input._a.ndim)
    a = input._a if input.dtype.category >= 2 else input._a.astype(int64.np)
    result = _np.cumsum(a, axis=d, dtype="float64" if input.dtype.category == 2 else None).astype(a.dtype, copy=False) if a.ndim else a.copy()     # (floats are added up as float64)
    return _made(result, "CumsumBackward0", (input,), lambda g: (g.flip(d).cumsum(d).flip(d) if g.ndim else g,))


def cumprod(input, dim, *, dtype=None, out=None):
    if dtype is not None:
        input = input.to(dtype)
    d = _dim(dim, input._a.ndim)
    a = input._a if input.dtype.category >= 2 else input._a.astype(int64.np)
    result = _np.cumprod(a, axis=d, dtype="float64" if input.dtype.category == 2 else None).astype(a.dtype, copy=False) if a.ndim else a.copy()     # (floats are added up as float64)

    def back(g, o):
        if input._a.size and not _b.bool((input._a == 0).any()):
            return ((o * g).flip(d).cumsum(d).flip(d) / input,)
        n, total = input.shape[d], zeros_like(input)        # with a zero among them: each place's share worked out on its own
        parts = []
        for k in range(n):
            head = cat([input.narrow(d, 0, k), ones_like(input.narrow(d, k, 1)), input.narrow(d, k + 1, n - k - 1)], d).cumprod(d)
            parts.append((head * g).narrow(d, k, n - k).sum(d, True))
        return (cat(parts, d) if parts else total,)
    return _made(result, "CumprodBackward0", (input,), back, (input,), keep=True)


def _running(name, better):
    def fn(input, dim):
        d = _dim(dim, input._a.ndim)
        moved = _np.moveaxis(input._a, d, 0).copy()
        places = _np.zeros(moved.shape, int64.np)
        for k in range(1, moved.shape[0]):
            take = better(moved[k], moved[k - 1])
            moved[k] = _np.where(take, moved[k], moved[k - 1])
            places[k] = _np.where(take, k, places[k - 1])
        index = _wrap(_np.moveaxis(places, 0, d).copy())
        return _pair(name, input.gather(d, index), index)
    fn.__name__ = name
    return fn


cummax, cummin = _running("cummax", lambda a, b: (a >= b) | _np.isnan(a)), _running("cummin", lambda a, b: (a <= b) | _np.isnan(a))


def logsumexp(input, dim, keepdim=False):
    if input.dtype.category < 2:
        input = input.to(_STATE["float"])
    axes = _axes(dim, input.ndim)
    top = input._a.max(axis=axes, keepdims=True) if input.ndim else input._a
    top = _np.where(_np.isfinite(top), top, 0)
    total = _np.log(_np.exp(input._a - top).sum(axis=axes, keepdims=True) if input.ndim else _np.exp(input._a - top)) + top
    shape = input._a.shape
    total = _array(total)
    if not keepdim and shape:
        total = total.reshape([n for i, n in enumerate(shape) if i not in axes])
    return _made(total, "LogsumexpBackward0", (input,), lambda g, o: (_open(g, shape, axes, keepdim) * (input - _open(o, shape, axes, keepdim)).exp(),), (input,), keep=True)


def norm(input, p="fro", dim=None, keepdim=False, out=None, dtype=None):
    if dtype is not None:
        input = input.to(dtype)
    if input.dtype.category < 2:
        raise RuntimeError("linalg.vector_norm: Expected a floating point or complex tensor as input. Got Long")
    axes = _axes(dim, input.ndim)
    if p in ("fro", None, 2, 2.0):
        from ._linalg import vector_norm            # (adds in PyTorch's order)
        return vector_norm(input, 2, None if dim is None else axes, keepdim)
    size = input.abs()
    if p in (inf, "inf"):
        return size.amax(axes, keepdim)
    if p == -inf:
        return size.amin(axes, keepdim)
    if p == 0:
        return (input != 0).to(input.dtype).sum(axes, keepdim)
    if p == 1:
        return size.sum(axes, keepdim)
    return size.pow(p).sum(axes, keepdim).pow(1.0 / p)


def dist(input, other, p=2):
    return norm(input - other, p)


# ---- shapes ---------------------------------------------------------------------------------------

def _window(t, shape, steps, name, back, offset=0):
    """A view: another window on t's memory."""
    a = t._a
    return _made(_np._n_window(a, offset, shape, steps, a.dtype._t), name, (t,), back, view=t)


def _shape_for(shape, size):
    shape = [d.__index__() for d in (shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape)]
    if shape.count(-1) > 1:
        raise RuntimeError("only one dimension can be inferred")
    if -1 in shape:
        known = -_math.prod(shape)
        if not known and not size:
            raise RuntimeError(f"cannot reshape tensor of 0 elements into shape {shape} because the unspecified dimension size -1 can be any value and is ambiguous")
        if not known or size % known:
            raise RuntimeError(f"shape '{shape}' is invalid for input of size {size}")
        shape[shape.index(-1)] = size // known
    if _math.prod(shape) != size or _b.any(d < 0 for d in shape):
        raise RuntimeError(f"shape '{shape}' is invalid for input of size {size}")
    return shape


def _fit(shape, steps, to, item):
    """The steps a window of `shape` and `steps` has when it is seen as the shape `to`, or None when
    its numbers do not lie so that it can be."""
    old = [(n, s) for n, s in zip(shape, steps) if n != 1]
    out, i = [], len(old) - 1
    left, step = (old[i] if old else (1, item))
    for n in reversed(to):
        if n == 1:
            out.append(step)
            continue
        while left == 1 and i > 0:
            i -= 1
            left, step = old[i]
        need, first = n, step
        while need > left:              # this dimension covers several of the old ones: they must follow one another
            if need % left or i == 0:
                return None
            need //= left
            end = step * left
            i -= 1
            left, step = old[i]
            if step != end:
                return None
        if left % need:
            return None
        out.append(first)
        left, step = left // need, step * need
    return out[::-1]


def view(input, *shape, dtype=None, size=None):
    if dtype is not None or size is not None:           # by name
        shape = (dtype,) if dtype is not None else (size,)
    if len(shape) == 1 and (isinstance(shape[0], _t.dtype)):
        return _wrap(input._a.view(shape[0].np))
    a = input._a
    to = _shape_for(shape, a.size)
    was = a.shape
    if _np._f_in_order(a):
        return _made(a.reshape(to), "ViewBackward0", (input,), lambda g: (g.reshape(was),), view=input)
    steps = _fit(was, a.strides, to, a.itemsize)
    if steps is None:
        raise RuntimeError("view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.")
    return _window(input, to, steps, "ViewBackward0", lambda g: (g.reshape(was),))


def reshape(input, *shape):
    a = input._a
    to = _shape_for(shape, a.size)
    was = a.shape
    if not _np._f_in_order(a):
        steps = _fit(was, a.strides, to, a.itemsize)
        if steps is not None:
            return _window(input, to, steps, "ViewBackward0", lambda g: (g.reshape(was),))
        return _made(a.reshape(to), "ReshapeBackward0", (input,), lambda g: (g.reshape(was),))
    return _made(a.reshape(to), "ViewBackward0", (input,), lambda g: (g.reshape(was),), view=input)


def view_as(input, other):
    return view(input, tuple(other.shape))


def reshape_as(input, other):
    return reshape(input, tuple(other.shape))


def flatten(input, start_dim=0, end_dim=-1):
    nd = input.ndim
    if not nd:
        return reshape(input, 1)
    s, e_ = _dim(start_dim, nd), _dim(end_dim, nd)
    if s > e_:
        raise RuntimeError("flatten() has invalid args: start_dim cannot come after end_dim")
    if s == e_:
        return input
    shape = tuple(input._a.shape)
    return reshape(input, shape[:s] + (_math.prod(shape[s:e_ + 1]),) + shape[e_ + 1:])


def ravel(input):
    return reshape(input, -1)


def unflatten(input, dim, sizes):
    d = _dim(dim, input.ndim)
    shape = tuple(input._a.shape)
    sizes = _shape_for((tuple(sizes),), shape[d])
    return view(input, shape[:d] + tuple(sizes) + shape[d + 1:])


def permute(input, *dims):
    dims = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
    nd = input._a.ndim
    if len(dims) != nd:
        raise RuntimeError(f"permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = {nd} is not equal to len(dims) = {len(dims)}")
    order = [_dim(d, nd) for d in dims]
    if len(set(order)) != nd:
        raise RuntimeError("permute(): duplicate dims are not allowed.")
    back = [0] * nd
    for i, d in enumerate(order):
        back[d] = i
    shape, steps = input._a.shape, input._a.strides
    return _window(input, [shape[d] for d in order], [steps[d] for d in order], "PermuteBackward0", lambda g: (g.permute(back),))


def transpose(input, dim0, dim1):
    nd = input._a.ndim
    i, j = _dim(dim0, nd), _dim(dim1, nd)
    shape, steps = list(input._a.shape), list(input._a.strides)
    if nd:
        shape[i], shape[j], steps[i], steps[j] = shape[j], shape[i], steps[j], steps[i]
    return _window(input, shape, steps, "TransposeBackward0", lambda g: (g.transpose(i, j),))


swapaxes = swapdims = transpose


def t(input):
    if input.ndim > 2:
        raise RuntimeError(f"t() expects a tensor with <= 2 dimensions, but self is {input.ndim}D")
    return transpose(input, 0, 1) if input.ndim == 2 else input


def movedim(input, source, destination):
    nd = input.ndim
    source = [_dim(d, nd) for d in ([source] if isinstance(source, _b.int) else source)]
    destination = [_dim(d, nd) for d in ([destination] if isinstance(destination, _b.int) else destination)]
    order = [d for d in range(nd) if d not in source]
    for to, was in sorted(zip(destination, source)):
        order.insert(to, was)
    return permute(input, order)


moveaxis = movedim


def squeeze(input, dim=None):
    shape, steps = input._a.shape, input._a.strides
    axes = None if dim is None else {_dim(d, len(shape)) for d in (dim if isinstance(dim, (tuple, list)) else (dim,))}
    keep = [i for i, n in enumerate(shape) if n != 1 or (axes is not None and i not in axes)]
    return _window(input, [shape[i] for i in keep], [steps[i] for i in keep], "SqueezeBackward0" if dim is None else "SqueezeBackward1", lambda g: (g.reshape(shape),))


def unsqueeze(input, dim):
    d = _dim(dim, input._a.ndim + 1)
    shape, steps = list(input._a.shape), list(input._a.strides)
    steps.insert(d, steps[d] * shape[d] if d < len(shape) else input._a.itemsize)
    shape.insert(d, 1)
    return _window(input, shape, steps, "UnsqueezeBackward0", lambda g: (g.squeeze(d),))


def expand(input, *sizes):
    sizes = list(sizes[0] if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)) else sizes)
    was, steps = input._a.shape, input._a.strides
    extra = len(sizes) - len(was)
    if extra < 0:
        raise RuntimeError(f"expand(torch.{_t._LONG[input.dtype.name]}Tensor{{{list(was)}}}, size={sizes}): the number of sizes provided ({len(sizes)}) must be greater or equal to the number of dimensions in the tensor ({len(was)})")
    out = [0] * extra
    for i, (n, s) in enumerate(zip(was, steps)):
        want = sizes[extra + i]
        if want == -1:
            want = sizes[extra + i] = n
        if n != want and n != 1:
            raise RuntimeError(f"The expanded size of the tensor ({want}) must match the existing size ({n}) at non-singleton dimension {extra + i}.  Target sizes: {sizes}.  Tensor sizes: {list(was)}")
        out.append(s if n == want else 0)
    return _window(input, sizes, out, "ExpandBackward0", lambda g: (_reduce_to(g, was),))


def expand_as(input, other):
    return expand(input, tuple(other.shape))


def broadcast_to(input, size):
    return expand(input, tuple(size))


def broadcast_shapes(*shapes):
    try:
        return Size(_np.broadcast_shapes(*[(s,) if isinstance(s, _b.int) else tuple(s) for s in shapes]))
    except ValueError:
        raise RuntimeError("Shape mismatch: objects cannot be broadcast to a single shape") from None


def broadcast_tensors(*tensors):
    shape = broadcast_shapes(*[x.shape for x in tensors])
    return tuple(expand(x, shape) for x in tensors)


def repeat(input, *sizes):
    sizes = list(sizes[0] if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)) else sizes)
    nd = input.ndim
    if len(sizes) < nd:
        raise RuntimeError("Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor")
    shape = [1] * (len(sizes) - nd) + list(input.shape)
    inner = [x for n, r in zip(shape, sizes) for x in (1, n)]
    outer = [x for n, r in zip(shape, sizes) for x in (r, n)]
    return reshape(expand(reshape(input, inner), outer).clone(), [n * r for n, r in zip(shape, sizes)])


def tile(input, *dims):
    dims = list(dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims)
    return repeat(input, [1] * (input.ndim - len(dims)) + dims)


def repeat_interleave(input, repeats=None, dim=None, *, output_size=None):
    if repeats is None:
        return _wrap(_np.repeat(_np.arange(input.numel()), input._a))
    if dim is None:
        input, dim = input.reshape(-1), 0
    d = _dim(dim, input.ndim)
    counts = repeats._a if isinstance(repeats, Tensor) and repeats.ndim else _np.full([input.shape[d]], _b.int(repeats), int64.np)
    return index_select(input, d, _wrap(_np.repeat(_np.arange(input.shape[d]), counts)))


def cat(tensors, dim=0, *, out=None, axis=None):
    tensors = [x for x in tensors]
    if not tensors:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")
    real = [x for x in tensors if x._a.shape != (0,)] or tensors[:1]       # an empty row goes with anything
    d = _dim(dim if axis is None else axis, real[0].ndim)
    if _b.any(not x.ndim for x in tensors):
        raise RuntimeError("zero-dimensional tensor (at position 0) cannot be concatenated")
    kind = tensors[0].dtype
    for x in tensors[1:]:
        kind = _t.promote_types(kind, x.dtype)
    for i, x in enumerate(real):
        if x.ndim != real[0].ndim:
            raise RuntimeError(f"Tensors must have same number of dimensions: got {real[0].ndim} and {x.ndim}")
        for k in range(x.ndim):
            if k != d and x.shape[k] != real[0].shape[k]:
                raise RuntimeError(f"Sizes of tensors must match except in dimension {d}. Expected size {real[0].shape[k]} but got size {x.shape[k]} for tensor number {i} in the list.")
    sizes = [0 if len(real) != len(tensors) and x._a.shape == (0,) else x.shape[d] for x in tensors]
    result = _np.concatenate([x._a for x in real], axis=d, dtype=kind.np)

    def back(g):
        at, parts = 0, []
        for x, n in zip(tensors, sizes):
            parts.append(g.narrow(d, at, n) if x._wants and n else zeros_like(x) if x._wants else None)
            at += n
        return parts
    made = _made(result, "CatBackward0", tuple(tensors), back)
    return made if out is None else _replace(out, made)


concat = concatenate = cat


def stack(tensors, dim=0, *, out=None):
    tensors = list(tensors)
    if not tensors:
        raise RuntimeError("stack expects a non-empty TensorList")
    for i, x in enumerate(tensors):
        if x.shape != tensors[0].shape:
            raise RuntimeError(f"stack expects each tensor to be equal size, but got {list(tensors[0].shape)} at entry 0 and {list(x.shape)} at entry {i}")
    d = _dim(dim, tensors[0].ndim + 1)
    return cat([unsqueeze(x, d) for x in tensors], d, out=out)


def hstack(tensors):
    tensors = [atleast_1d(x) for x in tensors]
    return cat(tensors, 0 if tensors[0].ndim == 1 else 1)


def vstack(tensors):
    return cat([atleast_2d(x) for x in tensors], 0)


row_stack = vstack


def dstack(tensors):
    return cat([atleast_3d(x) for x in tensors], 2)


def column_stack(tensors):
    return cat([x.reshape(-1, 1) if x.ndim <= 1 else x for x in tensors], 1)


def _atleast(n, place):
    def fn(*tensors):
        tensors = tensors[0] if len(tensors) == 1 and isinstance(tensors[0], (tuple, list)) else tensors
        out = tuple(x if x.ndim >= n else x.reshape(place(tuple(x.shape))) for x in tensors)
        return out[0] if len(out) == 1 else out
    return fn


atleast_1d = _atleast(1, lambda s: (1,))
atleast_2d = _atleast(2, lambda s: (1, 1) if not s else (1,) + s)
atleast_3d = _atleast(3, lambda s: (1, 1, 1) if not s else (1,) + s + (1,) if len(s) == 1 else s + (1,))


def narrow(input, dim, start, length):
    a = input._a
    if not a.ndim:
        raise RuntimeError("narrow() cannot be applied to a 0-dim tensor.")
    d = _dim(dim, a.ndim)
    n = a.shape[d]
    start, length = _b.int(start), _b.int(length)
    if not -n <= start <= n:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-n}, {n}], but got {start})")
    start = start + n if start < 0 else start
    if length < 0 or start + length > n:
        raise RuntimeError(f"start ({start}) + length ({length}) exceeds dimension size ({n}).")
    shape = list(a.shape)
    shape[d] = length
    steps = a.strides
    was = a.shape
    index = (slice(None),) * d + (slice(start, start + length),)
    return _window(input, shape, steps, "SliceBackward0", lambda g: (_put_back(g, was, index),), start * steps[d])


def select(input, dim, index):
    d = _dim(dim, input.ndim)
    return input[(slice(None),) * d + (_b.int(index),)]


def split(tensor, split_size_or_sections, dim=0):
    d = _dim(dim, tensor.ndim)
    n = tensor.shape[d]
    if isinstance(split_size_or_sections, _b.int):
        size = split_size_or_sections
        if size <= 0 and n:
            raise RuntimeError(f"split expects split_size be non-negative, but got split_size={size}")
        sizes = [_b.min(size, n - at) for at in range(0, n, size)] if n else [0]
    else:
        sizes = list(split_size_or_sections)
        if _b.sum(sizes) != n:
            raise RuntimeError(f"split_with_sizes expects split_sizes to sum exactly to {n} (input tensor's size at dimension {d}), but got split_sizes={sizes}")
    out, at = [], 0
    for size in sizes:
        out.append(narrow(tensor, d, at, size))
        at += size
    return _many(out)


split_with_sizes = split


def chunk(input, chunks, dim=0):
    if chunks <= 0:
        raise RuntimeError(f"chunk expects `chunks` to be greater than 0, got: {chunks}")
    n = input.shape[_dim(dim, input.ndim)]
    size = (n + chunks - 1) // chunks
    return split(input, size, dim) if size else split(input, [0] * chunks, dim)


def tensor_split(input, indices_or_sections, dim=0):
    d = _dim(dim, input.ndim)
    n = input.shape[d]
    if isinstance(indices_or_sections, _b.int):
        k = indices_or_sections
        cuts = [i * (n // k) + _b.min(i, n % k) for i in range(k + 1)]
    else:
        cuts = [0] + [_b.min(_b.max(c + n if c < 0 else c, 0), n) for c in (indices_or_sections.tolist() if isinstance(indices_or_sections, Tensor) else indices_or_sections)] + [n]
    return tuple(narrow(input, d, a, _b.max(b - a, 0)) for a, b in zip(cuts, cuts[1:]))


def unbind(input, dim=0):
    d = _dim(dim, input.ndim)
    return _many(select(input, d, i) for i in range(input.shape[d]))


def _many(views):
    """Several views from one operation: they may not be changed in place once recorded."""
    views = tuple(views)
    for v in views:
        if v._base is not None:
            v._stamp = -3
    return views


def flip(input, *dims):
    dims = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
    axes = _axes(tuple(dims), input.ndim) if dims else ()
    index = tuple(slice(None, None, -1) if i in axes else slice(None) for i in range(input.ndim))
    return _made(input._a[index].copy() if input.ndim else input._a.copy(), "FlipBackward0", (input,), lambda g: (g.flip(axes) if axes else g,))


def fliplr(input):
    return flip(input, 1)


def flipud(input):
    return flip(input, 0)


def roll(input, shifts, dims=None):
    if dims is None:
        return roll(input.reshape(-1), shifts, 0).reshape(input.shape)
    shifts, dims = ((x,) if isinstance(x, _b.int) else tuple(x) for x in (shifts, dims))
    return _made(_np.roll(input._a, shifts, dims), "RollBackward0", (input,), lambda g: (g.roll(tuple(-s for s in shifts), dims),))


def rot90(input, k=1, dims=(0, 1)):
    i, j = dims
    k %= 4
    return input.clone() if k == 0 else flip(transpose(input, i, j), i) if k == 1 else flip(input, (i, j)) if k == 2 else flip(transpose(input, i, j), j)


def _triangle(name, keep):
    def fn(input, diagonal=0, *, out=None):
        rows, cols = input.shape[-2:]
        mask = keep(_np.arange(cols) - _np.arange(rows).reshape(-1, 1), diagonal)
        made = _np.where(mask, input._a, _np.asarray(0, input._a.dtype))
        return _made(made, name.capitalize() + "Backward0", (input,), lambda g: (fn(g, diagonal),))
    fn.__name__ = name
    return fn


tril, triu = _triangle("tril", lambda apart, k: apart <= k), _triangle("triu", lambda apart, k: apart >= k)


def tril_indices(row, col, offset=0, *, dtype=int64, device=None):
    return stack(nonzero(tril(ones(row, col), offset), as_tuple=True)).to(dtype)


def triu_indices(row, col, offset=0, *, dtype=int64, device=None):
    return stack(nonzero(triu(ones(row, col), offset), as_tuple=True)).to(dtype)


def diagonal(input, offset=0, dim1=0, dim2=1):
    nd = input.ndim
    i, j = _dim(dim1, nd), _dim(dim2, nd)
    if i == j:
        raise RuntimeError(f"diagonal dimensions cannot be identical {dim1}, {dim2}")
    shape, steps = input._a.shape, input._a.strides
    n = _b.max(_b.min(shape[i], shape[j] - offset) if offset >= 0 else _b.min(shape[i] + offset, shape[j]), 0)
    at = offset * steps[j] if offset >= 0 else -offset * steps[i]
    rest = [k for k in range(nd) if k not in (i, j)]

    def back(g):
        out = zeros(tuple(shape), dtype=g.dtype)
        rows = arange(n) + (_b.max(-offset, 0))
        cols = arange(n) + _b.max(offset, 0)
        moved = movedim(out, (i, j), (nd - 2, nd - 1))
        with_ = index_put(moved, (Ellipsis, rows, cols), g)
        return (movedim(with_, (nd - 2, nd - 1), (i, j)),)
    return _window(input, [shape[k] for k in rest] + [n], [steps[k] for k in rest] + [steps[i] + steps[j]], "DiagonalBackward0", back, at)


def diag(input, diagonal=0):
    if input.ndim == 2:
        return _DIAGONAL(input, diagonal).clone()
    return diag_embed(input, diagonal)


_DIAGONAL = diagonal


def diag_embed(input, offset=0, dim1=-2, dim2=-1):
    n = input.shape[-1] + _b.abs(offset)
    k = arange(input.shape[-1])
    out = index_put(zeros(tuple(input.shape[:-1]) + (n, n), dtype=input.dtype), (Ellipsis, k + _b.max(-offset, 0), k + _b.max(offset, 0)), input)
    return movedim(out, (-2, -1), (dim1, dim2))


def trace(input):
    return _DIAGONAL(input).sum()


def meshgrid(*tensors, indexing="ij"):
    tensors = tensors[0] if len(tensors) == 1 and isinstance(tensors[0], (tuple, list)) else tensors
    xy = indexing == "xy" and len(tensors) >= 2
    if xy:
        tensors = (tensors[1], tensors[0]) + tuple(tensors[2:])
    shape = [x.numel() for x in tensors]
    out = [expand(reshape(x, [-1 if i == k else 1 for i in range(len(shape))]), shape) for k, x in enumerate(tensors)]
    return (out[1], out[0]) + tuple(out[2:]) if xy else tuple(out)


def cartesian_prod(*tensors):
    return tensors[0] if len(tensors) == 1 else stack([x.reshape(-1) for x in meshgrid(*tensors)], 1)


def unfold(input, dimension, size, step):
    d = _dim(dimension, input.ndim)
    n = input.shape[d]
    if size > n:
        raise RuntimeError(f"maximum size for tensor at dimension {d} is {n} but size is {size}")
    shape, steps = list(input._a.shape), list(input._a.strides)
    was = tuple(shape)
    shape[d], width = (n - size) // step + 1, steps[d]
    steps[d] = width * step
    picks = (arange(shape[d]) * step).reshape(-1, 1) + arange(size)

    def back(g):
        return (index_put(zeros(was, dtype=g.dtype), (slice(None),) * d + (picks,), g.movedim(-1, d + 1), True),)
    return _window(input, shape + [size], steps + [width], "UnfoldBackward0", back)


# ---- numbers by their places -------------------------------------------------------------------------

def _plain_index(index):
    """An index with its tensors as arrays; and whether it is only whole numbers, slices, None and `...`."""
    parts, basic = [], True
    for p in index if isinstance(index, tuple) else (index,):
        if isinstance(p, Tensor):
            a = p._a
            if a.dtype.kind in "iu" and a.dtype.name != "uint8" and not a.ndim:
                p = _b.int(a)
            else:
                if a.dtype.name == "uint8":
                    a = a != 0
                elif a.dtype.kind not in "bi":
                    raise IndexError("tensors used as indices must be long, int, byte or bool tensors")
                p, basic = a, False
        elif isinstance(p, (list, range)) or isinstance(p, tuple):
            p, basic = _np.asarray(_plain(list(p))), False
            if not p.size:
                p = p.astype(int64.np)
        elif isinstance(p, (_np.ndarray, _b.bool, _np.generic)):
            p, basic = _np.asarray(p), False
        elif isinstance(p, slice):
            if p.step is not None and _b.int(p.step) <= 0:
                raise ValueError("step must be greater than zero")
            p = slice(*[x if x is None else x.__index__() for x in (p.start, p.stop, p.step)])
        parts.append(p)
    return tuple(parts), basic


def _put_back(g, shape, index):
    """The gradient of a window: zeros of the whole shape with g in the window."""
    def made(v):
        out = _np.zeros(shape, v.dtype)
        out[index] = v
        return out
    return _made(made(g._a), "SliceBackward0", (g,), lambda gg: (gg[index],))


def getitem(self, index):
    a = self._a
    if a.ndim and not (type(index) is slice and index.step is not None):
        made = _np._n_basic(a, index)
        if made is not None and not (type(index) is tuple and _b.any(type(p) is slice and p.step is not None and p.step <= 0 for p in index)):
            if not (self._wants and _STATE["grad"]):
                return _made(made, "", (self,), None, view=self)
            shape = a.shape
            return _made(made, "SelectBackward0" if type(index) is _b.int else "SliceBackward0", (self,), lambda g: (_put_back(g, shape, index),), view=self)
    if type(index) is list and not _b.any(isinstance(x, (slice, list, Tensor)) or x is None for x in index):
        index = (index,)
    elif type(index) is list:
        index = tuple(index)
    index, basic = _plain_index(index)
    used = _b.sum(0 if p is None or p is Ellipsis else p.ndim if type(p) is _np.ndarray and p.dtype.kind == "b" else 1 for p in index)
    if used > a.ndim:
        raise IndexError(f"too many indices for tensor of dimension {a.ndim}" if a.ndim else "invalid index of a 0-dim tensor. Use `tensor.item()` in Python or `tensor.item<T>()` in C++ to convert a 0-dim tensor to a number")
    shape = a.shape
    if basic:
        try:
            plan = a._plan(index) if a.ndim else ("window", 0, [1] * len([p for p in index if p is None]), [0] * len([p for p in index if p is None]))
        except IndexError as e:
            raise IndexError(str(e).replace(" axis ", " dimension ")) from None
        return _window(self, plan[2], plan[3], "SelectBackward0" if len(index) == 1 and isinstance(index[0], _b.int) else "SliceBackward0",
                       lambda g: (_put_back(g, shape, index),), plan[1])
    if len(index) == 1 and index[0].dtype.kind == "i" and a.ndim:
        return index_select(self, 0, _wrap(index[0]), node="IndexBackward0")
    places = _np._index_places(shape, index)
    flat = _np._f_take_flat(_np._ordered(a).reshape(-1), places)
    return _made(flat, "IndexBackward0", (self,), lambda g: (_add_at(g, shape, places),))


def _add_at(g, shape, places):
    """Zeros of `shape` with each number of g added at its place."""
    out = _np.zeros([_math.prod(shape)], g._a.dtype)
    _np._f_add_flat(out, _np._ordered(places), _np._ordered(g._a))
    return _made(out.reshape(shape), "IndexPutBackward0", (g,), lambda gg: (_take_at(gg, places),))


def _take_at(t, places):
    shape = t._a.shape
    return _made(_np._f_take_flat(_np._ordered(t._a).reshape(-1), places), "IndexBackward0", (t,), lambda g: (_add_at(g, shape, places),))


def _put_at(t, places, value, accumulate=False, node="IndexPutBackward0"):
    """t with the numbers of `value` (which spreads over the places) put, or added, at their places."""
    out = _np._f_cast(t._a, t._a.dtype._t).reshape(-1)
    if not isinstance(value, Tensor):
        value = _wrap(_t._operand(value, t.dtype))
    if value.dtype is not t.dtype:
        value = _cast(value, t.dtype)
    spread = _np._f_cast(_np._stretch(value._a, places.shape), value._a.dtype._t) if value._a.shape != places.shape else _np._ordered(value._a)
    (_np._f_add_flat if accumulate else _np._f_put_flat)(out, _np._ordered(places), spread)
    vshape = value._a.shape

    def back(g):
        kept = g if accumulate else _put_at(g, places, 0)
        return kept, _reduce_to(_take_at(g, places), vshape) if value._wants else None
    return _made(out.reshape(t._a.shape), node, (t, value), back)


def index_put(input, indices, values, accumulate=False):
    index, _ = _plain_index(tuple(indices))
    return _put_at(input, _index_places(input._a.shape, index), values, accumulate)


def _index_places(shape, index):
    if not _b.any(type(p) is _np.ndarray for p in index):
        return _np.arange(_math.prod(shape)).reshape(shape)[index]
    return _np._index_places(shape, index)


def setitem(self, index, value):
    index, basic = _plain_index(tuple(index) if type(index) is list and _b.any(isinstance(x, (slice, Tensor)) for x in index) else (index,) if type(index) is list else index)
    if _STATE["grad"] and (self._wants or (isinstance(value, Tensor) and value._wants)):
        if self._wants and self.grad_fn is None:
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
        places = _np.asarray(_index_places(self._a.shape, index))
        _replace(self, _put_at(_alias(self), places, value, node="CopySlices"))
        return
    if isinstance(value, Tensor):
        value = value._a
        if value.dtype.kind in "fc" and self._a.dtype.kind in "biu":
            value = value.astype(self._a.dtype)
    elif not isinstance(value, _np.ndarray):
        value = _t._operand(value, self.dtype)
    try:
        self._a[index] = value
    except ValueError as e:
        raise RuntimeError(str(e)) from None
    self._version[0] += 1


def _alias(t):
    """t as it is now, with its history, for an operation that is about to change it in place: with
    numbers of its own when it is part of a graph, whose gradients may read them later."""
    out = _wrap(t._a.copy()) if t._wants else _share(t)
    out._wants, out.grad_fn = t._wants, t.grad_fn
    return out


def _gather_places(shape, d, index):
    """The places, in a tensor of `shape`, of the numbers `index` picks along dimension d."""
    steps = _np._natural(shape, 1)
    out = index * steps[d]
    for k, n in enumerate(index.shape):
        if k != d and steps[k] and n > 1:
            out = out + (_np.arange(n) * steps[k]).reshape((-1,) + (1,) * (index.ndim - 1 - k))
    return _np._ordered(_np.asarray(out))


def _check_index(name, input, d, index):
    if index.dtype.name not in ("int64", "int32"):
        raise RuntimeError(f"{name}(): Expected dtype int64 for index")
    if _b.max(index.ndim, 1) != _b.max(input.ndim, 1):
        raise RuntimeError(f"Index tensor must have the same number of dimensions as {'input' if name == 'gather' else 'self'} tensor")
    a = index._a.astype(int64.np) if index._a.dtype.name != "int64" else index._a
    if a.ndim == 0:
        a = a.reshape(1)
    n = input.shape[d] if input.ndim else 1
    if a.size and (a.min() < 0 or a.max() >= n):
        worst = a.min() if a.min() < 0 else a.max()
        raise (IndexError if name == "take" else RuntimeError)(f"index {_b.int(worst)} is out of bounds for dimension {d} with size {n}")
    return a


def gather(input, dim, index, *, sparse_grad=False, out=None):
    d = _dim(dim, input.ndim)
    places = _gather_places(input._a.shape or (1,), d, _check_index("gather", input, d, index))
    shape = input._a.shape
    result = _np._f_take_flat(_np._ordered(input._a).reshape(-1), places).reshape(index._a.shape)
    return _made(result, "GatherBackward0", (input,), lambda g: (_add_at(g, shape, places.reshape(g._a.shape)),))


def take_along_dim(input, indices, dim=None):
    if dim is None:
        return gather(input.reshape(-1), 0, indices.reshape(-1))
    d = _dim(dim, input.ndim)
    ahead = broadcast_shapes(_without(input.shape, d), _without(indices.shape, d))
    spread = lambda x: expand(x, tuple(ahead[:d]) + (x.shape[d],) + tuple(ahead[d:]))
    return gather(spread(input), d, spread(indices))


def take(input, index):
    n = input.numel()
    a = index._a
    if a.size and (a.min() < -n or a.max() >= n):
        raise IndexError("out of range: tried to access index out of the range of the tensor")
    return _take_at(input.reshape(-1), _np._ordered(_np.asarray(a + (a < 0) * n)))


def scatter(input, dim, index, src=None, value=None, *, reduce=None):
    src = src if src is not None else value
    d = _dim(dim, input.ndim)
    a = _check_index("scatter", input, d, index)
    places = _gather_places(input._a.shape or (1,), d, a)
    if isinstance(src, Tensor) and src.ndim and src._a.shape != a.shape:
        src = src[tuple(slice(0, n) for n in a.shape)]
    if reduce == "add":
        return _put_at(input, places, src, True, "ScatterAddBackward0")
    if reduce == "multiply":
        return scatter_reduce(input, dim, index, src if isinstance(src, Tensor) else full(tuple(index.shape), src, dtype=input.dtype), "prod")
    return _put_at(input, places, src, node="ScatterBackward0")


def scatter_add(input, dim, index, src):
    d = _dim(dim, input.ndim)
    a = _check_index("scatter_add", input, d, index)
    if src.ndim and src._a.shape != a.shape:
        src = src[tuple(slice(0, n) for n in a.shape)]
    return _put_at(input, _gather_places(input._a.shape or (1,), d, a), src, True, "ScatterAddBackward0")


def scatter_reduce(input, dim, index, src, reduce, *, include_self=True):
    if reduce == "sum":
        return scatter_add(input if include_self else scatter(input, dim, index, 0), dim, index, src)
    if reduce == "mean":
        base = input if include_self else scatter(input, dim, index, 0)
        count = scatter_add(ones_like(input) if include_self else scatter(ones_like(input), dim, index, 0), dim, index, ones_like(src))
        total = scatter_add(base, dim, index, src)
        count = count.clamp(min=1)
        return total / count if input.dtype.category >= 2 else _t.floor_divide(total, count)
    if input._wants or src._wants:
        raise NotImplementedError(f"party.torch does not have the gradient of scatter_reduce(reduce={reduce!r}) yet")
    d = _dim(dim, input.ndim)
    places = _gather_places(input._a.shape, d, _check_index("scatter_reduce", input, d, index)).reshape(-1).tolist()
    values = src._a[tuple(slice(0, n) for n in index.shape)].reshape(-1).tolist()
    out = input._a.reshape(-1).tolist()
    seen = set() if include_self else None
    pick = {"prod": lambda a, b: a * b, "amax": _b.max, "amin": _b.min}[reduce]
    for p, v in zip(places, values):
        if seen is not None and p not in seen:
            seen.add(p)
            out[p] = v
        else:
            out[p] = pick(out[p], v)
    return _wrap(_np.array(out, dtype=input._a.dtype).reshape(input._a.shape))


def index_select(input, dim, index, *, out=None, node="IndexSelectBackward0"):
    d = _dim(dim, input.ndim)
    a = input._a
    picks = index._a
    n = a.shape[d] if a.ndim else 1
    if picks.size:
        low, high = picks.min(), picks.max()
        if low < -n or high >= n or (low < 0 and node != "IndexBackward0"):
            raise IndexError(f"index {_b.int(high if high >= n else low)} is out of bounds for dimension {d} with size {n}" if node == "IndexBackward0" else "index out of range in self")
    if not a.ndim:
        return input.clone()
    shape = a.shape
    if d == 0:
        row = _math.prod(shape[1:])
        picks = _np._ordered(picks if picks.dtype.name == "int64" else picks.astype(int64.np))
        result = _np._rows(a, picks) if row else _np.zeros(tuple(picks.shape) + tuple(shape[1:]), a.dtype)
        return _made(result, node, (input,), lambda g: (_add_rows(g, shape, picks),))
    moved = index_select(movedim(input, d, 0), 0, index)
    return movedim(moved, 0, d)


def _add_rows(g, shape, picks):
    """Zeros of `shape` with each row of g added to the row `picks` names."""
    out = _np.zeros(shape, g._a.dtype)
    if g._a.size:
        _np._f_add_flat(out.reshape(-1), _np._places(out, picks), _np._ordered(g._a))
    return _made(out, "IndexAddBackward0", (g,), lambda gg: (index_select(gg, 0, _wrap(picks), node="IndexBackward0"),))


def _rows_at(input, d, index):
    """The places of the slices of `input` that `index` names along dimension d."""
    shape = tuple(input._a.shape)
    places = _np.asarray(_np.arange(_math.prod(shape)).reshape(shape))
    return _np._ordered(places[(slice(None),) * d + (index._a.reshape(-1).astype(int64.np),)])


def index_add(input, dim, index, source, *, alpha=1):
    d = _dim(dim, input.ndim)
    return _put_at(input, _rows_at(input, d, index), source if alpha == 1 else source * alpha, True, "IndexAddBackward0")


def index_copy(input, dim, index, source):
    d = _dim(dim, input.ndim)
    return _put_at(input, _rows_at(input, d, index), source, node="IndexCopyBackward0")


def index_fill(input, dim, index, value):
    d = _dim(dim, input.ndim)
    return _put_at(input, _rows_at(input, d, index), value, node="IndexFillBackward0")


def masked_fill(input, mask, value):
    if mask.dtype is not bool_:
        raise RuntimeError("masked_fill_ only supports boolean masks, but got mask with dtype " + _t._LONG[mask.dtype.name].lower())
    if isinstance(value, Tensor):
        if value.ndim:
            raise RuntimeError(f"masked_fill_ only supports a 0-dimensional value tensor, but got tensor with {value.ndim} dimension(s).")
        return where(mask, value.to(input.dtype), input)
    made = _t._choose(mask._a, _t._operand(value, input.dtype), input._a)
    if made is None:
        raise RuntimeError(_t._mismatch(input, mask))
    was = input._a.shape
    return _made(made, "MaskedFillBackward0", (input,), lambda g: (_reduce_to(masked_fill(g, mask, 0), was),), (mask,))


def masked_select(input, mask):
    if mask.dtype is not bool_:
        raise RuntimeError("masked_select: expected BoolTensor for mask")
    shape = broadcast_shapes(input.shape, mask.shape)
    return expand(input, shape)[expand(mask, shape)] if shape else input.reshape(1)[mask.reshape(1)]


def masked_scatter(input, mask, source):
    places = _np.nonzero(_np.broadcast_to(mask._a, input._a.shape).reshape(-1))[0]
    return _put_at(input, places, source.reshape(-1)[:places.size], node="MaskedScatterBackward0")


def nonzero(input, *, as_tuple=False):
    a = input._a
    if not a.ndim:
        found = _np.nonzero(a.reshape(1))
        return tuple(_wrap(f) for f in found) if as_tuple else _wrap(_np.zeros((found[0].size, 0), int64.np))
    found = _np.nonzero(a)
    return tuple(_wrap(_np.asarray(f)) for f in found) if as_tuple else stack([_wrap(_np.asarray(f)) for f in found], 1)


argwhere = nonzero


# ---- order ----------------------------------------------------------------------------------------------

def argsort(input, dim=-1, descending=False, stable=False):
    a = input._a
    if not a.ndim:
        return zeros((), dtype=int64)
    d = _dim(dim, a.ndim)
    if descending:              # backwards twice, so that equal numbers stay in the order they came in
        back = (slice(None),) * d + (slice(None, None, -1),)
        order = _np.argsort(a[back].copy(), axis=d, kind="stable")
        return _wrap((a.shape[d] - 1 - order)[back].copy())
    return _wrap(_np.argsort(a, axis=d, kind="stable"))


def sort(input, dim=-1, descending=False, stable=False, *, out=None):
    order = argsort(input, dim, descending)
    return _pair("sort", gather(input, dim, order) if input.ndim else input.clone(), order)


def msort(input):
    return sort(input, 0).values


def topk(input, k, dim=-1, largest=True, sorted=True, *, out=None):
    if not input.ndim:
        return _pair("topk", input.clone(), zeros((), dtype=int64))
    d = _dim(dim, input.ndim)
    if not 0 <= k <= input.shape[d]:
        raise RuntimeError("selected index k out of range")
    a = input._a
    if largest and 0 < k <= 64 and d == a.ndim - 1 and a.size and a.dtype.name in ("float32", "float64"):
        found = _np._o_best(_np._n_ordered(a), k)
        if found is not None:
            order = _wrap(found[1])
            if not (input._wants and _STATE["grad"]):
                return _pair("topk", _wrap(found[0]), order)
            return _pair("topk", gather(input, d, order), order)
    order = argsort(input, d, largest).narrow(d, 0, k)
    order = _wrap(order._a.copy())
    return _pair("topk", gather(input, d, order), order)


def kthvalue(input, k, dim=-1, keepdim=False):
    d = _dim(dim, input.ndim)
    order = _wrap(argsort(input, d).narrow(d, k - 1, 1)._a.copy())
    values = gather(input, d, order)
    return _pair("kthvalue", values if keepdim else values.squeeze(d), order if keepdim else order.squeeze(d))


def unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    got = _np.unique(input._a, return_inverse=True, return_counts=True, axis=dim)
    out = [_wrap(_np.asarray(x)) for x in got]
    if dim is None:
        out[1] = out[1].reshape(tuple(input.shape))
    picked = [out[0]] + ([out[1]] if return_inverse else []) + ([out[2]] if return_counts else [])
    return picked[0] if len(picked) == 1 else tuple(picked)


def unique_consecutive(input, return_inverse=False, return_counts=False, dim=None):
    if dim is not None:
        raise NotImplementedError("party.torch does not have unique_consecutive along a dimension yet")
    flat = input.reshape(-1)
    first = cat([ones(1, dtype=bool_), flat[1:] != flat[:-1]]) if flat.numel() else zeros(0, dtype=bool_)
    starts = nonzero(first).reshape(-1)
    out = [flat[starts]]
    if return_inverse:
        out.append((first.to(int64).cumsum(0) - 1).reshape(tuple(input.shape)))
    if return_counts:
        out.append(cat([starts[1:], tensor([flat.numel()])]) - starts)
    return out[0] if len(out) == 1 else tuple(out)


def searchsorted(sorted_sequence, values, *, out_int32=False, right=False, side=None):
    v = values._a if isinstance(values, Tensor) else _np.asarray(values)
    side = side or ("right" if right else "left")
    s = sorted_sequence._a
    if s.ndim == 1:
        out = _np.asarray(_np.searchsorted(s, v.reshape(-1), side=side)).reshape(v.shape)
    else:
        rows, find = s.reshape(-1, s.shape[-1]), v.reshape(-1, v.shape[-1])
        out = _np.stack([_np.searchsorted(r, f, side=side) for r, f in zip(rows, find)]).reshape(v.shape)
    return _wrap(out.astype("int32") if out_int32 else out.astype("int64"))


def bucketize(input, boundaries, *, out_int32=False, right=False):
    return searchsorted(boundaries, input, out_int32=out_int32, right=right)


def bincount(input, weights=None, minlength=0):
    out = _np.bincount(input._a, None if weights is None else weights._a, minlength)
    return _wrap(out if weights is None else out.astype(weights._a.dtype) if weights.dtype is float32 else out)


def isin(elements, test_elements):
    e_, f = (x._a if isinstance(x, Tensor) else _np.asarray(x) for x in (elements, test_elements))
    return _wrap(_np.asarray(_np.isin(e_, f)))


# ---- matrices -----------------------------------------------------------------------------------------------

def matmul(input, other, *, out=None):
    a, b = input._a, other._a
    if b.ndim == 2 and a.ndim > 2 and a.size and b.size and a.shape[-1] == b.shape[0] and a.dtype is b.dtype and not _np._f_in_order(a):
        if other._wants:                    # PyTorch makes one long table of them when the second is being trained,
            return matmul(input.reshape(-1, a.shape[-1]), other).reshape(*a.shape[:-1], b.shape[1])
        rows = input.reshape(-1, *a.shape[-2:])     # and goes table by table when not
        if a.itemsize not in a.strides[-2:] and a.shape[-2] * a.shape[-1] * b.shape[1] >= 400:
            rows = rows.contiguous()                # (no row and no column lies in one piece: it is copied first)
        return matmul(rows, other.expand(rows._a.shape[0], *b.shape)).reshape(*a.shape[:-1], b.shape[1])
    made = _t._matmul(a, b)
    if made is not None:
        return _recorded_product(input, other, made)
    if not a.ndim or not b.ndim:
        raise RuntimeError(f"both arguments to matmul need to be at least 1D, but they are {a.ndim}D and {b.ndim}D")
    if a.dtype is not b.dtype:
        raise RuntimeError(f"expected m1 and m2 to have the same dtype, but got: {_C_NAME[input.dtype.name]} != {_C_NAME[other.dtype.name]}")
    inner = b.shape[-2] if b.ndim > 1 else b.shape[0]
    if a.shape[-1] != inner:
        if a.ndim == 1 and b.ndim == 1:
            raise RuntimeError(f"inconsistent tensor size, expected tensor [{a.shape[0]}] and src [{b.shape[0]}] to have the same number of elements, but got {a.shape[0]} and {b.shape[0]} elements respectively")
        rows = _math.prod(a.shape[:-1])
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({rows}x{a.shape[-1]} and {inner}x{b.shape[-1] if b.ndim > 1 else 1})")
    try:
        # many tables times one: the tables are one long table
        if a.ndim > 2 and b.ndim == 2 and _np._f_in_order(a):
            made = _np.matmul(a.reshape(-1, a.shape[-1]), b).reshape(a.shape[:-1] + b.shape[-1:])
        else:
            made = _np.matmul(a, b)
    except ValueError as e:
        raise RuntimeError(str(e)) from None
    return _recorded_product(input, other, _array(made))


def _by_columns(t):
    """Whether a table lies in memory column after column."""
    a = t._a
    return a.strides[0] == a.itemsize and a.strides[1] == a.itemsize * _b.max(a.shape[0], 1) and not _np._f_in_order(a)


def _first_back(g, x, y):
    """The gradient of x in x @ y, two tables: turned when x is, as PyTorch works it out (the last bit can depend on it)."""
    return matmul(y, g.t()).t() if _by_columns(x) else matmul(g, y.t())


def _second_back(g, x, y):
    return matmul(g.t(), x).t() if _by_columns(y) else matmul(x.t(), g)


def _recorded_product(input, other, made):
    """The array `made`, input @ other, as a tensor with its gradient."""
    a, b = input._a, other._a
    if not (input._wants or other._wants) or not _STATE["grad"]:
        return _wrap(made)

    def back(g):
        x, y = (t.conj() if t.dtype.category == 3 else t for t in (input, other))
        if x.ndim == 1 and y.ndim == 1:
            return g * y if input._wants else None, g * x if other._wants else None
        if x.ndim == 1:
            return (_reduce_to(matmul(y, g.unsqueeze(-1)).squeeze(-1), x.shape) if input._wants else None,
                    _reduce_to(matmul(x.unsqueeze(-1), g.unsqueeze(-2)), y.shape) if other._wants else None)
        if y.ndim == 1:
            return (_reduce_to(matmul(g.unsqueeze(-1), y.unsqueeze(0)), x.shape) if input._wants else None,
                    _reduce_to(matmul(x.mT, g.unsqueeze(-1)).squeeze(-1), y.shape) if other._wants else None)
        gx = gy = None
        if input._wants:
            gx = _first_back(g, x, y) if x.ndim == y.ndim == 2 else _reduce_to(matmul(g, y.mT), x.shape)
        if other._wants:
            if y.ndim == 2:
                gy = _second_back(g.reshape(-1, g.shape[-1]), x.reshape(-1, x.shape[-1]), y)
            else:
                gy = _reduce_to(matmul(x.mT, g), y.shape)
        return gx, gy
    return _made(made, "DotBackward0" if a.ndim == b.ndim == 1 else "MmBackward0" if a.ndim == b.ndim == 2 else "MatmulBackward0", (input, other), back, (input, other))


_C_NAME = {"float32": "float", "float64": "double", "float16": "c10::Half", "int64": "long", "int32": "int", "int16": "short", "int8": "signed char",
           "uint8": "unsigned char", "bool": "bool", "complex64": "c10::complex<float>", "complex128": "c10::complex<double>"}


def _only(name, dims, what):
    def fn(input, mat2, *, out=None):
        if (input.ndim, mat2.ndim) != dims:
            raise RuntimeError(what)
        return matmul(input, mat2)
    fn.__name__ = name
    return fn


mm = _only("mm", (2, 2), "self must be a matrix")
mv = _only("mv", (2, 1), "vector + matrix @ vector expected, got 1, 1, 1")
dot = _only("dot", (1, 1), "1D tensors expected, but got 2D and 2D tensors")


def bmm(input, mat2, *, out=None):
    if input.ndim != 3 or mat2.ndim != 3:
        raise RuntimeError("batch1 must be a 3D tensor")
    if input.shape[0] != mat2.shape[0]:
        raise RuntimeError(f"Expected size for first two dimensions of batch2 tensor to be: [{input.shape[0]}, {input.shape[2]}] but got: [{mat2.shape[0]}, {mat2.shape[1]}].")
    return matmul(input, mat2)


def outer(input, vec2):
    if input.ndim != 1 or vec2.ndim != 1:
        raise RuntimeError(f"outer: Expected 1-D argument self, but got {input.ndim}-D")
    return input.reshape(-1, 1) * vec2


ger = outer


def inner(input, other):
    return matmul(input, other) if input.ndim == 1 or other.ndim == 1 else tensordot(input, other, ([-1], [-1]))


def addmm(input, mat1, mat2, *, beta=1, alpha=1):
    a, x, y = input._a, mat1._a, mat2._a
    if x.ndim != 2 or y.ndim != 2:
        raise RuntimeError(f"mat1 must be a matrix, got {x.ndim}-D tensor" if x.ndim != 2 else f"mat2 must be a matrix, got {y.ndim}-D tensor")
    shape = (x.shape[0], y.shape[1])
    if beta == 1 and alpha == 1 and x.dtype is y.dtype is a.dtype and x.dtype.name in ("float32", "float64") and x.size and y.size and x.shape[1] == y.shape[0] and (
            a.ndim <= 2 and _b.all(n == 1 or n == m for n, m in zip(a.shape[::-1], shape[::-1]))):
        made = _t._linear(x, y.T, _np._ordered(a if a.shape == shape[1:] else _np._stretch(a, shape)))          # the product is added to it number by number: one rounding less
        if not _STATE["grad"]:
            return _wrap(made)

        def back(g):
            return (_reduce_to(g, a.shape) if input._wants else None, _first_back(g, mat1, mat2) if mat1._wants else None, _second_back(g, mat1, mat2) if mat2._wants else None)
        return _made(made, "AddmmBackward0", (input, mat1, mat2), back, (mat1, mat2))
    return (input * beta if beta != 1 else input) + (matmul(mat1, mat2) * alpha if alpha != 1 else matmul(mat1, mat2))


def baddbmm(input, batch1, batch2, *, beta=1, alpha=1):
    return (input * beta if beta != 1 else input) + (matmul(batch1, batch2) * alpha if alpha != 1 else matmul(batch1, batch2))


def tensordot(a, b, dims=2):
    if isinstance(dims, _b.int):
        da, db = list(range(a.ndim - dims, a.ndim)), list(range(dims))
    else:
        da, db = ([d] if isinstance(d, _b.int) else list(d) for d in dims)
    da, db = [_dim(d, a.ndim) for d in da], [_dim(d, b.ndim) for d in db]
    ra, rb = [d for d in range(a.ndim) if d not in da], [d for d in range(b.ndim) if d not in db]
    k = _math.prod(a.shape[d] for d in da)
    x = a.permute(ra + da).reshape(_math.prod(a.shape[d] for d in ra), k)
    y = b.permute(db + rb).reshape(k, _math.prod(b.shape[d] for d in rb))
    return matmul(x, y).reshape([a.shape[d] for d in ra] + [b.shape[d] for d in rb])


def einsum(equation, *operands):
    operands = list(operands[0]) if len(operands) == 1 and isinstance(operands[0], (tuple, list)) else list(operands)
    equation = equation.replace(" ", "")
    left, arrow, right = equation.partition("->")
    terms = left.split(",")
    if len(terms) != len(operands):
        raise RuntimeError("einsum(): fewer operands were provided than specified in the equation" if len(terms) > len(operands) else "einsum(): more operands were provided than specified in the equation")
    dots = 0
    for term, x in zip(terms, operands):
        if "..." in term:
            dots = _b.max(dots, x.ndim - len(term.replace("...", "")))
    marks = "".join(chr(0x100 + i) for i in range(dots))       # letters of their own for the dimensions under `...`
    full_terms = []
    for term, x in zip(terms, operands):
        if "..." in term:
            n = x.ndim - len(term.replace("...", ""))
            term = term.replace("...", marks[dots - n:])
        if len(term) != x.ndim:
            raise RuntimeError(f"einsum(): the number of subscripts in the equation ({len(term)}) does not match the number of dimensions ({x.ndim}) for operand")
        full_terms.append(term)
    if not arrow:
        every = "".join(full_terms)
        right = marks + "".join(sorted(c for c in set(every) if every.count(c) == 1 and c not in marks))
    else:
        right = right.replace("...", marks)
    sizes = {}
    for k, (term, x) in enumerate(zip(full_terms, operands)):
        for c in sorted(set(term)):                 # a letter twice in one operand: its diagonal
            while term.count(c) > 1:
                i = term.index(c)
                j = term.index(c, i + 1)
                x = diagonal(x, 0, i, j)
                term = term[:i] + term[i + 1:j] + term[j + 1:] + c
        for c, n in zip(term, x.shape):
            if sizes.get(c, 1) != 1 and n not in (1, sizes[c]):
                raise RuntimeError(f"einsum(): subscript {c} has size {n} for operand {k} which does not broadcast with previously seen size {sizes[c]}")
            sizes[c] = _b.max(sizes.get(c, 1), n) if n else 0
        operands[k], full_terms[k] = x, term
    term, x = full_terms[0], operands[0]
    for k in range(1, len(operands)):
        later = set(right) | set("".join(full_terms[k + 1:]))
        term, x = _contract(term, x, full_terms[k], operands[k], later, sizes)
    gone = [i for i, c in enumerate(term) if c not in right]
    if gone:
        x = x.sum(tuple(gone))
        term = "".join(c for c in term if c in right)
    return x.permute([term.index(c) for c in right]) if term != right else x


def _contract(ta, a, tb, b, later, sizes):
    """Two operands of an einsum made one: a matrix product, with the letters both have that are still needed as its rows of tables."""
    for c in [c for c in ta if c not in tb and c not in later]:
        a, ta = a.sum(ta.index(c)), ta.replace(c, "")
    for c in [c for c in tb if c not in ta and c not in later]:
        b, tb = b.sum(tb.index(c)), tb.replace(c, "")
    batch = [c for c in ta if c in tb and c in later]
    summed = [c for c in ta if c in tb and c not in later]
    oa, ob = [c for c in ta if c not in tb], [c for c in tb if c not in ta]
    wide = lambda x, term, order: expand(x.permute([term.index(c) for c in order]), [x.shape[term.index(c)] if c in oa + ob else sizes[c] for c in order])
    count = lambda cs: _math.prod(sizes[c] for c in cs)
    size_a, size_b = [a.shape[ta.index(c)] for c in oa], [b.shape[tb.index(c)] for c in ob]
    x = wide(a, ta, batch + oa + summed).reshape([count(batch), _math.prod(size_a), count(summed)])
    y = wide(b, tb, batch + summed + ob).reshape([count(batch), count(summed), _math.prod(size_b)])
    return "".join(batch + oa + ob), matmul(x, y).reshape([sizes[c] for c in batch] + size_a + size_b)


def kron(input, other):
    nd = _b.max(input.ndim, other.ndim)
    a, b = input.reshape((1,) * (nd - input.ndim) + tuple(input.shape)), other.reshape((1,) * (nd - other.ndim) + tuple(other.shape))
    x = a.reshape([n for d in a.shape for n in (d, 1)]) * b.reshape([n for d in b.shape for n in (1, d)])
    return x.reshape([p * q for p, q in zip(a.shape, b.shape)])


def cross(input, other, dim=None):
    d = _dim(dim, input.ndim) if dim is not None else next(i for i, n in enumerate(input.shape) if n == 3)
    a, b = input.unbind(d), other.unbind(d)
    return stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], d)


def cdist(x1, x2, p=2.0):
    apart = x1.unsqueeze(-2) - x2.unsqueeze(-3)
    return norm(apart, p, -1)


# ---- comparing whole tensors ---------------------------------------------------------------------------------

def equal(input, other):
    return input.shape == other.shape and _b.bool((input._a == other._a).all())


def isclose(input, other, rtol=1e-05, atol=1e-08, equal_nan=False):
    return _wrap(_np.asarray(_np.isclose(input._a, other._a, rtol, atol, equal_nan)))


def allclose(input, other, rtol=1e-05, atol=1e-08, equal_nan=False):
    if input.dtype is not other.dtype:
        raise RuntimeError(f"{_C_NAME[input.dtype.name]} did not match {_C_NAME[other.dtype.name]}")
    return _b.bool(isclose(input, other, rtol, atol, equal_nan)._a.all())


def nan_to_num(input, nan=0.0, posinf=None, neginf=None):
    if input.dtype.category < 2:
        return input.clone()
    info = _np.finfo(input._a.dtype)
    a = input._a
    made = _np.where(_np.isnan(a), _t._operand(nan, input.dtype), a)
    made = _np.where(a == inf, _t._operand(_b.float(info.max) if posinf is None else posinf, input.dtype), made)
    made = _np.where(a == -inf, _t._operand(_b.float(info.min) if neginf is None else neginf, input.dtype), made)
    return _made(made, "NanToNumBackward0", (input,), lambda g: (where(input.isfinite(), g, 0.0),), (input,))


def nansum(input, dim=None, keepdim=False, *, dtype=None):
    return sum(input.masked_fill(input.isnan(), 0), dim, keepdim, dtype=dtype)


def nanmean(input, dim=None, keepdim=False, *, dtype=None):
    here = (~input.isnan()).detach()
    return nansum(input, dim, keepdim, dtype=dtype) / sum(here, dim, keepdim)


def quantile(input, q, dim=None, keepdim=False, *, interpolation="linear"):
    at = q if isinstance(q, Tensor) else tensor(q, dtype=input.dtype)
    x, d = (input.reshape(-1), 0) if dim is None else (input, _dim(dim, input.ndim))
    ranked = x.sort(d).values.movedim(d, -1)
    n = ranked.shape[-1]
    place = at.reshape(-1) * (n - 1)
    if interpolation in ("lower", "higher", "nearest"):
        place = {"lower": _t.floor, "higher": _t.ceil, "nearest": _t.round}[interpolation](place)
    low = place.floor().to(int64)
    high = place.ceil().to(int64)
    below, above = ranked[..., low], ranked[..., high]
    weight = full_like(place, 0.5) if interpolation == "midpoint" else (place - low).to(input.dtype)
    out = _t.lerp(below, above, weight).movedim(-1, 0)
    if not at.ndim:
        out = out[0]
    if keepdim:
        out = out.reshape(([1] * input.ndim if dim is None else None) and list(at.shape) + [1] * input.ndim) if dim is None else out.unsqueeze(d + at.ndim)
    return out


def _widest(input, dim, dtype):
    if dtype is not None:
        return input.to(dtype)
    if input.dtype.category < 2:
        raise RuntimeError(f'"softmax_lastdim_kernel_impl" not implemented for \'{_t._LONG[input.dtype.name]}\'')
    return input


def softmax(input, dim, dtype=None):
    input = _widest(input, dim, dtype)
    d, a = _dim(dim, input.ndim), input._a
    if not a.ndim:
        return ones_like(input)
    if a.dtype.name in ("float32", "float64") and d == a.ndim - 1 and a.size:
        made = _t._softmax(_np._n_ordered(a))
    else:
        grown = _t.exp(_wrap(_np.asarray(a - a.max(axis=d, keepdims=True))))._a if a.size else a.copy()
        made = _np.asarray(grown / _add_up(grown, (d,), True))
    return _made(made, "SoftmaxBackward0", (input,),
                 lambda g, o: (_soft_back(0, g, o, d, lambda: (g - (g * o).sum(d, True)) * o),), keep=True)


def _soft_back(log, g, o, d, steps):
    """The gradient of softmax or log_softmax, along the last dimension by one native loop."""
    if _STATE["grad"] or o._a.dtype.name not in ("float32", "float64") or g._a.dtype is not o._a.dtype or d != o._a.ndim - 1 or not o._a.size:
        return steps()
    return _wrap(_t._soft_back(log, _np._n_ordered(g._a), _np._n_ordered(o._a)))


def log_softmax(input, dim, dtype=None):
    input = _widest(input, dim, dtype)
    d, a = _dim(dim, input.ndim), input._a
    if not a.ndim:
        return zeros_like(input)
    if a.dtype.name in ("float32", "float64") and d == a.ndim - 1 and a.size:
        made = _t._log_softmax(_np._n_ordered(a))
    else:
        moved = a - a.max(axis=d, keepdims=True) if a.size else a
        made = _np.asarray(moved - _np.log(_add_up(_t.exp(_wrap(_np.asarray(moved)))._a, (d,), True)))
    return _made(made, "LogSoftmaxBackward0", (input,), lambda g, o: (_soft_back(1, g, o, d, lambda: g - o.exp() * g.sum(d, True)),), keep=True)


def relu(input):
    a = input._a
    if a.dtype.name in ("float32", "float64") and a.ndim:
        made = _t._map(4, _np._n_ordered(a))
    else:
        made = _np.asarray(_np.maximum(a, _np.asarray(0, a.dtype)))
    return _made(made, "ReluBackward0", (input,), lambda g, o: (_threshold_back(g, o),), keep=True)


def _threshold_back(g, o):
    if not _STATE["grad"] and o._a.dtype.name in ("float32", "float64") and g._a.dtype is o._a.dtype and o._a.ndim:
        return _wrap(_t._map_back(4, _np._n_ordered(g._a), _np._n_ordered(o._a)))
    on = (o > 0).to(g.dtype)
    return _made(g._a * on._a, "ThresholdBackwardBackward0", (g, o), lambda gg: (gg * on, zeros_like(o)))


def diff(input, n=1, dim=-1, prepend=None, append=None):
    parts = [x for x in (prepend, input, append) if x is not None]
    x = cat(parts, dim) if len(parts) > 1 else input
    d = _dim(dim, x.ndim)
    for _ in range(n):
        size = x.shape[d]
        x = x.narrow(d, 1, size - 1) - x.narrow(d, 0, size - 1) if x.dtype is not bool_ else x.narrow(d, 1, size - 1) ^ x.narrow(d, 0, size - 1)
    return x


# ---- put on the tensor ------------------------------------------------------------------------------------------

_t.tensor, _t.zeros, _t.ones, _t.full, _t.zeros_like, _t.nonzero = tensor, zeros, ones, full, zeros_like, nonzero

_FROM_T = """sub mul maximum minimum atan2 arctan2 fmod remainder eq ne lt le gt ge not_equal less less_equal greater greater_equal
bitwise_and bitwise_or bitwise_xor bitwise_left_shift bitwise_right_shift floor_divide div divide true_divide multiply subtract add pow neg negative
abs absolute sqrt exp exp2 expm1 log log2 log10 log1p sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh arcsin arccos arctan arcsinh
arccosh arctanh floor ceil trunc fix round sign sgn square reciprocal rsqrt sigmoid erf erfc isnan isinf isfinite signbit logical_not logical_and
logical_or logical_xor bitwise_not conj clamp clip lerp addcmul addcdiv""".split()
_FROM_HERE = """sum mean prod max min amax amin aminmax argmax argmin any all count_nonzero var std median cumsum cumprod cummax cummin logsumexp norm dist
view reshape view_as reshape_as flatten ravel unflatten permute transpose swapaxes swapdims t movedim moveaxis squeeze unsqueeze expand
expand_as broadcast_to repeat tile repeat_interleave narrow select split chunk tensor_split unbind flip fliplr flipud roll rot90 tril triu diagonal diag
diag_embed trace unfold gather take_along_dim take scatter scatter_add scatter_reduce index_select index_add index_copy index_fill index_put
masked_fill masked_select masked_scatter nonzero argwhere argsort sort msort topk kthvalue unique unique_consecutive matmul mm bmm mv dot outer ger inner
addmm baddbmm cross equal isclose allclose nan_to_num nansum nanmean quantile diff bincount kron softmax log_softmax relu""".split()
for _name in _FROM_T:
    setattr(Tensor, _name, getattr(_t, _name))
for _name in _FROM_HERE:
    if _name in ("view", "transpose"):          # the native type has these, and comes here for what it leaves
        _t._METHODS[_name] = globals()[_name]
    else:
        setattr(Tensor, _name, globals()[_name])

Tensor.where = lambda self, condition, other: where(condition, self, other)
Tensor.item_ = None
del Tensor.item_
_t._getitem, Tensor.__setitem__ = getitem, setitem
Tensor.imag = property(lambda self: _wrap(_np.imag(self._a)))
Tensor.real = property(lambda self: _t.real(self) if self.dtype.category == 3 else self)
Tensor.H = property(lambda self: transpose(self, 0, 1).conj())


def _operators():
    def two(fn, swapped=False):
        def op(self, other):
            if not isinstance(other, (Tensor, _b.int, _b.float, _b.complex)):
                if not isinstance(other, (_np.ndarray, _np.generic)):
                    return NotImplemented
                other = _wrap(_np.asarray(other))
            return fn(other, self) if swapped else fn(self, other)
        return op

    for name, fn in (("add", _t._add), ("sub", _t._sub), ("mul", _t.mul), ("truediv", _t.true_divide), ("floordiv", _t.floor_divide), ("mod", _t.remainder),
                     ("pow", _t.pow), ("and", _t.bitwise_and), ("or", _t.bitwise_or), ("xor", _t.bitwise_xor), ("lshift", _t.bitwise_left_shift), ("rshift", _t.bitwise_right_shift)):
        plain = two(fn)
        if name not in ("add", "sub", "mul", "truediv"):        # those are the native type's
            setattr(Tensor, f"__{name}__", plain)
            setattr(Tensor, f"__r{name}__", two(fn, True))

        def into(self, other, plain=plain):
            made = plain(_alias(self) if _STATE["grad"] else self, other)
            return made if made is NotImplemented else _replace(self, made)
        setattr(Tensor, f"__i{name}__", into)
    _t._OPERATORS[30] = matmul
    Tensor.__neg__, Tensor.__pos__, Tensor.__abs__, Tensor.__invert__ = _t.neg, lambda self: self, _t.abs, _t.bitwise_not


_operators()


def _in_place(name, fn):
    def op(self, *args, **kwargs):
        return _replace(self, fn(_alias(self) if _STATE["grad"] else self, *args, **kwargs))
    op.__name__ = name
    return op


for _name in """add sub mul div divide true_divide multiply subtract floor_divide fmod remainder pow neg negative abs absolute sqrt exp exp2 expm1 log log2 log10 log1p sin cos tan
asin acos atan atan2 sinh cosh tanh asinh acosh atanh floor ceil trunc fix round sign sgn square reciprocal rsqrt sigmoid erf erfc clamp clip lerp addcmul addcdiv
logical_not logical_and logical_or logical_xor bitwise_not bitwise_and bitwise_or bitwise_xor eq ne lt le gt ge
tril triu cumsum cumprod scatter scatter_add scatter_reduce index_add index_copy index_fill index_put masked_fill masked_scatter nan_to_num addmm baddbmm relu""".split():
    setattr(Tensor, _name + "_", _in_place(_name + "_", getattr(Tensor, _name)))
Tensor.clamp_min = lambda self, min: self.clamp(min=min)
Tensor.clamp_max = lambda self, max: self.clamp(max=max)
Tensor.clamp_min_ = lambda self, min: self.clamp_(min=min)
Tensor.clamp_max_ = lambda self, max: self.clamp_(max=max)


def _fill(self, value):
    if _t._is_meta(self):
        return self
    if not _STATE["grad"] or not (self._wants or isinstance(value, Tensor) and value._wants):
        self._a[...] = value._a if isinstance(value, Tensor) else _t._operand(value, self.dtype)
        self._version[0] += 1
        return self
    return _replace(self, expand(value, tuple(self.shape)) if isinstance(value, Tensor) else full_like(self, value))


def _copy(self, src, non_blocking=False):
    if _t._is_meta(self):
        return self
    if not _STATE["grad"] or not (self._wants or src._wants):
        self._a[...] = src._a if src._a.dtype is self._a.dtype else src._a.astype(self._a.dtype)
        self._version[0] += 1
        return self
    return _replace(self, _cast(expand(src, tuple(self.shape)), self.dtype))


def _reshape_in_place(name):
    def op(self, *args):
        made = getattr(Tensor, name)(_alias(self), *args)
        self._a, self._wants, self.grad_fn = made._a, made._wants, made.grad_fn
        return self
    return op


Tensor.fill_, Tensor.copy_ = _fill, _copy
Tensor.zero_ = lambda self: _fill(self, 0)
for _name in ("squeeze", "unsqueeze", "t", "transpose", "swapaxes"):
    setattr(Tensor, _name + "_", _reshape_in_place(_name))
