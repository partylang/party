"""torch.nn.functional, written on the tensor interface alone.

Float answers follow PyTorch's CPU kernels on Apple silicon: the same steps in
the same order, so most results are the same bytes. Where a kernel works on
blocks of numbers and finishes the last few one at a time with the C library
(`_by_blocks`), so does this file.
"""
import ctypes as _ctypes
import itertools as _itertools
import math as _math
import os as _os
import types as _types
import warnings as _warnings

if _os.environ.get("PARTY_TORCH_ON") == "torch":
    import torch
else:
    import party.torch as torch

_INF = float("inf")
_GRAIN = 32768          # PyTorch shares out work between threads in pieces no smaller than this


# ---------------------------------------------------------------- small helpers

_HALVES = tuple(getattr(torch, name) for name in ("float16", "bfloat16") if hasattr(torch, name))
_FLOATS = _HALVES + (torch.float32, torch.float64)


def _is_float(x):
    return x.dtype in _FLOATS


def _type_name(x):
    names = {"float32": "Float", "float64": "Double", "float16": "Half", "bfloat16": "BFloat16", "int64": "Long",
             "int32": "Int", "int16": "Short", "int8": "Char", "uint8": "Byte", "bool": "Bool"}
    short = str(x.dtype).split(".")[-1]
    return names.get(short, short)


def _needs_tensor(x, function, argument):
    if not torch.is_tensor(x):
        raise TypeError(f"{function}(): argument '{argument}' (position 1) must be Tensor, not {type(x).__name__}")


def _needs_float(x, what):
    if not _is_float(x):
        raise NotImplementedError(f'"{what}" not implemented for \'{_type_name(x)}\'')


def _numel(shape):
    return _math.prod(shape)


def _axis(dim, ndim):
    """`dim` counted from the front; IndexError when the tensor has no such dimension."""
    span = max(ndim, 1)
    if not -span <= dim < span:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-span}, {span - 1}], but got {dim})")
    return dim % span


def _broadcast_shape(*shapes):
    """The shape that all of `shapes` stretch to."""
    out = []
    for sizes in zip(*([1] * (max(map(len, shapes)) - len(s)) + list(s) for s in shapes)):
        wide = {k for k in sizes if k != 1}
        if len(wide) > 1:
            raise RuntimeError(f"Shape mismatch: objects cannot be broadcast to a single shape, got {shapes}")
        out.append(wide.pop() if wide else 1)
    return out


def _tuple_of(value, count, name):
    """`value` once for each of `count` dimensions."""
    if isinstance(value, int):
        return (value,) * count
    value = tuple(int(v) for v in value)
    if len(value) == 1:
        return value * count
    if len(value) != count:
        raise RuntimeError(f"{name} must either be a single int, or a tuple of {count} ints")
    return value


def _threads():
    count = getattr(torch, "get_num_threads", None)
    return count() if count else 1


def _pieces(count, grain):
    """The (begin, end) runs that PyTorch's threads take from `count` pieces of work."""
    threads = _threads()
    workers = 1 if count <= grain or threads == 1 else min(threads, -(-count // grain))
    size = max(1, -(-count // workers))
    return [(begin, min(count, begin + size)) for begin in range(0, count, size)]


def _with_value(path, value):
    """The numbers of `value` with the gradient of `path`."""
    if not path.requires_grad:
        return value
    out = path.clone()
    with torch.no_grad():
        out.copy_(value)
    return out


def _in_place(x, compute):
    """`x` after `compute(x)` has been written into it."""
    return x.copy_(compute(x.clone() if x.requires_grad else x))


def _fused(a, b, c):
    """a * b + c rounded once."""
    with torch.no_grad():
        if a.dtype == torch.float32:
            value = (a.detach().double() * b + c).float()
        else:                                               # the rounding error of the product, then of the sum
            b = torch.as_tensor(b, dtype=a.dtype)
            product, split = a * b, 134217729.0
            shifted = split * a
            a_high = shifted - (shifted - a)
            shifted = split * b
            b_high = shifted - (shifted - b)
            a_low, b_low = a - a_high, b - b_high
            product_error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + a_low * b_low
            total = product + c
            seen = total - product
            value = total + (((product - (total - seen)) + (c - seen)) + product_error)
            value = torch.where(torch.isfinite(value), value, total)
    if any(torch.is_tensor(t) and t.requires_grad for t in (a, b, c)):
        return _with_value(a * b + c, value)
    return value


# ------------------------------------------------ the C library, one number at a time

_scalar_kits = {}


def _guarded(function):
    def call(v):
        try:
            return function(v)
        except OverflowError:
            return _INF
        except ValueError:
            return float("nan")
    return call


def _scalar_kit(dtype):
    """exp, log, log1p, expm1, erf, tanh, fma and rounding (`r`) as C has them for `dtype`."""
    if dtype in _scalar_kits:
        return _scalar_kits[dtype]
    single = dtype == torch.float32
    kit = _types.SimpleNamespace()
    names = ("exp", "log", "log1p", "expm1", "erf", "tanh")
    try:
        number = _ctypes.c_float if single else _ctypes.c_double
        library = _ctypes.CDLL(None)

        def bind(name, count):
            function = getattr(library, name + ("f" if single else ""))
            function.restype = number
            function.argtypes = [number] * count
            return function
        for name in names:
            setattr(kit, name, bind(name, 1))
        kit.pow, kit.fma = bind("pow", 2), bind("fma", 3)
        kit.r = (lambda v: number(v).value) if single else float
    except (OSError, AttributeError, TypeError):      # no C library to call: round Python's own answers
        kit.r = (lambda v: torch.tensor(v, dtype=torch.float32).item()) if single else float
        for name in names:
            setattr(kit, name, lambda v, f=_guarded(getattr(_math, name)): kit.r(f(v)))
        kit.pow, kit.fma = lambda a, b: kit.r(a ** b), lambda a, b, c: kit.r(a * b + c)
    _scalar_kits[dtype] = kit
    return kit


def _fastest_first(x, steps):
    """The dimensions of `x` from the one that moves fastest through memory; a
    stretched one (a step of 0) stays where it stands."""
    order = [axis for axis in reversed(range(x.dim())) if x.shape[axis] > 1]
    for start in range(1, len(order)):
        at = start
        for before in reversed(range(start)):
            ahead, here = steps[order[before]], steps[order[at]]
            if ahead == 0 or here == 0:
                continue
            if ahead <= here:
                break
            order[before], order[at] = order[at], order[before]
            at = before
    return order


def _left_over(x, eager):
    """The places (an index tensor for each dimension) of the numbers of `x` that
    PyTorch's loops do one at a time: what is left after the last full block of
    each run of neighbours in memory, and everything when no two are neighbours."""
    block = 8 if x.dtype == torch.float32 else 4
    count = x.numel()
    steps = x.stride() if hasattr(x, "stride") else None
    order = list(reversed(range(x.dim()))) if steps is None else _fastest_first(x, steps)
    run = count
    if steps is not None and order and steps[order[0]] == 0:
        run = x.shape[order[0]]                             # one number, stretched along the run
    elif steps is not None:
        run = 1
        for axis in order:
            if steps[axis] != run:
                break
            run *= x.shape[axis]
    if run == count:
        grain = max(1, count // _threads()) if eager and count > _GRAIN // 2 else _GRAIN
        pieces = _pieces(count, grain)
    else:
        pieces = [(begin, begin + run) for begin in range(0, count, run)]
    left = [k for begin, end in pieces for k in range(end - (end - begin) % block, end)]
    if not left:
        return None
    places = [torch.zeros(len(left), dtype=torch.int64)] * x.dim()
    for axis in order:
        size = x.shape[axis]
        places[axis] = torch.tensor([k % size for k in left])
        left = [k // size for k in left]
    return tuple(places)


def _by_blocks(x, whole, single, eager=False):
    """`whole(x)`, with the numbers that PyTorch's vector loops leave over worked
    out by `single(number, kit)` instead. `eager` is for the kernels that go to
    threads sooner (gelu)."""
    if x.dtype in _HALVES:
        return _by_blocks(x.float(), whole, single, eager).to(x.dtype)
    out = whole(x)
    places = _left_over(x, eager)
    if places is None:
        return out
    kit = _scalar_kit(x.dtype)
    numbers = [x.item()] if x.dim() == 0 else x.detach()[places].tolist()
    answers = torch.tensor([single(v, kit) for v in numbers], dtype=x.dtype)
    with torch.no_grad():
        if x.dim() == 0:
            out.copy_(answers.reshape(()))
        else:
            out[places] = answers
    return out


def _one_by_one(x, name):
    """torch.log or torch.log1p of `x` (by `name`) with the C library's answer for every number."""
    out = getattr(torch, name)(x)
    if x.dtype not in (torch.float32, torch.float64):
        return out
    function = getattr(_scalar_kit(x.dtype), name)
    answers = [function(v) for v in x.detach().reshape(-1).tolist()]
    return _with_value(out, torch.tensor(answers, dtype=x.dtype).reshape(x.shape))


# ------------------------------------------------------------- sums in kernel order

_SHORT_WINDOW = 1024        # sums up to this long follow the kernels' order even where that takes a step for each number


def _running_total(x, times=None):
    """The sum over the last dimension, adding from the first number to the last;
    of x * times, in fused steps, when `times` is given."""
    total = x.sum(-1) if times is None else (x * times).sum(-1)
    if x.shape[-1] < (3 if times is None else 2) or not _is_float(x):
        return total
    with torch.no_grad():
        values = x.detach()
        acc = values[..., 0] if times is None else values[..., 0] * times[..., 0]
        for k in range(1, x.shape[-1]):
            acc = acc + values[..., k] if times is None else _fused(values[..., k], times[..., k], acc)
    return _with_value(total, acc)


def _lane_total(x):
    """The sum over the last dimension the way a 128-bit loop adds it: one total
    per lane, then the lanes together. The dimension stays, with size 1."""
    total = x.sum(-1, keepdim=True)
    lanes = 4 if x.dtype == torch.float32 else 2
    length = x.shape[-1]
    if length < lanes:
        return _with_value(total, _running_total(x.detach()).unsqueeze(-1))
    with torch.no_grad():
        values = x.detach()
        acc = values[..., :lanes]
        full = length - length % lanes
        for k in range(lanes, full, lanes):
            acc = acc + values[..., k:k + lanes]
        if full < length:
            acc = torch.cat([acc[..., :length - full] + values[..., full:], acc[..., length - full:]], -1)
        while acc.shape[-1] > 1:
            half = acc.shape[-1] // 2
            acc = acc[..., :half] + acc[..., half:]
    return _with_value(total, acc)


# ------------------------------------------------------------------- activations

def relu(input, inplace=False):
    """`input` with everything below zero replaced by zero; the slope at zero is zero."""
    _needs_tensor(input, "relu", "input")
    if input.dtype == torch.bool:
        raise NotImplementedError("Boolean inputs not supported for relu")
    compute = lambda x: x.masked_fill(x <= 0, 0)
    return _in_place(input, compute) if inplace else compute(input)


def relu_(input):
    """relu written into `input`."""
    _needs_tensor(input, "relu_", "input")
    return relu(input, True)


def threshold(input, threshold, value, inplace=False):
    """`input` where it is above `threshold`, `value` elsewhere."""
    _needs_tensor(input, "threshold", "input")
    if input.dtype == torch.bool:
        raise NotImplementedError("\"threshold_cpu\" not implemented for 'Bool'")
    if not _is_float(input):
        threshold, value = int(threshold), int(value)
    compute = lambda x: x.masked_fill(x <= threshold, value)
    return _in_place(input, compute) if inplace else compute(input)


def threshold_(input, threshold, value):
    """threshold written into `input`."""
    _needs_tensor(input, "threshold_", "input")
    return globals()["threshold"](input, threshold, value, True)


def hardtanh(input, min_val=-1.0, max_val=1.0, inplace=False):
    """`input` held between `min_val` and `max_val`; the slope at both edges is zero."""
    _needs_tensor(input, "hardtanh", "input")
    if min_val > max_val:
        raise ValueError("min_val cannot be greater than max_val")
    if input.dtype == torch.bool:
        raise NotImplementedError("Bool inputs not supported for hardtanh")
    if not _is_float(input):
        min_val, max_val = int(min_val), int(max_val)
    if min_val > max_val:
        raise ValueError("min_val cannot be greater than max_val")
    compute = lambda x: x.masked_fill(x <= min_val, min_val).masked_fill(x >= max_val, max_val)
    return _in_place(input, compute) if inplace else compute(input)


def hardtanh_(input, min_val=-1.0, max_val=1.0):
    """hardtanh written into `input`."""
    _needs_tensor(input, "hardtanh_", "input")
    return hardtanh(input, min_val, max_val, True)


def relu6(input, inplace=False):
    """`input` held between 0 and 6."""
    _needs_tensor(input, "relu6", "input")
    if input.dtype == torch.bool:
        raise NotImplementedError("Boolean inputs not supported for relu6")
    return hardtanh(input, 0, 6, inplace)


def _scaled_elu(x, below, above, inner, slope_inner=None):
    """above * x for x > 0 and below * (e^(inner x) - 1) for the rest, with the
    slope worked out from `slope_inner` in place of `inner` when it is given."""
    _needs_float(x, "elu_cpu")

    def whole(v):
        low = v.masked_fill(v > 0, 0)
        curved = torch.expm1(low if inner == 1 else low * inner) * below
        if slope_inner is not None and v.requires_grad:
            curved = _with_value(torch.expm1(low * slope_inner) * below, curved.detach())
        return torch.where(v <= 0, curved, v if above == 1 else v * above)

    def single(v, kit):
        if v <= 0:
            return kit.r(kit.expm1(kit.r(v * kit.r(inner))) * kit.r(below))
        return kit.r(v * kit.r(above))
    return _by_blocks(x, whole, single)


def elu(input, alpha=1.0, inplace=False):
    """x above zero, alpha * (e^x - 1) below."""
    _needs_tensor(input, "elu", "input")
    compute = lambda x: _scaled_elu(x, alpha, 1, 1)
    return _in_place(input, compute) if inplace else compute(input)


def elu_(input, alpha=1.0):
    """elu written into `input`."""
    _needs_tensor(input, "elu_", "input")
    return elu(input, alpha, True)


def selu(input, inplace=False):
    """elu with the two constants that keep a deep network's activations at mean 0 and variance 1."""
    _needs_tensor(input, "selu", "input")
    alpha, scale = 1.6732632423543772848170429916717, 1.0507009873554804934193349852946
    compute = lambda x: _scaled_elu(x, alpha * scale, scale, 1)
    return _in_place(input, compute) if inplace else compute(input)


def selu_(input):
    """selu written into `input`."""
    _needs_tensor(input, "selu_", "input")
    return selu(input, True)


def celu(input, alpha=1.0, inplace=False):
    """x above zero, alpha * (e^(x / alpha) - 1) below."""
    _needs_tensor(input, "celu", "input")
    if alpha == 0:
        raise RuntimeError("ZeroDivisionError: alpha cannot be 0 for CELU")
    compute = lambda x: _scaled_elu(x, alpha, 1, 1.0 / alpha, 1.0 / _scalar_kit(torch.float32).r(alpha))
    return _in_place(input, compute) if inplace else compute(input)


def celu_(input, alpha=1.0):
    """celu written into `input`."""
    _needs_tensor(input, "celu_", "input")
    return celu(input, alpha, True)


def leaky_relu(input, negative_slope=0.01, inplace=False):
    """x above zero, negative_slope * x below."""
    _needs_tensor(input, "leaky_relu", "input")
    _needs_float(input, "leaky_relu_cpu")
    compute = lambda x: torch.where(x > 0, x, x * negative_slope)
    return _in_place(input, compute) if inplace else compute(input)


def leaky_relu_(input, negative_slope=0.01):
    """leaky_relu written into `input`."""
    _needs_tensor(input, "leaky_relu_", "input")
    return leaky_relu(input, negative_slope, True)


def prelu(input, weight):
    """leaky_relu with a learned slope, one for all or one for each channel."""
    _needs_tensor(input, "prelu", "input")
    if input.dtype != weight.dtype:
        raise RuntimeError(f"prelu: Type promoting not supported. Got {input.dtype} and {weight.dtype}")
    if weight.numel() != 1:
        if input.dim() == 0:
            raise RuntimeError("Not allow zero-dim input tensor.")
        channels = input.shape[1] if input.dim() >= 2 else 1
        if channels != weight.numel():
            raise RuntimeError(f"Mismatch of parameter numbers and input channel size. Found parameter numbers = "
                               f"{weight.numel()} and channel size = {channels}.")
    if weight.dim() > 1:
        raise RuntimeError(f"prelu: Expected `weight` to be a scalar or 1D tensor, but got: ndim = {weight.dim()}")
    _needs_float(input, "prelu_cpu")
    if input.dim() >= 2:
        weight = weight.reshape([1, -1] + [1] * (input.dim() - 2))
    elif input.dim() == 0:
        weight = weight.reshape(())
    return torch.where(input > 0, input, weight * input)


def rrelu(input, lower=1.0 / 8, upper=1.0 / 3, training=False, inplace=False):
    """leaky_relu whose slope is drawn between `lower` and `upper` for each
    negative number in training, and is their middle otherwise."""
    _needs_tensor(input, "rrelu", "input")
    if lower > upper:
        raise RuntimeError("Lower bound should be less than or equal to the upper bound")
    _needs_float(input, "rrelu_with_noise_out_cpu")
    if not training:
        return leaky_relu(input, (lower + upper) / 2, inplace)
    if input.dtype in _HALVES:
        raise NotImplementedError(f"\"rrelu_with_noise_out_cpu\" not implemented for '{_type_name(input)}'")
    below = input.detach() <= 0
    slope = torch.ones_like(input.detach())
    kind = torch.float32 if input.dtype == torch.float32 else torch.float64
    low, high = (_scalar_kit(kind).r(v) for v in (lower, upper))
    drawn = torch.rand(int(below.sum()), dtype=torch.float64)
    slope[below] = _fused(drawn, high - low, torch.full_like(drawn, low)).to(input.dtype)
    compute = lambda x: x * slope
    return _in_place(input, compute) if inplace else compute(input)


def rrelu_(input, lower=1.0 / 8, upper=1.0 / 3, training=False):
    """rrelu written into `input`."""
    _needs_tensor(input, "rrelu_", "input")
    return rrelu(input, lower, upper, training, True)


def glu(input, dim=-1):
    """The first half of `input` along `dim`, times the sigmoid of the second half."""
    if input.dim() == 0:
        raise RuntimeError("glu does not support scalars because halving size must be even")
    dim = _axis(dim, input.dim())
    size = input.shape[dim]
    if size % 2:
        raise RuntimeError(f"Halving dimension must be even, but dimension {dim} is size {size}")
    _needs_float(input, "glu_cpu")
    return input.narrow(dim, 0, size // 2) * input.narrow(dim, size // 2, size // 2).sigmoid()


def gelu(input, *, approximate="none"):
    """x times the chance that a standard normal number is below x; `approximate="tanh"` uses the tanh formula."""
    _needs_tensor(input, "gelu", "input")
    if approximate not in ("none", "tanh"):
        raise RuntimeError("approximate argument must be either none or tanh.")
    _needs_float(input, "GeluKernelImpl")
    if approximate == "none":
        root = _math.sqrt(0.5)
        return _by_blocks(
            input, lambda x: x * (0.5 * (1 + torch.erf(x * root))),
            lambda v, kit: kit.r(v * kit.r(0.5 * kit.r(1 + kit.erf(kit.r(v * kit.r(root)))))), eager=True)
    outer, cubic = _math.sqrt(2 / _math.pi), 0.044715

    def single(v, kit):
        cube = kit.r(kit.r(v * v) * v)
        inside = kit.r(kit.r(outer) * kit.fma(kit.r(cubic), cube, v))
        return kit.r(kit.r(0.5 * v) * kit.r(1 + kit.tanh(inside)))
    return _by_blocks(input, lambda x: 0.5 * x * (1 + torch.tanh(outer * (x + cubic * (x * x * x)))), single, eager=True)


def silu(input, inplace=False):
    """x times its sigmoid."""
    _needs_tensor(input, "silu", "input")
    _needs_float(input, "silu_cpu")
    compute = lambda x: _by_blocks(
        x, lambda v: _with_value(v * v.sigmoid() if v.requires_grad else v, v.detach() / (1 + torch.exp(-v.detach()))),
        lambda v, kit: kit.r(v / kit.r(1 + kit.exp(-v))))
    return _in_place(input, compute) if inplace else compute(input)


def mish(input, inplace=False):
    """x times tanh(softplus(x))."""
    _needs_tensor(input, "mish", "input")
    _needs_float(input, "mish_cpu")

    def whole(v):
        large = v > 30                                      # where log(1 + e^x) is x and e^x would overflow
        return v * torch.tanh(torch.where(large, v, torch.log1p(torch.exp(v.masked_fill(large, 0)))))
    compute = lambda x: _by_blocks(x, whole, lambda v, kit: kit.r(v * kit.tanh(kit.log1p(kit.exp(v)))))
    return _in_place(input, compute) if inplace else compute(input)


def softplus(input, beta=1, threshold=20):
    """log(1 + e^(beta x)) / beta, and x itself where beta * x is above `threshold`."""
    _needs_tensor(input, "softplus", "input")
    _needs_float(input, "softplus_cpu")

    def whole(x):
        scaled = x * beta
        linear_part = scaled > threshold
        curved = torch.log1p(torch.exp(scaled.masked_fill(linear_part, 0))) / beta
        return torch.where(linear_part, x, curved)

    def single(v, kit):
        scaled = kit.r(v * kit.r(beta))
        return v if scaled > threshold else kit.r(kit.log1p(kit.exp(scaled)) / kit.r(beta))
    return _by_blocks(input, whole, single)


def logsigmoid(input):
    """log(sigmoid(x)), without overflow."""
    _needs_tensor(input, "logsigmoid", "input")
    _needs_float(input, "log_sigmoid_cpu")
    if input.dtype in _HALVES:
        return logsigmoid(input.float()).to(input.dtype)
    size = torch.where(input < 0, input, -input)            # -|x|, with the slope of -x at zero
    return input.masked_fill(input >= 0, 0) - torch.log1p(torch.exp(size))


def sigmoid(input):
    """1 / (1 + e^-x)."""
    return input.sigmoid()


def tanh(input):
    """The hyperbolic tangent."""
    return input.tanh()


def _sixth(x):
    """x / 6, with the float32 sixth that PyTorch's slope uses even for float64."""
    return _with_value(x * 0.1666666716337204, x.detach() / 6)


def hardsigmoid(input, inplace=False):
    """x / 6 + 1 / 2 held between 0 and 1; the slope at both edges is zero."""
    _needs_tensor(input, "hardsigmoid", "input")
    _needs_float(input, "hardsigmoid_cpu")
    if input.dtype in _HALVES:
        compute = lambda x: hardsigmoid(x.float()).to(x.dtype)
    else:
        compute = lambda x: _sixth(hardtanh(x + 3, 0, 6))
    return _in_place(input, compute) if inplace else compute(input)


def hardswish(input, inplace=False):
    """x times hardsigmoid(x)."""
    _needs_tensor(input, "hardswish", "input")
    _needs_float(input, "hardswish_cpu")
    if input.dtype in _HALVES:
        compute = lambda x: hardswish(x.float()).to(x.dtype)
    else:
        compute = lambda x: x * hardtanh(x + 3, 0, 6) / 6
    return _in_place(input, compute) if inplace else compute(input)


def hardshrink(input, lambd=0.5):
    """`input` with everything from -lambd to lambd replaced by zero."""
    _needs_tensor(input, "hardshrink", "input")
    _needs_float(input, "hardshrink_cpu")
    return input.masked_fill((input >= -lambd) & (input <= lambd), 0)


def softshrink(input, lambd=0.5):
    """`input` moved towards zero by `lambd`, and zero where it would cross."""
    _needs_tensor(input, "softshrink", "input")
    if not lambd >= 0:
        raise RuntimeError(f"lambda must be greater or equal to 0, but found to be {lambd}.")
    _needs_float(input, "softshrink_check")

    def whole(x):
        return torch.where(x > lambd, x - lambd, torch.where(x < -lambd, x + lambd, (x * 0).abs()))

    def single(v, kit):
        edge = kit.r(lambd)
        return kit.r(v - edge) if v > edge else kit.r(v + edge) if v < -edge else v * 0.0
    return whole(input) if input.dtype in _HALVES else _by_blocks(input, whole, single)


def tanhshrink(input):
    """x - tanh(x)."""
    return input - input.tanh()


def softsign(input):
    """x / (|x| + 1)."""
    return input / (input.abs() + 1)


def _implicit_dim(name, ndim, stacklevel):
    _warnings.warn(f"Implicit dimension choice for {name} has been deprecated. "
                   "Change the call to include dim=X as an argument.", stacklevel=stacklevel)
    return 0 if ndim in (0, 1, 3) else 1


def _exp_in_columns(x, rows, size, columns, shares):
    """e^x for `x` of shape (rows, size, columns), where each run of columns in
    `shares` (one list of (row, begin, end)) ends in numbers done by the C library."""
    out = torch.exp(x)
    lanes = 4 if x.dtype == torch.float32 else 2
    left = [(row, k) for row, begin, end in shares for k in range(end - (end - begin) % lanes, end)]
    if not left:
        return out
    kit = _scalar_kit(x.dtype)
    row, column = (torch.tensor(part) for part in zip(*left))
    answers = [[kit.exp(v) for v in line] for line in x.detach()[row, :, column].tolist()]
    out = out.clone()
    with torch.no_grad():
        out[row, :, column] = torch.tensor(answers, dtype=x.dtype)
    return out


def _softmax_parts(x, dim, log):
    """(x less its largest, e to that, the total of those) along `dim`."""
    top = x.detach().amax(dim, keepdim=True)
    lowered = x - top
    if dim == x.dim() - 1:
        powers = torch.exp(lowered)
        return lowered, powers, _lane_total(powers)
    rows, size, columns = _numel(x.shape[:dim]), x.shape[dim], _numel(x.shape[dim + 1:])
    if log:
        shares = [(row, 0, columns) for row in range(rows)]
    else:
        shares = []
        for begin, end in _pieces(rows * columns, 1):
            while begin < end:
                row, first = divmod(begin, columns)
                last = min(columns, first + end - begin)
                shares.append((row, first, last))
                begin += last - first
    powers = _exp_in_columns(lowered.reshape(rows, size, columns), rows, size, columns, shares)
    total = _running_total(powers.transpose(1, 2)).unsqueeze(1)
    shape = list(x.shape)
    shape[dim] = 1
    return lowered, powers.reshape(x.shape), total.reshape(shape)


def _softmax(input, dim, dtype, log):
    x = input if dtype is None else input.to(dtype)
    _needs_float(x, "log_softmax_lastdim_kernel_impl" if log else "softmax_lastdim_kernel_impl")
    dim = _axis(dim, x.dim())
    if x.dtype in _HALVES:
        return _softmax(x.float(), dim, None, log).to(x.dtype)
    if x.dim() == 0:
        return _softmax(x.reshape(1), 0, None, log).reshape(())
    if x.numel() == 0:
        return x.clone()
    lowered, powers, total = _softmax_parts(x, dim, log)
    if log:
        return lowered - torch.log(total)
    return powers * (1 / total) if dim == x.dim() - 1 else powers / total


def softmax(input, dim=None, _stacklevel=3, dtype=None):
    """e^x along `dim`, divided by its total there."""
    if dim is None:
        dim = _implicit_dim("softmax", input.dim(), _stacklevel)
    return _softmax(input, dim, dtype, False)


def softmin(input, dim=None, _stacklevel=3, dtype=None):
    """softmax of -x."""
    if dim is None:
        dim = _implicit_dim("softmin", input.dim(), _stacklevel)
    return _softmax(-input, dim, dtype, False)


def log_softmax(input, dim=None, _stacklevel=3, dtype=None):
    """The logarithm of softmax, without overflow."""
    if dim is None:
        dim = _implicit_dim("log_softmax", input.dim(), _stacklevel)
    return _softmax(input, dim, dtype, True)


def _exponential_like(x):
    """Exponentially distributed numbers with the shape and dtype of `x`."""
    uniform = torch.rand(x.shape, dtype=torch.float64)
    if x.dtype != torch.float64:
        return (-torch.log1p(-uniform)).to(x.dtype)
    kit = _scalar_kit(torch.float64)
    return torch.tensor([-kit.log1p(-u) for u in uniform.reshape(-1).tolist()], dtype=torch.float64).reshape(x.shape)


def gumbel_softmax(logits, tau=1, hard=False, eps=1e-10, dim=-1):
    """A draw from the softmax of `logits`, smooth, or one-hot with the smooth draw's gradient when `hard`."""
    _needs_tensor(logits, "gumbel_softmax", "logits")
    if eps != 1e-10:
        _warnings.warn("`eps` parameter is deprecated and has no effect.", stacklevel=2)
    _needs_float(logits, "exponential")
    noise = -_exponential_like(logits).log()
    soft = softmax((logits + noise) / tau, dim)
    if not hard:
        return soft
    index = soft.max(dim, keepdim=True)[1]
    chosen = torch.zeros_like(logits.detach()).scatter(_axis(dim, logits.dim()), index, 1.0)
    return chosen - soft.detach() + soft


# --------------------------------------------------------- linear maps and lookups

def linear(input, weight, bias=None):
    """input @ weight.T, plus `bias`."""
    _needs_tensor(input, "linear", "input")
    if weight.dim() not in (1, 2):
        raise RuntimeError(f"linear: weight must be 1-D or 2-D, got {weight.dim()}-D")
    if input.dtype != weight.dtype:
        raise RuntimeError(f"expected m1 and m2 to have the same dtype, but got: {input.dtype} != {weight.dtype}")
    out = torch.matmul(input, weight.t())
    return out if bias is None else out + bias


def bilinear(input1, input2, weight, bias=None):
    """For each output o, input1 @ weight[o] @ input2, plus `bias`."""
    _needs_tensor(input1, "bilinear", "input1")
    if input1.dim() != input2.dim():
        raise RuntimeError(f"bilinear(): input dimensions do not match: got {input1.dim()} and {input2.dim()}")
    if input1.shape[:-1] != input2.shape[:-1]:
        raise RuntimeError("bilinear(): input batch dimensions do not match")
    if input1.shape[-1] != weight.shape[1] or input2.shape[-1] != weight.shape[2]:
        raise RuntimeError("bilinear(): input sizes do not match the weight")
    if bias is not None and bias.shape[0] != weight.shape[0]:
        raise RuntimeError("bilinear(): bias size does not match weight size")
    first, second = input1.reshape(-1, input1.shape[-1]), input2.reshape(-1, input2.shape[-1])
    out = torch.einsum("ni,oij,nj->no", first, weight, second).reshape(*input1.shape[:-1], weight.shape[0])
    return out if bias is None else out + bias


def _whole_index(index, what):
    if index.dtype not in (torch.int64, torch.int32):
        raise RuntimeError(f"Expected tensor for argument #1 'indices' to have one of the following scalar types: "
                           f"Long, Int; but got {_type_name(index)} instead (while checking arguments for {what})")


def _renorm_rows(weight, index, max_norm, norm_type):
    """Shrinks, in place, the rows of `weight` named in `index` that are longer than `max_norm`."""
    with torch.no_grad():
        table = weight.data
        for row in torch.unique(index.reshape(-1)).tolist():
            norm = table[row].norm(norm_type).item()
            if norm > max_norm:
                table[row] = table[row] * (max_norm / (norm + 1e-7))


def _look_up(weight, index, frozen, by_frequency):
    """The rows of `weight` named by the 1-D `index`; row `frozen` gets no gradient,
    and `by_frequency` divides each row's gradient by how often it was asked for."""
    if index.numel() and not (0 <= int(index.min()) and int(index.max()) < weight.shape[0]):
        raise IndexError("index out of range in self")
    rows = weight.index_select(0, index)
    if not rows.requires_grad:
        return rows
    path = rows
    if by_frequency:
        counts = torch.zeros(weight.shape[0], dtype=torch.int64).index_add(0, index.long(), torch.ones_like(index.long()))
        path = rows * (1.0 / counts[index.long()].to(weight.dtype)).reshape([-1] + [1] * (weight.dim() - 1))
    if frozen is not None:
        path = torch.where((index == frozen).reshape([-1] + [1] * (weight.dim() - 1)), path.detach(), path)
    return rows if path is rows else _with_value(path, rows.detach())


def embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False):
    """The rows of `weight` named by `input`. The gradient is dense whatever `sparse` says."""
    _needs_tensor(input, "embedding", "input")
    if padding_idx is not None:
        if not -weight.shape[0] <= padding_idx < weight.shape[0]:
            raise AssertionError("Padding_idx must be within num_embeddings")
        padding_idx %= weight.shape[0]
    if weight.dim() != 2:
        raise RuntimeError("'weight' must be 2-D")
    _whole_index(input, "embedding")
    if max_norm is not None:
        _renorm_rows(weight, input, max_norm, norm_type)
    rows = _look_up(weight, input.reshape(-1), padding_idx, scale_grad_by_freq)
    return rows.reshape(*input.shape, weight.shape[1])


def embedding_bag(input, weight, offsets=None, max_norm=None, norm_type=2, scale_grad_by_freq=False, mode="mean",
                  sparse=False, per_sample_weights=None, include_last_offset=False, padding_idx=None):
    """The sum, mean or largest of the rows of `weight` named by each bag of `input`."""
    if weight.dtype == torch.int64 and _is_float(input):
        _warnings.warn("Argument order of nn.functional.embedding_bag was changed. Usage `embedding_bag(weight, input, "
                       "...)` is deprecated, and should now be `embedding_bag(input, weight, ...)`.", stacklevel=2)
        weight, input = input, weight
    if per_sample_weights is not None and input.shape != per_sample_weights.shape:
        raise ValueError(f"embedding_bag: If per_sample_weights ({per_sample_weights.shape}) is not None, "
                         f"then it must have the same shape as the input ({input.shape})")
    if weight.dim() != 2:
        raise ValueError(f"weight has to be a 2D Tensor, but got Tensor of dimension {weight.dim()}")
    if input.dim() == 2:
        if offsets is not None:
            raise ValueError("if input is 2D, then offsets has to be None, as input is treated is a mini-batch of "
                             f"fixed length sequences. However, found offsets of type {type(offsets)}")
        starts = [row * input.shape[1] for row in range(input.shape[0])]
        include_last_offset = False
        input = input.reshape(-1)
        if per_sample_weights is not None:
            per_sample_weights = per_sample_weights.reshape(-1)
    elif input.dim() == 1:
        if offsets is None:
            raise ValueError("offsets has to be a 1D Tensor but got None")
        if offsets.dim() != 1:
            raise ValueError("offsets has to be a 1D Tensor")
        _whole_index(offsets, "embedding_bag")
        starts = offsets.tolist()
        if starts and starts[0] != 0:
            raise RuntimeError("offsets[0] has to be 0, i.e., the first sequence in the mini-batch has to start from "
                               f"position 0. However, got {starts[0]}")
        if starts and starts[-1] > input.numel():
            raise RuntimeError(f"offsets[-1] can not be greater than input's length({input.numel()})"
                               f" but got offsets[-1] of {starts[-1]}")
    else:
        raise ValueError(f"input has to be 1D or 2D Tensor, but got Tensor of dimension {input.dim()}")
    if mode not in ("sum", "mean", "max"):
        raise ValueError("mode has to be one of sum, mean or max")
    if mode == "max" and scale_grad_by_freq:
        raise ValueError("max mode does not support scaling the gradient by the frequency")
    if mode == "max" and sparse:
        raise ValueError("max mode does not support sparse weights")
    _whole_index(input, "embedding_bag")
    if max_norm is not None:
        _renorm_rows(weight, input, max_norm, norm_type)
    if per_sample_weights is not None and mode != "sum":
        raise NotImplementedError("embedding_bag: per_sample_weights was not None. per_sample_weights is only "
                                  f"supported for mode='sum' (got mode='{mode}').")
    if padding_idx is not None:
        if not -weight.shape[0] <= padding_idx < weight.shape[0]:
            raise RuntimeError(f"padding_idx must be within the number of embeddings, {weight.shape[0]}")
        padding_idx %= weight.shape[0]

    ends = starts[1:] + ([] if include_last_offset else [input.numel()])
    if include_last_offset:
        starts = starts[:-1]
    named = input.tolist()
    bags = [[k for k in range(begin, end) if named[k] != padding_idx] for begin, end in zip(starts, ends)]
    if named and not 0 <= min(named) <= max(named) < weight.shape[0]:
        raise RuntimeError(f"embedding_bag: expected every index to be within 0 and {weight.shape[0] - 1}")
    rows = _look_up(weight, input, padding_idx, scale_grad_by_freq)
    if per_sample_weights is not None:
        rows = rows * per_sample_weights.unsqueeze(1)
    out = torch.zeros(len(bags), weight.shape[1], dtype=weight.dtype)
    longest = max((len(bag) for bag in bags), default=0)
    if longest == 0:
        return out + 0 * weight.sum() if weight.requires_grad else out
    if mode == "max":
        filled = torch.tensor([bool(bag) for bag in bags]).unsqueeze(1)
        table = rows[torch.tensor([bag + (bag[:1] or [0]) * (longest - len(bag)) for bag in bags])]
        return torch.where(filled, table.max(1)[0], out)
    order = [k for bag in bags for k in bag]
    owner = [number for number, bag in enumerate(bags) for _ in bag]
    out = out.index_add(0, torch.tensor(owner), rows[torch.tensor(order)])
    if mode == "mean":
        out = out / torch.tensor([max(len(bag), 1) for bag in bags], dtype=weight.dtype).unsqueeze(1)
    return out


def one_hot(tensor, num_classes=-1):
    """A 1 at each class number and 0 elsewhere, in a new last dimension."""
    _needs_tensor(tensor, "one_hot", "tensor")
    if tensor.dtype != torch.int64:
        raise RuntimeError("one_hot is only applicable to index tensor of type LongTensor.")
    if tensor.numel() == 0:
        if num_classes <= 0:
            raise RuntimeError("Can not infer total number of classes from empty tensor.")
        return torch.zeros(*tensor.shape, num_classes, dtype=torch.int64)
    if int(tensor.min()) < 0:
        raise RuntimeError("Class values must be non-negative.")
    if num_classes == -1:
        num_classes = int(tensor.max()) + 1
    elif num_classes < 1:
        raise RuntimeError("num_classes should be positive")
    elif num_classes <= int(tensor.max()):
        raise RuntimeError("Class values must be smaller than num_classes.")
    return torch.zeros(*tensor.shape, num_classes, dtype=torch.int64).scatter(-1, tensor.unsqueeze(-1), 1)


# ----------------------------------------------------------------------- dropout

def _check_p(p):
    if p < 0.0 or p > 1.0:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")


def _drop(input, p, training, inplace, by_channel=False, keep_statistics=False):
    """The four dropouts: single numbers or whole channels, to zero or (alpha) to selu's floor."""
    _check_p(p)
    if not training or p == 0 or input.numel() == 0:
        return input
    if p == 1:
        return input.mul_(0.0) if inplace else input * torch.zeros((), dtype=input.dtype)
    if by_channel and input.dim() < 2:
        raise RuntimeError("Feature dropout requires at least 2 dimensions in the input")
    _needs_float(input, "dropout")
    if not by_channel and not keep_statistics and hasattr(torch, "_keep"):      # (drawn natively, where there are party's tensors)
        noise = torch._keep(input, p)
        if noise is not None:
            return input.mul_(noise) if inplace else input * noise
    if by_channel:
        noise = torch.empty(list(input.shape[:2]) + [1] * (input.dim() - 2), dtype=input.dtype)
    else:
        noise = torch.empty_like(input)                     # laid out in memory as the input is, and filled in that order
    noise.bernoulli_(1 - p)
    if not keep_statistics:
        noise = noise / (1 - p)
        return input.mul_(noise) if inplace else input * noise
    floor = 1.7580993408473766
    scale = 1.0 / _math.sqrt((floor * floor * p + 1) * (1 - p))
    shift = (noise - 1) * (floor * scale) + floor * scale * p
    noise = noise * scale
    return input.mul_(noise).add_(shift) if inplace else input * noise + shift


def dropout(input, p=0.5, training=True, inplace=False):
    """`input` with each number zeroed with probability `p` and the rest divided by 1 - p."""
    _needs_tensor(input, "dropout", "input")
    return _drop(input, p, training, inplace)


def alpha_dropout(input, p=0.5, training=False, inplace=False):
    """Dropout to selu's floor, keeping mean and variance."""
    _needs_tensor(input, "alpha_dropout", "input")
    return _drop(input, p, training, inplace, keep_statistics=True)


def feature_alpha_dropout(input, p=0.5, training=False, inplace=False):
    """alpha_dropout of whole channels."""
    _needs_tensor(input, "feature_alpha_dropout", "input")
    return _drop(input, p, training, inplace, by_channel=True, keep_statistics=True)


def _drop_channels(input, p, training, inplace, batched):
    if batched:
        return _drop(input, p, training, inplace, by_channel=True)
    if inplace:
        _drop(input.unsqueeze(0), p, training, True, by_channel=True)
        return input
    return _drop(input.unsqueeze(0), p, training, False, by_channel=True).squeeze(0)


def dropout1d(input, p=0.5, training=True, inplace=False):
    """Dropout of whole channels of (N, C, L) or (C, L)."""
    _check_p(p)
    if input.dim() not in (2, 3):
        raise RuntimeError(f"dropout1d: Expected 2D or 3D input, but received a {input.dim()}D input.")
    return _drop_channels(input, p, training, inplace, input.dim() == 3)


def dropout2d(input, p=0.5, training=True, inplace=False):
    """Dropout of whole channels of (N, C, H, W); a 3-D input is read as (N, C, L)."""
    _check_p(p)
    if input.dim() not in (3, 4):
        _warnings.warn(f"dropout2d: Received a {input.dim()}-D input to dropout2d, which is deprecated and will result "
                       "in an error in a future release.", stacklevel=2)
    if input.dim() == 3:
        _warnings.warn("dropout2d: Received a 3D input to dropout2d and assuming that channel-wise 1D dropout behavior "
                       "is desired - input is interpreted as shape (N, C, L), where C is the channel dim.", stacklevel=2)
    return _drop_channels(input, p, training, inplace, True)


def dropout3d(input, p=0.5, training=True, inplace=False):
    """Dropout of whole channels of (N, C, D, H, W) or (C, D, H, W)."""
    _check_p(p)
    if input.dim() not in (4, 5):
        _warnings.warn(f"dropout3d: Received a {input.dim()}-D input to dropout3d, which is deprecated and will result "
                       "in an error in a future release.", stacklevel=2)
    return _drop_channels(input, p, training, inplace, input.dim() == 5)


# ----------------------------------------------------------------- normalisation

def _merge_moments(into, other, fused):
    """Two (count, mean, squares) triples as one; the scalar form is the `fused` one, with one step more in one rounding."""
    count, mean, squares = into
    more, other_mean, other_squares = other
    total = count + more
    if total == 0:
        return into
    share = torch.tensor(more / total, dtype=mean.dtype)
    size = torch.tensor(float(count), dtype=mean.dtype)
    gap = other_mean - mean
    if fused:
        return total, _fused(gap, share, mean), squares + _fused(gap * gap * share, size, other_squares)
    return total, mean + share * gap, _fused(gap, gap * share * size, squares + other_squares)


def _row_moments(x):
    """The mean and the mean square distance from it along the last dimension, by
    the running update PyTorch's layer and group norm use: lanes of a vector, in
    chunks of 16 vectors merged pairwise, then the lanes."""
    size = x.shape[-1]
    mean = x.mean(-1)
    variance = ((x - mean.unsqueeze(-1)) ** 2).mean(-1)
    with torch.no_grad():
        values = x.detach()
        lanes = 4 if x.dtype == torch.float32 else 2
        vectors = size // lanes
        nothing = torch.zeros(*x.shape[:-1], lanes, dtype=x.dtype)
        levels = [(0, nothing, nothing) for _ in range(max(vectors // 16, 1).bit_length() + 1)]
        for begin in range(0, vectors, 16):
            count = min(16, vectors - begin)
            center = squares = nothing
            for k in range(count):
                v = values[..., (begin + k) * lanes:(begin + k + 1) * lanes]
                gap = v - center
                center = _fused(gap, torch.tensor(1.0 / (k + 1), dtype=x.dtype), center)
                squares = _fused(gap, v - center, squares)
            levels[0] = _merge_moments(levels[0], (count, center, squares), False)
            carry, level = begin // 16 + 1, 1
            while carry % 2 == 0 and level < len(levels):
                levels[level] = _merge_moments(levels[level], levels[level - 1], False)
                levels[level - 1] = (0, nothing, nothing)
                carry, level = carry // 2, level + 1
        merged = levels[0]
        for later in levels[1:]:
            merged = _merge_moments(merged, later, False)
        total = (0, nothing[..., 0], nothing[..., 0])
        for k in range(vectors * lanes, size):
            seen, center, squares = total
            gap = values[..., k] - center
            center = center + gap / (seen + 1)
            total = (seen + 1, center, _fused(gap, values[..., k] - center, squares))
        if vectors:
            count, center, squares = merged
            for k in range(lanes):
                total = _merge_moments(total, (count, center[..., k], squares[..., k]), True)
    return _with_value(mean, total[1]), _with_value(variance, total[2] / size)


def _norm_shape(input, normalized_shape, weight, bias, name):
    shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    if not shape:
        raise RuntimeError(f"Expected normalized_shape to be at least 1-dimensional, i.e., containing at least one "
                           f"element, but got normalized_shape = {list(shape)}")
    for what, tensor in (("weight", weight), ("bias", bias)):
        if tensor is not None and tuple(tensor.shape) != shape:
            raise RuntimeError(f"Expected {what} to be of same shape as normalized_shape, but got {what} of shape "
                               f"{list(tensor.shape)} and normalized_shape = {list(shape)}")
    if input.dim() < len(shape) or tuple(input.shape[input.dim() - len(shape):]) != shape:
        raise RuntimeError(f"Given normalized_shape={list(shape)}, expected input with shape "
                           f"[*, {', '.join(map(str, shape))}], but got input of size{list(input.shape)}")
    _needs_float(input, name)
    return shape


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    """`input` with mean 0 and variance 1 over its last dimensions, then times `weight` plus `bias`."""
    _needs_tensor(input, "layer_norm", "input")
    shape = _norm_shape(input, normalized_shape, weight, bias, "LayerNormKernelImpl")
    if input.dtype in _HALVES:
        return layer_norm(input.float(), shape, None if weight is None else weight.float(),
                          None if bias is None else bias.float(), eps).to(input.dtype)
    if input.numel() == 0:
        out = input.clone()
    else:
        rows = input.reshape(-1, _numel(shape))
        mean, variance = _row_moments(rows)
        out = ((rows - mean.unsqueeze(1)) * (1 / torch.sqrt(variance + eps)).unsqueeze(1)).reshape(input.shape)
    if weight is None:
        return out if bias is None else out + bias
    return out * weight + (0 if bias is None else bias)


def rms_norm(input, normalized_shape, weight=None, eps=None):
    """`input` divided by its root mean square over its last dimensions, then times `weight`."""
    _needs_tensor(input, "rms_norm", "input")
    shape = _norm_shape(input, normalized_shape, weight, None, "rms_norm")
    x = input.float() if input.dtype in _HALVES else input
    if eps is None:
        eps = torch.finfo(x.dtype).eps
    over = tuple(range(input.dim() - len(shape), input.dim()))
    out = (x * torch.rsqrt(x.pow(2).mean(over, keepdim=True) + eps)).to(input.dtype)
    return out if weight is None else out * weight


def _refuse_single(sizes, what, shape):
    if _numel(sizes) == 1:
        raise ValueError(f"Expected more than 1 {what} when training, got input size {list(shape)}")


def _sample_total(x):
    """The sum of each column of the 2-D `x`, whose rows are samples: by one
    thread from first to last, or, for more rows than threads, by all of them
    and then together in double precision."""
    by_column = x.transpose(0, 1)
    if x.shape[0] <= _threads():
        return _running_total(by_column).double()
    return sum(_running_total(by_column[:, begin:end]).double() for begin, end in _pieces(x.shape[0], 1))


def _batch_stats(input):
    """(mean, sum of squared distances from it, how many numbers) for each channel, as batch_norm adds them up."""
    channels = input.shape[1]
    rows = input.transpose(0, 1).reshape(channels, -1)
    count = rows.shape[1]
    in_order = input.dtype == torch.float64 and count <= _SHORT_WINDOW

    def add(values, times=None):
        if input.dim() == 2:
            return _sample_total((values if times is None else values * times).transpose(0, 1))
        if in_order:
            return _running_total(values, times)
        return (values if times is None else values * times).double().sum(1)
    with torch.no_grad():
        exact = (add(rows.detach()) / count).to(input.dtype)
    mean = _with_value(rows.mean(1), exact)
    gaps = rows - mean.unsqueeze(1)
    with torch.no_grad():
        exact = add(gaps.detach(), gaps.detach()).to(input.dtype)
    return mean, _with_value((gaps * gaps).sum(1), exact), count


def batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5):
    """`input` with mean 0 and variance 1 in each channel, measured on the batch
    in training (which also moves the running statistics) and read from the
    running statistics otherwise; then times `weight` plus `bias`."""
    _needs_tensor(input, "batch_norm", "input")
    if training:
        _refuse_single([input.shape[0]] + list(input.shape[2:]), "value per channel", input.shape)
        if eps <= 0.0:
            raise ValueError(f"batch_norm eps must be positive during training, but got {eps}")
    elif eps < 0.0:
        raise ValueError(f"batch_norm eps must be non-negative, but got {eps}")
    return _batch_norm(input, running_mean, running_var, weight, bias, training, momentum, eps)


def _batch_norm(input, running_mean, running_var, weight, bias, training, momentum, eps):
    channels = input.shape[1]
    if not training and (running_mean is None or running_var is None):
        raise RuntimeError("Expected running_mean and running_var to be defined when training=False")
    for name, tensor in (("running_mean", running_mean), ("running_var", running_var), ("weight", weight), ("bias", bias)):
        if tensor is not None and tensor.numel() != channels:
            raise RuntimeError(f"{name} should contain {channels} elements not {tensor.numel()}")
    _needs_float(input, "batch_norm")
    if input.numel() == 0:
        return input.clone()
    if training:
        mean, squares, count = _batch_stats(input)
        scale = (1 / torch.sqrt((squares / count).double() + eps)).to(input.dtype)
        with torch.no_grad():
            for kept, seen in ((running_mean, mean), (running_var, squares / (count - 1))):
                if kept is not None:
                    seen = seen.detach().to(kept.dtype)
                    kept.copy_(_fused(torch.full_like(seen, momentum), seen, (1 - momentum) * kept))
    else:
        mean, scale = running_mean, 1 / torch.sqrt(running_var + eps)
    if weight is not None:
        scale = scale * weight
    shift = -mean * scale if bias is None else _fused(-mean, scale, bias)
    across = [1, channels] + [1] * (input.dim() - 2)
    return input * scale.reshape(across) + shift.reshape(across)


def instance_norm(input, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True,
                  momentum=0.1, eps=1e-5):
    """batch_norm with each sample's channels measured on their own."""
    if use_input_stats:
        _refuse_single(input.shape[2:], "spatial element", input.shape)
    elif running_mean is None or running_var is None:
        raise RuntimeError("Expected running_mean and running_var to be defined when use_input_stats is false")
    batch, channels = input.shape[:2]
    each = lambda t: None if t is None else t.repeat(batch)
    means, variances = each(running_mean), each(running_var)
    out = _batch_norm(input.reshape(1, batch * channels, *input.shape[2:]), means, variances, each(weight), each(bias),
                      use_input_stats, momentum, eps)
    if use_input_stats:
        with torch.no_grad():
            for kept, seen in ((running_mean, means), (running_var, variances)):
                if kept is not None:
                    kept.copy_(seen.reshape(batch, channels).mean(0))
    return out.reshape(input.shape)


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
    """`input` with mean 0 and variance 1 in each group of channels of each sample, then times `weight` plus `bias`."""
    if input.dim() < 2:
        raise RuntimeError(f"Expected at least 2 dimensions for input tensor but received {input.dim()}")
    batch, channels = input.shape[:2]
    if num_groups <= 0:
        raise RuntimeError(f"Expected num groups to be greater than 0, got {num_groups}")
    _refuse_single([batch * channels // num_groups] + list(input.shape[2:]), "value per channel", input.shape)
    if channels % num_groups:
        raise RuntimeError(f"Expected number of channels in input to be divisible by num_groups, "
                           f"but got input of shape {list(input.shape)} and num_groups={num_groups}")
    for name, tensor in (("weight", weight), ("bias", bias)):
        if tensor is not None and (tensor.dim() != 1 or tensor.numel() != channels):
            raise RuntimeError(f"Expected {name} to be a vector of size equal to the number of channels in input, "
                               f"but got {name} of shape {list(tensor.shape)} and input of shape {list(input.shape)}")
    _needs_float(input, "GroupNormKernelImpl")
    if input.numel() == 0:
        return input.clone()
    groups = input.reshape(batch, num_groups, -1)
    mean, variance = _row_moments(groups)
    scale = (1 / torch.sqrt(variance.double() + eps)).to(input.dtype)
    if weight is None and bias is None:
        return ((groups - mean.unsqueeze(2)) * scale.unsqueeze(2)).reshape(input.shape)
    by_channel = lambda t: t.unsqueeze(2).expand(-1, -1, channels // num_groups).reshape(batch, channels)
    mean, scale = by_channel(mean), by_channel(scale)
    if weight is not None:
        scale = scale * weight
    shift = -mean * scale if bias is None else _fused(-mean, scale, bias.expand(batch, channels))
    across = [batch, channels] + [1] * (input.dim() - 2)
    return _fused(input, scale.reshape(across), shift.reshape(across))


def local_response_norm(input, size, alpha=1e-4, beta=0.75, k=1.0):
    """`input` divided by a power of the mean square of the `size` channels around each number."""
    if input.dim() < 3:
        raise ValueError(f"Expected 3D or higher dimensionality input (got {input.dim()} dimensions)")
    if input.numel() == 0:
        return input
    squares = input.mul(input)
    around = (size // 2, (size - 1) // 2)
    if input.dim() == 3:
        squares = avg_pool2d(pad(squares.unsqueeze(1), (0, 0) + around), (size, 1), stride=1).squeeze(1)
    else:
        squares = squares.reshape(input.shape[0], 1, input.shape[1], input.shape[2], -1)
        squares = avg_pool3d(pad(squares, (0, 0, 0, 0) + around), (size, 1, 1), stride=1).squeeze(1)
        squares = squares.reshape(input.shape)
    return input / squares.mul(alpha).add(k).pow(beta)


def normalize(input, p=2.0, dim=1, eps=1e-12, out=None):
    """`input` divided by its p-norm along `dim`, or by `eps` where the norm is smaller."""
    size = input.norm(p, dim, keepdim=True).clamp(min=eps).expand_as(input)
    return input / size if out is None else out.copy_(input / size)


# ------------------------------------------------------------------------ losses

def _how(reduction, size_average=None, reduce=None):
    """The reduction's name, after the two old arguments have had their say."""
    if size_average is not None or reduce is not None:
        average = size_average is None or size_average
        reduction = "none" if reduce is False else "mean" if average else "sum"
        _warnings.warn("size_average and reduce args will be deprecated, please use "
                       f"reduction='{reduction}' instead.", stacklevel=3)
    if reduction == "elementwise_mean":
        _warnings.warn("reduction='elementwise_mean' is deprecated. Please use reduction='mean' instead.", stacklevel=3)
        return "mean"
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"{reduction} is not a valid value for reduction")
    return reduction


def _reduce(loss, how):
    return loss.mean() if how == "mean" else loss.sum() if how == "sum" else loss


def _warn_if_broadcast(input, target, stacklevel=3):
    if target.shape != input.shape:
        _warnings.warn(f"Using a target size ({target.shape}) that is different to the input size ({input.shape}). This "
                       "will likely lead to incorrect results due to broadcasting. Please ensure they have the same size.",
                       stacklevel=stacklevel)


def _weighted_loss(errors, input, weight, how, mean_by_weight):
    if weight.shape != input.shape:
        raise ValueError("Weights and input must have the same size.")
    weighted = errors * weight
    if how == "mean":
        return weighted.sum() / weight.sum() if mean_by_weight else weighted.mean()
    return _reduce(weighted, how)


def mse_loss(input, target, size_average=None, reduce=None, reduction="mean", weight=None):
    """The squared difference."""
    _warn_if_broadcast(input, target)
    how = _how(reduction, size_average, reduce)
    _needs_float(input - target, "mse_cpu")
    squares = (input - target) ** 2
    return _reduce(squares, how) if weight is None else _weighted_loss(squares, input, weight, how, True)


def l1_loss(input, target, size_average=None, reduce=None, reduction="mean", weight=None):
    """The absolute difference."""
    _warn_if_broadcast(input, target)
    how = _how(reduction, size_average, reduce)
    errors = (input - target).abs()
    return _reduce(errors, how) if weight is None else _weighted_loss(errors, input, weight, how, True)


def smooth_l1_loss(input, target, size_average=None, reduce=None, reduction="mean", beta=1.0):
    """Squared below `beta`, straight above it."""
    _warn_if_broadcast(input, target)
    how = _how(reduction, size_average, reduce)
    if beta < 0:
        raise RuntimeError("smooth_l1_loss does not support negative values for beta.")
    size = (input - target).abs()
    if beta == 0:
        return _reduce(size, how)
    return _reduce(torch.where(size < beta, 0.5 * size * size / beta, size - 0.5 * beta), how)


def huber_loss(input, target, reduction="mean", delta=1.0, weight=None):
    """Half the square up to `delta`, straight above it."""
    _warn_if_broadcast(input, target)
    how = _how(reduction)
    if delta <= 0:
        raise RuntimeError("huber_loss does not support non-positive values for delta.")
    size = (input - target).abs()
    errors = torch.where(size <= delta, 0.5 * size * size, delta * (size - 0.5 * delta))
    return _reduce(errors, how) if weight is None else _weighted_loss(errors, input, weight, how, False)


def _cascade_total(x, counted, times=None):
    """The sum of the 1-D `x` through eight levels of partial sums, as nll_loss
    adds: every 16th number (more for long inputs) passes what has gathered up a
    level, every 256th the level above, unless it is not `counted`. With `times`
    it is x * times that is added, in fused steps."""
    total = x.sum() if times is None else (x * times).sum()
    count = x.numel()
    if count < 2:
        return total
    step = 1 << max(4, -(-(count - 1).bit_length() // 8))
    with torch.no_grad():
        nothing = torch.zeros(1, dtype=x.dtype)
        values, places = torch.cat([x.detach(), nothing]), None     # the extra zero fills short runs
        passing = [k for k, ok in zip(range(0, count, step), counted[::step].tolist()) if ok]
        levels = []
        for level in range(7):
            size = values.numel() - 1
            ends = passing if places is None else [at for at, place in enumerate(places) if place % step ** (level + 1) == 0]
            begins = [0] + [end + 1 for end in ends]
            spans = list(zip(begins, [end + 1 for end in ends] + [size]))
            longest = max(end - begin for begin, end in spans)
            index = torch.tensor([begin for begin, _ in spans]).unsqueeze(1) + torch.arange(longest).unsqueeze(0)
            stops = torch.tensor([end for _, end in spans]).unsqueeze(1)
            index = torch.where(index < stops, index, torch.tensor(size))
            by = None if times is None or level else torch.cat([times, nothing])[index]
            gathered = _running_total(values[index], by) if longest else torch.zeros(len(spans), dtype=x.dtype)
            levels.append(gathered[-1])
            places = passing if places is None else [places[end] for end in ends]
            values = torch.cat([gathered[:-1], nothing])
        levels.append(_running_total(values.unsqueeze(0))[0])
        answer = _running_total(torch.stack(levels).unsqueeze(0))[0]
    return _with_value(total, answer)


def _check_classes(target, classes, ignore_index):
    """IndexError when a target that counts names no class."""
    outside = ((target < 0) | (target >= classes)) & (target != ignore_index)
    if bool(outside.any()):
        raise IndexError(f"Target {int(target[outside][0])} is out of bounds.")


def nll_loss(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean"):
    """Minus the score (a log-probability) that each row of `input` gives its target class."""
    _needs_tensor(input, "nll_loss", "input")
    how = _how(reduction, size_average, reduce)
    return _nll(input, target, weight, how, ignore_index)


def _nll(input, target, weight, how, ignore_index):
    if input.dim() < 1:
        raise ValueError(f"Expected 1 or more dimensions (got {input.dim()})")
    rows = _numel(target.shape[:1])
    if input.dim() != 1 and input.shape[0] != rows:
        raise ValueError(f"Expected input batch_size ({input.shape[0]}) to match target batch_size ({rows}).")
    if target.dtype not in (torch.int64, torch.uint8):
        raise RuntimeError(f"expected scalar type Long but found {_type_name(target)}")
    _needs_float(input, "nll_loss_out_frame")
    axis = 0 if input.dim() == 1 else 1
    classes = input.shape[axis]
    if tuple(target.shape) != tuple(input.shape[:axis]) + tuple(input.shape[axis + 1:]):
        raise RuntimeError(f"Expected target size {list(input.shape[:axis] + input.shape[axis + 1:])}, "
                           f"got {list(target.shape)}")
    if weight is not None and (weight.dim() != 1 or weight.numel() != classes):
        raise RuntimeError(f"weight tensor should be defined either for all {classes} classes or no classes but got "
                           f"weight tensor of shape: {list(weight.shape)}")
    target = target.long()
    _check_classes(target, classes, ignore_index)
    ignored = target == ignore_index
    safe = target.masked_fill(ignored, 0)
    losses = -input.gather(axis, safe.unsqueeze(axis)).squeeze(axis).masked_fill(ignored, 0)
    shares = None if weight is None else weight[safe].masked_fill(ignored, 0)
    if how == "none":
        return losses if weight is None else (losses * shares).masked_fill(ignored, 0)
    counted = (~ignored).reshape(-1)
    if weight is None:
        total = _cascade_total(losses.reshape(-1), counted)
        return total if how == "sum" else total / counted.sum().to(input.dtype)
    total = _cascade_total(losses.reshape(-1), counted, shares.reshape(-1))
    return total if how == "sum" else total / _cascade_total(shares.reshape(-1), counted)


def cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean",
                  label_smoothing=0.0):
    """nll_loss of the log_softmax of `input`; `target` names classes, or holds a probability for each."""
    _needs_tensor(input, "cross_entropy", "input")
    how = _how(reduction, size_average, reduce)
    if not 0.0 <= label_smoothing <= 1.0:
        raise RuntimeError(f"label_smoothing must be between 0.0 and 1.0. Got: {label_smoothing}")
    axis = 0 if input.dim() == 1 else 1
    by_class = lambda w: w.reshape([1] * axis + [-1] + [1] * (input.dim() - axis - 1))
    if input.shape == target.shape:
        if not _is_float(target):
            raise RuntimeError("Expected floating point type for target with class probabilities, "
                               f"got {_type_name(target)}")
        if weight is not None and (weight.dim() != 1 or weight.numel() != input.shape[axis]):
            raise RuntimeError("cross_entropy: weight tensor should be defined either for all classes or no classes")
        classes = input.shape[axis]
        scores = log_softmax(input, axis)
        if label_smoothing > 0:
            target = target * (1 - label_smoothing) + label_smoothing / classes
        terms = scores * target if weight is None else scores * target * by_class(weight)
        if how == "none":
            return -terms.sum(axis)
        return -terms.sum() if how == "sum" else -terms.sum() / (input.numel() / classes if classes else 0)
    scores = log_softmax(input, axis)
    loss = _nll(scores, target, weight, how, ignore_index)
    if label_smoothing == 0:
        return loss
    classes = input.shape[axis]
    ignored = target == ignore_index
    spread = -(scores if weight is None else scores * by_class(weight)).sum(axis)
    spread = spread.masked_fill(ignored, 0.0)
    if how == "mean":
        if weight is None:
            spread = spread.sum() / (target.numel() - ignored.sum())
        else:
            shares = weight[target.masked_fill(ignored, 0).reshape(-1)].masked_fill(ignored.reshape(-1), 0)
            spread = spread.sum() / shares.sum()
    elif how == "sum":
        spread = spread.sum()
    return (1 - label_smoothing) * loss + spread * (label_smoothing / classes)


def linear_cross_entropy(input, linear_weight, target, *, linear_bias=None, weight=None, reduction="mean",
                         ignore_index=None, label_smoothing=0.0, options=None):
    """cross_entropy of linear(input, linear_weight, linear_bias). `options` (how to
    split the work to save memory) changes no answer and is not looked at."""
    if input.dim() not in (1, 2):
        raise RuntimeError(f"expected input with dimensionality 1 or 2, got {input.dim()}")
    if linear_weight.dim() < 2:
        raise RuntimeError(f"expected linear_weight with dimensionality at least 2, got {linear_weight.dim()}")
    features = input.shape[-1]
    if features != linear_weight.shape[-1]:
        raise RuntimeError("expected equal input and linear_weight last dimensions (in_features), "
                           f"got {features} and {linear_weight.shape[-1]}, respectively")
    per_row = tuple(linear_weight.shape[:-1])
    if linear_bias is not None and tuple(linear_bias.shape) != per_row:
        raise RuntimeError(f"expected linear_bias shape {per_row}, got {tuple(linear_bias.shape)}")
    if len(per_row) > 1 and input.dim() == 1:
        raise RuntimeError(f"K-dimensional loss defined by linear_weight shape {tuple(linear_weight.shape)} requires "
                           f"batched input, (N, {features}), got unbatched input with shape {tuple(input.shape)}")
    shape = tuple(input.shape[:-1]) + per_row
    if tuple(target.shape) == shape and ignore_index is not None:
        raise RuntimeError("ignore_index cannot be specified when target contains probabilities")
    scores = linear(input, linear_weight.reshape(-1, features), None if linear_bias is None else linear_bias.reshape(-1))
    return cross_entropy(scores.reshape(shape), target, weight=weight, reduction=reduction,
                         ignore_index=-100 if ignore_index is None else ignore_index, label_smoothing=label_smoothing)


def binary_cross_entropy(input, target, weight=None, size_average=None, reduce=None, reduction="mean"):
    """-(y log x + (1 - y) log(1 - x)), with each logarithm held at -100 or above."""
    how = _how(reduction, size_average, reduce)
    if target.shape != input.shape:
        raise ValueError(f"Using a target size ({target.shape}) that is different to the input size ({input.shape}) is "
                         "deprecated. Please ensure they have the same size.")
    if input.dtype != target.dtype:
        raise RuntimeError(f"Found dtype {_type_name(target)} but expected {_type_name(input)}")
    _needs_float(input, "binary_cross_entropy")
    if input.numel() and not bool(((input >= 0) & (input <= 1)).all()):
        raise RuntimeError("all elements of input should be between 0 and 1")
    loss = _fused(target - 1, _one_by_one(-input, "log1p").clamp(min=-100),
                  -(target * _one_by_one(input, "log").clamp(min=-100)))
    if loss.requires_grad:
        # at 0 and 1 PyTorch's slope is (x - y) / tiny, where the logarithms alone give none
        x, y, tiny = input.detach(), target.detach(), _scalar_kit(torch.float32).r(1e-12)
        edge = (1 - x) * x < tiny
        if bool(edge.any()):
            inside = input.masked_fill(edge, 0.5)
            curved = (target - 1) * torch.log1p(-inside) - target * torch.log(inside)
            loss = _with_value(torch.where(edge, input * ((x - y) / tiny), curved), loss.detach())
    if weight is not None:
        loss = loss * weight.expand(_broadcast_shape(target.shape, weight.shape))
    return _reduce(loss, how)


def binary_cross_entropy_with_logits(input, target, weight=None, size_average=None, reduce=None, reduction="mean",
                                     pos_weight=None):
    """binary_cross_entropy of sigmoid(input), without overflow; `pos_weight` multiplies the y = 1 part."""
    how = _how(reduction, size_average, reduce)
    if target.shape != input.shape:
        raise ValueError(f"Target size ({target.shape}) must be the same as input size ({input.shape})")
    scores = logsigmoid(input)
    if pos_weight is not None:
        scores = scores * ((pos_weight - 1) * target + 1)
    loss = (1 - target) * input - scores
    return _reduce(loss if weight is None else loss * weight, how)


def _x_log_x(x):
    """x log x, and zero at zero."""
    nothing = x == 0
    return (x * _one_by_one(x.masked_fill(nothing, 1), "log")).masked_fill(nothing, 0)


def kl_div(input, target, size_average=None, reduce=None, reduction="mean", log_target=False):
    """target * (log target - input), where `input` holds log-probabilities and, with `log_target`, `target` too."""
    _needs_tensor(input, "kl_div", "input")
    batch_mean = reduction == "batchmean" and size_average is None and reduce is None
    if reduction == "mean" and size_average is None and reduce is None:
        _warnings.warn("reduction: 'mean' divides the total loss by both the batch size and the support size."
                       "'batchmean' divides only by the batch size, and aligns with the KL div math definition."
                       "'mean' will be changed to behave the same as 'batchmean' in the next major release.", stacklevel=2)
    how = "sum" if batch_mean else _how(reduction, size_average, reduce)
    loss = torch.exp(target) * (target - input) if log_target else _x_log_x(target) - target * input
    out = _reduce(loss, how)
    return out / input.shape[0] if batch_mean and input.dim() else out


def poisson_nll_loss(input, target, log_input=True, full=False, size_average=None, eps=1e-8, reduce=None,
                     reduction="mean"):
    """The Poisson loss of a rate (its logarithm when `log_input`) against a count;
    `full` adds Stirling's approximation of the constant part."""
    _needs_tensor(input, "poisson_nll_loss", "input")
    how = _how(reduction, size_average, reduce)
    loss = torch.exp(input) - target * input if log_input else input - target * torch.log(input + eps)
    if full:
        # unguarded, as in PyTorch: the slope for a target of 0 is NaN
        stirling = target * torch.log(target) - target + 0.5 * torch.log(2 * _math.pi * target)
        loss = loss + stirling.masked_fill(target <= 1, 0)
    return _reduce(loss, how)


def gaussian_nll_loss(input, target, var, full=False, eps=1e-6, reduction="mean"):
    """The loss of a normal distribution with mean `input` and variance `var` (at least `eps`) against `target`."""
    if isinstance(var, float):
        if var < 0:
            raise ValueError("var has negative entry/entries")
        var = var * torch.ones_like(input)
    elif bool((var < 0).any()):
        raise ValueError("var has negative entry/entries")
    if var.shape != input.shape:
        if input.shape[:-1] == var.shape:
            var = var.unsqueeze(-1)
        elif input.dim() != var.dim() or sum(v for i, v in zip(input.shape, var.shape) if i != v) != 1:
            raise ValueError("var is of incorrect size")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(reduction + " is not valid")
    var = var.clone()
    with torch.no_grad():
        var.clamp_(min=eps)
    loss = 0.5 * (torch.log(var) + (input - target) ** 2 / var)
    if full:
        loss = loss + 0.5 * _math.log(2 * _math.pi)
    return _reduce(loss, reduction)


def hinge_embedding_loss(input, target, margin=1.0, size_average=None, reduce=None, reduction="mean"):
    """x where the target is 1, and max(0, margin - x) where it is -1."""
    _needs_tensor(input, "hinge_embedding_loss", "input")
    how = _how(reduction, size_average, reduce)
    nothing = torch.zeros((), dtype=input.dtype)
    far = torch.where(target != 1, (margin - input).clamp(min=0), nothing)
    near = torch.where(target != -1, input, nothing)
    return _reduce(far + near, how)


def margin_ranking_loss(input1, input2, target, margin=0, size_average=None, reduce=None, reduction="mean"):
    """max(0, margin - target * (input1 - input2))."""
    how = _how(reduction, size_average, reduce)
    if input1.dim() != input2.dim() or input1.dim() != target.dim():
        raise RuntimeError("margin_ranking_loss : All input tensors should have same dimension but got sizes: "
                           f"input1: {input1.shape}, input2: {input2.shape}, target: {target.shape} ")
    return _reduce((-target * (input1 - input2) + margin).clamp(min=0), how)


def cosine_embedding_loss(input1, input2, target, margin=0, size_average=None, reduce=None, reduction="mean"):
    """1 - cosine where the target is 1, and max(0, cosine - margin) where it is -1."""
    _needs_tensor(input1, "cosine_embedding_loss", "input1")
    how = _how(reduction, size_average, reduce)
    if target.dim() > 1:
        raise RuntimeError("0D or 1D target tensor expected, multi-target not supported")
    if input1.dim() != target.dim() + 1 or input2.dim() != target.dim() + 1:
        raise RuntimeError(f"{target.dim()}D target tensor expects {target.dim() + 1}D input tensors, but found inputs "
                           f"with sizes {list(input1.shape)} and {list(input2.shape)}.")
    axis = target.dim()
    tiny = 1e-12
    cosine = (input1 * input2).sum(axis) / (
        ((input1 * input1).sum(axis) + tiny) * ((input2 * input2).sum(axis) + tiny)).sqrt()
    nothing = torch.zeros((), dtype=cosine.dtype)
    near = torch.where(target == 1, 1 - cosine, nothing)
    far = torch.where(target == -1, (cosine - margin).clamp(min=0), nothing)
    return _reduce(near + far, how)


def soft_margin_loss(input, target, size_average=None, reduce=None, reduction="mean"):
    """log(1 + e^(-y x))."""
    _needs_tensor(input, "soft_margin_loss", "input")
    how = _how(reduction, size_average, reduce)
    return _reduce(torch.log1p(torch.exp(-target * input)), how)


def multilabel_soft_margin_loss(input, target, weight=None, size_average=None, reduce=None, reduction="mean"):
    """The mean over classes of binary_cross_entropy_with_logits."""
    _needs_tensor(input, "multilabel_soft_margin_loss", "input")
    how = _how(reduction, size_average, reduce)
    loss = -(target * logsigmoid(input) + (1 - target) * logsigmoid(-input))
    if weight is not None:
        loss = loss * weight
    return _reduce(loss.sum(-1) / input.shape[-1], how)


def _rows_of_scores(input, name):
    if input.dim() > 2 or input.numel() == 0 and input.dim() != 2:
        raise RuntimeError(f"{name}: Expected non-empty vector or matrix with optional 0-dim batch size, "
                           f"but got: {list(input.shape)}")
    return input.reshape(1, -1) if input.dim() < 2 else input


def _mean_over_rows(losses, how, batched):
    """Row losses reduced as the margin losses do it, adding in double precision."""
    if how == "none":
        return losses if batched else losses.reshape(())
    total = _running_total(losses.double())
    return (total / losses.shape[0] if how == "mean" else total).to(losses.dtype)


def multi_margin_loss(input, target, p=1, margin=1.0, weight=None, size_average=None, reduce=None, reduction="mean"):
    """For each row, the mean over the other classes of max(0, margin - x[target] + x[class]) ** p."""
    _needs_tensor(input, "multi_margin_loss", "input")
    how = _how(reduction, size_average, reduce)
    if p not in (1, 2):
        raise ValueError("only p == 1 and p == 2 supported")
    if weight is not None and weight.dim() != 1:
        raise ValueError("weight must be one-dimensional")
    rows = _rows_of_scores(input, "multi_margin_loss")
    count, classes = rows.shape
    if target.numel() != count or target.dim() > 1:
        raise RuntimeError(f"inconsistent target size, expected {count} but got {list(target.shape)}")
    if weight is not None and weight.numel() != classes:
        raise RuntimeError(f"inconsistent weight size, expected {classes} but got {list(weight.shape)}")
    target = target.reshape(-1)
    if count and not 0 <= int(target.min()) <= int(target.max()) < classes:
        raise RuntimeError("target out of range")
    own = rows.gather(1, target.unsqueeze(1))
    over = margin - own + rows
    over = over.masked_fill(over <= 0, 0)
    if p == 2:
        over = over * over
    if weight is not None:
        over = over * weight[target].unsqueeze(1)
    over = over.masked_fill(torch.arange(classes).unsqueeze(0) == target.unsqueeze(1), 0)
    return _mean_over_rows(_running_total(over) / classes, how, input.dim() == 2)


def multilabel_margin_loss(input, target, size_average=None, reduce=None, reduction="mean"):
    """For each row, the total over its target classes (listed up to the first -1) and
    the other classes of max(0, 1 - x[target] + x[other]), divided by the number of classes."""
    _needs_tensor(input, "multilabel_margin_loss", "input")
    how = _how(reduction, size_average, reduce)
    rows = _rows_of_scores(input, "multilabel_margin_loss")
    if target.shape != input.shape:
        raise RuntimeError(f"inconsistent target size: {list(target.shape)} for input of size: {list(input.shape)}")
    if target.numel() and not -1 <= int(target.min()) <= int(target.max()) < rows.shape[1]:
        raise RuntimeError("target is out of range")
    count, classes = rows.shape
    named = target.reshape(count, classes)
    listed = (named < 0).long().cumsum(1) == 0
    chosen = torch.zeros(count, classes + 1, dtype=torch.int64).scatter(
        1, named.masked_fill(~listed, classes), 1)[:, :classes].bool()
    own = rows.gather(1, named.masked_fill(~listed, 0)).unsqueeze(2)
    over = 1 - own + rows.unsqueeze(1)                                  # (row, listed target, class)
    over = over.masked_fill((over <= 0) | chosen.unsqueeze(1) | ~listed.unsqueeze(2), 0)
    total = _running_total(over.reshape(count, -1).double()).to(input.dtype)
    return _mean_over_rows(total / classes, how, input.dim() == 2)


def _log_total(terms):
    """log of the sum of e^term over the last dimension, minus infinity where every term is."""
    top = terms.detach().amax(-1, keepdim=True)
    nothing = top == -_INF
    inside = torch.exp(terms - top.masked_fill(nothing, 0)).sum(-1)
    nothing = nothing.squeeze(-1)
    return (torch.log(inside.masked_fill(nothing, 1)) + top.squeeze(-1).masked_fill(nothing, 0)).masked_fill(nothing, -_INF)


def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean", zero_infinity=False):
    """Minus the log-probability of each target sequence under every way of
    spacing it over the time steps of `log_probs` (time, batch, classes)."""
    _needs_tensor(log_probs, "ctc_loss", "log_probs")
    how = _how(reduction)
    if log_probs.dim() not in (2, 3):
        raise RuntimeError(f"log_probs should be 2-D or 3-D, got {log_probs.dim()}-D")
    _needs_float(log_probs, "ctc_loss")
    single = log_probs.dim() == 2
    if single:
        log_probs = log_probs.unsqueeze(1)
    steps, batch, classes = log_probs.shape
    as_list = lambda v: [int(k) for k in (v.reshape(-1).tolist() if torch.is_tensor(v) else [v] if isinstance(v, int) else v)]
    times, lengths = as_list(input_lengths), as_list(target_lengths)
    if not 0 <= blank < classes:
        raise RuntimeError("blank must be in label range")
    if len(times) != batch or len(lengths) != batch:
        raise RuntimeError("input_lengths and target_lengths must be of size batch_size")
    if any(t < 0 or t > steps for t in times):
        raise RuntimeError(f"Expected input_lengths to have value at most {steps}")
    if targets.dim() == 1:
        if targets.numel() != sum(lengths):
            raise RuntimeError(f"Expected targets to have size {sum(lengths)}, but got {targets.numel()}")
        flat, rows, begin = targets.tolist(), [], 0
        for length in lengths:
            rows.append(flat[begin:begin + length])
            begin += length
    else:
        table = targets.reshape(batch, -1).tolist()
        if any(length > len(row) for length, row in zip(lengths, table)):
            raise RuntimeError("Expected targets to have size at least the largest target length")
        rows = [row[:length] for length, row in zip(lengths, table)]

    longest = max(lengths, default=0)
    states = 2 * longest + 1                                # a blank between, before and after the targets
    labels = torch.tensor([[k for label in row for k in (blank, label)] + [blank] * (states - 2 * len(row))
                           for row in rows], dtype=torch.int64)
    may_skip = torch.tensor([[s % 2 == 1 and 2 <= s < 2 * len(row) and row[s // 2] != row[s // 2 - 1]
                              for s in range(states)] for row in rows])
    nowhere = torch.full((batch, 1), -_INF, dtype=log_probs.dtype)
    reachable = torch.arange(states).unsqueeze(0) < 2
    at_length = torch.tensor(lengths).unsqueeze(1) * 2
    reachable = reachable & (torch.arange(states).unsqueeze(0) <= at_length)
    if steps == 0:
        answers = torch.where(torch.tensor(lengths) == 0, torch.zeros(batch, dtype=log_probs.dtype),
                              torch.full((batch,), _INF, dtype=log_probs.dtype))
    else:
        paths = log_probs[0].gather(1, labels).masked_fill(~reachable, -_INF)
        history = [paths]
        for step in range(1, max(times, default=0)):
            one_back = torch.cat([nowhere, paths[:, :-1]], 1)
            two_back = torch.cat([nowhere, nowhere, paths[:, :-2]], 1)[:, :states].masked_fill(~may_skip, -_INF)
            paths = _log_total(torch.stack([paths, one_back, two_back], -1)) + log_probs[step].gather(1, labels)
            history.append(paths)
        everything = torch.stack(history)
        last = torch.tensor([max(t - 1, 0) for t in times])
        final = everything[last, torch.arange(batch)]
        ends = torch.cat([final.gather(1, at_length),
                          final.gather(1, (at_length - 1).clamp(min=0)).masked_fill(at_length == 0, -_INF)], 1)
        answers = -_log_total(ends)
        unstarted = torch.tensor([t == 0 for t in times])
        if bool(unstarted.any()):
            fallback = torch.where(torch.tensor(lengths) == 0, torch.zeros(batch, dtype=log_probs.dtype),
                                   torch.full((batch,), _INF, dtype=log_probs.dtype))
            answers = torch.where(unstarted, fallback, answers)
    if answers.requires_grad:
        # PyTorch's slope is that of a log_softmax in front: it has the probabilities themselves in it
        used = torch.arange(steps).unsqueeze(1) < torch.tensor(times).unsqueeze(0)
        extra = (log_probs * torch.exp(log_probs.detach())).sum(2).masked_fill(~used, 0).sum(0)
        answers = _with_value(answers + extra, answers.detach())
    if zero_infinity:
        answers = answers.masked_fill(answers == _INF, 0)
    if how == "mean":
        return (answers / torch.tensor([max(length, 1) for length in lengths], dtype=log_probs.dtype)).mean()
    return answers.sum() if how == "sum" else answers.reshape(()) if single else answers


# --------------------------------------------------------------------- distances

def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    """The cosine of the angle between `x1` and `x2` along `dim`; each length counts as at least `eps`."""
    _needs_tensor(x1, "cosine_similarity", "x1")
    kind = torch.promote_types(x1.dtype, x2.dtype)
    if kind not in _FLOATS:
        raise RuntimeError("expected common dtype to be floating point, yet common dtype is " + str(kind))
    shape = _broadcast_shape(x1.shape, x2.shape)
    x1, x2 = x1.expand(shape), x2.expand(shape)
    dim = _axis(dim, len(shape))

    def lowered(x):
        size = x.norm(2, dim, keepdim=True)
        return x / _with_value(size, size.detach().clamp(min=eps))
    return (lowered(x1) * lowered(x2)).sum(dim)


def pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False):
    """The p-norm of x1 - x2 + eps along the last dimension."""
    _needs_tensor(x1, "pairwise_distance", "x1")
    return (x1 - x2 + eps).norm(p, -1, keepdim=keepdim)


def pdist(input, p=2):
    """The distance between every two rows of `input`, (0, 1), (0, 2), ... (1, 2), ..."""
    _needs_tensor(input, "pdist", "input")
    if input.dim() != 2:
        raise RuntimeError("pdist only supports 2D tensors, got: " + str(input.dim()) + "D")
    _needs_float(input, "pdist")
    if p < 0:
        raise RuntimeError("pdist only supports non-negative p values")
    count = input.shape[0]
    if count < 2:
        return input.reshape(-1)[:0]
    if input.shape[1] == 0:
        return input.sum() + torch.zeros(count * (count - 1) // 2, dtype=input.dtype)
    first = torch.tensor([i for i in range(count) for _ in range(i + 1, count)])
    second = torch.tensor([j for i in range(count) for j in range(i + 1, count)])
    gap = (input[first] - input[second]).abs()
    if p == _INF:
        return gap.amax(1)
    if p == 0:
        return (gap != 0).to(input.dtype).sum(1) + 0 * gap.sum(1)
    if p == 1:
        return _lane_total(gap).squeeze(1)
    total = _lane_total(gap * gap if p == 2 else gap ** p).squeeze(1)
    same = total == 0
    total = total.masked_fill(same, 1)
    return (torch.sqrt(total) if p == 2 else _root(total, p)).masked_fill(same, 0)


def _root(x, p):
    """The p-th root of the 1-D `x`, by the C library in double precision."""
    answers = [_scalar_kit(torch.float64).pow(v, 1.0 / p) for v in x.detach().tolist()]
    return _with_value(x ** (1.0 / p), torch.tensor(answers, dtype=x.dtype))


def triplet_margin_loss(anchor, positive, negative, margin=1.0, p=2, eps=1e-6, swap=False, size_average=None,
                        reduce=None, reduction="mean"):
    """max(0, margin + distance(anchor, positive) - distance(anchor, negative))."""
    _needs_tensor(anchor, "triplet_margin_loss", "anchor")
    how = _how(reduction, size_average, reduce)
    if margin <= 0:
        raise ValueError(f"margin must be greater than 0, got {margin}")
    return _triplet(anchor, positive, negative, lambda a, b: pairwise_distance(a, b, p, eps), margin, swap, how)


def _triplet(anchor, positive, negative, distance, margin, swap, how):
    if not anchor.dim() == positive.dim() == negative.dim():
        raise RuntimeError("The anchor, positive, and negative tensors are expected to have the same number of "
                           f"dimensions, but got: anchor {anchor.dim()}D, positive {positive.dim()}D, "
                           f"and negative {negative.dim()}D inputs")
    near, far = distance(anchor, positive), distance(anchor, negative)
    if swap:
        far = torch.minimum(far, distance(positive, negative))
    return _reduce((margin + near - far).clamp(min=0), how)


def triplet_margin_with_distance_loss(anchor, positive, negative, *, distance_function=None, margin=1.0, swap=False,
                                      reduction="mean"):
    """triplet_margin_loss with a distance of your own."""
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"{reduction} is not a valid value for reduction")
    if margin <= 0:
        raise ValueError(f"margin must be greater than 0, got {margin}")
    return _triplet(anchor, positive, negative, distance_function or pairwise_distance, margin, swap, reduction)


# --------------------------------------------------------------------- attention

def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None,
                                 enable_gqa=False):
    """softmax(query @ key.T * scale + mask) @ value. A bool mask is True where attention is allowed."""
    _needs_tensor(query, "scaled_dot_product_attention", "query")
    if not query.dtype == key.dtype == value.dtype:
        raise RuntimeError("Expected query, key, and value to have the same dtype, but got query.dtype: "
                           f"{query.dtype} key.dtype: {key.dtype} and value.dtype: {value.dtype} instead.")
    if min(query.dim(), key.dim(), value.dim()) < 2:
        raise RuntimeError("Expected query, key, and value to all be  at least 2 dimensional, but got query.dim: "
                           f"{query.dim()}, key.dim: {key.dim()} and value.dim: {value.dim()} instead.")
    if attn_mask is not None:
        if is_causal:
            raise RuntimeError("_scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True")
        if attn_mask.dtype not in (torch.bool, query.dtype):
            raise RuntimeError("Expected attn_mask dtype to be bool or float or to match query dtype, but got "
                               f"attn_mask.dtype: {attn_mask.dtype} and  query.dtype: {query.dtype} instead.")
    if enable_gqa:
        if query.dim() < 4 or key.dim() < 4 or value.dim() < 4:
            raise RuntimeError("enable_gqa is only supported for tensors with at least 4 dimensions")
        heads = query.shape[-3]
        if heads % key.shape[-3] or key.shape[-3] != value.shape[-3]:
            raise RuntimeError("the number of query heads must be divisible by the number of key and value heads")
        copies = torch.arange(key.shape[-3]).reshape(-1, 1).expand(-1, heads // key.shape[-3]).reshape(-1)
        key, value = key.index_select(key.dim() - 3, copies), value.index_select(value.dim() - 3, copies)
    factor = 1.0 / _math.sqrt(query.shape[-1]) if scale is None else scale
    scores = torch.matmul(query, key.transpose(-2, -1)) * factor
    if is_causal:
        attn_mask = torch.ones(query.shape[-2], key.shape[-2], dtype=torch.bool).tril()
    if attn_mask is None:
        return torch.matmul(dropout(softmax(scores, -1), dropout_p), value)
    scores = scores.masked_fill(~attn_mask, -_INF) if attn_mask.dtype == torch.bool else scores + attn_mask
    unseeing = (scores.detach() == -_INF).all(-1, keepdim=True)         # a row that may look at nothing gives zeros
    shares = softmax(scores.masked_fill(unseeing, 0), -1).masked_fill(unseeing, 0)
    return torch.matmul(dropout(shares, dropout_p), value)


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _float_mask(mask, name, other, dtype, check_other=True):
    """`mask` as numbers to add to the scores: minus infinity where a bool mask is True."""
    if mask is None:
        return None
    _check(mask.dtype == torch.bool or _is_float(mask), f"only bool and floating types of {name} are supported")
    if check_other and other is not None and mask.dtype != other.dtype:
        _warnings.warn(f"Support for mismatched {name} and attn_mask is deprecated. Use same type for both instead.",
                       stacklevel=3)
    if mask.dtype != torch.bool:
        return mask
    return torch.zeros(mask.shape, dtype=dtype).masked_fill(mask, -_INF)


def _check_attention_shapes(query, key, value, key_padding_mask, attn_mask, num_heads):
    """Whether there is a batch dimension; AssertionError when the shapes do not go together."""
    _check(query.dim() in (2, 3),
           f"query should be unbatched 2D or batched 3D tensor but received {query.dim()}-D query tensor")
    batched = query.dim() == 3
    kind = "batched (3-D)" if batched else "unbatched (2-D)"
    _check(key.dim() == query.dim() and value.dim() == query.dim(),
           f"For {kind} `query`, expected `key` and `value` to be {query.dim()}-D but found {key.dim()}-D and "
           f"{value.dim()}-D tensors respectively")
    if key_padding_mask is not None:
        _check(key_padding_mask.dim() == query.dim() - 1,
               f"For {kind} `query`, expected `key_padding_mask` to be `None` or {query.dim() - 1}-D but found "
               f"{key_padding_mask.dim()}-D tensor instead")
    if attn_mask is not None:
        _check(attn_mask.dim() in (2, 3), f"For {kind} `query`, expected `attn_mask` to be `None`, 2-D or 3-D but found "
                                          f"{attn_mask.dim()}-D tensor instead")
        if not batched and attn_mask.dim() == 3:
            expected = (num_heads, query.shape[0], key.shape[0])
            _check(tuple(attn_mask.shape) == expected,
                   f"Expected `attn_mask` shape to be {expected} but got {attn_mask.shape}")
    return batched


def _project(query, key, value, weight, bias):
    """The three projections whose weights are stacked in one matrix."""
    size = query.shape[-1]
    if query is key and key is value:
        return linear(query, weight, bias).split(size, -1)
    weights = weight.chunk(3)
    biases = (None,) * 3 if bias is None else bias.chunk(3)
    if key is value:
        both = linear(key, weight[size:], None if bias is None else bias[size:])
        return (linear(query, weights[0], biases[0]), *both.split(size, -1))
    return tuple(linear(x, w, b) for x, w, b in zip((query, key, value), weights, biases))


def _project_apart(query, key, value, weights, biases):
    """The three projections with a weight matrix each."""
    size = query.shape[-1]
    for name, x, w, b in zip(("query", "key", "value"), (query, key, value), weights, biases):
        _check(tuple(w.shape) == (size, x.shape[-1]),
               f"expecting {name} weights shape of {(size, x.shape[-1])}, but got {w.shape}")
        _check(b is None or tuple(b.shape) == (size,), f"expecting {name} bias shape of {(size,)}")
    return tuple(linear(x, w, b) for x, w, b in zip((query, key, value), weights, biases))


def multi_head_attention_forward(
        query, key, value, embed_dim_to_check, num_heads, in_proj_weight, in_proj_bias, bias_k, bias_v, add_zero_attn,
        dropout_p, out_proj_weight, out_proj_bias, training=True, key_padding_mask=None, need_weights=True,
        attn_mask=None, use_separate_proj_weight=False, q_proj_weight=None, k_proj_weight=None, v_proj_weight=None,
        static_k=None, static_v=None, average_attn_weights=True, is_causal=False):
    """Attention of (target, batch, features) `query` over `key` and `value` in
    `num_heads` parallel parts. Gives (output, attention weights or None)."""
    batched = _check_attention_shapes(query, key, value, key_padding_mask, attn_mask, num_heads)
    if not batched:
        same_key, same_value = key is query, value is key
        query = query.unsqueeze(1)
        key = query if same_key else key.unsqueeze(1)
        value = key if same_value else value.unsqueeze(1)
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.unsqueeze(0)
    target_len, batch, features = query.shape
    source_len = key.shape[0]
    key_padding_mask = _float_mask(key_padding_mask, "key_padding_mask", attn_mask, query.dtype)
    if is_causal and attn_mask is None:
        raise RuntimeError("Need attn_mask if specifying the is_causal hint. You may use the Transformer module method "
                           "`generate_square_subsequent_mask` to create this mask.")
    if is_causal and key_padding_mask is None and not need_weights:
        attn_mask = None                                    # the causal mask is made where it is used
    else:
        attn_mask = _float_mask(attn_mask, "attn_mask", None, query.dtype, False)
        if key_padding_mask is not None:
            is_causal = False
    _check(features == embed_dim_to_check,
           f"was expecting embedding dimension of {embed_dim_to_check}, but got {features}")
    head = features // num_heads
    _check(head * num_heads == features, f"embed_dim {features} not divisible by num_heads {num_heads}")
    if use_separate_proj_weight:
        _check(key.shape[:2] == value.shape[:2],
               f"key's sequence and batch dims {key.shape[:2]} do not match value's {value.shape[:2]}")
        for name, w in (("q", q_proj_weight), ("k", k_proj_weight), ("v", v_proj_weight)):
            _check(w is not None, f"use_separate_proj_weight is True but {name}_proj_weight is None")
        q, k, v = _project_apart(query, key, value, (q_proj_weight, k_proj_weight, v_proj_weight),
                                 (None,) * 3 if in_proj_bias is None else in_proj_bias.chunk(3))
    else:
        _check(key.shape == value.shape, f"key shape {key.shape} does not match value shape {value.shape}")
        _check(in_proj_weight is not None, "use_separate_proj_weight is False but in_proj_weight is None")
        q, k, v = _project(query, key, value, in_proj_weight, in_proj_bias)
    if attn_mask is not None:
        expected = (target_len, source_len) if attn_mask.dim() == 2 else (batch * num_heads, target_len, source_len)
        if tuple(attn_mask.shape) != expected:
            raise RuntimeError(f"The shape of the {attn_mask.dim()}D attn_mask is {attn_mask.shape}, "
                               f"but should be {expected}.")
        if attn_mask.dim() == 2:
            attn_mask = attn_mask.unsqueeze(0)

    def widen_masks():
        return tuple(m if m is None else pad(m, (0, 1)) for m in (attn_mask, key_padding_mask))
    _check((bias_k is None) == (bias_v is None), "bias_k and bias_v have to be given together")
    if bias_k is not None:
        _check(static_k is None, "bias cannot be added to static key.")
        _check(static_v is None, "bias cannot be added to static value.")
        k = torch.cat([k, bias_k.repeat(1, batch, 1)])
        v = torch.cat([v, bias_v.repeat(1, batch, 1)])
        attn_mask, key_padding_mask = widen_masks()
    by_head = lambda x: x.reshape(x.shape[0], batch * num_heads, head).transpose(0, 1)
    q = by_head(q)
    for name, static in (("static_k", static_k), ("static_v", static_v)):
        if static is not None:
            _check(static.shape[0] == batch * num_heads,
                   f"expecting {name}.size(0) of {batch * num_heads}, but got {static.shape[0]}")
            _check(static.shape[2] == head, f"expecting {name}.size(2) of {head}, but got {static.shape[2]}")
    k = by_head(k) if static_k is None else static_k
    v = by_head(v) if static_v is None else static_v
    if add_zero_attn:
        nothing = torch.zeros(batch * num_heads, 1, head, dtype=k.dtype)
        k, v = torch.cat([k, nothing], 1), torch.cat([v, nothing], 1)
        attn_mask, key_padding_mask = widen_masks()
    source_len = k.shape[1]
    if key_padding_mask is not None:
        _check(tuple(key_padding_mask.shape) == (batch, source_len),
               f"Expected key_padded_mask.shape to be {(batch, source_len)}, but got {tuple(key_padding_mask.shape)}")
        by_batch = key_padding_mask.reshape(batch, 1, 1, source_len).expand(-1, num_heads, -1, -1)
        by_batch = by_batch.reshape(batch * num_heads, 1, source_len)
        attn_mask = by_batch if attn_mask is None else attn_mask + by_batch
    if not training:
        dropout_p = 0.0

    if need_weights:
        _check(not (is_causal and attn_mask is None), "is_causal needs attn_mask when the weights are asked for")
        scores = torch.bmm(q * _math.sqrt(1.0 / float(head)), k.transpose(-2, -1))
        if attn_mask is not None:
            scores = attn_mask + scores
        weights = dropout(softmax(scores, -1), dropout_p)
        out = torch.bmm(weights, v)
    else:
        if attn_mask is not None:
            alike = attn_mask.shape[0] == 1
            attn_mask = attn_mask.unsqueeze(0) if alike else attn_mask.reshape(batch, num_heads, -1, source_len)
        apart = lambda x: x.reshape(batch, num_heads, -1, head)
        out = scaled_dot_product_attention(apart(q), apart(k), apart(v), attn_mask, dropout_p, is_causal)
        out = out.reshape(batch * num_heads, target_len, head)
    out = linear(out.transpose(0, 1).reshape(target_len * batch, features), out_proj_weight, out_proj_bias)
    out = out.reshape(target_len, batch, out.shape[1])
    out = out if batched else out.squeeze(1)
    if not need_weights:
        return out, None
    weights = weights.reshape(batch, num_heads, target_len, source_len)
    if average_attn_weights:
        weights = weights.mean(1)
    return out, weights if batched else weights.squeeze(0)


# ---------------------------------------------------------- windows over an image

def _window_rows(count, size, length, stride, padding, dilation):
    """For each of `count` windows, the `size` positions it covers, None outside 0..length-1."""
    rows = [[i * stride - padding + j * dilation for j in range(size)] for i in range(count)]
    return [[k if 0 <= k < length else None for k in row] for row in rows]


def _window_index(rows):
    """One index tensor for each dimension, shaped to broadcast to (windows..., positions...),
    and which of those positions are inside (None when all are)."""
    n = len(rows)
    indexes, inside = [], None
    for axis, table in enumerate(rows):
        shape = [1] * (2 * n)
        shape[axis], shape[n + axis] = len(table), len(table[0]) if table else 0
        indexes.append(torch.tensor([[k or 0 for k in row] for row in table], dtype=torch.int64).reshape(shape))
        if any(k is None for row in table for k in row):
            here = torch.tensor([[k is not None for k in row] for row in table]).reshape(shape)
            inside = here if inside is None else inside & here
    return indexes, inside


def _windows(x, rows, outside=0):
    """x[..., windows..., positions]: what each window covers, with `outside` for positions off the edge."""
    indexes, inside = _window_index(rows)
    out = x[(..., *indexes)]
    if inside is not None:
        out = out.masked_fill(~inside, outside)
    return out.reshape(*x.shape[:x.dim() - len(rows)], *(len(table) for table in rows), -1)


def _unwindow(x, rows, lengths):
    """The adjoint of `_windows`: adds x[..., windows..., positions] into an image of size `lengths`."""
    indexes, inside = _window_index(rows)
    flat = torch.zeros((), dtype=torch.int64)
    for index, length in zip(indexes, lengths):
        flat = flat * length + index
    if inside is not None:
        x = x.reshape(*x.shape[:x.dim() - len(rows) - 1], *flat.shape).masked_fill(~inside, 0)
    lead = x.shape[:x.dim() - (len(rows) + 1 if inside is None else 2 * len(rows))]
    out = torch.zeros(*lead, _numel(lengths), dtype=x.dtype)
    return out.index_add(len(lead), flat.reshape(-1), x.reshape(*lead, -1)).reshape(*lead, *lengths)


def _batched(input, n, name):
    """`input` with a batch dimension, and whether it came with one."""
    if input.dim() not in (n + 1, n + 2):
        raise RuntimeError(f"Expected {n + 1}D (unbatched) or {n + 2}D (batched) input to {name}, "
                           f"but got input of size: {list(input.shape)}")
    return (input, True) if input.dim() == n + 2 else (input.unsqueeze(0), False)


def _check_conv(input, weight, bias, n, groups, name, out_axis):
    if weight.dim() != n + 2:
        raise RuntimeError(f"expected weight to be at least {n + 2}-dimensional, but got weight of size {list(weight.shape)}")
    if input.dtype != weight.dtype:
        raise RuntimeError(f"Input type ({input.dtype}) and weight type ({weight.dtype}) should be the same")
    if groups <= 0:
        raise RuntimeError("non-positive groups is not supported")
    channels = weight.shape[1] * groups if out_axis == 0 else weight.shape[0]
    if weight.shape[0] % groups:
        raise RuntimeError(f"Given groups={groups}, expected weight to be divisible by {groups} at dimension 0, "
                           f"but got weight of size {list(weight.shape)} instead")
    if input.shape[1] != channels:
        raise RuntimeError(f"Given groups={groups}, weight of size {list(weight.shape)}, expected input{list(input.shape)} "
                           f"to have {channels} channels, but got {input.shape[1]} channels instead")
    made = weight.shape[0] if out_axis == 0 else weight.shape[1] * groups
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != made):
        raise RuntimeError(f"Given weight of size {list(weight.shape)}, expected bias to be 1-dimensional with {made} "
                           f"elements, but got bias of size {list(bias.shape)} instead")


def _conv(input, weight, bias, stride, padding, dilation, groups, n):
    name = f"conv{n}d"
    input, batched = _batched(input, n, name)
    _check_conv(input, weight, bias, n, groups, name, 0)
    stride, dilation = _tuple_of(stride, n, "stride"), _tuple_of(dilation, n, "dilation")
    if min(stride) <= 0:
        raise RuntimeError("non-positive stride is not supported")
    if min(dilation) <= 0:
        raise RuntimeError("dilation should be greater than zero")
    sizes, kernel = input.shape[2:], weight.shape[2:]
    if isinstance(padding, str):
        if padding not in ("same", "valid"):
            raise RuntimeError(f"Invalid padding string: '{padding}'")
        if padding == "same" and max(stride) > 1:
            raise RuntimeError("padding='same' is not supported for strided convolutions")
        total = [d * (k - 1) if padding == "same" else 0 for d, k in zip(dilation, kernel)]
        before = [t // 2 for t in total]
    else:
        before = _tuple_of(padding, n, "padding")
        if min(before) < 0:
            raise RuntimeError("negative padding is not supported")
        total = [2 * p for p in before]
    counts = [(size + t - d * (k - 1) - 1) // s + 1 for size, t, d, k, s in zip(sizes, total, dilation, kernel, stride)]
    if min(counts) < 1:
        raise RuntimeError(f"Calculated padded input size per channel: ({' x '.join(str(a + t) for a, t in zip(sizes, total))}). "
                           f"Kernel size: ({' x '.join(map(str, kernel))}). Kernel size can't be greater than actual input size")
    rows = [_window_rows(*line) for line in zip(counts, kernel, sizes, stride, before, dilation)]
    batch, made = input.shape[0], weight.shape[0]
    covered = _windows(input, rows).reshape(batch, groups, input.shape[1] // groups, _numel(counts), _numel(kernel))
    covered = covered.permute(0, 1, 3, 2, 4).reshape(batch, groups, _numel(counts), -1)
    out = torch.matmul(covered, weight.reshape(groups, made // groups, -1).transpose(1, 2))
    out = out.transpose(2, 3).reshape(batch, made, *counts)
    if bias is not None:
        out = out + bias.reshape([-1] + [1] * n)
    return out if batched else out.squeeze(0)


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Slides the (out, in / groups, K) `weight` over (N, C, L) or (C, L)."""
    _needs_tensor(input, "conv1d", "input")
    return _conv(input, weight, bias, stride, padding, dilation, groups, 1)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Slides the (out, in / groups, KH, KW) `weight` over (N, C, H, W) or (C, H, W)."""
    _needs_tensor(input, "conv2d", "input")
    return _conv(input, weight, bias, stride, padding, dilation, groups, 2)


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Slides the (out, in / groups, KD, KH, KW) `weight` over (N, C, D, H, W) or (C, D, H, W)."""
    _needs_tensor(input, "conv3d", "input")
    return _conv(input, weight, bias, stride, padding, dilation, groups, 3)


def conv_tbc(input, weight, bias, pad=0):
    """conv1d of a (time, batch, channels) `input` with a (K, in, out) `weight`."""
    _needs_tensor(input, "conv_tbc", "input")
    if input.dim() != 3 or weight.dim() != 3 or bias.dim() != 1:
        raise RuntimeError("conv_tbc: input and weight must be 3-D and bias 1-D")
    return _conv(input.permute(1, 2, 0), weight.permute(2, 1, 0), bias, 1, pad, 1, 1, 1).permute(2, 0, 1)


def _conv_transpose(input, weight, bias, stride, padding, output_padding, groups, dilation, n):
    name = f"conv_transpose{n}d"
    input, batched = _batched(input, n, name)
    _check_conv(input, weight, bias, n, groups, name, 1)
    stride, dilation = _tuple_of(stride, n, "stride"), _tuple_of(dilation, n, "dilation")
    padding, extra = _tuple_of(padding, n, "padding"), _tuple_of(output_padding, n, "output_padding")
    if min(stride) <= 0:
        raise RuntimeError("non-positive stride is not supported")
    if min(padding) < 0:
        raise RuntimeError("negative padding is not supported")
    if min(extra) < 0 or any(e >= s and e >= d for e, s, d in zip(extra, stride, dilation)):
        raise RuntimeError("output padding must be smaller than either stride or dilation, "
                           f"but got output_padding: {list(extra)}, stride: {list(stride)}, dilation: {list(dilation)}")
    sizes, kernel = input.shape[2:], weight.shape[2:]
    lengths = [(size - 1) * s - 2 * p + d * (k - 1) + e + 1
               for size, s, p, d, k, e in zip(sizes, stride, padding, dilation, kernel, extra)]
    if min(lengths) < 1:
        raise RuntimeError(f"Given input size per channel: ({' x '.join(map(str, sizes))}). Calculated output size per "
                           f"channel: ({' x '.join(map(str, lengths))}). Output size is too small")
    batch, channels, made = input.shape[0], input.shape[1], weight.shape[1] * groups
    points = input.reshape(batch, groups, channels // groups, -1).transpose(2, 3)
    spread = torch.matmul(points, weight.reshape(groups, channels // groups, -1))
    spread = spread.reshape(batch, groups, -1, made // groups, _numel(kernel)).permute(0, 1, 3, 2, 4)
    rows = [_window_rows(*line) for line in zip(sizes, kernel, lengths, stride, padding, dilation)]
    out = _unwindow(spread.reshape(batch, made, *sizes, -1), rows, lengths)
    if bias is not None:
        out = out + bias.reshape([-1] + [1] * n)
    return out if batched else out.squeeze(0)


def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    """The adjoint of conv1d: each number of `input` adds its multiple of `weight` to the output."""
    _needs_tensor(input, "conv_transpose1d", "input")
    return _conv_transpose(input, weight, bias, stride, padding, output_padding, groups, dilation, 1)


def conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    """The adjoint of conv2d."""
    _needs_tensor(input, "conv_transpose2d", "input")
    return _conv_transpose(input, weight, bias, stride, padding, output_padding, groups, dilation, 2)


def conv_transpose3d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    """The adjoint of conv3d."""
    _needs_tensor(input, "conv_transpose3d", "input")
    return _conv_transpose(input, weight, bias, stride, padding, output_padding, groups, dilation, 3)


def _block_rows(sizes, kernel_size, dilation, padding, stride):
    kernel, dilation = _tuple_of(kernel_size, 2, "kernel_size"), _tuple_of(dilation, 2, "dilation")
    padding, stride = _tuple_of(padding, 2, "padding"), _tuple_of(stride, 2, "stride")
    for name, values, least in (("kernel size", kernel, 1), ("dilation", dilation, 1), ("padding", padding, 0),
                                ("stride", stride, 1)):
        if min(values) < least:
            raise RuntimeError(f"{name} should be {'non-negative' if least == 0 else 'greater than zero'}, but got {values}")
    counts = [(size + 2 * p - d * (k - 1) - 1) // s + 1
              for size, p, d, k, s in zip(sizes, padding, dilation, kernel, stride)]
    if min(counts) < 1:
        raise RuntimeError(f"Given input with spatial size {tuple(sizes)}, kernel_size={kernel}, dilation={dilation}, "
                           f"padding={padding}, stride={stride}, calculated shape of the array of sliding blocks as "
                           f"{tuple(counts)}, but its components must be at least one.")
    return [_window_rows(*line) for line in zip(counts, kernel, sizes, stride, padding, dilation)], counts, kernel


def unfold(input, kernel_size, dilation=1, padding=0, stride=1):
    """Every sliding block of (N, C, H, W) as a column: (N, C * KH * KW, blocks)."""
    _needs_tensor(input, "unfold", "input")
    if input.dim() < 3:
        raise IndexError(f"unfold: expected a 3-D or 4-D input, but got {input.dim()} dimension(s)")
    input, batched = _batched(input, 2, "unfold")
    rows, counts, _ = _block_rows(input.shape[2:], kernel_size, dilation, padding, stride)
    out = _windows(input, rows).permute(0, 1, 4, 2, 3).reshape(input.shape[0], -1, _numel(counts))
    return out if batched else out.squeeze(0)


def fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1):
    """Adds the columns of (N, C * KH * KW, blocks) back into an image of `output_size`."""
    _needs_tensor(input, "fold", "input")
    if input.dim() not in (2, 3):
        raise RuntimeError("Expected 2D or 3D (batch mode) tensor for input with possibly 0 batch size and non-zero "
                           f"dimensions for input, but got: {list(input.shape)}")
    batched = input.dim() == 3
    if not batched:
        input = input.unsqueeze(0)
    lengths = _tuple_of(output_size, 2, "output_size")
    rows, counts, kernel = _block_rows(lengths, kernel_size, dilation, padding, stride)
    if input.shape[1] % _numel(kernel):
        raise RuntimeError("Expected size of input's dimension 1 to be divisible by the product of kernel_size, but got "
                           f"input.size(1)={input.shape[1]} and kernel_size={kernel}.")
    if input.shape[2] != _numel(counts):
        raise RuntimeError(f"Given output_size={lengths}, kernel_size={kernel}, expected size of input's dimension 2 to "
                           f"match the calculated number of sliding blocks {_numel(counts)}, but got {input.shape[2]}.")
    blocks = input.reshape(input.shape[0], -1, _numel(kernel), *counts).permute(0, 1, 3, 4, 2)
    out = _unwindow(blocks, rows, lengths)
    return out if batched else out.squeeze(0)


# ----------------------------------------------------------------------- pooling

def _pool_plan(input, kernel_size, stride, padding, dilation, ceil_mode, n, name):
    """The (kernel, stride, padding, number of windows) of a pooling, checked."""
    kernel = _tuple_of(kernel_size, n, "kernel_size")
    stride = kernel if stride is None or not isinstance(stride, int) and len(stride) == 0 else _tuple_of(stride, n, "stride")
    padding, dilation = _tuple_of(padding, n, "padding"), _tuple_of(dilation, n, "dilation")
    if min(kernel) <= 0 or min(stride) <= 0:
        raise RuntimeError(f"{name}: kernel size and stride should be greater than zero")
    if min(dilation) <= 0:
        raise RuntimeError(f"{name}: dilation should be greater than zero, but got {dilation}")
    if min(padding) < 0 or any(p > k // 2 for p, k in zip(padding, kernel)):
        raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={max(padding)}, "
                           f"kernel_size={max(kernel)} and dilation={max(dilation)}")
    counts = []
    for size, k, s, p, d in zip(input.shape[input.dim() - n:], kernel, stride, padding, dilation):
        count = (size + 2 * p - d * (k - 1) - 1 + (s - 1 if ceil_mode else 0)) // s + 1
        if ceil_mode and (count - 1) * s >= size + p:
            count -= 1
        counts.append(count)
    if min(counts) < 1:
        raise RuntimeError(f"Given input size: {list(input.shape[-n - 1:])}. Calculated output size: "
                           f"{[input.shape[-n - 1]] + counts}. Output size is too small")
    return kernel, stride, padding, dilation, counts


def _window_total(covered):
    return _running_total(covered) if covered.shape[-1] <= _SHORT_WINDOW else covered.sum(-1)


def _avg_pool(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override, n):
    name = f"avg_pool{n}d"
    if n == 2 and input.dim() < 3:
        raise IndexError(f"{name}: expected a 3-D or 4-D input, but got {input.dim()} dimension(s)")
    input, batched = _batched(input, n, name)
    if divisor_override == 0:
        raise RuntimeError("divisor must be not zero")
    if input.dtype not in (torch.int64, torch.float16, torch.float32, torch.float64):
        raise RuntimeError(f"\"{name}_out_frame\" not implemented for '{_type_name(input)}'")
    sizes = input.shape[2:]
    kernel, stride, padding, _, counts = _pool_plan(input, kernel_size, stride, padding, 1, ceil_mode, n, name)
    rows = [_window_rows(*line, 1) for line in zip(counts, kernel, sizes, stride, padding)]
    total = _window_total(_windows(input, rows))
    if divisor_override is not None:
        divisor = torch.tensor(divisor_override, dtype=input.dtype)
    else:
        divisor = torch.ones((), dtype=torch.int64)
        for axis, (size, k, s, p) in enumerate(zip(sizes, kernel, stride, padding)):
            spans = []
            for i in range(counts[axis]):
                begin = i * s - p
                end = min(begin + k, size + p)
                spans.append(end - begin if count_include_pad else min(end, size) - max(begin, 0))
            divisor = divisor * torch.tensor(spans).reshape([-1] + [1] * (n - 1 - axis))
        divisor = divisor.to(input.dtype)
    out = total / divisor if _is_float(input) else total.div(divisor, rounding_mode="trunc")
    return out if batched else out.squeeze(0)


def avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
    """The mean of each window of (N, C, L) or (C, L)."""
    _needs_tensor(input, "avg_pool1d", "input")
    return _avg_pool(input, kernel_size, stride, padding, ceil_mode, count_include_pad, None, 1)


def avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
               divisor_override=None):
    """The mean of each window of (N, C, H, W) or (C, H, W)."""
    _needs_tensor(input, "avg_pool2d", "input")
    return _avg_pool(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override, 2)


def avg_pool3d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
               divisor_override=None):
    """The mean of each window of (N, C, D, H, W) or (C, D, H, W)."""
    _needs_tensor(input, "avg_pool3d", "input")
    return _avg_pool(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override, 3)


def _largest(input, rows):
    """(the largest number each window covers, where it is in the flattened image), the first one on a tie."""
    # a position off the edge repeats one inside, so it can never win alone
    rows = [[[k if k is not None else next(j for j in row if j is not None) for k in row] for row in table]
            for table in rows]
    covered = _windows(input, rows)
    values, which = covered.max(-1)
    indexes, _ = _window_index(rows)
    flat = torch.zeros((), dtype=torch.int64)
    for index, length in zip(indexes, input.shape[input.dim() - len(rows):]):
        flat = flat * length + index
    flat = flat.reshape(*covered.shape[input.dim() - len(rows):]).expand(covered.shape)
    return values, flat.gather(-1, which.unsqueeze(-1)).squeeze(-1)


def _max_pool(input, kernel_size, stride, padding, dilation, ceil_mode, n):
    name = f"max_pool{n}d"
    input, batched = _batched(input, n, name)
    if input.dtype == torch.bool:
        raise RuntimeError(f"\"{name}\" not implemented for 'Bool'")
    kernel, stride, padding, dilation, counts = _pool_plan(
        input, kernel_size, stride, padding, dilation, ceil_mode, n, name)
    rows = [_window_rows(*line) for line in zip(counts, kernel, input.shape[2:], stride, padding, dilation)]
    values, places = _largest(input, rows)
    return (values, places) if batched else (values.squeeze(0), places.squeeze(0))


def max_pool1d_with_indices(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
                            return_indices=False):
    """max_pool1d and where each largest number was."""
    _needs_tensor(input, "max_pool1d_with_indices", "input")
    return _max_pool(input, kernel_size, stride, padding, dilation, ceil_mode, 1)


def max_pool2d_with_indices(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
                            return_indices=False):
    """max_pool2d and where each largest number was in the flattened image."""
    _needs_tensor(input, "max_pool2d_with_indices", "input")
    return _max_pool(input, kernel_size, stride, padding, dilation, ceil_mode, 2)


def max_pool3d_with_indices(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
                            return_indices=False):
    """max_pool3d and where each largest number was in the flattened volume."""
    return _max_pool(input, kernel_size, stride, padding, dilation, ceil_mode, 3)


def max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    """The largest number in each window of (N, C, L) or (C, L)."""
    _needs_tensor(input, "max_pool1d", "input")
    both = _max_pool(input, kernel_size, stride, padding, dilation, ceil_mode, 1)
    return both if return_indices else both[0]


def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    """The largest number in each window of (N, C, H, W) or (C, H, W)."""
    _needs_tensor(input, "max_pool2d", "input")
    both = _max_pool(input, kernel_size, stride, padding, dilation, ceil_mode, 2)
    return both if return_indices else both[0]


def max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    """The largest number in each window of (N, C, D, H, W) or (C, D, H, W)."""
    _needs_tensor(input, "max_pool3d", "input")
    both = _max_pool(input, kernel_size, stride, padding, dilation, ceil_mode, 3)
    return both if return_indices else both[0]


def _max_unpool(input, indices, kernel_size, stride, padding, output_size, n):
    kernel = _tuple_of(kernel_size, n, "kernel_size")
    stride = kernel if stride is None else _tuple_of(stride, n, "stride")
    padding = _tuple_of(padding, n, "padding")
    usual = [(size - 1) * s + k - 2 * p for size, s, k, p in zip(input.shape[-n:], stride, kernel, padding)]
    if indices.dtype != torch.int64:
        raise RuntimeError(f"elements in indices should be type int64 but got: {indices.dtype}")
    if input.shape != indices.shape:
        raise RuntimeError(f"Expected shape of indices to be same as that of the input tensor ({list(input.shape)}) "
                           f"but got indices tensor with shape: {list(indices.shape)}")
    if input.dim() not in (n + 1, n + 2):
        raise RuntimeError(f"Input to max_unpooling{n}d should be a {n + 1}d or {n + 2}d Tensor, "
                           f"but got a tensor with {input.dim()} dimensions")
    if output_size is None:
        sizes = usual
    else:
        sizes = [int(v) for v in output_size]
        if len(sizes) == n + 2:
            sizes = sizes[2:]
        if len(sizes) != n:
            raise ValueError(f"output_size should be a sequence containing {n} or {n + 2} elements, "
                             f"but it has a length of '{len(sizes)}'")
        for axis, (size, u, s) in enumerate(zip(sizes, usual, stride)):
            if not u - s < size < u + s:
                raise ValueError(f'invalid output_size "{sizes}" (dim {axis} must be between {u - s} and {u + s})')
    if min(sizes) < 0:
        raise ValueError(f"max_unpooling: output_size must contain non-negative spatial dimensions, but got {sizes}")
    lead = input.shape[:input.dim() - n]
    places = indices.reshape(*lead, -1)
    if places.numel() and not 0 <= int(places.min()) <= int(places.max()) < _numel(sizes):
        raise RuntimeError(f"Found an invalid max index: {int(places.max())} (output volumes are of size {sizes})")
    out = torch.zeros(*lead, _numel(sizes), dtype=input.dtype)
    return out.scatter(len(lead), places, input.reshape(*lead, -1)).reshape(*lead, *sizes)


def max_unpool1d(input, indices, kernel_size, stride=None, padding=0, output_size=None):
    """Zeros, with each number of `input` put back where max_pool1d found it."""
    return _max_unpool(input, indices, kernel_size, stride, padding, output_size, 1)


def max_unpool2d(input, indices, kernel_size, stride=None, padding=0, output_size=None):
    """Zeros, with each number of `input` put back where max_pool2d found it."""
    return _max_unpool(input, indices, kernel_size, stride, padding, output_size, 2)


def max_unpool3d(input, indices, kernel_size, stride=None, padding=0, output_size=None):
    """Zeros, with each number of `input` put back where max_pool3d found it."""
    return _max_unpool(input, indices, kernel_size, stride, padding, output_size, 3)


def _lp_pool(input, norm_type, kernel_size, stride, ceil_mode, n):
    if norm_type == 0:
        raise ValueError(f"norm_type must be a non-zero value, but got {norm_type}")
    if norm_type == _INF:
        return _max_pool(input.abs(), kernel_size, stride, 0, 1, ceil_mode, n)[0]
    if norm_type == -_INF:
        return -_max_pool(-input.abs(), kernel_size, stride, 0, 1, ceil_mode, n)[0]
    out = _avg_pool(input.pow(norm_type), kernel_size, stride, 0, ceil_mode, True, None, n)
    size = _numel(_tuple_of(kernel_size, n, "kernel_size"))
    return (torch.sign(out) * relu(torch.abs(out))).mul(size).pow(1.0 / norm_type)


def lp_pool1d(input, norm_type, kernel_size, stride=None, ceil_mode=False):
    """The p-norm of each window of (N, C, L), with p = `norm_type`."""
    return _lp_pool(input, norm_type, kernel_size, stride, ceil_mode, 1)


def lp_pool2d(input, norm_type, kernel_size, stride=None, ceil_mode=False):
    """The p-norm of each window of (N, C, H, W), with p = `norm_type`."""
    return _lp_pool(input, norm_type, kernel_size, stride, ceil_mode, 2)


def lp_pool3d(input, norm_type, kernel_size, stride=None, ceil_mode=False):
    """The p-norm of each window of (N, C, D, H, W), with p = `norm_type`."""
    return _lp_pool(input, norm_type, kernel_size, stride, ceil_mode, 3)


def _adaptive_rows(input, output_size, n, name):
    """For each output, the positions that go into it: near-equal, possibly overlapping parts of each dimension."""
    input, batched = _batched(input, n, name)
    if isinstance(output_size, int):
        wanted = (output_size,) * n
    else:
        wanted = tuple(output_size)
        if len(wanted) != n:
            raise RuntimeError(f"{name}: output_size must be {n}")
        wanted = tuple(size if w is None else int(w) for w, size in zip(wanted, input.shape[2:]))
    if min(wanted) < 0:
        raise RuntimeError(f"{name}: elements of output_size must be greater than or equal to 0")
    if 0 in input.shape[2:]:
        raise RuntimeError(f"{name}: Expected input to have non-zero size for non-batch dimensions, "
                           f"but input has sizes {list(input.shape)}")
    spans = [[(i * size // w, -(-(i + 1) * size // w)) for i in range(w)] for size, w in zip(input.shape[2:], wanted)]
    rows = []
    for line in spans:
        longest = max((end - begin for begin, end in line), default=0)
        rows.append([list(range(begin, end)) + [None] * (longest - end + begin) for begin, end in line])
    return input, batched, wanted, spans, rows


def _adaptive_avg_pool(input, output_size, n):
    name = f"adaptive_avg_pool{n}d"
    _needs_float(input, name)
    input, batched, wanted, spans, rows = _adaptive_rows(input, output_size, n, name)
    if wanted == (1,) * n:
        out = input.mean(tuple(range(2, n + 2)), keepdim=True)
    elif 0 in wanted:
        out = torch.zeros(*input.shape[:2], *wanted, dtype=input.dtype)
    else:
        out = _window_total(_windows(input, rows))
        for axis, line in enumerate(spans):
            size = torch.tensor([end - begin for begin, end in line], dtype=input.dtype)
            out = out / size.reshape([-1] + [1] * (n - 1 - axis))
    return out if batched else out.squeeze(0)


def adaptive_avg_pool1d(input, output_size):
    """The means of `output_size` near-equal parts of (N, C, L)."""
    _needs_tensor(input, "adaptive_avg_pool1d", "input")
    return _adaptive_avg_pool(input, output_size, 1)


def adaptive_avg_pool2d(input, output_size):
    """The means over an `output_size` grid of parts of (N, C, H, W); None keeps a dimension as it is."""
    return _adaptive_avg_pool(input, output_size, 2)


def adaptive_avg_pool3d(input, output_size):
    """The means over an `output_size` grid of parts of (N, C, D, H, W); None keeps a dimension as it is."""
    return _adaptive_avg_pool(input, output_size, 3)


def _adaptive_max_pool(input, output_size, n):
    name = f"adaptive_max_pool{n}d"
    _needs_float(input, name)
    input, batched, wanted, _, rows = _adaptive_rows(input, output_size, n, name)
    if 0 in wanted:
        shape = (*input.shape[:2], *wanted)
        values, places = torch.zeros(shape, dtype=input.dtype), torch.zeros(shape, dtype=torch.int64)
    else:
        values, places = _largest(input, rows)
    return (values, places) if batched else (values.squeeze(0), places.squeeze(0))


def adaptive_max_pool1d_with_indices(input, output_size, return_indices=False):
    """adaptive_max_pool1d and where each largest number was."""
    _needs_tensor(input, "adaptive_max_pool1d_with_indices", "input")
    return _adaptive_max_pool(input, output_size, 1)


def adaptive_max_pool2d_with_indices(input, output_size, return_indices=False):
    """adaptive_max_pool2d and where each largest number was in the flattened image."""
    return _adaptive_max_pool(input, output_size, 2)


def adaptive_max_pool3d_with_indices(input, output_size, return_indices=False):
    """adaptive_max_pool3d and where each largest number was in the flattened volume."""
    return _adaptive_max_pool(input, output_size, 3)


def adaptive_max_pool1d(input, output_size, return_indices=False):
    """The largest number in each of `output_size` near-equal parts of (N, C, L)."""
    _needs_tensor(input, "adaptive_max_pool1d", "input")
    both = _adaptive_max_pool(input, output_size, 1)
    return both if return_indices else both[0]


def adaptive_max_pool2d(input, output_size, return_indices=False):
    """The largest number in each part of an `output_size` grid over (N, C, H, W)."""
    both = _adaptive_max_pool(input, output_size, 2)
    return both if return_indices else both[0]


def adaptive_max_pool3d(input, output_size, return_indices=False):
    """The largest number in each part of an `output_size` grid over (N, C, D, H, W)."""
    both = _adaptive_max_pool(input, output_size, 3)
    return both if return_indices else both[0]


def _fractional_max_pool(input, kernel_size, output_size, output_ratio, samples, n):
    name = f"fractional_max_pool{n}d"
    if output_size is None and output_ratio is None:
        raise ValueError(f"{name} requires specifying either an output_size or an output_ratio")
    input, batched = _batched(input, n, name)
    sizes = input.shape[2:]
    if output_size is None:
        ratio = (output_ratio,) * n if isinstance(output_ratio, (int, float)) else tuple(output_ratio)
        if len(ratio) != n:
            raise ValueError(f"{name} requires output_ratio to either be a single number or {n} of them.")
        output_size = [int(size * r) for size, r in zip(sizes, ratio)]
    wanted, kernel = _tuple_of(output_size, n, "output_size"), _tuple_of(kernel_size, n, "kernel_size")
    if samples is None:
        samples = torch.rand(input.shape[0], input.shape[1], n, dtype=input.dtype)
    if any(w + k - 1 > size for w, k, size in zip(wanted, kernel, sizes)):
        raise RuntimeError(f"{name}(): pool size {kernel} too large relative to input size {tuple(sizes)}")

    single = _scalar_kit(torch.float32 if input.dtype == torch.float32 else torch.float64).r

    def starts(sample, size, want, k):
        if want == 1:
            return [size - k]
        pace = single(single(size - k) / single(want - 1))
        moved = [int(single(single(i + sample) * pace)) - int(single(sample * pace)) for i in range(want - 1)]
        return moved + [size - k]
    # the last dimension takes the first random number in 2-D; in 3-D they go in order
    order = (1, 0) if n == 2 else range(n)
    planes = []
    for line, numbers in zip(input.reshape(-1, *sizes).unbind(0), samples.reshape(-1, n).tolist()):
        rows = [[list(range(begin, begin + k)) for begin in starts(numbers[order[axis]], sizes[axis], wanted[axis], k)]
                for axis, k in enumerate(kernel)]
        planes.append(_largest(line, rows))
    values, places = (torch.stack(part).reshape(*input.shape[:2], *wanted) for part in zip(*planes))
    return (values, places) if batched else (values.squeeze(0), places.squeeze(0))


def fractional_max_pool2d_with_indices(input, kernel_size, output_size=None, output_ratio=None, return_indices=False,
                                       _random_samples=None):
    """fractional_max_pool2d and where each largest number was in the flattened image."""
    return _fractional_max_pool(input, kernel_size, output_size, output_ratio, _random_samples, 2)


def fractional_max_pool3d_with_indices(input, kernel_size, output_size=None, output_ratio=None, return_indices=False,
                                       _random_samples=None):
    """fractional_max_pool3d and where each largest number was in the flattened volume."""
    return _fractional_max_pool(input, kernel_size, output_size, output_ratio, _random_samples, 3)


def fractional_max_pool2d(input, kernel_size, output_size=None, output_ratio=None, return_indices=False,
                          _random_samples=None):
    """The largest number in windows whose places are drawn at random to give `output_size`."""
    both = _fractional_max_pool(input, kernel_size, output_size, output_ratio, _random_samples, 2)
    return both if return_indices else both[0]


def fractional_max_pool3d(input, kernel_size, output_size=None, output_ratio=None, return_indices=False,
                          _random_samples=None):
    """The largest number in boxes whose places are drawn at random to give `output_size`."""
    both = _fractional_max_pool(input, kernel_size, output_size, output_ratio, _random_samples, 3)
    return both if return_indices else both[0]


# ----------------------------------------------------------- padding and shuffling

def pad(input, pad, mode="constant", value=None):
    """`input` made wider (or, with negative sizes, narrower) from the last dimension back:
    `pad` is (before, after) for the last, then for the one before it, and so on."""
    _needs_tensor(input, "pad", "input")
    pad = [int(p) for p in pad]
    if len(pad) % 2:
        raise RuntimeError("Padding length must be divisible by 2")
    if len(pad) > 2 * input.dim():
        raise RuntimeError("Padding length should be less than or equal to two times the input dimension but got "
                           f"padding length {len(pad)} and input of dimension {input.dim()}")
    n = len(pad) // 2
    sides = [(input.dim() - 1 - k, pad[2 * k], pad[2 * k + 1]) for k in range(n)]
    if mode == "constant":
        for axis, before, after in sides:
            if input.shape[axis] + before + after < 0:
                raise RuntimeError(f"The input size {input.shape[axis]}, plus negative padding {before} and {after} "
                                   f"resulted in a negative output size, which is invalid. Check dimension {axis} of "
                                   "your input.")
        out = input
        for axis, before, after in sides:
            out = out.narrow(axis, max(-before, 0), out.shape[axis] - max(-before, 0) - max(-after, 0))
        for axis, before, after in sides:
            parts = [out]
            for size, place in ((before, 0), (after, len(parts))):
                if size > 0:
                    shape = list(out.shape)
                    shape[axis] = size
                    parts.insert(0 if place == 0 else len(parts),
                                 torch.full(shape, 0 if value is None else value, dtype=input.dtype))
            if len(parts) > 1:
                out = torch.cat(parts, axis)
        return out.clone() if out is input else out
    if mode not in ("reflect", "replicate", "circular"):
        raise NotImplementedError(f"Unrecognised padding mode {mode}")
    if value is not None and value != 0:
        raise RuntimeError(f'Padding mode "{mode}" doesn\'t take in value argument')
    if input.dim() not in (n + 1, n + 2) or n not in (1, 2, 3):
        raise NotImplementedError("Only 2D, 3D, 4D, 5D padding with non-constant padding are supported for now")
    if mode != "circular" and input.dtype == torch.bool:
        raise NotImplementedError(f"\"{mode} padding\" not implemented for 'Bool'")
    out = input
    for axis, before, after in sides:
        size = input.shape[axis]
        if size == 0:
            raise RuntimeError(f"Expected non-empty input for {mode} padding, but got {list(input.shape)}")
        if mode == "reflect" and max(before, after) >= size:
            raise RuntimeError("Argument #4: Padding size should be less than the corresponding input dimension, but got: "
                               f"padding ({before}, {after}) at dimension {axis} of input {list(input.shape)}")
        if mode == "circular" and max(before, after) > size:
            raise RuntimeError("Padding value causes wrapping around more than once.")
        if size + before + after < (0 if mode == "circular" else 1):
            raise RuntimeError(f"input (size {size}) is too small for padding ({before}, {after})")
        places = range(-before, size + after)
        if mode == "replicate":
            places = [min(max(k, 0), size - 1) for k in places]
        elif mode == "circular":                            # cut first, then go round what is left
            kept = range(max(-before, 0), size - max(-after, 0))
            places = [kept[k % len(kept)] for k in range(-max(before, 0), len(kept) + max(after, 0))]
        else:
            places = [size - 1 - abs(size - 1 - abs(k)) for k in places]
        out = out.index_select(axis, torch.tensor(places, dtype=torch.int64))
    return out


def pixel_shuffle(input, upscale_factor):
    """(..., C r r, H, W) as (..., C, H r, W r)."""
    _needs_tensor(input, "pixel_shuffle", "input")
    r = upscale_factor
    if input.dim() < 3:
        raise RuntimeError(f"pixel_shuffle expects input to have at least 3 dimensions, but got input with "
                           f"{input.dim()} dimension(s)")
    if r <= 0:
        raise RuntimeError(f"pixel_shuffle expects a positive upscale_factor, but got {r}")
    *lead, channels, height, width = input.shape
    if channels % (r * r):
        raise RuntimeError("pixel_shuffle expects its input's 'channel' dimension to be divisible by the square of "
                           f"upscale_factor, but input.size(-3)={channels} is not divisible by {r * r}")
    k = len(lead)
    return input.reshape(*lead, channels // (r * r), r, r, height, width).permute(
        *range(k + 1), k + 3, k + 1, k + 4, k + 2).reshape(*lead, channels // (r * r), height * r, width * r)


def pixel_unshuffle(input, downscale_factor):
    """(..., C, H r, W r) as (..., C r r, H, W): pixel_shuffle undone."""
    _needs_tensor(input, "pixel_unshuffle", "input")
    r = downscale_factor
    if input.dim() < 3:
        raise RuntimeError(f"pixel_unshuffle expects input to have at least 3 dimensions, but got input with "
                           f"{input.dim()} dimension(s)")
    if r <= 0:
        raise RuntimeError(f"pixel_unshuffle expects a positive downscale_factor, but got {r}")
    *lead, channels, height, width = input.shape
    if height % r or width % r:
        raise RuntimeError(f"pixel_unshuffle expects height and width to be divisible by downscale_factor, "
                           f"but {height} x {width} is not divisible by {r}")
    k = len(lead)
    return input.reshape(*lead, channels, height // r, r, width // r, r).permute(
        *range(k + 1), k + 2, k + 4, k + 1, k + 3).reshape(*lead, channels * r * r, height // r, width // r)


def channel_shuffle(input, groups):
    """(N, C, ...) with the channels of `groups` equal groups dealt out in turn."""
    _needs_tensor(input, "channel_shuffle", "input")
    if input.dim() <= 2:
        raise RuntimeError(f"channel_shuffle expects input with > 2 dims, but got input with sizes {list(input.shape)}")
    if groups <= 0:
        raise RuntimeError(f"Number of groups to divide channels in must be positive. Value of groups:{groups}")
    batch, channels = input.shape[:2]
    if channels % groups:
        raise RuntimeError(f"Number of channels must be divisible by groups. Got {channels} channels and {groups} groups.")
    return input.reshape(batch, groups, channels // groups, *input.shape[2:]).transpose(1, 2).reshape(input.shape)


def native_channel_shuffle(input, groups):
    """channel_shuffle."""
    _needs_tensor(input, "native_channel_shuffle", "input")
    return channel_shuffle(input, groups)


# -------------------------------------------------------------------- resampling

def _rounded(dtype):
    """Rounds a Python number to `dtype`."""
    return _scalar_kit(torch.float32 if dtype == torch.float32 else torch.float64).r


def _nearest_places(size, out, scale, exact):
    """Which position of `size` each of `out` positions copies; worked out in float32, as PyTorch does."""
    single = _scalar_kit(torch.float32).r
    pace = single(1.0 / scale) if scale else single(size / out)
    half = 0.5 if exact else 0.0
    return [min(int(_math.floor(single((i + half) * pace))), size - 1) for i in range(out)]


def _source_places(size, out, scale, align_corners, rounded):
    """Where each of `out` positions falls between the `size` positions of the source."""
    if align_corners:
        pace = rounded((size - 1) / (out - 1)) if out > 1 else 0.0
        return [rounded(i * pace) for i in range(out)]
    pace = rounded(1.0 / scale if scale else size / out)
    fma = _scalar_kit(torch.float64).fma
    return [rounded(fma(i + 0.5, pace, -0.5)) for i in range(out)]


def _linear_parts(size, out, scale, align_corners, rounded):
    """(positions, weights) of the two neighbours that each output mixes."""
    places, weights = [], []
    for at in _source_places(size, out, scale, align_corners, rounded):
        at = max(at, 0.0)
        low = min(int(at), size - 1)
        part = min(rounded(at - low), 1.0)
        places.append((low, min(low + 1, size - 1)))
        weights.append((rounded(1.0 - part), part))
    return places, weights


def _cubic_weights(t, a, rounded):
    """The four weights of cubic convolution for a point `t` past the second neighbour."""
    r, fma = rounded, _scalar_kit(torch.float64).fma
    near = lambda x: r(fma(r(r(fma(r(a + 2), x, -r(a + 3))) * x), x, 1))
    far = lambda x: r(fma(r(fma(r(fma(a, x, -r(5 * a))), x, r(8 * a))), x, -r(4 * a)))
    other = r(1.0 - t)
    return far(r(t + 1.0)), near(t), near(other), far(r(other + 1.0))


def _cubic_parts(size, out, scale, align_corners, rounded):
    """(positions, weights) of the four neighbours that each output mixes."""
    places, weights = [], []
    for at in _source_places(size, out, scale, align_corners, rounded):
        low = _math.floor(at)
        places.append(tuple(min(max(low + k, 0), size - 1) for k in (-1, 0, 1, 2)))
        weights.append(_cubic_weights(rounded(at - low), -0.75, rounded))
    return places, weights


def _mix(x, axis, places, weights):
    """Along `axis`, the weighted sum of the positions each output names, with fused
    steps: four are added from first to last, two by fusing the first into the second."""
    shape = [1] * x.dim()
    shape[axis] = len(places)
    column = lambda k: torch.tensor([w[k] for w in weights], dtype=x.dtype).reshape(shape)
    take = lambda k: x.index_select(axis, torch.tensor([p[k] for p in places], dtype=torch.int64))
    if len(places[0]) == 2:
        return _fused(take(0), column(0), take(1) * column(1))
    out = take(0) * column(0)
    for k in range(1, len(places[0])):
        out = _fused(take(k), column(k), out)
    return out


def _mix_corners(x, down, across):
    """The last two dimensions mixed at once: each output is its four corners
    times the products of their weights, fused in from the second corner on."""
    def corner(i, j):
        rows = torch.tensor([p[i] for p in down[0]], dtype=torch.int64)
        columns = torch.tensor([p[j] for p in across[0]], dtype=torch.int64)
        share = torch.tensor([w[i] for w in down[1]], dtype=x.dtype).unsqueeze(1) * torch.tensor(
            [w[j] for w in across[1]], dtype=x.dtype)
        return x.index_select(2, rows).index_select(3, columns), share
    value, share = corner(0, 1)
    out = value * share
    for i, j in ((0, 0), (1, 0), (1, 1)):
        value, share = corner(i, j)
        out = _fused(value, share, out)
    return out


def _smooth_filters(mode):
    """(half width, weight at x) of the filter that shrinks without aliasing."""
    def triangle(x):
        return max(0.0, 1.0 - abs(x))

    def cubic(x):
        x, a = abs(x), -0.5
        if x < 1:
            return ((a + 2) * x - (a + 3)) * x * x + 1
        return (((x - 5) * x + 8) * x - 4) * a if x < 2 else 0.0

    def lanczos(x):
        if x == 0:
            return 1.0
        turn = _math.pi * x
        return 3 * _math.sin(turn) * _math.sin(turn / 3) / (turn * turn) if abs(x) < 3 else 0.0
    return {"bilinear": (1.0, triangle), "bicubic": (2.0, cubic), "lanczos": (3.0, lanczos)}[mode]


def _smooth_matrix(size, out, scale, align_corners, mode, dtype):
    """The (out, size) matrix that resizes one dimension without aliasing."""
    if align_corners:
        pace = (size - 1) / (out - 1) if out > 1 else 0.0
    else:
        pace = 1.0 / scale if scale else size / out
    half, weight = _smooth_filters(mode)
    reach, tighter = (half * pace, 1.0 / pace) if pace >= 1 else (half, 1.0)
    rows = []
    for i in range(out):
        center = pace * (i + 0.5)
        begin = max(int(center - reach + 0.5), 0)
        end = min(int(center + reach + 0.5), size)
        line = [weight((k - center + 0.5) * tighter) for k in range(begin, end)]
        total = sum(line)
        rows.append([0.0] * begin + [w / total if total else w for w in line] + [0.0] * (size - end))
    return torch.tensor(rows, dtype=dtype)


def interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None, recompute_scale_factor=None,
                antialias=False):
    """(N, C, ...) resized to `size`, or by `scale_factor`, with the given way of reading between positions."""
    if mode in ("nearest", "area", "nearest-exact"):
        if align_corners is not None:
            raise ValueError("align_corners option can only be set with the interpolating modes: "
                             "linear | bilinear | bicubic | trilinear")
    align_corners = bool(align_corners)
    n = input.dim() - 2
    if size is not None and scale_factor is not None:
        raise ValueError("only one of size or scale_factor should be defined")
    if size is None and scale_factor is None:
        raise ValueError("either size or scale_factor should be defined")
    sizes = list(input.shape[2:])
    scales = [None] * n
    if size is not None:
        if isinstance(size, (list, tuple)):
            if len(size) != n:
                raise ValueError("Input and output must have the same number of spatial dimensions, but got input with "
                                 f"spatial dimensions of {sizes} and output size of {size}.")
            if not all(isinstance(k, int) or torch.is_tensor(k) and not _is_float(k) for k in size):
                raise TypeError("expected size to be one of int or Tuple[int] or Tuple[int, int] or Tuple[int, int, int], "
                                f"but got size with types {[type(k) for k in size]}")
            wanted = [int(k) for k in size]
        else:
            if not isinstance(size, int) and not (torch.is_tensor(size) and not _is_float(size)):
                raise TypeError(f"expected size to be one of int or Tuple[int], but got {type(size)}")
            wanted = [int(size)] * n
        if recompute_scale_factor:
            raise ValueError("recompute_scale_factor is not meaningful with an explicit size.")
    else:
        if isinstance(scale_factor, (list, tuple)):
            if len(scale_factor) != n:
                raise ValueError("Input and scale_factor must have the same number of spatial dimensions, but got input "
                                 f"with spatial dimensions of {sizes} and scale_factor of shape {scale_factor}.")
            scales = list(scale_factor)
        else:
            scales = [scale_factor] * n
        wanted = [int(_math.floor(length * s)) for length, s in zip(sizes, scales)]
        if recompute_scale_factor or mode == "area":
            scales = [None] * n
    if antialias and not (mode in ("bilinear", "bicubic", "lanczos") and input.dim() == 4):
        raise ValueError("Anti-alias option is restricted to bilinear, bicubic, and lanczos modes and requires a 4-D "
                         "tensor as input")
    needed = {"linear": 1, "bilinear": 2, "bicubic": 2, "lanczos": 2, "trilinear": 3}
    if n not in (1, 2, 3) or mode not in needed and mode not in ("nearest", "nearest-exact", "area") \
            or needed.get(mode, n) != n:
        raise NotImplementedError("Input Error: Only 3D, 4D and 5D input Tensors supported "
                                  f"(got {input.dim()}D) for the modes: nearest | linear | bilinear | bicubic | trilinear "
                                  f"| lanczos | area | nearest-exact (got {mode})")
    if mode == "lanczos" and align_corners:
        raise ValueError("Lanczos mode does not support align_corners=True")
    if mode == "lanczos" and not antialias:
        raise ValueError("Lanczos mode requires antialias=True")
    if mode == "area":
        return _adaptive_avg_pool(input, wanted, n)
    if min(sizes + wanted) <= 0:
        raise RuntimeError(f"Input and output sizes should be greater than 0, but got input ({sizes}) output ({wanted})")
    if mode in ("nearest", "nearest-exact"):
        out = input
        for axis in range(n):
            places = _nearest_places(sizes[axis], wanted[axis], scales[axis], mode != "nearest")
            out = out.index_select(axis + 2, torch.tensor(places, dtype=torch.int64))
        return out
    _needs_float(input, "compute_indices_weights_" + mode)
    if antialias:
        across = _smooth_matrix(sizes[1], wanted[1], scales[1], align_corners, mode, input.dtype)
        down = _smooth_matrix(sizes[0], wanted[0], scales[0], align_corners, mode, input.dtype)
        return torch.matmul(down, torch.matmul(input, across.t()))
    find = _cubic_parts if mode == "bicubic" else _linear_parts
    parts = [find(*line, align_corners, _rounded(input.dtype)) for line in zip(sizes, wanted, scales)]
    if mode == "bilinear":
        return _mix_corners(input, *parts)
    out = input
    for axis in reversed(range(n)):
        out = _mix(out, axis + 2, *parts[axis])
    return out


def upsample(input, size=None, scale_factor=None, mode="nearest", align_corners=None):
    """interpolate, under its old name."""
    _warnings.warn("`nn.functional.upsample` is deprecated. Use `nn.functional.interpolate` instead.", stacklevel=2)
    return interpolate(input, size, scale_factor, mode, align_corners)


def upsample_nearest(input, size=None, scale_factor=None):
    """interpolate with the nearest position."""
    _warnings.warn("`nn.functional.upsample_nearest` is deprecated. Use `nn.functional.interpolate` instead.", stacklevel=2)
    return interpolate(input, size, scale_factor, mode="nearest")


def upsample_bilinear(input, size=None, scale_factor=None):
    """interpolate with two-way linear mixing and aligned corners."""
    _warnings.warn("`nn.functional.upsample_bilinear` is deprecated. Use `nn.functional.interpolate` instead.", stacklevel=2)
    return interpolate(input, size, scale_factor, mode="bilinear", align_corners=True)


GRID_SAMPLE_INTERPOLATION_MODES = {"bilinear": 0, "nearest": 1, "bicubic": 2}
GRID_SAMPLE_PADDING_MODES = {"zeros": 0, "border": 1, "reflection": 2}
_CORNERS_WARNING = ("Default grid_sample and affine_grid behavior has changed to align_corners=False since 1.3.0. Please "
                    "specify align_corners=True if the old behavior is desired. See the documentation of grid_sample for "
                    "details.")


def _reflected(at, size, align_corners):
    """Positions bounced off both edges until they are inside."""
    if align_corners:
        low, span = 0.0, size - 1
    else:
        low, span = -0.5, size
    if span == 0:
        return torch.zeros_like(at)
    away = (at - low).abs()
    turns = torch.floor(away.detach() / (2 * span))
    rest = away - turns * (2 * span)
    inside = torch.minimum(rest, 2 * span - rest)
    return inside if align_corners else inside + low


def grid_sample(input, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
    """`input` read at the places `grid` names: its last dimension is (x, y) or (x, y, z), from -1 at one edge to 1 at the other."""
    _needs_tensor(input, "grid_sample", "input")
    if mode not in GRID_SAMPLE_INTERPOLATION_MODES:
        raise ValueError("nn.functional.grid_sample(): expected mode to be 'bilinear', 'nearest' or 'bicubic', "
                         f"but got: '{mode}'")
    if padding_mode not in GRID_SAMPLE_PADDING_MODES:
        raise ValueError("nn.functional.grid_sample(): expected padding_mode to be 'zeros', 'border', or 'reflection', "
                         f"but got: '{padding_mode}'")
    if align_corners is None:
        _warnings.warn(_CORNERS_WARNING, stacklevel=2)
        align_corners = False
    n = input.dim() - 2
    if input.dtype != grid.dtype:
        raise RuntimeError(f"grid_sampler(): expected input and grid to have same dtype, but input has {input.dtype} "
                           f"and grid has {grid.dtype}")
    if n not in (2, 3) or grid.dim() != n + 2:
        raise RuntimeError(f"grid_sampler(): expected 4D or 5D input and grid with same number of dimensions, but got "
                           f"input with sizes {list(input.shape)} and grid with sizes {list(grid.shape)}")
    if grid.shape[0] != input.shape[0] or grid.shape[-1] != n:
        raise RuntimeError(f"grid_sampler(): expected grid to have size {n} in last dimension and the batch size of input, "
                           f"but got input with sizes {list(input.shape)} and grid with sizes {list(grid.shape)}")
    if 0 in input.shape[1:]:
        raise RuntimeError(f"grid_sampler(): expected input to have non-empty spatial dimensions, "
                           f"but input has sizes {list(input.shape)}")
    batch, channels = input.shape[:2]
    sizes = list(input.shape[2:])
    flat = input.reshape(batch, channels, -1)
    whole = grid.shape[1:-1]
    spread = lambda t: t.reshape(batch, 1, *whole)

    def settle(at, size):
        if padding_mode == "border":
            return at.clamp(0, size - 1)
        if padding_mode == "reflection":
            return _reflected(at, size, align_corners).clamp(0, size - 1)
        return at

    def read(places):
        """The numbers at whole-numbered places, one tensor of them for each dimension."""
        position, inside = torch.zeros((), dtype=torch.int64), None
        for place, size in zip(places, sizes):
            here = (place >= 0) & (place <= size - 1)
            inside = here if inside is None else inside & here
            position = position * size + place.clamp(0, size - 1).long()
        picked = flat.gather(2, position.reshape(batch, 1, -1).expand(-1, channels, -1))
        return picked.reshape(batch, channels, *whole).masked_fill(~spread(inside), 0)

    spots = []
    for axis, size in enumerate(sizes):                     # the grid lists x (the last dimension) first
        c = grid[..., n - 1 - axis]
        at = (c + 1) * ((size - 1) / 2) if align_corners else (c + 1) * (size / 2) - 0.5
        spots.append(at if mode == "bicubic" else settle(at, size))
    if mode == "nearest":
        out = read([torch.round(at.detach()) for at in spots])
        if not grid.requires_grad:
            return out
        still = grid.masked_fill(torch.ones_like(grid).bool(), 0).sum(-1)       # a slope of zero, not none
        return _with_value(out + spread(still), out.detach())
    lows = [torch.floor(at.detach()) for at in spots]
    parts = [at - low for at, low in zip(spots, lows)]
    out = None
    if mode == "bilinear":
        for corner in _itertools.product((0, 1), repeat=n):
            share = None
            for part, side in zip(parts, corner):
                one = part if side else 1 - part
                share = one if share is None else share * one
            term = read([low + side for low, side in zip(lows, corner)]) * spread(share)
            out = term if out is None else out + term
        return out

    def cubic(t, a=-0.75):
        near = lambda x: ((a + 2) * x - (a + 3)) * x * x + 1
        far = lambda x: ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
        return far(t + 1), near(t), near(1 - t), far(2 - t)
    weights = [cubic(part) for part in parts]

    def mixed(axis, places):
        """The weighted sum over this dimension and the later ones, with the earlier ones at `places`."""
        if axis == n:
            return read(places)
        total = None
        for k in range(4):
            term = mixed(axis + 1, places + [settle(lows[axis] + (k - 1), sizes[axis])]) * spread(weights[axis][k])
            total = term if total is None else total + term
        return total
    return mixed(0, [])


def affine_grid(theta, size, align_corners=None):
    """The grid for grid_sample that reads an output of `size` through the matrices `theta`."""
    if align_corners is None:
        _warnings.warn(_CORNERS_WARNING, stacklevel=2)
        align_corners = False
    if not _is_float(theta):
        raise ValueError(f"Expected theta to have floating point type, but got {theta.dtype}")
    size = [int(k) for k in size]
    n = len(size) - 2
    if n not in (2, 3):
        raise NotImplementedError("affine_grid only supports 4D and 5D sizes, for 2D and 3D affine transforms, "
                                  f"respectively. Got size {size}.")
    if theta.dim() != 3 or tuple(theta.shape[1:]) != (n, n + 1):
        raise ValueError(f"Expected a batch of {n}D affine matrices of shape Nx{n}x{n + 1} for size {size}. "
                         f"Got {theta.shape}.")
    if align_corners and min(size[2:]) == 1:
        _warnings.warn("Since version 1.3.0, affine_grid behavior has changed for unit-size grids when "
                       "align_corners=True. This is not an intended use case of affine_grid. See the documentation of "
                       "affine_grid for details.", stacklevel=2)
    elif min(size) <= 0:
        raise ValueError(f"Expected non-zero, positive output size. Got {size}")
    whole = size[2:]
    columns = []
    for axis in reversed(range(n)):
        count = whole[axis]
        line = torch.linspace(-1, 1, count, dtype=theta.dtype) if count > 1 else torch.zeros(1, dtype=theta.dtype)
        if not align_corners:
            line = line * (count - 1) / count
        shape = [1] * n
        shape[axis] = count
        columns.append(line.reshape(shape).expand(whole))
    columns.append(torch.ones(whole, dtype=theta.dtype))
    points = torch.stack(columns, -1).reshape(1, -1, n + 1).expand(size[0], -1, -1)
    return torch.bmm(points, theta.transpose(1, 2)).reshape(size[0], *whole, n)


# ------------------------------------------------------------------ grouped matmul

def grouped_mm(mat_a, mat_b, *, offs=None, bias=None, out_dtype=None):
    """A matmul for each group of rows or columns that ends at `offs`, or for each matrix of two 3-D inputs."""
    _needs_tensor(mat_a, "grouped_mm", "mat_a")
    if out_dtype is not None and out_dtype != mat_a.dtype:
        raise RuntimeError("Non-matching between inputs and output dtype is not allowed")
    if bias is not None:
        raise RuntimeError("Bias not supported yet")
    for name, matrix in (("mat_a", mat_a), ("mat_b", mat_b)):
        if matrix.dtype not in _HALVES + (torch.float32,):
            raise RuntimeError(f"Expected {name} to be Float32, BFloat16 or Float16 matrix, got {_type_name(matrix)}")
        if matrix.shape[-1] * (4 if matrix.dtype == torch.float32 else 2) % 16:
            raise RuntimeError("strides should be multiple of 16 bytes")
    if mat_a.dim() == 3 and mat_b.dim() == 3:
        if offs is not None:
            raise RuntimeError("Can't have an offsets tensor when both tensors are 3D")
        return torch.bmm(mat_a, mat_b)
    if offs is None:
        raise RuntimeError("Must specify an offsets tensor if one tensor is 2D")
    if offs.dtype != torch.int32:
        raise RuntimeError("Offsets have to be int32")
    ends = offs.tolist()
    spans = list(zip([0] + ends[:-1], ends))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[b:e] @ mat_b[g] for g, (b, e) in enumerate(spans)])
    if mat_a.dim() == 3 and mat_b.dim() == 2:
        return torch.cat([mat_a[g] @ mat_b[:, b:e] for g, (b, e) in enumerate(spans)], 1)
    return torch.stack([mat_a[:, b:e] @ mat_b[b:e] for b, e in spans])


__all__ = [name for name, thing in list(globals().items())
           if not name.startswith("_") and (isinstance(thing, _types.FunctionType) or name.startswith("GRID_SAMPLE"))]
