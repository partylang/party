"""torch.nn.init: ways to fill a new weight.

Each function fills the tensor it is given and returns it. The random ones make the same draws, in the
same order, as PyTorch's, so one seed gives one set of weights in both.
"""
import math
import os as _os
import warnings

if _os.environ.get("PARTY_TORCH_ON") == "torch":
    import torch                    # for developing and checking this file against PyTorch itself
else:
    import party.torch as torch     # what it runs on in the cup

__all__ = [
    "calculate_gain", "uniform_", "normal_", "trunc_normal_", "constant_", "ones_", "zeros_", "eye_",
    "dirac_", "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_", "orthogonal_",
    "sparse_", "uniform", "normal", "constant", "eye", "dirac", "xavier_uniform", "xavier_normal",
    "kaiming_uniform", "kaiming_normal", "orthogonal", "sparse",
]

_LINEAR = ("linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d")


def calculate_gain(nonlinearity, param=None):
    """How much wider than usual to draw weights that feed this nonlinearity."""
    if nonlinearity in _LINEAR or nonlinearity == "sigmoid":
        return 1
    if nonlinearity == "tanh":
        return 5.0 / 3
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "selu":
        return 3.0 / 4
    if nonlinearity == "leaky_relu":
        slope = 0.01 if param is None else param
        if isinstance(slope, bool) or not isinstance(slope, (int, float)):
            raise ValueError(f"negative_slope {param} not a valid number")
        return math.sqrt(2.0 / (1 + slope ** 2))
    raise ValueError(f"Unsupported nonlinearity {nonlinearity}")


# ---- plain fills ---------------------------------------------------------------------------------

def uniform_(tensor, a=0.0, b=1.0, generator=None):
    """Numbers drawn evenly from a up to b."""
    with torch.no_grad():
        return tensor.uniform_(a, b, generator=generator)


def normal_(tensor, mean=0.0, std=1.0, generator=None):
    """Numbers drawn from the bell curve with this mean and spread."""
    with torch.no_grad():
        return tensor.normal_(mean, std, generator=generator)


def constant_(tensor, val):
    """The same number everywhere."""
    with torch.no_grad():
        return tensor.fill_(val)


def ones_(tensor):
    """Ones everywhere."""
    return constant_(tensor, 1.0)


def zeros_(tensor):
    """Zeros everywhere."""
    with torch.no_grad():
        return tensor.zero_()


def eye_(tensor):
    """The identity matrix, cut or padded to the tensor's shape."""
    if tensor.dim() != 2:
        raise ValueError("Only tensors with 2 dimensions are supported")
    with torch.no_grad():
        return tensor.copy_(torch.eye(*tensor.shape, dtype=tensor.dtype))


def dirac_(tensor, groups=1):
    """A convolution weight that passes its input channels through unchanged."""
    if tensor.dim() not in (3, 4, 5):
        raise ValueError("Only tensors with 3, 4, or 5 dimensions are supported")
    sizes = tuple(tensor.shape)
    if sizes[0] % groups != 0:
        raise ValueError("dim 0 must be divisible by groups")
    per_group = sizes[0] // groups
    centre = tuple(size // 2 for size in sizes[2:])
    with torch.no_grad():
        tensor.zero_()
        for group in range(groups):
            for channel in range(min(per_group, sizes[1])):
                tensor[(group * per_group + channel, channel) + centre] = 1
    return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0, generator=None):
    """Bell-curve numbers, with any that fall outside a to b drawn again."""
    if mean < a - 2 * std or mean > b + 2 * std:
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.", stacklevel=2)

    def below(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    with torch.no_grad():
        if below((b - mean) / std) - below((a - mean) / std) > 0.3:
            _redraw_outside(tensor, mean, std, a, b, generator)
        else:
            _accept_or_redraw(tensor, mean, std, a, b, generator)
    return tensor


def _redraw_outside(tensor, mean, std, a, b, generator):
    """Draw from the bell curve until nothing is left outside the bounds."""
    low, high = tensor.new_tensor(a).item(), tensor.new_tensor(b).item()
    kept = tensor.normal_(mean, std, generator=generator)
    outside = (kept < low) | (kept > high)
    while outside.any():
        again = torch.empty_like(kept).normal_(mean, std, generator=generator)
        kept = torch.where(outside, again, kept)
        outside = (kept < low) | (kept > high)
    if kept is not tensor:
        tensor.copy_(kept)


def _accept_or_redraw(tensor, mean, std, a, b, generator):
    """For bounds far out on the curve: draw evenly, and keep each draw as often as the curve says."""
    peak = -0.5 * ((max(a, min(mean, b)) - mean) / std) ** 2
    draw, chance = torch.empty_like(tensor), torch.empty_like(tensor)

    def refused(values):
        height = values.clone().sub_(mean).div_(std).pow_(2).mul_(-0.5).sub_(peak)
        return chance.uniform_(generator=generator).log_() > height

    kept = tensor.uniform_(a, b, generator=generator)
    waiting = refused(kept)
    while waiting.any():
        draw.uniform_(a, b, generator=generator)
        kept = torch.where(waiting, draw, kept)
        waiting = waiting & refused(draw)
    if kept is not tensor:
        tensor.copy_(kept)


# ---- fills scaled by the size of the layer -------------------------------------------------------

def _calculate_fan_in_and_fan_out(tensor):
    """How many numbers feed each output of a weight, and how many each input feeds."""
    if tensor.dim() < 2:
        raise ValueError("Fan in and fan out can not be computed for tensor with fewer than 2 dimensions")
    field = math.prod(tensor.shape[2:])
    return tensor.shape[1] * field, tensor.shape[0] * field


def _calculate_correct_fan(tensor, mode):
    """The one of the two fans that `mode` names."""
    mode = mode.lower()
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"Mode {mode} not supported, please use one of ['fan_in', 'fan_out']")
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    return fan_in if mode == "fan_in" else fan_out


def _xavier_std(tensor, gain):
    return gain * math.sqrt(2.0 / float(sum(_calculate_fan_in_and_fan_out(tensor))))


def xavier_uniform_(tensor, gain=1.0, generator=None):
    """Even draws, as wide as keeps signals the same size forwards and backwards (Glorot)."""
    bound = math.sqrt(3.0) * _xavier_std(tensor, gain)
    return uniform_(tensor, -bound, bound, generator)


def xavier_normal_(tensor, gain=1.0, generator=None):
    """Bell-curve draws, as wide as keeps signals the same size forwards and backwards (Glorot)."""
    return normal_(tensor, 0.0, _xavier_std(tensor, gain), generator)


def _kaiming_std(tensor, a, mode, nonlinearity):
    """The spread for a Kaiming fill, or None for a tensor that holds nothing."""
    if 0 in tensor.shape:
        warnings.warn("Initializing zero-element tensors is a no-op", stacklevel=3)
        return None
    fan = _calculate_correct_fan(tensor, mode)
    return calculate_gain(nonlinearity, a) / math.sqrt(fan)


def kaiming_uniform_(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu", generator=None):
    """Even draws, as wide as suits the nonlinearity that follows (He)."""
    std = _kaiming_std(tensor, a, mode, nonlinearity)
    if std is None:
        return tensor
    bound = math.sqrt(3.0) * std
    return uniform_(tensor, -bound, bound, generator)


def kaiming_normal_(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu", generator=None):
    """Bell-curve draws, as wide as suits the nonlinearity that follows (He)."""
    std = _kaiming_std(tensor, a, mode, nonlinearity)
    return tensor if std is None else normal_(tensor, 0, std, generator)


def orthogonal_(tensor, gain=1, generator=None):
    """Rows (or columns, whichever are fewer) at right angles to each other, each `gain` long."""
    if tensor.dim() < 2:
        raise ValueError("Only tensors with 2 or more dimensions are supported")
    if tensor.numel() == 0:
        return tensor
    rows = tensor.shape[0]
    cols = tensor.numel() // rows
    with torch.no_grad():
        drawn = torch.empty((rows, cols), dtype=tensor.dtype).normal_(0, 1, generator=generator)
        q = _orthonormal(drawn.t() if rows < cols else drawn)
        if rows < cols:
            q = q.t()
        tensor.copy_(q.reshape(tensor.shape).to(tensor.dtype))
        tensor.mul_(gain)
    return tensor


def _orthonormal(a):
    """Q of a = QR for a tall `a`, with R's diagonal positive, which leaves one answer only.

    Worked in float64 with Householder reflections.
    """
    r = a.double().clone()
    rows, cols = r.shape
    mirrors = []
    for k in range(min(rows - 1, cols)):
        v = r[k:, k].clone()
        length = v.norm().item()
        if length == 0.0:
            mirrors.append(None)
            continue
        v[0] += math.copysign(length, v[0].item())
        v /= v.norm()
        r[k:, k:] = r[k:, k:] - 2.0 * torch.outer(v, v @ r[k:, k:])
        mirrors.append(v)
    q = torch.eye(rows, cols, dtype=torch.float64)
    for k in reversed(range(len(mirrors))):
        v = mirrors[k]
        if v is not None:
            q[k:, k:] = q[k:, k:] - 2.0 * torch.outer(v, v @ q[k:, k:])
    along = torch.arange(cols)
    return q * r[along, along].sign()


def sparse_(tensor, sparsity, std=0.01, generator=None):
    """Bell-curve numbers, with the given share of each column set to zero."""
    if tensor.dim() != 2:
        raise ValueError("Only tensors with 2 dimensions are supported")
    rows, cols = tensor.shape
    zeros = math.ceil(sparsity * rows)
    with torch.no_grad():
        tensor.normal_(0, std, generator=generator)
        for col in range(cols):
            tensor[torch.randperm(rows)[:zeros], col] = 0
    return tensor


# ---- the old names, without the underscore -------------------------------------------------------

def _old_name(fill):
    new = fill.__name__
    old = new[:-1]

    def deprecated(*args, **kwargs):
        warnings.warn(f"`nn.init.{old}` is now deprecated in favor of `nn.init.{new}`.", FutureWarning,
                      stacklevel=2)
        return fill(*args, **kwargs)

    deprecated.__name__ = old
    deprecated.__doc__ = f"The old name of {new}."
    return deprecated


uniform = _old_name(uniform_)
normal = _old_name(normal_)
constant = _old_name(constant_)
eye = _old_name(eye_)
dirac = _old_name(dirac_)
xavier_uniform = _old_name(xavier_uniform_)
xavier_normal = _old_name(xavier_normal_)
kaiming_uniform = _old_name(kaiming_uniform_)
kaiming_normal = _old_name(kaiming_normal_)
orthogonal = _old_name(orthogonal_)
sparse = _old_name(sparse_)
