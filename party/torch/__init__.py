"""party.torch: the part of PyTorch's interface that Party has, on Party's own engine.

    import party.torch as torch
    import party.torch.nn as nn
    import party.torch.nn.functional as F

A program written for PyTorch that keeps to what is here runs with those
three lines changed and nothing else. Tensors, their operations, the
gradients and the optimizers are in _core.py, which is Python that Party
compiles when this package is first imported: the arithmetic runs as machine
code and the matrix products on Accelerate. What is in this file is the
Python on top, where PyTorch's own behaviour is ordinary Python behaviour:
modules that find their parameters, slices, shapes as tuples.

Numbers are 64-bit floats whatever dtype is asked for (PyTorch's default is
32-bit), so results agree with PyTorch's to rounding. What is not here raises
an error that says so; nothing is silently different.
"""
import os

from .. import __version__ as _party_version
from .. import accel as _accel

_core = _accel.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_core.py"))

__version__ = _party_version + "+party"
float64 = double = "float64"
float32 = float = "float32"
int64 = long = "int64"
bool = "bool"
_WHOLE = (int64, bool)


def _unsupported(what):
    return NotImplementedError(f"party.torch does not have {what} yet")


class Tensor:
    __slots__ = ("_h", "_shape", "dtype", "__weakref__")

    def __init__(self, handle, dtype=float64):
        self._h, self._shape, self.dtype = handle, None, dtype

    def __del__(self):
        try:
            _core.free(self._h)
        except Exception:       # the interpreter is shutting down
            pass

    # ---- what it is ----------------------------------------------------------
    @property
    def shape(self):
        if self._shape is None:
            self._shape = tuple(_core.shape_of(self._h))
        return self._shape

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def dim(self):
        return len(self.shape)

    ndim = property(dim)

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of a 0-d tensor")
        return self.shape[0]

    @property
    def requires_grad(self):
        return _core.needs_of(self._h)

    @requires_grad.setter
    def requires_grad(self, value):
        _core.set_needs(self._h, builtins_bool(value))

    def requires_grad_(self, value=True):
        self.requires_grad = value
        return self

    @property
    def grad(self):
        g = _core.grad_of(self._h)
        return Tensor(_core.new(g, list(self.shape), False)) if g else None

    def item(self):
        if self.numel() != 1:
            raise ValueError("only a tensor of one number can be turned into a Python number")
        value = _core.item(self._h)
        return int(value) if self.dtype in _WHOLE else value

    def __float__(self):
        return builtins_float(_core.item(self._h))

    def __int__(self):
        return int(_core.item(self._h))

    __index__ = __int__

    def __bool__(self):
        return self.item() != 0

    def tolist(self):
        flat = _core.data_of(self._h)
        if self.dtype in _WHOLE:
            flat = [int(x) for x in flat]

        def nest(shape, at):
            if not shape:
                return flat[at], at + 1
            out = []
            for _ in range(shape[0]):
                part, at = nest(shape[1:], at)
                out.append(part)
            return out, at

        return nest(self.shape, 0)[0]

    def __repr__(self):
        text = repr(self.tolist())
        return f"tensor({text if len(text) < 400 else text[:400] + ' ...'})"

    def detach(self):
        return Tensor(_core.new(_core.data_of(self._h), list(self.shape), False), self.dtype)

    clone = detach

    def backward(self):
        if self.numel() != 1:
            raise RuntimeError("grad can be implicitly created only for scalar outputs")
        _core.backward(self._h)

    def to(self, *args, **kwargs):
        return self

    cpu = double = to

    # ---- arithmetic ----------------------------------------------------------
    def _with(self, other, op):
        if not isinstance(other, Tensor):
            raise TypeError(f"a tensor and {type(other).__name__} cannot be combined")
        a, b = (self, other) if self.numel() >= other.numel() else (other, self)
        if b.shape and a.shape[len(a.shape) - len(b.shape):] != b.shape:
            raise _unsupported(f"broadcasting of {tuple(self.shape)} with {tuple(other.shape)} (one must be the last dimensions of the other)")
        return Tensor(op(a._h, b._h))

    def __add__(self, other):
        if isinstance(other, (int, builtins_float)):
            return Tensor(_core.shift(self._h, builtins_float(other)))
        return self._with(other, _core.add)

    __radd__ = __add__

    def __neg__(self):
        return Tensor(_core.scale(self._h, -1.0))

    def __sub__(self, other):
        if isinstance(other, (int, builtins_float)):
            return Tensor(_core.shift(self._h, -builtins_float(other)))
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, (int, builtins_float)):
            return Tensor(_core.scale(self._h, builtins_float(other)))
        return self._with(other, _core.mul)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, (int, builtins_float)):
            return Tensor(_core.scale(self._h, 1.0 / other))
        raise _unsupported("division by a tensor")

    def __pow__(self, power):
        if not isinstance(power, int) or power < 1:
            raise _unsupported("powers other than whole numbers from 1 up")
        out = self
        for _ in range(power - 1):
            out = out * self
        return out

    def __matmul__(self, other):
        if self.dim() < 2 or other.dim() < 2 or self.shape[:-2] != other.shape[:-2]:
            raise _unsupported(f"@ of {tuple(self.shape)} and {tuple(other.shape)} (both need the same leading dimensions)")
        return Tensor(_core.matmul(self._h, other._h))

    matmul = __matmul__

    # ---- shapes --------------------------------------------------------------
    def _filled(self, shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = [int(d) for d in shape]
        if shape.count(-1) > 1:
            raise RuntimeError("only one dimension can be inferred")
        if -1 in shape:
            known = 1
            for d in shape:
                if d != -1:
                    known *= d
            shape[shape.index(-1)] = self.numel() // known if known else 0
        return shape

    def view(self, *shape):
        return Tensor(_core.view(self._h, self._filled(shape)), self.dtype)

    reshape = view

    def flatten(self):
        return self.view(-1)

    def permute(self, *dims):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        return Tensor(_core.permute(self._h, [d % self.dim() for d in dims]), self.dtype)

    def transpose(self, first, second):
        order = list(range(self.dim()))
        first, second = first % self.dim(), second % self.dim()
        order[first], order[second] = order[second], order[first]
        return Tensor(_core.permute(self._h, order), self.dtype)

    @property
    def T(self):
        return self.transpose(0, 1)

    def contiguous(self):
        return self

    def unsqueeze(self, dim):
        shape = list(self.shape)
        shape.insert(dim % (self.dim() + 1), 1)
        return self.view(shape)

    def squeeze(self, dim=None):
        shape = [d for i, d in enumerate(self.shape) if not (d == 1 and (dim is None or i == dim % self.dim()))]
        return self.view(shape)

    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        if len(index) > self.dim():
            raise IndexError("too many indices for this tensor")
        out, handle, dim, dropped = self, self._h, 0, []
        shape = list(self.shape)
        for part in index:
            if isinstance(part, slice):
                start, stop, step = part.indices(shape[dim])
                if step != 1:
                    raise _unsupported("slices with a step")
                if (start, stop) != (0, shape[dim]):
                    out = Tensor(_core.narrow(out._h, dim, start, max(0, stop - start)), self.dtype)
                    shape[dim] = max(0, stop - start)
            elif isinstance(part, (int, Tensor)):
                at = int(part)
                if not -shape[dim] <= at < shape[dim]:
                    raise IndexError(f"index {at} is out of bounds for dimension {dim} with size {shape[dim]}")
                out = Tensor(_core.narrow(out._h, dim, at % shape[dim], 1), self.dtype)
                shape[dim] = 1
                dropped.append(dim)
            else:
                raise _unsupported(f"indexing with {type(part).__name__}")
            dim += 1
        if dropped:
            out = out.view([d for i, d in enumerate(shape) if i not in dropped])
        return out

    # ---- functions that are also methods ---------------------------------------
    def masked_fill(self, mask, value):
        if mask.shape and self.shape[len(self.shape) - len(mask.shape):] != mask.shape:
            raise _unsupported(f"a mask of {tuple(mask.shape)} on {tuple(self.shape)} (it must be the last dimensions)")
        return Tensor(_core.masked_fill(self._h, mask._h, builtins_float(value)))

    def softmax(self, dim=-1):
        if dim % self.dim() != self.dim() - 1:
            return self.transpose(dim, -1).softmax(-1).transpose(dim, -1)
        return Tensor(_core.softmax(self._h))

    def relu(self):
        return Tensor(_core.relu(self._h))

    def sum(self):
        ones_ = Tensor(_core.full([self.numel(), 1], 1.0, False))
        return (self.view(1, -1) @ ones_).view([])

    def mean(self):
        return self.sum() * (1.0 / self.numel())


import builtins as _builtins                                    # this module's own `float` and `bool` are dtypes

builtins_float, builtins_bool = _builtins.float, _builtins.bool


class _NoGrad:
    """`with torch.no_grad():`, and `@torch.no_grad()` over a function."""

    def __enter__(self):
        self.was = _core.grad_mode(False)

    def __exit__(self, *exc):
        _core.grad_mode(self.was)
        return False

    def __call__(self, fn):
        def wrapped(*args, **kwargs):
            with _NoGrad():
                return fn(*args, **kwargs)
        return wrapped


def no_grad():
    return _NoGrad()


def manual_seed(n):
    _core.seed(int(n))


def set_default_dtype(dtype):
    pass        # every float here is 64 bits


def get_num_threads():
    return 1


def _flat(data):
    """A nested list's numbers in row order, and its shape."""
    if isinstance(data, Tensor):
        return _core.data_of(data._h), list(data.shape)
    if not isinstance(data, (list, tuple)):
        return [builtins_float(data)], []
    if not data:
        return [], [0]
    numbers, shape = [], None
    for part in data:
        got, inner = _flat(part)
        if shape is None:
            shape = inner
        elif shape != inner:
            raise ValueError("the rows of the list are not all of one shape")
        numbers += got
    return numbers, [len(data)] + shape


def _whole(data):
    while isinstance(data, (list, tuple)) and data:
        data = data[0]
    return isinstance(data, builtins_bool) and bool or isinstance(data, int) and int64 or float64


def tensor(data, dtype=None, requires_grad=False):
    numbers, shape = _flat(data)
    return Tensor(_core.new(numbers, shape, builtins_bool(requires_grad)), dtype or _whole(data))


def _shape(shape):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = shape[0]
    return [int(d) for d in shape]


def zeros(*shape, dtype=float64, requires_grad=False):
    return Tensor(_core.full(_shape(shape), 0.0, requires_grad), dtype)


def ones(*shape, dtype=float64, requires_grad=False):
    return Tensor(_core.full(_shape(shape), 1.0, requires_grad), dtype)


def full(shape, value, dtype=float64):
    return Tensor(_core.full(_shape((shape,)), builtins_float(value), False), dtype)


def rand(*shape, requires_grad=False):
    return Tensor(_core.uniform(_shape(shape), 0.0, 1.0, requires_grad))


def randn(*shape, requires_grad=False):
    return Tensor(_core.normal(_shape(shape), 1.0, requires_grad))


def arange(*args, dtype=int64):
    numbers = [builtins_float(x) for x in range(*[int(a) for a in args])]
    return Tensor(_core.new(numbers, [len(numbers)], False), dtype)


def triu(t, diagonal=0):
    rows, cols = t.shape[-2], t.shape[-1]
    if t.dim() != 2:
        raise _unsupported("triu of more than two dimensions")
    flat = _core.data_of(t._h)
    kept = [flat[r * cols + c] if c - r >= diagonal else 0.0 for r in range(rows) for c in range(cols)]
    return Tensor(_core.new(kept, [rows, cols], False), t.dtype)


def tril(t, diagonal=0):
    rows, cols = t.shape[-2], t.shape[-1]
    if t.dim() != 2:
        raise _unsupported("tril of more than two dimensions")
    flat = _core.data_of(t._h)
    kept = [flat[r * cols + c] if c - r <= diagonal else 0.0 for r in range(rows) for c in range(cols)]
    return Tensor(_core.new(kept, [rows, cols], False), t.dtype)


def stack(tensors, dim=0):
    if dim != 0:
        raise _unsupported("stack along a dimension other than the first")
    tensors = list(tensors)
    if any(t.shape != tensors[0].shape for t in tensors):
        raise RuntimeError("stack expects each tensor to be equal size")
    return Tensor(_core.stack([t._h for t in tensors]), tensors[0].dtype)


def randint(low, high=None, size=None):
    if size is None:
        low, high, size = 0, low, high
    shape = _shape((size,))
    count = 1
    for d in shape:
        count *= d
    return Tensor(_core.new([builtins_float(x) for x in _core.randint(int(low), int(high), count)], shape, False), int64)


def multinomial(weights, num_samples=1):
    if weights.dim() != 1 or num_samples != 1:
        raise _unsupported("multinomial of more than one sample, or of more than one row")
    return Tensor(_core.new([builtins_float(_core.multinomial(weights._h))], [1], False), int64)


def relu(t):
    return t.relu()


def softmax(t, dim=-1):
    return t.softmax(dim)


def matmul(a, b):
    return a @ b


def is_tensor(x):
    return isinstance(x, Tensor)


from . import nn, optim     # noqa: E402  (they need Tensor)
