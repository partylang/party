"""party.torch: the PyTorch cup. PyTorch's interface (on the CPU), on Party's own arrays.

    import party.torch as torch
    import party.torch.nn as nn
    import party.torch.nn.functional as F

A program written for PyTorch runs with those lines changed and nothing else,
as far as what it uses is here. Nothing of PyTorch is used or needed.

The tensor and its gradients are in _tensor.py and _ops.py, on the array type
of party.numpy, whose loops are native. torch.nn, the optimizers, the data
loaders and the random numbers are Python on top, each in a file of its own.

What is not here raises an error that says so; nothing is silently different.
"""
import sys as _sys

if _sys.version_info < (3, 11):
    raise ImportError("party.torch needs Python 3.11 or newer, and this is Python %d.%d. Apple's python3 is 3.9: install a newer one "
                      "from python.org or with `brew install python`. (The compiler itself runs on 3.9.)" % _sys.version_info[:2])

import builtins as _b
import ctypes as _ctypes
import os as _os
import sys as _sys

from . import _ops, _print, _rng, _tensor, torch_version
from ._ops import *                 # noqa: F401,F403
from ._tensor import (Size, Tensor, bfloat16, complex32, complex64, complex128, device, dtype, enable_grad, float16, float32, float64, get_default_dtype,     # noqa: F401
                      int8, int16, int32, int64, is_grad_enabled, no_grad, promote_types, result_type, set_default_dtype, set_grad_enabled, uint8, uint16,
                      uint32, uint64)
from ._print import set_printoptions        # noqa: F401

__version__ = torch_version.TorchVersion("2.15.0+party")          # the PyTorch this follows (programs ask)

# the names of both files, as PyTorch has them at the top: torch.add, torch.sum ...
for _module in (_tensor, _ops):
    for _name, _value in vars(_module).items():
        if not _name.startswith("_") and type(_value) is type(_ops.sum) and _value.__module__.startswith("party.torch"):
            globals()[_name] = _value
del _module, _name, _value

pi, e, inf, nan, newaxis = _ops.pi, _ops.e, _ops.inf, _ops.nan, None
half, double, long, short, cfloat, cdouble = float16, float64, int64, int16, complex64, complex128
inference_mode = _tensor.inference_mode
strided, contiguous_format, preserve_format, channels_last = "torch.strided", "torch.contiguous_format", "torch.preserve_format", "torch.channels_last"


def is_tensor(obj):
    return isinstance(obj, Tensor)


def numel(input):
    return input.numel()


def is_floating_point(input):
    return input.is_floating_point()


def is_complex(input):
    return input.is_complex()


def clone(input, *, memory_format=None):
    return input.clone()


def detach(input):
    return input.detach()


def can_cast(from_, to):
    return from_.category <= to.category


# a kind of float: digits of the fraction, the smallest normal power of two, the largest one, and what is missing from the largest number
_FLOAT_KINDS = {"float16": (10, -14, 15, 1), "bfloat16": (7, -126, 127, 1), "float32": (23, -126, 127, 1), "float64": (52, -1022, 1023, 1), "float8_e4m3fn": (3, -6, 8, 2),
                "float8_e4m3fnuz": (3, -7, 7, 1), "float8_e5m2": (2, -14, 15, 1), "float8_e5m2fnuz": (2, -15, 15, 1), "float8_e8m0fnu": (0, -127, 127, 1)}


class finfo:
    """What a dtype of floats can hold: `max`, `min`, `eps`, `tiny`, `smallest_normal`, `resolution`, `bits` and `dtype` (its name)."""

    def __init__(self, type=None):
        type = type or get_default_dtype()
        if type.category < 2:
            raise TypeError(f"torch.finfo() requires a floating point input type. Use torch.iinfo to handle '{type.name}'")
        self.dtype = {"complex64": "float32", "complex128": "float64", "complex32": "float16"}.get(type.name, type.name)
        digits, low, high, less = _FLOAT_KINDS[self.dtype]
        self.bits = type.itemsize * 8 // (2 if type.category == 3 else 1)
        self.eps, self.tiny = 2.0 ** -digits, 2.0 ** low
        self.smallest_normal, self.max = self.tiny, (2.0 - less * 2.0 ** -digits) * 2.0 ** high
        if self.dtype == "float8_e8m0fnu":          # powers of two, and nothing below zero
            self.max = 2.0 ** high
        self.min = self.tiny if self.dtype == "float8_e8m0fnu" else -self.max
        self.resolution = {"float64": 1e-15, "float32": 1e-06, "bfloat16": 0.01, "float16": 0.001}.get(self.dtype, 1.0)

    def __repr__(self):
        return (f"finfo(resolution={self.resolution:g}, min={self.min:g}, max={self.max:g}, eps={self.eps:g}, smallest_normal={self.smallest_normal:g}, "
                f"tiny={self.tiny:g}, dtype={self.dtype})")

    def __eq__(self, other):
        return isinstance(other, finfo) and self.dtype == other.dtype

    def __hash__(self):
        return hash(self.dtype)


class iinfo:
    """What a dtype of whole numbers can hold: `max`, `min`, `bits` and `dtype` (its name)."""

    def __init__(self, type):
        if type.category != 1:
            raise TypeError(f"torch.iinfo() requires an integer input type. Use torch.finfo to handle '{type.name}'")
        self.dtype, self.bits = type.name, type.itemsize * 8
        self.max = 2 ** (self.bits - type.is_signed) - 1
        self.min = -self.max - 1 if type.is_signed else 0

    def __repr__(self):
        return f"iinfo(min={self.min:g}, max={self.max:g}, dtype={self.dtype})"

    __eq__, __hash__ = (lambda self, other: isinstance(other, iinfo) and self.dtype == other.dtype), lambda self: hash(self.dtype)


def _fast_cores():
    """How many fast cores there are: the number of threads PyTorch starts with on a Mac."""
    import ctypes
    n, size = ctypes.c_int64(0), ctypes.c_size_t(8)
    try:
        found = ctypes.CDLL(None).sysctlbyname(b"hw.perflevel0.physicalcpu", ctypes.byref(n), ctypes.byref(size), None, 0) == 0
    except (OSError, AttributeError):
        found = False
    return n.value if found and n.value else _os.cpu_count() or 1


_THREADS = [None]


def get_num_threads():
    """The number PyTorch would say. (How a long sum is split depends on it, and so its last bit; how many
    threads the loops here are shared among is party.numpy's own affair.)"""
    if _THREADS[0] is None:
        _THREADS[0] = _fast_cores()
    return _THREADS[0]


def set_num_threads(n):
    if n < 1:
        raise RuntimeError("set_num_threads expects a positive integer")
    _THREADS[0] = n
    if "_layers" in globals():
        _layers._threads[0] = n
    _tensor._threads(n)


set_num_threads(get_num_threads())
get_num_interop_threads, set_num_interop_threads = get_num_threads, set_num_threads


def use_deterministic_algorithms(mode, *, warn_only=False):
    pass


def compile(model=None, **options):
    """torch.compile: what is here is compiled already, so the model itself."""
    return (lambda m: m) if model is None else model


def save(obj, f, **options):
    import pickle
    if hasattr(f, "write"):
        pickle.dump(obj, f)
    else:
        with open(f, "wb") as file:
            pickle.dump(obj, file)


def load(f, map_location=None, *, weights_only=None, **options):
    import pickle
    if hasattr(f, "read"):
        return pickle.load(f)
    with open(f, "rb") as file:
        return pickle.load(file)


# ---- random numbers ------------------------------------------------------------------------
# PyTorch's own, draw for draw: see _rng.py, which knows nothing of tensors.

_np = _tensor._np
_rng._make = lambda flat, shape, name: _tensor._wrap(_np.array(flat, dtype=name).reshape(shape))


class Generator(_rng.Generator):
    """A source of random numbers with its own state."""
    # The state lies in an array, where the native draws work on it; _rng.py, which does the rest, sees it as its own.

    def __init__(self, device="cpu"):
        self._state = _np.zeros(632, "uint32")
        at = _np._f_address(self._state)
        self._w = (_ctypes.c_uint32 * 624).from_address(at)
        self._n = (_ctypes.c_int64 * 3).from_address(at + 2496)
        self._z = _ctypes.c_double.from_address(at + 2520)
        super().__init__(device)

    def _reset(self, seed):
        self._seed = seed
        _np._r_seed(self._state, seed)

    @property
    def _words(self):
        return self._w

    @_words.setter
    def _words(self, words):
        self._w[:] = words

    @property
    def _left(self):
        return self._n[0]

    @_left.setter
    def _left(self, n):
        self._n[0] = n

    @property
    def _next(self):
        return self._n[1]

    @_next.setter
    def _next(self, n):
        self._n[1] = n

    @property
    def _normal(self):
        return self._z.value if self._n[2] else None

    @_normal.setter
    def _normal(self, z):
        self._n[2] = z is not None
        if z is not None:
            self._z.value = z


_rng.Generator = Generator
_rng.default_generator = default_generator = Generator()
default_generator.seed()
manual_seed, seed, initial_seed = _rng.manual_seed, _rng.seed, _rng.initial_seed
_state = default_generator._state
get_rng_state, set_rng_state = _rng.get_rng_state, _rng.set_rng_state


def _triple(x):
    """A tensor as _rng.py takes one."""
    return (_np._numbers(x._a), tuple(x._a.shape), x.dtype.name) if isinstance(x, Tensor) else x


def _apart(x):
    """The steps of a tensor whose numbers do not lie in row order, counted in numbers: the order of the draws depends on them."""
    return None if _np._f_in_order(x._a) else tuple(n // x._a.itemsize for n in x._a.strides)


def rand(*size, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, **more):
    """A new tensor of numbers spread evenly over [0, 1)."""
    if _tensor._on_meta(device):
        return _tensor._meta(_ops._dims(size), get_default_dtype() if dtype is None else dtype, requires_grad)
    made = None
    if not more:
        made = _np._r_rand(_state if generator is None else generator._state, 0, (get_default_dtype() if dtype is None else dtype).np._t, size, 0.0, 1.0)
    if made is None:
        return _rand(*size, generator=generator, dtype=dtype, requires_grad=requires_grad, **more)
    made = _tensor._wrap(made)
    return made.requires_grad_() if requires_grad else made


def randn(*size, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, **more):
    """A new tensor of standard normal numbers."""
    if _tensor._on_meta(device):
        return _tensor._meta(_ops._dims(size), get_default_dtype() if dtype is None else dtype, requires_grad)
    made = None
    if not more:
        made = _np._r_rand(_state if generator is None else generator._state, 1, (get_default_dtype() if dtype is None else dtype).np._t, size, 0.0, 1.0)
    if made is None:
        return _randn(*size, generator=generator, dtype=dtype, requires_grad=requires_grad, **more)
    made = _tensor._wrap(made)
    return made.requires_grad_() if requires_grad else made


def randint(*args, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, **more):
    """randint(high, size) or randint(low, high, size): a new tensor of whole numbers in [low, high)."""
    if _tensor._on_meta(device):
        return _tensor._meta(_ops._dims((more.get("size", args[-1] if args else ()),)), dtype or int64)
    if not more and dtype in (None, int64) and 2 <= len(args) <= 3:
        low, high, size = args if len(args) == 3 else (0, *args)
        if type(low) is type(high) is _b.int and -2**63 <= low < high <= 2**63 and high - low < 2**63 and isinstance(size, (tuple, _b.list)):
            made = _np._r_rand(_state if generator is None else generator._state, 5, int64.np._t, (size,), high - low, low)
            if made is not None:
                return _tensor._wrap(made)
    return _randint(*args, generator=generator, dtype=dtype, requires_grad=requires_grad, **more)


def randperm(n, *, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False):
    """The numbers 0 to n - 1 in random order."""
    if _tensor._on_meta(device):
        return _tensor._meta((n,), dtype or int64)
    if dtype in (None, int64) and type(n) is _b.int and 0 <= n < 2**32 // 20:
        return _tensor._wrap(_np._r_rand(_state if generator is None else generator._state, 6, int64.np._t, (n,), None, None))
    return _randperm(n, generator=generator, dtype=dtype, requires_grad=requires_grad)


def _drawn(make, needs_float=True):
    def fn(*size, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, **more):
        kind = get_default_dtype() if dtype is None and needs_float else _tensor._as_dtype(dtype or int64)
        t = make(*size, generator=generator, dtype=kind.name, **more)
        return t.requires_grad_() if requires_grad else t
    fn.__name__ = make.__name__
    return fn


_rand, _randn, _randint, _randperm = _drawn(_rng.rand), _drawn(_rng.randn), _drawn(_rng.randint, False), _drawn(_rng.randperm, False)


def rand_like(input, *, dtype=None, **more):
    return rand(tuple(input.shape), dtype=dtype or input.dtype, **more)


def randn_like(input, *, dtype=None, **more):
    return randn(tuple(input.shape), dtype=dtype or input.dtype, **more)


def randint_like(input, low, high=None, *, dtype=None, **more):
    low, high = (0, low) if high is None else (low, high)
    return randint(low, high, tuple(input.shape), dtype=dtype or input.dtype, **more)


def normal(mean=0.0, std=1.0, size=None, *, generator=None, out=None, dtype=None):
    return _rng.normal(_triple(mean), _triple(std), size, generator=generator, dtype=None if dtype is None else dtype.name)


def bernoulli(input, p=None, *, generator=None, out=None):
    a = input._a
    if a.size and a.dtype.kind == "f" and _np._f_in_order(a) and (p is not None or a.min() >= 0 and a.max() <= 1) and (p is None or 0 <= p <= 1):
        made = _np._r_rand(_state if generator is None else generator._state, 3 if p is None else 2, a.dtype._t, (tuple(a.shape),), *((a, None) if p is None else (p, 1.0)))
        if made is not None:
            return _tensor._wrap(made)
    return _rng.bernoulli(_triple(input), p, generator=generator)


def _picked(a, k, replacement, state):
    """multinomial for weights that are in order and make sense."""
    if replacement and k > 1:           # the places where uniform numbers fall among the running totals
        picks = []
        for row in a if a.ndim == 2 else (a,):
            totals = row.cumsum()
            totals = (totals / totals[-1]).astype(float64.np)
            totals[-1] = 1.0
            picks.append(_np.searchsorted(totals, _np._r_rand(state, 0, float64.np._t, (k,), 0.0, 1.0)))
        return picks[0] if a.ndim == 1 else _np.stack(picks)
    scores = a / _np._r_rand(state, 4, a.dtype._t, (a.shape,), -1.0, None)      # each weight over an exponential number of its own: the largest win
    if k == 1:
        return _np.asarray(scores.argmax(axis=-1))[..., None]
    order = _np.argsort(-scores, axis=-1, kind="stable")
    first = _np.take_along_axis(scores, order[..., :k + 1], -1)
    if (first[..., 1:] == first[..., :-1]).any():       # equal scores: in the order PyTorch's sort happens to leave them
        rows = scores.reshape(-1, a.shape[-1]).tolist()
        return _np.array([_rng._largest(row, k) for row in rows]).reshape(a.shape[:-1] + (k,))
    return order[..., :k].copy()


def multinomial(input, num_samples, replacement=False, *, generator=None, out=None):
    a, k = input._a, num_samples
    if (a.dtype is float32.np or a.dtype is float64.np) and a.size and a.ndim in (1, 2) and _np._f_in_order(a) and k > 0 and (replacement or k <= a.shape[-1]):
        most = a.max(axis=-1)
        if a.min() >= 0 and most.min() > 0 and most.max() < inf:
            return _tensor._wrap(_picked(a, k, replacement, _state if generator is None else generator._state))
    return _rng.multinomial(_triple(input), num_samples, replacement, generator=generator, strides=_apart(input))


def _uniform_plan(a, b):
    return (0, a, b) if -3e38 < a <= b < 3e38 and b - a < 3e38 else None


def _normal_plan(a, b):
    return (1, a, b) if b >= 0 and -3e38 < a < 3e38 and b < 3e38 else None


# what the native draws do: the plan (what to draw, a, b) for the usual arguments, and their names and usual values
_PLANS = {"uniform_": (_uniform_plan, {"from": 0.0, "to": 1.0}), "normal_": (_normal_plan, {"mean": 0.0, "std": 1.0}),
          "bernoulli_": (lambda p: (2, p, 1.0) if 0 <= p <= 1 else None, {"p": 0.5}),
          "exponential_": (lambda rate: (4, -1.0 / rate, None) if rate > 0 else None, {"lambd": 1.0})}
_NUMBERS = {_b.int, _b.float}


def _filler(name):
    draw = getattr(_rng, name)
    plan, usual = _PLANS.get(name, (None, {}))
    places, values = tuple(usual), tuple(usual.values())

    def fn(self, *args, generator=None, **more):
        if _tensor._is_meta(self):
            return self
        if self._wants and is_grad_enabled():
            if self.grad_fn is None:
                raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
        elif plan is not None and len(args) <= len(places) and self._a.dtype.kind == "f":
            if not more:
                given = args + values[len(args):]
            elif _b.all(k in places[len(args):] for k in more):
                given = args + tuple(more.get(k, usual[k]) for k in places[len(args):])
            else:
                given = (None,)
            if _NUMBERS.issuperset(map(type, given)):
                how = plan(*given)
                if how is not None and _np._r_fill(_state if generator is None else generator._state, how[0], self._a, how[1], how[2]):
                    self._version[0] += 1
                    return self
        if "from" in more:
            more["from_"] = more.pop("from")
        made = draw(tuple(self._a.shape), self.dtype.name, *[_triple(a) for a in args], generator=generator, strides=_apart(self), **{k: _triple(v) for k, v in more.items()})
        with no_grad():
            return self.copy_(made)
    fn.__name__ = name
    return fn


for _name in ("uniform_", "normal_", "random_", "bernoulli_", "exponential_", "geometric_", "cauchy_", "log_normal_"):
    setattr(Tensor, _name, _filler(_name))
Tensor.bernoulli, Tensor.multinomial = bernoulli, multinomial


_KEPT = {}


def _keep(x, p):
    """For dropout: 1 / (1 - p) with the chance 1 - p and else 0, in x's shape; None where there is no native way."""
    a = x._a
    d = a.dtype
    if not _np._f_in_order(a) or d._t != float32.np._t and d._t != float64.np._t:
        return None
    value = _KEPT.get((p, d._t))
    if value is None:
        value = _KEPT[p, d._t] = (_tensor._wrap(_np.ones(1, d)) / (1 - p)).item()
    return _tensor._wrap(_np._r_rand(_state, 2, d._t, (a.shape,), 1 - p, value))


class _Absent:
    """A backend this machine is not asked for: torch.cuda, torch.backends.mps."""

    def __init__(self, name):
        self._name = name

    def is_available(self):
        return False

    is_built = is_available

    def device_count(self):
        return 0

    def manual_seed(self, seed):
        pass

    manual_seed_all = manual_seed

    def __getattr__(self, name):
        raise AttributeError(f"party.torch computes on the CPU only; it has no torch.{self._name}.{name}")


class _Autograd:
    """torch.autograd."""
    grad = staticmethod(_tensor.grad)
    no_grad, enable_grad, set_grad_enabled = no_grad, enable_grad, set_grad_enabled

    @staticmethod
    def backward(tensors, grad_tensors=None, retain_graph=None, create_graph=False, inputs=None):
        tensors = [tensors] if isinstance(tensors, Tensor) else list(tensors)
        seeds = [None] * len(tensors) if grad_tensors is None else [grad_tensors] if isinstance(grad_tensors, Tensor) else list(grad_tensors)
        seeds = [_ops.ones_like(t) if s is None else s for t, s in zip(tensors, seeds)]
        _tensor._backward(tensors, seeds, create_graph, retain_graph, None, inputs)


autograd = _Autograd()
del grad                    # PyTorch has torch.autograd.grad, not torch.grad
cuda, mps = _Absent("cuda"), _Absent("mps")


class _Backends:
    mps, cuda = _Absent("backends.mps"), _Absent("backends.cuda")
    cudnn = type("cudnn", (), {"enabled": False, "benchmark": False, "deterministic": False})


backends = _Backends()


# bool, float and int are dtypes here: these stand last, so that nothing above takes them for Python's
bool, float, int = _tensor.bool_, float32, int32

from . import nn, optim, utils, _layers      # noqa: E402,F401  (they use this module, which by now has all they need)

_layers._threads[0] = get_num_threads()

from . import _native                   # noqa: E402

_native.install(_sys.modules[__name__], nn.functional)

from . import _more                     # noqa: E402  (the rest of PyTorch's functions and methods)

_more.install()

from . import _shell                    # noqa: E402  (what other packages look into: torch.distributed, torch.compiler ...)

_shell.install()
