"""The tensor of party.torch: PyTorch's Tensor on the array type of party.numpy.

A tensor is an array (party.numpy's, so its numbers are stored as their dtype
says and the loops over them are native) together with what autograd needs:
whether it wants a gradient, the gradient it has, and how it was made. Every
operation that makes a tensor from tensors that want gradients keeps a
function that turns the gradient of its result into the gradients of what it
was made from; `backward` walks those from the result to the leaves.

Those functions are themselves written with tensor operations, so a gradient
can be differentiated again (`create_graph=True`).

What differs from party.numpy is PyTorch's own behaviour: the default float is
32 bits, dtypes combine by PyTorch's rules (a whole-number tensor and a Python
float make a float32), every result is a tensor (also one number), and a
tensor never changes dtype because of the value of a Python number.
"""
import builtins as _b
import functools as _functools
import inspect as _inspect
import heapq as _heapq
import math as _math

from .. import numpy as _np
from . import _print


# ---- dtypes -------------------------------------------------------------------------------

class dtype:
    """A kind of number, as PyTorch names it."""
    __slots__ = ("name", "np", "category", "itemsize", "is_signed")

    def __init__(self, name, category, signed=True):
        self.name, self.np, self.category, self.is_signed = name, _np.dtype(name), category, signed
        self.itemsize = self.np.itemsize

    is_floating_point = property(lambda self: self.category == 2)
    is_complex = property(lambda self: self.category == 3)

    def to_real(self):
        return {"complex64": float32, "complex128": float64}.get(self.name, self)

    def to_complex(self):
        return {"float16": complex64, "float32": complex64, "float64": complex128}.get(self.name, self)

    def __repr__(self):
        return "torch." + self.name

    def __reduce__(self):
        return (_dtype_named, (self.name,))


def _dtype_named(name):
    return _DTYPES[name]


bool_ = dtype("bool", 0, False)
uint8 = dtype("uint8", 1, False)
int8, int16, int32, int64 = (dtype(n, 1) for n in ("int8", "int16", "int32", "int64"))
float16, float32, float64 = (dtype(n, 2) for n in ("float16", "float32", "float64"))
complex64, complex128 = dtype("complex64", 3), dtype("complex128", 3)
_DTYPES = {d.name: d for d in (bool_, uint8, int8, int16, int32, int64, float16, float32, float64, complex64, complex128)}
_STATE = {"float": float32, "grad": True, "device": None}

class _AbsentDtype(dtype):
    """A dtype PyTorch has and this does not: it has a name, so that it can be asked for and compared."""
    __slots__ = ()

    def __init__(self, name, category, itemsize):
        self.name, self.category, self.itemsize, self.is_signed = name, category, itemsize, not name.startswith("u")

    @property
    def np(self):
        raise NotImplementedError(f"party.torch does not have the dtype torch.{self.name} yet")


bfloat16, complex32 = _AbsentDtype("bfloat16", 2, 2), _AbsentDtype("complex32", 3, 4)
uint16, uint32, uint64 = _AbsentDtype("uint16", 1, 2), _AbsentDtype("uint32", 1, 4), _AbsentDtype("uint64", 1, 8)



def _as_dtype(spec):
    """A dtype given as PyTorch's, a name, a Python type or party.numpy's."""
    if type(spec) is dtype:
        return spec
    if spec is _b.float:
        return _STATE["float"]
    if spec is _b.int:
        return int64
    if spec is _b.bool:
        return bool_
    if spec is complex:
        return _STATE["float"].to_complex()
    found = _DTYPES.get(spec if isinstance(spec, str) else getattr(_np.dtype(spec), "name", None))
    if found is None:
        raise TypeError(f"party.torch does not have the dtype {spec!r}")
    return found


def promote_types(a, b):
    """The dtype two dtypes make together, by PyTorch's table."""
    a, b = _as_dtype(a), _as_dtype(b)
    if a is b:
        return a
    if a.category < b.category:
        a, b = b, a
    if a.category == 3:
        return complex128 if complex128 in (a, b) or b is float64 else complex64
    if a.category == 2 or b.category == 0:
        return a if b.category < a.category or a.itemsize >= b.itemsize else b
    if a.is_signed == b.is_signed:
        return a if a.itemsize >= b.itemsize else b
    signed = a if a.is_signed else b
    return signed if signed.itemsize > 1 else int16


def _wider(a, b):
    return b if a is None else a if b is None else promote_types(a, b)


def _combine(higher, lower):
    """What dimensioned operands (higher) and lesser ones (0-d tensors, Python numbers) make together."""
    if higher is None:
        return lower
    if lower is None or higher.category == 3:
        return higher
    if lower.category == 3:
        return higher.to_complex() if higher.category == 2 else lower
    if higher.category == 2:
        return higher
    if higher.category == 0 or lower.category == 2:
        return promote_types(higher, lower)
    return higher


def _of_number(x):
    if isinstance(x, _b.bool):
        return bool_
    if isinstance(x, _b.int):
        return int64
    if isinstance(x, _b.float):
        return _STATE["float"]
    return _STATE["float"].to_complex()


def result_type(*operands):
    """The dtype an operation on tensors and Python numbers works in: tensors with dimensions
    decide; a tensor of one number or a Python number only counts when it is of a higher kind."""
    dims = zero = number = None
    for x in operands:
        if isinstance(x, Tensor):
            if x._a.ndim:
                dims = _wider(dims, x.dtype)
            else:
                zero = _wider(zero, x.dtype)
        else:
            number = _wider(number, _of_number(x))
    return _combine(dims, _combine(zero, number))


def get_default_dtype():
    return _STATE["float"]


def set_default_dtype(d):
    d = _as_dtype(d)
    if d.category != 2:
        raise TypeError("only floating-point types are supported as the default type")
    _STATE["float"] = d
    _tell_usual()


# ---- gradients on and off -----------------------------------------------------------------

def _record(on):
    _STATE["grad"] = on
    _set_recording(on)


class _GradMode:
    """Whether operations are recorded, for a block or a function. `on` None leaves it as it is."""

    def __init__(self, on):
        self._on, self._was = on, []

    def __enter__(self):
        self._was.append(_STATE["grad"])
        if self._on is not None:
            _record(self._on)

    def __exit__(self, *exc):
        _record(self._was.pop())
        return False

    def __call__(self, fn):
        on = self._on
        if _inspect.isgeneratorfunction(fn):            # the mode is for what the generator does, not for who asks it
            @_functools.wraps(fn)
            def wrapped(*args, **kwargs):
                steps, told, asked = fn(*args, **kwargs), None, "send"
                try:
                    while True:
                        with _GradMode(on):
                            value = getattr(steps, asked)(told)
                        try:
                            told, asked = (yield value), "send"
                        except GeneratorExit:
                            raise
                        except BaseException as e:
                            told, asked = e, "throw"
                except StopIteration as e:
                    return e.value
                finally:
                    with _GradMode(on):
                        steps.close()
            return wrapped

        @_functools.wraps(fn)
        def wrapped(*args, **kwargs):
            with _GradMode(on):
                return fn(*args, **kwargs)
        return wrapped


class no_grad(_GradMode):
    def __new__(cls, orig_func=None):           # @torch.no_grad without parentheses
        return object.__new__(cls) if orig_func is None else cls()(orig_func)

    def __init__(self, orig_func=None):
        super().__init__(False)


class enable_grad(_GradMode):
    def __new__(cls, orig_func=None):
        return object.__new__(cls) if orig_func is None else cls()(orig_func)

    def __init__(self, orig_func=None):
        super().__init__(True)


class inference_mode(_GradMode):
    """no_grad, or with mode=False nothing."""

    def __new__(cls, mode=True):
        return cls()(mode) if callable(mode) else object.__new__(cls)

    def __init__(self, mode=True):
        super().__init__(False if mode else None)


class set_grad_enabled(_GradMode):
    def __init__(self, mode):
        super().__init__(_b.bool(mode))
        self._was.append(_STATE["grad"])        # it holds from now on, also without a block
        _record(self._on)

    def __enter__(self):
        pass

    def __call__(self, fn):
        _record(self._was.pop())                # as a decorator it holds only inside the function
        return super().__call__(fn)


def is_grad_enabled():
    return _STATE["grad"]


_Node = _np._node_type()            # one place in a graph, native: see _front.py
_Node.name = lambda self: self._name
_Node.next_functions = property(lambda self: tuple((p, 0) for p in self.parents))
_Node.metadata = property(lambda self: {})
_Node.variable = property(lambda self: self.leaf)
_Node.__repr__ = lambda self: f"<{self._name} object>"


# ---- the tensor ---------------------------------------------------------------------------

_Base = _np._tensor_type()          # its fields, and what is done with tensors that are not recorded, are native
_wrap, _set_recording, _set_types, _edge, _made = _np._tensor_functions()
_set_recording(True)


class Tensor(_Base):
    __slots__ = ("__weakref__", "__dict__")
    __array_priority__ = 1000

    def __init__(self, data=None, dtype=None):
        self._a = tensor([] if data is None else data, dtype=dtype or _STATE["float"])._a

    # -- what it is
    dtype = property(lambda self: _DTYPES[self._a.dtype.name])
    ndim = property(lambda self: self._a.ndim)
    is_leaf = property(lambda self: self.grad_fn is None)
    device = property(lambda self: _META if _is_meta(self) else _CPU)
    is_meta = property(lambda self: _is_meta(self))
    T = property(lambda self: self.permute(*range(self.ndim - 1, -1, -1)))
    mT = property(lambda self: self.transpose(-2, -1))
    itemsize = property(lambda self: self._a.itemsize)
    nbytes = property(lambda self: self._a.nbytes)
    is_sparse = is_quantized = is_cuda = False

    @property
    def data(self):
        return _share(self)

    @data.setter
    def data(self, other):
        self._a, self._version = other._a, other._version

    @property
    def requires_grad(self):
        return self._wants

    @requires_grad.setter
    def requires_grad(self, value):
        if value and self.dtype.category < 2:
            raise RuntimeError("only Tensors of floating point and complex dtype can require gradients")
        if not value and self.grad_fn is not None:
            raise RuntimeError("you can only change requires_grad flags of leaf variables. If you want to use a computed variable in a subgraph that doesn't require differentiation use var_no_grad = var.detach().")
        self._wants = _b.bool(value)

    def requires_grad_(self, requires_grad=True):
        self.requires_grad = requires_grad
        return self

    def retain_grad(self):
        if not self._wants:
            raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")
        if self.grad_fn is not None:
            _notes(self.grad_fn).tensor = self

    def _is_view(self):
        return self._base is not None

    @property
    def retains_grad(self):
        return self.grad_fn is not None and self.grad_fn.kept is not None and self.grad_fn.kept.tensor is self

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def stride(self, dim=None):
        steps = tuple(n // self._a.itemsize for n in self._a.strides)
        return steps if dim is None else steps[dim]

    def dim(self):
        return self._a.ndim

    ndimension = dim

    def numel(self):
        return self._a.size

    nelement = numel

    def element_size(self):
        return self._a.itemsize

    def __len__(self):
        if not self._a.ndim:
            raise TypeError("len() of a 0-d tensor")
        return self._a.shape[0]

    def item(self):
        if self._a.size != 1:
            raise RuntimeError(f"a Tensor with {self._a.size} elements cannot be converted to Scalar")
        return self._a.item()

    def tolist(self):
        return self._a.tolist()

    def numpy(self):
        if self._wants:
            raise RuntimeError("Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.")
        return self._a

    def __array__(self, dtype=None, copy=None):
        return self._a if dtype is None else self._a.astype(dtype)

    def __float__(self):
        return _b.float(self.item())

    def __int__(self):
        return _b.int(self.item())

    def __index__(self):
        if self.dtype.category != 1 or self._a.size != 1:
            raise TypeError("only integer tensors of a single element can be converted to an index")
        return _b.int(self.item())

    def __complex__(self):
        return complex(self.item())

    def __bool__(self):
        if self._a.size != 1:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous" if self._a.size else "Boolean value of Tensor with no values is ambiguous")
        return _b.bool(self._a.item())

    def __iter__(self):
        if not self._a.ndim:
            raise TypeError("iteration over a 0-d tensor")
        return iter(self.unbind(0))

    def __contains__(self, value):
        return _b.bool((self == value).any())

    def __repr__(self):
        return _show(self)

    __str__ = __repr__

    def __format__(self, spec):
        return format(self.item(), spec) if self._a.ndim == 0 and spec else _show(self)

    def __deepcopy__(self, memo):
        out = _wrap(self._a.copy())
        out._wants = self._wants
        return out

    def __reduce__(self):
        return (_rebuild, (self._a, self._wants))

    # -- gradients
    def detach(self):
        return _share(self)

    def detach_(self):
        self.grad_fn, self._wants = None, False
        return self

    def backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
        if not self._wants:
            raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
        if gradient is None:
            if self._a.size != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            gradient = _wrap(_np.ones(self._a.shape, self._a.dtype))
        elif tuple(gradient.shape) != tuple(self.shape):
            raise RuntimeError(f"Mismatch in shape: grad_output[0] has a shape of {gradient.shape} and output[0] has a shape of {self.shape}.")
        _backward([self], [gradient], create_graph, retain_graph, None, inputs)

    _hooks = _after_grad = None         # a leaf's hooks, and those called after its gradient came

    def register_hook(self, hook):
        """Calls hook(gradient) when the gradient of this tensor is known; what it gives back, if
        not None, is used in its place."""
        if not self._wants:
            raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")
        if self.grad_fn is not None:
            return _hooked(_notes(self.grad_fn).hooks, hook)
        if self._hooks is None:
            self._hooks, self._hooked = {}, 1
        return _hooked(self._hooks, hook)

    def register_post_accumulate_grad_hook(self, hook):
        """Calls hook(tensor) after a gradient was added to .grad."""
        if not self._wants:
            raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")
        if self.grad_fn is not None:
            raise RuntimeError("post accumulate grad hooks cannot be registered on non-leaf tensors")
        if self._after_grad is None:
            self._after_grad, self._hooked = {}, 1
        return _hooked(self._after_grad, hook)

    # -- conversions
    def to(self, *args, **kwargs):
        target, where = kwargs.get("dtype"), kwargs.get("device")
        for arg in args:
            if isinstance(arg, Tensor):
                target, where = arg.dtype, arg.device
            elif isinstance(arg, (device, str)):
                where = arg
            elif isinstance(arg, dtype) or arg in (_b.float, _b.int, _b.bool, complex):
                target = arg
        if where is not None or _BLANKS:
            here = _is_meta(self)
            if where is not None and _on_meta(where) or where is None and here:
                d = self.dtype if target is None else _as_dtype(target)
                return self if here and d is self.dtype else _meta(self._a.shape, d)
            if here:
                raise NotImplementedError("Cannot copy out of meta tensor; no data! Please use torch.nn.Module.to_empty() instead of torch.nn.Module.to() when moving module "
                                          "from meta to a different device.")
        if target is None or _as_dtype(target) is self.dtype:
            return self.clone() if kwargs.get("copy") else self
        return _cast(self, _as_dtype(target))

    def type(self, dtype=None):
        if dtype is None:
            return "torch." + {"float32": "FloatTensor", "float64": "DoubleTensor", "float16": "HalfTensor", "int64": "LongTensor", "int32": "IntTensor",
                               "int16": "ShortTensor", "int8": "CharTensor", "uint8": "ByteTensor", "bool": "BoolTensor",
                               "complex64": "ComplexFloatTensor", "complex128": "ComplexDoubleTensor"}[self.dtype.name]
        return self.to(dtype)

    def type_as(self, other):
        return self.to(other.dtype)

    float = lambda self: self.to(float32)
    double = lambda self: self.to(float64)
    half = lambda self: self.to(float16)
    long = lambda self: self.to(int64)
    int = lambda self: self.to(int32)
    short = lambda self: self.to(int16)
    char = lambda self: self.to(int8)
    byte = lambda self: self.to(uint8)
    bool = lambda self: self.to(bool_)
    cfloat = lambda self: self.to(complex64)
    cdouble = lambda self: self.to(complex128)
    cpu = lambda self, *a, **k: self
    is_floating_point = lambda self: self.dtype.category == 2
    is_complex = lambda self: self.dtype.category == 3
    is_signed = lambda self: self.dtype.is_signed
    is_contiguous = lambda self, *a: _b.bool(_np._f_in_order(self._a))
    get_device = lambda self: -1

    def clone(self, memory_format=None):
        return _made(self._a.copy(), "CloneBackward0", (self,), lambda g: (g,))

    def contiguous(self, memory_format=None):
        return self if _np._f_in_order(self._a) else self.clone()

    def new_tensor(self, data, dtype=None, requires_grad=False):
        return tensor(data, dtype=dtype or self.dtype, requires_grad=requires_grad)

    def new_zeros(self, *size, dtype=None, requires_grad=False):
        return zeros(*size, dtype=dtype or self.dtype, requires_grad=requires_grad)

    def new_ones(self, *size, dtype=None, requires_grad=False):
        return ones(*size, dtype=dtype or self.dtype, requires_grad=requires_grad)

    def new_full(self, size, fill_value, dtype=None, requires_grad=False):
        return full(size, fill_value, dtype=dtype or self.dtype, requires_grad=requires_grad)

    def new_empty(self, *size, dtype=None, requires_grad=False):
        return zeros(*size, dtype=dtype or self.dtype, requires_grad=requires_grad)


class Parameter(Tensor):
    """A tensor a module learns: it wants a gradient, and a module finds it among its attributes."""
    __slots__ = ()

    def __init__(self, data=None, requires_grad=True):
        data = tensor([], dtype=_STATE["float"]) if data is None else data
        self._a, self._version = data._a, data._version
        if requires_grad:
            self.requires_grad = True

    def __repr__(self):
        return "Parameter containing:\n" + _show(self)

    def __deepcopy__(self, memo):
        out = memo.get(id(self))
        if out is None:
            out = memo[id(self)] = Parameter(_wrap(self._a.copy()), self._wants)
        return out

    def __reduce__(self):
        return (_rebuild_parameter, (self._a, self._wants))


class Buffer(Tensor):
    """A tensor a module keeps that is not learned."""
    __slots__ = ("persistent",)

    def __init__(self, data=None, *, persistent=True):
        data = tensor([], dtype=_STATE["float"]) if data is None else data
        self._a, self._version, self.persistent = data._a, data._version, persistent


def _rebuild_parameter(a, wants):
    return Parameter(_wrap(a), wants)


def _rest(name, self, *args, **kwargs):
    """A method the native type has, for what it did not do itself."""
    return _METHODS[name](self, *args, **kwargs)


_METHODS = {}


def _slow(op, a, b):
    """What the native type left: an operation that is recorded, or on operands it does not take."""
    if op == 200:
        return _getitem(a, b)
    fn = _OPERATORS[op]
    for x in (a, b):
        if not isinstance(x, (Tensor, _b.int, _b.float, complex)):
            if not isinstance(x, (_np.ndarray, _np.generic)):
                return NotImplemented
    a, b = (x if isinstance(x, (Tensor, _b.int, _b.float, complex)) else _wrap(x) for x in (a, b))
    return fn(a, b)




class Size(tuple):
    """A tensor's shape."""

    def __repr__(self):
        return f"torch.Size([{', '.join(str(d) for d in self)}])"

    def numel(self):
        return _math.prod(self)

    def __getitem__(self, index):
        out = tuple.__getitem__(self, index)
        return Size(out) if isinstance(index, slice) else out

    def __add__(self, other):
        return Size(tuple(self) + tuple(other))


_set_types(Tensor, Parameter, _slow, _rest, Size, lambda t: _renew(t), lambda *told: _aside(*told))
_NOTHING = _wrap(_np.zeros(()))             # stands in a graph for an operand that wants no gradient


_KINDS = ("cpu", "meta", "cuda", "mps", "xpu", "xla", "hpu", "npu", "ipu", "mtia", "vulkan", "privateuseone")


class device:
    """Where a tensor is. Every device can be named; tensors are on the CPU, or on "meta": a shape and a dtype without any numbers.
    As a context (`with torch.device("meta"):`) it is where new tensors go."""
    __slots__ = ("type", "index", "_was")

    def __init__(self, type="cpu", index=None):
        if isinstance(type, device):
            type, index = type.type, type.index
        elif isinstance(type, _b.int):
            raise RuntimeError("Cannot access accelerator device when none is available.")
        kind, colon, number = str(type).partition(":")
        if kind not in _KINDS:
            raise RuntimeError(f"Expected one of cpu, cuda, ipu, xpu, mkldnn, opengl, opencl, ideep, hip, ve, fpga, maia, xla, lazy, vulkan, mps, meta, hpu, mtia, "
                               f"privateuseone device type at start of device string: {kind}")
        if colon:
            if not number.isdigit():
                raise RuntimeError(f"Invalid device string: '{type}'")
            index = _b.int(number)
        self.type, self.index, self._was = kind, index, []

    def __repr__(self):
        return f"device(type='{self.type}')" if self.index is None else f"device(type='{self.type}', index={self.index})"

    __str__ = lambda self: self.type if self.index is None else f"{self.type}:{self.index}"
    __eq__ = lambda self, other: isinstance(other, device) and (self.type, self.index) == (other.type, other.index)
    __hash__ = lambda self: hash((self.type, self.index))
    __reduce__ = lambda self: (device, (self.type, self.index))

    def __enter__(self):
        self._was.append(_STATE["device"])
        _set_default_device(self)
        return self

    def __exit__(self, *error):
        _set_default_device(self._was.pop())
        return False


_CPU, _META = device(), device("meta")


def _on_meta(where):
    """Whether a new tensor goes to the device "meta" rather than to the CPU; an error for any other place."""
    where = _STATE["device"] if where is None else where if isinstance(where, device) else device(where)
    if where is None or where.type == "cpu":
        return False
    if where.type == "meta":
        return True
    raise AssertionError("Torch not compiled with CUDA enabled") if where.type == "cuda" else RuntimeError(f"party.torch computes on the CPU only; there is no device {where}")


def _set_default_device(where):
    _STATE["device"] = None if where is None or where.type == "cpu" else where
    _tell_usual()


def _tell_usual():
    """The native constructors have to know the usual kind of float, and that they are not asked (-1) while new tensors go elsewhere."""
    _np._o_usual(_STATE["float"].np._t if _STATE["device"] is None else -1)


_BLANKS = {}                    # for each dtype the one number that all its tensors on "meta" show


def _meta(shape, d, requires_grad=False):
    """A tensor on "meta": a window of this shape on a single number, which is all the memory it takes."""
    blank = _BLANKS.get(d.name)
    if blank is None:
        blank = _BLANKS[d.name] = _np.zeros(1, d.np)
    shape = tuple(shape)
    out = _wrap(_np._n_window(blank, 0, shape, (0,) * len(shape), d.np._t))
    if requires_grad:
        out.requires_grad = True
    return out


def _is_meta(t):
    if not _BLANKS:
        return False
    blank = _BLANKS.get(t._a.dtype.name)
    return blank is not None and _b.bool(_np._f_same_block(t._a, blank))


def _rebuild(a, wants):
    out = _wrap(a)
    out._wants = wants
    return out


def _share(t):
    """Another tensor on t's memory, with no history."""
    out = _wrap(t._a)
    out._version = t._version
    return out


def _replace(t, result):
    """An in-place operation: t's memory takes the numbers of `result`, and t its history."""
    if tuple(result._a.shape) != tuple(t._a.shape):
        raise RuntimeError(f"output with shape {list(t._a.shape)} doesn't match the broadcast shape {list(result._a.shape)}")
    have, d = result.dtype, t.dtype
    if have.category > d.category:
        raise RuntimeError(f"result type {_LONG[have.name]} can't be cast to the desired output type {_LONG[d.name]}")
    recorded, base = _STATE["grad"], t._base
    if recorded:
        if t._wants and t.grad_fn is None:
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
        if base is not None:
            if not result._wants and not base._wants:
                base = None
            elif t._stamp == -3:
                raise RuntimeError("Output 0 of a function that returns multiple views is a view and is being modified inplace. Such functions do not allow the output views to be modified inplace. You should replace the inplace operation by an out-of-place one.")
            elif t._stamp == -2:
                raise RuntimeError("A view was created in no_grad mode and is being modified inplace with grad mode enabled. Given that this use case is ambiguous and error-prone, it is forbidden. You can clarify your code by moving both the view and the inplace either both inside the no_grad block (if you don't want the inplace to be tracked) or both outside (if you want the inplace to be tracked).")
            elif base._wants and base.grad_fn is None:
                raise RuntimeError("a view of a leaf Variable that requires grad is being used in an in-place operation.")
    if t._a.size:
        t._a[...] = result._a
    t._version[0] += 1
    if recorded:
        if have is not d and result._wants:
            result = _cast(result, d)
        if base is not None:            # the tensor that has the memory takes the history; the view's is then a window on it
            region = _region(base._a, t._a)
            made = _made(base._a, "CopySlices", (base, result), lambda g: (_without(g, region), _within(g, region) if result._wants else None))
            _moved(base.grad_fn, made.grad_fn)
            base._wants, base.grad_fn = True, made.grad_fn
            _renew(t)
            return t
        was = t.grad_fn
        t._wants, t.grad_fn = result._wants, result.grad_fn
        _moved(was, t.grad_fn)
        if t.grad_fn is not None and t.grad_fn.out is not None:     # its gradient reads the result: give it numbers of its own
            t.grad_fn.out = t._a.copy()
            t.grad_fn.watch = t.grad_fn.watch[:-2] or None
    return t


def _moved(was, node):
    """A tensor that keeps its gradient goes on doing so at its new place in the graph."""
    if was is not None and node is not None and was is not node and was.kept is not None and was.kept.tensor is not None:
        _notes(node).tensor, was.kept.tensor = was.kept.tensor, None


def _renew(t):
    """The history of a view whose memory was changed in place: a window on the tensor that has it."""
    base = t._base
    region = _region(base._a, t._a)
    with _GradMode(True):
        made = _made(t._a, "AsStridedBackward0", (base,), lambda g: (_spread(g, region),))
    t._stamp = t._version[0]
    t._wants, t.grad_fn = True, made.grad_fn


def _region(base, view):
    """Where the numbers of `view` lie in `base`, for a gradient of base's shape: (shape of base,
    offset and steps of a window) when base is in order, otherwise (shape, places, None)."""
    offset = _np._f_address(view) - _np._f_address(base) if view.size else 0
    if _np._f_in_order(base):
        return tuple(base.shape), offset // base.itemsize, tuple(n // base.itemsize for n in view.strides), tuple(view.shape)
    at = _np.asarray(offset // base.itemsize)
    for d, n in enumerate(view.shape):
        at = at[..., None] + _np.arange(n) * (view.strides[d] // base.itemsize)
    places, natural = 0, _np._natural(base.shape, 1)
    for d in sorted(range(base.ndim), key=lambda d: -base.strides[d]):
        if base.shape[d] > 1:
            step = base.strides[d] // base.itemsize
            places, at = places + at // step * natural[d], at % step
    return tuple(base.shape), _np._ordered(_np.asarray(places)), None, tuple(view.shape)


def _look(a, region):
    """The window `region` on an array in order."""
    _, offset, steps, shape = region
    return _np._n_window(a, offset * a.itemsize, shape, tuple(n * a.itemsize for n in steps), a.dtype._t)


def _without(g, region):
    """g with zeros where the window is."""
    out = _np._f_cast(g._a, g._a.dtype._t)
    if region[2] is None:
        _np._f_put_flat(out.reshape(-1), region[1], _np.zeros(region[3], out.dtype))
    else:
        _look(out, region)[...] = 0
    return _made(out, "CopySlicesWithout", (g,), lambda gg: (_without(gg, region),))


def _within(g, region):
    """The part of g where the window is."""
    a = _np._ordered(g._a)
    part = _np._f_take_flat(a.reshape(-1), region[1]) if region[2] is None else _look(a, region).copy()
    return _made(part, "AsStridedBackward0", (g,), lambda gg: (_spread(gg, region),))


def _spread(g, region):
    """Zeros of the whole shape with g where the window is."""
    out = _np.zeros(region[0], g._a.dtype)
    if region[2] is None:
        _np._f_add_flat(out.reshape(-1), region[1], _np._ordered(g._a))
    elif 0 in region[2]:                # numbers that the window shows more than once
        view = _look(_np.arange(out.size).reshape(out.shape), region)
        _np._f_add_flat(out.reshape(-1), _np._ordered(view), _np._ordered(g._a))
    else:
        _look(out, region)[...] = g._a
    return _made(out, "AsStridedScatterBackward0", (g,), lambda gg: (_within(gg, region),))


class _Notes:
    """What is to be done at a place in the graph besides passing gradients on."""
    __slots__ = ("tensor", "hooks", "before", "after")

    def __init__(self):
        self.tensor, self.hooks, self.before, self.after = None, {}, {}, {}


def _notes(node):
    if node.kept is None:
        node.kept = _Notes()
    return node.kept


class RemovableHandle:
    """What registering a hook gives back: .remove() takes it away again; also a context."""
    count = 0

    def __init__(self, hooks, *, extra_dict=None):
        self.hooks, self.extra = hooks, extra_dict
        self.id = RemovableHandle.count
        RemovableHandle.count += 1

    def remove(self):
        self.hooks.pop(self.id, None)
        for more in () if self.extra is None else self.extra if isinstance(self.extra, (list, tuple)) else (self.extra,):
            more.pop(self.id, None)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.remove()


def _hooked(hooks, hook):
    handle = RemovableHandle(hooks)
    hooks[handle.id] = hook
    return handle


_Node.register_hook = lambda self, fn: _hooked(_notes(self).after, fn)
_Node.register_prehook = lambda self, fn: _hooked(_notes(self).before, fn)


def _called(hooks, g):
    """The gradient after the hooks of its tensor."""
    for hook in list(hooks.values()):
        made = hook(g)
        if made is not None:
            g = _checked(hook, g, made)
    return g


def _checked(hook, g, made):
    name = getattr(hook, "__name__", "unknown")
    if not isinstance(made, Tensor):
        raise TypeError(f"hook '{name}' has returned an incorrect type: expected Tensor, but got {type(made).__name__}")
    if made.dtype is not g.dtype:
        raise RuntimeError(f"hook '{name}' has changed the type of value (was torch.{_LONG[g.dtype.name]}Tensor got torch.{_LONG[made.dtype.name]}Tensor)")
    if tuple(made.shape) != tuple(g.shape):
        raise RuntimeError(f"hook '{name}' has changed the size of value")
    return made


def _before(hooks, g):
    for hook in list(hooks.values()):
        made = hook((g,))
        if made is not None:
            g = _checked(hook, g, made[0] if isinstance(made, tuple) else made)
    return g


def _after(hooks, parts, g):
    for hook in list(hooks.values()):
        made = hook(tuple(parts), (g,))
        if made is not None:
            made = made if isinstance(made, tuple) else (made,)
            if len(made) != len(parts):
                raise RuntimeError(f"hook '{getattr(hook, '__name__', 'unknown')}' has returned an incorrect number of values (got {len(made)}, but expected {len(parts)})")
            parts = [m if m is None or p is None else _checked(hook, p, m) for p, m in zip(parts, made)]
    return parts


_LONG = {"float32": "Float", "float64": "Double", "float16": "Half", "int64": "Long", "int32": "Int", "int16": "Short", "int8": "Char",
         "uint8": "Byte", "bool": "Bool", "complex64": "ComplexFloat", "complex128": "ComplexDouble"}


def _aside(what, node, g, more):
    """What the native run of gradients leaves to Python."""
    if what == 0:                       # a leaf with hooks
        leaf = node
        if leaf._hooks:
            g = _called(leaf._hooks, g)
        if leaf.grad is None:
            leaf.grad = _fresh(g)
        else:
            _np.add(leaf.grad._a, g._a, out=leaf.grad._a)
        for hook in list((leaf._after_grad or {}).values()):
            hook(leaf)
        return None
    if what == 1:                       # a place with hooks, or whose tensor keeps its gradient
        notes = node.kept
        if notes.before:
            g = _before(notes.before, g)
        if notes.hooks:
            g = _called(notes.hooks, g)
        t = notes.tensor
        if t is not None:
            if t.grad is None:
                t.grad = _fresh(g)
            else:
                _np.add(t.grad._a, g._a, out=t.grad._a)
        return g
    if what == 2:
        raise RuntimeError(_USED)
    if what == 3:
        raise RuntimeError(_changed_since(node, g[0], more))
    if what == 4:
        return _after(node.kept.after, g, more) if node.kept.after else g
    return _cast(g, _DTYPES[node.kind.name])


_USED = "Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward."


def _changed_since(node, version, was):
    return f"one of the variables needed for gradient computation has been modified by an inplace operation: [torch.{_LONG[node.kind.name]}Tensor {list(node.shape)}], which is an output of {node._name}, is at version {version}; expected version {was} instead."


def _backward(roots, seeds, create_graph, retain_graph, wanted, inputs=None):
    """Walks from the roots to the leaves. With `wanted` (a list of tensors) returns their
    gradients; otherwise adds each leaf's gradient to its `.grad`."""
    if wanted is None and inputs is None and not create_graph and len(roots) == 1 and isinstance(seeds[0], Tensor):
        grads = _STATE["grad"]
        _record(False)
        try:
            if _np._o_backward(roots[0], seeds[0], bool(retain_graph)):
                return {}
        finally:
            _record(grads)
    retain = create_graph if retain_graph is None else retain_graph
    # how many gradients each place in the graph is still to be given
    waits, stack = {}, []
    for r in roots:
        node = _edge(r)
        if node not in waits:
            waits[node] = 0
            stack.append(node)
    while stack:
        for p in stack.pop().parents:
            if p is not None:
                if p in waits:
                    waits[p] += 1
                else:
                    waits[p] = 1
                    stack.append(p)
    grads = {}
    for r, g in zip(roots, seeds):
        g = g if isinstance(g, Tensor) else _wrap(_np.asarray(g))
        node = _edge(r)
        grads[node] = grads[node] + g if node in grads else g
    asked = None if wanted is None else {_edge(w) for w in wanted if w._wants}
    only = None if inputs is None else {_edge(t) for t in ([inputs] if isinstance(inputs, Tensor) else inputs)}
    # with the tensors named, only the places that lead to one of them are gone through
    ends, needed = asked if only is None else only, None
    if ends is not None:
        needed = set()
        for node in sorted(waits, key=lambda node: -node.order):        # what something was made from comes before it
            for p in node.parents:
                if p is not None and (p in ends or p in needed):
                    needed.add(node)
                    break
    found = {}
    own = set()             # gradients made here by adding up: these may be added to in place
    # among the places that have all of theirs, the one made last goes first: PyTorch's order, so
    # that gradients that meet are added up in the same one
    ready = [(node.order, node) for node in dict.fromkeys(_edge(r) for r in roots) if not waits[node]]
    _heapq.heapify(ready)
    with _GradMode(create_graph):
        while ready:
            node = _heapq.heappop(ready)[1]
            g = grads.pop(node, None)
            if g is None:
                for p in node.parents:
                    if p is not None:
                        waits[p] -= 1
                        if not waits[p]:
                            _heapq.heappush(ready, (p.order, p))
                continue
            leaf, notes = node.leaf, node.kept
            if needed is not None and node not in needed and node not in ends:
                continue
            if asked is not None and node in needed and node in asked:      # on the way to another one: before its hooks
                found[node] = g
            if leaf is not None:
                if leaf._hooks:
                    was, g = g, _called(leaf._hooks, g)
                    if g is not was:
                        own.discard(node)
            elif notes is not None:
                if notes.before:
                    g = _before(notes.before, g)
                if notes.hooks:
                    g = _called(notes.hooks, g)
            if asked is not None:
                if node in asked and node not in needed:
                    found[node] = g
            else:
                t = leaf if leaf is not None else None if notes is None else notes.tensor
                if t is not None and (only is None or node in only):
                    if t.grad is None:
                        t.grad = g if create_graph else _fresh(g)
                    elif create_graph:
                        t.grad = t.grad + g
                    else:
                        _np.add(t.grad._a, g._a, out=t.grad._a)
                    if leaf is not None and leaf._after_grad:
                        for hook in list(leaf._after_grad.values()):
                            hook(leaf)
            if leaf is not None or needed is not None and node not in needed:
                continue
            back = node.back
            if back is None:
                raise RuntimeError(_USED)
            watch = node.watch
            for version, was in zip(watch[::2], watch[1::2]) if watch is not None else ():
                if version[0] != was:
                    raise RuntimeError(_changed_since(node, version[0], was))
            kept = node.out
            if kept is None:
                parts = back(g)
            else:
                out = _wrap(kept)
                out._wants, out.grad_fn = True, node
                parts = back(g, out)
            if not retain and (watch is not None or kept is not None):
                node.back = node.out = None
            if notes is not None and notes.after:
                parts = _after(notes.after, parts, g)
            for p, gp in zip(node.parents, parts):
                if p is None:
                    continue
                waits[p] -= 1
                if not waits[p]:
                    _heapq.heappush(ready, (p.order, p))
                if gp is None:
                    continue
                if gp._a.dtype is not p.kind:
                    gp = _cast(gp, _DTYPES[p.kind.name])
                if p not in grads:
                    grads[p] = gp
                elif create_graph or p not in own:
                    grads[p] = grads[p] + gp
                    own.add(p)
                else:
                    _np.add(grads[p]._a, gp._a, out=grads[p]._a)
    return found


def _fresh(g):
    """A gradient for a tensor to keep: in memory of its own, so that changing it changes nothing else."""
    return _wrap(g._a.copy())


def grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, only_inputs=True, allow_unused=None, is_grads_batched=False, materialize_grads=False):
    """torch.autograd.grad: the gradients of outputs with respect to inputs, as a tuple."""
    outputs = [outputs] if isinstance(outputs, Tensor) else list(outputs)
    single = isinstance(inputs, Tensor)
    inputs = [inputs] if single else list(inputs)
    seeds = [None] * len(outputs) if grad_outputs is None else ([grad_outputs] if isinstance(grad_outputs, Tensor) else list(grad_outputs))
    for i, (o, s) in enumerate(zip(outputs, seeds)):
        if not o._wants:
            raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
        if s is None:
            if o._a.size != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            seeds[i] = _wrap(_np.ones(o._a.shape, o._a.dtype))
    for t in inputs:
        if not t._wants:
            raise RuntimeError("One of the differentiated Tensors does not require grad")
    found = _backward(outputs, seeds, create_graph, retain_graph, inputs)
    out = []
    for t in inputs:
        g = found.get(_edge(t))
        if g is None and materialize_grads:
            g = zeros_like(t)
        if g is None and not allow_unused:
            raise RuntimeError("One of the differentiated Tensors appears to not have been used in the graph. Set allow_unused=True if this is the desired behavior.")
        out.append(g)
    return tuple(out)


def _cast(t, d):
    """t as dtype d; the gradient comes back as t's dtype."""
    was = t.dtype
    return _made(t._a.astype(d.np), "ToCopyBackward0", (t,), lambda g: (_cast(g, was) if was.category >= 2 else None,))


def _reduce_to(g, shape):
    """A gradient of a broadcast result, summed back down to the shape of an operand."""
    shape = tuple(shape)
    if tuple(g.shape) == shape:
        return g
    extra = g.ndim - len(shape)
    dims = tuple(range(extra)) + tuple(extra + i for i, n in enumerate(shape) if n == 1 and g.shape[extra + i] != 1)
    g = g.sum(dim=dims, keepdim=True)           # all at once: the order of the additions is PyTorch's then
    return g.reshape(shape) if extra else g


def _wrapped_int(v, d):
    """A Python whole number as dtype d holds it: PyTorch wraps it around, it does not refuse it."""
    bits = 8 * d.itemsize
    v &= (1 << bits) - 1
    return v - (1 << bits) if d.is_signed and v >> (bits - 1) else v


def _operand(x, d):
    """x (a tensor or a Python number) as an array or number of dtype d."""
    if isinstance(x, Tensor):
        return x._a if x._a.dtype is d.np else x._a.astype(d.np)
    if d.category == 1 and isinstance(x, _b.int) and not isinstance(x, _b.bool):
        return _np.asarray(_wrapped_int(x, d), d.np)
    if d.category <= 1 and isinstance(x, _b.float):
        return _np.asarray(_b.int(x), d.np)
    return _np.asarray(x, d.np)


def _beside(x, d):
    """As _operand, for a number beside an array of dtype d: a float is left as it is, and takes the array's kind."""
    if not isinstance(x, Tensor) and d.category >= 2 and not isinstance(x, complex):
        return _b.float(x)
    return _operand(x, d)


def _tensors(*xs):
    return tuple(x for x in xs if isinstance(x, Tensor))


def _lift(x, like):
    """A Python number as a tensor beside `like`, for the gradient functions."""
    return x if isinstance(x, Tensor) else _wrap(_np.asarray(x, like._a.dtype if not isinstance(x, complex) or like.dtype.category == 3 else like.dtype.to_complex().np))


def _check(x, name):
    if not isinstance(x, (Tensor, _b.int, _b.float, complex, _b.bool)):
        if isinstance(x, (_np.ndarray, _np.generic)):
            return _wrap(_np.asarray(x))
        raise TypeError(f"{name}(): argument must be Tensor or Number, not {type(x).__name__}")
    return x


# ---- item by item ------------------------------------------------------------------------

def _binary(name, fn, ga=None, gb=None, reads=("", ""), floats=False, node=None):
    """An operation of two operands. `ga(g, a, b)` and `gb(g, a, b)` are the gradients of the two;
    `reads` says which operands each of them looks at. Without them the result has no gradient."""
    node = node or name.capitalize() + "Backward0"

    def op(input, other, *, out=None):
        a, b = _check(input, name), _check(other, name)
        if type(a) is not Tensor and not isinstance(a, Tensor) and not isinstance(b, Tensor):
            a = tensor(a)
        if isinstance(a, Tensor) and isinstance(b, Tensor) and a._a.dtype is b._a.dtype:
            d = a.dtype
        else:
            d = result_type(a, b)
        if floats and d.category < 2:
            d = _STATE["float"]
        if d is bool_ and name == "sub":
            raise NotImplementedError("Subtraction, the `-` operator, with two bool tensors is not supported. Use the `^` or `logical_xor()` operator instead.")
        try:
            made = fn(_beside(a, d), _beside(b, d))
        except ValueError:
            raise RuntimeError(_mismatch(a, b)) from None
        if ga is None or not _STATE["grad"]:
            result = _wrap(made)
        else:
            wa, wb = isinstance(a, Tensor) and a._wants, isinstance(b, Tensor) and b._wants
            if not wa and not wb:
                result = _wrap(made)
            else:
                read = (reads[0] if wa else "") + (reads[1] if wb else "")
                watch = tuple([t for t, n in ((a, "a"), (b, "b")) if n in read and isinstance(t, Tensor)])
                # what is not read is not kept alive by the graph
                sa, sb = a if "a" in read else None, b if "b" in read else None
                da, db = a._a.shape if wa else None, b._a.shape if wb else None
                result = _made(made, node, (a if wa else _NOTHING, b if wb else _NOTHING),
                               lambda g: (_reduce_to(ga(g, sa, sb), da) if wa else None, _reduce_to(gb(g, sa, sb), db) if wb else None), watch)
        return result if out is None else _replace(out, result)
    op.__name__ = name
    return op


def _mismatch(a, b):
    x, y = list(a.shape), list(b.shape)
    for k in range(1, _b.min(len(x), len(y)) + 1):
        if x[-k] != y[-k] and 1 not in (x[-k], y[-k]):
            return f"The size of tensor a ({x[-k]}) must match the size of tensor b ({y[-k]}) at non-singleton dimension {_b.max(len(x), len(y)) - k}"
    return "the shapes of the tensors do not go together"


_same = lambda g, a, b: g
_add = _binary("add", _np.add, _same, _same)
_sub = _binary("sub", _np.subtract, _same, lambda g, a, b: -g)

def _conj_of(x):
    """What a gradient is multiplied by for an operand: its conjugate, when it is complex."""
    return x.conj() if isinstance(x, Tensor) and x.dtype.category == 3 else x.conjugate() if isinstance(x, complex) else x


mul = _binary("mul", _np.multiply, lambda g, a, b: g * _conj_of(b), lambda g, a, b: g * _conj_of(a), ("b", "a"))
true_divide = _binary("div", _np.divide, lambda g, a, b: g / _conj_of(b), lambda g, a, b: -g * _conj_of((a / b) / b), ("b", "ab"), floats=True)
maximum = _binary("maximum", _np.maximum, lambda g, a, b: _share_of(g, a, b, False), lambda g, a, b: _share_of(g, a, b, True), ("ab", "ab"))
minimum = _binary("minimum", _np.minimum, lambda g, a, b: _share_of(g, b, a, False), lambda g, a, b: _share_of(g, b, a, True), ("ab", "ab"))
atan2 = _binary("atan2", _np.arctan2, lambda g, a, b: g * (b * (a * a + b * b).reciprocal()), lambda g, a, b: g * (-a * (a * a + b * b).reciprocal()), ("ab", "ab"), floats=True)
fmod = _binary("fmod", _np.fmod, _same, lambda g, a, b: -g * div(a, b, rounding_mode="trunc"), ("", "ab"))
remainder = _binary("remainder", _np.remainder, _same, lambda g, a, b: -g * div(a, b, rounding_mode="floor"), ("", "ab"))
eq, ne, lt, le, gt, ge = (_binary(n, f) for n, f in (
    ("eq", _np.equal), ("ne", _np.not_equal), ("lt", _np.less), ("le", _np.less_equal), ("gt", _np.greater), ("ge", _np.greater_equal)))
bitwise_and, bitwise_or, bitwise_xor = (_binary(n, f) for n, f in (
    ("bitwise_and", _np.bitwise_and), ("bitwise_or", _np.bitwise_or), ("bitwise_xor", _np.bitwise_xor)))
bitwise_left_shift, bitwise_right_shift = _binary("bitwise_left_shift", _np.left_shift), _binary("bitwise_right_shift", _np.right_shift)
not_equal, less, less_equal, greater, greater_equal, multiply, arctan2 = ne, lt, le, gt, ge, mul, atan2


_linear, _linear_back, _attention, _attention_back, _embed, _embed_back, _fused, _sum, _map, _map_back, _layer_norm, _layer_norm_back, _adam, _sgd, \
    _threads, _log_softmax, _soft_back, _cross_entropy, _cross_entropy_back, \
    _native_math, _softmax, _matmul, _net, _choose = _np._networks()


def _level(d, *xs):
    """Arrays of one shape and of dtype d, in order, from tensors whose shapes go together; None when d is not float32 or float64."""
    if d is not float32 and d is not float64:
        return None
    arrays = [_operand(x, d) for x in xs]
    if _b.any(a.shape != arrays[0].shape for a in arrays):
        try:
            dims = _np.broadcast_shapes(*[a.shape for a in arrays])
        except ValueError:
            return None
        arrays = [_np._stretch(a, dims) for a in arrays]
    return [_np._n_ordered(a) for a in arrays]


def add(input, other, *, alpha=1, out=None):
    """input + alpha * other, the product and the sum rounded once, as PyTorch's are."""
    if alpha == 1:
        return _add(input, other, out=out)
    if isinstance(input, Tensor) and isinstance(other, Tensor):
        arrays = _level(result_type(input, other), input, other)
        if arrays is not None:
            da, db = input._a.shape, other._a.shape
            made = _made(_fused(0, *arrays, None, alpha), "AddBackward0", (input, other),
                         lambda g: (_reduce_to(g, da) if input._wants else None, _reduce_to(g * alpha, db) if other._wants else None))
            return made if out is None else _replace(out, made)
    return _add(input, mul(other, alpha), out=out)


def sub(input, other, *, alpha=1, out=None):
    if alpha == 1 or not isinstance(other, Tensor) or other.dtype.category < 2:
        return _sub(input, other if alpha == 1 else mul(other, alpha), out=out)
    return add(input, other, alpha=-alpha, out=out)


subtract = sub


def rsub(input, other, *, alpha=1):
    return sub(other, input, alpha=alpha)


def _share_of(g, a, b, second):
    """The gradient of maximum(a, b) for a, or for b when `second`: all of it where that one was
    taken, half where the two are equal."""
    g = where(a == b, g / 2, g)
    return g.masked_fill((a > b) if second else (a < b), 0)


def floor_divide(a, b):
    a, b = _check(a, "floor_divide"), _check(b, "floor_divide")
    a = a if isinstance(a, Tensor) or isinstance(b, Tensor) else tensor(a)
    d = result_type(a, b)
    return _wrap(_np.floor_divide(_operand(a, d), _operand(b, d)))


def div(input, other, *, rounding_mode=None, out=None):
    if rounding_mode is None:
        return true_divide(input, other, out=out)
    if rounding_mode not in ("floor", "trunc"):
        raise RuntimeError(f"div expected rounding_mode to be one of None, 'trunc', or 'floor' but found '{rounding_mode}'")
    input, other = _check(input, "div"), _check(other, "div")
    if not isinstance(input, Tensor) and not isinstance(other, Tensor):
        input = tensor(input)
    d = result_type(input, other)
    x, y = _operand(input, d), _operand(other, d)
    if rounding_mode == "floor":
        made = _np.floor_divide(x, y)
    elif d.category >= 2:
        made = _np.trunc(_np.divide(x, y))
    else:
        q = _np.floor_divide(x, y)
        made = q + ((_np.remainder(x, y) != 0) & ((x < 0) != (y < 0)))
    ts = [t if isinstance(t, Tensor) and t._wants else _NOTHING for t in (input, other)]
    return _made(_np.asarray(made), "DivBackward1", tuple(ts), lambda g: tuple(zeros_like(t) if t._wants else None for t in ts))


divide = div


def pow(input, exponent, *, out=None):
    input, exponent = _check(input, "pow"), _check(exponent, "pow")
    if not isinstance(input, Tensor) and not isinstance(exponent, Tensor):
        input = tensor(input)
    d = result_type(input, exponent)
    if d.category == 1 and not isinstance(exponent, Tensor) and exponent < 0:
        raise RuntimeError("Integers to negative integer powers are not allowed.")
    if isinstance(input, Tensor) and not isinstance(exponent, Tensor) and d.category == 2 and exponent in (2, 3, 0.5, -0.5, -1, -2):
        x = _operand(input, d)          # the powers PyTorch multiplies out
        made = {2: lambda: x * x, 3: lambda: x * x * x, 0.5: lambda: _np.sqrt(x), -0.5: lambda: 1 / _np.sqrt(x), -1: lambda: 1 / x, -2: lambda: 1 / (x * x)}[exponent]()
    else:
        made = _np.power(_operand(input, d), _operand(exponent, d))
    wa, we = isinstance(input, Tensor) and input._wants, isinstance(exponent, Tensor) and exponent._wants

    def back(g, result=None):
        ga = ge = None
        if wa:
            if isinstance(exponent, Tensor):
                ga = _reduce_to(where(exponent == 0, 0.0, g * (exponent * input ** (exponent - 1))), input.shape)
            else:
                ga = zeros_like(g) if exponent == 0 else g * _conj_of(exponent * input ** (exponent - 1))
        if we:
            base = input if isinstance(input, Tensor) else _lift(input, exponent)
            ge = _reduce_to(g * where((base == 0) & (exponent >= 0), 0.0, result * base.log()), exponent.shape)
        return ga, ge
    made = _made(made, "PowBackward1" if isinstance(exponent, Tensor) else "PowBackward0",
                 (input if wa else _NOTHING, exponent if we else _NOTHING), back, _tensors(input, exponent), keep=we)
    return made if out is None else _replace(out, made)


_MATH = {name: i for i, name in enumerate("exp expm1 log log2 log10 log1p sin cos tan asin acos atan sinh cosh tanh atanh erf erfc exp2 sigmoid".split())}


def _complex_expm1(x):
    a, b = _np.real(x), _np.imag(x)
    half = _np.sin(b / 2)
    return _np.expm1(a) * _np.cos(b) - 2 * half * half + 1j * (_np.exp(a) * _np.sin(b))


def _complex_log1p(x):
    a, b = _np.real(x), _np.imag(x)
    return _np.log1p(a * (a + 2) + b * b) / 2 + 1j * _np.arctan2(b, a + 1)


_COMPLEX = {"log10": lambda x: _np.log(x) / _LOG10, "log2": lambda x: _np.log(x) / _LOG2, "expm1": _complex_expm1, "log1p": _complex_log1p}


def _math_fn(name, general):
    """A function of mathematics: PyTorch's own (SLEEF's) for floats, `general` for the rest."""
    code = _MATH[name]

    def fn(x):
        d = x.dtype
        if d is float32.np and name not in ("sinh", "cosh") or d is float64.np:
            return _native_math(code, _np._n_ordered(x)) if x.size else x.copy()
        if d is float16.np:
            return fn(x.astype(float32.np)).astype(d)
        if d.kind == "c" and name in _COMPLEX:
            return _COMPLEX[name](x).astype(d, copy=False)
        return general(x)
    return fn


def _from_result(code, g, o, steps):
    """A gradient worked out from the result by one native loop; by its steps when it is itself recorded."""
    if _STATE["grad"] or o._a.dtype.name not in ("float32", "float64") or g._a.dtype is not o._a.dtype or not o._a.ndim:
        return steps()
    return _wrap(_map_back(code, _np._n_ordered(g._a), _np._n_ordered(o._a)))


_NOT_HOLOMORPHIC = {"abs", "conj", "real", "sign", "floor", "ceil", "trunc"}


def _unary(name, fn, back=None, reads="x", floats=True, node=None):
    """An operation of one operand. `back(g, x, o)` gives the gradient; `reads` says whether it looks
    at the operand (x), at the result (o) or at neither."""
    node = node or name.capitalize() + "Backward0"
    of_x, of_o = "x" in reads, "o" in reads

    def op(input, *, out=None):
        if not isinstance(input, Tensor):
            raise TypeError(f"{name}(): argument 'input' (position 1) must be Tensor, not {type(input).__name__}")
        x = input._a
        if floats and input.dtype.category < 2:
            x = x.astype(_STATE["float"].np)
        made = fn(x)
        if back is None or not input._wants or not _STATE["grad"]:
            result = _wrap(made)
        else:
            saved = input if of_x else None
            if x.dtype.kind == "c" and name not in _NOT_HOLOMORPHIC:     # times the conjugate of the derivative
                then = (lambda g, o: (back(g.conj(), saved, o).conj(),)) if of_o else (lambda g: (back(g.conj(), saved, None).conj(),))
            else:
                then = (lambda g, o: (back(g, saved, o),)) if of_o else (lambda g: (back(g, saved, None),))
            result = _made(made, node, (input,), then,
                           (input,) if of_x else (), keep=of_o)
        return result if out is None else _replace(out, result)
    op.__name__ = name
    return op


_LOG2, _LOG10 = 0.6931471805599453, 2.3025850929940456
neg = _unary("neg", _np.negative, lambda g, x, o: -g, "", floats=False)
abs = _unary("abs", _np.absolute, lambda g, x, o: g * x.sgn(), floats=False)
sqrt = _unary("sqrt", _np.sqrt, lambda g, x, o: g / (2 * o), "o")
exp = _unary("exp", _math_fn("exp", _np.exp), lambda g, x, o: g * o, "o")
exp2 = _unary("exp2", _math_fn("exp2", _np.exp2), lambda g, x, o: g * o * _LOG2, "o")
expm1 = _unary("expm1", _math_fn("expm1", _np.expm1), lambda g, x, o: g * (o + 1), "o")
log = _unary("log", _math_fn("log", _np.log), lambda g, x, o: g / x)
log2 = _unary("log2", _math_fn("log2", _np.log2), lambda g, x, o: g / (x * _LOG2))
log10 = _unary("log10", _math_fn("log10", _np.log10), lambda g, x, o: g / (x * _LOG10))
log1p = _unary("log1p", _math_fn("log1p", _np.log1p), lambda g, x, o: g / (x + 1))
sin = _unary("sin", _math_fn("sin", _np.sin), lambda g, x, o: g * x.cos())
cos = _unary("cos", _math_fn("cos", _np.cos), lambda g, x, o: g * -x.sin())
tan = _unary("tan", _math_fn("tan", _np.tan), lambda g, x, o: g * (1 + o * o), "o")
asin = _unary("asin", _math_fn("asin", _np.arcsin), lambda g, x, o: g * (-x * x + 1).rsqrt())
acos = _unary("acos", _math_fn("acos", _np.arccos), lambda g, x, o: g * -(-x * x + 1).rsqrt())
atan = _unary("atan", _math_fn("atan", _np.arctan), lambda g, x, o: g / (x * x + 1))
sinh = _unary("sinh", _math_fn("sinh", _np.sinh), lambda g, x, o: g * x.cosh())
cosh = _unary("cosh", _math_fn("cosh", _np.cosh), lambda g, x, o: g * x.sinh())
tanh = _unary("tanh", _math_fn("tanh", _np.tanh), lambda g, x, o: _from_result(6, g, o, lambda: g * (1 - o * o)), "o")
asinh = _unary("asinh", _np.arcsinh, lambda g, x, o: g * (x * x + 1).rsqrt())
acosh = _unary("acosh", _np.arccosh, lambda g, x, o: g * (x * x - 1).rsqrt() if x.dtype.category == 2 else g / ((x + 1).sqrt() * (x - 1).sqrt()))
atanh = _unary("atanh", _math_fn("atanh", _np.arctanh), lambda g, x, o: g * 1 / (1 - x * x))
floor, ceil, trunc, sign = (_unary(n, f, lambda g, x, o: zeros_like(g), "", floats=False) for n, f in (
    ("floor", _np.floor), ("ceil", _np.ceil), ("trunc", _np.trunc), ("sign", lambda x: _sign(x))))
sgn = sign
square = _unary("square", lambda x: x * x, lambda g, x, o: g * (2 * x), floats=False, node="PowBackward0")
reciprocal = _unary("reciprocal", lambda x: 1 / x, lambda g, x, o: -g * (o * o), "o")
rsqrt = _unary("rsqrt", lambda x: 1 / _np.sqrt(x), lambda g, x, o: -0.5 * g * (o * o * o), "o")
sigmoid = _unary("sigmoid", _math_fn("sigmoid", lambda x: 1 / (1 + _np.exp(-x))), lambda g, x, o: _from_result(5, g, o, lambda: g * ((1 - o) * o)), "o")
erf = _unary("erf", _math_fn("erf", lambda x: _by_number(_math.erf, x)), lambda g, x, o: (2 / _math.sqrt(_math.pi)) * (-(x * x)).exp() * g)
erfc = _unary("erfc", _math_fn("erfc", lambda x: _by_number(_math.erfc, x)), lambda g, x, o: (-2 / _math.sqrt(_math.pi)) * (-(x * x)).exp() * g)
isnan, isinf, isfinite, signbit, logical_not = (_unary(n, f, floats=False) for n, f in (
    ("isnan", _np.isnan), ("isinf", _np.isinf), ("isfinite", _np.isfinite), ("signbit", _np.signbit), ("logical_not", _np.logical_not)))
conj = _unary("conj", _np.conjugate, lambda g, x, o: g.conj(), "", floats=False)
real = _unary("real", _np.real, lambda g, x, o: g + 0j, "", floats=False)
negative, absolute, arcsin, arccos, arctan, arcsinh, arccosh, arctanh, fix = neg, abs, asin, acos, atan, asinh, acosh, atanh, trunc


def _sign(x):
    """1, -1 or 0; 0 also for what is not a number."""
    if x.dtype.kind == "b":
        return x.copy()
    out = _np.asarray(_np.sign(x))
    return _np.where(_np.isnan(x), _np.asarray(0, x.dtype), out) if x.dtype.kind == "f" else out


def _by_number(fn, x):
    return _np.array([fn(v) for v in x.reshape(-1).tolist()], dtype=x.dtype).reshape(x.shape)


def bitwise_not(input):
    return _wrap(_np.logical_not(input._a) if input.dtype is bool_ else _np.invert(input._a))


def round(input, *, decimals=0):
    if input.dtype.category < 2:
        return input.clone()
    return _made(_np.round(input._a, decimals), "RoundBackward0", (input,), lambda g: (zeros_like(g),))


def _logical(name, fn):
    def op(input, other):
        a = input._a if isinstance(input, Tensor) else _np.asarray(input)
        b = other._a if isinstance(other, Tensor) else _np.asarray(other)
        return _wrap(fn(a != 0, b != 0))
    op.__name__ = name
    return op


logical_and, logical_or, logical_xor = _logical("logical_and", _np.logical_and), _logical("logical_or", _np.logical_or), _logical("logical_xor", _np.logical_xor)


def clamp(input, min=None, max=None):
    if min is None and max is None:
        raise RuntimeError("torch.clamp: At least one of 'min' or 'max' must not be None")
    out = input
    if min is not None:
        out = maximum(out, min) if isinstance(min, Tensor) else _clamp_side(out, min, True)
    if max is not None:
        out = minimum(out, max) if isinstance(max, Tensor) else _clamp_side(out, max, False)
    return out


def _clamp_side(x, bound, low):
    d = result_type(x, bound)
    a = _operand(x, d)
    made = _np.maximum(a, _beside(bound, d)) if low else _np.minimum(a, _beside(bound, d))
    return _made(made, "ClampMinBackward0" if low else "ClampMaxBackward0", (x,), lambda g: (where((x >= bound) if low else (x <= bound), g, 0.0),), (x,))


clip = clamp


def where(condition, input=None, other=None):
    if input is None and other is None:
        return nonzero(condition, as_tuple=True)
    d = result_type(input, other)
    c = condition._a
    if c.dtype.kind != "b":
        c = c != 0
    made = _choose(c, _operand(input, d), _operand(other, d))
    if made is None:
        raise RuntimeError(_mismatch(*[x for x in (condition, input, other) if isinstance(x, Tensor)][:2]))
    wa, wb = isinstance(input, Tensor) and input._wants, isinstance(other, Tensor) and other._wants
    if not (wa or wb) or not _STATE["grad"]:
        return _wrap(made)
    da, db = input._a.shape if wa else None, other._a.shape if wb else None
    return _made(made, "WhereBackward0", (input if wa else _NOTHING, other if wb else _NOTHING),
                 lambda g: (_reduce_to(where(condition, g, 0.0), da) if wa else None, _reduce_to(where(condition, 0.0, g), db) if wb else None), (condition,))


def lerp(input, end, weight):
    if isinstance(weight, Tensor):
        if not weight._a.ndim and not weight._wants:
            return lerp(input, end, weight.item())
        return where(weight.abs() < 0.5, input + weight * (end - input), end - (end - input) * (1 - weight))
    arrays = _level(input.dtype, input, end)
    if arrays is None:
        return input + weight * (end - input) if _b.abs(weight) < 0.5 else end - (end - input) * (1 - weight)
    da, db = input._a.shape, end._a.shape
    return _made(_fused(1, *arrays, None, weight), "LerpBackward0", (input, end), lambda g: (_reduce_to(g * (1 - weight), da), _reduce_to(g * weight, db)))


def addcmul(input, tensor1, tensor2, *, value=1):
    arrays = _level(result_type(input, tensor1, tensor2), input, tensor1, tensor2)
    if arrays is None:
        return input + (value * tensor1 if value != 1 else tensor1) * tensor2
    shapes = [x._a.shape for x in (input, tensor1, tensor2)]
    return _made(_fused(2, *arrays, value), "AddcmulBackward0", (input, tensor1, tensor2),
                 lambda g: (_reduce_to(g, shapes[0]), _reduce_to(g * (tensor2 * value), shapes[1]) if tensor1._wants else None,
                            _reduce_to(g * (tensor1 * value), shapes[2]) if tensor2._wants else None), (tensor1, tensor2))


def addcdiv(input, tensor1, tensor2, *, value=1):
    return input + (value * tensor1 if value != 1 else tensor1) / tensor2


def _show(t):
    if _is_meta(t):
        more = ("" if t.dtype in (_STATE["float"], int64, bool_) else f", dtype=torch.{t.dtype.name}") + (", requires_grad=True" if t._wants else "")
        return f"tensor(..., device='meta', size={tuple(t._a.shape)}{more})"
    return _print.show(t, _STATE["float"])


def _over(a, b):
    """a / b as the operator has it: a number over a tensor is the number times one over the tensor."""
    return true_divide(a, b) if isinstance(a, Tensor) else b.reciprocal() * a


_OPERATORS = {1: _add, 2: _sub, 3: mul, 4: _over, 100: lt, 101: le, 102: eq, 103: ne, 104: gt, 105: ge}
