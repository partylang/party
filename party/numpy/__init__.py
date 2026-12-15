"""party.numpy: the NumPy cup. The part of NumPy's interface that Party has, on
Party's own engine.

    import party.numpy as np

Arrays, their operations, sorting, matrix products and random numbers are in
_core.py, which is Python that Party compiles when this package is first
imported. This file is the Python on top: indexing, shapes as tuples, dtypes,
the names NumPy gives things.

What is not here yet is handed to NumPy itself when NumPy is installed: the
arrays are copied over, NumPy does the work, the answer is copied back, and
`party.numpy.fallbacks` remembers which names went that way. Without NumPy
such a name raises an error that says so.

Every number is a 64-bit float inside. An array remembers the dtype it was
given and shows its numbers as that; whole numbers are exact up to 2**53, and
float32 arithmetic is done in 64 bits, so it agrees with NumPy's to rounding.
"""
import builtins as _b
import math as _math
import os as _os

from .. import accel as _accel

_core = _accel.load(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_core.py"))
_c = _core

FLOAT, INT, BOOL = 0, 1, 2
pi, e, inf, nan, newaxis = _math.pi, _math.e, _math.inf, _math.nan, None
euler_gamma = 0.5772156649015329
fallbacks = set()       # names that NumPy itself answered


class dtype:
    """What an array's numbers are meant as. All of them are 64-bit floats inside."""

    def __init__(self, name):
        name = name.name if isinstance(name, dtype) else _NAMES.get(name, name)
        if name not in _KINDS:
            raise TypeError(f"party.numpy does not have the data type {name!r}")
        self.name, self.kind = name, _KINDS[name]

    def __eq__(self, other):
        try:
            return self.name == dtype(other).name
        except TypeError:
            return False

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"dtype('{self.name}')"

    __str__ = lambda self: self.name
    itemsize = property(lambda self: {"bool": 1, "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4, "uint32": 4, "float32": 4}.get(self.name, 8))


_KINDS = {"float64": FLOAT, "float32": FLOAT, "float16": FLOAT, "int64": INT, "int32": INT, "int16": INT, "int8": INT,
          "uint64": INT, "uint32": INT, "uint16": INT, "uint8": INT, "bool": BOOL}
_NAMES = {float: "float64", int: "int64", bool: "bool", "float": "float64", "int": "int64", "f8": "float64", "f4": "float32", "i8": "int64",
          "i4": "int32", "u1": "uint8", "b1": "bool", "double": "float64", "single": "float32", "bool_": "bool", "intp": "int64", "?": "bool"}
float64, float32, float16 = dtype("float64"), dtype("float32"), dtype("float16")
int64, int32, int16, int8 = dtype("int64"), dtype("int32"), dtype("int16"), dtype("int8")
uint64, uint32, uint16, uint8 = dtype("uint64"), dtype("uint32"), dtype("uint16"), dtype("uint8")
bool_ = dtype("bool")
double, single, intp = float64, float32, int64
_DEFAULT = {FLOAT: float64, INT: int64, BOOL: bool_}


def _unsupported(what):
    return NotImplementedError(f"party.numpy does not have {what} yet")


def _nested(flat, shape, at=0):
    if not shape:
        return flat[at], at + 1
    out = []
    for _ in range(shape[0]):
        part, at = _nested(flat, shape[1:], at)
        out.append(part)
    return out, at


class ndarray:
    __slots__ = ("_h", "_shape", "dtype", "__weakref__")
    __array_priority__ = 100

    def __init__(self, handle, dt=None):
        self._h, self._shape = handle, None
        self.dtype = dt if dt is not None else _DEFAULT[_c.kind_of(handle)]

    def __del__(self):
        try:
            _c.free(self._h)
        except Exception:       # the interpreter is shutting down
            pass

    # ---- what it is ----------------------------------------------------------
    @property
    def shape(self):
        if self._shape is None:
            self._shape = tuple(_c.shape_of(self._h))
        return self._shape

    @shape.setter
    def shape(self, value):
        fresh = self.reshape(value)
        self._h, fresh._h = fresh._h, self._h
        self._shape = None

    ndim = property(lambda self: len(self.shape))
    size = property(lambda self: _math.prod(self.shape))
    itemsize = property(lambda self: self.dtype.itemsize)
    nbytes = property(lambda self: self.size * self.dtype.itemsize)
    T = property(lambda self: self.transpose())
    flat = property(lambda self: iter(self.ravel().tolist()))

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def _number(self, value):
        kind = self.dtype.kind
        return _b.bool(value) if kind == BOOL else _b.int(value) if kind == INT else value

    def item(self, *index):
        if index:
            return self[index if len(index) > 1 else index[0]].item()
        return self._number(_c.item(self._h))

    def tolist(self):
        flat = _c.data_of(self._h)
        if self.dtype.kind != FLOAT:
            flat = [self._number(x) for x in flat]
        return _nested(flat, self.shape)[0]

    def __float__(self):
        return _b.float(_c.item(self._h))

    def __int__(self):
        return _b.int(_c.item(self._h))

    __index__ = __int__

    def __bool__(self):
        if self.size != 1:
            raise ValueError("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()")
        return _c.item(self._h) != 0

    def __iter__(self):
        if not self.shape:
            raise TypeError("iteration over a 0-d array")
        return (self[i] for i in range(self.shape[0]))

    def __contains__(self, value):
        return _b.bool((self == value).any())

    def __repr__(self):
        return "array(" + _show(self.tolist()) + ("" if self.dtype.name in ("float64", "int64", "bool") else f", dtype={self.dtype.name}") + ")"

    __str__ = lambda self: _show(self.tolist(), "")

    # ---- views, copies, shapes -------------------------------------------------
    def _window(self, off, shape, steps, dt=None):
        return ndarray(_c.view(self._h, off, list(shape), list(steps), (dt or self.dtype).kind), dt or self.dtype)

    def copy(self):
        return ndarray(_c.copy(self._h), self.dtype)

    def astype(self, dt, copy=True):
        dt = dtype(dt)
        return ndarray(_c.astype(self._h, dt.kind), dt)

    def view(self):
        layout = _c.layout_of(self._h)
        return self._window(layout[0], self.shape, layout[1:])

    def reshape(self, *shape):
        if len(shape) == 1 and not isinstance(shape[0], _b.int):
            shape = tuple(shape[0])
        shape = [_b.int(d) for d in shape]
        if shape.count(-1) > 1:
            raise ValueError("can only specify one unknown dimension")
        if -1 in shape:
            known = -_math.prod(shape)
            shape[shape.index(-1)] = self.size // known if known else 0
        if _math.prod(shape) != self.size:
            raise ValueError(f"cannot reshape array of size {self.size} into shape {tuple(shape)}")
        base = self if _c.contiguous(self._h) else self.copy()
        steps = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            steps[i] = steps[i + 1] * shape[i + 1]
        return base._window(_c.layout_of(base._h)[0], shape, steps)

    def ravel(self):
        return self.reshape(-1)

    def flatten(self):
        return self.reshape(-1).copy()

    def transpose(self, *axes):
        if len(axes) == 1 and not isinstance(axes[0], _b.int):
            axes = tuple(axes[0]) if axes[0] is not None else ()
        order = [a % self.ndim for a in axes] if axes else list(range(self.ndim))[::-1]
        if sorted(order) != list(range(self.ndim)):
            raise ValueError("axes don't match array")
        layout = _c.layout_of(self._h)
        return self._window(layout[0], [self.shape[a] for a in order], [layout[1 + a] for a in order])

    def swapaxes(self, first, second):
        order = list(range(self.ndim))
        order[first], order[second] = order[second], order[first]
        return self.transpose(order)

    def squeeze(self, axis=None):
        axes = None if axis is None else {a % self.ndim for a in (axis if isinstance(axis, tuple) else (axis,))}
        if axes is not None and _b.any(self.shape[a] != 1 for a in axes):
            raise ValueError("cannot select an axis to squeeze out which has size not equal to one")
        layout = _c.layout_of(self._h)
        keep = [i for i, d in enumerate(self.shape) if not (d == 1 and (axes is None or i in axes))]
        return self._window(layout[0], [self.shape[i] for i in keep], [layout[1 + i] for i in keep])

    def __getitem__(self, index):
        plan = self._plan(index)
        if plan[0] == "window":
            return self._window(*plan[1:])
        if plan[0] == "mask":
            return ndarray(_c.mask_select(self._h, plan[1]._h), self.dtype)
        if plan[0] == "rows":
            return ndarray(_c.take_rows(self._h, plan[1]._h), self.dtype)
        return _fallback("ndarray.__getitem__", lambda real: real[0][_real_index(index)], self)

    def __setitem__(self, index, value):
        plan = self._plan(index)
        src = value if isinstance(value, ndarray) else array(value)
        if plan[0] == "window":
            target = self._window(*plan[1:])
            if isinstance(value, (_b.int, _b.float, _b.bool)):
                _c.fill(target._h, _b.float(value))
            else:
                _c.assign(target._h, src._h)
        elif plan[0] == "mask":
            _c.mask_assign(self._h, plan[1]._h, src._h)
        elif plan[0] == "rows":
            _c.put_rows(self._h, plan[1]._h, src._h)
        else:
            raise _unsupported("assignment through this kind of index")

    def _plan(self, index):
        """How an index is answered: a window on the same buffer, a mask, rows picked by whole numbers, or not by this file."""
        if isinstance(index, ndarray) or (isinstance(index, list) and index):
            picks = index if isinstance(index, ndarray) else array(index)
            return ("mask", picks) if picks.dtype.kind == BOOL else ("rows", picks) if picks.dtype.kind == INT else ("other",)
        parts = index if isinstance(index, tuple) else (index,)
        if _b.any(isinstance(p, (ndarray, list)) for p in parts):
            return ("other",)
        given = _b.sum(1 for p in parts if p is not None and p is not Ellipsis)
        if given > self.ndim:
            raise IndexError(f"too many indices for array: array is {self.ndim}-dimensional, but {given} were indexed")
        if Ellipsis in parts:
            at = parts.index(Ellipsis)
            parts = parts[:at] + (slice(None),) * (self.ndim - given) + parts[at + 1:]
        layout = _c.layout_of(self._h)
        off, shape, steps, dim = layout[0], [], [], 0
        for p in parts:
            if p is None:
                shape.append(1)
                steps.append(0)
                continue
            size, step = self.shape[dim], layout[1 + dim]
            if isinstance(p, slice):
                start, stop, by = p.indices(size)
                count = _b.max(0, (stop - start + (by - 1 if by > 0 else by + 1)) // by)
                off += start * step
                shape.append(count)
                steps.append(step * by)
            else:
                try:
                    at = p.__index__()
                except AttributeError:
                    raise IndexError("only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices") from None
                if not -size <= at < size:
                    raise IndexError(f"index {at} is out of bounds for axis {dim} with size {size}")
                off += (at % size) * step
            dim += 1
        for d in range(dim, self.ndim):
            shape.append(self.shape[d])
            steps.append(layout[1 + d])
        return ("window", off, shape, steps)

    # ---- arithmetic ----------------------------------------------------------
    def _two(self, other, op, swapped=False):
        if isinstance(other, ndarray):
            return ndarray(_c.binary(op, other._h, self._h) if swapped else _c.binary(op, self._h, other._h), _result(op, self.dtype, other.dtype))
        if isinstance(other, _b.bool):
            kind = BOOL
        elif isinstance(other, _b.int):
            kind = INT
        elif isinstance(other, _b.float):
            kind = FLOAT
        elif isinstance(other, (list, tuple)):
            return self._two(array(other), op, swapped)
        else:
            return NotImplemented
        return ndarray(_c.binary_number(op, self._h, _b.float(other), kind, swapped), _result(op, self.dtype, _DEFAULT[kind], True))

    __add__ = lambda self, o: self._two(o, 1)
    __radd__ = lambda self, o: self._two(o, 1, True)
    __sub__ = lambda self, o: self._two(o, 2)
    __rsub__ = lambda self, o: self._two(o, 2, True)
    __mul__ = lambda self, o: self._two(o, 3)
    __rmul__ = lambda self, o: self._two(o, 3, True)
    __truediv__ = lambda self, o: self._two(o, 4)
    __rtruediv__ = lambda self, o: self._two(o, 4, True)
    __floordiv__ = lambda self, o: self._two(o, 5)
    __rfloordiv__ = lambda self, o: self._two(o, 5, True)
    __mod__ = lambda self, o: self._two(o, 6)
    __rmod__ = lambda self, o: self._two(o, 6, True)
    __pow__ = lambda self, o: self._two(o, 7)
    __rpow__ = lambda self, o: self._two(o, 7, True)
    __eq__ = lambda self, o: self._two(o, 10)
    __ne__ = lambda self, o: self._two(o, 11)
    __lt__ = lambda self, o: self._two(o, 12)
    __le__ = lambda self, o: self._two(o, 13)
    __gt__ = lambda self, o: self._two(o, 14)
    __ge__ = lambda self, o: self._two(o, 15)
    __and__ = lambda self, o: self._two(o, 16 if self.dtype.kind == BOOL else 21)
    __rand__ = __and__
    __or__ = lambda self, o: self._two(o, 17 if self.dtype.kind == BOOL else 22)
    __ror__ = __or__
    __xor__ = lambda self, o: self._two(o, 18 if self.dtype.kind == BOOL else 23)
    __rxor__ = __xor__
    __hash__ = None

    def _into(self, result):
        """An operator that changes the array where it is: its items take the result's."""
        if result is NotImplemented:
            return result
        _c.assign(self._h, result._h)
        return self

    __iadd__ = lambda self, o: self._into(self._two(o, 1))
    __isub__ = lambda self, o: self._into(self._two(o, 2))
    __imul__ = lambda self, o: self._into(self._two(o, 3))
    __itruediv__ = lambda self, o: self._into(self._two(o, 4))
    __ifloordiv__ = lambda self, o: self._into(self._two(o, 5))
    __imod__ = lambda self, o: self._into(self._two(o, 6))
    __ipow__ = lambda self, o: self._into(self._two(o, 7))

    __neg__ = lambda self: ndarray(_c.unary(1, self._h), self.dtype)
    __pos__ = lambda self: self.copy()
    __abs__ = lambda self: ndarray(_c.unary(2, self._h), self.dtype)
    __invert__ = lambda self: ndarray(_c.unary(24, self._h), bool_) if self.dtype.kind == BOOL else (self * -1) - 1

    def __matmul__(self, other):
        return matmul(self, other)

    def __rmatmul__(self, other):
        return matmul(other, self)

    dot = lambda self, other: dot(self, other)

    # ---- one number, or one for each row --------------------------------------
    def _reduce(self, op, axis, keepdims, dt=None):
        if isinstance(axis, tuple):
            out = self
            for a in sorted((x % self.ndim for x in axis), reverse=True):
                out = out._reduce(op, a, keepdims, dt)
            return out
        h = _c.reduce(op, self._h, -1000 if axis is None else axis, keepdims)
        if dt is None:
            kind = _c.kind_of(h)
            dt = self.dtype if kind == self.dtype.kind else _DEFAULT[kind]
        out = ndarray(h, dt)
        return out if out.shape else out.item()

    sum = lambda self, axis=None, keepdims=False: self._reduce(1, axis, keepdims)
    prod = lambda self, axis=None, keepdims=False: self._reduce(2, axis, keepdims)
    min = lambda self, axis=None, keepdims=False: self._reduce(3, axis, keepdims)
    max = lambda self, axis=None, keepdims=False: self._reduce(4, axis, keepdims)
    mean = lambda self, axis=None, keepdims=False: self._reduce(5, axis, keepdims, float64 if self.dtype.name != "float32" else float32)
    any = lambda self, axis=None, keepdims=False: self._reduce(6, axis, keepdims)
    all = lambda self, axis=None, keepdims=False: self._reduce(7, axis, keepdims)
    argmin = lambda self, axis=None, keepdims=False: self._reduce(8, axis, keepdims)
    argmax = lambda self, axis=None, keepdims=False: self._reduce(9, axis, keepdims)

    def var(self, axis=None, ddof=0, keepdims=False):
        centre = self.mean(axis=axis, keepdims=True)
        apart = self - centre
        count = self.size if axis is None else _math.prod(self.shape[a] for a in (axis if isinstance(axis, tuple) else (axis,)))
        total = (apart * apart).sum(axis=axis, keepdims=keepdims)
        return total / (count - ddof)

    def std(self, axis=None, ddof=0, keepdims=False):
        return sqrt(self.var(axis, ddof, keepdims))

    def ptp(self, axis=None):
        return self.max(axis) - self.min(axis)

    def cumsum(self, axis=None):
        return ndarray(_c.accumulate(1, self._h, -1000 if axis is None else axis))

    def cumprod(self, axis=None):
        return ndarray(_c.accumulate(2, self._h, -1000 if axis is None else axis))

    def clip(self, min=None, max=None):
        return ndarray(_c.clip(self._h, _b.float(min or 0), _b.float(max or 0), min is not None, max is not None),
                       self.dtype if not _b.any(isinstance(v, _b.float) for v in (min, max)) or self.dtype.kind == FLOAT else float64)

    def round(self, decimals=0):
        return around(self, decimals)

    def sort(self, axis=-1):
        _run(_c.assign, self, _c_owned(_c.sort(self._h, axis)))

    def argsort(self, axis=-1):
        return ndarray(_c.argsort(self._h, -1000 if axis is None else axis))

    def nonzero(self):
        return nonzero(self)

    def fill(self, value):
        _c.fill(self._h, _b.float(value))

    def take(self, indices, axis=None):
        return take(self, indices, axis)

    def repeat(self, repeats, axis=None):
        return repeat(self, repeats, axis)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *args, **kwargs: _fallback("ndarray." + name, lambda real: getattr(real[0], name)(*real[1:], **kwargs), self, *args)


def _c_owned(handle):
    return ndarray(handle)


def _run(fn, *args):
    """Calls the engine with arrays among the arguments. They are held here until it returns:
    an array made on the way (`a.ravel()`) must not be freed before the engine has read it."""
    return fn(*[a._h if isinstance(a, ndarray) else a for a in args])


def _result(op, a, b, number=False):
    """The dtype of a op b."""
    if 10 <= op <= 18:
        return bool_
    if op == 4 or op in (19, 20):
        return float32 if a.name == b.name == "float32" or (number and a.name == "float32") else float64
    if a.kind == FLOAT or b.kind == FLOAT:
        if number:
            return a if a.kind == FLOAT else float64
        return float32 if {a.name, b.name} <= {"float32", "float16"} or (a.name == "float32" and b.kind != FLOAT and b.itemsize <= 2) or (b.name == "float32" and a.kind != FLOAT and a.itemsize <= 2) else float64
    if a.kind == BOOL and b.kind == BOOL:
        return bool_ if op in (21, 22, 23, 8, 9) else int64 if op not in (1, 3) else bool_
    if number:
        return a if a.kind == INT else int64
    if a.kind == BOOL:
        return b
    if b.kind == BOOL:
        return a
    return a if a.itemsize >= b.itemsize else b


def _show(value, comma=","):
    if isinstance(value, list):
        return "[" + (comma + " ").join(_show(v, comma) for v in value) + "]"
    if isinstance(value, _b.float):
        return "nan" if value != value else ("inf" if value > 0 else "-inf") if value in (inf, -inf) else (f"{value:.0f}." if value == _b.int(value) and _b.abs(value) < 1e16 else repr(value))
    return str(value)


# ---- making arrays ---------------------------------------------------------------

def _flat(data, out):
    """A nested list's numbers in row order, added to `out`; its shape, and the kind of its numbers."""
    if isinstance(data, ndarray):
        out += _c.data_of(data._h)
        return list(data.shape), data.dtype.kind
    if isinstance(data, (list, tuple)):
        shape, kind = None, BOOL
        for part in data:
            inner, k = _flat(part, out)
            if shape is None:
                shape = inner
            elif shape != inner:
                raise ValueError("setting an array element with a sequence. The requested array has an inhomogeneous shape")
            kind = FLOAT if FLOAT in (kind, k) else INT if INT in (kind, k) else BOOL
        return [len(data)] + (shape or []), kind if data else FLOAT
    if isinstance(data, _b.bool):
        out.append(1.0 if data else 0.0)
        return [], BOOL
    if isinstance(data, _b.int):
        if not -9007199254740992 <= data <= 9007199254740992:
            raise _unsupported("whole numbers beyond 2**53")
        out.append(_b.float(data))
        return [], INT
    if isinstance(data, _b.float):
        out.append(data)
        return [], FLOAT
    try:
        return _flat(data.tolist(), out)        # a NumPy array, or anything else that can say what it holds
    except AttributeError:
        raise TypeError(f"party.numpy cannot make an array from {type(data).__name__}") from None


def array(data, dtype=None, copy=True):
    if isinstance(data, ndarray):
        if dtype is None:
            return data.copy() if copy else data
        return data.astype(dtype)
    numbers = []
    shape, kind = _flat(data, numbers)
    out = ndarray(_c.new(numbers, shape, kind))
    return out if dtype is None or globals()["dtype"](dtype).name == out.dtype.name else out.astype(dtype)


def asarray(data, dtype=None):
    return array(data, dtype, copy=False)


asanyarray = ascontiguousarray = asarray


def _dims(shape):
    return [_b.int(shape)] if isinstance(shape, _b.int) else [_b.int(d) for d in shape]


def _made(shape, value, dt):
    dt = dtype(dt)
    return ndarray(_c.full(_dims(shape), _b.float(value), dt.kind), dt)


def zeros(shape, dtype=float64):
    return _made(shape, 0.0, dtype)


def ones(shape, dtype=float64):
    return _made(shape, 1.0, dtype)


def empty(shape, dtype=float64):
    return _made(shape, 0.0, dtype)


def full(shape, fill_value, dtype=None):
    return _made(shape, fill_value, dtype or (bool_ if isinstance(fill_value, _b.bool) else int64 if isinstance(fill_value, _b.int) else float64))


def zeros_like(a, dtype=None):
    return _made(a.shape, 0.0, dtype or a.dtype)


def ones_like(a, dtype=None):
    return _made(a.shape, 1.0, dtype or a.dtype)


def full_like(a, fill_value, dtype=None):
    return _made(a.shape, fill_value, dtype or a.dtype)


empty_like = zeros_like


def arange(start, stop=None, step=1, dtype=None):
    if stop is None:
        start, stop = 0, start
    whole = _b.all(isinstance(v, _b.int) for v in (start, stop, step))
    dt = globals()["dtype"](dtype) if dtype is not None else (int64 if whole else float64)
    return ndarray(_c.arange(_b.float(start), _b.float(stop), _b.float(step), dt.kind), dt)


def linspace(start, stop, num=50, endpoint=True):
    return ndarray(_c.linspace(_b.float(start), _b.float(stop), _b.int(num), endpoint))


def eye(N, M=None, k=0, dtype=float64):
    dt = globals()["dtype"](dtype)
    return ndarray(_c.eye(N, N if M is None else M, k, dt.kind), dt)


def identity(n, dtype=float64):
    return eye(n, dtype=dtype)


def diag(v, k=0):
    v = asarray(v)
    if v.ndim == 1:
        n = len(v) + _b.abs(k)
        out = zeros((n, n), v.dtype)
        for i in range(len(v)):
            out[i - _b.min(k, 0), i + _b.max(k, 0)] = v[i]
        return out
    return array([v[i - _b.min(k, 0), i + _b.max(k, 0)].item() for i in range(_b.max(0, _b.min(v.shape[0] + _b.min(k, 0), v.shape[1] - _b.max(k, 0))))], v.dtype)


def meshgrid(x, y, indexing="xy"):
    x, y = asarray(x), asarray(y)
    if indexing == "xy":
        return [x.reshape(1, -1) + zeros((len(y), 1), x.dtype), y.reshape(-1, 1) + zeros((1, len(x)), y.dtype)]
    return [x.reshape(-1, 1) + zeros((1, len(y)), x.dtype), y.reshape(1, -1) + zeros((len(x), 1), y.dtype)]


# ---- item by item ---------------------------------------------------------------

def _two(op, reflected=None):
    def fn(a, b):
        if not isinstance(a, ndarray):
            if isinstance(b, ndarray) and isinstance(a, (_b.int, _b.float, _b.bool)):
                return b._two(a, op, True)
            a = array(a)
        out = a._two(b, op)
        return out if out.shape else out.item()
    return fn


add, subtract, multiply, divide, floor_divide, mod, power = (_two(op) for op in (1, 2, 3, 4, 5, 6, 7))
true_divide, remainder = divide, mod
maximum, minimum = _two(8), _two(9)
equal, not_equal, less, less_equal, greater, greater_equal = (_two(op) for op in (10, 11, 12, 13, 14, 15))
logical_and, logical_or, logical_xor = _two(16), _two(17), _two(18)
arctan2, hypot = _two(19), _two(20)
bitwise_and, bitwise_or, bitwise_xor = _two(21), _two(22), _two(23)


def _one(op, keeps=False, truth=False):
    def fn(a):
        number = not isinstance(a, (ndarray, list, tuple))
        a = asarray(a)
        dt = bool_ if truth else a.dtype if (keeps or a.dtype.name == "float32") and not (not keeps and a.dtype.kind != FLOAT) else float64
        out = ndarray(_c.unary(op, a._h), dt)
        return out.item() if number else out
    return fn


negative, absolute, sqrt, exp, log, log2, log10 = _one(1, True), _one(2, True), _one(3), _one(4), _one(5), _one(6), _one(7)
abs = fabs = absolute
sin, cos, tan, arcsin, arccos, arctan, sinh, cosh, tanh = (_one(op) for op in (8, 9, 10, 11, 12, 13, 14, 15, 16))
floor, ceil, trunc, rint = _one(17), _one(18), _one(19), _one(20)
sign, square, reciprocal, positive = _one(21, True), _one(22, True), _one(23), _one(31, True)
logical_not, isnan, isinf, isfinite = _one(24, truth=True), _one(25, truth=True), _one(26, truth=True), _one(27, truth=True)
expm1, log1p, cbrt = _one(28), _one(29), _one(30)


def around(a, decimals=0):
    a = asarray(a)
    if decimals == 0:
        return ndarray(_c.unary(20, a._h), a.dtype)
    scale = 10.0 ** decimals
    return ndarray(_run(_c.unary, 20, a * scale)) / scale


round = around


def where(condition, x=None, y=None):
    condition = asarray(condition)
    if x is None and y is None:
        return nonzero(condition)
    x, y = asarray(x), asarray(y)
    return ndarray(_c.where(condition._h, x._h, y._h), _result(1, x.dtype, y.dtype))


def clip(a, a_min=None, a_max=None):
    return asarray(a).clip(a_min, a_max)


def nonzero(a):
    a = asarray(a)
    places = _c.nonzero(a._h)
    out, span = [], a.size
    for d in a.shape:
        span //= d
        out.append(array([(p // span) % d for p in places], int64) if places else zeros(0, int64))
    return tuple(out)


def argwhere(a):
    found = nonzero(a)
    return stack(found, axis=1) if found and len(found[0]) else zeros((0, asarray(a).ndim), int64)


def count_nonzero(a):
    return len(_run(_c.nonzero, asarray(a)))


# ---- one number, or one for each row ----------------------------------------------

def _method(name):
    def fn(a, *args, **kwargs):
        return getattr(asarray(a), name)(*args, **kwargs)
    return fn


sum, prod, mean, var, std, any, all, argmin, argmax, cumsum, cumprod, ptp = (_method(n) for n in (
    "sum", "prod", "mean", "var", "std", "any", "all", "argmin", "argmax", "cumsum", "cumprod", "ptp"))
amin = min = _method("min")
amax = max = _method("max")
reshape, ravel, transpose, squeeze, swapaxes, argsort, copy = (_method(n) for n in ("reshape", "ravel", "transpose", "squeeze", "swapaxes", "argsort", "copy"))


def median(a, axis=None):
    a = sort(asarray(a), axis=axis)
    count = a.size if axis is None else a.shape[axis]
    index = [slice(None)] * a.ndim if axis is not None else []
    low, high = (count - 1) // 2, count // 2
    if axis is None:
        return (a[low] + a[high]).item() / 2 if isinstance(a[low], ndarray) else (a[low] + a[high]) / 2
    first, second = list(index), list(index)
    first[axis], second[axis] = low, high
    return (a[tuple(first)] + a[tuple(second)]) / 2


def average(a, weights=None):
    a = asarray(a)
    return a.mean() if weights is None else (a * asarray(weights)).sum() / asarray(weights).sum()


def sort(a, axis=-1):
    a = asarray(a)
    return ndarray(_c.sort(a._h, -1000 if axis is None else axis), a.dtype)


def unique(a):
    a = asarray(a)
    return ndarray(_c.unique(a._h), a.dtype)


def searchsorted(a, v, side="left"):
    number = not isinstance(v, (ndarray, list, tuple))
    out = ndarray(_run(_c.searchsorted, asarray(a), asarray(v), side == "right"))
    return out.item() if number else out


def allclose(a, b, rtol=1e-05, atol=1e-08):
    return _b.bool(isclose(a, b, rtol, atol).all())


def isclose(a, b, rtol=1e-05, atol=1e-08):
    a, b = asarray(a), asarray(b)
    return (absolute(a - b) <= atol + rtol * absolute(b)) | (a == b)


def array_equal(a, b):
    a, b = asarray(a), asarray(b)
    return a.shape == b.shape and _b.bool((a == b).all())


# ---- shapes ---------------------------------------------------------------------

def concatenate(arrays, axis=0):
    arrays = [asarray(a) for a in arrays]
    if axis is None:
        arrays, axis = [a.ravel() for a in arrays], 0
    dt = arrays[0].dtype
    for a in arrays[1:]:
        dt = _result(1, dt, a.dtype)
    return ndarray(_c.concatenate([a._h for a in arrays], axis), dt)


def expand_dims(a, axis):
    a = asarray(a)
    shape = list(a.shape)
    shape.insert(axis % (a.ndim + 1), 1)
    return a.reshape(shape)


def stack(arrays, axis=0):
    arrays = [asarray(a) for a in arrays]
    return concatenate([expand_dims(a, axis) for a in arrays], axis % (arrays[0].ndim + 1))


def vstack(arrays):
    return concatenate([atleast_2d(a) for a in arrays], 0)


def hstack(arrays):
    arrays = [asarray(a) for a in arrays]
    return concatenate(arrays, 0 if arrays[0].ndim == 1 else 1)


def column_stack(arrays):
    return concatenate([a.reshape(-1, 1) if a.ndim == 1 else a for a in (asarray(x) for x in arrays)], 1)


def atleast_1d(a):
    a = asarray(a)
    return a if a.ndim else a.reshape(1)


def atleast_2d(a):
    a = asarray(a)
    return a if a.ndim >= 2 else a.reshape(1, -1)


def split(a, sections, axis=0):
    a = asarray(a)
    size = a.shape[axis]
    if isinstance(sections, _b.int):
        if size % sections:
            raise ValueError("array split does not result in an equal division")
        cuts = [size // sections * i for i in range(1, sections)]
    else:
        cuts = list(sections)
    out, start = [], 0
    for stop in cuts + [size]:
        index = [slice(None)] * a.ndim
        index[axis] = slice(start, stop)
        out.append(a[tuple(index)])
        start = stop
    return out


def moveaxis(a, source, destination):
    a = asarray(a)
    order = [d for d in range(a.ndim) if d != source % a.ndim]
    order.insert(destination % a.ndim, source % a.ndim)
    return a.transpose(order)


def flip(a, axis=None):
    a = asarray(a)
    axes = range(a.ndim) if axis is None else (axis,) if isinstance(axis, _b.int) else axis
    index = [slice(None)] * a.ndim
    for d in axes:
        index[d] = slice(None, None, -1)
    return a[tuple(index)]


def take(a, indices, axis=None):
    a = asarray(a)
    picks = asarray(indices)
    if axis is None:
        return ndarray(_run(_c.take_rows, a.ravel(), picks), a.dtype)
    moved = moveaxis(a, axis, 0)
    out = ndarray(_run(_c.take_rows, moved, picks.ravel()), a.dtype)
    out = moveaxis(out, 0, axis)
    return out if picks.ndim == 1 else out.reshape(a.shape[:axis % a.ndim] + picks.shape + a.shape[axis % a.ndim + 1:])


def repeat(a, repeats, axis=None):
    a = asarray(a)
    if axis is None:
        a, axis = a.ravel(), 0
    return take(a, [i for i in range(a.shape[axis]) for _ in range(repeats)], axis)


def tile(a, reps):
    a = asarray(a)
    reps = (reps,) if isinstance(reps, _b.int) else tuple(reps)
    a = a.reshape((1,) * (len(reps) - a.ndim) + a.shape)
    reps = (1,) * (a.ndim - len(reps)) + reps
    for d, r in enumerate(reps):
        a = concatenate([a] * r, d) if r != 1 else a
    return a


def shape(a):
    return asarray(a).shape


def size(a):
    return asarray(a).size


def ndim(a):
    return asarray(a).ndim


# ---- matrices -------------------------------------------------------------------

def matmul(a, b):
    a, b = asarray(a), asarray(b)
    if not a.ndim or not b.ndim:
        raise ValueError("matmul: Input operand does not have enough dimensions")
    left, right = a.ndim == 1, b.ndim == 1
    out = ndarray(_run(_c.matmul, a.reshape(1, -1) if left else a, b.reshape(-1, 1) if right else b), _result(3, a.dtype, b.dtype))
    if left and right:
        return out.item()
    return out.reshape(out.shape[:-2] + out.shape[-1:]) if left else out.reshape(out.shape[:-1]) if right else out


def dot(a, b):
    a, b = asarray(a), asarray(b)
    if not a.ndim or not b.ndim:
        return a * b
    if a.ndim <= 2 and b.ndim <= 2:
        return matmul(a, b)
    raise _unsupported("dot of arrays of more than two dimensions")


def inner(a, b):
    return dot(a, b)


def outer(a, b):
    return matmul(asarray(a).reshape(-1, 1), asarray(b).reshape(1, -1))


def trace(a):
    a = asarray(a)
    return _b.sum(a[i, i].item() for i in range(_b.min(a.shape[0], a.shape[1])))


class _Linalg:
    class LinAlgError(ValueError):
        pass

    def solve(self, a, b):
        try:
            return ndarray(_run(_c.solve, asarray(a).astype(float64), asarray(b).astype(float64)))
        except ZeroDivisionError:
            raise self.LinAlgError("Singular matrix") from None

    def inv(self, a):
        a = asarray(a)
        return self.solve(a, eye(a.shape[0]))

    def det(self, a):
        return _run(_c.det, asarray(a).astype(float64))

    def norm(self, x, ord=None, axis=None):
        x = asarray(x)
        if ord is None or ord == 2 and (x.ndim == 1 or axis is not None) or ord == "fro":
            return sqrt((x * x).sum(axis=axis))
        if ord == 1 and (x.ndim == 1 or axis is not None):
            return absolute(x).sum(axis=axis)
        if ord == inf and (x.ndim == 1 or axis is not None):
            return absolute(x).max(axis=axis)
        return _fallback("linalg.norm", lambda real: _real.linalg.norm(real[0], ord, axis), x)

    def matrix_power(self, a, n):
        out = eye(asarray(a).shape[0])
        for _ in range(n):
            out = out @ a
        return out

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *args, **kwargs: _fallback("linalg." + name, lambda real: getattr(_real.linalg, name)(*real, **kwargs), *args)


linalg = _Linalg()


# ---- random numbers -------------------------------------------------------------

class Generator:
    """Random numbers from Party's own generator: repeatable from a seed, but not NumPy's numbers."""

    def __init__(self, seed=None):
        if seed is not None:
            _c.seed(_b.int(seed))

    def seed(self, n=None):
        _c.seed(_b.int(n or 0))

    def random(self, size=None):
        return self._sized(_c.random, size)

    def _sized(self, make, size, *more):
        out = ndarray(make(*more, _dims(size if size is not None else ())))
        return out if size is not None else out.item()

    def rand(self, *shape):
        return ndarray(_c.random(_dims(shape))) if shape else ndarray(_c.random([])).item()

    def randn(self, *shape):
        return ndarray(_c.normal(_dims(shape), 0.0, 1.0)) if shape else ndarray(_c.normal([], 0.0, 1.0)).item()

    def standard_normal(self, size=None):
        return self.normal(0.0, 1.0, size)

    def normal(self, loc=0.0, scale=1.0, size=None):
        out = ndarray(_c.normal(_dims(size if size is not None else ()), _b.float(loc), _b.float(scale)))
        return out if size is not None else out.item()

    def uniform(self, low=0.0, high=1.0, size=None):
        out = ndarray(_c.random(_dims(size if size is not None else ()))) * (high - low) + low
        return out if size is not None else out.item()

    def integers(self, low, high=None, size=None):
        if high is None:
            low, high = 0, low
        out = ndarray(_c.integers(_b.int(low), _b.int(high), _dims(size if size is not None else ())))
        return out if size is not None else out.item()

    randint = integers

    def permutation(self, x):
        if isinstance(x, _b.int):
            return ndarray(_c.permutation(x))
        x = asarray(x)
        return ndarray(_run(_c.take_rows, x, _c_owned(_c.permutation(len(x)))), x.dtype)

    def shuffle(self, x):
        _run(_c.assign, x, self.permutation(x))

    def choice(self, a, size=None, replace=True):
        a = arange(a) if isinstance(a, _b.int) else asarray(a)
        if replace:
            picks = self.integers(0, len(a), size if size is not None else ())
        else:
            picks = self.permutation(len(a))[:_math.prod(_dims(size if size is not None else 1))]
            picks = picks.reshape(size) if size is not None else picks[0]
        return a[picks] if size is not None else a[_b.int(picks)].item()


class _Random(Generator):
    Generator = Generator

    def default_rng(self, seed=None):
        return Generator(seed)

    def RandomState(self, seed=None):
        return Generator(seed)


random = _Random()


# ---- what NumPy itself answers ---------------------------------------------------

try:
    import numpy as _real
except ImportError:
    _real = None


def _to_real(x):
    if isinstance(x, ndarray):
        return _real.array(x.tolist(), dtype=x.dtype.name).reshape(x.shape)
    if isinstance(x, (list, tuple)):
        return type(x)(_to_real(v) for v in x)
    return x


def _real_index(index):
    return tuple(_to_real(p) for p in index) if isinstance(index, tuple) else _to_real(index)


def _from_real(x):
    if _real is not None and isinstance(x, _real.ndarray):
        name = x.dtype.name
        if name in _KINDS:
            return array(x.tolist(), dtype=name) if x.size else zeros(x.shape, name)
        return x                    # strings, objects, complex numbers: NumPy's own array
    if _real is not None and isinstance(x, _real.generic):
        return x.item()
    if isinstance(x, tuple):
        return tuple(_from_real(v) for v in x)
    if isinstance(x, list):
        return [_from_real(v) for v in x]
    return x


def _fallback(name, call, *args):
    if _real is None:
        raise _unsupported(f"`{name}`, and NumPy is not installed to answer in its place")
    fallbacks.add(name)
    return _from_real(call([_to_real(a) for a in args]))


def __getattr__(name):
    if name.startswith("_"):
        raise AttributeError(name)
    if _real is None or not hasattr(_real, name):
        raise AttributeError(f"party.numpy has no `{name}`" + ("" if _real is not None else ", and NumPy is not installed to answer in its place"))
    return _handed(name, getattr(_real, name))


class _Handed:
    """A part of NumPy that party.numpy does not have (numpy.fft, say): its functions, with arrays carried across."""

    def __init__(self, name, module):
        self.__dict__.update(_name=name, _module=module)

    def __getattr__(self, name):
        return _handed(self._name + "." + name, getattr(self._module, name))

    def __repr__(self):
        return f"<{self._name}, answered by NumPy itself>"


def _handed(name, target):
    if type(target).__name__ == "module":
        return _Handed(name, target)
    if not callable(target) or isinstance(target, type):
        return target
    return lambda *args, **kwargs: _fallback(name, lambda real: target(*real, **{k: _to_real(v) for k, v in kwargs.items()}), *args)
