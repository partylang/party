"""party.numpy's other dtypes: Python objects, text (S, U), bytes and records (V), dates (M8, m8), longdouble, and numbers
whose bytes are in the other order.

Arrays of these are ndarrays like the rest, of the native front's kind 14: their memory, windows, shapes, copies and picking
by place are done natively, and what their elements mean is worked out here, one element after the other. longdouble is a
64-bit float on this machine, as it is for NumPy; it and the numbers in the other byte order are worked on as their native
twins.
"""
import builtins as _b
import ctypes as _ct
import datetime as _dt
import functools as _functools
import types as _types
import math as _math
import operator as _operator
import re as _re
import struct as _struct
import sys as _sys
import warnings as _warnings

import party.numpy as np

WIDE = 14
_OBJECT = object


# ---------------------------------------------------------------- the dtype classes

def _dtype_class(name):
    return type(np.dtype)(name, (np.dtype,), {"__slots__": (), "__module__": "party.numpy.dtypes"})


_NATIVE_CLASSES = ("BoolDType", "Int8DType", "UInt8DType", "Int16DType", "UInt16DType", "Int32DType", "UInt32DType", "Int64DType", "UInt64DType",
                   "Float16DType", "Float32DType", "Float64DType", "Complex64DType", "Complex128DType")
_CLASSES = {name: _dtype_class(name) for name in (*_NATIVE_CLASSES, "LongDoubleDType", "CLongDoubleDType", "ObjectDType", "BytesDType", "StrDType",
                                                  "VoidDType", "DateTime64DType", "TimeDelta64DType", "StringDType")}
for _d, _name in zip(np._D, _NATIVE_CLASSES):
    _d.__class__ = _CLASSES[_name]


class _Info:
    """What a dtype of this file's has beside what every dtype has."""
    names = fields = subdtype = metadata = unit = None
    aligned, held, shape = False, False, ()

    def __init__(self, **more):
        self.__dict__.update(more)

    def but(self, **more):
        out = _Info(**self.__dict__)
        out.__dict__.update(more)
        return out


def _made(cls, name, size, kind, char, num, text, tp, order, alignment, twin=None, **info):
    d = object.__new__(_CLASSES[cls])
    d.name, d._t, d._k, d.itemsize, d.kind, d.char, d.num, d.str, d.type = name, WIDE, 9, size, kind, char, num, text, tp
    d.byteorder, d.alignment, d._twin, d._info = order, alignment, twin, _Info(**info)
    return d


def set_state(d, state):
    """Fills a dtype out of an old pickle: (version, byte order, subarray, names, fields, size, alignment, flags ...)."""
    if not isinstance(state, tuple) or len(state) not in (5, 6, 7, 8, 9):
        raise ValueError("Invalid state while unpickling. Is the pickle corrupted or created with a newer NumPy version?" if isinstance(state, tuple) else
                         "invalid state: it must be a tuple")
    version, order = state[0], state[1]
    if version not in (0, 1, 2, 3, 4) or len(state) != {0: 5, 1: 5, 2: 6, 3: 8, 4: 9}.get(version, 0) and version != 0:
        raise ValueError(f"can't handle version {version} of numpy.dtype pickle")
    subarray, names, fields = state[-6:-3] if version >= 3 and len(state) == 8 else state[2:5]
    made = d
    if subarray:
        made = _sub_dtype(subarray[0], subarray[1])
    elif names:
        own = [fields[n] for n in names]
        made = _record_dtype(list(names), [f[0] for f in own], [f[1] for f in own], [f[2] if len(f) > 2 else None for f in own], state[5] if len(state) > 5 and state[5] >= 0 else None,
                             bool(state[7] & 128) if len(state) > 7 else False)
    elif order == ">":
        made = swapped(d, ">")
    for name in np.dtype.__slots__[:-1]:
        setattr(d, name, getattr(made, name))


def of_class(cls, spec, more):
    """np.dtypes.Float64DType() and the like."""
    if cls.__name__ in ("DateTime64DType", "TimeDelta64DType") and spec is not np._NoValue:
        return _time_dtype("M" if cls.__name__[0] == "D" else "m", _given_unit(spec))
    if cls.__name__ in ("StrDType", "BytesDType", "VoidDType") and spec is not np._NoValue:
        size = _operator.index(spec)
        if size < 0 or size * (4 if cls.__name__ == "StrDType" else 1) >= 2 ** 31:
            raise TypeError(f"{cls.__name__}() size must be between 0 and {(2 ** 31 - 1) // (4 if cls.__name__ == 'StrDType' else 1)}")
        return _bytes_dtype(size) if cls.__name__ == "VoidDType" else _text_dtype(cls.__name__[0] if cls.__name__ == "BytesDType" else "U", size) \
            if cls.__name__ == "StrDType" else _text_dtype("S", size)
    if spec is not np._NoValue:
        raise TypeError(f"{cls.__name__}() takes no arguments")
    if cls.__name__ in ("VoidDType",):
        raise TypeError("VoidDType() missing the number of bytes")
    return _of_dtype_class(cls)


def reduced(d):
    """What pickle keeps of a dtype."""
    info = {} if d.metadata is None else {"metadata": d.metadata}
    if d.names is not None:
        own = [d.fields[n] for n in d.names]
        spec = {"names": list(d.names), "formats": [f[0] for f in own], "offsets": [f[1] for f in own], "titles": [f[2] if len(f) > 2 else None for f in own],
                "itemsize": d.itemsize, "aligned": d.isalignedstruct}
        return dtype_again, (spec, info)
    if d.subdtype:
        return dtype_again, (d.subdtype, info)
    return dtype_again, (d.str, info)


def dtype_again(spec, info):
    return np.dtype(spec, **info)


def field_dtype(d, key):
    """dt["name"], dt[0] or dt[["name", ...]]."""
    if d.names is None:
        raise KeyError(f"There are no fields in dtype {d}.")
    if isinstance(key, str):
        if key not in d.fields:
            raise KeyError(f"Field named {key!r} not found.")
        return d.fields[key][0]
    if isinstance(key, list):
        if not _b.all(isinstance(k, str) for k in key):
            raise TypeError("Field key must be an integer field offset, single field name, or list of field names.")
        for k in key:
            if k not in d.fields:
                raise KeyError(k)
        return _some_fields(d, key)
    try:
        at = _operator.index(key)
    except TypeError:
        raise TypeError("Field key must be an integer field offset, single field name, or list of field names.") from None
    if not -len(d.names) <= at < len(d.names):
        raise IndexError(f"Field index {at} out of range.")
    return d.fields[d.names[at]][0]


def _some_fields(d, names):
    """The record dtype with only some of the fields, where they were."""
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate field of name {next(n for n in names if names.count(n) > 1)}")
    own = [d.fields[n] for n in names]
    return _record_dtype(names, [f[0] for f in own], [f[1] for f in own], [f[2] if len(f) > 2 else None for f in own], d.itemsize, False)


def repeated(d, count):
    """dt * 3: three of them in a row as one element."""
    count = _operator.index(count)
    if count < 0:
        raise ValueError("Array length must be >= 0, not " + str(count))
    if count == 1:
        return d
    return _sub_dtype(d, (count,))


def built_in(d):
    return 0 if d.names is not None or d.subdtype or d.byteorder == ">" or d.kind in "SUV" and d.itemsize or d.kind in "mM" else 1


def flag_bits(d):
    """What elements need: 1 to hold references, 2 a list pickled, 4 a pointer, 8 to be set at first, 16 and 32 Python, 64 and 128 for records."""
    if d.kind == "O":
        return 63
    if d.names is not None:
        bits = 16 | (128 if d.isalignedstruct else 0)
        for n in d.names:
            bits |= d.fields[n][0].flags & 27
        return bits | (256 if not _b.any(d.fields[n][0].hasobject for n in d.names) and not _is_packed(d) else 0)
    return 8 if d.kind == "U" else d.subdtype[0].flags & 27 if d.subdtype else 0


def _is_packed(d):
    at = 0
    for n in d.names:
        at += d.fields[n][0].itemsize
    return at == d.itemsize


def renamed(d, names):
    """dt.names = (...): the fields under other names."""
    if d.names is None:
        raise ValueError("there are no fields defined")
    if not isinstance(names, (list, tuple)):
        raise ValueError(f"must replace all names at once with a sequence of length {len(d.names)}")
    if len(names) != len(d.names):
        raise ValueError(f"must replace all names at once with a sequence of length {len(d.names)}")
    for i, n in enumerate(names):
        if not isinstance(n, str):
            raise ValueError(f"item #{i} of names is of type {type(n).__name__} and not string")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate field names given.")
    fields = {}
    for old, new in zip(d.names, names):
        f = d.fields[old]
        fields[new] = f
        if len(f) > 2:
            fields[f[2]] = f
    d._info = d._info.but(names=tuple(names), fields=fields)


# ---------------------------------------------------------------- scalars

class flexible(np.generic):
    """Scalars whose size is not fixed."""


class character(flexible):
    """Text and bytes."""


def _as_array(x):
    """A scalar of this file's as an array without a shape."""
    return packed([x], (), x.dtype)


class _Scalar(np.generic):
    """What a scalar of this file's can do that an array can: it is done as an array."""
    __slots__ = ()
    __array_priority__ = -1000000.0
    shape, ndim, size, strides, base, flat = (), 0, 1, (), None, property(lambda self: iter([self]))
    itemsize = nbytes = property(lambda self: self.dtype.itemsize)
    T = real = property(lambda self: self)
    flags = property(lambda self: np._Flags(_closed(_as_array(self))))
    data = property(lambda self: memoryview(_as_array(self)))

    def __array__(self, dtype=None, copy=None):
        out = _as_array(self)
        return out if dtype is None else out.astype(dtype)

    def item(self, *index):
        return _as_array(self).item(*index)

    def tolist(self):
        return self.item()

    def tobytes(self, order="C"):
        return _as_array(self).tobytes()

    def astype(self, dtype, *args, **kwargs):
        return _as_array(self).astype(dtype)[()]

    def view(self, *args, **kwargs):
        return _as_array(self).view(*args, **kwargs)[()]

    def reshape(self, *shape, **kwargs):
        return _as_array(self).reshape(*shape, **kwargs)

    def copy(self, order="C"):
        return _as_array(self)[()]

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _as_array_does(name):
    def method(self, *args, **kwargs):
        return getattr(_as_array(self), name)(*args, **kwargs)
    method.__name__ = name
    return method


for _name in ("ravel", "flatten", "squeeze", "transpose", "repeat", "sum", "min", "max", "argmin", "argmax", "all", "any", "newbyteorder", "byteswap", "nonzero",
              "round", "take", "conj", "conjugate", "prod", "mean", "cumsum", "cumprod", "argsort", "sort", "fill", "put", "choose", "clip", "compress", "diagonal",
              "dot", "dump", "dumps", "ptp", "resize", "searchsorted", "setflags", "std", "var", "swapaxes", "trace", "tofile", "setfield", "getfield"):
    setattr(_Scalar, _name, _as_array_does(_name))


def _closed(a):
    a.flags.writeable = False
    return a


def _ufunc2(name, swapped=False):
    f_of = {"add": _operator.add, "subtract": _operator.sub, "multiply": _operator.mul, "divide": _operator.truediv, "floor_divide": _operator.floordiv,
            "remainder": _operator.mod, "power": _operator.pow, "divmod": divmod, "less": _operator.lt, "less_equal": _operator.le, "greater": _operator.gt,
            "greater_equal": _operator.ge}[name]

    def method(self, other):
        if type(self) is longdouble and type(other) in (longdouble, float):         # two numbers: as float64
            a, b = np.float64(self._v), np.float64(other._v if type(other) is longdouble else other)
            result = f_of(b, a) if swapped else f_of(a, b)
            return tuple(longdouble(r) for r in result) if name == "divmod" else longdouble(result) if name not in _LOGIC else result
        if _foreign_operand(self, other):
            return NotImplemented
        f = getattr(np, name)
        result = f(other, self) if swapped else f(self, other)
        if not isinstance(self, _LongNumber) or isinstance(other, np.ndarray):
            return result
        return tuple(map(lengthened, result)) if name == "divmod" else lengthened(result)        # between scalars a longdouble stays one
    return method


def _foreign_operand(self, other):
    """Whether an operator is the other operand's to do."""
    if isinstance(other, (np.ndarray, np.generic, int, float, complex, str, bytes, list, tuple, _dt.date, _dt.timedelta)) or other is None:
        return False
    if getattr(type(other), "__array_ufunc__", 0) is None:
        return True
    return not hasattr(other, "__array__") and not hasattr(other, "__array_ufunc__")


def _window_of_scalar(self, *args):
    """These scalars are Python objects: a window goes on an array that holds one."""
    return _as_array(self)._window(*args)


_Scalar._window = _window_of_scalar


class _Arithmetic:
    """The operators of scalars that are numbers or times: those of arrays."""
    __slots__ = ()


for _op, _name in {"add": "add", "sub": "subtract", "mul": "multiply", "truediv": "divide", "floordiv": "floor_divide", "mod": "remainder",
                   "pow": "power", "divmod": "divmod"}.items():
    setattr(_Arithmetic, f"__{_op}__", _ufunc2(_name))
    setattr(_Arithmetic, f"__r{_op}__", _ufunc2(_name, True))
for _op, _name in {"lt": "less", "le": "less_equal", "gt": "greater", "ge": "greater_equal"}.items():
    setattr(_Arithmetic, f"__{_op}__", _ufunc2(_name))
for _op, _name in {"neg": "negative", "pos": "positive", "abs": "absolute"}.items():
    setattr(_Arithmetic, f"__{_op}__", (lambda n: lambda self: getattr(np, n)(self))(_name))


def _equality(name, unequal):
    def method(self, other):
        if other is None or isinstance(other, (str, bytes)) and not isinstance(self, (str, bytes, datetime64, timedelta64)):
            return np.bool_(unequal)
        if _foreign_operand(self, other):
            return NotImplemented
        if isinstance(other, np.ndarray) and type(other) is not np.ndarray:         # a derived class compares first
            return (other.__ne__ if unequal else other.__eq__)(_as_array(self))
        try:
            return getattr(np, name)(self, other)
        except (TypeError, ValueError):
            return np.bool_(unequal)
    return method


class _LongNumber(_Scalar, _Arithmetic):
    """longdouble and clongdouble: a 64-bit number, or a pair of them, under a name of its own."""

    def __new__(cls, value=0, /):
        if isinstance(value, np.ndarray) and value.shape or isinstance(value, (list, tuple)):
            return np.array(value, dtype=cls)
        self = np.generic.__new__(cls)
        if isinstance(value, (str, bytes)):
            try:
                value = cls._python(value if isinstance(value, str) else value.decode())
            except ValueError:
                raise ValueError(f"could not convert string to float: {value!r}") from None
        elif isinstance(value, (np.ndarray, np.generic)):
            value = value.item()
        elif value is None:
            value = _math.nan
        if cls._python is float and isinstance(value, complex):
            raise TypeError(f"can't convert complex to {'float' if cls is longdouble else cls.__name__}")
        self._v = cls._python(value)
        return self

    def __init_subclass__(cls, **more):
        super().__init_subclass__(**more)

    def item(self, *index):
        if index and index not in ((0,), ((),), (-1,)):
            raise IndexError(f"index {index[0]} is out of bounds for size 1")
        return self

    def tolist(self):
        return self

    def __bool__(self):
        return _b.bool(self._v)

    def __complex__(self):
        return complex(self._v)

    def __hash__(self):
        return hash(self._v)

    def __format__(self, spec):
        return format(self._v, spec)

    def __str__(self):
        return str(self._twin(self._v))

    def __repr__(self):
        return f"np.{type(self).__name__}('{str(self).strip('()')}')"

    def __reduce__(self):
        return type(self), (repr(self._v),) if type(self._v) is float else (self._v,)

    __eq__, __ne__ = _equality("equal", False), _equality("not_equal", True)


class longdouble(_LongNumber, np.floating):
    _python, _twin = float, np.float64
    __eq__, __ne__, __hash__ = _LongNumber.__eq__, _LongNumber.__ne__, _LongNumber.__hash__
    __str__, __repr__, __reduce__, __format__ = _LongNumber.__str__, _LongNumber.__repr__, _LongNumber.__reduce__, _LongNumber.__format__
    dtype = property(lambda self: _LONG)
    imag = property(lambda self: longdouble(0.0))

    def __float__(self):
        return self._v

    def __int__(self):
        return int(self._v)

    def __round__(self, digits=None):
        return _b.round(self._v) if digits is None else longdouble(_b.round(self._v, digits))

    def as_integer_ratio(self):
        return self._v.as_integer_ratio()

    def is_integer(self):
        return self._v.is_integer()


class clongdouble(_LongNumber, np.complexfloating):
    _python, _twin = complex, np.complex128
    __eq__, __ne__, __hash__ = _LongNumber.__eq__, _LongNumber.__ne__, _LongNumber.__hash__
    __str__, __repr__, __reduce__, __format__ = _LongNumber.__str__, _LongNumber.__repr__, _LongNumber.__reduce__, _LongNumber.__format__
    dtype = property(lambda self: _CLONG)
    real = property(lambda self: longdouble(self._v.real))
    imag = property(lambda self: longdouble(self._v.imag))

    def __float__(self):
        _warnings.warn("Casting complex values to real discards the imaginary part", np.exceptions.ComplexWarning, stacklevel=2)
        return self._v.real

    def __int__(self):
        return int(float(self))


class str_(str, _Scalar, character):
    """A text out of an array."""
    __str__, __repr__ = str.__str__, lambda self: f"np.str_({str.__repr__(self)})"
    __hash__, __eq__, __ne__, __lt__, __le__, __gt__, __ge__ = str.__hash__, str.__eq__, str.__ne__, str.__lt__, str.__le__, str.__gt__, str.__ge__
    __add__, __mul__, __rmul__, __mod__, __len__, __iter__, __getitem__, __contains__ = (
        str.__add__, str.__mul__, str.__rmul__, str.__mod__, str.__len__, str.__iter__, str.__getitem__, str.__contains__)
    __format__ = str.__format__
    dtype = property(lambda self: _text_dtype("U", str.__len__(self)))

    def __new__(cls, value="", *args):
        if isinstance(value, (bytes, bytearray)) and not args:
            return str.__new__(cls, bytes(value).decode("ascii"))
        return str.__new__(cls, value, *args)

    def item(self, *index):
        return str(self)

    def __reduce__(self):
        return str_, (str(self),)


class bytes_(bytes, _Scalar, character):
    """Bytes out of an array."""
    __str__, __repr__ = lambda self: bytes.__repr__(self), lambda self: f"np.bytes_({bytes.__repr__(self)})"
    __hash__, __eq__, __ne__, __lt__, __le__, __gt__, __ge__ = (
        bytes.__hash__, bytes.__eq__, bytes.__ne__, bytes.__lt__, bytes.__le__, bytes.__gt__, bytes.__ge__)
    __add__, __mul__, __rmul__, __mod__, __len__, __iter__, __getitem__, __contains__ = (
        bytes.__add__, bytes.__mul__, bytes.__rmul__, bytes.__mod__, bytes.__len__, bytes.__iter__, bytes.__getitem__, bytes.__contains__)
    dtype = property(lambda self: _text_dtype("S", bytes.__len__(self)))

    def __new__(cls, value=b"", *args):
        if isinstance(value, str) and not args:
            return bytes.__new__(cls, value.encode("ascii"))
        if isinstance(value, (int, float)) and not args and not isinstance(value, _b.bool):
            return bytes.__new__(cls, str(value).encode())
        return bytes.__new__(cls, value, *args)

    def item(self, *index):
        return bytes(self)

    def __reduce__(self):
        return bytes_, (bytes(self),)


class object_(np.generic):
    """Not a type that things are instances of: np.object_(x) is x."""

    def __new__(cls, value=None, /):
        return np.array(value, dtype=object) if isinstance(value, (list, tuple)) else value


class void(_Scalar, flexible):
    """Bytes without a meaning, or a record: a window on the element it came from."""

    def __new__(cls, data, /, dtype=None):
        if dtype is None:
            if isinstance(data, (int, np.integer)) and not isinstance(data, _b.bool):
                if data < 0:
                    raise ValueError("negative dimensions are not allowed")
                return cls._of(np._new((), _bytes_dtype(int(data))))
            if isinstance(data, (bytes, bytearray, memoryview)):
                return cls._of(packed([bytes(data)], (), _bytes_dtype(len(data))))
            if isinstance(data, void):
                return cls._of(data._a.copy())
            data = np.asarray(data)
            return cls._of(data.astype(_bytes_dtype(data.itemsize))) if not data.shape else data.astype(_bytes_dtype(data.itemsize))
        dt = np.dtype(dtype)
        if dt.kind != "V":
            raise TypeError("void: descr must be a `void` dtype, not " + repr(dt))
        out = np.array(data, dtype=dt)
        return cls._of(out) if not out.shape else out

    @classmethod
    def _of(cls, a):
        self = np.generic.__new__(cls)
        self._a = a
        return self

    dtype = property(lambda self: self._a.dtype)
    base = property(lambda self: self._a.base)
    flags = property(lambda self: self._a.flags)

    def __array__(self, dtype=None, copy=None):
        return self._a if dtype is None else self._a.astype(dtype)

    def _field(self, key):
        names = self.dtype.names
        if isinstance(key, (int, np.integer)):
            if names is None:
                raise IndexError("can't index void scalar without fields")
            if not -len(names) <= key < len(names):
                raise IndexError(f"invalid index ({int(key)})")
            return names[key]
        return key

    def __getitem__(self, key):
        if type(key) is tuple and not key:
            return self
        if key is Ellipsis:
            return self._a[...]
        if not self.dtype.names:
            raise IndexError("invalid index to scalar variable." if self.dtype.names is None else "invalid index")
        return self._a[self._field(key)][()]

    def __setitem__(self, key, value):
        if key == () and isinstance(key, tuple):
            self._a[()] = value
            return
        if not self.dtype.names:
            raise IndexError("can't index void scalar without fields")
        self._a[self._field(key)] = value

    def __len__(self):
        return len(self.dtype.names or ())

    def __iter__(self):
        if self.dtype.names is None:
            raise TypeError("'numpy.void' object is not iterable")
        return (self[n] for n in self.dtype.names)

    def item(self, *index):
        return elements(self._a)[0]

    def tobytes(self, order="C"):
        return self._a.tobytes()

    def setfield(self, value, dtype, offset=0):
        getfield(self._a, dtype, offset)[...] = value

    def getfield(self, dtype, offset=0):
        return getfield(self._a, dtype, offset)[()]

    def copy(self, order="C"):
        return void._of(self._a.copy())

    def __eq__(self, other):
        return np.equal(self, other) if isinstance(other, (np.ndarray, void)) else NotImplemented

    def __ne__(self, other):
        return np.not_equal(self, other) if isinstance(other, (np.ndarray, void)) else NotImplemented

    def __delitem__(self, key):
        raise ValueError("cannot delete array elements")

    def __hash__(self):
        if self.flags.writeable and self.dtype.names is not None:
            raise TypeError("unhashable type: 'writeable void-scalar'")
        return hash(self.item() if self.dtype.names is not None else self.tobytes())

    def __repr__(self):
        if self.dtype.names is None:
            return f"np.void({_hexed(self.tobytes())})"
        cls, d = type(self), self.dtype
        name = "np.void" if cls is void else f"{cls.__module__.replace('numpy', 'np')}.{cls.__name__}"
        return f"{name}({self}, dtype={d if d.type is void else again(d, type=void)})"

    def __str__(self):
        if self.dtype.names is None:
            return _hexed(self.tobytes())
        return np._lib._record_text(self)

    def __reduce__(self):
        return _void_again, (self._a,)


def _void_again(a):
    return void._of(np.asarray(a))


def _hexed(raw):
    return "b'" + "".join(f"\\x{c:02X}" for c in raw) + "'"


# ---------------------------------------------------------------- dates

NAT = -2 ** 63
_UNITS = ("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")
_SECONDS = {"W": 604800, "D": 86400, "h": 3600, "m": 60, "s": 1}
_PARTS = {"ms": 10 ** 3, "us": 10 ** 6, "ns": 10 ** 9, "ps": 10 ** 12, "fs": 10 ** 15, "as": 10 ** 18}


def _ticks(unit):
    """(how many attoseconds a unit lasts), for the units that always last the same."""
    return _SECONDS[unit] * 10 ** 18 if unit in _SECONDS else 10 ** 18 // _PARTS[unit]


def _unit_text(unit):
    if unit[0] is None:
        return ""
    return f"[{unit[1] if unit[1] != 1 else ''}{unit[0]}]"


def _parsed_unit(text, whole):
    """The unit in "[10us]", as (name, count)."""
    if not text:
        return None, 1
    m = _re.fullmatch(r"\[(\d*)(generic|[A-Za-zμ]+)(?:/(\d+))?\]", text)
    unit = m and m.group(2).replace("μs", "us")
    if not m or unit != "generic" and unit not in _UNITS:
        raise TypeError(f'Invalid datetime unit in metadata string "{text}"' if m else f'Invalid datetime metadata string "{whole if not text.startswith("[") else text}" at position {_b.max(len(text) - 1, 0)}')
    if unit == "generic":
        return None, 1
    count = int(m.group(1) or 1)
    if m.group(3):
        for finer in _UNITS[_UNITS.index(unit) + 1:]:
            ratio = (12 if unit == "Y" else 30 * 86400 * 10 ** 18 // _ticks(finer)) if unit in "YM" else _ticks(unit) // _ticks(finer)
            if ratio % int(m.group(3)) == 0:
                return finer, count * ratio // int(m.group(3))
        raise ValueError(f"divisor ({m.group(3)}) is not a multiple of a lower-unit in datetime metadata \"{text}\"")
    return unit, count


def _civil(days):
    """(year, month, day) of a number of days after 1970-01-01."""
    days += 719468
    era, doe = divmod(days, 146097)
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    month = mp + 3 if mp < 10 else mp - 9
    return yoe + era * 400 + (month <= 2), month, doy - (153 * mp + 2) // 5 + 1


def _days(year, month, day):
    """The days from 1970-01-01 to a date."""
    year -= month <= 2
    era, yoe = divmod(year, 400)
    doy = (153 * (month - 3 if month > 2 else month + 9) + 2) // 5 + day - 1
    return era * 146097 + yoe * 365 + yoe // 4 - yoe // 100 + doy - 719468


def _moment(value, unit):
    """(days after 1970-01-01, attoseconds into the day) of a datetime64's number."""
    name, count = unit
    value *= count
    if name == "Y":
        return _days(1970 + value, 1, 1), 0
    if name == "M":
        return _days(1970 + value // 12, value % 12 + 1, 1), 0
    return divmod(value * _ticks(name), 86400 * 10 ** 18)


def _to_unit(days, rest, unit):
    """The number of a moment in a unit, rounded down."""
    name, count = unit
    if name in ("Y", "M"):
        year, month, _ = _civil(days)
        value = year - 1970 if name == "Y" else (year - 1970) * 12 + month - 1
        return value // count
    return (days * 86400 * 10 ** 18 + rest) // (_ticks(name) * count)


def _redated(value, old, new):
    """A datetime64's number in another unit."""
    if value == NAT or old == new or old[0] is None or new[0] is None:
        return value
    out = _to_unit(*_moment(value, old), new)
    if not -2 ** 63 < out < 2 ** 63:
        raise OverflowError("Overflow when converting between datetime units")
    return out


def _retimed(value, old, new):
    """A timedelta64's number in another unit."""
    if value == NAT or old == new or old[0] is None or new[0] is None:
        return value
    if old[0] in ("Y", "M") and new[0] in ("Y", "M"):
        months = value * old[1] * (12 if old[0] == "Y" else 1)
        out = months // (new[1] * (12 if new[0] == "Y" else 1))
    elif old[0] in ("Y", "M") or new[0] in ("Y", "M"):
        def long(name):                     # on the average over four centuries
            return 146097 * 86400 * 10 ** 18 // (400 if name == "Y" else 4800) if name in ("Y", "M") else _ticks(name)
        out = value * old[1] * long(old[0]) // (long(new[0]) * new[1])
    else:
        out = value * old[1] * _ticks(old[0]) // (_ticks(new[0]) * new[1])
    if not -2 ** 63 < out < 2 ** 63:
        raise OverflowError("Overflow when converting between datetime units")
    return out


def _common_unit(a, b, times=False):
    """The unit that holds both exactly."""
    if a[0] is None or a == b:
        return b
    if b[0] is None:
        return a
    calendar = [u[0] in ("Y", "M") for u in (a, b)]
    if times and calendar[0] != calendar[1]:
        raise TypeError(f"Cannot get a common metadata divisor for Numpy timedelta64 metadata [{_unit_text(a)[1:-1]}] and [{_unit_text(b)[1:-1]}] "
                        "because they have incompatible nonlinear base time units.")
    if all(calendar):
        months = [u[1] * (12 if u[0] == "Y" else 1) for u in (a, b)]
        g = _math.gcd(*months)
        return ("Y", g // 12) if a[0] == b[0] == "Y" else ("M", g)
    if any(calendar):
        return b if calendar[0] else a
    g = _math.gcd(*(u[1] * _ticks(u[0]) for u in (a, b)))
    name = a[0] if _UNITS.index(a[0]) > _UNITS.index(b[0]) else b[0]
    return name, g // _ticks(name)


_ISO = _re.compile(r"([+-]?\d{4,})(?:-(\d\d)(?:-(\d\d)(?:[T ](\d\d)(?::(\d\d)(?::(\d\d)(?:\.(\d{1,18}))?)?)?(Z|[+-]\d\d(?::?\d\d)?)?)?)?)?")


def _parsed_date(text, unit=None):
    """(number, unit) of a date written as ISO 8601 has it."""
    text = text.strip() if text.strip() != text else text
    if text in ("", "NaT", "nat", "NAT"):
        return NAT, unit or (None, 1)
    if text in ("now", "today"):
        now = _dt.datetime.now(_dt.timezone.utc)
        own = ("s", 1) if text == "now" else ("D", 1)
        days = _days(now.year, now.month, now.day)
        rest = (now.hour * 3600 + now.minute * 60 + now.second) * 10 ** 18 + now.microsecond * 10 ** 12 if text == "now" else 0
    else:
        m = _ISO.fullmatch(text)
        if not m:
            raise ValueError(f'Error parsing datetime string "{text}" at position {_wrong_at(text)}')
        year, month, day, hour, minute, second, part, zone = m.groups()
        month_, day_ = int(month or 1), int(day or 1)
        year = int(year)
        long = _MONTHS[month_ - 1] + (month_ == 2 and (year % 4 == 0 and year % 100 != 0 or year % 400 == 0)) if 1 <= month_ <= 12 else 0
        if not 1 <= month_ <= 12:
            raise ValueError(f'Month out of range in datetime string "{text}"')
        if not 1 <= day_ <= long:
            raise ValueError(f'Day out of range in datetime string "{text}"')
        if int(hour or 0) > 23:
            raise ValueError(f'Hours out of range in datetime string "{text}"')
        if int(minute or 0) > 59:
            raise ValueError(f'Minutes out of range in datetime string "{text}"')
        if int(second or 0) > 59:
            raise ValueError(f'Seconds out of range in datetime string "{text}"')
        days = _days(year, month_, day_)
        rest = (int(hour or 0) * 3600 + int(minute or 0) * 60 + int(second or 0)) * 10 ** 18 + int((part or "").ljust(18, "0"))
        own = ("Y", 1) if month is None else ("M", 1) if day is None else ("D", 1) if hour is None else ("h", 1) if minute is None else \
            ("m", 1) if second is None else ("s", 1) if part is None else (_UNITS[6 + (len(part) + 2) // 3], 1)
        if zone:
            _warnings.warn("no explicit representation of timezones available for np.datetime64", UserWarning, stacklevel=3)
            if zone != "Z":
                digits = zone[1:].replace(":", "").ljust(4, "0")
                shift = (int(digits[:2]) * 60 + int(digits[2:])) * 60 * 10 ** 18 * (-1 if zone[0] == "+" else 1)
                more, rest = divmod(rest + shift, 86400 * 10 ** 18)
                days += more
                own = own if _UNITS.index(own[0]) >= 5 else ("m", 1)
    if unit is None or unit[0] is None:
        unit = own
    elif _UNITS.index(own[0]) > _UNITS.index(unit[0]) and text not in ("now", "today"):
        raise ValueError(f"Cannot parse \"{text}\" as unit '{unit[0]}' using casting rule 'same_kind'") if not _whole_unit(days, rest, unit) or own[0] not in _SECONDS else None
    return _to_unit(days, rest, unit), unit


def read_number(word, d):
    """The number of dtype d written in a piece of text."""
    return elements(packed([word], (1,), d))[0]


def _whole_unit(days, rest, unit):
    return _UNITS.index(unit[0]) >= 3


_MONTHS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _wrong_at(text):
    """How far a date goes before it stops being one."""
    best = 0
    for n in range(1, len(text) + 1):
        if any(_re.match(p, text[:n] + rest) for p in (r"[+-]?\d{4,}$", r"[+-]?\d{4,}-\d\d$", r"[+-]?\d{4,}-\d\d-\d\d$", r"[+-]?\d{4,}-\d\d-\d\d[T ]\d\d$",
                                                       r"[+-]?\d{4,}-\d\d-\d\d[T ]\d\d:\d\d$", r"[+-]?\d{4,}-\d\d-\d\d[T ]\d\d:\d\d:\d\d$") for rest in ("",)):
            best = n
    return best


def _date_text(value, unit, at_least=None):
    """A datetime64 as ISO 8601 writes it."""
    if value == NAT:
        return "NaT"
    name = at_least or unit[0]
    if name is None:
        return str(value)
    days, rest = _moment(value, unit)
    year, month, day = _civil(days)
    text = f"{'-' if year < 0 else '+' if year > 9999 else ''}{abs(year):04d}" if year > 9999 or year < 0 else f"{year:04d}"
    if year > 9999:
        text = str(year)
    if name == "Y":
        return text
    text += f"-{month:02d}"
    if name == "M":
        return text
    text += f"-{day:02d}"
    if name in ("W", "D"):
        return text
    seconds, part = divmod(rest, 10 ** 18)
    text += f"T{seconds // 3600:02d}"
    if name == "h":
        return text
    text += f":{seconds // 60 % 60:02d}"
    if name == "m":
        return text
    text += f":{seconds % 60:02d}"
    if name == "s":
        return text
    digits = 3 * (_UNITS.index(name) - 6)
    return text + f".{part:018d}"[:digits + 1]


def _as_python_time(value, dt):
    """A datetime64's or timedelta64's number as Python's own kind: a date, a datetime, a timedelta, or a number when it has none."""
    unit = dt._info.unit
    if value == NAT:
        return None
    name = unit[0]
    if dt.kind == "M":
        if name is None or _UNITS.index(name) > 8:
            return value
        days, rest = _moment(value, unit)
        year, month, day = _civil(days)
        if not 1 <= year <= 9999:
            return value
        if name in ("Y", "M", "W", "D"):
            return _dt.date(year, month, day)
        seconds, part = divmod(rest, 10 ** 18)
        return _dt.datetime(year, month, day, seconds // 3600, seconds // 60 % 60, seconds % 60, part // 10 ** 12)
    if name is None or name in ("Y", "M") or _UNITS.index(name) > 8:
        return value
    try:
        return _dt.timedelta(microseconds=value * unit[1] * _ticks(name) // 10 ** 12)
    except OverflowError:
        return value


def _time_number(x, dt, strict=True):
    """The number of x in the unit of a dtype M8 or m8."""
    unit, dates = dt._info.unit, dt.kind == "M"
    if x is None:
        return NAT
    if isinstance(x, (datetime64, timedelta64)):
        if dates != isinstance(x, datetime64):
            if not dates:
                raise TypeError(f"Cannot cast {'NumPy datetime64' if isinstance(x, datetime64) else 'NumPy timedelta64'} scalar")
            return x._v if x._unit[0] is None or x._v == NAT else _retimed(x._v, x._unit, unit)
        return (_redated if dates else _retimed)(x._v, x._unit, unit)
    if isinstance(x, (np.ndarray, np.generic)):
        x = x.item()
    if isinstance(x, (str, bytes)):
        x = x.decode("ascii") if isinstance(x, bytes) else x
        if dates:
            return _parsed_date(x, unit)[0]
        if x in ("", "NaT", "nat"):
            return NAT
        try:
            return int(x)
        except ValueError:
            raise ValueError(f"Could not convert object to NumPy timedelta") from None
    if isinstance(x, _dt.datetime) and dates:
        if x.tzinfo is not None:
            _warnings.warn("no explicit representation of timezones available for np.datetime64", UserWarning, stacklevel=3)
            x = x.astimezone(_dt.timezone.utc)
        rest = (x.hour * 3600 + x.minute * 60 + x.second) * 10 ** 18 + x.microsecond * 10 ** 12
        return _to_unit(_days(x.year, x.month, x.day), rest, unit if unit[0] else ("us", 1))
    if isinstance(x, _dt.date) and dates:
        return _to_unit(_days(x.year, x.month, x.day), 0, unit if unit[0] else ("D", 1))
    if isinstance(x, _dt.timedelta) and not dates:
        return _retimed((x.days * 86400 + x.seconds) * 10 ** 6 + x.microseconds, ("us", 1), unit)
    if isinstance(x, _b.bool) or isinstance(x, int):
        return int(x)
    if isinstance(x, float) and x != x:
        return NAT
    if isinstance(x, float) and not strict:
        return int(x)
    raise (TypeError if isinstance(x, _dt.timedelta) else ValueError)("Could not convert object to NumPy " + ("datetime" if dates else "timedelta"))


class _Time(_Scalar, _Arithmetic):
    """datetime64 and timedelta64: a 64-bit number and what it counts."""
    _unit = (None, 1)

    @classmethod
    def _of(cls, value, unit):
        self = np.generic.__new__(cls)
        self._v, self._unit = value, unit
        return self

    def __reduce__(self):
        return _time_again, (type(self).__name__, self._v, self._unit)

    def __int__(self):
        return int(self.item())

    def __float__(self):
        return float(self.item())

    def __format__(self, spec):
        return format(str(self), spec)

    def __bool__(self):
        return self._v != 0

    def __repr__(self):
        text = f"'{self}'" if type(self) is datetime64 or self._v == NAT else str(self._v)
        unit = _unit_text(self._unit)[1:-1]
        if type(self) is datetime64 and unit in ("Y", "M", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as") and self._v != NAT:
            return f"np.datetime64({text})" if _parsed_date(str(self))[1] == self._unit else f"np.datetime64({text},'{unit}')"
        return f"np.{type(self).__name__}({text}{f',{chr(39)}{unit}{chr(39)}' if unit else ''})"

    def __hash__(self):
        if self._v == NAT:
            return object.__hash__(self)
        value = _as_python_time(self._v, self.dtype)
        return hash(self._v) if isinstance(value, int) or value is None else hash(value)

    __eq__, __ne__ = _equality("equal", False), _equality("not_equal", True)

    def __array__(self, dtype=None, copy=None):
        out = packed([self], (), self.dtype)
        return out if dtype is None else out.astype(dtype)

    def __float__(self):
        return float(self._v)


def _time_again(name, value, unit):
    return {"datetime64": datetime64, "timedelta64": timedelta64}[name]._of(value, unit)


def _given_unit(unit):
    """A unit given as text, as (text, count) or as a dtype."""
    if unit is None:
        return None
    if isinstance(unit, np.dtype):
        return unit._info.unit
    if isinstance(unit, (tuple, list)):
        if len(unit) < 2 or not isinstance(unit[1], int):
            raise TypeError("Invalid datetime metadata tuple")
        return _parsed_unit(f"[{int(unit[1])}{unit[0] if isinstance(unit[0], str) else unit[0].decode()}]", "")
    unit = unit.decode() if isinstance(unit, bytes) else unit
    return _parsed_unit(unit if unit.startswith("[") else f"[{unit}]", unit)


class datetime64(_Time):
    dtype = property(lambda self: _time_dtype("M", self._unit))

    def __new__(cls, value=None, unit=None, /):
        unit = _given_unit(unit)
        if isinstance(value, np.ndarray) and value.shape or isinstance(value, (list, tuple)):
            return np.array(value, dtype=_time_dtype("M", unit or (None, 1)))
        if value is None:
            return cls._of(NAT, unit or (None, 1))
        if isinstance(value, np.ndarray):
            value = value[()]
        if isinstance(value, (str, bytes)):
            return cls._of(*_parsed_date(value.decode("ascii") if isinstance(value, bytes) else str(value), unit))
        if isinstance(value, datetime64):
            return cls._of(_redated(value._v, value._unit, unit or value._unit), unit or value._unit)
        if isinstance(value, _dt.date):
            unit = unit or (("us", 1) if isinstance(value, _dt.datetime) else ("D", 1))
            return cls._of(_time_number(value, _time_dtype("M", unit)), unit)
        if isinstance(value, (int, np.integer)) and not isinstance(value, _b.bool):
            if unit is None or unit[0] is None:
                raise ValueError("Converting an integer to a NumPy datetime requires a specified unit")
            return cls._of(int(value), unit)
        raise ValueError("Could not convert object to NumPy datetime")

    def __str__(self):
        return _date_text(self._v, self._unit)


class timedelta64(_Time, np.signedinteger):
    __eq__, __ne__, __hash__, __repr__, __int__, __bool__, __reduce__, __float__ = (
        _Time.__eq__, _Time.__ne__, _Time.__hash__, _Time.__repr__, _Time.__int__, _Time.__bool__, _Time.__reduce__, _Time.__float__)
    dtype = property(lambda self: _time_dtype("m", self._unit))

    def __new__(cls, value=0, unit=None, /):
        unit = _given_unit(unit)
        if isinstance(value, np.ndarray) and value.shape or isinstance(value, (list, tuple)):
            return np.array(value, dtype=_time_dtype("m", unit or (None, 1)))
        if isinstance(value, np.ndarray):
            value = value[()]
        if isinstance(value, timedelta64):
            return cls._of(_retimed(value._v, value._unit, unit or value._unit), unit or value._unit)
        if isinstance(value, _dt.timedelta):
            unit = unit or ("us", 1)
        return cls._of(_time_number(value, _time_dtype("m", unit or (None, 1)), strict=False), unit or (None, 1))

    def __str__(self):
        if self._v == NAT:
            return "NaT"
        names = {"Y": "years", "M": "months", "W": "weeks", "D": "days", "h": "hours", "m": "minutes", "s": "seconds", "ms": "milliseconds",
                 "us": "microseconds", "ns": "nanoseconds", "ps": "picoseconds", "fs": "femtoseconds", "as": "attoseconds", None: "generic time units"}
        return f"{self._v * self._unit[1]} {names[self._unit[0]]}"


# ---------------------------------------------------------------- dtypes of this file's, made and described

_LONG = _made("LongDoubleDType", "float64", 8, "f", "g", 13, "<f8", longdouble, "=", 8, np._D[11])
_CLONG = _made("CLongDoubleDType", "complex128", 16, "c", "G", 16, "<c16", clongdouble, "=", 8, np._D[13])
_OBJ = _made("ObjectDType", "object", 8, "O", "O", 17, "|O", object_, "|", 8, held=True)
_texts = {}


def _text_dtype(kind, length, order="<"):
    """S or U with room for so many characters."""
    found = _texts.get((kind, length, order))
    if found is None:
        size = length * (4 if kind == "U" else 1)
        name = ("str" if kind == "U" else "bytes") + (str(size * 8) if size else "")
        found = _made("StrDType" if kind == "U" else "BytesDType", name, size, kind, kind, 19 if kind == "U" else 18,
                      f"{order if kind == 'U' else '|'}{kind}{length}", str_ if kind == "U" else bytes_,
                      "|" if kind == "S" else "=" if order == "<" else order, 4 if kind == "U" else 1)
        _texts[kind, length, order] = found
    return found


def _bytes_dtype(size):
    """V: so many bytes without a meaning."""
    found = _texts.get(("V", size))
    if found is None:
        found = _texts["V", size] = _made("VoidDType", f"void{size * 8}" if size else "void", size, "V", "V", 20, f"|V{size}", void, "|", 1)
    return found


def _time_dtype(kind, unit, order="<"):
    found = _texts.get((kind, unit, order))
    if found is None:
        text = _unit_text(unit)
        found = _texts[kind, unit, order] = _made(
            "DateTime64DType" if kind == "M" else "TimeDelta64DType", ("datetime64" if kind == "M" else "timedelta64") + text, 8, kind, kind,
            21 if kind == "M" else 22, f"{order}{kind}8{text}", datetime64 if kind == "M" else timedelta64, "=" if order == "<" else order, 8, unit=unit)
    return found


def _sub_dtype(base, shape):
    """An array of a fixed shape as one element."""
    if not shape:
        return base
    size = base.itemsize * _math.prod(shape)
    if size >= 2 ** 31:
        raise ValueError("invalid shape in fixed-type tuple: dtype size in bytes must fit into a C int.")
    return _made("VoidDType", f"void{size * 8}" if size else "void", size, "V", "V", 20, f"|V{size}", void, "|", base.alignment,
                 subdtype=(base, shape), shape=shape, held=base.hasobject)


def _record_dtype(names, dtypes, offsets=None, titles=None, itemsize=None, aligned=False):
    """A record: named fields one after the other, or where `offsets` puts them."""
    titles = titles or [None] * len(names)
    for n in names:
        if not isinstance(n, str):
            raise TypeError("field names must be strings")
    seen = set()
    for n, t in zip(names, titles):
        for one in (n, t) if t is not None and t != n else (n,):
            if one in seen:
                raise ValueError(f"field {one!r} occurs more than once" if one == n else "title already used as a name or title.")
            seen.add(one)
    at, places, widest = 0, [], 1
    for i, d in enumerate(dtypes):
        align = d.alignment if aligned else 1
        widest = _b.max(widest, align)
        if offsets is None:
            at = -(-at // align) * align
            places.append(at)
            at += d.itemsize
        else:
            if aligned and offsets[i] % align:
                raise ValueError(f"offset {offsets[i]} for NumPy dtype with fields is not divisible by the field alignment {align} with align=True")
            places.append(offsets[i])
            at = _b.max(at, offsets[i] + d.itemsize)
    size = -(-at // widest) * widest if aligned else at
    if itemsize is not None:
        if itemsize < at:
            raise ValueError(f"NumPy dtype descriptor requires {at} bytes, cannot override to smaller itemsize of {itemsize}")
        if aligned and itemsize % widest:
            raise ValueError(f"NumPy dtype descriptor requires alignment of {widest} bytes, which is not divisible into the specified itemsize {itemsize}")
        size = itemsize
    fields = {}
    for n, t, d, p in zip(names, titles, dtypes, places):
        fields[n] = (d, p) if t is None else (d, p, t)
        if t is not None:
            fields[t] = (d, p, t)
    return _made("VoidDType", f"void{size * 8}" if size else "void", size, "V", "V", 20, f"|V{size}", void, "|", widest,
                 names=tuple(names), fields=fields, aligned=aligned, held=_b.any(d.hasobject for d in dtypes))


def swapped(d, order="S"):
    """A dtype with its bytes in the order asked for: S the other one."""
    order = {"little": "<", "big": ">", "native": "=", "swap": "S", "L": "<", "B": ">", "N": "=", "I": "|", "l": "<", "b": ">", "n": "=", "s": "S"}.get(order, order)
    if order not in "S<>=|" or not order:
        raise ValueError(f"{order} is an unrecognized byteorder")
    if order == "|":
        return d
    if d.names is not None:
        names = d.names
        own = [d.fields[n] for n in names]
        return _record_dtype(names, [swapped(f[0], order) for f in own], [f[1] for f in own], [f[2] if len(f) > 2 else None for f in own], d.itemsize, d.isalignedstruct)
    if d.subdtype:
        return _sub_dtype(swapped(d.subdtype[0], order), d.subdtype[1])
    if d.byteorder == "|":
        return d
    now = ">" if d.byteorder == ">" else "<"
    want = {"S": "<" if now == ">" else ">", "=": "<"}.get(order, order)
    if want == now:
        return d
    if d.kind == "U":
        return _text_dtype("U", d.itemsize // 4, want)
    if d.kind in "mM":
        return _time_dtype(d.kind, d._info.unit, want)
    if want == "<":
        return _LONG if d.char == "g" else _CLONG if d.char == "G" else d._twin
    key = ("num", d.char)
    if key not in _texts:
        twin = d if d._t != WIDE else d._twin
        _texts[key] = _made(type(d).__name__, d.name, d.itemsize, d.kind, d.char, d.num, ">" + d.str[1:], d.type, ">", d.alignment, twin)
    return _texts[key]


_BY_NAME = {"O": _OBJ, "object": _OBJ, "object_": _OBJ, "|O": _OBJ, "O8": _OBJ, "|O8": _OBJ, "g": _LONG, "longdouble": _LONG, "G": _CLONG, "clongdouble": _CLONG,
            "S": ("S", 0), "U": ("U", 0), "str": ("U", 0), "str_": ("U", 0), "unicode": ("U", 0), "bytes": ("S", 0), "bytes_": ("S", 0), "V": ("V", 0),
            "void": ("V", 0), "c": ("S", 1), "datetime64": ("M", None), "timedelta64": ("m", None), "=g": _LONG, "=G": _CLONG, "<g": _LONG, "<G": _CLONG}


def _named(text):
    """The dtype some text names, or None."""
    if text in _BY_NAME:
        found = _BY_NAME[text]
        if not isinstance(found, tuple):
            return found
        return _text_dtype(*found) if found[0] in "SU" else _bytes_dtype(0) if found[0] == "V" else _time_dtype(found[0], (None, 1))
    m = _re.fullmatch(r"([<>=|]?)([SUV])(\d+)", text)
    if m:
        order, kind, n = m.group(1), m.group(2), int(m.group(3))
        if n * (4 if kind == "U" else 1) >= 2 ** 31:
            return None
        return _bytes_dtype(n) if kind == "V" else _text_dtype(kind, n, ">" if order == ">" and kind == "U" else "<")
    m = _re.fullmatch(r"([<>=|]?)(?:([Mm])8?|datetime64|timedelta64)(\[.*\])?", text)
    if m and (m.group(2) or "time" in text):
        kind = m.group(2) or ("M" if "date" in text else "m")
        return _time_dtype(kind, _parsed_unit(m.group(3) or "", text), ">" if m.group(1) == ">" else "<")
    if text[:1] in ("<", ">", "=", "|") and (text[1:] in np.dtype._specs or text[1:] in ("g", "G", "O")):
        plain = np.dtype._specs.get(text[1:])
        plain = _BY_NAME[text[1:]] if plain is None else plain
        return swapped(plain, ">") if text[0] == ">" else plain
    return None


def _split(text):
    """"i4,(2,3)f8,3U5" at the commas outside brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "([") - (c in ")]")
        if c == "," and not depth:
            parts.append(text[start:i])
            start = i + 1
    return parts + [text[start:]]


_GONE = ("int0", "uint0", "bool8", "Bytes0", "Str0", "bytes0", "str0", "object0", "void0", "Datetime64", "Timedelta64")


def _from_text(text, align=False):
    """The dtype that a piece of text describes."""
    if text in _GONE:
        raise TypeError(f"data type {text!r} not understood: it was removed in NumPy 2.0")
    d = np.dtype._specs.get(text)
    d = d if d is not None else _named(text)
    if d is not None:
        return d
    bare = text.strip()
    parts = _split(bare)
    if len(parts) > 1:
        if not parts[-1].strip():
            parts.pop()
        return _record_dtype([f"f{i}" for i in range(len(parts))], [_from_text(p.strip()) for p in parts], aligned=align)
    m = _re.fullmatch(r"([<>=|]?)\s*(\(\s*(?:\d+\s*,?\s*)*\)|\d+)\s*([<>=|]?)\s*(.+)", bare)
    if m:
        order = m.group(3) or m.group(1)
        shape = tuple(int(n) for n in _re.findall(r"\d+", m.group(2)))
        inner = _from_text(order + m.group(4))
        if m.group(2)[0] != "(" and shape == (1,):
            _warnings.warn("Passing (type, 1) or '1type' as a synonym of type is deprecated; in a future version of numpy, it will be understood as "
                           "(type, (1,)) / '(1,)type'.", FutureWarning, stacklevel=4)
            return inner
        return _sub_dtype(inner, shape)
    if bare != text and bare:
        return _from_text(bare)
    raise TypeError(f"data type {text!r} not understood")


def _field_of(entry, align):
    """(name, title, dtype) of one field in a list of them."""
    if not isinstance(entry, tuple) or len(entry) not in (2, 3):
        raise TypeError(f"Field elements must be 2- or 3-tuples, got '{entry!r}'")
    name, title = entry[0], None
    if isinstance(name, tuple):
        if len(name) != 2:
            raise TypeError(f"Field elements must be tuples with at most 3 elements, got '{entry!r}'")
        title, name = name
    if not isinstance(name, str):
        raise TypeError(f"First element of field tuple is neither a tuple nor str" if not isinstance(name, str) else "")
    d = np.dtype(entry[1], align=align) if align else np.dtype(entry[1])
    if len(entry) == 3:             # a number beside a dtype without a size is the size
        sized_by = isinstance(entry[2], (int, np.integer)) and not d.itemsize and d.kind in "SUV" and d.names is None
        d = np.dtype((entry[1], int(entry[2]))) if sized_by else _shaped(d, entry[2])
    return name, title, d


def _shaped(d, shape):
    if not isinstance(shape, (int, np.integer, tuple, list)) and hasattr(type(shape), "__index__"):
        try:
            shape = _operator.index(shape)
        except TypeError:
            pass                        # an array with several lengths
    if isinstance(shape, (int, np.integer)):
        if shape == 1:
            _warnings.warn("Passing (type, 1) or '1type' as a synonym of type is deprecated; in a future version of numpy, it will be understood as "
                           "(type, (1,)) / '(1,)type'.", FutureWarning, stacklevel=5)
            return d
        shape = (int(shape),)
    try:
        shape = tuple(_operator.index(n) for n in shape)
    except TypeError:
        raise ValueError("invalid shape in fixed-type tuple.") from None
    if _b.any(n < 0 for n in shape):
        raise ValueError("invalid shape in fixed-type tuple: dimension smaller than zero.")
    if _b.any(n >= 2 ** 31 for n in shape):
        raise ValueError("invalid shape in fixed-type tuple: dimension does not fit into a C int.")
    if len(shape) > 64:
        raise ValueError("invalid shape in fixed-type tuple: too many dimensions.")
    return _sub_dtype(d, shape)


def alias_of(cls, item):
    """np.dtype[...], for annotations."""
    items = item if isinstance(item, tuple) else (item,)
    if len(items) != 1:
        raise TypeError(f"Too {'many' if len(items) > 1 else 'few'} arguments for {cls}")
    return _types.GenericAlias(cls, item)


_CTYPES = (_ct._SimpleCData, _ct.Structure, _ct.Union, _ct.Array, _ct._Pointer, _ct._CFuncPtr)


def described(spec, align=False, metadata=None):
    """The dtype that anything but a native one's name describes."""
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise TypeError(f"dtype() argument 4 must be dict, not {type(metadata).__name__}")
        d = np.dtype(spec, align)
        out = again(d, metadata=dict(metadata) if d.metadata is None else {**d.metadata, **metadata})
        return out
    if isinstance(spec, str):
        return _from_text(spec, align)
    if isinstance(spec, bytes):
        if len(spec) == 1 and spec[0] < 24:
            found = next((d for d in (*np._D, _LONG, _CLONG, _OBJ, _text_dtype("S", 0), _text_dtype("U", 0), _bytes_dtype(0)) if d.num == spec[0]), None)
            if found is not None:
                return found
        try:
            return _from_text(spec.decode("ascii"), align)
        except UnicodeDecodeError:
            raise TypeError(f"data type {spec!r} not understood") from None
    if isinstance(spec, type):
        return _of_type(spec)
    if isinstance(spec, list):
        if not spec:
            return _record_dtype([], [], aligned=align)
        fields = [_field_of(e, align) for e in spec]
        names = [n or f"f{i}" for i, (n, _, _) in enumerate(fields)]
        return _record_dtype(names, [d for _, _, d in fields], None, [t for _, t, _ in fields], None, align)
    if isinstance(spec, tuple):
        if len(spec) != 2:
            raise TypeError(f"Tuple must have size 2, but has size {len(spec)}" if spec else "Tuple must have size 2, but has size 0")
        base = np.dtype(spec[0], align=align) if align else np.dtype(spec[0])
        more = spec[1]
        if base.itemsize == 0 and base.kind in "SUV" and isinstance(more, (int, np.integer)):
            return _text_dtype(base.kind, int(more)) if base.kind != "V" else _bytes_dtype(int(more))
        if isinstance(more, np.dtype) and base.kind == "V" and not base.itemsize and base.names is None:
            return more if base.type is void else again(more, type=base.type)
        if isinstance(more, dict) and not ("names" in more and "formats" in more):
            return again(base, metadata={**(base.metadata or {}), **more})
        if isinstance(more, (int, np.integer)) and base.kind == "V" and not base.itemsize and base.names is None:
            return again(_bytes_dtype(int(more)), type=base.type)
        if isinstance(more, (int, np.integer)) or isinstance(more, tuple) and _b.all(hasattr(n, "__index__") for n in more):
            return _shaped(base, more)
        if isinstance(more, (str, np.dtype, list, dict, type)):
            try:
                other = np.dtype(more)
            except TypeError:
                raise ValueError("invalid shape in fixed-type tuple.") from None
            if not base.itemsize and base.kind == "V":
                return other if base.type is void else again(other, type=base.type)
            if other.itemsize != base.itemsize:
                raise ValueError("mismatch in size of old and new data-descriptor")
            if other.names is not None and base.names is None:
                out = again(other)
                out.type = base.type
                return out
            return other if base.kind != "V" else other
        raise ValueError("invalid shape in fixed-type tuple.")
    if isinstance(spec, (dict, _types.MappingProxyType)):
        return _of_dict(spec, align)
    if isinstance(spec, _CTYPES):
        return _of_ctype(type(spec))
    found = _told_by(spec)
    if found is not None:
        return found
    raise TypeError(f"Cannot interpret '{spec!r}' as a data type")


def again(d, **info):
    """Another dtype object that is the same but for some of its particulars."""
    out = object.__new__(type(d))
    for name in np.dtype.__slots__[:-1]:
        setattr(out, name, getattr(d, name))
    if "type" in info:
        out.type = info.pop("type")
        out.name = out.type.__name__ + (str(d.itemsize * 8) if d.itemsize else "")
    out._info = (d._info or _Info()).but(**info)
    return out


def _of_dict(spec, align):
    if "names" in spec or "formats" in spec:
        if not ("names" in spec and "formats" in spec):
            raise ValueError("entry not a 2- or 3- tuple")
        for part in ("names", "formats", "offsets", "titles"):
            if not isinstance(spec.get(part, ()), (list, tuple)) and spec.get(part) is not None:
                raise TypeError("'names', 'formats', 'offsets', and 'titles' must be sequences")
        names, formats = list(spec["names"]), list(spec["formats"])
        offsets, titles = spec.get("offsets"), spec.get("titles")
        align = align or _b.bool(spec.get("aligned"))
        if len(names) != len(formats) or offsets is not None and len(offsets) != len(names) or titles is not None and len(titles) != len(names):
            raise ValueError("'names', 'formats', 'offsets', and 'titles' dict entries must have the same length")
        for o in offsets or ():
            if _operator.index(o) < 0:
                raise ValueError("invalid offset in fixed-type tuple.")
            if o >= 2 ** 31:
                raise OverflowError("Python int too large to convert to C int")
        _no_overlap_with_objects(formats, offsets, align)
        return _record_dtype(names, [np.dtype(f, align) if align else np.dtype(f) for f in formats], None if offsets is None else [int(o) for o in offsets],
                             None if titles is None else list(titles), spec.get("itemsize"), align)
    entries = []
    for name, value in spec.items():
        if len(value) < 2:
            raise ValueError("entry not a 2- or 3- tuple")
        entries.append((int(value[1]), name, np.dtype(value[0]), value[2] if len(value) > 2 else None))
    entries.sort(key=lambda e: e[0])
    return _record_dtype([e[1] for e in entries], [e[2] for e in entries], [e[0] for e in entries], [e[3] for e in entries], None, align)


def _no_overlap_with_objects(formats, offsets, align):
    """An error when a field lies over an object of another field."""
    if offsets is None:
        return
    spans = [(int(o), int(o) + d.itemsize, d.hasobject) for o, d in zip(offsets, (np.dtype(f, align) for f in formats))]
    for i, (low, high, held) in enumerate(spans):
        for first, last, other in spans[:i]:
            if (held or other) and low < last and first < high:
                raise TypeError("Cannot create a NumPy dtype with overlapping object fields")


def _of_type(tp):
    """The dtype of a Python type, a scalar type or a type of ctypes's."""
    for known, d in ((longdouble, _LONG), (clongdouble, _CLONG), (object_, _OBJ), (str, _text_dtype("U", 0)), (bytes, _text_dtype("S", 0)), (void, _bytes_dtype(0)),
                     (datetime64, _time_dtype("M", (None, 1))), (timedelta64, _time_dtype("m", (None, 1)))):
        if tp is known or known in (str, bytes) and issubclass(tp, known):
            return d
    if tp is memoryview:
        return _bytes_dtype(0)
    if issubclass(tp, np.dtype):
        return _of_dtype_class(tp)
    if tp in (np.inexact, np.floating):
        raise TypeError("Converting `np.inexact` or `np.floating` to a dtype not allowed")
    if tp is np.complexfloating:
        raise TypeError("Converting `np.complex` to a dtype not allowed")
    if tp in (np.integer, np.signedinteger):
        raise TypeError("Converting `np.integer` or `np.signedinteger` to a dtype not allowed")
    if tp is np.unsignedinteger:
        raise TypeError("Converting `np.unsignedinteger` to a dtype not allowed")
    if tp in (np.number, np.generic, character, flexible):
        raise TypeError(f"Converting `np.{tp.__name__}` to a dtype not allowed")
    if issubclass(tp, np.generic):
        base = next((t for t in tp.__mro__ if t in np.dtype._specs), None)
        if base is not None:
            return np.dtype._specs[base]
        own = next(t for t in tp.__mro__[1:] if t in (longdouble, clongdouble, void, str_, bytes_, datetime64, timedelta64, np.generic))
        if own is not np.generic:
            if own is void:
                told = vars(tp).get("dtype")
                if told is not None and not hasattr(told, "__get__"):
                    if not isinstance(told, np.dtype):
                        raise ValueError("The `.dtype` attribute must be a valid dtype instance, not " + repr(told))
                    return told
                return again(_bytes_dtype(0), type=tp)
            return _of_type(own)
    if issubclass(tp, (_ct._SimpleCData, _ct.Structure, _ct.Union, _ct.Array, _ct._Pointer, _ct._CFuncPtr)):
        return _of_ctype(tp)
    if tp is np.dtype:
        raise TypeError("Cannot convert np.dtype into a dtype.")
    return _told_by(tp) or _OBJ


def _told_by(thing):
    """The dtype that something says it has: in __numpy_dtype__, or dtype. None when it says nothing."""
    if not isinstance(thing, type) and hasattr(type(thing), "__numpy_dtype__"):
        own = thing.__numpy_dtype__
        if not isinstance(own, np.dtype):
            raise ValueError("`__numpy_dtype__` must be a dtype instance, not " + repr(own) + ". (__numpy_dtype__)")
        return own
    own = getattr(thing, "dtype", None)
    if own is None or isinstance(thing, type) and (hasattr(own, "__get__") or isinstance(own, property)):
        return None
    if not isinstance(own, np.dtype):
        raise ValueError("The `.dtype` attribute must be a valid dtype instance, not " + repr(own))
    return own


def _of_dtype_class(cls):
    for d in (*np._D, _LONG, _CLONG, _OBJ):
        if type(d) is cls:
            return d
    if cls is np.dtype:
        return np._D[11]
    return {"BytesDType": lambda: _text_dtype("S", 0), "StrDType": lambda: _text_dtype("U", 0), "VoidDType": lambda: _bytes_dtype(0),
            "DateTime64DType": lambda: _time_dtype("M", (None, 1)), "TimeDelta64DType": lambda: _time_dtype("m", (None, 1))}[cls.__name__]()


def _of_ctype(tp):
    """The dtype of a type of ctypes's."""
    if issubclass(tp, _ct._SimpleCData):
        kind = tp._type_
        if kind in "zZPO":
            if kind == "O":
                return _OBJ
            raise TypeError(f"No way to map ctypes type {tp.__name__}")
        d = {"c": _text_dtype("S", 1), "g": _LONG, "u": _text_dtype("U", 1)}.get(kind) or np.dtype._specs[{"?": "?", "l": "i8", "L": "u8", "q": "i8", "Q": "u8"}.get(kind, kind)]
        return swapped(d, ">") if tp is getattr(tp, "__ctype_be__", None) and tp is not getattr(tp, "__ctype_le__", None) else d
    if issubclass(tp, _ct.Array):
        return _sub_dtype(np.dtype(tp._type_), (tp._length_,)) if not issubclass(tp._type_, _ct.Array) else _sub_dtype(np.dtype(tp._type_), (tp._length_,))
    if issubclass(tp, (_ct.Structure, _ct.Union)):
        names, kinds, places = [], [], []
        for entry in getattr(tp, "_fields_", ()):
            if len(entry) > 2:
                raise TypeError("ctypes bitfields have no dtype equivalent")
            names.append(entry[0])
            kinds.append(np.dtype(entry[1]))
            places.append(getattr(tp, entry[0]).offset)
        packed = getattr(tp, "_pack_", None)
        return _record_dtype(names, kinds, places, None, _ct.sizeof(tp), aligned=packed is None and _b.bool(names) and not issubclass(tp, _ct.Union) and
                             not _b.any(d.byteorder == ">" for d in kinds))
    raise TypeError("No way to map a ctypes function pointer" if issubclass(tp, _ct._CFuncPtr) else "No way to map ctypes pointer")


# ---- dtypes compared and written

def key(d):
    """What two dtypes that are the same have in common."""
    if d._t != WIDE:
        return d._t
    if d.names is not None:
        return ("V", d.itemsize, d.isalignedstruct and _b.bool(d.names), d.type, tuple((n, key(d.fields[n][0]), *d.fields[n][1:]) for n in d.names))
    if d.subdtype:
        return ("sub", key(d.subdtype[0]), d.subdtype[1])
    if d._twin is not None and d.byteorder != ">":
        return d._twin._t                       # longdouble equals float64: the same bytes
    return (d.str, d.type) if d.kind == "V" else d.str


def _short(d):
    """A dtype inside the text of another."""
    if d.names is not None:
        return _record_words(d)
    if d.subdtype:
        return f"({_short(d.subdtype[0])}, {d.subdtype[1]})"
    if d.kind == "O":
        return "'O'"
    if d.kind == "V" and not d.itemsize:
        return "'V'"
    if d.kind in "SU" and not d.itemsize:
        return "'S'" if d.kind == "S" else f"'{'<' if d.byteorder != '>' else '>'}U'"
    return f"'{d.str.removeprefix('|')}'"


def _record_words(d):
    """A record dtype as the list, or the dict, that describes it."""
    names = d.names
    own = [d.fields[n] for n in names]
    at, plain = 0, True
    for f in own:
        if d.isalignedstruct:
            at = -(-at // f[0].alignment) * f[0].alignment
        plain = plain and f[1] == at
        at += f[0].itemsize
    if d.isalignedstruct:
        at = -(-at // d.alignment) * d.alignment
    if plain and at == d.itemsize and not d.isalignedstruct:
        parts = []
        for n, f in zip(names, own):
            label = repr(n) if len(f) < 3 else f"({f[2]!r}, {n!r})"
            parts.append(f"({label}, {_short(f[0].subdtype[0])}, {f[0].subdtype[1]})" if f[0].subdtype else f"({label}, {_short(f[0])})")
        return "[" + ", ".join(parts) + "]"
    text = "{'names': [" + ", ".join(map(repr, names)) + "], 'formats': [" + ", ".join(_short(f[0]) for f in own) + "], 'offsets': [" + \
        ", ".join(str(f[1]) for f in own) + "]"
    if _b.any(len(f) > 2 for f in own):
        text += ", 'titles': [" + ", ".join(repr(f[2]) if len(f) > 2 else "None" for f in own) + "]"
    text += f", 'itemsize': {d.itemsize}"
    return text + (", 'aligned': True}" if d.isalignedstruct else "}")


def written(d):
    """str(d)."""
    if d.names is not None:
        return _record_words(d)
    if d.subdtype:
        return f"({_short(d.subdtype[0])}, {d.subdtype[1]})"
    if d.kind == "V" or d.byteorder == ">" or d.kind in "SU":
        return d.str
    return d.name


def spelled(d):
    """repr(d)."""
    if d.names is not None:
        align = d.isalignedstruct and _plain_layout(d)
        if align:
            parts = _record_words(_record_dtype(d.names, [d.fields[n][0] for n in d.names], None, [d.fields[n][2] if len(d.fields[n]) > 2 else None for n in d.names]))
            return f"dtype({parts}, align=True)"
        words = _record_words(d)
        return f"dtype({words.replace(', {0}aligned{0}: True'.format(chr(39)), '')}{', align=True' if d.isalignedstruct else ''})"
    if d.subdtype:
        return f"dtype({_short(d)})"
    if d.kind in "mM" and d.byteorder != ">" or d.kind in "SUVmM":
        return f"dtype({_short(d)})"
    return f"dtype('{d.str}')" if d.byteorder == ">" else f"dtype('{d.name if d.kind != 'O' else 'O'}')"


def _plain_layout(d):
    """Whether the fields of an aligned record lie where align=True alone would put them."""
    at = 0
    for n in d.names:
        f = d.fields[n]
        at = -(-at // f[0].alignment) * f[0].alignment
        if f[1] != at:
            return False
        at += f[0].itemsize
    return -(-at // d.alignment) * d.alignment == d.itemsize


def description(d):
    """d.descr: the fields as a list, gaps in between as bytes without a name."""
    if d.names is None:
        return [("", d.str)]
    at, out = 0, []
    for n in sorted(d.names, key=lambda n: d.fields[n][1]):
        f = d.fields[n]
        if f[1] < at:
            raise ValueError("dtype.descr is not defined for types with overlapping or out-of-order fields")
        if f[1] > at:
            out.append(("", f"|V{f[1] - at}"))
        label = n if len(f) < 3 else (f[2], n)
        if f[0].subdtype:
            out.append((label, description(f[0].subdtype[0]) if f[0].subdtype[0].names else f[0].subdtype[0].str, f[0].subdtype[1]))
        else:
            out.append((label, description(f[0]) if f[0].names else f[0].str))
        at = f[1] + f[0].itemsize
    if d.itemsize > at:
        out.append(("", f"|V{d.itemsize - at}"))
    return out


_BUFFER = {"bool": "?", "int8": "b", "uint8": "B", "int16": "h", "uint16": "H", "int32": "i", "uint32": "I", "int64": "l", "uint64": "L", "float16": "e", "float32": "f",
           "float64": "d", "complex64": "Zf", "complex128": "Zd"}


_FORMATS = {}


def buffer_format(d, inside=False):
    """How Python's buffers (PEP 3118) name a dtype, as bytes; a ValueError for one they have no name for."""
    def words(d):
        if d.names is not None:
            out, at = "T{", 0
            for n in d.names:
                f, place = d.fields[n][0], d.fields[n][1]
                if place < at:
                    raise ValueError("The buffer protocol does not support overlapping or out-of-order fields")
                out += "x" * (place - at) + words(f) + f":{n}:"
                at = place + f.itemsize
            return out + "x" * (d.itemsize - at) + "}"
        if d.subdtype:
            return f"({','.join(map(str, d.subdtype[1]))}){words(d.subdtype[0])}"
        if d.kind == "S":
            return f"{d.itemsize}s"
        if d.kind == "U":
            return f"{'>' if d.byteorder == '>' else ''}{d.itemsize // 4}w"
        if d.kind == "V":
            return f"{d.itemsize}x"
        if d.kind == "O":
            return "O"
        if d.kind in "mM":
            raise ValueError(f"cannot include dtype '{d.kind}' in a buffer")
        return (">" if d.byteorder == ">" else "") + {"g": "g", "G": "Zg"}.get(d.char, _BUFFER[d.name])
    text = words(d).encode()
    return _FORMATS.setdefault(text, text)          # kept: a buffer points at its bytes as long as it is open


_FORMATS = {"?": "?", "b": "b", "B": "B", "c": "S1", "h": "h", "H": "H", "i": "i", "I": "I", "l": "l", "L": "L", "q": "q", "Q": "Q", "n": "l", "N": "L", "e": "e", "f": "f",
            "d": "d", "g": "g", "Zf": "F", "Zd": "D", "Zg": "G", "F": "F", "D": "D", "G": "G", "O": "O"}
_STANDARD = {"l": "i", "L": "I"}            # what these are when a byte order is given


def of_format(text, itemsize=None):
    """The dtype that a buffer's format (PEP 3118) names."""
    d, rest = _format_fields(text, "@", True)
    if rest:
        raise ValueError(f"{text!r} is not a valid PEP 3118 buffer format string")
    if itemsize is not None and d.itemsize != itemsize and d.names is not None:
        d = _record_dtype(d.names, [d.fields[n][0] for n in d.names], [d.fields[n][1] for n in d.names], None, itemsize)
    return d


def _format_fields(text, order, top=False):
    """(the dtype, what is left of the text) for the items up to a closing brace."""
    parts, at, widest = [], 0, 1
    while text and text[0] != "}":
        if text[0] in "@=<>^!":
            order, text = text[0], text[1:]
            continue
        shape = None
        if text[0] == "(":
            end = text.index(")")
            shape, text = tuple(int(n) for n in text[1:end].split(",")), text[end + 1:]
            if text[0] in "@=<>^!":
                order, text = text[0], text[1:]
        m = _re.match(r"\d*", text)
        count, text = m.group(0), text[m.end():]
        if text[:2] == "T{":
            d, text = _format_fields(text[2:], order)
            text = text[1:]
        elif text[0] in "swxp":
            n = int(count or 1)
            count = ""
            code, text = text[0], text[1:]
            d = _text_dtype("S", n) if code in "sp" else _text_dtype("U", n, ">" if order in ">!" else "<") if code == "w" else None
            if code == "x":
                at += n
                continue
        else:
            code = text[:2] if text[0] == "Z" else text[0]
            if code not in _FORMATS:
                raise ValueError(f"Unknown PEP 3118 data type specifier {text!r}")
            text = text[len(code):]
            d = np.dtype(_FORMATS[_STANDARD.get(code, code) if order in "=<>!" else code])
            if order in ">!":
                d = swapped(d, ">")
        if count:
            shape = (int(count),) if shape is None else (*shape, int(count))
        inner = d
        if shape is not None:
            d = _sub_dtype(d, shape)
        if order == "@":
            align = inner.alignment
            at = -(-at // align) * align
            widest = _b.max(widest, align)
        name = None
        if text[:1] == ":":
            end = text.index(":", 1)
            name, text = text[1:end], text[end + 1:]
        parts.append((name, d, at))
        at += d.itemsize
    if len(parts) == 1 and parts[0][0] is None and at == parts[0][1].itemsize:
        return parts[0][1], text
    if order == "@" and top:
        at = -(-at // widest) * widest
    names, n = [], 0
    for name, _, _ in parts:
        if name is None:
            name, n = f"f{n}", n + 1
        names.append(name)
    return _record_dtype(names, [p[1] for p in parts], [p[2] for p in parts], None, at), text


# ---------------------------------------------------------------- elements out of memory and into it

_CODES = {"bool": "?", "int8": "b", "uint8": "B", "int16": "h", "uint16": "H", "int32": "i", "uint32": "I", "int64": "q", "uint64": "Q", "float16": "e", "float32": "f",
          "float64": "d"}


def to_native(a):
    """An array of numbers of this file's as its native twin."""
    d = a.dtype
    if d._t != WIDE:
        return a
    if d.byteorder != ">":
        return a._window(0, a.shape, a.strides, d._twin)
    if np._shared_order((a,)) is not None:
        return np._in_shared_order(to_native, (a,))
    half = d.itemsize // 2 if d.kind == "c" else d.itemsize
    raw = np._ordered(a)._window(0, (a.size * d.itemsize // half, half), (half, 1), np._D[2])[:, ::-1].copy()
    return raw._window(0, a.shape, np._natural(a.shape, d.itemsize), d._twin)


def _from_native(a, d):
    """A native array (a fresh one) as a dtype of this file's that it is the twin of."""
    if np._shared_order((a,)) is not None:
        return np._in_shared_order(lambda x: _from_native(x, d), (a,))
    if d.byteorder != ">":
        return np._ordered(a)._window(0, a.shape, np._natural(a.shape, d.itemsize), d)
    half = d.itemsize // 2 if d.kind == "c" else d.itemsize
    raw = np._ordered(a)._window(0, (a.size * d.itemsize // half, half), (half, 1), np._D[2])[:, ::-1].copy()
    return raw._window(0, a.shape, np._natural(a.shape, d.itemsize), d)


def _reader(d):
    """The function that gives the Python value of the element of dtype d at a place in some bytes."""
    if d._t != WIDE or d._twin is not None:
        base = d if d._t != WIDE else d._twin
        order = ">" if d.byteorder == ">" else "<"
        if base.kind == "c":
            two = _struct.Struct(order + ("ff" if base.itemsize == 8 else "dd"))
            return lambda raw, at: complex(*two.unpack_from(raw, at))
        one = _struct.Struct(order + _CODES[base.name])
        return lambda raw, at: one.unpack_from(raw, at)[0]
    size = d.itemsize
    if d.kind == "S":
        return lambda raw, at: raw[at:at + size].rstrip(b"\0")
    if d.kind == "U":
        code = "utf-32-be" if d.byteorder == ">" else "utf-32-le"
        return lambda raw, at: raw[at:at + size].decode(code, "surrogatepass").rstrip("\0")
    if d.kind in "mM":
        one = _struct.Struct(">q" if d.byteorder == ">" else "<q")
        return lambda raw, at: _as_python_time(one.unpack_from(raw, at)[0], d)
    if d.kind == "O":
        one = _struct.Struct("<Q")

        def read(raw, at):
            address = one.unpack_from(raw, at)[0]
            return _ct.cast(address, _ct.py_object).value if address else None
        return read
    if d.subdtype:
        def part(raw, at):
            out = np._new((), _bytes_dtype(size))
            if size:
                _ct.memmove(np._f_address(out), raw[at:at + size], size)
            out = unfolded(out._window(0, (), (), d))
            if d.hasobject:             # (one more holder for each object: the bytes were copied as they are)
                out = packed([_reader(_OBJ)(raw, at + i * 8) for i in range(size // 8)], out.shape, _OBJ) if out.dtype.kind == "O" else out
            return out
        return part
    if d.names is not None:
        parts = [(_reader(d.fields[n][0]), d.fields[n][1]) for n in d.names]
        return lambda raw, at: tuple(read(raw, at + offset) for read, offset in parts)
    return lambda raw, at: raw[at:at + size]


def elements(a):
    """The elements of a in row order, as Python's own values."""
    d = a.dtype
    if d._t != WIDE:
        return np._numbers(a)
    if d.kind == "O":
        return np._n_objects(a)
    if d._twin is not None:
        return np._numbers(to_native(a))
    raw, read, size = a.tobytes(), _reader(d), d.itemsize
    return [read(raw, i * size) for i in range(a.size)]


def scalar(a):
    """The scalar for the one element of an array without a shape."""
    d = a.dtype
    if d.kind == "O":
        return np._n_objects(a)[0]
    if d.names is not None or d.kind == "V":
        if d.subdtype:
            return unfolded(a)
        return (d.type if issubclass(d.type, void) else void)._of(a)
    if d._twin is not None:
        value = to_native(a)[()]
        return value if d.char not in "gG" else (longdouble if d.char == "g" else clongdouble)(value.item())
    if d.kind in "mM":
        return (datetime64 if d.kind == "M" else timedelta64)._of(int(_numbers_of(a)[()]), d._info.unit)
    value = elements(a)[0]
    return str_(value) if d.kind == "U" else bytes_(value)


def unfolded(a):
    """An array whose elements are arrays themselves as one with more dimensions."""
    base, shape = a.dtype.subdtype
    out = a._window(0, (*a.shape, *shape), (*a.strides, *np._natural(shape, base.itemsize)), base)
    return out if base.subdtype is None else unfolded(out)


def _numbers_of(a):
    """Dates and times as their 64-bit numbers."""
    if a.dtype.byteorder == ">":
        a = _recast(a, _time_dtype(a.dtype.kind, a.dtype._info.unit))
    return a._window(0, a.shape, a.strides, np._D[7])


def _timed(a, d):
    """64-bit numbers as dates or times of dtype d."""
    a = np.asarray(a)
    out = a._window(0, a.shape, a.strides, _time_dtype(d.kind, d._info.unit))
    return out if d.byteorder != ">" else _recast(out, d)


def _writer(d):
    """The function that gives the bytes of a value as an element of dtype d."""
    size = d.itemsize
    if d._t != WIDE or d._twin is not None:
        base = d if d._t != WIDE else d._twin
        order = ">" if d.byteorder == ">" else "<"
        if base.kind == "c":
            two = _struct.Struct(order + ("ff" if base.itemsize == 8 else "dd"))

            def write(v):
                z = complex(v if not isinstance(v, (str, bytes)) else v if isinstance(v, str) else v.decode())
                return two.pack(*(_cut(x, base.itemsize // 2) for x in (z.real, z.imag)))
            return write
        one = _struct.Struct(order + _CODES[base.name])
        if base.kind == "f":
            return lambda v: one.pack(_cut(_float(v), base.itemsize))
        if base.kind == "b":
            return lambda v: one.pack(_truth(v))

        def whole(v):
            if isinstance(v, (np.ndarray, np.generic)) and v.dtype.kind in "iufc" and v.size == 1:         # cast, not put as a number of Python's
                v = to_native(np.asarray(v)).astype(base).item()
            v = _whole(v)
            try:
                return one.pack(v)
            except _struct.error:
                raise OverflowError(f"Python integer {v} out of bounds for {base.name}") from None
        return whole
    if d.kind == "S":
        def write(v):
            return _as_bytes(v)[:size].ljust(size, b"\0")
        return write
    if d.kind == "U":
        code, room = "utf-32-be" if d.byteorder == ">" else "utf-32-le", size // 4
        return lambda v: _as_text(v)[:room].encode(code, "surrogatepass").ljust(size, b"\0")
    if d.kind in "mM":
        one = _struct.Struct(">q" if d.byteorder == ">" else "<q")
        return lambda v: one.pack(_time_number(v, d))
    if d.subdtype:
        base, shape = d.subdtype
        return lambda v: np.broadcast_to(np.asarray(v, dtype=base), shape).tobytes()
    if d.names is not None:
        parts = [(_writer(d.fields[n][0]) if not d.fields[n][0].hasobject else None, d.fields[n][1], d.fields[n][0].itemsize) for n in d.names]

        def write(v):
            if isinstance(v, void):
                v = v.item()
            if isinstance(v, np.ndarray) and not v.shape:
                v = v.item()
            if isinstance(v, (tuple, list)):
                if len(v) != len(parts):
                    raise ValueError(f"could not assign tuple of length {len(v)} to structure with {len(parts)} fields.")
            else:
                v = [v] * len(parts)
            out = bytearray(size)
            for x, (put, at, n) in zip(v, parts):
                if put is not None:
                    out[at:at + n] = put(x)
            return bytes(out)
        return write

    def write(v):
        if isinstance(v, void):
            v = v.tobytes()
        if isinstance(v, (str, int, float)) and not isinstance(v, bytes):
            raise TypeError(f"a bytes-like object is required, not '{type(v).__name__}'")
        return bytes(memoryview(v))[:size].ljust(size, b"\0")
    return write


def _cut(x, size):
    """A float that the struct module can pack in so many bytes: too large a one is infinite."""
    if size == 8 or x != x or x in (_math.inf, -_math.inf):
        return x
    try:
        _struct.pack("<f" if size == 4 else "<e", x)
        return x
    except OverflowError:
        return _math.copysign(_math.inf, x)


def _float(v):
    if v is None:
        return _math.nan
    if isinstance(v, (str, bytes)):
        text = v if isinstance(v, str) else v.decode()
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"could not convert string to float: {v!r}") from None
    if isinstance(v, complex):
        raise TypeError("float() argument must be a string or a real number, not 'complex'")
    if isinstance(v, (list, tuple, dict)) or isinstance(v, np.ndarray) and v.size != 1:
        raise ValueError("setting an array element with a sequence.")
    return float(v)


def _whole(v):
    if isinstance(v, (np.ndarray, np.generic)) and v.dtype.kind == "O":
        inner = v.item()
        if inner is v:
            raise RecursionError("the array contains itself")
        v = inner
    if isinstance(v, str):
        return int(v)
    if isinstance(v, bytes):
        return int(v.decode())
    if isinstance(v, (list, tuple, dict)) or isinstance(v, np.ndarray) and v.size != 1:
        raise ValueError("setting an array element with a sequence.")
    return int(v)


def _truth(v):
    if isinstance(v, (str, bytes)):
        return len(v) > 0
    return _b.bool(v)


def _as_text(v):
    if isinstance(v, str):
        return str(v)
    if isinstance(v, bytes):
        return v.decode("ascii")
    if isinstance(v, (float, complex, np.generic)) and not isinstance(v, (_Scalar, _b.bool)):
        return str(v if isinstance(v, np.generic) else np.float64(v) if isinstance(v, float) else np.complex128(v))
    return str(v)


def _as_bytes(v):
    if isinstance(v, bytes):
        return bytes(v)
    if isinstance(v, (bytearray, memoryview)):
        return bytes(v)
    text = _as_text(v)
    try:
        return text.encode("ascii")
    except UnicodeEncodeError as e:
        raise UnicodeEncodeError("ascii", text, e.start, e.end, "ordinal not in range(128)") from None


def packed(values, shape, d):
    """An array of dtype d with these values in row order."""
    if d._t != WIDE:
        return np.array(_converted(values, d), dtype=d).reshape(shape)
    out = np._new(shape, d)
    if not out.size:
        return out
    if d.subdtype and d.hasobject:
        rows = out.reshape(len(values), *d.subdtype[1])
        for i, v in enumerate(values):
            rows[i] = v
    elif d.kind == "O":
        np._n_put_objects(out, values)
    elif d.hasobject:
        _fill_fields(out, values)
    elif d.itemsize:
        write = _writer(d)
        put_bytes(out, b"".join([write(v) for v in values]))
    return out


def _fill_fields(out, values):
    """Records with Python objects in them: field by field."""
    flat, d = out.reshape(-1), out.dtype
    values = [v.item() if isinstance(v, void) else v for v in values]
    for k, n in enumerate(d.names):
        column = []
        for v in values:
            if isinstance(v, (tuple, list)):
                if len(v) != len(d.names):
                    raise ValueError(f"could not assign tuple of length {len(v)} to structure with {len(d.names)} fields.")
                v = v[k]
            column.append(v)
        f = d.fields[n][0]
        target = flat[n]
        if f.subdtype:
            for i, v in enumerate(column):
                target[i] = v
        else:
            assign(target, packed(column, (len(column),), f))


def put_bytes(a, raw):
    """Bytes into the memory of an array whose elements lie one after the other."""
    _ct.memmove(np._f_address(a), raw, len(raw))


def _converted(values, d):
    """Python values as what an array of a native dtype is made from."""
    kind = d.kind
    if kind == "b":
        return [_truth(v) for v in values]
    if kind == "f":
        return [_float(v) if not isinstance(v, complex) else v.real for v in values]
    if kind == "c":
        return [complex(v.decode() if isinstance(v, bytes) else v) if v is not None else complex(_math.nan) for v in values]
    return [_whole(v) if not isinstance(v, complex) else int(v.real) for v in values]


# ---------------------------------------------------------------- from one dtype to another

def _is_number(d):
    return d._t != WIDE or d._twin is not None


def _widest(values, kind):
    """How many characters the longest of some values takes."""
    return _b.max((len((_as_text if kind == "U" else _as_bytes)(v)) for v in values), default=1)


_DIGITS = {"bool": 5, "int8": 4, "uint8": 3, "int16": 6, "uint16": 5, "int32": 11, "uint32": 10, "int64": 21, "uint64": 20, "float16": 32, "float32": 32, "float64": 32,
           "complex64": 64, "complex128": 64}


_DIGITS["longdouble"], _DIGITS["clongdouble"] = 48, 96


def sized(d, a):
    """A text dtype without a size, with the size the elements of array a (or all of its dtype) need."""
    if d.itemsize or d.kind not in "SU" or d.subdtype:
        return d
    s = a.dtype
    if s.kind in "SU":
        n = s.itemsize // (4 if s.kind == "U" else 1)
    elif s.kind == "O":
        n = _widest(elements(a), d.kind)
    elif _is_number(s):
        n = _DIGITS[{"g": "longdouble", "G": "clongdouble"}.get(s.char) or (s if s._t != WIDE else s._twin).name]
    elif s.kind in "mM":
        n = _b.max((len(str(x)) for x in _time_texts(a)), default=1)
        n = _b.max(n, 28 if s.kind == "M" else 21)
    else:
        n = s.itemsize
    return _text_dtype(d.kind, _b.max(n, 1) if s.kind != d.kind else n, d.byteorder if d.byteorder == ">" else "<")


def _time_texts(a):
    d = a.dtype
    cls = datetime64 if d.kind == "M" else timedelta64
    if d.kind == "m":
        return [str(v) for v in a.reshape(-1)]
    return [_date_text(v, d._info.unit) for v in np._numbers(_numbers_of(a))]


def cast(a, d):
    """A new array with a's elements as dtype d."""
    s = a.dtype
    d = sized(d, a)
    if d is s:
        return _recopied(a)
    if d.subdtype:
        base, shape = d.subdtype
        return _cast_to_rows(a, base, shape)
    if s.subdtype:
        return cast(unfolded(a), d)
    if s.kind == "V" and d._t == 0:
        return nonzero(a)
    if _is_number(s) and _is_number(d):
        if d._t != WIDE:
            return to_native(a).astype(d)
        made = to_native(a).astype(d._twin)
        return _from_native(made, d)
    if d.kind == "O":
        values = elements(a)
        if s.char in "gG":
            values = [(longdouble if s.char == "g" else clongdouble)(v) for v in values]
        return packed(values, a.shape, d)
    if s.kind == "O":
        if d.kind in "mM" and d._info.unit[0] is None:
            found = discovered(elements(a), True)
            d = found if found.kind == d.kind else d
        return packed(elements(a), a.shape, d)
    if s.kind in "mM" and d.kind in "mM":
        return _recast(a, d)
    if s.kind in "mM":
        if d.kind in "SU":
            return packed(_time_texts(a), a.shape, d)
        if _is_number(d):
            return cast(_numbers_of(a), d) if d._t == WIDE else _numbers_of(a).astype(d)
    if d.kind in "mM":
        if s.kind in "SU":
            if d._info.unit[0] is None and d.kind == "M":
                d = discovered([datetime64(v) for v in elements(a)]) if a.size else d
            return packed(elements(a), a.shape, d)
        if _is_number(s):
            numbers = to_native(a)
            if s.kind in "fc":
                return _timed(np.where(np.isnan(numbers), np.int64(NAT), np.where(np.isnan(numbers), 0, numbers).astype(np.int64)), d)
            return _timed(numbers.astype(np.int64), d)
    if d.names is not None:
        return _cast_to_record(a, d)
    if s.names is not None:
        if len(s.names) == 1 and d.kind != "V":
            return cast(a[s.names[0]], d)
        if d.kind != "V":
            raise TypeError(f"Cannot cast array data from {s!r} to {d!r}.")
    if d.kind == "V":
        if not d.itemsize:
            d = _bytes_dtype(s.itemsize)
        raw, n, size = a.tobytes(), s.itemsize, d.itemsize
        out = np._new(a.shape, d)
        put_bytes(out, b"".join(raw[i * n:i * n + n][:size].ljust(size, b"\0") for i in range(a.size)))
        return out
    if d.kind in "SU" and _is_number(s):
        native = to_native(a)
        return packed([_as_text(type(x)(x)) for x in native.reshape(-1)] if native.dtype.kind in "fc" else [str(v) for v in np._numbers(native)], a.shape, d)
    return packed(elements(a), a.shape, d)


def _recopied(a):
    return np._f_cast(a, WIDE)


def _cast_to_rows(a, base, shape):
    """Every element of a spread over a small array of its own."""
    if a.dtype.subdtype:
        a = unfolded(a)
        lead = a.shape[:a.ndim - len(shape)]
    else:
        lead = a.shape
        a = a.reshape(a.shape + (1,) * len(shape))
    out = np._new((*lead, *shape), base)
    out[...] = a
    return out


def _cast_to_record(a, d):
    s = a.dtype
    if s.kind in "SU" and not a.size == 0 or s.kind == "V" and s.names is None:
        if s.kind == "V" and s.itemsize == d.itemsize:
            return a.view(d).copy()
    out = np._new(a.shape, d)
    if s.names is not None:
        if len(s.names) != len(d.names):
            raise TypeError(f"Cannot cast array data from {s!r} to {d!r} according to the rule 'unsafe'.")
        for mine, theirs in zip(d.names, s.names):
            out[mine] = a[theirs]
    else:
        for n in d.names:
            f = d.fields[n][0]
            out[n] = a.reshape(a.shape + (1,) * len(f.shape)) if f.shape else a
    return out


def _recast(a, d):
    """Dates or times in another unit, or with their bytes the other way."""
    s = a.dtype
    raw = np._f_cast(a, WIDE)._window(0, a.shape, np._natural(a.shape, 8), np._D[7])
    if s.byteorder == ">":
        raw = _flipped(raw)
    old, new = s._info.unit, d._info.unit
    if old != new and old[0] is not None and new[0] is not None or s.kind != d.kind:
        if s.kind != d.kind and s.kind == "M":
            pass
        change = _redated if s.kind == "M" and d.kind == "M" else _retimed
        raw = np.array([change(v, old, new) for v in np._numbers(raw)], dtype=np._D[7]).reshape(a.shape)
    if d.byteorder == ">":
        raw = _flipped(raw)
    return raw._window(0, a.shape, np._natural(a.shape, 8), d)


def _flipped(raw):
    """64-bit numbers with their bytes in the other order."""
    flat = np._ordered(raw)._window(0, (raw.size, 8), (8, 1), np._D[2])[:, ::-1].copy()
    return flat._window(0, raw.shape, np._natural(raw.shape, 8), np._D[7])


def assign(target, value):
    """value, an array, into every place of the window `target`, of this file's dtypes."""
    if np._f_flags(target) & 2:
        raise ValueError("assignment destination is read-only")
    d = target.dtype
    if value.dtype is not d and not (d.names is None and value.dtype == d and d.kind != "V" and value.dtype._t == d._t == WIDE):
        value = cast(value, d) if value.dtype._t == WIDE or d._t == WIDE else value.astype(d)
        if d.subdtype or value.dtype.subdtype:
            target = unfolded(target) if target.dtype.subdtype else target
            return _copied(target, value)
    return _copied(target, value)


def _copied(target, value):
    if value.shape != target.shape:
        while value.ndim > target.ndim and value.shape[0] == 1:
            value = value.reshape(value.shape[1:])
        try:
            value = np._stretch(value, np.broadcast_shapes(target.shape, value.shape)) if value.ndim <= target.ndim else None
        except ValueError:
            value = None
        if value is None or value.shape != target.shape:
            raise ValueError("could not broadcast input array")
    if target.dtype._t != WIDE:
        target[...] = value
        return
    if not target.size:
        return
    if target.dtype.kind == "O":
        np._n_put_objects(target, np._n_objects(value))
        return
    if target.dtype.hasobject:
        if target.dtype.subdtype:
            return _copied(unfolded(target), unfolded(value))
        for n in target.dtype.names:
            _copied(target[n], value[n])
        return
    size = target.itemsize
    if not size:
        return
    if np._f_same_block(target, value):
        value = value.copy()
    d = target.dtype
    if d.names is not None and _b.sum(d.fields[n][0].itemsize for n in d.names) < size and value.dtype.names is not None:
        for n, v in zip(d.names, value.dtype.names):            # what is between the fields is not theirs to change
            target[n] = value[v]
        return
    bytes_in, bytes_out = (x._window(0, (*x.shape, size), (*x.strides, 1), np._D[2]) if x.ndim < 8 else None for x in (value, target))
    if bytes_in is None:
        put_bytes(target, value.tobytes())
        return
    bytes_out[...] = bytes_in


# ---------------------------------------------------------------- arrays out of lists

def discovered(values, dates_too=False):
    """The dtype that holds all of some Python values, None when the native ones do."""
    texts = raw = dates = times = numbers = other = False
    unit, kinds = (None, 1), []
    wide = [0, 0]
    for v in values:
        if isinstance(v, str):
            texts, wide[0] = True, _b.max(wide[0], len(v))
        elif isinstance(v, bytes):
            raw, wide[1] = True, _b.max(wide[1], len(v))
        elif isinstance(v, datetime64) or dates_too and isinstance(v, _dt.date):
            v = v if isinstance(v, datetime64) else datetime64(v)
            unit, dates = _common_unit(unit, v._unit), True
        elif isinstance(v, timedelta64) or dates_too and isinstance(v, _dt.timedelta):
            v = v if isinstance(v, timedelta64) else timedelta64(v)
            unit, times = _common_unit(unit, v._unit, True), True
        elif isinstance(v, (_b.bool, int, float, complex, np.generic)) and not isinstance(v, void):
            numbers = True
            kinds.append(v)
        elif isinstance(v, void):
            return v.dtype if _b.all(isinstance(x, (void, tuple)) for x in values) else _OBJ
        else:
            return _OBJ
    if (dates or times) and not (texts or raw):
        if dates and times or numbers and dates:
            return _OBJ
        return _time_dtype("M" if dates else "m", unit)
    if texts or raw:
        if dates or times:
            return _text_dtype("U" if texts else "S", _b.max(len(_as_text(v)) for v in values)) if not (dates or times) else _OBJ if numbers else \
                _text_dtype("U", _b.max(*wide, 28))
        n = _b.max(wide)
        if numbers:
            n = _b.max(n, *(_DIGITS[(v.dtype if isinstance(v, np.generic) else np.asarray(v).dtype).name] if not isinstance(v, int) or isinstance(v, _b.bool)
                            else _b.max(21, len(str(v))) for v in kinds))
        return _text_dtype("U" if texts else "S", _b.max(n, 1))
    if numbers:
        if _b.any(isinstance(v, (longdouble, clongdouble)) for v in kinds):
            return _CLONG if _b.any(isinstance(v, (complex, np.complexfloating)) for v in kinds) else _LONG
        if _b.any(isinstance(v, int) and not -2 ** 63 <= v < 2 ** 64 for v in kinds):
            return _OBJ if _b.all(isinstance(v, (int, np.integer)) for v in kinds) else None
    return None


def _is_row(x):
    if isinstance(x, np.dtype):
        return False
    return isinstance(x, (list, tuple)) or isinstance(x, np.ndarray) and x.ndim > 0 or \
        not isinstance(x, (str, bytes, bytearray, np.generic, dict, set, type)) and hasattr(type(x), "__len__") and hasattr(type(x), "__getitem__")


def _grid(data, dt, deepest=64):
    """(the shape of nested lists, their elements in row order). Tuples are elements where records are wanted."""
    records = dt is not None and (dt.names is not None)
    objects = dt is not None and dt.kind == "O"

    def row(x):
        if isinstance(x, tuple) and records:
            return False
        return _is_row(x)

    def shape_of(x, depth):
        """The shape x has; where its rows differ, down to where they do not."""
        if not row(x) or depth == 0:
            return ()
        if isinstance(x, np.ndarray):
            return x.shape
        n = len(x)
        if n == 0:
            return (0,)
        inner = shape_of(x[0], depth - 1)
        for i in range(1, n):
            if not inner:
                break
            other = shape_of(x[i], depth - 1)
            if other != inner:
                same = 0
                while same < _b.min(len(inner), len(other)) and inner[same] == other[same]:
                    same += 1
                if not objects:
                    raise ValueError("setting an array element with a sequence. The requested array has an inhomogeneous shape after "
                                     f"{same + 1} dimensions. The detected shape was {(n, *inner[:same])} + inhomogeneous part.")
                inner = inner[:same]
        else:
            return (n, *inner)
        if not inner and not objects and _b.any(row(x[i]) for i in range(n)):
            raise ValueError("setting an array element with a sequence. The requested array has an inhomogeneous shape after "
                             f"1 dimensions. The detected shape was {(n,)} + inhomogeneous part.")
        return (n, *inner)

    shape = shape_of(data, deepest)
    flat = []

    def walk(x, depth):
        if depth == 0:
            flat.append(x)
        elif isinstance(x, np.ndarray) and len(shape) - depth + x.ndim == len(shape):
            flat.extend(elements(x) if x.dtype.kind == "O" or x.dtype.names is None and x.dtype._t != WIDE else list(x.reshape(-1)))
        else:
            for y in x:
                walk(y, depth - 1)
    walk(data, len(shape))
    return shape, flat


def made_from(data, dt, deepest=64):
    """np.array(data) when there is more in it than numbers, or dt is a dtype of this file's."""
    if dt is not None and dt.subdtype:
        base, inner = dt.subdtype
        if isinstance(data, np.ndarray):
            return cast(data, dt)
        shape, flat = _grid(data, base)
        if shape[len(shape) - len(inner):] == inner and len(shape) >= len(inner):
            return made_from(data, base)
        return cast(made_from(data, base), dt)
    if isinstance(data, np.ndarray):
        return cast(data, dt)
    if isinstance(data, _Scalar):
        out = data._a.copy() if isinstance(data, void) else _as_array(data)
        return out if dt is None else cast(out, dt)
    shape, flat = _grid(data, dt, deepest)
    if dt is None:
        dt = discovered(flat)
        if dt is None:
            if not flat:
                return np.zeros(shape)
            if _b.all(isinstance(v, _b.bool) for v in flat):
                return np.array(flat, dtype=np._D[0]).reshape(shape)
            return np.array([v[()] if isinstance(v, np.ndarray) else v for v in flat]).reshape(shape)
    elif dt.kind in "SU" and not dt.itemsize:
        dt = _text_dtype(dt.kind, _b.max(1, _widest(flat, dt.kind)) if flat and _widest(flat, dt.kind) else 1 if flat else 1, ">" if dt.byteorder == ">" else "<")
    elif dt.kind in "mM" and dt._info.unit[0] is None:
        wanted = [v if isinstance(v, (datetime64, timedelta64)) else (datetime64 if dt.kind == "M" else timedelta64)(v) for v in flat
                  if not (isinstance(v, (int, np.integer)) or v is None)]
        unit = _functools.reduce(lambda a, b: _common_unit(a, b, dt.kind == "m"), [w._unit for w in wanted], (None, 1))
        if dt.kind == "M" and unit[0] is None and _b.any(isinstance(v, (int, np.integer)) for v in flat):
            raise ValueError("Converting an integer to a NumPy datetime requires a specified unit")
        dt = _time_dtype(dt.kind, unit, ">" if dt.byteorder == ">" else "<")
    elif dt.kind == "V" and not dt.itemsize and dt.names is None:
        dt = _bytes_dtype(_b.max((len(v) if isinstance(v, (bytes, bytearray)) else getattr(v, "itemsize", 0) for v in flat), default=0))
    if dt.kind != "O":
        flat = [v[()] if isinstance(v, np.ndarray) and not v.shape else v for v in flat]
    return packed(flat, shape, dt)


# ---------------------------------------------------------------- dtypes that hold two others

def canonical(d):
    """A dtype as promotion gives it: in this machine's byte order, a record without gaps."""
    if d.names is not None:
        own = [d.fields[n] for n in d.names]
        return _record_dtype(d.names, [canonical(f[0]) for f in own], None, [f[2] if len(f) > 2 else None for f in own], None, d.isalignedstruct)
    if d.subdtype:
        return _sub_dtype(canonical(d.subdtype[0]), d.subdtype[1])
    if d.metadata is not None:
        return swapped(again(d, metadata=None), "<") if d._t == WIDE else np._D[d._t]
    return d if d.byteorder != ">" else swapped(d, "<")


def promoted(a, b):
    """The dtype that holds both."""
    if a is b:
        return canonical(a)
    if a._t != WIDE and b._t != WIDE:
        return np._D[np._front.promote(a._t, b._t)]
    fail = np.exceptions.DTypePromotionError
    if a.kind == "O" or b.kind == "O":
        return _OBJ
    if a.subdtype or b.subdtype:
        if a.subdtype and b.subdtype and a.subdtype[1] == b.subdtype[1]:
            return _sub_dtype(promoted(a.subdtype[0], b.subdtype[0]), a.subdtype[1])
        raise fail("invalid type promotion with subarray datatypes (shape mismatch).")
    if _is_number(a) and _is_number(b):
        x, y = (d if d._t != WIDE else d._twin for d in (a, b))
        out = np._D[np._front.promote(x._t, y._t)]
        if a.char in "gG" or b.char in "gG":
            return _CLONG if out.kind == "c" else _LONG
        return out
    if a.kind in "SU" and b.kind in "SU":
        n = _b.max(d.itemsize // (4 if d.kind == "U" else 1) for d in (a, b))
        return _text_dtype("U" if "U" in (a.kind, b.kind) else "S", n)
    if a.kind in "SU" or b.kind in "SU":
        text, other = (a, b) if a.kind in "SU" else (b, a)
        if _is_number(other):
            return _text_dtype(text.kind, _b.max(text.itemsize // (4 if text.kind == "U" else 1), _DIGITS[(other if other._t != WIDE else other._twin).name]))
        if other.kind in "mM":
            return _text_dtype(text.kind, _b.max(text.itemsize // (4 if text.kind == "U" else 1), 28 if other.kind == "M" else 21))
    if a.kind in "mM" and b.kind in "mM":
        if a.kind != b.kind:
            return _not_promoted(a, b)
        return _time_dtype(a.kind, _common_unit(a._info.unit, b._info.unit, a.kind == "m"))
    if "m" in (a.kind, b.kind):
        time, other = (a, b) if a.kind == "m" else (b, a)
        if other.kind in "biu":
            return _time_dtype("m", time._info.unit)
    if a.kind == b.kind == "V":
        if a.names is not None and b.names is not None:
            if a.names != b.names:
                raise fail(f"field names `{a.names}` and `{b.names}` mismatch.")
            titles = [[d.fields[n][2] if len(d.fields[n]) > 2 else None for n in d.names] for d in (a, b)]
            if titles[0] != titles[1]:
                raise fail("titles differ")
            kinds = [promoted(a.fields[n][0], b.fields[n][0]) for n in a.names]
            return _record_dtype(a.names, kinds, None, titles[0], None, a.isalignedstruct or b.isalignedstruct)
        if key(a) == key(b):
            return canonical(a)
    return _not_promoted(a, b)


def held_by(strong, weak):
    """The dtype for dtypes, one of which is of this file's, and plain Python numbers."""
    d = canonical(strong[0])
    for other in strong[1:]:
        d = promoted(d, other)
    for x in weak:
        if d.kind in "iufcb" or d.kind == "m" and not isinstance(x, (float, complex)):
            if d.char in "gG" or d.kind == "m":
                d = _CLONG if d.char == "g" and isinstance(x, complex) else d
            else:
                d = np.result_type(promoted(d, d), x)
        elif d.kind == "O":
            break
        else:
            kind = {_b.bool: "BoolDType", int: "_PyLongDType", float: "_PyFloatDType"}.get(type(x), "_PyComplexDType")
            raise np.exceptions.DTypePromotionError(f"The DType {type(d)!r} could not be promoted by <class 'numpy.dtypes.{kind}'>. This means that no common DType "
                                                    "exists for the given inputs. For example they cannot be stored in a single array unless the dtype is `object`. The "
                                                    f"full list of DTypes is: ({type(d)!r}, <class 'numpy.dtypes.{kind}'>)".replace("party.numpy", "numpy"))
    return d


def _not_promoted(a, b):
    raise np.exceptions.DTypePromotionError(f"The DType {type(a)!r} could not be promoted by {type(b)!r}. This means that no common DType exists for the given "
                                            "inputs. For example they cannot be stored in a single array unless the dtype is `object`. The full list of DTypes is: "
                                            f"({type(a)!r}, {type(b)!r})".replace("party.numpy", "numpy"))


_ORDER = "buifc"


def castable(a, b, casting):
    """np.can_cast for dtypes one of which is of this file's."""
    if b.names is not None and a._t != WIDE and casting != "unsafe":
        return False
    if casting == "unsafe":
        if a.names is not None and b._t != WIDE and len(a.names) > 1:
            return False
        return True
    if a is b or key(a) == key(b) and (a.char == b.char or casting != "no"):
        return True
    if _is_number(a) and _is_number(b):
        x, y = (d if d._t != WIDE else d._twin for d in (a, b))
        if x is y:
            return casting != "no" or False
        return np.can_cast(x, y, casting)
    if casting in ("no", "equiv"):
        if a.kind == b.kind and a.kind in "UmM" and casting == "equiv":
            return key(swapped(a, "=")) == key(swapped(b, "="))
        return False
    if b.kind == "O":
        return True
    if a.kind == "O":
        return False
    if a.subdtype or b.subdtype:
        if a.subdtype and b.subdtype:
            return a.subdtype[1] == b.subdtype[1] and castable(a.subdtype[0], b.subdtype[0], casting)
        return b.subdtype is not None and castable(a, b.subdtype[0], casting) if b.subdtype else False
    if b.kind in "SU":
        room = b.itemsize // (4 if b.kind == "U" else 1)
        if a.kind in "SU":
            if a.kind == "U" and b.kind == "S":
                return False
            return casting == "same_kind" or not room or room >= a.itemsize // (4 if a.kind == "U" else 1)
        if _is_number(a):
            return not room or room >= _DIGITS[(a if a._t != WIDE else a._twin).name]
        return a.kind in "mM" and (not room or room >= (28 if a.kind == "M" else 21))
    if a.kind in "mM" and b.kind in "mM":
        if a.kind != b.kind:
            return False
        old, new = a._info.unit, b._info.unit
        if old[0] is None:
            return True
        if new[0] is None:
            return False
        if casting == "same_kind":
            return not (a.kind == "m" and (old[0] in "YM") != (new[0] in "YM" and new[0] in ("Y", "M"))) if a.kind == "m" else True
        if (old[0] in ("Y", "M")) == (new[0] in ("Y", "M")):         # both last a fixed time: safe where the new unit divides the old one
            lasts = [u[1] * (12 if u[0] == "Y" else 1) if u[0] in ("Y", "M") else u[1] * _ticks(u[0]) for u in (old, new)]
            return lasts[0] % lasts[1] == 0 and (old[0], new[0]) != ("M", "Y")
        try:
            return _common_unit(old, new, a.kind == "m") == new
        except TypeError:
            return False
    if b.kind == "m" and a.kind in "biu":
        return casting == "same_kind" or a.itemsize < 8 or a.kind == "i"
    if b.kind == "V":
        if a.names is not None and b.names is not None:
            return len(a.names) == len(b.names) and _b.all(castable(a.fields[m][0], b.fields[n][0], casting) for m, n in zip(a.names, b.names)) and \
                (casting != "safe" or a.names == b.names)
        if b.names is None and not a.names:
            return not b.itemsize or a.itemsize <= b.itemsize or casting == "same_kind"
        if b.names is not None and len(b.names) == 1:
            return castable(a, b.fields[b.names[0]][0], casting) if a.kind != "V" else False
        return False
    if a.names is not None and len(a.names) == 1 and casting == "same_kind":
        return castable(a.fields[a.names[0]][0], b, casting)
    return False


# ---------------------------------------------------------------- ufuncs

_LOGIC = {"equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "logical_and", "logical_or", "logical_xor", "logical_not", "isnan", "isinf", "isfinite",
          "signbit"}
def _common_divisor(a, b):
    """The greatest common divisor of any numbers that have a remainder."""
    try:
        return _math.gcd(a, b)
    except TypeError:
        if not (_math.isfinite(a) and _math.isfinite(b)):
            raise ValueError(f"Can only find greatest common divisor of finite arguments, found \"{a}\" and \"{b}\"") from None
        while b:
            a, b = b, a % b
        return _b.abs(a)


_PYTHON = {"add": _operator.add, "subtract": _operator.sub, "multiply": _operator.mul, "divide": _operator.truediv, "floor_divide": _operator.floordiv,
           "remainder": _operator.mod, "power": _operator.pow, "equal": _operator.eq, "not_equal": _operator.ne, "less": _operator.lt, "less_equal": _operator.le,
           "greater": _operator.gt, "greater_equal": _operator.ge, "bitwise_and": _operator.and_, "bitwise_or": _operator.or_, "bitwise_xor": _operator.xor,
           "left_shift": _operator.lshift, "right_shift": _operator.rshift, "negative": _operator.neg, "positive": _operator.pos, "absolute": _b.abs,
           "invert": _operator.invert, "square": lambda x: x * x, "reciprocal": lambda x: 1.0 / x, "maximum": lambda x, y: x if x >= y else y,
           "minimum": lambda x, y: x if x <= y else y, "fmax": lambda x, y: x if x >= y or y != y else y, "fmin": lambda x, y: x if x <= y or y != y else y,
           "logical_and": lambda x, y: x and y, "logical_or": lambda x, y: x or y, "logical_not": lambda x: not x,
           "sign": lambda x: _sign(x), "gcd": _common_divisor, "lcm": lambda a, b: _b.abs(a // _common_divisor(a, b) * b) if a and b else 0,
           "bitwise_count": lambda x: int(x).bit_count() if isinstance(x, (int, np.integer)) else x.bit_count(), "floor": lambda x: _rounded(x, "__floor__", _math.floor),
           "ceil": lambda x: _rounded(x, "__ceil__", _math.ceil), "trunc": lambda x: _rounded(x, "__trunc__", _math.trunc), "divmod": divmod,
           "matmul": _operator.matmul}


_NOT_OF_OBJECTS = {"copysign", "divmod", "float_power", "frexp", "heaviside", "isfinite", "isinf", "isnan", "isnat", "ldexp", "logaddexp", "logaddexp2", "modf",
                   "nextafter", "signbit", "spacing"}


def _rounded(x, name, other):
    return getattr(x, name)() if hasattr(x, name) else other(x)


def _sign(x):
    more, less = x > 0, x < 0
    if more:
        return 1
    if less:
        return -1
    if x == 0:
        return 0
    raise TypeError("unorderable types for comparison")


def _method_caller(name):
    """What a ufunc without an operator does to objects: their method of its name."""
    def call(x, *more):
        if more:
            return getattr(x, name)(*more)
        f = getattr(x, name, None)
        if f is None or not callable(f):
            raise TypeError(f"loop of ufunc does not support argument 0 of type {type(x).__name__} which has no callable {name} method")
        return f()
    return call


_STAYS_LONG = {"add", "subtract", "multiply", "maximum", "minimum", "fmax", "fmin"}        # a longdouble and another number make a longdouble


def _no_loop(name, operands):
    kinds = ", ".join(str(type(x.dtype)).replace("party.numpy", "numpy") for x in operands)
    if len(operands) == 1:
        return np._UFuncTypeError(f"ufunc '{name}' did not contain a loop with signature matching types {type(operands[0].dtype)!r} -> None".replace("party.numpy", "numpy"))
    return np._UFuncTypeError(f"ufunc '{name}' did not contain a loop with signature matching types ({kinds}) -> None")


def _spread_out(operands):
    """Operands stretched to one shape."""
    dims = np.broadcast_shapes(*(x.shape for x in operands))
    return dims, [np._stretch(x, dims) for x in operands]


def ufunc(name, operands, weak=(), dt=None):
    """What a ufunc makes of operands (arrays) at least one of which has a dtype of this file's. `weak`: which came as plain
    Python numbers."""
    kinds = [x.dtype for x in operands]
    if dt is not None and dt.kind == "O" or _b.any(d.kind == "O" for d in kinds):
        return _objects(name, operands, dt)
    if name in ("logical_and", "logical_or", "logical_xor") and not _b.any(d.names for d in kinds) or name == "logical_not" and _is_number(kinds[0]):
        # of anything, by whether it is nothing
        return getattr(np, name)(*(nonzero(x) if x.dtype._t == WIDE else x for x in operands))
    if _b.all(_is_number(d) for d in kinds):
        long = (_b.any if name in _STAYS_LONG else _b.all)(d.char in "gG" and i not in weak for i, d in enumerate(kinds)) or dt is not None and dt.char in "gG"
        native = [to_native(x) if i not in weak else x.item() for i, x in enumerate(operands)]
        result = getattr(np, name)(*native)
        if not long or name in _LOGIC:
            return result
        parts = tuple(lengthened(r) for r in result) if isinstance(result, tuple) else lengthened(result)
        return parts
    if _b.any(d.kind in "mM" for d in kinds):
        return _times(name, operands, weak)
    if name == "multiply" and _b.any(d.kind in "SU" for d in kinds):
        raise TypeError("The 'out' kwarg is necessary when using the string multiply ufunc directly. Use numpy.strings.multiply to multiply strings without "
                        "specifying 'out'.")
    if _b.all(d.kind in "SU" for d in kinds):
        return _texts_of(name, operands)
    if name in ("equal", "not_equal"):
        return _records_equal(name, operands)
    raise _no_loop(name, operands)


def lengthened(result):
    """A native result as longdouble or clongdouble."""
    a = np.asarray(result)
    if a.dtype.kind not in "fc":
        return result
    d = _LONG if a.dtype.kind == "f" else _CLONG
    out = _from_native(a.astype(d._twin), d)
    return out if a.shape else out[()]


def _objects(name, operands, dt=None):
    """A ufunc done object by object."""
    if name in _NOT_OF_OBJECTS:
        raise TypeError(f"ufunc '{name}' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the "
                        "casting rule ''safe''")
    if name == "logical_xor" and dt is not None and dt.kind == "b":
        return np.logical_xor(*(nonzero(x) if x.dtype._t == WIDE else x for x in operands))
    f = _PYTHON.get(name) or _method_caller({"conjugate": "conjugate"}.get(name, name))
    dims, spread = _spread_out(operands)
    columns = [_boxed(x) for x in spread]
    results = [f(*xs) for xs in zip(*columns)]
    if name in ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal") and dt is None:
        return _answers([_truth_of(r) for r in results], dims)
    if name == "divmod":
        return tuple(boxes([r[i] for r in results], dims) for i in range(2))
    return boxes(results, dims)


def _boxed(x):
    """The elements of an array as the objects a ufunc on objects sees."""
    return elements(x)


def dot_of_times(a, b):
    """np.dot of spans of time, which are multiplied as the numbers they are kept as."""
    d = promoted(canonical(a.dtype), canonical(b.dtype))
    if d.kind != "m":
        raise _no_loop("multiply", [a, b])
    found = np.dot(*(_numbers_of(x if x.dtype == d else cast(x, d)) for x in (a, b)))
    out = _timed(np.asarray(found), d)
    return out if out.shape else out[()]


def multiplied(a, b):
    """The matrix product of arrays one of which has a dtype of this file's."""
    if _is_number(a.dtype) and _is_number(b.dtype):
        result = np._multiplied(to_native(a), to_native(b))
        return lengthened(result) if a.dtype.char in "gG" or b.dtype.char in "gG" else result
    if a.dtype.kind != "O" and b.dtype.kind != "O":
        raise _no_loop("matmul", [a, b])
    left, right = a.ndim == 1, b.ndim == 1
    a, b = a.reshape(1, -1) if left else a, b.reshape(-1, 1) if right else b
    if a.shape[-1] != b.shape[-2]:
        raise ValueError("matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) "
                         f"(size {b.shape[-2]} is different from {a.shape[-1]})")
    ahead = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    (m, k), n = a.shape[-2:], b.shape[-1]
    rows, columns = (elements(np._stretch(x, ahead + x.shape[-2:])) for x in (a, b.swapaxes(-1, -2)))
    out = []
    for t in range(_math.prod(ahead)):
        for i in range(m):
            row = rows[(t * m + i) * k:(t * m + i + 1) * k]
            for j in range(n):
                column = columns[(t * n + j) * k:(t * n + j + 1) * k]
                out.append(_functools.reduce(_operator.add, map(_operator.mul, row, column)) if k else False)
    made = packed(out, ahead + (() if left else (m,)) + (() if right else (n,)), _OBJ)
    return made if made.shape else made[()]


def _truth_of(r):
    if isinstance(r, np.ndarray) and r.size != 1:
        raise ValueError("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()")
    return _b.bool(r)


def boxes(values, dims):
    if not dims:
        return values[0]
    return packed(values, dims, _OBJ)


def stacked(parts, like):
    """Scalars or arrays of one shape as the rows of an array whose elements are like those of `like` or, for a ufunc's results, theirs."""
    if like.dtype.kind == "O" and not _b.all(isinstance(p, np.ndarray) and p.dtype.kind == "O" for p in parts):
        return packed(parts, (len(parts),), _OBJ)
    return np.stack([np.asarray(p) for p in parts])


def _answers(values, dims):
    out = np.array(values, dtype=np._D[0]).reshape(dims)
    return out if dims else out[()]


def _texts_of(name, operands):
    """Comparing and joining text."""
    if len({x.dtype.kind for x in operands}) > 1 and name in ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "add"):
        raise _no_loop(name, operands)
    dims, spread = _spread_out(operands)
    if name == "add":
        return _texts_back([x + y for x, y in zip(*map(elements, spread))], dims, operands[0].dtype.kind, _b.sum(x.dtype.itemsize for x in operands) // (4 if operands[0].dtype.kind == "U" else 1))
    if name not in ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal"):
        raise _no_loop(name, operands)
    f = _PYTHON[name]
    return _answers([f(x, y) for x, y in zip(*map(elements, spread))], dims)


def text_repeated(a, times):
    """a *= times for text, which stays as long as the room there is."""
    times = np.asarray(times)
    if times.dtype.kind not in "iub":
        raise _no_loop("multiply", [a, times])
    _, (text, counts) = _spread_out([a, times])
    a[...] = packed([x * _b.max(int(n), 0) for x, n in zip(elements(text), elements(counts))], a.shape, a.dtype)
    return a


def _texts_back(values, dims, kind, room=None):
    d = _text_dtype(kind, _b.max(room or 0, _b.max((len(v) for v in values), default=1), 1))
    out = packed(values, dims, d)
    return out if dims else out[()]


def _records_equal(name, operands):
    """== and != of records (field by field) and of bytes without a meaning."""
    a, b = operands
    d, e = a.dtype, b.dtype
    if d.kind != "V" or e.kind != "V" or (d.names is None) != (e.names is None):
        raise _no_loop(name, operands)
    if d.names is not None:
        common = promoted(d, e)
        dims, (a, b) = _spread_out(operands)
        result = np.ones(dims, dtype=np._D[0])
        for m, n in zip(d.names, e.names):
            same = np.asarray(np.equal(a[m], b[n]))
            while same.ndim > len(dims):
                same = same.all(axis=-1)
            result = result & same
        result = np.asarray(result)
        result = result if name == "equal" else ~result
        return result if dims else result[()]
    dims, (a, b) = _spread_out(operands)
    f = _PYTHON[name]
    return _answers([f(x, y) for x, y in zip(elements(a), elements(b))], dims)


def _times(name, operands, weak):
    """Arithmetic and comparisons of dates and times."""
    kinds = [x.dtype.kind for x in operands]
    if len(operands) == 1:
        [x] = operands
        numbers, unit = _numbers_of(x), x.dtype
        if name in ("isnan", "isnat"):
            return numbers == NAT
        if name == "isfinite":
            return numbers != NAT
        if name == "isinf":
            return np.zeros(x.shape, dtype=np._D[0])[()]
        if name in ("positive", "negative", "absolute", "sign") and x.dtype.kind == "m":
            if name == "sign":
                return np.where(numbers == NAT, np.float64(_math.nan), np.sign(numbers))[()]
            return _time_result(getattr(np, name)(numbers), unit, numbers == NAT)
        raise _no_loop(name, operands)
    a, b = operands
    ka, kb = kinds
    if name in ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "maximum", "minimum", "fmax", "fmin"):
        if ka != kb:
            number = "m" in kinds and (ka in "iub" or kb in "iub")
            if not number:
                if name == "equal" or name == "not_equal":
                    raise _no_loop(name, operands)
                raise _no_loop(name, operands)
            a, b = (x if x.dtype.kind == "m" else _timed(to_native(x).astype(np._D[7]), _time_dtype("m", (a if ka == "m" else b).dtype._info.unit)) for x in (a, b))
        try:
            unit = _common_unit(a.dtype._info.unit, b.dtype._info.unit, a.dtype.kind == "m")
        except TypeError:
            if name in ("equal", "not_equal"):
                dims = np.broadcast_shapes(a.shape, b.shape)
                return _answers([name == "not_equal"] * _math.prod(dims), dims)
            raise
        d = _time_dtype(a.dtype.kind, unit)
        x, y = _numbers_of(_recast(a, d)), _numbers_of(_recast(b, d))
        nat = (x == NAT) | (y == NAT)
        if name in ("maximum", "minimum", "fmax", "fmin"):
            best = np.maximum(x, y) if "max" in name else np.minimum(x, y)
            if name[0] == "f":
                best = np.where(x == NAT, y, np.where(y == NAT, x, best))
                return _time_result(best, d, np.zeros(np.shape(best), dtype=np._D[0]))
            return _time_result(best, d, nat)
        result = getattr(np, name)(x, y)
        return (result | nat) if name == "not_equal" else (result & ~nat)
    if name in ("add", "subtract"):
        if ka in "mM" and kb in "mM":
            if name == "add" and ka == kb == "M" or name == "subtract" and ka == "m" and kb == "M":
                raise _no_loop_exact(name, operands)
            unit = _common_unit(a.dtype._info.unit, b.dtype._info.unit, ka == kb == "m")
            if ka != kb and {a.dtype._info.unit[0] in ("Y", "M"), b.dtype._info.unit[0] in ("Y", "M")} == {True, False} and (a if ka == "m" else b).dtype._info.unit[0] in ("Y", "M"):
                raise TypeError(f"Cannot get a common metadata divisor for Numpy {'datetime64' if ka == 'M' else 'timedelta64'} metadata {_unit_text(a.dtype._info.unit)} and "
                                f"{_unit_text(b.dtype._info.unit)} because they have incompatible nonlinear base time units.")
            kind = "M" if "M" in kinds and not (ka == kb) else "m"
            x, y = (_numbers_of(_recast(z, _time_dtype(z.dtype.kind, unit))) for z in (a, b))
        else:
            kind = ka if ka in "mM" else kb
            unit = (a if ka in "mM" else b).dtype._info.unit
            if (kb if ka in "mM" else ka) not in "iub" or name == "subtract" and ka not in "mM" and kind == "M":
                raise _no_loop(name, operands)
            x, y = (_numbers_of(z) if z.dtype.kind in "mM" else to_native(z).astype(np._D[7]) for z in (a, b))
        nat = (x == NAT) & (ka in "mM") | (y == NAT) & (kb in "mM")
        return _time_result(np.add(x, y) if name == "add" else np.subtract(x, y), _time_dtype(kind, unit), nat)
    if "M" in kinds:
        raise _no_loop(name, operands)
    if name == "multiply" and "m" in kinds and ka != kb:
        time, other = (a, b) if ka == "m" else (b, a)
        if other.dtype.kind not in "iubf":
            raise _no_loop(name, operands)
        t, n = _numbers_of(time), to_native(other)
        if n.dtype.kind == "f":
            product = t * n
            nat = (t == NAT) | ~np.isfinite(product)
            return _time_result(np.where(nat, 0, product).astype(np._D[7]), time.dtype, nat)
        return _time_result(t * n.astype(np._D[7]), time.dtype, t == NAT)
    if name in ("divide", "floor_divide", "remainder", "divmod") and ka == "m":
        t = _numbers_of(a)
        if kb == "m":
            unit = _common_unit(a.dtype._info.unit, b.dtype._info.unit, True)
            d = _time_dtype("m", unit)
            x, y = _numbers_of(_recast(a, d)), _numbers_of(_recast(b, d))
            nat = (x == NAT) | (y == NAT)
            if name == "divide":
                return np.where(nat, np.float64(_math.nan), np.divide(x.astype(np._D[11]), y.astype(np._D[11])))[()]
            zero = y == 0
            if name == "floor_divide":
                if np.any(nat):
                    _warnings.warn("invalid value encountered in floor_divide", RuntimeWarning, stacklevel=5)
                return np.where(nat, np.int64(0), np.floor_divide(x, np.where(nat, 1, y)))[()]
            rest = _time_result(np.remainder(x, np.where(zero, 1, y)), d, nat | zero)
            return rest if name == "remainder" else (_times("floor_divide", operands, weak), rest)
        if name in ("divide", "floor_divide") and kb in "iubf":
            n = to_native(b)
            if n.dtype.kind == "f":
                quotient = t / n
                nat = (t == NAT) | ~np.isfinite(quotient)
                return _time_result(np.where(nat, 0, np.floor(quotient) if name == "floor_divide" else quotient).astype(np._D[7]), a.dtype, nat)
            n = n.astype(np._D[7])
            nat = (t == NAT) | (n == 0)
            safe = np.where(nat, 1, n)
            if name == "floor_divide":
                return _time_result(np.floor_divide(t, safe), a.dtype, nat)
            towards_zero = np.sign(t) * np.sign(safe) * (np.absolute(np.where(nat, 0, t)) // np.absolute(safe))
            return _time_result(towards_zero, a.dtype, nat)
    raise _no_loop(name, operands)


def _no_loop_exact(name, operands):
    kinds = ", ".join(repr(x.dtype) for x in operands)
    return np._UFuncTypeError(f"ufunc '{name}' cannot use operands with types {repr(operands[0].dtype)} and {repr(operands[1].dtype)}")


def _time_result(numbers, d, nat):
    """64-bit numbers as times, NaT where `nat`."""
    numbers = np.where(nat, np.int64(NAT), numbers)
    out = _timed(np.asarray(numbers).astype(np._D[7]), canonical(d))
    return out if out.shape else out[()]


# ---------------------------------------------------------------- methods

def _sort_key(d, down=False):
    """What elements of a dtype are ordered by."""
    if d.kind in "fc" and d._twin is not None or d._t != WIDE and d.kind in "fc":
        return lambda v: (v != v, 0 if v != v else (v.real, v.imag) if isinstance(v, complex) else v)
    if d.kind in "mM":
        return lambda v: (v == NAT, v)
    if d.names is not None:
        return lambda v: tuple(x.tolist() if isinstance(x, np.ndarray) else x for x in v)
    return lambda v: v


def _orderable(a):
    """The elements of a as things Python can put in order."""
    return np._numbers(_numbers_of(a)) if a.dtype.kind in "mM" else elements(a)


def argsorted(a, axis, order=None, down=False):
    """Where the elements along a dimension go in order."""
    d = a.dtype
    if order is not None:
        names = [order] if isinstance(order, str) else list(order)
        if d.names is None:
            raise ValueError("Cannot specify order when the array has no fields.")
        for n in names:
            if n not in d.names:
                raise ValueError(f"unknown field name: {n}")
        names += [n for n in d.names if n not in names]
        a = a[names]
    line = a.swapaxes(axis, -1)
    n = line.shape[-1]
    flat = _orderable(line)
    by = _sort_key(d)
    places = []
    for r in range(line.size // n if n else 0):
        row = flat[r * n:r * n + n]
        if down:
            keyed = [by(v) for v in row]
            gone = [i for i in range(n) if isinstance(keyed[i], tuple) and keyed[i][0] is True]
            rest = [i for i in range(n) if i not in set(gone)]
            rest.sort(key=lambda i: keyed[i], reverse=False)
            rest = sorted(rest, key=_functools.cmp_to_key(lambda i, j: (keyed[i] < keyed[j]) - (keyed[j] < keyed[i])))
            places += rest + gone
        else:
            places += sorted(range(n), key=lambda i: by(row[i]))
    out = np.array(places, dtype=np._D[7]).reshape(line.shape) if places else np.zeros(line.shape, dtype=np._D[7])
    return np._n_ordered(out.swapaxes(axis, -1))


def _over_rows(a, axis):
    """(rows of elements to be reduced, the shape of the answers, the shape with the dimensions kept)."""
    axes = np._over(axis, a.ndim)
    rest = [k for k in range(a.ndim) if k not in axes]
    count = _math.prod(a.shape[k] for k in axes)
    flat = elements(a.transpose(rest + axes) if a.ndim else a)
    rows = [flat[i * count:i * count + count] for i in range(_math.prod(a.shape[k] for k in rest))]
    return rows, tuple(a.shape[k] for k in rest), tuple(1 if k in axes else n for k, n in enumerate(a.shape))


class Methods:
    """The methods of ndarray that need to know what the elements are, for the dtypes of this file."""

    # ---- elements
    def item(self, *index):
        if index:
            index = index[0] if len(index) == 1 else index
            found = self[index] if isinstance(index, tuple) else self.reshape(-1)[index]
            return found.item() if isinstance(found, (np.ndarray, np.generic)) and not isinstance(found, _LongNumber) else found
        if self.size != 1:
            raise ValueError("can only convert an array of size 1 to a Python scalar")
        if self.dtype.char in "gG":
            return self.reshape(-1)[0]
        return elements(self)[0]

    def tolist(self):
        flat = elements(self) if self.dtype.char not in "gG" else list(self.reshape(-1))
        if self.dtype.kind == "V" and self.dtype.names is None:
            flat = [bytes(v) for v in flat]
        return np._nested(flat, self.shape)[0]

    def _wide_float(self):
        Methods._one(self)
        [value] = elements(self)
        if value is self:
            raise RecursionError("the array contains itself")
        return _float(value)

    def _wide_int(self):
        Methods._one(self)
        value = elements(_numbers_of(self) if self.dtype.kind in "mM" else self)[0]
        return _whole(value)

    def _wide_index(self):
        if self.dtype.kind == "O" and self.size == 1 and not self.shape or self.dtype._twin is not None and self.dtype.kind in "iu" and not self.shape:
            return _operator.index(elements(self)[0])
        raise TypeError("only integer scalar arrays can be converted to a scalar index")

    def _wide_bool(self):
        value = elements(self)[0]
        if self.dtype.kind in "mM":
            return _b.bool(_numbers_of(self).reshape(-1)[0])
        if self.dtype.kind == "V":
            return self.tobytes().strip(b"\0") != b""
        return _truth(value)

    def _one(self):
        if self.shape:
            raise TypeError("only 0-dimensional arrays can be converted to Python scalars")

    def __complex__(self):
        Methods._one(self)
        return complex(elements(self)[0])

    def fill(self, value):
        self[...] = np.asarray(value, dtype=self.dtype) if self.dtype.kind != "O" else packed([value], (), _OBJ)

    # ---- other dtypes
    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        d = np.dtype(dtype) if dtype is not None else np._D[11]
        if casting != "unsafe" and not np.can_cast(self.dtype, d, casting):
            raise TypeError(f"Cannot cast array data from {self.dtype!r} to {d!r} according to the rule '{casting}'")
        if not copy and d == self.dtype:
            return self
        if order != "C" and self.ndim > 1 and np._turned(self, order):
            return cast(self.T, d).T
        return cast(self, d)

    def byteswap(self, inplace=False):
        out = self if inplace else self.copy()
        d = self.dtype
        sizes = {"c": d.itemsize // 2, "U": 4}.get(d.kind, d.itemsize)
        if d.names is not None:
            for n in d.names:
                out[n].byteswap(inplace=True)
            return out
        if d.kind not in "SOV" and sizes > 1 and out.size:
            raw = out._window(0, (*out.shape, d.itemsize // sizes, sizes), (*out.strides, sizes, 1), np._D[2])
            raw[...] = raw[..., ::-1].copy()
        return out

    # ---- parts
    @staticmethod
    def _half(self, which):
        if self.dtype.kind == "c":
            part = getattr(np, which)(to_native(self)) if self.dtype.byteorder != ">" else None
            if part is None:
                half = swapped(np._D[11 if self.itemsize == 16 else 10], ">")
                return self._window(0 if which == "real" else half.itemsize, self.shape, self.strides, half)
            return part._window(0, part.shape, part.strides, _LONG)
        if self.dtype.kind == "O":
            return packed([getattr(v, which, 0 if which == "imag" else v) for v in elements(self)], self.shape, _OBJ)
        return self if which == "real" else np.zeros(self.shape, dtype=self.dtype)

    def conj(self):
        if self.dtype.kind == "c":
            return np.conjugate(self)
        if self.dtype.kind == "O":
            return _objects("conjugate", [self])
        if self.dtype.kind in "SUVmM":
            raise TypeError("cannot conjugate non-numeric dtype")
        return self

    conjugate = conj

    def nonzero(self):
        return np.nonzero(nonzero(self))

    # ---- one for many
    def _reduced(self, name, axis, keepdims, start=None, dt=None):
        d = self.dtype
        rows, dims, kept = _over_rows(self, axis)
        if d.kind == "O" or dt is not None and dt.kind == "O":
            f = _PYTHON[name]
            usual = {"add": 0, "multiply": 1, "logical_or": False, "logical_and": True}.get(name)
            out = []
            for row in rows:
                if start is not None:
                    row = [start, *row]
                if not row:
                    if usual is None:
                        raise ValueError(f"zero-size array to reduction operation {name} which has no identity")
                    row = [usual]
                out.append(_functools.reduce(f, row))
            made = packed(out, kept if keepdims else dims, _OBJ)
            return made if made.shape else out[0]
        raise _no_loop(name, [self, self])

    def _through(self, name, axis, dtype, out, keepdims, initial, where, want=None):
        """A reduction of numbers that have a native twin, or of objects, dates and text."""
        d = self.dtype
        if where is not True and where is not np._NoValue and d.kind == "O":
            if name in ("sum", "prod") and initial is np._NoValue:
                raise ValueError(f"reduction operation '{'add' if name == 'sum' else 'multiply'}' does not have an identity, so to use a where mask one has to "
                                 "specify 'initial'")
            where = np.broadcast_to(np.asarray(where, dtype=bool), self.shape)
            neutral = {"sum": 0, "prod": 1, "any": False, "all": True}.get(name, None if initial is np._NoValue else initial)
            self = np.where(where, self, packed([neutral], (), _OBJ))
        ufunc_name = {"sum": "add", "prod": "multiply", "min": "minimum", "max": "maximum", "any": "logical_or", "all": "logical_and"}[name]
        if d._twin is not None:
            options = {} if name in ("min", "max", "any", "all") or dtype is None or np.dtype(dtype).char in "gG" else {"dtype": dtype}
            result = getattr(to_native(self), name)(axis=axis, keepdims=keepdims, **options, **({"initial": initial} if initial is not np._NoValue else {}),
                                                     **({"where": where} if where is not True and where is not np._NoValue else {}))
            if d.char in "gG" and not options and name not in ("any", "all"):
                result = lengthened(result)
        elif d.kind == "O":
            result = Methods._reduced(self, ufunc_name, axis, keepdims, None if initial is np._NoValue else initial)
            if dtype is not None and np.dtype(dtype).kind != "O":
                result = np.asarray(result).astype(dtype)[()]
        elif name in ("any", "all"):
            result = getattr(self.astype(np._D[0]), name)(axis=axis, keepdims=keepdims)
        elif d.kind in "mM" and name in ("min", "max") or d.kind == "m" and name == "sum":
            result = Methods._of_times(self, name, axis, keepdims, None if initial is np._NoValue else initial, where)
        else:
            raise _no_loop(ufunc_name, [self, self])
        return result if out is None else np._reduced(ufunc_name, np.asarray(result), out)

    def _of_times(self, name, axis, keepdims, start=None, where=True):
        numbers, d = _numbers_of(self), self.dtype
        if where is not True and where is not np._NoValue:
            if name != "sum" and start is None:
                raise ValueError(f"reduction operation '{name}imum' does not have an identity, so to use a where mask one has to specify 'initial'")
            numbers = np.where(np._where_of(np.asarray(where, dtype=bool), self.shape), numbers, 0 if name == "sum" else _time_number(start, d))
        nat = numbers == NAT
        if name == "sum":
            total = np.where(nat, 0, numbers).sum(axis=axis, keepdims=keepdims)
        else:
            total = getattr(numbers, name)(axis=axis, keepdims=keepdims)
        if start is not None:
            total = total + _time_number(start, d) if name == "sum" else getattr(np, name + "imum")(total, _time_number(start, d))
        return _time_result(total, d, nat.any(axis=axis, keepdims=keepdims))

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, initial=np._NoValue, where=True):
        return Methods._through(self, "sum", axis, dtype, out, keepdims, initial, where)

    def prod(self, axis=None, dtype=None, out=None, keepdims=False, initial=np._NoValue, where=True):
        return Methods._through(self, "prod", axis, dtype, out, keepdims, initial, where)

    def min(self, axis=None, out=None, keepdims=False, initial=np._NoValue, where=True):
        return Methods._through(self, "min", axis, None, out, keepdims, initial, where)

    def max(self, axis=None, out=None, keepdims=False, initial=np._NoValue, where=True):
        return Methods._through(self, "max", axis, None, out, keepdims, initial, where)

    def any(self, axis=None, out=None, keepdims=False, *, where=True, dtype=None):
        return Methods._truths(self, "any", axis, out, keepdims, where, dtype)

    def all(self, axis=None, out=None, keepdims=False, *, where=True, dtype=None):
        return Methods._truths(self, "all", axis, out, keepdims, where, dtype)

    def _truths(self, name, axis, out, keepdims, where, dtype):
        if self.dtype.kind == "O" and dtype is not None and np.dtype(dtype).kind == "O":
            return Methods._through(self, name, axis, None, out, keepdims, np._NoValue, where)
        result = getattr(nonzero(self) if self.dtype.kind != "V" or self.dtype.names is None else self.astype(bool), name)(
            axis=axis, keepdims=keepdims, where=where)
        return result if out is None else np._reduced("logical_or", np.asarray(result), out)

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
        d = self.dtype
        if d._twin is not None:
            result = to_native(self).mean(axis=axis, dtype=dtype if dtype is None or np.dtype(dtype).char not in "gG" else None, keepdims=keepdims, where=where)
            result = lengthened(result) if d.char in "gG" and (dtype is None or np.dtype(dtype).char in "gG") else result
        else:
            count = self._counted(axis, where)
            count = np.int64(count) if not np.ndim(count) else count
            total = Methods.sum(self, axis, None, None, keepdims, np._NoValue, where)
            if not np.ndim(count) and not count:
                _warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=3)
            result = np.divide(total, count if not np.ndim(count) else count.reshape(np.shape(total))) if d.kind != "O" or isinstance(total, np.ndarray) else total / count
        return result if out is None else np._reduced("add", np.asarray(result), out)

    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, mean=np._NoValue, correction=np._NoValue):
        d = self.dtype
        if d._twin is not None:
            result = to_native(self).var(axis=axis, dtype=dtype if dtype is None or np.dtype(dtype).char not in "gG" else None, ddof=ddof, keepdims=keepdims, where=where,
                                          mean=mean, correction=correction)
            result = lengthened(result) if d.char in "gG" else result
        elif d.kind == "O":
            count = self._counted(axis, where)
            count = np.int64(count) if not np.ndim(count) else count.squeeze(axis) if not keepdims else count
            centre = np.asarray(Methods.mean(self, axis, keepdims=True, where=where))
            apart = self - centre
            result = np.asarray((apart * np.conjugate(apart)), dtype=_OBJ).sum(axis=axis, keepdims=keepdims) / (count - ddof)
        else:
            raise _no_loop("add", [self, self])
        return result if out is None else np._reduced("add", np.asarray(result), out)

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, **more):
        spread = Methods.var(self, axis, dtype, None, ddof, keepdims, **more)
        result = np.sqrt(spread)
        return result if out is None else np._reduced("add", np.asarray(result), out)

    def _placed(self, name, axis, keepdims, out):
        d = self.dtype
        if d._twin is not None:
            return getattr(to_native(self), name)(axis=axis, out=out, keepdims=keepdims)
        if d.kind == "V":
            raise TypeError("data type not ordered")
        if not self.size and (axis is None or not self.shape[np._axes(axis, self.ndim)[0]]):
            raise ValueError(f"attempt to get {name} of an empty sequence")
        if d.kind in "mM":
            numbers = _numbers_of(self)
            if name == "argmin":                    # a NaT is found first by both
                return np.argmin(numbers, axis=axis, keepdims=keepdims) if out is None else np._reduced(name, np.argmin(numbers, axis=axis, keepdims=keepdims), out)
            nat = numbers == NAT
            numbers = np.where(nat, np.int64(2 ** 63 - 1), numbers)
            result = np.argmax(numbers, axis=axis, keepdims=keepdims)
            return result if out is None else np._reduced(name, result, out)
        rows, dims, kept = _over_rows(self, None if axis is None else np._over(axis, self.ndim)[0])
        best = []
        for row in rows:
            at = 0
            for i in range(1, len(row)):
                if row[at] != row[at]:
                    break
                if row[i] != row[i] or (row[i] < row[at] if name == "argmin" else row[i] > row[at]):
                    at = i
            best.append(at)
        result = np.array(best, dtype=np._D[7]).reshape(kept if keepdims else dims)
        result = result if result.shape else result[()]
        return result if out is None else np._reduced(name, result, out)

    def argmin(self, axis=None, out=None, *, keepdims=False):
        return Methods._placed(self, "argmin", axis, keepdims, out)

    def argmax(self, axis=None, out=None, *, keepdims=False):
        return Methods._placed(self, "argmax", axis, keepdims, out)

    def _running(self, name, axis, dtype, out):
        a = self.reshape(-1) if axis is None or not self.ndim else self
        axis = 0 if axis is None else np._axes(axis, a.ndim)[0]
        d = self.dtype
        turned = np._shared_order((a,)) if out is None else None
        if turned is not None:
            return np._in_shared_order(lambda x: Methods._running(x, name, turned.index(axis), dtype, None), (a,))
        if d._twin is not None:
            result = getattr(to_native(a), "cumsum" if name == "add" else "cumprod")(axis=axis, dtype=None if dtype is None or np.dtype(dtype).char in "gG" else dtype)
            result = lengthened(result) if d.char in "gG" else result
        elif d.kind == "O" or d.kind == "m" and name == "add":
            f = _PYTHON[name]
            line = a.swapaxes(axis, -1)
            n, flat, made = line.shape[-1], list(line.reshape(-1)), []
            for r in range(line.size // n if n else 0):
                total = None
                for i, v in enumerate(flat[r * n:r * n + n]):
                    total = v if i == 0 else f(total, v)
                    made.append(total)
            result = packed(made, line.shape, canonical(d)).swapaxes(axis, -1).copy()
        else:
            raise _no_loop(name, [self, self])
        return result if out is None else np._reduced("add", result, out)

    def cumsum(self, axis=None, dtype=None, out=None):
        return Methods._running(self, "add", axis, dtype, out)

    def cumprod(self, axis=None, dtype=None, out=None):
        return Methods._running(self, "multiply", axis, dtype, out)

    def ptp(self, axis=None, out=None, keepdims=False):
        result = np.subtract(Methods.max(self, axis, keepdims=keepdims), Methods.min(self, axis, keepdims=keepdims))
        return result if out is None else np._reduced("subtract", np.asarray(result), out)

    def clip(self, min=None, max=None, out=None, **more):
        result = self
        if min is not None:
            result = np.maximum(result, min)
        if max is not None:
            result = np.minimum(result, max)
        result = self.copy() if result is self else np.asarray(result)
        if out is None:
            return result if result.shape else result[()]
        out[...] = result
        return out

    def round(self, decimals=0, out=None):
        if self.dtype._twin is not None:
            result = to_native(self).round(decimals)
            result = lengthened(result) if self.dtype.char in "gG" else result.astype(self.dtype) if self.dtype.kind in "iuc" else result
        elif self.dtype.kind == "O":
            result = np.rint(self) if not decimals else np.rint(self * 10 ** decimals) / 10 ** decimals
        else:
            raise _no_loop("rint", [self])
        if out is None:
            return result
        out[...] = result
        return out

    # ---- order
    def argsort(self, axis=-1, kind=None, order=None, *, stable=None, descending=None):
        if kind is not None and stable is not None:
            raise ValueError("`kind` and keyword parameters can't be provided at the same time. Use only one of them.")
        a = self.reshape(-1) if axis is None or not self.ndim else self
        axis = 0 if axis is None else np._axes(axis, a.ndim)[0]
        if a.dtype._twin is not None:
            return to_native(a).argsort(axis, stable=stable, descending=descending)
        return argsorted(a, axis, order, _b.bool(descending))

    def sort(self, axis=-1, kind=None, order=None, *, stable=None, descending=None):
        if not self.ndim:
            raise np.exceptions.AxisError(axis, 0)
        axis = np._axes(axis, self.ndim)[0]
        places = Methods.argsort(self, axis, kind, order, stable=stable, descending=descending)
        self[...] = np.take_along_axis(self, places, axis)

    def searchsorted(self, v, side="left", sorter=None):
        import bisect
        values = np.asarray(v)
        d = promoted(self.dtype, values.dtype)
        a = self if sorter is None else self[np.asarray(sorter)]
        line, wanted = (x if x.dtype == d else cast(x, d) if x.dtype._t == WIDE or d._t == WIDE else x.astype(d) for x in (a, values))
        if d._twin is not None or d._t != WIDE:
            return np.searchsorted(to_native(line), to_native(wanted), side)
        by = _sort_key(d)
        row = [by(x) for x in _orderable(line)]
        find = bisect.bisect_right if side == "right" else bisect.bisect_left
        out = np.array([find(row, by(x)) for x in _orderable(wanted)], dtype=np._D[7]).reshape(wanted.shape)
        return out if out.shape else out[()]

    def dot(self, other, out=None):
        return np.dot(self, other, out)


def nonzero(a):
    """Where the elements of a are not nothing: as an array of true and false."""
    d = a.dtype
    if d._twin is not None:
        return to_native(a) != 0
    if d.kind in "mM":
        return _numbers_of(a) != 0
    if d.kind == "V":
        raw, n = a.tobytes(), d.itemsize
        return np.array([raw[i * n:i * n + n].strip(b"\0") != b"" for i in range(a.size)], dtype=np._D[0]).reshape(a.shape)
    return np.array([_truth(v) for v in elements(a)], dtype=np._D[0]).reshape(a.shape)


def getfield(a, dtype, offset=0):
    d = np.dtype(dtype)
    if offset < 0 or offset + d.itemsize > a.itemsize:
        raise ValueError(f"Need 0 <= offset <= {a.itemsize} for requested type but received offset = {offset}")
    return a._window(offset, a.shape, a.strides, d)


def field(a, index):
    """a["name"], or a[["name", ...]]."""
    d = a.dtype
    if isinstance(index, str):
        if d.names is None or index not in d.fields:
            if d.names is None:
                raise IndexError("only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices")
            raise ValueError(f"no field of name {index}")
        f = d.fields[index]
        out = a._window(f[1], a.shape, a.strides, f[0])
        return unfolded(out) if f[0].subdtype else out
    names = list(index)
    for n in names:
        if n not in d.fields:
            raise KeyError(f"no field of name {n}")
    return a._window(0, a.shape, a.strides, _some_fields(d, names))


def names_a_field(a, index):
    """Whether an index is the name of a field, or a list of them."""
    return isinstance(index, str) or isinstance(index, list) and _b.bool(index) and a.dtype.names is not None and _b.all(isinstance(n, str) for n in index)


def put_whole(a, index, value):
    """a[index] = value for an array of objects when the index is that of one element: that very object. False for another index."""
    parts = index if type(index) is tuple else (index,)
    if len(parts) != a.ndim or not _b.all(isinstance(p, (int, np.integer)) and not isinstance(p, _b.bool) for p in parts):
        return False
    plan = np._Methods._plan(a, parts) if parts else ("window", 0, [], [])
    if np._f_flags(a) & 2:
        raise ValueError("assignment destination is read-only")
    np._n_put_objects(a._window(*plan[1:]), [value])
    return True


def no_objects(a):
    """None into every place of a new array, or of its records, that is to hold an object."""
    d = a.dtype
    if d.kind == "O":
        np._n_put_objects(a, [None] * a.size)
    for n in d.names or ():
        if d.fields[n][0].hasobject:
            no_objects(field(a, n))


def ranged(start, stop, step, d):
    """np.arange for dtypes that are not native numbers, and for truth values."""
    things = [x for x in (start, stop, step) if x is not None]
    if d is not None and d.kind in "mM" or d is None and _b.any(isinstance(x, (datetime64, timedelta64)) or isinstance(x, np.ndarray) and x.dtype.kind in "mM"
                                                                for x in things):
        return _times_ranged(start, stop, step, d)
    for x in (d, *(np.asarray(x).dtype for x in things)):
        if x is not None and x.kind in "SUV":
            raise TypeError(f"arange() not supported for inputs with DType {type(x)!r}.".replace("party.numpy", "numpy"))
    if d is not None and d.kind == "b":
        made = np.arange(start, stop, step)
        if made.size > 2:
            raise TypeError("arange() is only supported for booleans when the result has at most length 2.")
        return made.astype(bool)
    if d is not None and d._twin is not None or d is None and not _b.any(isinstance(x, np.ndarray) and x.dtype.kind == "O" for x in things):
        plain = [x._v if isinstance(x, _LongNumber) else x.item() if isinstance(x, np.ndarray) else x for x in (start, stop, step)]
        made = np.arange(*plain, dtype=None if d is None else d._twin)
        if d is None:
            d = _LONG if _b.any(isinstance(x, longdouble) for x in things) else _CLONG if _b.any(isinstance(x, clongdouble) for x in things) else made.dtype
        return _from_native(made.astype(d._twin), d) if d._t == WIDE else made
    if stop is None:
        start, stop = 0, start
    step = 1 if step is None else step
    start, stop, step = (x.item() if isinstance(x, np.ndarray) else x for x in (0 if start is None else start, stop, step))
    out, at = [], start
    for _ in range(_b.max(0, _math.ceil((stop - start) / step))):
        out.append(at)
        at = at + step
    return packed(out, (len(out),), _OBJ)


def _times_ranged(start, stop, step, d):
    """np.arange of dates or times."""
    if stop is None:
        start, stop = None, start
    dates = d is not None and d.kind == "M" or isinstance(stop, datetime64) or isinstance(start, datetime64)
    if dates and start is None:
        raise ValueError("arange requires both a start and a stop for NumPy datetime64 ranges")
    units = [d._info.unit] if d is not None and d._info.unit[0] is not None else []
    if not units:
        for x in (start, stop, step):
            x = datetime64(x) if dates and isinstance(x, (str, _dt.date)) and x is not step else x
            x = x[()] if isinstance(x, np.ndarray) else x
            if isinstance(x, (datetime64, timedelta64)):
                units.append(x._unit)
    unit = _functools.reduce(lambda a, b: _common_unit(a, b, not dates), units, (None, 1))
    own, apart = _time_dtype("M" if dates else "m", unit), _time_dtype("m", unit)
    first = 0 if start is None else _time_number(start, own)
    by = 1 if step is None else _time_number(step, apart)
    last = first + _time_number(stop, apart) if dates and isinstance(stop, (int, timedelta64)) and not isinstance(stop, datetime64) else _time_number(stop, own)
    if NAT in (first, last, by):
        raise ValueError("arange: cannot use NaT (not-a-time) datetime values")
    if by == 0:
        raise ValueError("arange: step cannot be zero")
    made = _timed(np._n_iota(first, by, _b.max(0, -((first - last) // by)), 7), own)
    return made if d is None or d.byteorder != ">" else made.astype(swapped(own, ">"))


def zeroed(a):
    """Whole numbers 0 into a new array that holds objects."""
    d = a.dtype
    if d.kind == "O":
        np._n_put_objects(a, [0] * a.size)
    for n in d.names or ():
        if d.fields[n][0].hasobject:
            zeroed(field(a, n))


# ---------------------------------------------------------------- np.dtypes

class _Dtypes:
    """np.dtypes: the classes of the dtypes."""
    ByteDType, UByteDType, ShortDType, UShortDType = (_CLASSES[n] for n in ("Int8DType", "UInt8DType", "Int16DType", "UInt16DType"))
    IntDType, UIntDType, LongDType, ULongDType, LongLongDType, ULongLongDType = (
        _CLASSES[n] for n in ("Int32DType", "UInt32DType", "Int64DType", "UInt64DType", "Int64DType", "UInt64DType"))


for _name, _cls in _CLASSES.items():
    setattr(_Dtypes, _name, _cls)
_Dtypes.__all__ = [n for n in vars(_Dtypes) if n.endswith("DType")]
dtypes = _Dtypes()
