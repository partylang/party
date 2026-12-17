"""party.numpy: the NumPy cup. NumPy's interface, on Party's own engine.

    import party.numpy as np

The array type, the scalars and the loops over their numbers are in _front.py
(Python that Party compiles to assembly) and in the assembly beside it; this
file is the Python on top: dtypes, the names NumPy gives things, and what is
rarer. Some of that still runs on the older engine in _core.py, which works in
64-bit floats: arrays are copied over for the length of a call.

Numbers are stored as their dtype says: an int8 takes a byte and wraps around
as one, a float32 is four bytes, a complex128 sixteen.

What is not here yet is handed to NumPy itself when NumPy is installed: the
arrays are copied over, NumPy does the work, the answer is copied back, and
`party.numpy.fallbacks` remembers which names went that way. Without NumPy
such a name raises an error that says so.
"""
import sys as _sys

if _sys.version_info < (3, 11):
    raise ImportError("party.numpy needs Python 3.11 or newer, and this is Python %d.%d. Apple's python3 is 3.9: install a newer one "
                      "from python.org or with `brew install python`. (The compiler itself runs on 3.9.)" % _sys.version_info[:2])

import builtins as _b
import functools as _functools
import importlib as _importlib
import math as _math
import os as _os
import sys as _sys
import reprlib as _reprlib
import types as _types

from .. import accel as _accel

import ctypes as _ct

_here = _os.path.dirname(_os.path.abspath(__file__))
_core = _accel.load(_os.path.join(_here, "_core.py"))      # the older engine: Python that Party compiles
_front = _accel.load(_os.path.join(_here, "_front.py"))    # the types themselves: a system module, and its assembly

FLOAT, INT, BOOL, COMPLEX = 0, 1, 2, 3      # what the older engine is told an array's numbers are
pi, e, inf, nan, newaxis = _math.pi, _math.e, _math.inf, _math.nan, None
euler_gamma = 0.5772156649015329
fallbacks = set()       # names that NumPy itself answered

_T = ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
      "float16", "float32", "float64", "complex64", "complex128")
_B1, _I8, _U8, _F2, _F4, _F8, _C8, _C16 = 0, 7, 8, 9, 10, 11, 12, 13


class _NoValueType:
    """The default of an argument that NumPy shows as <no value>."""

    def __repr__(self):
        return "<no value>"


_NoValue = _NoValueType()


class _DTypeMeta(type):
    """The type of the classes of dtypes."""
    _abstract = property(lambda cls: cls is dtype)
    _is_numeric = property(lambda cls: cls.__name__[:-5].rstrip("0123456789") in ("Bool", "Int", "UInt", "Float", "Complex", "LongDouble", "CLongDouble"))
    _legacy = property(lambda cls: cls.__name__ != "StringDType")


class dtype(metaclass=_DTypeMeta):
    """What an array's elements are. There is one object for each of the 14 native kinds; the others (objects, text, dates,
    records, numbers in the other byte order) are made by _wide.py."""
    __slots__ = ("name", "_t", "_k", "itemsize", "kind", "char", "num", "str", "type", "byteorder", "alignment", "_twin", "_info", "__weakref__")
    _specs = {}

    def __new__(cls, dtype=_NoValue, align=False, copy=False, **kwargs):
        if cls is not _any_dtype:
            return _wide.of_class(cls, dtype, kwargs)
        spec, metadata = dtype, None
        if "metadata" in kwargs:
            metadata = kwargs.pop("metadata")
            if not isinstance(metadata, dict):
                raise TypeError(f"dtype() argument 'metadata' must be dict, not {type(metadata).__name__}")
        if kwargs:
            raise TypeError(f"dtype() got an unexpected keyword argument '{next(iter(kwargs))}'")
        if metadata is None:
            if isinstance(spec, _any_dtype):
                return spec if not copy else _wide.again(spec)
            try:
                found = cls._specs.get(spec)
            except TypeError:
                found = None
            if found is not None:
                return found
        if spec is _NoValue:
            raise TypeError("dtype() missing required argument 'dtype' (pos 1)")
        return _wide.described(spec, align, metadata)

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, dtype):
            try:
                other = dtype(other)
            except (TypeError, ValueError, NotImplementedError):
                return False
        return self is other or (self._t == 14 or other._t == 14) and _wide.key(self) == _wide.key(other)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(_wide.key(self))

    def __lt__(self, other):
        return can_cast(self, other) and not self == dtype(other)

    def __le__(self, other):
        return can_cast(self, other)

    def __gt__(self, other):
        return can_cast(other, self) and not self == dtype(other)

    def __ge__(self, other):
        return can_cast(other, self)

    def __bool__(self):
        return True

    def __repr__(self):
        return f"dtype('{self.name}')" if self._t != 14 else _wide.spelled(self)

    def __str__(self):
        return self.name if self._t != 14 else _wide.written(self)

    def __reduce__(self):
        return (dtype, (self.str,)) if self._t != 14 else _wide.reduced(self)

    def __len__(self):
        return len(self.names or ())

    def __getitem__(self, key):
        return _wide.field_dtype(self, key)

    def __mul__(self, count):
        return _wide.repeated(self, count)

    __rmul__ = __mul__

    def newbyteorder(self, new_order="S", /):
        return _wide.swapped(self, new_order)

    def _of(name, usual):
        """Something that only the dtypes of _wide.py can have."""
        return property(lambda self: usual if self._info is None else getattr(self._info, name))

    fields = property(lambda self: None if self._info is None or self._info.fields is None else _types.MappingProxyType(self._info.fields))
    subdtype, shape, hasobject, isalignedstruct, metadata = _of("subdtype", None), _of("shape", ()), _of("held", False), _of("aligned", False), _of("metadata", None)
    del _of
    ndim = property(lambda self: len(self.shape))
    base = property(lambda self: self if self.subdtype is None else self.subdtype[0])
    descr = property(lambda self: [("", self.str)] if self._t != 14 else _wide.description(self))
    isnative = property(lambda self: self.byteorder != ">" and (self.names is None or _b.all(self.fields[n][0].isnative for n in self.names)))
    isbuiltin = property(lambda self: 1 if self._t != 14 else _wide.built_in(self))
    flags = property(lambda self: 0 if self._t != 14 else _wide.flag_bits(self))
    _format = property(lambda self: _wide.buffer_format(self))

    @property
    def names(self):
        return None if self._info is None else self._info.names

    @names.setter
    def names(self, names):
        _wide.renamed(self, names)


    __class_getitem__ = classmethod(lambda cls, item: _wide.alias_of(cls, item))

    def __setstate__(self, state):
        _wide.set_state(self, state)


_any_dtype = dtype          # (__new__ has an argument of that name)


def _dtypes():
    made = []
    sizes = (1, 1, 1, 2, 2, 4, 4, 8, 8, 2, 4, 8, 8, 16)
    for t, name in enumerate(_T):
        d = object.__new__(dtype)
        d.name, d._t, d.itemsize = name, t, sizes[t]
        d.kind, d.char, d.num = "biuiuiuiufffcc"[t], "?bBhHiIlLefdFD"[t], (0, 1, 2, 3, 4, 5, 6, 7, 8, 23, 11, 12, 14, 15)[t]
        d._k = BOOL if t == 0 else INT if t <= 8 else FLOAT if t <= 11 else COMPLEX
        d.byteorder = "|" if d.itemsize == 1 else "="
        d.alignment = d.itemsize // 2 if d.kind == "c" else d.itemsize
        d.str = ("|" if d.itemsize == 1 else "<") + ("b" if t == 0 else d.kind) + str(d.itemsize)
        d.type = d._twin = d._info = None
        made.append(d)
        for spec in (name, d.char, d.str, d.str[1:], "=" + d.str[1:]):
            dtype._specs[spec] = d
    by_name = dict(zip(_T, made))
    dtype._specs["=" + made[0].str] = made[0]
    for spec, name in ((None, "float64"), (float, "float64"), (int, "int64"), (_b.bool, "bool"), (complex, "complex128"),
                       ("float", "float64"), ("int", "int64"), ("complex", "complex128"), ("double", "float64"),
                       ("single", "float32"), ("half", "float16"), ("bool_", "bool"), ("intp", "int64"), ("uintp", "uint64"),
                       ("int_", "int64"), ("uint", "uint64"), ("long", "int64"), ("ulong", "uint64"), ("longlong", "int64"),
                       ("ulonglong", "uint64"), ("byte", "int8"), ("ubyte", "uint8"), ("short", "int16"), ("ushort", "uint16"),
                       ("intc", "int32"), ("uintc", "uint32"), ("cdouble", "complex128"), ("csingle", "complex64"),
                       ("q", "int64"), ("Q", "uint64"), ("p", "int64"), ("P", "uint64"), ("b1", "bool"), ("n", "int64"), ("N", "uint64"), ("float_", "float64")):
        dtype._specs[spec] = by_name[name]
    return made


_D = _dtypes()          # the dtype objects, by kind


import array as _array
import pickle as _pickle
import enum as _enum
import warnings as _warnings
import operator as _operator
import struct as _struct
from itertools import chain as _chain


def _unsupported(what):
    return NotImplementedError(f"party.numpy does not have {what} yet")


class _NoLoop(TypeError):
    """An operation the native loops do not have for these kinds of number."""


# ---- the types, made by _front.py -------------------------------------------------------------

_dll = _ct.PyDLL(_front._lib._name)         # CPython's own functions are called in there: the interpreter lock stays held
_O, _I = _ct.py_object, _ct.c_int64


def _raw(name, gives, *takes):
    fn = getattr(_dll, "pyx_" + name)
    fn.restype, fn.argtypes = gives, list(takes)
    return fn


_f_make = _raw("make", _O, *([_I] * 8))             # nd, six dimensions, kind
_f_window = _raw("window", _O, _O, *([_I] * 15))    # array, offset, nd, six dimensions, six steps, kind
_f_address = _raw("address", _I, _O)
_f_in_order = _raw("in_order", _I, _O)
_f_same_block = _raw("same_block", _I, _O, _O)
_f_read_as = _raw("read_as", None, _O, _I, _I)      # array, to memory, as kind
_f_write_as = _raw("write_as", None, _O, _I, _I)    # array, from memory, of kind
_f_fill_as = _raw("fill_as", None, _O, _I, _I)
_f_cast = _raw("cast", _O, _O, _I)
_f_two = _raw("two", _O, _I, _O, _O, _I)            # op, a, b, into a
_f_one = _raw("one", _O, _I, _O)
_f_item = _raw("item", _O, _O)
_f_scalar_of = _raw("scalar_of", _O, _O)
_f_assign = _raw("assign", _I, _O, _O)
_f_ufunc = _raw("ufunc", _O, _I, _I, _O, _O)        # code, operands, the Python function, name
_f_function = _raw("function", _O, _I, _O)
_f_native = _raw("native", _O, _I, _O)              # a function CPython calls directly: which, and the Python function that does the rest
_f_draw_method = _raw("draw_method", _O, _I, _O, _O, _O)      # the same for a method of numpy.random: which, the class, its name, the method before
_tensor_type, _node_type, _tensor_functions = _raw("tensor_type", _O), _raw("node_type", _O), _raw("tensor_functions", _O)        # what party.torch's tensor is made from
_networks = _raw("networks", _O)                    # the fused operations party.torch calls: a tuple of functions
_f_reduce = _raw("reduce", _O, _I, _O, _I, _I, _I)   # op, array, which dimensions, keep them, kind to work in
_f_argreduce = _raw("argreduce", _O, _I, _O, _I)
_f_take_flat = _raw("take_flat", _O, _O, _O)
_f_put_flat = _raw("put_flat", _I, _O, _O, _O)
_f_trues = _raw("trues", _O, _O)
_f_add_flat = _raw("add_flat", _I, _O, _O, _O)
_f_products = _raw("products", _I, _O, _O, _O)
_f_flags = _raw("flags_of", _I, _O)
_f_close = _raw("set_readonly", None, _O, _I)
_f_fp_mask = _raw("fp_mask", _I, _I)
_f_fp_open = _raw("fp_open", None)
_f_over = _raw("over_memory", _O, _I, _I, _O, _I)       # address, bytes, what holds the memory, read-only
_f_fp_noted = _raw("fp_noted", _O, _I)

_TWO = {1: "add", 2: "subtract", 3: "multiply", 4: "divide", 5: "floor_divide", 6: "remainder", 7: "power", 8: "maximum",
        9: "minimum", 10: "equal", 11: "not_equal", 12: "less", 13: "less_equal", 14: "greater", 15: "greater_equal",
        16: "logical_and", 17: "logical_or", 18: "logical_xor", 19: "arctan2", 20: "hypot", 21: "bitwise_and",
        22: "bitwise_or", 23: "bitwise_xor", 24: "left_shift", 25: "right_shift", 26: "fmax", 27: "fmin", 28: "copysign",
        29: "fmod", 31: "nextafter"}
_ONE = {1: "negative", 2: "absolute", 3: "sqrt", 4: "exp", 5: "log", 6: "log2", 7: "log10", 8: "sin", 9: "cos", 10: "tan",
        11: "arcsin", 12: "arccos", 13: "arctan", 14: "sinh", 15: "cosh", 16: "tanh", 17: "floor", 18: "ceil", 19: "trunc",
        20: "rint", 21: "sign", 22: "square", 23: "reciprocal", 24: "logical_not", 25: "isnan", 26: "isinf", 27: "isfinite",
        28: "expm1", 29: "log1p", 30: "cbrt", 31: "positive", 32: "invert", 33: "conjugate", 34: "exp2", 35: "arcsinh",
        36: "arccosh", 37: "arctanh", 38: "signbit"}


def _is_number(x):
    return type(x) in (_b.int, _b.float, _b.bool, complex)


def _operand(x):
    """x as something the loops take: an array, a scalar or a Python number."""
    return x if type(x) in _EXACT or _is_number(x) else _plain(x) if isinstance(x, _OURS) else asarray(x)


# ---- what the processor notes: np.errstate ------------------------------------------------------

import contextvars as _contextvars

_ERR_USUAL = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
_err_state = _contextvars.ContextVar("party.numpy.errstate", default=(_ERR_USUAL, None, 8192))
_NOTED = ((2, 1, "divide", "divide by zero"), (4, 2, "over", "overflow"), (8, 4, "under", "underflow"), (1, 8, "invalid", "invalid value"))


_TORCH = __name__.rpartition(".")[0] + ".torch"


def _op_name(op):
    if op >= 500:
        return "scalar " + _ONE[op - 500]
    if op >= 400:
        return "scalar " + _TWO[op - 400]
    return {300: "cast", 301: "reduce", 302: "accumulate", 303: "matmul", 304: "dot"}.get(op) or (_ONE[op - 100] if op >= 100 else _TWO[op])


def _say_noted(bits, op):
    """Tells what the processor noted in a loop the way np.seterr asked for; party.torch, which does not warn, is not told."""
    frame, level = _sys._getframe(1), 2
    while frame is not None and frame.f_globals.get("__name__", "").startswith(__name__):
        frame, level = frame.f_back, level + 1
    if frame is not None and frame.f_globals.get("__name__", "").startswith(_TORCH):
        return
    how, call, _ = _err_state.get()
    for bit, theirs, key, text in _NOTED:
        if bits & bit and how[key] != "ignore":
            name, way = op if isinstance(op, str) else _op_name(op), how[key]
            message = f"{text} encountered in {name}"
            if way == "warn":
                _warnings.warn(message, RuntimeWarning, stacklevel=level)
            elif way == "raise":
                raise FloatingPointError(message)
            elif way == "print":
                print(f"Warning: {message}")
            elif call is None:
                raise NameError(f"{'python callback' if way == 'call' else 'log'} specified for {text} (in  {name}) but no function found.")
            elif way == "call":
                call(text, _b.sum(t for b, t, _, _ in _NOTED if bits & b))
            else:
                call.write(f"Warning: {message}\n")


def geterr():
    """How each kind of floating-point error is dealt with."""
    return dict(_err_state.get()[0])


def _err_with(how, all, divide, over, under, invalid):
    """The settings `how` with these changed."""
    new = dict(how)
    for key, way in (("divide", divide), ("over", over), ("under", under), ("invalid", invalid)):
        way = all if way is None else way
        if way is not None:
            if way not in ("ignore", "warn", "raise", "call", "print", "log"):
                raise ValueError(f"invalid error mode {way!r}" if isinstance(way, str) else f"unhashable or invalid error mode {way!r}")
            new[key] = way
    if new["under"] != "ignore":            # from now on underflow is looked at
        _f_fp_mask(15)
    return new


def seterr(all=None, divide=None, over=None, under=None, invalid=None):
    """Says how floating-point errors are dealt with: ignore, warn, raise, call, print or log. Gives what held before."""
    how, call, size = _err_state.get()
    _err_state.set((_err_with(how, all, divide, over, under, invalid), call, size))
    return dict(how)


def _err_call(call):
    if call is not None and not callable(call) and not callable(getattr(call, "write", None)):
        raise ValueError("Only callable can be used as callback")
    return call


def seterrcall(func):
    """The function that "call" calls, or the object that "log" writes to. Gives the one before."""
    how, call, size = _err_state.get()
    _err_state.set((how, _err_call(func), size))
    return call


def geterrcall():
    """The function that "call" calls."""
    return _err_state.get()[1]


def setbufsize(size):
    """Nothing here is buffered; the number is kept."""
    how, call, old = _err_state.get()
    if size < 0:
        raise ValueError("buffer size must be non-negative")
    if size % 16:
        raise ValueError(f"buffer size, {size}, is not a multiple of 16")
    _err_state.set((how, call, size))
    return old


def getbufsize():
    """The number given to setbufsize."""
    return _err_state.get()[2]


class errstate:
    """A block, or a function, in which floating-point errors are dealt with in another way."""
    __slots__ = ("_call", "_ways", "_token")

    def __init__(self, *, call=_NoValue, all=None, divide=None, over=None, under=None, invalid=None):
        self._call, self._ways, self._token = call, (all, divide, over, under, invalid), None

    def _new(self):
        how, call, size = _err_state.get()
        return _err_with(how, *self._ways), call if self._call is _NoValue else _err_call(self._call), size

    def __enter__(self):
        if self._token is not None:
            raise TypeError("Cannot enter `np.errstate` twice.")
        self._token = _err_state.set(self._new())

    def __exit__(self, *exc_info):
        _err_state.reset(self._token)

    def __call__(self, func):
        @_functools.wraps(func)
        def inside(*args, **kwargs):
            token = _err_state.set(self._new())
            try:
                return func(*args, **kwargs)
            finally:
                _err_state.reset(token)
        return inside


# ---- other types' own versions: __array_ufunc__, __array_function__, __array_wrap__ -----------------

def _own_versions(things, method):
    """Those among the arguments whose type has its own `method`, the most derived types first."""
    found = []
    for x in things:
        tp = type(x)
        if tp in _EXACT or tp in _KNOWN or _b.any(type(y) is tp for y in found):
            continue
        own = getattr(tp, method, _b)
        if own is _b or own is getattr(ndarray, method, None) or own is getattr(generic, method, None):
            continue
        at = next((i for i, y in enumerate(found) if issubclass(tp, type(y))), len(found))
        found.insert(at, x)
    return found


def _ufunc_elsewhere(uf, method, inputs, kwargs):
    """What an argument's own __array_ufunc__ makes of a call; NotImplemented when none has one."""
    outs = kwargs.get("out")
    outs = outs if isinstance(outs, tuple) else () if outs is None else (outs,)
    found = _own_versions([*inputs, *outs], "__array_ufunc__")
    if not found:
        return NotImplemented
    for x in found:
        if type(x).__array_ufunc__ is None:
            raise TypeError(f"operand '{type(x).__name__}' does not support ufuncs (__array_ufunc__=None)")
    given = {k: v for k, v in kwargs.items() if not (k == "out" and not _b.any(o is not None for o in outs))}
    if "out" in given:
        given["out"] = outs
    for x in found:
        result = type(x).__array_ufunc__(x, uf, method, *inputs, **given)
        if result is not NotImplemented:
            return result
    names = ", ".join(repr(type(x).__name__) for x in [*inputs, *outs])
    shown = ", ".join([*map(repr, inputs), *(f"{k}={v!r}" for k, v in given.items())])
    raise TypeError(f"operand type(s) all returned NotImplemented from __array_ufunc__({uf!r}, {method!r}, {shown}): {names}")


def _finalized(cls, a, parent):
    """The array a as an instance of a derived class, made from `parent`."""
    made = _n_adopt(cls, a)
    finish = getattr(cls, "__array_finalize__", None)
    if finish is not None:
        made.__array_finalize__(parent)
    return made


def _wrapped_as(inputs, result, context=None):
    """A result in the class that the argument with the highest __array_priority__ wants for it."""
    best, rank = None, None
    for x in inputs:
        if isinstance(x, generic) or type(x) in _EXACT or type(x) in _KNOWN or not hasattr(type(x), "__array_wrap__"):
            continue
        priority = getattr(x, "__array_priority__", 0.0)
        if best is None or priority > rank:
            best, rank = x, priority
    if best is None:
        return result
    scalar = not isinstance(result, ndarray)
    return best.__array_wrap__(asarray(result), context, scalar)


def _dispatch(function, /, *args, **kwargs):
    """A function of the module called with something that may have its own version of it."""
    things = []
    for x in [*args, *kwargs.values()]:
        things += x if type(x) in (list, tuple) else [x]
    found = _own_versions(things, "__array_function__")
    if not found:
        return function._implementation(*args, **kwargs)
    types = []
    for x in things:
        if hasattr(type(x), "__array_function__") and type(x) not in types:
            types.append(type(x))
    for x in found:
        if type(x).__array_function__ is None:
            break
        result = type(x).__array_function__(x, function, tuple(types), args, kwargs)
        if result is not NotImplemented:
            return result
    raise TypeError(f"no implementation found for 'numpy.{function.__name__}' on types that implement __array_function__: {[type(x) for x in found]}")


def _as_derived(self, name, *args, **kwargs):
    """A method of an instance of a class derived from ndarray: done as an array's, and the result made one of the class."""
    plain = _n_bare(self)
    if name == "view" and (args or kwargs):
        kind = kwargs.pop("type", args[1] if len(args) > 1 else args[0] if args and isinstance(args[0], type) and issubclass(args[0], ndarray) else None)
        if kind is not None:
            if not (isinstance(kind, type) and issubclass(kind, ndarray)):
                raise TypeError("Type must be a sub-type of ndarray type")
            args = args[:1] if args and args[0] is not kind else ()
            result = _Methods.view(plain, *args, **kwargs)
            return result if kind is ndarray else _finalized(kind, result, self)
    result = _how(plain, name)(plain, *args, **kwargs)
    if result is plain:
        return self
    if name in _REDUCTIONS:
        out = kwargs.get("out")
        return result if result is out and out is not None else self.__array_wrap__(asarray(result), None, not isinstance(result, ndarray))
    if type(result) is ndarray and name in _SAME_CLASS:
        return _finalized(type(self), result, self)
    return result


_REDUCTIONS = {"sum", "prod", "min", "max", "mean", "std", "var", "any", "all", "cumsum", "cumprod", "ptp", "clip", "round", "conj", "conjugate", "trace"}
_SAME_CLASS = {"copy", "astype", "view", "reshape", "ravel", "flatten", "transpose", "swapaxes", "squeeze", "diagonal", "take", "repeat", "__copy__", "__deepcopy__",
               "_getitem", "compress", "choose", "byteswap", "argsort", "argpartition"}


def _signs_apart(op, a, b):
    """A comparison of whole numbers with a sign and uint64 ones, which no loop's kind of number holds both of."""
    if a.dtype.kind == "i":
        return _signs_apart({10: 10, 11: 11, 12: 14, 13: 15, 14: 12, 15: 13}[op], b, a)
    below = b < 0                   # a, without a sign, is above every one of these
    beside = _f_two(op, a, b.astype(_D[_U8]), 0)
    return beside | below if op in (11, 14, 15) else beside & ~below


def _shared_order(operands):
    """The dimensions, outermost first, as the steps in memory of all the operands order them, when that is not the order
    they have: a result's numbers then lie so too. None otherwise."""
    tables = [x for x in operands if isinstance(x, ndarray) and x.ndim > 1]
    nd = _b.max((x.ndim for x in tables), default=0)
    tables = [x for x in tables if x.ndim == nd]
    if not tables or _f_in_order(tables[0]):
        return None
    order = _outermost_first(tables[0])
    if order == list(range(nd)) or _b.any(_outermost_first(x) != order for x in tables[1:]):
        return None
    return order


def _in_shared_order(work, operands):
    """What `work` makes of operands, with the numbers of the results in the order in memory that the operands have."""
    order = _shared_order(operands)
    if order is None:
        return work(*operands)
    nd, back = len(order), sorted(range(len(order)), key=order.__getitem__)
    turned = [x.reshape((1,) * (nd - x.ndim) + x.shape).transpose(order) if isinstance(x, ndarray) and x.ndim else x for x in operands]
    made = work(*turned)
    return tuple(r.transpose(back) for r in made) if isinstance(made, tuple) else made.transpose(back)


def _wide_do(operands, name, into=False):
    """A ufunc on operands at least one of which has a dtype of _wide.py's."""
    weak = [i for i, x in enumerate(operands) if not isinstance(x, _OURS)]
    if into and name == "multiply" and operands[0].dtype.kind in "SU":
        return _wide.text_repeated(*operands)
    result = _in_shared_order(lambda *xs: _wide.ufunc(name, xs, weak), [asarray(x) for x in operands])
    if not into:
        return result
    to = operands[0]
    if not can_cast(result.dtype, to.dtype, "same_kind"):
        raise _UFuncTypeError(f"Cannot cast ufunc '{name}' output from {result.dtype!r} to {to.dtype!r} with casting rule 'same_kind'")
    to[...] = result
    return to


def _do2(op, a, b, into=False):
    """a op b by the native loops; what they do not have is NumPy's, when it is installed."""
    if isinstance(a, _OURS) and a.dtype._t == 14 or isinstance(b, _OURS) and b.dtype._t == 14:
        return _wide_do((a, b), _TWO[op], into)
    if op == 31 and result_type(a, b)._t < _F4:
        return _lib.nextafter(a, b)
    if 10 <= op <= 15 and isinstance(a, _OURS) and isinstance(b, _OURS) and (a.dtype._t == _U8 and b.dtype.kind == "i" or b.dtype._t == _U8 and a.dtype.kind == "i"):
        return _signs_apart(op, a, b)
    try:
        return _f_two(op, a, b, 1 if into else 0)
    except _NoLoop:
        if _real is None:
            raise
    name = _TWO[op]
    out = _fallback(name, lambda real: getattr(_real, name)(*real), a, b)
    if into:
        a[...] = out
        return a
    return out


def _do1(op, a):
    if a.dtype._t == 14:
        return _wide_do((a,), _ONE[op])
    name = _ONE[op]
    try:
        return _f_one(op, a)
    except _NoLoop:
        if a.dtype.kind == "c" and name in _ufuncs.OF_COMPLEX:
            return _in_shared_order(_ufuncs.OF_COMPLEX[name], [a])
        if name == "reciprocal" and a.dtype.kind in "biu":
            return _ufuncs._whole_reciprocal(a)
        if _real is None:
            raise
    return _fallback(name, lambda real: getattr(_real, name)(*real), a)


def _defers(a, b):
    """Whether an operator leaves a and b to b's own: b says so with __array_ufunc__ = None, or by
    standing above arrays with __array_priority__."""
    if not isinstance(a, _OURS) or isinstance(b, _OURS) or type(b) in _KNOWN:
        return False
    if isinstance(a, ndarray) and issubclass(type(b), type(a)):
        return False
    asked = getattr(type(b), "__array_ufunc__", _b)
    if asked is not _b:
        return asked is None
    mine, theirs = (getattr(x, "__array_priority__", None) for x in (a, b))
    try:
        return _b.float(-1000000.0 if theirs is None else theirs) > (_b.float(mine) if isinstance(a, ndarray) else -1000000.0)
    except (TypeError, ValueError):
        return False


def _as_plain(a):
    """An array, or one of a derived class, as a plain array on the same memory."""
    if not isinstance(a, ndarray):
        raise AttributeError(f"a '{type(a).__name__}' has no memory to look at")
    return a if type(a) is ndarray else _n_bare(a)


def _become(a, other):
    """a takes over the memory, shape and dtype of another array; scalars stay what they are."""
    if not isinstance(a, ndarray):
        raise AttributeError(f"a '{type(a).__name__}' cannot be changed")
    _n_become(a, other)


def _reduced_as(a, name, want, axis, out, **more):
    """A reduction that works in a dtype of _wide.py's."""
    a = asarray(a)
    if want.byteorder == ">" and not name.startswith("cum"):
        raise TypeError("The `dtype` and `signature` arguments to ufuncs only select the general DType and not details such as the byte order or time unit. You "
                        "can avoid this error by using the scalar types `np.float64` or the dtype string notation.")
    if want._twin is not None and want.char not in "gG":                # another order of bytes: the answer has this machine's
        return getattr(a, name)(axis, want._twin, out, **more)
    return getattr(_wide.Methods, name)(a.astype(want), axis, None, out, **more)


def _over(axis, nd):
    """The dimensions a reduction goes over, from 0; an error for one that is not there or is given twice."""
    if axis is None or not nd and type(axis) in (_b.int, tuple) and axis in (0, -1, ()):
        return list(range(nd))
    axes = []
    for ax in (axis if isinstance(axis, tuple) else (axis,)):
        at = ax.__index__() if hasattr(ax, "__index__") else _operator.index(ax)
        if not -nd <= at < nd:
            raise AxisError(at, nd)
        if at % nd in axes:
            raise ValueError("duplicate value in 'axis'")
        axes.append(at % nd)
    return axes


def _native(a):
    """An array whose numbers are in this machine's byte order."""
    a = asarray(a)
    return _wide.to_native(a) if a.dtype._t == 14 and a.dtype.byteorder == ">" and a.dtype._twin is not None else a


def _where_of(where, dims):
    """where= of a reduction over the shape of what is reduced."""
    if where.ndim > len(dims):
        raise ValueError("input operand has more dimensions than allowed by the axis remapping")
    if broadcast_shapes(where.shape, dims) != dims:
        raise ValueError(f"non-broadcastable operand with shape {dims} doesn't match the broadcast shape {broadcast_shapes(where.shape, dims)}")
    return _stretch(where, dims)


def _reduced(name, result, out):
    """The result of a reduction, put in `out` when there is one, whose shape must be the result's."""
    if out is None:
        return result
    if isinstance(out, tuple) and len(out) == 1:
        [out] = out
    if not isinstance(out, ndarray):
        raise TypeError("output must be an array" if name.startswith("arg") else "return arrays must be of ArrayType")
    dims = shape(result)
    if name in ("argmin", "argmax"):
        if out.shape != dims:
            raise ValueError(f"output array does not match result of np.{name}.")
        if out.dtype.kind not in "iu" or out.itemsize != 8:
            raise TypeError(f"Cannot cast array data from dtype('int64') to {out.dtype!r} according to the rule 'safe'")
    elif out.ndim != len(dims):
        raise ValueError(f"output parameter for reduction operation {name} has the wrong number of dimensions: Found {out.ndim} but expected {len(dims)}")
    elif out.shape != dims:
        raise ValueError(f"output parameter for reduction operation {name} has a non-reduction dimension not equal to the input one.")
    elif out.dtype._t == 14 or asarray(result).dtype._t == 14:
        have = asarray(result).dtype
        if (have.kind in "mM" or out.dtype.kind in "mM") and not can_cast(have, out.dtype, "same_kind"):
            raise _UFuncTypeError(f"Cannot cast ufunc '{name}' output from {have!r} to {out.dtype!r} with casting rule 'same_kind'")
    out[...] = result
    return out


def _complex_extreme(op, a, axes, keepdims):
    """The smallest or largest complex number (op 3 or 4) along dimensions, or where it is (8, 9): by the real half, then the
    other, one that is not a number before all others."""
    least = op in (3, 8)
    rest = [d for d in range(a.ndim) if d not in axes]
    rows = a.transpose(rest + list(axes)).reshape([_math.prod(a.shape[d] for d in rest), -1]).tolist() if a.ndim else [[a.item()]]
    at = []
    for row in rows:
        best = next((i for i, z in enumerate(row) if z != z), None)
        if best is None:
            key = lambda i: (row[i].real, row[i].imag)
            best = _b.min(range(len(row)), key=key) if least else _b.max(range(len(row)), key=lambda i: (*key(i), -i))
        at.append(best)
    out = array(at, dtype=int64) if op >= 8 else array([row[i] for row, i in zip(rows, at)], dtype=a.dtype)
    out = out.reshape([1 if d in axes else n for d, n in enumerate(a.shape) if keepdims or d not in axes])
    return out if out.shape else out[()]


def _sort_options(kind, order, stable):
    if kind is not None and stable is not None:
        raise ValueError("`kind` and keyword parameters can't be provided at the same time. Use only one of them.")
    if kind is not None and str(kind)[:1].lower() not in ("q", "h", "m", "s"):
        raise ValueError(f"sort kind must be one of 'quick', 'heap', or 'stable' (got {kind!r})")
    if order is not None:
        raise ValueError("Cannot specify order when the array has no fields.")


def _argsorted(a, axis, down):
    """Where the numbers of a go in order along a dimension, from the largest down if `down`; equal ones stay in their order,
    and what is not a number comes last."""
    line = a.swapaxes(axis, -1)
    rows = line.reshape(-1, line.shape[-1]).tolist() if line.size else []
    if a.dtype.kind == "c":
        def key(z):
            gone = (z.real != z.real) + 2 * (z.imag != z.imag) if (z != z) else 0
            return (z != z, gone == 3, gone == 1, *((0 if x != x else -x if down else x) for x in (z.real, z.imag)))
    else:
        def key(x):
            return (x != x, 0 if x != x else -x if down else x)
    places = [sorted(range(len(row)), key=lambda i: key(row[i])) for row in rows]
    out = array(places, dtype=int64) if places else zeros(line.shape, int64)
    return _n_ordered(out.reshape(line.shape).swapaxes(axis, -1))


_KNOWN = {_b.int, _b.float, _b.bool, complex, list, tuple, str, bytes, type(None)}


def _slow(op, a, b, into):
    """An operator the native type did not do itself: one operand is not an array or a number,
    or there is no loop for the kinds of number, or it is a power or a matrix product."""
    if op == 30:
        if not into and (_defers(a, b) or _defers(b, a)):
            return NotImplemented
        if into:
            return _multiply_into(a, b)
        return matmul(a, b)
    if op >= 100:
        return _do1(op - 100, a) if type(a) in _EXACT else _UFUNCS[_ONE[op - 100]](a)
    if not into and (_defers(a, b) or _defers(b, a)):
        return NotImplemented
    for x in (a, b):                    # something with its own __array_ufunc__, such as a column of pandas, says what comes of it
        if not isinstance(x, _OURS) and type(x) not in _KNOWN and getattr(type(x), "__array_ufunc__", None) is not None:
            return _UFUNCS[_TWO[op]](a, b, **({"out": (a,)} if into else {}))
    if op == 3 and (type(b) in (list, tuple, str, bytes) and isinstance(a, generic) or type(a) in (list, tuple, str, bytes) and isinstance(b, generic)):
        row, times = (b, a) if isinstance(a, generic) else (a, b)
        if times.dtype.kind not in "iub":
            raise TypeError(f"can't multiply sequence by non-int of type '{type(times).__name__}'")
        return row * _b.int(times)
    if 10 <= op <= 15 and isinstance(a, generic) and isinstance(b, ndarray) and type(b) is not ndarray:         # a derived class compares first
        return getattr(b, {10: "__eq__", 11: "__ne__", 12: "__gt__", 13: "__ge__", 14: "__lt__", 15: "__le__"}[op])(asarray(a))
    if type(a) not in _EXACT and isinstance(a, _OURS) or type(b) not in _EXACT and isinstance(b, _OURS):
        try:
            return _UFUNCS[_TWO[op]](a, b, **({"out": (a,)} if into else {}))
        except _UFuncTypeError:
            if op not in (10, 11) or into:
                raise
            return _wrapped_as((a, b), _alike(op, *(_operand(x) for x in (a, b))), (_UFUNCS[_TWO[op]], (a, b), 0))
    a, b = _operand(a), _operand(b)
    if op == 7 and not into and isinstance(a, ndarray) and a.dtype.kind in "fc" and (_is_number(b) or isinstance(b, generic)):
        # a power NumPy does not raise to: it squares, takes the root or the reciprocal
        if b == 2:
            return _do1(22, a)
        if b == 0.5:
            return _do1(3, a)
        if b == -1 and not isinstance(b, _b.bool):
            return _do1(23, a)
    if op in (10, 11) and (isinstance(a, _OURS) and a.dtype._t == 14 or isinstance(b, _OURS) and b.dtype._t == 14):
        return _alike(op, a, b)
    return _do2(op, a, b, into)


def _alike(op, a, b):
    """== and !=, which are false and true everywhere for kinds of element that cannot be compared."""
    try:
        return _do2(op, a, b)
    except _UFuncTypeError:
        if _b.any(isinstance(x, _OURS) and x.dtype.kind == "V" for x in (a, b)):
            raise
        dims = broadcast_shapes(shape(a), shape(b))
        return _made(dims, op == 11, _D[_B1])[() if not dims else Ellipsis]


def _slow_method(name, self, *args, **kwargs):
    if type(self) not in _EXACT and isinstance(self, ndarray):
        return _as_derived(self, name, *args, **kwargs)
    return _how(self, name)(self, *args, **kwargs)


def _how(a, name):
    """The method of this name for the kind of elements that a has."""
    return getattr(_wide.Methods if a.dtype._t == 14 and name in vars(_wide.Methods) else _Methods, name)


def _slow_item(self, index):
    if type(self) not in _EXACT and isinstance(self, ndarray):
        result = _n_bare(self)[index]
        return _finalized(type(self), result, self) if isinstance(result, ndarray) else result
    return _Methods._getitem(self, index)


def _slow_set(self, index, value):
    _Methods._setitem(self, index, value)


def _ndarray_new(cls, shape, dtype=float, buffer=None, offset=0, strides=None, order=None):
    """np.ndarray(shape, ...): a new array, or a window on a buffer's memory."""
    dt, dims = _dtype(dtype), _dims(shape)
    steps = None if strides is None else _dims(strides)
    if steps is not None and len(steps) != len(dims):
        raise ValueError("strides, if given, must be the same length as shape")
    if _b.any(n < 0 for n in dims):
        raise ValueError("negative dimensions are not allowed")
    turned = order == "F"
    if steps is None:
        steps = _natural(dims[::-1], dt.itemsize)[::-1] if turned else _natural(dims, dt.itemsize)
    if buffer is None:
        reach = dt.itemsize + _b.sum((n - 1) * _b.abs(s) for n, s in zip(dims, steps)) if _math.prod(dims) else 0
        if strides is not None and reach > _math.prod(dims) * dt.itemsize:
            raise ValueError("strides is incompatible with shape of requested array and size of buffer")
        out = _new(dims, dt) if not turned or len(dims) < 2 else _new(dims[::-1], dt).T
        if strides is not None:
            out = out._window(0, dims, steps)
    else:
        offset = _operator.index(offset)
        memory = _over_memory(buffer)
        reach = dt.itemsize + _b.sum((n - 1) * s for n, s in zip(dims, steps) if s > 0) if _math.prod(dims) else 0
        if offset < 0 or offset + reach > memory.size:
            raise TypeError("buffer is too small for requested array") if strides is None else ValueError("strides is incompatible with shape of requested array and size of buffer")
        if _math.prod(dims) and offset + _b.sum((n - 1) * s for n, s in zip(dims, steps) if s < 0) < 0:
            raise ValueError("strides is incompatible with shape of requested array and size of buffer")
        out = memory._window(offset, dims, steps, dt)
    return out if cls is ndarray else _finalized(cls, out, None)


class _Holder(_ct.Structure):
    """A Py_buffer: somebody else's memory, held while an array looks at it."""
    _fields_ = [("buf", _ct.c_void_p), ("obj", _ct.c_void_p), ("len", _ct.c_ssize_t), ("itemsize", _ct.c_ssize_t), ("readonly", _ct.c_int), ("ndim", _ct.c_int),
                ("format", _ct.c_char_p), ("shape", _ct.POINTER(_ct.c_ssize_t)), ("strides", _ct.c_void_p), ("suboffsets", _ct.c_void_p), ("internal", _ct.c_void_p)]


class _Memory:
    """What an array that looks at somebody else's memory keeps: the buffer, given back when the last array goes."""

    def __init__(self, thing, asked=56):
        """`asked`: what the buffer is to tell, in CPython's bits: 56 one block in row order, 28 a format and steps."""
        self.held, self.thing = _Holder(), thing
        self.readonly = False
        try:
            _ct.pythonapi.PyObject_GetBuffer(_ct.py_object(thing), _ct.byref(self.held), 1 | asked)
        except (BufferError, ValueError, TypeError):
            _ct.pythonapi.PyObject_GetBuffer(_ct.py_object(thing), _ct.byref(self.held), asked)
            self.readonly = True

    def __del__(self):
        if self.held.obj is not None:
            _ct.pythonapi.PyBuffer_Release(_ct.byref(self.held))


_ct.pythonapi.PyObject_GetBuffer.argtypes = [_ct.py_object, _ct.c_void_p, _ct.c_int]
_ct.pythonapi.PyBuffer_Release.argtypes = [_ct.c_void_p]
_ct.pythonapi.PyBuffer_Release.restype = None


def _over_memory(thing):
    """The bytes of anything that shows its memory, as an array of uint8 on that very memory."""
    memory = _Memory(thing)
    size = memory.held.len
    return _f_over(memory.held.buf or 0, size, memory, 1 if memory.readonly else 0)


def _slow_new(tp, value=0, *more, **kwargs):
    """numpy.float32(3) and the like: a scalar, or an array when given one. np.ndarray(...): an array."""
    if issubclass(tp, ndarray):
        return _ndarray_new(tp, *((value,) if "shape" not in kwargs else ()), *more, **kwargs)
    if tp not in _EXACT:
        base = next(t for t in tp.__mro__ if t in _EXACT)
        return _n_adopt(tp, base(value))
    dt = dtype._specs[tp]
    if dt.kind == "c" and (more or kwargs):
        value = complex(value if "real" not in kwargs else kwargs["real"], *(more or (kwargs.get("imag", 0),)))
    if dt._t == _B1 and not isinstance(value, (ndarray, list, tuple)):
        return _TRUTHS[1 if value else 0]
    if isinstance(value, (str, bytes)):
        value = complex(value) if dt.kind == "c" else _b.float(value) if dt.kind == "f" else _b.int(value)
    out = array(value, dtype=dt)
    return out if out.shape else _scalar_of(out)


def _error(code, a, b, op):
    """Raises what NumPy raises for an operation the native loops turned down."""
    if code == 6:
        place = _b.int(b.reshape(-1)[op])
        raise IndexError(f"index {place} is out of bounds for axis 0 with size {a.size}")
    if op >= 200:
        raise _NoLoop(f"party.numpy has no loop for this reduction on {a.dtype.name}")
    name = _ONE.get(op - 100, "?") if op >= 100 else _TWO.get(op, "?")
    if code == 1:
        raise ValueError(f"operands could not be broadcast together with shapes {shape(a)} {shape(b)} ")
    if code == 3:
        raise TypeError(f"Cannot cast ufunc '{name}' output to dtype('{a.dtype.name}') with casting rule 'same_kind'")
    if code == 4:
        raise OverflowError(f"Python integer {a} out of bounds for {_T[op]}")
    if code == 5:
        other = a if not isinstance(a, _OURS) else b
        raise TypeError(f"unsupported operand type(s) for {name}: '{type(other).__name__}'")
    kinds = [x.dtype for x in (a, b) if isinstance(x, _OURS)]
    if kinds and _b.all(k.kind == "b" for k in kinds):
        if name == "subtract":
            raise TypeError("numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the `^` operator, or the logical_xor function instead.")
        if name == "negative":
            raise TypeError("The numpy boolean negative, the `-` operator, is not supported, use the `~` operator or the logical_not function instead.")
    wrong = (name in ("bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift", "invert") and (_b.any(k.kind in "fc" for k in kinds) or {k.name for k in kinds} >= {"int64", "uint64"} or _b.any(isinstance(x, (_b.float, complex)) for x in (a, b)))) \
        or (name in ("floor_divide", "remainder", "fmod", "arctan2", "hypot", "copysign", "nextafter", "floor", "ceil", "trunc", "signbit", "cbrt") and _b.any(k.kind == "c" for k in kinds)) \
        or (name in ("positive", "sign") and kinds and kinds[0].kind == "b")
    if wrong:
        raise TypeError(f"ufunc '{name}' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''")
    raise _NoLoop(f"party.numpy has no loop for `{name}` on {', '.join(k.name for k in kinds)}")


ndarray = _raw("setup", _O, *([_O] * 7))(_slow, _slow_method, _slow_item, _slow_set, _slow_new, _error, tuple(_D))
_n_new, _n_window, _n_reshape, _n_transpose, _n_basic, _n_cast, _n_ordered, _n_matmul, _n_sort, _n_argsort, _n_find, _n_running, _n_iota, _n_adopt, _n_bare, _n_function, _n_objects, _n_put_objects, _n_become = _raw("builders", _O)()     # these CPython calls directly
_S = [_raw("scalar_type", _O, _I)(t) for t in range(14)]
bool_, int8, uint8, int16, uint16, int32, uint32, int64, uint64, float16, float32, float64, complex64, complex128 = _S
generic, number, integer, signedinteger, unsignedinteger, inexact, floating, complexfloating = (_raw("abstract_type", _O, _I)(i) for i in range(8))
ufunc = _raw("ufunc_type", _O)()
for _d, _tp in zip(_D, _S):
    _d.type = _tp
    dtype._specs[_tp] = _d
dtype._specs.update({"Zf": _D[_C8], "Zd": _D[_C16]})
double, single, half, intp, uintp, int_, uint, long, ulong, longlong, ulonglong = float64, float32, float16, int64, uint64, int64, uint64, int64, uint64, int64, uint64
byte, ubyte, short, ushort, intc, uintc, cdouble, csingle = int8, uint8, int16, uint16, int32, uint32, complex128, complex64
_OURS = (ndarray, generic)
_EXACT = {ndarray, *_S}             # the types themselves, not one that somebody derived from them
_raw("fp_setup", None, _O, _O)(_say_noted, _dispatch)


def _nested(flat, shape, at=0):
    if not shape:
        return flat[at], at + 1
    out = []
    for _ in range(shape[0]):
        part, at = _nested(flat, shape[1:], at)
        out.append(part)
    return out, at


def _float_text(x, t):
    """The shortest digits that say the float x of kind t and no other."""
    if t == _F8 or x != x or x in (inf, -inf):
        return repr(x)
    code = "f" if t == _F4 else "e"
    for digits in range(1, 18):
        text = f"{x:.{digits}g}"
        try:
            if _struct.unpack(code, _struct.pack(code, _b.float(text)))[0] == x:
                return repr(_b.float(text))
        except OverflowError:       # the shorter digits round to more than the kind can hold
            pass
    return repr(x)


class _Flags:
    """a.flags."""
    _SHORT = {"C": "c_contiguous", "CONTIGUOUS": "c_contiguous", "F": "f_contiguous", "FORTRAN": "f_contiguous", "W": "writeable", "A": "aligned", "O": "owndata",
              "X": "writebackifcopy", "B": "behaved", "CA": "carray", "FA": "farray"}

    def __init__(self, a):
        self._a = a if isinstance(a, ndarray) else None
        a = a if type(a) in _EXACT else _plain(a)
        self.c_contiguous = _b.bool(_f_in_order(a)) or not a.size
        self.f_contiguous = _b.bool(_f_in_order(a.T)) or not a.size if a.ndim > 1 else self.c_contiguous
        self.contiguous, self.fortran, self.fnc = self.c_contiguous, self.f_contiguous, self.f_contiguous and not self.c_contiguous
        self.forc = self.f_contiguous or self.c_contiguous
        self.owndata, self.writebackifcopy = not isinstance(a, ndarray) or a.base is None, False
        self.num = (self.c_contiguous + 2 * self.f_contiguous + 4 * self.owndata + 256 * self.aligned + 1024 * self.writeable)

    @property
    def aligned(self):
        a = self._a
        return a is None or not a.size or _f_address(a) % a.dtype.alignment == 0 and _b.all(s % a.dtype.alignment == 0 for s, n in zip(a.strides, a.shape) if n > 1)

    @aligned.setter
    def aligned(self, value):
        if value and not self.aligned:
            raise ValueError("cannot set aligned flag of mis-aligned array to True")

    @property
    def writeable(self):
        return self._a is not None and not _f_flags(self._a) & 2

    @writeable.setter
    def writeable(self, value):
        self._a.setflags(write=value)

    behaved = property(lambda self: self.aligned and self.writeable)
    carray = property(lambda self: self.behaved and self.c_contiguous)
    farray = property(lambda self: self.behaved and self.fnc)

    def __eq__(self, other):
        return isinstance(other, _Flags) and self.num == other.num

    def __setitem__(self, name, value):
        found = self._SHORT.get(name, name.lower())
        if found not in ("writeable", "aligned", "writebackifcopy"):
            raise KeyError("Unknown flag")
        setattr(self, found, value)

    def __getitem__(self, name):
        if not isinstance(name, str) or name.lower() == name:
            raise KeyError("Unknown flag")
        found = {"FNC": "fnc", "FORC": "forc", "BEHAVED": "behaved", "CARRAY": "carray", "FARRAY": "farray"}.get(name) or self._SHORT.get(name, name.lower())
        try:
            return getattr(self, found)
        except AttributeError:
            raise KeyError("Unknown flag") from None

    def __repr__(self):
        return "\n".join(f"  {n} : {getattr(self, n.lower())}" for n in ("C_CONTIGUOUS", "F_CONTIGUOUS", "OWNDATA", "WRITEABLE", "ALIGNED", "WRITEBACKIFCOPY"))


def _must_fit(value, shape):
    """Raises the error of an assignment whose value does not spread over the place, when the place is empty and nothing
    else would notice."""
    have = asarray(value).shape
    while len(have) > len(shape) and have[0] == 1:
        have = have[1:]
    if len(have) > len(shape) or _b.any(n != 1 and n != m for n, m in zip(have[::-1], shape[::-1])):
        raise ValueError(f"could not broadcast input array from shape {asarray(value).shape} into shape {tuple(shape)}")


def _is_truth(p):
    """Whether a part of an index is a single true or false."""
    return isinstance(p, (_b.bool, bool_)) or isinstance(p, ndarray) and not p.shape and p.dtype.kind == "b"


class _Methods:
    """What an ndarray and a scalar can do that is written in Python. The types themselves are
    made by _front.py, which does the commonest things without any Python; these are put on them
    below."""
    __array_priority__ = 0.0

    def __array_finalize__(self, obj, /):
        """Called for a new instance of a derived class with the array it was made from; nothing to do for these."""

    def __array_wrap__(self, array, context=None, return_scalar=False, /):
        """A result made one of this array's class."""
        if not isinstance(array, ndarray):
            raise TypeError("can only be called with ndarray object")
        if type(self) in _EXACT:
            return array[()] if return_scalar and not array.shape else array
        return _finalized(type(self), array, self)

    def __array__(self, dtype=None, /, *, copy=None):
        """The array as a plain one."""
        return array(self, dtype, copy=copy)

    @property
    def __array_struct__(self):
        """The same as __array_interface__ for programs in C: a capsule with a structure that says where the memory is."""
        return _more.struct_of(self if isinstance(self, ndarray) else asarray(self))

    def __sizeof__(self):
        return 96 + 16 * self.ndim + (self.nbytes if not isinstance(self, ndarray) or self._base is None else 0)

    def __array_ufunc__(self, ufunc, method, /, *inputs, **kwargs):
        """A ufunc called with arrays: done, unless an argument has its own way."""
        outs = kwargs.get("out", ())
        if _own_versions([*inputs, *(outs if isinstance(outs, tuple) else (outs,))], "__array_ufunc__"):
            return NotImplemented
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __array_function__(self, func, types, args, kwargs, /):
        """A function of the module called with arrays: done, unless there are types it does not know."""
        if not _b.all(issubclass(t, ndarray) for t in types):
            return NotImplemented
        return func._implementation(*args, **kwargs)

    @property
    def __array_interface__(self):
        """Where the memory is and what is in it."""
        return {"data": (_f_address(self), _b.bool(_f_flags(self) & 2)), "strides": None if _f_in_order(self) else self.strides,
                "descr": self.dtype.descr, "typestr": self.dtype.str, "shape": self.shape, "version": 3}

    _h = property(lambda self: self)        # what the engine is given for an array: see _Engine

    # ---- what it is ----------------------------------------------------------
    @property
    def flat(self):
        """The elements one after the other; can be indexed and assigned to."""
        return _more.flatiter(self)

    @flat.setter
    def flat(self, value):
        self.flat[...] = value

    _steps = property(lambda self: self.strides)
    real = property(lambda self: real(self), lambda self, value: real(self).__setitem__(Ellipsis, value))
    imag = property(lambda self: imag(self), lambda self, value: self._set_imag(value))
    data = property(lambda self: memoryview(self))

    @property
    def base(self):
        """What the memory belongs to when it is not the array's own."""
        base = self._base
        return base.thing if type(base) in (_Memory, _Shared) else base


    def _set_imag(self, value):
        if self.dtype.kind != "c":
            raise TypeError("array does not have imaginary part to set")
        imag(self)[...] = value

    def item(self, *index):
        if index:
            index = index[0] if len(index) == 1 else index
            if isinstance(index, tuple):
                if len(index) != self.ndim:
                    raise ValueError("incorrect number of indices for array")
                return self[index].item()
            at = index.__index__()
            if not -self.size <= at < self.size:
                raise IndexError(f"index {at} is out of bounds for size {self.size}")
            return self[unravel_index(at % self.size, self.shape)].item() if self.ndim != 1 else self[at].item()
        if self.size != 1:
            raise ValueError("can only convert an array of size 1 to a Python scalar")
        return _f_item(self)

    def tolist(self):
        if self.dtype.kind == "c":
            return _nested(_numbers(self), self.shape)[0]
        return memoryview(self).tolist()

    def tobytes(self, order="C"):
        order = _laid_as_asked(order) if order != "C" else order
        if order == "F" or order != "C" and _turned(self, "A"):
            return self.T.tobytes()
        if not self.size:
            return b""
        held = self if _f_in_order(self) else _f_cast(self, self.dtype._t)      # kept until its memory is read
        return _ct.string_at(_f_address(held), self.nbytes)

    def __complex__(self):
        if self.shape:
            raise TypeError("only 0-dimensional arrays can be converted to Python scalars")
        return complex(self.item())

    def __divmod__(self, other):
        return NotImplemented if _defers(self, other) else divmod(self, other)

    def __rdivmod__(self, other):
        return NotImplemented if _defers(self, other) else divmod(other, self)

    def __iter__(self):
        if not self.shape:
            raise TypeError("iteration over a 0-d array")
        return (self[i] for i in range(self.shape[0]))

    def __contains__(self, value):
        return _b.bool((self == value).any())

    def __repr__(self):
        return array_repr(self)

    @_reprlib.recursive_repr("...")                 # an array of objects may contain itself
    def __str__(self):
        return array_str(self) if self.shape else str(_as_plain(self)[()])

    def __format__(self, spec):
        if self.shape:
            if spec:
                raise TypeError("unsupported format string passed to numpy.ndarray.__format__")
            return str(self)
        return format(self[()], spec)

    @property
    def mT(self):
        if self.ndim < 2:
            raise ValueError("matrix transpose with ndim < 2 is undefined")
        return self.swapaxes(-1, -2)

    @property
    def flags(self):
        return _Flags(self)

    def setflags(self, write=None, align=None, uic=None):
        """Says whether the array may be written to."""
        if align is not None:
            self.flags.aligned = align
        if uic:
            raise ValueError("cannot set WRITEBACKIFCOPY flag to True")
        if write is not None:
            if write and _f_flags(self) & 2:
                owner = _as_plain(self)
                while isinstance(owner.base, ndarray):
                    owner = owner.base
                root = owner._base
                if owner is not self and self.base is not None and _f_flags(owner) & 2 or type(root) in (_Memory, _Shared) and root.readonly:
                    raise ValueError("cannot set WRITEABLE flag to True of this array")
            _f_close(self, 0 if write else 1)

    @property
    def device(self):
        return "cpu"

    def to_device(self, device, stream=None):
        if device != "cpu":
            raise ValueError(f'Unsupported device: {device}.')
        return self

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return self.copy("K")

    def __reduce__(self):
        return (_more.reconstruct, (type(self), (0,), b"b"), _more.state(self))

    def __reduce_ex__(self, protocol):
        if protocol >= 5 and not self.dtype.hasobject and type(self) is ndarray and self.dtype.kind not in "mM" and (self.flags.c_contiguous or self.flags.f_contiguous):
            turned = self.flags.fnc
            return (_more.from_pickled_buffer, (_pickle.PickleBuffer(self.T if turned else self), self.dtype, self.shape, "F" if turned else "C"))
        return self.__reduce__()

    # ---- views, copies, shapes -------------------------------------------------
    def _window(self, off, shape, steps, dt=None):
        """Another window on the same memory: `off` bytes after this one's first number, with steps in bytes."""
        dt = self.dtype if dt is None else dt
        shape, steps = (x if type(x) in (list, tuple) else tuple(x) for x in (shape, steps))
        if _math.prod(shape) == 0:
            return _n_new(shape, dt._t) if dt._t != 14 else _n_new(shape, 14, dt.itemsize, dt, False)
        return _n_window(self, off, shape, steps, dt._t) if dt._t != 14 else _n_window(self, off, shape, steps, 14, dt.itemsize, dt, dt.kind == "O")

    def copy(self, order="C"):
        order = _laid_as_asked(order) if order != "C" else order
        if order != "C" and self.ndim > 1 and _turned(self, order):
            return _f_cast(self.T, self.dtype._t).T
        out = _f_cast(self, self.dtype._t)
        return out if isinstance(self, ndarray) else _scalar_of(out)

    def _set_shape(self, value):
        """a.shape = value, for a itself: only where the same memory can be seen so."""
        plain = _as_plain(self)
        fresh = plain.reshape(value)
        if not _f_same_block(fresh, plain) and self.size:
            raise AttributeError("Incompatible shape for in-place modification. Use `.reshape()` to make a copy with the desired shape.")
        _become(self, fresh if self.size else plain._window(0, fresh.shape, fresh.strides))

    def _set_strides(self, value):
        """a.strides = value."""
        _warnings.warn("Setting the strides on a NumPy array has been deprecated in NumPy 2.4.\nAs an alternative, you can create a new view using "
                       "np.lib.stride_tricks.as_strided.", DeprecationWarning, stacklevel=2)
        steps = _dims(value)
        if len(steps) != self.ndim:
            raise ValueError(f"strides must be same length as shape ({self.ndim})")
        plain = _as_plain(self)
        if self.size:
            low = _b.sum((n - 1) * s for n, s in zip(self.shape, steps) if s < 0)
            high = _b.sum((n - 1) * s for n, s in zip(self.shape, steps) if s > 0) + self.itemsize
            owner = plain
            while isinstance(owner.base, ndarray):
                owner = owner.base
            start = _f_address(plain) - _f_address(owner)
            if start + low < 0 or start + high > owner.nbytes:
                raise ValueError("strides is not compatible with available memory")
        _become(self, plain._window(0, self.shape, steps))

    def _set_dtype(self, dtype):
        """a.dtype = dtype."""
        plain = _as_plain(self)
        dt = _dtype(dtype)
        if dt.hasobject != self.dtype.hasobject:
            raise TypeError("Cannot change data-type for array of references." if self.dtype.hasobject else "Cannot change data-type for object array.")
        _become(self, plain._read_as(dt))

    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        dt = _dtype(dtype)
        order = _laid_as_asked(order) if order != "K" else order
        if casting != "unsafe" and not can_cast(self.dtype, dt, casting):
            raise TypeError(f"Cannot cast array data from {self.dtype!r} to {dt!r} according to the rule '{casting}'")
        if dt._t == 14:
            out = _wide.Methods.astype(asarray(self), dt, order, casting, subok, copy)
            return out if isinstance(self, ndarray) else _scalar_of(out)
        if not copy and dt is self.dtype and (order == "K" or _laid(self, order)):
            return self
        if order != "C" and self.ndim > 1 and _turned(self, order):
            return _f_cast(self.T, dt._t).T
        out = _f_cast(self, dt._t)
        return out if isinstance(self, ndarray) else _scalar_of(out)

    def view(self, dtype=_NoValue, type=_NoValue):
        """The same memory, its bytes read as another dtype, or as an array of another class."""
        if type is _NoValue and isinstance(dtype, _b.type) and (issubclass(dtype, ndarray) or hasattr(dtype, "_baseclass")):
            dtype, type = _NoValue, dtype
        out = self._window(0, self.shape, self.strides) if dtype is _NoValue else self._read_as(_dtype(dtype))
        if type is _NoValue or type is ndarray:
            return out if isinstance(self, ndarray) else _scalar_of(out)
        if not issubclass(type, ndarray):
            if not hasattr(type, "_baseclass"):
                raise TypeError("Type must be a sub-type of ndarray type")
            return type(out)
        return _finalized(type, out, self)

    def _read_as(self, dt):
        """A window on the same bytes as numbers of another dtype: the last dimension changes when its size does."""
        if dt.subdtype is not None:
            base, inner = dt.subdtype
            if self.itemsize == dt.itemsize:
                return _wide.unfolded(self._window(0, self.shape, self.strides, dt))
        have, want = self.itemsize, dt.itemsize
        if have == want:
            return self._window(0, self.shape, self.strides, dt)
        if not self.shape:
            raise ValueError("Changing the dtype of a 0d array is only supported if the itemsize is unchanged")
        dims, steps = list(self.shape), list(self.strides)
        if steps[-1] != have and dims[-1] != 1 and self.size:
            raise ValueError("To change to a dtype of a different size, the last axis must be contiguous")
        if want < have:
            if not want or have % want:
                raise ValueError("When changing to a smaller dtype, its size must be a divisor of the size of original dtype")
            dims[-1] *= have // want
        else:
            if dims[-1] * have % want:
                raise ValueError("When changing to a larger dtype, its size must be a divisor of the total size in bytes of the last axis of the array.")
            dims[-1] = dims[-1] * have // want
        steps[-1] = want
        return self._window(0, dims, steps, dt)

    def reshape(self, *shape, order="C", copy=None):
        order = _laid_as_asked(order) if order != "C" else order
        if order == "K":
            raise ValueError("order 'K' is not permitted for reshaping")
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
        if order != "C" and self.ndim and (order == "F" or order == "A" and _turned(self, "A")):
            return self.T.reshape(shape[::-1], copy=copy).T
        steps = None if _f_in_order(self) or copy else _steps_for(self.shape, self.strides, shape)
        if steps is not None:
            return self._window(0, shape, steps)
        source = _n_ordered(self)
        if copy is not None and copy != (source is not self):
            if not copy:
                raise ValueError("Unable to avoid creating a copy while reshaping.")
            source = source.copy()
        return _n_reshape(source, shape)

    def ravel(self, order="C"):
        order = _laid_as_asked(order) if order != "C" else order
        if order != "C" and self.ndim > 1:
            if order == "K":
                source = self.transpose(_outermost_first(self)) if self.ndim > 1 else self
                return _n_ordered(source).reshape(-1)
            return self.reshape(-1, order=order)
        return self.reshape(-1)

    def flatten(self, order="C"):
        out = self.ravel(order)
        return out.copy() if _f_same_block(out, self) else out

    def transpose(self, *axes):
        if len(axes) == 1 and not isinstance(axes[0], _b.int):
            axes = tuple(axes[0]) if axes[0] is not None else ()
        if axes and len(axes) != self.ndim:
            raise ValueError("axes don't match array")
        order = [_axes(a, self.ndim)[0] for a in axes] if axes else list(range(self.ndim))[::-1]
        if len(set(order)) != self.ndim:
            raise ValueError("repeated axis in transpose")
        steps = self.strides
        return self._window(0, [self.shape[a] for a in order], [steps[a] for a in order])

    def swapaxes(self, axis1, axis2, /):
        order = list(range(self.ndim))
        [first], [second] = _axes(axis1, self.ndim, "axis1"), _axes(axis2, self.ndim, "axis2")
        order[first], order[second] = order[second], order[first]
        return self.transpose(order)

    def squeeze(self, axis=None):
        axes = None if axis is None else set(_axes(axis, self.ndim)) if self.ndim else set()
        if axes is not None and _b.any(self.shape[a] != 1 for a in axes):
            raise ValueError("cannot select an axis to squeeze out which has size not equal to one")
        steps = self.strides
        keep = [i for i, d in enumerate(self.shape) if not (d == 1 and (axes is None or i in axes))]
        return self._window(0, [self.shape[i] for i in keep], [steps[i] for i in keep])

    def _getitem(self, index):
        """a[index], for what the native type left: no shape to index, an index that is an
        array or a list, one that is wrong."""
        if self.dtype._t == 14 and _wide.names_a_field(self, index):
            return _wide.field(self, index)
        if type(index) is tuple and _b.any(type(p) is tuple for p in index):            # rows of places
            index = tuple(array(p, dtype=None if p else int64) if type(p) is tuple else p for p in index)
        if isinstance(index, (_b.bool, bool_)):
            return self[None][slice(0, 1 if index else 0)].copy()
        if type(index) is tuple and _b.any(_is_truth(p) for p in index):
            window, places = self._truths_as_places(index)
            return window[places]
        if not self.shape:
            if type(index) is tuple and not index:
                return _scalar_of(self)
            parts = index if isinstance(index, tuple) else (index,)
            if _b.all(p is None or p is Ellipsis for p in parts):
                base = self if isinstance(self, ndarray) else _f_cast(self, self.dtype._t)
                out = base._window(0, [1] * _b.sum(p is None for p in parts), [0] * _b.sum(p is None for p in parts))
                return out if out.shape or Ellipsis in parts else _scalar_of(out)
            if isinstance(index, _OURS) and index.dtype.kind == "b" and not index.shape:
                return asarray(self).reshape(1)[:1 if index else 0]
            raise IndexError("too many indices for array: array is 0-dimensional, but 1 were indexed" if isinstance(self, ndarray) else "invalid index to scalar variable.")
        plan = self._plan(index)
        if plan[0] == "window":
            out = self._window(*plan[1:])
            return out if out.shape or type(index) is tuple and _b.any(p is Ellipsis for p in index) else _scalar_of(out)
        if plan[0] == "mask":
            mask = plan[1]
            _mask_fits(self, mask)
            return _rows(self.reshape([-1] + list(self.shape[mask.ndim:])), _f_trues(_ordered(mask)))
        if plan[0] == "rows":
            return self[_b.int(plan[1])] if not plan[1].shape else _rows(self, plan[1])
        out = _f_take_flat(_ordered(self).reshape(-1), _index_places(self.shape, index))
        return out if out.shape or not isinstance(out, ndarray) or _b.any(p is Ellipsis for p in index) else _scalar_of(out)

    __class_getitem__ = classmethod(_types.GenericAlias)                # np.ndarray[shape, dtype], for those who write types

    def _truths_as_places(self, index):
        """(window, index) that mean a[index] when some of its parts are a single true or false: each of those gets a
        dimension of length 1 of its own, and takes its place 0, or no place at all when it is false."""
        window, places = [], []
        for p in index:
            if _is_truth(p):
                window.append(None)
                places.append(zeros(1 if p else 0, int64))
                continue
            places.append(p)
            if p is Ellipsis:
                window.append(p)
            elif p is not None:
                taken = asarray(p) if isinstance(p, (list, ndarray)) else None
                window += [slice(None)] * (taken.ndim if taken is not None and taken.dtype.kind == "b" else 1)
        return self[tuple(window)], tuple(places)

    def _setitem(self, index, value):
        if self.dtype._t == 14:
            if _wide.names_a_field(self, index):
                _wide.field(self, index)[...] = value
                return
            if self.dtype.kind == "O" and _wide.put_whole(self, index, value):
                return
        if type(index) is tuple and _b.any(type(p) is tuple for p in index):
            index = tuple(array(p, dtype=None if p else int64) if type(p) is tuple else p for p in index)
        if _b.any(_is_truth(p) for p in (index if type(index) is tuple else (index,))):
            window, places = self._truths_as_places(index if type(index) is tuple else (index,))
            window[places] = value
            return
        if not self.shape:
            given = index if type(index) is tuple else (index,)
            if not _b.all(p is None or p is Ellipsis for p in given):
                raise IndexError(f"too many indices for array: array is 0-dimensional, but {len(given)} were indexed")
            plan = ("window", 0, [], [])
        else:
            plan = self._plan(index)
        if plan[0] == "window":
            target = self._window(*plan[1:])
            if not target.size:
                _must_fit(value, target.shape)
                return
            value = _to_be_put(value, target.dtype)
            if value.dtype._t == 14 or target.dtype._t == 14:
                _wide.assign(target, value)
                return
            if value.ndim > target.ndim and _b.all(n == 1 for n in value.shape[:value.ndim - target.ndim]):
                value = value.reshape(value.shape[value.ndim - target.ndim:])
            if _f_assign(target, value) != 0:
                raise ValueError(f"could not broadcast input array from shape {value.shape} into shape {target.shape}")
            return
        if isinstance(value, ndarray) and _f_same_block(value, self):
            value = value.copy()
        if plan[0] == "mask":
            mask = plan[1]
            _mask_fits(self, mask)
            target = self if _f_in_order(self) else _f_cast(self, self.dtype._t)
            _set_rows(target.reshape([-1] + list(self.shape[mask.ndim:])), _f_trues(_ordered(mask)), value, True)
        elif plan[0] == "rows":
            target = self if _f_in_order(self) else _f_cast(self, self.dtype._t)
            _set_rows(target, plan[1], value, False)
        else:
            target = self if _f_in_order(self) else _f_cast(self, self.dtype._t)
            places = _index_places(self.shape, index)
            if not places.size:
                _must_fit(value, places.shape)
                return
            _f_put_flat(target.reshape(-1), places, _for_places(value, places, self.dtype).reshape(-1))
        if target is not self:
            self[...] = target

    def _plan(self, index):
        """How an index is answered: a window on the same memory, a mask, rows picked by whole numbers, or not by this file."""
        if isinstance(index, ndarray) or (isinstance(index, list) and index):
            picks = index if isinstance(index, ndarray) else array(index)
            return ("mask", picks) if picks.dtype.kind == "b" else ("rows", picks) if picks.dtype.kind in "iu" else ("other",)
        parts = index if isinstance(index, tuple) else (index,)
        if _b.any(isinstance(p, (ndarray, list)) for p in parts):
            return ("other",)
        given = _b.sum(1 for p in parts if p is not None and p is not Ellipsis)
        if given > self.ndim:
            raise IndexError(f"too many indices for array: array is {self.ndim}-dimensional, but {given} were indexed")
        if parts.count(Ellipsis) > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        if Ellipsis in parts:
            at = parts.index(Ellipsis)
            parts = parts[:at] + (slice(None),) * (self.ndim - given) + parts[at + 1:]
        layout = self.strides
        off, dims, steps, dim = 0, [], [], 0
        for p in parts:
            if p is None:
                dims.append(1)
                steps.append(0)
                continue
            size, step = self.shape[dim], layout[dim]
            if isinstance(p, slice):
                start, stop, by = p.indices(size)
                count = _b.max(0, (stop - start + (by - 1 if by > 0 else by + 1)) // by)
                off += start * step
                dims.append(count)
                steps.append(step * by)
            else:
                try:
                    at = p.__index__()
                except (AttributeError, TypeError):
                    raise IndexError("only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices") from None
                if not -size <= at < size:
                    raise IndexError(f"index {at} is out of bounds for axis {dim} with size {size}")
                off += (at % size) * step
            dim += 1
        for d in range(dim, self.ndim):
            dims.append(self.shape[d])
            steps.append(layout[d])
        return ("window", off, dims, steps)

    def dot(self, b, out=None):
        """The matrix product as np.dot has it."""
        return globals()["dot"](self, b, out)

    def conj(self, out=None, /):
        """The complex conjugates; real numbers as they are."""
        return conjugate(self, out) if self.dtype.kind == "c" or out is not None else self

    conjugate = conj

    # ---- one number, or one for each row --------------------------------------
    def _reduce(self, op, axis, keepdims, want=None):
        """Sum (1), product (2), smallest (3), largest (4), any (6), all (7), where the smallest
        is (8) and the largest (9): over `axis`, one or several or all."""
        source = self if isinstance(self, ndarray) else asarray(self)
        axes = _over(axis, source.ndim)
        name = ("", "add", "multiply", "minimum", "maximum", "mean", "logical_or", "logical_and", "argmin", "argmax")[op]
        if op in (3, 4, 8, 9) and not _math.prod(source.shape[d] for d in axes) and (op < 8 or not source.size or axis is not None):
            raise ValueError(f"zero-size array to reduction operation {name} which has no identity" if op < 8
                             else f"attempt to get {name} of an empty sequence")
        try:
            if op >= 8:
                if axis is not None and isinstance(axis, tuple):
                    raise TypeError("'tuple' object cannot be interpreted as an integer")
                out = _f_argreduce(op, source, -1 if axis is None or not source.ndim else axes[0])
                if keepdims:
                    dims = [1 if d in axes else n for d, n in enumerate(source.shape)]
                    out = asarray(out).reshape(dims)
                return out
            return _f_reduce(op, source, _b.sum(1 << d for d in axes), 1 if keepdims else 0, -1 if want is None else want._t)
        except _NoLoop:
            if source.dtype.kind == "c":
                return _complex_extreme(op, source, axes, keepdims)
            raise

    def _total(self, op, axis, want, out, keepdims, initial, where):
        """A reduction with all that can be said about it: initial=, where= and out=."""
        name = {1: "add", 2: "multiply", 3: "minimum", 4: "maximum", 6: "logical_or", 7: "logical_and"}[op]
        start = None if initial is _NoValue else initial
        source = self if isinstance(self, ndarray) else asarray(self)
        if where is not True and where is not _NoValue:
            if op in (3, 4) and start is None:
                raise ValueError(f"reduction operation '{name}' does not have an identity, so to use a where mask one has to specify 'initial'")
            where = asarray(where)
            if where.dtype.kind != "b":
                raise TypeError(f"Cannot cast array data from {where.dtype!r} to dtype('bool') according to the rule 'safe'")
            neutral = asarray({1: 0, 2: 1, 6: False, 7: True}.get(op, start)).astype(source.dtype)
            source = _select(_where_of(where, source.shape), source, neutral)
        elif start is not None and op in (3, 4) and not source.size:
            axes = _over(axis, source.ndim)
            dims = [1 if d in axes else n for d, n in enumerate(source.shape) if keepdims or d not in axes]
            return _reduced(name, _made(dims, start, source.dtype)[() if not dims else Ellipsis], out)
        if op in (1, 2) and want is None and out is not None and not isinstance(out, tuple):
            want = out.dtype if can_cast(source.dtype, out.dtype, "same_kind") else None
        if op == 1 and want is not None and want._t == _B1:             # true or false added up is whether any is true
            op, want = 6, None
        result = source._reduce(op, axis, keepdims, want)
        if op == 1 and start is not None and result.dtype.kind in "fc" and start == 0 and _b.str(start)[:1] in "-(":
            # zeros with a sign, from a start that has one, stay so
            signed = (source == 0) & (signbit(source.real) if source.dtype.kind == "c" else signbit(source))
            result = _select(asarray(signed._reduce(7, axis, keepdims)), asarray(start).astype(result.dtype), asarray(result))[() if not result.shape else Ellipsis]
        elif start is not None:
            result = {1: add, 2: multiply, 3: minimum, 4: maximum, 6: logical_or, 7: logical_and}[op](result, asarray(start).astype(result.dtype)[()])
        return result if out is None else _reduced(name, result, out)

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, initial=_NoValue, where=True):
        want = None if dtype is None else _dtype(dtype)
        if want is not None and want._t == 14:
            return _reduced_as(self, "sum", want, axis, out, keepdims=keepdims, initial=initial, where=where)
        if out is None and initial is _NoValue and where is True:
            return self._reduce(1, axis, keepdims, want)
        return self._total(1, axis, want, out, keepdims, initial, where)

    def prod(self, axis=None, dtype=None, out=None, keepdims=False, initial=_NoValue, where=True):
        want = None if dtype is None else _dtype(dtype)
        if want is not None and want._t == 14:
            return _reduced_as(self, "prod", want, axis, out, keepdims=keepdims, initial=initial, where=where)
        return self._total(2, axis, want, out, keepdims, initial, where)

    def min(self, axis=None, out=None, keepdims=False, initial=_NoValue, where=True):
        return self._total(3, axis, None, out, keepdims, initial, where)

    def max(self, axis=None, out=None, keepdims=False, initial=_NoValue, where=True):
        return self._total(4, axis, None, out, keepdims, initial, where)

    def any(self, axis=None, out=None, keepdims=False, *, where=True):
        return self._total(6, axis, None, out, keepdims, _NoValue, where)

    def all(self, axis=None, out=None, keepdims=False, *, where=True):
        return self._total(7, axis, None, out, keepdims, _NoValue, where)

    def _counted(self, axis, where):
        """How many numbers each answer of a reduction is taken from."""
        if where is True or where is _NoValue:
            return self.size if axis is None else _math.prod(self.shape[d] for d in _axes(axis, self.ndim))
        return _where_of(asarray(where), self.shape).sum(axis=axis, keepdims=True)

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
        dt = self.dtype
        if dtype is not None and _dtype(dtype)._t == 14:
            return _reduced_as(self, "mean", _dtype(dtype), axis, out, keepdims=keepdims, where=where)
        want = _dtype(dtype) if dtype is not None else _D[_F8] if dt.kind in "iub" else _D[_F4] if dt.name == "float16" else None
        count = self._counted(axis, where)
        if where is True or where is _NoValue:
            if not count:
                _warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=2)
            total = self._reduce(1, axis, keepdims, want)
            result = total / int64(count)       # by a 64-bit count, as NumPy divides: complex64 sums are divided as complex128
        else:
            if not count.all():
                _warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=2)
            total = self._total(1, axis, want, None, keepdims, _NoValue, where)
            result = total / count.reshape(total.shape)
        if result.dtype is not total.dtype:
            result = result.astype(total.dtype)
        if dt.name == "float16" and dtype is None:
            result = result.astype(dt)
        return result if out is None else _reduced("add", result, out)

    def argmin(self, axis=None, out=None, *, keepdims=False):
        return _reduced("argmin", self._reduce(8, axis, keepdims), out)

    def argmax(self, axis=None, out=None, *, keepdims=False):
        return _reduced("argmax", self._reduce(9, axis, keepdims), out)

    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, mean=_NoValue, correction=_NoValue):
        if correction is not _NoValue:
            if ddof != 0:
                raise ValueError("ddof and correction can't be provided simultaneously.")
            ddof = correction
        source = self if isinstance(self, ndarray) else asarray(self)
        want = _dtype(dtype) if dtype is not None else _D[_F8] if source.dtype.kind in "iub" else None
        if want is not None and want._t == 14:
            return _reduced_as(source, "var", want, axis, out, ddof=ddof, keepdims=keepdims, where=where, mean=mean)
        count = source._counted(axis, where)
        if where is True and count <= ddof or where is not True and (count <= ddof).any():
            _warnings.warn("Degrees of freedom <= 0 for slice", RuntimeWarning, stacklevel=2)
        if mean is _NoValue:
            centre = source._total(1, axis, want, None, True, _NoValue, where)
            centre = (centre / (int64(count) if where is True else count)).astype(centre.dtype)
        else:
            centre = mean
        apart = source - centre
        if apart.dtype.kind == "c":
            halves = asarray(apart)
            halves = halves.reshape(halves.shape + (1,)).view(_D[_F8 if apart.dtype._t == _C16 else _F4])
            squares = (halves * halves).sum(axis=-1)
        else:
            squares = apart * apart
        total = asarray(squares)._total(1, axis, want if want is None or want.kind != "c" else None, None, keepdims, _NoValue, where)
        if where is True:
            result = total / int64(_b.max(count - ddof, 0)) if isinstance(ddof, _b.int) else total / _b.max(count - ddof, 0)
        else:
            result = total / maximum(count - ddof, 0).reshape(total.shape)
        kind = want if want is not None and want.kind == "c" else total.dtype
        if result.dtype is not kind:
            result = result.astype(kind)
        return result if out is None else _reduced("add", result, out)

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, mean=_NoValue, correction=_NoValue):
        result = _Methods.var(self, axis, dtype, None, ddof, keepdims, where=where, mean=mean, correction=correction)
        if dtype is not None and result.dtype.kind in "biu":
            raise _UFuncTypeError(f"Cannot cast ufunc 'sqrt' output from {sqrt(result).dtype!r} to {result.dtype!r} with casting rule 'same_kind'")
        result = sqrt(result)
        return result if out is None else _reduced("add", result, out)

    def cumsum(self, axis=None, dtype=None, out=None):
        return _running(0, self, axis, dtype, out)

    def cumprod(self, axis=None, dtype=None, out=None):
        return _running(1, self, axis, dtype, out)

    def clip(self, min=None, max=None, out=None, **how):
        """The elements brought between two limits."""
        if how or out is not None:
            if min is None and max is None:
                return positive(self, out=out, **how) if out is not None else self.copy()
            if min is None or max is None:
                return (minimum if min is None else maximum)(self, max if min is None else min, out, **how)
            return minimum(maximum(self, min), max, out, **how)
        result = self
        if min is not None:
            result = maximum(result, min)
        if max is not None:
            result = minimum(result, max)
        return _given(result if result is not self else self.copy(), None, out)

    def round(self, decimals=0, out=None):
        return _given(around(self, decimals), None, out)

    def sort(self, axis=-1, kind=None, order=None, *, stable=None, descending=None):
        if not self.ndim:
            raise AxisError(axis, 0)
        self[...] = _python_sort(self, axis, kind, order, stable=stable, descending=descending)

    def argsort(self, axis=-1, kind=None, order=None, *, stable=None, descending=None):
        _sort_options(kind, order, stable)
        a = asarray(self)
        if axis is None or not a.ndim:
            axis = 0 if axis is None else _axes(axis, 1)[0]
            a = a.reshape(-1)
        axis = _axes(axis, a.ndim)[0]
        if descending or a.dtype.kind == "c":
            return _argsorted(a, axis, _b.bool(descending))
        if axis == a.ndim - 1:
            return _n_argsort(a)
        return _n_ordered(_n_argsort(a.swapaxes(axis, -1)).swapaxes(axis, -1))

    def nonzero(self):
        return nonzero(self)

    def fill(self, value):
        self[...] = value

    def take(self, indices, axis=None, out=None, mode="raise"):
        return take(self, indices, axis, out, mode)

    def repeat(self, repeats, axis=None):
        return globals()["repeat"](self, repeats, axis)

    def diagonal(self, offset=0, axis1=0, axis2=1):
        """A window on the numbers a[..., i, i + offset, ...]."""
        if self.ndim < 2:
            raise ValueError("diag requires an array of at least two dimensions")
        [first], [second] = _axes(axis1, self.ndim, "axis1"), _axes(axis2, self.ndim, "axis2")
        if first == second:
            raise ValueError("axis1 and axis2 cannot be the same")
        offset, steps = offset.__index__(), self.strides
        rows, cols = self.shape[first], self.shape[second]
        count = _b.max(0, _b.min(rows, cols - offset) if offset >= 0 else _b.min(rows + offset, cols))
        start = offset * steps[second] if offset >= 0 else -offset * steps[first]
        others = [d for d in range(self.ndim) if d not in (first, second)]
        return self._window(start if count else 0, [self.shape[d] for d in others] + [count], [steps[d] for d in others] + [steps[first] + steps[second]])

    def trace(self, offset=0, axis1=0, axis2=1, dtype=None, out=None):
        return self.diagonal(offset, axis1, axis2).sum(-1, dtype, out)

    def searchsorted(self, v, side="left", sorter=None):
        return searchsorted(self, v, side, sorter)

    # ---- what _more.py and _lib.py do

    @property
    def ctypes(self):
        """The memory for ctypes."""
        return _more._Ctypes(_as_plain(self))

    def put(self, indices, values, mode="raise"):
        """Sets elements by their places in the flattened array."""
        globals()["put"](self, indices, values, mode)

    def choose(self, *choices, out=None, mode="raise"):
        """The elements of the choices with the numbers in this array."""
        if not choices:
            raise TypeError("choose() missing 1 required positional argument")
        return globals()["choose"](self, choices[0] if len(choices) == 1 else choices, out, mode)

    def compress(self, condition, axis=None, out=None):
        """The slices where the condition is true."""
        return globals()["compress"](condition, self, axis, out)

    def partition(self, kth, axis=-1, kind="introselect", order=None):
        """Sorts in place as far as the places kth ask for."""
        self[...] = globals()["partition"](self, kth, axis, kind, order)

    def argpartition(self, kth, axis=-1, kind="introselect", order=None):
        """The places of the elements as partition puts them."""
        return globals()["argpartition"](self, kth, axis, kind, order)

    def byteswap(self, inplace=False):
        """The same with the bytes of each number in the other order."""
        return _wide.Methods.byteswap(asarray(self), inplace) if isinstance(self, ndarray) else asarray(self).byteswap()[()]

    def getfield(self, dtype, offset=0):
        """A window on a part of each element's bytes."""
        return _wide.getfield(self, dtype, offset) if isinstance(self, ndarray) else _wide.getfield(asarray(self), dtype, offset)[()]

    def setfield(self, val, dtype, offset=0):
        """Sets a part of each element's bytes."""
        if self.dtype.hasobject:
            raise TypeError("Cannot get/set field of an object array")
        _wide.getfield(self, dtype, offset)[...] = val

    def resize(self, *new_shape, refcheck=True):
        """Takes another shape in place: cut off, or zeros at the end."""
        if not new_shape:
            return
        if len(new_shape) == 1 and (new_shape[0] is None or not hasattr(type(new_shape[0]), "__index__")):
            new_shape = new_shape[0]
            if new_shape is None:
                return
        dims = _dims(new_shape)
        if _b.any(n < 0 for n in dims):
            raise ValueError("negative dimensions not allowed")
        if dims != list(self.shape) and _math.prod(dims) * self.itemsize != self.nbytes and self.base is not None:
            raise ValueError("cannot resize this array: it does not own its data")
        fresh = zeros(dims, self.dtype)
        count = _b.min(fresh.size, self.size)
        fresh.reshape(-1)[:count] = asarray(self).reshape(-1)[:count]
        _become(self, fresh)

    def tofile(self, fid, sep="", format="%s"):
        """Writes the elements to a file, as bytes or as text."""
        _more.tofile(self, fid, sep, format)

    def dump(self, file):
        """Writes a pickle of the array to a file."""
        _more.dump(self, file)

    def dumps(self):
        """A pickle of the array."""
        return _pickle.dumps(self, protocol=2)

    def __setstate__(self, state):
        _more.set_state(self, state)

    def newbyteorder(self, *args, **kwargs):
        raise AttributeError("`newbyteorder` was removed from the ndarray class in NumPy 2.0. Use `arr.view(arr.dtype.newbyteorder(order))` instead.")

    def __array_namespace__(self, /, *, api_version=None):
        """The module with the functions for arrays."""
        if api_version is not None and api_version not in ("2021.12", "2022.12", "2023.12", "2024.12", "2025.12"):
            raise ValueError(f'Version "{api_version}" of the Array API Standard is not supported.')
        return _sys.modules[__name__]


class _Scalars:
    """What only a scalar does."""

    def __repr__(self):
        t = self.dtype._t
        if t == _B1:
            return "np.True_" if self else "np.False_"
        return f"np.{self.dtype.name}({str(self).strip('()')})"

    def __str__(self):
        k, value = self.dtype.kind, self.item()
        if k == "f":
            return _float_text(value, self.dtype._t)
        if k == "c":
            half = _F8 if self.dtype._t == _C16 else _F4
            re, im = _float_text(value.real, half), _float_text(value.imag, half)
            re, im = (x[:-2] if x.endswith(".0") else x for x in (re, im))
            return f"({re}{'' if im[0] == '-' else '+'}{im}j)" if value.real or _math.copysign(1, value.real) < 0 else f"{im}j"
        return str(value)

    def __format__(self, spec):
        return format(self.item(), spec)

    def __reduce__(self):
        return (_rebuild_scalar, (self.dtype.name, self.tobytes()))

    def __reduce_ex__(self, protocol):
        return self.__reduce__()

    def is_integer(self):
        """Whether the number has nothing after its point."""
        if self.dtype.kind not in "iuf":
            raise AttributeError(f"'{type(self).__name__}' object has no attribute 'is_integer'")
        return self.dtype.kind != "f" or self.item().is_integer()

    def as_integer_ratio(self):
        """The number as a fraction of whole numbers."""
        if self.dtype.kind != "f":
            raise AttributeError(f"'{type(self).__name__}' object has no attribute 'as_integer_ratio'")
        return self.item().as_integer_ratio()

    def bit_count(self):
        """How many bits are set in the number without its sign."""
        if self.dtype.kind not in "iu":
            raise AttributeError(f"'{type(self).__name__}' object has no attribute 'bit_count'")
        return self.item().bit_count()

    def __round__(self, digits=None):
        if self.dtype.kind == "c":
            raise TypeError(f"type {type(self).__module__}.{type(self).__name__} doesn't define __round__ method".replace("party.numpy._wide", "numpy").replace("party.numpy", "numpy"))
        return _b.round(self.item()) if digits is None else type(self)(self.round(digits))


def _rebuild(shape, name, raw):
    out = _new(shape, dtype(name))
    _ct.memmove(_f_address(out), raw, len(raw))
    return out


def _rebuild_scalar(name, raw):
    return _scalar_of(_rebuild((), name, raw))


class AxisError(ValueError, IndexError):
    """An axis that an array does not have."""

    def __init__(self, axis, ndim=None, msg_prefix=None):
        if ndim is None and msg_prefix is None:
            self._text, self.axis, self.ndim = axis, None, None
        else:
            self._text, self.axis, self.ndim = None, axis, ndim
            self._prefix = msg_prefix
        super().__init__(str(self))

    def __str__(self):
        if self._text is not None:
            return str(self._text)
        text = f"axis {self.axis} is out of bounds for array of dimension {self.ndim}"
        return f"{self._prefix}: {text}" if self._prefix else text


class _Exceptions:
    """numpy.exceptions."""
    AxisError = AxisError

    class ComplexWarning(RuntimeWarning):
        pass

    class RankWarning(RuntimeWarning):
        pass

    class VisibleDeprecationWarning(UserWarning):
        pass

    class DTypePromotionError(TypeError):
        pass

    class TooHardError(RuntimeError):
        pass


exceptions = _Exceptions()


def _dtype(spec):
    return dtype(spec)


def _scalar_of(a):
    """The scalar with the one element of an array."""
    return _f_scalar_of(a) if a.dtype._t != 14 else _wide.scalar(a)


def _plain(x):
    """An instance of a class derived from the array type or a scalar's as that itself; a scalar of _wide.py's as an array."""
    return _n_bare(x) if isinstance(x, (ndarray, *_S)) else x.__array__()


def _ordered(a, dt=None):
    """a with its numbers one after the other in memory, as dtype dt: a itself when it is so already."""
    return _n_ordered(a) if dt is None or dt is a.dtype else _n_cast(a, dt._t)


def _mask_fits(a, mask):
    for d, n in enumerate(mask.shape):
        if d >= a.ndim:
            raise IndexError(f"too many indices for array: array is {a.ndim}-dimensional, but {mask.ndim} were indexed")
        if n != a.shape[d]:
            raise IndexError(f"boolean index did not match indexed array along axis {d}; size of axis is {a.shape[d]} but size of corresponding boolean axis is {n}")


def _places(a, picks):
    """Where in a's memory (a in order, as one row of numbers) the rows picked along its first
    dimension start: 64-bit places for each number of each picked row."""
    if picks.dtype.kind not in "iu":
        raise IndexError("arrays used as indices must be of integer (or boolean) type")
    idx = _ordered(picks, _D[_I8])
    if a.ndim == 1:
        return idx
    rows, row = a.shape[0], _math.prod(a.shape[1:])
    low, high = (idx.min(), idx.max()) if idx.size else (0, 0)
    if low < -rows or high >= rows:
        raise IndexError(f"index {_b.int(high if high >= rows else low)} is out of bounds for axis 0 with size {rows}")
    idx = idx + (idx < 0) * rows
    return (idx.reshape(idx.shape + (1,)) * row + arange(row)).reshape(-1)


def _index_places(dims, index):
    """Where the numbers of a[index] are, for an index with several arrays in it: their places in
    a's numbers in row order, as an array of the result's shape. `dims` is a's shape."""
    parts = []
    for p in index if isinstance(index, tuple) else (index,):
        if isinstance(p, (list, tuple, ndarray)):
            p = p if isinstance(p, ndarray) else asarray(p)
            if not p.size and p.dtype.kind == "f":
                p = p.astype(int64)
            if p.dtype.kind not in "iub":
                raise IndexError("arrays used as indices must be of integer (or boolean) type")
        elif isinstance(p, (_b.bool, bool_)):
            p = asarray(p)
        parts.append(p)
    takes = lambda p: 0 if p is None or p is Ellipsis else p.ndim if isinstance(p, ndarray) and p.dtype.kind == "b" else 1
    given = _b.sum(takes(p) for p in parts)
    if given > len(dims):
        raise IndexError(f"too many indices for array: array is {len(dims)}-dimensional, but {given} were indexed")
    dots = [i for i, p in enumerate(parts) if p is Ellipsis]
    if len(dots) > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    at = dots[0] if dots else len(parts)
    parts[at:at + 1] = [slice(None)] * (len(dims) - given)
    steps = _natural(dims, 1)
    plain, arrays, where_, dim = [], [], [], 0      # plain: (length, places) of the dimensions that are not picked by arrays
    for p in parts:
        if p is None:
            plain.append((1, None))
        elif isinstance(p, slice):
            start, stop, by = p.indices(dims[dim])
            picks = range(start, stop, by)
            plain.append((len(picks), arange(start, stop, by) * steps[dim]))
            dim += 1
        else:
            if isinstance(p, ndarray) and p.dtype.kind == "b":
                for d, n in enumerate(p.shape):
                    if n != dims[dim + d]:
                        raise IndexError(f"boolean index did not match indexed array along axis {dim + d}; size of axis is {dims[dim + d]} but size of corresponding boolean axis is {n}")
                found = nonzero(p) if p.ndim else (zeros(1 if p else 0, int64),)
            else:
                try:
                    found = (p if isinstance(p, ndarray) else asarray(p.__index__()),)
                except (AttributeError, TypeError):
                    raise IndexError("only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices") from None
            for k, f in enumerate(found):
                f = _f_cast(f, _I8)
                if not (isinstance(p, ndarray) and p.dtype.kind == "b"):
                    n = dims[dim + k]
                    if f.size and (f.min() < -n or f.max() >= n):
                        worst = f.min() if f.min() < -n else f.max()
                        raise IndexError(f"index {_b.int(worst)} is out of bounds for axis {dim + k} with size {n}")
                    f = f + (f < 0) * n
                    f = f * steps[dim + k]
                elif p.ndim:
                    f = f * steps[dim + k]
                arrays.append(f)
            where_.append(len(plain))
            dim += takes(p)
    try:
        picked = arrays[0]
        for f in arrays[1:]:
            picked = picked + f
    except ValueError:
        raise IndexError("shape mismatch: indexing arrays could not be broadcast together with shapes " + " ".join(str(f.shape) for f in arrays)) from None
    picked = asarray(picked)
    front = where_[0] if where_[0] == where_[-1] else 0        # arrays with other dimensions between them: theirs come first
    shape = [n for n, _ in plain[:front]] + list(picked.shape) + [n for n, _ in plain[front:]]
    out = zeros(shape, int64) + picked.reshape(picked.shape + (1,) * (len(plain) - front))
    for i, (n, places) in enumerate(plain):
        if places is not None:
            after = len(plain) - i - 1 + (picked.ndim if i < front else 0)
            out = out + places.reshape((n,) + (1,) * after)
    return asarray(out)


def _to_be_put(value, dt):
    """A value that is to be written into elements of dtype dt, as an array or a scalar."""
    if not isinstance(value, _OURS):
        value = asarray(value) if dt._t != 14 else _wide.made_from(value, dt)
    elif dt.char == "c" and isinstance(value, (str, bytes)):
        value = _wide.made_from(value, dt)          # a text is a row of letters
    elif type(value) not in _EXACT:
        value = _plain(value)
    if dt._t != 14 and value.dtype.kind == "c" and dt.kind == "b":
        value = value != 0
    if dt._t != 14 and value.dtype.kind == "c" and dt.kind != "c":
        _warnings.warn("Casting complex values to real discards the imaginary part", exceptions.ComplexWarning, stacklevel=4)
        value = real(value)
    return value


def _recast(a, dt):
    """A copy of a as dtype dt."""
    return _f_cast(a, dt._t) if dt._t != 14 and a.dtype._t != 14 else _wide.cast(asarray(a), dt)


def _spread(to, value):
    """value into every place of the new array `to`; False when their shapes do not go together."""
    if to.dtype._t != 14 and value.dtype._t != 14:
        return _f_assign(to, value) == 0
    try:
        _wide.assign(to, asarray(value))
    except ValueError as e:
        if "broadcast" in str(e):
            return False
        raise
    return True


def _for_places(value, places, dt):
    """A value to be put at places: as dtype dt, one number or one for each place."""
    value = _to_be_put(value, dt)
    if value.size == 1:
        return _recast(value, dt).reshape(())
    spread = _new(places.shape, dt)
    if spread.size and not _spread(spread, value):
        raise ValueError(f"shape mismatch: value array of shape {value.shape} could not be broadcast to indexing result of shape {places.shape}")
    return spread


def _rows(a, picks):
    """a[picks]: the rows of a, along its first dimension, at the places in the whole-number array picks."""
    a = _ordered(a)
    out = _f_take_flat(a.reshape(-1), _places(a, picks))
    return out if a.ndim == 1 else out.reshape(picks.shape + a.shape[1:])


def _set_rows(a, picks, value, counted):
    """a[picks] = value, for a in order. `counted`: the picks came from a mask, so several values must be one for each."""
    places = _places(a, picks)
    want = picks.shape + a.shape[1:]
    value = _to_be_put(value, a.dtype)
    if value.size == 1:
        value = _recast(value, a.dtype).reshape(())
    elif value.shape != want or value.dtype is not a.dtype:
        if counted and value.ndim and value.size != 1 and value.shape[0] != picks.shape[0]:
            raise ValueError(f"NumPy boolean array indexing assignment cannot assign {value.shape[0]} input values to the {picks.shape[0]} output values where the mask is true")
        spread = _new(want, a.dtype)
        if spread.size and not _spread(spread, value):
            raise ValueError(f"shape mismatch: value array of shape {value.shape} could not be broadcast to indexing result of shape {want}")
        value = spread
    _f_put_flat(a.reshape(-1), places, _ordered(value).reshape(-1))


def _steps_for(old, steps, new):
    """The steps with which the same memory has another shape, or None when it cannot be seen so."""
    if 0 in old:
        return None
    old, steps = zip(*[(n, s) for n, s in zip(old, steps) if n != 1]) if _math.prod(old) > 1 else ((), ())
    out, i, j = [], 0, 0
    while i < len(old) or j < len(new):
        if i >= len(old):               # only dimensions of one are left
            out += [out[-1] if out else 1] * (len(new) - j)
            break
        have, want, i_end, j_end = old[i], new[j], i + 1, j + 1
        while have != want:             # the dimensions on both sides that hold as many elements
            if want < have:
                want *= new[j_end]
                j_end += 1
            else:
                have *= old[i_end]
                i_end += 1
        if _b.any(steps[k] != old[k + 1] * steps[k + 1] for k in range(i, i_end - 1)):
            return None
        part = [steps[i_end - 1]] * (j_end - j)
        for k in range(j_end - j - 2, -1, -1):
            part[k] = part[k + 1] * new[j + k + 1]
        out += part
        i, j = i_end, j_end
    return out


def _laid(a, order):
    """Whether a's numbers lie in memory the way `order` asks."""
    return _b.bool(_f_in_order(a)) if order == "C" else _b.bool(_f_in_order(a.T)) if order == "F" else True


def _turned(a, order):
    """Whether a copy of a in this order has its columns one after the other: always for F, for A and K when a's own lie so."""
    if order == "F":
        return True
    if order not in ("A", "K"):
        if order in ("C", None):
            return False
        raise ValueError(f"order must be one of 'C', 'F', 'A', or 'K' (got {order!r})")
    return _b.bool(_f_in_order(a.T)) and not _f_in_order(a)


def _outermost_first(a):
    """a's dimensions from the one with the largest steps in memory to the one with the smallest."""
    steps = a.strides
    return sorted(range(a.ndim), key=lambda d: -_b.abs(steps[d]))


def _natural(shape, item):
    """The steps, in bytes, of numbers that lie one after the other."""
    steps = [item] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        steps[i] = steps[i + 1] * shape[i + 1]
    return steps


def _adds_as(dt):
    """The dtype sums and products of numbers of dtype dt come as."""
    return _D[_I8] if dt.kind == "b" or (dt.kind == "i" and dt.itemsize < 8) else _D[_U8] if dt.kind == "u" and dt.itemsize < 8 else dt


def _running(op, a, axis, dtype, out):
    """cumsum (op 0) and cumprod (1)."""
    a = asarray(a)
    if axis is None or not a.ndim:
        axis = 0 if axis is None else _axes(axis, 1)[0]
        a = a.reshape(-1)
    axis = _axes(axis, a.ndim)[0]
    order = _shared_order((a,)) if out is None else None
    if order is not None:
        return _in_shared_order(lambda x: _running(op, x, order.index(axis), dtype, None), (a,))
    if dtype is not None and _dtype(dtype)._t == 14:
        return _reduced_as(a, "cumprod" if op else "cumsum", _dtype(dtype), axis, out)
    if dtype is not None and _dtype(dtype)._t == _B1:
        return (logical_and if op else logical_or).accumulate(a.astype(_D[_B1]), axis, out=out)
    result = _n_running(op, a, axis, (_adds_as(a.dtype) if dtype is None else _dtype(dtype))._t)
    if out is None:
        return result
    if out.shape != result.shape:
        raise ValueError("provided out is the wrong size for the accumulation.")
    return _reduced("add", result, out)


def _given(result, dt, out):
    """A result as the caller asked for it: as another dtype, or written into `out`."""
    if dt is not None and dtype(dt) is not result.dtype:
        result = result.astype(dt)
    if out is None:
        return result
    out[...] = result
    return out


# ---- the older engine, and the memory of arrays ---------------------------------------------

def _new(shape, dt):
    """A new array of this shape, its numbers not yet set."""
    shape = shape if type(shape) in (list, tuple) else list(shape)
    if dt._t != 14:
        return _n_new(shape, dt._t)
    if dt.subdtype is not None:
        return _new((*shape, *dt.subdtype[1]), dt.subdtype[0])
    out = _n_new(shape, 14, dt.itemsize, dt, dt.kind == "O")
    if dt.hasobject and out.size:
        _wide.no_objects(out)
    return out


_ENGINE_DTYPE = {FLOAT: _D[_F8], INT: _D[_I8], BOOL: _D[_B1]}


def _wrap(handle, dt=None):
    """The engine's array `handle` as an ndarray; the engine's copy is let go."""
    try:
        if dt is None:
            dt = _ENGINE_DTYPE[_core.kind_of(handle)]
        out = _new(_core.shape_of(handle), dt)
        if dt._t == _F8:
            _core.to_address(handle, _f_address(out))
        elif out.size:
            room = (_ct.c_double * out.size)()
            _core.to_address(handle, _ct.addressof(room))
            _f_write_as(out, _ct.addressof(room), _F8)
    finally:
        _core.free(handle)
    return out


def _handle(a):
    """An array of the engine's with a's numbers, as 64-bit floats. To be freed by whoever asked."""
    dt = a.dtype
    if dt._k == COMPLEX:
        raise _unsupported("this operation on complex numbers")
    if dt._t == _F8 and _f_in_order(a):
        return _core.from_address(_f_address(a), list(a.shape), FLOAT)
    room = (_ct.c_double * _b.max(a.size, 1))()
    _f_read_as(a, _ct.addressof(room), _F8)
    return _core.from_address(_ct.addressof(room), list(a.shape), dt._k)


def _numbers(a):
    """a's numbers in row order, as a list of Python numbers."""
    count = a.size
    if not count:
        return []
    if a.dtype.kind == "c":
        room = (_ct.c_double * (2 * count))()
        _f_read_as(a, _ct.addressof(room), _C16)
        flat = room[:]
        return [complex(flat[i], flat[i + 1]) for i in range(0, 2 * count, 2)]
    if a.dtype._t == _F8:
        if _f_in_order(a):
            return (_ct.c_double * count).from_address(_f_address(a))[:]
        room = (_ct.c_double * count)()
        _f_read_as(a, _ct.addressof(room), _F8)
        return room[:]
    flat = memoryview(a).tolist()
    for _ in range(a.ndim - 1):
        flat = [x for row in flat for x in row]
    return flat if a.ndim else [flat]


def _store(a, handle):
    """The engine's array `handle`, of a's shape, into a's own memory."""
    room = (_ct.c_double * _b.max(a.size, 1))()
    _core.to_address(handle, _ct.addressof(room))
    _f_write_as(a, _ct.addressof(room), _F8)


class _Engine:
    """The engine as the code below calls it. An ndarray among the arguments is copied into an
    array of the engine's, as 64-bit floats, for the length of the call."""

    def __getattr__(self, name):
        fn = getattr(_core, name)
        changes = name in ("put_rows", "mask_assign")

        def call(*args):
            made, real = [], []
            try:
                for a in args:
                    if isinstance(a, _OURS):
                        made.append(_handle(a))
                        real.append(made[-1])
                    elif type(a) is list and a and isinstance(a[0], _OURS):
                        handles = [_handle(x) for x in a]
                        made += handles
                        real.append(handles)
                    else:
                        real.append(a)
                out = fn(*real)
                if changes:
                    _store(args[0], made[0])
                return out
            finally:
                for h in made:
                    _core.free(h)

        setattr(self, name, call)
        return call

    kind_of = staticmethod(lambda a: a.dtype._k if isinstance(a, _OURS) else _core.kind_of(a))
    shape_of = staticmethod(lambda a: list(a.shape))
    data_of = staticmethod(_numbers)
    free = staticmethod(lambda h: _core.free(h))
    alive = staticmethod(lambda: _core.alive())


_c = _Engine()


def _run(fn, *args):
    """Calls the engine with arrays among the arguments."""
    return fn(*args)


def _result(op, a, b, number=False):
    """The dtype of a op b, for + and the like."""
    return result_type(a, b)


def _show(value, comma=",", kind=None):
    if isinstance(value, list):
        return "[" + (comma + " ").join(_show(v, comma, kind) for v in value) + "]"
    if isinstance(value, _b.float):
        if value != value:
            return "nan"
        if value in (inf, -inf):
            return "inf" if value > 0 else "-inf"
        if value == _b.int(value) and _b.abs(value) < 1e16:
            return f"{value:.0f}."
        return _float_text(value, kind._t) if kind is not None else repr(value)
    if isinstance(value, complex):
        return f"{_show(value.real, comma, None)}{'+' if value.imag >= 0 or value.imag != value.imag else '-'}{_show(_b.abs(value.imag), comma, None)}j"
    return str(value)


# ---- making arrays ---------------------------------------------------------------

def _shape_of(data):
    """The shape a nested list has, going by its first items."""
    dims = []
    while isinstance(data, (list, tuple)):
        dims.append(len(data))
        if not data:
            break
        data = data[0]
    if isinstance(data, _OURS):
        dims += list(data.shape)
    return dims


def _leaves(data, depth):
    """The items `depth` levels down in a nested list, in order."""
    for _ in range(depth - 1):
        if not _b.all(isinstance(row, (list, tuple)) for row in data):
            raise ValueError("setting an array element with a sequence. The requested array has an inhomogeneous shape")
        data = list(_chain.from_iterable(data))
    return data


def _pack(flat):
    """A flat list of Python numbers and scalars as memory: (the array.array, kind of number)."""
    types = set(map(type, flat))
    if ndarray in types:            # an array of one number among the numbers counts as its number
        flat = [x[()] if type(x) is ndarray and not x.shape else x for x in flat]
        types = set(map(type, flat))
    if types <= {_b.bool, bool_}:
        return _array.array("B", map(_b.bool, flat)), _B1
    kinds = set()
    for tp in types:
        if tp is _b.bool:
            kinds.add(_B1)
        elif tp is _b.int:
            kinds.add(_I8)
        elif tp is _b.float:
            kinds.add(_F8)
        elif tp is complex:
            kinds.add(_C16)
        elif tp in dtype._specs and isinstance(tp, type) and issubclass(tp, generic):
            kinds.add(dtype._specs[tp]._t)
        else:
            raise TypeError(f"party.numpy cannot make an array from {tp.__name__}")
    t = kinds.pop()
    for k in kinds:
        t = _front.promote(t, k)
    if t >= _C8:
        return (_array.array("d", [half for z in flat for half in (z.real, z.imag)]), _C16), t
    if t >= 9:
        return (_array.array("d", flat), _F8), t
    if bool_ in types:
        flat = list(map(_b.int, flat))
    try:
        return (_array.array("q", flat), _I8), t
    except OverflowError:
        pass
    if _b.min(flat) < 0 < 2 ** 63 <= _b.max(flat) and set(types) <= {_b.int, _b.bool} and _b.max(flat) < 2 ** 64 and _b.min(flat) >= -2 ** 63:
        return (_array.array("d", flat), _F8), _F8          # NumPy finds int64 and uint64, and what holds both is a float
    return (_array.array("Q", flat), _U8), _U8


def _whole(flat, dt):
    """Python numbers that are to be whole numbers of dtype dt: each as int() makes it, and it must fit."""
    types = set(map(type, flat))
    if not types <= {_b.int, _b.bool, _b.float, complex}:
        return flat                 # scalars of other kinds are cast, as they are from an array
    bits = 8 * dt.itemsize
    low, high = (0, 2 ** bits - 1) if dt.kind == "u" else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
    if types <= {_b.int, _b.bool} and (not flat or (low <= _b.min(flat) and _b.max(flat) <= high)):
        return flat
    out = []
    for x in flat:                  # the first that cannot be one is the one the error names
        x = _b.int(x)
        if not low <= x <= high:
            raise OverflowError(f"Python integer {x} out of bounds for {dt.name}")
        out.append(x)
    return out


class _Shared:
    """What keeps the owner of some memory an array looks at."""

    def __init__(self, thing, readonly):
        self.thing, self.readonly = thing, readonly


def _from_buffer(data):
    """An array on the memory of anything that shows its memory (a memoryview, an array.array)."""
    memory = _Memory(data, 28)
    held = memory.held
    dt = _wide.of_format((held.format or b"B").decode(), held.itemsize)
    dims = [held.shape[i] for i in range(held.ndim)]
    steps = _ct.cast(held.strides, _ct.POINTER(_ct.c_ssize_t)) if held.strides else None
    steps = _natural(dims, held.itemsize) if steps is None else [steps[i] for i in range(held.ndim)]
    whole = _f_over(held.buf or 0, _math.prod(dims) * held.itemsize, memory, 1 if memory.readonly else 0)
    out = whole._window(0, dims, steps, dt)
    return out if dt.subdtype is None else _wide.unfolded(out)


def _from_interface(data, told):
    """An array on the memory that an object's __array_interface__ speaks of."""
    if not isinstance(told, dict):
        raise ValueError("Invalid __array_interface__ value, must be a dict")
    if "typestr" not in told:
        raise ValueError("Missing __array_interface__ typestr")
    if not isinstance(told["typestr"], str):
        raise TypeError("__array_interface__ typestr must be a string")
    if "shape" not in told:
        raise ValueError("Missing __array_interface__ shape")
    if not isinstance(told["shape"], tuple):
        raise TypeError("shape must be a tuple")
    dt, dims = dtype(told["typestr"]), list(told["shape"])
    if dt.kind == "V" and "descr" in told and told["descr"] != [("", told["typestr"])]:
        dt = dtype(told["descr"])
    place, steps = told.get("data"), told.get("strides")
    if isinstance(place, tuple):
        address, closed = place
        if not address and _math.prod(dims):
            raise ValueError("data is NULL but array contains data")
        owner = _Shared(data, _b.bool(closed))
        bytes_ = _f_over(_b.int(address), _math.prod(dims) * dt.itemsize, owner, 1 if closed else 0)
    else:
        bytes_ = _over_memory(data if place is None else place)
        if told.get("offset"):
            bytes_ = bytes_[told["offset"]:]
    if steps is not None and len(steps) != len(dims):
        raise ValueError("mismatch in length of strides and shape")
    return bytes_._window(0, dims, list(steps) if steps is not None else _natural(dims, dt.itemsize), dt)


class _Interface(_ct.Structure):
    """What a capsule in __array_struct__ holds."""
    _fields_ = [("two", _ct.c_int), ("nd", _ct.c_int), ("kind", _ct.c_char), ("itemsize", _ct.c_int), ("flags", _ct.c_int),
                ("shape", _ct.POINTER(_ct.c_ssize_t)), ("strides", _ct.POINTER(_ct.c_ssize_t)), ("data", _ct.c_void_p), ("descr", _ct.c_void_p)]


def _from_struct(data, capsule):
    """An array on the memory that an object's __array_struct__ speaks of."""
    pointer = _ct.pythonapi.PyCapsule_GetPointer
    pointer.restype, pointer.argtypes = _ct.c_void_p, [_ct.py_object, _ct.c_char_p]
    told = _Interface.from_address(pointer(capsule, None))
    if told.two != 2:
        raise ValueError("invalid __array_struct__")
    dt = dtype(("<" if told.flags & 0x200 else ">") + told.kind.decode() + str(told.itemsize))
    dims = [told.shape[i] for i in range(told.nd)]
    steps = [told.strides[i] for i in range(told.nd)] if told.strides else _natural(dims, dt.itemsize)
    closed = not told.flags & 0x400
    return _f_over(told.data or 0, _math.prod(dims) * dt.itemsize, _Shared((data, capsule), closed), 1 if closed else 0)._window(0, dims, steps, dt)


_NO_COPY = ("Unable to avoid copy while creating an array as requested.\nIf using `np.array(obj, copy=False)` replace it with `np.asarray(obj)` "
            "to allow a copy when needed (no behavior change in NumPy 1.x).\nFor more details, see "
            "https://numpy.org/devdocs/numpy_2_0_migration_guide.html#adapting-to-changes-in-the-copy-keyword.")


def _by_method(data, dt, copy):
    """What an object's own __array__ gives."""
    given = () if dt is None else (dt,)
    if copy is None:
        out = data.__array__(*given)
    else:
        try:
            out = data.__array__(*given, copy=copy)
        except TypeError as e:
            if "copy" not in str(e):
                raise
            if copy is False:
                raise ValueError(_NO_COPY) from None
            _warnings.warn("__array__ implementation doesn't accept a copy keyword, so passing copy=False failed. __array__ must implement 'dtype' and 'copy' "
                           "keyword arguments. To learn more, see the migration guide https://numpy.org/devdocs/numpy_2_0_migration_guide.html"
                           "#adapting-to-changes-in-the-copy-keyword", DeprecationWarning, stacklevel=4)
            out = data.__array__(*given).copy()
    if not isinstance(out, ndarray):
        raise ValueError("object __array__ method not producing an array")
    return out


def _shown(data, dt=None, copy=None):
    """An array on the memory an object shows in one way or another; None for one that shows none."""
    if isinstance(data, (type, str, bytes, _b.int, _b.float, complex, list, tuple, dict, set, frozenset)) or data is None:
        return None
    try:
        return _from_buffer(memoryview(data))
    except (TypeError, BufferError):
        pass
    except ValueError as e:
        if "format" not in str(e):
            raise
    found = getattr(data, "__array_struct__", None)
    if found is not None:
        return _from_struct(data, found)
    found = getattr(data, "__array_interface__", None)
    if found is not None:
        return _from_interface(data, found)
    if hasattr(type(data), "__array__") or hasattr(data, "__array__"):
        return _by_method(data, dt, copy)
    return None


def _laid_as_asked(order, usual=None):
    """order= as C, F, A or K."""
    if order is None:
        return "C" if usual is None else usual
    if order not in ("K", "C", "F", "A", "k", "c", "f", "a"):
        if not isinstance(order, str):
            raise TypeError(f"order must be str, not {type(order).__name__}")
        raise ValueError(f"order must be one of 'C', 'F', 'A', or 'K' (got {order!r})")
    return order.upper()


def _of_array(data, dt, copy, order):
    """np.array(data) for an array: itself when nothing has to change and no copy is asked for."""
    same = dt is None or dt is data.dtype or data.dtype == dt and dt._t == data.dtype._t and (dt.names is None or dt.metadata is None)
    if not copy and same and (order == "K" or _laid(data, order) or order == "A" and _laid(data, "F")):
        return data
    if copy is False:
        raise ValueError(_NO_COPY)
    return data.astype(data.dtype if dt is None or same else dt, order)


def _of_rows(data, dt):
    """np.array(data) for a list or a tuple."""
    if dt is None or dt._t != 14:
        kinds = set(map(type, data))
        if kinds <= _PLAIN:
            if not data:
                return _new((0,), dt or _D[_F8])
            flat = data if dt is None or dt.kind not in "iu" else _whole(data, dt)
            if dt is not None and dt.kind == "f" and complex in kinds:
                raise TypeError("float() argument must be a string or a real number, not 'complex'")
            return _of_flat(flat, (len(data),), dt)
        if kinds <= {list, tuple}:
            dims = _shape_of(data)
            if 0 not in dims:
                try:
                    flat = _leaves(data, len(dims))
                except ValueError:
                    flat = ()
                kinds = set(map(type, flat))
                if len(flat) == _math.prod(dims) and kinds <= _PLAIN and not (dt is not None and dt.kind == "f" and complex in kinds):
                    return _of_flat(flat if dt is None or dt.kind not in "iu" else _whole(flat, dt), dims, dt)
        elif kinds == {ndarray} and _b.all(x.shape == data[0].shape and x.dtype._t != 14 for x in data) and data[0].ndim < 8:
            kind = dt or result_type(*(x.dtype for x in data))
            out = _new((len(data), *data[0].shape), kind)
            for i, part in enumerate(data):
                out[i] = part
            return out
    return _wide.made_from(data, dt)


def _of_flat(flat, dims, dt):
    """Plain numbers as an array."""
    try:
        packed, found = _pack(flat)
    except OverflowError:
        return _wide.made_from(flat, dt).reshape(dims)
    if found == _B1:
        packed = (packed, _B1)
    out = _new(dims, dt or _D[found])
    _f_write_as(out, packed[0].buffer_info()[0], packed[1])
    return out


_PLAIN = {_b.int, _b.float, _b.bool, complex, *_S}


def array(object, dtype=None, *, copy=True, order="K", subok=False, ndmin=0, ndmax=0, like=None):
    """An array of what is in a list, another array, or anything that can be seen as one."""
    dt = None if dtype is None else _dtype(dtype)
    if order != "K":
        order = _laid_as_asked(order, "K")
    if copy is not None and type(copy) is not _b.bool:
        copy = _copy_mode(copy)
    tp = type(object)
    if tp is list or tp is tuple:
        if copy is False:
            raise ValueError(_NO_COPY)
        if dt is not None and dt.subdtype is not None:
            out = _wide.made_from(object, dt)
        else:
            out = _of_rows(object, dt)
    elif tp is ndarray:
        out = _of_array(object, dt, copy, order)
    elif isinstance(object, ndarray):
        out = _of_array(_n_bare(object), dt, copy, order)
        if subok:
            out = object if not copy and _f_same_block(out, object) and out.dtype is object.dtype else _finalized(tp, out, object)
        elif not copy and _f_same_block(out, object) and tp is not ndarray:
            out = out._window(0, out.shape, out.strides)
    elif tp in _PLAIN and (dt is None or dt._t != 14):
        if copy is False:
            raise ValueError(_NO_COPY)
        if dt is not None and dt.kind == "O" and isinstance(object, generic):
            out = _wide.packed([object], (), dt)                # the scalar itself
        elif tp in _EXACT:
            out = _f_cast(object, (dt or object.dtype)._t)
        elif dt is not None and dt.kind == "f" and tp is complex:
            raise TypeError("float() argument must be a string or a real number, not 'complex'")
        else:
            out = _of_flat(_whole([object], dt) if dt is not None and dt.kind in "iu" else [object], (), dt)
    elif isinstance(object, generic) and dt is not None and dt.kind == "O":
        out = _wide.packed([object], (), dt)
    elif isinstance(object, generic):
        out = _of_array(_plain(object) if not isinstance(object, _PLAIN_SCALARS) else asarray(_n_bare(object)), dt, None, order)
    else:
        out = _shown(object, dt, copy)
        if out is not None:
            own = hasattr(object, "__array__") and not isinstance(object, (memoryview, _array.array))
            out = _of_array(out, dt, copy if not own else False if copy is False and dt is not None and out.dtype != dt else None, order)
            if type(out) is not ndarray and not subok:
                out = _n_bare(out)
        else:
            if copy is False:
                raise ValueError(_NO_COPY)
            out = _wide.made_from(object, dt)
    if ndmax and out.ndim > ndmax:
        out = _wide.made_from(object, dt, ndmax)
    if ndmin > out.ndim:
        if ndmin > 64:
            raise ValueError("ndmin bigger than allowable number of dimensions NPY_MAXDIMS (=64)")
        out = out.reshape((1,) * (ndmin - out.ndim) + out.shape)
    if order == "F" and out.ndim > 1 and not _laid(out, "F"):
        out = out.copy("F")
    return out


_PLAIN_SCALARS = tuple(_S)


def _copy_mode(copy):
    """copy= as True, False or None."""
    if type(copy) is _CopyMode:
        return {_CopyMode.ALWAYS: True, _CopyMode.NEVER: False, _CopyMode.IF_NEEDED: None}[copy]
    if isinstance(copy, str):
        raise ValueError("strings are not allowed for 'copy' keyword. Use True/False/None instead.")
    return _b.bool(copy)


class _CopyMode(_enum.Enum):
    """The three answers to copy=."""
    ALWAYS, NEVER, IF_NEEDED = True, False, 2

    def __bool__(self):
        if self is _CopyMode.IF_NEEDED:
            raise ValueError(f"{self} is neither True nor False.")
        return self is _CopyMode.ALWAYS


_TRUTHS = [_f_two(op, int64(1), 1, 0) for op in (11, 10)]          # false and true, of which there is one each
False_, True_ = _TRUTHS


def asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None):
    """a as an array: itself when it is one already."""
    if type(a) is ndarray and (dtype is None or _dtype(dtype) is a.dtype) and order is None and not copy:
        return a
    _on_cpu(device)
    return array(a, dtype, copy=copy, order=order)


def asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None):
    """a as an array; an instance of a class derived from ndarray stays one."""
    _on_cpu(device)
    return array(a, dtype, copy=copy, order=order, subok=True)


def ascontiguousarray(a, dtype=None, *, like=None):
    """a with its numbers in row order in memory, with one dimension at least."""
    return array(a, dtype, copy=None, order="C", ndmin=1)


def asfortranarray(a, dtype=None, *, like=None):
    """a with its columns one after the other in memory, with one dimension at least."""
    return array(a, dtype, copy=None, order="F", ndmin=1)


def _on_cpu(device):
    if device not in (None, "cpu"):
        raise ValueError(f'Device not understood. Only "cpu" is allowed, but received: {device}')


def frombuffer(buffer, dtype=float, count=-1, offset=0, *, like=None):
    """An array on the memory of a buffer."""
    dt = _dtype(dtype)
    if not dt.itemsize:
        raise ValueError("itemsize cannot be zero in type")
    if dt.hasobject:
        raise ValueError("cannot create an OBJECT array from memory buffer")
    raw = _over_memory(buffer)
    if offset < 0 or offset > raw.size:
        raise ValueError(f"offset must be non-negative and no greater than buffer length ({raw.size})")
    left = raw.size - offset
    if count < 0:
        if left % dt.itemsize:
            raise ValueError("buffer size must be a multiple of element size")
        count = left // dt.itemsize
    elif left < count * dt.itemsize:
        raise ValueError("buffer is smaller than requested size")
    made = raw._window(offset, [count], [dt.itemsize], dt)
    if dt._t == _B1 and not raw.flags.writeable and count and made.view(_D[2]).max() > 1:       # any byte but 0 is true, here 1
        made = made.view(_D[2]) != 0
        made.flags.writeable = False
    return made


def _dims(shape):
    """A shape, or one length, as a list of whole numbers."""
    if isinstance(shape, _b.int) or hasattr(type(shape), "__index__") and not (isinstance(shape, ndarray) and shape.ndim):
        shape = (shape,)
    elif not hasattr(type(shape), "__len__") and not hasattr(type(shape), "__iter__"):
        raise TypeError(f"expected a sequence of integers or a single integer, got '{shape!r}'")
    dims = [_operator.index(d) for d in shape]
    if dims and _b.max(dims) >= 2 ** 63:
        raise ValueError("Maximum allowed dimension exceeded")
    return dims


def _made(shape, value, dt, order="C"):
    out = empty(shape, dt, order)
    if out.size:
        out[...] = value
    return out


def empty(shape, dtype=float, order="C", *, device=None, like=None):
    """A new array, its numbers not yet set."""
    _on_cpu(device)
    if order != "C" and order not in ("F", None):
        raise ValueError("only 'C' or 'F' order is permitted")
    dims = _dims(shape)
    return _new(dims, _dtype(dtype)) if order != "F" or len(dims) < 2 else _new(dims[::-1], _dtype(dtype)).T


def zeros(shape, dtype=float, order="C", *, device=None, like=None):
    out = empty(shape, dtype, order, device=device)
    if out.size and out.dtype._t != 14:
        _ct.memset(_f_address(out), 0, out.nbytes)
    elif out.dtype.hasobject:
        _wide.zeroed(out)
    return out


def ones(shape, dtype=None, order="C", *, device=None, like=None):
    _on_cpu(device)
    return _made(shape, 1, dtype, order)


def full(shape, fill_value, dtype=None, order="C", *, device=None, like=None):
    _on_cpu(device)
    return _made(shape, fill_value, dtype if dtype is not None else asarray(fill_value).dtype, order)


def _made_like(a, dtype, order, subok, shape, device):
    """A new array of a's shape, dtype, order in memory and class, but for those that are given."""
    _on_cpu(device)
    given, a = a, asanyarray(a)
    dt = a.dtype if dtype is None else _dtype(dtype)
    if not dt.itemsize and dt.kind in "SU":
        dt = _wide.sized(dt, a)
    order = _laid_as_asked(order, "K")
    dims = a.shape if shape is None else tuple(_dims(shape))
    if len(dims) == a.ndim > 1 and order == "K" and not _f_in_order(a):
        turns = _outermost_first(a)
        out = _new([dims[d] for d in turns], dt).transpose([turns.index(d) for d in range(len(dims))])
    elif len(dims) > 1 and (order == "F" or order == "A" and len(dims) == a.ndim and _turned(a, "A")):
        out = _new(dims[::-1], dt).T
    else:
        out = _new(dims, dt)
    return _finalized(type(given), out, given) if subok and isinstance(given, ndarray) and type(given) is not ndarray else out


def empty_like(prototype, /, dtype=None, order="K", subok=True, shape=None, *, device=None):
    return _made_like(prototype, dtype, order, subok, shape, device)


def zeros_like(a, dtype=None, order="K", subok=True, shape=None, *, device=None):
    out = _made_like(a, dtype, order, subok, shape, device)
    if out.dtype._t != 14:
        out[...] = 0
    elif out.dtype.hasobject:
        _wide.zeroed(out)
    return out


def ones_like(a, dtype=None, order="K", subok=True, shape=None, *, device=None):
    out = _made_like(a, dtype, order, subok, shape, device)
    out[...] = 1
    return out


def full_like(a, fill_value, dtype=None, order="K", subok=True, shape=None, *, device=None):
    out = _made_like(a, dtype, order, subok, shape, device)
    if out.size:
        out[...] = fill_value
    return out


def arange(start=None, stop=None, step=None, dtype=None, *, device=None, like=None):
    """Numbers, or dates, from start up to stop, step apart."""
    _on_cpu(device)
    if start is None and stop is None or stop is None and _b.any(x is not None for x in (step,)) and start is None:
        raise TypeError("arange() requires stop to be specified.")
    if stop is None and step is None or stop is None and start is not None and not _is_number(start) and step is None:
        start, stop = None, start
    dt = None if dtype is None else _dtype(dtype)
    if dt is not None and (dt._t == 14 or dt._t == _B1) or _b.any(isinstance(x, (str, datetime64, timedelta64)) or isinstance(x, _OURS) and x.dtype._t == 14
                                                                  for x in (start, stop, step)):
        return _wide.ranged(start, stop, step, dt)
    if stop is None:                    # a range to nowhere, which is empty
        start, stop = 0, start
    start = 0 if start is None else start
    step = 1 if step is None else step
    if dt is None and _b.any(isinstance(x, _OURS) and x.dtype._t == _U8 for x in (start, stop, step)):
        dt = _D[_F8]                    # what holds its numbers and those of int64
    narrow = _b.any(isinstance(x, _OURS) and x.dtype.kind == "c" and type(x) is not complex128 for x in (start, stop, step))
    start, stop, step = (x.item() if isinstance(x, _OURS) else x for x in (start, stop, step))
    whole = _b.all(isinstance(v, _b.int) for v in (start, stop, step))
    if dt is None:
        dt = _D[_C16] if complex in map(type, (start, stop, step)) else _D[_I8] if whole else _D[_F8]
        if whole and not -2 ** 63 <= _b.min(start, stop) <= _b.max(start, stop) < 2 ** 63:
            dt = result_type(asarray(start).dtype, asarray(stop).dtype)
    if step == 0:
        raise ZeroDivisionError("division by zero")
    if whole and dt.kind in "iu":
        return _n_iota(start, step, _b.max(0, -((start - stop) // step)), dt._t)
    if dt.kind == "c":
        span = (stop - start) / step
        if narrow:                      # NumPy measures these by their real halves alone
            span = complex(span.real, span.real)
        count = _math.ceil(_b.min(span.real, span.imag) if isinstance(span, complex) else span)
        if not isinstance(span, complex):
            return arange(start, stop, step).astype(dt)
        return (start + step * arange(_b.max(0, count)).astype(dt)).astype(dt)
    count = -((start - stop) // step) if whole else (stop - start) / step
    if count != count:
        raise ValueError("arange: cannot compute length")
    if count > 2 ** 62:
        raise ValueError("Maximum allowed size exceeded")
    count = _b.max(0, _math.ceil(count))
    if whole:
        if _b.max(_b.abs(start), _b.abs(stop)) >= 2 ** 62:
            return (_n_iota(0, 1, count, _F8) * _b.float(step) + _b.float(start)).astype(dt)
        return _n_iota(start, step, count, dt._t)
    if dt.kind in "iu":                 # the first two are cut to whole numbers, and their distance is the step
        first = _b.int(start)
        return _n_iota(first, _b.int(start + step) - first, count, dt._t)
    # the first two numbers are worked out as their dtype, and the rest from them: first + i * apart, rounded once
    work = _D[_F8] if dt._t == _F8 else _D[_F4]
    first, second = (asarray(x, dt).astype(work) for x in (start, start + step))
    return _n_fused(0, _stretch(first, (count,)).copy(), _n_iota(0, 1, count, work._t), None, (second - first).item()).astype(dt, copy=False)


def linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None, axis=0):
    """num numbers evenly spaced from start to stop, worked out the way NumPy works them out."""
    num = _operator.index(num)
    if num < 0:
        raise ValueError(f"Number of samples, {num}, must be non-negative.")
    parts = num - 1 if endpoint else num
    start, stop = asarray(start) * 1.0, asarray(stop) * 1.0
    dt = result_type(start, stop, _b.float(num))
    whole = dtype is not None and _dtype(dtype).kind in "iu"
    delta = stop - start
    y = arange(0, num, dtype=dt).reshape((-1,) + (1,) * ndim(delta))
    if parts > 0:
        step = delta / parts
        if _b.bool(asarray(step == 0).any()):
            y = y / parts * delta
        else:
            y = y * step
    else:
        step = float64(nan)
        y = y * delta
    y = y + start
    if endpoint and num > 1:
        y[-1, ...] = stop
    if axis != 0:
        y = moveaxis(y, 0, axis)
    if whole:
        y = floor(y)
    if dtype is not None:
        y = y.astype(dtype, copy=False)
    return (y, step) if retstep else y


def eye(N, M=None, k=0, dtype=float, order="C", *, device=None, like=None):
    """A table with ones on a diagonal."""
    N = _operator.index(N)
    M = N if M is None else _operator.index(M)
    k = _operator.index(k)
    out = zeros((N, M), dtype, order, device=device)
    if out.size and -N < k < M:
        out.diagonal(k)[...] = 1
    return out


def identity(n, dtype=float):
    return eye(n, dtype=dtype)


def diag(v, k=0):
    """A diagonal of a table, or a table with v on a diagonal."""
    v = _whole_or(v)
    if v.ndim == 1:
        n = len(v) + _b.abs(k)
        out = zeros((n, n), v.dtype)
        if len(v):
            out[arange(len(v)) - _b.min(k, 0), arange(len(v)) + _b.max(k, 0)] = v
        return out
    if v.ndim != 2:
        raise ValueError("Input must be 1- or 2-d.")
    return v.diagonal(k)


def meshgrid(x, y, indexing="xy"):
    x, y = asarray(x), asarray(y)
    if indexing == "xy":
        return [x.reshape(1, -1) + zeros((len(y), 1), x.dtype), y.reshape(-1, 1) + zeros((1, len(x)), y.dtype)]
    return [x.reshape(-1, 1) + zeros((1, len(y)), x.dtype), y.reshape(1, -1) + zeros((len(x), 1), y.dtype)]


# ---- the kinds of number ----------------------------------------------------------------------

def result_type(*things):
    """The dtype that holds all of them: dtypes, arrays, scalars; a Python number takes the others' kind."""
    if not things:
        raise ValueError("at least one array or dtype is required")
    strong = [x.dtype if isinstance(x, _OURS) else dtype(x) for x in things if not _is_number(x)]
    weak = [x for x in things if _is_number(x)]
    if not strong:
        strong, weak = [_D[{_b.bool: _B1, _b.int: _I8, _b.float: _F8}.get(type(weak[0]), _C16)]], weak[1:]
    for d in strong:
        if d._t == 14 or d._info is not None:
            return _wide.held_by(strong, weak)
    if len(strong) > 2:                 # floats first: what holds a float and whole numbers is found one whole number at a time
        strong.sort(key=lambda d: d.kind not in "fc")
    t = strong[0]._t
    for d in strong[1:]:
        t = _front.promote(t, d._t)
    for x in weak:
        if isinstance(x, complex) and t < _C8:
            t = _C8 if t in (9, 10) else _C16
        elif isinstance(x, _b.float) and t < 9:
            t = _F8
        elif isinstance(x, _b.int) and not isinstance(x, _b.bool) and t == _B1:
            t = _I8
    return _D[t]


def promote_types(type1, type2):
    """The smallest dtype that holds both."""
    return _wide.promoted(dtype(type1), dtype(type2))


def min_scalar_type(a):
    """The smallest dtype that holds the number a; an array's own."""
    a = a if isinstance(a, _OURS) else asarray(a)
    if a.shape or a.dtype.kind not in "iufc":
        return a.dtype
    value = a.item()
    if a.dtype.kind in "iu":
        for d in (("uint8", "uint16", "uint32", "uint64") if value >= 0 else ("int8", "int16", "int32", "int64")):
            if (iinfo(d).min <= value <= iinfo(d).max):
                return dtype(d)
    halves = [x for x in (value.real, value.imag) if x == x and x not in (inf, -inf)]
    for d, most in (("float16", 65000.0), ("float32", 3.4e38)):
        if _b.all(-most < x < most for x in halves):
            return dtype("complex64") if a.dtype.kind == "c" else dtype(d)
    return a.dtype


def can_cast(from_, to, casting="safe"):
    """Whether numbers of one dtype can be cast to another under a casting rule."""
    if _is_number(from_):
        raise TypeError("can_cast() does not support Python ints, floats, and complex because the result used to depend on the value.\n"
                        "This change was part of adopting NEP 50, we may explicitly allow them again in the future.")
    a, b = from_.dtype if isinstance(from_, _OURS) else dtype(from_), dtype(to)
    if casting not in ("no", "equiv", "safe", "same_kind", "unsafe", "same_value"):
        raise ValueError(f"casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe', or 'same_value' (got {casting!r})")
    if a._t == 14 or b._t == 14:
        return _wide.castable(a, b, casting)
    if casting in ("unsafe", "same_value"):
        return True
    if casting in ("no", "equiv"):
        return a is b
    safe = _front.promote(a._t, b._t) == b._t
    if casting == "safe" or safe:
        return safe
    order = "buifc"
    return order.index(b.kind) >= order.index(a.kind)


def issubdtype(arg1, arg2):
    """Whether a kind of number is, or comes under, another."""
    a, b = (x if isinstance(x, type) and issubclass(x, generic) else dtype(x).type for x in (arg1, arg2))
    return issubclass(a, b)


def isscalar(x):
    return isinstance(x, (generic, _b.int, _b.float, complex, _b.bool, str, bytes))


# ---- item by item ---------------------------------------------------------------

class _UFuncTypeError(TypeError):
    """A ufunc has no loop for what it was given."""


_UFuncTypeError.__name__ = _UFuncTypeError.__qualname__ = "UFuncTypeError"


_OMITTED = _NoValueType()           # out= was not given (where= without it is told of)


def _asked_out(out, where):
    """out= of a ufunc, with a word when where= leaves places that nothing is written to."""
    if out is not _OMITTED:
        return out
    if where is not True and where is not _NoValue:
        _warnings.warn("'where' used without 'out', expect unitialized memory in output. If this is intended, use out=None.", UserWarning, stacklevel=3)
    return None


def _no_ellipsis(out):
    if out is Ellipsis:
        raise TypeError("out=... is only allowed as a keyword argument.")


def _loop_types(name, dt, operands, casting):
    """Operands as the dtype a ufunc was told to work in; an error for one that may not be cast so."""
    out = []
    for i, x in enumerate(operands):
        if isinstance(x, _OURS) and x.dtype is not dt:
            if not can_cast(x.dtype, dt, casting):
                raise _UFuncTypeError(f"Cannot cast ufunc '{name}' input{f' {i}' if len(operands) > 1 else ''} from {x.dtype!r} to {dt!r} with casting rule '{casting}'")
            x = x.astype(dt)
        out.append(x)
    return out


def _loop_dtype(name, dtype, signature, sig, operands, fixed, results=1):
    """The dtype a ufunc is told to work in with dtype= or signature=, or None. `fixed`: its answers are true or false."""
    if signature is not None and sig is not None:
        raise TypeError("cannot specify both 'sig' and 'signature'")
    signature = sig if signature is None else signature
    if signature is not None:
        if dtype is not None:
            raise TypeError("cannot specify both 'signature' and 'dtype'")
        if isinstance(signature, str) and len(signature) != 1:
            parts = list(signature.replace("->", ""))
            if "->" not in signature or signature.index("->") != operands or len(parts) != operands + results:
                raise ValueError(f"a type-tuple must be specified by a string of the form '{'?' * operands}->{'?' * results}' with the right number of type characters for "
                                 f"ufunc '{name}' requiring {operands} input(s) and {results} output(s), got '{signature}'" if len(signature) > 0 else "a type-string must not be empty")
        elif isinstance(signature, (tuple, list)) and not isinstance(signature, str):
            parts = list(signature)
            if len(parts) not in (1, operands + results):
                raise ValueError(f"a type-tuple must be specified of length 1 or {operands + results} for ufunc '{name}'")
            if len(parts) == 1:
                if parts[0] is None:
                    raise TypeError("a single item type tuple cannot contain None.")
                _warnings.warn("The use of a length 1 tuple for the ufunc `signature` is deprecated. Use `dtype` or  fill the tuple with `None`s.", DeprecationWarning,
                               stacklevel=3)
                parts = [None] * operands + parts
        else:
            parts = [None] * operands + [signature]
        parts = [p for p in parts if p is not None]
        dtype = parts[0] if fixed and len(parts) > 1 else parts[-1] if parts else None
        if fixed and len(parts) <= 1:
            dtype = None
        return None if dtype is None else _dtype(dtype)
    if dtype is None:
        return None
    dt = _dtype(dtype)
    if fixed:
        if dt.kind != "b":
            raise _UFuncTypeError(f"No loop matching the specified signature and casting was found for ufunc {name}")
        return None
    return dt


def _into(name, result, out, where, casting):
    """A ufunc's result put where the caller wants it: in `out`, and only in the places where `where` is true."""
    if isinstance(out, tuple):
        if len(out) != 1:
            raise ValueError("The 'out' tuple must have exactly one entry per ufunc output")
        out = out[0]
    if out is Ellipsis:                 # an array also where the answer would be a scalar
        return asarray(result) if where is True else asarray(_into(name, result, None, where, casting))
    if out is None and where is True:
        return result
    whole = asarray(result)
    dims = whole.shape
    if where is not True:
        where = where if isinstance(where, _OURS) else asarray(where, dtype=_D[_B1])
        if where.dtype.kind != "b":
            raise TypeError(f"Cannot cast array data from {where.dtype!r} to dtype('bool') according to the rule 'safe'")
        dims = broadcast_shapes(dims, where.shape)
    if out is None:
        fresh = _new(dims, whole.dtype)
        fresh[...] = _select(where, _stretch(whole, dims), fresh)
        return fresh if dims else fresh[()]
    if not isinstance(out, ndarray):
        raise TypeError("return arrays must be of ArrayType")
    try:
        fits = broadcast_shapes(dims, out.shape) == out.shape
    except ValueError:
        fits = False
    if not fits:
        raise ValueError(f"non-broadcastable output operand with shape {out.shape} doesn't match the broadcast shape {dims}".replace(",)", ",)"))
    if not can_cast(whole.dtype, out.dtype, casting):
        raise _UFuncTypeError(f"Cannot cast ufunc '{name}' output from {whole.dtype!r} to {out.dtype!r} with casting rule '{casting}'")
    if where is not True:
        whole = _select(where, whole.astype(out.dtype), out)
    out[...] = whole
    return out


_ANSWERS = set(range(10, 19)) | {124, 125, 126, 127, 138}         # the codes of loops whose answers are true or false (one operand: 100 more)


def _python2(op):
    """What a two-operand function does when it is not called with just two arrays or numbers."""
    name = _TWO[op]

    def fn(x1, x2, /, out=_OMITTED, *, where=True, casting="same_kind", order="K", dtype=None, subok=True, signature=None, sig=None):
        out = _asked_out(out, where)
        derived = not (type(x1) in _EXACT or type(x1) in _KNOWN) or not (type(x2) in _EXACT or type(x2) in _KNOWN) or out is not None and out is not Ellipsis and type(out) is not ndarray
        if derived:
            found = _ufunc_elsewhere(_UFUNCS[name], "__call__", (x1, x2), _said(out, where, casting, order, dtype, subok, signature, sig))
            if found is not NotImplemented:
                return found
        a, b = _operand(x1), _operand(x2)
        if not isinstance(a, _OURS) and not isinstance(b, _OURS):
            a = asarray(a)
        if dtype is not None or signature is not None or sig is not None:
            dt = _loop_dtype(name, dtype, signature, sig, 2, op in _ANSWERS)
            if dt is not None:
                a, b = _loop_types(name, dt, (a, b), casting)
        result = _do2(op, a, b)
        if out is not None or where is not True:
            result = _into(name, result, out, where, casting)
        return _wrapped_as((x1, x2), result, (_UFUNCS[name], (x1, x2), 0)) if derived and (out is None or out is Ellipsis) else result
    return fn


def _python1(op):
    name = _ONE[op]

    def fn(x, /, out=_OMITTED, *, where=True, casting="same_kind", order="K", dtype=None, subok=True, signature=None, sig=None):
        given, out = x, _asked_out(out, where)
        derived = not (type(x) in _EXACT or type(x) in _KNOWN) or out is not None and out is not Ellipsis and type(out) is not ndarray
        if derived:
            found = _ufunc_elsewhere(_UFUNCS[name], "__call__", (x,), _said(out, where, casting, order, dtype, subok, signature, sig))
            if found is not NotImplemented:
                return found
        x = _operand(x) if isinstance(x, _OURS) else asarray(x)
        if dtype is not None or signature is not None or sig is not None:
            dt = _loop_dtype(name, dtype, signature, sig, 1, op + 100 in _ANSWERS)
            if dt is not None:
                [x] = _loop_types(name, dt, (x,), casting)
        result = _do1(op, x)
        if out is not None or where is not True:
            result = _into(name, result, out, where, casting)
        return _wrapped_as((given,), result, (_UFUNCS[name], (given,), 0)) if derived and (out is None or out is Ellipsis) else result
    return fn


def _said(out, where, casting, order, dtype, subok, signature, sig):
    """The arguments of a ufunc that were given, beside the operands."""
    given = (("out", out, None), ("where", where, True), ("casting", casting, "same_kind"), ("order", order, "K"), ("dtype", dtype, None),
             ("subok", subok, True), ("signature", signature, None), ("sig", sig, None))
    return {name: value for name, value, usual in given if value is not usual and not (isinstance(usual, str) and value == usual)}


_UFUNCS = {}            # the ufuncs by name


def _fn2(op):
    _UFUNCS[_TWO[op]] = made = _f_ufunc(64 if op == 31 else op, 2, _python2(op), _TWO[op])          # nextafter looks at the dtypes first
    return made


def _fn1(op):
    _UFUNCS[_ONE[op]] = made = _f_ufunc(op, 1, _python1(op), _ONE[op])
    return made


add, subtract, multiply, divide, floor_divide, mod, power = (_fn2(op) for op in (1, 2, 3, 4, 5, 6, 7))
true_divide, remainder = divide, mod
maximum, minimum = _fn2(8), _fn2(9)
equal, not_equal, less, less_equal, greater, greater_equal = (_fn2(op) for op in (10, 11, 12, 13, 14, 15))
logical_and, logical_or, logical_xor = _fn2(16), _fn2(17), _fn2(18)
arctan2, hypot = _fn2(19), _fn2(20)
bitwise_and, bitwise_or, bitwise_xor, left_shift, right_shift = (_fn2(op) for op in (21, 22, 23, 24, 25))
fmax, fmin, copysign, fmod, nextafter = (_fn2(op) for op in (26, 27, 28, 29, 31))
bitwise_left_shift, bitwise_right_shift, atan2, pow = left_shift, right_shift, arctan2, power

negative, absolute, sqrt, exp, log, log2, log10 = (_fn1(op) for op in (1, 2, 3, 4, 5, 6, 7))
abs = absolute


def _fabs(x, /, out=None, *, where=True, casting="same_kind", order="K", dtype=None, subok=True, signature=None, sig=None):
    """The absolute value of real numbers, as a float."""
    x = x if isinstance(x, _OURS) else asarray(x)
    if x.dtype.kind == "c":
        raise TypeError("ufunc 'fabs' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''")
    if x.dtype.kind in "biu":
        x = x.astype(_D[_F2 if x.itemsize == 1 else _F4 if x.itemsize == 2 else _F8])
    return absolute(x, out, where=where, casting=casting, dtype=dtype, signature=signature, sig=sig)


fabs = _f_ufunc(64, 1, _fabs, "fabs")
sin, cos, tan, arcsin, arccos, arctan, sinh, cosh, tanh = (_fn1(op) for op in (8, 9, 10, 11, 12, 13, 14, 15, 16))
floor, ceil, trunc, rint = (_fn1(op) for op in (17, 18, 19, 20))
sign, square, reciprocal, positive = (_fn1(op) for op in (21, 22, 23, 31))
logical_not, isnan, isinf, isfinite = (_fn1(op) for op in (24, 25, 26, 27))
expm1, log1p, cbrt, invert, conjugate, exp2, arcsinh, arccosh, arctanh, signbit = (_fn1(op) for op in (28, 29, 30, 32, 33, 34, 35, 36, 37, 38))
bitwise_not, bitwise_invert, conj, asin, acos, atan, asinh, acosh, atanh = invert, invert, conjugate, arcsin, arccos, arctan, arcsinh, arccosh, arctanh


def real(a):
    a = a if isinstance(a, _OURS) else asarray(a)
    if a.dtype.kind == "O":
        return _wide.Methods._half(asarray(a), "real")
    if a.dtype.kind != "c":
        return a
    if a.dtype._t == 14:
        return _wide.Methods._half(a, "real") if isinstance(a, ndarray) else a.real
    half = _D[_F8 if a.dtype._t == _C16 else _F4]
    source = a if isinstance(a, ndarray) else asarray(a)
    out = source._window(0, source.shape, source.strides, half)
    return out if isinstance(a, ndarray) else _scalar_of(out)


def imag(a):
    a = a if isinstance(a, _OURS) else asarray(a)
    if a.dtype.kind == "O":
        return _wide.Methods._half(asarray(a), "imag")
    if a.dtype.kind != "c":
        return zeros_like(a) if isinstance(a, ndarray) else type(a)(0)
    if a.dtype._t == 14:
        return _wide.Methods._half(a, "imag") if isinstance(a, ndarray) else a.imag
    half = _D[_F8 if a.dtype._t == _C16 else _F4]
    source = a if isinstance(a, ndarray) else asarray(a)
    out = source._window(half.itemsize, source.shape, source.strides, half)
    return out if isinstance(a, ndarray) else _scalar_of(out)


def around(a, decimals=0, out=None):
    if _has_own(a, "round"):
        return a.round(decimals=decimals, out=out)
    a = a if isinstance(a, _OURS) else asarray(a)
    if a.dtype._t == 14:
        return a.round(decimals, out)
    if a.dtype.kind == "b":
        return _given(a.astype(float16), None, out)
    if a.dtype.kind in "iu":
        return _given(a.copy("K") if decimals >= 0 else (rint(a / 10.0 ** -decimals) * 10.0 ** -decimals).astype(a.dtype), None, out)
    if decimals == 0:
        return _given(rint(a), None, out)
    scale = 10.0 ** decimals
    return _given((rint(a * scale) / scale).astype(a.dtype), None, out)


round = around


def where(condition, x=_NoValue, y=_NoValue, /):
    """x where the condition is true and y where it is not; without them the places where it is true."""
    condition = asarray(condition)
    if x is _NoValue and y is _NoValue:
        return condition.nonzero()
    if x is _NoValue or y is _NoValue:
        raise ValueError("either both or neither of x and y should be given")
    x, y = _operand(x), _operand(y)
    dt = result_type(x, y)
    condition, x, y = condition if condition.dtype.kind == "b" else _wide.nonzero(condition), asarray(x, dt), asarray(y, dt)
    return _in_shared_order(_select, (condition, x, y))


_n_fused, _n_choose = _networks()[6], _networks()[-1]
_net_loops = _raw("net_loops", _O)
_o_op, _o_usual, _o_best, _o_backward = _raw("op_type", _O)()              # party.torch's operations
_r_seed, _r_rand, _r_fill = _raw("draws", _O)()      # PyTorch's random numbers, for party.torch


def _select(condition, x, y):
    """x where condition is true and y where it is not; x and y have one dtype."""
    if x.dtype._t == 14:
        dims = broadcast_shapes(shape(condition), shape(x), shape(y))
        out = _stretch(asarray(y), dims).copy()
        mask = _stretch(asarray(condition), dims)
        out[mask] = _stretch(asarray(x), dims)[mask]
        return out
    made = _n_choose(asarray(condition), asarray(x), asarray(y))
    if made is None:
        raise ValueError(f"operands could not be broadcast together with shapes {shape(condition)} {shape(x)} {shape(y)} ")
    return made


def clip(a, a_min=None, a_max=None, out=None, *, min=None, max=None):
    if not isinstance(a, _OURS) and _has_own(a, "clip"):
        return a.clip(a_min if a_min is not None else min, a_max if a_max is not None else max, out=out)
    return _whole_or(a).clip(a_min if a_min is not None else min, a_max if a_max is not None else max, out)


def nonzero(a):
    a = asarray(a)
    if not a.ndim:
        raise ValueError("Calling nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() instead. If the context of this error is of the form `arr[nonzero(cond)]`, just use `arr[cond]`.")
    places = _f_trues(_ordered(a if a.dtype.kind == "b" else _wide.nonzero(a)))
    out, span = [], a.size
    for d in a.shape:
        span = span // d if d else 0
        out.append(places // span % d if span > 1 else places % d if d else places)
    return tuple(out)


def argwhere(a):
    found = nonzero(a)
    return stack(found).T if found and len(found[0]) else zeros((0, asarray(a).ndim), int64)


def count_nonzero(a, axis=None, *, keepdims=False):
    a = asarray(a)
    return (a if a.dtype.kind == "b" else _wide.nonzero(a)).sum(axis=axis, keepdims=keepdims)


# ---- one number, or one for each row ----------------------------------------------

def _whole_or(a):
    """a itself if it is an array, of a derived class or not; else a as an array."""
    return a if isinstance(a, ndarray) else asarray(a)


def _has_own(a, name):
    """Whether something that is no array has a method of this name, which NumPy's functions then call."""
    return not isinstance(a, _OURS) and type(a) not in _KNOWN and callable(getattr(a, name, None))


def _with_methods(a, name):
    """a, if it has the method of this name (an array, or anything that says it can do this itself); else a as an array."""
    return a if isinstance(a, _OURS) or not isinstance(a, (list, tuple)) and callable(getattr(a, name, None)) else asarray(a)


def _given_ones(**options):
    """The options that were given."""
    return {name: value for name, value in options.items() if value is not _NoValue}


def sum(a, axis=None, dtype=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The sum of all elements, or of those along axes."""
    if isinstance(a, _types.GeneratorType):
        raise TypeError("Calling np.sum(generator) is deprecated. Use np.sum(np.fromiter(generator)) or the python sum builtin instead.")
    return _with_methods(a, "sum").sum(axis=axis, dtype=dtype, out=out, **_given_ones(keepdims=keepdims, initial=initial, where=where))


def prod(a, axis=None, dtype=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The product of all elements, or of those along axes."""
    return _with_methods(a, "prod").prod(axis=axis, dtype=dtype, out=out, **_given_ones(keepdims=keepdims, initial=initial, where=where))


def min(a, axis=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The smallest of all elements, or of those along axes."""
    return _with_methods(a, "min").min(axis=axis, out=out, **_given_ones(keepdims=keepdims, initial=initial, where=where))


def max(a, axis=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The largest of all elements, or of those along axes."""
    return _with_methods(a, "max").max(axis=axis, out=out, **_given_ones(keepdims=keepdims, initial=initial, where=where))


def any(a, axis=None, out=None, keepdims=_NoValue, *, where=_NoValue):
    """Whether any element is true."""
    return _with_methods(a, "any").any(axis=axis, out=out, **_given_ones(keepdims=keepdims, where=where))


def all(a, axis=None, out=None, keepdims=_NoValue, *, where=_NoValue):
    """Whether all elements are true."""
    return _with_methods(a, "all").all(axis=axis, out=out, **_given_ones(keepdims=keepdims, where=where))


def mean(a, axis=None, dtype=None, out=None, keepdims=_NoValue, *, where=_NoValue):
    """The arithmetic mean."""
    return _with_methods(a, "mean").mean(axis=axis, dtype=dtype, out=out, **_given_ones(keepdims=keepdims, where=where))


def _freedom(ddof, correction):
    """ddof, which the array standard calls correction."""
    if correction is _NoValue:
        return ddof
    if ddof != 0:
        raise ValueError("ddof and correction can't be provided simultaneously.")
    return correction


def std(a, axis=None, dtype=None, out=None, ddof=0, keepdims=_NoValue, *, where=_NoValue, mean=_NoValue, correction=_NoValue):
    """The standard deviation."""
    return _with_methods(a, "std").std(axis=axis, dtype=dtype, out=out, ddof=_freedom(ddof, correction), **_given_ones(keepdims=keepdims, where=where, mean=mean))


def var(a, axis=None, dtype=None, out=None, ddof=0, keepdims=_NoValue, *, where=_NoValue, mean=_NoValue, correction=_NoValue):
    """The variance."""
    return _with_methods(a, "var").var(axis=axis, dtype=dtype, out=out, ddof=_freedom(ddof, correction), **_given_ones(keepdims=keepdims, where=where, mean=mean))


def argmin(a, axis=None, out=None, *, keepdims=_NoValue):
    """Where the smallest element is."""
    return _with_methods(a, "argmin").argmin(axis=axis, out=out, **_given_ones(keepdims=keepdims))


def argmax(a, axis=None, out=None, *, keepdims=_NoValue):
    """Where the largest element is."""
    return _with_methods(a, "argmax").argmax(axis=axis, out=out, **_given_ones(keepdims=keepdims))


def cumsum(a, axis=None, dtype=None, out=None):
    """The sums of each element and those before it."""
    return _with_methods(a, "cumsum").cumsum(axis=axis, dtype=dtype, out=out)


def cumprod(a, axis=None, dtype=None, out=None):
    """The products of each element and those before it."""
    return _with_methods(a, "cumprod").cumprod(axis=axis, dtype=dtype, out=out)


def ptp(a, axis=None, out=None, keepdims=_NoValue):
    """The largest less the smallest."""
    a = _whole_or(a)
    if type(a) is not ndarray and "ptp" in dir(type(a)):
        return a.ptp(axis=axis, out=out, **_given_ones(keepdims=keepdims))
    more = _given_ones(keepdims=keepdims)
    return subtract(a.max(axis=axis, **more), a.min(axis=axis, **more), out)


def reshape(a, /, shape, order="C", *, copy=None):
    """The same elements in another shape."""
    a = _with_methods(a, "reshape")
    return a.reshape(shape, order=order) if copy is None else a.reshape(shape, order=order, copy=copy)


def ravel(a, order="C"):
    """The elements in one row."""
    return asanyarray(a).ravel(order=order) if type(a) is not matrix else asarray(a).ravel(order=order)


def squeeze(a, axis=None):
    """Without the dimensions of one."""
    a = _with_methods(a, "squeeze")
    return a.squeeze() if axis is None else a.squeeze(axis=axis)


def swapaxes(a, axis1, axis2):
    """Two dimensions in each other's place."""
    return _with_methods(a, "swapaxes").swapaxes(axis1, axis2)


def argsort(a, axis=-1, kind=None, order=None, *, stable=None, descending=None):
    """The places of the elements in sorted order."""
    return _with_methods(a, "argsort").argsort(axis=axis, kind=kind, order=order, stable=stable, **({} if descending is None else {"descending": descending}))


def copy(a, order="K", subok=False):
    """A new array with the same elements."""
    return array(a, order=order, subok=subok, copy=True)


def transpose(a, axes=None):
    a = a if _has_own(a, "transpose") else _whole_or(a)
    return a.transpose() if axes is None else a.transpose(axes)


def _over_axes(a, work, axis, out, keepdims):
    """A statistic over several axes: work(a, axis, out) with those axes as the last one."""
    a = _whole_or(a)
    if axis is None:
        kept = (1,) * a.ndim
        result = work(a, None, None if keepdims and out is not None else out)
    else:
        axes = _lib.normalize_axis_tuple(axis, a.ndim)
        kept = tuple(1 if d in axes else n for d, n in enumerate(a.shape))
        inside = None if keepdims and out is not None else out
        if len(axes) == 1:
            result = work(a, axes[0], inside)
        else:
            rest = [d for d in range(a.ndim) if d not in axes]
            result = work(a.transpose(rest + sorted(axes)).reshape([a.shape[d] for d in rest] + [-1]), -1, inside)
    if keepdims:
        result = asanyarray(result).reshape(kept)
        if out is not None:
            out[...] = result
            return out
    return result


def _median(a, axis, out):
    """The middle of the elements in order; of an even number of them, the mean of the two in the middle."""
    n = a.size if axis is None else a.shape[axis]
    middle = [(n - 1) // 2] if n % 2 else [n // 2 - 1, n // 2]
    rows = partition(a, middle + ([-1] if a.dtype.kind in "fcmM" else []), axis=axis) if n else a.ravel() if axis is None else a
    if not rows.ndim:
        return rows.item()
    axis = 0 if axis is None else axis
    n = rows.shape[axis]
    index = [slice(None)] * rows.ndim
    index[axis] = slice(n // 2, n // 2 + 1) if n % 2 else slice(_b.max(n // 2 - 1, 0), n // 2 + 1)
    result = mean(rows[tuple(index)], axis=axis, out=out)
    if n and rows.dtype.kind in "fcmM" and rows.size:         # what is not a number is sorted to the end
        last = rows.take(-1, axis=axis)
        gone = isnan(last)
        gone = gone.filled(False) if hasattr(gone, "filled") else gone
        if gone.any():
            if isinstance(result, generic):
                return last
            copyto(result, last, where=gone)
    return result


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    """The middle of the elements in order, of all of them or along axes."""
    return _over_axes(a, _median, axis, out, keepdims)


def average(a, axis=None, weights=None, returned=False, *, keepdims=_NoValue):
    """The mean, of weighted elements when there are weights; with the sum of the weights when `returned`."""
    a = asanyarray(a)
    axis = None if axis is None else _lib.normalize_axis_tuple(axis, a.ndim, argname="axis")
    kept = _given_ones(keepdims=keepdims)
    if weights is None:
        result = whole = asanyarray(a.mean(axis, **kept))
        scale = whole.dtype.type(a.size / whole.size) if whole.size else whole.dtype.type(0)
        result = result if result.ndim or type(result) is not ndarray else result[()]
    else:
        weights = asanyarray(weights)
        if a.shape != weights.shape:
            if axis is None:
                raise TypeError("Axis must be specified when shapes of a and weights differ.")
            if weights.shape != tuple(a.shape[ax] for ax in axis):
                raise ValueError("Shape of weights must be consistent with shape of a along specified axis.")
            weights = weights.transpose(argsort(axis)).reshape([n if d in axis else 1 for d, n in enumerate(a.shape)])
        dt = result_type(a.dtype, weights.dtype, *(("f8",) if a.dtype.kind in "iub" else ()))
        scale = weights.sum(axis=axis, dtype=dt, **kept)
        if any(scale == 0.0):
            raise ZeroDivisionError("Weights sum to zero, can't be normalized")
        result = multiply(a, weights, dtype=dt).sum(axis, **kept) / scale
        whole = asanyarray(result)
    if not returned:
        return result
    if scale.shape != whole.shape:
        scale = broadcast_to(scale, whole.shape).copy()
    return result, scale


def _python_sort(a, axis=-1, kind=None, order=None, *, stable=None, descending=None):
    a = asarray(a)
    if axis is None:
        a, axis = a.ravel(), 0
    axis = _axes(axis, a.ndim)[0]
    if a.ndim > 1 and _turned(a, "K"):
        return _python_sort(a.T, a.ndim - 1 - axis, kind, order, stable=stable, descending=descending).T
    if a.dtype._t == 14:
        return a.copy() if not a.size else globals()["take_along_axis"](a, a.argsort(axis, kind, order, stable=stable, descending=descending), axis)
    _sort_options(kind, order, stable)
    if descending or a.dtype.kind == "c":
        return globals()["take_along_axis"](a, _argsorted(a, axis, _b.bool(descending)), axis)
    return _n_sort(a) if axis == a.ndim - 1 else _n_ordered(_n_sort(a.swapaxes(axis, -1)).swapaxes(axis, -1))


sort = _f_function(7, _python_sort)


def unique(a):
    a = sort(asarray(a).reshape(-1))
    if a.size < 2:
        return a
    new = a[1:] != a[:-1]
    if a.dtype.kind == "f":
        new &= ~isnan(a[:-1])           # what is not a number is kept once
    return concatenate([a[:1], a[1:][new]])


def searchsorted(a, v, side="left", sorter=None):
    a, values = asarray(a), asarray(v)
    if a.dtype._t == 14 or values.dtype._t == 14:
        return _wide.Methods.searchsorted(a, values, side, sorter)
    if a.ndim != 1:
        raise ValueError("object too deep for desired array" if a.ndim else "object of too small depth for desired array")
    if side not in ("left", "right"):
        raise ValueError(f"search side must be 'left' or 'right' (got {side!r})")
    if sorter is not None:
        a = a[asarray(sorter)]
    dt = result_type(a, v if isinstance(v, _OURS) else values)
    if dt.kind == "c" and (isnan(a).any() or isnan(values).any()):
        import bisect

        def by(z):                      # as sort has them: without nan, with one in the imaginary half, in the real one, in both
            return (z.real != z.real, z.imag != z.imag, *(0 if x != x else x for x in (z.real, z.imag)))
        row, find = [by(z) for z in a.tolist()], bisect.bisect_right if side == "right" else bisect.bisect_left
        found = array([find(row, by(z)) for z in values.reshape(-1).tolist()], dtype=int64).reshape(values.shape)
        return found if found.shape else _scalar_of(found)
    found = _n_find(_n_cast(a, dt._t), _n_cast(values, dt._t), 1 if side == "right" else 0)
    return found if found.shape else _scalar_of(found)


def allclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    return _b.bool(isclose(a, b, rtol, atol, equal_nan).all())


def isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    a, b = (x if isinstance(x, _OURS) or _is_number(x) else asarray(x) for x in (a, b))
    if not isinstance(b, _OURS):
        b = _b.float(b) if isinstance(b, _b.int) else b
    elif b.dtype.kind != "m":           # whole numbers are compared as floats, so that their distance does not wrap around
        b = b.astype(result_type(b, 1.0))
    close = less_equal(absolute(subtract(a, b)), add(atol, multiply(rtol, absolute(b)))) & isfinite(b) | equal(a, b)
    if equal_nan:
        close = close | (isnan(a) & isnan(b))
    return close if isinstance(close, _OURS) else bool_(close)


def array_equal(a1, a2, equal_nan=False):
    """Whether two arrays have one shape and equal elements; `equal_nan`: what is not a number equals itself."""
    try:
        a, b = asarray(a1), asarray(a2)
    except Exception:
        return False
    if a.shape != b.shape:
        return False
    if not equal_nan:
        return _b.bool(asanyarray(a == b).all())
    if a is b:
        return True
    if a.dtype.kind in "biuSU" and b.dtype.kind in "biuSU":
        return _b.bool(asarray(a == b).all())
    gone, other = isnan(a), isnan(b)
    return _b.bool((gone == other).all()) and _b.bool((a[~gone] == b[~gone]).all())


# ---- shapes ---------------------------------------------------------------------

def concatenate(arrays, axis=0, out=None, *, dtype=None, casting="same_kind"):
    """Arrays one after the other along an axis they have."""
    if isinstance(arrays, ndarray) and not arrays.ndim or _is_number(arrays):
        raise TypeError("The first input argument needs to be a sequence")
    given = arrays
    arrays = [asarray(a) for a in arrays]
    if not arrays:
        raise ValueError("need at least one array to concatenate")
    if out is not None and dtype is not None:
        raise TypeError("concatenate() only takes `out` or `dtype` as an argument, but both were provided.")
    weak = {i for i, a in enumerate(given) if _is_number(a)} if axis is None else ()
    if axis is None:
        arrays, axis = [a.ravel() for a in arrays], 0
    if not arrays[0].ndim:
        raise ValueError("zero-dimensional arrays cannot be concatenated")
    nd = arrays[0].ndim
    axis = _axes(axis, nd)[0]
    dims = list(arrays[0].shape)
    for i, a in enumerate(arrays):
        if a.ndim != nd:
            raise ValueError(f"all the input arrays must have same number of dimensions, but the array at index 0 has {nd} dimension(s) and the array at index {i} "
                             f"has {a.ndim} dimension(s)")
        for d in range(nd):
            if d != axis and a.shape[d] != dims[d]:
                raise ValueError(f"all the input array dimensions except for the concatenation axis must match exactly, but along dimension {d}, the array at index 0 "
                                 f"has size {dims[d]} and the array at index {i} has size {a.shape[d]}")
    dims[axis] = _b.sum(a.shape[axis] for a in arrays)
    if out is not None:
        if not isinstance(out, ndarray):
            raise TypeError("'out' must be an array")
        if out.ndim != nd:
            raise ValueError("Output array has wrong dimensionality")
        if list(out.shape) != dims:
            raise ValueError("Output array is the wrong shape")
        dt = out.dtype
    else:
        dt = result_type(*(given[i] if i in weak else a.dtype for i, a in enumerate(arrays))) if dtype is None else _dtype(dtype)
        if not dt.itemsize and dt.kind in "SU":
            dt = result_type(*(_wide.sized(dt, a) for a in arrays))
    for a in arrays:
        if a.dtype is not dt and not can_cast(a.dtype, dt, casting):
            raise TypeError(f"Cannot cast array data from {a.dtype!r} to {dt!r} according to the rule '{casting}'")
    if out is None:
        order = _shared_order(arrays)
        out = _new(dims, dt) if order is None else _new([dims[d] for d in order], dt).transpose(sorted(range(nd), key=order.__getitem__))
    at = 0
    for a in arrays:
        index = [slice(None)] * nd
        index[axis] = slice(at, at + a.shape[axis])
        out[tuple(index)] = a
        at += a.shape[axis]
    return out


def expand_dims(a, axis):
    """a with new dimensions of one."""
    a = _whole_or(a)
    axis = tuple(axis) if isinstance(axis, (tuple, list)) else (axis,)
    new = _axes(axis, a.ndim + len(axis))
    rest = iter(a.shape)
    return a.reshape([1 if d in new else next(rest) for d in range(a.ndim + len(new))])


def stack(arrays, axis=0, out=None, *, dtype=None, casting="same_kind"):
    """Arrays of one shape along a new axis."""
    arrays = [asanyarray(a) for a in arrays]
    if not arrays:
        raise ValueError("need at least one array to stack")
    if len({a.shape for a in arrays}) != 1:
        raise ValueError("all input arrays must have the same shape")
    axis = _axes(axis, arrays[0].ndim + 1)[0]
    return concatenate([expand_dims(a, axis) for a in arrays], axis, out, dtype=dtype, casting=casting)


def _tuple_of(tup):
    """What vstack and its like are given, which must be a sequence."""
    if not hasattr(type(tup), "__getitem__"):
        raise TypeError('arrays to stack must be passed as a "sequence" type such as list or tuple.')
    return tup


def vstack(tup, *, dtype=None, casting="same_kind"):
    """Arrays above one another."""
    return concatenate([atleast_2d(a) for a in _tuple_of(tup)], 0, dtype=dtype, casting=casting)


def hstack(tup, *, dtype=None, casting="same_kind"):
    """Arrays beside one another."""
    arrays = [atleast_1d(a) for a in _tuple_of(tup)]
    return concatenate(arrays, 0 if arrays and arrays[0].ndim == 1 else 1, dtype=dtype, casting=casting)


def column_stack(tup):
    """One-dimensional arrays as the columns of a table."""
    return concatenate([array(a, copy=None, subok=True, ndmin=2).T if ndim(a) < 2 else asanyarray(a) for a in _tuple_of(tup)], 1)


def _at_least(shaped):
    """atleast_1d and its like for several arrays: an array, or a tuple of them."""
    def fn(*arys):
        made = [shaped(asanyarray(a)) for a in arys]
        return made[0] if len(made) == 1 else tuple(made)
    return fn


atleast_1d = _at_least(lambda a: a if a.ndim else a.reshape(1))
atleast_2d = _at_least(lambda a: a if a.ndim >= 2 else a.reshape(1, -1) if a.ndim else a.reshape(1, 1))
atleast_1d.__name__, atleast_2d.__name__ = "atleast_1d", "atleast_2d"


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


def _axes(axis, nd, what=None):
    """One axis or several, as a list of places from 0; an error for one that is not there or is given twice."""
    given = [axis] if isinstance(axis, (_b.int, integer)) else list(axis)
    out = []
    for ax in given:
        ax = ax.__index__()
        if not -nd <= ax < nd:
            raise AxisError(ax, nd, what)
        out.append(ax % nd)
    if len(set(out)) != len(out):
        raise ValueError(f"repeated axis in `{what}` argument" if what else "repeated axis")
    return out


def moveaxis(a, source, destination):
    """a with some of its dimensions in other places."""
    a = _whole_or(a)
    source, destination = _axes(source, a.ndim, "source"), _axes(destination, a.ndim, "destination")
    if len(source) != len(destination):
        raise ValueError("`source` and `destination` arguments must have the same number of elements")
    order = [d for d in range(a.ndim) if d not in source]
    for to, was in sorted(zip(destination, source)):
        order.insert(to, was)
    return a.transpose(order)


def flip(a, axis=None):
    """a the other way round along some dimensions."""
    a = _whole_or(a)
    axes = range(a.ndim) if axis is None else _axes(axis, a.ndim)
    index = [slice(None)] * a.ndim
    for d in axes:
        index[d] = slice(None, None, -1)
    return a[tuple(index)]


def take(a, indices, axis=None, out=None, mode="raise"):
    """The elements, or the rows along an axis, at some places."""
    if type(a) is not ndarray and isinstance(a, ndarray):
        return a.take(indices, axis, out, mode)
    if _has_own(a, "take"):
        return a.take(indices, axis=axis, out=out, mode=mode)
    a, picks = asarray(a), asarray(indices)
    if picks.dtype.kind not in "iub" and not (not picks.size and isinstance(indices, (list, tuple))):
        raise TypeError(f"Cannot cast array data from {picks.dtype!r} to dtype('int64') according to the rule 'safe'")
    if picks.dtype.kind not in "iu":
        picks = picks.astype(int64)
    along = None if axis is None else _axes(axis, a.ndim or 1)[0]
    n = a.size if axis is None or not a.ndim else a.shape[along]
    if picks.size and not n:
        raise IndexError("cannot do a non-empty take from an empty axes.")
    if mode != "raise":
        if mode not in ("wrap", "clip"):
            raise ValueError(f"clipmode must be one of 'clip', 'raise', or 'wrap' (got {mode!r})")
        picks = (picks % n if mode == "wrap" else picks.clip(0, n - 1)) if n else picks
    if axis is None or not a.ndim:
        result = _rows(a.ravel(), picks.ravel()).reshape(picks.shape)
    else:
        result = _rows(moveaxis(a, along, 0), picks.ravel())
        result = moveaxis(result, 0, along)
        if picks.ndim != 1:
            result = result.reshape(a.shape[:along] + picks.shape + a.shape[along + 1:])
        elif along:
            result = _n_ordered(result) if result.dtype._t != 14 else result.copy()
    if out is not None:
        if not isinstance(out, ndarray) or out.shape != result.shape:
            raise ValueError("output array does not match result of ndarray.take")
        out[...] = result
        return out
    return result if result.shape else _scalar_of(result)


def repeat(a, repeats, axis=None):
    """Every element, or every row along an axis, so many times."""
    if _has_own(a, "repeat"):
        return a.repeat(repeats, axis=axis)
    a = _whole_or(a)
    if axis is None or not a.ndim and axis in (0, -1):
        a, axis = a.ravel(), 0
    axis = _axes(axis, a.ndim)[0]
    counts = asarray(repeats)
    if not counts.size and isinstance(repeats, (list, tuple)):
        counts = counts.astype(int64)
    if counts.dtype.kind not in "iub":
        raise TypeError(f"Cannot cast array data from {counts.dtype!r} to dtype('int64') according to the rule 'safe'")
    if counts.ndim > 1:
        raise ValueError("object too deep for desired array")
    n = a.shape[axis]
    if counts.size > 64:
        if counts.size != n:
            raise ValueError(f"operands could not be broadcast together with shape ({n},) ({counts.size},)")
        counts = ascontiguousarray(counts.reshape(-1), dtype=int64)
        if counts.min() < 0:
            raise ValueError("repeats may not contain negative values.")
        return a.take(_lib.spread(counts), axis)
    counts = counts.reshape(-1).tolist()
    if len(counts) == 1 and counts[0] >= 0:         # every row as often: a window that repeats each, copied
        dims, steps = list(a.shape), list(a.strides)
        wide = a._window(0, dims[:axis + 1] + counts + dims[axis + 1:], steps[:axis + 1] + [0] + steps[axis + 1:]).copy()
        return wide.reshape(dims[:axis] + [n * counts[0]] + dims[axis + 1:])
    if len(counts) == 1:
        counts = counts * n
    if len(counts) != n:
        raise ValueError(f"operands could not be broadcast together with shape ({n},) ({len(counts)},)")
    if counts and _b.min(counts) < 0:
        raise ValueError("repeats may not contain negative values.")
    if not n:
        return a.copy()
    ends = cumsum(array(counts, dtype=int64))
    return a.take(searchsorted(ends, arange(_b.int(ends[-1])), "right"), axis)


def tile(a, reps):
    reps = (reps,) if isinstance(reps, _b.int) or hasattr(type(reps), "__index__") and not getattr(reps, "ndim", 0) else tuple(reps)
    if isinstance(a, ndarray) and _b.all(r == 1 for r in reps):
        return array(a, copy=True, subok=True, ndmin=len(reps))
    a = asarray(a)
    a = a.reshape((1,) * (len(reps) - a.ndim) + a.shape)
    reps = (1,) * (a.ndim - len(reps)) + reps
    for d, r in enumerate(reps):
        made = concatenate([a] * r, d) if r > 1 else a if r else a[(slice(None),) * d + (slice(0),)]
        a = made if made.dtype is a.dtype else made.astype(a.dtype)         # the order of the bytes stays
    return ascontiguousarray(a)


def shape(a):
    return a.shape if isinstance(a, _OURS) else asarray(a).shape


def size(a, axis=None):
    """How many elements there are, in all or along axes."""
    a = _whole_or(a)
    return a.size if axis is None else _math.prod(a.shape[d] for d in _axes(axis, a.ndim))


def ndim(a):
    return asarray(a).ndim


# ---- matrices -------------------------------------------------------------------

def _multiply_into(a, b):
    """a @= b, whose result must be of a's shape."""
    b = asarray(b)
    if ndim(b) == 1:
        raise ValueError("inplace matrix multiplication requires the first operand to have at least one and the second at least two dimensions.")
    return matmul(a, b, out=a)


def _multiplied(a, b):
    """The matrix product, the way BLAS adds up its numbers for floats."""
    if a.dtype._t == 14 or b.dtype._t == 14:
        return _wide.multiplied(a, b)
    if a.ndim == b.ndim == 2 and a.dtype is b.dtype and a.dtype._t in (_F4, _F8) and _b.min(*a.shape, *b.shape) > 1:
        done = _n_matmul(a, b)
        if done is not None:
            return done
    return linalg.matmul(a, b) if linalg._blas_kind(a, b) is not None else _plain_product(a, b)


def _plain_product(a, b):
    """The matrix product of numbers BLAS does not multiply."""
    dt = result_type(a.dtype, b.dtype)
    left, right = a.ndim == 1, b.ndim == 1
    a, b = a.reshape(1, -1) if left else a, b.reshape(-1, 1) if right else b
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(f"matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size {b.shape[-2]} is different from {a.shape[-1]})")
    work = _D[_F4] if dt.name == "float16" else dt
    a, b = a if a.dtype is work else a.astype(work), b if b.dtype is work else b.astype(work)
    ahead = broadcast_shapes(a.shape[:-2], b.shape[:-2])
    x, y = _stretch(a, ahead + a.shape[-2:]), _stretch(b, ahead + b.shape[-2:])
    if work.kind in "fc":
        done = _new(ahead + (a.shape[-2], b.shape[-1]), work)
        if _f_products(done, x, y):
            _f_products(done, _f_cast(x, work._t), _f_cast(y, work._t))
    else:               # whole numbers: each product of a row and a column, added up as that kind of number
        done = _f_reduce(6 if work.kind == "b" else 1, x[..., None, :] * y.swapaxes(-1, -2)[..., None, :, :], 1 << (len(ahead) + 2), 0, work._t)
    if done.dtype is not dt:
        done = done.astype(dt)
    if left:
        done = done.reshape(done.shape[:-2] + done.shape[-1:])
    if right:
        done = done.reshape(done.shape[:-1])
    return done if done.shape else _scalar_of(done)


def _stretch(a, dims):
    """a as a window of a larger shape, its dimensions of one repeated without a copy."""
    if a.shape == tuple(dims):
        return a
    extra = len(dims) - a.ndim
    steps = [0] * extra + [0 if n == 1 and dims[extra + d] != 1 else st for d, (n, st) in enumerate(zip(a.shape, a.strides))]
    return a._window(0, dims, steps)


def dot(a, b, out=None):
    """The product of rows with columns: of vectors a number, of tables their matrix product."""
    a, b = asarray(a), asarray(b)
    if (a.dtype.kind == "m" or b.dtype.kind == "m") and a.ndim and b.ndim:
        return _given(_wide.dot_of_times(a, b), None, out)
    if not a.ndim or not b.ndim:
        result = multiply(a, b)
    else:
        n, at = a.shape[-1], _b.max(0, b.ndim - 2)
        if b.shape[at] != n:
            shapes = [f"({','.join(map(str, x.shape))}{',' if x.ndim == 1 else ''})" for x in (a, b)]
            raise ValueError(f"shapes {shapes[0]} and {shapes[1]} not aligned: {n} (dim {a.ndim - 1}) != {b.shape[at]} (dim {at})")
        small = a.ndim <= 2 and b.ndim <= 2
        if small and linalg._blas_kind(a, b) is not None:
            result = linalg._dot(a, b)
        elif small:
            result = _multiplied(a, b)
        else:
            columns = b if b.ndim == 1 else b.swapaxes(-1, -2)
            ahead = a.reshape(a.shape[:-1] + (1,) * (columns.ndim - 1) + (1, n))
            result = asarray(_multiplied(ahead, columns[..., None]))[..., 0, 0]
    if out is None:
        return result
    result = asarray(result)
    if not isinstance(out, ndarray) or out.dtype != result.dtype or out.shape != result.shape or not out.flags.c_contiguous:
        raise ValueError("output array is not acceptable (must have the right datatype, number of dimensions, and be a C-Array)")
    out[...] = result
    return out


def inner(a, b, /):
    """The product of the last dimensions of a and b."""
    a, b = asarray(a), asarray(b)
    if a.ndim and b.ndim and a.shape[-1] != b.shape[-1]:
        shapes = [f"({','.join(map(str, x.shape))}{',' if x.ndim == 1 else ''})" for x in (a, b)]
        raise ValueError(f"shapes {shapes[0]} and {shapes[1]} not aligned: {a.shape[-1]} (dim {a.ndim - 1}) != {b.shape[-1]} (dim {b.ndim - 1})")
    return dot(a, b.swapaxes(-1, -2) if b.ndim > 1 else b)


def outer(a, b, out=None):
    """Every number of a with every number of b."""
    return multiply(asarray(a).reshape(-1, 1), asarray(b).reshape(1, -1), out)


def trace(a, offset=0, axis1=0, axis2=1, dtype=None, out=None):
    """The sum of a diagonal."""
    return (a if isinstance(a, ndarray) else asarray(a)).trace(offset, axis1, axis2, dtype, out)


# ---- random numbers -------------------------------------------------------------
# NumPy's own generators and distributions, draw for draw: see _rng.py.

from . import _rng as random       # noqa: E402

random._np = _sys.modules[__name__]
random._make = lambda flat, dims, name: array(flat, dtype=name).reshape(dims)
_sys.modules[__name__ + ".random"] = random
random._go_native(_f_draw_method)
random._faster = lambda: random._go_faster(_ct.PyDLL(_accel.load(_os.path.join(_here, "_draws.py"))._lib._name), _dll, _f_draw_method)     # when the first generator is made


# ---- what NumPy itself answers ---------------------------------------------------

try:
    import numpy as _real
except ImportError:
    _real = None


def _to_real(x):
    if isinstance(x, ndarray):
        return _real.array(x)               # through the memory the array shows
    if isinstance(x, generic):
        return _real.array(x)[()]
    if isinstance(x, (list, tuple)):
        return type(x)(_to_real(v) for v in x)
    if isinstance(x, dtype):
        return _real.dtype(x.name)
    if isinstance(x, type) and x in dtype._specs:
        return getattr(_real, dtype._specs[x].name)
    return x


def _real_index(index):
    return tuple(_to_real(p) for p in index) if isinstance(index, tuple) else _to_real(index)


def _from_real(x):
    if _real is not None and isinstance(x, _real.ndarray):
        if x.dtype.name in dtype._specs:
            return _from_buffer(_real.ascontiguousarray(x)) if x.size else zeros(x.shape, x.dtype.name)
        return x                    # strings, objects, dates: NumPy's own array
    if _real is not None and isinstance(x, _real.generic):
        return _scalar_of(_from_buffer(_real.asarray(x))) if x.dtype.name in dtype._specs else x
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
    if name in ("recarray", "record"):
        return getattr(rec, name)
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


# ---- the rest of NumPy's functions, written on the ones above --------------------------------

from . import _lib      # noqa: E402 (it imports this module, which by now has what it needs)
from . import _more     # noqa: E402
from ._more import (as_strided as _as_strided, asmatrix, common_type, isdtype, isfortran, memmap, mintypecode, require, typename, bmat, broadcast, broadcast_arrays, broadcast_to, flatiter, fromfile,     # noqa: E402, F401
                    matrix, may_share_memory, shares_memory)

_OWN = {"real", "imag", "signbit", "copysign", "fmod", "cbrt", "exp2", "arcsinh", "arccosh", "arctanh", "fmax", "fmin", "nextafter",
        "left_shift", "right_shift", "invert", "conj", "conjugate", "bitwise_not", "bitwise_invert", "bitwise_left_shift",
        "bitwise_right_shift", "pow", "acos", "asin", "atan", "atan2", "acosh", "asinh", "atanh",      # these have native loops here
        "ptp"}
for _name in _lib.__all__:
    if _name not in _OWN:
        globals()[_name] = getattr(_lib, _name)


from . import _ufuncs       # noqa: E402

frompyfunc = _ufuncs.frompyfunc
_ufuncs.describe(ufunc)
_UFUNCS.update(_ufuncs.make())
globals().update({_name: _uf for _name, _uf in _UFUNCS.items() if _name in ("matmul", "vecdot", "matvec", "vecmat", "heaviside", "deg2rad", "rad2deg", "degrees",
                  "radians", "gcd", "lcm", "modf", "frexp", "ldexp", "logaddexp", "logaddexp2", "float_power", "spacing", "bitwise_count", "isnat", "divmod")})


# ---- what is asked for most, without any Python in between -------------------------------------
# _front.py has these functions natively, for the plain cases; the ones above do the rest.

_NATIVE = ("sum", "mean", "prod", "min", "max", "any", "all", "argmin", "argmax", "std", "var", "cumsum", "cumprod", "argsort", "reshape", "ravel", "copy",
           "transpose", "clip", "zeros", "empty", "ones", "full", "zeros_like", "empty_like", "ones_like", "arange", "linspace", "where", "concatenate",
           "stack", "take", "searchsorted", "nonzero", "unique", "dot", "array")
for _i, _name in enumerate(_NATIVE):
    globals()[_name] = _f_native(_i, globals()[_name])
concat = concatenate


from . import _wide     # noqa: E402 (the dtypes that are not native numbers; over what is above)
from ._wide import bytes_, character, clongdouble, datetime64, dtypes, flexible, longdouble, object_, str_, timedelta64, void       # noqa: E402, F401
from . import _files      # noqa: E402
from ._dates import (busday_count, busday_offset, busdaycalendar, datetime_as_string, datetime_data, is_busday)       # noqa: E402, F401
from ._files import fromregex, fromstring, genfromtxt, load, loadtxt, save, savez, savez_compressed       # noqa: E402, F401

_sys.modules[__name__ + ".dtypes"] = dtypes
typecodes = {"Character": "c", "Integer": "bhilqnp", "UnsignedInteger": "BHILQNP", "Float": "efdg", "Complex": "FDG", "AllInteger": "bBhHiIlLqQnNpP",
             "AllFloat": "efdgFDG", "Datetime": "Mm", "All": "?bhilqnpBHILQNPefdgFDGSUVOMm"}
sctypeDict = {name: getattr(_wide, name, None) or globals()[name] for name in (
    "bool_", "byte", "bytes_", "cdouble", "clongdouble", "complex128", "complex64", "csingle", "datetime64", "double", "float16", "float32", "float64", "half", "int16",
    "int32", "int64", "int8", "int_", "intc", "intp", "long", "longdouble", "longlong", "object_", "short", "single", "str_", "timedelta64", "ubyte", "uint", "uint16",
    "uint32", "uint64", "uint8", "uintc", "uintp", "ulong", "ulonglong", "ushort", "void")}
sctypeDict.update(bool=bool_, bytes=bytes_, complex=complex128, float=float64, int=int_, object=object_, str=str_, unicode=str_)
_sctypes = {"int": [int8, int16, int32, int64], "uint": [uint8, uint16, uint32, uint64], "float": [float16, float32, float64, longdouble],
            "complex": [complex64, complex128, clongdouble], "others": [bool_, object_, bytes_, str_, void]}
ScalarType = (_b.int, _b.float, complex, _b.bool, _b.bytes, str, memoryview, bool_, complex64, complex128, clongdouble, float16, float32, float64, longdouble, int8, int16,
              int32, int64, longlong, datetime64, timedelta64, object_, bytes_, str_, uint8, uint16, uint32, uint64, ulonglong, void)


# ---- the methods above are put on the types --------------------------------------------------

def _for_derived(name, method):
    """A method of ndarray that gives instances of a derived class when called on one."""
    @_functools.wraps(method)
    def either(self, *args, **kwargs):
        return method(self, *args, **kwargs) if type(self) is ndarray else _as_derived(self, name, *args, **kwargs)
    return either


def _by_kind(method, wide):
    """A method that is done another way for the elements _wide.py knows."""
    @_functools.wraps(method)
    def either(self, *args, **kwargs):
        return (method if self.dtype._t != 14 else wide)(self, *args, **kwargs)
    return either


_SKIP = ("__dict__", "__weakref__", "__module__", "__doc__", "__qualname__", "__firstlineno__", "__static_attributes__")
_NATIVE_METHODS = ("sum", "mean", "prod", "min", "max", "any", "all", "argmin", "argmax", "std", "var", "astype", "copy", "reshape", "ravel", "flatten",
                   "transpose", "clip", "cumsum", "cumprod", "argsort")
for _name, _value in (*vars(_Methods).items(), *vars(_wide.Methods).items()):
    if isinstance(_value, _types.FunctionType) and _value.__code__.co_argcount and not _value.__code__.co_posonlyargcount:
        _value.__code__ = _value.__code__.replace(co_posonlyargcount=1)         # self is given by its place only
for _name, _value in vars(_Methods).items():
    if _name not in _SKIP and _name not in _NATIVE_METHODS:         # those the types have natively; Python's are their fallback
        if _name in vars(_wide.Methods):
            _value = _by_kind(_value, vars(_wide.Methods)[_name])
        setattr(ndarray, _name, _for_derived(_name, _value) if _name in _REDUCTIONS or _name in _SAME_CLASS else _value)
        if _name not in ("__iter__", "__contains__"):
            setattr(generic, _name, _value)
for _name, _value in vars(_Scalars).items():
    if _name not in _SKIP:
        setattr(generic, _name, _value)
bool = bool_


# numpy.linalg and numpy.fft: over this module, so they come when it has all it needs
from . import _fft as fft, _linalg as linalg        # noqa: E402

_sys.modules[__name__ + ".linalg"], _sys.modules[__name__ + ".fft"] = linalg, fft


class _Late(_types.ModuleType):
    """numpy.ma and other large parts: read when something in them is first asked for."""

    def __init__(self, name, file, part=None):
        super().__init__(f"{__name__}.{name}")
        self.__dict__.update(_file=file, _part=part, __path__=[])

    def __getattr__(self, name):
        if name.startswith("__") and name not in ("__all__", "__version__"):
            raise AttributeError(name)
        module = _importlib.import_module(f"{__package__}.{self._file}")
        module = module if self._part is None else getattr(module, self._part)
        found = getattr(module, name)
        if self.__name__ in _sys.modules:
            self.__dict__.update({k: v for k, v in vars(module).items() if not k.startswith("__")})
        return found

    def __dir__(self):
        module = _importlib.import_module(f"{__package__}.{self._file}")
        return dir(module if self._part is None else getattr(module, self._part))


# ---- functions that other types may have their own version of: __array_function__ ----------------------

_OWN_VERSION = """all allclose amax amin angle any append apply_along_axis apply_over_axes argmax argmin argpartition argsort argwhere around array2string
array_equal array_equiv array_repr array_split array_str astype atleast_1d atleast_2d atleast_3d average bincount block broadcast_arrays broadcast_to busday_count
busday_offset can_cast choose clip column_stack common_type compress concat concatenate convolve copy copyto corrcoef correlate count_nonzero cov cross cumprod
cumsum cumulative_prod cumulative_sum datetime_as_string delete diag diag_indices_from diagflat diagonal diff digitize dot dsplit dstack ediff1d einsum einsum_path
empty_like expand_dims extract fill_diagonal fix flatnonzero flip fliplr flipud full_like geomspace gradient histogram histogram2d histogram_bin_edges histogramdd
hsplit hstack i0 imag inner insert interp intersect1d is_busday isclose iscomplex iscomplexobj isin isneginf isposinf isreal isrealobj ix_ kron lexsort linspace
logspace matrix_transpose max may_share_memory mean median meshgrid min min_scalar_type moveaxis nan_to_num nanargmax nanargmin nancumprod nancumsum nanmax nanmean
nanmedian nanmin nanpercentile nanprod nanquantile nanstd nansum nanvar ndim nonzero ones_like outer packbits pad partition percentile permute_dims piecewise place
poly polyadd polyder polydiv polyfit polyint polymul polysub polyval prod ptp put put_along_axis putmask quantile ravel ravel_multi_index real real_if_close repeat
reshape resize result_type roll rollaxis roots rot90 round save savetxt savez savez_compressed searchsorted select setdiff1d setxor1d shape shares_memory sinc size
sort sort_complex split squeeze stack std sum swapaxes take take_along_axis tensordot tile trace transpose trapezoid tril tril_indices_from trim_zeros triu
triu_indices_from union1d unique unique_all unique_counts unique_inverse unique_values unpackbits unravel_index unstack unwrap vander var vdot vsplit vstack where
zeros_like""".split()


def _open_to_others(name, function):
    """A function of the module as one that looks whether an argument has its own version of it."""
    python = getattr(function, "__self__", None)
    python = python if isinstance(python, _types.FunctionType) else function         # what a native function leaves the rest to
    return _n_function(function, {"__name__": name, "__qualname__": name, "__module__": __name__, "__doc__": function.__doc__, "__wrapped__": python})


def amin(a, axis=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """np.min under its old name."""
    return min(a, axis, out, **_given_ones(keepdims=keepdims, initial=initial, where=where))


def amax(a, axis=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """np.max under its old name."""
    return max(a, axis, out, **_given_ones(keepdims=keepdims, initial=initial, where=where))


type(_n_function(len, {})).__repr__ = lambda self: f"<function {self.__name__} at {id(self):#x}>"
for _name in _OWN_VERSION:
    if _name in globals():
        globals()[_name] = _open_to_others(_name, globals()[_name])


def einsum_path(*operands, optimize="greedy", einsum_call=False):
    """The order in which einsum would best join its operands, and a text about it."""
    return lib.einsum_path(*operands, optimize=optimize, einsum_call=einsum_call)


little_endian = True
testing, polynomial, ma, rec = _Late("testing", "_testing"), _Late("polynomial", "_polynomial"), _Late("ma", "_ma"), _Late("rec", "_records")
strings, char, lib = _Late("strings", "_strings"), _Late("char", "_char"), _Late("lib", "_library")
emath, typing = _Late("emath", "_library", "scimath"), _Late("typing", "_library", "typing")
for _part in (testing, polynomial, ma, rec, strings, char, lib, emath, typing, *(
        _Late(f"lib.{_name}", "_library", _name) for _name in ("stride_tricks", "npyio", "array_utils", "mixins", "format", "recfunctions", "scimath", "introspect"))):
    _sys.modules[_part.__name__] = _part

__version__ = "2.5.5+party"         # the NumPy this follows (programs ask)
