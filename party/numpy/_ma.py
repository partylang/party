"""party.numpy.ma: arrays some of whose elements are masked, that is, missing or not to be used.

A MaskedArray is an ndarray that has, beside its own memory, a `_mask`: an array of booleans of the same shape that is true
where an element is masked, or `nomask` when nothing is. For records the mask is a record too, with a boolean for each field.
What is left in the data under the mask, and which results share their mask with what they came from, is as in numpy.ma.
"""
import builtins as _b
import collections.abc as _abc
import contextlib as _contextlib
import copy as _copy
import functools as _functools
import inspect as _inspect
import itertools as _itertools
import math as _math
import operator as _operator
import os as _os
import warnings as _warnings

if _os.environ.get("PARTY_NUMPY_LIB_ON") == "numpy":
    import numpy as np            # for checking the logic of this file against NumPy itself
else:
    import party.numpy as np      # what it runs on in the cup

__all__ = [
    "MAError", "MaskError", "MaskType", "MaskedArray", "abs", "absolute", "add", "all", "allclose", "allequal",
    "alltrue", "amax", "amin", "angle", "anom", "anomalies", "any", "append", "arange", "arccos", "arccosh", "arcsin",
    "arcsinh", "arctan", "arctan2", "arctanh", "argmax", "argmin", "argsort", "around", "array", "asanyarray",
    "asarray", "bitwise_and", "bitwise_or", "bitwise_xor", "bool_", "ceil", "choose", "clip", "common_fill_value",
    "compress", "compressed", "concatenate", "conjugate", "convolve", "copy", "correlate", "cos", "cosh", "count",
    "cumprod", "cumsum", "default_fill_value", "diag", "diagonal", "diff", "divide", "empty", "empty_like", "equal",
    "exp", "expand_dims", "fabs", "filled", "fix_invalid", "flatten_mask", "floor", "floor_divide", "fmod",
    "frombuffer", "fromfunction", "getdata", "getmask", "getmaskarray", "greater", "greater_equal", "harden_mask",
    "hypot", "identity", "ids", "indices", "inner", "innerproduct", "isMA", "isMaskedArray", "is_mask", "is_masked",
    "isarray", "left_shift", "less", "less_equal", "log", "log10", "log2", "logical_and", "logical_not", "logical_or",
    "logical_xor", "make_mask", "make_mask_descr", "make_mask_none", "mask_or", "masked", "masked_array",
    "masked_equal", "masked_greater", "masked_greater_equal", "masked_inside", "masked_invalid", "masked_less",
    "masked_less_equal", "masked_not_equal", "masked_object", "masked_outside", "masked_print_option",
    "masked_singleton", "masked_values", "masked_where", "max", "maximum", "maximum_fill_value", "mean", "min",
    "minimum", "minimum_fill_value", "mod", "multiply", "ndim", "negative", "nomask", "nonzero", "not_equal", "ones",
    "ones_like", "outer", "outerproduct", "power", "prod", "product", "ptp", "put", "putmask", "ravel", "remainder",
    "repeat", "reshape", "resize", "right_shift", "round", "round_", "set_fill_value", "shape", "sin",
    "sinh", "size", "soften_mask", "sometrue", "sort", "sqrt", "squeeze", "std", "subtract", "sum", "swapaxes", "take",
    "tan", "tanh", "trace", "transpose", "true_divide", "var", "where", "zeros", "zeros_like",
    "apply_along_axis", "apply_over_axes", "atleast_1d", "atleast_2d", "atleast_3d", "average", "clump_masked",
    "clump_unmasked", "column_stack", "compress_cols", "compress_nd", "compress_rowcols", "compress_rows",
    "count_masked", "corrcoef", "cov", "diagflat", "dot", "dstack", "ediff1d", "flatnotmasked_contiguous",
    "flatnotmasked_edges", "hsplit", "hstack", "isin", "in1d", "intersect1d", "mask_cols", "mask_rowcols", "mask_rows",
    "masked_all", "masked_all_like", "median", "mr_", "ndenumerate", "notmasked_contiguous", "notmasked_edges",
    "polyfit", "row_stack", "setdiff1d", "setxor1d", "stack", "unique", "union1d", "vander", "vstack",
]

MaskType = bool_ = np.bool_
nomask = np.False_              # the mask of an array with nothing masked


class _Missing:
    def __repr__(self):
        return "<no value>"


_NoValue = getattr(np, "_NoValue", None) or _Missing()      # the default of arguments for which None means something


class MAError(Exception):
    """Something masked arrays cannot do."""


class MaskError(MAError):
    """A mask that does not fit, or a masked element used as a number."""


class MaskedArrayFutureWarning(FutureWarning):
    """A default that will change."""


def _quiet():
    """No floating-point warnings inside the block."""
    errstate = vars(np).get("errstate")
    return errstate(all="ignore") if errstate else _contextlib.nullcontext()


def _axes_of(axis, ndim):
    """An axis or several, as a tuple of numbers from 0."""
    out = []
    for ax in axis if isinstance(axis, (tuple, list)) else (axis,):
        ax = _operator.index(ax)
        if not -ndim <= ax < ndim:
            raise np.exceptions.AxisError(ax, ndim)
        out.append(ax % ndim)
    if len(set(out)) != len(out):
        raise ValueError("repeated axis")
    return tuple(out)


def _given(keepdims):
    return {} if keepdims is _NoValue else {"keepdims": keepdims}


# ---------------------------------------------------------------- data, masks and fill values

def isMaskedArray(x):
    """Whether x is a MaskedArray."""
    return isinstance(x, MaskedArray)


isarray = isMA = isMaskedArray


def getdata(a, subok=True):
    """The data of a masked array, masked elements included; anything else as an array."""
    data = a._data if isinstance(a, MaskedArray) else getattr(a, "_data", None)
    if data is None:
        data = np.array(a, copy=None, subok=subok)
    return data if subok or type(data) is np.ndarray else data.view(np.ndarray)


def getmask(a):
    """The mask, or nomask."""
    return getattr(a, "_mask", nomask)


def getmaskarray(arr):
    """The mask as an array, even when nothing is masked."""
    mask = getmask(arr)
    return make_mask_none(np.shape(arr), getattr(arr, "dtype", None)) if mask is nomask else mask


get_data, get_mask = getdata, getmask


def is_mask(m):
    """Whether m is an array of booleans."""
    try:
        return m.dtype.type is MaskType
    except AttributeError:
        return False


def is_masked(x):
    """Whether x has masked elements."""
    m = getmask(x)
    return m is not nomask and bool(m.any())


def _with_fields_as(dt, kind):
    """A record dtype with the same fields, each of another dtype."""
    if dt.names is not None:
        fields = []
        for name in dt.names:
            field = dt.fields[name]
            fields.append(((field[2], name) if len(field) > 2 else name, _with_fields_as(field[0], kind)))
        made = np.dtype(fields)
    elif dt.subdtype:
        made = np.dtype((_with_fields_as(dt.subdtype[0], kind), dt.subdtype[1]))
    else:
        made = np.dtype(kind)
    return dt if made == dt else made


def make_mask_descr(ndtype):
    """The dtype of the mask of an array of this dtype."""
    return _with_fields_as(np.dtype(ndtype), MaskType)


def make_mask_none(newshape, dtype=None):
    """A mask with nothing masked."""
    return np.zeros(newshape, dtype=MaskType if dtype is None else make_mask_descr(dtype))


def _shrink_mask(m):
    return m if m.dtype.names is not None or m.any() else nomask


def make_mask(m, copy=False, shrink=True, dtype=MaskType):
    """Something true and false as a mask; nomask if nothing is masked and `shrink`."""
    if m is nomask:
        return nomask
    dtype = make_mask_descr(dtype)
    if isinstance(m, np.ndarray) and m.dtype.names is not None and dtype == np.bool_:
        return np.ones(m.shape, dtype=dtype)
    result = np.array(filled(m, True), copy=True if copy else None, dtype=dtype, subok=True)
    return _shrink_mask(result) if shrink else result


def mask_or(m1, m2, copy=False, shrink=True):
    """The mask that is true where either is."""
    if m1 is nomask or m1 is False:
        return make_mask(m2, copy=copy, shrink=shrink)
    if m2 is nomask or m2 is False:
        return make_mask(m1, copy=copy, shrink=shrink)
    if m1 is m2 and is_mask(m1):
        return _shrink_mask(m1) if shrink else m1
    types = [getattr(m, "dtype", None) for m in (m1, m2)]
    if types[0] != types[1]:
        raise ValueError(f"Incompatible dtypes '{types[0]}'<>'{types[1]}'")
    if types[0].names is not None:
        both = np.empty_like(m1)
        _fields_or(m1, m2, both)
        return both
    return make_mask(np.logical_or(m1, m2), copy=copy, shrink=shrink)


def _fields_or(a, b, out):
    """a | b for records of booleans, field by field."""
    for name in a.dtype.names:
        if a[name].dtype.names is not None:
            _fields_or(a[name], b[name], out[name])
        else:
            np.logical_or(a[name], b[name], out[name])


def _flat_items(items):
    """The items of nested sequences, one after the other; text is an item."""
    for x in items:
        if hasattr(x, "__iter__") and not isinstance(x, (str, bytes)):
            yield from _flat_items(x)
        else:
            yield x


def flatten_mask(mask):
    """The mask, of records too, as one row."""
    def fields(m):
        return [fields(m[name]) for name in m.dtype.names] if m.dtype.names is not None else m
    found = fields(np.asarray(mask))
    return np.array(list(_flat_items(found)) if isinstance(found, list) else found.ravel(), dtype=bool)


def flatten_structured_array(a):
    """An array of records as one with a column for each field."""
    a = np.asanyarray(a)
    rows = a.ravel()
    if isinstance(rows, MaskedArray):
        out = np.array([tuple(_flat_items(d.item())) for d in rows._data]).view(MaskedArray)
        out._mask = np.array([tuple(_flat_items(d.item())) for d in getmaskarray(rows)])
    else:
        out = np.array([tuple(_flat_items(d.item())) for d in rows])
    return out.reshape(a.shape + out.shape[1:]) if a.ndim > 1 else out


def _either(a, b):
    """The elements masked in a or in b, as their results have them: nomask when neither has a mask."""
    ma, mb = getmask(a), getmask(b)
    if ma is nomask and mb is nomask:
        return nomask
    return np.logical_or(getmaskarray(a), getmaskarray(b))


_DEFAULT_FILL = {"b": True, "c": 1e20 + 0j, "f": 1e20, "i": 999999, "u": 999999, "O": "?", "S": b"N/A", "U": "N/A", "V": b"???"}


def _dtype_of(obj):
    return obj if isinstance(obj, np.dtype) else obj.dtype if hasattr(obj, "dtype") else np.asanyarray(obj).dtype


def _fill_of(dt, rule):
    """A fill value for a dtype by a rule for plain ones, applied to each field of a record."""
    if dt.names is not None:
        values = [np.array(_fill_of(dt[name], rule)) for name in dt.names]
        values = [v.astype(dt[n]) if dt[n].kind == "M" and v.dtype.kind in "iu" else v for v, n in zip(values, dt.names)]
        return np.array(tuple(values), dtype=dt)[()]
    if dt.subdtype:
        return np.full(dt.subdtype[1], _fill_of(dt.subdtype[0], rule))
    return rule(dt)


def _default_of(dt):
    if dt.kind in "mM":
        return dt.type("NaT", np.datetime_data(dt)) if np.datetime_data(dt)[0] != "generic" else "?"
    return _DEFAULT_FILL.get(dt.kind, "?")


def default_fill_value(obj):
    """What masked elements of such an array, dtype or number are filled with unless it is said otherwise."""
    return _fill_of(_dtype_of(obj), _default_of)


def _extreme(obj, largest):
    def rule(dt):
        if dt.kind == "b":
            return int(largest)
        if dt.kind in "mM":
            return 2 ** 63 - 1 if largest else -2 ** 63 + 1
        if dt.kind in "iu":
            info = np.iinfo(dt)
            return int(info.max if largest else info.min)
        if dt.kind not in "fc":
            return None
        end = np.inf if largest else -np.inf
        return complex(end, end) if dt.kind == "c" else end
    return _fill_of(_dtype_of(obj), rule)


def minimum_fill_value(obj):
    """The largest value of the dtype: filled with it, masked elements never are the minimum."""
    return _extreme(obj, True)


def maximum_fill_value(obj):
    """The smallest value of the dtype: filled with it, masked elements never are the maximum."""
    return _extreme(obj, False)


def _check_fill_value(fill_value, dt):
    """A fill value as an array of no dimensions of the dtype; the default keeps its own."""
    dt = np.dtype(dt)
    if fill_value is None:
        fill_value = default_fill_value(dt)
        fill_value = np.uint64(fill_value) if dt.kind == "u" else fill_value
    elif dt.names is not None:
        if isinstance(fill_value, (np.ndarray, np.void)):
            try:
                fill_value = np.asarray(fill_value, dtype=dt)
            except ValueError as e:
                raise ValueError(f"Unable to transform {fill_value} to dtype {dt}") from e
        else:
            fill_value = np.array(_record_fill(np.asarray(fill_value, dtype=object), dt), dtype=dt)
    elif isinstance(fill_value, str) and dt.char not in "OSTVU":
        raise TypeError(f"Cannot set fill value of string with array of dtype {dt}")
    else:
        try:
            fill_value = np.asarray(fill_value, dtype=dt)
        except (OverflowError, ValueError) as e:
            raise TypeError(f"Cannot convert fill_value {fill_value} to dtype {dt}") from e
    return np.array(fill_value)


def _record_fill(values, dt):
    """A tuple of fill values for the fields of a record out of some values, used over and over."""
    out = []
    for value, name in zip(np.resize(values, len(dt.names)), dt.names):
        kind = dt[name].subdtype[0] if dt[name].subdtype else dt[name]
        out.append(tuple(_record_fill(value, kind)) if kind.names is not None else np.array(value, dtype=kind).item())
    return tuple(out)


def _fitting_fill(fill, dt):
    """A fill value as another dtype, None when it does not fit."""
    try:
        with np.errstate(invalid="raise"):
            return _check_fill_value(fill, dt)
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        return None


def set_fill_value(a, fill_value):
    """Set a's fill value, if it is a masked array."""
    if isinstance(a, MaskedArray):
        a.fill_value = fill_value


def get_fill_value(a):
    """a's fill value, or the default of its dtype."""
    return a.fill_value if isinstance(a, MaskedArray) else default_fill_value(a)


def common_fill_value(a, b):
    """The fill value of both, or None if they differ."""
    first, second = get_fill_value(a), get_fill_value(b)
    return first if first == second else None


def filled(a, fill_value=None):
    """a with its masked elements replaced by the fill value."""
    if hasattr(a, "filled"):
        return a.filled(fill_value)
    return a if isinstance(a, np.ndarray) else np.array(a, "O") if isinstance(a, dict) else np.array(a)


def get_masked_subclass(*arrays):
    """The class of what is made from these arrays: MaskedArray, or the most special subclass among them."""
    if len(arrays) == 1:
        found = type(arrays[0]) if isinstance(arrays[0], MaskedArray) else MaskedArray
    else:
        kinds = [type(a) for a in arrays]
        found = kinds[0] if issubclass(kinds[0], MaskedArray) else MaskedArray
        for kind in kinds[1:]:
            if issubclass(kind, found):
                found = kind
    return MaskedArray if found is MaskedConstant else found


def _set_flat(target, values):
    """Write values into an array one after the other, starting over when they run out."""
    values = np.asarray(values)
    if values.size != target.size:
        values = np.resize(values, target.shape)
    target[...] = values.reshape(target.shape)


# ---------------------------------------------------------------- printing

class _MaskedPrintOption:
    """What masked elements are printed as."""

    def __init__(self, display):
        self._display = display
        self._enabled = True

    def display(self):
        """The text."""
        return self._display

    def set_display(self, s):
        """Set the text."""
        self._display = s

    def enabled(self):
        """Whether it is used; if not, the fill value is printed."""
        return self._enabled

    def enable(self, shrink=1):
        """Use it, or not."""
        self._enabled = shrink

    def __str__(self):
        return str(self._display)

    __repr__ = __str__


masked_print_option = _MaskedPrintOption("--")


def _shortened(a, most):
    """An array without the middle of its axes longer than `most`."""
    for axis, n in enumerate(a.shape):
        if n > most:
            ahead = (slice(None),) * axis
            a = np.concatenate((a[ahead + (slice(None, most // 2),)], a[ahead + (slice(n - most // 2, None),)]), axis=axis)
    return a


def _hidden_as(result, mask, text):
    """Puts the text for masked elements into an array of objects, field by field for records."""
    if result.dtype.names is not None:
        for name in result.dtype.names:
            _hidden_as(result[name], mask[name], text)
    else:
        np.copyto(result, text, where=mask)


def _to_print(a):
    """The array that is printed for a masked one: of objects, with `--` where elements are masked."""
    if not masked_print_option.enabled():
        return a.filled(a.fill_value)
    if a._mask is nomask:
        return a._data
    most = a._print_width if a.ndim > 1 else a._print_width_1d
    data, mask = _shortened(a._data, most), _shortened(a._mask, most)
    result = data.astype(_with_fields_as(a.dtype, "O"))
    _hidden_as(result, mask, masked_print_option)
    return result


# ---------------------------------------------------------------- operations on elements

def _reduced(f, a, axis, dtype=None):
    """f between all the elements of a plain array along an axis."""
    name = {"add": "sum", "multiply": "prod", "logical_and": "all", "logical_or": "any", "maximum": "max",
            "minimum": "min"}.get(f.__name__)
    if name:
        options = {"dtype": dtype} if dtype is not None and name in ("sum", "prod") else {}
        return getattr(a, name)(axis=axis, **options)
    a = a.ravel() if axis is None else np.moveaxis(a, axis, 0)
    if not len(a):
        raise ValueError(f"zero-size array to reduction operation {f.__name__} which has no identity")
    return _functools.reduce(f, a if dtype is None else a.astype(dtype))


def _outer(f, a, b):
    """f between every element of one plain array and every element of another."""
    a, b = np.asarray(a), np.asarray(b)
    return f(a.reshape(a.shape + (1,) * b.ndim), b)


class _MaskedUFunc:
    """A function of arrays, element by element, that leaves masked elements alone."""

    def __init__(self, ufunc):
        self.f = ufunc
        self.__name__ = self.__qualname__ = ufunc.__name__
        self.__doc__ = f"{ufunc.__name__} of the elements that are not masked."

    def __str__(self):
        return f"Masked version of {self.f}"


class _Unary(_MaskedUFunc):
    """Of one array. Results outside `domain`, or not finite when there is one, are masked."""

    def __init__(self, ufunc, fill=0, domain=None):
        super().__init__(ufunc)
        self.fill, self.domain = fill, domain
        _RULES[ufunc.__name__] = domain, fill

    def __call__(self, a, *args, **kwargs):
        d, m = getdata(a), getmask(a)
        with _quiet():
            result = self.f(d, *args, **kwargs)
            if self.domain is not None:
                m = ~np.isfinite(result) | self.domain(d) | m
        if not result.ndim:
            return masked if m else result
        if m is not nomask and np.can_cast(d.dtype, result.dtype, "same_kind"):
            np.copyto(result, d, where=m)
        return _made(get_masked_subclass(a), result, m, a)


class _Binary(_MaskedUFunc):
    """Of two arrays. `fillx` and `filly` stand for masked elements where an answer needs a number."""

    def __init__(self, ufunc, fillx=0, filly=0):
        super().__init__(ufunc)
        self.fillx, self.filly = fillx, filly
        _RULES[ufunc.__name__] = None, filly

    def __call__(self, a, b, *args, **kwargs):
        da, db = getdata(a), getdata(b)
        with _quiet():
            result = self.f(da, db, *args, **kwargs)
        m = _either(a, b)
        if not result.ndim:
            return masked if m else result
        if m is not nomask and m.any():
            np.copyto(result, da, casting="unsafe", where=m)
        return _made(get_masked_subclass(a, b), result, m, a if isinstance(a, MaskedArray) else b)

    def reduce(self, target, axis=0, dtype=None):
        """The operation between all elements along an axis; masked where all of them are."""
        m, t = getmask(target), filled(target, self.filly)
        if not t.ndim:
            t = t.reshape(1)
            m = m if m is nomask else m.reshape(1)
        result = _reduced(self.f, t, axis, dtype)
        m = m if m is nomask else m.all(axis=axis)
        if not result.ndim:
            return masked if m else result
        return _made(get_masked_subclass(target), result, m)

    def outer(self, a, b):
        """The operation between every element of a and every element of b."""
        da, db = getdata(a), getdata(b)
        with _quiet():
            d = _outer(self.f, da, db)
        m = nomask
        if getmask(a) is not nomask or getmask(b) is not nomask:
            m = _outer(np.logical_or, getmaskarray(a), getmaskarray(b))
        if not d.ndim:
            return masked if m else d
        if m is not nomask:
            np.copyto(d, da, where=m)
        return _made(get_masked_subclass(a, b), d, m)

    def accumulate(self, target, axis=0):
        """The operation between each element and all before it along an axis, masked ones filled."""
        t = filled(target, self.filly)
        name = {"add": "cumsum", "multiply": "cumprod"}.get(self.f.__name__)
        if name:
            result = getattr(t, name)(axis=axis)
        else:
            result = np.moveaxis(np.stack(list(_itertools.accumulate(np.moveaxis(t, axis, 0), self.f))), 0, axis)
        return _made(get_masked_subclass(target), result)


class _Domained(_MaskedUFunc):
    """A division: masked where the divisor is too small, and where the answer is not finite."""

    def __init__(self, ufunc, fillx=0, filly=0):
        super().__init__(ufunc)
        self.fillx, self.filly = fillx, filly
        _RULES[ufunc.__name__] = _too_small, filly

    def __call__(self, a, b, *args, **kwargs):
        da, db = getdata(a), getdata(b)
        with _quiet():
            result = self.f(da, db, *args, **kwargs)
            m = ~np.isfinite(result) | getmask(a) | getmask(b) | _too_small(da, db)
        if not m.ndim:
            return masked if m else result
        np.copyto(result, 0, casting="unsafe", where=m)
        under = np.multiply(m, da)                  # a masked quotient keeps the dividend
        if np.can_cast(under.dtype, result.dtype, casting="safe"):
            result += under
        return _made(get_masked_subclass(a, b), result, m, a if isinstance(a, MaskedArray) else b)


_RULES = {}             # a ufunc's name: where it has no answer, and what is put there by NumPy's own ufuncs
_TINY = np.finfo(np.float64).tiny


def _too_small(a, b):
    """Where a / b cannot be trusted."""
    with _quiet():
        return np.absolute(a) * _TINY >= np.absolute(b)


def _outside(low, high):
    return lambda x: np.logical_or(np.greater(x, high), np.less(x, low))


exp, conjugate, sin, cos, arctan, arcsinh, sinh, cosh, tanh, absolute, angle, fabs, negative, floor, ceil, around, \
    logical_not = (_Unary(f) for f in (
        np.exp, np.conjugate, np.sin, np.cos, np.arctan, np.arcsinh, np.sinh, np.cosh, np.tanh, np.absolute, np.angle,
        np.fabs, np.negative, np.floor, np.ceil, np.around, np.logical_not))
abs = absolute
sqrt = _Unary(np.sqrt, 0.0, lambda x: np.less(x, 0.0))
log, log2, log10 = (_Unary(f, 1.0, lambda x: np.less_equal(x, 0.0)) for f in (np.log, np.log2, np.log10))
tan = _Unary(np.tan, 0.0, lambda x: np.less(np.absolute(np.cos(x)), 1e-35))
arcsin, arccos = (_Unary(f, 0.0, _outside(-1.0, 1.0)) for f in (np.arcsin, np.arccos))
arccosh = _Unary(np.arccosh, 1.0, lambda x: np.less(x, 1.0))
arctanh = _Unary(np.arctanh, 0.0, _outside(-1.0 + 1e-15, 1.0 - 1e-15))

add, subtract, equal, not_equal, less_equal, greater_equal, less, greater, logical_and, logical_or, logical_xor, \
    bitwise_and, bitwise_or, bitwise_xor, hypot = (_Binary(f) for f in (
        np.add, np.subtract, np.equal, np.not_equal, np.less_equal, np.greater_equal, np.less, np.greater, np.logical_and,
        np.logical_or, np.logical_xor, np.bitwise_and, np.bitwise_or, np.bitwise_xor, np.hypot))
for _f in (equal, not_equal, less_equal, greater_equal, less, greater):
    _f.reduce = None
multiply = _Binary(np.multiply, 1, 1)
arctan2 = _Binary(np.arctan2, 0.0, 1.0)
alltrue = _Binary(np.logical_and, 1, 1).reduce
sometrue = logical_or.reduce
divide = true_divide = _Domained(np.divide, 0, 1)
floor_divide, fmod = _Domained(np.floor_divide, 0, 1), _Domained(np.fmod, 0, 1)
remainder = mod = _Domained(np.remainder, 0, 1)


class _Extreme(_MaskedUFunc):
    """The larger, or the smaller, of two arrays; the masked element where either is."""

    def __init__(self, ufunc, compare, fill_value):
        super().__init__(ufunc)
        self.compare, self.fill_value_func = compare, fill_value

    def __call__(self, a, b):
        return where(self.compare(a, b), a, b)

    def reduce(self, target, axis=_NoValue):
        """The largest, or smallest, element along an axis."""
        target = target if isinstance(target, MaskedArray) else np.asarray(target)
        m = getmask(target)
        if axis is _NoValue:
            axis = 0
            if target.ndim > 1:
                name = self.__name__
                _warnings.warn(f"In the future the default for ma.{name}.reduce will be axis=0, not the current None, to match "
                               f"np.{name}.reduce. Explicitly pass 0 or None to silence this warning.",
                               MaskedArrayFutureWarning, stacklevel=2)
                axis = None
        t = _reduced(self.f, filled(target, self.fill_value_func(target)), axis)
        if not isinstance(target, MaskedArray):
            return t
        hidden = m if m is nomask else np.asarray(m.all(axis=axis))
        return _made(type(target), t, hidden if hidden.ndim or hidden else nomask)

    def outer(self, a, b):
        """The larger, or smaller, of every element of a and every element of b."""
        m = nomask
        if getmask(a) is not nomask or getmask(b) is not nomask:
            m = _outer(np.logical_or, getmaskarray(a), getmaskarray(b))
        return _made(MaskedArray, np.asarray(_outer(self.f, filled(a), filled(b))), m)


# ---------------------------------------------------------------- the class

def _made(cls, data, mask=nomask, like=None):
    """A masked array on this very data with this very mask, with the settings of another."""
    out = np.asanyarray(data).view(MaskedArray if cls is MaskedConstant else cls)
    if like is not None:
        out._update_from(like)
    out._mask = mask
    return out


def _on_both(name):
    """A method that does the same to the data and to the mask."""
    def method(self, *args, **params):
        mask = self._mask if self._mask is nomask else getattr(self._mask, name)(*args, **params)
        return _made(type(self), getattr(self._data, name)(*args, **params), mask, self)
    method.__name__ = method.__qualname__ = name
    method.__doc__ = f"{name} of the data and of the mask."
    return method


class MaskedArray(np.ndarray):
    """An array with a mask: elements whose mask is true are left out of every calculation."""
    __array_priority__ = 15
    __hash__ = None
    _defaultmask, _defaulthardmask = nomask, False
    _baseclass = np.ndarray
    _print_width, _print_width_1d = 100, 1500           # more columns, or elements, than this are not printed

    def __new__(cls, data=None, mask=nomask, dtype=None, copy=False, subok=True, ndmin=0, fill_value=None,
                keep_mask=True, hard_mask=None, shrink=True, order=None):
        copy = True if copy else None
        base = np.array(data, dtype=dtype, copy=copy, order=order, subok=True, ndmin=ndmin)
        baseclass = getattr(data, "_baseclass", type(base))
        if isinstance(data, MaskedArray) and data.shape != base.shape:
            copy = True
        kept = isinstance(data, cls) and subok and not isinstance(data, MaskedConstant)
        self = np.ndarray.view(base, type(data) if kept else cls)
        if hasattr(data, "_mask") and not isinstance(data, np.ndarray):         # an object that is only like a masked array
            self._mask = data._mask
        kind = make_mask_descr(self.dtype)
        if mask is nomask:
            if not keep_mask:
                self._mask = nomask if shrink else np.zeros(self.shape, dtype=kind)
            elif isinstance(data, (tuple, list)):
                self._take_masks_of(data, kind)
            else:
                self._sharedmask = not copy
                if copy:
                    self._mask = self._mask.copy()
        else:
            self._join_mask(mask, kind, copy, keep_mask)
        if fill_value is not None:
            self._fill_value = _check_fill_value(fill_value, self.dtype)
        else:
            fill_value = getattr(data, "_fill_value", None)
            if fill_value is not None:
                same = getattr(data, "dtype", None) == self.dtype
                fill_value = (_check_fill_value if same else _fitting_fill)(fill_value, self.dtype)
                if fill_value is not None:
                    self._fill_value = fill_value
        self._hardmask = getattr(data, "_hardmask", False) if hard_mask is None else hard_mask
        self._baseclass = baseclass
        return self

    def _take_masks_of(self, rows, kind):
        """The masks of the masked arrays in a list are the mask of the array made from it."""
        try:
            mask = np.array([getmaskarray(np.asanyarray(m, dtype=self.dtype)) for m in rows], dtype=kind)
        except (ValueError, TypeError):
            return
        if kind == MaskType and mask.any():
            self._mask, self._sharedmask = mask, False

    def _join_mask(self, mask, kind, copy, keep):
        """The mask given to the constructor, with the one the data came with."""
        if mask is None:
            mask = False
        if (mask is True or mask is False) and kind == MaskType:
            mask = np.full(self.shape, mask, dtype=kind)
        else:
            try:
                mask = np.array(mask, copy=copy, dtype=kind)
            except TypeError:
                mask = np.array([tuple([m] * len(kind)) for m in mask], dtype=kind)
        if mask.shape != self.shape:
            if mask.size == 1:
                mask = np.resize(mask, self.shape)
            elif mask.size == self.size:
                mask = np.reshape(mask, self.shape)
            else:
                raise MaskError(f"Mask and data not compatible: data size is {self.size}, mask size is {mask.size}.")
            copy = True
        if self._mask is nomask or not keep:
            self._mask, self._sharedmask = mask, not copy
            return
        if self.dtype.names is not None:
            _fields_or(self._mask, mask, self._mask)
        else:
            self._mask = np.logical_or(mask, self._mask)
        self._sharedmask = False

    def _update_from(self, obj):
        """Takes over the settings of the array this one is made from."""
        extra = {}                              # what users add to an array and find on its results
        extra.update(getattr(obj, "_optinfo", {}))
        extra.update(getattr(obj, "_basedict", {}))
        if not isinstance(obj, MaskedArray):
            extra.update(getattr(obj, "__dict__", {}))
        fill = getattr(obj, "_fill_value", None)
        if fill is not None and getattr(obj, "dtype", None) != self.dtype:
            fill = _fitting_fill(fill, self.dtype)
        base = type(obj) if isinstance(obj, np.ndarray) else np.ndarray
        self.__dict__.update(_fill_value=fill, _hardmask=getattr(obj, "_hardmask", False), _sharedmask=getattr(obj, "_sharedmask", False),
                             _isfield=getattr(obj, "_isfield", False), _baseclass=getattr(obj, "_baseclass", base), _optinfo=extra, _basedict=extra)
        self.__dict__.update(extra)

    def __array_finalize__(self, obj):
        """The mask of a new array made from `obj`: the same one for the same memory, a copy for a copy, none if it does not fit."""
        self._update_from(obj)
        mask = nomask
        if isinstance(obj, np.ndarray):
            mask = getmaskarray(obj) if obj.dtype.names is not None else getmask(obj)
            if mask is not nomask and _address(obj) != _address(self):
                kind = mask.dtype if self.dtype == obj.dtype else make_mask_descr(self.dtype)
                mask = mask.astype(kind, "C" if self.flags.c_contiguous else "F" if self.flags.f_contiguous else "K")
            else:
                mask = mask.view()
        self._mask = mask
        if mask is not nomask:
            try:
                self._mask = mask.reshape(self.shape)
            except ValueError:
                self._mask = nomask
            except (TypeError, AttributeError):
                pass                            # the mask of one record
        if self._fill_value is not None:
            self._fill_value = _check_fill_value(self._fill_value, self.dtype)
        elif self.dtype.names is not None:
            self._fill_value = _check_fill_value(None, self.dtype)

    def __array_wrap__(self, obj, context=None, return_scalar=False):
        """What a plain ufunc makes of masked arrays: the result is masked where an operand is, or has no answer."""
        if obj is self:
            result = obj
        else:
            result = obj.view(type(self))
            result._update_from(self)
        if context is None:
            return result
        result._mask = result._mask.copy()
        func, args, _ = context
        args = args[:func.nin]
        mask = _functools.reduce(mask_or, [getmaskarray(x) for x in args])
        domain, fill = _RULES.get(func.__name__, (None, self.fill_value))
        if domain is not None:
            with _quiet():
                beyond = filled(np.asanyarray(domain(*args)).astype(bool, copy=False), True)
            if beyond.any():
                np.copyto(result, fill, where=beyond)
                mask = beyond if mask is nomask else mask | beyond
        if result is not self and not result.shape and mask:
            return masked
        result._mask = mask
        result._sharedmask = False
        return result

    # ---- what it is made of

    _data = property(lambda self: np.ndarray.view(self, self._baseclass), doc="The data, masked elements included.")
    data = property(lambda self: np.ndarray.view(self, self._baseclass), doc="The data, masked elements included.")
    baseclass = property(lambda self: self._baseclass, doc="The class of the data.")

    def _set_dtype(self, dtype):
        super()._set_dtype(dtype)
        if self._mask is nomask:
            return
        mask = self._mask.view(make_mask_descr(dtype), np.ndarray)      # a field of a record has a mask of its own
        with _contextlib.suppress(AttributeError, TypeError):
            mask = mask.reshape(self.shape)
        self._mask = mask

    @property
    def dtype(self):
        """What the elements are."""
        return super().dtype

    @dtype.setter
    def dtype(self, dtype):
        _warnings.warn("Setting the dtype on a MaskedArray has been deprecated in NumPy 2.5.\nInstead of changing the dtype on an "
                       "array x, create a new array with x.view(new_dtype)", DeprecationWarning, stacklevel=2)
        self._set_dtype(dtype)

    @property
    def shape(self):
        """The length of each dimension."""
        return super().shape

    @shape.setter
    def shape(self, shape):
        np.ndarray.shape.__set__(self, shape)
        if getmask(self) is not nomask:
            self._mask = self._mask.reshape(self.shape)

    @property
    def mask(self):
        """Where elements are masked."""
        return self._mask.view()

    @mask.setter
    def mask(self, value):
        self.__setmask__(value)

    @property
    def recordmask(self):
        """The mask of whole records: true where all fields are masked."""
        mask = self._mask.view(np.ndarray)
        return mask if mask.dtype.names is None else np.all(flatten_structured_array(mask), axis=-1)

    @recordmask.setter
    def recordmask(self, mask):
        raise NotImplementedError("Coming soon: setting the mask per records!")

    def __setmask__(self, mask, copy=False):
        """Set the mask in place; a hard mask only gains elements."""
        if mask is masked:
            mask = True
        if self._mask is nomask:
            if mask is nomask:
                return
            self._mask = make_mask_none(self.shape, self.dtype)
        current = self._mask
        if self.dtype.names is None:
            if self._hardmask:
                current |= mask
            elif isinstance(mask, (int, float, np.bool_, np.number)):
                current[...] = mask
            else:
                _set_flat(current, mask)
        else:
            mask = np.asarray(mask)
            if not mask.ndim:
                mask = np.array(tuple([mask.item()] * len(current.dtype)), dtype=current.dtype) if mask.dtype.kind == "b" else mask.astype(current.dtype)
            else:
                try:
                    mask = np.array(mask, copy=True if copy else None, dtype=current.dtype)
                except TypeError:
                    mask = np.array([tuple([m] * len(current.dtype)) for m in mask], dtype=current.dtype)
            if self._hardmask:
                for name in self.dtype.names:
                    current[name] |= mask[name]
            else:
                _set_flat(current, mask)
        if current.shape:
            self._mask = current.reshape(self.shape)

    _set_mask = __setmask__

    def harden_mask(self):
        """From now on assigning to a masked element does not unmask it."""
        self._hardmask = True
        return self

    def soften_mask(self):
        """Assigning to a masked element unmasks it again."""
        self._hardmask = False
        return self

    hardmask = property(lambda self: self._hardmask, doc="Whether the mask is hard.")
    sharedmask = property(lambda self: self._sharedmask, doc="Whether the mask is also another array's.")

    def unshare_mask(self):
        """Give the array a mask of its own."""
        if self._sharedmask:
            self._mask = self._mask.copy()
            self._sharedmask = False
        return self

    def shrink_mask(self):
        """Drop the mask if nothing is masked."""
        self._mask = _shrink_mask(self._mask)
        return self

    @property
    def fill_value(self):
        """What `filled` puts in place of masked elements."""
        if self._fill_value is None:
            self._fill_value = _check_fill_value(None, self.dtype)
        return self._fill_value[()] if isinstance(self._fill_value, np.ndarray) else self._fill_value

    @fill_value.setter
    def fill_value(self, value=None):
        target = _check_fill_value(value, self.dtype)
        if target.ndim:
            _warnings.warn("Non-scalar arrays for the fill value are deprecated. Use arrays with scalar values instead. The "
                           "filled function still supports any array as `fill_value`.", DeprecationWarning, stacklevel=2)
        if self._fill_value is None:
            self._fill_value = target
        else:
            self._fill_value[()] = target

    get_fill_value, set_fill_value = fill_value.fget, fill_value.fset

    def filled(self, fill_value=None):
        """The data with the masked elements replaced; the data itself when nothing is masked."""
        mask = self._mask
        if mask is nomask:
            return self._data
        fill = self.fill_value if fill_value is None else _check_fill_value(fill_value, self.dtype)
        if self is masked:
            return np.asanyarray(fill)
        if mask.dtype.names is not None:
            result = self._data.copy("K")
            _fill_fields(result, mask, fill)
            return result
        if not mask.any():
            return self._data
        result = self._data.copy("K")
        try:
            np.copyto(result, fill, where=mask)
        except (TypeError, AttributeError):
            result = np.choose(mask, (result.astype(object), np.array(fill, dtype=object)))
        return result

    def compressed(self):
        """The elements that are not masked, in one row."""
        data = np.ndarray.ravel(self._data)
        return data if self._mask is nomask else data.compress(np.logical_not(np.ndarray.ravel(self._mask)))

    def count(self, axis=None, keepdims=_NoValue):
        """How many elements are not masked."""
        mask = self._mask
        if isinstance(self.data, np.matrix):
            if mask is nomask:
                mask = np.zeros(self.shape, dtype=np.bool_)
            mask = mask.view(np.ndarray)
        if mask is nomask:
            if not self.shape:
                if axis not in (None, 0):
                    raise np.exceptions.AxisError(axis=axis, ndim=self.ndim)
                return 1
            if axis is None:
                return np.array(self.size, dtype=np.intp, ndmin=self.ndim) if _given(keepdims).get("keepdims") else self.size
            axes = _axes_of(axis, self.ndim)
            kept = bool(_given(keepdims).get("keepdims"))
            dims = [1 if k in axes else n for k, n in enumerate(self.shape) if kept or k not in axes]
            return np.full(dims, _math.prod(self.shape[k] for k in axes), dtype=np.intp)
        if self is masked:
            return 0
        return (~mask).sum(axis=axis, dtype=np.intp, **_given(keepdims))

    def ids(self):
        """Where the data and the mask are in memory."""
        return self.ctypes.data, id(nomask) if self._mask is nomask else self._mask.ctypes.data

    def iscontiguous(self):
        """Whether the data is in one piece."""
        return self.flags["CONTIGUOUS"]

    # ---- elements

    def __getitem__(self, indx):
        found = self.data[indx]
        mask = self._mask
        if mask is not nomask:
            hidden = mask[indx]
            one = not isinstance(hidden, np.ndarray)
        else:
            hidden = nomask
            one = not isinstance(found, np.ndarray) or self.dtype.type is np.object_ and self.dtype is not found.dtype
        if one:
            if isinstance(found, np.void):
                return mvoid(found, mask=hidden, hardmask=self._hardmask)
            if self.dtype.type is np.object_ and isinstance(found, np.ndarray) and found is not masked:
                return MaskedArray(found, mask=True) if hidden else found
            return masked if hidden else found
        out = found.view(type(self))
        out._update_from(self)
        if isinstance(indx, str) or isinstance(indx, list) and _b.bool(indx) and _b.all(isinstance(i, str) for i in indx):
            if self._fill_value is not None:
                out._fill_value = self._fill_value[indx]
                if not isinstance(out._fill_value, np.ndarray):
                    raise RuntimeError("Internal NumPy error.")
                if out._fill_value.ndim > 0:
                    if not (out._fill_value == out._fill_value.flat[0]).all():
                        _warnings.warn(f"Upon accessing multidimensional field {indx!s}, need to keep dimensionality of fill_value at 0. Discarding "
                                       f"heterogeneous fill_value and setting all to {out._fill_value[0]!s}.", stacklevel=2)
                    out._fill_value = out._fill_value.flat[0:1].squeeze(axis=0)
            out._isfield = True
        if hidden is not nomask:
            out._mask = np.reshape(hidden, out.shape)
            out._sharedmask = True
        return out

    def __setitem__(self, indx, value):
        if self is masked:
            raise MaskError("Cannot alter the masked element.")
        data, names = self._data, self.dtype.names
        with np.errstate(over="ignore", invalid="ignore"):
            if isinstance(indx, str):
                data[indx] = value
                if self._mask is nomask:
                    self._mask = make_mask_none(self.shape, self.dtype)
                self._mask[indx] = getmask(value)
                return
            if value is masked:
                if self._mask is nomask:
                    self._mask = make_mask_none(self.shape, self.dtype)
                self._mask[indx] = True if names is None else tuple([True] * len(names))
                return
            given, mask = getattr(value, "_data", value), getmask(value)
            if names is not None and mask is nomask:
                mask = tuple([False] * len(names))
            if self._mask is nomask:
                data[indx] = given
                if mask is not nomask:
                    self._mask = make_mask_none(self.shape, self.dtype)
                    self._mask[indx] = mask
            elif not self._hardmask:
                if isinstance(indx, MaskedArray) and not isinstance(value, MaskedArray):
                    data[indx.data] = given
                else:
                    data[indx] = given
                    self._mask[indx] = mask
            elif hasattr(indx, "dtype") and indx.dtype == MaskType:
                data[indx * np.logical_not(self._mask)] = given
            else:
                if names is not None:
                    raise NotImplementedError("Flexible 'hard' masks are not yet supported.")
                kept = mask_or(self._mask[indx], mask, copy=True)
                there = data[indx]
                if there.size > 1:
                    np.copyto(there, given, where=~kept)
                elif kept is nomask:
                    there = given
                data[indx] = there
                self._mask[indx] = kept

    @property
    def flat(self):
        """All the elements, one after the other; can be indexed and assigned to."""
        return MaskedIterator(self)

    @flat.setter
    def flat(self, value):
        self.ravel()[:] = value

    def item(self, *args):
        """An element as a Python number, masked or not."""
        return self._data.item(*args)

    def take(self, indices, axis=None, out=None, mode="raise"):
        """The elements at these places; masked where they, or the places, are."""
        hidden = getmask(indices)
        if hidden is not nomask:
            indices = indices.filled(0)
        if out is None:
            out = self._data.take(indices, axis=axis, mode=mode)[...].view(type(self))
        else:
            np.take(self._data, indices, axis=axis, mode=mode, out=out)
        if isinstance(out, MaskedArray):
            out.__setmask__(hidden if self._mask is nomask else self._mask.take(indices, axis=axis, mode=mode) | hidden)
        return out[()]

    def put(self, indices, values, mode="raise"):
        """Set elements by their places in the flattened array, and their masks to the values' masks."""
        if self._hardmask and self._mask is not nomask:
            free = ~self._mask[indices]
            indices, values = np.asarray(indices), np.array(values, copy=None, subok=True)
            values = np.resize(values, indices.shape)
            indices, values = indices[free], values[free]
        self._data.put(indices, values, mode=mode)
        if self._mask is nomask and getmask(values) is nomask:
            return
        mask = getmaskarray(self)
        mask.put(indices, False if getmask(values) is nomask else values._mask, mode=mode)
        self._mask = make_mask(mask, copy=False, shrink=True)

    # ---- the same elements in another form

    copy, flatten, repeat, squeeze, swapaxes, transpose, diagonal = (
        _on_both(name) for name in ("copy", "flatten", "repeat", "squeeze", "swapaxes", "transpose", "diagonal"))

    def clip(self, min=None, max=None, out=None, **kwargs):
        """The elements brought between two limits."""
        result = self._data.clip(min, max, out, **kwargs)
        result = np.asanyarray(result).view(type(self))
        result._update_from(self)
        result.__setmask__(self._mask)
        return result

    T = property(lambda self: self.transpose(), doc="The array with its dimensions in reverse order.")

    @property
    def mT(self):
        """Each matrix of the stack transposed."""
        if self.ndim < 2:
            raise ValueError("matrix transpose with ndim < 2 is undefined")
        return masked_array(data=self.data.mT) if self._mask is nomask else masked_array(data=self.data.mT, mask=self.mask.mT)

    def ravel(self, order="C"):
        """The elements in one row."""
        if order in "kKaA":
            order = "F" if self._data.flags.fnc else "C"
        mask = self._mask if self._mask is nomask else np.ndarray.ravel(self._mask, order=order).reshape(self.size)
        return _made(type(self), np.ndarray.ravel(self._data, order=order), mask, self)

    def reshape(self, *s, **kwargs):
        """The elements in another shape."""
        result = self._data.reshape(*s, **kwargs).view(type(self))
        result._update_from(self)
        if self._mask is not nomask:
            result._mask = self._mask.reshape(*s, **kwargs)
        return result

    def resize(self, newshape, refcheck=True, order=False):
        """Not possible: use the function ma.resize."""
        raise ValueError("A masked array does not own its data and therefore cannot be resized.\n"
                         "Use the numpy.ma.resize function instead.")

    def view(self, dtype=None, type=None, fill_value=None):
        """An array of the same memory, perhaps read as another dtype."""
        if type is None and isinstance(dtype, _b.type) and issubclass(dtype, np.ndarray):
            dtype, type = None, dtype
        out = super().view(*[x for x in (dtype, type) if x is not None])
        if getattr(out, "_fill_value", None) is not None:
            if fill_value is not None:
                out.fill_value = fill_value
            elif dtype is not None:
                out._fill_value = None
        return out

    def compress(self, condition, axis=None, out=None):
        """The slices where the condition is true."""
        condition = np.asarray(condition)
        made = self._data.compress(condition, axis=axis, out=out).view(type(self))
        made._update_from(self)
        if self._mask is not nomask:
            made._mask = self._mask.compress(condition, axis=axis)
        return made

    @property
    def real(self):
        """The real parts."""
        return self._part(self._data.real)

    @property
    def imag(self):
        """The imaginary parts."""
        return self._part(self._data.imag)

    get_real, get_imag = real.fget, imag.fget

    def _part(self, data):
        out = data.view(type(self))
        out.__setmask__(self._mask)
        return out

    def tolist(self, fill_value=None):
        """The elements as nested lists of Python numbers, None for the masked."""
        mask, names = self._mask, self.dtype.names
        if mask is nomask:
            return self._data.tolist()
        if fill_value is not None:
            return self.filled(fill_value).tolist()
        if names:
            result = self._data.astype([(name, object) for name in names])
            for name in names:
                result[name][mask[name]] = None
            return result.tolist()

        def rows(data, hidden):
            return [rows(d, m) for d, m in zip(data, hidden)] if isinstance(hidden, list) else None if hidden else data
        return rows(self._data.tolist(), mask.tolist())

    def tobytes(self, fill_value=None, order="C"):
        """The bytes of the filled array."""
        return self.filled(fill_value).tobytes(order=order)

    def tofile(self, fid, sep="", format="%s"):
        """Not there in NumPy either."""
        raise NotImplementedError("MaskedArray.tofile() not implemented yet.")

    def toflex(self):
        """Records of the data and the mask."""
        record = np.ndarray(shape=self.shape, dtype=[("_data", self.dtype), ("_mask", self._mask.dtype)])
        record["_data"] = self._data
        record["_mask"] = self._mask
        return record

    torecords = toflex

    # ---- printing, copying and other protocols

    def __str__(self):
        return str(_to_print(self))

    def __repr__(self):
        name = "array" if self._baseclass is np.ndarray else self._baseclass.__name__
        start = f"masked_{name}("
        implied = self.dtype.isnative and str(self.dtype) in ("bool", "int64", "float64", "complex128")
        keys = ["data", "mask", "fill_value"]
        if not implied or not self.size or np.all(self.mask):
            keys.append("dtype")
        one_row = _b.all(n == 1 for n in self.shape[:-1])
        if one_row:                 # everything lined up under "data="
            indents = {k: " " * _b.max(2, len(start) + 4 - len(k)) for k in keys}
            indents["data"] = start
        else:
            indents = dict.fromkeys(keys, "  ")
        fill, kind = self.fill_value, self._fill_value.dtype
        texts = {
            "data": np.array2string(_to_print(self), separator=", ", prefix=indents["data"] + "data=", suffix=","),
            "mask": np.array2string(np.asarray(self._mask), separator=", ", prefix=indents["mask"] + "mask=", suffix=","),
            "fill_value": repr(fill.item()) if kind.kind in "SU" and self.dtype.kind == kind.kind else
            str(fill) if kind == self.dtype and self.dtype != object else repr(fill),
            "dtype": np._lib._short_dtype(self.dtype),
        }
        return ("" if one_row else start + "\n") + ",\n".join(f"{indents[k]}{k}={texts[k]}" for k in keys) + ")"

    def __getstate__(self):
        order = "CF"[self.flags.fnc]
        return (1, self.shape, self.dtype, self.flags.fnc, self._data.tolist() if self.dtype.hasobject else self._data.tobytes(order),
                getmaskarray(self).tobytes(order), self._fill_value)

    def __setstate__(self, state):
        _, shape, dtype, turned, raw, mask, fill = state
        np.ndarray.__setstate__(self, (1, shape, dtype, turned, raw))
        kept = np.ndarray((0,), bool)
        kept.__setstate__((1, shape, make_mask_descr(dtype), turned, mask))
        self._mask = kept
        self.fill_value = fill

    def __reduce__(self):
        return _mareconstruct, (type(self), self._baseclass, (0,), "b"), self.__getstate__()

    def __deepcopy__(self, memo=None):
        copied = MaskedArray.__new__(type(self), self, copy=True)
        memo = {} if memo is None else memo
        memo[id(self)] = copied
        for key, value in self.__dict__.items():
            copied.__dict__[key] = _copy.deepcopy(value, memo)
        if self.dtype.hasobject:
            copied._data[...] = _copy.deepcopy(copied._data)
        return copied

    def __float__(self):
        if self.size > 1:
            raise TypeError("Only length-1 arrays can be converted to Python scalars")
        if self._mask:
            _warnings.warn("Warning: converting a masked element to nan.", stacklevel=2)
            return np.nan
        return float(self.item())

    def __int__(self):
        if self.size > 1:
            raise TypeError("Only length-1 arrays can be converted to Python scalars")
        if self._mask:
            raise MaskError("Cannot convert masked element to a Python int.")
        return int(self.item())

    # ---- comparing

    def _comparison(self, other, compare):
        theirs, mine = getmask(other), self.mask
        mask = mask_or(mine, theirs, copy=True)
        data = getdata(other)
        if mask.dtype.names is not None:
            if compare not in (_operator.eq, _operator.ne):
                return NotImplemented
            # fields masked in either count as equal: they are set to the other's
            wide = np.broadcast_to(self, np.broadcast_shapes(self.shape, data.shape), subok=True)
            wide._mask = mask
            own = wide.filled(data)
            mask = mask == np.ones((), mask.dtype)
            if theirs is nomask:
                theirs = np.zeros((), mine.dtype)
        else:
            own = self.data
        check = compare(own, data)
        if isinstance(check, (np.bool_, bool)):
            return masked if mask else check
        if check is NotImplemented:
            return check
        if mask is not nomask:
            if compare in (_operator.eq, _operator.ne):         # masked elements are equal to each other
                check = np.where(mask, compare(mine, theirs), check)
            if mask.shape != check.shape:
                mask = np.broadcast_to(mask, check.shape).copy()
        check = _made(type(self), check, mask, self)
        if check._fill_value is not None:
            try:
                check._fill_value = _check_fill_value(check._fill_value, np.bool_)
            except (TypeError, ValueError):
                check._fill_value = _check_fill_value(None, np.bool_)
        return check

    def __eq__(self, other):
        return self._comparison(other, _operator.eq)

    def __ne__(self, other):
        return self._comparison(other, _operator.ne)

    def __le__(self, other):
        return self._comparison(other, _operator.le)

    def __lt__(self, other):
        return self._comparison(other, _operator.lt)

    def __ge__(self, other):
        return self._comparison(other, _operator.ge)

    def __gt__(self, other):
        return self._comparison(other, _operator.gt)

    # ---- arithmetic: the other operators are put on below the class

    def _leaves_to(self, other):
        """Whether an operator is the other operand's to do."""
        if isinstance(other, type(self)):
            return False
        says = getattr(other, "__array_ufunc__", False)
        return self.__array_priority__ < getattr(other, "__array_priority__", -1000000) if says is False else says is None

    def _change(self, other, f, neutral, hidden=nomask):
        """Do `f` in place, with `neutral` for what is masked; `hidden` elements become masked."""
        data = getdata(other)
        mask = mask_or(getmask(other), hidden) if hidden is not nomask else getmask(other)
        if self._mask is nomask:
            if mask is not nomask and mask.any():
                self._mask = make_mask_none(self.shape, self.dtype)
                self._mask += mask
        elif mask is not nomask:
            self._mask += mask
        data = np.where(self._mask, data.dtype.type(neutral), data)
        with _quiet() if hidden is not nomask or neutral else np.errstate():
            f(self._data, data)
        return self

    def __iadd__(self, other):
        return self._change(other, np.ndarray.__iadd__, 0)

    def __isub__(self, other):
        return self._change(other, np.ndarray.__isub__, 0)

    def __imul__(self, other):
        return self._change(other, np.ndarray.__imul__, 1)

    def __itruediv__(self, other):
        return self._change(other, np.ndarray.__itruediv__, 1, _too_small(self._data, getdata(other)))

    def __ifloordiv__(self, other):
        return self._change(other, np.ndarray.__ifloordiv__, 1, _too_small(self._data, getdata(other)))

    def __ipow__(self, other):
        data = getdata(other)
        data = np.where(self._mask, data.dtype.type(1), data)
        with _quiet():
            np.ndarray.__ipow__(self._data, data)
        invalid = ~np.isfinite(self._data)
        if invalid.any():
            if self._mask is not nomask:
                self._mask |= invalid
            np.copyto(self._data, self.fill_value, where=invalid)
        self._mask = mask_or(self._mask, mask_or(getmask(other), invalid))
        return self

    def dot(self, b, out=None, strict=False):
        """The matrix product, masked elements counting as 0."""
        return dot(self, b, out=out, strict=strict)

    # ---- reductions

    def _all_masked(self, axis, keepdims=_NoValue):
        """Where every element along an axis is masked: there is no answer there."""
        return nomask if self._mask is nomask else self._mask.all(axis=axis, **_given(keepdims))

    def _answer(self, result, mask, out):
        """A reduction's result with its mask, put in `out` if there is one."""
        if out is None:
            if not getattr(result, "ndim", 0):
                return masked if mask else result
            made = result.view(type(self))
            made.__setmask__(mask)
            return made
        if isinstance(out, MaskedArray):
            out.__setmask__(mask)
        return out

    def all(self, axis=None, out=None, keepdims=_NoValue):
        """Whether all elements that are not masked are true."""
        if out is None:
            return self._answer(self.filled(True).all(axis=axis, **_given(keepdims)), self._all_masked(axis, keepdims), None)
        self.filled(True).all(axis=axis, out=out, **_given(keepdims))
        if isinstance(out, MaskedArray) and (out.ndim or self._all_masked(axis, keepdims)):
            out.__setmask__(self._all_masked(axis, keepdims))
        return out

    def any(self, axis=None, out=None, keepdims=_NoValue):
        """Whether any element that is not masked is true."""
        if out is None:
            return self._answer(self.filled(False).any(axis=axis, **_given(keepdims)), self._all_masked(axis, keepdims), None)
        self.filled(False).any(axis=axis, out=out, **_given(keepdims))
        if isinstance(out, MaskedArray) and (out.ndim or self._all_masked(axis, keepdims)):
            out.__setmask__(self._all_masked(axis, keepdims))
        return out

    def _total(self, name, fill, axis, dtype, out, keepdims):
        result = getattr(self.filled(fill), name)(axis, dtype=dtype, out=None if out is None else np.asarray(out), **_given(keepdims))
        return self._answer(result, self._all_masked(axis, keepdims), out)

    def sum(self, axis=None, dtype=None, out=None, keepdims=_NoValue):
        """The sum of the elements that are not masked."""
        return self._total("sum", 0, axis, dtype, out, keepdims)

    def prod(self, axis=None, dtype=None, out=None, keepdims=_NoValue):
        """Their product."""
        return self._total("prod", 1, axis, dtype, out, keepdims)

    product = prod

    def _running(self, name, fill, axis, dtype, out):
        result = getattr(self.filled(fill), name)(axis=axis, dtype=dtype, out=None if out is None else np.asarray(out))
        if out is not None:
            if isinstance(out, MaskedArray):
                out.__setmask__(self.mask)
            return out
        result = result.view(type(self))
        result.__setmask__(self._mask)
        return result

    def cumsum(self, axis=None, dtype=None, out=None):
        """The sums of each element and those before it; masked ones count as 0 and stay masked."""
        return self._running("cumsum", 0, axis, dtype, out)

    def cumprod(self, axis=None, dtype=None, out=None):
        """The products of each element and those before it."""
        return self._running("cumprod", 1, axis, dtype, out)

    def mean(self, axis=None, dtype=None, out=None, keepdims=_NoValue):
        """The mean of the elements that are not masked."""
        if self._mask is nomask:
            result = self._data.view(np.ndarray).mean(axis=axis, dtype=dtype, **_given(keepdims))
            if getattr(result, "ndim", 0):
                result = _made(type(self), result, nomask, self)
        else:
            half = False
            if dtype is None:
                if self.dtype.kind in "biu":
                    dtype = np.dtype("f8")
                elif self.dtype.type is np.float16:
                    dtype, half = np.dtype("f4"), True
            total = self.sum(axis=axis, dtype=dtype, **_given(keepdims))
            count = self.count(axis=axis, **_given(keepdims))
            if not np.shape(count) and not count:
                result = masked
            elif half:
                result = self.dtype.type(total * 1.0 / count) if not np.shape(total) else (total * 1.0 / count).astype(self.dtype)
            else:
                result = total * 1.0 / count
        if out is None:
            return result
        out.flat = result
        if isinstance(out, MaskedArray):
            mask = getmask(result)
            if out._mask is nomask:
                out._mask = make_mask_none(out.shape)
            out._mask.flat = mask
        return out

    def anom(self, axis=None, dtype=None):
        """The differences from the mean."""
        m = self.mean(axis, dtype)
        return self - m if not axis else self - expand_dims(m, axis)

    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=_NoValue, mean=_NoValue):
        """The variance of the elements that are not masked."""
        more = {} if mean is _NoValue else {"mean": mean}
        if self._mask is nomask:
            result = np.ndarray.var(np.asarray(self._data), axis=axis, dtype=dtype, out=None if out is None else np.asarray(out), ddof=ddof,
                                    **_given(keepdims), **{k: getdata(v) for k, v in more.items()})
            if out is not None:
                out.__setmask__(nomask) if isinstance(out, MaskedArray) else None
                return out
            return _made(type(self), result, nomask, self) if getattr(result, "ndim", 0) else result
        count = self.count(axis=axis, **_given(keepdims)) - ddof
        apart = self - (self.mean(axis, dtype, keepdims=True) if mean is _NoValue else mean)
        apart = absolute(apart) ** 2 if np.iscomplexobj(self) else apart * apart
        result = divide(apart.sum(axis, **_given(keepdims)), count).view(type(self))
        if result.ndim:
            result._mask = mask_or(self._mask.all(axis, **_given(keepdims)), count <= 0)
            result._update_from(self)
        elif getmask(result):
            result = masked
            if out is not None:
                if isinstance(out, MaskedArray):
                    out.flat = 0
                    out.__setmask__(True)
                elif out.dtype.kind in "biu":
                    raise MaskError("Masked data information would be lost in one or more location.")
                else:
                    out.flat = np.nan
                return out
        else:
            result = result._data[()]
        if out is not None:
            out.flat = getdata(result)
            if isinstance(out, MaskedArray):
                out.__setmask__(getmask(result))
            return out
        return result

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=_NoValue, mean=_NoValue):
        """The standard deviation of the elements that are not masked."""
        result = self.var(axis, dtype, out, ddof, keepdims, mean)
        if result is masked:
            return masked
        if out is None:
            return sqrt(result)
        np.power(getdata(out), 0.5, out=getdata(out), casting="unsafe")
        return out

    def _extremum(self, name, fill_value, axis, out, keepdims):
        mask = self._all_masked(axis, keepdims)
        if out is None:
            result = getattr(self.filled(fill_value), name)(axis=axis, **_given(keepdims))
            if not np.ndim(result):
                return masked if mask else result
            result = result.view(type(self))
            result.__setmask__(mask)
            if np.ndim(mask):
                np.copyto(result, result.fill_value, where=mask)
            return result
        getattr(self.filled(fill_value), name)(axis=axis, out=np.asarray(out), **_given(keepdims))
        if isinstance(out, MaskedArray):
            out.__setmask__(mask)
        else:
            if out.dtype.kind in "biu":
                raise MaskError("Masked data information would be lost in one or more location.")
            np.copyto(out, np.nan, where=mask)
        return out

    def min(self, axis=None, out=None, fill_value=None, keepdims=_NoValue):
        """The smallest element that is not masked."""
        return self._extremum("min", minimum_fill_value(self) if fill_value is None else fill_value, axis, out, keepdims)

    def max(self, axis=None, out=None, fill_value=None, keepdims=_NoValue):
        """The largest element that is not masked."""
        return self._extremum("max", maximum_fill_value(self) if fill_value is None else fill_value, axis, out, keepdims)

    def ptp(self, axis=None, out=None, fill_value=None, keepdims=False):
        """The largest less the smallest."""
        if out is None:
            most = self.max(axis=axis, fill_value=fill_value, keepdims=keepdims)
            most -= self.min(axis=axis, fill_value=fill_value, keepdims=keepdims)
            return most
        out.flat = self.max(axis=axis, out=out, fill_value=fill_value, keepdims=keepdims)
        least = self.min(axis=axis, fill_value=fill_value, keepdims=keepdims)
        np.subtract(out, least, out=out, casting="unsafe")
        return out

    def argmin(self, axis=None, fill_value=None, out=None, *, keepdims=_NoValue):
        """Where the smallest element is."""
        fill = minimum_fill_value(self) if fill_value is None else fill_value
        return self.filled(fill).view(np.ndarray).argmin(axis, out=out, **_given(keepdims))

    def argmax(self, axis=None, fill_value=None, out=None, *, keepdims=_NoValue):
        """Where the largest element is."""
        fill = maximum_fill_value(self._data) if fill_value is None else fill_value
        return self.filled(fill).view(np.ndarray).argmax(axis, out=out, **_given(keepdims))

    def nonzero(self):
        """Where elements are neither masked nor zero."""
        return np.asarray(self.filled(0)).nonzero()

    def trace(self, offset=0, axis1=0, axis2=1, dtype=None, out=None):
        """The sum of a diagonal."""
        if self._mask is nomask:
            result = np.ndarray.trace(np.asarray(self._data), offset=offset, axis1=axis1, axis2=axis2, out=out)
            return result.astype(dtype) if dtype is not None else result
        line = self.diagonal(offset=offset, axis1=axis1, axis2=axis2)
        return line.astype(dtype).filled(0).sum(axis=-1, out=out)

    def round(self, decimals=0, out=None):
        """The elements rounded."""
        result = np.asarray(self._data).round(decimals=decimals)
        if out is not None:
            getdata(out)[...] = result
            if isinstance(out, MaskedArray):
                out.__setmask__(self._mask)
            return out
        if not np.ndim(result):
            return masked if self._mask else result[()]
        result = result.view(type(self))
        result._mask = self._mask
        result._update_from(self)
        return result

    # ---- sorting

    @staticmethod
    def _no_options(stable, descending):
        for name, value in (("stable", stable), ("descending", descending)):
            if value:
                raise ValueError(f"`{name}` parameter is not supported for masked arrays.")

    def argsort(self, axis=_NoValue, kind=None, order=None, endwith=True, fill_value=None, *, stable=False, descending=False):
        """The places of the elements in sorted order, the masked ones at the end, or at the start."""
        self._no_options(stable, descending)
        if axis is _NoValue:
            axis = _argsort_axis(self)
        if fill_value is None:
            fill_value = maximum_fill_value(self) if not endwith else np.nan if np.issubdtype(self.dtype, np.floating) else minimum_fill_value(self)
        return self.filled(fill_value).argsort(axis=axis, kind=kind, order=order)

    def sort(self, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=False, descending=False):
        """Sort in place."""
        self._no_options(stable, descending)
        if self._mask is nomask:
            np.ndarray.sort(np.asarray(self._data), axis=axis, kind=kind, order=order)
        elif self is not masked:
            places = self.argsort(axis=axis, kind=kind, order=order, fill_value=fill_value, endwith=endwith)
            self[...] = np.take_along_axis(self, places, axis=axis)

    def partition(self, *args, **kwargs):
        """Partition the data; masks are not looked at."""
        _warnings.warn(f"Warning: 'partition' will ignore the 'mask' of the {type(self).__name__}.", stacklevel=2)
        return super().partition(*args, **kwargs)

    def argpartition(self, *args, **kwargs):
        """The places of the partitioned data; masks are not looked at."""
        _warnings.warn(f"Warning: 'argpartition' will ignore the 'mask' of the {type(self).__name__}.", stacklevel=2)
        return super().argpartition(*args, **kwargs)


def _address(a):
    """Where the first element of an array is."""
    return a.__array_interface__["data"][0]


def _fill_fields(a, mask, fill):
    """Fills the masked fields of records."""
    for name in a.dtype.names:
        part = a[name]
        if part.dtype.names is not None:
            _fill_fields(part, mask[name], fill[name])
        else:
            np.copyto(part, fill[name], where=mask[name])


def _mareconstruct(subtype, baseclass, baseshape, basetype):
    """An empty masked array for a pickle to fill."""
    data = np.ndarray.__new__(baseclass, baseshape, basetype)
    mask = np.ndarray.__new__(np.ndarray, baseshape, make_mask_descr(basetype))
    return subtype.__new__(subtype, data, mask=mask, dtype=basetype)


def _binary(function, reflected=False):
    """An operator that is one of the functions above, unless the other operand knows better."""
    def operator(self, other):
        if self._leaves_to(other):
            return NotImplemented
        return function(other, self) if reflected else function(self, other)
    return operator


for _name, _f in {"add": add, "sub": subtract, "mul": multiply, "truediv": true_divide, "floordiv": floor_divide,
                  "pow": lambda a, b: power(a, b)}.items():
    setattr(MaskedArray, f"__{_name}__", _binary(_f))
    if _name != "add":
        setattr(MaskedArray, f"__r{_name}__", _binary(_f, True))
MaskedArray.__radd__ = lambda self, other: add(other, self)


class mvoid(MaskedArray):
    """One record of a masked array."""

    def __new__(cls, data, mask=nomask, dtype=None, fill_value=None, hardmask=False, copy=False, subok=True):
        self = np.array(data, copy=True if copy else None, subok=subok, dtype=dtype).view(cls)
        self._hardmask = hardmask
        if mask is not nomask:
            if isinstance(mask, np.void):
                self._mask = mask
            else:
                try:
                    self._mask = np.void(mask)
                except TypeError:
                    self._mask = np.array(mask, dtype=make_mask_descr(dtype))[()]
        if fill_value is not None:
            self.fill_value = fill_value
        return self

    _data = property(lambda self: super()._data[()], doc="The record.")

    def __getitem__(self, indx):
        mask = self._mask
        if isinstance(mask[indx], np.ndarray):          # a field that is an array itself
            return masked_array(data=self._data[indx], mask=mask[indx], fill_value=self._fill_value[indx], hard_mask=self._hardmask)
        if mask is not nomask and mask[indx]:
            return masked
        return self._data[indx]

    def __setitem__(self, indx, value):
        self._data[indx] = value
        if self._hardmask:
            self._mask[indx] |= getattr(value, "_mask", False)
        else:
            self._mask[indx] = getattr(value, "_mask", False)

    def __str__(self):
        if self._mask is nomask:
            return str(self._data)
        result = super()._data.astype(_with_fields_as(self._data.dtype, "O"))
        _hidden_as(result, self._mask, masked_print_option)
        return str(result)

    __repr__ = __str__

    def __iter__(self):
        if self._mask is nomask:
            yield from self._data
        else:
            for value, hidden in zip(self._data, self._mask):
                yield masked if hidden else value

    def __len__(self):
        return len(self._data)

    def filled(self, fill_value=None):
        """The record with its masked fields replaced."""
        return asarray(self).filled(fill_value)[()]

    def tolist(self):
        """The fields as a tuple, None for the masked."""
        if self._mask is nomask:
            return self._data.tolist()
        return tuple(None if hidden else value.item() for value, hidden in zip(self._data, self._mask))


class MaskedIterator:
    """The elements of a masked array one after the other."""

    def __init__(self, ma):
        self.ma = ma
        self._next = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._next == self.ma.size:
            raise StopIteration
        self._next += 1
        return self[self._next - 1]

    def __len__(self):
        return self.ma.size

    def __getitem__(self, indx):
        data, mask = self.ma._data.ravel()[indx], self.ma._mask
        mask = mask if mask is nomask else mask.ravel()[indx]
        return _made(type(self.ma), data, mask) if isinstance(data, np.ndarray) else masked if mask else data

    def __setitem__(self, indx, value):
        places = np.arange(self.ma.size)[indx]
        values, mask = np.asarray(getdata(value)), self.ma._mask
        _put_flat(self.ma._data, places, values)
        if mask is not nomask:
            _put_flat(mask, places, getmaskarray(value))


def _put_flat(target, places, values):
    """Set elements by their places in the flattened array."""
    np.put(target, places, np.resize(values, np.shape(places)))


class MaskedConstant(MaskedArray):
    """The type of `masked`, of which there is only one."""
    _the_one = None

    @classmethod
    def _is_made(cls):
        return cls._the_one is not None and type(cls._the_one) is cls

    def __new__(cls):
        if not cls._is_made():
            data, mask = np.array(0.0), np.array(True)
            data.flags.writeable = mask.flags.writeable = False
            cls._the_one = MaskedArray(data, mask=mask).view(cls)
        return cls._the_one

    def __array_finalize__(self, obj):
        if not self._is_made():
            super().__array_finalize__(obj)
        elif self is not self._the_one:         # anything made from it is an ordinary masked array
            self.__class__ = MaskedArray
            MaskedArray.__array_finalize__(self, obj)

    def __array_wrap__(self, obj, context=None, return_scalar=False):
        return self.view(MaskedArray).__array_wrap__(obj, context)

    def __setattr__(self, name, value):
        if not self._is_made() or self is not self._the_one or name == "_fill_value":
            object.__setattr__(self, name, value)
        else:
            raise AttributeError(f"attributes of {self!r} are not writeable")

    def __str__(self):
        return str(masked_print_option._display)

    def __repr__(self):
        return "masked" if self is MaskedConstant._the_one else object.__repr__(self)

    def __format__(self, format_spec):
        if format_spec:
            _warnings.warn("Format strings passed to MaskedConstant are ignored, but in future may error or produce different "
                           "behavior", FutureWarning, stacklevel=2)
        return str(self)

    def __reduce__(self):
        return type(self), ()

    def _same(self, *args, **kwargs):
        return self

    copy = __copy__ = __deepcopy__ = __iadd__ = __isub__ = __imul__ = __ifloordiv__ = __itruediv__ = __ipow__ = _same


masked = masked_singleton = MaskedConstant()
masked_array = MaskedArray


def array(data, dtype=None, copy=False, order=None, mask=nomask, fill_value=None, keep_mask=True, hard_mask=False,
          shrink=True, subok=True, ndmin=0):
    """A MaskedArray of the data, masked where `mask` is true."""
    return MaskedArray(data, mask=mask, dtype=dtype, copy=copy, subok=subok, keep_mask=keep_mask, hard_mask=hard_mask,
                       fill_value=fill_value, ndmin=ndmin, shrink=shrink, order=order)


def asarray(a, dtype=None, order=None):
    """a as a MaskedArray, the same memory if it can be."""
    return masked_array(a, dtype=dtype, copy=False, keep_mask=True, subok=False, order=order or "C")


def asanyarray(a, dtype=None, order=None):
    """a itself if it is a masked array of this dtype already, else a as a MaskedArray."""
    if isinstance(a, MaskedArray) and (dtype is None or dtype == a.dtype):
        return a
    return masked_array(a, dtype=dtype, copy=False, keep_mask=True, subok=True, order=order)


# ---------------------------------------------------------------- masking by value

def masked_where(condition, a, copy=True):
    """a, masked where the condition is true."""
    cond = make_mask(condition, shrink=False)
    data = np.array(getdata(a), copy=True) if copy else a._data if isinstance(a, MaskedArray) else np.array(a, copy=False)
    if cond.shape and cond.shape != data.shape:
        raise IndexError(f"Inconsistent shape between the condition and the input (got {cond.shape} and {data.shape})")
    result = _made(get_masked_subclass(a), data, nomask, a)
    if getmask(a) is not nomask:
        result._mask = getmask(a).copy() if copy else getmask(a)
        cond = np.logical_or(cond, getmask(a))
    result.mask = _shrink_mask(cond)
    if not copy and isinstance(a, MaskedArray) and getmask(a) is nomask:
        a._mask = result.mask
    return result


def masked_greater(x, value, copy=True):
    """x, masked where it is greater than the value."""
    return masked_where(greater(x, value), x, copy=copy)


def masked_greater_equal(x, value, copy=True):
    """x, masked where it is at least the value."""
    return masked_where(greater_equal(x, value), x, copy=copy)


def masked_less(x, value, copy=True):
    """x, masked where it is less than the value."""
    return masked_where(less(x, value), x, copy=copy)


def masked_less_equal(x, value, copy=True):
    """x, masked where it is at most the value."""
    return masked_where(less_equal(x, value), x, copy=copy)


def masked_not_equal(x, value, copy=True):
    """x, masked where it is not the value."""
    return masked_where(not_equal(x, value), x, copy=copy)


def masked_equal(x, value, copy=True):
    """x, masked where it is the value, which becomes the fill value."""
    output = masked_where(equal(x, value), x, copy=copy)
    output.fill_value = value
    return output


def masked_inside(x, v1, v2, copy=True):
    """x, masked where it is between two values."""
    low, high = (v2, v1) if v2 < v1 else (v1, v2)
    xf = filled(x)
    return masked_where((xf >= low) & (xf <= high), x, copy=copy)


def masked_outside(x, v1, v2, copy=True):
    """x, masked where it is not between two values."""
    low, high = (v2, v1) if v2 < v1 else (v1, v2)
    xf = filled(x)
    return masked_where((xf < low) | (xf > high), x, copy=copy)


def masked_object(x, value, copy=True, shrink=True):
    """x, masked where it equals the value exactly."""
    condition = np.equal(getdata(x), value)
    mask = mask_or(getmask(x), make_mask(condition, shrink=shrink), shrink=shrink)
    return masked_array(x, mask=mask, copy=copy, fill_value=value)


def masked_values(x, value, rtol=1e-05, atol=1e-08, copy=True, shrink=True):
    """x, masked where it is close to the value."""
    xnew = filled(x, value)
    if xnew.dtype.kind == "f":
        mask = np.isclose(xnew, value, atol=atol, rtol=rtol)
    else:
        mask = np.equal(xnew, value)
    ret = masked_array(xnew, mask=mask, copy=copy, fill_value=value)
    return ret.shrink_mask() if shrink else ret


def masked_invalid(a, copy=True):
    """a, masked where it is nan or infinite."""
    result = masked_where(~np.isfinite(getdata(a)), a, copy=copy)
    if result._mask is nomask:
        result._mask = make_mask_none(result.shape)
    return result


def fix_invalid(a, mask=nomask, copy=True, fill_value=None):
    """a with nan and infinities masked, and the fill value in their place in the data."""
    a = masked_array(a, copy=copy, mask=mask, subok=True)
    invalid = np.logical_not(np.isfinite(a._data))
    if invalid.any():
        a._mask = a._mask | invalid
        a._data[invalid] = a.fill_value if fill_value is None else fill_value
    return a


# ---------------------------------------------------------------- the methods as functions

maximum = _Extreme(np.maximum, greater, maximum_fill_value)
minimum = _Extreme(np.minimum, less, minimum_fill_value)


def _function(name, reversed=False):
    """A function that is a method of the array given first (with `reversed`, second)."""
    method = getattr(MaskedArray, name)
    signature = _inspect.signature(method)
    params = [p.replace(name="a") if k == 0 else p for k, p in enumerate(signature.parameters.values())]
    if reversed:
        params[0], params[1] = params[1], params[0]

    def function(*args, **kwargs):
        if reversed:
            first, a, *rest = args
            rest = (first, *rest)
        elif args:
            a, *rest = args
        else:
            a, rest = kwargs.pop("a"), ()
        return getattr(asanyarray(a), name)(*rest, **kwargs)
    function.__signature__ = signature.replace(parameters=params)
    function.__name__ = function.__qualname__ = name
    function.__doc__ = method.__doc__
    return function


all, anom, any, argmax, argmin, count, cumprod, cumsum, copy, diagonal, harden_mask, ids, mean, nonzero, prod, product, ravel, \
    repeat, shrink_mask, soften_mask, std, sum, swapaxes, trace, var = (_function(name) for name in (
        "all", "anom", "any", "argmax", "argmin", "count", "cumprod", "cumsum", "copy", "diagonal", "harden_mask", "ids",
        "mean", "nonzero", "prod", "product", "ravel", "repeat", "shrink_mask", "soften_mask", "std", "sum", "swapaxes",
        "trace", "var"))
anomalies = anom
compress = _function("compress", reversed=True)


def min(obj, axis=None, out=None, fill_value=None, keepdims=_NoValue):
    """The smallest element that is not masked."""
    return asanyarray(obj).min(axis=axis, fill_value=fill_value, out=out, keepdims=keepdims)


def max(obj, axis=None, out=None, fill_value=None, keepdims=_NoValue):
    """The largest element that is not masked."""
    return asanyarray(obj).max(axis=axis, fill_value=fill_value, out=out, keepdims=keepdims)


def amin(a, axis=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The smallest element that is not masked."""
    return (a if isinstance(a, MaskedArray) else np.asarray(a)).min(axis=axis, out=out, **_given(keepdims))


def amax(a, axis=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The largest element that is not masked."""
    return (a if isinstance(a, MaskedArray) else np.asarray(a)).max(axis=axis, out=out, **_given(keepdims))


def ptp(obj, axis=None, out=None, fill_value=None, keepdims=_NoValue):
    """The largest element less the smallest."""
    return asanyarray(obj).ptp(axis=axis, fill_value=fill_value, out=out, **_given(keepdims))


def _taken(data, places, axis, mode="raise"):
    """np.take with what to do about places outside the array."""
    if mode != "raise":
        n = data.size if axis is None else data.shape[axis]
        places = np.asarray(places)
        places = places % n if mode == "wrap" else np.clip(places, 0, n - 1)
    return np.take(data, places, axis=axis)


def _taken_along(a, places, axis):
    """np.take_along_axis of a masked array."""
    if axis is None:
        a, axis = a.ravel(), 0
    mask = getmask(a)
    return _made(type(a), np.take_along_axis(a._data, places, axis),
                 mask if mask is nomask else np.take_along_axis(mask, places, axis), a)


def take(a, indices, axis=None, out=None, mode="raise"):
    """The elements of a at these places."""
    return masked_array(a).take(indices, axis=axis, out=out, mode=mode)


def power(a, b, third=None):
    """a to the power of b; what is not finite is masked."""
    if third is not None:
        raise MaskError("3-argument power not supported.")
    m = mask_or(getmask(a), getmask(b))
    fa, fb = getdata(a), getdata(b)
    with _quiet():
        result = np.where(m, fa, np.power(fa, fb))
    result = _made(type(a) if isinstance(a, MaskedArray) else MaskedArray, result, nomask, a)
    invalid = np.logical_not(np.isfinite(result._data))
    if not result.ndim:
        return masked if m is not nomask or invalid else result
    if m is not nomask:
        result._mask = np.logical_or(m, invalid)
    elif invalid.any():
        result._mask = invalid
    if invalid.any():
        result._data[invalid] = result.fill_value
    return result


def _argsort_axis(a):
    if a.ndim <= 1:
        return -1
    _warnings.warn("In the future the default for argsort will be axis=-1, not the current None, to match its documentation and "
                   "np.argsort. Explicitly pass -1 or None to silence this warning.", MaskedArrayFutureWarning, stacklevel=3)
    return None


def argsort(a, axis=_NoValue, kind=None, order=None, endwith=True, fill_value=None, *, stable=None, descending=None):
    """The places of a's elements in sorted order."""
    if not isinstance(a, MaskedArray):
        a = np.asarray(a)
        return a.argsort(axis=_argsort_axis(a) if axis is _NoValue else axis, kind=kind)
    if axis is _NoValue:
        axis = _argsort_axis(a)
    return a.argsort(axis=axis, kind=kind, order=order, endwith=endwith, fill_value=fill_value, stable=stable, descending=descending)


def sort(a, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=None, descending=None):
    """A sorted copy of a, the masked elements at the end."""
    a = a.copy() if isinstance(a, MaskedArray) else np.array(a, copy=True)
    if axis is None:
        a, axis = a.flatten(), 0
    if isinstance(a, MaskedArray):
        a.sort(axis=axis, kind=kind, endwith=endwith, fill_value=fill_value, stable=stable, descending=descending)
    else:
        a.sort(axis=axis, kind=kind)
    return a


def compressed(x):
    """The elements of x that are not masked."""
    return asanyarray(x).compressed()


# ---------------------------------------------------------------- joining, splitting and changing shape

def concatenate(arrays, axis=0):
    """The arrays one after the other."""
    data = np.concatenate([getdata(a) for a in arrays], axis)
    mask = nomask
    if _b.any(getmask(a) is not nomask for a in arrays):
        mask = _shrink_mask(np.concatenate([getmaskarray(a) for a in arrays], axis))
    return _made(get_masked_subclass(*arrays), data, mask)


def append(a, b, axis=None):
    """b after a; both in one row without an axis."""
    return concatenate([a, b], axis)


def _of_several(function):
    """A function that joins arrays, done to their data and to their masks."""
    def joined(arys, /, *args, **kwargs):
        return masked_array(function(tuple(getdata(a) for a in arys), *args, **kwargs),
                            mask=function(tuple(getmaskarray(a) for a in arys), *args, **kwargs))
    return _named(joined, function)


def _of_one(function):
    """A function of one array, done to its data and to its mask."""
    def made(a, /, *args, **kwargs):
        return masked_array(function(getdata(a), *args, **kwargs), mask=function(getmaskarray(a), *args, **kwargs))
    return _named(made, function)


def _of_each(function):
    """A function of any number of arrays, done to each one's data and mask."""
    def made(*arys):
        out = tuple(masked_array(function(getdata(a)), mask=function(getmaskarray(a))) for a in arys)
        return out[0] if len(out) == 1 else out
    return _named(made, function)


def _has_signature(function):
    try:
        return bool(_inspect.signature(function))
    except ValueError:                              # a function the cup has natively
        return False


def _named(wrapper, function):
    wrapper.__name__ = wrapper.__qualname__ = function.__name__
    if _has_signature(function):
        wrapper.__wrapped__ = function              # for its signature
    wrapper.__doc__ = f"{function.__name__} of the data and of the mask."
    return wrapper


atleast_1d, atleast_2d, atleast_3d = (_of_each(f) for f in (np.atleast_1d, np.atleast_2d, np.atleast_3d))
vstack = row_stack = _of_several(np.vstack)
hstack, column_stack, dstack, stack = (_of_several(f) for f in (np.hstack, np.column_stack, np.dstack, np.stack))
hsplit, diagflat = _of_one(np.hsplit), _of_one(np.diagflat)


def expand_dims(a, axis):
    """a with a dimension of one put in."""
    if not isinstance(a, MaskedArray):
        return np.expand_dims(a, axis)
    mask = a._mask if a._mask is nomask else np.expand_dims(a._mask, axis)
    return _made(type(a), np.expand_dims(a._data, axis), mask, a)


def diag(v, k=0):
    """A matrix with v on a diagonal, or the diagonal of a matrix."""
    return _made(MaskedArray, np.diag(getdata(v), k), nomask if getmask(v) is nomask else np.diag(getmask(v), k), v if ndim(v) == 2 else None)


def transpose(a, axes=None):
    """a with its dimensions in another order."""
    return (a if isinstance(a, np.ndarray) else asanyarray(a)).transpose(axes)


def reshape(a, new_shape, order="C"):
    """a in another shape."""
    return (a if isinstance(a, np.ndarray) else asanyarray(a)).reshape(new_shape, order=order)


def resize(x, new_shape):
    """x in another shape, repeated as often as it takes."""
    data, mask = np.resize(getdata(x), new_shape), getmask(x)
    return _made(get_masked_subclass(x), data, mask if mask is nomask or not data.ndim else np.resize(mask, new_shape))


def ndim(obj):
    """The number of dimensions."""
    return np.ndim(getdata(obj))


def shape(obj):
    """The length of each dimension."""
    return np.shape(getdata(obj))


def size(obj, axis=None):
    """The number of elements, or of those along an axis."""
    return np.size(getdata(obj), axis)


def left_shift(a, n):
    """The bits of a moved n places up."""
    return masked_array(np.left_shift(filled(a, 0), n), mask=getmask(a))


def right_shift(a, n):
    """The bits of a moved n places down."""
    return masked_array(np.right_shift(filled(a, 0), n), mask=getmask(a))


def put(a, indices, values, mode="raise"):
    """Set elements of a by their places in the flattened array."""
    if isinstance(a, MaskedArray):
        return a.put(indices, values, mode=mode)
    return np.put(a, indices, getdata(values), mode=mode)


def putmask(a, mask, values):
    """Set the elements of a where the mask is true, and their masks to the values' masks."""
    data, hidden = getdata(values), getmask(values)
    where = np.asarray(filled(mask, False), dtype=bool)
    if isinstance(a, MaskedArray):
        if a._mask is nomask:
            if hidden is not nomask:
                a._mask = make_mask_none(a.shape)
                np.copyto(a._mask, hidden, where=where)
        elif a._hardmask:
            if hidden is not nomask:
                a._mask |= hidden & where
        else:
            np.copyto(a._mask, getmaskarray(values), where=where)
        a = a._data
    np.copyto(a, data, where=where)


def diff(a, /, n=1, axis=-1, prepend=_NoValue, append=_NoValue):
    """The differences of neighbours along an axis, taken n times."""
    if n == 0:
        return a
    if n < 0:
        raise ValueError("order must be non-negative but got " + repr(n))
    a = asanyarray(a)
    if a.ndim == 0:
        raise ValueError("diff requires input that is at least one dimensional")
    [axis] = _axes_of(axis, a.ndim)

    def end(x):
        x = asanyarray(x)
        one = tuple(1 if k == axis else m for k, m in enumerate(a.shape))
        return x if x.ndim else array(np.broadcast_to(x._data, one), mask=np.broadcast_to(getmaskarray(x), one))

    parts = [p for p in ((None if prepend is _NoValue else end(prepend)), a, (None if append is _NoValue else end(append))) if p is not None]
    if len(parts) > 1:
        a = concatenate(parts, axis)
    ahead = (slice(None),) * axis
    for _ in range(n):
        step = not_equal if a.dtype.kind == "b" else np.subtract
        a = step(a[ahead + (slice(1, None),)], a[ahead + (slice(None, -1),)])
    return a


def where(condition, x=_NoValue, y=_NoValue):
    """x where the condition is true and y where it is false; masked where the condition is, or what it picks."""
    if (x is _NoValue) != (y is _NoValue):
        raise ValueError("Must provide both 'x' and 'y' or neither.")
    if x is _NoValue:
        return nonzero(condition)
    xd, yd, xm, ym = getdata(x), getdata(y), getmaskarray(x), getmaskarray(y)
    if x is masked and y is not masked:
        xd = np.zeros((), dtype=yd.dtype)
    elif y is masked and x is not masked:
        yd = np.zeros((), dtype=xd.dtype)
    chosen = np.asarray(filled(condition, False))
    mask = np.where(getmaskarray(condition), True, np.where(chosen, xm, ym))
    return masked_array(np.where(chosen, xd, yd), mask=_shrink_mask(mask))


def choose(indices, choices, out=None, mode="raise"):
    """The array made by taking each element from the choice with that number."""
    c = np.asarray(filled(indices, 0))
    masks = [True if x is masked else getmaskarray(x) for x in choices]
    data = [True if x is masked else filled(x) for x in choices]
    mask = make_mask(mask_or(np.asarray(np.choose(c, masks, mode=mode)), getmask(indices)))
    d = np.choose(c, data, mode=mode)
    if out is not None:
        if isinstance(out, MaskedArray):
            out._data[...] = d
            out.__setmask__(mask)
        else:
            out[...] = d
        return out
    result = _made(MaskedArray, np.asarray(d))
    result.__setmask__(mask)
    return result


def round(a, decimals=0, out=None):
    """a rounded to this many decimals."""
    if isinstance(a, MaskedArray):
        return a.round(decimals, out)
    if out is None:
        return np.round(a, decimals)
    return asanyarray(a).round(decimals, out)


def round_(a, decimals=0, out=None):
    """The same, under its old name."""
    _warnings.warn("numpy.ma.round_ is deprecated. Use numpy.ma.round instead.", DeprecationWarning, stacklevel=2)
    return round(a, decimals, out)


# ---------------------------------------------------------------- products

def _spread_masks(a, axis):
    """a with whole lines along an axis masked where any element is."""
    m = getmask(a)
    if m is nomask or not m.any():
        return a
    return masked_array(getdata(a), mask=m | m.any(axis=axis, keepdims=True))


def _product(f, a, b):
    """A matrix product with masked elements as 0, masked where no pair of elements is whole."""
    d = np.asarray(f(filled(a, 0), filled(b, 0)))
    none = np.asarray(f((~getmaskarray(a)).astype(np.int64), (~getmaskarray(b)).astype(np.int64)) == 0)
    return d, none if none.ndim or none else nomask


def dot(a, b, strict=False, out=None):
    """The matrix product; with `strict`, a masked element hides its whole row or column."""
    if strict and np.ndim(getdata(a)) and np.ndim(getdata(b)):
        a, b = _spread_masks(a, -1), _spread_masks(b, -1 if ndim(b) == 1 else -2)
    d, mask = _product(np.dot, a, b)
    if out is not None:
        out._data[...] = d
        out._mask = mask
        return out
    result = _made(get_masked_subclass(a, b), d)
    result.__setmask__(mask)
    return result


def inner(a, b):
    """The sums of products along the last axes, masked elements as 0."""
    fa, fb = filled(a, 0), filled(b, 0)
    d = np.inner(fa if fa.ndim else fa.reshape(1), fb if fb.ndim else fb.reshape(1))
    return _made(MaskedArray, d) if d.ndim else d


innerproduct = inner


def outer(a, b):
    """Every element of a times every element of b."""
    d = np.outer(filled(a, 0).ravel(), filled(b, 0).ravel())
    if getmask(a) is nomask and getmask(b) is nomask:
        return masked_array(d)
    return masked_array(d, mask=make_mask(_outer(np.logical_or, getmaskarray(a).ravel(), getmaskarray(b).ravel())))


outerproduct = outer


def _slid(f, a, v, mode, propagate_mask):
    """np.convolve or np.correlate; a masked element hides the results it is in, or those it is all of."""
    ma, mv = getmaskarray(a), getmaskarray(v)
    if propagate_mask:
        touched = [f(x.astype(np.int64), y.astype(np.int64), mode=mode) for x, y in ((ma, np.ones(mv.shape)), (np.ones(ma.shape), mv))]
        return masked_array(f(getdata(a), getdata(v), mode=mode), mask=touched[0] + touched[1] > 0)
    whole = f((~ma).astype(np.int64), (~mv).astype(np.int64), mode=mode)
    return masked_array(f(filled(a, 0), filled(v, 0), mode=mode), mask=whole == 0)


def correlate(a, v, mode="valid", propagate_mask=True):
    """The sums of products of v laid along a."""
    return _slid(np.correlate, a, v, mode, propagate_mask)


def convolve(a, v, mode="full", propagate_mask=True):
    """The convolution of a and v."""
    return _slid(np.convolve, a, v, mode, propagate_mask)


def allequal(a, b, fill_value=True):
    """Whether all elements are equal; masked ones are if `fill_value` says so."""
    m = mask_or(getmask(a), getmask(b))
    if m is nomask:
        return np.equal(getdata(a), getdata(b)).all()
    return np.all(np.equal(getdata(a), getdata(b)) | m) if fill_value else False


def allclose(a, b, masked_equal=True, rtol=1e-05, atol=1e-08):
    """Whether all elements are nearly equal; masked ones are if `masked_equal` says so."""
    x, y = masked_array(a, copy=False), masked_array(b, copy=False)
    y = masked_array(y, dtype=np.result_type(y.dtype, np.float16 if y.dtype.kind in "fc" else np.float64), copy=False)
    m = mask_or(getmask(x), getmask(y))
    infinite = np.logical_and(np.isinf(masked_array(x, copy=False, mask=m)._data), ~m)
    if not np.all(infinite == np.logical_and(np.isinf(y._data), ~y._mask)):
        return False
    if np.any(infinite):
        if not np.all(filled(x[infinite] == y[infinite], masked_equal)):
            return False
        x, y = x[~infinite], y[~infinite]
    return np.all(filled(less_equal(absolute(x - y), atol + rtol * absolute(y)), masked_equal))


# ---------------------------------------------------------------- making arrays

def _maker(name, settings=True):
    """A NumPy function that makes an array, giving a masked array with nothing masked."""
    function = getattr(np, name)

    def made(*args, fill_value=None, hardmask=False, **kwargs):
        like = args[0] if name.endswith("_like") and isinstance(args[0], MaskedArray) else None
        out = _made(MaskedArray, function(*(getdata(a) if isinstance(a, MaskedArray) else a for a in args), **kwargs), nomask, like)
        if like is not None:
            out._mask = like._mask if like._mask is nomask else like._mask.copy()
        return _settled(out, fill_value, hardmask)
    _named(made, function)
    if settings:
        extra = [_inspect.Parameter(p, _inspect.Parameter.KEYWORD_ONLY, default=d) for p, d in (("fill_value", None), ("hardmask", False))]
        signature = _inspect.signature(function) if _has_signature(function) else _inspect.Signature([])
        made.__signature__ = signature.replace(parameters=[*signature.parameters.values(), *extra])
    return made


def _settled(a, fill_value, hardmask):
    if fill_value is not None:
        a.fill_value = fill_value
    if hardmask:
        a._hardmask = True
    return a


arange, empty, identity, indices, ones, zeros = (_maker(name) for name in ("arange", "empty", "identity", "indices", "ones", "zeros"))
empty_like, frombuffer, fromfunction, ones_like, zeros_like = (
    _maker(name, settings=False) for name in ("empty_like", "frombuffer", "fromfunction", "ones_like", "zeros_like"))


def clip(a, a_min=_NoValue, a_max=_NoValue, out=None, *, min=_NoValue, max=_NoValue, fill_value=None, hardmask=False, **kwargs):
    """a with its elements brought between two limits."""
    low, high = (next((x for x in pair if x is not _NoValue), None) for pair in ((a_min, min), (a_max, max)))
    return _settled(asanyarray(a).clip(low, high, out, **kwargs).view(MaskedArray), fill_value, hardmask)


def squeeze(a, axis=None, *, fill_value=None, hardmask=False):
    """a without its dimensions of one."""
    return _settled(asanyarray(a).squeeze(axis), fill_value, hardmask)


def masked_all(shape, dtype=float):
    """An array with everything masked."""
    return masked_array(np.empty(shape, dtype), mask=np.ones(shape, dtype=bool))


def masked_all_like(arr):
    """An array like this one with everything masked."""
    data = np.empty_like(getdata(arr))
    return _made(MaskedArray, data, np.ones(data.shape, dtype=bool), arr)


# ---------------------------------------------------------------- statistics

def count_masked(arr, axis=None):
    """How many elements are masked."""
    return getmaskarray(arr).sum(axis)


def average(a, axis=None, weights=None, returned=False, *, keepdims=_NoValue):
    """The mean with each element counted as often as its weight says."""
    a = asarray(a)
    if axis is not None:
        axis = _axes_of(axis, a.ndim)
    if weights is None:
        avg = a.mean(axis, **_given(keepdims))
        scl = avg.dtype.type(a.count(axis)) if not np.ndim(a.count(axis)) else a.count(axis).astype(avg.dtype)
    else:
        wgt = asarray(weights)
        kinds = [a.dtype, wgt.dtype] + ([np.float64] if a.dtype.kind in "biu" else [])
        dt = np.result_type(*kinds)
        if a.shape != wgt.shape:
            if axis is None:
                raise TypeError("Axis must be specified when shapes of a and weights differ.")
            if wgt.shape != tuple(a.shape[ax] for ax in axis):
                raise ValueError("Shape of weights must be consistent with shape of a along specified axis.")
            wgt = wgt.transpose(tuple(np.argsort(axis).tolist()))
            wgt = wgt.reshape(tuple(n if ax in axis else 1 for ax, n in enumerate(a.shape)))
        if a._mask is not nomask:
            wgt = wgt * ~a._mask
            wgt = masked_array(wgt, mask=a._mask)
        scl = wgt.sum(axis=axis, dtype=dt, **_given(keepdims))
        avg = multiply(a.astype(dt), wgt.astype(dt)).sum(axis, **_given(keepdims)) / scl
    if not returned:
        return avg
    if np.shape(getdata(scl)) != np.shape(getdata(avg)):
        scl = np.broadcast_to(scl, avg.shape).copy()
    return avg, scl


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    """The middle of the sorted elements that are not masked; the mean of the two in the middle when there are two."""
    x = asanyarray(a)
    axes = tuple(range(x.ndim)) if axis is None else _axes_of(axis, x.ndim)
    others = [k for k in range(x.ndim) if k not in axes]
    rows = x.transpose(others + list(axes)).reshape([x.shape[k] for k in others] + [-1]) if x.ndim else x.reshape(1)
    real = x.dtype.kind in "fc"
    rows = sort(rows.soften_mask(), axis=-1, fill_value=np.inf if real else None)
    if rows.shape[-1] == 0:
        result = rows.mean(axis=-1)
    else:
        result = _middle(rows, real)
    if keepdims:
        result = (result if isinstance(result, MaskedArray) else np.asarray(result)).reshape([1 if k in axes else n for k, n in enumerate(x.shape)])
    if out is not None:
        if isinstance(out, MaskedArray):
            out._data[...] = getdata(result)
            out.__setmask__(getmask(result))
        else:
            out[...] = getdata(result)
        return out
    return result


def _middle(rows, real):
    """The median of each sorted row."""
    count = np.asarray(rows.count(axis=-1, keepdims=True))
    half = count // 2
    low = np.where(count % 2 == 1, half, np.maximum(half - 1, 0))
    both = np.take_along_axis(rows, np.concatenate([low, half.clip(None, rows.shape[-1] - 1)], axis=-1), -1)
    data, hidden = both._data, nomask
    if rows._mask is not nomask:
        hidden = rows._mask.all(axis=-1)
        # an element as large as what masked ones are sorted as may come after them: then it is that value
        data = np.where(both._mask, 0 if hidden.ndim else data, data)
        data = np.where(both._mask & ~np.asarray(hidden)[..., None], np.asarray(minimum_fill_value(rows), dtype=data.dtype), data)
    if real:
        middle = np.asarray(data.sum(axis=-1) / 2.0).astype(data.dtype)
        last = rows._data[..., -1]
        middle = np.where(np.isnan(last) & ~getmaskarray(rows)[..., -1], last, middle)      # nan sorts to the end
    else:
        middle = np.asarray(data.mean(axis=-1))
    if not middle.ndim:
        return masked if hidden else middle[()]
    return _made(MaskedArray, middle, hidden if hidden is nomask else np.asarray(hidden))


def _centred(x, y, rowvar, allow_masked):
    """The variables less their means as rows, and where they are not masked."""
    x = array(x, ndmin=2, copy=True, dtype=float)
    if not allow_masked and getmaskarray(x).any():
        raise ValueError("Cannot process masked data.")
    if x.shape[0] == 1:
        rowvar = True
    if y is not None:
        y = array(y, copy=False, ndmin=2, dtype=float)
        if not allow_masked and getmaskarray(y).any():
            raise ValueError("Cannot process masked data.")
        if y.shape == x.shape:                      # an observation that lacks one of the pair counts for neither
            both = np.logical_or(getmaskarray(x), getmaskarray(y))
            x, y = array(x._data, mask=both), array(y._data, mask=both)
        x = concatenate((x, y), 0 if rowvar else 1)
    if not rowvar:
        x = x.T
    there = (~getmaskarray(x)).astype(np.float64)
    return x - expand_dims(asanyarray(x.mean(axis=1)), 1), there


def cov(x, y=None, rowvar=True, bias=False, allow_masked=True, ddof=None):
    """The covariances of variables, each pair over the observations that have both."""
    if ddof is not None and ddof != int(ddof):
        raise ValueError("ddof must be an integer")
    if ddof is None:
        ddof = 0 if bias else 1
    x, there = _centred(x, y, rowvar, allow_masked)
    count = np.dot(there, there.T) - ddof
    with _quiet():
        data = np.dot(filled(x, 0), filled(x, 0).T) / count
    return array(data, mask=np.less_equal(count, 0)).squeeze()


def corrcoef(x, y=None, rowvar=True, allow_masked=True):
    """The correlations of variables."""
    corr = cov(x, y, rowvar, allow_masked=allow_masked)
    if corr.ndim < 2:
        return masked
    std = sqrt(corr.diagonal())
    corr /= multiply.outer(std, std)
    return corr


def vander(x, n=None):
    """The powers of x as the rows of a matrix; a masked element's row is 0."""
    out = np.vander(getdata(x), n)
    if getmask(x) is not nomask:
        out[getmask(x)] = 0
    return out


def polyfit(x, y, deg, rcond=None, full=False, w=None, cov=False):
    """np.polyfit of the points that have no masked part."""
    x, y = asarray(x), asarray(y)
    m = getmask(x)
    if y.ndim == 1:
        m = mask_or(m, getmask(y))
    elif y.ndim == 2:
        if getmask(y) is not nomask:
            m = mask_or(m, getmask(y).any(axis=1))
    else:
        raise TypeError("Expected a 1D or 2D array for y!")
    if w is not None:
        w = asarray(w)
        if w.ndim != 1:
            raise TypeError("expected a 1-d array for weights")
        if w.shape[0] != y.shape[0]:
            raise TypeError("expected w and y to have the same length")
        m = mask_or(m, getmask(w))
    x, y, w = (None if v is None else v._data if m is nomask else v._data[~m] for v in (x, y, w))
    return np.polyfit(x, y, deg, rcond, full, w, cov)


# ---------------------------------------------------------------- rows, columns and runs

def compress_nd(x, axis=None):
    """The data without the rows, columns and so on that have a masked element."""
    x = asarray(x)
    m = getmask(x)
    axes = tuple(range(x.ndim)) if axis is None else _axes_of(axis, x.ndim)
    if m is nomask or not m.any():
        return x._data
    if m.all():
        return np.array([])
    data = x._data
    for ax in axes:
        whole = ~m.any(axis=tuple(k for k in range(x.ndim) if k != ax))
        data = data[(slice(None),) * ax + (whole,)]
    return data


def _matrix(a, name):
    a = asarray(a)
    if a.ndim != 2:
        raise NotImplementedError(f"{name} works for 2D arrays only.")
    return a


def compress_rowcols(x, axis=None):
    """A matrix without its rows (axis 0), columns (axis 1), or both, that have a masked element."""
    return compress_nd(_matrix(x, "compress_rowcols"), axis=axis)


def compress_rows(a):
    """A matrix without the rows that have a masked element."""
    return compress_rowcols(_matrix(a, "compress_rows"), 0)


def compress_cols(a):
    """A matrix without the columns that have a masked element."""
    return compress_rowcols(_matrix(a, "compress_cols"), 1)


def mask_rowcols(a, axis=None):
    """A matrix with the rows (axis 0), columns (axis 1), or both, masked that have a masked element."""
    a = _matrix(array(a, subok=False), "mask_rowcols")
    m = getmask(a)
    if m is nomask or not m.any():
        return a
    mask = m.copy()
    if not axis:
        mask |= m.any(axis=1, keepdims=True)
    if axis in (None, 1, -1):
        mask |= m.any(axis=0, keepdims=True)
    a._mask = mask
    return a


def _no_axis(axis):
    if axis is not _NoValue:
        _warnings.warn("The axis argument has always been ignored, in future passing it will raise TypeError", DeprecationWarning,
                       stacklevel=3)


def mask_rows(a, axis=_NoValue):
    """A matrix with the rows masked that have a masked element."""
    _no_axis(axis)
    return mask_rowcols(a, 0)


def mask_cols(a, axis=_NoValue):
    """A matrix with the columns masked that have a masked element."""
    _no_axis(axis)
    return mask_rowcols(a, 1)


def _runs(flags):
    """The stretches of true elements, as slices."""
    out, start = [], 0
    for value, group in _itertools.groupby(np.asarray(flags).ravel().tolist()):
        n = len(list(group))
        if value:
            out.append(slice(start, start + n))
        start += n
    return out


def clump_masked(a):
    """The stretches of masked elements."""
    return [] if getmask(a) is nomask else _runs(getmask(a))


def clump_unmasked(a):
    """The stretches of elements that are not masked."""
    return [slice(0, a.size)] if getmask(a) is nomask else _runs(~getmask(a))


def flatnotmasked_contiguous(a):
    """The same, for the array as one row."""
    return clump_unmasked(a)


def flatnotmasked_edges(a):
    """The places of the first and the last element that are not masked; None if all are."""
    m = getmask(a)
    if m is nomask or not np.any(m):
        return np.array([0, a.size - 1])
    there = np.flatnonzero(~m)
    return there[[0, -1]] if len(there) else None


def notmasked_edges(a, axis=None):
    """The places of the first and last elements along an axis that are not masked."""
    a = asarray(a)
    if axis is None or a.ndim == 1:
        return flatnotmasked_edges(a)
    places = [array(part, mask=getmaskarray(a)) for part in np.indices(a.shape)]
    return [tuple(getattr(p, which)(axis).compressed() for p in places) for which in ("min", "max")]


def notmasked_contiguous(a, axis=None):
    """The stretches of elements that are not masked, for each row or column."""
    a = asarray(a)
    if a.ndim > 2:
        raise NotImplementedError("Currently limited to at most 2D array.")
    if axis is None or a.ndim == 1:
        return flatnotmasked_contiguous(a)
    return [flatnotmasked_contiguous(a[:, i] if axis == 0 else a[i]) for i in range(a.shape[(axis + 1) % 2])]


def ndenumerate(a, compressed=True):
    """The places and values of the elements; the masked ones only without `compressed`, as `masked`."""
    for (place, value), hidden in zip(np.ndenumerate(getdata(a)), getmaskarray(a).ravel().tolist()):
        if not hidden:
            yield place, value
        elif not compressed:
            yield place, masked


# ---------------------------------------------------------------- functions along axes

def apply_along_axis(func1d, axis, arr, *args, **kwargs):
    """The results of a function of one row, given every row along an axis."""
    arr = array(arr, copy=False, subok=True)
    [axis] = _axes_of(axis, arr.ndim)
    others = arr.shape[:axis] + arr.shape[axis + 1:]
    found = [func1d(arr[at[:axis] + (slice(None),) + at[axis:]], *args, **kwargs) for at in np.ndindex(*others)]
    if np.isscalar(found[0]) or not np.ndim(getdata(found[0])):
        inside = ()
    else:
        found, inside = [array(r, copy=False, subok=True) for r in found], np.shape(getdata(found[0]))
    dt = np.result_type(*(np.asarray(getdata(r)).dtype for r in found))
    data = np.stack([np.asarray(getdata(r), dtype=dt) for r in found]).reshape(others + inside)
    mask = np.stack([getmaskarray(r) for r in found]).reshape(others + inside)
    for k in range(len(inside)):                    # what each result has goes where the axis was
        data, mask = (np.moveaxis(x, len(others) + k, axis + k) for x in (data, mask))
    result = array(data, mask=nomask if _b.all(getmask(r) is nomask for r in found) else mask)
    result.fill_value = default_fill_value(result)
    return result


def apply_over_axes(func, a, axes):
    """func(a, axis) for one axis after the other."""
    val = asarray(a)
    for axis in np.atleast_1d(axes).tolist():
        axis = axis + val.ndim if axis < 0 else axis
        res = func(val, axis)
        if res.ndim != val.ndim:
            res = expand_dims(res, axis)
            if res.ndim != val.ndim:
                raise ValueError("function is not returning an array of the correct shape")
        val = res
    return val


# ---------------------------------------------------------------- sets; all masked elements are one value

def unique(ar1, return_index=False, return_inverse=False):
    """The different values, sorted, `masked` last; with their first places and what rebuilds the array, if asked for."""
    flat = asanyarray(ar1).ravel()
    hidden = getmaskarray(flat)
    there, gone = np.flatnonzero(~hidden), np.flatnonzero(hidden)
    values, first, back = np.unique(flat._data[there], return_index=True, return_inverse=True)
    first = there[first]
    inverse = np.full(flat.shape, len(values), dtype=np.intp)
    inverse[there] = back
    if len(gone):
        first = np.concatenate([first, gone[:1]])
        values = flat._data[first]
    mask = nomask
    if len(gone):
        mask = np.arange(len(values)) == len(values) - 1
    out = [_made(get_masked_subclass(ar1), values, mask, flat)]
    if return_index:
        out.append(first)
    if return_inverse:
        out.append(inverse.reshape(np.shape(getdata(ar1))))
    return tuple(out) if len(out) > 1 else out[0]


def ediff1d(arr, to_end=None, to_begin=None):
    """The differences of neighbours in the array as one row."""
    arr = asanyarray(arr).flat[:]
    ed = arr[1:] - arr[:-1]
    ends = [x for x in (to_begin, ed, to_end) if x is not None]
    return hstack(ends) if len(ends) > 1 else ed


def intersect1d(ar1, ar2, assume_unique=False):
    """The values in both."""
    aux = concatenate((ar1, ar2) if assume_unique else (unique(ar1), unique(ar2)))
    aux.sort()
    return aux[:-1][aux[1:] == aux[:-1]]


def setxor1d(ar1, ar2, assume_unique=False):
    """The values in one and not in the other."""
    aux = concatenate((ar1, ar2) if assume_unique else (unique(ar1), unique(ar2)), axis=None)
    if aux.size == 0:
        return aux
    aux.sort()
    values = aux.filled()
    changes = np.concatenate(([True], values[1:] != values[:-1], [True]))
    return aux[changes[1:] == changes[:-1]]


def in1d(ar1, ar2, assume_unique=False, invert=False):
    """Whether each element of ar1, as one row, is in ar2."""
    back = None
    if not assume_unique:
        ar1, back = unique(ar1, return_inverse=True)
        ar2 = unique(ar2)
    both = concatenate((ar1, ar2))
    order = both.argsort(kind="mergesort")
    row = both[order]
    next_to = row[1:] != row[:-1] if invert else row[1:] == row[:-1]
    flag = concatenate((next_to, [invert]))
    found = flag[order.argsort(kind="mergesort")[:len(ar1)]]
    return found if back is None else found[back]


def isin(element, test_elements, assume_unique=False, invert=False):
    """Whether each element is among the test elements."""
    element = asarray(element)
    return in1d(element, test_elements, assume_unique=assume_unique, invert=invert).reshape(element.shape)


def union1d(ar1, ar2):
    """The values in either."""
    return unique(concatenate((ar1, ar2), axis=None))


def setdiff1d(ar1, ar2, assume_unique=False):
    """The values of ar1 that are not in ar2."""
    if assume_unique:
        ar1 = asarray(ar1).ravel()
    else:
        ar1, ar2 = unique(ar1), unique(ar2)
    return ar1[in1d(ar1, ar2, assume_unique=True, invert=True)]


class _Joiner:
    """ma.mr_[a, b, 1:5]: arrays, numbers and ranges one after the other."""

    def __getitem__(self, key):
        if isinstance(key, str):
            raise MAError("Unavailable for masked array.")
        parts = key if isinstance(key, tuple) else (key,)
        data = np.r_[tuple(p._data[()] if isinstance(p, MaskedArray) else p for p in parts)]
        mask = np.r_[tuple(p if isinstance(p, str) else getmaskarray(np.r_[p] if isinstance(p, slice) else p)[()] for p in parts)]
        return _made(MaskedArray, data, _shrink_mask(mask))

    def __len__(self):
        return 0


mr_ = _Joiner()
