"""What NumPy has around its arrays: the iterator a.flat, a.ctypes, np.broadcast, np.matrix, np.lib.stride_tricks, files of plain
numbers, and whether two arrays share memory.
"""
import builtins as _b
import ctypes as _ct
import io as _io
import math as _math
import operator as _operator
import os as _os
import pickle as _pickle
import re as _re
import warnings as _warnings

import party.numpy as np

from . import _wide

# ---------------------------------------------------------------- a.flat

class flatiter:
    """All the elements of an array one after the other; can be indexed and assigned to as one row."""

    def __init__(self, a):
        self._array, self.index = a, 0

    base = property(lambda self: self._array)
    coords = property(lambda self: tuple(int(i) for i in np.unravel_index(self.index, self._array.shape)) if self._array.size and self.index < self._array.size else
                      (self._array.shape[0], *[0] * (self._array.ndim - 1)) if self._array.ndim else ())

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= self._array.size:
            raise StopIteration
        self.index += 1
        return self._one(self.index - 1)

    def _one(self, at):
        a = self._array
        place = []
        for n in a.shape[::-1]:
            at, i = divmod(at, n)
            place.append(i)
        return a[tuple(place[::-1])]

    def __len__(self):
        return self._array.size

    def __array__(self, dtype=None, copy=None):
        return np.array(self._array.ravel(), dtype=dtype, copy=copy)

    def copy(self):
        """The elements in one row."""
        return self._array.flatten()

    def _checked(self, index):
        if isinstance(index, tuple):
            if len(index) > 1:
                raise IndexError("unsupported iterator index")
            index = index[0] if index else Ellipsis
        if index is None or isinstance(index, (float, str)):
            raise IndexError("unsupported iterator index")
        if isinstance(index, _b.bool):
            return slice(0, 1 if index else 0)
        if isinstance(index, (list, np.ndarray)):
            index = np.asarray(index)
            if index.dtype.kind == "f" and index.size:
                raise IndexError("unsupported iterator index")
        return index

    def __getitem__(self, index):
        index = self._checked(index)
        if hasattr(type(index), "__index__") and not isinstance(index, np.ndarray):
            at, n = _operator.index(index), self._array.size
            if not -n <= at < n:
                raise IndexError(f"index {at} is out of bounds for size {n}")
            return self._one(at % n)
        row = self._array.ravel()[index]
        return row.copy() if np._f_same_block(np.asarray(row), np.asarray(self._array)) else row

    def __setitem__(self, index, value):
        a, index = self._array, self._checked(index)
        if not a.flags.writeable:
            raise ValueError("underlying array is read-only")
        one = hasattr(type(index), "__index__") and not isinstance(index, np.ndarray)
        if one:
            at = _operator.index(index)
            if not -a.size <= at < a.size:
                raise IndexError(f"index {at} is out of bounds for size {a.size}")
            place = np.unravel_index(at % a.size, a.shape)
            a[tuple(int(i) for i in place)] = np.asarray(value).reshape(-1)[0] if not isinstance(value, tuple) and np.size(value) > 1 and a.dtype.kind != "O" else value
            return
        places = np.arange(a.size)[index]
        if a.dtype.kind != "O" or isinstance(value, (list, np.ndarray)):
            values = (np.array(value, copy=None, subok=False, dtype=a.dtype) if not isinstance(value, np.ndarray) else np.asarray(value)).reshape(-1)
        else:
            values = _wide.packed([value], (1,), a.dtype)
        if not places.size or not values.size:
            if places.size:
                raise ValueError("could not broadcast input array")
            return
        if values.size != places.size:
            values = np.resize(values, places.shape)
        plain = np.asarray(a)
        if plain.flags.c_contiguous:
            plain.reshape(-1)[places] = values
        else:
            row = plain.flatten()
            row[places] = values
            plain[...] = row.reshape(a.shape)

    __hash__ = None


def _row_compare(name):
    def method(self, other):
        return getattr(_operator, name)(self.copy(), np.asarray(other) if isinstance(other, flatiter) else other)
    return method


for _name in ("eq", "ne", "lt", "le", "gt", "ge"):
    setattr(flatiter, f"__{_name}__", _row_compare(_name))


# ---------------------------------------------------------------- a.ctypes

class _Ctypes:
    """a.ctypes: the array's memory for ctypes."""

    def __init__(self, a):
        self._array = a

    data = property(lambda self: np._f_address(self._array))
    shape = property(lambda self: self.shape_as(_ct.c_int64))
    strides = property(lambda self: self.strides_as(_ct.c_int64))
    _as_parameter_ = property(lambda self: self.data_as(_ct.c_void_p))

    def data_as(self, obj):
        """The memory as a pointer of this type."""
        pointer = _ct.cast(_ct.c_void_p(self.data), obj)
        pointer._arr = self._array
        return pointer

    def shape_as(self, obj):
        """The shape as an array of this type."""
        return (obj * self._array.ndim)(*self._array.shape)

    def strides_as(self, obj):
        """The steps as an array of this type."""
        return (obj * self._array.ndim)(*self._array.strides)

    def get_data(self):
        return self.data

    def get_shape(self):
        return self.shape

    def get_strides(self):
        return self.strides

    def get_as_parameter(self):
        return self._as_parameter_


class _Struct(_ct.Structure):
    """What the capsule in __array_struct__ holds."""
    _fields_ = [("two", _ct.c_int), ("nd", _ct.c_int), ("kind", _ct.c_char), ("itemsize", _ct.c_int), ("flags", _ct.c_int),
                ("shape", _ct.POINTER(_ct.c_ssize_t)), ("strides", _ct.POINTER(_ct.c_ssize_t)), ("data", _ct.c_void_p), ("descr", _ct.py_object)]


_structs = {}           # the structures, by address, as long as their capsules live


@_ct.CFUNCTYPE(None, _ct.c_void_p)
def _struct_gone(capsule):
    _structs.pop(_pointer_of(capsule, None), None)


_pointer_of = _ct.PYFUNCTYPE(_ct.c_void_p, _ct.c_void_p, _ct.c_char_p)(("PyCapsule_GetPointer", _ct.pythonapi))
_new_capsule = _ct.PYFUNCTYPE(_ct.py_object, _ct.c_void_p, _ct.c_char_p, _ct.c_void_p)(("PyCapsule_New", _ct.pythonapi))


def struct_of(a):
    """a.__array_struct__."""
    plain = a if type(a) is np.ndarray else np._n_bare(a)
    f, d = plain.flags, plain.dtype
    told = _Struct(2, a.ndim, d.kind.encode(), d.itemsize, f.c_contiguous + 2 * f.f_contiguous + 0x100 * f.aligned + 0x200 * d.isnative + 0x400 * f.writeable,
                   (_ct.c_ssize_t * a.ndim)(*a.shape), (_ct.c_ssize_t * a.ndim)(*a.strides), np._f_address(plain), d)
    address = _ct.addressof(told)
    _structs[address] = told, plain
    return _new_capsule(address, None, _ct.cast(_struct_gone, _ct.c_void_p))


# ---------------------------------------------------------------- np.broadcast

class broadcast:
    """Several arrays stretched to one shape, and their elements side by side."""

    def __init__(self, *args):
        if len(args) > 64:
            raise ValueError(f"Need at least 0 and at most 64 array objects.")
        self._arrays = []
        for a in args:
            self._arrays += a._arrays if isinstance(a, broadcast) else [np.asarray(a)]
        if len(self._arrays) > 64:
            raise ValueError(f"Need at least 0 and at most 64 array objects.")
        self.shape = np.broadcast_shapes(*(a.shape for a in self._arrays))
        self.ndim = self.nd = len(self.shape)
        self.size, self.numiter, self.index = _math.prod(self.shape), len(self._arrays), 0

    @property
    def iters(self):
        """An iterator over each of the stretched arrays."""
        return tuple(flatiter(np._stretch(a, self.shape)) for a in self._arrays)

    def reset(self):
        """Starts again."""
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= self.size or not self._arrays:
            raise StopIteration
        if not self.index:
            self._rows = [flatiter(np._stretch(a, self.shape)) for a in self._arrays]
        self.index += 1
        return tuple(row._one(self.index - 1) for row in self._rows)


# ---------------------------------------------------------------- np.lib.stride_tricks

def as_strided(x, shape=None, strides=None, subok=False, writeable=True, *, check_bounds=None):
    """A window on x's memory with any shape and steps. Nothing is checked unless `check_bounds` is true."""
    a = np.array(x, copy=None, subok=subok)
    plain = a if type(a) is np.ndarray else np._n_bare(a)
    dims = a.shape if shape is None else (int(shape),) if hasattr(type(shape), "__index__") else tuple(_operator.index(n) for n in shape)
    steps = None if strides is None else (int(strides),) if hasattr(type(strides), "__index__") else tuple(_operator.index(n) for n in strides)
    if steps is None:
        steps = plain.strides if shape is None else tuple(np._natural(dims, a.itemsize))
    if len(dims) != len(steps):
        raise ValueError("mismatch in length of strides and shape")
    if _b.any(n < 0 for n in dims):
        raise ValueError("negative dimensions are not allowed")
    if check_bounds:
        _within(plain, dims, steps)
    out = plain._window(0, dims, steps)
    if type(a) is not np.ndarray:
        out = np._finalized(type(a), out, a)
    if not writeable or not a.flags.writeable:
        out.flags.writeable = False
    return out


def _within(a, dims, steps):
    """An error when a window goes out of the memory of the array at its root."""
    if not _math.prod(dims):
        return
    owner = a
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    low, high = byte_bounds(owner)
    start = np._f_address(a)
    first = start + _b.sum((n - 1) * s for n, s in zip(dims, steps) if s < 0)
    last = start + _b.sum((n - 1) * s for n, s in zip(dims, steps) if s > 0) + a.itemsize
    if first < low or last > high:
        raise ValueError(f"Given shape and strides would access memory out of bounds. View bounds: {first - low} to {last - low}, base bounds: 0 to {high - low}.")


def byte_bounds(a):
    """Where an array's memory starts and ends."""
    low = np._f_address(np._n_bare(a) if type(a) is not np.ndarray else a)
    high = low + a.itemsize
    if not a.size:
        return low, low
    for n, s in zip(a.shape, a.strides):
        if s < 0:
            low += (n - 1) * s
        else:
            high += (n - 1) * s
    return low, high


def sliding_window_view(x, window_shape, axis=None, *, subok=False, writeable=False):
    """All windows of a shape on an array, as new dimensions at the end."""
    window = tuple(window_shape) if np.iterable(window_shape) else (window_shape,)
    x = np.array(x, copy=None, subok=subok)
    if _b.any(n < 0 for n in window):
        raise ValueError("`window_shape` cannot contain negative values")
    if axis is None:
        axes = tuple(range(x.ndim))
        if len(window) != len(axes):
            raise ValueError(f"Since axis is None, must provide window_shape for all dimensions of `x`; got {len(window)} window_shape elements and `x.ndim` is {x.ndim}.")
    else:
        axes = np._lib.normalize_axis_tuple(axis, x.ndim, allow_duplicate=True)
        if len(window) != len(axes):
            raise ValueError(f"Must provide matching length window_shape and axis; got {len(window)} window_shape elements and {len(axes)} axes elements.")
    dims = list(x.shape)
    for ax, n in zip(axes, window):
        if dims[ax] < n:
            raise ValueError("window shape cannot be larger than input array shape")
        dims[ax] -= n - 1
    return as_strided(x, tuple(dims) + window, x.strides + tuple(x.strides[ax] for ax in axes), subok=subok, writeable=writeable)


def broadcast_to(array, shape, subok=False):
    """An array as a window of a larger shape, its dimensions of one repeated; it cannot be written to."""
    shape = tuple(shape) if np.iterable(shape) else (shape,)
    a = np.array(array, copy=None, subok=subok)
    if not shape and a.shape:
        raise ValueError("cannot broadcast a non-scalar to a scalar array")
    if _b.any(n < 0 for n in shape):
        raise ValueError("all elements of broadcast shape must be non-negative")
    if len(a.shape) > len(shape) or not _b.all(n in (1, m) for n, m in zip(a.shape[::-1], shape[::-1])):
        raise ValueError(f"operands could not be broadcast together with remapped shapes [original->remapped]: {a.shape}  and requested shape {shape}".replace(", ", ",")
                         if len(a.shape) <= len(shape) else "input operand has more dimensions than allowed by the axis remapping")
    plain = a if type(a) is np.ndarray else np._n_bare(a)
    out = np._stretch(plain, shape)
    out = out if out is not plain else plain._window(0, plain.shape, plain.strides)
    if type(a) is not np.ndarray:
        out = np._finalized(type(a), out, a)
    out.flags.writeable = False
    return out


def broadcast_arrays(*args, subok=False):
    """The arrays, each stretched to the shape they all go together in."""
    arrays = [np.array(a, copy=None, subok=subok) for a in args]
    shape = np.broadcast_shapes(*(a.shape for a in arrays))
    out = []
    for a in arrays:
        if a.shape != shape:
            plain = a if type(a) is np.ndarray else np._n_bare(a)
            a = np._stretch(plain, shape) if type(a) is np.ndarray else np._finalized(type(a), np._stretch(plain, shape), a)
        out.append(a)
    return tuple(out)


class _StrideTricks:
    """np.lib.stride_tricks."""
    as_strided, sliding_window_view = staticmethod(as_strided), staticmethod(sliding_window_view)


# ---------------------------------------------------------------- shared memory

def may_share_memory(a, b, /, max_work=None):
    """Whether the stretches of memory of two arrays overlap."""
    a, b = (x if isinstance(x, np.ndarray) else np.asarray(x) for x in (a, b))
    if max_work:
        return shares_memory(a, b, max_work)
    (low, high), (first, last) = byte_bounds(a), byte_bounds(b)
    return low < last and first < high and _b.bool(a.size and b.size)


def _offsets(a, low):
    """Every byte the elements of an array take, counted from `low`, as a set of starts."""
    places = {np._f_address(a) - low}
    for n, s in zip(a.shape, a.strides):
        places = {p + i * s for p in places for i in range(n)} if s else places
    return places


def shares_memory(a, b, /, max_work=-1):
    """Whether two arrays have an element's memory in common."""
    a, b = (x if isinstance(x, np.ndarray) else np.asarray(x) for x in (a, b))
    a, b = (x if type(x) is np.ndarray else np._n_bare(x) for x in (a, b))
    if not may_share_memory(a, b):
        return False
    if a.flags.forc and b.flags.forc:
        return True
    low = _b.min(byte_bounds(a)[0], byte_bounds(b)[0])
    mine, theirs = _offsets(a, low), _offsets(b, low)
    if a.itemsize > 1 or b.itemsize > 1:
        mine, theirs = ({p + k for p in s for k in range(n)} for s, n in ((mine, a.itemsize), (theirs, b.itemsize)))
    return not mine.isdisjoint(theirs)


# ---------------------------------------------------------------- files of plain numbers

def _opened(file, mode):
    """(a file object, is it ours to close)."""
    if hasattr(file, "read" if "r" in mode else "write"):
        return file, False
    return open(_os.fspath(file), mode), True


def fromfile(file, dtype=float, count=-1, sep="", offset=0, *, like=None):
    """An array of the numbers in a file: as bytes, or as text with something between them."""
    dt = np.dtype(dtype)
    if offset and sep:
        raise TypeError("'offset' argument only permitted for binary files")
    if not isinstance(count, (int, np.integer)):
        raise TypeError(f"'{type(count).__name__}' object cannot be interpreted as an integer")
    if dt.hasobject:
        raise ValueError("Cannot read into object array")
    fid, own = _opened(file, "rb")
    try:
        if sep:
            here = fid.tell()
            text = fid.read()
            text = text.decode("latin-1") if isinstance(text, bytes) else text
            out, used = numbers_in(text, dt, count, sep)
            if not own:
                fid.seek(here + used)
            return out
        if offset:
            fid.seek(offset, 1)
        raw = fid.read() if count < 0 else fid.read(count * dt.itemsize)
        raw = raw[:len(raw) // dt.itemsize * dt.itemsize] if dt.itemsize else raw
        return np.frombuffer(bytearray(raw), dtype=dt).copy() if raw else np.empty(0, dtype=dt)
    finally:
        if own:
            fid.close()


_NUMBER = _re.compile(r"[+-]?(?:nan(?:\([0-9A-Za-z_]*\))?|inf(?:inity)?|(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)", _re.IGNORECASE)
_WHOLE = _re.compile(r"[+-]?\d+")


def numbers_in(text, dt, count, sep):
    """(the numbers at the start of a text, how much of the text they take)."""
    between = _re.compile(r"\s*".join(map(_re.escape, sep.split())).join((r"\s*", r"\s*")))
    one = _WHOLE if dt.kind in "iub" else _NUMBER if dt.kind == "f" else None
    found, at, over = [], len(text) - len(text.lstrip()), False
    while count < 0 or len(found) < count:
        if at >= len(text):
            over = True
            break
        if one is None:                 # anything else goes on to the separator
            stop = between.search(text, at)
            while stop and stop.end() == stop.start():
                stop = between.search(text, stop.end() + 1)
            word = text[at:stop.start() if stop else len(text)].strip()
        else:
            number = one.match(text, at)
            word = number.group() if number else ""
        try:
            found.append(_wide.read_number(word.split("(")[0], dt) if dt.kind != "b" else int(word) != 0)
        except ValueError:
            break
        at += len(word)
        if at >= len(text) or count == len(found):
            over = True
            break
        mark = between.match(text, at)
        if not mark or mark.end() == at:
            break
        at = mark.end()
    if not over and count != len(found):
        raise ValueError("string or file could not be read to its end due to unmatched data")
    return np.array(found, dtype=dt), at


def tofile(a, fid, sep="", format="%s"):
    """Writes the elements of an array to a file, as bytes or as text."""
    file, own = _opened(fid, "wb")
    try:
        if sep:
            words = [format % (x,) if format != "%s" else str(x if not isinstance(x, np.generic) else x) for x in a.reshape(-1)]
            file.write(sep.join(words).encode("latin-1") if own or "b" in getattr(file, "mode", "b") else sep.join(words))
        else:
            if a.dtype.hasobject:
                raise OSError("cannot write object arrays to a file in binary mode")
            file.write(a.tobytes())
        if not own:
            file.flush()
    finally:
        if own:
            file.close()


def dump(a, file):
    """A pickle of the array in a file."""
    if hasattr(file, "write"):
        _pickle.dump(a, file, protocol=2)
        return
    with open(_os.fspath(file), "wb") as f:
        _pickle.dump(a, f, protocol=2)


# ---------------------------------------------------------------- pickles

def reconstruct(subtype, shape, dtype):
    """An empty array of a class for a pickle to fill."""
    return np.ndarray.__new__(subtype, shape, dtype)


def from_pickled_buffer(buf, dtype, shape, order, axis_order=None):
    """An array on memory that came beside a pickle."""
    a = np.frombuffer(buf, dtype=dtype)
    return a.reshape(shape, order="F" if order == "F" else "C")


def state(a):
    """What pickle keeps of an array beside its class."""
    turned = a.flags.fnc
    return (1, a.shape, a.dtype, turned, _wide.elements(a.T if turned else a) if a.dtype.hasobject else a.tobytes("F" if turned else "C"))


def set_state(a, told):
    """Fills an array made by reconstruct."""
    _, shape, dtype, turned, raw = told if len(told) == 5 else (0, *told)
    dims = shape[::-1] if turned else shape
    if dtype.hasobject:
        made = _wide.packed(list(raw), dims, dtype)
    else:
        made = np._new(dims, dtype)
        raw = raw.encode("latin-1") if isinstance(raw, str) else raw
        if made.size:
            _ct.memmove(np._f_address(made), bytes(raw), made.nbytes)
    np._become(a, made.T if turned else made)


# ---------------------------------------------------------------- np.matrix

class matrix(np.ndarray):
    """An array that always has two dimensions and whose * is the matrix product."""
    __array_priority__ = 10.0

    def __new__(cls, data, dtype=None, copy=True):
        _warnings.warn("the matrix subclass is not the recommended way to represent matrices or deal with linear algebra (see "
                       "https://docs.scipy.org/doc/numpy/user/numpy-for-matlab-users.html). Please adjust your code to use regular ndarray.",
                       PendingDeprecationWarning, stacklevel=2)
        if isinstance(data, matrix) and not copy and (dtype is None or data.dtype == dtype):
            return data
        if isinstance(data, str):
            data = _rows_of(data)
        a = np.array(data, dtype=dtype, copy=True if copy else None)
        if a.ndim > 2:
            raise ValueError("matrix must be 2-dimensional")
        a = a.reshape(1, -1) if a.ndim < 2 else a
        return a.view(cls)

    def __array_finalize__(self, obj):
        self._getitem_again = False
        if isinstance(obj, matrix) and obj._getitem_again:
            return
        if self.ndim == 2:
            return
        if self.ndim > 2:
            dims = tuple(n for n in self.shape if n > 1)
            if len(dims) > 2:
                raise ValueError("shape too large to be a matrix.")
            if len(dims) == 2:
                np.ndarray.shape.__set__(self, dims)
                return
        else:
            dims = self.shape
        np.ndarray.shape.__set__(self, (1, 1) if not dims else (1, dims[0]))

    def __getitem__(self, index):
        self._getitem_again = True
        try:
            out = np.ndarray.__getitem__(self, index)
        finally:
            self._getitem_again = False
        if not isinstance(out, np.ndarray):
            return out
        if out.ndim == 0:
            return out[()]
        if out.ndim == 1:
            column = isinstance(index, tuple) and len(index) > 1 and np.isscalar(index[1])
            np.ndarray.shape.__set__(out, (out.shape[0], 1) if column else (1, out.shape[0]))
        return out

    def __mul__(self, other):
        if isinstance(other, (np.ndarray, list, tuple)):
            return np.dot(self, asmatrix(other))
        if np.isscalar(other) or not hasattr(other, "__rmul__"):
            return np.dot(self, other)
        return NotImplemented

    def __rmul__(self, other):
        return np.dot(other, self)

    def __imul__(self, other):
        self[:] = self * other
        return self

    def __pow__(self, other):
        return np.linalg.matrix_power(self, other)

    def __ipow__(self, other):
        self[:] = self ** other
        return self

    def __rpow__(self, other):
        return NotImplemented

    def _aligned(self, result, axis):
        """A reduction's result as a row, a column or one number."""
        return result[0, 0] if axis is None else result if axis == 0 else result.transpose()

    def _kept(name):
        def method(self, axis=None, dtype=None, out=None, **more):
            result = getattr(np.ndarray, name)(np.asarray(self), axis, dtype, out, keepdims=True, **more)
            return _collapsed(result.view(type(self)) if isinstance(result, np.ndarray) else result, axis)
        method.__name__ = name
        return method

    sum, mean, prod = _kept("sum"), _kept("mean"), _kept("prod")

    def std(self, axis=None, dtype=None, out=None, ddof=0):
        return _collapsed(np.ndarray.std(np.asarray(self), axis, dtype, out, ddof, keepdims=True).view(type(self)), axis)

    def var(self, axis=None, dtype=None, out=None, ddof=0):
        return _collapsed(np.ndarray.var(np.asarray(self), axis, dtype, out, ddof, keepdims=True).view(type(self)), axis)

    def _plain_kept(name):
        def method(self, axis=None, out=None):
            result = getattr(np.ndarray, name)(np.asarray(self), axis, out, keepdims=True)
            return _collapsed(result.view(type(self)), axis)
        method.__name__ = name
        return method

    any, all, max, min = _plain_kept("any"), _plain_kept("all"), _plain_kept("max"), _plain_kept("min")
    del _kept, _plain_kept

    def argmax(self, axis=None, out=None):
        return _collapsed(np.ndarray.argmax(np.asarray(self), axis, out, keepdims=True).view(type(self)), axis)

    def argmin(self, axis=None, out=None):
        return _collapsed(np.ndarray.argmin(np.asarray(self), axis, out, keepdims=True).view(type(self)), axis)

    def ptp(self, axis=None, out=None):
        result = np.ptp(np.asarray(self), axis, out, keepdims=True)
        return _collapsed(result.view(type(self)), axis)

    def squeeze(self, axis=None):
        return np.ndarray.squeeze(self, axis=axis)

    def flatten(self, order="C"):
        return np.ndarray.flatten(self, order=order)

    def ravel(self, order="C"):
        return np.ndarray.ravel(self, order=order)

    def tolist(self):
        return np.asarray(self).tolist()

    @property
    def I(self):
        """The inverse."""
        m, n = self.shape
        return asmatrix(np.linalg.inv(self) if m == n else np.linalg.pinv(self))

    A = property(lambda self: np.asarray(self), doc="The plain array.")
    A1 = property(lambda self: np.asarray(self).ravel(), doc="The plain array in one row.")
    T = property(lambda self: self.transpose(), doc="The rows as columns.")
    H = property(lambda self: self.transpose().conjugate() if self.dtype.kind == "c" else self.transpose(), doc="The same, conjugated.")
    getI, getA, getA1, getT, getH = I.fget, A.fget, A1.fget, T.fget, H.fget


def _collapsed(result, axis):
    return result[0, 0] if axis is None else result


def _rows_of(text):
    """The rows in "1 2; 3 4"."""
    for mark in "[]":
        text = text.replace(mark, "")
    rows = []
    for line in text.split(";"):
        row = []
        for word in line.replace(",", " ").split():
            row.append(int(word) if word.lstrip("+-").isdigit() else float(word) if not word.endswith("j") else complex(word))
        if rows and len(row) != len(rows[0]):
            raise ValueError("Rows not the same size.")
        rows.append(row)
    return rows


def asmatrix(data, dtype=None):
    """data as a matrix, the same memory if it can be."""
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", PendingDeprecationWarning)
        return matrix(data, dtype=dtype, copy=False)


def bmat(obj, ldict=None, gdict=None):
    """A matrix out of blocks."""
    if isinstance(obj, (tuple, list)):
        rows = [np.concatenate(r, axis=-1) if not isinstance(r, np.ndarray) else r for r in obj]
        if isinstance(obj[0], np.ndarray):
            return asmatrix(np.concatenate(obj, axis=-1))
        return asmatrix(np.concatenate(rows, axis=0))
    if isinstance(obj, np.ndarray):
        return asmatrix(obj)
    names = {**(gdict or {}), **(ldict or {})}
    return bmat([[names[w] for w in line.replace(",", " ").split()] for line in obj.split(";")])


# ---------------------------------------------------------------- arrays that live in a file

class memmap(np.ndarray):
    """An array whose memory is a file."""
    __array_priority__ = -100.0

    def __new__(subtype, filename, dtype=np.uint8, mode="r+", offset=0, shape=None, order="C"):
        import mmap
        mode = {"readonly": "r", "copyonwrite": "c", "readwrite": "r+", "write": "w+"}.get(mode, mode)
        if mode not in ("r", "c", "r+", "w+"):
            raise ValueError("mode must be one of ['r', 'c', 'r+', 'w+', 'readonly', 'copyonwrite', 'readwrite', 'write'] (got {!r})".format(mode))
        if mode == "w+" and shape is None:
            raise ValueError("shape must be given if mode == 'w+'")
        own = not hasattr(filename, "read")
        file = open(_os.fspath(filename), ("r" if mode == "c" else mode) + "b") if own else filename
        try:
            file.seek(0, 2)
            length = file.tell()
            d = np.dtype(dtype)
            if shape is None:
                if (length - offset) % d.itemsize:
                    raise ValueError("Size of available data is not a multiple of the data-type size.")
                shape = ((length - offset) // d.itemsize,)
            elif not isinstance(shape, tuple):
                shape = (shape,) if hasattr(type(shape), "__index__") else tuple(shape)
            shape = tuple(_operator.index(n) for n in shape)
            size = offset + _math.prod(shape) * d.itemsize
            if mode in ("w+", "r+"):
                size = _b.max(size, 1)          # (a file without bytes cannot be mapped)
                if length < size:
                    file.seek(size - 1, 0)
                    file.write(b"\0")
                    file.flush()
            access = {"c": mmap.ACCESS_COPY, "r": mmap.ACCESS_READ}.get(mode, mmap.ACCESS_WRITE)
            start = offset - offset % mmap.ALLOCATIONGRANULARITY
            size -= start
            if not size and start > 0:
                size, start = size + mmap.ALLOCATIONGRANULARITY, start - mmap.ALLOCATIONGRANULARITY
            memory = mmap.mmap(file.fileno(), size, access=access, offset=start)
            self = np.ndarray.__new__(subtype, shape, dtype=d, buffer=memory, offset=offset - start, order=order)
            self._mmap, self.offset, self.mode = memory, offset, mode
            name = getattr(file, "name", None)
            self.filename = filename.resolve() if isinstance(filename, _os.PathLike) and hasattr(filename, "resolve") else _os.path.abspath(name) if isinstance(name, str) else None
        finally:
            if own:
                file.close()
        return self

    def __array_finalize__(self, obj):
        same = hasattr(obj, "_mmap") and np.may_share_memory(self, obj)
        for name in ("_mmap", "filename", "offset", "mode"):
            setattr(self, name, getattr(obj, name, None) if same else None)

    def flush(self):
        """Writes what was changed to the file."""
        base = self.base
        if base is not None and hasattr(base, "flush"):
            base.flush()
        elif self._mmap is not None:
            self._mmap.flush()

    def __array_wrap__(self, arr, context=None, return_scalar=False):
        arr = super().__array_wrap__(arr, context)
        if self is arr or type(self) is not memmap:
            return arr
        return arr[()] if return_scalar else arr.view(np.ndarray)

    def __getitem__(self, index):
        out = super().__getitem__(index)
        return out.view(type=np.ndarray) if type(out) is memmap and out._mmap is None else out


# ---------------------------------------------------------------- dtypes by name and kind

_TYPE_NAMES = {"S1": "character", "?": "bool", "b": "signed char", "B": "unsigned char", "h": "short", "H": "unsigned short", "i": "integer", "I": "unsigned integer",
               "l": "long integer", "L": "unsigned long integer", "q": "long long integer", "Q": "unsigned long long integer", "f": "single precision",
               "d": "double precision", "g": "long precision", "F": "complex single precision", "D": "complex double precision",
               "G": "complex long double precision", "S": "string", "U": "unicode", "V": "void", "O": "object"}


def typename(char):
    """What a type character stands for, in words."""
    _warnings.warn("`np.typename` is deprecated. Use `numpy.dtype.name` instead.", DeprecationWarning, stacklevel=2)
    return _TYPE_NAMES[char]


def mintypecode(typechars, typeset="GDFgdf", default="d"):
    """The character of the smallest type that all of some can be cast to."""
    chars = [x if isinstance(x, str) else np.asarray(x).dtype.char for x in typechars]
    found = {c for c in chars if c in typeset}
    if not found:
        return default
    if "F" in found and "d" in found:
        return "D"
    return _b.min(found, key="GDFgdfehlbOS?".index)


def common_type(*arrays):
    """The scalar type of floats that holds the numbers of some arrays."""
    kinds = []
    for a in arrays:
        d = a.dtype
        if not issubclass(d.type, np.number):
            raise TypeError("can't get common type for non-numeric array")
        kinds.append(np.dtype(np.float64) if issubclass(d.type, np.integer) else d)
    if not kinds:
        return np.float16
    return np.result_type(*kinds).type


def isdtype(dtype, kind):
    """Whether a dtype is of a kind that the array standard names."""
    try:
        own = np.dtype(dtype).type if not (isinstance(dtype, type) and issubclass(dtype, np.generic)) else dtype
        if not isinstance(dtype, (np.dtype, type)):
            raise TypeError
    except TypeError:
        raise TypeError(f"dtype argument must be a NumPy dtype, but it is a {type(dtype)}.") from None
    found = set()
    for k in kind if isinstance(kind, tuple) else (kind,):
        if isinstance(k, str):
            names = {"bool": (np.bool_,), "signed integer": np._sctypes["int"], "unsigned integer": np._sctypes["uint"],
                     "integral": (*np._sctypes["int"], *np._sctypes["uint"]), "real floating": np._sctypes["float"], "complex floating": np._sctypes["complex"],
                     "numeric": (*np._sctypes["int"], *np._sctypes["uint"], *np._sctypes["float"], *np._sctypes["complex"])}
            if k not in names:
                raise ValueError(f"kind argument is a string, but {k!r} is not a known kind name.")
            found |= set(names[k])
        elif isinstance(k, np.dtype):
            found.add(k.type)
        elif isinstance(k, type) and issubclass(k, np.generic):
            found.add(k)
        else:
            raise TypeError(f"kind argument must be comprised of NumPy dtypes or strings only, but is a {type(k)}.")
    return own in found


# ---------------------------------------------------------------- small things

def isfortran(a):
    """Whether an array lies in columns and not in rows."""
    return a.flags.fnc


_REQUIREMENTS = {"C": "C", "C_CONTIGUOUS": "C", "CONTIGUOUS": "C", "F": "F", "F_CONTIGUOUS": "F", "FORTRAN": "F", "A": "A", "ALIGNED": "A", "W": "W", "WRITEABLE": "W",
                 "O": "O", "OWNDATA": "O", "E": "E", "ENSUREARRAY": "E"}


def require(a, dtype=None, requirements=None, *, like=None):
    """a as an array that has some properties, copied if it must be."""
    if not requirements:
        return np.asanyarray(a, dtype=dtype)
    wanted = {_REQUIREMENTS[r.upper()] for r in requirements}
    if {"C", "F"} <= wanted:
        raise ValueError('Cannot specify both "C" and "F" order')
    order = "F" if "F" in wanted else "C" if "C" in wanted else "A"
    out = np.array(a, dtype=dtype, order=order, copy=None, subok="E" not in wanted)
    for flag in wanted - {"C", "F", "E"}:
        if not out.flags[flag]:
            return out.copy(order)
    return out


class NumpyVersion:
    """A version of NumPy, which can be compared."""

    def __init__(self, vstring):
        import re
        self.vstring = vstring
        found = re.match(r"\d+\.\d+\.\d+", vstring)
        if not found:
            raise ValueError("Not a valid numpy version string")
        self.version = found.group()
        self.major, self.minor, self.bugfix = (int(n) for n in self.version.split("."))
        rest = vstring[found.end():]
        marks = [m for m in (re.match(r"a\d", rest), re.match(r"b\d", rest), re.match(r"rc\d", rest)) if m]
        self.pre_release = marks[0].group() if marks else "final"
        self.is_devversion = bool(re.search(r".dev", vstring))

    def _rank(self):
        return (self.major, self.minor, self.bugfix), "final" if self.pre_release == "final" else self.pre_release, not self.is_devversion

    def _against(self, other):
        """-1, 0 or 1: how this version stands to another."""
        if not isinstance(other, (str, NumpyVersion)):
            raise ValueError("Invalid object to compare with NumpyVersion.")
        other = NumpyVersion(other) if isinstance(other, str) else other
        mine, theirs = self._rank(), other._rank()
        if mine[0] == theirs[0] and mine[1] != theirs[1]:
            last = [r[1] == "final" for r in (mine, theirs)]
            if last[0] != last[1]:
                return 1 if last[0] else -1
        return (mine > theirs) - (mine < theirs)

    def __lt__(self, other):
        return self._against(other) < 0

    def __le__(self, other):
        return self._against(other) <= 0

    def __eq__(self, other):
        return self._against(other) == 0

    def __ne__(self, other):
        return self._against(other) != 0

    def __gt__(self, other):
        return self._against(other) > 0

    def __ge__(self, other):
        return self._against(other) >= 0

    def __repr__(self):
        return f"NumpyVersion({self.vstring})"


class Arrayterator:
    """An array that is gone through in blocks of at most so many elements."""

    def __init__(self, var, buf_size=None):
        self.var, self.buf_size = var, buf_size
        self.start, self.stop, self.step = [0 for _ in var.shape], list(var.shape), [1 for _ in var.shape]

    def __getattr__(self, attr):
        return getattr(self.var, attr)

    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        fixed = []
        for s in index:
            fixed += [slice(None)] * (len(self.var.shape) - len(index) + 1) if s is Ellipsis else [slice(s, s + 1, 1) if isinstance(s, int) else s]
        fixed += [slice(None)] * (len(self.var.shape) - len(fixed))
        out = Arrayterator(self.var, self.buf_size)
        for i, (start, stop, step, s) in enumerate(zip(self.start, self.stop, self.step, fixed)):
            out.start[i] = start + (s.start or 0)
            out.step[i] = step * (s.step or 1)
            out.stop[i] = _b.min(start + (s.stop if s.stop is not None else stop - start), stop)
        return out

    def __array__(self, dtype=None, copy=None):
        return self.var[tuple(slice(*t) for t in zip(self.start, self.stop, self.step))]

    @property
    def flat(self):
        """The elements one after the other."""
        for block in self:
            yield from block.flat

    @property
    def shape(self):
        """The shape of the part that is gone through."""
        return tuple((stop - start - 1) // step + 1 for start, stop, step in zip(self.start, self.stop, self.step))

    def __iter__(self):
        if 0 in self.shape:
            return
        start, stop, step, nd = self.start[:], self.stop[:], self.step[:], len(self.var.shape)
        while True:
            count, rundim = self.buf_size or _math.prod(self.shape), 0
            for i in range(nd - 1, -1, -1):
                if count == 0:                  # the dimensions before go one by one
                    stop[i] = start[i] + 1
                elif count <= self.shape[i]:
                    stop[i], rundim, count = start[i] + count * step[i], i, 0
                else:
                    stop[i], count = self.stop[i], count // self.shape[i]
            stop = [_b.min(a, b) for a, b in zip(self.stop, stop)]
            yield self.var[tuple(slice(*t) for t in zip(start, stop, step))]
            start[rundim] = stop[rundim]
            for i in range(nd - 1, 0, -1):
                if start[i] >= self.stop[i]:
                    start[i] = self.start[i]
                    start[i - 1] += self.step[i - 1]
            if start[0] >= self.stop[0]:
                return


class NDArrayOperatorsMixin:
    """The operators of a class that has __array_ufunc__: each calls the ufunc."""
    __slots__ = ()


def _by_ufunc(name, kind):
    """An operator (plain, reflected or in place) that is a ufunc."""
    def leaves(other):
        return getattr(other, "__array_ufunc__", 0) is None

    def plain(self, other):
        return NotImplemented if leaves(other) else getattr(np, name)(self, other)

    def reflected(self, other):
        return NotImplemented if leaves(other) else getattr(np, name)(other, self)

    def inplace(self, other):
        return getattr(np, name)(self, other, out=(self,))
    return {"plain": plain, "reflected": reflected, "inplace": inplace}[kind]


for _op, _name in {"add": "add", "sub": "subtract", "mul": "multiply", "matmul": "matmul", "truediv": "true_divide", "floordiv": "floor_divide", "mod": "remainder",
                   "divmod": "divmod", "pow": "power", "lshift": "left_shift", "rshift": "right_shift", "and": "bitwise_and", "xor": "bitwise_xor",
                   "or": "bitwise_or"}.items():
    setattr(NDArrayOperatorsMixin, f"__{_op}__", _by_ufunc(_name, "plain"))
    setattr(NDArrayOperatorsMixin, f"__r{_op}__", _by_ufunc(_name, "reflected"))
    if _op != "divmod":
        setattr(NDArrayOperatorsMixin, f"__i{_op}__", _by_ufunc(_name, "inplace"))
for _op, _name in {"lt": "less", "le": "less_equal", "eq": "equal", "ne": "not_equal", "gt": "greater", "ge": "greater_equal"}.items():
    setattr(NDArrayOperatorsMixin, f"__{_op}__", _by_ufunc(_name, "plain"))
for _op, _name in {"neg": "negative", "pos": "positive", "abs": "absolute", "invert": "invert"}.items():
    setattr(NDArrayOperatorsMixin, f"__{_op}__", (lambda n: lambda self: getattr(np, n)(self))(_name))
