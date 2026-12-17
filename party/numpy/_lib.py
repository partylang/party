"""party.numpy's library: the NumPy functions that are Python on top of the core.

Everything here reaches arrays only through the core of the NumPy interface
(making arrays, element-wise operations, reductions, sorting, shapes, simple
indexing, 1-D and 2-D matrix products), so the same file runs on NumPy itself
(PARTY_NUMPY_LIB_ON=numpy, for checking) and on party.numpy.
"""
import os as _os
if _os.environ.get("PARTY_NUMPY_LIB_ON") == "numpy":
    import numpy as np            # for developing and checking the logic of this file against NumPy itself
else:
    import party.numpy as np      # what it runs on in the cup
import builtins as _b
import math as _math
import ast as _ast
import collections as _collections
import collections.abc as _abc
import contextlib as _contextlib
import csv as _csv
import functools as _functools
import itertools as _itertools
import numbers as _numbers
import operator as _operator
import re as _re
import struct as _struct
import sys as _sys
import threading as _threading
import warnings as _warnings
import zipfile as _zipfile
__all__ = [
    "broadcast_shapes", "atleast_3d", "take_along_axis", "meshgrid", "indices",
    "ix_", "mgrid", "ogrid", "r_", "c_", "s_", "index_exp", "ndindex", "ndenumerate", "fromfunction", "fromiter",
    "tri", "tril", "triu", "tril_indices", "triu_indices", "tril_indices_from", "triu_indices_from", "mask_indices",
    "diag_indices", "diag_indices_from", "diagonal", "diagflat", "fill_diagonal", "vander", "logspace", "geomspace",
    "roll", "rollaxis", "fliplr", "flipud", "rot90", "resize", "append", "insert", "delete", "trim_zeros",
    "array_split", "hsplit", "vsplit", "dsplit", "dstack", "unstack", "block", "concat", "permute_dims",
    "matrix_transpose", "kron", "pad", "astype", "copyto", "asarray_chkfinite", "unravel_index",
    "ravel_multi_index", "flatnonzero", "extract", "place", "put", "putmask", "put_along_axis", "select",
    "piecewise", "choose", "compress", "apply_along_axis", "apply_over_axes", "vectorize", "lexsort", "partition",
    "argpartition", "sort_complex", "unique", "unique_all", "unique_counts", "unique_inverse", "unique_values",
    "isin", "intersect1d", "union1d", "setdiff1d", "setxor1d", "bincount", "digitize", "packbits", "unpackbits",
    "diff", "ediff1d", "gradient", "trapezoid", "cumulative_sum", "cumulative_prod", "ptp", "unwrap", "cross",
    "tensordot", "vdot", "vecdot", "matvec", "vecmat", "einsum", "correlate", "convolve", "interp", "cov",
    "corrcoef", "angle", "real", "imag", "iscomplex", "isreal", "iscomplexobj", "isrealobj", "real_if_close",
    "nan_to_num", "isposinf", "isneginf", "fix", "isscalar", "iterable", "sinc", "i0", "blackman", "bartlett",
    "hanning", "hamming", "kaiser", "array_equiv", "signbit", "copysign", "heaviside", "deg2rad", "rad2deg",
    "radians", "degrees", "gcd", "lcm", "divmod", "fmod", "modf", "frexp", "ldexp", "logaddexp", "logaddexp2",
    "float_power", "cbrt", "exp2", "arcsinh", "arccosh", "arctanh", "fmax", "fmin", "nextafter", "spacing",
    "bitwise_count", "left_shift", "right_shift", "invert", "conj", "conjugate", "bitwise_not", "bitwise_invert",
    "bitwise_left_shift", "bitwise_right_shift", "pow", "acos", "asin", "atan", "atan2", "acosh", "asinh", "atanh",
    "finfo", "iinfo", "base_repr", "binary_repr", "nanmin", "nanmax", "nanargmin", "nanargmax", "nansum", "nanprod",
    "nancumsum", "nancumprod", "nanmean", "nanvar", "nanstd", "nanmedian", "percentile", "quantile",
    "nanpercentile", "nanquantile", "histogram_bin_edges", "histogram", "histogramdd", "histogram2d", "poly",
    "roots", "polyint", "polyder", "polyfit", "polyval", "polyadd", "polysub", "polymul", "polydiv", "poly1d",
    "savetxt", 
    "format_float_positional", "format_float_scientific", "set_printoptions", "get_printoptions", "printoptions",
    "array2string", "array_repr", "array_str",
]


# ---------------------------------------------------------------- shared helpers

_NoValue = getattr(np, "_NoValue")           # the default of an argument that NumPy shows as <no value>


def _axis(axis, ndim):
    """`axis` as a whole number from 0 to ndim - 1, counting from the end when negative."""
    if isinstance(axis, (bool, float)) or not hasattr(axis, "__index__"):
        raise TypeError(f"'{type(axis).__name__}' object cannot be interpreted as an integer")
    axis = axis.__index__()
    if not -ndim <= axis < ndim:
        raise np.exceptions.AxisError(axis, ndim)
    return axis % ndim


def _axes(axis, ndim):
    """`axis` (None, one axis or several) as a tuple of distinct whole numbers from 0 to ndim - 1."""
    if axis is None:
        return tuple(range(ndim))
    if not isinstance(axis, (tuple, list)):
        axis = (axis,)
    axes = tuple(_axis(ax, ndim) for ax in axis)
    if len(set(axes)) != len(axes):
        raise ValueError("repeated axis")
    return axes


def normalize_axis_index(axis, ndim, msg_prefix=None):
    """An axis counted from 0; an AxisError for one that is not there."""
    at = _operator.index(axis)
    if not -ndim <= at < ndim:
        raise np.exceptions.AxisError(at, ndim, msg_prefix)
    return at % ndim


def normalize_axis_tuple(axis, ndim, argname=None, allow_duplicate=False):
    """An axis or several as a tuple of axes counted from 0."""
    if not isinstance(axis, (tuple, list)):
        try:
            axis = [_operator.index(axis)]
        except TypeError:
            pass
    axes = tuple(normalize_axis_index(ax, ndim, argname) for ax in axis)
    if not allow_duplicate and len(set(axes)) != len(axes):
        raise ValueError(f"repeated axis in `{argname}` argument" if argname else "repeated axis")
    return axes


def _kind(a):
    """The one-letter kind of an array's or a dtype's numbers: b, i, u, f or c."""
    return getattr(a, "dtype", a).kind


def _into(result, out):
    """`result`, or `out` filled with it when the caller gave an `out` array."""
    if out is None:
        return result
    out[...] = result
    return out


def _map(fn, dtype, *arrays):
    """An array of `dtype` holding fn(x, y, ...) for the elements of the arrays broadcast together."""
    arrays = broadcast_arrays(*arrays)
    columns = [a.reshape(-1).tolist() for a in arrays]
    return np.array([fn(*xs) for xs in zip(*columns)], dtype=dtype).reshape(arrays[0].shape)


def _atleast_1d(a):
    """`a` as an array with one dimension or more."""
    a = np.asarray(a)
    return a.reshape(1) if a.ndim == 0 else a


def _atleast_2d(a):
    """`a` as an array with two dimensions or more: a 1-D array becomes one row."""
    a = np.asarray(a)
    return a.reshape((1,) * (2 - a.ndim) + a.shape) if a.ndim < 2 else a


def _flip(a, axis):
    """`a` with the order of its elements reversed along one axis."""
    return a[(slice(None),) * axis + (slice(None, None, -1),)]


def _strides(shape):
    """How far apart in the flattened array neighbours along each axis of `shape` are."""
    steps = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        steps[i] = steps[i + 1] * shape[i + 1]
    return steps


# ---------------------------------------------------------------- broadcasting

def broadcast_shapes(*args):
    """The shape that the given shapes broadcast to."""
    shapes = [(s,) if isinstance(s, int) else tuple(s) for s in args]
    ndim = _b.max([len(s) for s in shapes], default=0)
    out = [1] * ndim
    for i, shape in enumerate(shapes):
        for j, n in enumerate(shape, ndim - len(shape)):
            if n == 1 or n == out[j]:
                continue
            if out[j] != 1:
                first = next(k for k, s in enumerate(shapes[:i]) if len(s) >= ndim - j and s[j - ndim] == out[j])
                raise ValueError("shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between "
                                 f"arg {first} with shape {shapes[first]} and arg {i} with shape {shape}.")
            out[j] = n
    return tuple(out)


def broadcast_to(array, shape):
    """np.broadcast_to, which this module comes before."""
    return np.broadcast_to(array, shape)


def broadcast_arrays(*args):
    """np.broadcast_arrays."""
    return np.broadcast_arrays(*args)


def atleast_3d(*arys):
    """Each input as an array with three dimensions or more; one array, or a tuple of them."""
    out = []
    for a in arys:
        a = np.asarray(a)
        if a.ndim == 0:
            a = a.reshape(1, 1, 1)
        elif a.ndim == 1:
            a = a[None, :, None]
        elif a.ndim == 2:
            a = a[:, :, None]
        out.append(a)
    return out[0] if len(out) == 1 else tuple(out)


def take_along_axis(arr, indices, axis=-1):
    """The elements of `arr` picked along `axis` by `indices`, which matches it on the other axes."""
    if axis is None:
        if indices.ndim != 1:
            raise ValueError("when axis=None, `indices` must have a single dimension.")
        arr, axis = np.array(arr.flat) if type(arr) is np.ndarray else arr.ravel(), 0
    else:
        axis = _axis(axis, arr.ndim)
    if _kind(indices) not in "iu":
        raise IndexError("`indices` must be an integer array")
    if arr.ndim != indices.ndim:
        raise ValueError("`indices` and `arr` must have the same number of dimensions")
    return arr[_along_places(arr.shape, indices, axis)]


def _along_places(shape, indices, axis):
    """The index that picks `indices` along an axis and every place along the others."""
    ones = [1] * indices.ndim
    return tuple(indices if d == axis else np.arange(n).reshape(ones[:d] + [-1] + ones[d + 1:]) for d, n in enumerate(shape))


def _flat_along_axis(shape, indices, axis):
    """Where in the flattened array of `shape` the elements picked along `axis` by `indices` are."""
    n = shape[axis]
    low, high = (int(np.min(indices)), int(np.max(indices))) if indices.size else (0, -1)
    if low < -n or high >= n:
        raise IndexError(f"index {high if high >= n else low} is out of bounds for axis {axis} with size {n}")
    flat = np.where(indices < 0, indices + n, indices).astype(np.intp) * _strides(shape)[axis]
    for ax, (m, step) in enumerate(zip(shape, _strides(shape))):
        if ax != axis and m != 1:
            if indices.shape[ax] not in (1, m):
                raise IndexError("shape mismatch: indexing arrays could not be broadcast together with shapes "
                                 f"{indices.shape} {shape}")
            flat = flat + (np.arange(m, dtype=np.intp) * step).reshape((m,) + (1,) * (len(shape) - ax - 1))
    return flat


# ================================================================ making and reshaping arrays

# ---------------------------------------------------------------- grids and index makers

def _ndmin(a, ndim):
    """`a` with axes of length 1 put in front until it has `ndim` dimensions."""
    return a.reshape((1,) * (ndim - a.ndim) + a.shape) if a.ndim < ndim else a


def _at(axis, index):
    """An index that applies `index` to one axis and takes the axes before it whole."""
    return (slice(None),) * axis + (index,)


def _whole_or_warn(value):
    """`value` as a Python int; a number that is not whole is passed on with NumPy's deprecation warning."""
    try:
        return _operator.index(value)
    except TypeError:
        _warnings.warn(f"Cannot convert {type(value).__name__} safely to an integer. "
                       "This will raise an error in future versions (Deprecated NumPy 2.5)",
                       DeprecationWarning, stacklevel=3)
        return value


def meshgrid(*xi, copy=True, sparse=False, indexing='xy'):
    """A tuple of coordinate arrays, one per input vector, that together cover the grid of all their combinations."""
    if indexing not in ('xy', 'ij'):
        raise ValueError("Valid values for `indexing` are 'xy' and 'ij'.")
    ndim = len(xi)
    output = [np.asarray(x).reshape((1,) * i + (-1,) + (1,) * (ndim - i - 1)) for i, x in enumerate(xi)]
    if indexing == 'xy' and ndim > 1:
        output[0] = output[0].reshape((1, -1) + (1,) * (ndim - 2))
        output[1] = output[1].reshape((-1, 1) + (1,) * (ndim - 2))
    if not sparse:
        output = broadcast_arrays(*output)
    if copy:
        output = [x.copy() for x in output]
    return tuple(output)


def indices(dimensions, dtype=int, sparse=False):
    """The index of every element of a grid: one array of shape (N, *dimensions), or a tuple of N thin ones."""
    dimensions = tuple(dimensions)
    count = len(dimensions)
    thin = [np.arange(n, dtype=dtype).reshape((1,) * i + (n,) + (1,) * (count - i - 1))
            for i, n in enumerate(dimensions)]
    if sparse:
        return tuple(thin)
    grid = np.empty((count,) + dimensions, dtype=dtype)
    for i, index in enumerate(thin):
        grid[i] = index
    return grid


def ix_(*args):
    """A tuple of arrays, the k-th along axis k, that index the cross product of the given 1-D sequences."""
    out = []
    for k, new in enumerate(args):
        if not isinstance(new, np.ndarray):
            new = np.asarray(new)
            if new.size == 0:
                new = new.astype(np.intp)
        if new.ndim != 1:
            raise ValueError("Cross index must be 1 dimensional")
        if _kind(new) == "b":
            new = np.nonzero(new)[0]
        out.append(new.reshape((1,) * k + (new.size,) + (1,) * (len(args) - k - 1)))
    return tuple(out)


def _start_step(k):
    """The start and the step of a slice, 0 and 1 when it does not say."""
    return 0 if k.start is None else k.start, 1 if k.step is None else k.step


class _Grid:
    """What mgrid and ogrid are: indexing with slices gives coordinate arrays for the grid the slices span."""

    def __init__(self, sparse):
        self.sparse = sparse

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return self._line(key)
        sizes, numbers = [], [0]
        for k in key:
            start, step = _start_step(k)
            if isinstance(step, complex):
                step = abs(step)
                sizes.append(int(step))
            else:
                sizes.append(_math.ceil((k.stop - start) / step))
            numbers += [start, k.stop, step]
        dtype = np.result_type(*numbers)
        grids = []
        for i, (k, size) in enumerate(zip(key, sizes)):
            start, step = _start_step(k)
            if isinstance(step, complex):
                step = int(abs(step))
                if step != 1:
                    step = (k.stop - start) / float(step - 1)
            line = np.arange(size, dtype=dtype) * step + start
            grids.append(line.reshape((1,) * i + (size,) + (1,) * (len(key) - i - 1)))
        if self.sparse:
            return tuple(grids)
        dense = np.empty((len(key),) + tuple(sizes), dtype=dtype)
        for i, grid in enumerate(grids):
            dense[i] = grid
        return dense

    def _line(self, key):
        """The 1-D array one slice stands for."""
        start = 0 if key.start is None else key.start
        if isinstance(key.step, complex):
            length = int(abs(key.step))
            step = (key.stop - start) / float(length - 1) if length != 1 else 1
            return np.arange(0, length, 1, dtype=np.result_type(start, key.stop, abs(key.step))) * step + start
        return np.arange(start, key.stop, 1 if key.step is None else key.step)


mgrid = _Grid(sparse=False)
ogrid = _Grid(sparse=True)


class _Joiner:
    """What r_ and c_ are: indexing joins the listed arrays, numbers and slices (as ranges) along one axis."""

    def __init__(self, axis, ndmin, trans1d):
        self.axis, self.ndmin, self.trans1d = axis, ndmin, trans1d

    def __len__(self):
        return 0

    def __getitem__(self, key):
        if isinstance(key, str):
            raise NotImplementedError("party.numpy has no matrix type to build from a string")
        if not isinstance(key, tuple):
            key = (key,)
        axis, ndmin, trans1d = self.axis, self.ndmin, self.trans1d
        pieces, kinds = [], []
        for k, item in enumerate(key):
            plain = False
            if isinstance(item, slice):
                start, step = _start_step(item)
                if isinstance(step, complex):
                    piece = np.linspace(start, item.stop, num=int(abs(step)))
                else:
                    piece = np.arange(start, item.stop, step)
                if ndmin > 1:
                    piece = _ndmin(piece, ndmin)
                    if trans1d != -1:
                        piece = np.swapaxes(piece, -1, trans1d)
            elif isinstance(item, str):
                if k != 0:
                    raise ValueError("special directives must be the first entry.")
                if item in ('r', 'c'):
                    raise NotImplementedError("party.numpy has no matrix type for the 'r' and 'c' directives")
                try:
                    if ',' in item:
                        parts = item.split(',')
                        axis, ndmin = [int(x) for x in parts[:2]]
                        if len(parts) == 3:
                            trans1d = int(parts[2])
                    else:
                        axis = int(item)
                except ValueError as e:
                    raise ValueError(f"unknown special directive {item!r}") from e
                continue
            elif isinstance(item, (int, float, complex)):
                plain, piece = True, item
            else:
                piece = np.asarray(item)
                held = piece.ndim
                piece = _ndmin(piece, ndmin)
                if trans1d != -1 and held < ndmin:
                    added = ndmin - held
                    first = trans1d + added + 1 if trans1d < 0 else trans1d
                    order = list(range(ndmin))
                    piece = np.transpose(piece, order[:first] + order[added:] + order[first:added])
            pieces.append(piece)
            kinds.append(item if plain else piece.dtype)
        if kinds:
            dtype = np.result_type(*kinds)
            pieces = [_ndmin(np.asarray(piece, dtype=dtype), ndmin) for piece in pieces]
        return np.concatenate(tuple(pieces), axis=axis)


r_ = _Joiner(axis=0, ndmin=1, trans1d=-1)
c_ = _Joiner(axis=-1, ndmin=2, trans1d=0)


class _IndexMaker:
    """What s_ and index_exp are: indexing gives back the index itself, as a tuple for index_exp."""

    def __init__(self, maketuple):
        self.maketuple = maketuple

    def __getitem__(self, item):
        return (item,) if self.maketuple and not isinstance(item, tuple) else item


s_ = _IndexMaker(maketuple=False)
index_exp = _IndexMaker(maketuple=True)


class ndindex:
    """An iterator over the index tuples of an array of the given shape, last axis fastest."""

    def __init__(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if _b.min(shape, default=0) < 0:
            raise ValueError("negative dimensions are not allowed")
        self._iter = _itertools.product(*map(range, shape))

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iter)


class ndenumerate:
    """An iterator over (index tuple, value) for every element of an array, last axis fastest."""

    def __init__(self, arr):
        self._arr = np.asarray(arr)
        self._iter = _itertools.product(*map(range, self._arr.shape))

    def __iter__(self):
        return self

    def __next__(self):
        index = next(self._iter)
        return index, self._arr[index]


def fromfunction(function, shape, *, dtype=float, like=None, **kwargs):
    """What `function` gives when called once with the index arrays of a grid of the given shape."""
    return function(*indices(shape, dtype=dtype), **kwargs)


def fromiter(iter, dtype, count=-1, *, like=None):
    """A 1-D array of `dtype` from the items of an iterable, the first `count` of them when count is not -1."""
    items = list(iter) if count == -1 else list(_itertools.islice(iter, count))
    if len(items) < count:
        raise ValueError(f"iterator too short: Expected {count} but iterator had only {len(items)} items.")
    array = np.array(items, dtype=dtype)
    if array.ndim != 1:
        raise ValueError("setting an array element with a sequence.")
    return array


# ---------------------------------------------------------------- triangles and diagonals

def tri(N, M=None, k=0, dtype=float, *, like=None):
    """An N by M array with ones on and below the k-th diagonal and zeros above it."""
    N = _whole_or_warn(N)
    M = N if M is None else _whole_or_warn(M)
    k = _whole_or_warn(k)
    return (np.arange(N).reshape(-1, 1) >= np.arange(-k, M - k)).astype(dtype)


def tril(m, k=0):
    """A copy of `m` with the elements above the k-th diagonal of its last two axes set to zero."""
    m = np.asarray(m)
    return np.where(tri(*m.shape[-2:], k=k, dtype=bool), m, np.zeros(1, dtype=m.dtype))


def triu(m, k=0):
    """A copy of `m` with the elements below the k-th diagonal of its last two axes set to zero."""
    m = np.asarray(m)
    return np.where(tri(*m.shape[-2:], k=k - 1, dtype=bool), np.zeros(1, dtype=m.dtype), m)


def _where_true(mask):
    """The row and column index arrays of the True elements of a 2-D mask."""
    return tuple(broadcast_to(index, mask.shape)[mask] for index in indices(mask.shape, sparse=True))


def tril_indices(n, k=0, m=None):
    """The (rows, columns) index arrays of the lower triangle of an n by m array."""
    return _where_true(tri(n, m, k=k, dtype=bool))


def triu_indices(n, k=0, m=None):
    """The (rows, columns) index arrays of the upper triangle of an n by m array."""
    return _where_true(np.logical_not(tri(n, m, k=_whole_or_warn(k) - 1, dtype=bool)))


def tril_indices_from(arr, k=0):
    """The (rows, columns) index arrays of the lower triangle of the 2-D array `arr`."""
    if arr.ndim != 2:
        raise ValueError("input array must be 2-d")
    return tril_indices(arr.shape[-2], k=k, m=arr.shape[-1])


def triu_indices_from(arr, k=0):
    """The (rows, columns) index arrays of the upper triangle of the 2-D array `arr`."""
    if arr.ndim != 2:
        raise ValueError("input array must be 2-d")
    return triu_indices(arr.shape[-2], k=k, m=arr.shape[-1])


def mask_indices(n, mask_func, k=0):
    """The index arrays of the elements that `mask_func` (such as triu) keeps of an n by n array."""
    return np.nonzero(mask_func(np.ones((n, n), dtype=int), k) != 0)


def diag_indices(n, ndim=2):
    """A tuple of `ndim` copies of arange(n): the indices of the main diagonal."""
    return (np.arange(n),) * ndim


def _same_lengths(shape):
    """Whether every axis of `shape` has the same length."""
    return _b.all(n == shape[0] for n in shape)


def diag_indices_from(arr):
    """The indices of the main diagonal of an array whose axes all have the same length."""
    if not arr.ndim >= 2:
        raise ValueError("input array must be at least 2-d")
    if not _same_lengths(arr.shape):
        raise ValueError("All dimensions of input must be of equal length")
    return diag_indices(arr.shape[0], arr.ndim)


def diagonal(a, offset=0, axis1=0, axis2=1):
    """A window on the elements a[..., i, i + offset, ...] of the planes spanned by two axes, as a new last axis."""
    return np.asarray(a).diagonal(offset, axis1, axis2)


def diagflat(v, k=0):
    """A square array with the flattened `v` on its k-th diagonal and zeros elsewhere."""
    v = np.asarray(v).reshape(-1)
    n = v.size + _b.abs(k)
    i = np.arange(v.size, dtype=np.intp)
    flat = np.zeros(n * n, dtype=v.dtype)
    flat[i + k + i * n if k >= 0 else i + (i - k) * n] = v
    return flat.reshape(n, n)


def fill_diagonal(a, val, wrap=False):
    """Nothing: writes `val` (repeated as needed) on the main diagonal of `a` in place."""
    if a.ndim < 2:
        raise ValueError("array must be at least 2-d")
    end = a.size
    if a.ndim == 2:
        step = a.shape[1] + 1
        if not wrap:
            end = _b.min(end, a.shape[1] * a.shape[1])
    else:
        if not _same_lengths(a.shape):
            raise ValueError("All dimensions of input must be of equal length")
        step = 1 + _b.sum(_strides(a.shape)[:-1])
    where = np.arange(0, end, step)
    val = np.asarray(val).reshape(-1)
    flat = a.reshape(-1).copy()
    flat[where] = val if val.size == 1 else np.take(val, np.arange(where.size) % val.size)
    a[...] = flat.reshape(a.shape)


def vander(x, N=None, increasing=False):
    """The matrix whose columns are powers of `x`: x**(N-1) down to x**0, or up when `increasing`."""
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional array or sequence.")
    if N is None:
        N = x.size
    dtype = np.result_type(x.dtype, np.intp)
    columns = [np.ones((x.size, _b.min(N, 1)), dtype=dtype)]
    if N > 1:
        columns.append(np.cumprod(broadcast_to(x.astype(dtype).reshape(-1, 1), (x.size, N - 1)), axis=1))
    powers = np.concatenate(columns, axis=1)
    return powers if increasing else _flip(powers, 1).copy()


# ---------------------------------------------------------------- number ranges

def logspace(start, stop, num=50, endpoint=True, base=10.0, dtype=None, axis=0):
    """`num` numbers spaced evenly on a log scale, from base**start to base**stop."""
    if not isinstance(base, (float, int)) and np.asarray(base).ndim:
        start, stop, base = np.asarray(start), np.asarray(stop), np.asarray(base)
        ndim = _b.max(start.ndim, stop.ndim, base.ndim)
        start, stop, base = _ndmin(start, ndim), _ndmin(stop, ndim), _ndmin(base, ndim)
        base = np.expand_dims(base, axis=axis)
    y = np.power(base, np.linspace(start, stop, num=num, endpoint=endpoint, axis=axis))
    return y if dtype is None else y.astype(dtype)


def geomspace(start, stop, num=50, endpoint=True, dtype=None, axis=0):
    """`num` numbers from `start` to `stop` where each is the one before times a fixed ratio."""
    start, stop = np.asarray(start), np.asarray(stop)
    if np.any(start == 0) or np.any(stop == 0):
        raise ValueError('Geometric sequence cannot include zero')
    worked = np.result_type(start.dtype, stop.dtype, np.float64 if dtype is None else np.dtype(dtype))
    if worked.kind not in "fc":
        worked = np.dtype(np.float64)
    dtype = worked if dtype is None else np.dtype(dtype)
    start, stop = start.astype(worked), stop.astype(worked)
    sign = np.sign(start)                   # computed on positive numbers, then given the sign of `start` back
    start, stop = start / sign, stop / sign
    result = logspace(np.log10(start), np.log10(stop), num=num, endpoint=endpoint, base=10.0, dtype=worked)
    if num > 0:
        result[0] = start
        if num > 1 and endpoint:
            result[-1] = stop
    result = result * sign
    if axis != 0:
        result = np.moveaxis(result, 0, axis)
    return result.astype(dtype)


# ---------------------------------------------------------------- moving elements around

def roll(a, shift, axis=None):
    """A copy of `a` with its elements moved `shift` places along `axis`, coming back in at the other end."""
    a = np.asarray(a)
    if axis is None:
        return roll(a.reshape(-1), shift, 0).reshape(a.shape)
    axes = [_axis(ax, a.ndim) for ax in (axis if isinstance(axis, (tuple, list)) else (axis,))]
    shifts = np.asarray(shift)
    if shifts.ndim > 1:
        raise ValueError("'shift' and 'axis' should be scalars or 1D sequences")
    shifts = shifts.reshape(-1).tolist()
    count = broadcast_shapes((len(shifts),), (len(axes),))[0]
    offsets = [0] * a.ndim
    if len(shifts) == 1:
        shifts = shifts * count
    if len(axes) == 1:
        axes = axes * count
    for sh, ax in zip(shifts, axes):
        offsets[ax] += int(sh)
    moves = [((slice(None), slice(None)),)] * a.ndim       # per axis: (where from, where to) pairs
    for ax, offset in enumerate(offsets):
        offset %= a.shape[ax] or 1
        if offset:
            moves[ax] = ((slice(None, -offset), slice(offset, None)), (slice(-offset, None), slice(None, offset)))
    result = np.empty_like(a)
    for pairs in _itertools.product(*moves):
        source, target = zip(*pairs)
        result[target] = a[source]
    return result


def rollaxis(a, axis, start=0):
    """`a` with one axis moved back until it sits before the axis numbered `start`."""
    n = a.ndim
    axis = _axis(axis, n)
    if start < 0:
        start += n
    if not 0 <= start < n + 1:
        raise np.exceptions.AxisError(f"'start' arg requires {-n} <= start < {n + 1}, but {start} was passed in")
    to = start - (axis < start)             # counted without the axis that moves
    others = [d for d in range(n) if d != axis]
    return a[...] if to == axis else np.transpose(a, others[:to] + [axis] + others[to:])


def fliplr(m):
    """`m` with the order of its columns (axis 1) reversed."""
    m = np.asarray(m)
    if m.ndim < 2:
        raise ValueError("Input must be >= 2-d.")
    return m[:, ::-1]


def flipud(m):
    """`m` with the order of its rows (axis 0) reversed."""
    m = np.asarray(m)
    if m.ndim < 1:
        raise ValueError("Input must be >= 1-d.")
    return m[::-1, ...]


def rot90(m, k=1, axes=(0, 1)):
    """`m` turned by 90 degrees `k` times in the plane of two axes, from the first axis towards the second."""
    axes = tuple(axes)
    if len(axes) != 2:
        raise ValueError("len(axes) must be 2.")
    m = np.asarray(m)
    if axes[0] == axes[1] or _b.abs(axes[0] - axes[1]) == m.ndim:
        raise ValueError("Axes must be different.")
    if not (-m.ndim <= axes[0] < m.ndim and -m.ndim <= axes[1] < m.ndim):
        raise ValueError(f"Axes={axes} out of range for array of ndim={m.ndim}.")
    try:
        k = _operator.index(k)
    except TypeError:
        _warnings.warn(f"Passing a value for k ({k!r}) that is not an integer type has been deprecated in NumPy 2.5. "
                       "The value will be cast to an integer.  In the future this will be an error.",
                       DeprecationWarning, stacklevel=2)
        k = int(k)
    k %= 4
    first, second = axes[0] % m.ndim, axes[1] % m.ndim
    if k == 0:
        return m[:]
    if k == 2:
        return _flip(_flip(m, first), second)
    swapped = list(range(m.ndim))
    swapped[first], swapped[second] = second, first
    if k == 1:
        return np.transpose(_flip(m, second), swapped)
    return _flip(np.transpose(m, swapped), second)


def resize(a, new_shape):
    """A new array of the given shape filled with the elements of `a` in order, starting over when they run out."""
    if isinstance(new_shape, int) or (hasattr(new_shape, "__index__") and not hasattr(new_shape, "__len__")):
        new_shape = (new_shape,)
    a = np.ravel(a)
    new_size = 1
    for n in new_shape:
        new_size *= n
        if n < 0:
            raise ValueError('all elements of `new_shape` must be non-negative')
    if a.size == 0 or new_size == 0:
        return np.zeros(new_shape, dtype=a.dtype)
    repeats = (new_size + a.size - 1) // a.size
    return np.reshape(np.concatenate((a,) * repeats)[:new_size], new_shape)


def append(arr, values, axis=None):
    """A new array: `values` joined to the end of `arr` along `axis`, both flattened first when axis is None."""
    arr = np.asarray(arr)
    if axis is None:
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        values = np.ravel(values)
        axis = arr.ndim - 1
    return np.concatenate((arr, values), axis=axis)


def insert(arr, obj, values, axis=None):
    """A new array: `arr` with `values` put in before the positions `obj` along `axis`."""
    arr = np.asarray(arr)
    if axis is None:
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        axis = arr.ndim - 1
    else:
        axis = _axis(axis, arr.ndim)
    n = arr.shape[axis]
    newshape = list(arr.shape)
    if isinstance(obj, slice):
        where = np.arange(*obj.indices(n), dtype=np.intp)
    else:
        where = np.array(obj)
        if _kind(where) == "b":
            if where.ndim != 1:
                raise ValueError('boolean array argument obj to insert must be one dimensional')
            where = np.nonzero(where)[0]
        elif where.ndim > 1:
            raise ValueError("index array argument obj to insert must be one dimensional or scalar")
    if where.size == 1:
        index = where.item()
        if index < -n or index > n:
            raise IndexError(f"index {obj} is out of bounds for axis {axis} with size {n}")
        if index < 0:
            index += n
        values = _ndmin(np.asarray(values, dtype=arr.dtype), arr.ndim)
        if where.ndim == 0:
            values = np.moveaxis(values, 0, axis)       # so a scalar position behaves like a one-element list
        count = values.shape[axis]
        newshape[axis] += count
        new = np.empty(newshape, dtype=arr.dtype)
        new[_at(axis, slice(None, index))] = arr[_at(axis, slice(None, index))]
        new[_at(axis, slice(index, index + count))] = values
        new[_at(axis, slice(index + count, None))] = arr[_at(axis, slice(index, None))]
        return new
    if where.size == 0 and not isinstance(obj, np.ndarray):
        where = where.astype(np.intp)
    where = np.where(where < 0, where + n, where)
    count = where.size
    order = np.argsort(where, kind="stable")
    where[order] = np.take(where, order) + np.arange(count)
    newshape[axis] += count
    old = np.ones(newshape[axis], dtype=np.bool_)
    old[where] = False
    target = newshape[:axis] + [count] + newshape[axis + 1:]
    new = np.empty([newshape[axis]] + newshape[:axis] + newshape[axis + 1:], dtype=arr.dtype)    # `axis` in front
    values = np.asarray(values)
    surplus = values.ndim - arr.ndim
    if surplus > 0 and values.shape[:surplus] == (1,) * surplus:      # as assignment does, drop extra leading axes
        values = values.reshape(values.shape[surplus:])
    new[where] = np.moveaxis(broadcast_to(values, target), axis, 0)
    new[np.nonzero(old)[0]] = np.moveaxis(arr, axis, 0)
    return np.moveaxis(new, 0, axis)


def delete(arr, obj, axis=None):
    """A new array: `arr` without the positions `obj` along `axis`."""
    arr = np.asarray(arr)
    if axis is None:
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        axis = arr.ndim - 1
    else:
        axis = _axis(axis, arr.ndim)
    n = arr.shape[axis]
    keep = np.ones(n, dtype=np.bool_)
    if isinstance(obj, slice):
        keep[obj] = False
    else:
        single = hasattr(obj, "__index__") and not isinstance(obj, (bool, np.ndarray))
        if not single:
            given, obj = obj, np.asarray(obj)
            if obj.size == 0 and not isinstance(given, np.ndarray):
                obj = obj.astype(np.intp)
            elif obj.size == 1 and _kind(obj) in "ui":
                single, obj = True, obj.item()
        if single:
            if obj < -n or obj >= n:
                raise IndexError(f"index {obj} is out of bounds for axis {axis} with size {n}")
            keep[obj] = False
        elif _kind(obj) == "b":
            if obj.shape != (n,):
                raise ValueError('boolean array argument obj to delete must be one dimensional and match the axis '
                                 f'length of {n}')
            keep = np.logical_not(obj)
        else:
            keep[obj] = False
    made = np.take(arr, np.nonzero(keep)[0], axis=axis)
    return np.asfortranarray(made) if arr.ndim > 1 and np._turned(arr, "K") else made


def trim_zeros(filt, trim='fb', axis=None):
    """`filt` without the all-zero slices at its front ('f' in trim) and back ('b') along the given axes."""
    array = np.asarray(filt)
    trim = trim.lower()
    if trim not in {"fb", "bf", "f", "b"}:
        raise ValueError(f"unexpected character(s) in `trim`: {trim!r}")
    axes = _axes(axis, array.ndim)
    if not axes:
        return filt
    filled = np.nonzero(array != 0 if _kind(array) == "O" else array)
    cut = []
    for ax in range(array.ndim):
        if ax not in axes:
            cut.append(slice(None))
        elif filled[ax].size == 0:
            cut.append(slice(0, 0))
        else:
            cut.append(slice(np.min(filled[ax]) if 'f' in trim else None,
                             np.max(filled[ax]) + 1 if 'b' in trim else None))
    return filt[cut[0]] if len(cut) == 1 else filt[tuple(cut)]


# ---------------------------------------------------------------- splitting and joining

def array_split(ary, indices_or_sections, axis=0):
    """A list of pieces of `ary` cut along `axis`: into N nearly equal sections, or at the listed positions."""
    try:
        total = ary.shape[axis]
    except AttributeError:
        total = len(ary)
    try:
        cuts = [0] + list(indices_or_sections) + [total]
    except TypeError:
        sections = int(indices_or_sections)
        if sections <= 0:
            raise ValueError('number sections must be larger than 0.') from None
        each, extras = _b.divmod(total, sections)
        cuts = list(_itertools.accumulate([0] + extras * [each + 1] + (sections - extras) * [each]))
    turned = np.swapaxes(ary, axis, 0)
    return [np.swapaxes(turned[first:last], axis, 0) for first, last in zip(cuts[:-1], cuts[1:])]


def _split(ary, indices_or_sections, axis):
    """array_split that refuses a number of sections that does not divide the axis evenly."""
    try:
        len(indices_or_sections)
    except TypeError:
        if ary.shape[axis] % indices_or_sections:
            raise ValueError('array split does not result in an equal division') from None
    return array_split(ary, indices_or_sections, axis)


def hsplit(ary, indices_or_sections):
    """A list of pieces of `ary` cut along its second axis (its only axis when 1-D)."""
    if np.asarray(ary).ndim == 0:
        raise ValueError('hsplit only works on arrays of 1 or more dimensions')
    return _split(ary, indices_or_sections, 1 if ary.ndim > 1 else 0)


def vsplit(ary, indices_or_sections):
    """A list of pieces of `ary` cut along its first axis."""
    if np.asarray(ary).ndim < 2:
        raise ValueError('vsplit only works on arrays of 2 or more dimensions')
    return _split(ary, indices_or_sections, 0)


def dsplit(ary, indices_or_sections):
    """A list of pieces of `ary` cut along its third axis."""
    if np.asarray(ary).ndim < 3:
        raise ValueError('dsplit only works on arrays of 3 or more dimensions')
    return _split(ary, indices_or_sections, 2)


def dstack(tup):
    """The arrays joined along the third axis, each made at least 3-D first."""
    arrays = atleast_3d(*tup)
    return np.concatenate(arrays if isinstance(arrays, tuple) else (arrays,), 2)


def unstack(x, /, *, axis=0):
    """A tuple of the sub-arrays of `x` along `axis`."""
    if x.ndim == 0:
        raise ValueError("Input array must be at least 1-d.")
    moved = np.moveaxis(x, axis, 0)
    return tuple(moved[i] for i in range(moved.shape[0]))


def _block_at(index):
    """How an error names a place in the nested lists."""
    return "arrays" + "".join(f"[{i}]" for i in index if i is not None)


def _block_depths(arrays, path=()):
    """(the place of the first block, None at its end for an empty list; the most dimensions of a block; how many elements there are)."""
    if isinstance(arrays, tuple):
        raise TypeError(f"{_block_at(path)} is a tuple. Only lists can be used to arrange blocks, and np.block does not allow implicit conversion from tuple to "
                        "ndarray.")
    if not isinstance(arrays, list):
        return list(path), np.ndim(arrays), np.size(arrays)
    if not arrays:
        return [*path, None], 0, 0
    first, most, count = None, 0, 0
    for i, part in enumerate(arrays):
        place, nd, size = _block_depths(part, (*path, i))
        most, count = _b.max(most, nd), count + size
        if first is None:
            first = place
            continue
        if len(place) != len(first):
            raise ValueError(f"List depths are mismatched. First element was at depth {len(first)}, but there is an element at depth {len(place)} ({_block_at(place)})")
        if place[-1] is None:
            first = place
    return first, most, count


def _block_setup(arrays):
    """(the nested lists, how deep they are, the dimensions of the result, how many elements there are), checked."""
    first, nd, count = _block_depths(arrays)
    if first and first[-1] is None:
        raise ValueError(f"List at {_block_at(first)} cannot be empty")
    return arrays, len(first), _b.max(nd, len(first)), count


def _block_joined(arrays, depth, nd):
    if not depth:
        return np.array(arrays, ndmin=nd, copy=None, subok=True)
    return np.concatenate([_block_joined(part, depth - 1, nd) for part in arrays], axis=-depth)


def _block_concatenate(arrays, list_ndim, result_ndim):
    """The blocks joined list by list."""
    made = _block_joined(arrays, list_ndim, result_ndim)
    return made if list_ndim else made.copy()


def _block_slicing(arrays, list_ndim, result_ndim):
    """The blocks written into the result one by one."""
    def laid(part, depth):
        """(the shape of a part, [(where each block goes, the block)])."""
        if depth == list_ndim:
            a = np.array(part, ndmin=result_ndim, copy=None, subok=True)
            return a.shape, [((), a)]
        axis, at, placed, shape = result_ndim - list_ndim + depth, 0, [], None
        for inner in part:
            dims, blocks = laid(inner, depth + 1)
            if shape is None:
                shape = list(dims)
            elif list(dims[:axis]) != shape[:axis] or list(dims[axis + 1:]) != shape[axis + 1:]:
                raise ValueError(f"Mismatched array shapes in block along axis {axis}.")
            placed += [((slice(at, at + dims[axis]), *where), a) for where, a in blocks]
            at += dims[axis]
        shape[axis] = at
        return tuple(shape), placed
    shape, placed = laid(arrays, 0)
    flags = [a.flags for _, a in placed]
    columns = _b.all(f.f_contiguous for f in flags) and not _b.all(f.c_contiguous for f in flags)
    out = np.empty(shape, dtype=np.result_type(*[a.dtype for _, a in placed]), order="F" if columns else "C")
    for where, a in placed:
        out[(Ellipsis, *where)] = a
    return out


def _block_dispatcher(arrays):
    """The blocks one after the other."""
    if isinstance(arrays, list):
        for part in arrays:
            yield from _block_dispatcher(part)
    else:
        yield arrays


def block(arrays):
    """One array put together from nested lists of blocks: the innermost lists join along the last axis."""
    arrays, list_ndim, result_ndim, count = _block_setup(arrays)
    return (_block_slicing if list_ndim * count > 2 * 512 * 512 else _block_concatenate)(arrays, list_ndim, result_ndim)


concat = np.concatenate
permute_dims = np.transpose


def matrix_transpose(x, /):
    """`x` with its last two axes swapped."""
    x = np.asarray(x)
    if x.ndim < 2:
        raise ValueError(f"Input array must be at least 2-dimensional, but it is {x.ndim}")
    return np.swapaxes(x, -1, -2)


def kron(a, b):
    """The Kronecker product: every element of `a` times the whole of `b`, laid out as blocks."""
    b = np.asarray(b)
    a = _ndmin(np.asarray(a), b.ndim)
    if a.ndim == 0 or b.ndim == 0:
        return np.multiply(a, b)
    ndim = a.ndim
    b_shape = (1,) * (ndim - b.ndim) + b.shape
    spread_a = a.reshape([n for length in a.shape for n in (length, 1)])
    spread_b = b.reshape([n for length in b_shape for n in (1, length)])
    return np.multiply(spread_a, spread_b).reshape([n * m for n, m in zip(a.shape, b_shape)])


# ---------------------------------------------------------------- padding

def _pad_pairs(x, ndim, as_index=False):
    """`x` (one value, a pair, or a pair per axis) as a (before, after) pair for each of `ndim` axes."""
    if x is None:
        return ((None, None),) * ndim
    x = np.array(x)
    if as_index:
        x = np.rint(x).astype(np.intp)
    if x.ndim < 3:
        if x.size == 1:
            x = x.reshape(-1)
            if as_index and x[0] < 0:
                raise ValueError("index can't contain negative values")
            return ((x[0], x[0]),) * ndim
        if x.size == 2 and x.shape != (2, 1):
            x = x.reshape(-1)
            if as_index and (x[0] < 0 or x[1] < 0):
                raise ValueError("index can't contain negative values")
            return ((x[0], x[1]),) * ndim
    if as_index and np.min(x) < 0:
        raise ValueError("index can't contain negative values")
    return broadcast_to(x, (ndim, 2)).tolist()


def _pad_join(before, middle, after, axis):
    """The three arrays joined along `axis`, the outer two cast to the middle one's dtype."""
    return np.concatenate([before.astype(middle.dtype), middle, after.astype(middle.dtype)], axis=axis)


def _pad_full(shape, value, like):
    """An array of one value, which objects keep as it is."""
    made = np.empty(shape, dtype=like.dtype)
    made[...] = value
    return made


def _pad_shape(a, axis, width):
    """The shape of `a` with the length of one axis replaced by `width`."""
    return a.shape[:axis] + (int(width),) + a.shape[axis + 1:]


def _pad_edges(a, axis):
    """The first and the last slice of `a` along `axis`, each keeping the axis with length 1."""
    return a[_at(axis, slice(0, 1))], a[_at(axis, slice(a.shape[axis] - 1, None))]


def _pad_median(chunk, axis):
    """The median of `chunk` along `axis`, keeping the axis; NaN where the slice holds one."""
    n = chunk.shape[axis]
    ordered = np.sort(chunk, axis=axis)
    middle = np.mean(ordered[_at(axis, slice((n - 1) // 2, n // 2 + 1))], axis=axis, keepdims=True)
    if _kind(chunk) in "fc" and n:
        middle = np.where(np.isnan(ordered[_at(axis, slice(n - 1, None))]), np.nan, middle).astype(middle.dtype)
    return middle


def _pad_stat(a, axis, lengths, mode):
    """The (before, after) values for padding with a statistic of the slices nearest each edge."""
    size = a.shape[axis]
    first, last = [size if n is None or size < n else n for n in lengths]
    if (first == 0 or last == 0) and mode in ("maximum", "minimum"):
        raise ValueError("stat_length of 0 yields no value for padding")
    stat = {"maximum": lambda chunk: np.max(chunk, axis=axis, keepdims=True),
            "minimum": lambda chunk: np.min(chunk, axis=axis, keepdims=True),
            "mean": lambda chunk: np.mean(chunk, axis=axis, keepdims=True),
            "median": lambda chunk: _pad_median(chunk, axis)}[mode]
    values = []
    for chunk in (a[_at(axis, slice(0, first))], a[_at(axis, slice(size - last, size))]):
        value = stat(chunk)
        values.append(np.rint(value) if _kind(a) in "iu" and _kind(value) == "f" else value)
    return values


def _pad_reflect(a, axis, left, right, odd, include_edge):
    """`a` grown along `axis` by mirror images of itself, with or without repeating the edge element."""
    period = a.shape[axis]
    skip = 0 if include_edge else 1
    while left > 0 or right > 0:
        size = a.shape[axis]
        span = size // period * period if include_edge else (size - 1) // (period - 1) * (period - 1)
        n_left, n_right = _b.min(span, left), _b.min(span, right)
        before = _flip(a[_at(axis, slice(skip, skip + n_left))], axis)
        after = _flip(a[_at(axis, slice(size - skip - n_right, size - skip))], axis)
        if odd:
            first, last = _pad_edges(a, axis)
            before, after = 2 * first - before, 2 * last - after
        a = _pad_join(before, a, after, axis)
        left, right = left - n_left, right - n_right
    return a


def _pad_wrap(a, axis, left, right):
    """`a` grown along `axis` by repeats of itself."""
    original = a.shape[axis]
    while left > 0 or right > 0:
        size = a.shape[axis]
        period = size // original * original
        n_left, n_right = _b.min(period, left), _b.min(period, right)
        before = a[_at(axis, slice(period - n_left, period))]
        after = a[_at(axis, slice(size - period, size - period + n_right))]
        a = _pad_join(before, a, after, axis)
        left, right = left - n_left, right - n_right
    return a


def pad(array, pad_width, mode='constant', **kwargs):
    """A new array: `array` with `pad_width` extra elements before and after along each axis, filled per `mode`."""
    array = np.asarray(array)
    made = _padded(array, pad_width, mode, kwargs)
    made = made if made.dtype is array.dtype else made.astype(array.dtype)
    return np.asfortranarray(made) if array.ndim > 1 and np._turned(array, "K") else made


def _padded(array, pad_width, mode, kwargs):
    if isinstance(pad_width, dict):
        pairs = [(0, 0)] * array.ndim
        for axis, width in pad_width.items():
            if isinstance(width, int):
                pairs[axis] = (width, width)
            elif isinstance(width, tuple) and len(width) == 2 and _b.all(isinstance(n, int) for n in width):
                pairs[axis] = width
            else:
                raise AssertionError(f"Expected code to be unreachable, but got: {width!r}")
        pad_width = pairs
    pad_width = np.asarray(pad_width)
    if pad_width.dtype.kind != 'i':
        raise TypeError('`pad_width` must be of integral type.')
    pad_width = _pad_pairs(pad_width, array.ndim, as_index=True)
    padded = array.copy()
    if callable(mode):
        for axis, (left, right) in enumerate(pad_width):
            padded = _pad_join(np.zeros(_pad_shape(padded, axis, left), dtype=array.dtype), padded,
                               np.zeros(_pad_shape(padded, axis, right), dtype=array.dtype), axis)
        for axis in range(padded.ndim):
            for index in ndindex(padded.shape[:axis] + padded.shape[axis + 1:]):
                line = index[:axis] + (slice(None),) + index[axis:]
                vector = padded[line].copy()
                mode(vector, pad_width[axis], axis, kwargs)
                padded[line] = vector
        return padded
    allowed = {'empty': [], 'edge': [], 'wrap': [], 'constant': ['constant_values'], 'linear_ramp': ['end_values'],
               'maximum': ['stat_length'], 'mean': ['stat_length'], 'median': ['stat_length'],
               'minimum': ['stat_length'], 'reflect': ['reflect_type'], 'symmetric': ['reflect_type']}
    if mode not in allowed:
        raise ValueError(f"mode '{mode}' is not supported")
    unsupported = set(kwargs) - set(allowed[mode])
    if unsupported:
        raise ValueError(f"unsupported keyword arguments for mode '{mode}': {unsupported}")
    if mode == "constant":
        extras = _pad_pairs(kwargs.get("constant_values", 0), array.ndim)
    elif mode == "linear_ramp":
        extras = _pad_pairs(kwargs.get("end_values", 0), array.ndim)
    elif mode in ("maximum", "minimum", "mean", "median"):
        extras = _pad_pairs(kwargs.get("stat_length"), array.ndim, as_index=True)
    else:
        extras = ((None, None),) * array.ndim
    if array.size == 0 and mode not in ("constant", "empty"):
        for axis, widths in enumerate(pad_width):
            if array.shape[axis] == 0 and _b.any(widths):
                raise ValueError(f"can't extend empty axis {axis} using modes other than 'constant' or 'empty'")
        return np.empty([n + left + right for n, (left, right) in zip(array.shape, pad_width)], dtype=array.dtype)
    for axis, ((left, right), extra) in enumerate(zip(pad_width, extras)):
        if mode == "constant":
            padded = _pad_join(_pad_full(_pad_shape(padded, axis, left), extra[0], array), padded,
                               _pad_full(_pad_shape(padded, axis, right), extra[1], array), axis)
        elif mode == "empty":
            padded = _pad_join(np.empty(_pad_shape(padded, axis, left), dtype=array.dtype), padded,
                               np.empty(_pad_shape(padded, axis, right), dtype=array.dtype), axis)
        elif mode == "linear_ramp":
            first, last = _pad_edges(padded, axis)
            before = np.linspace(extra[0], np.squeeze(first, axis=axis), num=left, endpoint=False,
                                 dtype=array.dtype, axis=axis)
            after = np.linspace(extra[1], np.squeeze(last, axis=axis), num=right, endpoint=False,
                                dtype=array.dtype, axis=axis)
            padded = _pad_join(before, padded, _flip(after, axis), axis)
        elif mode in ("reflect", "symmetric") and array.shape[axis] != 1:
            padded = _pad_reflect(padded, axis, left, right, kwargs.get("reflect_type", "even") == "odd",
                                  mode == "symmetric")
        elif mode == "wrap":
            padded = _pad_wrap(padded, axis, left, right)
        else:
            first, last = _pad_edges(padded, axis) if mode in ("edge", "reflect", "symmetric") else \
                _pad_stat(padded, axis, extra, mode)
            padded = _pad_join(np.repeat(first, left, axis=axis), padded, np.repeat(last, right, axis=axis), axis)
    return padded


# ---------------------------------------------------------------- copying with a change of type

def astype(x, dtype, /, *, copy=True, device=None):
    """`x` with its numbers converted to `dtype`; `x` itself when it already has that dtype and copy is False."""
    if not (isinstance(x, np.ndarray) or isscalar(x)):
        raise TypeError(f"Input should be a NumPy array or scalar. It is a {type(x)} instead.")
    if device is not None and device != "cpu":
        raise ValueError(f'Device not understood. Only "cpu" is allowed, but received: {device}')
    if not copy and x.dtype == np.dtype(dtype):
        return x
    return x.astype(dtype)


def _cast_rank(kind):
    """Where a dtype kind stands in the order bool, unsigned, signed, float, complex."""
    return "buifc".index(kind)


def _castable(source, target, casting):
    """Whether numbers of dtype `source` may be written into dtype `target` under a casting rule."""
    if casting == "unsafe" or source == target:
        return True
    if casting in ("no", "equiv") or _cast_rank(source.kind) > _cast_rank(target.kind):
        return False
    if casting == "same_kind" or source.kind == "b":
        return True
    float_bits = {2: 11, 4: 24, 8: 53}          # the whole numbers a float holds exactly, by its size in bytes
    exact = {"u": 8 * source.itemsize, "i": 8 * source.itemsize - 1,
             "f": float_bits.get(source.itemsize, 64), "c": float_bits.get(source.itemsize // 2, 64)}[source.kind]
    holds = {"u": 8 * target.itemsize, "i": 8 * target.itemsize - 1,
             "f": float_bits.get(target.itemsize, 64), "c": float_bits.get(target.itemsize // 2, 64)}[target.kind]
    if source.kind in "iu" and target.kind in "fc" and source.itemsize == 8:
        return holds >= 53                      # NumPy counts 64-bit whole numbers as safe in a 64-bit float
    return holds >= exact


def copyto(dst, src, casting='same_kind', where=True):
    """Nothing: writes `src`, broadcast, into `dst` in place where `where` is True."""
    if not isinstance(dst, np.ndarray):
        raise TypeError(f"copyto() argument 1 must be numpy.ndarray, not {type(dst).__name__}")
    if casting not in ("no", "equiv", "safe", "same_kind", "unsafe", "same_value"):
        raise ValueError(f"casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe', or 'same_value' (got {casting!r})")
    target = dst.dtype
    plain = type(src) in (int, float, complex)      # a plain Python number only has to be of a kind that fits
    source = np.asarray(type(src)() if plain else src).dtype
    if not plain or target.kind not in "iufcb":
        src = np.asarray(src)
        allowed = np.can_cast(source, target, casting)
    else:
        allowed = casting == "unsafe" or (source == target if casting == "equiv" else np.result_type(target, src) == target or (source.kind, target.kind) == ("i", "u"))
    if not allowed:
        raise TypeError(f"Cannot cast {'scalar' if plain or not np.ndim(src) else 'array data'} from {source!r} to {target!r} "
                        f"according to the rule '{casting}'")
    if plain and casting != "unsafe":
        src = np.asarray(src, dtype=target)
    dst = dst if type(dst) is np.ndarray else np._n_bare(dst)
    if where is True:
        dst[...] = src
        return
    where = np.asarray(where)
    if where.dtype.kind != "b":
        raise TypeError(f"Cannot cast array data from {where.dtype!r} to dtype('bool') according to the rule 'safe'")
    if not dst.flags.writeable:
        raise ValueError("assignment destination is read-only")
    try:
        mask, values = (np._stretch(x, broadcast_shapes(dst.shape, x.shape)) for x in (where, np.asarray(src)))
        if not mask.shape == values.shape == dst.shape:
            raise ValueError
    except ValueError:
        raise ValueError(f"could not broadcast {'where mask' if where.ndim > dst.ndim else 'input array'} from shape {np.shape(src)} into shape {dst.shape}"
                         .replace(", ", ",")) from None
    dst[mask] = values[mask]


def asarray_chkfinite(a, dtype=None, order=None):
    """`a` as an array, after checking that it holds no NaN and no infinity."""
    a = np.asarray(a, dtype=dtype)
    if _kind(a) in "fc" and not np.all(np.isfinite(a)):
        raise ValueError("array must not contain infs or NaNs")
    return a


# ================================================================ picking, placing, sorting and sets

# ---------------------------------------------------------------- flat indices and coordinates

def _clip_mode(mode):
    """`mode` if it is one of the ways to treat an index that is out of bounds."""
    if mode not in ("raise", "wrap", "clip"):
        raise ValueError(f"clipmode must be one of 'clip', 'raise', or 'wrap' (got {mode!r})")
    return mode


def _shape_tuple(shape):
    """A shape given as one whole number or a sequence of them, as a tuple of ints."""
    try:
        return (_operator.index(shape),)
    except TypeError:
        return tuple(_operator.index(n) for n in shape)


def _whole_indices(indices):
    """`indices` as an intp array; booleans count as 0 and 1, anything else that is not whole is refused."""
    indices = np.asarray(indices)
    if _kind(indices) not in "biu":
        raise TypeError("only int indices permitted")
    return indices.astype(np.intp)


def unravel_index(indices, shape, order="C"):
    """A tuple with one array per axis of `shape`: the coordinates of the given flat indices."""
    if order not in ("C", "F"):
        raise ValueError("only 'C' or 'F' order is permitted")
    shape = _shape_tuple(shape)
    indices = _whole_indices(indices)
    size = _math.prod(shape)
    if not shape and indices.ndim:
        raise ValueError("multiple indices are not supported for 0d arrays")
    if indices.size and (np.min(indices) < 0 or np.max(indices) >= size):
        bad = indices.reshape(-1)[np.nonzero(np.logical_or(indices < 0, indices >= size).reshape(-1))[0][0]]
        raise ValueError(f"index {bad} is out of bounds for array with size {size}")
    coords = []
    for n in (shape if order == "F" else shape[::-1]):
        coords.append((indices % n)[()])
        indices = indices // n
    return tuple(coords if order == "F" else coords[::-1])


def ravel_multi_index(multi_index, dims, mode="raise", order="C"):
    """The flat indices, in an array of shape `dims`, of the elements at the given coordinates."""
    dims = _shape_tuple(dims)
    modes = (mode,) * len(dims) if isinstance(mode, str) else tuple(mode)
    if len(modes) != len(dims):
        raise ValueError(f"list of clipmodes has wrong length ({len(modes)} instead of {len(dims)})")
    if order not in ("C", "F"):
        raise ValueError("only 'C' or 'F' order is permitted")
    if len(multi_index) != len(dims):
        raise ValueError(f"parameter multi_index must be a sequence of length {len(dims)}")
    steps = _strides(dims) if order == "C" else _strides(dims[::-1])[::-1]
    flat = np.zeros((), dtype=np.intp)
    for coord, n, step, how in zip(multi_index, dims, steps, modes):
        coord = _whole_indices(coord)
        if n == 0 and coord.size:
            raise ValueError("cannot unravel if shape has zero entries (is empty).")
        if _clip_mode(how) == "wrap":
            coord = coord % n
        elif how == "clip":
            coord = np.minimum(np.maximum(coord, 0), n - 1)
        elif coord.size and (np.min(coord) < 0 or np.max(coord) >= n):
            raise ValueError("invalid entry in coordinates array")
        flat = flat + coord * step
    return flat[()]


def flatnonzero(a):
    """The indices, in the flattened array, of the elements that are not zero."""
    return np.nonzero(np.ravel(a))[0]


def extract(condition, arr):
    """The elements of the flattened `arr` where the flattened `condition` is not zero."""
    return np.take(np.ravel(arr), np.nonzero(np.ravel(condition))[0])


# ---------------------------------------------------------------- writing into an array in place

def _cycled(values, count):
    """The first `count` elements of the 1-D `values`, starting over from its beginning when it runs out."""
    return np.take(values, np.arange(count) % values.size)


def _flat_as(values, dtype):
    """`values` as a 1-D array of `dtype`. Like NumPy, an array is only taken when the cast loses nothing."""
    if hasattr(values, "dtype") and not np.can_cast(values.dtype, dtype, "safe"):
        raise TypeError(f"Cannot cast array data from {values.dtype!r} to {dtype!r} according to the rule 'safe'")
    return np.asarray(values).astype(dtype).reshape(-1)


def place(arr, mask, vals):
    """Nothing; sets the elements of `arr` where `mask` is true to the first values of `vals`, repeated as needed."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"place() argument 1 must be numpy.ndarray, not {type(arr).__name__}")
    mask = np.asarray(mask)
    if mask.size != arr.size:
        raise ValueError("place: mask and data must be the same size")
    mask = mask.astype(np.bool_).reshape(arr.shape)
    count = int(np.sum(mask))
    vals = _flat_as(vals, arr.dtype)
    if count:
        if vals.size == 0:
            raise ValueError("Cannot insert from an empty array!")
        arr[mask] = _cycled(vals, count)


def put(a, ind, v, mode="raise"):
    """Nothing; sets the elements of `a` at the flat indices `ind` to the values `v`, repeated as needed."""
    if not isinstance(a, np.ndarray):
        raise TypeError(f"argument 1 must be numpy.ndarray, not {type(a)}")
    _clip_mode(mode)
    ind = np.asarray(ind).reshape(-1).astype(np.intp)
    v = np.asarray(v).reshape(-1)
    if ind.size == 0 or v.size == 0:
        return
    n = a.size
    if mode == "wrap":
        ind = ind % n
    elif mode == "clip":
        ind = np.minimum(np.maximum(ind, 0), n - 1)
    else:
        if np.min(ind) < -n or np.max(ind) >= n:
            bad = ind[np.nonzero(np.logical_or(ind < -n, ind >= n))[0][0]]
            raise IndexError(f"index {bad} is out of bounds for axis 0 with size {n}")
        ind = np.where(ind < 0, ind + n, ind)
    flat = a.copy().reshape(-1)
    flat[ind] = _cycled(v, ind.size).astype(a.dtype)
    a[...] = flat.reshape(a.shape)


def putmask(a, /, mask, values):
    """Nothing; where `mask` is true, sets each element of `a` to the value at the same flat position in `values`."""
    if not isinstance(a, np.ndarray):
        raise TypeError("putmask: first argument must be an array")
    mask = np.asarray(mask)
    if mask.size != a.size:
        raise ValueError("putmask: mask and data must be the same size")
    values = _flat_as(values, a.dtype)
    if values.size:
        mask = mask.astype(np.bool_).reshape(a.shape)
        a[mask] = _cycled(values, a.size).reshape(a.shape)[mask]


def put_along_axis(arr, indices, values, axis):
    """Nothing; sets the elements of `arr` picked along `axis` by `indices` to `values`."""
    if axis is None:
        if indices.ndim != 1:
            raise ValueError("when axis=None, `indices` must have a single dimension.")
        shape, axis = (arr.size,), 0
    else:
        shape, axis = arr.shape, _axis(axis, arr.ndim)
    if _kind(indices) not in "iu":
        raise IndexError("`indices` must be an integer array")
    if indices.ndim != len(shape):
        raise ValueError("`indices` and `arr` must have the same number of dimensions")
    where = _flat_along_axis(shape, indices, axis)
    values = np.asarray(values)
    if values.ndim > where.ndim or broadcast_shapes(values.shape, where.shape) != where.shape:
        raise ValueError(f"shape mismatch: value array of shape {values.shape} could not be broadcast "
                         f"to indexing result of shape {where.shape}")
    flat = arr.copy().reshape(-1)
    flat[where.reshape(-1)] = broadcast_to(values, where.shape).reshape(-1).astype(arr.dtype)
    arr[...] = flat.reshape(arr.shape)


# ---------------------------------------------------------------- choosing between arrays

def select(condlist, choicelist, default=0):
    """An array that takes each element from the first choice whose condition is true there, else `default`."""
    if len(condlist) != len(choicelist):
        raise ValueError("list of cases must be same length as list of conditions")
    if len(condlist) == 0:
        raise ValueError("select with an empty condition list is not possible")
    choices = [c if type(c) in (int, float, complex) else np.asarray(c) for c in (*choicelist, default)]
    try:
        dtype = np.result_type(*choices)
    except TypeError as e:
        raise TypeError(f"Choicelist and default value do not have a common dtype: {e}") from None
    conds = broadcast_arrays(*condlist)
    choices = broadcast_arrays(*choices)
    for i, cond in enumerate(conds):
        if _kind(cond) != "b":
            raise TypeError(f"invalid entry {i} in condlist: should be boolean ndarray")
    shape = broadcast_shapes(conds[0].shape, choices[0].shape)
    result = broadcast_to(choices[-1], shape).astype(dtype)
    for cond, choice in zip(conds[::-1], choices[-2::-1]):
        result = np.where(cond, choice.astype(dtype), result)
    return result


def piecewise(x, condlist, funclist, *args, **kw):
    """An array like `x` where each element is the value of the function whose condition holds there, else 0."""
    x = np.asarray(x)
    if np.asarray(condlist).ndim == 0 or (not isinstance(condlist[0], (list, np.ndarray)) and x.ndim != 0):
        condlist = [condlist]
    conds = np.asarray(condlist, dtype=np.bool_)
    n = conds.shape[0]
    if n == len(funclist) - 1:
        conds = np.concatenate([conds, np.logical_not(np.any(conds, axis=0, keepdims=True))], axis=0)
    elif n != len(funclist):
        raise ValueError(f"with {n} condition(s), either {n} or {n + 1} functions are expected")
    shape = x.shape
    if x.ndim == 0:                                 # a mask needs an axis to pick along
        x, conds = x.reshape(1), conds.reshape(conds.shape[0], 1)
    y = np.zeros_like(x)
    for i, func in enumerate(funclist):
        cond = conds[i]
        if not callable(func):
            y[cond] = func
        elif np.any(cond):
            y[cond] = func(x[cond], *args, **kw)
    return y.reshape(shape)


def choose(a, choices, out=None, mode="raise"):
    """An array that takes each element from the choice whose number `a` holds at that place."""
    given, choices = choices, [c if type(c) in (int, float, complex) else np.asarray(c) for c in choices]
    if not choices:
        raise ValueError("0-length sequence.")
    kinds = [given.dtype] if isinstance(given, np.ndarray) else [getattr(c, "dtype", None) for c in choices]
    dtype = kinds[0] if _b.all(k is not None and k == kinds[0] for k in kinds) else np.result_type(*choices)
    a = np.asarray(a)
    if _kind(a) not in "biu":
        raise TypeError(f"Cannot cast array data from {a.dtype!r} to dtype('int64') according to the rule 'safe'")
    a, n = a.astype(np.intp), len(choices)
    if _clip_mode(mode) == "wrap":
        a = a % n
    elif mode == "clip":
        a = np.minimum(np.maximum(a, 0), n - 1)
    elif a.size and (np.min(a) < 0 or np.max(a) >= n):
        raise ValueError("invalid entry in choice array")
    choices = [np.asarray(c) for c in choices]
    shape = broadcast_shapes(a.shape, *[c.shape for c in choices])
    size = _math.prod(shape)
    table = np.stack([broadcast_to(c, shape).astype(dtype) for c in choices]).reshape(-1)
    where = broadcast_to(a, shape).reshape(-1) * size + np.arange(size, dtype=np.intp)
    made = np.take(table, where).reshape(shape)
    return _into((made if made.dtype is dtype else made.astype(dtype))[()], out)


def compress(condition, a, axis=None, out=None):
    """The slices of `a` along `axis` (the elements of the flattened `a`, without one) where `condition` is true."""
    condition = np.asarray(condition)
    if condition.ndim != 1:
        raise ValueError("condition must be a 1-d array")
    a = np.asarray(a)
    if axis is None or not a.ndim and axis in (0, -1):
        a, axis = a.reshape(-1), 0
    return np.take(a, np.nonzero(condition)[0], axis=_axis(axis, a.ndim), out=out)


# ---------------------------------------------------------------- applying functions

def apply_along_axis(func1d, axis, arr, *args, **kwargs):
    """An array of the results of func1d on every 1-D slice of `arr` along `axis`; they take that axis's place."""
    arr = np.asarray(arr)
    axis = _axis(axis, arr.ndim)
    slices = np.moveaxis(arr, axis, -1)
    outer = slices.shape[:-1]
    if 0 in outer:
        raise ValueError("Cannot apply_along_axis when any iteration dimensions are 0")
    buff = None
    for index in _itertools.product(*[range(n) for n in outer]):
        index += (Ellipsis,)
        res = np.asarray(func1d(slices[index], *args, **kwargs))
        if buff is None:
            buff = np.zeros(outer + res.shape, dtype=res.dtype)
            dims = list(range(buff.ndim))
            order = dims[:axis] + dims[len(outer):] + dims[axis:len(outer)]
        buff[index] = res
    return np.transpose(buff, order)


def apply_over_axes(func, a, axes):
    """`a` after func(a, axis) has been applied for each of `axes` in turn, with the number of dimensions kept."""
    val = np.asarray(a)
    ndim = a.ndim
    if np.asarray(axes).ndim == 0:
        axes = (axes,)
    for axis in axes:
        if axis < 0:
            axis = ndim + axis
        res = func(val, axis)
        if res.ndim != val.ndim:
            res = np.expand_dims(res, axis)
            if res.ndim != val.ndim:
                raise ValueError("function is not returning an array of the correct shape")
        val = res
    return val


_CORE_DIMS = r"\((?:\w+(?:,\w+)*)?\)"
_CORE_DIMS_LIST = f"{_CORE_DIMS}(?:,{_CORE_DIMS})*"


def _core_dims(signature):
    """The names of the core dimensions of each input and of each output in a signature like '(m,n),(n)->(m)'."""
    signature = _re.sub(r"\s+", "", signature)
    if not _re.match(f"^{_CORE_DIMS_LIST}->{_CORE_DIMS_LIST}$", signature):
        raise ValueError(f"not a valid gufunc signature: {signature}")
    return tuple([tuple(_re.findall(r"\w+", arg)) for arg in _re.findall(_CORE_DIMS, side)]
                 for side in signature.split("->"))


def _note_core_sizes(sizes, arg, dims):
    """Nothing; records in `sizes` the lengths of the core dimensions `dims` at the end of arg's shape."""
    if not dims:
        return
    if arg.ndim < len(dims):
        raise ValueError(f"{arg.ndim}-dimensional argument does not have enough dimensions for all core "
                         f"dimensions {dims!r}")
    for dim, size in zip(dims, arg.shape[-len(dims):]):
        if sizes.setdefault(dim, size) != size:
            raise ValueError(f"inconsistent size for core dimension {dim!r}: {size!r} vs {sizes[dim]!r}")


class vectorize:
    """A function that calls `pyfunc` for each set of elements of its array arguments, broadcast together,
    and gives back the results as arrays."""

    def __init__(self, pyfunc=_NoValue, otypes=None, doc=None, excluded=None, cache=False, signature=None):
        if pyfunc is not _NoValue and not callable(pyfunc):
            raise TypeError("When used as a decorator, only accepts keyword arguments.")
        self.pyfunc, self.cache, self.signature = pyfunc, cache, signature
        if pyfunc is not _NoValue and hasattr(pyfunc, "__name__"):
            self.__name__ = pyfunc.__name__
        self._doc = doc
        self.__doc__ = pyfunc.__doc__ if doc is None and hasattr(pyfunc, "__doc__") else doc
        if isinstance(otypes, str):
            for char in otypes:
                try:
                    np.dtype(char)
                except TypeError:
                    raise ValueError(f"Invalid otype specified: {char}") from None
        elif otypes is not None and not hasattr(otypes, "__iter__"):
            raise ValueError("Invalid otype specification")
        self.otypes = otypes
        self.excluded = set() if excluded is None else set(excluded)
        self._in_and_out_core_dims = None if signature is None else _core_dims(signature)

    def __call__(self, *args, **kwargs):
        if self.pyfunc is _NoValue:                 # used as a decorator: this call hands over the function
            self.pyfunc = args[0]
            self.__name__ = self.pyfunc.__name__
            self.__doc__ = self.pyfunc.__doc__ if self._doc is None else self._doc
            return self
        if not kwargs and not self.excluded:
            func, vargs = self.pyfunc, args
        else:
            names = [name for name in kwargs if name not in self.excluded]
            places = [i for i in range(len(args)) if i not in self.excluded]

            def func(*vargs):
                full = list(args)
                for i, value in zip(places, vargs):
                    full[i] = value
                return self.pyfunc(*full, **{**kwargs, **dict(zip(names, vargs[len(places):]))})

            vargs = [args[i] for i in places] + [kwargs[name] for name in names]
        if self.signature is not None:
            return self._call_with_signature(func, vargs)
        if not vargs:
            return func()
        return self._call_elementwise(func, vargs)

    def _dtypes(self):
        """The dtypes asked for with `otypes`, or None."""
        return None if self.otypes is None else [np.dtype(t) for t in self.otypes]

    def _call_elementwise(self, func, args):
        """The results of func on each set of elements of the arguments: one array, or a tuple of them."""
        args = [np.asarray(a) for a in args]
        dtypes, ready = self._dtypes(), []
        if dtypes is None:
            if _b.any(a.size == 0 for a in args):
                raise ValueError("cannot call `vectorize` on size 0 inputs unless `otypes` is set")
            first = func(*[a.reshape(-1)[0] for a in args])
            several = isinstance(first, tuple)
            dtypes = [np.dtype(np.asarray(out).dtype.char) for out in (first if several else (first,))]
            if self.cache:
                ready.append(first)
        else:
            several = len(dtypes) != 1
        args = broadcast_arrays(*args)
        order = np._shared_order(args)
        if order is not None:           # the calls go through memory as it lies
            made = self._call_elementwise(func, [a.transpose(order) for a in args])
            back = sorted(range(len(order)), key=order.__getitem__)
            return tuple(m.transpose(back) for m in made) if isinstance(made, tuple) else made.transpose(back)
        shape = args[0].shape
        results = [ready.pop() if ready else func(*xs) for xs in zip(*[a.reshape(-1).tolist() for a in args])]
        if not several:
            return np.array(results, dtype=dtypes[0]).reshape(shape)
        return tuple(np.array([r[k] for r in results], dtype=dtype).reshape(shape) for k, dtype in enumerate(dtypes))

    def _call_with_signature(self, func, args):
        """The results of func on the core-dimension slices of the arguments, looped over their other axes."""
        in_dims, out_dims = self._in_and_out_core_dims
        if len(args) != len(in_dims):
            raise TypeError(f"wrong number of positional arguments: expected {len(in_dims)!r}, got {len(args)!r}")
        args = [np.asarray(a) for a in args]
        sizes = {}
        for arg, dims in zip(args, in_dims):
            _note_core_sizes(sizes, arg, dims)
        loop = broadcast_shapes(*[arg.shape[:arg.ndim - len(dims)] for arg, dims in zip(args, in_dims)])
        args = [broadcast_to(arg, loop + tuple(sizes[d] for d in dims)) for arg, dims in zip(args, in_dims)]
        dtypes = self._dtypes()
        outputs = None
        for index in _itertools.product(*[range(n) for n in loop]):
            results = func(*[arg[index] for arg in args])
            count = len(results) if isinstance(results, tuple) else 1
            if count != len(out_dims):
                raise ValueError(f"wrong number of outputs from pyfunc: expected {len(out_dims)!r}, got {count!r}")
            if count == 1:
                results = (results,)
            if outputs is None:
                results = [np.asarray(r) for r in results]
                for result, dims in zip(results, out_dims):
                    _note_core_sizes(sizes, result, dims)
                outputs = [np.empty(loop + tuple(sizes[d] for d in dims), dtype=dtypes[k] if dtypes else result.dtype)
                           for k, (result, dims) in enumerate(zip(results, out_dims))]
            for output, result in zip(outputs, results):
                output[index] = result
        if outputs is None:
            if dtypes is None:
                raise ValueError("cannot call `vectorize` on size 0 inputs unless `otypes` is set")
            if _b.any(d not in sizes for dims in out_dims for d in dims):
                raise ValueError("cannot call `vectorize` with a signature including new output dimensions "
                                 "on size 0 inputs")
            outputs = [np.empty(loop + tuple(sizes[d] for d in dims), dtype=dtype)
                       for dims, dtype in zip(out_dims, dtypes)]
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


# ---------------------------------------------------------------- sorting

def lexsort(keys, axis=-1):
    """The indices that sort by the last key first, then by the one before it where that ties, and so on."""
    keys = [np.asarray(keys[i]) for i in range(len(keys))]
    if not keys:
        raise TypeError("need sequence of keys with len > 0 in lexsort")
    if _b.any(key.shape != keys[0].shape for key in keys):
        raise ValueError("all keys need to be the same shape")
    if keys[0].ndim == 0:
        return np.zeros((), dtype=np.intp)[()]
    axis = _axis(axis, keys[0].ndim)
    order = np.argsort(keys[0], axis=axis, kind="stable")
    for key in keys[1:]:
        again = np.argsort(take_along_axis(key, order, axis), axis=axis, kind="stable")
        order = take_along_axis(order, again, axis)
    return order


def _check_kth(kth, n):
    """Nothing; refuses places `kth` that are not whole numbers from -n to n - 1."""
    kth = np.asarray(kth)
    if _kind(kth) == "b":
        raise ValueError("Booleans unacceptable as partition index")
    if _kind(kth) not in "iu":
        raise TypeError("Partition index must be integer")
    for k in kth.reshape(-1).tolist():
        k = k + n if k < 0 else k
        if n and not 0 <= k < n:
            raise ValueError(f"kth(={k}) out of bounds ({n})")


def _partition_axis(a, kth, axis, kind):
    """(the array to partition, the axis as a whole number) after checking the arguments of a partition."""
    if kind != "introselect":
        raise ValueError(f"select kind must be 'introselect' (got {kind!r})")
    if axis is None:
        a, axis = a.reshape(-1), 0
    axis = _axis(axis, a.ndim)
    _check_kth(kth, a.shape[axis])
    return a, axis


def partition(a, kth, axis=-1, kind="introselect", order=None):
    """A copy of `a` with the kth element along `axis` where sorting would put it, smaller ones before, larger after.
    This one is fully sorted, which is one such arrangement."""
    given = a = np.asanyarray(a)
    a, axis = _partition_axis(np.asarray(a), kth, axis, kind)
    result = np.sort(a, axis=axis, order=order)
    return result if type(given) is np.ndarray else np._finalized(type(given), result, given)


def argpartition(a, kth, axis=-1, kind="introselect", order=None):
    """The indices that arrange `a` along `axis` as partition does. They are the ones that sort it."""
    a = np.asarray(a)
    a, axis = _partition_axis(a.reshape(1) if a.ndim == 0 else a, kth, axis, kind)
    return np.argsort(a, axis=axis, kind="stable")


def sort_complex(a):
    """`a` sorted along its last axis, as a complex array."""
    b = np.sort(np.asarray(a))
    if _kind(b) == "c":
        return b
    return b.astype("F" if b.dtype.char in "bhBH" else "G" if b.dtype.char == "g" else "D")


# ---------------------------------------------------------------- unique values and sets

_UniqueAllResult = _collections.namedtuple("UniqueAllResult", "values indices inverse_indices counts")
_UniqueCountsResult = _collections.namedtuple("UniqueCountsResult", "values counts")
_UniqueInverseResult = _collections.namedtuple("UniqueInverseResult", "values inverse_indices")


def unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None, *, equal_nan=True,
           sorted=True):
    """The sorted distinct values of `ar` (distinct slices along `axis`, when given); with any return_* flag, a
    tuple that also has where each first appears, the indices that rebuild `ar`, and how often each occurs."""
    ar = np.asarray(ar)
    tracked = return_index or return_inverse
    if axis is None or ar.ndim == 1:
        if axis is not None:
            _axis(axis, ar.ndim)
        flat = ar.reshape(-1)
        perm = np.argsort(flat, kind="stable") if tracked else None
        aux = np.take(flat, perm) if tracked else np.sort(flat)
        new = np.ones(aux.shape, dtype=np.bool_)
        new[1:] = aux[1:] != aux[:-1]
        if equal_nan and _kind(aux) in "fc":
            nans = int(np.sum(np.isnan(aux)))       # they are sorted to the end, and no two compare equal
            if nans > 1:
                new[aux.size - nans + 1:] = False
        values, inverse_shape = aux[new], ar.shape
    else:
        axis = _axis(axis, ar.ndim)
        moved = np.moveaxis(ar, axis, 0)
        count, width = moved.shape[0], _math.prod(moved.shape[1:])
        rows = moved.reshape(count, width)
        perm = lexsort([rows[:, j] for j in range(width - 1, -1, -1)]) if width else np.arange(count)
        aux = np.take(rows, perm, axis=0)
        new = np.ones(count, dtype=np.bool_)
        new[1:] = np.any(aux[1:] != aux[:-1], axis=1)
        values = np.take(aux, np.nonzero(new)[0], axis=0).reshape((int(np.sum(new)),) + moved.shape[1:])
        values, inverse_shape = np.moveaxis(values, 0, axis), (count,)
    if not (tracked or return_counts):
        return values
    out = [values]
    if return_index:
        out.append(perm[new])
    if return_inverse:
        inverse = np.empty(new.shape, dtype=np.intp)
        inverse[perm] = np.cumsum(new) - 1
        out.append(inverse.reshape(inverse_shape))
    if return_counts:
        starts = np.concatenate([np.nonzero(new)[0], np.array([new.size], dtype=np.intp)])
        out.append(starts[1:] - starts[:-1])
    return tuple(out)


def unique_all(x):
    """(values, indices, inverse_indices, counts): the distinct values of `x`, where each first appears, the
    indices that rebuild `x`, and how often each occurs. NaNs are each their own value."""
    return _UniqueAllResult(*unique(x, return_index=True, return_inverse=True, return_counts=True, equal_nan=False))


def unique_counts(x):
    """(values, counts): the distinct values of `x` and how often each occurs. NaNs are each their own value."""
    return _UniqueCountsResult(*unique(x, return_counts=True, equal_nan=False))


def unique_inverse(x):
    """(values, inverse_indices): the distinct values of `x` and the indices into them that rebuild `x`."""
    return _UniqueInverseResult(*unique(x, return_inverse=True, equal_nan=False))


def unique_values(x):
    """The distinct values of `x`, NaNs each their own value."""
    return unique(x, equal_nan=False, sorted=False)


def isin(element, test_elements, assume_unique=False, invert=False, *, kind=None):
    """A boolean array shaped like `element`: whether each of its values is one of `test_elements`."""
    element = np.asarray(element)
    tests = np.asarray(test_elements).reshape(-1)
    if kind not in (None, "sort", "table"):
        raise ValueError(f"Invalid kind: '{kind}'. Please use None, 'sort' or 'table'.")
    if kind == "table" and not (_kind(element) in "biu" and _kind(tests) in "biu"):
        raise ValueError("The 'table' method is only supported for boolean or integer arrays. "
                         "Please select 'sort' or None for kind.")
    flat = element.reshape(-1)
    if _kind(element) == "O" or _kind(tests) == "O":
        found = np.zeros(flat.shape, dtype=np.bool_)
        for x in tests:
            found |= np.asarray(flat == x, dtype=np.bool_)
    elif tests.size == 0:
        found = np.zeros(flat.shape, dtype=np.bool_)
    else:
        dtype = np.result_type(flat.dtype, tests.dtype)
        flat, pool = flat.astype(dtype), np.sort(tests.astype(dtype))
        found = np.take(pool, np.minimum(np.searchsorted(pool, flat), pool.size - 1)) == flat
    return (np.logical_not(found) if invert else found).reshape(element.shape)


def intersect1d(ar1, ar2, assume_unique=False, return_indices=False):
    """The sorted values that are in both arrays; with return_indices, also where each first is in either."""
    ar1, ar2 = np.asarray(ar1), np.asarray(ar2)
    if assume_unique:
        ar1, ar2 = ar1.reshape(-1), ar2.reshape(-1)
    elif return_indices:
        ar1, first1 = unique(ar1, return_index=True)
        ar2, first2 = unique(ar2, return_index=True)
    else:
        ar1, ar2 = unique(ar1), unique(ar2)
    aux = np.concatenate((ar1, ar2))
    if not return_indices:
        aux = np.sort(aux)
        return aux[:-1][aux[1:] == aux[:-1]]
    order = np.argsort(aux, kind="stable")
    aux = np.take(aux, order)
    both = aux[1:] == aux[:-1]
    in1, in2 = order[:-1][both], order[1:][both] - ar1.size
    if not assume_unique:
        in1, in2 = first1[in1], first2[in2]
    return aux[:-1][both], in1, in2


def union1d(ar1, ar2):
    """The sorted values that are in either array."""
    return unique(np.concatenate((np.asarray(ar1).reshape(-1), np.asarray(ar2).reshape(-1))))


def setdiff1d(ar1, ar2, assume_unique=False):
    """The values of `ar1` that are not in `ar2`: sorted and distinct, unless assume_unique says they already are."""
    if assume_unique:
        ar1 = np.asarray(ar1).reshape(-1)
    else:
        ar1, ar2 = unique(ar1), unique(ar2)
    return ar1[isin(ar1, ar2, invert=True)]


def setxor1d(ar1, ar2, assume_unique=False):
    """The sorted values that are in exactly one of the two arrays."""
    if not assume_unique:
        ar1, ar2 = unique(ar1), unique(ar2)
    aux = np.concatenate((np.asarray(ar1).reshape(-1), np.asarray(ar2).reshape(-1)))
    if aux.size == 0:
        return aux
    aux = np.sort(aux)
    edge = np.ones(1, dtype=np.bool_)
    flag = np.concatenate((edge, aux[1:] != aux[:-1], edge))
    return aux[np.logical_and(flag[1:], flag[:-1])]


# ---------------------------------------------------------------- counting and bits

def bincount(x, /, weights=None, minlength=0):
    """How often each whole number from 0 to the largest in `x` occurs, or the sum of its weights, as an array."""
    given, x = x, np.asarray(x)
    if minlength is None:
        raise TypeError("use 0 instead of None for minlength")
    minlength = _operator.index(minlength)
    if minlength < 0:
        raise ValueError("'minlength' must not be negative")
    if x.ndim != 1:
        raise ValueError("object too deep for desired array" if x.ndim else
                         "object of too small depth for desired array")
    if _kind(x) not in "biu" and (x.size or hasattr(given, "dtype")):       # an empty list counts as whole numbers
        raise TypeError(f"Cannot cast array data from {x.dtype!r} to dtype('int64') according to the rule 'safe'")
    if x.size == 0:
        return np.zeros(minlength, dtype=np.intp)
    x = x.astype(np.intp)
    if np.min(x) < 0:
        raise ValueError("'list' argument must have no negative elements")
    length = _b.max(int(np.max(x)) + 1, minlength)
    if weights is None:
        upto = np.searchsorted(np.sort(x), np.arange(length + 1, dtype=np.intp))
        return upto[1:] - upto[:-1]
    weights = np.asarray(weights)
    if _kind(weights) == "c":
        raise TypeError("float() argument must be a string or a real number, not 'complex'")
    if weights.shape != x.shape:
        raise ValueError("The weights and list don't have the same length.")
    totals = [0.0] * length
    for i, w in zip(x.tolist(), weights.astype(np.float64).tolist()):       # in order, as NumPy adds them up
        totals[i] += w
    return np.array(totals, dtype=np.float64)


def digitize(x, bins, right=False):
    """For each value of `x`, the number of the bin it falls in: bins[i-1] <= x < bins[i] for rising bins."""
    x, bins = np.asarray(x), np.asarray(bins)
    if _kind(x) == "c":
        raise TypeError("x may not be complex")
    _safely(bins, np.float64)
    if bins.ndim != 1:
        raise ValueError("object too deep for desired array" if bins.ndim else
                         "object of too small depth for desired array")
    up, down = bins[1:] > bins[:-1], bins[1:] < bins[:-1]
    changes = np.nonzero(bins[1:] != bins[:-1])[0]
    rising = changes.size == 0 or bool(up[changes[0]])     # the first two bins that differ say which way they go
    if np.any(down if rising else up):
        raise ValueError("bins must be monotonically increasing or decreasing")
    side = "left" if right else "right"
    if rising:
        return np.searchsorted(bins, x, side=side)
    return bins.size - np.searchsorted(bins[::-1], x, side=side)


def _bit_weights(bitorder):
    """What the eight bits of a byte are worth, first bit first, as a uint8 array."""
    if bitorder not in ("big", "little"):
        raise ValueError("'order' must be either 'little' or 'big'")
    weights = [128, 64, 32, 16, 8, 4, 2, 1]
    return np.array(weights if bitorder == "big" else weights[::-1], dtype=np.uint8)


def packbits(a, /, axis=None, bitorder="big"):
    """A uint8 array with the elements of `a` along `axis`, read as bits (zero or not), packed eight to a byte."""
    a = np.asarray(a)
    if _kind(a) not in "biu":
        raise TypeError("Expected an input array of integer or boolean data type")
    weights = _bit_weights(bitorder)
    if axis is None:
        a, axis = a.reshape(-1), 0
    axis = _axis(axis, a.ndim)
    bits = np.moveaxis(a != 0, axis, -1)
    count = -(-bits.shape[-1] // 8)
    spare = np.zeros(bits.shape[:-1] + (count * 8 - bits.shape[-1],), dtype=np.bool_)
    bits = np.concatenate([bits, spare], axis=-1).reshape(bits.shape[:-1] + (count, 8))
    return np.moveaxis(np.sum(bits * weights, axis=-1).astype(np.uint8), -1, axis)


def unpackbits(a, /, axis=None, count=None, bitorder="big"):
    """A uint8 array of zeros and ones: the bits of the bytes of `a` along `axis`, cut or zero-filled to `count`."""
    a = np.asarray(a)
    if a.dtype.name != "uint8":
        raise TypeError("Expected an input array of unsigned byte data type")
    weights = _bit_weights(bitorder)
    if axis is None:
        a, axis = a.reshape(-1), 0
    axis = _axis(axis, a.ndim)
    a = np.moveaxis(a, axis, -1)
    total = a.shape[-1] * 8
    bits = (np.bitwise_and(a[..., None], weights) != 0).astype(np.uint8).reshape(a.shape[:-1] + (total,))
    if count is not None:
        if count < 0:
            count += total
            if count < 0:
                raise ValueError("-count larger than number of elements")
        spare = np.zeros(a.shape[:-1] + (_b.max(count - total, 0),), dtype=np.uint8)
        bits = np.concatenate([bits[..., :count], spare], axis=-1)
    return np.moveaxis(bits, -1, axis)


# ================================================================ array arithmetic

# ---------------------------------------------------------------- differences and integrals

def _along(axis, index):
    """An index that applies `index` to one axis and takes everything along the axes before it."""
    return (slice(None),) * axis + (index,)


def _conjugate(a):
    """The complex conjugate of `a`; `a` itself when its numbers are not complex."""
    return conj(a) if _kind(a) == "c" else a


def diff(a, n=1, axis=-1, prepend=_NoValue, append=_NoValue):
    """The differences between neighbours along `axis`, taken `n` times, after joining on `prepend` and `append`."""
    if n == 0:
        return a
    if n < 0:
        raise ValueError("order must be non-negative but got " + repr(n))
    a = np.asarray(a)
    if a.ndim == 0:
        raise ValueError("diff requires input that is at least one dimensional")
    axis = _axis(axis, a.ndim)
    edge = a.shape[:axis] + (1,) + a.shape[axis + 1:]
    parts = [a]
    if prepend is not _NoValue:
        prepend = np.asarray(prepend)
        parts.insert(0, broadcast_to(prepend, edge) if prepend.ndim == 0 else prepend)
    if append is not _NoValue:
        append = np.asarray(append)
        parts.append(broadcast_to(append, edge) if append.ndim == 0 else append)
    if len(parts) > 1:
        a = np.concatenate(parts, axis=axis)
    upper, lower = _along(axis, slice(1, None)), _along(axis, slice(None, -1))
    for _ in range(n):
        a = np.not_equal(a[upper], a[lower]) if _kind(a) == "b" else a[upper] - a[lower]
    return a


def ediff1d(ary, to_end=None, to_begin=None):
    """The differences between neighbours of the flattened array, with `to_begin` before and `to_end` after."""
    ary = np.asarray(ary).reshape(-1)
    if to_begin is None and to_end is None:
        return ary[1:] - ary[:-1]
    rank = {"b": 0, "u": 1, "i": 1, "f": 2, "c": 3}
    ends = []
    for name, end in (("to_begin", to_begin), ("to_end", to_end)):
        end = np.asarray([] if end is None else end).reshape(-1)
        if end.size and rank[_kind(end)] > rank[_kind(ary)]:
            raise TypeError(f"dtype of `{name}` must be compatible with input `ary` under the `same_kind` rule.")
        ends.append(end.astype(ary.dtype))
    return np.concatenate([ends[0], ary[1:] - ary[:-1], ends[1]])


def gradient(f, *varargs, axis=None, edge_order=1):
    """The slope of `f` along each axis asked for (central differences inside, one-sided at the ends)."""
    f = np.asarray(f)
    axes = _axes(axis, f.ndim)
    if len(varargs) == 0:
        spacings = [1.0] * len(axes)
    elif len(varargs) == 1 and np.asarray(varargs[0]).ndim == 0:
        spacings = list(varargs) * len(axes)
    elif len(varargs) == len(axes):
        spacings = list(varargs)
        for i, distances in enumerate(spacings):
            distances = np.asarray(distances)
            if distances.ndim == 0:
                continue
            if distances.ndim != 1:
                raise ValueError("distances must be either scalars or 1d")
            if distances.shape[0] != f.shape[axes[i]]:
                raise ValueError("when 1d, distances must match the length of the corresponding dimension")
            if _kind(distances) in "iu":
                distances = distances.astype(np.float64)
            steps = diff(distances)
            spacings[i] = steps[0] if np.all(steps == steps[0]) else steps
    else:
        raise TypeError("invalid number of arguments")
    if edge_order > 2:
        raise ValueError("'edge_order' greater than 2 not supported")
    otype = f.dtype
    if _kind(f) == "M":                 # the differences of dates are spans
        otype = np.dtype(otype.str.replace("M8", "m8"))
        f = f.view(otype)
    elif _kind(f) not in "fcm":
        if _kind(f) in "iu":
            f = f.astype(np.float64)
        otype = np.float64
    slopes = []
    for axis, h in zip(axes, spacings):
        if f.shape[axis] < edge_order + 1:
            raise ValueError("Shape of array too small to calculate a numerical gradient, "
                             "at least (edge_order + 1) elements are required.")
        out = np.empty(f.shape, dtype=otype)
        uniform = np.asarray(h).ndim == 0
        before, here, after = f[_along(axis, slice(None, -2))], f[_along(axis, slice(1, -1))], f[_along(axis, slice(2, None))]
        if uniform:
            out[_along(axis, slice(1, -1))] = (after - before) / (2. * h)
        else:
            dx1, dx2 = h[0:-1], h[1:]
            shape = [1] * f.ndim
            shape[axis] = -1
            a = (-(dx2) / (dx1 * (dx1 + dx2))).reshape(shape)
            b = ((dx2 - dx1) / (dx1 * dx2)).reshape(shape)
            c = (dx1 / (dx2 * (dx1 + dx2))).reshape(shape)
            out[_along(axis, slice(1, -1))] = a * before + b * here + c * after
        if edge_order == 1:
            first, last = (h, h) if uniform else (h[0], h[-1])
            out[_along(axis, 0)] = (f[_along(axis, 1)] - f[_along(axis, 0)]) / first
            out[_along(axis, -1)] = (f[_along(axis, -1)] - f[_along(axis, -2)]) / last
        else:
            if uniform:
                a, b, c = -1.5 / h, 2. / h, -0.5 / h
            else:
                dx1, dx2 = h[0], h[1]
                a = -(2. * dx1 + dx2) / (dx1 * (dx1 + dx2))
                b = (dx1 + dx2) / (dx1 * dx2)
                c = - dx1 / (dx2 * (dx1 + dx2))
            out[_along(axis, 0)] = a * f[_along(axis, 0)] + b * f[_along(axis, 1)] + c * f[_along(axis, 2)]
            if uniform:
                a, b, c = 0.5 / h, -2. / h, 1.5 / h
            else:
                dx1, dx2 = h[-2], h[-1]
                a = (dx2) / (dx1 * (dx1 + dx2))
                b = - (dx2 + dx1) / (dx1 * dx2)
                c = (2. * dx2 + dx1) / (dx2 * (dx1 + dx2))
            out[_along(axis, -1)] = a * f[_along(axis, -3)] + b * f[_along(axis, -2)] + c * f[_along(axis, -1)]
        slopes.append(out)
    return slopes[0] if len(axes) == 1 else tuple(slopes)


def trapezoid(y, x=None, dx=1.0, axis=-1):
    """The integral of `y` along `axis` by the trapezoid rule, at the sample points `x` or `dx` apart."""
    y = np.asanyarray(y)
    if x is None:
        d = dx
    else:
        x = np.asanyarray(x)
        if x.ndim == 1:
            d = diff(x)
            shape = [1] * y.ndim
            shape[axis] = d.shape[0]
            d = d.reshape(shape)
        else:
            d = diff(x, axis=axis)
    upper, lower = [slice(None)] * y.ndim, [slice(None)] * y.ndim
    upper[axis], lower[axis] = slice(1, None), slice(None, -1)
    return (d * (y[tuple(upper)] + y[tuple(lower)]) / 2.0).sum(axis)


def _cumulative(accumulate, identity, x, axis, dtype, out, include_initial):
    """The running sums or products of `x` along `axis`, after `identity` when the start is included."""
    x = _atleast_1d(x)
    if axis is None:
        if x.ndim >= 2:
            raise ValueError("For arrays which have more than one dimension ``axis`` argument is required.")
        axis = 0
    if dtype is None:
        res = accumulate(x, axis=axis)
    else:
        res = accumulate(x.astype(dtype), axis=axis).astype(dtype)
    if include_initial:
        shape = list(x.shape)
        shape[axis] = 1
        res = np.concatenate([np.full(shape, identity, dtype=res.dtype), res], axis=axis)
    return _into(res, out)


def cumulative_sum(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    """The running sums of `x` along `axis`, starting with a 0 when `include_initial`."""
    return _cumulative(np.cumsum, 0, x, axis, dtype, out, include_initial)


def cumulative_prod(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    """The running products of `x` along `axis`, starting with a 1 when `include_initial`."""
    return _cumulative(np.cumprod, 1, x, axis, dtype, out, include_initial)


def ptp(a, axis=None, out=None, keepdims=_NoValue):
    """The largest element minus the smallest, over everything or along `axis`."""
    keep = {} if keepdims is _NoValue else {"keepdims": keepdims}
    return _into(np.max(a, axis=axis, **keep) - np.min(a, axis=axis, **keep), out)


def unwrap(p, discont=None, axis=-1, *, period=2 * _math.pi):
    """`p` with whole periods added so that no step between neighbours along `axis` exceeds `discont`."""
    p = np.asarray(p)
    dd = diff(p, axis=axis)
    if discont is None:
        discont = period / 2
    dtype = np.result_type(dd, period)
    if _kind(dtype) in "iu":
        interval_high, rem = _b.divmod(period, 2)
        boundary_ambiguous = rem == 0
    else:
        interval_high = period / 2
        boundary_ambiguous = True
    interval_low = -interval_high
    ddmod = np.mod(dd - interval_low, period) + interval_low
    if boundary_ambiguous:
        ddmod = np.where(np.logical_and(ddmod == interval_low, dd > 0), interval_high, ddmod)
    ph_correct = np.where(np.abs(dd) < discont, 0, ddmod - dd)
    up = p.astype(dtype)
    rest = _along(_axis(axis, p.ndim), slice(1, None))
    up[rest] = p[rest] + np.cumsum(ph_correct, axis=axis)
    return up


# ---------------------------------------------------------------- products

def cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None):
    """The cross products of the 3-vectors along `axisa` of `a` and `axisb` of `b`, put along `axisc`."""
    if axis is not None:
        axisa, axisb, axisc = (axis,) * 3
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim < 1 or b.ndim < 1:
        raise ValueError("At least one array has zero dimension")
    a = np.moveaxis(a, _axis(axisa, a.ndim), -1)
    b = np.moveaxis(b, _axis(axisb, b.ndim), -1)
    if a.shape[-1] != 3 or b.shape[-1] != 3:
        raise ValueError("Both input arrays must be (arrays of) 3-dimensional vectors, "
                         f"but they are {a.shape[-1]} and {b.shape[-1]} dimensional instead.")
    shape = broadcast_shapes(a.shape[:-1], b.shape[:-1]) + (3,)
    axisc = _axis(axisc, len(shape))
    dtype = np.result_type(a.dtype, b.dtype)
    a, b = a.astype(dtype), b.astype(dtype)
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    cp = np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)
    return np.moveaxis(cp, -1, axisc)


def tensordot(a, b, axes=2):
    """The products of `a` and `b` summed over the paired axes: the last `axes` of a with the first of b, or the two lists."""
    if iterable(axes):
        axes_a, axes_b = axes
    else:
        axes_a, axes_b = list(range(-axes, 0)), list(range(axes))
    axes_a = list(axes_a) if iterable(axes_a) else [axes_a]
    axes_b = list(axes_b) if iterable(axes_b) else [axes_b]
    if len(set(axes_a)) != len(axes_a) or len(set(axes_b)) != len(axes_b):
        raise ValueError("duplicate axes are not allowed in tensordot")
    a, b = np.asarray(a), np.asarray(b)
    equal = len(axes_a) == len(axes_b)
    if equal:
        for k in range(len(axes_a)):
            if a.shape[axes_a[k]] != b.shape[axes_b[k]]:
                equal = False
                break
            if axes_a[k] < 0:
                axes_a[k] += a.ndim
            if axes_b[k] < 0:
                axes_b[k] += b.ndim
    if not equal:
        raise ValueError("shape-mismatch for sum")
    free_a = [k for k in range(a.ndim) if k not in axes_a]
    free_b = [k for k in range(b.ndim) if k not in axes_b]
    summed = _math.prod(a.shape[k] for k in axes_a)
    at = np.transpose(a, free_a + axes_a).reshape((_math.prod(a.shape[k] for k in free_a), summed))
    bt = np.transpose(b, axes_b + free_b).reshape((summed, _math.prod(b.shape[k] for k in free_b)))
    return np.dot(at, bt).reshape([a.shape[k] for k in free_a] + [b.shape[k] for k in free_b])


def vdot(a, b, /):
    """The dot product of the two arrays flattened, the first one conjugated."""
    a, b = (np._wide.to_native(x) if np._wide._is_number(x.dtype) and x.dtype.char not in "gG" else x for x in (np.asarray(a), np.asarray(b)))
    return np.dot(_conjugate(a.reshape(-1)), b.reshape(-1))


def _over_stacks(product, x1, core1, x2, core2, name):
    """product(a, b) for the last core1 axes of x1 with the last core2 axes of x2, over their leading axes broadcast."""
    x1, x2 = np.asarray(x1), np.asarray(x2)
    for i, (x, core) in enumerate(((x1, core1), (x2, core2))):
        if x.ndim < core:
            raise ValueError(f"{name}: Input operand {i} does not have enough dimensions (has {x.ndim}, needs {core})")
    lead1, lead2 = x1.shape[:x1.ndim - core1], x2.shape[:x2.ndim - core2]
    lead = broadcast_shapes(lead1, lead2)
    if not lead:
        return product(x1, x2)

    def own(index, shape):
        return tuple(0 if n == 1 else i for i, n in zip(index[len(lead) - len(shape):], shape))

    parts = [np.asarray(product(x1[own(index, lead1)], x2[own(index, lead2)]))
             for index in _itertools.product(*[range(n) for n in lead])]
    if not parts:
        one = np.asarray(product(np.zeros(x1.shape[len(lead1):], dtype=x1.dtype), np.zeros(x2.shape[len(lead2):], dtype=x2.dtype)))
        return np.zeros(lead + one.shape, dtype=one.dtype)
    return np.stack(parts).reshape(lead + parts[0].shape)


def vecdot(x1, x2, /, *, axis=-1):
    """The dot products of the vectors along `axis` of x1 (conjugated) and x2, the other axes broadcast."""
    x1, x2 = np.asarray(x1), np.asarray(x2)
    if x1.ndim and x2.ndim:
        x1, x2 = np.moveaxis(x1, axis, -1), np.moveaxis(x2, axis, -1)
    return _over_stacks(lambda a, b: np.dot(_conjugate(a), b), x1, 1, x2, 1, "vecdot")


def matvec(x1, x2, /):
    """The products of the matrices in the last two axes of x1 with the vectors in the last axis of x2."""
    return _over_stacks(np.matmul, x1, 2, x2, 1, "matvec")


def vecmat(x1, x2, /):
    """The products of the vectors in the last axis of x1 (conjugated) with the matrices in the last two axes of x2."""
    return _over_stacks(lambda a, b: np.matmul(_conjugate(a), b), x1, 1, x2, 2, "vecmat")


_EINSUM_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _einsum_term(term, where):
    """One subscripts term as a list of letters, with Ellipsis where its '...' is."""
    labels = []
    if not isinstance(term, str):
        for item in term:
            if item is not Ellipsis and not 0 <= item < 52:
                raise ValueError("subscript is not within the valid range [0, 52)")
            labels.append(item if item is Ellipsis else _EINSUM_LETTERS[item])
        return labels
    at = 0
    while at < len(term):
        if term.startswith("...", at) and Ellipsis not in labels:
            labels.append(Ellipsis)
            at += 3
        elif term[at] in _EINSUM_LETTERS:
            labels.append(term[at])
            at += 1
        elif term[at] == ".":
            raise ValueError(f"einstein sum subscripts string contains a '.' that is not part of an ellipsis ('...') in {where}")
        else:
            raise ValueError(f"invalid subscript '{term[at]}' in einstein sum subscripts string, subscripts must be letters")
    return labels


def _einsum_plan(operands):
    """An einsum call as (arrays, the labels of each one's axes, the labels of the output's axes).

    A label is a letter, or for an axis under '...' its position counted from the end of those axes (-1, -2, ...).
    """
    if not operands:
        raise ValueError("must specify the einstein sum subscripts string and at least one operand, "
                         "or at least one operand and its corresponding subscripts list")
    if isinstance(operands[0], str):
        inputs, arrow, output = operands[0].replace(" ", "").partition("->")
        arrays, terms = list(operands[1:]), inputs.split(",")
        output = output if arrow else None
    else:
        arrays, terms = list(operands[0::2]), list(operands[1::2])
        output = arrays.pop() if len(arrays) > len(terms) else None
    if not arrays:
        raise ValueError("must specify the einstein sum subscripts string and at least one operand")
    if len(terms) != len(arrays):
        raise ValueError("the number of operands is not the number of terms in the einstein sum subscripts")
    arrays = [np.asarray(a) for a in arrays]
    labels = []
    for i, (a, term) in enumerate(zip(arrays, terms)):
        term = _einsum_term(term, f"operand {i}")
        extra = a.ndim - len(term) + (Ellipsis in term)
        if extra < 0:
            raise ValueError(f"einstein sum subscripts string contains too many subscripts for operand {i}")
        if Ellipsis in term:
            at = term.index(Ellipsis)
            term = term[:at] + list(range(-extra, 0)) + term[at + 1:]
        elif extra:
            raise ValueError("operand has more dimensions than subscripts given in einstein sum, "
                             "but no '...' ellipsis provided to broadcast the extra dimensions.")
        labels.append(term)
    everything = [label for term in labels for label in term]
    under_dots = sorted({label for label in everything if not isinstance(label, str)})
    if output is None:
        letters = sorted({label for label in everything if isinstance(label, str)})
        return arrays, labels, under_dots + [label for label in letters if everything.count(label) == 1]
    output = _einsum_term(output, "the output")
    if Ellipsis in output:
        at = output.index(Ellipsis)
        output = output[:at] + under_dots + output[at + 1:]
    elif under_dots:
        raise ValueError("output has more dimensions than subscripts given in einstein sum, "
                         "but no '...' ellipsis provided to broadcast the extra dimensions.")
    for label in output:
        if output.count(label) > 1:
            raise ValueError(f"einstein sum subscripts string includes output subscript '{label}' multiple times")
        if label not in everything:
            raise ValueError(f"einstein sum subscripts string included output subscript '{label}' "
                             "which never appeared in an input")
    return arrays, labels, output


def _einsum_diagonals(a, labels, i):
    """`a` with the axes that share a label collapsed into their diagonal (put last), and its labels after that."""
    for label in dict.fromkeys(labels):
        while labels.count(label) > 1:
            p, q = [k for k, other in enumerate(labels) if other == label][:2]
            n, m = a.shape[p], a.shape[q]
            if n != m:
                raise ValueError(f"dimensions in operand {i} for collapsing index '{label}' don't match ({n} != {m})")
            a = np.moveaxis(np.moveaxis(a, q, -1), p, -1)
            a = a.reshape(a.shape[:-2] + (n * n,))[..., ::n + 1]
            labels = [other for k, other in enumerate(labels) if k not in (p, q)] + [label]
    return a, labels


def _einsum_sum(a, labels, keep):
    """`a` summed over the axes whose labels are not in `keep` (keeping its dtype), and the labels that are left."""
    for k in range(len(labels) - 1, -1, -1):
        if labels[k] not in keep:
            a = np.any(a, axis=k) if _kind(a) == "b" else np.asarray(np.sum(a, axis=k)).astype(a.dtype)
    return a, [label for label in labels if label in keep]


def _einsum_align(a, labels, order):
    """`a` with its axes put in the order of the labels in `order`, and an axis of length 1 for each label it lacks."""
    present = [label for label in order if label in labels]
    a = np.transpose(a, [labels.index(label) for label in present])
    return a.reshape([a.shape[present.index(label)] if label in present else 1 for label in order])


def einsum(*operands, out=None, optimize=False, **kwargs):
    """The sum of products of the operands' elements that the subscripts describe (Einstein's convention)."""
    for name in kwargs:
        if name not in ("dtype", "order", "casting"):
            raise TypeError(f"einsum() got an unexpected keyword argument '{name}'")
    arrays, labels, output = _einsum_plan(operands)
    if _b.any(_kind(a) not in "biufcO" for a in arrays):
        raise TypeError("invalid data type for einsum")
    dtype = kwargs.get("dtype")
    if dtype is None:
        dtype = np.result_type(*[a.dtype for a in arrays])
    terms = [_einsum_diagonals(a.astype(dtype), term, i) for i, (a, term) in enumerate(zip(arrays, labels))]
    a, la = terms[0]
    for k, (b, lb) in enumerate(terms[1:], 2):
        later = set(output).union(*[term for _, term in terms[k:]])
        a, la = _einsum_sum(a, la, later | set(lb))
        b, lb = _einsum_sum(b, lb, later | set(la))
        shared = [label for label in la if label in lb]
        gone = [label for label in shared if label not in later]
        if gone and len(gone) == len(shared) and _b.all(a.shape[la.index(x)] == b.shape[lb.index(x)] for x in gone):
            a = tensordot(a, b, axes=([la.index(x) for x in gone], [lb.index(x) for x in gone]))
            la = [label for label in la + lb if label not in gone]
        else:
            both = la + [label for label in lb if label not in la]
            a, la = _einsum_sum(_einsum_align(a, la, both) * _einsum_align(b, lb, both), both, later)
    a, la = _einsum_sum(a, la, output)
    a = np.transpose(a, [la.index(label) for label in output])
    if out is None:
        return a[()]
    return _into(a, out)


# ---------------------------------------------------------------- sliding products and interpolation

def _correlate_operands(a, v, mode):
    """The two 1-D arrays as one dtype, and the mode as 0 (valid), 1 (same) or 2 (full)."""
    a, v = np.asarray(a), np.asarray(v)
    for x in (a, v):
        if x.ndim != 1:
            raise ValueError("object too deep for desired array" if x.ndim else "object of too small depth for desired array")
    if a.shape[0] == 0:
        raise ValueError("first array argument cannot be empty")
    if v.shape[0] == 0:
        raise ValueError("second array argument cannot be empty")
    if isinstance(mode, str):
        if mode not in ("valid", "same", "full"):
            raise ValueError(f"mode must be one of 'valid', 'same', or 'full' (got '{mode}')")
        mode = ("valid", "same", "full").index(mode)
    elif mode not in (0, 1, 2):
        raise ValueError("integer convolve/correlate mode must be 0, 1, or 2")
    dtype = np.result_type(a.dtype, v.dtype)
    return a.astype(dtype), v.astype(dtype), mode


def _correlation(a, v, mode):
    """dot(a[i:i + len(v)], v) for each place the shorter `v` fits along `a`, and where it overhangs when the mode asks."""
    n1, n2 = a.shape[0], v.shape[0]
    left, right = ((0, 0), (n2 // 2, n2 - n2 // 2 - 1), (n2 - 1, n2 - 1))[mode]
    middle = n1 - n2 + 1
    head = [np.dot(a[:n2 - k], v[k:]) for k in range(left, 0, -1)]
    tail = [np.dot(a[middle + k:], v[:n2 - 1 - k]) for k in range(right)]
    if _kind(a) == "f" and n2 <= 11:        # NumPy adds a short kernel's products up one after the other
        body = np.zeros(middle, dtype=a.dtype)
        for k in range(n2):
            body = body + a[k:k + middle] * v[k]
    else:
        body = np.array([np.dot(a[i:i + n2], v) for i in range(middle)], dtype=a.dtype)
    return np.concatenate([np.array(head, dtype=a.dtype), body, np.array(tail, dtype=a.dtype)])


def correlate(a, v, mode='valid'):
    """The cross-correlation of two 1-D arrays: sum over n of a[n + k] * conj(v[n]) for each shift k the mode keeps."""
    a, v, mode = _correlate_operands(a, v, mode)
    v = _conjugate(v)
    if v.shape[0] > a.shape[0]:
        return _correlation(v, a, mode)[::-1]
    return _correlation(a, v, mode)


def convolve(a, v, mode='full'):
    """The convolution of two 1-D arrays: sum over n of a[n] * v[k - n] for each k the mode keeps."""
    a, v = _atleast_1d(a), _atleast_1d(v)
    if a.shape[0] == 0:
        raise ValueError("a cannot be empty")
    if v.shape[0] == 0:
        raise ValueError("v cannot be empty")
    if v.shape[0] > a.shape[0]:
        a, v = v, a
    a, v, mode = _correlate_operands(a, v[::-1], mode)
    return _correlation(a, v, mode)


@_functools.cache
def _points(name, *kinds):
    import ctypes as ct
    import os
    from .. import accel
    f = getattr(ct.PyDLL(accel.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_points.py"))._lib._name), "pyx_" + name)
    f.argtypes, f.restype = [getattr(ct, k) for k in kinds], None
    return f


def quick_order(keys):
    """The places of int64 numbers in order, equal ones as numpy.argsort (an introsort) leaves them; np.argsort of this cup keeps
    them in their own order."""
    keys = np.ascontiguousarray(keys, dtype=np.int64)
    n = keys.shape[0]
    if n <= 16:                                         # (so few are sorted by inserting, which keeps equal ones in their order)
        return np.argsort(keys, kind="stable")
    sample = np.sort(keys[::n // 256]) if n > 4096 else keys[:0]
    if not (sample[1:] == sample[:-1]).any():           # without equal ones there is only one order, and np.argsort finds it faster
        order = np.argsort(keys, kind="stable")
        ordered = keys[order]
        if not (ordered[1:] == ordered[:-1]).any():
            return order
    out = np.empty(n, np.int64)
    _points("quick", *["c_int64"] * 3)(np._f_address(keys), n, np._f_address(out))
    return out


def spread(counts):
    """The number of each count as often as it says (int64, none of them negative)."""
    out = np.empty(int(counts.sum()), np.int64)
    _points("spread", *["c_int64"] * 3)(np._f_address(counts), counts.shape[0], np._f_address(out))
    return out


def in_whole(v):
    """Numbers as int64 that sort as they do (no nan)."""
    if v.dtype.kind == "f":
        bits = (v.astype(np.float64) + 0.0).view(np.int64)
        return np.where(bits < 0, bits ^ np.iinfo(np.int64).max, bits)
    if v.dtype.kind == "u" and v.dtype.itemsize == 8:
        return (v ^ np.uint64(1 << 63)).view(np.int64)
    return v.astype(np.int64)


def _interp_line(x, xp, fp, left, right, turned=False):
    """The straight lines through the points (xp, fp) read off at `x`; `left` and `right` outside the points."""
    shape = np.shape(x)
    x, xp, fp = (np.ascontiguousarray(v, dtype=np.float64) for v in (x, xp, fp))
    out = np.empty(shape, np.float64)
    ends = np.array([left, right], np.float64).view(np.int64).tolist()
    at = np._f_address
    _points("lines", *["c_int64"] * 7, "c_bool", "c_int64")(at(x), x.size, at(xp), at(fp), xp.shape[0], *ends, turned, at(out))
    return out


def _safely(given, want):
    """Refuses what does not fit a dtype by the rule "safe"."""
    have = np.asarray(given).dtype
    if not np.can_cast(have, want, "safe") and have.kind not in "iuf":
        raise TypeError(f"Cannot cast array data from {have!r} to {np.dtype(want)!r} according to the rule 'safe'")


def interp(x, xp, fp, left=None, right=None, period=None):
    """The piecewise-linear function through the points (xp, fp), xp increasing, evaluated at `x`."""
    fp = np.asarray(fp)
    is_complex = _kind(fp) == "c"
    for given, want in ((fp, np.complex128 if is_complex else np.float64), (x, np.float64), (xp, np.float64)):
        _safely(given, want)
    x, xp = np.asarray(x, dtype=np.float64), np.asarray(xp, dtype=np.float64)
    fp = fp.astype(np.complex128 if is_complex else np.float64)
    if period is not None:
        if period == 0:
            raise ValueError("period must be a non-zero value")
        period = _b.abs(period)
        left = right = None
        if xp.ndim != 1 or fp.ndim != 1:
            raise ValueError("Data points must be 1-D sequences")
        if xp.shape[0] != fp.shape[0]:
            raise ValueError("fp and xp are not of the same length")
        x, xp = x % period, xp % period
        order = quick_order(in_whole(xp)) if not np.isnan(xp).any() else np.argsort(xp)
        xp, fp = np.take(xp, order), np.take(fp, order)
        xp = np.concatenate((xp[-1:] - period, xp, xp[0:1] + period))
        fp = np.concatenate((fp[-1:], fp, fp[0:1]))
    for points in (xp, fp):
        if points.ndim != 1:
            raise ValueError("object too deep for desired array" if points.ndim else "object of too small depth for desired array")
    if xp.shape[0] == 0:
        raise ValueError("array of sample points is empty")
    if fp.shape[0] != xp.shape[0]:
        raise ValueError("fp and xp are not of the same length.")
    left = fp[0] if left is None else left
    right = fp[-1] if right is None else right
    if is_complex:
        y = np.empty(x.shape, np.complex128)
        y.real = _interp_line(x, xp, fp.real, left.real, right.real, True)
        y.imag = _interp_line(x, xp, fp.imag, left.imag, right.imag, True)
        if xp.shape[0] > 1:
            y.imag[np.isnan(x)] = 0.0
    else:
        y = _interp_line(x, xp, fp, left, right)
    return y[()]


# ---------------------------------------------------------------- covariance

def cov(m, y=None, rowvar=True, bias=False, ddof=None, fweights=None, aweights=None, *, dtype=None):
    """The covariance matrix of the variables in the rows of `m` (and of `y`), each column one observation."""
    if ddof is not None and ddof != int(ddof):
        raise ValueError("ddof must be integer")
    m = np.asarray(m)
    if m.ndim > 2:
        raise ValueError("m has more than 2 dimensions")
    if y is not None:
        y = np.asarray(y)
        if y.ndim > 2:
            raise ValueError("y has more than 2 dimensions")
    if dtype is None:
        dtype = np.result_type(m, np.float64) if y is None else np.result_type(m, y, np.float64)
    X = _atleast_2d(m.astype(dtype))
    if not rowvar and m.ndim != 1:
        X = X.T
    if X.shape[0] == 0:
        return np.array([]).reshape(0, 0)
    if y is not None:
        y = _atleast_2d(y.astype(dtype))
        if not rowvar and y.shape[0] != 1:
            y = y.T
        X = np.concatenate((X, y), axis=0)
    if ddof is None:
        ddof = 1 if bias == 0 else 0
    w = None
    if fweights is not None:
        fweights = np.asarray(fweights, dtype=np.float64)
        if not np.all(fweights == np.rint(fweights)):
            raise TypeError("fweights must be integer")
        if fweights.ndim > 1:
            raise RuntimeError("cannot handle multidimensional fweights")
        if fweights.shape[0] != X.shape[1]:
            raise RuntimeError("incompatible numbers of samples and fweights")
        if np.any(fweights < 0):
            raise ValueError("fweights cannot be negative")
        w = fweights
    if aweights is not None:
        aweights = np.asarray(aweights, dtype=np.float64)
        if aweights.ndim > 1:
            raise RuntimeError("cannot handle multidimensional aweights")
        if aweights.shape[0] != X.shape[1]:
            raise RuntimeError("incompatible numbers of samples and aweights")
        if np.any(aweights < 0):
            raise ValueError("aweights cannot be negative")
        w = aweights if w is None else w * aweights
    if w is None:
        avg = np.mean(X, axis=1)
        fact = X.shape[1] - ddof
    else:
        w_sum = np.sum(w.astype(np.result_type(X.dtype, w.dtype)))
        if w_sum == 0:
            raise ZeroDivisionError("Weights sum to zero, can't be normalized")
        avg = np.sum(X * w, axis=1) / w_sum
        if ddof == 0:
            fact = w_sum
        elif aweights is None:
            fact = w_sum - ddof
        else:
            fact = w_sum - ddof * np.sum(w * aweights) / w_sum
    if fact <= 0:
        _warnings.warn("Degrees of freedom <= 0 for slice", RuntimeWarning, stacklevel=2)
        fact = 0.0
    X = (X - avg[:, None]).astype(X.dtype)
    X_T = X.T if w is None else (X * w).T
    c = np.dot(X, _conjugate(X_T))
    return np.squeeze((c * np.divide(1, fact)).astype(c.dtype))


def corrcoef(x, y=None, rowvar=True, *, dtype=None):
    """The correlation coefficients of the variables in the rows of `x` (and of `y`): their covariances, scaled."""
    c = cov(x, y, rowvar, dtype=dtype)
    if c.ndim == 0:
        return c / c
    stddev = np.sqrt(c.reshape(-1)[::c.shape[0] + 1].real)
    c = c / stddev[:, None] / stddev[None, :]
    if _kind(c) == "c":
        return np.minimum(np.maximum(c.real, -1), 1) + np.minimum(np.maximum(c.imag, -1), 1) * 1j
    return np.minimum(np.maximum(c, -1), 1)


# ---------------------------------------------------------------- real and complex, finite and not

def angle(z, deg=False):
    """The angle of each complex number from the positive real axis, in radians or in degrees."""
    z = np.asarray(z)
    a = np.arctan2(z.imag, z.real) if _kind(z) == "c" else np.arctan2(0, z)
    return a * (180 / np.pi) if deg else a


def real(val):
    """The real part of `val`."""
    try:
        return val.real
    except AttributeError:
        return np.asarray(val).real


def imag(val):
    """The imaginary part of `val`."""
    try:
        return val.imag
    except AttributeError:
        return np.asarray(val).imag


def iscomplex(x):
    """Whether each element is a complex number with an imaginary part that is not zero."""
    x = np.asarray(x)
    if _kind(x) == "c":
        return x.imag != 0
    return np.zeros(x.shape, dtype=np.bool_)[()]


def isreal(x):
    """Whether each element has an imaginary part of zero."""
    return imag(x) == 0


def iscomplexobj(x):
    """Whether the numbers of `x` are of a complex type, whatever their values."""
    return _kind(x if hasattr(x, "dtype") else np.asarray(x)) == "c"


def isrealobj(x):
    """Whether the numbers of `x` are of a type that is not complex."""
    return not iscomplexobj(x)


def real_if_close(a, tol=100):
    """The real part of `a` when all its imaginary parts are within `tol` rounding steps of zero; else `a`."""
    a = np.asarray(a)
    if _kind(a) != "c":
        return a
    if tol > 1:
        tol = (2.0 ** -23 if a.dtype.itemsize == 8 else 2.0 ** -52) * tol
    return a.real if np.all(np.abs(a.imag) < tol) else a


def nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
    """`x` with NaN replaced by `nan` and the infinities by `posinf` and `neginf` (the largest finite numbers)."""
    x = np.array(x) if copy else np.asarray(x)
    if _kind(x) not in "fc":
        return x[()] if x.ndim == 0 else x
    largest = {2: 65504.0, 4: 3.4028234663852886e+38, 8: 1.7976931348623157e+308}[x.real.dtype.itemsize]
    posinf = largest if posinf is None else posinf
    neginf = -largest if neginf is None else neginf
    parts = [np.where(np.isnan(d), nan, np.where(d == np.inf, posinf, np.where(d == -np.inf, neginf, d)))
             for d in ((x.real, x.imag) if _kind(x) == "c" else (x,))]
    x[...] = (parts[0] + parts[1] * 1j if len(parts) == 2 else parts[0]).astype(x.dtype)
    return x[()] if x.ndim == 0 else x


def isposinf(x, out=None):
    """Whether each element is positive infinity."""
    x = np.asarray(x)
    if _kind(x) == "c":
        raise TypeError(f"This operation is not supported for {x.dtype} values because it would be ambiguous.")
    return _into(np.logical_and(np.isinf(x), x > 0), out)


def isneginf(x, out=None):
    """Whether each element is negative infinity."""
    x = np.asarray(x)
    if _kind(x) == "c":
        raise TypeError(f"This operation is not supported for {x.dtype} values because it would be ambiguous.")
    return _into(np.logical_and(np.isinf(x), x < 0), out)


def fix(x, out=None):
    """Each element rounded to the nearest whole number towards zero."""
    _warnings.warn("numpy.fix is deprecated. Use numpy.trunc instead, "
                   "which is faster and follows the Array API standard.", DeprecationWarning, stacklevel=2)
    return _into(np.trunc(x), out)


def isscalar(element):
    """Whether `element` is one number or one string, not an array or a sequence."""
    numpy_scalar = hasattr(element, "dtype") and not isinstance(element, np.ndarray) and getattr(element, "ndim", None) == 0
    return (numpy_scalar or type(element) in (int, float, complex, bool, bytes, str, memoryview)
            or isinstance(element, _numbers.Number))


def iterable(y):
    """Whether `y` can be looped over."""
    try:
        iter(y)
    except TypeError:
        return False
    return True


# ---------------------------------------------------------------- special functions and windows

def sinc(x):
    """sin(pi x) / (pi x) for each element, and 1 at zero."""
    x = np.pi * np.asarray(x)
    tiny = {2: 2.0 ** -10, 4: 2.0 ** -23, 8: 2.0 ** -52}[x.dtype.itemsize] if _kind(x) == "f" else 1e-20
    y = np.where(x != 0, x, tiny)
    return np.sin(y) / y


_I0_SMALL = [
    -4.41534164647933937950E-18, 3.33079451882223809783E-17, -2.43127984654795469359E-16,
    1.71539128555513303061E-15, -1.16853328779934516808E-14, 7.67618549860493561688E-14,
    -4.85644678311192946090E-13, 2.95505266312963983461E-12, -1.72682629144155570723E-11,
    9.67580903537323691224E-11, -5.18979560163526290666E-10, 2.65982372468238665035E-9,
    -1.30002500998624804212E-8, 6.04699502254191894932E-8, -2.67079385394061173391E-7,
    1.11738753912010371815E-6, -4.41673835845875056359E-6, 1.64484480707288970893E-5,
    -5.75419501008210370398E-5, 1.88502885095841655729E-4, -5.76375574538582365885E-4,
    1.63947561694133579842E-3, -4.32430999505057594430E-3, 1.05464603945949983183E-2,
    -2.37374148058994688156E-2, 4.93052842396707084878E-2, -9.49010970480476444210E-2,
    1.71620901522208775349E-1, -3.04682672343198398683E-1, 6.76795274409476084995E-1]
_I0_LARGE = [
    -7.23318048787475395456E-18, -4.83050448594418207126E-18, 4.46562142029675999901E-17,
    3.46122286769746109310E-17, -2.82762398051658348494E-16, -3.42548561967721913462E-16,
    1.77256013305652638360E-15, 3.81168066935262242075E-15, -9.55484669882830764870E-15,
    -4.15056934728722208663E-14, 1.54008621752140982691E-14, 3.85277838274214270114E-13,
    7.18012445138366623367E-13, -1.79417853150680611778E-12, -1.32158118404477131188E-11,
    -3.14991652796324136454E-11, 1.18891471078464383424E-11, 4.94060238822496958910E-10,
    3.39623202570838634515E-9, 2.26666899049817806459E-8, 2.04891858946906374183E-7,
    2.89137052083475648297E-6, 6.88975834691682398426E-5, 3.36911647825569408990E-3,
    8.04490411014108831608E-1]


def _chebyshev(x, coefficients):
    """Half the Chebyshev series with the given coefficients, evaluated at `x` by Clenshaw's recurrence."""
    b0, b1 = coefficients[0], 0.0
    for c in coefficients[1:]:
        b0, b1, b2 = x * b0 - b1 + c, b0, b1
    return 0.5 * (b0 - b2)


def i0(x):
    """The modified Bessel function of the first kind, order 0, of each element."""
    x = np.asarray(x)
    if _kind(x) == "c":
        raise TypeError("i0 not supported for complex values")
    if _kind(x) != "f":
        x = x.astype(np.float64)
    flat = np.abs(x).reshape(-1)
    small = flat <= 8.0
    large = np.logical_not(small)
    y = np.zeros(flat.shape, dtype=flat.dtype)
    y[small] = np.exp(flat[small]) * _chebyshev(flat[small] / 2.0 - 2, _I0_SMALL)
    y[large] = np.exp(flat[large]) * _chebyshev(32.0 / flat[large] - 2.0, _I0_LARGE) / np.sqrt(flat[large])
    return y.reshape(x.shape)


def _window(M, curve):
    """The window of M points whose values are curve(n, M) at n = 1 - M, 3 - M, ..., M - 1."""
    values = np.array([0.0, M])
    M = values[1]
    if M < 1:
        return np.array([], dtype=values.dtype)
    if M == 1:
        return np.ones(1, dtype=values.dtype)
    return curve(np.arange(1 - M, M, 2), M)


def blackman(M):
    """The Blackman window of M points."""
    return _window(M, lambda n, M: 0.42 + 0.5 * np.cos(np.pi * n / (M - 1)) + 0.08 * np.cos(2.0 * np.pi * n / (M - 1)))


def bartlett(M):
    """The Bartlett (triangle) window of M points."""
    return _window(M, lambda n, M: np.where(n <= 0, 1 + n / (M - 1), 1 - n / (M - 1)))


def hanning(M):
    """The Hann window of M points."""
    return _window(M, lambda n, M: 0.5 + 0.5 * np.cos(np.pi * n / (M - 1)))


def hamming(M):
    """The Hamming window of M points."""
    return _window(M, lambda n, M: 0.54 + 0.46 * np.cos(np.pi * n / (M - 1)))


def kaiser(M, beta):
    """The Kaiser window of M points with shape parameter `beta`."""
    values = np.array([0.0, M, beta])
    M, beta = values[1], values[2]
    if M == 1:
        return np.ones(1, dtype=values.dtype)
    n = np.arange(0, M)
    alpha = (M - 1) / 2.0
    return i0(beta * np.sqrt(1 - ((n - alpha) / alpha) ** 2.0)) / i0(beta)


def array_equiv(a1, a2):
    """Whether the two arrays broadcast against each other and every pair of elements is then equal."""
    a1, a2 = np.asarray(a1), np.asarray(a2)
    try:
        broadcast_shapes(a1.shape, a2.shape)
    except ValueError:
        return False
    return _b.bool(np.all(a1 == a2))


# ================================================================ element by element

# ---------------------------------------------------------------- element-wise functions
# NumPy has these as native loops. Here each is Python on the core: the same arithmetic
# on whole arrays where NumPy's loop is arithmetic, the bit patterns where it works on
# those, and Python's math module element by element where NumPy calls the C library.

_KIND_RANK = {"b": 0, "i": 1, "u": 1, "f": 2, "c": 3}
_UNSIGNED = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
_SIGNED = {2: np.int16, 4: np.int32, 8: np.int64}


def _unsupported(name):
    """The error for inputs whose dtypes the element-wise function `name` does not take."""
    return TypeError(f"ufunc '{name}' not supported for the input types, and the inputs could not be safely "
                     "coerced to any supported types according to the casting rule ''safe''")


def _operands(name, *xs):
    """The inputs as arrays, and the dtypes that decide the result's dtype.

    A plain Python int, float or complex only counts when its kind (whole, float,
    complex) is above that of every array, as in NumPy.
    """
    arrays = [np.asarray(x) for x in xs]
    if _b.any(a.dtype.kind not in _KIND_RANK for a in arrays):
        raise _unsupported(name)
    plain = [type(x) in (int, float, complex) for x in xs]
    top = _b.max([_KIND_RANK[a.dtype.kind] for a, p in zip(arrays, plain) if not p], default=-1)
    return arrays, [a.dtype for a, p in zip(arrays, plain) if not p or _KIND_RANK[a.dtype.kind] > top]


def _floats(name, *xs):
    """The inputs as arrays of the one float dtype that the float-only function `name` works in.

    Bools and 1-byte whole numbers count as float16, 2-byte ones as float32, wider ones as float64.
    """
    arrays, dtypes = _operands(name, *xs)
    if _b.any(t.kind == "c" for t in dtypes):
        raise _unsupported(name)
    small = {1: np.float16, 2: np.float32}
    dtype = np.result_type(*[t if t.kind == "f" else np.dtype(small.get(t.itemsize, np.float64)) for t in dtypes])
    return [a.astype(dtype) for a in arrays]


def _wholes(name, *xs):
    """The inputs as broadcast arrays of the whole-number dtype they share, bools counting as int8."""
    arrays, dtypes = _operands(name, *xs)
    dtype = np.result_type(*dtypes)
    if dtype.kind == "b":
        dtype = np.dtype(np.int8)
    if dtype.kind not in "iu":
        raise _unsupported(name)
    return broadcast_arrays(*[a.astype(dtype) for a in arrays])


def _working(dtype):
    """The dtype NumPy does a float dtype's arithmetic in: float16 is worked out as float32."""
    return np.dtype(np.float32) if dtype.itemsize == 2 else dtype


def _libm(fn, a):
    """The math-module function `fn` of each element of a float array, in the array's dtype."""
    return _map(fn, _working(a.dtype), a).astype(a.dtype)


def _bits(a):
    """The bit patterns of a float array, as signed whole numbers of the same width."""
    return np.frombuffer(a.tobytes(), dtype=_SIGNED[a.dtype.itemsize]).reshape(a.shape)


def _unbits(bits, dtype):
    """The array of `dtype` whose elements have the given bit patterns."""
    return np.frombuffer(bits.tobytes(), dtype=dtype).reshape(bits.shape).copy()


def signbit(x, /):
    """True where the sign bit is set: negative numbers, -0.0, and NaNs that carry the sign."""
    (a,), _ = _operands("signbit", x)
    if a.dtype.kind == "c":
        raise _unsupported("signbit")
    return ((a if a.dtype.kind in "biu" else _bits(a)) < 0)[()]


def copysign(x1, x2, /):
    """x1 with its sign replaced by the sign of x2, as floats."""
    a, b = broadcast_arrays(*_floats("copysign", x1, x2))
    whole = _SIGNED[a.dtype.itemsize]
    top = -1 << (8 * a.dtype.itemsize - 1)          # the sign bit alone
    sign, rest = np.array(top, dtype=whole), np.array(~top, dtype=whole)
    return _unbits(np.bitwise_or(np.bitwise_and(_bits(a), rest), np.bitwise_and(_bits(b), sign)), a.dtype)[()]


def heaviside(x1, x2, /):
    """The step function of x1: 0 below zero, 1 above, x2 at zero, NaN for NaN."""
    a, at_zero = _floats("heaviside", x1, x2)
    zero, one = np.zeros((), dtype=a.dtype), np.ones((), dtype=a.dtype)
    return np.where(a < 0, zero, np.where(a > 0, one, np.where(a == 0, at_zero, a)))[()]


def _times_ratio(name, x, top, bottom):
    """x * (top / bottom) as floats, the ratio rounded to x's float dtype first as in NumPy's loops."""
    (a,) = _floats(name, x)
    working = _working(a.dtype)
    ratio = np.array(top, dtype=working) / np.array(bottom, dtype=working)
    return (a.astype(working) * ratio).astype(a.dtype)[()]


def deg2rad(x, /):
    """Angles in degrees as radians."""
    return _times_ratio("deg2rad", x, _math.pi, 180.0)


def rad2deg(x, /):
    """Angles in radians as degrees."""
    return _times_ratio("rad2deg", x, 180.0, _math.pi)


radians = deg2rad
degrees = rad2deg


def _magnitudes(name, x1, x2):
    """|x1| and |x2| broadcast together as unsigned whole numbers, and the dtype the result has."""
    arrays, dtypes = _operands(name, x1, x2)
    dtype = np.result_type(*dtypes)
    if dtype.kind not in "iu":
        raise _unsupported(name)
    a, b = broadcast_arrays(*[np.abs(v.astype(dtype)).astype(_UNSIGNED[dtype.itemsize]) for v in arrays])
    return a, b, dtype


def _euclid(a, b):
    """The greatest common divisor of two unsigned arrays of one shape, element by element."""
    one = np.ones((), dtype=a.dtype)
    while np.any(b != 0):
        done = b == 0
        a, b = np.where(done, a, b), np.where(done, b, np.mod(a, np.maximum(b, one)))
    return a


def gcd(x1, x2, /):
    """The greatest common divisor of |x1| and |x2|, for whole numbers."""
    a, b, dtype = _magnitudes("gcd", x1, x2)
    return _euclid(a, b).astype(dtype)[()]


def lcm(x1, x2, /):
    """The lowest common multiple of |x1| and |x2|, for whole numbers."""
    a, b, dtype = _magnitudes("lcm", x1, x2)
    divisor = _euclid(a, b)
    multiple = np.floor_divide(a, np.maximum(divisor, np.ones((), dtype=a.dtype))) * b
    return np.where(divisor == 0, divisor, multiple).astype(dtype)[()]


def divmod(x1, x2, /):
    """The pair (x1 // x2, x1 % x2), element by element."""
    return np.floor_divide(x1, x2), np.mod(x1, x2)


def _c_fmod(x, y):
    """C's fmod(x, y): the remainder with the sign of x, NaN where Python's raises."""
    try:
        return _math.fmod(x, y)
    except ValueError:
        return _math.nan


def fmod(x1, x2, /):
    """The remainder of x1 / x2 that has the sign of x1 (C's fmod and %); 0 for whole numbers divided by 0."""
    arrays, dtypes = _operands("fmod", x1, x2)
    dtype = np.result_type(*dtypes)
    if dtype.kind == "c":
        raise _unsupported("fmod")
    if dtype.kind == "b":
        dtype = np.dtype(np.int8)
    a, b = [v.astype(dtype) for v in arrays]
    if dtype.kind == "f":
        return _map(_c_fmod, dtype, a, b)[()]
    rest = np.mod(a, b)                             # has the sign of b: move it over where the signs differ
    return np.where((rest != 0) & ((a < 0) != (b < 0)), rest - b, rest)[()]


def modf(x, /):
    """The pair (fractional part, whole part) of x, both floats with the sign of x."""
    (a,) = _floats("modf", x)
    whole = np.trunc(a)
    part = np.where(np.isinf(a), np.zeros((), dtype=a.dtype), a - whole)
    return copysign(part, a), whole[()]


def frexp(x, /):
    """The pair (mantissa, exponent) with x = mantissa * 2**exponent and 0.5 <= |mantissa| < 1; exponents are int32."""
    (a,) = _floats("frexp", x)
    return (_map(lambda v: _math.frexp(v)[0], a.dtype, a)[()],
            _map(lambda v: _math.frexp(v)[1], np.int32, a)[()])


def _c_ldexp(x, n):
    """C's ldexp(x, n): x * 2**n, infinite where Python's raises for a result too large."""
    try:
        return _math.ldexp(x, n)
    except OverflowError:
        return _math.copysign(_math.inf, x)


def ldexp(x1, x2, /):
    """x1 * 2**x2 as floats, for whole-number x2."""
    (a,) = _floats("ldexp", x1)
    n = np.asarray(x2)
    if n.dtype.kind not in "biu" or (n.dtype.kind, n.dtype.itemsize) == ("u", 8):
        raise _unsupported("ldexp")
    return _map(_c_ldexp, a.dtype, a, n)[()]


def _log_add(name, x1, x2, tie, exp, per_log):
    """The log of a sum of two exponentials: the larger input plus per_log * log(1 + exp(-|x1 - x2|)).

    `exp` and `per_log` set the base; `tie` is the log of 2 in it, added where the inputs are equal.
    """
    a, b = _floats(name, x1, x2)
    dtype, working = a.dtype, _working(a.dtype)
    a, b = a.astype(working), b.astype(working)
    diff = a - b
    result = np.where(a == b, a + np.array(tie, dtype=working),
                      np.where(diff > 0, a, b) + np.array(per_log, dtype=working) * np.log1p(exp(-np.abs(diff))))
    return result.astype(dtype)[()]


def logaddexp(x1, x2, /):
    """log(exp(x1) + exp(x2)), without overflow for inputs whose exponentials are out of range."""
    return _log_add("logaddexp", x1, x2, _math.log(2.0), np.exp, 1.0)


def logaddexp2(x1, x2, /):
    """log2(2**x1 + 2**x2), without overflow for inputs whose powers of two are out of range."""
    return _log_add("logaddexp2", x1, x2, 1.0, np.exp2, 1.4426950408889634)


def float_power(x1, x2, /):
    """x1 ** x2 worked out in float64 (complex128 for complex inputs), whatever the input dtypes."""
    arrays, dtypes = _operands("float_power", x1, x2)
    dtype = np.result_type(np.float64, *dtypes)
    return np.power(arrays[0].astype(dtype), arrays[1].astype(dtype))


def cbrt(x, /):
    """The cube root of x, negative for negative x."""
    (a,) = _floats("cbrt", x)
    return _libm(_math.cbrt, a)[()]


def _c_exp2(x):
    """C's exp2(x): 2**x, infinite where Python's raises for a result too large."""
    try:
        return _math.exp2(x)
    except OverflowError:
        return _math.inf


def exp2(x, /):
    """2 ** x as floats."""
    (a,) = _floats("exp2", x)
    return _libm(_c_exp2, a)[()]


def arcsinh(x, /):
    """The inverse hyperbolic sine of x."""
    (a,) = _floats("arcsinh", x)
    return _libm(_math.asinh, a)[()]


def _c_acosh(x):
    """C's acosh(x): NaN below 1, where Python's raises."""
    return _math.acosh(x) if x >= 1 else _math.nan


def arccosh(x, /):
    """The inverse hyperbolic cosine of x; NaN below 1."""
    (a,) = _floats("arccosh", x)
    return _libm(_c_acosh, a)[()]


def _c_atanh(x):
    """C's atanh(x): infinite at -1 and 1 and NaN outside them, where Python's raises."""
    if abs(x) == 1:
        return _math.copysign(_math.inf, x)
    return _math.atanh(x) if abs(x) < 1 else _math.nan


def arctanh(x, /):
    """The inverse hyperbolic tangent of x; infinite at -1 and 1, NaN outside them."""
    (a,) = _floats("arctanh", x)
    return _libm(_c_atanh, a)[()]


def _same_dtype(name, x1, x2):
    """Two inputs as arrays of the dtype NumPy promotes them to."""
    arrays, dtypes = _operands(name, x1, x2)
    dtype = np.result_type(*dtypes)
    return [a.astype(dtype) for a in arrays]


def fmax(x1, x2, /):
    """The larger of x1 and x2, element by element; where one is NaN, the other."""
    a, b = _same_dtype("fmax", x1, x2)
    return np.where((a >= b) | np.isnan(b), a, b)[()]


def fmin(x1, x2, /):
    """The smaller of x1 and x2, element by element; where one is NaN, the other."""
    a, b = _same_dtype("fmin", x1, x2)
    return np.where((a <= b) | np.isnan(b), a, b)[()]


def nextafter(x1, x2, /):
    """The float next to x1 in the direction of x2 (x2 itself where they are equal)."""
    a, b = broadcast_arrays(*_floats("nextafter", x1, x2))
    bits = _bits(a)
    away = (a < b) == (a > 0)                       # a step away from zero raises the bit pattern by one
    stepped = _unbits(bits + np.where(away, 1, -1).astype(bits.dtype), a.dtype)
    smallest = copysign(_unbits(np.ones(a.shape, dtype=bits.dtype), a.dtype), b)
    return np.where(np.isnan(a) | np.isnan(b), a + b,
                    np.where(a == b, b, np.where(a == 0, smallest, stepped)))[()]


def spacing(x, /):
    """The distance from x to the next float away from zero, with the sign of x; NaN for infinities."""
    (a,) = _floats("spacing", x)
    inf, nan = np.array(_math.inf, dtype=a.dtype), np.array(_math.nan, dtype=a.dtype)
    if a.dtype.itemsize == 2:                       # NumPy measures float16 towards +inf whatever the sign
        return np.where(np.isinf(a), nan, nextafter(a, inf) - a)[()]
    gap = nextafter(a, copysign(inf, a)) - a
    return np.where(a == 0, np.abs(gap), gap)[()]


def bitwise_count(x, /):
    """How many bits are set in |x|, for whole numbers and bools, as uint8."""
    (a,), _ = _operands("bitwise_count", x)
    if a.dtype.kind not in "biu":
        raise _unsupported("bitwise_count")
    if a.dtype.kind == "b":
        return a.astype(np.uint8)[()]
    rest = np.abs(a).astype(_UNSIGNED[a.dtype.itemsize])
    count = np.zeros(a.shape, dtype=np.uint8)
    while np.any(rest != 0):
        count = count + np.mod(rest, 2).astype(np.uint8)
        rest = np.floor_divide(rest, 2)
    return count[()]


def left_shift(x1, x2, /):
    """x1 with its bits moved x2 places up, for whole numbers; 0 for a shift outside the dtype's width."""
    a, n = _wholes("left_shift", x1, x2)
    zero, two = np.zeros((), dtype=a.dtype), np.array(2, dtype=a.dtype)
    far = (n < 0) | (n >= 8 * a.dtype.itemsize)
    return np.where(far, zero, a * np.power(two, np.where(far, zero, n)))[()]


def right_shift(x1, x2, /):
    """x1 with its bits moved x2 places down, for whole numbers, the sign kept; 0 or -1 for a shift outside the width."""
    a, n = _wholes("right_shift", x1, x2)
    zero, two = np.zeros((), dtype=a.dtype), np.array(2, dtype=a.dtype)
    limit = 8 * a.dtype.itemsize - (a.dtype.kind == "i")       # 2**limit is the first power outside the dtype
    far = (n < 0) | (n >= limit)
    return np.where(far, np.minimum(np.sign(a), zero), np.floor_divide(a, np.power(two, np.where(far, zero, n))))[()]


def invert(x, /):
    """x with every bit flipped, for whole numbers; the logical not of bools."""
    (a,), _ = _operands("invert", x)
    if a.dtype.kind == "b":
        return np.logical_not(a)[()]
    if a.dtype.kind not in "iu":
        raise _unsupported("invert")
    ones = -1 if a.dtype.kind == "i" else 2 ** (8 * a.dtype.itemsize) - 1
    return np.bitwise_xor(a, np.array(ones, dtype=a.dtype))[()]


def conj(x, /):
    """The complex conjugate of x: a copy for real numbers, int8 for bools."""
    (a,), _ = _operands("conjugate", x)
    if a.dtype.kind == "b":
        return a.astype(np.int8)[()]
    if a.dtype.kind != "c":
        return a.copy()[()]
    half = np.float32 if a.dtype.itemsize == 8 else np.float64
    parts = np.frombuffer(a.tobytes(), dtype=half).reshape(a.shape + (2,))      # (real, imaginary) pairs
    flipped = parts * np.array([1, -1], dtype=half)
    return np.frombuffer(flipped.tobytes(), dtype=a.dtype).reshape(a.shape).copy()[()]


conjugate = conj
bitwise_not = bitwise_invert = invert
bitwise_left_shift = left_shift
bitwise_right_shift = right_shift
pow = np.power
acos, asin, atan, atan2 = np.arccos, np.arcsin, np.arctan, np.arctan2
acosh, asinh, atanh = arccosh, arcsinh, arctanh


# ---------------------------------------------------------------- limits of the number types

class finfo:
    """The limits of a float dtype: eps, max, min, tiny and the rest, as numbers of that dtype.

    Takes a float or complex dtype, type or number; complex ones give their float parts' limits.
    """

    _made = {}                                      # dtype name -> its finfo, so asking twice gives the same object
    _layouts = {2: (10, -14, 16, 3, "%12.5e"), 4: (23, -126, 128, 6, "%15.7e"), 8: (52, -1022, 1024, 15, "%24.16e")}

    def __new__(cls, dtype):
        if dtype is None:
            raise TypeError("dtype must not be None")
        try:
            dtype = np.dtype(dtype)
        except TypeError:
            dtype = np.dtype(type(dtype))
        if dtype.kind == "c":
            dtype = np.dtype({8: np.float32, 16: np.float64}[dtype.itemsize])
        if dtype.kind != "f" or dtype.itemsize not in cls._layouts:
            raise ValueError(f"data type {dtype!r} not compatible with finfo")
        self = cls._made.get(dtype.name)
        if self is None:
            self = cls._made[dtype.name] = object.__new__(cls)
            self._fill(dtype)
        return self

    def _fill(self, dtype):
        """Work out every limit of `dtype` from how many mantissa bits it has and its exponent range."""
        nmant, minexp, maxexp, precision, self._format = self._layouts[dtype.itemsize]

        def number(value):
            return np.array(value, dtype=dtype)[()]

        self.dtype, self.bits = dtype, 8 * dtype.itemsize
        self.nmant, self.minexp, self.maxexp, self.precision = nmant, minexp, maxexp, precision
        self.eps, self.epsneg = number(2.0 ** -nmant), number(2.0 ** (-nmant - 1))
        self.max = number((2.0 - 2.0 ** -nmant) * 2.0 ** (maxexp - 1))
        self.min = -self.max
        self.tiny = self.smallest_normal = number(2.0 ** minexp)
        self.smallest_subnormal = number(2.0 ** (minexp - nmant))
        self.resolution = np.power(np.array(10, dtype=dtype), -precision)[()]
        self.machep, self.negep = -nmant, -nmant - 1
        self.nexp = _math.ceil(_math.log2(maxexp - minexp + 2))
        self.iexp = _math.ceil(_math.log2(maxexp - minexp))

    def __str__(self):
        line = "-" * 63                             # !s: the numbers as their own dtype prints them
        return (f"Machine parameters for {self.dtype}\n{line}\n"
                f"precision = {self.precision}   resolution = {self.resolution!s}\n"
                f"machep = {self.machep}   eps =        {self.eps!s}\n"
                f"negep =  {self.negep}   epsneg =     {self.epsneg!s}\n"
                f"minexp = {self.minexp}   tiny =       {self.tiny!s}\n"
                f"maxexp = {self.maxexp}   max =        {self.max!s}\n"
                f"nexp =   {self.nexp}   min =        -max\n"
                f"smallest_normal = {self.smallest_normal!s}   smallest_subnormal = {self.smallest_subnormal!s}\n{line}\n")

    def __repr__(self):
        low, high = (self._format % self.min).strip(), (self._format % self.max).strip()
        return f"finfo(resolution={self.resolution!s}, min={low}, max={high}, dtype={self.dtype})"


class iinfo:
    """The limits of a whole-number dtype: min and max as Python ints, and bits. Takes a dtype, type or number."""

    def __init__(self, int_type):
        try:
            self.dtype = np.dtype(int_type)
        except TypeError:
            self.dtype = np.dtype(type(int_type))
        self.kind, self.bits = self.dtype.kind, 8 * self.dtype.itemsize
        self.key = f"{self.kind}{self.bits}"
        if self.kind not in "iu":
            raise ValueError(f"Invalid integer data type {self.kind!r}.")

    @property
    def min(self):
        return 0 if self.kind == "u" else -(1 << (self.bits - 1))

    @property
    def max(self):
        return (1 << (self.bits - (self.kind == "i"))) - 1

    def __str__(self):
        line = "-" * 63
        return f"Machine parameters for {self.dtype}\n{line}\nmin = {self.min}\nmax = {self.max}\n{line}\n"

    def __repr__(self):
        return f"iinfo(min={self.min}, max={self.max}, dtype={self.dtype})"


# ---------------------------------------------------------------- whole numbers as strings

def base_repr(number, base=2, padding=0):
    """`number` written in a base from 2 to 36, as a string, after `padding` zeros."""
    if base > 36:
        raise ValueError("Bases greater than 36 not handled in base_repr.")
    if base < 2:
        raise ValueError("Bases less than 2 not handled in base_repr.")
    rest, digits = abs(int(number)), ""
    while rest:
        rest, digit = _b.divmod(rest, base)
        digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[digit] + digits
    return ("-" if number < 0 else "") + "0" * padding + digits or "0"


def binary_repr(num, width=None):
    """`num` in binary, as a string; with a `width`, padded to it and negative numbers in two's complement."""
    num = _operator.index(num)
    if num < 0 and width is None:
        return f"-{-num:b}"
    if num < 0:
        digits = f"{(2 << (-num - 1).bit_length()) + num:b}"       # the fewest bits that hold num's two's complement
    else:
        digits = f"{num:b}"
    if width is None:
        return digits
    if width < len(digits) and num != 0:
        raise ValueError(f"Insufficient bit width={width} provided for binwidth={len(digits)}")
    return ("1" if num < 0 else "0") * (width - len(digits)) + digits


# ================================================================ statistics

# ---------------------------------------------------------------- statistics: helpers for reductions

def _scalar(x):
    """A 0-d array as a scalar; anything else as it is."""
    return x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x


def _cast(x, dtype):
    """`x` as `dtype`: an array stays an array, a single number stays a scalar."""
    y = np.asarray(x).astype(dtype)
    return y if isinstance(x, np.ndarray) else y[()]


def _over(total, count):
    """total / count in the dtype of `total`, as NumPy's means do it; a scalar stays a scalar."""
    if not isinstance(total, (np.ndarray, np.generic)):
        return total / (count[()] if isinstance(count, np.ndarray) else count)
    return _cast(np.divide(total, count), np.asarray(total).dtype)


def _put_where(mask, value, result):
    """`result` with `value` wherever `mask` holds; a scalar stays a scalar."""
    filled = np.where(mask, np.array(value, dtype=np.asarray(result).dtype), result)
    return filled if isinstance(result, np.ndarray) else filled[()]


def _without_nan(a, fill):
    """(`a` as an array with `fill` in place of each NaN, where the NaNs were); no mask when `a` cannot hold NaN."""
    a = np.asarray(a)
    if _kind(a) == "O":
        mask = np.array([bool(x != x) for x in a.reshape(-1)], dtype=bool).reshape(a.shape)
        out = a.copy()
        out[mask] = fill
        return out, mask
    if _kind(a) not in "fc":
        return a, None
    mask = np.isnan(a)
    return np.where(mask, np.array(fill, dtype=a.dtype), a), mask


def _said(**options):
    """The options that were given."""
    return {name: value for name, value in options.items() if value is not _NoValue}


def _reduced_last(a, axis):
    """(`a` with the axes to reduce merged into its last axis, the shape a reduction that keeps dimensions has)."""
    axes = _axes(axis, a.ndim)
    kept = [ax for ax in range(a.ndim) if ax not in axes]
    merged = np.transpose(a, kept + list(axes))
    merged = merged.reshape([a.shape[ax] for ax in kept] + [_math.prod(a.shape[ax] for ax in axes)])
    return merged, tuple(1 if ax in axes else n for ax, n in enumerate(a.shape))


def _fold(fn, a, unit, axis, dtype, keepdims, initial, where):
    """np.sum or np.prod (`fn`, whose identity is `unit`) of `a`, with NumPy's dtype, initial and where arguments."""
    keepdims = keepdims is not _NoValue and bool(keepdims)
    if where is not _NoValue:
        a = np.where(where, a, np.array(unit, dtype=a.dtype))
    if dtype is not None:
        a = a.astype(dtype)
    if initial is _NoValue:
        result = fn(a, axis=axis, keepdims=keepdims)
    else:
        result = _from_initial(fn, a, axis, initial, keepdims)
    return result if dtype is None else _cast(result, dtype)


def _from_initial(fn, a, axis, initial, keepdims):
    """np.sum, np.prod, np.min or np.max (`fn`) of `a` over the axes, started from `initial` the way NumPy starts it."""
    axes = sorted(_axes(axis, a.ndim))
    # NumPy adds up the trailing reduced axes of each slice first, then adds those sums onto `initial` one at a time;
    # the other reductions take every element in turn
    last_kept = _b.max([ax for ax in range(a.ndim) if ax not in axes and a.shape[ax] > 1], default=-1)
    inner = tuple(ax for ax in axes if ax > last_kept) if fn is np.sum else ()
    outer = [ax for ax in axes if ax not in inner]
    shape = [(1 if ax in axes else n) for ax, n in enumerate(a.shape) if keepdims or ax not in axes]
    if inner:
        a = np.sum(a, axis=inner, keepdims=True)
    rest = [ax for ax in range(a.ndim) if ax not in outer]
    a = np.transpose(a, outer + rest).reshape([_math.prod(a.shape[ax] for ax in outer)] + [a.shape[ax] for ax in rest])
    first = np.full((1,) + a.shape[1:], initial, dtype=a.dtype)
    result = np.asarray(fn(np.concatenate([first, a]), axis=0)).reshape(shape)
    return result if keepdims else _scalar(result)


def _count(counted, axis, keepdims, where):
    """How many True elements of `counted` each reduced slice has, leaving out those where `where` is False."""
    return _fold(np.sum, counted, False, axis, np.intp, keepdims, _NoValue, where)


def _mean(arr, axis, dtype, keepdims, where):
    """np.mean of whole numbers or booleans, with NumPy's dtype and where arguments."""
    dtype = np.dtype(np.float64 if dtype is None else dtype)
    cnt = _count(np.ones(arr.shape, dtype=np.bool_), axis, keepdims, where)
    if np.any(cnt == 0):
        _warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=3)
    return _over(_fold(np.sum, arr, 0, axis, dtype, keepdims, _NoValue, where), cnt)


def _var(arr, axis=None, dtype=None, ddof=0, keepdims=False, where=_NoValue, mean=_NoValue):
    """np.var of an array without NaN, with NumPy's dtype, ddof, where and mean arguments."""
    cnt = _count(np.ones(arr.shape, dtype=np.bool_), axis, True, where)
    if np.any(ddof >= cnt):
        _warnings.warn("Degrees of freedom <= 0 for slice", RuntimeWarning, stacklevel=3)
    if dtype is None and _kind(arr) in "biu":
        dtype = np.float64
    avg = _over(_fold(np.sum, arr, 0, axis, dtype, True, _NoValue, where), cnt) if mean is _NoValue else mean
    deviation = arr - avg
    total = _fold(np.sum, deviation * deviation, 0, axis, dtype, keepdims, _NoValue, where)
    if keepdims is _NoValue or not keepdims:
        cnt = np.squeeze(cnt, axis=axis)
    return _over(total, np.maximum(cnt - ddof, 0))


def _extreme(fn, a, worst, axis, out, keepdims, initial, where):
    """np.min or np.max (`fn`) of `a` skipping NaN; `worst` is the value that never wins."""
    a = np.asarray(a)
    keepdims = keepdims is not _NoValue and bool(keepdims)
    if _kind(a) == "O":
        filled, gone = _without_nan(a, worst)
        result = fn(filled, axis=axis, keepdims=keepdims, **_said(initial=initial, where=where))
        if np.any(np.all(gone, axis=axis)):
            _warnings.warn("All-NaN axis encountered", RuntimeWarning, stacklevel=3)
            result = _put_where(np.all(gone, axis=axis, keepdims=keepdims), np.nan, result) if isinstance(result, np.ndarray) else _math.nan
        return _into(result, out)
    floating = _kind(a) in "fc"
    counted = np.logical_not(np.isnan(a)) if floating else None
    if where is not _NoValue:
        if initial is _NoValue:
            raise ValueError("the reduction has no identity, so to use a where mask one has to specify 'initial'")
        counted = np.asarray(where) if counted is None else np.logical_and(counted, where)
    if counted is not None:
        a = np.where(counted, a, np.array(worst if floating else initial, dtype=a.dtype))
    may_be_left_empty = floating and (initial is _NoValue or initial != initial)
    if initial is _NoValue:
        result = fn(a, axis=axis, keepdims=keepdims)
    else:                               # a NaN to start from is skipped like any other
        result = _from_initial(fn, a, axis, worst if may_be_left_empty else initial, keepdims)
    if may_be_left_empty:
        result = _put_where(np.logical_not(np.any(counted, axis=axis, keepdims=keepdims)), np.nan, result)
    if floating and np.any(np.isnan(result)):
        _warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=3)
    return _into(result, out)


def _arg_extreme(fn, a, worst, axis, out, keepdims):
    """np.argmin or np.argmax (`fn`) of `a` with every NaN counted as `worst`, the value that never wins."""
    a, mask = _without_nan(a, worst)
    if mask is not None and mask.size and np.any(np.all(mask, axis=axis)):
        raise ValueError("All-NaN slice encountered")
    return _into(fn(a, axis=axis, keepdims=keepdims is not _NoValue and bool(keepdims)), out)


def _inexact_only(dtype, out):
    """Refuse a dtype or an out array of whole numbers for the mean or variance of floating-point data."""
    if dtype is not None and _kind(np.dtype(dtype)) not in "fc":
        raise TypeError("If a is inexact, then dtype must be inexact")
    if out is not None and _kind(out) not in "fc":
        raise TypeError("If a is inexact, then out must be inexact")


# ---------------------------------------------------------------- statistics: reductions that skip NaN

def nanmin(a, axis=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The smallest element along the axis, skipping NaN; NaN where a slice has nothing else."""
    return _extreme(np.min, a, np.inf, axis, out, keepdims, initial, where)


def nanmax(a, axis=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The largest element along the axis, skipping NaN; NaN where a slice has nothing else."""
    return _extreme(np.max, a, -np.inf, axis, out, keepdims, initial, where)


def nanargmin(a, axis=None, out=None, *, keepdims=_NoValue):
    """The position of the smallest element along the axis, skipping NaN."""
    return _arg_extreme(np.argmin, a, np.inf, axis, out, keepdims)


def nanargmax(a, axis=None, out=None, *, keepdims=_NoValue):
    """The position of the largest element along the axis, skipping NaN."""
    return _arg_extreme(np.argmax, a, -np.inf, axis, out, keepdims)


def nansum(a, axis=None, dtype=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The sum of the elements along the axis, counting NaN as zero."""
    a, _ = _without_nan(a, 0)
    return _into(_fold(np.sum, a, 0, axis, dtype, keepdims, initial, where), out)


def nanprod(a, axis=None, dtype=None, out=None, keepdims=_NoValue, initial=_NoValue, where=_NoValue):
    """The product of the elements along the axis, counting NaN as one."""
    a, _ = _without_nan(a, 1)
    return _into(_fold(np.prod, a, 1, axis, dtype, keepdims, initial, where), out)


def _running(fn, a, fill, axis, dtype, out):
    """np.cumsum or np.cumprod (`fn`) of `a` with every NaN counted as `fill`."""
    a, _ = _without_nan(a, fill)
    if dtype is None:
        return _into(fn(a, axis=axis), out)
    return _into(fn(a.astype(dtype), axis=axis).astype(dtype), out)


def nancumsum(a, axis=None, dtype=None, out=None):
    """The running sum of the elements along the axis, counting NaN as zero."""
    return _running(np.cumsum, a, 0, axis, dtype, out)


def nancumprod(a, axis=None, dtype=None, out=None):
    """The running product of the elements along the axis, counting NaN as one."""
    return _running(np.cumprod, a, 1, axis, dtype, out)


def nanmean(a, axis=None, dtype=None, out=None, keepdims=_NoValue, *, where=_NoValue):
    """The mean of the elements along the axis, skipping NaN; NaN where a slice has nothing else."""
    arr, mask = _without_nan(a, 0)
    if mask is None:
        return np.mean(arr, axis=axis, dtype=dtype, out=out, **_said(keepdims=keepdims, where=where))
    _inexact_only(dtype, out)
    cnt = _count(np.logical_not(mask), axis, keepdims, where)
    avg = _over(_fold(np.sum, arr, 0, axis, dtype, keepdims, _NoValue, where), cnt)
    if np.any(cnt == 0):
        _warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=2)
    return _into(avg, out)


def nanvar(a, axis=None, dtype=None, out=None, ddof=0, keepdims=_NoValue, *, where=_NoValue, mean=_NoValue,
           correction=_NoValue):
    """The variance of the elements along the axis, skipping NaN; NaN where too few elements are left."""
    arr, mask = _without_nan(a, 0)
    if correction is not _NoValue:
        if ddof != 0:
            raise ValueError("ddof and correction can't be provided simultaneously.")
        ddof = correction
    if mask is None:
        return np.var(arr, axis=axis, dtype=dtype, out=out, ddof=ddof, **_said(keepdims=keepdims, where=where, mean=mean))
    _inexact_only(dtype, out)
    cnt = _count(np.logical_not(mask), axis, True, where)
    avg = _over(_fold(np.sum, arr, 0, axis, dtype, True, _NoValue, where), cnt) if mean is _NoValue else mean
    deviation = np.where(mask, 0, (arr - avg).astype(arr.dtype))
    if _kind(arr) == "c":
        squares = deviation.real * deviation.real + deviation.imag * deviation.imag
    else:
        squares = deviation * deviation
    total = _fold(np.sum, squares, 0, axis, dtype, keepdims, _NoValue, where)
    if keepdims is _NoValue or not keepdims:
        cnt = np.squeeze(cnt, axis=axis)
    freedom = cnt - ddof
    var = _over(total, freedom)
    if np.any(freedom <= 0):
        _warnings.warn("Degrees of freedom <= 0 for slice.", RuntimeWarning, stacklevel=2)
        var = _put_where(freedom <= 0, np.nan, var)
    return _into(var, out)


def nanstd(a, axis=None, dtype=None, out=None, ddof=0, keepdims=_NoValue, *, where=_NoValue, mean=_NoValue,
           correction=_NoValue):
    """The standard deviation of the elements along the axis, skipping NaN."""
    var = nanvar(a, axis=axis, dtype=dtype, out=out, ddof=ddof, keepdims=keepdims, where=where, mean=mean,
                 correction=correction)
    return _into(np.sqrt(var), out)


def nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=_NoValue):
    """The median of the elements along the axis, skipping NaN; NaN where a slice has nothing else."""
    a = np.asanyarray(a)
    if a.size == 0:
        return nanmean(a, axis, out=out, keepdims=keepdims)
    if _kind(a) in "biu":
        return np.median(a, axis=axis, out=out, keepdims=keepdims is not _NoValue and keepdims)
    return np._over_axes(a, _nanmedian, axis, out, keepdims is not _NoValue and keepdims)


def _nanmedian(a, axis, out):
    """nanmedian over one axis, or the whole."""
    if _kind(a) not in "fc":
        rows = a.reshape(1, -1) if axis is None else np.moveaxis(np.asarray(a), axis, -1)
        found = [_median_of(row) for row in rows.reshape(-1, rows.shape[-1])]
        made = found[0] if axis is None or rows.ndim == 1 else np.array(found, dtype=object if _kind(a) == "O" else a.dtype).reshape(rows.shape[:-1])
        return _into(made, out)
    rows = np.asarray(a).reshape(-1) if axis is None else np.moveaxis(np.asarray(a), axis, -1)
    ordered = np.sort(rows, axis=-1)                    # NaN sorts to the end
    n = np.sum(np.logical_not(np.isnan(ordered)), axis=-1, keepdims=True)
    low = take_along_axis(ordered, np.maximum(n - 1, 0) // 2, axis=-1)
    high = take_along_axis(ordered, n // 2, axis=-1)
    middle = (low + high) / 2
    if rows.ndim == 1 or rows.shape[-1] >= 600:         # there NumPy takes an odd slice's middle element as it is
        middle = np.where(n % 2 == 1, low, middle)
    for _ in range(int(np.sum(n == 0))):
        _warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=4)
    return _into(_scalar(middle[..., 0]), out)


def _median_of(row):
    """The median of what is a number, or a time, in a row."""
    gone = np.array([bool(x != x) for x in row], dtype=bool)
    if gone.all():
        _warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=5)
        return row[-1]
    return np.median(row[~gone])


# ---------------------------------------------------------------- statistics: quantiles

def _step_index(index, steps_back):
    """For the quantile methods that pick one sample: the one after `index`, or before it where `steps_back` says."""
    before = np.floor(index)
    picked = np.where(steps_back(index - before, index), before, before + 1).astype(np.intp)
    return np.maximum(picked, 0)


def _plotting_index(n, q, alpha, beta):
    """Where in n sorted samples the quantile q is for the plotting-position constants alpha and beta."""
    return n * q + (alpha + q * (1 - alpha - beta)) - 1


def _fraction(gamma, index):
    """The interpolation weight of most quantile methods: the fractional part of the index, unchanged."""
    return gamma


# method -> (where in n sorted samples the quantile q is, how the fractional part becomes the interpolation weight)
_QUANTILE_METHODS = {
    "inverted_cdf": (lambda n, q: _step_index(n * q - 1, lambda gamma, index: gamma == 0), None),
    "averaged_inverted_cdf": (lambda n, q: n * q - 1, lambda gamma, index: np.where(gamma == 0, 0.5, 1.0)),
    "closest_observation": (lambda n, q: _step_index(
        n * q - 1 - 0.5, lambda gamma, index: (gamma == 0) & (np.floor(index) % 2 == 1)), None),
    "interpolated_inverted_cdf": (lambda n, q: _plotting_index(n, q, 0, 1), _fraction),
    "hazen": (lambda n, q: _plotting_index(n, q, 0.5, 0.5), _fraction),
    "weibull": (lambda n, q: _plotting_index(n, q, 0, 0), _fraction),
    "linear": (lambda n, q: (n - 1) * q, _fraction),
    "median_unbiased": (lambda n, q: _plotting_index(n, q, 1 / 3.0, 1 / 3.0), _fraction),
    "normal_unbiased": (lambda n, q: _plotting_index(n, q, 3 / 8.0, 3 / 8.0), _fraction),
    "lower": (lambda n, q: np.floor((n - 1) * q).astype(np.intp), None),
    "higher": (lambda n, q: np.ceil((n - 1) * q).astype(np.intp), None),
    "midpoint": (lambda n, q: 0.5 * (np.floor((n - 1) * q) + np.ceil((n - 1) * q)),
                 lambda gamma, index: np.where(index % 1 == 0, 0.0, 0.5)),
    "nearest": (lambda n, q: np.rint((n - 1) * q).astype(np.intp), None),
}


def _quantile(arr, q, method, weights, weak_q):
    """The quantiles of `arr` along its first axis at the fractions `q`, whose axes come first in the result."""
    n = arr.shape[0]
    if weights is not None:
        arr, result = _weighted_quantile(arr, q, weights)
    elif method not in _QUANTILE_METHODS:
        raise ValueError(f"{method!r} is not a valid method. Use one of: {_QUANTILE_METHODS.keys()}")
    else:
        find_index, fix_gamma = _QUANTILE_METHODS[method]
        arr = np.sort(arr, axis=0)                      # NaN sorts to the end
        index = np.asarray(find_index(n, q))
        if fix_gamma is None or (method == "linear" and _kind(index) in "iu"):
            result = np.take(arr, index, axis=0)
        else:
            # the samples on both sides of the index: the last one (-1) at or past the end, the first one before the start
            before = np.where(index >= n - 1, -1, np.floor(index))
            after = np.where(index >= n - 1, -1, np.floor(index) + 1)
            before = np.where(index < 0, 0, before).astype(np.intp)
            after = np.where(index < 0, 0, after).astype(np.intp)
            low = np.take(arr, np.where(before < 0, n - 1, before), axis=0)
            high = np.take(arr, np.where(after < 0, n - 1, after), axis=0)
            gamma = np.asarray(fix_gamma(np.asarray(index - before), index)).astype(index.dtype)
            gamma = float(gamma.item()) if weak_q else gamma.reshape(index.shape + (1,) * (arr.ndim - 1))
            step = high - low
            result = low + step * gamma
            from_high = np.asarray(high - step * (1 - gamma)).astype(np.asarray(result).dtype)
            result = _scalar(np.where(gamma >= 0.5, from_high, result))
    if _kind(arr) in "fc":
        last = arr[-1]
        if np.any(np.isnan(last)):                      # a slice with a NaN has NaN for every quantile
            result = last if np.asarray(result).ndim == 0 else np.where(
                np.isnan(last), np.asarray(last).astype(result.dtype), result)
    return result


def _weighted_quantile(arr, q, weights):
    """(`arr` sorted along its first axis, its inverted-CDF quantiles at `q` with each sample counted by its weight)."""
    n = arr.shape[0]
    order = np.argsort(arr, axis=0)
    arr = take_along_axis(arr, order, axis=0)
    if weights.shape == arr.shape:
        weights = take_along_axis(weights, order, axis=0)
    else:
        weights = np.take(weights.reshape(-1), order)
    cdf = np.cumsum(weights.astype(np.float64), axis=0)
    cdf = cdf / cdf[-1]
    if np.any(np.isnan(cdf[-1])):
        raise ValueError("Weights included NaN, inf or were all zero.")
    if _kind(q) == "f":
        cdf = cdf.astype(q.dtype)
    if np.any(cdf[0] == 0):                             # leading samples of weight zero must not be picked
        cdf = np.where(cdf == 0, -1, cdf)
    samples, cdf = arr.reshape(n, -1), cdf.reshape(n, -1)
    picked = [np.asarray(np.take(samples[:, k], np.minimum(np.searchsorted(cdf[:, k], q, side="left"), n - 1)))
              for k in range(samples.shape[1])]
    return arr, np.stack(picked, axis=-1).reshape(q.shape + arr.shape[1:])


def _nan_quantile(rows, q, method, weights, weak_q):
    """The quantiles at `q` of each last-axis slice of `rows` without its NaNs; q's axes come first in the result."""
    flat = rows.reshape(-1, rows.shape[-1])
    if weights is not None:
        weights = broadcast_to(weights, rows.shape).reshape(flat.shape)
    results = []
    for k in range(flat.shape[0]):
        samples, w = flat[k], None if weights is None else weights[k]
        if _kind(samples) in "fc":
            keep = np.logical_not(np.isnan(samples))
            samples, w = samples[keep], None if w is None else w[keep]
        if samples.size == 0:
            _warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=4)
            samples, w = np.full(1, np.nan, dtype=rows.dtype), None
        results.append(_quantile(samples, q, method, w, weak_q))
    if rows.ndim == 1:
        return results[0]
    # as in NumPy, the first slice's result decides the dtype
    result = np.stack([np.asarray(r) for r in results]).astype(np.asarray(results[0]).dtype)
    result = result.reshape(rows.shape[:-1] + q.shape)
    return np.moveaxis(result, [rows.ndim - 1 + i for i in range(q.ndim)], list(range(q.ndim)))


def _quantile_weights(a, weights, axis):
    """The weights as an array that lines up with `a`: of its shape, or of the reduced axes with 1 elsewhere."""
    weights = np.asarray(weights)
    if weights.shape != a.shape:
        if axis is None:
            raise TypeError("Axis must be specified when shapes of a and weights differ.")
        axes = _axes(axis, a.ndim)
        if weights.shape != tuple(a.shape[ax] for ax in axes):
            raise ValueError("Shape of weights must be consistent with shape of a along specified axis.")
        weights = np.transpose(weights, sorted(range(len(axes)), key=axes.__getitem__))
        weights = weights.reshape(tuple(n if ax in axes else 1 for ax, n in enumerate(a.shape)))
    if np.any(weights < 0):
        raise ValueError("Weights must be non-negative.")
    return weights


def _quantiles(a, q, weak_q, out_of_range, axis, out, method, keepdims, weights, skip_nan):
    """What percentile, quantile and their NaN-skipping forms share: the checks, the axes, keepdims and out."""
    a = np.asarray(a)
    if _kind(a) == "c":
        raise TypeError("a must be an array of real numbers")
    if q.size and not np.all((q >= 0) & (q <= 1)):
        raise ValueError(out_of_range)
    if weights is not None:
        if method != "inverted_cdf":
            raise ValueError(f"Only method 'inverted_cdf' supports weights. Got: {method}.")
        weights = _quantile_weights(a, weights, axis)
    if skip_nan and a.size == 0:
        return nanmean(a, axis, out=out, keepdims=keepdims)
    if q.ndim > 2:
        raise ValueError("q must be a scalar or 1d")
    rows, kept_shape = _reduced_last(a, axis)
    if weights is not None:
        weights = _reduced_last(weights, axis)[0]
    if skip_nan:
        result = _nan_quantile(rows, q, method, weights, weak_q)
    else:
        result = _quantile(np.moveaxis(rows, -1, 0), q, method,
                           None if weights is None else np.moveaxis(weights, -1, 0), weak_q)
    if keepdims is not _NoValue and keepdims:
        result = np.asarray(result).reshape(q.shape + kept_shape)
    return _into(result, out)


def percentile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *, weights=None):
    """The q-th percentiles (q from 0 to 100) of the data along the axis; q's axes come first in the result."""
    return _quantiles(a, np.asarray(np.asarray(q) / 100), type(q) in (int, float),
                      "Percentiles must be in the range [0, 100]", axis, out, method, keepdims, weights, False)


def quantile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *, weights=None):
    """The q-th quantiles (q from 0 to 1) of the data along the axis; q's axes come first in the result."""
    return _quantiles(a, np.asarray(q), type(q) in (int, float),
                      "Quantiles must be in the range [0, 1]", axis, out, method, keepdims, weights, False)


def nanpercentile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=_NoValue, *,
                  weights=None):
    """The q-th percentiles (q from 0 to 100) of the data along the axis, skipping NaN."""
    return _quantiles(a, np.asarray(np.asarray(q) / 100), type(q) in (int, float),
                      "Percentiles must be in the range [0, 100]", axis, out, method, keepdims, weights, True)


def nanquantile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=_NoValue, *,
                weights=None):
    """The q-th quantiles (q from 0 to 1) of the data along the axis, skipping NaN."""
    return _quantiles(a, np.asarray(q), type(q) in (int, float),
                      "Quantiles must be in the range [0, 1]", axis, out, method, keepdims, weights, True)


# ---------------------------------------------------------------- statistics: histograms

def _span(low, high):
    """high - low; whole numbers are subtracted as Python's, which cannot overflow."""
    if _kind(np.asarray(low)) in "iu" and _kind(np.asarray(high)) in "iu":
        return int(high) - int(low)
    return high - low


def _peak_to_peak(x):
    """The largest element of `x` minus the smallest."""
    return _span(np.min(x), np.max(x))


def _width_scott(x, range):
    """Scott's bin width: from the standard deviation and the number of samples."""
    return (24.0 * np.pi ** 0.5 / x.size) ** (1.0 / 3.0) * np.sqrt(_var(x))


def _width_stone(x, range):
    """Stone's bin width: the one that minimizes an estimate of the integrated squared error."""
    n, spread = x.size, _peak_to_peak(x)
    if n <= 1 or spread == 0:
        return 0

    def loss(nbins):
        share = histogram(x, bins=nbins, range=range)[0] / n
        return (2 - (n + 1) * np.dot(share, share)) / (spread / nbins)

    most = _b.max(100, int(np.sqrt(n)))
    nbins = _b.min(_b.range(1, most + 1), key=loss)
    if nbins == most:
        _warnings.warn("The number of bins estimated may be suboptimal.", RuntimeWarning, stacklevel=3)
    return spread / nbins


def _width_doane(x, range):
    """Doane's bin width: Sturges' corrected for the skewness of the data."""
    if x.size > 2:
        spread_of_skew = np.sqrt(6.0 * (x.size - 2) / ((x.size + 1.0) * (x.size + 3)))
        sigma = np.sqrt(_var(x))
        if sigma > 0.0:
            skew = np.mean(np.power((x - np.mean(x)) / sigma, 3))
            return _peak_to_peak(x) / (1.0 + np.log2(x.size) + np.log2(1.0 + np.abs(skew) / spread_of_skew))
    return 0.0


def _width_fd(x, range):
    """The Freedman-Diaconis bin width: from the interquartile range and the number of samples."""
    upper, lower = percentile(x, [75, 25])
    return 2.0 * (upper - lower) * x.size ** (-1.0 / 3.0)


def _width_sturges(x, range):
    """Sturges' bin width: the range over log2(n) + 1 bins."""
    return _peak_to_peak(x) / (np.log2(x.size) + 1.0)


def _width_sqrt(x, range):
    """The square-root bin width: the range over sqrt(n) bins."""
    return _peak_to_peak(x) / np.sqrt(x.size)


def _width_auto(x, range):
    """The smaller of the Sturges and Freedman-Diaconis widths, the latter no smaller than half the square-root one."""
    return _b.min(_b.max(_width_fd(x, range), _width_sqrt(x, range) / 2), _width_sturges(x, range))


_BIN_WIDTHS = {
    "stone": _width_stone, "auto": _width_auto, "doane": _width_doane, "fd": _width_fd,
    "rice": lambda x, range: _peak_to_peak(x) / (2.0 * x.size ** (1.0 / 3)),
    "scott": _width_scott, "sqrt": _width_sqrt, "sturges": _width_sturges,
}


def _flat_with_weights(a, weights):
    """(the data as a 1-D array, booleans as uint8; the weights as a 1-D array or None)."""
    a = np.asarray(a)
    if _kind(a) == "b":
        _warnings.warn("Converting input from bool to uint8 for compatibility.", RuntimeWarning, stacklevel=3)
        a = a.astype(np.uint8)
    if weights is not None:
        weights = np.asarray(weights)
        if weights.shape != a.shape:
            raise ValueError("weights should have the same shape as a.")
        weights = weights.reshape(-1)
    return a.reshape(-1), weights


def _outer_edges(a, range):
    """The lowest and the highest bin edge: the given range, or the extent of the data."""
    if range is not None:
        first, last = range
        if first > last:
            raise ValueError("max must be larger than min in range parameter.")
        if not (np.isfinite(first) and np.isfinite(last)):
            raise ValueError(f"supplied range of [{first}, {last}] is not finite")
    elif a.size == 0:
        first, last = 0, 1
    else:
        first, last = np.min(a), np.max(a)
        if not (np.isfinite(first) and np.isfinite(last)):
            raise ValueError(f"autodetected range of [{first}, {last}] is not finite")
    if first == last:
        first, last = first - 0.5, last + 0.5
    return first, last


def _bin_edges(a, bins, range, weights):
    """(the bin edges, and for equal-width bins also (lowest edge, highest edge, number of bins), else None)."""
    if isinstance(bins, str):
        if bins not in _BIN_WIDTHS:
            raise ValueError(f"{bins!r} is not a valid estimator for `bins`")
        if weights is not None:
            raise TypeError("Automated estimation of the number of bins is not supported for weighted data")
        first, last = _outer_edges(a, range)
        if range is not None:
            keep = (a >= first) & (a <= last)
            if not np.all(keep):
                a = a[keep]
        width = _BIN_WIDTHS[bins](a, (first, last)) if a.size else 0
        if width:
            if _kind(a) in "iu" and width < 1:
                width = 1
            count = int(np.ceil(_span(first, last) / width))
        else:
            count = 1
    elif np.asarray(bins).ndim == 0:
        try:
            count = _operator.index(bins)
        except TypeError:
            raise TypeError("`bins` must be an integer, a string, or an array") from None
        if count < 1:
            raise ValueError("`bins` must be positive, when an integer")
        first, last = _outer_edges(a, range)
    elif np.asarray(bins).ndim == 1:
        edges = np.asarray(bins)
        if np.any(edges[:-1] > edges[1:]):
            raise ValueError("`bins` must increase monotonically, when an array")
        return edges, None
    else:
        raise ValueError("`bins` must be 1d, when an array")
    bin_type = np.result_type(first, last, a)
    if _kind(bin_type) in "iu":
        bin_type = np.result_type(bin_type, np.float64)
    edges = np.linspace(first, last, count + 1, endpoint=True, dtype=bin_type)
    if np.any(edges[:-1] >= edges[1:]):
        raise ValueError(f"Too many bins for data range. Cannot create {count} finite-sized bins.")
    return edges, (first, last, count)


def _counts_up_to(ordered, edges):
    """How many of the sorted samples lie below each bin edge, the last edge itself included."""
    return np.concatenate([np.searchsorted(ordered, edges[:-1], side="left"),
                           np.searchsorted(ordered, edges[-1:], side="right")])


def histogram_bin_edges(a, bins=10, range=None, weights=None):
    """The edges of the bins that histogram would use for the data."""
    a, weights = _flat_with_weights(a, weights)
    return _bin_edges(a, bins, range, weights)[0]


def histogram(a, bins=10, range=None, density=None, weights=None):
    """(how many samples, or how much weight, fall in each bin; the bin edges)."""
    a, weights = _flat_with_weights(a, weights)
    edges, uniform = _bin_edges(a, bins, range, weights)
    ntype = np.dtype(np.intp) if weights is None else weights.dtype
    block = 65536                       # NumPy's own block size: the sums of weights are then rounded the same way
    simple = weights is None or (_kind(ntype) in "biuf" and (ntype.itemsize < 8 or _kind(ntype) == "f")) \
        or _kind(ntype) == "c"
    if uniform is not None and simple:
        first, last, count = uniform
        n = np.zeros(count, dtype=ntype)
        width = _span(first, last)
        for start in _b.range(0, a.size, block):
            piece = a[start:start + block]
            w = None if weights is None else weights[start:start + block]
            keep = (piece >= first) & (piece <= last)
            if not np.all(keep):
                piece, w = piece[keep], None if w is None else w[keep]
            piece = piece.astype(edges.dtype)
            indices = (((piece - first) / width) * count).astype(np.intp)
            indices = indices - (indices == count)
            indices = indices - (piece < np.take(edges, indices))
            indices = indices + ((piece >= np.take(edges, indices + 1)) & (indices != count - 1))
            if _kind(ntype) == "c":
                n = n + (bincount(indices, weights=w.real, minlength=count)
                         + 1j * bincount(indices, weights=w.imag, minlength=count)).astype(ntype)
            else:
                n = n + bincount(indices, weights=w, minlength=count).astype(ntype)
    else:
        running = np.zeros(edges.shape, dtype=ntype)
        for start in _b.range(0, a.size, block):
            piece = a[start:start + block]
            if weights is None:
                running += _counts_up_to(np.sort(piece), edges)
            else:
                order = np.argsort(piece)
                summed = np.cumsum(np.take(weights[start:start + block], order))
                summed = np.concatenate([np.zeros(1, dtype=ntype), summed])
                running += np.take(summed, _counts_up_to(np.take(piece, order), edges))
        n = running[1:] - running[:-1]
    if density:
        return n / (edges[1:] - edges[:-1]).astype(np.float64) / np.sum(n), edges
    return n, edges


def histogramdd(sample, bins=10, range=None, density=None, weights=None):
    """(the D-dimensional histogram of N points, an N by D array or D sequences; the list of bin edges per axis)."""
    if len(getattr(sample, "shape", ())) != 2:
        sample = _atleast_2d(sample).T
    points, dims = sample.shape
    if weights is not None:
        weights = np.asarray(weights)
    try:
        if len(bins) != dims:
            raise ValueError("The dimension of bins must be equal to the dimension of the sample x.")
    except TypeError:
        bins = dims * [bins]
    if range is None:
        range = (None,) * dims
    elif len(range) != dims:
        raise ValueError("range argument must have one entry per dimension")
    edges = []
    for i in _b.range(dims):
        if np.asarray(bins[i]).ndim == 0:
            if bins[i] < 1:
                raise ValueError(f"`bins[{i}]` must be positive, when an integer")
            low, high = _outer_edges(sample[:, i], range[i])
            try:
                count = _operator.index(bins[i])
            except TypeError:
                raise TypeError(f"`bins[{i}]` must be an integer, when a scalar") from None
            edges.append(np.linspace(low, high, count + 1))
        elif np.asarray(bins[i]).ndim == 1:
            edges.append(np.asarray(bins[i]))
            if np.any(edges[i][:-1] > edges[i][1:]):
                raise ValueError(f"`bins[{i}]` must be monotonically increasing, when an array")
        else:
            raise ValueError(f"`bins[{i}]` must be a scalar or 1d array")
    nbin = [e.size + 1 for e in edges]                  # with a bin for the outliers on each side
    flat = np.zeros(points, dtype=np.intp)
    for i, step in enumerate(_strides(nbin)):
        column = sample[:, i]
        position = np.searchsorted(edges[i], column, side="right")
        flat = flat + (position - (column == edges[i][-1])) * step      # the highest edge belongs to the last bin
    hist = bincount(flat, weights, minlength=_math.prod(nbin)).reshape(nbin)
    hist = hist.astype(np.float64)[dims * (slice(1, -1),)]
    if density:
        total = np.sum(hist)
        for i in _b.range(dims):
            hist = hist / (edges[i][1:] - edges[i][:-1]).reshape([-1 if j == i else 1 for j in _b.range(dims)])
        hist = hist / total
    return hist, edges


def histogram2d(x, y, bins=10, range=None, density=None, weights=None):
    """(the 2-D histogram of the points (x, y), the bin edges along x, the bin edges along y)."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")
    try:
        parts = len(bins)
    except TypeError:
        parts = 1
    if parts not in (1, 2):
        bins = [np.asarray(bins)] * 2
    hist, edges = histogramdd([x, y], bins, range, density, weights)
    return hist, edges[0], edges[1]


# ================================================================ polynomials and files

# ---------------------------------------------------------------- polynomials

def _coefficients(p):
    """A polynomial's coefficients as an array, whether it came as a poly1d or as a sequence."""
    return p.coeffs if isinstance(p, poly1d) else np.asarray(p)


def _is_number(x):
    """Whether `x` is a single number (Python's or the array module's) and not an array or a sequence."""
    return isinstance(x, (bool, int, float, complex)) or (hasattr(x, "dtype") and not isinstance(x, np.ndarray))


def _sequence_of_numbers(p):
    """A polynomial's coefficients or roots as an array. A single number is refused, as NumPy refuses it."""
    p = _coefficients(p)
    if p.ndim == 0:
        raise TypeError("a sequence of numbers is needed, not a single number")
    return p


def _without_leading_zeros(c):
    """The 1-D array `c` from its first nonzero element on."""
    nonzero = np.nonzero(c)[0]
    return c[int(nonzero[0]):] if len(nonzero) else c[:0]


def _to_hessenberg(a):
    """Bring a square matrix (a list of rows, changed in place) to upper Hessenberg form with the same eigenvalues."""
    n = len(a)
    for m in range(1, n - 1):
        pivot = _b.max(range(m, n), key=lambda i: abs(a[i][m - 1]))
        if pivot != m:
            a[pivot], a[m] = a[m], a[pivot]
            for row in a:
                row[pivot], row[m] = row[m], row[pivot]
        if a[m][m - 1] != 0.0:
            for i in range(m + 1, n):
                factor = a[i][m - 1] / a[m][m - 1]
                a[i][m - 1] = 0.0
                if factor != 0.0:
                    for j in range(m, n):
                        a[i][j] -= factor * a[m][j]
                    for row in a:
                        row[m] += factor * row[i]


def _hessenberg_eigenvalues(a):
    """The eigenvalues of a real upper Hessenberg matrix (a list of rows, changed in place), by double-shift QR steps.

    They are floats, or complex numbers in conjugate pairs, in the order of the rows they settle in.
    """
    n = len(a)
    values = [0.0] * n
    norm = _b.sum(abs(a[i][j]) for i in range(n) for j in range(_b.max(i - 1, 0), n))
    shift = 0.0
    hi = n - 1
    steps = 0
    while hi >= 0:
        lo = hi                                 # the block lo..hi is cut off where a subdiagonal element is negligible
        while lo > 0:
            size = abs(a[lo - 1][lo - 1]) + abs(a[lo][lo]) or norm
            if abs(a[lo][lo - 1]) + size == size:
                a[lo][lo - 1] = 0.0
                break
            lo -= 1
        x = a[hi][hi]
        if lo == hi:                            # one real eigenvalue has settled
            values[hi] = x + shift
            hi, steps = hi - 1, 0
            continue
        y = a[hi - 1][hi - 1]
        w = a[hi][hi - 1] * a[hi - 1][hi]
        if lo == hi - 1:                        # a 2 by 2 block has settled: a real pair or a conjugate pair
            p = 0.5 * (y - x)
            q = p * p + w
            z = _math.sqrt(abs(q))
            x += shift
            if q >= 0.0:
                z = p + _math.copysign(z, p)
                values[hi - 1] = x + z
                values[hi] = x - w / z if z else x + z
            else:
                values[hi - 1], values[hi] = complex(x + p, z), complex(x + p, -z)
            hi, steps = hi - 2, 0
            continue
        if steps == 60:
            raise ValueError("Eigenvalues did not converge")
        if steps in (10, 20):                   # an exceptional shift, to break a cycle
            shift += x
            for i in range(hi + 1):
                a[i][i] -= x
            size = abs(a[hi][hi - 1]) + abs(a[hi - 1][hi - 2])
            x = y = 0.75 * size
            w = -0.4375 * size * size
        steps += 1
        for m in range(hi - 2, lo - 1, -1):     # start the step where two subdiagonal elements in a row are small
            z = a[m][m]
            r, s = x - z, y - z
            p = (r * s - w) / a[m + 1][m] + a[m][m + 1]
            q = a[m + 1][m + 1] - z - r - s
            r = a[m + 2][m + 1]
            size = abs(p) + abs(q) + abs(r)
            p, q, r = p / size, q / size, r / size
            if m == lo:
                break
            u = abs(a[m][m - 1]) * (abs(q) + abs(r))
            v = abs(p) * (abs(a[m - 1][m - 1]) + abs(z) + abs(a[m + 1][m + 1]))
            if u + v == v:
                break
        for i in range(m + 2, hi + 1):
            a[i][i - 2] = 0.0
            if i != m + 2:
                a[i][i - 3] = 0.0
        for k in range(m, hi):                  # chase the bulge down the block with 3 by 3 reflections
            last = k == hi - 1
            if k != m:
                p, q, r = a[k][k - 1], a[k + 1][k - 1], 0.0 if last else a[k + 2][k - 1]
                x = abs(p) + abs(q) + abs(r)
                if x != 0.0:
                    p, q, r = p / x, q / x, r / x
            s = _math.copysign(_math.sqrt(p * p + q * q + r * r), p)
            if s == 0.0:
                continue
            if k != m:
                a[k][k - 1] = -s * x
            elif lo != m:
                a[k][k - 1] = -a[k][k - 1]
            p += s
            x, y, z = p / s, q / s, r / s
            q, r = q / p, r / p
            for j in range(k, hi + 1):
                p = a[k][j] + q * a[k + 1][j]
                if not last:
                    p += r * a[k + 2][j]
                    a[k + 2][j] -= p * z
                a[k + 1][j] -= p * y
                a[k][j] -= p * x
            for i in range(lo, _b.min(hi, k + 3) + 1):
                p = x * a[i][k] + y * a[i][k + 1]
                if not last:
                    p += z * a[i][k + 2]
                    a[i][k + 2] -= p * r
                a[i][k + 1] -= p * q
                a[i][k] -= p
    return values


def _eigenvalues(rows, single):
    """The eigenvalues of a real upper Hessenberg matrix given as a list of rows: a real array when
    they are all real, a complex one otherwise, in single precision when `single` says so."""
    if not _b.all(_math.isfinite(x) for row in rows for x in row):
        raise ValueError("Array must not contain infs or NaNs")
    values = np.array(_hessenberg_eigenvalues(rows))
    if single:
        values = values.astype(np.complex64 if _kind(values) == "c" else np.float32)
    return values


def poly(seq_of_zeros):
    """The coefficients, highest power first, of the polynomial with the given roots and leading
    coefficient 1; for a square matrix, of its characteristic polynomial."""
    zeros = _sequence_of_numbers(seq_of_zeros)
    if zeros.ndim == 2 and zeros.shape[0] == zeros.shape[1] != 0:
        if _kind(zeros) == "c":
            raise NotImplementedError("poly of a complex matrix needs complex eigenvalues, which party.numpy lacks")
        rows = zeros.astype(np.float64).tolist()
        _to_hessenberg(rows)
        zeros = _eigenvalues(rows, zeros.dtype == np.float32)
    elif zeros.ndim != 1:
        raise ValueError("input must be 1d or non-empty square 2d array.")
    elif _kind(zeros) != "c" and zeros.dtype != np.float32:
        zeros = zeros.astype(np.float64)
    if len(zeros) == 0:
        return 1.0
    a = np.ones(1, dtype=zeros.dtype)
    none = np.zeros(1, dtype=zeros.dtype)
    for i in range(len(zeros)):                 # multiply by (x - zero)
        a = np.concatenate((a, none)) + np.concatenate((none, a * -zeros[i]))
    if _kind(a) == "c":
        found = zeros.tolist()
        by_parts = lambda z: (z.real, z.imag)
        if sorted(found, key=by_parts) == sorted([z.conjugate() for z in found], key=by_parts):
            a = a.real.copy()                   # the roots come in conjugate pairs, so the coefficients are real
    return a


def roots(p):
    """The roots of the polynomial whose coefficients, highest power first, are `p`."""
    p = _sequence_of_numbers(p)
    if p.ndim != 1:
        raise ValueError("Input must be a rank-1 array.")
    nonzero = np.nonzero(p)[0]
    if len(nonzero) == 0:
        return np.array([])
    first, last = int(nonzero[0]), int(nonzero[-1])
    trailing = len(p) - last - 1                # each zero coefficient at the end is a root at zero
    p = p[first:last + 1]
    if _kind(p) == "c":
        raise NotImplementedError("roots of a polynomial with complex coefficients are not in party.numpy yet")
    if _kind(p) != "f":
        p = p.astype(np.float64)
    n = len(p) - 1
    if n == 0:
        found = np.array([])
    else:                                       # the eigenvalues of the polynomial's companion matrix
        companion = [(-p[1:] / p[0]).tolist()] + [[1.0 if j == i else 0.0 for j in range(n)] for i in range(n - 1)]
        found = _eigenvalues(companion, p.dtype == np.float32)
    return np.concatenate((found, np.zeros(trailing, dtype=found.dtype)))


def polyint(p, m=1, k=None):
    """The coefficients of the polynomial integrated `m` times, with `k` as the integration constants."""
    m = int(m)
    if m < 0:
        raise ValueError("Order of integral must be positive (see polyder)")
    k = _atleast_1d(np.zeros(m, dtype=np.float64) if k is None else k)
    if len(k) == 1 and m > 1:
        k = k[0] * np.ones(m, dtype=np.float64)
    if len(k) < m:
        raise ValueError("k must be a scalar or a rank-1 array of length 1 or >m.")
    y = _coefficients(p)
    for i in range(m):
        y = np.concatenate((y / np.arange(len(y), 0, -1), k[i:i + 1]))
    return poly1d(y) if isinstance(p, poly1d) else y


def polyder(p, m=1):
    """The coefficients of the polynomial differentiated `m` times."""
    m = int(m)
    if m < 0:
        raise ValueError("Order of derivative must be positive (see polyint)")
    y = _coefficients(p)
    for _ in range(m + 1):                      # NumPy takes one derivative more than asked for; so do the errors
        val, y = y, np.arange(len(y) - 1, 0, -1) * y[:-1]
    return poly1d(val) if isinstance(p, poly1d) else val


def _thin_svd(a):
    """(u, s, v) with a = (u * s) @ v.T, the columns of u and v orthonormal and s falling, by one-sided
    Jacobi rotations. `a` is m by n; u is m by k, s has k elements and v is n by k, where k = min(m, n)."""
    m, n = a.shape
    u, v = a.astype(np.float64), np.eye(n)
    for _ in range(60):
        turned = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                up, uq = u[:, p], u[:, q]
                alpha, beta, gamma = float(np.dot(up, up)), float(np.dot(uq, uq)), float(np.dot(up, uq))
                if abs(gamma) <= 2.0 ** -52 * _math.sqrt(alpha * beta):
                    continue
                turned = True
                zeta = (beta - alpha) / (2.0 * gamma)
                t = _math.copysign(1.0, zeta) / (abs(zeta) + _math.sqrt(1.0 + zeta * zeta))
                c = 1.0 / _math.sqrt(1.0 + t * t)
                s = c * t
                u[:, p], u[:, q] = c * up - s * uq, s * up + c * uq
                v[:, p], v[:, q] = c * v[:, p] - s * v[:, q], s * v[:, p] + c * v[:, q]
        if not turned:
            break
    s = np.sqrt(np.sum(u * u, axis=0))
    order = np.argsort(-s, kind="stable")[:_b.min(m, n)]
    s = np.take(s, order)
    return np.take(u, order, axis=1) / np.where(s == 0.0, 1.0, s), s, np.take(v, order, axis=1)


def polyfit(x, y, deg, rcond=None, full=False, w=None, cov=False):
    """The coefficients, highest power first, of the polynomial of degree `deg` that fits y at x best
    in the least-squares sense; with `full` or `cov`, a tuple that also holds how good the fit is."""
    order = int(deg) + 1
    x = np.asarray(x) + 0.0
    y = np.asarray(y) + 0.0
    if _kind(x) == "c" or _kind(y) == "c":
        raise NotImplementedError("polyfit of complex data is not in party.numpy yet")
    if deg < 0:
        raise ValueError("expected deg >= 0")
    if x.ndim != 1:
        raise TypeError("expected 1D vector for x")
    if x.size == 0:
        raise TypeError("expected non-empty vector for x")
    if y.ndim < 1 or y.ndim > 2:
        raise TypeError("expected 1D or 2D array for y")
    if x.shape[0] != y.shape[0]:
        raise TypeError("expected x and y to have same length")
    if rcond is None:
        rcond = len(x) * np.asarray(2.0 ** {2: -10, 4: -23, 8: -52}[x.dtype.itemsize], dtype=x.dtype)[()]
    powers = np.cumprod(np.repeat(x.astype(np.float64)[:, None], order - 1, axis=1), axis=1)
    lhs = np.concatenate((_flip(powers, 1), np.ones((len(x), 1))), axis=1)
    rhs = y
    if w is not None:
        w = np.asarray(w) + 0.0
        if w.ndim != 1:
            raise TypeError("expected a 1-d array for weights")
        if w.shape[0] != y.shape[0]:
            raise TypeError("expected w and y to have the same length")
        lhs = lhs * w[:, None]
        rhs = (rhs * (w[:, None] if rhs.ndim == 2 else w)).astype(rhs.dtype)
    scale = np.sqrt(np.sum(lhs * lhs, axis=0))
    lhs = lhs / scale
    u, s, v = _thin_svd(lhs)
    kept = s > rcond * s[0]
    rank = int(np.sum(kept))
    c = np.dot(v * np.where(kept, 1.0 / np.where(kept, s, 1.0), 0.0), np.dot(u.T, rhs))
    if rank == order and len(x) > order:
        miss = rhs - np.dot(lhs, c)
        resids = np.sum(miss * miss, axis=0).reshape(-1)
    else:
        resids = np.array([])
    c = (c.T / scale).T
    if rank != order and not full:
        _warnings.warn("Polyfit may be poorly conditioned", np.exceptions.RankWarning, stacklevel=2)
    if full:
        return c, resids, np.asarray(rank, dtype=np.int32)[()], s, rcond
    if not cov:
        return c
    base = np.dot(v / (s * s), v.T) / (scale[:, None] * scale)      # the inverse of lhs.T @ lhs, scaled back
    if cov == "unscaled":
        factor = 1
    elif len(x) <= order:
        raise ValueError("the number of data points must exceed order to scale the covariance matrix")
    else:
        factor = resids / (len(x) - order)
    return c, (base if y.ndim == 1 else base[:, :, None]) * factor


def polyval(p, x):
    """The value of the polynomial with coefficients `p`, highest power first, at each x."""
    p = _coefficients(p)
    if isinstance(x, poly1d):
        y = 0
    else:
        x = np.asarray(x)
        y = np.zeros_like(x)
    for i in range(len(p)):
        y = y * x + p[i]
    return y


def _padded_pair(a1, a2):
    """Two coefficient arrays, the shorter one filled with zeros in front to the length of the longer."""
    a1, a2 = _atleast_1d(_coefficients(a1)), _atleast_1d(_coefficients(a2))
    extra = len(a2) - len(a1)
    if extra > 0:
        a1 = np.concatenate((np.zeros(extra, dtype=a1.dtype), a1))
    elif extra < 0:
        a2 = np.concatenate((np.zeros(-extra, dtype=a2.dtype), a2))
    return a1, a2


def polyadd(a1, a2):
    """The coefficients of the sum of two polynomials; a poly1d when either input is one."""
    first, second = _padded_pair(a1, a2)
    val = first + second
    return poly1d(val) if isinstance(a1, poly1d) or isinstance(a2, poly1d) else val


def polysub(a1, a2):
    """The coefficients of the difference of two polynomials; a poly1d when either input is one."""
    first, second = _padded_pair(a1, a2)
    val = first - second
    return poly1d(val) if isinstance(a1, poly1d) or isinstance(a2, poly1d) else val


def polymul(a1, a2):
    """The coefficients of the product of two polynomials; a poly1d when either input is one."""
    val = convolve(poly1d(a1).coeffs, poly1d(a2).coeffs)
    return poly1d(val) if isinstance(a1, poly1d) or isinstance(a2, poly1d) else val


def polydiv(u, v):
    """(quotient, remainder) of dividing the polynomial `u` by `v`; poly1d's when either input is one."""
    truepoly = isinstance(u, poly1d) or isinstance(v, poly1d)
    u = _atleast_1d(_coefficients(u)) + 0.0
    v = _atleast_1d(_coefficients(v)) + 0.0
    dtype = np.result_type(u.dtype, v.dtype)
    m, n = len(u) - 1, len(v) - 1
    scale = 1. / v[0]
    q = np.zeros((_b.max(m - n + 1, 1),), dtype=dtype)
    r = u.astype(dtype)
    for k in range(m - n + 1):
        d = scale * r[k]
        q[k] = d
        r[k:k + n + 1] = r[k:k + n + 1] - d * v
    while np.all(np.abs(r[0]) <= 1e-8) and r.shape[-1] > 1:
        r = r[1:]
    return (poly1d(q), poly1d(r)) if truepoly else (q, r)


def _raised_powers(text, wrap=70):
    """`text` laid out on two lines, each `**n` written as n on the line above; long text wraps into more pairs."""
    pairs = []
    upper = lower = ""
    end = 0
    for found in _re.finditer(r"\*\*([0-9]*)", text):
        before, power = text[end:found.start()], found.group(1)
        end = found.end()
        if len(lower) + len(before) + len(power) - 1 > wrap:
            pairs.append(upper + "\n" + lower)
            upper = lower = ""
        upper += " " * (len(before) - 1) + power
        lower += before + " " * (len(power) - 1)
    pairs.append(upper + "\n" + lower)
    return " " + "\n ".join(pairs) + text[end:]


class poly1d:
    """A polynomial in one variable, known by its coefficients, highest power first."""

    __hash__ = None

    def __init__(self, c_or_r, r=False, variable=None):
        if isinstance(c_or_r, poly1d):
            self._coeffs, self._variable = c_or_r.coeffs, c_or_r.variable if variable is None else variable
            return
        coeffs = _atleast_1d(poly(c_or_r) if r else c_or_r)
        if coeffs.ndim > 1:
            raise ValueError("Polynomial must be 1d only.")
        coeffs = _without_leading_zeros(coeffs)
        self._coeffs = coeffs if len(coeffs) else np.array([0], dtype=coeffs.dtype)
        self._variable = "x" if variable is None else variable

    @property
    def coeffs(self):
        """The coefficients, highest power first."""
        return self._coeffs

    @coeffs.setter
    def coeffs(self, value):
        if value is not self._coeffs:
            raise AttributeError("Cannot set attribute")

    @property
    def variable(self):
        """The name the variable is printed with."""
        return self._variable

    @property
    def order(self):
        """The degree of the polynomial."""
        return len(self._coeffs) - 1

    @property
    def roots(self):
        """The roots of the polynomial."""
        return roots(self._coeffs)

    r = roots
    c = coef = coefficients = coeffs
    o = order

    def __array__(self, t=None, copy=None):
        return self.coeffs.astype(t) if t else self.coeffs

    def __repr__(self):
        return f"poly1d({repr(self.coeffs)[6:-1]})"

    def __len__(self):
        return self.order

    def __str__(self):
        coeffs = _without_leading_zeros(self.coeffs).tolist()
        text = "0"
        for k, value in enumerate(coeffs):
            power = len(coeffs) - 1 - k
            if value.imag == 0:
                number = f"{value.real:.4g}"
            elif value.real == 0:
                number = f"{value.imag:.4g}j"
            else:
                number = f"({value.real:.4g} + {value.imag:.4g}j)"
            if power == 0:
                term = number if number != "0" or k == 0 else ""
            elif number == "0":
                term = ""
            elif power == 1:
                term = f"{number} {self.variable}"
            else:
                term = f"{number} {self.variable}**{power}"
            if k == 0:
                text = term
            elif term:
                text += f" - {term[1:]}" if term.startswith("-") else f" + {term}"
        return _raised_powers(text)

    def __call__(self, val):
        return polyval(self.coeffs, val)

    def __neg__(self):
        return poly1d(-self.coeffs)

    def __pos__(self):
        return self

    def __mul__(self, other):
        if _is_number(other):
            return poly1d(self.coeffs * other)
        return poly1d(polymul(self.coeffs, poly1d(other).coeffs))

    def __rmul__(self, other):
        if _is_number(other):
            return poly1d(other * self.coeffs)
        return poly1d(polymul(self.coeffs, poly1d(other).coeffs))

    def __add__(self, other):
        return poly1d(polyadd(self.coeffs, poly1d(other).coeffs))

    __radd__ = __add__

    def __pow__(self, val):
        if not _is_number(val) or int(val) != val or val < 0:
            raise ValueError("Power to non-negative integers only.")
        res = [1]
        for _ in range(val):
            res = polymul(self.coeffs, res)
        return poly1d(res)

    def __sub__(self, other):
        return poly1d(polysub(self.coeffs, poly1d(other).coeffs))

    def __rsub__(self, other):
        return poly1d(polysub(poly1d(other).coeffs, self.coeffs))

    def __truediv__(self, other):
        if _is_number(other):
            return poly1d(self.coeffs / other)
        return polydiv(self, poly1d(other))

    def __rtruediv__(self, other):
        if _is_number(other):
            return poly1d(other / self.coeffs)
        return polydiv(poly1d(other), self)

    def __eq__(self, other):
        if not isinstance(other, poly1d):
            return NotImplemented
        if self.coeffs.shape != other.coeffs.shape:
            return False
        return np.all(self.coeffs == other.coeffs)

    def __ne__(self, other):
        if not isinstance(other, poly1d):
            return NotImplemented
        return not self.__eq__(other)

    def __getitem__(self, val):
        if val > self.order or val < 0:
            return np.zeros((), dtype=self.coeffs.dtype)[()]
        return self.coeffs[self.order - val]

    def __setitem__(self, key, val):
        if key < 0:
            raise ValueError("Does not support negative powers.")
        if key > self.order:
            self._coeffs = np.concatenate((np.zeros(key - self.order, dtype=self.coeffs.dtype), self.coeffs))
        self._coeffs[self.order - key] = val

    def __iter__(self):
        return (self.coeffs[i] for i in range(len(self.coeffs)))

    def integ(self, m=1, k=0):
        """This polynomial integrated `m` times, with `k` as the integration constants, as a poly1d."""
        return poly1d(polyint(self.coeffs, m=m, k=k))

    def deriv(self, m=1):
        """This polynomial differentiated `m` times, as a poly1d."""
        return poly1d(polyder(self.coeffs, m=m))


# ---------------------------------------------------------------- tables of text (reading them: _files.py)

def savetxt(fname, X, fmt='%.18e', delimiter=' ', newline='\n', header='', footer='', comments='# ',
            encoding=None):
    """Nothing; writes a 1-D or 2-D array to a text file (a name or an open file), one row per line."""
    if isinstance(fname, _os.PathLike):
        fname = _os.fspath(fname)
    if not isinstance(fname, str) and not hasattr(fname, "write"):
        raise ValueError("fname must be a string or file handle")
    X = np.asarray(X)
    if X.ndim == 0 or X.ndim > 2:
        raise ValueError(f"Expected 1D or 2D array, got {X.ndim}D array instead")
    values = X.tolist() if _kind(X) in "biufc" else X
    if X.dtype.names is not None and X.ndim == 1:
        rows, ncol = [tuple(value) for value in X], len(X.dtype.names)
    else:
        rows = [[value] for value in values] if X.ndim == 1 else values
        ncol = 1 if X.ndim == 1 else X.shape[1]
    is_complex = _kind(X) == "c"
    if type(fmt) in (list, tuple):
        if len(fmt) != ncol:
            raise AttributeError(f"fmt has wrong shape.  {fmt}")
        row_format = delimiter.join(fmt)
    elif isinstance(fmt, str):
        marks = fmt.count("%")
        if marks == 1:
            row_format = delimiter.join([f" ({fmt}+{fmt}j)" if is_complex else fmt] * ncol)
        elif marks != (2 * ncol if is_complex else ncol):
            raise ValueError(f"fmt has wrong number of % formats:  {fmt}")
        else:
            row_format = fmt
    else:
        raise ValueError(f"invalid fmt: {fmt!r}")
    lines = []
    if len(header) > 0:
        lines.append(comments + header.replace("\n", "\n" + comments) + newline)
    for row in rows:
        if is_complex:
            parts = [part for value in row for part in (value.real, value.imag)]
            lines.append((row_format % tuple(parts) + newline).replace("+-", "-"))
            continue
        try:
            lines.append(row_format % tuple(row) + newline)
        except TypeError as e:
            raise TypeError(f"Mismatch between array dtype ('{X.dtype}') and "
                            f"format specifier ('{row_format}')") from e
    if len(footer) > 0:
        lines.append(comments + footer.replace("\n", "\n" + comments) + newline)
    text = "".join(lines)
    if isinstance(fname, str):
        open(fname, "wt").close()               # so that the one below finds it
        with np._files.open_text(fname, "wt", encoding=encoding or "latin1") as fid:
            fid.write(text)
        return
    try:
        fname.write(text)
    except TypeError:                           # a file opened for bytes
        fname.write(text.encode(encoding or "latin1"))


# ================================================================ arrays as text

# ---------------------------------------------------------------- floats as text

# What sets a binary float format apart: bits after the leading one, lowest power of two, struct code,
# decimal digits it keeps, and the size from which a number standing alone is written with an exponent.
_DOUBLE = (52, -1074, "d", 15, 1e16)
_SINGLE = (23, -149, "f", 6, 1e6)
_BINARY = {"float16": (10, -24, "e", 3, 1e3), "float32": _SINGLE, "complex64": _SINGLE}     # by dtype name


def _digits(value, binary, unique, total, most, least):
    """The decimal digits of a positive float, as a string, and the power of ten of the first one.

    `unique` stops at the fewest digits that tell the float from its neighbours in its
    binary format; otherwise the digits are the exact value's. `most` and `least` bound
    how many digits there are, counted from the first digit when `total` and from the
    decimal point otherwise; -1 is no bound. The last digit is rounded, halves to even.
    """
    if value == 0:
        return "0", 0
    bits, lowest = binary[:2]
    fraction, power = _math.frexp(value)
    mantissa, power = int(fraction * 2 ** (bits + 1)), power - bits - 1
    if power < lowest:
        mantissa, power = mantissa >> (lowest - power), lowest
    wide = 2 if mantissa == 1 << bits and power > lowest else 1     # the gap to the float above is twice the one below
    number = mantissa << (wide + _b.max(power, 0))
    scale = 1 << (wide + _b.max(-power, 0))
    low = 1 << _b.max(power, 0)
    high = low * wide
    place = _math.ceil((mantissa.bit_length() - 1 + power) * _math.log10(2) - 0.69)
    if most >= 0 and not total and place <= -most:
        place = 1 - most
    if place > 0:
        scale *= 10 ** place
    else:
        number, low, high = number * 10 ** -place, low * 10 ** -place, high * 10 ** -place
    if number >= scale:
        place += 1
    else:
        number, low, high = number * 10, low * 10, high * 10
    exponent = place - 1
    last = (place - most if total else -most) if most >= 0 else None
    enough = _b.min(place, place - least if total else -least) if least >= 0 else place
    even = mantissa % 2 == 0
    digits = []
    while True:
        place -= 1
        digit, number = _b.divmod(number, scale)
        if unique:
            below = number <= low if even else number < low
            above = number + high >= scale if even else number + high > scale
            done = (below or above) and place <= enough
        else:
            below = above = False
            done = number == 0
        if done or place == last:
            break
        digits.append(digit)
        number, low, high = number * 10, low * 10, high * 10
    if below == above:
        below = 2 * number < scale or (2 * number == scale and digit % 2 == 0)
    if not below:
        digit += 1
        while digit == 10 and digits:
            digit = digits.pop() + 1
        if digit == 10:
            digit, exponent = 1, exponent + 1
    digits.append(digit)
    return "".join(map(str, digits)), exponent


def _binary_of(x):
    """The binary format of a number: its own for NumPy's float16 and float32 scalars, double for the rest."""
    return _DOUBLE if isinstance(x, np.ndarray) else _BINARY.get(str(getattr(x, "dtype", "")), _DOUBLE)


def _as_float(x):
    """`x` as a Python float; the error NumPy gives for what is not a real number."""
    if isinstance(x, (str, bytes)):
        raise TypeError(f"must be real number, not {type(x).__name__}")
    return float(x)


def _digit_count(count, name):
    """An optional count of digits as a whole number, -1 for None."""
    if count is None:
        return -1
    if count < 0:
        raise ValueError(f"{name} must be >= 0")
    return count


def _nonfinite_or_mark(value, sign):
    """("inf" or "nan" with its sign, None) for a float that is not finite, else (None, the sign to write)."""
    if value != value:
        return "nan", None
    mark = "-" if _math.copysign(1.0, value) < 0 else "+" if sign else ""
    return (mark + "inf", None) if _math.isinf(value) else (None, mark)


def _trimmed(fraction, trim):
    """The digits after the decimal point with their point, after the trailing zeros `trim` says to drop."""
    if trim == "k":
        return "." + fraction
    fraction = fraction.rstrip("0")
    if trim == "-":
        return "." + fraction if fraction else ""
    return "." + (fraction or "0" if trim == "0" else fraction)


def _positional(value, binary, precision, unique, fractional, trim, sign, pad_left, pad_right, min_digits):
    """A float written without an exponent; the counts are whole numbers, -1 for none."""
    text, mark = _nonfinite_or_mark(value, sign)
    if text is not None:
        return text
    digits, exponent = _digits(abs(value), binary, unique, not fractional, precision, min_digits)
    if exponent >= 0:
        whole, fraction = digits[:exponent + 1].ljust(exponent + 1, "0"), digits[exponent + 1:]
    else:
        whole, fraction = "0", "0" * (-exponent - 1) + digits
    if trim == "k":
        wanted = min_digits if unique else precision
        fraction = fraction.ljust(wanted if fractional else wanted - len(whole), "0")
    tail = _trimmed(fraction, trim)
    if pad_right >= 0:
        tail = tail.ljust(pad_right + 1)
    return (mark + whole).rjust(pad_left) + tail


def _scientific(value, binary, precision, unique, trim, sign, pad_left, exp_digits, min_digits):
    """A float written as one digit, the rest and a power of ten; the counts are whole numbers, -1 for none."""
    text, mark = _nonfinite_or_mark(value, sign)
    if text is not None:
        return text
    digits, exponent = _digits(abs(value), binary, unique, True, precision + (precision >= 0),
                               min_digits + (min_digits >= 0))
    fraction = digits[1:]
    if trim == "k":
        fraction = fraction.ljust(min_digits if unique else precision, "0")
    tail = "." + fraction.rstrip("0") if trim == "-" and fraction else _trimmed(fraction, trim)
    width = 2 if exp_digits < 0 else _b.min(exp_digits, 5)
    power = (str(abs(exponent)) if exponent else "").zfill(width)
    return (mark + digits[0]).rjust(pad_left) + tail + "e" + "+-"[exponent < 0] + power


def _check_float_text(precision, unique, trim, min_digits):
    """Raise what NumPy raises for a bad combination of the arguments both float writers share."""
    if min_digits > 0 and precision > 0 and min_digits > precision:
        raise ValueError("min_digits must be less than or equal to precision")
    if trim not in ("k", ".", "0", "-"):
        raise TypeError("if supplied, trim must be 'k', '.', '0' or '-' found `%100s`" % (trim,))
    if not unique and precision < 0:
        raise TypeError("in non-unique mode `precision` must be supplied")


def format_float_positional(x, precision=None, unique=True, fractional=True, trim='k', sign=False, pad_left=None,
                            pad_right=None, min_digits=None):
    """The number written in full, without an exponent, as a string."""
    precision = _digit_count(precision, "precision")
    pad_left = _digit_count(pad_left, "pad_left")
    pad_right = _digit_count(pad_right, "pad_right")
    min_digits = _digit_count(min_digits, "min_digits")
    if not fractional and precision == 0:
        raise ValueError("precision must be greater than 0 if fractional=False")
    _check_float_text(precision, unique, trim, min_digits)
    return _positional(_as_float(x), _binary_of(x), precision, bool(unique), bool(fractional), trim, bool(sign),
                       pad_left, pad_right, min_digits)


def format_float_scientific(x, precision=None, unique=True, trim='k', sign=False, pad_left=None, exp_digits=None,
                            min_digits=None):
    """The number written as digits and a power of ten, as a string."""
    precision = _digit_count(precision, "precision")
    pad_left = _digit_count(pad_left, "pad_left")
    exp_digits = _digit_count(exp_digits, "exp_digits")
    min_digits = _digit_count(min_digits, "min_digits")
    _check_float_text(precision, unique, trim, min_digits)
    return _scientific(_as_float(x), _binary_of(x), precision, bool(unique), trim, bool(sign), pad_left, exp_digits,
                       min_digits)


# ---------------------------------------------------------------- how arrays are printed

_print_options = {"edgeitems": 3, "threshold": 1000, "floatmode": "maxprec", "precision": 8, "suppress": False,
                  "linewidth": 75, "nanstr": "nan", "infstr": "inf", "sign": "-", "formatter": None, "legacy": False,
                  "override_repr": None}


def _checked_options(**options):
    """The print options that were given (those not None), after NumPy's checks of them."""
    options = {key: value for key, value in options.items() if value is not None}
    if "suppress" in options:
        options["suppress"] = bool(options["suppress"])
    modes = ("fixed", "unique", "maxprec", "maxprec_equal")
    if options.get("floatmode", "fixed") not in modes:
        raise ValueError("floatmode option must be one of " + ", ".join(f'"{m}"' for m in modes))
    if options.get("sign", "-") not in ("-", "+", " "):
        raise ValueError("sign option must be one of ' ', '+', or '-'")
    if options.pop("legacy", False):
        raise NotImplementedError("party.numpy does not have NumPy's legacy printing modes")
    if "threshold" in options:
        if not isinstance(options["threshold"], _numbers.Number):
            raise TypeError("threshold must be numeric")
        if options["threshold"] != options["threshold"]:
            raise ValueError("threshold must be non-NAN, try sys.maxsize for untruncated representation")
    if "precision" in options:
        try:
            options["precision"] = _operator.index(options["precision"])
        except TypeError as e:
            raise TypeError("precision must be an integer") from e
    return options


def set_printoptions(precision=None, threshold=None, edgeitems=None, linewidth=None, suppress=None, nanstr=None,
                     infstr=None, formatter=None, sign=None, floatmode=None, *, legacy=None, override_repr=None):
    """Change how arrays are printed from now on; `formatter` and `override_repr` are set even when None."""
    given = _checked_options(precision=precision, threshold=threshold, edgeitems=edgeitems, linewidth=linewidth,
                             suppress=suppress, nanstr=nanstr, infstr=infstr, sign=sign, floatmode=floatmode,
                             legacy=legacy)
    _print_options.update(given, formatter=formatter, override_repr=override_repr)


def get_printoptions():
    """The options arrays are printed with now, as a dict."""
    return dict(_print_options)


@_contextlib.contextmanager
def printoptions(*args, **kwargs):
    """A `with` block that prints arrays with the given options and puts the old ones back after."""
    before = get_printoptions()
    set_printoptions(*args, **kwargs)
    try:
        yield get_printoptions()
    finally:
        _print_options.update(before)


def _rounded_to(x, binary):
    """The nearest float to `x` in a binary format, infinite when `x` is beyond its largest."""
    try:
        return _struct.unpack(binary[2], _struct.pack(binary[2], x))[0]
    except OverflowError:
        return _math.copysign(_math.inf, x)


def _float_writer(values, binary, options, sign):
    """The function that writes one float of an array, with the digits and width that suit all of `values`."""
    precision = _digit_count(None if options["floatmode"] == "unique" else options["precision"], "precision")
    fixed, plus = options["floatmode"] == "fixed", sign == "+"
    finite = [v for v in values if _math.isfinite(v)]
    sizes = [abs(v) for v in finite if v != 0]
    exponential = bool(sizes) and (
        _b.max(sizes) >= 10.0 ** _b.min(8, binary[3]) or not options["suppress"] and (
            _b.min(sizes) < _rounded_to(0.0001, binary) or _rounded_to(_b.max(sizes) / _b.min(sizes), binary) > 1000.0))
    unique, trim, min_digits, exp_size = not fixed, ".", -1, -1
    pad_left = pad_right = 0
    if finite and exponential:
        heads, _, powers = zip(*[_scientific(v, binary, precision, unique, "k" if fixed else ".", plus, -1, -1, -1)
                                 .partition("e") for v in finite])
        exp_size = _b.max(map(len, powers)) - 1
        precision = min_digits = _b.max(len(head.split(".")[1]) for head in heads)
        pad_left = _b.max(len(head.split(".")[0]) for head in heads)
        pad_right = exp_size + 2 + precision
        trim = "k"
    elif finite:
        parts = [_positional(v, binary, precision, unique, True, "k" if fixed else ".", plus, -1, -1, -1).split(".")
                 for v in finite]
        pad_left = _b.max(len(whole) for whole, _ in parts)
        pad_right = _b.max(len(fraction) for _, fraction in parts)
        if options["floatmode"] in ("fixed", "maxprec_equal"):
            precision = min_digits = pad_right
            trim = "k"
        else:
            min_digits = 0
    else:
        unique = True
    if sign == " " and not _b.any(_math.copysign(1.0, v) < 0 for v in finite):
        pad_left += 1
    if len(values) != len(finite):
        negative = sign != "-" or -_math.inf in values
        pad_left = _b.max(pad_left, len(_print_options["nanstr"]) - pad_right - 1,
                          len(_print_options["infstr"]) + negative - pad_right - 1)

    def write(v):
        if v != v:
            return ("+" * plus + _print_options["nanstr"]).rjust(pad_left + pad_right + 1)
        if _math.isinf(v):
            return (("-" if v < 0 else "+" * plus) + _print_options["infstr"]).rjust(pad_left + pad_right + 1)
        if exponential:
            return _scientific(v, binary, precision, unique, trim, plus, pad_left, exp_size, min_digits)
        return _positional(v, binary, precision, unique, True, trim, plus, pad_left, pad_right, min_digits)

    return write


def _int_writer(values, sign):
    """The function that writes one whole number of an array, as wide as the widest of `values`."""
    high, low = _b.max(values), _b.min(values)
    if sign == " " and low < 0:
        sign = "-"
    width = _b.max(len(str(high)) + (high >= 0 and sign in "+ "), len(str(low)))
    return lambda v: f"{v:{sign}{width}d}"


def _complex_writer(values, binary, options, sign):
    """The function that writes one complex number of an array: its real part, then its imaginary part and a j."""
    real = _float_writer([v.real for v in values], binary, options, sign)
    imag = _float_writer([v.imag for v in values], binary, options, "+")

    def write(v):
        i = imag(v.imag)
        return real(v.real) + i.rstrip() + "j" + " " * (len(i) - len(i.rstrip()))

    return write


def _edge_items(values, depth, edge):
    """A flat list of the elements in the first and last `edge` places of each axis of nested lists `depth` deep."""
    if depth == 0:
        return [values]
    if len(values) > 2 * edge:
        values = values[:edge] + values[-edge:]
    return [x for inner in values for x in _edge_items(inner, depth - 1, edge)]


_FORMATTER_KEYS = {"b": ("bool",), "i": ("int_kind", "int"), "u": ("int_kind", "int"), "f": ("float_kind", "float"),
                   "c": ("complex_kind", "complexfloat"), "S": ("str_kind", "numpystr"), "U": ("str_kind", "numpystr"),
                   "O": ("object",)}


def _times_written(a):
    """The function that gives the text of a date or a time among those of the array `a`: all as wide as the widest."""
    texts = [str(x) if a.dtype.kind == "M" or np.isnat(x) else str(x._v) for x in a.reshape(-1)]
    quoted = {t: f"'{t}'" if a.dtype.kind == "M" or t == "NaT" else t for t in texts}
    width = _b.max((len(q) for q in quoted.values()), default=0)
    return lambda x: (quoted[str(x)] if a.dtype.kind == "M" or np.isnat(x) else str(x._v)).rjust(width)


def _rows_written(write, options):
    """The function that gives the text of a field that is an array itself."""
    def rows(a, short):
        if not isinstance(a, np.ndarray) or not a.ndim:
            return write(a)
        edge = options["edgeitems"]
        if short and a.shape[0] > 2 * edge:
            parts = [rows(x, short) for x in a[:edge]] + ["..."] + [rows(x, short) for x in a[-edge:]]
        else:
            parts = [rows(x, short) for x in a]
        return "[" + ", ".join(parts) + "]"
    return lambda a: rows(a, np.size(a) > options["threshold"])


def _scalar_writer(a, summarised, options):
    """The function that gives the text of an element (given as a scalar) of an array whose elements are not native numbers."""
    kind = a.dtype.kind
    mine = None
    for key in ("all",) + _FORMATTER_KEYS.get(kind, ()) if options["formatter"] else ():
        mine = options["formatter"].get(key) or mine
    if mine is not None:
        return mine
    if a.dtype.names is not None:
        fields = []
        for n in a.dtype.names:
            part = a[n]
            write = _scalar_writer(part, summarised, options)
            fields.append(_rows_written(write, options) if a.dtype.fields[n][0].shape else write)

        def record(x):
            parts = [write(x[n]) for write, n in zip(fields, a.dtype.names)]
            return f"({parts[0]},)" if len(parts) == 1 else "(" + ", ".join(parts) + ")"
        return record
    if kind in "SU":
        return lambda x: repr(x.item() if isinstance(x, np.generic) else x)
    if kind in "mM":
        return _times_written(a)
    if kind == "O":
        return lambda x: "..." if x is a else f"list({x!r})" if type(x) is list else repr(x)
    if kind == "V":
        return str
    native = np._wide.to_native(a)
    flat = np.asarray(native.reshape(-1))
    if summarised and flat.size > options["threshold"]:
        flat = np.asarray(_edge_items(native.tolist(), native.ndim, options["edgeitems"]), dtype=native.dtype)
    one = _element_writer(flat, False, dict(options, formatter=None))
    texts = {}

    def number(x):
        x = x.item() if isinstance(x, np.generic) else x
        x = float(x) if isinstance(x, np.longdouble) else complex(x) if isinstance(x, np.clongdouble) else x
        if not texts:
            texts.update((repr(v), one((i,))) for i, v in enumerate(flat.tolist()))
        return texts[repr(x)]
    return number


def _record_text(x):
    """A record the way NumPy writes one."""
    a = np.asarray(x)
    formatter = {"float_kind": str, **(_print_options["formatter"] or {})}
    return _scalar_writer(a.reshape(1), False, dict(_print_options, formatter=formatter))(x)


def _element_writer(a, summarised, options):
    """The function that gives the text of the element of `a` at a tuple of whole-number indices."""
    if a.dtype._t == 14:
        write = _scalar_writer(a, summarised, options)
        return lambda index: write(a[index])
    kind = _kind(a)
    formatter = options["formatter"] or {}
    mine = None
    for key in ("all",) + _FORMATTER_KEYS.get(kind, ()):
        mine = formatter[key] if formatter.get(key) is not None else mine
    if mine is not None:
        return lambda index: mine(a[index])
    nested = a.tolist()
    values = _edge_items(nested, a.ndim, options["edgeitems"] if summarised else a.size)
    binary = _BINARY.get(str(a.dtype), _DOUBLE)
    if kind == "b":
        true = " True" if a.ndim else "True"
        write = lambda v: true if v else "False"
    elif kind in "iu":
        write = _int_writer(values, options["sign"])
    elif kind == "f":
        write = _float_writer(values, binary, options, options["sign"])
    elif kind == "c":
        write = _complex_writer(values, binary, options, options["sign"])
    else:
        write = repr

    def element(index):
        v = nested
        for i in index:
            v = v[i]
        return write(v)

    return element


def _add_word(text, line, word, width, indent):
    """(the finished lines, the line being written) after one more element, which may itself take several lines."""
    pieces = word.splitlines()
    longest = len(word) if len(pieces) == 1 else _b.max(len(piece) for piece in pieces)
    if len(line) + longest > width and len(line) > len(indent):
        text, line = text + line.rstrip() + "\n", indent
    hang = " " * len(line)
    line += word if len(pieces) == 1 else pieces[0]
    for piece in pieces[1:]:
        text, line = text + line.rstrip() + "\n", hang + piece
    return text, line + " " * (longest - len(pieces[-1])) if len(pieces) > 1 else line


_being_written = set()


def _array_text(a, options, separator, prefix):
    """The brackets-and-elements text of an array that has elements."""
    summarised = a.size > options["threshold"]
    element = _element_writer(np.asarray(a), summarised, options)
    edge, shape = options["edgeitems"], a.shape

    def block(index, indent, width):
        left = len(shape) - len(index)
        if left == 0:
            return element(index)
        n = shape[len(index)]
        cut = summarised and 2 * edge < n
        places = (list(range(edge)) + [None] + list(range(-edge, -1)) if cut else list(range(-n, -1))) + [-1]
        words = ["..." if i is None else block(index + (i,), indent + " ", width - 1) for i in places]
        if left > 1:
            return "[" + (separator.rstrip() + "\n" * (left - 1) + indent).join(words) + "]"
        limit = width - _b.max(len(separator.rstrip()), 1)
        text, line = "", indent
        for word in words[:-1]:
            text, line = _add_word(text, line, word, limit, indent)
            line += separator
        text, line = _add_word(text, line, words[-1], limit, indent)
        return "[" + (text + line)[len(indent):] + "]"

    return block((), " " * (len(prefix) + 1), options["linewidth"])


def array2string(a, max_line_width=None, precision=None, suppress_small=None, separator=' ', prefix='', *,
                 formatter=None, threshold=None, edgeitems=None, sign=None, floatmode=None, suffix='', legacy=None):
    """The array as text: its elements between square brackets, in rows that fit the line width."""
    options = dict(_print_options, **_checked_options(
        precision=precision, threshold=threshold, edgeitems=edgeitems, linewidth=max_line_width,
        suppress=suppress_small, sign=sign, formatter=formatter, floatmode=floatmode, legacy=legacy))
    options["linewidth"] -= len(suffix)
    if a.size == 0:
        return "[]"
    if a.dtype.kind != "O":
        return _array_text(a, options, separator, prefix)
    key = id(a), _threading.get_ident()
    if key in _being_written:           # an array of objects may contain itself
        return "..."
    _being_written.add(key)
    try:
        return _array_text(a, options, separator, prefix)
    finally:
        _being_written.discard(key)


def _short_dtype(d):
    """A dtype as an array's repr has it."""
    if d.names is not None:
        return str(d)
    return f"'{d}'" if d.kind in "SUV" or not d.isnative else d.name if d.name.isalnum() else f"'{d.name}'"


def array_repr(arr, max_line_width=None, precision=None, suppress_small=None):
    """The array as the text of an array(...) call, with its dtype and shape where the elements do not tell them."""
    if _print_options["override_repr"] is not None:
        return _print_options["override_repr"](arr)
    if max_line_width is None:
        max_line_width = _print_options["linewidth"]
    prefix = ("array" if type(arr) is np.ndarray else type(arr).__name__) + "("
    text = prefix + array2string(arr, max_line_width, precision, suppress_small, ', ', prefix, suffix=")")
    extras = []
    if (arr.size == 0 and arr.shape != (0,)) or arr.size > _print_options["threshold"]:
        extras.append(f"shape={arr.shape}")
    if str(arr.dtype) not in ("int64", "float64", "complex128", "bool") or arr.size == 0 or arr.dtype.char in "gG":
        extras.append(f"dtype={_short_dtype(arr.dtype)}")
    if not extras:
        return text + ")"
    extras = ", ".join(extras) + ")"
    last_line = len(text) + 1 - (text.rfind("\n") + 1)
    return text + "," + ("\n" + " " * len(prefix) if last_line + len(extras) + 1 > max_line_width else " ") + extras


def _scalar_float_text(value, binary, trim, sign=False):
    """A float the way NumPy writes one that stands alone: in full when its size is ordinary, else with an exponent."""
    if value == 0 or 1e-4 <= abs(value) < binary[4]:
        return _positional(value, binary, -1, True, True, trim, sign, -1, -1, -1)
    return _scientific(value, binary, -1, True, "-", sign, -1, -1, -1)


def array_str(a, max_line_width=None, precision=None, suppress_small=None):
    """The array as text, the way print shows it; an array with no dimensions reads as its one number."""
    if a.shape != ():
        return array2string(a, max_line_width, precision, suppress_small, ' ', "")
    kind, binary = _kind(a), _BINARY.get(str(a.dtype), _DOUBLE)
    if kind == "f":
        return _scalar_float_text(a.item(), binary, "0")
    if kind == "c":
        value = a.item()
        if value.real == 0 and _math.copysign(1.0, value.real) > 0:
            return _scalar_float_text(value.imag, binary, "-") + "j"
        imag = "+nan" if value.imag != value.imag else _scalar_float_text(value.imag, binary, "-", True)
        return "(" + _scalar_float_text(value.real, binary, "-") + imag + "j)"
    return str(a.item()) if kind in "biu" else str(a[()])
