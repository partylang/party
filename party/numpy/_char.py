"""np.char: np.strings under its older name, and the class of arrays of text."""
import builtins as _b

import party.numpy as np

from . import _strings, _wide
from ._strings import *            # noqa: F403
from ._strings import _called, _as_text

__all__ = [*(n for n in _strings.__all__ if n != "slice"), "join", "split", "rsplit", "splitlines", "compare_chararrays", "array", "asarray", "chararray"]

_COMPARE = {"==": "equal", "!=": "not_equal", "<": "less", "<=": "less_equal", ">": "greater", ">=": "greater_equal"}


def compare_chararrays(a1, a2, cmp, rstrip):
    """Two arrays of text compared, without the blanks at the end when `rstrip`."""
    a1, a2 = np.asarray(a1), np.asarray(a2)
    if cmp not in _COMPARE:
        raise ValueError("comparison must be '==', '!=', '<', '>', '<=', '>='")
    if a1.dtype.kind not in "SU" or a2.dtype.kind not in "SU":
        raise TypeError("comparison of non-string arrays")
    return getattr(np, _COMPARE[cmp])(*(_strings.rstrip(a) if rstrip else a for a in (a1, a2)))


def _compares(sign):
    def compare(x1, x2):
        return compare_chararrays(x1, x2, sign, True)
    compare.__name__ = compare.__qualname__ = _COMPARE[sign]
    compare.__doc__ = f"x1 {sign} x2, not counting the blanks at the end."
    return compare


equal, not_equal, less, less_equal, greater, greater_equal = map(_compares, _COMPARE)


def multiply(a, i):
    """Each element so many times one after the other."""
    try:
        return _strings.multiply(a, i)
    except TypeError:
        raise ValueError("Can only multiply by integers") from None


def partition(a, sep):
    """The three parts of each element, along a new last dimension."""
    return np.stack(_strings.partition(a, sep), axis=-1)


def rpartition(a, sep):
    """The three parts of each element, split at the last separator, along a new last dimension."""
    return np.stack(_strings.rpartition(a, sep), axis=-1)


def join(sep, seq):
    """The letters of each element of seq with a separator between them."""
    return _as_text(_called(sep, "join", seq), seq)


def split(a, sep=None, maxsplit=None):
    """The lists that str.split makes of the elements."""
    return _in_lists(a, "split", sep, maxsplit)


def rsplit(a, sep=None, maxsplit=None):
    """The lists that str.rsplit makes of the elements."""
    return _in_lists(a, "rsplit", sep, maxsplit)


def _in_lists(a, method, sep, most):
    a = np.asarray(a)
    values = [getattr(t, method)(*((sep,) if most is None else (sep, int(most)))) for t in _wide.elements(a)]
    return _wide.packed(values, a.shape, np.dtype(object))


def splitlines(a, keepends=None):
    """The lists that str.splitlines makes of the elements."""
    return _called(a, "splitlines", *(() if keepends is None else (keepends,)))


class chararray(np.ndarray):
    """An array of text whose operators and methods are those of text."""

    def __new__(cls, shape, itemsize=1, unicode=False, buffer=None, offset=0, strides=None, order="C"):
        fill = buffer if isinstance(buffer, str) else None
        dtype = np.dtype(f"{'U' if unicode else 'S'}{int(itemsize)}")
        more = {} if buffer is None or fill is not None else {"buffer": buffer, "offset": offset, "strides": strides}
        self = np.ndarray.__new__(cls, shape, dtype, order=order, **more)
        if fill is not None:
            self[...] = fill
        return self

    def __array_finalize__(self, obj):
        if self.dtype.char not in "VSUbc":
            raise ValueError("Can only create a chararray from string data.")

    def __array_wrap__(self, arr, context=None, return_scalar=False):
        return arr.view(type(self)) if arr.dtype.char in "SUbc" else arr

    def __getitem__(self, index):
        value = np.ndarray.__getitem__(self, index)
        return value.rstrip() if isinstance(value, np.character) else value

    def __eq__(self, other):
        return equal(self, other)

    def __ne__(self, other):
        return not_equal(self, other)

    def __lt__(self, other):
        return less(self, other)

    def __le__(self, other):
        return less_equal(self, other)

    def __gt__(self, other):
        return greater(self, other)

    def __ge__(self, other):
        return greater_equal(self, other)

    def __add__(self, other):
        return add(self, other)                             # noqa: F405

    def __radd__(self, other):
        return add(other, self)                             # noqa: F405

    def __mul__(self, i):
        return asarray(multiply(self, i))

    __rmul__ = __mul__

    def __mod__(self, i):
        return asarray(_strings.mod(self, i))

    def __rmod__(self, other):
        return NotImplemented

    def argsort(self, axis=-1, kind=None, order=None, *, stable=None, descending=None):
        return np.asarray(self).view(np.ndarray).argsort(axis, kind, order, stable=stable, descending=descending)


def _method(name, text):
    """A method of chararray that is the function of the same name; `text`: its answer is text."""
    def method(self, *args, **kwargs):
        answer = globals()[name](self, *args, **kwargs)
        return asarray(answer) if text else answer
    method.__name__ = method.__qualname__ = name
    return method


for _name in ("capitalize", "center", "expandtabs", "ljust", "lower", "partition", "rjust", "rpartition", "swapcase", "title", "translate", "upper", "zfill"):
    setattr(chararray, _name, _method(_name, True))
for _name in ("count", "decode", "encode", "endswith", "find", "index", "isalnum", "isalpha", "isdigit", "islower", "isspace", "istitle", "isupper", "join", "lstrip",
              "rfind", "rindex", "rsplit", "rstrip", "split", "splitlines", "startswith", "strip", "isnumeric", "isdecimal"):
    setattr(chararray, _name, _method(_name, False))


def _replace(self, old, new, count=None):
    return _strings.replace(self, old, new, -1 if count is None else count)


chararray.replace = _replace


def array(obj, itemsize=None, copy=True, unicode=None, order=None):
    """A chararray of text, of a list of it, or of an array."""
    if isinstance(obj, (bytes, str)):
        unicode = isinstance(obj, str) if unicode is None else unicode
        itemsize = len(obj) if itemsize is None else itemsize
        if not itemsize:
            return np.asarray(obj).reshape(1)[:0].view(chararray)
        rows = [obj[:itemsize]] * (len(obj) // itemsize)            # NumPy fills every element with the start of the text
        return np.array(rows, dtype=f"{'U' if unicode else 'S'}{itemsize}", order=order).view(chararray)
    if isinstance(obj, (list, tuple)):
        obj = np.asarray(obj)
    if isinstance(obj, np.ndarray) and obj.dtype.kind in "SU":
        obj = obj if isinstance(obj, chararray) else obj.view(chararray)
        have = obj.itemsize // (4 if obj.dtype.kind == "U" else 1)
        size = have if itemsize is None else int(itemsize)
        kind = obj.dtype.kind if unicode is None else "U" if unicode else "S"
        if order is not None:
            obj = np.asarray(obj, order=order).view(chararray)
        return obj.astype(f"{kind}{size}") if copy or size != have or kind != obj.dtype.kind else obj
    if isinstance(obj, np.ndarray) and obj.dtype.kind == "O" and itemsize is None:
        obj = obj.tolist()
    return np.array(obj, dtype=f"{'U' if unicode else 'S'}{'' if itemsize is None else int(itemsize)}", order=order, subok=True).view(chararray)


def asarray(obj, itemsize=None, unicode=None, order=None):
    """A chararray, of obj's own memory where that can be."""
    return array(obj, itemsize, copy=False, unicode=unicode, order=order)
