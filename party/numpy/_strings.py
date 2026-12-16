"""np.strings: the methods of Python's text for every element of arrays of text."""
import builtins as _b

import party.numpy as np
from party.numpy import add, equal, greater, greater_equal, less, less_equal, not_equal

from . import _wide

_FAR = 2 ** 63 - 1

__all__ = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "add", "multiply", "isalpha", "isdigit", "isspace", "isalnum", "islower",
           "isupper", "istitle", "isdecimal", "isnumeric", "str_len", "find", "rfind", "index", "rindex", "count", "startswith", "endswith", "lstrip", "rstrip",
           "strip", "replace", "expandtabs", "center", "ljust", "rjust", "zfill", "partition", "rpartition", "slice", "upper", "lower", "swapcase",
           "capitalize", "title", "mod", "decode", "encode", "translate"]


def _texts(name, a):
    """An array of text; a TypeError for anything else."""
    a = np.asanyarray(a)
    if a.dtype.kind not in "SU":
        raise np._UFuncTypeError(f"ufunc '{name}' did not contain a loop with signature matching types {type(a.dtype)!r} -> None".replace("party.numpy", "numpy"))
    return a


def _spread(*operands):
    """(the shape of all together, the elements of each in row order)."""
    arrays = [np.asarray(x) for x in operands]
    dims = np.broadcast_shapes(*(a.shape for a in arrays))
    return dims, [_wide.elements(np.broadcast_to(a, dims).copy()) if a.shape != dims else _wide.elements(a) for a in arrays]


def _plain(values, dims, dtype):
    """Numbers or truths in a shape; a single one as a scalar."""
    out = np.array(values, dtype=dtype).reshape(dims)
    return out if dims else out[()]


def _sized(values, dims, like, size=None, scalar=True):
    """Texts as an array of the kind of `like`, with room for the longest, or for `size` letters."""
    size = _b.max((len(v) for v in values), default=0) or 1 if size is None else size
    out = _wide.packed(values, dims, np.dtype(f"{like.dtype.kind}{size}"))
    if isinstance(like, np.ndarray) and type(like) is not np.ndarray:
        out = out.view(type(like))
    return out if dims or not scalar else out[()]


def _like(a, text):
    """A letter or a piece of text as what an element of a is."""
    text = np.asanyarray(text)
    return text.astype(a.dtype.kind) if text.dtype.kind != a.dtype.kind else text


def _whole(x, name):
    x = np.asanyarray(x)
    if x.dtype.kind not in "iu":
        raise TypeError(f"unsupported type {x.dtype} for operand '{name}'")
    return x


# ---------------------------------------------------------------- questions

def _asks(method, only_text=False):
    def ask(x, /):
        a = _texts(method, x)
        if only_text and a.dtype.kind == "S":
            raise np._UFuncTypeError(f"ufunc '{method}' did not contain a loop with signature matching types {type(a.dtype)!r} -> None".replace("party.numpy", "numpy"))
        dims, [texts] = _spread(a)
        return _plain([getattr(t, method)() for t in texts], dims, bool)
    ask.__name__ = ask.__qualname__ = method
    ask.__doc__ = f"Whether each element {method[:2]} {method[2:]}, as str.{method} says it."
    return ask


isalpha, isdigit, isspace, isalnum, islower, isupper, istitle = map(_asks, ("isalpha", "isdigit", "isspace", "isalnum", "islower", "isupper", "istitle"))
isdecimal, isnumeric = _asks("isdecimal", True), _asks("isnumeric", True)


def str_len(x, /):
    """How many letters, or bytes, each element has."""
    dims, [texts] = _spread(_texts("str_len", x))
    return _plain([len(t) for t in texts], dims, np.int64)


def _seeks(method, dtype):
    def seek(a, sub, start=0, end=None):
        a = _texts(method, a)
        dims, columns = _spread(a, _like(a, sub), start, _FAR if end is None else end)
        return _plain([getattr(t, method)(s, i, j) for t, s, i, j in zip(*columns)], dims, dtype)
    seek.__name__ = seek.__qualname__ = method
    seek.__doc__ = f"str.{method} of each element, between start and end."
    return seek


find, rfind, index, rindex, count = (_seeks(n, np.int64) for n in ("find", "rfind", "index", "rindex", "count"))
startswith, endswith = _seeks("startswith", bool), _seeks("endswith", bool)


# ---------------------------------------------------------------- the same room as before

def _changes(method):
    def change(a):
        a = np.asarray(a)
        if a.dtype.kind not in "SU":
            raise TypeError("string operation on non-string array")
        dims, [texts] = _spread(a)
        return _wide.packed([getattr(t, method)() for t in texts], dims, a.dtype)
    change.__name__ = change.__qualname__ = method
    change.__doc__ = f"str.{method} of each element."
    return change


upper, lower, swapcase, capitalize, title = map(_changes, ("upper", "lower", "swapcase", "capitalize", "title"))


def _strips(method):
    def cut(a, chars=None):
        a = _texts(method, a)
        dims, columns = _spread(a) if chars is None else _spread(a, _like(a, chars))
        return _sized([getattr(t[0], method)(*t[1:]) for t in zip(*columns)], dims, a, a.itemsize // (4 if a.dtype.kind == "U" else 1))
    cut.__name__ = cut.__qualname__ = method
    cut.__doc__ = f"str.{method} of each element."
    return cut


lstrip, rstrip, strip = map(_strips, ("lstrip", "rstrip", "strip"))


def translate(a, table, deletechars=None):
    """Each element with its letters exchanged by a table."""
    a = np.asarray(a)
    dims, [texts] = _spread(a)
    more = (deletechars,) if deletechars is not None and a.dtype.kind == "S" else ()
    return _wide.packed([t.translate(table, *more) for t in texts], dims, a.dtype)


def slice(a, start=None, stop=np._NoValue, step=None, /):
    """text[start:stop:step] of each element."""
    if stop is np._NoValue:
        start, stop = None, start
    step = _whole(1 if step is None else step, "step")
    if np.any(step == 0):
        raise ValueError("slice step cannot be zero")
    a = _texts("_slice", a)
    given = [np.asarray(0 if x is None else x) for x in (start, stop)]
    dims, (texts, first, last, by) = _spread(a, *given, step)
    out = [t[_b.slice(None if start is None else i, None if stop is None else j, k)] for t, i, j, k in zip(texts, first, last, by)]
    return _sized(out, dims, a, a.itemsize // (4 if a.dtype.kind == "U" else 1))


# ---------------------------------------------------------------- room for the longest

def multiply(a, i):
    """Each element so many times one after the other."""
    a, i = np.asanyarray(a), np.asanyarray(i)
    if i.dtype.kind not in "iu":
        raise TypeError(f"unsupported type {i.dtype} for operand 'i'")
    dims, (texts, times) = _spread(_texts("multiply", a), i)
    if _b.any(n > 0 and len(t) > _FAR // n for t, n in zip(texts, times)):
        raise OverflowError("Overflow encountered in string multiply")
    return _sized([t * n for t, n in zip(texts, times)], dims, a)


def _justs(method):
    def just(a, width, fillchar=" "):
        width, a, fillchar = _whole(width, "width"), _texts(method, a), np.asanyarray(fillchar)
        if np.any(str_len(fillchar) != 1):
            raise TypeError("The fill character must be exactly one character long")
        dims, (texts, widths, letters) = _spread(a, width, fillchar.astype(a.dtype.kind))
        room = _b.max((*map(len, texts), *widths))
        return _sized([getattr(t, method)(w, c) for t, w, c in zip(texts, widths, letters)], dims, a, room)
    just.__name__ = just.__qualname__ = method
    just.__doc__ = f"str.{method} of each element."
    return just


center, ljust, rjust = map(_justs, ("center", "ljust", "rjust"))


def zfill(a, width):
    """Each element with zeros before it, after its sign, up to a width."""
    width, a = _whole(width, "width"), _texts("zfill", a)
    dims, (texts, widths) = _spread(a, width)
    return _sized([t.zfill(w) for t, w in zip(texts, widths)], dims, a, _b.max((*map(len, texts), *widths)))


def expandtabs(a, tabsize=8):
    """Each element with spaces for its tabs."""
    a = _texts("expandtabs", a)
    dims, (texts, sizes) = _spread(a, tabsize)
    return _sized([t.expandtabs(n) for t, n in zip(texts, sizes)], dims, a, scalar=False)


def replace(a, old, new, count=-1):
    """Each element with one piece of text exchanged for another, at most `count` times."""
    count, a = _whole(count, "count"), _texts("replace", a)
    dims, columns = _spread(a, _like(a, old), _like(a, new), count)
    return _sized([t.replace(x, y, n) for t, x, y, n in zip(*columns)], dims, a)


def _parts(method):
    def part(a, sep):
        a = _texts(method, a)
        sep = _like(a, sep)
        if np.any(str_len(sep) == 0):
            raise ValueError("empty separator")
        dims, columns = _spread(a, sep)
        rows = [getattr(t, method)(s) for t, s in zip(*columns)]
        sizes = [_b.max((len(r[k]) for r in rows), default=0) for k in range(3)]
        sizes[1] = _b.max(sizes[1], 1)
        return tuple(_sized([r[k] for r in rows], dims, a, sizes[k], scalar=False) for k in range(3))
    part.__name__ = part.__qualname__ = method
    part.__doc__ = f"The three parts that str.{method} makes of each element, as three arrays."
    return part


partition, rpartition = map(_parts, ("partition", "rpartition"))


# ---------------------------------------------------------------- through Python objects

def _called(a, method, *more):
    """An array of objects: a method of each element, whose arguments may be arrays."""
    a = np.asarray(a)
    if a.dtype.kind not in "SU":
        raise TypeError("string operation on non-string array")
    dims, columns = _spread(a, *more)
    return _wide.packed([getattr(t[0], method)(*t[1:]) for t in zip(*columns)], dims, np.dtype(object))


def _as_text(objects, like):
    """An array of objects as text of the kind of `like`."""
    like = np.asarray(like)
    if not objects.size:
        return objects.astype(like.dtype)
    found = np.asarray(objects.tolist())
    size = found.itemsize // (4 if found.dtype.kind == "U" else 1)
    return found.astype(f"{like.dtype.kind}{size}")


def mod(a, values):
    """Each element with values put in its places by %."""
    a = np.asarray(a)
    if isinstance(values, dict):                    # the values for every element
        return _as_text(_wide.packed([t % values for t in _wide.elements(a)], a.shape, np.dtype(object)), a)
    return _as_text(_called(a, "__mod__", values), a)


def decode(a, encoding=None, errors=None):
    """Bytes as text."""
    return _as_text(_called(a, "decode", *(x for x in (encoding, errors) if x is not None)), np.str_(""))


def encode(a, encoding=None, errors=None):
    """Text as bytes."""
    return _as_text(_called(a, "encode", *(x for x in (encoding, errors) if x is not None)), np.bytes_(b""))
