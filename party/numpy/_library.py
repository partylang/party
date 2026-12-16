"""What stands below np.lib, np.emath and np.typing, and np.einsum_path."""
import builtins as _b
import itertools as _itertools
import math as _math
import types as _types
import typing as _typing

import party.numpy as np

from . import _files, _lib, _more, _records


def _space(name, **members):
    """A module of these names."""
    made = _types.ModuleType(f"party.numpy.{name}")
    made.__dict__.update(members, __all__=[n for n in members if not n.startswith("_")])
    return made


# ---------------------------------------------------------------- np.emath: real numbers whose answer may be complex

def _as_complex(x):
    """A complex copy, in complex64 where that holds it."""
    return x.astype(np.complex64 if x.dtype.char in "fbhBHF" else np.complex128)


def _opened(x):
    """x, as complex numbers when one is below zero."""
    x = np.asarray(x)
    return _as_complex(x) if np.any(np.isreal(x) & (x < 0)) else x


def _opened_beyond_one(x):
    x = np.asarray(x)
    return _as_complex(x) if np.any(np.isreal(x) & (np.abs(x) > 1)) else x


def _open(name, opened):
    def function(x):
        return getattr(np, name)(opened(x))
    function.__name__ = function.__qualname__ = name
    function.__doc__ = f"np.{name}, with a complex answer where there is no real one."
    return function


def logn(n, x):
    """The logarithm of x to the base n, complex where there is no real one."""
    x, n = _opened(x), _opened(n)
    return np.log(x) / np.log(n)


def power(x, p):
    """x to the power p, complex where there is no real answer."""
    x, p = _opened(x), np.asarray(p)
    return np.power(x, p * 1.0 if np.any(np.isreal(p) & (p < 0)) else p)


scimath = _space("lib.scimath", logn=logn, power=power, **{n: _open(n, _opened) for n in ("sqrt", "log", "log2", "log10")},
                 **{n: _open(n, _opened_beyond_one) for n in ("arccos", "arcsin", "arctanh")})


# ---------------------------------------------------------------- np.lib

stride_tricks = _space("lib.stride_tricks", as_strided=_more.as_strided, sliding_window_view=_more.sliding_window_view)
npyio = _space("lib.npyio", DataSource=_files.DataSource, NpzFile=_files.NpzFile)
array_utils = _space("lib.array_utils", byte_bounds=_more.byte_bounds, normalize_axis_index=_lib.normalize_axis_index, normalize_axis_tuple=_lib.normalize_axis_tuple)
mixins = _space("lib.mixins", NDArrayOperatorsMixin=_more.NDArrayOperatorsMixin)
format, recfunctions = _files.format, _records.recfunctions
NumpyVersion, Arrayterator = _more.NumpyVersion, _more.Arrayterator
tracemalloc_domain = 389047


def add_docstring(obj, docstring):
    """Gives an object that has no text one."""
    if getattr(obj, "__doc__", None):
        raise RuntimeError("already has a different docstring") if obj.__doc__ != docstring else None
    obj.__doc__ = docstring


def opt_func_info(func_name=None, signature=None):
    """The ufuncs and what their loops run on: one kind of machine."""
    import re
    found = {}
    for name in sorted(np._UFUNCS):
        if func_name is None or re.search(func_name, name):
            types = [t for t in np._UFUNCS[name].types if signature is None or re.search(signature, t)]
            if types:
                found[name] = {t: {"current": "NEON", "available": "baseline(NEON)"} for t in types}
    return found


introspect = _space("lib.introspect", opt_func_info=opt_func_info)

# ---------------------------------------------------------------- np.typing

_Scalar = _typing.TypeVar("_Scalar", bound=np.generic)
typing = _space("typing", ArrayLike=_typing.Any, DTypeLike=_typing.Any, NDArray=np.ndarray[tuple[_typing.Any, ...], np.dtype[_Scalar]],
                NBitBase=type("NBitBase", (), {"__module__": "numpy.typing"}))


# ---------------------------------------------------------------- np.einsum_path

def _room(letters, sizes):
    """How many elements an array with these dimensions has."""
    return _math.prod(sizes[x] for x in letters)


def _work(letters, summed, terms, sizes):
    """The multiplications and additions of one step."""
    return _room(letters, sizes) * (_b.max(1, terms - 1) + (1 if summed else 0))


def _joined(places, terms, output):
    """Terms after those at `places` became one: (what it keeps, the terms then, the letters summed over, all its letters)."""
    touched = set().union(*(terms[i] for i in places))
    rest = [t for i, t in enumerate(terms) if i not in places]
    keeps = touched & output.union(*rest)
    return keeps, [*rest, keeps], touched - keeps, touched


def _best_order(terms, output, sizes, limit):
    """The order of steps with the least work, out of all there are."""
    ways = [(0, [], terms)]
    for step in range(len(terms) - 1):
        longer = []
        for cost, path, left in ways:
            for pair in _itertools.combinations(range(len(terms) - step), 2):
                keeps, after, summed, touched = _joined(pair, left, output)
                if _room(keeps, sizes) <= limit:
                    longer.append((cost + _work(touched, summed, 2, sizes), [*path, pair], after))
        if not longer:
            return _b.min(ways, key=lambda w: w[0])[1] + [tuple(range(len(terms) - step))]
        ways = longer
    return _b.min(ways, key=lambda w: w[0])[1]


def _quick_order(terms, output, sizes, limit):
    """An order of steps found by always taking the pair that removes the most elements."""
    if len(terms) <= 2:
        return [tuple(range(len(terms)))]
    _, _, summed, touched = _joined(range(len(terms)), terms, output)
    at_once, spent, path = _work(touched, summed, len(terms), sizes), 0, []

    def weighed(pair):
        keeps, after, summed, touched = _joined(pair, terms, output)
        room, cost = _room(keeps, sizes), _work(touched, summed, 2, sizes)
        if room > limit or spent + cost > at_once:
            return None
        return (room - _b.sum(_room(terms[i], sizes) for i in pair), cost), pair, after

    pairs, known = _itertools.combinations(range(len(terms)), 2), []
    for _ in range(len(terms) - 1):
        known += [w for w in (weighed(p) for p in pairs if not terms[p[0]].isdisjoint(terms[p[1]])) if w]
        if not known:
            known = [w for w in map(weighed, _itertools.combinations(range(len(terms)), 2)) if w]
            if not known:
                path.append(tuple(range(len(terms))))
                break
        (_, cost), taken, after = _b.min(known, key=lambda w: w[0])
        others, (low, high) = [], taken
        for weight, (x, y), then in known:              # the pairs that stay possible, with their new places
            if x not in taken and y not in taken:
                then = [t for i, t in enumerate(then) if i not in (low - (low > x) - (low > y), high - (high > x) - (high > y))]
                then.insert(-1, after[-1])
                others.append((weight, (x - (x > low) - (x > high), y - (y > low) - (y > high)), then))
        known, terms = others, after
        pairs = [(i, len(terms) - 1) for i in range(len(terms) - 1)]
        path.append(taken)
        spent += cost
    return path


def einsum_path(*operands, optimize="greedy", einsum_call=False):
    """(the steps in which einsum would best join these operands, a text that tells of them)."""
    how, limit = "greedy" if optimize is True else False if optimize is None else optimize, None
    given = not (how is False or isinstance(how, str)) and len(how) and how[0] == "einsum_path"
    if not (how is False or isinstance(how, str) or given):
        if len(how) != 2 or not isinstance(how[0], str) or not isinstance(how[1], (int, float)):
            raise TypeError(f"Did not understand the path: {how}")
        how, limit = how[0], int(how[1])
    arrays, labels, output = _lib._einsum_plan(operands)
    letters = {}
    for x in _itertools.chain(*labels, output):
        letters.setdefault(x, x if isinstance(x, str) else chr(ord("A") + len(letters)))
    labels, output = ["".join(letters[x] for x in term) for term in labels], "".join(letters[x] for x in output)
    sizes = {}
    for k, (a, term) in enumerate(zip(arrays, labels)):
        for x, n in zip(term, a.shape):
            if sizes.get(x, 1) != 1 and n not in (1, sizes[x]):
                raise ValueError(f"Size of label {x!r} for operand {k} ({sizes[x]}) does not match previous terms ({n}).")
            sizes[x] = n if sizes.get(x, 1) == 1 else sizes[x]
    terms, out, words = [set(t) for t in labels], set(output), list(labels)
    limit = _b.max(_room(t, sizes) for t in (*labels, output)) if limit is None else limit
    if given:
        path = list(how[1:])
    elif how is False or len(terms) < 3 or set(sizes) == out:
        path = [tuple(range(len(terms)))]
    elif how in ("greedy", "optimal"):
        path = (_quick_order if how == "greedy" else _best_order)(terms, out, sizes, limit)
    else:
        raise KeyError("Path name %s not found", how)
    steps, left = [], terms
    for k, places in enumerate(path):
        places = tuple(sorted(places, reverse=True))
        keeps, left, summed, touched = _joined(places, left, out)
        taken = [words.pop(i) for i in places]
        words.append(output if k == len(path) - 1 else "".join(sorted(keeps, key=lambda x: (sizes[x], x))))
        steps.append((_work(touched, summed, len(places), sizes), len(touched), _room(keeps, sizes), ",".join(taken) + "->" + words[-1], ",".join(words)))
    if len(words) != 1:
        raise RuntimeError(f"Invalid einsum_path is specified: {len(words) - 1} more operands has to be contracted.")
    plain = _work(sizes, _b.sum(len(set(t)) for t in labels) > len(sizes), len(labels), sizes)
    best = _b.sum(s[0] for s in steps) + 1
    text = [f"  Complete contraction:  {','.join(labels)}->{output}", f"         Naive scaling:  {len(sizes)}", f"     Optimized scaling:  {_b.max(s[1] for s in steps)}",
            f"      Naive FLOP count:  {plain:.3e}", f"  Optimized FLOP count:  {best:.3e}", f"   Theoretical speedup:  {plain / best:3.3f}",
            f"  Largest intermediate:  {_b.max(s[2] for s in steps):.3e} elements", "-" * 74, f"{'scaling':>6} {'current':>24} {'remaining':>40}", "-" * 74,
            *(f"{s[1]:4d}    {s[3]:>24} {s[4] + '->' + output:>40}" for s in steps)]
    return ["einsum_path", *path], "\n".join(text)
