"""What every ufunc of party.numpy tells of itself and can do beside being called (reduce, accumulate, reduceat, outer, at),
and the ufuncs that have no loop in _front.py: divmod, frexp, matmul, gcd ... and those that np.frompyfunc makes.
"""
import builtins as _b
import ctypes as _ct
import functools as _functools
import math as _math
import operator as _operator
import warnings as _warnings

import party.numpy as np

from . import _lib, _wide

_NoValue = np._NoValue

# ---------------------------------------------------------------- the loops NumPy has

_GROUPS = {"i": "bBhHiIlLqQ", "e": "efd", "f": "efdg", "n": "fd", "c": "FDG"}
_COMPARE = "? i qQ->? Qq->? f c MM->? mm->? OO->? OO->O"
_ONE_FLOAT, _TWICE, _AGAIN = "f O", "e f c O", "e n c O"
_WHOLE, _NUMBERS, _PRODUCTS = "i O", "i f c O", "? i f c O"
_LOOPS = {
    "absolute": "? i f m c O", "add": "? i f c Mm->M mm->m mM->M O", "subtract": "i f c Mm->M mm->m MM->m O",
    "multiply": "? i f c mq->m qm->m md->m dm->m O", "divide": "f c mq->m md->m mm->d O", "floor_divide": "i f mq->m md->m mm->q O",
    "remainder": "i f mm->m O", "divmod": "i f mm->qm", "power": "i e f c O", "float_power": "dd->d gg->g DD->D GG->G", "fmod": "i f O",
    "arctan2": "f O", "hypot": "f O", "copysign": "f", "nextafter": "f", "heaviside": "f", "logaddexp": "f", "logaddexp2": "f", "spacing": "f",
    "ldexp": "ei->e fi->f el->e fl->f di->d dl->d gi->g gl->g", "frexp": "e->ei f->fi d->di g->gi", "modf": "f",
    "negative": "i f m c O", "positive": "i f m c O", "sign": "i f m->d c O", "conjugate": _NUMBERS, "square": _NUMBERS, "reciprocal": _NUMBERS,
    "invert": "? i O", "fabs": _ONE_FLOAT, "cbrt": "e f O", "bitwise_count": "b->B B->B h->B H->B i->B I->B l->B L->B q->B Q->B O",
    "isnan": "? i f c m M", "isinf": "? i f c m M", "isfinite": "? i f c m M", "isnat": "M->? m->?", "signbit": "f",
    "logical_and": "? i f c OO->O", "logical_or": "? i f c OO->O", "logical_xor": "? i f c OO->O", "logical_not": "? i f c O->O",
    "sin": "f c O", "cos": "f c O", "exp": "e n g c O", "log": "e n g c O", "sqrt": "e n g c O", "rint": "e n g c O",
    "deg2rad": _ONE_FLOAT, "rad2deg": _ONE_FLOAT, "degrees": _ONE_FLOAT, "radians": _ONE_FLOAT,
    **dict.fromkeys(("equal", "not_equal", "less", "less_equal", "greater", "greater_equal"), _COMPARE),
    **dict.fromkeys(("floor", "ceil", "trunc"), "? i e n g O"),
    **dict.fromkeys(("maximum", "minimum"), "? i f c mm->m MM->M O"), **dict.fromkeys(("fmax", "fmin"), "? i f c mm->m MM->M O"),
    **dict.fromkeys(("bitwise_and", "bitwise_or", "bitwise_xor"), "? i O"), **dict.fromkeys(("left_shift", "right_shift", "gcd", "lcm"), _WHOLE),
    **dict.fromkeys(("matmul", "matvec", "vecmat", "vecdot"), _PRODUCTS),
    **dict.fromkeys(("arccos", "arccosh", "arcsin", "arcsinh", "arctan", "arctanh", "cosh", "exp2", "expm1", "log10", "log1p", "log2", "sinh", "tan", "tanh"), _TWICE)}
_TRUTH = {"isnan", "isinf", "isfinite", "signbit", "logical_and", "logical_or", "logical_xor", "logical_not", "equal", "not_equal", "less", "less_equal", "greater",
          "greater_equal"}


@_functools.lru_cache(None)
def loops(name, nin, nout):
    """The kinds of element a ufunc takes and gives, one text for each loop."""
    if name not in _LOOPS:
        return ["O" * nin + "->" + "O" * nout]
    found = []
    for word in _LOOPS[name].split():
        if "->" in word:
            found.append(word)
            continue
        for kind in _GROUPS.get(word, word):
            found.append(kind * nin + "->" + ("?" if name in _TRUTH else kind) * nout)
    return found


_SIGNATURES = {"matmul": "(n?,k),(k,m?)->(n?,m?)", "matvec": "(m,n),(n)->(m)", "vecmat": "(n),(n,m)->(m)", "vecdot": "(n),(n)->()"}
_IDENTITY = {"add": 0, "multiply": 1, "logical_and": True, "logical_or": False, "logical_xor": False, "bitwise_and": -1, "bitwise_or": 0, "bitwise_xor": 0,
             "hypot": 0, "gcd": 0, "logaddexp": -_math.inf, "logaddexp2": -_math.inf}
_ANY_ORDER = {"add", "multiply", "logical_and", "logical_or", "logical_xor", "bitwise_and", "bitwise_or", "bitwise_xor", "hypot", "gcd", "lcm", "logaddexp",
              "logaddexp2", "maximum", "minimum", "fmax", "fmin"}


def _told(name, usual):
    """Something a ufunc made here keeps with the Python function that does its work."""
    return property(lambda self: getattr(self._python, name, usual))


def _signature(self):
    """What inspect.signature shows."""
    import inspect
    names = ["x"] if self.nin == 1 else [f"x{i + 1}" for i in range(self.nin)]
    usual = inspect.Parameter
    params = [usual(n, usual.POSITIONAL_ONLY) for n in names]
    params.append(usual("out", usual.POSITIONAL_OR_KEYWORD, default=None if self.nout == 1 else (None,) * self.nout))
    more = {"axes": _NoValue, "axis": _NoValue, "keepdims": False} if self.signature is not None else {"where": True}
    more.update(casting="same_kind", order="K", dtype=None, subok=True, signature=None)
    return inspect.Signature(params + [usual(k, usual.KEYWORD_ONLY, default=v) for k, v in more.items()])


# ---------------------------------------------------------------- complex numbers, by their halves

def _complex_of(re, im, like):
    """Complex numbers of two halves, of the dtype of `like`."""
    out = np._new(like.shape, like.dtype)
    out.real, out.imag = re, im
    return out if like.shape else out[()]


def _scaled_log(scale):
    """A logarithm to another base: the natural one, each half times a number."""
    def work(z):
        found = np.log(z)
        half = found.real.dtype.type(scale)
        return _complex_of(found.real * half, found.imag * half, z)
    return work


def _exp2(z):
    half = z.real.dtype.type(0.6931471805599453)
    return np.exp(_complex_of(z.real * half, z.imag * half, np.asarray(z)))


def _log1p(z):
    more = z.real + 1
    return _complex_of(np.log(np.hypot(more, z.imag)), np.arctan2(z.imag, more), z)


def _of_c(name, half):
    """A function of the C library for the halves of complex numbers; the ufunc rounds float32 another way."""
    if half.itemsize == 8:
        return getattr(np, name)
    f = getattr(_ct.CDLL(None), name + "f")
    f.restype, f.argtypes = _ct.c_float, [_ct.c_float]
    return lambda a: np.array([f(x) for x in a.reshape(-1).tolist()], dtype=half).reshape(a.shape)


def _expm1(z):
    re, im = np.asarray(z.real), np.asarray(z.imag)
    sin, cos = (_of_c(name, re.dtype) for name in ("sin", "cos"))
    a = sin(im / 2)
    return _complex_of(_fused(np.expm1(re), cos(im), -(2 * a * a)), np.exp(re) * sin(im), np.asarray(z))


def _fused(x, y, z):
    """x * y + z rounded once, as the machine does it where C code has both in one expression."""
    x, y, z = np.broadcast_arrays(x, y, z)
    made = [_math.fma(a, b, c) if c == c and abs(c) != _math.inf and abs(a * b) != _math.inf else a * b + c for a, b, c in
            zip(x.reshape(-1).tolist(), y.reshape(-1).tolist(), z.reshape(-1).tolist())]
    return np.array(made, dtype=np.float64).astype(x.dtype).reshape(x.shape)


def _whole_reciprocal(a):
    """1 / a cut off to a whole number; by 0 the largest one, cut to the size."""
    if a.dtype.kind == "b":
        a = a.astype(np.int8)
    size, signed = a.dtype.itemsize, a.dtype.kind == "i"
    if np.any(a == 0):
        with np.errstate(over="ignore"):
            np.divide(1.0, np.asarray(a).astype(np.float64))        # which tells of it
    top = np.iinfo(a.dtype).max if size >= 4 else -1 if signed else np.iinfo(a.dtype).max
    return np.where(a == 0, np.array(top, dtype=a.dtype), np.where(a == 1, 1, np.where(a == -1, -1, 0) if signed else 0).astype(a.dtype))[()]


def _reciprocal(z):
    with np.errstate(all="ignore"):
        re, im = np.asarray(z.real), np.asarray(z.imag)
        flat = np.abs(im) <= np.abs(re)
        large, small = np.where(flat, re, im), np.where(flat, im, re)
        ratio = small / large
        under = _fused(small, ratio, large)
        one, other = 1 / under, ratio / under
    return _complex_of(np.where(flat, one, other), np.where(flat, -other, -one), z)


def _complex_sign(z):
    """z over its size; endless halves count as 1, or as nothing to say when both are."""
    with np.errstate(all="ignore"):
        re, im = np.asarray(z.real), np.asarray(z.imag)
        size = np.hypot(re, im)
        far = np.isinf(size)
        one, other = np.isinf(re), np.isinf(im)
        wrong = np.isnan(re) | np.isnan(im) | one & other
        a = np.where(size == 0, 0, np.where(far, np.where(one, np.copysign(1, re), 0), re / size))
        b = np.where(size == 0, 0, np.where(far, np.where(other, np.copysign(1, im), 0), im / size))
        nan = float("nan")
    return _complex_of(np.where(wrong, nan, a), np.where(wrong, nan, b), z)


OF_COMPLEX = {"log2": _scaled_log(1.4426950408889634), "log10": _scaled_log(0.4342944819032518), "exp2": _exp2, "log1p": _log1p, "expm1": _expm1,
              "reciprocal": _reciprocal, "sign": _complex_sign}


def describe(ufunc):
    """Puts on the ufunc type what NumPy's tell of themselves."""
    ufunc.__repr__ = lambda self: f"<ufunc '{self.__name__}'>"
    ufunc.nout = _told("nout", 1)
    ufunc.nargs = property(lambda self: self.nin + self.nout)
    ufunc.identity = property(lambda self: _IDENTITY.get(self.__name__) if not hasattr(self._python, "identity") else self._python.identity)
    ufunc.signature = property(lambda self: _SIGNATURES.get(self.__name__))
    ufunc.types = property(lambda self: list(loops(self.__name__, self.nin, self.nout)))
    ufunc.__signature__ = property(_signature)
    ufunc.ntypes = property(lambda self: len(self.types))
    ufunc.__reduce__ = lambda self: self.__name__
    ufunc.__doc__ = "A function that works element by element."
    ufunc.resolve_dtypes = _resolved
    ufunc.reduce, ufunc.accumulate, ufunc.reduceat, ufunc.outer, ufunc.at = reduce, accumulate, reduceat, outer, at


def _resolved(self, dtypes, *, signature=None, casting=None, reduction=False):
    """The dtypes the operands and the results have for operands of these dtypes."""
    if not isinstance(dtypes, tuple) or len(dtypes) != self.nargs:
        raise ValueError(f"resolve_dtypes: provided tuple has not the right length of {self.nargs}" if isinstance(dtypes, tuple) else
                         "resolve_dtypes: The dtypes must be a tuple of {self.nargs} entries")
    samples = []
    for d in dtypes[:self.nin]:
        if d is None:
            if not reduction:
                raise ValueError("None is only allowed for the first operand of a reduction")
            d = dtypes[1]
        samples.append(d(1) if d in (int, float, complex) else np.ones(1, dtype=d))
    result = self(*samples, **({} if signature is None else {"signature": signature}), **({} if casting is None else {"casting": casting}))
    results = result if isinstance(result, tuple) else (result,)
    work = np.result_type(*samples)
    given = tuple(work if d in (int, float, complex) or d is None else np.dtype(d) if self.__name__ in _SIGNATURES else np.result_type(d, work) for d in dtypes[:self.nin])
    return given + tuple(r.dtype for r in results)


# ---------------------------------------------------------------- ufuncs written in Python

def _takes(name, nin, nargs, given):
    """The error for a wrong number of operands."""
    if nin == nargs:
        return TypeError(f"{name}() takes exactly {nin} positional arguments ({given} given)")
    return TypeError(f"{name}() takes from {nin} to {nargs} positional arguments but {given} were given" if given else
                     f"{name}() takes from {nin} to {nargs} positional arguments but 0 were given")


def outputs(name, out, nout):
    """out= as a list with an entry for each result."""
    if out is None or out is Ellipsis:
        return [out] * nout
    if not isinstance(out, tuple):
        if nout > 1:
            raise TypeError("'out' must be a tuple of arrays")
        return [out]
    if len(out) != nout:
        raise ValueError("The 'out' tuple must have exactly one entry per ufunc output")
    return list(out)


def by_python(name, nin, nout, work, identity=_NoValue, objects=False):
    """A ufunc whose loop is the Python function `work`, of arrays. `objects`: it works on objects, whatever it is given."""
    def fn(*args, out=np._OMITTED, where=True, casting="same_kind", order="K", dtype=None, subok=True, signature=None, sig=None):
        if not nin <= len(args) <= nin + nout:
            raise _takes(name, nin, nin + nout, len(args))
        missing, out = out is np._OMITTED, np._asked_out(out, where)
        if len(args) > nin:
            if not missing:
                raise TypeError("cannot specify 'out' as both a positional and keyword argument")
            for x in args[nin:]:
                np._no_ellipsis(x)
            out = (*args[nin:], *[None] * (nin + nout - len(args)))
            args = args[:nin]
        outs = outputs(name, out, nout)
        derived = _b.any(not (type(x) in np._EXACT or type(x) in np._KNOWN) for x in (*args, *(o for o in outs if o is not None and o is not Ellipsis)))
        if derived:
            said = np._said(None if out is None else tuple(outs), where, casting, order, dtype, subok, signature, sig)
            found = np._ufunc_elsewhere(made, "__call__", args, said)
            if found is not NotImplemented:
                return found
        operands = [x if type(x) in np._EXACT or np._is_number(x) else np._plain(x) if isinstance(x, np._OURS) else np.asarray(x) for x in args]
        dt = None
        if dtype is not None or signature is not None or sig is not None:
            dt = np._loop_dtype(name, dtype, signature, sig, nin, name in _TRUTH, nout)
            if dt is not None and not objects:
                operands = np._loop_types(name, dt, operands, casting)
                operands = [x if isinstance(x, np._OURS) else np.asarray(x, dtype=dt) for x in operands]
        if not objects and _b.any(isinstance(x, np._OURS) and x.dtype._t == 14 for x in operands):
            results = np._in_shared_order(lambda *xs: _on_wide(name, work, xs, nout), operands)
            results = results if nout > 1 else (results,)
        else:
            results = np._in_shared_order(work, operands)
            results = results if nout > 1 else (results,)
        if out is not None or where is not True:
            results = tuple(np._into(name, r, o, where, casting) for r, o in zip(results, outs))
        if derived:
            results = tuple(np._wrapped_as(args, r, (made, args, i)) if o is None or o is Ellipsis else r for i, (r, o) in enumerate(zip(results, outs)))
        return results if nout > 1 else results[0]
    fn.nout = nout
    if identity is not _NoValue:
        fn.identity = identity
    made = np._f_ufunc(64, nin, fn, name)
    return made


def _on_wide(name, work, operands, nout):
    """A loop for native numbers on operands some of which are of _wide.py's dtypes."""
    kinds = [x.dtype for x in operands if isinstance(x, np._OURS)]
    if _b.any(d.kind == "O" for d in kinds):
        return _wide.ufunc(name, [np.asarray(x) for x in operands])
    if _b.all(d._t != 14 or d._twin is not None for d in kinds):
        results = work(*(_wide.to_native(np.asarray(x)) if isinstance(x, np._OURS) else x for x in operands))
        if len(kinds) < len(operands) or not _b.all(d.char in "gG" or name == "ldexp" and d.kind in "iu" for d in kinds):
            return results
        return tuple(_wide.lengthened(r) for r in results) if nout > 1 else _wide.lengthened(results)
    return _wide.ufunc(name, [np.asarray(x) for x in operands])


def frompyfunc(func, /, nin, nout, *, identity=_NoValue):
    """A ufunc that calls a Python function for every element, and gives objects."""
    name = f"{getattr(func, '__name__', '?')} (vectorized)"

    def work(*arrays):
        dims = np.broadcast_shapes(*(np.shape(x) for x in arrays))
        columns = [_wide.elements(np._stretch(np.asarray(x).astype(object), dims)) for x in arrays]
        results = [func(*xs) for xs in (zip(*columns) if columns else [()])]
        if nout == 0:
            return ()
        split = [[r[i] for r in results] for i in range(nout)] if nout > 1 else [results]
        made = tuple(_wide.boxes(part, dims) for part in split)
        return made if nout > 1 else made[0]
    return by_python(name, nin, nout, work, None if identity is _NoValue else identity, objects=True)


# ---------------------------------------------------------------- products of matrices

_CORE = {"matmul": (2, 2), "matvec": (2, 1), "vecmat": (1, 2), "vecdot": (1, 1)}


def _moved(x, axes, core, name, i):
    """x with the axes that the product is over at the end."""
    axes = axes if isinstance(axes, (tuple, list)) else (axes,)
    if len(axes) != core:
        raise np.exceptions.AxisError(f"{name}: operand {i} has {core} core dimensions, but {len(axes)} dimensions are specified by axes tuple.") if x.ndim >= core else \
            ValueError(f"{name}: Input operand {i} does not have enough dimensions")
    return np.moveaxis(x, axes, range(-core, 0))


def product(name, work):
    """A ufunc over the last dimensions: matmul and its like. `work` makes the product of two arrays."""
    def fn(x1, x2, /, out=None, *, axes=None, axis=None, keepdims=False, where=True, casting="same_kind", order="K", dtype=None, subok=True, signature=None, sig=None):
        args = (x1, x2)
        if where is not True:
            raise TypeError(f"{name}() got an unexpected keyword argument 'where'")
        [target] = outputs(name, out, 1)
        derived = _b.any(not (type(x) in np._EXACT or type(x) in np._KNOWN) for x in (*args, *(() if target is None else (target,))))
        if derived:
            said = np._said(None if target is None else (target,), where, casting, order, dtype, subok, signature, sig)
            said.update({k: v for k, v in (("axes", axes), ("axis", axis)) if v is not None}, **({"keepdims": keepdims} if keepdims else {}))
            found = np._ufunc_elsewhere(made, "__call__", args, said)
            if found is not NotImplemented:
                return found
        a, b = (np.asarray(x) for x in args)
        core = _CORE[name]
        for i, (x, n) in enumerate(zip((a, b), core)):
            least = 1 if name == "matmul" else n
            if x.ndim < least:
                raise ValueError(f"{name}: Input operand {i} does not have enough dimensions (has {x.ndim}, gufunc core with signature {_SIGNATURES[name]} requires {least})")
        if axis is not None:
            if axes is not None:
                raise TypeError("cannot specify both 'axis' and 'axes'")
            if name != "vecdot":
                raise TypeError(f"{name}: axis can only be used with a single shared core dimension, not with the 2 distinct ones implied by signature {_SIGNATURES[name]}.")
            axes = [axis, axis]
        if axes is not None:
            if not isinstance(axes, list):
                raise TypeError("axes should be a list.")
            if len(axes) not in (2, 3):
                raise ValueError("axes should be a list with an entry for all 3 inputs and outputs; entries for outputs can only be omitted if none of them has core axes.")
            a, b = (_moved(x, ax, _b.min(n, x.ndim), name, i) for i, (x, ax, n) in enumerate(zip((a, b), axes, core)))
        if dtype is not None or signature is not None or sig is not None:
            dt = np._loop_dtype(name, dtype, signature, sig, 2, False)
            if dt is not None:
                a, b = np._loop_types(name, dt, (a, b), casting)
        result = work(a, b)
        if keepdims:
            result = np.expand_dims(result, -1)
        last = (axis,) if axis is not None and keepdims else axes[2] if axes is not None and len(axes) == 3 else axes[0] if axes is not None and keepdims else ()
        last = last if isinstance(last, (tuple, list)) else (last,)
        if last and np.ndim(result):
            result = np.moveaxis(result, range(-len(last), 0), last)
        if target is not None:
            result = _placed(name, np.asarray(result), target, casting)
        return np._wrapped_as(args, result, (made, args, 0)) if derived and target is None else result
    made = np._f_ufunc(64, 2, fn, name)
    return made


def _placed(name, result, out, casting):
    """A product written into out, which must have its last dimensions."""
    if not isinstance(out, np.ndarray):
        raise TypeError("return arrays must be of ArrayType")
    core = {"matmul": 2, "matvec": 1, "vecmat": 1, "vecdot": 0}[name]
    if out.ndim < _b.min(core, result.ndim):
        raise ValueError(f"{name}: Output operand 0 does not have enough dimensions (has {out.ndim}, gufunc core with signature {_SIGNATURES[name]} requires {core})")
    for k in range(1, _b.min(core, result.ndim, out.ndim) + 1):
        if out.shape[-k] != result.shape[-k]:
            raise ValueError(f"{name}: Output operand 0 has a mismatch in its core dimension {core - k}, with gufunc signature {_SIGNATURES[name]} "
                             f"(size {out.shape[-k]} is different from {result.shape[-k]})")
    return np._into(name, result, out, True, casting)


def _conjugated(x):
    return np.conjugate(x) if x.dtype.kind in "cO" else x


def _vecdot(a, b):
    """The products of the last dimensions of a, conjugated, with those of b."""
    if a.shape[-1] != b.shape[-1]:
        raise _core_mismatch("vecdot", 1, 0, b.shape[-1], a.shape[-1])
    result = np._multiplied(_conjugated(a)[..., None, :], b[..., :, None])
    return np.asarray(result)[..., 0, 0][()]


def _matvec(a, b):
    if a.shape[-1] != b.shape[-1]:
        raise _core_mismatch("matvec", 1, 0, b.shape[-1], a.shape[-1])
    return np._multiplied(a, b[..., None])[..., 0]


def _vecmat(a, b):
    if a.shape[-1] != b.shape[-2]:
        raise _core_mismatch("vecmat", 1, 0, b.shape[-2], a.shape[-1])
    return np._multiplied(_conjugated(a)[..., None, :], b)[..., 0, :]


def _core_mismatch(name, operand, dim, size, other):
    return ValueError(f"{name}: Input operand {operand} has a mismatch in its core dimension {dim}, with gufunc signature {_SIGNATURES[name]} "
                      f"(size {size} is different from {other})")


# ---------------------------------------------------------------- the loops that _lib.py has

def _isnat(x):
    x = np.asarray(x)
    if x.dtype.kind not in "mM":
        raise TypeError("ufunc 'isnat' is only defined for np.datetime64 and np.timedelta64.")
    return _wide.ufunc("isnat", [x])


def _divmod(a, b):
    return np.floor_divide(a, b), np.remainder(a, b)


def make():
    """The ufuncs of this file, by name."""
    names = {"heaviside": (2, 1), "deg2rad": (1, 1), "rad2deg": (1, 1), "gcd": (2, 1), "lcm": (2, 1), "modf": (1, 2), "frexp": (1, 2), "ldexp": (2, 1),
             "logaddexp": (2, 1), "logaddexp2": (2, 1), "float_power": (2, 1), "spacing": (1, 1), "bitwise_count": (1, 1)}
    made = {name: by_python(name, nin, nout, getattr(_lib, name)) for name, (nin, nout) in names.items()}
    made["degrees"], made["radians"] = by_python("degrees", 1, 1, _lib.rad2deg), by_python("radians", 1, 1, _lib.deg2rad)
    made["isnat"], made["divmod"] = by_python("isnat", 1, 1, _isnat), by_python("divmod", 2, 2, _divmod)
    made["matmul"] = product("matmul", np._multiplied)
    made["vecdot"], made["matvec"], made["vecmat"] = product("vecdot", _vecdot), product("matvec", _matvec), product("vecmat", _vecmat)
    return made


# ---------------------------------------------------------------- the methods of ufuncs

def _must(self, what):
    """Only ufuncs of two operands and one result, element by element, can be reduced."""
    if self.signature is not None:
        raise RuntimeError("Reduction not defined on ufunc with signature")
    if self.nin != 2:
        raise ValueError(f"{what} only supported for binary functions")
    if self.nout != 1:
        raise ValueError(f"{what} only supported for functions returning a single value")


def _elsewhere(self, method, inputs, **kwargs):
    """What an argument's own __array_ufunc__ makes of a method's call."""
    things = [*inputs, kwargs.get("out")]
    if _b.all(type(x) in np._EXACT or type(x) in np._KNOWN for x in things):
        return NotImplemented
    given = {k: v for k, v in kwargs.items() if v is not None and v is not _NoValue}
    return np._ufunc_elsewhere(self, method, inputs, given)


def _of_one(out):
    """out= of a method: an array or a tuple with one."""
    if out is Ellipsis:
        return out
    if isinstance(out, tuple):
        if len(out) != 1:
            raise ValueError("The 'out' tuple must have exactly one entry")
        out = out[0]
    if out is not None and not isinstance(out, np.ndarray):
        raise TypeError("output must be an array")
    return out


def _work_kind(self, a, dtype, out):
    """The dtype a reduction works in: told, or that of the loop for two elements of a."""
    if dtype is not None:
        return np.dtype(dtype)
    name = self.__name__
    if name in ("add", "multiply"):
        return np._adds_as(a.dtype) if a.dtype._t != 14 else a.dtype
    if name in _TRUTH and name[:7] != "logical" and a.dtype.kind not in "bO":
        raise np._UFuncTypeError(f"The resolved dtypes are not compatible with {name}.reduce. Resolved ({a.dtype!r}, {a.dtype!r}, dtype('bool'))")
    if name in ("divide", "arctan2", "hypot", "logaddexp", "logaddexp2", "copysign", "nextafter", "heaviside") and a.dtype.kind in "biu":
        return np.dtype(np.float16 if a.itemsize == 1 and name != "divide" else np.float32 if a.itemsize == 2 and name != "divide" else np.float64)
    if name in ("power", "floor_divide", "remainder", "fmod", "left_shift", "right_shift") and a.dtype.kind == "b":
        return np.dtype(np.int8)
    return a.dtype


_NATIVE = {"add": "sum", "multiply": "prod", "maximum": "max", "minimum": "min", "logical_or": "any", "logical_and": "all"}


def reduce(self, array, /, axis=0, dtype=None, out=None, keepdims=False, initial=_NoValue, where=True):
    """The function applied between all the elements along an axis, or several."""
    _must(self, "reduce")
    if out is Ellipsis:                 # an array also where the answer would be a scalar
        return np.asanyarray(reduce(self, array, axis, dtype, None, keepdims, initial, where))
    found = _elsewhere(self, "reduce", (array,), axis=axis, dtype=dtype, out=out, keepdims=keepdims, initial=initial, where=where)
    if found is not NotImplemented:
        return found
    out, given, name = _of_one(out), array, self.__name__
    a = np.asarray(array)
    if not isinstance(axis, tuple) and axis is not None and not hasattr(type(axis), "__index__"):
        raise TypeError(f"'{type(axis).__name__}' object cannot be interpreted as an integer")
    places = np._over(axis, a.ndim)
    if len(places) > 1 and name not in _ANY_ORDER and not isinstance(getattr(self._python, "identity", None), int):
        raise ValueError(f"reduction operation '{name}' is not reorderable, so at most one axis may be specified")
    start = None if initial is _NoValue else initial
    masked = where is not True and where is not _NoValue
    if initial is None and not a.size:
        raise ValueError(f"zero-size array to reduction operation {name} which has no identity")
    if masked and initial is _NoValue and (self.identity is None or a.dtype.kind == "O"):
        raise ValueError(f"reduction operation '{name}' does not have an identity, so to use a where mask one has to specify 'initial'")
    if name in _NATIVE and (a.dtype._t != 14 or a.dtype.kind != "O" or start is None and not masked) and (places or not a.ndim) and \
            not (name in ("logical_or", "logical_and") and (dtype is not None or a.dtype.kind == "O")):
        options = {"dtype": dtype} if name in ("add", "multiply") else {}
        if dtype is not None and name not in ("add", "multiply"):
            a = a.astype(dtype)
        result = getattr(a, _NATIVE[name])(axis=tuple(places) if a.ndim else None, out=out, keepdims=keepdims, initial=initial, where=where, **options) \
            if name not in ("logical_or", "logical_and") else \
            _with_start(self, getattr(a, _NATIVE[name])(axis=tuple(places) if a.ndim else None, keepdims=keepdims, where=where), start, out)
    else:
        result = _folded(self, a, places, dtype, out, keepdims, start, where if masked else None, initial is None)
    return result if out is not None else np._wrapped_as((given,), result)


def _with_start(self, result, start, out):
    if start is not None:
        result = self(result, start)
    return result if out is None else np._reduced(self.__name__, np.asarray(result), out)


def _folded(self, a, places, dtype, out, keepdims, start, where, none):
    """A reduction one slice after the other."""
    name, identity = self.__name__, self.identity
    work = _work_kind(self, a, dtype, out)
    if a.dtype != work:
        a = a.astype(work)
    rest = [d for d in range(a.ndim) if d not in places]
    rows = a.transpose(rest + places).reshape([a.shape[d] for d in rest] + [_math.prod(a.shape[d] for d in places)]) if a.ndim else a.reshape(1)
    if where is not None:
        mask = np._stretch(np.asarray(where), np.broadcast_shapes(np.shape(where), a.shape))
        mask = mask.transpose(rest + places).reshape(rows.shape)
    n = rows.shape[-1]
    result = None
    if start is not None or not n or where is not None:
        if start is None and (identity is None or none):
            raise ValueError(f"zero-size array to reduction operation {name} which has no identity")
        first = identity if start is None else start
        result = np.full(rows.shape[:-1], first, dtype=work if work.kind != "O" else object)
    for i in range(n):
        column = rows[..., i]
        if result is None:
            result = column.copy() if isinstance(column, np.ndarray) else column
        elif where is not None:
            result = np.where(mask[..., i], self(result, column), result)
        else:
            result = self(result, column)
    result = np.asarray(result) if work.kind != "O" or isinstance(result, np.ndarray) else _wide.packed([result], (), np.dtype(object))
    if result.dtype != work and dtype is not None:
        result = result.astype(work)
    if keepdims:
        result = result.reshape([1 if d in places else n for d, n in enumerate(a.shape)])
    if out is not None:
        return np._reduced(name, result, out)
    return result if result.shape else result[()]


def accumulate(self, array, /, axis=0, dtype=None, out=None):
    """The results of reduce over the first one, two, three ... elements along an axis."""
    _must(self, "accumulate")
    found = _elsewhere(self, "accumulate", (array,), axis=axis, dtype=dtype, out=out)
    if found is not NotImplemented:
        return found
    given, out = array, _of_one(out)
    a = np.asarray(array)
    if not a.ndim:
        raise TypeError("cannot accumulate on a scalar")
    if isinstance(axis, tuple):
        if len(axis) != 1:
            raise ValueError("accumulate does not allow multiple axes")
        [axis] = axis
    if self.__name__ in ("add", "multiply"):
        result = (a.cumsum if self.__name__ == "add" else a.cumprod)(axis=0 if axis is None and a.ndim == 1 else axis, dtype=dtype, out=out)
        return result if out is not None else np._wrapped_as((given,), result)
    work = _work_kind(self, a, dtype, out)
    moved = np.moveaxis(a if a.dtype == work else a.astype(work), axis, 0)
    parts = [moved[0]] if moved.shape[0] else []
    for i in range(1, moved.shape[0]):
        parts.append(self(parts[-1], moved[i]))
    result = np.ascontiguousarray(np.moveaxis(_wide.stacked(parts, moved), 0, axis)) if parts else moved.copy()
    if out is not None:
        out[...] = result
        return out
    return np._wrapped_as((given,), result)


def reduceat(self, array, /, indices, axis=0, dtype=None, out=None):
    """reduce over slices: each from one index to the next, or one element when the next is not after it."""
    _must(self, "reduceat")
    found = _elsewhere(self, "reduceat", (array, indices), axis=axis, dtype=dtype, out=out)
    if found is not NotImplemented:
        return found
    given, out = array, _of_one(out)
    a = np.asarray(array)
    if not a.ndim:
        raise TypeError("cannot reduceat on a scalar")
    work = _work_kind(self, a, dtype, out)
    moved = np.moveaxis(a if a.dtype == work else a.astype(work), axis, 0)
    cuts = np.asarray(indices)
    if cuts.dtype.kind not in "iu" and cuts.size:
        raise TypeError(f"Cannot cast array data from {cuts.dtype!r} to dtype('int64') according to the rule 'safe'")
    cuts = [int(i) for i in cuts.tolist()]
    for i in cuts:
        if not 0 <= i < moved.shape[0]:
            raise IndexError(f"index {i} out-of-bounds in {self.__name__}.reduceat [0, {moved.shape[0]})")
    parts = []
    for k, i in enumerate(cuts):
        stop = cuts[k + 1] if k + 1 < len(cuts) else moved.shape[0]
        parts.append(reduce(self, moved[i:stop], 0, dtype) if stop > i else moved[i])
    result = np.ascontiguousarray(np.moveaxis(_wide.stacked(parts, moved), 0, axis)) if parts else np.moveaxis(moved[:0].copy(), 0, axis)
    if out is not None:
        out[...] = result
        return out
    return np._wrapped_as((given,), result)


def outer(self, A, B, /, **kwargs):
    """The function of every element of A with every element of B."""
    if self.signature is not None:
        raise TypeError("method outer is not allowed in ufunc with non-trivial signature")
    if self.nin != 2:
        raise ValueError("outer product only supported for binary functions")
    found = _elsewhere(self, "outer", (A, B), **kwargs)
    if found is not NotImplemented:
        return found
    a, b = (np.asanyarray(x) for x in (A, B))
    return self(a.reshape(a.shape + (1,) * b.ndim), b, **kwargs)


def at(self, a, indices, b=None, /):
    """a[indices] = function(a[indices], b), in place, a place that comes twice being changed twice."""
    if self.signature is not None:
        raise TypeError("method at is not allowed in ufunc with non-trivial signature")
    if self.nin > 2 or self.nout != 1:
        raise ValueError("Only unary and binary ufuncs supported at this time" if self.nin > 2 else "Only single output ufuncs supported at this time")
    if self.nin == 2 and b is None:
        raise ValueError("second operand needed for ufunc")
    if self.nin == 1 and b is not None:
        raise ValueError("second operand provided when ufunc is unary")
    found = _elsewhere(self, "at", (a, indices) if b is None else (a, indices, b))
    if found is not NotImplemented:
        return
    if not isinstance(a, np.ndarray):
        raise TypeError("first operand must be array")
    if not a.flags.writeable:
        raise ValueError("assignment destination is read-only")
    places = np.arange(a.size).reshape(a.shape)[indices]
    places = np.asarray(places)
    flat = np._ordered(a).reshape(-1)
    shared = np._f_same_block(flat, a)
    flat = flat if shared else flat.copy()
    if b is None:
        rows = places.reshape(-1).tolist()
        for p in rows:
            flat[p] = self(flat[p])
    else:
        b = np.asarray(b) if not (np._is_number(b)) else np.asarray(b, dtype=np.result_type(a.dtype, b))
        try:
            values = np._stretch(b, np.broadcast_shapes(b.shape, places.shape)) if b.ndim <= places.ndim else None
        except ValueError:
            values = None
        if values is None or values.shape != places.shape:
            raise ValueError("array is not broadcastable to correct shape")
        kind = np.result_type(a.dtype, b.dtype)
        sample = self(flat[:1], values.reshape(-1)[:1]) if flat.size and values.size else None
        if sample is not None and not np.can_cast(sample.dtype, a.dtype, "same_kind") and not (self.__name__ == "divide" and a.dtype.kind in "iu"):
            raise np._UFuncTypeError(f"Cannot cast ufunc '{self.__name__}' output from {sample.dtype!r} to {a.dtype!r} with casting rule 'same_kind'")
        if self.__name__ == "add" and a.dtype.kind in "iufc" and a.dtype._t != 14 and kind == a.dtype:
            np._f_add_flat(flat, np._ordered(places.reshape(-1)), np._ordered(values.reshape(-1).astype(a.dtype)))
        else:
            _each_at(self, flat, places.reshape(-1), values.reshape(-1))
    if not shared:
        a[...] = flat.reshape(a.shape)


def _each_at(self, flat, places, values):
    """flat[p] = f(flat[p], v) for each place and value in turn: all at once when no place comes twice."""
    if flat.dtype.kind != "O" and len(np.unique(places % _b.max(flat.size, 1))) == places.size:
        flat[places] = self(flat[places], values)
        return
    for k, p in enumerate(places.tolist()):
        flat[p:p + 1] = self(flat[p:p + 1], values[k:k + 1])
