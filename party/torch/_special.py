"""torch.special: the functions of mathematics that are worked out one number at a time.

Each is written as PyTorch works it out (its formulas are Cephes', SciPy's and Boost's), on whole
arrays: where a function goes one of several ways by the size of the number, the numbers are sorted
by the way they go and each lot is worked out together. The order of the operations is PyTorch's, and
so is the rounding: its compiler turns a product that is added to something into one operation rounded
once, and so do the numbers here (`_N`): `a * b + c` is rounded once, `+(a * b) + c` twice.

The constants are those of the Cephes library (Stephen L. Moshier), of Boost's Lanczos sums and
uniform expansions for the incomplete gamma functions, and of Steven G. Johnson's erfcx.
"""
import builtins as _b
import ctypes as _ct
import math as _math

from . import _ops
from . import _tensor as _t
from ._tensor import Tensor, _made, _np, _reduce_to, _wrap, float16, float32, float64, where

__all__ = [
    "airy_ai", "bessel_j0", "bessel_j1", "bessel_y0", "bessel_y1", "chebyshev_polynomial_t", "chebyshev_polynomial_u",
    "chebyshev_polynomial_v", "chebyshev_polynomial_w", "digamma", "entr", "erf", "erfc", "erfcx", "erfinv", "exp2", "expit",
    "expm1", "gammainc", "gammaincc", "gammaln", "hermite_polynomial_h", "hermite_polynomial_he", "i0", "i0e", "i1", "i1e",
    "laguerre_polynomial_l", "legendre_polynomial_p", "log1p", "log_ndtr", "log_softmax", "logit", "logsumexp",
    "modified_bessel_i0", "modified_bessel_i1", "modified_bessel_k0", "modified_bessel_k1", "multigammaln", "ndtr", "ndtri",
    "polygamma", "psi", "round", "scaled_modified_bessel_k0", "scaled_modified_bessel_k1", "shifted_chebyshev_polynomial_t",
    "shifted_chebyshev_polynomial_u", "shifted_chebyshev_polynomial_v", "shifted_chebyshev_polynomial_w", "sinc", "softmax",
    "spherical_bessel_j0", "xlog1py", "xlogy", "zeta",
]

inf, nan, pi = _math.inf, _math.nan, _math.pi
_F2, _F4, _F8 = (_np.dtype(n) for n in ("float16", "float32", "float64"))
_fused = _t._fused
_multiply_add = _ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate").vDSP_vmaD
_multiply_add.restype = None


# ---- numbers that are rounded as PyTorch's are -------------------------------------------------

class _N:
    """A row of numbers, all float32 or all float64."""
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a

    __add__ = __radd__ = lambda self, other: _plus(self, other)
    __sub__ = lambda self, other: _plus(self, other, 1, -1)
    __rsub__ = lambda self, other: _plus(self, other, -1, 1)
    __mul__ = __rmul__ = lambda self, other: _Product(self, +other)
    __truediv__ = lambda self, other: _N(self.a / _bare(other))
    __rtruediv__ = lambda self, other: _N(_bare(other) / self.a)
    __neg__ = lambda self: _N(-self.a)
    __pos__ = lambda self: self
    __abs__ = lambda self: _N(_np.absolute(self.a))
    __lt__ = lambda self, other: self.a < _bare(other)
    __le__ = lambda self, other: self.a <= _bare(other)
    __gt__ = lambda self, other: self.a > _bare(other)
    __ge__ = lambda self, other: self.a >= _bare(other)
    __eq__ = lambda self, other: self.a == _bare(other)
    __ne__ = lambda self, other: self.a != _bare(other)
    __hash__ = None
    __getitem__ = lambda self, places: _N(self.a[places])

    def k(self, value):
        """The constant `value` as this kind of number holds it."""
        return float(self.a.dtype.type(value))

    @property
    def double(self):
        return self.a.dtype is _F8

    def wide(self):
        return self if self.double else _N(self.a.astype(_F8))

    def like(self, a):
        """Other numbers (wider ones, say) as this kind."""
        a = _bare(a)
        return _N(a if a.dtype is self.a.dtype else a.astype(self.a.dtype))

    def full(self, value):
        return _N(_np.full(self.a.shape, value, self.a.dtype))


class _Product(_N):
    """x * y, not worked out yet: what is added to it is added before the rounding."""
    __slots__ = ("x", "y", "sign")

    def __init__(self, x, y, sign=1):
        self.x, self.y, self.sign = x, y, sign

    def __getattr__(self, name):            # `a` is asked for: the product is wanted as it is
        if name != "a":
            raise AttributeError(name)
        self.a = made = -self.x.a * _bare(self.y) if self.sign < 0 else self.x.a * _bare(self.y)
        return made

    __neg__ = lambda self: _Product(self.x, self.y, -self.sign)
    __pos__ = lambda self: _N(self.a)


def _bare(x):
    return x.a if isinstance(x, _N) else x


def _together(a, b, c):
    """a * b + c, rounded once."""
    if a.dtype is _F4:                  # float64 holds the product as it is
        return (a.astype(_F8) * b.astype(_F8) + c.astype(_F8)).astype(_F4)
    out = _np.empty(a.shape, _F8)
    _multiply_add(*[v for x in (a, b, c, out) for v in (_ct.c_void_p(_np._f_address(x)), _ct.c_long(1))], _ct.c_ulong(a.size))
    return out


def _plus(x, y, of_x=1, of_y=1):
    """of_x * x + of_y * y (each 1 or -1)."""
    if not isinstance(x, _Product):
        if not isinstance(y, _Product):
            a, b = _bare(x), _bare(y)
            return _N(a + b if of_x == of_y == 1 else a - b if of_y == -1 else b - a)
        x, y, of_x, of_y = y, x, of_y, of_x
    of_x *= x.sign
    a, b = x.x.a, _bare(x.y)
    c = _bare(y) if of_y == 1 else -_bare(y)
    if not isinstance(c, _np.ndarray):
        c = _np.full(a.shape, c, a.dtype)
    if isinstance(b, _np.ndarray):
        return _N(_together(a if of_x == 1 else -a, b, c))
    return _N(_fused(0, c, a, None, of_x * float(a.dtype.type(b))))


def _libm(name):
    """A function of the C library, of every number."""
    code = {}

    def fn(x):
        a = _bare(x)
        kind = a.dtype
        if kind not in code:
            code[kind] = _ct.cast(_C["__sincosf_stret" if name[0] == "_" else name + ("f" if kind is _F4 else "")], _ct.c_void_p), _np._dll["pk_each_f4" if kind is _F4 else "pk_each_f8"]
        place, loop = code[kind]
        out = _np.empty(a.shape, kind)
        loop(_ct.c_void_p(_np._f_address(out)), _ct.c_void_p(_np._f_address(a)), _ct.c_int64(a.size), place)
        return _N(out)
    return fn


_C = _ct.CDLL(None)
_log, _exp, _log1p, _expm1, _lgamma, _erf, _erfc, _sin, _cos, _tan, _acos = (
    _libm(n) for n in "log exp log1p expm1 lgamma erf erfc sin cos tan acos".split())


class _SineCosine(_ct.Structure):
    _fields_ = [("sine", _ct.c_float), ("cosine", _ct.c_float)]


_both_at_once = _C["__sincosf_stret"]
_both_at_once.restype, _both_at_once.argtypes = _SineCosine, [_ct.c_float]
_sine_of_both = _libm("__sincosf_stret")


def _sin_cos(x):
    """The sine and the cosine by the C library's function for both at once, which is what a Mac's compiler makes of
    the two side by side. It rounds a few float32 numbers unlike the functions for one."""
    if x.double:
        return _sin(x), _cos(x)
    wide = _np.cos(x.a.astype(_F8))
    near = wide.astype(_F4)
    for i in _np.nonzero(_np.absolute(wide - near) > 0.49 * _np.absolute(_np.spacing(near)).astype(_F8))[0].tolist():
        near[i] = _both_at_once(float(x.a[i])).cosine       # close to the middle between two numbers: which one is asked
    return _sine_of_both(x), _N(near)


def _sqrt(x):
    return _N(_np.sqrt(_bare(x)))


def _pow(x, y):
    return _N(_np.power(_bare(x), _bare(y)))


def _pick(mask, x, y):
    """x where the mask holds, else y."""
    like = _bare(x) if isinstance(x, _N) else _bare(y)
    return _N(_np.where(mask, *(v if isinstance(v, _np.ndarray) else like.dtype.type(v) for v in (_bare(x), _bare(y)))))


def _parted(a):
    """Every number as (m, e): m * 2 ** e, with m from a half up to 1. What is 0, infinite or no number has itself and e = 0."""
    whole, places, bias = (_np.dtype("int32"), 23, 126) if a.dtype is _F4 else (_np.dtype("int64"), 52, 1022)
    most = 2 * bias + 3
    plain = (a != 0) & _np.isfinite(a)
    tiny = plain & (_np.absolute(a) < float(_np.finfo(a.dtype).tiny))
    up = places + 1 if tiny.any() else 0
    bits = _np._ordered(_np.where(tiny, a * a.dtype.type(2.0 ** (places + 1)), a) if up else a).view(whole)
    e = (bits >> places & most) - bias - (_np.where(tiny, up, 0).astype(whole) if up else 0)
    m = (bits & ~whole.type(most << places) | whole.type(bias << places)).view(a.dtype)
    return _np.where(plain, m, a), _np.where(plain, e, whole.type(0))


def _two_to(e):
    """2 ** e, as float64, for whole numbers e."""
    e = _np.asarray(e).astype("int64")
    if e.size and (e.min() < -1022 or e.max() > 1023):
        return _np.ldexp(_np.ones(e.shape), e)
    return _np._ordered(e + 1023 << 52).view(_F8)


def _ways(args, *ways):
    """What the first way open to each number gives. A way is a test (None: all that are left) and a
    function; both are given the numbers in `args` that no earlier way has taken."""
    first, out, places = args[0], None, None
    for test, fn in ways:
        mask = None if test is None else test(*args)
        taken = args[0].a.size if mask is None else int(mask.sum())
        if not taken:
            continue
        whole = taken == args[0].a.size
        made = _bare(fn(*(args if whole else [x[mask] for x in args])))
        if whole and places is None:
            return _N(made if isinstance(made, _np.ndarray) else _np.full(first.a.shape, made, first.a.dtype))
        if out is None:
            out, places = _np.empty(first.a.shape, first.a.dtype), _np.arange(first.a.size)
        if whole:
            out[places] = made
            break
        out[places[mask]] = made
        rest = ~mask
        args, places = [x[rest] for x in args], places[rest]
    return _N(first.a.copy() if out is None else out)


def _horner(x, table):
    """The polynomial with these coefficients, the highest power's first."""
    out = 0.0 * x + x.k(table[0])
    for c in table[1:]:
        out = out * x + x.k(c)
    return out


def _chebyshev(y, table):
    """The sum of a Chebyshev series (of y / 2), the highest term's coefficient first."""
    b0, b1, b2 = y.full(table[0]), y.full(0.0), None
    for c in table[1:]:
        b2, b1 = b1, b0
        b0 = y * b1 - b2 + y.k(c)
    return +(0.5 * (b0 - b2))


def _table(text):
    return [float(x) for x in text.split()]


# ---- functions of tensors -----------------------------------------------------------------------

def _rows(compute, halves=True):
    """`compute`, which is given rows of numbers, as a function of arrays of one dtype and of any shapes that go together."""
    def fn(*arrays):
        kind = next(a for a in arrays if isinstance(a, _np.ndarray)).dtype
        if kind.kind != "f" or kind is _F2 and not halves:
            raise NotImplementedError(f"not implemented for '{_t._LONG[kind.name]}'")
        arrays = [_np.asarray(a, kind) for a in arrays]
        shape = _np.broadcast_shapes(*[a.shape for a in arrays])
        if kind is _F2:
            arrays = [a.astype(_F4) for a in arrays]
        rows = [_N(_np._ordered(a if a.shape == shape else _np._stretch(a, shape)).reshape(-1)) for a in arrays]
        return _np.asarray(compute(*rows).a.reshape(shape).astype(kind, copy=False))
    return fn


def _one(name, compute, back=None, reads="x", halves=True):
    """A function of one tensor. `back(g, x, o)` is its gradient, from the operand or the result."""
    return _t._unary(name, _rows(compute, halves), back, reads)


def _two(name, compute, back_a=None, back_b=None, halves=True, numbers=True):
    """A function of two tensors, or (with `numbers`) a tensor and a number. `back_a(g, a, b, o)` and `back_b` are its gradients."""
    fn, node = _rows(compute, halves), name.title().replace("_", "") + "Backward0"

    def op(input, other, *, out=None):
        a, b = _t._check(input, name), _t._check(other, name)
        if not isinstance(a, Tensor) and not isinstance(b, Tensor) or not numbers and not (isinstance(a, Tensor) and isinstance(b, Tensor)):
            raise TypeError(f"{name}(): argument 'other' (position 2) must be Tensor, not {type(other).__name__}")
        d = _t.result_type(a, b)
        if d.category < 2:
            d = _t._STATE["float"]
        try:
            made = fn(_t._operand(a, d), _t._operand(b, d))
        except ValueError:
            raise RuntimeError(_t._mismatch(a, b)) from None
        wa, wb = (isinstance(x, Tensor) and x._wants for x in (a, b))
        if not (wa or wb) or back_a is None and back_b is None or not _t._STATE["grad"]:
            result = _wrap(made)
        else:
            def back(g, o):
                return (_reduce_to(back_a(g, a, b, o), a.shape) if wa else None, _reduce_to(back_b(g, a, b, o), b.shape) if wb else None)
            result = _made(made, node, (a if wa else _t._NOTHING, b if wb else _t._NOTHING), back, _t._tensors(a, b), keep=True)
        return result if out is None else _t._replace(out, result)
    op.__name__ = name
    return op


def _no_gradient(name):
    def back(*_):
        raise RuntimeError(f"derivative for {name} is not implemented")
    return back


erf, erfc, exp2, expm1, log1p, expit = _t.erf, _t.erfc, _t.exp2, _t.expm1, _t.log1p, _t.sigmoid
logsumexp = _ops.logsumexp


def round(input, *, decimals=0, out=None):
    if input.dtype.category < 2:
        raise NotImplementedError(f"\"round_vml_cpu\" not implemented for '{_t._LONG[input.dtype.name]}'")
    made = _t.round(input, decimals=decimals)
    return made if out is None else _t._replace(out, made)


def softmax(input, dim, *, dtype=None):
    return _ops.softmax(input, dim, dtype)


def log_softmax(input, dim, *, dtype=None):
    return _ops.log_softmax(input, dim, dtype)


def _by_eights(whole, rest):
    """PyTorch's loops take numbers by 32 bytes and what is left over one by one, by the C library: `whole` for the
    first ones, `rest` for the last."""
    def fn(*rows):
        n = rows[0].a.size
        step = 32 // rows[0].a.itemsize
        if not n % step:
            return whole(*rows)
        cut = n - n % step
        return _N(_np.concatenate([_bare(whole(*[x[:cut] for x in rows])), _bare(rest(*[x[cut:] for x in rows]))])) if cut else rest(*rows)
    return fn


# ---- the logarithm of the gamma function -----------------------------------------------------------
# PyTorch takes this one from the SLEEF library (Naoki Shibata), which keeps every number as a sum of two.

class _Pair:
    """A number kept as x + y, where y is what x is off by."""
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __add__(self, other):
        """The sum, where either may be the larger."""
        if not isinstance(other, _Pair):
            other = _Pair(other, None)
        s = self.x + other.x
        v = s - self.x
        rest = (self.x - (s - v)) + (other.x - v)
        return _Pair(s, rest + self.y if other.y is None else rest + (self.y + other.y))

    def less(self, other):
        """The sum, where `other` is the smaller."""
        s = self.x + other.x
        return _Pair(s, self.x - s + other.x + self.y + other.y)

    def __mul__(self, other):
        if not isinstance(other, _Pair):
            s = +(self.x * other)
            return _Pair(s, self.y * other + (self.x * other - s))
        s = +(self.x * other.x)
        return _Pair(s, self.x * other.y + (self.y * other.x + (self.x * other.x - s)))

    def __truediv__(self, other):
        t = 1.0 / other.x
        s = +(self.x * t)
        off = -other.y * t + (-other.x * t + 1.0)
        return _Pair(s, s * off + (self.y * t + (t * self.x - s)))

    def __neg__(self):
        return _Pair(-self.x, -self.y)

    def __getitem__(self, places):
        return _Pair(self.x[places], self.y[places])

    def tidy(self):
        s = self.x + self.y
        return _Pair(s, self.x - s + self.y)

    def scaled(self, by):
        return _Pair(+(self.x * by), +(self.y * by))


def _both(mask, p, q):
    """The pair p where the mask holds, else q."""
    return _Pair(_pick(mask, p.x, q.x), _pick(mask, p.y, q.y))


def _product(x, y):
    s = +(x * y)
    return _Pair(s, x * y - s)


def _hypot_wide(x, y):
    """The length of (x, y) for float64, as SLEEF has it."""
    x, y = abs(x), abs(y)
    low, high = _pick(x < y, x, y), _pick(x < y, y, x)
    tiny, zero = high < 2.2250738585072014e-308, x.full(0.0)
    scale = 2.0 ** 54
    t = _Pair(_pick(tiny, +(low * scale), low), zero) / _Pair(_pick(tiny, +(high * scale), high), zero)
    s = +(t.x * t.x)
    t = _Pair(s, (t.x + t.x) * t.y + (t.x * t.x - s)) + 1.0
    root = _sqrt(t.x + t.y)
    over = 1.0 / root
    t = (t + _product(root, root)) * _Pair(over, +(over * (1.0 - root * over)))
    t = t.scaled(0.5) * high
    out = t.x + t.y
    out = _pick(out.a != out.a, inf, out)
    out = _pick(low == 0.0, high, out)
    out = _pick((x.a != x.a) | (y.a != y.a), nan, out)
    return _pick((x == inf) | (y == inf), inf, out)


def _hypot(x, y):
    plain = lambda x, y: _N(_np.hypot(x.a, y.a))
    return _by_eights(_hypot_wide, plain)(x, y) if x.double else plain(x, y)


def _log_pair(d):
    """The logarithm of a pair, as a pair."""
    k, double = d.x.k, d.x.double
    e = _parted((d.x * k(1.0 / 0.75)).a)[1] - 1
    m = d.scaled(d.x.like(_two_to(-e)))
    x = (m + -1.0) / (m + 1.0)
    s = +(x.x * x.x)
    x2 = _Pair(s, (x.x + x.x) * x.y + (x.x * x.x - s))
    z = x2.x
    if double:
        z2 = +(z * z)
        high = z2 * 0.13860436390467167910856 + (z * 0.131699838841615374240845 + 0.153914168346271945653214)
        low = z2 * (z * 0.181816523941564611721589 + 0.22222224632662035403996) + (z * 0.285714285511134091777308 + 0.400000000000914013309483)
        t = +(z2 * z2) * high + low
        t = t * z + 0.666666666666664853302393
        two = 0.693147180559945286226764, 2.319046813846299558417771e-17
    else:
        t = 0.2392828464508056640625 * z + k(0.28518211841583251953125)
        t = t * z + k(0.400005877017974853515625)
        t = t * z + k(0.666666686534881591796875)
        two = k(0.69314718246459960938), k(-1.904654323148236017e-09)
    return (_Pair(*(d.x.full(v) for v in two)) * d.x.like(e)).less(x.scaled(2.0)).less(x2 * x * t)


def _sin_pi(d):
    """sin(pi d), as a pair."""
    u = 4.0 * d
    q = _np.trunc(u.a).astype("int64")
    q = (q + (q >= 0)) & ~1
    odd = (q & 2) == 2
    t = u - d.like(q)
    s = +(t * t)
    s2 = _product(t, t)
    at_odd, at_even = _SIN_PI[d.double]
    k = lambda i: _pick(odd, d.full(at_odd[i]), at_even[i])
    n = len(at_odd) - 4
    u = k(0)
    for i in range(1, n):
        u = u * s + k(i)
    x = _first(+(u * s), _Pair(k(n), k(n + 1)))
    x = s2 * x + _Pair(k(n + 2), k(n + 3))
    x = x * _both(odd, s2, _Pair(t, d.full(0.0)))
    x = _both(odd, x + 1.0, x)
    down = (q & 4) == 4
    return _Pair(_pick(down, -x.x, x.x), _pick(down, -x.y, x.y))


def _first(x, p):
    """x + p for a number and a pair."""
    s = x + p.x
    v = s - x
    return _Pair(s, (x - (s - v)) + (p.x - v) + p.y)


def _gamma_pair(a):
    """The gamma function of a, as a pair c, whose exponential is a factor of it, and a pair that is the other factor."""
    zero, one, double = a.full(0.0), a.full(1.0), a.double
    tiny, low = abs(a) < a.k(1e-306 if double else 1e-30), a < 0.5
    s = 1.0 - a
    v = s - 1.0
    x = _both(tiny, _Pair(zero, zero), _both(low, _Pair(s, (1.0 - (s - v)) + (-a - v)), _Pair(a, zero)))
    middle, large = (x.x >= 0.5) & (x.x <= a.k(1.1 if double else 1.2)), x.x >= a.k(2.3)
    y = ((x + 1.0) * x).tidy()
    steps = 5.0 if double else 3.0
    for i in range(2, int(steps)):
        y = ((x + float(i)) * y).tidy()
    rising = large & (x.x <= 7.0)
    top = _both(rising, y, _Pair(one, zero))
    x = _both(rising, x + steps, x)
    t = _pick(large, 1.0 / x.x, (x + _pick(middle, a.full(-1.0), -2.0)).tidy().x)
    table = _LGAMMA[double]
    k = lambda i: _pick(large, a.full(table[i][0]), _pick(middle, a.full(table[i][1]), table[i][2]))
    u = k(0)
    for i in range(1, len(table) - 3):
        u = u * t + k(i)
    half_log_2pi, log_pi, log_scale = _LGAMMA_LOGS[double]
    y = (x + -0.5) * _log_pair(x) + -x
    y = y + _Pair(*map(a.full, half_log_2pi))
    z = _product(u, t)
    for i in (-3, -2):
        z = (z + k(i)) * t
    z = (z + k(-1)) * t
    c = _both(large, y, z)
    below = _both(large, _product(u, t) + 1.0, _Pair(one, zero))
    c = _both(tiny, _Pair(*map(a.full, log_scale)), _both(low, _Pair(*map(a.full, log_pi)) + -c, c))
    above = _both(tiny, _Pair(one, zero), _both(low, top, below))
    if low.any():
        wide = 2.0 ** (28 if double else 12)
        x = below * _sin_pi(a - _N(_np.trunc((a * (1.0 / wide)).a)) * wide)
    below = _both(tiny, _Pair(+(a * a.k(2.0 ** (120 if double else 60))), zero), _both(low, x, top))
    return c, above / below


def _log_gamma(a):
    c, d = _gamma_pair(a)
    down = _np.signbit(d.x.a)
    y = c + _log_pair(_Pair(abs(d.x), _pick(down, -d.y, d.y)))
    r = y.x + y.y
    poles = (abs(a) == inf) | (a <= 0.0) & (a.a == _np.floor(a.a)) | ((a.a == a.a) & (r.a != r.a))
    return _pick(poles, inf, r)


# the polynomials for a number from 2.3 on, one from 0.5 to about 1.2, and the rest; float32's and float64's
_LGAMMA = {
    False: [
        (0.0008394987206720873, 0.9435157776, 0.000110248955),
        (-5.171790908260592e-05, 0.8670063615, 8.160019934e-05),
        (-0.0005921664373536939, 0.4826702476, 0.0001528468856),
        (6.972813758365857e-05, -0.08855129778, -0.0002355068718),
        (0.0007840392217200666, 0.1013825238, 0.0004962242092),
        (-0.00022947209362139917, -0.1493408978, -0.001193488017),
        (-0.0026813271604938273, 0.169750914, 0.002891599433),
        (0.003472222222222222, -0.2072454542, -0.007385451812),
        (0.08333333333333333, 0.2705872357, 0.02058077045),
        (0.0, -0.400686534596171, -0.06735230282973824),
        (0.0, 0.8224669601426431, 0.3224670339289812),
        (0.0, -0.577215665946766, 0.42278433508748436),
    ],
    True: [
        (-156.80141270402274, 29.479167728276142, 7.074816000864609e-08),
        (1.1208044642899115, 128.145969182782, 4.0092443330087304e-07),
        (13.397985455142589, 261.7544025784515, 1.040114641628247e-06),
        (-0.1165462765994632, 328.70228556857904, 1.5083491507333292e-06),
        (-1.3918010932653375, 281.8145867730348, 1.288143074933901e-06),
        (0.015056113040026424, 172.86704146735596, 4.744167749884994e-07),
        (0.17954011706123485, 77.48735764030417, -6.55481630654249e-08),
        (-0.0024817436002649977, 25.128566430809308, -3.1892524714526e-07),
        (-0.02952788094569912, 5.766792106140077, 1.3588838214703554e-07),
        (0.0005401647678926045, 0.7270275473996181, -4.343931277157336e-07),
        (0.00640336283380807, 0.08396709124579148, 9.72478589740678e-07),
        (-0.00016251626278391583, -0.08211558669746805, -2.036886057225966e-06),
        (-0.0019144384985654776, 0.06828831828341884, 4.373363141819726e-06),
        (7.204895416020011e-05, -0.07712481339961672, -9.439951268304009e-06),
        (0.0008394987206720873, 0.08337492023017315, 2.0507270303763898e-05),
        (-5.171790908260592e-05, -0.09094964931456243, -4.492620183431184e-05),
        (-0.0005921664373536939, 0.10009963135759294, 9.945751236071876e-05),
        (6.972813758365857e-05, -0.11133428615442077, -0.00022315475990349832),
        (0.0007840392217200666, 0.1255096673213021, 0.0005096695247101968),
        (-0.00022947209362139917, -0.14404989678430544, -0.001192753911667887),
        (-0.0026813271604938273, 0.16955717700419498, 0.0028905103307422103),
        (0.003472222222222222, -0.20738555102840928, -0.007385551028674462),
        (0.08333333333333333, 0.2705808084277816, 0.020580808427784553),
        (0.0, -0.4006856343865315, -0.0673523010531981),
        (0.0, 0.8224670334241132, 0.3224670334241132),
        (0.0, -0.5772156649015329, 0.42278433509846713),
    ],
}
# log(2 pi) / 2, log(pi), and the logarithm of the power of 2 that the tiniest numbers are multiplied by
_LGAMMA_LOGS = {
    False: ((0.9189385175704956, 1.563417661998301e-08), (1.1447298526763916, 3.317300922844879e-08), (41.588829040527344, 1.7930693729795166e-06)),
    True: ((0.91893853320467278056, -3.8782941580672414498e-17), (1.1447298858494001639, 1.026595116270782638e-17), (83.1776616671934334590333, 3.67103459631568507221878e-15)),
}
# the two polynomials for sin(pi d): where d is nearer to a half, and to a whole number
_SIN_PI = {
    False: ((-0.2430611801e-7, +0.3590577080e-5, -0.3259917721e-3, 0.015854343771934509277, 4.4940051354032242811e-10, -0.30842512845993041992, -9.0728339030733922277e-09),
            (+0.3093842054e-6, -0.3657307388e-4, +0.2490393585e-2, -0.080745510756969451904, -1.3373665339076936258e-09, 0.78539818525314331055, -2.1857338617566484855e-08)),
    True: ((9.94480387626843774090208e-16, -3.89796226062932799164047e-13, 1.150115825399960352669010e-10, -2.46113695010446974953590e-08, 3.590860448590527540050620e-06,
            -0.000325991886927389905997954, 0.0158543442438155018914259, -1.04693272280631521908845e-18, -0.308425137534042437259529, -1.95698492133633550338345e-17),
           (-2.02461120785182399295868e-14, 6.948218305801794613277840e-12, -1.75724749952853179952664e-09, 3.133616889668683928784220e-07, -3.65762041821615519203610e-05,
            0.0024903945701927185027435600, -0.0807455121882807852484731, 3.61852475067037104849987e-18, 0.785398163397448278999491, 3.06287113727155002607105e-17)),
}


# ---- the gamma function's family ------------------------------------------------------------------

_DIGAMMA = [8.33333333333333333333E-2, -2.10927960927960927961E-2, 7.57575757575757575758E-3, -4.16666666666666666667E-3,
            3.96825396825396825397E-3, -8.33333333333333333333E-3, 8.33333333333333333333E-2]


def _digamma(x):
    def below(x):           # psi(1 - x) - pi / tan(pi x)
        part = _N(_np.modf(x.wide().a)[0])
        return _digamma(1.0 - x) - x.like(pi / _tan(pi * part))

    def above(x):
        result = x.full(0.0)
        while (small := x < 10.0).any():
            result, x = _pick(small, result - 1.0 / x, result), _pick(small, x + 1.0, x)

        def far(result, x):
            z = 1.0 / (x * x)
            return result + _log(x) - 0.5 / x - _pick(x < 1e17, z * _horner(z, _DIGAMMA), 0.0)
        return _ways([result, x], (lambda r, x: x == 10.0, lambda r, x: r + x.k(2.25175258906672110764)), (None, far))
    return _ways([x], (lambda x: x == 0.0, lambda x: _N(_np.copysign(_np.full(x.a.shape, inf, x.a.dtype), -x.a))),
                 (lambda x: (x < 0.0) & (x.a == _np.trunc(x.a)), lambda x: nan), (lambda x: x < 0.0, below), (None, above))


def _trigamma(x):
    low = x < 0.5
    s = _sin(x.k(pi) * x)
    pi2 = x.k(x.k(pi) * x.k(pi))
    result = _pick(low, 0.0 - pi2 / (s * s), 0.0)
    x = _pick(low, 1.0 - x, x)
    for _ in range(6):
        result, x = result + 1.0 / (x * x), x + 1.0
    z = 1.0 / (x * x)
    result = result + (1.0 + 1.0 / (2.0 * x) + z * (x.k(1 / 6) - z * (x.k(1 / 30) - z * x.k(1 / 42)))) / x
    return _pick(low, -result, result)


_ZETA = [12.0, -720.0, 30240.0, -1209600.0, 47900160.0, -1.8924375803183791606e9, 7.47242496e10, -2.950130727918164224e12,
         1.1646782814350067249e14, -4.5979787224074726105e15, 1.8152105401943546773e17, -7.1661652561756670113e18]
_TINY = 1.11022302462515654042E-16


def _zeta(x, q):
    """Hurwitz's zeta function; float32 numbers are worked out as float64 ones."""
    def series(x, q):
        out = _np.empty(x.a.shape, _F8)
        places = _np.arange(x.a.size)
        s, x, a = _pow(q, -x).wide(), x.wide(), q.wide()
        b, i = s.full(0.0), 0

        def finished(done, *rest):
            """Puts away the sums that no longer change, and goes on with the others."""
            nonlocal places
            if not done.any():
                return rest
            out[places[done]] = rest[0].a[done]
            places = places[~done]
            return [v[~done] for v in rest]
        waiting = []                # those whose first sum is long enough go on to the second part
        while places.size:
            if i >= 9 and (ready := ~(a <= 9.0)).any():
                waiting.append((places[ready], *[v.a[ready] for v in (s, x, a, b)]))
                places = places[~ready]
                s, x, a, b = (v[~ready] for v in (s, x, a, b))
                continue
            i += 1
            a = a + 1.0
            b = _pow(a, -x)
            s = s + b
            s, x, a, b = finished((-_TINY * s < b) & (b < _TINY * s), s, x, a, b)
        if waiting:
            places, *rest = (_np.concatenate(v) for v in zip(*waiting))
            s, x, w, b = (_N(v) for v in rest)
            s = s + b * w / (x - 1.0)
            s = s - 0.5 * b
            a, k = s.full(1.0), 0.0
            for c in _ZETA:
                if not places.size:
                    break
                a = +(a * (x + k))
                b = b / w
                t = a * b / c
                s = s + t
                s, x, w, b, a = finished(abs(t / s) < _TINY, s, x, w, b, a)
                k += 1.0
                a = +(a * (x + k))
                b = b / w
                k += 1.0
            out[places] = s.a
        return _N(out)
    whole = lambda v: v.a == _np.floor(v.a)
    return x.like(_ways([x, q], (lambda x, q: x == 1.0, lambda x, q: inf), (lambda x, q: x < 1.0, lambda x, q: nan),
                        (lambda x, q: (q <= 0.0) & whole(q), lambda x, q: inf), (lambda x, q: (q <= 0.0) & ~whole(x), lambda x, q: nan),
                        (None, lambda x, q: x.like(series(x, q)))))


def _polygamma(n, x):
    size = float(_exp(_lgamma(x.full(n)[:1] + 1.0)).a[0]) if x.a.size else 0.0
    return +((size if n % 2 else -size) * _zeta(x.full(n + 1), x))


def polygamma(n, input, *, out=None):
    if n < 0:
        raise RuntimeError("polygamma(n, x) does not support negative n.")
    if n == 0:
        return digamma(input, out=out)
    return _one("polygamma", _trigamma if n == 1 else lambda x: _polygamma(n, x), lambda g, x, o: g * polygamma(n + 1, x))(input, out=out)


gammaln = _one("lgamma", _log_gamma, lambda g, x, o: g * digamma(x))
digamma = _one("digamma", _digamma, lambda g, x, o: g * polygamma(1, x))
psi = digamma


def multigammaln(input, p, *, out=None):
    if input.dtype is _t.bool_:
        raise RuntimeError("The input tensor may not be a boolean tensor.")
    if p < 1:
        raise RuntimeError("p has to be greater than or equal to 1")
    d = input.dtype if input.dtype.category >= 2 else _t._STATE["float"]
    steps = _ops.arange(-p * 0.5 + 0.5, 0.5, 0.5, dtype=d)
    made = gammaln(steps + input.unsqueeze(-1)).sum(-1) + p * (p - 1) * _math.log(pi) * 0.25
    return made if out is None else _t._replace(out, made)


zeta = _two("zeta", _zeta, _no_gradient("zeta"), lambda g, a, b, o: g * -a * zeta(a + 1.0, b), halves=False)


# ---- the incomplete gamma functions ----------------------------------------------------------------

def _lanczos(x):
    """The Lanczos sum for the gamma function, scaled by an exponential."""
    def ratio(up, down, y):
        return _horner(y, up) / _horner(y, down)
    return _ways([x], (lambda x: abs(x) > 1.0, lambda x: ratio(_LANCZOS_N[::-1], _LANCZOS_D[::-1], 1.0 / x)), (None, lambda x: ratio(_LANCZOS_N, _LANCZOS_D, x)))


def _igamma_factor(a, x):
    """x ** a * exp(-x) / gamma(a)."""
    k, most = x.k, 7.09782712893383996843E2 if x.double else 88.72283905206835
    g = k(6.024680040776729583740234375)

    def apart(a, x):
        ax = a * _log(x) - x - _lgamma(a)
        return _pick(ax < -k(most), 0.0, _exp(ax))

    def near(a, x):
        f = a + g - 0.5
        size = _sqrt(f / k(_math.e)) / _lanczos(a)

        def small(a, x, f, size):
            return size * +(_exp(a - x) * _pow(x / f, a))

        def large(a, x, f, size):
            part = (x - a - g + 0.5) / f
            return x.like(size.wide() * _exp((a * (_log1p(part) - part)).wide() + x.wide() * (0.5 - g) / f.wide()))
        return _ways([a, x, f, size], (lambda a, x, *_: (a < 200.0) & (x < 200.0), small), (None, large))
    return _ways([a, x], (lambda a, x: abs(a - x).wide() > 0.4 * abs(a).wide(), apart), (None, near))


def _until(step, state, out, most=2000):
    """Runs step(*state) -> (who is done, their answers, the state after it) until every number is done."""
    made, places = _np.zeros(out.a.shape, out.a.dtype), _np.arange(out.a.size)
    for _ in range(most):
        done, answers, state = step(*state)
        if done.any():
            made[places[done]] = answers.a[done]
            left = ~done
            places, answers, state = places[left], answers[left], [v[left] if isinstance(v, _N) else v for v in state]
            if not places.size:
                break
    if places.size:
        made[places] = answers.a
    return _N(made)


def _small(x):
    return _TINY if x.double else 5.9604644775390625E-8


def _igamma_series(a, x):
    def sum_up(a, x, f):
        def step(a, x, r, c, total):
            r = r + 1.0
            c = +(c * (x / r))
            total = total + c
            return c <= _small(x) * total, total, (a, x, r, c, total)
        return _until(step, (a, x, a, x.full(1.0), x.full(1.0)), x) * f / a
    return _ways([a, x, _igamma_factor(a, x)], (lambda a, x, f: f == 0.0, lambda *_: 0.0), (None, sum_up))


def _igammac_series(a, x):
    def step(a, x, n, f, total):
        f = +(f * (-x / n))
        term = f / (a + n)
        total = total + term
        return abs(term) <= _small(x) * abs(total), total, (a, x, n + 1.0, f, total)
    total = _until(step, (a, x, 1.0, x.full(1.0), x.full(0.0)), x, 1999)
    log = _log(x)
    return -_expm1(a * log - _lgamma(1.0 + a)) - _exp(a * log - _lgamma(a)) * total


def _igammac_fraction(a, x):
    big, less = (4.503599627370496e15, 2.22044604925031308085e-16) if x.double else (16777216.0, 5.9604644775390625E-8)

    def sum_up(a, x, f):
        def step(c, y, z, p1, p2, q1, q2, total):
            c, y, z = c + 1.0, y + 1.0, z + 2.0
            yc = +(y * c)
            p = p1 * z - p2 * yc
            q = q1 * z - q2 * yc
            there = q != 0.0
            r = p / q
            off = _pick(there, abs((total - r) / r), 1.0)
            total = _pick(there, r, total)
            p2, p1, q2, q1 = p1, p, q1, q
            if (large := abs(p) > big).any():
                p2, p1, q2, q1 = (_pick(large, v * less, v) for v in (p2, p1, q2, q1))
            return off <= _small(x), total, (c, y, z, p1, p2, q1, q2, total)
        y = 1.0 - a
        z = x + y + 1.0
        p1, q1 = x + 1.0, +(z * x)
        return _until(step, (0.0, y, z, p1, x.full(1.0), q1, x, p1 / q1), x) * f
    return _ways([a, x, _igamma_factor(a, x)], (lambda a, x, f: f == 0.0, lambda *_: 0.0), (None, sum_up))


def _igamma_expansion(a, x, sign):
    """The uniform expansion for a large a and an x near it; sign is -1 for the lower function, 1 for the upper."""
    ratio, off, tiny = x / a, (x - a) / a, _small(x)
    eta = _sqrt(-2.0 * (_log1p(off) - off))
    eta = _pick(ratio > 1.0, eta, _pick(ratio < 1.0, -eta, 0.0))
    result = 0.5 * _erfc(float(sign) * eta * _sqrt(a / 2.0))
    powers = [x.full(1.0)]
    for _ in range(24):
        powers.append(+(eta * powers[-1]))
    total, scale, before, on = x.full(0.0), x.full(1.0), x.full(inf), _np.ones(x.a.shape, "bool")
    for k in range(25):
        row = _IGAM[25 * k:25 * k + 25]
        c, going = x.full(row[0]), on
        for n in range(1, 25):
            term = +(x.k(row[n]) * powers[n])
            c = _pick(going, c + term, c)
            going = going & ~(abs(term) < tiny * abs(c))
            if not going.any():
                break
        term = +(c * scale)
        size = abs(term)
        on = on & ~(size > before)
        total = _pick(on, total + term, total)
        on = on & ~(size < tiny * abs(total))
        if not on.any():
            break
        before, scale = size, scale / a
    wide = eta.wide()
    rest = float(sign) * _exp(-0.5 * a.wide() * wide * wide) * total.wide() / _sqrt(2.0 * float(_np.float32(pi)) * a).wide()
    return x.like(result.wide() + rest)


def _edges(lower):
    """What the lower or the upper function is where a or x is 0, infinite or out of bounds."""
    flip = lambda v: v if lower else 1.0 - v
    return ((lambda a, x: (x < 0.0) | (a < 0.0), lambda a, x: nan),
            (lambda a, x: a == 0.0, lambda a, x: _pick(x > 0.0, x.full(flip(1.0)), nan)),
            (lambda a, x: x == 0.0, lambda a, x: flip(0.0)),
            (lambda a, x: a == inf, lambda a, x: _pick(x == inf, x.full(nan), flip(0.0))),
            (lambda a, x: x == inf, lambda a, x: flip(1.0)))


def _near(a, x):
    off = abs(x - a) / a
    return (a > 20.0) & (a < 200.0) & (off < x.k(0.3)) | (a > 200.0) & (off < x.k(4.5) / _sqrt(a))


def _igammac(a, x):
    def by_lower(a, x):
        wide = x.wide().a
        return _np.where(wide > 1.1, x < a, _np.where(wide <= 0.5, -0.4 / _log(x).wide() < a.wide(), wide * 1.1 < a.wide().a))
    return _ways([a, x], *_edges(False), (_near, lambda a, x: _igamma_expansion(a, x, 1)), (by_lower, lambda a, x: 1.0 - _igamma_series(a, x)),
                 (lambda a, x: x.wide() > 1.1, _igammac_fraction), (None, _igammac_series))


def _igamma(a, x):
    return _ways([a, x], *_edges(True), (_near, lambda a, x: _igamma_expansion(a, x, -1)),
                 (lambda a, x: (x > 1.0) & (x > a), lambda a, x: 1.0 - _igammac(a, x)), (None, _igamma_series))


def _density(g, a, x):
    return ((a - 1.0) * _t.log(x) - x - gammaln(a if isinstance(a, Tensor) else _ops.full((), a, dtype=x.dtype))).exp()


gammainc = _two("igamma", _igamma, _no_gradient("igamma: input"), lambda g, a, x, o: g * _density(g, a, x), numbers=False)
gammaincc = _two("igammac", _igammac, _no_gradient("igammac: input"), lambda g, a, x, o: -g * _density(g, a, x), numbers=False)


# ---- the error function's family ---------------------------------------------------------------------

_ROOT_PI = 0.56418958354775628694807945156         # one over it


def _erfinv(y):
    k = y.k
    a, b = [k(v) for v in (-0.140543331, 0.914624893, -1.645349621, 0.886226899)], [k(v) for v in (0.012229801, -0.329097515, 1.442710462, -2.118377725)]
    c, d = [k(v) for v in (1.641345311, 3.429567803, -1.624906493, -1.970840454)], [k(v) for v in (1.637067800, 3.543889200)]
    slope = k(2.0 * k(_ROOT_PI))

    def poly(z, table):
        out = table[0] * z + table[1]
        for v in table[2:]:
            out = out * z + v
        return out

    def middle(y):
        z = +(y * y)
        return correct(y * poly(z, a) / (poly(z, b) * z + 1.0), y)

    def ends(y):
        z = _sqrt(-_log((1.0 - abs(y)) / 2.0))
        return correct(_N(_np.copysign(poly(z, c).a, y.a)) / (poly(z, d) * z + 1.0), y)

    def correct(x, y):
        for _ in range(2):
            x = x - (_erf(x) - y) / (slope * _exp(-x * x))
        return x
    return _ways([y], (lambda y: abs(y) > 1.0, lambda y: nan), (lambda y: abs(y) == 1.0, lambda y: y * inf), (lambda y: abs(y) <= k(0.7), middle), (None, ends))


def _ndtri(y0):
    k = y0.k
    low = k(0.13533528323661269189)

    def inside(y0):
        upper = y0 > k(1.0 - low)
        y = _pick(upper, 1.0 - y0, y0)
        return _ways([y, _pick(upper, y0.full(1.0), -1.0)], (lambda y, side: y > low, middle), (None, tail))

    def middle(y, side):
        y = y - 0.5
        z = +(y * y)
        return (y + y * (z * _horner(z, _NDTRI_P0) / _horner(z, _NDTRI_Q0))) * k(2.50662827463100050242E0)

    def tail(y, side):
        x = _sqrt(-2.0 * _log(y))
        x0, z = x - _log(x) / x, 1.0 / x
        x1 = _pick(x < 8.0, z * _horner(z, _NDTRI_P1) / _horner(z, _NDTRI_Q1), z * _horner(z, _NDTRI_P2) / _horner(z, _NDTRI_Q2))
        return (x0 - x1) * side
    return _ways([y0], (lambda y: y == 0.0, lambda y: -inf), (lambda y: y == 1.0, lambda y: inf), (lambda y: (y < 0.0) | (y > 1.0), lambda y: nan), (None, inside))


def _erfcx(x):
    def by_table(x):
        y = 400.0 / (4.0 + x)
        row = _np.minimum(y.a.astype("int64"), 99)
        t = (2.0 * y - y.like((2 * row + 1).astype(_F4))).wide()
        at = [_N(_np.array(_ERFCX[i::7], dtype=_F8)[row]) for i in range(7)]
        out = at[6]
        for c in at[5::-1]:
            out = c + out * t
        return x.like(_pick(y >= 100.0, 1.0, out))

    def far(x):
        square = +(x * x)
        if x.double:
            top, low = square * (x * x + 4.5) + 2.0, square * (x * x + 5.0) + 3.75
        else:
            top, low = square.wide() * (square.wide() + 4.5) + 2.0, (square * (x * x + 5.0)).wide() + 3.75
        return x.like(x.k(_ROOT_PI) * top / (x.wide() * low))
    return _ways([x], (lambda x: x.a != x.a, lambda x: x), (lambda x: x > 5e7, lambda x: x.k(_ROOT_PI) / x), (lambda x: x > 50.0, far),
                 (lambda x: x >= 0.0, by_table), (lambda x: x.wide() < -26.7, lambda x: inf), (lambda x: x.wide() < -6.1, lambda x: 2.0 * _exp(x * x)),
                 (None, lambda x: 2.0 * _exp(x * x) - by_table(-x)))


def _log_ndtr(x):
    def low(t, x):
        return _log(_erfcx(-t) / 2.0) - t * t
    return _ways([+(x * x.k(_math.sqrt(0.5))), x], (lambda t, x: x < -1.0, low), (None, lambda t, x: _log1p(-_erfc(t) / 2.0)))


def _entr(x):
    return _ways([x], (lambda x: x.a != x.a, lambda x: x), (lambda x: x > 0.0, lambda x: -x * _log(x)), (lambda x: x == 0.0, lambda x: 0.0), (None, lambda x: -inf))


def _times_log(log):
    return lambda x, y: _ways([x, y], (lambda x, y: y.a != y.a, lambda x, y: nan), (lambda x, y: x == 0.0, lambda x, y: 0.0), (None, lambda x, y: x * log(y)))


def _quiet(fn, edge):
    """The gradient of x * log(y) for x: 0 where x is, and y is at or under the edge."""
    def back(g, a, b, o):
        made = fn(g, b)
        low = (b <= edge) if isinstance(b, Tensor) else b <= edge
        return made if low is False else made.masked_fill((a == 0.0) & low if isinstance(b, Tensor) else a == 0.0, 0.0)
    return back


_TWO_OVER_ROOT_PI = 1.12837916709551257390
erfinv = _one("erfinv", _erfinv, lambda g, x, o: (0.785398163397448309616 * _TWO_OVER_ROOT_PI) * o.pow(2).exp() * g, "o")
erfcx = _one("erfcx", _erfcx, lambda g, x, o: (2.0 * x * o - _TWO_OVER_ROOT_PI) * g, "xo", halves=False)
ndtri = _one("ndtri", _ndtri, lambda g, x, o: g * (1.57079632679489661923 * 1.41421356237309504880 * _TWO_OVER_ROOT_PI) * (o.square() * 0.5).exp(), "o", halves=False)
log_ndtr = _one("log_ndtr", _log_ndtr, lambda g, x, o: g * (_TWO_OVER_ROOT_PI * 1.41421356237309504880 * 0.25) * (o + x.pow(2) * 0.5).neg().exp(), "xo", halves=False)
entr = _one("entr", _entr, lambda g, x, o: g * -(1 + x.log()))
xlogy = _two("xlogy", _times_log(_log), _quiet(lambda g, b: xlogy(g, b), 0.0), lambda g, a, b, o: g * a / b)
xlog1py = _two("xlog1py", _times_log(_log1p), _quiet(lambda g, b: xlog1py(g, b), -1.0), lambda g, a, b, o: g * a / (b + 1))


def ndtr(input, *, out=None):
    made = (1 + _t.erf(input * 0.70710678118654752440)) * 0.5
    return made if out is None else _t._replace(out, made)


def _sleef(name):
    code = _t._MATH[name]
    return lambda x: _N(_t._native_math(code, _bare(x))) if _bare(x).size else x


def logit(input, eps=None, *, out=None):
    def odds(log):
        def fn(x):
            if eps is not None:
                low = x.k(eps)
                high = x.k(1.0 - low)
                x = _pick(x < low, low, _pick(x > high, high, x))
            return log(x / (1.0 - x))
        return fn

    def back(g, x, o):
        low, high = (0.0, 1.0) if eps is None else (eps, 1.0 - eps)
        return where((x >= low) & (x <= high), g / (x * (1.0 - x)), nan if eps is None else 0.0)
    return _one("logit", _by_eights(odds(_sleef("log")), odds(_log)), back)(input, out=out)


def _sinc(x):
    def wave(x):
        y = +(x.k(pi) * x)
        return _sin(y) / y
    return _ways([x], (lambda x: x == 0.0, lambda x: 1.0), (None, wave))


def _sinc_back(g, x, o):
    scaled, square = x * pi, x * x * pi
    slope = (scaled * scaled.cos() - scaled.sin()) / square
    return where(square == 0.0, 0.0, g * (slope if x.dtype.category < 3 else slope.conj()))


_real_sinc = _one("sinc", _sinc, _sinc_back)


def sinc(input, *, out=None):
    if input.dtype.category < 3:
        return _real_sinc(input, out=out)
    with _t.no_grad():
        y = _wrap(input._a) * pi
        made = where(y == 0, 1.0, y.sin() / y)
    made = _made(made._a, "SincBackward0", (input,), lambda g: (_sinc_back(g, input, None),), (input,))
    return made if out is None else _t._replace(out, made)


# ---- Bessel's functions and Airy's ---------------------------------------------------------------------

def _i_scaled(x, near, far):
    """The Chebyshev series that exp(-x) times a modified Bessel function of the first kind comes from, for x >= 0:
    the one for x up to 8, or the one beyond."""
    return _ways([x], (lambda x: x <= 8.0, lambda x: _chebyshev(x / 2.0 - 2.0, near)), (None, lambda x: _chebyshev(32.0 / x - 2.0, far)))


def _i0(x):
    x = abs(x)
    return _ways([x], (lambda x: x <= 8.0, lambda x: _exp(x) * _i_scaled(x, _I0E_A, _I0E_B)), (None, lambda x: _exp(x) * _i_scaled(x, _I0E_A, _I0E_B) / _sqrt(x)))


def _i0e(x):
    x = abs(x)
    return _ways([x], (lambda x: x <= 8.0, lambda x: _i_scaled(x, _I0E_A, _I0E_B)), (None, lambda x: _i_scaled(x, _I0E_A, _I0E_B) / _sqrt(x)))


def _signed(x, size):
    return _pick(x < 0.0, -size, size)


def _i1(x, short=True, order=0):
    """`short`: float32 numbers need only the last terms of the series. `order`: which product is worked out first."""
    near, far = (_I1E_A[-17:], _I1E_B[-7:]) if short and not x.double else (_I1E_A, _I1E_B)
    small = (lambda x: _exp(x) * x * _i_scaled(x, near, far)) if order == 0 else lambda x: _i_scaled(x, near, far) * x * _exp(x)
    return _signed(x, _ways([abs(x)], (lambda x: x <= 8.0, small), (None, lambda x: _exp(x) * _i_scaled(x, near, far) / _sqrt(x))))


def _i1e(x):
    near, far = (_I1E_A, _I1E_B) if x.double else (_I1E_A[-17:], _I1E_B[-7:])
    return _signed(x, _ways([abs(x)], (lambda x: x <= 8.0, lambda x: _i_scaled(x, near, far) * x), (None, lambda x: _i_scaled(x, near, far) / _sqrt(x))))


def _k_ways(near, far):
    """A modified Bessel function of the second kind: infinite at 0, nothing below it."""
    return lambda x: _ways([x], (lambda x: x == 0.0, lambda x: inf), (lambda x: x < 0.0, lambda x: nan), (lambda x: x <= 2.0, near), (None, far))


def _k_series(y, table):
    """As _chebyshev, but what is halved is not worked out yet."""
    b0, b1, b2 = y.full(table[0]), y.full(0.0), None
    for c in table[1:]:
        b2, b1 = b1, b0
        b0 = y * b1 - b2 + y.k(c)
    return 0.5 * (b0 - b2)


def _k0_near(scaled):
    def near(x):
        half = _k_series(x * x - 2.0, _MODIFIED_BESSEL_K0_A)
        if scaled:
            return (half - _log(0.5 * x) * _i0(x)) * _exp(x)
        return x.like(half.wide() - _log((0.5 * x).wide()) * _i0(x).wide())
    return near


def _k1_near(scaled):
    def near(x):
        made = _log(0.5 * x) * _i1(x, False, 1) + _k_series(x * x - 2.0, _MODIFIED_BESSEL_K1_A) / x
        return made * _exp(x) if scaled else made
    return near


def _k_far(order, scaled):
    def far(x):
        size = +_k_series(8.0 / x - 2.0, _MODIFIED_BESSEL_K1_B if order else _MODIFIED_BESSEL_K0_B)
        return (size if scaled else _exp(-x) * size) / _sqrt(x)
    return far


def _waves(x, names, cosine, shift):
    """The expansion all four functions of the first and second kind have beyond 5."""
    square = 25.0 / (x * x) if shift < 1 else 5.0 / x * (5.0 / x)
    square = +square
    p, pq, q, qq = (_horner(square, t) for t in names)
    sine, cos = _sin_cos(x - x.k(shift))
    if cosine:
        made = p / pq * cos - +(5.0 / x * (q / qq) * sine)
    else:
        made = p / pq * sine + +(5.0 / x * (q / qq) * cos)
    return made * x.k(0.797884560802865355879892119868763737) / _sqrt(x)


_QUARTER, _THREE_QUARTERS = 0.785398163397448309615660845819875721, 2.356194490192344928846982537459627163


def _j0(x):
    def near(x):
        square = +(x * x)
        return (x * x - x.k(5.78318596294678452118e+00)) * (x * x - x.k(3.04712623436620863991e+01)) * _horner(square, _J0_RP) / _horner(square, _J0_RQ)
    return _ways([abs(x)], (lambda x: x < x.k(0.00001), lambda x: 1.0 - x * x / 4.0), (lambda x: x <= 5.0, near),
                 (None, lambda x: _waves(x, (_J0_PP, _J0_PQ, _J0_QP, _J0_QQ), True, _QUARTER)))


def _j1(x):
    def near(x):
        square = +(x * x)
        return (_horner(square, _J1_RP) / _horner(square, _J1_RQ) * x * (x * x - x.k(1.46819706421238932572e+01))
                * (x * x - x.k(4.92184563216946036703e+01)))
    return _signed(x, _ways([_pick(x < 0.0, -x, x)], (lambda x: x <= 5.0, near), (None, lambda x: _waves(x, (_J1_PP, _J1_PQ, _J1_QP, _J1_QQ), True, _THREE_QUARTERS))))


_TWO_OVER_PI = 0.636619772367581343075535053490057448


def _y0(x):
    def near(x):
        square = +(x * x)
        return _horner(square, _Y0_YP) / _horner(square, _Y0_YQ) + x.k(_TWO_OVER_PI) * _log(x) * _j0(x)
    return _ways([x], (lambda x: x == 0.0, lambda x: -inf), (lambda x: x < 0.0, lambda x: nan), (lambda x: x <= 5.0, near),
                 (None, lambda x: _waves(x, (_J0_PP, _J0_PQ, _J0_QP, _J0_QQ), False, _QUARTER)))


def _y1(x):
    def near(x):
        square = +(x * x)
        return x * (_horner(square, _Y1_YP) / _horner(square, _Y1_YQ)) + +(x.k(_TWO_OVER_PI) * (_j1(x) * _log(x) - 1.0 / x))
    return _ways([x], (lambda x: x == 0.0, lambda x: -inf), (lambda x: x < 0.0, lambda x: nan), (lambda x: x <= 5.0, near),
                 (None, lambda x: _waves(x, (_J1_PP, _J1_PQ, _J1_QP, _J1_QQ), False, _THREE_QUARTERS)))


def _airy_ai(x):
    def waves(x):
        z = 1.0 / (-2.0 * x * _sqrt(-x) / 3.0)
        square = +(z * z)
        afn, afd, agn, agd = (_horner(square, t) for t in (_AIRY_AFN, _AIRY_AFD, _AIRY_AGN, _AIRY_AGD))
        t = -2.0 * x * _sqrt(-x) / 3.0 + x.k(0.25 * x.k(pi))
        sine, cos = _sin_cos(t)
        return x.k(5.64189583547756286948e-01) / _sqrt(_sqrt(-x)) * (sine * (1.0 + square * afn / afd) - +(cos * (z * agn / agd)))

    def fading(x):
        zeta = 2.0 * x * _sqrt(x) / 3.0
        back = 1.0 / zeta
        return x.k(5.64189583547756286948e-01) * (_horner(back, _AIRY_AN) / _horner(back, _AIRY_AD)) / (2.0 * _sqrt(_sqrt(x)) * _exp(zeta))

    def series(x):
        cube, close = +(x * x * x), 2.220446049250313e-16 if x.double else 1.1920928955078125e-07

        def step(cube, m, n, f, g, k):
            m = +(m * cube) / (k + 1.0)
            n = +(n * cube) / (k + 2.0) / (k + 3.0)
            m = m / (k + 2.0)
            f, g = f + m, g + n
            return ~(abs(m / f) > close), f.k(0.355028053887817239260) * f - +(f.k(0.258819403792806798405) * g), (cube, m, n, f, g, k + 3.0)
        return _until(step, (cube, x.full(1.0), x, x.full(1.0), x, 1.0), x)
    return _ways([x], (lambda x: abs(x) == inf, lambda x: nan), (lambda x: x > x.k(103.892), lambda x: 0.0), (lambda x: x < x.k(-2.09), waves),
                 (lambda x: x >= x.k(2.09), fading), (None, series))


def _spherical_j0(x):
    def near(x):
        square, out = +(x * x), x.k(1 / x.k(6227020800.0))
        for c in (-39916800.0, 362880.0, -5040.0, 120.0, -6.0, 1.0):
            out = square * out + x.k(1 / x.k(c))
        return out
    return _ways([x], (lambda x: abs(x) == inf, lambda x: 0.0), (lambda x: abs(x) < 0.5, near), (None, lambda x: _sin(x) / x))


def _order_one(slope):
    """The gradient of a function of order 1, which is `slope(x, o)` except close to 0, where it is a half."""
    def back(g, x, o):
        least = _np.finfo(x._a.dtype).eps
        near = x.abs() <= float(least)
        x = where(near, float(least), x)
        return g * where(near, 0.5, slope(x, o))
    return back


i0 = _one("i0", _i0, lambda g, x, o: g * i1(x))
i0e = _one("i0e", _i0e, lambda g, x, o: g * (i1e(x) - x.sgn() * o), "xo")
i1 = _one("i1", _i1, _order_one(lambda x, o: i0(x) - o * x.reciprocal()), "xo")
i1e = _one("i1e", _i1e, _order_one(lambda x, o: i0e(x) - o * (x.sgn() + x.reciprocal())), "xo")
airy_ai = _one("airy_ai", _airy_ai, halves=False)
bessel_j0 = _one("bessel_j0", _j0, lambda g, x, o: g * -bessel_j1(x), halves=False)
bessel_j1 = _one("bessel_j1", _j1, _order_one(lambda x, o: bessel_j0(x) - o * x.reciprocal()), "xo", halves=False)
bessel_y0 = _one("bessel_y0", _y0, lambda g, x, o: g * -bessel_y1(x), halves=False)
bessel_y1 = _one("bessel_y1", _y1, lambda g, x, o: g * where(x == 0, inf, bessel_y0(x) - o * x.reciprocal()), "xo", halves=False)
modified_bessel_i0 = _one("modified_bessel_i0", _i0, lambda g, x, o: g * modified_bessel_i1(x), halves=False)
modified_bessel_i1 = _one("modified_bessel_i1", lambda x: _i1(x, False, 1), _order_one(lambda x, o: modified_bessel_i0(x) - o * x.reciprocal()), "xo", halves=False)
modified_bessel_k0 = _one("modified_bessel_k0", _k_ways(_k0_near(False), _k_far(0, False)), lambda g, x, o: g * -modified_bessel_k1(x), halves=False)
modified_bessel_k1 = _one("modified_bessel_k1", _k_ways(_k1_near(False), _k_far(1, False)),
                          lambda g, x, o: g * -(modified_bessel_k0(x) + o * x.reciprocal()), "xo", halves=False)
scaled_modified_bessel_k0 = _one("scaled_modified_bessel_k0", _k_ways(_k0_near(True), _k_far(0, True)), halves=False)
scaled_modified_bessel_k1 = _one("scaled_modified_bessel_k1", _k_ways(_k1_near(True), _k_far(1, True)), halves=False)
spherical_bessel_j0 = _one("spherical_bessel_j0", _spherical_j0, halves=False)


# ---- orthogonal polynomials ------------------------------------------------------------------------------
# x and the degree n are broadcast together. A degree is cut to a whole number; below 0 the answer is 0.

def _grow(x, n, q, step, start):
    """The n-th polynomial from 1, `q` and the recurrence step(k, q, p), each for its own n. `start` is the first n the
    recurrence is asked for."""
    p, r = x.full(1.0), q
    for k in range(start, int(n.max()) + 1):
        on = (k <= n) & (q.a == q.a)
        if not on.any():
            break
        r = _pick(on, step(k, q, p), r)
        p, q = _pick(on, q, p), _pick(on, r, q)
    return r


def _polynomial(name, body):
    def compute(x, n):
        n = _N(_np.where(_np.isfinite(n.a), n.a, -1).astype("int64"))
        return _ways([x, n], (lambda x, n: n < 0, lambda x, n: 0.0), (None, lambda x, n: body(x, n.a)))
    return _two(name, compute, halves=False)


def _odd(x, n, size):
    """size, with the sign of (-1) ** n."""
    return x.like(_np.where(n % 2 == 0, size, -size))


def _trigonometric(kind, n, t):
    """The four polynomials of Chebyshev between -1 and 1, where x = cos(t)."""
    many = lambda a: t.like(a)
    with_half = many(n) + 0.5
    if kind == "t":
        return _cos(many(n) * t)
    if kind == "u":
        low = _sin(t)
        return _ways([low, many(n + 1) * t, many(n + 1), _cos(t)], (lambda s, *_: s != 0.0, lambda s, a, *_: _sin(a) / s),
                     (None, lambda s, a, m, x: m * _cos(a) / x))
    if kind == "v":
        return _ways([_sin(t / 2.0), with_half * t, t / 2.0, many(n)], (lambda s, *_: s != 1.0, lambda s, a, h, m: _cos(a) / _cos(h)),
                     (None, lambda s, a, h, m: _odd(m, m.a, m.a + m.a + 1)))
    return _ways([_cos(t / 2.0), with_half * t, t / 2.0, many(n + n + 1)], (lambda c, *_: c != 1.0, lambda c, a, h, m: _sin(a) / _sin(h)), (None, lambda c, a, h, m: m))


def _chebyshev_kind(kind, shifted, most):
    """Chebyshev's polynomials of one of the four kinds; `shifted` to run from 0 to 1. Beyond degree `most` they are worked out from angles."""
    def body(x, n):
        ends = {"t": (lambda n: 1, lambda n: 1), "u": (lambda n: n + 1, lambda n: n + 1), "v": (lambda n: 1, lambda n: n + n + 1), "w": (lambda n: n + n + 1, lambda n: 1)}[kind]
        n = _N(n)

        def rising(x, n):
            y = x + x - 1.0 if shifted else x
            twice = y + y
            first = {"t": lambda: y, "u": lambda: twice, "v": lambda: twice - 1.0, "w": lambda: twice + 1.0}[kind]()
            return _ways([_grow(x, n.a, first, lambda k, q, p: twice * q - p, 2), n], (lambda r, n: n == 0, lambda r, n: 1.0), (None, lambda r, n: r))
        at = (lambda x: x == 1.0, lambda x: x == 0.0) if shifted else (lambda x: x == 1.0, lambda x: x == -1.0)
        inside = lambda x: abs(x + x - 1.0) < 1.0 if shifted else abs(x) < 1.0
        return _ways([x, n], (lambda x, n: at[0](x), lambda x, n: x.like(x.full(1.0).a * ends[0](n.a))), (lambda x, n: at[1](x), lambda x, n: _odd(x, n.a, x.full(1.0).a * ends[1](n.a))),
                     (lambda x, n: (n > most) & inside(x), lambda x, n: _trigonometric(kind, n.a, _acos(x + x - 1.0 if shifted else x))), (None, rising))
    return body


def _degrees(first, step, start, ahead=()):
    """A polynomial by its recurrence alone: 1, first(x), then step(x, k, q, p) from k = start."""
    def body(x, n):
        return _ways([x, _N(n)], *ahead, (lambda x, n: n == 0, lambda x, n: 1.0),
                     (None, lambda x, n: _grow(x, n.a + start - 2, first(x), lambda k, q, p: step(x, k, q, p), start)))
    return body


chebyshev_polynomial_t = _polynomial("chebyshev_polynomial_t", _chebyshev_kind("t", False, 6))
chebyshev_polynomial_u = _polynomial("chebyshev_polynomial_u", _chebyshev_kind("u", False, 8))
chebyshev_polynomial_v = _polynomial("chebyshev_polynomial_v", _chebyshev_kind("v", False, 8))
chebyshev_polynomial_w = _polynomial("chebyshev_polynomial_w", _chebyshev_kind("w", False, 8))
shifted_chebyshev_polynomial_t = _polynomial("shifted_chebyshev_polynomial_t", _chebyshev_kind("t", True, 6))
shifted_chebyshev_polynomial_u = _polynomial("shifted_chebyshev_polynomial_u", _chebyshev_kind("u", True, 6))
shifted_chebyshev_polynomial_v = _polynomial("shifted_chebyshev_polynomial_v", _chebyshev_kind("v", True, 6))
shifted_chebyshev_polynomial_w = _polynomial("shifted_chebyshev_polynomial_w", _chebyshev_kind("w", True, 4))
_too_high = (lambda x, n: n > (512 if x.double else 128), lambda x, n: nan)
hermite_polynomial_h = _polynomial("hermite_polynomial_h", _degrees(lambda x: x + x, lambda x, k, q, p: (x + x) * q - +(float(2 * k - 2) * p), 2, (_too_high,)))
hermite_polynomial_he = _polynomial("hermite_polynomial_he", _degrees(lambda x: x, lambda x, k, q, p: x * q - +(float(k) * p), 1, (_too_high,)))
laguerre_polynomial_l = _polynomial("laguerre_polynomial_l", _degrees(
    lambda x: 1.0 - x, lambda x, k, q, p: ((float(2 * k) + (1.0 - x)) * q - +(float(k) * p)) / float(k + 1), 1, ((lambda x, n: x == 0.0, lambda x, n: 1.0),)))
legendre_polynomial_p = _polynomial("legendre_polynomial_p", _degrees(
    lambda x: x, lambda x, k, q, p: (float(2 * k + 1) * x * q - +(float(k) * p)) / float(k + 1), 1,
    ((lambda x, n: x == 1.0, lambda x, n: 1.0), (lambda x, n: x == -1.0, lambda x, n: _odd(x, n.a, x.full(1.0).a)))))


# the names torch has at the top for these
lgamma, mvlgamma, igamma, igammac = gammaln, multigammaln, gammainc, gammaincc


# ---- the constants --------------------------------------------------------------------------------

_I0E_A = _table("""
-4.4153416464793395e-18 3.3307945188222384e-17 -2.431279846547955e-16 1.715391285555133e-15 -1.1685332877993451e-14 7.676185498604936e-14 -4.856446783111929e-13
2.95505266312964e-12 -1.726826291441556e-11 9.675809035373237e-11 -5.189795601635263e-10 2.6598237246823866e-09 -1.300025009986248e-08 6.046995022541919e-08
-2.670793853940612e-07 1.1173875391201037e-06 -4.4167383584587505e-06 1.6448448070728896e-05 -5.754195010082104e-05 0.00018850288509584165
-0.0005763755745385824 0.0016394756169413357 -0.004324309995050576 0.010546460394594998 -0.02373741480589947 0.04930528423967071 -0.09490109704804764
0.17162090152220877 -0.3046826723431984 0.6767952744094761""")
_I0E_B = _table("""
-7.233180487874754e-18 -4.830504485944182e-18 4.46562142029676e-17 3.461222867697461e-17 -2.8276239805165836e-16 -3.425485619677219e-16 1.7725601330565263e-15
3.8116806693526224e-15 -9.554846698828307e-15 -4.150569347287222e-14 1.54008621752141e-14 3.8527783827421426e-13 7.180124451383666e-13 -1.7941785315068062e-12
-1.3215811840447713e-11 -3.1499165279632416e-11 1.1889147107846439e-11 4.94060238822497e-10 3.3962320257083865e-09 2.266668990498178e-08 2.0489185894690638e-07
2.8913705208347567e-06 6.889758346916825e-05 0.0033691164782556943 0.8044904110141088""")
_I1E_A = _table("""
2.7779141127610464e-18 -2.111421214358166e-17 1.5536319577362005e-16 -1.1055969477353862e-15 7.600684294735408e-15 -5.042185504727912e-14 3.223793365945575e-13
-1.9839743977649436e-12 1.1736186298890901e-11 -6.663489723502027e-11 3.625590281552117e-10 -1.8872497517228294e-09 9.381537386495773e-09 -4.445059128796328e-08
2.0032947535521353e-07 -8.568720264695455e-07 3.4702513081376785e-06 -1.3273163656039436e-05 4.781565107550054e-05 -0.00016176081582589674 0.0005122859561685758
-0.0015135724506312532 0.004156422944312888 -0.010564084894626197 0.024726449030626516 -0.05294598120809499 0.1026436586898471 -0.17641651835783406
0.25258718644363365""")
_I1E_B = _table("""
7.517296310842105e-18 4.414348323071708e-18 -4.6503053684893586e-17 -3.209525921993424e-17 2.96262899764595e-16 3.3082023109209285e-16 -1.8803547755107825e-15
-3.8144030724370075e-15 1.0420276984128802e-14 4.272440016711951e-14 -2.1015418427726643e-14 -4.0835511110921974e-13 -7.198551776245908e-13
2.0356285441470896e-12 1.4125807436613782e-11 3.2526035830154884e-11 -1.8974958123505413e-11 -5.589743462196584e-10 -3.835380385964237e-09
-2.6314688468895196e-08 -2.512236237870209e-07 -3.882564808877691e-06 -0.00011058893876262371 -0.009761097491361469 0.7785762350182801""")
_NDTRI_P0 = _table("""
-59.96335010141079 98.00107541859997 -56.67628574690703 13.931260938727968 -1.2391658386738125""")
_NDTRI_Q0 = _table("""
1 1.9544885833814176 4.676279128988815 86.36024213908905 -225.46268785411937 200.26021238006066 -82.03722561683334 15.90562251262117 -1.1833162112133""")
_NDTRI_P1 = _table("""
4.0554489230596245 31.525109459989388 57.16281922464213 44.08050738932008 14.684956192885803 2.1866330685079025 -0.1402560791713545 -0.03504246268278482
-0.0008574567851546854""")
_NDTRI_Q1 = _table("""
1 15.779988325646675 45.39076351288792 41.3172038254672 15.04253856929075 2.504649462083094 -0.14218292285478779 -0.03808064076915783 -0.0009332594808954574""")
_NDTRI_P2 = _table("""
3.2377489177694603 6.915228890689842 3.9388102529247444 1.3330346081580755 0.20148538954917908 0.012371663481782003 0.00030158155350823543
2.6580697468673755e-06 6.239745391849833e-09""")
_NDTRI_Q2 = _table("""
1 6.02427039364742 3.6798356385616087 1.3770209948908132 0.21623699359449663 0.013420400608854318 0.00032801446468212774 2.8924786474538068e-06
6.790194080099813e-09""")
_AIRY_AN = _table("""
0.346538101525629 12.007595273964581 76.27960536152345 168.08922493463058 159.75639135016442 70.53609068404442 14.026469116338967 1""")
_AIRY_AD = _table("""
0.5675945326387702 14.75625625848472 84.51389701414746 177.31808814540045 164.2346928715297 71.47784008255756 14.095913560783403 1""")
_AIRY_AFN = _table("""
-0.1316963234183318 -0.6264565444319123 -0.6931580360369335 -0.2797799815451191 -0.04919001326095003 -0.004062659235948854 -0.0001592764962392621
-2.776491081552329e-06 -1.6778769848911465e-08""")
_AIRY_AFD = _table("""
13.356042070655324 32.682503279522464 26.736704094149957 9.187074029072596 1.4752914677166642 0.11568717379518804 0.004402916416152112 7.547203482874142e-05
4.5185009297058035e-07""")
_AIRY_AGN = _table("""
0.01973399320916857 0.39110302961568827 1.0657989759959559 0.9391692298166502 0.35146565610554764 0.06338889196289255 0.005858041130483885 0.000282851600836737
6.98793669997261e-06 8.117892395543892e-08 3.415517847659236e-10""")
_AIRY_AGD = _table("""
9.30892908077442 19.835292871831214 15.564662893286462 5.476860694229755 0.9542936116189619 0.08645808263523921 0.004126565238242226 0.00010125908511650914
1.1716673321441352e-06 4.9183457006293e-09""")
_J0_PP = _table("""
0.0007969367292973471 0.08283523921074408 1.239533716464143 5.447250030587687 8.74716500199817 5.303240382353949 1""")
_J0_PQ = _table("""
0.0009244088105588637 0.08562884743544745 1.2535274390105895 5.470977403304171 8.761908832370695 5.306052882353947 1""")
_J0_QP = _table("""
-0.011366383889846916 -1.2825271867050931 -19.553954425773597 -93.20601521237683 -177.68116798048806 -147.07750515495118 -51.41053267665993 -6.050143506007285""")
_J0_QQ = _table("""
64.3178256118178 856.4300259769806 3882.4018360540163 7240.467741956525 5930.727011873169 2062.0933166032783 242.0057402402914""")
_J0_RP = _table("""
-4794432209.782018 1956174919465.5657 -249248344360967.72 9708622510473064.0""")
_J0_RQ = _table("""
499.563147152651 173785.4016763747 48440965.83399621 11185553704.535683 2112775201154.892 310518229857422.56 3.1812195594320496e+16 1.7108629408104315e+18""")
_J1_PP = _table("""
0.0007621256162081731 0.07313970569409176 1.1271960812968493 5.112079511468076 8.424045901417724 5.214515986823615 1""")
_J1_PQ = _table("""
0.0005713231280725487 0.06884559087544954 1.105142326340617 5.073863861286015 8.399855543276042 5.209828486823619 1""")
_J1_QP = _table("""
0.05108625947501766 4.982138729512334 75.82382841325453 366.7796093601508 710.8563049989261 597.4896124006136 211.68875710057213 25.207020585802372""")
_J1_QQ = _table("""
74.23732770356752 1056.4488603826283 4986.410583376536 9562.318924047562 7997.041604473507 2826.1927851763908 336.0936078106983""")
_J1_RP = _table("""
-899971225.7055594 452228297998.19403 -72749424522181.83 3682957328638529.0""")
_J1_RQ = _table("""
620.8364781180543 256987.25675774884 83514679.14319493 22151159547.97925 4749141220799.914 784369607876235.9 8.952223361846274e+16 5.322786203326801e+18""")
_Y0_YP = _table("""
15592.436785523574 -14663929.59039716 5435264770.518765 -982136065717.9115 87590639439536.7 -3466283033847297.0 4.4273326857256984e+16 -1.8495080043698668e+16""")
_Y0_YQ = _table("""
1041.2835366425984 626107.330137135 268919633.39381415 86400248710.3935 20297961275010.555 3171577528429750.5 2.5059625617265306e+17""")
_Y1_YP = _table("""
1263204747.9017804 -647355876379.1603 114509511541823.73 -8127702555013251.0 2.024394757135949e+17 -7.788771962659501e+17""")
_Y1_YQ = _table("""
594.3015923461282 235564.09294306856 73481194.44597217 18760131610.870617 3882312774962.3857 620557727146953.8 6.871410873553005e+16 3.9727060811656064e+18""")
_MODIFIED_BESSEL_K0_A = _table("""
1.374465435613523e-16 4.25981614279661e-14 1.0349695257633842e-11 1.904516377220209e-09 2.5347910790261494e-07 2.286212103119452e-05 0.001264615411446926
0.0359799365153615 0.3442898999246285 -0.5353273932339028""")
_MODIFIED_BESSEL_K0_B = _table("""
5.300433772686263e-18 -1.6475804301524212e-17 5.2103915050390274e-17 -1.678231096805412e-16 5.512055978524319e-16 -1.848593377343779e-15 6.3400764774050706e-15
-2.2275133269916698e-14 8.032890775363575e-14 -2.9800969231727303e-13 1.140340588208475e-12 -4.514597883373944e-12 1.8559491149547177e-11 -7.957489244477107e-11
3.577397281400301e-10 -1.69753450938906e-09 8.574034017414225e-09 -4.660489897687948e-08 2.766813639445015e-07 -1.8317555227191195e-06 1.39498137188765e-05
-0.00012849549581627802 0.0015698838857300533 -0.0314481013119645 2.4403030820659555""")
_MODIFIED_BESSEL_K1_A = _table("""
-7.023863479386288e-18 -2.427449850519366e-15 -6.666901694199329e-13 -1.4114883926335278e-10 -2.213387630734726e-08 -2.4334061415659684e-06
-0.0001730288957513052 -0.006975723859639864 -0.12261118082265715 -0.3531559607765449 1.5253002273389478""")
_MODIFIED_BESSEL_K1_B = _table("""
-5.756744483665017e-18 1.7940508731475592e-17 -5.689462558442859e-17 1.838093544366639e-16 -6.057047248373319e-16 2.038703165624334e-15 -7.019837090418314e-15
2.4771544244813043e-14 -8.976705182324994e-14 3.3484196660784293e-13 -1.2891739609510289e-12 5.13963967348173e-12 -2.1299678384275683e-11 9.218315187605006e-11
-4.1903547593418965e-10 2.015049755197033e-09 -1.0345762465678097e-08 5.7410841254500495e-08 -3.5019606030878126e-07 2.406484947837217e-06
-1.936197974166083e-05 0.00019521551847135162 -0.002857816859622779 0.10392373657681724 2.7206261904844427""")
_LANCZOS_N = _table("""
0.006061842346248907 0.5098416655656676 19.519927882476175 449.9445569063168 6955.999602515376 75999.29304014542 601859.6171681099 3481712.154980646
14605578.087685067 43338889.32467614 86363131.2881386 103794043.11634454 56906521.913471565""")
_LANCZOS_D = _table("""
1 66 1925 32670 357423 2637558 13339535 45995730 105258076 150917976 120543840 39916800 0""")
_IGAM = _table("""
-0.3333333333333333 0.08333333333333333 -0.014814814814814815 0.0011574074074074073 0.0003527336860670194 -0.0001787551440329218 3.919263178522438e-05
-2.1854485106799924e-06 -1.85406221071516e-06 8.296711340953087e-07 -1.7665952736826078e-07 6.707853543401498e-09 1.0261809784240309e-08 -4.382036018453353e-09
9.14769958223679e-10 -2.551419399494625e-11 -5.830772132550426e-11 2.4361948020667415e-11 -5.0276692801141755e-12 1.1004392031956135e-13 3.3717632624009856e-13
-1.392388722418162e-13 2.8534893807047445e-14 -5.139111834242572e-16 -1.9752288294349442e-15 -0.001851851851851852 -0.003472222222222222 0.0026455026455026454
-0.0009902263374485596 0.00020576131687242798 -4.018775720164609e-07 -1.8098550334489977e-05 7.64916091608111e-06 -1.6120900894563446e-06 4.647127802807434e-09
1.378633446915721e-07 -5.752545603517705e-08 1.1951628599778148e-08 -1.7543241719747647e-11 -1.0091543710600413e-09 4.162792991842583e-10 -8.56390702649298e-11
6.067215101604758e-14 7.1624989648114856e-12 -2.933186643771437e-12 5.996696365683689e-13 -2.1671786527323313e-16 -4.978339972369262e-14 2.0291628823713425e-14
-4.13125571381061e-15 0.004133597883597883 -0.0026813271604938273 0.0007716049382716049 2.0093878600823047e-06 -0.00010736653226365161 5.2923448829120125e-05
-1.2760635188618728e-05 3.423578734096138e-08 1.3721957309062932e-06 -6.298992138380055e-07 1.4280614206064242e-07 -2.0477098421990866e-10
-1.409252991086752e-08 6.228974084922022e-09 -1.3670488396617112e-09 9.428356159014678e-13 1.2872252400089318e-10 -5.5645956134363323e-11 1.197593554636698e-11
-4.1689782251838634e-15 -1.0940640427884595e-12 4.662239946390136e-13 -9.905105763906907e-14 1.8931876768373515e-17 8.859221872591127e-15 0.0006494341563786008
0.00022947209362139917 -0.0004691894943952557 0.00026772063206283885 -7.561801671883977e-05 -2.396505113867297e-07 1.1082654115347302e-05
-5.6749528269915965e-06 1.4230900732435883e-06 -2.7861080291528143e-11 -1.6958404091930278e-07 8.099464905388083e-08 -1.9111168485973655e-08
2.3928620439808118e-12 2.0620131815488797e-09 -9.460496661855133e-10 2.1541049775774907e-10 -1.388823336813903e-14 -2.1894761681963938e-11 9.790998951171684e-12
-2.178219188018096e-12 6.208819573407901e-17 2.126978363279737e-13 -9.344688791517433e-14 2.045367122678285e-14 -0.0008618882909167117 0.0007840392217200666
-0.0002990724803031902 -1.4638452578843418e-06 6.641498215465122e-05 -3.968365047179435e-05 1.1375726970678419e-05 2.507497226237533e-10 -1.6954149536558305e-06
8.907507532205309e-07 -2.292934834000805e-07 2.956794137544049e-11 2.8865829742708783e-08 -1.4189739437803219e-08 3.4463580499464896e-09 -2.3024517174528067e-13
-3.9409233028046403e-10 1.86023389685045e-10 -4.356323005056618e-11 1.278600101629623e-15 4.67927502665792e-12 -2.149246470613483e-12 4.908815614809652e-13
-6.33859148489156e-18 -5.045332069080094e-14 -0.00033679855336635813 -6.972813758365858e-05 0.0002772753244959392 -0.00019932570516188847 6.797780477937208e-05
1.419062920643967e-07 -1.3594048189768693e-05 8.018470256334202e-06 -2.291481176508095e-06 -3.252473551298454e-10 3.4652846491085265e-07 -1.8447187191171344e-07
4.8240967037894184e-08 -1.7989466721743514e-14 -6.306194500013523e-09 3.162417628774568e-09 -7.840924253697429e-10 5.192679165254041e-15 9.358944242306784e-11
-4.513426216163278e-11 1.0799129993116828e-11 -3.661886712685252e-17 -1.210902069055155e-12 5.680743584990564e-13 -1.3249659916340829e-13 0.0005313079364639922
-0.0005921664373536939 0.0002708782096718045 7.902353232660328e-07 -8.153969367561969e-05 5.61168275310625e-05 -1.8329116582843375e-05 -3.0796134506033047e-09
3.465155368803609e-06 -2.0291327396058603e-06 5.788792863149004e-07 2.338630673826657e-13 -8.828600746330484e-08 4.7435958880408125e-08 -1.2545415020710382e-08
8.649648858010293e-14 1.6846058979264062e-09 -8.575492823577594e-10 2.1598224929232125e-10 -7.613230520476153e-16 -2.6639822008536144e-11 1.3065700536611057e-11
-3.1799163902367977e-12 4.710976121367431e-18 3.6902800842763465e-13 0.00034436760689237765 5.171790908260592e-05 -0.00033493161081142234 0.0002812695154763237
-0.00010976582244684731 -1.2741009095484485e-07 2.7744451511563645e-05 -1.8263488805711332e-05 5.7876949497350525e-06 4.93875893393627e-10
-1.0595367014026043e-06 6.166714376110408e-07 -1.7562973359060463e-07 -1.297447328701544e-12 2.695423606288966e-08 -1.4578352908731272e-08 3.887645959386175e-09
-3.881002251019412e-17 -5.327994173877286e-10 2.7437977643314844e-10 -6.995796092070568e-11 2.589986387486848e-17 8.856689099669639e-12 -4.403168815871311e-12
1.0865561947091654e-12 -0.0006526239185953094 0.0008394987206720873 -0.000438297098541721 -6.969091458420552e-07 0.00016644846642067547 -0.00012783517679769218
4.629953263691304e-05 4.557909867922708e-09 -1.0595271125805195e-05 6.783342904865167e-06 -2.1075476666258803e-06 -1.7213731432817144e-11 3.773587741611098e-07
-2.1867506700122867e-07 6.220228804018927e-08 6.597703826733e-16 -9.590386497425686e-09 5.213214492280807e-09 -1.3991589583935709e-09 5.382058999060575e-16
1.9484714275467745e-10 -1.0127287556389682e-10 2.6077347197254926e-11 -5.090418699993299e-18 -3.3721464474854593e-12 -0.0005967612901927463
-7.204895416020011e-05 0.0006782308837667328 -0.0006401475260262758 0.00027750107634328704 1.819700838046515e-07 -8.479507117068503e-05 6.105192082501531e-05
-2.1073920183404862e-05 -8.858589014125599e-10 4.5284535953805374e-06 -2.8427815022504407e-06 8.708234177864641e-07 3.6886101871706966e-12
-1.534469519070206e-07 8.862466778790695e-08 -2.5184812301826817e-08 -1.0225912098215092e-14 3.896947075815478e-09 -2.1267304792235634e-09 5.737013552805138e-10
-1.887749850169741e-19 -8.093153869465787e-11 4.23827232834492e-11 -1.1002224534207727e-11 0.0013324454494800656 -0.0019144384985654776 0.0011089369134596636
9.9324041226423e-07 -0.0005087450129309319 0.00042735056665392886 -0.000168588537679108 -8.1301893922785e-09 4.5284402370562144e-05 -3.127053674781734e-05
1.044986828530338e-05 4.8435226265680926e-11 -2.148256587345626e-06 1.329369701097492e-06 -4.029569309210103e-07 -1.756787766632329e-13 7.014504316366825e-08
-4.040787734999483e-08 1.1474026743371962e-08 3.9642746853563326e-18 -1.7804938269892715e-09 9.748026254873165e-10 -2.6405338676507616e-10 5.794875163403742e-18
3.764774955354384e-11 0.001579727660730835 0.00016251626278391583 -0.0020633421035543276 0.00213896861856891 -0.0010108559391263003 -3.99127055299192e-07
0.0003623502508476469 -0.00028143901463712157 0.00010449513336495887 2.12114184918303e-09 -2.5779417251947842e-05 1.7281818956040464e-05 -5.641377387290428e-06
-1.1024320105776174e-11 1.1223224418895176e-06 -6.869339637952674e-07 2.0653236975414888e-07 4.6714772409838506e-14 -3.5609886164949055e-08
2.0470855345905963e-08 -5.809173863328336e-09 -1.332821287582869e-16 9.035460439133513e-10 -4.959878251733084e-10 1.3481607129399748e-10 -0.004072512119514016
0.00640336283380807 -0.004041016108167662 -2.183732802866233e-06 0.002174044180125464 -0.001970044051841889 0.0008359546974796246 1.9445447567109655e-08
-0.000257793871204217 0.00019009987368139304 -6.769649993743896e-05 -1.4440629666426571e-10 1.5712512518742267e-05 -1.0304008744776892e-05 3.304517767401387e-06
7.982976024232571e-13 -6.4097794149313e-07 3.8894624761300054e-07 -1.161834764494887e-07 -2.816808630596451e-15 1.9878012911297094e-08 -1.1407719956357511e-08
3.2355857064185554e-09 4.175946829345594e-20 -5.042311271810582e-10 -0.0059475779383993 -0.0005401647678926045 0.00879104135507679 -0.009857631558785612
0.005013469503102154 1.2807521786221875e-06 -0.0020626019342754685 0.0017109128573523059 -0.000676953127141338 -6.901154567656214e-09 0.00018855128143995903
-0.0001339521566349197 4.626318303352804e-05 4.003423061332135e-11 -1.0255652921494033e-05 6.612086372797651e-06 -2.0913022027253007e-06 -2.0951775649603836e-13
3.975602904199325e-07 -2.395621197881589e-07 7.118288338214586e-08 8.925574873053455e-16 -1.2101547235064675e-08 6.935061824833439e-09 -1.96614644538561e-09
0.01740202778752271 -0.029527880945699123 0.020045875571402798 7.0289515966903405e-06 -0.012375421071343148 0.011976293444235253 -0.0054156038466518525
-6.329089339641862e-08 0.0018855118129005065 -0.001473473274825001 0.0005551581009770838 5.240683441255066e-10 -0.00014357913535784837 9.91812932249433e-05
-3.346083474947831e-05 -3.575583729109899e-12 7.1560851960630075e-06 -4.551680262815553e-06 1.4236576649271474e-06 1.8803149082089665e-14 -2.662340389892921e-07
1.5950642189595716e-07 -4.71875146738411e-08 -6.510787295875518e-17 7.979509102674624e-09 0.03024912416090589 0.0024817436002649977 -0.049939134373457025
0.05991564300930787 -0.03248320760162339 -5.721296865210344e-06 0.015085251778569354 -0.013261324005088445 0.0055515262632426145 3.026318225703001e-08
-0.0017229548406756724 0.0012893570099929638 -0.00046845138348319875 -1.830259937893045e-10 0.00011449739014822654 -7.737856522124447e-05 2.5625836246985202e-05
1.0766165333192815e-12 -5.324680928242262e-06 3.349634863064464e-06 -1.0381253128684019e-06 -5.608909920621128e-15 1.9150821930676592e-07
-1.1418365800203487e-07 3.3654425209171787e-08 -0.09905102088015905 0.17954011706123485 -0.12989606383463778 -3.1478872752284355e-05 0.09051063527684813
-0.0928288244111844 0.04441211283987781 2.7779236316835886e-07 -0.017229543805449696 0.014182925050891573 -0.005621416163374734 -2.39598509186381e-09
0.0016029634366079909 -0.0011606784674435774 0.00041001337768153875 1.836580075409066e-11 -9.58442565636559e-05 6.364306233776471e-05 -2.076250624489065e-05
-1.1806020912804483e-13 4.213180823912065e-06 -2.626224133701247e-06 8.077062049493066e-07 6.012591212363273e-16 -1.472973737401884e-07 -0.19994542198219728
-0.015056113040026424 0.36470239469348487 -0.4643519231173355 0.26640934719197895 3.403826602714719e-05 -0.13784338709329624 0.1276467178337056
-0.056213828755200985 -1.753150885483011e-07 0.019235592956768112 -0.015088821281095314 0.005740185445135012 1.0622382710310225e-09 -0.0015335082692563998
0.0010819320643228215 -0.0003737251019394566 -6.617090972903199e-12 8.426361738090962e-05 -5.515070682748348e-05 1.776953644834807e-05 3.882792321020553e-14
-3.53513697488768e-06 2.186583213004527e-06 -6.68128494476256e-07 0.7243860850402943 -1.3918010932653375 1.0654143352413967 0.0001876173868950258
-0.827055011761527 0.8935243334782842 -0.44971003995291337 -1.6107401567546651e-06 0.1923559016527109 -0.1659770216004261 0.06888222268181433
1.3910091724608687e-08 -0.02146911561508663 0.016228980898865892 -0.005979601617258426 -1.1287469112826745e-10 0.0015167451119784856 -0.00104786342935539
0.0003553907288912642 8.170432211180152e-13 -7.77730134424524e-05 5.029141389700772e-05 -1.6035083867000518e-05 1.2469354315487606e-14 3.1369106244517616e-06
1.6668949727276812 0.1165462765994632 -3.3288393225018904 4.469232548286404 -2.6977693045875806 -0.0002600667859891061 1.5389017615694538 -1.4937962361134611
0.6888196463323315 1.3077482004552384e-06 -0.2576296332559629 0.21097676102125448 -0.08371440835921988 -7.792042888135476e-09 0.0242679230648336
-0.017813678334552312 0.006397033038890006 4.943080709048052e-11 -0.0015554602758465635 0.0010561196919903215 -0.000352771844604729 9.300233464502246e-14
7.528585502655717e-05 -4.818651556915635e-05 1.5227271505597605e-05 -6.618829886137293 13.397985455142589 -10.789350606845145 -0.0014352254537875018
9.23336945961898 -10.456552819547769 5.510552602903347 1.2024439690716742e-05 -2.5762961164755818 2.320744274538718 -1.0045728797216285 -1.0207833290021913e-07
0.3397509217116947 -0.2672051745075747 0.10235252851562705 8.432973048487163e-10 -0.027998284958442594 0.020066274144976814 -0.007055436891508624
1.9402238183698188e-12 0.0016562888105449611 -0.0011082898580743682 0.0003654545161310169 -5.129003202697179e-11 -7.634010369686903e-05 -17.112706061976095
-1.1208044642899115 37.131966511885445 -52.29827102534896 33.058589696624615 0.002479129897620022 -20.61089403411526 20.88672775145582 -10.045703956517752
-1.2238783449063012e-05 4.077013427422114 -3.473667358470195 1.4329352617312006 7.135991441187971e-08 -0.4479725715911561 0.3411266608064446
-0.12699786326594922 -2.895367726908153e-10 0.03312577627825986 -0.023274087021036102 0.008039999350364889 -1.177805216235265e-09 -0.001832162489107167
0.0012108282933588664 -0.0003947994124682252 73.89033153567425 -156.80141270402274 132.2177542759164 0.013692876877324546 -123.66496885920151 146.2068939106273
-80.36558772486535 -0.00011259851148881298 40.77013219617994 -38.21034001327303 17.19522294277362 9.351970795516835e-07 -6.271615990774704 5.116899907185264
-2.0319658112299095 -4.950721558276154e-09 0.596263972943326 -0.44220765337238094 0.16079998700166273 -2.4733786203223403e-08 -0.040307574759979765
0.02784905074709787 -0.009475185899205422 6.419922235909132e-06 0.002125018077469946 212.1683709838252 13.107863022633868 -496.9828593287175 731.215952669692
-482.1382172089085 -0.028817248692894887 326.167203029471 -343.8934028008712 171.95193870816232 0.00014038077378096157 -75.2594195897599 66.51969984520935
-28.447519748152462 -7.613702615875392e-07 9.540223710530437 -7.517530111331138 2.894399756887196 -4.66121949995382e-07 -0.8061514959879409 0.5848300657063102
-0.20845408972964957 0.00014765818959305816 0.05100043386375302 -0.03306625214188366 0.015109265210467774 -989.5964309832236 2192.555536090523
-1928.3586782723355 -0.15925738122215252 1956.9985945919857 -2407.2514765081555 1375.6149959336497 0.0012920735237496668 -752.5941715948055 731.7166874220871
-341.37023466220063 -9.985739026060805e-06 133.56313181291574 -112.76295161252794 46.31039609820446 -7.923738713361476e-06 -14.510726927018647
11.111771248100563 -4.169081794527089 0.0031008219800117806 1.1220095449981469 -0.7605237992614992 0.36262236505085255 0.2216867741940747 0.48683443692930506""")
_ERFCX = _table("""
0.0007087803245410644 0.000712340910470263 3.5779077297597742e-06 1.7403143962587938e-08 8.171066004730779e-11 3.688502236043496e-13 1.5917038551111112e-15
0.0021479143208285143 0.0007268640236737999 3.6843175430938994e-06 1.80718412721492e-08 8.549644929604033e-11 3.885203751853429e-13 1.6868473576888889e-15
0.0036165255935630175 0.0007418209232355551 3.794831995752824e-06 1.8771627021793087e-08 8.948471512241509e-11 4.093585851777244e-13 1.787206146488889e-15
0.005115498386003198 0.0007572284073479166 3.90964257267357e-06 1.950416870430047e-08 9.3687503063179e-11 4.3143925959079665e-13 1.8939926435555556e-15
0.006645751317267305 0.0007731040605444745 4.028951058939944e-06 2.0271233238288382e-08 9.81176313217091e-11 4.548420740601775e-13 2.007635221333333e-15
0.008208238997024121 0.0007894662961188171 4.152970155262265e-06 2.1074693344544657e-08 1.0278874108587318e-10 4.796520139061334e-13 2.1285907413333335e-15
0.009803953727535219 0.0008063344010834284 4.281924132973699e-06 2.1916534346907168e-08 1.0771535136565471e-10 5.059597262369282e-13 2.2573462684444446e-15
0.011433927298290302 0.0008237285838319657 4.416049531176544e-06 2.2798861426211987e-08 1.129129174587924e-10 5.338618936581688e-13 2.3944209546666666e-15
0.013099232878814654 0.0008416700246790696 4.555595898845751e-06 2.3723907357214174e-08 1.1839789326602696e-10 5.634616306755024e-13 2.5403679644444446e-15
0.014800987015587536 0.0008601809294634594 4.700826584881687e-06 2.4694040760197315e-08 1.2418779768752298e-10 5.948689037032026e-13 2.695776456888889e-15
0.01654035173939407 0.0008792845864124146 4.852019579300175e-06 2.571177490088171e-08 1.3030128534230821e-10 6.282009758687478e-13 2.8612737351111112e-15
0.018318536789842393 0.0008990054264789172 5.009468408955337e-06 2.677977707421807e-08 1.3675822186304616e-10 6.635828774535271e-13 3.0375273884444443e-15
0.020136801964214277 0.0009193690873767368 5.1734830914104276e-06 2.7900878609710433e-08 1.435797640280904e-10 7.011479031104373e-13 3.2252476e-15
0.021996459598282742 0.0009404024815536678 5.344391150804117e-06 2.9078085538049375e-08 1.507884450032973e-10 7.41038136474992e-13 3.425189232e-15
0.02389887718722632 0.0009621338683590018 5.5225386998049015e-06 3.0314589961047687e-08 1.5840826497296334e-10 7.834050047241445e-13 3.6381553564444445e-15
0.025845480155298518 0.0009845929306782012 5.708291592005185e-06 3.161378216916483e-08 1.664647874552963e-10 8.28409859287854e-13 3.864997576888889e-15
0.027837754783474698 0.0010078108563256892 5.9020366493792216e-06 3.297926355324652e-08 1.7498524159268457e-10 8.762245912484253e-13 4.106620648888889e-15
0.029877251304899308 0.001031820424505735 6.104182969716206e-06 3.441486035954272e-08 1.839986307293409e-10 9.270322736636504e-13 4.3639844053333335e-15
0.03196558717859645 0.0010566560976716574 6.315163319241458e-06 3.592463833952192e-08 1.9353584758781173e-10 9.810278385988926e-13 4.6381060817777776e-15
0.03410445055258834 0.0010823541191350532 6.535435615955393e-06 3.7512918348533524e-08 2.0362979635817883e-10 1.0384187833037281e-12 4.930062526222222e-15
0.036295603928292425 0.0011089526167995269 6.765484509551836e-06 3.918429294991359e-08 2.1431552202133775e-10 1.0994259106646732e-12 5.240994910222222e-15
0.03854088803884051 0.001136491713417542 7.005823064124631e-06 4.0943644083718584e-08 2.2563034723692883e-10 1.1642841011361993e-12 5.572109287111111e-15
0.04084222595478596 0.0011650136437945675 7.2569945502343e-06 4.279616186185504e-08 2.3761401711005023e-10 1.2332431172381557e-12 5.924680236444444e-15
0.04320162743154022 0.0011945628793917271 7.51957435328492e-06 4.474736455396099e-08 2.503088521647295e-10 1.3065684400300477e-12 6.300053285333334e-15
0.04562119351381047 0.001225186260806753 7.794172005555192e-06 4.680311983095446e-08 2.6375990983978426e-10 1.384542137097712e-12 6.6996477404444446e-15
0.048103121413299865 0.0012569331386432195 8.081433349636768e-06 4.896966733568202e-08 2.7801515481905746e-10 1.4674637611609885e-12 7.124958935111111e-15
0.05064970967698334 0.0012898555233099055 8.38204284145688e-06 5.125364265255184e-08 2.9312563849675507e-10 1.5556512782814827e-12 7.577560782222223e-15
0.053263363664388864 0.0013240082443256975 8.696726001500767e-06 5.36621027503968e-08 3.09145687866348e-10 1.6494420240828494e-12 8.059107964444444e-15
0.05594660135350001 0.001359449119740819 9.026252023301638e-06 5.6202552975056696e-08 3.261331041050314e-10 1.7491936862246368e-12 8.571338168888888e-15
0.058702059496154084 0.0013962391363223647 9.371436548731279e-06 5.8882975670265285e-08 3.4414937110591756e-10 1.855285310975186e-12 9.11607367111111e-15
0.061532500145144775 0.0014344426411912014 9.733144620101681e-06 6.171186050734718e-08 3.63259874182953e-10 1.9681183310134517e-12 9.69522384e-15
0.06444081757665329 0.0014741275456383132 1.0112293819576438e-05 6.469823660593325e-08 3.8353412915303665e-10 2.088117611438512e-12 1.031078448e-14
0.06743004563313039 0.001515365541891654 1.0509857606888329e-05 6.785170652936334e-08 4.050460219481114e-10 2.2157325110542536e-12 1.0964842115555555e-14
0.07050336551333886 0.001558232333649571 1.092686886686523e-05 7.118248223961351e-08 4.2787405890153386e-10 2.351437952227442e-12 1.1659571751111111e-14
0.0736641140379446 0.001602807881243882 1.1364423678778208e-05 7.470142309742318e-08 4.521016277747649e-10 2.495735500408857e-12 1.2397238257777777e-14
0.07691579242081956 0.0016491766623447889 1.1823685320041301e-05 7.842007599378154e-08 4.778172695691648e-10 2.6491544403815725e-12 1.3180196462222222e-14
0.08026207557809462 0.0016974279491709504 1.2305888517309891e-05 8.235071769897904e-08 5.051149610985711e-10 2.81225284976269e-12 1.4010889635555555e-14
0.08370682200898036 0.0017476561032212657 1.2812343958540764e-05 8.650639951503644e-08 5.340944082386946e-10 2.9856186620887555e-12 1.489185159111111e-14
0.08725408428446171 0.0017999608886001962 1.3344443080089493e-05 9.0900994316429e-08 5.648613497261646e-10 3.169870708003396e-12 1.5825697795555556e-14
0.09090812018217274 0.00185444780506577 1.390366314342612e-05 9.554924606254991e-08 5.975278712524205e-10 3.36565973660991e-12 1.6815130613333334e-14
0.09467340450807549 0.0019112284419887304 1.4491572616545005e-05 1.0046682186333614e-07 6.3221272959791e-10 3.573669397558913e-12 1.786293159111111e-14
0.09855464164800445 0.0019704208544725622 1.5109836875625445e-05 1.0567036667675984e-07 6.690416864001935e-10 3.794617185082434e-12 1.897195904e-14
0.1025567788947009 0.0020321499629472857 1.576022424296218e-05 1.1117756071353507e-07 7.081478511009766e-10 4.029255327663256e-12 2.0145143075555556e-14
0.10668502059865094 0.002096547977614873 1.6444612377624982e-05 1.1700717962026153e-07 7.496720325093842e-10 4.2783716186085925e-12 2.138547936e-14
0.11094484319386444 0.002163754849190817 1.7164995035719656e-05 1.2317915750735938e-07 7.937630983149963e-10 4.542790176310636e-12 2.2696025653333333e-14
0.11534201115268805 0.002233918747454642 1.7923489217504226e-05 1.2971465288245997e-07 8.405783418038907e-10 4.8233721206418025e-12 2.4079890062222222e-14
0.11988259392684095 0.002307196569191869 1.8722342718958937e-05 1.3663611754337958e-07 8.902838548849328e-10 5.121016156922585e-12 2.554022711111111e-14
0.12457298393509812 0.0023837544771809576 1.956394210571161e-05 1.439673684773947e-07 9.430549064645925e-10 5.436659058313422e-12 2.708022592e-14
0.12941991566142438 0.002463768471950886 2.045082112747588e-05 1.5173366280523906e-07 9.990763250638903e-10 5.771276031135163e-12 2.8703099555555555e-14
0.13443048593088697 0.0025474249981080823 2.1385669591362916e-05 1.5996177579900442e-07 1.0585428844575133e-09 6.125880953678788e-12 3.041208014222222e-14
0.13961217543434562 0.0026349215871051762 2.2371342712572568e-05 1.6868008199296823e-07 1.1216596910444997e-09 6.501526475309089e-12 3.221039450666667e-14
0.144972871576738 0.002726467538398244 2.341087096105095e-05 1.7791863939526378e-07 1.1886425714330958e-09 6.8993039665054284e-12 3.4101266222222225e-14
0.15052089272774619 0.0028222846410136237 2.4507470422713398e-05 1.8770927679626137e-07 1.259718458758337e-09 7.320343304922983e-12 3.6087889048888887e-14
0.1562650139577461 0.0029226079376196627 2.566455369376845e-05 1.9808568415654462e-07 1.3351257759815557e-09 7.765812489104676e-12 3.817342003555556e-14
0.16221449434620738 0.0030276865332726477 2.6885741326534563e-05 2.0908350604346383e-07 1.415114814424073e-09 8.236917066597432e-12 4.036095745777778e-14
0.1683791059541213 0.0031377844510793083 2.8174873844911173e-05 2.2074043807045782e-07 1.499948105599609e-09 8.734899366193081e-12 4.265352897777778e-14
0.1747691645565937 0.0032531815370903066 2.9536024347344365e-05 2.3309632627767074e-07 1.5899007843582445e-09 9.261037523542736e-12 4.5054073102222224e-14
0.18139556223643702 0.0033741744168097 3.09735117147095e-05 2.461932693759229e-07 1.6852609412267751e-09 9.81664429428549e-12 4.756541809777778e-14
0.18826980194443665 0.0035010775057740316 3.249191444001427e-05 2.600757237588632e-07 1.7863299617388377e-09 1.0403065638343878e-11 5.019026583111111e-14
0.19540403413693969 0.0036342240767211326 3.4096085096200906e-05 2.7479061117017636e-07 1.8934228504790033e-09 1.1021679075323599e-11 5.293117173333333e-14
0.20281109560651886 0.00377396738593236 3.579116545759241e-05 2.9038742889416174e-07 2.0068685374849e-09 1.1673891799578381e-11 5.5790523093333335e-14
0.21050455062669335 0.003920681861392565 3.7582602289680105e-05 3.0691836231886877e-07 2.1270101645763676e-09 1.2361138551062899e-11 5.877052016e-14
0.21849873453703333 0.004074764355468959 3.947616382098671e-05 3.244383997013992e-07 2.254205349151868e-09 1.3084879235290859e-11 6.187315326222222e-14
0.2268087999004323 0.004236635464862852 4.1477956909656896e-05 3.430054489450281e-07 2.3888264229264067e-09 1.3846596292818514e-11 6.510018375111112e-14
0.23545076536988704 0.004406740920636517 4.35944449162247e-05 3.6268045617760415e-07 2.53126064308532e-09 1.4647791812837902e-11 6.845312263111111e-14
0.24444156740777434 0.004585553051160578 4.5832466292683086e-05 3.835275259003303e-07 2.6819103733055602e-09 1.5489984390884758e-11 7.193320636444444e-14
0.25379911500634267 0.004773572320865003 4.8199253896534185e-05 4.0561404245564733e-07 2.8411932320871164e-09 1.637470573645832e-11 7.554137982222222e-14
0.26354234756393613 0.0049713289477083785 5.070245503693037e-05 4.2901079254268185e-07 3.009542205890048e-09 1.730349702534734e-11 7.927827336888888e-14
0.27369129607732345 0.005179384602305264 5.33501522583266e-05 4.537920884886502e-07 3.187405724581438e-09 1.827790501024511e-11 8.314418236444444e-14
0.28426714781640317 0.005398334191669514 5.615088486525581e-05 4.800358919649474e-07 3.3752476967570798e-09 1.9299477888083468e-11 8.713904913777777e-14
0.2952923146534852 0.0056288077305420795 5.911367118991331e-05 5.078239378174484e-07 3.5735475025851714e-09 2.036976093701707e-11 9.126244261333333e-14
0.3067905052252884 0.00587147230327454 6.224803160219768e-05 5.372418576620094e-07 3.782799941896024e-09 2.149029193044454e-11 9.551353918222223e-14
0.3187868011117332 0.00612703411923391 6.556401225970764e-05 5.683793028783774e-07 4.003515135339238e-09 2.2662596341239295e-11 9.989110976e-14
0.33130773722152623 0.006396240664679808 6.90722095929424e-05 6.013300666188594e-07 4.236218376588347e-09 2.3888182347073697e-11 1.0439349811555555e-13
0.34438138658041334 0.0066798829540414 7.278379551860356e-05 6.36192204432288e-07 4.481449933651445e-09 2.5168535651285476e-11 1.0901861383111111e-13
0.35803744972380175 0.006978797883488269 7.671054337145482e-05 6.730681530891739e-07 4.739764797584523e-09 2.650511414114305e-11 1.1376390933333332e-13
0.37230734890119727 0.007293870689646138 8.086485454267072e-05 7.120648471806269e-07 5.0117323769745884e-09 2.7899342394100073e-11 1.1862637614222222e-13
0.3872243273055545 0.00762603751625498 8.525978581000461e-05 7.532938330517133e-07 5.297936136838812e-09 2.935260605416409e-11 1.2360253370666666e-13
0.4028235535461694 0.007976288091502973 8.990907734243825e-05 7.968713796195619e-07 5.5989731807360405e-09 3.0866246101464866e-11 1.2868841946666668e-13
0.4191422315891379 0.008345668518695046 9.482718135925016e-05 8.429185856178314e-07 5.915453775108349e-09 3.244155303434747e-11 1.338795794311111e-13
0.43621971639463786 0.00873528418282895 0.000100029291420668 8.915614828021988e-07 6.24800081507886e-09 3.407976098345888e-11 1.3917107176888888e-13
0.4540976354853433 0.009146302775554824 0.00010553137232446167 9.429311346463863e-07 6.597249231221996e-09 3.5782041795476564e-11 1.4455745872e-13
0.4728200166851233 0.009579957440886046 0.00011135019058000067 9.971637300550903e-07 6.963845336995697e-09 3.7549499088161346e-11 1.500328071288889e-13
0.4924334222717984 0.010037550043909497 0.00011750334542845235 1.0544006716188967e-06 7.348446116824222e-09 3.938316232643575e-11 1.5559069118222223e-13
0.5129870897920926 0.010520454564612427 0.00012400930037494997 1.1147886579371265e-06 7.75171845505687e-09 4.1283980931872625e-11 1.612241968e-13
0.5345330797910137 0.011030120618800727 0.0001308874151957227 1.1784797595374515e-06 8.174338306304482e-09 4.3252818449517084e-11 1.669259264e-13
0.557126430711693 0.011568077107929736 0.00013815797838036652 1.2456314879260905e-06 8.616989807896932e-09 4.529044681153965e-11 1.7268801084444443e-13
0.5808253212251933 0.012135935999503878 0.0001458422399666584 1.316406857309571e-06 9.080364335510602e-09 4.739754071312462e-11 1.785021160888889e-13
0.6056912402529337 0.01273539623952555 0.00015396244472258864 1.3909744385382817e-06 9.565159503230623e-09 4.957467212766904e-11 1.8435945564444444e-13
0.6317891649471572 0.013368247798287032 0.00016254186562762076 1.4695084048334055e-06 1.0072078109604152e-08 5.182230499568071e-11 1.9025081422222223e-13
0.6591877468972532 0.014036375850601992 0.00017160483760259707 1.5521885688723188e-06 1.060182703153528e-08 5.414079010583752e-11 1.9616655146666667e-13
0.6879595068317443 0.014741765091365868 0.00018117679143520433 1.6392004108230584e-06 1.1155116068018043e-08 5.653036019492569e-11 2.0209663662222222e-13
0.7181810380872997 0.015486504187117112 0.00019128428784550924 1.7307350969359975e-06 1.1732656736113608e-08 5.899112528756384e-11 2.0803065333333334e-13
0.7499332191172625 0.016272790364044783 0.00020195505163377912 1.8269894883203348e-06 1.2335161021630225e-08 6.152306831216908e-11 2.1395783431111112e-13
0.7833014353128349 0.01710293413265243 0.00021321800585063328 1.9281661395543912e-06 1.2963340087354342e-08 6.412604099806635e-11 2.1986708942222223e-13
0.8183758104102381 0.017979364149044223 0.0002251033059275313 2.0344732868018175e-06 1.361790294183995e-08 6.679976008397248e-11 2.257470126222222e-13
0.8552514477568512 0.01890463221254756 0.00023764237370371255 2.146124825130639e-06 1.4299555071870523e-08 6.954380386469418e-11 2.3158593688888887e-13
0.8940286817084994 0.0198814183991272 0.00025086793128395994 2.2633402747585233e-06 1.500899704211653e-08 7.235760907504394e-11 2.3737194737777777e-13
0.9348133394287079 0.02091253632978037 0.0002648140346599848 2.3863447359754924e-06 1.5746923065472183e-08 7.524046814172015e-11 2.4309291271111114e-13
0.9777170133588503 0.02200093857283048 0.0002795161070268238 2.5153688325245316e-06 1.651401954782282e-08 7.819152682936823e-11 2.4873652355555557e-13""")
