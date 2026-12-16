"""party.numpy.polynomial: polynomials and series in the five classical bases.

The six kinds of series (powers, Chebyshev, Legendre, Laguerre, Hermite and HermiteE) share every algorithm but the
formulas of their basis. Each basis is a class below that holds just those formulas; `_functions` makes a basis's
functions from it (chebadd, chebval, ...), `_series_class` its class (Chebyshev, ...), and each pair becomes a module
(polynomial.chebyshev, ...) as in NumPy. Additions and multiplications are done in NumPy's order, so that results
round the same way.
"""
import functools as _functools
import numbers as _numbers
import operator as _operator
import os as _os
import sys as _sys
import types as _types
import warnings as _warnings

if _os.environ.get("PARTY_NUMPY_LIB_ON") == "numpy":
    import numpy as np            # for checking the logic of this file against NumPy itself
else:
    import party.numpy as np      # what it runs on in the cup

__all__ = ["set_default_printstyle", "polynomial", "Polynomial", "chebyshev", "Chebyshev", "legendre", "Legendre",
           "hermite", "Hermite", "hermite_e", "HermiteE", "laguerre", "Laguerre"]


# ---------------------------------------------------------------- polyutils: what all bases use

def trimseq(seq):
    """A sequence without its trailing zeros; the first element always stays."""
    n = len(seq)
    if n == 0 or seq[-1] != 0:
        return seq
    while n > 1 and seq[n - 1] == 0:
        n -= 1
    return seq[:n]


def as_series(alist, trim=True):
    """The sequences as new 1-d arrays of one floating type, without trailing zeros if `trim`."""
    try:
        arrays = [np.array(a, ndmin=1) for a in alist]
    except TypeError:                       # text, say
        raise ValueError("Coefficient arrays have no common type") from None
    for a in arrays:
        if a.size == 0:
            raise ValueError("Coefficient array is empty")
        if a.ndim != 1:
            raise ValueError("Coefficient array is not 1-d")
    if trim:
        arrays = [trimseq(a) for a in arrays]
    kinds = [a.dtype for a in arrays]
    if not all(d.kind in "iufc" for d in kinds):
        raise ValueError("Coefficient arrays have no common type")
    common = np.result_type(*(d if d.kind in "fc" else np.float64 for d in kinds))
    return [np.array(a, copy=True, dtype=common) for a in arrays]


def trimcoef(c, tol=0):
    """The series without its trailing coefficients of at most `tol`."""
    if tol < 0:
        raise ValueError("tol must be non-negative")
    [c] = as_series([c])
    [large] = np.nonzero(np.abs(c) > tol)
    return c[:large[-1] + 1].copy() if len(large) else c[:1] * 0


def getdomain(x):
    """The smallest interval that holds the points; for complex points, the corners of the smallest rectangle."""
    [x] = as_series([x], trim=False)
    if x.dtype.kind == "c":
        return np.array((complex(x.real.min(), x.imag.min()), complex(x.real.max(), x.imag.max())))
    return np.array((x.min(), x.max()))


def mapparms(old, new):
    """(off, scl) such that off + scl * x takes the interval `old` to `new`."""
    oldlen = old[1] - old[0]
    newlen = new[1] - new[0]
    return (old[1] * new[0] - old[0] * new[1]) / oldlen, newlen / oldlen


def mapdomain(x, old, new):
    """Points of the interval `old` moved to the same places of `new`."""
    if type(x) not in (int, float, complex) and not isinstance(x, (np.generic, ABCPolyBase)):
        x = np.asanyarray(x)
    off, scl = mapparms(old, new)
    return off + scl * x


def format_float(x, parens=False):
    """A coefficient as it is printed in a polynomial, following the print options."""
    if not isinstance(x, (float, np.floating)):
        return str(x)
    opts = np.get_printoptions()
    if np.isnan(x):
        return opts["nanstr"]
    if np.isinf(x):
        return opts["infstr"]
    digits = opts["precision"]
    how = {"trim": "0", "unique": True}
    if opts["floatmode"] == "fixed":
        how = {"trim": "k", "unique": False}
    how.update(precision=digits, sign=opts["sign"] == "+")
    size = np.abs(x)
    if x != 0 and (size >= 1e8 or size < 10 ** min(0, -(digits - 1) // 2)):
        text = np.format_float_scientific(x, **how)
        return f"({text})" if parens else text
    return np.format_float_positional(x, fractional=True, **how)


def _as_int(x, what):
    try:
        return _operator.index(x)
    except TypeError as e:
        raise TypeError(f"{what} must be an integer, received {x}") from e


def _add(c1, c2, sign=1):
    """c1 + c2, or c1 - c2, for series in any basis."""
    [c1, c2] = as_series([c1, c2])
    if sign < 0:
        c2 = -c2
    if len(c1) > len(c2):
        c1[:len(c2)] += c2
        return trimseq(c1)
    c2[:len(c1)] += c1
    return trimseq(c2)


def _sub(c1, c2):
    return _add(c1, c2, -1)


def _div(mul, c1, c2):
    """(quotient, remainder) of two series, by long division with the basis's product."""
    [c1, c2] = as_series([c1, c2])
    if c2[-1] == 0:
        raise ZeroDivisionError
    if len(c1) < len(c2):
        return c1[:1] * 0, c1
    if len(c2) == 1:
        return c1 / c2[-1], c1[:1] * 0
    steps = len(c1) - len(c2)
    quo, rem = np.empty(steps + 1, dtype=c1.dtype), c1
    for i in range(steps, -1, -1):
        p = mul([0] * i + [1], c2)
        quo[i] = q = rem[-1] / p[-1]
        rem = rem[:-1] - q * p[:-1]
    return quo, trimseq(rem)


def _whole_power(power, most):
    n = int(power)
    if n != power or n < 0:
        raise ValueError("Power must be a non-negative integer.")
    if most is not None and n > most:
        raise ValueError("Power is too large")
    return n


def _fromroots(line, mul, roots):
    """The series with these roots: the lines through them multiplied together in pairs."""
    if len(roots) == 0:
        return np.ones(1)
    [roots] = as_series([roots], trim=False)
    roots.sort()
    parts = [line(-r, 1) for r in roots]
    while len(parts) > 1:
        half, odd = divmod(len(parts), 2)
        joined = [mul(parts[i], parts[i + half]) for i in range(half)]
        if odd:
            joined[0] = mul(joined[0], parts[-1])
        parts = joined
    return parts[0]


def _valnd(val, c, *points):
    """The value of a series in several variables at points given by their coordinates."""
    points = [np.asanyarray(p) for p in points]
    if any(p.shape != points[0].shape for p in points):
        names = {2: "x, y", 3: "x, y, z"}.get(len(points), "ordinates")
        raise ValueError(f"{names} are incompatible")
    c = val(points[0], c)
    for p in points[1:]:
        c = val(p, c, tensor=False)
    return c


def _gridnd(val, c, *axes):
    """The value of a series in several variables on the grid these axes span."""
    for x in axes:
        c = val(x, c)
    return c


def _vander_nd(vanders, points, degrees):
    """The pseudo-Vandermonde matrix in several variables, with one dimension for each variable's degree."""
    n = len(vanders)
    if n != len(points):
        raise ValueError(f"Expected {n} dimensions of sample points, got {len(points)}")
    if n != len(degrees):
        raise ValueError(f"Expected {n} dimensions of degrees, got {len(degrees)}")
    if n == 0:
        raise ValueError("Unable to guess a dtype or shape when no points are given")
    points = np.asarray(tuple(points)) + 0.0
    along = [tuple(slice(None) if i == k else None for k in range(n)) for i in range(n)]
    return _functools.reduce(_operator.mul, (vanders[i](points[i], degrees[i])[(..., *along[i])] for i in range(n)))


def _vander_nd_flat(vanders, points, degrees):
    """The same with the degrees' dimensions joined into one."""
    v = _vander_nd(vanders, points, degrees)
    return v.reshape(v.shape[:-len(degrees)] + (-1,))


def _fit(vander, x, y, deg, rcond=None, full=False, w=None):
    """The least-squares fit of a series to points. `deg` is the highest degree, or the list of degrees to use."""
    x = np.asarray(x) + 0.0
    y = np.asarray(y) + 0.0
    deg = np.asarray(deg)
    if deg.ndim > 1 or deg.dtype.kind not in "iu" or deg.size == 0:
        raise TypeError("deg must be an int or non-empty 1-D array of int")
    if deg.min() < 0:
        raise ValueError("expected deg >= 0")
    if x.ndim != 1:
        raise TypeError("expected 1D vector for x")
    if x.size == 0:
        raise TypeError("expected non-empty vector for x")
    if y.ndim < 1 or y.ndim > 2:
        raise TypeError("expected 1D or 2D array for y")
    if len(x) != len(y):
        raise TypeError("expected x and y to have same length")
    used = np.sort(deg) if deg.ndim else np.arange(int(deg) + 1)
    top = int(used[-1])
    van = vander(x, top)
    lhs, rhs = (van[:, used] if deg.ndim else van).T, y.T
    if w is not None:
        w = np.asarray(w) + 0.0
        if w.ndim != 1:
            raise TypeError("expected 1D vector for w")
        if len(x) != len(w):
            raise TypeError("expected x and w to have same length")
        lhs, rhs = lhs * w, rhs * w
    if rcond is None:
        rcond = len(x) * np.finfo(x.dtype).eps
    squares = np.square(lhs.real) + np.square(lhs.imag) if lhs.dtype.kind == "c" else np.square(lhs)
    scale = np.sqrt(squares.sum(1))                 # columns of the matrix are given length one
    scale[scale == 0] = 1
    c, resids, rank, s = np.linalg.lstsq(lhs.T / scale, rhs.T, rcond)
    c = (c.T / scale).T
    if deg.ndim:
        every = np.zeros((top + 1, *c.shape[1:]), dtype=c.dtype)
        every[used] = c
        c = every
    if full:
        return c, [resids, rank, s, rcond]
    if rank != len(used):
        _warnings.warn("The fit may be poorly conditioned", np.exceptions.RankWarning, stacklevel=3)
    return c


# ---------------------------------------------------------------- the bases: only what differs between them
#
# Where a formula is the same for series and for numbers it is written once: `lower(c0, c1, ck, n, ring)` is one step
# of Clenshaw's scheme, which replaces c0 * P[n-1] + c1 * P[n] and the next coefficient ck by a pair one degree lower.
# The products of two series and the conversion to powers are that scheme, run with the sums and products by x of the
# basis (`ring`) or of plain polynomials.

def _counts(start, stop, like):
    """The numbers start, start + 1, ... stop - 1, of the type of `like`, as a column that multiplies its rows."""
    return np.arange(start, stop).astype(like.real.dtype).reshape((-1,) + (1,) * (like.ndim - 1))


class _Basis:
    """Formulas most of the bases have in common."""
    domain = (-1.0, 1.0)
    x = (0, 1)                  # the series that is x itself

    @staticmethod
    def line(off, scl):
        """The coefficients of off + scl * x."""
        return [off, scl]

    @staticmethod
    def root_of_line(c):
        """The root of a series of degree one."""
        return -c[0] / c[1]

    @staticmethod
    def arguments(x):
        """What `first`, `next` and `clenshaw` need made from x."""
        return (x,)

    @staticmethod
    def divide(ring, c1, c2):
        return _div(ring.mul, c1, c2)

    @staticmethod
    def power(ring, c, n):
        out = c
        for _ in range(n - 1):
            out = ring.mul(out, c)
        return out


class _Powers(_Basis):
    """1, x, x**2, ..."""
    prefix, letter, title = "poly", None, "Polynomial"

    @staticmethod
    def times_x(c, out):
        out[1:] = c

    @staticmethod
    def multiply(c1, c2, ring):
        return np.convolve(c1, c2)

    @staticmethod
    def power(ring, c, n):
        out = c
        for _ in range(n - 1):
            out = np.convolve(out, c)
        return out

    @staticmethod
    def divide(ring, c1, c2):
        if len(c1) < len(c2):
            return c1[:1] * 0, c1
        lead = c2[-1]
        if len(c2) == 1:
            return c1 / lead, c1[:1] * 0
        rest, n = c2[:-1] / lead, len(c2) - 1
        for j in range(len(c1) - 1, n - 1, -1):
            c1[j - n:j] -= rest * c1[j]
        return c1[n:] / lead, trimseq(c1[:n])

    @staticmethod
    def value(x, c):
        out = c[-1] + x * 0
        for i in range(len(c) - 2, -1, -1):
            out = c[i] + out * x
        return out

    @staticmethod
    def derivative(c):
        return c[1:] * _counts(1, len(c), c)

    @staticmethod
    def integral(c, out):
        out[1:] = c / _counts(1, len(c) + 1, c)

    @staticmethod
    def first(x):
        return x

    @staticmethod
    def next(v1, v2, i, x):
        return v1 * x

    @staticmethod
    def companion(c, n):
        return 1, None, None, -(c[:-1] / c[-1])


class _ChebyshevT(_Basis):
    """T[n](cos t) = cos(n t), so a series is a symmetric series in z = exp(i t), and products are convolutions."""
    prefix, letter, title = "cheb", "T", "Chebyshev"

    @staticmethod
    def to_z(c):
        n = len(c)
        zs = np.zeros(2 * n - 1, dtype=c.dtype)
        zs[n - 1:] = c / 2
        return zs + zs[::-1]

    @staticmethod
    def from_z(zs):
        c = zs[len(zs) // 2:].copy()
        c[1:] *= 2
        return c

    @staticmethod
    def times_x(c, out):
        out[1] = c[0]
        half = c[1:] / 2
        out[2:] = half
        out[:-2] += half

    @classmethod
    def multiply(cls, c1, c2, ring):
        return cls.from_z(np.convolve(cls.to_z(c1), cls.to_z(c2)))

    @classmethod
    def power(cls, ring, c, n):
        zs = out = cls.to_z(c)
        for _ in range(n - 1):
            out = np.convolve(out, zs)
        return cls.from_z(out)

    @classmethod
    def divide(cls, ring, c1, c2):
        if len(c1) < len(c2):
            return c1[:1] * 0, c1
        if len(c2) == 1:
            return c1 / c2[-1], c1[:1] * 0
        z1, z2 = cls.to_z(c1), cls.to_z(c2)
        lead, n = z2[0], len(z2)
        z2 = z2 / lead
        steps = len(z1) - n
        quo = np.empty(steps + 1, dtype=z1.dtype)
        for i in range(steps // 2 + 1):             # from both ends at once: the series stay symmetric
            j, r = steps - i, z1[i]
            quo[i] = quo[j] = r
            taken = r * z2
            z1[i:i + n] -= taken
            if i != j:
                z1[j:j + n] -= taken
        rem = z1[steps // 2 + 1:steps // 2 - 1 + n].copy()
        return trimseq(cls.from_z(quo / lead)), trimseq(cls.from_z(rem))

    @staticmethod
    def lower(c0, c1, ck, n, ring):
        return ring.sub(ck, c1), ring.add(c0, ring.mulx(c1) * 2)

    @staticmethod
    def finish(c0, c1, ring):
        return ring.add(c0, ring.mulx(c1))

    @staticmethod
    def arguments(x):
        return x, 2 * x

    @staticmethod
    def clenshaw(c0, c1, ck, n, x, x2):
        return ck - c1, c0 + c1 * x2

    @staticmethod
    def last(c0, c1, x, x2=None):
        return c0 + c1 * x

    @staticmethod
    def derivative(c):
        der = np.empty((len(c) - 1, *c.shape[1:]), dtype=c.dtype)
        for j in range(len(c) - 1, 2, -1):
            der[j - 1] = (2 * j) * c[j]
            c[j - 2] += (j * c[j]) / (j - 2)
        if len(c) > 2:
            der[1] = 4 * c[2]
        der[0] = c[1]
        return der

    @staticmethod
    def integral(c, out):
        out[1] = c[0]
        if len(c) > 1:
            out[2] = c[1] / 4
        for j in range(2, len(c)):
            out[j + 1] = c[j] / (2 * (j + 1))
            out[j - 1] -= c[j] / (2 * (j - 1))

    @staticmethod
    def first(x, x2):
        return x

    @staticmethod
    def next(v1, v2, i, x, x2):
        return v1 * x2 - v2

    @staticmethod
    def companion(c, n):
        scl = np.array([1.0] + [np.sqrt(0.5)] * (n - 1))
        beside = np.array([np.sqrt(0.5)] + [0.5] * (n - 2))
        return beside, beside, None, -((c[:-1] / c[-1]) * (scl / scl[-1]) * 0.5)

    @staticmethod
    def gauss(n, fns):
        return np.cos(np.pi * np.arange(1, 2 * n, 2) / (2.0 * n)), np.ones(n) * (np.pi / n)

    @staticmethod
    def weight(x):
        return 1.0 / (np.sqrt(1.0 + x) * np.sqrt(1.0 - x))


def _polished(x, fns, c):
    """Roots x of the series c after one step of Newton's method, and the unscaled weights there."""
    slope = fns.val(x, fns.der(c))
    x = x - fns.val(x, c) / slope
    before = fns.val(x, c[1:])
    before /= np.abs(before).max()
    slope /= np.abs(slope).max()
    return x, 1 / (before * slope)


def _evened(x, w):
    """Points and weights made exactly symmetric about 0."""
    return (x - x[::-1]) / 2, (w + w[::-1]) / 2


class _LegendreP(_Basis):
    prefix, letter, title = "leg", "P", "Legendre"

    @staticmethod
    def times_x(c, out):
        out[1] = c[0]
        i = _counts(1, len(c), c)
        out[2:] = c[1:] * (i + 1) / (2 * i + 1)
        out[:-2] += c[1:] * i / (2 * i + 1)

    @staticmethod
    def lower(c0, c1, ck, n, ring):
        return ring.sub(ck, c1 * (n - 1) / n), ring.add(c0, ring.mulx(c1) * (2 * n - 1) / n)

    @staticmethod
    def finish(c0, c1, ring):
        return ring.add(c0, ring.mulx(c1))

    @staticmethod
    def clenshaw(c0, c1, ck, n, x):
        return ck - c1 * ((n - 1) / n), c0 + c1 * x * ((2 * n - 1) / n)

    @staticmethod
    def last(c0, c1, x):
        return c0 + c1 * x

    @staticmethod
    def derivative(c):
        for j in range(len(c) - 1, 2, -1):
            c[j - 2] += c[j]
        return c[1:] * (2 * _counts(1, len(c), c) - 1)

    @staticmethod
    def integral(c, out):
        shares = c / (2 * _counts(0, len(c), c) + 1)
        out[1:] = shares
        out[1:-2] -= shares[2:]

    @staticmethod
    def first(x):
        return x

    @staticmethod
    def next(v1, v2, i, x):
        return (v1 * x * (2 * i - 1) - v2 * (i - 1)) / i

    @staticmethod
    def companion(c, n):
        scl = 1.0 / np.sqrt(2 * np.arange(n) + 1)
        beside = np.arange(1, n) * scl[:n - 1] * scl[1:n]
        return beside, beside, None, -((c[:-1] / c[-1]) * (scl / scl[-1]) * (n / (2 * n - 1)))

    @staticmethod
    def gauss(n, fns):
        c = np.array([0] * n + [1])
        x, w = _evened(*_polished(np.linalg.eigvalsh(fns.companion(c)), fns, c))
        return x, w * (2.0 / w.sum())

    @staticmethod
    def weight(x):
        return x * 0.0 + 1.0


class _LaguerreL(_Basis):
    prefix, letter, title = "lag", "L", "Laguerre"
    domain = (0.0, 1.0)
    x = (1, -1)

    @staticmethod
    def line(off, scl):
        return [off + scl, -scl]

    @staticmethod
    def root_of_line(c):
        return 1 + c[0] / c[1]

    @staticmethod
    def times_x(c, out):
        i = _counts(1, len(c), c)
        out[0], out[1] = c[0], -c[0]
        out[2:] = -c[1:] * (i + 1)
        out[1:-1] += c[1:] * (2 * i + 1)
        out[:-2] -= c[1:] * i

    @staticmethod
    def lower(c0, c1, ck, n, ring):
        return ring.sub(ck, (c1 * (n - 1)) / n), ring.add(c0, ring.sub((2 * n - 1) * c1, ring.mulx(c1)) / n)

    @staticmethod
    def finish(c0, c1, ring):
        return ring.add(c0, ring.sub(c1, ring.mulx(c1)))

    @staticmethod
    def clenshaw(c0, c1, ck, n, x):
        return ck - (c1 * (n - 1)) / n, c0 + (c1 * ((2 * n - 1) - x)) / n

    @staticmethod
    def last(c0, c1, x):
        return c0 + c1 * (1 - x)

    @staticmethod
    def derivative(c):
        for j in range(len(c) - 1, 1, -1):
            c[j - 1] += c[j]
        return -c[1:]

    @staticmethod
    def integral(c, out):
        out[0] = c[0]
        out[1:] = -c
        out[1:-1] += c[1:]

    @staticmethod
    def first(x):
        return 1 - x

    @staticmethod
    def next(v1, v2, i, x):
        return (v1 * (2 * i - 1 - x) - v2 * (i - 1)) / i

    @staticmethod
    def companion(c, n):
        beside = -np.arange(1, n)
        return beside, beside, 2.0 * np.arange(n) + 1.0, (c[:-1] / c[-1]) * n

    @staticmethod
    def gauss(n, fns):
        c = np.array([0] * n + [1])
        x, w = _polished(np.linalg.eigvalsh(fns.companion(c)), fns, c)
        return x, w / w.sum()

    @staticmethod
    def weight(x):
        return np.exp(-x)


class _HermiteHe(_Basis):
    """The probabilists' Hermite polynomials; the physicists' ones below are these but for factors of two."""
    prefix, letter, title = "herme", "He", "HermiteE"
    two = 1

    @staticmethod
    def doubled(c):
        """c times `two`."""
        return c

    @staticmethod
    def times_x(c, out):
        out[1:] = c
        out[:-2] += c[1:] * _counts(1, len(c), c)

    @classmethod
    def lower(cls, c0, c1, ck, n, ring):
        return ring.sub(ck, c1 * (cls.two * (n - 1))), ring.add(c0, cls.doubled(ring.mulx(c1)))

    @classmethod
    def finish(cls, c0, c1, ring):
        return ring.add(c0, cls.doubled(ring.mulx(c1)))

    @classmethod
    def arguments(cls, x):
        return (cls.doubled(x),)

    @classmethod
    def clenshaw(cls, c0, c1, ck, n, x):
        return ck - c1 * (cls.two * (n - 1)), c0 + c1 * x

    @staticmethod
    def last(c0, c1, x):
        return c0 + c1 * x

    @classmethod
    def derivative(cls, c):
        return (cls.two * _counts(1, len(c), c)) * c[1:]

    @classmethod
    def integral(cls, c, out):
        out[1:] = c / (cls.two * _counts(1, len(c) + 1, c))

    @staticmethod
    def first(x):
        return x

    @classmethod
    def next(cls, v1, v2, i, x):
        return v1 * x - v2 * (cls.two * (i - 1))

    @classmethod
    def companion(cls, c, n):
        scl = np.cumprod(np.hstack((1.0, 1.0 / np.sqrt(float(cls.two) * np.arange(n - 1, 0, -1)))))[::-1]
        beside = np.sqrt(1 / cls.two * np.arange(1, n))
        return beside, beside, None, -(scl * c[:-1] / (float(cls.two) * c[-1]))

    @classmethod
    def _normed(cls, x, n):
        """The n-th polynomial scaled to length one under the weight."""
        c0, c1 = 0.0, 1.0 / np.sqrt(np.sqrt(2 * np.pi / cls.two))
        if n == 0:
            return np.full(x.shape, c1)
        for k in range(n, 1, -1):
            c0, c1 = -c1 * np.sqrt((k - 1.0) / k), c0 + c1 * x * np.sqrt(cls.two / k)
        return c0 + c1 * x * np.sqrt(cls.two)

    @classmethod
    def gauss(cls, n, fns):
        x = np.linalg.eigvalsh(fns.companion(np.array([0] * n + [1])))
        x = x - cls._normed(x, n) / (cls._normed(x, n - 1) * np.sqrt(cls.two * n))
        before = cls._normed(x, n - 1)
        before /= np.abs(before).max()
        x, w = _evened(x, 1 / (before * before))
        return x, w * (np.sqrt(2 * np.pi / cls.two) / w.sum())

    @staticmethod
    def weight(x):
        return np.exp(-0.5 * x ** 2)


class _HermiteH(_HermiteHe):
    prefix, letter, title = "herm", "H", "Hermite"
    two = 2
    x = (0, 1 / 2)

    @staticmethod
    def doubled(c):
        return c * 2

    @staticmethod
    def line(off, scl):
        return [off, scl / 2]

    @staticmethod
    def root_of_line(c):
        return -0.5 * c[0] / c[1]

    @staticmethod
    def times_x(c, out):
        out[1:] = c / 2
        out[:-2] += c[1:] * _counts(1, len(c), c)

    @staticmethod
    def weight(x):
        return np.exp(-x ** 2)


# ---------------------------------------------------------------- the functions of a basis

def _floats(c):
    """A new array of at least one dimension; whole numbers become float64."""
    c = np.array(c, ndmin=1, copy=True)
    return c.astype(np.float64) if c.dtype.kind in "biu" else c


def _real_if_real(roots, matrix):
    """The roots of a real matrix as real numbers when none has an imaginary part."""
    return roots.real if matrix.dtype.kind != "c" and roots.dtype.kind == "c" and (roots.imag == 0).all() else roots


def _axis_to_front(c, axis):
    if not -c.ndim <= axis < c.ndim:
        raise np.exceptions.AxisError(axis, c.ndim)
    return np.moveaxis(c, axis, 0)


def _functions(basis):
    """The functions of one basis, under their names without the prefix: add, val, der, ..."""
    ring = fns = _types.SimpleNamespace()       # what the formulas of a basis call back

    def line(off, scl):
        """The series off + scl * x."""
        return np.array(basis.line(off, scl)) if scl != 0 else np.array([off])

    def add(c1, c2):
        """The sum of two series."""
        return _add(c1, c2)

    def sub(c1, c2):
        """The difference of two series."""
        return _sub(c1, c2)

    def mulx(c):
        """A series multiplied by x."""
        [c] = as_series([c])
        if len(c) == 1 and c[0] == 0:
            return c
        out = np.zeros(len(c) + 1, dtype=c.dtype)
        out[0] = c[0] * 0
        basis.times_x(c, out)
        return out

    def clenshaw(c, scale, ring):
        """The series c, its coefficients multiplied by `scale`, worked out in the arithmetic of `ring`."""
        c0, c1 = (c[-2] * scale, c[-1] * scale) if len(c) > 1 else (c[0] * scale, 0)
        for n in range(len(c) - 1, 1, -1):
            c0, c1 = basis.lower(c0, c1, c[n - 2] * scale, n, ring)
        return basis.finish(c0, c1, ring)

    def mul(c1, c2):
        """The product of two series."""
        [c1, c2] = as_series([c1, c2])
        if hasattr(basis, "multiply"):
            return trimseq(basis.multiply(c1, c2, ring))
        return clenshaw(c2, c1, ring) if len(c1) > len(c2) else clenshaw(c1, c2, ring)

    def div(c1, c2):
        """(quotient, remainder) of two series."""
        [c1, c2] = as_series([c1, c2])
        if c2[-1] == 0:
            raise ZeroDivisionError
        return basis.divide(ring, c1, c2)

    def pow(c, pow, maxpower=16):
        """A series raised to a whole power."""
        [c] = as_series([c])
        n = _whole_power(pow, maxpower)
        return np.array([1], dtype=c.dtype) if n == 0 else c if n == 1 else basis.power(ring, c, n)

    def der(c, m=1, scl=1, axis=0):
        """The m-th derivative, multiplied by `scl` each time."""
        c = _floats(c)
        times, axis = _as_int(m, "the order of derivation"), _as_int(axis, "the axis")
        if times < 0:
            raise ValueError("The order of derivation must be non-negative")
        moved = _axis_to_front(c, axis)
        if times == 0:
            return c
        if times >= len(moved):
            moved = moved[:1] * 0
        else:
            for _ in range(times):
                moved *= scl
                moved = basis.derivative(moved)
        return np.moveaxis(moved, 0, axis)

    def int(c, m=1, k=[], lbnd=0, scl=1, axis=0):
        """The m-th integral from `lbnd`, multiplied by `scl` each time before the next constant of `k` is added."""
        c = _floats(c)
        k = list(k) if np.iterable(k) else [k]
        times, axis = _as_int(m, "the order of integration"), _as_int(axis, "the axis")
        if times < 0:
            raise ValueError("The order of integration must be non-negative")
        if len(k) > times:
            raise ValueError("Too many integration constants")
        if np.ndim(lbnd) != 0:
            raise ValueError("lbnd must be a scalar.")
        if np.ndim(scl) != 0:
            raise ValueError("scl must be a scalar.")
        c = _axis_to_front(c, axis)
        for constant in k + [0] * (times - len(k)):
            c *= scl
            if len(c) == 1 and np.all(c[0] == 0):
                c[0] += constant
                continue
            out = np.empty((len(c) + 1, *c.shape[1:]), dtype=c.dtype)
            out[0] = c[0] * 0
            basis.integral(c, out)
            out[0] += constant - val(lbnd, out)
            c = out
        return np.moveaxis(c, 0, axis)

    def val(x, c, tensor=True):
        """The value of a series at x. With `tensor`, every column of c is a series, evaluated at every x."""
        c = _floats(c)
        if isinstance(x, (tuple, list)):
            x = np.asarray(x)
        if isinstance(x, np.ndarray) and tensor:
            c = c.reshape(c.shape + (1,) * x.ndim)
        if hasattr(basis, "value"):
            return basis.value(x, c)
        x = basis.arguments(x)
        c0, c1 = (c[-2], c[-1]) if len(c) > 1 else (c[0], 0)
        for n in range(len(c) - 1, 1, -1):
            c0, c1 = basis.clenshaw(c0, c1, c[n - 2], n, *x)
        return basis.last(c0, c1, *x)

    def val2d(x, y, c):
        """The value of a series in two variables at the points (x, y)."""
        return _valnd(val, c, x, y)

    def val3d(x, y, z, c):
        """The value of a series in three variables at the points (x, y, z)."""
        return _valnd(val, c, x, y, z)

    def valnd(pts, c):
        """The value of a series in several variables at points given by their coordinates."""
        return _valnd(val, c, *pts)

    def grid2d(x, y, c):
        """The value of a series in two variables on the grid of x and y."""
        return _gridnd(val, c, x, y)

    def grid3d(x, y, z, c):
        """The value of a series in three variables on the grid of x, y and z."""
        return _gridnd(val, c, x, y, z)

    def fromroots(roots):
        """The series with these roots."""
        return _fromroots(line, mul, roots)

    def vander(x, deg):
        """The matrix whose columns are the basis's first deg + 1 polynomials at x."""
        deg = _as_int(deg, "deg")
        if deg < 0:
            raise ValueError("deg must be non-negative")
        x = np.array(x, ndmin=1) + 0.0
        v = np.empty((deg + 1, *x.shape), dtype=x.dtype)
        v[0] = x * 0 + 1
        if deg > 0:
            x = basis.arguments(x)
            v[1] = basis.first(*x)
            for i in range(2, deg + 1):
                v[i] = basis.next(v[i - 1], v[i - 2], i, *x)
        return np.moveaxis(v, 0, -1)

    def vander2d(x, y, deg):
        """The same for two variables, with deg = [degree in x, degree in y]."""
        return _vander_nd_flat((vander, vander), (x, y), deg)

    def vander3d(x, y, z, deg):
        """The same for three variables."""
        return _vander_nd_flat((vander, vander, vander), (x, y, z), deg)

    def fit(x, y, deg, rcond=None, full=False, w=None):
        """The series that fits the points best in least squares."""
        return _fit(vander, x, y, deg, rcond, full, w)

    def companion(c):
        """The matrix whose eigenvalues are the roots of the series, symmetric where the basis allows it."""
        [c] = as_series([c])
        if len(c) < 2:
            raise ValueError("Series must have maximum degree of at least 1.")
        if len(c) == 2:
            return np.array([[basis.root_of_line(c)]])
        n = len(c) - 1
        below, above, middle, last = basis.companion(c, n)
        mat = np.zeros((n, n), dtype=c.dtype)
        flat = mat.reshape(-1)
        for start, values in ((n, below), (1, above), (0, middle)):
            if values is not None:
                flat[start::n + 1] = values
        mat[:, -1] += last
        return mat

    def roots(c):
        """The roots of a series, sorted."""
        [c] = as_series([c])
        if len(c) < 2:
            return np.array([], dtype=c.dtype)
        if len(c) == 2:
            return np.array([basis.root_of_line(c)])
        m = companion(c)
        found = np.linalg.eigvals(m if basis is _Powers else m[::-1, ::-1])     # turned round: smaller errors
        found.sort()
        return _real_if_real(found, m) if basis in (_Powers, _LaguerreL, _HermiteH) else found

    def gauss(deg):
        """The points and weights of Gaussian quadrature that is exact up to degree 2 * deg - 1."""
        n = _as_int(deg, "deg")
        if n <= 0:
            raise ValueError("deg must be a positive integer")
        return basis.gauss(n, fns)

    def weight(x):
        """The weight the basis is orthogonal under."""
        return basis.weight(x)

    def to_poly(c):
        """The same polynomial in powers of x."""
        [c] = as_series([c])
        return c if len(c) == 1 else clenshaw(c, 1, _PLAIN)

    def from_poly(pol):
        """The series of a polynomial given in powers of x."""
        [pol] = as_series([pol])
        out = 0
        for i in range(len(pol) - 1, -1, -1):
            out = add(mulx(out), pol[i])
        return out

    shared = [line, add, sub, mulx, mul, div, pow, val, der, int, fromroots, vander, fit, roots, val2d, val3d, valnd,
              grid2d, grid3d, vander2d, vander3d, companion]
    for f in shared + ([] if basis is _Powers else [gauss, weight]):
        setattr(fns, f.__name__, f)
    fns.trim = trimcoef
    if basis is _Powers:
        pow.__defaults__ = (None,)
    else:
        for f, name in ((to_poly, f"{basis.prefix}2poly"), (from_poly, f"poly2{basis.prefix}")):
            f.__name__ = f.__qualname__ = name
            setattr(fns, name, f)
    return fns


# ---------------------------------------------------------------- the classes

_RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_LOWERED = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


class ABCPolyBase:
    """What the six classes of series share: a series with its domain, its window and the symbol it is printed with."""
    __hash__ = None
    __array_ufunc__ = None          # array + series is left to the series
    maxpower = 100
    basis_name = None
    _use_unicode = _os.name != "nt"
    _superscript_mapping, _subscript_mapping = _RAISED, _LOWERED

    def __init__(self, coef, domain=None, window=None, symbol="x"):
        [self.coef] = as_series([coef], trim=False)
        for name, value in (("domain", domain), ("window", window)):
            if value is not None:
                [value] = as_series([value], trim=False)
                if len(value) != 2:
                    raise ValueError(f"{name.capitalize()} has wrong number of elements.")
                setattr(self, name, value)
        if not hasattr(symbol, "isidentifier"):
            raise TypeError("Symbol must be a non-empty string")
        if not symbol.isidentifier():
            raise ValueError("Symbol string must be a valid Python identifier")
        self._symbol = symbol

    @property
    def symbol(self):
        """The name of the variable in print."""
        return self._symbol

    def _like(self, coef):
        """A series of the same kind with other coefficients."""
        return self.__class__(coef, self.domain, self.window, self.symbol)

    # ---- printing

    def __repr__(self):
        coef, domain, window = (np.array_repr(a)[6:-1] for a in (self.coef, self.domain, self.window))
        return f"{self.__class__.__name__}({coef}, domain={domain}, window={window}, symbol='{self.symbol}')"

    def __format__(self, fmt_str):
        if fmt_str == "":
            return str(self)
        if fmt_str not in ("ascii", "unicode"):
            raise ValueError(f"Unsupported format string '{fmt_str}' passed to {self.__class__}.__format__. "
                             "Valid options are 'ascii' and 'unicode'")
        return self._text(self._str_term_ascii if fmt_str == "ascii" else self._str_term_unicode)

    def __str__(self):
        return self._text(self._str_term_unicode if self._use_unicode else self._str_term_ascii)

    def _text(self, term):
        """The series written out, a line broken before the sign of the term that would not fit."""
        width = max(1, np.get_printoptions()["linewidth"])
        out = format_float(self.coef[0])
        symbol, parens = self._format_term(format_float, *self.mapparms())
        if parens:
            symbol = f"({symbol})"
        for i, c in enumerate(self.coef[1:], 1):
            try:
                text = "+ " + format_float(c, parens=True) if c >= 0 else "- " + format_float(-c, parens=True)
            except TypeError:               # complex coefficients have no sign
                text = f"+ {c}"
            text += term(str(i), symbol)
            length = len(out) - out.rfind("\n") + len(text) + (2 if i < len(self) - 1 else 0)
            if length >= width:
                text = text.replace(" ", "\n", 1)
            out += " " + text
        return out

    @classmethod
    def _needs_name(cls, method):
        if cls.basis_name is None:
            raise NotImplementedError(f"Subclasses must define either a basis_name, or override {method}")

    @classmethod
    def _str_term_unicode(cls, i, arg_str):
        cls._needs_name("_str_term_unicode(cls, i, arg_str)")
        return f"·{cls.basis_name}{i.translate(_LOWERED)}({arg_str})"

    @classmethod
    def _str_term_ascii(cls, i, arg_str):
        cls._needs_name("_str_term_ascii(cls, i, arg_str)")
        return f" {cls.basis_name}_{i}({arg_str})"

    @classmethod
    def _repr_latex_term(cls, i, arg_str, needs_parens):
        cls._needs_name("_repr_latex_term(i, arg_str, needs_parens)")
        return f"{{{cls.basis_name}}}_{{{i}}}({arg_str})"

    @staticmethod
    def _repr_latex_scalar(x, parens=False):
        return rf"\text{{{format_float(x, parens=parens)}}}"

    def _format_term(self, scalar_format, off, scale):
        """The variable after the map from domain to window, and whether it needs parentheses."""
        if off == 0 and scale == 1:
            return self.symbol, False
        term = self.symbol if scale == 1 else f"{scalar_format(scale)}{self.symbol}"
        return (term if off == 0 else f"{scalar_format(off)} + {term}"), True

    def _repr_latex_(self):
        """The series as IPython shows it; terms that are zero are grey."""
        term, parens = self._format_term(self._repr_latex_scalar, *self.mapparms())
        body = ""
        for i, c in enumerate(self.coef):
            if i == 0:
                text = self._repr_latex_scalar(c)
            elif not isinstance(c, _numbers.Real):
                text = f" + ({self._repr_latex_scalar(c)})"
            elif c >= 0:
                text = f" + {self._repr_latex_scalar(c, parens=True)}"
            else:
                text = f" - {self._repr_latex_scalar(-c, parens=True)}"
            base = self._repr_latex_term(i, term, parens)
            if base != "1":
                text += rf"\,{base}"
            body += rf"\color{{LightGray}}{{{text}}}" if c == 0 else text
        return rf"${self.symbol} \mapsto {body}$"

    # ---- pickling, comparing

    def __getstate__(self):
        return {**self.__dict__, "coef": self.coef.copy(), "domain": self.domain.copy(), "window": self.window.copy()}

    def __setstate__(self, state):
        self.__dict__ = state

    def has_samecoef(self, other):
        """Whether the coefficients are the same."""
        return len(self.coef) == len(other.coef) and np.all(self.coef == other.coef)

    def has_samedomain(self, other):
        """Whether the domains are the same."""
        return np.all(self.domain == other.domain)

    def has_samewindow(self, other):
        """Whether the windows are the same."""
        return np.all(self.window == other.window)

    def has_sametype(self, other):
        """Whether the other series is of this class."""
        return isinstance(other, self.__class__)

    def __eq__(self, other):
        return (self.has_sametype(other) and self.has_samedomain(other) and self.has_samewindow(other)
                and self.has_samecoef(other) and self.symbol == other.symbol)

    def __ne__(self, other):
        return not self == other

    # ---- arithmetic

    def __call__(self, arg):
        return self._val(mapdomain(arg, self.domain, self.window), self.coef)

    def __iter__(self):
        return iter(self.coef)

    def __len__(self):
        return len(self.coef)

    def __neg__(self):
        return self._like(-self.coef)

    def __pos__(self):
        return self

    def _get_coefficients(self, other):
        """The coefficients of another series of the same kind; anything else as it is."""
        if not isinstance(other, ABCPolyBase):
            return other
        if not self.has_sametype(other):
            raise TypeError("Polynomial types differ")
        if not self.has_samedomain(other):
            raise TypeError("Domains differ")
        if not self.has_samewindow(other):
            raise TypeError("Windows differ")
        if self.symbol != other.symbol:
            raise ValueError("Polynomial symbols differ")
        return other.coef

    def _both(self, op, a, b):
        """op(a, b) as a series, or as several; NotImplemented when the operands are not coefficients."""
        try:
            out = op(a, b)
        except ZeroDivisionError:
            raise
        except Exception:
            return NotImplemented
        return tuple(self._like(c) for c in out) if isinstance(out, tuple) else self._like(out)

    def __add__(self, other):
        return self._both(self._add, self.coef, self._get_coefficients(other))

    def __sub__(self, other):
        return self._both(self._sub, self.coef, self._get_coefficients(other))

    def __mul__(self, other):
        return self._both(self._mul, self.coef, self._get_coefficients(other))

    def __divmod__(self, other):
        return self._both(self._div, self.coef, self._get_coefficients(other))

    def __floordiv__(self, other):
        both = self.__divmod__(other)
        return both if both is NotImplemented else both[0]

    def __mod__(self, other):
        both = self.__divmod__(other)
        return both if both is NotImplemented else both[1]

    def __truediv__(self, other):
        if not isinstance(other, (_numbers.Number, np.number)) or isinstance(other, bool):
            raise TypeError(f"unsupported types for true division: '{type(self)}', '{type(other)}'")
        return self.__floordiv__(other)

    def __pow__(self, other):
        return self._like(self._pow(self.coef, other, maxpower=self.maxpower))

    def __radd__(self, other):
        return self._both(self._add, other, self.coef)

    def __rsub__(self, other):
        return self._both(self._sub, other, self.coef)

    def __rmul__(self, other):
        return self._both(self._mul, other, self.coef)

    def __rdivmod__(self, other):
        return self._both(self._div, other, self.coef)

    def __rfloordiv__(self, other):
        both = self.__rdivmod__(other)
        return both if both is NotImplemented else both[0]

    def __rmod__(self, other):
        both = self.__rdivmod__(other)
        return both if both is NotImplemented else both[1]

    def __rtruediv__(self, other):
        return NotImplemented

    # ---- making others from it

    def copy(self):
        """The same series again."""
        return self._like(self.coef)

    def degree(self):
        """One less than the number of coefficients."""
        return len(self) - 1

    def cutdeg(self, deg):
        """The series without its terms above degree `deg`."""
        return self.truncate(deg + 1)

    def trim(self, tol=0):
        """The series without its trailing coefficients of at most `tol`."""
        return self._like(trimcoef(self.coef, tol))

    def truncate(self, size):
        """The series with its first `size` coefficients."""
        n = int(size)
        if n != size or n < 1:
            raise ValueError("size must be a positive integer")
        return self._like(self.coef[:n])

    def convert(self, domain=None, kind=None, window=None):
        """The same polynomial as a series of another class, domain or window."""
        kind = self.__class__ if kind is None else kind
        domain = kind.domain if domain is None else domain
        window = kind.window if window is None else window
        return self(kind.identity(domain, window=window, symbol=self.symbol))

    def mapparms(self):
        """(off, scl) of the map off + scl * x from the domain to the window."""
        return mapparms(self.domain, self.window)

    def integ(self, m=1, k=[], lbnd=None):
        """The m-th integral, with integration constants `k`, from `lbnd`."""
        off, scl = self.mapparms()
        return self._like(self._int(self.coef, m, k, 0 if lbnd is None else off + scl * lbnd, 1.0 / scl))

    def deriv(self, m=1):
        """The m-th derivative."""
        return self._like(self._der(self.coef, m, self.mapparms()[1]))

    def roots(self):
        """The roots, in the domain's coordinates."""
        return mapdomain(self._roots(self.coef), self.window, self.domain)

    def linspace(self, n=100, domain=None):
        """(x, y) at n evenly spaced points of the domain."""
        domain = self.domain if domain is None else domain
        x = np.linspace(domain[0], domain[1], n)
        return x, self(x)

    # ---- making them from something else

    @classmethod
    def fit(cls, x, y, deg, domain=None, rcond=None, full=False, w=None, window=None, symbol="x"):
        """The least-squares fit to points; the domain is what the points cover, unless given ([] is the class's)."""
        if domain is None:
            domain = getdomain(x)
            if domain[0] == domain[1]:
                domain[0] -= 1
                domain[1] += 1
        elif isinstance(domain, list) and not domain:
            domain = cls.domain
        window = cls.window if window is None else window
        found = cls._fit(mapdomain(x, domain, window), y, deg, w=w, rcond=rcond, full=full)
        if full:
            return cls(found[0], domain=domain, window=window, symbol=symbol), found[1]
        return cls(found, domain=domain, window=window, symbol=symbol)

    @classmethod
    def fromroots(cls, roots, domain=[], window=None, symbol="x"):
        """The series with these roots."""
        [roots] = as_series([roots], trim=False)
        if domain is None:
            domain = getdomain(roots)
        elif isinstance(domain, list) and not domain:
            domain = cls.domain
        window = cls.window if window is None else window
        off, scl = mapparms(domain, window)
        coef = cls._fromroots(off + scl * roots) / scl ** len(roots)
        return cls(coef, domain=domain, window=window, symbol=symbol)

    @classmethod
    def identity(cls, domain=None, window=None, symbol="x"):
        """The series that is x."""
        domain = cls.domain if domain is None else domain
        window = cls.window if window is None else window
        return cls(cls._line(*mapparms(window, domain)), domain, window, symbol)

    @classmethod
    def basis(cls, deg, domain=None, window=None, symbol="x"):
        """The basis's polynomial of degree `deg`."""
        n = int(deg)
        if n != deg or n < 0:
            raise ValueError("deg must be non-negative integer")
        return cls([0] * n + [1], cls.domain if domain is None else domain, cls.window if window is None else window, symbol)

    @classmethod
    def cast(cls, series, domain=None, window=None):
        """Another series as one of this class."""
        return series.convert(cls.domain if domain is None else domain, cls, cls.window if window is None else window)


def _series_class(basis, fns, doc, **extra):
    """The class of series in one basis: its functions under the names ABCPolyBase uses."""
    names = ("add", "sub", "mul", "div", "pow", "val", "int", "der", "fit", "line", "roots", "fromroots")
    return type(basis.title, (ABCPolyBase,), {
        "__doc__": doc, "__module__": __name__, "basis_name": basis.letter,
        "domain": np.array(basis.domain), "window": np.array(basis.domain),
        **{"_" + name: staticmethod(getattr(fns, name)) for name in names}, **extra})


# ---- the power basis writes its terms its own way

def _power_unicode(cls, i, arg_str):
    return f"·{arg_str}" + ("" if i == "1" else i.translate(_RAISED))


def _power_ascii(i, arg_str):
    return f" {arg_str}" + ("" if i == "1" else f"**{i}")


def _power_latex(i, arg_str, needs_parens):
    if needs_parens:
        arg_str = rf"\left({arg_str}\right)"
    return "1" if i == 0 else arg_str if i == 1 else f"{arg_str}^{{{i}}}"


def polyvalfromroots(x, r, tensor=True):
    """The value at x of the polynomial with leading coefficient 1 and roots r."""
    r = _floats(r)
    points = np.asarray(x) if isinstance(x, (tuple, list)) else x
    if isinstance(points, np.ndarray):
        if not tensor and points.ndim >= r.ndim:
            raise ValueError("x.ndim must be < r.ndim when tensor == False")
        r = r[(...,) + (None,) * points.ndim] if tensor else r          # each column of roots meets every point
    return (points - r).prod(axis=0)


# ---- Chebyshev series also interpolate, at the points where the error is spread evenly

def _points(npts, least):
    n = int(npts)
    if n != npts:
        raise ValueError("npts must be integer")
    if n < least:
        raise ValueError(f"npts must be >= {least}")
    return n


def chebpts1(npts):
    """The roots of T[npts]: Chebyshev points of the first kind."""
    n = _points(npts, 1)
    return np.sin(0.5 * np.pi / n * np.arange(-n + 1, n + 1, 2))


def chebpts2(npts):
    """The extremes of T[npts - 1]: Chebyshev points of the second kind."""
    return np.cos(np.linspace(-np.pi, 0, _points(npts, 2)))


def chebinterpolate(func, deg, args=()):
    """The series of degree `deg` that equals func(x, *args) at the Chebyshev points of the first kind."""
    deg = np.asarray(deg)
    if deg.ndim > 0 or deg.dtype.kind not in "iu" or deg.size == 0:
        raise TypeError("deg must be an int")
    if deg < 0:
        raise ValueError("expected deg >= 0")
    n = int(deg) + 1
    x = chebpts1(n)
    values = func(x, *args)
    c = np.dot(_chebyshev.vander(x, n - 1).T, values)
    c[0] /= n
    c[1:] /= 0.5 * n
    return c


def _interpolate(cls, func, deg, domain=None, args=()):
    """The series that equals the function at the Chebyshev points of the domain."""
    domain = cls.domain if domain is None else domain
    return cls(chebinterpolate(lambda x: func(mapdomain(x, cls.window, domain), *args), deg), domain=domain)


_PLAIN = _functions(_Powers)
_chebyshev = _functions(_ChebyshevT)
Polynomial = _series_class(_Powers, _PLAIN, "A polynomial in powers of x.", _str_term_unicode=classmethod(_power_unicode),
                           _str_term_ascii=staticmethod(_power_ascii), _repr_latex_term=staticmethod(_power_latex))
Chebyshev = _series_class(_ChebyshevT, _chebyshev, "A series in Chebyshev polynomials of the first kind.",
                          interpolate=classmethod(_interpolate))
_legendre, _laguerre, _hermite, _hermite_e = (_functions(b) for b in (_LegendreP, _LaguerreL, _HermiteH, _HermiteHe))
Legendre = _series_class(_LegendreP, _legendre, "A series in Legendre polynomials.")
Laguerre = _series_class(_LaguerreL, _laguerre, "A series in Laguerre polynomials.")
Hermite = _series_class(_HermiteH, _hermite, "A series in the physicists' Hermite polynomials.")
HermiteE = _series_class(_HermiteHe, _hermite_e, "A series in the probabilists' Hermite polynomials.")


# ---------------------------------------------------------------- the modules

_PACKAGE = __name__.rpartition(".")[0] + ".polynomial"


def _module(name, doc, contents, public=None):
    """A module of these things, importable as polynomial.<name>."""
    module = _types.ModuleType(f"{_PACKAGE}.{name}", doc)
    vars(module).update(contents, __all__=public or list(contents))
    _sys.modules[module.__name__] = module
    return module


def _basis_module(name, basis, fns, cls, *more, **private):
    """A basis's module: its functions with their prefix, its constants and its class; `private` names are not exported."""
    prefix, contents = basis.prefix, {}
    for short, value in vars(fns).items():
        full = short if "2" in short and "poly" in short else prefix + short
        if short != "trim":
            value.__name__ = value.__qualname__ = full
            value.__module__ = f"{_PACKAGE}.{name}"
        contents[full] = value
    contents.update({prefix + "domain": np.array(basis.domain), prefix + "zero": np.array([0]),
                     prefix + "one": np.array([1]), prefix + "x": np.array(basis.x), basis.title: cls})
    contents.update({f.__name__: f for f in more})
    return _module(name, cls.__doc__, {**contents, **private}, list(contents))


polyutils = _module("polyutils", "What the modules of all the bases use.", {
    f.__name__: f for f in (as_series, trimseq, trimcoef, getdomain, mapdomain, mapparms, format_float, _as_int, _add, _sub,
                            _div, _fromroots, _valnd, _gridnd, _vander_nd, _vander_nd_flat, _fit)},
    ["as_series", "trimseq", "trimcoef", "getdomain", "mapdomain", "mapparms", "format_float"])
polynomial = _basis_module("polynomial", _Powers, _PLAIN, Polynomial, polyvalfromroots)
chebyshev = _basis_module("chebyshev", _ChebyshevT, _chebyshev, Chebyshev, chebpts1, chebpts2, chebinterpolate,
                          _cseries_to_zseries=_ChebyshevT.to_z, _zseries_to_cseries=_ChebyshevT.from_z)
legendre = _basis_module("legendre", _LegendreP, _legendre, Legendre)
laguerre = _basis_module("laguerre", _LaguerreL, _laguerre, Laguerre)
hermite = _basis_module("hermite", _HermiteH, _hermite, Hermite)
hermite_e = _basis_module("hermite_e", _HermiteHe, _hermite_e, HermiteE)


def set_default_printstyle(style):
    """How series are printed: "unicode" (1.0 + 2.0·x²) or "ascii" (1.0 + 2.0 x**2)."""
    if style not in ("unicode", "ascii"):
        raise ValueError(f"Unsupported format string '{style}'. Valid options are 'ascii' and 'unicode'")
    ABCPolyBase._use_unicode = style == "unicode"
