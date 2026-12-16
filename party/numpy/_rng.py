"""Random numbers for party.numpy: bit for bit the numbers NumPy draws.

The same seed gives the same stream as NumPy's, number for number: the seed
mixing (SeedSequence), the bit generators (PCG64, MT19937, PCG64DXSM, Philox,
SFC64), the Generator that default_rng() returns and the legacy RandomState
behind np.random.seed(). tests/numpy/rng.py holds all of it against NumPy.

What every distribution is stands here in plain Python on ints and floats, one
number at a time, and this file works by itself. Under party.numpy the same is
done by native loops, with the same numbers and the same state afterwards:
_front.py has the most used ones (`_go_native`), _draws.py the rest, whole
arrays of parameters among them (`_go_faster`, when the first generator is
made). The methods below then see only what those do not take: sizes and
parameters of other kinds, and whatever NumPy refuses.

By itself the file gives a flat list in row order with a shape and a dtype
name to `_make`, the hook party.numpy sets to build its arrays; a draw with no
size is a Python number. Parameters may be numbers, nested lists or anything
with tolist(), and they broadcast as NumPy's do.

Three things outside the algorithms decide the last bit of some floats, and
all three are followed here:

  * On arm64 NumPy's compiler fused `a * b + c` into one rounding in the
    places marked `_fused` below, the legacy normal among them. On other
    machines NumPy rounds twice there, and so does this file (`_FUSE`).
  * The ziggurat tables behind standard_normal and standard_exponential are
    not copied from NumPy. `_ziggurat()` computes them; the comment there
    says how NumPy's values turned out to have been made.
  * The float32 normal and exponential call C's expf and log1pf, which do
    not always return the correctly rounded value, so the C library's own
    are called here too (`_c_float_function`).

multivariate_normal needs the linear algebra of party.numpy: its numbers are
NumPy's because both are linked to the same LAPACK and BLAS.
"""
import abc
import ctypes
import ctypes.util
import base64
import math
import platform
import struct
import sys
import threading
import types
import warnings
from bisect import bisect_right
from collections import namedtuple
from collections.abc import Sequence
from decimal import Decimal, localcontext
from fractions import Fraction
from operator import index as _index
from secrets import randbits

_make = None            # set by party.numpy: _make(flat_list, shape_tuple, dtype_name) -> array

_M32 = 0xFFFFFFFF
_M64 = 0xFFFFFFFFFFFFFFFF
_M128 = (1 << 128) - 1
_INF = math.inf


def _scalar_of(dtype, value):
    """One whole number as integers() gives it: of the dtype asked for, and Python's own where that is int or bool."""
    if _np is None or dtype is int or dtype is bool:
        return value
    return _np.dtype(_dtype_name(dtype)).type(value)


def _words(words, name):
    """The words of a state: an array, or a list where there is no party.numpy."""
    return list(words) if _np is None else _np.array(words, name)


def _out(flat, shape, dtype_name):
    """A result on its way out: the number itself when there is no shape, an array otherwise."""
    if shape is None or _make is None and shape == ():
        return flat[0]
    if _make is None:
        return flat, shape, dtype_name
    return _make(flat, shape, dtype_name)


# ---------------------------------------------------------------------------
# shapes, parameters and floats

def _shape(size):
    """`size` as NumPy takes it (None, a number, a sequence) as a shape, or None for one number."""
    if size is None:
        return None
    try:
        shape = (_index(size),)
    except TypeError:
        if not hasattr(size, "__len__"):
            raise TypeError(f"expected a sequence of integers or a single integer, got '{size}'") from None
        shape = tuple(_index(n) for n in size)
    if any(n < 0 for n in shape):
        raise ValueError("negative dimensions are not allowed")
    return shape


def _count(shape):
    return 1 if shape is None else math.prod(shape)


def _flat(x):
    """A number, nested lists or anything with tolist(), as (flat values, shape)."""
    if hasattr(x, "tolist"):
        x = x.tolist()
    if not isinstance(x, (list, tuple)):
        return [x], ()
    parts = [_flat(v) for v in x]
    inner = parts[0][1] if parts else ()
    if any(shape != inner for _, shape in parts):
        raise ValueError("the lists do not make a rectangular array")
    return [v for values, _ in parts for v in values], (len(x),) + inner


def _broadcast_shape(*shapes):
    """The shape NumPy's broadcasting gives these shapes together."""
    width = max(len(s) for s in shapes)
    out = [1] * width
    for d in range(width):
        first = 0
        for i, s in enumerate(shapes):
            n = s[d - width + len(s)] if d >= width - len(s) else 1
            if n != 1 and out[d] == 1:
                out[d], first = n, i
            elif n != 1 and n != out[d]:
                raise ValueError("shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between "
                                 f"arg {first} with shape {tuple(shapes[first])} and arg {i} with shape {tuple(s)}.")
    return tuple(out)


def _spread(flat, shape, to):
    """The flat values of an array of `shape`, repeated out to the shape `to`."""
    if 0 in to:
        return []
    shape = [1] * (len(to) - len(shape)) + list(shape)
    for axis, n in enumerate(to):
        if shape[axis] != n:
            block = math.prod(shape[axis + 1:])
            flat = [v for i in range(0, len(flat), block) for _ in range(n) for v in flat[i:i + block]]
            shape[axis] = n
    return flat


def _args(size, *params):
    """Parameters against each other and `size`: (shape, rows), one row of parameter
    values for each number to draw. rows is None when every parameter is one number."""
    shape = _shape(size)
    parts = [_flat(p) for p in params]
    if all(s == () for _, s in parts):
        return shape, None
    full = _broadcast_shape(*(s for _, s in parts))
    if shape is not None:
        if _broadcast_shape(shape, full) != shape:
            raise ValueError(f"Output size {shape} is not compatible with broadcast dimensions of inputs {_broadcast_shape(shape, full)}.")
        full = shape
    return full, list(zip(*(_spread(values, s, full) for values, s in parts)))


_DTYPE_NAMES = {
    int: "int64", float: "float64", bool: "bool", "int": "int64", "float": "float64", "bool_": "bool", "?": "bool",
    "b": "int8", "B": "uint8", "h": "int16", "H": "uint16", "i": "int32", "I": "uint32", "l": "int64", "L": "uint64",
    "q": "int64", "Q": "uint64", "f": "float32", "d": "float64", "i1": "int8", "u1": "uint8", "i2": "int16",
    "u2": "uint16", "i4": "int32", "u4": "uint32", "i8": "int64", "u8": "uint64", "f4": "float32", "f8": "float64",
}


def _dtype_name(dtype):
    """The name of a dtype given as a name, a type code, a Python type or a dtype object."""
    if not isinstance(dtype, (str, type)):
        return dtype.name
    return _DTYPE_NAMES.get(dtype) or getattr(dtype, "__name__", dtype)


def _f32(x):
    """x rounded to the nearest 32-bit float."""
    return struct.unpack("f", struct.pack("f", x))[0]


def _f32_exact(value):
    """An exact number (Fraction or Decimal) rounded once to the nearest 32-bit float."""
    exact = Fraction(value)
    near = _f32(float(exact))
    bits = struct.unpack("I", struct.pack("f", near))[0]
    around = [near] + [struct.unpack("f", struct.pack("I", b))[0] for b in (bits - 1, bits + 1)]
    return min(around, key=lambda y: abs(Fraction(y) - exact))


def _fma(a, b, c):
    """a * b + c rounded once."""
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return a * b + c
    if hasattr(math, "fma"):
        try:
            return math.fma(a, b, c)
        except OverflowError:
            return _INF if (a > 0.0) == (b > 0.0) else -_INF
    return float(Fraction(a) * Fraction(b) + Fraction(c))


_FUSE = platform.machine().lower() in ("arm64", "aarch64")


def _fused(a, b, c):
    """a * b + c where NumPy's arm64 build rounds once (and its other builds twice)."""
    return _fma(a, b, c) if _FUSE else a * b + c


def _fused32(a, b, c):
    """_fused for 32-bit floats."""
    if _FUSE and math.isfinite(a) and math.isfinite(b) and math.isfinite(c):
        return _f32_exact(Fraction(a) * Fraction(b) + Fraction(c))
    return _f32(_f32(a * b) + c)


def _c_float_function(name, stand_in, takes=1):
    """The C library's own 32-bit float function `name`. NumPy calls it, and its answer is
    not always the correctly rounded one (expf is a unit off for about one argument in 170),
    so only the function itself is exact. `stand_in` is used when it cannot be reached."""
    for library in (None, ctypes.util.find_library("m"), "ucrtbase"):
        try:
            function = getattr(ctypes.CDLL(library), name)
        except (OSError, AttributeError, TypeError):
            continue
        function.restype = ctypes.c_float
        function.argtypes = [ctypes.c_float] * takes
        return function
    return stand_in


_log1pf = _c_float_function("log1pf", lambda x: _f32(math.log1p(x)))
_expf = _c_float_function("expf", lambda x: _f32(math.exp(x)))
_logf = _c_float_function("logf", lambda x: _f32(_log(x)))
_powf = _c_float_function("powf", lambda x, y: _f32(_pow(x, y)), 2)


def _log(x):
    """C's log: -inf at zero, nan below."""
    if x > 0.0:
        return math.log(x)
    return -_INF if x == 0.0 else math.nan


def _exp(x):
    """C's exp: inf where Python's raises."""
    try:
        return math.exp(x)
    except OverflowError:
        return _INF


def _expm1(x):
    """C's expm1: inf where Python's raises."""
    try:
        return math.expm1(x)
    except OverflowError:
        return _INF


def _pow(x, y):
    """C's pow for x >= 0: inf where Python's raises."""
    try:
        return math.pow(x, y)
    except (OverflowError, ValueError):
        return _INF


def _div(x, y):
    """C's x / y: inf or nan where Python raises."""
    if y != 0.0:
        return x / y
    if x == 0.0 or math.isnan(x):
        return math.nan
    return math.copysign(_INF, x) * math.copysign(1.0, y)


def _whole(x):
    """x as a Python whole number when it is one, of NumPy's kinds or in an array without a shape; x itself otherwise."""
    if type(x) is not int and hasattr(x, "__index__") and not getattr(x, "shape", ()):
        try:
            return x.__index__()
        except TypeError:
            pass
    return x


def _need(ok, message):
    if not ok:
        raise ValueError(message)


# ---------------------------------------------------------------------------
# SeedSequence: any seed, mixed into as many good bits as a generator needs

_INIT_A, _MULT_A = 0x43B0D7E5, 0x931E8875
_INIT_B, _MULT_B = 0x8B51F9DD, 0x58F38DED
_MIX_L, _MIX_R = 0xCA01F9DD, 0x4973F715


def _int_words(x):
    """A non-negative int as 32-bit words, low word first."""
    if x < 0:
        raise ValueError("expected non-negative integer")
    words = [x & _M32]
    while x > _M32:
        x >>= 32
        words.append(x & _M32)
    return words


def _ints(x):
    """A list or an array of whole numbers as a list of ints."""
    return [int(w) for w in (x.tolist() if hasattr(x, "tolist") else x)]


def _int_words64(x, n):
    """An int (or a sequence of 64-bit words) as n 64-bit words, low word first."""
    if isinstance(x, int):
        return [(x >> 64 * i) & _M64 for i in range(n)]
    return _ints(x)


def _seed_words(seed):
    """A seed (an int or a flat sequence of ints) as 32-bit words."""
    if hasattr(seed, "tolist"):
        seed = seed.tolist()
    if isinstance(seed, int):
        return _int_words(seed)
    if hasattr(type(seed), "__len__") and not isinstance(seed, (str, dict)):
        seed = list(seed)
    else:
        raise TypeError(f"SeedSequence expects int or sequence of ints for entropy not {seed}")
    words = []
    for x in seed:
        if isinstance(x, str):
            x = int(x, 16) if x[:2] in ("0x", "0X") else int(x)
        if isinstance(x, (list, tuple)):
            raise TypeError("SeedSequence does not accept nested sequences.")
        if not isinstance(x, int):
            raise TypeError("seed must be integer")
        words += _int_words(x)
    return words


def _seed_hash(value, const):
    """One hashing step: (hashed value, next constant)."""
    value ^= const
    const = (const * _MULT_A) & _M32
    value = (value * const) & _M32
    return value ^ (value >> 16), const


def _seed_mix(x, y):
    r = (_MIX_L * x - _MIX_R * y) & _M32
    return r ^ (r >> 16)


def _seed_pool(entropy, size):
    """The entropy words stirred into a pool of `size` words."""
    const = _INIT_A
    pool = []
    for i in range(size):
        word, const = _seed_hash(entropy[i] if i < len(entropy) else 0, const)
        pool.append(word)
    for src in range(size):
        for dst in range(size):
            if src != dst:
                word, const = _seed_hash(pool[src], const)
                pool[dst] = _seed_mix(pool[dst], word)
    for src in range(size, len(entropy)):
        for dst in range(size):
            word, const = _seed_hash(entropy[src], const)
            pool[dst] = _seed_mix(pool[dst], word)
    return pool


def _seed_state(pool, n_words):
    """n_words 32-bit words drawn out of a pool."""
    const = _INIT_B
    words = []
    for i in range(n_words):
        word = pool[i % len(pool)] ^ const
        const = (const * _MULT_B) & _M32
        word = (word * const) & _M32
        words.append(word ^ (word >> 16))
    return words


# ---------------------------------------------------------------------------
# the most used draws, natively (party.numpy has them in _front.py; without it all of this is Python)

def _field(at, size, name, of="_mem"):
    """A whole number of a bit generator that lies in its memory."""
    return property(lambda self: int.from_bytes(getattr(self, of)[at:at + size], "little"),
                    lambda self, value: getattr(self, of).__setitem__(slice(at, at + size), int(value).to_bytes(size, "little")), None, name)


def _word_field(at, n):
    """n words of 64 bits of the two other generators."""
    return property(lambda self: list(struct.unpack_from(f"<{n}Q", self._memory, at)), lambda self, words: struct.pack_into(f"<{n}Q", self._memory, at, *words))


class _MemoryList:
    """The 624 words of MT19937 as the list they are to the code below."""

    def __get__(self, owner, cls=None):
        return list(struct.unpack_from("<624I", owner._mem, 32))

    def __set__(self, owner, words):
        struct.pack_into("<624I", owner._mem, 32, *words)


def _with_memory(which, size, name="_mem"):
    """A bit generator's __new__: the object, and its state in memory the native loops work on."""
    def make(cls, *args, **kwargs):
        self = object.__new__(cls)
        mem = bytearray(size)
        mem[0] = which
        setattr(self, name, mem)
        return self
    return make


def _memory(bits):
    """That memory, or None. (Two generators that only _draws.py knows have it under another name than those of _front.py.)"""
    return getattr(bits, "_mem", None) or getattr(bits, "_memory", None)


def _packed_tables():
    """The ziggurats of the float64 normal and exponential, each as the native loops read it."""
    z = _ziggurat()
    return tuple(struct.pack("<256Q256d256d2d", *k, *w, *f, r, 1.0 / r) for (k, w, f), r in ((z.nor, z.nor_r), (z.exp, z.exp_r)))


_PYTHON = {}            # the methods as they are below, where others took their place


def _go_native(method):
    """Puts native methods in the place of the ones below. method(which, class, name, the one before)."""
    for cls, which in ((PCG64, 1), (PCG64DXSM, 2), (MT19937, 3)):
        cls.__new__ = staticmethod(_with_memory(which, 2544 if which == 3 else 56))
        if which < 3:
            cls._has32, cls._kept32 = _field(8, 8, "has32"), _field(16, 8, "kept32")
            cls._state, cls._inc = _field(24, 16, "state"), _field(40, 16, "inc")
        else:
            cls._pos, cls._key = _field(24, 8, "pos"), _MemoryList()
        for i, name in ((13, "next_uint64"), (14, "next_uint32"), (15, "next_double")):
            setattr(cls, name, method(i, cls, name, getattr(cls, name)))
    MT19937._raw = MT19937.next_uint32
    for cls, which in ((SFC64, 4), (Philox, 5)):
        cls.__new__ = staticmethod(_with_memory(which, 56 if which == 4 else 112, "_memory"))
        cls._has32, cls._kept32 = _field(8, 8, "has32", "_memory"), _field(16, 8, "kept32", "_memory")
        cls._mem = None                         # (so that nobody has to look for it in vain)
    SFC64._s = _word_field(24, 4)
    Philox._ctr, Philox._key, Philox._buffer, Philox._pos = _word_field(24, 4), _word_field(56, 2), _word_field(72, 4), _field(104, 8, "pos", "_memory")
    method(0, Generator, "tables", _packed_tables)
    for i, cls, name in ((12, Generator, "random"), (1, Generator, "uniform"), (2, Generator, "standard_normal"), (3, Generator, "normal"),
                         (4, Generator, "standard_exponential"), (5, Generator, "exponential"), (6, Generator, "integers"),
                         (7, RandomState, "random_sample"), (8, RandomState, "uniform"), (9, RandomState, "randint"),
                         (10, RandomState, "standard_normal"), (11, RandomState, "normal")):
        _PYTHON[cls, name] = getattr(cls, name)
        setattr(cls, name, method(i, cls, name, getattr(cls, name)))
    RandomState.random = RandomState.random_sample
    _Legacy.has_gauss = property(lambda self: self._mem[2528], lambda self, value: self._mem.__setitem__(2528, int(value)))
    _Legacy.gauss = property(lambda self: struct.unpack_from("<d", self._mem, 2536)[0], lambda self, value: struct.pack_into("<d", self._mem, 2536, value))


# The methods that _draws.py has in its own form: the method, its number there, what it takes, and their usual values. What each
# has to be is the same as in the method here.
_DOORS = """gamma 2 shape scale=1|beta 3 a b|chisquare 4 df|f 5 dfnum dfden|noncentral_chisquare 6 df nonc|
noncentral_f 7 dfnum dfden nonc|standard_cauchy 8|standard_t 9 df|vonmises 10 mu kappa|pareto 11 a|weibull 12 a|power 13 a|
laplace 14 loc=0 scale=1|gumbel 15 loc=0 scale=1|logistic 16 loc=0 scale=1|lognormal 17 mean=0 sigma=1|rayleigh 18 scale=1|
wald 19 mean scale|triangular 20 left mode right|binomial 40 n p|negative_binomial 41 n p|poisson 42 lam=1|zipf 43 a|geometric 44 p|
hypergeometric 45 ngood nbad nsample|logseries 46 p"""
_OLD_DOORS = "normal 22 loc=0 scale=1|standard_normal 26|exponential 23 scale=1|standard_exponential 27"
# Those that _front.py has too. Its form goes before, and what that does not do comes here. `;` where the size comes; the names after that
# are dtype, method and out.
_FRONT_DOORS = """1 uniform 21 low=0 high=1|2 standard_normal 26 ; dtype out|3 normal 22 loc=0 scale=1|4 standard_exponential 27 ; dtype method out|
5 exponential 23 scale=1|12 random 25 ; dtype out"""
_OLD_FRONT_DOORS = "8 uniform 21 low=0 high=1"
# And these functions, for _draws: parameters that are arrays, or numbers of NumPy's kinds
_CODES = {"even": 25, "uniform": 21, "normal": 22, "exponential": 23, "std_exponential_inv": 24, "std_gamma": 1, "gamma": 2, "beta": 3,
          "chisquare": 4, "f": 5, "noncentral_chisquare": 6, "noncentral_f": 7, "std_cauchy": 8, "std_t": 9, "vonmises": 10, "pareto": 11,
          "weibull": 12, "power": 13, "laplace": 14, "gumbel": 15, "logistic": 16, "lognormal": 17, "rayleigh": 18, "wald": 19,
          "triangular": 20, "binomial": 40, "negative_binomial": 41, "poisson": 42, "zipf": 43, "geometric": 44, "hypergeometric": 45,
          "logseries": 46, "std_normal": 26, "gauss": 26, "std_exponential": 27}


_faster = None          # set by party.numpy: what loads _draws.py. It is called when the first generator is made


def _ready():
    global _faster
    if _faster is not None:
        load, _faster = _faster, None
        load()


class _Native:
    """The functions of _draws.py that are called from here."""


def _go_faster(dll, front, front_method):
    """Puts _draws.py to work. dll: its library, front: that of _front.py, whose loops for uniform, normal and exponential
    numbers it calls; front_method: what puts a method of that one in place."""
    global _native
    obj, num = ctypes.py_object, ctypes.c_int64
    place = lambda name: ctypes.cast(getattr(front, name), ctypes.c_void_p).value
    loops = struct.pack("<13q", *map(place, ("pk_q_words", "pk_q_words32", "pk_q_doubles", "pk_q_normals", "pk_q_exponentials", "pk_q_polar",
                                             "pk_q_pcg_jump", "pk_share", "pyx_helpers", "pyx_make", "pyx_address", "pk_q_bounded", "pk_q_masked"))).ljust(128, b"\0")
    tables = b"".join(t.ljust(6240, b"\0") for t in _packed_tables())
    tables += struct.pack("<126d", *(math.log(math.factorial(k)) for k in range(126)))
    z = _ziggurat()
    for (k, w, f), x in ((z.nor32, (z.nor_r32, z.nor_inv_r32)), (z.exp32, (z.exp_r32, 0.0))):
        tables += struct.pack("<256I256f256f2f", *k, *w, *f, *x)
    ways = lambda name, code, *more: (getattr(_np, name), _np.dtype(name), sys.intern(name), code, *more)
    floats = ways("float64", "d", "f8", float) + ways("float32", "f", "f4", "single")
    dll.pyx_begin.argtypes = [ctypes.c_char_p, ctypes.c_char_p, num, obj, obj]
    dll.pyx_begin(loops, tables, len(tables), _np.ndarray, floats)
    native = _Native()
    for name, takes in (("fill", [obj, obj, num, num, obj, num, obj, obj, obj, num, num, num]), ("mix", [obj, obj, num, num, num, num, num]),
                        ("pick", [obj, obj, num, num, num]), ("deal", [obj, obj, num, obj, num, obj, num, obj, num, num]),
                        ("share", [obj, obj, num, obj, num, obj, num]), ("urns", [obj, obj, num, obj, num, num, num]),
                        ("count", [obj, obj, num, obj, num, num, num, obj]), ("words", [obj, obj, num, num]), ("fill32", [obj, obj, num, num, obj, num])):
        fn = getattr(dll, "pyx_" + name)
        fn.argtypes, fn.restype = takes, None
        setattr(native, name, fn)
    method = dll.pyx_method
    method.argtypes, method.restype = [num, obj, obj, obj, obj, ctypes.c_char_p, ctypes.c_char_p], obj
    number = iter(range(96))

    def door(cls, name, code, takes, old, other=0, extra=()):
        """Puts the method `name` of a class behind a door of _draws.py."""
        names = tuple(sys.intern(t.split("=")[0]) for t in takes) + (("size",) if not other else ()) + extra
        needed = sum("=" not in t for t in takes)
        usual = [float(t.split("=")[1]) if "=" in t else 0.0 for t in takes[:3]]
        fits = [_FITS.get((name, t, old)) or _FITS.get(t) or 0 for t in names[:len(takes)][:3]]
        whole = 1 if code == 40 else 7 if code == 45 else 0
        about = struct.pack("<4q3d3q6q", code, len(takes), len(names), needed, *(usual + [0.0] * 3)[:3], *(fits + [0] * 3)[:3], old, whole, other,
                            *(names.index(t) if t in extra else 0 for t in ("dtype", "method", "out")))
        python = _PYTHON.get((cls, name)) or getattr(cls, name)
        signature = ", ".join(["$self", *(t.replace("=0", "=0.0").replace("=1", "=1.0") for t in takes), *(f"{t}=None" for t in names[len(takes):])])
        made = method(next(number), cls, name, python, names, about, f"{name}({signature})\n--\n\n{python.__doc__}".encode())
        setattr(cls, name, made)
        return made

    for cls, old, doors in ((Generator, 0, _DOORS), (RandomState, 1, "standard_gamma 1 shape|" + _DOORS + "|" + _OLD_DOORS)):
        for line in doors.replace("\n", "").split("|"):
            name, code, *takes = line.split()
            door(cls, name, int(code), takes, old)
        for other, name, *names in ((1, "permutation", "x", "axis"), (2, "shuffle", "x", "axis"), (3, "choice", "a", "size", "replace", "p", "axis", "shuffle"),
                             (4, "permuted", "x", "axis", "out"), (5, "multinomial", "n", "pvals", "size"), (6, "dirichlet", "alpha", "size")):
            if old and name == "permuted":
                continue
            door(cls, name, 0, [], old, other, tuple(map(sys.intern, names if not old else [t for t in names if t not in ("axis", "shuffle")])))
    door(Generator, "standard_gamma", 1, ["shape"], 0, 0, ("dtype", "out"))
    for cls, old, doors in ((Generator, 0, _FRONT_DOORS), (RandomState, 1, _OLD_FRONT_DOORS)):
        for line in doors.replace("\n", "").split("|"):
            line, _, extra = line.partition(";")
            which, name, code, *takes = line.split()
            setattr(cls, name, front_method(int(which), cls, name, door(cls, name, int(code), takes, old, 0, tuple(map(sys.intern, extra.split())))))
    _native = native
    for name, code in (("float32", 25), ("std_normal_f", 26), ("std_exponential_f", 27), ("std_exponential_inv_f", 24), ("std_gamma_f", 1)):
        _NUMBERS[globals()["_" + name]] = code, 2
    for name, code in _CODES.items():
        for old in (0, 1):
            fn = globals().get(("_legacy_" if old else "_") + name)
            if fn is not None:
                _NUMBERS[fn] = code, old


# What the parameters of those have to be, by their names; a method where one has to be something else goes by its own.
_FITS = {"shape": 1, "scale": 1, "sigma": 1, "kappa": 1, "nonc": 1, "ngood": 1, "nbad": 1, "nsample": 1, "n": 1, "a": 2, "b": 2, "df": 2,
         "dfnum": 2, "dfden": 2, "p": 3, "lam": 7, ("weibull", "a", 0): 1, ("weibull", "a", 1): 1, ("wald", "mean", 0): 2, ("wald", "mean", 1): 2,
         ("wald", "scale", 0): 2, ("wald", "scale", 1): 2, ("zipf", "a", 0): 6, ("zipf", "a", 1): 6, ("negative_binomial", "n", 0): 2,
         ("negative_binomial", "n", 1): 2, ("negative_binomial", "p", 0): 4, ("negative_binomial", "p", 1): 4, ("geometric", "p", 0): 4,
         ("geometric", "p", 1): 4, ("logseries", "p", 0): 5, ("logseries", "p", 1): 5, ("hypergeometric", "nsample", 1): 8}


class ISeedSequence(abc.ABC):
    """What a bit generator can be seeded with: something that gives as many words as it asks for."""

    @abc.abstractmethod
    def generate_state(self, n_words, dtype="uint32"):
        """n_words whole numbers of 32 or 64 bits."""


class ISpawnableSeedSequence(ISeedSequence):
    """One that others can be made from."""

    @abc.abstractmethod
    def spawn(self, n_children):
        """n_children others."""


def _seed_words_of(seed_seq, n_words, bits=32):
    """Words out of anything a bit generator is seeded with, as a plain list."""
    if hasattr(seed_seq, "_words"):
        return seed_seq._words(n_words, bits)
    return _ints(seed_seq.generate_state(n_words, _np.dtype(f"uint{bits}") if _np else f"uint{bits}"))


class SeedlessSeedSequence(ISpawnableSeedSequence):
    """For bit generators that have their state from elsewhere."""

    def generate_state(self, n_words, dtype="uint32"):
        raise NotImplementedError("seedless SeedSequences cannot generate state")

    def spawn(self, n_children):
        """Itself, so many times."""
        _need(n_children >= 0, "n_children must be non-negative")
        return [self] * n_children


class SeedSequence(ISpawnableSeedSequence):
    """NumPy's SeedSequence: mixes a seed of any size into the state a bit generator starts from."""

    def __init__(self, entropy=None, *, spawn_key=(), pool_size=4, n_children_spawned=0):
        if pool_size < 4:
            raise ValueError("The size of the entropy pool should be at least 4")
        if entropy is None:
            entropy = randbits(pool_size * 32)
        self.entropy = entropy
        self.spawn_key = tuple(spawn_key)
        self.pool_size = pool_size
        self.n_children_spawned = n_children_spawned
        run, spawned = _seed_words(entropy), _seed_words(self.spawn_key)
        if spawned and len(run) < pool_size:
            run += [0] * (pool_size - len(run))
        self.pool = _seed_pool(run + spawned, pool_size)

    def __repr__(self):
        lines = [f"    entropy={self.entropy!r},"]
        if self.spawn_key:
            lines.append(f"    spawn_key={self.spawn_key!r},")
        if self.pool_size != 4:
            lines.append(f"    pool_size={self.pool_size!r},")
        if self.n_children_spawned != 0:
            lines.append(f"    n_children_spawned={self.n_children_spawned!r},")
        return "\n".join([f"{type(self).__name__}(", *lines, ")"])

    @property
    def state(self):
        return {"entropy": self.entropy, "spawn_key": self.spawn_key, "pool_size": self.pool_size,
                "n_children_spawned": self.n_children_spawned}

    def _words(self, n_words, bits=32):
        """n_words numbers of 32 or 64 bits as a plain list."""
        if bits == 32:
            return _seed_state(self.pool, n_words)
        w = _seed_state(self.pool, 2 * n_words)
        return [w[i] | w[i + 1] << 32 for i in range(0, len(w), 2)]

    def generate_state(self, n_words, dtype="uint32"):
        name = _dtype_name(dtype)
        if name not in ("uint32", "uint64"):
            raise ValueError("only support uint32 or uint64")
        return _out(self._words(n_words, int(name[4:])), (n_words,), name)

    def spawn(self, n_children):
        """n_children new SeedSequences, independent of this one and of each other."""
        _need(n_children >= 0, "n_children must be non-negative")
        first = self.n_children_spawned
        self.n_children_spawned += n_children
        return [type(self)(self.entropy, spawn_key=self.spawn_key + (i,), pool_size=self.pool_size)
                for i in range(first, first + n_children)]


# ---------------------------------------------------------------------------
# bit generators

_Interface = namedtuple("interface", "state_address state next_uint64 next_uint32 next_double bit_generator")


class BitGenerator:
    """What every bit generator shares: its seed, and the 32-bit half kept back from a 64-bit draw."""

    def __init__(self, seed=None):
        if type(self) is BitGenerator:
            raise NotImplementedError("BitGenerator is a base class and cannot be instantized")
        self.lock = threading.RLock()
        self.seed_seq = seed if isinstance(seed, ISeedSequence) else SeedSequence(seed)
        self._has32 = 0
        self._kept32 = 0

    def next_uint32(self):
        """32 bits: the low half of a new 64-bit draw, then its high half."""
        if self._has32:
            self._has32 = 0
            return self._kept32
        word = self.next_uint64()
        self._has32 = 1
        self._kept32 = word >> 32
        return word & _M32

    def next_double(self):
        """A float in [0, 1) from the top 53 bits of a draw."""
        return (self.next_uint64() >> 11) / 9007199254740992.0

    def random_raw(self, size=None, output=True):
        """The generator's own output words, before anything is made of them."""
        shape = _shape(size)
        _ready()
        if _native is not None and _count(shape) > 8:
            bits = 32 if isinstance(self, MT19937) else 64
            out = _np.empty(shape, f"uint{bits}")
            _native.words(_memory(self), out, out.size, bits)
            return out.astype("uint64") if output else None
        if not output:
            for _ in range(_count(shape)):
                self._raw()
            return None
        return _out([self._raw() for _ in range(_count(shape))], shape, "uint64")

    def _raw(self):
        return self.next_uint64()

    def _benchmark(self, cnt, method="uint64"):
        """Draws so many numbers and throws them away."""
        _need(method in ("uint64", "double"), "Unknown method")
        draw = self.next_uint64 if method == "uint64" else self.next_double
        for _ in range(cnt):
            draw()

    @property
    def ctypes(self):
        """The draws of one number each, as functions for ctypes that take the address of the state."""
        if not hasattr(self, "_for_ctypes"):
            draw = lambda kind, name: ctypes.CFUNCTYPE(kind, ctypes.c_void_p)(lambda _: getattr(self, name)())
            at = ctypes.addressof(ctypes.c_char.from_buffer(_memory(self))) if _memory(self) else id(self)
            self._for_ctypes = _Interface(at, ctypes.c_void_p(at), draw(ctypes.c_uint64, "next_uint64"), draw(ctypes.c_uint32, "next_uint32"),
                                          draw(ctypes.c_double, "next_double"), ctypes.c_void_p(at))
        return self._for_ctypes

    def spawn(self, n_children):
        """n_children new generators of this kind, independent of this one and of each other."""
        if not hasattr(self.seed_seq, "spawn"):
            raise TypeError("The underlying SeedSequence does not implement spawning.")
        return [type(self)(seed) for seed in self.seed_seq.spawn(n_children)]

    def __getstate__(self):
        return self.state, self.seed_seq

    def __setstate__(self, kept):
        self._has32 = self._kept32 = 0
        self.state, self.seed_seq = kept if isinstance(kept, tuple) else (kept, None)
        self.lock = threading.RLock()

    def __reduce__(self):
        return _new_generator, (type(self),), self.__getstate__()

    def _jumped(self, steps):
        new = _new_generator(type(self))
        new.__setstate__(self.__getstate__())
        new.advance(steps)
        return new

    def _checked(self, value):
        """A state that was given, when it is one for this kind of generator."""
        if not isinstance(value, dict):
            raise TypeError("state must be a dict")
        name = type(self).__name__ if type(self).__name__ in _KINDS else next(k.__name__ for k in type(self).__mro__ if k.__name__ in _KINDS)
        _need(value.get("bit_generator") == name, f"state must be for a {name} RNG")
        return value


_KINDS = ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")


def _new_generator(cls):
    """One without a state yet."""
    return cls.__new__(cls)


_PCG_MULT = 0x2360ED051FC65DA44385DF649FCCF645
_PCG_CHEAP_MULT = 0xDA942042E4DD58B5


def _pcg64_seed(initstate, initseq):
    """PCG's 128-bit (state, increment) from the two 128-bit seed numbers."""
    inc = ((initseq << 1) | 1) & _M128
    return _pcg64_step((inc + initstate) & _M128, inc), inc


def _pcg64_step(state, inc):
    return (state * _PCG_MULT + inc) & _M128


def _pcg64_next(state, inc):
    """One PCG64 draw: (new state, 64 bits). The output comes from the state after the step."""
    state = (state * _PCG_MULT + inc) & _M128
    return state, _pcg64_output(state)


def _pcg64_output(state):
    """XSL-RR: fold the 128 bits to 64 and rotate by the top six."""
    word = (state >> 64) ^ (state & _M64)
    rot = state >> 122
    return (word >> rot | word << (64 - rot)) & _M64


def _pcg64dxsm_next(state, inc):
    """One PCG64DXSM draw: (new state, 64 bits). The output comes from the state before the step."""
    hi, lo = state >> 64, (state & _M64) | 1
    hi ^= hi >> 32
    hi = (hi * _PCG_CHEAP_MULT) & _M64
    hi ^= hi >> 48
    return (state * _PCG_CHEAP_MULT + inc) & _M128, (hi * lo) & _M64


def _lcg_advance(state, inc, mult, delta):
    """A 128-bit linear congruential state moved `delta` steps at once."""
    acc_mult, acc_plus = 1, 0
    delta &= _M128
    while delta:
        if delta & 1:
            acc_mult = (acc_mult * mult) & _M128
            acc_plus = (acc_plus * mult + inc) & _M128
        inc = ((mult + 1) * inc) & _M128
        mult = (mult * mult) & _M128
        delta >>= 1
    return (acc_mult * state + acc_plus) & _M128


class PCG64(BitGenerator):
    """PCG XSL RR 128/64, the generator behind default_rng()."""

    _name = "PCG64"
    _mult = _PCG_MULT

    def __init__(self, seed=None):
        super().__init__(seed)
        w = _seed_words_of(self.seed_seq, 4, 64)
        self._state, self._inc = _pcg64_seed(w[0] << 64 | w[1], w[2] << 64 | w[3])

    def next_uint64(self):
        self._state, word = _pcg64_next(self._state, self._inc)
        return word

    def advance(self, delta):
        """Move the stream `delta` draws on, as if they had been made."""
        self._state = _lcg_advance(self._state, self._inc, self._mult, delta)
        self._has32 = self._kept32 = 0
        return self

    def jumped(self, jumps=1):
        """A new generator whose stream is as far on as if 2**128 times the golden ratio (less 1) draws had been made."""
        return self._jumped(0x9E3779B97F4A7C15F39CC0605CEDC835 * int(jumps))

    @property
    def state(self):
        return {"bit_generator": self._name, "state": {"state": self._state, "inc": self._inc},
                "has_uint32": self._has32, "uinteger": self._kept32}

    @state.setter
    def state(self, value):
        value = self._checked(value)
        self._state, self._inc = int(value["state"]["state"]), int(value["state"]["inc"])
        self._has32, self._kept32 = int(value["has_uint32"]), int(value["uinteger"])


class PCG64DXSM(PCG64):
    """PCG64 with the cheap multiplier and the DXSM output function."""

    _name = "PCG64DXSM"
    _mult = _PCG_CHEAP_MULT

    def next_uint64(self):
        self._state, word = _pcg64dxsm_next(self._state, self._inc)
        return word


def _sfc64_next(s):
    """One SFC64 draw from its four words, moved on in place."""
    out = (s[0] + s[1] + s[3]) & _M64
    s[3] = (s[3] + 1) & _M64
    s[0] = s[1] ^ (s[1] >> 11)
    s[1] = (s[2] + (s[2] << 3)) & _M64
    s[2] = (((s[2] << 24) | (s[2] >> 40)) + out) & _M64
    return out


class SFC64(BitGenerator):
    """Chris Doty-Humphrey's Small Fast Chaotic generator."""

    def __init__(self, seed=None):
        super().__init__(seed)
        s = _seed_words_of(self.seed_seq, 3, 64) + [1]
        for _ in range(12):
            _sfc64_next(s)
        self._s = s

    def next_uint64(self):
        s = self._s
        word = _sfc64_next(s)
        self._s = s
        return word

    @property
    def state(self):
        return {"bit_generator": "SFC64", "state": {"state": _words(self._s, "uint64")},
                "has_uint32": self._has32, "uinteger": self._kept32}

    @state.setter
    def state(self, value):
        value = self._checked(value)
        self._s = _ints(value["state"]["state"])
        self._has32, self._kept32 = int(value["has_uint32"]), int(value["uinteger"])


_PHILOX_M0, _PHILOX_M1 = 0xD2E7470EE14C6C93, 0xCA5A826395121157
_PHILOX_W0, _PHILOX_W1 = 0x9E3779B97F4A7C15, 0xBB67AE8584CAA73B


def _philox_block(ctr, key):
    """Philox 4x64 with 10 rounds: four 64-bit words from a 256-bit counter and a 128-bit key."""
    c0, c1, c2, c3 = ctr
    k0, k1 = key
    for _ in range(10):
        p0, p1 = _PHILOX_M0 * c0, _PHILOX_M1 * c2
        c0, c1, c2, c3 = (p1 >> 64) ^ c1 ^ k0, p1 & _M64, (p0 >> 64) ^ c3 ^ k1, p0 & _M64
        k0, k1 = (k0 + _PHILOX_W0) & _M64, (k1 + _PHILOX_W1) & _M64
    return [c0, c1, c2, c3]


class Philox(BitGenerator):
    """The counter-based Philox 4x64-10: each block of four draws is a hash of a counter."""

    def __init__(self, seed=None, counter=None, key=None):
        super().__init__(seed)
        _need(seed is None or key is None, "seed and key cannot be both used")
        self._key = _seed_words_of(self.seed_seq, 2, 64) if key is None else self._given(key, 2, "key")
        self._ctr = self._given(0 if counter is None else counter, 4, "counter")
        self._buffer, self._pos = [0, 0, 0, 0], 4

    def _given(self, x, n, name):
        x = _whole(x)
        if isinstance(x, int):
            _need(0 <= x < 1 << 64 * n, f"{name} must be positive and less than 2**{64 * n}.")
        else:
            _need(len(x) == n, f"{name} must have {n} elements when using array form")
        return _int_words64(x, n)

    def advance(self, delta):
        """Move the stream `delta` blocks of four draws on."""
        count = (sum(w << 64 * i for i, w in enumerate(self._ctr)) + int(delta)) & ((1 << 256) - 1)
        self._ctr = _int_words64(count, 4)
        self._buffer, self._pos = [0, 0, 0, 0], 4
        self._has32 = self._kept32 = 0
        return self

    def jumped(self, jumps=1):
        """A new generator whose stream is 2**128 blocks further on, so many times."""
        return self._jumped(int(jumps) << 128)

    def next_uint64(self):
        if self._pos == 4:
            count = (sum(w << 64 * i for i, w in enumerate(self._ctr)) + 1) & ((1 << 256) - 1)
            self._ctr = _int_words64(count, 4)
            self._buffer, self._pos = _philox_block(self._ctr, self._key), 0
        self._pos += 1
        return self._buffer[self._pos - 1]

    @property
    def state(self):
        return {"bit_generator": "Philox", "state": {"counter": _words(self._ctr, "uint64"), "key": _words(self._key, "uint64")},
                "buffer": _words(self._buffer, "uint64"), "buffer_pos": self._pos,
                "has_uint32": self._has32, "uinteger": self._kept32}

    @state.setter
    def state(self, value):
        value = self._checked(value)
        _need(1 <= int(value["buffer_pos"]) <= 4, "buffer_pos must be between 1 and 4")
        self._ctr, self._key = _ints(value["state"]["counter"]), _ints(value["state"]["key"])
        self._buffer, self._pos = _ints(value["buffer"]), int(value["buffer_pos"])
        self._has32, self._kept32 = int(value["has_uint32"]), int(value["uinteger"])


_MT_N, _MT_M = 624, 397


def _mt_init(seed):
    """The Mersenne Twister's 624 words from one 32-bit seed (init_genrand)."""
    key = [seed & _M32]
    for i in range(1, _MT_N):
        key.append((1812433253 * (key[-1] ^ (key[-1] >> 30)) + i) & _M32)
    return key


def _mt_init_by_array(words):
    """The 624 words from a sequence of 32-bit seeds (init_by_array)."""
    key = _mt_init(19650218)
    i, j = 1, 0
    for _ in range(max(_MT_N, len(words))):
        key[i] = ((key[i] ^ ((key[i - 1] ^ (key[i - 1] >> 30)) * 1664525)) + words[j] + j) & _M32
        i, j = i + 1, (j + 1) % len(words)
        if i == _MT_N:
            key[0], i = key[_MT_N - 1], 1
    for _ in range(_MT_N - 1):
        key[i] = ((key[i] ^ ((key[i - 1] ^ (key[i - 1] >> 30)) * 1566083941)) - i) & _M32
        i += 1
        if i == _MT_N:
            key[0], i = key[_MT_N - 1], 1
    key[0] = 0x80000000
    return key


def _mt_refill(key):
    """Turn the 624 words into the next 624, in place."""
    for i in range(_MT_N):
        y = (key[i] & 0x80000000) | (key[(i + 1) % _MT_N] & 0x7FFFFFFF)
        key[i] = key[(i + _MT_M) % _MT_N] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)


def _mt_temper(y):
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    return y ^ (y >> 18)


class MT19937(BitGenerator):
    """The Mersenne Twister, the generator behind the legacy RandomState."""

    def __init__(self, seed=None):
        super().__init__(seed)
        self._seed_from_sequence(self.seed_seq)

    def _seed_from_sequence(self, seed_seq):
        # NumPy leaves the position at the last word, so the first draw is word 623 of the seed state.
        key = _seed_words_of(seed_seq, _MT_N)
        key[0] = 0x80000000
        self._key = key
        self._pos = _MT_N - 1

    def _legacy_seeding(self, seed):
        """Seed as np.random.seed does: an int through init_genrand, a sequence through init_by_array."""
        if seed is None:
            self._seed_from_sequence(SeedSequence())
            return
        if hasattr(seed, "tolist"):
            seed = seed.tolist()
        _need(not isinstance(seed, type), "a class is not a seed")
        if isinstance(seed, (range, bytearray)):
            seed = list(seed)
        if isinstance(seed, (list, tuple)):
            words, shape = _flat(seed)
            _need(words, "Seed must be non-empty")
            _need(len(shape) == 1, "Seed array must be 1-d")
            if any(isinstance(w, float) for w in words):
                raise TypeError("Cannot cast a float seed to dtype('int64') according to the rule 'safe'")
            _need(all(0 <= w <= _M32 for w in words), "Seed must be between 0 and 2**32 - 1")
            self._key = _mt_init_by_array([int(w) for w in words])
        else:
            if not hasattr(seed, "__index__"):
                raise TypeError(f"Cannot cast scalar from {_np.asarray(seed).dtype if _np else type(seed)!r} to dtype('int64') according to the rule 'safe'")
            _need(0 <= seed <= _M32, "Seed must be between 0 and 2**32 - 1")
            self._key = _mt_init(int(seed))
        self._pos = _MT_N

    def next_uint32(self):
        if self._pos == _MT_N:
            _mt_refill(self._key)
            self._pos = 0
        self._pos += 1
        return _mt_temper(self._key[self._pos - 1])

    _raw = next_uint32

    def jumped(self, jumps=1):
        """A new generator whose stream is 2**128 draws further on, so many times."""
        from . import _rngjump
        new = _new_generator(type(self))
        new.__setstate__(self.__getstate__())
        for _ in range(jumps):
            new._key, new._pos = _rngjump.moved(new._key, new._pos)
        return new

    def next_uint64(self):
        """Two 32-bit draws, the first one on top."""
        high = self.next_uint32()
        return high << 32 | self.next_uint32()

    def next_double(self):
        """53 bits out of two draws: 27 from the first, 26 from the second."""
        a = self.next_uint32() >> 5
        return (a * 67108864.0 + (self.next_uint32() >> 6)) / 9007199254740992.0

    @property
    def state(self):
        return {"bit_generator": "MT19937", "state": {"key": _words(self._key, "uint32"), "pos": self._pos}}

    @state.setter
    def state(self, value):
        if isinstance(value, tuple):        # the legacy form: ('MT19937', key, pos)
            _need(value[0] == "MT19937" and len(value) in (3, 5), "state is not a legacy MT19937 state")
            value = {"bit_generator": "MT19937", "state": {"key": value[1], "pos": value[2]}}
        value = self._checked(value)
        _need(0 <= int(value["state"]["pos"]) <= _MT_N, "state position must be between 0 and 624")
        key = _ints(value["state"]["key"])
        if len(key) < _MT_N:
            raise IndexError("list index out of range")
        self._key = key[:_MT_N]
        self._pos = int(value["state"]["pos"])


# ---------------------------------------------------------------------------
# the ziggurat tables
#
# A ziggurat covers the right half of a density f with 256 layers of the same
# area v: a base strip that carries the tail beyond r, and 255 rectangles
# stacked on it whose right edges x_255 = r > x_254 > ... > x_1 lie on the
# curve, f(x_i) = f(x_i+1) + v / x_i+1. r is the one value for which the last
# rectangle ends exactly at f(0) = 1. From the edges come three tables for a
# draw of `bits` random bits: w[i] = x_i / 2**bits scales the bits to a value,
# k[i] = 2**bits * x_i-1 / x_i is the largest draw that is surely under the
# curve, f[i] = f(x_i). Entry 0 is the base strip.
#
# NumPy's twelve tables are those numbers, each rounded in its own way. Which
# way was found by comparing what is computed here with NumPy, entry by entry;
# tests/numpy/rng.py confirms every entry again through NumPy's output alone.
#
#   exponential, float64: the exact construction, worked out here to 50
#       digits. w and f are rounded to the nearest float, k is the 52-bit
#       value (rounded down) times two.
#   exponential, float32: the same exact numbers, but w and f went through 9
#       significant decimal digits on their way to 32-bit floats, which moves
#       four entries (w[226], f[128], f[154], f[171]) by one unit in the last
#       place. k is rounded to nearest.
#   normal, float64: not the exact construction. r is the exact root rounded
#       to a float, but NumPy's table is what float arithmetic gives when it
#       walks down from there with a strip area four units in the last place
#       under the true one, every operation correctly rounded, k rounded half
#       to even. One entry does not follow even that: the exp() that made
#       f[38] returned one unit above the correctly rounded value, and layers
#       37 to 1, which are built on it, carry that on.
#   normal, float32: the float64 walk's numbers rounded to 32-bit floats, k
#       rounded to nearest.

_LAYERS = 256
_NOR_AREA_ULPS = -4     # NumPy's strip area for the normal, in units in the last place from the true one
_NOR_QUIRK = 38         # the layer whose f is one unit above exp()'s correct rounding

_zig = None


def _d_exp(x):
    """exp for a float or a Decimal, each in its own arithmetic."""
    return x.exp() if isinstance(x, Decimal) else math.exp(x)


def _d_log(x):
    return x.ln() if isinstance(x, Decimal) else math.log(x)


def _d_sqrt(x):
    return x.sqrt() if isinstance(x, Decimal) else math.sqrt(x)


def _edges(f, f_inverse, tail, low, high):
    """(r, v, [x_1 .. x_255]) of the exact ziggurat under f, as Decimals good to 45 digits.
    tail(r) is the area under f beyond r; the root r is looked for between the floats low
    and high. f, f_inverse and tail must take floats and Decimals alike."""
    def walk(r):
        v = r * f(r) + tail(r)
        xs = [r]
        for _ in range(_LAYERS - 2):
            top = v / xs[-1] + f(xs[-1])
            if top >= 1:
                raise ArithmeticError("the layers pass f(0) before the last one")
            xs.append(f_inverse(top))
        return v, xs

    def gap(r):
        """How far the top of the last rectangle lands above f(0) = 1."""
        v, xs = walk(r)
        return v / xs[-1] + f(xs[-1]) - 1

    def too_small(r):
        try:
            return gap(r) > 0
        except ArithmeticError:
            return True

    for _ in range(36):                 # bisection in floats brackets the root
        mid = (low + high) / 2
        low, high = (mid, high) if too_small(mid) else (low, mid)
    low, high = Decimal(low), Decimal(high)
    ga, gb = gap(low), gap(high)
    while abs(gb) > Decimal(10) ** -45:  # the secant method finishes it in a few steps
        low, ga, high = high, gb, high - gb * (high - low) / (gb - ga)
        gb = gap(high)
    v, xs = walk(high)
    return high, v, xs[::-1]


def _normal_tail(r):
    """The area under exp(-x*x/2) beyond r, by Laplace's continued fraction."""
    t = 0
    for n in range(400, 0, -1):
        t = n / (r + t)
    return _d_exp(-r * r / 2) / (r + t)


def _exp_tables():
    """The exponential ziggurat: (k, w, f) for 53-bit draws, (k, w, f) for 23-bit draws, r."""
    with localcontext() as ctx:
        ctx.prec = 50
        r, v, xs = _edges(lambda x: _d_exp(-x), lambda y: -_d_log(y), lambda r: _d_exp(-r), 7.0, 9.0)
        heights = [(-x).exp() for x in xs]
        ratios = [r * heights[-1] / v, Decimal(0)] + [a / b for a, b in zip(xs, xs[1:])]
        widths = [v / heights[-1]] + xs
        heights = [Decimal(1)] + heights
        k64 = [2 * int(q * 2 ** 52) for q in ratios]
        w64 = [float(x / 2 ** 53) for x in widths]
        f64 = [float(y) for y in heights]
        k32 = [int((q * 2 ** 23).to_integral_value()) for q in ratios]
        ctx.prec = 9                    # unary plus rounds to the context's 9 digits
        w32 = [_f32_exact(+(x / 2 ** 23)) for x in widths]
        f32 = [_f32_exact(+y) for y in heights]
    return (k64, w64, f64), (k32, w32, f32), float(r)


def _nor_tables():
    """The normal ziggurat: (k, w, f) for 52-bit draws, (k, w, f) for 23-bit draws, r."""
    with localcontext() as ctx:
        ctx.prec = 50
        r, v, _ = _edges(lambda x: _d_exp(-x * x / 2), lambda y: _d_sqrt(-2 * _d_log(y)), _normal_tail, 3.0, 5.0)
        r, v = float(r), float(v)
        for _ in range(-_NOR_AREA_ULPS):
            v = math.nextafter(v, 0.0)

        def exp(x):                     # 50 digits are plenty for these to round correctly to a float
            return float(Decimal(x).exp())

        def log(x):
            return float(Decimal(x).ln())

        x = [0.0] * _LAYERS
        f = [1.0] * _LAYERS
        x[255], f[255] = r, exp(-0.5 * r * r)
        for i in range(254, 0, -1):
            x[i] = math.sqrt(-2.0 * log(v / x[i + 1] + f[i + 1]))
            f[i] = exp(-0.5 * x[i] * x[i])
            if i == _NOR_QUIRK:
                f[i] = math.nextafter(f[i], 1.0)
    x[0] = v / f[255]
    ratios = [r * f[255] / v, 0.0] + [a / b for a, b in zip(x[1:], x[2:])]
    k64 = [round(q * 2.0 ** 52) for q in ratios]
    w64 = [e / 2.0 ** 52 for e in x]
    k32 = [round(q * 2.0 ** 23) for q in ratios]
    w32 = [_f32(e / 2.0 ** 23) for e in x]
    return (k64, w64, f), (k32, w32, [_f32(y) for y in f]), r


class _Ziggurat:
    """The twelve tables and the tail constants, computed once on first use."""

    def __init__(self):
        self.exp, self.exp32, self.exp_r = _exp_tables()
        self.nor, self.nor32, self.nor_r = _nor_tables()
        self.nor_inv_r = 1.0 / self.nor_r
        self.exp_r32, self.nor_r32, self.nor_inv_r32 = _f32(self.exp_r), _f32(self.nor_r), _f32(self.nor_inv_r)


def _ziggurat():
    global _zig
    if _zig is None:
        try:
            from ._rngtables import TABLES      # worked out beforehand
        except ImportError:                     # (this file by itself)
            _zig = _Ziggurat()
            return _zig
        z = _Ziggurat.__new__(_Ziggurat)
        flat = struct.unpack("<" + "256Q512d" * 4 + "3d", base64.b85decode(TABLES))
        z.exp, z.exp32, z.nor, z.nor32 = ((list(flat[i:i + 256]), list(flat[i + 256:i + 512]), list(flat[i + 512:i + 768])) for i in range(0, 3072, 768))
        z.exp_r, z.nor_r, z.nor_inv_r = flat[3072:]
        z.exp_r32, z.nor_r32, z.nor_inv_r32 = _f32(z.exp_r), _f32(z.nor_r), _f32(z.nor_inv_r)
        _zig = z
    return _zig


_np = None                              # set by party.numpy: its arrays, for drawing many numbers at once


# ---------------------------------------------------------------------------
# whole numbers in a range

_INT_TYPES = {      # name: (lowest, highest, bits drawn)
    "bool": (0, 1, 1),
    "int8": (-0x80, 0x7F, 8), "uint8": (0, 0xFF, 8),
    "int16": (-0x8000, 0x7FFF, 16), "uint16": (0, 0xFFFF, 16),
    "int32": (-0x80000000, 0x7FFFFFFF, 32), "uint32": (0, _M32, 32),
    "int64": (-0x8000000000000000, 0x7FFFFFFFFFFFFFFF, 64), "uint64": (0, _M64, 64),
}


def _lemire(draw, rng, bits):
    """A number in [0, rng] from `bits`-bit draws: Lemire's multiply, rejecting the biased few."""
    span = rng + 1
    low = (1 << bits) - 1
    m = draw() * span
    if m & low < span:
        threshold = (low - rng) % span
        while m & low < threshold:
            m = draw() * span
    return m >> bits


def _masked(draw, rng):
    """A number in [0, rng]: keep the bits that can matter, draw again when above."""
    mask = (1 << rng.bit_length()) - 1
    while True:
        value = draw() & mask
        if value <= rng:
            return value


def _pieces(bg, bits):
    """A draw of `bits` bits that uses up one 32-bit draw piece by piece, low bits first."""
    left = value = 0

    def draw():
        nonlocal left, value
        if left:
            value >>= bits
            left -= 1
        else:
            value = bg.next_uint32()
            left = 32 // bits - 1
        return value & ((1 << bits) - 1)

    return draw


def _bounded64(bg, rng, masked=False):
    """A number in [0, rng] for rng up to 64 bits; 32-bit draws when they are enough."""
    if rng == 0:
        return 0
    if rng <= _M32:
        if rng == _M32:
            return bg.next_uint32()
        return _masked(bg.next_uint32, rng) if masked else _lemire(bg.next_uint32, rng, 32)
    if rng == _M64:
        return bg.next_uint64()
    return _masked(bg.next_uint64, rng) if masked else _lemire(bg.next_uint64, rng, 64)


def _bounded(bg, bits, masked):
    """draw(rng) -> a number in [0, rng], the way NumPy fills an array of `bits`-bit integers."""
    if bits == 64:
        return lambda rng: _bounded64(bg, rng, masked)
    word = bg.next_uint32 if bits == 32 else _pieces(bg, bits)
    full = (1 << bits) - 1

    def draw(rng):
        if rng == 0:
            return 0
        if rng == full:
            return word()
        return _masked(word, rng) if masked else _lemire(word, rng, bits)

    return draw


def _integers(bg, low, high, size, dtype, closed, masked, alone=False):
    """Whole numbers from low to high (high included when `closed`), as NumPy draws them for `dtype`."""
    name = _dtype_name(dtype)
    if not getattr(dtype, "isnative", True) or isinstance(dtype, str) and dtype[:1] == ">":
        text = ("Providing a dtype with a non-native byteorder is not supported. If you require platform-independent byteorder, call "
                "byteswap when required.")
        if not masked:
            raise ValueError(text)
        warnings.warn(text + "\nIn future version, providing byteorder will raise a ValueError", FutureWarning, stacklevel=3)
        dtype = _np.dtype(dtype).newbyteorder("=")
        name = dtype.name
    if name not in _INT_TYPES:
        raise TypeError(f"Unsupported dtype {_np.dtype(dtype) if _np else name!r} for {'randint' if masked else 'integers'}")
    lowest, highest, bits = _INT_TYPES[name]
    if size is not None and _count(_shape(size)) == 0:      # NumPy answers this before it looks at the bounds
        return _out([], _shape(size), name)
    shape, rows = _args(size, low, high)
    pairs = [(int(low), int(high))] if rows is None else [(int(a), int(b)) for a, b in rows]
    step = 0 if closed else 1
    for a, b in pairs:
        _need(a >= lowest, f"low is out of bounds for {name}")
        _need(b - step <= highest, f"high is out of bounds for {name}")
        _need(a <= b - step, ("high < 0" if closed else "high <= 0") if alone else "low > high" if closed else "low >= high")
    draw = _bounded(bg, bits, masked)
    if rows is None:
        (a, b), = pairs
        flat = [a + draw(b - step - a) for _ in range(_count(shape))]
    else:
        flat = [a + draw(b - step - a) for a, b in pairs]
    if name == "bool":
        flat = [bool(v) for v in flat]
    return _scalar_of(dtype, flat[0]) if shape is None else _out(flat, shape, name)


def _interval(bg, top):
    """A number in [0, top] by masking 32- or 64-bit draws (the shuffles use this one)."""
    if top == 0:
        return 0
    return _masked(bg.next_uint32 if top <= _M32 else bg.next_uint64, top)


def _state(bg):
    """The memory the native loops take a bit generator's state from, or None."""
    return None if _native is None else _memory(getattr(bg, "bit_generator", bg))


def _order(bg, n, pick=_interval, first=1):
    """The numbers below n in a new order: Fisher and Yates, from the top down to `first`."""
    mem = _state(bg)
    if mem is not None:
        order = _np.empty((n,), "int64")
        _native.mix(mem, order, 1, n, max(first, 1), pick is _bounded64, 1)
        return order
    order = list(range(n))
    for i in range(n - 1, max(first, 1) - 1, -1):
        j = pick(bg, i)
        order[i], order[j] = order[j], order[i]
    return order if _np is None else _np.array(order, "int64")


def _shuffle(bg, x, axis=0):
    """Reorders x in place: an array along `axis`, or anything whose items can be changed."""
    if _np is not None and isinstance(x, _np.ndarray):
        if x.ndim == 0:
            raise TypeError("len() of unsized object")
        axis = _axis(_index(axis), x.ndim)
        _need(x.flags.writeable, "array is read-only")
        n = x.shape[axis]
        mem = _state(bg)
        if x.ndim == 1 and mem is not None and n > 1 and type(x) is _np.ndarray and x.dtype.char in "ldqLQ" and x.dtype.isnative \
                and x.flags.c_contiguous and x.flags.writeable:
            _native.mix(mem, x, 1, n, 1, 0, 0)
            return
        if x.ndim == 1 and isinstance(bg, _Legacy) and type(x) is not _np.ndarray and x.dtype.kind == "O":
            warnings.warn("Shuffling a one dimensional array subclass containing objects gives incorrect results for most array subclasses. "
                          "Please use the new random number API instead: https://numpy.org/doc/stable/reference/random/index.html", UserWarning, stacklevel=3)
        order = _order(bg, n)
        if n and x.size:
            x[...] = x[order] if axis == 0 else x[(slice(None),) * axis + (order,)]
        return
    if axis != 0:
        raise NotImplementedError("Axis argument is only supported on ndarray objects")
    if not isinstance(x, Sequence):
        warnings.warn(f"you are shuffling a '{type(x).__name__}' object which is not a subclass of 'Sequence'; "
                      "`shuffle` is not guaranteed to behave correctly. ", UserWarning, stacklevel=3)
    if type(x) is list and len(x) > 20 and _state(bg) is not None:
        x[:] = [x[i] for i in _order(bg, len(x)).tolist()]
        return
    for i in range(len(x) - 1, 0, -1):
        j = _interval(bg, i)
        x[i], x[j] = x[j], x[i]


def _permutation(bg, x, axis, problem):
    """A shuffled copy of x along `axis`, or the numbers below x shuffled."""
    x = x if getattr(x, "ndim", None) == 0 and hasattr(x, "fill") and _np is not None and isinstance(x, _np.ndarray) else _whole(x)
    if isinstance(x, int):
        order = _order(bg, max(x, 0))
        return _out(order, (x,), "int64") if _np is None else order
    if _np is None:
        flat, shape, name = _values(x)
        axis = _axis(axis, len(shape))
        return _out(_take(flat, shape, axis, _order(bg, shape[axis]))[0], shape, name)
    x = _np.asarray(x)
    if x.ndim == 0 and problem:
        raise IndexError(problem)
    axis = _axis(axis, x.ndim)
    if x.ndim == 1:
        x = x.copy()
        _shuffle(bg, x)
        return x
    return x[(slice(None),) * axis + (_order(bg, x.shape[axis]),)]


def _random_bytes(word, length):
    """`length` bytes out of 32-bit draws, low byte first. NumPy draws one word even for no bytes."""
    length = int(length)
    mem = _state(getattr(word, "__self__", None))
    if mem is not None and length > 32:
        words = _np.empty(((length + 3) // 4,), "uint32")
        _native.words(mem, words, words.size, 32)
        return words.tobytes()[:length]
    return b"".join(word().to_bytes(4, "little") for _ in range(max(1, (length + 3) // 4)))[:length]


# ---------------------------------------------------------------------------
# the distributions, one number at a time

def _even(bg):
    return bg.next_double()


def _float32(bg):
    """A 32-bit float in [0, 1) from the top 24 bits of a 32-bit draw."""
    return (bg.next_uint32() >> 8) / 16777216.0


def _std_normal(bg):
    """A standard normal number: the ziggurat on one 64-bit draw (8 bits layer, 1 sign, 52 value)."""
    z = _zig or _ziggurat()
    ki, wi, fi = z.nor
    while True:
        r = bg.next_uint64()
        idx = r & 0xFF
        rabs = (r >> 9) & 0xFFFFFFFFFFFFF
        x = rabs * wi[idx]
        if r & 0x100:
            x = -x
        if rabs < ki[idx]:
            return x
        if idx == 0:                    # the tail beyond r
            while True:
                xx = -z.nor_inv_r * math.log1p(-bg.next_double())
                yy = -math.log1p(-bg.next_double())
                if yy + yy > xx * xx:
                    return -(z.nor_r + xx) if (rabs >> 8) & 1 else z.nor_r + xx
        elif _fused(fi[idx - 1] - fi[idx], bg.next_double(), fi[idx]) < math.exp(-0.5 * x * x):
            return x


def _std_exponential(bg):
    """A standard exponential number: the ziggurat on one 64-bit draw (8 bits layer, 53 value)."""
    z = _zig or _ziggurat()
    ke, we, fe = z.exp
    while True:
        r = bg.next_uint64() >> 3
        idx = r & 0xFF
        r >>= 8
        x = r * we[idx]
        if r < ke[idx]:
            return x
        if idx == 0:
            return z.exp_r - math.log1p(-bg.next_double())
        if _fused(fe[idx - 1] - fe[idx], bg.next_double(), fe[idx]) < math.exp(-x):
            return x


def _std_exponential_inv(bg):
    return -math.log1p(-bg.next_double())


def _std_normal_f(bg):
    """A standard normal 32-bit float: the ziggurat on one 32-bit draw (8 bits layer, 1 sign, 23 value)."""
    z = _zig or _ziggurat()
    ki, wi, fi = z.nor32
    while True:
        r = bg.next_uint32()
        idx = r & 0xFF
        rabs = r >> 9
        x = _f32(rabs * wi[idx])
        if r & 0x100:
            x = -x
        if rabs < ki[idx]:
            return x
        if idx == 0:
            while True:
                xx = _f32(-z.nor_inv_r32 * _log1pf(-_float32(bg)))
                yy = -_log1pf(-_float32(bg))
                if yy + yy > _f32(xx * xx):
                    tail = _f32(z.nor_r32 + xx)
                    return -tail if (rabs >> 8) & 1 else tail
        elif _fused32(_f32(fi[idx - 1] - fi[idx]), _float32(bg), fi[idx]) < math.exp(-0.5 * x * x):
            return x


def _std_exponential_f(bg):
    """A standard exponential 32-bit float: the ziggurat on one 32-bit draw (8 bits layer, 23 value)."""
    z = _zig or _ziggurat()
    ke, we, fe = z.exp32
    while True:
        r = bg.next_uint32() >> 1
        idx = r & 0xFF
        r >>= 8
        x = _f32(r * we[idx])
        if r < ke[idx]:
            return x
        if idx == 0:
            return _f32(z.exp_r32 - _log1pf(-_float32(bg)))
        if _fused32(_f32(fe[idx - 1] - fe[idx]), _float32(bg), fe[idx]) < _expf(-x):
            return x


def _std_exponential_inv_f(bg):
    return _f32(-math.log1p(-_float32(bg)))


def _normal(bg, loc, scale):
    return _fused(scale, _std_normal(bg), loc)


def _uniform(bg, low, high):
    return _fused(high - low, bg.next_double(), low)


def _exponential(bg, scale):
    return scale * _std_exponential(bg)


def _std_gamma(bg, shape, normal=_std_normal, exponential=_std_exponential):
    """Marsaglia and Tsang for shape > 1, Ahrens and Dieter's rejection below 1."""
    if shape == 1.0:
        return exponential(bg)
    if shape == 0.0:
        return 0.0
    if shape < 1.0:
        while True:
            u = bg.next_double()
            v = exponential(bg)
            if u <= 1.0 - shape:
                x = _pow(u, 1.0 / shape)
                if x <= v:
                    return x
            else:
                y = -_log((1.0 - u) / shape)
                x = _pow(_fused(shape, y, 1.0 - shape), 1.0 / shape)
                if x <= v + y:
                    return x
    b = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * b)
    while True:
        while True:
            x = normal(bg)
            v = _fused(c, x, 1.0)
            if not v <= 0.0:                # (a shape that is not a number comes out as one)
                break
        v = v * v * v
        u = bg.next_double()
        if u < _fused(-(x * x), 0.0331 * (x * x), 1.0):
            return b * v
        if _log(u) < _fused(0.5 * x, x, b * (1.0 - v + _log(v))):
            return b * v


def _std_gamma_f(bg, shape):
    """The same in 32-bit floats, every step of it."""
    shape = _f32(shape)
    if shape == 1.0:
        return _std_exponential_f(bg)
    if shape == 0.0:
        return 0.0
    if shape < 1.0:
        rest, power = _f32(1.0 - shape), _f32(1.0 / shape)
        while True:
            u = _float32(bg)
            v = _std_exponential_f(bg)
            if u <= rest:
                x = _powf(u, power)
                if x <= v:
                    return x
            else:
                y = -_logf(_f32(_f32(1.0 - u) / shape))
                x = _powf(_fused32(shape, y, rest), power)
                if x <= _f32(v + y):
                    return x
    b = _f32(shape - _f32(1.0 / 3.0))
    c = _f32(1.0 / _f32(math.sqrt(_f32(9.0 * b))))
    while True:
        while True:
            x = _std_normal_f(bg)
            v = _fused32(c, x, 1.0)
            if not v <= 0.0:
                break
        v = _f32(_f32(v * v) * v)
        u = _float32(bg)
        xx = _f32(x * x)
        if u < _fused32(-_f32(_f32(0.0331) * xx), xx, 1.0):
            return _f32(b * v)
        if _logf(u) < _fused32(_f32(0.5 * x), x, _f32(b * _f32(_f32(1.0 - v) + _logf(v)))):
            return _f32(b * v)


def _gamma(bg, shape, scale):
    return scale * _std_gamma(bg, shape)


def _beta(bg, a, b):
    """Joehnk's two powers when both parameters are at most 1, two gammas otherwise."""
    if a > 1.0 or b > 1.0:
        ga = _std_gamma(bg, a)
        return _div(ga, ga + _std_gamma(bg, b))
    if a < 3e-103 and b < 3e-103:       # so small that the answer is 0 or 1
        return 1.0 if (a + b) * bg.next_double() < a else 0.0
    while True:
        u = bg.next_double()
        v = bg.next_double()
        x = _pow(u, _div(1.0, a))
        y = _pow(v, _div(1.0, b))
        if x + y <= 1.0 and u + v > 0.0:
            if x > 0.0 and y > 0.0:
                return x / (x + y)
            d = _div(_log(u), a) - _div(_log(v), b)     # a power underflowed: finish in logarithms
            if d > 0.0:
                return _exp(-math.log1p(_exp(-d)))
            return _exp(d - math.log1p(_exp(d)))


def _chisquare(bg, df):
    return 2.0 * _std_gamma(bg, df / 2.0)


def _laplace(bg, loc, scale):
    while True:
        u = bg.next_double()
        if u >= 0.5:
            return _fused(-scale, _log(2.0 - u - u), loc)
        if u > 0.0:
            return _fused(scale, _log(u + u), loc)


def _logistic(bg, loc, scale):
    while True:
        u = bg.next_double()
        if u > 0.0:
            return _fused(scale, _log(u / (1.0 - u)), loc)


def _gumbel(bg, loc, scale):
    while True:
        u = 1.0 - bg.next_double()
        if u < 1.0:
            return _fused(-scale, _log(-_log(u)), loc)


def _lognormal(bg, mean, sigma):
    return _exp(_normal(bg, mean, sigma))


def _rayleigh(bg, mode):
    return mode * math.sqrt(2.0 * _std_exponential(bg))


def _f(bg, dfnum, dfden, chisquare=_chisquare):
    x = chisquare(bg, dfnum) * dfden
    return _div(x, chisquare(bg, dfden) * dfnum)


def _noncentral_chisquare(bg, df, nonc, normal=_std_normal, chisquare=_chisquare):
    """Above 1 degree of freedom one of them carries what is not central, as a normal number that is moved; below, a
    poisson number says how many degrees of freedom there are more."""
    if math.isnan(nonc) and normal is _std_normal:
        return nonc
    if nonc == 0.0:
        return chisquare(bg, df)
    if df > 1.0:
        x = chisquare(bg, df - 1.0)
        n = normal(bg) + math.sqrt(nonc)
        return _fused(n, n, x)
    more = _poisson(bg, nonc / 2.0)
    return chisquare(bg, df + 2 * more)


def _noncentral_f(bg, dfnum, dfden, nonc):
    x = _noncentral_chisquare(bg, dfnum, nonc) * dfden
    return _div(x, _chisquare(bg, dfden) * dfnum)


def _vonmises(bg, mu, kappa, narrow=1e6):
    """Best and Fisher: a wrapped Cauchy number, drawn again until it fits. Above `narrow` a normal number will do."""
    if math.isnan(kappa):
        return math.nan
    if kappa < 1e-8:
        return math.pi * _fused(2.0, bg.next_double(), -1.0)
    if kappa < 1e-5:
        s = 1.0 / kappa + kappa
    elif kappa <= narrow:
        r = 1.0 + math.sqrt(_fused(4.0 * kappa, kappa, 1.0))
        rho = (r - math.sqrt(2.0 * r)) / (2.0 * kappa)
        s = _fused(rho, rho, 1.0) / (2.0 * rho)
    else:
        x = _fused(math.sqrt(1.0 / kappa), _std_normal(bg), mu)
        if x < -math.pi:
            x += 2.0 * math.pi
        if x > math.pi:
            x -= 2.0 * math.pi
        return x
    while True:
        z = math.cos(math.pi * bg.next_double())
        w = _fused(s, z, 1.0) / (s + z)
        y = kappa * (s - w)
        v = bg.next_double()
        if _fused(y, 2.0 - y, -v) >= 0.0 or _log(_div(y, v)) + 1.0 - y >= 0.0:
            break
    x = math.acos(w)
    if bg.next_double() < 0.5:
        x = -x
    x += mu
    if not math.isfinite(x):
        return math.nan
    turned = math.fmod(abs(x) + math.pi, 2.0 * math.pi) - math.pi
    return -turned if x < 0.0 else turned


def _wald(bg, mean, scale):
    y = _std_normal(bg)
    y = mean * y * y
    d = 1.0 + math.sqrt(1.0 + _div(4.0 * scale, y))
    x = mean * (1.0 - _div(2.0, d))
    return x if bg.next_double() <= _div(mean, mean + x) else _div(mean * mean, x)


def _std_cauchy(bg):
    x = _std_normal(bg)
    return _div(x, _std_normal(bg))


def _std_t(bg, df):
    num = _std_normal(bg)
    denom = _std_gamma(bg, df / 2.0)
    return _div(math.sqrt(df / 2.0) * num, math.sqrt(denom))


def _triangular(bg, left, mode, right):
    base = right - left
    leftbase = mode - left
    u = bg.next_double()
    if u <= leftbase / base:
        return left + math.sqrt(u * (leftbase * base))
    return right - math.sqrt((1.0 - u) * ((right - mode) * base))


def _weibull(bg, a):
    if a == 0.0:
        return 0.0
    return _pow(_std_exponential(bg), 1.0 / a)


def _pareto(bg, a):
    return _expm1(_std_exponential(bg) / a)


def _power(bg, a):
    return _pow(-math.expm1(-_std_exponential(bg)), 1.0 / a)


def _geometric(bg, p):
    """Trials up to the first success: count along the sum for large p, invert an exponential for small."""
    if p >= 1.0 / 3.0:
        count, total, term, u = 1, p, p, bg.next_double()
        while u > total:
            term *= 1.0 - p
            total += term
            count += 1
        return count
    return _ceiling(-_std_exponential(bg) / math.log1p(-p))


def _ceiling(z):
    """A float rounded up to a whole number, as C does it here: what is too large becomes the largest there is."""
    if math.isnan(z):
        return 0
    if abs(z) >= 9.223372036854775808e18:
        return 0x7FFFFFFFFFFFFFFF if z > 0.0 else -0x8000000000000000
    return math.ceil(z)


def _negative_binomial(bg, n, p):
    """A poisson number of a gamma number."""
    return _poisson(bg, _gamma(bg, n, (1.0 - p) / p))


def _zipf(bg, a, even=None):
    """Devroye's rejection. A uniform number is kept off those whose power would be too large for 64 bits."""
    if a >= 1025.0:
        return 1
    top = 9223372036854775807.0
    e = a - 1.0
    b = _pow(2.0, e)
    least = _pow(top, -e)
    while True:
        u = bg.next_double()
        u = _fused(u, least, 1.0 - u) if even is None else even(u)
        v = bg.next_double()
        x = _pow(u, -1.0 / e)
        x = math.floor(x) if math.isfinite(x) else x
        if not 1.0 <= x <= top:
            continue
        t = _pow(1.0 + 1.0 / x, e)
        if _div(v * x * (t - 1.0), b - 1.0) <= t / b:
            return min(int(x), 0x7FFFFFFFFFFFFFFF)


def _logseries(bg, p):
    """Kemp's way, which most often is done after one uniform number."""
    r = math.log1p(-p)
    while True:
        v = bg.next_double()
        if v >= p:
            return 1
        q = -math.expm1(r * bg.next_double())
        if v <= q * q:
            if v == 0.0:
                continue
            x = math.floor(1.0 + math.log(v) / math.log(q))
            if x >= 1:
                return x
        else:
            return 1 if v >= q else 2


def _log_factorial(k):
    """log(k!), from 126 on by Stirling's formula. (Below, math.log of the factorial is the nearest float there is.)"""
    if k < 126:
        return math.log(math.factorial(k))
    return _fused(k + 0.5, math.log(k), -k) + (0.9189385332046728 + (1.0 / k) * (1.0 / 12.0 - 1.0 / (360.0 * k * k)))


def _hypergeometric(bg, good, bad, sample):
    """How many good ones there are among `sample` balls out of an urn. Few are taken one by one (or those that stay are)."""
    total = good + bad
    if 10 <= sample <= total - 10:
        return _hypergeometric_ratio(bg, good, bad, sample)
    most = sample > total // 2
    k = total - sample if most else sample
    left, rest = total, good
    while k > 0 and rest > 0 and left > rest:
        left -= 1
        if _interval(bg, left) < rest:
            rest -= 1
        k -= 1
    if left == rest:
        rest -= k
    return rest if most else good - rest


def _hypergeometric_ratio(bg, good, bad, sample, legacy=False):
    """Stadlober's HRUA: the ratio of two uniform numbers, drawn again until it fits."""
    few, many, total = min(good, bad), max(good, bad), good + bad
    m = min(sample, total - sample)
    p = few / total
    if legacy:
        log = lambda k: _loggam(float(k + 1))
        a = _fused(float(m), p, 0.5)
        c = math.sqrt(float(total - m) * sample * p * (1.0 - p) / (total - 1) + 0.5)
    else:
        log = _log_factorial
        a = m * p + 0.5
        c = math.sqrt(float(total - m) * m * p * (many / total) / (total - 1) + 0.5)
    h = _fused(1.7155277699214135, c, 0.8989161620588988)
    ways = lambda k: log(k) + log(few - k) + log(m - k) + log(many - m + k)
    g = ways(math.floor(float(m + 1) * (few + 1) / (total + 2)))
    b = min(float(min(m, few) + 1), math.floor(_fused(16.0, c, a)))
    while True:
        u = bg.next_double()
        x = a + _div(h * (bg.next_double() - 0.5), u)
        if not 0.0 <= x < b:
            continue
        k = math.floor(x)
        t = g - ways(k)
        if _fused(u, 4.0 - u, -3.0) <= t:
            break
        if u * (u - t) < 1.0 and 2.0 * _log(u) <= t:
            break
    if good > bad:
        k = m - k
    return good - k if m < sample else k


_LOGGAM = (8.333333333333333e-02, -2.777777777777778e-03, 7.936507936507937e-04, -5.952380952380952e-04,
           8.417508417508418e-04, -1.917526917526918e-03, 6.410256410256410e-03, -2.955065359477124e-02,
           1.796443723688307e-01, -1.39243221690590e+00)


def _loggam(x):
    """log(gamma(x)) by Stirling's series, as NumPy's poisson needs it."""
    if x == 1.0 or x == 2.0:
        return 0.0
    n = int(7 - x) if x < 7.0 else 0
    x0 = x + n
    x2 = (1.0 / x0) * (1.0 / x0)
    gl0 = _LOGGAM[9]
    for k in range(8, -1, -1):
        gl0 = gl0 * x2 + _LOGGAM[k]
    gl = _fused(x0 - 0.5, math.log(x0), gl0 / x0 + 0.5 * 1.8378770664093453) - x0
    for _ in range(n):
        gl -= math.log(x0 - 1.0)
        x0 -= 1.0
    return gl


def _down(x):
    """A float rounded down to a whole number, as C does it here: what is too large becomes the largest there is."""
    return -_ceiling(-x) if abs(x) < 9.223372036854775808e18 else _ceiling(x)


def _poisson(bg, lam):
    """Multiplying uniforms below 10, Hormann's transformed rejection (PTRS) from 10 up."""
    if lam == 0.0:
        return 0
    if not lam >= 10.0:
        floor = _exp(-lam)
        count, prod = 0, bg.next_double()
        while prod > floor:
            count += 1
            prod *= bg.next_double()
        return count
    slam = math.sqrt(lam)
    loglam = math.log(lam)
    b = _fused(2.53, slam, 0.931)
    a = _fused(0.02483, b, -0.059)
    invalpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2.0)
    while True:
        u = bg.next_double() - 0.5
        v = bg.next_double()
        us = 0.5 - abs(u)
        if us == 0.0:                   # NumPy divides by it, gets a k below zero and draws again
            continue
        k = _down(_fused(2.0 * a / us + b, u, lam) + 0.43)
        if us >= 0.07 and v <= vr:
            return k
        if k < 0 or (us < 0.013 and v > us):
            continue
        if _log(v) + math.log(invalpha) - math.log(a / (us * us) + b) <= _fused(k, loglam, -lam) - _loggam(k + 1.0):
            return k


def _binomial_inversion(bg, n, p, legacy=False):
    """Walk up the probabilities from 0 until they pass a uniform."""
    q = 1.0 - p
    qn = _exp(n * (math.log(q) if legacy else math.log1p(-p)))
    mean = n * p
    bound = int(min(float(n), _fused(10.0, math.sqrt(_fused(mean, q, 1.0)), mean)))
    while True:
        count, px, u = 0, qn, bg.next_double()
        while u > px:
            count += 1
            if count > bound:
                break
            u -= px
            px = ((n - count + 1) * p * px) / (count * q)
        else:
            return count


def _btpe_tail(x, lead):
    """The Stirling correction BTPE makes for one of its four factorials."""
    t = x * x
    return (lead - (462.0 - (132.0 - (99.0 - 140.0 / t) / t) / t) / t) / x / 166320.0


def _binomial_btpe(bg, n, p, legacy=False):
    """Kachitvichyanukul and Schmeiser's BTPE: a triangle, two parallelograms and two tails.
    The legacy stream keeps two old slips in the last test: 13680 written for 13860, and
    the last two Stirling corrections added where they should be taken away."""
    r = min(p, 1.0 - p)
    q = 1.0 - r
    fm = _fused(n, r, r)
    m = math.floor(fm)
    nrq = n * r * q
    p1 = math.floor(_fused(2.195, math.sqrt(nrq), -(4.6 * q))) + 0.5
    xm = m + 0.5
    xl = xm - p1
    xr = xm + p1
    c = 0.134 + 20.5 / (15.3 + m)
    a = (fm - xl) / _fused(-r, xl, fm)
    laml = a * (1.0 + a / 2.0)
    a = (xr - fm) / (xr * q)
    lamr = a * (1.0 + a / 2.0)
    p2 = p1 * (1.0 + 2.0 * c)
    p3 = p2 + c / laml
    p4 = p3 + c / lamr
    while True:
        u = bg.next_double() * p4
        v = bg.next_double()
        if u <= p1:                     # the triangle: always accepted
            return math.floor(_fused(-v, p1, xm) + u)
        if u <= p2:                     # the parallelograms
            x = xl + (u - p1) / c
            v = _fused(v, c, 1.0) - abs(m - x + 0.5) / p1
            if v > 1.0:
                continue
            y = math.floor(x)
        elif u <= p3:                   # the left tail
            if v == 0.0:
                continue
            y = math.floor(xl + math.log(v) / laml)
            if y < 0:
                continue
            v = v * (u - p2) * laml
        else:                           # the right tail
            if v == 0.0:
                continue
            y = math.floor(xr - math.log(v) / lamr)
            if y > n:
                continue
            v = v * (u - p3) * lamr
        k = abs(y - m)
        if k <= 20 or k >= nrq / 2.0 - 1.0:     # few steps from the mode: the exact ratio
            s = r / q
            a = s * (n + 1)
            ratio = 1.0
            for i in range(m + 1, y + 1):
                ratio *= a / i - s
            for i in range(y + 1, m + 1):
                ratio /= a / i - s
            if v > ratio:
                continue
            return y
        rho = (k / nrq) * (_fused(k, k / 3.0 + 0.625, 0.16666666666666666) / nrq + 0.5)
        t = -(k * k) / (2.0 * nrq)
        log_v = _log(v)
        if log_v < t - rho:
            return y
        if log_v > t + rho:
            continue
        x1 = y + 1.0
        f1 = m + 1.0
        z = n + 1.0 - m
        w = float(n) - float(y) + 1.0
        bound = (n - m + 0.5) * math.log(z / w)
        bound = _fused(xm, math.log(f1 / x1), bound)
        bound = _fused(float(y - m), math.log(w * r / (x1 * q)), bound)
        if legacy:
            bound = bound + _btpe_tail(f1, 13680.0) + _btpe_tail(z, 13680.0)
            bound = bound + _btpe_tail(x1, 13680.0) + _btpe_tail(w, 13680.0)
        else:
            bound = bound + _btpe_tail(f1, 13860.0) + _btpe_tail(z, 13860.0)
            bound = bound - _btpe_tail(x1, 13860.0) - _btpe_tail(w, 13860.0)
        if log_v > bound:
            continue
        return y


def _binomial(bg, n, p):
    """Successes in n trials: inversion when few are expected, BTPE otherwise."""
    if n == 0 or p == 0.0:
        return 0
    if p <= 0.5:
        return _binomial_inversion(bg, n, p) if p * n <= 30.0 else _binomial_btpe(bg, n, p)
    q = 1.0 - p
    return n - (_binomial_inversion(bg, n, q) if q * n <= 30.0 else _binomial_btpe(bg, n, q))


def _legacy_binomial(bg, n, p):
    """The legacy binomial: it draws even when n or p is zero."""
    if p <= 0.5:
        return _binomial_inversion(bg, n, p, True) if p * n <= 30.0 else _binomial_btpe(bg, n, p, True)
    q = 1.0 - p
    return n - (_binomial_inversion(bg, n, q, True) if q * n <= 30.0 else _binomial_btpe(bg, n, q, True))


def _legacy_gauss(aug):
    """A standard normal number by the polar method, which makes two: the second is kept for the next call."""
    if aug.has_gauss:
        aug.has_gauss = 0
        value, aug.gauss = aug.gauss, 0.0
        return value
    while True:
        x1 = 2.0 * aug.next_double() - 1.0
        x2 = 2.0 * aug.next_double() - 1.0
        r2 = _fused(x1, x1, x2 * x2)
        if 0.0 < r2 < 1.0:
            break
    f = math.sqrt(-2.0 * math.log(r2) / r2)
    aug.gauss, aug.has_gauss = f * x1, 1
    return f * x2


def _legacy_uniform(aug, low, high):
    return _uniform(aug, low, high)


def _legacy_std_exponential(aug):
    return -_log(1.0 - aug.next_double())


def _legacy_normal(aug, loc, scale):
    return _fused(scale, _legacy_gauss(aug), loc)


def _legacy_exponential(aug, scale):
    return scale * _legacy_std_exponential(aug)


def _legacy_std_gamma(aug, shape):
    return _std_gamma(aug, shape, _legacy_gauss, _legacy_std_exponential)


def _legacy_gamma(aug, shape, scale):
    return scale * _legacy_std_gamma(aug, shape)


def _legacy_beta(aug, a, b):
    """The legacy beta: Joehnk's method without the later repairs for tiny parameters."""
    if a > 1.0 or b > 1.0:
        ga = _legacy_std_gamma(aug, a)
        return _div(ga, ga + _legacy_std_gamma(aug, b))
    while True:
        u = aug.next_double()
        v = aug.next_double()
        x = _pow(u, 1.0 / a)
        y = _pow(v, 1.0 / b)
        if x + y <= 1.0:
            if x + y > 0.0:
                return x / (x + y)
            log_x = _log(u) / a
            log_y = _log(v) / b
            top = max(log_x, log_y)
            log_x -= top
            log_y -= top
            return _exp(log_x - _log(_exp(log_x) + _exp(log_y)))


# What the legacy stream does in its own way, of the rest: mostly the same formula on the legacy normal, exponential and gamma
# numbers, and expm1 and log1p written out.

def _twin(draw):
    """The same on the legacy stream, as a function of its own."""
    return lambda aug, *parameters: draw(aug, *parameters)


_legacy_laplace, _legacy_gumbel, _legacy_logistic, _legacy_triangular = map(_twin, (_laplace, _gumbel, _logistic, _triangular))
_legacy_poisson, _legacy_logseries = map(_twin, (_poisson, _logseries))


def _legacy_chisquare(aug, df):
    return 2.0 * _legacy_std_gamma(aug, df / 2.0)


def _legacy_f(aug, dfnum, dfden):
    return _f(aug, dfnum, dfden, _legacy_chisquare)


def _legacy_noncentral_chisquare(aug, df, nonc):
    return _noncentral_chisquare(aug, df, nonc, _legacy_gauss, _legacy_chisquare)


def _legacy_noncentral_f(aug, dfnum, dfden, nonc):
    x = _legacy_noncentral_chisquare(aug, dfnum, nonc) * dfden
    return _div(x, _legacy_chisquare(aug, dfden) * dfnum)


def _legacy_std_cauchy(aug):
    x = _legacy_gauss(aug)
    return _div(x, _legacy_gauss(aug))


def _legacy_std_t(aug, df):
    x = _legacy_gauss(aug)
    denom = _legacy_std_gamma(aug, df / 2.0)
    return _div(math.sqrt(df / 2.0) * x, math.sqrt(denom))


def _legacy_vonmises(aug, mu, kappa):
    return _vonmises(aug, mu, kappa, math.inf)


def _legacy_pareto(aug, a):
    return _exp(_legacy_std_exponential(aug) / a) - 1.0


def _legacy_weibull(aug, a):
    return 0.0 if a == 0.0 else _pow(_legacy_std_exponential(aug), 1.0 / a)


def _legacy_power(aug, a):
    return _pow(1.0 - _exp(-_legacy_std_exponential(aug)), 1.0 / a)


def _legacy_lognormal(aug, mean, sigma):
    return _exp(_legacy_normal(aug, mean, sigma))


def _legacy_rayleigh(aug, scale):
    return scale * math.sqrt(-2.0 * math.log1p(-aug.next_double()))


def _legacy_wald(aug, mean, scale):
    y = _legacy_gauss(aug)
    y = mean * y * y
    root = _fused(4.0 * scale, y, y * y)
    x = _fused(mean / (2.0 * scale), y - (math.sqrt(root) if root < _INF else root), mean)
    return x if aug.next_double() <= _div(mean, mean + x) else _div(mean * mean, x)


def _legacy_negative_binomial(aug, n, p):
    return _poisson(aug, _legacy_gamma(aug, n, _div(1.0 - p, p)))


def _legacy_zipf(aug, a):
    return _zipf(aug, a, lambda u: 1.0 - u)


def _legacy_geometric(aug, p):
    if p >= 1.0 / 3.0:
        return _geometric(aug, p)
    return _ceiling(_div(math.log1p(-aug.next_double()), _log(1.0 - p)))


def _legacy_hypergeometric(aug, good, bad, sample):
    if sample > 10:
        return _hypergeometric_ratio(aug, good, bad, sample, True)
    if sample <= 0:
        return 0
    all_but, few = float(good + bad - sample), float(min(good, bad))
    y = few
    for k in range(sample if few > 0.0 else 0, 0, -1):
        y -= math.floor(aug.next_double() + y / (all_but + k))
        if y <= 0.0:
            break
    taken = int(few - y)
    return sample - taken if good > bad else taken


def _multinomial(bg, n, pvals, binomial=_binomial):
    """n trials dealt over the outcomes: one binomial after another on what is left."""
    counts = [0] * len(pvals)
    left, remaining_p = n, 1.0
    for j in range(len(pvals) - 1):
        counts[j] = binomial(bg, left, pvals[j] / remaining_p)
        left -= counts[j]
        if left <= 0:
            return counts
        remaining_p -= pvals[j]
    if left > 0:
        counts[-1] = left
    return counts


def _kahan_sum(values):
    """A sum that carries its rounding error along, as NumPy checks probabilities."""
    total = c = 0.0
    for x in values:
        y = x - c
        t = total + y
        c = (t - total) - y
        total = t
    return total


def _rows(shape, k):
    return (() if shape is None else shape) + (k,)


def _multinomials(bg, n, pvals, size, binomial):
    legacy = binomial is _legacy_binomial
    if legacy and (isinstance(n, (list, tuple)) or getattr(n, "shape", ()) != ()):
        raise TypeError("an integer is required")
    name = getattr(getattr(pvals, "dtype", None), "name", "")
    if _np is None:
        flat, shape = _flat(pvals)
        flat = [float(v) for v in flat]
    else:
        pvals = _np.asarray(pvals, "float64")
        shape = pvals.shape
        flat = pvals.reshape(-1).tolist()
    if legacy and len(shape) != 1:
        raise (ValueError if shape else TypeError)("pvals must be a 1-d sequence")
    if legacy and not flat:
        return _out([], _rows(_shape(size), 0), "int64")
    _need(shape and shape[-1] > 0, "pvals must have at least 1 dimension and the last dimension of pvals must be greater than 0.")
    d = shape[-1]
    _need(all(0.0 <= v <= 1.0 for v in flat), "pvals < 0, pvals > 1 or pvals contains NaNs")
    for i in range(0, len(flat), d):
        if _kahan_sum(flat[i:i + d - 1]) > 1.0 + 1e-12:
            raise ValueError("sum(pvals[:-1].astype(np.float64)) > 1.0. The pvals array is cast to 64-bit floating point prior to "
                             "checking the sum. Precision changes when casting may cause problems even if the sum of the original "
                             "pvals is valid." if name in ("float16", "float32") and _kahan_sum(flat[i:i + d - 1]) < 1.0001 else "sum(pvals[:-1]) > 1.0")
    n = _parameter(n, True)
    many = not isinstance(n, int)
    if many:
        _check(n, "n", _NOT_BELOW_0, True)
    else:
        _need(n >= 0, "n < 0")
    picked = _shape(size)
    sizes = [n.shape if many else (), shape[:-1]]
    full = _broadcast_shape(*sizes, *(() if picked is None else (picked,)))
    if picked is not None and full != picked:
        raise ValueError(f"Output size {picked} is not compatible with broadcast dimensions of inputs {full}.")
    count = _count(full)
    mem = _state(bg)
    if mem is not None:
        out = _np.empty(full + (d,), "int64")
        if out.size:
            places = [_np.ascontiguousarray(_np.broadcast_to(n, full)) if many else _np.array([n]),
                      _np.ascontiguousarray(_np.broadcast_to(pvals, full + (d,)) if len(shape) > 1 else pvals)]
            _native.deal(mem, getattr(bg, "_mem", mem), legacy, out, count, places[0], 8 if many else 0, places[1], 8 * d if len(shape) > 1 else 0, d)
        return out
    ns = _spread(n.tolist() if _np is None else n.reshape(-1).tolist(), n.shape, full) if many else [n] * count
    if len(shape) == 1:
        chances = [flat] * count
    else:
        wide = _spread(flat, shape, full + (d,))
        chances = [wide[i:i + d] for i in range(0, len(wide), d)]
    return _out([c for m, p in zip(ns, chances) for c in _multinomial(bg, m, p, binomial)], full + (d,), "int64")


def _dirichlets(bg, alpha, size, gamma):
    """Rows of shares that sum to 1: gamma numbers scaled by their sum, or, when every alpha is small, a stick broken by betas."""
    legacy = gamma is _legacy_std_gamma
    k = len(alpha)
    if hasattr(alpha, "tolist"):
        alpha = alpha.tolist()
    alpha = [v if isinstance(v, (list, tuple)) else float(v) for v in alpha]
    _need(not any(isinstance(v, list) or isinstance(v, tuple) for v in alpha),
          "setting an array element with a sequence. The requested array would exceed the maximum number of dimension of 1.")
    _need(not any(v <= 0.0 if legacy else v < 0.0 for v in alpha), "alpha <= 0" if legacy else "alpha < 0")
    shape = _shape(size)
    count = _count(shape)
    mem = _state(bg)
    if mem is not None:
        out = _np.empty(_rows(shape, k), "float64")
        if out.size:
            _native.share(mem, getattr(bg, "_mem", mem), legacy, out, count, _np.array(alpha), k)
        return out
    flat = []
    if alpha and max(alpha) < 0.1 and not legacy:
        rest = [0.0] * (k + 1)                  # rest[j] = alpha[j] + ... + alpha[k - 1]
        for j in range(k - 1, -1, -1):
            rest[j] = rest[j + 1] + alpha[j]
        for _ in range(count if rest[0] else 0):
            row, left = [0.0] * k, 1.0
            for j in range(k - 1):
                v = _beta(bg, alpha[j], rest[j + 1])
                row[j] = left * v
                left *= 1.0 - v
                if rest[j + 1] == 0.0:
                    break
            row[k - 1] = left
            flat += row
        flat = flat or [0.0] * k * count
    else:
        for _ in range(count):
            row = [gamma(bg, a) for a in alpha]
            total = 0.0
            for v in row:
                total += v
            scale = _div(1.0, total)
            flat += [v * scale for v in row]
    return _out(flat, _rows(shape, k), "float64")


def _multivariate_normals(g, mean, cov, size, check_valid, tol, method):
    """Normal numbers times a square root of the matrix. method: Generator's, or None for RandomState."""
    if _np is None:
        raise NotImplementedError("the linear algebra for this is in party.numpy")
    if method is not None and method not in ("eigh", "svd", "cholesky"):
        raise ValueError("method must be one of {'eigh', 'svd', 'cholesky'}")
    mean, cov = _np.array(mean), _np.array(cov)
    if method is not None and (mean.dtype.kind == "c" or cov.dtype.kind == "c"):
        raise TypeError("mean and cov must not be complex")
    shape = [] if size is None else [size] if isinstance(size, int) or hasattr(size, "__index__") and not hasattr(size, "__len__") else size
    _need(mean.ndim == 1, "mean must be 1 dimensional")
    _need(cov.ndim == 2 and cov.shape[0] == cov.shape[1], "cov must be 2 dimensional and square")
    _need(mean.shape[0] == cov.shape[0], "mean and cov must have same length")
    if not hasattr(shape, "__len__"):
        raise TypeError(f"'{type(shape).__name__}' object is unsliceable")
    full = [int(n) for n in shape] + [mean.shape[0]]
    x = g.standard_normal(full).reshape(-1, mean.shape[0])
    cov = cov.astype("float64")
    linalg = _np.linalg
    if method == "eigh":
        widths, turned = linalg.eigh(cov)
    elif method == "cholesky":
        root = linalg.cholesky(cov)
    else:
        turned, widths, back = linalg.svd(cov)
    if check_valid != "ignore" and method != "cholesky":
        _need(check_valid in ("warn", "raise"), "check_valid must equal 'warn', 'raise', or 'ignore'")
        fits = not bool((widths < -tol).any()) if method == "eigh" else bool(_np.allclose(_np.dot(back.T * widths, back), cov, rtol=tol, atol=tol))
        if not fits:
            _need(check_valid == "warn", "covariance is not symmetric positive-semidefinite.")
            warnings.warn("covariance is not symmetric positive-semidefinite.", RuntimeWarning, stacklevel=3)
    if method is None:
        x = _np.dot(x, _np.sqrt(widths)[:, None] * back)
        x += mean
    else:
        if method == "eigh":
            root = turned * _np.sqrt(abs(widths))
        elif method == "svd":
            root = turned * _np.sqrt(widths)
        x = mean + x @ root.T
    return x.reshape(tuple(full))


def _urns(bg, colors, sample, size, method):
    """The multivariate hypergeometric: how many balls there are of each color among some taken out of an urn."""
    _need(method in ("count", "marginals"), 'method must be "count" or "marginals".')
    wrong = "colors must be a one-dimensional sequence of nonnegative integers not exceeding 9223372036854775807."
    flat, shape = _flat(colors)
    _need(len(shape) == 1 and all(not isinstance(_whole(v), float) and 0 <= _whole(v) <= 0x7FFFFFFFFFFFFFFF for v in flat), wrong)
    flat = [int(v) for v in flat]
    total, k = sum(flat), len(flat)
    sample = int(_whole(sample))
    _need(sample >= 0, "nsample must be nonnegative.")
    _need(total <= 0x7FFFFFFFFFFFFFFF, "sum(colors) must not exceed the maximum value of a 64 bit signed integer (9223372036854775807)")
    _need(method == "count" or total < 1000000000, 'When method is "marginals", sum(colors) must be less than 1000000000.')
    _need(sample <= total, "nsample > sum(colors)")
    _need(method != "count" or total <= 0x0FFFFFFFFFFFFFFF, "sum(colors) is too large for the method \"count\"")
    shape = _shape(size)
    count = _count(shape)
    most = sample > total // 2                  # then those that stay are drawn
    wanted = total - sample if most else sample
    if k == 0 or count == 0 or wanted == 0:
        return _out(([c if most else 0 for c in flat]) * count, _rows(shape, k), "int64")
    if method == "marginals" and _state(bg) is not None:
        out = _np.empty(_rows(shape, k), "int64")
        _native.urns(_state(bg), out, count, _np.array(flat), k, sample, total)
        return out
    if method == "count" and _state(bg) is not None:
        out = _np.empty(_rows(shape, k), "int64")
        colors = _np.array(flat)
        _native.count(_state(bg), out, count, colors, k, sample, total, _np.repeat(_np.arange(k), colors))
        return out
    out = []
    if method == "count":                       # every ball is there, and a few of them are shuffled to the front
        balls = [j for j, c in enumerate(flat) for _ in range(c)]
        for _ in range(count):
            row = [0] * k
            for i in range(wanted):
                j = i + _interval(bg, total - i - 1)
                balls[i], balls[j] = balls[j], balls[i]
                row[balls[i]] += 1
            out += [c - v for c, v in zip(flat, row)] if most else row
    else:
        for _ in range(count):
            row, left, rest = [0] * k, wanted, total
            for j in range(k - 1):
                if left <= 0:
                    break
                rest -= flat[j]
                row[j] = _hypergeometric(bg, flat[j], rest, left)
                left -= row[j]
            if left > 0:
                row[k - 1] = left
            out += [c - v for c, v in zip(flat, row)] if most else row
    return _out(out, _rows(shape, k), "int64")


def _cdf(p):
    """Running sums of p, scaled to end at 1."""
    total, sums = 0.0, []
    for x in p:
        total += x
        sums.append(total)
    return [s / total for s in sums]


def _weights(p, n, legacy=False):
    """The p of a choice among n, checked the way NumPy checks it."""
    near = {"float16": 2.0 ** -5, "float32": 2.0 ** -11.5}.get(getattr(getattr(p, "dtype", None), "name", None), 1.4901161193847656e-08)
    p, shape = _flat(p)
    p = [math.nan if x is None else float(x) for x in p]
    quote = "'" if legacy else ""
    _need(len(shape) == 1, f"{quote}p{quote} must be 1-dimensional")
    _need(len(p) == n, f"{quote}a{quote} and {quote}p{quote} must have same size")
    total = _kahan_sum(p)
    word = "probabilities" if legacy else "Probabilities"
    _need(not math.isnan(total), f"{word} contain NaN")
    _need(all(x >= 0 for x in p), f"{word} are not non-negative")
    _need(abs(total - 1.0) <= near, "probabilities do not sum to 1" if legacy else
          "Probabilities do not sum to 1. See Notes section of docstring for more information.")
    return p


def _weighted_unique(uniforms, p, count):
    """`count` different indices drawn by weight: draw for all that are missing, keep the
    new ones in the order they came, zero their weights, and go again."""
    found = []
    if _np is not None and count:
        p, found = _np.array(p), _np.empty((0,), "int64")
        while found.size < count:
            x = uniforms(count - found.size)
            p[found] = 0.0
            cdf = _np.cumsum(p)
            cdf /= cdf[-1]
            new = _np.searchsorted(cdf, x, side="right")
            _, first = _np.unique(new, return_index=True)
            found = _np.concatenate([found, new[_np.sort(first)]])
        return found
    p = list(p)
    while len(found) < count:
        x = uniforms(count - len(found))
        for i in found:
            p[i] = 0.0
        cdf = _cdf(p)
        found += dict.fromkeys(bisect_right(cdf, u) for u in x)
    return found


# ---------------------------------------------------------------------------
# drawing many

# What a parameter has to be. Each: what NumPy asks of a number, and of every number of an array, with what it says then; and
# two bounds that make the rest needless when all numbers lie between them.
_ANY, _NOT_BELOW_0, _ABOVE_0, _UP_TO_1, _SOME_UP_TO_1, _BELOW_1, _ABOVE_1, _LAM, _AT_LEAST_1, _ABOVE_0_NUMBER = range(10)
_LARGEST_LAM = 9.223372006484771e18
_SMALLEST = 5e-324


def _rule(test, one, many=None):
    return [(test, one)], [(test, many or one)]


_WHAT = {
    _NOT_BELOW_0: (*_rule(lambda v: v != v or math.copysign(1.0, v) > 0.0, "{0} < 0"), _SMALLEST, _INF),
    _ABOVE_0: (*_rule(lambda v: not v <= 0.0, "{0} <= 0"), _SMALLEST, _INF),
    _UP_TO_1: (*_rule(lambda v: 0.0 <= v <= 1.0, "{0} < 0, {0} > 1 or {0} is NaN", "{0} < 0, {0} > 1 or {0} contains NaNs"), 0.0, 1.0),
    _SOME_UP_TO_1: (*_rule(lambda v: 0.0 < v <= 1.0, "{0} <= 0, {0} > 1 or {0} contains NaNs"), _SMALLEST, 1.0),
    _BELOW_1: (*_rule(lambda v: 0.0 <= v < 1.0, "{0} < 0, {0} >= 1 or {0} is NaN", "{0} < 0, {0} >= 1 or {0} contains NaNs"), 0.0, 1.0 - 2.0 ** -53),
    _ABOVE_1: (*_rule(lambda v: v > 1.0, "{0} <= 1 or {0} is NaN", "{0} <= 1 or {0} contains NaNs"), 1.0 + 2.0 ** -52, _INF),
    _AT_LEAST_1: (*_rule(lambda v: v >= 1.0, "{0} < 1 or {0} is NaN", "{0} < 1 or {0} contains NaNs"), 1.0, _INF),
    _ABOVE_0_NUMBER: ([(lambda v: v == v, "{0} must not be NaN"), (lambda v: v > 0.0, "{0} <= 0")],) * 2 + (_SMALLEST, _INF),
    _LAM: ([(lambda v: v >= 0.0, "{0} < 0 or {0} is NaN"), (lambda v: v <= _LARGEST_LAM, "{0} value too large")],
           [(lambda v: v <= _LARGEST_LAM, "{0} value too large"), (lambda v: v >= 0.0, "{0} < 0 or {0} contains NaNs")], 0.0, _LARGEST_LAM),
}


class _Many:
    """An array of parameters where there is no party.numpy: its numbers in row order, and its shape."""

    def __init__(self, flat, shape):
        self.flat, self.shape = flat, shape

    def tolist(self):
        return self.flat


def _parameter(x, whole):
    """A parameter as the float (or whole number) it is, or as an array of those."""
    if isinstance(x, (list, tuple)) or getattr(x, "shape", ()) != () or hasattr(x, "mask"):
        if _np is None:
            flat, shape = _flat(x)
            return _Many([(int if whole else float)(v) for v in flat], shape)
        if not whole:
            return _np.asarray(x, "float64")
        if not hasattr(x, "dtype"):
            flat, shape = _flat(x)
            return _np.array([_parameter(v, True) for v in flat], "int64").reshape(shape)
        if not _np.can_cast(x.dtype, "int64"):
            raise TypeError(f"Cannot cast array data from {x.dtype!r} to dtype('int64') according to the rule 'safe'")
        return _np.asarray(x, "int64")
    if whole:
        x = int(x)
        if not -0x8000000000000000 <= x <= 0x7FFFFFFFFFFFFFFF:
            raise OverflowError("Python int too large to convert to C long")
        return x
    value = x if x is None else float(x)
    if x is None or isinstance(x, str):
        raise TypeError(f"must be real number, not {type(x).__name__}")
    return value


def _check(v, name, what, several):
    """Raises NumPy's error when the parameter `name` is not what it has to be."""
    if what == _ANY:
        return
    one, many, low, high = _WHAT[what]
    if isinstance(v, (int, float)):
        if not low <= v <= high:
            for test, text in many if several else one:
                _need(test(v), text.format(name))
        return
    if _np is not None and (v.size == 0 or bool(((v >= low) & (v <= high)).all())):
        return
    flat = v.tolist() if _np is None else v.reshape(-1).tolist()
    for test, text in many:
        _need(all(map(test, flat)), text.format(name))


def _draws(bg, draw, size, *parameters, dtype="float64", beside=None, out=None):
    """`draw(bg, ...)` for every number of the result. Each of the parameters is (what was given, its name, what it has to
    be) and one more when it is a whole number: a number, or an array; arrays are broadcast. beside(several, ...) sees the
    parameters together. out: an array of the shape `size` that the numbers go to."""
    values = [_parameter(p[0], len(p) > 3) for p in parameters]
    several = any(not isinstance(v, (int, float)) for v in values)
    for v, p in zip(values, parameters):
        _check(v, p[1], p[2], several)
    shape = _shape(size)
    if several:
        if _np is not None and beside:
            beside(True, *values)
        sizes = [getattr(v, "shape", ()) for v in values]
        full = _broadcast_shape(*sizes) if shape is None else _broadcast_shape(shape, *sizes)
        if shape is not None and full != shape:
            raise ValueError(f"Output size {shape} is not compatible with broadcast dimensions of inputs {full}.")
        shape = full
    elif beside:
        beside(False, *values)
    if draw in _NUMBERS:
        mem = _state(bg)
        if mem is not None:
            return _drawn(mem, getattr(bg, "_mem", mem), draw, shape, dtype, values, out)
    if out is not None:
        made = _draws(bg, draw, size, *parameters, dtype=dtype)
        if out.flags.c_contiguous:
            out[...] = made
        else:
            out.T[...] = made.reshape(out.shape[::-1])      # it is filled in the order it lies in
        return out
    if not several:
        return _out([draw(bg, *values) for _ in range(_count(shape))], shape, dtype)
    columns = [[v] * _count(shape) if isinstance(v, (int, float)) else _spread(v.tolist() if _np is None else v.reshape(-1).tolist(), v.shape, shape)
               for v in values]
    rows = list(zip(*columns))
    if _np is None and beside:
        for row in rows:
            beside(True, *row)
    return _out([draw(bg, *row) for row in rows], shape, dtype)


_native = None          # set by party.numpy: the functions of _draws.py
_NUMBERS = {}           # a distribution's function here: its number there, and whether it is a legacy one


def _drawn(mem, spare, draw, shape, dtype, values, out):
    """What _draws does, done by _draws.py."""
    code, old = _NUMBERS[draw]
    if out is None:
        out = _np.empty((1,) if shape is None else shape, dtype)
    places, steps = [], []
    for v in values:
        many = not isinstance(v, (int, float))
        steps.append(8 if many else 0)
        places.append(_np.ascontiguousarray(_np.broadcast_to(v, shape)) if many else _np.array([v]))
    while len(places) < 3:
        steps.append(0)
        places.append(out)
    if out.size and old == 2:                   # in 32 bits
        _native.fill32(mem, out, code, out.size, places[0], steps[0])
    elif out.size:
        _native.fill(mem, spare, old, code, out, out.size, *places, *steps)
    return out.tolist()[0] if shape is None else out


def _values(x):
    """Array-like data as (flat values, shape, dtype name)."""
    name = getattr(getattr(x, "dtype", None), "name", None)
    flat, shape = _flat(x)
    if name is None:
        if flat and all(isinstance(v, bool) for v in flat):
            name = "bool"
        elif flat and all(isinstance(v, int) for v in flat):
            name = "int64"
        elif all(isinstance(v, (int, float)) for v in flat):
            name, flat = "float64", [float(v) for v in flat]
        else:
            name = "object"
    return flat, shape, name


def _lanes(shape, axis):
    """For each line of an array along `axis`, the flat positions of its items."""
    n, inner = shape[axis], math.prod(shape[axis + 1:])
    if n * inner == 0:
        return []
    return [range(start + i, start + i + n * inner, inner)
            for start in range(0, math.prod(shape), n * inner) for i in range(inner)]


def _axis(axis, ndim):
    if not -ndim <= axis < ndim:
        if _np is not None:
            raise _np.exceptions.AxisError(axis, ndim)
        raise IndexError(f"axis {axis} is out of bounds for array of dimension {ndim}")
    return axis % ndim


def _take(flat, shape, axis, order):
    """The array with its items along `axis` picked in `order`: (flat, shape)."""
    out = [None] * (len(flat) // max(shape[axis], 1) * len(order))
    new_shape = shape[:axis] + (len(order),) + shape[axis + 1:]
    for src, dst in zip(_lanes(shape, axis), _lanes(new_shape, axis)):
        for i, k in zip(dst, order):
            out[i] = flat[src[k]]
    return out, new_shape


def _picked(flat, shape, name, axis, idx, picked):
    """The answer of a choice: the places themselves, or what is there."""
    if flat is None:
        if _np is None or not isinstance(idx, _np.ndarray):
            return _out(idx, picked, name)
        return int(idx[0]) if picked is None else idx.reshape(picked)
    if _np is None:
        flat, _ = _take(flat, shape, axis, idx)
        return _out(flat, shape[:axis] + (picked or ()) + shape[axis + 1:] or None, name)
    if picked is None:
        return flat[(slice(None),) * axis + (int(idx[0]),)]
    if picked == () and flat.ndim == 1:
        return flat[int(idx[0]):][:1].reshape(()).copy()
    return flat.take(_np.asarray(idx, "int64").reshape(picked), axis) if flat.dtype.names is None and flat.dtype.kind != "O" \
        else flat[(slice(None),) * axis + (_np.asarray(idx, "int64").reshape(picked),)]


def _some(x):
    return bool(x.any()) if hasattr(x, "any") else bool(x)


def _in_order(several, left, mode, right):
    _need(not _some(left > mode), "left > mode")
    _need(not _some(mode > right), "mode > right")
    _need(not _some(left == right), "left == right")


def _enough_balls(several, good, bad, sample):
    _need(not _some(good + bad < sample), "ngood + nbad < nsample")


def _balls(several, good, bad, sample):
    _need(not _some(good >= 1000000000) and not _some(bad >= 1000000000), "both ngood and nbad must be less than 1000000000")
    _enough_balls(several, good, bad, sample)


def _not_too_many(several, n, p):
    """For the negative binomial: no poisson number larger than there can be."""
    root = math.sqrt(n) if isinstance(n, (int, float)) else _np.sqrt(n)
    _need(not _some((1.0 - p) / p * (n + 10.0 * root) > _LARGEST_LAM), "n too large or p too small, see Generator.negative_binomial Notes")


def _whole_range(several, low, high):
    """For RandomState.uniform."""
    span = high - low
    if _some(span != span) or _some(abs(span) == _INF):
        raise OverflowError("Range exceeds valid bounds")


def _range(several, low, high):
    span = high - low
    if _some(span != span) or _some(abs(span) == _INF):
        raise OverflowError("Range exceeds valid bounds" if several else "high - low range exceeds valid bounds")
    _need(not _some(span < 0.0 if _np is None and several else _np.signbit(span) if several else math.copysign(1.0, span) < 0.0), "high - low < 0")


class _Named:
    """What Generator and RandomState are printed as."""

    def __str__(self):
        return f"{type(self).__name__}({type(self._bit_generator).__name__})"

    def __repr__(self):
        return f"{self} at 0x{id(self):X}"


class Generator(_Named):
    """NumPy's Generator: what default_rng() returns."""

    _poisson_lam_max = _LARGEST_LAM

    def __init__(self, bit_generator):
        if isinstance(bit_generator, type):
            raise ValueError("Invalid bit generator. The bit generator must be instantiated.")
        if not hasattr(bit_generator, "next_uint64"):
            raise AttributeError(f"'{type(bit_generator).__name__}' object is not a bit generator")
        self.bit_generator = self._bit_generator = bit_generator
        _ready()

    def __reduce__(self):
        return _unpickled_generator, (self.bit_generator,), None

    def __getstate__(self):
        return None

    def __setstate__(self, state):
        if isinstance(state, dict):             # out of a pickle of an older NumPy
            self.bit_generator.state = state

    def spawn(self, n_children):
        """n_children new generators, independent of this one and of each other."""
        return [type(self)(bg) for bg in self.bit_generator.spawn(n_children)]

    # -- uniform floats, whole numbers, bytes

    def random(self, size=None, dtype="float64", out=None):
        """Floats in [0, 1)."""
        return self._standard(size, dtype, out, _even, _float32, "random")

    def uniform(self, low=0.0, high=1.0, size=None):
        """Floats from low up to high."""
        return _draws(self.bit_generator, _uniform, size, (low, "low", _ANY), (high, "high", _ANY), beside=_range)

    def integers(self, low, high=None, size=None, dtype="int64", endpoint=False):
        """Whole numbers from low up to high, high itself only with endpoint=True."""
        if high is None:
            return _integers(self.bit_generator, 0, low, size, dtype, endpoint, masked=False, alone=True)
        return _integers(self.bit_generator, low, high, size, dtype, endpoint, masked=False)

    def bytes(self, length):
        """So many random bytes."""
        return _random_bytes(self.bit_generator.next_uint32, length)

    # -- picking and reordering

    def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
        """Items of `a` (or of range(a)) picked at random, by the weights p when given."""
        bg = self.bit_generator
        a = _whole(a)
        picked = _shape(size)
        count = _count(picked)
        if isinstance(a, int):
            flat, shape, name, pop = None, (), "int64", a
            _need(pop > 0 or count == 0, "a must be a positive integer unless no samples are taken")
        elif _np is not None:
            flat = _np.asarray(a)
            shape, name = flat.shape, None
            _need(shape, f"a must be a sequence or an integer, not {type(a)}")
            axis = _axis(axis, len(shape))
            pop = shape[axis]
            _need(pop > 0 or count == 0, "a cannot be empty unless no samples are taken")
        else:
            flat, shape, name = _values(a)
            _need(shape, f"a must be a sequence or an integer, not {type(a)}")
            axis = _axis(axis, len(shape))
            pop = shape[axis]
            _need(pop > 0 or count == 0, "a cannot be empty unless no samples are taken")
        if p is not None:
            p = _weights(p, pop)
        if replace:
            if p is not None:
                if _np is not None and count > 1:
                    idx = _np.searchsorted(_np.array(_cdf(p)), self.random(count), side="right")
                else:
                    cdf = _cdf(p)
                    idx = [bisect_right(cdf, bg.next_double()) for _ in range(count)]
            elif _np is not None and count > 1:
                idx = self.integers(0, pop, count)
            else:
                idx = [_bounded64(bg, pop - 1) for _ in range(count)]
        else:
            _need(count <= pop, "Cannot take a larger sample than population when replace is False")
            mem = _state(bg)
            if p is not None:
                _need(sum(x > 0 for x in p) >= count, "Fewer non-zero entries in p than size")
                idx = _weighted_unique(lambda n: [bg.next_double() for _ in range(n)] if _np is None else self.random(n), p, count)
            elif pop > 10000 and count > pop // (50 if shuffle else 20):
                idx = _order(bg, pop, _bounded64, max(pop - count, 1))[pop - count:]      # only the tail that is taken is shuffled
            elif mem is not None and count and pop <= _M32:
                idx = _np.empty((count,), "int64")
                _native.pick(mem, idx, count, pop, bool(shuffle))
            else:
                idx, seen = [], set()           # Floyd's algorithm
                for j in range(pop - count, pop):
                    value = _bounded64(bg, j)
                    if value in seen:
                        value = j
                    seen.add(value)
                    idx.append(value)
                if shuffle:
                    for i in range(count - 1, 0, -1):
                        j = _bounded64(bg, i)
                        idx[i], idx[j] = idx[j], idx[i]
        return _picked(flat, shape, name, axis, idx, picked)

    def shuffle(self, x, axis=0):
        """Reorder an array along `axis`, or a list, in place."""
        _shuffle(self.bit_generator, x, axis)

    def permutation(self, x, axis=0):
        """A shuffled copy of x along `axis`, or the numbers below x shuffled."""
        return _permutation(self.bit_generator, x, axis, None)

    def permuted(self, x, *, axis=None, out=None):
        """A copy of x with every line along `axis` shuffled on its own (all of x when axis is None)."""
        bg = self.bit_generator
        if _np is None:
            flat, shape, name = _values(x)
            flat = list(flat)
            for lane in [range(len(flat))] if axis is None else _lanes(shape, _axis(axis, len(shape))):
                line = [flat[i] for i in lane]
                _shuffle(bg, line)
                for i, v in zip(lane, line):
                    flat[i] = v
            return _out(flat, shape, name)
        x = _np.asarray(x)
        if out is not None:
            if not isinstance(out, _np.ndarray):
                raise TypeError("out must be a numpy array")
            _need(out.shape == x.shape, "out must have the same shape as x")
            if not _np.can_cast(x.dtype, out.dtype):
                raise TypeError(f"Cannot cast array data from {x.dtype!r} to {out.dtype!r} according to the rule 'safe'")
            _need(out.flags.writeable, "array is read-only")
        if x.ndim == 0:
            raise TypeError("len() of unsized object")
        lanes = x.reshape(-1) if axis is None else _np.moveaxis(x, _axis(axis, x.ndim), -1)
        n = lanes.shape[-1]
        count = lanes.size // n if n else 0
        mem = _state(bg)
        if count and n > 1:
            if mem is None:
                order = _np.stack([_order(bg, n) for _ in range(count)]).reshape(lanes.shape)
            else:
                order = _np.empty(lanes.shape, "int64")
                _native.mix(mem, order, count, n, 1, 0, 1)
            lanes = _np.take_along_axis(lanes, order, -1)
        done = lanes.reshape(x.shape) if axis is None else _np.moveaxis(lanes, -1, axis)
        if out is None:
            return _np.array(done)
        out[...] = done
        return out

    # -- the distributions

    def standard_normal(self, size=None, dtype="float64", out=None):
        """Normal numbers around 0, of width 1."""
        return self._standard(size, dtype, out, _std_normal, _std_normal_f, "standard_normal")

    def standard_exponential(self, size=None, dtype="float64", method="zig", out=None):
        """Exponential numbers of scale 1, by the ziggurat or (method="inv") by the logarithm."""
        if method == "zig":
            return self._standard(size, dtype, out, _std_exponential, _std_exponential_f, "standard_exponential")
        return self._standard(size, dtype, out, _std_exponential_inv, _std_exponential_inv_f, "standard_exponential")

    def _standard(self, size, dtype, out, draw64, draw32, what, *parameters):
        """The distributions that also come as 32-bit floats and into an array that is there."""
        name = _dtype_name(dtype)
        if name not in ("float64", "float32") or not getattr(dtype, "isnative", True) or isinstance(dtype, str) and dtype[:1] == ">":
            raise TypeError(f"Unsupported dtype {dtype!r} for {what}" if _np is None else f"Unsupported dtype {_np.dtype(dtype)!r} for {what}")
        if out is None:
            return _draws(self.bit_generator, draw64 if name == "float64" else draw32, size, *parameters, dtype=name)
        if not isinstance(out, _np.ndarray) or not (out.flags.c_contiguous or out.flags.f_contiguous and not parameters) or not out.flags.writeable or not out.dtype.isnative:
            raise ValueError(f"Supplied output array must be {'C-' if parameters else ''}contiguous, writable, aligned, and in machine byte-order.")
        if out.dtype.name != name:
            raise TypeError(f"Supplied output array has the wrong type. Expected {name}, got {out.dtype.name}")
        _need(size is None or _shape(size) == out.shape, "size must match out.shape when used together")
        return _draws(self.bit_generator, draw64 if name == "float64" else draw32, out.shape, *parameters, dtype=name, out=out)

    def standard_gamma(self, shape, size=None, dtype="float64", out=None):
        """Gamma numbers of scale 1."""
        return self._standard(size, dtype, out, _std_gamma, _std_gamma_f, "standard_gamma", (shape, "shape", _NOT_BELOW_0))

    def normal(self, loc=0.0, scale=1.0, size=None):
        """The bell curve around loc, as wide as scale."""
        return _draws(self.bit_generator, _normal, size, (loc, "loc", _ANY), (scale, "scale", _NOT_BELOW_0))

    def exponential(self, scale=1.0, size=None):
        """The time to the next of events that come at random, `scale` apart on average."""
        return _draws(self.bit_generator, _exponential, size, (scale, "scale", _NOT_BELOW_0))

    def gamma(self, shape, scale=1.0, size=None):
        """The time to the `shape`-th of events that come at random, `scale` apart on average."""
        return _draws(self.bit_generator, _gamma, size, (shape, "shape", _NOT_BELOW_0), (scale, "scale", _NOT_BELOW_0))

    def beta(self, a, b, size=None):
        """Shares from 0 to 1: of a gamma number in the sum of it and another."""
        return _draws(self.bit_generator, _beta, size, (a, "a", _ABOVE_0), (b, "b", _ABOVE_0))

    def chisquare(self, df, size=None):
        """The sum of the squares of df normal numbers."""
        return _draws(self.bit_generator, _chisquare, size, (df, "df", _ABOVE_0))

    def f(self, dfnum, dfden, size=None):
        """The ratio of two chisquare numbers, each over its degrees of freedom."""
        return _draws(self.bit_generator, _f, size, (dfnum, "dfnum", _ABOVE_0), (dfden, "dfden", _ABOVE_0))

    def noncentral_chisquare(self, df, nonc, size=None):
        """The sum of the squares of df normal numbers that lie around other places than 0."""
        return _draws(self.bit_generator, _noncentral_chisquare, size, (df, "df", _ABOVE_0), (nonc, "nonc", _NOT_BELOW_0))

    def noncentral_f(self, dfnum, dfden, nonc, size=None):
        """The f distribution with a noncentral chisquare above."""
        return _draws(self.bit_generator, _noncentral_f, size,
                      (dfnum, "dfnum", _ABOVE_0), (dfden, "dfden", _ABOVE_0), (nonc, "nonc", _NOT_BELOW_0))

    def standard_cauchy(self, size=None):
        """The ratio of two normal numbers."""
        return _draws(self.bit_generator, _std_cauchy, size)

    def standard_t(self, df, size=None):
        """Student's t with df degrees of freedom."""
        return _draws(self.bit_generator, _std_t, size, (df, "df", _ABOVE_0))

    def vonmises(self, mu, kappa, size=None):
        """Angles from -pi to pi around mu, the closer the larger kappa is."""
        return _draws(self.bit_generator, _vonmises, size, (mu, "mu", _ANY), (kappa, "kappa", _NOT_BELOW_0))

    def pareto(self, a, size=None):
        """Pareto's distribution, from 0 on (also called Lomax's)."""
        return _draws(self.bit_generator, _pareto, size, (a, "a", _ABOVE_0))

    def weibull(self, a, size=None):
        """Weibull's distribution with the shape a."""
        return _draws(self.bit_generator, _weibull, size, (a, "a", _NOT_BELOW_0))

    def power(self, a, size=None):
        """From 0 to 1, the density growing with the power a - 1."""
        return _draws(self.bit_generator, _power, size, (a, "a", _ABOVE_0))

    def laplace(self, loc=0.0, scale=1.0, size=None):
        """An exponential number to either side of loc."""
        return _draws(self.bit_generator, _laplace, size, (loc, "loc", _ANY), (scale, "scale", _NOT_BELOW_0))

    def gumbel(self, loc=0.0, scale=1.0, size=None):
        """The largest of many numbers, as Gumbel has it."""
        return _draws(self.bit_generator, _gumbel, size, (loc, "loc", _ANY), (scale, "scale", _NOT_BELOW_0))

    def logistic(self, loc=0.0, scale=1.0, size=None):
        """The logistic distribution around loc."""
        return _draws(self.bit_generator, _logistic, size, (loc, "loc", _ANY), (scale, "scale", _NOT_BELOW_0))

    def lognormal(self, mean=0.0, sigma=1.0, size=None):
        """exp of normal numbers."""
        return _draws(self.bit_generator, _lognormal, size, (mean, "mean", _ANY), (sigma, "sigma", _NOT_BELOW_0))

    def rayleigh(self, scale=1.0, size=None):
        """How far from 0 a point in the plane is whose two coordinates are normal numbers."""
        return _draws(self.bit_generator, _rayleigh, size, (scale, "scale", _NOT_BELOW_0))

    def wald(self, mean, scale, size=None):
        """The inverse Gaussian: when a walk at random that drifts first comes by."""
        return _draws(self.bit_generator, _wald, size, (mean, "mean", _ABOVE_0), (scale, "scale", _ABOVE_0))

    def triangular(self, left, mode, right, size=None):
        """From left to right, the density a triangle with its top at mode."""
        return _draws(self.bit_generator, _triangular, size,
                      (left, "left", _ANY), (mode, "mode", _ANY), (right, "right", _ANY), beside=_in_order)

    def binomial(self, n, p, size=None):
        """How often something of chance p happens in n trials."""
        return _draws(self.bit_generator, _binomial, size, (n, "n", _NOT_BELOW_0, int), (p, "p", _UP_TO_1), dtype="int64")

    def negative_binomial(self, n, p, size=None):
        """How many trials fail before the n-th that does not."""
        return _draws(self.bit_generator, _negative_binomial, size,
                      (n, "n", _ABOVE_0_NUMBER), (p, "p", _SOME_UP_TO_1), dtype="int64", beside=_not_too_many)

    def poisson(self, lam=1.0, size=None):
        """How many events come in a time in which lam come on average."""
        return _draws(self.bit_generator, _poisson, size, (lam, "lam", _LAM), dtype="int64")

    def zipf(self, a, size=None):
        """Whole numbers from 1, the chance of k as k to the power -a."""
        return _draws(self.bit_generator, _zipf, size, (a, "a", _ABOVE_1), dtype="int64")

    def geometric(self, p, size=None):
        """How many trials it takes to the first that works, each with the chance p."""
        return _draws(self.bit_generator, _geometric, size, (p, "p", _SOME_UP_TO_1), dtype="int64")

    def hypergeometric(self, ngood, nbad, nsample, size=None):
        """How many good ones are among nsample balls out of an urn."""
        return _draws(self.bit_generator, _hypergeometric, size,
                      (ngood, "ngood", _NOT_BELOW_0, int), (nbad, "nbad", _NOT_BELOW_0, int), (nsample, "nsample", _NOT_BELOW_0, int), dtype="int64", beside=_balls)

    def logseries(self, p, size=None):
        """Whole numbers from 1, the chance of k as p to the power k over k."""
        return _draws(self.bit_generator, _logseries, size, (p, "p", _BELOW_1), dtype="int64")

    def multinomial(self, n, pvals, size=None):
        """Counts of n trials over outcomes with the chances pvals: one row of counts for each number of the size."""
        return _multinomials(self.bit_generator, n, pvals, size, _binomial)

    def dirichlet(self, alpha, size=None):
        """Rows of shares that sum to 1: gamma numbers scaled by their sum, or, when every alpha is small, a stick that is
        broken by betas."""
        return _dirichlets(self.bit_generator, alpha, size, _std_gamma)

    def multivariate_normal(self, mean, cov, size=None, check_valid="warn", tol=1e-8, *, method="svd"):
        """Rows of normal numbers around `mean` that go together as the matrix `cov` says."""
        return _multivariate_normals(self, mean, cov, size, check_valid, tol, method)

    def multivariate_hypergeometric(self, colors, nsample, size=None, method="marginals"):
        """How many of each color there are among nsample balls out of an urn with so many of each."""
        return _urns(self.bit_generator, colors, nsample, size, method)


def default_rng(seed=None):
    """A Generator on PCG64 seeded with `seed` (or on the bit generator given)."""
    if isinstance(seed, Generator):
        return seed
    if isinstance(seed, RandomState):
        return Generator(seed._bit_generator)
    if isinstance(seed, BitGenerator):
        return Generator(seed)
    return Generator(PCG64(seed))


# ---------------------------------------------------------------------------
# the legacy RandomState and the module-level functions on one shared instance

def _again(bit_generator="MT19937"):
    """A RandomState out of a pickle."""
    return RandomState(_unpickled_bits(bit_generator) if isinstance(bit_generator, str) else bit_generator)


class _Legacy:
    """A bit generator together with the spare normal number the legacy polar method keeps."""

    def __init__(self, bit_generator):
        _ready()
        self.bit_generator = bit_generator
        mem = getattr(bit_generator, "_mem", None) or b""
        self._mem = mem if len(mem) == 2544 else bytearray(2544)
        self.next_double = bit_generator.next_double
        self.next_uint32 = bit_generator.next_uint32
        self.next_uint64 = bit_generator.next_uint64
        self.has_gauss = 0
        self.gauss = 0.0


class RandomState(_Named):
    """NumPy's legacy RandomState: the Mersenne Twister and the pre-1.17 algorithms."""

    _poisson_lam_max = _LARGEST_LAM

    def __init__(self, seed=None):
        if isinstance(seed, BitGenerator):
            self._bit_generator = seed
        else:
            self._bit_generator = MT19937()
            if seed is not None:
                self._bit_generator._legacy_seeding(seed)
        self.bit_generator = self._bit_generator
        self._aug = _Legacy(self._bit_generator)

    def __getstate__(self):
        return self.get_state(legacy=False)

    def __setstate__(self, state):
        self.set_state(state)

    def __reduce__(self):
        return _again, (self._bit_generator,), self.get_state(legacy=False)

    def seed(self, seed=None):
        """Start the stream again from `seed` (from fresh entropy when it is None)."""
        if not isinstance(self._bit_generator, MT19937):
            raise TypeError("can only re-seed a MT19937 BitGenerator")
        self._bit_generator._legacy_seeding(seed)
        self._aug.has_gauss, self._aug.gauss = 0, 0.0

    def get_state(self, legacy=True):
        """The state as NumPy's tuple ('MT19937', key, pos, has_gauss, cached_gaussian), or as its
        dict. The key is a plain list of 624 ints."""
        state = self._bit_generator.state
        if legacy and not isinstance(self._bit_generator, MT19937):
            warnings.warn("get_state and legacy can only be used with the MT19937 BitGenerator. To silence this warning, "
                          "set `legacy` to False.", RuntimeWarning, stacklevel=2)
            legacy = False
        if legacy:
            return ("MT19937", state["state"]["key"], state["state"]["pos"], self._aug.has_gauss, self._aug.gauss)
        return {**state, "has_gauss": self._aug.has_gauss, "gauss": self._aug.gauss}

    def set_state(self, state):
        if not isinstance(state, dict):
            if not isinstance(state, (tuple, list)):
                raise TypeError("state must be a dict or a tuple.")
            _need(state[0] == "MT19937", "set_state can only be used with legacy MT19937 state instances.")
            spare = {"has_gauss": state[3], "gauss": state[4]} if len(state) > 3 else {}
            state = {"bit_generator": state[0], "state": {"key": state[1], "pos": state[2]}, **spare}
        _need("bit_generator" in state and "state" in state, "state dictionary is not valid.")
        self._bit_generator.state = state
        self._aug.has_gauss, self._aug.gauss = int(state.get("has_gauss", 0)), float(state.get("gauss", 0.0))

    # -- uniform floats, whole numbers, bytes

    def random_sample(self, size=None):
        """Floats in [0, 1)."""
        shape = _shape(size)
        return _out([self._aug.next_double() for _ in range(_count(shape))], shape, "float64")

    random = random_sample

    def rand(self, *shape):
        return self.random_sample(shape or None)

    def randn(self, *shape):
        return self.standard_normal(shape or None)

    def uniform(self, low=0.0, high=1.0, size=None):
        """Floats from low up to high."""
        return _draws(self._aug, _legacy_uniform, size, (low, "low", _ANY), (high, "high", _ANY), beside=_whole_range)

    def randint(self, low, high=None, size=None, dtype=int):
        """Whole numbers from low up to, not including, high."""
        if high is None:
            return _integers(self._aug, 0, low, size, dtype, closed=False, masked=True, alone=True)
        return _integers(self._aug, low, high, size, dtype, closed=False, masked=True)

    def random_integers(self, low, high=None, size=None):
        """Whole numbers from low up to and including high (from 1 when only one bound is given)."""
        if high is None:
            warnings.warn(f"This function is deprecated. Please call randint(1, {low} + 1) instead", DeprecationWarning, stacklevel=2)
            low, high = 1, low
        else:
            warnings.warn(f"This function is deprecated. Please call randint({low}, {high} + 1) instead", DeprecationWarning, stacklevel=2)
        return self.randint(low, int(high) + 1, size, dtype="int64")

    def bytes(self, length):
        return _random_bytes(self._aug.next_uint32, length)

    # -- picking and reordering

    def choice(self, a, size=None, replace=True, p=None):
        """Items of a one-dimensional `a` (or of range(a)) picked at random, by the weights p when given."""
        aug = self._aug
        a = _whole(a)
        picked = _shape(size)
        count = _count(picked)
        if isinstance(a, int):
            flat, shape, name, pop = None, (), "int64", a
            _need(pop > 0 or count == 0, "a must be greater than 0 unless no samples are taken")
        else:
            if _np is None:
                flat, shape, name = _values(a)
            else:
                flat, name = _np.asarray(a), None
                shape = flat.shape
            _need(shape, "a must be 1-dimensional or an integer")
            _need(len(shape) == 1, "a must be 1-dimensional")
            pop = shape[0]
            _need(pop > 0 or count == 0, "'a' cannot be empty unless no samples are taken")
        if p is not None:
            p = _weights(p, pop, True)
        if replace:
            if p is not None:
                if _np is not None and count > 1:
                    idx = _np.searchsorted(_np.array(_cdf(p)), self.random_sample(count), side="right")
                else:
                    cdf = _cdf(p)
                    idx = [bisect_right(cdf, aug.next_double()) for _ in range(count)]
            elif _np is not None and count > 1:
                idx = self.randint(0, pop, count)
            else:
                idx = [_bounded64(aug, pop - 1, True) for _ in range(count)]
        else:
            _need(count <= pop, "Cannot take a larger sample than population when 'replace=False'")
            if p is not None:
                _need(sum(x > 0 for x in p) >= count, "Fewer non-zero entries in p than size")
                idx = _weighted_unique(lambda n: [aug.next_double() for _ in range(n)] if _np is None else self.random_sample(n), p, count)
            else:
                idx = _order(aug, pop)[:count]
        return _picked(flat, shape, name, 0, idx, picked)

    def shuffle(self, x):
        """Reorder an array or a list in place (its rows, when it has rows)."""
        _shuffle(self._aug, x)

    def permutation(self, x):
        """A copy of x with its items (its rows) shuffled, or the numbers below x shuffled."""
        return _permutation(self._aug, x, 0, "x must be an integer or at least 1-dimensional")

    # -- the distributions

    def standard_normal(self, size=None):
        """Normal numbers around 0, of width 1."""
        return _draws(self._aug, _legacy_gauss, size)

    def standard_exponential(self, size=None):
        """Exponential numbers of scale 1."""
        return _draws(self._aug, _legacy_std_exponential, size)

    def standard_gamma(self, shape, size=None):
        """Gamma numbers of scale 1."""
        return _draws(self._aug, _legacy_std_gamma, size, (shape, "shape", _NOT_BELOW_0))

    def normal(self, loc=0.0, scale=1.0, size=None):
        """The bell curve around loc, as wide as scale."""
        return _draws(self._aug, _legacy_normal, size, (loc, "loc", _ANY), (scale, "scale", _NOT_BELOW_0))

    def exponential(self, scale=1.0, size=None):
        """The time to the next of events that come at random, `scale` apart on average."""
        return _draws(self._aug, _legacy_exponential, size, (scale, "scale", _NOT_BELOW_0))

    def gamma(self, shape, scale=1.0, size=None):
        """The time to the `shape`-th of events that come at random, `scale` apart on average."""
        return _draws(self._aug, _legacy_gamma, size, (shape, "shape", _NOT_BELOW_0), (scale, "scale", _NOT_BELOW_0))

    def beta(self, a, b, size=None):
        """Shares from 0 to 1: of a gamma number in the sum of it and another."""
        return _draws(self._aug, _legacy_beta, size, (a, "a", _ABOVE_0), (b, "b", _ABOVE_0))

    def chisquare(self, df, size=None):
        """The sum of the squares of df normal numbers."""
        return _draws(self._aug, _legacy_chisquare, size, (df, "df", _ABOVE_0))

    def f(self, dfnum, dfden, size=None):
        """The ratio of two chisquare numbers, each over its degrees of freedom."""
        return _draws(self._aug, _legacy_f, size, (dfnum, "dfnum", _ABOVE_0), (dfden, "dfden", _ABOVE_0))

    def noncentral_chisquare(self, df, nonc, size=None):
        """The sum of the squares of df normal numbers that lie around other places than 0."""
        return _draws(self._aug, _legacy_noncentral_chisquare, size, (df, "df", _ABOVE_0), (nonc, "nonc", _NOT_BELOW_0))

    def noncentral_f(self, dfnum, dfden, nonc, size=None):
        """The f distribution with a noncentral chisquare above."""
        return _draws(self._aug, _legacy_noncentral_f, size,
                      (dfnum, "dfnum", _ABOVE_0), (dfden, "dfden", _ABOVE_0), (nonc, "nonc", _NOT_BELOW_0))

    def standard_cauchy(self, size=None):
        """The ratio of two normal numbers."""
        return _draws(self._aug, _legacy_std_cauchy, size)

    def standard_t(self, df, size=None):
        """Student's t with df degrees of freedom."""
        return _draws(self._aug, _legacy_std_t, size, (df, "df", _ABOVE_0))

    def vonmises(self, mu, kappa, size=None):
        """Angles from -pi to pi around mu, the closer the larger kappa is."""
        return _draws(self._aug, _legacy_vonmises, size, (mu, "mu", _ANY), (kappa, "kappa", _NOT_BELOW_0))

    def pareto(self, a, size=None):
        """Pareto's distribution, from 0 on (also called Lomax's)."""
        return _draws(self._aug, _legacy_pareto, size, (a, "a", _ABOVE_0))

    def weibull(self, a, size=None):
        """Weibull's distribution with the shape a."""
        return _draws(self._aug, _legacy_weibull, size, (a, "a", _NOT_BELOW_0))

    def power(self, a, size=None):
        """From 0 to 1, the density growing with the power a - 1."""
        return _draws(self._aug, _legacy_power, size, (a, "a", _ABOVE_0))

    def laplace(self, loc=0.0, scale=1.0, size=None):
        """An exponential number to either side of loc."""
        return _draws(self._aug, _legacy_laplace, size, (loc, "loc", _ANY), (scale, "scale", _NOT_BELOW_0))

    def gumbel(self, loc=0.0, scale=1.0, size=None):
        """The largest of many numbers, as Gumbel has it."""
        return _draws(self._aug, _legacy_gumbel, size, (loc, "loc", _ANY), (scale, "scale", _NOT_BELOW_0))

    def logistic(self, loc=0.0, scale=1.0, size=None):
        """The logistic distribution around loc."""
        return _draws(self._aug, _legacy_logistic, size, (loc, "loc", _ANY), (scale, "scale", _NOT_BELOW_0))

    def lognormal(self, mean=0.0, sigma=1.0, size=None):
        """exp of normal numbers."""
        return _draws(self._aug, _legacy_lognormal, size, (mean, "mean", _ANY), (sigma, "sigma", _NOT_BELOW_0))

    def rayleigh(self, scale=1.0, size=None):
        """How far from 0 a point in the plane is whose two coordinates are normal numbers."""
        return _draws(self._aug, _legacy_rayleigh, size, (scale, "scale", _NOT_BELOW_0))

    def wald(self, mean, scale, size=None):
        """The inverse Gaussian: when a walk at random that drifts first comes by."""
        return _draws(self._aug, _legacy_wald, size, (mean, "mean", _ABOVE_0), (scale, "scale", _ABOVE_0))

    def triangular(self, left, mode, right, size=None):
        """From left to right, the density a triangle with its top at mode."""
        return _draws(self._aug, _legacy_triangular, size,
                      (left, "left", _ANY), (mode, "mode", _ANY), (right, "right", _ANY), beside=_in_order)

    def binomial(self, n, p, size=None):
        """How often something of chance p happens in n trials."""
        return _draws(self._aug, _legacy_binomial, size, (n, "n", _NOT_BELOW_0, int), (p, "p", _UP_TO_1), dtype="int64")

    def negative_binomial(self, n, p, size=None):
        """How many trials fail before the n-th that does not."""
        return _draws(self._aug, _legacy_negative_binomial, size, (n, "n", _ABOVE_0), (p, "p", _UP_TO_1), dtype="int64")

    def poisson(self, lam=1.0, size=None):
        """How many events come in a time in which lam come on average."""
        return _draws(self._aug, _legacy_poisson, size, (lam, "lam", _LAM), dtype="int64")

    def zipf(self, a, size=None):
        """Whole numbers from 1, the chance of k as k to the power -a."""
        return _draws(self._aug, _legacy_zipf, size, (a, "a", _ABOVE_1), dtype="int64")

    def geometric(self, p, size=None):
        """How many trials it takes to the first that works, each with the chance p."""
        return _draws(self._aug, _legacy_geometric, size, (p, "p", _SOME_UP_TO_1), dtype="int64")

    def hypergeometric(self, ngood, nbad, nsample, size=None):
        """How many good ones are among nsample balls out of an urn."""
        return _draws(self._aug, _legacy_hypergeometric, size,
                      (ngood, "ngood", _NOT_BELOW_0, int), (nbad, "nbad", _NOT_BELOW_0, int), (nsample, "nsample", _AT_LEAST_1, int), dtype="int64", beside=_enough_balls)

    def logseries(self, p, size=None):
        """Whole numbers from 1, the chance of k as p to the power k over k."""
        return _draws(self._aug, _legacy_logseries, size, (p, "p", _BELOW_1), dtype="int64")

    def multinomial(self, n, pvals, size=None):
        """Counts of n trials over outcomes with the chances pvals: one row of counts for each number of the size."""
        return _multinomials(self._aug, n, pvals, size, _legacy_binomial)

    def dirichlet(self, alpha, size=None):
        """Rows of shares that sum to 1: gamma numbers over their sum."""
        return _dirichlets(self._aug, alpha, size, _legacy_std_gamma)

    def multivariate_normal(self, mean, cov, size=None, check_valid="warn", tol=1e-8):
        """Rows of normal numbers around `mean` that go together as the matrix `cov` says."""
        return _multivariate_normals(self, mean, cov, size, check_valid, tol, None)

    def tomaxint(self, size=None):
        """Whole numbers from 0 to the largest there is, 2**63 - 1."""
        shape = _shape(size)
        mem = _state(self._aug)
        if mem is not None and shape is not None:
            out = _np.empty(shape, "uint64")
            if out.size:
                _native.words(mem, out, out.size, 64)
            return _np.asarray(out >> 1, "int64")
        return _out([self._aug.next_uint64() >> 1 for _ in range(_count(shape))], shape, "int64")


# numpy.random's functions are the methods of one RandomState. It is made when the first of them is asked for.
_FUNCTIONS = """beta binomial bytes chisquare choice dirichlet exponential f gamma geometric get_state gumbel hypergeometric laplace
logistic lognormal logseries multinomial multivariate_normal negative_binomial noncentral_chisquare noncentral_f normal pareto
permutation poisson power rand randint randn random random_integers random_sample rayleigh set_state shuffle standard_cauchy
standard_exponential standard_gamma standard_normal standard_t triangular uniform vonmises wald weibull zipf""".split()

__all__ = sorted(_FUNCTIONS + ["ranf", "sample", "seed"]) + ["Generator", "RandomState", "SeedSequence", "MT19937", "Philox", "PCG64", "PCG64DXSM",
                                                             "SFC64", "default_rng", "BitGenerator"]


# NumPy's modules below numpy.random, for who looks there: the names, and what they are here
_MODULES = {
    "mtrand": "_rand RandomState ranf sample seed get_bit_generator set_bit_generator " + " ".join(_FUNCTIONS),
    "bit_generator": "BitGenerator SeedSequence ISeedSequence ISpawnableSeedSequence SeedlessSeedSequence",
    "_generator": "Generator default_rng", "_mt19937": "MT19937", "_pcg64": "PCG64 PCG64DXSM", "_philox": "Philox", "_sfc64": "SFC64",
    "_common": "interface=_Interface",
    "_pickle": "__generator_ctor=_unpickled_generator __bit_generator_ctor=_unpickled_bits __randomstate_ctor=_again",
}


def _unpickled_bits(which="MT19937"):
    return _new_generator(globals()[which] if isinstance(which, str) else which)


def _unpickled_generator(bit_generator="MT19937", make=_unpickled_bits):
    return Generator(make(bit_generator) if isinstance(bit_generator, str) else bit_generator)


def _share():
    """Makes that RandomState, and its methods the functions of this module."""
    shared = RandomState()
    for name in _FUNCTIONS:
        globals()[name] = getattr(shared, name)
    globals()["_rand"] = shared


def __getattr__(name):
    if name in _FUNCTIONS or name == "_rand":
        _share()
        return globals()[name]
    if name in _MODULES:
        module = types.ModuleType(f"{__name__}.{name}")
        for each in _MODULES[name].split():
            each, _, here = each.partition("=")
            setattr(module, each, _of_shared(here or each))
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_FUNCTIONS, *_MODULES})


def _of_shared(name):
    return globals().get(name) or __getattr__(name)


def ranf(*args, **kwargs):
    """The same as random_sample."""
    return _of_shared("random_sample")(*args, **kwargs)


def sample(*args, **kwargs):
    """The same as random_sample."""
    return _of_shared("random_sample")(*args, **kwargs)


def seed(seed=None):
    """Start the stream of this module's functions again from `seed`."""
    shared = _of_shared("_rand")
    if isinstance(shared._bit_generator, MT19937):
        shared.seed(seed)
    else:                                       # another kind: as a new one with that seed would be
        shared._bit_generator.state = type(shared._bit_generator)(seed).state
        shared._aug.has_gauss, shared._aug.gauss = 0, 0.0


def get_bit_generator():
    """The bit generator behind this module's functions."""
    return _of_shared("_rand")._bit_generator


def set_bit_generator(bitgen):
    """Puts another bit generator behind this module's functions."""
    shared = _of_shared("_rand")
    shared.bit_generator = shared._bit_generator = bitgen
    shared._aug = _Legacy(bitgen)
