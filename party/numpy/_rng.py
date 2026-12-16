"""Random numbers for party.numpy: bit for bit the numbers NumPy draws.

The same seed gives the same stream as NumPy's, number for number: the seed
mixing (SeedSequence), the bit generators (PCG64, MT19937, PCG64DXSM, Philox,
SFC64), the Generator that default_rng() returns and the legacy RandomState
behind np.random.seed(). tests/numpy/rng.py holds all of it against NumPy.

Everything here is plain Python on ints and floats. A result is a flat list
in row order with a shape and a dtype name, handed to `_make`, the one hook
party.numpy sets to build its arrays; a draw with no size is a Python number.
Parameters may be numbers, nested lists or anything with tolist(), and they
broadcast as NumPy's do.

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

Not here: Generator.multivariate_normal, whose numbers depend on the LAPACK
and BLAS that NumPy is linked to, and the distributions NumPy has beyond the
ones below. Bit generator states are plain dicts and lists, not arrays.
"""
import ctypes
import ctypes.util
import base64
import math
import platform
import struct
from bisect import bisect_right
from decimal import Decimal, localcontext
from fractions import Fraction
from secrets import randbits

_make = None            # set by party.numpy: _make(flat_list, shape_tuple, dtype_name) -> array

_M32 = 0xFFFFFFFF
_M64 = 0xFFFFFFFFFFFFFFFF
_M128 = (1 << 128) - 1
_INF = math.inf


def _out(flat, shape, dtype_name):
    """A result on its way out: the number itself when there is no shape, an array otherwise."""
    if shape is None or shape == ():
        return flat[0]
    if _make is None:
        return flat, shape, dtype_name
    return _make(flat, shape, dtype_name)


# ---------------------------------------------------------------------------
# shapes, parameters and floats

def _shape(size):
    """`size` as NumPy takes it (None, a number, a tuple) as a shape, or None for one number."""
    if size is None:
        return None
    shape = tuple(int(n) for n in size) if isinstance(size, (tuple, list)) else (int(size),)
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
    out = []
    for dims in zip(*((1,) * (width - len(s)) + tuple(s) for s in shapes)):
        sizes = {n for n in dims if n != 1}
        if len(sizes) > 1:
            raise ValueError("shape mismatch: objects cannot be broadcast to a single shape")
        out.append(sizes.pop() if sizes else 1)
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
        if _broadcast_shape(full, shape) != shape:
            raise ValueError("shape mismatch: objects cannot be broadcast to a single shape")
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
    if hasattr(math, "fma"):
        return math.fma(a, b, c)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return a * b + c
    return float(Fraction(a) * Fraction(b) + Fraction(c))


_FUSE = platform.machine().lower() in ("arm64", "aarch64")


def _fused(a, b, c):
    """a * b + c where NumPy's arm64 build rounds once (and its other builds twice)."""
    return _fma(a, b, c) if _FUSE else a * b + c


def _fused32(a, b, c):
    """_fused for 32-bit floats."""
    if _FUSE:
        return _f32_exact(Fraction(a) * Fraction(b) + Fraction(c))
    return _f32(_f32(a * b) + c)


def _c_float_function(name, stand_in):
    """The C library's own 32-bit float function `name`. NumPy calls it, and its answer is
    not always the correctly rounded one (expf is a unit off for about one argument in 170),
    so only the function itself is exact. `stand_in` is used when it cannot be reached."""
    for library in (None, ctypes.util.find_library("m"), "ucrtbase"):
        try:
            function = getattr(ctypes.CDLL(library), name)
        except (OSError, AttributeError, TypeError):
            continue
        function.restype = ctypes.c_float
        function.argtypes = [ctypes.c_float]
        return function
    return stand_in


_log1pf = _c_float_function("log1pf", lambda x: _f32(math.log1p(x)))
_expf = _c_float_function("expf", lambda x: _f32(math.exp(x)))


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

def _field(at, size, name):
    """A whole number of a bit generator that lies in its memory."""
    return property(lambda self: int.from_bytes(self._mem[at:at + size], "little"),
                    lambda self, value: self._mem.__setitem__(slice(at, at + size), int(value).to_bytes(size, "little")), None, name)


class _MemoryList:
    """The 624 words of MT19937 as the list they are to the code below."""

    def __get__(self, owner, cls=None):
        return list(struct.unpack_from("<624I", owner._mem, 32))

    def __set__(self, owner, words):
        struct.pack_into("<624I", owner._mem, 32, *words)


def _with_memory(which, size):
    """A bit generator's __new__: the object, and its state in memory the native loops work on."""
    def make(cls, *args, **kwargs):
        self = object.__new__(cls)
        self._mem = bytearray(size)
        self._mem[0] = which
        return self
    return make


def _packed_tables():
    """The ziggurats of the float64 normal and exponential, each as the native loops read it."""
    z = _ziggurat()
    return tuple(struct.pack("<256Q256d256d2d", *k, *w, *f, r, 1.0 / r) for (k, w, f), r in ((z.nor, z.nor_r), (z.exp, z.exp_r)))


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
    method(0, Generator, "tables", _packed_tables)
    for i, cls, name in ((12, Generator, "random"), (1, Generator, "uniform"), (2, Generator, "standard_normal"), (3, Generator, "normal"),
                         (4, Generator, "standard_exponential"), (5, Generator, "exponential"), (6, Generator, "integers"),
                         (7, RandomState, "random_sample"), (8, RandomState, "uniform"), (9, RandomState, "randint"),
                         (10, RandomState, "standard_normal"), (11, RandomState, "normal")):
        setattr(cls, name, method(i, cls, name, getattr(cls, name)))
    RandomState.random = RandomState.random_sample
    _Legacy.has_gauss = property(lambda self: self._mem[2528], lambda self, value: self._mem.__setitem__(2528, int(value)))
    _Legacy.gauss = property(lambda self: struct.unpack_from("<d", self._mem, 2536)[0], lambda self, value: struct.pack_into("<d", self._mem, 2536, value))


class SeedSequence:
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
        first = self.n_children_spawned
        self.n_children_spawned += n_children
        return [type(self)(self.entropy, spawn_key=self.spawn_key + (i,), pool_size=self.pool_size)
                for i in range(first, first + n_children)]


# ---------------------------------------------------------------------------
# bit generators

class BitGenerator:
    """What every bit generator shares: its seed, and the 32-bit half kept back from a 64-bit draw."""

    def __init__(self, seed=None):
        self.seed_seq = seed if isinstance(seed, SeedSequence) else SeedSequence(seed)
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

    def random_raw(self, size=None):
        """The generator's own output words, before anything is made of them."""
        shape = _shape(size)
        return _out([self._raw() for _ in range(_count(shape))], shape, "uint64")

    def _raw(self):
        return self.next_uint64()

    def spawn(self, n_children):
        return [type(self)(seed) for seed in self.seed_seq.spawn(n_children)]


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
        w = self.seed_seq._words(4, 64)
        self._state, self._inc = _pcg64_seed(w[0] << 64 | w[1], w[2] << 64 | w[3])

    def next_uint64(self):
        self._state, word = _pcg64_next(self._state, self._inc)
        return word

    def advance(self, delta):
        """Move the stream `delta` draws on, as if they had been made."""
        self._state = _lcg_advance(self._state, self._inc, self._mult, delta)
        self._has32 = self._kept32 = 0
        return self

    @property
    def state(self):
        return {"bit_generator": self._name, "state": {"state": self._state, "inc": self._inc},
                "has_uint32": self._has32, "uinteger": self._kept32}

    @state.setter
    def state(self, value):
        if value.get("bit_generator") != self._name:
            raise ValueError(f"state must be for a {self._name} RNG")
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
        self._s = self.seed_seq._words(3, 64) + [1]
        for _ in range(12):
            _sfc64_next(self._s)

    def next_uint64(self):
        return _sfc64_next(self._s)

    @property
    def state(self):
        return {"bit_generator": "SFC64", "state": {"state": list(self._s)},
                "has_uint32": self._has32, "uinteger": self._kept32}

    @state.setter
    def state(self, value):
        if value.get("bit_generator") != "SFC64":
            raise ValueError("state must be for a SFC64 RNG")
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
        self._key = self.seed_seq._words(2, 64) if key is None else _int_words64(key, 2)
        self._ctr = _int_words64(counter or 0, 4)
        self._buffer, self._pos = [0, 0, 0, 0], 4

    def next_uint64(self):
        if self._pos == 4:
            count = (sum(w << 64 * i for i, w in enumerate(self._ctr)) + 1) & ((1 << 256) - 1)
            self._ctr = _int_words64(count, 4)
            self._buffer, self._pos = _philox_block(self._ctr, self._key), 0
        self._pos += 1
        return self._buffer[self._pos - 1]

    @property
    def state(self):
        return {"bit_generator": "Philox", "state": {"counter": list(self._ctr), "key": list(self._key)},
                "buffer": list(self._buffer), "buffer_pos": self._pos,
                "has_uint32": self._has32, "uinteger": self._kept32}

    @state.setter
    def state(self, value):
        if value.get("bit_generator") != "Philox":
            raise ValueError("state must be for a Philox RNG")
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
        key = seed_seq._words(_MT_N)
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
        if isinstance(seed, (list, tuple)):
            words, shape = _flat(seed)
            _need(words, "Seed must be non-empty")
            _need(len(shape) == 1, "Seed array must be 1-d")
            if any(isinstance(w, float) for w in words):
                raise TypeError("Cannot cast a float seed to dtype('int64') according to the rule 'safe'")
            _need(all(0 <= w <= _M32 for w in words), "Seed must be between 0 and 2**32 - 1")
            self._key = _mt_init_by_array([int(w) for w in words])
        else:
            if isinstance(seed, float):
                raise TypeError("Cannot cast a float seed to dtype('int64') according to the rule 'safe'")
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
        return {"bit_generator": "MT19937", "state": {"key": list(self._key), "pos": self._pos}}

    @state.setter
    def state(self, value):
        if isinstance(value, tuple):        # the legacy form: ('MT19937', key, pos)
            _need(value[0] == "MT19937" and len(value) in (3, 5), "state is not a legacy MT19937 state")
            value = {"bit_generator": "MT19937", "state": {"key": value[1], "pos": value[2]}}
        if value.get("bit_generator") != "MT19937":
            raise ValueError("state must be for a MT19937 RNG")
        self._key = _ints(value["state"]["key"])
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


def _many(size, *params):
    """Whether whole arrays can be drawn: a size, and parameters that are plain numbers."""
    return _np is not None and size is not None and all(type(x) in (int, float) for x in params)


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


def _integers(bg, low, high, size, dtype, closed, masked):
    """Whole numbers from low to high (high included when `closed`), as NumPy draws them for `dtype`."""
    name = _dtype_name(dtype)
    if name not in _INT_TYPES:
        raise TypeError(f"Unsupported dtype {name} for integers")
    lowest, highest, bits = _INT_TYPES[name]
    if size is not None and _count(_shape(size)) == 0:      # NumPy answers this before it looks at the bounds
        return _out([], _shape(size), name)
    shape, rows = _args(size, low, high)
    pairs = [(int(low), int(high))] if rows is None else [(int(a), int(b)) for a, b in rows]
    step = 0 if closed else 1
    for a, b in pairs:
        _need(a >= lowest, f"low is out of bounds for {name}")
        _need(b - step <= highest, f"high is out of bounds for {name}")
        _need(a <= b - step, "low > high" if closed else "low >= high")
    draw = _bounded(bg, bits, masked)
    if rows is None:
        (a, b), = pairs
        flat = [a + draw(b - step - a) for _ in range(_count(shape))]
    else:
        flat = [a + draw(b - step - a) for a, b in pairs]
    if name == "bool":
        flat = [bool(v) for v in flat]
    return _out(flat, shape, name)


def _interval(bg, top):
    """A number in [0, top] by masking 32- or 64-bit draws (the shuffles use this one)."""
    if top == 0:
        return 0
    return _masked(bg.next_uint32 if top <= _M32 else bg.next_uint64, top)


def _shuffle(bg, items, pick=_interval, first=1):
    """Fisher-Yates from the top down to `first`, in place."""
    if hasattr(items, "strides"):               # an array: its rows are put in the order a list of their numbers takes
        order = list(range(len(items)))
        _shuffle(bg, order, pick, first)
        items[...] = items[order]
        return
    for i in range(len(items) - 1, first - 1, -1):
        j = pick(bg, i)
        items[i], items[j] = items[j], items[i]


def _random_bytes(word, length):
    """`length` bytes out of 32-bit draws, low byte first. NumPy draws one word even for no bytes."""
    return b"".join(word().to_bytes(4, "little") for _ in range(max(1, (length + 3) // 4)))[:length]


# ---------------------------------------------------------------------------
# the distributions, one number at a time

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


def _uniform(bg, low, span):
    return _fused(span, bg.next_double(), low)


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
            if v > 0.0:
                break
        v = v * v * v
        u = bg.next_double()
        if u < _fused(-(x * x), 0.0331 * (x * x), 1.0):
            return b * v
        if _log(u) < _fused(0.5 * x, x, b * (1.0 - v + _log(v))):
            return b * v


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


def _lognormal(bg, mean, sigma):
    return _exp(_normal(bg, mean, sigma))


def _rayleigh(bg, mode):
    return mode * math.sqrt(2.0 * _std_exponential(bg))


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
    z = -_std_exponential(bg) / math.log1p(-p)
    return 0x7FFFFFFFFFFFFFFF if z >= 9.223372036854776e18 else math.ceil(z)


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


def _poisson(bg, lam):
    """Multiplying uniforms below 10, Hormann's transformed rejection (PTRS) from 10 up."""
    if lam == 0.0:
        return 0
    if lam < 10.0:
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
        k = math.floor(_fused(2.0 * a / us + b, u, lam) + 0.43)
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


def _cdf(p):
    """Running sums of p, scaled to end at 1."""
    total, sums = 0.0, []
    for x in p:
        total += x
        sums.append(total)
    return [s / total for s in sums]


def _weights(p, n):
    """The p of a choice among n, checked the way NumPy checks it."""
    p, shape = _flat(p)
    p = [float(x) for x in p]
    _need(len(shape) == 1, "'p' must be 1-dimensional")
    _need(len(p) == n, "'a' and 'p' must have same size")
    total = _kahan_sum(p)
    _need(not math.isnan(total), "Probabilities contain NaN")
    _need(all(x >= 0 for x in p), "Probabilities are not non-negative")
    _need(abs(total - 1.0) <= 1.4901161193847656e-08, "Probabilities do not sum to 1.")
    return p


def _weighted_unique(uniforms, p, count):
    """`count` different indices drawn by weight: draw for all that are missing, keep the
    new ones in the order they came, zero their weights, and go again."""
    found = []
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

def _draws(bg, draw, size, params, dtype="float64", kinds=None, check=None):
    """`draw(bg, *params)` for every number of the result. Parameters may be numbers or
    arrays that broadcast; `check` sees each set of parameters before anything is drawn."""
    kinds = kinds or (float,) * len(params)
    shape, rows = _args(size, *params)
    if rows is None:
        rows = [params]
    rows = [tuple(kind(v) for kind, v in zip(kinds, row)) for row in rows]
    if check:
        for row in rows:
            check(*row)
    if len(rows) == 1 and _count(shape) != 1:
        rows = rows * _count(shape)
    return _out([draw(bg, *row) for row in rows], shape, dtype)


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


def _check_scale(*names):
    """A check that the named parameters (by position) are not negative."""
    def check(*row):
        for name, v in zip(names, row):
            _need(name is None or v >= 0.0, f"{name} < 0")
    return check


def _check_positive(*names):
    def check(*row):
        for name, v in zip(names, row):
            _need(name is None or v > 0.0, f"{name} <= 0")
    return check


def _check_p(n, p):
    _need(0.0 <= p <= 1.0, "p < 0, p > 1 or p is NaN")
    _need(n >= 0, "n < 0")


def _check_triangular(left, mode, right):
    _need(left <= mode, "left > mode")
    _need(mode <= right, "mode > right")
    _need(left != right, "left == right")


def _check_lam(lam):
    _need(lam >= 0.0, "lam < 0 or lam is NaN")
    _need(lam <= 9.223372006484771e18, "lam value too large")


def _check_geometric(p):
    _need(0.0 < p <= 1.0, "p must be in the interval (0, 1]")


class Generator:
    """NumPy's Generator: what default_rng() returns."""

    def __init__(self, bit_generator):
        self.bit_generator = bit_generator

    def spawn(self, n_children):
        return [type(self)(bg) for bg in self.bit_generator.spawn(n_children)]

    # -- uniform floats, whole numbers, bytes

    def random(self, size=None, dtype="float64"):
        """Floats in [0, 1)."""
        name = _dtype_name(dtype)
        if name not in ("float64", "float32"):
            raise TypeError(f"Unsupported dtype {name} for random")
        shape = _shape(size)
        draw = self.bit_generator.next_double if name == "float64" else lambda: _float32(self.bit_generator)
        return _out([draw() for _ in range(_count(shape))], shape, name)

    def uniform(self, low=0.0, high=1.0, size=None):
        def check(low, high):
            if not math.isfinite(high - low):
                raise OverflowError("high - low range exceeds valid bounds")
            _need(high >= low, "high < low")

        return _draws(self.bit_generator, lambda bg, low, high: _uniform(bg, low, high - low), size,
                      (low, high), check=check)

    def integers(self, low, high=None, size=None, dtype="int64", endpoint=False):
        """Whole numbers from low up to high, high itself only with endpoint=True."""
        if high is None:
            low, high = 0, low
        return _integers(self.bit_generator, low, high, size, dtype, endpoint, masked=False)

    def bytes(self, length):
        return _random_bytes(self.bit_generator.next_uint32, length)

    # -- picking and reordering

    def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
        """Items of `a` (or of range(a)) picked at random, by the weights p when given."""
        bg = self.bit_generator
        a = _whole(a)
        if isinstance(a, int):
            flat, shape, name, pop = None, (), "int64", a
            _need(pop > 0 or size is not None and _count(_shape(size)) == 0,
                  "a must be a positive integer unless no samples are taken")
        else:
            flat, shape, name = _values(a)
            axis = _axis(axis, len(shape))
            pop = shape[axis]
            _need(pop > 0 or size is not None and _count(_shape(size)) == 0,
                  "a cannot be empty unless no samples are taken")
        if p is not None:
            p = _weights(p, pop)
        picked = _shape(size)
        count = _count(picked)
        if replace:
            if p is not None:
                if _np is not None and count > 1 and not shape[1:]:
                    places = _np.searchsorted(_np.array(_cdf(p)), self.random(picked), side="right")
                    return places if flat is None else _np.asarray(flat, name)[places]
                cdf = _cdf(p)
                idx = [bisect_right(cdf, bg.next_double()) for _ in range(count)]
            elif _np is not None and count > 1 and not shape[1:]:
                places = self.integers(0, pop, picked)
                return places if flat is None else _np.asarray(flat, name)[places]
            else:
                idx = [_bounded64(bg, pop - 1) for _ in range(count)]
        else:
            _need(count <= pop, "Cannot take a larger sample than population when replace is False")
            if p is not None:
                _need(sum(x > 0 for x in p) >= count, "Fewer non-zero entries in p than size")
                idx = _weighted_unique(lambda n: [bg.next_double() for _ in range(n)], p, count)
            elif pop > 10000 and count > pop // (50 if shuffle else 20):
                idx = list(range(pop))          # shuffle only the tail that is taken
                _shuffle(bg, idx, _bounded64, max(pop - count, 1))
                idx = idx[pop - count:]
            else:
                idx, seen = [], set()           # Floyd's algorithm
                for j in range(pop - count, pop):
                    value = _bounded64(bg, j)
                    if value in seen:
                        value = j
                    seen.add(value)
                    idx.append(value)
                if shuffle:
                    _shuffle(bg, idx, _bounded64)
        if flat is None:
            return _out(idx, picked, name)
        flat, _ = _take(flat, shape, axis, idx)
        return _out(flat, shape[:axis] + (picked or ()) + shape[axis + 1:] or None, name)

    def shuffle(self, x, axis=0):
        """Reorder a list in place (its rows, when it is a list of lists)."""
        if axis != 0:
            raise NotImplementedError("Axis argument is only supported on ndarray objects")
        _shuffle(self.bit_generator, x)

    def permutation(self, x, axis=0):
        """A shuffled copy of x along `axis`, or the numbers below x shuffled."""
        x = _whole(x)
        if isinstance(x, int):
            order = list(range(x))
            _shuffle(self.bit_generator, order)
            return _out(order, (x,), "int64")
        flat, shape, name = _values(x)
        axis = _axis(axis, len(shape))
        order = list(range(shape[axis]))
        _shuffle(self.bit_generator, order)
        return _out(_take(flat, shape, axis, order)[0], shape, name)

    def permuted(self, x, axis=None):
        """A copy of x with every line along `axis` shuffled on its own (all of x when axis is None)."""
        flat, shape, name = _values(x)
        flat = list(flat)
        lanes = [range(len(flat))] if axis is None else _lanes(shape, _axis(axis, len(shape)))
        for lane in lanes:
            line = [flat[i] for i in lane]
            _shuffle(self.bit_generator, line)
            for i, v in zip(lane, line):
                flat[i] = v
        return _out(flat, shape, name)

    # -- the distributions

    def standard_normal(self, size=None, dtype="float64"):
        return self._standard(size, dtype, _std_normal, _std_normal_f, "standard_normal")

    def standard_exponential(self, size=None, dtype="float64", method="zig"):
        if method == "zig":
            return self._standard(size, dtype, _std_exponential, _std_exponential_f, "standard_exponential")
        return self._standard(size, dtype, _std_exponential_inv, _std_exponential_inv_f, "standard_exponential")

    def _standard(self, size, dtype, draw64, draw32, what):
        name = _dtype_name(dtype)
        if name not in ("float64", "float32"):
            raise TypeError(f"Unsupported dtype {name} for {what}")
        return _draws(self.bit_generator, draw64 if name == "float64" else draw32, size, (), name)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return _draws(self.bit_generator, _normal, size, (loc, scale), check=_check_scale(None, "scale"))

    def exponential(self, scale=1.0, size=None):
        return _draws(self.bit_generator, _exponential, size, (scale,), check=_check_scale("scale"))

    def standard_gamma(self, shape, size=None):
        return _draws(self.bit_generator, _std_gamma, size, (shape,), check=_check_scale("shape"))

    def gamma(self, shape, scale=1.0, size=None):
        return _draws(self.bit_generator, _gamma, size, (shape, scale), check=_check_scale("shape", "scale"))

    def beta(self, a, b, size=None):
        return _draws(self.bit_generator, _beta, size, (a, b), check=_check_positive("a", "b"))

    def chisquare(self, df, size=None):
        return _draws(self.bit_generator, _chisquare, size, (df,), check=_check_positive("df"))

    def laplace(self, loc=0.0, scale=1.0, size=None):
        return _draws(self.bit_generator, _laplace, size, (loc, scale), check=_check_scale(None, "scale"))

    def logistic(self, loc=0.0, scale=1.0, size=None):
        return _draws(self.bit_generator, _logistic, size, (loc, scale), check=_check_scale(None, "scale"))

    def lognormal(self, mean=0.0, sigma=1.0, size=None):
        if _many(size, mean, sigma) and sigma >= 0:
            return _np.exp(self.normal(mean, sigma, size))
        return _draws(self.bit_generator, _lognormal, size, (mean, sigma), check=_check_scale(None, "sigma"))

    def rayleigh(self, scale=1.0, size=None):
        if _many(size, scale) and scale >= 0:
            return scale * _np.sqrt(2.0 * self.standard_exponential(size))
        return _draws(self.bit_generator, _rayleigh, size, (scale,), check=_check_scale("scale"))

    def standard_cauchy(self, size=None):
        return _draws(self.bit_generator, _std_cauchy, size, ())

    def standard_t(self, df, size=None):
        return _draws(self.bit_generator, _std_t, size, (df,), check=_check_positive("df"))

    def triangular(self, left, mode, right, size=None):
        return _draws(self.bit_generator, _triangular, size, (left, mode, right), check=_check_triangular)

    def weibull(self, a, size=None):
        return _draws(self.bit_generator, _weibull, size, (a,), check=_check_scale("a"))

    def pareto(self, a, size=None):
        if _many(size, a) and a > 0:
            return _np.expm1(self.standard_exponential(size) / a)
        return _draws(self.bit_generator, _pareto, size, (a,), check=_check_positive("a"))

    def power(self, a, size=None):
        return _draws(self.bit_generator, _power, size, (a,), check=_check_positive("a"))

    def binomial(self, n, p, size=None):
        return _draws(self.bit_generator, _binomial, size, (n, p), "int64", (int, float), _check_p)

    def poisson(self, lam=1.0, size=None):
        return _draws(self.bit_generator, _poisson, size, (lam,), "int64", check=_check_lam)

    def geometric(self, p, size=None):
        return _draws(self.bit_generator, _geometric, size, (p,), "int64", check=_check_geometric)

    def multinomial(self, n, pvals, size=None):
        """Counts of n trials over outcomes with probabilities pvals: one row of counts per draw."""
        pvals = [float(v) for v in _flat(pvals)[0]]
        _need(all(0.0 <= v <= 1.0 for v in pvals), "pvals < 0, pvals > 1 or pvals contains NaNs")
        _need(_kahan_sum(pvals[:-1]) <= 1.0 + 1e-12, "sum(pvals[:-1]) > 1.0")
        _need(n >= 0, "n < 0")
        shape = _shape(size) or ()
        flat = [c for _ in range(_count(shape)) for c in _multinomial(self.bit_generator, int(n), pvals)]
        return _out(flat, shape + (len(pvals),), "int64")

    def dirichlet(self, alpha, size=None):
        """Rows of proportions that sum to 1: gammas scaled by their sum, or, when every
        alpha is small, a stick broken by betas."""
        bg = self.bit_generator
        alpha = [float(v) for v in _flat(alpha)[0]]
        _need(all(v >= 0.0 for v in alpha), "alpha < 0")
        shape = _shape(size) or ()
        k = len(alpha)
        flat = []
        if alpha and max(alpha) < 0.1:
            rest = [0.0] * (k + 1)              # rest[j] = alpha[j] + ... + alpha[k - 1]
            for j in range(k - 1, -1, -1):
                rest[j] = rest[j + 1] + alpha[j]
            for _ in range(_count(shape)):
                row, left = [0.0] * k, 1.0
                for j in range(k - 1):
                    v = _beta(bg, alpha[j], rest[j + 1])
                    row[j] = left * v
                    left *= 1.0 - v
                    if rest[j + 1] == 0.0:
                        break
                row[k - 1] = left
                flat += row
        else:
            for _ in range(_count(shape)):
                row = [_std_gamma(bg, a) for a in alpha]
                total = 0.0
                for v in row:
                    total += v
                scale = _div(1.0, total)
                flat += [v * scale for v in row]
        return _out(flat, shape + (k,), "float64")


def default_rng(seed=None):
    """A Generator on PCG64 seeded with `seed` (or on the bit generator given)."""
    if isinstance(seed, Generator):
        return seed
    if isinstance(seed, BitGenerator):
        return Generator(seed)
    return Generator(PCG64(seed))


# ---------------------------------------------------------------------------
# the legacy RandomState and the module-level functions on one shared instance

class _Legacy:
    """A bit generator together with the spare normal number the legacy polar method keeps."""

    def __init__(self, bit_generator):
        mem = getattr(bit_generator, "_mem", b"")
        self._mem = mem if len(mem) == 2544 else bytearray(2544)
        self.next_double = bit_generator.next_double
        self.next_uint32 = bit_generator.next_uint32
        self.next_uint64 = bit_generator.next_uint64
        self.has_gauss = 0
        self.gauss = 0.0


class RandomState:
    """NumPy's legacy RandomState: the Mersenne Twister and the pre-1.17 algorithms."""

    def __init__(self, seed=None):
        if isinstance(seed, BitGenerator):
            self._bit_generator = seed
        else:
            self._bit_generator = MT19937()
            if seed is not None:
                self._bit_generator._legacy_seeding(seed)
        self.bit_generator = self._bit_generator
        self._aug = _Legacy(self._bit_generator)

    def seed(self, seed=None):
        """Start the stream again from `seed` (from fresh entropy when it is None)."""
        self._bit_generator._legacy_seeding(seed)
        self._aug.has_gauss, self._aug.gauss = 0, 0.0

    def get_state(self, legacy=True):
        """The state as NumPy's tuple ('MT19937', key, pos, has_gauss, cached_gaussian), or as its
        dict. The key is a plain list of 624 ints."""
        state = self._bit_generator.state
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
        def check(low, high):
            if not math.isfinite(high - low):
                raise OverflowError("Range exceeds valid bounds")

        return _draws(self._aug, lambda aug, low, high: _uniform(aug, low, high - low), size, (low, high), check=check)

    def randint(self, low, high=None, size=None, dtype="int64"):
        """Whole numbers from low up to, not including, high."""
        if high is None:
            low, high = 0, low
        return _integers(self._aug, low, high, size, dtype, closed=False, masked=True)

    def random_integers(self, low, high=None, size=None):
        """Whole numbers from low up to and including high (from 1 when only one bound is given)."""
        if high is None:
            low, high = 1, low
        return self.randint(low, int(high) + 1, size)

    def bytes(self, length):
        return _random_bytes(self._aug.next_uint32, length)

    # -- picking and reordering

    def choice(self, a, size=None, replace=True, p=None):
        """Items of a one-dimensional `a` (or of range(a)) picked at random, by the weights p when given."""
        aug = self._aug
        a = _whole(a)
        if isinstance(a, int):
            flat, name, pop = None, "int64", a
            _need(pop > 0 or size is not None and _count(_shape(size)) == 0,
                  "a must be greater than 0 unless no samples are taken")
        else:
            flat, shape, name = _values(a)
            _need(len(shape) == 1, "a must be 1-dimensional")
            pop = shape[0]
            _need(pop > 0 or size is not None and _count(_shape(size)) == 0,
                  "'a' cannot be empty unless no samples are taken")
        if p is not None:
            p = _weights(p, pop)
        picked = _shape(size)
        count = _count(picked)
        if replace:
            if p is not None:
                cdf = _cdf(p)
                idx = [bisect_right(cdf, aug.next_double()) for _ in range(count)]
            else:
                idx = [_bounded64(aug, pop - 1, True) for _ in range(count)]
        else:
            _need(count <= pop, "Cannot take a larger sample than population when 'replace=False'")
            if p is not None:
                _need(sum(x > 0 for x in p) >= count, "Fewer non-zero entries in p than size")
                idx = _weighted_unique(lambda n: [aug.next_double() for _ in range(n)], p, count)
            else:
                idx = list(range(pop))
                _shuffle(aug, idx)
                idx = idx[:count]
        return _out(idx if flat is None else [flat[i] for i in idx], picked, name)

    def shuffle(self, x):
        """Reorder a list in place (its rows, when it is a list of lists)."""
        _shuffle(self._aug, x)

    def permutation(self, x):
        """A copy of x with its items (its rows) shuffled, or the numbers below x shuffled."""
        x = _whole(x)
        if isinstance(x, int):
            order = list(range(x))
            _shuffle(self._aug, order)
            return _out(order, (x,), "int64")
        flat, shape, name = _values(x)
        order = list(range(shape[0]))
        _shuffle(self._aug, order)
        return _out(_take(flat, shape, 0, order)[0], shape, name)

    # -- the distributions

    def standard_normal(self, size=None):
        return _draws(self._aug, _legacy_gauss, size, ())

    def normal(self, loc=0.0, scale=1.0, size=None):
        return _draws(self._aug, _legacy_normal, size, (loc, scale), check=_check_scale(None, "scale"))

    def standard_exponential(self, size=None):
        return _draws(self._aug, _legacy_std_exponential, size, ())

    def exponential(self, scale=1.0, size=None):
        return _draws(self._aug, _legacy_exponential, size, (scale,), check=_check_scale("scale"))

    def standard_gamma(self, shape, size=None):
        return _draws(self._aug, _legacy_std_gamma, size, (shape,), check=_check_scale("shape"))

    def gamma(self, shape, scale=1.0, size=None):
        return _draws(self._aug, _legacy_gamma, size, (shape, scale), check=_check_scale("shape", "scale"))

    def beta(self, a, b, size=None):
        return _draws(self._aug, _legacy_beta, size, (a, b), check=_check_positive("a", "b"))

    def binomial(self, n, p, size=None):
        return _draws(self._aug, _legacy_binomial, size, (n, p), "int64", (int, float), _check_p)

    def poisson(self, lam=1.0, size=None):
        return _draws(self._aug, _poisson, size, (lam,), "int64", check=_check_lam)


_shared = None


def _global():
    """The RandomState behind the module-level functions, made on first use."""
    global _shared
    if _shared is None:
        _shared = RandomState()
    return _shared


def _forward(name):
    """A module-level function that calls the shared RandomState's method of that name."""
    def call(*args, **kwargs):
        return getattr(_global(), name)(*args, **kwargs)

    call.__name__ = call.__qualname__ = name
    call.__doc__ = getattr(RandomState, name).__doc__
    return call


seed = _forward("seed")
get_state = _forward("get_state")
set_state = _forward("set_state")
rand = _forward("rand")
randn = _forward("randn")
random = _forward("random")
random_sample = ranf = sample = _forward("random_sample")
randint = _forward("randint")
random_integers = _forward("random_integers")
uniform = _forward("uniform")
normal = _forward("normal")
standard_normal = _forward("standard_normal")
exponential = _forward("exponential")
standard_exponential = _forward("standard_exponential")
standard_gamma = _forward("standard_gamma")
gamma = _forward("gamma")
beta = _forward("beta")
binomial = _forward("binomial")
poisson = _forward("poisson")
choice = _forward("choice")
permutation = _forward("permutation")
shuffle = _forward("shuffle")
bytes = _forward("bytes")
