"""PyTorch's CPU random numbers, bit for bit (PyTorch 2.15, Apple silicon).

Everything works on plain Python numbers. A tensor is the triple
`(flat list in row order, shape tuple, dtype name)`: that is what tensor arguments look like coming in
and what `_out` gives back, unless party.torch has set `_make` to build real tensors.

The fills (`uniform_`, `normal_`, ...) take the shape and dtype of the tensor being filled and return
its new contents. PyTorch fills a tensor in the order its elements lie in memory, so a view that is not
in row order (a transpose, say) must also pass its `strides`, counted in elements.
"""
import math
import os
import struct

_make = None            # set by party.torch: _make(flat_list, shape_tuple, dtype_name) -> tensor


def _out(flat, shape, dtype_name):
    """The finished values, as a tensor when party.torch is attached and as the triple otherwise."""
    if _make is not None:
        return _make(flat, shape, dtype_name)
    return flat, shape, dtype_name


# ---------------------------------------------------------------- number formats

_DIGITS = {"float16": 11, "float32": 24, "float64": 53}
_FLOAT_MAX = {"float16": 65504.0, "float32": 3.4028234663852886e38, "float64": 1.7976931348623157e308}
_INT_RANGE = {"bool": (0, 1), "uint8": (0, 255), "int8": (-2**7, 2**7 - 1), "int16": (-2**15, 2**15 - 1),
              "int32": (-2**31, 2**31 - 1), "int64": (-2**63, 2**63 - 1)}
_C_NAME = {"float16": "c10::Half", "float32": "float", "float64": "double", "bool": "bool",
           "uint8": "unsigned char", "int8": "signed char", "int16": "short", "int32": "int", "int64": "long long"}
_KIND_NAME = {"float16": "Half", "float32": "Float", "float64": "Double", "bool": "Bool",
              "uint8": "Byte", "int8": "Char", "int16": "Short", "int32": "Int", "int64": "Long"}
_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF
_INT64_MIN = -2**63
_INT64_MAX = 2**63 - 1


def _f32(x):
    """x rounded to float32."""
    try:
        return struct.unpack("<f", struct.pack("<f", float(x)))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _f16(x):
    """x rounded once to float16, the way this build converts from float64 as well as from float32."""
    try:
        return struct.unpack("<e", struct.pack("<e", float(x)))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _f64(x):
    """x as float64."""
    return float(x)


_ROUND = {"float16": _f16, "float32": _f32, "float64": _f64}


def _wide(dtype):
    """The type PyTorch does the arithmetic in: float32 for float16, the type itself otherwise."""
    return "float32" if dtype == "float16" else dtype


def _round_to_odd(total, error):
    """`total` with its last bit set when `error` was lost from it, so a later rounding is still right."""
    if error == 0.0 or math.isinf(total):
        return total
    if struct.unpack("<q", struct.pack("<d", total))[0] & 1:
        return total
    return math.nextafter(total, math.copysign(math.inf, error))


def _fma32(a, b, c):
    """a * b + c on float32 numbers, rounded once to float32."""
    product = a * b                         # exact: 24 + 24 bits fit in 53
    total = product + c
    if math.isinf(total) or math.isnan(total):
        return _f32(total)
    part = total - product
    error = (product - (total - part)) + (c - part)
    return _f32(_round_to_odd(total, error))


def _int_to_float(n, dtype):
    """A 64-bit whole number converted to a float dtype with one rounding."""
    if dtype == "float64" or -2**53 <= n <= 2**53:
        return _ROUND[dtype](n)
    near = float(n)
    return _ROUND[dtype](_round_to_odd(near, float(n - int(near))))


def _int_to_dtype(n, dtype):
    """A 64-bit whole number converted to any dtype, as a C cast does it."""
    if dtype in _DIGITS:
        return _int_to_float(n, dtype)
    if dtype == "bool":
        return n != 0
    if dtype == "uint8":
        return n & 0xFF
    half = _INT_RANGE[dtype][1] + 1
    return (n + half) % (2 * half) - half


def _double_to_dtype(x, dtype):
    """A float64 converted to any dtype as arm64 does it: clamped to 32 or 64 bits, then cut down."""
    if dtype in _DIGITS:
        return _ROUND[dtype](x)
    if dtype == "bool":
        return x != 0.0
    low, high = _INT_RANGE["int64" if dtype == "int64" else "int32"]
    if x != x:
        return 0
    return _int_to_dtype(low if x <= low else high if x >= high else int(x), dtype)


# ---------------------------------------------------------------- the C library

def _plain_logf(x):
    """Stand-in for logf: right except in the last bit of about 1 in 3500 values."""
    return _f32(math.log(x))


def _plain_sincosf(x):
    """Stand-in for the float32 sine and cosine: last bit wrong in about 1 in 3700 values."""
    return _f32(math.sin(x)), _f32(math.cos(x))


def _plain_sincos(x):
    """Stand-in for the float64 sine and cosine: the cosine is right, 1 sine in 450 is off in the last bit."""
    return math.sin(x), math.cos(x)


def _c_library():
    """(logf, sincosf, sincos) from macOS's own math library, or the stand-ins where it is missing.

    PyTorch's build calls `__sincosf_stret` and `__sincos_stret`, which give both results at once and do
    not always agree with sinf, cosf and sin in the last bit.
    """
    try:
        import ctypes

        class _Pair32(ctypes.Structure):
            _fields_ = [("sin", ctypes.c_float), ("cos", ctypes.c_float)]

        class _Pair64(ctypes.Structure):
            _fields_ = [("sin", ctypes.c_double), ("cos", ctypes.c_double)]

        library = ctypes.CDLL(None)
        logf = library.logf
        pair32 = getattr(library, "__sincosf_stret")
        pair64 = getattr(library, "__sincos_stret")
    except (ImportError, OSError, AttributeError, TypeError):
        return _plain_logf, _plain_sincosf, _plain_sincos
    logf.argtypes, logf.restype = [ctypes.c_float], ctypes.c_float
    pair32.argtypes, pair32.restype = [ctypes.c_float], _Pair32
    pair64.argtypes, pair64.restype = [ctypes.c_double], _Pair64

    def sincosf(x):
        both = pair32(x)
        return both.sin, both.cos

    def sincos(x):
        both = pair64(x)
        return both.sin, both.cos

    return logf, sincosf, sincos


_logf, _sincosf, _sincos = _c_library()


# ---------------------------------------------------------------- the engine: mt19937

_N = 624
_M = 397
_DEFAULT_SEED = 67280421310721
_STATE_BYTES = 5056
_OLD_STATE_BYTES = 5048
_STATE_FORMAT = "<QiiQ624Qdddi4x"       # seed, left, seeded, next, words, normal x y rho, normal valid


def _mt_seed(seed):
    """The 624 starting words for a seed; only its low 32 bits count."""
    words = [seed & _MASK32]
    for j in range(1, _N):
        last = words[-1]
        words.append((1812433253 * (last ^ (last >> 30)) + j) & _MASK32)
    return words


def _mt_twist(words):
    """Replace the 624 words by the next 624, in place."""
    for j in range(_N):
        mixed = (words[j] & 0x80000000) | (words[(j + 1) % _N] & 0x7FFFFFFF)
        words[j] = words[(j + _M) % _N] ^ (mixed >> 1) ^ (0x9908B0DF if mixed & 1 else 0)


def _mt_next(g):
    """The next 32-bit word."""
    g._left -= 1
    if g._left == 0:
        _mt_twist(g._words)
        g._left = _N
        g._next = 0
    y = g._words[g._next]
    g._next += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    return y ^ (y >> 18)


def _mt_next64(g):
    """The next 64-bit word: two 32-bit ones, the first on top."""
    high = _mt_next(g)
    return (high << 32) | _mt_next(g)


def _check_seed(seed):
    """The seed as an unsigned 64-bit number; a negative one counts back from 2**64."""
    if not -2**63 <= seed <= _MASK64:
        raise ValueError("Overflow when unpacking long long")
    return seed & _MASK64


def _state_bytes(state):
    """A saved state (a uint8 triple, a list or bytes) as bytes."""
    if isinstance(state, tuple) and len(state) == 3 and isinstance(state[2], str):
        if state[2] != "uint8":
            raise TypeError("RNG state must be a torch.ByteTensor")
        state = state[0]
    return bytes(state)


class Generator:
    """A source of random numbers with its own state."""

    def __init__(self, device="cpu"):
        if str(device).split(":")[0] != "cpu":
            raise RuntimeError(f"Device type {device} is not supported for torch.Generator() api.")
        self.device = device
        self._reset(_DEFAULT_SEED)

    def _reset(self, seed):
        self._seed = seed
        self._words = _mt_seed(seed)
        self._left = 1
        self._next = 0
        self._normal = None             # the second number of a scalar normal pair, kept for the next call

    def manual_seed(self, seed):
        """Start again from `seed`; gives back the generator."""
        if type(seed) is not int:
            raise RuntimeError(f"manual_seed expected a long, but got {type(seed).__name__}")
        self._reset(_check_seed(seed))
        return self

    def seed(self):
        """Start again from an unpredictable seed and give it back."""
        self._reset(int.from_bytes(os.urandom(8), "little") & ((1 << 53) - 1))
        return self._seed

    def initial_seed(self):
        """The seed the generator last started from."""
        return self._seed

    def get_state(self):
        """The whole state as 5056 uint8 values, the same bytes PyTorch gives."""
        valid = self._normal is not None
        data = struct.pack(_STATE_FORMAT, self._seed, self._left, 1, self._next, *self._words,
                           0.0, self._normal if valid else 0.0, 0.0, int(valid))
        return _out(list(data + bytes(_STATE_BYTES - _OLD_STATE_BYTES)), (_STATE_BYTES,), "uint8")

    def set_state(self, state):
        """Go back to a state `get_state` gave, here or in PyTorch."""
        data = _state_bytes(state)
        if len(data) not in (_STATE_BYTES, _OLD_STATE_BYTES):
            raise RuntimeError("Expected either a CPUGeneratorImplStateLegacy of size 5048 or a CPUGeneratorImplState"
                               f" of size 5056 but found the input RNG state size to be {len(data)}")
        seed, left, seeded, after, *rest = struct.unpack(_STATE_FORMAT, data[:_OLD_STATE_BYTES])
        if not (seeded == 1 and 0 < left <= _N and after <= _N):
            raise RuntimeError("Invalid mt19937 state")
        self._seed, self._left, self._next = seed, left, after
        self._words = [word & _MASK32 for word in rest[:_N]]
        self._normal = rest[_N + 1] if rest[_N + 3] else None


default_generator = Generator()
default_generator.seed()


def manual_seed(seed):
    """Seed the shared generator; gives it back."""
    return default_generator.manual_seed(int(seed))


def seed():
    """Seed the shared generator unpredictably; gives the seed."""
    return default_generator.seed()


def initial_seed():
    """The seed the shared generator last started from."""
    return default_generator.initial_seed()


def get_rng_state():
    """The shared generator's state as a uint8 tensor."""
    return default_generator.get_state()


def set_rng_state(new_state):
    """Put the shared generator back to a saved state."""
    default_generator.set_state(new_state)


# ---------------------------------------------------------------- one number at a time

def _uniform_float(g):
    """A float32 in [0, 1): the low 24 bits of one 32-bit word."""
    return (_mt_next(g) & 0xFFFFFF) * 2.0**-24


def _uniform_double(g):
    """A float64 in [0, 1): the low 53 bits of one 64-bit word."""
    return (_mt_next64(g) & 0x1FFFFFFFFFFFFF) * 2.0**-53


def _normal_pair(g):
    """Two float64 standard normals from two float64 uniforms, by the C library's plain sin and cos."""
    u1 = _uniform_double(g)
    u2 = _uniform_double(g)
    radius = math.sqrt(-2.0 * math.log1p(-u2))
    theta = 2.0 * math.pi * u1
    return radius * math.cos(theta), radius * math.sin(theta)


def _normal_double(g, mean, std):
    """One float64 normal; every second one comes from the pair made before it."""
    if g._normal is not None:
        value, g._normal = g._normal, None
    else:
        value, g._normal = _normal_pair(g)
    return math.fma(value, std, mean)


def _block_pair32(u1, u2, mean, std):
    """Two float32 normals from two float32 uniforms, as the blocks of 16 make them."""
    radius = _f32(math.sqrt(_f32(-2.0 * _logf(_f32(1.0 - u1)))))
    sine, cosine = _sincosf(_f32(2.0 * math.pi * u2))
    return _fma32(_f32(radius * cosine), std, mean), _fma32(_f32(radius * sine), std, mean)


def _block_pair64(u1, u2, mean, std):
    """Two float64 normals from two float64 uniforms, as the blocks of 16 make them."""
    radius = math.sqrt(-2.0 * math.log(1.0 - u1))
    sine, cosine = _sincos(2.0 * math.pi * u2)
    return math.fma(radius * cosine, std, mean), math.fma(radius * sine, std, mean)


def _exponential(g, rate):
    """One float64 exponential."""
    return -1.0 / rate * math.log1p(-_uniform_double(g))


def _geometric(g, log_miss):
    """One float64 geometric; log_miss is log1p(-p)."""
    u = _uniform_double(g)
    if u == 0.0:
        return math.inf
    return float(math.ceil(math.log(u) / log_miss))


def _cauchy(g, median, sigma):
    """One float64 Cauchy."""
    return math.fma(sigma, math.tan(math.pi * (_uniform_double(g) - 0.5)), median)


def _log_normal(g, mean, std):
    """One float64 log-normal."""
    try:
        return math.exp(_normal_double(g, mean, std))
    except OverflowError:
        return math.inf


def _int_from_to(g, span, base):
    """One whole number in [base, base + span): a 64-bit word when the span is 2**28 or more."""
    word = _mt_next64(g) if span >= 1 << 28 else _mt_next(g)
    return _int_to_dtype(word % span + base, "int64")


# ---------------------------------------------------------------- shapes, dtypes and memory order

def _dtype_name(dtype, default="float32"):
    """"float32" from "float32", torch.float32 or None."""
    return default if dtype is None else str(dtype).split(".")[-1]


def _shape_of(size):
    """The shape from the size arguments of a call: one tuple or separate numbers."""
    if not size:
        raise TypeError("received an invalid combination of arguments - got (), but expected a size")
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        size = size[0]
    shape = tuple(size)
    for n in shape:
        if not isinstance(n, int):
            raise TypeError(f"argument 'size' must be tuple of ints, not {type(n).__name__}")
        if n < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {n}: {list(shape)}")
    return shape


def _in_row_order(shape, strides):
    """Whether elements with these strides lie in memory in row order without gaps."""
    expected = 1
    for n, stride in zip(reversed(shape), reversed(strides)):
        if n != 1:
            if stride != expected:
                return False
            expected *= n
    return True


def _fastest_dims_first(shape, strides):
    """The dimensions from the one that moves least in memory to the one that moves most."""
    dims = list(reversed(range(len(shape))))
    for i in range(1, len(dims)):
        at = i
        for before in range(i - 1, -1, -1):
            a, b = dims[before], dims[at]
            if strides[a] == 0 or strides[b] == 0:
                continue
            if strides[a] < strides[b] or (strides[a] == strides[b] and shape[a] < shape[b]):
                break
            if strides[a] > strides[b] or shape[a] > shape[b]:
                dims[before], dims[at] = b, a
                at = before
    return dims


def _memory_positions(shape, strides):
    """For each element in the order PyTorch visits it, its place in the row-order list."""
    places = [0]
    row_step = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        row_step[d] = row_step[d + 1] * shape[d + 1]
    for d in _fastest_dims_first(shape, strides):
        places = [place + i * row_step[d] for i in range(shape[d]) for place in places]
    return places


def _fill(shape, strides, draw):
    """draw(place) for every element in memory order; the results in row order."""
    count = math.prod(shape)
    if strides is None or _in_row_order(shape, strides):
        return [draw(place) for place in range(count)]
    flat = [None] * count
    for place in _memory_positions(shape, strides):
        flat[place] = draw(place)
    return flat


def _not_implemented(kernel, dtype):
    return NotImplementedError(f"\"{kernel}\" not implemented for '{_KIND_NAME[dtype]}'")


# ---------------------------------------------------------------- the fills

def _normal_blocks(g, count, mean, std, dtype):
    """`count` (16 or more) normals made in blocks of 16: 8 pairs whose halves lie 8 apart.

    When count is not a multiple of 16, the last 16 places are made afresh from 16 more uniforms.
    """
    wide = _wide(dtype)
    uniform = _uniform_float if wide == "float32" else _uniform_double
    pair = _block_pair32 if wide == "float32" else _block_pair64
    finish = _ROUND[dtype]
    mean, std = _ROUND[wide](mean), _ROUND[wide](std)
    starts = list(range(0, count - 15, 16))
    if dtype != "float16":
        flat = [uniform(g) for _ in range(count)]
    else:
        flat = [uniform(g) for _ in range(16 * len(starts))] + [0.0] * (count % 16)
    for start in starts + ([count - 16] if count % 16 else []):
        if start % 16:
            flat[start:] = [uniform(g) for _ in range(16)]
        for j in range(start, start + 8):
            first, second = pair(flat[j], flat[j + 8], mean, std)
            flat[j], flat[j + 8] = finish(first), finish(second)
    return flat


def _normal_values(shape, dtype, mean, std, g, strides=None):
    """Row-order normals for a tensor of this shape."""
    if not std >= 0.0:
        raise RuntimeError(f"normal expects std >= 0.0, but found std {std:g}")
    count = math.prod(shape)
    if count == 0:
        return []
    if dtype not in _DIGITS:
        raise _not_implemented("normal_kernel_cpu", dtype)
    if count >= 16 and (strides is None or _in_row_order(shape, strides)):
        return _normal_blocks(g, count, mean, std, dtype)
    finish = _ROUND[dtype]
    mean, std = float(mean), float(std)
    return _fill(shape, strides, lambda place: finish(_normal_double(g, mean, std)))


def uniform_(shape, dtype=None, from_=0.0, to=1.0, *, generator=None, strides=None):
    """Numbers spread evenly over [from_, to)."""
    g = generator or default_generator
    shape, dtype = tuple(shape), _dtype_name(dtype)
    if dtype not in _DIGITS:
        raise _not_implemented("check_uniform_bounds", dtype)
    from_, to, limit = float(from_), float(to), _FLOAT_MAX[dtype]
    for name, value in (("from", from_), ("to", to)):
        if not -limit <= value <= limit:
            raise RuntimeError(f"{name} is out of bounds for {_C_NAME[dtype]}")
    if from_ > to:
        raise RuntimeError(f"uniform_ expects to return a [from, to) range, but found from={from_:g} > to={to:g}")
    if to - from_ > limit:
        raise RuntimeError(f"uniform_ expects to-from <= std::numeric_limits<{_KIND_NAME[dtype]}>::max(),"
                           f" but found to={to:g} and from={from_:g} which result in to-from to exceed the limit")
    finish = _ROUND[dtype]
    low_end, high_end = finish(from_), finish(to)
    if _wide(dtype) == "float32":
        base, span = _f32(from_), _f32(_f32(to) - _f32(from_))
        draw = lambda place: finish(_fma32(_uniform_float(g), span, base))
    else:
        base, span = from_, to - from_
        draw = lambda place: math.fma(_uniform_double(g), span, base)

    def below_end(place):
        value = draw(place)
        return low_end if value == high_end else value

    return _out(_fill(shape, strides, below_end), shape, dtype)


def normal_(shape, dtype=None, mean=0.0, std=1.0, *, generator=None, strides=None):
    """Normal numbers. 16 or more in row order are made in blocks; otherwise one at a time."""
    shape, dtype = tuple(shape), _dtype_name(dtype)
    return _out(_normal_values(shape, dtype, mean, std, generator or default_generator, strides), shape, dtype)


def _float_from(start, dtype):
    """`start`, moved up when start + 1 rounds below it in this float dtype."""
    after = _double_to_dtype(_int_to_float(start + 1, dtype), "int64")
    if after < start:
        return after + (1 << (abs(start + 1).bit_length() - 1 - _DIGITS[dtype] + 1))
    return start


def _float_to(stop, dtype):
    """`stop`, moved down when stop - 1 rounds up to it in this float dtype."""
    before = _double_to_dtype(_int_to_float(stop - 1, dtype), "int64")
    if before >= stop:
        return before - (1 << (abs(stop - 1).bit_length() - 1 - _DIGITS[dtype] + 1))
    return stop


def _check_in_range(first, last, dtype):
    if dtype in _DIGITS:
        low, high = -_FLOAT_MAX[dtype], _FLOAT_MAX[dtype]
    else:
        low, high = _INT_RANGE[dtype]
    for name, value in (("from", first), ("to - 1", last)):
        if not low <= value <= high:
            raise RuntimeError(f"{name} is out of bounds for {_C_NAME[dtype]}")


def _random_full(g, dtype):
    """random_() without bounds: 0 up to the dtype's largest, or to 2**digits for a float."""
    if dtype in ("int64", "float64"):
        word = _mt_next64(g)
    else:
        word = _mt_next(g)
    if dtype in _DIGITS:
        return _int_to_float(word % ((1 << _DIGITS[dtype]) + 1), dtype)
    return _int_to_dtype(word % (_INT_RANGE[dtype][1] + 1), dtype)


def _random_values(shape, dtype, bounds, g, strides=None):
    """Row-order whole numbers for random_(), random_(to) and random_(from, to)."""
    if not bounds:
        return _fill(shape, strides, lambda place: _random_full(g, dtype))
    start, stop = (0, bounds[0]) if len(bounds) == 1 else bounds
    for bound in (start, stop):
        if bound is not None and not _INT64_MIN <= bound <= _INT64_MAX:
            raise ValueError("Overflow when unpacking long long")
    if stop is None and start == _INT64_MIN:
        if math.prod(shape) == 0:
            return []
        if dtype in ("float16", "bool"):
            raise _not_implemented("random_full_64_bits_range_kernel_cpu", dtype)
        if dtype not in ("int64", "float64", "float32"):
            raise RuntimeError("random_full_64_bits_range_kernel_cpu handles only int64, double, float and bfloat16")
        return _fill(shape, strides, lambda place: _int_to_dtype(_int_to_dtype(_mt_next64(g), "int64"), dtype))
    if stop is not None:
        if start >= stop:
            raise RuntimeError(f"random_ expects 'from' to be less than 'to', but got from={start} >= to={stop}")
        if dtype in _DIGITS:
            start, stop = _float_from(start, dtype), _float_to(stop, dtype)
            if start >= stop:
                raise RuntimeError("random_ expects 'from' casted to dtype to be less than 'to' casted to dtype,"
                                   f" but got from={start} >= to={stop}")
        last = stop - 1
    elif dtype in _DIGITS:
        last, start = 1 << _DIGITS[dtype], _float_from(start, dtype)
        if start >= last:
            raise RuntimeError("random_ expects 'from' casted to dtype to be less than or equal to 'to_inc' casted"
                               f" to dtype, but got from={start} > to_inc={last}")
    else:
        last = _INT_RANGE[dtype][1]
    _check_in_range(start, last, dtype)
    span = last - start + 1
    return _fill(shape, strides, lambda place: _int_to_dtype(_int_from_to(g, span, start), dtype))


def random_(shape, dtype=None, *bounds, generator=None, strides=None):
    """Whole numbers: random_(shape, dtype), with `to`, or with `from, to` (to may be None: no upper end)."""
    shape, dtype = tuple(shape), _dtype_name(dtype)
    return _out(_random_values(shape, dtype, bounds, generator or default_generator, strides), shape, dtype)


def bernoulli_(shape, dtype=None, p=0.5, *, generator=None, strides=None):
    """Ones with probability p and zeros otherwise; p is a number or a float tensor that fits the shape."""
    g = generator or default_generator
    shape, dtype = tuple(shape), _dtype_name(dtype)
    one, zero = _int_to_dtype(1, dtype), _int_to_dtype(0, dtype)
    if not isinstance(p, tuple):
        if not 0 <= p <= 1:
            raise RuntimeError(f"bernoulli_ expects p to be in [0, 1], but got p={p:g}")
        return _out(_fill(shape, strides, lambda place: one if _uniform_double(g) < p else zero), shape, dtype)
    chances, p_shape, p_dtype = p
    if len(p_shape) > len(shape):
        raise RuntimeError(f"expand(size={list(shape)}): the number of sizes provided ({len(shape)}) must be greater"
                           f" or equal to the number of dimensions in the tensor ({len(p_shape)})")
    chances = _expand(chances, p_shape, shape)
    if p_dtype not in _DIGITS:
        raise _not_implemented("bernoulli_tensor_cpu_p_", p_dtype)
    uniform = _uniform_double if p_dtype == "float64" else _uniform_float

    def draw(place):
        chance = chances[place]
        if not 0 <= chance <= 1:
            raise RuntimeError("Expected p_in >= 0 && p_in <= 1 to be true, but got false.  (Could this error"
                               " message be improved?  If so, please report an enhancement request to PyTorch.)")
        return one if uniform(g) < chance else zero

    return _out(_fill(shape, strides, draw), shape, dtype)


def exponential_(shape, dtype=None, lambd=1.0, *, generator=None, strides=None):
    """Exponential numbers with rate lambd."""
    g = generator or default_generator
    shape, dtype, rate = tuple(shape), _dtype_name(dtype), float(lambd)
    if not rate > 0.0:
        raise RuntimeError(f"exponential_ expects lambda > 0.0, but found lambda={rate:g}")
    if math.prod(shape) == 0:
        return _out([], shape, dtype)
    if dtype not in _DIGITS:
        raise RuntimeError("Exponential distribution is a continuous probability distribution."
                           f" dtype must be a floating point but you specified {_KIND_NAME[dtype]}")
    finish = _ROUND[dtype]
    return _out(_fill(shape, strides, lambda place: finish(_exponential(g, rate))), shape, dtype)


def geometric_(shape, dtype, p, *, generator=None, strides=None):
    """How many tries until the first success, each succeeding with probability p."""
    g = generator or default_generator
    shape, dtype, p = tuple(shape), _dtype_name(dtype), float(p)
    if not 0 < p < 1:
        raise RuntimeError(f"geometric_ expects p to be in (0, 1), but got p={p:g}")
    if dtype == "bool" and math.prod(shape) > 0:
        raise _not_implemented("geometric_cpu", dtype)
    log_miss = math.log1p(-p)
    return _out(_fill(shape, strides, lambda place: _double_to_dtype(_geometric(g, log_miss), dtype)), shape, dtype)


def cauchy_(shape, dtype=None, median=0.0, sigma=1.0, *, generator=None, strides=None):
    """Cauchy numbers."""
    g = generator or default_generator
    shape, dtype, median, sigma = tuple(shape), _dtype_name(dtype), float(median), float(sigma)
    if not sigma > 0.0:
        raise RuntimeError(f"cauchy_ expects sigma > 0.0, but found sigma={sigma:g}")
    if dtype not in _DIGITS:
        raise RuntimeError("Cauchy distribution is a continuous probability distribution."
                           f" dtype must be a floating point but you specified {_C_NAME[dtype]}")
    finish = _ROUND[dtype]
    return _out(_fill(shape, strides, lambda place: finish(_cauchy(g, median, sigma))), shape, dtype)


def log_normal_(shape, dtype=None, mean=1.0, std=2.0, *, generator=None, strides=None):
    """Numbers whose logarithm is normal."""
    g = generator or default_generator
    shape, dtype, mean, std = tuple(shape), _dtype_name(dtype), float(mean), float(std)
    if not std > 0.0:
        raise RuntimeError(f"log_normal_ expects std > 0.0, but found std={std:g}")
    if math.prod(shape) == 0:
        return _out([], shape, dtype)
    if dtype not in _DIGITS:
        raise _not_implemented("log_normal_cpu", dtype)
    finish = _ROUND[dtype]
    return _out(_fill(shape, strides, lambda place: finish(_log_normal(g, mean, std))), shape, dtype)


# ---------------------------------------------------------------- making new tensors

def rand(*args, size=None, generator=None, dtype=None):
    """A new tensor of numbers spread evenly over [0, 1)."""
    return uniform_(_shape_of(args if size is None else (size,)), dtype, generator=generator)


def randn(*args, size=None, generator=None, dtype=None):
    """A new tensor of standard normal numbers."""
    return normal_(_shape_of(args if size is None else (size,)), dtype, generator=generator)


def randint(*args, low=None, high=None, size=None, generator=None, dtype=None):
    """randint(high, size) or randint(low, high, size): a new tensor of whole numbers in [low, high)."""
    given = list(args)
    if size is None and given:
        size = given.pop()
    if high is None and given:
        high = given.pop()
    if low is None:
        low = given.pop() if given else 0
    for name, value in (("low", low), ("high", high)):
        if given or not isinstance(value, int):
            raise TypeError(f"randint(): argument '{name}' must be int, not {type(value).__name__}")
    if not isinstance(size, (tuple, list)):
        raise TypeError(f"randint(): argument 'size' must be tuple of ints, not {type(size).__name__}")
    return random_(_shape_of((size,)), _dtype_name(dtype, "int64"), low, high, generator=generator)


def randperm(n, *, generator=None, dtype=None):
    """The numbers 0 to n - 1 in random order."""
    g = generator or default_generator
    shape, dtype = _shape_of((n,)), _dtype_name(dtype, "int64")
    if dtype == "bool":
        raise _not_implemented("randperm", dtype)
    if dtype in _DIGITS:
        if n > (1 << _DIGITS[dtype]) + 1:
            raise RuntimeError(f"n cannot be greater than {(1 << _DIGITS[dtype]) + 1} for"
                               f" {_KIND_NAME[dtype]} type.")
    elif n > 0 and n - 1 > _INT_RANGE[dtype][1]:
        raise RuntimeError(f"value cannot be converted to type {dtype}_t without overflow")
    return _out([_int_to_dtype(i, dtype) for i in _shuffled(g, n)], shape, dtype)


def _shuffled(g, n):
    """0 to n - 1 shuffled: by swaps from the front when n is small, grown from the inside when large."""
    if n < _MASK32 // 20:
        order = list(range(n))
        for i in range(n - 1):
            other = i + _mt_next(g) % (n - i)
            order[i], order[other] = order[other], order[i]
        return order
    order = []
    for i in range(n):
        other = _mt_next64(g) % (i + 1)
        order.append(i)
        order[i] = order[other]
        order[other] = i
    return order


def _broadcast(a, b):
    """The shape two shapes spread out to together."""
    size = max(len(a), len(b))
    a, b = (1,) * (size - len(a)) + tuple(a), (1,) * (size - len(b)) + tuple(b)
    for d, (m, n) in enumerate(zip(a, b)):
        if m != n and m != 1 and n != 1:
            raise RuntimeError(f"The size of tensor a ({m}) must match the size of tensor b ({n})"
                               f" at non-singleton dimension {d}")
    return tuple(n if m == 1 else m for m, n in zip(a, b))


def _expand(flat, shape, target):
    """The values of a tensor spread out to a larger shape, in row order."""
    if tuple(shape) == tuple(target):
        return flat
    if _broadcast(shape, target) != tuple(target):
        raise RuntimeError(f"The expanded size of the tensor {list(target)} must match the existing size {list(shape)}")
    shape = (1,) * (len(target) - len(shape)) + tuple(shape)
    places, step = [0], 1
    steps = []
    for n in reversed(shape):
        steps.append(0 if n == 1 else step)
        step *= n
    for n, move in zip(target, reversed(steps)):
        places = [place + i * move for place in places for i in range(n)]
    return [flat[place] for place in places]


def _arith_dtype(dtype, other_dtype, other_is_single):
    """The dtype an in-place operation is worked out in; a 0-d operand does not widen it."""
    if other_dtype not in _DIGITS or other_is_single:
        return dtype
    return max(dtype, other_dtype, key=lambda name: _DIGITS.get(name, 0))


def _apply(flat, shape, dtype, other, operation):
    """flat = operation(flat, other) in place, with PyTorch's rounding."""
    values, other_shape, other_dtype = other
    common = _arith_dtype(dtype, other_dtype, len(other_shape) == 0 and len(shape) > 0)
    if dtype not in _DIGITS:
        if common in _DIGITS:
            raise RuntimeError(f"result type {_KIND_NAME[common]} can't be cast to the desired output type"
                               f" {_KIND_NAME[dtype]}")
        return flat
    inner, common = _ROUND[_wide(common)], _ROUND[common]
    finish = _ROUND[dtype]
    return [finish(common(inner(operation(x, inner(y))))) for x, y in zip(flat, _expand(values, other_shape, shape))]


def normal(mean=0.0, std=1.0, size=None, *, generator=None, dtype=None):
    """Normal numbers: mean and std are numbers (then give a size) or tensors, one of each per element."""
    g = generator or default_generator
    if size is not None:
        if not isinstance(size, (tuple, list)):
            raise TypeError(f"normal(): argument 'size' must be tuple of ints, not {type(size).__name__}")
        return normal_(_shape_of((size,)), dtype, mean, std, generator=g)
    mean_given, std_given = isinstance(mean, tuple), isinstance(std, tuple)
    if not mean_given and not std_given:
        raise TypeError("normal(): two numbers need a size; otherwise mean or std must be a tensor")
    if std_given and not all(value >= 0 for value in std[0]):
        raise RuntimeError("normal expects all elements of std >= 0.0")
    if not std_given:
        _, shape, out_dtype = mean
        flat = _normal_values(shape, out_dtype, 0.0, std, g)
    else:
        shape = _broadcast(mean[1], std[1]) if mean_given else std[1]
        out_dtype = mean[2] if mean_given else std[2]
        flat = _normal_values(shape, out_dtype, 0.0, 1.0, g)
        flat = _apply(flat, shape, out_dtype, std, lambda x, y: x * y)
        if not mean_given:
            mean = [_ROUND[out_dtype](mean)], (), out_dtype
    return _out(_apply(flat, shape, out_dtype, mean, lambda x, y: x + y), shape, out_dtype)


def bernoulli(input, p=None, *, generator=None):
    """Zeros and ones shaped like input: ones with probability p, or with input's own values as chances."""
    flat, shape, dtype = input
    return bernoulli_(shape, dtype, input if p is None else p, generator=generator)


# ---------------------------------------------------------------- multinomial

def _running_totals(weights, dtype):
    """The weights added up from the left and divided by their total, in float32 for float16 weights."""
    finish = _ROUND[_wide(dtype)]
    total, totals = 0.0, []
    for weight in weights:
        if not weight >= 0:
            raise RuntimeError("invalid multinomial distribution (encountering probability entry < 0)")
        if math.isinf(weight):
            raise RuntimeError("invalid multinomial distribution (encountering probability entry = infinity or NaN)")
        total = finish(total + weight)
        totals.append(total)
    if not total > 0:
        raise RuntimeError("invalid multinomial distribution (sum of probabilities <= 0)")
    return [finish(value / total) for value in totals]


def _first_at_least(totals, u):
    """The first place whose total is at least u, where the last counts as 1."""
    left, right = 0, len(totals)
    while left < right:
        middle = left + (right - left) // 2
        if (totals[middle] if middle < len(totals) - 1 else 1.0) < u:
            left = middle + 1
        else:
            right = middle
    return left


def _race(weights, shape, dtype, g, strides):
    """Each weight over an exponential number of its own: the largest scores are the ones drawn."""
    finish = _ROUND[dtype]

    def score(place):
        wait = finish(_exponential(g, 1.0))
        return finish(weights[place] / wait) if wait else math.inf

    return _fill(shape, strides, score)


def _largest(scores, count):
    """The places of the `count` largest scores, largest first.

    Equal scores come out in the order the C++ library's selection and sort happen to leave them, which is
    worked through step by step only when there are equal scores to place.
    """
    if count == 1:
        return [scores.index(max(scores))]
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
    if all(scores[a] != scores[b] for a, b in zip(ranked[:count], ranked[1:])):
        return ranked[:count]
    queue = [(score, i) for i, score in enumerate(scores)]
    if count * 64 <= len(queue):
        _partial_sort(queue, 0, count, len(queue))
    else:
        _select(queue, count - 1)
        if count > 1:
            _introsort(queue, 0, count - 1, 2 * ((count - 1).bit_length() - 1), True)
    return [i for _, i in queue[:count]]


def multinomial(input, num_samples, replacement=False, *, generator=None, strides=None):
    """num_samples places drawn per row with input's values as weights."""
    g = generator or default_generator
    flat, shape, dtype = input
    if dtype not in _DIGITS:
        raise RuntimeError(f"multinomial only supports floating-point dtypes for input, got: {_KIND_NAME[dtype]}")
    if len(shape) not in (1, 2):
        raise RuntimeError("prob_dist must be 1 or 2 dim")
    if num_samples <= 0:
        raise RuntimeError("cannot sample n_sample <= 0 samples")
    width = shape[-1]
    starts = [row * width for row in range(shape[0] if len(shape) == 2 else 1)]
    if not replacement and num_samples > width:
        raise RuntimeError("cannot sample n_sample > prob_dist.size(-1) samples without replacement")
    picks = []
    if replacement and num_samples > 1:
        for start in starts:
            totals = _running_totals(flat[start:start + width], dtype)
            picks += [_first_at_least(totals, _uniform_double(g)) for _ in range(num_samples)]
    else:
        if not all(0 <= weight < math.inf for weight in flat):
            raise RuntimeError("probability tensor contains either `inf`, `nan` or element < 0")
        if not all(any(flat[start:start + width]) for start in starts):
            raise RuntimeError("invalid multinomial distribution (sum of probabilities <= 0)")
        scores = _race(flat, shape, dtype, g, strides)
        for start in starts:
            picks += _largest(scores[start:start + width], num_samples)
    return _out(picks, tuple(shape[:-1]) + (num_samples,), "int64")


# ---------------------------------------------------------------- the C++ library's order for equal scores
# These follow the moves of libc++ 21's nth_element, sort and partial_sort on a list `a` of (score, place),
# largest score first. Ranges are [first, last).

def _before(x, y):
    return x[0] > y[0]


def _swap(a, i, j):
    a[i], a[j] = a[j], a[i]


def _stable_sort(a, first, last):
    """What an insertion sort leaves: equal scores keep their order."""
    a[first:last] = sorted(a[first:last], key=lambda item: -item[0])


def _sort3(a, x, y, z):
    """Put three places in order; whether anything moved."""
    if not _before(a[y], a[x]):
        if not _before(a[z], a[y]):
            return False
        _swap(a, y, z)
        if _before(a[y], a[x]):
            _swap(a, x, y)
        return True
    if _before(a[z], a[y]):
        _swap(a, x, z)
        return True
    _swap(a, x, y)
    if _before(a[z], a[y]):
        _swap(a, y, z)
    return True


def _in_order(a, first, last):
    return not any(_before(a[i + 1], a[i]) for i in range(first, last - 1))


def _select(a, nth):
    """Put the element that belongs at `nth` there, with none that belongs after it in front."""
    first, last = 0, len(a)
    while nth != last:
        size = last - first
        if size <= 3:
            _stable_sort(a, first, last)
            return
        if size <= 7:
            for i in range(first, last - 1):
                best = i
                for j in range(i + 1, last):
                    if _before(a[j], a[best]):
                        best = j
                if best != i:
                    _swap(a, i, best)
            return
        middle = first + size // 2
        i, j = first, last - 1
        moved = _sort3(a, first, middle, j)
        if not _before(a[i], a[middle]):
            j -= 1
            while j != i and not _before(a[j], a[middle]):
                j -= 1
            if j == i:
                first = _split_off_equals(a, first, last)
                if first is None or nth < first:
                    return
                continue
            _swap(a, i, j)
            moved = True
        i += 1
        if i < j:
            while True:
                while _before(a[i], a[middle]):
                    i += 1
                j -= 1
                while not _before(a[j], a[middle]):
                    j -= 1
                if i >= j:
                    break
                _swap(a, i, j)
                moved = True
                if middle == i:
                    middle = j
                i += 1
        if i != middle and _before(a[middle], a[i]):
            _swap(a, i, middle)
            moved = True
        if nth == i:
            return
        if not moved and (_in_order(a, first, i) if nth < i else _in_order(a, i, last)):
            return
        if nth < i:
            last = i
        else:
            first = i + 1


def _split_off_equals(a, first, last):
    """Gather the elements equal to the first one, when none comes before it, at the front of the range.

    Gives the place after them, or None when there is nothing left to part.
    """
    i, j = first + 1, last - 1
    if not _before(a[first], a[j]):
        while True:
            if i == j:
                return None
            if _before(a[first], a[i]):
                _swap(a, i, j)
                i += 1
                break
            i += 1
    if i == j:
        return None
    while True:
        while not _before(a[first], a[i]):
            i += 1
        j -= 1
        while _before(a[first], a[j]):
            j -= 1
        if i >= j:
            return i
        _swap(a, i, j)
        i += 1


def _introsort(a, first, last, depth, leftmost):
    """Sort a range by quicksort with short stretches left to insertion."""
    while True:
        size = last - first
        if size < 24:
            _stable_sort(a, first, last)
            return
        if depth == 0:
            _partial_sort(a, first, last, last)
            return
        depth -= 1
        middle = first + size // 2
        if size > 128:
            _sort3(a, first, middle, last - 1)
            _sort3(a, first + 1, middle - 1, last - 2)
            _sort3(a, first + 2, middle + 1, last - 3)
            _sort3(a, middle - 1, middle, middle + 1)
            _swap(a, first, middle)
        else:
            _sort3(a, middle, first, last - 1)
        if not leftmost and not _before(a[first - 1], a[first]):
            first = _part_equals_left(a, first, last)
            continue
        pivot, untouched = _part_equals_right(a, first, last)
        if untouched:
            left_done = _try_insertion(a, first, pivot)
            if _try_insertion(a, pivot + 1, last):
                if left_done:
                    return
                last = pivot
                continue
            if left_done:
                first = pivot + 1
                continue
        _introsort(a, first, pivot, depth, leftmost)
        leftmost = False
        first = pivot + 1


def _try_insertion(a, first, last):
    """Insertion sort that gives up after 8 moved elements; whether the range ended up sorted."""
    if last - first <= 5:
        _stable_sort(a, first, last)
        return True
    _stable_sort(a, first, first + 3)
    moves = 0
    for i in range(first + 3, last):
        if _before(a[i], a[i - 1]):
            _stable_sort(a, first, i + 1)
            moves += 1
            if moves == 8:
                return i + 1 == last
    return True


def _part_equals_right(a, first, last):
    """Part a range around its first element, equals to the right: (the pivot's place, nothing was swapped)."""
    begin, pivot = first, a[first]
    first += 1
    while _before(a[first], pivot):
        first += 1
    last -= 1
    if begin == first - 1:
        while first < last and not _before(a[last], pivot):
            last -= 1
    else:
        while not _before(a[last], pivot):
            last -= 1
    untouched = first >= last
    while first < last:
        _swap(a, first, last)
        first += 1
        while _before(a[first], pivot):
            first += 1
        last -= 1
        while not _before(a[last], pivot):
            last -= 1
    a[begin] = a[first - 1]
    a[first - 1] = pivot
    return first - 1, untouched


def _part_equals_left(a, first, last):
    """Part a range around its first element, equals to the left; gives the place after them."""
    begin, end, pivot = first, last, a[first]
    first += 1
    while first < end and not _before(pivot, a[first]):
        first += 1
    if first < last:
        last -= 1
        while _before(pivot, a[last]):
            last -= 1
    while first < last:
        _swap(a, first, last)
        first += 1
        while not _before(pivot, a[first]):
            first += 1
        last -= 1
        while _before(pivot, a[last]):
            last -= 1
    a[begin] = a[first - 1]
    a[first - 1] = pivot
    return first


def _sift_down(a, first, size, start):
    """Let the element at first + start sink to its place in the heap."""
    child = 2 * start + 1
    if child >= size:
        return
    if child + 1 < size and _before(a[first + child], a[first + child + 1]):
        child += 1
    if _before(a[first + child], a[first + start]):
        return
    top = a[first + start]
    while True:
        a[first + start] = a[first + child]
        start, child = child, 2 * child + 1
        if child >= size:
            break
        if child + 1 < size and _before(a[first + child], a[first + child + 1]):
            child += 1
        if _before(a[first + child], top):
            break
    a[first + start] = top


def _pop_heap(a, first, size):
    """Move the heap's top to the end of its range."""
    top, hole = a[first], 0
    while 2 * hole + 1 < size:
        child = 2 * hole + 1
        if child + 1 < size and _before(a[first + child], a[first + child + 1]):
            child += 1
        a[first + hole] = a[first + child]
        hole = child
    if hole == size - 1:
        a[first + hole] = top
        return
    item = a[first + hole] = a[first + size - 1]
    a[first + size - 1] = top
    while hole > 0 and _before(a[first + (hole - 1) // 2], item):
        a[first + hole] = a[first + (hole - 1) // 2]
        hole = (hole - 1) // 2
    a[first + hole] = item


def _partial_sort(a, first, middle, last):
    """Sort the elements that belong in [first, middle) into it, by a heap."""
    size = middle - first
    for start in range((size - 2) // 2, -1, -1):
        _sift_down(a, first, size, start)
    for i in range(middle, last):
        if _before(a[i], a[first]):
            _swap(a, i, first)
            _sift_down(a, first, size, 0)
    for left in range(size, 1, -1):
        _pop_heap(a, first, left)
