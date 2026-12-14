"""random, as far as PArty has it.

This is the same Mersenne Twister, seeded and sampled the same way, as in
CPython, so a seeded program draws the same numbers under both.
"""
_state: list[int] = []
_index = 624
_gauss_next = 0.0       # gauss() makes two numbers at a time and keeps one
_gauss_kept = False


def _init_genrand(s):
    global _state, _index
    _state = [0] * 624
    _state[0] = s & 0xFFFFFFFF
    for i in range(1, 624):
        prev = _state[i - 1]
        _state[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF
    _index = 624


def _init_by_array(key: list[int]):
    _init_genrand(19650218)
    i = 1
    j = 0
    n = len(key)
    k = 624 if 624 > n else n
    while k > 0:
        prev = _state[i - 1]
        _state[i] = ((_state[i] ^ ((prev ^ (prev >> 30)) * 1664525)) + key[j] + j) & 0xFFFFFFFF
        i += 1
        j += 1
        if i >= 624:
            _state[0] = _state[623]
            i = 1
        if j >= n:
            j = 0
        k -= 1
    k = 623
    while k > 0:
        prev = _state[i - 1]
        _state[i] = ((_state[i] ^ ((prev ^ (prev >> 30)) * 1566083941)) - i) & 0xFFFFFFFF
        i += 1
        if i >= 624:
            _state[0] = _state[623]
            i = 1
        k -= 1
    _state[0] = 0x80000000


def _twist(y, other):
    v = other ^ (y >> 1)
    if y & 1:
        v ^= 0x9908B0DF
    return v


def _next():
    """The next 32 random bits."""
    global _index
    if _index >= 624:
        if len(_state) == 0:
            seed(_rt_time_ns())
        s = _state      # the next 624 numbers, in three runs so that no index needs a remainder
        for k in range(227):
            s[k] = _twist((s[k] & 0x80000000) | (s[k + 1] & 0x7FFFFFFF), s[k + 397])
        for k in range(227, 623):
            s[k] = _twist((s[k] & 0x80000000) | (s[k + 1] & 0x7FFFFFFF), s[k - 227])
        s[623] = _twist((s[623] & 0x80000000) | (s[0] & 0x7FFFFFFF), s[396])
        _index = 0
    y = _state[_index]
    _index += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    return y


def seed(a):
    global _gauss_kept
    _gauss_kept = False
    a = abs(a)
    key = [a & 0xFFFFFFFF]
    if a >> 32:
        key.append(a >> 32)
    _init_by_array(key)


def getrandbits(k):
    if k < 0:
        raise ValueError("number of bits must be non-negative")
    if k > 63:
        raise OverflowError("PArty integers have 64 bits; ask for at most 63 random bits")
    if k == 0:
        return 0
    if k <= 32:
        return _next() >> (32 - k)
    low = _next()
    return low | ((_next() >> (64 - k)) << 32)


def random() -> float:
    a = _next() >> 5
    b = _next() >> 6
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)


def uniform(a, b) -> float:
    return a + (b - a) * random()


def gauss(mu=0.0, sigma=1.0) -> float:
    """A normally distributed number, drawn the way CPython draws it."""
    global _gauss_next, _gauss_kept
    if _gauss_kept:
        _gauss_kept = False
        return mu + _gauss_next * sigma
    x2pi = random() * 6.283185307179586
    g2rad = _libm_sqrt(-2.0 * _libm_log(1.0 - random()))
    _gauss_next = _libm_sin(x2pi) * g2rad
    _gauss_kept = True
    return mu + _libm_cos(x2pi) * g2rad * sigma


def _randbelow(n):
    if n <= 0:
        return 0
    bits = 0
    t = n
    while t:
        t >>= 1
        bits += 1
    r = getrandbits(bits)
    while r >= n:
        r = getrandbits(bits)
    return r


def randrange(start, stop):
    width = stop - start
    if width <= 0:
        raise ValueError(f"empty range in randrange({start}, {stop})")
    return start + _randbelow(width)


def randint(a, b):
    return randrange(a, b + 1)


def choice(seq):
    if len(seq) == 0:
        raise IndexError("Cannot choose from an empty sequence")
    return seq[_randbelow(len(seq))]


def shuffle(x):
    i = len(x) - 1
    while i > 0:
        j = _randbelow(i + 1)
        x[i], x[j] = x[j], x[i]
        i -= 1
