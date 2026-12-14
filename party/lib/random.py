"""random, as far as PArty has it.

This is the same Mersenne Twister, seeded and sampled the same way, as in
CPython, so a seeded program draws the same numbers under both.
"""
_state: list[int] = []
_index = 624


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


def _next():
    """The next 32 random bits."""
    global _index
    if len(_state) == 0:
        seed(_rt_time_ns())
    if _index >= 624:
        for k in range(624):
            y = (_state[k] & 0x80000000) | (_state[(k + 1) % 624] & 0x7FFFFFFF)
            v = _state[(k + 397) % 624] ^ (y >> 1)
            if y % 2 == 1:
                v ^= 0x9908B0DF
            _state[k] = v
        _index = 0
    y = _state[_index]
    _index += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    return y


def seed(a):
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
