# party: system
"""numpy.random's distributions, many numbers at a time.

A system module: Python that Party compiles, over the loops in _draws.s. What each distribution is, number by number,
is in _rng.py in plain Python; here is the same for whole arrays, with the same draws from the generator in the same
order, so that the numbers and the state afterwards are NumPy's to the last bit. Three ways lead there:

  * Where a number takes one uniform draw and a formula, the draws are made first and the formula is worked out on all
    the cores (`_by_formula`). The same for the formulas on one normal or one exponential number.
  * Where numbers are drawn again until they fit, and every attempt takes the same number of draws, attempts are made
    for as many numbers as are still wanted, all at once: that never draws too many.
  * Where that cannot be known, draws come out of a stream that gives back what is left (its layout is in _draws.s).

NumPy's C was compiled so that a * b + c is rounded once in places; pk_d_fma stands where it is.
"""

ST = 0

# The stream, and behind it the room this file works in.
Q_STILL, Q_MEM, Q_NORMALS, Q_EXPONENTIALS, Q_WORDS, Q_MT, Q_SPARE, Q_OLD, Q_KEPT, Q_BYTES, Q_WORDS32, Q_ANEW = 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104
Q_SLOT, Q_SLOT2, Q_SLOT3, Q_SLOT4 = 128, 192, 256, 320
Q_DRAWS, Q_EVEN, Q_BEFORE = 1024, 3072, 5120
Q_BTPE, Q_WALK, Q_FIRST, Q_JOB = 8192, 8704, 9728, 9984
Q_ROOM, Q_ROOM2, Q_ROOM3 = 10240, 14336, 18432
Q_SAVED, Q_FLOATS, Q_ROW, Q_ALL = 22528, 25088, 25216, 29440
BLOCK = 512                     # numbers to a room

# The loops of _front.fast.s that are called from here, by their addresses: [this * 8] in the table `begin` is given.
L_WORDS, L_WORDS32, L_DOUBLES, L_NORMALS, L_EXPONENTIALS, L_POLAR, L_JUMP, L_SHARE, L_POOL, L_MAKE, L_ADDRESS, L_BOUNDED, L_MASKED = 0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96
S_LOOPS, S_STREAM, S_TABLES, S_NAME_BITS, S_NAME_MEM, S_GOT, S_NUMBERS, S_SHAPE, S_ONE, S_NAME_MEMORY, S_ARRAY, S_FLOATS, S_STEPS, S_NAME_INV, S_NAME_ZIG, S_DOORS = 0, 128, 136, 144, 152, 160, 224, 256, 320, 328, 336, 344, 352, 400, 408, 1024
S_ALL = 16384

STD_GAMMA, GAMMA, BETA, CHISQUARE, F, NONCENTRAL_CHISQUARE, NONCENTRAL_F, CAUCHY, T, VONMISES = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
PARETO, WEIBULL, POWER, LAPLACE, GUMBEL, LOGISTIC, LOGNORMAL, RAYLEIGH, WALD, TRIANGULAR = 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
UNIFORM, NORMAL, EXPONENTIAL, INVERSE, EVEN, STD_NORMAL, STD_EXPONENTIAL = 21, 22, 23, 24, 25, 26, 27
BINOMIAL, NEGATIVE_BINOMIAL, POISSON, ZIPF, GEOMETRIC, HYPERGEOMETRIC, LOGSERIES = 40, 41, 42, 43, 44, 45, 46

MANY = 8192                     # from so many numbers on a formula is shared among the cores


def _fma(a: float, b: float, c: float) -> float:
    return __call("pk_d_fma", 3, 1, a, b, c)


# ---- the stream --------------------------------------------------------------------------------------

def _start(s: int, mem: int, spare: int, old: int, normals: int, exponentials: int):
    """A stream on a generator's state. `old`: the ways of RandomState, whose spare normal number is at `spare`."""
    which = __load64(mem)
    __store64(s, 0)
    __store64(s + 8, 0)
    __store64(s + Q_STILL, 0)
    __store64(s + Q_MEM, mem)
    __store64(s + Q_NORMALS, normals)
    __store64(s + Q_EXPONENTIALS, exponentials)
    if which <= 3:
        __store64(s + Q_WORDS, __load64(ST + S_LOOPS + L_WORDS))
        __store64(s + Q_WORDS32, __load64(ST + S_LOOPS + L_WORDS32))
    else:
        __store64(s + Q_WORDS, __extern("pk_d_sfc64") if which == 4 else __extern("pk_d_philox"))
        __store64(s + Q_WORDS32, __extern("pk_d_halves"))
    __store64(s + Q_MT, 1 if which == 3 else 0)
    __store64(s + Q_ANEW, 0)
    __store64(s + Q_SPARE, spare)
    __store64(s + Q_OLD, old)
    __store64(s + Q_KEPT, s + Q_BEFORE)
    __store64(s + Q_BYTES, 2528 if which == 3 else 112 if which == 5 else 56)
    __store64(s + Q_SLOT, -1)                   # as a float not a number: equal to no parameter
    __store64(s + Q_SLOT2, -1)
    __store64(s + Q_SLOT3, -1)
    __store64(s + Q_SLOT3 + 8, -1)
    __store64(s + Q_SLOT4, -1)
    __store64(s + Q_BTPE, -1)
    __store64(s + Q_WALK, -1)
    __store64(s + Q_FIRST, -1)


def _finish(s: int):
    """Gives back the draws that are left: the state as it was before they were made, and then only those that were used.
    (The half of a draw that is kept for the next one of 32 bits is not part of that.)"""
    if __load64(s) != __load64(s + 8):
        mem = __load64(s + Q_MEM)
        if __load64(s + Q_MT) != 0 and __load64(s + Q_ANEW) == 0:
            __store64(mem + 24, __load64(mem + 24) - (__load64(s + 8) - __load64(s)) // 4)       # (two words of 32 bits each)
            __store64(s, 0)
            __store64(s + 8, 0)
            return
        used = (__load64(s) - s - Q_DRAWS) // 8
        half = __load64(mem + 8)
        other = __load64(mem + 16)
        __c("memcpy", mem, s + Q_BEFORE, __load64(s + Q_BYTES))
        __store64(mem + 8, half)
        __store64(mem + 16, other)
        if used > 0:
            __call2(__load64(s + Q_WORDS), mem, s + Q_DRAWS, used)
        __store64(s, 0)
        __store64(s + 8, 0)


def _straight(s: int, n: int) -> bool:
    """Whether n numbers can be made by the loops of _front, which work on the state itself: no draws are waiting, and it is
    a generator they know."""
    return n >= 16 and __load64(s) == __load64(s + 8) and __load64(__load64(s + Q_MEM)) <= 3


def _evens(s: int, to: int, n: int):
    if _straight(s, n):
        __call2(__load64(ST + S_LOOPS + L_DOUBLES), __load64(s + Q_MEM), to, n)
    else:
        __c("pk_d_take", s, to, n)


def _normals(s: int, to: int, n: int):
    if __load64(s + Q_OLD) == 0 and _straight(s, n):
        __call2(__load64(ST + S_LOOPS + L_NORMALS), __load64(s + Q_MEM), to, n, __load64(s + Q_NORMALS))
    else:
        _kind_normal(s, s + Q_SLOT4)
        __c("pk_d_fill", s, to, n, s + Q_SLOT4, 0, 0, 0, 0)


def _exponentials(s: int, to: int, n: int):
    if __load64(s + Q_OLD) == 0 and _straight(s, n):
        __call2(__load64(ST + S_LOOPS + L_EXPONENTIALS), __load64(s + Q_MEM), to, n, __load64(s + Q_EXPONENTIALS))
        return
    _kind_exponential(s, s + Q_SLOT4)
    __c("pk_d_fill", s, to, n, s + Q_SLOT4, 0, 0, 0, 0)


# What pk_d_fill makes: [parameter][the loop for one number][two numbers that follow from the parameter]

def _kind_normal(s: int, slot: int):
    __store64(slot, -1)
    __store64(slot + 8, __extern("pk_d_in_normal") if __load64(s + Q_OLD) == 0 else __extern("pk_d_in_old_normal"))


def _kind_exponential(s: int, slot: int):
    __store64(slot, -1)
    __store64(slot + 8, __extern("pk_d_in_exponential") if __load64(s + Q_OLD) == 0 else __extern("pk_d_in_old_exponential"))


def _kind_gamma(s: int, slot: int, shape: float):
    if shape == __loadf(slot):
        return
    old = __load64(s + Q_OLD) != 0
    if shape == 1.0:
        _kind_exponential(s, slot)
    elif shape == 0.0:
        __store64(slot + 8, __extern("pk_d_in_zero"))
    elif shape < 1.0:
        __store64(slot + 8, __extern("pk_d_in_old_small_gamma") if old else __extern("pk_d_in_small_gamma"))
        __storef(slot + 16, 1.0 - shape)
        __storef(slot + 24, 1.0 / shape)
    else:
        __store64(slot + 8, __extern("pk_d_in_old_gamma") if old else __extern("pk_d_in_gamma"))
        b = shape - 1.0 / 3.0
        __storef(slot + 16, b)
        __storef(slot + 24, 1.0 / __call("sqrt", 1, 1, 9.0 * b))
    __storef(slot, shape)


def _gammas(s: int, to: int, n: int, shape: float):
    _kind_gamma(s, s + Q_SLOT, shape)
    __c("pk_d_fill", s, to, n, s + Q_SLOT, 0, 0, 0, 0)


# ---- one draw and a formula --------------------------------------------------------------------------

def _formula(code: int, old: int, p: int, n: int, a: float, b: float, c: float) -> int:
    """Turns the uniform, normal or exponential numbers at p into those of a distribution. Not 0 when one was 0 where
    that has to be drawn again."""
    end = p + n * 8
    at = p
    if code == LAPLACE:
        if __c("pk_d_laplace", p, n) != 0:
            return 1
        __call("pk_d_scaled", 2, 0, b, a, p, n)
    elif code == LOGISTIC:
        while at < end:
            u = __loadf(at)
            if u == 0.0:
                return 1
            __storef(at, __call("log", 1, 1, u / (1.0 - u)))
            at += 8
        __call("pk_d_scaled", 2, 0, b, a, p, n)
    elif code == GUMBEL:
        while at < end:
            u = __loadf(at)
            if u == 0.0:
                return 1
            __storef(at, -__call("log", 1, 1, -__call("log", 1, 1, 1.0 - u)))
            at += 8
        __call("pk_d_scaled", 2, 0, b, a, p, n)
    elif code == TRIANGULAR:
        room = __c("malloc", 24)
        __storef(room, a)
        __storef(room + 8, b)
        __storef(room + 16, c)
        __c("pk_d_triangular", p, n, room)
        __c("free", room)
    elif code == PARETO:
        if old != 0:
            while at < end:
                __storef(at, __call("exp", 1, 1, -__call("log", 1, 1, 1.0 - __loadf(at)) / a) - 1.0)
                at += 8
        else:
            while at < end:
                __storef(at, __call("expm1", 1, 1, __loadf(at) / a))
                at += 8
    elif code == WEIBULL:
        t = 1.0 / a
        if old != 0:
            while at < end:
                __storef(at, -__call("log", 1, 1, 1.0 - __loadf(at)))
                at += 8
            at = p
        while at < end:
            __storef(at, __call("pow", 2, 1, __loadf(at), t))
            at += 8
    elif code == POWER:
        t = 1.0 / a
        if old != 0:
            while at < end:
                __storef(at, 1.0 - __call("exp", 1, 1, __call("log", 1, 1, 1.0 - __loadf(at))))
                at += 8
        else:
            while at < end:
                __storef(at, -__call("expm1", 1, 1, -__loadf(at)))
                at += 8
        at = p
        while at < end:
            __storef(at, __call("pow", 2, 1, __loadf(at), t))
            at += 8
    elif code == RAYLEIGH:
        if old != 0:
            while at < end:
                __storef(at, a * __call("sqrt", 1, 1, -2.0 * __call("log1p", 1, 1, -__loadf(at))))
                at += 8
        else:
            while at < end:
                __storef(at, a * __call("sqrt", 1, 1, 2.0 * __loadf(at)))
                at += 8
    elif code == LOGNORMAL:
        __call("pk_d_scaled", 2, 0, b, a, p, n)
        while at < end:
            __storef(at, __call("exp", 1, 1, __loadf(at)))
            at += 8
    elif code == EXPONENTIAL:
        while at < end:
            __storef(at, a * -__call("log", 1, 1, 1.0 - __loadf(at)))
            at += 8
    elif code == INVERSE:
        while at < end:
            __storef(at, -__call("log1p", 1, 1, -__loadf(at)))
            at += 8
    elif code == GEOMETRIC:                     # a is log(1 - p)
        if old != 0:
            while at < end:
                __store64(at, __call("pk_d_cut", 1, 0, __call("pk_d_up", 1, 1, __call("pk_d_over", 2, 1, __call("log1p", 1, 1, -__loadf(at)), a))))
                at += 8
        else:
            while at < end:
                __store64(at, __call("pk_d_cut", 1, 0, __call("pk_d_up", 1, 1, __call("pk_d_over", 2, 1, -__loadf(at), a))))
                at += 8
    return 0


def formula_piece(j: int, first: int, count: int):
    """Some of the numbers of _by_formula, for a helper thread. With PCG64 each piece makes its own draws, from a copy of
    the state that is moved on to where they start. j: [to][code][old][a][b][c][went wrong][state or 0][loops]"""
    p = __load64(j) + first * 8
    if __load64(j + 56) != 0:
        mem = __c("malloc", 64)
        __c("memcpy", mem, __load64(j + 56), 56)
        __call2(__load64(__load64(j + 64) + L_JUMP), mem, first)
        __call2(__load64(__load64(j + 64) + L_DOUBLES), mem, p, count)
        __c("free", mem)
    if _formula(__load64(j + 8), __load64(j + 16), p, count, __loadf(j + 24), __loadf(j + 32), __loadf(j + 40)) != 0:
        __store64(j + 48, 1)


def _by_formula(s: int, code: int, source: int, to: int, n: int, a: float, b: float, c: float) -> bool:
    """n numbers that take one uniform (source EVEN), normal or exponential number each. False when a uniform one was 0,
    and nothing has been drawn then."""
    old = __load64(s + Q_OLD)
    if n == 1:
        if source == NORMAL:
            _normals(s, to, 1)
        elif source == EXPONENTIAL and old == 0:
            _exponentials(s, to, 1)
        else:
            __c("pk_d_take", s, to, 1)
        while _formula(code, old, to, 1, a, b, c) != 0:
            __c("pk_d_take", s, to, 1)
        return True
    mem = __load64(s + Q_MEM)
    j = s + Q_JOB
    __store64(j + 48, 0)
    __store64(j + 56, 0)
    if source == NORMAL:
        _normals(s, to, n)
    elif source == EXPONENTIAL and old == 0:
        _exponentials(s, to, n)
    elif n >= MANY and __load64(mem) == 1:
        __store64(j + 56, mem)
    else:
        _finish(s)                              # (what waits belongs to these numbers)
        __c("memcpy", s + Q_SAVED, mem, __load64(s + Q_BYTES))
        _evens(s, to, n)
    __store64(j, to)
    __store64(j + 8, code)
    __store64(j + 16, old)
    __storef(j + 24, a)
    __storef(j + 32, b)
    __storef(j + 40, c)
    __store64(j + 64, ST + S_LOOPS)
    if n < MANY:
        formula_piece(j, 0, n)
    else:
        __call1(__load64(ST + S_LOOPS + L_POOL), 0)
        __call2(__load64(ST + S_LOOPS + L_SHARE), __job("formula_piece"), j, n, 1024 if n < 131072 else n // 1024 * 8)
    if __load64(j + 48) != 0:
        if __load64(j + 56) == 0:
            _finish(s)
            __c("memcpy", mem, s + Q_SAVED, __load64(s + Q_BYTES))
        return False
    if __load64(j + 56) != 0:
        __call2(__load64(ST + S_LOOPS + L_JUMP), mem, n)
    return True


# ---- floats ------------------------------------------------------------------------------------------

def _johnk(s: int, to: int, n: int, a: float, b: float):
    """beta where neither parameter is above 1: two powers of uniform numbers, drawn again until their sum is 1 at most."""
    old = __load64(s + Q_OLD) != 0
    us = s + Q_ROOM
    xs = s + Q_ROOM2
    if not old and a < 3e-103 and b < 3e-103:   # so small that the answer is 0 or 1
        _evens(s, to, n)
        __call("pk_d_coins", 2, 0, a, a + b, to, n)
        return
    ia = __call("pk_d_over", 2, 1, 1.0, a)
    ib = __call("pk_d_over", 2, 1, 1.0, b)
    small = a < 0.02 and b < 0.02               # then the powers mostly come out as 0, which their logarithms tell sooner
    logs = s + Q_ROOM3
    while n > 0:
        m = n if n < BLOCK // 2 else BLOCK // 2
        _evens(s, us, 2 * m)
        if small:
            for i in range(m):
                __storef(logs + i * 16, __call("pk_d_over", 2, 1, __call("log", 1, 1, __loadf(us + i * 16)), a))
                __storef(logs + i * 16 + 8, __call("pk_d_over", 2, 1, __call("log", 1, 1, __loadf(us + i * 16 + 8)), b))
            for i in range(m):
                __storef(xs + i * 16, 0.0 if __loadf(logs + i * 16) < -750.0 else __call("pow", 2, 1, __loadf(us + i * 16), ia))
                __storef(xs + i * 16 + 8, 0.0 if __loadf(logs + i * 16 + 8) < -750.0 else __call("pow", 2, 1, __loadf(us + i * 16 + 8), ib))
        else:
            for i in range(m):
                __storef(xs + i * 16, __call("pow", 2, 1, __loadf(us + i * 16), ia))
            for i in range(m):
                __storef(xs + i * 16 + 8, __call("pow", 2, 1, __loadf(us + i * 16 + 8), ib))
        for i in range(m):
            x = __loadf(xs + i * 16)
            y = __loadf(xs + i * 16 + 8)
            xy = x + y
            if not xy <= 1.0:
                continue
            if x > 0.0 and y > 0.0 or old and xy > 0.0:
                x = x / xy
            else:                               # a power came out as 0: in logarithms
                u = __loadf(us + i * 16)
                v = __loadf(us + i * 16 + 8)
                if not old and not u + v > 0.0:
                    continue
                if small:
                    x = __loadf(logs + i * 16)
                    y = __loadf(logs + i * 16 + 8)
                else:
                    x = __call("pk_d_over", 2, 1, __call("log", 1, 1, u), a)
                    y = __call("pk_d_over", 2, 1, __call("log", 1, 1, v), b)
                if old:
                    top = x if x > y else y
                    x -= top
                    y -= top
                    x = __call("exp", 1, 1, x - __call("log", 1, 1, __call("exp", 1, 1, x) + __call("exp", 1, 1, y)))
                else:
                    __storef(xs, x - y)
                    __c("pk_d_from_logs", xs, 1)
                    x = __loadf(xs)
            __storef(to, x)
            to += 8
            n -= 1


def _pairs(s: int, code: int, to: int, n: int, a: float, b: float):
    """The distributions made of two numbers each, one of one kind and one of another."""
    one = s + Q_SLOT
    two = s + Q_SLOT2
    if code == BETA:
        _kind_gamma(s, one, a)
        _kind_gamma(s, two, b)
    elif code == F:
        _kind_gamma(s, one, a / 2.0)
        _kind_gamma(s, two, b / 2.0)
    elif code == T:
        _kind_normal(s, one)
        _kind_gamma(s, two, a / 2.0)
    elif code == CAUCHY:
        _kind_normal(s, one)
        _kind_normal(s, two)
    elif code == WALD:
        _kind_normal(s, one)
        __store64(two, -1)
        __store64(two + 8, __extern("pk_d_in_even"))
    else:                                       # the noncentral chisquare above 1
        _kind_gamma(s, one, (a - 1.0) / 2.0)
        _kind_normal(s, two)
    other = s + Q_ROOM
    still = __load64(s + Q_STILL)
    while n > 0:
        m = n if n < BLOCK else BLOCK
        __store64(s + Q_STILL, still + n - m)
        __c("pk_d_fill", s, to, m, one, other, two, 0, 0)
        if code == BETA:
            __c("pk_d_shared", to, other, m)
        elif code == F:
            __call("pk_d_f", 2, 0, a, b, to, other, m)
        elif code == T:
            __call("pk_d_student", 1, 0, __call("sqrt", 1, 1, a / 2.0), to, other, m)
        elif code == CAUCHY:
            __c("pk_d_ratio", to, other, m)
        elif code == WALD:
            __call("pk_d_wald", 2, 0, a, b, to, other, m, __load64(s + Q_OLD))
        else:
            _with_normal(to, other, m, __call("sqrt", 1, 1, b))
        to += m * 8
        n -= m
    __store64(s + Q_STILL, still)


def _with_normal(to: int, at: int, n: int, t: float):
    """The noncentral chisquare: from half a chisquare with a degree of freedom less (at `to`), the square of a normal
    number (at `at`) that is moved by t."""
    for i in range(n):
        x = __loadf(at + i * 8) + t
        __storef(to + i * 8, __call("pk_d_fma", 3, 1, x, x, 2.0 * __loadf(to + i * 8)))


def _noncentral_small(s: int, to: int, n: int, df: float, nonc: float):
    """The noncentral chisquare with 1 degree of freedom or less: a chisquare with a poisson number of them more."""
    kinds = 3                                   # worked out beforehand: for the numbers that are likely
    if nonc < 100.0:
        kinds = __call("pk_d_cut", 1, 0, nonc / 2.0 + 2.0 * __call("sqrt", 1, 1, nonc)) + 3
    for i in range(kinds):
        __store64(s + Q_ROOM3 + i * 32, -1)
        _kind_gamma(s, s + Q_ROOM3 + i * 32, (df + 2 * i) / 2.0)
    __call("pk_d_noncentral", 2, 0, nonc / 2.0, df, s, to, n, s + Q_ROOM3, s + Q_ROOM2, kinds)


def _noncentral(s: int, to: int, n: int, df: float, nonc: float):
    if nonc != nonc and __load64(s + Q_OLD) == 0:
        for i in range(n):
            __storef(to + i * 8, nonc)
    elif nonc == 0.0:
        _gammas(s, to, n, df / 2.0)
        _times(to, n, 2.0)
    elif 1.0 < df:
        _pairs(s, NONCENTRAL_CHISQUARE, to, n, df, nonc)
    else:
        _noncentral_small(s, to, n, df, nonc)


def _times(p: int, n: int, x: float):
    __call("pk_d_times", 1, 0, x, p, n)


def _noncentral_ratio(s: int, to: int, n: int, dfnum: float, dfden: float, nonc: float):
    """The noncentral f."""
    if nonc > 0.0 and 1.0 < dfnum:
        one = s + Q_SLOT
        two = s + Q_SLOT2
        three = s + Q_SLOT4
        other = s + Q_ROOM
        third = s + Q_ROOM2
        _kind_gamma(s, one, (dfnum - 1.0) / 2.0)
        _kind_normal(s, two)
        _kind_gamma(s, three, dfden / 2.0)
        still = __load64(s + Q_STILL)
        while n > 0:
            m = n if n < BLOCK else BLOCK
            __store64(s + Q_STILL, still + n - m)
            __c("pk_d_fill", s, to, m, one, other, two, third, three)
            _with_normal(to, other, m, __call("sqrt", 1, 1, nonc))
            for i in range(m):
                __storef(to + i * 8, __call("pk_d_over", 2, 1, __loadf(to + i * 8) * dfden, 2.0 * __loadf(third + i * 8) * dfnum))
            to += m * 8
            n -= m
        __store64(s + Q_STILL, still)
        return
    for i in range(n):
        _noncentral(s, to + i * 8, 1, dfnum, nonc)
        x = __loadf(to + i * 8) * dfden
        _gammas(s, to + i * 8, 1, dfden / 2.0)
        __storef(to + i * 8, __call("pk_d_over", 2, 1, x, 2.0 * __loadf(to + i * 8) * dfnum))


def _vonmises(s: int, to: int, n: int, mu: float, kappa: float):
    pi = 3.141592653589793
    old = __load64(s + Q_OLD) != 0
    if kappa != kappa:
        for i in range(n):
            __storef(to + i * 8, kappa)
        return
    if kappa < 1e-8:                            # as good as even all around
        _evens(s, to, n)
        for i in range(n):
            __storef(to + i * 8, pi * __call("pk_d_fma", 3, 1, 2.0, __loadf(to + i * 8), -1.0))
        return
    slot = s + Q_SLOT3
    if kappa > 1e6 and not old:                 # so narrow that a normal number, wrapped around, will do
        _normals(s, to, n)
        k = __call("sqrt", 1, 1, 1.0 / kappa)
        for i in range(n):
            x = __call("pk_d_fma", 3, 1, k, __loadf(to + i * 8), mu)
            if x < -pi:
                x += 2.0 * pi
            if x > pi:
                x -= 2.0 * pi
            __storef(to + i * 8, x)
        return
    if kappa != __loadf(slot + 8):
        __storef(slot + 8, kappa)
        if kappa < 1e-5:
            k = 1.0 / kappa + kappa
        else:
            r = 1.0 + __call("sqrt", 1, 1, _fma(4.0 * kappa, kappa, 1.0))
            rho = (r - __call("sqrt", 1, 1, 2.0 * r)) / (2.0 * kappa)
            k = _fma(rho, rho, 1.0) / (2.0 * rho)
        __storef(slot + 16, k)
    __storef(slot, mu)
    __c("pk_d_vonmises", s, to, n, slot)


def _floats(s: int, code: int, to: int, n: int, a: float, b: float, c: float):
    """n numbers of a distribution of floats, with the parameters a, b and c."""
    if code <= GAMMA or code == CHISQUARE:
        _gammas(s, to, n, a / 2.0 if code == CHISQUARE else a)
        if code != STD_GAMMA:
            _times(to, n, 2.0 if code == CHISQUARE else b)
    elif code == BETA and a <= 1.0 and b <= 1.0:
        _johnk(s, to, n, a, b)
    elif code == NONCENTRAL_CHISQUARE:
        _noncentral(s, to, n, a, b)
    elif code == NONCENTRAL_F:                  # [dfnum][dfden][nonc]
        _noncentral_ratio(s, to, n, a, b, c)
    elif code == VONMISES:
        _vonmises(s, to, n, a, b)
    elif code <= T or code == WALD:
        _pairs(s, code, to, n, a, b)
    elif code == WEIBULL and a == 0.0:
        __c("bzero", to, n * 8)
    elif code == NORMAL or code == STD_NORMAL:
        _normals(s, to, n)
        if code == NORMAL:
            __call("pk_d_scaled", 2, 0, b, a, to, n)
    elif code == EVEN or code == UNIFORM:
        _evens(s, to, n)
        if code == UNIFORM:                     # [low][high]
            __call("pk_d_scaled", 2, 0, b - a, a, to, n)
    elif __load64(s + Q_OLD) == 0 and (code == EXPONENTIAL or code == STD_EXPONENTIAL):
        _exponentials(s, to, n)
        if code == EXPONENTIAL:
            _times(to, n, a)
    elif code == STD_EXPONENTIAL:
        _by_formula(s, EXPONENTIAL, EVEN, to, n, 1.0, 0.0, 0.0)
    else:
        source = EVEN
        if code == LOGNORMAL:
            source = NORMAL
        elif code == PARETO or code == WEIBULL or code == POWER or code == RAYLEIGH:
            source = EXPONENTIAL
        if not _by_formula(s, code, source, to, n, a, b, c):
            for i in range(n):
                _by_formula(s, code, source, to + i * 8, 1, a, b, c)


# ---- whole numbers -----------------------------------------------------------------------------------

def _poissons(s: int, to: int, n: int, lam: float):
    if n < 2:
        slot = s + Q_SLOT3
        __storef(slot + 56, lam)
        __c("pk_d_poisson", s, to, n, slot, slot + 56, 0)
        return
    slot = s + Q_SLOT3
    if lam >= 10.0:
        b = _fma(2.53, __call("sqrt", 1, 1, lam), 0.931)
        __storef(slot, lam)
        __storef(slot + 16, b)
        __storef(slot + 24, 2.0 * _fma(0.02483, b, -0.059))
        __storef(slot + 40, 0.9277 - 3.6224 / (b - 2.0))
        __store64(slot + 48, 0)
        __c("pk_d_ptrs", s, to, n, slot)
    elif lam == 0.0:
        __c("bzero", to, n * 8)
    else:
        __storef(slot, __call("exp", 1, 1, -lam))
        __c("pk_d_product", s, to, n, slot)


def _binomial_steps(s: int, to: int, n: int, trials: int, p: float):
    """By inversion. The chances of 0, 1, 2 ... are the same for every number: they are worked out once, as many as can
    be asked for. [trials][p][how many][the chances ...]"""
    t = s + Q_WALK
    if trials != __load64(t) or p != __loadf(t + 8):
        q = 1.0 - p
        mean = trials * p
        if __load64(s + Q_OLD) != 0:
            x = __call("exp", 1, 1, trials * __call("log", 1, 1, q))
        else:
            x = __call("exp", 1, 1, trials * __call("log1p", 1, 1, -p))
        most = _fma(10.0, __call("sqrt", 1, 1, _fma(mean, q, 1.0)), mean)
        if most > float(trials):
            most = float(trials)
        bound = __call("pk_d_cut", 1, 0, most)
        __store64(t, trials)
        __storef(t + 8, p)
        __store64(t + 16, bound + 1)
        __storef(t + 24, x)
        for k in range(1, bound + 1):
            x = ((trials - k + 1) * p * x) / (k * q)
            __storef(t + 24 + k * 8, x)
    __c("pk_d_walk", s, to, n, t + 24, __load64(t + 16))


def _binomial_many(s: int, to: int, n: int, trials: int, p: float):
    """Where more than 30 are expected: what pk_d_btpe needs is worked out once."""
    t = s + Q_BTPE
    if trials != __load64(t) or p != __loadf(t + 8):
        __store64(t, trials)
        __storef(t + 8, p)
        __call("pk_d_btpe_slot", 1, 0, p, t, trials)
        __store64(t + 144, __load64(s + Q_OLD))
        __store64(t + 480, 0)
    if n >= 16 and __load64(t + 480) == 0:
        __store64(t + 480, 1)
        for k in range(41):
            __storef(t + 152 + k * 8, -1.0)
    __c("pk_d_btpe", s, to, n, t)


def _binomials(s: int, to: int, n: int, trials: int, p: float):
    if n < 8:                                   # what follows from the parameters is not worth keeping
        t = s + Q_JOB
        __store64(t, trials)
        __storef(t + 8, p)
        __c("pk_d_binomials", s, to, n, t, 0, t + 8, 0, s + Q_BTPE)
        return
    if __load64(s + Q_OLD) == 0 and (trials == 0 or p == 0.0):
        __c("bzero", to, n * 8)
        return
    r = p if p <= 0.5 else 1.0 - p
    if r * trials <= 30.0:
        _binomial_steps(s, to, n, trials, r)
    else:
        _binomial_many(s, to, n, trials, r)
    if not p <= 0.5:
        for i in range(n):
            __store64(to + i * 8, trials - __load64(to + i * 8))


def _zipfs(s: int, to: int, n: int, a: float):
    if a >= 1025.0:                             # (the legacy stream of NumPy never comes back from such a number)
        for i in range(n):
            __store64(to + i * 8, 1)
        return
    old = __load64(s + Q_OLD) != 0
    am1 = a - 1.0
    b = __call("pow", 2, 1, 2.0, am1)
    least = __call("pow", 2, 1, 9.223372036854775807e18, -am1)
    e = -1.0 / am1
    us = s + Q_ROOM
    xs = s + Q_ROOM2
    while n > 0:
        m = n if n < BLOCK // 2 else BLOCK // 2
        _evens(s, us, 2 * m)
        for i in range(m):
            u = __loadf(us + i * 16)
            if old:
                u = 1.0 - u
            else:
                u = __call("pk_d_fma", 3, 1, u, least, 1.0 - u)
            __storef(xs + i * 8, __call("pow", 2, 1, u, e))
        for i in range(m):
            x = __call("pk_d_down", 1, 1, __loadf(xs + i * 8))
            if x > 9.223372036854775807e18 or x < 1.0:
                continue
            t = __call("pow", 2, 1, 1.0 + 1.0 / x, am1)
            if __call("pk_d_over", 2, 1, __loadf(us + i * 16 + 8) * x * (t - 1.0), b - 1.0) <= t / b:
                __store64(to, __call("pk_d_cut", 1, 0, x))
                to += 8
                n -= 1


def _geometrics(s: int, to: int, n: int, p: float):
    if p >= 0.333333333333333333333333:         # counted along the sum of the chances
        t = s + Q_FIRST
        if p != __loadf(t):
            total = p
            step = p
            q = 1.0 - p
            __storef(t, p)
            __storef(t + 8, total)
            for k in range(1, 16):
                step *= q
                total += step
                __storef(t + 8 + k * 8, total)
            __storef(t + 136, total)
            __storef(t + 144, step)
            __storef(t + 152, q)
        __c("pk_d_first", s, to, n, t + 8, t + 136)
        return
    old = __load64(s + Q_OLD) != 0
    _by_formula(s, GEOMETRIC, EVEN if old else EXPONENTIAL, to, n, __call("log", 1, 1, 1.0 - p) if old else __call("log1p", 1, 1, -p), 0.0, 0.0)


def _turned(to: int, n: int, from_: int, sign: int):
    for i in range(n):
        __store64(to + i * 8, from_ + sign * __load64(to + i * 8))


def _hypergeometrics(s: int, to: int, n: int, good: int, bad: int, sample: int):
    """Few balls are taken out of the urn one by one, many by a ratio of two uniform numbers."""
    old = __load64(s + Q_OLD) != 0
    t = s + Q_SLOT
    total = good + bad
    few = good if good < bad else bad
    if old and sample <= 10:
        if sample <= 0:
            __c("bzero", to, n * 8)
            return
        __storef(t, float(few))
        __storef(t + 8, float(total - sample))
        __store64(t + 16, sample)
        __c("pk_d_old_urn", s, to, n, t)
        if good > bad:
            _turned(to, n, sample, -1)
        return
    if not old and (sample < 10 or sample > total - 10):
        most = sample > total // 2              # then those that stay are drawn
        __store64(t, good)
        __store64(t + 8, total)
        __store64(t + 16, total - sample if most else sample)
        if __load64(s + Q_MT) != 0:
            _finish(s)                          # (these come from the generator itself)
        __c("pk_d_urn", s, to, n, t)
        if not most:
            _turned(to, n, good, -1)
        return
    many = bad if good < bad else good
    m = sample if sample < total - sample else total - sample
    middle = __c("pk_d_ratio_slot", t, total, few, many, m, sample, 1 if old else 0)
    __storef(t + 16, __call("pk_d_ways", 0, 1, s, middle, 0, t))
    __c("pk_d_ratios", s, to, n, t)
    if good > bad and m < sample:
        _turned(to, n, good - m, 1)
    elif good > bad:
        _turned(to, n, m, -1)
    elif m < sample:
        _turned(to, n, good, -1)


def _wholes(s: int, code: int, to: int, n: int, a: int, b: int, c: int):
    """n whole numbers of a distribution; a, b and c are where its parameters are."""
    if code == POISSON:
        _poissons(s, to, n, __loadf(a))
    elif code == BINOMIAL:
        _binomials(s, to, n, __load64(a), __loadf(b))
    elif code == GEOMETRIC:
        _geometrics(s, to, n, __loadf(a))
    elif code == NEGATIVE_BINOMIAL:
        p = __loadf(b)
        _kind_gamma(s, s + Q_SLOT, __loadf(a))
        __call("pk_d_negative", 1, 0, __call("pk_d_over", 2, 1, 1.0 - p, p), s, to, n, s + Q_SLOT, s + Q_SLOT3)
    elif code == ZIPF:
        _zipfs(s, to, n, __loadf(a))
    elif code == HYPERGEOMETRIC:
        _hypergeometrics(s, to, n, __load64(a), __load64(b), __load64(c))
    elif code == LOGSERIES:
        t = s + Q_SLOT3
        __storef(t, __loadf(a))
        __storef(t + 8, __call("log1p", 1, 1, -__loadf(a)))
        __c("pk_d_logseries", s, to, n, t)


def _draw(s: int, code: int, to: int, n: int, a: int, b: int, c: int):
    if code < BINOMIAL:
        _floats(s, code, to, n, __loadf(a), __loadf(b), __loadf(c))
    else:
        _wholes(s, code, to, n, a, b, c)


def _draw_each(s: int, code: int, to: int, n: int, a: int, b: int, c: int, sa: int, sb: int, sc: int):
    """The same where every number has parameters of its own: those are at a, b and c, and the next ones sa, sb and sc bytes
    after them. Where they only stretch and move a number, or come into a formula, all the numbers are drawn at once."""
    old = __load64(s + Q_OLD) != 0
    if code == NORMAL or code == LAPLACE or code == GUMBEL or code == LOGISTIC or code == LOGNORMAL:
        if code == LOGNORMAL:
            _normals(s, to, n)
        else:
            _floats(s, code if code != NORMAL else STD_NORMAL, to, n, 0.0, 1.0, 0.0)
        __c("pk_d_scaled_each", to, n, b, a, sb, sa)
        if code == LOGNORMAL:
            for i in range(n):
                __storef(to + i * 8, __call("exp", 1, 1, __loadf(to + i * 8)))
        return
    if code == EXPONENTIAL or code == RAYLEIGH:
        _floats(s, code, to, n, 1.0, 0.0, 0.0)
        __c("pk_d_times_each", to, n, a, sa)
        return
    if code == PARETO or code == POWER or code == WEIBULL:
        some = False                            # (a weibull number with the shape 0 takes no draw)
        if code == WEIBULL:
            for i in range(n):
                if __loadf(a + i * sa) == 0.0:
                    some = True
        if not some:
            if old:
                _evens(s, to, n)
            else:
                _exponentials(s, to, n)
            for i in range(n):
                _formula(code, 1 if old else 0, to + i * 8, 1, __loadf(a + i * sa), 0.0, 0.0)
            return
    if code <= GAMMA or code == CHISQUARE:
        if sa == 8:
            __c("pk_d_gammas", s, to, n, a, 1 if code == CHISQUARE else 0)
        else:
            _gammas(s, to, n, __loadf(a))
        if code == CHISQUARE:
            _times(to, n, 2.0)
        elif code == GAMMA:
            __c("pk_d_times_each", to, n, b, sb)
        return
    if code == POISSON:
        __c("pk_d_poisson", s, to, n, s + Q_SLOT3, a, sa)
        return
    if code == BINOMIAL:
        __c("pk_d_binomials", s, to, n, a, sa, b, sb, s + Q_BTPE)
        return
    for i in range(n):
        __store64(s + Q_STILL, n - i - 1)
        _draw(s, code, to + i * 8, 1, a + i * sa, b + i * sb, c + i * sc)


# ---- 32-bit floats -----------------------------------------------------------------------------------

def _floats32(s: int, code: int, to: int, n: int, a: int, sa: int):
    """Uniform, normal, exponential and gamma numbers as 32-bit floats; the shapes of the last are at a, sa bytes apart."""
    mem = __load64(s + Q_MEM)
    if code == EVEN:
        __call2(__load64(s + Q_WORDS32), mem, to, n)
        __c("pk_d_evens_f", to, n)
        return
    f = s + Q_FLOATS
    tables = __load64(ST + S_TABLES) + 13488
    __store64(f, 0)
    __store64(f + 8, 0)
    __store64(f + 16, mem)
    __store64(f + 24, tables)
    __store64(f + 32, tables + 3080)
    __store64(f + 40, __load64(s + Q_WORDS32))
    __store64(f + 48, s + Q_ROOM)
    if code == STD_NORMAL:
        __c("pk_d_normals_f", f, to, n)
    elif code == STD_EXPONENTIAL:
        __c("pk_d_exponentials_f", f, to, n)
    elif code == INVERSE:
        __c("pk_d_inverses_f", f, to, n)
    elif sa == 0:
        if __call("pk_d_single", 1, 1, __loadf(a)) == 0.0:      # nothing is drawn for these
            __c("bzero", to, n * 4)
        else:
            __c("pk_d_gammas_f", f, to, n, a, 0)
    else:                                       # (one of them may take none: nothing is fetched ahead)
        for i in range(n):
            __c("pk_d_gammas_f", f, to + i * 4, 1, a + i * sa, 0)


def fill32(mem: int, to: int, code: int, n: int, a: int, sa: int):
    """For _rng.py: as fill, 32-bit floats."""
    _floats32(_begun(mem, mem, 0), code, _at(to), n, _at(a), sa)


def words(mem: int, to: int, n: int, bits: int):
    """For _rng.py: a generator's own draws, of 64 or 32 bits."""
    s = _begun(mem, mem, 0)
    __call2(__load64(s + (Q_WORDS if bits == 64 else Q_WORDS32)), __load64(s + Q_MEM), _at(to), n)


def _begun(mem: int, spare: int, old: int) -> int:
    """A stream on a state that Python holds (a bytearray), `spare` the one with the legacy normal number."""
    tables = __load64(ST + S_TABLES)
    s = __load64(ST + S_STREAM)
    _start(s, __c("PyByteArray_AsString", mem), __c("PyByteArray_AsString", spare) + 2528, old, tables, tables + 6240)
    return s


def _at(array: int) -> int:
    return __call1(__load64(ST + S_LOOPS + L_ADDRESS), array)


def fill(mem: int, spare: int, old: int, code: int, to: int, n: int, a: int, b: int, c: int, sa: int, sb: int, sc: int):
    """For _rng.py: n numbers of a distribution to the array `to`. Its parameters are in the arrays a, b and c, and those of
    the next number sa, sb and sc bytes after them."""
    s = _begun(mem, spare, old)
    to = _at(to)
    a = _at(a)
    b = _at(b)
    c = _at(c)
    if sa == 0 and sb == 0 and sc == 0:
        _draw(s, code, to, n, a, b, c)
    else:
        _draw_each(s, code, to, n, a, b, c, sa, sb, sc)
    _finish(s)


# ---- picking and reordering --------------------------------------------------------------------------

def _mixed(s: int, p: int, rows: int, n: int, least: int, evenly: bool):
    """Fisher and Yates: of each row of n 64-bit numbers, those at the places from the last down to `least` change places, one
    after the other, with one below or with themselves. evenly: which one is chosen by Lemire's way."""
    room = s + Q_ROOM
    used = s + Q_JOB
    mem = __load64(s + Q_MEM)
    if least < 1:
        least = 1
    if n <= least:
        return
    still = rows * (n - least)                  # as many draws at least
    i = n - 1
    while still > 0:
        m = still if still < 1024 else 1024
        __call2(__load64(s + Q_WORDS32), mem, room, m)
        at = room
        end = room + m * 4
        while at < end:
            was = i
            if evenly:
                i = __c("pk_d_lemire_swaps", p, i, least, at, (end - at) // 4, used)
            else:
                i = __c("pk_d_swaps", p, i, least, at, (end - at) // 4, used)
            at = __load64(used)
            still -= was - i
            if i < least:
                i = n - 1
                p += n * 8


def mix(mem: int, to: int, rows: int, n: int, least: int, evenly: int, fresh: int):
    """For _rng.py: each row of n 64-bit numbers of an array shuffled, down to place `least`; fresh: 0, 1, 2 ... first."""
    p = _at(to)
    if fresh != 0:
        for k in range(rows):
            for i in range(n):
                __store64(p + i * 8, i)
            p += n * 8
        p = _at(to)
    _mixed(_begun(mem, mem, 0), p, rows, n, least, evenly != 0)


def pick(mem: int, to: int, n: int, many: int, mixed: int):
    """For _rng.py: n different numbers below `many`, by Floyd's way."""
    size = 4
    while size * 2 < n * 3:
        size *= 2
    table = __c("malloc", size * 8)
    __c("memset", table, 255, size * 8)
    s = _begun(mem, mem, 0)
    p = _at(to)
    __c("pk_d_floyd", s, p, n, many, table, size - 1)
    _finish(s)
    __c("free", table)
    if mixed != 0:
        _mixed(s, p, 1, n, 1, True)


def _dealt(s: int, to: int, rows: int, n: int, step: int, chances: int, chance_step: int, d: int):
    __c("bzero", to, rows * d * 8)
    __c("pk_d_deal", s, to, rows, n, step, chances, chance_step, d, s + Q_BTPE)


def deal(mem: int, spare: int, old: int, to: int, rows: int, n: int, step: int, chances: int, chance_step: int, d: int):
    """For _rng.py: multinomial numbers, rows of d. How many are dealt in each row is in the array n, `step` bytes apart,
    the chances of each row in the array `chances`, `chance_step` bytes apart."""
    s = _begun(mem, spare, old)
    to = _at(to)
    n = _at(n)
    chances = _at(chances)
    _dealt(s, to, rows, n, step, chances, chance_step, d)
    _finish(s)


def share(mem: int, spare: int, old: int, to: int, rows: int, alpha: int, k: int):
    """For _rng.py: dirichlet numbers, rows of k that sum to 1."""
    s = _begun(mem, spare, old)
    _shared(s, _at(to), rows, _at(alpha), k)
    _finish(s)


def _shared(s: int, to: int, rows: int, alpha: int, k: int):
    old = __load64(s + Q_OLD)
    top = 0.0
    for j in range(k):
        if __loadf(alpha + j * 8) > top:
            top = __loadf(alpha + j * 8)
    if old == 0 and k > 0 and top < 0.1:        # a stick that is broken by betas
        rest = __c("malloc", (k + 1) * 8)
        __storef(rest + k * 8, 0.0)
        for j in range(k):
            i = k - 1 - j
            __storef(rest + i * 8, __loadf(rest + i * 8 + 8) + __loadf(alpha + i * 8))
        if __loadf(rest) == 0.0:                # nothing to share
            __c("bzero", to, rows * k * 8)
            rows = 0
        for i in range(rows):
            __store64(s + Q_STILL, (rows - i) * k)
            __c("bzero", to, k * 8)
            left = 1.0
            for j in range(k - 1):
                _floats(s, BETA, to + j * 8, 1, __loadf(alpha + j * 8), __loadf(rest + j * 8 + 8), 0.0)
                v = __loadf(to + j * 8)
                __storef(to + j * 8, left * v)
                left *= 1.0 - v
                if __loadf(rest + j * 8 + 8) == 0.0:
                    break
            __storef(to + (k - 1) * 8, left)
            to += k * 8
        __c("free", rest)
        return
    kinds = __c("malloc", k * 32 + 32)
    for j in range(k):
        __store64(kinds + j * 32, -1)
        _kind_gamma(s, kinds + j * 32, __loadf(alpha + j * 8))
    for i in range(rows):
        __store64(s + Q_STILL, (rows - i) * k)
        __c("pk_d_turns", s, to, k, kinds)
        total = 0.0
        for j in range(k):
            total += __loadf(to + j * 8)
        _times(to, k, __call("pk_d_over", 2, 1, 1.0, total))
        to += k * 8
    __c("free", kinds)


def count(mem: int, to: int, rows: int, colors: int, k: int, sample: int, total: int, balls: int):
    """For _rng.py: the same by shuffling: the array `balls` has every ball, as the place of its color."""
    s = _begun(mem, mem, 0)
    to = _at(to)
    colors = _at(colors)
    most = sample > total // 2
    wanted = total - sample if most else sample
    balls = _at(balls)
    __c("bzero", to, rows * k * 8)
    for i in range(rows):
        __store64(s + Q_STILL, rows - i)
        __c("pk_d_count", s, to, wanted, balls, total)
        if most:
            for j in range(k):
                __store64(to + j * 8, __load64(colors + j * 8) - __load64(to + j * 8))
        to += k * 8
    _finish(s)


def urns(mem: int, to: int, rows: int, colors: int, k: int, sample: int, total: int):
    """For _rng.py: multivariate hypergeometric numbers, rows of k: one hypergeometric after the other, of what is left."""
    s = _begun(mem, mem, 0)
    to = _at(to)
    colors = _at(colors)
    most = sample > total // 2
    wanted = total - sample if most else sample
    __c("bzero", to, rows * k * 8)
    for i in range(rows):
        left = wanted
        rest = total
        j = 0
        while j < k - 1 and left > 0:
            __store64(s + Q_STILL, rows - i)
            color = __load64(colors + j * 8)
            rest -= color
            _hypergeometrics(s, to + j * 8, 1, color, rest, left)
            left -= __load64(to + j * 8)
            j += 1
        if left > 0:
            __store64(to + (k - 1) * 8, left)
        if most:
            for j in range(k):
                __store64(to + j * 8, __load64(colors + j * 8) - __load64(to + j * 8))
        to += k * 8
        if __load64(s + Q_MT) != 0:
            _finish(s)
    _finish(s)


# ---- the methods CPython calls -----------------------------------------------------------------------
# Each takes the plain cases: a size or none, and plain numbers that fit. Whatever else it is given goes to the method of
# _rng.py whose place it took. What there is to know of a method is in its door, 160 bytes:
#     +0 that method  +8 the names it takes, a tuple  +16 code  +24 how many parameters  +32 how many names
#     +40 how many there have to be  +48 their usual values  +72 what each must be (FITS ...)  +96 legacy
#     +104 a bit for each that is a whole number  +112 0, or which other thing it does than draw (PERMUTATION ...)
#     +120, +128, +136 the places of the names dtype, method and out, when it has them

ANY, NOT_BELOW_0, ABOVE_0, UP_TO_1, SOME_UP_TO_1, BELOW_1, ABOVE_1, LAM, AT_LEAST_1 = 0, 1, 2, 3, 4, 5, 6, 7, 8
D_PYTHON, D_NAMES, D_CODE, D_PARAMETERS, D_COUNT, D_NEEDED, D_USUAL, D_FITS, D_OLD, D_WHOLE, D_OTHER, D_DTYPE, D_METHOD, D_OUT = 0, 8, 16, 24, 32, 40, 48, 72, 96, 104, 112, 120, 128, 136
DOOR = 160
PERMUTATION, SHUFFLE, CHOICE, PERMUTED, MULTINOMIAL, DIRICHLET = 1, 2, 3, 4, 5, 6

# An array of _front.py, where its parts are there
A_DATA, A_ND, A_SIZE, A_TYPE, A_FLAGS, A_ITEM, A_SHAPE = 32, 48, 56, 64, 72, 88, 104
I8, F4, F8, WIDE = 7, 10, 11, 14


def _fits(x: float, what: int) -> bool:
    if what == ANY:
        return True
    if what == NOT_BELOW_0:
        return x >= 0.0
    if what == ABOVE_0:
        return x > 0.0
    if what == UP_TO_1:
        return x >= 0.0 and x <= 1.0
    if what == SOME_UP_TO_1:
        return x > 0.0 and x <= 1.0
    if what == BELOW_1:
        return x >= 0.0 and x < 1.0
    if what == ABOVE_1:
        return x > 1.0
    if what == LAM:
        return x >= 0.0 and x <= 9.223372006484771e18
    return x >= 1.0


def _python(door: int, o: int, args: int, nargs: int, kwnames: int) -> int:
    """The method this door is in front of."""
    more = nargs
    if kwnames != 0:
        more += __c("PyTuple_Size", kwnames)
    room = __c("malloc", (more + 1) * 8)
    __store64(room, o)
    __c("memcpy", room + 8, args, more * 8)
    out = __c("PyObject_Vectorcall", __load64(door + D_PYTHON), room, nargs + 1, kwnames)
    __c("free", room)
    return out


def _state_of(o: int) -> int:
    """Where the state of a Generator's or RandomState's bit generator is; 0 when it is not in memory."""
    bits = __c("PyObject_GetAttr", o, __load64(ST + S_NAME_BITS))
    if bits == 0:
        __c("PyErr_Clear")
        return 0
    mem = __c("PyObject_GetAttr", bits, __load64(ST + S_NAME_MEM))
    if mem == __extern("_Py_NoneStruct"):       # (the two that _front.py does not know have it under another name)
        mem = __c("PyObject_GetAttr", bits, __load64(ST + S_NAME_MEMORY))
    __c("Py_DecRef", bits)
    if mem == 0:
        __c("PyErr_Clear")
        return 0
    at = 0
    if __load64(mem + 8) == __extern("PyByteArray_Type"):
        at = __c("PyByteArray_AsString", mem)
    __c("Py_DecRef", mem)                       # (the generator holds it)
    return at


def _number(o: int, to: int, whole: bool) -> bool:
    """A plain Python number to memory, as a float or as a whole number. False for anything else."""
    t = __load64(o + 8)
    if t == __extern("PyFloat_Type"):
        if whole:
            return False
        __storef(to, __call("PyFloat_AsDouble", 0, 1, o))
        return True
    if t != __extern("PyLong_Type"):
        return False
    if whole:
        __store64(to, __c("PyLong_AsLongLong", o))
        if __load64(to) != -1:
            return True
    else:
        __storef(to, __call("PyLong_AsDouble", 0, 1, o))
        if __loadf(to) != -1.0:
            return True
    if __c("PyErr_Occurred") != 0:
        __c("PyErr_Clear")
        return False
    return True


def _size(o: int) -> int:
    """A size (a whole number, or a tuple of up to six) to S_SHAPE: how many dimensions; -1 for what Python has to look at."""
    shape = ST + S_SHAPE
    if __load64(o + 8) == __extern("PyLong_Type"):
        n = __c("PyLong_AsSsize_t", o)
        if n < 0 or n > 1099511627776:
            __c("PyErr_Clear")
            return -1
        __store64(shape, n)
        return 1
    if __load64(o + 8) != __extern("PyTuple_Type"):
        return -1
    nd = __c("PyTuple_Size", o)
    if nd > 6:
        return -1
    size = 1
    for d in range(nd):
        item = __c("PyTuple_GetItem", o, d)
        if __load64(item + 8) != __extern("PyLong_Type"):
            return -1
        n = __c("PyLong_AsSsize_t", item)
        if n < 0 or n > 1099511627776:
            __c("PyErr_Clear")
            return -1
        size *= n
        if size > 1099511627776:
            return -1
        __store64(shape + d * 8, n)
    return nd


def door(o: int, args: int, nargs: int, kwnames: int, which: int) -> int:
    """Every method, called by CPython through its place in pk_d_doors."""
    st = ST
    d = st + S_DOORS + which * DOOR
    count = __load64(d + D_COUNT)
    if nargs > count:
        return _python(d, o, args, nargs, kwnames)
    got = st + S_GOT
    for i in range(count):
        __store64(got + i * 8, __load64(args + i * 8) if i < nargs else 0)
    if kwnames != 0:
        names = __load64(d + D_NAMES)
        for k in range(__c("PyTuple_Size", kwnames)):
            name = __c("PyTuple_GetItem", kwnames, k)
            i = 0
            while i < count and __c("PyTuple_GetItem", names, i) != name:
                i += 1
            if i == count or __load64(got + i * 8) != 0:
                return _python(d, o, args, nargs, kwnames)
            __store64(got + i * 8, __load64(args + (nargs + k) * 8))
    other = __load64(d + D_OTHER)
    out = 0
    if other == 0:
        out = _numbers(o, d, got)
    elif other == PERMUTATION:
        out = _permutation(o, d, got)
    elif other == SHUFFLE:
        out = _shuffled(o, d, got)
    elif other == CHOICE:
        out = _choice(o, d, got)
    elif other == PERMUTED:
        out = _permuted(o, d, got)
    else:
        out = _rows(o, d, got, other)
    if out == 1:
        return _python(d, o, args, nargs, kwnames)
    return out


def _numbers(o: int, d: int, got: int) -> int:
    """The distributions. `got`: the arguments in the order of their names. 1 for what Python has to do."""
    st = ST
    none = __extern("_Py_NoneStruct")
    code = __load64(d + D_CODE)
    parameters = __load64(d + D_PARAMETERS)
    at = st + S_NUMBERS
    wholes = __load64(d + D_WHOLE)
    steps = st + S_STEPS
    like = 0                                    # an array of parameters: the answer gets its shape
    for i in range(3):
        __store64(steps + i * 16, at + i * 8)
        __store64(steps + i * 16 + 8, 0)
    for i in range(parameters):
        x = __load64(got + i * 8)
        what = __load64(d + D_FITS + i * 8)
        whole = wholes >> i & 1 == 1
        if x == 0:
            if i < __load64(d + D_NEEDED):
                return 1
            __store64(at + i * 8, __load64(d + D_USUAL + i * 8))
            continue
        if __load64(x + 8) == __load64(st + S_ARRAY):
            if __load64(x + A_TYPE) != (I8 if whole else F8) or __load64(x + A_FLAGS) & 1 == 0 or __load64(x + A_ND) == 0 or __load64(x + A_ND) > 6:
                return 1
            if like == 0:
                like = x
            elif not _same_shape(like, x):
                return 1
            p = __load64(x + A_DATA)
            for k in range(__load64(x + A_SIZE)):
                if whole:
                    if __load64(p + k * 8) < (1 if what == AT_LEAST_1 else 0):
                        return 1
                elif not _fits(__loadf(p + k * 8), what) or __load64(p + k * 8) == -9223372036854775807 - 1:
                    return 1
            __store64(steps + i * 16, p)
            __store64(steps + i * 16 + 8, 8)
            continue
        if not _number(x, at + i * 8, whole):
            return 1
        if whole:
            if __load64(at + i * 8) < (1 if what == AT_LEAST_1 else 0):
                return 1
        elif not _fits(__loadf(at + i * 8), what) or __load64(at + i * 8) == -9223372036854775807 - 1:
            return 1
    if like == 0:
        if not _together(code, at, __load64(d + D_OLD) != 0):
            return 1
    elif code == TRIANGULAR or code == HYPERGEOMETRIC or code == NEGATIVE_BINOMIAL or code == UNIFORM:
        return 1
    kind = F8 if code < BINOMIAL else I8
    out = 0
    if __load64(d + D_DTYPE) != 0:
        x = __load64(got + __load64(d + D_DTYPE) * 8)
        if x != 0:
            kind = _float_kind(x)
            if kind == 0:
                return 1
        if __load64(d + D_METHOD) != 0:
            x = __load64(got + __load64(d + D_METHOD) * 8)
            if x == __load64(st + S_NAME_INV):
                code = INVERSE
            elif x != 0 and x != __load64(st + S_NAME_ZIG):
                return 1
        out = __load64(got + __load64(d + D_OUT) * 8)
        if out == none:
            out = 0
    nd = 0
    size = __load64(got + parameters * 8)
    if size != 0 and size != none:
        if like != 0 or out != 0:
            return 1
        nd = _size(size)
        if nd <= 0:
            return 1
    mem = _state_of(o)
    if mem == 0 or (__load64(d + D_OLD) != 0 and __load64(mem) != 3):
        return 1
    to = st + S_ONE
    n = 1
    shape = st + S_SHAPE
    if out != 0:
        if __load64(out + 8) != __load64(st + S_ARRAY) or __load64(out + A_TYPE) != kind or __load64(out + A_FLAGS) & 3 != 1 or __load64(out + A_ND) == 0:
            return 1
        if like != 0 and not _same_shape(like, out):
            return 1
        __c("Py_IncRef", out)
    elif like != 0:
        nd = __load64(like + A_ND)
        for i in range(nd):
            __store64(shape + i * 8, __load64(like + A_SHAPE + i * 8))
    if nd > 0:
        out = _new(nd, kind)
        if out == 0:
            return 0
    if out != 0:
        to = __load64(out + A_DATA)
        n = __load64(out + A_SIZE)
    if n > 0:
        s = __load64(st + S_STREAM)
        tables = __load64(st + S_TABLES)
        _start(s, mem, mem + 2528, __load64(d + D_OLD), tables, tables + 6240)
        if kind == F4:
            _floats32(s, code, to, n, __load64(steps), __load64(steps + 8))
        elif like != 0:
            _draw_each(s, code, to, n, __load64(steps), __load64(steps + 16), __load64(steps + 32), __load64(steps + 8), __load64(steps + 24), __load64(steps + 40))
        else:
            _draw(s, code, to, n, at, at + 8, at + 16)
        _finish(s)
    if out != 0:
        return out
    if kind == F4:
        return __call("PyFloat_FromDouble", 1, 0, __call("pk_d_wide", 0, 1, to))
    if kind == F8:
        return __call("PyFloat_FromDouble", 1, 0, __loadf(to))
    return __c("PyLong_FromLongLong", __load64(to))


def _same_shape(a: int, b: int) -> bool:
    if __load64(a + A_ND) != __load64(b + A_ND):
        return False
    for i in range(__load64(a + A_ND)):
        if __load64(a + A_SHAPE + i * 8) != __load64(b + A_SHAPE + i * 8):
            return False
    return True


def _new(nd: int, kind: int) -> int:
    """An array of the shape in S_SHAPE, its numbers not yet set."""
    shape = ST + S_SHAPE
    return __call2(__load64(ST + S_LOOPS + L_MAKE), nd, __load64(shape), __load64(shape + 8), __load64(shape + 16), __load64(shape + 24),
                   __load64(shape + 32), __load64(shape + 40), kind)


def _float_kind(o: int) -> int:
    """F8 or F4 for the ways to say float64 and float32 that are in the tuple at S_FLOATS, as many of one as of the other;
    0 for anything else."""
    known = __load64(ST + S_FLOATS)
    n = __c("PyTuple_Size", known)
    for i in range(n):
        if __c("PyTuple_GetItem", known, i) == o:
            return F8 if i < n // 2 else F4
    return 0


# ---- permutation, shuffle, choice --------------------------------------------------------------------

def _stream_of(o: int, d: int) -> int:
    """A stream on the generator of o, or 0."""
    mem = _state_of(o)
    if mem == 0 or (__load64(d + D_OLD) != 0 and __load64(mem) != 3):
        return 0
    s = __load64(ST + S_STREAM)
    _start(s, mem, mem + 2528, __load64(d + D_OLD), 0, 0)
    return s


def _mixed_rows(s: int, to: int, from_: int, n: int, size: int) -> bool:
    """n items of `size` bytes each, from one place to another, in a new order."""
    order = __c("malloc", n * 8 + 8)
    if order == 0:
        return False
    for i in range(n):
        __store64(order + i * 8, i)
    _mixed(s, order, 1, n, 1, False)
    if size == 8 or size == 4 or size == 2 or size == 1:
        __c("pk_d_gather", to, from_, order, n, size)
    else:
        for i in range(n):
            __c("memcpy", to + i * size, from_ + __load64(order + i * 8) * size, size)
    __c("free", order)
    return True


def _permutation(o: int, d: int, got: int) -> int:
    x = __load64(got)
    if x == 0 or (__load64(d + D_COUNT) > 1 and __load64(got + 8) != 0):
        return 1
    shape = ST + S_SHAPE
    if __load64(x + 8) == __extern("PyLong_Type"):
        n = __c("PyLong_AsSsize_t", x)
        if n < 0 or n > 4294967295:
            __c("PyErr_Clear")
            return 1
        s = _stream_of(o, d)
        if s == 0:
            return 1
        __store64(shape, n)
        out = _new(1, I8)
        if out == 0:
            return 0
        to = __load64(out + A_DATA)
        for i in range(n):
            __store64(to + i * 8, i)
        _mixed(s, to, 1, n, 1, False)
        return out
    if __load64(x + 8) != __load64(ST + S_ARRAY) or __load64(x + A_ND) != 1 or __load64(x + A_FLAGS) & 5 != 1 or __load64(x + A_TYPE) == WIDE:
        return 1
    n = __load64(x + A_SIZE)
    s = _stream_of(o, d)
    if s == 0 or n > 4294967295:
        return 1
    __store64(shape, n)
    out = _new(1, __load64(x + A_TYPE))
    if out == 0:
        return 0
    if __load64(x + A_ITEM) == 8:
        __c("memcpy", __load64(out + A_DATA), __load64(x + A_DATA), n * 8)
        _mixed(s, __load64(out + A_DATA), 1, n, 1, False)
    elif not _mixed_rows(s, __load64(out + A_DATA), __load64(x + A_DATA), n, __load64(x + A_ITEM)):
        __c("Py_DecRef", out)
        return __c("PyErr_NoMemory")
    return out


def _shuffled(o: int, d: int, got: int) -> int:
    """shuffle(x) of a list, whose items are pointers, or of an array that lies in order."""
    x = __load64(got)
    if x == 0 or (__load64(d + D_COUNT) > 1 and __load64(got + 8) != 0):
        return 1
    if __load64(x + 8) == __extern("PyList_Type"):
        s = _stream_of(o, d)
        if s == 0:
            return 1
        _mixed(s, __load64(x + 24), 1, __c("PyList_Size", x), 1, False)
        return __extern("_Py_NoneStruct")
    if __load64(x + 8) != __load64(ST + S_ARRAY) or __load64(x + A_ND) == 0 or __load64(x + A_FLAGS) & 3 != 1 or __load64(x + A_TYPE) == WIDE:
        return 1
    n = __load64(x + A_SHAPE)
    if n > 4294967295:
        return 1
    if __load64(x + A_SIZE) > 0:
        s = _stream_of(o, d)
        if s == 0:
            return 1
        data = __load64(x + A_DATA)
        size = __load64(x + A_SIZE) // n * __load64(x + A_ITEM)
        if size == 8:
            _mixed(s, data, 1, n, 1, False)
        elif n > 1:
            was = __c("malloc", n * size)
            if was == 0:
                return __c("PyErr_NoMemory")
            __c("memcpy", was, data, n * size)
            fine = _mixed_rows(s, data, was, n, size)
            __c("free", was)
            if not fine:
                return __c("PyErr_NoMemory")
    return __extern("_Py_NoneStruct")


def _row_of(p: int) -> int:
    """How many floats there are in a list, a tuple or an array of them; -1 when it is none of these."""
    if __load64(p + 8) == __load64(ST + S_ARRAY):
        if __load64(p + A_TYPE) != F8 or __load64(p + A_ND) != 1 or __load64(p + A_FLAGS) & 1 == 0:
            return -1
        return __load64(p + A_SIZE)
    if __load64(p + 8) == __extern("PyList_Type") or __load64(p + 8) == __extern("PyTuple_Type"):
        return __c("PyObject_Size", p)
    return -1


def _read_row(p: int, to: int, n: int) -> bool:
    """Those floats to memory. False when there is something else among them."""
    if __load64(p + 8) == __load64(ST + S_ARRAY):
        __c("memcpy", to, __load64(p + A_DATA), n * 8)
        return True
    listed = __load64(p + 8) == __extern("PyList_Type")
    for i in range(n):
        o = __c("PyList_GetItem", p, i) if listed else __c("PyTuple_GetItem", p, i)
        if __load64(o + 8) != __extern("PyFloat_Type"):
            return False
        __storef(to + i * 8, __call("PyFloat_AsDouble", 0, 1, o))
    return True


def _sum_of(p: int, n: int) -> float:
    """The sum with its rounding errors carried along, as NumPy checks chances; -1 when one is below 0 or above 1."""
    total = 0.0
    lost = 0.0
    for i in range(n):
        x = __loadf(p + i * 8)
        if not (x >= 0.0 and x <= 1.0):
            return -1.0
        y = x - lost
        t = total + y
        lost = t - total - y
        total = t
    return total


def _weights_of(p: int, n: int) -> int:
    """The chances of a choice among n as their running sums, scaled to end at 1: memory that is to be freed. 0 when they
    are not what they have to be."""
    if _row_of(p) != n:
        return 0
    sums = __c("malloc", n * 8 + 8)
    off = -1.0
    if _read_row(p, sums, n):
        off = _sum_of(sums, n) - 1.0
    if not (off <= 1.4901161193847656e-08 and off >= -1.4901161193847656e-08):
        __c("free", sums)
        return 0
    running = 0.0
    for i in range(n):
        running += __loadf(sums + i * 8)
        __storef(sums + i * 8, running)
    for i in range(n):
        __storef(sums + i * 8, __loadf(sums + i * 8) / running)
    return sums


def _rows(o: int, d: int, got: int, what: int) -> int:
    """multinomial(n, pvals, size) and dirichlet(alpha, size), with plain parameters."""
    multinomial = what == MULTINOMIAL
    row = __load64(got + (8 if multinomial else 0))
    size = __load64(got + (16 if multinomial else 8))
    if row == 0:
        return 1
    k = _row_of(row)
    if k < 1 or k > BLOCK:
        return 1
    n = 0
    if multinomial:
        if __load64(got) == 0 or not _number(__load64(got), ST + S_NUMBERS, True):
            return 1
        n = __load64(ST + S_NUMBERS)
        if n < 0:
            return 1
    nd = 0
    rows = 1
    if size != 0 and size != __extern("_Py_NoneStruct"):
        nd = _size(size)
        if nd < 0 or nd > 5:
            return 1
        for i in range(nd):
            rows *= __load64(ST + S_SHAPE + i * 8)
    mem = _state_of(o)
    if mem == 0 or (__load64(d + D_OLD) != 0 and __load64(mem) != 3):
        return 1
    s = __load64(ST + S_STREAM)
    tables = __load64(ST + S_TABLES)
    at = s + Q_ROW
    if not _read_row(row, at, k):
        return 1
    if multinomial:
        if _sum_of(at, k) < 0.0 or _sum_of(at, k - 1) > 1.0 + 1e-12:
            return 1
    else:
        for i in range(k):
            if not __loadf(at + i * 8) > 0.0:
                return 1
    __store64(ST + S_SHAPE + nd * 8, k)
    out = _new(nd + 1, I8 if multinomial else F8)
    if out == 0:
        return 0
    if rows > 0:
        _start(s, mem, mem + 2528, __load64(d + D_OLD), tables, tables + 6240)
        if multinomial:
            _dealt(s, __load64(out + A_DATA), rows, ST + S_NUMBERS, 0, at, 0, k)
        else:
            _shared(s, __load64(out + A_DATA), rows, at, k)
        _finish(s)
    return out


def _permuted(o: int, d: int, got: int) -> int:
    """permuted(x, axis=, out=) of an array that lies in order, all of it or along the last of its dimensions."""
    x = __load64(got)
    none = __extern("_Py_NoneStruct")
    if x == 0 or (__load64(got + 16) != 0 and __load64(got + 16) != none):
        return 1
    if __load64(x + 8) != __load64(ST + S_ARRAY) or __load64(x + A_ND) == 0 or __load64(x + A_ND) > 6 or __load64(x + A_FLAGS) & 5 != 1 or __load64(x + A_TYPE) == WIDE or __load64(x + A_ITEM) > 8:
        return 1
    nd = __load64(x + A_ND)
    n = __load64(x + A_SIZE)
    axis = __load64(got + 8)
    if axis != 0 and axis != none:
        if __load64(axis + 8) != __extern("PyLong_Type"):
            return 1
        at = __c("PyLong_AsSsize_t", axis)
        if at != nd - 1 and at != -1:
            __c("PyErr_Clear")
            return 1
        n = __load64(x + A_SHAPE + (nd - 1) * 8)
    if n == 0 or n > 4294967295:
        return 1
    s = _stream_of(o, d)
    if s == 0:
        return 1
    for i in range(nd):
        __store64(ST + S_SHAPE + i * 8, __load64(x + A_SHAPE + i * 8))
    out = _new(nd, __load64(x + A_TYPE))
    if out == 0:
        return 0
    size = __load64(x + A_ITEM)
    count = __load64(x + A_SIZE)
    to = __load64(out + A_DATA)
    if size == 8:
        __c("memcpy", to, __load64(x + A_DATA), count * 8)
        _mixed(s, to, count // n, n, 1, False)
        return out
    order = __c("malloc", count * 8)
    if order == 0:
        __c("Py_DecRef", out)
        return __c("PyErr_NoMemory")
    for i in range(count):
        __store64(order + i * 8, i)
    _mixed(s, order, count // n, n, 1, False)
    __c("pk_d_gather", to, __load64(x + A_DATA), order, count, size)
    __c("free", order)
    return out


def _choice(o: int, d: int, got: int) -> int:
    """choice(a, size, replace=True, p) of up to 4096 places, from range(a) or from an array."""
    none = __extern("_Py_NoneStruct")
    a = __load64(got)
    size = __load64(got + 8)
    if a == 0 or size == 0 or size == none or (__load64(got + 16) != 0 and __load64(got + 16) != __extern("_Py_TrueStruct")):
        return 1
    for i in range(4, __load64(d + D_COUNT)):
        if __load64(got + i * 8) != 0:
            return 1
    many = 0
    items = 0
    if __load64(a + 8) == __extern("PyLong_Type"):
        many = __c("PyLong_AsSsize_t", a)
        __c("PyErr_Clear")
    elif __load64(a + 8) == __load64(ST + S_ARRAY) and __load64(a + A_ND) == 1 and __load64(a + A_FLAGS) & 5 == 1 and __load64(a + A_ITEM) <= 8 and __load64(a + A_TYPE) != WIDE:
        many = __load64(a + A_SIZE)
        items = a
    if many <= 0 or many > 4294967295:
        return 1
    nd = _size(size)
    if nd <= 0:
        return 1
    n = 1
    for i in range(nd):
        n *= __load64(ST + S_SHAPE + i * 8)
    if n > 4096:
        return 1
    mem = _state_of(o)
    if mem == 0 or __load64(mem) > 3 or (__load64(d + D_OLD) != 0 and __load64(mem) != 3):
        return 1
    p = __load64(got + 24)
    sums = 0
    if p != 0 and p != none:
        sums = _weights_of(p, many)
        if sums == 0:
            return 1
    out = _new(nd, I8 if items == 0 else __load64(items + A_TYPE))
    if out == 0:
        return 0
    s = __load64(ST + S_STREAM)
    to = __load64(out + A_DATA)
    places = to if items == 0 else __c("malloc", n * 8 + 8)
    if sums != 0:
        __call2(__load64(ST + S_LOOPS + L_DOUBLES), mem, places, n)
        for i in range(n):
            u = __loadf(places + i * 8)
            low = 0
            high = many                         # the first of the sums that is above u
            while low < high:
                middle = (low + high) // 2
                if u < __loadf(sums + middle * 8):
                    high = middle
                else:
                    low = middle + 1
            __store64(places + i * 8, low)
        __c("free", sums)
    elif many == 1 or n == 0:
        __c("bzero", places, n * 8)
    else:
        __call2(__load64(ST + S_LOOPS + (L_BOUNDED if __load64(d + D_OLD) == 0 else L_MASKED)), mem, places, n, many - 1, 0, s + Q_ROOM)
    if items != 0:
        __c("pk_d_gather", to, __load64(items + A_DATA), places, n, __load64(items + A_ITEM))
        __c("free", places)
    return out


def _together(code: int, at: int, old: bool) -> bool:
    """What the parameters have to be beside each other."""
    if code == TRIANGULAR:
        a = __loadf(at)
        c = __loadf(at + 16)
        return a <= __loadf(at + 8) and __loadf(at + 8) <= c and a != c
    if code == UNIFORM:
        span = __loadf(at + 8) - __loadf(at)
        return (span > 0.0 or old) and span < 1e300 and span > -1e300
    if code == HYPERGEOMETRIC:
        good = __load64(at)
        bad = __load64(at + 8)
        if not old and (good >= 1000000000 or bad >= 1000000000):
            return False
        return good + bad >= __load64(at + 16)
    if code == NEGATIVE_BINOMIAL:
        n = __loadf(at)
        p = __loadf(at + 8)
        return p > 1e-9 and n < 1e9             # (the rest can be too much, which Python sees to)
    return True


def method(which: int, type_: int, name: int, python: int, names: int, about: int, text: int) -> int:
    """For Python: the method `name` for a class, in the place of `python`. names: what it takes, a tuple of interned
    strings; about: the numbers of its door from D_CODE on, as memory; text: what help() says."""
    d = ST + S_DOORS + which * DOOR
    __c("Py_IncRef", python)
    __c("Py_IncRef", names)
    __c("Py_IncRef", name)
    __store64(d, python)
    __store64(d + D_NAMES, names)
    __c("memcpy", d + D_CODE, about, DOOR - D_CODE)
    ml = __c("calloc", 1, 32)
    __store64(ml, __c("PyUnicode_AsUTF8", name))
    __store64(ml + 8, __extern("pk_d_doors") + which * 8)
    __store32(ml + 16, 130)                     # METH_FASTCALL | METH_KEYWORDS
    __store64(ml + 24, __c("strdup", text))
    return __c("PyDescr_NewMethod", type_, ml)


def begin(loops: int, tables: int, size: int, array: int, floats: int):
    """Called once, with the addresses of what is used of _front (see L_WORDS ...) and the tables: those of the ziggurats
    of the normal and the exponential numbers, 6240 bytes each, the logarithms of 0! to 125!, and the ziggurats for 32-bit
    floats, 3080 bytes each. array: the type of arrays; floats: a tuple of ways to say float64, and then as many for float32."""
    global ST
    st = __c("calloc", 1, S_ALL)
    __c("memcpy", st, loops, 128)
    __store64(st + S_STREAM, __c("calloc", 1, Q_ALL))
    own = __c("malloc", size)
    __c("memcpy", own, tables, size)
    __store64(st + S_TABLES, own)
    __store64(st + S_NAME_BITS, __c("PyUnicode_InternFromString", __cstr("bit_generator")))
    __store64(st + S_NAME_MEM, __c("PyUnicode_InternFromString", __cstr("_mem")))
    __store64(st + S_NAME_MEMORY, __c("PyUnicode_InternFromString", __cstr("_memory")))
    __store64(st + S_NAME_INV, __c("PyUnicode_InternFromString", __cstr("inv")))
    __store64(st + S_NAME_ZIG, __c("PyUnicode_InternFromString", __cstr("zig")))
    __c("Py_IncRef", array)
    __c("Py_IncRef", floats)
    __store64(st + S_ARRAY, array)
    __store64(st + S_FLOATS, floats)
    __store64(__extern("pk_d_go"), __fn("door"))
    ST = st
