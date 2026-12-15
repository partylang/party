"""math, as far as Party has it: the integer functions."""


def gcd(a, b):
    a = abs(a)
    b = abs(b)
    while b:
        a, b = b, a % b
    return a


def lcm(a, b):
    if a == 0 or b == 0:
        return 0
    return abs(a // gcd(a, b) * b)


def factorial(n):
    if n < 0:
        raise ValueError("factorial() not defined for negative values")
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result


def isqrt(n):
    if n < 0:
        raise ValueError("isqrt() argument must be nonnegative")
    if n == 0:
        return 0
    x = n
    y = (x + 1) // 2
    while y < x:
        x = y
        y = (x + n // x) // 2
    return x


def comb(n, k):
    if n < 0 or k < 0:
        raise ValueError("n and k must be non-negative integers")
    if k > n:
        return 0
    if k > n - k:
        k = n - k
    result = 1
    for i in range(1, k + 1):
        result = result * (n - k + i) // i
    return result


def perm(n, k):
    if n < 0 or k < 0:
        raise ValueError("n and k must be non-negative integers")
    if k > n:
        return 0
    result = 1
    for i in range(n - k + 1, n + 1):
        result *= i
    return result


# ---- floats: these call the system's C math library, the same one CPython uses ----

pi = 3.141592653589793
e = 2.718281828459045
tau = 6.283185307179586
inf = float("inf")
nan = float("nan")


def isnan(x) -> bool:
    return x != x


def isinf(x) -> bool:
    return x == x and x - x != 0.0


def isfinite(x) -> bool:
    return x - x == 0.0


def _checked(result: float, x) -> float:
    """What CPython does after a C math call: a NaN from a number is a domain
    error, an infinity from a finite number is a range error."""
    if result != result and x == x:
        raise ValueError("math domain error")
    if result - result != 0.0 and x - x == 0.0:
        raise OverflowError("math range error")
    return result


def sqrt(x) -> float:
    if x >= 0.0:                # the usual case, and nothing that _checked would object to
        return _libm_sqrt(x)
    return _checked(_libm_sqrt(x), x)


def exp(x) -> float:
    result = _libm_exp(x)
    if result - result == 0.0:  # a finite number: neither of the two errors
        return result
    return _checked(result, x)


def sin(x) -> float:
    return _checked(_libm_sin(x), x)


def cos(x) -> float:
    return _checked(_libm_cos(x), x)


def tan(x) -> float:
    return _checked(_libm_tan(x), x)


def asin(x) -> float:
    return _checked(_libm_asin(x), x)


def acos(x) -> float:
    return _checked(_libm_acos(x), x)


def atan(x) -> float:
    return _libm_atan(x)


def atan2(y, x) -> float:
    return _libm_atan2(y, x)


def log(x, base=0.0) -> float:
    if x <= 0.0:
        raise ValueError("math domain error")
    if base == 0.0:
        return _libm_log(x)
    return _libm_log(x) / _libm_log(base)


def log2(x) -> float:
    if x <= 0.0:
        raise ValueError("math domain error")
    return _libm_log2(x)


def log10(x) -> float:
    if x <= 0.0:
        raise ValueError("math domain error")
    return _libm_log10(x)


def pow(x, y) -> float:
    if x == 0.0 and y < 0.0:
        raise ValueError("math domain error")
    return _checked(_checked(_libm_pow(x, y), x), y)


def sinh(x) -> float:
    return _checked(_libm_sinh(x), x)


def cosh(x) -> float:
    return _checked(_libm_cosh(x), x)


def tanh(x) -> float:
    return _checked(_libm_tanh(x), x)


def asinh(x) -> float:
    return _checked(_libm_asinh(x), x)


def atanh(x) -> float:
    return _checked(_libm_atanh(x), x)


def acosh(x) -> float:
    return _checked(_libm_acosh(x), x)


def expm1(x) -> float:
    return _checked(_libm_expm1(x), x)


def log1p(x) -> float:
    return _checked(_libm_log1p(x), x)


def erf(x) -> float:
    return _checked(_libm_erf(x), x)


def erfc(x) -> float:
    return _checked(_libm_erfc(x), x)


def cbrt(x) -> float:
    return _checked(_libm_cbrt(x), x)


def exp2(x) -> float:
    return _checked(_libm_exp2(x), x)


def hypot(x, y) -> float:
    return _libm_hypot(x, y)


def fabs(x) -> float:
    return _libm_fabs(x)


def fmod(x, y) -> float:
    return _checked(_libm_fmod(x, y), y)


def copysign(x, y) -> float:
    return _libm_copysign(x, y)


def floor(x) -> int:
    return int(_libm_floor(x))


def ceil(x) -> int:
    return int(_libm_ceil(x))


def trunc(x) -> int:
    return int(_libm_trunc(x))


def degrees(x) -> float:
    return x * (180.0 / pi)


def radians(x) -> float:
    return x * (pi / 180.0)
