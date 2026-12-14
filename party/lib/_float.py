"""Float operations that take more than one instruction. The compiler calls
these for `//`, `%` and `**` on floats and for sum() of a list of floats; they
follow CPython's own implementations step by step."""


def floordiv(a: float, b: float) -> float:
    if b == 0.0:
        raise ZeroDivisionError("division by zero")
    mod = _libm_fmod(a, b)
    div = (a - mod) / b
    if mod != 0.0 and (b < 0.0) != (mod < 0.0):
        div -= 1.0
    if div == 0.0:
        return _libm_copysign(0.0, a / b)
    whole = _libm_floor(div)
    if div - whole > 0.5:
        whole += 1.0
    return whole


def mod(a: float, b: float) -> float:
    if b == 0.0:
        raise ZeroDivisionError("division by zero")
    m = _libm_fmod(a, b)
    if m == 0.0:
        return _libm_copysign(0.0, b)
    if (b < 0.0) != (m < 0.0):
        m += b
    return m


def power(a: float, b: float) -> float:
    if b == 0.0:
        return 1.0
    if a == 0.0 and b < 0.0:
        raise ZeroDivisionError("zero to a negative power")
    if a < 0.0 and b != _libm_floor(b) and b == b and b - b == 0.0:
        raise ValueError("a negative number to a fractional power is a complex number, which PArty does not have")
    result = _libm_pow(a, b)
    if result - result != 0.0 and a - a == 0.0 and b - b == 0.0:   # infinite from finite inputs
        raise OverflowError("(34, 'Result too large')")
    return result


def sum_floats(xs: list[float]) -> float:
    """sum() the way CPython does it since 3.12: with a running correction
    for the bits each addition loses."""
    total = 0.0
    lost = 0.0
    for x in xs:
        t = total + x
        if abs(total) >= abs(x):
            lost += (total - t) + x
        else:
            lost += (x - t) + total
        total = t
    if lost != 0.0 and lost - lost == 0.0:
        return total + lost
    return total
