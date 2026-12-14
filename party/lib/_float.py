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


# ---- format specs: f"{x:+,.2f}", f"{x:.3e}", f"{n:#x}" ... ----------------

def sci(x: float, places: int, alt: bool) -> str:
    s: str = _rt_float_sci(x, places)
    if alt and places == 0 and "e" in s:
        at = s.find("e")
        return s[:at] + "." + s[at:]
    return s


def general(x: float, places: int, alt: bool, dot0: bool) -> str:
    """The 'g' presentation. dot0 is the form without a letter, f"{x:.3}":
    it keeps a digit after the point and turns to an exponent one digit sooner."""
    if places == 0:
        places = 1
    s: str = _rt_float_sci(x, places - 1)
    at = s.find("e")
    if at < 0:
        return s        # inf or nan
    sign = ""
    if s[0] == "-":
        sign = "-"
        s = s[1:]
        at -= 1
    exp = int(s[at + 2:])
    if s[at + 1] == "-":
        exp = -exp
    digits = s[0] + s[2:at]
    limit = places - 1 if dot0 else places
    if -4 <= exp < limit:
        if exp >= 0:
            whole = digits[:exp + 1]
            frac = digits[exp + 1:]
        else:
            whole = "0"
            frac = "0" * (-exp - 1) + digits
        tail = ""
    else:
        whole = digits[0]
        frac = digits[1:]
        tail = s[at:]
    if not alt:
        keep = len(frac)
        while keep > 0 and frac[keep - 1] == "0":
            keep -= 1
        frac = frac[:keep]
    if frac != "" or alt:
        whole = whole + "." + frac
    elif dot0 and tail == "":
        whole = whole + ".0"
    return sign + whole + tail


def group(s: str, sep: str, size: int) -> str:
    """Put a separator between every `size` digits of the whole part."""
    start = 0
    if s != "" and s[0] in "+- ":
        start = 1
    if s[start:start + 2] in ("0x", "0X", "0o", "0b"):
        start += 2
    end = start
    while end < len(s) and (s[end].isdigit() or s[end] in "abcdefABCDEF") and s[end:end + 2] not in ("e+", "e-", "E+", "E-"):
        end += 1
    if end == start:
        return s
    out = ""
    i = end
    while i - size > start:
        out = sep + s[i - size:i] + out
        i -= size
    return s[:start] + s[start:i] + out + s[end:]


def with_sign(s: str, sign: str) -> str:
    if s != "" and s[0] == "-":
        return s
    return sign + s


def pad_number(s: str, width: int, fill: str) -> str:
    """Padding that goes between the sign (and a 0x prefix) and the digits."""
    if len(s) >= width:
        return s
    k = 0
    if s != "" and s[0] in "+- ":
        k = 1
    if s[k:k + 2] in ("0x", "0X", "0o", "0b"):
        k += 2
    return s[:k] + fill * (width - len(s)) + s[k:]


def int_base(v: int, base: int, upper: bool, alt: bool) -> str:
    symbols = "0123456789ABCDEF" if upper else "0123456789abcdef"
    n = v if v < 0 else -v      # below zero every 64-bit number has room
    out = ""
    while True:
        d = (base - n % base) % base
        out = symbols[d] + out
        n = (n + d) // base
        if n == 0:
            break
    if alt:
        out = {2: "0b", 8: "0o", 16: "0X" if upper else "0x"}[base] + out
    if v < 0:
        out = "-" + out
    return out


def clip(s: str, n: int) -> str:
    return s[:n]


def upper(s: str) -> str:
    return s.upper()


def round_int(v: int, places: int) -> int:
    """round(v, places) of an int: only a negative number of places changes it."""
    if places >= 0:
        return v
    unit = 10 ** (-places)
    q = v // unit
    twice = 2 * (v - q * unit)
    if twice > unit or (twice == unit and q % 2 == 1):
        q += 1
    return q * unit
