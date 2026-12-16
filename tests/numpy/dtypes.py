#!/usr/bin/env python3
"""party.numpy against NumPy, for every kind of number: each operation on each
pair of the 14 dtypes must give NumPy's dtype and NumPy's numbers, bit for bit
(or raise where NumPy raises). Arrays, scalars and Python numbers; numbers
spread through memory and shapes that broadcast; casts between all dtypes.
Run it with a Python that has NumPy:

    path/to/python tests/numpy/dtypes.py [-v]

A line is printed for each group: how many cases were identical, how many were
the same to rounding (functions of floats that NumPy works out its own way),
how many differed, and how many party.numpy handed to NumPy.
"""
import os
import random
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as real
import party.numpy as mine

warnings.simplefilter("ignore")
real.seterr(all="ignore")
VERBOSE = "-v" in sys.argv
TYPES = ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float16", "float32", "float64", "complex64", "complex128"]
rng = random.Random(11)
totals = {}
shown = 0


def numbers(name, n):
    """n numbers that fit the dtype, its edges among them."""
    info = real.dtype(name)
    if info.kind == "b":
        return [rng.random() < 0.5 for _ in range(n)]
    if info.kind in "iu":
        lo, hi = real.iinfo(name).min, real.iinfo(name).max
        edges = [0, 1, 2, 3, hi, lo, hi - 1, lo + 1, -1 if lo else 5, 7]
        return [rng.choice(edges) if rng.random() < 0.3 else rng.randint(max(lo, -100), min(hi, 100)) for _ in range(n)]
    edges = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, float("inf"), float("-inf"), float("nan"), 1e-5, 123.456, -7.25]
    values = [rng.choice(edges) if rng.random() < 0.25 else rng.uniform(-10, 10) for _ in range(n)]
    if info.kind == "c":
        return [complex(v, rng.choice(edges) if rng.random() < 0.2 else rng.uniform(-10, 10)) for v in values]
    return values


def pair(name, n=37, shape=None):
    values = numbers(name, n)
    r, p = real.array(values, dtype=name), mine.array(values, dtype=name)
    return (r.reshape(shape), p.reshape(shape)) if shape else (r, p)


def verdict(r, p):
    """'same', 'close' or a line that says how the two differ."""
    if isinstance(r, tuple):
        if not isinstance(p, tuple) or len(r) != len(p):
            return f"NumPy gave a tuple of {len(r)}, party {type(p).__name__}"
        got = [verdict(x, y) for x, y in zip(r, p)]
        bad = [g for g in got if g not in ("same", "close")]
        return bad[0] if bad else "close" if "close" in got else "same"
    if isinstance(r, real.ndarray) != isinstance(p, mine.ndarray) or isinstance(r, real.generic) != isinstance(p, mine.generic):
        return f"NumPy gave {type(r).__name__}, party {type(p).__name__}"
    if isinstance(r, list):
        if not isinstance(p, list) or len(r) != len(p):
            return f"NumPy gave a list of {len(r)}, party {type(p).__name__}"
        got = [verdict(x, y) for x, y in zip(r, p)]
        bad = [g for g in got if g != "same"]
        return bad[0] if bad else "same"
    if not isinstance(r, (real.ndarray, real.generic)):
        return "same" if type(r) is type(p) and (r == p or (r != r and p != p)) else f"NumPy gave {r!r}, party {p!r}"
    if r.dtype.name != p.dtype.name:
        return f"dtype: NumPy {r.dtype.name}, party {p.dtype.name}"
    if tuple(r.shape) != tuple(p.shape):
        return f"shape: NumPy {r.shape}, party {p.shape}"
    rb, pb = real.asarray(r).tobytes(), p.tobytes()
    if rb == pb:
        return "same"
    back = real.frombuffer(pb, dtype=r.dtype).reshape(r.shape)
    ra = real.asarray(r)
    if r.dtype.kind in "fc":
        both_nan = real.isnan(ra) & real.isnan(back)
        if bool(real.all(both_nan | (ra == back))):
            return "same" if bool(real.all(both_nan | (real.signbit(ra.real) == real.signbit(back.real)))) else "the sign of a zero differs"
        wide = "complex128" if r.dtype.kind == "c" else "float64"
        if bool(real.all(both_nan | (ra == back) | (real.abs(ra.astype(wide) - back.astype(wide)) <= 4 * real.spacing(real.abs(ra)).astype("float64")))):
            return "close"
    where = int(real.argmax(real.asarray(ra != back).reshape(-1))) if ra.size else 0
    return f"values: at {where} NumPy {ra.reshape(-1)[where]!r}, party {back.reshape(-1)[where]!r}"


def case(group, what, r_fn, p_fn):
    global shown
    tally = totals.setdefault(group, {"same": 0, "close": 0, "different": 0, "handed": 0})
    mine.fallbacks.clear()
    try:
        want = r_fn()
    except Exception as e:
        want = e
    try:
        got = p_fn()
    except Exception as e:
        got = e
    if mine.fallbacks:
        tally["handed"] += 1
        return
    if isinstance(want, Exception) or isinstance(got, Exception):
        ok = isinstance(want, Exception) and isinstance(got, Exception) and (isinstance(got, type(want)) or isinstance(want, type(got)) or {type(want).__name__, type(got).__name__} <= {"TypeError", "UFuncTypeError", "_UFuncNoLoopError", "_NoLoop", "_UFuncOutputCastingError"})
        said = "same" if ok else f"NumPy {type(want).__name__ if isinstance(want, Exception) else 'answered'}: {str(want)[:90]} | party {type(got).__name__ if isinstance(got, Exception) else 'answered'}: {str(got)[:90]}"
    else:
        said = verdict(want, got)
    if said in ("same", "close"):
        tally[said] += 1
    else:
        tally["different"] += 1
        if shown < (400 if VERBOSE else 40):
            shown += 1
            print(f"DIFFERENT [{group}] {what}: {said}")


TWO = ["add", "subtract", "multiply", "divide", "floor_divide", "remainder", "power", "maximum", "minimum", "equal", "not_equal", "less",
       "less_equal", "greater", "greater_equal", "logical_and", "logical_or", "logical_xor", "bitwise_and", "bitwise_or", "bitwise_xor",
       "left_shift", "right_shift", "arctan2", "hypot", "fmax", "fmin", "copysign", "fmod"]
ONE = ["negative", "positive", "absolute", "sqrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "arcsin", "arccos",
       "arctan", "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh", "floor", "ceil", "trunc", "rint", "sign", "square", "reciprocal",
       "cbrt", "logical_not", "isnan", "isinf", "isfinite", "signbit", "invert", "conjugate"]
OPERATORS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a / b, "//": lambda a, b: a // b,
             "%": lambda a, b: a % b, "**": lambda a, b: a ** b, "<": lambda a, b: a < b, "==": lambda a, b: a == b, ">=": lambda a, b: a >= b,
             "&": lambda a, b: a & b, "|": lambda a, b: a | b, "^": lambda a, b: a ^ b, "<<": lambda a, b: a << b, ">>": lambda a, b: a >> b}

# every function of two operands, for every pair of dtypes
for name in TWO:
    for ta in TYPES:
        for tb in TYPES:
            (ra, pa), (rb, pb) = pair(ta), pair(tb)
            if name in ("power", "left_shift", "right_shift"):       # powers and shifts that mean something
                small = [abs(int(x.real)) % 6 if x == x and abs(x) != float("inf") else 2 for x in rb.tolist()] if tb != "bool" else rb.tolist()
                rb, pb = real.array(small, dtype=tb), mine.array(small, dtype=tb)
            case(f"two operands: {name}", f"{ta}, {tb}", lambda: getattr(real, name)(ra, rb), lambda: getattr(mine, name)(pa, pb))

# every function of one operand, for every dtype
for name in ONE:
    for ta in TYPES:
        ra, pa = pair(ta)
        case(f"one operand: {name}", ta, lambda: getattr(real, name)(ra), lambda: getattr(mine, name)(pa))

# operators with a Python number on either side, and between scalars
for sign, f in OPERATORS.items():
    for ta in TYPES:
        ra, pa = pair(ta)
        for number in (3, -2, 0, 1, 2.5, True, 1 + 2j, 300, -40000, 2 ** 40):
            case("array and Python number", f"{ta} {sign} {number!r}", lambda: f(ra, number), lambda: f(pa, number))
            case("Python number and array", f"{number!r} {sign} {ta}", lambda: f(number, ra), lambda: f(number, pa))
        for tb in TYPES:
            x, y = numbers(ta, 1)[0], numbers(tb, 1)[0]
            if sign in ("**", "<<", ">>") and tb != "bool":
                y = abs(int(y.real)) % 5 if y == y and abs(y) != float("inf") else 2
            case("scalar and scalar", f"{ta}({x!r}) {sign} {tb}({y!r})", lambda: f(getattr(real, ta)(x), getattr(real, tb)(y)), lambda: f(getattr(mine, ta)(x), getattr(mine, tb)(y)))
        x = numbers(ta, 1)[0]
        for number in (3, 2.5, True, 1j):
            case("scalar and Python number", f"{ta}({x!r}) {sign} {number!r}", lambda: f(getattr(real, ta)(x), number), lambda: f(getattr(mine, ta)(x), number))

# casts between every pair of dtypes
for ta in TYPES:
    for tb in TYPES:
        ra, pa = pair(ta, 60)
        case("astype", f"{ta} to {tb}", lambda: ra.astype(tb), lambda: pa.astype(tb))
        case("array(list, dtype)", f"{ta} numbers as {tb}", lambda: real.array(ra.tolist(), dtype=tb), lambda: mine.array(pa.tolist(), dtype=tb))

# numbers spread through memory, and shapes that go together
for ta, tb in (("float64", "float64"), ("float32", "float64"), ("int8", "int16"), ("int64", "float32"), ("uint8", "int8"), ("bool", "int32"),
               ("complex64", "float32"), ("uint64", "int64"), ("float16", "int8"), ("int32", "int32"), ("complex128", "int64")):
    (rm, pm), (rn, pn) = pair(ta, 24, (4, 6)), pair(tb, 24, (4, 6))
    (rv, pv), (rc, pc) = pair(tb, 6), pair(tb, 4, (4, 1))
    (rt, pt) = pair(tb, 48, (2, 4, 6))
    for sign in ("+", "*", "-", "/", "<", "=="):
        f = OPERATORS[sign]
        for what, r, p in (("m, n", lambda: f(rm, rn), lambda: f(pm, pn)), ("m, row", lambda: f(rm, rv), lambda: f(pm, pv)),
                           ("m, column", lambda: f(rm, rc), lambda: f(pm, pc)), ("column, row", lambda: f(rc, rv), lambda: f(pc, pv)),
                           ("m, 3-d", lambda: f(rm, rt), lambda: f(pm, pt)), ("m.T, n.T", lambda: f(rm.T, rn.T), lambda: f(pm.T, pn.T)),
                           ("m[::2], n[1::2]", lambda: f(rm[::2], rn[1::2]), lambda: f(pm[::2], pn[1::2])),
                           ("m[:, ::-1], n", lambda: f(rm[:, ::-1], rn), lambda: f(pm[:, ::-1], pn)),
                           ("m[1], n[:, 2:3]", lambda: f(rm[1], rn[:, 2:3]), lambda: f(pm[1], pn[:, 2:3])),
                           ("m[1:3, 1:4], n[2, 3]", lambda: f(rm[1:3, 1:4], rn[2, 3]), lambda: f(pm[1:3, 1:4], pn[2, 3])),
                           ("m[2, 3], n[0, 0]", lambda: f(rm[2, 3], rn[0, 0]), lambda: f(pm[2, 3], pn[0, 0])),
                           ("m[None], n", lambda: f(rm[None], rn), lambda: f(pm[None], pn))):
            case("shapes and steps", f"{ta} {sign} {tb}: {what}", r, p)


def in_place(np, m, n, sign):
    x = m.copy()
    if sign == "+":
        x += n
    elif sign == "-":
        x -= n
    elif sign == "*":
        x *= n
    elif sign == "/":
        x /= n
    elif sign == "//":
        x //= n
    elif sign == "&":
        x &= n
    elif sign == "[1:] += [:-1]":
        x[1:] += x[:-1]
    elif sign == "[::2] *= 3":
        x[::2] *= 3
    return x


for ta in TYPES:
    for tb in ("bool", "int8", "int64", "uint64", "float32", "float64", "complex128"):
        (rm, pm), (rn, pn) = pair(ta, 24, (4, 6)), pair(tb, 24, (4, 6))
        for sign in ("+", "-", "*", "/", "//", "&", "[1:] += [:-1]", "[::2] *= 3"):
            case("in place", f"{ta} {sign}= {tb}", lambda: in_place(real, rm, rn, sign), lambda: in_place(mine, pm, pn, sign))

# reading and writing through an index
for ta in TYPES:
    (rm, pm), (rv, pv) = pair(ta, 24, (4, 6)), pair(ta, 6)
    for what, f in (("m[1, 2]", lambda m, v: m[1, 2]), ("m[-1]", lambda m, v: m[-1]), ("m[1:3, ::2]", lambda m, v: m[1:3, ::2]), ("m[..., 0]", lambda m, v: m[..., 0]),
                    ("m[:, None, 1]", lambda m, v: m[:, None, 1]), ("v[3]", lambda m, v: v[3]), ("v[::-1]", lambda m, v: v[::-1]), ("m.T[2]", lambda m, v: m.T[2]),
                    ("m[m == m[0, 0]]", lambda m, v: m[m == m[0, 0]]), ("m.tolist()", lambda m, v: m.tolist()), ("v[2].item()", lambda m, v: v[2].item()),
                    ("m.itemsize, nbytes, strides", lambda m, v: (m.itemsize, m.nbytes, m.strides, m.T.strides, m[::2, 1:].strides)),
                    ("bytes", lambda m, v: m.tobytes()), ("m.T.copy()", lambda m, v: m.T.copy()), ("m.reshape(6, 4)", lambda m, v: m.reshape(6, 4)),
                    ("m.ravel()", lambda m, v: m.ravel()), ("m.T.ravel()", lambda m, v: m.T.ravel())):
        case("indexing", f"{ta}: {what}", lambda: f(rm, rv), lambda: f(pm, pv))

    def write(np, m, v, how):
        x = m.copy()
        if how == 0:
            x[1, 2] = v[0]
        elif how == 1:
            x[0] = v
        elif how == 2:
            x[:, 1] = 1
        elif how == 3:
            x[1:3, ::2] = v[:3]
        elif how == 4:
            x[...] = x[::-1].copy()
        elif how == 5:
            x[2] = x[1]
        elif how == 6:
            x[:, :3] = x[:, 3:]
        return x

    for how in range(7):
        case("writing through an index", f"{ta}: way {how}", lambda: write(real, rm, rv, how), lambda: write(mine, pm, pv, how))

# sums and the like, whole and along a dimension
for ta in TYPES:
    (rm, pm) = pair(ta, 24, (4, 6))
    if ta not in ("bool",) and real.dtype(ta).kind in "iu":           # small numbers: a sum that wraps is its own question
        small = [int(x) % 7 for x in rm.reshape(-1).tolist()]
        rm, pm = real.array(small, dtype=ta).reshape(4, 6), mine.array(small, dtype=ta).reshape(4, 6)
    for name in ("sum", "prod", "min", "max", "mean", "any", "all", "argmin", "argmax"):
        for axis in (None, 0, 1, -1):
            case(f"reductions: {name}", f"{ta} axis {axis}", lambda: getattr(rm, name)(axis=axis), lambda: getattr(pm, name)(axis=axis))

width = max(len(g) for g in totals)
grand = {"same": 0, "close": 0, "different": 0, "handed": 0}
for group, tally in totals.items():
    for k in grand:
        grand[k] += tally[k]
    if VERBOSE or tally["different"] or tally["handed"] or tally["close"]:
        print(f"{group:<{width}}  identical {tally['same']:5d}   to rounding {tally['close']:4d}   different {tally['different']:4d}   handed to NumPy {tally['handed']:4d}")
count = sum(grand.values())
print(f"{count} cases: {grand['same']} identical, {grand['close']} the same to rounding, {grand['different']} different, {grand['handed']} handed to NumPy")
sys.exit(1 if grand["different"] else 0)
