# party: system
"""The engine under party.numpy: arrays of any shape, the operations on them,
written in the Python that Party compiles.

party.numpy loads this file through party.accel, so everything here runs as
machine code. Python sees an array as a number, its handle. An array is a
window on a buffer (a flat list of floats): where it starts, its shape, and
for each dimension how far apart its items are. A slice, a transpose and a
reshape are new windows on the same buffer, so writing through one shows in
the others, as in NumPy.

Every number is stored as a 64-bit float. An array also says what its numbers
are meant as (floats, whole numbers, or true and false), which decides how
they divide and how Python is shown them. Whole numbers are exact up to 2**53.
"""
import math

NONE: list[float] = []
BUF: list[list[float]] = []         # the buffers
BUSE: list[int] = []                # how many arrays look at each
BFREE: list[int] = []
A_BUF: list[int] = []               # by handle: which buffer (-1: the handle is free)
A_OFF: list[int] = []               # ... where in it the array starts
A_SHAPE: list[list[int]] = []
A_STEP: list[list[int]] = []        # ... how far apart the items are along each dimension
A_KIND: list[int] = []
AFREE: list[int] = []
STATE = [20261215]

FLOAT, INT, BOOL = 0, 1, 2
INF = float("inf")
NAN = INF - INF
EXACT = 4503599627370496.0          # 2**52: floats this large have no fraction

ADD, SUB, MUL, DIV, FLOORDIV, MOD, POW, MAXIMUM, MINIMUM = 1, 2, 3, 4, 5, 6, 7, 8, 9
EQ, NE, LT, LE, GT, GE, AND, OR, XOR, ATAN2, HYPOT, BITAND, BITOR, BITXOR = 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
NEG, ABS, SQRT, EXP, LOG, LOG2, LOG10, SIN, COS, TAN, ASIN, ACOS, ATAN, SINH, COSH, TANH = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
FLOOR, CEIL, TRUNC, RINT, SIGN, SQUARE, RECIP, NOT, ISNAN, ISINF, ISFINITE, EXPM1, LOG1P, CBRT, POSITIVE = 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
SUM, PROD, MIN, MAX, MEAN, ANY, ALL, ARGMIN, ARGMAX = 1, 2, 3, 4, 5, 6, 7, 8, 9
ALL_AXES = -1000


def _size(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _natural(shape: list[int]) -> list[int]:
    out = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        out[i] = out[i + 1] * shape[i + 1]
    return out


def _array(buf: int, off: int, shape: list[int], steps: list[int], kind: int) -> int:
    BUSE[buf] += 1
    if len(AFREE) > 0:
        h = AFREE.pop()
        A_BUF[h] = buf
        A_OFF[h] = off
        A_SHAPE[h] = shape
        A_STEP[h] = steps
        A_KIND[h] = kind
        return h
    A_BUF.append(buf)
    A_OFF.append(off)
    A_SHAPE.append(shape)
    A_STEP.append(steps)
    A_KIND.append(kind)
    return len(A_BUF) - 1


def _fresh(data: list[float], shape: list[int], kind: int) -> int:
    """A new array on a buffer of its own."""
    if len(BFREE) > 0:
        b = BFREE.pop()
        BUF[b] = data
        BUSE[b] = 0
    else:
        BUF.append(data)
        BUSE.append(0)
        b = len(BUF) - 1
    return _array(b, 0, shape, _natural(shape), kind)


def free(h: int):
    b = A_BUF[h]
    if b < 0:
        return
    BUSE[b] -= 1
    if BUSE[b] == 0:
        BUF[b] = NONE
        BFREE.append(b)
    A_BUF[h] = -1
    AFREE.append(h)


def alive() -> int:
    return len(A_BUF) - len(AFREE)


def _gather(buf: list[float], off: int, shape: list[int], steps: list[int]) -> list[float]:
    """The items of a window, in row order, as a list of their own."""
    rank = len(shape)
    n = _size(shape)
    out = [0.0] * n
    if n == 0:
        return out
    if rank == 0:
        out[0] = buf[off]
        return out
    last = rank - 1
    width = shape[last]
    step = steps[last]
    count = [0] * rank
    at = 0
    base = off
    while at < n:
        if step == 1:
            for i in range(width):
                out[at + i] = buf[base + i]
        else:
            for i in range(width):
                out[at + i] = buf[base + i * step]
        at += width
        d = last - 1
        while d >= 0:
            count[d] += 1
            base += steps[d]
            if count[d] < shape[d]:
                break
            base -= steps[d] * shape[d]
            count[d] = 0
            d -= 1
    return out


def _scatter(buf: list[float], off: int, shape: list[int], steps: list[int], values: list[float]):
    """Writes a list in row order into a window."""
    rank = len(shape)
    n = _size(shape)
    if n == 0:
        return
    if rank == 0:
        buf[off] = values[0]
        return
    last = rank - 1
    width = shape[last]
    step = steps[last]
    count = [0] * rank
    at = 0
    base = off
    while at < n:
        for i in range(width):
            buf[base + i * step] = values[at + i]
        at += width
        d = last - 1
        while d >= 0:
            count[d] += 1
            base += steps[d]
            if count[d] < shape[d]:
                break
            base -= steps[d] * shape[d]
            count[d] = 0
            d -= 1


def _whole(h: int) -> bool:
    """The array is all of its buffer, in order."""
    if A_OFF[h] != 0 or len(BUF[A_BUF[h]]) != _size(A_SHAPE[h]):
        return False
    shape = A_SHAPE[h]
    steps = A_STEP[h]
    want = 1
    for i in range(len(shape) - 1, -1, -1):
        if steps[i] != want and shape[i] != 1:
            return False
        want *= shape[i]
    return True


def _values(h: int) -> list[float]:
    """The array's items in row order. This may be its buffer itself: not to be written to."""
    if _whole(h):
        return BUF[A_BUF[h]]
    return _gather(BUF[A_BUF[h]], A_OFF[h], A_SHAPE[h], A_STEP[h])


def _same(a: list[int], b: list[int]) -> bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _together(a: list[int], b: list[int]) -> list[int]:
    """The shape two shapes broadcast to."""
    rank = len(a) if len(a) > len(b) else len(b)
    out = [1] * rank
    for i in range(rank):
        da = a[len(a) - rank + i] if len(a) - rank + i >= 0 else 1
        db = b[len(b) - rank + i] if len(b) - rank + i >= 0 else 1
        if da != db and da != 1 and db != 1:
            raise ValueError("operands could not be broadcast together")
        out[i] = db if da == 1 else da
    return out


def _spread(values: list[float], shape: list[int], to: list[int]) -> list[float]:
    """The items of an array of `shape`, repeated as broadcasting to `to` repeats them."""
    if _same(shape, to):
        return values
    n = _size(to)
    if len(values) == 1:
        return [values[0]] * n
    rank = len(to)
    natural = _natural(shape)
    steps = [0] * rank
    for i in range(len(shape)):
        if shape[i] != 1:
            if shape[i] != to[rank - len(shape) + i]:
                raise ValueError("could not broadcast the array to this shape")
            steps[rank - len(shape) + i] = natural[i]
    return _gather(values, 0, to, steps)


# ---- made from Python, and read by it ------------------------------------------

def new(data: list[float], shape: list[int], kind: int) -> int:
    if len(data) != _size(shape):
        raise ValueError("the numbers do not fill the shape")
    return _fresh(data, shape, kind)


def full(shape: list[int], value: float, kind: int) -> int:
    return _fresh([value] * _size(shape), shape, kind)


def arange(start: float, stop: float, step: float, kind: int) -> int:
    if step == 0.0:
        raise ValueError("arange: the step must not be zero")
    count = int(math.ceil((stop - start) / step))
    if count < 0:
        count = 0
    out = [0.0] * count
    for i in range(count):
        out[i] = start + i * step
    return _fresh(out, [count], kind)


def linspace(start: float, stop: float, count: int, endpoint: bool) -> int:
    out = [0.0] * count
    parts = count - 1 if endpoint else count
    for i in range(count):
        out[i] = start + (stop - start) * i / parts if parts > 0 else start
    if endpoint and count > 1:
        out[count - 1] = stop
    return _fresh(out, [count], FLOAT)


def eye(rows: int, cols: int, k: int, kind: int) -> int:
    out = [0.0] * (rows * cols)
    for i in range(rows):
        if 0 <= i + k < cols:
            out[i * cols + i + k] = 1.0
    return _fresh(out, [rows, cols], kind)


def shape_of(h: int) -> list[int]:
    return A_SHAPE[h]


def kind_of(h: int) -> int:
    return A_KIND[h]


def layout_of(h: int) -> list[int]:
    """Where the array starts in its buffer, then its steps."""
    out = [A_OFF[h]]
    for s in A_STEP[h]:
        out.append(s)
    return out


def data_of(h: int) -> list[float]:
    return _values(h)


def item(h: int) -> float:
    if _size(A_SHAPE[h]) != 1:
        raise ValueError("can only convert an array of size 1 to a Python scalar")
    return _values(h)[0]


def shares(a: int, b: int) -> bool:
    return A_BUF[a] == A_BUF[b]


def view(h: int, off: int, shape: list[int], steps: list[int], kind: int) -> int:
    """Another window on the array's buffer."""
    buf = BUF[A_BUF[h]]
    low = off
    high = off
    for i in range(len(shape)):
        if shape[i] == 0:
            return _fresh([], shape, kind)
        reach = steps[i] * (shape[i] - 1)
        if reach < 0:
            low += reach
        else:
            high += reach
    if low < 0 or high >= len(buf):
        raise IndexError("the window runs outside the array")
    return _array(A_BUF[h], off, shape, steps, kind)


def contiguous(h: int) -> bool:
    shape = A_SHAPE[h]
    steps = A_STEP[h]
    want = 1
    for i in range(len(shape) - 1, -1, -1):
        if steps[i] != want and shape[i] != 1:
            return False
        want *= shape[i]
    return True


def copy(h: int) -> int:
    return _fresh(_gather(BUF[A_BUF[h]], A_OFF[h], A_SHAPE[h], A_STEP[h]), A_SHAPE[h][:], A_KIND[h])


def _cast(x: list[float], kind: int) -> list[float]:
    """The numbers as an array of this kind holds them."""
    n = len(x)
    out = [0.0] * n
    if kind == INT:
        for i in range(n):
            v = x[i]
            out[i] = float(int(v)) if -EXACT < v < EXACT else v
    elif kind == BOOL:
        for i in range(n):
            out[i] = 1.0 if x[i] != 0.0 else 0.0
    else:
        for i in range(n):
            out[i] = x[i]
    return out


def astype(h: int, kind: int) -> int:
    was = A_KIND[h]
    x = _values(h)
    if kind == FLOAT or was == kind or (kind == INT and was == BOOL):
        return _fresh(x[:], A_SHAPE[h][:], kind)
    return _fresh(_cast(x, kind), A_SHAPE[h][:], kind)


def assign(h: int, src: int):
    """Puts src's items, broadcast to the shape of h, where h's items are."""
    x = _spread(_values(src), A_SHAPE[src], A_SHAPE[h])
    kind = A_KIND[h]
    if kind != FLOAT and A_KIND[src] != kind and not (kind == INT and A_KIND[src] == BOOL):
        x = _cast(x, kind)
    elif A_BUF[src] == A_BUF[h]:
        x = x[:]
    _scatter(BUF[A_BUF[h]], A_OFF[h], A_SHAPE[h], A_STEP[h], x)


def fill(h: int, value: float):
    kind = A_KIND[h]
    if kind == INT and -EXACT < value < EXACT:
        value = float(int(value))
    elif kind == BOOL:
        value = 1.0 if value != 0.0 else 0.0
    _scatter(BUF[A_BUF[h]], A_OFF[h], A_SHAPE[h], A_STEP[h], [value] * _size(A_SHAPE[h]))


# ---- item by item ---------------------------------------------------------------

def _floor(q: float) -> float:
    if q != q or q >= EXACT or q <= -EXACT:
        return q
    f = float(int(q))
    return f - 1.0 if f > q else f


def _power(x: float, y: float) -> float:
    if y == 0.0 or x == 1.0:
        return 1.0
    if x != x or y != y:
        return NAN
    if x == 0.0:
        return INF if y < 0.0 else 0.0
    odd = y == _floor(y) and _floor(y / 2.0) * 2.0 != y
    if x < 0.0 and y != _floor(y):
        return NAN
    size = y * math.log(x if x > 0.0 else -x)
    if size > 709.78:
        return -INF if (x < 0.0 and odd) else INF
    if size < -745.2:
        return 0.0
    return math.pow(x, y)


def _apply(op: int, x: list[float], y: list[float], whole: bool) -> list[float]:
    n = len(x)
    out = [0.0] * n
    if op == ADD:
        for i in range(n):
            out[i] = x[i] + y[i]
    elif op == SUB:
        for i in range(n):
            out[i] = x[i] - y[i]
    elif op == MUL:
        for i in range(n):
            out[i] = x[i] * y[i]
    elif op == DIV:
        for i in range(n):
            b = y[i]
            if b != 0.0:
                out[i] = x[i] / b
            else:
                a = x[i]
                out[i] = NAN if (a == 0.0 or a != a) else (INF if a > 0.0 else -INF)
    elif op == FLOORDIV:
        for i in range(n):
            b = y[i]
            if b != 0.0:
                out[i] = _floor(x[i] / b)
            elif whole:
                out[i] = 0.0
            else:
                a = x[i]
                out[i] = NAN if (a == 0.0 or a != a) else (INF if a > 0.0 else -INF)
    elif op == MOD:
        for i in range(n):
            b = y[i]
            a = x[i]
            if b == 0.0 or a != a or b != b or a == INF or a == -INF:
                out[i] = 0.0 if (whole and b == 0.0) else NAN
            elif b == INF or b == -INF:
                out[i] = a if (a == 0.0 or (a > 0.0) == (b > 0.0)) else b
            else:
                r = math.fmod(a, b)
                if r != 0.0 and (r < 0.0) != (b < 0.0):
                    r += b
                out[i] = r
    elif op == POW:
        for i in range(n):
            out[i] = _power(x[i], y[i])
    elif op == MAXIMUM:
        for i in range(n):
            a = x[i]
            b = y[i]
            out[i] = a if (a >= b or a != a) else b
    elif op == MINIMUM:
        for i in range(n):
            a = x[i]
            b = y[i]
            out[i] = a if (a <= b or a != a) else b
    elif op == EQ:
        for i in range(n):
            out[i] = 1.0 if x[i] == y[i] else 0.0
    elif op == NE:
        for i in range(n):
            out[i] = 1.0 if x[i] != y[i] else 0.0
    elif op == LT:
        for i in range(n):
            out[i] = 1.0 if x[i] < y[i] else 0.0
    elif op == LE:
        for i in range(n):
            out[i] = 1.0 if x[i] <= y[i] else 0.0
    elif op == GT:
        for i in range(n):
            out[i] = 1.0 if x[i] > y[i] else 0.0
    elif op == GE:
        for i in range(n):
            out[i] = 1.0 if x[i] >= y[i] else 0.0
    elif op == AND:
        for i in range(n):
            out[i] = 1.0 if (x[i] != 0.0 and y[i] != 0.0) else 0.0
    elif op == OR:
        for i in range(n):
            out[i] = 1.0 if (x[i] != 0.0 or y[i] != 0.0) else 0.0
    elif op == XOR:
        for i in range(n):
            out[i] = 1.0 if ((x[i] != 0.0) != (y[i] != 0.0)) else 0.0
    elif op == ATAN2:
        for i in range(n):
            out[i] = math.atan2(x[i], y[i])
    elif op == HYPOT:
        for i in range(n):
            out[i] = math.hypot(x[i], y[i])
    elif op == BITAND:
        for i in range(n):
            out[i] = float(int(x[i]) & int(y[i]))
    elif op == BITOR:
        for i in range(n):
            out[i] = float(int(x[i]) | int(y[i]))
    elif op == BITXOR:
        for i in range(n):
            out[i] = float(int(x[i]) ^ int(y[i]))
    else:
        raise ValueError("no such operation")
    return out


def _kind_of_two(op: int, ka: int, kb: int) -> int:
    if (op >= EQ and op <= XOR):
        return BOOL
    if op == DIV or op == ATAN2 or op == HYPOT:
        return FLOAT
    if ka == FLOAT or kb == FLOAT:
        return FLOAT
    if ka == BOOL and kb == BOOL and (op == BITAND or op == BITOR or op == BITXOR or op == MAXIMUM or op == MINIMUM):
        return BOOL
    return INT


def binary(op: int, a: int, b: int) -> int:
    sa = A_SHAPE[a]
    sb = A_SHAPE[b]
    x = _values(a)
    y = _values(b)
    shape = sa
    if not _same(sa, sb):
        shape = _together(sa, sb)
        x = _spread(x, sa, shape)
        y = _spread(y, sb, shape)
    ka = A_KIND[a]
    kb = A_KIND[b]
    return _fresh(_apply(op, x, y, ka != FLOAT and kb != FLOAT), shape[:], _kind_of_two(op, ka, kb))


def binary_number(op: int, a: int, value: float, kind: int, swapped: bool) -> int:
    """The array with one number: a op value, or value op a when swapped."""
    x = _values(a)
    y = [value] * len(x)
    ka = A_KIND[a]
    whole = ka != FLOAT and kind != FLOAT
    out = _apply(op, y, x, whole) if swapped else _apply(op, x, y, whole)
    return _fresh(out, A_SHAPE[a][:], _kind_of_two(op, ka, kind))


def unary(op: int, a: int) -> int:
    x = _values(a)
    n = len(x)
    out = [0.0] * n
    kind = FLOAT
    if op == NEG:
        kind = A_KIND[a]
        for i in range(n):
            out[i] = -x[i]
    elif op == POSITIVE:
        kind = A_KIND[a]
        for i in range(n):
            out[i] = x[i]
    elif op == ABS:
        kind = A_KIND[a]
        for i in range(n):
            out[i] = x[i] if x[i] >= 0.0 else -x[i]
    elif op == SQUARE:
        kind = A_KIND[a]
        for i in range(n):
            out[i] = x[i] * x[i]
    elif op == SIGN:
        kind = A_KIND[a]
        for i in range(n):
            v = x[i]
            out[i] = v if v != v else (1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0))
    elif op == SQRT:
        for i in range(n):
            out[i] = math.sqrt(x[i]) if x[i] >= 0.0 else NAN
    elif op == CBRT:
        for i in range(n):
            out[i] = math.cbrt(x[i])
    elif op == EXP:
        for i in range(n):
            v = x[i]
            out[i] = INF if v > 709.78 else (math.exp(v) if v == v else NAN)
    elif op == EXPM1:
        for i in range(n):
            v = x[i]
            out[i] = INF if v > 709.78 else (math.expm1(v) if v == v else NAN)
    elif op == LOG or op == LOG2 or op == LOG10 or op == LOG1P:
        for i in range(n):
            v = x[i] + 1.0 if op == LOG1P else x[i]
            if v > 0.0 and v != INF:
                out[i] = math.log(v) if op == LOG else (math.log2(v) if op == LOG2 else (math.log10(v) if op == LOG10 else math.log1p(x[i])))
            else:
                out[i] = INF if v == INF else (-INF if v == 0.0 else NAN)
    elif op == SIN or op == COS or op == TAN:
        for i in range(n):
            v = x[i]
            if v != v or v == INF or v == -INF:
                out[i] = NAN
            else:
                out[i] = math.sin(v) if op == SIN else (math.cos(v) if op == COS else math.tan(v))
    elif op == ASIN or op == ACOS:
        for i in range(n):
            v = x[i]
            if v >= -1.0 and v <= 1.0:
                out[i] = math.asin(v) if op == ASIN else math.acos(v)
            else:
                out[i] = NAN
    elif op == ATAN:
        for i in range(n):
            out[i] = math.atan(x[i])
    elif op == SINH or op == COSH:
        for i in range(n):
            v = x[i]
            if v > 710.0 or v < -710.0:
                out[i] = -INF if (v < 0.0 and op == SINH) else INF
            else:
                out[i] = math.sinh(v) if op == SINH else math.cosh(v)
    elif op == TANH:
        for i in range(n):
            out[i] = math.tanh(x[i])
    elif op == FLOOR:
        for i in range(n):
            out[i] = _floor(x[i])
    elif op == CEIL:
        for i in range(n):
            out[i] = -_floor(-x[i])
    elif op == TRUNC:
        for i in range(n):
            v = x[i]
            out[i] = float(int(v)) if -EXACT < v < EXACT else v
    elif op == RINT:
        for i in range(n):
            v = x[i]
            if v != v or v >= EXACT or v <= -EXACT:
                out[i] = v
            else:
                f = _floor(v)
                d = v - f
                out[i] = f + 1.0 if (d > 0.5 or (d == 0.5 and _floor(f / 2.0) * 2.0 != f)) else f
    elif op == RECIP:
        for i in range(n):
            v = x[i]
            out[i] = 1.0 / v if v != 0.0 else INF
    elif op == NOT:
        kind = BOOL
        for i in range(n):
            out[i] = 1.0 if x[i] == 0.0 else 0.0
    elif op == ISNAN:
        kind = BOOL
        for i in range(n):
            out[i] = 1.0 if x[i] != x[i] else 0.0
    elif op == ISINF:
        kind = BOOL
        for i in range(n):
            out[i] = 1.0 if (x[i] == INF or x[i] == -INF) else 0.0
    elif op == ISFINITE:
        kind = BOOL
        for i in range(n):
            out[i] = 1.0 if x[i] - x[i] == 0.0 else 0.0
    else:
        raise ValueError("no such operation")
    return _fresh(out, A_SHAPE[a][:], kind)


def where(c: int, a: int, b: int) -> int:
    shape = _together(_together(A_SHAPE[c], A_SHAPE[a]), A_SHAPE[b])
    cond = _spread(_values(c), A_SHAPE[c], shape)
    x = _spread(_values(a), A_SHAPE[a], shape)
    y = _spread(_values(b), A_SHAPE[b], shape)
    n = len(cond)
    out = [0.0] * n
    for i in range(n):
        out[i] = x[i] if cond[i] != 0.0 else y[i]
    ka = A_KIND[a]
    kb = A_KIND[b]
    return _fresh(out, shape, FLOAT if (ka == FLOAT or kb == FLOAT) else (BOOL if (ka == BOOL and kb == BOOL) else INT))


def clip(a: int, low: float, high: float, has_low: bool, has_high: bool) -> int:
    x = _values(a)
    n = len(x)
    out = [0.0] * n
    for i in range(n):
        v = x[i]
        if has_low and v < low:
            v = low
        if has_high and v > high:
            v = high
        out[i] = v
    return _fresh(out, A_SHAPE[a][:], A_KIND[a])


# ---- along an axis --------------------------------------------------------------

def _order(rank: int, axis: int, first: bool) -> list[int]:
    """The dimensions with `axis` moved to the front, or to the end."""
    out: list[int] = []
    if first:
        out.append(axis)
    for d in range(rank):
        if d != axis:
            out.append(d)
    if not first:
        out.append(axis)
    return out


def _turned(h: int, order: list[int]) -> list[float]:
    """The array's items in row order of its dimensions taken in `order`."""
    shape = A_SHAPE[h]
    steps = A_STEP[h]
    return _gather(BUF[A_BUF[h]], A_OFF[h], [shape[d] for d in order], [steps[d] for d in order])


def _turned_back(values: list[float], shape: list[int], order: list[int]) -> list[float]:
    """`values` are in the order of dimensions `order` of an array of `shape`: back to row order."""
    moved = [shape[d] for d in order]
    natural = _natural(moved)
    steps = [0] * len(shape)
    for i in range(len(order)):
        steps[order[i]] = natural[i]
    return _gather(values, 0, shape, steps)


def _axis(h: int, axis: int) -> int:
    rank = len(A_SHAPE[h])
    if axis < -rank or axis >= rank:
        raise IndexError("axis is out of bounds for the array")
    return axis + rank if axis < 0 else axis


def reduce(op: int, a: int, axis: int, keep: bool) -> int:
    """One number for each row along `axis` (ALL_AXES: for the whole array)."""
    shape = A_SHAPE[a]
    rank = len(shape)
    kind = A_KIND[a]
    out_shape: list[int] = []
    if axis == ALL_AXES or rank == 0:
        x = _values(a)
        width = len(x)
        rows = 1
        if keep:
            out_shape = [1] * rank
    else:
        axis = _axis(a, axis)
        x = _values(a) if axis == rank - 1 else _turned(a, _order(rank, axis, False))
        width = shape[axis]
        rows = _size(shape) // width if width > 0 else _size([shape[d] for d in range(rank) if d != axis])
        for d in range(rank):
            if d != axis:
                out_shape.append(shape[d])
            elif keep:
                out_shape.append(1)
    if width == 0 and (op == MIN or op == MAX or op == ARGMIN or op == ARGMAX):
        raise ValueError("zero-size array to a reduction which has no identity")
    out = [0.0] * rows
    for r in range(rows):
        base = r * width
        if op == SUM or op == MEAN:
            s = 0.0
            for i in range(width):
                s += x[base + i]
            out[r] = s if op == SUM else (s / width if width > 0 else NAN)
        elif op == PROD:
            s = 1.0
            for i in range(width):
                s *= x[base + i]
            out[r] = s
        elif op == MIN or op == MAX or op == ARGMIN or op == ARGMAX:
            best = x[base]
            at = 0
            if best == best:
                for i in range(1, width):
                    v = x[base + i]
                    if v != v:
                        best = v
                        at = i
                        break
                    if (v < best) if (op == MIN or op == ARGMIN) else (v > best):
                        best = v
                        at = i
            out[r] = best if (op == MIN or op == MAX) else float(at)
        elif op == ANY:
            s = 0.0
            for i in range(width):
                if x[base + i] != 0.0:
                    s = 1.0
                    break
            out[r] = s
        elif op == ALL:
            s = 1.0
            for i in range(width):
                if x[base + i] == 0.0:
                    s = 0.0
                    break
            out[r] = s
        else:
            raise ValueError("no such reduction")
    if op == MEAN:
        kind = FLOAT
    elif op == ANY or op == ALL:
        kind = BOOL
    elif op == ARGMIN or op == ARGMAX or ((op == SUM or op == PROD) and kind == BOOL):
        kind = INT
    return _fresh(out, out_shape, kind)


def accumulate(op: int, a: int, axis: int) -> int:
    """Running sums or products along an axis (ALL_AXES: of the array flattened)."""
    shape = A_SHAPE[a]
    rank = len(shape)
    kind = INT if A_KIND[a] == BOOL else A_KIND[a]
    flat = axis == ALL_AXES or rank == 0
    order: list[int] = []
    if flat:
        x = _values(a)
        width = len(x)
    else:
        axis = _axis(a, axis)
        order = _order(rank, axis, False)
        x = _turned(a, order)
        width = shape[axis]
    n = len(x)
    out = [0.0] * n
    rows = n // width if width > 0 else 0
    for r in range(rows):
        base = r * width
        s = 0.0 if op == SUM else 1.0
        for i in range(width):
            s = s + x[base + i] if op == SUM else s * x[base + i]
            out[base + i] = s
    if flat:
        return _fresh(out, [n], kind)
    return _fresh(_turned_back(out, shape, order), shape[:], kind)


def concatenate(parts: list[int], axis: int) -> int:
    """Arrays one after the other along an axis; their other dimensions must agree."""
    first = parts[0]
    rank = len(A_SHAPE[first])
    if rank == 0:
        raise ValueError("zero-dimensional arrays cannot be concatenated")
    axis = _axis(first, axis)
    order = _order(rank, axis, True)
    out: list[float] = []
    total = 0
    kind = BOOL
    for h in parts:
        shape = A_SHAPE[h]
        if len(shape) != rank:
            raise ValueError("all the input arrays must have the same number of dimensions")
        for d in range(rank):
            if d != axis and shape[d] != A_SHAPE[first][d]:
                raise ValueError("all the input array dimensions except for the concatenation axis must match exactly")
        total += shape[axis]
        k = A_KIND[h]
        if k == FLOAT or (k == INT and kind == BOOL):
            kind = k
        x = _values(h) if axis == 0 else _turned(h, order)
        for v in x:
            out.append(v)
    shape = A_SHAPE[first][:]
    shape[axis] = total
    if axis == 0:
        return _fresh(out, shape, kind)
    return _fresh(_turned_back(out, shape, order), shape, kind)


# ---- picked by other arrays -----------------------------------------------------

def take_rows(a: int, index: int) -> int:
    """For each number in `index`, that row of a (a step along its first dimension)."""
    shape = A_SHAPE[a]
    if len(shape) == 0:
        raise IndexError("too many indices for the array")
    rows = shape[0]
    x = _values(a)
    inner = len(x) // rows if rows > 0 else _size(shape[1:])
    idx = _values(index)
    out = [0.0] * (len(idx) * inner)
    for r in range(len(idx)):
        at = int(idx[r])
        if at < 0:
            at += rows
        if at < 0 or at >= rows:
            raise IndexError("index is out of bounds for the array")
        src = at * inner
        dst = r * inner
        for i in range(inner):
            out[dst + i] = x[src + i]
    new_shape = A_SHAPE[index][:]
    for d in shape[1:]:
        new_shape.append(d)
    return _fresh(out, new_shape, A_KIND[a])


def put_rows(a: int, index: int, src: int):
    """a[index] = src: the rows of a that `index` names get src's items (broadcast)."""
    shape = A_SHAPE[a]
    rows = shape[0]
    x = _gather(BUF[A_BUF[a]], A_OFF[a], shape, A_STEP[a])
    inner = len(x) // rows if rows > 0 else 0
    idx = _values(index)
    want = A_SHAPE[index][:]
    for d in shape[1:]:
        want.append(d)
    y = _spread(_values(src), A_SHAPE[src], want)
    if A_KIND[a] != FLOAT and A_KIND[src] != A_KIND[a]:
        y = _cast(y, A_KIND[a])
    for r in range(len(idx)):
        at = int(idx[r])
        if at < 0:
            at += rows
        if at < 0 or at >= rows:
            raise IndexError("index is out of bounds for the array")
        for i in range(inner):
            x[at * inner + i] = y[r * inner + i]
    _scatter(BUF[A_BUF[a]], A_OFF[a], shape, A_STEP[a], x)


def _mask_span(a: int, mask: int) -> int:
    """How many items of a each place of the mask stands for; the mask must cover a's first dimensions."""
    sa = A_SHAPE[a]
    sm = A_SHAPE[mask]
    if len(sm) > len(sa):
        raise IndexError("too many indices for the array")
    for d in range(len(sm)):
        if sm[d] != sa[d]:
            raise IndexError("boolean index did not match the indexed array")
    return _size(sa[len(sm):])


def mask_select(a: int, mask: int) -> int:
    """The items of a where the mask is true, as a list along a new first dimension."""
    inner = _mask_span(a, mask)
    x = _values(a)
    m = _values(mask)
    out: list[float] = []
    count = 0
    for r in range(len(m)):
        if m[r] != 0.0:
            count += 1
            base = r * inner
            for i in range(inner):
                out.append(x[base + i])
    shape = [count]
    for d in A_SHAPE[a][len(A_SHAPE[mask]):]:
        shape.append(d)
    return _fresh(out, shape, A_KIND[a])


def mask_assign(a: int, mask: int, src: int):
    """a[mask] = src: src is one item, or one for each true place of the mask."""
    inner = _mask_span(a, mask)
    shape = A_SHAPE[a]
    x = _gather(BUF[A_BUF[a]], A_OFF[a], shape, A_STEP[a])
    m = _values(mask)
    count = 0
    for v in m:
        if v != 0.0:
            count += 1
    want = [count]
    for d in shape[len(A_SHAPE[mask]):]:
        want.append(d)
    y = _spread(_values(src), A_SHAPE[src], want)
    if A_KIND[a] != FLOAT and A_KIND[src] != A_KIND[a]:
        y = _cast(y, A_KIND[a])
    at = 0
    for r in range(len(m)):
        if m[r] != 0.0:
            base = r * inner
            for i in range(inner):
                x[base + i] = y[at + i]
            at += inner
    _scatter(BUF[A_BUF[a]], A_OFF[a], shape, A_STEP[a], x)


def nonzero(a: int) -> list[int]:
    """The places, counted in row order, of the items that are not zero."""
    x = _values(a)
    out: list[int] = []
    for i in range(len(x)):
        if x[i] != 0.0:
            out.append(i)
    return out


# ---- order -----------------------------------------------------------------------

def _sorted_row(x: list[float], base: int, width: int) -> list[float]:
    """One row in rising order, the nans last."""
    real: list[float] = []
    nans = 0
    for i in range(width):
        v = x[base + i]
        if v != v:
            nans += 1
        else:
            real.append(v)
    out = sorted(real)
    for _ in range(nans):
        out.append(NAN)
    return out


def sort(a: int, axis: int) -> int:
    shape = A_SHAPE[a]
    rank = len(shape)
    flat = axis == ALL_AXES
    order: list[int] = []
    if flat:
        x = _values(a)
        width = len(x)
    else:
        axis = _axis(a, axis)
        order = _order(rank, axis, False)
        x = _turned(a, order)
        width = shape[axis]
    n = len(x)
    out = [0.0] * n
    rows = n // width if width > 0 else 0
    for r in range(rows):
        row = _sorted_row(x, r * width, width)
        for i in range(width):
            out[r * width + i] = row[i]
    if flat:
        return _fresh(out, [n], A_KIND[a])
    return _fresh(_turned_back(out, shape, order), shape[:], A_KIND[a])


def argsort(a: int, axis: int) -> int:
    """For each row along the axis, the places of its items in rising order; equal items keep their order."""
    shape = A_SHAPE[a]
    rank = len(shape)
    flat = axis == ALL_AXES
    order: list[int] = []
    if flat:
        x = _values(a)
        width = len(x)
    else:
        axis = _axis(a, axis)
        order = _order(rank, axis, False)
        x = _turned(a, order)
        width = shape[axis]
    n = len(x)
    out = [0.0] * n
    rows = n // width if width > 0 else 0
    for r in range(rows):
        base = r * width
        pairs: list[tuple[float, int]] = []
        late: list[int] = []
        for i in range(width):
            v = x[base + i]
            if v != v:
                late.append(i)
            else:
                pairs.append((v, i))
        at = 0
        for pair in sorted(pairs):
            out[base + at] = float(pair[1])
            at += 1
        for i in late:
            out[base + at] = float(i)
            at += 1
    if flat:
        return _fresh(out, [n], INT)
    return _fresh(_turned_back(out, shape, order), shape[:], INT)


def unique(a: int) -> int:
    row = _sorted_row(_values(a), 0, _size(A_SHAPE[a]))
    out: list[float] = []
    for i in range(len(row)):
        v = row[i]
        if i == 0 or v != row[i - 1]:
            if v == v or i == 0 or row[i - 1] == row[i - 1]:
                out.append(v)
    return _fresh(out, [len(out)], A_KIND[a])


def searchsorted(a: int, values: int, right: bool) -> int:
    """Where each value would go into the sorted array a to keep it sorted."""
    x = _values(a)
    v = _values(values)
    out = [0.0] * len(v)
    for r in range(len(v)):
        want = v[r]
        low = 0
        high = len(x)
        while low < high:
            mid = (low + high) // 2
            if (x[mid] <= want) if right else (x[mid] < want):
                low = mid + 1
            else:
                high = mid
        out[r] = float(low)
    return _fresh(out, A_SHAPE[values][:], INT)


# ---- matrices -------------------------------------------------------------------

def _mm(c: list[float], co: int, a: list[float], ao: int, b: list[float], bo: int, n: int, k: int, m: int):
    """c (n by m) = a (n by k) times b (k by m): one call to Accelerate"""
    for i in range(n):
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += a[ao + i * k + t] * b[bo + t * m + j]
            c[co + i * m + j] = s


def matmul(a: int, b: int) -> int:
    """a (..., n, k) times b (..., k, m). Each has two dimensions or more; one may have just two."""
    sa = A_SHAPE[a]
    sb = A_SHAPE[b]
    if len(sa) < 2 or len(sb) < 2:
        raise ValueError("matmul: each input needs two dimensions here")
    n = sa[len(sa) - 2]
    k = sa[len(sa) - 1]
    m = sb[len(sb) - 1]
    if sb[len(sb) - 2] != k:
        raise ValueError("matmul: the inner dimensions do not match")
    x = _values(a)
    y = _values(b)
    lead_a = sa[:len(sa) - 2]
    lead_b = sb[:len(sb) - 2]
    lead = _together(lead_a, lead_b)
    batch = _size(lead)
    if not _same(lead_a, lead):
        want = lead[:]
        want.append(n)
        want.append(k)
        x = _spread(x, sa, want)
    if not _same(lead_b, lead):
        want = lead[:]
        want.append(k)
        want.append(m)
        y = _spread(y, sb, want)
    out = [0.0] * (batch * n * m)
    for i in range(batch):
        _mm(out, i * n * m, x, i * n * k, y, i * k * m, n, k, m)
    shape = lead[:]
    shape.append(n)
    shape.append(m)
    return _fresh(out, shape, FLOAT if (A_KIND[a] == FLOAT or A_KIND[b] == FLOAT) else INT)


def _eliminate(m: list[float], n: int, rhs: list[float], cols: int) -> float:
    """Gaussian elimination with the largest pivot of each column, in place: m becomes upper
    triangular, rhs follows along. The determinant, or 0.0 when a pivot is zero."""
    det = 1.0
    for c in range(n):
        best = c
        size = m[c * n + c] if m[c * n + c] >= 0.0 else -m[c * n + c]
        for r in range(c + 1, n):
            v = m[r * n + c] if m[r * n + c] >= 0.0 else -m[r * n + c]
            if v > size:
                size = v
                best = r
        if size == 0.0:
            return 0.0
        if best != c:
            det = -det
            for j in range(n):
                t = m[c * n + j]
                m[c * n + j] = m[best * n + j]
                m[best * n + j] = t
            for j in range(cols):
                t = rhs[c * cols + j]
                rhs[c * cols + j] = rhs[best * cols + j]
                rhs[best * cols + j] = t
        pivot = m[c * n + c]
        det *= pivot
        for r in range(c + 1, n):
            f = m[r * n + c] / pivot
            if f != 0.0:
                for j in range(c, n):
                    m[r * n + j] -= f * m[c * n + j]
                for j in range(cols):
                    rhs[r * cols + j] -= f * rhs[c * cols + j]
    return det


def det(a: int) -> float:
    shape = A_SHAPE[a]
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("det: a square matrix is needed")
    n = shape[0]
    none: list[float] = []
    return _eliminate(_values(a)[:], n, none, 0)


def solve(a: int, b: int) -> int:
    """x with a x = b, for a square a; b is one right-hand side or a matrix of them."""
    shape = A_SHAPE[a]
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("solve: a square matrix is needed")
    n = shape[0]
    sb = A_SHAPE[b]
    if len(sb) == 0 or sb[0] != n or len(sb) > 2:
        raise ValueError("solve: the right-hand side does not fit the matrix")
    cols = 1 if len(sb) == 1 else sb[1]
    m = _values(a)[:]
    rhs = _values(b)[:]
    if _eliminate(m, n, rhs, cols) == 0.0:
        raise ZeroDivisionError("Singular matrix")
    for c in range(cols):
        for r in range(n - 1, -1, -1):
            s = rhs[r * cols + c]
            for j in range(r + 1, n):
                s -= m[r * n + j] * rhs[j * cols + c]
            rhs[r * cols + c] = s / m[r * n + r]
    return _fresh(rhs, sb[:], FLOAT)


# ---- random numbers -------------------------------------------------------------

def seed(n: int):
    STATE[0] = n % 2147483648


def _uniform() -> float:
    STATE[0] = (STATE[0] * 1103515245 + 12345) % 2147483648
    high = STATE[0]
    STATE[0] = (STATE[0] * 1103515245 + 12345) % 2147483648
    return (high * 2147483648.0 + STATE[0]) / 4611686018427387904.0


def random(shape: list[int]) -> int:
    n = _size(shape)
    out = [0.0] * n
    for i in range(n):
        out[i] = _uniform()
    return _fresh(out, shape, FLOAT)


def normal(shape: list[int], mean: float, spread: float) -> int:
    n = _size(shape)
    out = [0.0] * n
    for i in range(n):
        u = _uniform()
        if u < 1e-300:
            u = 1e-300
        out[i] = mean + spread * math.sqrt(-2.0 * math.log(u)) * math.cos(6.283185307179586 * _uniform())
    return _fresh(out, shape, FLOAT)


def integers(low: int, high: int, shape: list[int]) -> int:
    n = _size(shape)
    out = [0.0] * n
    for i in range(n):
        out[i] = float(low + int(_uniform() * (high - low)))
    return _fresh(out, shape, INT)


def permutation(n: int) -> int:
    out = [0.0] * n
    for i in range(n):
        out[i] = float(i)
    for i in range(n - 1, 0, -1):
        j = int(_uniform() * (i + 1))
        t = out[i]
        out[i] = out[j]
        out[j] = t
    return _fresh(out, [n], INT)


# ---- to and from the native front (_front.py), whose arrays are plain memory ------

def from_address(address: int, shape: list[int], kind: int) -> int:
    """An array of this shape from the numbers at an address, in row order."""
    n = _size(shape)
    out = [0.0] * n
    for i in range(n):
        out[i] = __loadf(address + i * 8)
    return _fresh(out, shape, kind)


def to_address(h: int, address: int):
    """The array's numbers, in row order, to the memory at an address."""
    x = _values(h)
    for i in range(len(x)):
        __storef(address + i * 8, x[i])


def spread_to(h: int, shape: list[int], kind: int) -> int:
    """The array broadcast to a shape and held as an array of `kind` holds its numbers: what is assigned."""
    x = _spread(_values(h), A_SHAPE[h], shape)
    if kind != FLOAT and A_KIND[h] != kind and not (kind == INT and A_KIND[h] == BOOL):
        x = _cast(x, kind)
    else:
        x = x[:]
    return _fresh(x, shape[:], kind)
