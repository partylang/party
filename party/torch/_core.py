"""The engine under party.torch: tensors, the operations on them and their
gradients, written in the Python that Party compiles.

party.torch loads this file through party.accel, so everything here runs as
machine code and its matrix products on Accelerate. Python sees tensors as
numbers: a handle is an index into the lists below. A tensor's numbers live
here, in one flat list of floats in row order, and never cross to Python
unless they are asked for.

Operations that could need a gradient are written on a tape as they are done;
backward() plays it in reverse. What Python no longer refers to, and the tape
no longer needs, is freed.
"""
import math

NONE: list[float] = []
DATA: list[list[float]] = []        # by handle: the numbers
GRAD: list[list[float]] = []        # ... their gradient; empty until one arrives
SHAPE: list[list[int]] = []
NEEDS: list[bool] = []              # a gradient is wanted for it
REFS: list[int] = []                # who still needs it: Python, and the tape
ADAM_M: list[list[float]] = []
ADAM_V: list[list[float]] = []
FREE: list[int] = []
TAPE: list[int] = []                # six ints for each operation: which, a, b, out, and two of its own
TAPE_F: list[float] = []            # ... and one float
STATE = [1, 20261215, 0]            # gradients on; the random generator; handles ever made

ADD, SCALE, MUL, LINEAR, NORM, EMBED, VIEW, PERMUTE, MATMUL, MASK, SOFTMAX, RELU, XENT, SELECT, NARROW, SHIFT = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16


def _size(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _make(data: list[float], shape: list[int], needs: bool) -> int:
    STATE[2] += 1
    if len(FREE) > 0:
        h = FREE.pop()
        DATA[h] = data
        GRAD[h] = NONE
        SHAPE[h] = shape
        NEEDS[h] = needs
        REFS[h] = 1
        return h
    DATA.append(data)
    GRAD.append(NONE)
    SHAPE.append(shape)
    NEEDS.append(needs)
    REFS.append(1)
    ADAM_M.append(NONE)
    ADAM_V.append(NONE)
    return len(DATA) - 1


def _drop(h: int):
    REFS[h] -= 1
    if REFS[h] == 0:
        DATA[h] = NONE
        GRAD[h] = NONE
        ADAM_M[h] = NONE
        ADAM_V[h] = NONE
        FREE.append(h)


def _record(op: int, a: int, b: int, out: int, x1: int, x2: int, f: float):
    TAPE.append(op)
    TAPE.append(a)
    TAPE.append(b)
    TAPE.append(out)
    TAPE.append(x1)
    TAPE.append(x2)
    TAPE_F.append(f)
    REFS[a] += 1
    if b >= 0:
        REFS[b] += 1
    REFS[out] += 1


def _wanted(a: int, b: int) -> bool:
    if STATE[0] == 0:
        return False
    return NEEDS[a] or (b >= 0 and NEEDS[b])


def _grad(h: int) -> list[float]:
    if len(GRAD[h]) == 0:
        GRAD[h] = [0.0] * len(DATA[h])
    return GRAD[h]


# ---- made from Python, and read by it ------------------------------------------

def new(data: list[float], shape: list[int], needs: bool) -> int:
    if len(data) != _size(shape):
        raise ValueError("the numbers do not fill the shape")
    return _make(data, shape, needs)


def full(shape: list[int], value: float, needs: bool) -> int:
    return _make([value] * _size(shape), shape, needs)


def free(h: int):
    _drop(h)


def alive() -> int:
    return len(DATA) - len(FREE)


def data_of(h: int) -> list[float]:
    return DATA[h]


def grad_of(h: int) -> list[float]:
    return GRAD[h]


def shape_of(h: int) -> list[int]:
    return SHAPE[h]


def item(h: int) -> float:
    return DATA[h][0]


def set_data(h: int, data: list[float]):
    if len(data) != len(DATA[h]):
        raise ValueError("the numbers do not fill the shape")
    DATA[h] = data


def set_needs(h: int, needs: bool):
    NEEDS[h] = needs


def needs_of(h: int) -> bool:
    return NEEDS[h]


def keep(h: int):
    """One more holder of the tensor: free() once more to let go."""
    REFS[h] += 1


def grad_mode(on: bool) -> bool:
    was = STATE[0] == 1
    STATE[0] = 1 if on else 0
    return was


def zero_grad(params: list[int]):
    for h in params:
        GRAD[h] = NONE


# ---- random numbers -----------------------------------------------------------

def seed(n: int):
    STATE[1] = n % 2147483648


def _uniform() -> float:
    STATE[1] = (STATE[1] * 1103515245 + 12345) % 2147483648
    high = STATE[1]
    STATE[1] = (STATE[1] * 1103515245 + 12345) % 2147483648
    return (high * 2147483648.0 + STATE[1]) / 4611686018427387904.0


def uniform(shape: list[int], low: float, high: float, needs: bool) -> int:
    n = _size(shape)
    data = [0.0] * n
    for i in range(n):
        data[i] = low + (high - low) * _uniform()
    return _make(data, shape, needs)


def normal(shape: list[int], spread: float, needs: bool) -> int:
    n = _size(shape)
    data = [0.0] * n
    for i in range(n):
        u = _uniform()
        if u < 1e-300:
            u = 1e-300
        data[i] = spread * math.sqrt(-2.0 * math.log(u)) * math.cos(6.283185307179586 * _uniform())
    return _make(data, shape, needs)


def randint(low: int, high: int, count: int) -> list[int]:
    out = [0] * count
    for i in range(count):
        out[i] = low + int(_uniform() * (high - low))
    return out


def multinomial(h: int) -> int:
    """An index into the tensor's numbers, drawn with those numbers as weights."""
    w = DATA[h]
    total = 0.0
    for x in w:
        total += x
    pick = _uniform() * total
    for i in range(len(w)):
        pick -= w[i]
        if pick < 0.0:
            return i
    return len(w) - 1


# ---- the matrix products: each is one call to Accelerate -------------------------

def _mm(c: list[float], co: int, a: list[float], ao: int, b: list[float], bo: int, n: int, k: int, m: int):
    """c (n by m) = a (n by k) times b (k by m)"""
    for i in range(n):
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += a[ao + i * k + t] * b[bo + t * m + j]
            c[co + i * m + j] = s


def _mm_bt(c: list[float], co: int, a: list[float], ao: int, b: list[float], bo: int, n: int, k: int, m: int, add: bool):
    """c (n by k) = or += a (n by m) times the transpose of b (k by m)"""
    if add:
        for i in range(n):
            for j in range(k):
                for t in range(m):
                    c[co + i * k + j] += a[ao + i * m + t] * b[bo + j * m + t]
    else:
        for i in range(n):
            for j in range(k):
                s = 0.0
                for t in range(m):
                    s += a[ao + i * m + t] * b[bo + j * m + t]
                c[co + i * k + j] = s


def _mm_at(c: list[float], co: int, a: list[float], ao: int, b: list[float], bo: int, n: int, k: int, m: int):
    """c (k by m) += the transpose of a (n by k) times b (n by m)"""
    for i in range(n):
        for j in range(k):
            for t in range(m):
                c[co + j * m + t] += a[ao + i * k + j] * b[bo + i * m + t]


def _mm_add(c: list[float], co: int, a: list[float], ao: int, b: list[float], bo: int, n: int, k: int, m: int):
    """c (n by m) += a (n by k) times b (k by m)"""
    for i in range(n):
        for t in range(k):
            for j in range(m):
                c[co + i * m + j] += a[ao + i * k + t] * b[bo + t * m + j]


# ---- the operations ------------------------------------------------------------

def add(a: int, b: int) -> int:
    """a + b, where b has a's shape or the shape of a's last dimensions."""
    x = DATA[a]
    y = DATA[b]
    n = len(x)
    m = len(y)
    if m == 0 or n % m != 0:
        raise ValueError("these shapes cannot be added")
    out = [0.0] * n
    if n == m:
        for i in range(n):
            out[i] = x[i] + y[i]
    else:
        for r in range(n // m):
            base = r * m
            for i in range(m):
                out[base + i] = x[base + i] + y[i]
    h = _make(out, SHAPE[a], _wanted(a, b))
    if NEEDS[h]:
        _record(ADD, a, b, h, 0, 0, 0.0)
    return h


def scale(a: int, by: float) -> int:
    x = DATA[a]
    n = len(x)
    out = [0.0] * n
    for i in range(n):
        out[i] = x[i] * by
    h = _make(out, SHAPE[a], _wanted(a, -1))
    if NEEDS[h]:
        _record(SCALE, a, -1, h, 0, 0, by)
    return h


def shift(a: int, by: float) -> int:
    x = DATA[a]
    n = len(x)
    out = [0.0] * n
    for i in range(n):
        out[i] = x[i] + by
    h = _make(out, SHAPE[a], _wanted(a, -1))
    if NEEDS[h]:
        _record(SHIFT, a, -1, h, 0, 0, by)
    return h


def mul(a: int, b: int) -> int:
    """a * b, item by item; b has a's shape or the shape of a's last dimensions."""
    x = DATA[a]
    y = DATA[b]
    n = len(x)
    m = len(y)
    if m == 0 or n % m != 0:
        raise ValueError("these shapes cannot be multiplied")
    out = [0.0] * n
    for r in range(n // m):
        base = r * m
        for i in range(m):
            out[base + i] = x[base + i] * y[i]
    h = _make(out, SHAPE[a], _wanted(a, b))
    if NEEDS[h]:
        _record(MUL, a, b, h, 0, 0, 0.0)
    return h


def linear(x: int, w: int, b: int) -> int:
    """Each row of x times the transpose of w, plus b (b < 0: no b)."""
    n_out = SHAPE[w][0]
    n_in = SHAPE[w][1]
    xs = DATA[x]
    rows = len(xs) // n_in
    if SHAPE[x][len(SHAPE[x]) - 1] != n_in:
        raise ValueError("the last dimension does not fit the weights")
    out = [0.0] * (rows * n_out)
    _mm_bt(out, 0, xs, 0, DATA[w], 0, rows, n_out, n_in, False)
    if b >= 0:
        bias = DATA[b]
        for r in range(rows):
            base = r * n_out
            for j in range(n_out):
                out[base + j] += bias[j]
    shape = SHAPE[x][:len(SHAPE[x]) - 1]
    shape.append(n_out)
    h = _make(out, shape, _wanted(x, w))
    if NEEDS[h]:
        _record(LINEAR, x, w, h, b, 0, 0.0)
        if b >= 0:
            REFS[b] += 1
    return h


def layer_norm(x: int, gain: int, bias: int, eps: float) -> int:
    """Each row to mean zero and spread one, then a gain and a bias."""
    xs = DATA[x]
    g = DATA[gain]
    b = DATA[bias]
    d = len(g)
    rows = len(xs) // d
    out = [0.0] * len(xs)
    keep = [0.0] * (len(xs) + rows)         # the normalised rows, then one scale for each row: backward wants them
    for r in range(rows):
        base = r * d
        mean = 0.0
        for i in range(d):
            mean += xs[base + i]
        mean /= d
        spread = 0.0
        for i in range(d):
            c = xs[base + i] - mean
            spread += c * c
        s = 1.0 / math.sqrt(spread / d + eps)
        keep[rows * d + r] = s
        for i in range(d):
            hat = (xs[base + i] - mean) * s
            keep[base + i] = hat
            out[base + i] = g[i] * hat + b[i]
    h = _make(out, SHAPE[x], _wanted(x, gain))
    if NEEDS[h]:
        k = _make(keep, [len(keep)], False)
        _record(NORM, x, gain, h, bias, k, 0.0)
        REFS[bias] += 1
    return h


def embedding(w: int, index: int) -> int:
    """A row of w for each number in index."""
    table = DATA[w]
    d = SHAPE[w][1]
    idx = DATA[index]
    n = len(idx)
    out = [0.0] * (n * d)
    for r in range(n):
        row = int(idx[r]) * d
        base = r * d
        for i in range(d):
            out[base + i] = table[row + i]
    shape = SHAPE[index][:]
    shape.append(d)
    h = _make(out, shape, _wanted(w, -1))
    if NEEDS[h]:
        _record(EMBED, w, index, h, 0, 0, 0.0)
    return h


def view(a: int, shape: list[int]) -> int:
    """The same numbers under another shape."""
    if _size(shape) != len(DATA[a]):
        raise ValueError("the shape does not hold these numbers")
    h = _make(DATA[a], shape, _wanted(a, -1))
    if NEEDS[h]:
        _record(VIEW, a, -1, h, 0, 0, 0.0)
    return h


def _strides(shape: list[int]) -> list[int]:
    out = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        out[i] = out[i + 1] * shape[i + 1]
    return out


def _permuted(src: list[float], shape: list[int], perm: list[int], back: bool, into: list[float]):
    """into[new place] = src[old place] for the dimensions in the order `perm`; with `back`, into[old] += src[new]."""
    rank = len(shape)
    old = _strides(shape)
    new_shape = [shape[p] for p in perm]
    count = [0] * rank
    n = len(src)
    last = rank - 1
    step = old[perm[last]]
    width = new_shape[last]
    at = 0
    while at < n:
        base = 0
        for d in range(last):
            base += count[d] * old[perm[d]]
        if back:
            for i in range(width):
                into[base + i * step] += src[at + i]
        else:
            for i in range(width):
                into[at + i] = src[base + i * step]
        at += width
        d = last - 1
        while d >= 0:
            count[d] += 1
            if count[d] < new_shape[d]:
                break
            count[d] = 0
            d -= 1


def permute(a: int, perm: list[int]) -> int:
    shape = SHAPE[a]
    out = [0.0] * len(DATA[a])
    _permuted(DATA[a], shape, perm, False, out)
    h = _make(out, [shape[p] for p in perm], _wanted(a, -1))
    if NEEDS[h]:
        p = _make([float(x) for x in perm], [len(perm)], False)
        _record(PERMUTE, a, -1, h, p, 0, 0.0)
    return h


def matmul(a: int, b: int) -> int:
    """a (..., n, k) times b (..., k, m), for each of the leading dimensions."""
    sa = SHAPE[a]
    sb = SHAPE[b]
    n = sa[len(sa) - 2]
    k = sa[len(sa) - 1]
    m = sb[len(sb) - 1]
    if sb[len(sb) - 2] != k or len(DATA[a]) // (n * k) != len(DATA[b]) // (k * m):
        raise ValueError("these shapes cannot be multiplied as matrices")
    batch = len(DATA[a]) // (n * k)
    out = [0.0] * (batch * n * m)
    x = DATA[a]
    y = DATA[b]
    for i in range(batch):
        _mm(out, i * n * m, x, i * n * k, y, i * k * m, n, k, m)
    shape = sa[:len(sa) - 1]
    shape.append(m)
    h = _make(out, shape, _wanted(a, b))
    if NEEDS[h]:
        _record(MATMUL, a, b, h, 0, 0, 0.0)
    return h


def masked_fill(a: int, mask: int, value: float) -> int:
    """`value` wherever the mask is not zero; the mask has the shape of a's last dimensions."""
    x = DATA[a]
    mk = DATA[mask]
    m = len(mk)
    out = [0.0] * len(x)
    for r in range(len(x) // m):
        base = r * m
        for i in range(m):
            out[base + i] = value if mk[i] != 0.0 else x[base + i]
    h = _make(out, SHAPE[a], _wanted(a, -1))
    if NEEDS[h]:
        _record(MASK, a, mask, h, 0, 0, 0.0)
    return h


def softmax(a: int) -> int:
    """Along the last dimension."""
    x = DATA[a]
    d = SHAPE[a][len(SHAPE[a]) - 1]
    out = [0.0] * len(x)
    for r in range(len(x) // d):
        base = r * d
        top = x[base]
        for i in range(1, d):
            if x[base + i] > top:
                top = x[base + i]
        total = 0.0
        for i in range(d):
            e = math.exp(x[base + i] - top) if x[base + i] > -1e300 else 0.0
            out[base + i] = e
            total += e
        for i in range(d):
            out[base + i] /= total
    h = _make(out, SHAPE[a], _wanted(a, -1))
    if NEEDS[h]:
        _record(SOFTMAX, a, -1, h, 0, 0, 0.0)
    return h


def relu(a: int) -> int:
    x = DATA[a]
    n = len(x)
    out = [0.0] * n
    for i in range(n):
        out[i] = x[i] if x[i] > 0.0 else 0.0
    h = _make(out, SHAPE[a], _wanted(a, -1))
    if NEEDS[h]:
        _record(RELU, a, -1, h, 0, 0, 0.0)
    return h


def cross_entropy(logits: int, targets: int) -> int:
    """The mean, over the rows, of minus the log of the share softmax gives the target."""
    x = DATA[logits]
    t = DATA[targets]
    v = SHAPE[logits][len(SHAPE[logits]) - 1]
    rows = len(t)
    if rows * v != len(x):
        raise ValueError("one target is needed for each row")
    shares = [0.0] * len(x)
    loss = 0.0
    for r in range(rows):
        base = r * v
        top = x[base]
        for i in range(1, v):
            if x[base + i] > top:
                top = x[base + i]
        total = 0.0
        for i in range(v):
            e = math.exp(x[base + i] - top)
            shares[base + i] = e
            total += e
        for i in range(v):
            shares[base + i] /= total
        loss -= math.log(shares[base + int(t[r])])
    h = _make([loss / rows], [], _wanted(logits, -1))
    if NEEDS[h]:
        k = _make(shares, [len(shares)], False)
        _record(XENT, logits, targets, h, k, 0, 0.0)
    return h


def narrow(a: int, dim: int, start: int, length: int) -> int:
    """`length` steps along one dimension, from `start`."""
    shape = SHAPE[a]
    x = DATA[a]
    inner = 1
    for d in range(dim + 1, len(shape)):
        inner *= shape[d]
    outer = len(x) // (inner * shape[dim])
    if start < 0 or length < 0 or start + length > shape[dim]:
        raise IndexError("the slice runs outside the tensor")
    out = [0.0] * (outer * length * inner)
    span = length * inner
    for o in range(outer):
        src = (o * shape[dim] + start) * inner
        dst = o * span
        for i in range(span):
            out[dst + i] = x[src + i]
    new_shape = shape[:]
    new_shape[dim] = length
    h = _make(out, new_shape, _wanted(a, -1))
    if NEEDS[h]:
        _record(NARROW, a, -1, h, dim, start, 0.0)
    return h


def stack(parts: list[int]) -> int:
    """Tensors of one shape, one after the other along a new first dimension. No gradient goes through."""
    out: list[float] = []
    for h in parts:
        for x in DATA[h]:
            out.append(x)
    shape = [len(parts)]
    for d in SHAPE[parts[0]]:
        shape.append(d)
    return _make(out, shape, False)


# ---- gradients ----------------------------------------------------------------

def backward(root: int):
    """Plays the tape back from `root`, whose gradient is one, and empties it."""
    g = _grad(root)
    for i in range(len(g)):
        g[i] = 1.0
    count = len(TAPE_F)
    for step in range(count):
        at = (count - 1 - step) * 6
        op = TAPE[at]
        a = TAPE[at + 1]
        b = TAPE[at + 2]
        out = TAPE[at + 3]
        x1 = TAPE[at + 4]
        x2 = TAPE[at + 5]
        f = TAPE_F[count - 1 - step]
        go = GRAD[out]
        if len(go) > 0:
            n = len(go)
            if op == ADD or op == MUL:
                y = DATA[b]
                x = DATA[a]
                m = len(y)
                if NEEDS[a]:
                    ga = _grad(a)
                    if op == ADD:
                        for i in range(n):
                            ga[i] += go[i]
                    else:
                        for r in range(n // m):
                            base = r * m
                            for i in range(m):
                                ga[base + i] += go[base + i] * y[i]
                if NEEDS[b]:
                    gb = _grad(b)
                    for r in range(n // m):
                        base = r * m
                        if op == ADD:
                            for i in range(m):
                                gb[i] += go[base + i]
                        else:
                            for i in range(m):
                                gb[i] += go[base + i] * x[base + i]
            elif op == SCALE:
                ga = _grad(a)
                for i in range(n):
                    ga[i] += go[i] * f
            elif op == SHIFT or op == VIEW:
                ga = _grad(a)
                for i in range(n):
                    ga[i] += go[i]
            elif op == LINEAR:
                n_out = SHAPE[b][0]
                n_in = SHAPE[b][1]
                rows = n // n_out
                if NEEDS[b]:
                    _mm_at(_grad(b), 0, go, 0, DATA[a], 0, rows, n_out, n_in)
                if x1 >= 0 and NEEDS[x1]:
                    gbias = _grad(x1)
                    for r in range(rows):
                        base = r * n_out
                        for j in range(n_out):
                            gbias[j] += go[base + j]
                if NEEDS[a]:
                    _mm_add(_grad(a), 0, go, 0, DATA[b], 0, rows, n_out, n_in)
            elif op == NORM:
                gain = DATA[b]
                d = len(gain)
                rows = n // d
                keep = DATA[x2]
                gg = _grad(b)
                gbias = _grad(x1)
                ga = _grad(a)
                for r in range(rows):
                    base = r * d
                    m1 = 0.0
                    m2 = 0.0
                    for i in range(d):
                        dy = go[base + i]
                        hat = keep[base + i]
                        gg[i] += dy * hat
                        gbias[i] += dy
                        dh = dy * gain[i]
                        m1 += dh
                        m2 += dh * hat
                    m1 /= d
                    m2 /= d
                    s = keep[rows * d + r]
                    for i in range(d):
                        ga[base + i] += s * (go[base + i] * gain[i] - m1 - keep[base + i] * m2)
            elif op == EMBED:
                d = SHAPE[a][1]
                idx = DATA[b]
                ga = _grad(a)
                for r in range(len(idx)):
                    row = int(idx[r]) * d
                    base = r * d
                    for i in range(d):
                        ga[row + i] += go[base + i]
            elif op == PERMUTE:
                _permuted(go, SHAPE[a], [int(p) for p in DATA[x1]], True, _grad(a))
            elif op == MATMUL:
                sa = SHAPE[a]
                rn = sa[len(sa) - 2]
                rk = sa[len(sa) - 1]
                rm = SHAPE[b][len(SHAPE[b]) - 1]
                batch = n // (rn * rm)
                x = DATA[a]
                y = DATA[b]
                if NEEDS[a]:
                    ga = _grad(a)
                    for i in range(batch):
                        _mm_bt(ga, i * rn * rk, go, i * rn * rm, y, i * rk * rm, rn, rk, rm, True)
                if NEEDS[b]:
                    gb = _grad(b)
                    for i in range(batch):
                        _mm_at(gb, i * rk * rm, x, i * rn * rk, go, i * rn * rm, rn, rk, rm)
            elif op == MASK:
                mk = DATA[b]
                m = len(mk)
                ga = _grad(a)
                for r in range(n // m):
                    base = r * m
                    for i in range(m):
                        if mk[i] == 0.0:
                            ga[base + i] += go[base + i]
            elif op == SOFTMAX:
                y = DATA[out]
                d = SHAPE[out][len(SHAPE[out]) - 1]
                ga = _grad(a)
                for r in range(n // d):
                    base = r * d
                    dot = 0.0
                    for i in range(d):
                        dot += y[base + i] * go[base + i]
                    for i in range(d):
                        ga[base + i] += y[base + i] * (go[base + i] - dot)
            elif op == RELU:
                y = DATA[out]
                ga = _grad(a)
                for i in range(n):
                    if y[i] > 0.0:
                        ga[i] += go[i]
            elif op == XENT:
                shares = DATA[x1]
                t = DATA[b]
                rows = len(t)
                v = len(shares) // rows
                w = go[0] / rows
                ga = _grad(a)
                for r in range(rows):
                    base = r * v
                    for i in range(v):
                        ga[base + i] += shares[base + i] * w
                    ga[base + int(t[r])] -= w
            elif op == NARROW:
                shape = SHAPE[a]
                inner = 1
                for d in range(x1 + 1, len(shape)):
                    inner *= shape[d]
                length = SHAPE[out][x1]
                span = length * inner
                ga = _grad(a)
                for o in range(n // span):
                    src = (o * shape[x1] + x2) * inner
                    dst = o * span
                    for i in range(span):
                        ga[src + i] += go[dst + i]
    clear_tape()


def clear_tape():
    """Forgets every operation written down, and frees what only they kept."""
    count = len(TAPE_F)
    for step in range(count):
        at = step * 6
        op = TAPE[at]
        _drop(TAPE[at + 1])
        if TAPE[at + 2] >= 0:
            _drop(TAPE[at + 2])
        _drop(TAPE[at + 3])
        if op == LINEAR and TAPE[at + 4] >= 0:
            _drop(TAPE[at + 4])
        elif op == NORM:
            _drop(TAPE[at + 4])
            _drop(TAPE[at + 5])
        elif op == PERMUTE or op == XENT:
            _drop(TAPE[at + 4])
    TAPE.clear()
    TAPE_F.clear()


def tape_length() -> int:
    return len(TAPE_F)


def adam_step(params: list[int], rate: float, b1: float, b2: float, eps: float, turn: int):
    """One step of Adam on each of the tensors, from its gradient. `turn` counts the steps from 1."""
    c1 = 1.0 - math.pow(b1, turn)
    c2 = 1.0 - math.pow(b2, turn)
    for h in params:
        g = GRAD[h]
        if len(g) > 0:
            n = len(g)
            if len(ADAM_M[h]) == 0:
                ADAM_M[h] = [0.0] * n
                ADAM_V[h] = [0.0] * n
            m = ADAM_M[h]
            v = ADAM_V[h]
            p = DATA[h]
            for i in range(n):
                gi = g[i]
                m[i] = b1 * m[i] + (1.0 - b1) * gi
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi
                p[i] -= rate * (m[i] / c1) / (math.sqrt(v[i] / c2) + eps)


def sgd_step(params: list[int], rate: float):
    for h in params:
        g = GRAD[h]
        if len(g) > 0:
            p = DATA[h]
            for i in range(len(g)):
                p[i] -= rate * g[i]
