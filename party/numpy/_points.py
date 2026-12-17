# party: system
"""Sorting that leaves equal values in the order in which NumPy leaves them (quick), and
np.interp: the straight lines between points, read off at any number of places. The product and the sum are rounded once
(fma), as in the NumPy that is compiled for this machine; the search begins where the last one ended."""


def _to(xp: int, count: int, v: float, j: int) -> int:
    """The last point that is not behind v, -1 if all are. j: a guess."""
    if v >= __loadf(xp + j * 8):
        if j + 1 >= count or v < __loadf(xp + j * 8 + 8):
            return j
        lo = j + 1
        hi = count
        if j + 2 >= count or v < __loadf(xp + j * 8 + 16):
            return j + 1
    else:
        lo = 0
        hi = j
        if v < __loadf(xp):
            return -1
    left = hi - lo
    while left > 1:                     # (a number, not a jump, says which half: jumps that cannot be foreseen cost more)
        half = left >> 1
        lo += half * int(v >= __loadf(xp + (lo + half) * 8))
        left -= half
    return lo


def lines(x: int, n: int, xp: int, fp: int, count: int, left: int, right: int, turned: bool, to: int):
    """left, right: the bits of what stands before the first point and behind the last. turned: the slope is worked out with 1 / the gap,
    as NumPy does it for complex numbers."""
    j = 0
    for i in range(n):
        v = __loadf(x + i * 8)
        if v != v:
            if count == 1:
                __store64(to + i * 8, __load64(fp))
            else:
                __storef(to + i * 8, v)
        else:
            at = _to(xp, count, v, j)
            if at < 0:
                __store64(to + i * 8, left)
            elif at == count - 1:
                if v > __loadf(xp + at * 8):
                    __store64(to + i * 8, right)
                else:
                    __store64(to + i * 8, __load64(fp + at * 8))
                j = at
            else:
                j = at
                x0 = __loadf(xp + at * 8)
                y0 = __loadf(fp + at * 8)
                if v == x0:
                    __storef(to + i * 8, y0)
                else:
                    y1 = __loadf(fp + at * 8 + 8)
                    x1 = __loadf(xp + at * 8 + 8)
                    if turned:
                        slope = (y1 - y0) * (1.0 / (x1 - x0))
                    else:
                        slope = (y1 - y0) / (x1 - x0)
                    y = __call("fma", 3, 1, slope, v - x0, y0)
                    if y != y:
                        y = __call("fma", 3, 1, slope, v - x1, y1)
                        if y != y and y0 == y1:
                            y = y0
                    __storef(to + i * 8, y)


# ---------------------------------------------------------------- sorting

def _swap(a: int, b: int):
    k = __load64(a)
    p = __load64(a + 8)
    __store64(a, __load64(b))
    __store64(a + 8, __load64(b + 8))
    __store64(b, k)
    __store64(b + 8, p)


def _heap(a: int, n: int):
    """The [key][place] at a, sorted through a heap: what NumPy does when splitting goes badly."""
    a = a - 16                                  # (counted from 1)
    top = n >> 1
    while top > 0:
        _sift(a, top, n)
        top -= 1
    while n > 1:
        _swap(a + 16, a + n * 16)
        n -= 1
        _sift(a, 1, n)


def _sift(a: int, i: int, n: int):
    key = __load64(a + i * 16)
    place = __load64(a + i * 16 + 8)
    j = i * 2
    while j <= n:
        if j < n and __load64(a + j * 16) < __load64(a + j * 16 + 16):
            j += 1
        if key >= __load64(a + j * 16):
            break
        __store64(a + i * 16, __load64(a + j * 16))
        __store64(a + i * 16 + 8, __load64(a + j * 16 + 8))
        i = j
        j += j
    __store64(a + i * 16, key)
    __store64(a + i * 16 + 8, place)


def quick(keys: int, n: int, to: int):
    """The places of n int64 in order. Equal ones come in the order in which numpy.argsort's introsort leaves them."""
    work = __c("malloc", n * 16 + 16)
    for i in range(n):
        __store64(work + i * 16, __load64(keys + i * 8))
        __store64(work + i * 16 + 8, i)
    stack = __c("malloc", 4096)
    sp = 0
    depth = 0
    while n >> depth > 1:
        depth += 1
    depth *= 2
    lo = work
    hi = work + n * 16 - 16
    while n > 1:
        if depth < 0:
            _heap(lo, (hi - lo) // 16 + 1)
        else:
            while hi - lo > 240:
                mid = lo + ((hi - lo) // 32) * 16
                if __load64(mid) < __load64(lo):
                    _swap(mid, lo)
                if __load64(hi) < __load64(mid):
                    _swap(hi, mid)
                if __load64(mid) < __load64(lo):
                    _swap(mid, lo)
                key = __load64(mid)
                i = lo
                j = hi - 16
                _swap(mid, j)
                while True:
                    i += 16
                    while __load64(i) < key:
                        i += 16
                    j -= 16
                    while key < __load64(j):
                        j -= 16
                    if i >= j:
                        break
                    _swap(i, j)
                _swap(i, hi - 16)
                depth -= 1
                if i - lo < hi - i:
                    __store64(stack + sp, i + 16)
                    __store64(stack + sp + 8, hi)
                    hi = i - 16
                else:
                    __store64(stack + sp, lo)
                    __store64(stack + sp + 8, i - 16)
                    lo = i + 16
                __store64(stack + sp + 16, depth)
                sp += 24
            i = lo + 16
            while i <= hi:
                key = __load64(i)
                place = __load64(i + 8)
                j = i
                while j > lo and key < __load64(j - 16):
                    __store64(j, __load64(j - 16))
                    __store64(j + 8, __load64(j - 8))
                    j -= 16
                __store64(j, key)
                __store64(j + 8, place)
                i += 16
        if sp == 0:
            break
        sp -= 24
        lo = __load64(stack + sp)
        hi = __load64(stack + sp + 8)
        depth = __load64(stack + sp + 16)
    for i in range(n):
        __store64(to + i * 8, __load64(work + i * 16 + 8))
    __c("free", stack)
    __c("free", work)


def spread(counts: int, n: int, to: int):
    """0 so many times as counts[0] says, then 1 so many times as counts[1] ...: for np.repeat."""
    at = to
    for i in range(n):
        end = at + __load64(counts + i * 8) * 8
        while at < end:
            __store64(at, i)
            at += 8
