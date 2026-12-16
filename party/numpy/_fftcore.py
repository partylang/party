# party: system
"""The compiled part of numpy.fft and numpy.linalg in party.numpy.

A system module: Python that Party compiles, working on addresses. numpy.fft's
transforms are in the second half, over the passes in _fftcore.s. The first
half is what numpy.linalg does to every matrix of a stack: a call to a LAPACK
routine (its address is handed in), and the loops NumPy itself runs over what
LAPACK gives back. NumPy was compiled with fused multiply-adds, so wherever a
product is added to something here, it is fused as it is there.
"""


# ---- numpy.linalg: a stack of matrices ----------------------------------------------

# What a call needs is in one block of whole numbers (see _Call in _linalg.py): LAPACK's 16 arguments (those
# a routine does not take are never looked at), copies of the numbers they point to, and the copies to make:
# [LAPACK's side][lines][numbers in a line][bytes of a number, negative: an identity matrix][our side]
# [steps: line, number, matrix].

INFO, MOVES, ROUTINE, INTO, OUT, CHECKED = 248, 256, 640, 648, 656, 664


def _run(call: int) -> int:
    """One call to LAPACK, on the matrix already in its memory. Returns 1 where that did not work."""
    if __load64(call + CHECKED):            # LAPACK may not come back from an inf
        if __c("pk_f_unfit", __load64(call + MOVES), __load64(call + CHECKED)):
            return 1
    __store64(call + INFO, 0)
    __call2(__load64(call + ROUTINE), __load64(call), __load64(call + 8), __load64(call + 16), __load64(call + 24),
            __load64(call + 32), __load64(call + 40), __load64(call + 48), __load64(call + 56),
            __load64(call + 64), __load64(call + 72), __load64(call + 80), __load64(call + 88),
            __load64(call + 96), __load64(call + 104), __load64(call + 112), __load64(call + 120))
    return 1 if __load64(call + INFO) != 0 else 0


def _bring(call: int):
    """Copies the next matrices to LAPACK's memory."""
    for k in range(__load64(call + INTO)):
        m = call + MOVES + k * 64
        ours, size = __load64(m + 32), __load64(m + 24)
        if size < 0:                        # not from anywhere: an identity matrix
            to, n = __load64(m), __load64(m + 8)
            __c("bzero", to, -size * n * n)
            for i in range(n):
                __storef(to - i * (n + 1) * size, 1.0)
            continue
        __c("pk_f_gather", __load64(m), ours, __load64(m + 8), __load64(m + 16), __load64(m + 40), __load64(m + 48), size)
        __store64(m + 32, ours + __load64(m + 56))


def stack(call: int, count: int, failed: int) -> int:
    """Calls a LAPACK routine for `count` matrices, each copied to the same memory and its answers away from
    there. Sets failed[i] where it did not work; returns how often that was."""
    bad = 0
    into = __load64(call + INTO)
    out = __load64(call + OUT)
    for i in range(count):
        _bring(call)
        wrong = _run(call)
        __store8(failed + i, wrong)
        bad += wrong
        for k in range(into, into + out):
            m = call + MOVES + k * 64
            ours = __load64(m + 32)
            __c("pk_f_scatter", __load64(m), ours, __load64(m + 8), __load64(m + 16), __load64(m + 40), __load64(m + 48), __load64(m + 24))
            __store64(m + 32, ours + __load64(m + 56))
    return bad


def determinants(call: int, count: int, n: int, pivots: int, sign: int, log: int, det: int) -> int:
    """The sign of each determinant and the logarithm of its size, or (where `det` is not 0) the determinant."""
    a = __load64(call + MOVES)
    for i in range(count):
        _bring(call)
        s, total = 1.0, 0.0
        if _run(call):
            s, total = 0.0, __dd("log", 0.0)
        else:
            for k in range(n):
                if __load64(pivots + k * 8) != k + 1:
                    s = -s
            for k in range(n):
                x = __loadf(a + k * (n + 1) * 8)
                if x < 0.0:
                    s = -s
                    x = -x
                total += __dd("log", x)
        if det:
            __storef(det + i * 8, s * __dd("exp", total))
        else:
            __storef(sign + i * 8, s)
            __storef(log + i * 8, total)
    return 0


def complex_determinants(call: int, count: int, n: int, pivots: int, sign: int, log: int, det: int) -> int:
    a = __load64(call + MOVES)
    for i in range(count):
        _bring(call)
        re, im, total = 1.0, 0.0, 0.0
        if _run(call):
            re, total = 0.0, __dd("log", 0.0)
        else:
            for k in range(n):
                if __load64(pivots + k * 8) != k + 1:
                    re = -re
            for k in range(n):
                at = a + k * (n + 1) * 16
                size = __dd("cabs", __loadf(at), __loadf(at + 8))
                x = __dd("pk_f_over", __loadf(at), size)
                y = __dd("pk_f_over", __loadf(at + 8), size)
                was = re
                re = __dd("pk_f_less", was, x, im * y)
                im = __dd("fma", was, y, im * x)
                total += __dd("log", size)
        if det:
            size = __dd("exp", total)
            __storef(det + i * 16, __dd("pk_f_less", re, size, im * 0.0))
            __storef(det + i * 16 + 8, __dd("fma", re, 0.0, im * size))
        else:
            __storef(sign + i * 16, re)
            __storef(sign + i * 16 + 8, im)
            __storef(log + i * 8, total)
    return 0


def clear_triangle(a: int, m: int, n: int, count: int, size: int, below: int) -> int:
    """Puts zeros below the diagonal of each m by n matrix, or above it."""
    for i in range(count):
        for k in range(m):
            if below:
                __c("bzero", a + k * n * size, (k if k < n else n) * size)
            elif k + 1 < n:
                __c("bzero", a + (k * n + k + 1) * size, (n - k - 1) * size)
        a += m * n * size
    return 0


def eigenvalues(parts: int, n: int, count: int, out: int) -> int:
    """The eigenvalues of real matrices as complex numbers, from n real and then n imaginary parts for each."""
    for i in range(count):
        for k in range(n):
            __store64(out, __load64(parts + k * 8))
            __store64(out + 8, __load64(parts + (n + k) * 8))
            out += 16
        parts += n * 16
    return 0


def eigenvectors(v: int, parts: int, n: int, count: int, out: int) -> int:
    """The eigenvectors of real matrices as complex numbers, each a column. geev leaves a real one as a
    row of `v`, and a pair of conjugate ones as a row of real and a row of imaginary parts."""
    for i in range(count):
        k = 0
        while k < n:
            row = v + k * n * 8
            pair = __loadf(parts + (n + k) * 8) != 0.0
            for j in range(n):
                at = out + (j * n + k) * 16
                re = __loadf(row + j * 8)
                __storef(at, re)
                if pair:
                    im = __loadf(row + (n + j) * 8)
                    __storef(at + 8, im)
                    __storef(at + 16, re)
                    __storef(at + 24, -im)
                else:
                    __storef(at + 8, 0.0)
            k += 2 if pair else 1
        v += n * n * 8
        parts += n * 16
        out += n * n * 16
    return 0


def squares(x: int, n: int) -> float:
    """The sum of the squares of n numbers, added as NumPy's lstsq adds its residuals."""
    total = 0.0
    for i in range(n):
        v = __loadf(x + i * 8)
        total = __dd("fma", v, v, total)
    return total


def complex_squares(x: int, n: int) -> float:
    total = 0.0
    for i in range(n):
        re, im = __loadf(x + i * 16), __loadf(x + i * 16 + 8)
        total += __dd("fma", re, re, im * im)
    return total


# ---- numpy.linalg: products, by the routines of BLAS that NumPy calls -----------------
# Kinds of number: 10 float32, 11 float64, 12 complex64, 13 complex128. Steps are in bytes.

F4, F8, C8, C16 = 10, 11, 12, 13
ROWS, UPPER = 101, 121


def _size(kind: int) -> int:
    return 4 if kind == F4 else 16 if kind == C16 else 8


def _dot(kind: int, conj: int, x: int, sx: int, y: int, sy: int, n: int, z: int):
    """*z = the dot product of two rows of n numbers: BLAS for steps forward, else one by one."""
    size = _size(kind)
    if sx > 0 and sy > 0 and sx % size == 0 and sy % size == 0:
        ix, iy = sx // size, sy // size
        if kind == F8:
            __storef(z, 0.0 + __call("cblas_ddot$NEWLAPACK$ILP64", 0, 1, n, x, ix, y, iy))
        elif kind == F4:
            __call("pk_f_round", 1, 0, 0.0 + __call("pk_f_sdot", 0, 1, n, x, ix, y, iy), z)
        elif kind == C8:
            if conj:
                __c("cblas_cdotc_sub$NEWLAPACK$ILP64", n, x, ix, y, iy, z)
            else:
                __c("cblas_cdotu_sub$NEWLAPACK$ILP64", n, x, ix, y, iy, z)
        elif conj:
            __c("cblas_zdotc_sub$NEWLAPACK$ILP64", n, x, ix, y, iy, z)
        else:
            __c("cblas_zdotu_sub$NEWLAPACK$ILP64", n, x, ix, y, iy, z)
    elif kind == F8:
        __c("pk_f_row_float64", x, sx, y, sy, n, z)
    elif kind == F4:
        __c("pk_f_row_float32", x, sx, y, sy, n, z)
    elif kind == C8 and conj:
        __c("pk_f_row_complex64_wide", x, sx, y, sy, n, z, 1)
    elif kind == C8:
        __c("pk_f_row_complex64", x, sx, y, sy, n, z, 0)
    else:
        __c("pk_f_row_complex128", x, sx, y, sy, n, z, conj)


def dots(kind: int, conj: int, xs: int, sx: int, ys: int, sy: int, n: int, z: int, count: int) -> int:
    """Dot products of `count` pairs of rows; `xs` and `ys` are where the addresses of the rows are."""
    for i in range(count):
        _dot(kind, conj, __load64(xs + i * 8), sx, __load64(ys + i * 8), sy, n, z + i * _size(kind))
    return 0


def one_by_one(kind: int, xs: int, xm: int, xn: int, ys: int, yn: int, yp: int, z: int, m: int, n: int, p: int, count: int) -> int:
    """Matrix products without BLAS, for the shapes NumPy does not give to it."""
    size = _size(kind)
    for i in range(count):
        x, y = __load64(xs + i * 8), __load64(ys + i * 8)
        for j in range(m):
            for k in range(p):
                if kind == F8:
                    __c("pk_f_row_float64", x + j * xm, xn, y + k * yp, yn, n, z)
                elif kind == F4:
                    __c("pk_f_row_float32", x + j * xm, xn, y + k * yp, yn, n, z)
                elif kind == C8:
                    __c("pk_f_row_complex64", x + j * xm, xn, y + k * yp, yn, n, z, 0)
                else:
                    __c("pk_f_row_complex128", x + j * xm, xn, y + k * yp, yn, n, z, 0)
                z += size
    return 0


def gemv(kind: int, order: int, trans: int, m: int, n: int, xs: int, lda: int, ys: int, step: int, z: int, each: int, count: int, one: int) -> int:
    """Products of a matrix and a vector. `one` is where BLAS finds a complex 1 and, after it, a 0."""
    zero = one + (8 if kind == C8 else 16)
    for i in range(count):
        x, y = __load64(xs + i * 8), __load64(ys + i * 8)
        if kind == F8:
            __call("cblas_dgemv$NEWLAPACK$ILP64", 2, 0, 1.0, 0.0, order, trans, m, n, x, lda, y, step, z, 1)
        elif kind == F4:
            __c("pk_f_sgemv", order, trans, m, n, x, lda, y, step, z, 1)
        elif kind == C8:
            __c("cblas_cgemv$NEWLAPACK$ILP64", order, trans, m, n, one, x, lda, y, step, zero, z, 1)
        else:
            __c("cblas_zgemv$NEWLAPACK$ILP64", order, trans, m, n, one, x, lda, y, step, zero, z, 1)
        z += each
    return 0


def gemm(kind: int, tx: int, ty: int, m: int, p: int, n: int, xs: int, lda: int, ys: int, ldb: int, z: int, count: int, one: int) -> int:
    """Products of matrices; those of a matrix and itself transposed are half the work."""
    zero = one + (8 if kind == C8 else 16)
    size = _size(kind)
    for i in range(count):
        x, y = __load64(xs + i * 8), __load64(ys + i * 8)
        if x == y and m == p and lda == ldb and tx != ty:
            if kind == F8:
                __call("cblas_dsyrk$NEWLAPACK$ILP64", 2, 0, 1.0, 0.0, ROWS, UPPER, tx, p, n, x, lda, z, p)
            elif kind == F4:
                __c("pk_f_ssyrk", ROWS, UPPER, tx, p, n, x, lda, z, p)
            elif kind == C8:
                __c("cblas_csyrk$NEWLAPACK$ILP64", ROWS, UPPER, tx, p, n, one, x, lda, zero, z, p)
            else:
                __c("cblas_zsyrk$NEWLAPACK$ILP64", ROWS, UPPER, tx, p, n, one, x, lda, zero, z, p)
            for j in range(p):
                for k in range(j + 1, p):
                    to, source = z + (k * p + j) * size, z + (j * p + k) * size
                    if kind == F4:
                        __store32(to, __load32(source))
                    else:
                        __store64(to, __load64(source))
                        if kind == C16:
                            __store64(to + 8, __load64(source + 8))
        elif kind == F8:
            __call("cblas_dgemm$NEWLAPACK$ILP64", 2, 0, 1.0, 0.0, ROWS, tx, ty, m, p, n, x, lda, y, ldb, z, p)
        elif kind == F4:
            __c("pk_f_sgemm", ROWS, tx, ty, m, p, n, x, lda, y, ldb, z, p)
        elif kind == C8:
            __c("cblas_cgemm$NEWLAPACK$ILP64", ROWS, tx, ty, m, p, n, one, x, lda, y, ldb, zero, z, p)
        else:
            __c("cblas_zgemm$NEWLAPACK$ILP64", ROWS, tx, ty, m, p, n, one, x, lda, y, ldb, zero, z, p)
        z += m * p * size
    return 0


def axpy(kind: int, n: int, a: int, x: int, step: int, z: int) -> int:
    """z += *a times x, for n numbers."""
    if kind == F8:
        __call("cblas_daxpy$NEWLAPACK$ILP64", 1, 0, __loadf(a), n, x, step, z, 1)
    elif kind == F4:
        __c("pk_f_saxpy", n, a, x, step, z, 1)
    elif kind == C8:
        __c("cblas_caxpy$NEWLAPACK$ILP64", n, a, x, step, z, 1)
    else:
        __c("cblas_zaxpy$NEWLAPACK$ILP64", n, a, x, step, z, 1)
    return 0


def length(kind: int, x: int, step: int, n: int, out: int) -> int:
    """The square root of the sum of the squares of n numbers, as numpy.linalg.norm comes by it."""
    if kind == F8 or kind == F4:
        _dot(kind, 0, x, step, x, step, n, out)
        if kind == F8:
            __storef(out, __dd("sqrt", __loadf(out)))
        else:
            __call("pk_f_round", 1, 0, __dd("sqrt", __cd("pk_f_single", out)), out)
        return 0
    half, part = (F4, 4) if kind == C8 else (F8, 8)
    _dot(half, 0, x, step, x, step, n, out)
    _dot(half, 0, x + part, step, x + part, step, n, out + 8)
    if half == F8:
        __storef(out, __dd("sqrt", __loadf(out) + __loadf(out + 8)))
    else:
        __call("pk_f_round", 1, 0, __cd("pk_f_single", out) + __cd("pk_f_single", out + 8), out)
        __call("pk_f_round", 1, 0, __dd("sqrt", __cd("pk_f_single", out)), out)
    return 0


def entry(which: int) -> int:
    """Where C can call functions of this file without the checks of a call from Python, while other threads run it."""
    if which == 0:
        return __job("stack")
    if which == 1:
        return __job("determinants")
    if which == 2:
        return __job("complex_determinants")
    if which == 3:
        return __job("gemm")
    if which == 4:
        return __job("complex_to_complex")
    return __job("real_to_complex") if which == 5 else __job("complex_to_real")


# ---- numpy.fft: plans --------------------------------------------------------------------
# A plan is a block of whole numbers: what is needed to transform n numbers of one kind. How n is
# taken apart, and every twiddle factor, is as in pocketfft, which NumPy has in it.

P_N = 0             # how many numbers
P_REAL = 8          # bytes of a real number, 8 or 4
P_WAY = 16          # 0 by its factors, 1 by Bluestein's way, for a large prime factor
P_COUNT = 24        # how many factors
P_GENERIC = 32      # is one of them without a pass of its own?
P_WORK = 40         # memory for the passes
P_SUB = 48          # Bluestein: the plan of a longer transform, its length, and two tables
P_LONG = 56
P_CHIRP = 64
P_SPECTRUM = 72
P_FACTOR = 80       # room for what a transform is multiplied by
P_FACTORS = 88      # [factor][ido][l1][twiddles][what the pass for any factor takes its turns from]
PI = 3.141592653589793


def _angle(x: int, n: int, ang: float, out: int):
    """The cosine and the sine of x / n of a full turn, each from an angle of an eighth of a turn at most."""
    x = x * 8
    if x < 4 * n:
        if x < 2 * n:
            if x < n:
                a = float(x) * ang
                re, im = __dd("cos", a), __dd("sin", a)
            else:
                a = float(2 * n - x) * ang
                re, im = __dd("sin", a), __dd("cos", a)
        else:
            x -= 2 * n
            if x < n:
                a = float(x) * ang
                re, im = -__dd("sin", a), __dd("cos", a)
            else:
                a = float(2 * n - x) * ang
                re, im = -__dd("cos", a), __dd("sin", a)
    else:
        x = 8 * n - x
        if x < 2 * n:
            if x < n:
                a = float(x) * ang
                re, im = __dd("cos", a), -__dd("sin", a)
            else:
                a = float(2 * n - x) * ang
                re, im = __dd("sin", a), -__dd("cos", a)
        else:
            x -= 2 * n
            if x < n:
                a = float(x) * ang
                re, im = -__dd("sin", a), -__dd("cos", a)
            else:
                a = float(2 * n - x) * ang
                re, im = -__dd("cos", a), -__dd("sin", a)
    __storef(out, re)
    __storef(out + 8, im)


def _turns(n: int) -> int:
    """Two short tables whose products are all the n-th parts of a turn: [n][shift][the first][the second]."""
    ang = 0.25 * PI / float(n)
    half = (n + 2) // 2
    shift = 1
    while (1 << shift) * (1 << shift) < half:
        shift += 1
    fine = 1 << shift
    coarse = (half + fine - 1) // fine
    t = __c("malloc", 32 + (fine + coarse) * 16)
    a, b = t + 32, t + 32 + fine * 16
    __store64(t, n)
    __store64(t + 8, shift)
    __store64(t + 16, a)
    __store64(t + 24, b)
    __storef(a, 1.0)
    __storef(a + 8, 0.0)
    __storef(b, 1.0)
    __storef(b + 8, 0.0)
    for i in range(1, fine):
        _angle(i, n, ang, a + i * 16)
    for i in range(1, coarse):
        _angle(i * fine, n, ang, b + i * 16)
    return t


def _put(to: int, value: float, real: int):
    if real == 8:
        __storef(to, value)
    else:
        __call("pk_f_round", 1, 0, value, to)


def _turn(t: int, i: int, re: int, im: int, real: int):
    """Writes the cosine and the sine of i n-ths of a turn to `re` and `im`."""
    n, shift = __load64(t), __load64(t + 8)
    below = 2 * i <= n
    if not below:
        i = n - i
    a = __load64(t + 16) + (i & ((1 << shift) - 1)) * 16
    b = __load64(t + 24) + (i >> shift) * 16
    ar, ai, br, bi = __loadf(a), __loadf(a + 8), __loadf(b), __loadf(b + 8)
    s = __dd("fma", ar, bi, ai * br)
    _put(re, __dd("pk_f_less", ar, br, ai * bi), real)
    _put(im, s if below else -s, real)


def _largest_factor(n: int) -> int:
    largest = 1
    while n & 1 == 0:
        largest = 2
        n >>= 1
    x = 3
    while x * x <= n:
        while n % x == 0:
            largest = x
            n //= x
        x += 2
    return n if n > 1 else largest


def _cost(n: int) -> float:
    """What a transform of n numbers costs, roughly."""
    whole, cost = float(n), 0.0
    while n & 1 == 0:
        cost += 2.0
        n >>= 1
    x = 3
    while x * x <= n:
        while n % x == 0:
            cost += float(x) if x <= 5 else 1.1 * float(x)
            n //= x
        x += 2
    if n > 1:
        cost += float(n) if n <= 5 else 1.1 * float(n)
    return cost * whole


def _good(n: int) -> int:
    """The smallest number from n on whose only factors are 2, 3, 5, 7 and 11."""
    if n <= 12:
        return n
    best = 2 * n
    f11 = 1
    while f11 < best:
        f7 = f11
        while f7 < best:
            x5 = f7
            while x5 < best:
                x = x5
                while x < n:
                    x *= 2
                while True:
                    if x < n:
                        x *= 3
                    elif x > n:
                        if x < best:
                            best = x
                        if x & 1:
                            break
                        x >>= 1
                    else:
                        return n
                x5 *= 5
            f7 *= 7
        f11 *= 11
    return best


def _factors(p: int, n: int, most: int):
    """Writes the factors of n into a plan, in the order of the passes: the largest power of 2 that has a pass
    (`most`: 8, or 4 for real numbers), smaller ones, a single 2 in front, then the odd ones."""
    count = 0
    length = n
    while most == 8 and length & 7 == 0:
        __store64(p + P_FACTORS + count * 40, 8)
        count += 1
        length >>= 3
    while length & 3 == 0:
        __store64(p + P_FACTORS + count * 40, 4)
        count += 1
        length >>= 2
    if length & 1 == 0:
        length >>= 1
        __store64(p + P_FACTORS + count * 40, 2)
        first = __load64(p + P_FACTORS)
        __store64(p + P_FACTORS, 2)
        __store64(p + P_FACTORS + count * 40, first)
        count += 1
    x = 3
    while x * x <= length:
        while length % x == 0:
            __store64(p + P_FACTORS + count * 40, x)
            count += 1
            length //= x
        x += 2
    if length > 1:
        __store64(p + P_FACTORS + count * 40, length)
        count += 1
    __store64(p + P_COUNT, count)


def _by_factors(n: int, real: int) -> int:
    """The plan for a complex transform by its factors."""
    p = __c("calloc", 1, P_FACTORS + 64 * 40)
    __store64(p + P_N, n)
    __store64(p + P_REAL, real)
    if n == 1:
        return p
    _factors(p, n, 8)
    turns = _turns(n)
    number = real * 2
    l1 = 1
    for k in range(__load64(p + P_COUNT)):
        f = p + P_FACTORS + k * 40
        radix = __load64(f)
        ido = n // (l1 * radix)
        __store64(f + 8, ido)
        __store64(f + 16, l1)
        if radix > 11:
            __store64(p + P_GENERIC, 1)
            table = __c("malloc", (radix - 1) * ido * number)
            for j in range(1, radix):
                for i in range(1, ido):
                    at = table + ((j - 1) * (ido - 1) + i - 1) * number
                    _turn(turns, j * l1 * i, at, at + real, real)
            own = __c("malloc", radix * 16 + 32)
            for j in range(radix):
                _turn(turns, j * l1 * ido, own + j * 16, own + j * 16 + 8, real)
            __store64(f + 32, own)
        else:
            table = __c("malloc", (radix - 1) * (ido + 1) * number)
            at = table
            i = ido & 1
            while ido > 1 and i < ido:
                for j in range(1, radix):
                    for lane in range(2):
                        _turn(turns, j * l1 * (i + lane), at + lane * real, at + number + lane * real, real)
                    at += 2 * number
                i += 2
        __store64(f + 24, table)
        l1 *= radix
    __c("free", turns)
    return p


def _by_real_factors(n: int, real: int) -> int:
    """The plan for a real transform by its factors."""
    p = __c("calloc", 1, P_FACTORS + 64 * 40)
    __store64(p + P_N, n)
    __store64(p + P_REAL, real)
    if n == 1:
        return p
    _factors(p, n, 4)
    turns = _turns(n)
    number = real * 2
    l1 = 1
    for k in range(__load64(p + P_COUNT)):
        f = p + P_FACTORS + k * 40
        radix = __load64(f)
        ido = n // (l1 * radix)
        __store64(f + 8, ido)
        __store64(f + 16, l1)
        most = (ido - 1) // 2               # complex numbers in a run
        table = __c("calloc", radix * (most + 2), number)
        if radix > 5:
            __store64(p + P_GENERIC, 1)
            for j in range(1, radix):
                for i in range(1, most + 1):
                    at = table + ((j - 1) * most + i - 1) * number
                    _turn(turns, j * l1 * i, at, at + real, real)
            own = __c("malloc", radix * 16 + 64)
            for j in range(radix):
                _turn(turns, j * (n // radix), own + j * 16, own + j * 16 + 8, real)
            __store64(f + 32, own)
        else:
            at = table
            i = 1
            while i <= most:
                for j in range(1, radix):
                    for lane in range(2):           # an odd one at the end is there twice
                        _turn(turns, j * l1 * (i + lane if i < most else i), at + lane * real, at + number + lane * real, real)
                    at += 2 * number
                i += 2
        __store64(f + 24, table)
        l1 *= radix
    __c("free", turns)
    return p


def _by_chirp(n: int, real: int) -> int:
    """The plan for a transform as a convolution (Bluestein's way), done by transforms of a longer, easier length."""
    p = __c("calloc", 1, P_FACTORS)
    long = _good(2 * n - 1)
    number = real * 2
    sub = _by_factors(long, real)
    __store64(sub + P_WORK, __c("malloc", long * number + 64))
    chirp, spectrum = __c("malloc", n * number), __c("malloc", long * number)
    __store64(p + P_N, n)
    __store64(p + P_REAL, real)
    __store64(p + P_WAY, 1)
    __store64(p + P_SUB, sub)
    __store64(p + P_LONG, long)
    __store64(p + P_CHIRP, chirp)
    __store64(p + P_SPECTRUM, spectrum)
    turns = _turns(2 * n)
    _put(chirp, 1.0, real)
    _put(chirp + real, 0.0, real)
    at = 0
    for m in range(1, n):
        at += 2 * m - 1
        if at >= 2 * n:
            at -= 2 * n
        _turn(turns, at, chirp + m * number, chirp + m * number + real, real)
    __c("free", turns)
    one = __c("malloc", 8)
    _put(one, 1.0 / float(long), real)
    padded = __c("calloc", long, number)
    if real == 8:
        __c("pk_f_scale_f64", padded, chirp, n * 2, one)
    else:
        __c("pk_f_scale_f32", padded, chirp, n * 2, one)
    for m in range(1, n):
        __c("memcpy", padded + (long - m) * number, padded + m * number, number)
    _passes(sub, padded, spectrum, __load64(sub + P_WORK), 1)
    for m in range(long // 2 + 1, long):        # the second half is the first one backwards, also in how it is rounded
        __c("memcpy", spectrum + m * number, spectrum + (long - m) * number, number)
    __c("free", padded)
    __c("free", one)
    return p


def plan(n: int, real: int, half: int) -> int:
    """The plan for transforms of n numbers whose parts have `real` bytes; `half`: of real numbers."""
    largest = 0 if n < 50 else _largest_factor(n)
    if largest * largest <= n or 2.0 * _cost(_good(2 * n - 1)) * 1.5 >= (0.5 if half else 1.0) * _cost(n):
        p = _by_real_factors(n, real) if half else _by_factors(n, real)
    else:
        p = _by_chirp(n, real)
    __store64(p + P_WORK, __c("malloc", _work_size(p)))
    return p


def _work_size(p: int) -> int:
    """The bytes of a plan's own memory: for the passes (or the two longer transforms), an input and an answer."""
    n, real = __load64(p), __load64(p + P_REAL)
    return (2 * __load64(p + P_LONG) + 3 * n + 8) * 2 * real


def forget(p: int) -> int:
    """Gives back the memory of a plan."""
    if __load64(p + P_WAY):
        forget(__load64(p + P_SUB))
        __c("free", __load64(p + P_CHIRP))
        __c("free", __load64(p + P_SPECTRUM))
    else:
        for k in range(__load64(p + P_COUNT)):
            __c("free", __load64(p + P_FACTORS + k * 40 + 24))
            __c("free", __load64(p + P_FACTORS + k * 40 + 32))
    __c("free", __load64(p + P_WORK))
    __c("free", p)
    return 0


# ---- numpy.fft: complex transforms ---------------------------------------------------------

def _any_radix(x: int, z: int, f: int, real: int, forward: int):
    """The pass for a factor without one of its own. The answer is left in `x`, and `z` is written over."""
    radix, ido, l1, table, own = __load64(f), __load64(f + 8), __load64(f + 16), __load64(f + 24), __load64(f + 32)
    number, wide = real * 2, real == 8
    run, rows = ido * number, ido * l1
    row, half = rows * number, (radix + 1) // 2
    if wide:
        __c("pk_f_runs_f64", z, x, ido, l1, radix * run)
    else:
        __c("pk_f_runs_f32", z, x, ido, l1, radix * run)
    for j in range(1, half):
        back = radix - j
        if wide:
            __c("pk_f_split_f64", z + j * row, z + back * row, x + j * run, x + back * run, ido, l1, radix * run)
        else:
            __c("pk_f_split_f32", z + j * row, z + back * row, x + j * run, x + back * run, ido, l1, radix * run)
    __c("memcpy", x, z, row)
    for j in range(1, half):
        if wide:
            __c("pk_f_sum_f64", x, z + j * row, 2 * rows)
        else:
            __c("pk_f_sum_f32", x, z + j * row, 2 * rows)
    weights = own + radix * 16         # room for two cosines and two sines
    for n in range(1, half):
        back = radix - n
        _weights(own, n, weights, forward, real)
        _weights(own, 2 * n, weights + 16, forward, real)
        if wide:
            __c("pk_f_lead_f64", x + n * row, z, z + row, 2 * rows, weights, weights + 16, z + 2 * row)
            __c("pk_f_turned_lead_f64", x + back * row, z + (radix - 1) * row, z + (radix - 2) * row, rows, weights + 8, weights + 24)
        else:
            __c("pk_f_lead_f32", x + n * row, z, z + row, 2 * rows, weights, weights + 16, z + 2 * row)
            __c("pk_f_turned_lead_f32", x + back * row, z + (radix - 1) * row, z + (radix - 2) * row, rows, weights + 8, weights + 24)
        turn = 2 * n
        j = 3
        while j < half:
            turn += n
            if turn > radix:
                turn -= radix
            _weights(own, turn, weights, forward, real)
            if j < half - 1:
                turn += n
                if turn > radix:
                    turn -= radix
                _weights(own, turn, weights + 16, forward, real)
                a, b = z + j * row, z + (radix - j) * row
                if wide:
                    __c("pk_f_more_f64", x + n * row, a, a + row, 2 * rows, weights, weights + 16)
                    __c("pk_f_turned_more_f64", x + back * row, b, b - row, rows, weights + 8, weights + 24)
                else:
                    __c("pk_f_more_f32", x + n * row, a, a + row, 2 * rows, weights, weights + 16)
                    __c("pk_f_turned_more_f32", x + back * row, b, b - row, rows, weights + 8, weights + 24)
                j += 2
            else:
                if wide:
                    __c("pk_f_last_f64", x + n * row, z + j * row, 0, 2 * rows, weights, weights)
                    __c("pk_f_turned_last_f64", x + back * row, z + (radix - j) * row, 0, rows, weights + 8, weights + 8)
                else:
                    __c("pk_f_last_f32", x + n * row, z + j * row, 0, 2 * rows, weights, weights)
                    __c("pk_f_turned_last_f32", x + back * row, z + (radix - j) * row, 0, rows, weights + 8, weights + 8)
                j += 1
    for j in range(1, half):
        back = radix - j
        a, b = x + j * row, x + back * row
        wa, wb = table + (j - 1) * (ido - 1) * number, table + (back - 1) * (ido - 1) * number
        if wide and forward:
            __c("pk_f_join_f64_1", a, b, wa, wb, ido, l1)
        elif wide:
            __c("pk_f_join_f64_0", a, b, wa, wb, ido, l1)
        elif forward:
            __c("pk_f_join_f32_1", a, b, wa, wb, ido, l1)
        else:
            __c("pk_f_join_f32_0", a, b, wa, wb, ido, l1)


def _weights(own: int, turn: int, to: int, forward: int, real: int):
    """A cosine and a sine of the table of a pass, the sine negative for the forward transform, put at `to` and `to` + 8."""
    at = own + turn * 16
    if real == 8:
        c, s = __loadf(at), __loadf(at + 8)
    else:
        c, s = __cd("pk_f_single", at), __cd("pk_f_single", at + 8)
    _put(to, c, real)
    _put(to + 8, -s if forward else s, real)


def _slot(radix: int) -> int:
    """Which group of four passes in _fftcore.s is for this factor."""
    return radix - 2 if radix < 6 else 4 if radix == 7 else 5 if radix == 8 else 6


def _passes(p: int, x: int, z: int, w: int, forward: int):
    """Transforms the numbers at `x` into `z`. `w` is room for as many. `x` may be `z` or `w`, and is kept otherwise."""
    n, real, count = __load64(p), __load64(p + P_REAL), __load64(p + P_COUNT)
    if n == 1:
        if x != z:
            __c("memcpy", z, x, 2 * real)
        return
    kind = (0 if real == 8 else 2) + (1 if forward else 0)
    left = count
    if __load64(p + P_GENERIC):         # such a pass leaves its answer where it was given the numbers
        for k in range(count):
            if __load64(p + P_FACTORS + k * 40) > 11:
                left -= 1
        start = z if left & 1 == 0 else w
        if x != start:
            __c("memcpy", start, x, n * 2 * real)
        x = start
    elif x == (z if left & 1 else w):
        other = w if x == z else z
        __c("memcpy", other, x, n * 2 * real)
        x = other
    for k in range(count):
        f = p + P_FACTORS + k * 40
        radix = __load64(f)
        if radix > 11:
            _any_radix(x, w if x == z else z, f, real, forward)
        else:
            left -= 1
            to = z if left & 1 == 0 else w
            __c("pk_f_pass", __load64(f + 8), __load64(f + 16), x, to, __load64(f + 24), _slot(radix) * 4 + kind)
            x = to


def _multiply(z: int, x: int, w: int, n: int, real: int, forward: int):
    """z = x times the twiddle factors w."""
    if real == 8:
        if forward:
            __c("pk_f_mul_f64_1", z, x, w, n)
        else:
            __c("pk_f_mul_f64_0", z, x, w, n)
    elif forward:
        __c("pk_f_mul_f32_1", z, x, w, n)
    else:
        __c("pk_f_mul_f32_0", z, x, w, n)


def _transform(p: int, x: int, z: int, w: int, forward: int):
    """One complex transform of the numbers at `x` into `z`; w: the plan's own memory."""
    if not __load64(p + P_WAY):
        _passes(p, x, z, w, forward)
        return
    n, real, long, sub = __load64(p), __load64(p + P_REAL), __load64(p + P_LONG), __load64(p + P_SUB)
    number = 2 * real
    a, b = w, w + long * number
    _multiply(a, x, __load64(p + P_CHIRP), n, real, forward)
    zero = __c("malloc", 8)
    _put(zero, 0.0, real)
    if real == 8:
        __c("pk_f_scale_f64", a + n * number, a, 2, zero)           # nan when the first number is not finite
    else:
        __c("pk_f_scale_f32", a + n * number, a, 2, zero)
    __c("free", zero)
    for m in range(n + 1, long):
        __c("memcpy", a + m * number, a + n * number, number)
    _passes(sub, a, b, __load64(sub + P_WORK), 1)
    _multiply(b, b, __load64(p + P_SPECTRUM), long, real, 0 if forward else 1)
    _passes(sub, b, a, __load64(sub + P_WORK), 0)
    _multiply(z, a, __load64(p + P_CHIRP), n, real, forward)


def complex_to_complex(p: int, x: int, step: int, have: int, z: int, out_step: int, count: int, x_next: int, z_next: int,
                       factor: int, scaled: int, forward: int) -> int:
    """`count` transforms. Of each, `have` numbers are at x, `step` bytes apart (fewer than n: zeros follow), and the
    answer goes to z, `out_step` bytes apart, times the number at `factor` where `scaled`."""
    n, real, w = __load64(p), __load64(p + P_REAL), __load64(p + P_WORK)
    number = 2 * real
    room = w + (__load64(p + P_LONG) * 2 if __load64(p + P_WAY) else n) * number
    for i in range(count):
        to = z if out_step == number else room
        source = x
        if step != number or have < n or x != z:
            if step != number or have < n or (x < z + n * number and z < x + n * number):
                _collect(to, x, step, have if have < n else n, number)
                if have < n:
                    __c("bzero", to + have * number, (n - have) * number)
                source = to
        _transform(p, source, to, w, forward)
        if scaled:
            if real == 8:
                __c("pk_f_scale_f64", to, to, n * 2, factor)
            else:
                __c("pk_f_scale_f32", to, to, n * 2, factor)
        if to != z:
            _spread(z, out_step, to, n, number)
        x += x_next
        z += z_next
    return 0


def _collect(to: int, x: int, step: int, n: int, size: int):
    """Copies n numbers of `size` bytes, `step` bytes apart at x, to `to` without gaps."""
    if step == size:
        __c("memmove", to, x, n * size)
    elif size == 4:
        for i in range(n):
            __store32(to + i * 4, __load32(x + i * step))
    else:
        __c("pk_f_gather", to, x, 1, n, 0, step, size)


def _spread(to: int, step: int, x: int, n: int, size: int):
    """Copies n numbers without gaps at x to `to`, `step` bytes apart."""
    if size == 4:
        for i in range(n):
            __store32(to + i * step, __load32(x + i * 4))
    else:
        __c("pk_f_scatter", x, to, 1, n, 0, step, size)


# ---- numpy.fft: real transforms --------------------------------------------------------------
# Inside, the transform of n real numbers is n numbers too: the first result, the real and the
# imaginary parts of the next ones, and for an even n the real part of the last.

def _real_rows(to: int, source: int, row: int, reals: int, f: int, real: int, over: int):
    """The sums of a pass for any factor: each row of `to` from all rows of `source` and the cosines and sines of `f`."""
    radix, own = __load64(f), __load64(f + 32)
    half = (radix + 1) // 2
    c = own + radix * 16                    # room for the cosines and the sines of up to four turns
    wide = real == 8
    for n in range(1, half):
        back = radix - n
        _pair(own, n, c, real)
        _pair(own, 2 * n, c + 16, real)
        if wide:
            __c("pk_f_lead_f64", to + n * row, source, source + row, reals, c, c + 16, source + 2 * row)
            __c("pk_f_two_f64", to + back * row, source + (radix - 1) * row, source + (radix - 2) * row, reals, c + 8, c + 24)
        else:
            __c("pk_f_lead_f32", to + n * row, source, source + row, reals, c, c + 16, source + 2 * row)
            __c("pk_f_two_f32", to + back * row, source + (radix - 1) * row, source + (radix - 2) * row, reals, c + 8, c + 24)
        turn = 2 * n
        j = 3
        while j < half:
            many = 4 if j < half - 3 else 2 if j < half - 1 else 1
            for k in range(many):
                turn += n
                if turn >= radix:
                    turn -= radix
                _pair(own, turn, c + k * 16, real)
            a, b = source + j * row, source + (radix - j) * row
            if wide and many == 4:
                __c("pk_f_four_f64", to + n * row, a, row, reals, c)
                __c("pk_f_four_f64", to + back * row, b, -row, reals, c + 8)
            elif wide and many == 2:
                __c("pk_f_more_f64", to + n * row, a, a + row, reals, c, c + 16)
                __c("pk_f_more_f64", to + back * row, b, b - row, reals, c + 8, c + 24)
            elif wide:
                __c("pk_f_last_f64", to + n * row, a, 0, reals, c, c)
                __c("pk_f_last_f64", to + back * row, b, 0, reals, c + 8, c + 8)
            elif many == 4:
                __c("pk_f_four_f32", to + n * row, a, row, reals, c)
                __c("pk_f_four_f32", to + back * row, b, -row, reals, c + 8)
            elif many == 2:
                __c("pk_f_more_f32", to + n * row, a, a + row, reals, c, c + 16)
                __c("pk_f_more_f32", to + back * row, b, b - row, reals, c + 8, c + 24)
            else:
                __c("pk_f_last_f32", to + n * row, a, 0, reals, c, c)
                __c("pk_f_last_f32", to + back * row, b, 0, reals, c + 8, c + 8)
            j += many
    if over != source:
        __c("memcpy", over, source, row)
    for j in range(1, half):
        if wide:
            __c("pk_f_sum_f64", over, source + j * row, reals)
        else:
            __c("pk_f_sum_f32", over, source + j * row, reals)


def _pair(own: int, turn: int, to: int, real: int):
    """Copies a cosine and a sine."""
    if real == 8:
        __store64(to, __load64(own + turn * 16))
    else:
        __store32(to, __load32(own + turn * 16))
    __store64(to + 8, __load64(own + turn * 16 + 8))


def _any_radix_real(x: int, z: int, f: int, real: int):
    """The forward pass for a factor without one of its own. The answer is left in `x`, and `z` is written over."""
    radix, ido, l1, table = __load64(f), __load64(f + 8), __load64(f + 16), __load64(f + 24)
    run, wide, half = ido * real, real == 8, (radix + 1) // 2
    row, block, most = run * l1, run * radix, (ido - 1) // 2 * 2 * real
    for j in range(1, half):
        back = radix - j
        wa, wb = table + (j - 1) * most, table + (back - 1) * most
        if wide:
            __c("pk_f_fold_f64", x + j * row, x + back * row, wa, wb, ido, l1)
        else:
            __c("pk_f_fold_f32", x + j * row, x + back * row, wa, wb, ido, l1)
    _real_rows(z, x, row, ido * l1, f, real, z)
    if wide:
        __c("pk_f_put_runs_f64", x, z, run, l1, block)
    else:
        __c("pk_f_put_runs_f32", x, z, run, l1, block)
    for j in range(1, half):
        up, down, a, b = x + 2 * j * run, x + (2 * j - 1) * run, z + j * row, z + (radix - j) * row
        if wide:
            __c("pk_f_unfold_f64", up, down, a, b, ido, l1, block)
        else:
            __c("pk_f_unfold_f32", up, down, a, b, ido, l1, block)


def _any_radix_back(x: int, z: int, f: int, real: int):
    """The backward pass for such a factor. The answer is in `z`; `x` is written over."""
    radix, ido, l1, table = __load64(f), __load64(f + 8), __load64(f + 16), __load64(f + 24)
    run, wide, half = ido * real, real == 8, (radix + 1) // 2
    row, block, most = run * l1, run * radix, (ido - 1) // 2 * 2 * real
    if wide:
        __c("pk_f_get_runs_f64", z, x, run, l1, block)
    else:
        __c("pk_f_get_runs_f32", z, x, run, l1, block)
    for j in range(1, half):
        up, down, a, b = x + 2 * j * run, x + (2 * j - 1) * run, z + j * row, z + (radix - j) * row
        if wide:
            __c("pk_f_part_f64", a, b, up, down, ido, l1, block)
        else:
            __c("pk_f_part_f32", a, b, up, down, ido, l1, block)
    _real_rows(x, z, row, ido * l1, f, real, z)
    for j in range(1, half):
        back = radix - j
        wa, wb = table + (j - 1) * most, table + (back - 1) * most
        if wide:
            __c("pk_f_open_f64", z + j * row, z + back * row, x + j * row, x + back * row, wa, wb, ido, l1)
        else:
            __c("pk_f_open_f32", z + j * row, z + back * row, x + j * row, x + back * row, wa, wb, ido, l1)


def _real_passes(p: int, x: int, z: int, w: int, forward: int):
    """Transforms the n real numbers at `x` (or back, what stands for them) into `z`. `w` is room for as many.
    `x` may be `w` but not `z`; it is kept, unless it is `w`."""
    n, real, count = __load64(p), __load64(p + P_REAL), __load64(p + P_COUNT)
    size = n * real
    if n == 1:
        __c("memcpy", z, x, size)
        return
    left = count                        # passes to come whose answer is somewhere else than what they were given
    if __load64(p + P_GENERIC):         # a pass for any factor writes over what it is given
        if forward:
            for k in range(count):
                if __load64(p + P_FACTORS + k * 40) > 5:
                    left -= 1
        start = z if left & 1 == 0 else w
        if x != start:
            __c("memcpy", start, x, size)
        x = start
    elif x == w and left & 1 == 0:
        __c("memcpy", z, x, size)
        x = z
    kind = (0 if real == 8 else 2) + (1 if forward else 0)
    for i in range(count):
        f = p + P_FACTORS + (count - 1 - i if forward else i) * 40
        radix = __load64(f)
        if radix > 5 and forward:
            _any_radix_real(x, w if x == z else z, f, real)
        else:
            left -= 1
            to = z if left & 1 == 0 else w
            if radix > 5:
                _any_radix_back(x, to, f, real)
            else:
                __c("pk_f_real_pass", __load64(f + 8), __load64(f + 16), x, to, __load64(f + 24), (radix - 2) * 4 + kind)
            x = to


def _copy(to: int, source: int, real: int):
    if real == 8:
        __store64(to, __load64(source))
    else:
        __store32(to, __load32(source))


def _zero_like(to: int, x: int, real: int):
    """Writes 0 times the number at x: nan when that is not finite."""
    if real == 8:
        __storef(to, 0.0 * __loadf(x))
    else:
        _put(to, 0.0 * __cd("pk_f_single", x), 4)


def _real_transform(p: int, x: int, z: int, w: int, forward: int):
    """One transform of n real numbers into what stands for their transform, or back. Not in place."""
    if not __load64(p + P_WAY):
        _real_passes(p, x, z, w, forward)
        return
    n, real, long = __load64(p), __load64(p + P_REAL), __load64(p + P_LONG)
    number = 2 * real
    t = w + 2 * long * number               # by a complex transform, in the plan's third piece of memory
    if forward:
        _zero_like(t + real, x, real)
        for m in range(n):
            _copy(t + m * number, x + m * real, real)
            _copy(t + m * number + real, t + real, real)
    else:
        _copy(t, x, real)
        _zero_like(t + real, x, real)
        __c("memcpy", t + number, x + real, (n - 1) * real)
        if n & 1 == 0:
            _copy(t + n // 2 * number + real, t + real, real)
        m = 1
        while 2 * m < n:
            to, source = t + (n - m) * number, t + m * number
            _copy(to, source, real)
            if real == 8:
                __storef(to + 8, -__loadf(source + 8))
            else:
                _put(to + 4, -__cd("pk_f_single", source + 4), 4)
            m += 1
    _transform(p, t, t, w, forward)
    if forward:
        _copy(z, t, real)
        __c("memcpy", z + real, t + number, (n - 1) * real)
    else:
        for m in range(n):
            _copy(z + m * real, t + m * number, real)


def _scale(x: int, n: int, factor: int, real: int):
    if real == 8:
        __c("pk_f_scale_f64", x, x, n, factor)
    else:
        __c("pk_f_scale_f32", x, x, n, factor)


def real_to_complex(p: int, x: int, step: int, have: int, z: int, out_step: int, count: int, x_next: int, z_next: int,
                    factor: int, scaled: int) -> int:
    """`count` transforms of n real numbers to n // 2 + 1 complex ones; the arguments are those of complex_to_complex."""
    n, real = __load64(p), __load64(p + P_REAL)
    number, half = 2 * real, n // 2 + 1
    w = __load64(p + P_WORK)
    spare = w + _work_size(p) - (n + 2) * real           # at its end: room for an answer, or for the input
    also = spare - (n + 2) * real
    for i in range(count):
        to = z if out_step == number else spare
        source = x
        if step != real or have < n or (x < to + half * number and to < x + n * real):
            _collect(also, x, step, have if have < n else n, real)
            if have < n:
                __c("bzero", also + have * real, (n - have) * real)
            source = also
        _real_transform(p, source, to + real, w, 1)     # one place on: the imaginary part of the first is not in it
        if scaled:
            _scale(to + real, n, factor, real)
        _copy(to, to + real, real)
        _put(to + real, 0.0, real)
        if n & 1 == 0:
            _put(to + (n + 1) * real, 0.0, real)
        if to != z:
            _spread(z, out_step, to, half, number)
        x += x_next
        z += z_next
    return 0


def complex_to_real(p: int, x: int, step: int, have: int, z: int, out_step: int, count: int, x_next: int, z_next: int,
                    factor: int, scaled: int) -> int:
    """`count` transforms back to n real numbers, from the first n // 2 + 1 complex ones of each."""
    n, real = __load64(p), __load64(p + P_REAL)
    number = 2 * real
    w = __load64(p + P_WORK)
    spare = w + _work_size(p) - (n + 2) * real
    also = spare - (n + 2) * real
    for i in range(count):
        to = z if out_step == real else spare
        _copy(also, x, real)
        most = (n - 1) // 2
        given = have - 1 if have - 1 < most else most
        if given > 0:
            _collect(also + real, x + step, step, given, number)
        else:
            given = 0
        __c("bzero", also + real + given * number, (most - given) * number)
        if n & 1 == 0:
            if n // 2 < have:
                _copy(also + (n - 1) * real, x + n // 2 * step, real)
            else:
                _put(also + (n - 1) * real, 0.0, real)
        _real_transform(p, also, to, w, 0)
        if scaled:
            _scale(to, n, factor, real)
        if to != z:
            _spread(z, out_step, to, n, real)
        x += x_next
        z += z_next
    return 0


# ---- functions CPython calls directly, with no conversion in between ----------------------------
# An array is one of _front.py's; where it keeps the address of its first number is checked by `natives`.

ARRAY_DATA, ARRAY_DIMS, ARRAY_STEPS = 32, 48, 168


def _int(args: int, k: int) -> int:
    return __c("PyLong_AsSsize_t", __load64(args + k * 8))


def b_address(self: int, args: int, nargs: int) -> int:
    """address(array): where its first number is."""
    return __c("PyLong_FromSsize_t", __load64(__load64(args) + ARRAY_DATA))


def b_aim(self: int, args: int, nargs: int) -> int:
    """aim(call, turned, array...): copy number i of a call to LAPACK is from or to array i, a matrix or a stack of them.
    LAPACK's lines are its columns where bit i of `turned` is set, else its rows."""
    m, turned = _int(args, 0) + MOVES, _int(args, 1)
    for i in range(nargs - 2):
        a = __load64(args + 16 + i * 8)
        dims = __load64(a + ARRAY_DIMS)
        last, before = __load64(a + ARRAY_STEPS + (dims - 1) * 8), __load64(a + ARRAY_STEPS + (dims - 2) * 8)
        __store64(m + 32, __load64(a + ARRAY_DATA))
        __store64(m + 40, last if turned >> i & 1 else before)
        __store64(m + 48, before if turned >> i & 1 else last)
        __store64(m + 56, __load64(a + ARRAY_STEPS) if dims > 2 else 0)
        m += 64
    return __c("PyLong_FromSsize_t", 0)


def b_call(self: int, args: int, nargs: int) -> int:
    """call(which, ...): one of the functions above, with whole numbers."""
    which, a, b, c = _int(args, 0), _int(args, 1), _int(args, 2), _int(args, 3)
    d = _int(args, 4) if nargs > 4 else 0
    e = _int(args, 5) if nargs > 5 else 0
    f = _int(args, 6) if nargs > 6 else 0
    g = _int(args, 7) if nargs > 7 else 0
    out = 0
    if which == 0:
        out = stack(a, b, c)
    elif which == 1:
        determinants(a, b, c, d, e, f, g)
    elif which == 2:
        complex_determinants(a, b, c, d, e, f, g)
    elif which == 3:
        gemm(a, b, c, d, e, f, g, _int(args, 8), _int(args, 9), _int(args, 10), _int(args, 11), _int(args, 12), _int(args, 13))
    elif which == 4:
        dots(a, b, c, d, e, f, g, _int(args, 8), _int(args, 9))
    elif which == 5:
        one_by_one(a, b, c, d, e, f, g, _int(args, 8), _int(args, 9), _int(args, 10), _int(args, 11), _int(args, 12))
    elif which == 6:
        gemv(a, b, c, d, e, f, g, _int(args, 8), _int(args, 9), _int(args, 10), _int(args, 11), _int(args, 12), _int(args, 13))
    elif which == 7:
        axpy(a, b, c, d, e, f)
    elif which == 8:
        length(a, b, c, d, e)
    elif which == 9:
        clear_triangle(a, b, c, d, e, f)
    elif which == 10:
        eigenvalues(a, b, c, d)
    else:
        eigenvectors(a, b, c, d, e)
    return __c("PyLong_FromSsize_t", out)


def b_simple(self: int, args: int, nargs: int) -> int:
    """simple(plan, x, z, way, factor): one transform between arrays in order in memory. way: 0 forward, 1 backward,
    2 of real numbers, 3 back to real numbers."""
    p, way = _int(args, 0), _int(args, 3)
    x, z = __load64(__load64(args + 8) + ARRAY_DATA), __load64(__load64(args + 16) + ARRAY_DATA)
    factor = __call("PyFloat_AsDouble", 0, 1, __load64(args + 32))
    n = __load64(p)
    at = p + P_FACTOR
    __storef(at, factor)
    scaled = 1 if factor != 1.0 else 0
    if way == 2:
        real_to_complex(p, x, 8, n, z, 16, 1, 0, 0, at, scaled)
    elif way == 3:
        complex_to_real(p, x, 16, n // 2 + 1, z, 8, 1, 0, 0, at, scaled)
    else:
        complex_to_complex(p, x, 16, n, z, 16, 1, 0, 0, at, scaled, 1 - way)
    none = __extern("_Py_NoneStruct")
    __c("Py_IncRef", none)
    return none


def _builtin(t: int, at: int, name: int, fn: int):
    ml = __c("calloc", 1, 32)
    __store64(ml, name)
    __store64(ml + 8, fn)
    __store32(ml + 16, 128)             # METH_FASTCALL
    __c("PyTuple_SetItem", t, at, __c("PyCFunction_NewEx", ml, 0, 0))


def natives(array: int, data: int) -> int:
    """For Python: the four functions above, as a tuple. `data` is where the numbers of `array` are known to be."""
    if __load64(array + ARRAY_DATA) != data:
        raise RuntimeError("the arrays of _front.py are not laid out as _fftcore.py has it")
    t = __c("PyTuple_New", 4)
    _builtin(t, 0, __cstr("address"), __fn("b_address"))
    _builtin(t, 1, __cstr("aim"), __fn("b_aim"))
    _builtin(t, 2, __cstr("call"), __fn("b_call"))
    _builtin(t, 3, __cstr("simple"), __fn("b_simple"))
    return t
