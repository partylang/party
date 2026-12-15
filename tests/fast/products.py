"""Matrix products written as loops over flat lists: with `party --fast` each
nest marked FAST below becomes one call to cblas_dgemm, and every other one
runs as written. Sums are then taken in another order, so what is printed is
rounded: it must still be what Python prints."""


def fill(n, seed):
    out = [0.0] * n
    for i in range(n):
        seed = (seed * 1103515245 + 12345) % 2147483648
        out[i] = seed / 2147483648.0 - 0.5
    return out


def show(name, xs):
    total = 0.0
    square = 0.0
    for x in xs:
        total += x
        square += x * x
    print(name, round(total, 7), round(square, 7), round(xs[0], 9), round(xs[len(xs) - 1], 9))


def matmul(c, a, b, n, m, k):
    """c (n by m) = a (n by k) times b (k by m). FAST"""
    for i in range(n):
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += a[i * k + t] * b[t * m + j]
            c[i * m + j] = s


def matmul_add(c, a, b, n, m, k):
    """The loops in another order, adding into c. FAST"""
    for i in range(n):
        for t in range(k):
            for j in range(m):
                c[i * m + j] += a[i * k + t] * b[t * m + j]


def linear(p, w, a, x, y, rows, n_in, n_out):
    """Rows of x times the transpose of a weight matrix inside p, through names for the offsets. FAST"""
    for r in range(rows):
        xr = x + r * n_in
        yr = y + r * n_out
        for j in range(n_out):
            wj = w + j * n_in
            s = 0.0
            for i in range(n_in):
                s += p[wj + i] * a[xr + i]
            a[yr + j] = s


def linear_back(p, g, w, a, da, x, y, rows, n_in, n_out):
    """Two products in one nest. FAST (twice)"""
    for r in range(rows):
        xr = x + r * n_in
        yr = y + r * n_out
        for j in range(n_out):
            d = da[yr + j]
            wj = w + j * n_in
            for i in range(n_in):
                g[wj + i] += d * a[xr + i]
                da[xr + i] += d * p[wj + i]


def matvec(y, m, x, rows, cols):
    """A matrix times a vector. FAST"""
    for i in range(rows):
        s = 0.0
        for j in range(cols):
            s += m[i * cols + j] * x[j]
        y[i] = s


def vecmat_add(y, m, x, rows, cols):
    """A vector times a matrix, added to y. FAST"""
    for i in range(rows):
        for j in range(cols):
            y[j] += x[i] * m[i * cols + j]


def outer_add(m, x, y, rows, cols):
    """Every x times every y, added to a matrix. FAST"""
    for i in range(rows):
        for j in range(cols):
            m[i * cols + j] += x[i] * y[j]


def wide_rows(c, a, b, n, m, k, pitch):
    """c's rows are `pitch` apart, more than their length. FAST"""
    for i in range(n):
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += a[i * k + t] * b[t * m + j]
            c[i * pitch + j] = s


def scaled(c, a, n, m, by):
    """Not a product of two lists: left as it is."""
    for i in range(n):
        for j in range(m):
            c[i * m + j] += by * a[i * m + j]


def triangle(c, a, b, n):
    """The inner loop's length depends on the outer one: left as it is."""
    for i in range(n):
        for j in range(i + 1):
            c[i * n + j] += a[i] * b[j]


n, m, k = 7, 5, 9
a, b = fill(n * k, 1), fill(k * m, 2)
c = [0.0] * (n * m)
matmul(c, a, b, n, m, k)
show("matmul", c)
matmul_add(c, a, b, n, m, k)
show("matmul_add", c)

rows, n_in, n_out = 6, 8, 5
p = fill(100, 3)
act = fill(200, 4)
linear(p, 20, act, 10, 100, rows, n_in, n_out)
show("linear", act)
g = [0.0] * 100
dact = fill(200, 5)
linear_back(p, g, 20, act, dact, 10, 100, rows, n_in, n_out)
show("linear_back g", g)
show("linear_back da", dact)

x, y = fill(5, 6), [0.0] * 7
matvec(y, fill(35, 7), x, 7, 5)
show("matvec", y)
y5 = fill(5, 8)
vecmat_add(y5, fill(35, 9), fill(7, 10), 7, 5)
show("vecmat_add", y5)
grid = fill(35, 11)
outer_add(grid, fill(7, 12), fill(5, 13), 7, 5)
show("outer_add", grid)
wide = [1.0] * (n * 8)
wide_rows(wide, a, b, n, m, k, 8)
show("wide_rows", wide)
scaled(c, fill(n * m, 14), n, m, 0.25)
show("scaled", c)
tri = [0.0] * 25
triangle(tri, fill(5, 15), fill(5, 16), 5)
show("triangle", tri)

# ---- where the fast way must stand aside: the loops run as written -------------------

same = fill(40, 17)
linear(p, 20, same, 0, 4, 3, 8, 5)                  # what is written overlaps what is read
show("overlapping", same)
square = fill(16, 18)
matmul(square, square, square, 4, 4, 4)             # a matrix times itself, into itself
show("in place", square)
matmul(c, a, b, 0, m, k)                            # nothing to do
matmul(c, a, b, n, 0, k)
show("empty", c)
one = [0.0]
matmul(one, [3.0], [4.0], 1, 1, 1)
print("one by one", one)
for what in range(4):
    short = [0.0] * 10
    try:
        if what == 0:
            matmul(short, a, b, n, m, k)            # c is too short: ten items are written first
        elif what == 1:
            matmul(c, None, b, n, m, k)
        elif what == 2:
            matvec(y, fill(35, 7), fill(3, 6), 7, 5)
        else:
            linear(p, 90, act, 10, 100, rows, n_in, n_out)      # runs off the end of p
    except IndexError:
        print(what, "IndexError", round(short[9], 9))
    except TypeError:
        print(what, "TypeError")
show("after the errors", c)


def leftovers(c, a, b, n, m, k):
    """What the loops leave in their own names is there after the fast way too. FAST"""
    for i in range(n):
        row = i * m
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += a[i * k + t] * b[t * m + j]
            c[row + j] = s
    return i * 1000000 + j * 10000 + t * 100 + row + round(s, 7)


def twice(c, a, b, n, m, k):
    """The same names in one nest after another. FAST (twice)"""
    for i in range(n):
        for j in range(m):
            for t in range(k):
                c[i * m + j] += a[i * k + t] * b[t * m + j]
    total = i + j + t
    for i in range(n):
        for j in range(m):
            for t in range(k):
                c[i * m + j] += a[i * k + t] * b[t * m + j]
    return total + i + j + t


c2 = [0.0] * (n * m)
print("leftovers", leftovers(c2, a, b, n, m, k))
print("twice", twice(c2, a, b, n, m, k))
show("after twice", c2)
