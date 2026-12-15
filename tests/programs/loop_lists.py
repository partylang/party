"""Lists read and written in loops: the compiler reads a list's length and its
items' address once in front of a loop that cannot change them, and must not
where the loop can, or where the list is None."""


def total(xs, n):
    s = 0
    for i in range(n):
        s += xs[i]
    return s


def axpy(out, xs, scale, n):
    for i in range(n):
        out[i] += scale * xs[i]


def backwards(xs):
    s = 0
    for i in range(1, len(xs) + 1):
        s = s * 10 + xs[-i]
    return s


def guarded(xs, n, use):
    """With `use` false the list is never touched, None or not."""
    s = 0
    for i in range(n):
        if use:
            s += xs[i]
        else:
            s += i
    return s


def grows(xs, n):
    """The loop makes the list longer: its length must be read again on every turn."""
    for i in range(n):
        xs.append(xs[i] + xs[len(xs) - 1])
    return xs


def shrinks(xs):
    s = 0
    i = 0
    while i < len(xs):
        s += xs[i]
        if xs[i] % 2 == 0:
            xs.pop()
        i += 1
    return s


def swaps(a, b, n):
    """The name moves to another list inside the loop."""
    s = 0
    xs = a
    for i in range(n):
        s += xs[i]
        if i == 1:
            xs = b
    return s


def rows_sum(rows):
    s = 0
    for i in range(len(rows)):
        row = rows[i]
        for j in range(len(row)):
            s += row[j] * (j + 1)
    return s


def same_list(xs, n):
    """Read and written through two names for one list."""
    ys = xs
    for i in range(1, n):
        ys[i] = xs[i - 1] + xs[i]
    return xs


def nested(xs, ys, n):
    s = 0
    for i in range(n):
        s += xs[ys[i]]
    return s


def stops(xs):
    s = 0
    i = 0
    while True:
        if xs[i] < 0:
            break
        if xs[i] == 0:
            i += 2
            continue
        s += xs[i]
        i += 1
    return s


def fill(out, n):
    for i in range(n):
        out[i] = i * i
    return out


def later(n, cond):
    """The list exists only when `cond`: in front of the loop there may be nothing to read."""
    s = 0
    if cond:
        xs = [5, 6, 7]
    for i in range(n):
        if cond:
            s += xs[i]
    return s


def floats(xs, ys):
    s = 0.0
    for i in range(len(xs)):
        s += xs[i] * ys[i]
    return s


class Holder:
    def __init__(self, items):
        self.items = items

    def total(self):
        s = 0
        for i in range(len(self.items)):
            s += self.items[i]
        return s


def tried(xs, n):
    done = 0
    try:
        for i in range(n):
            xs[i] = xs[i] + 100
            done += 1
    except IndexError:
        return -done
    return done


nums = [3, 1, 4, 1, 5, 9, 2, 6]
print(total(nums, 8), total(nums, 0), total([], 0))
out = [1.0, 2.0, 3.0]
axpy(out, [10.0, 20.0, 30.0], 0.5, 3)
print(out)
print(backwards([1, 2, 3, 4]))
print(guarded(nums, 4, True), guarded(nums, 4, False), guarded(None, 4, False), guarded(None, 0, True))
print(grows([1, 2], 5))
print(shrinks([2, 4, 6, 8, 1, 3, 5]))
print(swaps([1, 2, 3, 4], [10, 20, 30, 40], 4))
print(rows_sum([[1, 2, 3], [], [4], [5, 6]]))
print(same_list([1, 1, 1, 1, 1, 1], 6))
print(nested([10, 20, 30, 40], [3, 0, 2, 2], 4))
print(stops([1, 2, 0, 9, 3, -1]))
print(fill([0] * 5, 5))
print(later(3, True), later(3, False), later(0, False))
print(floats([1.5, 2.5], [2.0, 4.0]))
print(Holder([1, 2, 3]).total())
cells = [1, 2, 3]
print(tried(cells, 3), tried(cells, 5), cells)

for what in range(6):
    try:
        if what == 0:
            print(total(None, 3))
        elif what == 1:
            print(total(nums, 9))               # one past the end, after eight good turns
        elif what == 2:
            axpy(out, None, 1.0, 2)
        elif what == 3:
            print(guarded(None, 2, True))
        elif what == 4:
            print(nested(nums, [0, 8, 1], 3))
        else:
            print(fill([0, 0], 3))
    except TypeError:
        print(what, "TypeError")
    except IndexError:
        print(what, "IndexError")
print(total(None, 0), out)


def zeros(xs, first, stop):
    """Zero put into a run of items: one call does it, and the loop variable is where the loop would leave it."""
    i = -7
    for i in range(first, stop):
        xs[i] = 0.0
    return i


def int_zeros(xs, base, n):
    for k in range(n):
        xs[base + k] = 0
    return xs


def through_a_name(xs, ys, base, n):
    s = 0.0
    for i in range(n):
        at = base + i
        if xs[at] > 0.5:
            ys[at] = xs[at] * 2.0
        s += ys[at]
    return s


def from_the_end(xs, n):
    """Negative indexes: nothing is proven for these, the loop runs as written."""
    s = 0
    for i in range(n):
        s = s * 10 + xs[i - n]
    return s


fl = [1.5, 2.5, 3.5, 4.5, 5.5]
print(zeros(fl, 1, 4), fl, zeros(fl, 3, 3), zeros(fl, 4, 2), fl)
print(int_zeros([7, 8, 9, 10, 11], 1, 3), int_zeros([7, 8, 9], 0, 0))
ys = [0.25, 0.25, 0.25, 0.25, 0.25]
print(through_a_name([0.1, 0.9, 0.4, 0.8, 0.7], ys, 1, 3), ys)
print(from_the_end([1, 2, 3, 4], 4), from_the_end([1, 2, 3, 4], 2))
for what in range(4):
    try:
        if what == 0:
            print(zeros(fl, 3, 9))
        elif what == 1:
            print(zeros(None, 0, 2))
        elif what == 2:
            print(through_a_name([0.9, 0.9], ys, 4, 3))
        else:
            print(int_zeros([1, 2, 3], -2, 2), from_the_end([1, 2], 3))
    except TypeError:
        print(what, "TypeError", fl)
    except IndexError:
        print(what, "IndexError", fl, ys)
