"""More than eight parameters: the ones past the eighth arrive on the stack."""


def ten(a, b, c, d, e, f, g, h, i, j):
    return a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f + 7 * g + 8 * h + 9 * i + 10 * j


def back(a, b, c, d, e, f, g, h, i, j):
    return ten(j, i, h, g, f, e, d, c, b, a)


def mixed(n, x, name, items, flag, y, m, other, last, ratio, word, more):
    total = n + m + last + len(items) + len(more) + (1 if flag else 0)
    return name + word + str(total) + " " + str(x + y + ratio) + " " + other


def odd(a, b, c, d, e, f, g, h, i):
    """Nine: one word on the stack, and the stack still in step."""
    return [a, b, c, d, e, f, g, h, i]


def down(n, a, b, c, d, e, f, g, h, i, j):
    """Calls itself with its stack parameters moved round."""
    if n == 0:
        return a * 1000000 + i * 1000 + j
    return down(n - 1, b, c, d, e, f, g, h, i, j, a)


def defaults(a, b, c, d, e, f, g, h, i=9, j=10, k=11):
    return a + b + c + d + e + f + g + h + i * 100 + j * 10000 + k * 1000000


def floats(a, b, c, d, e, f, g, h, i, j, k):
    return a - b + c - d + e - f + g - h + i * j / k


def fill(out, at, a, b, c, d, e, f, g, h):
    """Stack parameters used in a loop, and a list changed through a register parameter."""
    for n in range(3):
        out[at + n] = a + b + c + d + e + f + g * h + n


def fails(a, b, c, d, e, f, g, h, i, j):
    if j > i:
        raise ValueError("j is larger: " + str(j - i))
    return i - j


def numbers(a, b, c, d, e, f, g, h, i, j):
    """A generator keeps its parameters wherever they came from."""
    yield a + i
    yield b + j
    yield h + i + j


def rest(a, b, c, d, e, f, g, h, i, *others):
    return a + i + len(others) + sum(others)


class Box:
    def __init__(self, a, b, c, d, e, f, g, h, i):
        self.total = a + b + c + d + e + f + g + h + i
        self.last = i

    def add(self, a, b, c, d, e, f, g, h, i, j):
        self.total += a + j
        return self.total + i - self.last


def outer(scale):
    def inner(a, b, c, d, e, f, g, h, i, j):
        return scale * (a + j) + i

    return inner(1, 2, 3, 4, 5, 6, 7, 8, 9, 10) + inner(10, 9, 8, 7, 6, 5, 4, 3, 2, 1)


print(ten(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
print(mixed(1, 1.5, "n=", [1, 2, 3], True, 2.25, 20, "tail", 300, 0.125, "total ", {"a": 1}))
print(odd(1, 2, 3, 4, 5, 6, 7, 8, 9))
print(down(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), down(3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), down(25, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
print(defaults(1, 2, 3, 4, 5, 6, 7, 8), defaults(1, 2, 3, 4, 5, 6, 7, 8, 1), defaults(1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3), defaults(1, 2, 3, 4, 5, 6, 7, 8, k=5, j=4))
print(floats(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 4.0))
cells = [0] * 6
fill(cells, 2, 1, 2, 3, 4, 5, 6, 7, 8)
print(cells)
def through(fn, a):
    """Called through a value: which function it is, is not known here."""
    return fn(a, 9, 8, 7, 6, 5, 4, 3, 2, 1)


print(through(ten, 10), through(back, 10), through(lambda a, b, c, d, e, f, g, h, i, j: a * j - i, 10))
for pair in [(5, 3), (3, 5)]:
    try:
        print(fails(0, 0, 0, 0, 0, 0, 0, 0, pair[0], pair[1]))
    except ValueError as error:
        print("caught", error)
print(ten(1, 1, 1, 1, 1, 1, 1, 1, 1, 1))            # the stack is where it was after the exception
print(list(numbers(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)))
print(rest(1, 2, 3, 4, 5, 6, 7, 8, 9), rest(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12))
box = Box(1, 2, 3, 4, 5, 6, 7, 8, 9)
print(box.total, box.add(1, 2, 3, 4, 5, 6, 7, 8, 9, 10), box.total)
print(outer(3))
total = 0
for n in range(1000):
    total += ten(n, 1, 2, 3, 4, 5, 6, 7, n, n + 1) % 7
print(total)
