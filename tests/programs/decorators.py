import functools


def total(*numbers):
    out = 0
    for n in numbers:
        out += n
    return out


def describe(label, *parts):
    return f"{label}: {len(parts)} {parts}"


def first_and_rest(first, *rest):
    return first, rest


print(total(), total(1), total(1, 2, 3), total(*(4, 5)), total(1, *(2, 3), 4))
print(describe("none"), describe("ints", 1, 2), describe("mixed", 1, "two", 3.0), describe("strs", "a", "b"))
print(first_and_rest(1), first_and_rest(1, 2, 3), first_and_rest("a", "b"))
point = (3, 4)


def norm2(x, y):
    return x * x + y * y


print(norm2(*point), max(point), sum((1, 2, 3)), sorted((3, 1, 2)), list(("x", "y")), [c * 2 for c in (1, 2, 3)])


def logged(fn):
    def wrapper(*args):
        result = fn(*args)
        print(f"  {args} -> {result}")
        return result
    return wrapper


def twice(fn):
    def wrapper(*args):
        return fn(*args) * 2
    return wrapper


def scaled(factor):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args):
            return fn(*args) * factor
        return wrapper
    return decorate


@logged
def add(a, b):
    return a + b


@twice
@logged
def square(x):
    return x * x


@scaled(10)
def inc(x):
    return x + 1


print(add(2, 3), add("py", "thon"), square(7), inc(4))


@functools.cache
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


@functools.lru_cache
def paths(rows, cols):
    if rows == 0 or cols == 0:
        return 1
    return paths(rows - 1, cols) + paths(rows, cols - 1)


print(fib(80), fib(10), paths(16, 16), paths(2, 2))
print(functools.reduce(lambda a, b: a * b, [1, 2, 3, 4, 5], 1), functools.reduce(lambda a, b: a + b, ["x", "y"], ">"))


def outer():
    calls = [0]

    def counted(fn):
        def wrapper(*args):
            calls[0] += 1
            return fn(*args)
        return wrapper

    @counted
    def double(x):
        return x * 2

    return double(1) + double(2) + double(3), calls[0]


print(outer())


class Stack:
    def __init__(self):
        self.items = []

    def push(self, *values):
        for v in values:
            self.items.append(v)
        return len(self.items)


s = Stack()
print(s.push(), s.push(1), s.push(2, 3, 4), s.items)
