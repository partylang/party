"""Compiled by the accelerator tests: ints, bools, defaults, globals, exceptions."""
counter = 0
SCALE = 3


class Invalid(ValueError):
    pass


class Oops(Exception):
    pass


class Box:
    def __init__(self, value):
        self.value = value


def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def count_primes(limit=100):
    return sum(1 for n in range(limit) if is_prime(n))


def clamp(value, low=0, high=10):
    return max(low, min(high, value))


def weigh(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int, j: int = 10, k: float = 1.5, l: bool = True) -> float:
    """More parameters than the eight that travel in registers."""
    total = a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f + 7 * g + 8 * h + 9 * i + 10 * j
    return total * k if l else -total * k


def both(a: bool, b: bool) -> bool:
    return a and b


def bump(by=1):
    global counter
    counter += by
    return counter * SCALE


def nothing(n):
    pass


def div(a, b):
    return a // b


def index(i):
    return [10, 20, 30][i]


def lookup(key):
    return {1: 100, 2: 200}[key]


def parse(n):
    return int("12" + "x" * n)


def checked(n):
    if n < 0:
        raise Invalid(f"negative: {n}")
    if n == 0:
        raise Oops("zero")
    assert n != 13, "unlucky"
    return n * 2


def overflow(n):
    return n * n * n * n


def none_attribute(n):
    box = None
    if n > 0:
        box = Box(n)
    return box.value


def caught_inside(n):
    try:
        return checked(n)
    except Invalid:
        return -1


def say(n):
    print("compiled says", n)
    return n


def takes_box(b: Box):
    return b.value


def _helper(n):
    return n
