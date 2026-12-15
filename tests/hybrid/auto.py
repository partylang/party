"""A program that needs CPython (json, a decorator, mixed lists) and also has
functions that only compute. --hybrid compiles those; the output must not change."""
import json
import math
import sys

LIMIT = 30000
GREETING = "hello"


def count_primes(limit):
    count = 0
    for n in range(2, limit):
        d = 2
        prime = True
        while d * d <= n:
            if n % d == 0:
                prime = False
                break
            d += 1
        if prime:
            count += 1
    return count


def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


def mean_distance(xs: list[float], ys: list[float]) -> float:
    total = 0.0
    for i in range(len(xs)):
        total += math.sqrt(xs[i] * xs[i] + ys[i] * ys[i])
    return total / len(xs)


def caesar(text: str, shift: int) -> str:
    out = ""
    for ch in text:
        code = ord(ch)
        if 97 <= code <= 122:
            out += "abcdefghijklmnopqrstuvwxyz"[(code - 97 + shift) % 26]
        else:
            out += ch
    return out


def running_total(values: list[int]) -> list[int]:
    out = []
    total = 0
    for v in values:
        total += v
        out.append(total)
    return out


def power_sum(n):
    total = 0
    for i in range(1, n + 1):
        total += i ** 12
    return total


def scaled(values: list[int]) -> int:
    return sum(v * LIMIT for v in values) + len(GREETING)


def sorts_in_place(values: list[int]) -> int:
    values.sort()           # changes its argument: must stay with CPython
    return values[0]


def first_factor(n):
    for d in range(2, n):       # falls off the end for a prime: None, which compiled code cannot give,
        if n % d == 0:          # so this one must stay with CPython
            return d


def chatty(n):
    print("  chatty was called with", n)    # I/O: must stay with CPython
    return n * 2


def small(a, b):
    return a * b + 1        # compiled, but too small to be worth calling from Python


# the dynamic part of the program
record = json.loads('{"name": "probe", "tags": ["a", 1, null, 2.5]}')
print(json.dumps(record, sort_keys=True), [type(t).__name__ for t in record["tags"]])

# the computing part, with arguments of the compiled types ...
print(count_primes(LIMIT), fib(24), round(mean_distance([3.0, 6.0], [4.0, 8.0]), 6), caesar("hello, world", 3))
print(running_total([3, 1, 4, 1, 5]), scaled([1, 2, 3]), small(6, 7), sorts_in_place([3, 1, 2]), chatty(4))

# ... and with arguments only Python can handle: the same functions must still work
print(power_sum(30))                                    # the result does not fit in 64 bits
print(fib(True), count_primes(10.5) if False else count_primes(12), caesar("héllo", 1), running_total([1, 2.5]))
print(fib(n=10), caesar(text="abc", shift=25), mean_distance([1, 2], [0, 0]))
print(first_factor(91), first_factor(97), first_factor(97) is None)
try:
    mean_distance([], [])
except ZeroDivisionError as e:
    print("caught:", type(e).__name__)
try:
    fib("x")
except TypeError as e:
    print("caught:", type(e).__name__)
data = [5, 3, 9]
before = list(data)
sorts_in_place(data)
print(before, data, fib.__name__, [f.__name__ for f in (count_primes, caesar, small)], sys.argv[1:])
