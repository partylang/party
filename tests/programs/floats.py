x = 0.1 + 0.2
print(x, 10 / 4, 7 / 7, 1 / 3, 2.5 * 4, 1e16, 1e-5, 123456789.123456789, -0.0, 2.0 ** 10, 2 ** -1, 5e-324, 1.7976931348623157e308)
print(7.5 // 2, -7.5 // 2, 7.5 % -2, 7 // 2.0, 3.0 == 3, 0.1 + 0.2 == 0.3, 1.5 < 2, 0.0 <= x < 1.0, not 0.0, bool(0.5))
print(int(3.99), int(-3.99), round(2.5), round(3.5), round(-0.5), float(3), float("2.5e3"), float("  -inf "), abs(-2.5), max(1.5, 2.5, 0.5), min(3.0, 1.0))
print(f"{x:.2f} {1/3:.5f} {2.5:.0f} {1e21:.1f} {3:.2f} {x:8.3f}| {-0.001:.2f} {12.5:08.2f} {x}", str(1.0), repr(0.5), [1.5, 2.0], (0.25, "q"), {"pi": 3.14159})
total = 0.0
for i in range(10):
    total += 0.1
print(total, sum([0.1] * 10), sum([1.5, 2.5]), sorted([3.5, -1.0, 2.25]), 9.0 ** 0.5, float("nan") == float("nan"))
try:
    print(1.0 / (x - x))
except ZeroDivisionError:
    print("caught a ZeroDivisionError")   # its message differs between Python versions

import math
import random
import time


class Circle:
    def __init__(self, r):
        self.r = r

    def area(self):
        return math.pi * self.r ** 2


def mean(xs):
    return sum(xs) / len(xs)


def stdev(xs):
    m = mean(xs)
    return math.sqrt(sum((v - m) ** 2 for v in xs) / (len(xs) - 1))


def newton_sqrt(n):
    guess = n / 2
    for _ in range(40):
        guess = (guess + n / guess) / 2
    return guess


# the math module: results must match CPython to the last digit
print(math.sqrt(2), math.sqrt(16), math.exp(1), math.log(10), math.log(8, 2), math.log2(1024), math.log10(0.001))
print(math.sin(1), math.cos(1), math.tan(1), math.asin(0.5), math.acos(0.5), math.atan(1), math.atan2(1, -1))
print(math.pi, math.e, math.tau, math.inf, -math.inf, math.nan, math.degrees(math.pi), math.radians(180), math.pow(2, 0.5))
print(math.floor(2.7), math.floor(-2.7), math.ceil(2.1), math.ceil(-2.1), math.trunc(-2.7), math.fabs(-3), math.fmod(7.5, 2))
print(math.isnan(math.nan), math.isnan(1.0), math.isinf(math.inf), math.isinf(1e308), math.isfinite(1e308), math.copysign(3, -0.0))
print([math.sin(i / 7) for i in range(6)], [round(math.exp(i)) for i in range(8)], math.sqrt(1e-300) * math.sqrt(1e300))
for bad in (-1.0, 0.0):
    try:
        print(math.log(bad))
    except ValueError:
        print("log domain error")
try:
    print(math.exp(1000))
except OverflowError:
    print("exp range error")
try:
    print(math.sqrt(-4))
except ValueError:
    print("sqrt domain error")

# floats in functions, classes and containers
data = [2.5, 3.5, 1.0, 4.0, 6.5, 0.25]
print(mean(data), stdev(data), newton_sqrt(2), newton_sqrt(2) == math.sqrt(2), Circle(2.0).area(), Circle(0.5).area())
prices = {"tea": 2.5, "cake": 4.25}
prices["tea"] *= 1.2
print(prices, sum(prices.values()), max(data), min(data), sorted(data, reverse=True)[:2], [x * 2 for x in data if x > 3])
print(1e300 * 1e10, -1e300 * 1e10, 1e-320, 5 / 2, -5 / 2, 4 / 2, 2 ** 0.5, 2.0 ** -2, 10 % 3.5, 1e3, 1.0e-7, 100.0, 1e22, 1e21)
print(0.1 * 3, 1 - 0.9, 3 * 1.1, 1.1 + 2.2, 1 / 10, 22 / 7, 1e15 + 0.3, 123456.789e3, 0.000123, 5e-5, float(10 ** 17))
try:
    print(2.0 ** 5000)
except OverflowError as e:
    print("caught:", e)
try:
    print(int(math.inf))
except OverflowError as e:
    print("caught:", e)
try:
    print(float("1.5x"))
except ValueError as e:
    print("caught:", e)

# random floats: the same sequence as CPython
random.seed(99)
print([random.random() for _ in range(3)], random.uniform(1, 10), random.uniform(-1.5, 1.5), random.randint(1, 9))
started = time.time()
clock = time.perf_counter()
print(started > 1.7e9, time.time() - started < 5.0, time.perf_counter() >= clock, isinstance(started, float))
