"""Imports: Party's own standard library modules, and a module of the user's."""
import math
import os
import os.path
import random
import string
import sys
import time
import geometry_lib
import geometry_lib as geo
from geometry_lib import ORIGIN_NAME, GeometryError, Vec, scale
from math import gcd, factorial as fact
from os.path import basename, splitext


class Vec3(geo.Vec):
    def __init__(self, x, y, z):
        super().__init__(x, y)
        self.z = z

    def __str__(self):
        return f"<{self.x}, {self.y}, {self.z}>"


# a module of the user's own
a = Vec(1, 2)
b = geo.Vec(4, 6)
print(a, b, a.plus(b), geometry_lib.manhattan(a, b), geo.manhattan(b, a), geo.call_count(), geo.calls)
print(scale(a), scale(a, 5), geo.scale(b, factor=-1), ORIGIN_NAME, geo.ORIGIN_NAME, Vec3(1, 2, 3), Vec3(1, 2, 3).plus(a))
try:
    scale(a, 0)
except GeometryError as e:
    print("caught:", e)

# math
print(math.gcd(84, 36), gcd(-12, 18), math.lcm(4, 6), fact(10), math.factorial(20), math.isqrt(99), math.isqrt(100))
print(math.comb(10, 3), math.comb(52, 5), math.perm(5, 2), math.gcd(0, 0), math.isqrt(0), math.comb(4, 9))
try:
    math.factorial(-1)
except ValueError as e:
    print("caught:", e)

# random: the same generator as CPython, so a seed gives the same numbers
random.seed(12345)
print([random.randint(1, 6) for _ in range(12)], random.randrange(10, 20), random.getrandbits(8), random.getrandbits(40))
deck = list(range(10))
random.shuffle(deck)
names = ["ann", "bob", "cy", "di"]
print(deck, random.choice(names), random.choice(deck), random.choice("xyz"), random.randint(-5, 5))
random.seed(2 ** 40 + 7)
rolls = [0] * 6
for _ in range(6000):
    rolls[random.randint(0, 5)] += 1
print(rolls, sum(rolls), random.getrandbits(1), random.getrandbits(63), random.randrange(1000000, 2000000))

# string
print(string.digits, string.ascii_lowercase[:5], len(string.printable), string.punctuation, "7" in string.hexdigits)
print(len(string.ascii_letters), string.ascii_uppercase[-1], len(string.whitespace), string.octdigits)

# os and os.path
print(os.path.join("usr", "lib"), os.path.join("/usr/", "lib"), os.path.join("a", "/b"), os.path.join("", "x"))
print(os.path.basename("/tmp/report.final.txt"), basename("plain"), os.path.dirname("/tmp/x/y.py"), os.path.dirname("y.py") + "|")
print(os.path.split("/a/b/c.txt"), os.path.split("/"), os.path.split("name"), splitext("a/b.tar.gz"), splitext(".bashrc"))
print(os.path.splitext("noext"), os.path.exists("/usr/bin"), os.path.exists("/no/such/path"), os.path.isabs("/x"), os.sep)
print(os.getcwd() == os.environ["PWD"], os.getenv("HOME") == os.environ["HOME"], os.getenv("PARTY_NO_SUCH_VARIABLE"))
print(os.getenv("PARTY_NO_SUCH_VARIABLE", "fallback"), "PATH" in os.environ, os.getpid() > 0, os.name, len(os.linesep))

# sys and time
print(len(sys.argv), sys.maxsize, sys.platform)
sys.stdout.write("written with sys.stdout.write\n")
start = time.perf_counter_ns()
elapsed = time.perf_counter_ns() - start
print(time.time_ns() > 1700000000000000000, elapsed >= 0, elapsed < 5000000000)
if len(names) == 4:
    sys.exit(3)
print("not reached")
