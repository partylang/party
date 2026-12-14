"""Everything here is outside what PArty compiles; --hybrid must still run it."""
import functools
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field


@dataclass(order=True)
class Version:
    major: int
    minor: int = 0
    tags: list = field(default_factory=list, compare=False)

    @property
    def text(self):
        return f"{self.major}.{self.minor}"


def trace(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return fn(*args, **kwargs)
    wrapper.calls = 0
    return wrapper


@trace
def average(*numbers, scale=1.0):
    return sum(numbers) / len(numbers) * scale


def squares(limit):
    n = 0
    while n < limit:
        yield n * n
        n += 1


mixed = [1, "two", 3.0, None, (4, 5), {"six": 6}]
print([type(x).__name__ for x in mixed], average(1, 2, 4), average(3, scale=2), average.calls)
print(sorted([Version(3, 12), Version(3, 9), Version(2, 7)])[0].text, max(Version(1), Version(1, 5)).text)
print(list(itertools.islice(squares(100), 3, 7)), sum(squares(10)), 2 ** 200 % 1000007, 10 / 4, round(3.14159, 2))
words = re.findall(r"[a-z]+", "The quick brown fox; the lazy dog. The end!".lower())
print(Counter(words).most_common(2), json.dumps({"n": len(words), "set": sorted(set(words))[:3]}))
groups = defaultdict(list)
for word in words:
    groups[len(word)].append(word)
print(dict(sorted(groups.items())), (lambda a, b=2: a ** b)(7), {x % 3 for x in range(10)})
with open(__file__) as f:
    first = f.readline().strip()
print(first[:24], sys.argv[1:], __name__, len(sys.argv))
try:
    json.loads("{broken")
except json.JSONDecodeError as e:
    print(type(e).__name__, e.pos)
sys.exit(4)
