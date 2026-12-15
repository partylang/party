"""Everyday shapes of plain-Python function, to compare compiled against interpreted."""
import math


def first_factor(n: int):
    for d in range(2, n):
        if n % d == 0:
            return d


def find_index(xs: list[int], v: int):
    for i in range(len(xs)):
        if xs[i] == v:
            return i


def last_negative(xs: list[int]):
    found = None
    for x in xs:
        if x < 0:
            found = x
    return found


def largest(xs: list[int]) -> int:
    best = None
    for x in xs:
        if best is None or x > best:
            best = x
    if best is None:
        return -1
    return best


def half_or_zero(n: int):
    total = 0
    for i in range(n):
        total += i
    if total % 2 == 0:
        return total / 2
    return 0


def truthy_count(n: int):
    total = 0
    for i in range(n):
        if i % 3:
            total += 1
    if total > 5:
        return True
    return total


def floor_ops(a: int, b: int) -> int:
    total = 0
    for i in range(1, 6):
        total += (a * i) // b + (a * i) % b
    return total


def power(a: int, b: int):
    result = 1
    for _ in range(3):
        result = a ** b
    return result


def to_int(x: float) -> int:
    total = 0
    for i in range(4):
        total += int(x * (i + 1)) + round(x * (i + 1))
    return total


def mean(xs: list[float]) -> float:
    total = 0.0
    for x in xs:
        total += x
    return total / len(xs)


def chained(n: int) -> int:
    count = 0
    for i in range(-n, n):
        if -3 < i <= 4 != count:
            count += 1
    return count


def countdown(n: int) -> int:
    total = 0
    for i in range(n, -n, -3):
        total += i
    return total


def digits(n: int) -> str:
    out = ""
    for i in range(n):
        out = out + str(i % 10)
    return out[::-1] if n % 2 else out[1:-1]


def initials(words: list[str]) -> str:
    out = ""
    for w in words:
        if w:
            out += w[0].upper()
    return out


def has_word(words: list[str], w: str) -> bool:
    for x in words:
        if x == w:
            return True
    return False


def evens(n: int) -> list[int]:
    return [i * i for i in range(n) if i % 2 == 0]


def sorted_tail(xs: list[int], k: int) -> list[int]:
    out = []
    for x in sorted(xs):
        out.append(x)
    return out[-k:]


def pairs(xs: list[int]) -> int:
    total = 0
    for i, x in enumerate(xs):
        for y in xs[i + 1:]:
            if x + y == 0:
                total += 1
    return total


def empty_is_false(xs: list[int], s: str, f: float) -> int:
    score = 0
    for _ in range(2):
        if xs:
            score += 1
        if s:
            score += 10
        if f:
            score += 100
    return score


def hypot_sum(n: int) -> float:
    total = 0.0
    for i in range(n):
        total += math.sqrt(i * i + 1.0) + math.floor(i / 3) + math.sin(i)
    return total


def big(n: int) -> int:
    total = 1
    for i in range(1, n):
        total *= i
    return total


def div(a: int, b: int) -> float:
    total = 0.0
    for i in range(3):
        total += a / (b - i)
    return total


def minmax(xs: list[float]) -> float:
    lo = xs[0]
    hi = xs[0]
    for x in xs:
        lo = min(lo, x)
        hi = max(hi, x)
    return hi - lo


def depth(n: int) -> int:
    if n <= 0:
        return 0
    return 1 + depth(n - 1)


def default_step(n: int, step: int = 2) -> int:
    total = 0
    for i in range(0, n, step):
        total += i
    return total


def bits(n: int) -> int:
    count = 0
    while n:
        count += n & 1
        n >>= 1
    return count


def shifts(a: int, b: int) -> int:
    total = 0
    for i in range(b):
        total ^= (a << i) | (a >> i)
    return total


def float_fmt(n: int) -> str:
    out = ""
    for i in range(n):
        out += str(i / 4) + ","
    return out


def neg_index(xs: list[int]) -> int:
    total = 0
    for i in range(1, len(xs) + 1):
        total += xs[-i] * i
    return total
