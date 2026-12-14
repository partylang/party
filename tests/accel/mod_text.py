"""Compiled by the accelerator tests: strings and lists across the boundary."""


def shout(s: str) -> str:
    return s.upper() + "!"


def repeat(s: str, n) -> str:
    return s * n


def count_char(s: str, ch: str) -> int:
    total = 0
    for c in s:
        if c == ch:
            total += 1
    return total


def is_palindrome(s: str) -> bool:
    return s == "".join(reversed(list(s)))


def maybe(s: str, n: int):
    if n > 0:
        return s[:n]
    return None


def bad_index(s: str, i) -> str:
    return s[i]


def total(xs: list[int]) -> int:
    return sum(xs)


def squares(n) -> list[int]:
    return [i * i for i in range(n)]


def evens(xs: list[int]) -> list[int]:
    return [x for x in xs if x % 2 == 0]


def sort_desc(xs: list[int]) -> list[int]:
    xs.sort(reverse=True)
    return xs


def flags(xs: list[int]) -> list[bool]:
    return [x > 0 for x in xs]


def count_true(xs: list[bool]) -> int:
    return sum(1 for x in xs if x)


def words(s: str) -> list[str]:
    return s.split()


def join(parts: list[str], sep: str) -> str:
    return sep.join(parts)


def longest(parts: list[str]) -> str:
    best = ""
    for p in parts:
        if len(p) > len(best):
            best = p
    return best


def lengths(parts: list[str]) -> list[int]:
    return [len(p) for p in parts]


def upper_all(parts: list[str]) -> list[str]:
    return [p.upper() for p in parts]


def first(xs: list[int]) -> int:
    return xs[0]
