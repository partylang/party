"""Compiled by the accelerator tests and loaded with nogil=True: other Python
threads keep running while one of these functions runs."""


def spin(n: int) -> int:
    total = 0
    for i in range(n):
        total += i % 7
    return total


def tally(words: list[str]) -> dict[str, int]:
    out = {}
    for w in words:
        out[w] = out.get(w, 0) + 1
    return out


def stretch(xs: list[float], by: float) -> list[float]:
    return [x * by for x in xs]


def add(a: int, b: int) -> int:
    return a + b
