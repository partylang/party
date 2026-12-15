"""Plain Python with loops: the part of this project Party can compile."""


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d = d + 2
    return True


def count_between(low: int, high: int) -> int:
    found = 0
    for n in range(low, high):
        if is_prime(n):
            found = found + 1
    return found
