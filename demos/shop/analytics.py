"""The compute-heavy part of the shop service.

This file is ordinary Python and also inside what PArty compiles. The service
loads it twice: as a normal module, and compiled to native code through
party.accel, so every report can be computed either way and compared.
Amounts are in cents.
"""


def best_bundle(prices: list[int], budget: int) -> int:
    """The largest total, not above the budget, that some of the prices add up to."""
    reachable = [False] * (budget + 1)
    reachable[0] = True
    for price in prices:
        for total in range(budget, price - 1, -1):
            if reachable[total - price]:
                reachable[total] = True
    for total in range(budget, -1, -1):
        if reachable[total]:
            return total
    return 0


def moving_average(values: list[int], window: int) -> list[int]:
    out = []
    running = 0
    for i in range(len(values)):
        running += values[i]
        if i >= window:
            running -= values[i - window]
        if i >= window - 1:
            out.append(running // window)
    return out


def longest_rising_streak(values: list[int]) -> int:
    best = 0
    current = 0
    for i in range(len(values)):
        if i > 0 and values[i] > values[i - 1]:
            current += 1
        else:
            current = 1
        if current > best:
            best = current
    return best


def near_duplicates(values: list[int], tolerance: int) -> int:
    """How many pairs of amounts are within `tolerance` of each other."""
    pairs = 0
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if abs(values[i] - values[j]) <= tolerance:
                pairs += 1
    return pairs


def fingerprint(text: str) -> int:
    """A stable number for a piece of text."""
    h = 7
    for ch in text:
        h = (h * 31 + ord(ch)) % 1000000007
    return h
