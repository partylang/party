"""Functions for PArty to compile. Ordinary Python: `import hot` works too."""


def collatz_longest(limit: int) -> int:
    """The start below `limit` whose Collatz chain is longest."""
    best, best_steps = 1, 0
    for start in range(1, limit):
        n, steps = start, 0
        while n != 1:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            steps += 1
        if steps > best_steps:
            best, best_steps = start, steps
    return best


def smooth(values: list[float], window: int) -> list[float]:
    """A moving average."""
    out = []
    total = 0.0
    for i in range(len(values)):
        total += values[i]
        if i >= window:
            total -= values[i - window]
        if i >= window - 1:
            out.append(total / window)
    return out


def checked_ratio(a: int, b: int) -> int:
    if b == 0:
        raise ValueError("b must not be zero")
    return a // b
