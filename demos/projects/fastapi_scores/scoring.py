"""Plain Python over lists of floats: the part of this project Party can compile."""
import math


def walk(steps: int, seed: int) -> list[float]:
    """A random walk from a small generator of its own, so that every run gives the same numbers."""
    values = []
    state = seed
    position = 0.0
    for _ in range(steps):
        state = (state * 1103515245 + 12345) % 2147483648
        position = position + (state / 2147483648.0 - 0.5)
        values.append(position)
    return values


def moving_average(values: list[float], window: int) -> list[float]:
    out = []
    total = 0.0
    for i in range(len(values)):
        total = total + values[i]
        if i >= window:
            total = total - values[i - window]
        if i >= window - 1:
            out.append(total / window)
    return out


def spread(values: list[float]) -> float:
    """The standard deviation, in two passes."""
    n = len(values)
    if n == 0:
        return 0.0
    mean = 0.0
    for v in values:
        mean = mean + v
    mean = mean / n
    squares = 0.0
    for v in values:
        squares = squares + (v - mean) * (v - mean)
    return math.sqrt(squares / n)


def score(steps: int, seed: int, window: int) -> float:
    """How rough a walk still is after smoothing: the spread of its moving average."""
    return spread(moving_average(walk(steps, seed), window))
