"""Plain Python over lists of integers: the part of this project Party can compile."""


def readings(count: int, seed: int) -> list[int]:
    """Sensor readings from a small generator of its own: the same numbers every run."""
    out = []
    state = seed
    for _ in range(count):
        state = (state * 1103515245 + 12345) % 2147483648
        out.append(state // 65536 % 1000)
    return out


def histogram(values: list[int], buckets: int, largest: int) -> list[int]:
    counts = []
    for _ in range(buckets):
        counts.append(0)
    for v in values:
        at = v * buckets // largest
        if at >= buckets:
            at = buckets - 1
        counts[at] = counts[at] + 1
    return counts


def longest_run(values: list[int], above: int) -> int:
    """The longest stretch of readings above a level."""
    best = 0
    current = 0
    for v in values:
        if v > above:
            current = current + 1
            if current > best:
                best = current
        else:
            current = 0
    return best
