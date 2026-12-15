"""Plain Python over strings: the part of this project Party can compile."""


def edit_distance(a: str, b: str) -> int:
    """How many single-letter changes turn `a` into `b` (Levenshtein), keeping two rows of the table."""
    previous = []
    for j in range(len(b) + 1):
        previous.append(j)
    for i in range(1, len(a) + 1):
        current = [i]
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = previous[j] + 1
            if current[j - 1] + 1 < best:
                best = current[j - 1] + 1
            if previous[j - 1] + cost < best:
                best = previous[j - 1] + cost
            current.append(best)
        previous = current
    return previous[len(b)]


def total_distance(words: list[str], target: str) -> int:
    total = 0
    for word in words:
        total = total + edit_distance(word, target)
    return total


def nearest(words: list[str], target: str) -> int:
    """The index of the word closest to `target`; the first one when several are as close."""
    best = 0
    best_distance = -1
    for i in range(len(words)):
        d = edit_distance(words[i], target)
        if best_distance < 0 or d < best_distance:
            best = i
            best_distance = d
    return best
