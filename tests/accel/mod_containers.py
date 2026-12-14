"""Compiled by the accelerator tests: lists, dicts and tuples, nested, across the boundary."""


class Box:
    def __init__(self, value):
        self.value = value


# ---- lists of lists -------------------------------------------------------

def matrix_sum(rows: list[list[float]]) -> float:
    total = 0.0
    for row in rows:
        for x in row:
            total += x
    return total


def _total(xs: list[float]) -> float:
    total = 0.0     # not sum(): CPython's is the int 0 for an empty list
    for x in xs:
        total += x
    return total


def row_totals(rows: list[list[float]]) -> list[float]:
    return [_total(row) for row in rows]


def transpose(rows: list[list[int]]) -> list[list[int]]:
    if len(rows) == 0:
        return []
    return [[row[i] for row in rows] for i in range(len(rows[0]))]


def shout_table(rows: list[list[str]]) -> list[list[str]]:
    return [[cell.upper() for cell in row] for row in rows]


def any_per_row(rows: list[list[bool]]) -> list[bool]:
    return [any(row) for row in rows]


def cube(n: int) -> list[list[list[int]]]:
    return [[[i * j * k for k in range(n)] for j in range(n)] for i in range(n)]


def depth_sum(blocks: list[list[list[int]]]) -> int:
    total = 0
    for block in blocks:
        for row in block:
            total += sum(row)
    return total


# ---- dicts ----------------------------------------------------------------

def word_lengths(words: list[str]) -> dict[str, int]:
    out = {}
    for w in words:
        out[w] = len(w)
    return out


def group_by_length(words: list[str]) -> dict[int, list[str]]:
    out = {}
    for w in words:
        if len(w) not in out:
            out[len(w)] = []
        out[len(w)].append(w)
    return out


def merge(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    out = {}
    for k in a:
        out[k] = a[k]
    for k in b:
        out[k] = out.get(k, 0) + b[k]
    return out


def totals(d: dict[str, list[int]]) -> dict[str, int]:
    out = {}
    for k in d:
        out[k] = sum(d[k])
    return out


def invert(d: dict[str, int]) -> dict[int, str]:
    out = {}
    for k in d:
        out[d[k]] = k
    return out


def scale(d: dict[int, float], by: float) -> dict[int, float]:
    out = {}
    for k in d:
        out[k] = d[k] * by
    return out


def count_flags(d: dict[bool, list[str]]) -> dict[bool, int]:
    out = {}
    for k in d:
        out[k] = len(d[k])
    return out


def shift(d: dict[tuple[int, int], str], dx: int) -> dict[tuple[int, int], str]:
    out = {}
    for k in d:
        out[(k[0] + dx, k[1])] = d[k]
    return out


def named_cells(d: dict[tuple[str, int], float]) -> list[tuple[str, float]]:
    return [(k[0] + str(k[1]), d[k]) for k in d]


def deep(d: dict[str, dict[str, list[tuple[int, str]]]]) -> dict[str, dict[str, list[tuple[int, str]]]]:
    out = {}
    for outer in d:
        inner = {}
        for name in d[outer]:
            inner[name + "'"] = [(n + 1, s + "!") for n, s in d[outer][name]]
        out[outer.upper()] = inner
    return out


def set_key(d: dict[str, int]) -> int:
    d["added"] = 1
    return len(d)


def find(d: dict[str, list[int]], key: str):
    if key in d:
        return d[key]
    return None


# ---- lists of dicts -------------------------------------------------------

def column(rows: list[dict[str, float]], name: str) -> list[float]:
    return [row[name] for row in rows if name in row]


def with_total(rows: list[dict[str, float]]) -> list[dict[str, float]]:
    out = []
    for row in rows:
        copy = {}
        total = 0.0
        for k in row:
            copy[k] = row[k]
            total += row[k]
        copy["total"] = total
        out.append(copy)
    return out


# ---- tuples ---------------------------------------------------------------

def swap(pair: tuple[str, int]) -> tuple[int, str]:
    return (pair[1], pair[0])


def min_max(xs: list[int]) -> tuple[int, int]:
    return (min(xs), max(xs))


def describe(name: str, xs: list[float]) -> tuple[str, int, float, bool, list[float]]:
    return (name, len(xs), _total(xs), len(xs) > 2, sorted(xs))


def top(scores: list[tuple[str, int]], n: int) -> list[tuple[str, int]]:
    ranked = sorted(scores, key=lambda pair: -pair[1])
    return ranked[:n]


def unzip(pairs: list[tuple[str, float]]) -> tuple[list[str], list[float]]:
    return ([p[0] for p in pairs], [p[1] for p in pairs])


def segments(points: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return [(points[i], points[i + 1]) for i in range(len(points) - 1)]


def lengths(lines: list[tuple[str, list[int]]]) -> list[tuple[str, int, bool]]:
    return [(name, len(xs), len(xs) == 0) for name, xs in lines]


def nest(t: tuple[int, tuple[str, list[bool]], dict[str, int]]) -> tuple[tuple[str, list[bool]], int, dict[str, int]]:
    return (t[1], t[0] + len(t[2]), t[2])


def maybe_pair(n: int):
    if n > 0:
        return (n, str(n))
    return None


# ---- None inside results --------------------------------------------------

def long_or_none(word: str, least: int):
    if len(word) >= least:
        return word
    return None


def long_words(words: list[str], least: int) -> list[str]:
    return [long_or_none(w, least) for w in words]


def found(d: dict[str, list[int]], keys: list[str]) -> list[list[int]]:
    return [find(d, k) for k in keys]


def pairs_or_none(ns: list[int]) -> list[tuple[int, str]]:
    return [maybe_pair(n) for n in ns]


def label_or_none(ns: list[int]) -> dict[int, str]:
    out = {}
    for n in ns:
        out[n] = long_or_none(str(n), 2)
    return out


# ---- nothing in them ------------------------------------------------------

def empty_list():
    return []


def empty_dict():
    return {}


def empty_rows(n: int) -> list[list[str]]:
    return [[] for _ in range(n)]


# ---- raising: the arguments must be freed all the same --------------------

def refuse(xs: list[str], s: str) -> int:
    raise ValueError("refused " + s + " and " + str(len(xs)))


def refuse_nested(d: dict[str, list[int]], t: tuple[str, list[str]], rows: list[list[float]]) -> int:
    if len(d) >= 0:
        raise KeyError(t[0])
    return 0


def refuse_inside(xs: list[int], at: int) -> int:
    try:
        return xs[at]
    except IndexError:
        raise ValueError("no item " + str(at))


def refuse_changed(xs: list[int], s: str) -> int:
    xs = xs + [1]
    s += "!"
    raise ValueError(s + str(len(xs)))


# ---- what cannot cross ----------------------------------------------------

def float_keys(d: dict[float, int]) -> int:
    return len(d)


def boxes_in(xs: list[Box]) -> int:
    return len(xs)


def boxes_out(n: int):
    return [Box(i) for i in range(n)]
