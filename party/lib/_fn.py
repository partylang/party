"""Helpers behind sorted(key=...), min/max(key=...), map and filter, and the
built-in functions in a form that can be passed around."""


def _order(keys, reverse: bool):
    """Positions of the keys in sorted order. Equal keys keep their order,
    also when reversed, as in Python."""
    n = len(keys)
    order = list(range(n))
    width = 1
    while width < n:
        merged = []
        lo = 0
        while lo < n:
            mid = min(lo + width, n)
            hi = min(mid + width, n)
            i = lo
            j = mid
            while i < mid and j < hi:
                a = order[i]
                b = order[j]
                right_first = keys[a] < keys[b] if reverse else keys[b] < keys[a]
                if right_first:
                    merged.append(b)
                    j += 1
                else:
                    merged.append(a)
                    i += 1
            while i < mid:
                merged.append(order[i])
                i += 1
            while j < hi:
                merged.append(order[j])
                j += 1
            lo = hi
        order = merged
        width *= 2
    return order


def sorted_by(xs, key, reverse: bool):
    keys = [key(x) for x in xs]
    return [xs[i] for i in _order(keys, reverse)]


def sort_by(xs, key, reverse: bool):
    ordered = sorted_by(xs, key, reverse)
    for i in range(len(ordered)):
        xs[i] = ordered[i]


def min_by(xs, key):
    if len(xs) == 0:
        raise ValueError("min() iterable argument is empty")
    best = xs[0]
    best_key = key(best)
    for x in xs[1:]:
        k = key(x)
        if k < best_key:
            best = x
            best_key = k
    return best


def max_by(xs, key):
    if len(xs) == 0:
        raise ValueError("max() iterable argument is empty")
    best = xs[0]
    best_key = key(best)
    for x in xs[1:]:
        k = key(x)
        if k > best_key:
            best = x
            best_key = k
    return best


def map_list(f, xs):
    return [f(x) for x in xs]


def filter_list(f, xs):
    return [x for x in xs if f(x)]


def b_len(x):
    return len(x)


def b_int(x):
    return int(x)


def b_str(x):
    return str(x)


def b_float(x):
    return float(x)


def b_bool(x):
    return bool(x)


def b_abs(x):
    return abs(x)


def b_ord(x):
    return ord(x)


def b_chr(x):
    return chr(x)


def b_repr(x):
    return repr(x)


def b_sum(x):
    return sum(x)


def b_sorted(x):
    return sorted(x)


def b_list(x):
    return list(x)


def b_min(x):
    return min(x)


def b_max(x):
    return max(x)


def b_reversed(x):
    return reversed(x)


def b_round(x):
    return round(x)


def s_lower(s: str):
    return s.lower()


def s_upper(s: str):
    return s.upper()


def s_strip(s: str):
    return s.strip()


def s_lstrip(s: str):
    return s.lstrip()


def s_rstrip(s: str):
    return s.rstrip()


def s_isdigit(s: str):
    return s.isdigit()


def s_isalpha(s: str):
    return s.isalpha()


def s_isalnum(s: str):
    return s.isalnum()


def s_isspace(s: str):
    return s.isspace()


def s_split(s: str):
    return s.split()
