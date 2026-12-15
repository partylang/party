"""Functions over NumPy arrays, written the way people write them. tests/arrays/run.py calls each
one as Python runs it and as party.arrays runs it, and compares everything."""
import math

import numpy as np
from numpy.typing import NDArray

LIMIT = 1000000


# ---- one dimension, read only

def total(a):
    t = 0.0
    for x in a:
        t += x * x
    return t


def count_above(a, level):
    n = 0
    for x in a:
        if x > level:
            n += 1
    return n


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    m = len(b)
    prev = [np.inf] * (m + 1)
    prev[0] = 0.0
    for i in range(n):
        cur = [np.inf] * (m + 1)
        for j in range(m):
            d = abs(a[i] - b[j])
            cur[j + 1] = d + min(prev[j], prev[j + 1], cur[j])
        prev = cur
    return prev[m]


def argmax(a):
    best = a[0]
    at = 0
    for i, x in enumerate(a):
        if x > best:
            best, at = x, i
    return at


def largest(a):
    best = a[0]
    for x in a:
        if x > best:
            best = x
    return best


def dot(a, b):
    t = 0.0
    for x, y in zip(a, b):
        t += x * y
    return t


def first_or_zero(a, k):
    if k <= 0:
        return 0.0
    return a[0] * k


def norm(a: NDArray[np.float64]) -> float:
    return np.sqrt(total(a))


def spread(a):
    return max(a) - min(a)


def mean(a):
    return sum(a) / a.size


def median(a):
    ordered = sorted(a)
    half = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[half]
    return (ordered[half - 1] + ordered[half]) / 2


def search(a, wanted):
    lo = 0
    hi = a.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < wanted:
            lo = mid + 1
        else:
            hi = mid
    return lo


def search_again(a, wanted, lo, hi):
    if lo >= hi:
        return lo
    mid = (lo + hi) // 2
    if a[mid] < wanted:
        return search_again(a, wanted, mid + 1, hi)
    return search_again(a, wanted, lo, mid)


def last(a):
    return a[-1]


def is_sorted(a):
    for i in range(1, len(a)):
        if a[i] < a[i - 1]:
            return False
    return True


def any_negative(a) -> bool:
    return any(x < 0 for x in a)


def entropy(p):
    h = 0.0
    for x in p:
        if x > 0:
            h -= x * math.log(x)
    return h


def accuracy(scores, labels, level: float):
    right = 0
    for s, y in zip(scores, labels):
        if (s > level) == (y == 1):
            right += 1
    return right / len(labels)


def at(a, i):
    return a[i]


def ratio(a):
    return a[0] / a[1]


def product(a):
    out = 1
    for x in a:
        out = out * x
    return out


def root_of_first(a):
    return np.sqrt(a[0])


def halves(a):
    return a[0] // 2 + a[0] % 2


# ---- one dimension, written into or made

def scale(a, k):
    for i in range(len(a)):
        a[i] = a[i] * k


def clip(a, low: float, high: float):
    for i in range(len(a)):
        if a[i] < low:
            a[i] = low
        elif a[i] > high:
            a[i] = high
    return a


def cumsum(a):
    out = np.zeros(len(a))
    t = 0.0
    for i in range(len(a)):
        t += a[i]
        out[i] = t
    return out


def histogram(values, buckets: int):
    counts = np.zeros(buckets, dtype=np.int64)
    for v in values:
        counts[v % buckets] += 1
    return counts


def smoothed(a, weight: float):
    out = np.empty_like(a)
    out[0] = a[0]
    for i in range(1, len(a)):
        out[i] = weight * a[i] + (1 - weight) * out[i - 1]
    return out


def reversed_copy(a):
    out = a.copy()
    n = len(out)
    for i in range(n // 2):
        out[i], out[n - 1 - i] = out[n - 1 - i], out[i]
    return out


def copy_into(dst, src):
    for i in range(len(src)):
        dst[i] = src[i] + 1.0


def ones(n: int):
    out = np.ones(n)
    return out


def counts_as_float(values):
    out = np.zeros(4)
    for v in values:
        out[v % 4] += 1
    return out


def normalise(a):
    size = np.sqrt(total(a))
    scale(a, 1.0 / size)
    return size


def ramp_total(n: int):
    a = np.zeros(n)
    for i in range(n):
        a[i] = i * 0.5
    return total(a)


# ---- two dimensions

def colsum(g):
    rows, cols = g.shape
    out = np.zeros(cols)
    for i in range(rows):
        for j in range(cols):
            out[j] += g[i, j]
    return out


def trace(g):
    t = 0.0
    for i in range(min(g.shape[0], g.shape[1])):
        t += g[i][i]
    return t


def row_norms(g):
    out = np.zeros(g.shape[0])
    for i, row in enumerate(g):
        t = 0.0
        for v in row:
            t += v * v
        out[i] = math.sqrt(t)
    return out


def centre_rows(g):
    for i in range(g.shape[0]):
        row = g[i]
        m = 0.0
        for v in row:
            m += v
        m /= len(row)
        for j in range(len(row)):
            row[j] -= m


def outer(a, b):
    out = np.zeros((len(a), len(b)))
    for i in range(len(a)):
        for j in range(len(b)):
            out[i, j] = a[i] * b[j]
    return out


def matmul(x, y):
    n, k = x.shape
    m = y.shape[1]
    out = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            t = 0.0
            for p in range(k):
                t += x[i, p] * y[p, j]
            out[i, j] = t
    return out


def nearest(points, centres):
    """For every point the index of the centre closest to it: one step of k-means."""
    out = np.zeros(points.shape[0], dtype=np.int64)
    for i in range(points.shape[0]):
        best = np.inf
        for c in range(centres.shape[0]):
            d = 0.0
            for j in range(points.shape[1]):
                diff = points[i, j] - centres[c, j]
                d += diff * diff
            if d < best:
                best = d
                out[i] = c
    return out


def confusion(truth, guess, classes: int):
    out = np.zeros((classes, classes), dtype=np.int64)
    for t, g in zip(truth, guess):
        out[t, g] += 1
    return out


def doubled(g):
    out = np.zeros_like(g)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            out[i, j] = 2 * g[i, j]
    return out


def cells(g):
    return g.size + g.ndim


# ---- what must stay with CPython, and still give the same

def sliced(a):
    t = 0.0
    for x in a[1:]:
        t += x
    return t


def whole(a):
    return (a * 2).sum()


def numpy_sum(a):
    return np.sum(a)


def method_mean(a):
    return a.mean()


def exp_total(a):
    t = 0.0
    for x in a:
        t += np.exp(x)
    return t


def maybe(a, level):
    for x in a:
        if x > level:
            return x


def over_limit(a):
    return len(a) > LIMIT


# ---- a second round: the corners

def invert(a):
    for i in range(len(a)):
        a[i] = 1.0 / a[i]


def fill_past_end(a):
    for i in range(len(a) + 1):
        a[i] = 0.0


def positive_first(a):
    return a[0] > 1


def power_sum(a):
    t = 0.0
    for x in a:
        t += x ** 2
    return t


def roots(a):
    t = 0.0
    for x in a:
        t += x ** 0.5
    return t


def rounded_total(a):
    t = 0
    for x in a:
        t += round(x) + int(x)
    return t


def centre_one(row):
    m = sum(row) / len(row)
    for j in range(len(row)):
        row[j] -= m


def centre_all(g):
    for i in range(g.shape[0]):
        centre_one(g[i])


def as_list(a):
    out = []
    for x in a:
        out.append(x * 2)
    return out


def through_alias(a):
    b = a
    return b[0]


def renamed(a):
    a = np.zeros(3)
    return a[0]


def sorted_first(a):
    return sorted(a)[0]


def count_between(a, low, high):
    n = 0
    for x in a:
        if low <= x < high:
            n += 1
    return n


def steps(a, start, stop, step):
    t = 0.0
    for i in range(start, stop, step):
        t += a[i]
    return t


def running_max(a):
    out = np.empty(len(a))
    best = -np.inf
    for i, x in enumerate(a):
        if x > best:
            best = x
        out[i] = best
    return out


def edit_distance(a, b):
    """Between two arrays of token ids."""
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def iou(boxes, i: int, j: int) -> float:
    x1 = max(boxes[i, 0], boxes[j, 0])
    y1 = max(boxes[i, 1], boxes[j, 1])
    x2 = min(boxes[i, 2], boxes[j, 2])
    y2 = min(boxes[i, 3], boxes[j, 3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
    b = (boxes[j, 2] - boxes[j, 0]) * (boxes[j, 3] - boxes[j, 1])
    return inter / (a + b - inter)


def suppress(boxes, order, level: float):
    """Non-maximum suppression: 1 for every box that is kept, going through them in `order`."""
    keep = np.ones(len(order), dtype=np.int64)
    for p in range(len(order)):
        if keep[p] == 0:
            continue
        for q in range(p + 1, len(order)):
            if keep[q] == 1 and iou(boxes, order[p], order[q]) > level:
                keep[q] = 0
    return keep


# ---- whether a result is a NumPy number depends on the numbers

def best_above(a, floor):
    best = floor
    for x in a:
        if x > best:
            best = x
    return best


def swapped(a, k):
    lo = 0.0
    hi = a[0]
    for _ in range(k):
        lo, hi = hi, lo
    return lo


def gap(a, k):
    first = 1.0
    second = 2.0
    if k > 0:
        first = a[0]
    if k > 1:
        second = abs(a[1])
    return second - first if k < 3 else -first


# ---- no arrays at all: these are here only because the file imports NumPy

def primes_below(n):
    out = []
    for i in range(2, n):
        prime = True
        for d in range(2, i):
            if d * d > i:
                break
            if i % d == 0:
                prime = False
                break
        if prime:
            out.append(i)
    return out


def describe(n):
    parts = []
    for i in range(n):
        parts.append(f"{i}:{i * i}")
    return ", ".join(parts)


def rounded_mean(a: list[float], digits):
    return round(sum(a) / len(a), digits)


def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)


def half(x):
    t = 0.0
    for _ in range(3):
        t += x / 2
    return t


# ---- a third round: values of two types meeting

def relu_first(a):
    return max(0.0, a[0])


def pick(a, k):
    return a[0] if k else 0


def or_one(a):
    return a[0] or 1.5


def carry(a):
    for i, x in enumerate(a):
        if i + 1 < len(a):
            a[i + 1] = x + 1.0


def big_ratio(a):
    return a[0] / a[1]


def clipped_sum(a, low, high):
    t = 0.0
    for x in a:
        t += min(max(x, low), high)
    return t


def mixed_total(a, b):
    t = 0
    for x in a:
        t += x
    for y in b:
        t += y
    return t


def floor_all(a):
    t = 0
    for x in a:
        t += x // 1
    return t


def truthy(a):
    n = 0
    for x in a:
        if x:
            n += 1
    return n


def negate(a):
    out = np.empty(len(a))
    for i in range(len(a)):
        out[i] = -a[i]
    return out


def best_by_max(a, floor):
    best = floor
    for x in a:
        best = max(best, x)
    return best


def lowest_or(a, start):
    low = start
    for x in a:
        low = min(x, low)
    return low


def first_true(a, fallback):
    found = fallback
    for x in a:
        found = found or x
    return found


def chosen(a, k):
    out = 0.0
    for i in range(k):
        out = a[i] if a[i] > out else out
    return out


# ---- float32, int32 and uint8: NumPy computes with these its own way

def brightness(image):
    t = 0
    for row in image:
        for v in row:
            t += int(v)
    return t / image.size


def threshold(image, level):
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            image[i, j] = 255 if image[i, j] > level else 0


def saturating_add(image, more):
    for i in range(len(image)):
        v = int(image[i]) + more
        image[i] = 255 if v > 255 else v


def softmax(logits):
    top = max(logits)
    out = np.zeros_like(logits)
    total = 0.0
    for i in range(len(logits)):
        out[i] = math.exp(logits[i] - top)
        total += out[i]
    for i in range(len(logits)):
        out[i] = out[i] / total
    return out


def running_mean(a):
    out = np.empty_like(a)
    t = 0.0
    for i in range(len(a)):
        t += a[i]
        out[i] = t / (i + 1)
    return out


def tenth_steps(a):
    t = 0.0
    for x in a:
        t = t * 0.1 + x
    return t


def weighted(a, w):
    t = 0.0
    for i in range(len(a)):
        t += a[i] * w
    return t


def wrap_add(a):
    t = a[0]
    for i in range(1, len(a)):
        t = t + a[i]
    return t


def viterbi(emissions, transitions):
    """The best path through a lattice of scores: one tag for every step."""
    steps, tags = emissions.shape
    score = np.zeros((steps, tags), dtype=np.float32)
    back = np.zeros((steps, tags), dtype=np.int64)
    for t in range(tags):
        score[0, t] = emissions[0, t]
    for s in range(1, steps):
        for t in range(tags):
            best = score[s - 1, 0] + transitions[0, t]
            best_from = 0
            for p in range(1, tags):
                candidate = score[s - 1, p] + transitions[p, t]
                if candidate > best:
                    best = candidate
                    best_from = p
            score[s, t] = best + emissions[s, t]
            back[s, t] = best_from
    path = np.zeros(steps, dtype=np.int64)
    last = 0
    for t in range(1, tags):
        if score[steps - 1, t] > score[steps - 1, last]:
            last = t
    path[steps - 1] = last
    for s in range(steps - 1, 0, -1):
        last = back[s, last]
        path[s - 1] = last
    return path


# ---- two dimensions: the corners of indexing

def corner(g, i, j):
    return g[i, j]


def corner_rows(g, i, j):
    row = g[i]
    return row[j] + len(row) + g.shape[0] + len(g) + g.size


def put_corner(g, i, j, value):
    g[i][j] = value
    g[i, j] += 1
