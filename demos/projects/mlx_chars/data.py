"""Turning text into training data for a character model, as loops that fill NumPy arrays: the part
of this project Party can compile."""
import numpy as np


def encode(text: str):
    """One id for each character: 1 to 95 for the printable ones, 0 for every other."""
    ids = np.zeros(len(text), dtype=np.int64)
    for i, ch in enumerate(text):
        code = ord(ch)
        if 32 <= code < 127:
            ids[i] = code - 31
    return ids


def windows(ids, context, stride):
    """A row for every stretch of context + 1 ids, `stride` apart: `context` characters to read and
    the one to predict."""
    rows = (len(ids) - context + stride - 1) // stride
    table = np.zeros((rows, context + 1), dtype=np.int64)
    for r in range(rows):
        start = r * stride
        for k in range(context + 1):
            table[r, k] = ids[start + k]
    return table


def shuffled(count, seed):
    """The numbers 0 to count - 1 in an order that depends only on the seed."""
    order = np.zeros(count, dtype=np.int64)
    for i in range(count):
        order[i] = i
    state = seed
    for i in range(count - 1, 0, -1):
        state = (state * 1103515245 + 12345) % 2147483648
        j = state % (i + 1)
        kept = order[i]
        order[i] = order[j]
        order[j] = kept
    return order


def reordered(table, order):
    """The rows of a table in another order."""
    out = np.zeros_like(table)
    for r in range(len(order)):
        source = order[r]
        for k in range(table.shape[1]):
            out[r, k] = table[source, k]
    return out


def pair_counts(ids, vocabulary):
    """How often each character follows each other one."""
    counts = np.zeros((vocabulary, vocabulary), dtype=np.int64)
    for i in range(len(ids) - 1):
        counts[ids[i], ids[i + 1]] += 1
    return counts
