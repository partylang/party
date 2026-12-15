"""Scoring what a sequence model wrote against what it should have written, as loops over arrays
of token ids: the part of this project Party can compile."""
import numpy as np


def collapse_into(ids, blank, out):
    """What a CTC model's frame-by-frame output says: repeats merged, blanks dropped. Written into
    `out`, an array the caller made; returns how many items it wrote."""
    used = 0
    previous = blank
    for token in ids:
        if token != previous and token != blank:
            out[used] = token
            used += 1
        previous = token
    return used


def edit_distance(reference, written):
    """The fewest insertions, deletions and substitutions that turn one sequence into the other."""
    n, m = len(reference), len(written)
    previous = list(range(m + 1))
    for i in range(1, n + 1):
        current = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == written[j - 1] else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
        previous = current
    return previous[m]
