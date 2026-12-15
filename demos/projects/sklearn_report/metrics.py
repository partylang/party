"""Evaluation of a classifier, written as loops over NumPy arrays: the part of this project Party can compile."""
import math

import numpy as np


def confusion(truth, guess, classes):
    """How often each true class was taken for each class."""
    table = np.zeros((classes, classes), dtype=np.int64)
    for t, g in zip(truth, guess):
        table[t, g] += 1
    return table


def top_k_accuracy(probabilities, truth, k):
    """The share of rows whose true class is among the k most probable."""
    hits = 0
    for i in range(probabilities.shape[0]):
        own = probabilities[i, truth[i]]
        higher = 0
        for c in range(probabilities.shape[1]):
            if probabilities[i, c] > own:
                higher += 1
        if higher < k:
            hits += 1
    return hits / probabilities.shape[0]


def calibration_error(confidence, correct, bins):
    """Expected calibration error: how far the confidence of the predictions is from how often they are right."""
    total = np.zeros(bins)
    right = np.zeros(bins)
    count = np.zeros(bins, dtype=np.int64)
    for c, ok in zip(confidence, correct):
        b = int(c * bins)
        if b == bins:
            b = bins - 1
        total[b] += c
        right[b] += ok
        count[b] += 1
    error = 0.0
    for b in range(bins):
        if count[b] > 0:
            error += abs(total[b] - right[b])
    return error / len(confidence)


def average_precision(order, relevant):
    """Average precision of a ranking: `order` lists the rows from the highest score down."""
    found = 0
    total = 0.0
    for rank in range(len(order)):
        if relevant[order[rank]] == 1:
            found += 1
            total += found / (rank + 1)
    if found == 0:
        return 0.0
    return total / found


def log_loss(probabilities, truth):
    """The mean of minus the logarithm of the probability given to the true class."""
    total = 0.0
    for i in range(probabilities.shape[0]):
        p = probabilities[i, truth[i]]
        if p < 1e-15:
            p = 1e-15
        total -= math.log(p)
    return total / probabilities.shape[0]
