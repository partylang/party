"""What happens to a transformer's output before it is an answer, written as loops over the
float32 arrays the model hands back: the part of this project Party can compile."""
import math

import numpy as np


def penalise_repeats(logits, seen, penalty):
    """Makes the tokens already written less likely: the repetition penalty, in place."""
    for token in seen:
        if logits[token] > 0:
            logits[token] = logits[token] / penalty
        else:
            logits[token] = logits[token] * penalty


def softmax(logits, temperature):
    """Probabilities from scores."""
    top = max(logits)
    out = np.zeros_like(logits)
    total = 0.0
    for i in range(len(logits)):
        out[i] = math.exp((logits[i] - top) / temperature)
        total += out[i]
    for i in range(len(logits)):
        out[i] = out[i] / total
    return out


def nucleus(probabilities, order, top_p):
    """How many of the most probable tokens it takes to reach `top_p` of the probability.
    `order` lists the tokens from the most probable down."""
    total = 0.0
    for rank in range(len(order)):
        total += probabilities[order[rank]]
        if total >= top_p:
            return rank + 1
    return len(order)


def pick(probabilities, order, kept, chance):
    """The token that a random number between 0 and 1 picks among the `kept` most probable ones."""
    mass = 0.0
    for rank in range(kept):
        mass += probabilities[order[rank]]
    reached = 0.0
    for rank in range(kept):
        reached += probabilities[order[rank]] / mass
        if reached >= chance:
            return order[rank]
    return order[kept - 1]


def viterbi(emissions, transitions):
    """The best sequence of tags for a sentence: one tag for every token, given the model's score
    for each tag at each token and a score for every pair of tags that follow each other."""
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


def align(cost, out):
    """Dynamic time warping: which token each audio frame belongs to, given what it costs to put
    every token with every frame. The answer for each frame is written into `out`; returns the
    cost of the whole alignment."""
    tokens, frames = cost.shape
    best = np.zeros((tokens + 1, frames + 1), dtype=np.float32)
    step = np.zeros((tokens + 1, frames + 1), dtype=np.int64)
    for i in range(1, tokens + 1):
        best[i, 0] = np.inf
    for j in range(1, frames + 1):
        best[0, j] = np.inf
    for i in range(1, tokens + 1):
        for j in range(1, frames + 1):
            diagonal = best[i - 1, j - 1]
            above = best[i - 1, j]
            left = best[i, j - 1]
            if diagonal <= above and diagonal <= left:
                lowest = diagonal
                step[i, j] = 0
            elif above <= left:
                lowest = above
                step[i, j] = 1
            else:
                lowest = left
                step[i, j] = 2
            best[i, j] = cost[i - 1, j - 1] + lowest
    i = tokens
    j = frames
    while i > 0 and j > 0:
        out[j - 1] = i - 1
        move = step[i, j]
        if move == 0:
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    return best[tokens, frames]
