"""Trains a small character model with MLX. Run it:  python train.py [characters] [steps]

data.py, plain Python loops that fill NumPy arrays, turns the text into ids,
cuts it into training rows and shuffles them. MLX trains on the result. Times go to stderr, what was
made and the loss to stdout.
"""
import sys
import time

import mlx.core as mx
import numpy as np
import mlx.nn as nn
import mlx.optimizers as optim

import data

WORDS = ("party compiles python straight to assembly and the loops that were slow are fast now so the "
         "model trains on rows made from text one character after another until it has seen them all").split()
CONTEXT, VOCABULARY = 12, 96


def text_of(characters):
    """Made-up text of about this many characters: the same every run."""
    parts, size, state = [], 0, 2026
    while size < characters:
        state = (state * 1103515245 + 12345) % 2147483648
        word = WORDS[state % len(WORDS)]
        parts.append(word)
        size += len(word) + 1
        if state % 17 == 0:
            parts.append("\n")
    return " ".join(parts)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY, 16)
        self.hidden = nn.Linear(16 * CONTEXT, 96)
        self.out = nn.Linear(96, VOCABULARY)

    def __call__(self, x):
        e = self.embed(x).reshape(x.shape[0], -1)
        return self.out(mx.tanh(self.hidden(e)))


def main():
    characters = int(sys.argv[1]) if len(sys.argv) > 1 else 1500000
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    began = time.perf_counter()
    text = text_of(characters)
    written = time.perf_counter()

    ids = data.encode(text)
    table = data.windows(ids, CONTEXT, 3)
    table = data.reordered(table, data.shuffled(table.shape[0], 7))
    pairs = data.pair_counts(ids, VOCABULARY)
    rows = table.shape[0]
    prepared = time.perf_counter()

    rows_of_ids = mx.array(table)
    mx.random.seed(3)
    model = Model()
    optimizer = optim.SGD(learning_rate=0.1)

    def loss_of(m, x, y):
        return nn.losses.cross_entropy(m(x), y, reduction="mean")

    step = nn.value_and_grad(model, loss_of)
    batch = 512
    loss = mx.array(0.0)
    for i in range(steps):
        at = (i * batch) % (rows - batch)
        part = rows_of_ids[at:at + batch]
        loss, grads = step(model, part[:, :CONTEXT], part[:, CONTEXT])
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
    done = time.perf_counter()
    print("characters:", len(text), "rows:", rows)
    print("first row:", table[0].tolist())
    print("checksum of the rows:", int((table * np.arange(1, CONTEXT + 2)).sum() % 1000000007))
    print("most common pair count:", int(pairs.max()))
    print("loss after %d steps: %.3f" % (steps, loss.item()))
    print("[stage] the text %.4f" % (written - began), file=sys.stderr)
    print("[stage] data: plain Python makes the training rows %.4f" % (prepared - written), file=sys.stderr)
    print("[stage] MLX: training %.4f" % (done - prepared), file=sys.stderr)


if __name__ == "__main__":
    main()
