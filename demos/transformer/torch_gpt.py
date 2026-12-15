"""The same transformer in PyTorch, for a reference time: same sizes, same text,
same number of steps, same way of writing (the whole window again for each new
token), 64-bit floats. The weights start from PyTorch's own random numbers, so
its losses and its text are not gpt.py's: this file is here for its times.

    python torch_gpt.py     # in an environment that has torch
"""
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as fn

import gpt


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(gpt.D)
        self.q = nn.Linear(gpt.D, gpt.D, bias=False)
        self.k = nn.Linear(gpt.D, gpt.D, bias=False)
        self.v = nn.Linear(gpt.D, gpt.D, bias=False)
        self.o = nn.Linear(gpt.D, gpt.D, bias=False)
        self.ln2 = nn.LayerNorm(gpt.D)
        self.w1 = nn.Linear(gpt.D, gpt.F)
        self.w2 = nn.Linear(gpt.F, gpt.D)

    def forward(self, h, mask):
        batch, rows, _ = h.shape
        a = self.ln1(h)
        heads = lambda x: x.view(batch, rows, gpt.H, gpt.DH).transpose(1, 2)
        scores = heads(self.q(a)) @ heads(self.k(a)).transpose(-1, -2) * gpt.SCALE
        scores = scores.masked_fill(mask[:rows, :rows], float("-inf"))
        ctx = (scores.softmax(-1) @ heads(self.v(a))).transpose(1, 2).reshape(batch, rows, gpt.D)
        h = h + self.o(ctx)
        return h + self.w2(torch.relu(self.w1(self.ln2(h))))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(gpt.V, gpt.D)
        self.wpe = nn.Embedding(gpt.T, gpt.D)
        self.blocks = nn.ModuleList([Block() for _ in range(gpt.L)])
        self.lnf = nn.LayerNorm(gpt.D)
        self.out = nn.Linear(gpt.D, gpt.V, bias=False)
        self.register_buffer("mask", torch.triu(torch.ones(gpt.T, gpt.T, dtype=torch.bool), 1))
        self.register_buffer("places", torch.arange(gpt.T))

    def forward(self, tokens):
        h = self.wte(tokens) + self.wpe(self.places[:tokens.shape[1]])
        for block in self.blocks:
            h = block(h, self.mask)
        return self.out(self.lnf(h))


def main():
    torch.manual_seed(20261215)
    torch.set_default_dtype(torch.float64)          # the same numbers as plain Python's floats
    index = {c: i for i, c in enumerate(gpt.CHARS)}
    data = torch.tensor([index[c] for c in gpt.TEXT])
    model = Model()
    weights = sum(p.numel() for p in model.parameters())
    print("a transformer of", weights, "weights, in PyTorch", torch.__version__, "on", torch.get_num_threads(), "threads")
    adam = torch.optim.Adam(model.parameters(), lr=gpt.RATE, betas=(0.9, 0.99))

    began = time.perf_counter()
    first = last = 0.0
    for step in range(gpt.STEPS):
        at = torch.randint(0, len(data) - gpt.T - 1, (gpt.BATCH,)).tolist()
        tokens = torch.stack([data[i:i + gpt.T] for i in at])
        targets = torch.stack([data[i + 1:i + gpt.T + 1] for i in at])
        for group in adam.param_groups:
            group["lr"] = gpt.RATE * (1.0 - step / gpt.STEPS * 0.9)
        loss = fn.cross_entropy(model(tokens).view(-1, gpt.V), targets.view(-1))
        adam.zero_grad()
        loss.backward()
        adam.step()
        last = loss.item()
        if step == 0:
            first = last
    trained = time.perf_counter() - began
    print("loss", round(first, 4), "at the start,", round(last, 4), "after", gpt.STEPS, "steps")

    out = [index[c] for c in "the snake "]
    began = time.perf_counter()
    with torch.no_grad():
        for _ in range(gpt.WRITE):
            window = torch.tensor([out[-gpt.T:]])
            share = model(window)[0, -1].softmax(-1) ** 2
            out.append(int(torch.multinomial(share, 1)))
    wrote = time.perf_counter() - began
    print("".join(gpt.CHARS[t] for t in out))
    print("training:", round(trained, 3), "s for", gpt.STEPS * gpt.BATCH * gpt.T, "tokens", file=sys.stderr)
    print("writing: ", round(wrote, 3), "s for", gpt.WRITE, "tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
