#!/usr/bin/env python3
"""party.torch against PyTorch: the same model with the same weights on the same
batch must give the same loss, the same gradient for every parameter, and the
same weights after steps of Adam, to rounding. Run it with a Python that has
PyTorch (demos/projects/.venvs/ has several once the matrix has run):

    path/to/python tests/torch/run.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import torch as real
import party.torch as mine

failures = 0


def check(ok, what, detail=""):
    global failures
    failures += not ok
    print("ok  " if ok else "FAIL", what, "" if ok else detail)


def flat(x):
    return [float(v) for v in (x.detach().reshape(-1).tolist() if isinstance(x, real.Tensor) else mine._core.data_of(x._h))]


def worst(a, b):
    a, b = flat(a), flat(b)
    if len(a) != len(b):
        return float("inf")
    return max((abs(x - y) / (1.0 + abs(x)) for x, y in zip(a, b)), default=0.0)


def model_of(torch, V=17, T=12, D=16, H=4, L=2):
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(D)
            self.q = nn.Linear(D, D, bias=False)
            self.k = nn.Linear(D, D, bias=False)
            self.v = nn.Linear(D, D, bias=False)
            self.o = nn.Linear(D, D)
            self.ln2 = nn.LayerNorm(D)
            self.w1 = nn.Linear(D, 4 * D)
            self.w2 = nn.Linear(4 * D, D)

        def forward(self, h, mask):
            batch, rows, _ = h.shape
            a = self.ln1(h)
            heads = lambda x: x.view(batch, rows, H, D // H).transpose(1, 2)
            scores = heads(self.q(a)) @ heads(self.k(a)).transpose(-1, -2) * 0.5
            scores = scores.masked_fill(mask[:rows, :rows], float("-inf"))
            ctx = (scores.softmax(-1) @ heads(self.v(a))).transpose(1, 2).reshape(batch, rows, D)
            h = h + self.o(ctx)
            return h + self.w2(torch.relu(self.w1(self.ln2(h))))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(V, D)
            self.wpe = nn.Embedding(T, D)
            self.blocks = nn.ModuleList([Block() for _ in range(L)])
            self.lnf = nn.LayerNorm(D)
            self.out = nn.Linear(D, V, bias=False)
            self.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1))
            self.register_buffer("places", torch.arange(T))

        def forward(self, tokens):
            h = self.wte(tokens) + self.wpe(self.places[:tokens.shape[1]])
            for block in self.blocks:
                h = block(h, self.mask)
            return self.out(self.lnf(h))

    return Model()


real.manual_seed(3)
real.set_default_dtype(real.float64)
theirs, ours = model_of(real), model_of(mine)
check([n for n, _ in theirs.named_parameters()] == [n for n, _ in ours.named_parameters()], "the modules find the same parameters, by the same names")
check(sum(p.numel() for p in theirs.parameters()) == sum(p.numel() for p in ours.parameters()), "... and as many numbers")
ours.load_state_dict({name: p.detach().tolist() for name, p in theirs.named_parameters()})

V, T, F = 17, 12, real.nn.functional
tokens = real.randint(0, V, (5, T))
targets = real.randint(0, V, (5, T))
mt, mg = mine.tensor(tokens.tolist()), mine.tensor(targets.tolist())
check(tuple(mt.shape) == (5, T) and mt.tolist() == tokens.tolist(), "a tensor from nested lists has the shape and the numbers")

out_real, out_mine = theirs(tokens), ours(mt)
check(tuple(out_mine.shape) == tuple(out_real.shape) and worst(out_real, out_mine) < 1e-10, "the forward pass gives the same scores", worst(out_real, out_mine))
loss_real = F.cross_entropy(out_real.view(-1, V), targets.view(-1))
loss_mine = mine.nn.functional.cross_entropy(out_mine.view(-1, V), mg.view(-1))
check(abs(loss_real.item() - loss_mine.item()) < 1e-10, "the same loss", (loss_real.item(), loss_mine.item()))
loss_real.backward()
loss_mine.backward()
grads_real, grads_mine = dict(theirs.named_parameters()), dict(ours.named_parameters())
bad = {name: worst(grads_real[name].grad, grads_mine[name].grad) for name in grads_real}
check(all(v < 1e-9 for v in bad.values()), f"the same gradient for each of {len(bad)} parameters", {k: v for k, v in bad.items() if v >= 1e-9})
check(mine._core.tape_length() == 0, "the tape is empty after backward()")

opt_real = real.optim.Adam(theirs.parameters(), lr=0.01, betas=(0.9, 0.99))
opt_mine = mine.optim.Adam(ours.parameters(), lr=0.01, betas=(0.9, 0.99))
for step in range(4):
    for group in opt_mine.param_groups:
        group["lr"] = 0.01 * (1 - step / 8)
    for group in opt_real.param_groups:
        group["lr"] = 0.01 * (1 - step / 8)
    a = F.cross_entropy(theirs(tokens).view(-1, V), targets.view(-1))
    b = mine.nn.functional.cross_entropy(ours(mt).view(-1, V), mg.view(-1))
    opt_real.zero_grad(); opt_mine.zero_grad()
    a.backward(); b.backward()
    opt_real.step(); opt_mine.step()
bad = {name: worst(p, dict(ours.named_parameters())[name]) for name, p in theirs.named_parameters()}
check(all(v < 1e-8 for v in bad.values()) and abs(a.item() - b.item()) < 1e-8, "the same weights and loss after four steps of Adam", (max(bad.values()), a.item(), b.item()))

# ---- the pieces, one at a time -------------------------------------------------
x = real.randn(3, 4, 5)
m = mine.tensor(x.tolist())
check(worst(x.transpose(0, 2), m.transpose(0, 2)) == 0 and tuple(m.transpose(0, 2).shape) == (5, 4, 3), "transpose")
check(worst(x.permute(1, 2, 0), m.permute(1, 2, 0)) == 0, "permute")
check(worst(x[1, :, 2:4], m[1, :, 2:4]) == 0 and tuple(m[1, :, 2:4].shape) == (4, 2), "an index and slices")
check(worst(x[-1, -1], m[-1, -1]) == 0 and worst(x[:, 1:3], m[:, 1:3]) == 0, "indexes from the end, a slice of the middle")
check(worst(x.softmax(-1), m.softmax(-1)) < 1e-12 and worst(x.softmax(0), m.softmax(0)) < 1e-12, "softmax along the last and along another dimension")
check(worst(x * 2.5 + 1 - x, m * 2.5 + 1 - m) < 1e-12 and worst(-x / 4, -m / 4) < 1e-12 and worst(x ** 3, m ** 3) < 1e-12, "arithmetic with numbers and tensors")
check(worst(x + x[0, 0], m + m[0, 0]) < 1e-12 and worst(x * x[1], m * m[1]) < 1e-12, "a tensor with one that has the shape of its last dimensions")
y = real.randn(3, 5, 2)
check(worst(x @ y, m @ mine.tensor(y.tolist())) < 1e-12, "@ of stacks of matrices")
check(worst(real.triu(real.ones(4, 4), 1), mine.triu(mine.ones(4, 4), 1)) == 0 and mine.arange(5).tolist() == [0, 1, 2, 3, 4], "triu, ones, arange")
check(worst(real.stack([x[0], x[1]]), mine.stack([m[0], m[1]])) == 0 and worst(x.reshape(4, -1), m.reshape(4, -1)) == 0, "stack, reshape with -1")
check(abs(x.sum().item() - m.sum().item()) < 1e-10 and abs(x.mean().item() - m.mean().item()) < 1e-10, "sum and mean")

# gradients through the pieces that the model does not use
xr = real.randn(4, 6, requires_grad=True)
xm = mine.tensor(xr.tolist(), requires_grad=True)
(xr[1:3, 2:5].transpose(0, 1) * 3.0 + 1.0).relu().sum().backward()
(xm[1:3, 2:5].transpose(0, 1) * 3.0 + 1.0).relu().sum().backward()
check(worst(xr.grad, xm.grad) < 1e-12, "gradients through slices, transpose, relu and sum")
with mine.no_grad():
    quiet = ours(mt)
check(mine._core.tape_length() == 0 and not quiet.requires_grad, "nothing is written down under no_grad()")
before = mine._core.alive()
for _ in range(20):
    mine.nn.functional.cross_entropy(ours(mt).view(-1, V), mg.view(-1)).backward()
    ours.zero_grad()
check(mine._core.alive() == before, "twenty more passes leave no tensor behind", (before, mine._core.alive()))
for what, call in (("a shape that does not broadcast", lambda: m + mine.ones(3, 4, 1)), ("division by a tensor", lambda: m / m), ("a slice with a step", lambda: m[::2])):
    try:
        call()
        check(False, f"{what} is refused")
    except NotImplementedError as e:
        check("party.torch does not have" in str(e), f"{what} is refused, and the error says so")
print(f"{failures} failed" if failures else "all passed")
sys.exit(1 if failures else 0)
