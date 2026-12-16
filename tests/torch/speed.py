"""Single operations of party.torch and PyTorch timed side by side, one process, the best of several rounds.

Run with a Python that has PyTorch: python tests/torch/speed.py [--all]
Prints the rows that are not at least 1.1 times as fast, or with --all every row.
"""
import os
import sys
import timeit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch as R

import party.torch as M

PLAIN = [
    'x.topk(10)', 'x.gather(0,i)', 'x[i]', 'x[x>0.5]', 'T.cat([x,x])', 'T.stack([x,x],1)', 'x.std()', 'x.norm()', 'x.cumsum(0)', 'x.clamp(min=.5)',
    'x.max()', 'x.argmax()', 'x@x', 'x.sum()', 'x.mean()', 'x.softmax(-1)', 'x.relu()', 'x.abs()', 'x.sqrt()', 'x.sigmoid()', 'x.tanh()', 'x.log()',
    'x.argsort()', 'x.sort()', 'x.add_(1)', 'x.mul_(x)', 'x.clone()', 'x.to(T.float64)', 'T.zeros(n)', 'T.ones(n)', 'T.arange(n)', 'x>0.5',
    'T.where(x>.5,x,y)', 'x.masked_fill(x>.5,0.)', 'x.view(10,-1).sum(1)', 'x.view(-1,10).sum(0)', 'x.view(10,-1).t().contiguous()',
    'x.view(10,-1).max(1)', 'T.equal(x,x)', 'x+y', 'x*y+x', 'x/y', 'T.maximum(x,y)', 'x.any()', 'x.unique()', 'x.round()', 'x.pow(3)', 'x.pow(.5)',
    'x.floor()', 'x.tolist()', 'x.long()', 'x.repeat(3)', 'x.flip(0)', 'x.roll(1)', 'x.median()', 'x.cumprod(0)', 'x.var()', 'x.prod()']
RECORDED = [
    'x+y', 'x*y', 'x-y', 'x/y', 'x*2', 'x+1', '-x', 'x.exp()', 'x.tanh()', 'x.sigmoid()', 'x.relu()', 'x.log()', 'x.sqrt()', 'x**2', 'x.sum()',
    'x.mean()', 'x.sum(1)', 'x.mean(0)', 'x@w', 'x.view(40)', 'x.reshape(5,8)', 'x.t()', 'x.transpose(0,1)', 'x[0]', 'x[:,1:3]', 'x.unsqueeze(0)',
    'T.cat([x,y])', 'T.stack([x,y])', 'x.softmax(-1)', 'x.max()', 'x.max(1)', 'x.gather(1,i)', 'x.masked_fill(m,0.)', 'x.clamp(min=0)',
    'T.where(m,x,y)', 'F.linear(x,w2)', 'F.linear(x,w2,b)', 'F.layer_norm(x,(5,))', 'F.cross_entropy(x,t)', 'F.gelu(x)', 'F.dropout(x,.1)',
    'F.embedding(t,w2)', 'x.split(4)', 'x.permute(1,0)', 'x.std()', 'x.detach()', 'T.maximum(x,y)', 'x.abs()', 'x.pow(3)', 'x.expand(2,8,5)',
    'F.mse_loss(x,y)']


def timed(code, names, number, rounds):
    return min(timeit.repeat(code, globals=names, number=number, repeat=rounds)) / number * 1e6


def show(rows):
    ahead = sum(a >= b for a, b, _ in rows)
    for a, b, what in sorted(rows, key=lambda r: r[0] / r[1]):
        if "--all" in sys.argv or a / b < 1.1:
            print(f"{a / b:7.2f}x {a:10.2f} {b:10.2f} us  {what}")
    print(f"{ahead} of {len(rows)} at least as fast as PyTorch\n")


for n in (10, 1000, 50000, 1000000):
    rows = []
    for code in PLAIN:
        if n > 60000 and "list" in code:
            continue
        times = []
        for T in (R, M):
            T.manual_seed(0)
            times.append(timed(code, {"T": T, "x": T.rand(n), "y": T.rand(n), "i": T.randint(0, n, (n,)), "n": n}, max(1, 20000 // n), 9))
        rows.append((*times, code))
    print(f"{n} numbers: PyTorch, party.torch")
    show(rows)

rows = []
for code in RECORDED:
    times, back = [], []
    for T in (R, M):
        T.manual_seed(0)
        F = T.nn.functional
        leaf = lambda *s: T.rand(*s, requires_grad=True)
        names = {"T": T, "F": F, "x": leaf(8, 5), "y": leaf(8, 5), "w": leaf(5, 5), "w2": leaf(5, 5), "b": leaf(5), "i": T.zeros(8, 2, dtype=T.int64),
                 "m": T.rand(8, 5) > .5, "t": T.tensor([1, 2, 0, 1, 2, 3, 4, 0]), "Z": T.Tensor}
        times.append(timed(code, names, 1000, 5))
        z = eval(code, names)
        z = z[0] if isinstance(z, tuple) else z
        if z.grad_fn is not None:
            names["g"] = T.ones_like(z)
            back.append(timed(f"z = {code}; z = z[0] if type(z) is not Z else z; z.backward(g)", names, 1000, 5))
    rows.append((*times, code))
    if len(back) == 2:
        rows.append((*back, code + ", and backward"))
print("8 x 5 numbers, recorded for gradients: PyTorch, party.torch")
show(rows)
