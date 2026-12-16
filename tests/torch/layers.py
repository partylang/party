"""Convolutions, pooling, batch norm and recurrent layers with random options: party.torch against PyTorch.

Run with a Python that has PyTorch: python tests/torch/layers.py [how many of each]
Compares outputs, all gradients, running statistics and, for small ones, second derivatives.
"""
import os
import random
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
warnings.simplefilter("ignore")

import torch as R

import party.torch as M

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
pick = random.Random(5)
totals = {}


def flat(v):
    return [w for a in v for w in flat(a)] if isinstance(v, (list, tuple)) else [v]


def compare(name, what, run):
    """run(T) gives a list of tensors (or None)."""
    got = []
    for T in (R, M):
        T.manual_seed(3)
        try:
            got.append([None if t is None else (tuple(t.shape), str(t.dtype).split(".")[-1], flat(t.detach().tolist())) for t in run(T)])
        except Exception as e:
            got.append(f"{type(e).__name__}: {str(e)[:60]}")
    count = totals.setdefault(name, [0, 0, 0])
    a, b = got
    if isinstance(a, str) or isinstance(b, str):
        good = isinstance(a, str) and isinstance(b, str) and a.split(":")[0] == b.split(":")[0]
        count[0 if good else 2] += 1
        if not good:
            print("DIFFERENT", name, what, a if isinstance(a, str) else "fine", "|", b if isinstance(b, str) else "fine")
        return
    if a == b:
        count[0] += 1
        return
    worst = 0.0
    for p, q in zip(a, b):
        if p is None or q is None or p[:2] != q[:2]:
            worst = float("inf") if not (p is q) else worst
            continue
        top = max([abs(x) for x in p[2]] + [1e-3])
        worst = max([worst] + [abs(x - y) / top for x, y in zip(p[2], q[2])])
    limit = 3e-4 if "second" in what else 3e-5
    count[1 if worst <= limit else 2] += 1
    if worst > limit:
        print("DIFFERENT", name, what, f"{worst:.1e}", [p[0] if p else None for p in a], [q[0] if q else None for q in b])


def with_gradients(T, made, leaves, second):
    outs = made if isinstance(made, (list, tuple)) else [made]
    total = sum((o * T.randn(*o.shape, dtype=o.dtype)).sum() for o in outs)
    if not second:
        total.backward()
        return [*outs, *(t.grad for t in leaves)]
    grads = T.autograd.grad(total, leaves, create_graph=True, allow_unused=True)
    (sum((g ** 2).sum() for g in grads if g is not None) + sum((t * 0).sum() for t in leaves)).backward()     # (so that no gradient is missing, but zero)
    return [*outs, *grads, *(t.grad for t in leaves)]


for i in range(ROUNDS):
    n = pick.choice((1, 2, 2, 2))
    groups = pick.choice((1, 1, 2, 3))
    c, m = groups * pick.randint(1, 4), groups * pick.randint(1, 5)
    k, s, p, d = (tuple(pick.choice(o) for _ in range(n)) for o in ((1, 2, 3, 3, 5), (1, 1, 2, 3), (0, 0, 1, 2), (1, 1, 1, 2)))
    size = tuple(pick.randint(5, 14) for _ in range(n))
    N, bias, second = pick.choice((1, 2, 5, 17)), pick.random() < .7, i % 5 == 0
    off = pick.random() < .2

    def convolution(T):
        x = T.randn(N, c, *size).requires_grad_(not off)
        w = T.randn(m, c // groups, *k, requires_grad=True)
        b = T.randn(m, requires_grad=True) if bias else None
        y = getattr(T.nn.functional, f"conv{n}d")(x, w, b, s, p, d, groups)
        return with_gradients(T, y, [t for t in (x, w, b) if t is not None and t.requires_grad], second)
    compare("conv", f"{n}d N={N} c={c} m={m} size={size} k={k} s={s} p={p} d={d} g={groups} {'second' if second else ''}", convolution)

    q = tuple(pick.randrange(max(a, b)) for a, b in zip(s, d))

    def turned(T):
        x = T.randn(N, m, *size[:n], requires_grad=True)
        w = T.randn(m, c // groups, *k, requires_grad=True)
        b = T.randn(c, requires_grad=True) if bias else None
        y = getattr(T.nn.functional, f"conv_transpose{n}d")(x, w, b, s, p, q, groups, d)
        return with_gradients(T, y, [t for t in (x, w, b) if t is not None], second)
    compare("conv_transpose", f"{n}d N={N} c={c} m={m} size={size} k={k} s={s} p={p} q={q} d={d} g={groups} {'second' if second else ''}", turned)

    k, s = tuple(pick.choice((1, 2, 3, 5)) for _ in range(2)), tuple(pick.choice((1, 2, 3)) for _ in range(2))
    p, d, ceil = tuple(pick.randint(0, a // 2) for a in k), pick.choice((1, 1, 2)), pick.random() < .3
    shape = (N, c, pick.randint(6, 13), pick.randint(6, 13))[pick.random() < .15:]
    indices = pick.random() < .3

    def largest(T):
        x = T.randn(*shape, requires_grad=True)
        y = T.nn.functional.max_pool2d(x, k, s if i % 3 else None, p, d, ceil, indices)
        y, more = y if indices else (y, None)
        return with_gradients(T, y, [x], second) + [more]
    compare("max_pool2d", f"{shape} k={k} s={s} p={p} d={d} ceil={ceil}", largest)
    inside, by = pick.random() < .5, pick.choice((None, None, 3))

    def average(T):
        x = T.randn(*shape, requires_grad=True)
        return with_gradients(T, T.nn.functional.avg_pool2d(x, k, s, p, ceil, inside, by), [x], second)
    compare("avg_pool2d", f"{shape} k={k} s={s} p={p} ceil={ceil} {inside} {by}", average)
    out = pick.choice((1, (1, 1), (2, 3), 4))

    def mean(T):
        x = T.randn(*shape, requires_grad=True)
        return with_gradients(T, T.nn.functional.adaptive_avg_pool2d(x, out), [x], second)
    compare("adaptive_avg_pool2d", f"{shape} {out}", mean)

    shape = (pick.choice((2, 5, 40)), pick.randint(1, 9), *pick.choice(((), (), (7,), (6, 5))))
    affine, tracked, momentum, training = pick.random() < .8, pick.random() < .8, pick.choice((.1, .3, None)), pick.random() < .7

    def normed(T):
        layer = (T.nn.BatchNorm1d if len(shape) < 4 else T.nn.BatchNorm2d)(shape[1], affine=affine, track_running_stats=tracked, momentum=momentum)
        layer(T.randn(*shape))
        layer.train(training)
        x = T.randn(*shape, requires_grad=True)
        # (two numbers to a channel come out as 1 and -1 whatever they are: nothing to differentiate twice)
        return with_gradients(T, layer(x), [x, *layer.parameters()], second and x.numel() > 4 * shape[1]) + list(layer.buffers())
    compare("batch_norm", f"{shape} affine={affine} tracked={tracked} momentum={momentum} training={training} {'second' if second else ''}", normed)

    kind, width, layers = pick.choice(("LSTM", "LSTM", "GRU", "RNN")), pick.choice((1, 3, 16, 33)), pick.choice((1, 1, 2))
    both, first, bias, steps, batch = pick.random() < .3, pick.random() < .4, pick.random() < .8, pick.choice((1, 2, 9)), pick.choice((1, 4, 7))
    given, used, proj = pick.random() < .5, pick.randint(1, 7), 2 if kind == "LSTM" and width > 2 and pick.random() < .15 else 0
    more = {"nonlinearity": pick.choice(("tanh", "relu"))} if kind == "RNN" else {"proj_size": proj} if proj else {}

    def recurrent(T):
        layer = getattr(T.nn, kind)(5, width, layers, bias=bias, batch_first=first, bidirectional=both, **more)
        x = T.randn(*((batch, steps, 5) if first else (steps, batch, 5)), requires_grad=True)
        leaves = [x, *layer.parameters()]
        start = None
        if given:
            start = [T.randn(layers * (1 + both), batch, w, requires_grad=True) for w in (proj or width, width)[:1 + (kind == "LSTM")]]
            leaves += start
            start = tuple(start) if kind == "LSTM" else start[0]
        y, ends = layer(x, start)
        ends = list(ends) if kind == "LSTM" else [ends]
        outs = [t for j, t in enumerate([y, *ends]) if used >> j & 1] or [y]
        return with_gradients(T, outs, leaves, second)
    compare("recurrent", f"{kind} width={width} layers={layers} both={both} first={first} bias={bias} T={steps} B={batch} given={given} used={used} {more} {'second' if second else ''}", recurrent)

for name, (a, b, c) in totals.items():
    print(f"{name:22} identical {a:5}   to rounding {b:5}   different {c:4}")
a, b, c = (sum(v[i] for v in totals.values()) for i in range(3))
print(f"{a + b + c} cases: {a} identical, {b} to rounding, {c} different")
sys.exit(c != 0)
