#!/usr/bin/env python3
"""How fast party.torch is beside PyTorch: the same program, the same seed, each library in a
process of its own. Run it with a Python that has PyTorch:

    path/to/python tests/torch/measure.py [--json] [name ...]

Each line is the time of one step, the best of several rounds. PyTorch is measured with the
number of threads it picks itself and with one, and the better of the two is what counts.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def gpt(torch, dim, heads, layers, block, batch, vocab=65):
    """A small GPT as everyone writes it, one training step: forward, backward, AdamW."""
    nn, F = torch.nn, torch.nn.functional

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
            self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

        def forward(self, x):
            B, T, C = x.shape
            q, k, v = (y.view(B, T, heads, C // heads).transpose(1, 2) for y in self.qkv(self.ln1(x)).split(C, dim=2))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.out(y.transpose(1, 2).contiguous().view(B, T, C))
            return x + self.mlp(self.ln2(x))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(block, dim)
            self.blocks = nn.Sequential(*[Block() for _ in range(layers)])
            self.ln, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab, bias=False)

        def forward(self, idx):
            return self.head(self.ln(self.blocks(self.tok(idx) + self.pos(torch.arange(idx.shape[1])))))

    torch.manual_seed(1)
    model = GPT()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    data = torch.randint(0, vocab, (batch, block + 1))

    def step():
        logits = model(data[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab), data[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss

    def write():
        with torch.no_grad():
            return model(data[:1, :-1])[0, -1].argmax()
    return step, write


def mlp(torch, sizes, batch):
    nn, F = torch.nn, torch.nn.functional
    torch.manual_seed(1)
    parts = []
    for a, b in zip(sizes, sizes[1:]):
        parts += [nn.Linear(a, b), nn.ReLU()]
    model = nn.Sequential(*parts[:-1])
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    x, y = torch.randn(batch, sizes[0]), torch.randint(0, sizes[-1], (batch,))

    def step():
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss
    return step


def pictures(torch, batch, size, channels):
    """A small network for pictures, one training step: convolutions, batch norm, pooling, Adam."""
    nn, F = torch.nn, torch.nn.functional
    torch.manual_seed(1)
    c = channels
    model = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(c, 2 * c, 3, padding=1), nn.BatchNorm2d(2 * c), nn.ReLU(),
                          nn.MaxPool2d(2), nn.Flatten(), nn.Linear(2 * c * (size // 4) ** 2, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, y = torch.randn(batch, 1, size, size), torch.randint(0, 10, (batch,))

    def step():
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss
    return step


def lstm(torch, width, batch, length):
    """An LSTM that learns to write, one training step."""
    nn, F = torch.nn, torch.nn.functional
    torch.manual_seed(1)
    emb, rnn, head = nn.Embedding(65, width), nn.LSTM(width, width, batch_first=True), nn.Linear(width, 65)
    params = [p for m in (emb, rnn, head) for p in m.parameters()]
    opt = torch.optim.Adam(params, lr=1e-3)
    data = torch.randint(0, 65, (batch, length + 1))

    def step():
        y, _ = rnn(emb(data[:, :-1]))
        loss = F.cross_entropy(head(y).reshape(-1, 65), data[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss
    return step


def programs(torch):
    """name -> (how to build it, how many steps make a round)"""
    r = lambda *s: torch.randn(*s)

    def op(fn, *sizes):
        def make():
            torch.manual_seed(1)
            xs = [r(*s) for s in sizes]
            return lambda: fn(*xs)
        return make
    F = torch.nn.functional
    return {
        "GPT step, 64 wide, 2 layers, 4 x 32 tokens": (lambda: gpt(torch, 64, 4, 2, 32, 4)[0], 10),
        "GPT step, 128 wide, 4 layers, 12 x 64 tokens": (lambda: gpt(torch, 128, 4, 4, 64, 12)[0], 5),
        "GPT step, 384 wide, 6 layers, 16 x 128 tokens": (lambda: gpt(torch, 384, 6, 6, 128, 16)[0], 1),
        "GPT next token, 128 wide, 4 layers, 64 tokens": (lambda: gpt(torch, 128, 4, 4, 64, 12)[1], 20),
        "MLP step, 10-32-32-3, 16 rows": (lambda: mlp(torch, [10, 32, 32, 3], 16), 50),
        "MLP step, 784-256-128-10, 64 rows": (lambda: mlp(torch, [784, 256, 128, 10], 64), 20),
        "pictures step, 16 of 28 x 28, 8 channels": (lambda: pictures(torch, 16, 28, 8), 5),
        "pictures step, 32 of 32 x 32, 32 channels": (lambda: pictures(torch, 32, 32, 32), 2),
        "LSTM step, 64 wide, 8 x 32 tokens": (lambda: lstm(torch, 64, 8, 32), 5),
        "a + b, 16 numbers": (op(lambda a, b: a + b, (16,), (16,)), 5000),
        "a + b, 1,000 numbers": (op(lambda a, b: a + b, (1000,), (1000,)), 5000),
        "a + b, 100,000 numbers": (op(lambda a, b: a + b, (100000,), (100000,)), 500),
        "a * 2.5 + 1, 1,000 numbers": (op(lambda a: a * 2.5 + 1, (1000,)), 5000),
        "exp(a), 1,000 numbers": (op(torch.exp, (1000,)), 5000),
        "a.sum(), 100,000 numbers": (op(lambda a: a.sum(), (100000,)), 500),
        "a @ b, 16 x 16": (op(lambda a, b: a @ b, (16, 16), (16, 16)), 5000),
        "a @ b, 256 x 256": (op(lambda a, b: a @ b, (256, 256), (256, 256)), 100),
        "softmax, 64 x 64": (op(lambda a: torch.softmax(a, -1), (64, 64)), 1000),
        "layer_norm, 64 x 128": (op(lambda a: F.layer_norm(a, (128,)), (64, 128)), 1000),
        "gelu, 8,192 numbers": (op(F.gelu, (64, 128)), 500),
        "a[10:20, ::2]": (op(lambda a: a[10:20, ::2], (64, 64)), 5000),
        "view, transpose": (op(lambda a: a.view(8, 8, 64).transpose(0, 1), (64, 64)), 5000),
    }


def child(which, threads, wanted):
    sys.path.insert(0, ROOT)
    if which == "torch":
        import torch
        if threads:
            torch.set_num_threads(threads)
    else:
        import party.torch as torch
    out = {}
    for name, (make, count) in programs(torch).items():
        if wanted and not any(w in name for w in wanted):
            continue
        step = make()
        for _ in range(3):
            last = step()
        best, until = float("inf"), time.perf_counter() + 1.2
        while time.perf_counter() < until:
            t = time.perf_counter()
            for _ in range(count):
                last = step()
            best = min(best, (time.perf_counter() - t) / count)
        out[name] = best * 1e6
    print(json.dumps(out))


def main():
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")]
    results = {}
    for label, which, threads in (("torch", "torch", 0), ("torch, 1 thread", "torch", 1), ("party", "party", 0)):
        r = subprocess.run([sys.executable, __file__, "--child", which, str(threads)] + wanted, capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr[-3000:])
        results[label] = json.loads(r.stdout)
    rows = []
    print(f"{'':48}{'PyTorch':>12}{'1 thread':>12}{'party.torch':>13}   PyTorch/party")
    for name in results["party"]:
        a, b, c = (results[k][name] for k in ("torch", "torch, 1 thread", "party"))
        rows.append({"what": name, "torch_us": round(a, 2), "torch_one_us": round(b, 2), "party_us": round(c, 2)})
        print(f"{name:48}{a:10.1f}µs{b:10.1f}µs{c:11.1f}µs   {min(a, b) / c:.2f}x")
    if "--json" in sys.argv:
        with open(os.path.join(HERE, "results.json"), "w") as f:
            json.dump({"python": sys.version.split()[0], "rows": rows}, f, indent=1)


if __name__ == "__main__":
    if "--child" in sys.argv:
        at = sys.argv.index("--child")
        child(sys.argv[at + 1], int(sys.argv[at + 2]), sys.argv[at + 3:])
    else:
        main()
