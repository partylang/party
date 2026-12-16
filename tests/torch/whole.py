#!/usr/bin/env python3
"""Whole pieces of PyTorch programs, run by PyTorch and by party.torch from the same seed: every
layer (its first weights, its output, its gradients, training and evaluating), every loss,
every optimizer and learning-rate schedule, and small networks trained for some steps.

    path/to/python tests/torch/whole.py [-v] [word ...]

"Identical" is every bit of everything that comes out; "to rounding" is within 1e-5 of the
largest number in it (1e-4 after training); anything else is different.
"""
import ctypes
import os
import sys
import traceback
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
warnings.simplefilter("ignore")

import torch as real
import party.torch as mine

VERBOSE = "-v" in sys.argv
ONLY = [a for a in sys.argv[1:] if not a.startswith("-")]
for torch in (real, mine):
    torch.set_num_threads(1)       # how a long sum is split among threads shows in its last bit

LAYERS = """
Linear(7, 5) : 4 7 | Linear(7, 5, bias=False) : 2 3 7 | Bilinear(4, 5, 3) : 6 4 ; 6 5 | Identity() : 3 4 | Flatten() : 2 3 4 | Unflatten(1, (2, 3)) : 4 6
ReLU() : 5 6 | ReLU6() : 5 6 | LeakyReLU(0.1) : 5 6 | ELU() : 5 6 | SELU() : 5 6 | CELU() : 5 6 | GELU() : 5 6 | GELU(approximate="tanh") : 5 6 | SiLU() : 5 6 | Mish() : 5 6 | Softplus() : 5 6 | Softsign() : 5 6
Hardtanh() : 5 6 | Hardswish() : 5 6 | Hardsigmoid() : 5 6 | Hardshrink() : 5 6 | Softshrink() : 5 6 | Tanhshrink() : 5 6 | Threshold(0.1, 2.0) : 5 6 | PReLU() : 5 6 | RReLU() : 5 6 | GLU() : 5 6 | LogSigmoid() : 5 6 | Sigmoid() : 5 6 | Tanh() : 5 6
Softmax(dim=-1) : 5 6 | Softmax(dim=0) : 5 6 | LogSoftmax(dim=1) : 5 6 | Softmin(dim=1) : 5 6 | Softmax2d() : 2 3 4 4
Dropout(0.3) : 20 30 | Dropout1d(0.3) : 4 5 6 | Dropout2d(0.3) : 4 5 6 6 | AlphaDropout(0.2) : 20 30 | FeatureAlphaDropout(0.2) : 4 5 6
LayerNorm(6) : 5 6 | LayerNorm((4, 6)) : 3 4 6 | LayerNorm(6, elementwise_affine=False) : 5 6 | LayerNorm(128) : 12 128 | RMSNorm(6) : 5 6 | BatchNorm1d(6) : 8 6 | BatchNorm1d(6) : 8 6 5 | BatchNorm2d(3) : 4 3 5 5 | BatchNorm3d(2) : 3 2 4 4 4 | GroupNorm(2, 6) : 3 6 5 | InstanceNorm1d(3) : 2 3 8 | InstanceNorm2d(3, affine=True) : 2 3 5 5 | LocalResponseNorm(2) : 2 5 4 4
Conv1d(3, 5, 3) : 2 3 12 | Conv1d(4, 6, 3, stride=2, padding=1, groups=2) : 2 4 12 | Conv2d(3, 8, 3) : 2 3 10 10 | Conv2d(3, 6, 3, stride=2, padding=1) : 2 3 11 11 | Conv2d(4, 4, 3, padding=1, groups=4, bias=False) : 2 4 8 8 | Conv2d(2, 3, (3, 2), dilation=2, padding="same", padding_mode="zeros") : 1 2 9 9 | Conv2d(2, 3, 3, padding=1, padding_mode="reflect") : 1 2 7 7 | Conv3d(2, 3, 2) : 1 2 5 5 5
ConvTranspose1d(4, 3, 3, stride=2) : 2 4 6 | ConvTranspose2d(3, 2, 3, stride=2, padding=1, output_padding=1) : 2 3 5 5 | ConvTranspose3d(2, 2, 2) : 1 2 3 3 3 | Unfold(2) : 2 3 5 5 | Fold((4, 4), 2) : 2 12 9
MaxPool1d(2) : 2 3 8 | MaxPool2d(2) : 2 3 8 8 | MaxPool2d(3, stride=2, padding=1) : 2 3 9 9 | AvgPool1d(2) : 2 3 8 | AvgPool2d(2) : 2 3 8 8 | AvgPool2d(3, stride=1, padding=1) : 2 3 6 6 | AdaptiveAvgPool1d(3) : 2 3 8 | AdaptiveAvgPool2d(1) : 2 3 7 7 | AdaptiveAvgPool2d((3, 2)) : 2 3 7 7 | AdaptiveMaxPool2d(2) : 2 3 7 7 | LPPool2d(2, 2) : 2 3 6 6 | MaxPool3d(2) : 1 2 4 4 4
ZeroPad2d(1) : 1 2 3 3 | ReflectionPad1d(2) : 1 2 6 | ReplicationPad2d(1) : 1 2 3 3 | CircularPad1d(2) : 1 2 6 | ConstantPad1d(1, 3.5) : 1 2 6 | Upsample(scale_factor=2) : 1 2 3 3 | Upsample(scale_factor=2, mode="bilinear") : 1 2 4 4 | Upsample(size=(7, 5), mode="bicubic") : 1 2 4 4 | PixelShuffle(2) : 1 8 3 3 | PixelUnshuffle(2) : 1 2 4 4 | ChannelShuffle(2) : 1 4 3 3
CosineSimilarity() : 4 6 ; 4 6 | PairwiseDistance() : 4 6 ; 4 6 | RNN(5, 7) : 6 2 5 | RNN(5, 7, num_layers=2, bidirectional=True, batch_first=True) : 2 6 5 | LSTM(5, 7) : 6 2 5 | LSTM(5, 7, num_layers=2, batch_first=True) : 2 6 5 | GRU(5, 7) : 6 2 5 | GRU(5, 4, bidirectional=True) : 6 2 5 | RNNCell(5, 7) : 3 5 | LSTMCell(5, 7) : 3 5 | GRUCell(5, 7) : 3 5
MultiheadAttention(8, 2) : 5 2 8 ; 5 2 8 ; 5 2 8 | MultiheadAttention(8, 2, batch_first=True) : 2 5 8 ; 2 5 8 ; 2 5 8 | TransformerEncoderLayer(8, 2, 16, dropout=0.0) : 5 2 8 | TransformerEncoderLayer(8, 2, 16, dropout=0.1, batch_first=True, activation="gelu") : 2 5 8 | TransformerDecoderLayer(8, 2, 16, dropout=0.0) : 5 2 8 ; 4 2 8 | Transformer(8, 2, 1, 1, 16, dropout=0.0) : 5 2 8 ; 4 2 8
Sequential(nn.Linear(6, 9), nn.ReLU(), nn.Linear(9, 4)) : 3 6 | Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(36, 5)) : 3 1 8 8
"""
LOSSES = """
mse_loss(a, b) | l1_loss(a, b) | smooth_l1_loss(a, b) | huber_loss(a, b) | cross_entropy(a, t) | cross_entropy(a, t, reduction="sum") | cross_entropy(a, t, reduction="none") | cross_entropy(a, t, label_smoothing=0.1) | cross_entropy(a, t, weight=w) | cross_entropy(a, t, ignore_index=2)
cross_entropy(a, p) | cross_entropy(big, tbig) | nll_loss(F.log_softmax(a, 1), t) | binary_cross_entropy(torch.sigmoid(a), p) | binary_cross_entropy_with_logits(a, p) | binary_cross_entropy_with_logits(a, p, pos_weight=w) | kl_div(F.log_softmax(a, 1), p) | kl_div(F.log_softmax(a, 1), p, reduction="batchmean")
poisson_nll_loss(a, p) | gaussian_nll_loss(a, b, p + 0.1) | hinge_embedding_loss(a, s) | soft_margin_loss(a, s) | margin_ranking_loss(a, b, s) | cosine_embedding_loss(a, b, s[:, 0]) | triplet_margin_loss(a, b, c) | multi_margin_loss(a, t) | multilabel_soft_margin_loss(a, (s > 0).float())
scaled_dot_product_attention(q, q, q, is_causal=True) | scaled_dot_product_attention(q, q, q) | scaled_dot_product_attention(q, q, q, attn_mask=torch.ones(6, 6, dtype=torch.bool).tril()) | embedding(t, a) | one_hot(t, 7) | normalize(a) | pad(a, (1, 2)) | gumbel_softmax(a) | interpolate(q, scale_factor=2) | grid_sample(q, torch.zeros(2, 3, 3, 2) + 0.2) | cosine_similarity(a, b) | pdist(a) | local_response_norm(q, 2) | logsigmoid(a) | softplus(a, 2)
"""
OPTIMIZERS = """
SGD(p, lr=0.1) | SGD(p, lr=0.1, momentum=0.9) | SGD(p, lr=0.1, momentum=0.9, nesterov=True, weight_decay=0.01) | Adam(p, lr=0.01) | Adam(p, lr=0.01, weight_decay=0.1, amsgrad=True) | AdamW(p, lr=0.01) | AdamW(p, lr=0.01, betas=(0.8, 0.95), maximize=True) | Adamax(p) | NAdam(p) | RAdam(p) | Adagrad(p) | Adadelta(p) | RMSprop(p) | RMSprop(p, centered=True, momentum=0.5) | Rprop(p) | ASGD(p) | LBFGS(p, max_iter=4)
"""
SCHEDULES = """
StepLR(o, 3) | MultiStepLR(o, [2, 5]) | ExponentialLR(o, 0.9) | CosineAnnealingLR(o, 8) | LinearLR(o) | OneCycleLR(o, 0.1, total_steps=12) | CosineAnnealingWarmRestarts(o, 4) | LambdaLR(o, lambda e: 0.95 ** e) | CyclicLR(o, 0.01, 0.1, step_size_up=3)
"""


def parts(x, torch):
    """Every number in a result, as (dtype, shape, bytes, the numbers as floats)."""
    if isinstance(x, torch.Tensor):
        d = x.detach()
        if torch is real:
            d = d.contiguous()
            raw = ctypes.string_at(d.data_ptr(), d.nbytes) if d.numel() else b""
        else:
            raw = d._a.tobytes()
        return [(str(x.dtype)[6:], tuple(x.shape), raw)]
    if isinstance(x, (tuple, list)):
        return [p for v in x for p in parts(v, torch)]
    if isinstance(x, dict):
        return [p for v in x.values() for p in parts(v, torch)]
    return [] if x is None else [("value", repr(x), b"")]


def compare(r, m, near):
    if len(r) != len(m):
        return f"{len(r)} results, party {len(m)}"
    worst = 0.0
    for i, (a, b) in enumerate(zip(r, m)):
        if a == b:
            continue
        if a[:2] != b[:2]:
            return f"result {i}: PyTorch {a[0]} {a[1]}, party {b[0]} {b[1]}"
        x, y = (real.frombuffer(bytearray(z[2]), dtype=getattr(real, z[0])) for z in (a, b))
        if not x.is_floating_point():
            return f"result {i}: whole numbers differ"
        if not real.equal(x.isnan(), y.isnan()) or not real.equal(x.isinf(), y.isinf()):
            return f"result {i}: not-a-number or infinity in other places"
        x, y = x.nan_to_num(0, 0, 0).double(), y.nan_to_num(0, 0, 0).double()
        gap = float((x - y).abs().max()) / max(float(x.abs().max()), 1e-3)
        if gap > near:
            return f"result {i} {a[1]}: {gap:.2e} apart"
        worst = max(worst, gap)
    return worst


totals = {}


def case(group, what, program, near=1e-5):
    if ONLY and not any(w in what or w in group for w in ONLY):
        return
    tally = totals.setdefault(group, [0, 0, 0])
    got = []
    for torch in (real, mine):
        torch.manual_seed(3)
        try:
            got.append(parts(program(torch), torch))
        except Exception as e:
            got.append(e)
            if torch is mine and VERBOSE:
                traceback.print_exc(limit=-4)
    if isinstance(got[0], Exception) or isinstance(got[1], Exception):
        said = "same" if isinstance(got[0], Exception) and type(got[0]).__name__ == type(got[1]).__name__ else f"{type(got[0]).__name__ if isinstance(got[0], Exception) else 'PyTorch answered'} | party {type(got[1]).__name__}: {str(got[1])[:200]}"
    else:
        said = compare(*got, near)
    if said in (0.0, "same"):
        tally[0] += 1
    elif isinstance(said, float):
        tally[1] += 1
        if VERBOSE:
            print(f"to rounding [{group}] {what}: {said:.1e}")
    else:
        tally[2] += 1
        print(f"DIFFERENT [{group}] {what}: {said}")


def split(text):
    return [c.strip() for line in text.strip().splitlines() for c in line.split(" | ")]


def floats(x, torch):
    return [x] if isinstance(x, torch.Tensor) and x.is_floating_point() and x.requires_grad else [y for v in x for y in floats(v, torch)] if isinstance(x, (tuple, list)) else []


for line in split(LAYERS):
    maker, _, shapes = line.rpartition(" : ")
    sizes = [tuple(int(n) for n in s.split()) for s in shapes.split(" ; ")]
    for training in (True, False):
        def layer(torch, training=training):
            m = eval(("nn." if not maker.startswith("nn.") else "") + maker, {"nn": torch.nn})
            m.train(training)
            xs = [torch.randn(*s).requires_grad_() for s in sizes]
            out = m(*xs)
            total = sum((y * torch.linspace(-1, 2, y.numel()).reshape(tuple(y.shape)) + y * y * y).sum() for y in floats(out, torch))
            if not isinstance(total, int):
                total.backward()
            return [dict(m.named_parameters()), dict(m.named_buffers()), out, [x.grad for x in xs], [p.grad for p in m.parameters()], repr(m)]
        case("layers, training" if training else "layers, evaluating", maker, layer)

for line in split(LOSSES):
    def loss(torch):
        F = torch.nn.functional
        env = {"torch": torch, "F": F, "a": torch.randn(6, 4).requires_grad_(), "b": torch.randn(6, 4).requires_grad_(), "c": torch.randn(6, 4).requires_grad_(), "t": torch.randint(0, 4, (6,)),
               "p": torch.rand(6, 4), "w": torch.rand(4) + 0.5, "s": torch.randint(0, 2, (6, 4)).float() * 2 - 1, "q": torch.randn(2, 3, 6, 8).requires_grad_(), "big": torch.randn(200, 65).requires_grad_(), "tbig": torch.randint(0, 65, (200,))}
        out = eval("F." + line, env)
        if out.requires_grad:
            (out * out).sum().backward()
        return [out] + [env[n].grad for n in ("a", "b", "c", "q", "big")]
    case("losses and functions", line, loss)

for line in split(OPTIMIZERS):
    def train(torch):
        nn = torch.nn
        model = nn.Sequential(nn.Linear(5, 8), nn.ReLU(), nn.Linear(8, 3))
        x, y = torch.randn(16, 5), torch.randn(16, 3)
        o = eval("torch.optim." + line, {"torch": torch, "p": list(model.parameters())})

        def closure():
            o.zero_grad()
            loss = ((model(x) - y) ** 2).mean()
            loss.backward()
            return loss
        losses = [o.step(closure).detach() for _ in range(10)]
        return losses + [p.detach() for p in model.parameters()]
    case("optimizers, 10 steps", line, train, 1e-4)

for line in split(SCHEDULES):
    def schedule(torch):
        p = torch.nn.Parameter(torch.ones(3))
        o = torch.optim.SGD([p], lr=0.1, momentum=0.9)
        s = eval("torch.optim.lr_scheduler." + line, {"torch": torch, "o": o})
        out = []
        for _ in range(10):
            (p * p).sum().backward()
            o.step()
            s.step()
            out.append(repr(s.get_last_lr()))
        return out + [p.detach()]
    case("learning-rate schedules", line, schedule)


def gpt(torch):
    sys.path.insert(0, os.path.join(ROOT, "tests", "torch"))
    import measure
    step, write = measure.gpt(torch, 32, 4, 2, 16, 4)
    return [step().detach() for _ in range(8)] + [write()]


def pictures(torch):
    nn = torch.nn
    model = nn.Sequential(nn.Conv2d(1, 6, 3, padding=1), nn.BatchNorm2d(6), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(6, 8, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Dropout(0.2), nn.Linear(32, 10))
    o = torch.optim.Adam(model.parameters(), lr=0.01)
    x, y = torch.randn(8, 1, 12, 12), torch.randint(0, 10, (8,))
    out = []
    for _ in range(6):
        loss = nn.functional.cross_entropy(model(x), y)
        o.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        o.step()
        out.append(loss.detach())
    return out


def loader(torch):
    d = torch.utils.data
    x, y = torch.randn(20, 3), torch.arange(20)
    a, b = d.random_split(d.TensorDataset(x, y), [15, 5])
    return [batch for _ in range(2) for batch in d.DataLoader(a, batch_size=4, shuffle=True)] + list(d.DataLoader(b, batch_size=2))


def writer(torch):
    nn = torch.nn
    emb, rnn, head = nn.Embedding(20, 12), nn.LSTM(12, 16, batch_first=True), nn.Linear(16, 20)
    params = [p for m in (emb, rnn, head) for p in m.parameters()]
    o = torch.optim.RMSprop(params, lr=0.005)
    x = torch.randint(0, 20, (4, 11))
    out = []
    for _ in range(6):
        y, _ = rnn(emb(x[:, :-1]))
        loss = nn.functional.cross_entropy(head(y).reshape(-1, 20), x[:, 1:].reshape(-1))
        o.zero_grad()
        loss.backward()
        o.step()
        out.append(loss.detach())
    return out


for name, program in (("a GPT, 8 steps", gpt), ("a network for pictures, 6 steps", pictures), ("data loaders", loader), ("an LSTM that writes, 6 steps", writer)):
    case("whole programs", name, program, 1e-4)

for group, (a, b, c) in totals.items():
    print(f"{group:<26} identical {a:4d}   to rounding {b:4d}   different {c:4d}")
a, b, c = (sum(t[i] for t in totals.values()) for i in range(3))
print(f"{a + b + c} cases: {a} identical, {b} to rounding, {c} different")
sys.exit(1 if c else 0)
