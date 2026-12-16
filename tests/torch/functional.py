#!/usr/bin/env python3
"""party/torch/nn/_functional.py against torch.nn.functional itself.

    PARTY_TORCH_ON=torch path/to/python tests/torch/functional.py [-v] [--seed=N] [name ...]

Every case runs both on the same inputs from the same seed. Values have to be
the same bytes (NaNs match NaNs), with the same dtype and shape, except for the
names in CLOSE, which say why not and how near they have to be. Where an input
wants a gradient the gradients are compared too, within GRADIENT (PyTorch works
them out by other steps). The random state afterwards, the tensors written in
place and the class of any error have to match as well.
"""
import importlib.util
import inspect
import math
import os
import sys
import warnings

os.environ["PARTY_TORCH_ON"] = "torch"
warnings.simplefilter("ignore")
import torch
import torch.nn.functional as real

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("_functional", os.path.join(ROOT, "party/torch/nn/_functional.py"))
mine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mine)

f32, f64, f16, i64 = torch.float32, torch.float64, torch.float16, torch.int64
INF, NAN = float("inf"), float("nan")
GRADIENT = {f32: 2e-5, f64: 1e-11, f16: 2e-2}

BLAS = "a matrix product inside is done by PyTorch in another order"
CLOSE = {}          # name -> (float32 tolerance, float64 tolerance, why)

results = {}        # name -> [passed, cases, exact values, value cases, exact gradients, gradient cases]
problems = []
only = [a for a in sys.argv[1:] if not a.startswith("-")]
verbose = "-v" in sys.argv
seed = next((int(a[7:]) for a in sys.argv if a.startswith("--seed=")), 0)
inputs = torch.Generator().manual_seed(seed)        # the inputs' own stream: the cases reseed the shared one


def close(names, single, double, why):
    for name in names.split():
        CLOSE[name] = (single, double, why)


def gap(a, b, least=1e-300):
    """The largest difference (0 for zeros of two signs), relative to the largest number in `a` (or `least`); inf where NaNs or infinities differ."""
    a, b = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    odd = ~(a.isfinite() & b.isfinite())
    if bool(odd.any()) and not bool(((a == b) | (a.isnan() & b.isnan()))[odd].all()):
        return INF
    a, b = a[~odd], b[~odd]
    if a.numel() == 0:
        return 0.0
    return float((a - b).abs().max()) / max(float(a.abs().max()), least)


def same_bytes(a, b):
    if not a.is_floating_point():
        return torch.equal(a, b)
    whole = {f32: torch.int32, f64: i64}.get(a.dtype, torch.int16)
    a, b = a.detach().contiguous(), b.detach().contiguous()
    return bool(((a.view(whole) == b.view(whole)) | (a.isnan() & b.isnan())).all())


def tensors(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (tuple, list)):
        return [t for part in x for t in tensors(part)]
    return []


def run(module, name, args, kwargs, call):
    torch.manual_seed(7)
    copies = []

    def copy(x):
        if isinstance(x, torch.Tensor):
            y = x.detach().clone().requires_grad_(x.requires_grad)
            copies.append(y)
            return y
        return type(x)(map(copy, x)) if type(x) in (tuple, list) else x
    args, kwargs = [copy(a) for a in args], {k: copy(v) for k, v in kwargs.items()}
    try:
        f = getattr(module, name)
        out = call(f, *args, **kwargs) if call else f(*args, **kwargs)
        grads = []
        wanted = [t for t in tensors(out) if t.is_floating_point() and t.requires_grad]
        if wanted:
            torch.manual_seed(11)
            total = sum((t * torch.randn(t.shape, dtype=t.dtype)).sum() for t in wanted)
            total.backward()
            grads = [t.grad for t in copies if t.requires_grad]
        return out, grads, copies, None
    except Exception as error:
        return None, [], copies, error


def check(name, *args, call=None, grad=True, label="", near=None, **kwargs):
    if only and name not in only:
        return
    tally = results.setdefault(name, [0, 0, 0, 0, 0, 0])
    tally[1] += 1
    theirs = run(real, name, args, kwargs, call)
    ours = run(mine, name, args, kwargs, call)

    def failed(why):
        problems.append(f"{name} {label or describe(args, kwargs)}: {why}")
    if theirs[3] is not None or ours[3] is not None:
        if theirs[3] is None:
            return failed(f"raised {type(ours[3]).__name__}: {ours[3]}")
        if ours[3] is None or not isinstance(ours[3], type(theirs[3])):
            return failed(f"should raise {type(theirs[3]).__name__} ({str(theirs[3])[:90]}), got {ours[3]!r:.200}")
        tally[0] += 1
        return
    a, b = tensors(theirs[0]), tensors(ours[0])
    single, double = near or CLOSE.get(name, (0, 0))[:2]
    if len(a) != len(b):
        return failed(f"{len(b)} tensors, not {len(a)}")
    tally[3] += 1
    exact = True
    for x, y in zip(a + theirs[2], b + ours[2]):        # what came back, then the inputs as they are now
        if x.shape != y.shape or x.dtype != y.dtype:
            return failed(f"{tuple(y.shape)} {y.dtype}, not {tuple(x.shape)} {x.dtype}")
        if x.requires_grad != y.requires_grad:
            return failed(f"requires_grad {y.requires_grad}, not {x.requires_grad}")
        if not same_bytes(x, y):
            exact = False
            allowed = double if x.dtype == f64 else single
            if allowed == 0 and gap(x, y) == 0:
                return failed(f"zeros of the other sign: {x.detach().reshape(-1).tolist()[:9]}, {y.detach().reshape(-1).tolist()[:9]}")
            if not gap(x, y) <= allowed:
                return failed(f"off by {gap(x, y):.2g}; {int((x != y).sum())} of {x.numel()} differ")
    tally[2] += exact
    if theirs[1] and grad:
        tally[5] += 1
        exact = True
        for x, y in zip(theirs[1], ours[1]):
            if (x is None) != (y is None):
                return failed(f"gradient {'missing' if y is None else 'where there is none'}")
            if x is None:
                continue
            if x.is_sparse:
                x = x.to_dense()
            if not same_bytes(x, y):
                exact = False
                if not gap(x, y, 0.1) <= max(GRADIENT[x.dtype], (double if x.dtype == f64 else single) * 10):
                    return failed(f"gradient off by {gap(x, y):.2g}")
        tally[4] += exact
    tally[0] += 1


def describe(args, kwargs):
    show = lambda a: f"{str(a.dtype)[6:]}{list(a.shape)}" if isinstance(a, torch.Tensor) else repr(a)
    return "(" + ", ".join([show(a) for a in args] + [f"{k}={show(v)}" for k, v in kwargs.items()]) + ")"


def R(*shape, dtype=f32, scale=1.0, grad=True):
    return (torch.randn(shape, dtype=dtype, generator=inputs) * scale).requires_grad_(grad)


def U(*shape, dtype=f32, grad=True):
    return torch.rand(shape, dtype=dtype, generator=inputs).requires_grad_(grad)


def I(low, high, shape):
    return torch.randint(low, high, tuple(shape), generator=inputs)


BOTH = (f32, f64)

# ------------------------------------------------------------------- activations
ODD = [0.0, -0.0, 1.0, -1.0, 6.0, -3.0, 3.0, 0.5, -0.5, 1e-40, -1e-40, 1e-8, 90.0, -90.0, 1000.0, -1000.0]
UNARY = {
    "relu": [{}], "relu6": [{}], "leaky_relu": [{}, dict(negative_slope=0.3)], "elu": [{}, dict(alpha=0.7)],
    "selu": [{}], "celu": [{}, dict(alpha=0.6)], "gelu": [{}, dict(approximate="tanh")], "silu": [{}], "mish": [{}],
    "softplus": [{}, dict(beta=2.5), dict(beta=0.5, threshold=3)], "softsign": [{}],
    "hardtanh": [{}, dict(min_val=-0.3, max_val=2)], "hardswish": [{}], "hardsigmoid": [{}],
    "hardshrink": [{}, dict(lambd=1)], "softshrink": [{}, dict(lambd=0.2)], "tanhshrink": [{}], "logsigmoid": [{}],
    "sigmoid": [{}], "tanh": [{}], "rrelu": [{}, dict(training=True), dict(lower=0.1, upper=0.9, training=True)]}
for name, options in UNARY.items():
    for option in options:
        for dtype in BOTH:
            for shape in ((), (1,), (3,), (7,), (8,), (13,), (4, 5), (3, 4, 5), (2, 3, 4, 5), (0,), (2, 0), (1001,)):
                check(name, R(*shape, dtype=dtype, scale=2), **option)
            check(name, R(40003, dtype=dtype, scale=2), **option)
            check(name, torch.tensor(ODD, dtype=dtype, requires_grad=True), label="odd numbers", **option)
            check(name, torch.tensor([INF, -INF, NAN], dtype=dtype), label="not finite", **option)
        check(name, R(3, 11, dtype=f16, grad=False), near=(1e-300, 0) if name == "softshrink" else None, **option)
        check(name, torch.arange(-5, 6), **option)
        check(name, torch.tensor([True, False]), **option)
for name in "relu relu6 leaky_relu elu selu celu silu mish hardtanh hardswish hardsigmoid rrelu".split():
    for dtype in BOTH:
        check(name, R(3, 7, dtype=dtype, scale=3, grad=False), inplace=True)
        check(name, R(3, 7, dtype=dtype, scale=3), call=lambda f, x: f(x * 2, inplace=True), label="in place")
    check(name, R(3), inplace=True)
for name in "relu_ elu_ selu_ celu_ leaky_relu_ hardtanh_ rrelu_".split():
    for dtype in BOTH:
        check(name, R(4, 9, dtype=dtype, grad=False))
        check(name, R(4, 9, dtype=dtype), call=lambda f, x: f(x * 3), label="in place")
for dtype in BOTH:
    for name in ("threshold", "threshold_"):
        for shape in ((), (7,), (4, 5), (0,)):
            check(name, R(*shape, dtype=dtype), 0.1, 20, call=lambda f, x, *a: f(x * 1, *a))
        check(name, R(6, dtype=dtype), 0.1, 20)
    check("threshold", R(6, dtype=dtype), 0.1, 20, True)
check("threshold", torch.arange(5), 2, 9)
check("threshold", torch.tensor([True]), 2, 9)
check("hardtanh", R(3), 1, 0)
check("softshrink", R(3), -1)
check("celu", R(3), 0.0)
check("gelu", R(3), approximate="fast")
check("rrelu", R(3), 0.5, 0.1)
for dtype in BOTH:
    for shape, dim in (((6,), -1), ((4, 5), 0), ((3, 4, 6), 1), ((3, 4, 6), -1), ((2, 3, 4, 8), -3 + 2)):
        check("glu", R(*shape, dtype=dtype), dim)
    check("glu", R(5, dtype=dtype))
    check("glu", R(dtype=dtype))
    check("glu", R(4, 4, dtype=dtype), 5)
    for shape, count in (((5,), 1), ((4, 5), 1), ((4, 5), 5), ((2, 3, 4), 3), ((2, 3, 4, 5), 3), ((), 1), ((0, 3), 3)):
        check("prelu", R(*shape, dtype=dtype), R(count, dtype=dtype))
    check("prelu", R(4, 5, dtype=dtype), R(3, dtype=dtype))
check("prelu", R(4, 5), R(1, 5))
check("prelu", R(4), R(1, dtype=f64))

for name in "softmax softmin log_softmax".split():
    for dtype in BOTH:
        for shape in ((), (1,), (2,), (3,), (4,), (5,), (11,), (130,), (5, 8), (5, 9), (6, 5, 7), (2, 3, 4, 5), (3, 42), (0, 4)):
            for dim in {0, -1, len(shape) // 2}:
                if dim < max(len(shape), 1):
                    check(name, R(*shape, dtype=dtype, scale=3), dim)
        check(name, R(3, 4, dtype=dtype), 2)
        check(name, R(3, 4, dtype=dtype))
        check(name, R(3, 4, 2, dtype=dtype))
        check(name, torch.tensor([[1.0, INF, 2], [-INF, 0, 1], [-INF, -INF, -INF], [NAN, 1, 2]], dtype=dtype), 1)
    check(name, R(3, 4), 1, dtype=f64)
    check(name, torch.arange(6).reshape(2, 3), 1, dtype=f32)
    check(name, torch.arange(6).reshape(2, 3), 1)
    check(name, R(3, 4, dtype=f16, grad=False), 1, near=(1e-3, 0) if name == "log_softmax" else None)
for dtype in BOTH:
    for option in ({}, dict(tau=0.5), dict(hard=True), dict(dim=0), dict(tau=2, hard=True, dim=0)):
        check("gumbel_softmax", R(5, 6, dtype=dtype), **option)

# the same numbers laid out otherwise in memory: the last bit, and which numbers a dropout zeroes, follow the layout
LAYOUTS = {"transposed": lambda x: x.transpose(0, 1), "permuted": lambda x: x.reshape(3, 5, -1).permute(2, 0, 1),
           "cut": lambda x: x[:, 1:6], "every other column": lambda x: x[:, ::2], "every other row": lambda x: x[::2],
           "stretched": lambda x: x[:, :1].expand(15, 11), "stretched rows": lambda x: x[:1].expand(15, 13)}
for label, view in LAYOUTS.items():
    for dtype in BOTH:
        for name in ("silu", "gelu", "softplus", "mish", "elu", "selu", "celu", "softshrink", "logsigmoid", "hardswish", "dropout",
                     "alpha_dropout", "rrelu", "gumbel_softmax", "softmax", "log_softmax", "layer_norm"):
            extra = {"alpha_dropout": dict(training=True), "rrelu": dict(training=True), "softmax": dict(dim=1), "log_softmax": dict(dim=0)}
            extra = extra.get(name, {})
            if name == "layer_norm":
                if label == "stretched":                    # rows of one number repeated: PyTorch's slope is rounding noise
                    continue
                extra = dict(normalized_shape=view(torch.zeros(15, 13)).shape[-1:])
            check(name, R(15, 13, dtype=dtype, scale=2), call=lambda f, x, **kw: f(view(x), **kw), label=f"{label} {dtype}", **extra)
            if name in ("dropout", "alpha_dropout"):
                check(name, R(15, 13, dtype=dtype, grad=False), call=lambda f, x, **kw: (f(view(x), **kw), torch.rand(2)),
                      label=f"{label} {dtype}, and the next draw", **extra)

# --------------------------------------------------------- linear maps and lookups
close("linear", 4e-7, 1e-15, "with a bias PyTorch's matrix product adds it inside, in one rounding")
close("bilinear", 2e-6, 4e-15, BLAS)
for dtype in BOTH:
    for shape in ((5,), (3, 5), (2, 3, 5), (2, 2, 3, 5), (0, 5), (64, 5)):
        check("linear", R(*shape, dtype=dtype), R(4, 5, dtype=dtype))
        check("linear", R(*shape, dtype=dtype), R(4, 5, dtype=dtype), R(4, dtype=dtype))
    check("linear", R(3, 5, dtype=dtype), R(5, dtype=dtype))
    check("linear", R(3, 4, dtype=dtype), R(4, 5, dtype=dtype))
    for lead in ((), (3,), (2, 3)):
        for bias in (None, R(6, dtype=dtype)):
            check("bilinear", R(*lead, 4, dtype=dtype), R(*lead, 5, dtype=dtype), R(6, 4, 5, dtype=dtype), bias)
    check("bilinear", R(2, 4, dtype=dtype), R(3, 5, dtype=dtype), R(6, 4, 5, dtype=dtype))
check("linear", R(3, 5), R(4, 5, dtype=f64))
names = torch.tensor([[1, 2, 0], [4, 1, 1]])
for dtype in BOTH:
    for option in ({}, dict(padding_idx=1), dict(padding_idx=-1), dict(scale_grad_by_freq=True),
                   dict(scale_grad_by_freq=True, padding_idx=4), dict(sparse=True)):
        check("embedding", names, R(5, 6, dtype=dtype), **option)
        check("embedding", names.int(), R(5, 6, dtype=dtype), **option)
    check("embedding", torch.tensor(3), R(5, 6, dtype=dtype))
    check("embedding", torch.zeros(2, 0, dtype=i64), R(5, 6, dtype=dtype))
    for p in (2.0, 1.0):
        check("embedding", names, R(5, 6, dtype=dtype, grad=False), max_norm=1.5, norm_type=p)
        check("embedding_bag", names, R(5, 6, dtype=dtype, grad=False), max_norm=1.5, norm_type=p, mode="sum")
check("embedding", names + 2, R(5, 6))
check("embedding", names - 1, R(5, 6))
check("embedding", names.float(), R(5, 6))
check("embedding", names, R(5, 6), padding_idx=7)
close("embedding_bag", 3e-7, 1e-15, "PyTorch adds weighted rows with fused multiply-adds")
flat, starts = torch.tensor([1, 2, 4, 3, 2, 2, 0]), torch.tensor([0, 3, 3, 7])
for dtype in BOTH:
    for mode in ("sum", "mean", "max"):
        for option in ({}, dict(padding_idx=2), dict(include_last_offset=True)):
            check("embedding_bag", flat, R(5, 6, dtype=dtype), starts, mode=mode, **option)
        check("embedding_bag", names, R(5, 6, dtype=dtype), mode=mode)
        check("embedding_bag", names, R(5, 6, dtype=dtype), mode=mode, scale_grad_by_freq=True)
    check("embedding_bag", flat, R(5, 6, dtype=dtype), starts, mode="sum", per_sample_weights=R(7, dtype=dtype))
    check("embedding_bag", flat, R(5, 6, dtype=dtype), starts, mode="mean", per_sample_weights=R(7, dtype=dtype))
check("embedding_bag", flat, R(5, 6))
check("embedding_bag", names, R(5, 6), starts)
check("embedding_bag", flat, R(5, 6), starts, mode="median")
check("embedding_bag", flat, R(5, 6), starts + 1)
check("embedding_bag", flat + 3, R(5, 6), starts)
check("one_hot", names)
check("one_hot", names, 9)
check("one_hot", torch.tensor(2))
check("one_hot", names, 3)
check("one_hot", names - 1)
check("one_hot", names.int())
check("one_hot", torch.zeros(0, dtype=i64))
check("one_hot", torch.zeros(0, dtype=i64), 3)
check("one_hot", torch.zeros(2, 0, dtype=i64), 3)

# ----------------------------------------------------------------------- dropout
DROPS = {"dropout": (1, 2, 4), "alpha_dropout": (1, 2, 4), "dropout1d": (2, 3), "dropout2d": (3, 4), "dropout3d": (4, 5),
         "feature_alpha_dropout": (2, 4)}


def then_draw(f, *args, **kwargs):
    out = f(*args, **kwargs)
    return out, torch.rand(3)


for name, dims in DROPS.items():
    for dtype in BOTH:
        for n in dims:
            shape = (6, 5, 4, 3, 2)[:n]
            for p in (0.5, 0.3, 0.0, 1.0):
                check(name, R(*shape, dtype=dtype), p, True, call=then_draw)
            check(name, R(*shape, dtype=dtype), 0.5, False)
            check(name, R(*shape, dtype=dtype, grad=False), 0.4, True, True)
            check(name, R(*shape, dtype=dtype), 0.4, True, True, call=lambda f, x, *a: f(x * 1, *a))
    check(name, R(3, 3, 3), 1.5)
    check(name, R(3, 3, 3), -0.1)
    check(name, R(4), 0.5, True)
    check(name, R(2, 2, 2, 2, 2, 2), 0.5, True)

# ----------------------------------------------------------------- normalisation
for dtype in BOTH:
    for shape, over in (((3, 5), (5,)), ((7, 4, 6), (6,)), ((7, 4, 6), (4, 6)), ((2, 3, 4, 5), (3, 4, 5)), ((9,), (9,)),
                        ((4, 64), (64,)), ((4, 257), (257,)), ((2, 3, 768), (768,)), ((0, 4), (4,)), ((5, 1), (1,))):
        slope = over != (1,)                                # of one number it is zero, and PyTorch's is rounding noise
        check("layer_norm", R(*shape, dtype=dtype, scale=2), over, grad=slope)
        check("layer_norm", R(*shape, dtype=dtype), over, R(*over, dtype=dtype), R(*over, dtype=dtype), 1e-3, grad=slope)
        check("layer_norm", R(*shape, dtype=dtype), over, R(*over, dtype=dtype), grad=slope)
        check("rms_norm", R(*shape, dtype=dtype), over)
        check("rms_norm", R(*shape, dtype=dtype), over, R(*over, dtype=dtype), 1e-3)
    for shape, groups in (((4, 6), 2), ((4, 6, 5), 3), ((3, 6, 4, 5), 1), ((3, 6, 4, 5), 6), ((2, 4, 3, 3, 3), 2)):
        check("group_norm", R(*shape, dtype=dtype), groups)
        check("group_norm", R(*shape, dtype=dtype), groups, R(shape[1], dtype=dtype), R(shape[1], dtype=dtype))
    for shape in ((6, 4), (33, 4), (300, 3), (6, 4, 5), (6, 4, 5, 7), (3, 4, 2, 3, 4)):
        c = shape[1]
        for training in (True, False):
            check("batch_norm", R(*shape, dtype=dtype, scale=2), R(c, dtype=dtype, grad=False), U(c, dtype=dtype, grad=False),
                  R(c, dtype=dtype), R(c, dtype=dtype), training, 0.3)
            check("batch_norm", R(*shape, dtype=dtype), R(c, dtype=dtype, grad=False), U(c, dtype=dtype, grad=False),
                  training=training)
        check("batch_norm", R(*shape, dtype=dtype), None, None, training=True)
        if len(shape) > 2:
            check("instance_norm", R(*shape, dtype=dtype))
            check("instance_norm", R(*shape, dtype=dtype), R(c, dtype=dtype, grad=False), U(c, dtype=dtype, grad=False),
                  R(c, dtype=dtype), R(c, dtype=dtype), momentum=0.2)
            check("instance_norm", R(*shape, dtype=dtype), R(c, dtype=dtype, grad=False), U(c, dtype=dtype, grad=False),
                  use_input_stats=False)
    for shape in ((3, 7, 5), (3, 7, 4, 5), (2, 7, 3, 2, 2)):
        check("local_response_norm", R(*shape, dtype=dtype), 3)
        check("local_response_norm", R(*shape, dtype=dtype), 4, 0.02, 0.5, 2.0)
    for p, dim in ((2, 1), (2.0, -1), (1, 0), (3, 1), (INF, 1), (2, (0, 1))):
        check("normalize", R(4, 5, dtype=dtype), p, dim)
    check("normalize", torch.zeros(2, 3, dtype=dtype, requires_grad=True))
    check("normalize", R(4, 5, dtype=dtype, grad=False), out=torch.zeros(4, 5, dtype=dtype))
check("layer_norm", R(3, 5), (4,))
check("layer_norm", R(3, 5), (5,), R(4))
check("layer_norm", R(3, 5), ())
check("layer_norm", torch.arange(6).reshape(2, 3), (3,))
check("layer_norm", R(3, 5, dtype=f16, grad=False), (5,))
check("rms_norm", R(3, 5), (4,))
check("group_norm", R(3, 5), 2)
check("group_norm", R(3), 1)
check("group_norm", R(1, 5), 5)
check("batch_norm", R(1, 4), None, None, training=True)
check("batch_norm", R(3, 4), None, None)
check("batch_norm", R(3, 4), torch.zeros(3), torch.ones(3))
check("batch_norm", R(3, 4), None, None, training=True, eps=0.0)
check("instance_norm", R(3, 4, 1))
check("local_response_norm", R(3, 4), 2)
check("normalize", R(4), 2, 3)

# ------------------------------------------------------------------------ losses
WAYS = [dict(reduction=r) for r in ("none", "mean", "sum")]
LEGACY = [dict(size_average=False), dict(reduce=False), dict(reduce=True), dict(reduction="typical")]
SHAPES = ((), (7,), (4, 5), (3, 4, 5), (0, 3), (41, 9))
for name in "mse_loss l1_loss smooth_l1_loss huber_loss soft_margin_loss poisson_nll_loss".split():
    for dtype in BOTH:
        for way in WAYS:
            for shape in SHAPES:
                target = R(*shape, dtype=dtype, grad=name in ("mse_loss", "l1_loss"))
                check(name, R(*shape, dtype=dtype), target, **way)
        check(name, R(3, 4, dtype=dtype), R(4, dtype=dtype, grad=False))
        if name in ("mse_loss", "l1_loss", "huber_loss"):
            for way in WAYS:
                check(name, R(3, 4, dtype=dtype), R(3, 4, dtype=dtype, grad=False), weight=U(3, 4, dtype=dtype, grad=False), **way)
            check(name, R(3, 4, dtype=dtype), R(3, 4, dtype=dtype), weight=U(4, dtype=dtype))
        if name in ("smooth_l1_loss", "huber_loss"):
            width = "beta" if name == "smooth_l1_loss" else "delta"
            for size in (0.3, 2.0, 0.0, -1.0):
                check(name, R(5, 9, dtype=dtype), R(5, 9, dtype=dtype, grad=False), reduction="none", **{width: size})
    for option in LEGACY[:3] * (name != "huber_loss") + LEGACY[3:]:
        check(name, R(4, 5), R(4, 5, grad=False), **option)
check("l1_loss", torch.tensor([1.0, 2.0], requires_grad=True), torch.tensor([1.0, 3.0]), label="at zero")
check("mse_loss", torch.arange(4), torch.arange(4), reduction="none")
check("mse_loss", R(3), R(4))
for dtype in BOTH:
    for log_input in (True, False):
        check("poisson_nll_loss", U(5, dtype=dtype), torch.tensor([0.0, 1, 2, 0, 7], dtype=dtype, requires_grad=True), log_input,
              True, label="slope of the target")
    for option in (dict(log_input=False), dict(full=True), dict(full=True, log_input=False, reduction="none")):
        check("poisson_nll_loss", U(4, 7, dtype=dtype), I(0, 6, (4, 7)).to(dtype), **option)
    for way in WAYS:
        for shape in SHAPES:
            check("binary_cross_entropy", U(*shape, dtype=dtype), U(*shape, dtype=dtype), **way)
            check("binary_cross_entropy_with_logits", R(*shape, dtype=dtype), U(*shape, dtype=dtype), **way)
            check("kl_div", R(*shape, dtype=dtype), U(*shape, dtype=dtype), **way)
            check("kl_div", R(*shape, dtype=dtype), R(*shape, dtype=dtype), log_target=True, **way)
            signs = I(0, 2, shape).to(dtype) * 2 - 1
            check("hinge_embedding_loss", R(*shape, dtype=dtype), signs, **way)
            check("margin_ranking_loss", R(*shape, dtype=dtype), R(*shape, dtype=dtype), signs, 0.3, **way)
            check("gaussian_nll_loss", R(*shape, dtype=dtype), R(*shape, dtype=dtype, grad=False), U(*shape, dtype=dtype), **way)
        check("binary_cross_entropy", U(4, 5, dtype=dtype), U(4, 5, dtype=dtype, grad=False), U(5, dtype=dtype, grad=False), **way)
        check("binary_cross_entropy_with_logits", R(4, 5, dtype=dtype), U(4, 5, dtype=dtype, grad=False),
              U(5, dtype=dtype, grad=False), pos_weight=U(5, dtype=dtype, grad=False), **way)
        check("gaussian_nll_loss", R(4, 5, dtype=dtype), R(4, 5, dtype=dtype, grad=False), U(4, dtype=dtype), True, **way)
        check("gaussian_nll_loss", R(4, 5, dtype=dtype), R(4, 5, dtype=dtype, grad=False), U(4, 1, dtype=dtype), **way)
        check("gaussian_nll_loss", R(4, 5, dtype=dtype), R(4, 5, dtype=dtype, grad=False), 0.5, **way)
        check("cosine_embedding_loss", R(6, 5, dtype=dtype), R(6, 5, dtype=dtype), torch.tensor([1, -1, 1, -1, -1, 1]), **way)
        check("cosine_embedding_loss", R(5, dtype=dtype), R(5, dtype=dtype), torch.tensor(-1), 0.2, **way)
        for p in (2, 1, 3.0):
            for swap in (False, True):
                check("triplet_margin_loss", R(6, 5, dtype=dtype), R(6, 5, dtype=dtype), R(6, 5, dtype=dtype), 1.5, p, swap=swap, **way)
        check("triplet_margin_with_distance_loss", R(6, 5, dtype=dtype), R(6, 5, dtype=dtype), R(6, 5, dtype=dtype), **way)
        check("triplet_margin_with_distance_loss", R(6, 5, dtype=dtype), R(6, 5, dtype=dtype), R(6, 5, dtype=dtype),
              distance_function=lambda a, b: (a - b).abs().amax(1), swap=True, **way)
        for p in (1, 2):
            for weight in (None, U(5, dtype=dtype, grad=False)):
                check("multi_margin_loss", R(7, 5, dtype=dtype), torch.tensor([0, 4, 2, 2, 1, 3, 0]), p, 0.7, weight, **way)
        check("multi_margin_loss", R(5, dtype=dtype), torch.tensor(3), **way)
        chosen = torch.tensor([[3, 0, -1, 1], [0, 1, 2, 3], [-1, 2, 1, 0], [2, -1, -1, -1]])
        check("multilabel_margin_loss", R(4, 4, dtype=dtype), chosen, **way)
        check("multilabel_margin_loss", R(4, dtype=dtype), chosen[0], **way)
        check("multilabel_soft_margin_loss", R(6, 5, dtype=dtype), I(0, 2, (6, 5)).to(dtype), **way)
        check("multilabel_soft_margin_loss", R(6, 5, dtype=dtype), I(0, 2, (6, 5)).to(dtype), U(5, dtype=dtype, grad=False), **way)
    edge = torch.tensor([0.0, 1.0, 0.0, 1.0, 1e-9], dtype=dtype)
    check("binary_cross_entropy", edge.clone().requires_grad_(), torch.tensor([0.0, 1, 1, 0, 1], dtype=dtype), label="edges")
    check("binary_cross_entropy_with_logits", torch.zeros(3, dtype=dtype, requires_grad=True), edge[:3], label="zero")
check("binary_cross_entropy", R(40), U(40))
check("binary_cross_entropy", U(4), U(5))
check("binary_cross_entropy", U(4), U(4, dtype=f64))
check("binary_cross_entropy_with_logits", U(4), U(5))
for name in "kl_div binary_cross_entropy_with_logits binary_cross_entropy hinge_embedding_loss".split():
    for option in LEGACY:
        check(name, U(4, 5), U(4, 5, grad=False), **option)
check("kl_div", R(4, 5), U(4, 5), reduction="batchmean")
check("kl_div", R(), U(), reduction="batchmean")
check("gaussian_nll_loss", R(3), R(3), -U(3))
check("gaussian_nll_loss", R(3, 4), R(3, 4), U(2, 4))
check("gaussian_nll_loss", R(3), R(3), U(3), reduction="typical")
check("margin_ranking_loss", R(3), R(3, 1), R(3))
check("cosine_embedding_loss", R(3, 4), R(3, 4), torch.ones(3, 4))
check("cosine_embedding_loss", R(3, 4, 5), R(3, 4, 5), torch.ones(3))
check("triplet_margin_loss", R(3, 4), R(3, 4), R(3, 4), -1)
check("triplet_margin_loss", R(3, 4), R(3, 4), R(4))
check("triplet_margin_with_distance_loss", R(3, 4), R(3, 4), R(3, 4), margin=0)
check("triplet_margin_with_distance_loss", R(3, 4), R(3, 4), R(3, 4), reduction="typical")
check("multi_margin_loss", R(3, 4), torch.tensor([0, 1, 4]))
check("multi_margin_loss", R(3, 4), torch.tensor([0, 1]))
check("multi_margin_loss", R(3, 4), torch.tensor([0, 1, 2]), 3)
check("multilabel_margin_loss", R(3, 4), torch.tensor([[0, 1, 2]]))
check("multilabel_margin_loss", R(1, 3), torch.tensor([[0, 1, 5]]))

for dtype in BOTH:
    for way in WAYS:
        for shape in ((4,), (1, 4), (6, 4), (35, 4), (600, 4), (3, 4, 5), (3, 4, 5, 6), (2, 4, 2, 3, 2), (0, 4)):
            target = I(0, 4, shape[:1] * (len(shape) > 1) + shape[2:])
            spotty = target.clone()
            if target.dim():
                spotty[::3] = 1
            for name in ("nll_loss", "cross_entropy"):
                check(name, R(*shape, dtype=dtype), target, **way)
                check(name, R(*shape, dtype=dtype), spotty, U(4, dtype=dtype, grad=False), ignore_index=1, **way)
            check("cross_entropy", R(*shape, dtype=dtype), spotty, ignore_index=1, label_smoothing=0.1, **way)
            check("cross_entropy", R(*shape, dtype=dtype), target, U(4, dtype=dtype, grad=False), label_smoothing=0.2, **way)
            chance = U(*shape, dtype=dtype)
            check("cross_entropy", R(*shape, dtype=dtype), chance, **way)
            check("cross_entropy", R(*shape, dtype=dtype), chance, U(4, dtype=dtype, grad=False), label_smoothing=0.2, **way)
        check("linear_cross_entropy", R(6, 5, dtype=dtype), R(4, 5, dtype=dtype), torch.tensor([0, 1, 3, 2, 0, 1]), **way)
        check("linear_cross_entropy", R(6, 5, dtype=dtype), R(4, 3, 5, dtype=dtype), I(0, 4, (6, 3)),
              linear_bias=R(4, 3, dtype=dtype), label_smoothing=0.1, **way)
        check("linear_cross_entropy", R(5, dtype=dtype), R(4, 5, dtype=dtype), torch.tensor(2), **way)
    check("cross_entropy", R(3, 4, dtype=dtype), torch.full((3,), -100))
close("linear_cross_entropy", 5e-7, 1e-15, "as linear")
for name in ("nll_loss", "cross_entropy"):
    check(name, R(3, 4), torch.tensor([0, 1, 4]))
    check(name, R(3, 4), torch.tensor([0, 1]))
    check(name, R(3, 4), torch.tensor([0.0, 1, 2]))
    check(name, R(3, 4), torch.tensor([0, 1, 2]), U(3))
    check(name, R(3, 4, 5), torch.zeros(3, 4, dtype=i64))
    check(name, R(3, 4), torch.tensor([0, 1, 2]), reduction="typical")
    check(name, R(3, 4), torch.tensor([0, 1, 2]), size_average=False)
check("cross_entropy", R(3, 4), torch.tensor([0, 1, 2]), label_smoothing=1.5)
check("linear_cross_entropy", R(3, 4), R(5, 3), torch.tensor([0, 1, 2]))
check("linear_cross_entropy", R(3, 4), R(5, 4), torch.tensor([0, 1, 2]), linear_bias=R(4))

close("ctc_loss", 2e-6, 4e-15, "PyTorch adds the three ways into each state with scalar C calls")
for dtype in BOTH:
    for way in WAYS:
        scores = R(12, 4, 6, dtype=dtype).log_softmax(2).detach().requires_grad_()
        wanted = I(1, 6, (4, 5))
        for times, sizes in (([12] * 4, [5, 3, 2, 4]), ([12, 9, 10, 12], [5, 0, 2, 1])):
            check("ctc_loss", scores, wanted, torch.tensor(times), torch.tensor(sizes), **way)
            joined = torch.cat([row[:n] for row, n in zip(wanted, sizes)])
            check("ctc_loss", scores, joined, tuple(times), tuple(sizes), **way)
        check("ctc_loss", scores, wanted, (12, 2, 12, 12), (5, 5, 5, 5), zero_infinity=True, **way)
        check("ctc_loss", scores.detach(), wanted, (12, 2, 12, 12), (5, 5, 5, 5), **way)
        check("ctc_loss", scores, wanted - 1, (12,) * 4, (3,) * 4, blank=5, **way)
        check("ctc_loss", scores[:, 0].detach().requires_grad_(), wanted[0], torch.tensor(12), torch.tensor(5), **way)
        check("ctc_loss", scores[:, 0].detach(), wanted[0], torch.tensor(12), torch.tensor(4), **way)
check("ctc_loss", scores, wanted, (13,) * 4, (3,) * 4)
check("ctc_loss", scores, wanted, (12,) * 4, (3,) * 4, blank=6)
check("ctc_loss", scores, wanted, (12,) * 3, (3,) * 4)

# --------------------------------------------------------- distances and attention
for dtype in BOTH:
    for shape, other, dim in (((4, 5), (4, 5), 1), ((4, 5), (4, 5), 0), ((3, 4, 5), (4, 5), -1), ((3, 4, 5), (3, 1, 5), 2), ((7,), (7,), 0)):
        check("cosine_similarity", R(*shape, dtype=dtype), R(*other, dtype=dtype), dim)
        check("pairwise_distance", R(*shape, dtype=dtype), R(*other, dtype=dtype))
    check("cosine_similarity", torch.zeros(2, 3, dtype=dtype, requires_grad=True), R(2, 3, dtype=dtype))
    for p in (1, 2, 3.5, INF, 0):
        check("pairwise_distance", R(4, 5, dtype=dtype), R(4, 5, dtype=dtype), p, keepdim=True, grad=p != 0)
        for shape in ((5, 3), (6, 9), (2, 4), (1, 4), (0, 4), (4, 0)):
            check("pdist", R(*shape, dtype=dtype, grad=shape != (0, 4)), p)      # PyTorch crashes on that gradient
    check("pdist", torch.ones(3, 4, dtype=dtype, requires_grad=True))
check("pdist", R(3, 4), -1)
check("pdist", R(3))
check("cosine_similarity", R(3, 4), R(3, 5))
check("cosine_similarity", torch.arange(4).reshape(2, 2), torch.arange(4).reshape(2, 2))
check("cosine_similarity", R(3, 4), R(3, 4, dtype=f64))

close("scaled_dot_product_attention multi_head_attention_forward", 3e-6, 1e-14, BLAS)
for dtype in BOTH:
    for lead in ((), (2,), (2, 3)):
        q, k, v = R(*lead, 5, 8, dtype=dtype), R(*lead, 6, 8, dtype=dtype), R(*lead, 6, 7, dtype=dtype)
        sees = U(5, 6, grad=False) > 0.4
        sees[:, 0] = True
        for option in ({}, dict(attn_mask=sees), dict(attn_mask=R(5, 6, dtype=dtype, grad=False)), dict(is_causal=True), dict(scale=0.3)):
            check("scaled_dot_product_attention", q, k, v, **option)
        check("scaled_dot_product_attention", q, k, v, dropout_p=0.3)
        check("scaled_dot_product_attention", q, k, v, attn_mask=sees, is_causal=True)
    check("scaled_dot_product_attention", R(2, 6, 5, 8, dtype=dtype), R(2, 3, 4, 8, dtype=dtype), R(2, 3, 4, 8, dtype=dtype), enable_gqa=True)
    blocked = torch.ones(5, 6, dtype=torch.bool)
    blocked[2] = False
    check("scaled_dot_product_attention", R(5, 8, dtype=dtype), R(6, 8, dtype=dtype), R(6, 8, dtype=dtype), blocked, grad=False, label="a row that sees nothing")
check("scaled_dot_product_attention", R(5, 8), R(6, 8), R(6, 8, dtype=f64))
check("scaled_dot_product_attention", R(5, 8), R(6, 8), R(6, 8), torch.ones(5, 6, dtype=i64))


def attend(f, query, key, value, weight, bias, out_weight, out_bias, heads=2, bias_k=None, bias_v=None, **kw):
    return f(query, query if key is None else key, (query if key is None else key) if value is None else value,
             query.shape[-1], heads, weight, bias, bias_k, bias_v, kw.pop("zero", False), kw.pop("drop", 0.0), out_weight, out_bias, **kw)


for dtype in BOTH:
    fresh = lambda: (R(24, 8, dtype=dtype), R(24, dtype=dtype), R(8, 8, dtype=dtype), R(8, dtype=dtype))
    hidden = U(3, 5, grad=False) > 0.7
    hidden[:, 0] = False
    causal = torch.ones(5, 5, dtype=torch.bool).triu(1)
    for needs in (True, False):
        for option in ({}, dict(key_padding_mask=hidden), dict(attn_mask=causal), dict(attn_mask=causal, is_causal=True),
                       dict(attn_mask=R(6, 5, 5, dtype=dtype, grad=False)), dict(zero=True, attn_mask=causal, key_padding_mask=hidden),
                       dict(average_attn_weights=False), dict(drop=0.4), dict(drop=0.4, training=False),
                       dict(bias_k=R(1, 1, 8, dtype=dtype), bias_v=R(1, 1, 8, dtype=dtype), key_padding_mask=hidden)):
            check("multi_head_attention_forward", R(5, 3, 8, dtype=dtype), None, None, *fresh(), call=attend, need_weights=needs, **option)
        check("multi_head_attention_forward", R(4, 3, 8, dtype=dtype), R(5, 3, 8, dtype=dtype), None, *fresh(), call=attend, need_weights=needs)
        check("multi_head_attention_forward", R(4, 3, 8, dtype=dtype), R(5, 3, 8, dtype=dtype), R(5, 3, 8, dtype=dtype), *fresh(), call=attend, need_weights=needs)
        check("multi_head_attention_forward", R(4, 8, dtype=dtype), None, None, *fresh(), call=attend, need_weights=needs)
        check("multi_head_attention_forward", R(4, 3, 8, dtype=dtype), R(5, 3, 6, dtype=dtype), R(5, 3, 7, dtype=dtype), None,
              *fresh()[1:], call=attend, need_weights=needs, use_separate_proj_weight=True, q_proj_weight=R(8, 8, dtype=dtype),
              k_proj_weight=R(8, 6, dtype=dtype), v_proj_weight=R(8, 7, dtype=dtype))
check("multi_head_attention_forward", R(5, 3, 8, dtype=f64), None, None, *fresh(), call=attend, heads=3)
check("multi_head_attention_forward", R(5, 3, 8, dtype=f64), None, None, *fresh(), call=attend, is_causal=True)
check("multi_head_attention_forward", R(5, 3, 8, dtype=f64), None, None, *fresh(), call=attend, attn_mask=torch.ones(4, 4, dtype=torch.bool))
check("multi_head_attention_forward", R(5, dtype=f64), None, None, *fresh(), call=attend)

# ------------------------------------------------------- convolution and its relatives
close("conv1d conv2d conv3d conv_tbc conv_transpose1d conv_transpose2d conv_transpose3d", 2e-6, 4e-15, BLAS)
close("fold", 4e-7, 1e-15, "overlapping blocks are added in another order")
SIZES = {1: (11,), 2: (9, 8), 3: (6, 5, 7)}
for n, sizes in SIZES.items():
    for dtype in BOTH:
        name = f"conv{n}d"
        for option in ({}, dict(stride=2), dict(padding=1), dict(dilation=2), dict(stride=2, padding=1, dilation=2),
                       dict(padding="same"), dict(padding="valid"), dict(padding="same", dilation=2), dict(stride=(2,) * n, padding=(2,) * n)):
            for bias in (None, R(6, dtype=dtype)):
                check(name, R(3, 4, *sizes, dtype=dtype), R(6, 4, *[3, 2, 2][:n], dtype=dtype), bias, **option)
        for groups in (2, 4):
            check(name, R(3, 4, *sizes, dtype=dtype), R(8, 4 // groups, *[3] * n, dtype=dtype), R(8, dtype=dtype), 1, 1, 1, groups)
        check(name, R(4, *sizes, dtype=dtype), R(6, 4, *[3] * n, dtype=dtype))
        check(name, R(3, 4, *sizes, dtype=dtype), R(6, 4, *[1] * n, dtype=dtype))
        name = f"conv_transpose{n}d"
        for option in ({}, dict(stride=2), dict(padding=1), dict(dilation=2), dict(stride=2, padding=1, output_padding=1),
                       dict(stride=3, output_padding=2, dilation=2)):
            for bias in (None, R(6, dtype=dtype)):
                check(name, R(3, 4, *sizes, dtype=dtype), R(4, 6, *[3, 2, 2][:n], dtype=dtype), bias, **option)
        check(name, R(3, 4, *sizes, dtype=dtype), R(4, 3, *[3] * n, dtype=dtype), R(6, dtype=dtype), 2, 0, 0, 2)
        check(name, R(4, *sizes, dtype=dtype), R(4, 6, *[3] * n, dtype=dtype))
    check(f"conv{n}d", R(3, 5, *sizes), R(6, 4, *[3] * n))
    check(f"conv{n}d", R(3, 4, *sizes), R(6, 4, *[20] * n))
    check(f"conv{n}d", R(3, 4, *sizes), R(6, 4, *[3] * n), R(5))
    check(f"conv{n}d", R(3, 4, *sizes), R(6, 4, *[3] * n), stride=2, padding="same")
    check(f"conv{n}d", R(3, 4, *sizes), R(6, 4, *[3] * n), stride=0)
    check(f"conv{n}d", R(3, 4, *sizes), R(6, 4, *[3] * n, dtype=f64))
    check(f"conv{n}d", R(4), R(6, 4, *[3] * n))
    check(f"conv_transpose{n}d", R(3, 5, *sizes), R(4, 6, *[3] * n))
    check(f"conv_transpose{n}d", R(3, 4, *sizes), R(4, 6, *[3] * n), output_padding=1)
for dtype in BOTH:
    for padding in (0, 1, 2):
        check("conv_tbc", R(9, 3, 4, dtype=dtype), R(3, 4, 5, dtype=dtype), R(5, dtype=dtype), padding)
    for option in (dict(kernel_size=3), dict(kernel_size=(2, 3), stride=2), dict(kernel_size=2, padding=1, dilation=2), dict(kernel_size=(3, 1), stride=(1, 2))):
        check("unfold", R(2, 3, 6, 7, dtype=dtype), **option)
        check("unfold", R(3, 6, 7, dtype=dtype), **option)
        columns = real.unfold(R(2, 3, 6, 7, dtype=dtype), **option).detach().requires_grad_()
        check("fold", columns, (6, 7), **option)
        check("fold", columns[0].detach().requires_grad_(), (6, 7), **option)
check("unfold", R(2, 3, 6, 7), 8)
check("unfold", R(2, 3, 6), 8)
check("unfold", R(2, 3), 2)
check("fold", R(2, 12, 5), (6, 7), 2)
check("fold", R(2, 11, 30), (6, 7), 2)

# ----------------------------------------------------------------------- pooling
for n, sizes in SIZES.items():
    for dtype in BOTH:
        for option in (dict(kernel_size=2), dict(kernel_size=3, stride=1), dict(kernel_size=3, stride=2, padding=1),
                       dict(kernel_size=3, stride=2, ceil_mode=True), dict(kernel_size=3, stride=2, padding=1, ceil_mode=True),
                       dict(kernel_size=(3, 2, 2)[:n], stride=(2, 1, 3)[:n])):
            check(f"avg_pool{n}d", R(2, 3, *sizes, dtype=dtype), **option)
            check(f"avg_pool{n}d", R(2, 3, *sizes, dtype=dtype), count_include_pad=False, **option)
            check(f"max_pool{n}d", R(2, 3, *sizes, dtype=dtype), **option)
            check(f"max_pool{n}d", R(2, 3, *sizes, dtype=dtype), return_indices=True, **option)
            check(f"max_pool{n}d_with_indices", R(2, 3, *sizes, dtype=dtype), **option)
            if n > 1:
                check(f"avg_pool{n}d", R(2, 3, *sizes, dtype=dtype), divisor_override=5, **option)
        check(f"max_pool{n}d", R(2, 3, *sizes, dtype=dtype), 2, 1, 1, 2)
        check(f"max_pool{n}d", I(0, 3, (2, 3, *sizes)).to(dtype), 3, 1, 1, return_indices=True, label="ties")
        check(f"avg_pool{n}d", R(3, *sizes, dtype=dtype), 2)
        check(f"max_pool{n}d", R(3, *sizes, dtype=dtype), 2, return_indices=True)
        for size in (1, 2, 3, 5, sizes[0], 13):
            check(f"adaptive_avg_pool{n}d", R(2, 3, *sizes, dtype=dtype), size)
            check(f"adaptive_max_pool{n}d", R(2, 3, *sizes, dtype=dtype), size)
            check(f"adaptive_max_pool{n}d", R(2, 3, *sizes, dtype=dtype), size, return_indices=True)
            check(f"adaptive_max_pool{n}d_with_indices", R(2, 3, *sizes, dtype=dtype), size)
        check(f"adaptive_avg_pool{n}d", R(3, *sizes, dtype=dtype), 2)
        if n > 1:
            check(f"adaptive_avg_pool{n}d", R(2, 3, *sizes, dtype=dtype), (None, 2, 3)[:n])
            check(f"adaptive_max_pool{n}d", R(2, 3, *sizes, dtype=dtype), (2, None, 3)[:n])
        for p in (2, 1, 3.0, INF, -INF):
            check(f"lp_pool{n}d", U(2, 3, *sizes, dtype=dtype), p, 2)
            check(f"lp_pool{n}d", U(2, 3, *sizes, dtype=dtype), p, 3, 2, True)
        for option in (dict(kernel_size=2), dict(kernel_size=3, stride=2, padding=1)):
            values, places = getattr(real, f"max_pool{n}d")(R(2, 3, *sizes, dtype=dtype, grad=False), return_indices=True, **option)
            check(f"max_unpool{n}d", values.requires_grad_(), places, **option)
        values, places = getattr(real, f"max_pool{n}d")(R(2, 3, *sizes, dtype=dtype, grad=False), 2, return_indices=True)
        check(f"max_unpool{n}d", values, places, 2, output_size=sizes)
        check(f"max_unpool{n}d", values, places, 2, output_size=(2, 3, *sizes))
    check(f"max_unpool{n}d", values, places, 2, output_size=[30] * n)
    check(f"max_unpool{n}d", values, places + 5000, 2)
    check(f"max_unpool{n}d", values, places.int(), 2)
    check(f"lp_pool{n}d", U(2, 3, *sizes), 0, 2)
    check(f"max_pool{n}d", I(-9, 9, (2, 3, *sizes)), 2, return_indices=True)
    check(f"avg_pool{n}d", I(-9, 9, (2, 3, *sizes)), 2)
    for kind in ("avg", "max"):
        check(f"{kind}_pool{n}d", R(2, 3, *sizes), 3, 1, 2)
        check(f"{kind}_pool{n}d", R(2, 3, *sizes), 30)
        check(f"{kind}_pool{n}d", R(3), 2)
        check(f"{kind}_pool{n}d", R(2, 3, *sizes), 0)
        check(f"adaptive_{kind}_pool{n}d", R(3), 2)
        check(f"adaptive_{kind}_pool{n}d", I(0, 9, (2, 3, *sizes)), 2)
        check(f"adaptive_{kind}_pool{n}d", R(2, 3, *sizes), [2] * (n + 1))
check("avg_pool2d", R(2, 3, 6, 6), 2, divisor_override=0)
for n in (2, 3):
    for dtype in BOTH:
        for suffix in ("", "_with_indices"):
            name = f"fractional_max_pool{n}d{suffix}"
            for shape in ((2, 3, *SIZES[n]), (3, *SIZES[n])):
                check(name, R(*shape, dtype=dtype), 2, output_size=3, call=then_draw)
                check(name, R(*shape, dtype=dtype), 2, output_ratio=(0.5, 0.6, 0.5)[:n], call=then_draw)
                check(name, R(*shape, dtype=dtype), 3, output_size=(2, 1, 3)[:n], return_indices=True)
        check(f"fractional_max_pool{n}d", R(2, 3, *SIZES[n], dtype=dtype), 2, 3, _random_samples=U(2, 3, n, dtype=dtype, grad=False))
    check(f"fractional_max_pool{n}d", R(2, 3, *SIZES[n]), 2)
    check(f"fractional_max_pool{n}d", R(2, 3, *SIZES[n]), 5, 5)

# -------------------------------------------------- padding, shuffling, resampling
for dtype in (f32, f64, i64, torch.bool):
    make = (lambda *s: R(*s, dtype=dtype)) if dtype in BOTH else lambda *s: I(0, 2, s).to(dtype)
    for sizes in ((1, 2), (0, 3), (2, 0, 1, 1), (-1, 2), (-2, -1), (1, 1, -1, 2), (0, 0), (1, 2, 0, 1, 2, 1)):
        check("pad", make(3, 4, 5), sizes)
        check("pad", make(3, 4, 5), sizes, "constant", 2)
    for mode in ("reflect", "replicate", "circular"):
        check("pad", make(3, 4), (1, 2), mode)
        check("pad", make(2, 3, 4), (3, 2), mode)
        check("pad", make(2, 3, 4), (1, 0, 2, 1), mode)
        check("pad", make(2, 3, 4, 5), (2, 1, 1, 3), mode)
        check("pad", make(2, 3, 4, 5, 3), (2, 1, 1, 3, 1, 1), mode)
        check("pad", make(2, 3, 4), (-1, 2), mode)
    check("pixel_shuffle", make(2, 8, 3, 4), 2)
    check("pixel_shuffle", make(9, 3, 4), 3)
    check("pixel_shuffle", make(2, 2, 4, 1, 3), 2)
    check("pixel_unshuffle", make(2, 2, 4, 6), 2)
    check("pixel_unshuffle", make(1, 3, 6), 3)
    for name in ("channel_shuffle", "native_channel_shuffle"):
        fixed = name.startswith("native")                   # PyTorch has no gradient for that one
        check(name, make(2, 6, 3, 4).detach().requires_grad_(dtype in BOTH and not fixed), 3)
        check(name, make(2, 6, 5).detach().requires_grad_(dtype in BOTH and not fixed), 2)
check("pad", R(), ())
for bad in (((1,),), ((1, 1, 1, 1, 1, 1, 1, 1),), ((-4, -4),), ((6, 1), "reflect"), ((8, 1), "circular"), ((1, 1), "mirror"),
            ((1, 1), "reflect", 2.0), ((1, 1) * 3, "reflect"), ((-3, -3), "replicate")):
    check("pad", R(2, 3, 5), *bad)
check("pixel_shuffle", R(2, 7, 3, 4), 2)
check("pixel_shuffle", R(3, 4), 2)
check("pixel_shuffle", R(4, 3, 4), 0)
check("pixel_unshuffle", R(2, 7, 3, 4), 2)
check("channel_shuffle", R(2, 7, 3, 4), 2)
check("channel_shuffle", R(2, 6), 2)

close("interpolate upsample upsample_bilinear", 4e-7, 2e-15, "bilinear of float64 or of many channels mixes the corners in another order")
MODES = {1: ("nearest", "nearest-exact", "area", "linear"), 2: ("nearest", "nearest-exact", "area", "bilinear", "bicubic"),
         3: ("nearest", "nearest-exact", "area", "trilinear")}
for n, modes in MODES.items():
    sizes = {1: (7,), 2: (6, 5), 3: (4, 5, 3)}[n]
    for dtype in BOTH:
        for mode in modes:
            for corners in ((None, False, True) if "linear" in mode or mode == "bicubic" else (None,)):
                for option in (dict(size=9), dict(size=(3, 8, 5)[:n]), dict(scale_factor=2), dict(scale_factor=1.7), dict(scale_factor=0.6),
                               dict(scale_factor=(1.5, 2.3, 0.7)[:n]), dict(scale_factor=1.7, recompute_scale_factor=True), dict(size=1)):
                    check("interpolate", R(2, 3, *sizes, dtype=dtype), mode=mode, align_corners=corners, **option)
for dtype in BOTH:
    for mode in ("bilinear", "bicubic", "lanczos"):
        for option in (dict(size=(3, 4)), dict(size=(13, 9)), dict(scale_factor=0.4), dict(scale_factor=1.6)):
            check("interpolate", R(2, 3, 12, 11, dtype=dtype), mode=mode, antialias=True, near=(2e-6, 4e-15), **option)
    check("upsample", R(2, 3, 4, 5, dtype=dtype), scale_factor=2)
    check("upsample", R(2, 3, 4, 5, dtype=dtype), 7, None, "bilinear", True)
    check("upsample_nearest", R(2, 3, 4, 5, dtype=dtype), 7)
    check("upsample_nearest", R(2, 3, 4, dtype=dtype), scale_factor=3)
    check("upsample_bilinear", R(2, 3, 4, 5, dtype=dtype), (7, 3))
    check("upsample_bilinear", R(2, 3, 4, 5, dtype=dtype), scale_factor=2)
for option in ({}, dict(size=3, scale_factor=2), dict(size=(3, 3)), dict(scale_factor=(1, 2)), dict(size=3, align_corners=True),
               dict(size=3, mode="bilinear"), dict(size=3, mode="cubic"), dict(size=3.5), dict(size=(2.5,)), dict(size=0),
               dict(size=3, mode="linear", antialias=True), dict(size=3, recompute_scale_factor=True)):
    check("interpolate", R(2, 3, 5), **option)
check("interpolate", R(2, 3, 5, 5), size=3, mode="lanczos")
check("interpolate", R(2, 3), size=3)

close("grid_sample", 3e-6, 2e-14, "5-D grids: PyTorch's loop fuses steps of the mixing (4-D ones are exact)")
close("affine_grid", 4e-7, 1e-15, BLAS)
for dtype in BOTH:
    for corners in (True, False, None):
        for padding in ("zeros", "border", "reflection"):
            for mode in ("bilinear", "nearest", "bicubic"):
                for batch in (1, 3):
                    check("grid_sample", R(batch, 2, 5, 6, dtype=dtype), R(batch, 4, 7, 2, dtype=dtype, scale=0.8), mode, padding, corners)
                check("grid_sample", R(2, 2, 4, 5, 3, dtype=dtype), R(2, 3, 4, 2, 3, dtype=dtype, scale=0.8), mode, padding, corners)
        check("affine_grid", R(3, 2, 3, dtype=dtype), (3, 1, 4, 5), corners)
        check("affine_grid", R(2, 3, 4, dtype=dtype), (2, 1, 3, 4, 5), corners)
        check("affine_grid", R(1, 2, 3, dtype=dtype), (1, 1, 1, 1), corners)
check("grid_sample", R(1, 1, 3, 3), R(1, 2, 2, 2), "cubic")
check("grid_sample", R(1, 1, 3, 3), R(1, 2, 2, 2), padding_mode="wrap")
check("grid_sample", R(1, 1, 3, 3), R(1, 2, 2, 3))
check("grid_sample", R(1, 1, 3, 3), R(2, 2, 2, 2))
check("grid_sample", R(1, 1, 3, 3), R(1, 2, 2, 2, dtype=f64))
check("affine_grid", R(3, 2, 4), (3, 1, 4, 5))
check("affine_grid", R(3, 2, 3), (3, 1, 4))
check("affine_grid", torch.ones(3, 2, 3, dtype=i64), (3, 1, 4, 5))
check("affine_grid", R(3, 2, 3), (3, 1, 0, 5))

close("grouped_mm", 1e-6, 4e-15, BLAS)
ends = torch.tensor([4, 8, 16], dtype=torch.int32)
for dtype in (f32, f64):
    for a, b, offs in (((16, 4), (3, 4, 8), ends), ((3, 6, 4), (4, 16), ends), ((6, 16), (16, 4), ends), ((3, 6, 4), (3, 4, 8), None)):
        check("grouped_mm", R(*a, dtype=dtype, grad=False), R(*b, dtype=dtype, grad=False), offs=offs)
check("grouped_mm", R(16, 4, grad=False), R(3, 4, 8, grad=False))
check("grouped_mm", R(16, 4, grad=False), R(3, 4, 5, grad=False), offs=ends)
check("grouped_mm", R(16, 4, grad=False), R(3, 4, 8, grad=False), offs=ends.long())

# ------------------------------------------------------------- "no" is not a tensor
for name in mine.__all__:
    if not callable(getattr(mine, name)) or name == "multi_head_attention_forward":
        continue
    needed = [p for p in inspect.signature(getattr(mine, name)).parameters.values()
              if p.default is p.empty and p.kind is not p.KEYWORD_ONLY]
    rest = {"pad": [(1, 1)], "softplus": [], "threshold": [0.1, 2.0], "threshold_": [0.1, 2.0], "fold": [(4, 4), 2],
            "layer_norm": [(4,)], "rms_norm": [(4,)], "batch_norm": [None, None], "ctc_loss": [torch.zeros(3, 2, dtype=i64)] * 3}
    for k, parameter in enumerate(needed[1:]):
        whole = any(word in parameter.name for word in ("size", "groups", "factor", "norm_type"))
        rest.setdefault(name, []).append(2 if whole else R(3, 4, grad=False)) if name not in (
            "pad", "threshold", "threshold_", "fold", "layer_norm", "rms_norm", "batch_norm", "ctc_loss") else None
    if name.startswith("fractional"):
        rest[name] = [2, 2]
    check(name, "no", *rest.get(name, []), label='"no"')

# ----------------------------------------------------------------- names and report
if not only:
    for name in sorted(set(mine.__all__) - set(results)):
        thing = getattr(mine, name)
        if callable(thing):
            results[name] = [0, 1, 0, 0, 0, 0]
            problems.append(f"{name}: no check")
        else:
            same = thing == getattr(real, name)
            results[name] = [int(same), 1, 0, 0, 0, 0]
    for name in mine.__all__:
        theirs = getattr(real, name)
        if not callable(theirs):
            continue
        try:
            wanted = inspect.signature(theirs)
        except ValueError:
            continue                                    # built in C: no signature to read
        if not inspect.isfunction(theirs) or list(wanted.parameters) == ["args", "kwargs"]:
            continue
        shape = lambda s: [(p.name, p.kind, p.default) for p in s.parameters.values()]
        ours = shape(inspect.signature(getattr(mine, name)))
        results[name][1] += 1
        if ours == shape(wanted):
            results[name][0] += 1
        else:
            problems.append(f"{name}: signature {ours}\n      not {shape(wanted)}")

for name in sorted(results):
    good, cases, exact, valued, grads, graded = results[name]
    note = f"  [within {CLOSE[name][0]:g} / {CLOSE[name][1]:g}: {CLOSE[name][2]}]" if name in CLOSE else ""
    print(f"{name}: {good}/{cases}   exact values {exact}/{valued}, exact gradients {grads}/{graded}{note}")
for line in problems if verbose else problems[:60]:
    print("FAIL", line)
good, cases, exact, valued, grads, graded = (sum(column) for column in zip(*results.values()))
print(f"total: {good}/{cases} over {len(results)} names; exact values {exact}/{valued}, exact gradients {grads}/{graded}")
sys.exit(good != cases)
