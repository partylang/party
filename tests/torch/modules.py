#!/usr/bin/env python3
"""party.torch's torch.nn modules, torch.nn.init and torch.nn.utils against PyTorch's own.

Both sides run on PyTorch's tensors, so a difference is a difference in the modules:

    PARTY_TORCH_ON=torch path/to/python tests/torch/modules.py [-v] [name ...]

Every layer is made twice from one seed, and must have the same parameters, text and state_dict; weights
must load both ways; and outputs, gradients and buffers must agree, training and evaluating. Agreement is
exact, to the bit, except where a case gives a tolerance and says why. A public name with no check fails.
"""
import copy
import importlib
import inspect
import math
import os
import pickle
import sys
import types
import warnings
from collections import OrderedDict, defaultdict

if os.environ.get("PARTY_TORCH_ON") != "torch":
    sys.exit("run this with PARTY_TORCH_ON=torch: it checks the modules on PyTorch's own tensors")

import torch
import torch.nn as real

# The files are loaded as a package of their own, so that party.torch itself need not work yet.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_package = types.ModuleType("party_nn")
_package.__path__ = [os.path.join(ROOT, "party", "torch", "nn")]
sys.modules["party_nn"] = _package
mine = importlib.import_module("party_nn._modules")
my_init = importlib.import_module("party_nn._init")
my_utils = importlib.import_module("party_nn._utils")

warnings.simplefilter("ignore")
VERBOSE = "-v" in sys.argv
ONLY = [arg for arg in sys.argv[1:] if not arg.startswith("-")]
tally = defaultdict(lambda: [0, 0])     # name: [same, total]
largest = defaultdict(float)            # name: the largest difference a tolerance let through


# ---- comparing -----------------------------------------------------------------------------------

def check(name, ok, what=""):
    tally[name][0] += bool(ok)
    tally[name][1] += 1
    if not ok and VERBOSE:
        print("   ", name, "differs:", what)
    return ok


def same_tensor(a, b, tolerance=0.0, name=None):
    """Whether two tensors agree: dtype, shape, and every bit (NaNs in the same places), or to a tolerance."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    a, b = a.detach().resolve_neg(), b.detach().resolve_neg()
    if torch.equal(a.isnan(), b.isnan()) and torch.equal(a.nan_to_num(), b.nan_to_num()):
        return torch.equal(torch.signbit(a), torch.signbit(b)) or bool(a.isnan().any()) or tolerance > 0
    if tolerance == 0.0 or not torch.equal(a.isnan(), b.isnan()):
        return False
    gap = ((a - b).abs() / b.abs().clamp(min=1.0)).nan_to_num().max().item()
    if name is not None:
        largest[name] = max(largest[name], gap)
    return gap <= tolerance


def same(a, b, tolerance=0.0, name=None):
    """Whether two results agree, all the way through tuples, lists and dicts."""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return same_tensor(a, b, tolerance, name)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(same(x, y, tolerance, name) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(same(a[k], b[k], tolerance, name) for k in a)
    return a == b


def outcome(fn, *args, **kwargs):
    """What a call gives, or the class of what it raises."""
    try:
        return fn(*args, **kwargs)
    except Exception as error:
        return type(error)


def float_tensors(value):
    if isinstance(value, torch.Tensor):
        return [value] if value.is_floating_point() else []
    if isinstance(value, (tuple, list)):
        return [t for part in value for t in float_tensors(part)]
    return []


def fresh(value, made=None):
    """A copy of some inputs, whose floating-point tensors ask for gradients.

    `made` remembers the copies, so that one tensor handed over three times is still one tensor.
    """
    made = {} if made is None else made
    if isinstance(value, torch.Tensor):
        if id(value) not in made:
            made[id(value)] = value.detach().clone().requires_grad_(value.is_floating_point())
        return made[id(value)]
    if isinstance(value, real.utils.rnn.PackedSequence):
        return type(value)(*(None if t is None else fresh(t, made) for t in value))
    if type(value) in (tuple, list):
        return type(value)(fresh(part, made) for part in value)
    return value


def for_side(nn, value):
    """Packed sequences, as the side that is to run knows them."""
    if nn is mine and isinstance(value, real.utils.rnn.PackedSequence):
        return my_utils.PackedSequence(*value)
    return value


def run(module, nn, args, kwargs, grad=True, learns=True):
    """Output, and the gradients of inputs and parameters, for one call of a module after a fixed seed."""
    args = fresh(list(args))
    if not learns:
        args[1:] = [a.detach() for a in args[1:]]
    kwargs = {k: fresh(v) for k, v in kwargs.items()}
    module.zero_grad()
    torch.manual_seed(99)
    output = module(*(for_side(nn, a) for a in args), **kwargs)
    drawn = torch.rand(1)                # the random stream must stand at the same place afterwards too
    grads = []
    outputs = [t for t in float_tensors(output) if t.requires_grad]
    if grad and outputs:
        torch.manual_seed(5)
        sum((t * R(t.shape, dtype=t.dtype)).sum() for t in outputs).backward()
        grads = [t.grad for t in float_tensors(args)] + [p.grad for p in module.parameters()]
    return output, grads, drawn


# ---- one layer against its twin ---------------------------------------------------------------------

def layer(name, make, *calls, tolerance=0.0, grad_tolerance=None, modes=(True, False), no_grad=False, dtype=None,
          learns=True):
    """Makes the layer on both sides and compares everything about the two.

    `make` takes the nn module to use. Each call is a tuple of arguments, with a dict at its end for the
    keyword arguments if there are any. Every floating-point argument asks for a gradient, or with
    learns=False only the first. grad_tolerance is for the gradients alone.
    """
    allowed = {"output": tolerance, "gradients": tolerance if grad_tolerance is None else grad_tolerance, "draws": 0.0}
    if ONLY and name not in ONLY:
        return
    sides = {}
    for nn in (real, mine):
        torch.manual_seed(1234)
        module = make(nn)
        sides[nn] = module if dtype is None else module.to(dtype)
    theirs, ours = sides[real], sides[mine]
    drawn = []
    for nn in (real, mine):
        torch.manual_seed(1234)
        make(nn)
        drawn.append(torch.rand(1))
    check(name, torch.equal(*drawn), "how much randomness making it uses")
    check(name, repr(theirs) == repr(ours), f"repr\n{theirs!r}\n{ours!r}")
    compare_tables(name, theirs, ours)
    check(name, repr(ours.load_state_dict(theirs.state_dict())) == "<All keys matched successfully>", "loading theirs")
    check(name, repr(theirs.load_state_dict(ours.state_dict())) == "<All keys matched successfully>", "loading ours")
    compare_tables(name, theirs, ours)
    for call in calls:
        args, kwargs = (call[:-1], call[-1]) if call and isinstance(call[-1], dict) else (call, {})
        for training in modes:
            theirs.train(training), ours.train(training)
            result = []
            for nn, module in sides.items():
                with torch.set_grad_enabled(not no_grad):
                    result.append(outcome(run, module, nn, args, kwargs, not no_grad, learns))
            if isinstance(result[0], type) or isinstance(result[1], type):
                check(name, False, f"raised {str(result)[:300]}")
                continue
            for part, what in enumerate(allowed):
                check(name, same(result[1][part], result[0][part], allowed[what], name),
                      f"{what}, training={training}, shapes {[getattr(a, 'shape', a) for a in args]}")
            check(name, same(OrderedDict(ours.named_buffers()), OrderedDict(theirs.named_buffers()), tolerance, name),
                  f"buffers afterwards, training={training}")
    twin = copy.deepcopy(ours)
    check(name, repr(twin) == repr(ours) and same(dict(twin.state_dict()), dict(ours.state_dict())), "deepcopy")


def compare_tables(name, theirs, ours):
    """Parameters, buffers, state_dict and the attributes that people read."""
    for table in ("named_parameters", "named_buffers"):
        a, b = OrderedDict(getattr(theirs, table)()), OrderedDict(getattr(ours, table)())
        check(name, list(a) == list(b), f"{table}: {list(a)} {list(b)}")
        check(name, same(b, a), f"{table}: values")
        check(name, [v.requires_grad for v in a.values()] == [v.requires_grad for v in b.values()], table)
    a, b = theirs.state_dict(), ours.state_dict()
    check(name, same(b, a) and type(b) is OrderedDict, "state_dict")
    check(name, {k: v["version"] for k, v in a._metadata.items()} == {k: v["version"] for k, v in b._metadata.items()},
          "state_dict metadata")
    check(name, [n for n, _ in theirs.named_modules()] == [n for n, _ in ours.named_modules()], "named_modules")
    own = {k: v for k, v in vars(theirs).items()
           if not k.startswith("_") and isinstance(v, (int, float, str, tuple, list, bool, type(None)))}
    check(name, all(getattr(ours, k, "absent") == v for k, v in own.items()),
          "attributes: " + ", ".join(k for k, v in own.items() if getattr(ours, k, "absent") != v))


def refuses(name, *attempts):
    """Each attempt takes the nn module to use, and must raise the same class of error on both sides."""
    for i, attempt in enumerate(attempts):
        a, b = outcome(attempt, real), outcome(attempt, mine)
        check(name, isinstance(a, type) and issubclass(a, Exception) and a is b, f"refusal {i}: {a} {b}")


def agrees(name, *attempts, tolerance=0.0):
    """Each attempt takes the nn module to use, and must give the same on both sides, or the same error."""
    for i, attempt in enumerate(attempts):
        torch.manual_seed(3)
        a = outcome(attempt, real)
        torch.manual_seed(3)
        b = outcome(attempt, mine)
        check(name, same(b, a, tolerance, name), f"attempt {i}: {str(a)[:300]} {str(b)[:300]}")


# ---- inputs ---------------------------------------------------------------------------------------------

torch.manual_seed(0)
R = torch.randn
VEC = R(7)
ROWS = R(5, 6)
SPREAD = torch.cat([R(40), torch.tensor([0.0, -0.0, 1.0, -1.0, 6.0, 3.0, -3.0, 20.0, 21.0, -88.0, 88.0, 0.5, -0.5])])
SEQ, IMAGE, VOLUME = R(2, 4, 9), R(2, 4, 8, 7), R(2, 4, 5, 6, 7)
DOUBLE = R(3, 4, dtype=torch.float64)


def elementwise(name, *makes):
    for make in makes:
        layer(name, make, (SPREAD,), (R(3, 4, 2),), (torch.tensor(0.3),), (DOUBLE,), (torch.zeros(0, 3),))


# ---- activations, shapes, distances ------------------------------------------------------------------------

def check_activations():
    for name in ("Sigmoid", "Tanh", "LogSigmoid", "Softsign", "Tanhshrink", "ReLU", "ReLU6", "SiLU", "Mish", "SELU",
                 "Hardsigmoid", "Hardswish"):
        elementwise(name, lambda nn: getattr(nn, name)())
    for name in ("ReLU", "ReLU6", "SiLU", "Mish", "SELU", "Hardsigmoid", "Hardswish"):
        agrees(name, lambda nn: repr(getattr(nn, name)(inplace=True)), lambda nn: in_place(getattr(nn, name)(True)))
    elementwise("Threshold", lambda nn: nn.Threshold(0.1, 20), lambda nn: nn.Threshold(0.1, 2.0, inplace=False))
    elementwise("Hardtanh", lambda nn: nn.Hardtanh(), lambda nn: nn.Hardtanh(-2, 0.5))
    agrees("Hardtanh", lambda nn: repr(nn.Hardtanh(min_value=-3, max_value=3)), lambda nn: repr(nn.Hardtanh(0, 1, True)))
    refuses("Hardtanh", lambda nn: nn.Hardtanh(1, 1))
    elementwise("ELU", lambda nn: nn.ELU(), lambda nn: nn.ELU(0.5))
    elementwise("CELU", lambda nn: nn.CELU(), lambda nn: nn.CELU(0.5))
    elementwise("GELU", lambda nn: nn.GELU(), lambda nn: nn.GELU("tanh"))
    elementwise("Hardshrink", lambda nn: nn.Hardshrink(), lambda nn: nn.Hardshrink(1.5))
    elementwise("Softshrink", lambda nn: nn.Softshrink(), lambda nn: nn.Softshrink(1.5))
    elementwise("LeakyReLU", lambda nn: nn.LeakyReLU(), lambda nn: nn.LeakyReLU(0.2))
    elementwise("Softplus", lambda nn: nn.Softplus(), lambda nn: nn.Softplus(2, 10))
    elementwise("RReLU", lambda nn: nn.RReLU(), lambda nn: nn.RReLU(0.1, 0.9))
    for name in ("Threshold", "ELU", "CELU", "LeakyReLU", "RReLU", "Hardtanh"):
        agrees(name, lambda nn: repr(getattr(nn, name)(**{"Threshold": dict(threshold=0.1, value=1)}.get(name, {}),
                                                       inplace=True)))
    layer("PReLU", lambda nn: nn.PReLU(), (ROWS,), (IMAGE,))
    layer("PReLU", lambda nn: nn.PReLU(4, 0.1, dtype=torch.float64), (IMAGE.double(),))
    layer("GLU", lambda nn: nn.GLU(), (ROWS,), (IMAGE[..., :6],))
    layer("GLU", lambda nn: nn.GLU(1), (IMAGE,))
    for name in ("Softmax", "Softmin", "LogSoftmax"):
        layer(name, lambda nn: getattr(nn, name)(1), (ROWS,), (IMAGE,), (DOUBLE,))
        layer(name, lambda nn: getattr(nn, name)(dim=-1), (VEC,), (torch.zeros(0, 3),))
        layer(name, lambda nn: getattr(nn, name)(), (ROWS,), (IMAGE,))
    for name in ("Softmax", "LogSoftmax"):
        refuses(name, lambda nn: getattr(nn, name)(1.0), lambda nn: getattr(nn, name)(True))
    layer("Softmax2d", lambda nn: nn.Softmax2d(), (IMAGE,), (IMAGE[0],))
    refuses("Softmax2d", lambda nn: nn.Softmax2d()(ROWS))


def in_place(module):
    """Whether a layer overwrites its input, and with what."""
    x = SPREAD.clone()
    y = module(x)
    return y is x, x


def check_shapes():
    layer("Identity", lambda nn: nn.Identity(54, unused=1), (ROWS,), (torch.arange(3),))
    layer("Flatten", lambda nn: nn.Flatten(), (IMAGE,), (ROWS,))
    layer("Flatten", lambda nn: nn.Flatten(0, 2), (IMAGE,))
    layer("Unflatten", lambda nn: nn.Unflatten(1, (2, 3)), (ROWS,))
    layer("Unflatten", lambda nn: nn.Unflatten(-1, [3, 2]), (ROWS,))
    refuses("Unflatten", lambda nn: nn.Unflatten(1, 3), lambda nn: nn.Unflatten(1, (2, 3.0)))
    layer("Unfold", lambda nn: nn.Unfold(3), (IMAGE,))
    layer("Unfold", lambda nn: nn.Unfold((2, 3), dilation=2, padding=1, stride=(2, 1)), (IMAGE,))
    layer("Fold", lambda nn: nn.Fold((4, 5), (2, 2)), (R(2, 12, 12),))
    layer("Fold", lambda nn: nn.Fold((4, 5), 2, padding=1, stride=2), (R(2, 12, 9),))
    layer("PixelShuffle", lambda nn: nn.PixelShuffle(2), (IMAGE,), (R(8, 3, 3),))
    layer("PixelUnshuffle", lambda nn: nn.PixelUnshuffle(2), (R(2, 3, 4, 6),))
    layer("ChannelShuffle", lambda nn: nn.ChannelShuffle(2), (IMAGE,))
    layer("Upsample", lambda nn: nn.Upsample(scale_factor=2), (SEQ,), (IMAGE,), (VOLUME,))
    layer("Upsample", lambda nn: nn.Upsample((5, 11), mode="bilinear"), (IMAGE,))
    layer("Upsample", lambda nn: nn.Upsample(scale_factor=(1.5, 2), mode="bicubic", align_corners=True), (IMAGE,))
    layer("Upsample", lambda nn: nn.Upsample(size=13, mode="linear"), (SEQ,))
    layer("UpsamplingNearest2d", lambda nn: nn.UpsamplingNearest2d(scale_factor=3), (IMAGE,))
    layer("UpsamplingNearest2d", lambda nn: nn.UpsamplingNearest2d((3, 4)), (IMAGE,))
    layer("UpsamplingBilinear2d", lambda nn: nn.UpsamplingBilinear2d(scale_factor=2), (IMAGE,))
    layer("CosineSimilarity", lambda nn: nn.CosineSimilarity(), (ROWS, R(5, 6)), (IMAGE, R(2, 4, 8, 7)))
    layer("CosineSimilarity", lambda nn: nn.CosineSimilarity(dim=-1, eps=0.1), (VOLUME, R(2, 4, 5, 6, 7)))
    layer("PairwiseDistance", lambda nn: nn.PairwiseDistance(), (ROWS, R(5, 6)), (VEC, R(7)))
    layer("PairwiseDistance", lambda nn: nn.PairwiseDistance(1, 0.0, True), (ROWS, R(5, 6)))


# ---- dropout ---------------------------------------------------------------------------------------------------

def check_dropout():
    shapes = {"Dropout": (ROWS, IMAGE), "Dropout1d": (SEQ, SEQ[0]), "Dropout2d": (IMAGE, IMAGE[0]),
              "Dropout3d": (VOLUME, VOLUME[0]), "AlphaDropout": (ROWS, IMAGE), "FeatureAlphaDropout": (IMAGE, VOLUME)}
    for name, inputs in shapes.items():
        for p in (0.5, 0.2, 0.0, 1.0):
            layer(name, lambda nn: getattr(nn, name)(p), *((x,) for x in inputs))
        refuses(name, lambda nn: getattr(nn, name)(1.5), lambda nn: getattr(nn, name)(-0.1))
        agrees(name, lambda nn: repr(getattr(nn, name)(0.3, inplace=True)),
               lambda nn: getattr(nn, name)(0.9).eval()(inputs[0]) is inputs[0],
               lambda nn: torch.equal(getattr(nn, name)(0.9).train()(inputs[0]), inputs[0]))


# ---- normalization ------------------------------------------------------------------------------------------------

def check_norms():
    for shape in (6, (6,), [5, 6]):
        layer("LayerNorm", lambda nn: nn.LayerNorm(shape), (ROWS,), (R(2, 5, 6),))
        layer("RMSNorm", lambda nn: nn.RMSNorm(shape), (ROWS,), (R(2, 5, 6),))
    layer("LayerNorm", lambda nn: nn.LayerNorm(6, eps=1e-3, bias=False), (ROWS,))
    layer("LayerNorm", lambda nn: nn.LayerNorm(6, elementwise_affine=False), (ROWS,))
    layer("LayerNorm", lambda nn: nn.LayerNorm(6, dtype=torch.float64), (ROWS.double(),))
    refuses("LayerNorm", lambda nn: nn.LayerNorm(5)(ROWS))
    layer("RMSNorm", lambda nn: nn.RMSNorm(6, 1e-3, False), (ROWS,))
    layer("GroupNorm", lambda nn: nn.GroupNorm(2, 4), (SEQ,), (IMAGE,), (VOLUME,))
    layer("GroupNorm", lambda nn: nn.GroupNorm(4, 4, affine=False), (IMAGE,))
    layer("GroupNorm", lambda nn: nn.GroupNorm(1, 4, 1e-2, bias=False), (IMAGE,))
    refuses("GroupNorm", lambda nn: nn.GroupNorm(3, 4))
    layer("LocalResponseNorm", lambda nn: nn.LocalResponseNorm(2), (IMAGE,), (SEQ,))
    layer("LocalResponseNorm", lambda nn: nn.LocalResponseNorm(3, 0.1, 0.5, 2.0), (VOLUME,))
    # The value is exact. PyTorch adds its gradient up in a running sum, which rounds differently.
    for channels in (4, 9):
        for size in (1, 2, 3, 5):
            layer("CrossMapLRN2d", lambda nn: nn.CrossMapLRN2d(size, 0.3, 0.6, 2), (R(2, channels, 3, 3),),
                  grad_tolerance=1e-6, no_grad=size == 1)      # PyTorch's gradient for a window of 1 fails
            agrees("CrossMapLRN2d", lambda nn: nn.CrossMapLRN2d(size)(IMAGE))
    refuses("CrossMapLRN2d", lambda nn: nn.CrossMapLRN2d(3)(SEQ))

    inputs = {1: (SEQ, R(3, 4, 5)), 2: (IMAGE, R(3, 4, 2, 2)), 3: (VOLUME, R(3, 4, 2, 2, 2))}
    options = (dict(), dict(momentum=None), dict(affine=False), dict(track_running_stats=False), dict(bias=False),
               dict(eps=1e-2, momentum=0.7), dict(affine=True, track_running_stats=True))
    for dims, (first, second) in inputs.items():
        for kind in (f"BatchNorm{dims}d", f"InstanceNorm{dims}d"):
            unbatched = [(first[0],)] if kind[0] == "I" else []
            for option in options:
                layer(kind, lambda nn: getattr(nn, kind)(4, **option), (first,), (second,), (first,), *unbatched)
            refuses(kind, lambda nn: getattr(nn, kind)(4)(R(2, 4, 3, 3, 3, 3)), lambda nn: getattr(nn, kind)(4)(R(4)),
                    lambda nn: getattr(nn, kind)(5, affine=True)(first))
            agrees(kind, lambda nn: old_checkpoint(getattr(nn, kind)(4, track_running_stats=True)),
                   lambda nn: old_checkpoint(getattr(nn, kind)(4, track_running_stats=False), extra=True))
            lazy = "Lazy" + kind
            check_lazy(lazy, lambda nn: getattr(nn, lazy)(), first)
            check_lazy(lazy, lambda nn: getattr(nn, lazy)(affine=False, momentum=None), first)
            check_lazy(lazy, lambda nn: getattr(nn, lazy)(track_running_stats=False, bias=False), first)
    agrees("InstanceNorm1d", lambda nn: nn.InstanceNorm1d(9)(SEQ))
    layer("BatchNorm1d", lambda nn: nn.BatchNorm1d(6), (ROWS,), (R(9, 6),))
    layer("SyncBatchNorm", lambda nn: nn.SyncBatchNorm(4), (R(6, 4),), (SEQ,), (IMAGE,))
    layer("SyncBatchNorm", lambda nn: nn.SyncBatchNorm(4, momentum=None, bias=False), (IMAGE,), (IMAGE,))
    refuses("SyncBatchNorm", lambda nn: nn.SyncBatchNorm(4)(VEC), lambda nn: nn.SyncBatchNorm(0)(R(2, 0)))
    layer("SyncBatchNorm", lambda nn: nn.SyncBatchNorm.convert_sync_batchnorm(
        nn.Sequential(nn.Conv2d(4, 3, 2), nn.BatchNorm2d(3), nn.Sequential(nn.BatchNorm2d(3)))), (IMAGE,))


def old_checkpoint(module, extra=False):
    """Loading weights that were saved before batches were counted, with no version beside them."""
    state = dict(module.state_dict())
    state.pop("num_batches_tracked", None)
    if extra:
        state.update(running_mean=torch.zeros(4), running_var=torch.ones(4))
    return str(module.load_state_dict(state))


# ---- linear layers and embeddings --------------------------------------------------------------------------------------

def check_linear():
    layer("Linear", lambda nn: nn.Linear(6, 3), (ROWS,), (VEC[:6],), (R(2, 3, 4, 6),), (torch.zeros(0, 6),))
    layer("Linear", lambda nn: nn.Linear(6, 3, bias=False), (ROWS,))
    layer("Linear", lambda nn: nn.Linear(6, 3, dtype=torch.float64), (ROWS.double(),))
    layer("Linear", lambda nn: nn.Linear(0, 3), (torch.zeros(2, 0),))
    refuses("Linear", lambda nn: nn.Linear(5, 3)(ROWS), lambda nn: nn.Linear(6, 3)(ROWS.double()))
    layer("Bilinear", lambda nn: nn.Bilinear(6, 4, 3), (ROWS, R(5, 4)))
    layer("Bilinear", lambda nn: nn.Bilinear(6, 4, 3, bias=False), (ROWS, R(5, 4)))
    refuses("Bilinear", lambda nn: nn.Bilinear(0, 4, 3))
    check_lazy("LazyLinear", lambda nn: nn.LazyLinear(3), ROWS)
    check_lazy("LazyLinear", lambda nn: nn.LazyLinear(3, bias=False, dtype=torch.float64), ROWS.double())

    index = torch.tensor([[1, 2, 4, 5], [4, 3, 2, 9]])
    layer("Embedding", lambda nn: nn.Embedding(10, 3), (index,), (torch.tensor(3),), (index[:0],))
    layer("Embedding", lambda nn: nn.Embedding(10, 3, padding_idx=-6), (index,))
    layer("Embedding", lambda nn: nn.Embedding(10, 3, padding_idx=0, scale_grad_by_freq=True), (index,))
    layer("Embedding", lambda nn: nn.Embedding(10, 3, max_norm=1.0, norm_type=1.0), (index,), modes=(False,), no_grad=True)
    layer("Embedding", lambda nn: nn.Embedding.from_pretrained(R(10, 3, generator=torch.Generator().manual_seed(1))),
          (index,))
    layer("Embedding", lambda nn: nn.Embedding.from_pretrained(torch.ones(10, 3), freeze=False, padding_idx=2), (index,))
    agrees("Embedding", lambda nn: repr(nn.Embedding(10, 3, 1, 2.0, 1.0, True, True)))
    refuses("Embedding", lambda nn: nn.Embedding(10, 3, padding_idx=10), lambda nn: nn.Embedding(10, 3, padding_idx=-11),
            lambda nn: nn.Embedding(10, 3, _weight=torch.ones(3, 3)), lambda nn: nn.Embedding(2, 3)(index),
            lambda nn: nn.Embedding.from_pretrained(torch.ones(3)))
    flat, offsets = torch.tensor([1, 2, 4, 5, 4, 3, 2, 9]), torch.tensor([0, 4])
    for mode in ("sum", "mean", "max"):
        layer("EmbeddingBag", lambda nn: nn.EmbeddingBag(10, 3, mode=mode), (index,), (flat, offsets))
        layer("EmbeddingBag", lambda nn: nn.EmbeddingBag(10, 3, mode=mode, padding_idx=4), (index,))
    layer("EmbeddingBag", lambda nn: nn.EmbeddingBag(10, 3, mode="sum", include_last_offset=True),
          (flat, torch.tensor([0, 4, 8]), R(8)))
    layer("EmbeddingBag", lambda nn: nn.EmbeddingBag.from_pretrained(torch.ones(10, 3), mode="sum"), (index,))
    agrees("EmbeddingBag", lambda nn: repr(nn.EmbeddingBag(10, 3, 1.0, 1.0, True, "sum", padding_idx=-1)))
    refuses("EmbeddingBag", lambda nn: nn.EmbeddingBag(10, 3, padding_idx=10),
            lambda nn: nn.EmbeddingBag.from_pretrained(torch.ones(3)))


def check_lazy(name, make, x):
    """A lazy layer before its first input, after it, and filled from a saved state_dict."""
    if ONLY and name not in ONLY:
        return
    sides = []
    for nn in (real, mine):
        module = make(nn)
        before = (repr(module), [repr(p) for p in module.parameters()], list(module.state_dict()),
                  module.has_uninitialized_params(), type(module).__name__)
        torch.manual_seed(77)
        output, grads, _ = run(module, nn, (x,), {})
        params = list(module.named_parameters())
        sides.append((before, output, grads, params, OrderedDict(module.state_dict()), repr(module),
                      type(module).__name__, type(params[0][1]).__name__ if params else None,
                      len(module._forward_pre_hooks), len(module._load_state_dict_pre_hooks),
                      hasattr(module, "_load_hook")))
        saved = module.state_dict()
        waiting = make(nn)
        waiting.load_state_dict(saved)
        torch.manual_seed(77)
        sides[-1] += (outcome(lambda: run(waiting, nn, (x,), {})[0]), repr(waiting),
                      repr(make(nn).double()(x.double()).dtype))
    for i, (a, b) in enumerate(zip(*sides)):
        check(name, same(b, a), f"lazy part {i}: {a} {b}")
    # PyTorch cannot copy a lazy layer that has buffers; this can.
    check(name, repr(copy.deepcopy(make(mine))) == repr(make(mine)), "deepcopy")


# ---- convolutions, pooling and padding -----------------------------------------------------------------------------------

def check_convolutions():
    inputs = {1: (SEQ, SEQ[0]), 2: (IMAGE, IMAGE[0]), 3: (VOLUME, VOLUME[0])}
    plain = (dict(kernel_size=3), dict(kernel_size=2, stride=2, padding=1), dict(kernel_size=3, dilation=2, padding=2),
             dict(kernel_size=2, groups=2, bias=False), dict(kernel_size=3, padding="same"),
             dict(kernel_size=2, padding="same", padding_mode="circular"), dict(kernel_size=2, padding="valid"),
             dict(kernel_size=3, padding=1, padding_mode="reflect"), dict(kernel_size=3, padding=2, stride=2,
                                                                          padding_mode="replicate"),
             dict(kernel_size=3, padding=1, padding_mode="circular", dilation=1))
    turned = (dict(kernel_size=3), dict(kernel_size=2, stride=2, padding=1), dict(kernel_size=3, stride=2, output_padding=1),
              dict(kernel_size=2, groups=2, bias=False), dict(kernel_size=2, dilation=2))
    for dims, (batch, one) in inputs.items():
        kind = f"Conv{dims}d"
        for option in plain:
            if dims == 3 and option.get("padding_mode") == "reflect":
                option = dict(option, padding=(1, 1, 1))
            layer(kind, lambda nn: getattr(nn, kind)(4, 6, **option), (batch,), (one,))
        layer(kind, lambda nn: getattr(nn, kind)(4, 6, (1, 2, 3)[-dims:], padding=(0, 2, 1)[-dims:]), (batch,))
        refuses(kind, lambda nn: getattr(nn, kind)(4, 6, 3, groups=3), lambda nn: getattr(nn, kind)(3, 4, 3, groups=3),
                lambda nn: getattr(nn, kind)(4, 6, 3, groups=0), lambda nn: getattr(nn, kind)(4, 6, 3, padding="most"),
                lambda nn: getattr(nn, kind)(4, 6, 3, stride=2, padding="same"),
                lambda nn: getattr(nn, kind)(4, 6, 3, padding_mode="odd"), lambda nn: getattr(nn, kind)(5, 6, 3)(batch))
        check_lazy("Lazy" + kind, lambda nn: getattr(nn, "Lazy" + kind)(6, 3), batch)
        check_lazy("Lazy" + kind, lambda nn: getattr(nn, "Lazy" + kind)(6, 2, 2, 1, groups=2, bias=False), one)
        refuses("Lazy" + kind, lambda nn: getattr(nn, "Lazy" + kind)(6, 3)(VEC),
                lambda nn: getattr(nn, "Lazy" + kind)(6, 3, groups=3)(batch))

        kind = f"ConvTranspose{dims}d"
        for option in turned:
            layer(kind, lambda nn: getattr(nn, kind)(4, 6, **option), (batch,), (one,))
        bigger = tuple(2 * size for size in batch.shape[2:])
        layer(kind, lambda nn: getattr(nn, kind)(4, 6, 3, 2, 1), (batch, {"output_size": bigger}),
              (batch, {"output_size": (2, 6) + bigger}), (one, {"output_size": torch.Size((6,) + bigger)}))
        refuses(kind, lambda nn: getattr(nn, kind)(4, 6, 3, padding_mode="reflect"),
                lambda nn: getattr(nn, kind)(4, 6, 3, 2)(batch, output_size=(3,) * dims),
                lambda nn: getattr(nn, kind)(4, 6, 3, 2)(batch, output_size=(3,) * (dims + 1)))
        check_lazy("Lazy" + kind, lambda nn: getattr(nn, "Lazy" + kind)(6, 3), batch)
        check_lazy("Lazy" + kind, lambda nn: getattr(nn, "Lazy" + kind)(6, 2, 2, 1, 1, 2, False), one)


def check_pooling():
    inputs = {1: (SEQ, SEQ[0]), 2: (IMAGE, IMAGE[0]), 3: (VOLUME, VOLUME[0])}
    for dims, (batch, one) in inputs.items():
        both = ((batch,), (one,))
        kind = f"MaxPool{dims}d"
        for option in (dict(), dict(stride=1, padding=1), dict(ceil_mode=True), dict(dilation=2),
                       dict(return_indices=True)):
            layer(kind, lambda nn: getattr(nn, kind)(2, **option), *both)
        kind = f"AvgPool{dims}d"
        for option in (dict(), dict(stride=1, padding=1), dict(ceil_mode=True), dict(padding=1, count_include_pad=False)):
            layer(kind, lambda nn: getattr(nn, kind)(2, **option), *both)
        if dims > 1:
            layer(kind, lambda nn: getattr(nn, kind)(2, divisor_override=3), *both)
        kind = f"LPPool{dims}d"
        layer(kind, lambda nn: getattr(nn, kind)(2, 2), *both)
        layer(kind, lambda nn: getattr(nn, kind)(1, 3, stride=2, ceil_mode=True), (batch.abs(),))
        refuses(kind, lambda nn: getattr(nn, kind)(0, 2))
        for kind in (f"AdaptiveMaxPool{dims}d", f"AdaptiveAvgPool{dims}d"):
            layer(kind, lambda nn: getattr(nn, kind)(3), *both)
            layer(kind, lambda nn: getattr(nn, kind)((2, 1, 3)[-dims:]), *both)
            if dims > 1:
                layer(kind, lambda nn: getattr(nn, kind)((None, 1, 3)[-dims:]), *both)
        kind = f"AdaptiveMaxPool{dims}d"
        layer(kind, lambda nn: getattr(nn, kind)(2, return_indices=True), *both)
        kind = f"MaxUnpool{dims}d"
        pool = getattr(real, f"MaxPool{dims}d")(2, return_indices=True)
        layer(kind, lambda nn: getattr(nn, kind)(2), pool(R(2, 4, *(4,) * dims)),
              (*pool(batch), {"output_size": batch.shape}), (*pool(one), {"output_size": batch.shape[2:]}))
        agrees(kind, lambda nn: repr(getattr(nn, kind)(3, 2, 1)))
        if dims > 1:
            kind = f"FractionalMaxPool{dims}d"
            samples = torch.rand(2, 4, dims)
            layer(kind, lambda nn: getattr(nn, kind)(2, output_size=3), (batch,))
            layer(kind, lambda nn: getattr(nn, kind)(2, output_ratio=0.5, return_indices=True), (batch,))
            layer(kind, lambda nn: getattr(nn, kind)(2, 3, _random_samples=samples), (batch,))
            refuses(kind, lambda nn: getattr(nn, kind)(2), lambda nn: getattr(nn, kind)(2, 3, 0.5),
                    lambda nn: getattr(nn, kind)(2, output_ratio=1.5))
    refuses("FractionalMaxPool3d", lambda nn: nn.FractionalMaxPool3d(0, 3), lambda nn: nn.FractionalMaxPool3d((2, 0, 1), 3))


def check_padding():
    inputs = {1: (SEQ, SEQ[0]), 2: (IMAGE, IMAGE[0]), 3: (VOLUME, VOLUME[0])}
    for dims, (batch, one) in inputs.items():
        uneven = (1, 2, 0, 1, 2, 0)[:2 * dims]
        for kind in ("CircularPad", "ReflectionPad", "ReplicationPad", "ZeroPad"):
            kind = f"{kind}{dims}d"
            for amount in (1, uneven):
                layer(kind, lambda nn: getattr(nn, kind)(amount), (batch,), (one,))
        kind = f"ConstantPad{dims}d"
        for amount, value in ((1, 3.5), (uneven, 0)):
            layer(kind, lambda nn: getattr(nn, kind)(amount, value), (batch,), (one,))
        refuses(f"CircularPad{dims}d", lambda nn: getattr(nn, f"CircularPad{dims}d")(1)(R(2, 2, 2, 2, 2, 2)))


# ---- losses -----------------------------------------------------------------------------------------------------------------

def check_losses():
    scores, classes = R(5, 4), torch.tensor([1, 0, 3, 2, 1])
    logs, chances = scores.log_softmax(1), R(5, 4).sigmoid()
    yes_no, signs = (R(5, 4) > 0).float(), (R(5, 4) > 0).float() * 2 - 1
    weight, small = torch.tensor([0.1, 2.0, 1.0, 0.5]), R(5, 4) * 0.1
    rows_sign = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0])
    labels = torch.tensor([[3, 0, -1, 1], [0, 1, 2, 3], [-1, 1, 1, 1], [2, -1, 0, 0], [1, 3, -1, 2]])
    steps = R(12, 3, 5).log_softmax(2)
    spelled = (torch.randint(1, 5, (3, 4)), torch.tensor([12, 10, 12]), torch.tensor([4, 2, 3]))
    cases = {
        "L1Loss": [((), (scores, small))], "MSELoss": [((), (scores, small))],
        "SmoothL1Loss": [((), (scores, small)), (dict(beta=0.3), (scores, small))],
        "HuberLoss": [((), (scores, small)), (dict(delta=0.3), (scores, small))],
        "NLLLoss": [((), (logs, classes)), (dict(weight=weight, ignore_index=1), (logs, classes))],
        "NLLLoss2d": [((), (R(2, 4, 3, 3).log_softmax(1), torch.randint(0, 4, (2, 3, 3))))],
        "CrossEntropyLoss": [((), (scores, classes)), ((), (scores, chances)), ((), (scores[0], classes[0])),
                             (dict(weight=weight, label_smoothing=0.1, ignore_index=3), (scores, classes))],
        "KLDivLoss": [((), (logs, chances)), (dict(log_target=True), (logs, small))],
        "BCELoss": [((), (chances, yes_no)), (dict(weight=weight), (chances, yes_no))],
        "BCEWithLogitsLoss": [((), (scores, yes_no)), (dict(weight=weight, pos_weight=weight * 2), (scores, yes_no))],
        "PoissonNLLLoss": [((), (scores, yes_no * 3)), (dict(log_input=False, full=True), (chances, yes_no * 3))],
        "GaussianNLLLoss": [((), (scores, small, chances)), (dict(full=True, eps=0.1), (scores, small, chances))],
        "SoftMarginLoss": [((), (scores, signs))],
        "HingeEmbeddingLoss": [((), (scores, signs)), (dict(margin=2.0), (scores, signs))],
        "CosineEmbeddingLoss": [((), (scores, small, rows_sign)), (dict(margin=0.3), (scores, small, rows_sign))],
        "MarginRankingLoss": [((), (scores, small, signs)), (dict(margin=0.3), (scores, small, signs))],
        "MultiLabelMarginLoss": [((), (scores, labels))],
        "MultiLabelSoftMarginLoss": [((), (scores, yes_no)), (dict(weight=weight), (scores, yes_no))],
        "MultiMarginLoss": [((), (scores, classes)), (dict(p=2, margin=0.5, weight=weight), (scores, classes))],
        "TripletMarginLoss": [((), (scores, small, chances)),
                              (dict(margin=2.0, p=1.0, swap=True), (scores, small, chances))],
        "TripletMarginWithDistanceLoss": [((), (scores, small, chances)),
                                          (dict(margin=2.0, swap=True, distance_function=cosine_gap),
                                           (scores, small, chances))],
        "CTCLoss": [((), (steps, *spelled)), (dict(blank=4, zero_infinity=True), (steps, spelled[0] - 1, *spelled[1:]))],
    }
    for name, made in cases.items():
        for options, args in made:
            for reduction in ("mean", "sum", "none"):
                layer(name, lambda nn: getattr(nn, name)(**dict(options), reduction=reduction), args,
                      learns=name != "SoftMarginLoss")
            if name not in ("GaussianNLLLoss", "TripletMarginWithDistanceLoss", "HuberLoss", "CTCLoss"):
                for old in (dict(size_average=False), dict(reduce=False), dict(size_average=True, reduce=True)):
                    layer(name, lambda nn: getattr(nn, name)(**dict(options), **old), args,
                          learns=name != "SoftMarginLoss")
        refuses(name, lambda nn: getattr(nn, name)(reduction="most")(*args))
    layer("KLDivLoss", lambda nn: nn.KLDivLoss(reduction="batchmean"), (logs, chances))
    refuses("HuberLoss", lambda nn: nn.HuberLoss(delta="1"))
    refuses("MultiMarginLoss", lambda nn: nn.MultiMarginLoss(p=3), lambda nn: nn.MultiMarginLoss(weight=scores))
    refuses("TripletMarginLoss", lambda nn: nn.TripletMarginLoss(margin=0))
    refuses("TripletMarginWithDistanceLoss", lambda nn: nn.TripletMarginWithDistanceLoss(margin=-1.0))

    for option in (dict(), dict(bias=True, reduction="sum", label_smoothing=0.1), dict(weight=weight, reduction="none")):
        layer("LinearCrossEntropyLoss", lambda nn: nn.LinearCrossEntropyLoss(6, 4, **option), (ROWS, classes))
    refuses("LinearCrossEntropyLoss", lambda nn: nn.LinearCrossEntropyLoss(6, 4, weight=torch.ones(3)),
            lambda nn: nn.LinearCrossEntropyLoss(6, 4, label_smoothing=1.5))
    options = lambda nn: nn.LinearCrossEntropyOptions
    agrees("LinearCrossEntropyOptions", lambda nn: repr(options(nn)()), lambda nn: options(nn)() == options(nn)(),
           lambda nn: repr(options(nn)(True, 4, None, "compact", torch.float32)),
           lambda nn: hash(options(nn)()) == hash(options(nn)()))
    refuses("LinearCrossEntropyOptions", lambda nn: options(nn)(acc_policy="odd"),
            lambda nn: options(nn)(chunking_method="aspect_ratio:0"), lambda nn: options(nn)(batch_chunk_size=0),
            lambda nn: options(nn)(acc_dtype=torch.int64), lambda nn: setattr(options(nn)(), "acc_dtype", None))

    for option in (dict(cutoffs=[2, 5]), dict(cutoffs=[3], div_value=2.0, head_bias=True), dict(cutoffs=[2, 3, 7])):
        make = lambda nn: nn.AdaptiveLogSoftmaxWithLoss(8, 10, **option)
        x = R(6, 8)
        layer("AdaptiveLogSoftmaxWithLoss", make, (x, torch.tensor([0, 9, 4, 2, 2, 6])), (x, torch.tensor([0] * 6)),
              (x[:1], torch.tensor([9])), (x[0], torch.tensor(5)))
        agrees("AdaptiveLogSoftmaxWithLoss", lambda nn: make(nn).log_prob(x), lambda nn: make(nn).predict(x),
               lambda nn: type(make(nn)(x, torch.zeros(6, dtype=torch.int64))).__name__)
        refuses("AdaptiveLogSoftmaxWithLoss", lambda nn: make(nn)(x, torch.tensor([0, 10, 0, 0, 0, 0])),
                lambda nn: make(nn)(x, torch.zeros(5, dtype=torch.int64)), lambda nn: make(nn)(x, torch.zeros(6, 1)),
                lambda nn: make(nn)(x, torch.tensor(1)), lambda nn: make(nn)(x[0], torch.tensor([1])))
    refuses("AdaptiveLogSoftmaxWithLoss", *(lambda nn, cut=cut: nn.AdaptiveLogSoftmaxWithLoss(8, 10, cut)
                                            for cut in ([], [0, 2], [5, 2], [2, 2], [2, 10], [2.5])))


def cosine_gap(a, b):
    return 1.0 - torch.nn.functional.cosine_similarity(a, b)


# ---- recurrent layers ---------------------------------------------------------------------------------------------------------

def check_recurrent():
    sequence = R(7, 3, 5)
    options = (dict(), dict(num_layers=2), dict(bidirectional=True), dict(bias=False), dict(batch_first=True),
               dict(num_layers=3, bidirectional=True, dropout=0.4), dict(num_layers=2, dropout=0.3, batch_first=True),
               dict(dtype=torch.float64))
    kinds = [("RNN", {}), ("RNN", {"nonlinearity": "relu"}), ("GRU", {}), ("LSTM", {}), ("LSTM", {"proj_size": 2})]
    for kind, extra in kinds:
        for option in options:
            option = dict(option, **extra)
            places = option.get("num_layers", 1) * (2 if option.get("bidirectional") else 1)
            dtype = option.get("dtype", torch.float32)
            x = sequence.to(dtype)
            batch = x.shape[0 if option.get("batch_first") else 1]

            def state(size, *shape):
                return R(places, *shape, size, dtype=dtype)

            given = option.get("proj_size", 4)
            hidden, one = state(given, batch), state(given)
            if kind == "LSTM":
                hidden, one = (hidden, state(4, batch)), (one, state(4))
            make = lambda nn: getattr(nn, kind)(5, 4, **option)
            # All exact but the LSTM's gradients: PyTorch works its gates in place, on strided views, where its
            # loops round some products differently from the same loops over packed numbers.
            close = 1e-6 if kind == "LSTM" else 0.0
            calls = [(x,), (x, hidden), (x[:, 0],), (x[:, 0], one), (x[:1, :1] if batch == 3 else x[:1],)]
            layer(kind, make, *calls, grad_tolerance=close)
            packs = [real.utils.rnn.pack_padded_sequence(x, lengths, option.get("batch_first", False), ordered)
                     for lengths, ordered in (([x.shape[0]] + [2] * (batch - 1), True),
                                              (list(range(1, batch + 1)), False))
                     if not (option.get("batch_first") and max(lengths) > x.shape[1])]
            layer(kind, make, *[(p,) for p in packs], *[(p, hidden) for p in packs], grad_tolerance=close)
        refuses(kind, lambda nn: getattr(nn, kind)(5, 4, dropout=2.0), lambda nn: getattr(nn, kind)(5, 4, dropout=True),
                lambda nn: getattr(nn, kind)(0, 4), lambda nn: getattr(nn, kind)(5, 0),
                lambda nn: getattr(nn, kind)(5, 4, num_layers=0), lambda nn: getattr(nn, kind)(5.0, 4),
                lambda nn: getattr(nn, kind)(5, 4, bias=1), lambda nn: getattr(nn, kind)(5, 4, batch_first=1),
                lambda nn: getattr(nn, kind)(6, 4)(sequence), lambda nn: getattr(nn, kind)(5, 4)(R(2, 3, 4, 5)),
                lambda nn: getattr(nn, kind)(5, 4)(sequence.double()),
                lambda nn: getattr(nn, kind)(5, 4)(sequence, (R(1, 2, 4),) * 2 if kind == "LSTM" else R(1, 2, 4)),
                lambda nn: getattr(nn, kind)(5, 4)(sequence, (R(2, 4),) * 2 if kind == "LSTM" else R(2, 4)),
                lambda nn: getattr(nn, kind)(5, 4)(torch.zeros(0, 3, 5)))
        agrees(kind, lambda nn: getattr(nn, kind)(5, 4, 2).all_weights, lambda nn: len(getattr(nn, kind)(5, 4)._flat_weights),
               lambda nn: getattr(nn, kind)(5, 4, 2, bidirectional=True)._flat_weights_names,
               lambda nn: getattr(nn, kind)(5, 4).flatten_parameters())
    layer("RNN", lambda nn: nn.RNN(5, 4, 2, "relu", False), (sequence,))
    refuses("RNN", lambda nn: nn.RNN(5, 4, nonlinearity="odd"), lambda nn: nn.RNN(5, 4, proj_size=2))
    refuses("GRU", lambda nn: nn.GRU(5, 4, proj_size=2))
    refuses("LSTM", lambda nn: nn.LSTM(5, 4, proj_size=4), lambda nn: nn.LSTM(5, 4, proj_size=-1))
    layer("RNNBase", lambda nn: nn.RNNBase("GRU", 5, 4, 2, bidirectional=True))
    layer("RNNBase", lambda nn: nn.RNNBase("LSTM", 5, 4, proj_size=2, bias=False))
    refuses("RNNBase", lambda nn: nn.RNNBase("ODD", 5, 4))
    layer("RNNCellBase", lambda nn: nn.RNNCellBase(5, 4, True, 3))
    layer("RNNCellBase", lambda nn: nn.RNNCellBase(5, 4, False, 1))

    x = R(3, 5)
    for kind, option in (("RNNCell", {}), ("RNNCell", {"nonlinearity": "relu"}), ("GRUCell", {}), ("LSTMCell", {})):
        for bias in (True, False):
            hidden = (R(3, 4), R(3, 4)) if kind == "LSTMCell" else R(3, 4)
            one = (R(4), R(4)) if kind == "LSTMCell" else R(4)
            layer(kind, lambda nn: getattr(nn, kind)(5, 4, bias, **option), (x,), (x, hidden), (x[0],), (x[0], one))
        refuses(kind, lambda nn: getattr(nn, kind)(5, 4)(sequence), lambda nn: getattr(nn, kind)(6, 4)(x),
                lambda nn: getattr(nn, kind)(5, 4)(x, (R(2, 4),) * 2 if kind == "LSTMCell" else R(2, 4)),
                lambda nn: getattr(nn, kind)(5, 4)(x, (R(2, 3, 4),) * 2 if kind == "LSTMCell" else R(2, 3, 4)))
    refuses("RNNCell", lambda nn: nn.RNNCell(5, 4, nonlinearity="odd")(x))


# ---- attention and transformers --------------------------------------------------------------------------------------------------

def check_attention():
    x, y, z = R(5, 3, 8), R(6, 3, 8), R(6, 3, 8)
    ahead = torch.ones(5, 5).triu(1).bool()
    padding = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 1, 1], [0, 1, 1, 1, 1]]).bool()
    holes = torch.tensor([[0, 0, 1, 0, 0], [0, 0, 0, 1, 1], [1, 1, 0, 1, 0]]).bool()
    added = R(5, 5)
    name = "MultiheadAttention"
    options = (dict(), dict(bias=False), dict(dropout=0.3), dict(add_bias_kv=True, add_zero_attn=True), dict(num_heads=1),
               dict(dtype=torch.float64))
    for option in options:
        option = dict(dict(embed_dim=8, num_heads=2), **option)
        dtype = option.get("dtype", torch.float32)
        a, b, c = x.to(dtype), y.to(dtype), z.to(dtype)
        layer(name, lambda nn: nn.MultiheadAttention(**option), (a, b, c), (a, b, b), (a, a, a, {"need_weights": False}),
              (a, a, a, {"attn_mask": ahead}), (a[:, 0], b[:, 0], c[:, 0]),
              (a, a, a, {"attn_mask": ahead, "is_causal": True, "need_weights": False}),
              (a, a, a, {"key_padding_mask": padding, "average_attn_weights": False}),
              (a, a, a, {"attn_mask": added.to(dtype), "key_padding_mask": padding}))
    layer(name, lambda nn: nn.MultiheadAttention(8, 2, kdim=5, vdim=7), (x, R(6, 3, 5), R(6, 3, 7)))
    refuses(name, lambda nn: nn.MultiheadAttention(8, 3), lambda nn: nn.MultiheadAttention(0, 1),
            lambda nn: nn.MultiheadAttention(8, 2)(x, x, x, is_causal=True),
            lambda nn: nn.MultiheadAttention(8, 2)(x, x, x, attn_mask=ahead.long()))
    batches = x.transpose(0, 1)
    masks = [dict(), dict(need_weights=False), dict(attn_mask=ahead), dict(key_padding_mask=holes),
             dict(key_padding_mask=holes, attn_mask=ahead, average_attn_weights=False), dict(attn_mask=added),
             dict(attn_mask=torch.stack([ahead] * 6)), dict(key_padding_mask=torch.ones(3, 5).bool())]
    for option in (dict(), dict(bias=False)):
        make = lambda nn: nn.MultiheadAttention(8, 2, batch_first=True, **option)
        layer(name, make, *((batches, batches, batches, mask) for mask in masks[:-1]))
        # Evaluating without gradients, PyTorch takes a fast path that adds in another order.
        for grad in (True, False):
            layer(name, make, *((batches, batches, batches, mask) for mask in masks), (batches[0],) * 3, no_grad=not grad,
                  tolerance=1e-6)

    layers = {"TransformerEncoderLayer": (dict(), dict(norm_first=True), dict(activation="gelu"), dict(bias=False),
                                          dict(activation=torch.tanh), dict(dropout=0.0, dtype=torch.float64),
                                          dict(batch_first=True), dict(batch_first=True, norm_first=True))}
    layers["TransformerDecoderLayer"] = layers["TransformerEncoderLayer"]
    for option in layers["TransformerEncoderLayer"]:
        dtype = option.get("dtype", torch.float32)
        first = option.get("batch_first", False)
        src, memory = (t.transpose(0, 1).to(dtype) if first else t.to(dtype) for t in (x, y))
        looks = [dict(), dict(src_mask=ahead), dict(src_key_padding_mask=padding), dict(src_key_padding_mask=holes),
                 dict(src_mask=ahead, src_key_padding_mask=padding, is_causal=True),
                 dict(src_mask=(added * (added > 0.5)).to(dtype))]
        make = lambda nn: nn.TransformerEncoderLayer(8, 2, 16, **option)
        layer("TransformerEncoderLayer", make, *((src, look) for look in looks), (src[0],))
        layer("TransformerEncoderLayer", make, *((src, look) for look in looks), no_grad=True, tolerance=2e-6)
        stack = lambda nn: nn.TransformerEncoder(nn.TransformerEncoderLayer(8, 2, 16, **option), 2,
                                                 nn.LayerNorm(8, dtype=dtype))
        looks = [{("mask" if k == "src_mask" else k): v for k, v in look.items()} for look in looks]
        layer("TransformerEncoder", stack, *((src, look) for look in looks))
        layer("TransformerEncoder", stack, *((src, look) for look in looks), no_grad=True, tolerance=2e-6)

        make = lambda nn: nn.TransformerDecoderLayer(8, 2, 16, **option)
        looks = [dict(), dict(tgt_mask=ahead), dict(tgt_mask=ahead, tgt_is_causal=True),
                 dict(tgt_key_padding_mask=padding, memory_key_padding_mask=torch.zeros(3, 6).bool()),
                 dict(memory_mask=torch.zeros(5, 6).bool())]
        layer("TransformerDecoderLayer", make, *((src, memory, look) for look in looks), (src[0], memory[0]))
        layer("TransformerDecoderLayer", make, *((src, memory, look) for look in looks), no_grad=True, tolerance=2e-6)
        layer("TransformerDecoder", lambda nn: nn.TransformerDecoder(nn.TransformerDecoderLayer(8, 2, 16, **option), 2),
              *((src, memory, look) for look in looks))
    agrees("TransformerEncoder", *(lambda nn, kw=kw: told(nn, kw) for kw in (
        {}, dict(batch_first=True), dict(batch_first=True, bias=False), dict(batch_first=True, nhead=1),
        dict(batch_first=True, activation=torch.tanh), dict(norm_first=True))))
    refuses("TransformerEncoderLayer", lambda nn: nn.TransformerEncoderLayer(8, 2, activation="odd"),
            lambda nn: nn.TransformerEncoderLayer(8, 3))
    refuses("TransformerDecoderLayer", lambda nn: nn.TransformerDecoderLayer(8, 2, activation="odd"))

    for option in (dict(), dict(batch_first=True), dict(norm_first=True, bias=False, activation="gelu")):
        src, tgt = (y.transpose(0, 1), x.transpose(0, 1)) if option.get("batch_first") else (y, x)
        make = lambda nn: nn.Transformer(8, 2, 2, 2, 16, **option)
        causal = real.Transformer.generate_square_subsequent_mask(5)
        layer("Transformer", make, (src, tgt), (src, tgt, {"tgt_mask": causal, "tgt_is_causal": True}),
              (src, tgt, {"tgt_mask": causal}), (src, tgt, {"tgt_key_padding_mask": padding}))
        layer("Transformer", make, (src, tgt, {"tgt_mask": causal}),
              (src, tgt, {"src_key_padding_mask": torch.tensor([[0] * 6, [0] * 4 + [1] * 2, [0, 1, 1, 1, 1, 1]]).bool()}),
              no_grad=True, tolerance=3e-6)
        refuses("Transformer", lambda nn: make(nn)(src, R(5, 4, 8)), lambda nn: make(nn)(src, tgt[..., :4]))
    agrees("Transformer", lambda nn: nn.Transformer.generate_square_subsequent_mask(4),
           lambda nn: nn.Transformer.generate_square_subsequent_mask(3, dtype=torch.float64),
           lambda nn: type(nn.Transformer(8, 2, 1, 1, 8, custom_encoder=nn.Identity()).encoder).__name__)


def told(nn, options):
    """What making an encoder warns of, and whether it will leave out padding."""
    options = dict(options)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        stack = nn.TransformerEncoder(nn.TransformerEncoderLayer(8, options.pop("nhead", 2), 16, **options), 1)
    return [str(w.message) for w in seen if "nested" in str(w.message)], stack.use_nested_tensor


# ---- containers --------------------------------------------------------------------------------------------------------------------

def check_containers():
    small = lambda nn: [nn.Linear(6, 6), nn.ReLU(), nn.Linear(6, 6), nn.Linear(6, 6)]
    layer("Sequential", lambda nn: nn.Sequential(*small(nn)), (ROWS,))
    layer("Sequential", lambda nn: nn.Sequential(OrderedDict(zip("abcd", small(nn)))), (ROWS,))
    layer("Sequential", lambda nn: nn.Sequential(), (ROWS,))
    changes = (
        lambda s, nn: s.append(nn.Tanh()), lambda s, nn: s.insert(1, nn.Tanh()), lambda s, nn: s.insert(-1, nn.Tanh()),
        lambda s, nn: s.extend([nn.Tanh(), nn.ReLU()]), lambda s, nn: s.pop(1), lambda s, nn: s.pop(-1),
        lambda s, nn: s.__delitem__(slice(1, 3)), lambda s, nn: s.__delitem__(0), lambda s, nn: s.__setitem__(1, nn.Tanh()),
        lambda s, nn: s.__setitem__(-1, nn.Tanh()), lambda s, nn: s[1:], lambda s, nn: s[-2], lambda s, nn: s[::2],
        lambda s, nn: s.__setitem__(9, nn.Tanh()), lambda s, nn: s[9], lambda s, nn: s["a"], lambda s, nn: len(s),
        lambda s, nn: [type(m).__name__ for m in s], lambda s, nn: s.append(3), lambda s, nn: s.insert(9, nn.Tanh()),
        lambda s, nn: s + type(s)(nn.Tanh()) if type(s).__name__ == "Sequential" else s + [nn.Tanh()],
        lambda s, nn: s + 3, lambda s, nn: s.__iadd__(type(s)(nn.Tanh()) if type(s).__name__ == "Sequential" else [nn.Tanh()]),
        lambda s, nn: s * 2, lambda s, nn: 2 * s, lambda s, nn: s * 0, lambda s, nn: s * 1.5, lambda s, nn: s.__imul__(3),
        lambda s, nn: s.extend(3), lambda s, nn: s("no"), lambda s, nn: [d for d in dir(s) if d.isdigit()])
    for change in changes:
        agrees("Sequential", lambda nn: changed(nn.Sequential(*small(nn)), nn, change))
        agrees("ModuleList", lambda nn: changed(nn.ModuleList(small(nn)), nn, change))
    layer("ModuleList", lambda nn: nn.ModuleList(small(nn) + [nn.Sequential(*small(nn))] * 2))
    layer("ModuleList", lambda nn: nn.ModuleList())
    named = lambda nn: nn.ModuleDict(OrderedDict(b=nn.Linear(2, 3), a=nn.ReLU()))
    layer("ModuleDict", named)
    for change in (
            lambda s, nn: s.update({"c": nn.Tanh()}), lambda s, nn: s.update([["c", nn.Tanh()], ["a", nn.Tanh()]]),
            lambda s, nn: s.update(named(nn)), lambda s, nn: s.update(3), lambda s, nn: s.update([3]),
            lambda s, nn: s.update([[1, 2, 3]]), lambda s, nn: s.pop("a"), lambda s, nn: s.pop("z"), lambda s, nn: s.clear(),
            lambda s, nn: list(s), lambda s, nn: list(s.keys()), lambda s, nn: len(list(s.items())), lambda s, nn: len(s),
            lambda s, nn: [repr(v) for v in s.values()], lambda s, nn: "a" in s, lambda s, nn: s.__delitem__("b"),
            lambda s, nn: s.__setitem__("x.y", nn.Tanh()), lambda s, nn: s["b"], lambda s, nn: s["z"],
            lambda s, nn: s.__setitem__("pop", nn.Tanh())):
        agrees("ModuleDict", lambda nn: changed(named(nn), nn, change))
    values = lambda: [torch.ones(2, 3), real.Parameter(torch.zeros(4, dtype=torch.float64)), "words", 3, torch.arange(2) * 1.0]
    layer("ParameterList", lambda nn: nn.ParameterList(values()[:2]))
    for change in (
            lambda s, nn: s.append(torch.ones(1)), lambda s, nn: s.extend([torch.ones(1), "x"]), lambda s, nn: s.extend(3),
            lambda s, nn: s.extend(torch.ones(2)), lambda s, nn: s[0], lambda s, nn: s[-1], lambda s, nn: s[1:3],
            lambda s, nn: s[9], lambda s, nn: s.__setitem__(0, torch.zeros(2)), lambda s, nn: s.__setitem__(2, "y"),
            lambda s, nn: len(s), lambda s, nn: len(list(s)), lambda s, nn: s(1), lambda s, nn: s.__iadd__([torch.ones(2)])):
        agrees("ParameterList", lambda nn: changed(nn.ParameterList(values()), nn, change))
    keyed = lambda nn: nn.ParameterDict(dict(zip("edcba", values())))
    layer("ParameterDict", lambda nn: nn.ParameterDict({"b": torch.ones(2), "a": torch.zeros(3, 3)}))
    for change in (
            lambda s, nn: s.update({"z": torch.ones(1), "y": torch.ones(2)}), lambda s, nn: s.update([("q", torch.ones(1))]),
            lambda s, nn: s.update(3), lambda s, nn: s.update([(1, 2, 3)]), lambda s, nn: s.update([3]),
            lambda s, nn: s.pop("a"), lambda s, nn: s.popitem(), lambda s, nn: s.clear(), lambda s, nn: s.copy(),
            lambda s, nn: s.get("a"), lambda s, nn: s.get("zz", 5), lambda s, nn: s.setdefault("new", torch.ones(1)),
            lambda s, nn: s.setdefault("a"), lambda s, nn: list(s), lambda s, nn: list(reversed(s)), lambda s, nn: len(s),
            lambda s, nn: s.fromkeys(["p", "q"], torch.ones(2)), lambda s, nn: list(s.keys()), lambda s, nn: list(s.items()),
            lambda s, nn: list(s.values()), lambda s, nn: "a" in s, lambda s, nn: s.__delitem__("a"), lambda s, nn: s["zz"],
            lambda s, nn: s.__setitem__(3, torch.ones(1)), lambda s, nn: s | {"k": torch.ones(1)},
            lambda s, nn: s.__ior__({"k": torch.ones(1)}), lambda s, nn: s("no"),
            lambda s, nn: s.__ror__(nn.ParameterDict({"k": torch.ones(1)}))):
        agrees("ParameterDict", lambda nn: changed(keyed(nn), nn, change))
    layer("Container", lambda nn: nn.Container(a=nn.Linear(2, 3), b=nn.ReLU()))
    layer("DataParallel", lambda nn: nn.DataParallel(nn.Linear(6, 3)), (ROWS,))


def changed(module, nn, change):
    """What a change gives back, and the module after it."""
    result = outcome(change, module, nn)
    if isinstance(result, (real.Module, mine.Module)):
        result = repr(result), dict(result.state_dict())
    return result, repr(module), dict(module.state_dict()), list(module._modules)


# ---- Module itself -------------------------------------------------------------------------------------------------------------------

def net(nn):
    """A model with every kind of member: shared, missing, saved and unsaved."""

    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.lin = nn.Linear(width, width)
            self.norm = nn.BatchNorm1d(width)
            self.scale = torch.nn.Parameter(torch.ones(width))
            self.nothing = None
            self.register_parameter("absent", None)
            self.register_buffer("seen", torch.zeros(1))
            self.register_buffer("scratch", torch.ones(2), persistent=False)
            self.register_buffer("empty", None)
            self.count = torch.tensor(3)

        def forward(self, x, twice=False):
            x = self.norm(self.lin(x)) * self.scale
            return x * 2 if twice else x

        def extra_repr(self):
            return "one=1\ntwo=2"

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = Block(6)
            self.rest = nn.ModuleList([Block(6), nn.Sequential(Block(6), nn.ReLU())])
            self.tied = self.first.lin
            self.out = nn.Linear(6, 2)
            self.out.bias = nn.Linear(2, 2).bias

        def forward(self, x, twice=False):
            x = self.first(x, twice=twice)
            for block in self.rest:
                x = block(x)
            return self.out(self.tied(x))

    return Net()


def check_module():
    name = "Module"
    layer(name, net, (ROWS,), (ROWS, {"twice": True}))
    layer(name, net, (ROWS.double(),), dtype=torch.float64)
    layer(name, lambda nn: nn.Module())
    names = lambda pairs: [n for n, _ in pairs]
    agrees(
        name, lambda nn: names(net(nn).named_parameters()), lambda nn: names(net(nn).named_parameters("pre")),
        lambda nn: names(net(nn).named_parameters(recurse=False)), lambda nn: names(net(nn).first.named_parameters(recurse=False)),
        lambda nn: names(net(nn).named_parameters(remove_duplicate=False)), lambda nn: names(net(nn).named_buffers()),
        lambda nn: names(net(nn).named_buffers("p", recurse=False)), lambda nn: names(net(nn).named_children()),
        lambda nn: names(net(nn).named_modules()), lambda nn: names(net(nn).named_modules(prefix="p", remove_duplicate=False)),
        lambda nn: [type(m).__name__ for m in net(nn).modules()], lambda nn: [type(m).__name__ for m in net(nn).children()],
        lambda nn: len(list(net(nn).parameters())), lambda nn: len(list(net(nn).buffers())),
        lambda nn: list(net(nn).state_dict(prefix="q.")), lambda nn: [t.requires_grad for t in net(nn).state_dict(keep_vars=True).values()],
        lambda nn: list(net(nn).state_dict(destination=OrderedDict(x=1))), lambda nn: names(net(nn)._parameters.items()),
        lambda nn: order_of_apply(net(nn)), lambda nn: [m.training for m in net(nn).eval().modules()],
        lambda nn: [m.training for m in net(nn).eval().train().modules()], lambda nn: net(nn).train(1),
        lambda nn: [p.requires_grad for p in net(nn).requires_grad_(False).parameters()],
        lambda nn: sorted(set(dir(net(nn))) & {"first", "rest", "out", "training", "forward", "scale"}),
        lambda nn: repr(net(nn).get_submodule("rest.1.0")), lambda nn: net(nn).get_submodule("rest.7"),
        lambda nn: net(nn).get_submodule("") is None, lambda nn: net(nn).first.get_submodule("count"),
        lambda nn: net(nn).get_parameter("rest.1.0.lin.bias"), lambda nn: net(nn).get_parameter("first.seen"),
        lambda nn: net(nn).get_parameter("first.no"), lambda nn: net(nn).get_buffer("first.seen"),
        lambda nn: net(nn).get_buffer("first.scale"), lambda nn: net(nn).get_buffer("first.no"),
        lambda nn: changed(net(nn), nn, lambda m, nn: m.set_submodule("rest.1.1", nn.Tanh())),
        lambda nn: net(nn).set_submodule("", nn.Tanh()), lambda nn: net(nn).set_submodule("first", 3),
        lambda nn: net(nn).set_submodule("new", nn.Tanh(), strict=True), lambda nn: net(nn).set_submodule("new", nn.Tanh()),
        lambda nn: nn.Module(3), lambda nn: nn.Module(a=3), lambda nn: nn.Module()(3), lambda nn: net(nn).missing)
    for kind in ("double", "half", "float", "cpu"):
        agrees(name, lambda nn: dict(getattr(net(nn), kind)().state_dict()))
    agrees(name, *(lambda nn, args=args, kw=kw: dict(net(nn).to(*args, **kw).state_dict()) for args, kw in (
        ((torch.float64,), {}), ((), {"dtype": torch.float16}), (("cpu",), {}), (("cpu", torch.float64), {}),
        ((DOUBLE,), {}), ((torch.int64,), {}), ((), {"odd": 1}), ((torch.device("cpu"),), {}),
        ((torch.float64, True), {}))))
    agrees(name, lambda nn: dict(net(nn).type(torch.float64).state_dict()), lambda nn: type(net(nn).cuda()),
           lambda nn: [t.shape for t in net(nn).to_empty(device="cpu").state_dict().values()],
           lambda nn: list(net(nn).share_memory().state_dict()))
    agrees(name, lambda nn: converted_gradients(nn), lambda nn: converted_gradients(nn, zeros=True))
    agrees(name, *(lambda nn, change=change: changed(net(nn).first, nn, change) for change in assignments))
    for strict in (True, False):
        agrees(name, *(lambda nn, change=change: loading(nn, change, strict) for change in checkpoints))
    agrees(name, lambda nn: loading(nn, lambda s: s, True, assign=True), lambda nn: extra_state(nn, True),
           lambda nn: extra_state(nn, False), state_hooks, forward_hooks, always_called_hook, refused_hook_results,
           backward_hooks, backward_hook_changes, backward_hooks_of_many, backward_hook_without_input_gradients,
           old_backward_hook, mixed_backward_hooks, without_init, call_super_init)
    ours = net(mine)
    agrees(name, lambda nn: [type(t) is torch.nn.Parameter for t in net(nn).parameters()])
    back = pickle.loads(pickle.dumps(mine.Sequential(mine.Linear(2, 3), mine.LSTM(3, 2), mine.BatchNorm1d(2))))
    check(name, "LSTM(3, 2)" in repr(back), "pickle")
    shallow = copy.copy(ours)
    check(name, shallow.first is ours.first, "copy")
    with torch.no_grad():
        ours.first.scale.zero_()
    check(name, ours.zero_grad() is None and all(p.grad is None for p in ours.parameters()), "zero_grad")
    check(name, not hasattr(ours, "nothing_here"), "hasattr")


def order_of_apply(module):
    seen = []
    result = module.apply(lambda m: seen.append(type(m).__name__))
    return seen, result is module


def converted_gradients(nn, zeros=False):
    """Gradients follow their parameters to another dtype, and the parameters stay the same objects."""
    model = net(nn)
    before = list(model.parameters())
    model(ROWS).sum().backward()
    if zeros:
        model.zero_grad(set_to_none=False)
    model.double()
    kept = all(a is b for a, b in zip(before, model.parameters()))
    return kept, [p.grad for p in model.parameters()], [p.is_leaf for p in model.parameters()]


def members(m):
    return list(m._parameters), list(m._buffers), list(m._modules), sorted(m._non_persistent_buffers_set)


assignments = (
    lambda m, nn: (setattr(m, "scale", None), members(m)), lambda m, nn: setattr(m, "scale", torch.ones(2)),
    lambda m, nn: (setattr(m, "lin", None), members(m), repr(m)), lambda m, nn: setattr(m, "lin", 3),
    lambda m, nn: (setattr(m, "lin", real.Parameter(torch.ones(1))), members(m)),
    lambda m, nn: (setattr(m, "seen", nn.Tanh()), members(m)), lambda m, nn: setattr(m, "seen", 3),
    lambda m, nn: (setattr(m, "seen", torch.ones(4)), members(m)), lambda m, nn: (setattr(m, "seen", None), members(m)),
    lambda m, nn: (setattr(m, "scratch", torch.ones(4)), members(m)),
    lambda m, nn: (setattr(m, "count", real.Parameter(torch.ones(1))), members(m)),
    lambda m, nn: (setattr(m, "new", nn.Buffer(torch.ones(1))), members(m)),
    lambda m, nn: (setattr(m, "new", nn.Buffer(torch.ones(1), persistent=False)), members(m)),
    lambda m, nn: (setattr(m, "scratch", nn.Buffer(torch.ones(1))), members(m)),
    lambda m, nn: (delattr(m, "lin"), members(m)), lambda m, nn: (delattr(m, "scale"), members(m)),
    lambda m, nn: (delattr(m, "scratch"), members(m)), lambda m, nn: (delattr(m, "count"), members(m)),
    lambda m, nn: delattr(m, "zzz"), lambda m, nn: m.register_parameter("a.b", None), lambda m, nn: m.register_parameter("", None),
    lambda m, nn: m.register_parameter(3, None), lambda m, nn: m.register_parameter("lin", None),
    lambda m, nn: m.register_parameter("p", torch.ones(1)),
    lambda m, nn: (m.register_parameter("p", real.Parameter(torch.ones(1))), members(m)),
    lambda m, nn: m.register_buffer("a.b", None), lambda m, nn: m.register_buffer("", None),
    lambda m, nn: m.register_buffer(3, None), lambda m, nn: m.register_buffer("lin", None),
    lambda m, nn: m.register_buffer("b", 3), lambda m, nn: (m.register_buffer("seen", torch.ones(9)), members(m)),
    lambda m, nn: (m.register_buffer("seen", torch.ones(9), persistent=False), members(m)),
    lambda m, nn: m.add_module("a.b", nn.Tanh()), lambda m, nn: m.add_module("", nn.Tanh()),
    lambda m, nn: m.add_module(3, nn.Tanh()), lambda m, nn: m.add_module("scale", nn.Tanh()),
    lambda m, nn: m.add_module("x", 3), lambda m, nn: (m.add_module("x", None), repr(m)),
    lambda m, nn: (m.register_module("x", nn.Tanh()), repr(m)), lambda m, nn: (m.add_module("lin", nn.Tanh()), repr(m)),
)


def drop(*keys):
    return lambda state: OrderedDict((k, v) for k, v in state.items() if k not in keys)


def put(**more):
    return lambda state: OrderedDict(state, **{k.replace("__", "."): v for k, v in more.items()})


checkpoints = (
    lambda s: s, drop("out.weight"), drop("out.weight", "first.seen", "rest.0.norm.num_batches_tracked"),
    put(extra=torch.ones(1)), put(out__extra=torch.ones(1), first__lin__more__deep=torch.ones(1)),
    put(out__weight=torch.ones(2, 6)), put(out__weight=torch.ones(2, 7)), put(out__weight=[1, 2]),
    put(out__weight=torch.ones(2, 6, dtype=torch.float64)), put(first__scratch=torch.ones(2)), lambda s: 3, lambda s: {},
    put(first__norm__num_batches_tracked=torch.ones(1, dtype=torch.int64)),
)


def loading(nn, change, strict, **options):
    """What loading a changed checkpoint gives or says, and the model after it."""
    model, other = net(nn), net(nn)
    try:
        result = model.load_state_dict(change(other.state_dict()), strict, **options)
        result = (repr(result), result.missing_keys, result.unexpected_keys)
    except Exception as error:
        result = type(error), str(error).replace("party_nn._modules", "torch")
    return result, dict(model.state_dict())


def extra_state(nn, strict):
    class Counting(nn.Module):
        def __init__(self):
            super().__init__()
            self.steps = 0

        def get_extra_state(self):
            return {"steps": self.steps}

        def set_extra_state(self, state):
            self.steps = state["steps"]

    model, other = nn.Sequential(Counting()), nn.Sequential(Counting())
    other[0].steps = 7
    state = other.state_dict()
    model.load_state_dict(state)
    missing = outcome(lambda: repr(model.load_state_dict({}, strict)))
    unexpected = outcome(lambda: repr(nn.Sequential(nn.Module()).load_state_dict(state, strict)))
    return dict(state), model[0].steps, missing, unexpected


def state_hooks(nn):
    seen = []
    model = nn.Sequential(nn.Linear(2, 2))
    model.register_state_dict_pre_hook(lambda m, prefix, keep: seen.append(("pre", prefix, keep)))
    model[0].register_state_dict_post_hook(lambda m, state, prefix, meta: seen.append(("post", list(state), prefix, meta)))
    model.register_load_state_dict_pre_hook(lambda m, state, prefix, *rest: seen.append((m is model, list(state), len(rest))))
    model.register_load_state_dict_post_hook(lambda m, keys: seen.append((m is model, keys.missing_keys[:])))
    model.load_state_dict(model.state_dict())
    handle = model[0].register_state_dict_post_hook(lambda m, state, prefix, meta: 3)
    bad = outcome(model.state_dict)
    handle.remove()
    model._register_state_dict_hook(lambda m, state, prefix, meta: OrderedDict(new=1))
    changed_state = dict(model.state_dict())
    model.register_load_state_dict_post_hook(lambda m, keys: keys)
    return seen, bad, changed_state, outcome(lambda: model.load_state_dict(nn.Sequential(nn.Linear(2, 2)).state_dict()))


def forward_hooks(nn):
    """The order hooks run in, what they see, and what they change."""
    seen = []
    model = net(nn).first

    def pre(label):
        return lambda m, args: seen.append((label, len(args), type(m).__name__))

    model.register_forward_pre_hook(pre("a"))
    model.register_forward_pre_hook(pre("b"), prepend=True)
    removed = model.register_forward_pre_hook(pre("never"))
    removed.remove()
    with model.register_forward_pre_hook(pre("with")):
        first = model(ROWS)
    model.register_forward_pre_hook(lambda m, args: args[0] * 2)
    model.register_forward_pre_hook(lambda m, args, kwargs: (args, dict(kwargs, twice=True)), with_kwargs=True)
    model.register_forward_hook(lambda m, args, out: seen.append(("after", args[0], out)))
    model.register_forward_hook(lambda m, args, out: out + 1)
    model.register_forward_hook(lambda m, args, kwargs, out: seen.append((dict(kwargs), out)), with_kwargs=True)
    model.register_forward_hook(lambda m, args, out: seen.append(("early", out)), prepend=True)
    second = model(ROWS)
    return seen, first, second, len(model._forward_hooks), len(copy.deepcopy(model)._forward_hooks)


def always_called_hook(nn):
    seen = []
    model = nn.Linear(6, 2)
    model.register_forward_hook(lambda m, args, out: seen.append(out), always_call=True)
    model.register_forward_hook(lambda m, args, out: seen.append("not me"))
    raised = outcome(model, R(2, 3))
    return raised, seen, outcome(model, torch.ones(1, 6)), seen


def refused_hook_results(nn):
    model = nn.Linear(6, 2)
    model.register_forward_pre_hook(lambda m, args, kwargs: 3, with_kwargs=True)
    return outcome(model, ROWS)


def backward_hooks(nn):
    """What full backward hooks see, with one input and one output."""
    seen = []
    model = nn.Sequential(nn.Linear(6, 3), nn.Tanh())
    model[0].register_full_backward_hook(lambda m, into, out: seen.append(("hook", into, out)))
    model[1].register_full_backward_pre_hook(lambda m, out: seen.append(("pre", out)))
    model[1].register_full_backward_hook(lambda m, into, out: seen.append(("last", into, out)))
    x = fresh(ROWS)
    model(x).sum().backward()
    return seen, x.grad, [p.grad for p in model.parameters()]


def backward_hook_changes(nn):
    model = nn.Linear(6, 3)
    model.register_full_backward_pre_hook(lambda m, out: (out[0] * 2,))
    model.register_full_backward_hook(lambda m, into, out: (into[0] + 1,))
    handle = model.register_full_backward_hook(lambda m, into, out: (into[0] * 10,), prepend=True)
    x = fresh(ROWS)
    model(x).sum().backward()
    first = x.grad, model.weight.grad
    handle.remove()
    x = fresh(ROWS)
    model(x).sum().backward()
    model.register_full_backward_hook(lambda m, into, out: (1, 2))
    return first, x.grad, outcome(lambda: model(fresh(ROWS)).sum().backward())


def backward_hooks_of_many(nn):
    """Full backward hooks on a module with several inputs and outputs, not all of them tensors."""
    seen = []

    class Two(nn.Module):
        def forward(self, a, word, b, c):
            return a * b + c, (a - b).double(), word

    model = Two()
    model.register_full_backward_hook(lambda m, into, out: (seen.append((into, out)), (into[0] * 2, None, into[2] + 1, None))[1])
    a, b, c = fresh(ROWS), fresh(R(5, 6, dtype=torch.float64)), R(5, 6)
    one, two, word = model(a, "word", b, c)
    ((one * 2).sum() + two.sum()).backward()
    return seen, a.grad, b.grad, word


def backward_hook_without_input_gradients(nn):
    seen = []
    model = nn.Linear(6, 3)
    model.register_full_backward_hook(lambda m, into, out: seen.append((into, out)))
    model(ROWS).sum().backward()
    with torch.no_grad():
        model(ROWS)
    return seen, model.weight.grad


def old_backward_hook(nn):
    seen = []
    model = nn.Tanh()
    handle = model.register_backward_hook(lambda m, into, out: seen.append((type(m).__name__, into, out)))
    model(fresh(ROWS)).sum().backward()
    handle.remove()
    model(fresh(ROWS)).sum().backward()
    return seen


def mixed_backward_hooks(nn):
    a, b = nn.Tanh(), nn.Tanh()
    a.register_backward_hook(print), b.register_full_backward_hook(print)
    return outcome(a.register_full_backward_hook, print), outcome(b.register_backward_hook, print)


def without_init(nn):
    """Using a module before Module.__init__ has run."""

    class Early(nn.Module):
        def __init__(self, value):
            self.value = value

    class Plain(Early):
        def forward(self):
            return 1

    return (outcome(Early, real.Parameter(torch.ones(1))), outcome(Early, nn.Tanh()), Early(3).value,
            outcome(lambda: Early(3).register_buffer("b", None)), outcome(lambda: Early(3).missing))


def call_super_init(nn):
    class Mixin:
        def __init__(self, extra=None):
            self.extra = extra

    class Both(nn.Module, Mixin):
        call_super_init = True

    return Both(extra=4).extra


def check_tensors():
    agrees("Buffer", lambda nn: nn.Buffer(torch.ones(2)), lambda nn: nn.Buffer().shape,
           lambda nn: [isinstance(nn.Buffer(torch.ones(2)), nn.Buffer), isinstance(torch.ones(2), nn.Buffer)],
           lambda nn: [nn.Buffer(torch.ones(1), persistent=p).persistent for p in (True, False)],
           lambda nn: isinstance(nn.Buffer(torch.ones(2)), torch.Tensor), lambda nn: nn.Buffer(torch.ones(2), False),
           lambda nn: [issubclass(nn.Buffer, torch.Tensor), issubclass(torch.Tensor, nn.Buffer)])
    for name in ("UninitializedParameter", "UninitializedBuffer"):
        make = lambda nn, **kw: getattr(nn, name)(**kw)
        agrees(name, lambda nn: repr(make(nn)), lambda nn: make(nn).shape, lambda nn: make(nn).requires_grad,
               lambda nn: make(nn, dtype=torch.float64).dtype, lambda nn: make(nn).share_memory_(),
               lambda nn: materialized(make(nn)), lambda nn: materialized(make(nn, dtype=torch.float64)),
               lambda nn: materialized(make(nn), dtype=torch.float16),
               lambda nn: [isinstance(make(nn), getattr(nn, name)), isinstance(make(nn), torch.Tensor)],
               lambda nn: isinstance(make(nn), torch.nn.Parameter), lambda nn: make(nn, requires_grad=False).requires_grad)
        check(name, repr(copy.deepcopy(make(mine))) == f"<{name}>", "deepcopy")
        check(name, repr(pickle.loads(pickle.dumps(make(mine)))) == f"<{name}>", "pickle")


def materialized(tensor, **options):
    same_object = tensor
    tensor.materialize((2, 3), **options)
    return tensor.shape, tensor.dtype, type(tensor), tensor is same_object, tensor.is_leaf


# ---- init ---------------------------------------------------------------------------------------------------------------------------

def check_init():
    def fills(name, *calls, shapes=((3, 5), (40, 30), (4, 3, 3), (6, 4, 3, 2)), tolerance=0.0, dtypes=None):
        """Every call on every shape and dtype, against PyTorch's function of the same name after the same seed."""
        dtypes = dtypes or (torch.float32, torch.float64)
        for args, kwargs in calls:
            for shape in shapes:
                for dtype in dtypes:
                    result = []
                    for module in (real.init, my_init):
                        for generator in (None, torch.Generator()):
                            given = dict(kwargs)
                            if generator is not None and "generator" in inspect.signature(getattr(real.init, name)).parameters:
                                given["generator"] = generator.manual_seed(8)
                            t = torch.nn.Parameter(torch.full(shape, 9.0, dtype=dtype))
                            torch.manual_seed(21)
                            gave = outcome(getattr(module, name), t, *args, **given)
                            result.append((gave is t if not isinstance(gave, type) else gave, t, torch.rand(1)))
                    check("init." + name, same(result[2:], result[:2], tolerance, "init." + name), f"{args} {kwargs} {shape} {dtype}")

    none = ((), {})
    many = ((), (3,), (0, 3))
    fills("uniform_", none, ((-2, 3), {}), shapes=((3, 5), (40, 30), *many))
    fills("normal_", none, ((2, 0.1), {}), shapes=((3, 5), (40, 30), *many))
    fills("constant_", ((0.3,), {}), shapes=((3, 5), *many))
    fills("ones_", none, shapes=((3, 5), *many))
    fills("zeros_", none, shapes=((3, 5), *many))
    fills("trunc_normal_", none, ((), dict(std=0.02)), ((1, 2, -1, 1), {}), ((0, 1, 2, 4), {}), ((0, 1, 1.5, 1.8), {}),
          ((5, 1, -1, 1), {}), ((0, 1, -0.1, 0.1), {}))
    fills("eye_", none, shapes=((3, 5), (5, 3), (4, 4), (3,), (2, 2, 2)))
    fills("dirac_", none, ((2,), {}), ((5,), {}), shapes=((4, 3, 3), (4, 4, 2, 3), (2, 4, 3, 3, 3), (3, 5)))
    fills("xavier_uniform_", none, ((1.7,), {}), shapes=((3, 5), (40, 30), (4, 3, 3), (3,)))
    fills("xavier_normal_", none, ((1.7,), {}), shapes=((3, 5), (40, 30), (4, 3, 3), (3,)))
    kaiming = (none, ((math.sqrt(5),), {}), ((), dict(mode="fan_out", nonlinearity="relu")), ((), dict(nonlinearity="tanh")),
               ((), dict(mode="odd")), ((), dict(nonlinearity="odd")), ((True,), {}))
    fills("kaiming_uniform_", *kaiming, shapes=((3, 5), (40, 30), (4, 3, 3), (3,), (0, 3)))
    fills("kaiming_normal_", *kaiming, shapes=((3, 5), (40, 30), (4, 3, 3), (3,), (0, 3)))
    fills("sparse_", ((0.3,), {}), ((0.9, 1.0), {}), shapes=((10, 4), (3, 5), (3,)))
    # One answer exists, and it is reached by another road than LAPACK's float32 one, so it is only close.
    for dtype, tolerance in ((torch.float32, 2e-5), (torch.float64, 1e-13)):
        fills("orthogonal_", none, ((0.5,), {}), shapes=((4, 4), (3, 5), (5, 3), (4, 3, 2), (20, 30), (1, 4), (3,), (0, 3)),
              tolerance=tolerance, dtypes=(dtype,))
    for kind in ("linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
                 "sigmoid", "tanh", "relu", "leaky_relu", "selu", "odd"):
        for param in (None, 0.2, 1, "x", True):
            a, b = (outcome(m.calculate_gain, kind, param) for m in (real.init, my_init))
            check("init.calculate_gain", a == b, f"{kind} {param}")
    for name in my_init.__all__:
        if not name.endswith("_") and name != "calculate_gain":
            args = {"constant": (0.5,), "sparse": (0.5,)}.get(name, ())
            shape = (4, 4, 4) if name == "dirac" else (4, 4)
            fills(name, (args, {}), shapes=(shape,), tolerance=2e-5 if name == "orthogonal" else 0.0)
            check("init." + name, getattr(my_init, name).__name__ == getattr(real.init, name).__name__, "name")
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                getattr(my_init, name)(torch.ones(shape), *args)
            check("init." + name, any(w.category is FutureWarning for w in seen), "warning")


# ---- utils -----------------------------------------------------------------------------------------------------------------------------

def check_utils():
    theirs, ours = real.utils, my_utils
    norms = (2.0, 1, 3.0, float("inf"), 0.5, 0)

    def parameters(kind=0):
        params = [torch.nn.Parameter(R(shape, generator=torch.Generator().manual_seed(i), dtype=dtype))
                  for i, (shape, dtype) in enumerate((((3, 4), torch.float32), ((50,), torch.float32), ((), torch.float32),
                                                      ((2, 2), torch.float64 if kind else torch.float32)))]
        for i, p in enumerate(params[:-1] if not kind else params):
            p.grad = (p.detach() * (i + 1) * 3).clone()
        return params

    def both(name, attempt, tolerance=0.0):
        a, b = outcome(attempt, theirs), outcome(attempt, ours)
        check(name, same(b, a, tolerance, name), f"{str(a)[:200]} {str(b)[:200]}")

    def clipped(utils, name, params, *args, **kwargs):
        return getattr(utils, name)(params, *args, **kwargs), [p.grad for p in (params if isinstance(params, list) else [])]

    for kind in (0, 1):
        for norm in norms:
            for limit in (0.5, 1e6):
                for name in ("clip_grad_norm_", "clip_grad_norm"):
                    both(f"utils.{name}", lambda u: clipped(u, name, parameters(kind), limit, norm))
            both("utils.get_total_norm", lambda u: u.get_total_norm([p.grad for p in parameters(1)], norm))
        both("utils.clip_grad_value_", lambda u: clipped(u, "clip_grad_value_", parameters(kind), 0.7))
        both("utils.clip_grads_with_norm_", lambda u: clipped(u, "clip_grads_with_norm_", parameters(kind), 0.7, torch.tensor(3.0)))
        both("utils.clip_grads_with_norm_", lambda u: clipped(u, "clip_grads_with_norm_", parameters(kind), 7, torch.tensor(3.0)))
        both("utils.parameters_to_vector", lambda u: u.parameters_to_vector(parameters(kind)))
        both("utils.vector_to_parameters", lambda u: filled(u, parameters(kind)))
    both("utils.parameters_to_vector", lambda u: u.parameters_to_vector([]))
    both("utils.vector_to_parameters", lambda u: u.vector_to_parameters([1, 2], parameters()))
    both("utils.clip_grad_norm_", lambda u: u.clip_grad_norm_(parameters()[0], 1.0))
    both("utils.clip_grad_norm_", lambda u: u.clip_grad_norm_([], 1.0))
    both("utils.clip_grad_norm_", lambda u: u.clip_grad_norm_((p for p in ()), 1.0))
    both("utils.clip_grad_norm_", lambda u: u.clip_grad_norm_((p for p in parameters()), 1.0, foreach=False))
    both("utils.get_total_norm", lambda u: u.get_total_norm([]))
    both("utils.get_total_norm", lambda u: u.get_total_norm(R(3, generator=torch.Generator().manual_seed(1))))
    for bad in (float("nan"), float("inf")):
        both("utils.get_total_norm", lambda u: u.get_total_norm([torch.tensor([bad])], error_if_nonfinite=True))
        both("utils.get_total_norm", lambda u: u.get_total_norm([torch.tensor([bad])]))

    sequences = [R(n, 2) for n in (4, 2, 3)]
    numbers = [torch.arange(n) for n in (3, 1, 5)]
    for first in (False, True):
        for group in (sequences, numbers, [R(2)], [torch.ones(0, 3), torch.ones(2, 3)]):
            for side in ("right", "left", "odd"):
                both("utils.rnn.pad_sequence", lambda u: u.rnn.pad_sequence(group, first, 7, side))
        both("utils.rnn.pad_sequence", lambda u: with_gradients(lambda *s: u.rnn.pad_sequence(s, first), sequences))
        x = R(3, 4, 2) if first else R(4, 3, 2)
        lengths = [([4, 3, 1], True), ([2, 4, 3], False), ([2, 4, 3], True), (torch.tensor([4, 4, 4]), True),
                   ([4, 3, 0], True), ([3, 2], True), ([0, 2, 1], False), ([2, 2, 1], True)]
        for sizes, ordered in lengths:
            both("utils.rnn.pack_padded_sequence", lambda u: list(u.rnn.pack_padded_sequence(x, sizes, first, ordered)))
            for extra in ({}, {"padding_value": -1.5}, {"total_length": 6}, {"total_length": 1}, {"batch_first": True}):
                both("utils.rnn.pad_packed_sequence", lambda u: u.rnn.pad_packed_sequence(
                    u.rnn.pack_padded_sequence(x, sizes, first, ordered), **extra))
        both("utils.rnn.pack_padded_sequence", lambda u: with_gradients(
            lambda t: u.rnn.pack_padded_sequence(t, [2, 4, 3], first, False).data, [x]))
        both("utils.rnn.pad_packed_sequence", lambda u: with_gradients(
            lambda t: u.rnn.pad_packed_sequence(u.rnn.pack_padded_sequence(t, [2, 4, 3], first, False), first)[0], [x]))
        both("utils.rnn.unpad_sequence", lambda u: u.rnn.unpad_sequence(x.clone(), torch.tensor([2, 4, 3]), first))
    # PyTorch reads past the end of the input here; this refuses.
    check("utils.rnn.pack_padded_sequence", outcome(ours.rnn.pack_padded_sequence, R(4, 3), [5, 3, 1]) is RuntimeError)
    both("utils.rnn.pad_sequence", lambda u: u.rnn.pad_sequence([]))
    both("utils.rnn.pad_sequence", lambda u: u.rnn.pad_sequence(3))
    both("utils.rnn.pad_sequence", lambda u: u.rnn.pad_sequence([R(2, 3), R(2, 4)]))
    both("utils.rnn.pad_sequence", lambda u: u.rnn.pad_sequence(R(2, 3, generator=torch.Generator().manual_seed(1))))
    for ordered in (True, False):
        both("utils.rnn.pack_sequence", lambda u: list(u.rnn.pack_sequence(sequences, ordered)))
        both("utils.rnn.pack_sequence", lambda u: list(u.rnn.pack_sequence([numbers[2], numbers[0], numbers[1]], ordered)))
    both("utils.rnn.unpack_sequence", lambda u: u.rnn.unpack_sequence(u.rnn.pack_sequence(sequences, False)))
    both("utils.rnn.unpack_sequence", lambda u: u.rnn.unpack_sequence(u.rnn.pack_sequence(numbers[2:] + numbers[:2])))
    both("utils.rnn.invert_permutation", lambda u: u.rnn.invert_permutation(torch.tensor([2, 0, 3, 1])))
    both("utils.rnn.invert_permutation", lambda u: u.rnn.invert_permutation(None))
    made = lambda u: u.rnn.pack_sequence(sequences, False)
    for convert in ("double", "float", "half", "long", "int", "short", "char", "byte", "cpu"):
        both("utils.rnn.PackedSequence", lambda u: list(getattr(made(u), convert)()))
    both("utils.rnn.PackedSequence", lambda u: [made(u).to(torch.float64).data.dtype, made(u).is_cuda, made(u).is_pinned()])
    both("utils.rnn.PackedSequence", lambda u: list(u.rnn.PackedSequence((torch.ones(3), torch.tensor([2, 1])))))
    both("utils.rnn.PackedSequence", lambda u: list(u.rnn.PackedSequence(torch.ones(3), torch.tensor([2, 1]), torch.tensor([1, 0]))))
    both("utils.rnn.PackedSequence", lambda u: u.rnn.PackedSequence(torch.ones(3)))
    both("utils.rnn.PackedSequence", lambda u: (lambda p: p.to(torch.float32) is p)(made(u)))
    both("utils.rnn.PackedSequence", lambda u: made(u)._fields)
    both("utils.rnn.PackedSequence", lambda u: repr(made(u)))


def filled(utils, params):
    """The parameters after a vector is put into them, and whether they are still what they were."""
    before = list(params)
    result = utils.vector_to_parameters(torch.arange(float(sum(p.numel() for p in params))), params)
    return result, params, [a is b for a, b in zip(before, params)], [p.requires_grad for p in params]


def with_gradients(fn, inputs):
    inputs = [fresh(t) for t in inputs]
    output = fn(*inputs)
    torch.manual_seed(5)
    (output * R(output.shape)).sum().backward()
    return output, [t.grad for t in inputs]


# ---- names ---------------------------------------------------------------------------------------------------------------------------------

def arguments(fn):
    """The names, defaults and kinds of a function's arguments; `self` is left out."""
    def plain(default):
        return getattr(default, "__name__", None) or repr(default)
    return [(p.name, plain(p.default), p.kind) for p in inspect.signature(fn).parameters.values() if p.name != "self"]


def check_names():
    """Signatures, and which public class is a kind of which."""
    classes = [name for name in dir(real) if inspect.isclass(getattr(real, name)) and name != "Parameter"]
    for name in classes:
        if not check(name, hasattr(mine, name) and name in mine.__all__, "absent"):
            continue
        a, b = getattr(real, name), getattr(mine, name)
        check(name, arguments(a) == arguments(b), f"arguments: {arguments(a)} {arguments(b)}")
        if issubclass(a, real.Module) and a.forward is not real.Module.forward:
            check(name, arguments(a.forward) == arguments(b.forward), f"forward: {arguments(a.forward)} {arguments(b.forward)}")
        kin = [other for other in classes if issubclass(a, getattr(real, other))]
        check(name, kin == [other for other in classes if issubclass(b, getattr(mine, other, int))], f"kinds of {kin}")
    for prefix, theirs, ours, names in (
            ("init.", real.init, my_init, real.init.__all__),
            ("utils.", real.utils, my_utils, [n for n in my_utils.__all__ if n != "rnn"]),
            ("utils.rnn.", real.utils.rnn, my_utils.rnn, real.utils.rnn.__all__)):
        for name in names:
            if check(prefix + name, hasattr(ours, name), "absent"):
                old = prefix == "init." and not name.endswith("_") and name != "calculate_gain"
                a, b = (arguments(getattr(side, name)) for side in (theirs, ours))
                if not old:
                    check(prefix + name, a == b, f"arguments: {a} {b}")


def main():
    for part in (check_names, check_activations, check_shapes, check_dropout, check_norms, check_linear, check_convolutions,
                 check_pooling, check_padding, check_losses, check_recurrent, check_attention, check_containers,
                 check_module, check_tensors, check_init, check_utils):
        part()
    public = (list(mine.__all__) + ["init." + n for n in my_init.__all__]
              + ["utils." + n for n in my_utils.__all__ if n != "rnn"] + ["utils.rnn." + n for n in my_utils.rnn.__all__])
    for name in public:
        if name not in tally:
            check(name, False, "no check")
    for name in sorted(tally, key=lambda n: (n.count("."), n)):
        ok, total = tally[name]
        note = f"   (largest difference let through {largest[name]:.1e})" if largest[name] else ""
        print(f"{name}: {ok}/{total}{note}" + ("" if ok == total else "   <-- FAIL"))
    same_count, total = (sum(column) for column in zip(*tally.values()))
    bad = [name for name, (ok, n) in tally.items() if ok != n]
    print(f"total: {same_count}/{total} checks the same, {len(tally) - len(bad)}/{len(tally)} names")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
