"""What packages that are built on PyTorch ask of it besides arithmetic: devices, "meta" tensors, versions, modes; and the
products that several cores share. Every case runs on PyTorch and on the cup.

    python tests/torch/packages.py          a Python that has torch and numpy
"""
import ctypes
import itertools
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch as R
from torch.torch_version import TorchVersion as RV

import party.torch as M
from party.torch.torch_version import TorchVersion as MV

failed = 0


def tally(what, cases):
    global failed
    wrong = [(name, a, b) for name, a, b in cases if a != b]
    failed += len(wrong)
    print(f"{what}: {len(cases)} cases, {len(wrong)} different")
    for name, a, b in wrong[:8]:
        print(f"    {name}: PyTorch {a} | party {b}")


def said(f, *args):
    try:
        return repr(f(*args))
    except Exception as e:
        return type(e).__name__


ASK = [
    "T.empty(3,4,device='meta')",
    "T.zeros(2,device=T.device('meta')).is_meta",
    "T.device('cuda:1')",
    "T.device('cpu')=='cpu'",
    "T.device('cpu')==T.device('cpu')",
    "repr(T.device('cuda',0))",
    "T.device('nix')",
    "T.ones(2,device='cuda')",
    "T.ones(2).to('meta').device",
    "T.ones(2,device='meta').to('cpu')",
    "T.nn.Linear(3,4,device='meta').weight.device",
    "[p.is_meta for p in T.nn.Linear(3,4).to('meta').parameters()]",
    "T.nn.Linear(3,4,device='meta').to_empty(device='cpu').weight.device.type",
    "T.ones(2).to('cpu').device",
    'T.ones(2).to(T.float64,copy=True).dtype',
    "T.rand(3,device='meta').shape",
    "T.tensor([1,2],device='meta').dtype",
    "T.zeros_like(T.empty(2,3,device='meta')).device",
    "T.arange(5,device='meta').shape",
    "T.full((2,2),1.5,device='meta').dtype",
    "T.empty(3,device='meta').normal_().device",
    "T.nn.Parameter(T.empty(3,device='meta')).device",
    "T.empty(4,6,device='meta').view(2,12).shape",
    'T.ones(2).device.index',
    "str(T.device('mps:0'))",
    "T.empty(3,device='meta').detach().is_meta",
    'T.get_default_device()',
    "T.empty(size=(2,3),device='meta').shape",
    'T.zeros(size=(2,)).tolist()',
    'T.ones(2,size=(3,))',
    'T.arange(6.).view(size=(2,3)).shape',
    'T.ones(2).view(dtype=T.int32).tolist()',
    'T.finfo(T.float16).tiny',
    'T.finfo(T.bfloat16).eps',
    'T.iinfo(T.int8).max',
    'T.finfo(T.int8)',
    'T.no_grad()(lambda: T.is_grad_enabled())()',
    'T.no_grad(lambda: T.is_grad_enabled())()',
    'T.inference_mode()(lambda: T.is_grad_enabled())()',
    'T.inference_mode(False)(lambda: T.is_grad_enabled())()',
    'list(T.no_grad()(lambda: (T.is_grad_enabled() for _ in range(2)))())',
    'T.is_grad_enabled()',
    *(f"T.{f}(T.UntypedStorage(20).fill_(1), dtype={d}).tolist()" for f in ("asarray", "as_tensor", "tensor") for d in ("None", "T.uint8", "T.int32", "T.float64")),
    'len(T.zeros(3).untyped_storage())',
    'T.nn.modules.module._EXTRA_STATE_KEY_SUFFIX',
]
tally("devices, modes and names", [(c, *(said(eval, c, {"T": T}) for T in (R, M))) for c in ASK])


def under_meta(T):
    with T.device("meta"):
        model = T.nn.Sequential(T.nn.Linear(3, 4), T.nn.LayerNorm(4), T.nn.Embedding(5, 6))
        made = [T.zeros(2), T.ones(3), T.tensor(1.), T.arange(3), T.randn(2)]
        with T.device("cpu"):
            made.append(T.zeros(2))
    return [p.device.type for p in model.parameters()], [t.device.type for t in made], T.zeros(2).tolist()


tally("a model made under meta", [("under_meta", said(under_meta, R), said(under_meta, M))])

VERSIONS = ["2.15.0", "2.15.0+party", "2.4", "2.15", "2.15.0.0", "2.15.1", "2.14.9", "2.15.0a0", "2.15.0a0+git12", "2.15.0rc1", "2.15.0.dev20260101", "2.15.0.dev1+cpu",
            "2.15.0+cu118", "2.15.0.post1", "2.15.0.post1.dev2", "2.15b3.dev1", "3", "2.15.0-rc.2", "v2.15.0", "2.15.0+1.2", "2.15.0+a.1", "2.15.0+Party"]
tally("versions", [(f"{a} {op} {b}", said(getattr(RV(a), f"__{op}__"), b), said(getattr(MV(a), f"__{op}__"), b))
                   for a, b, op in itertools.product(VERSIONS, VERSIONS + [(2, 15), (2, 15, 0), (2, 4), (3,)], ("lt", "le", "gt", "ge", "eq", "ne"))])


def addmm(T, kind, m, k, w, tx, ty, where, grad):
    T.manual_seed(m * k + w)
    d = getattr(T, kind)
    x, y = T.randn(*((k, m) if tx else (m, k)), dtype=d), T.randn(*((w, k) if ty else (k, w)), dtype=d)
    b = T.randn(*{"row": (w,), "table": (m, w), "one": (1,), "turned": (w, m)}[where], dtype=d)
    for t in (x, y, b):
        t.requires_grad_(grad)
    z = T.addmm(b.t() if where == "turned" else b, x.t() if tx else x, y.t() if ty else y)
    out = [z.tolist()]
    if grad:
        z.backward(T.randn(*z.shape, dtype=d))
        out += [t.grad.tolist() for t in (x, y, b)]
    return out


def same(name, a, b):
    """(The numbers themselves are too many to show.)"""
    return name, "these bits", "these bits" if a == b else "other bits"


tally("addmm", [same(f"addmm{c}", addmm(R, *c), addmm(M, *c)) for c in (
    (kind, *sizes, tx, ty, where, grad) for kind in ("float32", "float64") for sizes in ((1, 4, 3), (3, 4, 5), (6, 16, 48), (8, 48, 16), (1, 768, 3072), (5, 300, 200), (64, 64, 64))
    for tx, ty, where, grad in itertools.product((0, 1), (0, 1), ("row", "table", "one", "turned"), (False, True)))])


def ours(t):
    return M.frombuffer(bytearray((ctypes.c_char * (t.numel() * 4)).from_address(t.data_ptr()).raw), dtype=M.float32).reshape(tuple(t.shape))


def bits(t):
    return bytes((ctypes.c_char * (t.numel() * 4)).from_address(t.data_ptr()).raw)


random.seed(1)
shapes = [(m, w, k) for m in (1, 2, 8, 14, 31) for w, k in (
    (2304, 768), (3072, 768), (768, 3072), (50257, 768), (3072, 1024), (4096, 1024), (50257, 1024), (1024, 4096), (3840, 1280), (5120, 1280), (4800, 1600), (6400, 1600), (8192, 2048), (1280, 5120))]
shapes += [(random.choice((1, 1, 1, 2, 3, 7, 20)), random.choice((random.randrange(600, 9000), 64 * random.randrange(10, 140), 512 * random.randrange(2, 16))),
            random.choice((random.randrange(300, 2600), 64 * random.randrange(5, 40)))) for _ in range(250)]
cases = []
for m, w, k in shapes:
    R.manual_seed(m + w + k)
    x, W, b = R.randn(m, k), R.randn(w, k), R.randn(w)
    C = W.t().contiguous()
    theirs, mine = (x, W, C, b), tuple(map(ours, (x, W, C, b)))
    for name, f in (("linear", lambda T, x, W, C, b: T.nn.functional.linear(x, W)), ("linear and bias", lambda T, x, W, C, b: T.nn.functional.linear(x, W, b)),
                    ("@", lambda T, x, W, C, b: x @ C), ("addmm", lambda T, x, W, C, b: T.addmm(b, x, C))):
        cases.append(same(f"{name} {m} x {w} x {k}", bits(f(R, *theirs)), bits(f(M, *mine))))
tally("a few rows times a big table", cases)
sys.exit(1 if failed else 0)
