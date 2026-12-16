"""The loops of party/numpy/_front.conv.s against PyTorch's own: the same numbers, and how fast.

    demos/projects/.venvs/py3.15-37bf51bf/bin/python tests/torch/convloops.py [--quick] [name ...]

Assembles the .s files by themselves, so it needs neither a built party nor NumPy, and starts
the helper threads of _front.s as party does. First a line for each function: how many numbers
are identical to PyTorch's over many shapes, and if not all are, the largest difference, as a
part of the largest number of its array. Then the times, each the best of many runs, beside
PyTorch's with the best of 1, 6 and 18 threads. Arrays lie against pages nobody may touch, and
every call is checked to give back the registers it must.
"""
import ctypes as C
import glob
import mmap
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

warnings.simplefilter("ignore")
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
NUMPY = os.environ.get("PARTY_NN_FROM", os.path.join(HERE, "..", "..", "party", "numpy"))
A = torch.ops.aten
f32, i64 = torch.float32, torch.int64
QUICK = "--quick" in sys.argv

# Calls fn (x0) with the struct x1, every register the callee has to keep holding a number of its
# own, and gives how many were changed.
CALLER = """
    .globl _convloops_call
    .p2align 2
_convloops_call:
    stp x29, x30, [sp, #-160]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    mov x9, x0
    mov x0, x1
.irp r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
    mov x\\r, #\\r + 0x700
.endr
.irp r, 8, 9, 10, 11, 12, 13, 14, 15
    mov x11, #\\r + 0x900
    fmov d\\r, x11
.endr
    blr x9
    mov x0, #0
.irp r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
    cmp x\\r, #\\r + 0x700
    cinc x0, x0, ne
.endr
.irp r, 8, 9, 10, 11, 12, 13, 14, 15
    fmov x11, d\\r
    cmp x11, #\\r + 0x900
    cinc x0, x0, ne
.endr
    ldp x19, x20, [sp, #16]
    ldp x21, x22, [sp, #32]
    ldp x23, x24, [sp, #48]
    ldp x25, x26, [sp, #64]
    ldp x27, x28, [sp, #80]
    ldp d8, d9, [sp, #96]
    ldp d10, d11, [sp, #112]
    ldp d12, d13, [sp, #128]
    ldp d14, d15, [sp, #144]
    ldp x29, x30, [sp], #160
    ret
"""


def build():
    """One library from the files as the package puts them together, and one function to call them with."""
    where = tempfile.mkdtemp()
    parts = [os.path.join(NUMPY, "_front.s")] + sorted(glob.glob(os.path.join(NUMPY, "_front.*.s")))
    source, library = os.path.join(where, "nn.s"), os.path.join(where, "nn.dylib")
    with open(source, "w") as out:
        out.write("\n".join(open(p).read() for p in parts) + CALLER)
    done = subprocess.run(["cc", "-dynamiclib", source, "-o", library, "-framework", "Accelerate"], capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stderr[:4000])
    lib = C.CDLL(library)
    shutil.rmtree(where)
    return lib


LIB = build()
LIB.convloops_call.restype = C.c_int64
LIB.convloops_call.argtypes = [C.c_void_p, C.c_void_p]


def helpers(count=3):
    """Starts the helper threads, the way _pool in party/numpy/_front.py does."""
    system = C.CDLL(None)
    system.dispatch_semaphore_create.restype = C.c_void_p
    system.dispatch_semaphore_create.argtypes = [C.c_long]
    pool = C.addressof(C.c_char.in_dll(LIB, "pk_pool"))
    worker = C.cast(LIB.pk_worker, C.c_void_p)
    for i in range(count):
        line = pool + 128 + 64 * i
        C.c_int64.from_address(line).value = 0
        C.c_int64.from_address(line + 8).value = system.dispatch_semaphore_create(0)
        thread = C.c_void_p()
        assert system.pthread_create(C.byref(thread), None, worker, C.c_void_p(line)) == 0
    C.c_int64.from_address(pool + 104).value = 1
    C.c_int64.from_address(pool + 88).value = count


class Fenced:
    """Memory between two pages nobody may touch: a loop that reads or writes past an array dies here."""
    PAGE = 16384

    def __init__(self, size):
        self.size = size
        self.map = mmap.mmap(-1, size + 2 * self.PAGE)
        start = C.addressof(C.c_char.from_buffer(self.map))
        self.low, self.high = start + self.PAGE, start + self.PAGE + size
        for page in (start, self.high):
            assert C.CDLL(None).mprotect(C.c_void_p(page), C.c_size_t(self.PAGE), 0) == 0

    def tensor(self, like, at_end):
        size = like.numel() * like.element_size()
        if size == 0:
            return like.clone()
        assert size <= self.size, size
        at = self.high - size if at_end else self.low
        kind = {f32: C.c_float, i64: C.c_int64}[like.dtype]
        return torch.frombuffer((kind * like.numel()).from_address(at), dtype=like.dtype).reshape(like.shape).copy_(like)


FENCES = [Fenced(1 << 26) for _ in range(20)]
calls = 0


def pack(fields, values):
    """The struct: 64-bit fields, pointers for tensors, float32 bits for floats."""
    out = (C.c_int64 * len(fields))()
    for i, name in enumerate(fields):
        v = values.get(name)
        if torch.is_tensor(v):
            assert v.is_contiguous(), name
            out[i] = v.data_ptr()
        elif isinstance(v, float):
            C.c_double.from_address(C.addressof(out) + 8 * i).value = v
        else:
            out[i] = 0 if v is None else int(v)
    return out


def call(name, fields, outputs=(), **values):
    """pk_c_<name>, its arrays in fenced memory. Those not among `outputs` must come out as they went in."""
    global calls
    calls += 1
    unknown = set(values) - set(fields)
    assert not unknown, unknown
    moved = {k: FENCES[i].tensor(v, calls % 2) for i, (k, v) in enumerate((k, v) for k, v in values.items() if torch.is_tensor(v))}
    changed = LIB.convloops_call(C.cast(getattr(LIB, "pk_c_" + name), C.c_void_p), pack(fields, {**values, **moved}))
    assert changed == 0, f"{name} gave back {changed} registers changed"
    for k, v in moved.items():
        if k in outputs:
            values[k].copy_(v)
        else:
            a, b = v.reshape(-1), values[k].reshape(-1)
            assert bool(((a == b) | ((a != a) & (b != b))).all()), f"{name} wrote to {k}"


def fast(name, fields, **values):
    """A call with its arguments made beforehand, for the clock."""
    fn = getattr(LIB, "pk_c_" + name)
    fn.restype = None
    fn.argtypes = [C.c_void_p]
    args = pack(fields, values)
    return lambda keep=values: fn(args)


class Tally:
    """How many numbers agreed, and the worst that did not."""

    def __init__(self):
        self.same = self.total = self.arrays = self.whole = 0
        self.worst, self.where = 0.0, ""

    def add(self, ours, theirs, where=""):
        assert ours.shape == theirs.shape, (ours.shape, theirs.shape, where)
        a, b = ours.reshape(-1), theirs.detach().contiguous().reshape(-1)
        if a.numel() == 0:
            return
        bits = {f32: torch.int32, i64: i64}[a.dtype]
        same = (a.view(bits) == b.view(bits)) | (a.isnan() & b.isnan())
        self.same += int(same.sum())
        self.total += a.numel()
        self.arrays += 1
        self.whole += bool(same.all())
        if not bool(same.all()):
            a, b = a.double(), b.double()
            off = (a - b).abs()[~same]
            off = float("inf") if not bool(off.isfinite().all()) else float(off.max())
            size = float(b[b.isfinite()].abs().max()) if bool(b.isfinite().any()) else 1.0
            worst = off / max(size, 1e-30)
            if worst >= self.worst:
                self.worst, self.where = worst, where

    def __str__(self):
        if self.same == self.total:
            return f"all {self.total:,} numbers identical"
        return f"{self.same:,} of {self.total:,} identical ({self.whole} of {self.arrays} arrays), the farthest {self.worst:.1e} of its array's largest, at {self.where}"


def best(f, seconds):
    f()
    least, until = 1e9, time.perf_counter() + seconds
    while time.perf_counter() < until:
        start = time.perf_counter()
        f()
        least = min(least, time.perf_counter() - start)
    return least * 1e6


CHECKS, TIMES = {}, {}


def check(*names):
    """The function compares the loops `names` with PyTorch's: it gets a Tally for each."""
    def put(f):
        CHECKS[names] = f
        return f
    return put


def times(name):
    """The function gives (what, ours, theirs) for each size to be timed."""
    def put(f):
        TIMES[name] = f
        return f
    return put


def some(*shape, scale=1.0):
    return torch.randn(*shape) * scale


def new(*shape):
    """Rubbish, so that a number nobody wrote is seen."""
    return torch.full(shape, 7.7e33)


# ---- convolutions -----------------------------------------------------------------------------

CONV = "x w b y N C H W M OH OW KH KW SH SW PH PW DH DW G gx gw gb".split()


def two(x):
    return x if isinstance(x, tuple) else (x, x)


def shapes(x, w, stride=1, padding=0, dilation=1, groups=1):
    (sh, sw), (ph, pw), (dh, dw) = two(stride), two(padding), two(dilation)
    N, ch, H, W = x
    M, _, KH, KW = w
    OH, OW = (H + 2 * ph - dh * (KH - 1) - 1) // sh + 1, (W + 2 * pw - dw * (KW - 1) - 1) // sw + 1
    return dict(N=N, C=ch, H=H, W=W, M=M, OH=OH, OW=OW, KH=KH, KW=KW, SH=sh, SW=sw, PH=ph, PW=pw, DH=dh, DW=dw, G=groups)


# x, weights, how. Fewer than 16 images: PyTorch's plain way there too
CONVS = [
    ((2, 3, 9, 11), (4, 3, 3, 3), dict(padding=1)), ((1, 1, 5, 5), (1, 1, 3, 3), dict()), ((3, 8, 14, 14), (16, 8, 3, 3), dict(padding=1)),
    ((2, 16, 30, 31), (24, 16, 3, 3), dict(padding=1, stride=2)), ((2, 4, 17, 19), (6, 4, 5, 3), dict(padding=(2, 1), stride=(1, 2))),
    ((4, 32, 28, 28), (64, 32, 1, 1), dict()), ((2, 32, 15, 15), (64, 32, 1, 1), dict(stride=2)), ((1, 64, 56, 56), (64, 64, 3, 3), dict(padding=1)),
    ((2, 6, 20, 21), (9, 2, 3, 3), dict(padding=1, groups=3)), ((2, 8, 24, 24), (16, 4, 3, 3), dict(groups=2)), ((1, 24, 33, 35), (32, 24, 7, 7), dict(padding=3, stride=2)),
    ((3, 5, 1, 400), (7, 5, 1, 9), dict(padding=(0, 4))), ((1, 16, 1, 30000), (32, 16, 1, 5), dict(padding=(0, 2))), ((2, 12, 1, 500), (20, 12, 1, 8), dict(stride=(1, 4))),
    ((5, 20, 12, 12), (50, 20, 5, 5), dict()), ((2, 3, 64, 64), (64, 3, 11, 11), dict(stride=4, padding=2)), ((1, 2, 3, 3), (40, 2, 3, 3), dict(padding=1)),
    ((2, 40, 10, 10), (2, 40, 3, 3), dict(padding=1)), ((2, 300, 12, 12), (70, 300, 3, 3), dict(padding=1)), ((1, 3, 130, 140), (16, 3, 3, 3), dict(padding=1)),
    ((2, 10, 7, 7), (10, 10, 7, 7), dict()), ((2, 10, 7, 7), (10, 10, 3, 3), dict(padding=5)), ((7, 64, 8, 8), (128, 64, 3, 3), dict(padding=1)),
    ((2, 4, 16, 16), (8, 4, 3, 3), dict(padding=2, dilation=2)), ((2, 16, 31, 29), (32, 16, 3, 3), dict(padding=(2, 3), dilation=(2, 3))),
    ((2, 6, 20, 20), (6, 1, 5, 5), dict(padding=2, groups=6)), ((2, 6, 21, 20), (6, 1, 3, 3), dict(padding=1, stride=2, groups=6)), ((2, 6, 21, 20), (12, 1, 3, 3), dict(padding=1, stride=2, groups=6)),
    ((1, 5, 64, 64), (5, 1, 7, 7), dict(padding=3, groups=5)), ((2, 5, 1, 64), (5, 1, 1, 5), dict(padding=(0, 2), groups=5)),
]
# one input channel, 3 x 3: transformed
WINOGRAD = [
    ((2, 1, 28, 28), (8, 1, 3, 3), dict(padding=1)), ((3, 1, 7, 9), (3, 1, 3, 3), dict()), ((2, 5, 8, 8), (5, 1, 3, 3), dict(padding=1, groups=5)), ((2, 4, 13, 14), (8, 1, 3, 3), dict(padding=1, groups=4)),
    ((1, 3, 3, 3), (3, 1, 3, 3), dict(groups=3)), ((1, 3, 5, 6), (3, 1, 3, 3), dict(padding=2, groups=3)), ((1, 2, 6, 5), (2, 1, 3, 3), dict(padding=4, groups=2)), ((20, 1, 32, 32), (32, 1, 3, 3), dict(padding=1)),
    ((1, 2, 4, 33), (2, 1, 3, 3), dict(padding=(0, 1), groups=2)), ((1, 2, 33, 1), (2, 1, 3, 3), dict(padding=1, groups=2)), ((17, 64, 56, 56), (64, 1, 3, 3), dict(padding=1, groups=64)),
    ((1, 1, 18, 39), (1, 1, 3, 3), dict(padding=1)),
]


def conv(x, w, b, how):
    return F.conv2d(x, w, b, **how)


@check("conv2d", "conv2d (16 images and more)", "conv2d (3x3, one input channel)")
def conv2d(plain, many, wino):
    for cases, t, batch in ((CONVS, plain, 0), (CONVS, many, 16), (WINOGRAD, wino, 0)):
        for x, w, how in cases:
            if batch:
                x = (batch, *x[1:])
                if x[1] * x[2] * x[3] > 60000:
                    continue
            for bias in (True, False):
                a, k, b = some(*x), some(*w), some(w[0]) if bias else None
                s = shapes(x, w, **how)
                y = new(x[0], w[0], s["OH"], s["OW"])
                call("conv2d", CONV, ["y"], x=a, w=k, b=b, y=y, **s)
                t.add(y, conv(a, k, b, how), f"{x} {w} {how} bias={bias}")
    for x, w, how in ((0, 3, 8, 8), (4, 3, 3, 3), {}),:
        call("conv2d", CONV, ["y"], x=some(*x), w=some(*w), y=new(0, 4, 6, 6), **shapes(x, w))


def conv_back(g, x, w, how, wanted=(True, True, True)):
    h = {"stride": 1, "padding": 0, "dilation": 1, "groups": 1, **how}
    return A.convolution_backward(g, x, w, [w.shape[0]], list(two(h["stride"])), list(two(h["padding"])), list(two(h["dilation"])), False, [0, 0], h["groups"], list(wanted))


@check("conv2d_back: x", "conv2d_back: weights", "conv2d_back: bias")
def conv2d_back(tx, tw, tb):
    for x, w, how in CONVS + WINOGRAD + [((18, *x[1:]), w, how) for x, w, how in CONVS[:12]]:
        a, k = some(*x), some(*w)
        s = shapes(x, w, **how)
        g = some(x[0], w[0], s["OH"], s["OW"])
        want = conv_back(g, a, k, how)
        gx, gw, gb = new(*x), new(*w), new(w[0])
        call("conv2d_back", CONV, ["gx", "gw", "gb"], x=a, w=k, y=g, gx=gx, gw=gw, gb=gb, **s)
        where = f"{x} {w} {how}"
        tx.add(gx, want[0], where)
        tw.add(gw, want[1], where)
        tb.add(gb, want[2], where)
    gx = new(*x)
    call("conv2d_back", CONV, ["gx"], x=a, w=k, y=g, gx=gx, **s)
    tx.add(gx, want[0], where + " alone")


@check("conv_transpose2d", "conv_transpose2d: back")
def conv_transpose2d(t, tb):
    for x, w, how, extra in [((2, 8, 7, 7), (8, 4, 3, 3), dict(stride=2, padding=1), 1), ((1, 16, 14, 14), (16, 8, 4, 4), dict(stride=2, padding=1), 0), ((2, 6, 5, 9), (6, 2, 3, 2), dict(groups=3), 0),
                             ((3, 32, 8, 8), (32, 32, 3, 3), dict(padding=1), 0), ((2, 4, 6, 6), (4, 3, 3, 3), dict(dilation=2, stride=2), 1), ((1, 5, 9, 9), (5, 1, 3, 3), dict(groups=5, stride=2), 0),
                             ((20, 8, 7, 7), (8, 16, 2, 2), dict(stride=2), 0), ((2, 64, 4, 4), (64, 32, 1, 1), dict(), 0)]:
        for bias in (True, False):
            groups = how.get("groups", 1)
            a, k, b = some(*x).requires_grad_(), some(*w).requires_grad_(), some(w[1] * groups).requires_grad_() if bias else None
            with torch.enable_grad():
                want = F.conv_transpose2d(a, k, b, output_padding=extra, **how)
                g = some(*want.shape)
                back = torch.autograd.grad(want, [v for v in (a, k, b) if v is not None], g)
            s = shapes(want.shape, w, **how)
            s["OH"], s["OW"] = x[2], x[3]
            y, where = new(*want.shape), f"{x} {w} {how} bias={bias}"
            a, k = a.detach(), k.detach()
            call("conv_transpose2d", CONV, ["gx"], w=k, b=None if b is None else b.detach(), y=a, gx=y, **s)
            t.add(y, want, where)
            ga, gk = new(*x), new(*w)
            call("conv2d", CONV, ["y"], x=g, w=k, y=ga, **s)
            tb.add(ga, back[0], where + " input")
            call("conv2d_back", CONV, ["gw"], x=g, w=k, y=a, gw=gk, **s)
            tb.add(gk, back[1], where + " weights")


TIMED = [("16 x 1 x 28 x 28, 8 kernels 3x3", (16, 1, 28, 28), (8, 1, 3, 3), dict(padding=1)), ("16 x 8 x 14 x 14, 16 of 3x3", (16, 8, 14, 14), (16, 8, 3, 3), dict(padding=1)),
         ("32 x 1 x 32 x 32, 32 of 3x3", (32, 1, 32, 32), (32, 1, 3, 3), dict(padding=1)), ("32 x 32 x 16 x 16, 64 of 3x3", (32, 32, 16, 16), (64, 32, 3, 3), dict(padding=1)),
         ("8 x 64 x 56 x 56, 64 of 3x3", (8, 64, 56, 56), (64, 64, 3, 3), dict(padding=1)), ("32 x 64 x 56 x 56, 64 of 3x3", (32, 64, 56, 56), (64, 64, 3, 3), dict(padding=1)),
         ("32 x 64 x 56 x 56, 64 of 1x1", (32, 64, 56, 56), (64, 64, 1, 1), dict()), ("32 x 64 x 56 x 56, 128 of 3x3 / 2", (32, 64, 56, 56), (128, 64, 3, 3), dict(padding=1, stride=2)),
         ("32 x 64 x 56 x 56, depthwise 3x3", (32, 64, 56, 56), (64, 1, 3, 3), dict(padding=1, groups=64)), ("32 x 64 x 56 x 56, depthwise 3x3 / 2", (32, 64, 56, 56), (64, 1, 3, 3), dict(padding=1, stride=2, groups=64)),
         ("8 x 64 x 56 x 56, depthwise 5x5", (8, 64, 56, 56), (64, 1, 5, 5), dict(padding=2, groups=64)), ("32 x 64 x 1 x 1000, 64 of 1x5", (32, 64, 1, 1000), (64, 64, 1, 5), dict(padding=(0, 2))),
         ("1 x 3 x 224 x 224, 64 of 7x7 / 2", (1, 3, 224, 224), (64, 3, 7, 7), dict(padding=3, stride=2))]


@times("conv2d")
def conv2d_times():
    for what, x, w, how in TIMED:
        a, k, b, s = some(*x), some(*w), some(w[0]), shapes(x, w, **how)
        y = new(x[0], w[0], s["OH"], s["OW"])
        yield what, fast("conv2d", CONV, x=a, w=k, b=b, y=y, **s), lambda: conv(a, k, b, how)


@times("conv2d_back")
def conv2d_back_times():
    for what, x, w, how in TIMED:
        a, k, s = some(*x), some(*w), shapes(x, w, **how)
        g = some(x[0], w[0], s["OH"], s["OW"])
        yield what, fast("conv2d_back", CONV, x=a, w=k, y=g, gx=new(*x), gw=new(*w), gb=new(w[0]), **s), lambda: conv_back(g, a, k, how)


# ---- batch norm -------------------------------------------------------------------------------

NORM = "x y N C L w b rm rv momentum eps training mean inv threads gy gx gw gb".split()


def norm_cases():
    for shape in ((4, 3, 5, 5), (2, 4, 1, 3), (16, 8, 28, 28), (3, 2, 2, 1), (1, 5, 40), (5, 3, 7), (9, 6, 33), (32, 32, 16, 16), (7, 3, 64, 65), (2, 1, 100),
                  (8, 5), (2, 1), (3, 4), (6, 9), (7, 9), (16, 33), (40, 17), (64, 100), (300, 6), (19, 8)):
        for affine, kept, training in ((1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 1, 0)):
            yield shape, affine, kept, training


@check("batch_norm", "batch_norm: mean and deviation", "batch_norm: running statistics")
def batch_norm(t, tm, tr):
    for threads in (1, 4, 6):
        torch.set_num_threads(threads)
        for shape, affine, kept, training in norm_cases():
            N, c = shape[:2]
            L = some(*shape).numel() // N // c
            x = some(*shape, scale=3) + some(c).reshape(1, c, *[1] * (len(shape) - 2))
            w, b = (some(c), some(c)) if affine else (None, None)
            rm, rv = (some(c), torch.rand(c) + 0.1) if kept else (None, None)
            rm2, rv2 = (None, None) if rm is None else (rm.clone(), rv.clone())
            want, mean2, inv2 = torch.native_batch_norm(x, w, b, rm2, rv2, bool(training), 0.1, 1e-5)
            y, mean, inv = new(*shape), new(c), new(c)
            call("batch_norm", NORM, ["y", "mean", "inv", "rm", "rv"], x=x, y=y, N=N, C=c, L=L, w=w, b=b, rm=rm, rv=rv, momentum=0.1, eps=1e-5, training=training, mean=mean, inv=inv, threads=threads)
            where = f"{shape} affine={affine} kept={kept} training={training} threads={threads}"
            t.add(y, want, where)
            if training:
                tm.add(mean, mean2, where + " mean")
                tm.add(inv, inv2, where + " 1/deviation")
            if kept:
                tr.add(rm, rm2, where + " mean")
                tr.add(rv, rv2, where + " variance")


@check("batch_norm_back: x", "batch_norm_back: weights", "batch_norm_back: bias")
def batch_norm_back(tx, tw, tb):
    for threads in (1, 4, 6):
        torch.set_num_threads(threads)
        for shape, affine, kept, training in norm_cases():
            if not kept:
                continue
            N, c = shape[:2]
            L = some(*shape).numel() // N // c
            x, g = some(*shape, scale=3) + 1, some(*shape)
            w, b = (some(c), some(c)) if affine else (None, None)
            rm, rv = some(c), torch.rand(c) + 0.1
            _, mean, inv = torch.native_batch_norm(x, w, b, rm, rv, bool(training), 0.1, 1e-5)
            want = A.native_batch_norm_backward(g, x, w, rm, rv, mean, inv, bool(training), 1e-5, [True, bool(affine), bool(affine)])
            gx, gw, gb = new(*shape), new(c), new(c)
            call("batch_norm_back", NORM, ["gx", "gw", "gb"], x=x, N=N, C=c, L=L, w=w, rm=rm, rv=rv, eps=1e-5, training=training, mean=mean if training else None,
                 inv=inv if training else None, threads=threads, gy=g, gx=gx, gw=gw if affine else None, gb=gb if affine else None)
            where = f"{shape} affine={affine} training={training} threads={threads}"
            tx.add(gx, want[0], where)
            if affine:
                tw.add(gw, want[1], where)
                tb.add(gb, want[2], where)


NORMS = [("16 x 8 x 28 x 28", (16, 8, 28, 28)), ("16 x 16 x 14 x 14", (16, 16, 14, 14)), ("32 x 32 x 32 x 32", (32, 32, 32, 32)), ("32 x 64 x 16 x 16", (32, 64, 16, 16)), ("32 x 64 x 56 x 56", (32, 64, 56, 56)),
         ("64 x 128", (64, 128)), ("512 x 1024", (512, 1024))]


def norm_times(training, back):
    for what, shape in NORMS:
        N, c = shape[:2]
        x, g, w, b, rm, rv = some(*shape), some(*shape), some(c), some(c), torch.zeros(c), torch.ones(c)
        args = dict(x=x, N=N, C=c, L=x.numel() // N // c, w=w, b=b, rm=rm, rv=rv, eps=1e-5, momentum=0.1, training=training, threads=6)
        _, mean, inv = torch.native_batch_norm(x, w, b, rm, rv, True, 0.1, 1e-5)
        if back:
            yield what, fast("batch_norm_back", NORM, **args, mean=mean, inv=inv, gy=g, gx=new(*shape), gw=new(c), gb=new(c)), lambda: A.native_batch_norm_backward(g, x, w, rm, rv, mean, inv, True, 1e-5, [True] * 3)
        else:
            yield what + ("" if training else ", not training"), fast("batch_norm", NORM, **args, y=new(*shape), mean=new(c), inv=new(c)), lambda: torch.native_batch_norm(x, w, b, rm, rv, bool(training), 0.1, 1e-5)


@times("batch_norm")
def batch_norm_times():
    yield from norm_times(1, False)
    yield from norm_times(0, False)


@times("batch_norm_back")
def batch_norm_back_times():
    yield from norm_times(1, True)


# ---- pooling ----------------------------------------------------------------------------------

POOL = "x y at N C H W OH OW KH KW SH SW PH PW DH DW pad divisor gx".split()
POOLS = [((2, 3, 8, 8), 2, {}), ((1, 2, 9, 11), 2, {}), ((2, 3, 28, 28), 2, {}), ((2, 3, 14, 14), 2, {}), ((1, 2, 7, 6), 2, {}), ((1, 2, 7, 9), 2, dict(ceil_mode=True)), ((3, 2, 56, 56), 3, dict(stride=2, padding=1)),
         ((2, 2, 13, 17), 3, dict(stride=1)), ((2, 2, 13, 17), 3, dict(stride=1, padding=1)), ((1, 3, 20, 21), 3, {}), ((1, 2, 12, 30), (2, 5), dict(stride=(1, 2), padding=(1, 2))), ((1, 1, 5, 5), 5, {}),
         ((2, 3, 3, 3), 3, dict(stride=2, padding=1)), ((1, 2, 1, 50), (1, 3), dict(stride=(1, 2), padding=(0, 1))), ((1, 2, 15, 16), 3, dict(stride=2, ceil_mode=True)), ((1, 2, 10, 10), 4, dict(stride=3, padding=2, ceil_mode=True)),
         ((32, 64, 16, 16), 2, {}), ((1, 1, 2, 2), 2, {}), ((2, 2, 30, 31), 7, dict(stride=7, padding=3)), ((1, 1, 31, 3), 2, dict(stride=1))]
DILATED = [((1, 2, 20, 23), 3, dict(dilation=2)), ((1, 2, 20, 23), 3, dict(dilation=(2, 3), stride=2, padding=1)), ((1, 2, 12, 23), 3, dict(dilation=2, stride=1, padding=1, ceil_mode=True))]


def pool_args(shape, kernel, how, out):
    kernel = two(kernel)
    (sh, sw), (ph, pw), (dh, dw) = two(how.get("stride", kernel)), two(how.get("padding", 0)), two(how.get("dilation", 1))
    N, c, H, W = shape
    return dict(N=N, C=c, H=H, W=W, OH=out[2], OW=out[3], KH=kernel[0], KW=kernel[1], SH=sh, SW=sw, PH=ph, PW=pw, DH=dh, DW=dw)


def odd_numbers(x):
    """Ties, infinities, zeros of both signs and some that are no numbers."""
    x = (x * 2).round()
    flat = x.reshape(-1)
    for value in (-float("inf"), float("inf"), -0.0, float("nan")):
        flat[torch.randint(0, flat.numel(), (max(1, flat.numel() // 40),))] = value
    return x


@check("max_pool2d", "max_pool2d: places", "max_pool2d_back")
def max_pool2d(t, ti, tb):
    for shape, kernel, how in POOLS + DILATED:
        for x in (some(*shape), (some(*shape) * 1.5).round(), odd_numbers(some(*shape)), torch.full(shape, -float("inf"))):
            want, places = F.max_pool2d(x, kernel, **how, return_indices=True)
            args, where = pool_args(shape, kernel, how, want.shape), f"{shape} {kernel} {how}"
            y, at = new(*want.shape), torch.full(want.shape, -5)
            call("max_pool2d", POOL, ["y", "at"], x=x, y=y, at=at, **args)
            t.add(y, want, where)
            ti.add(at, places, where)
            y = new(*want.shape)
            call("max_pool2d", POOL, ["y"], x=x, y=y, **args)
            t.add(y, want, where + " without places")
            g, gx = some(*want.shape), new(*shape)
            g.reshape(-1)[0] = -0.0
            call("max_pool2d_back", POOL, ["gx"], y=g, at=at, gx=gx, **args)
            tb.add(gx, A.max_pool2d_with_indices_backward(g, x, two(kernel), two(how.get("stride", kernel)), two(how.get("padding", 0)), two(how.get("dilation", 1)), how.get("ceil_mode", False), places), where)


@check("avg_pool2d", "avg_pool2d_back")
def avg_pool2d(t, tb):
    for shape, kernel, how in POOLS:
        for pad, divisor in ((True, None), (False, None), (True, 3), (False, -2)):
            x = some(*shape)
            x.reshape(-1)[:20] = -0.0
            more = dict(count_include_pad=pad, divisor_override=divisor)
            want = F.avg_pool2d(x, kernel, **how, **more)
            args, where = pool_args(shape, kernel, how, want.shape), f"{shape} {kernel} {how} {more}"
            y = new(*want.shape)
            call("avg_pool2d", POOL, ["y"], x=x, y=y, pad=pad, divisor=divisor, **args)
            t.add(y, want, where)
            g, gx = some(*want.shape), new(*shape)
            g.reshape(-1)[0] = -0.0
            call("avg_pool2d_back", POOL, ["gx"], y=g, gx=gx, pad=pad, divisor=divisor, **args)
            tb.add(gx, A.avg_pool2d_backward(g, x, two(kernel), two(how.get("stride", kernel)), two(how.get("padding", 0)), how.get("ceil_mode", False), pad, divisor), where)


@check("mean_pool", "mean_pool_back")
def mean_pool(t, tb):
    for shape in ((2, 3, 7, 7), (1, 4, 1, 1), (3, 2, 1, 5), (2, 2, 4, 2), (16, 32, 14, 14), (2, 3, 56, 56), (1, 1, 3, 3), (1, 1, 61, 67), (8, 64, 16, 16), (5, 7, 1, 8)):
        x = some(*shape).requires_grad_()
        with torch.enable_grad():
            want = F.adaptive_avg_pool2d(x, 1)
            g = some(*want.shape)
            back = torch.autograd.grad(want, x, g)[0]
        y, gx = new(*want.shape), new(*shape)
        args = dict(zip("NCHW", shape))
        call("mean_pool", POOL, ["y"], x=x.detach(), y=y, **args)
        t.add(y, want, str(shape))
        call("mean_pool_back", POOL, ["gx"], y=g, gx=gx, **args)
        tb.add(gx, back, str(shape))


POOL_SHAPES = [("16 x 8 x 28 x 28, 2x2", (16, 8, 28, 28), 2, {}), ("16 x 16 x 14 x 14, 2x2", (16, 16, 14, 14), 2, {}), ("32 x 32 x 32 x 32, 2x2", (32, 32, 32, 32), 2, {}), ("32 x 64 x 16 x 16, 2x2", (32, 64, 16, 16), 2, {}),
               ("32 x 64 x 56 x 56, 2x2", (32, 64, 56, 56), 2, {}), ("32 x 64 x 56 x 56, 3x3 / 2", (32, 64, 56, 56), 3, dict(stride=2, padding=1)), ("32 x 64 x 28 x 28, 3x3 / 1", (32, 64, 28, 28), 3, dict(stride=1, padding=1))]


def pool_times(name, theirs):
    for what, shape, kernel, how in POOL_SHAPES:
        x = some(*shape)
        want, at = F.max_pool2d(x, kernel, **how, return_indices=True)
        args = pool_args(shape, kernel, how, want.shape)
        g = some(*want.shape)
        if name.endswith("back"):
            mine = fast(name, POOL, y=g, at=at, gx=new(*shape), pad=1, **args)
        else:
            mine = fast(name, POOL, x=x, y=new(*want.shape), at=at.clone() if "max" in name else None, pad=1, **args)
        yield what, mine, lambda: theirs(x, g, at, two(kernel), two(how.get("stride", kernel)), two(how.get("padding", 0)))


@times("max_pool2d")
def max_pool2d_times():
    yield from pool_times("max_pool2d", lambda x, g, at, k, s, p: F.max_pool2d(x, k, s, p))


@times("max_pool2d_back")
def max_pool2d_back_times():
    yield from pool_times("max_pool2d_back", lambda x, g, at, k, s, p: A.max_pool2d_with_indices_backward(g, x, k, s, p, (1, 1), False, at))


@times("avg_pool2d")
def avg_pool2d_times():
    yield from pool_times("avg_pool2d", lambda x, g, at, k, s, p: F.avg_pool2d(x, k, s, p))


@times("avg_pool2d_back")
def avg_pool2d_back_times():
    yield from pool_times("avg_pool2d_back", lambda x, g, at, k, s, p: A.avg_pool2d_backward(g, x, k, s, p, False, True, None))


@times("mean_pool")
def mean_pool_times():
    for what, shape, _, _ in POOL_SHAPES[:5]:
        x = some(*shape)
        yield what.split(",")[0], fast("mean_pool", POOL, x=x, y=new(*shape[:2]), **dict(zip("NCHW", shape))), lambda: F.adaptive_avg_pool2d(x, 1)


@times("mean_pool_back")
def mean_pool_back_times():
    for what, shape, _, _ in POOL_SHAPES[:5]:
        x = some(*shape).requires_grad_()
        g = some(*shape[:2])
        n = shape[2] * shape[3]
        yield what.split(",")[0], fast("mean_pool_back", POOL, y=g, gx=new(*shape), **dict(zip("NCHW", shape))), lambda: (g[:, :, None, None].expand(shape) / n)


# ---- recurrent layers -------------------------------------------------------------------------

RNN = "x y h0 c0 w_ih w_hh b_ih b_hh T B I H work cn gy ghn gcn gx gh0 gc0 gw_ih gw_hh gb_ih gb_hh".split()
KINDS = {"lstm": (4, 6, torch.nn.LSTM, {}), "gru": (3, 4, torch.nn.GRU, {}), "rnn_tanh": (1, 1, torch.nn.RNN, {}), "rnn_relu": (1, 1, torch.nn.RNN, {"nonlinearity": "relu"})}


def rnn_case(kind, T, B, I, H, bias=True, ends=False):
    """(what the way there takes, what the way back takes, what they give, PyTorch's answers)"""
    gates, work, layer, more = KINDS[kind]
    net = layer(I, H, bias=bias, **more)
    x, h0, c0 = some(T, B, I).requires_grad_(), some(1, B, H).requires_grad_(), some(1, B, H).requires_grad_()
    with torch.enable_grad():
        y, last = net(x, (h0, c0) if kind == "lstm" else h0)
        g, gh, gc = some(T, B, H), some(1, B, H), some(1, B, H)
        outs, gs = [y], [g]
        if ends:
            outs += list(last) if kind == "lstm" else [last]
            gs += [gh, gc] if kind == "lstm" else [gh]
        inputs = [x, h0] + ([c0] if kind == "lstm" else []) + list(net.parameters())
        back = torch.autograd.grad(outs, inputs, gs)
    names = ["gx", "gh0"] + (["gc0"] if kind == "lstm" else []) + ["gw_ih", "gw_hh", "gb_ih", "gb_hh"][:4 if bias else 2]
    weights = [p.detach() for p in net.parameters()]
    args = dict(zip(("w_ih", "w_hh", "b_ih", "b_hh"), weights), x=x.detach(), h0=h0.detach()[0], T=T, B=B, I=I, H=H)
    if kind == "lstm":
        args["c0"] = c0.detach()[0]
    there = dict(args, y=new(T, B, H), work=new(T, B, work * H), cn=new(B, H) if kind == "lstm" else None)
    again = dict(args, y=there["y"], work=there["work"], gy=g, ghn=gh[0] if ends else None, gcn=gc[0] if ends and kind == "lstm" else None, **{n: new(*b.shape) for n, b in zip(names, back)})
    return there, again, dict(zip(names, back)), y.detach(), last[1].detach()[0] if kind == "lstm" else None, (net, x, h0, c0, g)


def rnn_check(kind):
    def run(t, tb):
        for T, B, I, H in ((1, 1, 1, 1), (3, 2, 4, 5), (5, 3, 7, 8), (4, 1, 16, 16), (12, 8, 64, 64), (7, 5, 30, 48), (9, 16, 10, 33), (20, 4, 8, 128), (6, 32, 100, 24), (3, 64, 64, 64), (1, 8, 64, 64), (5, 12, 256, 256), (2, 2, 3, 100)):
            for bias in (True, False):
                for ends in (False, True):
                    there, again, want, y, cn, _ = rnn_case(kind, T, B, I, H, bias, ends)
                    where = f"{T} steps, batch {B}, {I} -> {H}, bias={bias}, ends={ends}"
                    call(kind, RNN, ["y", "work", "cn"], **there)
                    t.add(there["y"], y, where)
                    if cn is not None:
                        t.add(there["cn"], cn, where + " cell")
                    call(kind + "_back", RNN, list(want), **again)
                    for name in want:
                        tb.add(again[name], want[name].reshape(again[name].shape), where + " " + name)
    run.__name__ = kind
    check(kind, kind + "_back")(run)

    def run_times(back):
        for T, B, H in ((32, 8, 64), (64, 32, 256), (1, 1, 64), (100, 64, 128)):
            there, again, _, _, _, (net, x, h0, c0, g) = rnn_case(kind, T, B, H, H)
            mine = fast(kind, RNN, **there)
            mine()
            state = (h0, c0) if kind == "lstm" else h0
            if back:
                def theirs():
                    with torch.enable_grad():
                        y, _ = net(x, state)
                        torch.autograd.backward(y, g)

                def both(first=mine, second=fast(kind + "_back", RNN, **again)):
                    first()
                    second()
                yield f"{T} steps, batch {B}, {H} wide, with the way there", both, theirs
            else:
                yield f"{T} steps, batch {B}, {H} wide", mine, lambda: net(x, state)
    run_times.__name__ = kind
    TIMES[kind], TIMES[kind + "_back"] = (lambda: run_times(False)), (lambda: run_times(True))
    TIMES[kind].__name__, TIMES[kind + "_back"].__name__ = kind, kind + "_back"


for _kind in KINDS:
    rnn_check(_kind)


# ---- shapes nobody thought of -------------------------------------------------------------------

@check("random shapes: conv2d", "random shapes: conv2d_back", "random shapes: pooling", "random shapes: recurrent")
def random_shapes(tc, tcb, tp, tr, count=150 if QUICK else 600):
    pick = lambda *v: random.choice(v)
    for i in range(count):
        g, per, made, N = pick(1, 1, 1, 1, 2, 3), pick(1, 2, 3, 4, 8, 16, 33, 64), pick(1, 2, 3, 4, 8, 16, 40, 64), pick(1, 2, 3, 5, 8, 15, 17)
        if not i % 4:
            g, per, made = per * 2, 1, pick(1, 1, 2)
        kernel, stride, dilation = pick((3, 3), (1, 1), (5, 5), (1, 3), (3, 1), (2, 2), (7, 7), (4, 3), (1, 9)), pick((1, 1), (1, 1), (2, 2), (1, 2), (3, 3)), pick((1, 1), (1, 1), (1, 1), (2, 2), (1, 3))
        padding, H, W = (random.randint(0, kernel[0]), random.randint(0, kernel[1])), random.randint(1, 40), random.randint(1, 40)
        if H + 2 * padding[0] < dilation[0] * (kernel[0] - 1) + 1 or W + 2 * padding[1] < dilation[1] * (kernel[1] - 1) + 1 or N * per * g * H * W > 3000000:
            continue
        how = dict(stride=stride, padding=padding, dilation=dilation, groups=g)
        x, w = (N, per * g, H, W), (made * g, per, *kernel)
        a, k, b, s, where = some(*x), some(*w), some(w[0]), shapes(x, w, **how), f"{x} {w} {how}"
        y = new(N, w[0], s["OH"], s["OW"])
        call("conv2d", CONV, ["y"], x=a, w=k, b=b, y=y, **s)
        if N < 16 or dilation != (1, 1):
            tc.add(y, conv(a, k, b, how), where)
        grad = some(*y.shape)
        out = [new(*x), new(*w), new(w[0])]
        call("conv2d_back", CONV, ["gx", "gw", "gb"], x=a, w=k, y=grad, gx=out[0], gw=out[1], gb=out[2], **s)
        for mine, theirs in zip(out, conv_back(grad, a, k, how)):
            tcb.add(mine, theirs, where)
        kernel = two(pick(2, 2, 3, 3, 4, (2, 3), (1, 5)))
        how = dict(stride=two(pick(1, 2, 2, 3, (1, 2))), padding=(random.randint(0, kernel[0] // 2), random.randint(0, kernel[1] // 2)), ceil_mode=pick(True, False))
        if H + 2 * how["padding"][0] < kernel[0] or W + 2 * how["padding"][1] < kernel[1]:
            continue
        where = f"{x} {kernel} {how}"
        a = odd_numbers(a) if i % 2 else a
        want, places = F.max_pool2d(a, kernel, **how, return_indices=True)
        s, y, at = pool_args(x, kernel, how, want.shape), new(*want.shape), torch.full(want.shape, -5)
        call("max_pool2d", POOL, ["y", "at"], x=a, y=y, at=at, **s)
        tp.add(y, want, where)
        tp.add(at, places, where + " places")
        grad, gx, rest = some(*want.shape), new(*x), (two(kernel), how["stride"], how["padding"])
        call("max_pool2d_back", POOL, ["gx"], y=grad, at=at, gx=gx, **s)
        tp.add(gx, A.max_pool2d_with_indices_backward(grad, a, *rest, (1, 1), how["ceil_mode"], places), where + " back")
        pad = pick(True, False)
        call("avg_pool2d", POOL, ["y"], x=a, y=y, pad=pad, **s)
        tp.add(y, F.avg_pool2d(a, kernel, **how, count_include_pad=pad), where + " mean")
        call("avg_pool2d_back", POOL, ["gx"], y=grad, gx=gx, pad=pad, **s)
        tp.add(gx, A.avg_pool2d_backward(grad, a, *rest, how["ceil_mode"], pad, None), where + " mean back")
        if i % 3 == 0:
            kind, T, B, I, H = pick(*KINDS), random.randint(1, 9), pick(1, 2, 3, 4, 5, 7, 8, 13, 16), random.randint(1, 90), pick(random.randint(2, 90), 8 * random.randint(1, 16))
            there, again, back, want, _, _ = rnn_case(kind, T, B, I, H, pick(True, False), pick(True, False))
            call(kind, RNN, ["y", "work", "cn"], **there)
            tr.add(there["y"], want, f"{kind} {T} steps, batch {B}, {I} -> {H}")
            call(kind + "_back", RNN, list(back), **again)
            for name in back:
                tr.add(again[name], back[name].reshape(again[name].shape), f"{kind} {T} steps, batch {B}, {I} -> {H} {name}")


def main(names):
    helpers()
    torch.manual_seed(7)
    random.seed(7)
    wanted = lambda name: not names or any(name.startswith(n) for n in names)
    with torch.no_grad():
        for group, f in CHECKS.items():
            if not any(wanted(n) for n in group):
                continue
            if f is not random_shapes and not hasattr(LIB, "pk_c_" + f.__name__):
                print(f"{f.__name__}: not in the library")
                continue
            tallies = [Tally() for _ in group]
            f(*tallies)
            for name, t in zip(group, tallies):
                print(f"{name}: {t}", flush=True)
        print(f"\n{'microseconds, the best of many':60}{'ours':>10}{'PyTorch':>10}  threads   times as fast")
        for name, f in TIMES.items():
            if not wanted(name) or not hasattr(LIB, "pk_c_" + f.__name__.removesuffix("_times")):
                continue
            for what, ours, theirs in f():
                seconds = 0.08 if QUICK else 0.4
                torch.set_num_threads(1)
                mine = best(ours, seconds)
                found = []
                for threads in (1, 6, 18):
                    torch.set_num_threads(threads)
                    found.append((best(theirs, seconds), threads))
                (least, threads) = min(found)
                print(f"{name + ', ' + what:60}{mine:10.1f}{least:10.1f}{threads:9}{least / mine:15.1f}", flush=True)
                time.sleep(0.25)        # PyTorch's threads go on spinning for a while


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
