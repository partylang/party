"""The loops of party/numpy/_front.nn.s against PyTorch's own kernels: the same bits, and how fast.

    demos/projects/.venvs/py3.15-37bf51bf/bin/python tests/torch/loops.py [name ...]

Assembles the .s files by themselves, so it needs neither a built party nor NumPy. One line
a function: how many numbers are identical to PyTorch's (or the largest difference in units
of the last place), then the time per number, ours / PyTorch's with one thread.
"""
import ctypes as C
import glob
import mmap
import os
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


class Kind:
    """The type of number at work: every check runs for float32, then for float64 (names with _f8)."""

    def use(self, dtype):
        self.dtype, self.wide = dtype, dtype == torch.float64
        self.suffix, self.c, self.flags, self.whole = ("_f8", C.c_double, C.c_int64, torch.int64) if self.wide else ("", C.c_float, C.c_int32, torch.int32)


K = Kind()
K.use(torch.float32)
SIZES = [(1, 1), (1, 3), (2, 4), (3, 5), (4, 7), (5, 8), (6, 13), (7, 16), (9, 31), (8, 64), (3, 65), (6, 127), (64, 128), (5, 200), (3, 321), (4, 768), (2, 1027), (1, 5000), (3, 20011), (33, 384)]


# Calls fn (x0) with eight arguments from [x1] and s0, s1 as they come, every register the callee
# has to keep holding a number of its own, and writes to [x2]: x0, s0, how many were changed.
CALLER = """
    .globl _loops_call
    .p2align 2
_loops_call:
    stp x29, x30, [sp, #-176]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    str x2, [sp, #160]
    mov x9, x0
    mov x10, x1
.irp r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
    mov x\\r, #\\r + 0x700
.endr
.irp r, 8, 9, 10, 11, 12, 13, 14, 15
    mov x11, #\\r + 0x900
    fmov d\\r, x11
.endr
    ldp x0, x1, [x10]
    ldp x2, x3, [x10, #16]
    ldp x4, x5, [x10, #32]
    ldp x6, x7, [x10, #48]
    blr x9
    ldr x10, [sp, #160]
    str x0, [x10]
    str d0, [x10, #8]
    mov x12, #0
.irp r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
    cmp x\\r, #\\r + 0x700
    cinc x12, x12, ne
.endr
.irp r, 8, 9, 10, 11, 12, 13, 14, 15
    fmov x11, d\\r
    cmp x11, #\\r + 0x900
    cinc x12, x12, ne
.endr
    str x12, [x10, #16]
    ldp x19, x20, [sp, #16]
    ldp x21, x22, [sp, #32]
    ldp x23, x24, [sp, #48]
    ldp x25, x26, [sp, #64]
    ldp x27, x28, [sp, #80]
    ldp d8, d9, [sp, #96]
    ldp d10, d11, [sp, #112]
    ldp d12, d13, [sp, #128]
    ldp d14, d15, [sp, #144]
    ldp x29, x30, [sp], #176
    ret
"""


def build():
    """One library from the files as the package puts them together, and one function to call them with."""
    where = tempfile.mkdtemp()
    parts = [os.path.join(NUMPY, "_front.s")] + sorted(glob.glob(os.path.join(NUMPY, "_front.*.s")))
    source, library = os.path.join(where, "nn.s"), os.path.join(where, "nn.dylib")
    with open(source, "w") as out:
        out.write("\n".join(open(p).read() for p in parts if os.path.exists(p)) + CALLER)
    done = subprocess.run(["cc", "-dynamiclib", source, "-o", library, "-framework", "Accelerate"], capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stderr[:4000])
    lib = C.CDLL(library)
    shutil.rmtree(where)
    return lib


LIB = build()


class Fenced:
    """Memory between two pages nobody may touch: a loop that reads or writes past an array dies here."""
    PAGE = 16384

    def __init__(self, size=1 << 20):
        self.size, libc = size, C.CDLL(None)
        self.map = mmap.mmap(-1, size + 2 * self.PAGE)
        start = C.addressof(C.c_char.from_buffer(self.map))
        self.low, self.high = start + self.PAGE, start + self.PAGE + size
        for page in (start, self.high):
            assert libc.mprotect(C.c_void_p(page), C.c_size_t(self.PAGE), 0) == 0

    def place(self, size, at_end):
        return self.high - size if at_end else self.low


FENCES = [Fenced() for _ in range(12)]


def fenced(x, which):
    """A copy of x up against a page nobody may touch, for the arrays that a struct points to."""
    at = FENCES[which].place(x.element_size() * x.numel(), True)
    out = torch.frombuffer((K.c * x.numel()).from_address(at), dtype=K.dtype)
    return out.copy_(x.reshape(-1))


calls = 0


class Back(C.Structure):
    _fields_ = [("x0", C.c_int64), ("d0", C.c_double), ("changed", C.c_int64)]

    def number(self):
        """The float that came back: s0 is the first half of d0."""
        return K.c.from_buffer_copy(C.c_double(self.d0)).value


def call(name, *args, floats=()):
    """Call `pk_n_<name>` with tensors, structs, whole numbers and None, then floats in s0, s1; gives (x0, s0).

    The tensors go through fenced memory, up against its end and its start by turns."""
    global calls
    calls += 1
    given, moved = (C.c_int64 * 8)(), []
    for i, a in enumerate(args):
        if torch.is_tensor(a):
            size = a.numel() * a.element_size()
            twin = next((m for m in moved if m[0] is a), None)
            if twin:
                given[i] = twin[1]
                continue
            assert a.is_contiguous() and size <= FENCES[i].size
            given[i] = FENCES[i].place(size, calls % 2)
            C.memmove(given[i], a.data_ptr(), size)
            moved.append((a, given[i], size))
        else:
            given[i] = C.addressof(a) if isinstance(a, C.Structure) else a or 0
    back = Back()
    LIB.loops_call.argtypes = [C.c_void_p] * 3 + [K.c] * 2
    LIB.loops_call.restype = None
    LIB.loops_call(C.cast(getattr(LIB, "pk_n_" + name + K.suffix), C.c_void_p), C.addressof(given), C.addressof(back), *floats, *[0.0] * (2 - len(floats)))
    assert not back.changed, f"{name} gave back {back.changed} registers changed"
    for a, at, size in moved:
        C.memmove(a.data_ptr(), at, size)
    return back.x0, back.number()


def bits(x):
    """Floats as whole numbers in their order: the next float is the next number."""
    x = x.detach().contiguous().reshape(-1).view(K.whole).to(torch.int64)
    return torch.where(x < 0, -(x & (2 ** 63 - 1 if K.wide else 2 ** 31 - 1)), x)


class Tally:
    """How many numbers agreed, and the worst that did not."""

    def __init__(self):
        self.same = self.total = self.worst = 0
        self.zeros = 0
        self.where = ""

    def add(self, ours, theirs, where=""):
        ours, theirs = torch.as_tensor(ours, dtype=K.dtype), torch.as_tensor(theirs, dtype=K.dtype)
        a, b = ours.contiguous().reshape(-1), theirs.contiguous().reshape(-1)
        assert a.numel() == b.numel(), where
        same = (a.view(K.whole) == b.view(K.whole)) | (a.isnan() & b.isnan())
        self.same += int(same.sum())
        self.total += a.numel()
        if not bool(same.all()):
            worst = int((bits(a) - bits(b)).abs()[~same].max())
            self.zeros += int(((a == 0) & (b == 0) & ~same).sum())
            if worst >= self.worst:
                self.worst, self.where = worst, where

    def __str__(self):
        out = f"identical {self.same}/{self.total}"
        if self.same != self.total:
            out += f", largest difference {self.worst} ulp at {self.where}" + (f", {self.zeros} only in the sign of a zero" if self.zeros else "")
        return out


def clock(f, n):
    """Nanoseconds per number: the best of many short runs."""
    once = time.perf_counter()
    f()
    f()
    turns = max(1, int(4e-4 / max((time.perf_counter() - once) / 2, 1e-7)))
    best = 1e9
    for _ in range(60):
        start = time.perf_counter()
        for _ in range(turns):
            f()
        best = min(best, (time.perf_counter() - start) / turns)
    return best / n * 1e9


def fast(name, *args, floats=()):
    """A call with its arguments made beforehand, for the clock (what is left of ctypes is about 0.2 us a call)."""
    fn = getattr(LIB, "pk_n_" + name + K.suffix)
    fn.restype = None
    fn.argtypes = None
    ready = [C.c_void_p(a.data_ptr()) if torch.is_tensor(a) else C.byref(a) if isinstance(a, C.Structure | C.Array) else C.c_void_p(a) for a in args] + [K.c(f) for f in floats]
    return lambda keep=args: fn(*ready)      # `keep`: the tensors have to outlive the pointers


CHECKS = {}


def check(f):
    CHECKS[f.__name__] = f
    return f


def some(*shape, scale=1.0):
    return torch.randn(*shape) * scale


@check
def layer_norm(t):
    for rows, n in SIZES:
        for weight, bias in ((1, 1), (0, 0), (1, 0), (0, 1)):
            for shift in (0.0, 3.0):
                x, w, b = some(rows, n) + shift, some(n) if weight else None, some(n) if bias else None
                y, mean, rstd = torch.empty(rows, n), torch.empty(rows), torch.empty(rows)
                call("layer_norm", y, x, rows, n, w, b, mean, rstd, floats=[1e-5])
                want = torch.native_layer_norm(x, [n], w, b, 1e-5)
                for mine, theirs, what in zip((y, mean, rstd), want, ("out", "mean", "1/std")):
                    t.add(mine, theirs, f"{rows}x{n} w{weight} b{bias} {what}")
    x, w, b, y, mean, rstd = some(64, 128), some(128), some(128), torch.empty(64, 128), torch.empty(64), torch.empty(64)
    return fast("layer_norm", y, x, 64, 128, w, b, mean, rstd, floats=[1e-5]), lambda: torch.native_layer_norm(x, [128], w, b, 1e-5)


class LayerNormBack(C.Structure):
    _fields_ = [(n, C.c_void_p) for n in ("mean", "rstd", "gweight", "gbias")]

    def __init__(self, *tensors):
        self.keep = tensors
        super().__init__(*[None if x is None else x.data_ptr() for x in tensors])


@check
def layer_norm_back(t):
    for rows, n in SIZES:
        for weight in (1, 0):
            x, g, w = some(rows, n) + 1, some(rows, n), some(n) if weight else None
            _, mean, rstd = torch.native_layer_norm(x, [n], w, w, 1e-5)
            gx, gw, gb = torch.empty(rows, n), torch.zeros(n), torch.zeros(n)
            mean1, rstd1, gw, gb = (fenced(a, 8 + i) for i, a in enumerate((mean, rstd, gw, gb)))
            s = LayerNormBack(mean1, rstd1, gw if weight else None, gb if weight else None)
            call("layer_norm_back", gx, g, x, rows, n, w, s)
            want = A.native_layer_norm_backward(g, x, [n], mean, rstd, w, w, [True, bool(weight), bool(weight)])
            for mine, theirs, what in zip((gx, gw, gb) if weight else (gx,), want, ("x", "weight", "bias")):
                t.add(mine, theirs, f"{rows}x{n} w{weight} {what}")
    x, g, w, gx, gw, gb = some(64, 128), some(64, 128), some(128), torch.empty(64, 128), torch.zeros(128), torch.zeros(128)
    _, mean, rstd = torch.native_layer_norm(x, [128], w, w, 1e-5)
    s = LayerNormBack(mean, rstd, gw, gb)
    return fast("layer_norm_back", gx, g, x, 64, 128, w, s), lambda: A.native_layer_norm_backward(g, x, [128], mean, rstd, w, w, [True] * 3)


# ---- numbers one by one ---------------------------------------------------------------------

def inputs(n, limit=None):
    """Numbers of every size, ordinary ones first; `limit` keeps them under it."""
    out = [some(n), some(n, scale=4), some(n, scale=40), some(n) * torch.exp(some(n, scale=20)).clamp(1e-30, 1e30)]
    odd = some(max(n, 1))
    odd[::3] = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 13.2, -13.3, 88.0, -88.5, 104.0, -104.5, 1e30])[torch.arange(0, max(n, 1), 3) // 3 % 12]
    out.append(odd[:n])
    return out


COUNTS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 63, 64, 65, 100, 127, 8192, 20001]


def forward(name, theirs):
    def run(t):
        for n in COUNTS:
            for i, x in enumerate(inputs(n)):
                y = torch.empty(n)
                call(name, y, x, n)
                t.add(y, theirs(x), f"n={n} inputs {i}")
                want = theirs(x)
                call(name, x, x, n)
                t.add(x, want, f"n={n} inputs {i} in place")
        x, y = some(64, 128), torch.empty(64, 128)
        return fast(name, y, x, 8192), lambda: theirs(x)
    run.__name__ = name
    check(run)


def backward(name, theirs, squash=lambda x: x):
    def run(t):
        for n in COUNTS:
            for i, x in enumerate(inputs(n)):
                x, g, y = squash(x), some(n), torch.empty(n)
                call(name, y, g, x, n)
                want = theirs(g, x)
                t.add(y, want, f"n={n} inputs {i}")
                call(name, g, g, x, n)
                t.add(g, want, f"n={n} inputs {i} in place")
        x, g, y = squash(some(64, 128)), some(64, 128), torch.empty(64, 128)
        return fast(name, y, g, x, 8192), lambda: theirs(g, x)
    run.__name__ = name
    check(run)


forward("gelu", lambda x: F.gelu(x))
backward("gelu_back", lambda g, x: A.gelu_backward(g, x))
forward("gelu_tanh", lambda x: F.gelu(x, approximate="tanh"))
backward("gelu_back_tanh", lambda g, x: A.gelu_backward(g, x, approximate="tanh"))
forward("silu", F.silu)
backward("silu_back", A.silu_backward)
forward("relu", torch.relu)
backward("relu_back", lambda g, x: A.threshold_backward(g, x, 0))
backward("sigmoid_back", A.sigmoid_backward, torch.sigmoid)
backward("tanh_back", A.tanh_backward, torch.tanh)


# ---- optimizers -----------------------------------------------------------------------------

def constants(names, *values):
    """The struct an optimizer takes: its numbers in the type at work, then the flags."""
    made = type("Constants", (C.Structure,), {"_fields_": [(n, K.c) for n in names.split()] + [("flags", K.flags)]})
    return made(*values)


def adam_constants(step, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, decoupled=False, maximize=False):
    b1, b2 = betas
    return constants("shrink decay one1 beta2 one2 root eps size", 1 - lr * weight_decay if decoupled else 1, 0 if decoupled else weight_decay, 1 - b1, b2, 1 - b2, (1 - b2 ** step) ** 0.5, eps,
                -(lr / (1 - b1 ** step)), int(maximize))


def sgd_constants(*values):
    return constants("decay momentum rest size", *values)


@check
def adam(t):
    ways = [dict(), dict(lr=0.02, betas=(0.8, 0.95), eps=1e-6), dict(weight_decay=0.1), dict(amsgrad=True), dict(maximize=True), dict(betas=(0.3, 0.9)), dict(betas=(0.5, 0.9), weight_decay=0.01, amsgrad=True),
            dict(betas=(0.0, 0.9), amsgrad=True), dict(weight_decay=0.1, amsgrad=True, maximize=True), dict(betas=(0.1, 0.9), weight_decay=0.2)]
    for kind in (torch.optim.Adam, torch.optim.AdamW):
        for way in ways:
            for n in (1, 5, 8, 13, 16, 64, 8192, 1003):
                way = {"weight_decay": 0.01 if kind is torch.optim.AdamW else 0, **way}
                theirs = some(n).requires_grad_()
                p, m, v, u = theirs.detach().clone(), torch.zeros(n), torch.zeros(n), torch.zeros(n) if way.get("amsgrad") else None
                optimizer = kind([theirs], foreach=False, **way)
                for step in range(1, 5):
                    theirs.grad = some(n)
                    call("adam", p, theirs.grad, m, v, u, n, adam_constants(step, decoupled=kind is torch.optim.AdamW, **{k: x for k, x in way.items() if k != "amsgrad"}))
                    optimizer.step()
                    state = optimizer.state[theirs]
                    for mine, want, what in zip((p, m, v, u), (theirs, state["exp_avg"], state["exp_avg_sq"], state.get("max_exp_avg_sq")), ("p", "exp_avg", "exp_avg_sq", "max")):
                        if mine is not None:
                            t.add(mine, want.detach(), f"{kind.__name__} {way} n={n} step {step} {what}")
    p, g, m, v = some(64, 128), some(64, 128), torch.zeros(64, 128), torch.zeros(64, 128)
    theirs = p.clone().requires_grad_()
    theirs.grad = g
    optimizer = torch.optim.AdamW([theirs], foreach=False)
    return fast("adam", p, g, m, v, 0, 8192, adam_constants(3, weight_decay=0.01, decoupled=True)), optimizer.step


@check
def sgd(t):
    for way in (dict(), dict(momentum=0.9), dict(momentum=0.9, weight_decay=0.01), dict(momentum=0.9, dampening=0.3), dict(momentum=0.9, nesterov=True), dict(weight_decay=0.1),
                dict(momentum=0.7, nesterov=True, weight_decay=0.1, maximize=True), dict(maximize=True)):
        for n in (1, 5, 8, 13, 16, 64, 8192, 1003):
            theirs = some(n).requires_grad_()
            p, b = theirs.detach().clone(), torch.empty(n) if way.get("momentum") else None
            optimizer = torch.optim.SGD([theirs], lr=0.01, foreach=False, **way)
            for step in range(4):
                theirs.grad = some(n)
                flags = int(way.get("maximize", 0)) | 2 * way.get("nesterov", 0) | (4 if not step else 0)
                call("sgd", p, theirs.grad, b, n, sgd_constants(way.get("weight_decay", 0), way.get("momentum", 0), 1 - way.get("dampening", 0), -0.01, flags))
                optimizer.step()
                t.add(p, theirs.detach(), f"{way} n={n} step {step} p")
                if b is not None:
                    t.add(b, optimizer.state[theirs]["momentum_buffer"], f"{way} n={n} step {step} buffer")
    p, g, b = some(64, 128), some(64, 128), torch.zeros(64, 128)
    theirs = p.clone().requires_grad_()
    theirs.grad = g
    optimizer = torch.optim.SGD([theirs], lr=0.01, momentum=0.9, foreach=False)
    return fast("sgd", p, g, b, 8192, sgd_constants(0, 0.9, 1, -0.01, 0)), optimizer.step


# ---- rows: softmax and the loss ---------------------------------------------------------------

def rows_of(rows, n):
    """Logits: ordinary ones, ones far apart, and some with infinities (a masked row)."""
    out = [some(rows, n), some(rows, n, scale=60) - 20, some(rows, n, scale=3)]
    out[2][:, ::3] = -float("inf")
    return out


def by_row(name, theirs, squash):
    def run(t):
        for rows, n in SIZES:
            for i, x in enumerate(rows_of(rows, n)):
                y, g, out = squash(x), some(rows, n), torch.empty(rows, n)
                call(name, out, g, y, rows, n)
                t.add(out, theirs(g, y), f"{rows}x{n} inputs {i}")
        y, g, out = squash(some(64, 128)), some(64, 128), torch.empty(64, 128)
        return fast(name, out, g, y, 64, 128), lambda: theirs(g, y)
    run.__name__ = name
    check(run)


by_row("softmax_back", lambda g, y: A._softmax_backward_data(g, y, -1, K.dtype), lambda x: torch.softmax(x, -1))
by_row("log_softmax_back", lambda g, y: A._log_softmax_backward_data(g, y, -1, K.dtype), lambda x: torch.log_softmax(x, -1))


@check
def log_softmax(t):
    for rows, n in SIZES:
        for i, x in enumerate(rows_of(rows, n)):
            y = torch.empty(rows, n)
            call("log_softmax", y, x, rows, n)
            t.add(y, torch.log_softmax(x, -1), f"{rows}x{n} inputs {i}")
    x, y = some(64, 128), torch.empty(64, 128)
    return fast("log_softmax", y, x, 64, 128), lambda: torch.log_softmax(x, -1)


@check
def cross_entropy(t):
    for rows, n in SIZES + [(700, 5), (5000, 3)]:
        for i, x in enumerate(rows_of(rows, n)):
            for ignored in (False, True):
                target = torch.randint(0, n, (rows,))
                if ignored:
                    target[torch.rand(rows) < 0.3] = -100
                y = torch.empty(rows, n)
                count, total = call("cross_entropy", x, target, rows, n, y, -100)
                t.add(y, torch.log_softmax(x, -1), f"{rows}x{n} inputs {i} log softmax")
                assert count == int((target != -100).sum())
                t.add(total, F.cross_entropy(x, target, reduction="sum"), f"{rows}x{n} inputs {i} sum")
                if count:
                    t.add(torch.tensor(total) / torch.tensor(float(count)), F.cross_entropy(x, target), f"{rows}x{n} inputs {i} mean")
    assert call("cross_entropy", some(3, 4), torch.tensor([0, 4, 1]), 3, 4, torch.empty(3, 4), -100)[0] == -2
    x, y, target = some(64, 128), torch.empty(64, 128), torch.randint(0, 128, (64,))
    return fast("cross_entropy", x, target, 64, 128, y, -100), lambda: F.cross_entropy(x, target)


@check
def cross_entropy_back(t):
    def theirs(y, target, way, count):
        g = A.nll_loss_backward(torch.tensor(1.0), y, target, None, way, -100, count)
        return A._log_softmax_backward_data(g, y, -1, K.dtype)
    for rows, n in SIZES:
        for i, x in enumerate(rows_of(rows, n)[:2]):
            for way in (1, 2):
                target = torch.randint(0, n, (rows,))
                target[torch.rand(rows) < 0.2] = -100
                count = int((target != -100).sum())
                if not count:
                    continue
                y, out = torch.log_softmax(x, -1), torch.empty(rows, n)
                call("cross_entropy_back", out, y, target, rows, n, -100, floats=[1 / count if way == 1 else 1])
                t.add(out, theirs(y, target, way, torch.tensor(float(count))), f"{rows}x{n} inputs {i} {'mean' if way == 1 else 'sum'}")
    y, out, target, count = torch.log_softmax(some(64, 128), -1), torch.empty(64, 128), torch.randint(0, 128, (64,)), torch.tensor(64.0)
    return fast("cross_entropy_back", out, y, target, 64, 128, -100, floats=[1 / 64]), lambda: theirs(y, target, 1, count)


@check
def scale(t):
    for n in COUNTS:
        for i, x in enumerate(inputs(n)):
            y = torch.empty(n)
            call("scale", y, x, n, floats=[0.3])
            t.add(y, x * 0.3, f"n={n} inputs {i}")
    x, y = some(64, 128), torch.empty(64, 128)
    return fast("scale", y, x, 8192, floats=[0.3]), lambda: x * 0.3


@check
def causal_mask(t):
    for n in (1, 2, 5, 17, 64, 100):
        for first, rows in ((0, n), (n // 3, n - n // 3), (n - 1, 1), (0, 0)):
            x = some(rows, n)
            want = x.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1)[first:first + rows], -float("inf"))
            call("causal_mask", x, rows, n, first)
            t.add(x, want, f"n={n} from row {first}")
    x, mask = some(90, 90), torch.ones(90, 90, dtype=torch.bool).triu(1)
    return fast("causal_mask", x, 90, 90, 0), lambda: x.masked_fill(mask, -float("inf")), 8100



def main(names):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    for dtype in (torch.float32, torch.float64):
        K.use(dtype)
        torch.set_default_dtype(dtype)
        for name, f in CHECKS.items():
            if names and name + K.suffix not in names:
                continue
            if not hasattr(LIB, "pk_n_" + name + K.suffix):
                if names or not K.wide:
                    print(f"{name}{K.suffix}: not in the library")
                continue
            with torch.no_grad():
                t = Tally()
                mine, theirs, *n = f(t)
                n = n[0] if n else 64 * 128
                a, b = clock(mine, n), clock(theirs, n)
            print(f"{name}{K.suffix}: {t}, {a:.3f} / {b:.3f} ns ({b / a:.1f}x)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
