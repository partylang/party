"""party/numpy/_front.math.s against real PyTorch, bit for bit.

Run with an interpreter that has PyTorch. Assembles the file by itself into a temporary directory, calls
its loops through ctypes, and compares them with torch on the same numbers: every special value, every
exponent, random numbers of many scales, special values next to ordinary ones, every size from 0 to 70,
1,000 and 100,003, in place and not, and for the functions that matter most in float32 every 251st of all
2^32 bit patterns. Any not-a-number equals any other.

    python tests/torch/mathloops.py [name ...] [--every N]     every Nth pattern instead, for every f4 function

PyTorch does sigmoid, exp2, atanh, sinh and cosh two vectors at a time and what is left over (under 8 f4
or 4 f8 at the end) one number at a time, with the C library, whose last bit can differ. The plain loops give
the vector answer everywhere, so for these the left over ones are not compared; the loops called NAME_row do
both, and are compared whole, and NAME_one is compared with PyTorch on numbers with a step between them.

Prints `name T: identical/total, ns per number: ours / torch` per function, then a total; exits 1 if
anything differs.
"""
import ctypes
import os
import subprocess
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "..", "..", "party", "numpy", "_front.math.s")
NAMES = ("exp sigmoid tanh log sin cos erf expm1 log2 log10 log1p tan asin acos atan sinh cosh asinh acosh "
         "atanh erfc exp2").split()
SWEPT = ("exp", "sigmoid", "tanh", "log", "sin", "cos", "erf")
BY_TWO = ("sigmoid", "exp2", "atanh", "sinh", "cosh")                # two vectors at a time, then one number
DT = {"f4": torch.float32, "f8": torch.float64}
IT = {"f4": torch.int32, "f8": torch.int64}
P, N = ctypes.c_void_p, ctypes.c_long


def built():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "math.dylib")
        subprocess.run(["cc", "-dynamiclib", os.path.abspath(SOURCE), "-o", out], check=True)
        return ctypes.CDLL(out)


lib = built()


def both_ways(name, t):
    """Whether this one is done two vectors at a time and then singly (sinh and cosh f4 are all the C library's)."""
    return name in BY_TWO and not (t == "f4" and name in ("sinh", "cosh"))


def ours(name, t, x, in_place=False):
    """The loop over x, with a few numbers after the end to see that they are left alone."""
    n = len(x)
    y = torch.full((n + 5,), 77.0, dtype=x.dtype)
    if in_place:
        y[:n] = x
    getattr(lib, f"pk_m_{name}_{t}")(P(y.data_ptr()), P(y.data_ptr() if in_place else x.data_ptr()), N(n))
    if not (y[n:] == 77.0).all():
        raise SystemExit(f"{name} {t}: wrote past the end, {n} numbers")
    return y[:n]


def theirs(name, x):
    return getattr(torch, name)(x, 0) if "softmax" in name else getattr(torch, name)(x)


def same(a, b, t):
    """How many are the same: the same bits, or both not a number."""
    return int(((a.view(IT[t]) == b.view(IT[t])) | (a.isnan() & b.isnan())).sum())


class Count:
    def __init__(self, name, t):
        self.name, self.t, self.right, self.total, self.shown = name, t, 0, 0, 0

    def check(self, x, in_place=False):
        a, b = ours(self.name, self.t, x, in_place), theirs(self.name, x)
        if both_ways(self.name, self.t):
            row = ours(self.name + "_row", self.t, x, in_place)
            one = ours(self.name + "_one", self.t, x, in_place)
            apart = theirs(self.name, torch.stack([x, x], 1)[:, 0])     # a step of two: singly all along
            self.right += same(row, b, self.t) + same(one, apart, self.t)
            self.total += 2 * len(x)
            step = 32 // x.element_size()
            m = len(x) // step * step
            a, b, x = a[:m], b[:m], x[:m]
        good = same(a, b, self.t)
        self.right, self.total = self.right + good, self.total + len(x)
        if good != len(x) and self.shown < 4:
            self.shown += 1
            bad = (a.view(IT[self.t]) != b.view(IT[self.t])) & ~(a.isnan() & b.isnan())
            print(f"  {self.name} {self.t}, {len(x)} numbers: of {x[bad][:3].tolist()} "
                  f"{a[bad][:3].tolist()}, not {b[bad][:3].tolist()}")


def specials(t):
    v = [0.0, 0.5, 1.0, 1.5, 0.75, 2.0, 3.0, 10.0, 100.0, float("inf"), float("nan"), 1e-8, 1e-9, 1e-4, 2.2, 2.5,
         4.2, 4.3, 6.0, 8.664339, 8.66434, 9.3, 9.34568, 9.4, 10.1, 15.0, 16.635, 18.71, 27.3, 36.74, 87.3, 87.34, 88.0,
         88.7228, 88.73, 89.0, 89.4, 89.5, 100.1, 103.9, 104.1, 125.0, 126.0, 127.9, 128.0, 149.5, 150.1, 708.3, 709.78,
         709.79, 710.0, 745.2, 1000.1, 1021.5, 1023.9, 1024.0, 1074.5, 2000.0, 39000.0, 39000.004, 1e6, 1e10, 1e13,
         1e14, 1.1e14, 1e30, 1.2e38, 1.3e38, 3.4028234e38, 1.1754944e-38, 1e-40, 1.4e-45, torch.pi, torch.pi / 2,
         torch.pi / 4, 1 - 2**-24, 1 + 2**-23, 1 - 2**-53, 1 + 2**-52]
    if t == "f8":
        v += [1e200, 1e307, 1.3e308, 1.7976931348623157e308, 2.2250738585072014e-308, 1e-310, 5e-324]
    return torch.tensor(v + [-a for a in v], dtype=DT[t])


def exponents(t):
    """A few numbers of every exponent, both signs."""
    if t == "f4":
        e = torch.arange(512, dtype=torch.int64).repeat_interleave(16)
        bits = e << 23 | torch.randint(0, 1 << 23, e.shape)
        return torch.where(bits >= 1 << 31, bits - (1 << 32), bits).to(torch.int32).view(torch.float32)
    e = torch.arange(-2048, 2048, dtype=torch.int64).repeat_interleave(16)
    return (e << 52 | torch.randint(0, 1 << 52, e.shape)).view(torch.float64)


def scaled(n, t, r):
    return torch.randn(n, dtype=DT[t]) * (1, 0.01, 3, 10, 40, 200, 1e-5, 1000, 1e5, 1e9, 1e16)[r % 11]


def elementwise(name, t, every):
    c = Count(name, t)
    sp = specials(t)
    c.check(torch.cat([sp, sp.flip(0)]))
    for _ in range(8):
        c.check(exponents(t))
    for r in range(22):
        c.check(scaled(100003 if r < 11 else 1000, t, r), in_place=r % 2 == 1)
    for lo, hi in ((0, 2), (-1, 1), (0.5, 1.5), (-20, 20), (-110, 110)):
        c.check(torch.rand(100003, dtype=DT[t]) * (hi - lo) + lo)
    for r in range(71 * 11):
        x = scaled(r % 71, t, r // 7)
        if r % 3:
            few = torch.rand(len(x)) < (0.05, 0.3)[r % 2]
            x = torch.where(few, sp[torch.randint(0, len(sp), (len(x),))], x)
        c.check(x, in_place=r % 5 == 0)
    if t == "f4" and (every or name in SWEPT):
        step = every or 251
        for lo in range(0, 1 << 32, 1 << 28):
            b = torch.arange(lo + (-lo % step), lo + (1 << 28), step, dtype=torch.int64)
            c.check(torch.where(b >= 1 << 31, b - (1 << 32), b).to(torch.int32).view(torch.float32))
    return c


def rows(name, t):
    """softmax and log_softmax: one row, of every size."""
    c = Count(name, t)
    inf = float("inf")
    for r in range(4000):
        x = scaled(r % 71 or 71, t, r // 71) if r % 100 > 1 else scaled((1000, 100003)[r % 100], t, r // 100)
        if r % 7 == 0:
            x[torch.rand(len(x)) < 0.3] = -inf
        if r % 97 == 0:
            x[torch.rand(len(x)) < 0.1] = (float("nan"), inf)[r % 2]
        if r % 211 == 0:
            x[:] = -inf
        c.check(x, in_place=r % 5 == 0)
    return c


def speed(name, t):
    res = []
    for n in (1000, 100000):
        x = torch.rand(n, dtype=DT[t]) * 0.98 + 0.01
        if name in ("exp", "tanh", "sigmoid", "sin", "cos", "tan", "erf", "erfc", "expm1", "exp2", "atan", "sinh", "cosh",
                    "asinh", "softmax", "log_softmax"):
            x = torch.randn(n, dtype=DT[t]) * 3
        if name == "acosh":
            x += 1
        y, f, g = torch.empty_like(x), getattr(lib, f"pk_m_{name}_{t}"), getattr(torch, name)
        a, b, count = P(y.data_ptr()), P(x.data_ptr()), N(n)
        more = (0,) if "softmax" in name else ()
        for call in (lambda: f(a, b, count), lambda: g(x, *more, out=y)):
            best = float("inf")
            for _ in range(12):
                reps = max(1, 100000 // n)
                at = time.perf_counter()
                for _ in range(reps):
                    call()
                best = min(best, (time.perf_counter() - at) / reps / n * 1e9)
            res.append(best)
    return "{:.2f} / {:.2f} at 1,000, {:.2f} / {:.2f} at 100,000".format(*res)


def main():
    args = sys.argv[1:]
    every = 0
    if "--every" in args:
        i = args.index("--every")
        every = int(args[i + 1])
        del args[i:i + 2]
    torch.set_num_threads(1)            # with more, PyTorch's threads start their vectors where their share starts
    torch.manual_seed(1)
    right = total = 0
    for t in ("f4", "f8"):
        for name in NAMES + ["softmax", "log_softmax"]:
            if args and name not in args:
                continue
            c = rows(name, t) if "softmax" in name else elementwise(name, t, every)
            right, total = right + c.right, total + c.total
            print(f"{name} {t}: {c.right}/{c.total}, ns per number: {speed(name, t)}", flush=True)
    print(f"total: {right}/{total}")
    return right != total


if __name__ == "__main__":
    sys.exit(main())
