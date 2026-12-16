#!/usr/bin/env python3
"""party.numpy's fft against NumPy's, to the last bit.

Judged as in linalg.py beside it: `identical` is the same dtype, shape and kind
of result and the same bytes, or the same exception with the same message. Run
it with a Python that has NumPy:

    path/to/python tests/numpy/fft.py [--speed]
"""
import itertools
import os
import sys

import numpy as real

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import linalg as checks     # noqa: E402 (how to judge a case, and party.numpy)
from linalg import In, best, cup, numbers, report      # noqa: E402

import party.numpy._fft as mine     # noqa: E402

KINDS = ("complex128", "float64", "complex64", "float32")
NORMS = (None, "backward", "ortho", "forward")
ONE_AXIS = ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft")
SEVERAL = ("fft2", "ifft2", "fftn", "ifftn", "rfft2", "irfft2", "rfftn", "irfftn")


def case(name, *args, **kwargs):
    checks.case(name, *args, theirs=getattr(real.fft, name), ours=getattr(mine, name), **kwargs)


def fits(name, kind):
    return kind[0] != "c" or name not in ("rfft", "ihfft", "rfft2", "rfftn")


def length_cases():
    """Every length up to 400, then ones with large primes, high powers and all the passes."""
    lengths = [*range(1, 401), 512, 625, 720, 729, 997, 1000, 1009, 1024, 1155, 1331, 2048, 2187, 2310, 2401, 3125, 4096, 4999, 5000,
               6561, 7919, 8192, 10000, 10007, 14641, 16384, 16807, 30030, 32768, 46189, 50000, 65536, 65537, 99991, 100000]
    for n in lengths:
        for kind in KINDS:
            for name in ONE_AXIS[:4]:
                if fits(name, kind):
                    x = In(numbers(n // 2 + 1 if name == "irfft" else n, kind))
                    for norm in (None, "forward") if n > 64 else NORMS:
                        case(name, x, n if name == "irfft" else None, norm=norm)
        case("hfft", In(numbers(n // 2 + 1, "complex128")), n)
        case("ihfft", In(numbers(n, "float64")))


def layout_cases():
    """Stacks, axes, steps, and more or fewer numbers than the transform takes."""
    views = (None, lambda a: a[::-1], lambda a: a[..., ::2], lambda a: a[..., ::-1], lambda a: a.transpose(2, 0, 1), lambda a: a[1:, :, 1:])
    for kind, name in itertools.product((*KINDS, "int64", "bool", "float16"), ONE_AXIS):
        if not fits(name, kind):
            case(name, In(numbers((3, 4), kind)))
            continue
        for shape in ((1, 5, 8), (2, 3, 16), (4, 1, 15), (3, 2, 1), (5, 4, 22), (2, 2, 34)):
            for view in views:
                x = In(numbers(shape, kind), view)
                for axis in (-1, 0, 1):
                    case(name, x, axis=axis)
                    if name in ("irfft", "hfft") and not x.real().shape[axis]:
                        continue
                    for n, norm in ((1, None), (4, "ortho"), (7, "forward"), (16, None), (30, "ortho"), (61, None)):
                        case(name, x, n, axis, norm)
        for shape, axis in (((0, 4), -1), ((4, 0), 0), ((4, 0), 1), ((0,), -1), ((), -1), ((3,), 1), ((3,), -2)):
            case(name, In(numbers(shape, kind)), axis=axis)
            if name not in ("irfft", "hfft") or 0 not in shape[axis:][:1]:      # NumPy reads beyond an input of no numbers here
                case(name, In(numbers(shape, kind)), 4, axis)
        for n in (0, -1, 4.0, "x"):
            if n != "x":
                case(name, In(numbers(4, kind)), n)
        case(name, In(numbers(4, kind)), norm="x")
        for n in (2, 5, 128, 1009):
            x = numbers(n, kind)
            for special in (0.0, -0.0, real.inf, real.nan):
                if x.dtype.kind in "fc":
                    y = x.copy()
                    y[n // 2] = special
                    case(name, In(y))
                    case(name, In(real.full(n, special, kind)))
            case(name, In(real.ones(n, kind)))
            case(name, In(real.arange(n).astype(kind)))


def several_cases():
    for kind, name in itertools.product((*KINDS, "int64"), SEVERAL):
        if not fits(name, kind):
            continue
        for shape in ((4, 6), (5, 8), (3, 4, 10), (2, 3, 4, 5), (16, 17), (1, 3), (2, 2)):
            x = In(numbers(shape, kind))
            for norm in NORMS:
                case(name, x, norm=norm)
            case(name, In(numbers(shape[::-1], kind), lambda a: a.T))
            case(name, x, axes=(0, 1))
            case(name, x, axes=(1, 0))
            case(name, x, (3, 8), (-1, 0))
            case(name, x, (-1, 5), (0, 1))
            case(name, x, (3, 5))
        if name[-1] == "n":
            case(name, x)
            case(name, In(numbers((3, 4, 5), kind)), axes=(0, 1, 2))
            case(name, In(numbers((3, 4, 5), kind)), axes=(1,))
            case(name, In(numbers((3, 4, 5), kind)), (2, 3))
            case(name, In(numbers(7, kind)))
            case(name, In(numbers((), kind)))
            case(name, x, axes=())
            case(name, x, axes=(0, 0))
        for s, axes in (((2,), (0, 1)), ((2, 2), (0, 9)), (None, (5,)), ((None, 2), (0, 1)), ((0, 2), (0, 1))):
            case(name, x, s, axes)
        case(name, In(numbers(5, kind)))


def out_cases():
    """Results put into an array that is given: of the right kind, of another, with steps, or not possible."""
    def with_out(module, name, to_mine):
        def call(x, shape, kind, view, **kwargs):
            out = view(module.zeros(shape, dtype=kind))
            done = getattr(real.fft if to_mine is None else mine, name)(x, out=out, **kwargs)
            assert done is out
            return out
        return call
    for name, kind in itertools.product(("fft", "ifft", "rfft", "irfft", "ihfft", "hfft", "fftn", "rfftn", "irfftn"), KINDS):
        if not fits(name, kind):
            continue
        x = numbers((6, 8), kind)
        right = getattr(real.fft, name)(x)
        for out_kind in (*KINDS, "int64"):
            for view in (lambda a: a, lambda a: a[:, ::-1]):
                for shape in (right.shape, (6, 3), (6,)):
                    for norm in (None, "ortho"):
                        checks.case(name, In(x), shape, out_kind, view, norm=norm, label="with out",
                                    theirs=with_out(real, name, None), ours=with_out(cup, name, True))
    for name in ("fft", "ifft"):
        for n in (4, 8, 16, 60, 1009):
            def in_place(module, fn):
                def call(x):
                    return fn(x, out=x)
                return call
            checks.case(name, In(numbers(n, "complex128")), label="in place",
                        theirs=in_place(real, getattr(real.fft, name)), ours=in_place(cup, getattr(mine, name)))
    case("fft", In(numbers(4, "float64")), out=[1])


def frequency_cases():
    for n in (1, 2, 5, 8, 9, 1000, 0, -1, 4.0):
        for d in (1.0, 0.1, 2, 1e-3):
            case("fftfreq", n, d)
            case("rfftfreq", n, d)
    case("fftfreq", 5, device="cpu")
    case("rfftfreq", 5, device="gpu")
    for name in ("fftshift", "ifftshift"):
        for kind in ("float64", "complex64", "int64", "bool"):
            for shape in ((1,), (6,), (7,), (3, 4), (2, 5, 3), (0,)):
                for axes in (None, 0, -1, (0,), (0, -1), 5, (0, 5)):
                    case(name, In(numbers(shape, kind)), axes)


def speed():
    print(f"\n{'best of many, microseconds':30}{'numpy':>11}{'party':>11}{'party is':>12}")
    for name, kind in (("fft", "complex128"), ("fft", "float64"), ("rfft", "float64"), ("irfft", "complex128"), ("fft", "complex64")):
        for shape in ((16,), (64,), (100,), (256,), (1000,), (1009,), (1024,), (4096,), (10000,), (16384,), (65536,), (100000,), (1000, 16), (256, 256)):
            x = In(numbers(shape if name != "irfft" else (*shape[:-1], shape[-1] // 2 + 1), kind))
            q, p = x.cup(), x.real()
            theirs, ours = getattr(real.fft, name), getattr(mine, name)
            t, o = best(lambda: theirs(p), 0.15), best(lambda: ours(q), 0.15)
            print(f"{name + ' ' + kind + ' ' + ' x '.join(map(str, shape)):30}{t:11.2f}{o:11.2f}{t / o:11.2f}x")


if __name__ == "__main__":
    for name in real.fft.__all__:
        checks.TALLY.setdefault("names", [0, 0, 0])[0 if hasattr(mine, name) and name in mine.__all__ else 2] += 1
    length_cases()
    layout_cases()
    several_cases()
    out_cases()
    frequency_cases()
    status = report()
    if "--speed" in sys.argv:
        speed()
    sys.exit(status)
