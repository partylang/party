"""An ordinary Python program that hands its heavy functions to Party.

    python use_it.py        # with party installed in the same environment

`accel.load` compiles hot.py the first time (and caches the result); after
that `fast.collatz_longest` is native code, called like any Python function.
"""
import os
import time

import hot                      # the same file, as plain Python
from party import accel

fast = accel.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hot.py"))


def clock(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, (time.perf_counter() - start) * 1000


for label, module in (("python", hot), ("compiled", fast)):
    result, ms = clock(module.collatz_longest, 300000)
    print(f"collatz_longest(300000) = {result}   {label}: {ms:.1f} ms")

values = [float(i % 97) for i in range(200000)]
for label, module in (("python", hot), ("compiled", fast)):
    result, ms = clock(module.smooth, values, 25)
    print(f"smooth(200000 floats) -> {len(result)} values, last {result[-1]:.3f}   {label}: {ms:.1f} ms")

try:
    fast.checked_ratio(1, 0)
except ValueError as e:
    print("an exception from compiled code arrives as a Python exception:", e)
