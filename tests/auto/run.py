#!/usr/bin/env python3
"""Tests for the functions Party picks by itself (party/auto.py), which is how
a hybrid binary, a Disco cell and a boosted run in Mode use Party.

    python3 tests/auto/run.py

idioms.py holds everyday shapes of plain-Python function. Each one that Party
picks is called many times, compiled behind its guard (party/autorun.py) and
interpreted, and must give the same value of the same type, or raise the same
kind of exception. A function Party leaves to CPython is listed with the
reason. A search that can fall off the end (None in Python) must be left.
"""
import inspect
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from party import accel, auto, autorun  # noqa: E402
import idioms  # noqa: E402

with open(idioms.__file__, encoding="utf-8") as f:
    derived, busy, reasons = auto.plan(f.read())
copy = os.path.join(tempfile.mkdtemp(), "idioms.py")
with open(copy, "w", encoding="utf-8") as f:
    f.write(derived)
lib = accel.load(copy)
specs = lib._manifest["functions"]
INTS = [0, 1, 2, 3, 7, 10, 12, 97, 100, -1, -7, 1000, 25, 2**31, -2**31, 2**62]
SMALL = [0, 1, 2, 3, 5, 9, 16, 30]
FLOATS = [0.0, 0.5, 1.5, 2.5, -0.5, -2.5, 3.14159, 1e10, -1e-9, 2.675]
LISTS_I = [[], [1], [3, -1, 2], [0, 0, 0], [5, -5, 5, -5], [-3, -2, -9], list(range(20)), [2**40, -2**40, 7]]
LISTS_F = [[1.0], [0.5, -0.25, 3.0], [1e9, 1e-9], [2.0, 2.0]]
LISTS_S = [[], ["a"], ["party", "mode", ""], ["x", "y", "x"]]
STRS = ["", "a", "party", "x y"]
ARGS = {
    "first_factor": [(n,) for n in [2, 3, 4, 9, 13, 15, 49, 97, 1, 0]],
    "find_index": [(xs, v) for xs in LISTS_I for v in (0, 2, 5, 99)],
    "last_negative": [(xs,) for xs in LISTS_I], "largest": [(xs,) for xs in LISTS_I],
    "half_or_zero": [(n,) for n in SMALL], "truthy_count": [(n,) for n in SMALL],
    "floor_ops": [(a, b) for a in (7, -7, 0, 13, -13) for b in (2, -2, 3, -3, 5)],
    "power": [(a, b) for a in (2, -2, 3, 10, 0) for b in (0, 1, 2, 5, -1, -2, 70)],
    "to_int": [(x,) for x in FLOATS], "mean": [(xs,) for xs in LISTS_F], "chained": [(n,) for n in SMALL],
    "countdown": [(n,) for n in SMALL], "digits": [(n,) for n in SMALL], "initials": [(xs,) for xs in LISTS_S],
    "has_word": [(xs, w) for xs in LISTS_S for w in ("x", "", "mode")], "evens": [(n,) for n in SMALL],
    "sorted_tail": [(xs, k) for xs in LISTS_I for k in (1, 2, 5)], "pairs": [(xs,) for xs in LISTS_I],
    "empty_is_false": [(xs, s, f) for xs in ([], [0], [1]) for s in ("", "0", "a") for f in (0.0, -0.0, 0.1)],
    "hypot_sum": [(n,) for n in SMALL], "big": [(n,) for n in (1, 5, 20, 21, 25, 40)],
    "div": [(a, b) for a in (1, 7, -7) for b in (5, 2, 1, 0, -4)], "minmax": [(xs,) for xs in LISTS_F],
    # not 5000: Python gives up at its recursion limit, and compiled code goes deeper. A known difference.
    "depth": [(n,) for n in (0, 1, 50, 900)], "default_step": [(10,), (10, 3), (0,), (7, 7)],
    "bits": [(n,) for n in (0, 1, 255, 2**40, 12345)], "shifts": [(a, b) for a in (1, 5, 255) for b in (0, 3, 20, 62)],
    "float_fmt": [(n,) for n in SMALL], "neg_index": [(xs,) for xs in LISTS_I],
}
def call(fn, args):
    try:
        v = fn(*[list(a) if isinstance(a, list) else a for a in args])
        return ("value", type(v).__name__, repr(v))
    except RecursionError: return ("raise", "RecursionError", "")
    except Exception as e: return ("raise", type(e).__name__, str(e))
bad = 0
compiled = 0
left = []
for name, fn in inspect.getmembers(idioms, inspect.isfunction):
    if name not in specs or name not in busy:
        why = reasons.get(name) or lib._manifest.get("skipped", {}).get(name) or "its types cannot cross into compiled code"
        print(f"--    {name}: left to CPython ({why})")
        left.append(name)
        continue
    compiled += 1
    guarded = autorun.guard(fn, getattr(lib, name), specs[name]["types"])
    wrong = []
    for args in ARGS[name]:
        want, got = call(fn, args), call(guarded, args)
        if want != got: wrong.append((args, want, got))
    if wrong:
        bad += 1
        a, w, g = wrong[0]
        print(f"WRONG {name}: {len(wrong)} of {len(ARGS[name])} calls differ, e.g. {name}{a}: Python {w[1]} {w[2] or w[0]}, compiled {g[1]} {g[2] or g[0]}")
    else:
        print(f"ok    {name} ({len(ARGS[name])} calls)")
# these two return a value in a loop and otherwise fall off the end: compiled, they would give 0 for None
must_stay = [name for name in ("first_factor", "find_index") if name not in left]
for name in must_stay:
    print(f"WRONG {name}: it can return None, and was compiled")
print(f"{compiled} compiled, {len(left)} left to CPython, {bad + len(must_stay)} wrong")
sys.exit(1 if bad or must_stay else 0)
