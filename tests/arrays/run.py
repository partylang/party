#!/usr/bin/env python3
"""Functions over NumPy arrays, as Python runs them and as party.arrays runs them.

    python tests/arrays/run.py          with a Python that has NumPy

Every case calls one function of shapes.py twice with equal arguments: the
plain function, and the same function with Party in front of it. Both must
give the same value of the same type (a NumPy number stays a NumPy number, an
array keeps its dtype and shape), leave the arrays they were given in the same
state, or raise the same exception. Each case also says whether the compiled
code is expected to have answered, or Python: a case that silently fell back
to Python would otherwise pass for the wrong reason.
"""
import importlib.util
import math
import os
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

try:
    import numpy as np
except ImportError:
    raise SystemExit("tests/arrays/run.py needs NumPy: run it with a Python that has it")

from party import arrays


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "shapes.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    if isinstance(a, (float, np.floating)) and math.isnan(a):
        return math.isnan(b)
    return a == b


def show(value):
    if isinstance(value, np.ndarray):
        return f"array{value.shape} of {value.dtype}"
    return f"{type(value).__name__} {value!r}"


def cases():
    rng = np.random.default_rng(7)
    f = rng.standard_normal(200)
    g = rng.standard_normal(150)
    ints = rng.integers(-50, 50, 300)
    grid = rng.standard_normal((12, 9))
    ordered = np.sort(rng.standard_normal(500))
    probs = np.abs(f) / np.abs(f).sum()
    labels = (rng.random(200) > 0.5).astype(np.int64)
    nans = np.array([3.0, np.nan, 1.0, 2.0, np.nan, 0.5, -1.0])
    corners = rng.random((40, 2)) * 50
    boxes = np.hstack([corners, corners + 5 + rng.random((40, 2)) * 20])
    order = np.argsort(-rng.random(40))
    f32, g32, i32 = f.astype(np.float32), g.astype(np.float32), ints.astype(np.int32)
    u8 = (np.abs(ints) * 3).astype(np.uint8)
    grid32 = grid.astype(np.float32)
    tenths = np.array([0.1, 0.2, 0.3, 0.25, 0.1], np.float32)
    image = rng.integers(0, 256, (9, 12)).astype(np.uint8)
    rng64 = rng.standard_normal((9, 9))
    rng32 = rng64.astype(np.float32)
    ANY = "any"
    cube = rng.standard_normal((3, 4, 5))
    small = rng.integers(0, 9, (4, 5))
    C, PY = "compiled", "python"
    return [
        ("total", lambda: (f,), C), ("total", lambda: (ints,), C), ("total", lambda: (f[::3],), C),
       
        ("total", lambda: (f > 0,), PY),
        ("total", lambda: (np.zeros(0),), PY), ("total", lambda: (list(f),), PY),
        ("total", lambda: (f.astype(">f8"),), PY), ("total", lambda: (np.ma.masked_array(f),), PY),
        ("total", lambda: (cube,), PY),
        ("count_above", lambda: (f, 0.25), C), ("count_above", lambda: (ints, 3), C),
        ("count_above", lambda: (f, np.float64(0.25)), PY), ("count_above", lambda: (f, 1), C),
        ("dtw", lambda: (f, g), C), ("dtw", lambda: (ints, ints[::-1]), C), ("dtw", lambda: (f, ints), C),
        ("argmax", lambda: (f,), C), ("argmax", lambda: (ints,), C),
        ("largest", lambda: (f,), C), ("largest", lambda: (ints,), C),
        ("largest", lambda: (np.array([1.0, np.nan, 3.0]),), C), ("largest", lambda: (np.array([np.nan, 1.0]),), C),
        ("dot", lambda: (f, f), C), ("dot", lambda: (f, g), C), ("dot", lambda: (ints, f), C),
        ("first_or_zero", lambda: (f, 0), C), ("first_or_zero", lambda: (f, 3), C), ("first_or_zero", lambda: (ints, 3), PY),
        ("norm", lambda: (f,), C), ("spread", lambda: (f,), C), ("spread", lambda: (ints,), C),
        ("mean", lambda: (f,), C), ("mean", lambda: (ints,), C),
        ("median", lambda: (f,), C), ("median", lambda: (g[:149],), C), ("median", lambda: (ints,), PY),
        ("search", lambda: (ordered, 0.1), C), ("search", lambda: (ordered, 99.0), C),
        ("search_again", lambda: (ordered, -0.3, 0, 500), C),
        ("last", lambda: (f,), C), ("is_sorted", lambda: (ordered,), C), ("is_sorted", lambda: (f,), C),
        ("any_negative", lambda: (f,), C), ("any_negative", lambda: (np.abs(f),), C),
        ("entropy", lambda: (probs,), C), ("accuracy", lambda: (f, labels, 0.0), C),
        ("at", lambda: (f, 5), C), ("at", lambda: (f, -1), C), ("at", lambda: (f, 200), PY), ("at", lambda: (f, 1.5), PY),
        ("ratio", lambda: (np.array([1.0, 4.0]),), C), ("ratio", lambda: (np.array([1.0, 0.0]),), PY),
        ("ratio", lambda: (np.array([0.0, 0.0]),), PY), ("ratio", lambda: (np.array([7, 2]),), C),
        ("ratio", lambda: (np.array([7, 0]),), PY),
        ("product", lambda: (np.array([3, 5, 7]),), C), ("product", lambda: (np.full(40, 7),), PY),
        ("product", lambda: (np.array([1.5, 2.0]),), PY),
        ("root_of_first", lambda: (np.array([2.0]),), C), ("root_of_first", lambda: (np.array([-2.0]),), PY),
        ("root_of_first", lambda: (np.array([9]),), C),
        ("halves", lambda: (np.array([-7]),), C), ("halves", lambda: (np.array([-7.5]),), C),
        ("scale", lambda: (f.copy(), 1.5), C), ("scale", lambda: (ints.copy(), 3), C), ("scale", lambda: (f.copy()[::2], 2.0), C),
        ("scale", lambda: (ints.copy(), 1.5), PY), ("scale", lambda: (readonly(f), 2.0), PY),
        ("clip", lambda: (f.copy(), -0.5, 0.5), C),
        ("cumsum", lambda: (f,), C), ("cumsum", lambda: (ints,), C),
        ("histogram", lambda: (np.abs(ints), 7), C), ("histogram", lambda: (np.abs(ints), 0), PY),
        ("smoothed", lambda: (f, 0.3), C), ("smoothed", lambda: (ints, 0.3), PY),
        ("reversed_copy", lambda: (f,), C), ("reversed_copy", lambda: (ints,), C),
        ("copy_into", lambda: (np.zeros(200), f), C), ("copy_into", lambda: overlapping(), PY),
        ("ones", lambda: (5,), C), ("ones", lambda: (0,), PY), ("ones", lambda: (-1,), PY),
        ("counts_as_float", lambda: (np.abs(ints),), C),
        ("normalise", lambda: (f.copy(),), C), ("ramp_total", lambda: (50,), C),
        ("colsum", lambda: (grid,), C), ("colsum", lambda: (np.asfortranarray(grid),), C), ("colsum", lambda: (grid[::2, ::-1],), C),
        ("colsum", lambda: (small,), C), ("colsum", lambda: (f,), PY),
        ("trace", lambda: (grid,), C), ("row_norms", lambda: (grid,), C),
        ("centre_rows", lambda: (grid.copy(),), C), ("centre_rows", lambda: (grid.copy().T,), C),
        ("outer", lambda: (f[:20], g[:30]), C), ("matmul", lambda: (grid, grid.T.copy()), C),
        ("nearest", lambda: (grid, grid[:4]), C),
        ("confusion", lambda: (labels, labels[::-1].copy(), 2), C), ("confusion", lambda: (labels, labels, 1), PY),
        ("doubled", lambda: (grid,), C), ("doubled", lambda: (small,), C),
        ("cells", lambda: (grid,), C), ("cells", lambda: (f,), C),
        ("sliced", lambda: (f,), PY), ("whole", lambda: (f,), PY), ("numpy_sum", lambda: (f,), PY),
        ("method_mean", lambda: (f,), PY), ("exp_total", lambda: (f,), PY),
        ("maybe", lambda: (f, 0.0), PY), ("maybe", lambda: (f, 99.0), PY), ("over_limit", lambda: (f,), C),
        ("invert", lambda: (np.array([2.0, 4.0, 0.5]),), C), ("invert", lambda: (np.array([2.0, 0.0, 0.5]),), PY),
        ("fill_past_end", lambda: (f.copy(),), PY),
        ("positive_first", lambda: (f,), C), ("positive_first", lambda: (ints,), C),
        ("power_sum", lambda: (f,), C), ("power_sum", lambda: (ints,), C),
        ("roots", lambda: (np.abs(f),), C), ("roots", lambda: (f,), PY),
        ("rounded_total", lambda: (f * 10,), C), ("rounded_total", lambda: (np.array([0.5, 1.5, 2.5, -0.5]),), C),
        ("rounded_total", lambda: (np.array([1.0, np.nan]),), PY),
        ("centre_all", lambda: (grid.copy(),), C), ("centre_one", lambda: (f.copy(),), C),
        ("as_list", lambda: (f,), PY), ("through_alias", lambda: (f,), PY), ("renamed", lambda: (f,), PY),
        ("sorted_first", lambda: (f,), C), ("sorted_first", lambda: (nans,), PY),
        ("median", lambda: (nans,), PY),
        ("count_between", lambda: (f, -0.5, 0.5), C), ("count_between", lambda: (ints, -5, 5), C),
        ("count_between", lambda: (ints, -5.5, 5), C), ("count_between", lambda: (ints, 2 ** 70, 5), PY),
        ("count_between", lambda: (f, "a", 5), PY),
        ("steps", lambda: (f, 0, 200, 3), C), ("steps", lambda: (f, 199, -1, -2), C), ("steps", lambda: (f, 5, 5, 1), C),
        ("steps", lambda: (f, 0, 10, 0), PY), ("steps", lambda: (f, 0, 400, 7), PY),
        ("running_max", lambda: (f,), C), ("running_max", lambda: (ints,), PY),
        ("edit_distance", lambda: (np.abs(ints[:60]), np.abs(ints[40:110])), C),
        ("iou", lambda: (boxes, 0, 1), C), ("suppress", lambda: (boxes, order, 0.3), C),
        ("copy_into", lambda: same_twice(), PY),
        ("colsum", lambda: (grid[:1],), C), ("colsum", lambda: (grid[:, :1],), C),
        ("total", lambda: (np.array([np.inf, -np.inf, 1e308, 1e308]),), C),
        ("total", lambda: (np.array([2 ** 62, 2 ** 62]),), PY), ("total", lambda: (np.array([-0.0]),), C),
        ("mean", lambda: (np.array([2 ** 62, 2 ** 62, 2 ** 62]),), PY),
        ("dot", lambda: (f, f[:10]), C), ("largest", lambda: (np.array([-0.0, 0.0]),), C),
        ("primes_below", lambda: (200,), C), ("describe", lambda: (6,), C), ("rounded_mean", lambda: ([1.25, 2.5, 3.125], 2), C),
        ("fib", lambda: (15,), C), ("half", lambda: (3.0,), C), ("half", lambda: (3,), C), ("half", lambda: (np.float64(3.0),), PY),
        ("primes_below", lambda: (2.5,), PY), ("fib", lambda: (True,), PY),
        ("relu_first", lambda: (f,), C), ("relu_first", lambda: (-f,), C), ("relu_first", lambda: (ints + 100,), "any"),
        ("relu_first", lambda: (ints - 100,), "any"),
        ("pick", lambda: (f, 1), "any"), ("pick", lambda: (f, 0), "any"), ("pick", lambda: (ints, 1), "any"), ("pick", lambda: (ints, 0), "any"),
        ("or_one", lambda: (f,), "any"), ("or_one", lambda: (np.zeros(3),), "any"), ("or_one", lambda: (ints * 0,), "any"),
        ("carry", lambda: (f.copy(),), C), ("big_ratio", lambda: (np.array([2 ** 62 + 1, 3]),), "any"),
        ("big_ratio", lambda: (np.array([2 ** 62 + 1, 2 ** 61 + 3]),), "any"),
        ("clipped_sum", lambda: (f, -0.5, 0.5), C), ("clipped_sum", lambda: (ints, -5, 5), "any"), ("clipped_sum", lambda: (ints, -5.5, 5.5), "any"),
        ("clipped_sum", lambda: (f, -1, 1), "any"),
        ("mixed_total", lambda: (ints, ints), C), ("mixed_total", lambda: (ints, f), "any"), ("mixed_total", lambda: (f, ints), "any"),
        ("floor_all", lambda: (f,), "any"), ("floor_all", lambda: (ints,), C),
        ("truthy", lambda: (f,), C), ("truthy", lambda: (ints,), C), ("truthy", lambda: (np.array([0.0, -0.0, np.nan, 1.0]),), C),
        ("negate", lambda: (f,), C), ("negate", lambda: (ints,), C), ("negate", lambda: (np.array([0.0, -0.0]),), C),
        ("best_by_max", lambda: (f, 0.0), C), ("best_by_max", lambda: (f, 99.0), C), ("best_by_max", lambda: (ints, 1000), C),
        ("best_by_max", lambda: (ints, -1000), C), ("best_by_max", lambda: (np.array([np.nan, 1.0]), 0.5), C),
        ("lowest_or", lambda: (f, 0.0), C), ("lowest_or", lambda: (f, -99.0), C), ("lowest_or", lambda: (np.array([1.0, 1.0]), 1.0), C),
        ("first_true", lambda: (np.array([0.0, 0.0, 2.5]), 0.0), C), ("first_true", lambda: (np.array([0.0, 0.0]), 0.0), C),
        ("first_true", lambda: (f, 7.0), C),
        ("chosen", lambda: (f, 0), C), ("chosen", lambda: (-np.abs(f), 5), C), ("chosen", lambda: (np.abs(f), 5), C),
        # float32, int32, uint8: "any" where either may answer, as long as the answer is NumPy's
        ("total", lambda: (f32,), C), ("total", lambda: (i32,), C), ("total", lambda: (u8,), ANY),
        ("count_above", lambda: (f32, 0.25), C), ("count_above", lambda: (tenths, 0.1), C), ("count_above", lambda: (tenths, 0.2), C),
        ("count_above", lambda: (i32, 3), C), ("count_above", lambda: (u8, 3), C), ("count_above", lambda: (u8, 300), C),
        ("count_between", lambda: (tenths, 0.1, 0.3), C), ("at", lambda: (f32, 3), C),
        ("dtw", lambda: (f32, g32), C), ("dtw", lambda: (f32, g), ANY), ("dot", lambda: (f32, f32), C), ("dot", lambda: (f32, f), C),
        ("dot", lambda: (f32, i32[:200]), C), ("dot", lambda: (i32, i32), C), ("dot", lambda: (u8, u8), ANY),
        ("largest", lambda: (f32,), C), ("argmax", lambda: (f32,), C), ("spread", lambda: (f32,), C), ("mean", lambda: (f32,), C),
        ("mean", lambda: (i32,), C), ("mean", lambda: (u8,), ANY), ("median", lambda: (f32,), C), ("norm", lambda: (f32,), C),
        ("entropy", lambda: (probs.astype(np.float32),), C), ("accuracy", lambda: (f32, labels, 0.0), C),
        ("accuracy", lambda: (f32, labels, 0.1), C), ("is_sorted", lambda: (f32,), C), ("search", lambda: (ordered.astype(np.float32), 0.1), C),
        ("scale", lambda: (f32.copy(), 1.5), C), ("scale", lambda: (f32.copy(), 0.1), C), ("scale", lambda: (i32.copy(), 3), C),
        ("scale", lambda: (u8.copy(), 2), ANY), ("scale", lambda: (u8.copy(), 1), C), ("clip", lambda: (f32.copy(), -0.5, 0.5), C),
        ("clip", lambda: (f32.copy(), -0.1, 0.1), C), ("cumsum", lambda: (f32,), C), ("histogram", lambda: (u8, 7), C),
        ("histogram", lambda: (i32 * i32, 7), C), ("smoothed", lambda: (f32, 0.3), C), ("reversed_copy", lambda: (f32,), C),
        ("reversed_copy", lambda: (u8,), C), ("copy_into", lambda: (np.zeros(200, np.float32), f32), C),
        ("normalise", lambda: (f32.copy(),), ANY), ("colsum", lambda: (grid32,), C), ("row_norms", lambda: (grid32,), C),
        ("centre_rows", lambda: (grid32.copy(),), C), ("outer", lambda: (f32[:20], g32[:30]), C), ("matmul", lambda: (grid32, grid32.T.copy()), C),
        ("nearest", lambda: (grid32, grid32[:4].copy()), C), ("doubled", lambda: (grid32,), C), ("doubled", lambda: (image,), ANY),
        ("invert", lambda: (np.array([2.0, 4.0, 0.3], np.float32),), C), ("power_sum", lambda: (f32,), ANY), ("roots", lambda: (np.abs(f32),), ANY),
        ("rounded_total", lambda: (f32 * 10,), C), ("best_above", lambda: (f32, 0.0), C), ("best_above", lambda: (f32, 0.1), ANY),
        ("best_by_max", lambda: (f32, 0.0), ANY), ("positive_first", lambda: (f32,), C), ("edit_distance", lambda: (np.abs(i32[:60]), np.abs(i32[40:110])), C),
        ("suppress", lambda: (boxes.astype(np.float32), order, 0.3), ANY), ("halves", lambda: (np.array([-7], np.int32),), C),
        ("product", lambda: (np.array([3, 5, 7], np.int32),), C), ("product", lambda: (np.full(40, 7, np.int32),), PY),
        ("ratio", lambda: (np.array([7, 2], np.int32),), C), ("ratio", lambda: (np.array([1.0, 3.0], np.float32),), C),
        ("ratio", lambda: (np.array([1.0, 0.0], np.float32),), PY), ("mixed_total", lambda: (i32, i32), C), ("mixed_total", lambda: (i32, ints), C),
        ("truthy", lambda: (u8,), C), ("negate", lambda: (f32,), C), ("negate", lambda: (u8,), ANY), ("floor_all", lambda: (f32,), ANY),
        ("relu_first", lambda: (f32,), C), ("pick", lambda: (f32, 1), ANY), ("or_one", lambda: (f32,), ANY), ("carry", lambda: (f32.copy(),), C),
        ("wrap_add", lambda: (np.array([2 ** 30, 2 ** 30, 2 ** 30], np.int32),), PY), ("wrap_add", lambda: (np.array([200, 100], np.uint8),), PY),
        ("wrap_add", lambda: (np.array([100, 100], np.uint8),), C), ("wrap_add", lambda: (np.array([16777216.0, 1.0, 1.0], np.float32),), C),
        ("brightness", lambda: (image,), C), ("threshold", lambda: (image.copy(), 99), C), ("threshold", lambda: (image.copy(), 300), C),
        ("saturating_add", lambda: (u8.copy(), 100), C), ("saturating_add", lambda: (u8.copy(), -300), PY),
        ("softmax", lambda: (f32,), C), ("softmax", lambda: (f,), C), ("running_mean", lambda: (f32,), C), ("running_mean", lambda: (f,), C),
        ("tenth_steps", lambda: (f32,), ANY), ("tenth_steps", lambda: (f,), C), ("weighted", lambda: (f32, 0.1), C), ("weighted", lambda: (f32, 3), C),
        ("weighted", lambda: (i32, 0.5), C), ("weighted", lambda: (u8, 2), ANY),
        ("viterbi", lambda: (grid32, rng32), C), ("viterbi", lambda: (grid, rng64), ANY),
        ("total", lambda: (f.astype(np.float16),), PY), ("total", lambda: (ints.astype(np.int16),), PY),
        ("corner", lambda: (grid, 0, 0), C), ("corner", lambda: (grid, 11, 8), C), ("corner", lambda: (grid, -1, -1), C),
        ("corner", lambda: (grid, -12, -9), C), ("corner", lambda: (grid, 12, 0), PY), ("corner", lambda: (grid, 0, 9), PY),
        ("corner", lambda: (grid, -13, 0), PY), ("corner", lambda: (grid, 0, -10), PY), ("corner", lambda: (grid32, 3, -2), C),
        ("corner_rows", lambda: (grid, 2, 3), C), ("corner_rows", lambda: (grid, -1, -9), C), ("corner_rows", lambda: (grid, 2, 9), PY),
        ("corner_rows", lambda: (grid, 12, 0), PY), ("put_corner", lambda: (grid.copy(), 1, 2, 5.0), C),
        ("put_corner", lambda: (grid.copy(), -1, -1, 5.0), C), ("put_corner", lambda: (grid.copy(), 1, 9, 5.0), PY),
        ("put_corner", lambda: (small.copy(), 1, 2, 5), C),
        ("best_above", lambda: (f, 0.0), C), ("best_above", lambda: (f, 99.0), C), ("best_above", lambda: (ints, 1000), C),
        ("best_above", lambda: (ints, 0), C),
        ("swapped", lambda: (f, 0), C), ("swapped", lambda: (f, 1), C), ("swapped", lambda: (f, 2), C),
        ("gap", lambda: (f, 0), C), ("gap", lambda: (f, 1), C), ("gap", lambda: (f, 2), C), ("gap", lambda: (f, 3), C),
    ]


def readonly(a):
    out = a.copy()
    out.flags.writeable = False
    return out


def same_twice():
    one = np.arange(6.0)
    return one, one


def overlapping():
    base = np.arange(10.0)
    return base[1:], base[:-1]      # writing into the first changes what is read from the second


def main():
    plain, fast = load("shapes_plain"), load("shapes_fast")
    with open(os.path.join(HERE, "shapes.py")) as f:
        source = f.read()
    folder = tempfile.mkdtemp(prefix="party-arrays-")
    quiet = open(os.devnull, "w")
    keep, sys.stderr = sys.stderr, quiet        # one line per compiled function is not what this run is about
    try:
        arrays.install(fast, source, os.path.join(HERE, "shapes.py"), "shapes.py", folder, every=True)
    finally:
        sys.stderr = keep
    warnings.simplefilter("ignore")
    passed, failed = 0, 0
    for name, make, expected in cases():
        results = []
        for module in (plain, fast):
            args = make()
            fn = getattr(module, name)
            before = list(getattr(fn, "__party_calls__", [0, 0]))
            sys.stderr = quiet
            try:
                with np.errstate(all="ignore"):
                    value = ("value", fn(*args))
            except Exception as e:
                value = ("raised", type(e).__name__)
            finally:
                sys.stderr = keep
            after = getattr(fn, "__party_calls__", [0, 0])
            results.append((value, args, "compiled" if after[0] > before[0] else "python"))
        (a, a_args, _), (b, b_args, ran) = results
        problems = []
        if a[0] != b[0] or (a[0] == "raised" and a[1] != b[1]):
            problems.append(f"Python {a[0]} {show(a[1]) if a[0] == 'value' else a[1]}, Party {b[0]} {show(b[1]) if b[0] == 'value' else b[1]}")
        elif a[0] == "value" and not same(a[1], b[1]):
            problems.append(f"Python gave {show(a[1])}, Party {show(b[1])}")
        for i, (x, y) in enumerate(zip(a_args, b_args)):
            if isinstance(x, np.ndarray) and not same(np.asarray(x), np.asarray(y)):
                problems.append(f"argument {i} was left in another state")
        if ran != expected and expected != "any":     # "any": either is right, as long as the answer is the same
            problems.append(f"answered by {ran}, expected {expected}")
        what = ", ".join(show(v) if not isinstance(v, np.ndarray) else f"{v.dtype}{list(v.shape)}" for v in make())
        if problems:
            failed += 1
            print(f"FAIL {name}({what}): " + "; ".join(problems))
        else:
            passed += 1
            print(f"ok   {name}({what}): {ran}")
    # Few numbers a call: as boost.py sets it up, the first calls are timed both ways and the faster is kept.
    timed = load("shapes_timed")
    sys.stderr = quiet
    try:
        arrays.install(timed, source, os.path.join(HERE, "shapes.py"), "shapes.py", folder)
        for name, make in (("total", lambda: (np.arange(4.0),)), ("dtw", lambda: (np.arange(100.0), np.arange(100.0)[::-1].copy())),
                           ("scale", lambda: (np.arange(8.0), 1.5)), ("steps", lambda: (np.arange(8000.0), 0, 40, 1))):
            fn = getattr(timed, name)
            answers = []
            for _ in range(12):
                args = make()
                answers.append((fn(*args), [a.tolist() for a in args if isinstance(a, np.ndarray)]))
            args = make()
            wanted = (getattr(plain, name)(*args), [a.tolist() for a in args if isinstance(a, np.ndarray)])
            kept = list(fn.__party_trials__.values())
            if all(same(a[0], wanted[0]) and a[1] == wanted[1] for a in answers) and len(kept) == 1 and type(kept[0]) is bool:
                passed += 1
                print(f"ok   {name}, 12 calls, timed both ways, kept {'the compiled code' if kept[0] else 'Python'}")
            else:
                failed += 1
                print(f"FAIL {name}, 12 calls: {kept}")
    finally:
        sys.stderr = keep
    print(f"{passed} of {passed + failed} cases the same as Python")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
