#!/usr/bin/env python3
"""Methods of ordinary classes, as Python runs them and as party.methods runs them.

    python tests/methods/run.py         with a Python that has NumPy

Every case makes two equal objects of a class of shapes.py, one from the
class as it is and one from the same class with Party in front of its
methods, and calls a method of each. Both must give the same value of the
same type and leave the two objects with the same attributes, of the same
types; or raise the same exception. Each case also says whether the compiled
code is expected to have answered, or Python.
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
    raise SystemExit("tests/methods/run.py needs NumPy: run it with a Python that has it")

from party import methods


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
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (float, np.floating)) and math.isnan(a):
        return math.isnan(b)
    return a == b


def cases():
    rng = np.random.default_rng(3)
    noise = rng.random(5000)
    C, PY = "compiled", "python"
    return [
        ("Counter", (), [("add_up", (50,), C), ("add_up", (7,), C), ("describe", (4,), C), ("toggle", (3,), C), ("add_up", (2.5,), PY)]),
        ("Swarm", (40, 11), [("run", (30,), C), ("move", (), C), ("run", (0,), C), ("height", (2.0,), C)]),
        ("Board", (12,), [("play", (5,), C), ("step", (), C), ("neighbours", (0, 0), C)]),
        ("Agent", (6,), [("learn", (noise, 40), C), ("value", (), C), ("remember", (), C), ("learn", (noise.astype(np.float32), 5), "any"),
                         ("best_move", (3,), C), ("learn", (noise[:3], 2), PY), ("learn", (noise, 20), C), ("remember", (), C), ("value", (), C)]),
        ("Meter", (), [("measure", (noise,), C), ("measure", (noise,), C), ("reset", (3,), C), ("measure", (noise[:10].copy(),), C),
                       ("mean", (), C), ("count_up", (noise, 0.5), C), ("count_up", (noise, 2.0), C), ("mean", (), C),
                       ("keep_largest", (np.arange(5),), C), ("keep_largest", (np.arange(5) - 9,), C), ("flags", (noise,), PY)]),
        ("Odd", (), [("new_attribute", (3,), PY), ("new_list", (3,), PY), ("uses_dict", (3,), PY), ("hands_self", (2,), PY),
                     ("gives_list", (2,), PY), ("fills_empty", (3,), PY), ("grows", (4,), C), ("breaks", (9,), PY), ("overflows", (5,), PY)]),
        ("Sub", (), [("add_up", (5,), PY)]),
        ("Wide", (300,), [("mix", (2.0, 3), C), ("mix", (0.5, -1), C)]),
        ("Table", (), [("through_a_name", (5,), C), ("through_a_loop", (), C), ("longer_rows", (4,), "any"), ("reads_only", (), "any"),
                       ("more_rows", (2,), "any"), ("through_a_loop", (), "any"), ("reads_only", (), "any")]),
    ]


def main():
    plain, fast = load("methods_plain"), load("methods_fast")
    path = os.path.join(HERE, "shapes.py")
    with open(path) as f:
        source = f.read()
    quiet = open(os.devnull, "w")
    keep, sys.stderr = sys.stderr, quiet
    try:
        fronted = methods.install(fast, source, path, "shapes.py", tempfile.mkdtemp(prefix="party-methods-"), every=True)
    finally:
        sys.stderr = keep
    warnings.simplefilter("ignore")
    passed = failed = 0
    for cls, made_with, calls in cases():
        sys.stderr = quiet
        try:
            a, b = getattr(plain, cls)(*made_with), getattr(fast, cls)(*made_with)
        finally:
            sys.stderr = keep
        for name, args, expected in calls:
            results = []
            for thing in (a, b):
                fn = getattr(type(thing), name, None)
                before = list(getattr(fn, "__party_calls__", [0, 0]))
                sys.stderr = quiet
                try:
                    with np.errstate(all="ignore"):
                        value = ("value", getattr(thing, name)(*[x.copy() if isinstance(x, np.ndarray) else x for x in args]))
                except Exception as e:
                    value = ("raised", type(e).__name__)
                finally:
                    sys.stderr = keep
                after = getattr(fn, "__party_calls__", [0, 0])
                results.append((value, "compiled" if after[0] > before[0] else "python"))
            (x, _), (y, ran) = results
            problems = []
            if x[0] != y[0] or (x[0] == "raised" and x[1] != y[1]):
                problems.append(f"Python {x}, Party {y}")
            elif x[0] == "value" and not same(x[1], y[1]):
                problems.append(f"Python gave {type(x[1]).__name__} {x[1]!r:.60}, Party {type(y[1]).__name__} {y[1]!r:.60}")
            if not same(vars(a), vars(b)):
                wrong = [k for k in set(vars(a)) | set(vars(b)) if k not in vars(a) or k not in vars(b) or not same(vars(a)[k], vars(b)[k])]
                problems.append(f"the objects differ in {', '.join(sorted(wrong))}")
            if ran != expected and expected != "any":
                problems.append(f"answered by {ran}, expected {expected}")
            shown = ", ".join(f"{type(v).__name__}" if isinstance(v, np.ndarray) else repr(v) for v in args)
            if problems:
                failed += 1
                print(f"FAIL {cls}.{name}({shown}): " + "; ".join(problems))
            else:
                passed += 1
                print(f"ok   {cls}.{name}({shown}): {ran}")
    print(f"{passed} of {passed + failed} calls the same as Python ({len(fronted)} methods with Party in front)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
