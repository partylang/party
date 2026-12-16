"""party.numpy against NumPy, operation by operation.

    python tests/numpy/measure.py [--json]      (a Python that has NumPy)

Nine operations on arrays of 16, 1,000 and 100,000 numbers. Each is repeated for a quarter of a
second with each library and the time of one is printed; --json writes them to
tests/numpy/results.json as well."""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import numpy as real
import party.numpy as mine

def per(fn, seconds=0.25):
    """Microseconds for one call: the best of three quarter-seconds of calls."""
    best = None
    for _ in range(3):
        n, began = 0, time.perf_counter()
        while time.perf_counter() - began < seconds / 3:
            fn(); n += 1
        took = (time.perf_counter() - began) / n * 1e6
        best = took if best is None or took < best else best
    return best

rows = []
for size in (16, 1000, 100000):
    env = {}
    for name, np in (("real", real), ("mine", mine)):
        a = np.arange(size, dtype=np.float64) * 0.5 + 1.0
        b = np.arange(size, dtype=np.float64) * 0.25 + 2.0
        m = a[:(int(size ** 0.5)) ** 2].reshape(int(size ** 0.5), -1)
        env[name] = {
            "a + b": lambda a=a, b=b: a + b,
            "a * 2.5 + 1": lambda a=a: a * 2.5 + 1,
            "sqrt(a) * exp(-b / size)": lambda a=a, b=b, np=np, size=size: np.sqrt(a) * np.exp(b / -size),
            "a.sum()": lambda a=a: a.sum(),
            "a[a > mean]": lambda a=a: a[a > a.mean()],
            "a[1:-1] - a[:-2]": lambda a=a: a[1:-1] - a[:-2],
            "m @ m.T": lambda m=m: m @ m.T,
            "m.sum(axis=0)": lambda m=m: m.sum(axis=0),
            "sort(a[::-1])": lambda a=a, np=np: np.sort(a[::-1]),
        }
    for what in env["real"]:
        r, p = per(env["real"][what]), per(env["mine"][what])
        rows.append((size, what, r, p))
print(f"{'numbers':>8}  {'operation':26} {'NumPy':>10} {'party.numpy':>12}  NumPy/party")
for size, what, r, p in rows:
    print(f"{size:>8}  {what:26} {r:8.2f} µs {p:9.2f} µs  {r / p:6.2f}x")
if "--json" in sys.argv:
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump({"numpy": real.__version__, "python": sys.version.split()[0],
                   "rows": [{"numbers": size, "operation": what, "numpy_us": round(r, 3), "party_us": round(p, 3)} for size, what, r, p in rows]}, f, indent=1)
        f.write("\n")
