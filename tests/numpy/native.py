"""The native front of party.numpy (party/numpy/_front.py and _front.s) against NumPy itself.

    python tests/numpy/native.py        (a Python that has NumPy)

Random arrays of 43 sizes, from none to 100,003 numbers (so every loop's whole turns, its odd
ends and the several-core path are all walked), and tables of 12 shapes. Arithmetic,
comparisons, sums, slices, masks, sorting and matrix products must give NumPy's answer to
the last bit; exp must agree to rounding. NumPy's own warnings about dividing by zero are
expected: both divide the same numbers."""
import os, sys, random, struct, warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.simplefilter("ignore")
try:
    import numpy as real
except ImportError:
    sys.exit("tests/numpy/native.py needs NumPy: run it with a Python that has it")
import party.numpy as mine

rng = random.Random(7)
bad = checks = 0

def bits(values):
    return [struct.pack("<d", float(v)) for v in values]

def same(what, r, p, close=False):
    global bad, checks
    checks += 1
    r = real.asarray(r)
    plist = p.tolist() if hasattr(p, "tolist") else p
    pr = real.asarray(plist, dtype=r.dtype) if r.dtype != bool else real.asarray(plist, dtype=bool)
    shape = tuple(p.shape) if hasattr(p, "shape") else pr.shape
    ok = shape == r.shape and (real.allclose(pr, r, rtol=1e-14, atol=0, equal_nan=True) if close else
                                  bits(pr.ravel()) == bits(r.ravel()) or all(a == b or (a != a and b != b) for a, b in zip(pr.ravel().tolist(), r.ravel().tolist())))
    if not ok:
        bad += 1
        if bad < 12:
            print("DIFFERENT:", what, "\n  NumPy", r.ravel()[:6], "\n  party", pr.ravel()[:6])

def exact(what, r, p):      # the same bit pattern, not just an equal value
    global bad, checks
    checks += 1
    if struct.pack("<d", float(r)) != struct.pack("<d", float(p)):
        bad += 1
        if bad < 12:
            print("DIFFERENT:", what, repr(float(r)), repr(float(p)))

sizes = [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 48, 49, 63, 64, 65, 100, 127, 128, 129, 135, 136, 200, 255, 256, 257, 263, 264, 271, 272, 500, 511, 512, 513,
         1000, 1024, 2047, 2048, 2049, 4097, 10000, 65537, 100003]
for n in sizes:
    for trial in range(3):
        scale = 10.0 ** rng.randint(-3, 6)
        data = [rng.uniform(-1, 1) * scale for _ in range(n)]
        other = [rng.uniform(-1, 1) * scale for _ in range(n)]
        if trial == 2 and n:
            data = [float(int(x)) % 7 for x in data]         # many equal numbers
        ra, rb = real.array(data, dtype=real.float64), real.array(other, dtype=real.float64)
        pa, pb = mine.array(data, dtype=mine.float64), mine.array(other, dtype=mine.float64)
        exact(f"sum {n}", ra.sum(), pa.sum())
        if n:
            exact(f"mean {n}", ra.mean(), pa.mean())
        for name, f in (("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b), ("/", lambda a, b: a / b),
                        ("*2.5+1", lambda a, b: a * 2.5 + 1), ("1-a", lambda a, b: 1 - a), ("2/a", lambda a, b: 2 / a), ("a/3", lambda a, b: a / 3),
                        ("a-b*a+b", lambda a, b: a - b * a + b), ("(a+b)*(a-b)", lambda a, b: (a + b) * (a - b)), ("-a", lambda a, b: -a), ("abs", lambda a, b: abs(a)),
                        ("<", lambda a, b: a < b), ("<=", lambda a, b: a <= b), (">", lambda a, b: a > b), (">=", lambda a, b: a >= b), ("==", lambda a, b: a == b),
                        ("!=", lambda a, b: a != b), ("<0.1", lambda a, b: a < 0.1), (">=0", lambda a, b: a >= 0), ("==0", lambda a, b: a == 0), ("0.5>a", lambda a, b: 0.5 > a),
                        ("a[a>b]", lambda a, b: a[a > b]), ("a[a>big]", lambda a, b: a[a > 0.9 * scale]), ("a[a<big]", lambda a, b: a[a < 0.9 * scale]),
                        ("a[1:-1]-a[:-2]", lambda a, b: a[1:-1] - a[:-2]), ("a[::2]+b[::2]", lambda a, b: a[::2] + b[::2]), ("a[::-1]", lambda a, b: a[::-1] * 1.0),
                        ("a[3:]", lambda a, b: a[3:] + 0.0), ("a[-5:-1]", lambda a, b: a[-5:-1] * 2)):
            same(f"{name} {n}", f(ra, rb), f(pa, pb))
        same(f"sqrt {n}", real.sqrt(real.abs(ra)), mine.sqrt(abs(pa)))
        same(f"exp {n}", real.exp(ra / scale), mine.exp(pa / scale), close=True)
        same(f"sort {n}", real.sort(ra), mine.sort(pa))
        same(f"sort reversed view {n}", real.sort(ra[::-1]), mine.sort(pa[::-1]))
        same(f"sort sorted {n}", real.sort(real.sort(ra)), mine.sort(mine.sort(pa)))
        if n > 4:
            spiced = data[:]
            for k in range(rng.randint(1, 4)):
                spiced[rng.randrange(n)] = rng.choice([float("nan"), float("inf"), float("-inf"), -0.0, 0.0, -float("nan")])
            same(f"sort with NaN and inf {n}", real.sort(real.array(spiced)), mine.sort(mine.array(spiced)))
            ra2, pa2 = real.array(data), mine.array(data)
            ra2 += rb; pa2 += pb; ra2 *= 1.5; pa2 *= 1.5; ra2 -= 2; pa2 -= 2; ra2 /= rb; pa2 /= pb
            same(f"in place {n}", ra2, pa2)
            ra2[1:] += ra2[:-1]; pa2[1:] += pa2[:-1]
            same(f"in place over itself {n}", ra2, pa2)
for rows, cols in [(1, 1), (2, 3), (3, 2), (4, 4), (5, 7), (8, 8), (9, 130), (31, 31), (64, 3), (100, 37), (129, 200), (316, 316)]:
    data = [[rng.uniform(-100, 100) for _ in range(cols)] for _ in range(rows)]
    rm, pm = real.array(data), mine.array(data)
    for axis in (0, 1, -1, -2):
        same(f"sum axis {axis} {rows}x{cols}", rm.sum(axis=axis), pm.sum(axis=axis))
        same(f"sum({axis}) {rows}x{cols}", rm.sum(axis), pm.sum(axis))
    exact(f"sum table {rows}x{cols}", rm.sum(), pm.sum())
    same(f"m @ m.T {rows}x{cols}", rm @ rm.T, pm @ pm.T)
    same(f"m.T @ m {rows}x{cols}", rm.T @ rm, pm.T @ pm)
    same(f"m.T {rows}x{cols}", rm.T * 1.0, pm.T * 1.0)
    other = [[rng.uniform(-1, 1) for _ in range(rows)] for _ in range(cols)]
    ro, po = real.array(other), mine.array(other)
    same(f"m @ o {rows}x{cols}", rm @ ro, pm @ po)
    same(f"o.T @ m.T", ro.T @ rm.T, po.T @ pm.T, close=True)
    same(f"m @ m.T.copy()", rm @ rm.T.copy(), pm @ pm.T.copy())
    same(f"rows {rows}x{cols}", rm[rows // 2] + rm[-1], pm[rows // 2] + pm[-1])
    same(f"m > 0", rm > 0, pm > 0)
    same(f"m[m > 0]", rm[rm > 0], pm[pm > 0])
    same(f"sort rows", real.sort(rm), mine.sort(pm))
    same(f"m[1:] {rows}x{cols}", rm[1:] * 2, pm[1:] * 2)
ints_r, ints_p = real.arange(1000), mine.arange(1000)
for name, f in (("i+i", lambda a: a + a), ("i*3", lambda a: a * 3), ("i/2", lambda a: a / 2), ("i-0.5", lambda a: a - 0.5), ("i*i", lambda a: a * a), ("i/i", lambda a: a[1:] / a[1:]),
                ("-i", lambda a: -a), ("i>5", lambda a: a > 5), ("i[i>500]", lambda a: a[a > 500]), ("sort i", lambda a: a[::-1].copy()), ("i[5]", lambda a: a[5] + a[-1])):
    same(name, f(ints_r), f(ints_p))
exact("int sum", ints_r.sum(), ints_p.sum()); exact("int mean", ints_r.mean(), ints_p.mean())
checks += 2
if type(ints_p.sum()) is not mine.int64 or type((ints_p > 3).sum()) is not mine.int64 or type(ints_p.mean()) is not mine.float64:
    bad += 1; print("DIFFERENT: types of sums")
print(f"{checks - bad} of {checks} the same as NumPy" if bad else f"all {checks} the same as NumPy")
sys.exit(1 if bad else 0)
