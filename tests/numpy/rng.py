#!/usr/bin/env python3
"""party.numpy's random numbers against NumPy's, bit for bit.

Every case draws from NumPy and from party/numpy/_rng.py with the same seed and
must give exactly the same thing: the same dtype and shape, floats compared by
their bytes, whole numbers by value, and the bit generator left in the same
state. Close is a failure. Each line of the report is one method: how many
cases were identical out of how many. Run it with a Python that has NumPy:

    path/to/python tests/numpy/rng.py

_rng.py is loaded straight from its file, so this does not need the rest of
party.numpy to import.
"""
import importlib.util
import math
import os
import sys
import warnings

import numpy as real

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location("party_numpy_rng", os.path.join(ROOT, "party", "numpy", "_rng.py"))
mine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mine)
mine._make = lambda flat, shape, name: real.array(flat, dtype=name).reshape(shape)

warnings.simplefilter("ignore")
NAN, INF = math.nan, math.inf
TALLY = {}          # method -> [identical, total]
SHOWN = {}          # method -> mismatches printed so far


def exact(x):
    """A value in a form where == means bit-for-bit the same."""
    if type(x).__name__ == "ndarray":       # NumPy's or the cup's
        words = x.tobytes()
        if x.dtype.name == "float64":           # what is no number is no number, whatever its sign
            words = real.frombuffer(words, float)
            words = real.where(real.isnan(words), NAN, words).tobytes()
        return ("array", x.dtype.name, tuple(x.shape), words)
    if hasattr(x, "dtype") and hasattr(x, "item"):      # a scalar
        x = x.item()
    if isinstance(x, bool):
        return ("bool", x)
    if isinstance(x, int):
        return ("int", x)
    if isinstance(x, float):
        return ("float", x.hex())
    if isinstance(x, dict):
        return tuple((k, exact(v)) for k, v in sorted(x.items()))
    if isinstance(x, (tuple, list)):
        return tuple(exact(v) for v in x)
    return x


def tally(method, same, describe=None):
    """Count one case; say what differed for the first few that do."""
    count = TALLY.setdefault(method, [0, 0])
    count[0] += bool(same)
    count[1] += 1
    if not same and SHOWN.setdefault(method, 0) < 3:
        SHOWN[method] += 1
        print(f"  differs: {method}: {describe() if describe else ''}")
    return same


def differ(a, b):
    """A short account of how two results differ."""
    if isinstance(a, real.ndarray) and isinstance(b, real.ndarray) and a.shape == b.shape and a.dtype == b.dtype:
        where = [i for i, (u, v) in enumerate(zip(a.ravel().tolist(), b.ravel().tolist())) if exact(u) != exact(v)]
        first = where[0] if where else None
        return (f"{len(where)} of {a.size} values; first at {first}: "
                f"numpy {a.ravel()[first]!r} party {b.ravel()[first]!r}" if where else "same values, other state")
    return f"numpy {a!r} party {b!r}"


def plain(x):
    """A state with NumPy's arrays of words as the plain lists ours are kept in."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return x.tolist() if hasattr(x, "tolist") else x


def state(bit_generator):
    return exact(plain(bit_generator.state))


def legacy_state(rs):
    name, key, pos, has_gauss, gauss = rs.get_state()
    return exact((name, plain(key), pos, has_gauss, float(gauss)))


def run(method, theirs, ours, call, ours_call=None, state_of=None, reps=2):
    """The same calls on NumPy's object and ours: results and states must agree after each."""
    for rep in range(reps):
        try:
            a = call(theirs)
        except Exception as error:      # NumPy refuses: we must refuse with the same kind of error
            try:
                (ours_call or call)(ours)
                tally(method, False, lambda: f"numpy raised {error!r}, party did not")
            except Exception as ours_error:
                tally(method, type(ours_error) is type(error), lambda: f"numpy {error!r} party {ours_error!r}")
            return
        try:
            b = (ours_call or call)(ours)
        except Exception as error:
            tally(method, False, lambda: f"party raised {error!r}")
            return
        same = exact(a) == exact(b) and (state_of is None or state_of(theirs) == state_of(ours))
        if not tally(method, same, lambda: differ(a, b)):
            return


# ---------------------------------------------------------------------------
# seeds and sizes

ENTROPY = [real.random.SeedSequence().entropy, mine.SeedSequence().entropy]     # what seed=None drew, made explicit
SEEDS = [0, 1, 12345, 2 ** 32 - 1, 2 ** 64 + 5, 2 ** 200 + 987654321, [1, 2, 3], [2 ** 40, 7, 0], (9,)] + ENTROPY
LEGACY_SEEDS = [0, 1, 12345, 2 ** 32 - 1, [1, 2, 3], [2 ** 32 - 1, 5, 0, 9], list(range(700))]
SMALL = [None, 0, 1, 7, (3, 4)]
LARGE = [1000, (2, 3, 5)]


def generators():
    """(NumPy Generator, our Generator, sizes to try) for every seed; the big sizes for a few."""
    for i, seed in enumerate(SEEDS):
        yield real.random.default_rng(seed), mine.default_rng(seed), SMALL + (LARGE if i % 4 == 0 else [])


def legacies():
    """The same for RandomState, seeded the legacy way and from explicit entropy."""
    for i, seed in enumerate(LEGACY_SEEDS):
        yield real.random.RandomState(seed), mine.RandomState(seed), SMALL + (LARGE if i % 3 == 0 else [])
    for entropy in ENTROPY:
        yield (real.random.RandomState(real.random.MT19937(real.random.SeedSequence(entropy))),
               mine.RandomState(mine.MT19937(mine.SeedSequence(entropy))), SMALL)


def gen(method, call, ours_call=None):
    """One Generator method on every seed. `call` takes (generator, size)."""
    for theirs, ours, sizes in generators():
        for size in sizes:
            run("Generator." + method, theirs, ours, lambda g: call(g, size),
                ours_call and (lambda g: ours_call(g, size)), lambda g: state(g.bit_generator))


def leg(method, call, ours_call=None):
    """One RandomState method on every legacy seed."""
    for theirs, ours, sizes in legacies():
        for size in sizes:
            run("RandomState." + method, theirs, ours, lambda g: call(g, size),
                ours_call and (lambda g: ours_call(g, size)), legacy_state)


# ---------------------------------------------------------------------------
# SeedSequence and the bit generators

def seed_sequences():
    for seed in SEEDS + [[], True, ["0xdeadbeef", 3], 2 ** 32, 2 ** 128 - 1]:
        a, b = real.random.SeedSequence(seed), mine.SeedSequence(seed)
        for n in (1, 4, 5, 33):
            tally("SeedSequence.generate_state", exact(a.generate_state(n)) == exact(b.generate_state(n)))
            tally("SeedSequence.generate_state",
                  exact(a.generate_state(n, real.uint64)) == exact(b.generate_state(n, "uint64")))
        for ca, cb in zip(a.spawn(3), b.spawn(3)):
            tally("SeedSequence.spawn", exact(ca.generate_state(6)) == exact(cb.generate_state(6))
                  and ca.spawn_key == cb.spawn_key)
            for ga, gb in zip(ca.spawn(2), cb.spawn(2)):
                tally("SeedSequence.spawn", exact(ga.generate_state(6)) == exact(gb.generate_state(6)))
        tally("SeedSequence.spawn", exact(a.state) == exact(b.state))
        a = real.random.SeedSequence(seed, pool_size=8, spawn_key=(3, 4))
        b = mine.SeedSequence(seed, pool_size=8, spawn_key=(3, 4))
        tally("SeedSequence.generate_state", exact(a.generate_state(19)) == exact(b.generate_state(19)))
    for bad in (-1, [-1], 1.5, [1.5], "12", [[1, 2]]):
        run("SeedSequence errors", real.random.SeedSequence, mine.SeedSequence, lambda cls: cls(bad).entropy, reps=1)


def bit_generators():
    for name in ("PCG64", "MT19937", "PCG64DXSM", "Philox", "SFC64"):
        for seed in SEEDS:
            a, b = getattr(real.random, name)(seed), getattr(mine, name)(seed)
            tally(name + " seeding", state(a) == state(b))
            tally(name + " random_raw", exact(a.random_raw(700)) == exact(b.random_raw(700)) and state(a) == state(b))
            raw = a.ctypes            # NumPy's own next_uint64 / next_uint32 / next_double
            draws = (("next_uint64", raw.next_uint64), ("next_uint32", raw.next_uint32),
                     ("next_double", raw.next_double))
            mixed = [draws[i % 3] for i in range(60)] + [draws[(i * i) % 3] for i in range(60)] + [draws[1]] * 5
            same = {kind: True for kind, _ in draws}
            for kind, theirs in mixed:      # interleaved, so the kept 32-bit half is exercised
                same[kind] &= exact(theirs(raw.state)) == exact(getattr(b, kind)())
            for kind, _ in draws:
                tally(f"{name} {kind}", same[kind] and state(a) == state(b))
            for ca, cb in zip(a.spawn(2), b.spawn(2)):
                tally(name + " spawn", state(ca) == state(cb))
    for delta in (1, 12345, 2 ** 90 + 1):
        for name in ("PCG64", "PCG64DXSM"):
            a, b = getattr(real.random, name)(5).advance(delta), getattr(mine, name)(5).advance(delta)
            tally(name + " advance", state(a) == state(b) and exact(a.random_raw(5)) == exact(b.random_raw(5)))
    a = real.random.Philox(counter=2 ** 200 + 17, key=2 ** 100 + 3)
    b = mine.Philox(counter=2 ** 200 + 17, key=2 ** 100 + 3)
    tally("Philox seeding", exact(a.random_raw(9)) == exact(b.random_raw(9)) and state(a) == state(b))
    for name in ("PCG64", "PCG64DXSM", "Philox") + (("MT19937",) if mine.__name__ != "party_numpy_rng" else ()):
        for seed in SEEDS[:3]:
            a, b = getattr(real.random, name)(seed), getattr(mine, name)(seed)
            a.random_raw(7), b.random_raw(7)
            for jumps in (1, 3):
                tally(name + " jumped", state(a.jumped(jumps)) == state(b.jumped(jumps)))
    for seed in LEGACY_SEEDS:
        tally("MT19937 legacy seeding (np.random.seed)",
              legacy_state(real.random.RandomState(seed)) == legacy_state(mine.RandomState(seed)))
    for bad in (-1, 2 ** 32, [2 ** 32], [], [[1, 2]], 1.5):
        run("MT19937 legacy seeding (np.random.seed)", real.random.RandomState, mine.RandomState,
            lambda cls: cls(bad).get_state()[2], reps=1)


# ---------------------------------------------------------------------------
# Generator

INT_RANGES = ((0, 2), (0, 10), (0, 100), (-5, 101), (3, 4), (0, 255), (0, 256), (0, 2 ** 16), (0, 2 ** 31),
              (0, 2 ** 32 - 1), (0, 2 ** 32), (0, 2 ** 32 + 1), (0, 2 ** 33 + 7), (2 ** 40, 2 ** 62),
              (-2 ** 63, 0), (-2 ** 63, 2 ** 63), (0, 2 ** 64), (17, 2 ** 64 - 1))
P5 = [0.1, 0.2, 0.3, 0.25, 0.15]
GRID = [[[i * 100 + j * 10 + k for k in range(5)] for j in range(4)] for i in range(3)]
BINOMIALS = ((1, 0.5), (10, 0.3), (10, 0.9), (100, 0.01), (100, 0.5), (1000, 0.2), (1000, 0.97), (10 ** 6, 0.4),
             (10 ** 9, 1e-3), (10 ** 12, 0.5), (50, 0.0), (0, 0.4), (17, 1.0), (200, 0.2), (2 ** 40, 1e-9),
             (75, 0.41), (3000, 0.011))
# (seed, n, p) where the last test of the binomial's BTPE decides a draw, and decides it differently
# in the current algorithm and in the legacy one: for default_rng and for RandomState
BTPE_FORKS = ((1150347430, 10 ** 7, 1.1700840875353764e-05), (1912172575, 1000, 0.4614322261921412),
              (2830115738, 10 ** 4, 0.10027718223980009))
LEGACY_BTPE_FORKS = ((2703605818, 10 ** 4, 0.01303231199405444), (4116517083, 1000, 0.0623476061068056),
                     (3166484323, 10 ** 6, 0.00010910639243034), (3337874819, 10 ** 7, 0.9999702969717452))
SHAPES = (0.0, 1e-3, 0.3, 0.999, 1.0, 1.5, 4.0, 150.0)
BETAS = ((0.5, 0.5), (1.0, 1.0), (2.0, 3.0), (0.3, 5.0), (1e-3, 1e-3), (1e-4, 0.9), (40.0, 0.2))
LAMS = (0.0, 0.1, 1.0, 5.5, 9.99, 10.0, 15.0, 100.0, 1e4, 1e9, 1e15)


def shuffled(g):
    """shuffle() on a list, on rows and on a short list: NumPy's arrays against our lists."""
    array_like = isinstance(g, (real.random.Generator, real.random.RandomState))
    a, b, c = list(range(40)), [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], list(range(9))
    if array_like:
        a, b = real.array(a), real.array(b)
    for x in (a, b, c):
        g.shuffle(x)
    return real.concatenate([real.asarray(a).ravel(), real.asarray(b).ravel(), real.asarray(c)])


def generator_methods():
    gen("random", lambda g, size: g.random(size))
    gen("random (float32)", lambda g, size: g.random(size, dtype="float32"))
    for dtype in ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
        lowest, highest, _ = mine._INT_TYPES[dtype]
        for low, high in INT_RANGES + ((lowest, highest), (lowest, highest + 1)):
            if lowest <= low < high <= highest + 1:
                gen(f"integers ({dtype})", lambda g, size: g.integers(low, high, size, dtype=dtype))
                gen(f"integers ({dtype})", lambda g, size: g.integers(low, high - 1, size, dtype=dtype, endpoint=True))
    gen("integers (broadcast, errors)", lambda g, size: g.integers(10, size=size))
    gen("integers (broadcast, errors)", lambda g, size: g.integers([0, 5, 9], [[10], [2 ** 40]]))
    gen("integers (broadcast, errors)", lambda g, size: g.integers([0, 5, 10], [[100], [20]], dtype="int8"))
    gen("integers (broadcast, errors)", lambda g, size: g.integers(0, [[10], [20000]], dtype="uint16", size=(4, 2, 1)))
    gen("integers (broadcast, errors)", lambda g, size: g.integers([1, 0], [1, 1], dtype="bool", endpoint=True))
    gen("integers (broadcast, errors)", lambda g, size: g.integers(5, 5, size))
    gen("integers (broadcast, errors)", lambda g, size: g.integers(0, 300, size, dtype="uint8"))
    gen("integers (broadcast, errors)", lambda g, size: g.integers(-1, 3, size, dtype="uint32"))
    gen("standard_normal", lambda g, size: g.standard_normal(size))
    gen("standard_normal (float32)", lambda g, size: g.standard_normal(size, dtype="float32"))
    gen("normal", lambda g, size: g.normal(1.5, 2.25, size))
    gen("normal", lambda g, size: g.normal(-1e300, 1e-300, size))
    gen("normal", lambda g, size: g.normal([0.0, 1.0, 2.0], [[1.0], [3.0]]))
    gen("normal", lambda g, size: g.normal([0.0, 1.0, 2.0], 2.0, size=(4, 3)))
    gen("normal", lambda g, size: g.normal(0.0, -1.0, size))
    gen("uniform", lambda g, size: g.uniform(size=size))
    gen("uniform", lambda g, size: g.uniform(-3.1, 7.7, size))
    gen("uniform", lambda g, size: g.uniform(1e10, 1e10 + 1, size))
    gen("uniform", lambda g, size: g.uniform([0.0, 1.0, 2.0], [[3.0], [5.0]]))
    gen("standard_exponential", lambda g, size: g.standard_exponential(size))
    gen("standard_exponential (float32)", lambda g, size: g.standard_exponential(size, dtype="float32"))
    gen("standard_exponential (inv)", lambda g, size: g.standard_exponential(size, method="inv"))
    gen("standard_exponential (inv, float32)",
        lambda g, size: g.standard_exponential(size, dtype="float32", method="inv"))
    gen("exponential", lambda g, size: g.exponential(3.3, size))
    gen("exponential", lambda g, size: g.exponential([0.5, 2.0], size=(3, 2)))
    for a in (1, 5, 10, 1000, 20000, 2 ** 33):
        gen("choice", lambda g, size: g.choice(a, size))
        gen("choice (replace=False)", lambda g, size: g.choice(a, size, replace=False))
        gen("choice (replace=False)", lambda g, size: g.choice(a, size, replace=False, shuffle=False))
    for count in (300, 600, 1500, 19990):       # around where NumPy switches from Floyd's set to a tail shuffle
        gen("choice (replace=False)", lambda g, size: g.choice(20000, count, replace=False))
        gen("choice (replace=False)", lambda g, size: g.choice(20000, count, replace=False, shuffle=False))
    gen("choice (p)", lambda g, size: g.choice(5, size, p=P5))
    gen("choice (p)", lambda g, size: g.choice(5, size, p=[0.5, 0.5, 0.5, 0.5, 0.5]))
    for count in (None, 1, 3, 5, (2, 2)):
        gen("choice (p, replace=False)", lambda g, size: g.choice(5, count, replace=False, p=P5))
        gen("choice (p, replace=False)",
            lambda g, size: g.choice(5, count, replace=False, p=[0.9, 0.05, 0.02, 0.02, 0.01]))
    gen("choice (from a list)", lambda g, size: g.choice([1.5, 2.5, 3.5, 9.0], size))
    gen("choice (from a list)", lambda g, size: g.choice([[1, 2], [3, 4], [5, 6]], size))
    gen("choice (from a list)", lambda g, size: g.choice([[1, 2], [3, 4], [5, 6]], size, axis=1))
    gen("choice (from a list)", lambda g, size: g.choice([True, False, True], size, p=[0.2, 0.5, 0.3]))
    for n in (0, 1, 2, 10, 1000):
        gen("permutation", lambda g, size: g.permutation(n))
        gen("permutation", lambda g, size: g.permutation([i / 2 for i in range(n)]))
    gen("permutation", lambda g, size: g.permutation(GRID))
    gen("permutation", lambda g, size: g.permutation(GRID, axis=1))
    gen("permutation", lambda g, size: g.permutation(GRID, axis=-1))
    gen("shuffle", lambda g, size: shuffled(g))
    for axis in (None, 0, 1, 2, -1):
        gen("permuted", lambda g, size: g.permuted(GRID, axis=axis))
    gen("permuted", lambda g, size: g.permuted(list(range(50))))
    for n in (0, 1, 3, 4, 5, 17, 100):
        gen("bytes", lambda g, size: g.bytes(n))
    for shape in SHAPES:
        gen("standard_gamma", lambda g, size: g.standard_gamma(shape, size))
        gen("gamma", lambda g, size: g.gamma(shape, 2.5, size))
    gen("gamma", lambda g, size: g.gamma([0.5, 1.0, 2.0], [[1.0], [3.0]]))
    gen("gamma", lambda g, size: g.gamma(-1.0, 1.0, size))
    for a, b in BETAS + ((1e-200, 1e-200),):
        gen("beta", lambda g, size: g.beta(a, b, size))
    for df in (0.5, 1.0, 2.0, 7.5, 300.0):
        gen("chisquare", lambda g, size: g.chisquare(df, size))
        gen("standard_t", lambda g, size: g.standard_t(df, size))
    for n, p in BINOMIALS:
        gen("binomial", lambda g, size: g.binomial(n, p, size))
    gen("binomial", lambda g, size: g.binomial([10, 100, 1000], [[0.1], [0.7]]))
    gen("binomial", lambda g, size: g.binomial(10, 1.5, size))
    for seed, n, p in BTPE_FORKS:
        run("Generator.binomial", real.random.default_rng(seed), mine.default_rng(seed),
            lambda g: g.binomial(n, p, 400), state_of=lambda g: state(g.bit_generator))
    for lam in LAMS:
        gen("poisson", lambda g, size: g.poisson(lam, size))
    gen("poisson", lambda g, size: g.poisson([0.5, 5.0, 50.0], size=(4, 3)))
    for p in (1.0, 0.9, 0.5, 1 / 3, 0.33, 0.1, 1e-3, 1e-12):
        gen("geometric", lambda g, size: g.geometric(p, size))
    gen("laplace", lambda g, size: g.laplace(0.5, 2.0, size))
    gen("logistic", lambda g, size: g.logistic(-1.5, 0.75, size))
    gen("lognormal", lambda g, size: g.lognormal(0.25, 1.5, size))
    gen("rayleigh", lambda g, size: g.rayleigh(3.0, size))
    gen("standard_cauchy", lambda g, size: g.standard_cauchy(size))
    gen("triangular", lambda g, size: g.triangular(-1.0, 0.5, 4.0, size))
    gen("triangular", lambda g, size: g.triangular(0.0, 0.0, 1.0, size))
    for a in (0.3, 1.0, 5.0):
        gen("weibull", lambda g, size: g.weibull(a, size))
        gen("pareto", lambda g, size: g.pareto(a, size))
        gen("power", lambda g, size: g.power(a, size))
    for n, pvals in ((10, [0.2, 0.3, 0.5]), (1000, [0.1] * 10), (10 ** 6, [0.25, 0.25, 0.5]), (0, [0.5, 0.5]),
                     (20, [1.0, 0.0, 0.0]), (500, [0.999, 0.0005, 0.0005]), (7, [1 / 3, 1 / 3, 1 / 3])):
        gen("multinomial", lambda g, size: g.multinomial(n, pvals, size))
    for alpha in ([1.0, 2.0, 3.0], [0.5, 0.5], [0.01, 0.02, 0.05], [0.05, 0.0, 0.05, 0.0], [10.0, 0.2, 3.0, 1.0],
                  [1e-5, 1e-5, 1e-5]):
        gen("dirichlet", lambda g, size: g.dirichlet(alpha, size))
    for name in ("PCG64DXSM", "Philox", "SFC64", "MT19937"):     # the same code on the other bit generators
        for seed in SEEDS[:4]:
            theirs = real.random.Generator(getattr(real.random, name)(seed))
            ours = mine.Generator(getattr(mine, name)(seed))
            for call in (lambda g: g.random(7), lambda g: g.integers(0, 1000, 9), lambda g: g.standard_normal(50),
                         lambda g: g.integers(0, 200, 9, dtype="uint8"), lambda g: g.gamma(2.5, 1.0, 20),
                         lambda g: g.random(5, dtype="float32"), lambda g: g.permutation(20)):
                run(f"Generator on {name}", theirs, ours, call, state_of=lambda g: state(g.bit_generator), reps=1)


# ---------------------------------------------------------------------------
# RandomState and the module-level functions

def legacy_methods():
    leg("random_sample", lambda g, size: g.random_sample(size))
    leg("random", lambda g, size: g.random(size))
    leg("rand", lambda g, size: g.rand(*(mine._shape(size) or ())))
    leg("randn", lambda g, size: g.randn(*(mine._shape(size) or ())))
    for dtype in ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
        lowest, highest, _ = mine._INT_TYPES[dtype]
        for low, high in INT_RANGES + ((lowest, highest), (lowest, highest + 1)):
            if lowest <= low < high <= highest + 1:
                leg(f"randint ({dtype})", lambda g, size: g.randint(low, high, size, dtype=dtype))
    leg("randint", lambda g, size: g.randint(100, size=size))
    leg("randint", lambda g, size: g.randint(-7, 100, size))
    leg("randint", lambda g, size: g.randint([0, 5, 9], [[10], [2 ** 40]]))
    leg("randint", lambda g, size: g.randint(5, 5, size))
    if hasattr(real.random.RandomState, "random_integers"):
        leg("random_integers", lambda g, size: g.random_integers(6, size=size))
        leg("random_integers", lambda g, size: g.random_integers(-3, 10 ** 12, size))
    leg("uniform", lambda g, size: g.uniform(size=size))
    leg("uniform", lambda g, size: g.uniform(-3.1, 7.7, size))
    leg("uniform", lambda g, size: g.uniform(5.0, 1.0, size))
    leg("standard_normal", lambda g, size: g.standard_normal(size))
    leg("normal", lambda g, size: g.normal(1.5, 2.25, size))
    leg("normal", lambda g, size: g.normal([0.0, 1.0, 2.0], [[1.0], [3.0]]))
    leg("standard_exponential", lambda g, size: g.standard_exponential(size))
    leg("exponential", lambda g, size: g.exponential(3.3, size))
    for shape in SHAPES:
        leg("standard_gamma", lambda g, size: g.standard_gamma(shape, size))
        leg("gamma", lambda g, size: g.gamma(shape, 2.5, size))
    for a, b in BETAS:
        leg("beta", lambda g, size: g.beta(a, b, size))
    for n, p in BINOMIALS:
        leg("binomial", lambda g, size: g.binomial(n, p, size))
    for seed, n, p in LEGACY_BTPE_FORKS:
        run("RandomState.binomial", real.random.RandomState(seed), mine.RandomState(seed),
            lambda g: g.binomial(n, p, 400), state_of=legacy_state)
    for lam in LAMS[:-1]:
        leg("poisson", lambda g, size: g.poisson(lam, size))
    for a in (1, 5, 10, 1000, 2 ** 33):
        leg("choice", lambda g, size: g.choice(a, size))
    for a in (1, 5, 10, 1000):
        leg("choice (replace=False)", lambda g, size: g.choice(a, size, replace=False))
    leg("choice (p)", lambda g, size: g.choice(5, size, p=P5))
    for count in (None, 1, 3, 5, (2, 2)):
        leg("choice (p, replace=False)", lambda g, size: g.choice(5, count, replace=False, p=P5))
    leg("choice (from a list)", lambda g, size: g.choice([1.5, 2.5, 3.5, 9.0], size))
    for n in (0, 1, 2, 10, 1000):
        leg("permutation", lambda g, size: g.permutation(n))
        leg("permutation", lambda g, size: g.permutation([i / 2 for i in range(n)]))
    leg("permutation", lambda g, size: g.permutation(GRID))
    leg("shuffle", lambda g, size: shuffled(g))
    for n in (0, 1, 3, 4, 5, 17, 100):
        leg("bytes", lambda g, size: g.bytes(n))
    # the spare normal number must survive other draws, and travel with the state
    leg("normal's cached second value", lambda g, size: real.array(
        [g.normal(), g.random_sample(), g.standard_normal(), g.gamma(2.5), g.standard_normal(), g.randint(10),
         g.standard_normal(), g.beta(2.0, 3.0), g.randn()]))
    for theirs, ours, _ in legacies():
        theirs.standard_normal(3), ours.standard_normal(3)
        swapped_theirs, swapped_ours = real.random.RandomState(), mine.RandomState()
        swapped_theirs.set_state(ours.get_state())      # our state into NumPy, NumPy's into ours
        swapped_ours.set_state(theirs.get_state())
        tally("RandomState.get_state / set_state", legacy_state(theirs) == legacy_state(ours))
        tally("RandomState.get_state / set_state",
              exact(swapped_theirs.standard_normal(5)) == exact(ours.standard_normal(5)))
        tally("RandomState.get_state / set_state",
              exact(theirs.standard_normal(5)) == exact(swapped_ours.standard_normal(5)))
        other = mine.RandomState()
        other.set_state(ours.get_state(legacy=False))
        tally("RandomState.get_state / set_state", exact(other.random_sample(4)) == exact(ours.random_sample(4)))


def module_functions():
    """np.random.seed() and the functions on the one shared RandomState."""
    for seed in LEGACY_SEEDS[:5]:
        real.random.seed(seed)
        mine.seed(seed)
        calls = {
            "rand": lambda m: m.rand(2, 3), "randn": lambda m: m.randn(5), "random": lambda m: m.random(4),
            "random_sample": lambda m: m.random_sample(), "ranf": lambda m: m.ranf(2), "sample": lambda m: m.sample(2),
            "randint": lambda m: m.randint(0, 99, 6), "uniform": lambda m: m.uniform(1, 2, 3),
            "normal": lambda m: m.normal(1, 2, 3), "standard_normal": lambda m: m.standard_normal(3),
            "choice": lambda m: m.choice(9, 4), "permutation": lambda m: m.permutation(9),
            "exponential": lambda m: m.exponential(2.0, 3), "standard_exponential": lambda m: m.standard_exponential(3),
            "gamma": lambda m: m.gamma(2.0, 3.0, 3), "beta": lambda m: m.beta(2.0, 3.0, 3),
            "binomial": lambda m: m.binomial(20, 0.3, 3), "poisson": lambda m: m.poisson(4.0, 3),
            "bytes": lambda m: m.bytes(7),
        }
        if hasattr(real.random, "random_integers"):
            calls["random_integers"] = lambda m: m.random_integers(1, 6, 5)
        for name, call in calls.items():
            a, b = call(real.random), call(mine)
            tally("np.random." + name, exact(a) == exact(b), lambda: differ(a, b))
        a, b = list(range(10)), list(range(10))
        real.random.shuffle(a), mine.shuffle(b)
        tally("np.random.shuffle", a == b)
        kept = real.random.get_state()
        tally("np.random.get_state / set_state", legacy_state(real.random) == legacy_state(mine))
        a = real.random.normal(size=3)
        mine.set_state(kept)
        tally("np.random.get_state / set_state", exact(a) == exact(mine.normal(size=3)))
        tally("np.random.seed", legacy_state(real.random) == legacy_state(mine))


# ---------------------------------------------------------------------------
# the ziggurat tables, entry by entry
#
# A PCG64 state can be chosen so that its next two outputs are any two 64-bit
# words we like. That lets each table entry be put to the test directly: for
# every layer a draw that lands just inside k (returned at once), one just
# outside (which goes on to the wedge test), one whose value is a power of two
# (so the result is w itself), and wedge tests with the uniform set on both
# sides of the point where our tables say acceptance flips. NumPy and our code
# must return the same number and leave the generator in the same state.

def forced(first, second):
    """A PCG64 state dict whose next two 64-bit outputs are `first` and `second`."""
    m128, m64 = mine._M128, mine._M64

    def state_with(output, hi):
        rot = hi >> 58
        return hi << 64 | (hi ^ ((output << rot | output >> (64 - rot)) & m64))

    s1 = state_with(first, 0x9E3779B97F4A7C15)
    hi = 0x243F6A8885A308D3
    while not (state_with(second, hi) - s1 * mine._PCG_MULT) & 1:      # the increment has to be odd
        hi += 1
    inc = (state_with(second, hi) - s1 * mine._PCG_MULT) & m128
    s0 = ((s1 - inc) * pow(mine._PCG_MULT, -1, 1 << 128)) & m128
    return {"bit_generator": "PCG64", "state": {"state": s0, "inc": inc}, "has_uint32": 0, "uinteger": 0}


def probe(method, call, first, second=0x0123456789ABCDEF):
    theirs, ours = real.random.default_rng(0), mine.default_rng(0)
    theirs.bit_generator.state = ours.bit_generator.state = forced(first, second)
    run(method, theirs, ours, call, state_of=lambda g: state(g.bit_generator), reps=1)


def flip_point(accepts, top):
    """The smallest u in [0, top] that is not accepted (acceptance only ever falls as u grows)."""
    low, high = 0, top
    while low < high:
        mid = (low + high) // 2
        low, high = (mid + 1, high) if accepts(mid) else (low, mid)
    return low


def layer_probes(z, idx):
    """Every test of layer idx of the four ziggurats."""
    # normal, float64: output = value << 9 | sign << 8 | layer; the uniform is the next output >> 11
    k, w, f = z.nor
    values = [max(k[idx] - 1, 0), k[idx], 1 << 51 if k[idx] > 1 << 51 else 1 << 40, (1 << 52) - 1]
    for value in values:
        for sign in (0, 1):
            probe("ziggurat: normal float64 k, w (every layer)", lambda g: g.standard_normal(),
                  value << 9 | sign << 8 | idx)
    for value in ([k[idx], (k[idx] + (1 << 52)) // 2, (1 << 52) - 1] if idx else []):
        x = value * w[idx]
        flip = flip_point(
            lambda u: mine._fused(f[idx - 1] - f[idx], u / 2.0 ** 53, f[idx]) < math.exp(-0.5 * x * x), 1 << 53)
        for u in (flip - 1, flip):
            if 0 <= u < 1 << 53:
                probe("ziggurat: normal float64 f (every layer)", lambda g: g.standard_normal(),
                      value << 9 | idx, u << 11)
    # exponential, float64: output = value << 11 | layer << 3
    k, w, f = z.exp
    for value in (max(k[idx] - 1, 0), k[idx], 1 << 52 if k[idx] > 1 << 52 else 1 << 40, (1 << 53) - 1):
        probe("ziggurat: exponential float64 k, w (every layer)", lambda g: g.standard_exponential(),
              value << 11 | idx << 3)
    for value in ([k[idx], (k[idx] + (1 << 53)) // 2, (1 << 53) - 1] if idx else []):
        x = value * w[idx]
        flip = flip_point(lambda u: mine._fused(f[idx - 1] - f[idx], u / 2.0 ** 53, f[idx]) < math.exp(-x), 1 << 53)
        for u in (flip - 1, flip):
            if 0 <= u < 1 << 53:
                probe("ziggurat: exponential float64 f (every layer)", lambda g: g.standard_exponential(),
                      value << 11 | idx << 3, u << 11)
    # float32: the low half of one output is the draw, its high half >> 8 the uniform
    k, w, f = z.nor32
    for value in (max(k[idx] - 1, 0), k[idx], 1 << 22 if k[idx] > 1 << 22 else 1 << 12, (1 << 23) - 1):
        for sign in (0, 1):
            probe("ziggurat: normal float32 k, w (every layer)", lambda g: g.standard_normal(dtype="float32"),
                  0x5EED5EED << 32 | value << 9 | sign << 8 | idx)
    for value in ([k[idx], (k[idx] + (1 << 23)) // 2, (3 * k[idx] + (1 << 23)) // 4, (1 << 23) - 1] if idx else []):
        x = mine._f32(value * w[idx])
        wedge = mine._f32(f[idx - 1] - f[idx])
        flip = flip_point(lambda u: mine._fused32(wedge, u / 2.0 ** 24, f[idx]) < math.exp(-0.5 * x * x), 1 << 24)
        for u in (flip - 1, flip):
            if 0 <= u < 1 << 24:
                probe("ziggurat: normal float32 f (every layer)", lambda g: g.standard_normal(dtype="float32"),
                      u << 40 | value << 9 | idx)
    k, w, f = z.exp32
    for value in (max(k[idx] - 1, 0), k[idx], 1 << 22 if k[idx] > 1 << 22 else 1 << 12, (1 << 23) - 1):
        probe("ziggurat: exponential float32 k, w (every layer)", lambda g: g.standard_exponential(dtype="float32"),
              0x5EED5EED << 32 | value << 9 | idx << 1)
    for value in ([k[idx], (k[idx] + (1 << 23)) // 2, (3 * k[idx] + (1 << 23)) // 4, (1 << 23) - 1] if idx else []):
        x = mine._f32(value * w[idx])
        wedge = mine._f32(f[idx - 1] - f[idx])
        flip = flip_point(lambda u: mine._fused32(wedge, u / 2.0 ** 24, f[idx]) < mine._expf(-x), 1 << 24)
        for u in (flip - 1, flip):
            if 0 <= u < 1 << 24:
                probe("ziggurat: exponential float32 f (every layer)",
                      lambda g: g.standard_exponential(dtype="float32"), u << 40 | value << 9 | idx << 1)


def ziggurat_probes():
    z = mine._ziggurat()
    for idx in range(256):
        layer_probes(z, idx)
    for i in range(200):        # the tails beyond r, which a plain stream reaches only now and then
        value = (z.nor[0][0] + i * 0x9E3779B97F4) % (1 << 52) | z.nor[0][0]
        second = i * 0x9E3779B97F4A7C15 % 2 ** 64
        probe("ziggurat: tails", lambda g: g.standard_normal(3), value << 9 | (i & 1) << 8, second)
        probe("ziggurat: tails", lambda g: g.standard_exponential(3), ((1 << 53) - 1 - i * 7919) << 11, second)
        probe("ziggurat: tails", lambda g: g.standard_normal(3, dtype="float32"),
              (i * 0x9E3779B9 % 2 ** 32) << 32 | ((1 << 23) - 1 - i) << 9 | (i & 1) << 8)
        probe("ziggurat: tails", lambda g: g.standard_exponential(3, dtype="float32"),
              (i * 0x9E3779B9 % 2 ** 32) << 32 | ((1 << 23) - 1 - i) << 9)


# ---------------------------------------------------------------------------
# the distributions that came later, each on both classes, and what NumPy says where a parameter is not what it has to be

DISTRIBUTIONS = {
    "f": ((3.0, 5.0), (2.0, 1.0), (0.5, 40.0), (INF, 3.0), (NAN, 3.0)),
    "gumbel": ((0.0, 1.0), (-3.5, 2.25), (1e300, 1e300), (0.0, NAN)),
    "hypergeometric": ((20, 30, 5), (30, 20, 45), (200, 300, 50), (300, 200, 450), (3000, 2000, 450), (0, 20, 5), (20, 0, 5), (9, 9, 18),
                       (10 ** 8, 10 ** 8, 10 ** 8), (5, 6, 9), (5, 6, 10), (15, 6, 11), (500, 3, 100), (70, 60, 64)),
    "logseries": ((0.6,), (0.99,), (1e-9,), (0.0,), (1 - 1e-12,)),
    "negative_binomial": ((5.0, 0.3), (50.0, 0.1), (0.5, 0.9), (1e6, 0.5), (3, 1.0), (10.0, 1e-9)),
    "noncentral_chisquare": ((3.0, 1.5), (0.5, 1.5), (0.5, 0.0), (0.5, 40.0), (1.0, 2.0), (1e-3, 300.0), (30.0, NAN)),
    "noncentral_f": ((3.0, 5.0, 1.5), (0.5, 5.0, 1.5), (3.0, 0.5, 0.0), (1.0, 1.0, 25.0)),
    "vonmises": ((0.5, 2.0), (0.0, 1e-9), (1.0, 1e-6), (3.0, 1e7), (2.0, 700.0), (0.0, 0.0), (100.0, 3.0), (-7.0, 0.5), (0.0, NAN), (INF, 2.0)),
    "wald": ((1.0, 2.0), (100.0, 0.2), (1e-3, 1e3), (1e-300, 1.0), (NAN, 1.0)),
    "zipf": ((2.5,), (1.1,), (4.0,), (30.0,), (1.02,), (1000.0,)),
    "chisquare": ((0.5,), (3.0,), (NAN,)), "standard_t": ((0.5,), (7.5,)), "geometric": ((0.9,), (0.34,), (0.33,), (1e-3,), (1e-18,)),
    "laplace": ((0.5, 2.0), (0.0, 0.0)), "logistic": ((-1.5, 0.75),), "lognormal": ((0.25, 1.5), (0.0, 1e4)), "rayleigh": ((3.0,),),
    "standard_cauchy": ((),), "triangular": ((-1.0, 0.5, 4.0), (0.0, 0.0, 1.0), (0.0, 1.0, 1.0)), "weibull": ((0.3,), (5.0,), (0.0,)),
    "pareto": ((0.3,), (5.0,)), "power": ((0.3,), (5.0,)),
}
UNFIT = (NAN, -1.0, -1, 0.0, 1.5, 1e19, INF, None, "x", 1j, [1.0, -1.0], [NAN], [0.0, 0.5], [2.0], [], [[1.0], [2.0, 3.0]])


def said(g, name, given, size=None):
    """What a call comes to: its numbers, or the kind of error and the words."""
    try:
        return exact(getattr(g, name)(*given, size=size))
    except Exception as error:
        return type(error).__name__, str(error)


def later_methods():
    for name, cases in DISTRIBUTIONS.items():
        for case in cases:
            gen(name, lambda g, size: getattr(g, name)(*case, size))
            if not (name == "vonmises" and case == (0.0, NAN)):
                leg(name, lambda g, size: getattr(g, name)(*case, size))
        case = cases[0]
        if not case:
            continue
        for i, v in enumerate(case):            # one parameter an array, then all of them
            arrays = [v, v, v] if isinstance(v, int) else [v, v * 1.25, v]
            given = [*case[:i], arrays, *case[i + 1:]]
            gen(name + " (arrays)", lambda g, size: getattr(g, name)(*given))
            gen(name + " (arrays)", lambda g, size: getattr(g, name)(*given, size=(4, 3)))
            leg(name + " (arrays)", lambda g, size: getattr(g, name)(*given))
        rows = [[[v], [v]] if i else [v, v, v] for i, v in enumerate(case)]
        gen(name + " (arrays)", lambda g, size: getattr(g, name)(*rows))
        leg(name + " (arrays)", lambda g, size: getattr(g, name)(*rows))
        for i in range(len(case)):
            for v in UNFIT:
                given = [*case[:i], v, *case[i + 1:]]
                for old in (False, True):
                    if old and name in ("vonmises", "zipf") and v in (1e19, INF):       # NumPy does not come back from these
                        continue
                    if v is None or isinstance(v, (complex, str)) or v == [[1.0], [2.0, 3.0]] or name == "vonmises" and v == INF:
                        continue                                                        # (the words are those of another place)
                    a = said(real.random.RandomState(3) if old else real.random.default_rng(3), name, given)
                    b = said(mine.RandomState(3) if old else mine.default_rng(3), name, given)
                    tally(name + " (what does not fit)", a == b, lambda: f"{given}: numpy {str(a)[:90]} party {str(b)[:90]}")
    for n, pvals in ((10, [0.2, 0.3, 0.5]), (1000, [0.1] * 10), (0, [0.5, 0.5]), (20, [1.0, 0.0, 0.0])):
        leg("multinomial", lambda g, size: g.multinomial(n, pvals, size))
    gen("multinomial (arrays)", lambda g, size: g.multinomial([10, 20], [0.2, 0.3, 0.5]))
    gen("multinomial (arrays)", lambda g, size: g.multinomial([[10], [20]], [[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]]))
    gen("multinomial (arrays)", lambda g, size: g.multinomial([10, 20], [0.2, 0.3, 0.5], size=(3, 2)))
    for alpha in ([1.0, 2.0, 3.0], [0.5, 0.5], [0.01, 0.02, 0.05]):
        leg("dirichlet", lambda g, size: g.dirichlet(alpha, size))
    gen("dirichlet", lambda g, size: g.dirichlet([0.01, 0.0, 0.03], size))
    gen("dirichlet", lambda g, size: g.dirichlet([0.0, 0.0], size))
    for colors, sample in (([3, 4, 5], 6), ([30, 40, 50], 80), ([3, 4, 5], 12), ([300, 0, 500, 20], 400), ([7], 3), ([0, 0], 0)):
        for method in ("marginals", "count"):
            gen("multivariate_hypergeometric", lambda g, size: g.multivariate_hypergeometric(colors, sample, size, method=method))
    for shape in SHAPES:
        gen("standard_gamma (float32)", lambda g, size: g.standard_gamma(shape, size, dtype="float32"))
    leg("tomaxint", lambda g, size: g.tomaxint(size))


def on_the_cup():
    """What only party.numpy as a whole has: arrays in and out, and the linear algebra."""
    import party.numpy as cup
    for theirs, ours, _ in generators():
        for dtype in ("f4", "f8"):
            for name, given in (("random", ()), ("standard_normal", ()), ("standard_exponential", ()), ("standard_gamma", (2.5,)), ("standard_gamma", (0.5,))):
                def fill(g, np):
                    out = np.empty((7, 30), dtype)
                    made = getattr(g, name)(*given, dtype=dtype, out=out)
                    return out if made is out else None
                tally(f"{name} (out=, {dtype})", exact(fill(theirs, real)) == exact(fill(ours, cup)) and state(theirs.bit_generator) == state(ours.bit_generator))
        mean, cov = [0.5, -1.0, 2.0], [[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 3.0]]
        for method in ("svd", "eigh", "cholesky"):
            for size in (None, 5, (2, 3)):
                run(f"multivariate_normal ({method})", theirs, ours, lambda g: g.multivariate_normal(mean, cov, size, method=method),
                    state_of=lambda g: state(g.bit_generator))
        for dtype in ("i1", "f4", "i8", "f8", "U3"):
            for shape in ((40,), (9, 4), (3, 5, 2)):
                for axis in range(len(shape)):
                    def mix(g, np):
                        x = np.arange(math.prod(shape)).reshape(shape).astype(dtype)
                        a, b, c = g.permutation(x, axis=axis), g.permuted(x, axis=axis), g.permuted(x)
                        g.shuffle(x, axis)
                        g.shuffle(x.T)
                        return [np.ascontiguousarray(v) for v in (a, b, c, x)]
                    tally(f"shuffles of arrays ({dtype})", exact(mix(theirs, real)) == exact(mix(ours, cup)) and state(theirs.bit_generator) == state(ours.bit_generator))
        for size in (None, (), 4, (2, 3)):
            run("choice (from an array)", theirs, ours, lambda g: g.choice([[1, 2, 3], [4, 5, 6]], size, axis=1), state_of=lambda g: state(g.bit_generator))
    for theirs, ours, _ in legacies():
        for size in (None, 5, (2, 3)):
            run("RandomState.multivariate_normal", theirs, ours, lambda g: g.multivariate_normal([0.5, -1.0], [[2.0, 0.3], [0.3, 1.0]], size), state_of=legacy_state)


def main():
    global mine
    print(f"party/numpy/_rng.py against NumPy {real.__version__}")
    for part in (seed_sequences, bit_generators, generator_methods, legacy_methods, later_methods, module_functions, ziggurat_probes):
        part()
    alone = dict(TALLY)
    TALLY.clear()
    sys.path.insert(0, ROOT)                    # the same once more as party.numpy does it: by its native loops, with arrays of its own
    import party.numpy as cup
    mine = cup.random
    for part in (seed_sequences, bit_generators, generator_methods, legacy_methods, later_methods, module_functions, on_the_cup):
        part()
    whole = {"party.numpy: " + name: count for name, count in TALLY.items()}
    TALLY.clear()
    TALLY.update(alone)
    TALLY.update(whole)
    width = max(len(name) for name in TALLY)
    for name, (same, total) in TALLY.items():
        print(f"{name:<{width}}  {same}/{total}{'' if same == total else '   <-- not exact'}")
    same, total = (sum(count[i] for count in TALLY.values()) for i in (0, 1))
    print(f"{'total':<{width}}  {same}/{total} identical")
    return 0 if same == total else 1


if __name__ == "__main__":
    sys.exit(main())
