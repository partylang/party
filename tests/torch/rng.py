"""party/torch/_rng.py against real PyTorch, bit for bit.

Run with an interpreter that has PyTorch. Every check seeds both sides alike, makes the same call, and
needs the same dtype, shape and value bytes, then the same generator state and the same next draws.
Prints `name: identical/total` per function and dtype, then a total; exits 1 if anything differs.
"""
import importlib.util
import itertools
import os
import random
import struct
import sys
import warnings

warnings.filterwarnings("ignore")
import torch

_path = os.path.join(os.path.dirname(__file__), "..", "..", "party", "torch", "_rng.py")
_spec = importlib.util.spec_from_file_location("party_torch_rng", os.path.abspath(_path))
rng = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rng)

SEEDS = (0, 1, 42, 2**31 - 1, 2**32 + 5, 2**63 - 1)
SHAPES = ((), (1,), (2,), (7,), (15,), (16,), (17,), (31,), (32,), (33,), (100,), (1000,),
          (3, 4), (2, 3, 5), (16, 16), (0,), (2, 0, 3))
FLOATS = ("float16", "float32", "float64")
INTS = ("uint8", "int8", "int16", "int32", "int64")
counts = {}


def triple(t):
    """A real tensor as (flat list, shape, dtype name)."""
    return t.detach().contiguous().reshape(-1).tolist(), tuple(t.shape), str(t.dtype).split(".")[-1]


def packed(flat):
    """Values as bytes: floats by their bits, whole numbers and bools by value."""
    if any(type(x) is float for x in flat):
        return struct.pack(f"<{len(flat)}d", *flat)
    return repr(flat)


def same(mine, real):
    real = triple(real)
    return mine[1:] == real[1:] and [type(x) for x in mine[0]] == [type(x) for x in real[0]] \
        and packed(mine[0]) == packed(real[0])


def in_step(mine=None, real=None):
    """Same state bytes, then the same next word, float32, float64 and scalar normal."""
    mine, real = mine or rng.default_generator, real or torch.default_generator
    return (mine.get_state()[0] == real.get_state().tolist()
            and same(rng.randint(2**31, (1,), generator=mine), torch.randint(2**31, (1,), generator=real))
            and same(rng.randn(2, generator=mine), torch.randn(2, generator=real))
            and same(rng.rand(1, generator=mine, dtype="float64"), torch.rand(1, generator=real, dtype=torch.float64)))


def note(name, good):
    right, total = counts.get(name, (0, 0))
    counts[name] = (right + bool(good), total + 1)


def check(name, mine, real, seed):
    """One call on both sides from the same seed."""
    rng.manual_seed(seed)
    torch.manual_seed(seed)
    note(name, same(mine(), real()) and in_step())


def check_error(name, mine, real):
    """Both sides must refuse with the same kind of error and leave the generator alone."""
    def kind(call):
        try:
            call()
        except Exception as error:
            return type(error).__name__
        return "no error"
    rng.manual_seed(5)
    torch.manual_seed(5)
    expected = kind(real)
    note(name, expected != "no error" and kind(mine) == expected and in_step())


def check_fills():
    cases = {
        "uniform_": (FLOATS, [(), (-0.3, 2.7), (1.0, 1.0001), (-1e4, 1e4), (2, 2)]),
        "normal_": (FLOATS, [(), (0.3, 2.7), (-5, 0), (100, 1e-3)]),
        "exponential_": (FLOATS, [(), (0.3,), (1e-3,)]),
        "cauchy_": (FLOATS, [(), (0.3, 2.7)]),
        "log_normal_": (FLOATS, [(), (0.3, 0.7), (0, 9)]),
        "geometric_": (FLOATS + INTS, [(0.5,), (0.01,), (1e-7,), (0.999,)]),
        "bernoulli_": (FLOATS + INTS + ("bool",), [(), (0.3,), (0,), (1,)]),
        "random_": (FLOATS + INTS + ("bool",), [(), (2,), (0, 1), (1, None)]),
    }
    more_bounds = {
        "float16": [(2000,), (-2049, 2049), (0, 65504), (2047, None), (-7, 7)],
        "float32": [(2**28,), (2**28 - 1,), (2**24 - 3, 2**24 + 50), (-2**60 - 1, 2**61 + 77), (0, 2**63 - 1),
                    (-2**63, None), (2**24 - 1, None)],
        "float64": [(2**28,), (2**28 - 1,), (2**53 - 3, 2**53 + 50), (-2**63, 2**63 - 1), (-2**63, None), (5, None)],
        "uint8": [(256,), (7, 100)], "int8": [(-128, 128), (-3, 5)], "int16": [(-2**15, 2**15), (100, None)],
        "int32": [(2**28,), (2**28 - 1,), (-2**31, 2**31), (-5, None)],
        "int64": [(2**28,), (2**28 - 1,), (2**31,), (2**40,), (-2**63, 2**63 - 1), (-2**63, None), (-9, None)],
        "bool": []}
    for name, (dtypes, argument_sets) in cases.items():
        for dtype in dtypes:
            sets = argument_sets + (more_bounds[dtype] if name == "random_" else [])
            for args, shape, seed in itertools.product(sets, SHAPES, SEEDS):
                check(f"{name} {dtype}", lambda: getattr(rng, name)(shape, dtype, *args),
                      lambda: getattr(torch.empty(shape, dtype=getattr(torch, dtype)), name)(*args), seed)


def check_creation():
    for shape, seed in itertools.product(SHAPES, SEEDS):
        for dtype, name in itertools.product(FLOATS, ("rand", "randn")):
            check(f"{name} {dtype}", lambda: getattr(rng, name)(shape, dtype=dtype),
                  lambda: getattr(torch, name)(shape, dtype=getattr(torch, dtype)), seed)
        for dtype in FLOATS:
            check(f"normal(number, number) {dtype}", lambda: rng.normal(1.5, 0.7, shape, dtype=dtype),
                  lambda: torch.normal(1.5, 0.7, shape, dtype=getattr(torch, dtype)), seed)
        for dtype in FLOATS + INTS:
            for args in ((10,), (3, 100), (127,)):
                check(f"randint {dtype}", lambda: rng.randint(*args, shape, dtype=dtype),
                      lambda: torch.randint(*args, shape, dtype=getattr(torch, dtype)), seed)
        check("randint bool", lambda: rng.randint(0, 2, shape, dtype="bool"),
              lambda: torch.randint(0, 2, shape, dtype=torch.bool), seed)
        for args in ((-2**40, 2**40), (2**28 - 1,), (2**28,), (2**63 - 1,), (-2**63, 2**63 - 1)):
            check("randint int64", lambda: rng.randint(*args, shape), lambda: torch.randint(*args, shape), seed)
    for seed in SEEDS:
        check("rand float32", lambda: rng.rand(3, 4), lambda: torch.rand(3, 4), seed)
        check("randn float32", lambda: rng.randn(size=(5, 4)), lambda: torch.randn(size=(5, 4)), seed)
        check("randint int64", lambda: rng.randint(low=2, high=9, size=(4,)),
              lambda: torch.randint(low=2, high=9, size=(4,)), seed)
        for dtype in FLOATS + INTS:
            for n in (0, 1, 2, 7, 15, 16, 17, 33, 100, 127, 1000):
                if n <= 127 or dtype not in ("int8", "uint8"):
                    check(f"randperm {dtype}", lambda: rng.randperm(n, dtype=dtype),
                          lambda: torch.randperm(n, dtype=getattr(torch, dtype)), seed)


def check_tensor_arguments():
    source = torch.Generator().manual_seed(77)
    for dtype in FLOATS:
        kind = getattr(torch, dtype)
        for shape, seed in itertools.product(SHAPES, SEEDS):
            chances = torch.rand(shape, dtype=kind, generator=source)
            means = torch.randn(shape, dtype=kind, generator=source) * 20
            check(f"bernoulli {dtype}", lambda: rng.bernoulli(triple(chances)), lambda: torch.bernoulli(chances), seed)
            check(f"bernoulli {dtype}", lambda: rng.bernoulli(triple(chances), 0.4),
                  lambda: torch.bernoulli(chances, 0.4), seed)
            for out in FLOATS + INTS + ("bool",):
                check(f"bernoulli_(tensor) {out}", lambda: rng.bernoulli_(shape, out, triple(chances)),
                      lambda: torch.empty(shape, dtype=getattr(torch, out)).bernoulli_(chances), seed)
            check(f"normal(tensor, number) {dtype}", lambda: rng.normal(triple(means), 0.7),
                  lambda: torch.normal(means, 0.7), seed)
            check(f"normal(number, tensor) {dtype}", lambda: rng.normal(0.1, triple(chances)),
                  lambda: torch.normal(0.1, chances), seed)
            for other in FLOATS:
                spread = torch.rand(shape, dtype=getattr(torch, other), generator=source) * 3
                check(f"normal(tensor, tensor) {dtype}", lambda: rng.normal(triple(means), triple(spread)),
                      lambda: torch.normal(means, spread), seed)
        for other, seed in itertools.product(FLOATS, SEEDS):
            for a, b in (((4, 1), (5,)), ((), (40,)), ((40,), ()), ((3, 1, 2), (7, 1))):
                means = torch.randn(a, dtype=kind, generator=source)
                spread = torch.rand(b, dtype=getattr(torch, other), generator=source)
                check(f"normal(tensor, tensor) {dtype}", lambda: rng.normal(triple(means), triple(spread)),
                      lambda: torch.normal(means, spread), seed)


def check_multinomial():
    source = torch.Generator().manual_seed(78)
    for dtype in FLOATS:
        kind = getattr(torch, dtype)
        for shape, seed in itertools.product([(1,), (2,), (7,), (50,), (1000,), (3, 4), (5, 200), (0, 3)], SEEDS):
            weights = torch.rand(shape, dtype=kind, generator=source)
            width = shape[-1]
            for count in sorted({1, 2, 10, width // 70 + 1, width}):
                check(f"multinomial replacement {dtype}", lambda: rng.multinomial(triple(weights), count, True),
                      lambda: torch.multinomial(weights, count, True), seed)
                if count <= width:
                    check(f"multinomial {dtype}", lambda: rng.multinomial(triple(weights), count),
                          lambda: torch.multinomial(weights, count), seed)
            sparse = torch.where(weights < 0.5, 0, weights)     # zero weights tie with one another
            if width > 4 and len(shape) == 1:
                for count in (1, width // 2, width):
                    check(f"multinomial zero weights {dtype}", lambda: rng.multinomial(triple(sparse), count),
                          lambda: torch.multinomial(sparse, count), seed)
                    check(f"multinomial zero weights {dtype}", lambda: rng.multinomial(triple(sparse), count, True),
                          lambda: torch.multinomial(sparse, count, True), seed)
    pick = random.Random(3)
    for _ in range(1500):                                       # the order equal scores come out in
        n = pick.choice([2, 3, 5, 8, 20, 24, 50, 130, 200, 700, 1500])
        scores = [float(pick.randrange(pick.choice([1, 2, 10, 100]))) for _ in range(n)]
        if pick.random() < 0.4:
            scores.sort(reverse=pick.random() < 0.5)
        count = pick.choice([2, n, pick.randint(2, n), max(2, n // 64)])
        note("ties, against topk", rng._largest(scores, count) == torch.topk(torch.tensor(scores), count).indices.tolist())


def check_views():
    """Tensors whose memory is not in row order are filled in memory order."""
    for dtype in FLOATS:
        kind = getattr(torch, dtype)
        block = torch.empty(6, 8, 4, dtype=kind)
        views = [torch.empty(5, 7, dtype=kind).t(), torch.empty(3, 4, dtype=kind).t(), block.permute(2, 0, 1),
                 block.permute(1, 2, 0), block[:, ::2], block[:, :, 1], block[::3, 1:7:2].permute(2, 1, 0),
                 torch.empty(2, 3, 4, 5, dtype=kind).to(memory_format=torch.channels_last)]
        calls = [("uniform_", (1, 2)), ("normal_", (1, 2)), ("random_", ()), ("random_", (9,)), ("exponential_", ()),
                 ("geometric_", (0.2,)), ("cauchy_", ()), ("log_normal_", ()), ("bernoulli_", (0.4,))]
        for view, seed in itertools.product(views, SEEDS):
            shape, strides = tuple(view.shape), tuple(view.stride())
            for name, args in calls:
                check(f"views {dtype}", lambda: getattr(rng, name)(shape, dtype, *args, strides=strides),
                      lambda: getattr(view, name)(*args), seed)
            if len(shape) == 2:
                view.uniform_()
                for count in (1, 3):
                    check(f"views {dtype}", lambda: rng.multinomial(triple(view), count, strides=strides),
                          lambda: torch.multinomial(view, count), seed)


def check_generators():
    """Generator objects, saved states, and a long run of mixed calls on the shared generator."""
    for seed in SEEDS + (-1, -2**63, 2**64 - 1):
        mine, real = rng.Generator(), torch.Generator()
        note("Generator", mine.initial_seed() == real.initial_seed() and in_step(mine, real))
        note("Generator.manual_seed", mine.manual_seed(seed) is mine
             and mine.initial_seed() == real.manual_seed(seed).initial_seed() and in_step(mine, real))
        note("torch.manual_seed", rng.manual_seed(seed).initial_seed() == torch.manual_seed(seed).initial_seed()
             and rng.initial_seed() == torch.initial_seed() and in_step())
        for warmup in (0, 1, 2, 3, 700):                        # odd counts leave a scalar normal waiting
            for _ in range(warmup):
                rng.randn(1, generator=mine), torch.randn(1, generator=real)
            note("Generator.get_state", same(mine.get_state(), real.get_state()))
            saved = mine.get_state()
            wanted = [rng.randn(3, generator=mine), rng.rand(700, generator=mine)]
            mine.set_state(saved)
            note("Generator.set_state", wanted == [rng.randn(3, generator=mine), rng.rand(700, generator=mine)])
            mine.set_state(triple(real.get_state()))            # PyTorch's bytes into ours
            note("Generator.set_state", in_step(mine, real))
            real.set_state(torch.tensor(mine.get_state()[0], dtype=torch.uint8))    # and back
            note("Generator.set_state", in_step(mine, real))
        torch.set_rng_state(real.get_state())
        rng.set_rng_state(mine.get_state())
        note("get_rng_state/set_rng_state", same(rng.get_rng_state(), torch.get_rng_state()) and in_step())
        started = mine.seed()
        note("Generator.seed", started == mine.initial_seed() and 0 <= started < 2**64
             and in_step(mine, real.manual_seed(started)))
        started = rng.seed()
        torch.manual_seed(started)
        note("torch.seed", started == rng.initial_seed() and in_step())

    pick = random.Random(4)
    calls = [("rand", 1), ("randn", 1), ("randperm", 1), ("randint", 1), ("normal_", 2), ("uniform_", 2),
             ("exponential_", 2), ("log_normal_", 2), ("cauchy_", 2)]
    for seed in SEEDS:
        rng.manual_seed(seed)
        torch.manual_seed(seed)
        for _ in range(200):
            (name, style), n = pick.choice(calls), pick.choice([0, 1, 3, 15, 16, 21, 64])
            dtype = pick.choice(FLOATS)
            kind = getattr(torch, dtype)
            if name in ("rand", "randn"):
                good = same(getattr(rng, name)(n, dtype=dtype), getattr(torch, name)(n, dtype=kind))
            elif name == "randperm":
                good = same(rng.randperm(n), torch.randperm(n))
            elif name == "randint":
                high = pick.choice([2, 1000, 2**35])
                good = same(rng.randint(high, (n,)), torch.randint(high, (n,)))
            else:
                good = same(getattr(rng, name)((n,), dtype), getattr(torch.empty(n, dtype=kind), name)())
            note("mixed calls in step", good)
        note("mixed calls in step", in_step())
        rng.manual_seed(seed)
        torch.manual_seed(seed)
        for _ in range(3):
            note("rand, randn, randint, randperm", same(rng.rand(5), torch.rand(5)))
            note("rand, randn, randint, randperm", same(rng.randn(5), torch.randn(5)))
            note("rand, randn, randint, randperm", same(rng.randint(9, (5,)), torch.randint(9, (5,))))
            note("rand, randn, randint, randperm", same(rng.randperm(9), torch.randperm(9)))


def check_errors():
    weights = torch.tensor([1.0, 2.0])
    cases = [
        (lambda m: m.rand(-1),) * 2, (lambda m: m.rand(),) * 2, (lambda m: m.randn(2.5),) * 2,
        (lambda m: m.randint(0, (3,)),) * 2, (lambda m: m.randint(5, 2, (3,)),) * 2,
        (lambda m: m.randint(5.5, (3,)),) * 2, (lambda m: m.randint(5, 3),) * 2,
        (lambda m: m.randint(0, 2**63, (3,)),) * 2, (lambda m: m.randperm(-1),) * 2,
        (lambda m: m.normal(1.0, 2.0),) * 2, (lambda m: m.normal(1.0, -2.0, (3,)),) * 2,
        (lambda m: m.Generator().manual_seed("3"),) * 2, (lambda m: m.Generator().manual_seed(2**64),) * 2,
        (lambda m: m.manual_seed(-2**63 - 1),) * 2,
        (lambda m: m.rand(3, dtype="int64"), lambda m: m.rand(3, dtype=m.int64)),
        (lambda m: m.randn(3, dtype="int64"), lambda m: m.randn(3, dtype=m.int64)),
        (lambda m: m.randint(300, (3,), dtype="uint8"), lambda m: m.randint(300, (3,), dtype=m.uint8)),
        (lambda m: m.randint(70000, (3,), dtype="float16"), lambda m: m.randint(70000, (3,), dtype=m.float16)),
        (lambda m: m.randperm(300, dtype="uint8"), lambda m: m.randperm(300, dtype=m.uint8)),
        (lambda m: m.randperm(2050, dtype="float16"), lambda m: m.randperm(2050, dtype=m.float16)),
        (lambda m: m.randperm(3, dtype="bool"), lambda m: m.randperm(3, dtype=m.bool)),
        (lambda m: m.multinomial(triple(weights), 3), lambda m: m.multinomial(weights, 3)),
        (lambda m: m.multinomial(triple(weights), 0), lambda m: m.multinomial(weights, 0)),
        (lambda m: m.multinomial(triple(-weights), 2), lambda m: m.multinomial(-weights, 2)),
        (lambda m: m.multinomial(triple(-weights), 2, True), lambda m: m.multinomial(-weights, 2, True)),
        (lambda m: m.multinomial(triple(weights * 0), 1), lambda m: m.multinomial(weights * 0, 1)),
        (lambda m: m.multinomial(triple(weights.long()), 1), lambda m: m.multinomial(weights.long(), 1)),
        (lambda m: m.bernoulli(triple(weights.long())), lambda m: m.bernoulli(weights.long())),
        (lambda m: m.bernoulli(triple(-weights)), lambda m: m.bernoulli(-weights)),
        (lambda m: m.Generator().set_state([0] * 5056), lambda m: m.Generator().set_state(m.zeros(5056, dtype=m.uint8))),
        (lambda m: m.Generator().set_state([0] * 9), lambda m: m.Generator().set_state(m.zeros(9, dtype=m.uint8))),
    ]
    for mine, real in cases:
        check_error("errors", lambda: mine(rng), lambda: real(torch))
    bad = [("uniform_", (1, 0)), ("uniform_", (0, float("inf"))), ("normal_", (0, -1)), ("exponential_", (0,)),
           ("geometric_", (0,)), ("geometric_", (1,)), ("cauchy_", (0, 0)), ("log_normal_", (0, 0)),
           ("bernoulli_", (1.1,)), ("random_", (0,)), ("random_", (5, 5))]
    for name, args in bad:
        check_error("errors", lambda: getattr(rng, name)((3,), "float32", *args),
                    lambda: getattr(torch.empty(3), name)(*args))
    for name in ("uniform_", "normal_", "exponential_", "cauchy_", "log_normal_"):
        check_error("errors", lambda: getattr(rng, name)((3,), "int64"),
                    lambda: getattr(torch.empty(3, dtype=torch.int64), name)())


for part in (check_creation, check_fills, check_tensor_arguments, check_multinomial, check_views, check_generators,
             check_errors):
    part()
for name, (right, total) in counts.items():
    print(f"{name}: {right}/{total}{'' if right == total else '   DIFFERS'}")
right, total = (sum(pair[i] for pair in counts.values()) for i in (0, 1))
print(f"TOTAL: {right}/{total}")
sys.exit(right != total)
