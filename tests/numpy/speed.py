"""party.numpy against NumPy on what people do with arrays: operations, kinds of number and sizes.

    python tests/numpy/speed.py [words] [-v] [--json] [--rounds N]      (a Python that has NumPy)

Each library runs in a process of its own. A row is one expression on arrays of one kind of number
and one size; the two libraries take turns at it, a few thousandths of a second each, and the best
of all rounds counts. Rows that come out close, or that party loses, are measured again with more
rounds. Both make their arrays from the same seed, and the answers are compared as well.

Words pick the rows whose line has all of them (`int32 sort`, `sum 1000`). Printed are the rows
party loses; -v prints all. --json writes everything to tests/numpy/speed.json."""
import hashlib, json, os, subprocess, sys, time, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = (16, 1000, 100000)
BIG = 2000000
TABLES = {16: (4, 4), 1000: (25, 40), 100000: (250, 400), BIG: (1000, 2000)}

F, I, U = ("float64", "float32"), ("int64", "int32"), ("uint8",)
REAL = F + I + U
ALL = REAL + ("complex128",)

# what is measured: the group, the kinds of number, the expressions. `a` and `b` are rows of numbers, `m` and `o`
# tables, `row` and `col` a row and a column that go with the table, `mask`, `other` true and false, `at`
# places, `near` floats so close to 1 that their product is no overflow, `rows` places of rows, `wide` numbers from the whole range of the kind, `line` sorted ones, `n` the size
WHAT = [
    ("arithmetic", ALL, ("a + b", "a - b", "a * b", "a / b", "a + 3", "a * 3", "a ** 2", "a += b", "-a", "np.square(a)")),
    ("arithmetic", REAL, ("a // b", "a % b", "a // 3", "a % 3")),
    ("arithmetic", F, ("a * 2.5", "2.5 - a", "1 / a", "a ** b", "a ** 0.5", "a * 2 + 1", "np.floor(a)")),
    ("arithmetic", I, ("a * 2.5", "a / 3", "a ** c")),
    ("comparison", REAL, ("a < b", "a == b", "a >= 2", "a != b")),
    ("comparison", ("complex128", "bool"), ("a == b",)),
    ("bits", I + U + ("bool",), ("a & b", "a | b", "a ^ b", "~a")),
    ("bits", I, ("a << 2", "a >> 2")),
    ("choosing", ALL, ("np.where(mask, a, b)", "np.where(mask, a, 0)")),
    ("choosing", REAL, ("np.minimum(a, b)", "np.maximum(a, 2)", "np.clip(a, 1, 3)")),
    ("functions", REAL, ("np.abs(a)", "np.sqrt(a)")),
    ("functions", F, ("np.exp(a)", "np.log(a)", "np.sin(a)", "np.cos(a)", "np.tanh(a)", "np.isnan(a)")),
    ("functions", ("complex128",), ("np.abs(a)", "np.exp(a)", "np.sqrt(a)")),
    ("reductions", ALL + ("bool",), ("a.sum()", "m.sum(axis=0)", "m.sum(axis=1)")),
    ("reductions", REAL, ("a.mean()", "a.min()", "a.max()", "a.argmax()", "a.std()", "near.prod()", "m.mean(axis=0)", "m.mean(axis=1)", "m.min(axis=0)",
                          "m.max(axis=1)", "m.argmax(axis=0)", "m.argmax(axis=1)", "m.std(axis=0)")),
    ("reductions", ("bool",), ("none.any()", "every.all()", "m.any(axis=0)", "m.all(axis=1)")),
    ("running", REAL, ("np.cumsum(a)", "np.cumsum(m, axis=0)", "np.cumsum(m, axis=1)")),
    ("order", REAL, ("np.sort(wide)", "np.argsort(wide)", "np.unique(wide)", "np.searchsorted(line, b)", "np.sort(a)")),
    ("order", F + I, ("np.sort(m, axis=1)", "np.sort(m, axis=0)")),
    ("casts", ("float64",), ("a.astype('float32')", "a.astype('int64')", "a.astype('int32')", "a.astype('uint8')", "a.astype('bool')", "a.astype('complex128')")),
    ("casts", ("float32",), ("a.astype('float64')", "a.astype('int64')", "a.astype('int32')", "a.astype('uint8')")),
    ("casts", ("int64",), ("a.astype('float64')", "a.astype('float32')", "a.astype('int32')", "a.astype('uint8')", "a.astype('bool')")),
    ("casts", ("int32",), ("a.astype('float64')", "a.astype('float32')", "a.astype('int64')")),
    ("casts", ("uint8",), ("a.astype('float64')", "a.astype('float32')", "a.astype('int64')", "a.astype('int32')")),
    ("casts", ("bool",), ("a.astype('float64')", "a.astype('float32')", "a.astype('int64')", "a.astype('uint8')")),
    ("shapes", ALL + ("bool",), ("a.copy()", "np.concatenate([a, b])", "np.stack([a, b])", "m.T.copy()", "a[::2].copy()")),
    ("shapes", F, ("np.concatenate([m, o], axis=1)", "np.stack([a, b], axis=1)", "a.reshape(m.shape)", "a[::-1].copy()")),
    ("picking", ALL, ("a[mask]", "a[at]", "np.take(a, at)", "m[rows]")),
    ("picking", F + I, ("m[:, 1].copy()", "m[1:, 1:].copy()", "np.nonzero(mask)")),
    ("assigning", REAL, ("z[:] = b", "z[::2] = 0", "z[mask] = 0", "z[at] = b", "y[:, 1] = 1", "y[:] = row", "z[:] = 0")),
    ("spreading", ALL, ("m + row", "m + col", "m * row")),
    ("spreading", F, ("m - m.mean(axis=0)", "m / col")),
    ("windows", REAL, ("a[::2] + b[::2]", "m.T + o.T", "a[::2].sum()", "a[1:] - a[:-1]", "m[:, ::2] * 2")),
    ("products", F, ("a @ b", "np.dot(a, b)", "m @ row", "m @ m.T", "m.T @ m")),
    ("making", F + I, ("np.zeros(n, dt)", "np.ones(n, dt)", "np.full(n, 7, dt)", "np.arange(n, dtype=dt)")),
    ("making", ("float64",), ("np.linspace(0, 1, n)", "np.arange(n) * 0.5")),
    ("random", ("float64",), ("rng.random(n)", "rng.normal(size=n)", "rng.integers(0, 100, n)")),
]
# ... and which of them once more with two million numbers
HUGE = {"a + b", "a * 2.5", "np.sqrt(a)", "np.exp(a)", "a.sum()", "a.max()", "m.sum(axis=0)", "a < b", "np.sort(wide)", "a.astype('float32')", "a.copy()",
        "a[mask]", "np.where(mask, a, b)", "m + row", "np.zeros(n, dt)", "rng.random(n)"}


def table():
    """Every row: (group, kind, size, expression)."""
    rows = []
    for size in SIZES + (BIG,):
        for group, kinds, what in WHAT:
            for kind in kinds:
                for one in what:
                    if size != BIG or (one in HUGE and kind in ("float64", "float32", "int64")):
                        rows.append((group, kind, size, one))
    return rows


def arrays(np, kind, n):
    """What the expressions are made of. The same numbers for both libraries."""
    rng = np.random.default_rng(5)
    h, w = TABLES[n]
    if kind == "bool":
        a, b = rng.random(n) > 0.5, rng.random(n) > 0.4
        wide = c = a
    elif kind in F:
        a, b = (rng.random(n) * 4 + 0.5).astype(kind), (rng.random(n) * 3 + 0.25).astype(kind)
        wide, c = (rng.random(n) * 2000 - 1000).astype(kind), a
    elif kind == "complex128":
        a, b = rng.random(n) * 4 + 0.5 + rng.random(n) * 1j, rng.random(n) + 0.25 - rng.random(n) * 1j
        wide = c = a
    else:
        a, b = rng.integers(0, 100, n).astype(kind), rng.integers(1, 12, n).astype(kind)
        low, high = (0, 255) if kind == "uint8" else (-2 ** 31, 2 ** 31 - 1) if kind == "int32" else (-2 ** 62, 2 ** 62)
        wide, c = rng.integers(low, high, n).astype(kind), rng.integers(0, 4, n).astype(kind)
    mask = rng.random(n) > 0.5
    made = dict(np=np, n=n, dt=kind, a=a, b=b, c=c, wide=wide, mask=mask, other=rng.random(n) > 0.5, z=a.copy(),
                at=rng.integers(0, n, n), rows=rng.integers(0, h, h), rng=rng, none=np.zeros(n, "bool"), every=np.ones(n, "bool"))
    made["near"] = 1 + (a - 2) / 1000 if kind in F else a
    made.update(m=a.reshape(h, w).copy(), o=b.reshape(h, w).copy(), y=a.reshape(h, w).copy(), line=None if kind in ("bool", "complex128") else np.sort(a))
    made.update(row=made["o"][0].copy(), col=made["o"][:, :1].copy())
    return made


def child(name):
    """One library: reads `row seconds` lines, answers with the best time of one call and a mark of its answer."""
    warnings.simplefilter("ignore")
    if name == "numpy":
        import numpy as np
    else:
        sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
        import party.numpy as np
    rows, kept, loops = table(), {}, {}
    print("ready", np.__file__, flush=True)
    for line in sys.stdin:
        number, seconds = line.split()
        number = int(number)
        group, kind, size, what = rows[number]
        if (kind, size) not in kept:
            kept[kind, size] = arrays(np, kind, size)
        mark = None
        if number not in loops:
            names = kept[kind, size]
            space = {}
            used = ", ".join(x for x in names)
            exec(f"def loop(turns, clock, {used}):\n    began = clock()\n    for _ in turns:\n        {what}\n    return clock() - began", space)
            loops[number] = space["loop"], 1
            changes = " = " in what or "+=" in what
            before = {x: names[x].copy() for x in "zya"} if changes else {}
            rng = names["rng"]
            names["rng"] = np.random.default_rng(3)
            space = dict(names)
            if changes:
                exec(what, space)
                answer = space["y" if what[0] == "y" else "a" if what[0] == "a" else "z"]
            else:
                answer = eval(what, space)
            names["rng"] = rng
            names.update(before)
            answer = answer[0] if isinstance(answer, tuple) else answer
            if "argsort" in what:           # equal numbers may come in any order: what counts is the numbers
                answer = names["wide"][answer]
            mark = [answer.dtype.name, list(answer.shape), hashlib.md5(answer.tobytes()).hexdigest()]
        loop, turns = loops[number]
        names, left, best = kept[kind, size], float(seconds), None
        fresh = None
        while left > 0:
            if what == "a += b":            # it would run out of range: from the same numbers each time
                names["a"], fresh = (names["a"] if fresh is None else fresh).copy(), names["a"] if fresh is None else fresh
            took = loop(range(turns), time.perf_counter, **names)
            left -= max(took, 1e-6)
            if best is None or took / turns < best:
                best = took / turns
            if took < 0.0004:
                turns = min(turns * 4, 4096)
        if fresh is not None:
            names["a"] = fresh
        loops[number] = loop, turns
        print(json.dumps([best * 1e6, mark]), flush=True)


class Library:
    def __init__(self, name):
        self.process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", name], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.process.stdout.readline()

    def time(self, number, seconds):
        self.process.stdin.write(f"{number} {seconds}\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            sys.exit(f"row {table()[number]} ended the process")
        return json.loads(line)


def main(args):
    rounds = int(args[args.index("--rounds") + 1]) if "--rounds" in args else 4
    words = [x for i, x in enumerate(args) if not x.startswith("-") and (not i or args[i - 1] != "--rounds")]
    rows = table()
    text = [f"{size} {kind} {group} {what}" for group, kind, size, what in rows]
    chosen = [i for i in range(len(rows)) if all(w in text[i] or w in text[i].split() for w in words)
              and not any(w.isdigit() and w not in text[i].split() for w in words)]
    libraries = Library("numpy"), Library("party")
    best, marks = {i: [None, None] for i in chosen}, {}

    def turn(i, seconds):
        for k, library in enumerate(libraries):
            took, mark = library.time(i, seconds)
            if mark is not None:
                marks.setdefault(i, []).append(mark)
            if best[i][k] is None or took < best[i][k]:
                best[i][k] = took

    for _ in range(rounds):
        for i in chosen:
            turn(i, 0.002)
    for _ in range(4 * rounds):     # what is close, or lost, again
        for i in chosen:
            if best[i][0] < 1.15 * best[i][1]:
                turn(i, 0.003)
    for library in libraries:
        library.process.stdin.close()
    won = 0
    print(f"{'numbers':>8}  {'kind':10} {'operation':32} {'NumPy':>11} {'party.numpy':>13}  NumPy/party")
    for i in chosen:
        group, kind, size, what = rows[i]
        r, p = best[i]
        won += p < r
        if p >= r or "-v" in args:
            print(f"{size:>8}  {kind:10} {what:32} {r:8.2f} µs {p:10.2f} µs  {r / p:6.2f}x")
    other = [i for i in chosen if marks[i][0] != marks[i][1]]
    for i in other:
        print("a different answer:", text[i], marks[i][0][:2], marks[i][1][:2])
    print(f"party.numpy is faster on {won} of {len(chosen)} rows; {len(other)} answers differ")
    if "--json" in args:
        with open(os.path.join(HERE, "speed.json"), "w") as f:
            json.dump({"rows": [dict(zip(("group", "kind", "numbers", "operation"), rows[i]), numpy_us=round(best[i][0], 4), party_us=round(best[i][1], 4))
                                for i in chosen]}, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(sys.argv[2])
    else:
        main(sys.argv[1:])
