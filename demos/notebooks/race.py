"""race(): the same function on a library and on Party's cup of it, timed side by side. And pictures without a plotting library.

    def train(torch):                       # whatever the function uses comes from its argument
        ...
        return loss, text

    race(train)                             # once with PyTorch, once with party.torch

The argument's name says which library it is: `torch` or `np`. Each run is a process of its own, so neither side warms
anything up for the other. The time is the function's alone, without the import. PyTorch runs with the threads it picks
itself and with one, and the faster counts.

A function may have something to prepare that is not to be timed, such as loading a model: whatever comes before a bare
`yield` in it is left out of the time. Packages that import the library themselves get the cup when it is the cup's turn.
"""
import functools
import inspect
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import textwrap
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NAMES = {"torch": ("torch", "PyTorch", "party.torch"), "np": ("numpy", "NumPy", "party.numpy")}
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)                # so that the notebooks find party in this repository

CHILD = r"""
import importlib, pickle, sys, time
root, library, which, threads, told, out = sys.argv[1:7]
if which == "cup":
    sys.path.insert(0, root)
if which == "cup":
    from party import cups
    cups.stand_in(library)          # for other packages that import it
lib = importlib.import_module(("party." if which == "cup" else "") + library)
if threads != "0":
    lib.set_num_threads(int(threads))
with open(told, "rb") as f:
    source, name, values = pickle.load(f)
space = {}
exec(compile(source, name, "exec"), space)
start = time.perf_counter()
answer = space[name](lib, *values)
if hasattr(answer, "send"):         # it prepares something first, up to its yield
    work = answer
    next(work)
    start = time.perf_counter()
    try:
        next(work)
    except StopIteration as end:
        answer = end.value
took = time.perf_counter() - start
with open(out, "wb") as f:
    pickle.dump((took, answer, str(lib.__version__)), f)
"""


def _once(source, name, values, library, which, threads):
    with tempfile.TemporaryDirectory() as folder:
        told, out = os.path.join(folder, "told"), os.path.join(folder, "out")
        with open(told, "wb") as f:
            pickle.dump((source, name, values), f)
        done = subprocess.run([sys.executable, "-c", CHILD, ROOT, library, which, str(threads), told, out], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stderr.strip()[-1500:])
        with open(out, "rb") as f:
            return pickle.load(f)


def _numbers(x):
    """All the numbers in an answer, and everything else in it."""
    if isinstance(x, float):
        return [x], []
    if isinstance(x, (list, tuple)):
        parts = [_numbers(v) for v in x]
        return [n for a, _ in parts for n in a], [len(x)] + [r for _, b in parts for r in b]
    return [], [x]


def _alike(a, b):
    """How near two answers are, in words: nothing is called the same that is not."""
    if a == b:
        return "the same answer, to the last bit"
    (a, rest), (b, other) = _numbers(a), _numbers(b)
    if rest != other or len(a) != len(b):
        return "DIFFERENT answers"
    worst = max(abs(x - y) for x, y in zip(a, b))
    if worst < 1e-3:
        return f"the same answer but for rounding: no number is off by more than {worst:.0e}"
    return f"close, not the same: numbers are up to {worst:.2g} apart"


class Result:
    """What race() found: .answer is the cup's, .times the two best times, .speedup the one over the other."""

    def __init__(self, what, names, times, answers):
        self.what, self.names, self.times, self.answers = what, names, times, answers
        self.answer = answers[1]
        self.speedup = times[0] / times[1] if times[0] else None

    def __repr__(self):
        def told(s):
            return f"{s * 1e3:,.0f} ms" if s < 1 else f"{s:.2f} s"
        if self.times[0] is None:
            return f"{self.what}\n  {self.names[1]:12} {told(self.times[1])}   ({self.names[0]} is not installed here, so there is nothing to compare with)"
        most, lines = max(self.times), [self.what]
        for name, t in zip(self.names, self.times):
            lines.append(f"  {name:12} {'█' * max(1, round(44 * t / most)):44} {told(t)}")
        times = self.speedup
        lines.append(f"  {times:.1f}x as fast" if times >= 1 else f"  {1 / times:.1f}x slower")
        return "\n".join(lines) + f" · {_alike(*self.answers)}"


def race(function, *values, runs=3):
    """Runs function(library, *values) with the library and with the cup; the best of a few runs each."""
    argument = next(iter(inspect.signature(function).parameters))
    library, plain, cup = NAMES[argument]
    source = textwrap.dedent(inspect.getsource(function))
    run = functools.partial(_once, source, function.__name__, values, library)
    there = subprocess.run([sys.executable, "-c", f"import {library}"], capture_output=True).returncode == 0
    best = {}
    for _ in range(runs):                   # in turn, so that a busy moment meets both
        for which, threads in ([("library", 0)] + [("library", 1)] * (library == "torch") if there else []) + [("cup", 0)]:
            took, answer, _ = run(which, threads)
            if which not in best or took < best[which][0]:
                best[which] = took, answer
    (a, x), (b, y) = best.get("library", (None, None)), best["cup"]
    return Result((inspect.getdoc(function) or function.__name__).splitlines()[0], (plain, cup), (a, b), (x, y))


# ---- pictures: an array of numbers as a PNG, so that the notebooks need nothing else ----

INK = [(0, 0, 4), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66), (245, 125, 21), (250, 193, 39), (252, 255, 164)]
GRAY = [(255, 255, 255), (20, 20, 20)]


class Picture:
    """Rows of numbers (lists, or an array of either library) as a picture; `zoom` pixels to a number."""

    def __init__(self, rows, zoom=1, colors=INK, low=None, high=None):
        rows = rows.tolist() if hasattr(rows, "tolist") else rows
        low = min(map(min, rows)) if low is None else low
        high = max(map(max, rows)) if high is None else high
        table = []
        for i in range(256):
            at = i / 255 * (len(colors) - 1)
            k = min(int(at), len(colors) - 2)
            table.append(bytes(round(a + (b - a) * (at - k)) for a, b in zip(colors[k], colors[k + 1])) * zoom)
        scale = 255 / (high - low) if high > low else 0
        self.wide, self.high = len(rows[0]) * zoom, len(rows) * zoom
        lines = (b"\0" + b"".join(table[min(255, max(0, int((v - low) * scale)))] for v in row) for row in rows)
        packed = zlib.compress(b"".join(line * zoom for line in lines), 9)

        def part(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        self.png = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", self.wide, self.high, 8, 2, 0, 0, 0)) + part(b"IDAT", packed) + part(b"IEND", b"")

    def _repr_png_(self):
        return self.png

    def __repr__(self):
        return f"<a picture of {self.wide} x {self.high}>"


def side_by_side(pictures, gap=2, blank=0.0):
    """Several pictures (rows of numbers, all of one height) as one."""
    pictures = [p.tolist() if hasattr(p, "tolist") else p for p in pictures]
    return [[v for k, p in enumerate(pictures) for v in ([blank] * gap if k else []) + list(p[y])] for y in range(len(pictures[0]))]


def curve(values, wide=640, high=200, colors=GRAY):
    """A line through the values as a picture."""
    low, top = min(values), max(values)
    def height(x):                          # between two values, straight from one to the other
        at = x * (len(values) - 1) / (wide - 1)
        k = min(int(at), len(values) - 2)
        return values[k] + (values[k + 1] - values[k]) * (at - k)
    at = [round((top - height(x)) / ((top - low) or 1) * (high - 9)) + 4 for x in range(wide)]
    rows = [[0.0] * wide for _ in range(high)]
    for x in range(wide):
        a, b = sorted((at[x], at[x - 1] if x else at[x]))
        for y in range(a - 1, b + 2):
            rows[y][x] = 1.0
    return Picture(rows, colors=colors, low=0, high=1)
