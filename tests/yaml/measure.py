"""How fast party.yaml is next to PyYAML, as it comes and over libyaml: the best of several runs, in milliseconds.

    python tests/yaml/measure.py            a Python that has PyYAML with libyaml
"""
import io
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import yaml as R

import party.yaml as M

NOTE = "some longer text here that goes on and on for a while so that it has to be folded somewhere"
DATA = {"services": [{"name": f"svc-{i}", "port": 8000 + i, "ratio": i / 7, "on": i % 2 == 0, "tags": ["alpha", "beta", f"t{i}"], "env": {"PATH": "/usr/bin:/bin", "NOTE": NOTE, "N": None}}
                     for i in range(400)]}
SMALL = "name: web\nport: 8080\ntags: [a, b]\n"
BIG, FLOW = R.safe_dump(DATA), R.safe_dump(DATA, default_flow_style=True)
TAGGED = BIG.replace("ratio: ", "ratio: !r ")


class Thing:
    def __init__(self, i):
        self.a, self.b = i, [i, str(i)]


THINGS = [Thing(i) for i in range(500)]
own, kept = {}, {}
for Y in (R, M):
    for c in (False, True):
        class Own(Y.CSafeLoader if c else Y.SafeLoader):
            pass
        Own.add_constructor("!r", lambda loader, node: float(loader.construct_scalar(node)))
        own[Y, c] = Own
    kept[Y] = Y.compose(BIG), list(Y.parse(BIG))
file = tempfile.NamedTemporaryFile("w", suffix=".yaml")
file.write(BIG)
file.flush()


def loader(Y, c):
    return Y.CSafeLoader if c else Y.SafeLoader


def dumper(Y, c):
    return Y.CSafeDumper if c else Y.SafeDumper


ROWS = {
    "load, 3 lines": lambda Y, c: Y.load(SMALL, loader(Y, c)),
    "load, 100 KB": lambda Y, c: Y.load(BIG, loader(Y, c)),
    "load, 100 KB in brackets": lambda Y, c: Y.load(FLOW, loader(Y, c)),
    "load from a file": lambda Y, c: Y.load(open(file.name), loader(Y, c)),
    "load with a tag of one's own": lambda Y, c: Y.load(TAGGED, own[Y, c]),
    "dump, 3 lines": lambda Y, c: Y.dump({"name": "web", "port": 8080, "tags": ["a", "b"]}, Dumper=dumper(Y, c)),
    "dump, 100 KB": lambda Y, c: Y.dump(DATA, Dumper=dumper(Y, c)),
    "dump to a file": lambda Y, c: Y.dump(DATA, io.StringIO(), Dumper=dumper(Y, c)),
    "dump 500 objects of a class": lambda Y, c: Y.dump(THINGS, Dumper=Y.CDumper if c else Y.Dumper),
    "compose": lambda Y, c: Y.compose(BIG, loader(Y, c)),
    "parse": lambda Y, c: list(Y.parse(BIG, loader(Y, c))),
    "scan": lambda Y, c: list(Y.scan(BIG, loader(Y, c))),
    "serialize": lambda Y, c: Y.serialize(kept[Y][0], Dumper=dumper(Y, c)),
    "emit": lambda Y, c: Y.emit(kept[Y][1], Dumper=dumper(Y, c)),
}


def best(f, *args):
    times, until = [], time.perf_counter() + .25
    while len(times) < 5 or time.perf_counter() < until:
        start = time.perf_counter()
        f(*args)
        times.append(time.perf_counter() - start)
    return min(times) * 1e3


print(f"{'':30}{'PyYAML':>10}{'libyaml':>10}{'party':>10}")
for name, f in ROWS.items():
    a, b, c = best(f, R, False), best(f, R, True), min(best(f, M, False), best(f, M, False))
    print(f"{name:30}{a:10.3f}{b:10.3f}{c:10.3f}   {a / c:6.1f}x {b / c:6.1f}x")
