#!/usr/bin/env python3
"""Nests of loops that are matrix products run on Accelerate, unless --exact
asks for Python's floats to the last bit. Every program here must print what
Python prints either way (they round what they print), and must hold exactly
as many calls to cblas_dgemm as it says, and none with --exact."""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ENV = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
PARTY = [sys.executable, "-m", "party", "--strict"]
failures = 0


def check(ok, what, detail=""):
    global failures
    failures += not ok
    print("ok  " if ok else "FAIL", what)
    if not ok and detail:
        print(detail)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    return r.returncode, r.stdout, r.stderr


for name in sorted(f for f in os.listdir(HERE) if f.endswith(".py") and f != "run.py"):
    path = os.path.join(HERE, name)
    with open(path) as f:
        source = f.read()
    expected = sum(2 if "(twice)" in line else 1 for line in source.splitlines() if "FAST" in line and '"""' in line)
    want = run([sys.executable, path])
    with tempfile.TemporaryDirectory() as tmp:
        for mode, more in (("as party builds it", []), ("--exact", ["--exact"])):
            binary = os.path.join(tmp, "program")
            built = run(PARTY + more + [path, "-o", binary])
            check(built[0] == 0, f"{name} {mode}: builds", built[2])
            if built[0]:
                continue
            got = run([binary])
            check(got[:2] == want[:2], f"{name} {mode}: prints what Python prints",
                  "\n".join(f"  {a!r}\n  {b!r}" for a, b in zip(want[1].splitlines(), got[1].splitlines()) if a != b)[:1500] + got[2][-500:])
            asm = run(PARTY + more + ["-S", "-o", "-", path])[1]
            calls = len(re.findall(r"bl _cblas_dgemm", asm))
            check(calls == (0 if more else expected), f"{name} {mode}: {calls} calls to cblas_dgemm", f"expected {0 if more else expected}")
print(f"{failures} failed" if failures else "all passed")
sys.exit(1 if failures else 0)
