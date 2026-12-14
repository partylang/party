#!/usr/bin/env python3
"""Differential tests: every program must behave the same under CPython and Party."""
import glob
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTY = [sys.executable, "-m", "party"]
STRICT = PARTY + ["--strict"]     # these programs must compile to assembly, or fail as the test expects
ENV = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    return r.returncode, r.stdout, r.stderr


failures = 0


def report(ok, path, detail):
    global failures
    failures += not ok
    print("ok  " if ok else "FAIL", os.path.relpath(path, ROOT))
    if not ok:
        print(detail)


programs = sorted(glob.glob(os.path.join(ROOT, "examples", "*.py"))
                  + glob.glob(os.path.join(ROOT, "tests", "programs", "*.py")))
for path in programs:
    want_code, want_out, _ = run([sys.executable, path])
    # --leak-check also makes the program fail if it did not free its memory
    # ... except where exceptions are used: frames an exception passes through are not cleaned up
    with open(path) as f:
        leaks = "try:" in f.read()
    code, out, err = run(STRICT + ["--run", path] + ([] if leaks else ["--leak-check"]))
    report((code, out) == (want_code, want_out), path,
           f"  CPython: exit {want_code}\n{want_out}\n  Party: exit {code}\n{out}{err}")

# Behaviour that deliberately differs from CPython; expectations are in the header.
for path in sorted(glob.glob(os.path.join(ROOT, "tests", "party_only", "*.py"))):
    want = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("# "):
                break
            key, _, value = line[2:].partition(":")
            want[key] = value.strip()
    code, out, err = run(STRICT + ["--run", "--leak-check", path])
    ok = code == int(want["exit"]) and want["stderr"] in err and out.strip() == want.get("stdout", "")
    report(ok, path, f"  expected {want}\n  got exit {code}\n{out}{err}")

# Programs outside what Party compiles: --hybrid builds a binary that runs them on CPython.
sys.path.insert(0, ROOT)
from party import hybrid  # noqa: E402

for path in sorted(glob.glob(os.path.join(ROOT, "tests", "hybrid", "*.py"))):
    if hybrid.library() is None:
        print("skip", os.path.relpath(path, ROOT), "(this Python is not built as a shared library)")
        continue
    exe = os.path.join(tempfile.mkdtemp(), "hybrid_test")
    code, out, err = run(PARTY + ["--hybrid", path, "-o", exe])
    built = code == 0 and "will run on CPython" in err
    if os.path.basename(path) == "auto.py":     # exactly these functions must have been compiled
        built = built and err.strip().endswith(
            "fit: caesar, count_primes, fib, mean_distance, power_sum, running_total, scaled")
    want_code, want_out, _ = run([sys.executable, path, "one", "two words"])
    code, out, err = run([exe, "one", "two words"]) if built else (code, out, err)
    report(built and (code, out) == (want_code, want_out), path,
           f"  CPython: exit {want_code}\n{want_out}\n  hybrid binary: exit {code}\n{out}{err}")

# ... and a program Party does compile stays pure assembly even with --hybrid.
if hybrid.library() is not None:
    path = os.path.join(ROOT, "examples", "inventory.py")
    code, out, err = run(PARTY + ["--hybrid", "-S", "-o", "-", path])
    report(code == 0 and "Py_BytesMain" not in out and err == "", path + " (--hybrid, stays native)", err)

for path in sorted(glob.glob(os.path.join(ROOT, "tests", "errors", "*.py"))):
    with open(path) as f:
        want = f.readline().removeprefix("# error:").strip()
    code, out, err = run(STRICT + ["-S", "-o", "-", path])
    report(code != 0 and want in err, path,
           f"  expected a compile error containing: {want}\n  got exit {code}: {err}")

sys.exit(1 if failures else 0)
