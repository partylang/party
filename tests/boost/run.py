#!/usr/bin/env python3
"""Tests for party.boost: a program run with `python -m party.boost` must print
what it prints on plain Python, with the functions Party can compile in the
project's modules compiled, in the program and in the processes it starts.

    python3 tests/boost/run.py
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROJECT = os.path.join(HERE, "project")
failures = checks = 0


def check(ok, label, detail=""):
    global failures, checks
    checks += 1
    failures += not ok
    print("ok  " if ok else "FAIL", label)
    if not ok and detail:
        print("    ", str(detail)[:1500])


def run(args, boosted, cwd=PROJECT, more=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PARTY_BOOST")}
    env["PYTHONPATH"] = ROOT + (os.pathsep + more if more else "")
    env["PARTY_BOOST_CACHE"] = CACHE
    cmd = [sys.executable] + (["-m", "party.boost"] if boosted else []) + args
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout, r.stderr


CACHE = tempfile.mkdtemp(prefix="party-boost-test-")
plain = run(["main.py", "one", "two words"], False)
first = run(["main.py", "one", "two words"], True)
check(plain[0] == 0 and "guarded: False" in plain[1] and "in a worker: (216, False)" in plain[1], "the program runs on plain Python", plain)
check(first[0] == 0, "it runs boosted", first)
same = first[1].replace("guarded: True", "guarded: False").replace("(216, True)", "(216, False)")
check(same == plain[1], "it prints the same, arguments and __main__ included", (plain[1], first[1]))
check("guarded: True" in first[1], "a function of an imported module is compiled")
check("in a worker: (216, True)" in first[1], "a process the program starts is boosted too")
reports = [line for line in first[2].splitlines() if line.startswith("[party] ")]
check(any(line.startswith("[party] shop/pricing.py: compiled busiest, collatz") for line in reports), "what was compiled is reported on stderr", first[2])
check(not any("views.py" in line for line in reports), "a module Party can do nothing for is passed over in silence", reports)

second = run(["main.py", "one", "two words"], True)
check(second[1] == first[1], "a second run prints the same, from the libraries kept by the first", second)
libraries = [name for _, _, names in os.walk(CACHE) for name in names if name.endswith(".dylib") or name.endswith(".so")]
check(len(libraries) == 1, "one library was built, and kept", libraries)

failing = run(["main.py", "fail"], True)
check(failing[0] == 3, "the program's exit code is the exit code", failing[0])

# a module outside the project is left alone, unless --root makes the project larger
outside = os.path.join(HERE, "outside")
driver = os.path.join(tempfile.mkdtemp(), "driver.py")
with open(driver, "w") as f:
    f.write("import helper\nprint(helper.total(1000), hasattr(helper.total, '__wrapped__'))\n")
alone = run([driver], True, more=outside)
check(alone[0] == 0 and alone[1] == "499500 False\n", "a module outside the project is left alone", alone)
wide = run(["--root", outside, driver], True, more=outside)
check(wide[0] == 0 and wide[1] == "499500 True\n", "--root says what the project is", wide)

# a sitecustomize of the user's own still runs
theirs = tempfile.mkdtemp()
with open(os.path.join(theirs, "sitecustomize.py"), "w") as f:
    f.write("import builtins\nbuiltins.THEIRS = 'still here'\n")
with open(os.path.join(theirs, "prog.py"), "w") as f:
    f.write("import multiprocessing\n\ndef see(_):\n    return THEIRS\n\nif __name__ == '__main__':\n    print(THEIRS)\n"
            "    with multiprocessing.get_context('spawn').Pool(1) as pool:\n        print(pool.apply(see, (0,)))\n")
kept = run([os.path.join(theirs, "prog.py")], True, cwd=theirs, more=theirs)
check(kept[0] == 0 and kept[1] == "still here\nstill here\n", "the user's own sitecustomize still runs, in the program and in what it starts", kept)

usage = run([], True)
check(usage[0] == 2 and "usage:" in usage[2], "no program: a usage line and exit code 2", usage)
missing = run(["nothing_here.py"], True)
check(missing[0] == 2 and "no such file" in missing[2], "a file that is not there is said to be missing", missing)

print(f"{checks - failures} of {checks} checks passed")
sys.exit(1 if failures else 0)
