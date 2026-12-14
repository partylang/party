#!/usr/bin/env python3
"""Every evaluation of Party, with one command.

    python3 evals/run.py                  all of them (about four minutes)
    python3 evals/run.py --quick          without the speed measurements (about two minutes)
    python3 evals/run.py tests bench      only these
    python3 evals/run.py --list           what there is
    python3 evals/run.py --setup          first make demos/.venv, which three of them need

Each evaluation is a script that lives next to what it measures; this runs
them, reads their results, prints one summary and writes evals/results.json.
The exit status is 1 if any of them failed.
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VENV_PYTHON = os.path.join(ROOT, "demos", ".venv", "bin", "python")
NEEDS_VENV = "needs demos/.venv with the web frameworks: run with --setup once"


class Skip(Exception):
    """This evaluation cannot run here; the message says what it needs."""


class Fail(Exception):
    """This evaluation ran and did not pass."""


def run(cmd, cwd=ROOT, env=None, check=False):
    full = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    full.update(env or {})
    done = subprocess.run(cmd, cwd=cwd, env=full, capture_output=True, text=True)
    if check and done.returncode != 0:
        raise Fail(f"{' '.join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd)} "
                   f"exited with {done.returncode}: {(done.stderr or done.stdout).strip()[-300:]}")
    return done


def venv_python():
    if not os.path.exists(VENV_PYTHON):
        raise Skip(NEEDS_VENV)
    return VENV_PYTHON


# ---- correctness ------------------------------------------------------------

def tests():
    """Programs compiled by Party print what CPython prints, and free their memory"""
    done = run([sys.executable, "tests/run.py"])
    lines = [line for line in done.stdout.splitlines() if line.startswith(("ok ", "FAIL"))]
    passed = sum(line.startswith("ok ") for line in lines)
    result = {"passed": passed, "total": len(lines), "headline": f"{passed} of {len(lines)} programs"}
    if done.returncode != 0 or passed != len(lines) or not lines:
        failed = [line.split()[1] for line in lines if line.startswith("FAIL")]
        raise Fail(f"{passed} of {len(lines)} programs; failing: {', '.join(failed) or done.stderr.strip()[-200:]}")
    return result


def accelerator():
    """Compiled functions called from CPython agree with the Python functions"""
    done = run([sys.executable, "tests/accel/run.py"])
    found = re.search(r"(\d+) of (\d+) checks passed", done.stdout)
    if not found:
        raise Fail("no result line: " + (done.stderr or done.stdout).strip()[-300:])
    passed, total = int(found.group(1)), int(found.group(2))
    if passed != total or done.returncode != 0:
        raise Fail(f"{passed} of {total} checks; " + " | ".join(l for l in done.stdout.splitlines() if l.startswith("FAIL"))[:300])
    return {"passed": passed, "total": total, "headline": f"{passed} of {total} checks"}


def frameworks():
    """Flask, Django and FastAPI apps built as one binary print what python prints"""
    python = venv_python()
    passed, rows = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("flask", "django", "fastapi"):
            app = os.path.join(ROOT, "demos", name, "app.py")
            binary = os.path.join(tmp, name)
            run([python, "-m", "party", "--hybrid", app, "-o", binary], check=True)
            want = run([python, app], cwd=tmp, check=True).stdout
            got = run([binary], cwd=tmp, check=True).stdout
            # the Flask demo reports which engine ran each function: that is the one intended difference
            same = got.replace("compiled by Party", "python") == want and want.strip() != ""
            compiled = got.count("compiled by Party") > 0
            rows.append({"name": name, "same_output": same, "functions_compiled": compiled})
            passed += same
    if passed != len(rows) or not rows[0]["functions_compiled"]:
        raise Fail(f"{passed} of {len(rows)} apps print the same; Flask functions compiled: {rows[0]['functions_compiled']}")
    return {"passed": passed, "total": len(rows), "apps": rows,
            "headline": f"{passed} of {len(rows)} apps identical; Flask's functions compiled"}


# ---- coverage ---------------------------------------------------------------

def conformance():
    """How much of Python's syntax and standard library compiles"""
    done = run([sys.executable, "tests/conformance.py"], check=True)
    numbers = {}
    for key, pattern in (("statements", r"statements: (\d+) of (\d+)"), ("expressions", r"expressions: (\d+) of (\d+)"),
                         ("library_modules", r"with a Party version: (\d+) of (\d+)"),
                         ("stdlib_files", r"standard library \([^)]*\): (\d+) of (\d+)")):
        found = re.search(pattern, done.stdout)
        if not found:
            raise Fail(f"no '{key}' line in the output of tests/conformance.py")
        numbers[key] = [int(found.group(1)), int(found.group(2))]
    numbers["headline"] = (f"statements {numbers['statements'][0]}/{numbers['statements'][1]}, "
                           f"expressions {numbers['expressions'][0]}/{numbers['expressions'][1]}, "
                           f"stdlib files {numbers['stdlib_files'][0]}/{numbers['stdlib_files'][1]}")
    return numbers


def cpython():
    """CPython's own test suite: its language tests run by a Party binary, and syntax kinds by usage"""
    done = run([sys.executable, os.path.join("tests", "cpython", "suite.py")])
    line = [l for l in done.stdout.splitlines() if l.startswith("RESULT ")]
    if not line:
        raise Fail("no result: " + (done.stderr or done.stdout).strip()[-300:])
    data = json.loads(line[-1][7:])
    share = 100 * data["syntax_compiled"] / data["syntax_total"]
    data["headline"] = (f"{data['same']} of {data['modules']} test modules same as python ({data['tests']} tests); "
                        f"{share:.2f}% of syntax by usage compiles")
    if data["same"] != data["modules"]:
        raise Fail(data["headline"] + "; different: " + ", ".join(data["different"]))
    return data


# ---- speed ------------------------------------------------------------------

def bench():
    """13 benchmark programs: compiled binary against CPython"""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "bench.json")
        run([sys.executable, "bench/run.py", "--json", out], check=True)
        with open(out) as f:
            data = json.load(f)
    rows = data["benchmarks"]
    different = [r["name"] for r in rows if not r["same_output"]]
    if different or len(rows) < 13:
        raise Fail(f"{len(rows)} benchmarks ran; different output: {', '.join(different) or 'none'}")
    speedups = sorted(r["speedup"] for r in rows)
    return {"geometric_mean": data["geometric_mean"], "slowest": speedups[0], "fastest": speedups[-1],
            "benchmarks": {r["name"]: r["speedup"] for r in rows},
            "headline": f"{data['geometric_mean']:.1f}x mean ({speedups[0]:.1f}x to {speedups[-1]:.1f}x), same output"}


def paper():
    """A research paper's experiments (demos/artem-paper): compiled against CPython"""
    with tempfile.TemporaryDirectory() as tmp:
        run([sys.executable, os.path.join("demos", "artem-paper", "measure.py"), "--out", tmp], check=True)
        with open(os.path.join(tmp, "results.json")) as f:
            data = json.load(f)
    if not all(r["same_output"] for r in data["experiments"]):
        raise Fail("the binary and CPython printed different numbers")
    total = data["total"]
    return {"cpython_seconds": total["cpython_seconds"], "party_seconds": total["party_seconds"],
            "speedup": total["speedup"], "experiments": {r["name"]: r["speedup"] for r in data["experiments"]},
            "headline": f"{total['speedup']:.1f}x ({total['cpython_seconds']:.1f} s to {total['party_seconds']:.1f} s), same output"}


def shop():
    """A FastAPI + SQLite service over HTTP (demos/shop): analytics in Python against compiled"""
    done = run([venv_python(), os.path.join("demos", "shop", "measure.py")], check=True)
    slow = re.search(r"report endpoint, Python analytics:\s+([\d.]+) ms", done.stdout)
    fast = re.search(r"report endpoint, compiled analytics:\s+([\d.]+) ms \(([\d.]+)x faster\)", done.stdout)
    if not slow or not fast:
        raise Fail("no summary in the output of demos/shop/measure.py")
    return {"python_ms": float(slow.group(1)), "compiled_ms": float(fast.group(1)), "speedup": float(fast.group(2)),
            "headline": f"report endpoint {slow.group(1)} ms to {fast.group(1)} ms ({fast.group(2)}x)"}


EVALS = [("tests", "correctness", tests), ("accelerator", "correctness", accelerator),
         ("frameworks", "correctness", frameworks), ("conformance", "coverage", conformance),
         ("cpython", "coverage", cpython),
         ("bench", "speed", bench), ("paper", "speed", paper), ("shop", "speed", shop)]


def setup():
    """Make demos/.venv with the web frameworks and this copy of Party in it."""
    if not os.path.exists(VENV_PYTHON):
        print("making demos/.venv ...")
        subprocess.run([sys.executable, "-m", "venv", os.path.dirname(os.path.dirname(VENV_PYTHON))], check=True)
        subprocess.run([VENV_PYTHON, "-m", "pip", "install", "--quiet", "-r",
                        os.path.join(ROOT, "demos", "requirements.txt"), "-e", ROOT], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="evaluations to run (default: all)")
    ap.add_argument("--quick", action="store_true", help="skip the speed measurements")
    ap.add_argument("--list", action="store_true", help="list the evaluations and stop")
    ap.add_argument("--setup", action="store_true", help="make demos/.venv first if it is missing")
    args = ap.parse_args()
    known = [name for name, _, _ in EVALS]
    if args.list:
        for name, kind, fn in EVALS:
            print(f"{name:12} {kind:12} {fn.__doc__}")
        return
    for name in args.names:
        if name not in known:
            sys.exit(f"evals: unknown evaluation '{name}' (one of: {', '.join(known)})")
    if args.setup:
        setup()
    chosen = [e for e in EVALS if (e[0] in args.names if args.names else not (args.quick and e[1] == "speed"))]

    results, failed = {}, 0
    print(f"Party evaluations on Python {platform.python_version()}, {platform.machine()} {platform.system()}\n")
    for name, kind, fn in chosen:
        if sys.stdout.isatty():
            print(f"  {name:12} ...", end="", flush=True)
        start = time.perf_counter()
        try:
            result = dict(fn(), status="pass")
        except Skip as e:
            result = {"status": "skipped", "headline": str(e)}
        except Fail as e:
            result = {"status": "fail", "headline": str(e)}
            failed += 1
        result.update(kind=kind, seconds=round(time.perf_counter() - start, 1), what=fn.__doc__)
        results[name] = result
        mark = {"pass": "ok     ", "fail": "FAIL   ", "skipped": "skipped"}[result["status"]]
        print(f"{chr(13) if sys.stdout.isatty() else ''}  {name:12} {mark}  {result['headline']}   ({result['seconds']:.0f} s)", flush=True)

    ran = [r for r in results.values() if r["status"] != "skipped"]
    print(f"\n{len(ran) - failed} of {len(ran)} passed" + (f", {len(results) - len(ran)} skipped" if len(ran) < len(results) else ""))
    if not args.names and not args.quick:       # a full run is the record
        with open(os.path.join(HERE, "results.json"), "w") as f:
            json.dump({"python": platform.python_version(), "machine": platform.machine(),
                       "system": f"{platform.system()} {platform.release()}", "evaluations": results}, f, indent=1)
            f.write("\n")
        print("wrote evals/results.json")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
