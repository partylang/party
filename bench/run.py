#!/usr/bin/env python3
"""Performance tests: every program in this directory is run under CPython and
as a Party binary. Reports the best wall-clock time of several runs, the peak
memory, and checks that both printed the same thing.

    python3 bench/run.py              all benchmarks
    python3 bench/run.py fib dicts    only these
    python3 bench/run.py --runs 5
"""
import argparse
import glob
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def measure(cmd, runs):
    """(best seconds, stdout) over several runs. One extra run comes first
    and does not count: macOS checks a new binary the first time it starts."""
    best, out = None, ""
    for i in range(runs + 1):
        start = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - start
        if r.returncode != 0:
            raise RuntimeError(f"exit status {r.returncode}: {r.stderr.strip()[-200:]}")
        if i > 0:
            best = elapsed if best is None else min(best, elapsed)
        out = r.stdout
    return best, out


def peak_memory(cmd):
    """Peak resident set size in MB, from /usr/bin/time -l."""
    r = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "maximum resident set size" in line:
            return int(line.split()[0]) / (1024 * 1024)
    return 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="benchmarks to run (default: all)")
    ap.add_argument("--runs", type=int, default=3, help="runs per program; the best time counts")
    ap.add_argument("--json", help="also write the results to this file")
    args = ap.parse_args()
    names = args.names or sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(HERE, "*.py"))
                                 if os.path.basename(p) != "run.py")
    print(f"{'benchmark':15} {'CPython':>9} {'Party':>9} {'speedup':>8} {'CPython MB':>11} {'Party MB':>8}  output")
    ratios, rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            src = os.path.join(HERE, name + ".py")
            exe = os.path.join(tmp, name)
            build = subprocess.run([sys.executable, "-m", "party", "--strict", src, "-o", exe], capture_output=True,
                                   text=True, env=dict(os.environ, PYTHONPATH=ROOT))
            if build.returncode:
                print(f"{name:15} does not compile: {build.stderr.strip()}")
                continue
            try:
                py_time, py_out = measure([sys.executable, src], args.runs)
                pa_time, pa_out = measure([exe], args.runs)
            except RuntimeError as e:
                print(f"{name:15} failed: {e}")
                continue
            py_mem, pa_mem = peak_memory([sys.executable, src]), peak_memory([exe])
            ratios.append(py_time / pa_time)
            rows.append({"name": name, "what": open(src).read().split('"""')[1].strip().rstrip("."),
                         "cpython_seconds": round(py_time, 4), "party_seconds": round(pa_time, 4),
                         "speedup": round(py_time / pa_time, 2), "cpython_mb": round(py_mem, 1),
                         "party_mb": round(pa_mem, 1), "same_output": py_out == pa_out})
            same = "same" if py_out == pa_out else "DIFFERENT"
            print(f"{name:15} {py_time:8.3f}s {pa_time:8.3f}s {py_time / pa_time:7.1f}x {py_mem:11.1f} {pa_mem:8.1f}  {same}")
    if ratios:
        product = 1.0
        for r in ratios:
            product *= r
        print(f"\ngeometric mean speedup over {len(ratios)} benchmarks: {product ** (1 / len(ratios)):.1f}x")
        if args.json:
            with open(args.json, "w") as f:
                json.dump({"python": platform.python_version(), "machine": platform.machine(),
                           "system": f"{platform.system()} {platform.release()}", "runs": args.runs,
                           "geometric_mean": round(product ** (1 / len(ratios)), 2), "benchmarks": rows}, f, indent=2)
                f.write("\n")


if __name__ == "__main__":
    main()
