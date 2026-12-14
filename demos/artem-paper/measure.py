#!/usr/bin/env python3
"""Run every experiment of vmg.py under CPython and as a Party binary, check
that both print the same, and time them.

    python3 measure.py            # writes results.json, output.txt and build/points/
    python3 measure.py --runs 5
    python3 measure.py --out DIR  # write results.json and output.txt to DIR instead

Times are whole-process wall-clock times; the best of the runs counts.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXPERIMENTS = ["deficit", "retrain", "checkpoint", "rule", "samplers", "guided"]


def best(cmd, runs):
    """(best seconds, stdout) over several runs."""
    seconds, out = None, ""
    for _ in range(runs):
        start = time.perf_counter()
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
        elapsed = time.perf_counter() - start
        if done.returncode != 0:
            sys.exit(f"{' '.join(cmd)} failed:\n{done.stderr[-400:]}")
        seconds = elapsed if seconds is None else min(seconds, elapsed)
        out = done.stdout
    return seconds, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=3, help="runs of the binary per experiment (CPython gets one fewer)")
    ap.add_argument("--out", default=HERE, help="where results.json and output.txt go (default: this folder)")
    args = ap.parse_args()
    os.makedirs(os.path.join(HERE, "build", "points"), exist_ok=True)
    binary = os.path.join(HERE, "build", "vmg")
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    start = time.perf_counter()
    built = subprocess.run([sys.executable, "-m", "party", "--strict", "vmg.py", "-o", binary], cwd=HERE, env=env,
                           capture_output=True, text=True)
    if built.returncode != 0:
        sys.exit("party could not compile vmg.py:\n" + built.stderr)
    compile_seconds = time.perf_counter() - start
    subprocess.run([binary, "deficit"], capture_output=True)      # macOS checks a new binary on its first start

    rows, outputs = [], []
    print(f"{'experiment':12} {'CPython':>9} {'Party':>9} {'speedup':>8}  output")
    for name in EXPERIMENTS:
        py_seconds, py_out = best([sys.executable, "vmg.py", name], max(args.runs - 1, 1))
        pa_seconds, pa_out = best([binary, name], args.runs)
        same = py_out == pa_out
        rows.append({"name": name, "cpython_seconds": round(py_seconds, 3), "party_seconds": round(pa_seconds, 3),
                     "speedup": round(py_seconds / pa_seconds, 2), "same_output": same})
        outputs.append(pa_out)
        print(f"{name:12} {py_seconds:8.2f}s {pa_seconds:8.2f}s {py_seconds / pa_seconds:7.1f}x  "
              f"{'same' if same else 'DIFFERENT'}")
    py_total = sum(r["cpython_seconds"] for r in rows)
    pa_total = sum(r["party_seconds"] for r in rows)
    print(f"{'all six':12} {py_total:8.2f}s {pa_total:8.2f}s {py_total / pa_total:7.1f}x")
    print(f"compiling vmg.py took {compile_seconds:.2f}s; the binary is {os.path.getsize(binary) // 1024} KB")

    subprocess.run([binary, "retrain", "samplers", "--points", os.path.join("build", "points")], cwd=HERE,
                   capture_output=True, check=True)
    with open(os.path.join(args.out, "output.txt"), "w") as f:
        f.write("".join(outputs))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"python": platform.python_version(), "machine": platform.machine(),
                   "compile_seconds": round(compile_seconds, 2), "binary_kb": os.path.getsize(binary) // 1024,
                   "total": {"cpython_seconds": round(py_total, 2), "party_seconds": round(pa_total, 2),
                             "speedup": round(py_total / pa_total, 2)},
                   "experiments": rows}, f, indent=1)
        f.write("\n")
    if not all(r["same_output"] for r in rows):
        sys.exit("the outputs differ")


if __name__ == "__main__":
    main()
