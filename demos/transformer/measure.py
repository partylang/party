#!/usr/bin/env python3
"""Times gpt.py on CPython and as a Party binary, and writes results.json.
The binary `party` makes runs its matrix products on Accelerate: it must print
the same losses as CPython, to the four decimals shown. The one `party --exact`
makes takes every sum in Python's order: it must print exactly what CPython
prints. With --torch PYTHON it also times torch_gpt.py on that Python (one
that has PyTorch), as a reference.

    python3 measure.py [--torch path/to/python] [--runs 3]
    python3 measure.py --text data/tiny_shakespeare.txt --runs 1      # after fetch.py; results-text.json
"""
import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def run(cmd, env=None):
    """Runs it; returns what it printed and the two times it reported on stderr."""
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, env=env)
    if r.returncode != 0:
        sys.exit(f"{' '.join(cmd)} failed:\n{r.stderr[-2000:]}")
    times = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(training|writing):\s+([\d.]+) s", r.stderr, re.M)}
    return r.stdout, times


def median_of(cmd, runs, env=None):
    outs, train, write = set(), [], []
    for _ in range(runs):
        out, times = run(cmd, env)
        outs.add(out)
        train.append(times["training"])
        write.append(times["writing"])
    if len(outs) != 1:
        sys.exit(f"{' '.join(cmd)} did not print the same on every run")
    return outs.pop(), statistics.median(train), statistics.median(write)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", help="a Python that has PyTorch, to time torch_gpt.py as a reference")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--text", help="a text file for the model to learn, in place of the sentences in gpt.py")
    ap.add_argument("--steps", help="training steps, with --text")
    args = ap.parse_args()
    more = ([args.text] if args.text else []) + ([args.steps] if args.text and args.steps else [])
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))

    with tempfile.TemporaryDirectory() as tmp:
        binary = os.path.join(tmp, "gpt")
        built = subprocess.run([sys.executable, "-m", "party", "--strict", "--exact", "gpt.py", "-o", binary], capture_output=True, text=True, cwd=HERE, env=env)
        if built.returncode != 0:
            sys.exit("Party could not compile gpt.py to assembly:\n" + built.stderr)
        party_out, party_train, party_write = median_of([binary] + more, args.runs)
        quick = os.path.join(tmp, "gpt-fast")
        built = subprocess.run([sys.executable, "-m", "party", "--strict", "gpt.py", "-o", quick], capture_output=True, text=True, cwd=HERE, env=env)
        if built.returncode != 0:
            sys.exit("Party could not compile gpt.py to assembly:\n" + built.stderr)
        fast_out, fast_train, fast_write = median_of([quick] + more, args.runs)
        python_out, python_train, python_write = median_of([sys.executable, "gpt.py"] + more, args.runs)
    same = party_out == python_out
    losses = lambda out: [line for line in out.splitlines() if "loss" in line]
    fast_same = losses(fast_out) == losses(party_out)
    rows = [("CPython " + platform.python_version(), python_train, python_write), ("Party", fast_train, fast_write),
            ("Party --exact", party_train, party_write)]
    result = {"python": platform.python_version(), "same_output": same, "runs": args.runs,
              "training": {"plain": python_train, "party": party_train}, "writing": {"plain": python_write, "party": party_write},
              "fast": {"training": fast_train, "writing": fast_write, "same_losses": fast_same, "same_text": fast_out == party_out},
              "text_file": os.path.basename(args.text) if args.text else None, "output": party_out}
    if args.torch:
        out, train, write = median_of([args.torch, "torch_gpt.py"] + more, args.runs)
        rows.append((out.splitlines()[0].split(", in ")[1].split(" on ")[0], train, write))
        result["torch"] = {"version": rows[-1][0], "threads": int(out.splitlines()[0].split(" on ")[1].split()[0]), "training": train, "writing": write}

    print(party_out)
    print(f"{'':16} {'training':>10} {'writing':>10}")
    for name, train, write in rows:
        print(f"{name:16} {train:9.3f}s {write:9.3f}s")
    print(f"{'Party is':16} {python_train / fast_train:9.1f}x {python_write / fast_write:9.1f}x   faster than CPython")
    print(f"{'with --exact':16} {python_train / party_train:9.1f}x {python_write / party_write:9.1f}x")
    print("Party prints the same losses as CPython:", "yes" if fast_same else "NO", "| the same text:", "yes" if fast_out == party_out else "no")
    print("party --exact prints exactly what CPython prints:", "yes" if same else "NO")
    with open(os.path.join(HERE, "results-text.json" if args.text else "results.json"), "w") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    sys.exit(0 if same and fast_same else 1)


if __name__ == "__main__":
    main()
