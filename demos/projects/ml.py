#!/usr/bin/env python3
"""Speed of the machine-learning programs here, on plain Python and boosted
(`python -m party.boost`), stage by stage.

    python3 demos/projects/ml.py                    all of them, on the Python that runs this
    python3 demos/projects/ml.py --python 3.14      on another Python
    python3 demos/projects/ml.py --only torch       the ones whose name contains this

Every program says on stderr how long each of its stages took: the stages
that are a framework's own work (scikit-learn fitting, PyTorch predicting,
MLX training) and the stages that are plain Python loops. Each program is run
once plain and once boosted without being timed (the first boosted run is
when Party compiles), then several times each, in turns. The times are
medians. Both ways must print the same, or this stops.

The virtual environments are the ones matrix.py makes, under .venvs/.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import matrix

HERE = os.path.dirname(os.path.abspath(__file__))

PROGRAMS = [
    dict(name="NumPy: three models written as classes", folder="class_models", file="train.py", args=["30000", "120", "20000"], packages=["numpy"]),
    dict(name="transformers: sampling, tagging, aligning", folder="hf_decode", file="run.py", args=["48", "24", "400"], packages=["transformers", "torch", "numpy"]),
    dict(name="scikit-learn: a classifier's report", folder="sklearn_report", file="report.py", args=["200000"], packages=["scikit-learn"]),
    dict(name="PyTorch: scoring a sequence model", folder="torch_wer", file="score.py", args=["300", "600"], packages=["torch", "numpy"]),
    dict(name="NumPy: Q-learning", folder="numpy_qlearning", file="train.py", args=["60000", "24"], packages=["numpy"]),
    dict(name="MLX: a character model", folder="mlx_chars", file="train.py", args=["1500000", "300"], packages=["mlx", "numpy"]),
    dict(name="PyTorch: training on made data", folder="torch_train", file="train.py", args=["320", "240", "30"], packages=["torch"]),
]


def run(python, program, env, boosted):
    """One run: (what it printed, {stage: seconds}, seconds for the whole run, what Party reported)."""
    began = time.perf_counter()
    done = subprocess.run(matrix.command(python, program, program["args"], boosted), cwd=os.path.join(HERE, program["folder"]),
                          env=env, capture_output=True, text=True, timeout=900)
    whole = time.perf_counter() - began
    if done.returncode != 0:
        raise SystemExit(f"{program['name']}: exit code {done.returncode}\n{done.stderr[-2000:]}")
    stages, said = {}, []
    for line in done.stderr.splitlines():
        if line.startswith("[stage] "):
            name, _, seconds = line[8:].rpartition(" ")
            stages[name] = float(seconds)
        elif line.startswith("[party] "):
            said.append(line[8:])
    return done.stdout, stages, whole, said


def measure(program, key, version, base, party, times):
    python, versions, problem = matrix.venv_for(base, key, program["packages"])
    if problem:
        return {"name": program["name"], "python": version, "problem": problem}
    with tempfile.TemporaryDirectory() as cache:
        plain_env = matrix.environment(False, party)
        boosted_env = dict(matrix.environment(True, party), PARTY_BOOST_CACHE=cache)
        printed, _, _, _ = run(python, program, plain_env, False)
        first_printed, _, first, said = run(python, program, boosted_env, True)        # Party compiles here
        if printed != first_printed:
            raise SystemExit(f"{program['name']}: the boosted run printed something else than plain Python")
        runs = {"plain": [], "boosted": []}
        for _ in range(times):
            for side, env in (("plain", plain_env), ("boosted", boosted_env)):
                out, stages, whole, _ = run(python, program, env, side == "boosted")
                if out != printed:
                    raise SystemExit(f"{program['name']}: a {side} run printed something else than the first run")
                runs[side].append((stages, whole))
    result = {"name": program["name"], "python": version, "versions": versions, "folder": program["folder"],
              "compiled": sorted({line.split(": compiled ", 1)[1].rsplit(" (", 1)[0] for line in said if ": compiled " in line}),
              "left": sorted({line.split(": ", 1)[1] for line in said if " stays with CPython " in line}),
              "first_boosted_run": first, "stages": [], "whole": {}}
    for stage in runs["plain"][0][0]:
        result["stages"].append({"stage": stage, **{side: statistics.median(r[0][stage] for r in runs[side]) for side in runs}})
    result["whole"] = {side: statistics.median(r[1] for r in runs[side]) for side in runs}
    return result


def seconds(value):
    return f"{value * 1000:.1f} ms" if value < 1 else f"{value:.2f} s"


def show(result):
    if "problem" in result:
        print(f"\n{result['name']}: {result['problem']}")
        return
    packages = ", ".join(f"{n} {v}" for n, v in result["versions"].items())
    print(f"\n{result['name']} ({packages}) on Python {result['python']}")
    for line in result["compiled"]:
        print("  compiled to assembly:", line)
    for line in result["left"]:
        print("  left to CPython:", line)
    print(f"  {'stage':58} {'plain Python':>12} {'boosted':>10} {'faster':>8}")
    for s in result["stages"]:
        print(f"  {s['stage']:58} {seconds(s['plain']):>12} {seconds(s['boosted']):>10} {s['plain'] / s['boosted']:7.1f}x")
    w = result["whole"]
    print(f"  {'the whole run, Python starting and imports included':58} {seconds(w['plain']):>12} {seconds(w['boosted']):>10} {w['plain'] / w['boosted']:7.1f}x")
    print(f"  {'the first boosted run, when Party compiles':58} {'':>12} {seconds(result['first_boosted_run']):>10}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", default="", help="measure the ones whose name contains this")
    parser.add_argument("--python", default="%d.%d" % sys.version_info[:2], help="the Python to measure on, for example 3.14")
    parser.add_argument("--party", default=matrix.ROOT, help="the folder that holds the party package (default: this repository)")
    parser.add_argument("--times", type=int, default=5, help="how many timed runs of each kind (default 5)")
    parser.add_argument("--json", default="", help="also write the numbers to this file")
    options = parser.parse_args()
    found = matrix.interpreters()
    if options.python not in found:
        raise SystemExit(f"no Python {options.python} on this machine; found: {', '.join(sorted(found))}")
    version, base = found[options.python]
    results = []
    for program in PROGRAMS:
        if options.only.lower() in program["name"].lower():
            results.append(measure(program, options.python, version, base, options.party, options.times))
            show(results[-1])
    if options.json:
        with open(options.json, "w") as f:
            json.dump(results, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
