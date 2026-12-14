#!/usr/bin/env python3
"""Build demo.html: a page that shows the paper's two-dimensional experiment
from numbers the PArty binary computed. Plain Python, no dependencies.

    python3 build_demo.py        # after measure.py, which writes results.json and output.txt

It compiles vmg.py with PArty, lets the binary write its point clouds, and puts
them in the page together with the timings. The browser only draws them and
combines a weak and a strong prediction with the guidance formula.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SIZES = [64, 128, 256, 512, 1024, 2048]
PER_CLOUD = 512         # models shown per training-set size (the binary makes 1,024)
SAMPLES = 700           # samples shown per sampler


def cloud(path, limit):
    flat = []
    with open(path) as f:
        for line in list(f)[:limit]:
            x, y = line.split()
            flat += [round(float(x), 4), round(float(y), 4)]
    return flat


def main():
    with tempfile.TemporaryDirectory() as tmp:
        binary = os.path.join(tmp, "vmg")
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
        subprocess.run([sys.executable, "-m", "party", "--strict", "vmg.py", "-o", binary], cwd=HERE, env=env, check=True)
        subprocess.run([binary, "retrain", "samplers", "--points", tmp], cwd=HERE, check=True, capture_output=True)
        with open(os.path.join(tmp, "posterior.txt")) as f:
            xt, yt, mx, my, cxx, cxy, cyy = (float(v) for v in f.read().split())
        data = {"input": [xt, yt], "posterior": {"mean": [mx, my], "cov": [cxx, cxy, cyy]},
                "clouds": {str(n): cloud(os.path.join(tmp, f"retrained-{n}.txt"), PER_CLOUD) for n in SIZES},
                "samplers": [cloud(os.path.join(tmp, f"sampler-{k}.txt"), SAMPLES) for k in (1, 2, 3)]}
    with open(os.path.join(HERE, "results.json")) as f:
        data["timing"] = json.load(f)
    with open(os.path.join(HERE, "output.txt")) as f:
        lines = f.read().splitlines()
    row = next(line.split() for line in lines if line.split()[:1] == ["8"] and len(line.split()) == 4)
    data["mmd_at_8_steps"] = [float(v) for v in row[1:]]
    data["lines"] = len(lines)
    with open(os.path.join(HERE, "demo.template.html"), encoding="utf-8") as f:
        page = f.read()
    page = page.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    with open(os.path.join(HERE, "demo.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote demo.html ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main()
