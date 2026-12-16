#!/usr/bin/env python3
"""The cups against the libraries they stand in for: whole programs, the same file run twice.

    python3 bench/cups/run.py                        everything
    python3 bench/cups/run.py np_heat torch_lstm     only these
    python3 bench/cups/run.py --runs 5 --json bench/cups/results.json --chart

Every program here is an ordinary one that says `import numpy` or `import torch`. It runs in a process of
its own, first with the library, then with the cup under the library's name; nothing else differs. What is
timed is the program, from its first line to its last, without the import, which is timed by itself.
Both must print the same. PyTorch runs with the threads it picks itself and with one; the faster counts.

Needs a Python with NumPy for the np_ programs and one with PyTorch for the torch_ ones: this one when it
has them, or --numpy-python and --torch-python.
"""
import argparse
import glob
import json
import math
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

CHILD = r"""
import sys, time, io, contextlib
path, library, which, threads = sys.argv[1:5]
start = time.perf_counter()
if which == "cup":
    sys.path.insert(0, sys.argv[5])
    import importlib
    lib = importlib.import_module("party." + library)
    for name, module in list(sys.modules.items()):
        if name == "party." + library or name.startswith("party." + library + "."):
            sys.modules[name.removeprefix("party.")] = module
else:
    lib = __import__(library)
loaded = time.perf_counter() - start
if threads != "0":
    lib.set_num_threads(int(threads))
code = compile(open(path).read(), path, "exec")
said = io.StringIO()
start = time.perf_counter()
with contextlib.redirect_stdout(said):
    exec(code, {"__name__": "__main__"})
took = time.perf_counter() - start
sys.stderr.write(f"@@{took} {loaded} {lib.__version__}")
sys.stdout.write(said.getvalue())
"""


def once(python, path, library, which, threads):
    r = subprocess.run([python, "-c", CHILD, path, library, which, str(threads), ROOT], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{os.path.basename(path)} with {which}: {r.stderr.strip()[-400:]}")
    took, loaded, version = r.stderr.rpartition("@@")[2].split()
    return float(took), float(loaded), version, r.stdout


def has(python, library):
    return subprocess.run([python, "-c", f"import {library}"], capture_output=True).returncode == 0


def find(library, given):
    """A Python that has the library."""
    for python in [given, sys.executable] + sorted(glob.glob(os.path.join(ROOT, "demos/projects/.venvs/py3.15-*/bin/python"))):
        if python and has(python, library):
            return python
    sys.exit(f"no Python with {library} found; name one with --{library}-python")


def chart(rows, title, under, path, dark):
    """The speedups as bars, in the manner of docs/assets/speed-*.svg."""
    paper, ink, soft, line = ("#191919", "#f5f5f5", "#a0a0a0", "#3a3a3a") if dark else ("#ffffff", "#191919", "#666666", "#e4e4e4")
    fill = {"numpy": "#2a78d6", "torch": "#eb6834"} if not dark else {"numpy": "#3987e5", "torch": "#d95926"}
    font = "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""
    top, left, wide, each = 108, 330, 480, 30
    most = math.ceil(max(r["times"] for r in rows))
    tick = 1 if most <= 8 else 2 if most <= 16 else 5
    most = math.ceil(most / tick) * tick
    high = top + each * len(rows) + 44
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {high}" width="880" height="{high}" role="img" aria-label="{title}">',
           f'<rect width="880" height="{high}" rx="14" fill="{paper}"/>',
           f'<text x="28" y="38" {font} font-size="19" font-weight="700" fill="{ink}">{title}</text>',
           f'<text x="28" y="60" {font} font-size="13" fill="{soft}">{under}</text>']
    for i, (name, label) in enumerate((("numpy", "party.numpy against NumPy"), ("torch", "party.torch against PyTorch"))):
        out += [f'<rect x="{28 + i * 230}" y="76" width="12" height="12" rx="3" fill="{fill[name]}"/>',
                f'<text x="{46 + i * 230}" y="86" {font} font-size="13" fill="{ink}">{label}</text>']
    for t in range(0, most + 1, tick):
        x = left + wide * t / most
        out += [f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{high - 40}" stroke="{soft if t == 1 else line}" stroke-width="1"/>',
                f'<text x="{x:.1f}" y="{high - 20}" text-anchor="middle" {font} font-size="12" fill="{soft}">{t}×</text>']
    for i, r in enumerate(rows):
        y, w = top + i * each, max(4.0, wide * r["times"] / most)
        out += [f'<text x="{left - 12}" y="{y + 15}" text-anchor="end" {font} font-size="13" fill="{ink}">{r["what"]}</text>',
                f'<path d="M{left} {y + 2}h{w - 4:.1f}a4 4 0 0 1 4 4v8a4 4 0 0 1 -4 4h-{w - 4:.1f}z" fill="{fill[r["library"]]}"/>',
                f'<text x="{left + w + 8:.1f}" y="{y + 15}" {font} font-size="13" font-weight="600" fill="{ink}">{r["times"]:.1f}×</text>']
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n</svg>\n")


SHORT = {"np_kmeans": "k-means, 60,000 points", "np_heat": "heat on a plate", "np_life": "game of life", "np_options": "option pricing",
         "np_spectrum": "cleaning a signal (FFT)", "np_regression": "200 regressions", "np_mandelbrot": "Mandelbrot set", "np_picture": "blur and edges",
         "np_visits": "a million site visits", "np_network": "a network by hand", "torch_transformer": "GPT: train and write",
         "torch_pictures": "convolutional network", "torch_lstm": "LSTM", "torch_table": "network for tables", "torch_autoencoder": "autoencoder"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--runs", type=int, default=5, help="runs of each; the best counts")
    ap.add_argument("--numpy-python")
    ap.add_argument("--torch-python")
    ap.add_argument("--json", help="also write the results to this file")
    ap.add_argument("--chart", action="store_true", help="also draw docs/assets/cups-light.svg and cups-dark.svg")
    args = ap.parse_args()
    names = args.names or [os.path.basename(p)[:-3] for p in sorted(glob.glob(os.path.join(HERE, "*_*.py")))]
    pythons, rows, versions = {}, [], {}
    print(f"{'program':20} {'library':>10} {'cup':>10} {'times as fast':>14}   output")
    for name in names:
        library = "numpy" if name.startswith("np_") else "torch"
        if library not in pythons:
            pythons[library] = find(library, args.numpy_python if library == "numpy" else args.torch_python)
        python, path = pythons[library], os.path.join(HERE, name + ".py")
        with open(path) as f:
            about = f.readline().strip().strip('"')
        best = {}
        for run in range(args.runs):            # in turn, so that a busy moment meets both
            for which, threads in (("library", 0), ("library", 1), ("cup", 0)) if library == "torch" else (("library", 0), ("cup", 0)):
                took, loaded, version, said = once(python, path, library, which, threads)
                old = best.get(which)
                if old is None or took < old[0]:
                    best[which] = (took, min(loaded, old[1]) if old else loaded, said)
                versions[library if which == "library" else "party." + library] = version
        a, b = best["library"], best["cup"]
        same = a[2] == b[2]
        rows.append({"program": name, "library": library, "what": SHORT.get(name, name), "about": about, "seconds": a[0], "cup_seconds": b[0], "times": a[0] / b[0],
                     "import_seconds": a[1], "cup_import_seconds": b[1], "same_output": same})
        print(f"{name:20} {a[0]:9.3f}s {b[0]:9.3f}s {a[0] / b[0]:13.2f}x   {'the same' if same else 'DIFFERENT'}")
        if not same:
            print("   ", a[2].strip()[:300].replace("\n", " | "), "\n   ", b[2].strip()[:300].replace("\n", " | "))
    for library in pythons:
        mine = [r for r in rows if r["library"] == library]
        mean = math.exp(sum(math.log(r["times"]) for r in mine) / len(mine))
        print(f"{library}: {mean:.2f} times as fast as a geometric mean of {len(mine)}; import {min(r['import_seconds'] for r in mine) * 1e3:.0f} ms, the cup's {min(r['cup_import_seconds'] for r in mine) * 1e3:.0f} ms")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"machine": platform.machine(), "system": platform.platform(), "python": platform.python_version(), "versions": versions, "rows": rows}, f, indent=1)
    if args.chart:
        ordered = sorted(rows, key=lambda r: -r["times"])
        for dark in (False, True):
            chart(ordered, "Cups: how many times faster than the original", "Whole programs, the same file run on both, the same output. The line at 1× is the original library.",
                  os.path.join(ROOT, "docs", "assets", f"cups-{'dark' if dark else 'light'}.svg"), dark)
    return 0 if all(r["same_output"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
