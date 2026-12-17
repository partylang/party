#!/usr/bin/env python3
"""Draws the pictures used by the README and the docs.

    python3 docs/assets/build.py

The speed chart is drawn from bench/results.json (written by
`python3 bench/run.py --json bench/results.json`) and the cups' numbers in the
banners from bench/cups/results.json (`python3 bench/cups/run.py --json
bench/cups/results.json --chart`, which draws the cups' own chart), so the
pictures always show measured numbers. The service numbers come from
demos/shop/measure.py and are recorded in SERVICE below, those of the YAML cup
from tests/yaml/measure.py, in YAML. The banners carry
the Party icon, the party popper in icon.svg (public domain, by Sensa:
https://www.svgrepo.com/svg/434191/party-popper/).
"""
import json
import math
import os
import re
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# One hue for magnitude: the magenta of the Party icon. Where Python's own
# time is drawn next to Party's, Python's bar is the blue the playground gives
# it. Text stays in text inks. Checked with the palette validator against
# each surface, the pair also for colour-blind readers.
THEMES = {
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "bar": "#e81ca2",
             "python": "#338ced", "box": "#232323", "line": "#4a4a4a"},
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e4e4e4", "bar": "#e81ca2",
              "python": "#257de0", "box": "#f6f6f6", "line": "#bdbdbd"},
}

# The banners' colours, all taken from the icon: its purples, pinks, gold and
# orange, and for the grounds and the text its darkest purple taken almost to
# black, or white with a little of its cream and pink.
BANNERS = {
    "dark": {"ground": ["#2a0f3f", "#150a1f", "#1f0b2e"], "edge": None,
             "glow": [("#9f00e8", 0.55), ("#e81ca2", 0.30)],
             "name": [("#e100ff", "#ff40bf"), ("#ff40bf", "#ffcb4b"), ("#ffcb4b", None)],
             "text": "#ffffff", "shine": "#ffcb4b", "number": ("#ffcb4b", "#ff40bf"), "lead": "#efe7f4", "small": "#b3a7bd",
             "tile": ("#ffffff", 0.045, "#ffffff", 0.10), "tile_a": "#d9d0e0", "tile_b": "#a497ae",
             "terminal": ("#0d0614", "#ffffff", 0.12)},
    "light": {"ground": ["#ffffff", "#fffaf0", "#fdf0f9"], "edge": "#eadcf2",
              "glow": [("#ffcb4b", 0.42), ("#ff40bf", 0.16)],
              "name": [("#7000a3", "#9f00e8"), ("#e81ca2", "#ff4e0d"), ("#ff9214", None)],
              "text": "#150a1f", "shine": "#b80f78", "number": ("#7000a3", "#e81ca2"), "lead": "#2b1a38", "small": "#5a4666",
              "tile": ("#ffffff", 0.75, "#7000a3", 0.16), "tile_a": "#3b2a47", "tile_b": "#5a4666",
              "terminal": ("#150a1f", "#150a1f", 0.0)},
}

# Median milliseconds of the shop service's report endpoint over HTTP, from
# demos/shop/measure.py (the binary `party` builds).
SERVICE = [("analytics in Python", 322.3), ("analytics compiled by Party", 16.2)]

# Milliseconds to load 100 KB of YAML, from tests/yaml/measure.py.
YAML = [("PyYAML", 74.562), ("its C library, libyaml", 8.874), ("party.yaml", 0.280)]

# From demos/projects/measure.py: median milliseconds of a route on plain Python and boosted.
ROUTES = [("Django /cards", "checks 60,000 card numbers", 43.7, 1.86), ("FastAPI /score", "a 200,000-step walk, scored", 33.0, 1.60),
          ("Django /prices", "prices 1,500 order sizes", 20.9, 0.83), ("Django /", "routing only, nothing to compute", 0.19, 0.19)]

# From demos/projects/ml.py: the stages that are Python loops, seconds on plain Python and boosted.
STAGES = [("Q-learning over a NumPy table", "NumPy", 2.85, 0.0805), ("three models written as classes", "NumPy", 2.21, 0.1017),
          ("labels for 76,800 points", "PyTorch", 0.2558, 0.0150), ("token error rate of 300 utterances", "PyTorch", 1.52, 0.1101),
          ("half a million training rows", "MLX", 1.43, 0.1779), ("sampling, tagging, aligning", "transformers", 0.2423, 0.0594),
          ("a classifier's report", "scikit-learn", 0.2017, 0.0546)]

# From demos/transformer/measure.py, Tiny Shakespeare: seconds to train.
TRANSFORMER = [("Plain Python 3.15.2", 400.0, "400 s", "python"), ("Party, every sum in Python's order", 5.51, "5.51 s", "bar"),
               ("PyTorch 2.15.0, the same model", 1.11, "1.11 s", "other"), ("Party", 0.991, "991 ms", "bar")]

# From demos/accelerator and the demos' apps: how many times the speed, the cost of crossing over included.
CALLS = [("Django view counting primes", "222 ms to 9.7 ms", 23.0), ("FastAPI endpoint, same function", "223 ms to 10.2 ms", 22.0),
         ("a script built by party", "374 ms to 26 ms", 14.0), ("word lengths of a long text", "the text has to be copied", 0.6),
         ("one call of a trivial function", "crossing costs a third of a µs", 0.1)]

# The wordmark's letters, as the logo set draws them (partylang/assets,
# build.py): strokes, not a font, so a banner shows the same letters on every
# machine. They are on the logo's grid, where the popper is a square of 330 at
# (44, 96) and the letters start 291 to its right; the P's cap runs from y=150
# to y=372 and the y hangs to y=440.
STROKE = 58
P = "M118,372 V150 H190 a62,62 0 0 1 0,124 H118"
ARTY = ("M436,236 V372 M436,304 a61,68 0 1 0 -122,0 a61,68 0 1 0 122,0  "
        "M530,372 V236 M530,300 a58,58 0 0 1 58,-58  M700,170 V372 M664,240 H744  M816,236 L876,372 M936,236 L846,440")


# What each benchmark stresses, in a few words (the files' docstrings say more).
WHAT = {"collatz": "integer loop", "shapes": "overridden methods", "fib": "recursion", "matrix": "nested lists",
        "nbody": "float arithmetic", "exceptions": "raise and catch", "queens": "backtracking",
        "objects": "objects and fields", "comprehensions": "comprehensions", "sieve": "one big list",
        "strings": "string building", "dicts": "dict lookups", "sorting": "sorting"}


def results():
    with open(os.path.join(ROOT, "bench", "results.json")) as f:
        return json.load(f)


def cup_times(library):
    """How many times the speed of a library its cup has: the geometric mean over the whole programs of bench/cups, and how many they are."""
    with open(os.path.join(ROOT, "bench", "cups", "results.json")) as f:
        times = [r["times"] for r in json.load(f)["rows"] if r["library"] == library]
    return math.exp(sum(map(math.log, times)) / len(times)), len(times)


def save(name, text):
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", os.path.join("docs", "assets", name))


def bar(x, y, width, height, fill, radius=4):
    """A bar anchored at x with a rounded data end."""
    width = max(width, radius)
    return (f'<path d="M{x},{y} h{width - radius} a{radius},{radius} 0 0 1 {radius},{radius} '
            f'v{height - 2 * radius} a{radius},{radius} 0 0 1 -{radius},{radius} h-{width - radius} z" fill="{fill}"/>')


def speed_chart(theme, data):
    t = THEMES[theme]
    rows = sorted(data["benchmarks"], key=lambda r: -r["speedup"])
    top = 30 if max(r["speedup"] for r in rows) <= 30 else 5 * (int(max(r["speedup"] for r in rows)) // 5 + 1)
    left, right, row_h, head = 330, 800, 34, 84
    width, height = 880, head + row_h * len(rows) + 46
    scale = (right - left) / top
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'role="img" aria-label="Speed of Party binaries against CPython {data["python"]}">',
           f'<rect width="{width}" height="{height}" rx="14" fill="{t["surface"]}"/>',
           f'<text x="28" y="38" font-family="{SANS}" font-size="19" font-weight="700" fill="{t["text"]}">'
           f'How many times faster than CPython {escape(data["python"])}</text>',
           f'<text x="28" y="60" font-family="{SANS}" font-size="13" fill="{t["muted"]}">'
           f'Same program, same output. Best of {data["runs"]} runs each, Apple silicon. '
           f'Geometric mean: {data["geometric_mean"]:.1f}×</text>']
    for tick in range(0, top + 1, 5):
        x = left + tick * scale
        out.append(f'<line x1="{x:.1f}" y1="{head - 8}" x2="{x:.1f}" y2="{height - 40}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{height - 20}" text-anchor="middle" font-family="{SANS}" font-size="12" '
                   f'fill="{t["muted"]}">{tick}×</text>')
    one = left + scale    # where CPython itself sits
    out.append(f'<line x1="{one:.1f}" y1="{head - 8}" x2="{one:.1f}" y2="{height - 40}" stroke="{t["muted"]}" '
               f'stroke-width="1" stroke-dasharray="3 3"/>')
    out.append(f'<text x="{one + 5:.1f}" y="{head - 12}" font-family="{SANS}" font-size="11" fill="{t["muted"]}">CPython = 1×</text>')
    for i, r in enumerate(rows):
        y = head + i * row_h
        out.append(f'<text x="28" y="{y + 15}" font-family="{MONO}" font-size="13" font-weight="600" fill="{t["text"]}">'
                   f'{escape(r["name"])}</text>')
        out.append(f'<text x="162" y="{y + 15}" font-family="{SANS}" font-size="12" fill="{t["muted"]}">'
                   f'{escape(WHAT.get(r["name"], ""))}</text>')
        w = r["speedup"] * scale
        out.append(bar(left, y + 3, w, 16, t["bar"]))
        out.append(f'<text x="{left + w + 8:.1f}" y="{y + 16}" font-family="{SANS}" font-size="13" font-weight="700" '
                   f'fill="{t["text"]}">{r["speedup"]:.1f}×</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def service_chart(theme):
    t = THEMES[theme]
    width, height, left, right = 880, 178, 280, 760
    scale = (right - left) / max(ms for _, ms in SERVICE)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'role="img" aria-label="Response time of the shop service report endpoint">',
           f'<rect width="{width}" height="{height}" rx="14" fill="{t["surface"]}"/>',
           f'<text x="28" y="38" font-family="{SANS}" font-size="19" font-weight="700" fill="{t["text"]}">'
           f'One endpoint of a real service: {SERVICE[0][1] / SERVICE[1][1]:.1f}× faster</text>',
           f'<text x="28" y="60" font-family="{SANS}" font-size="13" fill="{t["muted"]}">'
           f'FastAPI + SQLite, report over 400 orders, median response time over HTTP (lower is better)</text>']
    for i, (label, ms) in enumerate(SERVICE):
        y = 88 + i * 38
        out.append(f'<text x="28" y="{y + 15}" font-family="{SANS}" font-size="13" fill="{t["text"]}">{escape(label)}</text>')
        out.append(bar(left, y + 2, ms * scale, 16, t["python"] if i == 0 else t["bar"]))
        out.append(f'<text x="{left + ms * scale + 8:.1f}" y="{y + 16}" font-family="{SANS}" font-size="13" '
                   f'font-weight="700" fill="{t["text"]}">{ms:.0f} ms</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def yaml_chart(theme):
    t = THEMES[theme]
    width, height, left, right = 880, 216, 280, 760
    scale = (right - left) / YAML[0][1]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'role="img" aria-label="Time to load 100 KB of YAML">',
           f'<rect width="{width}" height="{height}" rx="14" fill="{t["surface"]}"/>',
           f'<text x="28" y="38" font-family="{SANS}" font-size="19" font-weight="700" fill="{t["text"]}">'
           f'Loading YAML: {YAML[0][1] / YAML[2][1]:.0f}× the speed of PyYAML, {YAML[1][1] / YAML[2][1]:.0f}× its C library</text>',
           f'<text x="28" y="60" font-family="{SANS}" font-size="13" fill="{t["muted"]}">'
           f'yaml.safe_load of a 100 KB file, the same objects out (lower is better)</text>']
    for i, (label, ms) in enumerate(YAML):
        y, w = 88 + i * 38, max(4.0, ms * scale)
        out.append(f'<text x="28" y="{y + 15}" font-family="{SANS}" font-size="13" fill="{t["text"]}">{escape(label)}</text>')
        out.append(bar(left, y + 2, w, 16, t["bar"] if i == 2 else t["python"], radius=2 if w < 8 else 4))
        out.append(f'<text x="{left + w + 8:.1f}" y="{y + 16}" font-family="{SANS}" font-size="13" '
                   f'font-weight="700" fill="{t["text"]}">{ms:.2g} ms</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def frame(t, height, title, under, label):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {height}" width="880" height="{height}" role="img" aria-label="{escape(label)}">',
            f'<rect width="880" height="{height}" rx="14" fill="{t["surface"]}"/>',
            f'<text x="28" y="38" font-family="{SANS}" font-size="19" font-weight="700" fill="{t["text"]}">{escape(title)}</text>',
            f'<text x="28" y="60" font-family="{SANS}" font-size="13" fill="{t["muted"]}">{escape(under)}</text>']


def legend(t, items, y=86):
    out, x = [], 28
    for name, colour in items:
        out.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="3" fill="{colour}"/>'
                   f'<text x="{x + 18}" y="{y}" font-family="{SANS}" font-size="13" fill="{t["text"]}">{escape(name)}</text>')
        x += 34 + 7.4 * len(name)
    return out


def pairs_chart(theme, title, under, rows, unit, label, names=("Python", "Party")):
    """Two bars for each row, Python's and Party's, and how many times as fast (or as little) it is. rows: (name, note, python, party)."""
    t = THEMES[theme]
    top, each, left, right = 106, 46, 290, 690
    scale = (right - left) / max(max(a, b) for _, _, a, b in rows)
    out = frame(t, top + each * len(rows) + 14, title, under, label) + legend(t, [(names[0], t["python"]), (names[1], t["bar"])])
    for i, (name, note, a, b) in enumerate(rows):
        y = top + i * each
        out.append(f'<text x="28" y="{y + 14}" font-family="{SANS}" font-size="13.5" font-weight="600" fill="{t["text"]}">{escape(name)}</text>')
        out.append(f'<text x="28" y="{y + 31}" font-family="{SANS}" font-size="11.5" fill="{t["muted"]}">{escape(note)}</text>')
        for k, (v, colour) in enumerate(((a, t["python"]), (b, t["bar"]))):
            w = max(3.0, v * scale)
            out.append(bar(left, y + 2 + k * 16, w, 13, colour, radius=min(3.5, w / 2)))
            out.append(f'<text x="{left + w + 7:.1f}" y="{y + 13 + k * 16}" font-family="{SANS}" font-size="11.5" fill="{t["muted"]}">{v:.3g} {unit}</text>')
        out.append(f'<text x="852" y="{y + 24}" text-anchor="end" font-family="{SANS}" font-size="19" font-weight="800" fill="{t["text"] if a / b > 1.05 else t["muted"]}">{a / b:.1f}×</text>')
    return "\n".join(out + ["</svg>"]) + "\n"


def times_chart(theme, title, under, rows, label):
    """One bar for each row: how many times the speed. rows: (name, note, times). What is slower is drawn in grey."""
    t = THEMES[theme]
    top, each, left, right = 88, 38, 440, 780
    scale = (right - left) / max(v for _, _, v in rows)
    height = top + each * len(rows) + 14
    out = frame(t, height, title, under, label)
    one = left + scale
    out.append(f'<line x1="{one:.1f}" y1="{top - 4}" x2="{one:.1f}" y2="{height - 14}" stroke="{t["muted"]}" stroke-width="1" stroke-dasharray="3 3"/>')
    for i, (name, note, v) in enumerate(rows):
        y, w = top + i * each, max(3.0, v * scale)
        out.append(f'<text x="28" y="{y + 16}" font-family="{SANS}" font-size="13.5" font-weight="600" fill="{t["text"]}">{escape(name)}</text>')
        out.append(f'<text x="{left - 14}" y="{y + 16}" text-anchor="end" font-family="{SANS}" font-size="11.5" fill="{t["muted"]}">{escape(note)}</text>')
        out.append(bar(left, y + 3, w, 17, t["bar"] if v >= 1 else t["muted"], radius=min(4, w / 2)))
        out.append(f'<text x="{max(left + w, one) + 8:.1f}" y="{y + 17}" font-family="{SANS}" font-size="14" font-weight="700" fill="{t["text"]}">{f'{v:.0f}' if v == int(v) else f'{v:.1f}'}×</text>')
    return "\n".join(out + ["</svg>"]) + "\n"


def transformer_chart(theme):
    t = THEMES[theme]
    colours = {"python": t["python"], "bar": t["bar"], "other": t["muted"]}
    top, each, left, right = 88, 38, 290, 770
    scale = (right - left) / TRANSFORMER[0][1]
    out = frame(t, top + each * len(TRANSFORMER) + 14, "Training a transformer written in plain Python: 400 s becomes 991 ms",
                "Two blocks, 30,400 weights, 600 steps on Tiny Shakespeare (lower is better)", "Time to train a small transformer")
    for i, (name, seconds, text, colour) in enumerate(TRANSFORMER):
        y, w = top + i * each, max(3.0, seconds * scale)
        out.append(f'<text x="28" y="{y + 16}" font-family="{SANS}" font-size="13.5" font-weight="{700 if name == "Party" else 400}" fill="{t["text"]}">{escape(name)}</text>')
        out.append(bar(left, y + 3, w, 17, colours[colour], radius=min(4, w / 2)))
        out.append(f'<text x="{left + w + 8:.1f}" y="{y + 17}" font-family="{SANS}" font-size="14" font-weight="700" fill="{t["text"]}">{text}</text>')
    return "\n".join(out + ["</svg>"]) + "\n"


def topline(theme, data):
    """All of the performance page in one picture: eight numbers, each with what it was measured on."""
    c = BANNERS[theme]
    (torch, _), (numpy, _) = cup_times("torch"), cup_times("numpy")
    tiles = [(f'{data["geometric_mean"]:.1f}×', "the speed of Python", f'average of {len(data["benchmarks"])} compiled programs'),
             (f"{torch:.1f}×", "the speed of PyTorch", "5 whole programs, on the CPU"),
             (f"{numpy:.1f}×", "the speed of NumPy", "average of 10 whole programs"),
             (f"{YAML[0][1] / YAML[2][1]:.0f}×", "the speed of PyYAML", "loading 100 KB"),
             ("403×", "training a transformer", "in plain Python: 400 s to 991 ms"),
             (f"{STAGES[0][2] / STAGES[0][3]:.0f}×", "a loop over NumPy arrays", "Q-learning, 60,000 episodes"),
             (f"{ROUTES[2][2] / ROUTES[2][3]:.0f}×", "a Django page", "that computes: 20.9 to 0.83 ms"),
             (f"{SERVICE[0][1] / SERVICE[1][1]:.0f}×", "a FastAPI report", "322 ms to 16 ms")]
    edge = f'<rect x="0.5" y="0.5" width="1199" height="415" rx="21.5" fill="none" stroke="{c["edge"]}"/>' if c["edge"] else ""
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 416" width="1200" height="416" role="img" aria-label="'
           + ". ".join(f"{v} {a}, {b}" for v, a, b in tiles) + '"><defs>',
           f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c["ground"][0]}"/><stop offset="0.55" stop-color="{c["ground"][1]}"/><stop offset="1" stop-color="{c["ground"][2]}"/></linearGradient>',
           f'<linearGradient id="number" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c["number"][0]}"/><stop offset="1" stop-color="{c["number"][1]}"/></linearGradient>',
           "".join(f'<radialGradient id="glow{i}" cx="0.5" cy="0.5" r="0.5"><stop offset="0" stop-color="{colour}" stop-opacity="{opacity}"/><stop offset="1" stop-color="{colour}" stop-opacity="0"/></radialGradient>' for i, (colour, opacity) in enumerate(c["glow"])),
           '<clipPath id="card"><rect width="1200" height="416" rx="22"/></clipPath></defs><g clip-path="url(#card)"><rect width="1200" height="416" fill="url(#bg)"/>',
           '<ellipse cx="1040" cy="40" rx="420" ry="300" fill="url(#glow0)"/><ellipse cx="120" cy="450" rx="380" ry="220" fill="url(#glow1)"/>',
           f'<text x="60" y="66" font-family="{SANS}" font-size="30" font-weight="800" fill="{c["text"]}">How fast is it?</text>',
           f'<text x="1140" y="65" text-anchor="end" font-family="{SANS}" font-size="15" fill="{c["small"]}">Every number is printed by a script in this repository</text>']
    for i, (value, a, b) in enumerate(tiles):
        out.append(f'<g transform="translate(0,{-158 + 146 * (i // 4)})">{tile(c, 60 + (i % 4) * 274, value, a, b)}</g>'.replace('font-size="18" font-weight="700"', 'font-size="16.5" font-weight="700"'))
    return "\n".join(out + ["</g>", edge, "</svg>"]) + "\n"


def pipeline(theme):
    t = THEMES[theme]
    steps = [("app.py", "your Python", True), ("parse", "Python's own parser", False),
             ("lower", "types inferred, IR built", False), ("allocate", "registers assigned", False),
             ("emit", "ARM64 assembly", False), ("./app", "native binary", True)]
    width, height, box_w, box_h, gap = 880, 190, 122, 64, 22
    x0 = (width - (len(steps) * box_w + (len(steps) - 1) * gap)) / 2
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'role="img" aria-label="How Party turns a Python file into a binary">',
           f'<rect width="{width}" height="{height}" rx="14" fill="{t["surface"]}"/>',
           '<defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L8,4 L0,8 z" fill="{t["line"]}"/></marker></defs>']
    for i, (name, note, end) in enumerate(steps):
        x = x0 + i * (box_w + gap)
        stroke = t["bar"] if end else t["line"]
        out.append(f'<rect x="{x:.1f}" y="34" width="{box_w}" height="{box_h}" rx="10" fill="{t["box"]}" '
                   f'stroke="{stroke}" stroke-width="{2 if end else 1}"/>')
        out.append(f'<text x="{x + box_w / 2:.1f}" y="62" text-anchor="middle" font-family="{MONO}" font-size="15" '
                   f'font-weight="700" fill="{t["text"]}">{escape(name)}</text>')
        out.append(f'<text x="{x + box_w / 2:.1f}" y="82" text-anchor="middle" font-family="{SANS}" font-size="10.5" '
                   f'fill="{t["muted"]}">{escape(note)}</text>')
        if i:
            out.append(f'<line x1="{x - gap + 3:.1f}" y1="66" x2="{x - 4:.1f}" y2="66" stroke="{t["line"]}" '
                       f'stroke-width="1.5" marker-end="url(#tip)"/>')
    lo, hi = x0, x0 + len(steps) * (box_w + gap) - gap
    out.append(f'<rect x="{lo:.1f}" y="124" width="{hi - lo:.1f}" height="40" rx="10" fill="none" stroke="{t["line"]}" '
               f'stroke-dasharray="4 4"/>')
    out.append(f'<text x="{(lo + hi) / 2:.1f}" y="149" text-anchor="middle" font-family="{SANS}" font-size="13" '
               f'fill="{t["text"]}">the runtime library (allocator, strings, dicts, exceptions) is written in Python '
               f'and compiled by the same pipeline</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def tile(c, x, value, label_a, label_b):
    fill, fill_opacity, stroke, stroke_opacity = c["tile"]
    return (f'<g transform="translate({x},256)">'
            f'<rect width="258" height="130" rx="16" fill="{fill}" fill-opacity="{fill_opacity}" stroke="{stroke}" '
            f'stroke-opacity="{stroke_opacity}"/>'
            f'<text x="22" y="60" font-family="{SANS}" font-size="54" font-weight="800" letter-spacing="-1" fill="url(#number)">{escape(value)}</text>'
            f'<text x="22" y="89" font-family="{SANS}" font-size="18" font-weight="700" fill="{c["text"]}">{escape(label_a)}</text>'
            f'<text x="22" y="111" font-family="{SANS}" font-size="13.5" fill="{c["tile_b"]}">{escape(label_b)}</text></g>')


def icon(x, y, size):
    """The Party icon, drawn in a square of `size` at (x, y)."""
    with open(os.path.join(HERE, "icon.svg"), encoding="utf-8") as f:
        inner = re.search(r"<svg[^>]*>(.*)</svg>", f.read(), re.S).group(1).strip()
    return f'<g transform="translate({x},{y}) scale({size / 24:.5f})">{inner}</g>'


def strokes(d, colour):
    return (f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{STROKE}" stroke-linecap="round" '
            f'stroke-linejoin="round"/>')


def wordmark(x, y, scale, ink):
    """The logo: the popper, then Party in the logo's own letters, on the
    logo's grid scaled by `scale`. (x, y) is where the popper's square starts.
    The P takes the gradient named "party", which is given in the letters'
    own coordinates."""
    return (f'<g transform="translate({x - 44 * scale:.2f},{y - 96 * scale:.2f}) scale({scale})">{icon(44, 96, 330)}'
            f'<g transform="translate(291,0)">{strokes(P, "url(#party)")}{strokes(ARTY, ink)}</g></g>')


def hero(theme, data, org=False):
    c = BANNERS[theme]
    rows = data["benchmarks"]
    best = max(rows, key=lambda r: r["speedup"])
    (torch, torch_programs), (numpy, numpy_programs) = cup_times("torch"), cup_times("numpy")
    tiles = [
        (f'{data["geometric_mean"]:.1f}×', "the speed of Python", f'average of {len(rows)} programs, {best["speedup"]:.0f}× at best'),
        (f"{torch:.1f}×", "the speed of PyTorch", f"{torch_programs} whole programs, on the CPU"),
        (f"{numpy:.1f}×", "the speed of NumPy", f"average of {numpy_programs} whole programs"),
        (f"{YAML[0][1] / YAML[2][1]:.0f}×", "the speed of PyYAML", f"loading 100 KB; {YAML[1][1] / YAML[2][1]:.0f}× its C library"),
    ]
    sub = "Python, compiled straight to ARM64 assembly." if not org else "We compile Python straight to ARM64 assembly."
    stops = ""
    for offset, (colour, other) in zip((0, 0.55, 1), c["name"]):   # the gradient of the P breathes a little
        moving = (f'<animate attributeName="stop-color" values="{colour};{other};{colour}" dur="5s" '
                  'repeatCount="indefinite"/>') if other else ""
        stops += f'<stop offset="{offset}" stop-color="{colour}">{moving}</stop>'
    glows = "".join(f'<radialGradient id="glow{i}" cx="0.5" cy="0.5" r="0.5"><stop offset="0" stop-color="{colour}" '
                    f'stop-opacity="{opacity}"/><stop offset="1" stop-color="{colour}" stop-opacity="0"/></radialGradient>'
                    for i, (colour, opacity) in enumerate(c["glow"]))
    box, box_line, box_line_opacity = c["terminal"]
    edge = (f'<rect x="0.5" y="0.5" width="1199" height="419" rx="21.5" fill="none" stroke="{c["edge"]}"/>'
            if c["edge"] else "")
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 420" width="1200" height="420" role="img" '
           'aria-label="Party: Python compiled straight to ARM64 assembly. ' + ". ".join(f"{v} {a}" for v, a, _ in tiles) + '">',
           '<defs>',
           f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c["ground"][0]}"/>'
           f'<stop offset="0.55" stop-color="{c["ground"][1]}"/><stop offset="1" stop-color="{c["ground"][2]}"/></linearGradient>',
           f'<linearGradient id="party" gradientUnits="userSpaceOnUse" x1="90" y1="400" x2="290" y2="120">{stops}</linearGradient>',
           f'<linearGradient id="number" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c["number"][0]}"/>'
           f'<stop offset="1" stop-color="{c["number"][1]}"/></linearGradient>',
           glows,
           '<clipPath id="card"><rect width="1200" height="420" rx="22"/></clipPath>',
           '</defs>',
           '<g clip-path="url(#card)">',
           '<rect width="1200" height="420" fill="url(#bg)"/>',
           '<ellipse cx="1040" cy="60" rx="420" ry="300" fill="url(#glow0)"/>',
           '<ellipse cx="120" cy="470" rx="380" ry="220" fill="url(#glow1)"/>',
           # the popper's square starts at y=40; at this scale the letters stand on y=144 and the y hangs to
           # y=167, which leaves the line below it clear
           wordmark(55, 40, 0.34, c["text"]),
           f'<text x="64" y="202" font-family="{SANS}" font-size="27" font-weight="700" fill="{c["lead"]}">{escape(sub)}</text>',
           f'<text x="64" y="231" font-family="{SANS}" font-size="18.5" font-weight="600" fill="{c["lead"]}">Your NumPy, PyTorch and YAML programs run on it, '
           f'<tspan fill="{c["shine"]}">unchanged.</tspan></text>',
           # a terminal: dark in both, as terminals are
           '<g transform="translate(742,50)">',
           f'<rect width="398" height="168" rx="14" fill="{box}" stroke="{box_line}" stroke-opacity="{box_line_opacity}"/>',
           '<circle cx="24" cy="22" r="6" fill="#ff5f57"/><circle cx="44" cy="22" r="6" fill="#febc2e"/>'
           '<circle cx="64" cy="22" r="6" fill="#28c840"/>',
           f'<text font-family="{MONO}" font-size="16" fill="#efe7f4">',
           '<tspan x="24" y="62"><tspan fill="#ffcb4b">$</tspan> party fib.py</tspan>',
           '<tspan x="24" y="88"><tspan fill="#ffcb4b">$</tspan> ./fib</tspan>',
           '<tspan x="24" y="114" fill="#a497ae">14930352</tspan>',
           '<tspan x="24" y="140"><tspan fill="#ffcb4b">$</tspan> python3 -m party.cups gpt.py</tspan></text>',
           '<rect x="320" y="126" width="10" height="18" fill="#ffcb4b"><animate attributeName="opacity" values="1;1;0;0" '
           'dur="1.1s" repeatCount="indefinite"/></rect>',
           '</g>']
    for i, (value, a, b) in enumerate(tiles):
        out.append(tile(c, 60 + i * 274, value, a, b))
    out += ['</g>', edge, '</svg>']
    return "\n".join(out) + "\n"


def main():
    data = results()
    for theme in THEMES:
        save(f"hero-banner-{theme}.svg", hero(theme, data))
        save(f"org-banner-{theme}.svg", hero(theme, data, org=True))
        save(f"speed-{theme}.svg", speed_chart(theme, data))
        save(f"service-{theme}.svg", service_chart(theme))
        save(f"yaml-{theme}.svg", yaml_chart(theme))
        save(f"topline-{theme}.svg", topline(theme, data))
        by_memory = sorted(data["benchmarks"], key=lambda b: -b["cpython_mb"] / b["party_mb"])
        save(f"memory-{theme}.svg", pairs_chart(theme, "Memory: how much less a binary needs", "Peak memory of each benchmark. strings is the one where Party uses more.",
                                                [(b["name"], WHAT[b["name"]] if WHAT[b["name"]] != b["name"] else "numbers, strings, tuples" if b["name"] == "sorting" else "lists, dicts, sum, max", b["cpython_mb"], b["party_mb"]) for b in by_memory], "MB", "Peak memory under CPython and as a Party binary"))
        save(f"frameworks-{theme}.svg", pairs_chart(theme, "Django and FastAPI: the pages that compute", "Median response time over HTTP, the project unchanged, run with python -m party.boost (lower is better)",
                                                    ROUTES, "ms", "Response times of Django and FastAPI routes, plain and boosted", ("plain Python", "with Party")))
        save(f"ml-{theme}.svg", times_chart(theme, "Machine learning: the Python loops around the framework", "How many times faster those stages are. The frameworks' own work, fitting and training, stays as it is (1×).",
                                            [(n, lib, a / b) for n, lib, a, b in STAGES], "How many times faster the Python stages of seven machine-learning programs are"))
        save(f"transformer-{theme}.svg", transformer_chart(theme))
        save(f"calls-{theme}.svg", times_chart(theme, "Compiled functions inside Python programs", "Times the speed of the same function in Python. Small calls lose: crossing over costs more than they do.", CALLS,
                                               "How many times faster compiled functions are inside Python programs"))
        save(f"pipeline-{theme}.svg", pipeline(theme))


if __name__ == "__main__":
    main()
