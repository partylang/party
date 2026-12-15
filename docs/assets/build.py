#!/usr/bin/env python3
"""Draws the pictures used by the README and the docs.

    python3 docs/assets/build.py

The speed chart is drawn from bench/results.json (written by
`python3 bench/run.py --json bench/results.json`), so the pictures always
show measured numbers. The service numbers come from
demos/shop/measure.py and are recorded in SERVICE below. The banners carry
the Party icon, the party popper in icon.svg (public domain, by Sensa:
https://www.svgrepo.com/svg/434191/party-popper/).
"""
import json
import os
import re
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# One hue for magnitude: the magenta of the Party icon. Text stays in text
# inks. Checked with the palette validator against each surface.
THEMES = {
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "bar": "#e81ca2",
             "box": "#232323", "line": "#4a4a4a"},
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e4e4e4", "bar": "#e81ca2",
              "box": "#f6f6f6", "line": "#bdbdbd"},
}

# The banners' colours, all taken from the icon: its purples, pinks, gold and
# orange, and for the grounds and the text its darkest purple taken almost to
# black, or white with a little of its cream and pink.
BANNERS = {
    "dark": {"ground": ["#2a0f3f", "#150a1f", "#1f0b2e"], "edge": None,
             "glow": [("#9f00e8", 0.55), ("#e81ca2", 0.30)],
             "name": [("#e100ff", "#ff40bf"), ("#ff40bf", "#ffcb4b"), ("#ffcb4b", None)],
             "text": "#ffffff", "lead": "#efe7f4", "small": "#b3a7bd",
             "tile": ("#ffffff", 0.045, "#ffffff", 0.10), "tile_a": "#d9d0e0", "tile_b": "#a497ae",
             "terminal": ("#0d0614", "#ffffff", 0.12)},
    "light": {"ground": ["#ffffff", "#fffaf0", "#fdf0f9"], "edge": "#eadcf2",
              "glow": [("#ffcb4b", 0.42), ("#ff40bf", 0.16)],
              "name": [("#7000a3", "#9f00e8"), ("#e81ca2", "#ff4e0d"), ("#ff9214", None)],
              "text": "#150a1f", "lead": "#2b1a38", "small": "#5a4666",
              "tile": ("#ffffff", 0.75, "#7000a3", 0.16), "tile_a": "#3b2a47", "tile_b": "#5a4666",
              "terminal": ("#150a1f", "#150a1f", 0.0)},
}

# Median milliseconds of the shop service's report endpoint over HTTP, from
# demos/shop/measure.py (binary built with `party --hybrid`).
SERVICE = [("analytics in Python", 309.1), ("analytics compiled by Party", 21.0)]


# What each benchmark stresses, in a few words (the files' docstrings say more).
WHAT = {"collatz": "integer loop", "shapes": "overridden methods", "fib": "recursion", "matrix": "nested lists",
        "nbody": "float arithmetic", "exceptions": "raise and catch", "queens": "backtracking",
        "objects": "objects and fields", "comprehensions": "comprehensions", "sieve": "one big list",
        "strings": "string building", "dicts": "dict lookups", "sorting": "sorting"}


def results():
    with open(os.path.join(ROOT, "bench", "results.json")) as f:
        return json.load(f)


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
        out.append(bar(left, y + 2, ms * scale, 16, t["bar"]))
        out.append(f'<text x="{left + ms * scale + 8:.1f}" y="{y + 16}" font-family="{SANS}" font-size="13" '
                   f'font-weight="700" fill="{t["text"]}">{ms:.0f} ms</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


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
    return (f'<g transform="translate({x},262)">'
            f'<rect width="258" height="118" rx="14" fill="{fill}" fill-opacity="{fill_opacity}" stroke="{stroke}" '
            f'stroke-opacity="{stroke_opacity}"/>'
            f'<text x="22" y="62" font-family="{SANS}" font-size="50" font-weight="800" fill="{c["text"]}">{escape(value)}</text>'
            f'<text x="22" y="86" font-family="{SANS}" font-size="13.5" fill="{c["tile_a"]}">{escape(label_a)}</text>'
            f'<text x="22" y="104" font-family="{SANS}" font-size="13.5" fill="{c["tile_b"]}">{escape(label_b)}</text></g>')


def icon(x, y, size):
    """The Party icon, drawn in a square of `size` at (x, y)."""
    with open(os.path.join(HERE, "icon.svg"), encoding="utf-8") as f:
        inner = re.search(r"<svg[^>]*>(.*)</svg>", f.read(), re.S).group(1).strip()
    return f'<g transform="translate({x},{y}) scale({size / 24:.5f})">{inner}</g>'


def hero(theme, data, org=False):
    c = BANNERS[theme]
    rows = data["benchmarks"]
    best = max(rows, key=lambda r: r["speedup"])
    lean = max(rows, key=lambda r: r["cpython_mb"] / r["party_mb"])
    tiles = [
        (f'{best["speedup"]:.0f}×', "faster than CPython", f'on its best benchmark ({best["name"]})'),
        (f'{data["geometric_mean"]:.1f}×', "faster on average", f'geometric mean, {len(rows)} benchmarks'),
        (f'{lean["cpython_mb"] / lean["party_mb"]:.0f}×', "less memory", f'{lean["party_mb"]} MB against {lean["cpython_mb"]} MB'),
        (f'{SERVICE[0][1] / SERVICE[1][1]:.0f}×', "faster API endpoint", "FastAPI service, compiled analytics"),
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
           'aria-label="Party: Python compiled straight to ARM64 assembly">',
           '<defs>',
           f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c["ground"][0]}"/>'
           f'<stop offset="0.55" stop-color="{c["ground"][1]}"/><stop offset="1" stop-color="{c["ground"][2]}"/></linearGradient>',
           f'<linearGradient id="party" gradientUnits="userSpaceOnUse" x1="184" y1="152" x2="262" y2="62">{stops}</linearGradient>',
           glows,
           '<clipPath id="card"><rect width="1200" height="420" rx="22"/></clipPath>',
           '</defs>',
           '<g clip-path="url(#card)">',
           '<rect width="1200" height="420" fill="url(#bg)"/>',
           '<ellipse cx="1040" cy="60" rx="420" ry="300" fill="url(#glow0)"/>',
           '<ellipse cx="120" cy="470" rx="380" ry="220" fill="url(#glow1)"/>',
           icon(48, 44, 124),
           f'<text x="178" y="150" font-family="{SANS}" font-size="118" font-weight="900" letter-spacing="-3">'
           f'<tspan fill="url(#party)">P</tspan><tspan fill="{c["text"]}">arty</tspan></text>',
           f'<text x="64" y="196" font-family="{SANS}" font-size="27" font-weight="600" fill="{c["lead"]}">{escape(sub)}</text>',
           f'<text x="64" y="228" font-family="{SANS}" font-size="17" fill="{c["small"]}">No interpreter in the binary. '
           'Its runtime library is Python too, compiled by itself.</text>',
           # a terminal: dark in both, as terminals are
           '<g transform="translate(742,58)">',
           f'<rect width="398" height="168" rx="14" fill="{box}" stroke="{box_line}" stroke-opacity="{box_line_opacity}"/>',
           '<circle cx="24" cy="22" r="6" fill="#ff5f57"/><circle cx="44" cy="22" r="6" fill="#febc2e"/>'
           '<circle cx="64" cy="22" r="6" fill="#28c840"/>',
           f'<text font-family="{MONO}" font-size="16" fill="#efe7f4">',
           '<tspan x="24" y="62"><tspan fill="#ffcb4b">$</tspan> party fib.py</tspan>',
           '<tspan x="24" y="88"><tspan fill="#ffcb4b">$</tspan> ./fib</tspan>',
           '<tspan x="24" y="114" fill="#a497ae">14930352</tspan>',
           '<tspan x="24" y="140"><tspan fill="#ffcb4b">$</tspan> </tspan></text>',
           '<rect x="46" y="126" width="10" height="18" fill="#ffcb4b"><animate attributeName="opacity" values="1;1;0;0" '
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
        save(f"pipeline-{theme}.svg", pipeline(theme))


if __name__ == "__main__":
    main()
