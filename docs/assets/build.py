#!/usr/bin/env python3
"""Draws the pictures used by the README and the docs.

    python3 docs/assets/build.py

The speed chart is drawn from bench/results.json (written by
`python3 bench/run.py --json bench/results.json`), so the pictures always
show measured numbers. The service numbers come from
examples/service/measure.py and are recorded in SERVICE below.
"""
import json
import os
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# One hue for magnitude; text stays in text inks. Checked with the palette
# validator against each surface (the light step needs the value labels it has).
THEMES = {
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "bar": "#e76624",
             "box": "#232323", "line": "#4a4a4a"},
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e4e4e4", "bar": "#f47230",
              "box": "#f6f6f6", "line": "#bdbdbd"},
}

# Median milliseconds of the shop service's report endpoint over HTTP, from
# examples/service/measure.py (binary built with `party --hybrid`).
SERVICE = [("analytics in Python", 309.1), ("analytics compiled by PArty", 21.0)]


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
           f'role="img" aria-label="Speed of PArty binaries against CPython {data["python"]}">',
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
           f'role="img" aria-label="How PArty turns a Python file into a binary">',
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


def tile(x, value, label_a, label_b):
    return (f'<g transform="translate({x},262)">'
            f'<rect width="258" height="118" rx="14" fill="#ffffff" fill-opacity="0.045" stroke="#ffffff" stroke-opacity="0.10"/>'
            f'<text x="22" y="62" font-family="{SANS}" font-size="50" font-weight="800" fill="#ffffff">{escape(value)}</text>'
            f'<text x="22" y="86" font-family="{SANS}" font-size="13.5" fill="#d7d2cf">{escape(label_a)}</text>'
            f'<text x="22" y="104" font-family="{SANS}" font-size="13.5" fill="#a39e9b">{escape(label_b)}</text></g>')


def hero(data, org=False):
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
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 420" width="1200" height="420" role="img" '
           'aria-label="PArty: Python compiled straight to ARM64 assembly">',
           '<defs>',
           '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#16090b"/>'
           '<stop offset="0.55" stop-color="#0e0c12"/><stop offset="1" stop-color="#1a0d06"/></linearGradient>',
           '<linearGradient id="fire" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#ff2d55">'
           '<animate attributeName="stop-color" values="#ff2d55;#ff6a00;#ff2d55" dur="5s" repeatCount="indefinite"/></stop>'
           '<stop offset="0.6" stop-color="#ff8a00"><animate attributeName="stop-color" values="#ff8a00;#ffd60a;#ff8a00" '
           'dur="5s" repeatCount="indefinite"/></stop><stop offset="1" stop-color="#ffd60a"/></linearGradient>',
           '<radialGradient id="glow" cx="0.5" cy="0.5" r="0.5"><stop offset="0" stop-color="#ff5a1f" stop-opacity="0.55"/>'
           '<stop offset="1" stop-color="#ff5a1f" stop-opacity="0"/></radialGradient>',
           '<clipPath id="card"><rect width="1200" height="420" rx="22"/></clipPath>',
           '</defs>',
           '<g clip-path="url(#card)">',
           '<rect width="1200" height="420" fill="url(#bg)"/>',
           '<ellipse cx="1040" cy="60" rx="420" ry="300" fill="url(#glow)"/>',
           '<ellipse cx="120" cy="470" rx="380" ry="220" fill="url(#glow)" opacity="0.55"/>',
           f'<text x="60" y="150" font-family="{SANS}" font-size="118" font-weight="900" letter-spacing="-3">'
           '<tspan fill="url(#fire)">PA</tspan><tspan fill="#ffffff">rty</tspan></text>',
           f'<text x="64" y="196" font-family="{SANS}" font-size="27" font-weight="600" fill="#f3eeea">{escape(sub)}</text>',
           f'<text x="64" y="228" font-family="{SANS}" font-size="17" fill="#b5aeaa">No interpreter in the binary. '
           'Its runtime library is Python too, compiled by itself.</text>',
           # a terminal
           '<g transform="translate(742,58)">',
           '<rect width="398" height="168" rx="14" fill="#0a0a0d" stroke="#ffffff" stroke-opacity="0.12"/>',
           '<circle cx="24" cy="22" r="6" fill="#ff5f57"/><circle cx="44" cy="22" r="6" fill="#febc2e"/>'
           '<circle cx="64" cy="22" r="6" fill="#28c840"/>',
           f'<text font-family="{MONO}" font-size="16" fill="#e8e3df">',
           '<tspan x="24" y="62"><tspan fill="#ff8a00">$</tspan> party fib.py</tspan>',
           '<tspan x="24" y="88"><tspan fill="#ff8a00">$</tspan> ./fib</tspan>',
           '<tspan x="24" y="114" fill="#9c9591">14930352</tspan>',
           '<tspan x="24" y="140"><tspan fill="#ff8a00">$</tspan> </tspan></text>',
           '<rect x="46" y="126" width="10" height="18" fill="#ff8a00"><animate attributeName="opacity" values="1;1;0;0" '
           'dur="1.1s" repeatCount="indefinite"/></rect>',
           '</g>']
    for i, (value, a, b) in enumerate(tiles):
        out.append(tile(60 + i * 274, value, a, b))
    out += ['</g>', '</svg>']
    return "\n".join(out) + "\n"


def logo():
    """The square mark: for the organisation's picture."""
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="PArty">
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1b0a0c"/><stop offset="1" stop-color="#0e0c12"/></linearGradient>
<linearGradient id="fire" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#ff2d55"/><stop offset="0.6" stop-color="#ff8a00"/><stop offset="1" stop-color="#ffd60a"/></linearGradient>
<radialGradient id="glow" cx="0.5" cy="0.5" r="0.5"><stop offset="0" stop-color="#ff5a1f" stop-opacity="0.5"/><stop offset="1" stop-color="#ff5a1f" stop-opacity="0"/></radialGradient>
</defs>
<rect width="512" height="512" fill="url(#bg)"/>
<ellipse cx="400" cy="90" rx="330" ry="260" fill="url(#glow)"/>
<text x="256" y="338" text-anchor="middle" font-family="{SANS}" font-size="250" font-weight="900" letter-spacing="-10" fill="url(#fire)">PA</text>
</svg>
'''


def main():
    data = results()
    save("logo.svg", logo())
    save("hero-banner.svg", hero(data))
    save("org-banner.svg", hero(data, org=True))
    for theme in THEMES:
        save(f"speed-{theme}.svg", speed_chart(theme, data))
        save(f"service-{theme}.svg", service_chart(theme))
        save(f"pipeline-{theme}.svg", pipeline(theme))


if __name__ == "__main__":
    main()
