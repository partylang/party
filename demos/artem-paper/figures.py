#!/usr/bin/env python3
"""Draw the figures of README.md from what measure.py wrote: the point clouds
in build/points/, output.txt and results.json. Plain Python, no dependencies.

    python3 measure.py && python3 figures.py
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
POINTS = os.path.join(HERE, "build", "points")
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
# Three series colours, all from the Party icon (its blue, its flame orange,
# its magenta), checked with the palette validator on each surface, every pair;
# every series is also named in words, and the README has the numbers as tables.
THEMES = {
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#303030",
             "weak": "#008ee6", "strong": "#ff4e0d", "guided": "#e81ca2", "bar": "#e81ca2", "band": "#2a2a2a"},
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e4e4e4",
              "weak": "#008ee6", "strong": "#ff4e0d", "guided": "#e81ca2", "bar": "#e81ca2", "band": "#f0f0f0"},
}
WHAT = {"deficit": "exact posterior at 120,000 noisy points", "retrain": "7,168 retrained models, up to 4,096 points each",
        "checkpoint": "12,288 models: checkpoints and independent", "rule": "fitting the rule at 6 noise levels",
        "samplers": "three samplers, 9 step counts, and the MMD", "guided": "guided sampling with two models"}


def cloud(name):
    xs, ys = [], []
    with open(os.path.join(POINTS, name)) as f:
        for line in f:
            x, y = line.split()
            xs.append(float(x))
            ys.append(float(y))
    return xs, ys


def covariance(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cxx = sum((x - mx) ** 2 for x in xs) / (n - 1)
    cyy = sum((y - my) ** 2 for y in ys) / (n - 1)
    cxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n - 1)
    return mx, my, cxx, cxy, cyy


def text(x, y, s, fill, size=13, anchor="start", weight="400"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{SANS}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{s}</text>')


def frame(width, height, theme, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'role="img">\n<rect width="{width}" height="{height}" rx="10" fill="{theme["surface"]}"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def save(name, svg):
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    with open(os.path.join(HERE, "figures", name), "w", encoding="utf-8") as f:
        f.write(svg)
    print("wrote", os.path.join("figures", name))


# ---- figure 2: retrained models and guidance ------------------------------

def ellipse(to_px, scale, mx, my, cxx, cxy, cyy, stroke, dash=""):
    """The one-standard-deviation ellipse of a covariance."""
    mean, diff = (cxx + cyy) / 2, math.hypot((cxx - cyy) / 2, cxy)
    angle = math.degrees(0.5 * math.atan2(2 * cxy, cxx - cyy))
    px, py = to_px(mx, my)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<ellipse cx="{px:.1f}" cy="{py:.1f}" rx="{math.sqrt(mean + diff) * scale:.1f}" '
            f'ry="{math.sqrt(max(mean - diff, 0)) * scale:.1f}" transform="rotate({-angle:.2f} {px:.1f} {py:.1f})" '
            f'fill="none" stroke="{stroke}" stroke-width="2"{extra}/>')


def figure2(theme_name):
    t = THEMES[theme_name]
    with open(os.path.join(POINTS, "posterior.txt")) as f:
        xt, yt, mx, my, cxx, cxy, cyy = (float(v) for v in f.read().split())
    weak, strong, guided = cloud("retrained-64.txt"), cloud("retrained-512.txt"), cloud("guided-64-512.txt")
    width, height, panel_w, panel_h, top = 960, 400, 440, 220, 120
    scale = panel_w / 3.4       # pixels per unit: 3.4 units wide, 1.7 high
    body = [text(24, 34, "One noisy input, 1,024 retrained models per training-set size", t["text"], 17, weight="600"),
            text(24, 56, "Each dot is one model's prediction of the clean point. The dashed ellipse is the exact "
                 "posterior covariance (one standard deviation).", t["muted"], 13)]
    panels = [(24, "Trained models scatter in a scaled-down copy of it",
               [(weak, "weak", "weak: 64 training points"), (strong, "strong", "strong: 512 training points")]),
              (496, "Guidance scales the scatter back up to it",
               [(guided, "guided", "guided: weak + w* (strong - weak)")])]
    for left, title, series in panels:
        def to_px(x, y, left=left):
            return left + panel_w / 2 + (x - mx) * scale, top + panel_h / 2 - (y - my) * scale
        body.append(f'<rect x="{left}" y="{top}" width="{panel_w}" height="{panel_h}" rx="6" fill="none" '
                    f'stroke="{t["grid"]}"/>')
        body.append(text(left, top - 34, title, t["text"], 14, weight="600"))
        legend_x = left
        for (xs, ys), key, label in series:
            body.append(f'<circle cx="{legend_x + 5}" cy="{top - 17}" r="5" fill="{t[key]}"/>')
            body.append(text(legend_x + 16, top - 12, label, t["muted"], 12))
            legend_x += 30 + 6.6 * len(label)
            dots = []
            for x, y in zip(xs, ys):
                px, py = to_px(x, y)
                if left + 2 < px < left + panel_w - 2 and top + 2 < py < top + panel_h - 2:
                    dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.6"/>')
            body.append(f'<g fill="{t[key]}" fill-opacity="0.55">' + "".join(dots) + "</g>")
            if key == "guided":
                body.append(ellipse(to_px, scale, *covariance(xs, ys), t[key]))
        body.append(ellipse(to_px, scale, mx, my, cxx, cxy, cyy, t["text"], "6 5"))
        px, py = to_px(mx, my)
        body.append(f'<path d="M{px - 5:.1f},{py - 5:.1f} l10,10 m0,-10 l-10,10" stroke="{t["text"]}" stroke-width="2"/>')
    body.append(text(24, top + panel_h + 26, "Left: the spread of the predictions is 7.6% (64 points) and 0.9% "
                     "(512 points) of the posterior's, along the same axis.", t["muted"], 12.5))
    body.append(text(24, top + panel_h + 46, "Right: at the scale the paper's equation 14 gives, the guided predictions "
                     "(solid ellipse: their own covariance) match the posterior's covariance.", t["muted"], 12.5))
    save(f"figure2-{theme_name}.svg", frame(width, height, t, body))


# ---- figure 5a: samplers ----------------------------------------------------

def sampler_rows():
    """(steps, mean, mean + covariance, full posterior) and the noise floor, from output.txt."""
    rows, floor, inside = [], 0.0, False
    with open(os.path.join(HERE, "output.txt")) as f:
        for line in f:
            if line.startswith("5. "):
                inside = True
            elif inside and "score at most" in line:
                floor = float(line.split("at most")[1].split()[0])
            elif inside and line.strip() == "":
                break
            elif inside:
                parts = line.split()
                if len(parts) == 4 and parts[0].isdigit():
                    rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
    return rows, floor


def samplers(theme_name):
    t = THEMES[theme_name]
    rows, floor = sampler_rows()
    width, height, left, top, plot_w, plot_h = 760, 400, 78, 84, 640, 250
    lo, hi = math.log10(floor) - 0.15, 0.3

    def px(steps):
        return left + plot_w * math.log2(steps) / math.log2(rows[-1][0])

    def py(value):
        return top + plot_h * (hi - math.log10(max(value, floor))) / (hi - lo)

    body = [text(24, 34, "Samplers that know the posterior's covariance need fewer steps", t["text"], 17, weight="600"),
            text(24, 56, "Squared MMD between 2,000 samples and the data, against the number of sampling steps. Lower is better.",
                 t["muted"], 13)]
    for power in range(-3, 1):
        y = py(10.0 ** power)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{t["grid"]}"/>')
        body.append(text(left - 10, y + 4, "1" if power == 0 else f"10<tspan dy=\"-5\" font-size=\"9\">{power}</tspan>",
                         t["muted"], 12, "end"))
    body.append(f'<rect x="{left}" y="{py(floor):.1f}" width="{plot_w}" height="{top + plot_h - py(floor):.1f}" fill="{t["band"]}"/>')
    body.append(text(left + plot_w, py(floor) - 12, "noise floor: what exact data samples score", t["muted"], 11.5, "end"))
    for steps, *_ in rows:
        body.append(text(px(steps), top + plot_h + 20, str(steps), t["muted"], 12, "middle"))
    body.append(text(left + plot_w / 2, top + plot_h + 42, "sampling steps", t["muted"], 12, "middle"))
    for column, key, label, dy in [(1, "weak", "posterior mean only (DDIM)", -10), (2, "strong", "mean + covariance", -10),
                                   (3, "guided", "full posterior", -10)]:
        pts = [(px(r[0]), py(r[column])) for r in rows]
        body.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{t[key]}" '
                    f'stroke-width="2" stroke-linejoin="round"/>')
        body += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{t[key]}" stroke="{t["surface"]}" stroke-width="2"/>'
                 for x, y in pts]
        body.append(text(pts[0][0] + 12, pts[0][1] + dy, label, t["text"], 12.5))
    save(f"samplers-{theme_name}.svg", frame(width, height, t, body))


# ---- performance ------------------------------------------------------------

def speed(theme_name):
    t = THEMES[theme_name]
    with open(os.path.join(HERE, "results.json")) as f:
        data = json.load(f)
    rows = sorted(data["experiments"], key=lambda r: -r["speedup"])
    width, row_h, top, left, plot_w = 860, 44, 84, 300, 330
    height = top + row_h * len(rows) + 56
    most = max(r["speedup"] for r in rows)
    total = data["total"]
    body = [text(24, 34, f"The paper's experiments, {total['speedup']:.1f}× faster as a Party binary", t["text"], 17, weight="600"),
            text(24, 56, f"Same file, same printed numbers. CPython {data['python']}: {total['cpython_seconds']:.1f} s "
                 f"for all six. Party: {total['party_seconds']:.1f} s.", t["muted"], 13)]
    for k, r in enumerate(rows):
        y = top + k * row_h
        body.append(text(24, y + 16, r["name"], t["text"], 14, weight="600"))
        body.append(text(24, y + 32, WHAT[r["name"]], t["muted"], 11.5))
        w = max(plot_w * r["speedup"] / most, 6)
        body.append(f'<path d="M{left},{y + 6} h{w - 4:.1f} a4,4 0 0 1 4,4 v12 a4,4 0 0 1 -4,4 h-{w - 4:.1f} z" fill="{t["bar"]}"/>')
        body.append(text(left + w + 10, y + 21, f"{r['speedup']:.1f}×", t["text"], 14, weight="600"))
        body.append(text(left + w + 58, y + 21, f"{r['cpython_seconds']:.2f} s to {r['party_seconds']:.2f} s", t["muted"], 12.5))
    body.append(text(24, height - 20, "Whole-process wall-clock time, best of the runs, measured by measure.py.", t["muted"], 12))
    save(f"speed-{theme_name}.svg", frame(width, height, t, body))


if __name__ == "__main__":
    for name in THEMES:
        figure2(name)
        samplers(name)
        speed(name)
