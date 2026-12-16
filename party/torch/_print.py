"""How a tensor is printed: PyTorch's layout."""
import math

OPTIONS = {"precision": 4, "threshold": 1000, "edgeitems": 3, "linewidth": 80, "sci_mode": None}


def set_printoptions(precision=None, threshold=None, edgeitems=None, linewidth=None, profile=None, sci_mode=None):
    if profile in ("default", "short", "full"):
        OPTIONS.update(precision=2 if profile == "short" else 4, threshold=math.inf if profile == "full" else 1000, edgeitems=2 if profile == "short" else 3, linewidth=80)
    for name, value in (("precision", precision), ("threshold", threshold), ("edgeitems", edgeitems), ("linewidth", linewidth)):
        if value is not None:
            OPTIONS[name] = value
    OPTIONS["sci_mode"] = sci_mode


class _Format:
    """One width and one way of writing for all the numbers that will be shown."""

    def __init__(self, numbers, floats):
        self.floats, self.whole, self.sci, self.width = floats, True, False, 1
        p = OPTIONS["precision"]
        if not floats:
            self.width = max([1] + [len(str(x)) for x in numbers])
            return
        real = [abs(x) for x in numbers if math.isfinite(x) and x != 0]
        signed = [x for x in numbers if math.isfinite(x) and x != 0]
        if not real:
            return
        low, high = min(real), max(real)
        self.whole = all(x == math.ceil(x) for x in signed)
        if self.whole:
            self.sci = high / low > 1000.0 or high > 1.0e8
            texts = [f"{x:.{p}e}" if self.sci else f"{x:.0f}" for x in signed]
            self.width = max([1] + [len(t) + (0 if self.sci else 1) for t in texts])
        else:
            self.sci = high / low > 1000.0 or high > 1.0e8 or low < 1.0e-4
            self.width = max([1] + [len(f"{x:.{p}e}" if self.sci else f"{x:.{p}f}") for x in signed])
        if OPTIONS["sci_mode"] is not None:
            self.sci = OPTIONS["sci_mode"]

    def __call__(self, x):
        p = OPTIONS["precision"]
        if not self.floats:
            text = str(x)
        elif self.sci:
            text = f"{x:{self.width}.{p}e}"
        elif self.whole:
            text = f"{x:.0f}" + ("." if math.isfinite(x) else "")
        else:
            text = f"{x:.{p}f}"
        return text.rjust(self.width)


def _edges(data, depth, summarize):
    """The rows that are shown of a nested list."""
    n = OPTIONS["edgeitems"]
    return list(data[:n]) + list(data[-n:]) if summarize and len(data) > 2 * n else list(data)


def _flat(data, depth, summarize):
    if depth == 0:
        return [data]
    rows = _edges(data, depth, summarize)
    return rows if depth == 1 else [x for row in rows for x in _flat(row, depth - 1, summarize)]


def _rows(data, depth, indent, summarize, one, width):
    n = OPTIONS["edgeitems"]
    cut = summarize and len(data) > 2 * n
    if depth == 1:
        each = max(1, int(math.floor((OPTIONS["linewidth"] - indent) / (width + 2))))
        texts = [one(x) for x in data[:n]] + [" ..."] + [one(x) for x in data[-n:]] if cut else [one(x) for x in data]
        lines = [texts[i:i + each] for i in range(0, len(texts), each)]
        return "[" + ("," + "\n" + " " * (indent + 1)).join(", ".join(line) for line in lines) + "]"
    parts = [_rows(row, depth - 1, indent + 1, summarize, one, width) for row in (_edges(data, depth, summarize))]
    if cut:
        parts.insert(n, "...")
    return "[" + ("," + "\n" * (depth - 1) + " " * (indent + 1)).join(parts) + "]"


def show(t, default):
    """repr of a tensor: its numbers, then what is not the usual about it."""
    a, d = t._a, t.dtype
    prefix, more = "tensor(", []
    if a.size == 0:
        if a.ndim != 1:
            more.append(f"size={tuple(a.shape)}")
        if d is not default:
            more.append(f"dtype={d}")
        text = "[]"
    else:
        if not (d is default or d.name in ("int64", "bool") or (d.category == 3 and d is default.to_complex())):
            more.append(f"dtype={d}")
        data, depth = a.tolist(), a.ndim
        summarize = a.size > OPTIONS["threshold"]
        shown = _flat(data, depth, summarize)
        if d.category == 3:
            re, im = _Format([z.real for z in shown], True), _Format([z.imag for z in shown], True)

            def one(z):
                i = im(z.imag).lstrip()
                return re(z.real) + (i + "j" if i[0] in "+-" else "+" + i + "j")
            width = re.width + im.width + 1
        else:
            one = _Format(shown, d.category == 2)
            width = one.width
        text = one(data) if depth == 0 else _rows(data, depth, len(prefix), summarize, one, width)
    if t.grad_fn is not None:
        more.append(f"grad_fn=<{t.grad_fn._name}>")
    elif t._wants:
        more.append("requires_grad=True")
    out, last = [prefix + text], len(prefix + text) - (prefix + text).rfind("\n") + 1
    indent = len(prefix)
    for extra in more:
        if last + len(extra) + 2 > OPTIONS["linewidth"]:
            out.append(",\n" + " " * indent + extra)
            last = indent + len(extra)
        else:
            out.append(", " + extra)
            last += len(extra) + 2
    return "".join(out) + ")"
