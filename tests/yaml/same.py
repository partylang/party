"""party.yaml against PyYAML: the same objects, texts, tokens, events, places and errors, on texts and objects made at random.

    python tests/yaml/same.py [seconds] [seed]          a Python that has PyYAML

Three sources of texts: what PyYAML writes for random objects, real-looking documents with random changes, and lines put
together from pieces that mean something in YAML. Most of the last two are wrong somewhere, and then the error has to be
the same, word for word.
"""
import datetime
import io
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import yaml as R

import party.yaml as M

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 20
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
rnd = random.Random(seed)

DOCUMENTS = ["""\
version: "3.8"
services:
  web: &web
    image: "nginx:1.25"
    ports: ["80:80", '443:443']
    environment:
      - DEBUG=1
      - NAME=a b   # a comment
    deploy: {replicas: 2, resources: {limits: {cpus: '0.5', memory: 50M}}}
  api:
    <<: *web
    command: >-
      python -m app
      --port 8000

      --verbose
    healthcheck:
      test: |
        curl -f http://localhost/
          || exit 1
      interval: 30s
volumes: {}
""", """\
%YAML 1.1
---
- 12
- -0x1F
- 0b101
- 017
- 1_000
- 190:20:30
- 3.14
- -.5
- 1.5e+3
- 1e3
- .inf
- -.INF
- .nan
- ~
-
- null
- Yes
- off
- 2001-12-14
- 2001-12-14t21:59:43.10-05:00
- 2001-12-14 21:59:43.10 Z
- 2001-12-15
- "tab\\t \\x41 \\u263A \\U0001F600 \\
   folded"
- 'it''s

  two'
- plain text
  over lines

  and more
...
---
second: doc
""", """\
name: Build
on:
  push:
    branches: [ main, 'release/**' ]
  pull_request:
jobs:
  test:
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [ubuntu-latest, macos-latest]
        python: ["3.12", "3.13", 3.14]
        include:
        - os: ubuntu-latest
          python: 3.15
        - {os: windows-latest, python: 3.15}
    steps:
    - uses: actions/checkout@v4
    - name: Run
      run: |
        pip install .
        pytest -q

    - name: Last
      if: always() && github.event_name == 'push'
      with:
        path: |-
          a
           b

        empty: ""
""", """\
? [a, b]
: {c: d, e}
? |
  block key
: - one
  - - nested
    - k: v
      w: x
  -
    z
a: !!str 12
b: !!int "3"
c: !!float 1
d: !!set {x, y}
e: !!omap [a: 1, b: 2]
f: !!pairs [a: 1, a: 2]
g: !!binary aGVsbG8=
h: &A1 [1, *A1]
i: !local thing
j: {"q":1, 'r':2, s:3, t: , u}
k: !!python/tuple [1, 2]
l: !!python/name:os.path.join ""
\xe9t\xe9: caf\xe9 \u65e5\u672c \U0001f600
"""]
PIECES = ["a", "b: ", "c:", "- ", "-", "? ", ": ", ":", "[", "]", "{", "}", ", ", ",", "&a ", "*a", "&b", "*b ", "!x ", "!!str ", "!!int ", "!<tag:x> ", "! ", "|", ">", "|-\n", ">+\n",
          "|2\n", "'", '"', "''", "\\n", "\\x4", "#", " #c", " ", "  ", "\n", "\n", "\n  ", "\n    ", "\n- ", "\n  - ", "\t", "---", "\n---\n", "\n...\n", "%YAML 1.1\n", "%TAG ! tag:x,1:\n", "1", "-1.5",
          "0x1f", "1:30", "yes", "~", "null", "<<: ", "=", "2001-01-01", "x y", "\xe9", "\u2028", "\x85", "\ufeff", "\r\n", "\r", "@", "`", "%", "k1: v1\n", "k2: v2\n", "- i\n", "long " * 20]


def mutated():
    text = list(rnd.choice(DOCUMENTS) if rnd.random() < .7 else R.dump(thing(3), allow_unicode=True, default_flow_style=rnd.choice((True, False, None))))
    for _ in range(rnd.choice((0, 1, 1, 1, 2, 3, 6))):
        if not text:
            break
        i = rnd.randrange(len(text))
        how = rnd.random()
        if how < .3:
            del text[i:i + rnd.choice((1, 1, 2, 5, 20))]
        elif how < .7:
            text.insert(i, rnd.choice(PIECES))
        elif how < .85:
            text[i] = rnd.choice(PIECES)
        else:
            j = rnd.randrange(len(text))
            text[i:i] = text[j:j + rnd.randrange(30)]
    return "".join(text)


def soup():
    return "".join(rnd.choice(PIECES) for _ in range(rnd.randrange(1, 14)))


WORDS = ["", "a", "key", "yes", "No", "null", "~", "123", "-5", "1.5", "1e5", "0x1f", "1:30", "2001-01-01", "a b", " a", "a ", "a: b", "a:b", "a #b", "a#b", "- a", "-a", "?", "? a", ":", "!x", "&x", "*x",
         "|", ">", "%", "@", "`", "'", '"', "it's", 'say "hi"', "[a]", "{a}", "a,b", "a, b", "line\n", "two\nlines", "two\n\nlines\n", " lead\nx", "x\n y", "tab\there", "\ttab", "caf\xe9", "\u65e5\u672c\u8a9e",
         "\U0001f600", "\x07", "\x85", "\u2028", "\ufeff", "---", "...", "--- a", "word " * 30, "x" * 130, "x" * 122, "a  b  " * 20, "=", "<<", "\\", "a\\b", "#", "a\r\nb", "\x7f", "\xa0", "wo'rd " * 25, "\xe9 " * 60]


def thing(depth):
    """An object at random; now and then with a part that comes twice."""
    r = rnd.random()
    if depth and r < .45:
        kind = rnd.random()
        items = [thing(depth - 1) for _ in range(rnd.randrange(5))]
        if items and rnd.random() < .12:
            items.append(rnd.choice(items))
        if kind < .45:
            return items
        if kind < .55:
            return tuple(items)
        if kind < .6:
            return set(rnd.sample(WORDS, rnd.randrange(3)))
        return {(rnd.choice(WORDS) if rnd.random() < .85 else rnd.choice((1, 2.5, None, True, (1, 2), datetime.date(2020, 1, 2)))): v for v in items}
    if r < .7:
        return rnd.choice(WORDS)
    if r < .8:
        return rnd.choice((0, 1, -1, 12345678901234567890, -7, rnd.randrange(-10**6, 10**6)))
    if r < .88:
        return rnd.choice((0.0, -0.0, 1.5, 1e100, 1e16, 1e-7, math.inf, -math.inf, math.nan, rnd.random()))
    return rnd.choice((None, True, False, b"bytes", b"", bytes(range(70)), datetime.date(2024, 2, 29), datetime.datetime(2024, 2, 29, 1, 2, 3, 400),
                       datetime.datetime(2024, 2, 29, 1, 2, 3, tzinfo=datetime.timezone(datetime.timedelta(hours=-5)))))


def told(x, seen=None):
    """An object as text: types, order, and which parts are the same object."""
    seen = {} if seen is None else seen
    if isinstance(x, (list, tuple, dict, set)) and x != ():
        if id(x) in seen:
            return f"<{seen[id(x)]}>"
        seen[id(x)] = len(seen)
        if isinstance(x, dict):
            return f"{type(x).__name__}{{" + ", ".join(told(k, seen) + ": " + told(v, seen) for k, v in x.items()) + "}"
        if isinstance(x, set):
            return "set" + repr(sorted(map(repr, x)))
        return f"{type(x).__name__}[" + ", ".join(told(v, seen) for v in x) + "]"
    return f"{type(x).__name__} {x!r}"


DUMPERS = {}


def families(Y):
    """Loaders and dumpers as programs change them."""
    import re

    class Added(Y.SafeLoader):
        pass
    Added.add_constructor("!local", lambda loader, node: ("local", loader.construct_scalar(node)))
    Added.add_multi_constructor("!x", lambda loader, rest, node: ("x", rest, node.id))
    Added.add_implicit_resolver("!env", re.compile(r"\$\{.*\}"), None)
    Added.add_constructor("!env", lambda loader, node: "ENV")

    class NoBools(Y.SafeLoader):
        yaml_implicit_resolvers = {c: [(tag, p) for tag, p in known if not tag.endswith((":bool", ":timestamp"))] for c, known in Y.SafeLoader.yaml_implicit_resolvers.items()}

    class Pairs(Y.SafeLoader):
        pass
    Pairs.add_constructor(Y.resolver.BaseResolver.DEFAULT_MAPPING_TAG, lambda loader, node: tuple(loader.construct_pairs(node, deep=True)))

    class Lines(Y.SafeLoader):
        def construct_mapping(self, node, deep=False):
            return {**super().construct_mapping(node, deep=deep), "__line__": node.start_mark.line}

    class Composed(Y.FullLoader):
        def compose_node(self, parent, index):
            node = super().compose_node(parent, index)
            node.seen = self.line
            return node

    class Own(Y.SafeLoader):
        pass
    Own.yaml_constructors = {**Own.yaml_constructors, "tag:yaml.org,2002:float": lambda loader, node: "F" + node.value}

    class Further(Y.SafeDumper):
        def increase_indent(self, flow=False, indentless=False):
            return super().increase_indent(flow, False)

    class Further2(Y.Dumper):
        def increase_indent(self, flow=False, *args, **kwargs):
            return super().increase_indent(flow=flow, indentless=False)

    class Airy(Y.SafeDumper):
        def increase_indent(self, flow=False, indentless=False):
            return super().increase_indent(flow, True)

        def write_line_break(self, data=None):
            super().write_line_break(data)
            if len(self.indents) == 1:
                super().write_line_break()

    class Literal(Y.SafeDumper):
        def ignore_aliases(self, data):
            return True
    Literal.add_representer(str, lambda dumper, data: dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|" if "\n" in data else None))
    DUMPERS.update(dict.fromkeys(("Further", "Further2", "Airy", "Literal")))
    return dict(Further=Further, Further2=Further2, Airy=Airy, Literal=Literal, Added=Added, NoBools=NoBools, Pairs=Pairs, Lines=Lines, Composed=Composed, Own=Own)


FAMILIES = {id(Y): families(Y) for Y in (R, M)}


def cls_of(Y, name):
    return FAMILIES[id(Y)].get(name) or getattr(Y, name)


def marks(x):
    return "".join(f" {m.name} {m.index},{m.line},{m.column},{m.pointer}" if m is not None else " -" for m in (x.start_mark, x.end_mark))


def node(x, seen):
    if id(x) in seen:
        return "<again>"
    seen[id(x)] = 1
    inner = x.value if isinstance(x.value, str) else [node(v, seen) if not isinstance(v, tuple) else [node(w, seen) for w in v] for v in x.value]
    return f"{type(x).__name__} {x.tag} {inner!r} {getattr(x, 'style', None)} {getattr(x, 'flow_style', None)}{marks(x)}"


def outcome(f, *args):
    try:
        return f(*args)
    except RecursionError:
        return "RecursionError"
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def stream_of(text, how):
    if how == "str":
        return text
    data = text.encode("utf-8", "surrogatepass")
    if how == "bytes":
        return data
    if how == "utf-16":
        return text.encode("utf-16", "surrogatepass")
    s = io.StringIO(text, newline="") if how == "file" else io.BytesIO(data)
    s.name = "some.yaml"
    return s


READERS = {
    "load": lambda Y, s, L: told(Y.load(s, cls_of(Y, L))),
    "load_all": lambda Y, s, L: [told(x) for x in Y.load_all(s, cls_of(Y, L))],
    "scan": lambda Y, s, L: [repr(t) + marks(t) for t in Y.scan(s, cls_of(Y, L))],
    "parse": lambda Y, s, L: [repr(e) + marks(e) + str(getattr(e, "style", "")) + str(getattr(e, "flow_style", "")) + str(getattr(e, "explicit", "")) for e in Y.parse(s, cls_of(Y, L))],
    "compose": lambda Y, s, L: node(Y.compose(s, cls_of(Y, L)), {}),
    "compose_all": lambda Y, s, L: [node(x, {}) for x in Y.compose_all(s, cls_of(Y, L))]}


def reading():
    text = rnd.choice((mutated, mutated, soup))()
    how = rnd.choice(("str", "str", "bytes", "file", "binary file", "utf-16"))
    what = rnd.choice(("load", "load", "load", "load_all", "load_all", "scan", "parse", "compose", "compose_all"))
    which = rnd.choice(("SafeLoader", "SafeLoader", "FullLoader", "UnsafeLoader", "BaseLoader", "Loader", *(n for n in FAMILIES[id(R)] if n not in DUMPERS)))
    if how == "utf-16" and any(0xD800 <= ord(c) < 0xE000 for c in text):
        how = "str"
    return (what, which, how, text), *(outcome(READERS[what], Y, stream_of(text, how), which) for Y in (R, M))


def writing():
    data = thing(4)
    options = {}
    for name, values in {"default_flow_style": (True, False, None), "indent": (2, 4, 7, 1), "width": (20, 40, 200, 5, math.inf), "allow_unicode": (True, False), "sort_keys": (False, True),
                         "explicit_start": (True,), "explicit_end": (True,), "default_style": ("'", '"', "|", ">"), "canonical": (True,), "line_break": ("\r\n", "\r"), "encoding": ("utf-8", "utf-16"),
                         "version": ((1, 1),), "tags": ({"!e!": "tag:yaml.org,2002:"},)}.items():
        if rnd.random() < (.35 if name in ("default_flow_style", "indent", "width", "allow_unicode", "sort_keys") else .06):
            options[name] = rnd.choice(values)
    which = rnd.choice(("Dumper", "SafeDumper", "Dumper", "SafeDumper", *DUMPERS))
    if rnd.random() < .2:
        return ("dump_all", which, options, data), *(outcome(lambda: Y.dump_all([data, 1, data, "a"], Dumper=cls_of(Y, which), **options)) for Y in (R, M))
    return ("dump", which, options, data), *(outcome(lambda: Y.dump(data, Dumper=cls_of(Y, which), **options)) for Y in (R, M))


def sorts():
    """Objects of all sorts of classes: which of them are only their __dict__ is decided once for each class, and has to be right."""
    import collections
    import dataclasses
    import decimal
    import enum
    import fractions
    import pathlib
    import types

    class Plain:
        def __init__(self, **k):
            self.__dict__.update(k)

    class Slots:
        __slots__ = ("a",)

        def __init__(self):
            self.a = 1

    class Both(Plain):
        __slots__ = ("z",)

    class State(Plain):
        def __getstate__(self):
            return {"only": 1}

    class Reduced(Plain):
        def __reduce__(self):
            return Plain, (), {"r": 1}

    class NewArgs(Plain):
        def __getnewargs__(self):
            return ()

    class Dynamic(Plain):
        def __getattr__(self, name):
            raise AttributeError(name)

    class OwnDict(Plain):
        __dict__ = property(lambda self: {"other": 2})

        def __init__(self):
            pass

    class List(list):
        pass

    class Tuple(tuple):
        pass

    class Number(int):
        pass

    class Text(str):
        pass

    class Colour(enum.Enum):
        RED = 1

    @dataclasses.dataclass
    class Data:
        x: int
        y: str = "b: c"
    for cls in (Plain, Slots, Both, State, Reduced, NewArgs, Dynamic, OwnDict, List, Tuple, Number, Text, Colour, Data):
        cls.__qualname__, cls.__module__ = cls.__name__, "some.module"
    again, itself, odd, both = Plain(v=2), Plain(a=1, b=[1, 2]), Plain(a=1), Both(b=1)
    itself.me, both.z = itself, 5
    odd.__dict__["__reduce_ex__"] = lambda n: (Plain, (), {"k": 1})
    return [Plain(), itself, [again, again, {"k": again}], Slots(), both, State(a=1), Reduced(), NewArgs(a=1), Dynamic(a=1), OwnDict(), List([1]), Tuple((1,)), Number(3), Text("t"), Colour.RED,
            Data(1), odd, Plain(**{"b: ": 1, "": 2}), Plain(d=Plain(d=Plain(d=[]))), {Plain: 1}, fractions.Fraction(1, 3), decimal.Decimal("1.5"), collections.OrderedDict(a=1),
            collections.defaultdict(list, a=[1]), collections.Counter("aab"), types.SimpleNamespace(a=1), pathlib.PurePosixPath("/a"), Plain, len, sys, 1 + 2j, ValueError("x"), frozenset([1]),
            bytearray(b"ab"), range(3), lambda: 1, again.__init__]


def objects():
    count = bad = 0
    for thing in sorts():
        for which in ("Dumper", "SafeDumper", "CDumper", "CSafeDumper"):
            for options in ({}, {"default_flow_style": True}, {"default_flow_style": None}, {"sort_keys": False}, {"explicit_start": True, "width": 20}):
                a, b = (outcome(lambda: Y.dump(thing, Dumper=getattr(Y, which), **options)) for Y in (R, M))
                count += 1
                if a != b:
                    bad += 1
                    print(f"DIFFERENT {type(thing).__name__} {which} {options}\n  PyYAML {a!r:.300}\n  party  {b!r:.300}")
    print(f"objects of all sorts: {count} cases, {bad} different")
    return bad


def main():
    quick = {}

    def counting(name):
        native, tally = getattr(M._quick, name), quick.setdefault(name, [0, 0])

        def counted(*args):
            got = native(*args)
            tally[got is NotImplemented] += 1
            return got
        setattr(M._quick, name, counted)
    counting("_read")
    counting("_write")
    count, bad, fine, until = {}, 0, 0, time.monotonic() + seconds
    while time.monotonic() < until:
        case, a, b = (reading if rnd.random() < .6 else writing)()
        count[case[0]] = count.get(case[0], 0) + 1
        fine += not (isinstance(a, str) and ("Error: " in a[:40] or a == "RecursionError"))
        if a != b:
            bad += 1
            if bad <= 8:
                print(f"DIFFERENT {case[:3]}\n  {case[3]!r:.600}\n  PyYAML {a!r:.700}\n  party  {b!r:.700}")
    print(f"{sum(count.values())} cases ({fine} without an error in PyYAML), {bad} different; natively read {quick['_read'][0]} of {sum(quick['_read'])} tried, written {quick['_write'][0]} of {sum(quick['_write'])}", count)
    return 1 if objects() + bad else 0


if __name__ == "__main__":
    sys.exit(main())
