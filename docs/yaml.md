# party.yaml

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

The YAML cup (a cup is a Party package): PyYAML's interface and PyYAML's
answers. A program runs with its import changed and nothing else:

```python
import party.yaml as yaml

config = yaml.safe_load(open("config.yaml"))
print(yaml.safe_dump(config))
```

For a program or package that says `import yaml` itself:
`from party import cups; cups.stand_in("yaml")`, or
`python3 -m party.cups program.py`. PyYAML need not be installed.

## How fast it is

Milliseconds, the best of several runs, on an Apple M5 Max with Python 3.15 and
PyYAML 6.0.5: as `yaml.safe_load` runs it, and over libyaml, the C library that
`CSafeLoader` uses (`tests/yaml/measure.py`).

| | PyYAML | libyaml | party.yaml | against PyYAML | against libyaml |
|---|---:|---:|---:|---:|---:|
| load, 3 lines | 0.056 | 0.007 | 0.003 | **18×** | **2.4×** |
| load, 100 KB | 71.1 | 8.26 | 0.282 | **252×** | **29×** |
| load, 100 KB in brackets | 75.2 | 8.57 | 0.286 | **263×** | **30×** |
| load with a tag of one's own | 72.4 | 8.34 | 5.90 | **12×** | **1.4×** |
| dump, 3 lines | 0.032 | 0.008 | 0.003 | **10×** | **2.6×** |
| dump, 100 KB | 39.1 | 7.78 | 0.499 | **78×** | **16×** |
| dump 500 objects of a class | 13.2 | 3.40 | 12.5 | 1.1× | 0.3× |
| `compose` | 67.8 | 5.08 | 1.84 | **37×** | **2.8×** |
| `parse` | 61.1 | 4.24 | 45.7 | 1.3× | 0.1× |
| `scan` | 46.2 | 5.65 | 36.6 | 1.3× | 0.2× |
| `serialize` | 34.6 | 4.22 | 25.2 | 1.4× | 0.2× |
| `emit` | 25.0 | 1.43 | 15.8 | 1.6× | 0.1× |

The last four, and objects with a representer of their own, are still worked
in Python: faster than PyYAML, slower than libyaml.

## The same answers

`tests/yaml/same.py` makes texts and objects at random, real documents with
random changes among them, and compares everything with PyYAML: the objects
and which of them are one and the same, the written text, tokens, events and
nodes with their places, and the errors word for word. It takes loaders and
dumpers that were changed in the usual ways too. In the last run on four
cores, 1,493,410 cases, none was different.

`CSafeLoader`, `CSafeDumper` and the others over libyaml are there. libyaml
has some ways of its own (a tab may stand between things, no `...` after a
single word), and these classes follow them: of 20,000 objects all were
written as libyaml writes them, of 20,000 texts all but 16 were read alike
(`tests/yaml/libyaml.py`).

## How it works

Loading goes straight from the characters to the objects, without the tokens,
events and nodes in between: one function for each kind of thing, written in
Party and compiled (`party/yaml/_native.py`). It knows the YAML that people
write. Where it is not sure, at a tag, a tab or anything that may be wrong, it
gives up without a word, and PyYAML's steps, as Python classes with the same
names and methods, read the text from the start and say what is wrong and where.

A class that overrides a method goes the long way too. One that only adds
constructors, resolvers or representers does not lose the fast one: a text
without its tags is read as ever, and for one with them the tree of nodes is
made natively and only the rest is Python.

## What is different

- **The words of libyaml's errors.** `CSafeLoader` says what `SafeLoader` says.
- **Writing to a stream** is one `write()` with the whole text, not one for
  every word.
- A YAML error in a stream leaves it read to its end, not to the place of the error.
- **ARM64 Macs only**, like the rest of Party's loops.
