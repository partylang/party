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
| load, 3 lines | 0.057 | 0.007 | 0.003 | **20×** | **2.6×** |
| load, 100 KB | 73.5 | 8.66 | 0.27 | **272×** | **32×** |
| load, 100 KB in brackets | 76.4 | 8.73 | 0.288 | **265×** | **30×** |
| load with a tag of one's own | 74.3 | 8.59 | 6.05 | **12×** | **1.4×** |
| dump, 3 lines | 0.032 | 0.008 | 0.003 | **11×** | **3.0×** |
| dump, 100 KB | 40.2 | 7.96 | 0.508 | **79×** | **16×** |
| dump 500 objects of a class | 13.4 | 3.48 | 0.16 | **84×** | **22×** |
| `compose` | 68.9 | 5.33 | 1.86 | **37×** | **2.9×** |
| `serialize` | 35 | 4.27 | 1.03 | **34×** | **4.2×** |
| `parse` | 62.1 | 4.14 | 46.9 | **1.3×** | 0.1× |
| `scan` | 46.8 | 5.74 | 37.5 | **1.2×** | 0.2× |
| `emit` | 25.4 | 1.53 | 16.3 | **1.6×** | 0.1× |

The last three, as steps by themselves, are still worked in Python: faster than
PyYAML, slower than libyaml.

## The same answers

`tests/yaml/same.py` makes texts and objects at random, real documents with
random changes among them, and compares everything with PyYAML: the objects
and which of them are one and the same, the written text, tokens, events and
nodes with their places, and the errors word for word. It takes loaders and
dumpers that were changed in the usual ways too. In the last run on four
cores, 1,541,828 cases, none was different.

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
made natively and only the rest is Python. Writing is the same the other way
round: an object that is no more than its `__dict__` is written natively, and
for representers of one's own the nodes they make are.

## What is different

- **The words of libyaml's errors.** `CSafeLoader` says what `SafeLoader` says.
- **Writing to a stream** is one `write()` with the whole text, not one for
  every word.
- A YAML error in a stream leaves it read to its end, not to the place of the error.
- **ARM64 Macs only**, like the rest of Party's loops.
