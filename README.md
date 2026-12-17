<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-banner-dark.svg">
    <img src="docs/assets/hero-banner-light.svg" alt="Party: Python compiled straight to ARM64 assembly. 9.4 times the speed of Python on average, 5.0 times PyTorch on the CPU, 2.3 times NumPy, 266 times PyYAML. NumPy, PyTorch and YAML programs run on it unchanged." width="100%">
  </picture>
</div>

<p align="center">
  <a href="docs/performance.md"><img src="https://img.shields.io/badge/speed-9.4%C3%97%20CPython-7000a3?style=for-the-badge" alt="9.4 times the speed of CPython"></a>
  <a href="docs/development.md"><img src="https://img.shields.io/badge/tests-74%20of%2074-2ea44f?style=for-the-badge" alt="74 of 74 tests pass"></a>
  <a href="docs/getting-started.md"><img src="https://img.shields.io/badge/Apple%20silicon-macOS-111111?style=for-the-badge&logo=apple&logoColor=white" alt="Apple silicon, macOS"></a>
  <a href="docs/getting-started.md"><img src="https://img.shields.io/badge/python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9 or newer"></a>
  <a href="https://discord.gg/vk8fCCYk2M"><img src="https://img.shields.io/badge/Discord-join%20the%20party-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join the Discord server"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-facc15?style=for-the-badge" alt="MIT license"></a>
</p>

<p align="center">
  <a href="docs/getting-started.md"><b>Get started</b></a> ·
  <a href="docs/performance.md"><b>Performance</b></a> ·
  <a href="docs/README.md"><b>Docs</b></a> ·
  <a href="docs/conversion.md"><b>Status</b></a> ·
  <a href="https://github.com/partylang/mode"><b>Mode, the editor</b></a> ·
  <a href="https://discord.gg/vk8fCCYk2M"><b>Discord</b></a>
</p>

---

## What it is

Party is a compiler. You give it a Python file, it gives you a native ARM64
binary for macOS. There is no interpreter inside the binary and no bytecode:
your loops are machine loops, your ints are machine words, your objects are a
few words on a heap that the compiled code manages itself.

It does not need type annotations. It infers types, and compiles a function
once for every combination of argument types you call it with.

**Every Python program builds.** `party app.py` compiles the program to
assembly when it can type it; when it cannot (it imports Django, or mixes
types in one list), the same command still gives you one binary, which runs on
the Python inside it with its computing functions compiled. Integers in
compiled code are 64-bit: a program whose results outgrow that stops with
`OverflowError` ([differences from Python](docs/differences.md)).
CPython's own test suite is the yardstick: a Party binary runs 75 of its
language test modules, 5,500 tests, with the same results as `python`.

**Every kind of Python syntax compiles to assembly**: all 28 kinds of
statement and all 29 kinds of expression in Python 3.15's grammar, from
`match` and `async` / `await` to generators, decorators and template strings.

## Get Party

**[Download the installer for macOS](https://github.com/partylang/party-downloads/raw/main/0.3.1/party-0.3.1.pkg)**
(Apple silicon; signed and notarized). It puts the `party` command in
`/usr/local/bin`. Party needs `python3` and `cc`, which Apple's command line
tools provide: `xcode-select --install`. The [cups](docs/performance.md#the-cups)
(party.numpy, party.torch, party.yaml) need Python 3.11 or newer.

Or, from a clone of this repository: `pip install .`

## Thirty seconds

```python
# fib.py
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


print(fib(36))
```

```
$ pip install .
$ party fib.py
$ ./fib
14930352
```

`python fib.py` takes 0.75 s on the same machine. `./fib` takes 0.044 s.

## Cups: NumPy, PyTorch and YAML, without changing your program

A **cup** is Party's own version of a library: the same interface, on Party's
own engine and hand-written ARM64 assembly. Your program still says
`import torch`. The library itself need not be installed.

```
python3 -m party.cups train.py
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cups-dark.svg">
  <img src="docs/assets/cups-light.svg" alt="Bar chart of 15 programs: party.torch is 2.8 to 7.1 times as fast as PyTorch, party.numpy 1.1 to 4.5 times as fast as NumPy" width="100%">
</picture>

| Cup | Instead of | Speed | The same answers |
|---|---|---:|---|
| [party.torch](docs/torch.md) | PyTorch, on the CPU | **5.0×** (five whole programs) | Hugging Face's `transformers` runs the real GPT-2 on it and writes the same text |
| [party.numpy](docs/numpy.md) | NumPy | **2.3×** (ten whole programs) | 31,611 of 32,827 tests in the chosen files of NumPy's own suite |
| [party.yaml](docs/yaml.md) | PyYAML | **266×**, and **32×** its C library (loading 100 KB) | 1.5 million random texts and objects, none different |

All fifteen programs print the same with the library and with the cup. [Every row](docs/performance.md#the-cups), [notebooks that race
them](demos/notebooks/README.md), and what is [still missing](docs/conversion.md).
On Python 3.11 or newer, an Apple M5 Max in these measurements.

---

## The numbers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed-dark.svg">
  <img src="docs/assets/speed-light.svg" alt="Bar chart of 13 benchmarks: Party binaries run 2.0 to 34.1 times faster than CPython 3.15.2" width="100%">
</picture>

| Benchmark | What it stresses | CPython 3.15.2 | Party | Speedup |
|---|---|---:|---:|---:|
| `nbody` | Float arithmetic: planets moving under gravity | 0.672 s | 0.020 s | **34.1×** |
| `matrix` | Nested lists: matrix multiplication | 0.454 s | 0.015 s | **30.6×** |
| `collatz` | Integer arithmetic in a tight loop | 2.208 s | 0.078 s | **28.4×** |
| `shapes` | Method calls that are decided by the object: inheritance | 0.654 s | 0.027 s | **24.3×** |
| `fib` | Recursive calls | 0.846 s | 0.049 s | **17.3×** |
| `queens` | Backtracking search: recursion with lists | 1.920 s | 0.189 s | **10.2×** |

- **9.4× faster** as a geometric mean over all 13 benchmarks; the other 7 are in [Performance](docs/performance.md).
- **Same output, byte for byte**, checked on every run.
- **1.5 MB of memory** where CPython needs about 14 MB, for the programs that do not hold much data.
- **Where it gains least:** sorting, dicts and strings (2.0× to 2.5×). Their time goes into Party's runtime library, which is still simple.

```
python3 bench/run.py        # measure it yourself
```

---

## Three ways to run your Python

| | Command | What you get |
|---|---|---|
| **Built** | `party app.py` | The fastest binary Party can make of your program. When all of it is inside [what Party compiles](docs/language.md), that is pure assembly: no interpreter, starts instantly, 10× faster on average, and where Party knows a faster way to compute the same thing than the loops you wrote, it takes it. Every other Python program, Django and FastAPI included, becomes one binary that runs on the CPython it links, with its computing functions compiled. `--strict` asks for pure assembly or an error. |
| **Boosted** | `python -m party.boost app.py` | Your program on your Python, unchanged, with the computing functions and methods of its own modules compiled. For a Django or FastAPI project, a training script, anything that will never be one binary. |
| **Accelerator** | `party.accel.load("hot.py")` | Compiled functions inside an ordinary Python program. Keep your app, compile its hot loop. |

## Frameworks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/frameworks-dark.svg">
  <img src="docs/assets/frameworks-light.svg" alt="Response times with plain Python and with Party: Django /cards 43.7 to 1.86 ms, FastAPI /score 33 to 1.6 ms, Django /prices 20.9 to 0.83 ms, and a page that only routes the same" width="100%">
</picture>

A Django site and a FastAPI service, run as they are with
`python -m party.boost` in place of `python`. Neither mentions Party.

| Route | Plain Python 3.15 | Boosted | Faster |
|---|---:|---:|---:|
| Django 6.1: checks 60,000 card numbers | 43.7 ms | 1.86 ms | **23.5×** |
| Django 6.1: prices 1,500 order sizes | 20.9 ms | 0.83 ms | **25.1×** |
| FastAPI 0.168: scores a 200,000-step walk | 33.0 ms | 1.60 ms | **20.6×** |
| Either: a route that does not compute | 0.2 ms | 0.2 ms | 1.0× |

- **Same answers**, checked on every request, on Django 4.2 to 6.1, FastAPI
  0.110 and 0.168, and Python 3.12 to 3.15.
- **What gets faster is your own plain-Python computing.** Party compiles
  those functions to assembly; the framework, the ORM and the database
  driver run on CPython as before, so a route that only fetches and renders
  gains nothing.

```
python3 demos/projects/measure.py        # measure it yourself
```

The full tables, with throughput, start time and memory, are in
[Performance](docs/performance.md#frameworks); how boosting works is in
[Boost](docs/boost.md).

## Machine learning

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ml-dark.svg">
  <img src="docs/assets/ml-light.svg" alt="The Python stages of seven machine-learning programs are 3.7 to 35.4 times faster; the frameworks' own work stays as it is" width="100%">
</picture>

Party does not make PyTorch, transformers, scikit-learn, NumPy or MLX
themselves faster:
they already run compiled code. It compiles the Python loops written around
them, including loops over NumPy arrays, with no decorator and no type
annotations.

| The Python part of | Plain Python 3.15 | Boosted | Faster |
|---|---:|---:|---:|
| NumPy: Q-learning on a grid, 60,000 episodes | 2.85 s | 80.5 ms | **35.4×** |
| NumPy: k-means, a particle swarm and an agent, written as classes | 2.21 s | 101.7 ms | **21.7×** |
| transformers: sampling, Viterbi and alignment over a model's `float32` output | 242.3 ms | 59.4 ms | **4.1×** |
| MLX: making half a million training rows from text | 1.43 s | 177.9 ms | **8.0×** |
| PyTorch: token error rate of 300 utterances | 1.52 s | 110.1 ms | **13.8×** |
| PyTorch: making 76,800 labelled points | 255.8 ms | 15.0 ms | **17.1×** |
| scikit-learn: a classifier's report over 100,000 rows | 201.7 ms | 54.6 ms | **3.7×** |

- **The frameworks' own work is unchanged**: fitting, predicting and training
  take the same time. Whole programs, imports included, run 1.1× to 18.7×
  faster, depending on how much of them was Python loops.
- **To take the framework's share too**, the model itself has to run on Party: written in
  plain Python, as in [the transformer below](#a-transformer-in-plain-python), or on
  [party.torch](docs/torch.md), which runs a PyTorch program on Party's own engine.
- **Cups**: Party's own versions of libraries, under the same names. The same programs with the
  same output run 2.3× as fast on [party.numpy](docs/numpy.md) as on NumPy (ten programs) and
  5.0× as fast on [party.torch](docs/torch.md) as on PyTorch (five): [the table](docs/performance.md#the-cups).
  [party.yaml](docs/yaml.md) loads a 100 KB file 266× as fast as PyYAML, 32× as fast as its C library.
  See them race in the [notebooks](demos/notebooks/README.md): a GPT that writes Shakespeare 2× sooner, letter for letter the same.
- **Same output** as plain Python on every Python and framework version
  tried: [the results](demos/projects/RESULTS.md) have each one.
- **Classes included.** A method that loops is compiled when it is first called
  on an object: what it uses of the object is taken out, and what it changed
  is put back.
- **`float32` included.** Arrays of `float64`, `float32`, `int64`, `int32` and
  `uint8` are compiled, with `float32` arithmetic rounded at every step the
  way NumPy does it, so results match to the last bit.
- **Small arrays are timed.** Handing an array to compiled code costs a few
  microseconds, which is more than a loop over a handful of numbers takes in
  Python. So for small arrays Party times both versions on the first calls
  and keeps the faster one.

```
python3 demos/projects/ml.py        # measure it yourself
```

Every stage of every program is in [Performance](docs/performance.md#machine-learning);
what a loop over an array may do is in [Boost](docs/boost.md#numpy-arrays).

## A transformer in plain Python

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/transformer-dark.svg">
  <img src="docs/assets/transformer-light.svg" alt="Training a small transformer on Tiny Shakespeare: plain Python 400 s, Party with every sum in Python's order 5.51 s, PyTorch 1.11 s, Party 991 ms" width="100%">
</picture>

Two blocks, self-attention, hand-written gradients and Adam, in
[one file of plain Python](demos/transformer/gpt.py) that imports nothing but `math`,
`sys` and `time`. It is trained from random weights, then it writes.

**On the sentences in the file** (15888 weights, 240 steps):

| | Training | Writing |
|---|---:|---:|
| Plain Python 3.15.2 | 51.1 s | 3.53 s |
| Party | 170 ms | 17 ms |
| Party `--exact` | 707 ms | 62 ms |
| PyTorch 2.15.0 | 350 ms | 95 ms |

**On Tiny Shakespeare from Hugging Face** (30,400 weights, 600 steps; the last tenth of the text is kept aside to test on):

| | Training | Writing |
|---|---:|---:|
| Plain Python 3.15.2 | 400 s | 10.2 s |
| Party | 991 ms | 39 ms |
| Party `--exact` | 5.51 s | 198 ms |
| PyTorch 2.15.0 | 1.11 s | 124 ms |

- **Party** trains it 301× and 403× faster than Python and writes with it 208× and 261× faster. Every loss it prints, to four decimals, is the one Python prints, and here so is the text.
- **Against PyTorch**, which runs the same model as a reference: Party trains it in 170 ms against 350 ms, and in 991 ms against 1.11 s.
- **How:** God-level tuning. Where Party knows a faster way to compute what a nest of loops computes, it takes it: here the matrix products go to Apple's Accelerate, the engine PyTorch uses on a Mac. Sums are then taken in another order, so those results agree with Python's to rounding, not to the last bit.
- **`party --exact`** takes every sum in Python's order and prints what Python prints, byte for byte. That is still 72× and 73× faster at training, 57× and 51× at writing.
- **What the speed buys:** Python needs 400 s for those 600 steps. In 395 s Party with `--exact` does 44,000. The loss on text it never saw goes from 2.3806 to 1.7807, and what it writes goes from letters to lines:

```
First the prince,
But not the bear your to son the made with me to his be the was to be my sun of the last and thee and the been to be the worth one confish'd the day.

BRUTUS:
What mean, my lord, not hear be his son the do lords
```

```
cd demos/transformer
python3 measure.py                  # measure it yourself
python3 fetch.py && python3 measure.py --text data/tiny_shakespeare.txt --runs 1
```

How it is built, and what Party recognises in it: [the demo's page](demos/transformer/README.md).

## A real service

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/service-dark.svg">
  <img src="docs/assets/service-light.svg" alt="The report endpoint of the example service takes 322 ms with its analytics in Python and 16 ms with them compiled by Party" width="100%">
</picture>

[`demos/shop/`](demos/shop) is a FastAPI app with a SQLite
database, built into one binary. Its analytics are five ordinary Python
functions in [`analytics.py`](demos/shop/analytics.py), compiled by Party:

```python
from party import accel

fast = accel.load("analytics.py")              # compiled on first use
fast.best_bundle(amounts, budget)              # runs as native code
```

The endpoints that talk to the database answer in 0.3 to 0.5 ms either way.
The endpoint that computes drops from **322 ms to 16 ms**. Measured over HTTP
by [`measure.py`](demos/shop/measure.py); the full table is in
[Performance](docs/performance.md#a-real-service).

## Demos

**Try your own code:** `python3 demos/playground/server.py` opens a
[playground](demos/playground/README.md) that runs any Python program under
CPython and as a Party binary, side by side.

[`demos/`](demos) has seven programs that run with one command each: a compiled
command-line tool, the accelerator, Flask, Django and FastAPI apps built as
single binaries, and [a research paper's experiments](demos/artem-paper/README.md)
reproduced in plain Python and compiled: the same numbers as CPython, 18 times
faster.

```
cd demos
./run.sh flask
```

The Flask app does not mention Party. Built with `party`, its prime
counting route drops from 246 ms to 13 ms. [How to run them](demos/README.md).

---

## What compiles

| | |
|---|---|
| **Values** | `int` `float` `bool` `str` `list` `dict` `set` `tuple` `None`, instances of your classes |
| **Control** | `if` `while` `for` `break` `continue` `match` `with` `try` / `except` / `else` / `finally` `raise` `assert` |
| **Functions** | defaults, keyword arguments, `*args`, decorators, generators, `async` / `await`, recursion, `lambda`, nested defs, functions as arguments and results |
| **Classes** | fields, methods, class constants, `@property` `@staticmethod` `@classmethod`, single inheritance, `super()`, overriding, `__str__` `__eq__` `__lt__` `__add__` `__len__` and friends |
| **Text** | f-strings with Python's number formats (`:,.2f` `:.3e` `:#x` `:+.1%` ...), slicing, 16 `str` methods, exact float printing |
| **Containers** | list, dict and set comprehensions, `sorted` / `min` / `max` with `key=`, `map` `filter` `zip` `enumerate`, tuples as dict keys |
| **Files** | `open` for text, `read` `readline` `write`, `with open(...) as f`, `print(..., file=f)` |
| **Modules** | your own files, and Party's versions of `math` `random` `os` `os.path` `sys` `time` `string` `bisect` `heapq` `functools` `keyword` |

**Not compiled to assembly yet:** `**kwargs`, big integers,
binary files, and anything whose type changes at run time. A program that uses
them still builds: it runs on the CPython inside the binary, with its computing
functions compiled. With `--strict` it is rejected with the line
and the reason. The exact
rules are in [Language](docs/language.md), and every known difference from
CPython is in [Differences](docs/differences.md).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <img src="docs/assets/pipeline-light.svg" alt="app.py is parsed, lowered to a typed IR, given registers, emitted as ARM64 assembly and linked into a binary" width="100%">
</picture>

- **Types are inferred while the code is lowered**, function by function, at the first call. Code that is never called is never compiled.
- **Memory is reference counted**, and the counting code is generated by the compiler: reading a local borrows it, everything else owns what it holds.
- **The runtime library is Python.** The allocator, strings, dicts, sorting and exceptions are written in the subset Party compiles, and go through the same pipeline as your program.
- **Exceptions cost nothing until one is raised.** `try` saves the stack state; raising restores it and jumps.

More in [How it works](docs/how-it-works.md).

---

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Install, first program, the command line |
| [Language](docs/language.md) · [Standard library](docs/standard-library.md) | What you can write |
| [Programs that need all of Python](docs/hybrid.md) · [Boost](docs/boost.md) · [Accelerator](docs/accelerator.md) · [party.torch](docs/torch.md) · [party.numpy](docs/numpy.md) · [party.yaml](docs/yaml.md) | Running programs that need all of Python; the first cups: PyTorch and NumPy programs on Party's own engine |
| [Performance](docs/performance.md) | Every measurement, and how to repeat it |
| [Demos](demos/README.md) | Flask, Django, FastAPI, a command-line tool and the accelerator, one command each |
| [Differences from Python](docs/differences.md) | Where a compiled program behaves differently |
| [How it works](docs/how-it-works.md) · [Development](docs/development.md) | The compiler, the tests |
| [Conversion status](docs/conversion.md) | How much of Python is converted, and what is next |
| [Evaluations](evals/README.md) | Every check and measurement, with one command: `python3 evals/run.py` |

## Status

Party is young. It compiles every kind of statement and expression in Python's
grammar, but it has its own version of only 12 of the standard library's 192
modules, fixes one type per variable, and has no big integers. It runs on
Apple silicon Macs only.
[Conversion status](docs/conversion.md) keeps the count and the plan.

## Licence

Party is open source under the [MIT licence](LICENSE).

Copyright © 2026 [Camouflage Networks, Inc.](https://camouflagenetworks.com/party)
Party is a Camouflage Networks project.

---

<p align="center">
  <sub>Every number on this page comes from a script in this repository: <code>bench/run.py</code>, <code>demos/shop/measure.py</code>, <code>tests/conformance.py</code>.</sub>
</p>

<p align="center">
  <sub>© 2026 <a href="https://camouflagenetworks.com">Camouflage Networks, Inc.</a> · MIT licence</sub>
</p>
