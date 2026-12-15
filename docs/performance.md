# Performance

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

Every number here comes from a script in this repository. Run it and you get
your own.

## Compiled programs against CPython

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" alt="Bar chart: Party binaries are 2.1 to 28.8 times faster than CPython on 13 benchmarks" width="100%">
</picture>

```
python3 bench/run.py
```

Each program in `bench/` runs under CPython and as a Party binary. The runner
takes the best of 3 runs, measures peak memory, and checks that both
printed the same. Measured with CPython 3.15.2 on Apple silicon
(Darwin 25.6.0).

| Benchmark | What it stresses | CPython | Party | Speedup | CPython memory | Party memory |
|---|---|---|---|---|---|---|
| `collatz` | Integer arithmetic in a tight loop | 2.385 s | 0.083 s | **28.8×** | 13.7 MB | 1.5 MB |
| `shapes` | Method calls that are decided by the object: inheritance | 0.691 s | 0.027 s | **25.7×** | 13.9 MB | 1.6 MB |
| `fib` | Recursive calls | 0.859 s | 0.050 s | **17.3×** | 13.6 MB | 1.5 MB |
| `matrix` | Nested lists: matrix multiplication | 0.497 s | 0.031 s | **16.0×** | 18.4 MB | 14.6 MB |
| `nbody` | Float arithmetic: planets moving under gravity | 0.745 s | 0.062 s | **12.0×** | 14.2 MB | 1.5 MB |
| `queens` | Backtracking search: recursion with lists | 1.976 s | 0.197 s | **10.0×** | 13.7 MB | 1.5 MB |
| `exceptions` | Raising and catching exceptions | 0.500 s | 0.051 s | **9.8×** | 13.7 MB | 1.5 MB |
| `objects` | Creating objects, reading fields, calling methods | 1.049 s | 0.124 s | **8.4×** | 213.4 MB | 115.9 MB |
| `comprehensions` | List and dict comprehensions, sum, min, max, any | 0.625 s | 0.104 s | **6.0×** | 31.9 MB | 9.6 MB |
| `sieve` | Indexing and updating one large list | 1.132 s | 0.205 s | **5.5×** | 166.2 MB | 154.0 MB |
| `strings` | Building, splitting, joining and searching strings | 0.215 s | 0.084 s | **2.6×** | 70.1 MB | 116.4 MB |
| `dicts` | Dicts with string keys and with integer keys | 0.480 s | 0.189 s | **2.5×** | 267.0 MB | 71.3 MB |
| `sorting` | Sorting numbers, strings and tuples | 0.539 s | 0.259 s | **2.1×** | 114.9 MB | 80.2 MB |

Geometric mean over the 13 benchmarks: **8.3×**.

### Against the Python that Homebrew installs

The Python in these tables is the ordinary one: `brew install python` gives
Python 3.15, and that is the interpreter the numbers above were measured
with. Homebrew's Python 3.14 is the other version in common use, so the same
benchmarks were run against it too (`/opt/homebrew/bin/python3.14 bench/run.py`;
results in `bench/results-python3.14.json`).

| Benchmark | Python 3.15.2 | Party | Speedup | Python 3.14.7 | Party | Speedup |
|---|---|---|---|---|---|---|
| `collatz` | 2.385 s | 0.083 s | **28.8×** | 2.083 s | 0.079 s | **26.3×** |
| `shapes` | 0.691 s | 0.027 s | **25.7×** | 0.603 s | 0.028 s | **21.2×** |
| `fib` | 0.859 s | 0.050 s | **17.3×** | 0.901 s | 0.050 s | **17.9×** |
| `matrix` | 0.497 s | 0.031 s | **16.0×** | 0.486 s | 0.031 s | **15.6×** |
| `nbody` | 0.745 s | 0.062 s | **12.0×** | 0.783 s | 0.064 s | **12.2×** |
| `queens` | 1.976 s | 0.197 s | **10.0×** | 1.971 s | 0.229 s | **8.6×** |
| `exceptions` | 0.500 s | 0.051 s | **9.8×** | 0.497 s | 0.051 s | **9.8×** |
| `objects` | 1.049 s | 0.124 s | **8.4×** | 1.056 s | 0.128 s | **8.3×** |
| `comprehensions` | 0.625 s | 0.104 s | **6.0×** | 0.518 s | 0.098 s | **5.3×** |
| `sieve` | 1.132 s | 0.205 s | **5.5×** | 1.142 s | 0.217 s | **5.3×** |
| `strings` | 0.215 s | 0.084 s | **2.6×** | 0.226 s | 0.088 s | **2.6×** |
| `dicts` | 0.480 s | 0.189 s | **2.5×** | 0.406 s | 0.185 s | **2.2×** |
| `sorting` | 0.539 s | 0.259 s | **2.1×** | 0.575 s | 0.289 s | **2.0×** |
| Geometric mean | | | **8.3×** | | | **7.8×** |

The two interpreters are within a few percent of each other, and so are the
speedups.

Reading the table:

- **Loops, calls, objects and floats are where Party is strongest**: 8× to
  29×.
- **Sorting, dicts and strings gain least** (2.1× to 2.6×). Their time goes
  into Party's runtime library, which is still simple; CPython's versions of
  the same things are tuned C.
- **Memory is far lower for small programs** (1.5 MB against about 14 MB)
  because there is no interpreter to load. `strings` is the one benchmark
  where Party uses more, since it stores four bytes per character.

## A real service

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/service-dark.svg">
  <img src="assets/service-light.svg" alt="The report endpoint takes 309 ms with its analytics in Python and 21 ms with them compiled" width="100%">
</picture>

```
python demos/shop/measure.py
```

`demos/shop/` is a FastAPI service with a SQLite database. The script
starts it as plain Python and as the binary from `party --hybrid`, fills each
with the same 1200 orders over HTTP, and times every endpoint (one client, one
connection, medians):

| Endpoint | `python service.py` | Binary from `party --hybrid` |
|---|---|---|
| `POST /orders` (insert into SQLite) | 0.53 ms | 0.53 ms |
| `GET /health` | 0.31 ms | 0.31 ms |
| `GET /orders/{id}` (join) | 0.33 ms | 0.31 ms |
| `GET /customers/ada/orders` | 0.35 ms | 0.34 ms |
| `GET /stats` (group by over 1200 orders) | 0.43 ms | 0.43 ms |
| Report, analytics in Python | 309.3 ms | 309.1 ms |
| Report, analytics compiled by Party | 22.5 ms | 21.0 ms |
| Report with 8 clients at once, Python analytics | 3.2 per second | 3.2 per second |
| Report with 8 clients at once, compiled analytics | 37.7 per second | 38.3 per second |
| Memory in use at the end | 68 MB | 64 MB |

- The binary is as fast as plain Python on everything the framework and the
  database do: that code is the same CPython.
- The endpoint that computes is **14.7× faster** with its analytics compiled.
- Several clients at once do not add up beyond one core, compiled or not: the
  compiled code runs with Python's interpreter lock held.

## Frameworks

```
python3 demos/projects/measure.py
```

A Django site and a FastAPI service, each run on plain Python and boosted
(`python -m party.boost`: the same Python, with Party compiling the
project's own computing functions as they are imported). Neither project
mentions Party. The script starts both servers side by side and asks them in
turns over HTTP on one open connection; times are medians, and every answer
is checked to be the same. Measured with Python 3.15.2 on Apple silicon.

**Django 6.1.4** (`manage.py runserver`). Party compiled four functions of
[`catalog/pricing.py`](../demos/projects/django_shop/catalog/pricing.py).

| Route | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| `/` (routing and a JSON reply, no computing) | 0.52 ms | 0.50 ms | 1.0× |
| `/cards` (checks 60,000 card numbers) | 65.7 ms | 3.40 ms | **19.3×** |
| `/prices` (prices 1,500 order sizes) | 33.6 ms | 1.85 ms | **18.1×** |
| `/cards`, 8 clients at once | 14.7 per second | 292.6 per second | **19.9×** |
| `/prices`, 8 clients at once | 29.9 per second | 596.7 per second | **19.9×** |
| First answer after starting | 0.43 s | 0.54 s | |
| The same, the first time (Party compiles) | | 1.02 s | |
| Memory in use at the end | 96 MB | 100 MB | |

**FastAPI 0.168.1** (uvicorn 0.57.0, one process). Party compiled four
functions of [`scoring.py`](../demos/projects/fastapi_scores/scoring.py).

| Route | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| `/` (routing and a JSON reply, no computing) | 0.45 ms | 0.44 ms | 1.0× |
| `/score` (a 200,000-step walk, averaged and scored) | 49.0 ms | 5.82 ms | **8.4×** |
| `/score`, 8 clients at once | 20.0 per second | 204.5 per second | **10.2×** |
| First answer after starting | 0.30 s | 0.34 s | |
| The same, the first time (Party compiles) | | 1.02 s | |
| Memory in use at the end | 117 MB | 58 MB | |

Reading the tables:

- **A route that computes in plain Python is 18× to 19× faster in Django and
  8× faster in FastAPI.** These routes were written to spend nearly all their
  time in such functions.
- **A route that does not compute is exactly as fast as before.** Routing,
  the ORM, templates, validation and the database driver are the framework's
  code and run on CPython either way. A view that reads rows and renders a
  template gains nothing; the gain of any route is the share of its time
  spent in functions Party compiled.
- **FastAPI's route gains less** because its functions pass lists of 200,000
  floats in and out, and those are checked and copied on every call. Django's
  pass integers.
- **Several clients gain by about the same factor**, not more: compiled code
  holds Python's interpreter lock, so one process still uses one core.
- **Memory is the same for Django and lower for FastAPI.** The plain FastAPI
  server grows from 56 MB to about 120 MB while 8 clients each build lists of
  200,000 Python floats; boosted, those lists live in the compiled code and
  are freed after each call, and the server stays at 58 MB.
- **The first start costs about half a second more**, while Party compiles.
  The compiled modules are kept, and later starts take what plain Python
  takes, give or take a tenth of a second.

The same two projects on other versions (Django 4.2, 5.2 and 6.1; FastAPI
0.110 and 0.168; Python 3.12 to 3.15) gave the same answers every time, at
18× to 27× for Django and 8× to 10× for FastAPI:
[`demos/projects/RESULTS.md`](../demos/projects/RESULTS.md), which also has
Flask, a worker pool and the machine-learning programs below.

## Machine learning

```
python3 demos/projects/ml.py
```

Six programs in which a framework does one part of the work and Python
loops do another, each run on plain Python and boosted (`python -m
party.boost`). Every program reports how long each of its stages took, so
the two parts can be told apart. The times are medians of five runs of each
kind, taken in turns, with Python 3.15.2 on Apple silicon; both ways print
the same, which the script checks.

**transformers 5.27.1: sampling, tagging, aligning** ([`hf_decode/`](../demos/projects/hf_decode/)). A GPT-2 and a BERT built with Hugging Face `transformers` (small ones, weights from a seed, nothing downloaded) hand back `float32` arrays. [`decode.py`](../demos/projects/hf_decode/decode.py) does what comes after the model: a repetition penalty, softmax and nucleus sampling for each of 48 tokens written; Viterbi over the tag scores of 24 sentences; dynamic time warping of 60 tokens against 400 audio frames, the way word timestamps are made.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| transformers: the models | 94.3 ms | 92.2 ms | 1.0× |
| Decoding: Python loops over the `float32` arrays, and NumPy's sorting | 281.4 ms | 69.3 ms | **4.1×** |
| The whole run, imports included | 2.10 s | 1.94 s | 1.1× |

**scikit-learn 1.10.0: a classifier and its report** ([`sklearn_report/`](../demos/projects/sklearn_report/)). scikit-learn makes 200,000 rows, fits a logistic regression on half and predicts the rest. [`metrics.py`](../demos/projects/sklearn_report/metrics.py) then computes the confusion matrix, top-k accuracy, calibration error, log loss and average precision as loops over the arrays scikit-learn handed back.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| scikit-learn: data, training, predicting | 199.0 ms | 194.5 ms | 1.0× |
| The report: Python loops, and NumPy's sorting | 217.2 ms | 60.5 ms | **3.6×** |
| The whole run, imports included | 998.7 ms | 875.8 ms | 1.1× |

**PyTorch 2.15.0: scoring a sequence model** ([`torch_wer/`](../demos/projects/torch_wer/)). PyTorch predicts a token for each of 600 frames of 300 utterances. [`scoring.py`](../demos/projects/torch_wer/scoring.py) merges the repeats, drops the blanks and counts the edit distance to what was said: the token error rate that speech models are judged by, as loops over `int64` arrays.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| PyTorch: the model's predictions | 54.1 ms | 54.8 ms | 1.0× |
| Scoring: Python loops over the token ids | 1.69 s | 137.7 ms | **12.3×** |
| The whole run, imports included | 2.29 s | 762.9 ms | 3.0× |

**NumPy 2.5.5: Q-learning** ([`numpy_qlearning/`](../demos/projects/numpy_qlearning/)). NumPy holds the grid, the table of values and the random numbers. [`learn.py`](../demos/projects/numpy_qlearning/learn.py) is the textbook algorithm, 6,000 episodes of it, reading and updating the table item by item.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| NumPy: the grid, the table, the random numbers | 12.2 ms | 10.8 ms | 1.1× |
| Learning: Python loops over the arrays | 427.1 ms | 26.4 ms | **16.2×** |
| The whole run, imports included | 488.6 ms | 107.5 ms | 4.5× |

**MLX 0.32.5: a character model** ([`mlx_chars/`](../demos/projects/mlx_chars/)). [`data.py`](../demos/projects/mlx_chars/data.py) turns 1.5 million characters into ids, cuts them into half a million training rows and shuffles them, with loops that fill NumPy arrays. MLX trains a small network on the rows for 300 steps.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| Data: Python loops fill the training rows | 1.62 s | 199.8 ms | **8.1×** |
| MLX: training | 190.6 ms | 191.8 ms | 1.0× |
| The whole run, imports included | 1.94 s | 549.5 ms | 3.5× |

**PyTorch 2.15.0: training on made data** ([`torch_train/`](../demos/projects/torch_train/)). [`features.py`](../demos/projects/torch_train/features.py) makes 76,800 labelled points in plain Python, with lists, and PyTorch trains on them for 30 epochs.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| Data: Python loops make the labels | 278.6 ms | 69.9 ms | **4.0×** |
| PyTorch: training | 812.5 ms | 828.0 ms | 1.0× |
| The whole run, imports included | 1.75 s | 1.55 s | 1.1× |

Reading the tables:

- **The stages that are Python loops are 3.6× to 16.2× faster.** Party compiles the
  functions in them to assembly, for the arrays they are called with.
- **The frameworks' own stages do not change.** Fitting, predicting and
  training already run in the frameworks' compiled code, on CPython either
  way. Party does not make PyTorch, scikit-learn, NumPy or MLX themselves
  faster.
- **The whole run gains 1.1× to 4.5×**, depending on how much of it was Python
  loops, with starting Python and importing the framework included. The
  PyTorch training script gains least, training being nearly all of it, and
  so does the transformers program, where importing the library takes 1.6 of
  its 2 seconds.
- **The scikit-learn report gains less than its functions do.** Those are 5×
  to 21× faster one by one; the stage also sorts the scores with NumPy four
  times and formats the output, which is the same either way.
- **The first boosted run is slower** (1.7 to 4.9 s here): Party compiles each
  function the first time it is called, a few tenths of a second each, and
  keeps the result on disk.
- **Arrays of `float64`, `float32`, `int64`, `int32` and `uint8` are compiled.**
  `float32` is what models hand back, and NumPy computes with it its own way:
  every sum and product is rounded to single precision, also when the other
  number is one of Python's. The compiled code does the same, step for step,
  so the results are the same to the last bit. Where it cannot be sure which
  kind a number is, and for `**`, `//` and `%` on `float32`, the function is
  left to Python. So are arrays of other types (`float16`, `bool`, `int16`).

What an array may be used for in a compiled function, and how the results
are kept the same as Python's, is in [Boost](boost.md#numpy-arrays). The same
programs on other versions of Python and of the frameworks are in
[`demos/projects/RESULTS.md`](../demos/projects/RESULTS.md).

## Compiled functions inside Python programs

| Case | Pure Python | Compiled | Ratio |
|---|---|---|---|
| Django view counting primes below 300,000 | 221.8 ms | 9.7 ms | 23× |
| FastAPI endpoint, same function | 222.7 ms | 10.2 ms | 22× |
| A script through `party --hybrid` (prime counter and Fibonacci, compiled automatically) | 374 ms | 26 ms | 14× |
| One call of a trivial function | about 33 ns | about 335 ns | 0.1× |
| Word lengths of an 88,000-character string | 0.32 ms | 0.51 ms | 0.6× |

The last two rows are the cost of crossing between Python and compiled code:
a call costs about a third of a microsecond, and strings and lists are copied.
Compiling pays for functions that do real work per call.
