# Performance

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/topline-dark.svg">
  <img src="assets/topline-light.svg" alt="How fast is it? 9.4 times the speed of Python, 5.0 times PyTorch on the CPU, 2.3 times NumPy, 266 times PyYAML, 403 times on training a transformer in plain Python, 35 times on a loop over NumPy arrays, 25 times on a Django page that computes, 20 times on a FastAPI report" width="100%">
</picture>

Every number here comes from a script in this repository. Run it and you get
your own. The pictures show the ones where Party gains little, or loses, too;
the tables behind them are folded.

[Compiled programs](#compiled-programs-against-cpython) · [Memory](#memory) · [The cups](#the-cups) · [A service](#a-real-service) · [Django and FastAPI](#frameworks) · [Machine learning](#machine-learning) · [A transformer](#a-transformer-in-plain-python) · [Functions inside Python](#compiled-functions-inside-python-programs)

## Compiled programs against CPython

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" alt="Bar chart: Party binaries are 2.0 to 34.1 times faster than CPython on 13 benchmarks" width="100%">
</picture>

```
python3 bench/run.py
```

Each program in `bench/` runs under CPython and as a Party binary. The runner
takes the best of 3 runs, measures peak memory, and checks that both
printed the same. Measured with CPython 3.15.2 on Apple silicon
(Darwin 25.6.0).

<details>
<summary><b>Every benchmark, with its times and memory</b></summary>

| Benchmark | What it stresses | CPython | Party | Speedup | CPython memory | Party memory |
|---|---|---|---|---|---|---|
| `nbody` | Float arithmetic: planets moving under gravity | 0.672 s | 0.020 s | **34.1×** | 14.2 MB | 1.5 MB |
| `matrix` | Nested lists: matrix multiplication | 0.454 s | 0.015 s | **30.6×** | 18.5 MB | 5.1 MB |
| `collatz` | Integer arithmetic in a tight loop | 2.208 s | 0.078 s | **28.4×** | 13.8 MB | 1.5 MB |
| `shapes` | Method calls that are decided by the object: inheritance | 0.654 s | 0.027 s | **24.3×** | 13.9 MB | 1.5 MB |
| `fib` | Recursive calls | 0.846 s | 0.049 s | **17.3×** | 13.7 MB | 1.5 MB |
| `queens` | Backtracking search: recursion with lists | 1.920 s | 0.189 s | **10.2×** | 13.7 MB | 1.5 MB |
| `sieve` | Indexing and updating one large list | 1.139 s | 0.123 s | **9.2×** | 166.3 MB | 154.1 MB |
| `exceptions` | Raising and catching exceptions | 0.484 s | 0.056 s | **8.7×** | 13.7 MB | 1.5 MB |
| `objects` | Creating objects, reading fields, calling methods | 0.980 s | 0.121 s | **8.1×** | 213.4 MB | 115.9 MB |
| `comprehensions` | List and dict comprehensions, sum, min, max, any | 0.618 s | 0.113 s | **5.5×** | 32.2 MB | 9.7 MB |
| `strings` | Building, splitting, joining and searching strings | 0.210 s | 0.084 s | **2.5×** | 70.1 MB | 116.5 MB |
| `dicts` | Dicts with string keys and with integer keys | 0.497 s | 0.246 s | **2.0×** | 267.0 MB | 71.4 MB |
| `sorting` | Sorting numbers, strings and tuples | 0.534 s | 0.267 s | **2.0×** | 115.0 MB | 80.3 MB |

</details>

Geometric mean over the 13 benchmarks: **9.4×**.

<details>
<summary><b>Against Python 3.14, the other version in common use</b></summary>

The Python in these tables is the ordinary one: `brew install python` gives
Python 3.15, and that is the interpreter the numbers above were measured
with. Homebrew's Python 3.14 is the other version in common use, so the same
benchmarks were run against it too (`/opt/homebrew/bin/python3.14 bench/run.py`;
results in `bench/results-python3.14.json`).

| Benchmark | Python 3.15.2 | Party | Speedup | Python 3.14.7 | Party | Speedup |
|---|---|---|---|---|---|---|
| `nbody` | 0.672 s | 0.020 s | **34.1×** | 0.718 s | 0.022 s | **32.1×** |
| `matrix` | 0.454 s | 0.015 s | **30.6×** | 0.460 s | 0.016 s | **28.8×** |
| `collatz` | 2.208 s | 0.078 s | **28.4×** | 2.059 s | 0.078 s | **26.5×** |
| `shapes` | 0.654 s | 0.027 s | **24.3×** | 0.542 s | 0.027 s | **20.2×** |
| `fib` | 0.846 s | 0.049 s | **17.3×** | 0.861 s | 0.049 s | **17.7×** |
| `queens` | 1.920 s | 0.189 s | **10.2×** | 1.737 s | 0.190 s | **9.1×** |
| `sieve` | 1.139 s | 0.123 s | **9.2×** | 1.085 s | 0.124 s | **8.7×** |
| `exceptions` | 0.484 s | 0.056 s | **8.7×** | 0.458 s | 0.055 s | **8.4×** |
| `objects` | 0.980 s | 0.121 s | **8.1×** | 0.961 s | 0.120 s | **8.0×** |
| `comprehensions` | 0.618 s | 0.113 s | **5.5×** | 0.512 s | 0.098 s | **5.2×** |
| `strings` | 0.210 s | 0.084 s | **2.5×** | 0.208 s | 0.084 s | **2.5×** |
| `dicts` | 0.497 s | 0.246 s | **2.0×** | 0.410 s | 0.204 s | **2.0×** |
| `sorting` | 0.534 s | 0.267 s | **2.0×** | 0.541 s | 0.278 s | **1.9×** |
| Geometric mean | | | **9.4×** | | | **9.0×** |

The two interpreters are within a few percent of each other, and so are the
speedups.

</details>

What the picture says:

- **Loops, calls, objects and floats are where Party is strongest**: 8× to
  34×.
- **Sorting, dicts and strings gain least** (2.0× to 2.5×). Their time goes
  into Party's runtime library, which is still simple; CPython's versions of
  the same things are tuned C.

### Memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/memory-dark.svg">
  <img src="assets/memory-light.svg" alt="Peak memory of 13 benchmarks: 1.5 MB instead of about 14 MB for small programs; strings is the one where Party uses more" width="100%">
</picture>

Far lower for small programs, 1.5 MB against about 14 MB, because there is no
interpreter to load. `strings` is the one benchmark where Party uses more,
since it stores four bytes per character.

## The cups

A cup is a Party package that stands in for a library: [party.numpy](numpy.md)
for NumPy, [party.torch](torch.md) for PyTorch.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cups-dark.svg">
  <img src="assets/cups-light.svg" alt="Bar chart of 15 programs: party.torch is 2.8 to 7.1 times as fast as PyTorch, party.numpy 1.1 to 4.5 times as fast as NumPy" width="100%">
</picture>

```
python3 bench/cups/run.py
```

Fifteen whole programs, each an ordinary file that says `import numpy` or
`import torch`. The same file runs with the library and with the cup under the
library's name, in a process of its own, and both must print the same; all
fifteen do. Timed from the first line to the last, without the import. The
best of 5 runs; PyTorch with the 6 threads it picks itself or with one,
whichever was faster. NumPy 2.5.5, PyTorch 2.15.0, Python 3.15.2, Apple M5 Max.

<details>
<summary><b>All fifteen programs, with their times</b></summary>

| Program | Library | The library | The cup | |
|---|---|---:|---:|---:|
| A convolutional network learns to tell ten kinds of 28 x 28 pictures apart, 120 steps | PyTorch | 1,367 ms | 192 ms | **7.1×** |
| An autoencoder squeezes pictures of 784 numbers into 16 and back, 200 steps on batches of 128 | PyTorch | 512 ms | 88 ms | **5.8×** |
| A network for tables: 20 numbers to a price, 1,500 steps on batches of 64 | PyTorch | 501 ms | 94 ms | **5.3×** |
| An LSTM learns to continue a wave, 150 steps of 32 sequences of 60 | PyTorch | 865 ms | 170 ms | **5.1×** |
| Grouping 60,000 points into 12 clusters (k-means) | NumPy | 258 ms | 57 ms | **4.5×** |
| Heat spreading over a plate of 400 x 400 points, 1,500 steps | NumPy | 472 ms | 119 ms | **3.9×** |
| Blurring a picture of 1,200 x 1,200 and finding its edges, 12 times | NumPy | 83 ms | 25 ms | **3.3×** |
| A small GPT that learns to spell from a text, 150 steps, then writes 200 letters | PyTorch | 1,402 ms | 495 ms | **2.8×** |
| The price of an option from 400,000 simulated paths of 50 days | NumPy | 87 ms | 31 ms | **2.8×** |
| A million visits to a site: per hour, per visitor, the busiest pages | NumPy | 173 ms | 62 ms | **2.8×** |
| Fitting 200 models to 2,000 rows of 60 measurements (least squares), with their errors | NumPy | 28 ms | 14 ms | **1.9×** |
| Cleaning a noisy signal of 2 ** 18 samples through its spectrum, 40 times | NumPy | 147 ms | 77 ms | **1.9×** |
| A neural network of two layers, its gradients by hand, 400 steps on batches of 256 | NumPy | 58 ms | 37 ms | **1.6×** |
| The Mandelbrot set on 900 x 600 points, 80 steps | NumPy | 107 ms | 74 ms | **1.4×** |
| Conway's game of life on 512 x 512 cells, 400 generations | NumPy | 84 ms | 78 ms | **1.1×** |

</details>

As a geometric mean party.numpy is **2.3×** as fast as NumPy and party.torch
**5.0×** as fast as PyTorch. The game of life gains least: it is nearly all
copying of small numbers, which memory decides. Importing party.torch takes
54 ms, PyTorch 345 ms; party.numpy takes longer than NumPy, 55 ms to 23.

YAML is one function rather than a program: `yaml.safe_load` of a 100 KB file.
The other rows, slower ones too, are in [party.yaml](yaml.md#how-fast-it-is).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/yaml-dark.svg">
  <img src="assets/yaml-light.svg" alt="Loading 100 KB of YAML takes PyYAML 75 ms, its C library 8.9 ms and party.yaml 0.28 ms" width="100%">
</picture>

## A real service

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/service-dark.svg">
  <img src="assets/service-light.svg" alt="The report endpoint takes 322 ms with its analytics in Python and 16 ms with them compiled" width="100%">
</picture>

```
python demos/shop/measure.py
```

`demos/shop/` is a FastAPI service with a SQLite database. The script
starts it as plain Python and as the binary that `party` builds, fills each
with the same 1200 orders over HTTP, and times every endpoint (one client, one
connection, medians):

<details>
<summary><b>Every endpoint</b></summary>

| Endpoint | `python service.py` | The binary `party` builds |
|---|---|---|
| `POST /orders` (insert into SQLite) | 0.54 ms | 0.53 ms |
| `GET /health` | 0.31 ms | 0.31 ms |
| `GET /orders/{id}` (join) | 0.32 ms | 0.32 ms |
| `GET /customers/ada/orders` | 0.35 ms | 0.34 ms |
| `GET /stats` (group by over 1200 orders) | 0.44 ms | 0.43 ms |
| Report, analytics in Python | 324.2 ms | 322.3 ms |
| Report, analytics compiled by Party | 16.2 ms | 16.2 ms |
| Report with 8 clients at once, Python analytics | 3.0 per second | 3.0 per second |
| Report with 8 clients at once, compiled analytics | 45.6 per second | 44.9 per second |
| Memory in use at the end | 71 MB | 63 MB |

</details>

- The binary is as fast as plain Python on everything the framework and the
  database do: that code is the same CPython.
- The endpoint that computes is **19.9× faster** with its analytics compiled.
- Several clients at once do not add up beyond one core, compiled or not: the
  compiled code runs with Python's interpreter lock held.

## Frameworks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/frameworks-dark.svg">
  <img src="assets/frameworks-light.svg" alt="Response times with plain Python and with Party: Django /cards 43.7 to 1.86 ms, FastAPI /score 33 to 1.6 ms, Django /prices 20.9 to 0.83 ms, and a page that only routes the same" width="100%">
</picture>

```
python3 demos/projects/measure.py
```

A Django site and a FastAPI service, each run on plain Python and boosted
(`python -m party.boost`: the same Python, with Party compiling the
project's own computing functions as they are imported). Neither project
mentions Party. The script starts both servers side by side and asks them in
turns over HTTP on one open connection; times are medians, and every answer
is checked to be the same. Measured with Python 3.15.2 on Apple silicon.

<details>
<summary><b>Every route of both projects</b></summary>

**Django 6.1.4** (`manage.py runserver`). Party compiled four functions of
[`catalog/pricing.py`](../demos/projects/django_shop/catalog/pricing.py).

| Route | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| `/` (routing and a JSON reply, no computing) | 0.19 ms | 0.19 ms | 1.0× |
| `/cards` (checks 60,000 card numbers) | 43.7 ms | 1.86 ms | **23.5×** |
| `/prices` (prices 1,500 order sizes) | 20.9 ms | 0.83 ms | **25.1×** |
| `/cards`, 8 clients at once | 22.7 per second | 550.7 per second | **24.2×** |
| `/prices`, 8 clients at once | 48.1 per second | 1224.8 per second | **25.5×** |
| First answer after starting | 0.20 s | 0.23 s | |
| The same, the first time (Party compiles) | | 0.63 s | |
| Memory in use at the end | 95 MB | 100 MB | |

**FastAPI 0.168.1** (uvicorn 0.57.0, one process). Party compiled four
functions of [`scoring.py`](../demos/projects/fastapi_scores/scoring.py).

| Route | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| `/` (routing and a JSON reply, no computing) | 0.22 ms | 0.23 ms | 1.0× |
| `/score` (a 200,000-step walk, averaged and scored) | 33.0 ms | 1.60 ms | **20.6×** |
| `/score`, 8 clients at once | 31.0 per second | 679.6 per second | **21.9×** |
| First answer after starting | 0.17 s | 0.18 s | |
| The same, the first time (Party compiles) | | 0.51 s | |
| Memory in use at the end | 96 MB | 58 MB | |

</details>

What the numbers say:

- **A route that computes in plain Python is 21× to 25× faster.** These
  routes were written to spend nearly all their time in such functions:
  integer loops in the Django site, float arithmetic over lists in the
  FastAPI service.
- **A route that does not compute is exactly as fast as before.** Routing,
  the ORM, templates, validation and the database driver are the framework's
  code and run on CPython either way. A view that reads rows and renders a
  template gains nothing; the gain of any route is the share of its time
  spent in functions Party compiled.
- **Several clients gain by about the same factor**, not more: compiled code
  holds Python's interpreter lock, so one process still uses one core.
- **Memory is the same for Django and lower for FastAPI.** The plain FastAPI
  server grows from 56 MB to about 120 MB while 8 clients each build lists of
  200,000 Python floats; boosted, those lists live in the compiled code and
  are freed after each call.
- **The first start costs about 0.4 s more**, while Party compiles.
  The compiled modules are kept, and later starts take what plain Python
  takes, give or take a tenth of a second.

The same two projects on other versions (Django 4.2, 5.2 and 6.1; FastAPI
0.110 and 0.168; Python 3.12 to 3.15) gave the same answers every time, at
11× to 26× for Django and 14× to 17× for FastAPI:
[`demos/projects/RESULTS.md`](../demos/projects/RESULTS.md), which also has
Flask, a worker pool and the machine-learning programs below.

## Machine learning

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ml-dark.svg">
  <img src="assets/ml-light.svg" alt="The Python stages of seven machine-learning programs are 3.7 to 35.4 times faster; the frameworks' own work stays as it is" width="100%">
</picture>

```
python3 demos/projects/ml.py
```

Seven programs in which a framework does one part of the work and Python
loops do another, each run on plain Python and boosted (`python -m
party.boost`). Every program reports how long each of its stages took, so
the two parts can be told apart. The times are medians of five runs of each
kind, taken in turns, with Python 3.15.2 on Apple silicon; both ways print
the same, which the script checks.

<details>
<summary><b>The seven programs, stage by stage</b></summary>

**NumPy 2.5.5: three models written as classes** ([`class_models/`](../demos/projects/class_models/)). A k-means clustering of 30,000 points, a particle swarm of 120 particles and a Q-learning agent, each a class in [`models.py`](../demos/projects/class_models/models.py) with its state on the object (arrays, lists, numbers) and its loops in methods that call each other. Party compiles each method when it is first called, for what the object holds.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| NumPy: the points, the grid, the random numbers | 12.1 ms | 10.9 ms | 1.1× |
| The models: methods that loop | 2.21 s | 101.7 ms | **21.7×** |
| The whole run, imports included | 2.26 s | 181.6 ms | 12.5× |

**transformers 5.27.1: sampling, tagging, aligning** ([`hf_decode/`](../demos/projects/hf_decode/)). A GPT-2 and a BERT built with Hugging Face `transformers` (small ones, weights from a seed, nothing downloaded) hand back `float32` arrays. [`decode.py`](../demos/projects/hf_decode/decode.py) does what comes after the model: a repetition penalty, softmax and nucleus sampling for each of 48 tokens written; Viterbi over the tag scores of 24 sentences; dynamic time warping of 60 tokens against 400 audio frames, the way word timestamps are made.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| transformers: the models | 83.4 ms | 81.5 ms | 1.0× |
| Decoding: Python loops over the `float32` arrays, and NumPy's sorting | 242.3 ms | 59.4 ms | **4.1×** |
| The whole run, imports included | 1.75 s | 1.61 s | 1.1× |

**scikit-learn 1.10.0: a classifier and its report** ([`sklearn_report/`](../demos/projects/sklearn_report/)). scikit-learn makes 200,000 rows, fits a logistic regression on half and predicts the rest. [`metrics.py`](../demos/projects/sklearn_report/metrics.py) then computes the confusion matrix, top-k accuracy, calibration error, log loss and average precision as loops over the arrays scikit-learn handed back.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| scikit-learn: data, training, predicting | 183.2 ms | 180.4 ms | 1.0× |
| The report: Python loops, and NumPy's sorting | 201.7 ms | 54.6 ms | **3.7×** |
| The whole run, imports included | 896.7 ms | 787.9 ms | 1.1× |

**PyTorch 2.15.0: scoring a sequence model** ([`torch_wer/`](../demos/projects/torch_wer/)). PyTorch predicts a token for each of 600 frames of 300 utterances. [`scoring.py`](../demos/projects/torch_wer/scoring.py) merges the repeats, drops the blanks and counts the edit distance to what was said: the token error rate that speech models are judged by, as loops over `int64` arrays.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| PyTorch: the model's predictions | 45.2 ms | 45.9 ms | 1.0× |
| Scoring: Python loops over the token ids | 1.52 s | 110.1 ms | **13.8×** |
| The whole run, imports included | 2.05 s | 669.3 ms | 3.1× |

**NumPy 2.5.5: Q-learning** ([`numpy_qlearning/`](../demos/projects/numpy_qlearning/)). NumPy holds the grid, the table of values and the random numbers. [`learn.py`](../demos/projects/numpy_qlearning/learn.py) is the textbook algorithm, 60,000 episodes of it, reading and updating the table item by item.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| NumPy: the grid, the table, the random numbers | 11.4 ms | 10.4 ms | 1.1× |
| Learning: Python loops over the arrays | 2.85 s | 80.5 ms | **35.4×** |
| The whole run, imports included | 2.91 s | 155.9 ms | 18.7× |

**MLX 0.32.5: a character model** ([`mlx_chars/`](../demos/projects/mlx_chars/)). [`data.py`](../demos/projects/mlx_chars/data.py) turns 1.5 million characters into ids, cuts them into half a million training rows and shuffles them, with loops that fill NumPy arrays. MLX trains a small network on the rows for 300 steps.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| Data: Python loops fill the training rows | 1.43 s | 177.9 ms | **8.0×** |
| MLX: training | 113.9 ms | 115.8 ms | 1.0× |
| The whole run, imports included | 1.66 s | 430.5 ms | 3.9× |

**PyTorch 2.15.0: training on made data** ([`torch_train/`](../demos/projects/torch_train/)). [`features.py`](../demos/projects/torch_train/features.py) makes 76,800 labelled points in plain Python, with lists, and PyTorch trains on them for 30 epochs.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| Data: Python loops make the labels | 255.8 ms | 15.0 ms | **17.1×** |
| PyTorch: training | 735.7 ms | 756.9 ms | 1.0× |
| The whole run, imports included | 1.54 s | 1.34 s | 1.1× |

</details>

What the numbers say:

- **The stages that are Python loops are 3.7× to 35.4× faster.** Party compiles the
  functions in them to assembly, for the arrays they are called with.
- **The frameworks' own stages do not change.** Fitting, predicting and
  training already run in the frameworks' compiled code, on CPython either
  way. Party does not make PyTorch, scikit-learn, NumPy or MLX themselves
  faster.
- **The whole run gains 1.1× to 18.7×**, depending on how much of it was Python
  loops, with starting Python and importing the framework included. The
  Q-learning run is nearly all Python loops, so nearly all of it gets
  faster. The PyTorch training script gains least, training being nearly all
  of it, and so does the transformers program, where importing the library
  takes 1.6 of its 2 seconds.
- **The scikit-learn report gains less than its functions do.** Those are 5×
  to 21× faster one by one; the stage also sorts the scores with NumPy four
  times and formats the output, which is the same either way.
- **The first boosted run is slower** (1.0 to 4.7 s here): Party compiles each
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

## A transformer in plain Python

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/transformer-dark.svg">
  <img src="assets/transformer-light.svg" alt="Training a small transformer on Tiny Shakespeare: plain Python 400 s, Party with every sum in Python's order 5.51 s, PyTorch 1.11 s, Party 991 ms" width="100%">
</picture>

Two blocks, self-attention, hand-written gradients and Adam, in
[one file of plain Python](../demos/transformer/gpt.py) that imports nothing but `math`,
`sys` and `time`. It is trained from random weights, then it writes.

<details>
<summary><b>Both texts: training and writing, with and without <code>--exact</code></b></summary>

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

</details>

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

Measured by `demos/transformer/measure.py`: the median of three runs for the small model, one run for
Shakespeare (plain Python's takes minutes). The times are the program's own, around the training and
around the writing. PyTorch runs `demos/transformer/torch_gpt.py` on 64-bit floats with its own random
weights, so its losses are not these; it is there for its times.

## Compiled functions inside Python programs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/calls-dark.svg">
  <img src="assets/calls-light.svg" alt="A Django view is 23 times faster with its function compiled, a FastAPI endpoint 22 times, a script 14 times; word lengths of a long text 0.6 times and one call of a trivial function 0.1 times: those are slower" width="100%">
</picture>

<details>
<summary><b>Every case</b></summary>

| Case | Pure Python | Compiled | Ratio |
|---|---|---|---|
| Django view counting primes below 300,000 | 221.8 ms | 9.7 ms | 23× |
| FastAPI endpoint, same function | 222.7 ms | 10.2 ms | 22× |
| A script through `party --hybrid` (prime counter and Fibonacci, compiled automatically) | 374 ms | 26 ms | 14× |
| One call of a trivial function | about 33 ns | about 335 ns | 0.1× |
| Word lengths of an 88,000-character string | 0.32 ms | 0.51 ms | 0.6× |

</details>

The last two bars are the cost of crossing between Python and compiled code:
a call costs about a third of a microsecond, and strings and lists are copied.
Compiling pays for functions that do real work per call.
