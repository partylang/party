# Performance

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

Every number here comes from a script in this repository. Run it and you get
your own.

## Compiled programs against CPython

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" alt="Bar chart: Party binaries are 1.9 to 33.0 times faster than CPython on 13 benchmarks" width="100%">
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
| `nbody` | Float arithmetic: planets moving under gravity | 0.665 s | 0.020 s | **33.0×** | 14.3 MB | 1.5 MB |
| `collatz` | Integer arithmetic in a tight loop | 2.151 s | 0.075 s | **28.5×** | 13.6 MB | 1.5 MB |
| `matrix` | Nested lists: matrix multiplication | 0.447 s | 0.016 s | **28.4×** | 18.3 MB | 5.1 MB |
| `shapes` | Method calls that are decided by the object: inheritance | 0.622 s | 0.026 s | **24.0×** | 13.9 MB | 1.5 MB |
| `fib` | Recursive calls | 0.772 s | 0.045 s | **17.0×** | 13.6 MB | 1.5 MB |
| `queens` | Backtracking search: recursion with lists | 1.917 s | 0.184 s | **10.4×** | 13.7 MB | 1.5 MB |
| `exceptions` | Raising and catching exceptions | 0.455 s | 0.054 s | **8.5×** | 13.6 MB | 1.5 MB |
| `objects` | Creating objects, reading fields, calling methods | 0.961 s | 0.118 s | **8.2×** | 213.4 MB | 115.9 MB |
| `comprehensions` | List and dict comprehensions, sum, min, max, any | 0.555 s | 0.095 s | **5.8×** | 31.9 MB | 9.7 MB |
| `sieve` | Indexing and updating one large list | 1.102 s | 0.191 s | **5.8×** | 166.2 MB | 154.0 MB |
| `strings` | Building, splitting, joining and searching strings | 0.207 s | 0.081 s | **2.5×** | 70.1 MB | 116.5 MB |
| `dicts` | Dicts with string keys and with integer keys | 0.433 s | 0.170 s | **2.5×** | 267.0 MB | 71.4 MB |
| `sorting` | Sorting numbers, strings and tuples | 0.500 s | 0.257 s | **1.9×** | 115.0 MB | 80.3 MB |

Geometric mean over the 13 benchmarks: **9.2×**.

### Against the Python that Homebrew installs

The Python in these tables is the ordinary one: `brew install python` gives
Python 3.15, and that is the interpreter the numbers above were measured
with. Homebrew's Python 3.14 is the other version in common use, so the same
benchmarks were run against it too (`/opt/homebrew/bin/python3.14 bench/run.py`;
results in `bench/results-python3.14.json`).

| Benchmark | Python 3.15.2 | Party | Speedup | Python 3.14.7 | Party | Speedup |
|---|---|---|---|---|---|---|
| `nbody` | 0.665 s | 0.020 s | **33.0×** | 0.695 s | 0.020 s | **34.7×** |
| `collatz` | 2.151 s | 0.075 s | **28.5×** | 2.004 s | 0.074 s | **27.1×** |
| `matrix` | 0.447 s | 0.016 s | **28.4×** | 0.433 s | 0.016 s | **27.8×** |
| `shapes` | 0.622 s | 0.026 s | **24.0×** | 0.544 s | 0.026 s | **21.0×** |
| `fib` | 0.772 s | 0.045 s | **17.0×** | 0.803 s | 0.046 s | **17.5×** |
| `queens` | 1.917 s | 0.184 s | **10.4×** | 1.728 s | 0.185 s | **9.3×** |
| `exceptions` | 0.455 s | 0.054 s | **8.5×** | 0.452 s | 0.053 s | **8.6×** |
| `objects` | 0.961 s | 0.118 s | **8.2×** | 0.942 s | 0.118 s | **8.0×** |
| `comprehensions` | 0.555 s | 0.095 s | **5.8×** | 0.512 s | 0.096 s | **5.3×** |
| `sieve` | 1.102 s | 0.191 s | **5.8×** | 1.057 s | 0.191 s | **5.5×** |
| `strings` | 0.207 s | 0.081 s | **2.5×** | 0.203 s | 0.081 s | **2.5×** |
| `dicts` | 0.433 s | 0.170 s | **2.5×** | 0.399 s | 0.172 s | **2.3×** |
| `sorting` | 0.500 s | 0.257 s | **1.9×** | 0.504 s | 0.258 s | **1.9×** |
| Geometric mean | | | **9.2×** | | | **8.8×** |

The two interpreters are within a few percent of each other, and so are the
speedups.

Reading the table:

- **Loops, calls, objects and floats are where Party is strongest**: 8× to
  33×.
- **Sorting, dicts and strings gain least** (1.9× to 2.5×). Their time goes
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
| `/` (routing and a JSON reply, no computing) | 0.28 ms | 0.27 ms | 1.0× |
| `/cards` (checks 60,000 card numbers) | 51.8 ms | 2.21 ms | **23.4×** |
| `/prices` (prices 1,500 order sizes) | 24.9 ms | 1.05 ms | **23.8×** |
| `/cards`, 8 clients at once | 18.9 per second | 453.3 per second | **24.0×** |
| `/prices`, 8 clients at once | 40.0 per second | 971.4 per second | **24.3×** |
| First answer after starting | 0.25 s | 0.27 s | |
| The same, the first time (Party compiles) | | 0.77 s | |
| Memory in use at the end | 95 MB | 100 MB | |

**FastAPI 0.168.1** (uvicorn 0.57.0, one process). Party compiled four
functions of [`scoring.py`](../demos/projects/fastapi_scores/scoring.py).

| Route | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| `/` (routing and a JSON reply, no computing) | 0.43 ms | 0.38 ms | 1.1× |
| `/score` (a 200,000-step walk, averaged and scored) | 38.5 ms | 2.00 ms | **19.3×** |
| `/score`, 8 clients at once | 25.8 per second | 532.0 per second | **20.6×** |
| First answer after starting | 0.18 s | 0.24 s | |
| The same, the first time (Party compiles) | | 0.93 s | |
| Memory in use at the end | 115 MB | 59 MB | |

Reading the tables:

- **A route that computes in plain Python is 19× to 24× faster.** These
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
- **The first start costs about 0.7 s more**, while Party compiles.
  The compiled modules are kept, and later starts take what plain Python
  takes, give or take a tenth of a second.

The same two projects on other versions (Django 4.2, 5.2 and 6.1; FastAPI
0.110 and 0.168; Python 3.12 to 3.15) gave the same answers every time, at
17× to 26× for Django and 14× to 18× for FastAPI:
[`demos/projects/RESULTS.md`](../demos/projects/RESULTS.md), which also has
Flask, a worker pool and the machine-learning programs below.

## Machine learning

```
python3 demos/projects/ml.py
```

Seven programs in which a framework does one part of the work and Python
loops do another, each run on plain Python and boosted (`python -m
party.boost`). Every program reports how long each of its stages took, so
the two parts can be told apart. The times are medians of five runs of each
kind, taken in turns, with Python 3.15.2 on Apple silicon; both ways print
the same, which the script checks.

**NumPy 2.5.5: three models written as classes** ([`class_models/`](../demos/projects/class_models/)). A k-means clustering of 30,000 points, a particle swarm of 120 particles and a Q-learning agent, each a class in [`models.py`](../demos/projects/class_models/models.py) with its state on the object (arrays, lists, numbers) and its loops in methods that call each other. Party compiles each method when it is first called, for what the object holds.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| NumPy: the points, the grid, the random numbers | 13.3 ms | 12.3 ms | 1.1× |
| The models: methods that loop | 2.46 s | 116.6 ms | **21.1×** |
| The whole run, imports included | 2.52 s | 205.8 ms | 12.2× |

**transformers 5.27.1: sampling, tagging, aligning** ([`hf_decode/`](../demos/projects/hf_decode/)). A GPT-2 and a BERT built with Hugging Face `transformers` (small ones, weights from a seed, nothing downloaded) hand back `float32` arrays. [`decode.py`](../demos/projects/hf_decode/decode.py) does what comes after the model: a repetition penalty, softmax and nucleus sampling for each of 48 tokens written; Viterbi over the tag scores of 24 sentences; dynamic time warping of 60 tokens against 400 audio frames, the way word timestamps are made.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| transformers: the models | 90.7 ms | 87.2 ms | 1.0× |
| Decoding: Python loops over the `float32` arrays, and NumPy's sorting | 259.2 ms | 60.9 ms | **4.3×** |
| The whole run, imports included | 1.96 s | 1.79 s | 1.1× |

**scikit-learn 1.10.0: a classifier and its report** ([`sklearn_report/`](../demos/projects/sklearn_report/)). scikit-learn makes 200,000 rows, fits a logistic regression on half and predicts the rest. [`metrics.py`](../demos/projects/sklearn_report/metrics.py) then computes the confusion matrix, top-k accuracy, calibration error, log loss and average precision as loops over the arrays scikit-learn handed back.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| scikit-learn: data, training, predicting | 184.6 ms | 186.7 ms | 1.0× |
| The report: Python loops, and NumPy's sorting | 205.8 ms | 57.5 ms | **3.6×** |
| The whole run, imports included | 914.1 ms | 809.2 ms | 1.1× |

**PyTorch 2.15.0: scoring a sequence model** ([`torch_wer/`](../demos/projects/torch_wer/)). PyTorch predicts a token for each of 600 frames of 300 utterances. [`scoring.py`](../demos/projects/torch_wer/scoring.py) merges the repeats, drops the blanks and counts the edit distance to what was said: the token error rate that speech models are judged by, as loops over `int64` arrays.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| PyTorch: the model's predictions | 48.3 ms | 46.5 ms | 1.0× |
| Scoring: Python loops over the token ids | 1.56 s | 135.8 ms | **11.5×** |
| The whole run, imports included | 2.13 s | 738.0 ms | 2.9× |

**NumPy 2.5.5: Q-learning** ([`numpy_qlearning/`](../demos/projects/numpy_qlearning/)). NumPy holds the grid, the table of values and the random numbers. [`learn.py`](../demos/projects/numpy_qlearning/learn.py) is the textbook algorithm, 60,000 episodes of it, reading and updating the table item by item.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| NumPy: the grid, the table, the random numbers | 12.3 ms | 10.9 ms | 1.1× |
| Learning: Python loops over the arrays | 2.99 s | 90.9 ms | **32.9×** |
| The whole run, imports included | 3.05 s | 172.1 ms | 17.7× |

**MLX 0.32.5: a character model** ([`mlx_chars/`](../demos/projects/mlx_chars/)). [`data.py`](../demos/projects/mlx_chars/data.py) turns 1.5 million characters into ids, cuts them into half a million training rows and shuffles them, with loops that fill NumPy arrays. MLX trains a small network on the rows for 300 steps.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| Data: Python loops fill the training rows | 1.62 s | 196.1 ms | **8.3×** |
| MLX: training | 191.3 ms | 192.6 ms | 1.0× |
| The whole run, imports included | 1.94 s | 545.2 ms | 3.6× |

**PyTorch 2.15.0: training on made data** ([`torch_train/`](../demos/projects/torch_train/)). [`features.py`](../demos/projects/torch_train/features.py) makes 76,800 labelled points in plain Python, with lists, and PyTorch trains on them for 30 epochs.

| Stage | Plain Python | Boosted | Faster |
|---|---:|---:|---:|
| Data: Python loops make the labels | 286.2 ms | 17.0 ms | **16.8×** |
| PyTorch: training | 824.0 ms | 843.8 ms | 1.0× |
| The whole run, imports included | 1.71 s | 1.51 s | 1.1× |

Reading the tables:

- **The stages that are Python loops are 3.6× to 32.9× faster.** Party compiles the
  functions in them to assembly, for the arrays they are called with.
- **The frameworks' own stages do not change.** Fitting, predicting and
  training already run in the frameworks' compiled code, on CPython either
  way. Party does not make PyTorch, scikit-learn, NumPy or MLX themselves
  faster.
- **The whole run gains 1.1× to 17.7×**, depending on how much of it was Python
  loops, with starting Python and importing the framework included. The
  Q-learning run is nearly all Python loops, so nearly all of it gets
  faster. The PyTorch training script gains least, training being nearly all
  of it, and so does the transformers program, where importing the library
  takes 1.6 of its 2 seconds.
- **The scikit-learn report gains less than its functions do.** Those are 5×
  to 21× faster one by one; the stage also sorts the scores with NumPy four
  times and formats the output, which is the same either way.
- **The first boosted run is slower** (1.0 to 3.4 s here): Party compiles each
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

Two blocks, self-attention, hand-written gradients and Adam, in
[one file of plain Python](../demos/transformer/gpt.py) that imports nothing but `math`,
`sys` and `time`. It is trained from random weights, then it writes.

**On the sentences in the file** (15,888 weights, 240 steps):

| | Training | Writing |
|---|---:|---:|
| Plain Python 3.15.2 | 50.6 s | 3.53 s |
| Party | 691 ms | 62 ms |
| Party `--fast` | 171 ms | 17 ms |
| PyTorch 2.15.0 | 351 ms | 95 ms |

**On Tiny Shakespeare from Hugging Face** (30,400 weights, 600 steps; the last tenth of the text is kept aside to test on):

| | Training | Writing |
|---|---:|---:|
| Plain Python 3.15.2 | 402 s | 10.2 s |
| Party | 5.46 s | 184 ms |
| Party `--fast` | 987 ms | 38 ms |
| PyTorch 2.15.0 | 1.12 s | 125 ms |

- **Party** prints what Python prints, byte for byte: the same losses and the same text. It is 73× and 74× faster at training, 57× and 56× at writing.
- **`party --fast`** hands the matrix products in those loops to Apple's Accelerate. Sums are then taken in another order, so results agree with Python's to rounding, not to the last bit: here every loss printed, to four decimals, is the same. Training is 296× and 407× faster than Python.
- **PyTorch** runs the same model, as a reference: `party --fast` trains it in 171 ms against 351 ms, and in 987 ms against 1.12 s.
- **What the speed buys:** Python needs 402 s for those 600 steps. In 395 s Party (as written, no `--fast`) does 44,000. The loss on text it never saw goes from 2.3806 to 1.7807, and what it writes goes from letters to lines:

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
