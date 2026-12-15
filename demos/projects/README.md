# Projects: real kinds of program, boosted

Twelve small projects, each the shape of something people build, each with a
module of plain Python that does the work. They answer one question: when a
project is run with [`python -m party.boost`](../../docs/boost.md) (on Python,
with Party compiling its own modules as they are imported), does it still do
exactly what it did, and how much faster is the part Party compiled?

| Folder | What it is | Run it | The module Party compiles |
|---|---|---|---|
| [`django_shop/`](django_shop/) | a Django site | `manage.py runserver 8000` | `catalog/pricing.py`: card checks and a price table, integer loops |
| [`fastapi_scores/`](fastapi_scores/) | a FastAPI service on uvicorn | `main.py 8000` (add `2` for two worker processes) | `scoring.py`: a random walk, a moving average and a spread, lists of floats |
| [`flask_text/`](flask_text/) | a Flask app | `app.py 8000` | `textstats.py`: edit distance over a word list, strings |
| [`torch_train/`](torch_train/) | a PyTorch training script | `train.py` | `features.py`: the loops that make the training data |
| [`numpy_pipeline/`](numpy_pipeline/) | a command-line pipeline with argparse and NumPy | `pipeline.py --rows 2000000` | `stats.py`: passes over a list of integers |
| [`workers/`](workers/) | a pool of worker processes | `main.py` | `primes.py`: each worker imports and runs it for itself |
| [`sklearn_report/`](sklearn_report/) | a scikit-learn classifier and its report | `report.py 200000` | `metrics.py`: confusion matrix, top-k accuracy, calibration error, average precision, as loops over the arrays scikit-learn hands back |
| [`torch_wer/`](torch_wer/) | a PyTorch sequence model and its score | `score.py 300 600` | `scoring.py`: CTC collapse and edit distance over arrays of token ids |
| [`numpy_qlearning/`](numpy_qlearning/) | reinforcement learning with NumPy | `train.py 60000 24` | `learn.py`: tabular Q-learning, loops over the table and the grid |
| [`mlx_chars/`](mlx_chars/) | a character model trained with MLX | `train.py 1500000 300` | `data.py`: text to ids, training rows, shuffling, as loops that fill arrays |
| [`hf_decode/`](hf_decode/) | a GPT-2 and a BERT from Hugging Face `transformers`, and the decoding around them | `run.py 48 24 400` | `decode.py`: repetition penalty, softmax, nucleus sampling, Viterbi and dynamic time warping, over the models' `float32` output |
| [`class_models/`](class_models/) | k-means, a particle swarm and a Q-learning agent, each a class | `train.py 30000 120 20000` | `models.py`: the methods of the three classes, compiled when first called on an object |

The last six are machine-learning programs: a framework does one part of
the work and Python loops over NumPy arrays do another. Party compiles those
loops [when they are first called](../../docs/boost.md#numpy-arrays), for the
arrays they are called with.

To try one by hand, from a virtual environment that has the framework and
Party:

```
cd demos/projects/django_shop
python manage.py runserver 8000                    # plain
python -m party.boost manage.py runserver 8000     # boosted
curl "http://127.0.0.1:8000/cards?count=60000"
```

In [Mode](https://github.com/partylang/mode), open the folder, open the file,
set the arguments from the file name next to Run, and press Run: Mode picks
"Python, with Party for its modules" by itself for these entry points, which
is `python -m party.boost`.

## The speed, measured

```
python3 demos/projects/measure.py           # Django and FastAPI, plain and boosted, side by side
```

`measure.py` starts the Django site and the FastAPI service on plain Python
and boosted, asks both the same things over HTTP in turns, and prints the
time of each route, the answers per second with 8 clients at once, the time to
start and the memory in use. The last run is in
[Performance](../../docs/performance.md#frameworks) and
[`frameworks.json`](frameworks.json). It uses the virtual environments the
matrix makes.

## Machine learning, stage by stage

```
python3 demos/projects/ml.py                # the six above and the PyTorch training script
```

Each of these programs says how long each of its stages took. `ml.py` runs
them plain and boosted in turns and prints, for every stage, both times: the
framework's stages, which Party does not touch, and the stages that are
Python loops. The last run is in
[Performance](../../docs/performance.md#machine-learning) and
[`ml.json`](ml.json).

## The matrix

```
python3 demos/projects/matrix.py            # every project, every framework version, every Python
python3 demos/projects/matrix.py --list     # what would run
python3 demos/projects/matrix.py --only flask --python 3.14
```

`matrix.py` runs each project twice on each Python it finds (3.10 to 3.15)
and each framework version it lists (Django 4.2, 5.2 and 6; FastAPI and Flask,
old and current; PyTorch; NumPy 1 and 2; scikit-learn; MLX; transformers): once on plain
Python, once boosted.
It compares every reply of the servers and everything the programs print, and
writes what happened to [`RESULTS.md`](RESULTS.md). It makes its virtual
environments under `demos/projects/.venvs/` (not kept in git) and needs the network
the first time, to install the frameworks.

A cell that cannot be installed (a framework with no build for a new Python)
or that does not run on plain Python is reported as that, not as a failure of
Party. A boosted run that gives a different answer, or that fails where plain
Python did not, makes `matrix.py` exit with an error.

## What "boosted" does, and does not

[`docs/boost.md`](../../docs/boost.md) has the whole of it. In short: Python
runs the program as it always does, in the program's process and in every
Python process it starts. Each time a module of the project is imported, Party
compiles the functions in it that only compute and that loop or recurse, to
ARM64 assembly, and puts a guard in front of each: the compiled version runs
when the arguments have the types it was compiled for, and the Python function
runs in every other case and whenever the compiled one raises.

So the frameworks themselves run as they always do. A view, a route, a model,
anything that touches the framework, stays on CPython. What changes is the
project's own number-crunching, and only where Party can compile it.

The times in `RESULTS.md` are for these projects, whose work was put in loops
on purpose. A project that spends its time in the database or in NumPy will
see little or nothing.
