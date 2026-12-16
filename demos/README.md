# Demos

Eight programs that show the three ways to use Party, each run with one
command, and a playground for trying your own code:

```
python3 demos/playground/server.py      # then open http://127.0.0.1:8777
```

The [notebooks](notebooks/README.md) race NumPy and PyTorch programs against Party's cups
of them: a GPT that writes Shakespeare, a network that reads digits, the Mandelbrot set.

[party-transformer](party-transformer/README.md) is the real GPT-2 with OpenAI's weights, as a page of PyTorch
and through Hugging Face's `transformers`.

The [playground](playground/README.md) runs any Python program under CPython
and as a Party binary side by side and shows both times.

```
cd demos
./run.sh                 # all of them
./run.sh flask           # one of them
./run.sh cli shop        # several
```

The first run makes a virtual environment in `demos/.venv` with Flask, Django,
FastAPI and Party (from this repository) in it. Binaries go to `demos/build`.
You need `python3` (3.9 or newer) and `cc`; Apple's command line tools provide
both.

| Demo | Mode | What it shows |
| --- | --- | --- |
| [`cli/`](cli/wordfreq.py) | compiled | A word-frequency tool compiled entirely to assembly. The binary links only the system library: no Python is needed to run it. |
| [`accelerator/`](accelerator/use_it.py) | accelerator | An ordinary Python program that loads compiled functions with `party.accel.load` and calls them like Python functions. |
| [`flask/`](flask/app.py) | hybrid | A Flask app as one binary. Its four computing functions are compiled without the app mentioning Party. |
| [`django/`](django/app.py) | hybrid | A Django app (views, URL routing, JSON) as one binary. |
| [`fastapi/`](fastapi/app.py) | hybrid | A FastAPI app (validation, error handling) as one binary. |
| [`shop/`](shop/service.py) | hybrid + accelerator | A FastAPI service on SQLite whose analytics are compiled. |
| [`transformer/`](transformer/README.md) | compiled | A transformer in plain Python: trained from random weights, then it writes. Party trains it 301 to 403 times faster than CPython, and faster than the same model in PyTorch; with `--exact` its output is CPython's byte for byte, 72 times faster. `cd transformer && python3 measure.py` |
| [`artem-paper/`](artem-paper/README.md) | compiled | The two-dimensional experiments of the paper "Guidance as Variance Matching" (arXiv:2611.34801), reproduced in plain Python and compiled to assembly. `./run.sh paper` |

## Whole projects, boosted

[`projects/`](projects/README.md) holds twelve projects of the kinds people
build (a Django site, a FastAPI service, a Flask app, a pool of workers, a
NumPy pipeline, and machine-learning programs on PyTorch, transformers, scikit-learn,
NumPy and MLX) and a runner that tries each on
every Python on the machine and several versions of each framework:

```
python3 demos/projects/matrix.py
```

Each is run on plain Python and with `python -m party.boost`, which compiles
the project's own modules as they are imported, and every answer is compared.
[`projects/RESULTS.md`](projects/RESULTS.md) has the last run.

## Running one by hand

Every demo is a plain Python file, so `python app.py` always works and gives
the same answers. To build it with Party, use the `party` command from the
environment that has the frameworks:

```
source .venv/bin/activate

# compiled: a native binary, no Python inside
party cli/wordfreq.py -o build/wordfreq
build/wordfreq ../README.md 8

# accelerator: Python stays in charge and calls compiled functions
python accelerator/use_it.py

# hybrid: the app and Python in one binary, computing functions compiled
party --hybrid flask/app.py -o build/flask-demo
build/flask-demo               # call every route once and print the answers
build/flask-demo serve         # serve on http://127.0.0.1:8771
```

With the Flask server running:

```
curl http://127.0.0.1:8771/
curl http://127.0.0.1:8771/primes/300000
curl "http://127.0.0.1:8771/primes/300000?engine=python"     # the original Python function
curl "http://127.0.0.1:8771/mandelbrot?width=100&height=36"
curl "http://127.0.0.1:8771/distance?a=kitten&b=sitting"
```

## The Flask demo

`flask/app.py` imports nothing from Party. When `party --hybrid` builds it,
Party finds the top-level functions that only compute (`count_primes`, `fib`,
`mandelbrot`, `edit_distance`), compiles them to assembly and puts them in the
binary. Flask itself, the routes and the JSON handling run on the Python that
is inside the binary. A compiled function is used when its arguments have the
types it was compiled for; otherwise the Python original runs.

Every route reports how long its function took and which engine ran it.
Measured on an Apple M-series laptop with CPython 3.15:

| Route | Python | Compiled by Party |
| --- | --- | --- |
| `/primes/300000` | 246 ms | 13 ms |
| `/fib/30` | 47 ms | 2.6 ms |
| `/distance` (two 500-letter texts) | 14.5 ms | 7.4 ms |
| `/mandelbrot` (64 x 20, 300 steps) | 14 ms | 0.9 ms |

The answers are the same in both columns; `./run.sh flask` prints them.

## The shop

`shop/service.py` is the largest demo: a FastAPI service that stores orders in
SQLite and answers a report endpoint. `shop/measure.py` starts it as plain
Python and as a Party binary and compares the endpoints under load; see
[docs/performance.md](../docs/performance.md) for the numbers.
