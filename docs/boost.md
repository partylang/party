# Boost: Party for a project that runs on Python

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

```
python -m party.boost manage.py runserver
```

This runs the program on the Python you started it with, exactly as
`python manage.py runserver` would, and compiles what Party can of the
project's own modules as they are imported. Nothing in the project changes:
no decorator, no import of Party, no build step.

It is for programs that will never be one compiled binary: a Django or FastAPI
site, a training script, a tool built on a dozen packages. The frameworks run
as they always do. What changes is the project's own plain Python: a function
that only computes, and that loops or recurses, is compiled to ARM64 assembly
the first time its module is imported.

## What gets compiled

The same functions a [hybrid binary](hybrid.md) compiles in its main file, in
every module of the project. A function qualifies if it uses only its
parameters, local variables, built-ins like `len` and `range`, `math`, module
constants and other qualifying functions; does no I/O; has no `try` or `with`;
only reads the lists it is given; and, if it returns a value, returns one on
every path (a search that can fall off the end gives `None` in Python, which
compiled code cannot give, so it stays with CPython).

Each compiled function keeps its Python version behind a guard. The compiled
one runs when the arguments have exactly the types it was compiled for
(unannotated parameters: `int`). In every other case, and whenever the
compiled one raises anything (an integer beyond 64 bits, for example), the
Python function runs. So results do not change.

Views, routes, models and anything else that touches a framework stay on
CPython, and so does every module outside the project: the standard library,
`site-packages`, a virtual environment, `migrations`.

## The project, and the processes it starts

The project is the folder of the program. `--root` names another:

```
python -m party.boost --root ~/site ~/site/tools/report.py --year 2026
```

Every Python process the program starts is boosted too: Django's reloader,
uvicorn's workers, a `multiprocessing` pool. That goes through the
environment (`PARTY_BOOST`, and a folder with a `sitecustomize.py` first on
`PYTHONPATH`), so a child process needs nothing special. A `sitecustomize` of
your own still runs.

## What you see

One line on stderr for each module that got something compiled:

```
[party] catalog/pricing.py: compiled bulk_price, count_valid, luhn_valid, price_table (0.41 s)
```

The time is Party's compile. The library is kept (under
`~/Library/Caches/party/boost`, or `PARTY_BOOST_CACHE`) and used again until
the module or Party changes, so a second start reports `0.00 s`.

## What to expect

Measured on the six projects in [`demos/projects/`](../demos/projects/README.md),
each run on plain Python and boosted, on Python 3.10 to 3.15 and several
versions of each framework: [`demos/projects/RESULTS.md`](../demos/projects/RESULTS.md)
has every row. In every one the boosted program gave the same answers.

Those projects do their work in loops on purpose. A project that spends its
time in the database, in templates or in NumPy will see little or nothing.

Where it does not help, or costs a little:

- **One cheap pass over a long list.** A list given to a compiled function is
  checked and copied on every call, about 50 ns an item. A function that only
  walks the list once (a sum, a count, a histogram) takes about that long in
  Python already, so it is no faster compiled, and can be slower. The gain
  comes from work that is more than one pass: nested loops, many steps per
  item, or loops over numbers that never were a list.
- **Integers beyond 64 bits.** Such a function is not compiled, or falls back
  to Python on the call where a value overflows.
- **The first run.** Compiling a module takes a few tenths of a second, once.
- **Programs that end at once.** Loading Party into the process costs about
  20 ms the first time a module is compiled.

## Where it differs from Python

- Deep recursion: Python stops at its recursion limit (1000 calls by
  default), compiled code at 1 MB of stack, which is much deeper. A compiled
  function can finish where Python would have raised `RecursionError`.
- Everything in [Differences from Python](differences.md) that concerns a
  compiled function applies to these functions while their arguments fit.

`python3 tests/boost/run.py` checks the module itself, and
`python3 tests/auto/run.py` calls thirty everyday shapes of function compiled
and interpreted and compares the results.
