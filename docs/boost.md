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

## NumPy arrays

A loop over a NumPy array is the slow thing in a lot of numerical Python:
every item becomes an object on its way in and out. Boosted, such a loop is
compiled as it is written:

```python
import numpy as np

def calibration_error(confidence, correct, bins):
    total = np.zeros(bins)
    right = np.zeros(bins)
    for c, ok in zip(confidence, correct):
        b = min(int(c * bins), bins - 1)
        total[b] += c
        right[b] += ok
    ...
```

What kind of array a parameter gets is only known when the function is
called, so that is when it is compiled: once for every combination of element
type and number of dimensions it is called with, and kept on disk after that.
In a file that imports NumPy the parameters need no annotations: a parameter
that does not say what it is takes what it is given, an array or a number.

```
[party] metrics.py: compiled calibration_error for float64[:], float64[:] (0.40 s)
```

**What compiles.** Arrays of `float64`, `float32`, `int64`, `int32` and
`uint8`, of one or two dimensions. In the function an array may be:

- read and written by item: `a[i]`, `a[i, j]`, `a[i][j]`, also in place
  (`a[i] += x`), with negative indexes
- measured: `len(a)`, `a.shape[0]`, `a.shape[1]`, `rows, cols = a.shape`,
  `a.size`, `a.ndim`
- gone through: `for x in a`, `enumerate(a)`, `zip(a, b)`, and for one
  dimension `sum(a)`, `min(a)`, `max(a)`, `sorted(a)`, `any(...)`, `all(...)`
- taken a row of (`row = g[i]`, `for row in g`): the row is an array of one
  dimension, and writing into it writes into the array, as in NumPy. An
  array of two dimensions travels as one block, with nothing made for each
  row, unless a row is passed on whole (to another function, to `sum()`)
- passed to another function of the file, and returned
- made: `np.zeros`, `np.ones`, `np.empty` (of `n` or `(n, m)`, with
  `dtype=np.float32` or another of the five, or without), `np.zeros_like`
  and its siblings, `a.copy()`

`np.sqrt(x)` and `np.abs(x)` of a number, and `np.inf`, `np.nan`, `np.pi`,
`np.e`, are understood, and so is everything else a compiled function may
use: `math`, lists of its own, other functions of the file.

**What stays with CPython.** Anything else that touches an array or NumPy:
slices (`a[1:]`), arithmetic on whole arrays (`a * 2`), methods and other
NumPy functions (`a.mean()`, `np.exp(x)`, `np.sum(a)`). Those already run in
NumPy's own compiled code. So do arrays of every other type (`float16`,
`bool`, `int16` ...), and Party says so once:

```
[party] metrics.py: total stays with CPython for arrays of float16 (Party compiles float32, float64, int32, int64, uint8)
```

**`float32`, `int32` and `uint8`.** NumPy computes with these its own way,
and the compiled code follows it step for step:

- A `float32` sum, difference, product or quotient is rounded to single
  precision right away, also when the other number is one of Python's:
  `x * 0.1` first makes `0.1` a `float32`. Comparisons do the same. Party
  works out which kind every number in the function is, compiles each
  operation the way NumPy would do it, and rounds with the processor's own
  instruction. Results are the same to the last bit.
- An `int32` or a `uint8` wraps around in NumPy when a result does not fit
  (`uint8(200) + uint8(100)` is 44). Compiled code checks instead, and hands
  the call back to Python when that happens, so NumPy decides.
- Where Party cannot be sure which kind a number is at some operation, the
  function stays with CPython for those arrays, and the report says so. The
  same goes for `**`, `//` and `%` on `float32` (NumPy rounds inside those),
  for a `float32` number passed on to another function, and for `min()` or
  `max()` of a `float32` and a Python float that a `float32` cannot hold
  exactly.
- These rules are NumPy 2's. With NumPy 1, whose rules were different, only
  `float64` and `int64` arrays are compiled.

**How it stays the same as Python.**

- The compiled code works on a copy of each array. When the call ends well,
  the arrays it wrote into get their numbers back. When it raises, nothing
  was changed and the Python function runs. That is how a division by zero
  still gives NumPy's `inf` and a warning, and an `int64` that overflows
  still wraps around: the compiled code refuses both, and NumPy decides.
- A result that Python would hand back as a NumPy number (`numpy.float64`,
  `numpy.int64`, `numpy.bool_`) comes back as one, and a plain `int` or
  `float` stays plain. Where that depends on the numbers (`best = 0.0`, then
  `best = max(best, x)` for every item), the compiled code keeps track.
- Two arguments that share their numbers (an array and a slice of it) go to
  Python when the function writes into one of them, and so does an array
  that is read-only.
- An empty array goes to Python.

**What it costs.** About 3 microseconds a call, and one copy of each array
(a block copy: 1 ms for a million numbers). For a loop over a handful of
numbers that is more than the loop takes in Python, and such a function may
be called a million times. So when the arrays of a call hold 256 numbers or
fewer, the first six calls are timed, three compiled and three in Python
(each call still runs once), and the faster way is kept for arrays of about
that size. Larger arrays are timed the same way when a compiled call takes
under 100 microseconds: a function that looks at forty numbers of eight
thousand is cheaper in Python than the hand-over is. A function with no loop
at all is left alone.

## Methods

A method that loops is compiled too, when it is first called on an object:

```python
class KMeans:
    def __init__(self, points, k):
        self.centres = points[:k].copy()
        self.labels = np.zeros(len(points), dtype=np.int64)
        self.k = k
        self.inertia = 0.0

    def fit(self, points, rounds):
        for _ in range(rounds):
            self.assign(points)
            self.update(points)
        return self.inertia
```

```
[party] models.py: compiled KMeans.fit for an object with float, float64[:, :], int, int64[:] (0.33 s)
```

An object lives in Python, and compiled code cannot reach into it. So Party
takes what the method uses of the object out of it, runs the compiled method
on that, and puts back what changed when the call has ended well. When it
raises, the object is as it was and the Python method runs. The methods of
the object that the method calls (`assign` and `update` above) are compiled
with it and work on the same things.

**What can be taken out of an object:** its ints, floats, bools and strings
(NumPy's `float64` and `int64` numbers too), its lists of those and lists of
such lists, and its NumPy arrays. An attribute that the method gives a NumPy
number holds a NumPy number afterwards, as in Python.

**What a method may do with the object:** read and set those attributes,
change its lists and arrays in place, call its other methods, use the
constants written in the class.

**What leaves a method to CPython:** giving the object a new attribute, or
one of its lists or arrays a new value (`self.items = []`); handing the
object itself, or one of its lists, to anything else; attributes that are
other objects, dicts, sets or empty lists; a NumPy number put into one of
the object's lists; properties and `__slots__`; a subclass of the class the
method is written in; more than eight things in all (what is taken out of
the object and the method's own arguments).

**What it costs.** Taking things out and putting them back is paid on every
call: a few microseconds, and a copy of each list and array. A method called
a million times on a small object would be slower for it, so the first calls
are timed both ways, as for arrays, and the faster is kept; and a method
that Python keeps answering stops being looked at for a thousand calls at a
time. The gain is where the loop is inside the method.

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

Measured on the twelve projects in [`demos/projects/`](../demos/projects/README.md),
each run on plain Python and boosted, on Python 3.10 to 3.15 and several
versions of each framework: [`demos/projects/RESULTS.md`](../demos/projects/RESULTS.md)
has every row. In every one the boosted program gave the same answers.

Those projects do their work in loops on purpose. A project that spends its
time in the database, in templates or inside NumPy's own functions will see
little or nothing. For machine-learning programs, where a framework does part
of the work and Python loops the rest, [Performance](performance.md#machine-learning)
has the times of each part.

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
- In a function over NumPy arrays, a result that was taken out of a list the
  function built, picked by `min()` or `max()` among three values or more, or
  handed back by another function of the file comes back as a NumPy number
  whenever it could be one. Python hands back a plain number there if that is
  what it happened to be. The value is the same.

`python3 tests/boost/run.py` checks the module itself,
`python3 tests/auto/run.py` calls thirty everyday shapes of function compiled
and interpreted and compares the results, and `python tests/arrays/run.py`
and `python tests/methods/run.py` (with a Python that has NumPy) do the same
for functions over arrays and for methods.
