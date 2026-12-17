# Converting Python to Party: status

Last updated: 2026-12-14

This file tracks how much of Python runs as Party-compiled assembly, what runs
some other way, and what comes next. The numbers come from
`python3 tests/conformance.py`; rerun it and update this file whenever the
compiler or the library changes.

## Where things stand

| Measure | Today | Goal |
|---|---|---|
| Statement kinds compiled | 28 of 28 | 28 |
| Expression kinds compiled | 29 of 29 | 29 |
| Standard library modules with a Party version | 11 of 192, most partial | 192 |
| Value types | `int float bool str list dict set tuple None` and class instances | adds `bytes complex frozenset` and big integers |
| CPython's own library files that compile unchanged | 36 of 635 (the trivial ones) | 635 |
| Tests passing (`python3 tests/run.py`) | 74 of 74 | all |
| The same on Apple's own Python 3.9 (`/usr/bin/python3 tests/run.py`) | 71 of 74; the other 3 print what newer Pythons print (`math.cbrt`, more exact sums of floats, the list of keywords). The cups need Python 3.11 | 74 of 74 |
| party.numpy against NumPy (`tests/numpy/`) | NumPy's own tests: 31,611 of 32,827 in the chosen files (96.3%), 1,349 of 1,353 about random numbers, 39% in the others. Every operation on every pair of dtypes: 17,004 cases, none different. `linalg` and `fft`: 99,348 cases, all identical. Faster on 1,691 of 1,694 timed rows; ten whole programs 2.3 times as fast (`bench/cups/run.py`) | `StringDType`, `nditer` |
| party.yaml against PyYAML (`tests/yaml/`) | 1,541,828 random texts and objects, none different; ahead of PyYAML on all 14 rows of `measure.py`, of libyaml on 11 | ahead of libyaml on all |
| party.torch against PyTorch (`tests/torch/`) | Operations with their gradients: 1,110 cases, 1,058 identical, 51 to rounding, 1 different. The rest of the functions: 2,945 cases, none different. Layers, optimizers and programs: 290 cases, 199 identical, 90 to rounding, 1 different; 1,400 random layers, none different. Random numbers: all identical. Faster than PyTorch on all 22 rows of `measure.py` (1.02 to 7.1 times) | keep it |
| CPython's own language tests, run by a Party binary (`python3 tests/cpython/suite.py`) | 75 of 75 modules, 5,528 tests, same results as python | all |
| Syntax by usage: statements and expressions in CPython's library that are of kinds Party compiles | 100.00% (3,372,548 of 3,372,548) | 100% |
| Accelerator checks passing (`python3 tests/accel/run.py`) | 456 of 456 | all |
| God-level tuning: matrix products in loops, on Accelerate (`python3 tests/fast/run.py`) | 12 of 12 nests taken; every program prints what Python prints, as `party` builds it and with `--exact` | all |
| Functions Party picks by itself, compiled against interpreted (`python3 tests/auto/run.py`) | 21 of 29 everyday shapes compiled, all with the same results; 8 left to CPython | all compiled, same results |
| Boost checks passing (`python3 tests/boost/run.py`) | 15 of 15 | all |
| Methods, with Party in front against plain Python (`python tests/methods/run.py`) | 51 of 51 calls give the same value, of the same type, and leave the object with the same attributes, on Python 3.12 to 3.15 | all, for more kinds of object |
| Functions over NumPy arrays, with Party in front against plain Python (`python tests/arrays/run.py`) | 342 of 342 cases give the same value, of the same type, and leave the arrays the same, on arrays of `float64`, `float32`, `int64`, `int32` and `uint8` | all, on more kinds of array |
| Real projects boosted, same answers as plain Python (`python3 demos/projects/matrix.py`) | 66 of 72 project, framework and Python combinations (the other 6 could not be installed: NumPy 1.26 has no build for Python 3.13 or later) | all |
| Benchmarks faster than CPython 3.15 (`python3 bench/run.py`) | 13 of 13 (geometric mean 9.4x; float n-body: 34.1x) | |

Syntax handled is not the whole story. Party still fixes one type per variable
(an int variable cannot later hold a float) and has no big integers, and most
real library code needs those.

## Four ways a program runs

| Way | What it is | State |
|---|---|---|
| Compiled (`party app.py`) | The whole program becomes assembly. No interpreter, no C. | Works for the subset in the README |
| Hybrid (`party --hybrid app.py`) | A program outside the subset becomes a binary that runs its source on the CPython it links. Functions of the main file that only compute are compiled into it automatically, with the Python version as fallback. Not self-contained. | Works. Django and FastAPI run this way (`demos/django/` and `demos/fastapi/`, `demos/shop/`) |
| Boosted (`python -m party.boost app.py`) | The program runs on CPython as it is. The computing functions of the project's own modules are compiled as the modules are imported, with the Python version as fallback, in the program and in every process it starts. A function over NumPy arrays is compiled when it is first called, for the arrays it is called with, and a method when it is first called on an object. | Works. Django 4.2 to 6, FastAPI, Flask, PyTorch, transformers, scikit-learn, NumPy and MLX programs on Python 3.10 to 3.15: `demos/projects/` |
| Accelerator (`party --shared`, `party.accel`) | Functions compiled by Party, called from ordinary CPython code such as a Django view. | Works for functions taking and returning `int`, `bool`, `float`, `str`, and `list`, `dict` and `tuple` of those at any nesting. `accel.load(path, nogil=True)` lets other threads run during a call. Exceptions arrive as Python exceptions |

Compiling and running on CPython are joined for the main file of a program: `party --hybrid` compiles
its computing functions without the program being changed. Measured on a
script with a prime counter and a recursive Fibonacci: 374 ms under `python`,
26 ms in the hybrid binary, same output. `python -m party.boost` does the same
for the modules a program imports, without building a binary. Still to do:
imported modules inside a hybrid binary, and methods.

## What you can build today

| You want | Compiled to assembly | Hybrid binary (runs on CPython) | Compiled functions inside a Python app |
|---|---|---|---|
| A command-line tool: arguments, environment, exit codes | Yes | Yes | |
| Reading and writing text files, directories | Yes | Yes | |
| Number crunching with ints and floats, `math`, `random` | Yes, 8x faster on average | Yes; computing functions of the main file are compiled automatically | Yes |
| Classes, exceptions, your own modules | Yes | Yes | Inside the compiled file |
| A web service (FastAPI, Django, Flask ...) | No: needs sockets and the frameworks | Yes: `demos/shop/`, `demos/django/` and `demos/fastapi/` | Yes: the service's hot functions |
| A database (SQLite, and any driver installed for CPython) | No: needs `sqlite3` or sockets | Yes: `demos/shop/` uses SQLite | Pass query results in as lists of numbers or strings |
| JSON, regular expressions, dates, HTTP clients | No | Yes | |
| Anything with third-party packages | No | Yes, if installed where `party` runs | |

The full service in `demos/shop/` shows the three working together: a
FastAPI app with a SQLite database, built into one binary with `party
--hybrid`, whose analytics (`analytics.py`) are compiled by Party and called
through `party.accel`. Measured on a report over 400 orders: 307 ms with the
analytics in Python, 23 ms compiled, same result. The web framework and the
database driver in that binary run on CPython; only `analytics.py` is
compiled.

### The shop service, measured

`python demos/shop/measure.py` starts the service as plain Python and as
the hybrid binary, fills each with the same 1200 orders over HTTP, and times
every endpoint (one client, one connection; median of 200 to 1200 requests):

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

What the numbers say: the binary is as fast as plain Python on everything the
framework and the database do, because that code is the same CPython. The
one endpoint that computes is 14.7 times faster with its analytics compiled.
Several clients at once do not add up beyond one core, compiled or not: the
compiled code runs with Python's interpreter lock held.

## Language

Every kind of statement and expression in Python's grammar is compiled (28 of
28 and 29 of 29; `python3 tests/conformance.py` counts them, and
[Language](language.md) lists what each covers). Converted: `int`, `float`,
`bool`, `str`, `list`, `dict`, `set`, `tuple`, `None`; all operators; every
control statement including `match`; functions with defaults, keyword
arguments, `*args`, decorators, closures and `nonlocal`; generators and
coroutines (`async` / `await` on Party's own event loop); comprehensions;
f-strings with Python's format specs; classes with single inheritance,
`super()`, special methods, class constants, properties, static and class
methods; exceptions, `except*`, `with`; text files; type aliases and type
parameters; `import` of the user's own files and of Party's library modules.

That every kind is compiled does not mean every program is: the rows below
are what still sends a program to the hybrid path.

Not converted, roughly in the order they block library code:

| Missing | What it blocks |
|---|---|
| Library modules Party has no version of (`codecs`, `collections`, `re`, `io`, `builtins` ...) | most library files stop at an import |
| Base classes from other modules, multiple inheritance, relative imports | about 90 library files stop here first |
| A variable or container holding more than one type, or different functions | `json.loads`, callback tables, most dynamic code |
| Big integers | results beyond 64 bits raise `OverflowError` today |
| `**kwargs`, keyword-only parameters, property setters, slices with a step | |
| Bytes | `struct`, `base64`, `hashlib`, sockets |

## Standard library

Modules live in `party/lib/`, written in the Python that Party compiles.
Everything listed is tested against CPython in `tests/programs/`.

| Module | Converted | Missing |
|---|---|---|
| `bisect` | `bisect bisect_left bisect_right insort insort_left insort_right` | `key=`, `hi=None` |
| `heapq` | `heappush heappop heapify heapreplace heappushpop nsmallest nlargest` (same heap order as CPython) | `merge`, `key=` |
| `keyword` | `kwlist softkwlist iskeyword issoftkeyword` | |
| `math` | constants, `sqrt exp log log2 log10 pow`, trigonometry, `floor ceil trunc fabs fmod copysign degrees radians isnan isinf isfinite`, `gcd lcm factorial isqrt comb perm` | `hypot dist fsum prod erf gamma` and the hyperbolic functions; `gcd` of more than two numbers |
| `os` | `environ getenv getcwd getpid listdir mkdir rmdir remove unlink rename sep name linesep` | `walk makedirs stat chdir`, processes |
| `os.path` | `join` (up to five parts) `split basename dirname splitext exists isfile isdir getsize isabs` | `abspath normpath relpath expanduser` ... |
| `open()` (built in) | text files: modes `r w a x`, `read readline readlines write writelines close`, line iteration, `with` | binary mode, `+` modes, `seek tell`, encodings other than UTF-8 |
| `random` | `seed random uniform randint randrange choice shuffle getrandbits` (same numbers as CPython for a seed) | `sample choices gauss`, unseeded entropy |
| `string` | all constants | `Template`, `Formatter`, `capwords` |
| `sys` | `argv exit maxsize platform stdout.write stderr.write` | `stdin`, `path`, `modules` ... |
| `time` | `time perf_counter monotonic sleep time_ns perf_counter_ns monotonic_ns` | `localtime strftime` and everything else with structs |

Not started: the other 182 modules.

## Frameworks

| Framework | Compiled | Hybrid | Boosted | Accelerator |
|---|---|---|---|---|
| Django 6.1 | No. Needs most of the language table above, plus `sqlite3`, `socket`, `re` and other C modules | Runs: models, ORM, templates, routing, test client, `runserver --noreload` | Runs, reloader included. Routes that compute: 43.7 ms to 1.86 ms (23.5x) and 20.9 ms to 0.83 ms (25.1x); a route that does not: 0.2 ms either way | A view calling a compiled prime counter: 221.8 ms in Python, 9.7 ms compiled (23x) |
| FastAPI 0.168 | No. Its validation layer, pydantic, is a Rust extension built against CPython | Runs: routes, pydantic validation, test client, uvicorn | Runs, with one process or several. A route that computes on lists of floats: 33.0 ms to 1.60 ms (20.6x); a route that does not: 0.2 ms either way | An endpoint calling the same function: 222.7 ms in Python, 10.2 ms compiled (22x) |

The Boosted column is `python3 demos/projects/measure.py`; [Performance](performance.md#frameworks) has the full tables.

### Machine learning

Party does not compile these frameworks and does not make their own code
faster: PyTorch, scikit-learn, NumPy and MLX already run compiled kernels,
on CPython. What it compiles is the Python a program runs around them.

| Framework | What a boosted run compiles | Measured (`python3 demos/projects/ml.py`) |
|---|---|---|
| NumPy 2.5 (and 1.26) | Loops over arrays of one or two dimensions: items read and written, in place too, new arrays made and returned. `float64` and `int64`; with NumPy 2 also `float32`, `int32` and `uint8`, computed the way NumPy computes with them | Q-learning over a table and a grid, 60,000 episodes: 2.85 s to 80 ms (35.4x); the whole program, Python starting and NumPy imported included: 2.91 s to 156 ms (18.7x) |
| transformers 5.27 | Loops over the `float32` arrays a model hands back: sampling, Viterbi, alignment | Decoding around a GPT-2 and a BERT: 242 ms to 59 ms (4.1x); its functions one by one 7x to 23x. The models themselves: unchanged |
| Models written as classes | Their methods that loop, with the object's numbers, lists and arrays taken out and put back | k-means, a particle swarm and a Q-learning agent: 2.21 s to 102 ms (21.7x); the whole program 2.26 s to 182 ms (12.5x) |
| scikit-learn 1.10 | The same, over the arrays it hands back (`float64` probabilities, `int64` labels) | A classifier's report: 202 ms to 55 ms (3.7x); its functions one by one 5x to 21x |
| PyTorch 2.15 | Loops over what `.numpy()` gives (scores, token ids, labels), and plain-Python data preparation | Token error rate: 1.52 s to 110 ms (13.8x). Making training data with lists: 256 ms to 15 ms (17.1x). Training itself: unchanged |
| MLX 0.32 | Loops that fill the NumPy arrays a model is trained on | Half a million training rows from text: 1.43 s to 178 ms (8.0x). Training itself: unchanged |

Not compiled yet: arrays of `bool`, `float16` and the other integer types;
`**`, `//` and `%` on `float32`; slices and arithmetic on whole arrays (those
run in NumPy either way); tensors themselves, which a loop has to read
through `.numpy()`. [Boost](boost.md#numpy-arrays) has what
an array may be used for, and [Performance](performance.md#machine-learning)
every stage of every program.

Accelerator limits, measured or known:

- A call into compiled code costs about 480 ns against about 33 ns for a Python
  call, and strings and containers are copied at the boundary (200,000 floats
  in and out in 4 ms, 200,000 strings in 11 ms). A function that does
  little work per call, or per element, can be slower than Python: a
  word-length function on an 88,000-character string took 0.51 ms compiled
  against 0.32 ms in Python.
- Class instances cannot cross the boundary yet. Dict keys can be `int`,
  `bool`, `str` or tuples of those.
- When a compiled call ends in an exception, what the function itself had
  built is not freed (its arguments are, unless the function reassigns the
  parameter).
- Every call holds a lock of its module, so calls into one compiled file run
  one at a time, also with `nogil=True`.
- Recursion in compiled code is stopped with a `RecursionError` after 1 MB of stack.

## Next

1. Loops, next: simple loops two numbers to an instruction (where the result is the same bit for bit; reordered sums unless `--exact`); indexes proven in range for a loop that holds loops, and for a list reached through an object; matrix products on Accelerate for NumPy arrays of two dimensions too, and for matrices kept as lists of rows. NumPy arrays: `bool` and the remaining types; `**`, `//` and `%` on `float32`; a `float32` number passed from one function to another; slices. Torch tensors and MLX arrays taken as they are, without `.numpy()`. `sorted()` of floats with nan in the same order as Python.
2. `**kwargs`, property setters, and containers that hold different functions.
3. Automatic compilation: methods of objects that hold other objects, dicts or empty lists, and methods in a hybrid binary (a boosted run compiles the methods of flat objects); imported modules inside a hybrid binary (a boosted run has them); functions that may return `None`.
4. Accelerator: class instances across the boundary; containers in the functions that hybrid binaries compile automatically; free what a function built before it raised.
5. Bytes and binary files.
6. Floats, remaining: exact comparison of huge ints with floats, `statistics`. Format specs computed at run time (`f"{x:{width}}"`).

## Log

- **2026-12-14** Party started: ints, strings, control flow and functions, compiled straight from the syntax tree.
- **2026-12-14** Rebuilt on an IR with register allocation, a heap with reference counting, and a runtime written in Party's own Python. Strings and lists.
- **2026-12-14** Dicts, tuples, `None`, comprehensions, classes with inheritance, exceptions, 27 string and list methods. Benchmark suite: 7.8x geometric mean over CPython 3.15.
- **2026-12-14** Installable as `party`. `import`, and the first library modules: `math`, `os`, `os.path`, `random`, `string`, `sys`, `time`.
- **2026-12-14** `--hybrid`: Django and FastAPI apps run from Party-built binaries, on CPython. Accelerator work started.
- **2026-12-14** `bisect`, `heapq`, `keyword`. Library at 10 of 192 modules.
- **2026-12-14** Accelerator merged: `party --shared` and `party.accel.load()`. Compiled functions run inside Django and FastAPI at about 22x for a compute-heavy view.
- **2026-12-14** Floats: arithmetic, comparison, conversion, printing and `.Nf` formatting with CPython's exact digits (through the system C library); float functions in `math`, `time` and `random`. Float n-body benchmark: 11.4x.
- **2026-12-14** Files and `with`: `open()` for text files, context managers, `print(file=)`, and the file functions of `os` and `os.path`.
- **2026-12-14** Functions as values: `lambda`, nested defs that use outer variables, functions passed and returned, `sorted` / `min` / `max` with `key=`, `map`, `filter`, built-ins such as `len` and `str.lower` passed around.
- **2026-12-14** `examples/service/`: a FastAPI service with a SQLite database, built as a hybrid binary, with its analytics compiled by Party (report endpoint 307 ms in Python, 23 ms compiled).
- **2026-12-14** Too deep a recursion raises a catchable `RecursionError` instead of crashing, in programs and in compiled functions called from Python, at no measurable cost. `split()` and `strip()` know all of Unicode's whitespace.
- **2026-12-14** Hybrid binaries compile the computing functions of the main file automatically, guarded by argument types, with the Python function as fallback (374 ms to 26 ms on a test script). Floats cross the accelerator boundary. The shop service measured over HTTP: database endpoints 0.3 to 0.5 ms in both forms, report endpoint 309 ms in Python and 21 ms compiled.
- **2026-12-14** Renamed from PAss to Party: the command is `party`, the package `party`, the repository `partylang/party`.
- **2026-12-14** New landing README with pictures drawn from the benchmark results (`docs/assets/build.py`), and the reference text moved into a documentation set under `docs/`.
- **2026-12-14** `osx.sh` builds a signed macOS installer package (`dist/party-0.1.0.pkg`): the `party` command in `/usr/local/bin`, the compiler in `/usr/local/lib/party`. Signed with a Developer ID and notarized by Apple; its package identifier is `org.partylang.party`.
- **2026-12-15** `python -m party.boost program.py`: runs a program on CPython and compiles the computing functions of the project's own modules as they are imported, in the program and in every Python process it starts (a reloader, workers, a pool). `docs/boost.md`, `tests/boost/run.py` (15 checks).
- **2026-12-15** `demos/projects/`: six projects (Django, FastAPI, Flask, PyTorch, a NumPy pipeline, a worker pool) and `matrix.py`, which runs each on plain Python and boosted across Python 3.10 to 3.15 and several versions of each framework and compares every answer. Results in `demos/projects/RESULTS.md`.
- **2026-12-15** The guard in front of an automatically compiled function checks a list argument in C (`map`, `min`, `max`) instead of a Python loop: 10 ms for 400,000 integers, was 30 ms, which was more than a single pass over that list costs in Python.
- **2026-12-15** Bug fixed: a function that returns a value on some paths and falls off the end on others (a search that finds nothing) was compiled automatically and returned 0 where Python returns `None`. Such functions now stay with CPython (`auto.py`). Found by `tests/auto/run.py`, new: thirty everyday shapes of function, each called compiled and interpreted.
- **2026-12-14** `demos/`: six runnable demos with `demos/run.sh` (compiled command-line tool, accelerator, Flask, Django, FastAPI, the shop). The Flask demo's computing functions are compiled automatically. `examples/web` and `examples/service` moved there.
- **2026-12-14** `str.isalpha`, `isdigit`, `isalnum` and `repr()` of strings now agree with CPython for all of Unicode (tables taken from the Python that runs the compiler); found by the word-count demo.
- **2026-12-14** Benchmarks also measured against Homebrew's Python 3.14.7: geometric mean 7.7x (8.0x against Homebrew's 3.15.2). Table in `docs/performance.md`.
- **2026-12-14** `demos/artem-paper/`: the two-dimensional experiments of "Guidance as Variance Matching" (arXiv:2611.34801) in one plain Python file, compiled entirely to assembly. Output identical to CPython's, 31.1 s to 3.9 s (8.0x).
- **2026-12-14** Optimizer: a reference taken and given back around a short read (an item of a global list, a field) is dropped when nothing in between can free the object; values no longer have to survive calls that only raise; float constants are folded; `>>` by a constant is one instruction. `random.gauss` added, identical to CPython's.
- **2026-12-14** Two bugs fixed, both with tests: register liveness ignored the jump of a float comparison, so a value needed after a call could be lost (`tests/programs/float_branch.py`); the clock system call could write eight bytes through a stale register (`tests/programs/time_calls.py`).
- **2026-12-14** Accelerator: `list`, `dict` and `tuple` values of any nesting cross in both directions, converted in bulk (200,000 floats in and out in 4 ms, 200,000 strings in 11 ms; was 11 ms and 256 ms). `accel.load(path, nogil=True)` lets other Python threads run during a compiled call. Arguments are freed when a call raises, unless the function reassigns the parameter. `tests/accel/run.py`: 452 checks.
- **2026-12-14** Bug fixed: when two threads called compiled functions that both raised, one could read the other's exception after it was cleared and crash the process. Every call now holds a lock of its module until its result or exception is read; a regression check runs in a subprocess.
- **2026-12-14** `evals/run.py` runs every check and measurement with one command and writes `evals/results.json`: tests, accelerator, frameworks, conformance, the 13 benchmarks, the paper demo, the shop service.
- **2026-12-14** Benchmarks re-measured after today's optimizer work: geometric mean 8.3x against Python 3.15.2 (was 8.0x), 7.8x against 3.14.7; `collatz` 28.8x.
- **2026-12-14** Sets: literals, `set()`, comprehensions, `in`, the four operators and their in-place forms, comparisons and 17 methods. A set is a dict without values at run time, so it keeps insertion order (CPython's order differs; see `docs/differences.md`).
- **2026-12-14** Format specs in f-strings: sign, `#`, `,` and `_` separators, `=` alignment, and the presentations `e E g G % F x X o b`, with CPython's exact digits. `round(x, places)` for floats and ints. `strip`/`lstrip`/`rstrip` with characters. The walrus operator `:=`. Tests: 50 of 50; expression kinds 21 of 29.
- **2026-12-14** `*args` (a tuple, compiled per combination of argument types), `f(*a_tuple)` in calls, and decorators: plain, stacked, with arguments, on nested defs. `functools` with `cache`, `lru_cache`, `wraps`, `reduce`. Tuples whose items have one type can be iterated. Fixed: two nested defs with the same name in different functions got the same symbol. Tests: 51 of 51.
- **2026-12-14** `nonlocal`: a variable that an inner function changes is moved into a one-item list both functions hold (a rewrite of the syntax tree in `party/vals.py`). Tests: 52 of 52.
- **2026-12-14** `tests/cpython/suite.py`: CPython's own test suite as a yardstick. A Party binary runs 75 of its language test modules with the same results as python, and every statement and expression in CPython's library is counted by kind to give the share Party compiles. It is the `cpython` evaluation in `evals/run.py`.
- **2026-12-14** `match` statements (all pattern kinds; guards), starred assignment and unpacking in list, tuple, set and dict displays, `type` aliases and type parameters. Statement kinds 24 of 28, expression kinds 24 of 29; what is left is async/await, `except*`, generators (in progress) and template strings. Tests: 55 of 55.
- **2026-12-14** `except*` with `ExceptionGroup`, and template strings (`t"..."`), both as rewrites of the syntax tree onto small classes in `party/lib`. Statement kinds 25 of 28, expression kinds 26 of 29: what is left is async/await and generators. Tests: 57 of 57.
- **2026-12-14** `party app.py` now builds every Python program: to assembly when the whole program compiles, otherwise as a hybrid binary (what `--hybrid` asked for before). `--strict` refuses a program that is not compiled whole. Tests, benchmarks and the compiled demos use `--strict`.
- **2026-12-14** `isinstance(x, C)` narrows `x` to `C` inside the branch it guards (`if`, `elif`, `and`, conditional expressions), so fields and methods of a subclass can be used there. `from __future__ import ...` is accepted. Tests: 58 of 58.
- **2026-12-14** Classes: constants in the class body, `@staticmethod`, `@classmethod` (lifted to module level by a rewrite of the syntax tree) and `@property`. Tests: 59 of 59.
- **2026-12-14** Generators: `yield`, `yield from` with return values, generator expressions as values, `send` / `throw` / `close`; compiled as resumable functions whose live values sit in the generator object (1.5 ns per value, 16x CPython on a 50M-item loop); abandoned generators run their `finally` blocks and free what they hold.
- **2026-12-14** `async def`, `await`, `async with`, `async for`: a coroutine is rewritten into a generator before lowering, and `party/lib/asyncio.py` is an event loop on generators with `run`, `sleep`, `gather` and `create_task` that runs tasks in asyncio's order. With this, every kind of statement (28 of 28) and expression (29 of 29) in Python's grammar is compiled, and syntax by usage over CPython's library is 100%. Tests: 69 of 69.
- **2026-12-14** `demos/playground/`: a local web page that runs any Python program under CPython and as a Party binary side by side (14 examples; 2.4x to 27x on them, same output). `demos/artem-paper/demo.html`: the paper's experiment as an interactive page.
- **2026-12-15** Frameworks measured boosted against plain Python (`demos/projects/measure.py`): Django 6.1 routes that compute 18x to 19x faster, FastAPI 0.168 8.4x, routes that do not compute unchanged. In the README and in Performance.
- **2026-12-15** Functions over NumPy arrays are compiled in boosted runs (`party/arrays.py`): when first called, for the element type (`float64`, `int64`) and the dimensions (one or two) they are called with, with no annotations needed. The compiled code works on copies and writes back when a call ends well; results that Python hands back as NumPy numbers come back as NumPy numbers. 221 of 221 test cases the same as Python. Four machine-learning programs added to `demos/projects/` (scikit-learn, PyTorch, NumPy, MLX): their Python loops 3.4x to 19.4x faster, the frameworks' own work unchanged.
- **2026-12-15** Two wrong answers fixed, both found by the array tests and both older than them. `max(a, b)` and `min(a, b)` of floats gave another result than Python when one was nan (24 of 50 combinations in `tests/programs/minmax_nan.py`). Sorting floats with a nan among them gives another order than Python's sort; compiled code that Python calls into now refuses such a sort, so that Python does it. A module constant written as `A, B = 0, 1` is now seen as one.
- **2026-12-15** Arrays of `float32`, `int32` and `uint8` are compiled too (with NumPy 2). `party/arrays.py` works out which kind every number in a function is at every place in it and compiles each operation the way NumPy does it: `float32` arithmetic rounded to single precision after every step (a new instruction in the compiler, `fsingle`, checked against NumPy on 20,018 values), `int32` and `uint8` checked for wrapping. Where it cannot be sure, the function stays with CPython. `demos/projects/hf_decode/`: sampling, Viterbi and alignment over the `float32` output of Hugging Face `transformers` models, 4.2x faster. For arrays of 256 numbers or fewer, the first calls are timed compiled and in Python and the faster is kept.
- **2026-12-15** The runtime keeps freed blocks of 1 KB to 64 KB in lists by size. Until now every list longer than about 125 items was mapped from the kernel when made and unmapped when dropped, about 2 microseconds each time, paid for every row of a table and every temporary list in a loop. Edit distance over 200 by 190 token ids: 0.85 ms to 0.33 ms; handing a 60 by 400 array to compiled code: 109 to 34 microseconds; the PyTorch scoring program's Python part: 4.8x to 11.9x faster than plain Python. The 13 benchmarks are unchanged (8.1x measured, 8.3x before: within noise). Arrays of any size are now timed against Python when a compiled call takes under 100 microseconds, which catches a function that touches forty numbers of eight thousand.
- **2026-12-15** In functions over NumPy arrays, an array of two dimensions is one list (the number of columns, then the rows one after the other) and not a list of rows, wherever every use of it allows that: items by `[i, j]` or `[i][j]`, lengths and shape, a row taken by name, loops over rows and over a row. Nothing has to be made or copied for every row; a row passed to another function or to `sum()` keeps the list of rows. NumPy's checks on both indexes are made in the compiled code. Handing a 60 by 400 array over: 34 to 20 microseconds; the MLX program's data preparation, which fills half a million rows: 5.8x to 8.1x faster than plain Python. 342 of 342 test cases the same as Python.
- **2026-12-15** Floats live in float registers. Until now every value was kept in an integer register, and each float operation moved its operands to float registers and the result back. The register allocator has a second pool (d8 to d15 across calls, d16 to d23 otherwise) for values that are floats, and floats are loaded from and stored to lists directly. Float n-body: 12.0x to 20.5x faster than CPython; a sum over a million floats: 3.4 ms to 1.0 ms; the 13 benchmarks: 8.3x to 8.6x; the PyTorch program's data loop: 4.0x to 17.0x faster than plain Python. Every suite passes, CPython's own tests included (75 of 75 modules, 5,528 tests).
- **2026-12-15** Measured again after the three changes above. Django routes that compute: 23x faster boosted (19x before); FastAPI, whose route is float arithmetic over lists: 19.3x (8.4x before). The Q-learning program on a run of 60,000 episodes: its Python part 34.9x, the whole program 18.5x, end to end. `matrix.py` times a program three times and takes the middle one: a single run of a program that imports a framework varies by a quarter.
- **2026-12-15** Methods are compiled in boosted runs (`party/methods.py`): one that loops, when it is first called on an object. What it uses of the object (ints, floats, bools, strings, lists of those, lists of lists, NumPy arrays) is taken out, the compiled method works on that, and what changed is put back when the call has ended well; the methods it calls on the object are compiled with it. An attribute given a NumPy number holds one afterwards, as in Python. 49 of 49 test calls the same as Python. `demos/projects/class_models/`: a k-means clustering, a particle swarm and a Q-learning agent written as classes, 21.1x faster in their methods and 12.2x end to end. A function or method that Python keeps answering is left alone for a thousand calls at a time, so that a small one called a million times does not pay for being looked at; and the functions of a compiled part are written in the same order on every run, so that it is not compiled again.
- **2026-12-15** A transformer in plain Python (`demos/transformer/gpt.py`: a small GPT, its gradients by hand, Adam; nothing imported that computes) as the measure of how Party runs numeric loops, and the compiler work it asked for. (1) A function may take up to 64 parameters (8 before): the ninth onward go on the stack, as the system's calling convention has it, also across the boundary to Python (boosted functions, the accelerator, methods of objects with many attributes). (2) When registers run out, the value that goes to the stack is the one used least for the time it would hold a register, a use in a loop counting eight times one outside; before, it was the one that lived longest, which is what a loop reads on every turn. (3) A list index is checked with one comparison in the usual case. (4) In a loop that calls nothing, a list's length, its items' address and any variable of the module are read once in front, and so is the check for None. (5) A loop `for i in range(...)` with no loop inside it and no calls but to `math` and a few built-ins has every `xs[base + i]` proven in range by one test in front of it; then each such item is read or written by one instruction, and if the test fails the loop runs as written, with its checks. A loop that only puts zero into a run of numbers is one call to `bzero`. (6) `math.sqrt` and `math.exp` skip their error checks when the result is an ordinary number. The transformer, on the sentences in its file: same output as CPython, training 73x faster, writing 57x. On Tiny Shakespeare (600 steps): CPython 402 s, Party 5.5 s. Benchmarks: geometric mean 9.2x (8.6x before), n-body 33.0x (20.2x), matrix 28.4x (17.7x). A bug found on the way: a method of an object with an attribute named `i`, `f`, `b` or `s` was left to CPython, because those were the names of the lists its numbers travel in.
- **2026-12-15** `party --fast` (`party/kernels.py`): a nest of two or three `for v in range(n)` loops over flat lists of floats that computes a product of two matrices (any loop order, either matrix stored either way round, indexes through names such as `wj = w + j * n_in`, a sum kept in a name or added in place) gets one call to Accelerate's `cblas_dgemm` in front of it, behind a test that the call is the same computation: every index inside its list, no list None, nothing written that is also read. If the test fails the loops run as written; after the call the loop variables are left as the loops would leave them. Sums are taken in another order, so results agree with Python's to rounding and not to the last bit: that is why it is asked for and not the default. The transformer has nine such products. On Tiny Shakespeare its training takes 0.99 s (5.5 s as written, 402 s on CPython; the same model in PyTorch 2.15: 1.12 s), and every loss it prints, to four decimals, is the one Python prints. Tests: `tests/fast/run.py`, 12 nests taken, the programs print what Python prints built both ways.
- **2026-12-15** No modes. What `--fast` asked for is what `party` does: the fastest code it knows for what the program computes (the name for that kind of work here: God-level tuning). `--exact` is the way out, for floats that must be Python's to the last bit; inside Python (boosted runs, the accelerator) `PARTY_EXACT=1` says the same. Everything else is byte for byte as before: only a product of two matrices of floats can differ, in its last digits. `--fast` is still accepted and does nothing. The README no longer speaks of hybrid binaries: `party app.py` makes the fastest binary it can of any Python program.
- **2026-12-15** `[x] * n` fills the new list with the system's own routines (`bzero`, `memset_pattern8`) and no longer puts the items in one at a time: 3,456 floats in 1.75 µs (11 µs before). The sieve benchmark, which starts with such a list: 9.2x (5.8x). Benchmarks: geometric mean 9.5x.
- **2026-12-15** `party.torch` (`party/torch/`): the part of PyTorch's interface that a transformer needs, on Party's own engine. The engine (`_core.py`: tensors as flat lists of floats, sixteen operations, their gradients on a tape, Adam) is Python that Party compiles through `party.accel` when the package is imported; its matrix products are the nests that go to Accelerate. The interface (tensors, `nn.Module` and seven modules, `functional`, `optim`) is plain Python over handles, so a call costs about a quarter of a microsecond and no numbers are copied. `demos/transformer/torch_gpt.py`, written for PyTorch, runs with its three import lines changed: on its small model, training takes 0.30 s against PyTorch's 0.36 s and writing 0.090 s against 0.096 s; on the Shakespeare model PyTorch is ahead, 1.13 s against 1.73 s. With the same weights the loss, every gradient and four steps of Adam agree with PyTorch's to ten decimals (`tests/torch/run.py`, 25 checks). Floats are 64-bit throughout; what is not there raises NotImplementedError that names it.
- **2026-12-15** Cups: a Party package is called a cup. `party.numpy`, the NumPy cup (`party/numpy/`): arrays as windows on shared buffers (slices, transposes and reshapes are views that write through), broadcasting, 55 item-by-item operations, reductions along axes, indexing by slices, masks and lists of whole numbers, sorting, matrix products on Accelerate, `linalg.solve inv det`, random numbers; about 190 of NumPy's functions in all. What it does not have is handed to NumPy when NumPy is installed, and `fallbacks` lists what went that way. 390 of 390 expressions give what NumPy gives (`tests/numpy/run.py`). It is correct and not yet fast: 3 to 14 times slower than NumPy 2.5 on what was measured (an operation on a small array 1.4 to 12 µs against 0.2 to 1 µs; 100,000 numbers 1.4 to 14 times slower). Numbers are 64-bit floats inside whatever the dtype. `math` gained `sinh cosh tanh asinh acosh atanh expm1 log1p exp2 cbrt hypot erf erfc`.
- **2026-12-15** System modules: a module whose first line is `# party: system` is typed Party Python that may also use what until now only the runtime (`party/rt.py`) could: memory by address (`__load64 __store64 __loadf __storef` and the 32- and 8-bit ones), calls to C (`__c`, and `__call` for any mix of whole-number and float arguments), and new: `__cstr("text")` (a C string), `__fn("name")` (the address at which C can call one of the module's functions), `__extern("symbol")` (the address of something another library defines) and `__call1` (a call through an address). Its whole-number constants are put in the code as numbers. Functions of such a module that Python calls turn a Party exception into a Python one. A file `<module>.s` beside it is assembled into the same library: loops written by hand. `party.accel` links Accelerate and CPython's own functions when they are named. With this a CPython extension type is written in Python and compiled by Party, with no C.
- **2026-12-15** `party.numpy` is faster than NumPy on everything measured. The array is now a CPython type of its own (`party/numpy/_front.py`, a system module) over loops in hand-written NEON assembly (`party/numpy/_front.s`): `a + b` no longer passes through Python at all. Measured against NumPy 2.5.5 (`tests/numpy/measure.py`; nine operations on 16, 1,000 and 100,000 numbers): 27 of 27 faster, 1.1x to 34x; the same table this morning read 3 to 14 times slower. Small arrays: 60 to 100 ns an operation (NumPy 170 to 260). `sum` adds in NumPy's pairwise order, two independent blocks at a time, so it is NumPy's answer to the last bit and 1.8x to 3.3x faster. A temporary in an expression is written over (CPython 3.14's test for it). Masks are packed without branches. Sorting detects runs, merges up to 288 numbers and sorts more by their bytes (shuffled input: 1.2x to 3.2x faster, level with NumPy around 200 to 320 numbers). From 32,768 numbers on a loop is shared among up to four fast cores by a small thread pool written in assembly; helpers sleep when idle and are never waited for. One core is at the memory system's limit at 100,000 numbers, as NumPy is, so this is what makes `a + b` there 4.3x. `m @ m.T` makes the same Accelerate call NumPy makes and is 1.1x. `tests/numpy/native.py`: 5,376 of 5,376 results the same as NumPy's to the last bit. What is not on the fast path yet (broadcasting, other dtypes, strided arrays, the other functions) goes through the engine as before, at 1 to 15 µs a call. Every suite passes on the compiler changes: tests 74 of 74, accelerator 456 of 456, arrays 342 of 342, methods 51 of 51, CPython's own 75 of 75 modules.
- **2026-12-15** A system module may have more than one file of assembly: `<module>.s` and every `<module>.<part>.s` beside it are added to the library (`party/accel.py`).
- **2026-12-15** `party.numpy` has real dtypes. Arrays of `bool`, the eight whole-number types, `float16 float32 float64` and `complex64 complex128` are stored at their size and worked on as NumPy works on them (an `int8` wraps, a `float32` sum is a float32 sum); results are scalars of the 14 scalar types where NumPy gives scalars (`float64` is a Python float too), all made by `party/numpy/_front.py`. One loop for each operation on each kind of number is in `party/numpy/_front.types.s` (about 700, from macros), each taking its operands with a step so that broadcasting and windows need no copies; type promotion is NumPy's table. Sums, products and their kind are native for every dtype and add in NumPy's order. Indexing by whole-number arrays and masks moves bytes and is exact for every dtype. `exp log sin cos` of float64 are the math library's, as NumPy's are (they were Accelerate's, and agreed only to rounding), still shared among the cores. `party/numpy/_lib.py` adds 229 of NumPy's functions written on the core: 422 of NumPy's 496 names are there (161 before). `tests/numpy/dtypes.py`: 17,004 cases, 16,801 identical, 12 to rounding, none different, 191 answered by NumPy (a few functions of complex numbers). `tests/numpy/lib.py`: 31,409 of 31,592. Still 27 of 27 measured operations faster than NumPy (1.1x to 34x).
- **2026-12-15** `party.numpy.random` draws NumPy's numbers (`party/numpy/_rng.py`): `SeedSequence`, the bit generators `PCG64 MT19937 PCG64DXSM Philox SFC64`, `Generator` with 30 methods and the older `RandomState` and `seed rand randn randint`, each bit for bit what NumPy 2.5 gives from the same seed on Apple silicon, the generator's state included (`tests/numpy/rng.py`: 81,472 of 81,472). The ziggurat tables are computed when first used, not copied. It is plain Python for now: about a microsecond a number.
- **2026-12-15** `party.torch` is new from the ground up and gives PyTorch's answers. The old engine (64-bit floats in flat lists, sixteen operations, its own random numbers) is gone; tensors now hold arrays of `party.numpy`, with all the dtypes, and from the same seed the weights, losses and results are PyTorch's, most of them bit for bit: sums are added in PyTorch's order, steps fused where its build fuses them, `exp`, `log` and the rest follow SLEEF to the last bit. Gradients can be differentiated again. All of `torch.nn`'s usual layers, 16 optimizers, the schedules and the data loaders are there. The tensor, the places in the graph and the loops networks are made of are native. The transformer demo trains in 0.18 s where PyTorch takes 0.37 s, and writes the same text.
- **2026-12-15** A hang in the native thread pool is fixed: a helper thread that woke late could take a piece of the next job with the last job's count. 12 million jobs ran with no piece lost (`tests/numpy/pool.c`).
- **2026-12-15** System modules: `__job("name")` gives the address of a function for a helper thread, which has no Python state; functions of system modules no longer check the stack limit, which such a thread does not have.
- **2026-12-15** `party.torch` is ahead of PyTorch on every row of its table: training a transformer 1.3 to 2.3 times as fast, a network on pictures 3.7 and 7.1 times, an LSTM 3.9 times. New: the walk back through the graph, the usual cases of 84 operations, the random numbers, and convolutions, pooling, batch norm and recurrent layers are native; big loops of both cups are shared among all fast cores; `torch.linalg`, `fft` and `special`; hooks; changes in place to views. Fixed: gradients of complex functions lacked a conjugate, and second derivatives counted a weight used twice wrongly.
- **2026-12-15** `party.numpy` has `linalg` (32 functions over Accelerate's LAPACK) and `fft` (18, the plans and passes of its own) to the last bit.
- **2026-12-15** System modules: defining a function twice is an error, and the message about functions that could not be exported says why for each.
- **2026-12-16** `bench/cups/`: fifteen whole programs run on NumPy and PyTorch and on the cups. It showed at once what single operations had not: the first random number cost 0.14 s (tables worked out each time; now a file).
- **2026-12-16** `party.numpy` passes 96% of the NumPy tests in the chosen files, from 28%: arrays of objects, text, dates and records, types derived from arrays, floating-point warnings and `errstate`, `ma`, `polynomial`, `testing`, `char`, `strings`.
- **2026-12-16** `party.numpy`: an index with a single true or false in it (`a[True, 0]`, `a[np.False_] = x`) means what it means in NumPy. Before, `a[False] = x` wrote to the first row, and a value that does not fit an empty place was taken without an error. 9,696 cases (`tests/numpy/truths.py`), none different. `abs()` of complex numbers no longer warns of an invalid value.
- **2026-12-16** `THIRD-PARTY-NOTICES.md`: whose published coefficients the cups use, and the licenses.
- **2026-12-16** `party.torch`: a linear layer or `@` on a turned (transposed) tensor, small batched products and `norm()` round as PyTorch's do; every LSTM with `batch_first=True` was off in the last digit because of the first. An LSTM and a GPT now train to the same numbers and the same text (`tests/torch/linear.py`, 864 cases, all identical). Big float32 products are cut among the cores by another rule: of 15 sizes tried none takes more than 5% longer than PyTorch, and most take less.
- **2026-12-16** `demos/notebooks/`: three notebooks that race PyTorch and NumPy programs against the cups.
- **2026-12-16** `party/cups.py`: `stand_in("torch", "numpy")`, or `python -m party.cups program.py`, puts the cups in the place of the libraries for a whole program and the packages it uses. Hugging Face's `transformers` 5.27 imports, loads GPT-2 and generates on `party.torch`, unchanged and without PyTorch, with PyTorch's text. For that: the `meta` device, default devices, `untyped_storage`, `torch.__version__` as a version that compares by number, `finfo`/`iinfo` to the digit, gradient modes as decorators and on generators, and the modules packages import from (`party/torch/_shell.py`). Tests: `tests/torch/packages.py`, 5,217 cases, none different.
- **2026-12-16** `party.torch`: `addmm` starts from the table it adds to (one rounding less, as PyTorch), gradients of values that were stretched are summed in one go. A few rows times a big table (2 to 32 texts at once in GPT-2) are shared among the cores by columns, where the bits stay the same: 15 to 33 in a hundred less time per step.
- **2026-12-16** `demos/party-transformer/`: GPT-2 with OpenAI's weights as a page of PyTorch; `demos/notebooks/transformers.ipynb` races it and Hugging Face's on PyTorch and the cup: the same texts, 1.1 to 1.6 times as fast.
- **2026-12-16** `party.numpy.random` is complete: every distribution and method of `Generator` and `RandomState`, native loops for the slow ones (`party/numpy/_draws.py`, `_draws.s`), `jumped` (`_rngjump.py`). 235,056 cases, all identical.
- **2026-12-16** `party.yaml`, the YAML cup (`party/yaml/`): PyYAML's interface. A native reader goes from the characters to the objects and a native writer back (`_native.py`); what they are not sure of, changed classes and errors go through Python classes with PyYAML's names and methods. A 100 KB file loads in 0.28 ms (PyYAML 71 ms, libyaml 8.3 ms) and dumps in 0.50 ms (39 and 7.8). `tests/yaml/same.py`: 1,493,410 random cases, none different, errors and places included. 
- **2026-12-16** `party.yaml` writes objects of ordinary classes and trees of nodes natively: 500 objects in 0.16 ms (12.5 before; PyYAML 13.4, libyaml 3.5), `serialize` 34 times as fast as PyYAML and 4.2 times as fast as libyaml. What is left behind libyaml: `parse`, `scan` and `emit` as steps by themselves.
