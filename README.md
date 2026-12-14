# PArty

**P**ython → **AR**M. PArty compiles Python straight to ARM64 assembly for
macOS. There is no interpreter in the output: the generated `.s` file talks to
the kernel directly, and even its runtime library is Python compiled by PArty.
The one exception is floats, whose text conversion and `math` functions use
the system's C library.

## Install

PArty needs an Apple silicon Mac, Python 3.9 or newer, and Apple's command line
tools (`xcode-select --install`), whose `cc` assembles and links the output.

```
pip install .        # from this directory; pipx install . works too
```

That gives you the `party` command:

```
party examples/inventory.py          # build ./inventory
party examples/inventory.py --run    # build and run
party examples/inventory.py -S       # write inventory.s    (-o - prints it)
party examples/inventory.py --ir     # print the intermediate representation
```

Without installing, `python3 -m party ...` from this directory does the same.

### Programs PArty cannot compile: `--hybrid`

```
party --hybrid app.py
```

With `--hybrid`, a program that is inside the subset below is compiled to
assembly as usual. One that is not (it imports Django, uses floats, generators,
decorators ...) still becomes a binary: it carries the program's source and
runs it on CPython, which it links instead of compiling. `party` says which of
the two happened.

- Everything CPython runs, such a binary runs: `examples/web/` has a Django
  project (models, ORM, templates, routing) and a FastAPI app (pydantic
  validation) that work this way, both through their test clients and serving
  HTTP.
- `examples/service/` is a complete service built this way: a FastAPI app with
  a SQLite database, whose compute-heavy functions (`analytics.py`) are
  compiled by PArty and called through `party.accel` (see the last section).
  From a virtual environment with `fastapi`, `uvicorn`, `httpx` and `party`
  installed: `party --hybrid examples/service/service.py -o shop`, then
  `./shop` for a walk-through of every endpoint or `./shop serve` to serve on
  port 8770. `python examples/service/measure.py` times every endpoint over
  HTTP, as plain Python and as the binary: the endpoints that only talk to
  the database answer in 0.3 to 0.5 ms either way, and the report endpoint
  takes 309 ms with its analytics in Python and 21 ms compiled.
- The program's own functions that only compute are compiled into the binary
  automatically, and `party` lists them. A function qualifies if it uses only
  its parameters, local variables, built-ins like `len` and `range`, `math`,
  module constants and other qualifying functions; does no I/O; has no `try`
  or `with`; and only reads the lists it is given. At run time the compiled
  version is used when the arguments have exactly the types it was compiled
  for (unannotated parameters: `int`). In every other case, and whenever the
  compiled version raises anything (an integer beyond 64 bits, for example),
  the Python function runs, so results do not change. Only functions in the
  main file are looked at, and only those with a loop or recursion are worth
  the switch; `--no-auto` turns this off. Everything else in the binary runs
  at the speed of `python app.py`.
- It is tied to the Python that ran `party`: it uses that interpreter's shared
  library, its standard library and its installed packages (run `party` from a
  virtual environment to use that environment). It is not a self-contained
  file you can copy to another machine.
- Only the main file is inside the binary. Other files of the project are
  imported from disk, as usual.
- Tools that restart the program by running `sys.executable`, such as Django's
  auto-reloader, start the real Python instead of the binary; use `runserver
  --noreload`.

## What compiles

- **Values:** `int`, `float`, `bool`, `str`, `list`, `dict`, `tuple`, `None`,
  instances of classes
- **Floats:** `+ - * / // % **`, comparisons, `float() int() round() abs() min()
  max() sum()`, printing with the same digits as CPython, `f"{x:.2f}"`
- **Operators:** arithmetic and bit operators, comparisons (chained too),
  `and` / `or` / `not`, `in`, `is`, conditional expressions
- **Strings:** `+`, `*`, indexing, slicing, comparison, iteration, f-strings with
  width / alignment / fill, and the methods `upper lower strip lstrip rstrip
  split join startswith endswith find count replace isdigit isalpha isalnum
  isspace`
- **Lists:** literals, indexing, slicing, `+`, `*`, `==`, `<`, and `append pop
  insert remove index count reverse sort extend clear copy`
- **Dicts:** literals, `d[k]`, `in`, `del`, `get pop keys values items clear`;
  keys are ints, bools, strings or tuples of those; insertion order is kept
- **Tuples:** literals, constant indexing, unpacking, comparison, as dict keys,
  as return values
- **Comprehensions:** list and dict comprehensions, generator expressions as
  arguments
- **Statements:** assignment in all its forms, `if`, `while`, `for` (over
  `range`, `enumerate`, lists, strings, dicts, files), `break`, `continue`,
  `del`, `assert`, `global`, `with`
- **Files:** `open()` for text files (`r w a x`), `read readline readlines
  write writelines close`, iterating over lines, `with open(...) as f`,
  `print(..., file=f)`
- **Functions:** functions with up to 8 parameters, default values, keyword
  arguments, recursion; `lambda`, defs inside functions, and functions passed
  to and returned from other functions; `sorted` / `sort` / `min` / `max` with
  `key=`, `map`, `filter`
- **Classes:** fields, methods, `__init__`, single inheritance, `super()`,
  overriding, `isinstance`, and `__str__ __repr__ __eq__ __lt__ __add__ __len__
  __getitem__ __contains__` and friends
- **Exceptions:** `raise`, `try` / `except` / `else` / `finally`, the built-in
  exception classes, and your own
- **Imports:** `import m`, `import m as x`, `from m import a, b as c`, dotted
  names, for your own `.py` files next to the program and for the library
  modules below
- **Built-ins:** `print len str repr int float bool round ord chr abs min max
  sum sorted reversed list dict zip any all isinstance input open iter`

No annotations are needed. Types are inferred, and a function is compiled once
for each combination of argument types it is called with, so `def first(xs):
return xs[0]` works for lists and strings alike.

### What is fixed at compile time

Every variable, list and dict has one type. `x = 1` followed by `x = "one"`,
or `[1, "two"]`, is a compile error. That includes int and float: a total that
will hold fractions has to start as `0.0`, not `0`, and `[1, 2.5]` has to be
`[1.0, 2.5]`. Instances of different classes can share
a variable or a list if the classes have a common base class; only what that
base class has can then be used on them.

A function is a value whose type says which function it is. Passing functions
around and returning them works, and costs nothing at run time: a call through
a variable is compiled as a direct call. But a variable, a field or a list can
only ever hold one particular function, so a table of different callbacks is a
compile error. A `lambda` or nested `def` gets the values of the outer
variables it uses when it is made; using one that changes afterwards is a
compile error, except in `sorted`, `min`, `max`, `map` and `filter`, which use
the function at once.

Not there yet: big integers, values whose type changes at run time,
generators, decorators, `nonlocal`, binary files, sets, slices with a step, class
attributes, properties, multiple inheritance, packages with relative imports. Anything outside the
subset is a compile error, never a silently different result.

### Standard library

PArty does not compile CPython's standard library; it has its own versions of
modules, written in the Python that PArty compiles, in `party/lib/`. So far:

| Module | What is there |
|---|---|
| `bisect` | `bisect bisect_left bisect_right insort insort_left insort_right` |
| `heapq` | `heappush heappop heapify heapreplace heappushpop nsmallest nlargest` |
| `keyword` | `kwlist softkwlist iskeyword issoftkeyword` |
| `math` | `pi e tau inf nan sqrt exp log log2 log10 pow sin cos tan asin acos atan atan2 floor ceil trunc fabs fmod copysign degrees radians isnan isinf isfinite gcd lcm factorial isqrt comb perm` |
| `random` | `seed random uniform randint randrange choice shuffle getrandbits`, the same generator as CPython: a seeded program draws the same numbers |
| `string` | the constants (`digits`, `ascii_letters`, `punctuation` ...) |
| `sys` | `argv exit maxsize platform stdout.write stderr.write` |
| `os` | `environ getenv getcwd getpid listdir mkdir rmdir remove unlink rename sep name linesep` |
| `os.path` | `join split basename dirname splitext exists isfile isdir getsize isabs` |
| `time` | `time perf_counter monotonic sleep time_ns perf_counter_ns monotonic_ns` |

Importing anything else is a compile error that says so.
[docs/conversion.md](docs/conversion.md) tracks what has been converted and
what is next. `python3 tests/conformance.py` reports how far PArty is from all of Python: which kinds
of syntax it handles, how many library modules it has, and how many of
CPython's own library files compile unchanged.

### Where it differs from Python

- Integers are 64-bit. A result that does not fit raises `OverflowError`
  instead of growing into a big integer.
- Floats are converted to and from text, and the functions of `math` are
  computed, by the system's C library, the one CPython itself relies on. That
  is what makes the digits identical; it is also the one place where a
  compiled program calls into C.
- `sum()` of an empty list of floats is `0.0`, where Python gives the int `0`.
  `int ** int` with a negative exponent that is not a literal raises
  `ValueError` (write `2.0 ** n`). A negative float to a fractional power
  raises `ValueError`; Python gives a complex number. Comparing an int beyond
  2**53 with a float converts the int first.
- An uncaught exception prints one line (`ValueError: message (file, line N)`)
  instead of a traceback. Errors raised inside the runtime have no line number.
- When an exception leaves a function, what that function's variables held is
  not freed. Objects that refer to each other in a cycle are never freed.
- `print(obj)` for a class without `__str__` prints `<Name object>`.
- `d.items()`, `zip(...)`, `reversed(...)`, `map(...)`, `filter(...)` and
  generator expressions build lists right away. A file is read in full at the first read. `__iter__` may
  return a list, and `iter(x)` returns `x`.
- A context manager's `__exit__` gets the exception itself as its first
  argument too, where Python passes the exception's class.
- `upper()` and `lower()` know ASCII, Latin-1, Greek and Cyrillic only.
- Recursion can go deeper than Python's limit of 1000 calls before it raises
  `RecursionError`: a compiled program stops at 7 MB of stack, compiled
  functions called from Python at 1 MB.
- `sys.exit()` ends the program at once; it cannot be caught and `finally`
  blocks do not run. `sys.argv[0]` is the path of the binary.
- A name brought in with `from m import x` stays tied to `m.x`: it follows
  later changes of `m.x`.

## How it works

```
source.py
  → parse            Python's own ast module
  → lower            party/lower*.py    syntax tree → typed IR, inferring types
  → optimise         party/ir.py        small cleanups on the IR
  → allocate         party/regalloc.py  liveness analysis + linear scan
  → emit             party/arm64.py     IR → assembly text
  → cc               assemble and link
```

- **IR.** Three-address code over virtual registers, described at the top of
  `party/ir.py`. `--ir` prints it.
- **Types.** `party/typesys.py`. Inference is by unification, done while
  lowering. Each function body is lowered twice: a dry pass that only finds the
  types of its variables, then the real one.
- **Demand-driven.** A function is lowered when its first call is reached, with
  the argument types found there. Code that is never called is never compiled.
- **Values.** Ints, bools and floats are raw 64-bit words in registers (a
  float moves to a floating-point register only for the instruction that
  computes with it). Everything else
  is a pointer to a heap object with a reference count; `None` is a null
  pointer, string literals are immortal objects in read-only data.
- **Memory.** Reference counting, with the counting code generated by the
  compiler: reading a local borrows it, everything else owns what it holds.
  `--leak-check` makes a program fail at exit if anything was not freed.
- **Classes.** An instance is a record whose first slot points at its class
  record. A method defined in more than one class of a hierarchy is called
  through that record, so the object decides; other methods are direct calls.
- **Exceptions.** `try` saves the stack state in a handler record; raising
  restores it and jumps. Calls cost nothing extra. Functions that contain `try`
  keep their values in memory, since registers do not survive the jump.
- **Modules.** Each imported file is compiled into the same binary. Its
  top-level code becomes an init function that runs once, at the first import
  statement that executes.
- **Runtime.** `party/rt.py` holds the allocator, strings, lists, dicts,
  printing and exception machinery. It is written in PArty's own Python subset,
  plus a few intrinsics for raw memory and system calls, and is compiled into
  each program by the same pipeline. Only the functions a program uses are
  included.

## Tests

```
python3 tests/run.py
```

- `examples/` and `tests/programs/` run under CPython and under PArty; output and
  exit code must match, and the PArty build must not leak memory (programs that
  use `try` are exempt from the leak check, see above).
- `tests/party_only/` covers the deliberate differences listed above.
- `tests/hybrid/` holds programs outside the subset; built with `--hybrid`
  they must behave exactly as under CPython.
- `tests/errors/` holds programs that must be rejected at compile time.

## Performance tests

```
python3 bench/run.py              # all benchmarks
python3 bench/run.py fib dicts    # only these
```

Each program in `bench/` runs under CPython and as a PArty binary. The runner
reports the best of several runs, peak memory, and whether both printed the
same output.

## Calling compiled code from Python

PArty can also compile a file into a shared library, so that an ordinary
Python program (a Django view, a FastAPI endpoint, a script) runs on CPython
and hands only its compute-heavy functions to compiled code:

```python
from party import accel

fast = accel.load("hot.py")       # compiled on first use, cached in __pycache__
fast.count_primes(300000)         # runs the compiled function
```

`party --shared hot.py` writes the same library as `hot.dylib`;
`accel.load_library("hot.dylib")` loads it.

- **What is callable.** Every top-level function of the file whose name does
  not start with `_`, if its parameters and result are `int`, `bool`, `float`,
  `str`, or a list of one of those (or it returns nothing). A parameter
  without an annotation is an `int`; anything else needs one (`s: str`). A
  function that does not fit is still compiled and usable from the others;
  calling it from Python raises an `AttributeError` that says why.
- **Floats** cross too: `float` and `list[float]` parameters and results.
- **Values are copied** at the boundary. A list passed in is not changed by
  the compiled code; a list handed back is a new Python list.
- **Exceptions** that leave the compiled code arrive as Python exceptions of
  the same name (`ValueError`, `KeyError`, `ZeroDivisionError` ...). An
  exception class defined in the file becomes a Python class of that name,
  derived from its nearest built-in base class (`RuntimeError` if it has
  none), and is available as an attribute: `except fast.Invalid:`.
- **The file's top-level code** runs once, when the library is loaded, and its
  module-level variables live on between calls.
- **Threads.** Only one thread is inside a compiled module at a time.

Limits: integers are still 64-bit (`OverflowError` beyond that, also for
arguments). Recursion deeper than 1 MB of stack raises `RecursionError`. When a call ends with an exception, the arguments passed to it are
not freed. `sys.exit()` is refused in a shared build, `os.environ` is empty and
`sys.argv` is an empty list there. A call costs about a third of a microsecond
more than a Python call, and strings and lists are converted on the way in and
out, so this pays off for functions that do real work per call.

`python3 tests/accel/run.py` calls every test function twice, compiled and in
CPython, and compares the results.
