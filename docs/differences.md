# Differences from Python

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

A compiled program prints what CPython prints; the test suite checks that for
every example and test program. These are the places where it does not, or
cannot:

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
- Sorting floats with a `nan` among them gives another order than Python's:
  there is no one right order, and what comes out depends on which pairs a
  sort compares. Compiled code that Python calls into (the accelerator, a
  hybrid binary, a boosted run) raises `ValueError` for such a sort instead,
  which hands the call back to Python where there is a Python version to run.
  `sorted(xs, key=f)` with a `nan` among the keys is not caught.
- An uncaught exception prints one line (`ValueError: message (file, line N)`)
  instead of a traceback. Errors raised inside the runtime have no line number.
- When an exception leaves a function, what that function's variables held is
  not freed. Objects that refer to each other in a cycle are never freed
  (a generator stored in a field of the object whose method made it, say).
- A set keeps its items in the order they were added, and `pop()` takes the
  one added first. CPython orders a set by hash value, which for strings
  changes from run to run. Use `sorted(s)` where the order shows.
- `*args` is compiled once for every combination of argument types the
  function is called with, so `f(*t)` needs a tuple: its length must be known
  when compiling. `**kwargs` and decorators on methods are not supported.
  `functools.wraps` changes nothing (compiled functions have no `__name__`),
  and `functools.lru_cache` never drops an entry.
- In `match`, what the subject's type already decides is decided when
  compiling: a case that can never match is left out, and its patterns are not
  checked further. A `|` pattern cannot bind names, and `**rest` in a mapping
  pattern is not supported. A class used with different type arguments
  (`Box[int]` and `Box[str]`) still has one type per field.
- An `ExceptionGroup` has `message` and `exceptions`; `split()`, `subgroup()`
  and nested groups are not there. In `except*`, an exception raised inside a
  handler leaves the statement at once, where Python collects it with the
  ones not yet handled.
- A template string's `strings`, `interpolations` and `values` are lists, not
  tuples, and all the values interpolated by a program's template strings
  must have one type.
- A constant in a class body, a `@staticmethod` and a `@classmethod` are
  module-level things named after the class. In a class method `cls` is the
  class the method was written in, also when it is called on a subclass.
  `@property` has no setter. Other decorators on methods are not supported.
- A coroutine is compiled as a generator, and `asyncio` is Party's own small
  event loop: `run`, `sleep`, `gather` and `create_task`. There are no
  futures, queues, locks, timeouts, streams or threads. `await` inside
  `and` / `or`, a conditional expression, a comprehension or a lambda is
  refused (await into a variable first). The results that `gather` returns
  must have one type. An asynchronous generator may `yield` but not `await`.
- `print(obj)` for a class without `__str__` prints `<Name object>`.
- `d.items()`, `zip(...)`, `reversed(...)`, `map(...)` and `filter(...)`
  build lists right away, and so does a generator expression written directly
  as the argument of `sum`, `list`, `sorted`, `min`, `max`, `any`, `all` or
  `join` (so `any(f(x) for x in xs)` calls `f` for every `x`). Given a
  generator, `map` and `filter` use it up; `zip` stops at the shorter side
  first. A file is read in full at the first read. `__iter__` may return a
  list, and `iter(x)` returns `x`.
- Generators are real: they run on demand and can be endless. Where they
  differ from Python:
  - `close()`, and dropping the last reference to a generator, end it as if
    `return` stood at the `yield` where it waits: `finally` blocks and `with`
    exits run, but there is no `GeneratorExit` to catch, `__exit__` is told
    of no exception, and a `yield` reached on that way out is not carried
    out: the generator returns from there too (Python raises `RuntimeError`).
  - A generator that an exception has left is finished, as in Python, but
    what its variables held is not freed (the same limit as for functions,
    below). For the same reason a generator held only by a function that an
    exception leaves is never closed: its `finally` blocks do not run.
  - A generator that reads the value of its `yield` (`x = yield`) and is woken
    with `next()` gets `None` only if the values sent to it are strings,
    lists or other objects; if they are numbers, `next()` at that point
    raises `TypeError`, since an int variable cannot hold `None`.
  - The value a generator returns is there for `x = yield from g` only: the
    `StopIteration` that `next()` raises has no `value`.
  - Asking a generator for a value while it is running reports it as
    finished (`StopIteration`) where Python raises `ValueError`. A
    `StopIteration` that escapes from a generator's body stays one; Python
    turns it into `RuntimeError`.
  - A generator cannot be printed, compared or copied; `reversed()` of one
    makes a list first.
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
