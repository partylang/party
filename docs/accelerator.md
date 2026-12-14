# Accelerator

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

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
