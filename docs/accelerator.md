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
  `str`, or a `list[...]`, `dict[..., ...]` or `tuple[..., ...]` of those,
  nested to any depth: `list[list[float]]`, `dict[str, list[int]]`,
  `list[tuple[str, int]]`, `dict[tuple[int, int], str]` (or it returns
  nothing). Dict keys are `int`, `bool`, `str` or tuples of those. A parameter
  without an annotation is an `int`; anything else needs one (`s: str`). A
  function that does not fit (it takes an instance of a class, say) is still
  compiled and usable from the others; calling it from Python raises an
  `AttributeError` that says why.
- **Arguments are checked.** A value of the wrong type raises `TypeError`, an
  int beyond 64 bits `OverflowError`, with a message that names the
  parameter: `the keys of prices must hold only str, not int`. An `int` is
  accepted where a `float` is expected and a tuple where a list is, but not
  `None` for anything, and not a list for a tuple.
- **Results** can be `None` wherever the compiled code has it: a function that
  returns a list or `None`, a list of strings with `None` among them.
- **Values are copied** at the boundary, however deeply nested. A list or dict
  passed in is not changed by the compiled code; what is handed back is a new
  Python object.
- **Conversion is done in bulk**, not item by item: a list of numbers is one
  block of memory, a list of strings one long string, a list of tuples one
  list per field, a dict a list of keys and a list of values. 200,000 floats
  go in and come back out in about 4 ms, 200,000 short strings in about 11 ms.
- **Exceptions** that leave the compiled code arrive as Python exceptions of
  the same name (`ValueError`, `KeyError`, `ZeroDivisionError` ...). An
  exception class defined in the file becomes a Python class of that name,
  derived from its nearest built-in base class (`RuntimeError` if it has
  none), and is available as an attribute: `except fast.Invalid:`.
- **The file's top-level code** runs once, when the library is loaded, and its
  module-level variables live on between calls.
- **Threads.** Only one thread is inside a compiled module at a time; a second
  call waits for the first. By default the other threads of the program wait
  as well, as they do for any Python code. `accel.load("hot.py", nogil=True)`
  lets them go on running Python code while a compiled function runs, which
  is what a web server wants around a call that takes milliseconds. A library
  is loaded one way or the other in a process, not both.

Limits: integers are still 64-bit (`OverflowError` beyond that, also for
arguments). Recursion deeper than 1 MB of stack raises `RecursionError`. When
a call ends with an exception, the arguments passed to it are freed, unless
the function assigns to the parameter (`xs = xs + [1]`); what the function
itself had built by then is not. `sys.exit()` is refused in a shared build,
`os.environ` is empty and `sys.argv` is an empty list there. A call costs
about half a microsecond more than a Python call, and strings and containers
are converted on the way in and out, so this pays off for functions that do
real work per call.

`python3 tests/accel/run.py` calls every test function twice, compiled and in
CPython, and compares the results.
