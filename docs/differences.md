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
- An uncaught exception prints one line (`ValueError: message (file, line N)`)
  instead of a traceback. Errors raised inside the runtime have no line number.
- When an exception leaves a function, what that function's variables held is
  not freed. Objects that refer to each other in a cycle are never freed.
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
