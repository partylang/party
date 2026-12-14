# Language

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

PArty compiles a subset of Python. No annotations are needed.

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
- **Comprehensions:** list and dict comprehensions, generator expressions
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
- **Generators:** functions with `yield` and `yield from`, generator
  expressions kept in variables, passed around and returned; `for`, `next()`
  with or without a default, `in`, unpacking, and `list sum min max sorted any
  all enumerate zip join` over them; `send()`, `throw()`, `close()`;
  `return value` and `x = yield from g`, which also hands `send()` and
  `throw()` on to `g`; `try` / `finally` and `with` around a `yield`;
  generators that never end, that call themselves, and that are nested
  functions or methods (`__iter__` included)
- **Classes:** fields, methods, `__init__`, single inheritance, `super()`,
  overriding, `isinstance`, and `__str__ __repr__ __eq__ __lt__ __add__ __len__
  __getitem__ __contains__` and friends
- **Exceptions:** `raise`, `try` / `except` / `else` / `finally`, the built-in
  exception classes, and your own
- **Imports:** `import m`, `import m as x`, `from m import a, b as c`, dotted
  names, for your own `.py` files next to the program and for the library
  modules below
- **Built-ins:** `print len str repr int float bool round ord chr abs min max
  sum sorted reversed list dict zip any all isinstance input open iter next`

No annotations are needed. Types are inferred, and a function is compiled once
for each combination of argument types it is called with, so `def first(xs):
return xs[0]` works for lists and strings alike.

## What is fixed at compile time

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

A generator gives values of one type, and what `send()` passes into it and
what it returns have one type each. Generators made by different functions can
share a variable or a list if those types agree. A `yield` or `yield from` has
to be a statement of its own (`yield x`, `x = yield y`, `x += yield y`,
`x = yield from g`), not part of a larger expression. If the compiler cannot
tell what will be sent at the place where the generator uses it, say so:
`line: str = yield`. A generator expression is like a lambda: the
first sequence it walks is evaluated where it is written, and the other
variables of the surrounding function that it uses are copied then, so using
one that changes afterwards is a compile error. (Written directly as the
argument of `sum`, `list`, `sorted`, `min`, `max`, `any`, `all` or `join` it
has no such limit: there it is run at once.)

Not there yet: big integers, values whose type changes at run time,
decorators, `nonlocal`, binary files, sets, slices with a step, class
attributes, properties, multiple inheritance, packages with relative imports. Anything outside the
subset is a compile error, never a silently different result.

See also [Differences from Python](differences.md) and the
[conversion status](conversion.md), which lists what is still missing in the
order it blocks real code.
