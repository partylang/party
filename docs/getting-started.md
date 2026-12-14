# Getting started

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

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

## A first program

```python
# fib.py
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


print(fib(36))
```

```
$ party fib.py
$ ./fib
14930352
```

`./fib` is an ordinary executable. It needs no Python at run time.

## The command line

| Command | What it does |
|---|---|
| `party app.py` | Compile to a binary named `app` in the current directory |
| `party app.py -o name` | ... named `name` |
| `party app.py --run` | Compile and run, without leaving a binary behind |
| `party app.py -S` | Write the assembly to `app.s` (`-o -` prints it) |
| `party app.py --ir` | Print the intermediate representation |
| `party --hybrid app.py` | If the program is outside what PArty compiles, build a binary that runs it on CPython; see [Hybrid binaries](hybrid.md) |
| `party --shared hot.py` | Build a library of compiled functions for `party.accel`; see [Accelerator](accelerator.md) |
| `party app.py --leak-check` | Make the program fail at exit if it did not free its memory |

A program that uses something PArty does not compile is rejected with the
file, the line and the reason. Nothing is ever compiled to something that
quietly behaves differently; the known exceptions are listed in
[Differences from Python](differences.md).

## Next

- What you can write: [Language](language.md) and [Standard library](standard-library.md).
- Programs that need all of Python: [Hybrid binaries](hybrid.md).
- Speeding up part of an existing Python program: [Accelerator](accelerator.md).
