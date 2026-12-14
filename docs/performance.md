# Performance

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

Every number here comes from a script in this repository. Run it and you get
your own.

## Compiled programs against CPython

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" alt="Bar chart: PArty binaries are 1.9 to 27.6 times faster than CPython on 13 benchmarks" width="100%">
</picture>

```
python3 bench/run.py
```

Each program in `bench/` runs under CPython and as a PArty binary. The runner
takes the best of 3 runs, measures peak memory, and checks that both
printed the same. Measured with CPython 3.15.2 on Apple silicon
(Darwin 25.6.0).

| Benchmark | What it stresses | CPython | PArty | Speedup | CPython memory | PArty memory |
|---|---|---|---|---|---|---|
| `collatz` | Integer arithmetic in a tight loop | 2.089 s | 0.076 s | **27.6×** | 13.7 MB | 1.5 MB |
| `shapes` | Method calls that are decided by the object: inheritance | 0.608 s | 0.026 s | **23.6×** | 13.9 MB | 1.6 MB |
| `fib` | Recursive calls | 0.752 s | 0.044 s | **17.0×** | 13.6 MB | 1.5 MB |
| `matrix` | Nested lists: matrix multiplication | 0.443 s | 0.031 s | **14.5×** | 18.3 MB | 14.6 MB |
| `nbody` | Float arithmetic: planets moving under gravity | 0.653 s | 0.056 s | **11.7×** | 14.2 MB | 1.5 MB |
| `exceptions` | Raising and catching exceptions | 0.443 s | 0.047 s | **9.4×** | 13.6 MB | 1.5 MB |
| `queens` | Backtracking search: recursion with lists | 1.872 s | 0.208 s | **9.0×** | 13.8 MB | 1.5 MB |
| `objects` | Creating objects, reading fields, calling methods | 0.943 s | 0.110 s | **8.6×** | 213.5 MB | 115.9 MB |
| `comprehensions` | List and dict comprehensions, sum, min, max, any | 0.536 s | 0.092 s | **5.8×** | 36.6 MB | 9.6 MB |
| `sieve` | Indexing and updating one large list | 1.089 s | 0.195 s | **5.6×** | 166.2 MB | 154.0 MB |
| `strings` | Building, splitting, joining and searching strings | 0.203 s | 0.079 s | **2.6×** | 70.1 MB | 116.4 MB |
| `dicts` | Dicts with string keys and with integer keys | 0.409 s | 0.166 s | **2.5×** | 267.0 MB | 71.2 MB |
| `sorting` | Sorting numbers, strings and tuples | 0.482 s | 0.255 s | **1.9×** | 114.9 MB | 80.2 MB |

Geometric mean over the 13 benchmarks: **8.0×**.

Reading the table:

- **Loops, calls, objects and floats are where PArty is strongest**: 9× to
  28×.
- **Sorting, dicts and strings gain least** (1.9× to 2.6×). Their time goes
  into PArty's runtime library, which is still simple; CPython's versions of
  the same things are tuned C.
- **Memory is far lower for small programs** (1.5 MB against about 14 MB)
  because there is no interpreter to load. `strings` is the one benchmark
  where PArty uses more, since it stores four bytes per character.

## A real service

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/service-dark.svg">
  <img src="assets/service-light.svg" alt="The report endpoint takes 309 ms with its analytics in Python and 21 ms with them compiled" width="100%">
</picture>

```
python examples/service/measure.py
```

`examples/service/` is a FastAPI service with a SQLite database. The script
starts it as plain Python and as the binary from `party --hybrid`, fills each
with the same 1200 orders over HTTP, and times every endpoint (one client, one
connection, medians):

| Endpoint | `python service.py` | Binary from `party --hybrid` |
|---|---|---|
| `POST /orders` (insert into SQLite) | 0.53 ms | 0.53 ms |
| `GET /health` | 0.31 ms | 0.31 ms |
| `GET /orders/{id}` (join) | 0.33 ms | 0.31 ms |
| `GET /customers/ada/orders` | 0.35 ms | 0.34 ms |
| `GET /stats` (group by over 1200 orders) | 0.43 ms | 0.43 ms |
| Report, analytics in Python | 309.3 ms | 309.1 ms |
| Report, analytics compiled by PArty | 22.5 ms | 21.0 ms |
| Report with 8 clients at once, Python analytics | 3.2 per second | 3.2 per second |
| Report with 8 clients at once, compiled analytics | 37.7 per second | 38.3 per second |
| Memory in use at the end | 68 MB | 64 MB |

- The binary is as fast as plain Python on everything the framework and the
  database do: that code is the same CPython.
- The endpoint that computes is **14.7× faster** with its analytics compiled.
- Several clients at once do not add up beyond one core, compiled or not: the
  compiled code runs with Python's interpreter lock held.

## Compiled functions inside Python programs

| Case | Pure Python | Compiled | Ratio |
|---|---|---|---|
| Django view counting primes below 300,000 | 221.8 ms | 9.7 ms | 23× |
| FastAPI endpoint, same function | 222.7 ms | 10.2 ms | 22× |
| A script through `party --hybrid` (prime counter and Fibonacci, compiled automatically) | 374 ms | 26 ms | 14× |
| One call of a trivial function | about 33 ns | about 335 ns | 0.1× |
| Word lengths of an 88,000-character string | 0.32 ms | 0.51 ms | 0.6× |

The last two rows are the cost of crossing between Python and compiled code:
a call costs about a third of a microsecond, and strings and lists are copied.
Compiling pays for functions that do real work per call.
