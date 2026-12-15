# Standard library

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

Party does not compile CPython's standard library; it has its own versions of
modules, written in the Python that Party compiles, in `party/lib/`. So far:

| Module | What is there |
|---|---|
| `bisect` | `bisect bisect_left bisect_right insort insort_left insort_right` |
| `heapq` | `heappush heappop heapify heapreplace heappushpop nsmallest nlargest` |
| `keyword` | `kwlist softkwlist iskeyword issoftkeyword` |
| `math` | `pi e tau inf nan sqrt exp log log2 log10 pow sin cos tan asin acos atan atan2 sinh cosh tanh asinh acosh atanh expm1 log1p exp2 cbrt hypot erf erfc floor ceil trunc fabs fmod copysign degrees radians isnan isinf isfinite gcd lcm factorial isqrt comb perm` |
| `asyncio` | `run sleep gather create_task`, on Party's own event loop; see [Differences](differences.md) |
| `functools` | `cache lru_cache wraps reduce` (`reduce` needs its start value; `lru_cache` is used without arguments) |
| `random` | `seed random uniform gauss randint randrange choice shuffle getrandbits`, the same generator as CPython: a seeded program draws the same numbers |
| `string` | the constants (`digits`, `ascii_letters`, `punctuation` ...) |
| `sys` | `argv exit maxsize platform stdout.write stderr.write` |
| `os` | `environ getenv getcwd getpid listdir mkdir rmdir remove unlink rename sep name linesep` |
| `os.path` | `join split basename dirname splitext exists isfile isdir getsize isabs` |
| `time` | `time perf_counter monotonic sleep time_ns perf_counter_ns monotonic_ns` |

Importing anything else is a compile error that says so.
[conversion.md](conversion.md) tracks what has been converted and
what is next. `python3 tests/conformance.py` reports how far Party is from all of Python: which kinds
of syntax it handles, how many library modules it has, and how many of
CPython's own library files compile unchanged.
