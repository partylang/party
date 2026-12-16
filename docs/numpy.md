# party.numpy

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

The NumPy cup (a cup is a Party package): NumPy's interface, on
Party's own arrays, without NumPy.

```python
import party.numpy as np
```

## How it is built

Three layers, none of them C:

- **The types themselves** (`party/numpy/_front.py`): the array, the 14 scalar
  types (`float32`, `int8` and the rest), the abstract ones over them
  (`generic`, `number`, `floating` ...) and the type of the functions (`add`,
  `sqrt`). They are types CPython calls straight into, written in Python and
  compiled by Party to assembly. `a + b` arrives as two pointers and leaves as
  one: no Python runs in between. It is a *system module* (see
  [How it works](how-it-works.md)): typed Party Python that also reads and
  writes memory and calls CPython's and the system's own functions. Operators,
  functions item by item, comparisons, sums and their kind, indexing and
  assignment through an index are done here, for arrays of any dtype, any
  shapes that go together, and numbers that lie anywhere in memory.
- **The loops** are assembly written by hand for ARM64. `_front.s` has the
  fastest ones, for float64 with NEON: two doubles to an instruction, eight to
  a turn of a loop, shared among the cores when there are many numbers.
  `_front.types.s` has one for every operation on every kind of number, about
  700 of them from a few dozen macros; each takes its operands with a step, so
  the same loop does numbers one after the other, numbers spread through
  memory, and one number repeated. Matrix products are Accelerate's; `exp` and
  its kind are the system math library's, which is where NumPy gets them too.
- **The rest** is Python on top (`party/numpy/__init__.py`: dtypes, shapes,
  the names NumPy gives things; `party/numpy/_lib.py`: 200 more of NumPy's
  functions, written on those; a file each for `linalg`, `fft`, `random`, `ma`
  and the other submodules).

An array is a window on memory: where it starts, its shape, and how many
bytes apart its numbers are along each dimension. A slice, a transpose and a
reshape are new windows on the same memory, so writing through one shows in
the others, as in NumPy. **Numbers are stored as their dtype says**: an `int8`
takes a byte and wraps around as one, a `float32` is four bytes and is worked
on as one, a `complex128` is sixteen. A scalar is the same object without a
shape; a `float64` scalar is also a Python `float`, and a `complex128` a
Python `complex`, as NumPy's are. Arrays and scalars show their memory to
Python (`memoryview(a)`), so NumPy and anything else that reads buffers takes
them without a copy.

**What is not there is handed to NumPy**, when NumPy is installed: the arrays
are copied across, NumPy does the work, the answer is copied back, and
`party.numpy.fallbacks` lists the names that went that way. So a program runs
whether or not every function has been ported. Without NumPy, such a name
raises an error that says so.

## How fast it is

Against NumPy 2.5.5 on Python 3.15.2, on an Apple M-series Mac (`python tests/numpy/measure.py`). `a` and `b` are
arrays of float64, `m` is `a` as a square table. Every answer in the table is
the same as NumPy's to the last bit. `tests/numpy/speed.py` times 1,694 more
(every kind of number, three sizes, 130 operations): 1,691 are faster, in
the middle 2.7 times; the others are `tanh` and one `argmax`. Whole programs
gain 1.0 to 4.3 times: see [Performance](performance.md#the-cups).

| | 16 numbers | | 1,000 numbers | | 100,000 numbers | |
|---|---|---|---|---|---|---|
| | NumPy → party.numpy | | NumPy → party.numpy | | NumPy → party.numpy | |
| `a + b` | 0.18 µs → 0.10 µs | **1.8×** | 0.31 µs → 0.20 µs | **1.6×** | 19.2 µs → 3.67 µs | **5.2×** |
| `a * 2.5 + 1` | 0.53 µs → 0.13 µs | **4.2×** | 0.75 µs → 0.26 µs | **2.9×** | 26.8 µs → 7.18 µs | **3.7×** |
| `sqrt(a) * exp(-b / size)` | 0.73 µs → 0.25 µs | **2.9×** | 2.72 µs → 2.12 µs | **1.3×** | 198 µs → 41.3 µs | **4.8×** |
| `a.sum()` | 0.23 µs → 0.09 µs | **2.7×** | 0.34 µs → 0.12 µs | **2.8×** | 10.8 µs → 6.05 µs | **1.8×** |
| `a[a > mean]` | 1.02 µs → 0.18 µs | **5.8×** | 1.60 µs → 0.36 µs | **4.4×** | 49.7 µs → 20.6 µs | **2.4×** |
| `a[1:-1] - a[:-2]` | 0.26 µs → 0.20 µs | **1.3×** | 0.40 µs → 0.30 µs | **1.3×** | 12.9 µs → 3.08 µs | **4.2×** |
| `m @ m.T` | 0.41 µs → 0.16 µs | **2.6×** | 2.73 µs → 2.39 µs | **1.1×** | 85.9 µs → 78.9 µs | **1.1×** |
| `m.sum(axis=0)` | 0.40 µs → 0.10 µs | **4.1×** | 0.65 µs → 0.19 µs | **3.4×** | 12.7 µs → 7.40 µs | **1.7×** |
| `sort(a[::-1])` | 0.38 µs → 0.21 µs | **1.8×** | 12.9 µs → 0.70 µs | **18.3×** | 2,108 µs → 53.2 µs | **39.6×** |

Where the time goes, and why it is less:

- **Small arrays** are all overhead, and there is less of it: the array type
  is compiled for exactly these cases, freed arrays are kept for the next one,
  and an operation costs 60 to 100 ns where NumPy's costs 170 to 260.
- **A value in the middle of an expression is written over.** In
  `a * 2.5 + 1` the product is a value nothing else can see, so `+ 1` is done
  in its memory and no second array is made (CPython 3.14 and later say when
  that is so).
- **Sums** are added in NumPy's order, pair by pair, so the answer is NumPy's
  to the last bit; but two blocks of the pairing that do not depend on each
  other are added at the same time, sixteen running sums where NumPy has
  eight.
- **Masks** are packed without a branch per number, and whole stretches of
  false are skipped without reading the numbers under them.
- **Sorting** finds numbers that are already in order, or in order backwards,
  in one pass (that is the row above). Shuffled numbers are sorted by their
  bytes, which never compares two of them: 1.2 to 2.2 times faster than
  NumPy up to 100 numbers, level with it from 200 to 320, then 1.7 times
  faster at 1,000 and 3.2 times at 100,000.
- **From 32,768 numbers on, a loop is shared among the fast cores**: up to
  one helper thread for each other fast core, written in assembly like the loops, take pieces of
  8,192 numbers alongside the thread that asked. One core is at the limit of
  what memory delivers at 100,000 numbers (NumPy sits at the same limit), so
  this is where the 3× to 4.5× in the last column comes from. A helper that has
  had nothing to do for a moment sleeps and uses no processor; nobody waits
  for a sleeping helper, so an operation after a pause is never slower than
  on one core. No piece depends on another: the answers are the same bits.
- **`m @ m.T`** is the same call to Accelerate that NumPy makes, so the two
  are close; what is saved is around the call (the half below the diagonal is
  mirrored two rows at a time).

Every kind of number has loops like these: whole numbers, comparisons, casts,
reductions, sorting, `where`, indexing, random numbers (`_front.fast.s`), with
more lanes to an instruction the smaller the numbers are.

## What is there

482 of the 496 names NumPy exports, and all 70 attributes and methods of an
array. The others are `nditer`, `recarray` and names about NumPy's own build.

| | |
|---|---|
| **Other kinds** | `object`, text and bytes, dates and spans, records, numbers of the other byte order, `longdouble`: moved about natively, worked on in Python |
| **Submodules** | `random linalg fft ma polynomial testing lib char strings typing` |
| **dtypes** | `bool`, `int8` to `int64`, `uint8` to `uint64`, `float16 float32 float64`, `complex64 complex128`: stored at their size, with NumPy's rules for what two of them make together (`result_type promote_types can_cast`), and scalars of each |
| **Making arrays** | `array asarray zeros ones empty full *_like arange linspace logspace geomspace eye identity diag tri vander meshgrid indices frombuffer fromiter fromfunction`, from numbers, nested lists, other arrays and anything that shows its memory |
| **Arithmetic** | `+ - * / // % ** << >> & \| ^ ~` and the comparisons, between any dtypes and shapes that go together, with Python numbers, in place; 70 functions item by item |
| **One number, or one for each row** | `sum prod min max mean var std any all argmin argmax cumsum cumprod median average ptp percentile quantile` and the `nan` ones, along an axis or several, with `keepdims` |
| **Indexing** | whole numbers, slices with steps (also backwards), `...`, `None`; a mask of true and false; a list or array of whole numbers; all of these to read and to assign |
| **Shapes** | `reshape ravel flatten transpose T swapaxes squeeze expand_dims moveaxis roll rot90 flip pad concatenate stack block split take repeat tile insert delete append broadcast_to` and the rest |
| **Order and sets** | `sort argsort lexsort partition unique searchsorted nonzero argwhere isin intersect1d union1d setdiff1d bincount digitize histogram` |
| **Matrices** | `@ matmul dot inner outer vdot tensordot einsum kron cross trace`; all of `numpy.linalg` (on Accelerate's LAPACK) and `numpy.fft` |
| **The rest** | `diff gradient trapezoid interp convolve correlate cov corrcoef`, polynomials (`polyfit polyval roots poly1d`), windows, `save load savez savetxt loadtxt`, printing (`array2string set_printoptions`), `finfo iinfo` |
| **Random** | NumPy's generators and their numbers, seed for seed: `default_rng` and `Generator` (`random integers normal uniform choice permutation shuffle` and 25 distributions), the bit generators `PCG64 MT19937 PCG64DXSM Philox SFC64`, `SeedSequence`, and the older `seed rand randn randint` and `RandomState` |

## What is different

- **`tanh`** is the math library's; NumPy has its own. It differs in the last
  bit on 20 to 30 numbers in a hundred, and is slower at a thousand numbers of
  32 bits (0.5 times). `einsum` of several operands can differ in the last
  bits too.
- **Equal numbers**: which of them comes first in an `argsort` that is not
  stable, and which of 0.0 and -0.0 `unique` keeps.
- **Memory**: an array bigger than there is room for can crash instead of
  raising `MemoryError`.
- **Arrays of up to 8 dimensions.** No `StringDType`, `nditer`, DLPack or
  legacy ways of printing.
- **Random numbers**: 12 rarer distributions are missing (`zipf vonmises wald
  hypergeometric multivariate_normal ...`), and the ones between, `gamma`,
  `poisson`, `binomial`, `shuffle`, go one number at a time in Python, 13
  to 87 times slower than NumPy.
- **`object`, text, date and record arrays** are right rather than fast.
- **Helper threads.** The first big operation starts up to one thread for each
  fast core; they live as long as the program and sleep when there is nothing
  to do. A child made by `fork` starts its own.
- **ARM64 Macs only**: the loops are ARM64 assembly.

## Checked against NumPy

**NumPy's own tests**, the ones installed with it, run on the cup by
`tests/numpy/suite.py`: of 32,823 tests in 58 files, 31,609 pass (96.3 in a
hundred). That list of files was chosen; of the 14,880 tests in NumPy's other
files, 38 in a hundred pass: they are about what is not there (`StringDType`,
`nditer`), NumPy's C parts and distributions that are missing.

Besides those, with a Python that has NumPy, by bytes:

| | Cases | |
|---|---:|---|
| `dtypes.py`: every operation on every pair of dtypes | 17,004 | 16,862 identical, 6 to rounding, none different, 136 answered by NumPy |
| `linalg.py`, `fft.py` | 99,348 | all identical |
| `rng.py`: generators and distributions, seed for seed | 81,472 | all identical |
| `lib.py`: 220 functions of the library | 31,289 | 31,259 the same |
| `reduce.py`: reductions over every set of axes | 23,328 | none different |
| `native.py`, `run.py`, `sorting.py` | 10,322 | none different |

## What is left

- The distributions that are missing, and the rest at NumPy's speed.
- `MemoryError` where memory runs out.
- `StringDType`, `nditer`, DLPack, more than 8 dimensions.
- x86-64: an Intel or AMD machine needs its own loops.
