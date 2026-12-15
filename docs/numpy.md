# party.numpy

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

The NumPy cup (a cup is a Party package): the part of NumPy's interface that
Party has, on Party's own engine.

```python
import party.numpy as np
```

## How it is built

- **The engine** (`party/numpy/_core.py`) is Python that Party compiles when
  the package is first imported. An array is a window on a buffer: where it
  starts, its shape, and how far apart its items are along each dimension. A
  slice, a transpose and a reshape are new windows on the same buffer, so
  writing through one shows in the others, as in NumPy.
- **The interface** (`party/numpy/__init__.py`) is ordinary Python on top:
  indexing, dtypes, shapes as tuples, the names NumPy gives things.
- **What is not there is handed to NumPy**, when NumPy is installed: the
  arrays are copied across, NumPy does the work, the answer is copied back,
  and `party.numpy.fallbacks` lists the names that went that way. So a
  program runs whether or not every function has been ported. Without NumPy,
  such a name raises an error that says so.

## What is there

| | |
|---|---|
| **Making arrays** | `array asarray zeros ones empty full *_like arange linspace eye identity diag meshgrid`, from numbers, nested lists and other arrays |
| **Arithmetic** | `+ - * / // % **` and the comparisons, with broadcasting; `& | ^ ~`; the in-place forms (`+=`); 55 functions item by item: `sqrt exp log sin cos tanh floor rint sign maximum where clip isnan arctan2` and the rest |
| **One number, or one for each row** | `sum prod min max mean var std any all argmin argmax cumsum cumprod median average ptp`, along an axis or several, with `keepdims` |
| **Indexing** | whole numbers, slices with steps (also backwards), `...`, `None`; a mask of true and false; a list or array of whole numbers; all of these to read and to assign |
| **Shapes** | `reshape ravel flatten transpose T swapaxes squeeze expand_dims moveaxis flip concatenate stack vstack hstack column_stack split take repeat tile` |
| **Order** | `sort argsort unique searchsorted nonzero argwhere count_nonzero` |
| **Matrices** | `@ matmul dot inner outer trace`, on Accelerate; `linalg.solve inv det norm matrix_power` |
| **Random** | `random.rand randn random normal uniform integers randint permutation shuffle choice seed default_rng` |
| **dtypes** | `float64 float32 float16`, the whole-number types, `bool` |

## What is different

- **Every number is a 64-bit float inside.** An array remembers its dtype and
  shows its numbers as that. Whole numbers are exact up to 2**53; `float32`
  arithmetic is done in 64 bits and agrees with NumPy's to rounding.
- **Sums are taken in order.** NumPy adds in pairs, so a `sum` or a `mean`
  can differ from NumPy's in the last digits. Arithmetic item by item is the
  same to the last bit; `exp`, `sin` and their kind agree to rounding
  (NumPy has its own versions of them).
- **Random numbers are Party's own**: repeatable from a seed, but not the
  numbers NumPy draws from that seed.
- **It is not fast yet.** Measured against NumPy 2.5 on this Mac, an
  operation on a small array costs 1.4 to 12 µs where NumPy's costs 0.2 to
  1 µs, and on 100,000 numbers it is 1.4 to 14 times slower. The answers are
  right; the speed is the work that is left (see below).

## Checked against NumPy

`tests/numpy/run.py` needs a Python that has NumPy. It works out 390
expressions with both on the same numbers: 345 that must give the same shape,
kind and values, 29 that change an array in place or through a window on it,
16 that must raise the same kind of error.

## What is left

- **Speed.** Operations item by item on Accelerate's vector routines (the
  same answers, several numbers to an instruction), and less Python around
  each call. Whole programs compiled by `party` with the cup inside them,
  where there is no Python around a call at all.
- **Real dtypes**: arrays of 32-bit floats and of small whole numbers that
  take that much memory, and whole numbers beyond 2**53.
- **More of NumPy without the fallback**: `fft`, the rest of `linalg`
  (eigenvalues, SVD, least squares), strings, structured and masked arrays,
  indexing by several arrays at once, `einsum`, files.
