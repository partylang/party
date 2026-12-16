# party.torch

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

The PyTorch cup (a cup is a Party package): PyTorch's interface, for the CPU,
on Party's own arrays. A program written for PyTorch runs with its imports
changed and nothing else:

```python
import party.torch as torch
import party.torch.nn as nn
import party.torch.nn.functional as F
```

A program whose imports should stay as they are, or a package that imports
PyTorch itself, gets the cup like this:

```python
from party import cups
cups.stand_in("torch")          # from here on `import torch` is party.torch, for every package
```

or from outside, `python3 -m party.cups program.py`. Hugging Face's
`transformers` loads and runs the real GPT-2 that way, unchanged, and writes
the same text as on PyTorch ([demos/party-transformer](../demos/party-transformer/README.md)).

Nothing of PyTorch is used, and it need not be installed. From the same seed
the weights, the losses and the results are PyTorch's.

`demos/transformer/torch_gpt.py` is the test of that: a GPT written for
PyTorch, on 64-bit floats. With its imports changed it prints the same losses
and writes the same text, character for character, in well under half the time:

| | PyTorch 2.15 | party.torch | |
|---|---:|---:|---:|
| Training, 240 steps | 0.367 s | 0.136 s | **2.7×** |
| Writing 320 tokens | 0.099 s | 0.025 s | **4.0×** |

## How fast it is

`python tests/torch/measure.py`: the same program and the same seed in both,
each in a process of its own, the best of several rounds, on an Apple M5 Max
with Python 3.15. PyTorch 2.15 is timed with the number of threads it picks
itself (6) and with one; the table has whichever was faster. Floats are
32 bits, PyTorch's default.

| | PyTorch, at its best | party.torch | |
|---|---:|---:|---:|
| GPT step, 64 wide, 2 layers, 4 x 32 tokens | 975 µs | 587 µs | **1.66×** |
| GPT step, 128 wide, 4 layers, 12 x 64 tokens | 12.6 ms | 5,539 µs | **2.27×** |
| GPT step, 384 wide, 6 layers, 16 x 128 tokens | 138.7 ms | 109.2 ms | **1.27×** |
| GPT next token, 128 wide, 4 layers, 64 tokens | 476 µs | 376 µs | **1.27×** |
| MLP step, 10-32-32-3, 16 rows | 61.6 µs | 26.9 µs | **2.29×** |
| MLP step, 784-256-128-10, 64 rows | 177 µs | 120 µs | **1.47×** |
| pictures step, 16 of 28 x 28, 8 channels | 1,248 µs | 335 µs | **3.72×** |
| pictures step, 32 of 32 x 32, 32 channels | 11.3 ms | 1,588 µs | **7.13×** |
| LSTM step, 64 wide, 8 x 32 tokens | 1,277 µs | 332 µs | **3.85×** |
| a + b, 16 | 0.3 µs | 0.2 µs | **1.88×** |
| a + b, 1,000 | 0.4 µs | 0.2 µs | **1.86×** |
| a + b, 100,000 | 6.8 µs | 2.8 µs | **2.41×** |
| a * 2.5 + 1, 1,000 | 1.5 µs | 0.4 µs | **3.97×** |
| exp(a), 1,000 | 0.8 µs | 0.4 µs | **2.05×** |
| a.sum(), 100,000 | 3.4 µs | 1.4 µs | **2.52×** |
| a @ b, 16 x 16 | 0.7 µs | 0.5 µs | **1.48×** |
| a @ b, 256 x 256 | 21.5 µs | 21.1 µs | **1.02×** |
| softmax, 64 x 64 | 3.6 µs | 1.8 µs | **2.02×** |
| layer_norm, 64 x 128 | 3.0 µs | 1.9 µs | **1.62×** |
| gelu, 8,192 | 5.5 µs | 2.9 µs | **1.94×** |
| a[10:20, ::2] | 0.6 µs | 0.1 µs | **4.50×** |
| view, transpose | 0.6 µs | 0.2 µs | **2.40×** |

Where it comes from:

- **Matrix products** are Accelerate's in both. Accelerate gives a product to
  one of the machine's matrix units; here several threads each take a part of
  the rows, which is 1.3 to 2 times as fast on the sizes networks have. A part
  is a multiple of 128 rows: then every bit of the answer is the same as from
  one call.
- **Convolutions, pooling, batch norm and the recurrent layers** are one native
  loop each, there and back (`_front.conv.s`, `party/torch/_layers.py`).
- **The loops around them** (`layer_norm`, `gelu`, the loss, Adam, and their
  gradients) are assembly written by hand for ARM64, one pass over the numbers
  where PyTorch makes several.
- **The cost of an operation by itself** is small: the tensor and the places
  in the graph are types CPython calls straight into, written in Party Python
  and compiled to assembly.

## The same answers

"Identical" here means every bit. `tests/torch/` compares with PyTorch 2.15 on
the same machine:

| | Cases | Identical | To rounding | Different |
|---|---:|---:|---:|---:|
| `core.py`: each operation, its gradient, the gradient of that, changes in place, errors, printed text | 1,110 | 1,058 | 51 | 1 |
| `whole.py`: every layer and loss with its first weights, output and gradients; 17 optimizers over 10 steps; schedules; small networks trained | 290 | 199 | 90 | 1 |
| `layers.py`: convolutions, pooling, batch norm and recurrent layers with random options, all gradients and some second derivatives | 1,400 | 1,127 | 273 | |
| `linear.py`: linear layers and products of tables that lie in memory in every way, with gradients | 864 | 864 | | |
| `complex.py`: gradients of functions of complex numbers, to 1e-12 | 48 | | 48 | |
| `views.py`: changes in place to views, hooks | 35 | 35 | | |
| `more.py`: `torch.linalg`, `fft`, `special` and the rest of the functions, with gradients and second derivatives | 2,945 | 2,684 | 261 | |
| `draws.py`: the native random draws and what is drawn after them | 1,408 | 1,408 | | |
| `engine.py`: errors on the way back, runs within runs, deep and wide graphs | 16 | 16 | | |
| `rng.py`: random numbers and generator states | 34,835 | 34,835 | | |
| `loops.py`, `mathloops.py`: the native loops against PyTorch's kernels | | all | | |

"To rounding" is a few units of the last place: convolutions, attention (the
products are cut up another way), variances. The two that differ are a zero
with the other sign in a second derivative, and a gradient that is zero but
for rounding in both. (In `views.py` it is a function not there yet, `relu_`.) `functional.py`, `modules.py` and `optim.py` check the
Python of `torch.nn` and `torch.optim` by itself, on PyTorch's own tensors:
5,650 of 5,650, 35,454 of 35,454 and 2,184 of 2,184.

How it is done: sums are added in PyTorch's order (four sums of vectors side
by side, put away in four levels), steps are fused where its build fuses
them, gradients that meet are added in the order its engine visits them, and
`exp`, `log`, `sin` and the rest follow SLEEF, the library PyTorch uses, to
the last bit (for float32 checked on all 2^32 numbers there are). Where
PyTorch's own last bit depends on its number of threads, `set_num_threads`
says which answer is meant.

## How it is built

- **The walk back** through the graph is native for the usual run
  (`t_backward` in `party/numpy/_front.py`), as are the usual cases of 84
  operations (`party/torch/_native.py`) and the random numbers
  (`_front.rng.s`).
- **The tensor** (`party/torch/_tensor.py`) holds an array of
  [party.numpy](numpy.md) and what autograd needs. Its fields, the operators
  on tensors that are not being recorded, and the places of the graph are
  native (the section "the tensor of party.torch" in
  `party/numpy/_front.py`). Every operation keeps the function for its
  gradient, written with tensor operations, so a gradient can be
  differentiated again.
- **Everything made of tensors** is in `_ops.py`: constructors, reductions,
  shapes and views, indexing, sorting, products, `einsum`.
- **The usual cases of the operations networks are made of** go through
  `_fast.py` to one native loop each, gradient included; the unusual ones
  take the general way in `nn/_functional.py`. The loops are
  `party/numpy/_front.nn.s`, `_front.math.s` and `_front.sum.s`.
- **`nn`, `optim`, `utils.data` and the random numbers** are Python on top:
  `nn/_modules.py`, `nn/_functional.py`, `nn/_init.py`, `_optim.py`,
  `_lr_scheduler.py`, `_data.py`, `_rng.py`.

## What is there

738 of the 1,030 names in `torch`, 565 of the 604 attributes and methods of a
tensor, 171 of the 182 names in `torch.nn`, 133 of the 162 in `nn.functional`,
44 of the 45 in `torch.linalg`, 57 of the 60 in `torch.special`, 23 of the 26
in `torch.fft`, 16 of the 20 in `torch.optim`, all the learning-rate schedules
and `torch.utils.data`. What is left out is in `tests/torch/more.py` name by
name, with the reason: quantization, TorchScript, sparse layouts, other
devices and their libraries.

| | |
|---|---|
| **dtypes** | `float16 float32 float64`, `int8` to `int64`, `uint8`, `bool`, `complex64 complex128`, with PyTorch's rules for what two of them make |
| **Tensors** | arithmetic with broadcasting, in place too; reductions; views that share memory; indexing by anything, to read and to assign; `gather scatter index_add sort topk unique einsum where` and the rest |
| **Gradients** | `backward`, `torch.autograd.grad`, `create_graph`, `retain_graph`, `no_grad`, `detach`, hooks on tensors, modules and places in the graph, changes in place to views (the tensor that has the memory takes the history, as in PyTorch), errors when something a gradient needs was changed in place |
| **Layers** | linear, convolutions and their transposes in 1, 2 and 3 dimensions, pooling, all the normalisations, dropout, embeddings, every activation and loss, RNN, LSTM and GRU, attention, the transformer layers |
| **Training** | SGD, Adam, AdamW and 13 more, schedules, gradient clipping, data sets and loaders, `state_dict` |

## What is different, and what is missing

- **The CPU only.** `torch.cuda.is_available()` is False, and to put a tensor
  on another device is an error. The `meta` device is there, for tensors that
  have a shape and no numbers.
- **Not there yet**: `torch.compile` gives the model back as it is; `torch.distributed`,
  `torch.distributions`, sparse and quantized
  tensors, TorchScript, `bfloat16`.
- **`torch.save` writes a Python pickle**, not PyTorch's file format; files
  from one cannot be read by the other.
- **Slow for now**: `poisson`, `binomial`, `apply_` and `vmap` go one number
  or slice at a time in Python, and `torch.linalg` on thousands of small
  matrices makes a Python call for each (8 to 17 times PyTorch's time).
- **ARM64 Macs only**, like the rest of Party's loops.
