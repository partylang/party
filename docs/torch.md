# party.torch

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

The part of PyTorch's interface that Party has, on Party's own engine. A
program written for PyTorch that keeps to what is listed here runs with its
imports changed and nothing else:

```python
import party.torch as torch
import party.torch.nn as nn
import party.torch.nn.functional as F
```

`demos/transformer/torch_gpt.py` is the test of that: a GPT with attention
heads, layer norms and Adam, written for PyTorch. With those three lines
changed it trains and writes:

| | Training | Writing |
|---|---:|---:|
| The small model (15,888 weights, 240 steps): PyTorch 2.15 | 0.36 s | 96 ms |
| ... on party.torch | 0.30 s | 90 ms |
| The Shakespeare model (30,400 weights, 600 steps): PyTorch 2.15 | 1.13 s | 126 ms |
| ... on party.torch | 1.73 s | 139 ms |

Small tensors are where it is ahead: a call into the engine costs a quarter of
a microsecond. On larger ones PyTorch's tuned element-by-element loops win
back more than that; Party's are one number at a time for now.

## How it is built

- **The engine** (`party/torch/_core.py`) is Python that Party compiles when
  the package is first imported: tensors, sixteen operations, their
  gradients, Adam. A tensor's numbers live there, in one flat list of floats,
  and its matrix products run on Apple's Accelerate. Operations that may need
  a gradient are written on a tape; `backward()` plays it in reverse, all of
  it in compiled code, in one call.
- **The interface** (`party/torch/__init__.py`, `nn/`, `optim.py`) is
  ordinary Python on top, where PyTorch's behaviour is Python's own: modules
  that find their parameters when you assign them, slices, shapes as tuples,
  `with torch.no_grad()`. Python holds a tensor as a number, its handle; the
  numbers themselves cross to Python only when asked for (`tolist()`,
  `item()`).

## What is there

| | |
|---|---|
| **Making tensors** | `tensor` (from numbers and nested lists), `zeros`, `ones`, `full`, `rand`, `randn`, `arange`, `randint`, `triu`, `tril`, `stack` (along the first dimension), `manual_seed` |
| **Arithmetic** | `+ - *` with numbers and tensors, `/` and `**` with numbers, `@` on stacks of matrices, `sum`, `mean`. Two tensors combine when one has the shape of the other's last dimensions |
| **Shapes** | `view`, `reshape`, `flatten`, `transpose`, `permute`, `T`, `squeeze`, `unsqueeze`, indexes and slices in any dimension (`x[0, -1]`, `x[:, 2:5]`) |
| **Functions** | `relu`, `softmax` (any dimension), `masked_fill`, `multinomial` (one draw from one row), `cross_entropy` |
| **Modules** | `nn.Module` (parameters, buffers and sub-modules found on assignment; `parameters`, `named_parameters`, `state_dict`, `load_state_dict`, `zero_grad`, `train`, `eval`), `Linear`, `LayerNorm`, `Embedding`, `ReLU`, `Softmax`, `CrossEntropyLoss`, `ModuleList`, `Sequential`, `Parameter` |
| **Gradients** | `requires_grad`, `backward()` on a tensor of one number, `.grad`, `no_grad()` as a block and as a decorator, `detach` |
| **Optimizers** | `optim.Adam` and `optim.SGD`, with `param_groups` that can be changed between steps |

## What is different, and what is missing

- **Every float is 64 bits**, whatever `dtype` says (PyTorch's default is 32).
  Results agree with PyTorch's to rounding: on the transformer above, with
  the same weights, the loss and every gradient agree to ten decimals.
- **Random numbers are Party's own.** `manual_seed` makes a run repeatable,
  but the numbers are not the ones PyTorch draws from the same seed.
- **One thread, on the CPU.** No GPU, no `device`; `.to(...)` and `.cpu()`
  return the tensor as it is.
- **Not there yet:** convolutions, dropout, batch norm, general broadcasting
  (shapes of different ranks that are not a tail of one another), division
  by a tensor, slices with a step, `cat`, comparison operators, in-place
  operations, `backward()` twice through the same graph, saving and loading
  files. Asking for one raises `NotImplementedError` that names it; nothing
  is quietly different.

## Checked against PyTorch

`tests/torch/run.py` needs a Python that has PyTorch. It builds the same
model in both, copies PyTorch's weights across, and compares: the forward
pass, the loss, the gradient of each parameter, the weights after four steps
of Adam with a changing rate, and each operation by itself.
