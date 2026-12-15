# A transformer in plain Python

`gpt.py` is a small GPT written the long way: token and position embeddings,
blocks of causal self-attention with several heads and a two-layer network,
layer norms, residuals, the gradients of all of it worked out by hand, and
Adam. It imports `math`, `sys` and `time`, and nothing that computes: no
NumPy, no PyTorch. Every number lives in a flat list of floats and every sum
is a Python loop. It starts from random weights, trains, and then writes.

```
python3 gpt.py                  # CPython
party gpt.py && ./gpt           # the same file as native code: the same output, byte for byte
party --fast gpt.py && ./gpt    # its matrix products on Apple's Accelerate: the same to rounding
```

By itself it learns the few sentences at the top of the file. Given a text
file it learns that, with a larger model, and keeps the last tenth aside to be
tested on:

```
python3 fetch.py                                    # Tiny Shakespeare (1.1 MB) from Hugging Face, into data/
./gpt data/tiny_shakespeare.txt                     # 600 steps
./gpt data/tiny_shakespeare.txt 20000               # as many as you like
```

## The numbers

<!-- numbers -->
**On the sentences in the file** (15,888 weights, 240 steps):

| | Training | Writing |
|---|---:|---:|
| Plain Python 3.15.2 | 50.6 s | 3.53 s |
| Party | 691 ms | 62 ms |
| Party `--fast` | 171 ms | 17 ms |
| PyTorch 2.15.0 | 351 ms | 95 ms |

**On Tiny Shakespeare from Hugging Face** (30,400 weights, 600 steps; the last tenth of the text is kept aside to test on):

| | Training | Writing |
|---|---:|---:|
| Plain Python 3.15.2 | 402 s | 10.2 s |
| Party | 5.46 s | 184 ms |
| Party `--fast` | 987 ms | 38 ms |
| PyTorch 2.15.0 | 1.12 s | 125 ms |

- **Party** prints what Python prints, byte for byte: the same losses and the same text. It is 73× and 74× faster at training, 57× and 56× at writing.
- **`party --fast`** hands the matrix products in those loops to Apple's Accelerate. Sums are then taken in another order, so results agree with Python's to rounding, not to the last bit: here every loss printed, to four decimals, is the same. Training is 296× and 407× faster than Python.
- **PyTorch** runs the same model, as a reference: `party --fast` trains it in 171 ms against 351 ms, and in 987 ms against 1.12 s.
- **What the speed buys:** Python needs 402 s for those 600 steps. In 395 s Party (as written, no `--fast`) does 44,000. The loss on text it never saw goes from 2.3806 to 1.7807, and what it writes goes from letters to lines:

```
First the prince,
But not the bear your to son the made with me to his be the was to be my sun of the last and thee and the been to be the worth one confish'd the day.

BRUTUS:
What mean, my lord, not hear be his son the do lords
```
<!-- /numbers -->

```
python3 measure.py [--torch path/to/a/python/with/torch]
python3 measure.py --text data/tiny_shakespeare.txt --runs 1
```

`measure.py` builds both binaries, runs everything, checks that Party prints
exactly what Python prints and that `--fast` prints the same losses, and
writes `results.json` (`results-text.json` with `--text`).

## Why PyTorch is the reference, and what it takes to pass it

The `transformers` library gains nothing from Party: its models run inside
PyTorch's compiled code, and there is no Python there to compile
([the measurement](../projects/README.md)). This file is the other case: a
model that is all Python, so all of it is Party's.

Compiled as written, Party does one multiplication and one addition at a time
in Python's order. That is what makes its output the same as Python's to the
last bit, and it is also a wall: on one core no compiler can train the
Shakespeare model in much under two seconds that way, because a sum taken in
order waits for each addition before the next. PyTorch is not bound by that.
It takes the sums in whatever order is fastest and hands whole matrix products
to Apple's Accelerate.

`party --fast` plays by PyTorch's rules. It reads each nest of loops for what
it computes, and where that is a product of two matrices (in any loop order,
with either matrix stored either way round, through names like
`wj = w + j * n_in`) it puts one call to `cblas_dgemm` in front of the loops,
behind a test that the call is the same computation: every index inside its
list, no list `None`, nothing written that is also read. If the test fails the
loops run as written. Nine matrix products in `gpt.py` are taken this way:
three in `linear` and `linear_back`, six in attention. `--fast` is opt-in because
its results agree with Python's to rounding, not to the last bit, which is the
bargain NumPy and PyTorch offer too.

Attention is written here in matrix form, every position against every
position and then the later ones masked, as PyTorch code writes it. A first
version computed only the half that is used; plain Python ran that one about
a sixth faster, and no matrix routine could take it.

## What is in the folder

| File | What it is |
|---|---|
| `gpt.py` | The model, its gradients, training and writing |
| `torch_gpt.py` | The same model in PyTorch, for a reference time |
| `fetch.py` | Fetches Tiny Shakespeare from the Hugging Face dataset `Trelis/tiny-shakespeare` into `data/` (not kept in git) |
| `measure.py` | Times all of it and checks the outputs |
| `results.json`, `results-text.json`, `results-long.json` | The last measurements |

The gradients were checked against differences of the loss: 285 weights, one
from every part of the model, agree to better than one part in a million.
