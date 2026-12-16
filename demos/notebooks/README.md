# Notebooks

The same code on the original library and on Party's cup of it, side by side,
with both times and whether the answers agree. The outputs are kept in the
files, so they can be read here without running anything.

| Notebook | What is in it |
|---|---|
| [1-transformer](1-transformer.ipynb) | A GPT written for PyTorch learns Shakespeare letter by letter and writes a scene; what its heads look at |
| [2-numpy](2-numpy.ipynb) | The Mandelbrot set, heat on a plate, k-means, the price of an option |
| [3-vision](3-vision.ipynb) | A convolutional network reads noisy digits; an LSTM continues a wave |
| [transformers](transformers.ipynb) | The real GPT-2 writes: as a page of PyTorch, and through Hugging Face's `transformers`, unchanged |

They open in Jupyter, VS Code or Mode, on any Python from 3.9 on an Apple
silicon Mac. Party comes from this repository. With NumPy and PyTorch
installed there is something to race against; without them the cups run alone.

How a race works ([`race.py`](race.py)): a cell holds an ordinary function of
the library, `def train(torch): ...`, and `race(train)` runs that function in
fresh processes, in turn with the library and with the cup. It shows the best
time of each and compares everything that comes back. "To the last bit" means
just that; otherwise it says how far the numbers are apart.

```
python demos/notebooks/run.py            # runs them without Jupyter and keeps the outputs
python demos/notebooks/run.py --check    # only says whether every cell still works
python3 demos/transformer/fetch.py       # the text for the first one (1.1 MB); it has a few lines of its own without it
python3 demos/party-transformer/fetch.py # GPT-2's weights for the last one (550 MB); it cannot do without them
```
