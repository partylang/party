# Party documentation

| Start here | |
|---|---|
| [Getting started](getting-started.md) | Install, compile a first program, the command line |
| [Language](language.md) | What compiles, and what is fixed at compile time |
| [Standard library](standard-library.md) | The modules Party has its own version of |
| [Differences from Python](differences.md) | Every place a compiled program behaves differently |

| Running real programs | |
|---|---|
| [Hybrid binaries](hybrid.md) | `party --hybrid`: programs outside the subset, Django and FastAPI included |
| [Boost](boost.md) | `python -m party.boost`: a project runs on Python, its own modules compiled as they are imported |
| [party.numpy](numpy.md) | The NumPy cup: arrays and about 190 of NumPy's functions on Party's engine; the rest is handed to NumPy |
| [party.torch](torch.md) | The part of PyTorch's interface that Party has, on Party's own engine: change the imports, keep the program |
| [Accelerator](accelerator.md) | `party.accel`: compiled functions called from ordinary Python |
| [Performance](performance.md) | Every measurement, and how to repeat it |

| Under the hood | |
|---|---|
| [How it works](how-it-works.md) | The pipeline from syntax tree to assembly |
| [Development](development.md) | Tests, conformance report, layout of the source |
| [Conversion status](conversion.md) | How much of Python is converted so far, and what is next |
