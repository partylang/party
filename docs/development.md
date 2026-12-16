# Development

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

## Everything at once

```
python3 evals/run.py            # every check and measurement, about four minutes
python3 evals/run.py --quick    # only the correctness ones
```

[`evals/`](../evals/README.md) runs the scripts described below, plus the
demos' own measurements, and prints one summary.

## Tests

```
python3 tests/run.py
```

- `examples/` and `tests/programs/` run under CPython and under Party; output and
  exit code must match, and the Party build must not leak memory (programs that
  use `try` are exempt from the leak check, see above).
- `tests/party_only/` covers the deliberate differences listed above.
- `tests/hybrid/` holds programs outside the subset; built with `--hybrid`
  they must behave exactly as under CPython.
- `tests/errors/` holds programs that must be rejected at compile time.

- `tests/accel/run.py` checks the [accelerator](accelerator.md): every
  function compiled and in CPython, exceptions, threads, output order.
- `tests/auto/run.py` checks the functions Party picks by itself (hybrid
  binaries, boosted runs): everyday shapes of function, each called compiled
  and interpreted on many arguments.
- `tests/boost/run.py` checks [`python -m party.boost`](boost.md): the same
  output as plain Python, modules compiled, child processes included.
- `tests/arrays/run.py` checks functions over [NumPy arrays](boost.md#numpy-arrays):
  each called as Python runs it and with Party in front, on arrays of every
  kind. The value, its type, what was left in the arrays and which of the two
  answered must all be as expected. It needs a Python that has NumPy
  (`demos/projects/.venvs/` has several once the matrix has run).
- `tests/fast/run.py` checks the matrix products that go to Accelerate: each program there is
  built as `party` builds it and with `--exact`, must print what Python prints either way (they
  round what they print), and must hold exactly the calls to `cblas_dgemm` that its docstrings
  announce, or none with `--exact`.
- `tests/numpy/run.py` checks [party.numpy](numpy.md) against NumPy: 390 expressions worked out by
  both, which must agree in shape, kind and values, or in the error they raise. It needs a Python
  that has NumPy.
- `tests/numpy/dtypes.py`, `native.py`, `lib.py` and `rng.py` do the same for every operation on
  every pair of dtypes, the operations of the native type, the functions of the library and the
  random numbers, by bytes. `tests/numpy/measure.py` times both.
- `bench/cups/run.py` runs fifteen whole programs on NumPy and PyTorch and on the cups, and checks
  that both print the same; `--chart` draws the figure in [Performance](performance.md#the-cups).
- `tests/numpy/suite.py` runs NumPy's own tests on the cup.
- `tests/torch/speed.py` times single operations; `layers.py`, `more.py`, `draws.py`, `engine.py` and
  `complex.py` check what their names say.
- `tests/torch/core.py` checks [party.torch](torch.md) against PyTorch: each operation, its
  gradient and the gradient of that, by bytes. `whole.py` does it for layers, optimizers and
  small programs, `views.py` for changes in place and hooks, `rng.py` for random numbers,
  `loops.py` and `mathloops.py` for the native loops, and `functional.py`, `modules.py` and
  `optim.py` for the Python of `torch.nn` and `torch.optim`. `measure.py` times both. They need
  a Python that has PyTorch.
- `tests/methods/run.py` checks [methods](boost.md#methods): each called on two equal objects,
  one of the class as it is and one with Party in front of its methods. The
  result, its type and every attribute of the object afterwards must be the
  same. It needs a Python that has NumPy.
- `demos/projects/matrix.py` runs twelve real kinds of project on plain Python
  and boosted, on every Python on the machine and several versions of each
  framework. It needs the network the first time.

## Performance tests

```
python3 bench/run.py              # all benchmarks
python3 bench/run.py fib dicts    # only these
```

Each program in `bench/` runs under CPython and as a Party binary. The runner
reports the best of several runs, peak memory, and whether both printed the
same output.

`python3 bench/run.py --json bench/results.json` saves the results, and
`python3 docs/assets/build.py` redraws the charts in the README and these
docs from that file.

## The macOS installer

```
./osx.sh              # build and sign dist/party-<version>.pkg
./osx.sh notarize     # the same, then have Apple notarize it and staple the ticket
```

The package installs the `party` command in `/usr/local/bin` and the compiler
in `/usr/local/lib/party`; `sudo /usr/local/lib/party/uninstall.sh` removes
both. The command runs the compiler with the `python3` that is first on
`PATH` (so a virtual environment is respected), or with `PARTY_PYTHON` if that
is set.

The script signs with a Developer ID Installer identity and notarizes through
a `notarytool` keychain profile. Both have defaults at the top of the script
and can be overridden with `INSTALLER_IDENTITY` and
`NOTARY_TOOL_KEYCHAIN_PROFILE`.

## Conformance

`python3 tests/conformance.py` reports how far Party is from all of Python:
which kinds of syntax it handles, how many standard library modules it has,
and how many of CPython's own library files compile unchanged. The numbers and
the plan are kept in [conversion.md](conversion.md).

## Layout of the source

| Path | What it holds |
|---|---|
| `party/lower.py`, `lower_data.py`, `lower_class.py`, `lower_fn.py`, `lower_mod.py` | Syntax tree to typed IR: core, containers and strings, classes and exceptions, function values, imports |
| `party/typesys.py` | The types and their inference |
| `party/ir.py` | The intermediate representation and its cleanups |
| `party/regalloc.py` | Liveness analysis and linear-scan register allocation |
| `party/arm64.py` | IR to ARM64 assembly text |
| `party/rt.py` | The runtime library, in the Python that Party compiles |
| `party/lib/` | Party's versions of standard library modules |
| `party/hybrid.py`, `auto.py`, `autorun.py` | Hybrid binaries and their automatic compilation |
| `party/boost.py`, `boostsite/` | The same for the modules a program on CPython imports |
| `party/arrays.py` | Functions over NumPy arrays: rewritten for the arrays they are called with, and compiled then |
| `party/methods.py` | Methods: rewritten into functions of what they use of the object, and compiled when first called |
| `party/kernels.py` | Loops: matrix products handed to Accelerate (unless `--exact`), and simple loops whose indexes are proven in range once |
| `party/accel.py` | Loading compiled functions into a Python program |
| `party/numpy/` | party.numpy, the NumPy cup: `_front.py` is the array type (a system module, compiled to assembly), `_front.s` its loops in hand-written NEON assembly and its thread pool, `_core.py` the engine for everything the type does not do itself, the rest NumPy's interface and the fallback to NumPy |
| `party/torch/` | party.torch, the PyTorch cup: `_tensor.py` is the tensor and autograd (its fields and the graph's places are native, in `party/numpy/_front.py`), `_ops.py` the operations, `_fast.py` the native way for the usual cases of what networks are made of, `nn/` and the rest PyTorch's interface |
| `party/cli.py` | The `party` command |
| `osx.sh` | Builds, signs and notarizes the macOS installer package |
| `assets/` | The logo set and banners: the [partylang/assets](https://github.com/partylang/assets) repository as a git submodule (`git clone --recurse-submodules`, or `git submodule update --init` afterwards) |
