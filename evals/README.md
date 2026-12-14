# Evaluations

One command runs every check and measurement of PArty and prints one summary:

```
python3 evals/run.py
```

```
python3 evals/run.py --quick          # without the speed measurements, about two minutes
python3 evals/run.py tests bench      # only these
python3 evals/run.py --list           # what there is
python3 evals/run.py --setup          # first make demos/.venv, which three of them need
```

A full run takes about six minutes, writes [`results.json`](results.json)
and exits with status 1 if anything failed. The copy of `results.json` in the
repository is the last full run that was committed.

## What is evaluated

| Name | Kind | Question | It passes when | The script behind it |
|---|---|---|---|---|
| `tests` | correctness | Do compiled programs behave like CPython? | Every test program prints what CPython prints, exits the same way and frees its memory | [`tests/run.py`](../tests/run.py) |
| `accelerator` | correctness | Do compiled functions called from CPython give the same answers? | Every call returns or raises what the Python function does, and nothing leaks | [`tests/accel/run.py`](../tests/accel/run.py) |
| `frameworks` | correctness | Do Flask, Django and FastAPI apps work as one binary? | Each binary prints what `python app.py` prints, and the Flask app's functions were compiled | [`demos/`](../demos) |
| `conformance` | coverage | How much of Python compiles? | Always (it reports counts): statement kinds, expression kinds, standard library files | [`tests/conformance.py`](../tests/conformance.py) |
| `cpython` | coverage | How does PArty do on CPython's own test suite? | A PArty binary (built with `--hybrid`) runs 75 of CPython's language test modules and reports the same tests run and failed as python; also reports what share of the statements and expressions in CPython's library are of kinds PArty compiles to assembly | [`tests/cpython/suite.py`](../tests/cpython/suite.py) |
| `bench` | speed | How much faster are compiled programs? | All 13 benchmarks run and print what CPython prints; reports each speedup and their geometric mean | [`bench/run.py`](../bench/run.py) |
| `paper` | speed | The same, on a research paper's experiments | The binary prints the same numbers as CPython; reports the speedup | [`demos/artem-paper/measure.py`](../demos/artem-paper/measure.py) |
| `shop` | speed | Does compiling the hot functions speed up a real service? | The service answers over HTTP in both forms; reports the report endpoint's time | [`demos/shop/measure.py`](../demos/shop/measure.py) |

`frameworks` and `shop` need the web frameworks. They use the virtual
environment in `demos/.venv`; `--setup` (or `demos/run.sh`) makes it. Without
it they are reported as skipped, not as failed.

Timings move a few percent from run to run (the benchmark mean has come out
between 8.2x and 8.3x on the same machine). Speed is measured against the Python that runs the script, so
`/opt/homebrew/bin/python3.14 evals/run.py` measures against that one.

## Reading the results

`results.json` has one entry per evaluation: `status` (`pass`, `fail` or
`skipped`), a one-line `headline`, how long it took, and its numbers (for
`bench`, the speedup of every benchmark). The write-ups are in
[`docs/performance.md`](../docs/performance.md) and
[`docs/conversion.md`](../docs/conversion.md).
