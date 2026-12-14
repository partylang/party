# Hybrid binaries

[Docs](README.md) · [Getting started](getting-started.md) · [Language](language.md) · [Library](standard-library.md) · [Hybrid](hybrid.md) · [Accelerator](accelerator.md) · [Performance](performance.md) · [How it works](how-it-works.md)

```
party --hybrid app.py
```

With `--hybrid`, a program that is inside [what PArty compiles](language.md)
is compiled to assembly as usual. One that is not (it imports Django, uses
generators, decorators ...) still becomes a binary: it carries the program's source and
runs it on CPython, which it links instead of compiling. `party` says which of
the two happened.

- Everything CPython runs, such a binary runs: `examples/web/` has a Django
  project (models, ORM, templates, routing) and a FastAPI app (pydantic
  validation) that work this way, both through their test clients and serving
  HTTP.
- `examples/service/` is a complete service built this way: a FastAPI app with
  a SQLite database, whose compute-heavy functions (`analytics.py`) are
  compiled by PArty and called through `party.accel` (see [Accelerator](accelerator.md)).
  From a virtual environment with `fastapi`, `uvicorn`, `httpx` and `party`
  installed: `party --hybrid examples/service/service.py -o shop`, then
  `./shop` for a walk-through of every endpoint or `./shop serve` to serve on
  port 8770. `python examples/service/measure.py` times every endpoint over
  HTTP, as plain Python and as the binary: the endpoints that only talk to
  the database answer in 0.3 to 0.5 ms either way, and the report endpoint
  takes 309 ms with its analytics in Python and 21 ms compiled.
- The program's own functions that only compute are compiled into the binary
  automatically, and `party` lists them. A function qualifies if it uses only
  its parameters, local variables, built-ins like `len` and `range`, `math`,
  module constants and other qualifying functions; does no I/O; has no `try`
  or `with`; and only reads the lists it is given. At run time the compiled
  version is used when the arguments have exactly the types it was compiled
  for (unannotated parameters: `int`). In every other case, and whenever the
  compiled version raises anything (an integer beyond 64 bits, for example),
  the Python function runs, so results do not change. Only functions in the
  main file are looked at, and only those with a loop or recursion are worth
  the switch; `--no-auto` turns this off. Everything else in the binary runs
  at the speed of `python app.py`.
- It is tied to the Python that ran `party`: it uses that interpreter's shared
  library, its standard library and its installed packages (run `party` from a
  virtual environment to use that environment). It is not a self-contained
  file you can copy to another machine.
- Only the main file is inside the binary. Other files of the project are
  imported from disk, as usual.
- Tools that restart the program by running `sys.executable`, such as Django's
  auto-reloader, start the real Python instead of the binary; use `runserver
  --noreload`.

## Measured

The shop service in `examples/service/` (FastAPI + SQLite), as plain Python and
as a hybrid binary, is in [Performance](performance.md#a-real-service).
