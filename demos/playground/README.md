# Playground

Run any Python program under CPython and as a PArty binary, side by side, in
the browser.

```
python3 demos/playground/server.py
```

Then open http://127.0.0.1:8777. Pick an example or write your own code and
press **Run both** (or ⌘ Enter). The page shows:

- both runs as they happen, on one time axis, and how many times faster the
  binary was;
- whether both printed the same output;
- how PArty built the program: all of it to assembly, or as a hybrid binary
  that runs on the Python inside it (with the functions it compiled);
- build time, binary size and peak memory of each run;
- what each one printed.

A link such as http://127.0.0.1:8777/#fib opens that example and runs it.

## What to know

- Times are whole-process wall-clock times measured by the server, one run
  each, with both runs going at the same time. They move a few percent from
  run to run; `python3 bench/run.py` is the careful measurement.
- A new binary is started once before the timed run, for at most a second,
  because macOS checks a binary the first time it starts.
- Each run is stopped after 60 seconds. Programs cannot read from the keyboard.
- **The server runs whatever code it is sent, as you, on this machine.** It
  listens on 127.0.0.1 only. `--host 0.0.0.0` lets other machines on the
  network use it, and run code on yours: only do that on a network you trust.
- PArty builds for Apple silicon Macs, so the server has to run on one.

The examples are ten of the benchmark programs in `bench/` and the files in
[`examples/`](examples), which show decorators, generators, `match` and a
program that needs the hybrid path. No dependencies: the server is Python's
own `http.server`.
