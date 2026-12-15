#!/usr/bin/env python3
"""Runs every project here on plain Python and boosted (`python -m party.boost`:
Python, with Party compiling the project's own modules as they are imported),
on every Python and framework version listed below, and writes what happened
to RESULTS.md.

    python3 demos/projects/matrix.py                    everything
    python3 demos/projects/matrix.py --only django      projects whose name contains "django"
    python3 demos/projects/matrix.py --python 3.14      one Python
    python3 demos/projects/matrix.py --list             what would run

For each cell it makes a virtual environment under demos/projects/.venvs/,
installs the project's packages into it with pip, and runs the project twice:
once as `python file args`, once as `python -m party.boost file args` with
this repository's Party on PYTHONPATH. A cell passes when both runs give the
same answers. Nothing here is a benchmark of the frameworks: the times show
what Party did to the project's own plain-Python functions, inside the real
program.
"""
import argparse
import concurrent.futures
import glob
import hashlib
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))       # the repository: the folder that holds the party package
VENVS = os.path.join(HERE, ".venvs")

# name, folder, the file Mode would run, how it is checked, and the packages for each variant
PROJECTS = [
    dict(name="Django", folder="django_shop", file="manage.py", args=["runserver", "{port}"], kind="server",
         get=["/cards?count=60000", "/prices?largest=1500"], pythons=["3.12", "3.13", "3.14", "3.15"],
         variants={"Django 4.2": ["django~=4.2.0"], "Django 5.2": ["django~=5.2.0"], "Django 6": ["django>=6.0,<7"]},
         note="runserver, with Django's reloader: the server is a child process of the one Mode starts"),
    dict(name="FastAPI", folder="fastapi_scores", file="main.py", args=["{port}"], kind="server",
         get=["/score?steps=200000&seed=7&window=50"], pythons=["3.12", "3.13", "3.14", "3.15"],
         variants={"FastAPI (latest)": ["fastapi", "uvicorn"], "FastAPI 0.110": ["fastapi==0.110.*", "uvicorn"]},
         note="uvicorn, one process"),
    dict(name="FastAPI, 2 workers", folder="fastapi_scores", file="main.py", args=["{port}", "2"], kind="server",
         get=["/score?steps=200000&seed=7&window=50"], pythons=["3.12", "3.14"],
         variants={"FastAPI (latest)": ["fastapi", "uvicorn"]},
         note="uvicorn with two worker processes, each a new Python that imports the app for itself"),
    dict(name="Flask", folder="flask_text", file="app.py", args=["{port}"], kind="server",
         get=["/suggest?word=partymode", "/suggest?word=assembly"], pythons=["3.12", "3.13", "3.14", "3.15"],
         variants={"Flask (latest)": ["flask"], "Flask 2.3": ["flask==2.3.*"]},
         note="Flask's own development server"),
    dict(name="PyTorch", folder="torch_train", file="train.py", args=["320", "240", "30"], kind="script",
         pythons=["3.12", "3.13", "3.14", "3.15"], variants={"PyTorch (latest)": ["torch"]},
         note="plain-Python loops make the data, PyTorch trains on it"),
    dict(name="NumPy pipeline", folder="numpy_pipeline", file="pipeline.py", args=["--rows", "2000000"], kind="script",
         pythons=["3.12", "3.13", "3.14", "3.15"], variants={"NumPy (latest)": ["numpy"], "NumPy 1.26": ["numpy==1.26.*"]},
         note="a command-line program with argparse"),
    dict(name="scikit-learn report", folder="sklearn_report", file="report.py", args=["200000"], kind="script",
         pythons=["3.12", "3.13", "3.14", "3.15"], variants={"scikit-learn (latest)": ["scikit-learn"]},
         note="scikit-learn trains and predicts; loops over its arrays make the report"),
    dict(name="PyTorch scoring", folder="torch_wer", file="score.py", args=["300", "600"], kind="script",
         pythons=["3.14", "3.15"], variants={"PyTorch (latest)": ["torch", "numpy"]},
         note="PyTorch predicts; loops over arrays of token ids count the errors"),
    dict(name="NumPy Q-learning", folder="numpy_qlearning", file="train.py", args=["60000", "24"], kind="script",
         pythons=["3.12", "3.13", "3.14", "3.15"], variants={"NumPy (latest)": ["numpy"], "NumPy 1.26": ["numpy==1.26.*"]},
         note="reinforcement learning as loops over NumPy arrays"),
    dict(name="MLX character model", folder="mlx_chars", file="train.py", args=["1500000", "300"], kind="script",
         pythons=["3.12", "3.13", "3.14", "3.15"], variants={"MLX (latest)": ["mlx", "numpy"]},
         note="loops that fill NumPy arrays make the training rows; MLX trains on them"),
    dict(name="Transformers decoding", folder="hf_decode", file="run.py", args=["48", "24", "400"], kind="script",
         pythons=["3.14", "3.15"], variants={"transformers (latest)": ["transformers", "torch", "numpy"]},
         note="Hugging Face models hand back float32 arrays; loops over them sample, tag and align"),
    dict(name="Models as classes", folder="class_models", file="train.py", args=["30000", "120", "20000"], kind="script",
         pythons=["3.12", "3.13", "3.14", "3.15"], variants={"NumPy (latest)": ["numpy"]},
         note="k-means, a particle swarm and a Q-learning agent, each a class: their methods are compiled when first called"),
    dict(name="Worker pool", folder="workers", file="main.py", args=["3000000", "4"], kind="script",
         pythons=["3.10", "3.11", "3.12", "3.13", "3.14", "3.15"], variants={"standard library": []},
         note="multiprocessing with spawned workers: every worker is a new Python process that imports the module for itself"),
]


def interpreters():
    """Every Python 3.x on this machine that can be found, newest patch of each: {"3.14": path}."""
    found = {}
    places = glob.glob("/opt/homebrew/bin/python3.[0-9]*") + glob.glob("/usr/local/bin/python3.[0-9]*") + glob.glob(os.path.expanduser("~/.pyenv/versions/3.*/bin/python"))
    for path in places:
        if path.endswith("-config") or "intel64" in path:
            continue
        try:
            out = subprocess.run([path, "-c", "import sys, platform; print('%d.%d.%d' % sys.version_info[:3], platform.machine())"],
                                 capture_output=True, text=True, timeout=20).stdout.split()
        except (OSError, subprocess.TimeoutExpired):
            continue
        if len(out) != 2 or out[1] != "arm64":
            continue
        full = tuple(int(n) for n in out[0].split("."))
        key = "%d.%d" % full[:2]
        if key not in found or full > found[key][0]:
            found[key] = (full, path)
    return {key: (".".join(map(str, full)), path) for key, (full, path) in found.items()}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def venv_for(base, key, packages):
    """A virtual environment with the packages in it; made once and kept. Returns (python, versions, error)."""
    tag = hashlib.sha256("\n".join(packages).encode()).hexdigest()[:8]
    folder = os.path.join(VENVS, f"py{key}-{tag}")
    python = os.path.join(folder, "bin", "python")
    marker = os.path.join(folder, "installed.json")
    if os.path.isfile(marker):
        with open(marker) as f:
            return python, json.load(f), None
    if not packages:
        return base, {}, None
    made = subprocess.run([base, "-m", "venv", folder], capture_output=True, text=True)
    if made.returncode != 0:
        return None, {}, "could not make a virtual environment: " + (made.stderr.strip().splitlines() or ["?"])[-1]
    pip = subprocess.run([python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--only-binary", ":all:", *packages],
                         capture_output=True, text=True, timeout=1800)
    if pip.returncode != 0:
        lines = [l for l in pip.stderr.strip().splitlines() if l.strip() and not l.startswith("[notice]")]
        return None, {}, "pip could not install " + " ".join(packages) + ": " + (lines[-1][:200] if lines else "no reason given")
    names = [p.split("=")[0].split(">")[0].split("<")[0].split("~")[0] for p in packages]
    shown = subprocess.run([python, "-c", "import importlib.metadata as m, json, sys; print(json.dumps({n: m.version(n) for n in sys.argv[1:]}))", *names],
                           capture_output=True, text=True)
    versions = json.loads(shown.stdout) if shown.returncode == 0 else {}
    with open(marker, "w") as f:
        json.dump(versions, f)
    return python, versions, None


def environment(boosted, party):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PARTY_BOOST", "VIRTUAL_ENV", "PYTHONHOME")}
    env["PYTHONUNBUFFERED"] = "1"
    if boosted:
        env["PYTHONPATH"] = party       # so that `-m party.boost` finds Party; it sets up the rest itself
    return env


def command(python, spec, args, boosted):
    return [python, *(["-m", "party.boost"] if boosted else []), spec["file"], *args]


def end(process):
    """Ends a program and everything it started."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError):
            break
        try:
            process.wait(timeout=5)
            break
        except subprocess.TimeoutExpired:
            continue


def fetch(port, path, timeout=120):
    began = time.perf_counter()
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as reply:
        body = reply.read().decode()
        return reply.status, body, time.perf_counter() - began


def run_server(python, project, spec, env, log_path, boosted):
    """Starts the server, asks each address four times, and stops it. Returns {answers, seconds, log} or {error, log}."""
    port = free_port()
    args = [a.replace("{port}", str(port)) for a in spec["args"]]
    with open(log_path, "w") as log:
        process = subprocess.Popen(command(python, spec, args, boosted), cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.time() + 90
        while True:
            if process.poll() is not None:
                return {"error": f"the server ended at once with exit code {process.returncode}"}
            try:
                fetch(port, "/", timeout=5)
                break
            except Exception:
                if time.time() > deadline:
                    return {"error": "the server did not answer within 90 seconds"}
                time.sleep(0.2)
        answers, times = {}, []
        for path in spec["get"]:
            fetch(port, path)                       # the first call may still be importing or compiling: not timed
            bodies, each = set(), []
            for _ in range(3):
                status, body, seconds = fetch(port, path)
                bodies.add((status, body))
                each.append(seconds)
            if len(bodies) != 1:
                return {"error": f"{path} gave different answers to the same question"}
            answers[path] = list(bodies)[0]
            times.append(statistics.median(each))
        return {"answers": answers, "seconds": sum(times)}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        end(process)


def run_script(python, project, spec, env, log_path, boosted):
    began = time.perf_counter()
    try:
        done = subprocess.run(command(python, spec, spec["args"], boosted), cwd=project, env=env, capture_output=True, text=True, timeout=900, start_new_session=True)
    except subprocess.TimeoutExpired:
        return {"error": "the program did not end within 15 minutes"}
    seconds = time.perf_counter() - began
    with open(log_path, "w") as log:
        log.write(done.stdout + done.stderr)
    if done.returncode != 0:
        return {"error": f"exit code {done.returncode}: " + (done.stderr.strip().splitlines() or ["no message"])[-1][:200]}
    return {"answers": {"stdout": done.stdout}, "seconds": seconds}


def reports(log_path):
    """What Party said it compiled: {"catalog/pricing.py": ["count_valid", ...]} and what it left. A
    function over NumPy arrays is reported when it is first called, with the arrays it was compiled for."""
    compiled, left = {}, {}
    try:
        with open(log_path) as f:
            for line in f:
                if not line.startswith("[party] "):
                    continue
                module, _, rest = line[8:].strip().partition(": ")
                if rest.startswith("compiled "):
                    what = rest[9:].rsplit(" (", 1)[0]
                    names = [what.split(" for ")[0]] if " for " in what else what.split(", ")
                    compiled[module] = sorted(set(compiled.get(module, [])) | set(names))
                else:
                    left[module] = rest
    except OSError:
        pass
    return compiled, left


def timed(run, python, project, spec, env, log_path, boosted):
    """One run of a server (it takes its own medians); for a program three runs, and the one with the middle time."""
    if spec["kind"] != "script":
        return run(python, project, spec, env, log_path, boosted)
    runs = []
    for _ in range(3):
        one = run(python, project, spec, env, log_path, boosted)
        if "error" in one:
            return one
        if runs and one["answers"] != runs[0]["answers"]:
            return {"error": "it printed something else on a second run"}
        runs.append(one)
    return sorted(runs, key=lambda r: r["seconds"])[1]


def cell(spec, variant, packages, key, version, base, party, logs):
    row = {"project": spec["name"], "variant": variant, "python": version, "status": "", "detail": "", "plain": None, "boosted": None, "compiled": {}, "versions": {}}
    python, versions, problem = venv_for(base, key, packages)
    row["versions"] = versions
    if problem:
        row.update(status="not installed", detail=problem)
        return row
    project = os.path.join(HERE, spec["folder"])
    run = run_server if spec["kind"] == "server" else run_script
    tag = f"{spec['folder']}-{variant}-py{key}".replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
    plain_log, boosted_log = os.path.join(logs, tag + "-plain.log"), os.path.join(logs, tag + "-boosted.log")
    if spec["kind"] == "script":
        # A program is run once before the runs that are timed, plain and boosted alike: the first run of anything
        # also fills Python's own caches, and the first boosted run compiles the project (which is then kept).
        # Then three runs each, and the middle time: one run of a program that imports a framework can be a
        # quarter slower than the next for no reason of its own.
        run(python, project, spec, environment(False, party), plain_log, False)
    plain = timed(run, python, project, spec, environment(False, party), plain_log, False)
    if "error" in plain:
        row.update(status="does not run", detail="on plain Python, before Party is involved: " + plain["error"])
        return row
    if spec["kind"] == "script":
        run(python, project, spec, environment(True, party), boosted_log, True)
    boosted = timed(run, python, project, spec, environment(True, party), boosted_log, True)
    row["compiled"], left = reports(boosted_log)
    row["plain"] = plain["seconds"]
    if "error" in boosted:
        row.update(status="FAILS boosted", detail=boosted["error"])
        return row
    row["boosted"] = boosted["seconds"]
    if plain["answers"] != boosted["answers"]:
        first = next(k for k in plain["answers"] if plain["answers"][k] != boosted["answers"].get(k))
        row.update(status="DIFFERENT ANSWER", detail=f"{first}: plain {str(plain['answers'][first])[:120]!r}, boosted {str(boosted['answers'].get(first))[:120]!r}")
    elif row["compiled"]:
        row["status"] = "same answers"
    else:
        why = "; ".join(f"{m}: {r}" for m, r in left.items()) or "Party compiled nothing on this Python"
        row.update(status="same answers, nothing compiled", detail=why)
    return row


def seconds(value):
    if value is None:
        return ""
    return f"{value * 1000:.0f} ms" if value < 1 else f"{value:.2f} s"


def write(rows, pythons, party_version, path):
    ok = sum(r["status"] == "same answers" for r in rows)
    lines = ["# Results", "",
             f"`python3 demos/projects/matrix.py`, {time.strftime('%Y-%m-%d')}, Party {party_version}, on {os.uname().machine} macOS {os.popen('sw_vers -productVersion').read().strip()}.", "",
             "Each row is one project on one Python with one version of its framework, run twice: on plain Python, and boosted "
             "(`python -m party.boost`: Python, with Party compiling the project's own modules as they are imported). \"Same answers\" means every reply "
             "of the server, or everything the program printed, was identical in the two runs.", "",
             f"**{ok} of {len(rows)} cells ran boosted with the same answers and something compiled.** "
             + "; ".join(f"{n} {s}" for s, n in sorted({s: sum(r['status'] == s for r in rows) for s in {r['status'] for r in rows} if s != 'same answers'}.items())) + ".", "",
             "For servers the time is for the requests listed in `matrix.py` (median of three each, after a first call); for "
             "programs it is the whole run, start to exit, imports included: the middle time of three runs, after one run "
             "that is not timed, plain and boosted alike (Python fills its caches on a first run, and Party compiles a "
             "module the first time it is imported and keeps the result).", "",
             "Pythons used: " + ", ".join(f"{v[0]} (`{v[1]}`)" for _, v in sorted(pythons.items())) + ".", ""]
    for name in dict.fromkeys(r["project"] for r in rows):
        mine = [r for r in rows if r["project"] == name]
        spec = next(s for s in PROJECTS if s["name"] == name)
        lines += [f"## {name}", "", f"`{spec['folder']}/`: {spec['note']}.", "",
                  "| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |", "|---|---|---:|---:|---:|---|---|"]
        for r in mine:
            shown = ", ".join(f"{n} {v}" for n, v in r["versions"].items()) or r["variant"]
            faster = f"{r['plain'] / r['boosted']:.1f}×" if r["plain"] and r["boosted"] else ""
            compiled = "; ".join(f"`{m}`: {', '.join(fs)}" for m, fs in r["compiled"].items())
            result = r["status"] + (f". {r['detail']}" if r["detail"] else "")
            lines.append(f"| {shown} | {r['python']} | {seconds(r['plain'])} | {seconds(r['boosted'])} | {faster} | {result} | {compiled} |")
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", default="", help="run the projects whose name contains this")
    parser.add_argument("--python", default="", help="run on this Python only, for example 3.14")
    parser.add_argument("--party", default=ROOT, help="the folder that holds the party package (default: this repository)")
    parser.add_argument("--list", action="store_true", help="say what would run and stop")
    parser.add_argument("--out", default=os.path.join(HERE, "RESULTS.md"))
    args = parser.parse_args()
    party = os.path.abspath(args.party)
    if not os.path.isfile(os.path.join(party, "party", "__init__.py")):
        sys.exit(f"there is no party package in {party}: say where it is with --party")
    with open(os.path.join(party, "party", "__init__.py")) as f:
        party_version = next((l.split('"')[1] for l in f if l.startswith("__version__")), "?")
    pythons = interpreters()
    cells = []
    for spec in PROJECTS:
        if args.only.lower() not in spec["name"].lower():
            continue
        for variant, packages in spec["variants"].items():
            for key in spec["pythons"]:
                if args.python and key != args.python:
                    continue
                cells.append((spec, variant, packages, key))
    missing = sorted({key for _, _, _, key in cells if key not in pythons})
    if args.list:
        for spec, variant, packages, key in cells:
            print(f"{spec['name']:20} {variant:18} Python {key:5} {'(not on this machine)' if key not in pythons else pythons[key][1]}")
        return
    if missing:
        print("not on this machine, left out:", ", ".join("Python " + m for m in missing))
    cells = [c for c in cells if c[3] in pythons]
    os.makedirs(VENVS, exist_ok=True)
    logs = os.path.join(VENVS, "logs")
    os.makedirs(logs, exist_ok=True)
    # the environments first, several at a time: installing is most of the waiting
    wanted = {(key, tuple(packages)) for _, _, packages, key in cells if packages}
    print(f"{len(cells)} cells; making {len(wanted)} virtual environments...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda w: venv_for(pythons[w[0]][1], w[0], list(w[1])), sorted(wanted)))
    rows = []
    for spec, variant, packages, key in cells:        # one at a time, so the times are not each other's noise
        row = cell(spec, variant, packages, key, pythons[key][0], pythons[key][1], party, logs)
        rows.append(row)
        faster = f"{row['plain'] / row['boosted']:.1f}x" if row["plain"] and row["boosted"] else ""
        print(f"{spec['name']:20} {variant:18} {row['python']:8} {row['status']:32} {seconds(row['plain']):>9} {seconds(row['boosted']):>9} {faster:>7}  {row['detail'][:110]}", flush=True)
        with open(os.path.join(HERE, "results.json"), "w") as f:
            json.dump(rows, f, indent=1)
    used = {k: v for k, v in pythons.items() if any(c[3] == k for c in cells)}
    if not args.only and not args.python:
        write(rows, used, party_version, args.out)
        print("wrote", args.out)
    bad = [r for r in rows if r["status"] in ("FAILS boosted", "DIFFERENT ANSWER")]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
