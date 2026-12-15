#!/usr/bin/env python3
"""The Party playground: run any Python program under CPython and as a Party
binary, side by side, and see both times.

    python3 demos/playground/server.py            # then open http://127.0.0.1:8777
    python3 demos/playground/server.py --port 9000

The page has an editor with examples. Run sends the code here; this builds it
with `party`, then the browser asks for the two runs at once and shows each
as it finishes: time, peak memory, and whether both printed the same.

It runs whatever code it is sent, as you, on this machine. It listens on this
machine only (127.0.0.1) unless you pass --host, and you should not do that on
a network you do not trust. Plain Python, no dependencies.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LIMIT_SECONDS = 60          # a run that takes longer is stopped
LIMIT_OUTPUT = 200_000      # characters of output kept
LIMIT_CODE = 200_000
WORK = tempfile.mkdtemp(prefix="party-playground-")
builds = {}                 # id -> {"dir", "source", "binary", ...}
lock = threading.Lock()

STARTERS = ["collatz", "fib", "shapes", "nbody", "matrix", "queens", "sieve", "comprehensions", "strings", "dicts"]


def examples():
    """The benchmark programs of the repository, and a few that show newer features."""
    found = []
    for name in STARTERS:
        path = os.path.join(ROOT, "bench", name + ".py")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                code = f.read()
            what = code.split('"""')[1].strip().split("\n")[0] if '"""' in code else name
            found.append({"name": name, "what": what, "code": code})
    paper = os.path.join(ROOT, "demos", "artem-paper", "vmg.py")
    if os.path.exists(paper):       # a whole research experiment: about half a minute under CPython
        with open(paper, encoding="utf-8") as f:
            found.append({"name": "paper_vmg", "code": f.read(),
                          "what": "The experiments of the paper Guidance as Variance Matching (takes CPython about 30 s)"})
    for path in sorted(glob.glob(os.path.join(HERE, "examples", "*.py"))):
        with open(path, encoding="utf-8") as f:
            code = f.read()
        what = code.split('"""')[1].strip().split("\n")[0] if '"""' in code else ""
        found.append({"name": os.path.basename(path)[:-3], "what": what, "code": code})
    return found


def build(code):
    """Write the program to a folder of its own and build it with party."""
    key = hashlib.sha256(code.encode()).hexdigest()[:16]
    with lock:
        if key in builds:
            return dict(builds[key], cached=True)
    folder = os.path.join(WORK, key)
    os.makedirs(folder, exist_ok=True)
    source, binary = os.path.join(folder, "program.py"), os.path.join(folder, "program")
    with open(source, "w", encoding="utf-8") as f:
        f.write(code)
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    start = time.perf_counter()
    done = subprocess.run([sys.executable, "-m", "party", source, "-o", binary], capture_output=True, text=True,
                          env=env, cwd=folder, timeout=LIMIT_SECONDS)
    seconds = time.perf_counter() - start
    notes = done.stderr.replace(folder + os.sep, "").strip()
    info = {"id": key, "ok": done.returncode == 0 and os.path.exists(binary), "build_seconds": round(seconds, 3),
            "notes": notes[-4000:], "cached": False}
    if info["ok"]:
        # party says so when the program could not be compiled whole and runs on the Python inside the binary
        info["mode"] = "hybrid" if "this binary will run on CPython" in done.stderr else "assembly"
        info["binary_kb"] = os.path.getsize(binary) // 1024
        if info["mode"] == "hybrid" and "compiled to assembly inside it" in done.stderr:
            info["compiled_functions"] = done.stderr.split("the argument types fit:")[-1].strip().split("\n")[0]
        try:    # macOS checks a new binary the first time it starts: let that happen now, not in the timed run
            subprocess.run([binary], capture_output=True, timeout=1.0, cwd=folder, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            pass
    with lock:
        builds[key] = dict(info, dir=folder, source=source, binary=binary)
    return info


def run(key, engine):
    """Run one build under one engine; the time is the whole process, measured here."""
    with lock:
        entry = builds.get(key)
    if entry is None:
        return {"ok": False, "error": "this program is not built here any more: press Run again"}
    cmd = [entry["binary"]] if engine == "party" else [sys.executable, entry["source"]]
    start = time.perf_counter()
    try:
        done = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True, cwd=entry["dir"],
                              timeout=LIMIT_SECONDS, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return {"ok": False, "engine": engine, "seconds": LIMIT_SECONDS,
                "error": f"stopped after {LIMIT_SECONDS} seconds"}
    seconds = time.perf_counter() - start
    errors, memory = [], 0.0
    for line in done.stderr.splitlines():       # /usr/bin/time -l adds its report at the end of stderr
        words = line.split()
        if "maximum resident set size" in line and words and words[0].isdigit():
            memory = int(words[0]) / (1024 * 1024)
        elif (len(words) >= 2 and words[1] == "real") or (len(words) > 1 and words[0].isdigit() and line.startswith(" ")):
            continue        # the other lines of that report
        else:
            errors.append(line)
    return {"ok": True, "engine": engine, "seconds": round(seconds, 4), "memory_mb": round(memory, 1),
            "exit": done.returncode, "stdout": done.stdout[:LIMIT_OUTPUT],
            "stderr": "\n".join(errors).replace(entry["dir"] + os.sep, "")[:LIMIT_OUTPUT],
            "digest": hashlib.sha256(done.stdout.encode()).hexdigest()[:12]}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "page.html"), "rb") as f:
                self.reply(200, f.read(), "text/html")
        elif self.path == "/icon.svg":      # the Party icon: the flat one, for the tab and the small picture in the heading
            with open(os.path.join(ROOT, "docs", "assets", "icon-flat.svg"), "rb") as f:
                self.reply(200, f.read(), "image/svg+xml")
        elif self.path == "/api/examples":
            self.reply(200, {"examples": examples(), "python": sys.version.split()[0],
                             "limit_seconds": LIMIT_SECONDS})
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > LIMIT_CODE * 4:
                return self.reply(413, {"error": "that is too much code for the playground"})
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/build":
                code = body.get("code", "")
                if not isinstance(code, str) or not code.strip():
                    return self.reply(400, {"error": "there is no code to run"})
                return self.reply(200, build(code[:LIMIT_CODE]))
            if self.path == "/api/run":
                if body.get("engine") not in ("party", "python"):
                    return self.reply(400, {"error": "engine must be party or python"})
                return self.reply(200, run(str(body.get("id", "")), body["engine"]))
            self.reply(404, {"error": "not found"})
        except subprocess.TimeoutExpired:
            self.reply(200, {"ok": False, "notes": f"building took more than {LIMIT_SECONDS} seconds"})
        except (ValueError, KeyError) as e:
            self.reply(400, {"error": f"bad request: {e}"})

    def log_message(self, format, *args):       # one quiet line per request
        sys.stderr.write("  %s\n" % (format % args))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--host", default="127.0.0.1",
                    help="the address to listen on; anything but 127.0.0.1 lets other machines run code here")
    args = ap.parse_args()
    if shutil.which("cc") is None:
        sys.exit("playground: Party needs cc; install Apple's command line tools with `xcode-select --install`")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Party playground on http://{args.host}:{args.port}  (CPython {sys.version.split()[0]}; Ctrl-C stops it)")
    if args.host != "127.0.0.1":
        print("WARNING: other machines that can reach this address can run code on this one.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
