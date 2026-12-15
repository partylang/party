#!/usr/bin/env python3
"""Speed of the Django site and the FastAPI service here, on plain Python and
boosted (`python -m party.boost`), over real HTTP.

    python3 demos/projects/measure.py                   both, on the Python that runs this
    python3 demos/projects/measure.py --python 3.14     on another Python
    python3 demos/projects/measure.py --only django     one of them

Each server is started boosted with nothing compiled yet (to see what the
first start costs), then on plain Python and boosted again, side by side.
Every address is asked many times on one open connection, the two servers in
turns, and the computing ones by 8 clients at once. Both servers must give
the same answers, or this stops.

The virtual environments are the ones matrix.py makes, under .venvs/.
"""
import argparse
import concurrent.futures
import http.client
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import matrix

HERE = os.path.dirname(os.path.abspath(__file__))

# what is started, and the addresses asked: (path, what answering it takes, whether Party has anything to compile in it)
CASES = [
    dict(name="Django", folder="django_shop", file="manage.py", args=["runserver", "{port}"], packages=["django>=6.0,<7"],
         server="runserver", paths=[("/", "routing and a JSON reply", False),
                                    ("/cards?count=60000", "checks 60,000 card numbers", True),
                                    ("/prices?largest=1500", "prices 1,500 order sizes", True)]),
    dict(name="FastAPI", folder="fastapi_scores", file="main.py", args=["{port}"], packages=["fastapi", "uvicorn"],
         server="uvicorn, one process", paths=[("/", "routing and a JSON reply", False),
                                               ("/score?steps=200000&seed=7&window=50", "a 200,000-step walk, averaged and scored", True)]),
]


class Client:
    """One open connection, opened again if the server closes it."""

    def __init__(self, port):
        self.port, self.conn = port, None

    def get(self, path):
        """(status, body, milliseconds)."""
        for attempt in (0, 1):
            if self.conn is None:
                self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
            began = time.perf_counter()
            try:
                self.conn.request("GET", path)
                reply = self.conn.getresponse()
                body = reply.read().decode()
                return reply.status, body, (time.perf_counter() - began) * 1000
            except (http.client.HTTPException, OSError):
                self.close()
                if attempt:
                    raise

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None


def samples(client, path, least=30, most=400, budget=3.0):
    """Asks until there are `most` answers or `budget` seconds have gone, and at least `least` times."""
    times, bodies, began = [], set(), time.perf_counter()
    while len(times) < least or (len(times) < most and time.perf_counter() - began < budget):
        status, body, ms = client.get(path)
        bodies.add((status, body))
        times.append(ms)
    if len(bodies) != 1:
        raise SystemExit(f"{path} gave different answers to the same question")
    return times, bodies.pop()


def together(port, path, clients=8, budget=3.0):
    """Answers per second with several clients asking at once."""
    def worker(_):
        client, done = Client(port), 0
        while time.perf_counter() < until:
            client.get(path)
            done += 1
        client.close()
        return done
    began = time.perf_counter()
    until = began + budget
    with concurrent.futures.ThreadPoolExecutor(clients) as pool:
        done = sum(pool.map(worker, range(clients)))
    return done / (time.perf_counter() - began)


def memory(process):
    """Megabytes in use by the server and the processes it started."""
    listed = subprocess.run(["ps", "-axo", "pgid=,rss="], capture_output=True, text=True).stdout
    return sum(int(rss) for pgid, rss in (line.split() for line in listed.splitlines() if line.strip()) if int(pgid) == process.pid) / 1024


def serve(python, case, env, log_path, boosted):
    """Starts the server and waits for its first answer. Returns (process, port, seconds until it answered)."""
    port = matrix.free_port()
    args = [a.replace("{port}", str(port)) for a in case["args"]]
    began = time.perf_counter()
    with open(log_path, "w") as log:
        process = subprocess.Popen(matrix.command(python, case, args, boosted), cwd=os.path.join(HERE, case["folder"]), env=env,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    client = Client(port)
    while True:
        if process.poll() is not None:
            raise SystemExit(f"{case['name']}: the server ended at once; see {log_path}")
        try:
            client.get("/")
            client.close()
            return process, port, time.perf_counter() - began
        except (http.client.HTTPException, OSError):
            if time.perf_counter() - began > 90:
                matrix.end(process)
                raise SystemExit(f"{case['name']}: the server did not answer within 90 seconds; see {log_path}")
            time.sleep(0.02)


def measure(case, plain, boosted):
    """Asks both running servers the same things, in turns so that neither gets the quieter moments of the machine.
    Each is (process, port). Returns what each did: {"paths": {path: {median, asked, answer, together}}, "memory"}."""
    sides = {"plain": plain, "boosted": boosted}
    clients = {side: Client(port) for side, (_, port) in sides.items()}
    out = {side: {"paths": {}} for side in sides}
    for path, _, computes in case["paths"]:
        times, answers = {side: [] for side in sides}, {}
        for side in sides:
            clients[side].get(path)                             # the first call is not timed
        for side in ("plain", "boosted", "boosted", "plain") * 2:
            more, answers[side] = samples(clients[side], path, least=8, most=100, budget=0.75)
            times[side] += more
        for side, (_, port) in sides.items():
            out[side]["paths"][path] = {"median": statistics.median(times[side]), "asked": len(times[side]), "answer": answers[side],
                                        "together": together(port, path) if computes else None}
    for side, (process, _) in sides.items():
        clients[side].close()
        out[side]["memory"] = memory(process)
    return out


def one(case, key, version, base, party, logs):
    python, versions, problem = matrix.venv_for(base, key, case["packages"])
    if problem:
        raise SystemExit(f"{case['name']}: {problem}")
    tag = os.path.join(logs, f"measure-{case['folder']}-py{key}")
    running = []
    with tempfile.TemporaryDirectory() as cache:
        env = dict(matrix.environment(True, party), PARTY_BOOST_CACHE=cache)
        try:
            process, _, first = serve(python, case, env, tag + "-first.log", True)      # compiles; only the start is timed
            matrix.end(process)
            running.append(serve(python, case, matrix.environment(False, party), tag + "-plain.log", False))
            running.append(serve(python, case, env, tag + "-boosted.log", True))
            (plain, boosted), starts = [r[:2] for r in running], [r[2] for r in running]
            did = measure(case, plain, boosted)
        finally:
            for process, _, _ in running:
                matrix.end(process)
    compiled, _ = matrix.reports(tag + "-first.log")
    for side, startup in zip(("plain", "boosted"), starts):
        did[side]["startup"] = startup
    for path, _, _ in case["paths"]:
        if did["plain"]["paths"][path]["answer"] != did["boosted"]["paths"][path]["answer"]:
            raise SystemExit(f"{case['name']} {path}: plain Python and the boosted server gave different answers")
    return {"name": case["name"], "server": case["server"], "python": version, "versions": versions, "compiled": compiled,
            "first_start": first, "plain": did["plain"], "boosted": did["boosted"],
            "paths": [{"path": p, "what": what, "computes": c} for p, what, c in case["paths"]]}


def show(result):
    plain, boosted = result["plain"], result["boosted"]
    packages = ", ".join(f"{n} {v}" for n, v in result["versions"].items())
    print(f"\n{result['name']} ({packages}; {result['server']}) on Python {result['python']}")
    print("  compiled to assembly: " + "; ".join(f"{m}: {', '.join(f)}" for m, f in result["compiled"].items()))
    print(f"  {'address':40} {'plain Python':>13} {'boosted':>11} {'faster':>8}")
    for entry in result["paths"]:
        a, b = plain["paths"][entry["path"]], boosted["paths"][entry["path"]]
        print(f"  {entry['path']:40} {a['median']:10.2f} ms {b['median']:8.2f} ms {a['median'] / b['median']:7.1f}x")
    for entry in result["paths"]:
        a, b = plain["paths"][entry["path"]], boosted["paths"][entry["path"]]
        if entry["computes"]:
            print(f"  {entry['path'] + ', 8 clients at once':40} {a['together']:9.1f} /s {b['together']:8.1f} /s {b['together'] / a['together']:7.1f}x")
    print(f"  {'first answer after starting':40} {plain['startup']:11.2f} s {boosted['startup']:9.2f} s")
    print(f"  {'the same, the first time (compiling)':40} {'':13} {result['first_start']:9.2f} s")
    print(f"  {'memory in use at the end':40} {plain['memory']:10.0f} MB {boosted['memory']:8.0f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", default="", help="measure the one whose name contains this")
    parser.add_argument("--python", default="%d.%d" % sys.version_info[:2], help="the Python to measure on, for example 3.14")
    parser.add_argument("--party", default=matrix.ROOT, help="the folder that holds the party package (default: this repository)")
    parser.add_argument("--json", default="", help="also write the numbers to this file")
    options = parser.parse_args()
    found = matrix.interpreters()
    if options.python not in found:
        raise SystemExit(f"no Python {options.python} on this machine; found: {', '.join(sorted(found))}")
    version, base = found[options.python]
    logs = os.path.join(matrix.VENVS, "logs")
    os.makedirs(logs, exist_ok=True)
    results = []
    for case in CASES:
        if options.only.lower() in case["name"].lower():
            results.append(one(case, options.python, version, base, options.party, logs))
            show(results[-1])
    if options.json:
        for result in results:          # the answers were compared above; the file keeps the numbers
            for side in ("plain", "boosted"):
                for entry in result[side]["paths"].values():
                    del entry["answer"]
        with open(options.json, "w") as f:
            json.dump(results, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
