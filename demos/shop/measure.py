"""Speed measurements for the shop service, over real HTTP.

    python measure.py              # from a virtual environment with fastapi, uvicorn, httpx and party

It starts the service twice, once as `python service.py serve` and once as the
binary built by `party --hybrid`, fills each with the same 1200 orders, and
times every endpoint. The report endpoint is timed with its analytics in
Python and compiled by Party.
"""
import concurrent.futures
import http.client
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HOST, PORT = "127.0.0.1", 8770


def call(conn, method, path, body=None):
    """(status, milliseconds) of one request on an open connection."""
    payload = json.dumps(body) if body is not None else None
    headers = {"content-type": "application/json"} if body is not None else {}
    start = time.perf_counter()
    conn.request(method, path, body=payload, headers=headers)
    response = conn.getresponse()
    response.read()
    return response.status, (time.perf_counter() - start) * 1000


def timed(conn, method, path, count, body=None, expect=200):
    samples = []
    for _ in range(count):
        status, ms = call(conn, method, path, body)
        assert status == expect, (path, status)
        samples.append(ms)
    return samples


def line(label, samples):
    samples = sorted(samples)
    median = statistics.median(samples)
    p95 = samples[int(len(samples) * 0.95) - 1]
    print(f"  {label:44} {median:9.2f} ms {p95:9.2f} ms {1000 / statistics.mean(samples):10.0f} /s")
    return median


def together(path, threads, each):
    """Requests per second with several clients at once."""
    def worker(_):
        conn = http.client.HTTPConnection(HOST, PORT)
        timed(conn, "GET", path, each)
        conn.close()
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
        list(pool.map(worker, range(threads)))
    return threads * each / (time.perf_counter() - start)


def measure(label, command, tmp):
    env = dict(os.environ, SHOP_DB=os.path.join(tmp, label.split()[0] + ".db"))
    started = time.perf_counter()
    server = subprocess.Popen(command + ["serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    results = {}
    try:
        while True:     # wait for the first answer
            try:
                conn = http.client.HTTPConnection(HOST, PORT)
                call(conn, "GET", "/health")
                break
            except OSError:
                if server.poll() is not None or time.perf_counter() - started > 60:
                    raise SystemExit(f"{label}: the service did not start")
                time.sleep(0.02)
        results["startup"] = time.perf_counter() - started
        print(f"\n{label}: first answer after {results['startup']:.2f} s")
        print(f"  {'endpoint':44} {'median':>12} {'95% under':>12} {'throughput':>13}")
        state, creates = 12345, []
        for i in range(1200):   # the same made-up orders as service.py's own walk-through
            state = (state * 1103515245 + 12345) % 2147483648
            body = {"customer": ("ada", "grace", "linus")[i % 3], "item": f"item-{state % 97}", "cents": 100 + state % 9000}
            creates += timed(conn, "POST", "/orders", 1, body, expect=201)
        line("POST /orders (insert into SQLite)", creates)
        line("GET /health", timed(conn, "GET", "/health", 300))
        line("GET /orders/{id} (join)", timed(conn, "GET", "/orders/600", 300))
        line("GET /customers/ada/orders", timed(conn, "GET", "/customers/ada/orders?limit=5", 300))
        line("GET /stats (group by over 1200 orders)", timed(conn, "GET", "/stats", 300))
        results["python"] = line("GET report, analytics in Python",
                                 timed(conn, "GET", "/customers/grace/report?engine=python", 20))
        results["compiled"] = line("GET report, analytics compiled by Party",
                                   timed(conn, "GET", "/customers/grace/report?engine=compiled", 200))
        results["python x8"] = together("/customers/grace/report?engine=python", 8, 3)
        results["compiled x8"] = together("/customers/grace/report?engine=compiled", 8, 40)
        print(f"  8 clients at once on the report: {results['python x8']:.1f} /s in Python, "
              f"{results['compiled x8']:.1f} /s compiled")
        rss = subprocess.run(["ps", "-o", "rss=", "-p", str(server.pid)], capture_output=True, text=True).stdout
        results["memory"] = int(rss.strip() or 0) / 1024
        print(f"  memory in use at the end: {results['memory']:.0f} MB")
        conn.close()
    finally:
        server.terminate()
        server.wait()
    return results


def main():
    service = os.path.join(HERE, "service.py")
    with tempfile.TemporaryDirectory() as tmp:
        binary = os.path.join(tmp, "shop")
        build = subprocess.run([sys.executable, "-m", "party", "--hybrid", service, "-o", binary],
                               capture_output=True, text=True)
        if build.returncode:
            raise SystemExit("could not build the binary:\n" + build.stderr)
        plain = measure("python service.py", [sys.executable, service], tmp)
        built = measure("binary from party --hybrid", [binary], tmp)
    print("\nsummary")
    print(f"  report endpoint, Python analytics:   {built['python']:.1f} ms")
    print(f"  report endpoint, compiled analytics: {built['compiled']:.1f} ms "
          f"({built['python'] / built['compiled']:.1f}x faster)")
    print(f"  binary against plain python on the same report: {plain['compiled']:.1f} ms and {built['compiled']:.1f} ms")


if __name__ == "__main__":
    main()
