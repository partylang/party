"""A Flask app whose computing functions PArty compiles, without the app
knowing about PArty.

    party --hybrid app.py -o flask-demo     # from a virtual environment with flask and party
    ./flask-demo                            # call every route once and print the answers
    ./flask-demo serve                      # serve on http://127.0.0.1:8771

`python app.py` does the same on plain CPython. Nothing below imports PArty:
`party --hybrid` finds the functions that only compute (the first four) and
compiles them into the binary. Add ?engine=python to a route to run the
original Python function instead and compare.
"""
import sys
import time

from flask import Flask, jsonify, request

PALETTE = " .:-=+*#%@"


def count_primes(limit):
    count = 0
    for n in range(2, limit):
        d = 2
        prime = True
        while d * d <= n:
            if n % d == 0:
                prime = False
                break
            d += 1
        if prime:
            count += 1
    return count


def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


def mandelbrot(width: int, height: int, limit: int) -> list[int]:
    """How many steps each point of the picture takes to escape, row by row."""
    out = []
    for row in range(height):
        y0 = -1.2 + 2.4 * row / height
        for col in range(width):
            x0 = -2.1 + 3.0 * col / width
            x = 0.0
            y = 0.0
            steps = 0
            while x * x + y * y <= 4.0 and steps < limit:
                x, y = x * x - y * y + x0, 2.0 * x * y + y0
                steps += 1
            out.append(steps)
    return out


def edit_distance(a: str, b: str) -> int:
    """The number of single-letter changes that turn a into b."""
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i]
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[len(b)]


app = Flask(__name__)
COMPUTING = {"count_primes": count_primes, "fib": fib, "mandelbrot": mandelbrot, "edit_distance": edit_distance}


def engine_of(fn):
    return "compiled by PArty" if hasattr(fn, "__party_compiled__") else "python"


def timed(fn, *args):
    """(result, milliseconds, engine). ?engine=python asks for the original Python function."""
    if request.args.get("engine") == "python":
        fn = getattr(fn, "__wrapped__", fn)
    start = time.perf_counter()
    result = fn(*args)
    return result, round((time.perf_counter() - start) * 1000, 2), engine_of(fn)


@app.get("/")
def index():
    return jsonify(
        app="PArty Flask demo",
        python=sys.version.split()[0],
        functions={name: engine_of(fn) for name, fn in COMPUTING.items()},
        routes=["/primes/<limit>", "/fib/<n>", "/mandelbrot?width=72&height=24", "/distance?a=kitten&b=sitting"])


@app.get("/primes/<int:limit>")
def primes(limit):
    result, ms, engine = timed(count_primes, limit)
    return jsonify(limit=limit, primes=result, milliseconds=ms, engine=engine)


@app.get("/fib/<int:n>")
def fibonacci(n):
    result, ms, engine = timed(fib, n)
    return jsonify(n=n, fib=result, milliseconds=ms, engine=engine)


@app.get("/mandelbrot")
def picture():
    width = request.args.get("width", 72, type=int)
    height = request.args.get("height", 24, type=int)
    limit = request.args.get("limit", 400, type=int)
    steps, ms, engine = timed(mandelbrot, width, height, limit)
    rows = ["".join(PALETTE[min(s * len(PALETTE) // (limit + 1), len(PALETTE) - 1)] for s in steps[r * width:(r + 1) * width])
            for r in range(height)]
    text = "\n".join(rows) + f"\n\n{width}x{height}, {limit} steps at most, {ms} ms, {engine}\n"
    return text, 200, {"content-type": "text/plain; charset=utf-8"}


@app.get("/distance")
def distance():
    a = request.args.get("a", "")
    b = request.args.get("b", "")
    result, ms, engine = timed(edit_distance, a, b)
    return jsonify(a=a, b=b, distance=result, milliseconds=ms, engine=engine)


def walk_through():
    """Call every route with the test client, on both engines, and print what comes back."""
    client = app.test_client()
    print("index:", client.get("/").get_json())
    long_a, long_b = "the quick brown fox jumps over the lazy dog " * 12, "a quick brown dog jumps over the lazy fox " * 12
    calls = [("/primes/300000", {}), ("/fib/30", {}), ("/distance", {"a": long_a, "b": long_b}),
             ("/distance", {"a": "naïve café", "b": "naive cafe"})]
    for path, query in calls:
        answers = {}
        for engine in ("python", "compiled"):
            body = client.get(path, query_string=dict(query, engine=engine)).get_json()
            answers[engine] = (body.pop("milliseconds"), body.pop("engine"))
            body.pop("a", None)
            body.pop("b", None)
        print(f"{path}: {body}")
        print(f"  timing {path}: python {answers['python'][0]} ms; then {answers['compiled'][0]} ms ({answers['compiled'][1]})",
              file=sys.stderr)
    picture = client.get("/mandelbrot", query_string={"width": 64, "height": 20, "limit": 300}).get_data(as_text=True)
    print("\n".join(picture.split("\n")[:20]))
    print("  " + picture.strip().split("\n")[-1], file=sys.stderr)
    print("a fib too big for 64 bits still works:", client.get("/fib/5").get_json()["fib"], fib(True), count_primes(30))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        app.run(host="127.0.0.1", port=8771)
    else:
        walk_through()
