"""A small shop service: FastAPI, a SQLite database, and analytics compiled by Party.

    party --hybrid service.py -o shop     # build a binary (from a virtual environment with fastapi and party)
    ./shop serve                          # serve on http://127.0.0.1:8770
    ./shop                                # run the built-in walk-through and print the results

`python service.py` does the same without building anything.
"""
import os
import sqlite3
import sys
import time
from contextlib import closing

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import analytics as python_analytics
from party import accel

HERE = os.path.dirname(os.path.abspath(__file__))
compiled_analytics = accel.load(os.path.join(HERE, "analytics.py"))
DB_PATH = os.environ.get("SHOP_DB", os.path.join(HERE, "shop.db"))

app = FastAPI(title="Shop")


class OrderIn(BaseModel):
    customer: str
    item: str
    cents: int


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with closing(connect()) as conn, conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL REFERENCES customers(id),
                item TEXT NOT NULL,
                cents INTEGER NOT NULL CHECK (cents > 0),
                placed_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS orders_by_customer ON orders(customer_id, id);
        """)


def customer_id(conn, name, create=False):
    row = conn.execute("SELECT id FROM customers WHERE name = ?", (name,)).fetchone()
    if row is not None:
        return row["id"]
    if not create:
        raise HTTPException(status_code=404, detail=f"no customer named {name}")
    return conn.execute("INSERT INTO customers (name) VALUES (?)", (name,)).lastrowid


@app.get("/health")
def health():
    with closing(connect()) as conn:
        orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    return {"status": "ok", "orders": orders, "compiled_functions": compiled_analytics.__all__}


@app.post("/orders", status_code=201)
def create_order(order: OrderIn):
    if order.cents <= 0:
        raise HTTPException(status_code=422, detail="cents must be positive")
    with closing(connect()) as conn, conn:
        cid = customer_id(conn, order.customer, create=True)
        cursor = conn.execute(
            "INSERT INTO orders (customer_id, item, cents, placed_at) VALUES (?, ?, ?, ?)",
            (cid, order.item, order.cents, int(time.time())))
        return {"id": cursor.lastrowid, "customer": order.customer, "item": order.item, "cents": order.cents}


@app.get("/orders/{order_id}")
def read_order(order_id: int):
    with closing(connect()) as conn:
        row = conn.execute(
            "SELECT o.id, c.name AS customer, o.item, o.cents FROM orders o "
            "JOIN customers c ON c.id = o.customer_id WHERE o.id = ?", (order_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="no such order")
    return dict(row)


@app.delete("/orders/{order_id}")
def delete_order(order_id: int):
    with closing(connect()) as conn, conn:
        deleted = conn.execute("DELETE FROM orders WHERE id = ?", (order_id,)).rowcount
    if not deleted:
        raise HTTPException(status_code=404, detail="no such order")
    return {"deleted": order_id}


@app.get("/customers/{name}/orders")
def customer_orders(name: str, limit: int = 5):
    with closing(connect()) as conn:
        cid = customer_id(conn, name)
        rows = conn.execute(
            "SELECT id, item, cents FROM orders WHERE customer_id = ? ORDER BY id DESC LIMIT ?",
            (cid, limit)).fetchall()
    return {"customer": name, "orders": [dict(r) for r in rows]}


@app.get("/stats")
def stats():
    with closing(connect()) as conn:
        rows = conn.execute(
            "SELECT c.name, COUNT(*) AS orders, SUM(o.cents) AS total, MAX(o.cents) AS largest "
            "FROM orders o JOIN customers c ON c.id = o.customer_id GROUP BY c.id ORDER BY total DESC").fetchall()
    return {"customers": [dict(r) for r in rows]}


@app.get("/customers/{name}/report")
def report(name: str, budget: int = 60000, engine: str = "compiled"):
    """Analytics over a customer's order history. engine=compiled runs the
    Party-compiled functions, engine=python the same file under CPython."""
    if engine not in ("compiled", "python"):
        raise HTTPException(status_code=422, detail="engine must be compiled or python")
    lib = compiled_analytics if engine == "compiled" else python_analytics
    with closing(connect()) as conn:
        cid = customer_id(conn, name)
        rows = conn.execute("SELECT item, cents FROM orders WHERE customer_id = ? ORDER BY id", (cid,)).fetchall()
    amounts = [r["cents"] for r in rows]
    started = time.perf_counter()
    result = {
        "customer": name,
        "orders": len(amounts),
        "best_bundle_within_budget": lib.best_bundle(amounts, budget),
        "moving_average_last": lib.moving_average(amounts, 7)[-3:],
        "longest_rising_streak": lib.longest_rising_streak(amounts),
        "near_duplicate_pairs": lib.near_duplicates(amounts, 25),
        "catalogue_fingerprint": lib.fingerprint(",".join(r["item"] for r in rows)),
    }
    result["engine"] = engine
    result["milliseconds"] = round((time.perf_counter() - started) * 1000, 2)
    return result


def seed(client, customers=("ada", "grace", "linus"), orders_each=400):
    """Fill the database through the API, with made-up but repeatable orders."""
    state = 12345
    for i in range(orders_each * len(customers)):
        state = (state * 1103515245 + 12345) % 2147483648
        body = {"customer": customers[i % len(customers)], "item": f"item-{state % 97}", "cents": 100 + state % 9000}
        assert client.post("/orders", json=body).status_code == 201


def walk_through():
    """Exercise every endpoint and print what comes back."""
    from fastapi.testclient import TestClient
    client = TestClient(app)
    seed(client)
    print("health:", client.get("/health").json())
    print("order 2:", client.get("/orders/2").json())
    print("latest for ada:", client.get("/customers/ada/orders", params={"limit": 2}).json())
    print("delete 2:", client.delete("/orders/2").json(), client.get("/orders/2").status_code)
    print("bad order:", client.post("/orders", json={"customer": "x", "item": "y", "cents": -5}).status_code)
    print("unknown customer:", client.get("/customers/nobody/report").status_code)
    print("stats:", client.get("/stats").json())
    timings = {}
    for engine in ("python", "compiled"):
        result = client.get("/customers/grace/report", params={"engine": engine}).json()
        timings[engine] = result.pop("milliseconds")
        print(f"report ({engine}):", result)
    print(f"timing: python {timings['python']} ms, compiled {timings['compiled']} ms", file=sys.stderr)


if __name__ == "__main__":
    init_db()
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8770, log_level="warning")
    else:
        walk_through()
