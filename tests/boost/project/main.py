"""Imports a module of the project, takes arguments, and starts a worker that imports the module for itself."""
import multiprocessing
import sys

from shop.pricing import busiest
from shop.views import render


def worker(limit):
    return (busiest(limit), hasattr(busiest, "__wrapped__"))


if __name__ == "__main__":
    print("args:", sys.argv[1:], "main:", __name__, sys.argv[0])
    render(busiest(3000))
    print("guarded:", hasattr(busiest, "__wrapped__"), "file is absolute:", __file__ == __import__("os").path.abspath(__file__))
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        print("in a worker:", pool.apply(worker, (3000,)))
    if "fail" in sys.argv:
        sys.exit(3)
