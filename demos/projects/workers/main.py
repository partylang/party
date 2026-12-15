"""Counts primes with a pool of worker processes. Each worker is a new Python
process that imports primes.py for itself.

    python main.py [limit] [workers]
"""
import multiprocessing
import sys

from primes import count_between


def chunk(bounds):
    return count_between(bounds[0], bounds[1])


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 600000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    step = limit // 12
    parts = [(low, min(low + step, limit)) for low in range(0, limit, step)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        counts = pool.map(chunk, parts)
    print(f"{sum(counts)} primes below {limit}, counted in {len(parts)} parts by {workers} workers")
