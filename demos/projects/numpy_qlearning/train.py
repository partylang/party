"""Teaches an agent to cross a grid with tabular Q-learning. Run it:  python train.py [episodes] [size]

NumPy makes the grid, the table and the random numbers. learn.py, plain
Python loops over those arrays, does the learning: the textbook algorithm as
it is usually written. Times go to stderr, the result to stdout.
"""
import sys
import time

import numpy as np

import learn


def main():
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    began = time.perf_counter()
    rng = np.random.default_rng(5)
    grid = np.zeros((size, size), dtype=np.int64)
    grid[rng.random((size, size)) < 0.12] = learn.WALL
    grid[rng.random((size, size)) < 0.04] = learn.PIT
    grid[0, :2] = learn.OPEN
    grid[:2, 0] = learn.OPEN
    grid[size - 2:, size - 1] = learn.OPEN
    grid[size - 1, size - 2:] = learn.OPEN
    grid[size - 1, size - 1] = learn.GOAL
    q = np.zeros((size * size, 4))
    noise = rng.random(1000000)
    made = time.perf_counter()

    steps = learn.q_learning(q, grid, noise, episodes, 0.2, 0.97, 0.15)
    value = learn.values(q)
    path = learn.greedy_steps(q, grid)
    done = time.perf_counter()
    print("episodes:", episodes, "grid:", size, "x", size)
    print("steps taken while learning:", steps)
    print("steps of the learned way to the goal:", path)
    print("value of the start: %.9f" % value[0])
    print("sum of the table: %.9f" % float(q.sum()))
    print("[stage] NumPy: the grid, the table, the random numbers %.4f" % (made - began), file=sys.stderr)
    print("[stage] learning: plain Python over the arrays %.4f" % (done - made), file=sys.stderr)


if __name__ == "__main__":
    main()
