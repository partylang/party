"""Fits three models that are written as classes. Run it:  python train.py [points] [particles] [episodes]

NumPy makes the data. models.py does the work: a k-means clustering, a particle swarm and a
Q-learning agent, each a class with its state on the object and its loops in methods. Times go to
stderr, the results to stdout.
"""
import sys
import time

import numpy as np

from models import GOAL, PIT, WALL, KMeans, QAgent, Swarm


def main():
    points = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    particles = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    began = time.perf_counter()
    rng = np.random.default_rng(12)
    middles = rng.uniform(-8.0, 8.0, (6, 3))
    data = middles[rng.integers(0, 6, points)] + rng.standard_normal((points, 3))
    size = 20
    grid = np.zeros((size, size), dtype=np.int64)
    grid[rng.random((size, size)) < 0.12] = WALL
    grid[rng.random((size, size)) < 0.04] = PIT
    grid[0, :2] = 0
    grid[:2, 0] = 0
    grid[size - 2:, size - 1] = 0
    grid[size - 1, size - 2:] = 0
    grid[size - 1, size - 1] = GOAL
    noise = rng.random(1000000)
    made = time.perf_counter()

    clusters = KMeans(data, 6)
    inertia = clusters.fit(data, 12)
    swarm = Swarm(particles, 2026)
    lowest = swarm.run(1500)
    agent = QAgent(size * size)
    steps = agent.learn(grid, noise, episodes)
    way = agent.way_out(grid)
    done = time.perf_counter()

    print("k-means: %d points, %d rounds, inertia %.6f" % (points, clusters.rounds, inertia))
    print("k-means: sizes of the clusters", np.bincount(clusters.labels, minlength=6).tolist())
    print("swarm: %d particles, %d moves, lowest point found %.9f at (%.6f, %.6f)" % (particles, swarm.moves, lowest, swarm.best_x, swarm.best_y))
    print("agent: %d steps of learning, the way out takes %d, the table sums to %.9f" % (steps, way, float(agent.q.sum())))
    print("[stage] NumPy: the points, the grid, the random numbers %.4f" % (made - began), file=sys.stderr)
    print("[stage] the models: methods in plain Python %.4f" % (done - made), file=sys.stderr)


if __name__ == "__main__":
    main()
