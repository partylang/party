"""Grouping 60,000 points into 12 clusters (k-means)."""
import numpy as np

rng = np.random.default_rng(1)
centres = rng.uniform(-10, 10, (12, 3))
points = centres[rng.integers(0, 12, 60000)] + rng.normal(0, 1.5, (60000, 3))
guess = points[:12].copy()
for step in range(25):
    apart = ((points[:, None, :] - guess[None, :, :]) ** 2).sum(axis=2)
    nearest = apart.argmin(axis=1)
    for k in range(12):
        mine = points[nearest == k]
        if len(mine):
            guess[k] = mine.mean(axis=0)
print(np.sort(guess[:, 0]).tolist())
print(np.bincount(nearest, minlength=12).tolist())
