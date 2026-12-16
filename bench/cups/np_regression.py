"""Fitting 200 models to 2,000 rows of 60 measurements (least squares), with their errors."""
import numpy as np

rng = np.random.default_rng(5)
rows = rng.normal(size=(2000, 60))
truth = rng.normal(size=60)
answers = rows @ truth + rng.normal(0, 0.5, 2000)
found = []
for draw in range(200):
    pick = rng.integers(0, 2000, 2000)
    x, y = rows[pick], answers[pick]
    found.append(np.linalg.solve(x.T @ x, x.T @ y))
found = np.array(found)
print(found.mean(axis=0)[:3].tolist(), found.std(axis=0).max())
print(np.percentile(found[:, 0], [2.5, 97.5]).tolist())
