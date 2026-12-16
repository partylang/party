"""Conway's game of life on 512 x 512 cells, 400 generations."""
import numpy as np

cells = (np.random.default_rng(2).random((512, 512)) < 0.3).astype(np.uint8)
for step in range(400):
    around = sum(np.roll(np.roll(cells, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)
    cells = ((around == 3) | ((cells == 1) & (around == 2))).astype(np.uint8)
print(int(cells.sum()), cells[:4, :20].tolist())
