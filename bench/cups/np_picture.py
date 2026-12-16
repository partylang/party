"""Blurring a picture of 1,200 x 1,200 and finding its edges, 12 times."""
import numpy as np

rng = np.random.default_rng(6)
y, x = np.mgrid[0:1200, 0:1200]
picture = (128 + 100 * np.sin(x / 40.0) * np.cos(y / 30.0) + rng.normal(0, 8, x.shape)).clip(0, 255).astype(np.uint8)
weights = np.array([1, 4, 6, 4, 1], np.float32) / 16
for round in range(12):
    soft = picture.astype(np.float32)
    for axis in (0, 1):
        edge = np.pad(soft, [(2, 2) if d == axis else (0, 0) for d in (0, 1)], mode="reflect")
        soft = sum(w * (edge[i:i + 1200] if axis == 0 else edge[:, i:i + 1200]) for i, w in enumerate(weights))
    across, down = soft[1:-1, 2:] - soft[1:-1, :-2], soft[2:, 1:-1] - soft[:-2, 1:-1]
    edges = np.sqrt(across ** 2 + down ** 2)
    picture = soft.round().astype(np.uint8)
print(float(edges.mean()), int((edges > 8).sum()), int(picture.sum()))
