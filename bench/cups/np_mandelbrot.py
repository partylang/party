"""The Mandelbrot set on 900 x 600 points, 80 steps."""
import numpy as np

c = np.linspace(-2, 1, 900)[None, :] + 1j * np.linspace(-1, 1, 600)[:, None]
z, steps = np.zeros_like(c), np.zeros(c.shape, np.int64)
inside = np.ones(c.shape, bool)
for step in range(80):
    z[inside] = z[inside] ** 2 + c[inside]
    inside &= z.real ** 2 + z.imag ** 2 <= 4
    steps += inside
print(int(steps.sum()), np.bincount(steps.ravel())[:6].tolist())
