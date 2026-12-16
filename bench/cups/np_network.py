"""A neural network of two layers, its gradients by hand, 400 steps on batches of 256."""
import numpy as np

rng = np.random.default_rng(8)
x = rng.normal(size=(20000, 64)).astype(np.float32)
y = np.argmax(x[:, :10] + 0.5 * x[:, 10:20] ** 2, axis=1)
w1, w2 = (rng.normal(0, 0.1, s).astype(np.float32) for s in ((64, 128), (128, 10)))
b1, b2 = np.zeros(128, np.float32), np.zeros(10, np.float32)
for step in range(400):
    pick = rng.integers(0, 20000, 256)
    a, t = x[pick], y[pick]
    h = np.maximum(a @ w1 + b1, 0)
    out = h @ w2 + b2
    out -= out.max(axis=1, keepdims=True)
    p = np.exp(out)
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(256), t]).mean()
    p[np.arange(256), t] -= 1
    p /= 256
    back = (p @ w2.T) * (h > 0)
    for weight, change in ((w2, h.T @ p), (b2, p.sum(0)), (w1, a.T @ back), (b1, back.sum(0))):
        weight -= np.float32(0.5) * change
right = (np.argmax(np.maximum(x @ w1 + b1, 0) @ w2 + b2, axis=1) == y).mean()
print(f"{loss:.3f} {right:.3f}")
