"""Trains a small network to tell whether a point is in the Mandelbrot set.
The data comes from plain-Python loops (features.py); the training is PyTorch.

    python train.py [width] [height] [epochs]
"""
import sys
import time

import torch

from features import inside, labels

width = int(sys.argv[1]) if len(sys.argv) > 1 else 320
height = int(sys.argv[2]) if len(sys.argv) > 2 else 240
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30

began = time.perf_counter()
y = labels(width, height, 400)
print(f"{len(y)} points, {inside(y)} inside the set")
made = time.perf_counter()

torch.manual_seed(0)
torch.set_num_threads(1)
xs = torch.tensor([[-2.1 + 3.0 * c / (width - 1), -1.2 + 2.4 * r / (height - 1)] for r in range(height) for c in range(width)], dtype=torch.float32)
ys = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
model = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = torch.nn.BCEWithLogitsLoss()
for epoch in range(epochs):
    optimiser.zero_grad()
    loss = loss_fn(model(xs), ys)
    loss.backward()
    optimiser.step()
right = ((model(xs) > 0).float() == ys).float().mean().item()
print(f"loss {loss.item():.4f}, {right * 100:.1f}% of the points right after {epochs} epochs")
print("[stage] data: plain Python makes the labels %.4f" % (made - began), file=sys.stderr)
print("[stage] PyTorch: training %.4f" % (time.perf_counter() - made), file=sys.stderr)
