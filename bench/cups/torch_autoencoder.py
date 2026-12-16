"""An autoencoder squeezes pictures of 784 numbers into 16 and back, 200 steps on batches of 128."""
import torch
import torch.nn as nn

torch.manual_seed(5)
parts = torch.randn(16, 784)
model = nn.Sequential(nn.Linear(784, 256), nn.SiLU(), nn.Linear(256, 16), nn.Linear(16, 256), nn.SiLU(), nn.Linear(256, 784))
learn = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(200):
    x = torch.tanh(torch.randn(128, 16) @ parts / 4)
    loss = ((model(x) - x) ** 2).mean()
    learn.zero_grad()
    loss.backward()
    learn.step()
print(f"{loss.item():.2f}")
