"""A network for tables: 20 numbers to a price, 1,500 steps on batches of 64."""
import torch
import torch.nn as nn

torch.manual_seed(4)
x = torch.randn(20000, 20)
y = (x[:, :5] ** 2).sum(1) + 2 * x[:, 5] * x[:, 6] + torch.randn(20000) * 0.1
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
learn = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(1500):
    pick = torch.randint(0, 20000, (64,))
    loss = nn.functional.mse_loss(model(x[pick]).squeeze(1), y[pick])
    learn.zero_grad()
    loss.backward()
    learn.step()
with torch.no_grad():
    print(f"{nn.functional.mse_loss(model(x).squeeze(1), y).item():.1f}")
