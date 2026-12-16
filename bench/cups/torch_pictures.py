"""A convolutional network learns to tell ten kinds of 28 x 28 pictures apart, 120 steps."""
import torch
import torch.nn as nn

torch.manual_seed(2)
kinds = torch.randn(10, 1, 28, 28)


def pictures(n):
    kind = torch.randint(0, 10, (n,))
    return kinds[kind] + 1.2 * torch.randn(n, 1, 28, 28), kind


model = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                      nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                      nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10))
learn = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(120):
    x, y = pictures(64)
    loss = nn.functional.cross_entropy(model(x), y)
    learn.zero_grad()
    loss.backward()
    learn.step()
model.eval()
with torch.no_grad():
    x, y = pictures(1000)
    print(f"{(model(x).argmax(1) == y).float().mean().item():.2f}")
