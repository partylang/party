"""An LSTM learns to continue a wave, 150 steps of 32 sequences of 60."""
import torch
import torch.nn as nn

torch.manual_seed(3)


class Wave(nn.Module):
    def __init__(self):
        super().__init__()
        self.remember, self.say = nn.LSTM(1, 64, batch_first=True), nn.Linear(64, 1)

    def forward(self, x):
        return self.say(self.remember(x)[0])


model = Wave()
learn = torch.optim.Adam(model.parameters(), lr=5e-3)
for step in range(150):
    start, fast = torch.rand(32, 1) * 6, 0.1 + torch.rand(32, 1) * 0.2
    wave = torch.sin(start + fast * torch.arange(61.0))[..., None]
    loss = ((model(wave[:, :-1]) - wave[:, 1:]) ** 2).mean()
    learn.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    learn.step()
print(f"{loss.item():.2f}")
