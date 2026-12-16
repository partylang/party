"""A small GPT that learns to spell from a text, 150 steps, then writes 200 letters."""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1)
text = ("the party starts when the music plays and the lights go down, and nobody leaves before the cake. " * 40)
letters = sorted(set(text))
data = torch.tensor([letters.index(c) for c in text])
WIDE, LONG, HEADS = 96, 48, 4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ask, self.join = nn.Linear(WIDE, 3 * WIDE), nn.Linear(WIDE, WIDE)
        self.n1, self.n2 = nn.LayerNorm(WIDE), nn.LayerNorm(WIDE)
        self.think = nn.Sequential(nn.Linear(WIDE, 4 * WIDE), nn.GELU(), nn.Linear(4 * WIDE, WIDE))

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (a.view(b, t, HEADS, c // HEADS).transpose(1, 2) for a in self.ask(self.n1(x)).split(c, 2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.join(y.transpose(1, 2).contiguous().view(b, t, c))
        return x + self.think(self.n2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.place = nn.Embedding(len(letters), WIDE), nn.Embedding(LONG, WIDE)
        self.blocks, self.norm, self.out = nn.Sequential(*[Block() for _ in range(3)]), nn.LayerNorm(WIDE), nn.Linear(WIDE, len(letters))

    def forward(self, i):
        return self.out(self.norm(self.blocks(self.token(i) + self.place(torch.arange(i.shape[1])))))


model = GPT()
learn = torch.optim.AdamW(model.parameters(), lr=2e-3)
for step in range(150):
    at = torch.randint(len(data) - LONG - 1, (16,)).tolist()
    x, y = torch.stack([data[a:a + LONG] for a in at]), torch.stack([data[a + 1:a + LONG + 1] for a in at])
    loss = F.cross_entropy(model(x).view(-1, len(letters)), y.view(-1))
    learn.zero_grad()
    loss.backward()
    learn.step()
print(f"{loss.item():.2f}")
with torch.no_grad():
    seen = data[:8][None]
    for _ in range(200):
        seen = torch.cat([seen, model(seen[:, -LONG:])[:, -1].argmax(-1, keepdim=True)], 1)
print("".join(letters[i] for i in seen[0].tolist()))
