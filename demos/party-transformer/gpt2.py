"""GPT-2, OpenAI's language model of 2019 with its real weights, in a page of ordinary PyTorch.

    python3 demos/party-transformer/fetch.py                                        the weights, once (548 MB)
    python3 -m party.cups demos/party-transformer/gpt2.py "Once upon a time"        on Party's cup of PyTorch
    python3 demos/party-transformer/gpt2.py "Once upon a time"                      on PyTorch itself

    --words 200   --heat 0.8   --top 50   --seed 1      how much, how daring, among how many words, and which luck
    --heat 0                                            always the likeliest word

Nothing here knows about Party: the program says `import torch`, and that is all it needs. The words are in fact pieces
of words ("tokens"); there are 50,257 of them.
"""
import argparse
import json
import os
import re
import struct
import sys
import time
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ---- the model ------------------------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, wide, heads, long):
        super().__init__()
        self.heads, self.long = heads, long
        self.ln_1, self.ln_2 = nn.LayerNorm(wide), nn.LayerNorm(wide)
        self.ask, self.join = nn.Linear(wide, 3 * wide), nn.Linear(wide, wide)
        self.grow, self.shrink = nn.Linear(wide, 4 * wide), nn.Linear(4 * wide, wide)
        self.seen = None                    # the keys and values of the words before

    def forward(self, x, at):
        rows, n, wide = x.shape
        q, k, v = (a.view(rows, n, self.heads, -1).transpose(1, 2) for a in self.ask(self.ln_1(x)).split(wide, 2))
        if self.seen is None or at == 0:
            self.seen = [torch.empty(rows, self.heads, self.long, wide // self.heads) for _ in "kv"]
        for kept, new in zip(self.seen, (k, v)):
            kept[:, :, at:at + n] = new
        k, v = (kept[:, :, :at + n] for kept in self.seen)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=n > 1)
        x = x + self.join(y.transpose(1, 2).reshape(rows, n, wide))
        return x + self.shrink(F.gelu(self.grow(self.ln_2(x)), approximate="tanh"))


class GPT2(nn.Module):
    def __init__(self, words=50257, long=1024, wide=768, heads=12, layers=12):
        super().__init__()
        self.long = long
        self.wte, self.wpe = nn.Embedding(words, wide), nn.Embedding(long, wide)
        self.h = nn.ModuleList(Block(wide, heads, long) for _ in range(layers))
        self.ln_f = nn.LayerNorm(wide)

    def forward(self, words, at=0):
        """How likely each word is to come next, after words[:, -1]; `at` words were read before these."""
        x = self.wte(words) + self.wpe(torch.arange(at, at + words.shape[1]))
        for block in self.h:
            x = block(x, at)
        return F.linear(self.ln_f(x[:, -1]), self.wte.weight)


def load(folder=HERE):
    """The model with the weights in model.safetensors: a table of names, then the numbers one after the other."""
    with open(os.path.join(folder, "model.safetensors"), "rb") as f:
        names = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        start, weights = f.tell(), {}
        for name, about in names.items():
            if name == "__metadata__" or re.fullmatch(r"h\.\d+\.attn\.bias", name):     # (those are only triangles of ones)
                continue
            first, last = about["data_offsets"]
            f.seek(start + first)
            w = torch.frombuffer(bytearray(f.read(last - first)), dtype=torch.float32).view(about["shape"])
            for theirs, ours in (("attn.c_attn", "ask"), ("attn.c_proj", "join"), ("mlp.c_fc", "grow"), ("mlp.c_proj", "shrink")):
                if theirs in name:
                    name, w = name.replace(theirs, ours), w.t() if w.ndim == 2 else w       # OpenAI kept them turned
            weights[name] = w
    with torch.device("meta"):              # no use in drawing random weights first
        model = GPT2()
    model.load_state_dict(weights, assign=True)
    return model.eval().requires_grad_(False)


# ---- the words ------------------------------------------------------------------------------------------

class Words:
    """Text into GPT-2's pieces and back: byte pair encoding, with OpenAI's vocab.json and merges.txt."""

    def __init__(self, folder=HERE):
        with open(os.path.join(folder, "vocab.json"), encoding="utf-8") as f:
            self.number = json.load(f)
        with open(os.path.join(folder, "merges.txt"), encoding="utf-8") as f:
            self.rank = {tuple(line.split()): i for i, line in enumerate(f.read().split("\n")[1:]) if line}
        self.piece = {i: p for p, i in self.number.items()}
        fine = [*range(33, 127), *range(161, 173), *range(174, 256)]        # every byte as a letter that can be seen
        rest = [b for b in range(256) if b not in fine]
        self.letter = {b: chr(b) for b in fine} | {b: chr(256 + i) for i, b in enumerate(rest)}
        self.byte = {c: b for b, c in self.letter.items()}
        self.known = {}

    def _parts(self, text):
        """Words with the space before them, numbers, signs, spaces."""
        def kind(c):
            group = unicodedata.category(c)[0]
            return "a" if group == "L" else "1" if group == "N" else " " if c == " " else "_" if c.isspace() and c not in "\x1c\x1d\x1e\x1f" else "."
        kinds, at = "".join(map(kind, text)), 0
        while at < len(text):
            found = (re.compile(r"'(?:s|t|re|ve|m|ll|d)").match(text, at)
                     or re.compile(r" ?a+| ?1+| ?\.+|[ _]+(?![a1.])|[ _]+").match(kinds, at))
            yield text[at:found.end()]
            at = found.end()

    def _merge(self, part):
        if part not in self.known:
            p = [self.letter[b] for b in part.encode()]
            while len(p) > 1:
                best = min(zip(p, p[1:]), key=lambda pair: self.rank.get(pair, 1 << 30))
                if best not in self.rank:
                    break
                joined, i = [], 0
                while i < len(p):
                    both = tuple(p[i:i + 2]) == best
                    joined.append(p[i] + p[i + 1] if both else p[i])
                    i += 1 + both
                p = joined
            self.known[part] = [self.number[x] for x in p]
        return self.known[part]

    def encode(self, text):
        return [n for part in self._parts(text) for n in self._merge(part)]

    def bytes_of(self, number):
        return bytes(self.byte[c] for c in self.piece[number])

    def decode(self, numbers):
        return b"".join(map(self.bytes_of, numbers)).decode(errors="replace")


END = 50256         # "<|endoftext|>"


@torch.no_grad()
def write(model, numbers, words=100, heat=0.8, top=50):
    """One word after the other, each drawn from what the model finds likely. (It ends at 1,024, all GPT-2 can look back.)"""
    numbers = list(numbers) or [END]
    if len(numbers) >= model.long:
        raise ValueError(f"the text has {len(numbers)} pieces; GPT-2 reads at most {model.long - 1} and writes after them")
    new, at = torch.tensor([numbers]), 0
    for _ in range(min(words, model.long - len(numbers))):
        score = model(new, at)
        at += new.shape[1]
        if heat == 0:
            new = score.argmax(-1, keepdim=True)
        else:
            score, which = (score / heat).topk(min(top, score.shape[-1]))
            new = which.gather(1, torch.multinomial(F.softmax(score, -1), 1))
        number = new.item()
        if number == END:
            return
        yield number


def main():
    say = argparse.ArgumentParser(description="GPT-2 goes on from your words.")
    say.add_argument("text", nargs="?", default="It was a bright cold day in April, and the clocks were")
    say.add_argument("--words", type=int, default=200)
    say.add_argument("--heat", type=float, default=0.8)
    say.add_argument("--top", type=int, default=50)
    say.add_argument("--seed", type=int, default=1)
    told = say.parse_args()
    if not os.path.exists(os.path.join(HERE, "model.safetensors")):
        sys.exit("The weights are not here yet: python3 demos/party-transformer/fetch.py (548 MB)")
    start = time.perf_counter()
    model, words = load(), Words()
    ready = time.perf_counter()
    torch.manual_seed(told.seed)
    print(told.text, end="", flush=True)
    count = 0
    for number in write(model, words.encode(told.text), told.words, told.heat, told.top):
        sys.stdout.buffer.write(words.bytes_of(number))         # a letter such as é may come in two pieces
        sys.stdout.flush()
        count += 1
    took = time.perf_counter() - ready
    print(f"\n\n[{torch.__name__} {torch.__version__}: loaded in {ready - start:.2f} s, {count} words in {took:.2f} s, {count / took:.0f} a second]")


if __name__ == "__main__":
    main()
