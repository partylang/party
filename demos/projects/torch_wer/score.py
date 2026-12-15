"""Runs a small PyTorch sequence model and scores its output. Run it:  python score.py [utterances] [frames]

PyTorch makes the frame-by-frame predictions. scoring.py, plain Python loops
over arrays of token ids, turns them into sequences and counts the errors
against the references: the token error rate that speech and handwriting
models are judged by. Times go to stderr, the score to stdout.
"""
import sys
import time

import numpy as np
import torch

import scoring

TOKENS = 30     # token 0 is the blank


def main():
    utterances = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    began = time.perf_counter()
    torch.manual_seed(11)
    # What was said: `frames // 3` tokens for each utterance. What the model hears: every token
    # for two frames and then a blank one, as one-hot features with noise on top.
    references = torch.randint(1, TOKENS, (utterances, frames // 3))
    spoken = torch.stack([references, references, torch.zeros_like(references)], dim=-1).reshape(utterances, -1)
    features = torch.nn.functional.one_hot(spoken, TOKENS).float() + 0.22 * torch.randn(utterances, spoken.shape[1], TOKENS)
    model = torch.nn.Sequential(torch.nn.Linear(TOKENS, 64), torch.nn.Tanh(), torch.nn.Linear(64, TOKENS))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(64, TOKENS) * 3 + 0.05 * torch.randn(64, TOKENS))
        model[2].weight.copy_(torch.eye(TOKENS, 64) * 3 + 0.05 * torch.randn(TOKENS, 64))
        best = model(features).argmax(dim=-1)        # utterances x frames, int64
    predicted = best.numpy()
    references = references.numpy()
    modelled = time.perf_counter()

    errors = 0
    length = 0
    longest = 0
    out = np.zeros(predicted.shape[1], dtype=np.int64)
    for u in range(utterances):
        used = scoring.collapse_into(predicted[u], 0, out)
        written = out[:used].copy()
        errors += scoring.edit_distance(references[u], written)
        length += len(references[u])
        longest = max(longest, used)
    done = time.perf_counter()
    print("utterances:", utterances, "frames each:", frames)
    print("longest output:", longest)
    print("errors:", errors, "of", length)
    print("token error rate: %.6f" % (errors / length))
    print("[stage] PyTorch: the model's predictions %.4f" % (modelled - began), file=sys.stderr)
    print("[stage] scoring: plain Python over the token ids %.4f" % (done - modelled), file=sys.stderr)


if __name__ == "__main__":
    main()
