"""Three things people do with transformers, each a model and the decoding around it.
Run it:  python run.py [tokens to write] [sentences] [frames]

The models are built with Hugging Face `transformers` from configurations, with weights from a
fixed seed: nothing is downloaded. They do what such models do and hand back float32 arrays.
decode.py, plain Python loops over those arrays, turns them into answers:

  writing    a GPT-2 writes text token by token; each token is chosen with a repetition penalty,
             a temperature and nucleus (top-p) sampling
  tagging    a BERT scores every tag for every token of a batch of sentences; Viterbi finds the
             best sequence of tags for each
  aligning   every token is put with the audio frames it belongs to, by dynamic time warping
             over the model's features: how word timestamps are made

Times go to stderr, the results to stdout.
"""
import sys
import time

import numpy as np
import torch
from transformers import BertConfig, BertModel, GPT2Config, GPT2LMHeadModel

import decode

VOCABULARY, TAGS = 8000, 17


def main():
    write = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    sentences = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    frames = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    model_time = 0.0
    decode_time = 0.0

    # ---- writing
    began = time.perf_counter()
    writer = GPT2LMHeadModel(GPT2Config(vocab_size=VOCABULARY, n_positions=128, n_embd=128, n_layer=3, n_head=4)).eval()
    model_time += time.perf_counter() - began
    written = [11, 42, 7]
    for _ in range(write):
        began = time.perf_counter()
        with torch.no_grad():
            logits = writer(torch.tensor([written])).logits[0, -1].numpy().copy()      # float32, one score a token
        scored = time.perf_counter()
        decode.penalise_repeats(logits, np.array(written), 1.3)
        probabilities = decode.softmax(logits, 0.8)
        order = np.argsort(-probabilities, kind="stable")
        kept = decode.nucleus(probabilities, order, 0.92)
        written.append(int(decode.pick(probabilities, order, kept, float(rng.random()))))
        done = time.perf_counter()
        model_time += scored - began
        decode_time += done - scored
    print("written:", written)

    # ---- tagging
    began = time.perf_counter()
    tagger = BertModel(BertConfig(vocab_size=VOCABULARY, hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                                  intermediate_size=256, max_position_embeddings=128), add_pooling_layer=False).eval()
    head = torch.nn.Linear(128, TAGS)
    transitions = torch.randn(TAGS, TAGS).numpy()
    ids = torch.randint(0, VOCABULARY, (sentences, 96))
    with torch.no_grad():
        emissions = head(tagger(ids).last_hidden_state).numpy()       # float32: sentences x tokens x tags
    scored = time.perf_counter()
    counts = np.zeros(TAGS, dtype=np.int64)
    for s in range(sentences):
        path = decode.viterbi(emissions[s], transitions)
        counts += np.bincount(path, minlength=TAGS)
    done = time.perf_counter()
    model_time += scored - began
    decode_time += done - scored
    print("tags found:", counts.tolist())

    # ---- aligning
    began = time.perf_counter()
    with torch.no_grad():
        tokens = tagger(ids[:1, :60]).last_hidden_state[0]             # 60 tokens x 128
        audio = torch.randn(frames, 128)
        cost = (-(torch.nn.functional.normalize(tokens, dim=1) @ torch.nn.functional.normalize(audio, dim=1).T)).numpy().copy()
    scored = time.perf_counter()
    belongs = np.zeros(frames, dtype=np.int64)
    total = decode.align(cost, belongs)
    done = time.perf_counter()
    model_time += scored - began
    decode_time += done - scored
    print("alignment cost: %r" % float(total))
    print("frames of the first tokens:", np.bincount(belongs, minlength=60)[:12].tolist())
    print("[stage] transformers: the models %.4f" % model_time, file=sys.stderr)
    print("[stage] decoding: plain Python over the float32 arrays %.4f" % decode_time, file=sys.stderr)


if __name__ == "__main__":
    main()
