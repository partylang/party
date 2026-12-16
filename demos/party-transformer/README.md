# GPT-2 on Party

OpenAI's GPT-2 with its real weights (124 million of them), in
[one page of ordinary PyTorch](gpt2.py): the model, the reader of the weights
file and the tokenizer. It says `import torch` and knows nothing of Party.

```
python3 demos/party-transformer/fetch.py                                     # the weights, once: 550 MB, checked
python3 -m party.cups demos/party-transformer/gpt2.py "Once upon a time"     # on Party's cup of PyTorch
python3 demos/party-transformer/gpt2.py "Once upon a time"                   # on PyTorch itself, if it is installed
```

With the same `--seed` both write the same text. `--words`, `--heat` (0 takes
always the likeliest word) and `--top` are there too.

## How fast

Milliseconds for one step, in which every text gets one more word. An Apple M5
Max, the CPU only, float32 as published; PyTorch 2.15 with its own choice of
threads or with one, whichever was faster; the best of several runs.

| Texts at once | PyTorch | party.torch | |
|---:|---:|---:|---:|
| 1 | 4.13 | 3.80 | 1.09x |
| 2 | 9.59 | 7.09 | 1.35x |
| 4 | 10.29 | 7.65 | 1.35x |
| 8 | 11.31 | 8.47 | 1.34x |
| 16 | 12.54 | 9.99 | 1.26x |
| 32 | 17.86 | 16.12 | 1.11x |
| reading 1,000 words | 164 | 132 | 1.24x |

For one text alone the lead is small, and it will stay small: each word needs
all 500 MB of weights once, and nearly the whole time goes into fetching them
from memory, which is as fast for one library as for the other. Fetching them
ahead with other cores was tried and gains nothing.

## Hugging Face

The same cup runs Hugging Face's `transformers`, unchanged and without PyTorch
installed:

```python
from party import cups
cups.stand_in("torch")                  # from here on `import torch` is party.torch, for every package

from transformers import GPT2LMHeadModel, GPT2TokenizerFast
words = GPT2TokenizerFast.from_pretrained("demos/party-transformer/data")
model = GPT2LMHeadModel.from_pretrained("demos/party-transformer/data")
out = model.generate(**words("Alan Turing theorized that", return_tensors="pt"), max_new_tokens=40)
print(words.decode(out[0]))
```

Only GPT-2 has been tried so far. The [notebook](../notebooks/transformers.ipynb)
races both ways against PyTorch.

GPT-2 was published by OpenAI under the MIT license; the files come from
[openai-community/gpt2](https://huggingface.co/openai-community/gpt2) and are
not part of this repository.
