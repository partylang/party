#!/usr/bin/env python3
"""Fetches the text gpt.py can be trained on: Tiny Shakespeare, 1.1 MB of plays,
from the Hugging Face dataset Trelis/tiny-shakespeare. It is kept in data/,
which git ignores.

    python3 fetch.py
"""
import os
import urllib.request

URL = "https://huggingface.co/datasets/Trelis/tiny-shakespeare/resolve/main/input.txt"
HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "data", "tiny_shakespeare.txt")


def main():
    if os.path.exists(PATH):
        print(PATH, "is there already:", os.path.getsize(PATH), "bytes")
        return
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        text = reply.read()
    text.decode("ascii")            # the plays are plain ASCII: anything else is not the file
    with open(PATH, "wb") as f:
        f.write(text)
    print("fetched", len(text), "bytes to", PATH)


if __name__ == "__main__":
    main()
