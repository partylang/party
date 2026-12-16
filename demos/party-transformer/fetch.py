#!/usr/bin/env python3
"""Fetches GPT-2 as OpenAI published it (the small one, 124 million weights) from the Hugging Face model
openai-community/gpt2: 550 MB in all. Every file is checked against its SHA-256 before it is kept. They go to
data/, which git ignores.

    python3 fetch.py
"""
import hashlib
import os
import sys
import urllib.request

FROM = "https://huggingface.co/openai-community/gpt2/resolve/main/"
FILES = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "generation_config.json": "ed0b32ac72c0f5f44a719abb2d7786ea5146c871f83717b7f2018065954de02b",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
}
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    os.makedirs(DATA, exist_ok=True)
    for name, wanted in FILES.items():
        path = os.path.join(DATA, name)
        if os.path.exists(path) and digest(path) == wanted:
            print(f"{name}: there already")
            continue
        request = urllib.request.Request(FROM + name, headers={"User-Agent": "python-urllib"})
        part = path + ".part"
        with urllib.request.urlopen(request, timeout=60) as reply, open(part, "wb") as f:
            size, have = int(reply.headers.get("Content-Length") or 0), 0
            while piece := reply.read(1 << 20):
                f.write(piece)
                have += len(piece)
                if size > 10_000_000 and sys.stdout.isatty():
                    print(f"\r{name}: {have / 1e6:.0f} of {size / 1e6:.0f} MB", end="", flush=True)
        if digest(part) != wanted:
            os.remove(part)
            sys.exit(f"\n{name}: this is not the file that was expected (its SHA-256 differs), so it was not kept")
        os.replace(part, path)
        print(f"\r{name}: {have:,} bytes, checked")


if __name__ == "__main__":
    main()
