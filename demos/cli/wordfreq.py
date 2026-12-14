"""A command-line tool compiled entirely by Party: no Python needed to run it.

    party wordfreq.py
    ./wordfreq some-file.txt 10

Prints the most frequent words of a text file.
"""
import sys


def words_of(text):
    """The words of a text, lower-cased, letters only."""
    out = []
    word = ""
    for ch in text.lower():
        if ch.isalpha():
            word += ch
        elif word:
            out.append(word)
            word = ""
    if word:
        out.append(word)
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: wordfreq FILE [HOW_MANY]", file=sys.stderr)
        sys.exit(2)
    how_many = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    try:
        with open(sys.argv[1]) as f:
            text = f.read()
    except FileNotFoundError:
        print(f"wordfreq: no such file: {sys.argv[1]}", file=sys.stderr)
        sys.exit(1)
    counts = {}
    for word in words_of(text):
        counts[word] = counts.get(word, 0) + 1
    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    total = sum(counts.values())
    print(f"{total} words, {len(counts)} different")
    for word, count in ranked[:how_many]:
        bar = "#" * (count * 40 // ranked[0][1])
        print(f"{count:6}  {word:<14} {bar}")


main()
