"""Building, splitting, joining and searching strings."""


def make_text(words):
    parts = []
    seed = 7
    for i in range(words):
        seed = (seed * 1103515245 + 12345) % 2147483648
        parts.append("w" + str(seed % 5000))
    return " ".join(parts)


text = make_text(800000)
words = text.split()
upper = 0
longest = ""
for w in words:
    if w.endswith("7"):
        upper += len(w.upper())
    if len(w) > len(longest):
        longest = w
joined = "-".join(words[:200000])
print(len(text), len(words), upper, longest, len(joined), joined.count("w1"), len(text.replace("w4", "four")))
