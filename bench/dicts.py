"""Dicts with string keys and with integer keys."""


def word_counts(n):
    counts = {}
    seed = 1
    for i in range(n):
        seed = (seed * 1103515245 + 12345) % 2147483648
        word = "w" + str(seed % 20000)
        counts[word] = counts.get(word, 0) + 1
    return counts


counts = word_counts(1500000)
top = 0
for word, count in counts.items():
    if count > top:
        top = count
squares = {}
for i in range(1500000):
    squares[i] = i * i
total = 0
for i in range(0, 3000000, 3):
    if i in squares:
        total += squares[i] % 7
print(len(counts), top, len(squares), total)
