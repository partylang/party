def split(text, sep):
    words = []
    word = ""
    for ch in text:
        if ch == sep:
            words.append(word)
            word = ""
        else:
            word += ch
    words.append(word)
    return words


def join(words, sep):
    out = ""
    for i in range(len(words)):
        if i > 0:
            out += sep
        out += words[i]
    return out


def reverse(items):
    out = items[:0]
    i = len(items) - 1
    while i >= 0:
        out += items[i:i + 1]
        i -= 1
    return out


sentence = "python compiles straight to assembly"
words = split(sentence, " ")
print(words)
print(join(reverse(words), " "))      # reverse a list of words ...
print(reverse(sentence))              # ... and, with the same function, a string
longest = ""
for w in words:
    if len(w) > len(longest):
        longest = w
print(f"{len(words)} words, the longest is '{longest}' with {len(longest)} letters")
