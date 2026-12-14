# Character classes and repr() agree with CPython beyond ASCII.
samples = ["abc", "héllo", "日本語", "x×y", "a→b", "Ωmega", "١٢٣", "²³", "12a", "", " ", " ",
           "ǅ", "ªº", "Ⅷ", "½", "٣a", "नमस्ते", "a_b", "𝔘𝔫𝔦", "１２３"]
for s in samples:
    print(repr(s), s.isalpha(), s.isdigit(), s.isalnum(), s.isspace())
print(["tab\t", "bell\x07", "del\x7f", "nbsp\xa0", "zero​width", "line sep", "emoji😀",
       "private", "ok é 日本"], repr("\x00\x1f"))
words = 0
for part in "Un café × deux — naïve façade, 東京 2026!".split():
    if part.isalpha():
        words += 1
print(words)
