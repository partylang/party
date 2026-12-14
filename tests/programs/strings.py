"""Strings: everything here must print exactly what CPython prints."""
greeting = "hello"
name = "wörld"


def greet(who):
    return greeting + ", " + who + "!"


def repeat(s, n):
    out = ""
    for i in range(n):
        out += s
    return out


def reverse(s):
    out = ""
    for ch in s:
        out = ch + out
    return out


def is_palindrome(s):
    return s == reverse(s)


def count(s, ch):
    n = 0
    for c in s:
        if c == ch:
            n += 1
    return n


def caesar(s, shift):
    out = ""
    for ch in s:
        code = ord(ch)
        if 97 <= code <= 122:
            out += chr((code - 97 + shift) % 26 + 97)
        else:
            out += ch
    return out


def digits(n):
    s = str(n)
    total = 0
    for ch in s:
        total += int(ch)
    return total


# concatenation, repetition, len
print(greet(name), len(greet(name)))
print(repeat("ab", 3), "-" * 10, 3 * "xy", "z" * 0 + "|", "n" * -2 + "|")
print(len(""), len("日本語"), "日本語" + "!")

# comparison
print("a" == "a", "a" != "a", "abc" < "abd", "abc" < "ab", "Z" < "a", "" < "a", "b" >= "b", "b" > "a")
print(greeting == "hello", greeting + "" == greeting, "hel" + "lo" == greeting)

# indexing and slicing
s = "hello, wörld"
print(s[0], s[4], s[-1], s[-12], s[7:], s[:5], s[1:4], s[-5:], s[:-7], s[3:3] + "|", s[5:2] + "|")
print(s[:100], s[-100:2], s[100:] + "|", s[:], s[8], len(s[7:]))

# iteration
print(reverse(s), is_palindrome("racecar"), is_palindrome(s), count(s, "l"), count(s, "ö"))
for ch in "añ日":
    print(ch, ord(ch), chr(ord(ch) + 1), end=" | ")
print()

# conversions
print(str(42) + str(-7) + str(0), str(True), str(False) + "!", str("s"))
print(str(9223372036854775807), str(-9223372036854775807 - 1), len(str(-12345)))
print(int("42") + 1, int("-17"), int("  +8  "), int("0"), int(str(123456789)) * 2, int(True))
print(digits(98765), caesar("hello, world", 3), caesar(caesar("round trip", 5), 21))

# f-strings
n = 3
print(f"{greeting} has {len(greeting)} letters; n={n}, n*2={n * 2}, {n > 2}")
msg = f"<{greeting}|{n}|{True}|{s[:2]}>"
print(msg, len(msg), f"", f"plain", f"{n}{n}{n}")

# membership
print("ell" in greeting, "xyz" in greeting, "" in greeting, "lo" not in greeting, greeting in greeting)

# truthiness, and/or, conditional expressions
empty = ""
print(empty or "fallback", greeting or "fallback", greeting and "second", empty and "second", "|")
print("yes" if greeting else "no", "yes" if empty else "no", not empty, not greeting, bool(empty), bool(greeting))
if greeting and not empty:
    print("truthy")
while empty:
    print("never")

# globals are reassigned inside functions
def shout():
    global greeting
    greeting = greeting + "!"


shout()
shout()
print(greeting, greet("you"))

# quotes, escapes, a long string
print("tab\there", 'quote"s', "it's", "back\\slash", "line\nbreak")
long = repeat("0123456789", 500)
print(len(long), long[4990:], long[:10] == long[10:20])
a, b = "first", "second"
a, b = b, a
print(a, b)
