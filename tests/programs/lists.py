"""Lists: everything here must print exactly what CPython prints."""


def squares(n):
    out = []
    for i in range(n):
        out.append(i * i)
    return out


def total(xs):
    s = 0
    for x in xs:
        s += x
    return s


def sieve(n):
    is_prime = [True] * (n + 1)
    is_prime[0] = False
    is_prime[1] = False
    primes = []
    for i in range(2, n + 1):
        if is_prime[i]:
            primes.append(i)
            for j in range(i * i, n + 1, i):
                is_prime[j] = False
    return primes


def bubble_sort(xs):
    n = len(xs)
    for i in range(n):
        for j in range(n - 1 - i):
            if xs[j] > xs[j + 1]:
                xs[j], xs[j + 1] = xs[j + 1], xs[j]


def reversed_copy(xs):
    out = []
    i = len(xs) - 1
    while i >= 0:
        out.append(xs[i])
        i -= 1
    return out


def join(words, sep):
    out = ""
    for i in range(len(words)):
        if i > 0:
            out += sep
        out += words[i]
    return out


def split(s, sep):
    out = []
    word = ""
    for ch in s:
        if ch == sep:
            out.append(word)
            word = ""
        else:
            word += ch
    out.append(word)
    return out


def identity(n):
    rows = []
    for i in range(n):
        row = [0] * n
        row[i] = 1
        rows.append(row)
    return rows


def longest(words: list[str]) -> str:
    best = ""
    for w in words:
        if len(w) > len(best):
            best = w
    return best


# literals, indexing, len, printing
xs = [3, 1, 4, 1, 5, 9, 2, 6]
print(xs, len(xs), xs[0], xs[-1], xs[3], xs[-8])
print([], [True, False], ["a", "b'c", "d\"e", "new\nline"], [[1, 2], [], [3]], [[["deep"]]])
empty: list[int] = []
print(empty, len(empty), squares(0), squares(6), total(squares(6)), total([]))

# mutation
xs[0] = 30
xs[-1] = 60
xs[1] += 10
xs[2] *= xs[2]
print(xs)
ys = xs
ys.append(7)
print(xs, len(ys), ys.pop(), xs.pop(), xs)

# algorithms
print(sieve(50))
bubble_sort(xs)
print(xs, reversed_copy(xs))

# concatenation, repetition, slicing
print([1, 2] + [3], [0] * 3, 2 * [1, 2], [] + [], xs[2:4], xs[:2], xs[-2:], xs[:], xs[4:1], xs[:100])
zs = xs[:]
zs[0] = -1
print(xs[0], zs[0], len(zs))

# membership
print(4 in xs, 5 in xs, 5 not in xs, "b" in ["a", "b"], "c" in ["a", "b"], 1 in [])

# lists of strings
words = split("the quick brown fox", " ")
print(words, len(words), join(words, "-"), longest(words), words[1][0], words[-1][1:])
words[0] = "a"
words.append(words[1] + "er")
words[2] += "!"
print(words, join(reversed_copy(words), " "))
for w in words:
    print(w, len(w), end="; ")
print()

# nested lists
grid = identity(3)
print(grid, grid[1], grid[1][1], len(grid[0]))
grid[0][2] = 7
grid[2] = [9, 9]
grid.append([])
grid[3].append(5)
print(grid)
for row in grid:
    print(total(row), end=" ")
print()
table = [["a", "b"], ["c"]]
table[1].append(table[0][0] + table[0][1])
print(table, table[1][-1])

# truthiness, loops that change the list they run over
print("yes" if xs else "no", "yes" if empty else "no", not empty, bool(xs), [] or [1], [2] and [3])
countdown = [3, 2, 1]
while countdown:
    print(countdown.pop(), end=" ")
print(countdown)
growing = [1]
for g in growing:
    if g < 5:
        growing.append(g + 1)
print(growing)

# early exits while holding lists
def find(xs, target):
    for i in range(len(xs)):
        if xs[i] == target:
            return i
    return -1


def first_long(words, n):
    for w in words:
        if len(w) >= n:
            return w
    return ""


print(find(sieve(30), 13), find([], 1), first_long(split("a bb ccc dddd", " "), 3), first_long(["x"], 2) + "|")
a, b = [1], [2, 2]
a, b = b, a
print(a, b)
