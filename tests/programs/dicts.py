"""Dicts, tuples and comprehensions: must print exactly what CPython prints."""


def word_counts(text):
    counts = {}
    for word in text.split():
        counts[word] = counts.get(word, 0) + 1
    return counts


def invert(d):
    out = {}
    for k, v in d.items():
        out[v] = k
    return out


def divmod_(a, b):
    return a // b, a % b


def min_max(xs):
    lo, hi = xs[0], xs[0]
    for x in xs:
        if x < lo:
            lo = x
        if x > hi:
            hi = x
    return lo, hi


def fib_memo(n, memo):
    if n < 2:
        return n
    if n in memo:
        return memo[n]
    memo[n] = fib_memo(n - 1, memo) + fib_memo(n - 2, memo)
    return memo[n]


# dicts: literals, lookup, update, membership, len, printing
ages = {"ann": 31, "bob": 25, "cy": 40}
print(ages, len(ages), ages["bob"], "ann" in ages, "dan" in ages, "dan" not in ages)
ages["dan"] = 19
ages["bob"] += 1
ages["ann"] = ages["ann"] * 2
print(ages, ages.get("zed", -1), ages.get("cy", -1))
del ages["cy"]
print(ages.pop("ann"), ages.pop("nobody", 0), ages, len(ages))
empty = {}
print(empty, len(empty), not empty, bool(ages), {1: "one", 2: "two"}, {True: [1], False: []})

# iteration keeps insertion order
for name in ages:
    print(name, ages[name], end="; ")
print()
for name, age in ages.items():
    print(f"{name}={age}", end=" ")
print()
print(list(ages.keys()), list(ages.values()), list(ages.items()), sorted(ages), list(ages))

# counting, inverting, nested values
counts = word_counts("the cat and the hat and the bat")
print(counts, invert({"a": 1, "b": 2}), counts == {"the": 3, "cat": 1, "and": 2, "hat": 1, "bat": 1})
groups = {}
for word in ["apple", "avocado", "banana", "blueberry", "cherry"]:
    first = word[0]
    if first not in groups:
        groups[first] = []
    groups[first].append(word)
print(groups, groups["b"][1], len(groups["a"]))
table = {"x": {"y": 1}}
table["x"]["z"] = 2
table["w"] = {}
print(table, table["x"]["z"])

# many keys: growth, deletion, reinsertion
squares = {}
for i in range(2000):
    squares[i] = i * i
for i in range(0, 2000, 2):
    del squares[i]
for i in range(0, 100, 2):
    squares[i] = -i
print(len(squares), squares[1999], squares[98], 1000 in squares, 1001 in squares, sum(squares.values()))
memo = {}
print(fib_memo(80, memo), len(memo))
names = {}
for i in range(500):
    names["key" + str(i)] = i
print(len(names), names["key499"], names.get("key500", -1), "key250" in names)

# tuples
point = (3, 4)
x, y = point
print(point, x, y, point[0], point[-1], len(point), (1,), (), ("a", 1, True, [2], (3, 4)))
q, r = divmod_(17, 5)
lo, hi = min_max([5, 3, 9, 1, 7])
print(q, r, lo, hi, divmod_(-7, 2), min_max([4]))
pairs = [(2, "b"), (1, "z"), (2, "a"), (1, "a")]
pairs.sort()
print(pairs, pairs[0] < pairs[1], (1, 2) == (1, 2), (1, 2) != (1, 3), (1, 2) < (1, 3), [1, 2] == [1, 2], [1] < [1, 0])
for number, letter in pairs:
    print(number, letter, end=" ")
print()
first, second = "ab", "cd"
a, b, c = [1, 2, 3]
left, right = "key=value".split("=")
print(first, second, a, b, c, left, right)

# tuples as dict keys
grid = {}
for i in range(3):
    for j in range(3):
        grid[(i, j)] = i * 3 + j
print(grid[(1, 2)], (2, 2) in grid, (3, 0) in grid, len(grid), grid)
seen = {}
seen[("a", 1)] = True
print(seen, ("a", 1) in seen, ("a", 2) in seen)

# enumerate, zip
for i, word in enumerate(["x", "y", "z"]):
    print(i, word, end=" ")
for i, ch in enumerate("hey", 1):
    print(i, ch, end=" ")
print()
print(list(zip([1, 2, 3], ["a", "b"])), [a + b for a, b in zip([1, 2], [10, 20])])

# comprehensions
nums = [1, 2, 3, 4, 5, 6]
print([n * n for n in nums], [n for n in nums if n % 2 == 0], [str(n) + "!" for n in nums if n > 4])
print([i * j for i in range(1, 4) for j in range(1, 4) if i != j], [[0] * 2 for _ in range(2)])
print({n: n * n for n in nums if n < 4}, {w: len(w) for w in ["a", "bb"]}, [c.upper() for c in "abc"])
print(sum(n * n for n in nums), sum([n for n in nums if n > 3]), max(nums), min(nums), max(n % 4 for n in nums))
print(any(n > 5 for n in nums), any(n > 6 for n in nums), all(n > 0 for n in nums), all(n > 1 for n in nums))
n = 100
print([n for n in range(3)], n)

# membership in literals
vowels = 0
for ch in "comprehension":
    if ch in ("a", "e", "i", "o", "u"):
        vowels += 1
print(vowels, 3 in [1, 2, 3], 4 in (1, 2, 3), "x" in ["x"], (1, 2) in [(1, 2), (3, 4)])
