"""A list made by repeating one item: of every kind of item, and changed afterwards."""


class Thing:
    def __init__(self, n):
        self.n = n


zeros = [0] * 5
ones = [1] * 5
flags = [True] * 4
off = [False] * 3
floats = [0.0] * 4
halves = [0.5] * 3
minus = [-0.0] * 2
words = ["ab"] * 3
nothing = [None] * 3
thing = Thing(7)
things = [thing] * 3
rows = [[1, 2]] * 3
print(zeros, ones, flags, off, floats, halves, minus, words, nothing)
zeros[2] = 9
ones[0] += 4
floats[1] = 2.5
halves[2] *= 4.0
words[1] = words[1] + "c"
print(zeros, ones, floats, halves, words)
things[0].n = 8
print([t.n for t in things], thing.n, len(things))
rows[0].append(3)                 # the same list three times
print(rows)
print([7] * 0, [7] * -2, [7] * 1, ["x"] * 1, [1, 2] * 3, [] * 4, len([0.0] * 100000), sum([3] * 1000))
big = [1.5] * 4097
big[4096] = 2.0
print(big[0], big[4095], big[4096], len(big))
n = 6
grid = [[0] * n for _ in range(3)]
grid[1][2] = 5
print(grid)
total = 0
for size in range(0, 70):
    xs = [size] * size
    total += sum(xs) + len(xs)
print(total)
