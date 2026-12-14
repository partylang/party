# * and ** outside calls
first, *rest = [1, 2, 3, 4]
*start, last = [1, 2, 3, 4]
head, *middle, tail = [1, 2, 3, 4, 5]
a, *b = [9]
print(first, rest, start, last, head, middle, tail, a, b)
x, *ys, z = (1, 2, 3, 4)
w, *vs = ("only",)
print(x, ys, z, w, vs)
name, *words = "the quick brown fox".split()
print(name, words)
try:
    one, two, *more = [1]
except ValueError as e:
    print("ValueError", e)
xs = [1, 2]
ys2 = [3, 4]
print([*xs, *ys2], [0, *xs, 9], [*xs], [*"ab", *"cd"], [5, *range(3)], [*{"k": 1}], sorted({*xs, 2, 7, *ys2}))
t = (1, "a")
u = (*t, 2.5)
v = (0, *t, *t)
print(u, v, len(v))
base = {"a": 1, "b": 2}
print({**base}, {**base, "c": 3}, {"a": 0, **base}, {**base, **{"b": 20, "z": 26}})
for i, (p, *q) in enumerate([[1, 2, 3], [4]]):
    print(i, p, q)


def spread(*args):
    return [*args, *args]


print(spread(1, 2), spread("a"))
