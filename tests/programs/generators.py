# Generators: functions with yield, generator expressions, and everything
# that consumes them. This file is run with the leak check, so every
# generator here, finished or abandoned, has to give back what it held.
# (No exception handling in here: that is in generators_exc.py.)


def count_up(n):
    i = 0
    while i < n:
        yield i
        i += 1


def words():
    yield "alpha"
    yield "beta"
    yield "gamma"


def naturals():
    n = 0
    while True:
        yield n
        n += 1


def fib():
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b


def islice(src, start, stop):
    i = 0
    for x in src:
        if i >= stop:
            return
        if i >= start:
            yield x
        i += 1


# ---- the basics: for, next, list and friends ------------------------------

for x in count_up(5):
    print(x, end=" ")
print()

g = count_up(3)
print(next(g), next(g), next(g))
print(next(g, -1), next(g, -1))
print(list(count_up(4)), sum(count_up(101)), sorted(words(), reverse=True))
print(", ".join(words()), max(count_up(7)), min(words()), len(list(words())))
print(max(words(), key=len), sorted(count_up(6), key=lambda v: -v))
print(list(count_up(0)), sum(count_up(0)), next(count_up(0), 42))

for f in fib():         # an infinite generator, left early
    if f > 100:
        break
    print(f, end=" ")
print()
print(list(islice(naturals(), 5, 10)), list(islice(fib(), 10, 15)))

for w in words():
    for c in islice(words(), 0, 2):     # a fresh generator in every round
        print(w[0] + c[0], end=" ")
print()

for i, w in enumerate(words()):
    print(i, w, end="; ")
for i, w in enumerate(words(), 10):
    print(i, w, end="; ")
print()
print(list(zip(naturals(), ["a", "b", "c"])), list(zip(["x", "y"], naturals())))
print(list(zip(naturals(), islice(naturals(), 10, 13))), list(zip(count_up(0), words())))
print(3 in count_up(5), 7 in count_up(5), "beta" in words(), "delta" not in words())
big = naturals()
print(500 in big, next(big), any(naturals()), all(naturals()))
print(any(count_up(1)), all(islice(naturals(), 1, 5)), any(count_up(0)), all(count_up(0)))
one, two, three = count_up(3)
first, second = islice(fib(), 20, 22)
print(one, two, three, first, second)
xs = [0]
xs.extend(islice(naturals(), 1, 4))
print(xs, list(map(str, count_up(3))), list(filter(lambda v: v % 2 == 1, count_up(7))))
if big:
    print("a generator counts as true")
maybe = None
print(maybe is None)
maybe = naturals()
print(maybe is None, maybe is not None, next(maybe), maybe.__next__(), next(iter(maybe)))


# ---- one type per generator, any type -------------------------------------

def halves(n):
    for i in range(n):
        yield i / 2


def pairs(names):
    for i, name in enumerate(names):
        yield (i, name.upper())


def rows(n):
    row = [1]
    for _ in range(n):
        yield row
        row = [1] + [row[i] + row[i + 1] for i in range(len(row) - 1)] + [1]


def flags(n):
    for i in range(n):
        yield i % 3 == 0


def lookups():
    yield {"a": 1}
    yield {"b": 2, "c": 3}


def nothing_much():
    yield
    yield


def some_missing():
    yield "here"
    yield None
    yield "there"


print(list(halves(5)), sum(halves(5)), max(halves(4)))
for i, name in pairs(["ada", "bob"]):
    print(i, name)
print(list(rows(5)))
print(list(flags(5)), list(lookups()), list(nothing_much()))
for s in some_missing():
    print(s is None, s)


class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __str__(self):
        return f"({self.x}, {self.y})"


def diagonal(n):
    for i in range(n):
        yield Point(i, i * i)


for p in diagonal(3):
    print(p, end=" ")
print(sum(p.y for p in diagonal(5)))


# ---- generators as values: variables, arguments, results, containers ------

def total(numbers):
    result = 0
    for v in numbers:
        result += v
    return result


def make(kind, n):
    if kind == "squares":
        return (i * i for i in range(n))
    return countdown(n)


def countdown(n):
    while n > 0:
        yield n
        n -= 1


def evens(src):
    for v in src:
        if v % 2 == 0:
            yield v


def scaled(src, k):
    for v in src:
        yield v * k


print(total(count_up(10)), total(countdown(4)), total([1, 2, 3]))
for kind in ["squares", "down"]:
    print(kind, list(make(kind, 4)))
print(list(scaled(evens(count_up(10)), 3)))     # generators feeding generators
table = {"up": count_up(3), "down": countdown(3)}
print(next(table["up"]), next(table["down"]), next(table["up"]), next(table["down"]))
several = [fib(), naturals(), countdown(2), (q * q for q in range(3))]
while several:      # round robin: several alive at once, some ending earlier
    alive = []
    for gen in several:
        v = next(gen, -1)
        if v >= 0:
            print(v, end=" ")
            if v < 5:
                alive.append(gen)
    several = alive
print()
left = count_up(4)
right = left        # two names, one generator
print(next(left), next(right), next(left), list(right), list(left))


# ---- methods, __iter__, closures -------------------------------------------

class Tree:
    def __init__(self, value):
        self.value = value
        self.kids = []

    def add(self, value):
        kid = Tree(value)
        self.kids.append(kid)
        return kid

    def walk(self):
        yield self.value
        for kid in self.kids:
            yield from kid.walk()

    def __iter__(self):
        for kid in self.kids:
            yield kid


root = Tree("root")
branch = root.add("a")
branch.add("a1")
branch.add("a2")
root.add("b")
print(list(root.walk()))
for kid in root:
    print(kid.value, len(kid.kids), end="; ")
print()


def multiples(k, n):
    def gen(limit):
        for i in range(limit):
            yield i * k
    return list(gen(n))


def lazy_multiples(k):
    def gen(limit):
        for i in range(limit):
            yield i * k
    return gen


print(multiples(3, 4), list(lazy_multiples(5)(3)))


# ---- generator expressions as values --------------------------------------

nums = [1, 2, 3, 4]
squares = (x * x for x in nums)
print(next(squares), list(squares), next(squares, -1))
offset = 10
shifted = (x + offset for x in range(5) if x % 2 == 0)
for v in shifted:
    print(v, end=" ")
print()
print(total(x * 2 for x in nums), total(p * q for p in nums for q in nums if p < q))
named = ((n, str(n) * n) for n in nums)
for n, text in named:
    print(n, text, end="; ")
print()


def table_of(n):
    m = n * 2
    cells = (i * m for i in range(n))       # uses a local of the function around it
    return list(cells)


print(table_of(4), list(i + j for i, j in enumerate(nums, 1)))
print(3 in (x for x in nums), 7 in (x for x in nums))
t0, t1, t2 = (x * 3 for x in range(3))
print(t0, t1, t2, sum(x / 4 for x in range(5)), list([i] * i for i in range(4)))
lengths = (len(w) for w in words())
doubled = (n * 2 for n in lengths)          # an expression over an expression
print(list(doubled), list(c.upper() for c in "abc"), sorted(k for k in {"b": 1, "a": 2}))
print(sum(x for x in nums), any(x > 3 for x in nums), all(x > 3 for x in nums), max(x % 3 for x in nums))


# ---- yield from, recursion ---------------------------------------------------

def chain(a, b):
    yield from a
    yield from b
    yield from range(2)
    yield from [100, 200]
    yield from (7, 8)


def letters():
    yield from "ab"
    yield from {"k": 1}
    yield from words()


def flatten(depth):
    if depth == 0:
        yield 0
        return
    yield depth
    yield from flatten(depth - 1)
    yield depth


def inorder(lo, hi):
    if lo >= hi:
        return
    mid = (lo + hi) // 2
    yield from inorder(lo, mid)
    yield mid
    yield from inorder(mid + 1, hi)


def deep(n):
    if n > 0:
        yield from deep(n - 1)
    yield n


def permutations(items):
    if len(items) <= 1:
        yield items
        return
    for i in range(len(items)):
        for rest in permutations(items[:i] + items[i + 1:]):
            yield [items[i]] + rest


def depth_of(n):        # an ordinary recursive function, called from a generator
    if n == 0:
        return 0
    return 1 + depth_of(n - 1)


def depths(n):
    for i in range(n):
        yield depth_of(i * 100)


print(list(chain([1, 2], (x for x in [3, 4]))), list(letters()))
print(list(flatten(4)), list(inorder(0, 10)), sum(inorder(0, 10000)))
print(sum(deep(500)), list(permutations([1, 2, 3])), list(depths(5)))
print(sum(count_up(10000)), len(list(count_up(10000))), sum(1 for _ in permutations([1, 2, 3, 4, 5, 6])))


# ---- send and close ----------------------------------------------------------

def averager():
    total = 0.0
    count = 0
    avg = 0.0
    while True:
        x = yield avg
        total += x
        count += 1
        avg = total / count


def echo():
    got = "nothing"
    while True:
        got = yield "echo " + str(got)
        if got is None:
            got = "none"


def collector():
    seen = []
    while True:
        item = yield seen
        seen = seen + [item]


avg = averager()
print(next(avg), avg.send(10.0), avg.send(20.0), avg.send(60.0))
avg.close()
print(next(avg, -1.0))
e = echo()
print(next(e), e.send("hi"), next(e), e.send("bye"), e.send(None))
col = collector()
next(col)
print(col.send("a"), col.send("b"))
col.send("c")           # holds a list when the program ends
ignored = count_up(3)
print(next(ignored), ignored.send(99), next(ignored))   # sent to a yield that does not look


# ---- return values, and yield from passing send() on ---------------------------

def counted(items):
    n = 0
    for item in items:
        yield item
        n += 1
    return n


def twice(items):
    one = yield from counted(items)
    two = yield from counted(items)
    return one + two


def reporting(items):
    passed = yield from twice(items)
    print("items passed on:", passed)
    nothing = yield from ["tail"]
    plain = yield from no_result()
    print(nothing, plain)


def no_result():
    yield "last"
    return


def inner_task(n):
    seen = 0
    for i in range(n):
        got: str = yield i
        if got is not None:
            seen += len(got)
    return "saw " + str(seen)


def outer_task(n):
    first_result = yield from inner_task(n)
    yield -1
    second_result = yield from inner_task(1)
    return [first_result, second_result]


def top_task(n):
    both = yield from outer_task(n)
    print("results:", both)


def mean():
    total = 0.0
    n = 0
    while True:
        x = yield
        if x < 0.0:
            return total / n
        total += x
        n += 1


def means(results):
    while True:
        m = yield from mean()
        results.append(m)


def reads_nothing():
    x = yield 1
    print(x, x is None)
    y = yield 2
    if y is None:
        print("nothing was sent")


print(list(reporting(["a", "b", "c"])))
print(list(top_task(3)))
task = top_task(2)
print(next(task), task.send("xx"), task.send("yyy"), next(task), next(task, -9))
unfinished = counted([1, 2])    # holds its list, and later its result, to the end
print(next(unfinished))
ran_out = counted(["x"])
print(list(ran_out))            # the returned count is never asked for
found = []
collecting = means(found)
next(collecting)
for value in [1.0, 2.0, 3.0, -1.0, 10.0, 20.0, -1.0]:
    collecting.send(value)
print(found)
collecting.close()
print(list(reads_nothing()))


# ---- together with sets, *args, nonlocal, match, starred forms, walrus ---------

def thirds(n):
    for i in range(n):
        yield i % 3


def doubled_all(*parts):
    for part in parts:
        yield part * 2


def stepping():
    count = 0

    def step(n):
        nonlocal count
        for _ in range(n):
            count += 1
            yield count

    return list(step(2)) + list(step(3)) + [count]


def sizes(numbers):
    for number in numbers:
        match number:
            case 0:
                yield "zero"
            case 1 | 2:
                yield "small"
            case _:
                yield "big"


print(sorted(set(thirds(7))), sorted({v * 2 for v in thirds(5)}), set(v for v in thirds(4)) == {0, 1, 2})
print(list(doubled_all(1, 2, 3)), list(doubled_all()), list(doubled_all("a")), stepping())
print(list(sizes([0, 1, 5, 2])))
head, *tail = thirds(5)
print(head, tail, [*thirds(4), 9], [tens for v in thirds(6) if (tens := v * 10) > 0])
ones = (v for v in range(10) if (rest_of := v % 4) == 1)
some = {1, 2}
some.update(thirds(9))
print(list(ones), sorted(some), f"{sum(v / 3 for v in thirds(5)):.3f}")


# ---- abandoned generators give back what they hold -------------------------

class Resource:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        print("open", self.name)
        return self

    def __exit__(self, kind, error, trace):
        print("shut", self.name)
        return False


def reading(name, n):
    with Resource(name) as res:
        for i in range(n):
            yield res.name + ":" + str(i)


def chunks(items, size):
    cur = []
    for item in items:
        cur.append(item)
        if len(cur) == size:
            yield cur
            cur = []
    if cur:
        yield cur


def labelled(n):
    for i in range(n):
        names = [str(j) * i for j in range(3)]
        for part in chunks(names, 2):
            yield (i, part)


print(list(reading("whole", 2)))
part = reading("part", 5)
print(next(part), next(part))
part = None             # the last reference goes: the with block is left
print("dropped")
for line in reading("loop", 5):
    print(line)
    break
print("left the loop")
shut = reading("closed", 5)
print(next(shut))
shut.close()
shut.close()
print(next(shut, "nothing more"))
never_started = reading("unused", 3)
never_started.close()
print(next(never_started, "never ran"))
unused = labelled(100)
started = labelled(100)
print(next(started), next(started), next(started))
for t in labelled(4):
    if t[0] == 2:
        break
kept = [labelled(3), labelled(4)]
print(next(kept[0]), list(islice(labelled(50), 3, 6)))
pending = islice(labelled(50), 0, 30)
print(next(pending))
upper = (s.upper() for s in ["x", "y", "z"])
print(next(upper))
