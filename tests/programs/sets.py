def show(label: str, s: set[int]):
    print(label, sorted(s), len(s))


a = {3, 1, 2, 3, 1}
b = set([2, 3, 4, 4])
empty: set[int] = set()
print(len(a), len(b), len(empty), 2 in a, 5 in a, 5 not in a, bool(a), bool(empty), not empty)
show("union", a | b)
show("inter", a & b)
show("diff", a - b)
show("sym", a ^ b)
show("methods", a.union(b).intersection([1, 2, 3, 9]).difference({2}).symmetric_difference([7]))
print(a == {1, 2, 3}, a != b, a == b, {1, 2} <= a, {1, 2} < a, a <= a, a < a, a >= {3}, a > {3}, a > a,
      a.issubset(b), {2, 3}.issubset(b), b.issuperset({4}), a.isdisjoint({7, 8}), a.isdisjoint(b), a.issubset([1, 2, 3, 4]))
print(empty, {7}, {"one"}, {(1, "a")}, set(), {True})

s = set()
for i in range(10):
    s.add(i * i % 7)
show("added", s)
s.remove(4)
s.discard(100)
s.discard(0)
show("removed", s)
c = s.copy()
c.add(50)
show("copy", c)
show("orig", s)
alias = s
s |= {40, 41}
s -= {1}
s &= {2, 40, 41, 77}
s ^= {41, 5}
show("in place", s)
show("alias", alias)
s.update([8, 9], )
s.intersection_update({8, 9, 40, 2})
s.difference_update([9])
s.symmetric_difference_update({1})
show("updated", s)
total = 0
for x in s:
    total += x
print(total, sum(s), min(s), max(s), sorted(s, reverse=True), sorted(list(s)), any(x > 30 for x in s), all(x > 30 for x in s))
s.clear()
print(len(s), s)
one = {42}
print(one.pop(), len(one))

words = "the quick brown fox jumps over the lazy dog the end".split()
unique = set(words)
print(len(words), len(unique), sorted(unique), "fox" in unique, "cat" in unique)
letters = set("mississippi")
print(sorted(letters), len(letters), sorted({w[0] for w in words}), sorted({len(w) for w in words}))
pairs = {(w[0], len(w)) for w in words}
print(len(pairs), sorted(pairs)[:3], ("t", 3) in pairs)
seen = set()
dupes = []
for w in words:
    if w in seen:
        dupes.append(w)
    seen.add(w)
print(dupes, sorted(set({"a": 1, "b": 2})), sorted(set(unique)) == sorted(unique))


class Graph:
    def __init__(self):
        self.edges = {}
        self.visited = set()

    def link(self, a: str, b: str):
        if a not in self.edges:
            self.edges[a] = set()
        if b not in self.edges:
            self.edges[b] = set()
        self.edges[a].add(b)
        self.edges[b].add(a)

    def reach(self, start: str) -> int:
        todo = [start]
        while todo:
            node = todo.pop()
            if node in self.visited:
                continue
            self.visited.add(node)
            for other in sorted(self.edges[node]):
                todo.append(other)
        return len(self.visited)


g = Graph()
for u, v in [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("c", "f")]:
    g.link(u, v)
print(g.reach("a"), sorted(g.visited), sorted(g.edges["c"]), "d" in g.visited)


def primes_below(n: int) -> set[int]:
    out = set(range(2, n))
    for k in range(2, n):
        if k in out:
            out -= set(range(k * k, n, k))
    return out


p = primes_below(60)
print(sorted(p), len(p), {2, 3, 5} <= p, p & {4, 5, 6, 7})
big = {i * 7 % 1000 for i in range(5000)}
print(len(big), sum(big), len(big - set(range(500))), len(big | set(range(990, 1010))))
