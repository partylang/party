"""List and dict comprehensions, sum, min, max, any."""


def run(n):
    squares = [i * i for i in range(n)]
    evens = [s for s in squares if s % 2 == 0]
    table = {i: s for i, s in enumerate(squares) if i % 10 == 0}
    names = [str(i) for i in range(0, n, 7)]
    total = sum(len(name) for name in names)
    return len(evens), len(table), total, sum(evens) % 1000, max(squares), min(len(x) for x in names)


result = (0, 0, 0, 0, 0, 0)
for round in range(25):
    result = run(300000)
print(result, any(x > 2 for x in [1, 2, 3]))
