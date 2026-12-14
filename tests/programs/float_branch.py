def g(k: int) -> int:
    t = 0
    for i in range(k):
        t += i * 3
    return t


def f(a: float, b: float, n: int) -> int:
    v = n * 2 + 1
    w = n * 7 + 3
    u = g(n)
    if a < b:
        return u
    else:
        return v + w


print(f(1.0, 2.0, 5), f(2.0, 1.0, 5), f(3.5, 3.5, 100))
