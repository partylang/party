"""Integer arithmetic in a tight loop."""


def steps(n):
    count = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        count += 1
    return count


best = 0
for start in range(1, 500000):
    s = steps(start)
    if s > best:
        best = s
print(best)
