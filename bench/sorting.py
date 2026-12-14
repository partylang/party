"""Sorting numbers, strings and tuples."""


def numbers(n):
    out = []
    seed = 42
    for i in range(n):
        seed = (seed * 1103515245 + 12345) % 2147483648
        out.append(seed % 1000000)
    return out


nums = numbers(1000000)
ordered = sorted(nums)
words = ["k" + str(n) for n in nums[:400000]]
words.sort()
pairs = [(n % 100, n) for n in nums[:400000]]
pairs.sort(reverse=True)
print(ordered[0], ordered[-1], ordered[500000], words[0], words[-1], pairs[0], pairs[-1])
