"""Generators: primes from an endless stream"""


def numbers(start):
    n = start
    while True:
        yield n
        n += 1


def primes():
    found = []
    for n in numbers(2):
        if all(n % p != 0 for p in found if p * p <= n):
            found.append(n)
            yield n


total = 0
count = 0
for p in primes():
    total += p
    count += 1
    if count == 6000:
        break
print(count, "primes, the last is", p, "and they add up to", total)
