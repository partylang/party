"""Anything else still runs: json, mixed lists and big integers go through the Python inside the binary"""
import json


def primes_below(limit):
    count = 0
    for n in range(2, limit):
        d = 2
        prime = True
        while d * d <= n:
            if n % d == 0:
                prime = False
                break
            d += 1
        if prime:
            count += 1
    return count


record = json.loads('{"name": "Party", "tags": ["python", "arm64"], "stars": null}')
mixed = [1, "two", 3.0, None]
print(record["name"], record["tags"], mixed, 2 ** 100)
print(primes_below(300000), "primes below 300000")
