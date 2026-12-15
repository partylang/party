"""min() and max() of floats when one is nan, and of zeros of both signs: a later value only wins
when it is strictly smaller or greater, so a nan never does and never gives way."""
import math


def main():
    nan = float("nan")
    values = [0.5, nan, 1.0, -0.0, 0.0, -2.0, nan]
    for a in values:
        for b in values:
            print(a, b, max(a, b), min(a, b), max(a, b, 0.25), min(0.25, a, b))
    print(max(values), min(values))


main()
