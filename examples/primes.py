def is_prime(n) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def main():
    count = 0
    for n in range(100):
        if is_prime(n):
            print(n, end=" ")
            count += 1
    print()
    print(count, "primes below 100")


if __name__ == "__main__":
    main()
