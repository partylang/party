def primes_up_to(n):
    is_prime = [True] * (n + 1)
    primes = []
    for i in range(2, n + 1):
        if is_prime[i]:
            primes.append(i)
            for j in range(i * i, n + 1, i):
                is_prime[j] = False
    return primes


primes = primes_up_to(100)
print(primes)
print(len(primes_up_to(1000000)), "primes below a million")
