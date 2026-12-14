# error: `yield` inside a larger expression is not supported
def numbers():
    total = 1 + (yield 1)
    yield total


print(list(numbers()))
