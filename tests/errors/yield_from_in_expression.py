# error: `yield from` inside a larger expression is not supported
def inner():
    yield 1
    return 2


def outer():
    print((yield from inner()))


print(list(outer()))
