# error: numbers() returns int but this returns str
def numbers(n):
    yield 1
    if n > 1:
        return 2
    return "two"


print(list(numbers(1)))
