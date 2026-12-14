# error: numbers() yields int and cannot also yield str
def numbers():
    yield 1
    yield "two"


print(list(numbers()))
