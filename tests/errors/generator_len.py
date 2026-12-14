# error: generator[int] has no len()
def numbers():
    yield 1


print(len(numbers()))
