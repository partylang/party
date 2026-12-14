# error: Nonlocal statements are not supported
def counter():
    count = 0

    def step():
        nonlocal count
        count += 1
        return count

    return step()


print(counter())
