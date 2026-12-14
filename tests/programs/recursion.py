"""Too deep a recursion raises RecursionError, which can be caught."""


def depth(n):
    return 1 + depth(n + 1)


def count_down(n):
    if n == 0:
        return 0
    return 1 + count_down(n - 1)


def guarded():
    try:
        return depth(0)
    except RecursionError:
        return -1


print(count_down(500), guarded(), guarded())
try:
    depth(0)
except RuntimeError as e:
    print("caught a RuntimeError; is it a RecursionError?", isinstance(e, RecursionError))
print("still running", count_down(100))
depth(0)
