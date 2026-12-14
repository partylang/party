"""Corner cases of integer arithmetic and of generic functions."""


def div(a, b):
    return a // b


def mod(a, b):
    return a % b


def first(xs):
    return xs[0]


def twice(x):
    return x + x


def describe(x):
    return f"<{x}>"


def empty():
    return []


big = 9223372036854775807
small = -big - 1
print(div(7, -1), div(-7, -1), mod(7, -1), mod(-7, -1), div(big, -1), mod(small, -1), div(small, 1))
print(div(small, 2), mod(small, 3), div(big, small), mod(big, small), div(small, big), mod(small, big))
print(1 << 62, (1 << 62) >> 61, -1 >> 70, 5 >> 64, -8 >> 1, 1 << 0, big >> 62, small >> 63)
print(abs(-big), -big, big - big, small + big, big // 3 * 3 + big % 3 == big)

# one function, several types: each combination is compiled separately
print(twice(21), twice("ab"), twice([1, 2]), twice(True), twice([[1]]))
print(first([1, 2]), first(["x", "y"]), first("hello"), first([[1], [2]]), first([True]))
print(describe(1), describe("s"), describe(False), describe(describe(2)))
nums = empty()
nums.append(1)
names = empty()
names.append("n")
print(nums, names, empty(), len(empty()))

# values of unknown type become known later
later = []
print(later, len(later))
later.append("now a list of str")
print(later)
