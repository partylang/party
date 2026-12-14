# exit: 1
# stderr: OverflowError
# stdout: 4611686018427387904
x = 2 ** 62
print(x)
print(x * 2)
print("unreachable")
