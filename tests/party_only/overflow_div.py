# exit: 1
# stderr: OverflowError
# stdout: 7 -7 0 -9223372036854775807
smallest = -9223372036854775807 - 1
minus_one = -1
print(-7 // minus_one, 7 // minus_one, 7 % minus_one, (smallest + 1) // 1)
print(smallest // minus_one)
