# error: local variable 'x' is used before it is assigned
def f():
    print(x)
    x = 1


f()
