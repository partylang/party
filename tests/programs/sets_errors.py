# What sets raise, and what the compiler lets through to run time.
s = {1, 2, 3}
try:
    s.remove(99)
except KeyError as e:
    print("KeyError", e)
s.clear()
try:
    s.pop()
except KeyError as e:
    print("KeyError", e)
names = {"ada", "bob"}
try:
    names.remove("eve")
except KeyError as e:
    print("KeyError", e, len(names))
first = {5}
print(first.pop(), len(first), sorted(names))
