"""Everything here must print exactly what CPython prints."""
counter = 0
GREETING = "héllo, wörld"


def bump(by):
    global counter
    counter += by
    return counter


def show(label: str, value):
    print(label, value)


def shout(s: str) -> str:
    return s if s else "(empty)"


def is_even(n) -> bool:
    return n % 2 == 0


def gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def nothing():
    pass


def many(a, b, c, d, e, f, g, h):
    return a - b * c + d // e - f % g + h


# floor division and modulo round towards -infinity
for a in range(-7, 8, 7):
    for b in range(-3, 4):
        if b != 0:
            print(a, b, a // b, a % b)

# arithmetic, precedence, unary operators, big constants
print(2 + 3 * 4 - (5 - 6) * -7, -(-3), +4, ~5, 2 ** 10, (-3) ** 3, 7 ** 0)
print(1 << 40, -1024 >> 3, 0xFF & 0x0F, 0xF0 | 0x0F, 0xFF ^ 0x0F)
print(9223372036854775807, -9223372036854775807 - 1, 123456789012345, -65537, 65536, 0)
print(abs(-5), abs(5), min(3, 1, 2), max(3, 1, 2), min(-1, -1), max(2 * 3, 7 - 2))

# booleans
print(True, False, not True, not 0, not "", not "x", 1 < 2, 2 <= 1, 3 == 3, 3 != 3)
print(True + True, True & False, True | False, True ^ True, -True)
print(1 < 2 < 3, 1 < 2 > 3, 3 > 2 >= 2 != 1, 5 < bump(1) < 0, counter)
print(0 or 5, 3 and 0, 3 and 4, 0 or 0, "" or "fallback", "a" and "b")
print(is_even(4), is_even(7), is_even(4) and is_even(6), is_even(4) == True)

# short-circuiting must not call bump()
print(False and is_even(bump(100)), True or is_even(bump(100)), counter)

# strings
print(GREETING, len(GREETING), len(""), "tab\there", 'quote"s', "back\\slash", "日本語", len("日本語"))
print("a" == "a", "a" == "b", "a" != "b", "abc" == "ab", "" == "")
print(shout(""), shout("x"), sep="|", end="!\n")
print("a", 1, True, sep="")
print()
print("no newline", end="")
print()
show("counter is", counter)
print(nothing())

# functions, recursion, globals
print(gcd(1071, 462), gcd(17, 5), many(1, 2, 3, 40, 5, 6, 4, 8))
print(bump(10), bump(-3), counter)

# loops
total = 0
for i in range(10):
    if i == 3:
        continue
    if i == 8:
        break
    total += i
print(total, i)
for i in range(10, 0, -3):
    print(i, end=" ")
print()
for i in range(5, 5):
    print("never")
for i in range(3):
    i = i * 10  # rebinding the loop variable must not affect the loop
    print(i, end=" ")
print()
n = 0
while True:
    n += 1
    if n >= 5:
        break
print(n)

# tuple assignment, annotations, conditional expressions
x, y = 1, 2
x, y = y, x
z: int = x * 10 + y
print(x, y, z, "big" if z > 20 else "small")
assert z == 21, "z should be 21"
if __name__ == "__main__":
    print("done")
