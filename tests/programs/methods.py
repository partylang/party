"""Methods of str and list, built-in functions, None, default arguments."""


def greet(name, greeting="Hello", punctuation="!"):
    return greeting + ", " + name + punctuation


def find_first(words, start):
    for w in words:
        if w.startswith(start):
            return w
    return None


def maybe(flag):
    if flag:
        return "yes"


def describe(x=None):
    if x is None:
        return "nothing"
    return "something: " + x


def total(xs, start=0):
    for x in xs:
        start += x
    return start


# str methods
s = "  Hello, World  "
print(s.strip() + "|", s.lstrip() + "|", s.rstrip() + "|", s.upper(), s.lower(), "héllo ÀÉ".upper(), "ÀÉ x".lower())
t = "a,b,,c"
print(t.split(","), "one two  three".split(), " padded ".split(), "".split(), "x".split(","), "a--b".split("--"))
print(",".join(["x", "y", "z"]), "".join(["a", "b"]), "-".join([]), ", ".join(str(n) for n in range(4)))
print("hello".startswith("he"), "hello".startswith("lo"), "hello".endswith("lo"), "hi".endswith("high"))
print("hello".find("l"), "hello".find("z"), "banana".count("an"), "banana".count("x"), "aaa".count("aa"))
print("banana".replace("an", "AN"), "aaa".replace("a", "bb"), "abc".replace("x", "y"), "a.b".replace(".", ""))
print("123".isdigit(), "12a".isdigit(), "".isdigit(), "abc".isalpha(), "ab1".isalpha(), "ab1".isalnum(), " \t".isspace())
print("Hello".lower() == "hello", "x".upper().lower(), "a b c".replace(" ", "").upper(), "TitLe".lower().upper())

# list methods
xs = [5, 3, 8, 1]
xs.append(9)
xs.insert(0, 7)
xs.insert(2, 6)
xs.insert(100, 0)
print(xs, xs.pop(), xs.pop(0), xs.pop(2), xs)
xs.remove(8)
xs.extend([4, 4])
print(xs, xs.index(4), xs.count(4), xs.count(99), len(xs))
xs.sort()
print(xs, sorted([3, 1, 2], reverse=True), sorted("banana"), sorted(["b", "A", "a"]), sorted({"k": 1, "j": 2}))
xs.reverse()
ys = xs.copy()
ys.clear()
print(xs, ys, list(reversed([1, 2, 3])), list(range(5)), list(range(10, 0, -3)), list("hey"))
words = ["pear", "fig", "apple"]
words.sort()
words.sort(reverse=True)
print(words, min(words), max(words), min([3, 1, 2]), max([3, 1, 2]), sum([1, 2, 3]), sum([]), list())
del xs[0]
del xs[-1]
print(xs, [1, 2] * 2 + [3], [[1, 2], [3]] == [[1, 2], [3]], [[1], [2]].index([2]))
nested = [[3, 1], [2]]
nested.sort()
nested[1].sort()
print(nested, nested.pop().pop(), nested)

# default and keyword arguments
print(greet("Ann"), greet("Bob", "Hi"), greet("Cy", punctuation="?"), greet(greeting="Yo", name="Di"))
print(total([1, 2, 3]), total([1, 2, 3], 10), total(start=5, xs=[]))

# None
found = find_first(["apple", "banana"], "b")
missing = find_first(["apple", "banana"], "z")
print(found, missing, found is None, missing is None, missing is not None, found == None, missing != None)
print(maybe(True), maybe(False), describe(), describe("x"), None, [None, None], str(None))
current = None
for w in ["a", "bb", "ccc"]:
    if current is None or len(w) > len(current):
        current = w
print(current, "set" if current else "unset", "set" if missing else "unset", not missing)
lookup = {"a": "x"}
print(lookup.get("a"), lookup.get("b"), lookup.get("b") is None, lookup.get("b", "default"))

# conversions and formatting
print(str([1, 2]), str((1, "a")), str({"k": [1]}), repr("q'uote"), repr("plain"), str(True) + str(12), repr(5))
n, name, flag = 42, "ann", True
print(f"[{n:5}] [{n:<5}] [{n:^6}] [{n:05}] [{-n:05}] [{name:>6}] [{name:6}] [{name:*^9}] [{flag}] [{name!r}]")
print(f"{[1, 2]} {(n, name)} {{literal}} {n + 1} {name.upper()} {len(name):3}|")
print(bool(0), bool(3), bool(""), bool("x"), bool([]), bool([0]), int("7") + int(True), abs(-3), ord("a"), chr(98))
a = b = c = 5
a += 1
print(a, b, c, isinstance(a, int), isinstance(name, str), isinstance(name, int), isinstance(xs, list))
