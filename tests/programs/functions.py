def double(x):
    return x * 2


def apply(f, x):
    return f(x)


def compose(f, g):
    return lambda x: f(g(x))


def make_adder(n):
    def add(x):
        return x + n
    return add


def fact(n):
    def go(k, acc):
        if k <= 1:
            return acc
        return go(k - 1, acc * k)
    return go(n, 1)


words = ["pear", "Fig", "apple", "kiwi", "Banana"]
print(sorted(words, key=len), sorted(words, key=str.lower), sorted(words, key=lambda w: w[-1], reverse=True))
print(apply(double, 21), apply(double, "ab"), apply(lambda v: v + 1, 1), apply(len, words), make_adder(5)(10))
inc = make_adder(1)
quad = compose(double, double)
print(inc(1), inc(inc(1)), quad(3), compose(inc, double)(10), fact(10), (lambda a, b=2: a ** b)(7))
print(list(map(str, [1, 2, 3])), list(map(double, [1, 2])), list(filter(lambda n: n % 2 == 0, range(10))), sum(map(len, words)))
pairs = [(2, "b"), (1, "z"), (2, "a")]
pairs.sort(key=lambda p: p[1])
print(pairs, min(words, key=len), max(words, key=lambda w: w.lower()), ", ".join(map(str.upper, words[:2])))
scale = 3
print([f(4) for f in [double, double]], list(map(lambda v: v * scale, [1, 2])), sorted([3, -1, 2], key=abs))


class Button:
    def __init__(self, label, on_click):
        self.label = label
        self.on_click = on_click

    def press(self):
        return self.on_click(self.label)


class Employee:
    def __init__(self, name, age, salary):
        self.name = name
        self.age = age
        self.salary = salary

    def __repr__(self):
        return f"{self.name}({self.age})"


def logged(fn):
    def wrapper(x):
        print("  calling with", x)
        return fn(x)
    return wrapper


def twice(fn):
    return lambda x: fn(fn(x))


def count_if(items, test):
    return len([item for item in items if test(item)])


def total_by(items, measure):
    total = 0
    for item in items:
        total += measure(item)
    return total


def pipeline(value, first, second, third):
    return third(second(first(value)))


# callbacks in objects, functions built from functions
shout = Button("ok", lambda text: text.upper() + "!")
print(shout.press(), twice(double)(5), twice(twice(make_adder(3)))(0))
traced = logged(double)
print(traced(4), logged(lambda s: s + "?")("why"))
print(pipeline(3, double, make_adder(1), str), pipeline("a b", str.upper, str.split, len))

# sorting and selecting objects and tuples
staff = [Employee("Ann", 41, 5200), Employee("Bob", 29, 4100), Employee("Cy", 35, 4100), Employee("Di", 29, 6100)]
print(sorted(staff, key=lambda e: e.age), sorted(staff, key=lambda e: (e.salary, e.name), reverse=True))
print(min(staff, key=lambda e: e.salary), max(staff, key=lambda e: e.age), count_if(staff, lambda e: e.age < 36))
print(total_by(staff, lambda e: e.salary), total_by(words, len), [e.name for e in filter(lambda e: e.salary > 5000, staff)])
staff.sort(key=lambda e: e.name, reverse=True)
print(staff, sorted({"b": 2, "a": 3, "c": 1}.items(), key=lambda kv: kv[1]), sorted("hello World", key=str.lower))

# a function that uses a variable of the function around it
def above(limit, values):
    return list(filter(lambda v: v > limit, values))


def by_column(rows):
    out = []
    for column in range(2):
        out.append(sorted(rows, key=lambda row: row[column])[0])   # used at once: the loop variable is fine
    return out


print(above(2, [1, 2, 3, 4]), above(2.5, [1.0, 3.0]), by_column([(3, 10), (1, 30), (2, 20)]))
table = {"double": double(4), "length": len("four")}
print(table, list(map(lambda kv: kv[0] + "=" + str(kv[1]), table.items())), list(map(float, ["1.5", "2"])))
