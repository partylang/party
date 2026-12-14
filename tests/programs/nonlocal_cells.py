# nonlocal: an inner function changes a variable of the function around it.
def counter(start):
    count = start

    def bump(by):
        nonlocal count
        count += by
        return count

    def peek():
        return count

    return bump, peek


bump, peek = counter(10)
print(bump(1), bump(5), peek(), bump(-16), peek())
other, other_peek = counter(100)
print(other(1), peek(), other_peek())


def running_mean():
    total = 0.0
    n = 0

    def add(x):
        nonlocal total, n
        total += x
        n += 1
        return total / n

    return add


mean = running_mean()
print(mean(10.0), mean(20.0), mean(60.0))


def collect(words):
    longest = ""
    seen = []

    def visit(w):
        nonlocal longest
        seen.append(w)
        if len(w) > len(longest):
            longest = w

    for w in words:
        visit(w)
    return longest, len(seen)


print(collect(["pear", "fig", "banana", "kiwi"]), collect([]))


def param_cell(limit):
    def tighten(by):
        nonlocal limit
        limit -= by
        return limit
    tighten(3)
    return limit, tighten(2), limit


print(param_cell(10))


def deep():
    level = 1

    def middle():
        def inner():
            nonlocal level
            level *= 3
            return level
        return inner() + inner()

    first = middle()
    return first, level


print(deep())


def shadow():
    x = 1

    def changes():
        nonlocal x
        x = 2

    def own():
        x = 50          # its own x
        return x

    changes()
    return x, own(), x


print(shadow())


def late():
    def setter(v):
        nonlocal state
        state = v
    state = "start"
    before = state
    setter("changed")
    return before, state, (lambda: state)(), len(state)


print(late())


class Account:
    def __init__(self, balance):
        self.balance = balance

    def audit(self, amounts):
        rejected = 0

        def apply(a):
            nonlocal rejected
            if self.balance + a < 0:
                rejected += 1
            else:
                self.balance += a

        for a in amounts:
            apply(a)
        return rejected


acct = Account(100)
print(acct.audit([-50, -80, 30, -90, -5]), acct.balance)
