"""What the compiler calls when a built-in is given a generator: list(g),
sum(g), any(g), `x in g`, zip(g, xs) ... as the loops they stand for. Each is
compiled for the type of values its generator gives."""


def to_list(g):
    out = []
    for x in g:
        out.append(x)
    return out


def total(g):
    result = 0
    for x in g:
        result += x
    return result


def any_true(g):
    for x in g:
        if x:
            return True
    return False


def all_true(g):
    for x in g:
        if not x:
            return False
    return True


def contains(g, item):
    for x in g:
        if x == item:
            return True
    return False


# zip() stops at the shorter side, and asks the first one first: when the
# second runs out, one value of the first is gone, as in Python.

def zip_gen_list(g, xs):
    out = []
    i = 0
    for a in g:
        if i == len(xs):
            break
        out.append((a, xs[i]))
        i += 1
    return out


def zip_list_gen(xs, g):
    out = []
    i = 0
    if len(xs) == 0:
        return out
    for b in g:
        out.append((xs[i], b))
        i += 1
        if i == len(xs):
            break
    return out


def zip_gen_gen(g, h):
    out = []
    for a in g:
        found = False
        for b in h:     # one value of h
            out.append((a, b))
            found = True
            break
        if not found:
            break
    return out
