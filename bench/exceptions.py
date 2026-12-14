"""Raising and catching exceptions."""


class Invalid(Exception):
    pass


def check(n):
    if n % 3 == 0:
        raise Invalid("multiple of three")
    return n


def run(n):
    ok = 0
    bad = 0
    for i in range(n):
        try:
            ok += check(i) % 2
        except Invalid:
            bad += 1
    return ok, bad


print(run(6000000))
