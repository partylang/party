"""A module of the user's own, imported by modules.py."""
ORIGIN_NAME = "origin"
calls = 0


class Vec:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __str__(self):
        return f"<{self.x}, {self.y}>"

    def plus(self, other):
        return Vec(self.x + other.x, self.y + other.y)


class GeometryError(Exception):
    pass


def manhattan(a, b):
    global calls
    calls += 1
    return abs(a.x - b.x) + abs(a.y - b.y)


def scale(v, factor=2):
    if factor == 0:
        raise GeometryError("cannot scale by zero")
    return Vec(v.x * factor, v.y * factor)


def call_count():
    return calls
