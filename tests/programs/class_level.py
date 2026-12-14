# Class constants, static methods, class methods and properties.
import math


class Circle:
    PI = 3.14159
    UNITS = "cm"
    count = 0
    LIMIT: int = 3
    DOUBLE = LIMIT * 2

    def __init__(self, r):
        self.r = r
        Circle.count += 1

    @property
    def area(self):
        return Circle.PI * self.r * self.r

    @property
    def label(self):
        return f"{self.r}{self.UNITS}"

    @staticmethod
    def clamp(x, low, high):
        return max(low, min(x, high))

    @classmethod
    def unit(cls):
        return cls(1)

    @classmethod
    def many(cls, n):
        return [cls(i) for i in range(1, n + 1)]

    def too_big(self):
        return self.r > self.LIMIT or self.r > Circle.DOUBLE

    def shrink(self):
        return Circle(self.clamp(self.r, 0, Circle.LIMIT))


class Ring(Circle):
    HOLE = 1

    def __init__(self, r):
        self.r = r
        self.inner = Ring.HOLE

    @property
    def area(self):
        return Ring.PI * (self.r * self.r - self.inner * self.inner)


c = Circle(2)
print(c.area, c.label, Circle.clamp(15, 0, 10), c.clamp(-5, 0, 10), Circle.count, Circle.PI, Circle.UNITS)
u = Circle.unit()
group = Circle.many(4)
print(u.r, u.area, [x.r for x in group], Circle.count, [x.too_big() for x in group], group[3].shrink().r)
ring = Ring(3)
print(ring.area, ring.label, Ring.HOLE, Ring.LIMIT, ring.too_big(), Circle.DOUBLE)
Circle.LIMIT = 10
print(group[3].too_big(), Circle.LIMIT, math.floor(c.area))
shapes = [Circle(1), Ring(2)]
print([round(s.area, 3) for s in shapes], Circle.count)
