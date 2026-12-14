# isinstance() narrows a variable inside the branch it guards.
class Shape:
    def __init__(self, name):
        self.name = name

    def describe(self):
        return "a " + self.name


class Circle(Shape):
    def __init__(self, r):
        self.name = "circle"
        self.r = r

    def area(self):
        return 3 * self.r * self.r


class Rect(Shape):
    def __init__(self, w, h):
        self.name = "rect"
        self.w = w
        self.h = h


def size(s: Shape) -> int:
    if isinstance(s, Circle):
        return s.area() + s.r
    elif isinstance(s, Rect):
        return s.w * s.h
    return 0


def wide(s: Shape) -> bool:
    return isinstance(s, Rect) and s.w > s.h


shapes = [Circle(2), Rect(3, 4), Shape("blob"), Rect(9, 1)]
for s in shapes:
    if isinstance(s, Circle):
        print(s.describe(), "radius", s.r, "area", s.area())
    elif isinstance(s, Rect) and s.w > 5:
        print(s.describe(), "wide", s.w)
    elif isinstance(s, Rect):
        print(s.describe(), s.w, "by", s.h)
    else:
        print(s.describe())
print([size(s) for s in shapes], [wide(s) for s in shapes])
print([s.r if isinstance(s, Circle) else -1 for s in shapes])
n = 5
if isinstance(n, int):
    print(n + 1)
text = "abc"
print(isinstance(text, str) and text.upper() == "ABC")
