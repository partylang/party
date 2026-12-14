"""Classes and match: areas of two million shapes"""


class Circle:
    __match_args__ = ("r",)

    def __init__(self, r):
        self.r = r


class Rect:
    __match_args__ = ("w", "h")

    def __init__(self, w, h):
        self.w = w
        self.h = h


def area(shape: Circle) -> float:
    match shape:
        case Circle(r):
            return 3.14159 * r * r
    return 0.0


def box(shape: Rect) -> float:
    match shape:
        case Rect(w, h) if w == h:
            return 1.0 * w * w
        case Rect(w, h):
            return 1.0 * w * h
    return 0.0


total = 0.0
for i in range(1000000):
    total += area(Circle(i % 7)) + box(Rect(i % 5, i % 3))
print(f"{total:,.2f}")
