"""Method calls that are decided by the object: inheritance."""


class Shape:
    def area(self):
        return 0


class Rect(Shape):
    def __init__(self, w, h):
        self.w = w
        self.h = h

    def area(self):
        return self.w * self.h


class Square(Rect):
    def __init__(self, side):
        super().__init__(side, side)


class Triangle(Shape):
    def __init__(self, base, height):
        self.base = base
        self.height = height

    def area(self):
        return self.base * self.height // 2


shapes = []
for i in range(1000):
    if i % 3 == 0:
        shapes.append(Rect(i, 2))
    elif i % 3 == 1:
        shapes.append(Square(i))
    else:
        shapes.append(Triangle(i, 4))
total = 0
for round in range(8000):
    for s in shapes:
        total += s.area()
print(total)
