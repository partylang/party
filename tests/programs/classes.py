"""Classes: fields, methods, inheritance, polymorphism, special methods."""


class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def moved(self, dx, dy):
        return Point(self.x + dx, self.y + dy)

    def dist2(self, other):
        return (self.x - other.x) ** 2 + (self.y - other.y) ** 2

    def __str__(self):
        return f"({self.x}, {self.y})"

    def __repr__(self):
        return f"Point({self.x}, {self.y})"

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y

    def __add__(self, other):
        return Point(self.x + other.x, self.y + other.y)


class Counter:
    def __init__(self):
        self.count = 0
        self.history = []

    def bump(self, by=1):
        self.count += by
        self.history.append(self.count)
        return self.count


class Shape:
    def __init__(self, name):
        self.name = name

    def area(self):
        return 0

    def describe(self):
        return f"{self.name} with area {self.area()}"


class Rect(Shape):
    def __init__(self, w, h):
        super().__init__("rect")
        self.w = w
        self.h = h

    def area(self):
        return self.w * self.h


class Square(Rect):
    def __init__(self, side):
        super().__init__(side, side)
        self.name = "square"

    def describe(self):
        return "a " + super().describe()


class Circle(Shape):
    def __init__(self, r):
        super().__init__("circle")
        self.r = r

    def area(self):
        return 3 * self.r * self.r


class Node:
    def __init__(self, value):
        self.value = value
        self.next = None


class Stack:
    def __init__(self):
        self.top = None
        self.size = 0

    def push(self, value):
        node = Node(value)
        node.next = self.top
        self.top = node
        self.size += 1

    def pop(self):
        node = self.top
        self.top = node.next
        self.size -= 1
        return node.value

    def __len__(self):
        return self.size


class Tree:
    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None

    def insert(self, value):
        if value < self.value:
            if self.left is None:
                self.left = Tree(value)
            else:
                self.left.insert(value)
        else:
            if self.right is None:
                self.right = Tree(value)
            else:
                self.right.insert(value)

    def walk(self, out):
        if self.left is not None:
            self.left.walk(out)
        out.append(self.value)
        if self.right is not None:
            self.right.walk(out)

    def depth(self):
        left = self.left.depth() if self.left else 0
        right = self.right.depth() if self.right else 0
        return 1 + max(left, right)


class Account:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance

    def deposit(self, amount):
        self.balance += amount
        return self


def total_area(shapes):
    total = 0
    for s in shapes:
        total += s.area()
    return total


# fields and methods
p = Point(1, 2)
q = p.moved(3, 4)
p.x = 10
p.y += 5
print(p, q, p.x, q.y, p.dist2(q), [p, q], str(p), repr(q), f"{p} {q!r}")
print(p == Point(10, 7), p == q, p != q, p + q, (p + q).x, Point(0, 0) in [p, Point(0, 0)], p is p, p is q)
c = Counter()
c.bump()
c.bump(5)
print(c.count, c.history, c.bump(by=10), len(c.history))

# inheritance: the object decides which method runs
shapes = [Rect(2, 3), Circle(1), Square(4), Shape("blob")]
for s in shapes:
    print(s.name, s.area(), s.describe())
print(total_area(shapes), total_area([Square(1), Square(2)]), isinstance(shapes[2], Rect), isinstance(shapes[1], Rect))
print(isinstance(shapes[0], Shape), isinstance(shapes[0], Square), len(shapes))
sq = Square(3)
print(sq.area(), sq.describe(), sq.w, sq.name)
biggest = shapes[0]
for s in shapes:
    if s.area() > biggest.area():
        biggest = s
print(biggest.name, biggest.area())

# linked structures and None
stack = Stack()
for word in ["a", "b", "c"]:
    stack.push(word)
print(len(stack), stack.pop(), stack.pop(), len(stack), stack.top.value, stack.top.next is None)
tree = Tree(50)
for v in [30, 70, 20, 40, 60, 80, 10]:
    tree.insert(v)
values = []
tree.walk(values)
print(values, tree.depth(), tree.left.value, tree.left.left.left.value, tree.right.left.right is None)

# objects in containers
accounts = {"ann": Account("ann", 10), "bob": Account("bob")}
accounts["bob"].deposit(5).deposit(7)
accounts["ann"].balance -= 3
print(accounts["ann"].balance, accounts["bob"].balance, [a.owner for a in accounts.values()])
points = [Point(i, i * i) for i in range(4)]
print(points, sum(pt.y for pt in points), points[3] == Point(3, 9), points.index(Point(2, 4)))
