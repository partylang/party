# match statements
class Point:
    __match_args__ = ("x", "y")

    def __init__(self, x, y):
        self.x = x
        self.y = y


class Shape:
    def __init__(self, name):
        self.name = name


class Circle(Shape):
    __match_args__ = ("radius",)

    def __init__(self, radius):
        self.name = "circle"
        self.radius = radius


class Rect(Shape):
    def __init__(self, w, h):
        self.name = "rect"
        self.w = w
        self.h = h


def http(status: int) -> str:
    match status:
        case 200:
            return "ok"
        case 301 | 302 | 307:
            return "moved"
        case 404:
            return "not found"
        case code if code >= 500:
            return f"server error {code}"
        case _:
            return "other"


def command(line: str) -> str:
    match line.split():
        case []:
            return "nothing"
        case ["quit"]:
            return "bye"
        case ["go", direction]:
            return "going " + direction
        case ["take", *things]:
            return f"taking {len(things)}: {things}"
        case [first, *middle, "please"]:
            return f"polite {first} with {middle}"
        case [verb, _, _]:
            return "three words starting with " + verb
        case _:
            return "what?"


def where(p: Point) -> str:
    match p:
        case Point(x=0, y=0):
            return "origin"
        case Point(0, y):
            return f"on the y axis at {y}"
        case Point(x, 0):
            return f"on the x axis at {x}"
        case Point(x, y) if x == y:
            return f"on the diagonal at {x}"
        case Point():
            return "somewhere"
    return "unreachable"


def area(s: Shape) -> float:
    match s:
        case Circle(radius=r):
            return 3.0 * r * r
        case Rect(w=w, h=h):
            return 1.0 * w * h
        case _:
            return 0.0


def pair(t: tuple[int, int]) -> str:
    match t:
        case (0, 0):
            return "zero"
        case (a, b) if a == b:
            return "same"
        case (a, _, _):
            return "never"
        case (a, b):
            return f"{a} then {b}"


def lookup(config: dict[str, int]) -> str:
    match config:
        case {"width": w, "height": h}:
            return f"{w}x{h}"
        case {"width": w}:
            return f"width {w}"
        case {}:
            return "no size"


def kind(x: float) -> str:
    match x:
        case 0.0:
            return "zero"
        case float() as f if f < 0:
            return "negative"
        case _:
            return "positive"


def word(s: str) -> str:
    match s:
        case "yes" | "y" | "ok":
            return "accept"
        case "no" | "n":
            return "refuse"
        case str() as other:
            return "unclear: " + other


def flag(b: bool) -> int:
    match b:
        case True:
            return 1
        case False:
            return 0


for code in [200, 302, 404, 503, 418]:
    print(code, http(code))
for line in ["", "quit", "go north", "take lamp sword key", "take", "open the door please", "look at me", "a b c d"]:
    print(repr(line), "->", command(line))
for p in [Point(0, 0), Point(0, 5), Point(7, 0), Point(3, 3), Point(1, 2)]:
    print(where(p))
shapes = [Circle(2), Rect(3, 4), Shape("blob")]
print([area(s) for s in shapes], pair((0, 0)), pair((4, 4)), pair((1, 2)))
print(lookup({"width": 3, "height": 4}), lookup({"width": 9}), lookup({"depth": 1}), lookup({}))
print(kind(0.0), kind(-2.5), kind(7.0), word("y"), word("n"), word("maybe"), flag(True), flag(False))
nested = [(1, "one"), (2, "two"), (0, "zero")]
for item in nested:
    match item:
        case (0, name):
            print("zero is", name)
        case (n, name) if n % 2 == 0:
            print("even", n, name)
        case (n, name):
            print("odd", n, name)
