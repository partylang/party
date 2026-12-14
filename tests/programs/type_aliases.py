# type statements and type parameters
type Pair = tuple[int, int]
type Names = list[str]
type Table[V] = dict[str, V]


def swap(p: Pair) -> Pair:
    return p[1], p[0]


def shout(names: Names) -> Names:
    return [n.upper() for n in names]


def total(t: Table[int]) -> int:
    return sum(t.values())


def first[T](items: list[T]) -> T:
    return items[0]


def pick[A, B](a: A, b: B, left: bool) -> str:
    return str(a) if left else str(b)


class Box[T]:
    def __init__(self, item: T):
        self.item = item

    def get(self) -> T:
        return self.item


print(swap((1, 2)), shout(["ada", "bob"]), total({"a": 1, "b": 41}))
print(first([3, 4]), first(["x", "y"]), pick(1, "one", True), pick(1, "one", False), Box(7).get(), Box(8).item)
