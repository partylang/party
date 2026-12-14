class Item:
    def __init__(self, name, price, count=1):
        self.name = name
        self.price = price
        self.count = count

    def total(self):
        return self.price * self.count

    def __str__(self):
        return f"{self.count} x {self.name} @ {self.price}"


class Perishable(Item):
    def __init__(self, name, price, count, days_left):
        super().__init__(name, price, count)
        self.days_left = days_left

    def total(self):
        # half price on the last day
        return super().total() // 2 if self.days_left <= 1 else super().total()

    def __str__(self):
        return super().__str__() + f" ({self.days_left} days left)"


def parse_order(line):
    name, count = line.split(":")
    return name.strip(), int(count)


stock = {
    "bolt": Item("bolt", 25, 400),
    "gear": Item("gear", 310, 12),
    "milk": Perishable("milk", 120, 30, 1),
    "yeast": Perishable("yeast", 80, 5, 9),
}
for item in stock.values():
    print(f"{item.name:>6}: {item.total():6}  {item}")
print("stock value:", sum(item.total() for item in stock.values()))

shipped = {}
for line in ["bolt: 150", "milk: 4", "gear: twelve", "widget: 3", "bolt: 500", "yeast:5"]:
    try:
        name, count = parse_order(line)
        item = stock[name]
        if count > item.count:
            raise ValueError(f"only {item.count} {name} left")
        item.count -= count
        shipped[name] = shipped.get(name, 0) + count
    except KeyError as e:
        print("unknown item", e)
    except ValueError as e:
        print("cannot ship:", e)
print("shipped:", shipped)
print("low stock:", sorted(name for name, item in stock.items() if item.count < 10))
