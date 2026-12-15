"""Plain Python with loops: the part of this project Party can compile."""


def luhn_valid(number: int) -> bool:
    """The check that card numbers carry: every second digit doubled, from the right."""
    total = 0
    double = False
    while number > 0:
        digit = number % 10
        if double:
            digit = digit * 2
            if digit > 9:
                digit = digit - 9
        total = total + digit
        double = not double
        number = number // 10
    return total % 10 == 0


def count_valid(start: int, count: int) -> int:
    """How many of the `count` numbers from `start` pass the check."""
    found = 0
    for number in range(start, start + count):
        if luhn_valid(number):
            found = found + 1
    return found


def bulk_price(quantity: int, unit_cents: int) -> int:
    """The price of an order in cents: every tenth item of a kind is free, and each full hundred takes 2% off."""
    total = 0
    for item in range(1, quantity + 1):
        if item % 10 != 0:
            total = total + unit_cents
    hundreds = quantity // 100
    for _ in range(hundreds):
        total = total - total // 50
    return total


def price_table(largest: int, unit_cents: int) -> int:
    """The sum of the prices of every order size up to `largest`: what a pricing page would precompute."""
    total = 0
    for quantity in range(1, largest + 1):
        total = total + bulk_price(quantity, unit_cents)
    return total
