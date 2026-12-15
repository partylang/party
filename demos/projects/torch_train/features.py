"""Plain Python that makes the training data: the part of this project Party can compile."""


def escape_count(cx: float, cy: float, limit: int) -> int:
    """How many steps the point takes to leave the Mandelbrot set's circle; `limit` if it never does."""
    x = 0.0
    y = 0.0
    for step in range(limit):
        xx = x * x
        yy = y * y
        if xx + yy > 4.0:
            return step
        y = 2.0 * x * y + cy
        x = xx - yy + cx
    return limit


def labels(width: int, height: int, limit: int) -> list[int]:
    """One label for each point of a grid over the set: 1 inside, 0 outside."""
    out = []
    for row in range(height):
        cy = -1.2 + 2.4 * row / (height - 1)
        for col in range(width):
            cx = -2.1 + 3.0 * col / (width - 1)
            out.append(1 if escape_count(cx, cy, limit) == limit else 0)
    return out


def inside(points: list[int]) -> int:
    total = 0
    for p in points:
        total = total + p
    return total
