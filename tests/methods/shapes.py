"""Classes written the way people write them. tests/methods/run.py calls their methods on two equal
objects, one as Python runs it and one with Party in front, and compares the results and the objects."""
import math

import numpy as np


class Counter:
    STEP = 2

    def __init__(self):
        self.total = 0
        self.calls = 0
        self.name = "counter"
        self.ready = True

    def add_up(self, n):
        for i in range(n):
            self.total += i * self.STEP
        self.calls += 1
        return self.total

    def describe(self, n):
        parts = []
        for i in range(n):
            parts.append(self.name + str(i))
        return "-".join(parts)

    def toggle(self, n):
        for _ in range(n):
            self.ready = not self.ready
        return self.ready


class Swarm:
    """Particles looking for the lowest point of a bowl: lists of floats, nothing else."""

    def __init__(self, count, seed):
        self.positions = []
        self.speeds = []
        self.state = seed
        for _ in range(count):
            self.positions.append(self.noise() * 10.0 - 5.0)
            self.speeds.append(0.0)
        self.best = self.positions[0]
        self.pull = 0.05
        self.steps = 0

    def noise(self):
        self.state = (self.state * 1103515245 + 12345) % 2147483648
        return self.state / 2147483648.0

    def height(self, x):
        return (x - 1.5) * (x - 1.5) + math.sin(3.0 * x)

    def move(self):
        for i in range(len(self.positions)):
            self.speeds[i] = 0.7 * self.speeds[i] + self.pull * self.noise() * (self.best - self.positions[i])
            self.positions[i] += self.speeds[i]
            if self.height(self.positions[i]) < self.height(self.best):
                self.best = self.positions[i]
        self.steps += 1

    def run(self, steps):
        for _ in range(steps):
            self.move()
        return self.best


class Board:
    """A game of life on a list of lists."""

    def __init__(self, size):
        self.cells = [[1 if (r * 7 + c * 3) % 5 == 0 else 0 for c in range(size)] for r in range(size)]
        self.size = size
        self.generation = 0
        self.history = [0]

    def neighbours(self, r, c):
        n = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr != 0 or dc != 0:
                    n += self.cells[(r + dr) % self.size][(c + dc) % self.size]
        return n

    def step(self):
        counts = [[self.neighbours(r, c) for c in range(self.size)] for r in range(self.size)]
        alive = 0
        for r in range(self.size):
            for c in range(self.size):
                if self.cells[r][c] == 1 and counts[r][c] not in (2, 3):
                    self.cells[r][c] = 0
                elif self.cells[r][c] == 0 and counts[r][c] == 3:
                    self.cells[r][c] = 1
                alive += self.cells[r][c]
        self.generation += 1
        self.history.append(alive)
        return alive

    def play(self, generations):
        alive = 0
        for _ in range(generations):
            alive = self.step()
        return alive


class Agent:
    """Q-learning with the table and the settings on the object."""

    def __init__(self, size):
        self.q = np.zeros((size * size, 4))
        self.size = size
        self.alpha = 0.2
        self.gamma = 0.97
        self.used = 0
        self.steps = 0

    def best_move(self, state):
        action = 0
        for a in range(1, 4):
            if self.q[state, a] > self.q[state, action]:
                action = a
        return action

    def learn(self, noise, episodes):
        goal = self.size * self.size - 1
        for _ in range(episodes):
            state = 0
            for _ in range(8 * self.size):
                if noise[self.used] < 0.2:
                    action = int(noise[self.used + 1] * 4)
                else:
                    action = self.best_move(state)
                self.used = (self.used + 2) % (len(noise) - 2)
                row = state // self.size
                col = state % self.size
                if action == 0 and row > 0:
                    row -= 1
                elif action == 1 and col < self.size - 1:
                    col += 1
                elif action == 2 and row < self.size - 1:
                    row += 1
                elif action == 3 and col > 0:
                    col -= 1
                after = row * self.size + col
                reward = 1.0 if after == goal else -0.01
                target = reward if after == goal else reward + self.gamma * self.q[after, self.best_move(after)]
                self.q[state, action] += self.alpha * (target - self.q[state, action])
                self.steps += 1
                state = after
                if state == goal:
                    break
        return self.steps

    def value(self):
        best = self.q[0, 0]
        for a in range(1, 4):
            if self.q[0, a] > best:
                best = self.q[0, a]
        return best

    def remember(self):
        for a in range(4):
            if self.q[0, a] > self.alpha:
                self.alpha = self.q[0, a]


class Odd:
    """What must stay with CPython, and still give the same."""

    def __init__(self):
        self.items = [1, 2, 3]
        self.other = {"a": 1}
        self.total = 0
        self.empty = []

    def new_attribute(self, n):
        for i in range(n):
            self.fresh = i
        return self.fresh

    def new_list(self, n):
        for i in range(n):
            self.items = [i]
        return len(self.items)

    def uses_dict(self, n):
        for i in range(n):
            self.total += self.other["a"]
        return self.total

    def hands_self(self, n):
        for i in range(n):
            self.total += helper(self)
        return self.total

    def gives_list(self, n):
        for i in range(n):
            self.items.append(i)
        return self.items

    def fills_empty(self, n):
        for i in range(n):
            self.empty.append(i)
        return len(self.empty)

    def grows(self, n):
        for i in range(n):
            self.items.append(i * i)
        self.items[0] = -1
        return sum(self.items)

    def breaks(self, n):
        for i in range(n):
            self.items[i] = 100
        return self.items[0]

    def overflows(self, n):
        for i in range(n):
            self.total = self.total * 1000003 + 7
        return self.total


def helper(thing):
    return len(thing.items)


class Sub(Counter):
    pass


class Table:
    """Rows changed through other names, and rows that grow."""

    def __init__(self):
        self.rows = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        self.flat = [1.5, 2.5]
        self.count = 0

    def through_a_name(self, n):
        for i in range(n):
            row = self.rows[i % 3]
            row[0] += 10
        return self.rows[0][0]

    def through_a_loop(self):
        for row in self.rows:
            for j in range(len(row)):
                row[j] *= 2
        return self.rows[2][2]

    def longer_rows(self, n):
        for i in range(n):
            self.rows[i % 3].append(i)
        return len(self.rows[0])

    def more_rows(self, n):
        for i in range(n):
            self.rows.append([i, i, i])
        return len(self.rows)

    def reads_only(self):
        total = 0
        for row in self.rows:
            total += sum(row)
        for x in self.flat:
            self.count += 1
        return total


class Wide:
    """More of the object than fits in eight registers: twelve lists, and numbers besides."""

    def __init__(self, n):
        self.a = [1.0 * i for i in range(n)]
        self.b = [2.0 * i for i in range(n)]
        self.c = [3.0 * i for i in range(n)]
        self.d = [i for i in range(n)]
        self.e = [i * i for i in range(n)]
        self.f = [0.5] * n
        self.g = [0.0] * n
        self.h = [0] * n
        self.i = [1.5] * n
        self.j = [n - i for i in range(n)]
        self.k = [0.25 * i for i in range(n)]
        self.out = [0.0] * n
        self.n = n
        self.scale = 0.5
        self.turns = 0

    def mix(self, by, shift):
        for t in range(self.n):
            self.out[t] = (self.a[t] + self.b[t] * self.c[t] - self.d[t] * self.e[t] * self.f[t] + self.i[t] * self.j[t] - self.k[t]) * self.scale * by + shift
            self.g[t] += self.out[t]
            self.h[t] = self.d[t] + self.j[t] + shift
        self.turns += 1
        return self.out[self.n - 1] + self.g[0]


class Meter:
    """Attributes that get NumPy numbers: what Python keeps in them is what must be in them after."""

    def __init__(self):
        self.total = 0.0
        self.seen = 0
        self.largest = 0
        self.last = 0.0
        self.over = False

    def measure(self, values):
        for v in values:
            self.total += v
            self.seen += 1
        self.last = values[len(values) - 1]
        return self.total

    def reset(self, n):
        for _ in range(n):
            self.total = 0.0
            self.seen = 0
        return self.seen

    def mean(self):
        t = 0.0
        for _ in range(1):
            t = self.total / self.seen if self.seen else 0.0
        return t

    def count_up(self, values, level):
        for v in values:
            if v > level:
                self.seen = self.seen + 1
                self.last = v
        return self.seen

    def keep_largest(self, values):
        for v in values:
            if v > self.largest:
                self.largest = v
        return self.largest

    def flags(self, values):
        for v in values:
            self.over = v > 0.99
        return self.over
