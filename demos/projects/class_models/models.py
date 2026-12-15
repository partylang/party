"""Three models written as classes, the way they are in a textbook: the state on the object, the
work in methods that loop. This is the part of the project Party can compile: each method when it
is first called, for what the object holds then."""
import math

import numpy as np

OPEN, WALL, GOAL, PIT = 0, 1, 2, 3


class KMeans:
    """Clusters points around k centres."""

    def __init__(self, points, k):
        self.centres = points[:k].copy()
        self.labels = np.zeros(len(points), dtype=np.int64)
        self.k = k
        self.inertia = 0.0
        self.rounds = 0

    def assign(self, points):
        """Gives every point to its nearest centre. Returns how many changed sides."""
        changed = 0
        total = 0.0
        for i in range(points.shape[0]):
            best = 0
            nearest = np.inf
            for c in range(self.k):
                d = 0.0
                for j in range(points.shape[1]):
                    diff = points[i, j] - self.centres[c, j]
                    d += diff * diff
                if d < nearest:
                    nearest = d
                    best = c
            if self.labels[i] != best:
                self.labels[i] = best
                changed += 1
            total += nearest
        self.inertia = total
        return changed

    def update(self, points):
        """Moves every centre to the middle of its points."""
        counts = np.zeros(self.k, dtype=np.int64)
        sums = np.zeros((self.k, points.shape[1]))
        for i in range(points.shape[0]):
            c = self.labels[i]
            counts[c] += 1
            for j in range(points.shape[1]):
                sums[c, j] += points[i, j]
        for c in range(self.k):
            if counts[c] > 0:
                for j in range(points.shape[1]):
                    self.centres[c, j] = sums[c, j] / counts[c]

    def fit(self, points, rounds):
        for _ in range(rounds):
            changed = self.assign(points)
            self.update(points)
            self.rounds += 1
            if changed == 0:
                break
        return self.inertia


class Swarm:
    """Particle swarm optimisation: particles fly over a bumpy surface, each drawn to the lowest point
    it has seen and to the lowest any of them has seen. Plain lists, no NumPy."""

    def __init__(self, count, seed):
        self.state = seed
        self.position = []          # x and y of every particle, one after the other
        self.speed = []
        self.own = []               # where each particle was lowest
        self.own_height = []
        for _ in range(count):
            x = self.noise() * 10.24 - 5.12
            y = self.noise() * 10.24 - 5.12
            self.position += [x, y]
            self.speed += [0.0, 0.0]
            self.own += [x, y]
            self.own_height.append(self.height(x, y))
        self.best_x = self.position[0]
        self.best_y = self.position[1]
        self.best_height = self.own_height[0]
        self.moves = 0

    def noise(self):
        self.state = (self.state * 1103515245 + 12345) % 2147483648
        return self.state / 2147483648.0

    def height(self, x, y):
        """Rastrigin's function: one lowest point at (0, 0), in a field of dents."""
        return 20.0 + x * x - 10.0 * math.cos(2.0 * math.pi * x) + y * y - 10.0 * math.cos(2.0 * math.pi * y)

    def move(self):
        for p in range(len(self.own_height)):
            for axis in range(2):
                at = 2 * p + axis
                target = self.best_x if axis == 0 else self.best_y
                self.speed[at] = (0.72 * self.speed[at] + 1.49 * self.noise() * (self.own[at] - self.position[at])
                                  + 1.49 * self.noise() * (target - self.position[at]))
                self.position[at] += self.speed[at]
            here = self.height(self.position[2 * p], self.position[2 * p + 1])
            if here < self.own_height[p]:
                self.own_height[p] = here
                self.own[2 * p] = self.position[2 * p]
                self.own[2 * p + 1] = self.position[2 * p + 1]
                if here < self.best_height:
                    self.best_height = here
                    self.best_x = self.position[2 * p]
                    self.best_y = self.position[2 * p + 1]
            self.moves += 1

    def run(self, steps):
        for _ in range(steps):
            self.move()
        return self.best_height


class QAgent:
    """Tabular Q-learning: the table and the settings on the agent."""

    def __init__(self, cells):
        self.q = np.zeros((cells, 4))
        self.alpha = 0.2
        self.gamma = 0.97
        self.epsilon = 0.15
        self.used = 0
        self.steps = 0

    def best_move(self, state):
        action = 0
        for a in range(1, 4):
            if self.q[state, a] > self.q[state, action]:
                action = a
        return action

    def learn(self, grid, noise, episodes):
        """Walks the grid from its top left corner, `episodes` times. `noise` holds random numbers
        between 0 and 1, used in order and again from the start when they run out."""
        height, width = grid.shape
        for _ in range(episodes):
            row = 0
            col = 0
            for _ in range(4 * (height + width)):
                state = row * width + col
                if noise[self.used] < self.epsilon:
                    action = int(noise[self.used + 1] * 4)
                else:
                    action = self.best_move(state)
                self.used += 2
                if self.used + 2 > len(noise):
                    self.used = 0
                new_row = row
                new_col = col
                if action == 0:
                    new_row -= 1
                elif action == 1:
                    new_col += 1
                elif action == 2:
                    new_row += 1
                else:
                    new_col -= 1
                if new_row < 0 or new_row >= height or new_col < 0 or new_col >= width or grid[new_row, new_col] == WALL:
                    new_row = row
                    new_col = col
                cell = grid[new_row, new_col]
                reward = -0.01
                if cell == GOAL:
                    reward = 1.0
                elif cell == PIT:
                    reward = -1.0
                after = new_row * width + new_col
                target = reward
                if cell < GOAL:
                    target = reward + self.gamma * self.q[after, self.best_move(after)]
                self.q[state, action] += self.alpha * (target - self.q[state, action])
                self.steps += 1
                row = new_row
                col = new_col
                if cell >= GOAL:
                    break
        return self.steps

    def way_out(self, grid):
        """How many steps the learned way takes from the top left corner to the goal; -1 if it does not get there."""
        height, width = grid.shape
        row = 0
        col = 0
        for step in range(4 * height * width):
            if grid[row, col] == GOAL:
                return step
            action = self.best_move(row * width + col)
            if action == 0:
                row -= 1
            elif action == 1:
                col += 1
            elif action == 2:
                row += 1
            else:
                col -= 1
            if row < 0 or row >= height or col < 0 or col >= width or grid[row, col] == WALL:
                return -1
        return -1
