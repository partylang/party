"""Tabular Q-learning on a grid, as loops over NumPy arrays: the part of this project Party can compile."""
import numpy as np

OPEN, WALL, GOAL, PIT = 0, 1, 2, 3


def q_learning(q, grid, noise, episodes, alpha, gamma, epsilon):
    """Learns by walking the grid from its top left corner. `q` has a row for every cell and a column
    for every move (up, right, down, left) and is changed in place. `noise` holds random numbers
    between 0 and 1, used in order and again from the start when they run out. Returns the steps taken."""
    height, width = grid.shape
    used = 0
    steps = 0
    for _ in range(episodes):
        row = 0
        col = 0
        for _ in range(4 * (height + width)):
            state = row * width + col
            if noise[used] < epsilon:
                action = int(noise[used + 1] * 4)
            else:
                action = 0
                for a in range(1, 4):
                    if q[state, a] > q[state, action]:
                        action = a
            used += 2
            if used + 2 > len(noise):
                used = 0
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
            best = q[after, 0]
            for a in range(1, 4):
                if q[after, a] > best:
                    best = q[after, a]
            target = reward
            if cell < GOAL:
                target = reward + gamma * best
            q[state, action] += alpha * (target - q[state, action])
            steps += 1
            row = new_row
            col = new_col
            if cell >= GOAL:
                break
    return steps


def greedy_steps(q, grid):
    """How many steps the learned policy takes from the top left corner to the goal; -1 if it does not get there."""
    height, width = grid.shape
    row = 0
    col = 0
    for step in range(4 * height * width):
        if grid[row, col] == GOAL:
            return step
        state = row * width + col
        action = 0
        for a in range(1, 4):
            if q[state, a] > q[state, action]:
                action = a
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
            return -1
        row = new_row
        col = new_col
    return -1


def values(q):
    """The value of every cell: its best move."""
    out = np.zeros(q.shape[0])
    for s in range(q.shape[0]):
        best = q[s, 0]
        for a in range(1, q.shape[1]):
            if q[s, a] > best:
                best = q[s, a]
        out[s] = best
    return out
