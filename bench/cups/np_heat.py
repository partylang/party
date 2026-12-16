"""Heat spreading over a plate of 400 x 400 points, 1,500 steps."""
import numpy as np

plate = np.zeros((400, 400))
plate[0], plate[:, 0] = 100.0, 50.0
for step in range(1500):
    plate[1:-1, 1:-1] += 0.2 * (plate[:-2, 1:-1] + plate[2:, 1:-1] + plate[1:-1, :-2] + plate[1:-1, 2:] - 4 * plate[1:-1, 1:-1])
print(plate.sum(), plate[40, 40], plate[200, 200])
