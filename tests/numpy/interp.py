"""np.interp of the cup against NumPy, bit for bit: random points, outside, nan, infinities, equal points, complex, period."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as R

import party.numpy as M

rnd = random.Random(3)
cases = bad = 0
special = [0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e300, -1e-300]
for t in range(20000):
    n = rnd.choice((1, 2, 3, 5, 9, 40))
    xp = sorted(rnd.choice((rnd.uniform(-9, 9), float(rnd.randrange(-9, 9)))) for _ in range(n))
    fp = [rnd.choice(special) if rnd.random() < .03 else rnd.uniform(-5, 5) for _ in range(n)]
    x = [rnd.choice(special) if rnd.random() < .05 else rnd.choice((rnd.uniform(-11, 11), rnd.choice(xp))) for _ in range(rnd.choice((0, 1, 4, 33)))]
    more = rnd.choice(({}, {}, {"left": -1.5}, {"right": 9}, {"period": 7}))
    if t % 7 == 0:
        fp = [complex(v, 1 - i) for i, v in enumerate(fp)]
    if t % 11 == 0 and x:
        x = x[0]                                # one value gives one value
    with R.errstate(all="ignore"):
        a, b = R.interp(x, xp, fp, **more), M.interp(x, xp, fp, **more)
    cases += 1
    nan = ~(R.asarray(a) == R.asarray(a))
    bad += a.dtype.str != b.dtype.str or a.shape != b.shape or type(a).__name__ != type(b).__name__ or R.where(nan, 7, a).tobytes() != R.where(~(R.array(b.tolist(), a.dtype).reshape(a.shape) == R.array(b.tolist(), a.dtype).reshape(a.shape)), 7, R.array(b.tolist(), a.dtype).reshape(a.shape)).tobytes()
print(f"{cases} cases, {bad} different from numpy.interp")
sys.exit(bad > 0)
