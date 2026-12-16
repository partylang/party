"""The price of an option from 400,000 simulated paths of 50 days."""
import numpy as np

rng = np.random.default_rng(3)
price, rate, spread, days = 100.0, 0.03, 0.2, 50
path = np.full(400000, np.log(price))
highest = path.copy()
for day in range(days):
    path += (rate - 0.5 * spread ** 2) / 252 + spread * np.sqrt(1 / 252) * rng.standard_normal(400000)
    np.maximum(highest, path, out=highest)
end = np.exp(path)
call = np.maximum(end - 100, 0).mean() * np.exp(-rate * days / 252)
barrier = np.where(highest < np.log(115), np.maximum(end - 100, 0), 0).mean()
print(call, barrier, end.std())
