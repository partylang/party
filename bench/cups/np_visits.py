"""A million visits to a site: per hour, per visitor, the busiest pages."""
import numpy as np

rng = np.random.default_rng(7)
n = 1000000
when = np.sort(rng.integers(0, 30 * 86400, n))
who = (rng.pareto(0.3, n) % 50000).astype(np.int64)
page = rng.choice(400, n, p=np.arange(400, 0, -1) / np.arange(401).sum())
took = rng.lognormal(3, 0.8, n)
hours = np.bincount(when // 3600 % 24, minlength=24)
visitors, visits = np.unique(who, return_counts=True)
order = np.argsort(page, kind="stable")
cuts = np.searchsorted(page[order], np.arange(400))
slow = np.array([np.percentile(part, 95) for part in np.split(took[order], cuts[1:])])
print(hours.tolist(), len(visitors), int(visits.max()))
print(np.argsort(-slow, kind="stable")[:5].tolist(), slow.max(), np.median(took))
