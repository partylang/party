"""A command-line data pipeline: plain-Python passes over the readings, then NumPy for the summary.

    python pipeline.py --rows 2000000 --buckets 10
"""
import argparse

import numpy as np

from stats import histogram, longest_run, readings

parser = argparse.ArgumentParser(description="Summarise a run of sensor readings.")
parser.add_argument("--rows", type=int, default=2000000)
parser.add_argument("--buckets", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

values = readings(args.rows, args.seed)
counts = histogram(values, args.buckets, 1000)
array = np.array(values)
print("rows:", len(values))
print("histogram:", counts)
print("longest run above 900:", longest_run(values, 900))
print("mean %.3f, median %.1f, 99th percentile %.1f" % (array.mean(), np.median(array), np.percentile(array, 99)))
