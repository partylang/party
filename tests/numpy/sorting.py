"""sort, argsort and partition of party.numpy against NumPy: every kind of number, sizes around the
places where the way of sorting changes, rows of equal numbers, of NaN, of infinities and zeros.

Run with a Python that has NumPy: python tests/numpy/sorting.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as R

import party.numpy as M

warnings.simplefilter("ignore")
rng=R.random.default_rng(1); bad=n=0
for size in [1,2,3,7,8,15,16,31,33,48,49,64,100,255,256,288,289,300,1000,1024,4097,20000,70000]:
  for t in "f2 f4 f8 i1 i2 i4 i8 u1 u2 u4 u8".split():
    for kind in range(6):
      a=rng.random(size)*200-100
      if kind==1 and t[0]=="f": a[:]=R.nan
      if kind==2 and t[0]=="f": a[rng.random(size)<.5]=R.nan
      if kind==3: a[:]=5
      if kind==4: a=R.sort(a)[::-1]
      if kind==5 and t[0]=="f": a=rng.choice([0.0,-0.0,R.inf,-R.inf,1.0,R.nan],size)
      a=a.astype("i8").astype(t) if t[0] in "iu" else a.astype(t)
      m=M.array(a); n+=3
      bad+=R.sort(a).tobytes()!=M.sort(m).tobytes() and not R.array_equal(R.sort(a),R.array(M.sort(m).tolist(),dtype=t),equal_nan=t[0]=="f")
      bad+=R.argsort(a,kind="stable").tolist()!=M.argsort(m,kind="stable").tolist()
      bad+=R.partition(a,size//2)[size//2].tolist()!=M.partition(m,size//2)[size//2].tolist() if t[0]!="f" else 0
print(bad,"bad of",n)
sys.exit(bad != 0)
