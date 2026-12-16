"""Reductions of party.numpy against NumPy over every set of axes, for arrays as they are and turned,
small ones and ones big enough to be shared among the cores.

Run with a Python that has NumPy: python tests/numpy/reduce.py
"""
import itertools
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as R

import party.numpy as M

warnings.simplefilter("ignore")
rng=R.random.default_rng(0); bad=n=0
for shape in [(4,5,6),(2,2,2),(3,1,4),(2,3,4,5),(40,50,60),(7,300,200),(200,300),(5,70000),(70000,5),(1,3,50000),(2,3,4,5,2)]:
  for t in "f4 f8 i8 i1 u2 ?".split():
    a=(rng.random(shape)*100).astype(t); perms=[tuple(range(len(shape))),tuple(range(len(shape)))[::-1]]+([(1,0)+tuple(range(2,len(shape)))] if len(shape)>1 else [])
    for p in perms:
      x=a.transpose(p); y=M.array(a).transpose(p)
      for k in range(len(shape)+1):
        for ax in itertools.combinations(range(len(shape)),k):
          for f in "sum max min any all prod".split():
            for kd in (0,1):
              n+=1; r=getattr(x,f)(axis=ax,keepdims=bool(kd)); m=getattr(y,f)(axis=ax,keepdims=bool(kd))
              if r.tolist()!=m.tolist() and not (f=="prod" and t[0]=="f"):
                bad+=1
                if bad<9: print(shape,t,p,ax,f,kd)
print(bad,"bad of",n)
sys.exit(bad != 0)
