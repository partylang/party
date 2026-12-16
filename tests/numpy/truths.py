"""Indexes with a single true or false among their parts (a[True, 0], a[..., np.False_]): party.numpy against NumPy, read and
assigned. What may differ is only which error it is, for arrays without a dimension.

Run with a Python that has NumPy: python tests/numpy/truths.py
"""
import itertools
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
warnings.simplefilter("ignore")

import numpy as R

import party.numpy as M

bad=n=0; kinds={}
I=["True","False","np.True_","np.False_","np.array(True)","np.array(False)"]
parts=I[:4]+["0","-1","1:","...",":","None","[0,1]"]
idx=["("+a+",)" for a in I]+I+["("+",".join(c)+",)" for k in (2,3) for c in itertools.product(parts,repeat=k) if any(x in I for x in c) and c.count("...")<2]
for shape in ((2,3),(6,),(),(2,3,2)):
  for i in idx:
    for v in (None,"5","np.arange(3.)","np.arange(6.).reshape(2,3)","np.arange(3.)[None]","[[7.],[8.]]"):
      if v and v!="5" and i.count(",")>2: continue
      o=[]
      for np in (R,M):
        x=np.arange(float(R.prod(shape,dtype=int))).reshape(shape)
        try:
            if v is None: r=eval("x["+i+"]",{"np":np,"x":x}); o.append((r.shape,r.tolist()))
            else: exec(f"x[{i}]={v}",{"np":np,"x":x}); o.append(x.tolist())
        except Exception as e: o.append(type(e).__name__)
      n+=1
      if o[0]!=o[1]:
        bad+=1; k=("get" if v is None else "set", "error class" if isinstance(o[0],str) and isinstance(o[1],str) else "raises" if isinstance(o[1],str) else "SILENT"); kinds.setdefault(k,[]).append((i,v,shape,o))
wrong = sum(len(v) for k, v in kinds.items() if k[1] != "error class")
print(f"{n} cases: {wrong} different, {bad - wrong} with another error")
sys.exit(wrong != 0)
