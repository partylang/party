"""Linear layers and products of tables that lie in memory in every way (turned, spread, in order), with and without
gradients, small and large: party.torch against PyTorch, bit for bit.

Run with a Python that has PyTorch: python tests/torch/linear.py
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch as R

import party.torch as M

F=lambda T:T.nn.functional; bad=n=0; kinds={}
for D in ("float32","float64"):
 for shape,perm in (((60,32,64),(1,0,2)),((6,5,16),(1,0,2)),((4,6,3,16),(0,2,1,3)),((16,8,6),(2,1,0)),((8,16,6),(0,2,1)),((5,6,16),(0,1,2)),((16,30),(1,0)),((30,16),(0,1)),((3,4,5,16),(0,1,2,3))):
  for W in (1,3,48,256):
   for rx,rw,bias,op in itertools.product((False,True),(False,True),(False,True),("linear","@")):
    if op=="@" and bias: continue
    o=[]
    for T in (R,M):
        d=getattr(T,D); T.manual_seed(W); x=T.randn(*shape,dtype=d); k=shape[perm[-1]]; w=T.randn(W,k,dtype=d); b=T.randn(W,dtype=d) if bias else None
        x.requires_grad_(rx); w.requires_grad_(rw); 
        if bias: b.requires_grad_(rw)
        X=x.permute(*perm); y=F(T).linear(X,w,b) if op=="linear" else X@w.t()
        r=[y.tolist()]
        if rx or rw:
            y.backward(T.randn(*y.shape,dtype=d)); r+=[t.grad.tolist() for t in (x,w,b) if t is not None and t.requires_grad]
        o.append(r)
    n+=1
    s=[p==q for p,q in zip(*o)]
    if not all(s): bad+=1; kinds.setdefault((op,"turned" if perm!=tuple(range(len(perm))) else "in order",rw,"values" if not s[0] else "gradients"),[]).append((D,shape,perm,W,rx,rw,bias,s))
print(f"{n} cases: {bad} different")
[print(k, len(v), v[0]) for k, v in kinds.items()]
sys.exit(bad != 0)
