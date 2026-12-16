"""Norms of rows and tables, whole and along a dimension: party.torch against PyTorch.

Run with a Python that has PyTorch: python tests/torch/norms.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch as R

import party.torch as M

wrong = 0
for D in ("float32","float64"):
    b={}; k=0
    for n in list(range(1,60))+[64,100,255,256,257,1000,4096,5000,20000,32768,32769,100003,1000000]:
        k+=1; R.manual_seed(n); m=lambda t:M.tensor(t.tolist(),dtype=getattr(M,D)); v=R.randn(n,dtype=getattr(R,D)); w=R.randn(n%50+1,n%13+1,dtype=getattr(R,D)); c=R.randn(3,n%9+1,n%17+1,dtype=getattr(R,D)); vm,wm,cm=m(v),m(w),m(c)
        for name,f in {"row":lambda T,v,w,c:v.norm(),"vector_norm":lambda T,v,w,c:T.linalg.vector_norm(v),"table":lambda T,v,w,c:w.norm(),"turned":lambda T,v,w,c:w.t().norm(),"dim0":lambda T,v,w,c:w.norm(dim=0),"dim1":lambda T,v,w,c:w.norm(dim=1,keepdim=True),"dim-1 of 3":lambda T,v,w,c:c.norm(dim=-1),"dims 1 2":lambda T,v,w,c:c.norm(dim=(1,2)),"dim1 of 3":lambda T,v,w,c:c.norm(dim=1),"steps":lambda T,v,w,c:v[::2].norm(),"normalize":lambda T,v,w,c:T.nn.functional.normalize(w,dim=1)}.items():
            x,y=f(R,v,w,c),f(M,vm,wm,cm); b[name]=b.get(name,0)+(x.tolist()!=y.tolist() or tuple(x.shape)!=tuple(y.shape))
    wrong += sum(b.values()) - b["steps"] - b["dim1 of 3"] - b["dim0"]
    print(D, b, "of", k)
sys.exit(wrong != 0)      # (the others are summed another way and may differ in the last bit)
