"""The native random draws of party.torch against PyTorch: values, what is drawn next, and the generator's state.

Run with a Python that has PyTorch: python tests/torch/draws.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch as R

import party.torch as M

good=all_=0
C=["T.rand(%s)","T.randn(%s)","T.rand(%s,dtype=T.float64)","T.randn(%s,dtype=T.float64)","T.randint(0,10,(%s,))","T.randint(-5,2**40,(%s,))","T.randint(0,2**28,(%s,))","T.randint(3,(%s,))","T.empty(%s).uniform_(-2,3)","T.empty(%s).uniform_(to=.5)","T.empty(%s).normal_(1.5,.3)","T.empty(%s).normal_(std=.02)","T.empty(%s,dtype=T.float64).normal_(1.5,.3)","T.empty(%s,dtype=T.float64).uniform_(-.1,.1)","T.empty(%s).bernoulli_(.3)","T.empty(%s,dtype=T.float64).bernoulli_(.3)","T.empty(%s).exponential_()","T.empty(%s).exponential_(2.5)","T.empty(%s,dtype=T.float64).exponential_(.7)","T.nn.functional.dropout(T.ones(%s),.3)","T.nn.functional.dropout(T.ones(%s,dtype=T.float64),.1)","T.bernoulli(T.linspace(0,1,%s))","T.bernoulli(T.linspace(0,1,%s,dtype=T.float64))","T.randperm(%s)","T.empty(%s).log_normal_()","T.empty(%s).random_(5)","T.zeros(%s,dtype=T.int32).bernoulli_(.4)","T.empty(%s,3).t().normal_()","T.empty(%s,2).uniform_()"]
W=["T.multinomial(T.linspace(0,1,%s),1)","T.multinomial(T.linspace(0,1,%s)+.1,5,replacement=True)","T.multinomial(T.linspace(0,1,%s)+.1,%s//2+1)","T.multinomial(T.linspace(0,1,%s*4).reshape(4,%s)+.1,1)","T.multinomial(T.linspace(0,1,%s*4).reshape(4,%s)+.1,3,True)","T.multinomial((T.linspace(0,1,%s)>.5).float(),1)","T.multinomial(T.linspace(0,1,%s*4,dtype=T.float64).reshape(4,%s)+.1,2)"]
for th in (1,6):
  R.set_num_threads(th); M.set_num_threads(th)
  for n in (1,2,5,15,16,17,31,32,100,623,624,625,1000,4095,4096,4097,8192,10000,40000,100003):
    for c in C+(W if n>2 else []):
        if n>20000 and "multi" in c and "//2" in c: continue
        r=[]
        for T in (R,M):
            T.manual_seed(n*7+1); a=T.rand(3) if n%2 else None
            try: x=eval(c.replace("%s",str(n)),{"T":T}); r.append((str(x.dtype).split(".")[-1],x.tolist(),T.rand(2).tolist(),T.empty(3).normal_().tolist(), T.get_rng_state().tolist()))
            except Exception as e: r.append(type(e).__name__+str(e)[:80])
        all_+=1; ok=r[0]==r[1]; good+=ok
        if not ok: print(th,n,c,[i for i in range(len(r[0])) if r[0][i]!=r[1][i]] if not isinstance(r[1],str) else r[1])
print(good,"of",all_)
sys.exit(good != all_)
