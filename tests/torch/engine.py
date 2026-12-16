"""Runs of gradients: errors on the way, runs within runs, graphs that are deep, wide and used twice.

Run with a Python that has PyTorch: python tests/torch/engine.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch as R

import party.torch as M

P={"error in back":"""
class Boom(Exception): pass
x=T.ones(3,requires_grad=True); y=x*2
def h(g): raise Boom('b')
y.register_hook(h); z=(y*3).sum()
try: z.backward(); out=0
except Boom: out=1
w=(x*x).sum(); w.backward(); out=T.tensor([out]+x.grad.tolist())""",
"nested":"""
x=T.ones(3,requires_grad=True); y=x*2; seen=[]
def h(g):
    with T.enable_grad():
        a=T.ones(2,requires_grad=True); (a*5).sum().backward(); seen.append(a.grad.sum().item())
y.register_hook(h); (y*3).sum().backward(); out=T.tensor(seen+x.grad.tolist())""",
"twice":"x=T.ones(3,requires_grad=True); y=(x*x).sum(); y.backward(retain_graph=True); y.backward(); out=x.grad",
"twice error":"x=T.ones(3,requires_grad=True); y=(x*x).sum(); y.backward(); y.backward(); out=x.grad",
"inplace error":"x=T.ones(3,requires_grad=True); y=x*1; z=y*y; y.add_(1); z.sum().backward(); out=x.grad",
"diamond":"x=T.arange(4.,requires_grad=True); a=x*2; b=a*a; c=a+b; d=c*a; (d+b+a).sum().backward(); out=x.grad",
"seed kept":"x=T.ones(3,requires_grad=True); g=T.ones(3)*2; x.backward(g); x.grad.mul_(5); out=g",
"same grad two leaves":"x=T.ones(3,requires_grad=True); y=T.ones(3,requires_grad=True); (x+y).backward(T.ones(3)*2); x.grad.mul_(5); out=y.grad",
"shared view":"x=T.ones(6,requires_grad=True); y=T.ones(2,3,requires_grad=True); (x.view(2,3)+y).backward(T.ones(2,3)*2); x.grad.mul_(5); out=y.grad",
"deep":"x=T.ones(3,requires_grad=True); y=x\nfor _ in range(20000): y=y*1.0001\ny.sum().backward(); out=x.grad",
"dtype":"x=T.ones(3,requires_grad=True); (x.double()*2).sum().backward(); out=x.grad",
"accumulate":"x=T.ones(3,requires_grad=True)\nfor _ in range(3): (x*x).sum().backward()\nout=x.grad",
"grad mode kept":"x=T.ones(3,requires_grad=True); (x*x).sum().backward(); out=T.tensor([T.is_grad_enabled(),(x*2).requires_grad])",
"unused parent":"x=T.ones(3,requires_grad=True); y=T.ones(3); (x*y).sum().backward(); out=x.grad if y.grad is None else y",
"wide graph":"x=T.ones(3,requires_grad=True); s=0\nfor i in range(1500): s=s+x*i\ns.sum().backward(); out=x.grad",
"no grad seed":"x=T.ones(3,requires_grad=True); (x*2).backward(); out=x.grad"}
good=0
for k,c in P.items():
    r=[]
    for T in (R,M):
        e={"T":T}
        try: exec(c,e); r.append(e["out"].tolist())
        except Exception as x: r.append(type(x).__name__+": "+str(x)[:60])
    good+=r[0]==r[1]
    if r[0]!=r[1]: print(k,r)
print(good,"of",len(P))
sys.exit(good != len(P))
