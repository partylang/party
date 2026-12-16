"""Changes in place to views of recorded tensors, and hooks: party.torch against PyTorch.

Run with a Python that has PyTorch: python tests/torch/views.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch as R

import party.torch as M

P={
"base changed after view":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); y=x[0]; x.mul_(2); (y*y).sum().backward(); out=a.grad",
"view changed":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); y=x[0]; y.mul_(3); (x*x).sum().backward(); out=a.grad",
"view changed, view used":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); y=x[0]; y.mul_(3); (y*y).sum().backward(); out=a.grad",
"plain base, copy_":"w=T.arange(3.,requires_grad=True); x=T.zeros(2,3); x[0].copy_(w); (x*x).sum().backward(); out=w.grad",
"plain base requires":"w=T.arange(3.,requires_grad=True); x=T.zeros(2,3); y=x[1]; y.add_(w*2); out=T.tensor([x.requires_grad,y.requires_grad])",
"sibling view":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); y=x[0]; z=x[:,1]; y.mul_(3); (z*z).sum().backward(); out=a.grad",
"view of view":"a=T.arange(12.,requires_grad=True); x=(a*1).view(3,4); y=x[1:]; z=y[0,::2]; z.mul_(5); (x*x).sum().backward(); out=a.grad",
"transpose":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); x.t()[1].add_(a[:2]); (x*x).sum().backward(); out=a.grad",
"leaf view":"a=T.arange(6.,requires_grad=True); a[0].add_(1); out=a",
"no_grad leaf view":"a=T.arange(6.,requires_grad=True)\nwith T.no_grad(): a[0].add_(1)\n(a*a).sum().backward(); out=a.grad",
"detached":"a=T.arange(6.,requires_grad=True); x=a*1; d=x.detach(); d.add_(1); out=x",
"detached saved":"a=T.arange(6.,requires_grad=True); x=a*1; y=x*x; x.detach().add_(1); y.sum().backward(); out=a.grad",
"setitem then view":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); y=x[0]; x[0,1]=9.; (y*y).sum().backward(); out=a.grad",
"zero_ view":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); x[1].zero_(); (x*x).sum().backward(); out=a.grad",
"relu_ view":"a=T.arange(6.,requires_grad=True); x=(a-2).view(2,3); T.relu_(x[0]); (x*x).sum().backward(); out=a.grad",
"fill twice":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); x[0].mul_(2); x[0].mul_(a[:3]); (x*x).sum().backward(); out=a.grad",
"loop write":"w=T.arange(3.,requires_grad=True); x=T.zeros(4,3)\nfor i in range(4): x[i].copy_(w*i)\n(x*x).sum().backward(); out=w.grad",
"grad_fn name":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); y=x[0]; y.mul_(3); out=T.tensor([x.grad_fn is not None,y.grad_fn is not None,y._base is not None, x.is_leaf, y._is_view()])",
"split view":"a=T.arange(6.,requires_grad=True); x=a*1; p,q=x.split(3); p.add_(1); out=x",
"chunk unbind":"a=T.arange(6.,requires_grad=True); x=(a*1).view(2,3); p,q=x.unbind(0); p.mul_(2); out=x",
"hook":"a=T.arange(3.,requires_grad=True); x=a*2; x.register_hook(lambda g:g*10); a.register_hook(lambda g:g+1); (x*x).sum().backward(); out=a.grad",
"hook removed":"a=T.arange(3.,requires_grad=True); h=a.register_hook(lambda g:g+1); h.remove(); (a*a).sum().backward(); out=a.grad",
"hook retain":"a=T.arange(3.,requires_grad=True); x=a*2; x.retain_grad(); x.register_hook(lambda g:g*10); (x*x).sum().backward(); out=x.grad",
"hook in grad":"a=T.arange(3.,requires_grad=True); x=a*2; x.register_hook(lambda g:g*10); out=T.autograd.grad((x*x).sum(),[x,a])[0]",
"hook order":"L=[]; a=T.arange(3.,requires_grad=True); x=a*2; x.register_hook(lambda g:L.append(1.)); x.register_hook(lambda g:L.append(2.)); a.register_hook(lambda g:L.append(3.)); x.sum().backward(); out=T.tensor(L)",
"hook count":"L=[]; a=T.arange(3.,requires_grad=True); a.register_hook(lambda g:L.append(g.sum().item())); (a*a+a).sum().backward(); out=T.tensor(L)",
"hook on no grad":"a=T.arange(3.); a.register_hook(print); out=a",
"post hook":"L=[]; a=T.arange(3.,requires_grad=True); a.register_post_accumulate_grad_hook(lambda t:L.append(t.grad.sum().item())); (a*a).sum().backward(); out=T.tensor(L)",
"node hook":"L=[]; a=T.arange(3.,requires_grad=True); x=a*2; x.grad_fn.register_hook(lambda i,o:L.append(i[0].sum().item()+100*o[0].sum().item())); (x*x).sum().backward(); out=T.tensor(L)",
"node prehook":"a=T.arange(3.,requires_grad=True); x=a*2; x.grad_fn.register_prehook(lambda o:(o[0]*3,)); (x*x).sum().backward(); out=a.grad",
"module full hook":"T.manual_seed(0); L=[]; m=T.nn.Linear(3,2); m.register_full_backward_hook(lambda m,i,o:L.append(i[0].sum().item()+o[0].sum().item())); x=T.ones(4,3,requires_grad=True); (m(x)**2).sum().backward(); out=T.tensor(L)",
"module full pre hook":"T.manual_seed(0); m=T.nn.Linear(3,2); m.register_full_backward_pre_hook(lambda m,o:(o[0]*2,)); x=T.ones(4,3,requires_grad=True); (m(x)**2).sum().backward(); out=x.grad",
"hook wrong size":"a=T.arange(3.,requires_grad=True); a.register_hook(lambda g:g[:2]); a.sum().backward(); out=a.grad",
"hook double":"a=T.arange(3.,requires_grad=True); x=a**3; x.register_hook(lambda g:g*a); g,=T.autograd.grad(x.sum(),a,create_graph=True); g.sum().backward(); out=a.grad",
"next_functions":"a=T.arange(3.,requires_grad=True); x=a*2+1; out=T.tensor([len(x.grad_fn.next_functions),len(x.grad_fn.next_functions[0][0].next_functions)])",
}
good=0
for k,c in P.items():
    r=[]
    for T in (R,M):
        e={"T":T}
        try: exec(c,e); r.append(e["out"].tolist())
        except Exception as x: r.append(type(x).__name__+": "+str(x)[:90])
    same=r[0]==r[1] or isinstance(r[0],str) and isinstance(r[1],str) and r[0].split(":")[0]==r[1].split(":")[0]
    good+=same
    if not same: print(f"{k:26}",str(r[0])[:100],"|",str(r[1])[:130])
print(good,"of",len(P))
sys.exit(good != len(P))
