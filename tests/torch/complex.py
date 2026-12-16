"""Gradients of functions of complex numbers: party.torch against PyTorch.

Run with a Python that has PyTorch: python tests/torch/complex.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch as R

import party.torch as M

bad=0
for c in "x.exp() x.sin() x.cos() x.log() x.sqrt() x.tanh() x**2 x**3 x**0.5 x.reciprocal() x.abs() x.conj() x.real x*x x/(x+1) -x x*(1+2j) (1+2j)/x x.sinh() x.cosh() x.tan() x.sum() x.mean() x@x.t() x.sgn() x.angle() x.square() x**-1 x**(1+1j) x.log10() x.log2() x.sigmoid() x.imag x.rsqrt() x.expm1() x.asin() x.acos() x.atan() x.asinh() x.acosh() x.atanh() x.log1p() x.prod() x.cumsum(0) x.view(4) T.view_as_real(x) x.norm() x.pow(2).abs()".split():
    r=[]
    for T in (R,M):
        x=T.tensor([[1+1j,.5-2j],[-.3+.2j,2+0.1j]],dtype=T.complex128,requires_grad=True)
        try:
            y=eval(c); z=y.abs().sum() if y.is_complex() else y.sum(); z=z+ (y*(1.5-.5j)).real.sum() if y.is_complex() else z
            z.backward(); r.append([y.detach().tolist(),x.grad.tolist()])
        except Exception as e: r.append(type(e).__name__+": "+str(e)[:70])
    f=lambda v:[w for a in v for w in f(a)] if isinstance(v,list) else [v]
    ok=r[0]==r[1] or (not isinstance(r[0],str) and not isinstance(r[1],str) and all(abs(a-b)<=1e-12*(1+abs(a)) for a,b in zip(f(r[0]),f(r[1])))) or isinstance(r[0],str) and isinstance(r[1],str)
    if not ok: bad+=1; print(c,r if isinstance(r[1],str) or isinstance(r[0],str) else (r[0][1],r[1][1],"values" if r[0][0]!=r[1][0] else ""))
print(bad,"bad")
sys.exit(bad != 0)
