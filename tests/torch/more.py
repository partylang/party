#!/usr/bin/env python3
"""The rest of PyTorch's functions and methods in party.torch, against PyTorch: party/torch/_more.py,
_linalg.py, _special.py and _fft.py. Each case below is worked out by both on the same numbers and
must give the same dtype, shape and bytes, the same gradients for what wants them, or the same kind
of error. Run it with a Python that has PyTorch:

    path/to/python tests/torch/more.py [-v] [words of the cases to run]

Identical means the same bytes; "to rounding" within a few units of the last place. Afterwards comes
what share of each of PyTorch's namespaces is there, and every name that is not must have its reason
in LEFT_OUT. A name that is there and in no case counts as a failure.
"""
import ctypes
import os
import re
import sys
import types
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
warnings.simplefilter("ignore")

import torch as real
import torch.nn.utils.parametrizations, torch.nn.utils.parametrize, torch.utils.checkpoint      # noqa: E401,F401
import party.torch as mine
from party.torch import _more

if not hasattr(mine, "hypot"):
    _more.install()
mine_functional = mine.nn.functional
VERBOSE, ONLY = "-v" in sys.argv, [a for a in sys.argv[1:] if not a.startswith("-")]
for torch in (real, mine):
    torch.set_num_threads(1)       # how a long sum is split among threads shows in its last bit
real.manual_seed(11)
mine.manual_seed(11)
r = real.randn
f8, c8, c16 = real.float64, real.complex64, real.complex128
BASE = {
    "a": r(3, 4), "b": r(3, 4), "v": r(4), "w": r(4), "p": real.rand(3, 4) * 0.8 + 0.1, "g": real.rand(3, 4) * 8 + 0.2, "h": r(3, 4).half(), "t": r(2, 3, 4),
    "d": r(3, 4, dtype=f8), "dp": real.rand(3, 4, dtype=f8) * 0.8 + 0.1, "dg": real.rand(3, 4, dtype=f8) * 30 + 0.2, "dv": r(4, dtype=f8), "s": real.tensor(1.75),
    "i": real.randint(-9, 9, (3, 4)), "j": real.randint(1, 12, (3, 4)), "i32": real.randint(-9, 9, (3, 4), dtype=real.int32), "u8": real.randint(0, 255, (3, 4), dtype=real.uint8),
    "k": real.randint(0, 2, (3, 4)) > 0, "ix": real.tensor([2, 0, 1, 2]), "deg": real.tensor([[0, 1, 2, 3], [4, 5, 7, 9], [12, 3, 6, 1]]),
    "ties": real.tensor([[1., 3., 3., 1.], [2., 2., 2., 5.], [0., -1., 5., 5.]]), "far": r(60) * 30, "long": r(400), "dlong": r(300, dtype=f8) * 3, "x": real.tensor(
        [0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-30, 3.0, -2.0, 1.0, -1.0, 0.5, 10.0, 1e20]),
    "holes": real.tensor([[1., float("nan"), 3., 0.5], [2., 7., float("nan"), float("nan")], [0., -1., 5., 2.]]), "e0": real.zeros(0, 3),
    "c": r(3, 4, dtype=c8), "cv": r(5, dtype=c8), "cd": r(3, 4, dtype=c16), "ct": r(2, 3, 5, dtype=c8),
    "A": r(4, 4), "B": r(4, 2), "S": r(5, 5), "T": r(6, 4), "W": r(2, 4, 6), "Q": r(2, 3, 4, 4), "C": r(2, 3, 4, 2), "big": r(50, 50),
    "Ad": r(4, 4, dtype=f8), "Bd": r(4, 2, dtype=f8), "Td": r(6, 4, dtype=f8), "Wd": r(2, 4, 6, dtype=f8), "Ac": r(4, 4, dtype=c8), "Bc": r(4, 2, dtype=c8), "Tc": r(6, 4, dtype=c16),
    "sing": real.ones(3, 3), "img": r(2, 4, 8, 8), "k2": r(6, 2, 3, 3), "seq": r(2, 4, 12), "k1": r(6, 2, 3), "vol": r(1, 4, 5, 5, 5), "k3": r(2, 4, 2, 2, 2),
    "wave": r(64), "waves": r(2, 40), "dwave": r(50, dtype=f8), "lab": real.tensor([[1., 0., 1., 0.], [0., 1., 1., 0.], [1., 1., 0., 1.]]), "pm": real.tensor([1., -1., 1.]),
}
FLOATS = [n for n, v in BASE.items() if v.is_floating_point() or v.is_complex()]
L, SP, FT = "torch.linalg.", "torch.special.", "torch.fft."
CASES = {}
CASES["one number at a time"] = r"""
torch.hypot(a, b) ; torch.hypot(d, d + 1) ; torch.hypot(long, long.flip(0)) ; torch.hypot(dlong, dlong.flip(0)) ; torch.hypot(x, x.flip(0)) ; a.hypot(v) ; torch.copysign(a, b) ; torch.copysign(a, -1.0) ; torch.copysign(i, b) ; torch.copysign(x, -x) ; torch.nextafter(a, b) ; torch.nextafter(x, x.flip(0))
torch.nextafter(d, d + 1) ; torch.nextafter(i, i) ; torch.fmax(a, b) ; torch.fmin(a, b) ; torch.fmax(holes, a) ; torch.fmin(a, holes) ; torch.fmax(i, j) ; torch.fmin(i, j) ; torch.fmax(ties, ties.flip(1)) ; torch.float_power(p, 2) ; torch.float_power(p, b) ; torch.float_power(i, 2) ; torch.float_power(2.0, a) ; torch.float_power(d, 3)
torch.logaddexp(a, b) ; torch.logaddexp(a, v) ; torch.logaddexp(long, long.flip(0)) ; torch.logaddexp(d, 2 * d) ; torch.logaddexp(x, x) ; torch.logaddexp(x, x.flip(0)) ; torch.logaddexp(a, a[:, :1]) ; torch.logaddexp2(a, b) ; torch.logaddexp2(long, long.flip(0)) ; torch.logaddexp2(d, -d) ; torch.logaddexp(h, h + 1)
torch.xlogy(a, p) ; torch.xlogy(i, p) ; torch.xlogy(2.0, p) ; torch.xlogy(a, 3.0) ; torch.xlogy(x, x) ; torch.xlogy(0 * a, 0 * p) ; a.xlogy(p) ; torch.logit(p) ; torch.logit(p, 0.2) ; torch.logit(x) ; torch.logit(dp) ; torch.logit(h) ; torch.logit(long.sigmoid()) ; torch.logit(x, 0.1)
torch.sinc(a) ; torch.sinc(x) ; torch.sinc(i) ; torch.sinc(d) ; torch.sinc(c) ; torch.frac(a) ; torch.frac(x) ; torch.frac(d) ; torch.frac(i) ; torch.deg2rad(a) ; torch.rad2deg(a) ; torch.deg2rad(i) ; torch.rad2deg(d) ; torch.deg2rad(c) ; torch.erfinv(p) ; torch.erfinv(x) ; torch.erfinv(dp) ; torch.erfinv(h) ; a.tanh().erfinv()
torch.lgamma(g) ; torch.lgamma(a) ; torch.lgamma(x) ; torch.lgamma(dg) ; torch.lgamma(i) ; torch.lgamma(dlong) ; torch.lgamma(far) ; torch.digamma(g) ; torch.digamma(a) ; torch.digamma(x) ; torch.digamma(dg) ; torch.digamma(h) ; torch.polygamma(0, g) ; torch.polygamma(1, g) ; torch.polygamma(2, g) ; torch.polygamma(3, dg) ; torch.polygamma(1, a) ; g.polygamma(2) ; torch.polygamma(-1, g) ; torch.polygamma(1, i)
torch.mvlgamma(g + 2, 3) ; torch.mvlgamma(dg + 2, 2) ; torch.mvlgamma(j + 3, 2) ; torch.mvlgamma(g, 0) ; torch.igamma(g, g.flip(0)) ; torch.igammac(g, g.flip(0)) ; torch.igamma(dg, dg + 1) ; torch.igammac(dg, dg * 1.01) ; torch.igamma(x, x.flip(0)) ; torch.igammac(x, x.flip(0)) ; torch.igamma(i, g) ; g.igamma(g)
torch.i0(a) ; torch.i0(g) ; torch.i0(x) ; torch.i0(d) ; torch.i0(h) ; torch.gcd(i, j) ; torch.lcm(i, j) ; torch.gcd(i, 6) ; torch.gcd(i32, i32) ; torch.gcd(a, b) ; torch.lcm(u8, u8) ; torch.heaviside(a, b) ; torch.heaviside(x, x.flip(0)) ; torch.heaviside(i, j) ; torch.heaviside(a, d) ; a.heaviside(s)
torch.ldexp(a, deg) ; torch.ldexp(a, i) ; torch.ldexp(d, 3) ; torch.ldexp(i, j) ; a.ldexp(deg) ; torch.frexp(a) ; torch.frexp(d) ; torch.frexp(h) ; torch.frexp(i) ; torch.frexp(x[:2]) ; torch.angle(a) ; torch.angle(c) ; torch.angle(i) ; torch.angle(x) ; torch.angle(cd) ; torch.polar(p, a) ; torch.polar(dp, d) ; torch.polar(a, d) ; torch.polar(i, i)
torch.isposinf(x) ; torch.isneginf(x) ; torch.isposinf(i) ; torch.isreal(c) ; torch.isreal(a) ; torch.positive(a) ; torch.positive(k) ; torch.conj_physical(c) ; torch.conj_physical(a) ; torch.resolve_conj(c) ; torch.resolve_neg(a) ; torch.is_conj(a) ; torch.is_neg(a) ; torch.is_distributed(a) ; torch.is_inference(a) ; torch.is_signed(u8) ; torch.is_signed(a)
torch.imag(c) ; torch.imag(a) ; torch.view_as_real(c) ; torch.view_as_complex(t.reshape(3, 4, 2)) ; torch.view_as_complex(a) ; torch.view_as_complex(i) ; torch.view_as_real(a) ; torch.clamp_max(a, 0.2) ; torch.clamp_min(a, 0.2) ; torch.clamp_min(a, b) ; c.mH ; c.H ; a.mH ; t.mH ; t.H ; a.adjoint() ; torch.adjoint(c) ; c.imag
torch.hypot(a, b, out=torch.zeros(3, 4)) ; torch.fmax(a, 2.0, out=torch.zeros(3, 4)) ; torch.angle(a, out=torch.zeros(3, 4)) ; torch.frexp(a, out=(torch.zeros(3, 4), torch.zeros(3, 4, dtype=torch.int32))) ; torch.gcd(i, j, out=torch.zeros(3, 4, dtype=torch.long))
"""
CASES["reductions"] = r"""
torch.logcumsumexp(a, 1) ; torch.logcumsumexp(a, 0) ; torch.logcumsumexp(d, 1) ; torch.logcumsumexp(x[:4], 0) ; torch.logcumsumexp(i, 1) ; torch.logcumsumexp(s, 0) ; torch.logcumsumexp(long, 0) ; torch.trapezoid(a) ; torch.trapezoid(a, dx=0.5) ; torch.trapezoid(a, v) ; torch.trapezoid(a, b, dim=0) ; torch.trapezoid(a, dim=0) ; torch.trapezoid(k) ; torch.trapezoid(a, v, dim=0) ; torch.trapezoid(i) ; torch.trapezoid(e0, dim=0)
torch.trapz(a, b) ; torch.trapz(a, dx=2) ; torch.cumulative_trapezoid(a) ; torch.cumulative_trapezoid(a, v) ; torch.cumulative_trapezoid(a, b, dim=0) ; torch.cumulative_trapezoid(d, dx=0.3) ; torch.renorm(a, 2, 0, 1.0) ; torch.renorm(a, 1, 1, 0.5) ; torch.renorm(t, 2, 1, 1.5) ; torch.renorm(v, 2, 0, 1.0) ; torch.renorm(d, 3, 0, 1.0) ; torch.renorm(a, -1, 0, 1.0)
torch.histc(a, 5) ; torch.histc(a, 5, -1, 1) ; torch.histc(long) ; torch.histc(i) ; torch.histc(a, 5, 1, -1) ; torch.histc(d, 7, -2, 2) ; torch.histc(a, 0) ; torch.histogram(a, 5) ; torch.histogram(a, 4, range=(-1., 1.)) ; torch.histogram(a, torch.tensor([-1., 0., 2.])) ; torch.histogram(a, 5, weight=p) ; torch.histogram(a, 5, density=True) ; torch.histogram(long, 20) ; torch.histogram(i, 3)
torch.histogramdd(a, [2, 2, 2, 2]) ; torch.histogramdd(T, 2) ; torch.histogramdd(T[:, :2], [3, 2], density=True) ; torch.histogramdd(T[:, :2], bins=[torch.tensor([-1., 0., 1.]), torch.tensor([-2., 2.])], weight=T[:, 0].abs())
torch.cov(a) ; torch.cov(v) ; torch.cov(i) ; torch.cov(d, correction=0) ; torch.cov(a, fweights=torch.tensor([1, 2, 3, 1])) ; torch.cov(a, aweights=p[0]) ; torch.cov(a, fweights=torch.tensor([1, 2, 3, 1]), aweights=p[0]) ; torch.cov(t) ; torch.cov(k) ; torch.cov(c) ; torch.corrcoef(a) ; torch.corrcoef(v) ; torch.corrcoef(d) ; a.cov(correction=0) ; a.corrcoef()
torch.mode(ties) ; torch.mode(ties, 0) ; torch.mode(i, 1, True) ; torch.mode(ties, keepdim=True) ; torch.mode(a) ; torch.mode(s) ; torch.mode(deg % 3, 1) ; torch.nanmedian(holes) ; torch.nanmedian(holes, 1) ; torch.nanmedian(holes, 0) ; torch.nanmedian(a) ; torch.nanmedian(a, 1, True) ; torch.nanmedian(i) ; torch.nanquantile(holes, 0.4) ; torch.nanquantile(holes, 0.5, dim=1) ; torch.nanquantile(holes, torch.tensor([0.2, 0.7]), dim=0)
torch.nanquantile(holes, 0.3, dim=1, keepdim=True) ; torch.nanquantile(holes, 0.3, dim=1, interpolation="lower") ; torch.nanquantile(holes, 0.3, dim=1, interpolation="nearest") ; torch.nanquantile(holes, 0.3, dim=1, interpolation="midpoint") ; torch.nanquantile(i, 0.3) ; torch.nanquantile(a, 2.0) ; torch.nanquantile(a, torch.tensor([0.2, 0.7]), keepdim=True)
torch.gradient(a) ; torch.gradient(a, spacing=0.5) ; torch.gradient(a, dim=1) ; torch.gradient(a, spacing=(0.5, 2.0)) ; torch.gradient(a, spacing=(torch.tensor([0., 1., 3.]), torch.tensor([0., 1., 3., 4.]))) ; torch.gradient(a, edge_order=2) ; torch.gradient(a, spacing=(torch.tensor([0., 1., 3.]), torch.tensor([0., 1., 3., 4.])), edge_order=2) ; torch.gradient(a, edge_order=3) ; torch.gradient(i)
torch.segment_reduce(T, "sum", lengths=torch.tensor([2, 4])) ; torch.segment_reduce(T, "mean", lengths=torch.tensor([2, 4])) ; torch.segment_reduce(T, "max", offsets=torch.tensor([0, 1, 6])) ; torch.segment_reduce(T, "min", lengths=torch.tensor([1, 5])) ; torch.segment_reduce(T, "prod", lengths=torch.tensor([3, 3])) ; torch.segment_reduce(T, "other", lengths=torch.tensor([3, 3]))
torch.norm_except_dim(a) ; torch.norm_except_dim(t, 2, 1) ; torch.norm_except_dim(a, 2, -1) ; torch.frobenius_norm(a, [0, 1]) ; torch.nuclear_norm(A) ; torch.nuclear_norm(A, keepdim=True) ; torch.trapz(a, b, out=1)
"""
CASES["shapes and places"] = r"""
torch.as_strided(a, (2, 2), (4, 1)) ; torch.as_strided(a, (2, 2), (1, 2), 1) ; torch.as_strided(a, (3, 3), (1, 1)) ; torch.as_strided(a.T, (2, 3), (3, 1)) ; torch.as_strided(a[1:], (2, 2), (1, 1)) ; torch.as_strided(a, (5, 5), (4, 1)) ; torch.as_strided(a, (2,), (1, 1)) ; a.as_strided((4, 2), (0, 1)) ; torch.as_strided_copy(a, (2, 2), (1, 1)) ; torch.as_strided_scatter(a, b[:2, :2], (2, 2), (4, 1))
torch.select_scatter(a, v, 0, 1) ; torch.select_scatter(a, b[:, 0], 1, -1) ; torch.select_scatter(a, v, 1, 0) ; torch.slice_scatter(a, b[:2], 0, 1) ; torch.slice_scatter(a, b[:, :2], 1, 0, 4, 2) ; torch.diagonal_scatter(A, v) ; torch.diagonal_scatter(A, v[:3], 1) ; a.select_scatter(v, 0, 2) ; A.diagonal_scatter(v) ; a.slice_scatter(b[:1], 0, 2)
torch.alias_copy(a) ; torch.detach_copy(a) ; torch.diagonal_copy(A) ; torch.expand_copy(v, (2, 4)) ; torch.narrow_copy(a, 1, 1, 2) ; torch.permute_copy(t, (2, 0, 1)) ; torch.select_copy(a, 0, 1) ; torch.slice_copy(a, 1, 1, 3) ; torch.split_copy(a, 2) ; torch.split_with_sizes_copy(a, [1, 2]) ; torch.squeeze_copy(a[None]) ; torch.t_copy(a) ; torch.transpose_copy(a, 0, 1) ; torch.unbind_copy(a) ; torch.unfold_copy(v, 0, 2, 1) ; torch.unsqueeze_copy(a, 1) ; torch.view_copy(a, (4, 3)) ; torch.view_as_complex_copy(t.reshape(3, 4, 2)) ; torch.view_as_real_copy(c)
torch.unsafe_chunk(a, 2) ; torch.unsafe_split(a, 2) ; torch.unsafe_split_with_sizes(a, [1, 2]) ; a.split_with_sizes([1, 2]) ; a.narrow_copy(0, 1, 1) ; torch.hsplit(a, 2) ; torch.hsplit(v, 2) ; torch.hsplit(a, [1, 3]) ; torch.hsplit(a, 3) ; torch.vsplit(T, 3) ; torch.vsplit(v, 2) ; torch.dsplit(t, 2) ; torch.dsplit(a, 2) ; a.hsplit(2) ; T.vsplit([1]) ; t.dsplit(4)
torch.diagflat(v) ; torch.diagflat(a, 1) ; torch.block_diag(a, v, s) ; torch.block_diag(a, i) ; torch.block_diag(t) ; torch.combinations(v) ; torch.combinations(v, 3) ; torch.combinations(v, 2, True) ; torch.combinations(a) ; torch.combinations(ix, 0) ; torch.unravel_index(torch.tensor([3, 7, 11]), (3, 4)) ; torch.unravel_index(torch.tensor(5), (2, 3)) ; torch.range(1, 4) ; torch.range(0, 2, 0.5) ; torch.range(0, 5, dtype=torch.int64)
torch.empty_permuted((2, 3, 4), (0, 2, 1)).stride() ; torch.empty_strided((2, 3), (1, 2)).shape ; torch.is_same_size(a, b) ; torch.is_same_size(a, v) ; torch.is_nonzero(s) ; torch.is_nonzero(a) ; torch.is_nonzero(torch.zeros(1)) ; torch.frombuffer(bytearray(b"abcdefgh"), dtype=torch.int16) ; torch.frombuffer(bytearray(b"abcdefgh"), dtype=torch.uint8, count=3, offset=2) ; torch.frombuffer(bytearray(b"abc"), dtype=torch.int16)
torch.from_file(FILE, size=4) ; torch.nonzero_static(i, size=5) ; torch.nonzero_static(k, size=20, fill_value=7) ; torch.nonzero_static(k, size=-1) ; torch.vander(v) ; torch.vander(v, 3, True) ; torch.vander(ix) ; torch.vander(dv, 6) ; torch.vander(a) ; torch.put(a, ix, v) ; torch.put(a, ix, v, True) ; torch.put(a, torch.tensor([-1, 99]), v[:2]) ; a.put(torch.tensor([-1, 3]), v[:2])
torch.index_reduce(a, 0, torch.tensor([0, 2, 0]), b, "prod") ; torch.index_reduce(a, 0, torch.tensor([0, 2, 0]), b, "mean") ; torch.index_reduce(a, 0, torch.tensor([0, 2, 0]), b, "amax") ; torch.index_reduce(a, 0, torch.tensor([0, 2, 0]), b, "amin", include_self=False) ; torch.index_reduce(a, 1, torch.tensor([0, 2, 0, 1]), b, "prod", include_self=False) ; torch.index_reduce(i, 0, torch.tensor([0, 2, 0]), j, "mean") ; torch.index_reduce(a, 0, torch.tensor([0, 2, 0]), b, "mean", include_self=False) ; torch.index_reduce(a, 0, torch.tensor([0, 2, 0]), b, "sum")
a.scatter_reduce(0, deg % 3, b, "prod") ; a.scatter_reduce(0, deg % 3, b, "amax") ; a.scatter_reduce(0, deg % 3, b, "amin", include_self=False) ; a.scatter_reduce(0, deg % 3, b, "mean") ; torch.scatter_reduce(a, 1, deg % 4, b, "sum") ; torch.scatter_reduce(a, 1, deg % 4, b, "prod", include_self=False) ; torch.scatter_reduce(ties, 0, deg % 3, ties, "amax") ; torch.scatter_reduce(i, 0, deg % 3, j, "amax") ; torch.scatter_reduce(a, 0, deg % 3, b, "nothing")
torch.fill(a, 2.0) ; torch.fill(a, s) ; a[1:, 2:].storage_offset() ; a.T[1].storage_offset() ; a.dim_order() ; t.permute(2, 0, 1).dim_order() ; a.sum_to_size(1, 4) ; a.sum_to_size(3, 1) ; a.sum_to_size(5) ; t.sum_to_size(3, 4) ; a.to_dense() ; a.resize_as(b) ; a.T.resize(12)
"""
CASES["matrix sums"] = r"""
torch.addbmm(torch.ones(3, 3), t, t.mT) ; torch.addbmm(torch.ones(3, 3), t, t.mT, beta=0.5, alpha=2) ; torch.addmv(p[:, 0], a, v) ; torch.addmv(p[:, 0], a, v, beta=0.5, alpha=2) ; torch.addmv(i[:, 0], i, i[0]) ; torch.addmv(v, a, a) ; torch.addr(a, p[:, 0], v) ; torch.addr(a, p[:, 0], v, beta=2, alpha=0.5) ; torch.addr(i, i[:, 0], i[0]) ; torch.chain_matmul(a, A, B) ; torch.cross(a[:, :3], b[:, :3], dim=1) ; torch.cross(a, b) ; torch.cross(A, A) ; a.cross(b) ; torch.vdot(v, w) ; torch.vdot(cv, cv) ; a.addr(p[:, 0], v) ; v.addmv(A, w)
"""
CASES["special"] = " ; ".join(f"{SP}{n}({x})" for n in """bessel_j0 bessel_j1 bessel_y0 bessel_y1 digamma entr erf erfc erfcx erfinv exp2 expit expm1 gammaln i0 i0e i1 i1e log1p
log_ndtr logit modified_bessel_i0 modified_bessel_i1 modified_bessel_k0 modified_bessel_k1 ndtr ndtri psi round sinc airy_ai scaled_modified_bessel_k0 scaled_modified_bessel_k1
spherical_bessel_j0""".split() for x in ("a", "p", "x", "far", "dg", "i")) + " ; " + " ; ".join(
    f"{SP}{n}({x})" for n in ("chebyshev_polynomial_t", "chebyshev_polynomial_u", "chebyshev_polynomial_v", "chebyshev_polynomial_w", "hermite_polynomial_h", "hermite_polynomial_he",
                              "laguerre_polynomial_l", "legendre_polynomial_p", "shifted_chebyshev_polynomial_t", "shifted_chebyshev_polynomial_u", "shifted_chebyshev_polynomial_v",
                              "shifted_chebyshev_polynomial_w") for x in ("a, deg", "p, deg", "d, 5", "dp, deg", "0.3, deg", "x, 4")) + r"""
torch.special.polygamma(1, a) ; torch.special.polygamma(2, dg) ; torch.special.multigammaln(g + 2, 3) ; torch.special.gammainc(g, g.flip(1)) ; torch.special.gammaincc(dg, dg.flip(0)) ; torch.special.zeta(g + 1, p) ; torch.special.zeta(dg + 1, dp) ; torch.special.zeta(2.0, p) ; torch.special.zeta(x, x.flip(0)) ; torch.special.xlog1py(a, p) ; torch.special.xlog1py(x, x) ; torch.special.xlog1py(a, 0.5) ; torch.special.xlogy(a, p)
torch.special.logsumexp(a, 1) ; torch.special.softmax(a, 1) ; torch.special.log_softmax(a, 1) ; torch.special.ndtri(h) ; torch.special.i0e(h) ; torch.special.entr(p, out=torch.zeros(3, 4)) ; torch.special.round(d, decimals=1)
"""
CASES["windows and pieces of signals"] = r"""
torch.hann_window(10) ; torch.hann_window(10, False) ; torch.hann_window(1) ; torch.hann_window(0) ; torch.hamming_window(9) ; torch.hamming_window(9, True, 0.5) ; torch.hamming_window(9, True, 0.5, 0.4) ; torch.blackman_window(12) ; torch.blackman_window(12, False, dtype=torch.float64) ; torch.bartlett_window(11) ; torch.bartlett_window(8, False) ; torch.kaiser_window(10) ; torch.kaiser_window(10, False, 5.0) ; torch.kaiser_window(7, dtype=torch.float64) ; torch.hann_window(5, dtype=torch.int64) ; torch.hann_window(-1)
torch.signal.windows.bartlett(9) ; torch.signal.windows.blackman(9) ; torch.signal.windows.cosine(9) ; torch.signal.windows.exponential(9, tau=2.0) ; torch.signal.windows.gaussian(9, std=1.5) ; torch.signal.windows.general_cosine(9, a=[0.5, 0.3, 0.2]) ; torch.signal.windows.general_hamming(9) ; torch.signal.windows.hamming(9, sym=False) ; torch.signal.windows.hann(9) ; torch.signal.windows.kaiser(9, beta=5.0) ; torch.signal.windows.nuttall(9) ; torch.signal.windows.gaussian(9, std=-1.0)
torch.stft(wave, 16, return_complex=True) ; torch.stft(waves, 8, 3, window=torch.hann_window(8), return_complex=True) ; torch.stft(wave, 16, 4, 10, torch.hann_window(10), return_complex=True, normalized=True) ; torch.stft(wave, 16, center=False, return_complex=True, onesided=False) ; torch.stft(wave, 16, return_complex=False) ; torch.stft(dwave, 10, return_complex=True, pad_mode="constant") ; torch.stft(wave, 100, return_complex=True, center=False) ; torch.stft(wave, 16) ; wave.stft(16, return_complex=True)
torch.istft(torch.stft(wave, 16, window=torch.hann_window(16), return_complex=True), 16, window=torch.hann_window(16)) ; torch.istft(torch.stft(waves, 8, 2, window=torch.hann_window(8), return_complex=True), 8, 2, window=torch.hann_window(8), length=40) ; torch.istft(a, 16) ; torch.istft(torch.stft(wave, 16, return_complex=True, normalized=True), 16, normalized=True)
"""
CASES["fft"] = r"""
torch.fft.fft(a) ; torch.fft.fft(c) ; torch.fft.fft(i) ; torch.fft.fft(a, 7) ; torch.fft.fft(a, 3, 0) ; torch.fft.fft(a, norm="ortho") ; torch.fft.fft(c, norm="forward") ; torch.fft.fft(d) ; torch.fft.fft(cd) ; torch.fft.fft(h) ; torch.fft.fft(a, 0) ; torch.fft.fft(a, dim=5) ; torch.fft.fft(s) ; torch.fft.fft(a, norm="x") ; torch.fft.fft(long) ; torch.fft.fft(dlong) ; torch.fft.fft(far[:59]) ; torch.fft.fft(far[:37])
torch.fft.ifft(a) ; torch.fft.ifft(c) ; torch.fft.ifft(c, 6, norm="ortho") ; torch.fft.ifft(cd, dim=0) ; torch.fft.rfft(a) ; torch.fft.rfft(wave) ; torch.fft.rfft(dwave, 33) ; torch.fft.rfft(c) ; torch.fft.rfft(a, norm="forward") ; torch.fft.irfft(c) ; torch.fft.irfft(c, 7) ; torch.fft.irfft(cd, 6, 0) ; torch.fft.irfft(a) ; torch.fft.irfft(c, norm="ortho") ; torch.fft.irfft(c[:, :1])
torch.fft.hfft(c) ; torch.fft.hfft(c, 5) ; torch.fft.ihfft(a) ; torch.fft.ihfft(a, 6, norm="ortho") ; torch.fft.ihfft(c) ; torch.fft.fft2(a) ; torch.fft.fft2(ct) ; torch.fft.fft2(ct, (4, 4), norm="ortho") ; torch.fft.ifft2(ct) ; torch.fft.rfft2(a) ; torch.fft.rfft2(t, (4, 6)) ; torch.fft.irfft2(ct) ; torch.fft.irfft2(ct, (3, 7)) ; torch.fft.hfft2(ct) ; torch.fft.ihfft2(t)
torch.fft.fftn(t) ; torch.fft.fftn(ct) ; torch.fft.fftn(ct, dim=(0, 2)) ; torch.fft.fftn(ct, s=(4,)) ; torch.fft.fftn(ct, s=(4, 4), dim=(1,)) ; torch.fft.fftn(ct, dim=(1, 1)) ; torch.fft.ifftn(ct) ; torch.fft.ifftn(t, norm="forward") ; torch.fft.rfftn(t) ; torch.fft.rfftn(ct) ; torch.fft.rfftn(t, dim=()) ; torch.fft.irfftn(ct) ; torch.fft.irfftn(ct, s=(2, 3, 6)) ; torch.fft.hfftn(ct) ; torch.fft.ihfftn(t) ; torch.fft.ihfftn(t, norm="ortho")
torch.fft.fftfreq(7) ; torch.fft.fftfreq(8, 0.5) ; torch.fft.fftfreq(5, dtype=torch.float64) ; torch.fft.rfftfreq(7) ; torch.fft.rfftfreq(8, 0.25) ; torch.fft.fftshift(a) ; torch.fft.fftshift(t, dim=1) ; torch.fft.ifftshift(a) ; torch.fft.ifftshift(v, 0) ; torch.fft.rfft(a, out=torch.zeros(3, 3, dtype=torch.complex64))
"""
CASES["linalg"] = " ; ".join(L + c for c in r"""det(A) ; det(Q) ; det(Ad) ; det(Ac) ; det(sing) ; det(a) ; det(i) ; det(A.mT) ; det(big) ; slogdet(A) ; slogdet(Q) ; slogdet(Ac) ; inv(A) ; inv(Q) ; inv(Ac) ; inv(sing) ; inv(a) ; inv(big) ; inv_ex(sing) ; inv_ex(Ad)
solve(A, B) ; solve(A, v) ; solve(Q, C) ; solve(A, B.mT, left=False) ; solve(Ac, Bc) ; solve(Ad, Bd) ; solve(sing, sing) ; solve(A, Bd) ; solve(A, a) ; solve(A, Q) ; solve_ex(A, B) ; solve_ex(sing, sing) ; lu_factor(A) ; lu_factor(T) ; lu_factor(W) ; lu_factor_ex(Ad) ; lu_factor(sing) ; lu(A) ; lu(T) ; lu(W) ; lu(Ac)
lu_solve(*torch.linalg.lu_factor(A), B) ; lu_solve(*torch.linalg.lu_factor(Q), C) ; lu_solve(*torch.linalg.lu_factor(A), B, adjoint=True) ; lu_solve(*torch.linalg.lu_factor(A), B.mT, left=False) ; lu_solve(*torch.linalg.lu_factor(Ad), Bd, adjoint=True) ; solve_triangular(A, B, upper=True) ; solve_triangular(A, B, upper=False) ; solve_triangular(A.mT, B, upper=True) ; solve_triangular(A, B.mT, upper=True, left=False) ; solve_triangular(A, B, upper=False, unitriangular=True) ; solve_triangular(Q, C, upper=True) ; solve_triangular(A, C, upper=True) ; solve_triangular(Ac, Bc, upper=True) ; solve_triangular(A, a, upper=True)
cholesky(A @ A.mT + torch.eye(4)) ; cholesky(Q @ Q.mT + torch.eye(4), upper=True) ; cholesky(Ac @ Ac.mT.conj() + torch.eye(4)) ; cholesky(A) ; cholesky(Ad @ Ad.mT) ; cholesky_ex(A) ; cholesky_ex(A @ A.mT + torch.eye(4)) ; qr(A) ; qr(T) ; qr(W) ; qr(Tc) ; qr(T, "complete") ; qr(W, "complete") ; qr(T, "r") ; qr(A, "x") ; qr(v) ; householder_product(T, v) ; householder_product(T, v[:3]) ; householder_product(a, v)
eigh(S + S.mT) ; eigh(Q + Q.mT) ; eigh(Ac + Ac.mT.conj()) ; eigh(S + S.mT, "U") ; eigh(Ad + Ad.mT) ; eigh(S, "x") ; eigvalsh(S + S.mT) ; eigvalsh(Ad + Ad.mT, "U") ; eig(A) ; eig(Q) ; eig(Ac) ; eig(Ad) ; eigvals(A) ; eigvals(Ad) ; eigvals(Ac) ; eig(a) ; svd(A) ; svd(T) ; svd(W) ; svd(T, False) ; svd(W, full_matrices=False) ; svd(Td, False) ; svd(Tc, False) ; svdvals(T) ; svdvals(Wd) ; svdvals(Tc) ; svd(v)
pinv(A) ; pinv(T) ; pinv(W) ; pinv(A + A.mT, hermitian=True) ; pinv(sing) ; pinv(T, rtol=0.5) ; pinv(T, atol=1.0) ; pinv(Td) ; lstsq(T, T[:, :2]) ; lstsq(T, T[:, 0]) ; lstsq(T, T[:, :2] + 1, driver="gelsd") ; lstsq(T, T[:, :2] + 1, driver="gels") ; lstsq(T, T[:, :2] + 1, driver="gelss") ; lstsq(W, W[..., :1]) ; lstsq(Td, Td[:, :1] + 1) ; lstsq(T, A) ; lstsq(T, T[:, :2], driver="x")
matrix_norm(A) ; matrix_norm(Q) ; matrix_norm(A, 1) ; matrix_norm(A, -1) ; matrix_norm(Q, float("inf")) ; matrix_norm(A, 2) ; matrix_norm(A, -2) ; matrix_norm(W, "nuc") ; matrix_norm(W, "nuc", keepdim=True) ; matrix_norm(W, 2, (0, 2)) ; matrix_norm(W, 1, (2, 0), keepdim=True) ; matrix_norm(A, 3) ; matrix_norm(v) ; matrix_norm(Ac) ; vector_norm(a) ; vector_norm(Q) ; vector_norm(a, 3) ; vector_norm(t, 2, 1) ; vector_norm(t, 1, (0, 2)) ; vector_norm(a, float("inf")) ; vector_norm(a, float("-inf"), 0) ; vector_norm(a, 0) ; vector_norm(a, 0.5, 1) ; vector_norm(a, 1.5, 1, True) ; vector_norm(long) ; vector_norm(big, 2, 0) ; vector_norm(i) ; vector_norm(a, dtype=torch.float64) ; vector_norm(c)
norm(a) ; norm(A, 2) ; norm(v, 3) ; norm(Q) ; norm(a, "fro") ; norm(a, 1) ; norm(a, 2, 1) ; norm(t, 2) ; norm(t, 2, (0, 1)) ; norm(d, "nuc") ; matrix_power(A, 0) ; matrix_power(A, 1) ; matrix_power(A, 3) ; matrix_power(A, -2) ; matrix_power(A, 5) ; matrix_power(t @ t.mT, 4) ; matrix_power(a, 2) ; matrix_rank(A) ; matrix_rank(sing) ; matrix_rank(W) ; matrix_rank(A + A.mT, hermitian=True) ; matrix_rank(T, atol=2.0) ; matrix_rank(T, rtol=0.5) ; matrix_rank(v)
cond(A) ; cond(A, 1) ; cond(Q, -2) ; cond(A, "fro") ; cond(A, "nuc") ; cond(sing, 1) ; cond(A, 5) ; cond(A, float("inf")) ; matrix_exp(A) ; matrix_exp(t @ t.mT * 0.1) ; matrix_exp(A * 0.01) ; matrix_exp(A * 0.1) ; matrix_exp(A * 0.3) ; matrix_exp(Ad) ; matrix_exp(Ad * 1e-3) ; matrix_exp(a) ; matrix_exp(Ac) ; matrix_sqrth(A @ A.mT) ; matrix_sqrth(Ad @ Ad.mT) ; polar(T) ; polar(Ad) ; polar(a)
multi_dot([a, A, B]) ; multi_dot([v, A, B]) ; multi_dot([a, A, A, B]) ; multi_dot([v, A]) ; multi_dot([a]) ; multi_dot([a, a]) ; multi_dot([v, A, v]) ; tensorinv(A.reshape(2, 2, 4)) ; tensorinv(A.reshape(4, 2, 2), 1) ; tensorinv(a) ; tensorsolve(A.reshape(2, 2, 4), a[:2, :2]) ; tensorsolve(A.reshape(2, 4, 2), a[:2, :2], dims=(1,)) ; tensorsolve(a, a) ; vander(v) ; vander(v, N=3) ; vander(a) ; vander(ix) ; vecdot(a, b) ; vecdot(v, w) ; vecdot(a, b, dim=0) ; vecdot(c, c) ; vecdot(a, d)
cross(a[:, :3], b[:, :3]) ; cross(a, b, dim=0) ; cross(a, b) ; cross(d[:, :3], d[:, 1:]) ; cross(i[:, :3], j[:, :3]) ; diagonal(Q) ; diagonal(A, offset=1) ; matmul(a, A) ; ldl_factor(A + A.mT) ; ldl_factor(Q + Q.mT) ; ldl_factor_ex(Ad + Ad.mT) ; ldl_factor(Ac + Ac.mT.conj(), hermitian=True) ; ldl_solve(*torch.linalg.ldl_factor(A + A.mT), B) ; ldl_factor(a) ; inv(A, out=torch.zeros(4, 4)) ; qr(T, out=(torch.zeros(6, 4), torch.zeros(4, 4))) ; LinAlgError.__mro__[1].__name__""".replace("\n", " ; ").split(" ; ")) + r"""
torch.det(A) ; torch.logdet(A @ A.mT) ; torch.logdet(A) ; torch.slogdet(A) ; torch.inverse(A) ; torch.cholesky(A @ A.mT + torch.eye(4)) ; torch.cholesky_inverse(A.tril() + 3 * torch.eye(4)) ; torch.cholesky_inverse(A.triu() + 3 * torch.eye(4), True) ; torch.cholesky_solve(B, A.tril() + 3 * torch.eye(4)) ; torch.cholesky_solve(B, A.triu() + 3 * torch.eye(4), True) ; torch.geqrf(T) ; torch.orgqr(T, v) ; torch.ormqr(T, v, T) ; torch.ormqr(T, v, T.mT, left=False) ; torch.ormqr(T, v, T, transpose=True) ; torch.ormqr(Td, dv, Td.mT, left=False, transpose=True) ; torch.qr(T) ; torch.qr(T, False) ; torch.svd(T) ; torch.svd(T, some=False) ; torch.svd(T, compute_uv=False)
torch.matrix_exp(A) ; torch.linalg.eig(torch.zeros(2, 2)) ; torch.matrix_power(A, 3) ; torch.pinverse(T) ; torch.lu(A) ; torch.lu(A, get_infos=True) ; torch.linalg.inv(h[:, :3]) ; torch.sgn(c) ; torch.sgn(a) ; c.sgn() ; c.abs() ; torch.lu_solve(B, *torch.linalg.lu_factor(A)) ; torch.lu_unpack(*torch.linalg.lu_factor(T)) ; torch.lu_unpack(*torch.linalg.lu_factor(T), unpack_pivots=False)[1:] ; torch.triangular_solve(B, A) ; torch.triangular_solve(B, A, False) ; torch.triangular_solve(B, A, True, True) ; torch.triangular_solve(B, A, True, False, True) ; torch.solve(B, A) ; torch.lstsq(B, A) ; torch.symeig(A) ; torch.eig(A) ; torch.matrix_rank(A) ; A.det() ; A.inverse() ; T.svd() ; T.qr() ; A.lu() ; A.logdet() ; A.matrix_exp()
(A @ A.mT + torch.eye(4)).cholesky() ; A.slogdet() ; T.geqrf() ; T.orgqr(v) ; T.ormqr(v, T) ; T.pinverse() ; B.triangular_solve(A) ; A.matrix_power(2) ; v.vdot(w) ; B.lu_solve(*torch.linalg.lu_factor(A)) ; B.cholesky_solve(A.tril() + 3 * torch.eye(4)) ; (A.tril() + 3 * torch.eye(4)).cholesky_inverse() ; A.solve(B) ; A.eig() ; A.lstsq(B) ; A.symeig()
[q.abs() for q in torch.svd_lowrank(A @ A.mT, 4)[1:2]] ; [q.abs() for q in torch.pca_lowrank(T, 4)[1:2]] ; torch.lobpcg((big @ big.mT).double(), 2, niter=200)[0] ; torch.lobpcg(A, 2)
"""
CASES["networks"] = r"""
torch.conv1d(seq, k1, groups=2) ; torch.conv2d(img, k2, groups=2) ; torch.conv2d(img, k2, None, 2, 1, 1, 2) ; torch.conv3d(vol, k3) ; torch.conv_transpose1d(seq, r11) ; torch.conv_transpose2d(img, r22) ; torch.conv_transpose3d(vol, r33) ; torch.conv_tbc(t, t.permute(0, 2, 1)[:, :, :2], torch.ones(2)) ; torch.convolution(img, k2, None, (1, 1), (1, 1), (1, 1), False, (0, 0), 2) ; torch.constant_pad_nd(a, (1, 2), 3.0) ; torch.constant_pad_nd(a, (1, 2, 0, 1))
torch.max_pool1d(seq, 3) ; torch.max_pool2d(img, 2) ; torch.max_pool2d(img, 3, 2, 1) ; torch.max_pool3d(vol, 2) ; torch.max_pool1d_with_indices(seq, 3) ; torch.avg_pool1d(seq, 3) ; torch.avg_pool1d(seq, 3, 2, 1) ; torch.adaptive_avg_pool1d(seq, 5) ; torch.adaptive_max_pool1d(seq, 5) ; torch.batch_norm(img, torch.ones(4), torch.zeros(4), None, None, True, 0.1, 1e-5, False) ; torch.batch_norm(img, None, None, torch.zeros(4), torch.ones(4), False, 0.1, 1e-5, False) ; torch.instance_norm(img, None, None, None, None, True, 0.1, 1e-5, False)
torch.layer_norm(a, (4,)) ; torch.layer_norm(a, (4,), v, w) ; torch.group_norm(img, 2) ; torch.rms_norm(a, (4,)) ; torch.embedding(a, ix % 3) ; torch.embedding(a, ix % 3, 1) ; torch.embedding_renorm_(a.clone(), ix % 3, 1.0, 2.0) ; torch.embedding_bag(a, ix % 3, torch.tensor([0, 1]))[0] ; torch.embedding_bag(a, ix % 3, torch.tensor([0, 1]), False, 1)[0] ; torch.embedding_bag(a, ix % 3, torch.tensor([0, 1]), False, 2)[0]
torch.dropout(a, 0.5, False) ; torch.dropout_(a.clone(), 0.5, False) ; torch.alpha_dropout(a, 0.5, False) ; torch.alpha_dropout_(a.clone(), 0.5, False) ; torch.feature_dropout(img, 0.5, False) ; torch.feature_dropout_(a.clone(), 0.5, False) ; torch.feature_alpha_dropout(img, 0.5, False) ; torch.feature_alpha_dropout_(a.clone(), 0.5, False) ; torch.rrelu(a) ; torch.rrelu_(a.clone()) ; torch.celu(a) ; torch.celu_(a.clone(), 2.0) ; torch.selu(a) ; torch.selu_(a.clone()) ; torch.threshold(a, 0.1, 5.0) ; torch.threshold_(a.clone(), 0.1, 5.0) ; torch.hardshrink(a) ; torch.hardshrink(a, 0.2) ; torch.prelu(a, v) ; a.prelu(v) ; a.hardshrink(0.3)
torch.binary_cross_entropy_with_logits(a, lab) ; torch.binary_cross_entropy_with_logits(a, lab, None, v.abs(), 2) ; torch.hinge_embedding_loss(a[:, 0], pm) ; torch.margin_ranking_loss(a[:, 0], b[:, 0], pm, 0.1) ; torch.cosine_embedding_loss(a, b, pm, 0.1, 0) ; torch.triplet_margin_loss(a, b, p) ; torch.kl_div(a, p) ; torch.kl_div(a, p, 2) ; torch.kl_div(a, b, log_target=True) ; torch.poisson_nll_loss(a, p, True, False, 1e-8, 1) ; torch.ctc_loss(CTC, torch.tensor([[1, 2], [2, 1]]), torch.tensor([6, 6]), torch.tensor([2, 2])) ; torch.ctc_loss(CTC, torch.tensor([[1, 2], [2, 1]]), torch.tensor([6, 6]), torch.tensor([2, 2]), 0, 0)
torch.cosine_similarity(a, b) ; torch.cosine_similarity(a, b, 0) ; torch.pairwise_distance(a, b) ; torch.pdist(a) ; torch.bilinear(a, b, t.repeat(1, 2, 1)[:, :4], None) ; torch.pixel_shuffle(img, 2) ; torch.pixel_unshuffle(img, 2) ; torch.channel_shuffle(img, 2) ; torch.native_channel_shuffle(img, 2) ; torch.affine_grid_generator(t[:, :2, :3], (2, 1, 3, 3), False) ; torch.grid_sampler(img, GRID, 0, 0, False) ; torch.grid_sampler(img, GRID, 1, 1, True) ; torch.grid_sampler_2d(img, GRID, 0, 2, False) ; torch.grid_sampler_3d(vol, vol[..., :3, :3, :3].permute(0, 2, 3, 4, 1)[..., :3], 0, 0, False)
torch.lstm_cell(a, (H, H), WI[:8], WH[:8]) ; torch.lstm_cell(a, (H, H), WI[:8], WH[:8], BI[:8], BI[:8]) ; torch.gru_cell(a, H, WI[:6], WH[:6], BI[:6], BI[:6]) ; torch.rnn_tanh_cell(a, H, WI[:2], WH[:2]) ; torch.rnn_relu_cell(a, H, WI[:2], WH[:2], BI[:2], BI[:2]) ; torch.lstm(t, (H2, H2), [WI[:8], WH[:8], BI[:8], BI[:8]], True, 1, 0.0, False, False, False) ; torch.gru(t, H2, [WI[:6], WH[:6], BI[:6], BI[:6]], True, 1, 0.0, False, False, False) ; torch.rnn_tanh(t, H2, [WI[:2], WH[:2], BI[:2], BI[:2]], True, 1, 0.0, False, False, False) ; torch.rnn_relu(t, H2, [WI[:2], WH[:2]], False, 1, 0.0, False, False, False)
torch.gru(T, torch.tensor([3, 2, 1]), H2, [WI[:6], WH[:6], BI[:6], BI[:6]], True, 1, 0.0, False, False) ; torch.vmap(torch.dot)(a, b) ; torch.vmap(lambda x: x * 2, 1, 1)(a) ; torch.vmap(torch.mv, (None, 0))(A, a) ; torch.vmap(lambda x, y: (x + y, x), in_dims=(0, None))(a, v) ; torch.vmap(torch.dot)(a, T) ; torch.utils.checkpoint.checkpoint(torch.sin, a, use_reentrant=False) ; torch.utils.checkpoint.checkpoint_sequential([torch.sin, torch.cos], 1, a, use_reentrant=False)
"""
CASES["functions of functions"] = r"""
torch.autograd.functional.jacobian(lambda x: x.exp().sum(1), a) ; torch.autograd.functional.jacobian(lambda x, y: (x * y, x.sum()), (a, b)) ; torch.autograd.functional.jacobian(lambda x: (x * 2, x ** 2), v) ; torch.autograd.functional.hessian(lambda x: (x ** 3).sum(), v) ; torch.autograd.functional.hessian(lambda x, y: (x * y * y).sum(), (v, w)) ; torch.autograd.functional.hessian(lambda x: x, v)
torch.autograd.functional.vjp(lambda x: x.exp().sum(1), a, p[:, 0]) ; torch.autograd.functional.vjp(lambda x: x.sum(), a) ; torch.autograd.functional.vjp(lambda x: x * 2, a) ; torch.autograd.functional.jvp(lambda x: x.sin() * v, a, b) ; torch.autograd.functional.jvp(lambda x, y: x * y, (a, b), (b, a)) ; torch.autograd.functional.vhp(lambda x: (x ** 3).sum(), v, w) ; torch.autograd.functional.hvp(lambda x: (x ** 3 * w).sum(), v, w)
DOUBLE(torch)(a) ; DOUBLE(torch, True)(a) ; BOTH(torch)(a, v)[0] ; BOTH(torch)(a, v)[1] ; BOTH(torch)(a, v) ; torch.autograd.set_detect_anomaly(True) and torch.is_anomaly_enabled() ; torch.autograd.set_detect_anomaly(False) and torch.is_anomaly_enabled() ; torch.nn.utils.stateless.functional_call(torch.nn.Linear(4, 2), {"weight": a[:2], "bias": v[:2]}, (b,))
"""
CASES["settings and small things"] = r"""
torch.get_float32_matmul_precision() ; torch.set_float32_matmul_precision("high") ; torch.set_float32_matmul_precision("highest") ; torch.are_deterministic_algorithms_enabled() ; torch.is_deterministic_algorithms_warn_only_enabled() ; torch.get_deterministic_debug_mode() ; torch.set_deterministic_debug_mode("default") ; torch.set_deterministic_debug_mode("x") ; torch.use_deterministic_algorithms(False) ; torch.is_warn_always_enabled() ; torch.set_warn_always(False) ; torch.is_anomaly_enabled() ; torch.is_anomaly_check_nan_enabled() ; torch.set_anomaly_enabled(False) ; torch.is_inference_mode_enabled()
torch.set_flush_denormal(False) ; torch.get_default_device().type ; torch.set_default_device(None) ; torch.get_device(a) ; torch.is_vulkan_available() ; torch.compiled_with_cxx11_abi() ; torch.init_num_threads() ; torch.set_default_tensor_type("torch.FloatTensor") ; torch.set_default_tensor_type(torch.FloatTensor) ; torch.is_autocast_enabled() ; torch.is_autocast_enabled("cpu") ; torch.is_autocast_cpu_enabled() ; str(torch.get_autocast_dtype("cpu")) ; str(torch.get_autocast_cpu_dtype()) ; str(torch.get_autocast_gpu_dtype()) ; torch.is_autocast_cache_enabled() ; torch.set_autocast_cache_enabled(True) ; torch.clear_autocast_cache()
torch.set_autocast_enabled("cpu", False) ; torch.set_autocast_cpu_enabled(False) ; torch.set_autocast_dtype("cpu", torch.bfloat16) ; torch.set_autocast_cpu_dtype(torch.bfloat16) ; torch.set_autocast_gpu_dtype(torch.float16) ; AUTOCAST(torch) ; torch.amp.autocast("cpu", enabled=False)(torch.sin)(a) ; torch.autocast(3) ; torch.GradScaler("cpu", enabled=False).scale(a) ; torch.GradScaler("cpu").get_scale() ; torch.GradScaler("cpu", init_scale=4.0).scale(a) ; torch.GradScaler("cpu").state_dict() ; SCALED(torch)
torch.cond(True, lambda x: x + 1, lambda x: x - 1, (a,)) ; torch.while_loop(lambda x: x.sum() < 100, lambda x: (x * 2,), (p,)) ; torch.sym_not(True) ; torch.sym_max(1, 2) ; torch.sym_min(1, 2) ; torch.sym_sum([1, 2]) ; torch.sym_ite(True, 1, 2) ; torch.sym_int(3) ; torch.sym_float(3) ; torch.is_storage(a) ; torch.typename(a) ; torch.typename(3) ; torch.typename(torch.nn.Linear(1, 1)).rpartition(".")[2] ; torch.testing.assert_close(a, a + 1e-9) ; torch.testing.assert_close(a, b) ; torch.testing.assert_close(a, d) ; torch.testing.assert_close(1.0, 1.0 + 1e-9) ; torch.testing.assert_close([a, b], [a, b]) ; torch.testing.assert_close({"a": a}, {"a": b})
torch.FloatTensor([1, 2]) ; torch.FloatTensor(2, 3).shape ; torch.LongTensor([1, 2]) ; torch.IntTensor([1]) ; torch.ShortTensor([1]) ; torch.CharTensor([1]) ; torch.ByteTensor([1, 2]) ; torch.BoolTensor([True]) ; torch.DoubleTensor([1.5]) ; torch.HalfTensor([1.5]) ; torch.FloatTensor() ; torch.FloatTensor(d) ; isinstance(a, torch.FloatTensor) ; isinstance(d, torch.FloatTensor) ; isinstance(i, torch.LongTensor) ; torch.Tensor([1, 2]) ; torch.Tensor(2, 3).shape ; torch.Tensor() ; torch.Tensor(i)
a.type("torch.DoubleTensor") ; a.type(torch.LongTensor) ; a.type() ; a.type(torch.float64) ; a.type("x") ; a.new([1, 2]) ; a.new(2, 3).shape ; i.new([3]) ; a.is_cpu ; a.is_meta ; a.is_mps ; a.is_xpu ; a.is_ipu ; a.is_xla ; a.is_maia ; a.is_mtia ; a.is_mkldnn ; a.is_nested ; a.is_sparse_csr ; a.is_vulkan ; str(a.layout) ; a.name ; a.output_nr ; a.volatile ; str(a.grad_dtype) ; a.retains_grad ; a.is_shared() ; a.is_pinned() ; a.share_memory_() is a ; a.is_set_to(a) ; a.is_set_to(b) ; a.is_coalesced() ; a.cuda() ; a.reinforce(1) ; a.data_ptr() == a.data_ptr() ; a[1].data_ptr() - a.data_ptr() ; a.const_data_ptr() == a.data_ptr() ; torch.cpu.is_available() ; torch.random.initial_seed() >= 0
a.as_subclass(torch.Tensor) ; a.module_load(b) ; a.new_empty_strided((2, 2), (1, 2)).stride() ; list(reversed(a)) ; torch.nn.utils.skip_init(torch.nn.Linear, 3, 2).weight.shape ; a.dequantize() ; torch.has_lapack ; torch.has_mkl ; torch.has_openmp ; torch.has_spectral ; torch.version.cuda
"""
CHANGES = r"""
y = a.clone(); y.hypot_(b) | y = a.clone(); y.copysign_(b) | y = a.clone(); y.nextafter_(b) | y = p.clone(); y.xlogy_(p) | y = p.clone(); y.logit_() | y = a.clone(); y.sinc_() | y = a.clone(); y.frac_() | y = a.clone(); y.deg2rad_() | y = a.clone(); y.rad2deg_() | y = p.clone(); y.erfinv_() | y = g.clone(); y.lgamma_() | y = g.clone(); y.digamma_() | y = g.clone(); y.polygamma_(1) | y = (g + 2).clone(); y.mvlgamma_(2)
y = g.clone(); y.igamma_(g) | y = g.clone(); y.igammac_(g) | y = a.clone(); y.i0_() | y = i.clone(); y.gcd_(j) | y = i.clone(); y.lcm_(j) | y = a.clone(); y.heaviside_(b) | y = a.clone(); y.ldexp_(deg) | y = d.clone(); y.float_power_(2) | y = a.clone(); y.renorm_(2, 0, 1.0) | y = a.clone(); y.addr_(p[:, 0], v) | y = v.clone(); y.addmv_(A, w) | y = torch.ones(3, 3); y.addbmm_(t, t.mT) | y = c.clone(); y.conj_physical_()
y = p.clone(); y.arccos_() | y = (p + 1).clone(); y.arccosh_() | y = p.clone(); y.arcsin_() | y = p.clone(); y.arcsinh_() | y = p.clone(); y.arctan_() | y = p.clone(); y.arctan2_(b) | y = p.clone(); y.arctanh_() | y = i.clone(); y.bitwise_left_shift_(1) | y = i.clone(); y.bitwise_right_shift_(1) | y = a.clone(); y.greater_(b) | y = a.clone(); y.greater_equal_(b) | y = a.clone(); y.less_(b) | y = a.clone(); y.less_equal_(b) | y = a.clone(); y.not_equal_(b)
y = a.clone(); y.put_(ix, v) | y = a.clone(); y.put_(ix, v, True) | y = a.clone(); y.index_reduce_(0, torch.tensor([0, 2, 0]), b, "amax") | y = a.clone(); y.scatter_reduce_(0, deg % 3, b, "prod") | y = a.clone(); y.fill_diagonal_(5.0) | y = T.clone(); y.fill_diagonal_(5.0, wrap=True) | y = v.clone(); y.fill_diagonal_(1) | y = a.clone(); y.resize_(2, 2) | y = a.clone(); y.resize_as_(b) | y = a.clone(); y.swapdims_(0, 1) | y = a.clone(); y.as_strided_((2, 2), (1, 2)) | y = a.clone(); y.set_(b)
y = a.clone(); y.apply_(lambda x: x * 2 + 1) | y = a.clone(); y.map_(b, lambda p, q: p + 2 * q) | y = a.clone(); y.map2_(b, p, lambda p, q, r: p + q * r)
y = a.clone(); torch.abs_(y) | y = p.clone(); torch.acos_(y) | y = (p + 1).clone(); torch.acosh_(y) | y = v.clone(); torch.addmv_(y, A, w) | y = p.clone(); torch.arccos_(y) | y = (p + 1).clone(); torch.arccosh_(y) | y = p.clone(); torch.arcsin_(y) | y = p.clone(); torch.arcsinh_(y) | y = p.clone(); torch.arctan_(y) | y = p.clone(); torch.arctanh_(y) | y = p.clone(); torch.asin_(y) | y = p.clone(); torch.asinh_(y) | y = p.clone(); torch.atan_(y) | y = p.clone(); torch.atanh_(y) | y = a.clone(); torch.ceil_(y)
y = a.clone(); torch.clamp_(y, 0, 1) | y = a.clone(); torch.clamp_max_(y, 0) | y = a.clone(); torch.clamp_min_(y, 0) | y = a.clone(); torch.clip_(y, 0, 1) | y = c.clone(); torch.conj_physical_(y) | y = a.clone(); torch.cos_(y) | y = a.clone(); torch.cosh_(y) | y = a.clone(); torch.deg2rad_(y) | y = a.clone(); torch.detach_(y) | y = a.clone(); torch.erf_(y) | y = a.clone(); torch.erfc_(y) | y = a.clone(); torch.exp2_(y) | y = a.clone(); torch.exp_(y) | y = a.clone(); torch.expm1_(y) | y = a.clone(); torch.fill_(y, 2) | y = a.clone(); torch.fix_(y) | y = a.clone(); torch.floor_(y)
y = a.clone(); torch.frac_(y) | y = i.clone(); torch.gcd_(y, j) | y = a.clone(); torch.i0_(y) | y = a.clone(); torch.index_put_(y, (ix % 3,), v) | y = i.clone(); torch.lcm_(y, j) | y = a.clone(); torch.ldexp_(y, deg) | y = p.clone(); torch.log10_(y) | y = p.clone(); torch.log1p_(y) | y = p.clone(); torch.log2_(y) | y = p.clone(); torch.log_(y) | y = p.clone(); torch.logit_(y) | y = holes.clone(); torch.nan_to_num_(y) | y = a.clone(); torch.neg_(y) | y = a.clone(); torch.negative_(y) | y = a.clone(); torch.rad2deg_(y) | y = a.clone(); torch.reciprocal_(y)
y = a.clone(); torch.relu_(y) | y = a.clone(); torch.round_(y) | y = p.clone(); torch.rsqrt_(y) | y = a.clone(); torch.sigmoid_(y) | y = a.clone(); torch.sin_(y) | y = a.clone(); torch.sinc_(y) | y = a.clone(); torch.sinh_(y) | y = p.clone(); torch.sqrt_(y) | y = a.clone(); torch.square_(y) | y = a.clone(); torch.tan_(y) | y = a.clone(); torch.tanh_(y) | y = a.clone(); torch.trunc_(y) | y = p.clone(); torch.xlogy_(y, p) | y = a.clone(); torch.zero_(y) | y = a.clone(); torch.as_strided_(y, (2, 2), (1, 2)) | y = a.clone(); torch.resize_as_(y, b)
y = a.clone(); z = y.as_strided((2, 2), (4, 1)); z.zero_() | y = c.clone(); torch.view_as_real(y)[0] = 1.0 | y = t.clone(); torch.view_as_complex(y.view(3, 4, 2))[0] = 1j | y = c.clone(); y.imag[0] = 3.0
y = a * 1; y.hypot_(b); l = (y * y).sum() | y = p * 1; y.logit_(); l = y.sum() | y = a * 1; y.frac_(); l = (y * b).sum() | y = a * 1; y.index_reduce_(0, torch.tensor([0, 2, 0]), b, "prod"); l = (y * y).sum() | y = a * 1; y.renorm_(2, 0, 1.0); l = (y * b).sum() | y = a * 1; y.addr_(p[:, 0], v); l = (y * y).sum() | y = a * 1; y.fill_diagonal_(0.0); l = (y * y).sum() | y = a * 1; y.put_(ix, v); l = (y * b).sum()
"""
MODULES = {
    "weight_norm": lambda t: _trained(t, t.nn.utils.weight_norm(_linear(t))), "weight_norm dim=1": lambda t: _trained(t, t.nn.utils.weight_norm(_linear(t), dim=1)),
    "remove_weight_norm": lambda t: _trained(t, t.nn.utils.remove_weight_norm(t.nn.utils.weight_norm(_linear(t)))), "remove_weight_norm again": lambda t: t.nn.utils.remove_weight_norm(_linear(t)),
    "spectral_norm": lambda t: _trained(t, t.nn.utils.spectral_norm(_linear(t))), "remove_spectral_norm": lambda t: _trained(t, t.nn.utils.remove_spectral_norm(t.nn.utils.spectral_norm(_linear(t)))),
    "parametrizations.weight_norm": lambda t: _trained(t, t.nn.utils.parametrizations.weight_norm(_linear(t))),
    "parametrizations.spectral_norm": lambda t: _trained(t, t.nn.utils.parametrizations.spectral_norm(_linear(t))),
    "parametrizations.orthogonal": lambda t: _trained(t, t.nn.utils.parametrizations.orthogonal(_linear(t, 4, 4))),
    "parametrizations.orthogonal cayley": lambda t: _trained(t, t.nn.utils.parametrizations.orthogonal(_linear(t, 4, 4), orthogonal_map="cayley")),
    "parametrizations.orthogonal householder": lambda t: _trained(t, t.nn.utils.parametrizations.orthogonal(_linear(t, 4, 3))),
    "register_parametrization": lambda t: _trained(t, _symmetric(t)), "is_parametrized": lambda t: (t.nn.utils.parametrize.is_parametrized(_symmetric(t)), t.nn.utils.parametrize.is_parametrized(_linear(t))),
    "remove_parametrizations": lambda t: _trained(t, t.nn.utils.parametrize.remove_parametrizations(_symmetric(t), "weight")),
    "remove_parametrizations leave": lambda t: _trained(t, t.nn.utils.parametrize.remove_parametrizations(_symmetric(t), "weight", leave_parametrized=False)),
    "type_before_parametrizations": lambda t: t.nn.utils.parametrize.type_before_parametrizations(_symmetric(t)).__name__, "type": lambda t: type(_symmetric(t)).__name__,
    "cached": lambda t: _in_cache(t), "ParametrizationList": lambda t: type(_symmetric(t).parametrizations.weight).__name__,
    "transfer_parametrizations_and_params": lambda t: _trained(t, t.nn.utils.parametrize.transfer_parametrizations_and_params(_symmetric(t), _linear(t, 4, 4))),
    "state_dict": lambda t: sorted(t.nn.utils.parametrizations.weight_norm(_linear(t)).state_dict()), "state_dict old": lambda t: sorted(t.nn.utils.weight_norm(_linear(t)).state_dict()),
    "fuse_conv_bn_eval": lambda t: _fused(t), "fuse_linear_bn_eval": lambda t: _fused(t, True), "convert_conv2d_weight_memory_format": lambda t: _trained(t, t.nn.utils.convert_conv2d_weight_memory_format(_linear(t), t.channels_last)),
    "fuse_conv_bn_weights": lambda t: t.nn.utils.fuse_conv_bn_weights(t.ones(2, 3, 1, 1), None, t.ones(2), t.ones(2), 1e-5, None, None),
    "fuse_linear_bn_weights": lambda t: t.nn.utils.fuse_linear_bn_weights(t.ones(2, 3), None, t.ones(2), t.ones(2), 1e-5, t.ones(2), t.ones(2)),
}
RANDOM = r"""
torch.poisson(torch.tensor([0.5, 3.0, 20.0, 100.0]).repeat(5)) ; torch.binomial(torch.tensor([10., 100., 1000.]).repeat(4), torch.tensor([0.3, 0.6, 0.5]).repeat(4)) ; torch.dropout(torch.ones(20), 0.5, True) ; torch.feature_dropout(torch.ones(4, 6, 2), 0.5, True) ; torch.alpha_dropout(torch.ones(20), 0.5, True) ; torch.rrelu(-torch.ones(9), training=True) ; torch.native_channel_shuffle(torch.arange(8.).reshape(1, 8, 1), 2) ; FORKED(torch) ; torch.nn.utils.skip_init(torch.nn.Linear, 2, 2).bias.shape
"""
LEFT_OUT = {
    "quantization": r"q(u?int.*|scheme|_.*)|.*quantiz.*|choose_qparams.*|(fake|fused).*quant.*|fused_moving.*|int_repr|per_(channel|tensor).*|ao|QU?Int.*",
    "TorchScript, graphs and tracing": r".*Type|.*Script.*|Argument.*|AVG|SUM|Aggregation.*|Alias.*|Await.*|Benchmark.*|Block|CallStack|Capsule|Code|Compil.*|CompleteArg.*|Concrete.*|DeepCopy.*|DisableTorch.*|"
                                       r"Dispatch.*|ExcludeDispatch.*|Execution.*|FatalError|FileCheck|FunctionSchema|Future|Gradient|Graph.*|IODescriptor|JITException|Locking.*|LoggerBase|Noop.*|Node|OperatorInfo|"
                                       r"PRIVATE_OPS|PyTorchFile.*|StaticModule|Sym(Bool|Float|Int)|Tag|Throughput.*|Tracing.*|Type|Use|Value|ErrorReport|import_ir.*|merge_type.*|parse_.*|unify_.*|fork|wait|jit|fx|"
                                       r"export|ops|library|package|classes|sym_constrain.*|sym_fresh_size|compiler|profiler.*|overrides|onnx",
    "storages": r".*[Ss]torage.*|set_module|record_stream|DeserializationStorageContext",
    "sparse, nested and masked layouts": r".*sparse.*|(ccol|col|crow|row)_indices.*|indices(_copy)?|values(_copy)?|coalesce|dense_dim|.*smm|.*saddmm|sspaddmm|hspmm|spmm|jagged|nested|to_padded_tensor|masked|layout",
    "other machines' libraries and devices": r".*(cudnn|mkldnn|miopen|fbgemm|xpu|ipu|xla|mtia|accelerator|cuda).*|Stream|Event|AcceleratorError|OutOfMemoryError|get_device_module|thread_safe_generator|USE_.*|windows",
    "for training on several machines": r"batch_norm_.*|distributed|futures|multiprocessing|prepare_multiprocessing.*|monitor",
    "dtypes this does not have": r"u?int[1-7]|bits?.*|float[48]_.*|bcomplex32|BFloat16.*|chalf|hash_tensor|scaled_(addmm_?|mm|grouped_mm)|ScalingType|SwizzleType",
    "what autograd calls inside PyTorch": r"native_(batch|layer|group)_norm|native_dropout|slice_inverse|autocast_(in|de)crement_nesting|native_norm",
    "packages of their own": r"BufferDict|index|distributions|func|hub|quasirandom|serialization|foreach|cpp|from_dlpack|to_dlpack",
    "not torch's: modules and names it happens to import": r"builtins|ctypes|functools|glob|importlib|inspect|math|os|platform|sys|textwrap|threading|torch|torch_version|types|typing|typing_extensions|warnings|"
                                                            r"classproperty|TYPE_CHECKING|get_file_path|common_notes|.*common_args|multi_dim_common|np|dataclasses|grad|Callable|DType|Optional|BroadcastingList.|assert_int_or_pair|boolean_dispatch|"
                                                            r"handle_torch_function|has_torch_function.*|.*_notes|Tensor|Enum|Module|auto",
    "memory formats, of which there is one here": r"memory_format|legacy_contiguous_format|channels_last_3d",
}
ON_PURPOSE = {
    "torch.as_strided_scatter(a, b[:2, :2], (2, 2), (4, 1))": "PyTorch gives the gradient to the numbers that were written over, and none to the others; here it is the other way round",
}
totals = {}
shown = 0


# ---- what the cases use --------------------------------------------------------------------------------------------

def _copy_of(t, value):
    return t.tensor(value.tolist(), dtype=getattr(t, str(value.dtype)[6:])).reshape(tuple(value.shape))


WEIGHTS = {n: real.randn(*s) for n, s in dict(w43=(4, 3), w44=(4, 4), w34=(3, 4), x=(5, 3), x4=(5, 4)).items()}


def _linear(t, inputs=3, outputs=4):
    made = t.nn.Linear(inputs, outputs)
    with t.no_grad():
        made.weight.copy_(_copy_of(t, WEIGHTS[f"w{outputs}{inputs}"]))
        made.bias.fill_(0.5)
    return made


def _symmetric(t):
    class Symmetric(t.nn.Module):
        def forward(self, X):
            return X.triu() + X.triu(1).transpose(-1, -2)

        def right_inverse(self, A):
            return A.triu()
    made = _linear(t, 4, 4)
    t.nn.utils.parametrize.register_parametrization(made, "weight", Symmetric())
    return made


def _trained(t, module):
    """What a module gives, its weight, and its gradients."""
    x = _copy_of(t, WEIGHTS["x4" if module.in_features == 4 else "x"])
    out = module(x)
    (out * out).sum().backward()
    return [out, module.weight] + [p.grad for p in module.parameters() if p.grad is not None]


def _in_cache(t):
    module = _symmetric(t)
    with t.nn.utils.parametrize.cached():
        return module.weight is module.weight, module(t.ones(2, 4))


def _fused(t, linear=False):
    first = _linear(t) if linear else t.nn.Conv2d(2, 3, 1)
    if not linear:
        with t.no_grad():
            first.weight.copy_(_copy_of(t, BASE["a"][:, :2].reshape(3, 2, 1, 1)))
            first.bias.fill_(0.25)
    norm = t.nn.BatchNorm1d(4) if linear else t.nn.BatchNorm2d(3)
    norm.running_mean.fill_(0.3)
    norm.running_var.fill_(2.0)
    made = (t.nn.utils.fuse_linear_bn_eval if linear else t.nn.utils.fuse_conv_bn_eval)(first.eval(), norm.eval())
    return made.weight, made.bias


def _autocast(t):
    with t.autocast("cpu", enabled=False):
        was = t.is_autocast_enabled("cpu")
    with t.autocast("cpu", dtype=t.float16):
        return was, t.is_autocast_enabled("cpu"), str(t.get_autocast_dtype("cpu"))


def _scaled(t):
    module, scaler = _linear(t), t.GradScaler("cpu", init_scale=8.0, growth_interval=1)
    optimizer = t.optim.SGD(module.parameters(), lr=0.1)
    scaler.scale(module(_copy_of(t, WEIGHTS["x"])).sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    return module.weight, scaler.get_scale()


def _doubling(t, apart=False):
    """A function of our own with a gradient that is not its own."""
    class Doubling(t.autograd.Function):
        if apart:
            @staticmethod
            def forward(x):
                return x * 2

            @staticmethod
            def setup_context(ctx, inputs, output):
                ctx.save_for_backward(inputs[0])
        else:
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2

        @staticmethod
        def backward(ctx, g):
            x, = ctx.saved_tensors
            return g * x * 5
    return Doubling.apply


def _two_results(t):
    class Two(t.autograd.Function):
        @staticmethod
        def forward(ctx, x, y):
            ctx.save_for_backward(x, y)
            return x * y, x + y

        @staticmethod
        def backward(ctx, g, h):
            x, y = ctx.saved_tensors
            return g * y + h, (g * x + h).sum(0)
    return Two.apply


def _forked(t):
    t.manual_seed(3)
    with t.random.fork_rng():
        t.rand(5)
    return t.rand(3)


FILE = os.path.join(os.environ.get("TMPDIR", "/tmp"), "party-more.bin")
with open(FILE, "wb") as file:
    file.write(bytes(range(32)))
MORE = {"r11": r(4, 3, 3), "r22": r(4, 3, 3, 3), "r33": r(4, 3, 2, 2, 2), "CTC": r(6, 2, 3).log_softmax(2), "GRID": r(2, 4, 4, 2).tanh(), "H": r(3, 2), "H2": r(1, 3, 2), "WI": r(8, 4), "WH": r(8, 2),
        "BI": r(8)}
BASE.update(MORE)
FLOATS += list(MORE)


# ---- comparing -----------------------------------------------------------------------------------------------------------

def flat(x):
    """What a value is, as a list of (kind, dtype, shape, bytes or value)."""
    if isinstance(x, real.Tensor):
        d = x.detach().resolve_conj().resolve_neg().contiguous()
        if d._is_zerotensor():
            d = real.zeros(tuple(d.shape), dtype=d.dtype)
        return [("tensor", str(d.dtype), tuple(d.shape), ctypes.string_at(d.data_ptr(), d.nbytes) if d.numel() else b"")]
    if isinstance(x, mine.Tensor):
        return [("tensor", str(x.dtype), tuple(x.shape), x._a.tobytes())]
    if isinstance(x, (tuple, list)):
        name = type(x).__name__
        return [("seq", name if name in ("tuple", "list", "Size") else "named " + " ".join(getattr(x, "_fields", ())), len(x), None)] + [p for v in x for p in flat(v)]
    if isinstance(x, dict):
        return [("value", "dict", None, sorted(x))] + [p for k in sorted(x) for p in flat(x[k])]
    if isinstance(x, (real.dtype, mine.dtype)):
        return [("dtype", str(x), None, None)]
    if isinstance(x, (int, float, str, bool, type(None))):
        return [("value", type(x).__name__, None, x)]
    return [("thing", type(x).__name__, None, None)]


def verdict(x, y, near=0.0, loose=1.0, zeros=False):
    """'same', 'close' (within `loose` times a few units of the last place), or what is different."""
    x, y = flat(x), flat(y)
    if len(x) != len(y):
        return f"PyTorch gave {len(x)} parts, party {len(y)}"
    close = False
    for p, q in zip(x, y):
        if p[0] == "seq" and p[1].startswith("named") and q[0] == "seq":
            p = ("seq", p[1] if p[1] != "named " else q[1], *p[2:])
        if p[:3] != q[:3]:
            return f"PyTorch {p[:3]}, party {q[:3]}"
        if p[3] == q[3] or p[0] == "value" and p[3] != p[3] and q[3] != q[3]:
            continue
        if p[0] != "tensor":
            return f"\n  PyTorch {p[3]!r}\n  party   {q[3]!r}"
        d = getattr(real, p[1][6:])
        u, v = (real.frombuffer(bytearray(z[3]), dtype=d) for z in (p, q))
        if real.equal(real.nan_to_num(u), real.nan_to_num(v)) and real.equal(u.isnan(), v.isnan()):
            if u.is_complex() or bool((real.signbit(u) == real.signbit(v))[~u.isnan()].all()):
                continue            # the same numbers; only what is not a number is written differently
            if zeros:
                close = True
                continue
            return "the sign of a zero differs"
        if d.is_floating_point or d.is_complex:
            eps = real.finfo(d).eps
            size = u.abs()[u.abs().isfinite()]
            if real.allclose(u, v, rtol=32 * eps * loose, atol=max(float(8 * eps * loose * (size.max() if size.numel() else 1)), near), equal_nan=True):
                close = True
                continue
        at = int(real.nonzero(~((u == v) | (u.isnan() & v.isnan())))[0])
        return f"at {at}: PyTorch {u[at].item()!r}, party {v[at].item()!r}"
    return "close" if close else "same"


def note(group, what, said):
    global shown
    if group.endswith("gradients") and what in ON_PURPOSE:
        print(f"on purpose: {what}: {ON_PURPOSE[what]}")
        return
    tally = totals.setdefault(group, {"same": 0, "close": 0, "different": 0})
    tally[said if said in tally else "different"] += 1
    if said not in ("same", "close"):
        if shown < (1000 if VERBOSE else 60):
            shown += 1
            print(f"DIFFERENT [{group}] {what}: {str(said)[:400]}")
    elif said == "close" and VERBOSE:
        print(f"close [{group}] {what}")


def setting(torch, grads=False):
    env = {"torch": torch, "FILE": FILE, "AUTOCAST": _autocast, "SCALED": _scaled, "FORKED": _forked, "DOUBLE": _doubling, "BOTH": _two_results}
    for name, value in BASE.items():
        t = _copy_of(torch, value)
        if grads and name in FLOATS:
            t.requires_grad_()
        env[name] = t
    return env


def attempt(fn):
    try:
        return fn()
    except Exception as e:
        return e


def both(group, what, x, y, **how):
    if y is None and isinstance(x, list) and not any(bool((t != 0).any()) for t in x):
        y = [mine.zeros(tuple(t.shape), dtype=getattr(mine, str(t.dtype)[6:])) for t in x]      # no gradient, where PyTorch makes one of zeros
    if isinstance(x, Exception) or isinstance(y, Exception):
        ok = isinstance(x, Exception) and isinstance(y, Exception) and {type(x).__name__, type(y).__name__} in ({type(x).__name__}, {"_LinAlgError", "LinAlgError"})
        tell = lambda e: f"{type(e).__name__}: {e}" if isinstance(e, Exception) else "answered"
        note(group, what, "same" if ok else f"PyTorch {tell(x)[:150]} | party {tell(y)[:250]}")
    else:
        note(group, what, verdict(x, y, **how))


def floats_of(x, torch):
    if isinstance(x, torch.Tensor):
        return [x] if x.requires_grad else []
    return [t for v in x for t in floats_of(v, torch)] if isinstance(x, (tuple, list)) else []


def _measured(o, torch):
    """One number from a result: what has a sign or a turn that is LAPACK's to choose only by its size."""
    weight = torch.linspace(0.3, 1.7, o.numel(), dtype=torch.float64).reshape(tuple(o.shape))
    if o.is_complex():
        o = torch.view_as_real(o)
        return (o[..., 0] * weight).sum().to(torch.float64) + (o[..., 1] * (2 - weight)).sum().to(torch.float64)
    return (o * weight.to(o.dtype)).sum().to(torch.float64)


def gradients(torch, case, twice):
    env = setting(torch, True)
    outs = floats_of(eval(case, env), torch)
    if not outs:
        return None
    if re.search(r"\b(eig|svd|eigh)\(", case) and any(o.is_complex() for o in outs):
        outs = [o.abs() for o in outs]          # vectors are given up to a turn, and only what does not depend on it has a gradient
    total = sum(_measured(o, torch) for o in outs)
    names = [n for n in FLOATS if re.search(rf"\b{n}\b", case)]
    if not names:
        return None
    grads = torch.autograd.grad(total, [env[n] for n in names], allow_unused=True, create_graph=twice)
    if twice:
        if any(env[n].is_complex() for n in names):
            return None
        again = sum((g.double() ** 2).sum() for g in grads if g is not None and g.requires_grad)
        if not isinstance(again, torch.Tensor):
            return None
        grads = torch.autograd.grad(again, [env[n] for n in names], allow_unused=True)
    return [torch.zeros(1) if g is None else g for g in grads]


def cases(text):
    return [c.strip() for line in text.strip().splitlines() for c in re.split(r" ;(?: |$)", line) if c.strip() and (not ONLY or any(w in c for w in ONLY))]


for group, text in CASES.items():
    for case in cases(text):
        both(group, case, attempt(lambda: eval(case, setting(real))), attempt(lambda: eval(case, setting(mine))))
        if group == "settings and small things":
            continue
        loose = 5.0 if group == "linalg" else 2.0
        x = attempt(lambda: gradients(real, case, False))
        if x is None or isinstance(x, Exception):
            continue
        both(group + ", gradients", case, x, attempt(lambda: gradients(mine, case, False)), loose=loose, near=1e-6, zeros=True)
        x = attempt(lambda: gradients(real, case, True))
        if x is not None and not isinstance(x, Exception):
            both(group + ", second derivatives", case, x, attempt(lambda: gradients(mine, case, True)), near=1e-5, loose=loose * 5, zeros=True)
for case in [c.strip() for line in CHANGES.strip().splitlines() for c in line.split(" | ") if not ONLY or any(w in c for w in ONLY)]:
    graph = "l =" in case
    got = []
    for torch in (real, mine):
        env = setting(torch, graph)

        def run():
            exec(case, env)
            if not graph:
                return [env["y"], env["a"]]
            env["l"].backward()
            return [env["y"]] + [env[n].grad for n in ("a", "b", "v", "p") if env[n].grad is not None]
        got.append(attempt(run))
    both("changes in place", case, *got)
for name, fn in MODULES.items():
    if not ONLY or any(w in name for w in ONLY):
        both("re-parametrised modules", name, *[attempt(lambda: (torch.manual_seed(7), fn(torch))[1]) for torch in (real, mine)])
for case in cases(RANDOM):
    both("random numbers", case, *[attempt(lambda: (torch.manual_seed(5), eval(case, setting(torch)))[1]) for torch in (real, mine)])
for group, tally in totals.items():
    print(f"{group:<52} identical {tally['same']:4d}   to rounding {tally['close']:4d}   different {tally['different']:4d}")
print(f"{sum(sum(t.values()) for t in totals.values())} cases: " + ", ".join(f"{sum(t[k] for t in totals.values())} {w}" for k, w in (("same", "identical"), ("close", "to rounding"), ("different", "different"))))
if ONLY:
    sys.exit()


# ---- what there is ------------------------------------------------------------------------------------------------------------

def at(thing, path):
    for part in path.split("."):
        thing = getattr(thing, part, None) if part else thing
    return thing


checked = " ".join(list(CASES.values()) + [CHANGES, RANDOM]) + " ".join(MODULES)
failed = 0
print()
for path in ("", "Tensor", "linalg", "special", "fft", "nn.functional", "nn.utils"):
    names = [n for n in dir(at(real, path)) if not n.startswith("_")]
    here = [n for n in names if hasattr(at(mine, path), n)]
    missing = {n: next((why for why, which in LEFT_OUT.items() if re.fullmatch(which, n)), None) for n in names if n not in here}
    print(f"torch{'.' if path else ''}{path}: {len(here)} of {len(names)} names; left out: " + ", ".join(f"{list(missing.values()).count(why)} {why}" for why in LEFT_OUT if why in missing.values()))
    for n, why in missing.items():
        if why is None:
            failed += 1
            print(f"MISSING without a reason: {path}.{n}")
new = [n for n in _more.__all__] + list(mine.linalg.__all__) + list(mine.special.__all__) + list(mine.fft.__all__) + _more._METHODS + [n + "_" for n in _more._IN_PLACE] + _more._TOP_IN_PLACE
for n in dict.fromkeys(new):
    if not re.search(rf"\b{re.escape(n)}\b", checked):
        failed += 1
        print(f"UNCHECKED: {n}")
sys.exit(1 if failed or any(t["different"] for t in totals.values()) else 0)
