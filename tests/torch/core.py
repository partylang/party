#!/usr/bin/env python3
"""party.torch's tensor against PyTorch's: each line below is worked out by both on the same
numbers and must give the same dtype, shape and bytes, the same gradients for what wants
them, the same printed text, or raise the same kind of error. Run it with a Python that
has PyTorch:

    path/to/python tests/torch/core.py [-v]

Identical means the same bytes. "To rounding" means within a few units of the last place:
the functions and long sums PyTorch works out its own way.
"""
import ctypes
import os
import re
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import torch as real
import party.torch as mine

warnings.simplefilter("ignore")
VERBOSE = "-v" in sys.argv
for torch in (real, mine):
    torch.set_num_threads(1)       # how a long sum is split among threads shows in its last bit
real.manual_seed(5)
BASE = {
    "a": real.randn(3, 4), "b": real.randn(3, 4), "v": real.randn(4), "w": real.randn(4), "m": real.randn(4, 5), "n": real.randn(4, 4), "t": real.randn(2, 3, 4),
    "u": real.randn(2, 4, 3), "p": real.rand(3, 4) * 0.8 + 0.1, "s": real.tensor(1.75), "q": real.randn(2, 1, 4, 5), "big": real.randn(40, 130),
    "d": real.randn(3, 4, dtype=real.float64), "dv": real.randn(4, dtype=real.float64), "ds": real.tensor(0.3, dtype=real.float64), "h": real.randn(3, 4).half(),
    "i": real.randint(-9, 9, (3, 4)), "j": real.randint(1, 5, (3, 4)), "i32": real.randint(-9, 9, (3, 4), dtype=real.int32), "u8": real.randint(0, 255, (3, 4), dtype=real.uint8),
    "i8": real.randint(-128, 127, (3, 4), dtype=real.int8), "k": real.randint(0, 2, (3, 4)) > 0, "ix": real.tensor([2, 0, 1, 2]), "ties": real.tensor([[1., 3., 3.], [2., 2., 2.], [0., -1., 5.]]),
    "x": real.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-30, 3.0]), "c": real.randn(3, 2, dtype=real.complex64), "e0": real.zeros(0, 3), "z": real.tensor([[2., 0., 3.], [1., 4., 5.]]),
}
FLOATS = [k for k, v in BASE.items() if v.is_floating_point()]
VALUES = r"""
a + b ; a - b ; a * b ; a / b ; a + v ; a * t ; t - v ; s * a ; a + 1 ; 1 - a ; a * 0.1 ; a / 3 ; 2 / a ; 2.5 * a ; -a ; abs(a) ; a ** 2 ; a ** 3 ; p ** 0.5 ; p ** -1 ; p ** 2.5 ; 2 ** a ; p ** b ; a ** 0 ; a + d ; a + ds ; d + s ; h + a ; h * 2
a // b ; a % b ; a // 0.7 ; a % 0.7 ; torch.fmod(a, b) ; torch.remainder(a, 0.3) ; torch.div(a, b, rounding_mode="trunc") ; torch.div(a, b, rounding_mode="floor") ; torch.div(i, j, rounding_mode="trunc") ; torch.div(i, j, rounding_mode="floor")
torch.add(a, b, alpha=0.5) ; torch.sub(a, b, alpha=2) ; torch.true_divide(i, j) ; torch.rsub(a, 2.0) ; torch.lerp(a, b, 0.3) ; torch.lerp(a, b, 0.7) ; torch.addcmul(a, b, p, value=0.5) ; torch.addcdiv(a, b, p, value=0.5) ; torch.addcmul(a, b, p)
i + j ; i - j ; i * j ; i / j ; i // j ; i % j ; i ** 2 ; i + 1.5 ; i * 2 ; i + u8 ; u8 + i8 ; u8 * 2 ; u8 + 300 ; i8 * 3 ; i32 + i ; i32 * 2.0 ; i & j ; i | j ; i ^ j ; ~i ; k & ~k ; k | k ; ~k ; k + k ; k + 1 ; k * a ; i + s ; i + ds ; u8 + i32 ; -i ; abs(i) ; i << 1 ; j >> 1
a == b ; a != a ; a < b ; a <= 0 ; a > 0.5 ; i >= j ; i == i32 ; a > d ; k == True ; torch.eq(a, a) ; x == x ; x < 1 ; torch.logical_and(i, j) ; torch.logical_or(k, i) ; torch.logical_xor(k, i) ; torch.logical_not(i)
torch.sqrt(p) ; torch.rsqrt(p) ; torch.exp(a) ; torch.expm1(a) ; torch.log(p) ; torch.log1p(p) ; torch.log2(p) ; torch.log10(p) ; torch.sin(a) ; torch.cos(a) ; torch.tan(a) ; torch.asin(p) ; torch.acos(p) ; torch.atan(a) ; torch.atan2(a, b)
torch.sinh(a) ; torch.cosh(a) ; torch.tanh(a) ; torch.asinh(a) ; torch.acosh(p + 1) ; torch.atanh(p) ; torch.sigmoid(a) ; torch.erf(a) ; torch.erfc(a) ; torch.exp2(a) ; torch.reciprocal(a) ; torch.square(a) ; torch.sign(a) ; torch.sgn(a) ; torch.floor(a) ; torch.ceil(a) ; torch.trunc(a) ; torch.round(a * 3)
torch.sqrt(i + 10) ; torch.exp(i) ; torch.sin(k) ; torch.sqrt(x) ; torch.exp(x) ; torch.log(x) ; torch.abs(x) ; torch.sign(x) ; torch.isnan(x) ; torch.isinf(x) ; torch.isfinite(x) ; torch.nan_to_num(x) ; torch.floor(i) ; torch.round(d, decimals=2) ; torch.signbit(x) ; x.sigmoid() ; x.tanh() ; 1 / x ; x * 0
torch.clamp(a, -0.5, 0.5) ; torch.clamp(a, min=0) ; torch.clamp(a, max=0.2) ; torch.clamp(i, -2, 3) ; torch.clamp(i, -2.5, 3) ; torch.maximum(a, b) ; torch.minimum(a, b) ; torch.max(a, b) ; torch.maximum(x, x.flip(0)) ; torch.clamp(a, b, b + 1) ; torch.clip(a, 0, 1)
torch.where(k, a, b) ; torch.where(k, a, 0.0) ; torch.where(k, 1, 0) ; torch.where(a > 0, a, v) ; torch.where(k, i, a) ; a.where(k, b) ; torch.where(k, d, 1.5)
a.sum() ; a.sum(0) ; a.sum(1) ; a.sum(-1, keepdim=True) ; t.sum((0, 2)) ; i.sum() ; i.sum(0) ; k.sum() ; u8.sum(1) ; h.sum() ; a.sum(dtype=torch.float64) ; e0.sum(0) ; e0.sum() ; s.sum() ; a.mean() ; a.mean(0) ; t.mean((1, 2)) ; t.mean(-1, keepdim=True) ; d.mean() ; a.prod() ; a.prod(1) ; z.prod(1) ; z.prod() ; i.prod(0)
big.sum() ; big.sum(0) ; big.sum(1) ; big.mean() ; big.mean(1) ; big.var() ; big.norm() ; big.softmax(-1) ; big.logsumexp(1) ; big.cumsum(1)
a.max() ; a.min() ; a.max(0) ; a.min(1) ; a.max(-1, keepdim=True) ; ties.max() ; ties.max(1) ; ties.min(1) ; ties.amax(1) ; ties.amin(0) ; a.amax((0, 1)) ; a.argmax() ; a.argmin(0) ; a.argmax(1, keepdim=True) ; ties.argmax(1) ; i.max() ; i.argmin() ; x.max() ; x.min() ; x.argmax() ; k.max() ; torch.aminmax(a)
a.any() ; k.any(0) ; k.all(1) ; i.any() ; u8.all() ; a.var() ; a.var(0) ; a.std() ; a.std(1) ; a.var(1, unbiased=False) ; a.std(0, correction=0) ; torch.var_mean(a, 0) ; a.norm() ; a.norm(dim=1) ; a.norm(p=1) ; a.norm(p=3, dim=0) ; a.norm(p=float("inf")) ; a.logsumexp(0) ; a.logsumexp((0, 1)) ; torch.count_nonzero(i) ; torch.dist(a, b)
a.cumsum(0) ; a.cumsum(1) ; i.cumsum(1) ; a.cumprod(1) ; z.cumprod(1) ; a.cummax(1) ; a.cummin(0) ; a.median() ; a.median(1) ; torch.nansum(x[2:]) ; a.diff() ; a.diff(dim=0)
a.reshape(4, 3) ; a.reshape(-1) ; a.view(2, 6) ; a.view(2, -1) ; t.permute(2, 0, 1) ; t.transpose(0, 2) ; a.T ; a.t() ; t.mT ; t.flatten() ; t.flatten(1) ; t.flatten(0, 1) ; a.unsqueeze(1) ; a.unsqueeze(-1) ; a[None].squeeze() ; a[None].squeeze(0) ; q.squeeze(1) ; q.squeeze() ; a.unflatten(1, (2, 2)) ; t.movedim(0, -1) ; t.permute(1, 0, 2).reshape(3, 8) ; t.transpose(1, 2).reshape(-1)
v.expand(3, 4) ; s.expand(2, 2) ; a[:, :1].expand(-1, 5) ; v.expand(2, 3, 4) ; a.expand_as(t) ; torch.broadcast_to(v, (2, 4)) ; a.repeat(2, 3) ; v.repeat(2, 2) ; a.repeat(2, 1, 1) ; torch.tile(v, (2,)) ; a.repeat_interleave(2, dim=1) ; v.repeat_interleave(3) ; v.repeat_interleave(torch.tensor([1, 0, 2, 1]))
torch.cat([a, b]) ; torch.cat([a, b], 1) ; torch.cat((a, b, a), dim=-1) ; torch.cat([a, d]) ; torch.cat([i, a]) ; torch.stack([a, b]) ; torch.stack([v, w], 1) ; torch.stack([a, b], -1) ; torch.hstack([v, w]) ; torch.vstack([v, w]) ; torch.column_stack([v, w]) ; torch.cat([torch.tensor([]), v])
a.split(2) ; a.split([1, 2]) ; a.split(3, dim=1) ; a.chunk(2) ; a.chunk(3, 1) ; m.chunk(3, 1) ; a.unbind() ; a.unbind(1) ; torch.tensor_split(m, 3, 1) ; a.narrow(1, 1, 2) ; a.select(1, 2) ; a.flip(0) ; a.flip(0, 1) ; a.roll(1) ; a.roll(1, 0) ; a.roll((1, 2), (0, 1)) ; torch.rot90(a)
n.tril() ; n.triu() ; n.triu(1) ; a.tril(-1) ; t.triu(1) ; n.diagonal() ; a.diagonal(1) ; n.diagonal(-1) ; torch.diag(v) ; torch.diag(n) ; torch.diag(n, 1) ; torch.diag_embed(a) ; n.trace() ; torch.tril_indices(3, 3) ; torch.triu_indices(3, 4, 1) ; v.unfold(0, 2, 1) ; m.unfold(1, 3, 2) ; t.diagonal(0, 1, 2)
a[0] ; a[1, 2] ; a[-1] ; a[:, 1] ; a[1:, ::2] ; a[..., 0] ; a[:, None] ; a[None, 1] ; t[0, :, 1:3] ; a[k] ; a[ix[:3]] ; a[ix[1:3], ix[1:3]] ; a[:, ix] ; a[ix[:2], :, None] ; a[[0, 2]] ; a[a > 0] ; t[:, [0, 2], 1:] ; t[0, ix[1:3]] ; a[torch.tensor(1)] ; v[ix] ; v[ix.reshape(2, 2)] ; a[1][2] ; t[..., [1, 0]] ; a[k.any(1)] ; i[i > 0] ; t[1, 2, 3] ; a[torch.tensor([[0, 1], [2, 0]])]
a.gather(1, ix.expand(3, 4)) ; a.gather(0, torch.tensor([[0, 2, 1, 1]])) ; torch.take(a, ix) ; a.index_select(1, ix) ; a.index_select(0, ix[:2]) ; a.masked_fill(k, 0.5) ; a.masked_fill(k, float("-inf")) ; a.masked_select(k) ; torch.take_along_dim(a, a.argsort(1), 1) ; t.masked_fill(k, 1.0)
a.scatter(1, torch.tensor([[0, 1], [2, 3], [1, 1]]), b) ; a.scatter(1, torch.tensor([[0], [2], [3]]), 9.0) ; a.scatter_add(0, torch.tensor([[0, 1, 2, 0]]), b) ; a.index_add(0, torch.tensor([0, 2, 0]), b) ; a.index_copy(0, torch.tensor([2, 0]), b[:2]) ; a.index_fill(1, ix[1:3], -1.0) ; a.index_put((ix[:3], ix[1:]), b[0, :3]) ; torch.zeros(3, 5, dtype=torch.long).scatter_(1, torch.tensor([[1], [2], [4]]), 1)
a.sort() ; a.sort(0) ; a.sort(1, descending=True) ; i.sort(1) ; ties.sort(dim=1, stable=True) ; ties.sort(dim=1, descending=True, stable=True) ; a.argsort(1) ; a.topk(2) ; a.topk(2, 0) ; a.topk(2, largest=False) ; a.kthvalue(2, 1) ; torch.nonzero(k) ; torch.nonzero(a > 0, as_tuple=True) ; torch.unique(i) ; torch.unique(i, return_inverse=True, return_counts=True) ; torch.unique_consecutive(torch.tensor([1, 1, 2, 2, 1]), return_counts=True)
torch.searchsorted(v.sort().values, w) ; torch.bucketize(a, torch.tensor([-1., 0., 1.])) ; torch.bincount(ix) ; torch.isin(i, j) ; torch.bincount(ix, minlength=6) ; torch.quantile(a, 0.4) ; torch.quantile(a, torch.tensor([0.1, 0.9]), dim=1)
a @ m ; a @ v ; v @ m ; v @ w ; t @ m ; t @ u ; t @ v ; q @ torch.ones(5, 2) ; torch.matmul(a, m) ; torch.mm(a, m) ; torch.bmm(t, u) ; torch.mv(a, v) ; torch.dot(v, w) ; torch.outer(v, w) ; i @ j.T ; d @ d.T ; torch.addmm(torch.ones(3, 5), a, m) ; a.T @ a ; big @ big.T ; big.T @ big ; torch.baddbmm(torch.ones(2, 3, 3), t, u) ; h @ h.T ; torch.inner(v, w)
torch.einsum("ij,jk->ik", a, m) ; torch.einsum("bij,bjk->bik", t, u) ; torch.einsum("ij->ji", a) ; torch.einsum("ij->", a) ; torch.einsum("i,j->ij", v, w) ; torch.einsum("ij,ij->i", a, b) ; torch.einsum("ii->i", n) ; torch.einsum("...ij,jk->...ik", t, m) ; torch.einsum("bij,jk", t, m) ; torch.tensordot(t, m, 1) ; torch.tensordot(t, u, ([2], [1])) ; torch.kron(v[:2], w[:2]) ; torch.cross(a[:, :3], b[:, :3], dim=1) ; torch.cdist(a, b)
torch.softmax(a, 1) ; torch.softmax(a, 0) ; a.softmax(-1) ; a.log_softmax(-1) ; torch.relu(a) ; torch.softmax(i, 1, dtype=torch.float32)
torch.zeros(2, 3) ; torch.ones((2, 2), dtype=torch.int64) ; torch.full((2, 2), 7) ; torch.full((2,), 1.5) ; torch.full((2,), True) ; torch.arange(5) ; torch.arange(2, 11, 3) ; torch.arange(0, 1, 0.1) ; torch.arange(5.) ; torch.arange(3, 0, -1) ; torch.linspace(0, 1, 7) ; torch.linspace(-3, 10, 50) ; torch.linspace(2, 2, 1) ; torch.logspace(0, 2, 5) ; torch.eye(3) ; torch.eye(2, 3, dtype=torch.float64)
torch.zeros_like(i) ; torch.ones_like(a, dtype=torch.float64) ; torch.full_like(a, 2) ; torch.tensor(3) ; torch.tensor(3.5) ; torch.tensor([1, 2.5]) ; torch.tensor([True, False]) ; torch.tensor([[1, 2], [3, 4]], dtype=torch.float32) ; torch.tensor([]) ; torch.tensor([a[0, 0].item(), 1]) ; torch.tensor([1 + 2j]) ; torch.as_tensor([1, 2]) ; a.new_zeros(2) ; a.new_tensor([1, 2]) ; torch.tensor([s, s]) ; torch.meshgrid(torch.arange(2), torch.arange(3), indexing="ij") ; torch.meshgrid(torch.arange(2), torch.arange(3), indexing="xy")
a.double() ; a.int() ; a.long() ; a.bool() ; i.float() ; d.float() ; a.half() ; i.to(torch.uint8) ; (a * 100).to(torch.int8) ; a.to(d) ; k.float() ; k.long() ; a.type(torch.float64) ; i.double() ; a.clone() ; a.detach() ; c + c ; c * c ; c.abs() ; c.real ; c.imag ; c.conj() ; c * 2 ; c @ c.T ; c.sum() ; torch.complex(a, b)
a.shape ; a.size(0) ; a.dim() ; a.numel() ; len(a) ; a.dtype == torch.float32 ; a.tolist() ; s.item() ; i[0, 0].item() ; float(s) ; int(i[0, 0]) ; bool(s) ; a.requires_grad ; str(a.dtype) ; repr(a.shape) ; a.is_contiguous() ; a.T.is_contiguous() ; torch.equal(a, a) ; torch.allclose(a, a + 1e-9) ; torch.isclose(a, b) ; [float(y) for y in v] ; a.type() ; 3.0 in v ; torch.result_type(i, 1.5) ; torch.promote_types(torch.uint8, torch.int8) ; torch.is_tensor(a) ; a.ndim ; a.element_size() ; a.nbytes
""" + """
repr(a) ; repr(i) ; repr(d) ; repr(k) ; repr(x) ; repr(big) ; repr(t) ; repr(s) ; repr(torch.zeros(0, 3)) ; repr(torch.tensor([])) ; repr(a * 1e6) ; repr(a * 1e-6) ; repr(torch.arange(2000)) ; repr(h) ; repr(torch.tensor([1e10, 1.0])) ; repr(torch.arange(60.).reshape(3, 20)) ; repr(torch.tensor([1., 2., 3.])) ; repr(a[0].requires_grad_()) ; repr((a[0].clone().requires_grad_() * 2)) ; str(c) ; f"{s:.3f}" ; repr(torch.ones(2, 2, 2, 2)) ; repr(u8)
"""
CHANGES = r"""
y = a.clone(); y[0] = 5 | y = a.clone(); y[:, 1] = v[:3] | y = a.clone(); y[k] = 0 | y = a.clone(); y[ix[:2]] = b[:2] | y = a.clone(); y[1, 2] += 3 | y = a.clone(); y += b | y = a.clone(); y *= 2 | y = a.clone(); y /= 3 | y = a.clone(); y -= v | y = a.clone(); y.add_(b, alpha=0.1)
y = a.clone(); y.mul_(0.9).add_(b) | y = a.clone(); y.zero_() | y = a.clone(); y.fill_(2.5) | y = a.clone(); y.copy_(v) | y = a.clone(); y.clamp_(-1, 1) | y = a.clone(); y.addcmul_(b, p, value=0.1) | y = a.clone(); y.addcdiv_(b, p, value=-0.1) | y = p.clone(); y.sqrt_() | y = a.clone(); y.lerp_(b, 0.1) | y = a.clone(); y.masked_fill_(k, 1.)
y = a.clone(); r = y.view(-1); r[0] = 100 | y = a.clone(); r = y[1]; r.zero_() | y = a.clone(); r = y.T; r[0] += 1 | y = i.clone(); y += 1 | y = i.clone(); y *= j | y = a.clone(); y[:, [0, 2]] = 7. | y = a.clone(); y[a > 0] *= 2 | y = torch.zeros(4); y.index_add_(0, ix, v) | y = torch.zeros(3, 4); y.scatter_(0, torch.tensor([[0, 1, 2, 0]]), b) | y = a.clone(); y.unsqueeze_(0) | y = a.clone(); y.t_() | y = t.clone(); y[..., 0] = a[:, :2].T | y = a.clone(); y[1:] = y[:-1].clone() | y = i.clone(); y[0] = 2.9
y = a * 1; y[0] = v; l = (y * b).sum() | y = a * 1; y += b; l = (y * y).sum() | y = a * 2; y.mul_(b); l = y.sum() | y = a.exp(); y = y * 1; y[:, 1] = 0; l = (y ** 2).sum() | y = a * 1; y.clamp_(min=0); l = (y * b).sum() | y = a * 1; y[k] = 0.5; l = (y * y).sum() | y = torch.zeros(3, 4); y[:2] = a[1:]; l = (y * b).sum() | y = torch.zeros(4); y = y.index_add(0, ix, v); l = (y * w).sum()
"""
ERRORS = r"""
a + m ; a @ a ; a.view(5, 5) ; a.reshape(7) ; a[5] ; a[0, 9] ; a[0, 0, 0] ; torch.cat([a, m]) ; torch.stack([a, v]) ; a.sum(5) ; i.mean() ; bool(a) ; a.item() ; torch.tensor([[1, 2], [3]]) ; a.T.view(-1) ; a.backward() ; k - k ; a @ d ; a.permute(0) ; a.expand(2, 4) ; a.squeeze(5) ; a.gather(1, torch.tensor([[9]])) ; a.index_select(0, torch.tensor([7])) ; torch.zeros(0).max() ; a[1.5] ; i ** -1
(a * 1).requires_grad_().backward() ; i.requires_grad_() ; torch.mm(v, v) ; torch.arange(0, 5, -1) ; torch.zeros(-1) ; a.split([1, 1]) ; len(s) ; a.masked_fill(i, 0) ; torch.tensor("x") ; a.view(-1, -1) ; a.topk(9) ; a[::-1] ; torch.dot(a, a) ; a.narrow(0, 2, 5)
"""
totals = {}
shown = 0


def flat(x):
    """What a value is, as a list of (kind, dtype, shape, bytes or value)."""
    if isinstance(x, real.Tensor):
        d = x.detach().resolve_conj().contiguous()
        if d._is_zerotensor():
            d = real.zeros(tuple(d.shape), dtype=d.dtype)
        return [("tensor", str(d.dtype), tuple(d.shape), ctypes.string_at(d.data_ptr(), d.nbytes) if d.numel() else b"")]
    if isinstance(x, mine.Tensor):
        return [("tensor", str(x.dtype), tuple(x.shape), x._a.tobytes())]
    if isinstance(x, (tuple, list)):
        return [("seq", type(x).__name__ if type(x).__name__ in ("tuple", "list", "Size") else "named", len(x), None)] + [p for v in x for p in flat(v)]
    if isinstance(x, (real.dtype, mine.dtype)):
        return [("dtype", str(x), None, None)]
    return [("value", type(x).__name__, None, x)]


def verdict(r, p, near=0.0):
    """'same', 'close' (`near`: how far apart two numbers may be besides), or what is different."""
    r, p = flat(r), flat(p)
    if len(r) != len(p):
        return f"PyTorch gave {len(r)} parts, party {len(p)}"
    close = False
    for x, y in zip(r, p):
        if x[:3] != y[:3]:
            return f"PyTorch {x[:3]}, party {y[:3]}"
        if x[3] != y[3] and not (x[0] == "value" and x[3] != x[3] and y[3] != y[3]):
            if x[0] != "tensor":
                if isinstance(x[3], float) and abs(x[3] - y[3]) <= 1e-6 * abs(x[3]):
                    close = True
                    continue
                return f"\n  PyTorch {x[3]!r}\n  party   {y[3]!r}"
            d = getattr(real, x[1][6:])
            u, v = ((real.frombuffer(bytearray(z[3]), dtype=d) if z[3] else real.zeros(0)) for z in (x, y))
            if real.equal(real.nan_to_num(u), real.nan_to_num(v)) and real.equal(u.isnan(), v.isnan()):
                if u.is_complex() or bool((real.signbit(u) == real.signbit(v))[~u.isnan()].all()):
                    continue            # the same numbers; only what is not a number is written differently
                return "the sign of a zero differs"
            if d.is_floating_point or d.is_complex:
                eps = real.finfo(d).eps
                scale = u.abs()[u.abs().isfinite()].max() if u.abs().isfinite().any() else 1
                if real.allclose(u, v, rtol=32 * eps, atol=max(float(8 * eps * scale), near), equal_nan=True):
                    close = True
                    continue
            at = int(real.nonzero(~((u == v) | (u.isnan() & v.isnan())))[0]) if not u.is_complex() else 0
            return f"at {at}: PyTorch {u[at].item()!r}, party {v[at].item()!r}"
    return "close" if close else "same"


def note(group, what, said):
    global shown
    tally = totals.setdefault(group, {"same": 0, "close": 0, "different": 0})
    tally[said if said in tally else "different"] += 1
    if said not in ("same", "close"):
        if shown < (1000 if VERBOSE else 40):
            shown += 1
            print(f"DIFFERENT [{group}] {what}: {str(said)[:500]}")
    elif said == "close" and VERBOSE:
        print(f"close [{group}] {what}")


def setting(torch, grads=False):
    env = {"torch": torch}
    for name, value in BASE.items():
        t = torch.tensor(value.tolist(), dtype=getattr(torch, str(value.dtype)[6:])).reshape(tuple(value.shape))
        if grads and name in FLOATS:
            t.requires_grad_()
        env[name] = t
    return env


def attempt(fn):
    try:
        return fn()
    except Exception as e:
        return e


def both(group, what, r, p):
    if isinstance(r, Exception) or isinstance(p, Exception):
        ok = isinstance(r, Exception) and isinstance(p, Exception) and (type(r).__name__ == type(p).__name__)
        note(group, what, "same" if ok else f"PyTorch {type(r).__name__ + ': ' + str(r) if isinstance(r, Exception) else 'answered'} | party {type(p).__name__ + ': ' + str(p) if isinstance(p, Exception) else 'answered'}")
    else:
        note(group, what, verdict(r, p, 1e-6 if group == "second derivatives" else 0.0))


def floats_of(x, torch):
    if isinstance(x, torch.Tensor):
        return [x] if x.requires_grad else []
    return [t for v in x for t in floats_of(v, torch)] if isinstance(x, (tuple, list)) else []


def gradients(torch, case, twice):
    """The gradient of every input, of the case's results each times a fixed pattern; or the gradient of that."""
    env = setting(torch, True)
    outs = floats_of(eval(case, env), torch)
    if not outs:
        return None
    total = 0
    for o in outs:
        weight = torch.linspace(0.3, 1.7, o.numel(), dtype=torch.float64).reshape(tuple(o.shape)).to(o.dtype)
        total = total + (o * weight).sum().to(torch.float64)
    names = [n for n in FLOATS if re.search(rf"\b{n}\b", case)]
    grads = torch.autograd.grad(total, [env[n] for n in names], allow_unused=True, create_graph=twice)
    if twice:
        again = sum((g.double() ** 2).sum() for g in grads if g is not None and g.requires_grad)
        if not isinstance(again, torch.Tensor):
            return None
        grads = torch.autograd.grad(again, [env[n] for n in names], allow_unused=True)
    return [torch.zeros(1) if g is None else g for g in grads]


def cases(text):
    return [c.strip() for line in text.strip().splitlines() for c in line.split(" ; ") if c.strip()]


for case in cases(VALUES):
    both("values", case, attempt(lambda: eval(case, setting(real))), attempt(lambda: eval(case, setting(mine))))
    if "repr" in case or "str(" in case or re.search(r"\bc\b", case):
        continue
    r = attempt(lambda: gradients(real, case, False))
    if r is None or isinstance(r, Exception):
        continue
    p = attempt(lambda: gradients(mine, case, False))
    both("gradients", case, r, p)
    r = attempt(lambda: gradients(real, case, True))
    if r is not None and not isinstance(r, Exception):
        both("second derivatives", case, r, attempt(lambda: gradients(mine, case, True)))
for case in [c.strip() for line in CHANGES.strip().splitlines() for c in line.split(" | ")]:
    graph = "l =" in case
    got = []
    for torch in (real, mine):
        env = setting(torch, graph)

        def run():
            exec(case, env)
            if not graph:
                return [env["y"], env["a"]]
            env["l"].backward()
            return [env["y"]] + [env[n].grad for n in ("a", "b", "v") if env[n].grad is not None]
        got.append(attempt(run))
    both("changes in place", case, *got)
for case in cases(ERRORS):
    both("errors", case, attempt(lambda: eval(case, setting(real))), attempt(lambda: eval(case, setting(mine))))

for group, tally in totals.items():
    print(f"{group:<20} identical {tally['same']:4d}   to rounding {tally['close']:4d}   different {tally['different']:4d}")
print(f"{sum(sum(t.values()) for t in totals.values())} cases: {sum(t['same'] for t in totals.values())} identical, {sum(t['close'] for t in totals.values())} to rounding, {sum(t['different'] for t in totals.values())} different")
sys.exit(1 if any(t["different"] for t in totals.values()) else 0)
