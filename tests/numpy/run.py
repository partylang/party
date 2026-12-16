#!/usr/bin/env python3
"""party.numpy against NumPy: each expression below is worked out by both on
the same numbers and must give the same shape, the same kind of numbers and
the same values (to rounding where sums are taken, exactly otherwise), or
raise the same kind of error. Run it with a Python that has NumPy:

    path/to/python tests/numpy/run.py
"""
import ctypes
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as real
import party.numpy as mine

DATA = {
    "a": [[1.5, -2.0, 3.25, 0.0], [4.0, 5.5, -6.0, 7.0], [0.5, 9.0, -1.25, 2.0]],
    "b": [[2.0, 0.5, -1.0, 4.0], [1.0, 1.0, 1.0, 1.0], [-3.0, 2.0, 8.0, 0.25]],
    "v": [3.0, -1.0, 4.0, 1.5],
    "w": [0.5, 2.0, -3.0, 1.0],
    "i": [[3, -1, 4], [1, 5, -9], [2, 6, 5]],
    "j": [7, 2, -3],
    "sq": [[4.0, 1.0, 2.0], [1.0, 5.0, 3.0], [2.0, 3.0, 6.0]],
    "t": [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [[-1.0, 0.5], [2.5, -3.5], [0.0, 8.0]]],
    "u": [0.3, -0.7, 0.0, 2.5, -1.2, 9.0],
    "p": [0.1, 0.4, 0.9, 0.25],
    "n": [1.0, float("nan"), -2.0, float("inf")],
    "s": [5.0, 1.0, 4.0, 1.0, 3.0, 5.0, 2.0],
    "f32": [[1.5, 2.5], [-0.25, 4.0]],
}
CASES = """
a + b | a - b | a * b | a / b | a // b | a % b | a ** 2 | 2.0 ** b | a + 1 | 1 - a | a * 2.5 | 3 / (a + 10) | -a | abs(a) | a + v | a * v.reshape(1, 4)
a[:, :1] + v | i + j | i * 2 | i // 2 | i % 4 | i / 2 | i ** 2 | -i | i + 0.5 | i // j | i % j | (i > 2) & (i < 6) | (i > 2) | (i < 0) | ~(i > 2) | i & 3 | i | 8 | i ^ j
a == b | a != b | a < b | a <= b | a > b | a >= b | a > 1 | (a > 1) == (b > 1) | np.equal(a, a) | np.less(v, w) | np.maximum(a, b) | np.minimum(a, 2.0) | np.maximum(v, 0)
np.sqrt(np.abs(a)) | np.exp(a / 4) | np.log(np.abs(a) + 1) | np.log2(np.abs(v)) | np.log10(np.abs(v)) | np.sin(a) | np.cos(a) | np.tan(v) | np.arcsin(p) | np.arccos(p) | np.arctan(a)
np.sinh(v) | np.cosh(v) | np.tanh(a) | np.floor(a) | np.ceil(a) | np.trunc(a) | np.rint(a * 1.5) | np.round(a * 1.37, 1) | np.sign(a) | np.square(a) | np.reciprocal(v) | np.negative(v)
np.expm1(p) | np.log1p(p) | np.cbrt(a) | np.arctan2(a, b) | np.hypot(a, b) | np.power(np.abs(a), 0.5) | np.mod(a, 3) | np.floor_divide(a, 3) | np.isnan(n) | np.isinf(n) | np.isfinite(n)
np.sqrt(n) | np.log(np.array([0.0, 1.0, -1.0])) | np.exp(np.array([1000.0, -1000.0])) | np.array([1.0, -1.0, 0.0]) / 0.0 | np.array([5, -5, 0]) // 0 | np.array([5.5, -5.5]) % -2
np.where(a > 1, a, b) | np.where(a > 1, 1, 0) | np.where(v > 0, v, 0.0) | np.clip(a, -1, 3) | np.clip(i, 0, 4) | a.clip(0.5) | np.absolute(i) | np.fabs(v) | np.logical_not(i > 2)
np.logical_and(a > 0, b > 0) | np.logical_or(a > 5, b > 5) | np.logical_xor(a > 0, b > 0)
a.sum() | a.sum(axis=0) | a.sum(axis=1) | a.sum(axis=-1, keepdims=True) | a.prod(axis=1) | a.min() | a.max(axis=0) | a.min(axis=1) | a.mean() | a.mean(axis=0) | a.mean(axis=1, keepdims=True)
a.argmax() | a.argmin(axis=0) | a.argmax(axis=1) | (a > 1).sum() | (a > 1).sum(axis=0) | (a > 1).any() | (a > 100).any() | (a > -100).all(axis=1) | a.var() | a.std(axis=0) | a.var(axis=1, ddof=1)
i.sum() | i.sum(axis=0) | i.prod() | i.max() | i.mean() | i.cumsum() | i.cumsum(axis=0) | a.cumsum(axis=1) | a.cumprod(axis=0) | t.sum(axis=(0, 2)) | t.sum(axis=1) | t.max(axis=2) | t.mean(axis=0)
np.sum(a) | np.mean(a, axis=0) | np.max(a) | np.min(a, axis=1) | np.prod(v) | np.any(a > 8) | np.all(a > -10) | np.argmax(v) | np.cumsum(v) | np.median(s) | np.median(a, axis=0) | np.ptp(v)
n.max() | n.min() | np.array([2.0, float("nan")]).argmax() | np.average(v) | np.average(v, weights=p) | np.count_nonzero(a) | a.ptp() if hasattr(a, "ptp") else np.ptp(a)
a.shape | a.T | a.T.shape | a.reshape(4, 3) | a.reshape(-1) | a.reshape(2, -1) | a.ravel() | a.flatten() | a.T.reshape(2, 6) | a.transpose(1, 0) | t.transpose(2, 0, 1) | t.swapaxes(0, 2)
t.T.shape | a.ndim | a.size | len(a) | a.dtype.name | i.dtype.name | (a > 1).dtype.name | np.expand_dims(v, 0).shape | np.expand_dims(a, 1).shape | a[None].shape | a[:, None, :].shape
np.squeeze(a[None]) | t.squeeze().shape | a.reshape(1, 3, 4).squeeze(0).shape | np.atleast_2d(v).shape | np.atleast_1d(3.0).shape | np.moveaxis(t, 0, -1).shape | np.flip(v) | np.flip(a, 0) | np.flip(a)
a[0] | a[-1] | a[1, 2] | a[:, 1] | a[1:, :2] | a[::2] | a[::-1] | a[:, ::-1] | a[..., 0] | a[1:3, 1:3] | a[0, 1:] | a[-2:, -2:] | t[1, :, 0] | t[..., 1] | t[:, 1] | v[1:3] | v[::-2] | v[5:] | a[2:0:-1]
a[a > 1] | a[a.sum(axis=1) > 5] | v[v > 0] | i[i % 2 == 0] | a[[0, 2]] | a[[2, 0, 2]] | v[[3, 0, 0]] | a[np.array([1, -1])] | v[np.array([[0, 1], [2, 3]])] | a[[True, False, True]]
np.take(a, [0, 2], axis=0) | np.take(a, [3, 0], axis=1) | np.take(v, [1, 1, 2]) | np.take(a, [5, 0, 11]) | np.repeat(v, 2) | np.repeat(a, 2, axis=0) | np.tile(v, 2) | np.tile(a, (2, 1))
np.concatenate([a, b]) | np.concatenate([a, b], axis=1) | np.concatenate([v, w]) | np.stack([v, w]) | np.stack([v, w], axis=1) | np.vstack([a, b]).shape | np.hstack([v, w]) | np.hstack([a, b]).shape
np.column_stack([v, w]) | np.concatenate([i, i * 1.5]) | np.split(v, 2)[1] | np.split(a, [1, 3], axis=1)[1] | np.sort(s) | np.sort(a, axis=0) | np.sort(a) | np.sort(n) | np.argsort(s) | np.argsort(a, axis=1)
np.unique(s) | np.unique(i) | np.searchsorted(np.sort(s), 3.5) | np.searchsorted(np.sort(s), [1.0, 5.0, 9.0]) | np.searchsorted(np.sort(s), [1.0, 5.0], side="right") | np.nonzero(v > 0)[0]
np.nonzero(a > 1)[1] | np.argwhere(a > 5) | np.where(v > 0)[0] | np.zeros((2, 3)) | np.ones(4) | np.zeros(3, dtype=np.int64) | np.full((2, 2), 7) | np.full(3, 1.5) | np.zeros_like(a) | np.ones_like(i)
np.arange(5) | np.arange(2, 11, 3) | np.arange(0, 1, 0.25) | np.arange(5.0) | np.arange(10, 0, -3) | np.linspace(0, 1, 5) | np.linspace(2, 3, 4, endpoint=False) | np.eye(3) | np.eye(2, 3, k=1) | np.identity(2)
np.diag(v) | np.diag(sq) | np.array([[1, 2], [3, 4]]) | np.array([1, 2.5]) | np.array([True, False]) | np.array(3.5).shape | np.array([[1, 2], [3, 4]], dtype=np.float64) | np.asarray(DATA["v"]) + 1
np.meshgrid(np.arange(3), np.arange(2))[0] | np.meshgrid(np.arange(3), np.arange(2))[1] | a.astype(np.int64) | i.astype(np.float64) | a.astype(bool) | (a * 1.9).astype(np.int32) | i.astype(np.float32).dtype.name
a @ b.T | a.T @ a | sq @ sq | sq @ np.array([1.0, 2.0, 3.0]) | np.array([1.0, 2.0, 3.0]) @ sq | v @ w | np.dot(v, w) | np.dot(a, v) | np.dot(sq, sq) | np.matmul(t, t.transpose(0, 2, 1)) | i @ i
np.outer(v, w) | np.inner(v, w) | np.trace(sq) | np.linalg.solve(sq, np.array([1.0, 2.0, 3.0])) | np.linalg.solve(sq, sq) | np.linalg.inv(sq) | np.linalg.det(sq) | np.linalg.norm(v) | np.linalg.norm(a)
np.linalg.norm(a, axis=1) | np.linalg.norm(v, 1) | np.linalg.matrix_power(sq, 3) | np.allclose(a, a + 1e-10) | np.allclose(a, b) | np.array_equal(a, a.copy()) | np.isclose(v, v + 1e-9) | 3.0 in v | 99.0 in v
f32 + f32 | (f32 * 2).dtype.name | (f32 + 1.5).dtype.name | (f32 + i[:2, :2]).dtype.name | np.sqrt(f32).dtype.name | f32.sum(axis=0) | f32.mean() | f32.astype(np.float64).dtype.name | f32 @ f32
float(a[0, 0]) | int(i[1, 1]) | a[0, 0] + 1 | a[1].tolist() | i.tolist() | (a > 1).tolist() | a[0, 2].item() | list(v) | [float(x) for x in v] | [r.sum() for r in a] | bool(v[0] > 0) | a.copy() is not a
np.pi | np.e | np.inf > 1e308 | np.nan != np.nan | np.newaxis is None | np.float64 == np.float64 | np.dtype("float32").itemsize | a.itemsize | a.nbytes | i.nbytes
"""
MUTATIONS = """
x = a.copy(); x[0, 0] = 99.0
x = a.copy(); x[1] = 0
x = a.copy(); x[:, 1] = v[:3]
x = a.copy(); x[1:, 2:] = [[1.0, 2.0], [3.0, 4.0]]
x = a.copy(); x[a > 1] = -1.0
x = a.copy(); x[x < 0] = x[x < 0] * 10
x = a.copy(); x[[0, 2]] = v
x = a.copy(); x += b
x = a.copy(); x *= 2
x = a.copy(); x[0] -= 1.5
x = a.copy(); x[:, 0] /= 2
x = a.copy(); y = x[1:, 1:]; y[0, 0] = 42.0
x = a.copy(); y = x.T; y[3, 0] = -7.0
x = a.copy(); y = x.reshape(-1); y[5] = 8.5
x = a.copy(); y = x[::2, ::-1]; y += 100
x = a.copy(); y = x[0]; y[:] = 3.0
x = a.copy(); x[...] = 1.25
x = a.copy(); x.fill(2.0)
x = a.copy(); x.sort(axis=1)
x = a.copy(); x.shape = (2, 6)
x = i.copy(); x[0] = 2.9
x = i.copy(); x += 1
x = i.copy(); x[i > 3] = 0
x = np.zeros((3, 3)); x[np.arange(3), np.arange(3)] if False else x; x[1, :] = np.arange(3)
x = np.zeros(5); x[1:4] = np.array([1.0, 2.0, 3.0]); x[-1] = 9
x = np.ones((2, 2), dtype=np.int64); x[0, 0] = 7; x = x * x
x = np.arange(6).reshape(2, 3); y = x.copy(); y[0, 0] = 50
x = a.copy(); x[1:3, 0] = x[0:2, 0]
x = v.copy(); x[1:] = x[:-1]
"""
ERRORS = """
a + np.ones((2, 2)) | a.reshape(5, 5) | a[5] | a[0, 9] | a[1, 2, 3] | np.concatenate([a, v]) | a @ a | np.linalg.solve(np.zeros((2, 2)), np.ones(2)) | a[np.array([9])] | bool(a) | a.sum(axis=5) | np.zeros(3).max(axis=1)
np.array([[1, 2], [3]]) | a[[True, False]] | np.stack([v, a[0, :2]]) | v[1.5]
"""

failures = 0


def check(ok, what, detail=""):
    global failures
    failures += not ok
    if not ok:
        print("FAIL", what, detail)


def plain(x):
    """What a value is, in a form the two libraries can be compared by: (shape, dtype, flat list)."""
    if isinstance(x, (real.ndarray, mine.ndarray)):
        return (tuple(x.shape), x.dtype.name, x.reshape(-1).tolist() if x.size else [])
    if isinstance(x, (real.generic, mine.generic)):
        return ((), x.dtype.name, [x.item()])
    if isinstance(x, (tuple, list)):
        return ("seq", type(x).__name__, [plain(v) for v in x])
    if isinstance(x, (bool, int, float, complex)):
        return ((), "Python " + type(x).__name__, [x])
    return ((), "other", [x])


def same(p, q, exact):
    if p[0] == "seq" or q[0] == "seq":
        return p[0] == q[0] and len(p[2]) == len(q[2]) and all(same(x, y, exact) for x, y in zip(p[2], q[2]))
    if p[:2] != q[:2] or len(p[2]) != len(q[2]):
        return False
    for x, y in zip(p[2], q[2]):
        if isinstance(x, complex) and isinstance(y, complex):
            x, y = abs(x - y), 0.0
            if exact and x != 0.0:
                return False
        if isinstance(x, float) and isinstance(y, float):
            if x != x or y != y:
                if not (x != x and y != y):
                    return False
            elif x != y and (exact or abs(x - y) > 1e-9 * (1.0 + abs(x))):
                return False
        elif x != y:
            return False
    return True


def setting(np):
    env = {name: np.array(value, dtype=np.float32) if name == "f32" else np.array(value) for name, value in DATA.items()}
    env.update(np=np, DATA=DATA)
    return env


SUMS = ("sin", "cos", "tan", "exp", "log", "sqrt", "cbrt", "hypot", "power", "**", "sum", "mean", "var", "std", "@", "dot", "matmul", "solve", "inv", "det", "norm", "cumsum", "prod", "average", "median", "inner", "outer", "trace", "matrix_power", "f32", "linspace", "allclose")
real.seterr(all="ignore")
count = 0
for line in CASES.strip().splitlines():
    for case in line.split(" | "):
        case = case.strip()
        count += 1
        try:
            want = plain(eval(case, setting(real)))
        except Exception as e:
            check(False, case, f"NumPy itself raised {type(e).__name__}: {e}")
            continue
        before = set(mine.fallbacks)
        try:
            got = plain(eval(case, setting(mine)))
        except Exception as e:
            check(False, case, f"raised {type(e).__name__}: {e}")
            continue
        exact = not any(word in case for word in SUMS)
        check(same(want, got, exact), case, f"\n     NumPy: {str(want)[:300]}\n     Party: {str(got)[:300]}")
        check(mine.fallbacks == before, case, f"was answered by NumPy itself: {sorted(mine.fallbacks - before)}")
for line in MUTATIONS.strip().splitlines():
    count += 1
    results = []
    for np in (real, mine):
        env = setting(np)
        try:
            exec(line, env)
            results.append((plain(env["x"]), plain(env["a"]), plain(env["i"]), plain(env["v"])))
        except Exception as e:
            results.append(f"raised {type(e).__name__}: {e}")
    check(not isinstance(results[1], str) and not isinstance(results[0], str) and all(same(p, q, False) for p, q in zip(*results)), line, f"\n     NumPy: {str(results[0])[:400]}\n     Party: {str(results[1])[:400]}")
for line in ERRORS.strip().splitlines():
    for case in line.split(" | "):
        count += 1
        raised = []
        for np in (real, mine):
            try:
                eval(case.strip(), setting(np))
                raised.append(None)
            except Exception as e:
                raised.append(type(e))
        ok = raised[0] is not None and raised[1] is not None and (issubclass(raised[1], raised[0]) or issubclass(raised[0], raised[1]) or raised[0].__name__ == raised[1].__name__ or {raised[0].__name__, raised[1].__name__} <= {"IndexError", "ValueError", "LinAlgError", "TypeError"})
        check(ok, case, f"NumPy: {raised[0]}, Party: {raised[1]}")

# what is not in party.numpy goes to NumPy, and says so
before = set(mine.fallbacks)
count += 5
check(mine.get_include() == real.get_include() and "get_include" in mine.fallbacks - before, "a name party.numpy does not have is answered by NumPy, and listed in fallbacks", mine.fallbacks)
memory = (ctypes.c_double * 3)(1, 2, 3)
check(list(mine.ctypeslib.as_array(memory)) == [1, 2, 3] and "ctypeslib.as_array" in mine.fallbacks, "so is a function of a part of NumPy it does not have (numpy.ctypeslib)", mine.fallbacks)
path = mine.einsum_path("ij,jk->ik", mine.array(DATA["a"]), mine.array(DATA["a"]).T)
check(path == real.einsum_path("ij,jk->ik", real.array(DATA["a"]), real.array(DATA["a"]).T) and "einsum_path" not in mine.fallbacks, "einsum_path is the cup's own", path)
loud = mine.char.upper(["ab", "cd"])
check(list(real.char.upper(["ab", "cd"])) == [str(x) for x in loud] and "char.upper" not in mine.fallbacks, "and so is numpy.char", loud)
picked = mine.array(DATA["a"])
check(mine.take_along_axis(picked, picked.argpartition(1), -1)[..., 1].tolist() == real.partition(real.array(DATA["a"]), 1)[..., 1].tolist()
      and "ndarray.argpartition" not in mine.fallbacks, "and no method of an array is", mine.fallbacks)
alive = mine._core.alive()
for _ in range(50):
    x = mine.array(DATA["a"])
    y = (x * 2 + x.T.sum(axis=1).reshape(1, -1)[:, :4])[1:, ::2].copy()
del x, y
check(mine._core.alive() == alive, "fifty rounds of arithmetic leave no array behind", (alive, mine._core.alive()))
print(f"{count - failures if failures <= count else 0} of {count} the same as NumPy" if failures else f"all {count} the same as NumPy")
sys.exit(1 if failures else 0)
