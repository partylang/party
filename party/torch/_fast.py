"""The operations networks spend their time in, each as one native loop with its gradient.

Every function here takes the place of a general one in nn/_functional.py or _optim.py when
what it is given is the usual: float32, numbers in order in memory, nothing out of the
ordinary asked for. Anything else goes to the general one, and so does a gradient that is
itself to be differentiated. The answers are the same either way.
"""
import struct as _struct

from .. import numpy as _np
from . import _ops, _tensor as _t
from ._tensor import Tensor, _adam, _attention, _attention_back, _cross_entropy, _cross_entropy_back, _embed, _embed_back, _linear, _layer_norm, _layer_norm_back, _linear_back, _made, _map, _map_back, _sgd, _wrap

_F4, _F8, _I8 = _np.dtype("float32"), _np.dtype("float64"), _np.dtype("int64")
_FLOATS = (_F4, _F8)
_ordered, _in_order = _np._ordered, _np._f_in_order
_STATE = _t._STATE


def _again(general, inputs, g, out=None):
    """The gradients when they are to be differentiated themselves: by the general function's steps."""
    with _t.enable_grad():          # (asked for at tensors of their own: one input may come from another)
        inputs = [_made(x._a, "AliasBackward0", (x,), lambda g: (g,)) if isinstance(x, Tensor) and x._wants else x for x in inputs]
        made = general(*inputs)
    wanted = [x for x in inputs if isinstance(x, Tensor) and x._wants]
    found = iter(_t.grad(made, wanted, g, create_graph=True, allow_unused=True))
    return [next(found) if isinstance(x, Tensor) and x._wants else None for x in inputs]


def matrix_on_its_side(general, input, weight, bias):
    """linear for an x of two dimensions whose rows do not follow one another."""
    if bias is None:
        return _ops.matmul(input, weight.t())
    made = _linear(input._a, weight._a, _ordered(bias._a))
    if not _STATE["grad"]:
        return _wrap(made)

    def back(g):
        other = weight.t()
        return (_ops._first_back(g, input, other) if input._wants else None, _ops._second_back(g, input, other).t() if weight._wants else None,
                g.sum(0) if bias._wants else None)
    return _made(made, "AddmmBackward0", (input, weight, bias), back, (input, weight))


def linear(general):
    def fn(input, weight, bias=None):
        x, w = input._a, weight._a
        d = x.dtype
        if not ((d is _F4 or d is _F8) and w.dtype is d and w.ndim == 2 and x.ndim >= 2 and x.shape[-1] == w.shape[1] and x.size
                and (bias is None or bias._a.dtype is d and bias._a.ndim == 1 and bias._a.shape[0] == w.shape[0])):
            return general(input, weight, bias)
        turned = x.ndim > 2 and not _in_order(x)
        if turned and not weight._wants:                    # table by table, as matmul has it
            made = _ops.matmul(input, weight.t())
            return made if bias is None else made + bias
        if x.ndim == 2 and not _in_order(x):                # a table on its side goes to the product as it lies
            return matrix_on_its_side(general, input, weight, bias)
        x = _ordered(x)
        if turned and bias is not None:                     # the product first and then the bias, two roundings
            made = _linear(x, w, None) + bias._a
        else:
            made = _linear(x, w, None if bias is None else _ordered(bias._a))
        if not _STATE["grad"]:
            return _wrap(made)
        wants = (1 if input._wants else 0) | (2 if weight._wants else 0) | (4 if bias is not None and bias._wants else 0)
        if not wants:
            return _wrap(made)

        def back(g):
            if _STATE["grad"]:
                return _again(general, (input, weight, bias), g)
            return [a if a is None else _wrap(a) for a in _linear_back(_ordered(g._a), x, w, wants)]
        return _made(made, "AddmmBackward0" if x.ndim == 2 and bias is not None else "AddBackward0" if bias is not None else "MmBackward0",
                     (input, weight, _t._NOTHING if bias is None else bias), back, (input, weight))
    return fn


def attention(general):
    def fn(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False):
        q, k, v = query._a, key._a, value._a
        if not (q.dtype is _F4 and k.dtype is _F4 and v.dtype is _F4 and q.ndim == 4 and k.ndim == 4 and v.ndim == 4 and attn_mask is None and not dropout_p
                and not enable_gqa and q.shape[:2] == k.shape[:2] == v.shape[:2] and q.shape[3] == k.shape[3] and k.shape[2] == v.shape[2] and q.size and v.size):
            return general(query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa)
        q, k, v = _tables(q), _tables(k), _tables(v)
        factor = float(q.shape[3] ** -0.5 if scale is None else scale)
        causal = 1 if is_causal else 0
        made, p = _attention(q, k, v, factor, causal)
        if not _STATE["grad"] or not (query._wants or key._wants or value._wants):
            return _wrap(made)

        def back(g):
            if _STATE["grad"]:
                return _again(lambda a, b, c: general(a, b, c, None, 0.0, is_causal, scale=scale), (query, key, value), g)
            return [_wrap(a) for a in _attention_back(_ordered(g._a), q, k, v, p, factor, causal)]
        return _made(made, "ScaledDotProductFlashAttentionForCpuBackward0", (query, key, value), back, (query, key, value))
    return fn


def _tables(a):
    """a, with the numbers of each row of its last dimension side by side, as a matrix product takes them."""
    steps = a.strides
    return a if steps[3] == 4 and steps[2] >= 4 * a.shape[3] and not steps[2] % 4 else _np._f_cast(a, _F4._t)


def embedding(general):
    def fn(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False):
        idx, w = input._a, weight._a
        if not (w.dtype in (_F4, _F8) and idx.dtype is _I8 and w.ndim == 2 and idx.ndim and max_norm is None and padding_idx is None and not scale_grad_by_freq):
            return general(input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse)
        w, idx = _ordered(w), _ordered(idx)
        made = _embed(w, idx)
        if made is None:
            raise IndexError("index out of range in self")
        if not weight._wants or not _STATE["grad"]:
            return _wrap(made)

        def back(g):
            if _STATE["grad"]:
                return (_again(lambda t: general(input, t), (weight,), g)[0],)
            return (_wrap(_embed_back(_ordered(g._a), idx, w)),)
        return _made(made, "EmbeddingBackward0", (weight,), back, (input,))
    return fn


def _each(general, code, name):
    """A function of one operand, item by item. `code` is its loop's number, by the arguments it takes."""
    def fn(input, *args, **kwargs):
        a = input._a if type(input) is Tensor else None
        which = code.get(tuple(kwargs.items())) if not args else None
        if a is None or a.dtype not in _FLOATS or not a.ndim or which is None or which == 2 and a.dtype is _F8:
            return general(input, *args, **kwargs)
        x = _ordered(a)
        made = _map(which, x)
        if not input._wants or not _STATE["grad"]:
            return _wrap(made)

        def back(g):
            if _STATE["grad"]:
                return _again(lambda t: general(t, **kwargs), (input,), g)
            return (_wrap(_map_back(which, _ordered(g._a), x)),)
        return _made(made, name, (input,), back, (input,))
    return fn


def gelu(general):
    return _each(general, {(): 1, (("approximate", "none"),): 1, (("approximate", "tanh"),): 2}, "GeluBackward0")


def silu(general):
    return _each(general, {(): 3, (("inplace", False),): 3}, "SiluBackward0")


def relu(general):
    def fn(input, inplace=False):
        if type(input) is not Tensor or inplace or input._a.dtype not in _FLOATS:
            return general(input, inplace)
        return _ops.relu(input)
    return fn


def _soft(name):
    """softmax and log_softmax along the last dimension."""
    def make(general):
        plain = getattr(_ops, name)

        def fn(input, dim=None, _stacklevel=3, dtype=None):
            if type(input) is Tensor and dtype is None and dim is not None and input._a.dtype in _FLOATS and dim in (-1, input._a.ndim - 1) and input._a.size:
                return plain(input, dim)
            return general(input, dim, _stacklevel, dtype)
        return fn
    return make


def cross_entropy(general):
    def fn(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", label_smoothing=0.0):
        x, t = input._a, target._a
        if not (x.dtype in _FLOATS and t.dtype is _I8 and x.ndim == 2 and t.ndim == 1 and x.shape[0] == t.shape[0] and x.size and weight is None and size_average is None
                and reduce is None and reduction in ("mean", "sum") and not label_smoothing):
            return general(input, target, weight, size_average, ignore_index, reduce, reduction, label_smoothing)
        t = _ordered(t)
        found = _cross_entropy(_ordered(x), t, ignore_index, 1 if reduction == "mean" else 0)
        if found is None:
            return general(input, target, weight, size_average, ignore_index, reduce, reduction, label_smoothing)       # it says what is wrong
        loss, logp, count = found
        if not input._wants or not _STATE["grad"]:
            return _wrap(loss)

        def back(g):
            if _STATE["grad"]:
                return _again(lambda a: general(a, target, None, None, ignore_index, None, reduction), (input,), g)
            scale = g._a.item()
            return (_wrap(_cross_entropy_back(logp, t, ignore_index, scale / count if reduction == "mean" and count else scale)),)
        return _made(loss, "NllLossBackward0", (input,), back, (input,))
    return fn


def layer_norm(general):
    def fn(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        a = input._a
        if not (a.dtype in _FLOATS and a.ndim >= 2 and len(normalized_shape) == 1 and normalized_shape[0] == a.shape[-1] and a.size
                and (weight is None or weight._a.dtype is a.dtype and weight._a.shape == a.shape[-1:]) and (bias is None or bias._a.dtype is a.dtype and bias._a.shape == a.shape[-1:])):
            return general(input, normalized_shape, weight, bias, eps)
        x, n = _ordered(a), a.shape[-1]
        w, b = None if weight is None else _ordered(weight._a), None if bias is None else _ordered(bias._a)
        made, mean, spread = _layer_norm(x, n, w, b, float(eps))
        if not _STATE["grad"]:
            return _wrap(made)

        def back(g):
            if _STATE["grad"]:
                return _again(lambda t, u, v: general(t, normalized_shape, u, v, eps), (input, weight, bias), g)
            return [a if a is None else _wrap(a) for a in _layer_norm_back(_ordered(g._a), x, n, w, b, mean, spread)]
        return _made(made, "NativeLayerNormBackward0", (input, _t._NOTHING if weight is None else weight, _t._NOTHING if bias is None else bias), back, (input,) if weight is None else (input, weight))
    return fn


# ---- optimizers ---------------------------------------------------------------------------------

def _usual(*tensors):
    """All float32 or all float64, with their numbers in order."""
    d = tensors[0]._a.dtype
    for t in tensors:
        a = t._a
        if a.dtype is not d or not _in_order(a):
            return False
    return d in _FLOATS


def _number(x):
    return x.item() if isinstance(x, Tensor) else x


def adam_step(general):
    """Adam's and AdamW's step for one parameter: everything in one pass over it."""
    def fn(self, p, grad, group):
        if not _usual(p, grad) or grad._a.shape != p._a.shape:
            return general(self, p, grad, group)
        lr, (beta1, beta2), decay = _number(group["lr"]), map(_number, group["betas"]), group["weight_decay"]
        state = self._started(p, "exp_avg", "exp_avg_sq", *(["max_exp_avg_sq"] if group["amsgrad"] else []))
        mean, square, top = state["exp_avg"], state["exp_avg_sq"], state["max_exp_avg_sq"] if group["amsgrad"] else None
        if not _usual(p, mean, square) or top is not None and not _usual(p, top):
            return general(self, p, grad, group)
        count = state["step"]
        count._a[...] = step = count._a.item() + 1
        coupled = group["decoupled_weight_decay"]
        told = _struct.pack("<8fi" if p._a.dtype is _F4 else "<8dq", 1 - lr * decay if coupled else 1.0, 0.0 if coupled else decay, 1 - beta1, beta2, 1 - beta2, (1 - beta2 ** step) ** 0.5, group["eps"],
                            -(lr / (1 - beta1 ** step)), 0)
        _adam(p._a, grad._a, mean._a, square._a, None if top is None else top._a, told)
        p._version[0] += 1
    return fn


def sgd_step(general):
    def fn(self, p, grad, group):
        if not _usual(p, grad) or grad._a.shape != p._a.shape:
            return general(self, p, grad, group)
        momentum, buf, flags = group["momentum"], None, 0
        if momentum != 0:
            state = self.state[p]
            buf = state.get("momentum_buffer")
            if buf is None:
                buf, flags = _wrap(_np._new(p._a.shape, p._a.dtype)), 4
                state["momentum_buffer"] = buf
            elif not _usual(p, buf):
                return general(self, p, grad, group)
        told = _struct.pack("<4fi" if p._a.dtype is _F4 else "<4dq", group["weight_decay"], momentum, 1 - group["dampening"], -_number(group["lr"]), flags | (2 if group["nesterov"] else 0))
        _sgd(p._a, grad._a, None if buf is None else buf._a, told)
        p._version[0] += 1
    return fn


def install_optimizers(optim):
    optim.Adam._update = adam_step(optim.Adam._update)
    optim.SGD._update = sgd_step(optim.SGD._update)


def install(functional):
    """Puts the functions here in the place of the general ones in nn.functional."""
    for name, make in (("linear", linear), ("scaled_dot_product_attention", attention), ("embedding", embedding), ("gelu", gelu), ("silu", silu),
                       ("layer_norm", layer_norm), ("relu", relu), ("cross_entropy", cross_entropy),
                       ("softmax", _soft("softmax")), ("log_softmax", _soft("log_softmax"))):
        general = getattr(functional, name)
        fn = make(general)
        fn.__name__, fn.__doc__, fn.__wrapped__ = name, general.__doc__, general
        setattr(functional, name, fn)
