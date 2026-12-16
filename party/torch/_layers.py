"""Convolutions, pooling, batch norm and the recurrent layers, each as one native loop with its gradient
(party/numpy/_front.conv.s). As in _fast.py: what is given has to be the usual, float32 above
all; the general function does the rest, and a gradient that is itself to be differentiated.
"""
from .. import numpy as _np
from . import _tensor as _t
from ._fast import _again, _in_order, _ordered
from ._tensor import Tensor, _made, _wrap

_F4, _I8 = _np.dtype("float32"), _np.dtype("int64")
_STATE, _NOTHING, _net, _new = _t._STATE, _t._NOTHING, _t._net, _np._new
(_CONV, _CONV_BACK, _TURNED, _NORM, _NORM_BACK, _MAX, _MAX_BACK, _AVG, _AVG_BACK, _MEAN, _MEAN_BACK,
 _LSTM, _LSTM_BACK, _GRU, _GRU_BACK, _TANH, _TANH_BACK, _RELU, _RELU_BACK) = _np._net_loops()
_threads = [1]          # how many threads PyTorch would have: torch.set_num_threads sets it


def _pair(x):
    """Two whole numbers, or None."""
    if type(x) is int:
        return x, x
    if isinstance(x, (tuple, list)) and len(x) == 2 and type(x[0]) is int and type(x[1]) is int:
        return tuple(x)
    if isinstance(x, (tuple, list)) and len(x) == 1 and type(x[0]) is int:
        return x[0], x[0]
    return None


def _usual(*tensors):
    for t in tensors:
        if t is not None and (not isinstance(t, Tensor) or t._a.dtype is not _F4 or not t._a.size):
            return False
    return True


def _linked(grads, inputs):
    """Gradients that are to be differentiated again: PyTorch's know of every input, also of those they do
    not depend on, which get zeros."""
    wanted = tuple(t for t in inputs if t is not None and t._wants)
    if not wanted:
        return grads
    return [g if g is None or g._wants else _made(g._a, "AliasBackward0", wanted, lambda h: [_t.zeros_like(t) for t in wanted]) for g in grads]


# ---- convolutions ----------------------------------------------------------------------------------

def _line(x):
    """For a convolution in one dimension: (1, n) for n."""
    if isinstance(x, (tuple, list)) and len(x) == 1:
        x = x[0]
    return x if type(x) is int else None


def conv(n):
    def make(general):
        def fn(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
            if _usual(input, weight, bias) and input._a.ndim == n + 2 and weight._a.ndim == n + 2 and type(groups) is int and groups > 0:
                if n == 2:
                    s, p, d = _pair(stride), _pair(padding), _pair(dilation)
                else:
                    s, p, d = _line(stride), _line(padding), _line(dilation)
                    s, p, d = None if s is None else (1, s), None if p is None else (0, p), None if d is None else (1, d)
                if s and p and d and min(s) > 0 and min(p) >= 0 and min(d) > 0:
                    made = _convolved(general, input, weight, bias, s, p, d, groups, (stride, padding, dilation, groups), n)
                    if made is not None:
                        return made
            return general(input, weight, bias, stride, padding, dilation, groups)
        return fn
    return make


def _convolved(general, input, weight, bias, s, p, d, groups, asked, n):
    x, w = input._a, weight._a
    N, C = x.shape[:2]
    M, each = w.shape[:2]
    (H, W), (KH, KW) = (x.shape[2:], w.shape[2:]) if n == 2 else ((1, x.shape[2]), (1, w.shape[2]))
    if C != each * groups or M % groups or bias is not None and bias._a.shape != (M,):
        return None
    OH, OW = (H + 2 * p[0] - d[0] * (KH - 1) - 1) // s[0] + 1, (W + 2 * p[1] - d[1] * (KW - 1) - 1) // s[1] + 1
    if OH < 1 or OW < 1:
        return None
    x, w, b = _ordered(x), _ordered(w), None if bias is None else _ordered(bias._a)
    y = _new((N, M, OH, OW) if n == 2 else (N, M, OW), _F4)
    sizes = (N, C, H, W, M, OH, OW, KH, KW, *s, *p, *d, groups)
    _net(_CONV, x, w, b, y, *sizes, 0, 0, 0)
    if not _STATE["grad"]:
        return _wrap(y)

    def back(g):
        if _STATE["grad"]:
            return _linked(_again(lambda i, w, b=None: general(i, w, b, *asked), (input, weight) if bias is None else (input, weight, bias), g), (input, weight)) + [None] * (bias is None)
        gx = _new(x.shape, _F4) if input._wants else None
        gw = _new(w.shape, _F4) if weight._wants else None
        gb = _new(b.shape, _F4) if bias is not None and bias._wants else None
        _net(_CONV_BACK, x, w, None, _ordered(g._a), *sizes, gx, gw, gb)
        return [None if a is None else _wrap(a) for a in (gx, gw, gb)]
    return _made(y, "ConvolutionBackward0", (input, weight, _NOTHING if bias is None else bias), back, (input, weight))


def conv_transpose2d(general):
    def fn(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
        s, p, q, d = _pair(stride), _pair(padding), _pair(output_padding), _pair(dilation)
        if not (_usual(input, weight, bias) and input._a.ndim == 4 and weight._a.ndim == 4 and type(groups) is int and groups > 0
                and s and p and q and d and min(s) > 0 and min(p) >= 0 and min(q) >= 0 and min(d) > 0
                and all(a < max(b, c) and (a == 0 or b > 1) for a, b, c in zip(q, s, d))):      # (stride 1 leaves the last columns unwritten)
            return general(input, weight, bias, stride, padding, output_padding, groups, dilation)
        x, w = input._a, weight._a
        N, M, OH, OW = x.shape
        Mw, each, KH, KW = w.shape
        C = each * groups
        H, W = ((a - 1) * i - 2 * j + k * (l - 1) + m + 1 for a, i, j, k, l, m in zip((OH, OW), s, p, d, (KH, KW), q))
        if M != Mw or M % groups or H < 1 or W < 1 or bias is not None and bias._a.shape != (C,):
            return general(input, weight, bias, stride, padding, output_padding, groups, dilation)
        x, w, b = _ordered(x), _ordered(w), None if bias is None else _ordered(bias._a)
        made = _new((N, C, H, W), _F4)
        sizes = (N, C, H, W, M, OH, OW, KH, KW, *s, *p, *d, groups)
        _net(_TURNED, None, w, b, x, *sizes, made, 0, 0)
        if not _STATE["grad"]:
            return _wrap(made)

        def back(g):
            if _STATE["grad"]:
                return _linked(_again(lambda i, w, b=None: general(i, w, b, stride, padding, output_padding, groups, dilation),
                                      (input, weight) if bias is None else (input, weight, bias), g), (input, weight)) + [None] * (bias is None)
            a = _ordered(g._a)
            gx = gw = gb = None
            if input._wants:
                gx = _new(x.shape, _F4)
                _net(_CONV, a, w, None, gx, *sizes, 0, 0, 0)
            if weight._wants:
                gw = _new(w.shape, _F4)
                _net(_CONV_BACK, a, w, None, x, *sizes, None, gw, None)
            if bias is not None and bias._wants:
                gb = _wrap(a).sum((0, 2, 3))._a
            return [None if a is None else _wrap(a) for a in (gx, gw, gb)]
        return _made(made, "ConvolutionBackward0", (input, weight, _NOTHING if bias is None else bias), back, (input, weight))
    return fn


# ---- batch norm ------------------------------------------------------------------------------------

def batch_norm(general):
    def fn(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5):
        measured = training or running_mean is None
        if not (_usual(input, running_mean, running_var, weight, bias) and input._a.ndim >= 2 and eps > 0 and type(momentum) in (int, float)
                and (running_mean is None) == (running_var is None) and (training or running_mean is not None)
                and (not training or input._a.size > input._a.shape[1])
                and all(t is None or t._a.shape == (input._a.shape[1],) and _in_order(t._a) for t in (running_mean, running_var, weight, bias))):
            return general(input, running_mean, running_var, weight, bias, training, momentum, eps)
        x = _ordered(input._a)
        N, C = x.shape[:2]
        w, b, m, v = (None if t is None else t._a for t in (weight, bias, running_mean, running_var))
        y = _new(x.shape, _F4)
        mean, over = (_new((C,), _F4), _new((C,), _F4)) if measured else (None, None)
        fields = (N, C, x.size // (N * C), w, b, m, v, float(momentum), float(eps), 1 if measured else 0, mean, over, _threads[0])
        _net(_NORM, x, y, *fields, 0, 0, 0, 0)
        if training and m is not None:
            running_mean._version[0] += 1
            running_var._version[0] += 1
        if not _STATE["grad"]:
            return _wrap(y)

        def back(g):
            given = [t for t in (input, weight, bias) if t is not None]
            if _STATE["grad"]:
                told = iter(_linked(_again(lambda *t: general(t[0], *((None, None) if measured else (running_mean, running_var)), *_filled(t[1:], weight, bias), measured, momentum, eps), given, g), (input, weight) if measured or x.ndim == 2 else ()))
                return [None if t is None else next(told) for t in (input, weight, bias)]
            gx = _new(x.shape, _F4)
            gw = None if w is None or not weight._wants else _new((C,), _F4)
            gb = None if b is None or not bias._wants else _new((C,), _F4)
            _net(_NORM_BACK, x, y, *fields, _ordered(g._a), gx, gw, gb)
            return [None if a is None else _wrap(a) for a in (gx, gw, gb)]
        return _made(y, "NativeBatchNormBackward0", tuple(_NOTHING if t is None else t for t in (input, weight, bias)), back,
                     tuple(t for t in (input, weight) if t is not None) + (() if measured else (running_mean, running_var)))
    return fn


def _filled(given, *slots):
    given = iter(given)
    return [None if s is None else next(given) for s in slots]


# ---- pooling ---------------------------------------------------------------------------------------

def _pool_sizes(functional, input, kernel_size, stride, padding, dilation, ceil_mode, name):
    """The sizes of a pooling as the loops take them, or None."""
    if not (_usual(input) and input._a.ndim == 4):
        return None
    kernel, stride, padding, dilation, counts = functional._pool_plan(input, kernel_size, stride, padding, dilation, ceil_mode, 2, name)
    return (*input._a.shape, *counts, *kernel, *stride, *padding, *dilation)


def max_pool2d(functional, both):
    def make(general):
        def fn(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
            sizes = _pool_sizes(functional, input, kernel_size, stride, padding, dilation, ceil_mode, "max_pool2d") if isinstance(input, Tensor) else None
            if sizes is None:
                return general(input, kernel_size, stride, padding, dilation, ceil_mode, return_indices)
            x = _ordered(input._a)
            shape = (*sizes[:2], *sizes[4:6])
            y, asked = _new(shape, _F4), both or return_indices
            recorded = _STATE["grad"] and input._wants
            places = _new(shape, _I8) if asked or recorded else None
            _net(_MAX, x, y, places, *sizes, 0, 0, 0)

            def back(g):
                if _STATE["grad"]:
                    return _linked(_again(lambda i: functional._max_pool(i, kernel_size, stride, padding, dilation, ceil_mode, 2)[0], (input,), g), (input,))
                gx = _new(x.shape, _F4)
                _net(_MAX_BACK, None, _ordered(g._a), places, *sizes, 0, 0, gx)
                return _wrap(gx),
            made = _made(y, "MaxPool2DWithIndicesBackward0", (input,), back) if recorded else _wrap(y)
            return (made, _wrap(places)) if asked else made
        return fn
    return make


def avg_pool2d(functional):
    def make(general):
        def fn(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None):
            sizes = None
            if isinstance(input, Tensor) and divisor_override != 0:
                sizes = _pool_sizes(functional, input, kernel_size, stride, padding, 1, ceil_mode, "avg_pool2d")
            if sizes is None:
                return general(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
            x = _ordered(input._a)
            y = _new((*sizes[:2], *sizes[4:6]), _F4)
            more = 1 if count_include_pad else 0, divisor_override or 0
            _net(_AVG, x, y, None, *sizes, *more, 0)
            if not (_STATE["grad"] and input._wants):
                return _wrap(y)

            def back(g):
                if _STATE["grad"]:
                    return _linked(_again(lambda i: general(i, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override), (input,), g), (input,))
                gx = _new(x.shape, _F4)
                _net(_AVG_BACK, None, _ordered(g._a), None, *sizes, *more, gx)
                return _wrap(gx),
            return _made(y, "AvgPool2DBackward0", (input,), back)
        return fn
    return make


def adaptive_avg_pool2d(general):
    def fn(input, output_size):
        if not (output_size in (1, (1, 1), [1, 1]) and _usual(input) and input._a.ndim == 4):
            return general(input, output_size)
        x = _ordered(input._a)
        y = _new((*x.shape[:2], 1, 1), _F4)
        _net(_MEAN, x, y, None, *x.shape, *(0,) * 13)
        if not (_STATE["grad"] and input._wants):
            return _wrap(y)

        def back(g):
            if _STATE["grad"]:
                return _again(lambda i: general(i, output_size), (input,), g)
            gx = _new(x.shape, _F4)
            _net(_MEAN_BACK, None, _ordered(g._a), None, *x.shape, *(0,) * 12, gx)
            return _wrap(gx),
        return _made(y, "MeanBackward1", (input,), back)
    return fn


# ---- recurrent layers -------------------------------------------------------------------------------

_KINDS = {"LSTM": (_LSTM, _LSTM_BACK, 6, "LstmBackward0"), "GRU": (_GRU, _GRU_BACK, 4, "GruBackward0"),
          "RNN_TANH": (_TANH, _TANH_BACK, 1, "RnnTanhBackward0"), "RNN_RELU": (_RELU, _RELU_BACK, 1, "RnnReluBackward0")}


def recurrent(general):
    """One layer in one direction, in the place of RNNBase._run_one."""
    def fn(self, data, states, reaching, place, backwards):
        weights = [getattr(self, name) for name in self._all_weights[place]]
        if reaching is not None or self.proj_size or not _usual(data, *states, *weights) or data._a.ndim != 3:
            return general(self, data, states, reaching, place, backwards)
        late = not _in_order(data._a)           # PyTorch adds the input's bias last when the batch comes first (see linear in _fast.py)
        if backwards:
            data = data.flip(0)
        loop, loop_back, kept, name = _KINDS[self.mode]
        inputs = [data, *states, *weights]
        x, *first = (_ordered(t._a) for t in (data, *states))
        h0, c0 = first if len(first) == 2 else (first[0], None)
        w = [_ordered(t._a) for t in weights] + [None] * (4 - len(weights))
        given = [*w[:2], _np._f_address(w[2]) + 1, w[3]] if late and w[2] is not None else w        # (w keeps the numbers alive)
        T, B, size = x.shape
        H = h0.shape[-1]
        y, work = _new((T, B, H), _F4), _new((T * B * H * kept,), _F4)
        cn = None if c0 is None else _new((B, H), _F4)
        fields = (h0, c0, *given, T, B, size, H, work, cn)
        _net(loop, x, y, *fields, *(0,) * 10)
        told = []                       # the gradient of the last cell state, which comes by itself

        def back(g, held=w):            # (the fields have only the address of the bias)
            gc = told.pop() if told else None
            if _STATE["grad"]:
                return _steps_again(self, general, inputs, len(states), place, g, gc)
            made = [None if not t._wants else _new(t._a.shape, _F4) for t in inputs]
            gx, gh, *more = made
            gc0 = more.pop(0) if c0 is not None else None
            _net(loop_back, x, y, *fields, _ordered(g._a), None, None if gc is None else _ordered(gc._a), gx, gh, gc0, *more, *[None] * (4 - len(more)))
            return [None if a is None else _wrap(a) for a in made]
        output = _made(y, name, tuple(inputs), back, tuple(inputs))
        ends = [output[T - 1]]
        if cn is not None:
            def back_cell(g):
                told.append(g)
                return _wrap(_np.zeros((T, B, H), _F4)),        # so that the layer's turn comes, even when nothing else of it was used
            ends.append(_made(cn, name, (output,), back_cell))
        if backwards:
            output = output.flip(0)
        return output, ends
    return fn


def _steps_again(self, general, inputs, count, place, g, gc):
    """The gradients when they are to be differentiated themselves: step by step, with the tensors this
    layer was given in the place of its own weights."""
    names = self._all_weights[place]
    with _t.enable_grad():
        given = [_made(t._a, "AliasBackward0", (t,), lambda g: (g,)) if t._wants else t for t in inputs]
        layer = _Given(self.mode, names, dict(zip(names, given[1 + count:])))
        output, ends = general(layer, given[0], given[1:1 + count], None, place, False)
    wanted = [t for t in given if t._wants]
    found = iter(_t.grad([output] if gc is None else [output, ends[1]], wanted, [g] if gc is None else [g, gc], create_graph=True, allow_unused=True))
    return [next(found) if t._wants else None for t in given]


class _Given:
    """What _run_one asks of a layer, for one set of weights."""
    proj_size = 0

    def __init__(self, mode, names, weights):
        self.mode, self.bias, self._all_weights = mode, len(names) == 4, _Always(names)
        self.__dict__.update(weights)


class _Always:
    def __init__(self, names):
        self.names = names

    def __getitem__(self, place):
        return self.names


def install(functional, modules):
    for name, make in (("conv1d", conv(1)), ("conv2d", conv(2)), ("conv_transpose2d", conv_transpose2d), ("batch_norm", batch_norm),
                       ("max_pool2d", max_pool2d(functional, False)), ("max_pool2d_with_indices", max_pool2d(functional, True)),
                       ("avg_pool2d", avg_pool2d(functional)), ("adaptive_avg_pool2d", adaptive_avg_pool2d)):
        general = getattr(functional, name)
        fn = make(general)
        fn.__name__, fn.__doc__, fn.__wrapped__ = name, general.__doc__, general
        setattr(functional, name, fn)
    modules.RNNBase._run_one = recurrent(modules.RNNBase._run_one)
