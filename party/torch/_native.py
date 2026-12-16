"""The operations whose usual case is native: what Python sees is party.numpy's Operation type (_front.py,
"the tensor of party.torch"), which does the operation itself when nothing is recorded and the
arguments are the plain ones, and calls the Python function it stands in front of for the rest.
"""
from . import _ops, _tensor as _t
from ._tensor import Tensor

_op = _t._np._o_op

# the numbers _front.py knows them by
_MAKE = {"zeros": 1, "ones": 2, "empty": 3, "arange": 4, "tensor": 5}
_BOTH = {"exp": 10, "expm1": 11, "log": 12, "log2": 13, "log10": 14, "log1p": 15, "sin": 16, "cos": 17, "tan": 18, "asin": 19, "acos": 20, "atan": 21,
         "tanh": 24, "erf": 26, "erfc": 27, "sigmoid": 29, "neg": 31, "negative": 31, "abs": 32, "absolute": 32, "sqrt": 33,
         "sum": 40, "mean": 41, "max": 42, "min": 43, "any": 44, "all": 45, "argmax": 46, "argmin": 47,
         "reshape": 60, "unsqueeze": 61, "squeeze": 62, "t": 63, "flatten": 64, "permute": 65,
         "var": 48, "std": 49, "gather": 50, "equal": 51, "cumsum": 52, "clamp": 53, "clip": 53, "masked_fill": 54, "split": 56, "chunk": 57, "unbind": 58,
         "softmax": 90, "clone": 91, "pow": 92, "relu": 93, "norm": 94, "flip": 98, "prod": 99, "mm": 95, "bmm": 96, "matmul": 97,
         "add": 101, "sub": 102, "mul": 103, "div": 104, "true_divide": 104, "divide": 104, "multiply": 103, "subtract": 102, "maximum": 108, "minimum": 109,
         "lt": 200, "le": 201, "eq": 202, "ne": 203, "gt": 204, "ge": 205}
_METHODS = {"to": 55, "item": 59, "uniform_": 77, "normal_": 78, "bernoulli_": 79, "expand": 66, "add_": 71, "sub_": 72, "mul_": 73, "div_": 74, "zero_": 75, "copy_": 76,
            "__iadd__": 71, "__isub__": 72, "__imul__": 73, "__itruediv__": 74, "__pow__": 92, "__neg__": 31, "__abs__": 32}
_FUNCTIONS = {"cat": 80, "concat": 80, "concatenate": 80, "stack": 81}


# ---- the same, recorded ---------------------------------------------------------------------------
# What comes here is being recorded (or is unusual): the operation itself is native again, and the
# function for its gradient is made here, without the questions the general way has to ask.

_made, _raw = _t._made, lambda code: _op(code, None)
_NOTHING = _t._NOTHING
_TENSORS = (Tensor, _t.Parameter)


def _two(code, node, plan):
    """An operation of two tensors of one shape and dtype, or of a tensor and a number."""
    raw = _raw(code)

    def make(general):
        def fn(input, other, *, out=None, **more):
            if out is None and not more and type(input) in _TENSORS:
                made = raw(input, other)
                if made is not None:
                    both = type(other) in _TENSORS
                    if not both or input._a.shape == other._a.shape:
                        return plan(made._a, node, input, other, both)
            return general(input, other, out=out, **more) if out is not None or more else general(input, other)
        return fn
    return make


def _add(a, node, x, y, both):
    return _made(a, node, (x, y), lambda g: (g, g)) if both else _made(a, node, (x, _NOTHING), lambda g: (g, None))


def _sub(a, node, x, y, both):
    if not both:
        return _made(a, node, (x, _NOTHING), lambda g: (g, None))
    return _made(a, node, (x, y), (lambda g: (g, -g)) if y._wants else (lambda g: (g, None)))


def _mul(a, node, x, y, both):
    if not both:
        return _made(a, node, (x, _NOTHING), lambda g: (g * _t._conj_of(y), None))
    if x._wants:
        if y._wants:
            return _made(a, node, (x, y), lambda g: (g * _t._conj_of(y), g * _t._conj_of(x)), (x, y))
        return _made(a, node, (x, y), lambda g: (g * _t._conj_of(y), None), (y,))
    return _made(a, node, (x, y), lambda g: (None, g * _t._conj_of(x)), (x,))


def _div(a, node, x, y, both):
    if not both:
        return _made(a, node, (x, _NOTHING), lambda g: (g / _t._conj_of(y), None))
    if y._wants:
        wants = x._wants
        return _made(a, node, (x, y), lambda g: (g / _t._conj_of(y) if wants else None, -g * _t._conj_of((x / y) / y)), (x, y))
    return _made(a, node, (x, y), lambda g: (g / _t._conj_of(y), None), (y,))


def _window(code, node, undo):
    """Another window on a tensor's memory; `undo(shape)` is the function for its gradient."""
    raw = _raw(code)

    def make(general):
        def fn(input, *args, **more):
            if not more and type(input) in _TENSORS:
                made = raw(input, *args)
                if made is not None and made is not input:
                    return _made(made._a, node, (input,), undo(input._a.shape), view=input)
            return general(input, *args, **more)
        return fn
    return make


def _reshaped(shape):
    return lambda g: (g.reshape(shape),)


def _joined(code, node):
    raw = _raw(code)

    def make(general):
        def fn(tensors, dim=0, **more):
            if not more and type(tensors) in (list, tuple):
                made = raw(tensors, dim)
                if made is not None:
                    tensors = tuple(tensors)
                    a = made._a
                    d = dim if dim >= 0 else dim + a.ndim
                    if code == 81:
                        back = lambda g: g.unbind(d)
                    else:
                        back = lambda g: [g.narrow(d, at, n) for at, n in ends]
                        ends, at = [], 0
                        for t in tensors:
                            n = t._a.shape[d]
                            ends.append((at, n))
                            at += n
                    return _made(a, node, tensors, back)
            return general(tensors, dim, **more)
        return fn
    return make


def _best(code, node):
    raw = _raw(code)

    def make(general):
        def fn(input, *args, **more):
            if not args and not more and type(input) in _TENSORS:
                made = raw(input)
                if made is not None:
                    return _ops._even(input, made._a, tuple(range(input._a.ndim)), False, node)
            return general(input, *args, **more)
        return fn
    return make


def _mean(general):
    raw = _raw(41)

    def fn(input, *args, **more):
        if not args and not more and type(input) in _TENSORS:
            made = raw(input)
            if made is not None:
                shape, count = input._a.shape, input._a.size
                return _made(made._a, "MeanBackward0", (input,), lambda g: (g.expand(shape) / count,))
        return general(input, *args, **more)
    return fn


def _gather(general):
    raw = _raw(50)

    def fn(input, dim, index, **more):
        if not more and type(input) in _TENSORS:
            made = raw(input, dim, index)
            if made is not None:
                shape = input._a.shape
                d = dim if dim >= 0 else dim + len(shape)

                def back(g):
                    places = _ops._gather_places(shape, d, index._a)
                    return _ops._add_at(g, shape, places.reshape(g._a.shape)),
                return _made(made._a, "GatherBackward0", (input,), back, (index,))
        return general(input, dim, index, **more)
    return fn


def _pow(general):
    raw, cube = _raw(92), _raw(103)

    def fn(input, exponent, **more):
        if not more and type(input) in _TENSORS and type(exponent) is int and (exponent == 2 or exponent == 3) and input._a.dtype.kind == "f":
            made = cube(input, input)
            if made is not None:
                if exponent == 3:
                    made = cube(made, input)
                    return _made(made._a, "PowBackward0", (input,), lambda g: (g * (3 * input ** 2),), (input,))
                return _made(made._a, "PowBackward0", (input,), lambda g: (g * (2 * input),), (input,))
        return general(input, exponent, **more)
    return fn


def _mse_loss(general):
    """The mean or sum of the squared differences: PyTorch's own steps, there and back."""
    minus, times, total, mean = _raw(102), _raw(103), _raw(40), _raw(41)

    def fn(input, target, size_average=None, reduce=None, reduction="mean", weight=None):
        if size_average is None and reduce is None and weight is None and type(input) in _TENSORS and type(target) in _TENSORS and input._a.shape == target._a.shape and (reduction == "mean" or reduction == "sum"):
            apart = minus(input, target)
            if apart is not None and apart._a.ndim:
                made = (mean if reduction == "mean" else total)(times(apart, apart))
                if made is not None:
                    by = 2.0 / input._a.size if reduction == "mean" else 2.0
                    wx, wy = input._wants, target._wants

                    def back(g):
                        if _t._STATE["grad"]:       # to be differentiated again
                            d = input - target
                        else:
                            d = minus(input, target)
                        d = d * by * g
                        return d if wx else None, -d if wy else None
                    return _made(made._a, "MseLossBackward0", (input, target), back, (input, target))
        return general(input, target, size_average, reduce, reduction, weight)
    return fn


_RECORDED = {"add": _two(101, "AddBackward0", _add), "sub": _two(102, "SubBackward0", _sub), "mul": _two(103, "MulBackward0", _mul), "div": _two(104, "DivBackward0", _div),
             "reshape": _window(60, "ViewBackward0", _reshaped), "unsqueeze": _window(61, "UnsqueezeBackward0", _reshaped), "flatten": _window(64, "ViewBackward0", _reshaped),
             "t": _window(63, "TBackward0", lambda shape: lambda g: (g.t(),)),
             "cat": _joined(80, "CatBackward0"), "stack": _joined(81, "StackBackward0"), "max": _best(42, "MaxBackward1"), "min": _best(43, "MinBackward1"),
             "mean": _mean, "gather": _gather, "pow": _pow}
_SAME = {"true_divide": "div", "divide": "div", "multiply": "mul", "subtract": "sub", "concat": "cat", "concatenate": "cat"}


def _record(name, general):
    make = _RECORDED.get(_SAME.get(name, name))
    if make is None:
        return general
    fn = make(general)
    fn.__name__, fn.__doc__ = name, general.__doc__
    return fn


def install(package, functional):
    kinds = {d.np._t: d for d in _t._DTYPES.values()}
    _t._np._o_usual(package._state, tuple(kinds.get(k) for k in range(16)))
    for name, code in (_MAKE | _BOTH | _FUNCTIONS).items():
        setattr(package, name, _op(code, _record(name, getattr(package, name))))
    for name, code in (_BOTH | _METHODS).items():
        setattr(Tensor, name, _op(code, _record("pow" if name == "__pow__" else name, getattr(Tensor, name))))
    functional.softmax = _op(90, functional.softmax)
    functional.relu = _op(93, functional.relu)
    functional.mse_loss = _mse_loss(functional.mse_loss)
    for number, name in ((1, "add"), (2, "sub"), (3, "mul"), (4, "div")):      # for + - * /, which the tensor's type does itself
        _t._OPERATORS[number] = _record(name, _t._OPERATORS[number])
