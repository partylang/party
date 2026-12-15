"""party.torch.nn: modules that find their own parameters, as PyTorch's do."""
import math

from .. import Tensor, _core, _unsupported
from . import functional


class Parameter(Tensor):
    """A tensor that a module learns."""
    __slots__ = ()

    def __init__(self, data):
        handle = data._h
        _core.keep(handle)          # this object and `data` both let go of it in time
        _core.set_needs(handle, True)
        super().__init__(handle)


class Module:
    def __init__(self):
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name, value):
        if "_parameters" not in self.__dict__:
            raise AttributeError("cannot assign to a module before Module.__init__() has run")
        for kind in (self._parameters, self._buffers, self._modules):
            kind.pop(name, None)
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def register_buffer(self, name, tensor):
        object.__setattr__(self, name, tensor)
        self._buffers[name] = tensor

    def register_parameter(self, name, parameter):
        setattr(self, name, parameter)

    def named_parameters(self, prefix=""):
        for name, p in self._parameters.items():
            yield prefix + name, p
        for name, m in self._modules.items():
            yield from m.named_parameters(prefix + name + ".")

    def parameters(self):
        for _, p in self.named_parameters():
            yield p

    def children(self):
        return iter(self._modules.values())

    def modules(self):
        yield self
        for m in self._modules.values():
            yield from m.modules()

    def state_dict(self):
        out = {name: p.detach() for name, p in self.named_parameters()}
        for name, b in self._buffers.items():
            out[name] = b
        return out

    def load_state_dict(self, state):
        """Takes the numbers for each parameter: tensors, or nested lists."""
        for name, p in self.named_parameters():
            if name not in state:
                raise KeyError(f"missing key in state_dict: {name}")
            value = state[name]
            numbers = _core.data_of(value._h) if isinstance(value, Tensor) else _flatten(value)
            _core.set_data(p._h, numbers)

    def zero_grad(self):
        _core.zero_grad([p._h for p in self.parameters()])

    def train(self, mode=True):
        for m in self.modules():
            object.__setattr__(m, "training", mode)
        return self

    def eval(self):
        return self.train(False)

    def to(self, *args, **kwargs):
        return self

    double = float = cpu = to

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__} has no forward()")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


def _flatten(value):
    if isinstance(value, (list, tuple)):
        out = []
        for part in value:
            out += _flatten(part)
        return out
    return [float(value)]


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        bound = 1.0 / math.sqrt(in_features)
        self.weight = Parameter(Tensor(_core.uniform([out_features, in_features], -bound, bound, True)))
        self.bias = Parameter(Tensor(_core.uniform([out_features], -bound, bound, True))) if bias else None

    def forward(self, x):
        return Tensor(_core.linear(x._h, self.weight._h, self.bias._h if self.bias is not None else -1))


class LayerNorm(Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        if not isinstance(normalized_shape, int):
            if len(normalized_shape) != 1:
                raise _unsupported("LayerNorm over more than the last dimension")
            normalized_shape = normalized_shape[0]
        self.eps = eps
        self.weight = Parameter(Tensor(_core.full([normalized_shape], 1.0, True)))
        self.bias = Parameter(Tensor(_core.full([normalized_shape], 0.0, True)))

    def forward(self, x):
        return Tensor(_core.layer_norm(x._h, self.weight._h, self.bias._h, self.eps))


class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.weight = Parameter(Tensor(_core.normal([num_embeddings, embedding_dim], 1.0, True)))

    def forward(self, index):
        return Tensor(_core.embedding(self.weight._h, index._h))


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Softmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.softmax(self.dim)


class CrossEntropyLoss(Module):
    def forward(self, logits, targets):
        return functional.cross_entropy(logits, targets)


class ModuleList(Module):
    def __init__(self, modules=()):
        super().__init__()
        for m in modules:
            self.append(m)

    def append(self, module):
        setattr(self, str(len(self._modules)), module)
        return self

    def __iter__(self):
        return iter(self._modules.values())

    def __len__(self):
        return len(self._modules)

    def __getitem__(self, index):
        return list(self._modules.values())[index]


class Sequential(ModuleList):
    def __init__(self, *modules):
        super().__init__(modules)

    def forward(self, x):
        for m in self:
            x = m(x)
        return x
