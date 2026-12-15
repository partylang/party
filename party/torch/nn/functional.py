"""party.torch.nn.functional"""
from .. import Tensor, _core, _unsupported


def relu(x):
    return x.relu()


def softmax(x, dim=-1):
    return x.softmax(dim)


def linear(x, weight, bias=None):
    return Tensor(_core.linear(x._h, weight._h, bias._h if bias is not None else -1))


def layer_norm(x, normalized_shape, weight, bias, eps=1e-5):
    return Tensor(_core.layer_norm(x._h, weight._h, bias._h, eps))


def embedding(index, weight):
    return Tensor(_core.embedding(weight._h, index._h))


def cross_entropy(logits, targets):
    if logits.dim() != 2 or targets.dim() != 1:
        raise _unsupported("cross_entropy of anything but rows of scores and one class for each row")
    return Tensor(_core.cross_entropy(logits._h, targets._h))
