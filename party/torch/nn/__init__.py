"""party.torch.nn: PyTorch's modules, on party.torch's tensors."""
import sys as _sys

from .. import _tensor
from .._tensor import Buffer, Parameter         # noqa: F401

_sys.modules[__package__.rpartition(".")[0]].nn = _sys.modules[__name__]       # the files below look here for Parameter
from .. import _fast
from . import _functional as functional

_fast.install(functional)
from . import _init as init
from . import _utils as utils
from . import _modules
from .. import _layers

_layers.install(functional, _modules)      # convolutions, pooling, batch norm and recurrent layers as native loops
from ._modules import *                          # noqa: F401,F403

# `import party.torch.nn.functional` and the like find them here
for _name, _module in (("functional", functional), ("init", init), ("utils", utils), ("modules", _modules)):
    _sys.modules[f"{__name__}.{_name}"] = _module
if hasattr(utils, "rnn"):
    _sys.modules[__name__ + ".utils.rnn"] = utils.rnn
del _name, _module
