"""party.torch.optim: PyTorch's optimizers and learning-rate schedules, on party.torch's tensors."""
import sys as _sys

from . import _fast, _optim
from . import _lr_scheduler as lr_scheduler
from ._optim import *                            # noqa: F401,F403

_sys.modules[__name__ + ".lr_scheduler"] = lr_scheduler
_fast.install_optimizers(_optim)
