"""party.torch.utils: torch.utils.data."""
import sys as _sys

from . import _data as data

_sys.modules[__name__ + ".data"] = data
