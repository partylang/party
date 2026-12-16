"""All the steps from objects to a text in one class."""
from .emitter import *         # noqa: F403
from .representer import *     # noqa: F403
from .resolver import *        # noqa: F403
from .serializer import *      # noqa: F403

__all__ = ["BaseDumper", "SafeDumper", "Dumper"]


class _Options:
    """The options of all dumpers; each part takes its own."""

    _representer, _resolver = Representer, Resolver

    def __init__(self, stream, default_style=None, default_flow_style=False, canonical=None, indent=None, width=None, allow_unicode=None, line_break=None,
                 encoding=None, explicit_start=None, explicit_end=None, version=None, tags=None, sort_keys=True):
        Emitter.__init__(self, stream, canonical=canonical, indent=indent, width=width, allow_unicode=allow_unicode, line_break=line_break)
        Serializer.__init__(self, encoding=encoding, explicit_start=explicit_start, explicit_end=explicit_end, version=version, tags=tags)
        self._representer.__init__(self, default_style=default_style, default_flow_style=default_flow_style, sort_keys=sort_keys)
        self._resolver.__init__(self)


class BaseDumper(Emitter, Serializer, BaseRepresenter, BaseResolver):
    __init__ = _Options.__init__
    _representer, _resolver = BaseRepresenter, BaseResolver


class SafeDumper(Emitter, Serializer, SafeRepresenter, Resolver):
    __init__ = _Options.__init__
    _representer, _resolver = SafeRepresenter, Resolver


class Dumper(Emitter, Serializer, Representer, Resolver):
    __init__ = _Options.__init__
    _representer, _resolver = Representer, Resolver
