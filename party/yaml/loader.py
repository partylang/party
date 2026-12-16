"""All the steps from a text to objects, in one class for each kind of trust."""
from .composer import *        # noqa: F403
from .constructor import *     # noqa: F403
from .parser import *          # noqa: F403
from .reader import *          # noqa: F403
from .resolver import *        # noqa: F403
from .scanner import *         # noqa: F403

__all__ = ["BaseLoader", "FullLoader", "SafeLoader", "Loader", "UnsafeLoader"]


def _begin(self, stream, constructor, resolver):
    Reader.__init__(self, stream)
    Scanner.__init__(self)
    Parser.__init__(self)
    Composer.__init__(self)
    constructor.__init__(self)
    resolver.__init__(self)


class BaseLoader(Reader, Scanner, Parser, Composer, BaseConstructor, BaseResolver):
    """Everything is text, a list or a dict."""

    def __init__(self, stream):
        _begin(self, stream, BaseConstructor, BaseResolver)


class FullLoader(Reader, Scanner, Parser, Composer, FullConstructor, Resolver):
    def __init__(self, stream):
        _begin(self, stream, FullConstructor, Resolver)


class SafeLoader(Reader, Scanner, Parser, Composer, SafeConstructor, Resolver):
    def __init__(self, stream):
        _begin(self, stream, SafeConstructor, Resolver)


class Loader(Reader, Scanner, Parser, Composer, Constructor, Resolver):
    def __init__(self, stream):
        _begin(self, stream, Constructor, Resolver)


class UnsafeLoader(Reader, Scanner, Parser, Composer, Constructor, Resolver):
    """The same as Loader, with a name that says what it is."""

    def __init__(self, stream):
        _begin(self, stream, Constructor, Resolver)
