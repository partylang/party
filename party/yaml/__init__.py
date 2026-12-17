"""party.yaml: the YAML cup. PyYAML's interface and answers, much faster, without PyYAML.

    import party.yaml as yaml
    yaml.safe_load(text), yaml.safe_dump(data), yaml.load(text, Loader=yaml.FullLoader) ...
"""
import sys as _sys

if _sys.version_info < (3, 11):
    raise ImportError("party.yaml needs Python 3.11 or newer, and this is Python %d.%d. Apple's python3 is 3.9: install a newer one "
                      "from python.org or with `brew install python`. (The compiler itself runs on 3.9.)" % _sys.version_info[:2])

import io

from . import _quick, loader          # (yaml.loader; `loader` is also the name of an argument below)
from .error import *          # noqa: F401,F403
from .tokens import *         # noqa: F401,F403
from .events import *         # noqa: F401,F403
from .nodes import *          # noqa: F401,F403
from .loader import *         # noqa: F401,F403
from .dumper import *         # noqa: F401,F403
from .cyaml import *          # noqa: F401,F403

__version__ = "6.0.5+party"     # the PyYAML this follows (programs ask)
__with_libyaml__ = True         # whether the classes whose names begin with C are there


def warnings(settings=None):
    """Nothing: it is there for programs that still call it."""
    if settings is None:
        return {}


# ---- reading ----

def _each(stream, Loader, check, get):
    reader = Loader(stream)
    try:
        while getattr(reader, check)():
            yield getattr(reader, get)()
    finally:
        reader.dispose()


def scan(stream, Loader=Loader):
    """The tokens of a text, one after the other."""
    return _each(stream, Loader, "check_token", "get_token")


def parse(stream, Loader=Loader):
    """The events of a text, one after the other."""
    return _each(stream, Loader, "check_event", "get_event")


def compose(stream, Loader=Loader):
    """The only document of a text, as a tree of nodes."""
    reader = Loader(stream)
    try:
        return reader.get_single_node()
    finally:
        reader.dispose()


def compose_all(stream, Loader=Loader):
    """All documents of a text, as trees of nodes."""
    return _each(stream, Loader, "check_node", "get_node")


def load(stream, Loader):
    """The object that the only document of a text stands for."""
    got, stream = _quick.objects(stream, Loader)
    if got is not None and len(got) < 2:
        return got[0] if got else None
    reader = Loader(stream)
    try:
        return reader.get_single_data()
    finally:
        reader.dispose()


def load_all(stream, Loader):
    """The objects that the documents of a text stand for, one after the other."""
    got, stream = _quick.objects(stream, Loader, lazy=True)
    yield from _each(stream, Loader, "check_data", "get_data") if got is None else got


def full_load(stream):
    """load() with FullLoader: Python's own kinds of data too, but nothing known to be dangerous."""
    return load(stream, FullLoader)


def full_load_all(stream):
    """load_all() with FullLoader."""
    return load_all(stream, FullLoader)


def safe_load(stream):
    """load() with SafeLoader: only what YAML itself defines. For texts from anywhere."""
    return load(stream, SafeLoader)


def safe_load_all(stream):
    """load_all() with SafeLoader."""
    return load_all(stream, SafeLoader)


def unsafe_load(stream):
    """load() with UnsafeLoader: any object of any class. Only for texts you trust."""
    return load(stream, UnsafeLoader)


def unsafe_load_all(stream):
    """load_all() with UnsafeLoader."""
    return load_all(stream, UnsafeLoader)


# ---- writing ----

def _written(stream, encoding):
    """Where to write, and what gives the result at the end: nothing, if the caller has a stream."""
    if stream is not None:
        return stream, lambda: None
    stream = io.StringIO() if encoding is None else io.BytesIO()
    return stream, stream.getvalue


def emit(events, stream=None, Dumper=Dumper, canonical=None, indent=None, width=None, allow_unicode=None, line_break=None):
    """Writes events as a text; returns it if there is no stream."""
    stream, result = _written(stream, None)
    writer = Dumper(stream, canonical=canonical, indent=indent, width=width, allow_unicode=allow_unicode, line_break=line_break)
    try:
        for event in events:
            writer.emit(event)
    finally:
        writer.dispose()
    return result()


def _all(things, method, stream, Dumper, encoding, options):
    stream, result = _written(stream, encoding)
    writer = Dumper(stream, encoding=encoding, **options)
    try:
        writer.open()
        for thing in things:
            getattr(writer, method)(thing)
        writer.close()
    finally:
        writer.dispose()
    return result()


def serialize_all(nodes, stream=None, Dumper=Dumper, canonical=None, indent=None, width=None, allow_unicode=None, line_break=None, encoding=None,
                  explicit_start=None, explicit_end=None, version=None, tags=None):
    """Writes trees of nodes as documents; returns the text if there is no stream."""
    return _all(nodes, "serialize", stream, Dumper, encoding, dict(
        canonical=canonical, indent=indent, width=width, allow_unicode=allow_unicode, line_break=line_break, explicit_start=explicit_start,
        explicit_end=explicit_end, version=version, tags=tags))


def serialize(node, stream=None, Dumper=Dumper, **kwds):
    """serialize_all() of one tree."""
    return serialize_all([node], stream, Dumper=Dumper, **kwds)


def dump_all(documents, stream=None, Dumper=Dumper, default_style=None, default_flow_style=False, canonical=None, indent=None, width=None, allow_unicode=None,
             line_break=None, encoding=None, explicit_start=None, explicit_end=None, version=None, tags=None, sort_keys=True):
    """Writes objects as documents; returns the text if there is no stream."""
    got = _quick.text(documents, Dumper, encoding, default_style, default_flow_style, canonical, indent, width, allow_unicode, line_break, explicit_start,
                      explicit_end, version, tags, sort_keys)
    if got is not None:
        if encoding is not None and (stream is None or not hasattr(stream, "encoding")):
            got = got.encode(encoding)
        if stream is None:
            return got
        if got:
            stream.write(got)
        if hasattr(stream, "flush"):
            stream.flush()
        return None
    return _all(documents, "represent", stream, Dumper, encoding, dict(
        default_style=default_style, default_flow_style=default_flow_style, canonical=canonical, indent=indent, width=width, allow_unicode=allow_unicode,
        line_break=line_break, explicit_start=explicit_start, explicit_end=explicit_end, version=version, tags=tags, sort_keys=sort_keys))


def dump(data, stream=None, Dumper=Dumper, **kwds):
    """dump_all() of one object."""
    return dump_all([data], stream, Dumper=Dumper, **kwds)


def safe_dump_all(documents, stream=None, **kwds):
    """dump_all() with SafeDumper: only what YAML itself defines."""
    return dump_all(documents, stream, Dumper=SafeDumper, **kwds)


def safe_dump(data, stream=None, **kwds):
    """dump() with SafeDumper."""
    return dump_all([data], stream, Dumper=SafeDumper, **kwds)


# ---- adding to them ----

def _loaders(Loader):
    return [Loader] if Loader is not None else [loader.Loader, loader.FullLoader, loader.UnsafeLoader]


def add_implicit_resolver(tag, regexp, first=None, Loader=None, Dumper=Dumper):
    """Scalars without quotes that match the pattern get the tag. first: the characters they can begin with."""
    for cls in (*_loaders(Loader), Dumper):
        cls.add_implicit_resolver(tag, regexp, first)


def add_path_resolver(tag, path, kind=None, Loader=None, Dumper=Dumper):
    """Nodes at a path (a list of keys, positions and None) get the tag."""
    for cls in (*_loaders(Loader), Dumper):
        cls.add_path_resolver(tag, path, kind)


def add_constructor(tag, constructor, Loader=None):
    """constructor(loader, node) makes the objects for a tag."""
    for cls in _loaders(Loader):
        cls.add_constructor(tag, constructor)


def add_multi_constructor(tag_prefix, multi_constructor, Loader=None):
    """multi_constructor(loader, rest of the tag, node) makes the objects for all tags that begin so."""
    for cls in _loaders(Loader):
        cls.add_multi_constructor(tag_prefix, multi_constructor)


def add_representer(data_type, representer, Dumper=Dumper):
    """representer(dumper, object) makes the nodes for objects of a type."""
    Dumper.add_representer(data_type, representer)


def add_multi_representer(data_type, multi_representer, Dumper=Dumper):
    """The same for a type and all that derive from it."""
    Dumper.add_multi_representer(data_type, multi_representer)


class YAMLObjectMetaclass(type):
    """Tells the loaders and the dumper of a class that has a yaml_tag."""

    def __init__(cls, name, bases, kwds):
        super().__init__(name, bases, kwds)
        if kwds.get("yaml_tag") is not None:
            for reader in cls.yaml_loader if isinstance(cls.yaml_loader, list) else [cls.yaml_loader]:
                reader.add_constructor(cls.yaml_tag, cls.from_yaml)
            cls.yaml_dumper.add_representer(cls, cls.to_yaml)


class YAMLObject(metaclass=YAMLObjectMetaclass):
    """A class whose objects can be written and read, under its yaml_tag."""

    __slots__ = ()
    yaml_loader = [Loader, FullLoader, UnsafeLoader]
    yaml_dumper = Dumper
    yaml_tag = None
    yaml_flow_style = None

    @classmethod
    def from_yaml(cls, loader, node):
        return loader.construct_yaml_object(node, cls)

    @classmethod
    def to_yaml(cls, dumper, data):
        return dumper.represent_yaml_object(cls.yaml_tag, data, cls, flow_style=cls.yaml_flow_style)
