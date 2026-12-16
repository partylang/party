"""When the native way (_native.py) may be taken, and what it has to know of the classes.

It does what the classes of this package do, so it may stand in for a loader only as long as nobody has changed what they
do: a class that overrides a method goes the long way, and so does one whose methods were exchanged from outside. More
tags and resolvers are no hindrance: a text with a tag goes the long way by itself, and for characters whose resolvers are
others than YAML's own it asks.
"""
import ctypes as _ct
import datetime as _datetime
import io as _io
import os as _os
import stat as _stat
import sys as _sys
import types as _types
import weakref as _weakref
from operator import attrgetter as _attrgetter

from .. import accel as _accel
from . import cyaml as _cyaml
from . import dumper as _dumper
from . import loader as _loader
from .constructor import BaseConstructor, SafeConstructor
from .emitter import Emitter
from .nodes import MappingNode, ScalarNode, SequenceNode, TextOfNodes
from .resolver import BaseResolver, Resolver

_dll = _ct.PyDLL(_accel.load(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_native.py"))._lib._name)
_dll.pyx_begin.restype = _ct.py_object
_dll.pyx_begin.argtypes = [_ct.c_char_p, _ct.c_char_p, _ct.c_char_p, _ct.py_object, _ct.py_object]


def _marked(*sets):
    return bytes(sum(1 << k for k, chars in enumerate(sets) if chr(i) in chars) for i in range(256))


def _kinds():
    """For writing: what each byte is (_analyse in _native.py has the numbers), whether a text that begins with it needs quotes, its escape."""
    kind = {**dict.fromkeys(map(chr, range(32)), 6), "\x7f": 6, **dict.fromkeys(map(chr, range(0xC0, 256)), 7), **dict.fromkeys(",?[]{}", 1), ":": 2, "#": 3, "\n": 4, " ": 5}
    short = {c: ord(e) for c, e in Emitter.ESCAPE_REPLACEMENTS.items()}
    return bytes(kind.get(chr(i), 0) for i in range(256)) + bytes(chr(i) in "#,[]{}&*!|>'\"%@`" for i in range(256)) + bytes(short.get(chr(i), 0) if i < 128 else 0 for i in range(256)) + bytes(
        i < 128 and (chr(i).isalnum() or chr(i) in "-;/?:@&=+$,_.~*'()[]") for i in range(256))


_read, _write = _dll.pyx_begin(_marked("\0\t\n\r:#", ",?[]{}", "\0 \t\n\r-?:,[]{}#&*!|>'\"%@`"), _marked("0123456789+-_.:eEbBxXabcdefABCDEFtTzZ \tiInN"), _kinds(),
                               "ascii, and long enough to be no letter alone",
                               tuple(map(_sys.intern, "_text _span tag value style flow_style".split())))

_YAML = "tag:yaml.org,2002:"
_BOOLS = dict(SafeConstructor.bool_values)
_OURS = {name: SafeConstructor.yaml_constructors[_YAML + name] for name in ("str", "int", "float", "bool", "null", "timestamp", "seq", "map")}
_STANDARD = {c: list(known) for c, known in Resolver.yaml_implicit_resolvers.items()}
_BASES = (_loader.SafeLoader, _loader.FullLoader, _loader.UnsafeLoader, _loader.Loader, _loader.BaseLoader, *(getattr(_cyaml, n) for n in _cyaml.__all__ if n.endswith("Loader")))


def _methods(cls):
    """Everything that says how a loader works, but for its tables."""
    names = {n for base in cls.__mro__[:-1] for n in vars(base)} - {"yaml_constructors", "yaml_multi_constructors", "yaml_implicit_resolvers", "__doc__", "__module__", "__dict__",
                                                                    "__weakref__", "__qualname__", "__firstlineno__", "__static_attributes__", "__annotations__", "__annotate__",
                                                                    "__annotate_func__", "__annotations_cache__", "ESCAPE_REPLACEMENTS", "ESCAPE_CODES", "_SIGNS", "DEFAULT_TAGS",
                                                                    "yaml_representers", "yaml_multi_representers", "add_representer", "add_multi_representer", "add_constructor", "add_multi_constructor", "add_implicit_resolver", "add_path_resolver", "yaml_path_resolvers", "bool_values", "_native", "_ready"}
    return sorted(names | {"__new__", "__getattribute__", "__init__"})


def _seen(cls, names):
    return _attrgetter(*names)(cls)


_ways = {}
for _cls in (*_BASES, _dumper.SafeDumper, _dumper.Dumper, _cyaml.CSafeDumper, _cyaml.CDumper):
    _names = _methods(_cls)
    _ways[_cls] = _names, _seen(_cls, _names)


def _table(resolvers):
    """For every first byte of a scalar without quotes: 0 if it is text, 1 if YAML's own rules hold, 2 if one has to ask."""
    wild = resolvers.get(None, [])
    table = bytearray(256)
    for i in range(128):
        known = resolvers.get(chr(i), [])
        table[i] = 2 if wild else 0 if not known else 1 if known == _STANDARD.get(chr(i)) else 2
    if wild or any(c is not None and len(c) == 1 and c > "\x7f" for c in resolvers):
        table[128:] = b"\2" * 128
    return bytes(table)


class _Way:
    """How the texts of one class of loaders are read."""

    def __init__(self, cls):
        self.fine = False
        self.constructors = dict(cls.yaml_constructors)
        self.resolvers = {c: list(known) for c, known in cls.yaml_implicit_resolvers.items()}
        base = next((b for b in cls.__mro__ if b in _ways), None)
        if base is None or hasattr(cls, "__getattr__"):
            return
        self.names, self.methods = _ways[base]
        self.get = _attrgetter(*self.names)
        if self.get(cls) != self.methods or cls.yaml_path_resolvers:
            return
        if issubclass(cls, SafeConstructor):
            if any(self.constructors.get(_YAML + name) is not made for name, made in _OURS.items()):
                return
            if cls.bool_values != _BOOLS:
                return
        elif self.constructors or cls.yaml_multi_constructors:
            return
        self.one = object.__new__(base)         # (not of the class itself: classes made for one text have to go away again)
        BaseConstructor.__init__(self.one)
        self.table = _table(self.resolvers)
        try:
            self.empty = self.ask("")
        except Exception:
            return
        self.fine = self.empty is None or type(self.empty) is str

    def ask(self, text):
        """The object a scalar without quotes stands for; an error if its tag is none of those that have no say in anything else."""
        known = self.resolvers
        for tag, pattern in known.get(text[:1], []) + known.get(None, []):
            if pattern.match(text):
                return _OURS[tag.removeprefix(_YAML)](self.one, ScalarNode(tag, text))
        return text

    def holds(self, cls):
        """Whether the class is still what it was."""
        return (self.get(cls) == self.methods and cls.yaml_constructors == self.constructors and cls.yaml_implicit_resolvers == self.resolvers
                and not cls.yaml_path_resolvers and getattr(cls, "bool_values", _BOOLS) == _BOOLS)


# ---- nodes, for loaders with constructors of their own ----

_KINDS = (ScalarNode, SequenceNode, MappingNode, *(_YAML + n for n in ("str", "int", "seq", "map")), _YAML)


class _WayToNodes:
    """Whether a loader reads, scans, parses, composes and resolves as ours do, whatever it makes of the nodes then."""

    def __init__(self, cls):
        self.fine = False
        base = next((b for b in cls.__mro__ if b in _node_methods), None)
        self.resolvers = {c: list(known) for c, known in cls.yaml_implicit_resolvers.items()}
        if base is None or hasattr(cls, "__getattr__"):
            return
        self.get, self.methods = _node_methods[base]
        if not self.holds(cls):
            return
        self.table = _table(self.resolvers)
        self.empty = self.ask("")
        self.fine = True

    def holds(self, cls):
        return self.get(cls) == self.methods and cls.yaml_implicit_resolvers == self.resolvers and not cls.yaml_path_resolvers

    def ask(self, text):
        known = self.resolvers
        for tag, pattern in known.get(text[:1], []) + known.get(None, []):
            if pattern.match(text):
                return tag
        return _YAML + "str"


_PARTS = (_cyaml.CParser, _loader.Reader, _loader.Scanner, _loader.Parser, _loader.Composer, BaseResolver)
_node_methods = {}
for _cls in _BASES:
    _names = [n for n in _methods(_cls) if any(n in vars(part) for part in _PARTS) and n not in ("__init__", "__new__")] + ["__getattribute__"]
    _node_methods[_cls] = _attrgetter(*_names), _seen(_cls, _names)
_nodes_known = _weakref.WeakKeyDictionary()


def _rest(loader, lazy):
    """All that a loader has read and will read of its stream; None if that is not text, or may not be there yet. The loader can
    go on reading, from what was kept."""
    stream = loader.stream
    if stream is None or type(loader.raw_buffer) not in (str, bytes):
        return None
    if lazy and type(stream) not in (_Again, _io.StringIO, _io.BytesIO) and not (type(stream) in (_io.TextIOWrapper, _io.BufferedReader) and _is_file(stream)):
        return None
    pieces = []
    while not loader.eof and (not pieces or pieces[-1]):
        pieces.append(stream.read(4096))
    loader.stream = _Again(stream, pieces)
    raw = loader.raw_buffer
    if set(map(type, pieces)) - {type(raw)}:
        return None
    raw += raw[:0].join(pieces)
    if loader.raw_decode is not None:
        try:
            raw = loader.raw_decode(raw, "strict", True)[0]
        except UnicodeDecodeError:
            return None
    return loader.buffer + raw + "\0"


def nodes(loader, lazy=False):
    """The documents of a loader that has read all its text and not begun with it, as nodes; None if it has to go the long way."""
    cls = type(loader)
    way = _nodes_known.get(cls)
    if way is None or way.fine and not way.holds(cls):
        way = _nodes_known[cls] = _WayToNodes(cls)
    if not way.fine or loader.pointer or len(loader.tokens) != 1 or loader.tokens_taken:
        return None
    text = loader.buffer if loader.raw_buffer is None else _rest(loader, lazy)
    if text is None:
        return None
    got = _read(text[:-1], way.table, way.ask, way.empty, _KINDS, TextOfNodes(text, loader.name, loader.stream is None))
    return None if got is NotImplemented else got


_loader.Composer._native = staticmethod(nodes)

_known = _weakref.WeakKeyDictionary()


class _Again:
    """A stream that was read already, for the long way: the same name and the same pieces."""

    def __init__(self, stream, data):
        if hasattr(stream, "name"):
            self.name = stream.name
        self._data = data

    def read(self, size=-1):
        if type(self._data) is list:
            return self._data.pop(0) if self._data else ""
        piece, self._data = self._data[:size], self._data[size:]
        return piece


def _whole(stream, lazy):
    """What is in a stream, and a stream that has it still. None if it must be read piece by piece, because what comes
    next may not be there yet."""
    if type(stream) in (_io.StringIO, _io.BytesIO):
        data = stream.read()
    elif type(stream) in (_io.TextIOWrapper, _io.BufferedReader):
        if lazy and not _is_file(stream):
            return None, stream
        data = stream.read()
    elif lazy:
        return None, stream
    else:
        pieces = [stream.read(4096)]
        while pieces[-1]:
            pieces.append(stream.read(4096))
        kinds = set(map(type, pieces))
        if kinds not in ({str}, {bytes}):
            return None, _Again(stream, pieces)
        data = pieces[0][:0].join(pieces)
        return data, _Again(stream, pieces)
    return data, _Again(stream, data)


def _is_file(stream):
    try:
        return _stat.S_ISREG(_os.fstat(stream.fileno()).st_mode)
    except (OSError, ValueError):
        return False


def objects(stream, cls, lazy=False):
    """(The documents of a text as a list, or None; the stream for the long way.)"""
    if not isinstance(cls, type) or type(stream) not in (str, bytes) and isinstance(stream, (str, bytes)):
        return None, stream
    way = _known.get(cls)
    if way is None or way.fine and not way.holds(cls):
        way = _known[cls] = _Way(cls)
    if not way.fine:
        return None, stream
    data = stream
    if type(stream) not in (str, bytes):
        data, stream = _whole(stream, lazy)
        if data is None:
            return None, stream
    if type(data) is bytes:
        if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
            return None, stream
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError:
            return None, stream
    got = _read(data, way.table, way.ask, way.empty)
    return (None if got is NotImplemented else got), stream


# ---- writing ----

_DATES = _datetime.date, _datetime.datetime
_WRITTEN = (str, int, float, bool, type(None), list, tuple, dict, *_DATES)


# A dumper is changed in this one way more often than in all others, to have the dashes of a list further in than its key.
# The same code, character for character of what it compiles to, means the same.
class _Known(_dumper.SafeDumper):
    def a(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)

    def b(self, flow=False, indentless=False):
        return super(_Known, self).increase_indent(flow, False)

    def c(self, flow=False, *args, **kwargs):
        return super().increase_indent(flow=flow, indentless=False)

    def d(self, flow=False, indentless=False):
        return super().increase_indent(flow=flow, indentless=False)

    def e(self, flow=False, indentless=False):
        return super(_Known, self).increase_indent(flow=flow, indentless=False)

    def f(self, flow=False, *args, **kwargs):
        return super().increase_indent(flow, False)

    def g(self, flow=False, indentless=False):
        super().increase_indent(flow, False)

    def h(self, flow=False, indentless=False):
        return super().increase_indent(flow, indentless=False)


def _shape(function, cls):
    """What a method does, but for the name of its class."""
    code = function.__code__
    return (code.co_code, code.co_consts, tuple("<class>" if n == cls.__name__ else n for n in code.co_names), code.co_varnames, code.co_freevars, code.co_flags,
            function.__defaults__, function.__kwdefaults__)


_KNOWN = {_shape(f, _Known) for n, f in vars(_Known).items() if len(n) == 1}


def _only_indents(cls, base):
    """Whether a class does nothing but that: the method is of our kind, its super() is ours, and a class it names is itself."""
    names = vars(cls)
    function = names.get("increase_indent")
    if type(function) is not _types.FunctionType or cls.__mro__[1] is not base or _shape(function, cls) not in _KNOWN:
        return False
    if function.__closure__ and any(cell.cell_contents is not cls for cell in function.__closure__):
        return False
    return cls.__name__ not in function.__code__.co_names or function.__globals__.get(cls.__name__) is cls


class _WayOut:
    """How one class of dumpers writes."""

    def __init__(self, cls):
        self.fine = False
        self.representers = dict(cls.yaml_representers)
        self.resolvers = {c: list(known) for c, known in cls.yaml_implicit_resolvers.items()}
        base = next((b for b in cls.__mro__ if b in _ways), None)
        if base is None or hasattr(cls, "__getattr__"):
            return
        self.names, self.methods = _ways[base]
        self.get = _attrgetter(*self.names)
        self.less = 1
        if self.get(cls) != self.methods and _only_indents(cls, base):
            self.less = 0
            self.methods = tuple(cls.increase_indent if n == "increase_indent" else m for n, m in zip(self.names, self.methods))
        if self.get(cls) != self.methods or cls.yaml_path_resolvers or any(self.representers.get(t) is not base.yaml_representers[t] for t in _WRITTEN):
            return
        self.python, self.c = issubclass(base, _dumper.Dumper), issubclass(base, _cyaml.CEmitter)
        self.table = _table(self.resolvers)
        self.fine = self.ask("a") and self.ask("\u00e9")

    def holds(self, cls):
        return (self.get(cls) == self.methods and cls.yaml_representers == self.representers and cls.yaml_implicit_resolvers == self.resolvers
                and not cls.yaml_path_resolvers)

    def ask(self, text):
        """Whether a reader takes these characters for text."""
        known = self.resolvers
        for tag, pattern in known.get(text[:1], []) + known.get(None, []):
            if pattern.match(text):
                return tag == _YAML + "str"
        return True

    def when(self, date):
        """How a date is written; an error if it would need a tag."""
        text = date.isoformat(" ") if type(date) is _datetime.datetime else date.isoformat()
        known = self.resolvers
        if next((tag for tag, pattern in known.get(text[:1], []) + known.get(None, []) if pattern.match(text)), None) != _YAML + "timestamp":
            raise ValueError(text)
        return text


_out_known = _weakref.WeakKeyDictionary()


def text(documents, cls, encoding, default_style, default_flow_style, canonical, indent, width, allow_unicode, line_break, explicit_start, explicit_end, version, tags, sort_keys):
    """The documents as a text, or None if they have to go the long way."""
    if (default_style is not None or canonical or line_break not in (None, "\n") or version or tags or encoding not in (None, "utf-8") or not isinstance(cls, type)
            or type(documents) not in (list, tuple) or not (default_flow_style is None or type(default_flow_style) is bool)
            or type(indent) not in (int, type(None)) or type(width) not in (int, float, type(None))):
        return None
    way = _out_known.get(cls)
    if way is None or way.fine and not way.holds(cls):
        way = _out_known[cls] = _WayOut(cls)
    if not way.fine:
        return None
    step = indent if indent and 1 < indent < 10 else 2
    width = width if width and width > step * 2 else 80
    width = 1 << 40 if width >= 1 << 40 else int(width)         # (more than 80.5 is more than 80)
    got = _write(documents, way.table, way.ask, way.when, _DATES, 2 if default_flow_style is None else int(default_flow_style), int(bool(sort_keys)), int(bool(allow_unicode)),
                 int(way.python), step, width, way.less, int(bool(explicit_start)), int(bool(explicit_end)), int(way.c))
    return None if got is NotImplemented else got
