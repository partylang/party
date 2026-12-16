"""From nodes to Python objects.

Which function makes the object is looked up by the node's tag (yaml_constructors), then by the beginning of it
(yaml_multi_constructors). One that makes a list or a mapping may be a generator: it hands out the empty object first and
fills it later, so that an object can contain itself.
"""
import base64
import binascii
import collections.abc
import datetime
import re
import sys
import types

from .error import *           # noqa: F403
from .nodes import *           # noqa: F403

__all__ = ["BaseConstructor", "SafeConstructor", "FullConstructor", "UnsafeConstructor", "Constructor", "ConstructorError"]

_YAML = "tag:yaml.org,2002:"


class ConstructorError(MarkedYAMLError):
    pass


def _sixties(digits, start):
    """1:30:00 in base 60; the digits are added from the last one on."""
    total, base = start, 1
    for digit in reversed(digits):
        total += digit * base
        base *= 60
    return total


class BaseConstructor:
    yaml_constructors = {}
    yaml_multi_constructors = {}

    def __init__(self):
        self.constructed_objects, self.recursive_objects = {}, {}
        self.state_generators = []
        self.deep_construct = False

    def check_data(self):
        return self.check_node()

    def check_state_key(self, key):
        """Keeps a text from setting __class__ and the like on an object it makes."""
        if self.get_state_keys_blacklist_regexp().match(key):
            raise ConstructorError(None, None, f"blacklisted key '{key}' in instance state found", None)

    def get_data(self):
        if self.check_node():
            return self.construct_document(self.get_node())

    def get_single_data(self):
        node = self.get_single_node()
        return None if node is None else self.construct_document(node)

    def construct_document(self, node):
        data = self.construct_object(node)
        while self.state_generators:
            waiting, self.state_generators = self.state_generators, []
            for generator in waiting:
                for _ in generator:
                    pass
        self.constructed_objects, self.recursive_objects = {}, {}
        self.deep_construct = False
        return data

    def _constructor_for(self, node):
        """The function for a node, and what is left of the tag after the beginning that was looked for."""
        tag, exact, multi = node.tag, self.yaml_constructors, self.yaml_multi_constructors
        if tag in exact:
            return exact[tag], None
        for prefix, constructor in multi.items():
            if prefix is not None and tag.startswith(prefix):
                return constructor, tag[len(prefix):]
        if None in multi:
            return multi[None], tag
        if None in exact:
            return exact[None], None
        cls = type(self)
        return (cls.construct_scalar if isinstance(node, ScalarNode) else cls.construct_sequence if isinstance(node, SequenceNode)
                else cls.construct_mapping if isinstance(node, MappingNode) else None), None

    def construct_object(self, node, deep=False):
        if node in self.constructed_objects:
            return self.constructed_objects[node]
        if deep:
            before, self.deep_construct = self.deep_construct, True
        if node in self.recursive_objects:
            raise ConstructorError(None, None, "found unconstructable recursive node", node.start_mark)
        self.recursive_objects[node] = None
        constructor, rest = self._constructor_for(node)
        data = constructor(self, node) if rest is None else constructor(self, rest, node)
        if isinstance(data, types.GeneratorType):
            generator, data = data, next(data)
            if self.deep_construct:
                for _ in generator:
                    pass
            else:
                self.state_generators.append(generator)
        self.constructed_objects[node] = data
        del self.recursive_objects[node]
        if deep:
            self.deep_construct = before
        return data

    def _expect(self, kind, node):
        if not isinstance(node, kind):
            raise ConstructorError(None, None, f"expected a {kind.id} node, but found {node.id}", node.start_mark)

    def construct_scalar(self, node):
        self._expect(ScalarNode, node)
        return node.value

    def construct_sequence(self, node, deep=False):
        self._expect(SequenceNode, node)
        return [self.construct_object(child, deep=deep) for child in node.value]

    def construct_mapping(self, node, deep=False):
        self._expect(MappingNode, node)
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, collections.abc.Hashable):
                raise ConstructorError("while constructing a mapping", node.start_mark, "found unhashable key", key_node.start_mark)
            value = self.construct_object(value_node, deep=deep)
            mapping[key] = value
        return mapping

    def construct_pairs(self, node, deep=False):
        self._expect(MappingNode, node)
        pairs = []
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            pairs.append((key, self.construct_object(value_node, deep=deep)))
        return pairs

    @classmethod
    def add_constructor(cls, tag, constructor):
        if "yaml_constructors" not in cls.__dict__:
            cls.yaml_constructors = cls.yaml_constructors.copy()
        cls.yaml_constructors[tag] = constructor

    @classmethod
    def add_multi_constructor(cls, tag_prefix, multi_constructor):
        if "yaml_multi_constructors" not in cls.__dict__:
            cls.yaml_multi_constructors = cls.yaml_multi_constructors.copy()
        cls.yaml_multi_constructors[tag_prefix] = multi_constructor


class SafeConstructor(BaseConstructor):
    _max_base60_places = 1000           # so that a long 1:1:1:... cannot keep the machine busy
    bool_values = {"yes": True, "no": False, "true": True, "false": False, "on": True, "off": False}
    inf_value = float("inf")
    nan_value = -inf_value / inf_value
    timestamp_regexp = re.compile(r"""^(?P<year>[0-9]{4})-(?P<month>[0-9][0-9]?)-(?P<day>[0-9][0-9]?)
        (?: (?:[Tt]|[ \t]+) (?P<hour>[0-9][0-9]?):(?P<minute>[0-9][0-9]):(?P<second>[0-9][0-9]) (?:\.(?P<fraction>[0-9]*))?
        (?:[ \t]*(?P<tz>Z|(?P<tz_sign>[-+])(?P<tz_hour>[0-9][0-9]?)(?::(?P<tz_minute>[0-9][0-9]))?))? )?$""", re.X)

    def construct_scalar(self, node):
        if isinstance(node, MappingNode):       # {=: text, ...} stands for its text
            for key_node, value_node in node.value:
                if key_node.tag == _YAML + "value":
                    return self.construct_scalar(value_node)
        return super().construct_scalar(node)

    def flatten_mapping(self, node):
        """Works in the mappings that << names: their items go in front, so that the mapping's own win."""
        if node._flattened:
            return
        merges, own = {}, []
        for key, value in node.value:
            if key.tag == _YAML + "value":
                key.tag = _YAML + "str"
            if key.tag == _YAML + "merge":
                merges[key.value] = value       # (of several << the last counts)
            else:
                own.append((key, value))
        if merges:
            node.value, items, seen = own, [], set()

            def take(other):
                self.flatten_mapping(other)
                for item in other.value:
                    if item[0] not in seen:
                        seen.add(item[0])
                        items.append(item)

            for value in merges.values():
                if isinstance(value, MappingNode):
                    take(value)
                elif isinstance(value, SequenceNode):
                    for other in reversed(value.value):         # the first in the list wins, so it comes last
                        if not isinstance(other, MappingNode):
                            raise ConstructorError("while constructing a mapping", node.start_mark, f"expected a mapping for merging, but found {other.id}", other.start_mark)
                        take(other)
                else:
                    raise ConstructorError("while constructing a mapping", node.start_mark,
                                           f"expected a mapping or list of mappings for merging, but found {value.id}", value.start_mark)
            if items:
                node.value = items + node.value
        node._flattened = True

    def construct_mapping(self, node, deep=False):
        if isinstance(node, MappingNode):
            self.flatten_mapping(node)
        return super().construct_mapping(node, deep=deep)

    def construct_yaml_null(self, node):
        self.construct_scalar(node)
        return None

    def construct_yaml_bool(self, node):
        return self.bool_values[self.construct_scalar(node).lower()]

    def _signed(self, value):
        sign = -1 if value[0] == "-" else 1
        return sign, value[1:] if value[0] in "+-" else value

    def construct_yaml_int(self, node):
        sign, value = self._signed(self.construct_scalar(node).replace("_", ""))
        if value == "0":
            return 0
        if value.startswith("0b"):
            return sign * int(value[2:], 2)
        if value.startswith("0x"):
            return sign * int(value[2:], 16)
        if value[0] == "0":
            return sign * int(value, 8)
        if ":" in value:
            most = self._max_base60_places
            digits = value.split(":", maxsplit=most)
            if len(digits) > most:
                raise ConstructorError("while constructing a sexagesimal int", node.start_mark, f"exceeded maximum ({most}) places")
            return sign * _sixties([int(d) for d in digits], 0)
        return sign * int(value)

    def construct_yaml_float(self, node):
        sign, value = self._signed(self.construct_scalar(node).replace("_", "").lower())
        if value == ".inf":
            return sign * self.inf_value
        if value == ".nan":
            return self.nan_value
        if ":" in value:
            return sign * _sixties([float(d) for d in value.split(":")], 0.0)
        return sign * float(value)

    def _base64(self, node):
        try:
            value = self.construct_scalar(node).encode("ascii")
        except UnicodeEncodeError as e:
            raise ConstructorError(None, None, f"failed to convert base64 data into ascii: {e}", node.start_mark)
        try:
            return base64.decodebytes(value)
        except binascii.Error as e:
            raise ConstructorError(None, None, f"failed to decode base64 data: {e}", node.start_mark)

    def construct_yaml_binary(self, node):
        return self._base64(node)

    def construct_yaml_timestamp(self, node):
        self.construct_scalar(node)
        got = self.timestamp_regexp.match(node.value).groupdict()
        day = [int(got[k]) for k in ("year", "month", "day")]
        if not got["hour"]:
            return datetime.date(*day)
        time = [int(got[k]) for k in ("hour", "minute", "second")]
        fraction = int(got["fraction"][:6].ljust(6, "0")) if got["fraction"] else 0
        zone = None
        if got["tz_sign"]:
            off = datetime.timedelta(hours=int(got["tz_hour"]), minutes=int(got["tz_minute"] or 0))
            zone = datetime.timezone(-off if got["tz_sign"] == "-" else off)
        elif got["tz"]:
            zone = datetime.timezone.utc
        return datetime.datetime(*day, *time, fraction, tzinfo=zone)

    def _items_one_by_one(self, node, what, into):
        """!!omap and !!pairs: a list of mappings with one item each."""
        def wrong(problem, where):
            return ConstructorError(f"while constructing {what}", node.start_mark, problem, where.start_mark)
        if not isinstance(node, SequenceNode):
            raise wrong(f"expected a sequence, but found {node.id}", node)
        for child in node.value:
            if not isinstance(child, MappingNode):
                raise wrong(f"expected a mapping of length 1, but found {child.id}", child)
            if len(child.value) != 1:
                raise wrong(f"expected a single mapping item, but found {len(child.value)} items", child)
            key_node, value_node = child.value[0]
            key = self.construct_object(key_node)
            into.append((key, self.construct_object(value_node)))

    def construct_yaml_omap(self, node):
        omap = []
        yield omap
        self._items_one_by_one(node, "an ordered map", omap)

    def construct_yaml_pairs(self, node):
        pairs = []
        yield pairs
        self._items_one_by_one(node, "pairs", pairs)

    def construct_yaml_set(self, node):
        data = set()
        yield data
        data.update(self.construct_mapping(node))

    def construct_yaml_str(self, node):
        return self.construct_scalar(node)

    def construct_yaml_seq(self, node):
        data = []
        yield data
        data.extend(self.construct_sequence(node))

    def construct_yaml_map(self, node):
        data = {}
        yield data
        data.update(self.construct_mapping(node))

    def construct_yaml_object(self, node, cls):
        data = cls.__new__(cls)
        yield data
        if hasattr(data, "__setstate__"):
            data.__setstate__(self.construct_mapping(node, deep=True))
        else:
            data.__dict__.update(self.construct_mapping(node))

    def construct_undefined(self, node):
        raise ConstructorError(None, None, f"could not determine a constructor for the tag {node.tag!r}", node.start_mark)


for _name in ("null", "bool", "int", "float", "binary", "timestamp", "omap", "pairs", "set", "str", "seq", "map"):
    SafeConstructor.add_constructor(_YAML + _name, getattr(SafeConstructor, "construct_yaml_" + _name))
SafeConstructor.add_constructor(None, SafeConstructor.construct_undefined)


class FullConstructor(SafeConstructor):
    """Python's own kinds of data as well, and names of what is imported already; nothing that would run code."""

    def get_state_keys_blacklist(self):
        return ["^extend$", "^__.*__$"]

    def get_state_keys_blacklist_regexp(self):
        if not hasattr(self, "state_keys_blacklist_regexp"):
            self.state_keys_blacklist_regexp = re.compile("(" + "|".join(self.get_state_keys_blacklist()) + ")")
        return self.state_keys_blacklist_regexp

    def construct_python_str(self, node):
        return self.construct_scalar(node)

    def construct_python_unicode(self, node):
        return self.construct_scalar(node)

    def construct_python_bytes(self, node):
        return self._base64(node)

    def construct_python_long(self, node):
        return self.construct_yaml_int(node)

    def construct_python_complex(self, node):
        return complex(self.construct_scalar(node))

    def construct_python_tuple(self, node):
        return tuple(self.construct_sequence(node))

    def _module(self, name, what, mark, unsafe):
        if unsafe:
            try:
                __import__(name)
            except ImportError as e:
                raise ConstructorError(what, mark, f"cannot find module {name!r} ({e})", mark)
        if name not in sys.modules:
            raise ConstructorError(what, mark, f"module {name!r} is not imported", mark)
        return sys.modules[name]

    def find_python_module(self, name, mark, unsafe=False):
        what = "while constructing a Python module"
        if not name:
            raise ConstructorError(what, mark, "expected non-empty name appended to the tag", mark)
        return self._module(name, what, mark, unsafe)

    def find_python_name(self, name, mark, unsafe=False):
        what = "while constructing a Python object"
        if not name:
            raise ConstructorError(what, mark, "expected non-empty name appended to the tag", mark)
        place, _, name = name.rpartition(".") if "." in name else ("builtins", "", name)
        module = self._module(place, what, mark, unsafe)
        if not hasattr(module, name):
            raise ConstructorError(what, mark, f"cannot find {name!r} in the module {module.__name__!r}", mark)
        return getattr(module, name)

    def _expect_empty(self, node, what):
        value = self.construct_scalar(node)
        if value:
            raise ConstructorError(f"while constructing a Python {what}", node.start_mark, f"expected the empty value, but found {value!r}", node.start_mark)

    def construct_python_name(self, suffix, node):
        self._expect_empty(node, "name")
        return self.find_python_name(suffix, node.start_mark)

    def construct_python_module(self, suffix, node):
        self._expect_empty(node, "module")
        return self.find_python_module(suffix, node.start_mark)

    def make_python_instance(self, suffix, node, args=None, kwds=None, newobj=False, unsafe=False):
        cls = self.find_python_name(suffix, node.start_mark)
        if not (unsafe or isinstance(cls, type)):
            raise ConstructorError("while constructing a Python instance", node.start_mark, f"expected a class, but found {type(cls)!r}", node.start_mark)
        args, kwds = args or [], kwds or {}
        return cls.__new__(cls, *args, **kwds) if newobj and isinstance(cls, type) else cls(*args, **kwds)

    def set_python_instance_state(self, instance, state, unsafe=False):
        if hasattr(instance, "__setstate__"):
            instance.__setstate__(state)
            return
        slots = {}
        if isinstance(state, tuple) and len(state) == 2:
            state, slots = state
        if hasattr(instance, "__dict__"):
            if not unsafe and state:
                for key in state.keys():
                    self.check_state_key(key)
            instance.__dict__.update(state)
        elif state:
            slots.update(state)
        for key, value in slots.items():
            if not unsafe:
                self.check_state_key(key)
            setattr(instance, key, value)

    def construct_python_object(self, suffix, node):
        instance = self.make_python_instance(suffix, node, newobj=True)
        yield instance
        self.set_python_instance_state(instance, self.construct_mapping(node, deep=hasattr(instance, "__setstate__")))

    def construct_python_object_apply(self, suffix, node, newobj=False):
        """A list is the arguments; a mapping may have args, kwds, state, listitems and dictitems."""
        told = {"args": self.construct_sequence(node, deep=True)} if isinstance(node, SequenceNode) else self.construct_mapping(node, deep=True)
        instance = self.make_python_instance(suffix, node, told.get("args", []), told.get("kwds", {}), newobj)
        state, items, pairs = told.get("state", {}), told.get("listitems", []), told.get("dictitems", {})
        if state:
            self.set_python_instance_state(instance, state)
        if items:
            instance.extend(items)
        if pairs:
            for key in pairs:
                instance[key] = pairs[key]
        return instance

    def construct_python_object_new(self, suffix, node):
        return self.construct_python_object_apply(suffix, node, newobj=True)


for _name, _method in (("none", "yaml_null"), ("bool", "yaml_bool"), ("str", "python_str"), ("unicode", "python_unicode"), ("bytes", "python_bytes"), ("int", "yaml_int"),
                       ("long", "python_long"), ("float", "yaml_float"), ("complex", "python_complex"), ("list", "yaml_seq"), ("tuple", "python_tuple"), ("dict", "yaml_map")):
    FullConstructor.add_constructor(f"{_YAML}python/{_name}", getattr(FullConstructor, "construct_" + _method))
FullConstructor.add_multi_constructor(_YAML + "python/name:", FullConstructor.construct_python_name)


class UnsafeConstructor(FullConstructor):
    """Any object of any class: for texts one wrote oneself."""

    def find_python_module(self, name, mark):
        return super().find_python_module(name, mark, unsafe=True)

    def find_python_name(self, name, mark):
        return super().find_python_name(name, mark, unsafe=True)

    def make_python_instance(self, suffix, node, args=None, kwds=None, newobj=False):
        return super().make_python_instance(suffix, node, args, kwds, newobj, unsafe=True)

    def set_python_instance_state(self, instance, state):
        return super().set_python_instance_state(instance, state, unsafe=True)


for _name, _method in (("module:", "module"), ("object:", "object"), ("object/new:", "object_new"), ("object/apply:", "object_apply")):
    UnsafeConstructor.add_multi_constructor(f"{_YAML}python/{_name}", getattr(UnsafeConstructor, "construct_python_" + _method))
del _name, _method


class Constructor(UnsafeConstructor):
    """The old name of UnsafeConstructor."""
