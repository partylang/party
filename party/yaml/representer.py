"""From Python objects to nodes: by the exact type (yaml_representers), then by a type it derives from
(yaml_multi_representers). An object met twice gives the same node twice, which is written as an anchor and an alias."""
import base64
import collections
import copyreg
import datetime
import types

from .error import *           # noqa: F403
from .nodes import *           # noqa: F403

__all__ = ["BaseRepresenter", "SafeRepresenter", "Representer", "RepresenterError"]

_YAML = "tag:yaml.org,2002:"


class RepresenterError(YAMLError):
    pass


def _bare(node):
    return isinstance(node, ScalarNode) and not node.style


class BaseRepresenter:
    yaml_representers = {}
    yaml_multi_representers = {}

    def __init__(self, default_style=None, default_flow_style=False, sort_keys=True):
        self.default_style, self.default_flow_style, self.sort_keys = default_style, default_flow_style, sort_keys
        self._forget()

    def _forget(self):
        self.represented_objects = {}       # id of an object -> its node
        self.object_keeper = []             # so that no other object gets the same id
        self.alias_key = None

    def represent(self, data):
        self.serialize(self.represent_data(data))
        self._forget()

    def represent_data(self, data):
        self.alias_key = None if self.ignore_aliases(data) else id(data)
        if self.alias_key is not None:
            if self.alias_key in self.represented_objects:
                return self.represented_objects[self.alias_key]
            self.object_keeper.append(data)
        exact, multi, bases = self.yaml_representers, self.yaml_multi_representers, type(data).__mro__
        if bases[0] in exact:
            return exact[bases[0]](self, data)
        for base in bases:
            if base in multi:
                return multi[base](self, data)
        for known in (multi, exact):
            if None in known:
                return known[None](self, data)
        return ScalarNode(None, str(data))

    @classmethod
    def add_representer(cls, data_type, representer):
        if "yaml_representers" not in cls.__dict__:
            cls.yaml_representers = cls.yaml_representers.copy()
        cls.yaml_representers[data_type] = representer

    @classmethod
    def add_multi_representer(cls, data_type, representer):
        if "yaml_multi_representers" not in cls.__dict__:
            cls.yaml_multi_representers = cls.yaml_multi_representers.copy()
        cls.yaml_multi_representers[data_type] = representer

    def _keep(self, node):
        if self.alias_key is not None:
            self.represented_objects[self.alias_key] = node
        return node

    def represent_scalar(self, tag, value, style=None):
        return self._keep(ScalarNode(tag, value, style=self.default_style if style is None else style))

    def _flow(self, node, flow_style, best):
        if flow_style is None:
            node.flow_style = best if self.default_flow_style is None else self.default_flow_style
        return node

    def represent_sequence(self, tag, sequence, flow_style=None):
        node = self._keep(SequenceNode(tag, [], flow_style=flow_style))      # known before its items are: it may contain itself
        for item in sequence:
            node.value.append(self.represent_data(item))
        return self._flow(node, flow_style, all(map(_bare, node.value)))

    def represent_mapping(self, tag, mapping, flow_style=None):
        node = self._keep(MappingNode(tag, [], flow_style=flow_style))
        if hasattr(mapping, "items"):
            mapping = list(mapping.items())
            if self.sort_keys:
                try:
                    mapping = sorted(mapping)
                except TypeError:
                    pass                        # keys that cannot be compared stay in their order
        for key, value in mapping:
            key = self.represent_data(key)
            node.value.append((key, self.represent_data(value)))
        return self._flow(node, flow_style, all(_bare(k) and _bare(v) for k, v in node.value))

    def ignore_aliases(self, data):
        return False


class SafeRepresenter(BaseRepresenter):
    inf_value = float("inf")

    def ignore_aliases(self, data):
        """What is written out again each time."""
        if data is None or isinstance(data, (str, bytes, bool, int, float)) or isinstance(data, tuple) and data == ():
            return True

    def represent_none(self, data):
        return self.represent_scalar(_YAML + "null", "null")

    def represent_str(self, data):
        return self.represent_scalar(_YAML + "str", data)

    def represent_binary(self, data):
        return self.represent_scalar(_YAML + "binary", base64.encodebytes(data).decode("ascii"), style="|")

    def represent_bool(self, data):
        return self.represent_scalar(_YAML + "bool", "true" if data else "false")

    def represent_int(self, data):
        return self.represent_scalar(_YAML + "int", str(data))

    def represent_float(self, data):
        if data != data:
            value = ".nan"
        elif data == self.inf_value:
            value = ".inf"
        elif data == -self.inf_value:
            value = "-.inf"
        else:
            value = repr(data).lower()
            if "." not in value:
                value = value.replace("e", ".0e", 1)        # 1e+16 would be read as text
        return self.represent_scalar(_YAML + "float", value)

    def represent_list(self, data):
        return self.represent_sequence(_YAML + "seq", data)

    def represent_dict(self, data):
        return self.represent_mapping(_YAML + "map", data)

    def represent_set(self, data):
        return self.represent_mapping(_YAML + "set", dict.fromkeys(data))

    def represent_date(self, data):
        return self.represent_scalar(_YAML + "timestamp", data.isoformat())

    def represent_datetime(self, data):
        return self.represent_scalar(_YAML + "timestamp", data.isoformat(" "))

    def represent_yaml_object(self, tag, data, cls, flow_style=None):
        state = data.__getstate__() if hasattr(data, "__getstate__") else data.__dict__.copy()
        return self.represent_mapping(tag, state, flow_style=flow_style)

    def represent_undefined(self, data):
        raise RepresenterError("cannot represent an object", data)


for _type, _name in ((type(None), "none"), (str, "str"), (bytes, "binary"), (bool, "bool"), (int, "int"), (float, "float"), (list, "list"), (tuple, "list"),
                     (dict, "dict"), (set, "set"), (datetime.date, "date"), (datetime.datetime, "datetime"), (None, "undefined")):
    SafeRepresenter.add_representer(_type, getattr(SafeRepresenter, "represent_" + _name))


class Representer(SafeRepresenter):
    """Any object that can be pickled, with tags that only Python understands."""

    def represent_complex(self, data):
        real, imag = data.real, data.imag
        if imag == 0.0:
            text = f"{real!r}"
        elif real == 0.0:
            text = f"{imag!r}j"
        else:
            text = f"{real!r}{'+' if imag > 0 else ''}{imag!r}j"
        return self.represent_scalar(_YAML + "python/complex", text)

    def represent_tuple(self, data):
        return self.represent_sequence(_YAML + "python/tuple", data)

    def represent_name(self, data):
        return self.represent_scalar(f"{_YAML}python/name:{data.__module__}.{data.__name__}", "")

    def represent_module(self, data):
        return self.represent_scalar(f"{_YAML}python/module:{data.__name__}", "")

    def represent_object(self, data):
        """By what pickle would do to make the object again: function(*args), then its state, items and pairs."""
        cls = type(data)
        if cls in copyreg.dispatch_table:
            made = copyreg.dispatch_table[cls](data)
        elif hasattr(data, "__reduce_ex__"):
            made = data.__reduce_ex__(2)
        elif hasattr(data, "__reduce__"):
            made = data.__reduce__()
        else:
            raise RepresenterError("cannot represent an object", data)
        function, args, state, items, pairs = (*made, None, None, None, None, None)[:5]
        args = list(args)
        state = {} if state is None else state
        items = items if items is None else list(items)
        pairs = pairs if pairs is None else dict(pairs)
        new = function.__name__ == "__newobj__"
        if new:
            function, *args = args
        name = f"{function.__module__}.{function.__name__}"
        plain = not items and not pairs and isinstance(state, dict)
        if plain and new and not args:
            return self.represent_mapping(f"{_YAML}python/object:{name}", state)
        tag = f"{_YAML}python/object/{'new' if new else 'apply'}:{name}"
        if plain and not state:
            return self.represent_sequence(tag, args)
        told = {}
        if args:
            told["args"] = args
        if state or not isinstance(state, dict):
            told["state"] = state
        if items:
            told["listitems"] = items
        if pairs:
            told["dictitems"] = pairs
        return self.represent_mapping(tag, told)

    def represent_ordered_dict(self, data):
        cls = type(data)
        return self.represent_sequence(f"{_YAML}python/object/apply:{cls.__module__}.{cls.__name__}", [[[key, value] for key, value in data.items()]])


for _type, _name in ((complex, "complex"), (tuple, "tuple"), (collections.OrderedDict, "ordered_dict"), (types.FunctionType, "name"),
                     (types.BuiltinFunctionType, "name"), (types.ModuleType, "module")):
    Representer.add_representer(_type, getattr(Representer, "represent_" + _name))
Representer.add_multi_representer(type, Representer.represent_name)
Representer.add_multi_representer(object, Representer.represent_object)
del _type, _name
