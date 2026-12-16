"""Which tag a node has that says none: a scalar by what it looks like, anything by where it is (path resolvers)."""
import re

from .error import *           # noqa: F403
from .nodes import *           # noqa: F403

__all__ = ["BaseResolver", "Resolver"]

_KINDS = {str: ScalarNode, list: SequenceNode, dict: MappingNode}
_NODES = (ScalarNode, SequenceNode, MappingNode)


class ResolverError(YAMLError):
    pass


class BaseResolver:
    DEFAULT_SCALAR_TAG = "tag:yaml.org,2002:str"
    DEFAULT_SEQUENCE_TAG = "tag:yaml.org,2002:seq"
    DEFAULT_MAPPING_TAG = "tag:yaml.org,2002:map"

    yaml_implicit_resolvers = {}            # first character (None: any) -> [(tag, pattern) ...]
    yaml_path_resolvers = {}                # (path, kind of node) -> tag

    def __init__(self):
        self.resolver_exact_paths, self.resolver_prefix_paths = [], []

    @classmethod
    def add_implicit_resolver(cls, tag, regexp, first):
        if "yaml_implicit_resolvers" not in cls.__dict__:       # a class of its own gets a table of its own
            cls.yaml_implicit_resolvers = {c: list(known) for c, known in cls.yaml_implicit_resolvers.items()}
        for c in [None] if first is None else first:
            cls.yaml_implicit_resolvers.setdefault(c, []).append((tag, regexp))

    @classmethod
    def add_path_resolver(cls, tag, path, kind=None):
        if "yaml_path_resolvers" not in cls.__dict__:
            cls.yaml_path_resolvers = cls.yaml_path_resolvers.copy()
        steps = []
        for step in path:
            node_check, index_check = None, step
            if isinstance(step, (list, tuple)):
                if len(step) not in (1, 2):
                    raise ResolverError(f"Invalid path element: {step}")
                node_check, index_check = step if len(step) == 2 else (step[0], True)
            if node_check in (str, list, dict):
                node_check = _KINDS[node_check]
            elif node_check not in _NODES and not isinstance(node_check, str) and node_check is not None:
                raise ResolverError(f"Invalid node checker: {node_check}")
            if not isinstance(index_check, (str, int)) and index_check is not None:
                raise ResolverError(f"Invalid index checker: {index_check}")
            steps.append((node_check, index_check))
        if kind in (str, list, dict):
            kind = _KINDS[kind]
        elif kind not in _NODES and kind is not None:
            raise ResolverError(f"Invalid node kind: {kind}")
        cls.yaml_path_resolvers[tuple(steps), kind] = tag

    def descend_resolver(self, current_node, current_index):
        """One level down, to the node at current_index of current_node: which paths end there, and which may go on."""
        if not self.yaml_path_resolvers:
            return
        here, on = {}, []
        if current_node:
            depth = len(self.resolver_prefix_paths)
            for path, kind in self.resolver_prefix_paths[-1]:
                if self.check_resolver_prefix(depth, path, kind, current_node, current_index):
                    if len(path) > depth:
                        on.append((path, kind))
                    else:
                        here[kind] = self.yaml_path_resolvers[path, kind]
        else:
            for path, kind in self.yaml_path_resolvers:
                if path:
                    on.append((path, kind))
                else:
                    here[kind] = self.yaml_path_resolvers[path, kind]
        self.resolver_exact_paths.append(here)
        self.resolver_prefix_paths.append(on)

    def ascend_resolver(self):
        if self.yaml_path_resolvers:
            self.resolver_exact_paths.pop()
            self.resolver_prefix_paths.pop()

    def check_resolver_prefix(self, depth, path, kind, current_node, current_index):
        node_check, index_check = path[depth - 1]
        if isinstance(node_check, str):
            if current_node.tag != node_check:
                return
        elif node_check is not None and not isinstance(current_node, node_check):
            return
        if index_check is True:                 # any key
            if current_index is not None:
                return
        elif index_check is None or index_check is False:       # any value
            if current_index is None:
                return
        elif isinstance(index_check, str):
            if not (isinstance(current_index, ScalarNode) and index_check == current_index.value):
                return
        elif index_check != current_index:
            return
        return True

    def resolve(self, kind, value, implicit):
        if kind is ScalarNode and implicit[0]:
            known = self.yaml_implicit_resolvers
            for tag, regexp in known.get(value[:1], []) + known.get(None, []):
                if regexp.match(value):
                    return tag
            implicit = implicit[1]
        if self.yaml_path_resolvers:
            here = self.resolver_exact_paths[-1]
            for k in (kind, None):
                if k in here:
                    return here[k]
        if kind is ScalarNode:
            return self.DEFAULT_SCALAR_TAG
        if kind is SequenceNode:
            return self.DEFAULT_SEQUENCE_TAG
        if kind is MappingNode:
            return self.DEFAULT_MAPPING_TAG


class Resolver(BaseResolver):
    """What YAML 1.1 takes for something other than text: yes and no are truth values, 1:30 is 90, 017 is 15."""


_DIGITS, _SIGNED = "0123456789", "-+0123456789"
for _name, _pattern, _first in (
        ("bool", "yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF", "yYnNtTfFoO"),
        ("float", r"""[-+]?[0-9][0-9_]*\.[0-9_]*(?:[eE][-+][0-9]+)?
                    | \.[0-9][0-9_]*(?:[eE][-+][0-9]+)?
                    | [-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
                    | [-+]?\.(?:inf|Inf|INF)
                    | \.(?:nan|NaN|NAN)""", _SIGNED + "."),
        ("int", r"""[-+]?0b[01_]+
                  | [-+]?0[0-7_]+
                  | [-+]?(?:0|[1-9][0-9_]*)
                  | [-+]?0x[0-9a-fA-F_]+
                  | [-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+""", _SIGNED),
        ("merge", "<<", "<"),
        ("null", "~|null|Null|NULL|", ["~", "n", "N", ""]),
        ("timestamp", r"""[0-9]{4}-[0-9][0-9]-[0-9][0-9]
                        | [0-9]{4}-[0-9][0-9]?-[0-9][0-9]? (?:[Tt]|[ \t]+) [0-9][0-9]?:[0-9][0-9]:[0-9][0-9] (?:\.[0-9]*)?
                          (?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))?""", _DIGITS),
        ("value", "=", "="),
        ("yaml", r"!|&|\*", "!&*")):
    Resolver.add_implicit_resolver("tag:yaml.org,2002:" + _name, re.compile(f"^(?:{_pattern})$", re.X), list(_first))
del _name, _pattern, _first
