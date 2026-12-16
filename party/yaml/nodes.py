"""A document as a tree: scalars, sequences of nodes, and mappings as pairs of nodes, each with its tag."""
import bisect

from .error import Mark

__all__ = ["Node", "ScalarNode", "CollectionNode", "SequenceNode", "MappingNode"]


class _Place:
    """start_mark or end_mark of a node that was read natively: it knows where it is as a number (_span), and the mark is made
    when somebody looks at it. From then on, and in every other node, it is an ordinary attribute."""

    def __init__(self, name, shift):
        self.name, self.shift = name, shift

    def __get__(self, node, cls=None):
        if node is None or "_span" not in node.__dict__:
            raise AttributeError(f"{f'type object {cls.__name__!r}' if node is None else f'{type(node).__name__!r} object'} has no attribute {self.name!r}")
        mark = node.__dict__[self.name] = node._text.mark(node._span >> self.shift & 0xFFFFFFFF)
        return mark


class TextOfNodes:
    """The text that nodes were read from."""

    def __init__(self, text, name, shown):
        self.text, self.name, self.shown, self.lines = text, name, shown, None

    def mark(self, at):
        """The mark for the byte `at` of the text in UTF-8."""
        if self.lines is None:
            self.data = self.text.encode("utf-8")
            self.lines, self.chars, end = [0], [0], -1
            while (end := self.data.find(b"\n", end + 1)) >= 0:
                self.chars.append(self.chars[-1] + len(self.data[self.lines[-1]:end + 1].decode("utf-8")))
                self.lines.append(end + 1)
        line = bisect.bisect_right(self.lines, at) - 1
        column = len(self.data[self.lines[line]:at].decode("utf-8"))
        index = self.chars[line] + column
        return Mark(self.name, index, line, column, *((self.text, index) if self.shown else (None, None)))


class Node(object):
    start_mark, end_mark = _Place("start_mark", 32), _Place("end_mark", 0)

    def __init__(self, tag, value, start_mark, end_mark):
        self.tag, self.value, self.start_mark, self.end_mark = tag, value, start_mark, end_mark

    def __repr__(self):
        return f"{type(self).__name__}(tag={self.tag!r}, value={self.value!r})"


class ScalarNode(Node):
    id = "scalar"

    def __init__(self, tag, value, start_mark=None, end_mark=None, style=None):
        self.tag, self.value, self.start_mark, self.end_mark, self.style = tag, value, start_mark, end_mark, style


class CollectionNode(Node):
    def __init__(self, tag, value, start_mark=None, end_mark=None, flow_style=None):
        self.tag, self.value, self.start_mark, self.end_mark, self.flow_style = tag, value, start_mark, end_mark, flow_style


class SequenceNode(CollectionNode):
    id = "sequence"


class MappingNode(CollectionNode):
    id = "mapping"
    _flattened = False          # whether the keys << in it are worked in already
