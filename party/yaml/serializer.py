"""From nodes to events. A node that comes more than once gets an anchor (id001 ...) and is named by it from then on."""
from .error import YAMLError
from .events import *          # noqa: F403
from .nodes import *           # noqa: F403

__all__ = ["Serializer", "SerializerError"]


class SerializerError(YAMLError):
    pass


class Serializer:
    ANCHOR_TEMPLATE = "id%03d"
    _native = None              # serialize() of _quick.py

    def __init__(self, encoding=None, explicit_start=None, explicit_end=None, version=None, tags=None):
        self.use_encoding, self.use_explicit_start, self.use_explicit_end = encoding, explicit_start, explicit_end
        self.use_version, self.use_tags = version, tags
        self.serialized_nodes, self.anchors, self.last_anchor_id = {}, {}, 0
        self.closed = None                  # None: not yet open

    def open(self):
        if self.closed is not None:
            raise SerializerError("serializer is closed" if self.closed else "serializer is already opened")
        self.emit(StreamStartEvent(encoding=self.use_encoding))
        self.closed = False

    def close(self):
        if self.closed is None:
            raise SerializerError("serializer is not opened")
        if not self.closed:
            self.emit(StreamEndEvent())
            self.closed = True

    def serialize(self, node):
        if self.closed is not False:
            raise SerializerError("serializer is not opened" if self.closed is None else "serializer is closed")
        if self._native(self, node):
            return
        self.emit(DocumentStartEvent(explicit=self.use_explicit_start, version=self.use_version, tags=self.use_tags))
        self.anchor_node(node)
        self.serialize_node(node, None, None)
        self.emit(DocumentEndEvent(explicit=self.use_explicit_end))
        self.serialized_nodes, self.anchors, self.last_anchor_id = {}, {}, 0

    def anchor_node(self, node):
        if node in self.anchors:
            if self.anchors[node] is None:
                self.anchors[node] = self.generate_anchor(node)
            return
        self.anchors[node] = None
        if isinstance(node, SequenceNode):
            for item in node.value:
                self.anchor_node(item)
        elif isinstance(node, MappingNode):
            for pair in node.value:
                for item in pair:
                    self.anchor_node(item)

    def generate_anchor(self, node):
        self.last_anchor_id += 1
        return self.ANCHOR_TEMPLATE % self.last_anchor_id

    def serialize_node(self, node, parent, index):
        anchor = self.anchors[node]
        if node in self.serialized_nodes:
            self.emit(AliasEvent(anchor))
            return
        self.serialized_nodes[node] = True
        self.descend_resolver(parent, index)
        if isinstance(node, ScalarNode):
            # whether a reader would find the tag by itself: without quotes, with them
            implicit = node.tag == self.resolve(ScalarNode, node.value, (True, False)), node.tag == self.resolve(ScalarNode, node.value, (False, True))
            self.emit(ScalarEvent(anchor, node.tag, implicit, node.value, style=node.style))
        elif isinstance(node, SequenceNode):
            self.emit(SequenceStartEvent(anchor, node.tag, node.tag == self.resolve(SequenceNode, node.value, True), flow_style=node.flow_style))
            for i, item in enumerate(node.value):
                self.serialize_node(item, node, i)
            self.emit(SequenceEndEvent())
        elif isinstance(node, MappingNode):
            self.emit(MappingStartEvent(anchor, node.tag, node.tag == self.resolve(MappingNode, node.value, True), flow_style=node.flow_style))
            for key, value in node.value:
                self.serialize_node(key, node, None)
                self.serialize_node(value, node, key)
            self.emit(MappingEndEvent())
        self.ascend_resolver()
