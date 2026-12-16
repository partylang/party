"""From events to a tree of nodes. An alias is the very node its anchor names, so the tree may be a graph."""
from .error import MarkedYAMLError
from .events import *          # noqa: F403
from .nodes import *           # noqa: F403

__all__ = ["Composer", "ComposerError"]


class ComposerError(MarkedYAMLError):
    pass


class Composer:
    _native = None              # nodes() of _quick.py
    _ready = None               # the documents that are left, if they were all read at once

    def __init__(self):
        self.anchors = {}

    def _at_once(self, lazy=False):
        """Whether the documents were read, or can now be, without tokens and events in between."""
        if self._ready is None and self.state == self.parse_stream_start and self.current_event is None:
            self._ready = self._native(self, lazy)
        return self._ready is not None

    def check_node(self):
        """Whether another document comes."""
        if self._at_once(lazy=True):
            return bool(self._ready)
        if self.check_event(StreamStartEvent):
            self.get_event()
        return not self.check_event(StreamEndEvent)

    def get_node(self):
        if self._ready is not None:
            return self._ready.pop(0) if self._ready else None
        if not self.check_event(StreamEndEvent):
            return self.compose_document()

    def get_single_node(self):
        """The only document there is, or None."""
        if self._at_once():
            if len(self._ready) < 2:
                return self.get_node()
            self._ready = None                  # too many: the long way says where the second is
        self.get_event()
        document = None if self.check_event(StreamEndEvent) else self.compose_document()
        if not self.check_event(StreamEndEvent):
            raise ComposerError("expected a single document in the stream", document.start_mark, "but found another document", self.get_event().start_mark)
        self.get_event()
        return document

    def compose_document(self):
        self.get_event()                        # it begins
        node = self.compose_node(None, None)
        self.get_event()                        # it ends
        self.anchors = {}
        return node

    def compose_node(self, parent, index):
        if self.check_event(AliasEvent):
            event = self.get_event()
            if event.anchor not in self.anchors:
                raise ComposerError(None, None, f"found undefined alias {event.anchor!r}", event.start_mark)
            return self.anchors[event.anchor]
        event = self.peek_event()
        anchor = event.anchor
        if anchor is not None and anchor in self.anchors:
            raise ComposerError(f"found duplicate anchor {anchor!r}; first occurrence", self.anchors[anchor].start_mark, "second occurrence", event.start_mark)
        self.descend_resolver(parent, index)
        if isinstance(event, ScalarEvent):
            node = self.compose_scalar_node(anchor)
        elif isinstance(event, SequenceStartEvent):
            node = self.compose_sequence_node(anchor)
        elif isinstance(event, MappingStartEvent):
            node = self.compose_mapping_node(anchor)
        self.ascend_resolver()
        return node

    def _tag(self, kind, event, value=None):
        return self.resolve(kind, value, event.implicit) if event.tag is None or event.tag == "!" else event.tag

    def _known(self, anchor, node):
        if anchor is not None:
            self.anchors[anchor] = node
        return node

    def compose_scalar_node(self, anchor):
        event = self.get_event()
        return self._known(anchor, ScalarNode(self._tag(ScalarNode, event, event.value), event.value, event.start_mark, event.end_mark, style=event.style))

    def compose_sequence_node(self, anchor):
        begin = self.get_event()
        node = self._known(anchor, SequenceNode(self._tag(SequenceNode, begin), [], begin.start_mark, None, flow_style=begin.flow_style))
        while not self.check_event(SequenceEndEvent):
            node.value.append(self.compose_node(node, len(node.value)))
        node.end_mark = self.get_event().end_mark
        return node

    def compose_mapping_node(self, anchor):
        begin = self.get_event()
        node = self._known(anchor, MappingNode(self._tag(MappingNode, begin), [], begin.start_mark, None, flow_style=begin.flow_style))
        while not self.check_event(MappingEndEvent):
            key = self.compose_node(node, None)
            node.value.append((key, self.compose_node(node, key)))
        node.end_mark = self.get_event().end_mark
        return node
