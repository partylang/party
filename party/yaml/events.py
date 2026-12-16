"""What the parser makes of the tokens, and what the emitter writes: a document begins, a list begins, a scalar ..."""


class Event(object):
    def __init__(self, start_mark=None, end_mark=None):
        self.start_mark, self.end_mark = start_mark, end_mark

    def __repr__(self):
        about = ", ".join(f"{k}={getattr(self, k)!r}" for k in ("anchor", "tag", "implicit", "value") if hasattr(self, k))
        return f"{type(self).__name__}({about})"


class NodeEvent(Event):
    def __init__(self, anchor, start_mark=None, end_mark=None):
        self.anchor, self.start_mark, self.end_mark = anchor, start_mark, end_mark


class CollectionStartEvent(NodeEvent):
    def __init__(self, anchor, tag, implicit, start_mark=None, end_mark=None, flow_style=None):
        self.anchor, self.tag, self.implicit = anchor, tag, implicit
        self.start_mark, self.end_mark, self.flow_style = start_mark, end_mark, flow_style


class CollectionEndEvent(Event):
    pass


class StreamStartEvent(Event):
    def __init__(self, start_mark=None, end_mark=None, encoding=None):
        self.start_mark, self.end_mark, self.encoding = start_mark, end_mark, encoding


class StreamEndEvent(Event):
    pass


class DocumentStartEvent(Event):
    def __init__(self, start_mark=None, end_mark=None, explicit=None, version=None, tags=None):
        self.start_mark, self.end_mark = start_mark, end_mark
        self.explicit, self.version, self.tags = explicit, version, tags


class DocumentEndEvent(Event):
    def __init__(self, start_mark=None, end_mark=None, explicit=None):
        self.start_mark, self.end_mark, self.explicit = start_mark, end_mark, explicit


class AliasEvent(NodeEvent):
    pass


class ScalarEvent(NodeEvent):
    def __init__(self, anchor, tag, implicit, value, start_mark=None, end_mark=None, style=None):
        self.anchor, self.tag, self.implicit, self.value = anchor, tag, implicit, value
        self.start_mark, self.end_mark, self.style = start_mark, end_mark, style


class SequenceStartEvent(CollectionStartEvent):
    pass


class SequenceEndEvent(CollectionEndEvent):
    pass


class MappingStartEvent(CollectionStartEvent):
    pass


class MappingEndEvent(CollectionEndEvent):
    pass
