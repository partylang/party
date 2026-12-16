"""From tokens to events, by the grammar of YAML 1.1.

    stream      : document*
    document    : directive* [---] node [...]
    block node  : [anchor] [tag] (scalar | block list | block mapping | list or mapping in brackets), or an alias
    node        : the same without the block collections, inside brackets

`state` is the method that makes the next event, `states` those to go on with when a node is finished, and `marks` the
places where the open collections began. What is left out, as the value in "{a}", is an empty scalar.
"""
from .error import MarkedYAMLError
from .events import *          # noqa: F403
from .scanner import *         # noqa: F403
from .tokens import *          # noqa: F403

__all__ = ["Parser", "ParserError"]


class ParserError(MarkedYAMLError):
    pass


class Parser:
    DEFAULT_TAGS = {"!": "!", "!!": "tag:yaml.org,2002:"}

    def __init__(self):
        self.current_event = self.yaml_version = None
        self.tag_handles = {}
        self.states, self.marks = [], []
        self.state = self.parse_stream_start

    def dispose(self):
        self.states, self.state = [], None

    def peek_event(self):
        if self.current_event is None and self.state:
            self.current_event = self.state()
        return self.current_event

    def check_event(self, *choices):
        if self.current_event is None and self.state:
            self.current_event = self.state()
        return self.current_event is not None and (not choices or isinstance(self.current_event, choices))

    def get_event(self):
        if self.current_event is None and self.state:
            self.current_event = self.state()
        event, self.current_event = self.current_event, None
        return event

    # ---- stream and documents ----

    def parse_stream_start(self):
        token = self.get_token()
        self.state = self.parse_implicit_document_start
        return StreamStartEvent(token.start_mark, token.end_mark, encoding=token.encoding)

    def parse_implicit_document_start(self):
        if self.check_token(DirectiveToken, DocumentStartToken, StreamEndToken):
            return self.parse_document_start()
        self.tag_handles = self.DEFAULT_TAGS
        mark = self.peek_token().start_mark
        self.states.append(self.parse_document_end)
        self.state = self.parse_block_node
        return DocumentStartEvent(mark, mark, explicit=False)

    def parse_document_start(self):
        while self.check_token(DocumentEndToken):
            self.get_token()
        if self.check_token(StreamEndToken):
            token = self.get_token()
            assert not self.states and not self.marks
            self.state = None
            return StreamEndEvent(token.start_mark, token.end_mark)
        start = self.peek_token().start_mark
        version, tags = self.process_directives()
        if not self.check_token(DocumentStartToken):
            token = self.peek_token()
            raise ParserError(None, None, f"expected '<document start>', but found {token.id!r}", token.start_mark)
        end = self.get_token().end_mark
        self.states.append(self.parse_document_end)
        self.state = self.parse_document_content
        return DocumentStartEvent(start, end, explicit=True, version=version, tags=tags)

    def parse_document_end(self):
        start = end = self.peek_token().start_mark
        explicit = self.check_token(DocumentEndToken)
        if explicit:
            end = self.get_token().end_mark
        self.state = self.parse_document_start
        return DocumentEndEvent(start, end, explicit=explicit)

    def parse_document_content(self):
        if self.check_token(DirectiveToken, DocumentStartToken, DocumentEndToken, StreamEndToken):
            self.state = self.states.pop()
            return self.process_empty_scalar(self.peek_token().start_mark)
        return self.parse_block_node()

    def process_directives(self):
        self.yaml_version, self.tag_handles = None, {}
        while self.check_token(DirectiveToken):
            token = self.get_token()
            problem = None
            if token.name == "YAML":
                if self.yaml_version is not None:
                    problem = "found duplicate YAML directive"
                elif token.value[0] != 1:
                    problem = "found incompatible YAML document (version 1.* is required)"
                self.yaml_version = token.value
            elif token.name == "TAG":
                handle, prefix = token.value
                if handle in self.tag_handles:
                    problem = f"duplicate tag handle {handle!r}"
                self.tag_handles[handle] = prefix
            if problem:
                raise ParserError(None, None, problem, token.start_mark)
        found = self.yaml_version, dict(self.tag_handles) or None
        self.tag_handles = {**self.tag_handles, **{h: p for h, p in self.DEFAULT_TAGS.items() if h not in self.tag_handles}}
        return found

    # ---- a node ----

    def parse_block_node(self):
        return self.parse_node(block=True)

    def parse_flow_node(self):
        return self.parse_node()

    def parse_block_node_or_indentless_sequence(self):
        return self.parse_node(block=True, indentless_sequence=True)

    def parse_node(self, block=False, indentless_sequence=False):
        if self.check_token(AliasToken):
            token = self.get_token()
            self.state = self.states.pop()
            return AliasEvent(token.value, token.start_mark, token.end_mark)
        anchor = tag = start = end = tag_mark = None
        for _ in "&!":                          # in either order, each once
            if anchor is None and self.check_token(AnchorToken):
                token = self.get_token()
                anchor = token.value
            elif tag is None and self.check_token(TagToken):
                token = self.get_token()
                tag, tag_mark = token.value, token.start_mark
            else:
                break
            start, end = start or token.start_mark, token.end_mark
        if tag is not None:
            handle, tag = tag
            if handle is not None:
                if handle not in self.tag_handles:
                    raise ParserError("while parsing a node", start, f"found undefined tag handle {handle!r}", tag_mark)
                tag = self.tag_handles[handle] + tag
        token = self.peek_token()
        if start is None:
            start = end = token.start_mark
        implicit = tag is None or tag == "!"
        if indentless_sequence and isinstance(token, BlockEntryToken):
            self.state = self.parse_indentless_sequence_entry
            return SequenceStartEvent(anchor, tag, implicit, start, token.end_mark)
        if isinstance(token, ScalarToken):
            self.get_token()
            self.state = self.states.pop()
            if token.plain and tag is None or tag == "!":
                implicit = True, False          # (what may be left to the resolver: without quotes, with them)
            else:
                implicit = False, tag is None
            return ScalarEvent(anchor, tag, implicit, token.value, start, token.end_mark, style=token.style)
        for kind, event, flow, state in ((FlowSequenceStartToken, SequenceStartEvent, True, self.parse_flow_sequence_first_entry),
                                         (FlowMappingStartToken, MappingStartEvent, True, self.parse_flow_mapping_first_key),
                                         (BlockSequenceStartToken, SequenceStartEvent, False, self.parse_block_sequence_first_entry),
                                         (BlockMappingStartToken, MappingStartEvent, False, self.parse_block_mapping_first_key)):
            if isinstance(token, kind) and (flow or block):
                self.state = state
                return event(anchor, tag, implicit, start, token.end_mark if flow else token.start_mark, flow_style=flow)
        if anchor is None and tag is None:
            raise ParserError(f"while parsing a {'block' if block else 'flow'} node", start, f"expected the node content, but found {token.id!r}", token.start_mark)
        self.state = self.states.pop()
        return ScalarEvent(anchor, tag, (self._empty_implicit(tag), False), "", start, end)

    def _empty_implicit(self, tag):
        """Whether a tag in front of nothing leaves it to the resolver what that is."""
        return tag is None or tag == "!"

    def process_empty_scalar(self, mark):
        return ScalarEvent(None, None, (True, False), "", mark, mark)

    # ---- what all collections have ----

    def _after(self, state, parse, mark, *ends):
        """The next node, and then `state`; or an empty scalar, if one of `ends` is there."""
        if self.check_token(*ends):
            self.state = state
            return self.process_empty_scalar(mark)
        self.states.append(state)
        return parse()

    def _begin(self):
        self.marks.append(self.get_token().start_mark)

    def _finish(self, event):
        token = self.get_token()
        self.state = self.states.pop()
        self.marks.pop()
        return event(token.start_mark, token.end_mark)

    def _expected(self, what, problem):
        token = self.peek_token()
        raise ParserError(f"while parsing a {what}", self.marks[-1], f"{problem} {token.id!r}", token.start_mark)

    # ---- lists and mappings by indentation ----

    def parse_block_sequence_first_entry(self):
        self._begin()
        return self.parse_block_sequence_entry()

    def parse_block_sequence_entry(self):
        if self.check_token(BlockEntryToken):
            mark = self.get_token().end_mark
            return self._after(self.parse_block_sequence_entry, self.parse_block_node, mark, BlockEntryToken, BlockEndToken)
        if not self.check_token(BlockEndToken):
            self._expected("block collection", "expected <block end>, but found")
        return self._finish(SequenceEndEvent)

    def parse_indentless_sequence_entry(self):
        """A list whose dashes are no further right than the key it belongs to."""
        if self.check_token(BlockEntryToken):
            mark = self.get_token().end_mark
            return self._after(self.parse_indentless_sequence_entry, self.parse_block_node, mark, BlockEntryToken, KeyToken, ValueToken, BlockEndToken)
        mark = self.peek_token().start_mark
        self.state = self.states.pop()
        return SequenceEndEvent(mark, mark)

    def parse_block_mapping_first_key(self):
        self._begin()
        return self.parse_block_mapping_key()

    def parse_block_mapping_key(self):
        if self.check_token(KeyToken):
            mark = self.get_token().end_mark
            return self._after(self.parse_block_mapping_value, self.parse_block_node_or_indentless_sequence, mark, KeyToken, ValueToken, BlockEndToken)
        if not self.check_token(BlockEndToken):
            self._expected("block mapping", "expected <block end>, but found")
        return self._finish(MappingEndEvent)

    def parse_block_mapping_value(self):
        if self.check_token(ValueToken):
            mark = self.get_token().end_mark
            return self._after(self.parse_block_mapping_key, self.parse_block_node_or_indentless_sequence, mark, KeyToken, ValueToken, BlockEndToken)
        self.state = self.parse_block_mapping_key
        return self.process_empty_scalar(self.peek_token().start_mark)

    # ---- [...] ----

    def parse_flow_sequence_first_entry(self):
        self._begin()
        return self.parse_flow_sequence_entry(first=True)

    def parse_flow_sequence_entry(self, first=False):
        if not self.check_token(FlowSequenceEndToken):
            if not first:
                if not self.check_token(FlowEntryToken):
                    self._expected("flow sequence", "expected ',' or ']', but got")
                self.get_token()
            if self.check_token(KeyToken):      # [a: b] is a list of one mapping
                token = self.peek_token()
                self.state = self.parse_flow_sequence_entry_mapping_key
                return MappingStartEvent(None, None, True, token.start_mark, token.end_mark, flow_style=True)
            if not self.check_token(FlowSequenceEndToken):
                self.states.append(self.parse_flow_sequence_entry)
                return self.parse_flow_node()
        return self._finish(SequenceEndEvent)

    def parse_flow_sequence_entry_mapping_key(self):
        mark = self.get_token().end_mark
        return self._after(self.parse_flow_sequence_entry_mapping_value, self.parse_flow_node, mark, ValueToken, FlowEntryToken, FlowSequenceEndToken)

    def parse_flow_sequence_entry_mapping_value(self):
        if self.check_token(ValueToken):
            mark = self.get_token().end_mark
            return self._after(self.parse_flow_sequence_entry_mapping_end, self.parse_flow_node, mark, FlowEntryToken, FlowSequenceEndToken)
        self.state = self.parse_flow_sequence_entry_mapping_end
        return self.process_empty_scalar(self.peek_token().start_mark)

    def parse_flow_sequence_entry_mapping_end(self):
        self.state = self.parse_flow_sequence_entry
        mark = self.peek_token().start_mark
        return MappingEndEvent(mark, mark)

    # ---- {...} ----

    def parse_flow_mapping_first_key(self):
        self._begin()
        return self.parse_flow_mapping_key(first=True)

    def parse_flow_mapping_key(self, first=False):
        if not self.check_token(FlowMappingEndToken):
            if not first:
                if not self.check_token(FlowEntryToken):
                    self._expected("flow mapping", "expected ',' or '}', but got")
                self.get_token()
            if self.check_token(KeyToken):
                mark = self.get_token().end_mark
                return self._after(self.parse_flow_mapping_value, self.parse_flow_node, mark, ValueToken, FlowEntryToken, FlowMappingEndToken)
            if not self.check_token(FlowMappingEndToken):
                self.states.append(self.parse_flow_mapping_empty_value)
                return self.parse_flow_node()
        return self._finish(MappingEndEvent)

    def parse_flow_mapping_value(self):
        if self.check_token(ValueToken):
            mark = self.get_token().end_mark
            return self._after(self.parse_flow_mapping_key, self.parse_flow_node, mark, FlowEntryToken, FlowMappingEndToken)
        return self.parse_flow_mapping_empty_value()

    def parse_flow_mapping_empty_value(self):
        self.state = self.parse_flow_mapping_key
        return self.process_empty_scalar(self.peek_token().start_mark)
