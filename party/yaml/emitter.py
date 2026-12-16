"""From events to text.

    stream      : document*
    document    : [--- ] node [...]
    node        : *alias, or [&anchor] [!tag] scalar, list or mapping
    flow        : [a, b]  {a: b, ? c : d}
    block       : - a  and  a: b, one to a line; "? a" and ": b" on lines of their own where the key is no simple one

Whether a list is empty and whether a key is simple can only be seen from what follows, so a few events are held back
(need_more_events). `state` is the method for the next event and `states` those to go on with after a node.
"""
import re

from .error import YAMLError
from .events import *          # noqa: F403

__all__ = ["Emitter", "EmitterError"]

BREAKS = "\n\x85\u2028\u2029"
GAP = "\0 \t\r" + BREAKS


class EmitterError(YAMLError):
    pass


class ScalarAnalysis:
    """In which ways a text can be written."""

    def __init__(self, scalar, empty, multiline, allow_flow_plain, allow_block_plain, allow_single_quoted, allow_double_quoted, allow_block):
        self.scalar, self.empty, self.multiline = scalar, empty, multiline
        self.allow_flow_plain, self.allow_block_plain = allow_flow_plain, allow_block_plain
        self.allow_single_quoted, self.allow_double_quoted, self.allow_block = allow_single_quoted, allow_double_quoted, allow_block


_simple = re.compile("[0-9A-Za-z_/](?:[0-9A-Za-z_/. +=-]*[0-9A-Za-z_/.+=-])?")
_first_in_flow = re.compile("[#,\\[\\]{}&*!|>'\"%@`?:]")
_first_in_block = re.compile(f"[#,\\[\\]{{}}&*!|>'\"%@`]|[?:-](?:[{GAP}]|$)")
_later_in_flow = re.compile("[,?\\[\\]{}:]")
_later_in_block = re.compile(f":(?:[{GAP}]|$)|(?<=[{GAP}])#")
_special = re.compile("[^\n\x20-\x7e\x85\xa0-\ud7ff\ue000-\ufffd\U00010000-\U0010fffe]|\ufeff")
_not_ascii = re.compile("[^\n\x20-\x7e]")
_a_break = re.compile(f"[{BREAKS}]")
_break_space = re.compile(f"[{BREAKS}] ")
_space_break = re.compile(f" [{BREAKS}]")
_quotes = re.compile("'|[^']+")
_pieces = re.compile(f" +|[{BREAKS}]+|[^ {BREAKS}]+")


class Emitter:
    DEFAULT_TAG_PREFIXES = {"!": "!", "tag:yaml.org,2002:": "!!"}
    ESCAPE_REPLACEMENTS = dict(zip("\0\a\b\t\n\v\f\r\x1b\"\\\x85\xa0\u2028\u2029", "0abtnvfre\"\\N_LP"))

    def __init__(self, stream, canonical=None, indent=None, width=None, allow_unicode=None, line_break=None):
        self.stream, self.encoding = stream, None
        self.states, self.state = [], self.expect_stream_start
        self.events, self.event = [], None
        self.indents, self.indent = [], None
        self.flow_level = 0
        self.root_context = self.sequence_context = self.mapping_context = self.simple_key_context = False
        self.line = self.column = 0
        self.whitespace = True              # whether the last thing written was a space or a break
        self.indention = True               # whether only spaces, "-", "?" and ":" are on the line
        self.open_ended = False             # whether the document needs "..." after it
        self.canonical, self.allow_unicode = canonical, allow_unicode
        self.best_indent = indent if indent and 1 < indent < 10 else 2
        self.best_width = width if width and width > self.best_indent * 2 else 80
        self.best_line_break = line_break if line_break in ("\r", "\n", "\r\n") else "\n"
        self.tag_prefixes = self.prepared_anchor = self.prepared_tag = self.analysis = self.style = None

    def dispose(self):
        self.states, self.state = [], None

    def emit(self, event):
        self.events.append(event)
        while not self.need_more_events():
            self.event = self.events.pop(0)
            self.state()
            self.event = None

    def need_more_events(self):
        if not self.events:
            return True
        first = self.events[0]
        if isinstance(first, ScalarEvent):
            return False
        if isinstance(first, MappingStartEvent):
            return self.need_events(3)
        if isinstance(first, SequenceStartEvent):
            return self.need_events(2)
        return isinstance(first, DocumentStartEvent) and self.need_events(1)

    def need_events(self, count):
        """Whether fewer than `count` events follow the first, and what it began is not over."""
        depth = 0
        for event in self.events[1:]:
            if isinstance(event, (DocumentStartEvent, CollectionStartEvent)):
                depth += 1
            elif isinstance(event, (DocumentEndEvent, CollectionEndEvent)):
                depth -= 1
            elif isinstance(event, StreamEndEvent):
                depth = -1
            if depth < 0:
                return False
        return len(self.events) <= count

    def increase_indent(self, flow=False, indentless=False):
        self.indents.append(self.indent)
        if self.indent is None:
            self.indent = self.best_indent if flow else 0
        elif not indentless:
            self.indent += self.best_indent

    def _wrong(self, wanted):
        raise EmitterError(f"expected {wanted}, but got {self.event}")

    # ---- stream and documents ----

    def expect_stream_start(self):
        if not isinstance(self.event, StreamStartEvent):
            self._wrong("StreamStartEvent")
        if self.event.encoding and not hasattr(self.stream, "encoding"):
            self.encoding = self.event.encoding
        self.write_stream_start()
        self.state = self.expect_first_document_start

    def expect_nothing(self):
        self._wrong("nothing")

    def expect_first_document_start(self):
        return self.expect_document_start(first=True)

    def expect_document_start(self, first=False):
        event = self.event
        if isinstance(event, StreamEndEvent):
            if self.open_ended:
                self._end_of_document()
            self.write_stream_end()
            self.state = self.expect_nothing
            return
        if not isinstance(event, DocumentStartEvent):
            self._wrong("DocumentStartEvent")
        if (event.version or event.tags) and self.open_ended:
            self._end_of_document()
        if event.version:
            self.write_version_directive(self.prepare_version(event.version))
        self.tag_prefixes = self.DEFAULT_TAG_PREFIXES.copy()
        for handle in sorted(event.tags or ()):
            prefix = event.tags[handle]
            self.tag_prefixes[prefix] = handle
            handle = self.prepare_tag_handle(handle)
            self.write_tag_directive(handle, self.prepare_tag_prefix(prefix))
        if not first or event.explicit or self.canonical or event.version or event.tags or self.check_empty_document():
            self.write_indent()
            self.write_indicator("---", True)
            if self.canonical:
                self.write_indent()
        self.state = self.expect_document_root

    def _end_of_document(self):
        self.write_indicator("...", True)
        self.write_indent()

    def expect_document_end(self):
        if not isinstance(self.event, DocumentEndEvent):
            self._wrong("DocumentEndEvent")
        self.write_indent()
        if self.event.explicit:
            self._end_of_document()
        self.flush_stream()
        self.state = self.expect_document_start

    def expect_document_root(self):
        self.states.append(self.expect_document_end)
        self.expect_node(root=True)

    # ---- nodes ----

    def expect_node(self, root=False, sequence=False, mapping=False, simple_key=False):
        self.root_context, self.sequence_context, self.mapping_context, self.simple_key_context = root, sequence, mapping, simple_key
        event = self.event
        if isinstance(event, AliasEvent):
            return self.expect_alias()
        if not isinstance(event, (ScalarEvent, CollectionStartEvent)):
            self._wrong("NodeEvent")
        self.process_anchor("&")
        self.process_tag()
        if isinstance(event, ScalarEvent):
            return self.expect_scalar()
        flow = self.flow_level or self.canonical or event.flow_style
        if isinstance(event, SequenceStartEvent):
            self.expect_flow_sequence() if flow or self.check_empty_sequence() else self.expect_block_sequence()
        elif isinstance(event, MappingStartEvent):
            self.expect_flow_mapping() if flow or self.check_empty_mapping() else self.expect_block_mapping()

    def expect_alias(self):
        if self.event.anchor is None:
            raise EmitterError("anchor is not specified for alias")
        self.process_anchor("*")
        self.state = self.states.pop()

    def expect_scalar(self):
        self.increase_indent(flow=True)
        self.process_scalar()
        self.indent = self.indents.pop()
        self.state = self.states.pop()

    def _open_flow(self, sign, state):
        self.write_indicator(sign, True, whitespace=True)
        self.flow_level += 1
        self.increase_indent(flow=True)
        self.state = state

    def _close_flow(self, sign, first):
        self.indent = self.indents.pop()
        self.flow_level -= 1
        if self.canonical and not first:
            self.write_indicator(",", False)
            self.write_indent()
        self.write_indicator(sign, False)
        self.state = self.states.pop()

    def _next_in_flow(self, first):
        if not first:
            self.write_indicator(",", False)
        if self.canonical or self.column > self.best_width:
            self.write_indent()

    def expect_flow_sequence(self):
        self._open_flow("[", self.expect_first_flow_sequence_item)

    def expect_first_flow_sequence_item(self):
        self._flow_item(True)

    def expect_flow_sequence_item(self):
        self._flow_item(False)

    def _flow_item(self, first):
        if isinstance(self.event, SequenceEndEvent):
            return self._close_flow("]", first)
        self._next_in_flow(first)
        self.states.append(self.expect_flow_sequence_item)
        self.expect_node(sequence=True)

    def expect_flow_mapping(self):
        self._open_flow("{", self.expect_first_flow_mapping_key)

    def expect_first_flow_mapping_key(self):
        self._flow_key(True)

    def expect_flow_mapping_key(self):
        self._flow_key(False)

    def _flow_key(self, first):
        if isinstance(self.event, MappingEndEvent):
            return self._close_flow("}", first)
        self._next_in_flow(first)
        if not self.canonical and self.check_simple_key():
            self.states.append(self.expect_flow_mapping_simple_value)
            self.expect_node(mapping=True, simple_key=True)
        else:
            self.write_indicator("?", True)
            self.states.append(self.expect_flow_mapping_value)
            self.expect_node(mapping=True)

    def expect_flow_mapping_simple_value(self):
        self.write_indicator(":", False)
        self.states.append(self.expect_flow_mapping_key)
        self.expect_node(mapping=True)

    def expect_flow_mapping_value(self):
        if self.canonical or self.column > self.best_width:
            self.write_indent()
        self.write_indicator(":", True)
        self.states.append(self.expect_flow_mapping_key)
        self.expect_node(mapping=True)

    def expect_block_sequence(self):
        self.increase_indent(flow=False, indentless=self.mapping_context and not self.indention)      # the dashes of a key's list are under the key
        self.state = self.expect_first_block_sequence_item

    def expect_first_block_sequence_item(self):
        return self.expect_block_sequence_item(first=True)

    def _close_block(self):
        self.indent = self.indents.pop()
        self.state = self.states.pop()

    def expect_block_sequence_item(self, first=False):
        if not first and isinstance(self.event, SequenceEndEvent):
            return self._close_block()
        self.write_indent()
        self.write_indicator("-", True, indention=True)
        self.states.append(self.expect_block_sequence_item)
        self.expect_node(sequence=True)

    def expect_block_mapping(self):
        self.increase_indent(flow=False)
        self.state = self.expect_first_block_mapping_key

    def expect_first_block_mapping_key(self):
        return self.expect_block_mapping_key(first=True)

    def expect_block_mapping_key(self, first=False):
        if not first and isinstance(self.event, MappingEndEvent):
            return self._close_block()
        self.write_indent()
        if self.check_simple_key():
            self.states.append(self.expect_block_mapping_simple_value)
            self.expect_node(mapping=True, simple_key=True)
        else:
            self.write_indicator("?", True, indention=True)
            self.states.append(self.expect_block_mapping_value)
            self.expect_node(mapping=True)

    def expect_block_mapping_simple_value(self):
        self.write_indicator(":", False)
        self.states.append(self.expect_block_mapping_key)
        self.expect_node(mapping=True)

    def expect_block_mapping_value(self):
        self.write_indent()
        self.write_indicator(":", True, indention=True)
        self.states.append(self.expect_block_mapping_key)
        self.expect_node(mapping=True)

    # ---- looking ahead ----

    def _empty(self, begin, end):
        return isinstance(self.event, begin) and bool(self.events) and isinstance(self.events[0], end)

    def check_empty_sequence(self):
        return self._empty(SequenceStartEvent, SequenceEndEvent)

    def check_empty_mapping(self):
        return self._empty(MappingStartEvent, MappingEndEvent)

    def check_empty_document(self):
        if not self._empty(DocumentStartEvent, ScalarEvent):
            return False
        node = self.events[0]
        return node.anchor is None and node.tag is None and node.implicit and node.value == ""

    def check_simple_key(self):
        """A key that can stand in front of ": " on its line: short, not empty, without line breaks."""
        event, length = self.event, 0
        if isinstance(event, NodeEvent) and event.anchor is not None:
            if self.prepared_anchor is None:
                self.prepared_anchor = self.prepare_anchor(event.anchor)
            length += len(self.prepared_anchor)
        if isinstance(event, (ScalarEvent, CollectionStartEvent)) and event.tag is not None:
            if self.prepared_tag is None:
                self.prepared_tag = self.prepare_tag(event.tag)
            length += len(self.prepared_tag)
        simple = isinstance(event, AliasEvent)
        if isinstance(event, ScalarEvent):
            length += len(self._analysed().scalar)
            simple = not self.analysis.empty and not self.analysis.multiline
        return length < 128 and (simple or self.check_empty_sequence() or self.check_empty_mapping())

    # ---- what stands in front of a node ----

    def process_anchor(self, indicator):
        if self.event.anchor is not None:
            if self.prepared_anchor is None:
                self.prepared_anchor = self.prepare_anchor(self.event.anchor)
            if self.prepared_anchor:
                self.write_indicator(indicator + self.prepared_anchor, True)
        self.prepared_anchor = None

    def process_tag(self):
        """Writes the tag, unless a reader finds it by itself."""
        event, tag = self.event, self.event.tag
        if isinstance(event, ScalarEvent):
            if self.style is None:
                self.style = self.choose_scalar_style()
            found = event.implicit[0] if self.style == "" else event.implicit[1]
            if found and (not self.canonical or tag is None):
                self.prepared_tag = None
                return
            if event.implicit[0] and tag is None:
                tag, self.prepared_tag = "!", None
        elif event.implicit and (not self.canonical or tag is None):
            self.prepared_tag = None
            return
        if tag is None:
            raise EmitterError("tag is not specified")
        if self.prepared_tag is None:
            self.prepared_tag = self.prepare_tag(tag)
        if self.prepared_tag:
            self.write_indicator(self.prepared_tag, True)
        self.prepared_tag = None

    def _analysed(self):
        if self.analysis is None:
            self.analysis = self.analyze_scalar(self.event.value)
        return self.analysis

    def choose_scalar_style(self):
        how, event = self._analysed(), self.event
        if event.style == '"' or self.canonical:
            return '"'
        if not event.style and event.implicit[0] and not (self.simple_key_context and (how.empty or how.multiline)):
            if how.allow_flow_plain if self.flow_level else how.allow_block_plain:
                return ""
        if event.style and event.style in "|>" and not self.flow_level and not self.simple_key_context and how.allow_block:
            return event.style
        if (not event.style or event.style == "'") and how.allow_single_quoted and not (self.simple_key_context and how.multiline):
            return "'"
        return '"'

    def process_scalar(self):
        text = self._analysed().scalar
        if self.style is None:
            self.style = self.choose_scalar_style()
        split = not self.simple_key_context
        if self.style == '"':
            self.write_double_quoted(text, split)
        elif self.style == "'":
            self.write_single_quoted(text, split)
        elif self.style == ">":
            self.write_folded(text)
        elif self.style == "|":
            self.write_literal(text)
        else:
            self.write_plain(text, split)
        self.analysis = self.style = None

    # ---- checking and preparing ----

    def prepare_version(self, version):
        major, minor = version
        if major != 1:
            raise EmitterError(f"unsupported YAML version: {major:d}.{minor:d}")
        return f"{major:d}.{minor:d}"

    def prepare_tag_handle(self, handle):
        if not handle:
            raise EmitterError("tag handle must not be empty")
        if handle[0] != "!" or handle[-1] != "!":
            raise EmitterError(f"tag handle must start and end with '!': {handle!r}")
        self._only_words(handle[1:-1], "tag handle", handle)
        return handle

    def _only_words(self, text, what, whole):
        bad = re.search("[^0-9A-Za-z_-]", text)
        if bad:
            raise EmitterError(f"invalid character {bad.group()!r} in the {what}: {whole!r}")

    def prepare_tag_prefix(self, prefix):
        if not prefix:
            raise EmitterError("tag prefix must not be empty")
        bad = re.search(r"[^0-9A-Za-z\-;/?!:@&=+$,_.~*'()\[\]]", prefix)
        if bad:
            ord(bad.group().encode("utf-8")[0])         # (PyYAML stops here too, with this TypeError)
        return prefix

    def prepare_tag(self, tag):
        if not tag:
            raise EmitterError("tag must not be empty")
        if tag == "!":
            return tag
        handle, suffix = None, tag
        for prefix in sorted(self.tag_prefixes):
            if tag.startswith(prefix) and (prefix == "!" or len(prefix) < len(tag)):
                handle, suffix = self.tag_prefixes[prefix], tag[len(prefix):]
        fine = r"[^0-9A-Za-z\-;/?:@&=+$,_.~*'()\[\]%s]" % ("" if handle == "!" else "!")
        suffix = re.sub(fine, lambda c: "".join("%%%02X" % b for b in c.group().encode("utf-8")), suffix)
        return f"{handle}{suffix}" if handle else f"!<{suffix}>"

    def prepare_anchor(self, anchor):
        if not anchor:
            raise EmitterError("anchor must not be empty")
        self._only_words(anchor, "anchor", anchor)
        return anchor

    def analyze_scalar(self, scalar):
        if not scalar:
            return ScalarAnalysis(scalar, True, False, False, True, True, True, False)
        if _simple.fullmatch(scalar):           # most of them
            return ScalarAnalysis(scalar, False, False, True, True, True, True, True)
        marks = scalar.startswith(("---", "..."))
        in_flow = marks or _first_in_flow.match(scalar) or _later_in_flow.search(scalar, 1) or _first_in_block.match(scalar) or _later_in_block.search(scalar, 1)
        in_block = marks or _first_in_block.match(scalar) or _later_in_block.search(scalar, 1)
        breaks = bool(_a_break.search(scalar))
        edge = scalar[0] in " " + BREAKS or scalar[-1] in " " + BREAKS
        break_space = breaks and _break_space.search(scalar)
        odd = (_special.search(scalar) if self.allow_unicode else _not_ascii.search(scalar)) or breaks and _space_break.search(scalar)
        plain = not (edge or breaks or odd)
        return ScalarAnalysis(scalar, False, breaks, allow_flow_plain=plain and not in_flow, allow_block_plain=plain and not in_block,
                              allow_single_quoted=not (break_space or odd), allow_double_quoted=True, allow_block=not (scalar[-1] == " " or odd))

    # ---- writing ----

    def flush_stream(self):
        if hasattr(self.stream, "flush"):
            self.stream.flush()

    def _write(self, data):
        self.stream.write(data.encode(self.encoding) if self.encoding else data)

    def _put(self, data):
        self.column += len(data)
        self._write(data)

    def write_stream_start(self):
        if self.encoding and self.encoding.startswith("utf-16"):
            self.stream.write("\ufeff".encode(self.encoding))

    def write_stream_end(self):
        self.flush_stream()

    def write_indicator(self, indicator, need_whitespace, whitespace=False, indention=False):
        data = " " + indicator if need_whitespace and not self.whitespace else indicator
        self.whitespace = whitespace
        self.indention = self.indention and indention
        self.open_ended = False
        self._put(data)

    def write_indent(self):
        indent = self.indent or 0
        if not self.indention or self.column > indent or self.column == indent and not self.whitespace:
            self.write_line_break()
        if self.column < indent:
            self.whitespace = True
            self._put(" " * (indent - self.column))

    def write_line_break(self, data=None):
        self.whitespace = self.indention = True
        self.line += 1
        self.column = 0
        self._write(self.best_line_break if data is None else data)

    def write_version_directive(self, version_text):
        self._write(f"%YAML {version_text}")
        self.write_line_break()

    def write_tag_directive(self, handle_text, prefix_text):
        self._write(f"%TAG {handle_text} {prefix_text}")
        self.write_line_break()

    def _breaks(self, piece):
        for c in piece:
            self.write_line_break(None if c == "\n" else c)

    def write_single_quoted(self, text, split=True):
        self.write_indicator("'", True)
        for found in _pieces.finditer(text):
            piece = found.group()
            if piece[0] == " ":
                if len(piece) == 1 and self.column > self.best_width and split and found.start() and found.end() != len(text):
                    self.write_indent()
                else:
                    self._put(piece)
            elif piece[0] in BREAKS:
                if piece[0] == "\n":            # one break would be read as a space
                    self.write_line_break()
                self._breaks(piece)
                self.write_indent()
            else:
                for part in _quotes.findall(piece):         # (piece by piece: in UTF-16 each one written gets a mark in front)
                    self._put("''" if part == "'" else part)
        self.write_indicator("'", False)

    def _escaped(self, c):
        if c in self.ESCAPE_REPLACEMENTS:
            return "\\" + self.ESCAPE_REPLACEMENTS[c]
        code = ord(c)
        return "\\x%02X" % code if code <= 0xFF else "\\u%04X" % code if code <= 0xFFFF else "\\U%08X" % code

    def write_double_quoted(self, text, split=True):
        self.write_indicator('"', True)
        fine = re.compile("[\x20!#-\\[\\]-\x7e" + ("\xa0-\u2027\u202a-\ud7ff\ue000-\ufefe\uff00-\ufffd" if self.allow_unicode else "") + "]")
        start, last = 0, len(text) - 1
        for end in range(len(text) + 1):
            c = text[end] if end <= last else None
            if c is None or not fine.match(c):
                if start < end:
                    self._put(text[start:end])
                    start = end
                if c is not None:
                    self._put(self._escaped(c))
                    start = end + 1
            if 0 < end < last and (c == " " or start >= end) and self.column + end - start > self.best_width and split:
                self._put(text[start:end] + "\\")       # goes on in the next line
                start = max(start, end)
                self.write_indent()
                self.whitespace = self.indention = False
                if text[start] == " ":
                    self._put("\\")
        self.write_indicator('"', False)

    def determine_block_hints(self, text):
        hints = ""
        if text:
            if text[0] in " " + BREAKS:
                hints = str(self.best_indent)
            if text[-1] not in BREAKS:
                hints += "-"
            elif len(text) == 1 or text[-2] in BREAKS:
                hints += "+"
        return hints

    def _block_begins(self, sign, text):
        hints = self.determine_block_hints(text)
        self.write_indicator(sign + hints, True)
        if hints.endswith("+"):
            self.open_ended = True
        self.write_line_break()

    def write_folded(self, text):
        self._block_begins(">", text)
        blank = True                            # whether the last line began with a space: its break is kept as it is
        pieces = _pieces.findall(text)
        if not pieces or pieces[0][0] not in BREAKS:
            pieces.insert(0, "")                # (the text begins as if a break had just been)
        for i, piece in enumerate(pieces):
            after = pieces[i + 1][0] if i + 1 < len(pieces) else None
            if not piece or piece[0] in BREAKS:
                if not blank and after is not None and after != " " and piece[0] == "\n":
                    self.write_line_break()
                blank = after == " "
                self._breaks(piece)
                if after is not None:
                    self.write_indent()
            elif piece[0] == " " and len(piece) == 1 and self.column > self.best_width:
                self.write_indent()
            else:
                self._put(piece)
                if after is None and piece[0] != " ":
                    self.write_line_break()

    def write_literal(self, text):
        self._block_begins("|", text)
        for i, line in enumerate(re.split(f"([{BREAKS}]+)", text)):
            if i % 2:
                self._breaks(line)
            elif line:
                self.write_indent()
                self._write(line)
        if text and text[-1] not in BREAKS:
            self.write_line_break()

    def write_plain(self, text, split=True):
        if self.root_context:
            self.open_ended = True
        if not text:
            return
        if not self.whitespace:
            self._put(" ")
        self.whitespace = self.indention = False
        for piece in _pieces.findall(text):
            if piece[0] in BREAKS:
                if piece[0] == "\n":
                    self.write_line_break()
                self._breaks(piece)
            elif piece != " " or self.column <= self.best_width or not split:
                self._put(piece)
                continue
            self.write_indent()
            self.whitespace = self.indention = False
