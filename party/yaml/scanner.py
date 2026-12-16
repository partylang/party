"""From characters to tokens.

Block structure is in the columns: a token that begins further right than the lists and mappings that are open may open
another, one that begins further left closes some. And a key is only known to be one when its ":" comes, so the place of
everything that might turn out to be a key is kept (possible_simple_keys, one for each depth of brackets) and the tokens
for it are put in later, in front of it.
"""
import re

from .error import MarkedYAMLError
from .tokens import *          # noqa: F403

__all__ = ["Scanner", "ScannerError"]

END = "\0\r\n\x85\u2028\u2029"         # what ends a line, and the text
GAP = END + " \t"
BREAK = END[1:]
HEX = "0123456789ABCDEFabcdef"

_rest_of_line = re.compile(f"[^{END}]*")
_spaces = re.compile(" *")
_blanks = re.compile("[ \t]*")
_word = re.compile("[0-9A-Za-z_-]*")
_digits = re.compile("[0-9]*")
_quoted = re.compile(f"[^'\"\\\\ \t{END}]*")
_until_colon = {False: re.compile(f"[^:{GAP}]*"), True: re.compile(f"[^:,?\\[\\]{{}}{GAP}]*")}
_uri = re.compile(r"[0-9A-Za-z\-;/?:@&=+$,_.!~*'()\[\]]*")


class ScannerError(MarkedYAMLError):
    pass


class SimpleKey:
    """Something that may be a key: the token it would begin with, and where that is."""

    def __init__(self, token_number, required, index, line, column, mark):
        self.token_number, self.required, self.index, self.line, self.column, self.mark = token_number, required, index, line, column, mark


class Scanner:
    ESCAPE_REPLACEMENTS = dict(zip("0abt\tnvfre \"\\/N_LP", "\0\a\b\t\t\n\v\f\r\x1b \"\\/\x85\xa0\u2028\u2029"))
    ESCAPE_CODES = {"x": 2, "u": 4, "U": 8}

    def __init__(self):
        self.done = False
        self.flow_level = 0                 # how many brackets are open
        self.tokens = []                    # made and not yet taken
        self.fetch_stream_start()
        self.tokens_taken = 0
        self.indent, self.indents = -1, []  # the column of the innermost block collection, and those around it
        self.allow_simple_key = True        # whether a key may begin here
        self.possible_simple_keys = {}

    # ---- for the parser ----

    def check_token(self, *choices):
        while self.need_more_tokens():
            self.fetch_more_tokens()
        return bool(self.tokens) and (not choices or isinstance(self.tokens[0], choices))

    def peek_token(self):
        while self.need_more_tokens():
            self.fetch_more_tokens()
        return self.tokens[0] if self.tokens else None

    def get_token(self):
        while self.need_more_tokens():
            self.fetch_more_tokens()
        if self.tokens:
            self.tokens_taken += 1
            return self.tokens.pop(0)

    # ---- one more token ----

    def need_more_tokens(self):
        if self.done:
            return False
        if not self.tokens:
            return True
        if not self.possible_simple_keys:
            return False
        self.stale_possible_simple_keys()       # the first token may still get a key's tokens in front of it
        return self.next_possible_simple_key() == self.tokens_taken

    def fetch_more_tokens(self):
        self.scan_to_next_token()
        self.stale_possible_simple_keys()
        self.unwind_indent(self.column)
        c = self.peek()
        if c == "\0":
            return self.fetch_stream_end()
        if c in "%-." and self.column == 0:
            if c == "%" and self.check_directive():
                return self.fetch_directive()
            if c == "-" and self.check_document_start():
                return self.fetch_document_start()
            if c == "." and self.check_document_end():
                return self.fetch_document_end()
        name = self._SIGNS.get(c)
        if name:
            return getattr(self, name)()
        if c == "-" and self.check_block_entry():
            return self.fetch_block_entry()
        if c == "?" and self.check_key():
            return self.fetch_key()
        if c == ":" and self.check_value():
            return self.fetch_value()
        if not self.flow_level and c in "|>":
            return self.fetch_literal() if c == "|" else self.fetch_folded()
        if self.check_plain():
            return self.fetch_plain()
        raise ScannerError("while scanning for the next token", None, f"found character {c!r} that cannot start any token", self.get_mark())

    _SIGNS = {"[": "fetch_flow_sequence_start", "{": "fetch_flow_mapping_start", "]": "fetch_flow_sequence_end", "}": "fetch_flow_mapping_end",
              ",": "fetch_flow_entry", "*": "fetch_alias", "&": "fetch_anchor", "!": "fetch_tag", "'": "fetch_single", '"': "fetch_double"}

    # ---- keys ----

    def next_possible_simple_key(self):
        first = None
        for key in self.possible_simple_keys.values():
            if first is None or key.token_number < first:
                first = key.token_number
        return first

    def _no_colon(self, key):
        return ScannerError("while scanning a simple key", key.mark, "could not find expected ':'", self.get_mark())

    def stale_possible_simple_keys(self):
        """A key is on one line and has at most 1024 characters."""
        stale = ()
        for level, key in self.possible_simple_keys.items():
            if key.line != self.line or self.index - key.index > 1024:
                if key.required:
                    raise self._no_colon(key)
                stale += (level,)
        for level in stale:
            del self.possible_simple_keys[level]

    def save_possible_simple_key(self):
        if self.allow_simple_key:
            required = not self.flow_level and self.indent == self.column       # in a block mapping, at its column: only a key can be there
            self.remove_possible_simple_key()
            self.possible_simple_keys[self.flow_level] = SimpleKey(self.tokens_taken + len(self.tokens), required, self.index, self.line, self.column, self.get_mark())

    def remove_possible_simple_key(self):
        key = self.possible_simple_keys.get(self.flow_level)
        if key is not None:
            if key.required:
                raise self._no_colon(key)
            del self.possible_simple_keys[self.flow_level]

    # ---- columns ----

    def unwind_indent(self, column):
        if not self.flow_level:
            while self.indent > column:
                mark = self.get_mark()
                self.indent = self.indents.pop()
                self.tokens.append(BlockEndToken(mark, mark))

    def add_indent(self, column):
        if self.indent >= column:
            return False
        self.indents.append(self.indent)
        self.indent = column
        return True

    # ---- each kind of token ----

    def _sign(self, kind, length=1):
        start = self.get_mark()
        self.forward(length)
        self.tokens.append(kind(start, self.get_mark()))

    def fetch_stream_start(self):
        mark = self.get_mark()
        self.tokens.append(StreamStartToken(mark, mark, encoding=self.encoding))

    def fetch_stream_end(self):
        self.unwind_indent(-1)
        self.remove_possible_simple_key()
        self.allow_simple_key = False
        self.possible_simple_keys = {}
        mark = self.get_mark()
        self.tokens.append(StreamEndToken(mark, mark))
        self.done = True

    def fetch_directive(self):
        self.unwind_indent(-1)
        self.remove_possible_simple_key()
        self.allow_simple_key = False
        self.tokens.append(self.scan_directive())

    def fetch_document_start(self):
        self.fetch_document_indicator(DocumentStartToken)

    def fetch_document_end(self):
        self.fetch_document_indicator(DocumentEndToken)

    def fetch_document_indicator(self, TokenClass):
        self.unwind_indent(-1)
        self.remove_possible_simple_key()
        self.allow_simple_key = False
        self._sign(TokenClass, 3)

    def fetch_flow_sequence_start(self):
        self.fetch_flow_collection_start(FlowSequenceStartToken)

    def fetch_flow_mapping_start(self):
        self.fetch_flow_collection_start(FlowMappingStartToken)

    def fetch_flow_collection_start(self, TokenClass):
        self.save_possible_simple_key()         # [a, b]: c
        self.flow_level += 1
        self.allow_simple_key = True
        self._sign(TokenClass)

    def fetch_flow_sequence_end(self):
        self.fetch_flow_collection_end(FlowSequenceEndToken)

    def fetch_flow_mapping_end(self):
        self.fetch_flow_collection_end(FlowMappingEndToken)

    def fetch_flow_collection_end(self, TokenClass):
        self.remove_possible_simple_key()
        self.flow_level -= 1
        self.allow_simple_key = False
        self._sign(TokenClass)

    def fetch_flow_entry(self):
        self.allow_simple_key = True
        self.remove_possible_simple_key()
        self._sign(FlowEntryToken)

    def _open_block(self, kind, what):
        """In a block: a collection opens here, if this is further right than the one that is open."""
        if not self.allow_simple_key:
            raise ScannerError(None, None, f"{what} are not allowed here", self.get_mark())
        if self.add_indent(self.column):
            mark = self.get_mark()
            self.tokens.append(kind(mark, mark))

    def fetch_block_entry(self):
        if not self.flow_level:                 # (in brackets it is wrong, and the parser says so)
            self._open_block(BlockSequenceStartToken, "sequence entries")
        self.allow_simple_key = True
        self.remove_possible_simple_key()
        self._sign(BlockEntryToken)

    def fetch_key(self):
        if not self.flow_level:
            self._open_block(BlockMappingStartToken, "mapping keys")
        self.allow_simple_key = not self.flow_level
        self.remove_possible_simple_key()
        self._sign(KeyToken)

    def fetch_value(self):
        key = self.possible_simple_keys.pop(self.flow_level, None)
        if key is not None:                     # so it was a key: its tokens go in front of it
            at = key.token_number - self.tokens_taken
            self.tokens.insert(at, KeyToken(key.mark, key.mark))
            if not self.flow_level and self.add_indent(key.column):
                self.tokens.insert(at, BlockMappingStartToken(key.mark, key.mark))
            self.allow_simple_key = False
        else:
            if not self.flow_level:
                self._open_block(BlockMappingStartToken, "mapping values")
            self.allow_simple_key = not self.flow_level
            self.remove_possible_simple_key()
        self._sign(ValueToken)

    def _may_be_key(self):
        self.save_possible_simple_key()
        self.allow_simple_key = False

    def fetch_alias(self):
        self._may_be_key()
        self.tokens.append(self.scan_anchor(AliasToken))

    def fetch_anchor(self):
        self._may_be_key()
        self.tokens.append(self.scan_anchor(AnchorToken))

    def fetch_tag(self):
        self._may_be_key()
        self.tokens.append(self.scan_tag())

    def fetch_literal(self):
        self.fetch_block_scalar(style="|")

    def fetch_folded(self):
        self.fetch_block_scalar(style=">")

    def fetch_block_scalar(self, style):
        self.allow_simple_key = True            # a key may follow it, but it is none
        self.remove_possible_simple_key()
        self.tokens.append(self.scan_block_scalar(style))

    def fetch_single(self):
        self.fetch_flow_scalar(style="'")

    def fetch_double(self):
        self.fetch_flow_scalar(style='"')

    def fetch_flow_scalar(self, style):
        self._may_be_key()
        self.tokens.append(self.scan_flow_scalar(style))

    def fetch_plain(self):
        self._may_be_key()
        self.tokens.append(self.scan_plain())   # (which allows a key again if it goes over several lines)

    # ---- what it is that begins here ----

    def check_directive(self):
        return self.column == 0

    def _three(self, sign):
        return self.column == 0 and self.prefix(3) == sign and self.peek(3) in GAP

    def check_document_start(self):
        return self._three("---")

    def check_document_end(self):
        return self._three("...")

    def check_block_entry(self):
        return self.peek(1) in GAP

    def check_key(self):
        return bool(self.flow_level) or self.peek(1) in GAP

    check_value = check_key

    def check_plain(self):
        c = self.peek()
        if c not in GAP + "-?:,[]{}#&*!|>'\"%@`":
            return True
        return self.peek(1) not in GAP and (c == "-" or not self.flow_level and c in "?:")

    # ---- reading them ----

    def _fail(self, what, start, problem):
        raise ScannerError(f"while scanning {what}", start, problem, self.get_mark())

    def scan_to_next_token(self):
        """Over spaces, comments and line breaks. (Not over tabs: they begin no token.)"""
        if self.index == 0 and self.peek() == "\ufeff":
            self.forward()
        while True:
            self._over_spaces()
            c = self.peek()
            if c == "#":
                self._skip(self._run(_rest_of_line))
                c = self.peek()
            if c not in BREAK:
                return
            self.scan_line_break()
            if not self.flow_level:
                self.allow_simple_key = True

    def scan_directive(self):
        start = self.get_mark()
        self.forward()
        name, value = self.scan_directive_name(start), None
        if name == "YAML":
            value = self.scan_yaml_directive_value(start)
        elif name == "TAG":
            value = self.scan_tag_directive_value(start)
        end = self.get_mark()
        if value is None:
            self._skip(self._run(_rest_of_line))
        self.scan_directive_ignored_line(start)
        return DirectiveToken(name, value, start, end)

    def _name(self, what, start, after):
        """Letters, digits, - and _, and then one of `after`."""
        length = self._run(_word)
        if not length:
            self._fail(what, start, f"expected alphabetic or numeric character, but found {self.peek()!r}")
        value = self.prefix(length)
        self._skip(length)
        if self.peek() not in after:
            self._fail(what, start, f"expected alphabetic or numeric character, but found {self.peek()!r}")
        return value

    def scan_directive_name(self, start_mark):
        return self._name("a directive", start_mark, END + " ")

    def scan_yaml_directive_value(self, start_mark):
        self._skip(self._run(_spaces))
        major = self.scan_yaml_directive_number(start_mark)
        if self.peek() != ".":
            self._fail("a directive", start_mark, f"expected a digit or '.', but found {self.peek()!r}")
        self.forward()
        minor = self.scan_yaml_directive_number(start_mark)
        if self.peek() not in END + " ":
            self._fail("a directive", start_mark, f"expected a digit or ' ', but found {self.peek()!r}")
        return major, minor

    def scan_yaml_directive_number(self, start_mark):
        length = self._run(_digits)
        if not length:
            self._fail("a directive", start_mark, f"expected a digit, but found {self.peek()!r}")
        value = int(self.prefix(length))
        self._skip(length)
        return value

    def scan_tag_directive_value(self, start_mark):
        self._skip(self._run(_spaces))
        handle = self.scan_tag_directive_handle(start_mark)
        self._skip(self._run(_spaces))
        return handle, self.scan_tag_directive_prefix(start_mark)

    def scan_tag_directive_handle(self, start_mark):
        value = self.scan_tag_handle("directive", start_mark)
        if self.peek() != " ":
            self._fail("a directive", start_mark, f"expected ' ', but found {self.peek()!r}")
        return value

    def scan_tag_directive_prefix(self, start_mark):
        value = self.scan_tag_uri("directive", start_mark)
        if self.peek() not in END + " ":
            self._fail("a directive", start_mark, f"expected ' ', but found {self.peek()!r}")
        return value

    def _nothing_more(self, what, start):
        """The rest of the line may only be a comment."""
        self._skip(self._run(_spaces))
        if self.peek() == "#":
            self._skip(self._run(_rest_of_line))
        if self.peek() not in END:
            self._fail(what, start, f"expected a comment or a line break, but found {self.peek()!r}")
        self.scan_line_break()

    def scan_directive_ignored_line(self, start_mark):
        self._nothing_more("a directive", start_mark)

    def scan_anchor(self, TokenClass):
        start = self.get_mark()
        what = "an alias" if self.peek() == "*" else "an anchor"
        self.forward()
        value = self._name(what, start, GAP + "?:,]}%@`")
        return TokenClass(value, start, self.get_mark())

    def scan_tag(self):
        start = self.get_mark()
        c = self.peek(1)
        handle = None
        if c == "<":                            # !<tag:yaml.org,2002:str>
            self.forward(2)
            suffix = self.scan_tag_uri("tag", start)
            if self.peek() != ">":
                raise ScannerError("while parsing a tag", start, f"expected '>', but found {self.peek()!r}", self.get_mark())
            self.forward()
        elif c in GAP:                          # ! alone
            suffix = "!"
            self.forward()
        else:                                   # !suffix, or !handle!suffix
            length = 1
            while c not in END + " !":
                length += 1
                c = self.peek(length)
            if c == "!":
                handle = self.scan_tag_handle("tag", start)
            else:
                handle = "!"
                self.forward()
            suffix = self.scan_tag_uri("tag", start)
        if self.peek() not in END + " ":
            self._fail("a tag", start, f"expected ' ', but found {self.peek()!r}")
        return TagToken((handle, suffix), start, self.get_mark())

    def scan_tag_handle(self, name, start_mark):
        if self.peek() != "!":
            self._fail(f"a {name}", start_mark, f"expected '!', but found {self.peek()!r}")
        length = 1
        if self.peek(1) != " ":
            length = self._run(_word, 1)
            c = self.peek(length)
            if c != "!":
                self.forward(length)
                self._fail(f"a {name}", start_mark, f"expected '!', but found {c!r}")
            length += 1
        value = self.prefix(length)
        self.forward(length)
        return value

    def scan_tag_uri(self, name, start_mark):
        parts = []
        while True:
            length = self._run(_uri)
            more = self.peek(length) == "%"
            if length or more:
                parts.append(self.prefix(length))
                self.forward(length)
            if not more:
                break
            parts.append(self.scan_uri_escapes(name, start_mark))
        if not parts:
            raise ScannerError(f"while parsing a {name}", start_mark, f"expected URI, but found {self.peek()!r}", self.get_mark())
        return "".join(parts)

    def scan_uri_escapes(self, name, start_mark):
        codes, mark = [], self.get_mark()
        while self.peek() == "%":
            self.forward()
            for k in range(2):
                if self.peek(k) not in HEX:
                    self._fail(f"a {name}", start_mark, f"expected URI escape sequence of 2 hexadecimal numbers, but found {self.peek(k)!r}")
            codes.append(int(self.prefix(2), 16))
            self.forward(2)
        try:
            return bytes(codes).decode("utf-8")
        except UnicodeDecodeError as e:
            raise ScannerError(f"while scanning a {name}", start_mark, str(e), mark)

    # ---- | and > ----

    def scan_block_scalar(self, style):
        parts, start = [], self.get_mark()
        self.forward()
        chomping, increment = self.scan_block_scalar_indicators(start)
        self.scan_block_scalar_ignored_line(start)
        least = max(self.indent + 1, 1)
        if increment is None:
            breaks, most, end = self.scan_block_scalar_indentation()
            indent = max(least, most)
        else:
            indent = least + increment - 1
            breaks, end = self.scan_block_scalar_breaks(indent)
        line_break = ""
        while self.column == indent and self.peek() != "\0":
            parts += breaks
            flush = self.peek() not in " \t"            # a line that begins with a blank keeps its breaks when folded
            length = self._run(_rest_of_line)
            parts.append(self.prefix(length))
            self._skip(length)
            line_break = self.scan_line_break()
            breaks, end = self.scan_block_scalar_breaks(indent)
            if self.column != indent or self.peek() == "\0":
                break
            if style == ">" and line_break == "\n" and flush and self.peek() not in " \t":
                if not breaks:
                    parts.append(" ")
            else:
                parts.append(line_break)
        if chomping is not False:
            parts.append(line_break)
        if chomping:
            parts += breaks
        return ScalarToken("".join(parts), False, start, end, style)

    def _chomping(self):
        c = self.peek()
        if c not in "+-":
            return None
        self.forward()
        return c == "+"

    def _increment(self, start):
        c = self.peek()
        if c not in "0123456789":
            return None
        if c == "0":
            self._fail("a block scalar", start, "expected indentation indicator in the range 1-9, but found 0")
        self.forward()
        return int(c)

    def scan_block_scalar_indicators(self, start_mark):
        """|+2 or |2+: what becomes of the breaks at the end (True: all stay, False: none, None: one), and the indentation."""
        chomping = self._chomping()
        increment = self._increment(start_mark)
        if chomping is None and increment is not None:
            chomping = self._chomping()
        if self.peek() not in END + " ":
            self._fail("a block scalar", start_mark, f"expected chomping or indentation indicators, but found {self.peek()!r}")
        return chomping, increment

    def scan_block_scalar_ignored_line(self, start_mark):
        self._nothing_more("a block scalar", start_mark)

    def scan_block_scalar_indentation(self):
        """The empty lines in front, and the furthest column their spaces and those of the first line reach."""
        breaks, most, end = [], 0, self.get_mark()
        while self.peek() in BREAK + " ":
            if self.peek() == " ":
                self._skip(self._run(_spaces))
                most = max(most, self.column)
            else:
                breaks.append(self.scan_line_break())
                end = self.get_mark()
        return breaks, most, end

    def _to_column(self, indent):
        if self.column < indent and self.peek() == " ":
            self._skip(min(self._run(_spaces), indent - self.column))

    def scan_block_scalar_breaks(self, indent):
        breaks, end = [], self.get_mark()
        self._to_column(indent)
        while self.peek() in BREAK:
            breaks.append(self.scan_line_break())
            end = self.get_mark()
            self._to_column(indent)
        return breaks, end

    # ---- ' and " ----

    def scan_flow_scalar(self, style):
        double, start, quote = style == '"', self.get_mark(), self.peek()
        self.forward()
        parts = self.scan_flow_scalar_non_spaces(double, start)
        while self.peek() != quote:
            parts += self.scan_flow_scalar_spaces(double, start)
            parts += self.scan_flow_scalar_non_spaces(double, start)
        self.forward()
        return ScalarToken("".join(parts), False, start, self.get_mark(), style)

    def scan_flow_scalar_non_spaces(self, double, start_mark):
        parts = []
        while True:
            length = self._run(_quoted)
            if length:
                parts.append(self.prefix(length))
                self._skip(length)
            c = self.peek()
            if double and c == "\\":
                self.forward()
                parts += self._escape(start_mark)
            elif c == "'" and not double and self.peek(1) == "'":
                parts.append("'")
                self.forward(2)
            elif c in ("'" if double else '"\\'):
                parts.append(c)
                self.forward()
            else:
                return parts

    def _escape(self, start):
        c = self.peek()
        if c in self.ESCAPE_REPLACEMENTS:
            self.forward()
            return [self.ESCAPE_REPLACEMENTS[c]]
        if c in self.ESCAPE_CODES:
            length = self.ESCAPE_CODES[c]
            self.forward()
            for k in range(length):
                if self.peek(k) not in HEX:
                    self._fail("a double-quoted scalar", start, f"expected escape sequence of {length} hexadecimal numbers, but found {self.peek(k)!r}")
            code = chr(int(self.prefix(length), 16))
            self.forward(length)
            return [code]
        if c in BREAK:
            self.scan_line_break()
            return self.scan_flow_scalar_breaks(True, start)
        self._fail("a double-quoted scalar", start, f"found unknown escape character {c!r}")

    def scan_flow_scalar_spaces(self, double, start_mark):
        length = self._run(_blanks)
        blanks = self.prefix(length)
        self._skip(length)
        c = self.peek()
        if c == "\0":
            self._fail("a quoted scalar", start_mark, "found unexpected end of stream")
        if c not in BREAK:
            return [blanks]
        return self._folded(self.scan_line_break(), self.scan_flow_scalar_breaks(double, start_mark))

    def _folded(self, line_break, breaks):
        """One line break is a space; of several the first goes."""
        if line_break != "\n":
            return [line_break, *breaks]
        return breaks or [" "]

    def _separator(self):
        return self.prefix(3) in ("---", "...") and self.peek(3) in GAP

    def scan_flow_scalar_breaks(self, double, start_mark):
        breaks = []
        while True:
            if self._separator():
                self._fail("a quoted scalar", start_mark, "found unexpected document separator")
            self._skip(self._run(_blanks))
            if self.peek() not in BREAK:
                return breaks
            breaks.append(self.scan_line_break())

    # ---- without quotes ----

    def scan_plain(self):
        parts, spaces = [], []
        start = end = self.get_mark()
        flow = bool(self.flow_level)
        pattern, after = _until_colon[flow], GAP + (",[]{}" if flow else "")
        indent = self.indent + 1
        while self.peek() != "#":
            length = pattern.match(self.buffer, self.pointer).end() - self.pointer
            if self.pointer + length + 1 >= len(self.buffer):
                length = self._run(pattern)
            while self.peek(length) == ":" and self.peek(length + 1) not in after:      # a:b
                length = self._run(pattern, length + 1)
            if not length:
                break
            self.allow_simple_key = False
            parts += spaces
            parts.append(self.prefix(length))
            self._skip(length)
            end = self.get_mark()
            spaces = self.scan_plain_spaces(indent, start)
            if not spaces or self.peek() == "#" or not flow and self.column < indent:
                break
        return ScalarToken("".join(parts), True, start, end)

    def scan_plain_spaces(self, indent, start_mark):
        """What is between two words: spaces, or line breaks. Nothing if a document ends here."""
        at = self.index
        self._over_spaces()
        if self.peek() not in BREAK:
            return [" " * (self.index - at)] if self.index > at else []
        line_break, breaks = self.scan_line_break(), []
        self.allow_simple_key = True
        if self._separator():
            return None
        while self.peek() in BREAK + " ":
            if self.peek() == " ":
                self._over_spaces()
            else:
                breaks.append(self.scan_line_break())
                if self._separator():
                    return None
        return self._folded(line_break, breaks)

    def scan_line_break(self):
        """Over one line break, if one is here: \\r\\n, \\r, \\n and \\x85 all count as \\n, the other two stay what they are."""
        c = self.peek()
        if c in "\r\n\x85":
            self.forward(2 if c == "\r" and self.prefix(2) == "\r\n" else 1)
            return "\n"
        if c in "\u2028\u2029":
            self.forward()
            return c
        return ""
