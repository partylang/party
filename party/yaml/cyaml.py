"""PyYAML's classes over libyaml, by their names. Here there is one reader and one writer, and it is the fast one; but
libyaml has a few ways of its own, and who used these classes gets them: a tab is a blank between things, an empty
text can be a key, characters beyond U+FFFF are always escaped, and no "..." comes after a document that is one word.
The words of its errors are not followed: these classes say what the others say."""
import re

from .dumper import *          # noqa: F403
from .events import AliasEvent, ScalarEvent
from .loader import *          # noqa: F403
from .scanner import BREAK, ScannerError, _blanks, _rest_of_line

__all__ = ["CBaseLoader", "CSafeLoader", "CFullLoader", "CUnsafeLoader", "CLoader", "CBaseDumper", "CSafeDumper", "CDumper"]


class CParser:
    def scan_to_next_token(self):
        while True:
            if self.column == 0 and self.peek() == "\ufeff":
                self.forward()
            while self.peek() == " " or self.peek() == "\t" and (self.flow_level or not self.allow_simple_key):
                self._skip(1)
            if self.peek() == "#":
                self._skip(self._run(_rest_of_line))
            if not self.scan_line_break():
                return
            if not self.flow_level:
                self.allow_simple_key = True

    def scan_plain_spaces(self, indent, start_mark):
        length = self._run(_blanks)
        blanks = self.prefix(length)
        self._skip(length)
        if self.peek() not in BREAK:
            return [blanks] if blanks else []
        line_break, breaks = self.scan_line_break(), []
        self.allow_simple_key = True
        if self._separator():
            return None
        while self.peek() in BREAK + " \t":
            if self.peek() in " \t":
                if self.peek() == "\t" and self.column < indent:
                    raise ScannerError("while scanning a plain scalar", start_mark, "found a tab character that violates indentation", self.get_mark())
                self._skip(1)
            else:
                breaks.append(self.scan_line_break())
                if self._separator():
                    return None
        return self._folded(line_break, breaks)

    def _empty_implicit(self, tag):
        return tag is None


_beyond = re.compile("[\x85\U00010000-\U0010ffff]")


_fine = re.compile("[!#-\\[\\]-~]"), re.compile("[!#-\\[\\]-~\xa1-\u2027\u202a-\ud7ff\ue000-\ufefe\uff00-\ufffd]")


class CEmitter:
    def analyze_scalar(self, scalar):
        how = super().analyze_scalar(scalar)
        if _beyond.search(scalar):
            how.allow_flow_plain = how.allow_block_plain = how.allow_single_quoted = how.allow_block = False
        return how

    def check_simple_key(self):
        event = self.event
        if isinstance(event, ScalarEvent):      # counted in bytes, and without a tag that is not written
            if self.analysis is None:
                self.analysis = self.analyze_scalar(event.value)
            tag = "" if event.tag is None or any(event.implicit) else self.prepare_tag(event.tag)
            return not self.analysis.multiline and len(event.anchor or "") + len(tag) + len(event.value.encode("utf-8", "surrogatepass")) <= 128
        return super().check_simple_key()

    def expect_block_mapping_simple_value(self):
        self._colon(super().expect_block_mapping_simple_value)

    def expect_flow_mapping_simple_value(self):
        self._colon(super().expect_flow_mapping_simple_value)

    def _colon(self, go_on):
        if self._after_alias:               # *id001 : value
            self._put(" ")
        go_on()

    _after_alias = False

    def expect_node(self, root=False, sequence=False, mapping=False, simple_key=False):
        self._after_alias = simple_key and isinstance(self.event, AliasEvent)
        super().expect_node(root, sequence, mapping, simple_key)

    def choose_scalar_style(self):
        event, how = self.event, self._analysed()
        if not event.style and not self.canonical and not any(event.implicit) and not (self.simple_key_context and (how.empty or how.multiline)):
            if how.allow_flow_plain if self.flow_level else how.allow_block_plain:
                return ""                   # its tag is written, so nobody will take it for something else
        return super().choose_scalar_style()

    def process_tag(self):
        event = self.event
        if isinstance(event, ScalarEvent) and event.implicit[0] and not event.implicit[1]:
            if self.style is None:
                self.style = self.choose_scalar_style()
            if self.style:                  # what would be found without quotes needs some now, and gets a bare !
                self.write_indicator("!", True)
                self.prepared_tag = None
                return
        super().process_tag()

    def write_double_quoted(self, text, split=True):
        """Lines are broken at single spaces only."""
        self.write_indicator('"', True)
        fine, spaces, last = _fine[bool(self.allow_unicode)], False, len(text) - 1
        for i, c in enumerate(text):
            if c != " ":
                self._put(c if fine.match(c) else self._escaped(c))
            elif split and not spaces and self.column > self.best_width and 0 < i < last:
                self.write_indent()
                if text[i + 1] == " ":
                    self._put("\\")
            else:
                self._put(c)
            spaces = c == " "
        self.write_indicator('"', False)

    def write_plain(self, text, split=True):
        before = self.open_ended
        super().write_plain(text, split)
        self.open_ended = before


class CBaseLoader(CParser, BaseLoader):
    pass


class CSafeLoader(CParser, SafeLoader):
    pass


class CFullLoader(CParser, FullLoader):
    pass


class CUnsafeLoader(CParser, UnsafeLoader):
    pass


class CLoader(CParser, Loader):
    pass


class CBaseDumper(CEmitter, BaseDumper):
    pass


class CSafeDumper(CEmitter, SafeDumper):
    pass


class CDumper(CEmitter, Dumper):
    pass
