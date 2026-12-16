"""The text itself: from a str, from bytes in UTF-8 or UTF-16, or from a file, read as far as it is needed."""
import codecs
import re

from .error import Mark, YAMLError

__all__ = ["Reader", "ReaderError"]

_BREAKS = "\n\x85\u2028\u2029"
_spaces = re.compile(" *")


class ReaderError(YAMLError):
    def __init__(self, name, position, character, encoding, reason):
        self.name, self.position, self.character, self.encoding, self.reason = name, position, character, encoding, reason

    def __str__(self):
        where = f'  in "{self.name}", position {self.position:d}'
        if isinstance(self.character, bytes):
            return "'%s' codec can't decode byte #x%02x: %s\n" % (self.encoding, ord(self.character), self.reason) + where
        return "unacceptable character #x%04x: %s\n" % (self.character, self.reason) + where


class Reader(object):
    """buffer[pointer] is the next character; index, line and column say where that is in the whole. After the last
    one comes a NUL, which cannot be in a YAML text."""

    NON_PRINTABLE = re.compile("[^\t\n\r\x20-\x7e\x85\xa0-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")

    def __init__(self, stream):
        self.name = self.stream = self.raw_buffer = self.raw_decode = self.encoding = None
        self.buffer = ""
        self.pointer = self.index = self.line = self.column = self.stream_pointer = 0
        self.eof = True
        if isinstance(stream, str):
            self.name = "<unicode string>"
            self.check_printable(stream)
            self.buffer = stream + "\0"
        elif isinstance(stream, bytes):
            self.name = "<byte string>"
            self.raw_buffer = stream
            self.determine_encoding()
        else:
            self.stream, self.name, self.eof = stream, getattr(stream, "name", "<file>"), False
            self.determine_encoding()

    def peek(self, index=0):
        try:
            return self.buffer[self.pointer + index]
        except IndexError:
            self.update(index + 1)
            return self.buffer[self.pointer + index]

    def prefix(self, length=1):
        if self.pointer + length >= len(self.buffer):
            self.update(length)
        return self.buffer[self.pointer:self.pointer + length]

    def forward(self, length=1):
        if self.pointer + length + 1 >= len(self.buffer):
            self.update(length + 1)
        text, at = self.buffer, self.pointer
        for at in range(at, at + length):
            c = text[at]
            if c in _BREAKS or c == "\r" and text[at + 1] != "\n":
                self.line += 1
                self.column = 0
            elif c != "\ufeff":
                self.column += 1
        self.pointer += length
        self.index += length

    def _run(self, pattern, start=0):
        """How far the pattern goes from here + start, reading on while it reaches the end of what there is."""
        while True:
            end = pattern.match(self.buffer, self.pointer + start).end()
            if end < len(self.buffer):
                return end - self.pointer
            self.peek(end - self.pointer)

    def _skip(self, length):
        """forward() over characters that are no line breaks."""
        if self.pointer + length + 1 >= len(self.buffer):
            self.update(length + 1)
        if "\ufeff" in self.buffer[self.pointer:self.pointer + length]:
            self.column -= self.buffer.count("\ufeff", self.pointer, self.pointer + length)
        self.pointer += length
        self.index += length
        self.column += length

    def _over_spaces(self):
        text, at = self.buffer, self.pointer
        end = at
        try:
            while text[end] == " ":
                end += 1
        except IndexError:                  # there may be more of them
            return self._skip(self._run(_spaces))
        if end > at:
            length = end - at
            if end + 1 >= len(text):
                self.update(length + 1)
            self.pointer += length
            self.index += length
            self.column += length

    def get_mark(self):
        if self.stream is None:
            return Mark(self.name, self.index, self.line, self.column, self.buffer, self.pointer)
        return Mark(self.name, self.index, self.line, self.column, None, None)

    def determine_encoding(self):
        while not self.eof and (self.raw_buffer is None or len(self.raw_buffer) < 2):
            self.update_raw()
        if isinstance(self.raw_buffer, bytes):
            self.raw_decode, self.encoding = codecs.utf_8_decode, "utf-8"
            for bom, decode, name in ((codecs.BOM_UTF16_LE, codecs.utf_16_le_decode, "utf-16-le"), (codecs.BOM_UTF16_BE, codecs.utf_16_be_decode, "utf-16-be")):
                if self.raw_buffer.startswith(bom):
                    self.raw_decode, self.encoding = decode, name
        self.update(1)

    def check_printable(self, data):
        bad = self.NON_PRINTABLE.search(data)
        if bad:
            at = self.index + len(self.buffer) - self.pointer + bad.start()
            raise ReaderError(self.name, at, ord(bad.group()), "unicode", "special characters are not allowed")

    def update(self, length):
        """Reads on until `length` characters are there, or the end is."""
        if self.raw_buffer is None:
            return
        self.buffer, self.pointer = self.buffer[self.pointer:], 0
        while len(self.buffer) < length:
            if not self.eof:
                self.update_raw()
            raw = self.raw_buffer
            if self.raw_decode is None:
                data, used = raw, len(raw)
            else:
                try:
                    data, used = self.raw_decode(raw, "strict", self.eof)
                except UnicodeDecodeError as e:
                    before = 0 if self.stream is None else self.stream_pointer - len(raw)
                    raise ReaderError(self.name, before + e.start, raw[e.start], e.encoding, e.reason)
            self.check_printable(data)
            self.buffer += data
            self.raw_buffer = raw[used:]
            if self.eof:
                self.buffer += "\0"
                self.raw_buffer = None
                break

    def update_raw(self, size=4096):
        data = self.stream.read(size)
        self.raw_buffer = data if self.raw_buffer is None else self.raw_buffer + data
        self.stream_pointer += len(data)
        self.eof = not data
