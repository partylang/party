"""What the scanner makes of a YAML text: signs, names and scalars, each with the places where it begins and ends."""


class Token(object):
    def __init__(self, start_mark, end_mark):
        self.start_mark, self.end_mark = start_mark, end_mark

    def __repr__(self):
        about = ", ".join(f"{k}={getattr(self, k)!r}" for k in sorted(self.__dict__) if not k.endswith("_mark"))
        return f"{type(self).__name__}({about})"


class DirectiveToken(Token):
    id = "<directive>"

    def __init__(self, name, value, start_mark, end_mark):
        self.name, self.value, self.start_mark, self.end_mark = name, value, start_mark, end_mark


class DocumentStartToken(Token):
    id = "<document start>"


class DocumentEndToken(Token):
    id = "<document end>"


class StreamStartToken(Token):
    id = "<stream start>"

    def __init__(self, start_mark=None, end_mark=None, encoding=None):
        self.start_mark, self.end_mark, self.encoding = start_mark, end_mark, encoding


class StreamEndToken(Token):
    id = "<stream end>"


class BlockSequenceStartToken(Token):
    id = "<block sequence start>"


class BlockMappingStartToken(Token):
    id = "<block mapping start>"


class BlockEndToken(Token):
    id = "<block end>"


class FlowSequenceStartToken(Token):
    id = "["


class FlowMappingStartToken(Token):
    id = "{"


class FlowSequenceEndToken(Token):
    id = "]"


class FlowMappingEndToken(Token):
    id = "}"


class KeyToken(Token):
    id = "?"


class ValueToken(Token):
    id = ":"


class BlockEntryToken(Token):
    id = "-"


class FlowEntryToken(Token):
    id = ","


class AliasToken(Token):
    id = "<alias>"

    def __init__(self, value, start_mark, end_mark):
        self.value, self.start_mark, self.end_mark = value, start_mark, end_mark


class AnchorToken(Token):
    id = "<anchor>"

    def __init__(self, value, start_mark, end_mark):
        self.value, self.start_mark, self.end_mark = value, start_mark, end_mark


class TagToken(Token):
    id = "<tag>"

    def __init__(self, value, start_mark, end_mark):
        self.value, self.start_mark, self.end_mark = value, start_mark, end_mark


class ScalarToken(Token):
    id = "<scalar>"

    def __init__(self, value, plain, start_mark, end_mark, style=None):
        self.value, self.plain, self.start_mark, self.end_mark, self.style = value, plain, start_mark, end_mark, style
