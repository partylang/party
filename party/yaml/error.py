"""Where something is in a YAML text, and the errors that say so."""

__all__ = ["Mark", "YAMLError", "MarkedYAMLError"]

_ENDS = "\0\r\n\x85\u2028\u2029"


class Mark:
    """A place: its character, line and column, all counted from 0, and the text around it if that is still there."""

    def __init__(self, name, index, line, column, buffer, pointer):
        self.name, self.index, self.line, self.column, self.buffer, self.pointer = name, index, line, column, buffer, pointer

    def get_snippet(self, indent=4, max_length=75):
        """The line of the place, cut to about max_length characters, with a ^ under the place."""
        text, at = self.buffer, self.pointer
        if text is None:
            return None
        most = max_length / 2 - 1
        before = after = ""
        start = at
        while start > 0 and text[start - 1] not in _ENDS:
            start -= 1
            if at - start > most:
                before = " ... "
                start += 5
                break
        end = at
        while end < len(text) and text[end] not in _ENDS:
            end += 1
            if end - at > most:
                after = " ... "
                end -= 5
                break
        return f"{' ' * indent}{before}{text[start:end]}{after}\n{' ' * (indent + at - start + len(before))}^"

    def __str__(self):
        where = '  in "%s", line %d, column %d' % (self.name, self.line + 1, self.column + 1)
        snippet = self.get_snippet()
        return where if snippet is None else f"{where}:\n{snippet}"


class YAMLError(Exception):
    pass


class MarkedYAMLError(YAMLError):
    def __init__(self, context=None, context_mark=None, problem=None, problem_mark=None, note=None):
        self.context, self.context_mark = context, context_mark
        self.problem, self.problem_mark = problem, problem_mark
        self.note = note

    def _one_place(self):
        a, b = self.context_mark, self.problem_mark
        return self.problem is not None and b is not None and (a.name, a.line, a.column) == (b.name, b.line, b.column)

    def __str__(self):
        said = [self.context]
        if self.context_mark is not None and not self._one_place():
            said.append(str(self.context_mark))
        said += [self.problem, None if self.problem_mark is None else str(self.problem_mark), self.note]
        return "\n".join(line for line in said if line is not None)
