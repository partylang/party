"""Text files: what open() returns. The compiler calls into this module."""
_open = []      # files not closed yet; what they still hold is written when the program ends


class TextFile:
    def __init__(self, file: str, mode: str = "r", encoding: str = "utf-8"):
        how = -1
        if mode in ("r", "rt"):
            how = 0
        elif mode in ("w", "wt"):
            how = 1
        elif mode in ("a", "at"):
            how = 2
        elif mode in ("x", "xt"):
            how = 3
        elif "b" in mode or "+" in mode:
            raise ValueError("PArty only opens text files, for reading or for writing: mode '" + mode + "'")
        else:
            raise ValueError("invalid mode: '" + mode + "'")
        self.name = file
        self.mode = mode
        self.closed = False
        self._reading = how == 0
        self._text = ""
        self._pos = 0
        self._loaded = False
        self._out = [""]
        self._pending = 0
        self._fd = _rt_file_open(file, how)
        _open.append(self)

    def _check(self, reading: bool):
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        if reading != self._reading:
            raise OSError("not readable" if reading else "not writable")
        if reading and not self._loaded:
            self._text = _rt_file_read_all(self._fd)
            self._loaded = True

    def read(self, size=-1) -> str:
        self._check(True)
        end = len(self._text)
        if 0 <= size < end - self._pos:
            end = self._pos + size
        out = self._text[self._pos:end]
        self._pos = end
        return out

    def readline(self) -> str:
        self._check(True)
        end: int = _rt_str_find(self._text, "\n", self._pos)
        if end < 0:
            end = len(self._text)
        else:
            end += 1
        line = self._text[self._pos:end]
        self._pos = end
        return line

    def readlines(self) -> list[str]:
        lines = []
        line = self.readline()
        while line != "":
            lines.append(line)
            line = self.readline()
        return lines

    def __iter__(self):
        return self.readlines()

    def write(self, text: str) -> int:
        self._check(False)
        self._out.append(text)
        self._pending += len(text)
        if self._pending > 65536:
            self.flush()
        return len(text)

    def writelines(self, lines: list[str]):
        for line in lines:
            self.write(line)

    def flush(self):
        if self._pending > 0:
            _rt_file_write(self._fd, "".join(self._out))
            self._out = [""]
            self._pending = 0

    def close(self):
        if not self.closed:
            self.flush()
            _rt_file_close(self._fd)
            self.closed = True
            _open.remove(self)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        self.close()


def close_all():
    while _open:
        _open[-1].close()
