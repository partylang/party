"""sys, as far as PArty has it."""
maxsize = 9223372036854775807
argv: list[str] = _rt_argv_list()
platform = "darwin"


class _Stream:
    def __init__(self, fd):
        self.fd = fd

    def write(self, text: str) -> int:
        return _rt_write_fd(self.fd, text)

    def flush(self):
        pass


stdout = _Stream(1)
stderr = _Stream(2)


def exit(code=0):
    _rt_exit(code)
