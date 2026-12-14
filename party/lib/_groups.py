"""ExceptionGroup, for `except*` and for programs that raise groups themselves."""


class ExceptionGroup(Exception):
    def __init__(self, message, exceptions):
        super().__init__(message)
        self.message = message
        self.exceptions = exceptions

    def __str__(self):
        n = len(self.exceptions)
        return f"{self.message} ({n} sub-exception{'s' if n != 1 else ''})"
