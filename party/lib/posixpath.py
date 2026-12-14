"""os.path, as far as PArty has it."""
sep = "/"


def _rfind(p: str, ch: str) -> int:
    i = len(p) - 1
    while i >= 0 and p[i] != ch:
        i -= 1
    return i


def _join(a: str, b: str) -> str:
    if b.startswith("/"):
        return b
    if a == "" or a.endswith("/"):
        return a + b
    return a + "/" + b


def join(a: str, b: str, c=None, d=None, e=None) -> str:
    """Up to five parts."""
    out = _join(a, b)
    if c is not None:
        out = _join(out, c)
    if d is not None:
        out = _join(out, d)
    if e is not None:
        out = _join(out, e)
    return out


def split(p: str):
    i = _rfind(p, "/") + 1
    head, tail = p[:i], p[i:]
    if head and head != "/" * len(head):
        while head.endswith("/"):
            head = head[:-1]
    return head, tail


def basename(p: str) -> str:
    return p[_rfind(p, "/") + 1:]


def dirname(p: str) -> str:
    head, tail = split(p)
    return head


def splitext(p: str):
    slash = _rfind(p, "/")
    dot = _rfind(p, ".")
    if dot > slash:
        i = slash + 1
        while i < dot:      # leading dots are part of the name, not an extension
            if p[i] != ".":
                return p[:dot], p[dot:]
            i += 1
    return p, ""


def exists(p: str) -> bool:
    return _rt_path_kind(p) != 0


def isfile(p: str) -> bool:
    return _rt_path_kind(p) == 1


def isdir(p: str) -> bool:
    return _rt_path_kind(p) == 2


def getsize(p: str) -> int:
    return _rt_path_size(p)


def isabs(p: str) -> bool:
    return p.startswith("/")
