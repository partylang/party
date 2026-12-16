"""torch.__version__: text that compares as a version does, so that "2.15.0" is after "2.4"."""
import re

_FORM = re.compile(r"v?(\d+(?:\.\d+)*)(?:[-_.]?(a|b|rc|alpha|beta|c|pre|preview)[-_.]?(\d*))?(?:[-_.]?(post)[-_.]?(\d*))?(?:[-_.]?(dev)[-_.]?(\d*))?(?:\+([a-z0-9]+(?:[-_.][a-z0-9]+)*))?", re.I)
_EARLY = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}


def _key(version):
    """What versions are ordered by, or None if the text is not one."""
    if isinstance(version, tuple):
        version = ".".join(map(str, version))
    found = _FORM.fullmatch(str(version).strip())
    if not found:
        return None
    numbers, early, which, post, later, dev, build, local = found.groups()
    numbers = [int(n) for n in numbers.split(".")]
    while numbers and not numbers[-1]:
        numbers.pop()
    stage = (_EARLY[early.lower()], int(which or 0)) if early else (-1, 0) if dev and not post else (3, 0)     # 1.0.dev < 1.0a < 1.0rc < 1.0
    parts = tuple((1, int(p), "") if p.isdigit() else (0, 0, p.lower()) for p in re.split(r"[-_.]", local)) if local else ()
    return tuple(numbers), stage, int(later or 0) if post else -1, int(build or 0) if dev else float("inf"), bool(local), parts


class TorchVersion(str):
    """Text that can be compared with a version given as text or as numbers: __version__ >= "2.4", __version__ >= (2, 4)."""

    def _compare(self, other, how):
        mine, theirs = _key(self), _key(other)
        if mine is None or theirs is None:          # not a version: as text
            return getattr(str, how)(self, str(other))
        return getattr(tuple, how)(mine, theirs)

    def __lt__(self, other):
        return self._compare(other, "__lt__")

    def __le__(self, other):
        return self._compare(other, "__le__")

    def __gt__(self, other):
        return self._compare(other, "__gt__")

    def __ge__(self, other):
        return self._compare(other, "__ge__")

    def __eq__(self, other):
        return self._compare(other, "__eq__")

    __hash__ = str.__hash__             # (!= compares the text, as PyTorch's does)
