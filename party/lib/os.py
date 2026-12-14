"""os, as far as Party has it."""
import posixpath as path

sep = "/"
linesep = "\n"
name = "posix"
environ: dict[str, str] = {}
for _i in range(_rt_env_count()):
    _entry: str = _rt_env_entry(_i)
    _eq = _entry.find("=")
    if _eq > 0:
        environ[_entry[:_eq]] = _entry[_eq + 1:]


def getenv(key: str, default=None):
    return environ.get(key, default)


def getcwd() -> str:
    return _rt_getcwd()


def getpid() -> int:
    return _rt_getpid()


def remove(path: str):
    _rt_path_call(10, path, 0)          # unlink


def unlink(path: str):
    _rt_path_call(10, path, 0)


def mkdir(path: str):
    _rt_path_call(136, path, 511)


def rmdir(path: str):
    _rt_path_call(137, path, 0)


def rename(src: str, dst: str):
    _rt_rename_path(src, dst)


def listdir(path: str = ".") -> list[str]:
    return _rt_list_dir(path)
