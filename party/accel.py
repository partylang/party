"""Calling PArty-compiled code from ordinary Python.

Put the compute-heavy functions of a program in a file PArty can compile, and
call them from CPython, inside a Django view, a FastAPI endpoint or anything
else:

    from party import accel
    fast = accel.load("fast.py")    # compiled on first use, then cached
    fast.fib(35)                    # runs the compiled code

`load` compiles the file to a shared library (the same thing `party --shared
fast.py` writes) and returns an object with one Python function per exported
function. Every top-level function whose name does not start with `_` is
exported if its parameters and result are of a type that can cross the
boundary: int, bool, str, and lists of those. A parameter without an
annotation is an int.

What crosses the boundary is copied: a list passed in is not changed by the
compiled code, and a list handed back is a new Python list. An exception that
leaves the compiled code arrives as a Python exception of the same name.
"""
import array
import ast
import builtins
import ctypes
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading

from . import __version__, arm64
from .lower import Lowerer
from .regalloc import allocate
from .typesys import CompileError

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.join(HERE, "rt.py")
INT_MIN, INT_MAX = -2 ** 63, 2 ** 63 - 1
LEN, CHARS, ITEMS = 16, 24, 32      # object layout, see rt.py
word = ctypes.c_int64
# Without the interpreter lock (free-threaded Python) calls have to be serialised here.
NEEDS_LOCK = hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()


class AccelError(Exception):
    """The file could not be compiled or loaded."""


# ---- compiling ----------------------------------------------------------

def assembly(source, path):
    """(assembly text, manifest) for a shared library made from a Python file."""
    with open(RUNTIME, encoding="utf-8") as f:
        rt_tree = ast.parse(f.read(), RUNTIME)
    low = Lowerer(source, path, rt_tree, shared=True)
    low.run()
    user = [f for f in low.functions if not f.symbol.startswith("_rt_")]
    runtime = [f for f in low.functions if f.symbol.startswith("_rt_")]
    for f in runtime:   # the few runtime functions the host calls directly
        f.exported = f.symbol in ("_rt_decref", "_rt_host_error_class", "_rt_host_error_clear")
    sections = [(title, [(f, allocate(f)) for f in fns])
                for title, fns in (("", user), ("runtime library, compiled from party/rt.py", runtime))]
    data = [(low.global_sym(name, m), 0) for m in low.modules.values() for name in m.globals]
    data += [(flag, 0) for flag in low.flags]
    data += [("_rtg_" + name, value) for name, value in low.rt_globals.items()]
    records = low.records()     # before the strings are emitted: class records add their names
    own_classes = low.main.classes.maps[0]
    manifest = {
        "pass": __version__,
        "module": low.main.name,
        "functions": low.exports,
        "skipped": low.skipped,
        "exceptions": {name: chain(cls) for name, cls in own_classes.items() if cls.exception},
        "prints": bool(getattr(low, "printed", False) or low.rt_funcs["write_fd"].state != "new"),
        "deps": {m.path: digest(m.path) for m in low.modules.values() if not m.native and m is not low.main},
    }
    text = json.dumps(manifest).encode("ascii") + b"\0"
    tail = ["", "    .section __TEXT,__const", "    .globl _party_manifest", "_party_manifest:"]
    tail += ["    .byte " + ", ".join(str(b) for b in text[i:i + 32]) for i in range(0, len(text), 32)]
    tail += ["    .globl _rtg_host_err", "    .globl _rtg_live"]
    return arm64.emit_program(os.path.basename(path), sections, low.strings, records, data, tail), manifest


def chain(cls):
    """Names of an exception class and its base classes."""
    names = []
    while cls is not None:
        names.append(cls.name)
        cls = cls.base
    return names


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build(path, out=None):
    """Compile a Python file to a shared library. Returns (library path, manifest)."""
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        raise AccelError("PArty only builds for arm64 macOS")
    if shutil.which("cc") is None:
        raise AccelError("no assembler found; install Apple's command line tools with `xcode-select --install`")
    path = os.path.abspath(path)
    try:
        with open(path, encoding="utf-8") as f:
            source = f.read()
        text, manifest = assembly(source, path)
    except (OSError, UnicodeDecodeError) as e:
        raise AccelError(f"{path}: {e}") from None
    except SyntaxError as e:
        raise AccelError(f"{path}:{e.lineno}: SyntaxError: {e.msg}") from None
    except CompileError as e:
        if e.in_runtime:
            raise AccelError(f"internal error in runtime function {e.in_runtime}(), rt.py line {e.lineno}: {e}")
        raise AccelError(f"{e.path or path}:{e.lineno}: {e}") from None
    out = out or os.path.splitext(os.path.basename(path))[0] + ".dylib"
    with tempfile.TemporaryDirectory() as tmp:
        asm_path = os.path.join(tmp, "module.s")
        with open(asm_path, "w", encoding="utf-8") as f:
            f.write(text)
        staged = os.path.join(tmp, "module.dylib")
        done = subprocess.run(["cc", "-dynamiclib", "-o", staged, asm_path], capture_output=True, text=True)
        if done.returncode:
            raise AccelError("the assembler rejected the generated code; this is a bug in PArty\n" + done.stderr)
        partial = f"{out}.{os.getpid()}.tmp"    # other processes may be loading the same file
        shutil.copyfile(staged, partial)
        os.replace(partial, out)
    return out, manifest


_fingerprint = None


def fingerprint():
    """Changes whenever the compiler itself changes, so stale libraries are not reused."""
    global _fingerprint
    if _fingerprint is None:
        h = hashlib.sha256(__version__.encode())
        for folder in (HERE, os.path.join(HERE, "lib")):
            for name in sorted(os.listdir(folder)):
                if name.endswith(".py"):
                    with open(os.path.join(folder, name), "rb") as f:
                        h.update(f.read())
        _fingerprint = h.hexdigest()
    return _fingerprint


def cache_dir(path):
    """__pycache__ next to the source, or a temporary directory if that cannot be written."""
    folder = os.path.join(os.path.dirname(path), "__pycache__")
    try:
        os.makedirs(folder, exist_ok=True)
        if os.access(folder, os.W_OK):
            return folder
    except OSError:
        pass
    folder = os.path.join(tempfile.gettempdir(), "party-cache")
    os.makedirs(folder, exist_ok=True)
    return folder


# ---- loading ------------------------------------------------------------

_loaded = {}


def load(path):
    """Compile a Python file (unless an up-to-date library is cached) and
    return its compiled functions as attributes of a module-like object."""
    path = os.path.abspath(path)
    try:
        with open(path, "rb") as f:
            source = f.read()
    except OSError as e:
        raise AccelError(f"{path}: {e}") from None
    key = hashlib.sha256(fingerprint().encode() + source).hexdigest()[:16]
    stem = os.path.splitext(os.path.basename(path))[0]
    lib_path = os.path.join(cache_dir(path), f"{stem}.party-{key}.dylib")
    if lib_path in _loaded:
        return _loaded[lib_path]
    fresh = False
    if os.path.isfile(lib_path) and os.path.isfile(lib_path + ".json"):
        try:
            with open(lib_path + ".json") as f:
                deps = json.load(f)["deps"]
            fresh = all(os.path.isfile(p) and digest(p) == h for p, h in deps.items())
        except (OSError, ValueError, KeyError):
            fresh = False
    if not fresh:
        _, manifest = build(path, lib_path)
        with open(lib_path + ".json", "w") as f:
            json.dump(manifest, f)
    return load_library(lib_path)


def load_library(lib_path):
    """Load a library that `party --shared` built."""
    lib_path = os.path.abspath(lib_path)
    if lib_path not in _loaded:
        _loaded[lib_path] = CompiledModule(lib_path)
    return _loaded[lib_path]


def int_in(mod, value, name, owned):
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if not INT_MIN <= value <= INT_MAX:
        raise OverflowError(f"{name} does not fit in 64 bits")
    return int(value)


def bool_in(mod, value, name, owned):
    if not isinstance(value, int):
        raise TypeError(f"{name} must be a bool, not {type(value).__name__}")
    return 1 if value else 0


def float_in(mod, value, name, owned):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float, not {type(value).__name__}")
    return struct.unpack("<q", struct.pack("<d", float(value)))[0]    # a float travels as its 64 bits


def float_out(mod, bits):
    return struct.unpack("<d", struct.pack("<q", bits))[0]


def str_in(mod, value, name, owned):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    p = mod._new_str(value)
    owned.append(p)
    return p


def list_in(elem):
    def convert(mod, value, name, owned):
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{name} must be a list, not {type(value).__name__}")
        n = len(value)
        if elem == "str":
            for item in value:
                if not isinstance(item, str):
                    raise TypeError(f"{name} must hold only str, not {type(item).__name__}")
        elif elem == "float":
            for item in value:
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise TypeError(f"{name} must hold only float, not {type(item).__name__}")
            numbers = array.array("d", value)
        else:
            try:
                numbers = array.array("q", [1 if item else 0 for item in value] if elem == "bool" else value)
            except TypeError:
                raise TypeError(f"{name} must hold only {elem}") from None
            except OverflowError:
                raise OverflowError(f"an item of {name} does not fit in 64 bits") from None
        p = mod._checked(mod._list_new(n, 2 if elem == "str" else 1))
        owned.append(p)
        items = word.from_address(p + ITEMS).value
        if elem == "str":
            for i, item in enumerate(value):
                word.from_address(items + 8 * i).value = mod._new_str(item)
                word.from_address(p + LEN).value = i + 1    # so that what is there is freed if this stops halfway
        elif n:
            ctypes.memmove(items, numbers.buffer_info()[0], 8 * n)
            word.from_address(p + LEN).value = n
        return p
    return convert


def str_out(mod, p):
    if not p:
        return None
    text = mod._read_str(p)
    mod._decref(p)
    return text


def list_out(elem):
    def convert(mod, p):
        if not p:
            return None
        n = word.from_address(p + LEN).value
        items = word.from_address(p + ITEMS).value
        if elem == "str":
            out = []
            for i in range(n):
                item = word.from_address(items + 8 * i).value
                out.append(mod._read_str(item) if item else None)
        else:
            numbers = array.array("d" if elem == "float" else "q")
            if n:
                numbers.frombytes(ctypes.string_at(items, 8 * n))
            out = [bool(x) for x in numbers] if elem == "bool" else numbers.tolist()
        mod._decref(p)
        return out
    return convert


INTO = {"int": int_in, "bool": bool_in, "str": str_in, "float": float_in,
        "list[int]": list_in("int"), "list[bool]": list_in("bool"), "list[str]": list_in("str"),
        "list[float]": list_in("float")}
BACK = {"int": lambda mod, r: r, "bool": lambda mod, r: bool(r), "none": lambda mod, r: None, "str": str_out,
        "float": float_out,
        "list[int]": list_out("int"), "list[bool]": list_out("bool"), "list[str]": list_out("str"),
        "list[float]": list_out("float")}


class CompiledModule:
    """The functions of one compiled file. Use `load` to get one."""

    def __init__(self, lib_path):
        # PyDLL keeps the interpreter lock during calls: the PArty runtime is
        # not thread-safe, so only one thread may be inside it at a time.
        try:
            lib = self._lib = ctypes.PyDLL(lib_path)
            start = ctypes.addressof(ctypes.c_char.in_dll(lib, "party_manifest"))
            manifest = json.loads(ctypes.string_at(start))
        except (OSError, ValueError) as e:
            raise AccelError(f"{lib_path} is not a library built by party --shared: {e}") from None
        self.__name__ = manifest["module"]
        self.__file__ = lib_path
        self._manifest = manifest
        self._pending = word.in_dll(lib, "rtg_host_err")
        self._live = word.in_dll(lib, "rtg_live")       # heap blocks in use, for leak tests
        self._str_new = self._raw("pyx__str_new", 1)
        self._list_new = self._raw("pyx__list_new", 2)
        self._message = self._raw("pyx__error_message", 0)
        self._decref = self._raw("rt_decref", 1)
        self._class = self._raw("rt_host_error_class", 1)
        self._clear = self._raw("rt_host_error_clear", 0)
        self._exceptions = {}
        self._lock = threading.Lock()
        for name, names in manifest["exceptions"].items():
            setattr(self, name, self._exception_class(names))
        self._checked(self._raw("pyx__init", 0)())      # the file's top-level code
        for name, spec in manifest["functions"].items():
            setattr(self, name, self._wrap(name, spec))
        self.__all__ = sorted(manifest["functions"])    # what can be called from Python

    def __repr__(self):
        return f"<PArty-compiled module {self.__name__!r} from {self.__file__!r}>"

    def __getattr__(self, name):    # only reached for names that are not there
        skipped = self.__dict__.get("_manifest", {}).get("skipped", {})
        if name in skipped:
            raise AttributeError(f"{name}() was compiled but cannot be called from Python: {skipped[name]}")
        raise AttributeError(f"compiled module {self.__dict__.get('__name__')!r} has no function {name!r}")

    def _raw(self, symbol, nargs):
        fn = getattr(self._lib, symbol)
        fn.argtypes = [word] * nargs
        fn.restype = word
        return fn

    def _checked(self, result):
        if self._pending.value:
            raise self._error()
        return result

    def _read_str(self, p):
        n = word.from_address(p + LEN).value
        return ctypes.string_at(p + CHARS, n * 4).decode("utf-32-le", "surrogatepass")

    def _new_str(self, text):
        data = text.encode("utf-32-le", "surrogatepass")
        p = self._checked(self._str_new(len(data) // 4))
        if data:
            ctypes.memmove(p + CHARS, data, len(data))
        return p

    def _exception_class(self, names):
        """The Python exception class for a compiled one, given its name and its bases' names."""
        top = names[0]
        if top not in self._exceptions:
            found = getattr(builtins, top, None)
            if not (isinstance(found, type) and issubclass(found, Exception)):
                base = RuntimeError     # a class of the compiled file: becomes a subclass of its nearest built-in base
                for name in names[1:]:
                    candidate = getattr(builtins, name, None)
                    if isinstance(candidate, type) and issubclass(candidate, Exception) and candidate is not Exception:
                        base = candidate
                        break
                found = type(top, (base,), {"__module__": self.__name__})
            self._exceptions[top] = found
        return self._exceptions[top]

    def _error(self):
        """The Python exception for the one that just ended a call."""
        names, depth = [], 0
        while True:
            p = self._class(depth)
            if not p:
                break
            names.append(self._read_str(p))
            depth += 1
        p = self._message()
        message = ""
        if p:
            message = self._read_str(p)
            self._decref(p)
        self._clear()
        cls = self._exception_class(names or ["RuntimeError"])
        if issubclass(cls, KeyError):   # the message is the repr of the key
            try:
                return cls(ast.literal_eval(message))
            except (ValueError, SyntaxError):
                pass
        return cls(message) if message else cls()

    def _wrap(self, name, spec):
        fn = self._raw(spec["symbol"], len(spec["params"]))
        params, defaults = spec["params"], spec["defaults"]
        into = [INTO[t] for t in spec["types"]]
        back = BACK[spec["ret"]]
        flush_first = self._manifest["prints"]
        pending = self._pending

        def call(*args, **kwargs):
            if kwargs or len(args) != len(params):
                args = bind(name, params, defaults, args, kwargs)
            owned, words = [], []
            try:
                for convert, value, pname in zip(into, args, params):
                    words.append(convert(self, value, pname, owned))
            except BaseException:
                for p in owned:     # nothing was handed over yet
                    self._decref(p)
                raise
            if flush_first:         # keep the host's output and the compiled code's in order
                sys.stdout.flush()
            result = fn(*words)     # the compiled function takes over its arguments
            if pending.value:
                raise self._error()
            return back(self, result)

        if NEEDS_LOCK:
            unlocked = call

            def call(*args, **kwargs):
                with self._lock:
                    return unlocked(*args, **kwargs)

        call.__name__ = call.__qualname__ = name
        annotated = ", ".join(f"{p}: {t}" for p, t in zip(params, spec["types"]))
        call.__doc__ = f"{name}({annotated}) -> {spec['ret']}\n\nCompiled by PArty from {self.__name__}.py."
        return call


def bind(name, params, defaults, args, kwargs):
    """Positional, keyword and default arguments -> one value per parameter."""
    if len(args) > len(params):
        raise TypeError(f"{name}() takes {len(params)} arguments but {len(args)} were given")
    values = list(args) + [None] * (len(params) - len(args))
    given = [True] * len(args) + [False] * (len(params) - len(args))
    for key, value in kwargs.items():
        if key not in params:
            raise TypeError(f"{name}() got an unexpected keyword argument '{key}'")
        i = params.index(key)
        if given[i]:
            raise TypeError(f"{name}() got multiple values for argument '{key}'")
        values[i], given[i] = value, True
    first_default = len(params) - len(defaults)
    for i, pname in enumerate(params):
        if not given[i]:
            if i < first_default:
                raise TypeError(f"{name}() missing required argument '{pname}'")
            values[i] = defaults[i - first_default]
    return values
