"""Calling Party-compiled code from ordinary Python.

Put the compute-heavy functions of a program in a file Party can compile, and
call them from CPython, inside a Django view, a FastAPI endpoint or anything
else:

    from party import accel
    fast = accel.load("fast.py")    # compiled on first use, then cached
    fast.fib(35)                    # runs the compiled code

`load` compiles the file to a shared library (the same thing `party --shared
fast.py` writes) and returns an object with one Python function per exported
function. Every top-level function whose name does not start with `_` is
exported if its parameters and result are of a type that can cross the
boundary: int, bool, float, str, and lists, dicts and tuples of those, nested
to any depth (`dict[str, list[tuple[int, float]]]`). A parameter without an
annotation is an int.

What crosses the boundary is copied: a list or dict passed in is not changed
by the compiled code, and what is handed back is a new Python object. An
exception that leaves the compiled code arrives as a Python exception of the
same name.

Only one thread at a time is inside a compiled module. `accel.load("fast.py",
nogil=True)` lets the other threads of the program run Python code while a
compiled function runs.
"""
import array
import ast
import builtins
import ctypes
import glob
import hashlib
import itertools
import json
import os
import platform
import re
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
LEN, CHARS, ITEMS, FIELDS = 16, 24, 32, 32     # object layout, see rt.py
word = ctypes.c_int64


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
    if low.cstrings:
        tail += ["", "    .section __TEXT,__cstring,cstring_literals"]
        for text, label in low.cstrings.items():
            tail.append(f"{label}: .asciz {json.dumps(text)}")
    missing = sorted(name for name in low.entries_wanted if name not in low.exports)
    if missing:
        raise AccelError(f"{os.path.basename(path)}: __fn() needs a top-level function that Python could call: {', '.join(missing)}"
                         + "".join(f"\n  {name}: {why}" for name, why in low.skipped.items()))
    # hand-written assembly that goes with a system module: <module>.s, and <module>.<part>.s
    stem = os.path.splitext(path)[0]
    for kernels in [stem + ".s"] + sorted(glob.glob(glob.escape(stem) + ".*.s")) if low.main.system else []:
        if os.path.isfile(kernels):
            with open(kernels, encoding="utf-8") as f:
                tail += ["", f"// ---- {os.path.basename(kernels)} ----", f.read()]
            manifest["deps"][kernels] = digest(kernels)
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
        raise AccelError("Party only builds for arm64 macOS")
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
        more = ["-framework", "Accelerate"] if re.search(r"bl _(cblas_|vDSP_|vv)", text) else []    # a matrix product went there
        if re.search(r"_Py[A-Z_]", text):           # a system module that serves CPython: its names are found when it is loaded
            more += ["-undefined", "dynamic_lookup"]
        done = subprocess.run(["cc", "-dynamiclib", "-o", staged, asm_path] + more, capture_output=True, text=True)
        if done.returncode:
            raise AccelError("the assembler rejected the generated code; this is a bug in Party\n" + done.stderr)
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
_loading = threading.Lock()


def load(path, nogil=False):
    """Compile a Python file (unless an up-to-date library is cached) and
    return its compiled functions as attributes of a module-like object.

    With nogil=True other Python threads keep running while a compiled
    function runs. The module itself still does one call at a time."""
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
        return load_library(lib_path, nogil)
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
    return load_library(lib_path, nogil)


def load_library(lib_path, nogil=False):
    """Load a library that `party --shared` built."""
    lib_path = os.path.abspath(lib_path)
    with _loading:
        if lib_path not in _loaded:
            _loaded[lib_path] = CompiledModule(lib_path, nogil)
        module = _loaded[lib_path]
    if module._nogil != bool(nogil):
        # Both ways of calling would share one runtime but not one lock.
        raise AccelError(f"{lib_path} is already loaded with nogil={module._nogil}; "
                         "a library is loaded one way in a process")
    return module


# ---- values across the boundary -----------------------------------------
# The manifest describes the type of every parameter and result as "int",
# "bool", "float", "str", "none", ["list", item], ["dict", key, value, entry
# point] or ["tuple", field, ...]. From that, four kinds of converters are
# put together when a library is loaded:
#
#   writer         a Python value -> a word: the number itself, or a new
#                  object in the compiled code's memory that the caller owns
#   column writer  the items of a Python sequence -> a new native list
#   reader         a word -> a Python value; the object is left alone
#   column reader  a native list -> a Python list of its items
#
# The column converters never go through the items one by one in Python.
# Numbers are copied as a block. Everything else is first turned into
# columns of something simpler (see the notes in rt.py): strings and nested
# lists become one flat sequence plus the lengths, tuples one column per
# field, dicts a column of keys and a column of values. So a list[list[float]]
# or a dict[str, tuple[int, str]] costs a handful of calls whatever its size.

def peek(address):
    return word.from_address(address).value


def poke(address, value):
    word.from_address(address).value = value


def heap(spec):
    """Is a value of this type an object (that has to be released), not a plain number?"""
    return spec not in ("int", "bool", "float")


def int_in(value, name):
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if not INT_MIN <= value <= INT_MAX:
        raise OverflowError(f"{name} does not fit in 64 bits")
    return int(value)


def bool_in(value, name):
    if not isinstance(value, int):
        raise TypeError(f"{name} must be a bool, not {type(value).__name__}")
    return 1 if value else 0


def float_in(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float, not {type(value).__name__}")
    return struct.unpack("<q", struct.pack("<d", float(value)))[0]    # a float travels as its 64 bits


def float_out(bits):
    return struct.unpack("<d", struct.pack("<q", bits))[0]


def only(seq, exact, accepted, where, what):
    """Check that a sequence holds nothing but `accepted`. Looking at the set
    of types settles the usual case without a Python-level loop."""
    if not set(map(type, seq)) <= exact:
        for item in seq:
            if not isinstance(item, accepted) or (isinstance(item, bool) and bool not in exact):
                raise TypeError(f"{where} must hold only {what}, not {type(item).__name__}")


def changed(where):
    return RuntimeError(f"{where} changed while it was being passed to compiled code")


def pieces(flat, lens):
    """Cut a str or a list into consecutive parts of the given lengths; -1 stands for a None."""
    missing = bool(lens) and min(lens) < 0
    ends = list(itertools.accumulate(map(max, lens, itertools.repeat(0)) if missing else lens))
    out = list(map(flat.__getitem__, map(slice, [0] + ends[:-1], ends)))
    if missing:
        for i, n in enumerate(lens):
            if n < 0:
                out[i] = None
    return out


def restore(items, lens):
    """Put each None back where a native list had one: `items` are the other
    items, in order, and -1 among the lengths marks a None."""
    if not lens or min(lens) >= 0:
        return items
    rest = iter(items)
    return [None if n < 0 else next(rest) for n in lens]


def writer(mod, spec):
    """write(value, name) -> word, for one parameter type. `name` says what
    the value is, for error messages."""
    checked, decref = mod._checked, mod._decref
    if isinstance(spec, str):
        if spec == "str":
            def write(value, name):
                if not isinstance(value, str):
                    raise TypeError(f"{name} must be a str, not {type(value).__name__}")
                return mod._new_str(value)
            return write
        return {"int": int_in, "bool": bool_in, "float": float_in}[spec]
    if spec[0] == "list":
        column = column_writer(mod, spec[1])

        def write(value, name):
            if not isinstance(value, (list, tuple)):
                raise TypeError(f"{name} must be a list, not {type(value).__name__}")
            return column(value, name)
    elif spec[0] == "dict":
        keys, values = column_writer(mod, spec[1]), column_writer(mod, spec[2])
        make = mod._raw(spec[3], 3)

        def write(value, name):
            if not isinstance(value, dict):
                raise TypeError(f"{name} must be a dict, not {type(value).__name__}")
            k = keys(value.keys(), f"the keys of {name}")
            try:
                v = values(value.values(), f"the values of {name}")
                if peek(k + LEN) != peek(v + LEN):
                    decref(v)
                    raise changed(name)
            except BaseException:
                decref(k)
                raise
            return checked(make(k, v, 0))       # takes over both lists
    else:
        fields = [writer(mod, s) for s in spec[1:]]
        held = [heap(s) for s in spec[1:]]
        count = len(fields)
        mask = sum(1 << i for i, h in enumerate(held) if h)
        layout = f"<{count}q"

        def write(value, name):
            if not isinstance(value, tuple):
                raise TypeError(f"{name} must be a tuple, not {type(value).__name__}")
            if len(value) != count:
                raise TypeError(f"{name} must be a tuple of {count} items, not of {len(value)}")
            words = []
            try:
                for i, (field, item) in enumerate(zip(fields, value)):
                    words.append(field(item, f"item {i} of {name}"))
                if len(words) != count:     # a tuple subclass that iterates as it pleases
                    raise changed(name)
                p = checked(mod._record_new(count, mask))
            except BaseException:
                for w, h in zip(words, held):
                    if h:
                        decref(w)
                raise
            if count:
                ctypes.memmove(p + FIELDS, struct.pack(layout, *words), 8 * count)
            return p
    return write


def column_writer(mod, spec):
    """write(seq, where) -> a new native list of the items of `seq`, which
    can be anything that has a length and can be gone through more than once.
    `where` names the container, for error messages."""
    checked, decref, new_list = mod._checked, mod._decref, mod._new_list
    if spec == "int":
        def write(seq, where):
            try:
                return new_list(array.array("q", seq))
            except TypeError:
                raise TypeError(f"{where} must hold only int") from None
            except OverflowError:
                raise OverflowError(f"an item of {where} does not fit in 64 bits") from None
    elif spec == "bool":
        def write(seq, where):
            if set(map(type, seq)) <= EXACT_BOOL:
                return new_list(array.array("q", seq))
            only(seq, EXACT_BOOL, int, where, "bool")
            return new_list(array.array("q", map(bool, seq)))
    elif spec == "float":
        def write(seq, where):
            only(seq, EXACT_NUMBER, (int, float), where, "float")
            try:
                return new_list(array.array("d", seq))
            except TypeError:
                raise TypeError(f"{where} must hold only float") from None
    elif spec == "str":
        def write(seq, where):
            try:
                # One long string, cut apart again on the other side at the
                # NULs. join() also checks that everything is a str.
                text = "\0".join(seq)
                if text.count("\0") == len(seq) - 1:
                    return checked(mod._split_at(mod._new_str(text), 0))
                text = "".join(seq)     # a string has a NUL in it (or there are none): pass the lengths
            except TypeError:
                only(seq, EXACT_STR, str, where, "str")
                raise
            lens = array.array("q", map(len, seq))
            if sum(lens) != len(text):
                raise changed(where)
            return mod._split(mod._new_str(text), lens)
    elif spec[0] == "list":
        inner = column_writer(mod, spec[1])

        def write(seq, where):
            only(seq, EXACT_LIST, (list, tuple), where, "lists")
            flat = list(itertools.chain.from_iterable(seq))
            lens = array.array("q", map(len, seq))
            if sum(lens) != len(flat):
                raise changed(where)
            return mod._split(inner(flat, f"the lists in {where}"), lens)
    elif spec[0] == "tuple":
        columns = [column_writer(mod, s) for s in spec[1:]]
        count = len(columns)
        mask = sum(1 << i for i, s in enumerate(spec[1:]) if heap(s))

        def write(seq, where):
            only(seq, EXACT_TUPLE, tuple, where, "tuples")
            rows = tuple(seq)
            if not set(map(len, rows)) <= {count}:
                raise TypeError(f"{where} must hold only tuples of {count} items")
            cols = list(zip(*rows)) if rows else [()] * count
            if len(cols) != count:
                raise changed(where)
            built = []
            try:
                for i, (column, col) in enumerate(zip(columns, cols)):
                    built.append(column(col, f"item {i} of the tuples in {where}"))
                table = new_list(array.array("q", built), 2)    # owns the columns from here on
            except BaseException:
                for p in built:
                    decref(p)
                raise
            return checked(mod._zip(table, len(rows), mask))
    else:
        keys, values = column_writer(mod, spec[1]), column_writer(mod, spec[2])
        make = mod._raw(spec[3], 3)

        def write(seq, where):
            only(seq, EXACT_DICT, dict, where, "dicts")
            dicts = tuple(seq)
            lens = array.array("q", map(len, dicts))
            ks = list(itertools.chain.from_iterable(dicts))
            vs = list(itertools.chain.from_iterable(map(dict.values, dicts)))
            if not len(ks) == len(vs) == sum(lens):
                raise changed(where)
            built = []
            try:
                built.append(keys(ks, f"the keys of the dicts in {where}"))
                built.append(values(vs, f"the values of the dicts in {where}"))
                built.append(new_list(lens))
            except BaseException:
                for p in built:
                    decref(p)
                raise
            return checked(make(*built))        # takes over the three lists
    return write


EXACT_BOOL, EXACT_NUMBER, EXACT_STR = {bool}, {float, int}, {str}
EXACT_LIST, EXACT_TUPLE, EXACT_DICT = {list, tuple}, {tuple}, {dict}


def reader(mod, spec):
    """read(word) -> the Python value. A missing object (a null pointer) is None."""
    checked, decref = mod._checked, mod._decref
    if isinstance(spec, str):
        if spec == "str":
            return lambda p: mod._read_str(p) if p else None
        return {"int": None, "bool": bool, "float": float_out, "none": lambda p: None}[spec]
    if spec[0] == "list":
        column = column_reader(mod, spec[1])
        return lambda p: column(p) if p else None
    if spec[0] == "dict":
        keys, values = column_reader(mod, spec[1]), column_reader(mod, spec[2])

        def read(p):
            if not p:
                return None
            columns = []
            for what, column in ((0, keys), (1, values)):
                items = checked(mod._dict_list(p, what))
                try:
                    columns.append(column(items))
                finally:
                    decref(items)
            return dict(zip(*columns))
    else:
        # ints and floats come straight out of the record; the rest goes through its reader
        fields = [None if s in ("int", "float") else reader(mod, s) for s in spec[1:]]
        layout = "<" + "".join("d" if s == "float" else "q" for s in spec[1:])
        size = 8 * len(fields)

        def read(p):
            if not p:
                return None
            raw = struct.unpack(layout, ctypes.string_at(p + FIELDS, size))
            return tuple([w if field is None else field(w) for field, w in zip(fields, raw)])
    return read


def column_reader(mod, spec):
    """read(p) -> the items of the native list p as a Python list."""
    checked, decref, items_of, lens_of = mod._checked, mod._decref, mod._items, mod._lens
    if spec == "int":
        return items_of
    if spec == "bool":
        return lambda p: list(map(bool, items_of(p)))
    if spec == "float":
        return lambda p: items_of(p, "d")
    if spec == "none":
        return lambda p: [None] * peek(p + LEN)
    if spec == "str":
        def read(p):
            if not peek(p + LEN):
                return []
            flat = checked(mod._flat(p, 2))     # joined with NULs, if that can be taken apart again
            if flat:
                try:
                    return mod._read_str(flat).split("\0")
                finally:
                    decref(flat)
            lens = lens_of(p)
            flat = checked(mod._flat(p, 1))
            try:
                text = mod._read_str(flat)
            finally:
                decref(flat)
            return pieces(text, lens)
    elif spec[0] == "list":
        inner = column_reader(mod, spec[1])

        def read(p):
            lens = lens_of(p)
            flat = checked(mod._flat(p, 0))
            try:
                items = inner(flat)
            finally:
                decref(flat)
            return pieces(items, lens)
    elif spec[0] == "tuple":
        columns = [(i, 2 if heap(s) else 1, column_reader(mod, s)) for i, s in enumerate(spec[1:])]

        def read(p):
            cols = []
            for i, kind, column in columns:
                col = checked(mod._column(p, i, kind))      # without the tuples that are None
                try:
                    cols.append(column(col))
                finally:
                    decref(col)
            if cols and len(cols[0]) == peek(p + LEN):
                return list(zip(*cols))
            lens = lens_of(p)
            return restore(list(zip(*cols)) if cols else [()] * sum(n >= 0 for n in lens), lens)
    else:
        keys, values = column_reader(mod, spec[1]), column_reader(mod, spec[2])

        def read(p):
            lens = lens_of(p)
            columns = []
            for what, column in ((0, keys), (1, values)):
                flat = checked(mod._dict_flat(p, what))
                try:
                    columns.append(iter(column(flat)))
                finally:
                    decref(flat)
            ks, vs = columns
            return [None if n < 0 else dict(zip(itertools.islice(ks, n), itertools.islice(vs, n))) for n in lens]
    return read


class CompiledModule:
    """The functions of one compiled file. Use `load` to get one."""

    def __init__(self, lib_path, nogil=False):
        # The Party runtime is not thread-safe: only one thread may be inside
        # it at a time, which the module's lock sees to (see _wrap). PyDLL
        # also keeps the interpreter lock during a call; with nogil the calls
        # go through CDLL, which lets go of it, so other threads run Python
        # code meanwhile.
        self._nogil = bool(nogil)
        try:
            lib = self._lib = (ctypes.CDLL if nogil else ctypes.PyDLL)(lib_path)
            start = ctypes.addressof(ctypes.c_char.in_dll(lib, "party_manifest"))
            manifest = json.loads(ctypes.string_at(start))
        except (OSError, ValueError) as e:
            raise AccelError(f"{lib_path} is not a library built by party --shared: {e}") from None
        self.__name__ = manifest["module"]
        self.__file__ = lib_path
        self._manifest = manifest
        self._pending = word.in_dll(lib, "rtg_host_err")
        self._live = word.in_dll(lib, "rtg_live")       # heap blocks in use, for leak tests
        if not hasattr(lib, "pyx__dict_flat") or any("specs" not in f for f in manifest["functions"].values()):
            raise AccelError(f"{lib_path} was built by an older Party; build it again")
        self._str_new = self._raw("pyx__str_new", 1)
        self._list_new = self._raw("pyx__list_new", 2)
        self._record_new = self._raw("pyx__record_new", 2)
        self._dict_list = self._raw("pyx__dict_list", 2)
        self._lens_of = self._raw("pyx__lens", 1)
        self._flat = self._raw("pyx__flat", 2)
        self._split_at = self._raw("pyx__split", 2)
        self._zip = self._raw("pyx__zip", 3)
        self._column = self._raw("pyx__column", 3)
        self._dict_flat = self._raw("pyx__dict_flat", 2)
        self._message = self._raw("pyx__error_message", 0)
        self._decref = self._raw("rt_decref", 1)
        self._class = self._raw("rt_host_error_class", 1)
        self._clear = self._raw("rt_host_error_clear", 0)
        self._exceptions = {}
        # One call at a time, from converting its arguments to reading its
        # result or its exception: each of those steps enters the compiled
        # code, and the exception waits in a place there is only one of.
        # Re-entrant, because converting an argument can run Python code (a
        # __len__, a finalizer) that calls into the module again; between two
        # entries into the compiled code that is safe.
        self._lock = threading.RLock()
        for name, names in manifest["exceptions"].items():
            setattr(self, name, self._exception_class(names))
        self._checked(self._raw("pyx__init", 0)())      # the file's top-level code
        for name, spec in manifest["functions"].items():
            setattr(self, name, self._wrap(name, spec))
        self.__all__ = sorted(manifest["functions"])    # what can be called from Python

    def __repr__(self):
        return f"<Party-compiled module {self.__name__!r} from {self.__file__!r}>"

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
        """The result of an entry point that is not a compiled function of
        the file. A call that fails returns 0, so only then is there an
        exception to look for."""
        if not result and self._pending.value:
            raise self._error()
        return result

    def _read_str(self, p):
        n = peek(p + LEN)
        return ctypes.string_at(p + CHARS, n * 4).decode("utf-32-le", "surrogatepass")

    def _new_str(self, text):
        data = text.encode("utf-32-le", "surrogatepass")
        p = self._checked(self._str_new(len(data) // 4))
        if data:
            ctypes.memmove(p + CHARS, data, len(data))
        return p

    def _new_list(self, numbers, kind=1):
        """A new native list of the 8-byte items of an array. With kind 2
        they are objects, which the list owns from then on."""
        n = len(numbers)
        p = self._checked(self._list_new(n, kind))
        if n:
            ctypes.memmove(peek(p + ITEMS), numbers.buffer_info()[0], 8 * n)
            poke(p + LEN, n)
        return p

    def _items(self, p, code="q"):
        """The items of a native list of ints, or of floats (code "d"), as a Python list."""
        n = peek(p + LEN)
        if not n:
            return []
        return memoryview(ctypes.string_at(peek(p + ITEMS), 8 * n)).cast(code).tolist()

    def _lens(self, p):
        """The length of every object in a native list; -1 for a None."""
        sizes = self._checked(self._lens_of(p))
        try:
            return self._items(sizes)
        finally:
            self._decref(sizes)

    def _split(self, flat, lens):
        """A native list of the pieces of `flat`, a native str or list that
        is taken over, with the lengths in the array `lens`."""
        try:
            sizes = self._new_list(lens)
        except BaseException:
            self._decref(flat)
            raise
        return self._checked(self._split_at(flat, sizes))

    def _from_array(self, a, kind, flat=False):
        """A new native list holding a copy of a NumPy array ("d" float64, "q"
        int64, "f" float32, "i" int32, "B" uint8): one list for one dimension
        ("d1"), and for two ("d2") a list of rows, or with `flat` one list
        that starts with the number of columns and goes on with the rows one
        after the other. The numbers are copied as one block."""
        np = sys.modules["numpy"]
        if kind[0] in "dq":
            block = a if a.flags.c_contiguous else np.ascontiguousarray(a)
        else:       # float32 as float64, int32 and uint8 as int64: every one of their numbers has an exact twin
            block = a.astype(np.float64 if kind[0] == "f" else np.int64)
        n = block.size
        lead = 1 if kind[1] == "2" and flat else 0
        p = self._checked(self._list_new(n + lead, 1))
        items = peek(p + ITEMS)
        if lead:
            columns = a.shape[1]
            poke(items, struct.unpack("<q", struct.pack("<d", float(columns)))[0] if kind[0] in "df" else columns)
        if n:
            ctypes.memmove(items + 8 * lead, block.__array_interface__["data"][0], 8 * n)
        poke(p + LEN, n + lead)
        if kind[1] == "2" and not flat:
            p = self._split(p, array.array("q", [a.shape[1]]) * a.shape[0])
        return p

    def _to_array(self, p, kind, flat=False):
        """The numbers of a native list as a new NumPy array: of a list, of a
        list of rows of one length, or with `flat` of one list that starts
        with the number of columns."""
        np = sys.modules["numpy"]
        if kind[1] == "2" and not flat:
            rows = peek(p + LEN)
            joined = self._checked(self._flat(p, 0))
            try:
                return self._to_array(joined, kind[0] + "1").reshape(rows, -1)
            finally:
                self._decref(joined)
        lead = 1 if kind[1] == "2" else 0
        n = peek(p + LEN) - lead
        items = peek(p + ITEMS)
        out = np.empty(n, np.float64 if kind[0] in "df" else np.int64)
        if n:
            ctypes.memmove(out.ctypes.data, items + 8 * lead, 8 * n)
        if lead:
            first = peek(items)
            out = out.reshape(-1, int(float_out(first)) if kind[0] in "df" else first)
        return out if kind[0] in "dq" else out.astype({"f": np.float32, "i": np.int32, "B": np.uint8}[kind[0]])

    def _array_caller(self, name, kinds, writes, result, flat=False, lists=()):
        """call(args) for a compiled function some of whose parameters are
        NumPy arrays: `kinds` has "d1", "q2" ... for those (float64, int64,
        float32, int32 or uint8, as d q f i B, and the dimensions) and None
        for the others. With `flat`, arrays of two dimensions travel as one
        list (see _from_array). The Python lists at the positions in `lists`
        are given what the compiled code left in its copies of them, in place,
        when the call has ended well. The compiled code works on copies; the arrays whose
        positions are in `writes` get the numbers back when the call has
        ended well, and are untouched when it raised. `result` says what to
        hand back: ("none",), ("plain",) for the value as it is, ("numpy",)
        for the value as a NumPy number, ("tagged",) for a pair of the value
        and whether it is a NumPy number, ("param", i) for the array passed
        at i, ("new", kind) for a new array."""
        spec = self._manifest["functions"][name]
        fn = self._raw(spec["symbol"], len(spec["params"]))
        params = spec["params"]
        into = [None if kind else writer(self, s) for kind, s in zip(kinds, spec["specs"])]
        held = [heap(s) for s in spec["specs"]]
        how = result[0]
        scalar = spec["rspec"][1] if how == "tagged" else spec["rspec"]
        read = reader(self, spec["rspec"]) if how in ("plain", "numpy", "tagged") else None
        release = how == "plain" and heap(spec["rspec"])
        pending, decref, lock = self._pending, self._decref, self._lock
        flush_first = self._manifest["prints"]
        writes = sorted(writes)
        back = [(i, reader(self, spec["specs"][i])) for i in sorted(lists)]
        kept = sorted(set(writes) | set(lists))

        def call(args):
            np = sys.modules.get("numpy")       # only needed where there are arrays
            with lock:
                words = []
                try:
                    for write, kind, value, pname in zip(into, kinds, args, params):
                        words.append(self._from_array(value, kind, flat) if kind else write(value, pname))
                except BaseException:
                    for p, h in zip(words, held):
                        if h:
                            decref(p)
                    raise
                for i in kept:          # the compiled function gives up what it is passed: keep these alive
                    poke(words[i], peek(words[i]) + 1)
                if flush_first:
                    sys.stdout.flush()
                value = fn(*words)
                try:
                    if not value and pending.value:
                        raise self._error()
                    for i in writes:
                        args[i][...] = self._to_array(words[i], kinds[i], flat).reshape(args[i].shape)
                    for i, read_list in back:
                        restore_list(args[i], read_list(words[i]))
                finally:
                    for i in kept:
                        decref(words[i])
                if how == "none":
                    return None
                if how == "param":
                    return args[result[1]]
                if how == "new":
                    try:
                        return self._to_array(value, result[1], flat)
                    finally:
                        decref(value)
                if how == "tagged":
                    try:
                        answer, numpy_number = read(value)
                    finally:
                        decref(value)
                elif release:           # a list, a str ...: only from a function that never sees a NumPy number
                    try:
                        return read(value)
                    finally:
                        decref(value)
                else:
                    answer, numpy_number = (read(value) if read is not None else value), how == "numpy"
                if numpy_number:
                    if len(result) > 1 and result[1]:       # a float32, an int32 ...: said by the caller
                        return getattr(np, result[1])(answer)
                    return {"float": np.float64, "int": np.int64, "bool": np.bool_}[scalar](answer)
                return answer

        return call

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
        into = [writer(self, s) for s in spec["specs"]]
        held = [heap(s) for s in spec["specs"]]
        read = reader(self, spec["rspec"])
        release = heap(spec["rspec"])
        flush_first = self._manifest["prints"]
        pending, decref = self._pending, self._decref
        lock = self._lock

        def call(*args, **kwargs):
            if kwargs or len(args) != len(params):
                args = bind(name, params, defaults, args, kwargs)
            with lock:      # until the result, or the exception, has been read
                words = []
                try:
                    for write, value, pname in zip(into, args, params):
                        words.append(write(value, pname))
                except BaseException:
                    for p, h in zip(words, held):   # nothing was handed over yet
                        if h:
                            decref(p)
                    raise
                if flush_first:         # keep the host's output and the compiled code's in order
                    sys.stdout.flush()
                result = fn(*words)     # the compiled function takes over its arguments
                if not result:          # what a call that raised returns
                    if pending.value:
                        raise self._error()
                    return read(0) if read is not None else 0
                if read is None:
                    return result
                if not release:
                    return read(result)
                try:
                    return read(result)
                finally:
                    decref(result)

        call.__name__ = call.__qualname__ = name
        annotated = ", ".join(f"{p}: {t}" for p, t in zip(params, spec["types"]))
        call.__doc__ = f"{name}({annotated}) -> {spec['ret']}\n\nCompiled by Party from {self.__name__}.py."
        return call


def restore_list(mine, theirs):
    """Makes the Python list `mine` hold what `theirs` holds, keeping the lists inside it that are
    still in place, so that whoever else refers to them sees the change too."""
    if len(mine) == len(theirs) and theirs and all(type(a) is list and type(b) is list for a, b in zip(mine, theirs)):
        for a, b in zip(mine, theirs):
            restore_list(a, b)
    else:
        mine[:] = theirs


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
