"""Runs NumPy's own tests against party.numpy, and says how many pass and why the others do not.

    path/to/python tests/numpy/suite.py [file ...]      (lib/tests/test_shape_base.py, ma, ...; nothing for the usual list)
        --with-numpy    let the cup hand what it does not have to NumPy, as it does when NumPy is installed
        --real          run them on NumPy itself: checks this runner, and gives the number of tests there are
        --causes N      how many causes of failure to print (40)
        --save FILE     write every test's outcome there as JSON
        --limit S       seconds a test may take (20)

The tests are the ones in the installed NumPy. In a process of its own, each file is read with `numpy` meaning the cup
(and numpy.testing, numpy.ma and numpy.polynomial its modules), and with the few things the tests use of pytest, which
is not needed. A name the cup does not have does not stop a file from loading: only the tests that use it fail. Nor
does a process that dies: the test it was at counts as an error, and the next process goes on after it.
"""
import argparse
import concurrent.futures
import ast
import builtins
import contextlib
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import io
import itertools
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[2]
NUMPY = pathlib.Path(importlib.util.find_spec("numpy").origin).parent
USUAL = ["lib/tests", "polynomial/tests", "ma/tests", "linalg/tests", "fft/tests"] + [
    f"_core/tests/test_{name}.py" for name in (
        "umath", "multiarray", "numeric", "ufunc", "indexing", "shape_base", "einsum", "scalarmath", "dtype")]
PACKAGE, HOME = "numpy", NUMPY             # whose tests these are: tests/scipy/suite.py puts SciPy here
MORE_FIXTURES = {}                          # fixtures that belong to no file: name -> a function that makes it
SHARED = []                                 # functions that give the modules whose fixtures a test module has as well, the nearest last
JOBS = 1                                    # how many files at once (--jobs)
MEMORY = 6 << 20        # kilobytes a test process may have


# ================================================================ what the tests use of pytest

def signature(function):
    """inspect.signature, also for annotations with names that only a type checker has."""
    try:
        return inspect.signature(function)
    except NameError:
        import annotationlib
        return inspect.signature(function, annotation_format=annotationlib.Format.FORWARDREF)


class Skipped(Exception):
    """Raised by a test that does not want to run."""


class Failed(AssertionError):
    """Raised by pytest.fail, and when an expected exception or warning does not come."""


class Mark:
    """One pytest.mark.<name>(...), put on functions and classes as an entry of their `_marks`."""

    def __init__(self, name, args=(), kwargs={}):
        self.name, self.args, self.kwargs = name, args, kwargs

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and not kwargs and (inspect.isfunction(args[0]) or inspect.isclass(args[0])):
            args[0]._marks = [*vars(args[0]).get("_marks", ()), self]
            return args[0]
        return Mark(self.name, args, kwargs)


class Marks:
    def __getattr__(self, name):
        return Mark(name)


class Param:
    def __init__(self, *values, marks=(), id=None):
        self.values, self.marks = values, marks if isinstance(marks, (list, tuple)) else [marks]


class ExceptionInfo:
    value = type = None

    def match(self, pattern):
        if not re.search(pattern, str(self.value)):
            raise Failed(f"Regex pattern did not match.\n Regex: {pattern!r}\n Input: {str(self.value)!r}")
        return True

    def __str__(self):
        return repr(self.value)


@contextlib.contextmanager
def raising(expected, match):
    info = ExceptionInfo()
    try:
        yield info
    except expected as e:
        info.value, info.type = e, type(e)
        if match is not None:
            info.match(match)
    else:
        names = [e.__name__ for e in (expected if isinstance(expected, tuple) else (expected,))]
        raise Failed(f"DID NOT RAISE {' or '.join(names)}")


def raises(expected, *args, match=None, **kwargs):
    if not args:
        return raising(expected, match)
    with raising(expected, None) as info:
        args[0](*args[1:], **kwargs)
    return info


def warns(expected_warning=Warning, *args, match=None, **kwargs):
    if not args:
        return warning(expected_warning, match)
    with warning(expected_warning, None):
        return args[0](*args[1:], **kwargs)


@contextlib.contextmanager
def warning(expected, match):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        yield seen
    if not any(issubclass(w.category, expected) and (match is None or re.search(match, str(w.message))) for w in seen):
        raise Failed(f"DID NOT WARN {expected.__name__ if isinstance(expected, type) else expected}")


class approx:
    def __init__(self, expected, rel=1e-6, abs=1e-12, nan_ok=False):
        self.expected, self.rel, self.abs, self.nan_ok = expected, rel or 1e-6, abs or 1e-12, nan_ok

    def __eq__(self, other):
        if isinstance(self.expected, (list, tuple)):
            return len(other) == len(self.expected) and all(a == approx(e, self.rel, self.abs, self.nan_ok) for a, e in zip(other, self.expected))
        if self.expected != self.expected:
            return self.nan_ok and other != other
        return other == self.expected or bool(builtins.abs(other - self.expected) <= max(self.rel * builtins.abs(self.expected), self.abs))

    def __repr__(self):
        return f"approx({self.expected!r})"


def importorskip(name, *args, **kwargs):
    try:
        return importlib.import_module(name)
    except ImportError:
        raise Skipped(f"no module {name}")


def leave(kind):
    def function(reason="", *args, **kwargs):
        raise kind(kwargs.get("msg") or reason)
    return function


def fixture(function=None, *, scope="function", params=None, autouse=False, name=None, ids=None):
    def mark(f):
        f._fixture = {"params": params, "autouse": autouse, "name": name}
        return f
    return mark(function) if function else mark


def pytest_module():
    """The stand-in for pytest."""
    module = types.ModuleType("pytest")
    vars(module).update(
        mark=Marks(), param=Param, raises=raises, warns=warns, approx=approx, importorskip=importorskip, fixture=fixture,
        skip=leave(Skipped), xfail=leave(Skipped), fail=leave(Failed), deprecated_call=functools.partial(warns, (DeprecationWarning, FutureWarning)),
        PytestUnraisableExceptionWarning=Warning)
    module.skip.Exception, module.fail.Exception = Skipped, Failed
    return module


class MonkeyPatch:
    """The fixture that changes things for the length of a test."""

    def __init__(self):
        self.undo_list = []

    def setattr(self, target, name, value, raising=True):
        old = vars(target).get(name, self)
        self.undo_list.append(lambda: delattr(target, name) if old is self else setattr(target, name, old))
        setattr(target, name, value)

    def delattr(self, target, name, raising=True):
        old = getattr(target, name)
        self.undo_list.append(lambda: setattr(target, name, old))
        delattr(target, name)

    def setitem(self, target, key, value):
        old = target.get(key, self)
        self.undo_list.append(lambda: target.pop(key) if old is self else target.__setitem__(key, old))
        target[key] = value

    def setenv(self, name, value, prepend=None):
        self.setitem(os.environ, name, str(value))

    def delenv(self, name, raising=True):
        if name in os.environ:
            old = os.environ.pop(name)
            self.undo_list.append(lambda: os.environ.__setitem__(name, old))

    def chdir(self, path):
        old = os.getcwd()
        self.undo_list.append(lambda: os.chdir(old))
        os.chdir(path)

    @contextlib.contextmanager
    def context(self):
        patch = MonkeyPatch()
        try:
            yield patch
        finally:
            patch.undo()

    def undo(self):
        while self.undo_list:
            self.undo_list.pop()()


class Folder(type(pathlib.Path())):
    """The fixture tmpdir: a path with the methods of pytest's older paths."""

    def join(self, *names):
        return Folder(self, *names)

    def write(self, data):
        (self.write_bytes if isinstance(data, bytes) else self.write_text)(data)


class Captured:
    """The fixture that reads what was printed."""

    def __init__(self):
        self.out, self.err = io.StringIO(), io.StringIO()

    def readouterr(self):
        both = types.SimpleNamespace(out=self.out.getvalue(), err=self.err.getvalue())
        for f in (self.out, self.err):
            f.seek(0)
            f.truncate()
        return both


# ================================================================ the cup in NumPy's place

class NotInCup(Exception):
    """A test used something the cup does not have."""


class Missing:
    """Stands for something the cup does not have while a file is loaded; any use of it in a test raises NotInCup."""
    loading = True

    def __init__(self, name):
        self.__dict__["_name"] = name

    def _more(self, text):
        if not Missing.loading:
            raise NotInCup(f"{self._name} is not in the cup")
        return Missing(self._name + text)

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__") or name in ("_marks", "_fixture"):
            raise AttributeError(name)
        return self._more("." + name)

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and inspect.isfunction(args[0]) and Missing.loading:       # a decorator
            return args[0]
        return self._more("()")

    def __getitem__(self, index):
        return self._more("[]")

    def __iter__(self):
        return iter([self._more("")])

    def __mro_entries__(self, bases):
        return ()

    def __bool__(self):
        self._more("")
        return True

    def __or__(self, other):
        return self._more("")

    __ror__ = __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __pow__ = __neg__ = __or__

    def __repr__(self):
        return f"<{self._name}: not in the cup>"


class Alias(types.ModuleType):
    """A module of NumPy's made of things of the cup: the first of `sources` that has a name gives it."""

    def __init__(self, name, sources, path=None):
        super().__init__(name)
        self.__dict__["_sources"] = sources
        self.__file__ = str(path or NUMPY / "__init__.py")
        self.__path__ = []

    def __getattr__(self, name):
        for source in self._sources:
            try:
                return getattr(source, name)
            except AttributeError:
                pass
        if name.startswith("__") and name != "__version__":
            raise AttributeError(name)
        full = f"{self.__name__}.{name}".replace("numpy.", "np.", 1)
        if Missing.loading:
            return Missing(full)
        raise AttributeError(f"{full} is not in the cup")


class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Finds numpy and what is below it: the cup's modules, NumPy's own helpers for tests, and empty ones for the rest."""

    def __init__(self, modules, cup):
        self.modules, self.cup = modules, cup

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] not in ("numpy", "hypothesis"):
            return None
        file = NUMPY.joinpath(*name.split(".")[1:]).with_suffix(".py")
        if name not in self.modules and file.exists() and (".tests." in name or name == "numpy.ma.testutils"):
            return importlib.util.spec_from_file_location(name, file)
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return self.modules.get(spec.name) or Alias(spec.name, [self.cup] if self.cup and spec.name.startswith("numpy") else [])

    def exec_module(self, module):
        pass


def put_cup_in_place(with_numpy):
    """Make `import numpy`, and the modules below it, find the cup."""
    sys.path.insert(0, str(ROOT))
    if not with_numpy:
        sys.modules["numpy"] = None             # so that the cup does not find it either
    import party.numpy as cup
    real = sys.modules["numpy"]
    for name in ("fft", "linalg", "random", "lib", "strings", "char", "rec", "dtypes", "emath", "ctypeslib") if real else ():
        getattr(real, name)                     # loaded now: later `import numpy` is the cup's
    del sys.modules["numpy"]
    from party.numpy import _ma, _polynomial, _testing
    for name in [name for name in sys.modules if name.startswith("numpy.")]:
        if not re.match(r"numpy\._core\._(methods|dtype|internal|exceptions|ufunc_config)", name):     # NumPy's C code imports these as it runs
            del sys.modules[name]

    plain = Alias("numpy", [cup])
    modules = {"numpy": plain, "numpy._core": Alias("numpy._core", [cup])}
    plain._core = modules["numpy._core"]
    for name, sources in {"testing": [_testing], "testing._private": [_testing], "testing._private.utils": [_testing], "ma": [_ma],
                          "ma.core": [_ma], "ma.extras": [_ma], "polynomial": [_polynomial], "polynomial._polybase": [_polynomial]}.items():
        modules[f"numpy.{name}"] = Alias(f"numpy.{name}", sources)
    for name in ("polynomial", "chebyshev", "legendre", "laguerre", "hermite", "hermite_e", "polyutils"):
        modules[f"numpy.polynomial.{name}"] = getattr(_polynomial, name)
    from party.numpy import _files, _lib, _more, _records
    modules["numpy.lib"] = Alias("numpy.lib", [types.SimpleNamespace(stride_tricks=_more), cup.lib, cup])
    chunk = types.SimpleNamespace(_loadtxt_chunksize=50000)         # a detail of NumPy's reader that its tests change; the cup reads line by line
    for name, sources in {"_stride_tricks_impl": [_more, cup], "stride_tricks": [_more, cup], "_npyio_impl": [chunk, cup], "array_utils": [_lib, _more],
                          "_format_impl": [_files.format], "format": [_files.format], "_datasource": [_files], "_iotools": [_files], "npyio": [_files, cup], "recfunctions": [_records.recfunctions], "_version": [_more], "_arrayterator_impl": [_more], "mixins": [_more],
                          "_utils_impl": [_files.format, cup],
                          "_array_utils_impl": [_lib, _more]}.items():
        modules[f"numpy.lib.{name}"] = Alias(f"numpy.lib.{name}", sources)
        setattr(modules["numpy.lib"], name, modules[f"numpy.lib.{name}"])
    errors = types.SimpleNamespace(UFuncTypeError=cup._UFuncTypeError, _UFuncNoLoopError=cup._UFuncTypeError, _UFuncCastingError=cup._UFuncTypeError,
                                   _ArrayMemoryError=MemoryError)
    modules["numpy._core._exceptions"] = Alias("numpy._core._exceptions", [errors, cup.exceptions])
    modules["numpy._core._exceptions"].__all__ = []
    setattr(modules["numpy._core"], "_exceptions", modules["numpy._core._exceptions"])
    internal = types.SimpleNamespace(_dtype_from_pep3118=cup._wide.of_format, _reconstruct=_more.reconstruct, _frombuffer=_more.from_pickled_buffer, sctypes=cup._sctypes)
    modules["numpy._core"]._sources.append(internal)
    modules["numpy._core._internal"] = Alias("numpy._core._internal", [internal, cup])
    for old in ("core", "core.multiarray", "core._internal", "core.numeric", "_core.multiarray"):        # what old pickles name
        modules[f"numpy.{old}"] = Alias(f"numpy.{old}", [internal, cup])
    modules["numpy._core.records"] = modules["numpy.rec"] = Alias("numpy.rec", [_records])
    modules["numpy._core"]._sources.append(types.SimpleNamespace(records=modules["numpy.rec"]))
    modules["numpy.ma.mrecords"] = Alias("numpy.ma.mrecords", [_records.mrecords])
    # the tests go through every ufunc by way of the dictionary of NumPy's C module
    umath = modules["numpy._core.umath"] = Alias("numpy._core.umath", [cup, internal])
    umath.__dict__.update({name: f for name, f in vars(cup).items() if isinstance(f, cup.ufunc)})
    modules["numpy._core"].umath = umath
    modules["numpy._core.shape_base"] = Alias("numpy._core.shape_base", [cup, _lib])
    modules["numpy._core.numeric"] = Alias("numpy._core.numeric", [cup, _lib, internal])
    for name in ("linalg", "fft", "random", "exceptions", "dtypes", "char", "strings", "emath", "typing"):
        if name in vars(cup):
            modules[f"numpy.{name}"] = Alias(f"numpy.{name}", [getattr(cup, name)])
    for name in getattr(cup.random, "_MODULES", ()):
        modules[f"numpy.random.{name}"] = Alias(f"numpy.random.{name}", [getattr(cup.random, name)])
    for name in ("testing", "ma", "polynomial", "linalg", "fft", "random", "exceptions", "rec", "char", "strings", "emath", "typing"):
        if f"numpy.{name}" in modules:
            setattr(plain, name, modules[f"numpy.{name}"])
    modules["numpy._utils"] = types.SimpleNamespace(
        asbytes=lambda s: s if isinstance(s, bytes) else str(s).encode("latin1"), asunicode=lambda s: s.decode("latin1") if isinstance(s, bytes) else str(s))
    for name in ("core", "extras", "mrecords"):
        setattr(modules["numpy.ma"], name, modules[f"numpy.ma.{name}"])
    sys.meta_path.insert(0, Finder(modules, cup))


# ================================================================ loading a file

def parse(path):
    """The source of a test file as a tree."""
    return ast.parse(path.read_text())


def load(path):
    """(the names of a test file, its parts that could not be run as [(names of tests, exception)]).

    The file is run statement by statement. One that raises is left out; of a class, only the member that did.
    """
    module = types.ModuleType(".".join((PACKAGE, *path.relative_to(HOME).with_suffix("").parts)))
    module.__file__ = str(path)
    module.__package__ = module.__name__.rpartition(".")[0]
    sys.modules[module.__name__] = module
    lost = []
    plain_build = builtins.__build_class__

    def build(function, name, *bases, **kwargs):            # a subclass of a type that cannot have any
        try:
            return plain_build(function, name, *bases, **kwargs)
        except TypeError as e:
            if "not an acceptable base type" in str(e):
                return Missing(f"a subclass of np.{bases[0].__name__}")
            raise
    builtins.__build_class__ = build
    try:
        for node in parse(path).body:
            while True:
                try:
                    exec(compile(ast.Module([node], []), str(path), "exec"), vars(module))
                    break
                except Exception as e:
                    lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == str(path)]
                    part = next((m for m in getattr(node, "body", ()) if isinstance(node, ast.ClassDef) and lines
                                 and first_line(m) <= lines[-1] <= m.end_lineno and len(node.body) > 1), None)
                    if part is None:
                        lost.append((tests_in(node), e))
                        for name in names_of(node):
                            vars(module)[name] = Missing(f"{name} of the test file, which failed to load ({type(e).__name__}: {str(e)[:80]})")
                        break
                    lost.append(([f"{node.name}.{n}" for n in tests_in(part)], e))
                    node.body.remove(part)
    finally:
        builtins.__build_class__ = plain_build
        Missing.loading = False
    return module, lost


def first_line(node):
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])


def tests_in(node):
    """The names of the tests a statement defines."""
    if isinstance(node, ast.FunctionDef):
        return [node.name] if node.name.startswith("test") else []
    if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
        return [f"{node.name}.{n}" for m in node.body for n in tests_in(m)]
    return []


def names_of(node):
    """The names a statement would have bound."""
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [(a.asname or a.name).split(".")[0] for a in node.names]
    return [n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]


# ================================================================ finding and running tests

def marks_of(*things):
    return [m for t in things for m in (vars(t).get("_marks", ()) if hasattr(t, "__dict__") else ())]


def collect(module):
    """Every test of a module as (name, class or None, function, marks)."""
    extra = vars(module).get("pytestmark", [])
    extra = extra if isinstance(extra, list) else [extra]
    for name, thing in list(vars(module).items()):
        if name.startswith("test") and inspect.isfunction(thing):
            yield name, None, thing, marks_of(thing) + extra
        elif name.startswith("Test") and inspect.isclass(thing) and thing.__init__ is object.__init__ or \
                inspect.isclass(thing) and any(c.__name__ == "TestCase" and c is not thing for c in thing.__mro__) and thing.__module__ == module.__name__:
            found = {}
            for cls in reversed(thing.__mro__):
                for key, value in vars(cls).items():
                    if key.startswith("test"):
                        found[key] = value
            for key, value in found.items():
                value = value.__func__ if isinstance(value, staticmethod) else value
                if callable(value):
                    yield f"{name}.{key}", thing, value, marks_of(value, *thing.__mro__) + extra


def cases(marks):
    """The arguments of each run of a test that has parametrize marks, with the marks of those arguments."""
    lists = []
    for mark in marks:
        if mark.name == "parametrize":
            names, values = (*mark.args, *mark.kwargs.values())[:2]
            listed = not isinstance(names, str)                 # each value is then a list with an entry for each name
            names = [n.strip() for n in names.split(",") if n.strip()] if isinstance(names, str) else list(names)
            rows = []
            for value in values:
                given = value if isinstance(value, Param) else Param(*(value if (listed or len(names) > 1) and not isinstance(value, Missing) else (value,)))
                entries = given.values if len(given.values) == len(names) else given.values * len(names)
                rows.append((dict(zip(names, entries)), given.marks))
            lists.append(rows)
    for rows in itertools.product(*reversed(lists)):
        yield {k: v for row, _ in rows for k, v in row.items()}, [m for _, ms in rows for m in ms]


def missing_in(value, depth=2):
    """The first thing among a test's arguments that the cup does not have."""
    if isinstance(value, Missing):
        return value
    if isinstance(value, (list, tuple, dict)) and depth:
        for v in value.values() if isinstance(value, dict) else value:
            found = missing_in(v, depth - 1)
            if found is not None:
                return found


class Fixtures:
    """Makes the arguments of a test that are fixtures, and cleans up after them."""

    def __init__(self, module, cls, instance, chosen):
        self.instance, self.chosen, self.cleanups, self.made = instance, chosen, [], {}
        self.known = {}
        shared = [vars(m) for give in SHARED for m in give(module)]
        for space in (*shared, vars(module), *(vars(c) for c in reversed(cls.__mro__))) if cls else (*shared, vars(module)):
            for key, value in list(space.items()):
                about = getattr(value, "_fixture", None)
                if isinstance(about, dict):
                    self.known[about["name"] or key] = getattr(value, "__func__", value), about

    def needs(self, names):
        """These fixtures and the ones they are made from."""
        found = []
        for name in names:
            if name in self.known and name not in found:
                found += [name, *self.needs(signature(self.known[name][0]).parameters)]
        return found

    def choices(self, names):
        """Every choice of parameters for these fixtures, as {fixture: parameter}."""
        having = [n for n in dict.fromkeys(self.needs(names)) if self.known[n][1]["params"]]
        return [dict(zip(having, row)) for row in itertools.product(*(self.known[n][1]["params"] for n in having))]

    def get(self, name):
        if name not in self.made:
            self.made[name] = self._own(name) if name in self.known else MORE_FIXTURES[name](self) if name in MORE_FIXTURES else getattr(self, "_" + name)()
        return self.made[name]

    def _own(self, name):
        f, _ = self.known[name]
        param = self.chosen.get(name)
        request = self._request()
        request.param = param.values[0] if isinstance(param, Param) else param
        special = {"self": self.instance, "cls": self.instance, "request": request}
        result = f(*(special[p] if p in special else self.get(p) for p in signature(f).parameters))
        if inspect.isgenerator(result):
            self.cleanups.append(lambda: next(result, None))
            return next(result)
        return result

    def _request(self):
        node = types.SimpleNamespace(name="test", add_marker=self._marked, get_closest_marker=lambda name: None)
        return types.SimpleNamespace(getfixturevalue=self.get, node=node, applymarker=self._marked, fixturenames=[*self.known, *self.made], config=self._pytestconfig())

    def _marked(self, mark):
        """A test that says of itself that it fails, or is to be skipped."""
        if getattr(mark, "name", "") in ("xfail", "skip"):
            raise Skipped("marked so while it ran")

    def _pytestconfig(self):
        return types.SimpleNamespace(getoption=lambda name, default=None: default, getini=lambda name: None)

    def _tmp_path(self):
        path = pathlib.Path(tempfile.mkdtemp())
        self.cleanups.append(lambda: shutil.rmtree(path, ignore_errors=True))
        return path

    def _tmpdir(self):
        return Folder(self._tmp_path())

    def _monkeypatch(self):
        patch = MonkeyPatch()
        self.cleanups.append(patch.undo)
        return patch

    def _capsys(self):
        captured = Captured()
        for name in ("out", "err"):
            stack = {"out": contextlib.redirect_stdout, "err": contextlib.redirect_stderr}[name](getattr(captured, name))
            stack.__enter__()
            self.cleanups.append(functools.partial(stack.__exit__, None, None, None))
        return captured

    def clean(self):
        while self.cleanups:
            self.cleanups.pop()()


class TimedOut(BaseException):
    """Raised in a test that takes too long."""


class _Everything:
    def __contains__(self, name):
        return True


def runs(module, name, cls, function, marks):
    """The runs of one test: (name, a function that does it, its marks)."""
    wanted = [p for p in signature(function).parameters.values() if p.default is p.empty and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]
    is_method = cls is not None and not isinstance(inspect.getattr_static(cls, function.__name__, None), staticmethod)
    takes = {p.name for p in signature(function).parameters.values()} if not any(p.kind == p.VAR_KEYWORD for p in signature(function).parameters.values()) else _Everything()
    wanted = [p.name for p in wanted][1 if is_method else 0:]
    used = [m.args for m in marks if m.name == "usefixtures"]
    shelf = Fixtures(module, cls, None, {})
    autos = [n for n, (_, about) in shelf.known.items() if about["autouse"]]
    rows = list(cases(marks))
    given = set(rows[0][0]) if rows else set()              # what parametrize gives is no fixture here, even if one has that name
    choices = shelf.choices([*autos, *(n for names in used for n in names), *(n for n in wanted if n not in given)])

    for k, ((args, more), choice) in enumerate(itertools.product(rows, choices)):
        def run(args=args, choice=choice):
            lack = missing_in(args) or missing_in(choice)
            if lack is not None:
                raise NotInCup(f"{lack._name} is not in the cup")
            instance = cls() if cls and not hasattr(cls, "assertEqual") else cls(function.__name__) if cls else None
            fixtures = Fixtures(module, cls, instance, choice)
            fixtures.made.update(args)                          # (a fixture may ask for what parametrize gives)
            args = {k: v for k, v in args.items() if k in takes}
            try:
                for setup in ("setup_class", "setup_method", "setUp"):
                    if hasattr(instance, setup):
                        f = getattr(instance, setup)
                        f(*([function] if setup == "setup_method" and len(signature(f).parameters) else []))
                for n in [*autos, *(n for names in used for n in names)]:
                    fixtures.get(n)
                found = {n: fixtures.get(n) for n in wanted if n not in args}
                function(*([instance] if is_method else []), **args, **found)
            finally:
                fixtures.clean()
                for teardown in ("teardown_method", "tearDown"):
                    if hasattr(instance, teardown):
                        getattr(instance, teardown)()
        chosen = [m for param in choice.values() if isinstance(param, Param) for m in param.marks]
        yield f"{name}[{k}]" if args or choice else name, run, marks + more + chosen


def skipped_by(marks):
    """Whether marks say not to run a test: it is slow, or expected to fail, or a condition holds."""
    for m in marks:
        if m.name in ("skip", "slow", "xslow", "xfail") and not (m.name == "xfail" and m.args and not isinstance(m.args[0], str) and not m.args[0]):
            return True
        if m.name == "skipif" and (m.args or m.kwargs) and (m.args[0] if m.args else m.kwargs.get("condition")):
            return True
    return False


def apply_filters(marks):
    """The warning filters of a test's marks."""
    for m in marks:
        if m.name == "filterwarnings":
            for text in m.args:
                action, message, category = (text.split(":") + ["", ""])[:3]
                kind = getattr(builtins, category.rpartition(".")[2], Warning) if category else Warning
                with contextlib.suppress(Exception):
                    warnings.filterwarnings(action, re.escape(message), kind)


def in_place(mode):
    """The cup instead of the library."""
    put_cup_in_place(mode == "with-numpy")


def one_file(path, mode, done, out, limit):
    """Run the tests of a file that are not in `done`, writing a line of JSON before and after each."""
    if mode != "real":
        in_place(mode)
    sys.modules["pytest"] = pytest_module()
    if mode == "real" and "hypothesis" not in sys.modules and importlib.util.find_spec("hypothesis") is None:
        sys.meta_path.insert(0, Finder({}, None))
        sys.meta_path[0].find_spec = lambda name, path=None, target=None: (
            importlib.machinery.ModuleSpec(name, sys.meta_path[0], is_package=True) if name.split(".")[0] == "hypothesis" else None)

    def tell(**what):
        out.write(json.dumps(what) + "\n")
        out.flush()

    def stop(*_):
        raise TimedOut(f"took more than {limit} seconds")
    signal.signal(signal.SIGALRM, stop)
    warnings.simplefilter("ignore")
    module, lost = load(path)
    for names, e in lost:
        for name in names:
            if name not in done:
                tell(test=name, outcome="failed", **cause_of(e, path))
    uses_hypothesis = "hypothesis" in path.read_text()
    for name, cls, function, marks in collect(module):
        try:
            all_runs = list(runs(module, name, cls, function, marks))
        except Exception as e:
            if name not in done:
                tell(test=name, outcome="error", **cause_of(e, path))
            continue
        for run_name, run, run_marks in all_runs:
            if run_name in done:
                continue
            by_example = uses_hypothesis and "given(" in inspect.getsource(function).split("def ")[0]
            if by_example or skipped_by(run_marks):
                tell(test=run_name, outcome="skipped")
                continue
            tell(start=run_name)
            outcome = {"outcome": "passed"}
            with warnings.catch_warnings():
                warnings.simplefilter("default")
                apply_filters(run_marks)
                signal.setitimer(signal.ITIMER_REAL, limit)
                try:
                    run()
                except (Skipped, __import__("unittest").SkipTest):
                    outcome = {"outcome": "skipped"}
                except TimedOut as e:
                    outcome = {"outcome": "error", **cause_of(e, path)}
                except BaseException as e:
                    outcome = {"outcome": "failed", **cause_of(e, path)}
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            tell(test=run_name, **outcome)
    tell(finished=True)


def cause_of(e, path):
    """What to remember of a test's exception: its type and text, and the line of the test and of the cup it came from."""
    frames = traceback.extract_tb(e.__traceback__)
    there = [f for f in frames if f.filename == str(path)]
    cup = [f for f in frames if f"/party/{PACKAGE}/" in f.filename and not f.filename.endswith("_testing.py")]
    text = str(e)
    return {"type": type(e).__name__, "text": text[:1500], "line": there[-1].lineno if there else 0, "code": there[-1].line if there else "",
            "cup": f"{os.path.basename(cup[-1].filename)}:{cup[-1].name}" if cup else ""}


# ================================================================ the files one after the other, and what came of them

def run_file(path, mode, limit):
    """Every outcome of a file's tests, from as many processes as it takes."""
    results, done = [], []
    with tempfile.TemporaryDirectory() as folder:
        for attempt in range(200):
            log, seen = pathlib.Path(folder, f"out{attempt}"), pathlib.Path(folder, "done")
            log.touch()
            seen.write_text(json.dumps(done))
            command = [sys.executable, os.path.abspath(sys.argv[0]), "--one", str(path), "--mode", mode, "--done", str(seen), "--log", str(log), "--limit", str(limit)]
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE if attempt == 0 else subprocess.DEVNULL,
                                       cwd=folder, text=True, start_new_session=True)
            why = watch(process, log, limit)
            lines = [json.loads(line) for line in log.read_text().splitlines()]
            new = [line for line in lines if "test" in line]
            results += new
            done += [line["test"] for line in new]
            if lines and "finished" in lines[-1]:
                return results
            at = next((line["start"] for line in reversed(lines) if "start" in line), None)
            if at is None or at in done:
                error = process.stderr.read() if process.stderr else ""
                results.append({"test": "(the file)", "outcome": "error", "type": "could not be loaded", "text": why + error[-1500:], "line": 0, "code": "", "cup": ""})
                return results
            results.append({"test": at, "outcome": "error", "type": "the process died", "text": why, "line": 0, "code": at, "cup": ""})
            done.append(at)
    return results


def watch(process, log, limit):
    """Wait for a process, ending it if it stands still or takes too much memory; what became of it."""
    size, since = 0, time.time()
    while process.poll() is None:
        time.sleep(0.05 if time.time() - since < 2 else 0.5)
        now = log.stat().st_size
        if now != size:
            size, since = now, time.time()
        used = subprocess.run(["ps", "-o", "rss=", "-p", str(process.pid)], capture_output=True, text=True).stdout.strip()
        if used and int(used) > MEMORY:
            process.kill()
            process.wait()
            return f"took more than {MEMORY >> 20} GB of memory"
        if time.time() - since > limit + 40:
            process.kill()
            process.wait()
            return f"stood still for {limit + 40} seconds"
    return signal.Signals(-process.returncode).name if process.returncode < 0 else f"exit {process.returncode} "


def group_of(result):
    """What a failure is counted under: its exception with the particulars taken out."""
    kind, text = result["type"], result["text"].strip()
    first = text.split("\n")[0]
    if found := re.search(r"(np\.[\w.]+?)(?:\(\)|\[\])* is not in the cup", text) or re.search(r"party\.numpy has no `(\w+)`", text):
        return "no np." + re.sub(r"^np\.", "", found.group(1))
    if "a subclass of np." in text or "not an acceptable base type" in text:
        return "np.ndarray cannot be subclassed"
    if "data type" in first and "not understood" in first:
        spec = first.partition("data type ")[2].partition(" not understood")[0]
        for pattern, name in ((r"^[\[{(]|,", "a structured or sub-array dtype"), (r"object|^'O'|\|O", "object"), (r"^'?[<>=|]?[SUaT]\d*'?$|str|bytes|String", "text (S, U, T)"),
                              (r"[mM]8|datetime|timedelta|^'[mM]'", "dates (M8, m8)"), (r"[Vv]oid|^'[|]?V", "void"), (r"longdouble|^'[gG]'|float128|clongdouble", "longdouble"),
                              (r"^'[<>=|]", "a byte order")):
            if re.search(pattern, spec):
                return f"no dtype: {name}"
        return f"no dtype: {re.sub(r'0x[0-9a-f]+', '', spec)[:60]}"
    if kind in ("AssertionError", "Failed"):
        where = result["test"].split("[")[0].split(".")[0]
        if first.startswith("DID NOT") or " not raised" in first:
            return f"no exception or warning where one is due, in {where}"
        return f"{'another message' if first.startswith('Regex') else 'wrong answer'} in {where}"
    text = re.sub(r"0x[0-9a-f]+", "0x", first)
    text = re.sub(r"\([\d, ]*\)", "(..)", text)
    text = re.sub(r"-?\d+(\.\d+)?", "N", text)
    return f"{kind}: {text[:150]}"


def files_of(names):
    for name in names:
        path = HOME / name
        if path.is_dir() and path.name != "tests" and (path / "tests").is_dir():
            path = path / "tests"
        yield from sorted(path.glob("test_*.py")) if path.is_dir() else [path]


def main():
    parser = argparse.ArgumentParser(description="Run NumPy's own tests against party.numpy.")
    parser.add_argument("files", nargs="*", default=USUAL)
    parser.add_argument("--with-numpy", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--causes", type=int, default=40)
    parser.add_argument("--save")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=JOBS)
    for name in ("--one", "--mode", "--done", "--log"):
        parser.add_argument(name, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.one:
        with open(options.log, "a") as out:
            one_file(pathlib.Path(options.one), options.mode, set(json.loads(pathlib.Path(options.done).read_text())), out, options.limit)
        return

    mode = "real" if options.real else "with-numpy" if options.with_numpy else "alone"
    kinds, everything, sums = ("passed", "failed", "error", "skipped"), [], dict.fromkeys(("passed", "failed", "error", "skipped"), 0)
    print(f"{'file':44}{'passed':>8}{'failed':>8}{'errors':>8}{'skipped':>8}   share of those run")
    paths = list(files_of(options.files))
    if options.jobs > 1:                        # the longest first, so that the last ones do not hold everything up
        paths.sort(key=lambda p: -p.stat().st_size)
    pool = concurrent.futures.ThreadPoolExecutor(options.jobs)
    for path, results in zip(paths, pool.map(lambda p: run_file(p, mode, options.limit), paths)):
        name = str(path.relative_to(HOME))
        everything += [{"file": name, **r} for r in results]
        counts = {k: sum(r["outcome"] == k for r in results) for k in kinds}
        for k in kinds:
            sums[k] += counts[k]
        print(row(name, counts), flush=True)
    print(row("all", sums))
    if options.save:
        pathlib.Path(options.save).write_text(json.dumps(everything))

    groups = {}
    for r in everything:
        if r["outcome"] in ("failed", "error"):
            groups.setdefault(group_of(r), []).append(r)
    print(f"\n{sum(map(len, groups.values()))} tests do not pass, for {len(groups)} causes. The most common:")
    for k, (cause, tests) in enumerate(sorted(groups.items(), key=lambda g: -len(g[1]))[:options.causes], 1):
        first = min(tests, key=lambda r: len(r["code"]) or 999)
        print(f"{k:3}. {len(tests):5}  {cause}\n             {first['file']}:{first['line']} {first['test']}: {first['code'][:120]}")


def row(name, counts):
    ran = counts["passed"] + counts["failed"] + counts["error"]
    return f"{name:44}{counts['passed']:8}{counts['failed']:8}{counts['error']:8}{counts['skipped']:8}   {counts['passed'] / ran if ran else 0:6.1%}"


if __name__ == "__main__":
    main()
