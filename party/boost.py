"""Party for the modules a program imports, while the program runs on CPython.

    python -m party.boost manage.py runserver
    python -m party.boost --root ~/project ~/project/tools/report.py --year 2026

The program runs on the Python that ran this, as `python manage.py runserver`
would. Each time it imports a module of its own project, Party looks at the
module's source (auto.py) and compiles the functions that only compute and
that loop or recurse. Each of those gets a guard in front (autorun.py): the
compiled version runs when the arguments have the types it was compiled for;
in every other case, and whenever it raises, the Python function runs. So the
program behaves as it would without Party, only faster where Party could help.

A function that works on NumPy arrays is compiled when it is first called,
for the kind of arrays it is called with (arrays.py), and a method when it is
first called on an object, for what the object holds (methods.py).

The project is the folder of the program, or --root. Modules outside it (the
standard library, site-packages, a virtual environment) are left alone, and
so is a module Party can do nothing for. Every Python process the program
starts is boosted too: a server's reloader, its workers, a multiprocessing
pool. That works through the environment (PARTY_BOOST, and boostsite/ first
on PYTHONPATH, whose sitecustomize.py Python runs at startup), so nothing in
the program has to know.

Each module that got something compiled is reported on stderr in one line
that starts with "[party]". A compiled library is kept next to a copy of the
part that was compiled, under the user's cache folder, and used again as long
as the module and Party have not changed.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(HERE, "boostsite")
LEFT_ALONE = tuple(os.sep + name + os.sep for name in ("site-packages", ".venv", "venv", "node_modules", "migrations", "__pycache__"))
_installed = None


def cache_folder(path):
    """Where the part of a module that Party compiles is written: the same place every run."""
    import hashlib
    base = os.environ.get("PARTY_BOOST_CACHE") or (
        os.path.join(os.path.expanduser("~"), "Library", "Caches", "party", "boost") if sys.platform == "darwin"
        else os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "party", "boost"))
    folder = os.path.join(base, hashlib.sha256(path.encode()).hexdigest()[:16])
    os.makedirs(folder, exist_ok=True)
    return folder


def boost(module, root):
    """Puts compiled versions in front of the functions of `module` that Party can compile.
    Returns their names."""
    import time
    import types
    path = getattr(module, "__file__", None)
    if not path or not path.endswith(".py"):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            source = f.read()
    except (OSError, UnicodeDecodeError):
        return []
    shown = os.path.relpath(path, root)
    try:        # functions that could work on NumPy arrays are compiled when they are first called (arrays.py)
        from . import arrays
        later = arrays.install(module, source, path, shown, cache_folder(path))
    except Exception:
        later = []
    try:        # ... and so are the methods of its classes that loop (methods.py)
        from . import methods
        later = later + methods.install(module, source, path, shown, cache_folder(path))
    except Exception:
        pass
    try:
        from . import accel, auto, autorun
        plan = auto.plan(source)
    except Exception:       # a Python too old for Party, or a file it cannot read: the module is as Python made it
        return later
    if plan is None:
        return later
    derived, busy, _reasons = plan
    busy = [name for name in busy if name not in later]
    if not busy:
        return later
    began = time.perf_counter()
    try:
        copy = os.path.join(cache_folder(path), os.path.basename(path))
        try:
            with open(copy, encoding="utf-8") as f:
                same = f.read() == derived
        except OSError:
            same = False
        if not same:
            with open(copy, "w", encoding="utf-8") as f:
                f.write(derived)
        library = accel.load(copy)
        specs = library._manifest["functions"]
    except Exception as e:
        why = str(e).splitlines()[0][:160] if str(e) else type(e).__name__
        print(f"[party] {shown}: left to CPython ({why})", file=sys.stderr, flush=True)
        return later
    done = []
    for name in sorted(busy):
        plain = module.__dict__.get(name)
        if name in specs and isinstance(plain, types.FunctionType) and plain.__module__ == module.__name__:
            setattr(module, name, autorun.guard(plain, getattr(library, name), specs[name]["types"]))
            done.append(name)
    if done:
        print(f"[party] {shown}: compiled {', '.join(done)} ({time.perf_counter() - began:.2f} s)", file=sys.stderr, flush=True)
    return later + done


def install(root):
    """From now on, modules imported from under `root` are boosted. Safe to call more than once."""
    global _installed
    import importlib.abc
    import importlib.machinery
    root = os.path.realpath(root)
    if _installed == root:
        return
    _installed = root

    class Loader(importlib.abc.Loader):
        """The module's own loader, with Party's look at the module once it has run."""

        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            try:
                boost(module, root)
            except Exception:       # never let Party's part break an import
                pass

        def __getattr__(self, name):        # get_source, get_code, is_package, get_filename and the rest
            return getattr(self.inner, name)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            spec = importlib.machinery.PathFinder.find_spec(name, path, target)
            if spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader) or not spec.origin:
                return None
            origin = os.path.realpath(spec.origin)
            if not origin.startswith(root + os.sep) or any(part in origin for part in LEFT_ALONE):
                return None
            spec.loader = Loader(spec.loader)
            return spec

    # just in front of Python's own search of sys.path: built-in and frozen modules keep coming first
    at = next((i for i, f in enumerate(sys.meta_path) if f is importlib.machinery.PathFinder), len(sys.meta_path))
    sys.meta_path.insert(at, Finder())


def from_environment():
    """What boostsite/sitecustomize.py calls at startup in every process of a boosted program."""
    root = os.environ.get("PARTY_BOOST")
    if root and os.path.isdir(root):
        try:
            install(root)
        except Exception:
            pass


def environment(root, old=None):
    """The variables that make a Python process, and the ones it starts, boosted: {"PARTY_BOOST": ..., "PYTHONPATH": ...}."""
    old = os.environ.get("PYTHONPATH", "") if old is None else old
    parts = [SITE, os.path.dirname(HERE)] + [p for p in old.split(os.pathsep) if p and p != SITE]
    return {"PARTY_BOOST": os.path.realpath(root), "PYTHONPATH": os.pathsep.join(parts)}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    root = None
    if args[:1] == ["--root"] and len(args) >= 2:
        root, args = args[1], args[2:]
    if not args or args[0] in ("-h", "--help"):
        print("usage: python -m party.boost [--root PROJECT] program.py [arguments]\n\n"
              "Runs program.py on this Python. Party compiles what it can of the project's own modules\n"
              "as they are imported. PROJECT is the folder of program.py unless --root says otherwise.", file=sys.stderr)
        return 0 if args else 2
    program = os.path.abspath(args[0])
    if not os.path.isfile(program):
        print(f"party.boost: {args[0]}: no such file", file=sys.stderr)
        return 2
    root = os.path.realpath(root or os.path.dirname(program))
    os.environ.update(environment(root))        # for every Python process the program starts
    install(root)
    # From here on, what `python program.py arguments` would have set up: the program is __main__, its folder is
    # first on sys.path, sys.argv starts with the path as it was typed, and __file__ is the full path.
    import types
    with open(program, "rb") as f:
        code = compile(f.read(), program, "exec")
    module = types.ModuleType("__main__")
    module.__file__ = program
    module.__builtins__ = __builtins__
    sys.modules["__main__"] = module
    sys.argv = args
    sys.path[0] = os.path.dirname(program)
    exec(code, module.__dict__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
