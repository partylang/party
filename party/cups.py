"""Programs that say `import numpy` or `import torch`, on Party's cups of them, unchanged.

    python -m party.cups program.py ...         the program, with every cup in the place of its library

    from party import cups
    cups.stand_in("torch")                      from here on `import torch` is party.torch, for other packages too
    import transformers

What is below a library (torch.nn.functional, numpy.linalg) is found in the cup in the same way, and packages that ask
which version is installed are told the one the cup follows. The library itself need not be there.
"""
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import sys

CUPS = {"numpy": "party.numpy", "torch": "party.torch", "yaml": "party.yaml"}
FOLLOWS = {"numpy": "2.5.5", "torch": "2.15.0", "yaml": "6.0.5"}         # the version whose behaviour each has
CALLED = {"pyyaml": "yaml"}                # packages that are installed by another name than they are imported by


class _Distribution(importlib.metadata.Distribution):
    """What a package sees that asks for the version of the library."""

    def __init__(self, name):
        self._name = name

    def read_text(self, filename):
        return f"Metadata-Version: 2.1\nName: {self._name}\nVersion: {FOLLOWS[CALLED.get(self._name.lower(), self._name)]}\n" if filename == "METADATA" else None

    def locate_file(self, path):
        return path


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Finds the library's modules in the cup."""

    def __init__(self):
        self.names = set()

    def find_spec(self, fullname, path=None, target=None):
        top = fullname.partition(".")[0]
        if top not in self.names:
            return None
        if self._module(fullname) is None:
            raise ModuleNotFoundError(f"No module named {fullname!r} ({CUPS[top]} does not have it)", name=fullname)
        return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def _module(self, fullname):
        top, _, below = fullname.partition(".")
        cup = importlib.import_module(CUPS[top])
        if not below:
            return cup
        name = f"{CUPS[top]}.{below}"
        if name in sys.modules:
            return sys.modules[name]
        try:
            return importlib.import_module(name)
        except ImportError:
            pass
        found = cup                     # a part of the cup that is no module of its own
        for step in below.split("."):
            found = getattr(found, step, None)
            if found is None:
                return None
        return found

    def create_module(self, spec):
        return self._module(spec.name)

    def exec_module(self, module):
        pass

    def find_distributions(self, context=importlib.metadata.DistributionFinder.Context()):
        if context.name and CALLED.get(context.name.lower(), context.name) in self.names:
            yield _Distribution(context.name)


_finder = _Finder()


def stand_in(*names):
    """Puts the cups of these libraries (all of them if none is named) in their place, for this program."""
    for name in names or CUPS:
        if name not in CUPS:
            raise ValueError(f"there is no cup of {name}: {', '.join(CUPS)}")
        loaded = sys.modules.get(name)
        cup = importlib.import_module(CUPS[name])
        if loaded is not None and loaded is not cup:
            raise RuntimeError(f"{name} is loaded already: call stand_in before anything imports it")
        _finder.names.add(name)
        sys.modules[name] = cup
    if _finder not in sys.meta_path:
        sys.meta_path.insert(0, _finder)


def main():
    import runpy
    if len(sys.argv) < 2:
        sys.exit(__doc__.split("\n\n")[1].strip())
    del sys.argv[0]
    stand_in()
    sys.path.insert(0, __import__("os").path.dirname(sys.argv[0]) or ".")
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
