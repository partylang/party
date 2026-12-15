"""Python runs a module called sitecustomize when it starts. A boosted program
(python -m party.boost) puts this folder first on PYTHONPATH, so that every
Python process the program starts is boosted too: see party/boost.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _the_one_this_hides():
    """A sitecustomize of the user's own, further along sys.path, still runs."""
    for entry in sys.path:
        folder = os.path.abspath(entry or ".")
        candidate = os.path.join(folder, "sitecustomize.py")
        if folder != HERE and os.path.isfile(candidate):
            import importlib.util
            spec = importlib.util.spec_from_file_location("sitecustomize", candidate)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


if os.environ.get("PARTY_BOOST"):
    try:
        from party import boost
        boost.from_environment()
    except Exception:       # no Party on the path of this process: it runs as plain Python
        pass
_the_one_this_hides()
