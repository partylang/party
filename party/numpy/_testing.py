"""party.numpy.testing: the assertions NumPy's users and NumPy's own tests write, with NumPy's messages."""
import contextlib as _contextlib
import difflib as _difflib
import gc as _gc
import operator as _operator
import os as _os
import pathlib as _pathlib
import platform as _platform
import pprint as _pprint
import re as _re
import shutil as _shutil
import sys as _sys
import sysconfig as _sysconfig
import tempfile as _tempfile
import threading as _threading
import time as _time
import traceback as _traceback
import warnings as _warnings
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor
from functools import partial as _partial, wraps as _wraps
from unittest import TestCase
from unittest.case import SkipTest

if _os.environ.get("PARTY_NUMPY_LIB_ON") == "numpy":
    import numpy as np            # for checking the logic of this file against NumPy itself
else:
    import party.numpy as np      # what it runs on in the cup

__all__ = [
    "assert_equal", "assert_almost_equal", "assert_approx_equal", "assert_array_equal", "assert_array_less",
    "assert_string_equal", "assert_array_almost_equal", "assert_raises", "build_err_msg", "decorate_methods",
    "jiffies", "memusage", "print_assert_equal", "rundocs", "runstring", "verbose", "measure", "assert_",
    "assert_array_almost_equal_nulp", "assert_raises_regex", "assert_array_max_ulp", "assert_warns",
    "assert_no_warnings", "assert_allclose", "IgnoreException", "clear_and_catch_warnings", "SkipTest",
    "KnownFailureException", "temppath", "tempdir", "IS_PYPY", "HAS_REFCOUNT", "IS_WASM", "suppress_warnings",
    "assert_array_compare", "assert_no_gc_cycles", "break_cycles", "HAS_LAPACK64", "IS_PYSTON", "IS_MUSL",
    "check_support_sve", "NOGIL_BUILD", "IS_EDITABLE", "IS_INSTALLED", "NUMPY_ROOT", "run_threaded", "IS_64BIT",
    "BLAS_SUPPORTS_FPE", "TestCase",
]

# ---------------------------------------------------------------- what is being tested, and where

verbose = 0
NUMPY_ROOT = _pathlib.Path(np.__file__).parent
IS_INSTALLED = IS_EDITABLE = False          # the cup comes with Party; it is not an installed package of its own
IS_WASM = _platform.machine() in ("wasm32", "wasm64")
IS_PYPY = _sys.implementation.name == "pypy"
IS_PYSTON = hasattr(_sys, "pyston_version_info")
IS_MUSL = "musl" in (_sysconfig.get_config_var("HOST_GNU_TYPE") or "")
IS_64BIT = _sys.maxsize > 2 ** 32
HAS_REFCOUNT = hasattr(_sys, "getrefcount") and not IS_PYSTON
HAS_LAPACK64 = False                        # there is no LAPACK under the cup
BLAS_SUPPORTS_FPE = False                   # nor a BLAS that reports floating-point errors
LONG_DOUBLE_IS_IBM_DOUBLE_DOUBLE = False    # nor long doubles
NOGIL_BUILD = bool(_sysconfig.get_config_var("Py_GIL_DISABLED"))


class KnownFailureException(Exception):
    """Raised by a test that is known to fail."""


class IgnoreException(Exception):
    """Raised to leave a block whose exceptions are to be ignored."""


KnownFailureTest = KnownFailureException


def check_support_sve():
    """Whether the processor has Arm's scalable vectors. The cup does not use them, so it does not look: False."""
    return False


def memusage():
    """The process's memory in bytes, where the system says: Linux only, as in NumPy."""
    if not _sys.platform.startswith("linux"):
        raise NotImplementedError
    with open(f"/proc/{_os.getpid()}/stat") as f:
        return int(f.readline().split(" ")[22])


_loaded_at = _time.time()


def jiffies():
    """Hundredths of a second since this module was first asked."""
    return int(100 * (_time.time() - _loaded_at))


# ---------------------------------------------------------------- messages

def assert_(val, msg=""):
    """Like the assert statement, but not removed by -O. `msg` may be a function that makes the message."""
    __tracebackhide__ = True
    if not val:
        raise AssertionError(msg() if callable(msg) else msg)


def build_err_msg(arrays, err_msg, header="Items are not equal:", verbose=True, names=("ACTUAL", "DESIRED"), precision=8):
    """The text of a failed comparison: the header, the caller's message, and the first lines of each value."""
    lines = ["\n" + header]
    err_msg = str(err_msg)
    if err_msg:
        if "\n" not in err_msg and len(err_msg) < 79 - len(header):
            lines[0] += " " + err_msg
        else:
            lines.append(err_msg)
    if verbose:
        for name, value in zip(names, arrays):
            show = _partial(np.array_repr, precision=precision) if isinstance(value, np.ndarray) else repr
            try:
                text = show(value)
            except Exception as e:
                text = f"[repr failed for <{type(value).__name__}>: {e}]"
            if text.count("\n") > 3:
                text = "\n".join(text.splitlines()[:3]) + "..."
            lines.append(f" {name}: {text}")
    return "\n".join(lines)


def _quiet():
    """No floating-point warnings inside the block."""
    errstate = vars(np).get("errstate")
    return errstate(all="ignore") if errstate else _contextlib.nullcontext()


# ---------------------------------------------------------------- comparing single values

def _is_complex(x):
    try:
        return np.iscomplexobj(x)
    except (TypeError, ValueError, AttributeError):         # not a number at all
        return False


def _parts(x):
    """The real and imaginary parts of any number or array."""
    return (np.real(x), np.imag(x)) if _is_complex(x) else (x, 0)


def assert_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    """Two things are equal: numbers (nan equals nan), arrays, or containers of them, gone through item by item."""
    __tracebackhide__ = True
    if isinstance(desired, dict):
        if not isinstance(actual, dict):
            raise AssertionError(repr(type(actual)))
        assert_equal(len(actual), len(desired), err_msg, verbose)
        for k, v in desired.items():
            if k not in actual:
                raise AssertionError(repr(k))
            assert_equal(actual[k], v, f"key={k!r}\n{err_msg}", verbose)
        return
    if isinstance(desired, (list, tuple)) and isinstance(actual, (list, tuple)):
        assert_equal(len(actual), len(desired), err_msg, verbose)
        for k, (a, d) in enumerate(zip(actual, desired)):
            assert_equal(a, d, f"item={k!r}\n{err_msg}", verbose)
        return
    if _is_array(actual) or _is_array(desired):
        return assert_array_equal(actual, desired, err_msg, verbose, strict=strict)

    msg = build_err_msg([actual, desired], err_msg, verbose=verbose)
    if _is_complex(actual) or _is_complex(desired):
        try:
            for a, d in zip(_parts(actual), _parts(desired)):
                assert_equal(a, d)
        except AssertionError:
            raise AssertionError(msg)
    if np.isscalar(desired) != np.isscalar(actual):
        raise AssertionError(msg)
    try:
        if np.isnan(desired) and np.isnan(actual):
            return
        if desired == 0 and actual == 0 and np.signbit(desired) != np.signbit(actual):
            raise AssertionError(msg)
    except (TypeError, ValueError, NotImplementedError):
        pass                                # no nan and no signed zero among things that are not numbers
    if not desired == actual:
        raise AssertionError(msg)


def print_assert_equal(test_string, actual, desired):
    """Two things are equal; if not, both are printed under `test_string`."""
    __tracebackhide__ = True
    if not actual == desired:
        raise AssertionError(f"{test_string} failed\nACTUAL: \n{_pprint.pformat(actual)}\nDESIRED: \n{_pprint.pformat(desired)}\n")


def _same_special(actual, desired):
    """True or False when one of two numbers is nan or infinite, None when both are finite (or not numbers)."""
    try:
        if np.isfinite(desired) and np.isfinite(actual):
            return None
        if np.isnan(desired) or np.isnan(actual):
            return bool(np.isnan(desired) and np.isnan(actual))
        return bool(desired == actual)
    except (TypeError, NotImplementedError):
        return None


def assert_almost_equal(actual, desired, decimal=7, err_msg="", verbose=True):
    """abs(desired - actual) < 1.5 * 10**-decimal, for numbers and arrays."""
    __tracebackhide__ = True

    def fail():
        header = f"Arrays are not almost equal to {decimal} decimals"
        raise AssertionError(build_err_msg([actual, desired], err_msg, verbose=verbose, header=header))

    if _is_complex(actual) or _is_complex(desired):
        try:
            for a, d in zip(_parts(actual), _parts(desired)):
                assert_almost_equal(a, d, decimal=decimal)
        except AssertionError:
            fail()
    if any(_is_array(x) or isinstance(x, (tuple, list)) for x in (actual, desired)):
        return assert_array_almost_equal(actual, desired, decimal, err_msg)
    special = _same_special(actual, desired)
    if special is False or special is None and abs(desired - actual) >= 1.5 * 10.0 ** -decimal:
        fail()


def assert_approx_equal(actual, desired, significant=7, err_msg="", verbose=True):
    """Two numbers agree to `significant` digits."""
    __tracebackhide__ = True
    actual, desired = float(actual), float(desired)
    if desired == actual:
        return
    with _quiet():
        scale = np.power(10, np.floor(np.log10(0.5 * (np.abs(desired) + np.abs(actual)))))
        apart = np.abs(desired / scale - actual / scale) if scale else 0.0
    special = _same_special(actual, desired)
    if special is False or special is None and apart >= np.power(10.0, -(significant - 1)):
        header = f"Items are not equal to {significant} significant digits:"
        raise AssertionError(build_err_msg([actual, desired], err_msg, header=header, verbose=verbose))


# ---------------------------------------------------------------- comparing arrays

def _is_masked(x):
    return hasattr(type(x), "_baseclass")


def _is_array(x):
    return isinstance(x, np.ndarray) or _is_masked(x)


def _mismatch(x, y, ok, flagged, shown, names):
    """The lines that say how many elements of x and y mismatch, where the first are, and by how much."""
    wrong = np.logical_not(ok)
    count = int(np.count_nonzero(wrong))
    total = flagged.size if flagged.ndim else wrong.size
    lines = [f"Mismatched elements: {count} / {total} ({100 * count / total:.3g}%)"]
    if wrong.ndim:
        places = np.argwhere(~flagged)[wrong] if flagged.ndim else np.argwhere(wrong)
        lines.append("Mismatch at index:" if len(places) == 1 else "Mismatch at indices:" if len(places) <= 5
                     else "First 5 mismatches are at indices:")
        for at in places[:5].tolist():
            pair = (f"{v if v.ndim == 0 else v[tuple(at)]} ({name})" for v, name in zip(shown, names))
            lines.append(f" {at}: " + ", ".join(pair))
    with _quiet(), _contextlib.suppress(TypeError):     # things that cannot be subtracted get no differences
        error = np.atleast_1d(abs(x - y))
        if x.dtype.kind == "u":
            error = np.minimum(error, abs(y - x))
        wrong = np.broadcast_to(wrong, error.shape)
        y = np.broadcast_to(y, error.shape)
        lines.append("Max absolute difference among violations: " + np.array2string(np.max(error[wrong])))
        divisible = np.logical_and(wrong, y != 0)
        worst = np.max(error[divisible] / abs(y[divisible])) if np.any(divisible) else np.array(np.inf)
        lines.append("Max relative difference among violations: " + np.array2string(worst))
    return "\n".join(lines)


def assert_array_compare(comparison, x, y, err_msg="", verbose=True, header="", precision=6, equal_nan=True,
                         equal_inf=True, *, strict=False, names=("ACTUAL", "DESIRED")):
    """comparison(x, y) is true everywhere, leaving out the places where both have a nan or the same infinity."""
    __tracebackhide__ = True
    shown = x, y = [v if _is_masked(v) else np.asanyarray(v) for v in (x, y)]
    hidden = np.bool(False)                 # what either masked array hides counts as equal
    for v in shown:
        if _is_masked(v):
            hidden = hidden | v._mask
    x, y = [v._data if _is_masked(v) else v for v in shown]

    def fail(why, x=shown[0], y=shown[1]):
        raise AssertionError(build_err_msg([x, y], f"{err_msg}\n{why}", verbose=verbose, header=header, names=names,
                                           precision=precision))

    def both(test, what):
        """Where x and y both pass a test, after checking that they pass it in the same places."""
        x_is, y_is = test(x), test(y)
        if not np.all((x_is == y_is) | hidden):
            fail(f"{what} location mismatch:")
        return np.bool(x_is) if x_is.ndim == 0 else np.bool(y_is) if y_is.ndim == 0 else y_is

    try:
        if x.shape != y.shape and (strict or x.shape and y.shape):
            fail(f"(shapes {x.shape}, {y.shape} mismatch)")
        if strict and x.dtype != y.dtype:
            fail(f"(dtypes {x.dtype}, {y.dtype} mismatch)")
        flagged = np.bool(False)
        kinds = x.dtype.kind + y.dtype.kind
        if not set(kinds) - set("biufc"):
            if equal_nan:
                flagged = both(np.isnan, "nan")
            if equal_inf:
                infinite = both(lambda v: np.logical_and(np.isinf(v), np.invert(flagged)), "inf")
                if infinite.any():
                    xi, yi = (x[infinite], y[infinite]) if x.ndim and y.ndim else (x, y)
                    if not np.all((xi == yi) | (hidden[infinite] if hidden.ndim else hidden)):
                        fail("inf values mismatch:", xi, yi)
                flagged = flagged | infinite
        elif kinds in ("mm", "MM") and equal_nan:
            flagged = both(np.isnat, "NaT")
        if flagged.ndim > 0:
            x, y = x[~flagged], y[~flagged]
            if hidden.ndim:
                hidden = hidden[~flagged]
            if x.size == 0:
                return
        elif flagged:
            return
        ok = comparison(x, y)
        ok = (np.bool(ok) if isinstance(ok, bool) else ok) | hidden
        if not ok.ravel().all():
            fail(_mismatch(x, y, ok, flagged, shown, names))
    except ValueError:
        header = f"error during assertion:\n\n{_traceback.format_exc()}\n\n{header}"
        raise ValueError(build_err_msg([x, y], err_msg, verbose=verbose, header=header, names=names, precision=precision))


def assert_array_equal(actual, desired, err_msg="", verbose=True, *, strict=False):
    """Two arrays have the same shape and the same elements; nan equals nan. A number is compared with every element."""
    __tracebackhide__ = True
    assert_array_compare(_operator.eq, actual, desired, err_msg=err_msg, verbose=verbose, header="Arrays are not equal",
                         strict=strict)


def assert_array_almost_equal(actual, desired, decimal=6, err_msg="", verbose=True):
    """abs(desired - actual) < 1.5 * 10**-decimal everywhere."""
    __tracebackhide__ = True

    def close(x, y):
        return abs(x - y.astype(np.result_type(y, 1.0))) < 1.5 * 10.0 ** -decimal

    assert_array_compare(close, actual, desired, err_msg=err_msg, verbose=verbose,
                         header=f"Arrays are not almost equal to {decimal} decimals", precision=decimal)


def assert_array_less(x, y, err_msg="", verbose=True, *, strict=False):
    """x < y everywhere."""
    __tracebackhide__ = True
    assert_array_compare(_operator.lt, x, y, err_msg=err_msg, verbose=verbose, equal_inf=False, strict=strict,
                         header="Arrays are not strictly ordered `x < y`", names=("x", "y"))


def assert_allclose(actual, desired, rtol=1e-07, atol=0, equal_nan=True, err_msg="", verbose=True, *, strict=False):
    """abs(actual - desired) <= atol + rtol * abs(desired) everywhere."""
    __tracebackhide__ = True
    assert_array_compare(lambda x, y: np.isclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan), actual, desired,
                         err_msg=str(err_msg), verbose=verbose, header=f"Not equal to tolerance rtol={rtol:g}, atol={atol:g}",
                         equal_nan=equal_nan, strict=strict)


# ---------------------------------------------------------------- comparing by the numbers that can be stored

def assert_array_almost_equal_nulp(x, y, nulp=1):
    """x and y are at most `nulp` times the gap to the next number apart."""
    __tracebackhide__ = True
    ax, ay = np.abs(x), np.abs(y)
    most_apart = nulp * np.spacing(np.where(ax > ay, ax, ay))
    if not np.all(np.abs(x - y) <= most_apart):
        most = "" if _is_complex(x) or _is_complex(y) else f" (max is {np.max(nulp_diff(x, y)):g})"
        raise AssertionError(f"Arrays are not equal to {nulp} ULP{most}")


def assert_array_max_ulp(a, b, maxulp=1, dtype=None):
    """At most `maxulp` numbers of their type lie between a and b; gives how many do."""
    __tracebackhide__ = True
    apart = nulp_diff(a, b, dtype)
    if not np.all(apart <= maxulp):
        raise AssertionError(f"Arrays are not almost equal up to {maxulp:g} ULP (max difference is {np.max(apart):g} ULP)")
    return apart


def nulp_diff(x, y, dtype=None):
    """How many numbers of their common floating type lie between x and y, element by element."""
    x, y = np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype)
    for a in (x, y):
        if a.dtype.kind == "b":
            raise TypeError("can't get common type for non-numeric array")
    if _is_complex(x) or _is_complex(y):
        raise NotImplementedError("_nulp not implemented for complex array")
    common = np.result_type(*(a.dtype if a.dtype.kind == "f" else np.float64 for a in (x, y)))
    if x.shape != y.shape:
        raise ValueError(f"Arrays do not have the same shape: {(1, *x.shape)} - {(1, *y.shape)}")
    places = []
    for a in (x, y):
        a = a.astype(common)
        places.append(integer_repr(np.where(np.isnan(a), common.type(np.nan), a)[None]))    # all nans count as the same one
    return np.abs(np.asarray(places[0] - places[1], dtype=common))


def integer_repr(x):
    """Floating-point numbers as whole numbers that are one apart where the numbers are neighbours."""
    bits = {2: np.int16, 4: np.int32, 8: np.int64}.get(x.dtype.itemsize) if x.dtype.kind == "f" else None
    if bits is None:
        raise ValueError(f"Unsupported dtype {x.dtype}")
    stored = x.view(bits)
    return np.where(stored < 0, np.iinfo(bits).min - stored, stored)


# ---------------------------------------------------------------- text, code and exceptions

def assert_string_equal(actual, desired):
    """Two strings are equal; if not, the lines that differ are shown."""
    __tracebackhide__ = True
    for s in (actual, desired):
        if not isinstance(s, str):
            raise AssertionError(repr(type(s)))
    if actual == desired:
        return
    changed = [line for line in _difflib.Differ().compare(actual.splitlines(True), desired.splitlines(True)) if line[:2] != "  "]
    shown = []
    while changed:              # a "- " line, perhaps "? " marks, its "+ " line, perhaps "? " marks
        group = [changed.pop(0)]
        if not group[0].startswith("- "):
            raise AssertionError(repr(group[0]))
        if changed and changed[0].startswith("? "):
            group.append(changed.pop(0))
        if not changed:
            raise IndexError("pop from empty list")         # what NumPy's reading of a removed last line raises
        if not changed[0].startswith("+ "):
            raise AssertionError(repr(changed[0]))
        group.append(changed.pop(0))
        if changed and changed[0].startswith("? "):
            group.append(changed.pop(0))
        shown += group
    raise AssertionError("Differences in strings:\n" + "".join(shown).rstrip())


def runstring(astr, dict):
    """Run Python source with these names."""
    exec(astr, dict)


def rundocs(filename=None, raise_on_error=True):
    """Run the examples in the docstrings of a file, the caller's own by default."""
    import doctest
    import importlib.util
    if filename is None:
        filename = _sys._getframe(1).f_globals["__file__"]
    spec = importlib.util.spec_from_file_location(_pathlib.Path(filename).stem, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runner, said = doctest.DocTestRunner(verbose=False), []
    for test in doctest.DocTestFinder().find(module):
        runner.run(test, out=said.append if raise_on_error else None)
    if runner.failures and raise_on_error:
        raise AssertionError("Some doctests failed:\n" + "\n".join(said))


def measure(code_str, times=1, label=None):
    """The seconds it takes to run Python source `times` times with the caller's names, to a hundredth."""
    frame = _sys._getframe(1)
    code = compile(code_str, f"Test name: {label} ", "exec")
    start = jiffies()
    for _ in range(times):
        exec(code, frame.f_globals, frame.f_locals)
    return 0.01 * (jiffies() - start)


def assert_raises(*args, **kwargs):
    """unittest's assertRaises: assert_raises(exception, function, *args), or a context manager."""
    __tracebackhide__ = True
    return TestCase().assertRaises(*args, **kwargs)


def assert_raises_regex(exception_class, expected_regexp, *args, **kwargs):
    """The same, and the exception's message matches."""
    __tracebackhide__ = True
    return TestCase().assertRaisesRegex(exception_class, expected_regexp, *args, **kwargs)


def decorate_methods(cls, decorator, testmatch=None):
    """Put a decorator on every public method of a class whose name matches: by default, has "test" at a word's start."""
    matches = _re.compile(testmatch or rf"(?:^|[\b_\.{_os.sep}-])[Tt]est").search
    for value in list(vars(cls).values()):
        name = getattr(value, "compat_func_name", getattr(value, "__name__", "_"))
        if callable(value) and not isinstance(value, type) and matches(name) and not name.startswith("_"):
            setattr(cls, name, decorator(value))


# ---------------------------------------------------------------- warnings

_DEPRECATED = ("NumPy warning suppression and assertion utilities are deprecated. Use warnings.catch_warnings, "
               "warnings.filterwarnings, pytest.warns, or pytest.filterwarnings instead. (Deprecated NumPy 2.4)")


def _while_calling(name):
    return f" when calling {name}" if name is not None else ""


@_contextlib.contextmanager
def _warns(warning_class, name=None):
    __tracebackhide__ = True
    with suppress_warnings(_warn=False) as sup:
        seen = sup.record(warning_class)
        yield
        if not seen:
            raise AssertionError("No warning raised" + _while_calling(name))


def assert_warns(warning_class, *args, **kwargs):
    """The function gives a warning of this class; without a function, a context manager."""
    _warnings.warn(_DEPRECATED, DeprecationWarning, stacklevel=2)
    if not args and not kwargs:
        return _warns(warning_class)
    if not args:
        if "match" in kwargs:
            raise RuntimeError("assert_warns does not use 'match' kwarg, use pytest.warns instead")
        raise RuntimeError("assert_warns(...) needs at least one arg")
    func, *args = args
    with _warns(warning_class, func.__name__):
        return func(*args, **kwargs)


@_contextlib.contextmanager
def _no_warnings(name=None):
    __tracebackhide__ = True
    with _warnings.catch_warnings(record=True) as seen:
        _warnings.simplefilter("always")
        yield
        if seen:
            raise AssertionError(f"Got warnings{_while_calling(name)}: {seen}")


def assert_no_warnings(*args, **kwargs):
    """The function gives no warning; without a function, a context manager."""
    if not args:
        return _no_warnings()
    func, *args = args
    with _no_warnings(func.__name__):
        return func(*args, **kwargs)


class clear_and_catch_warnings(_warnings.catch_warnings):
    """catch_warnings that also forgets, and afterwards restores, which warnings some modules have already given."""
    class_modules = ()

    def __init__(self, record=False, modules=()):
        self.modules = set(modules).union(self.class_modules)
        self._saved = {}
        super().__init__(record=record)

    def __enter__(self):
        for module in self.modules:
            if hasattr(module, "__warningregistry__"):
                self._saved[module] = dict(module.__warningregistry__)
                module.__warningregistry__.clear()
        return super().__enter__()

    def __exit__(self, *exc_info):
        super().__exit__(*exc_info)
        for module in self.modules:
            if hasattr(module, "__warningregistry__"):
                module.__warningregistry__.clear()
                module.__warningregistry__.update(self._saved.get(module, {}))


class suppress_warnings:
    """A block in which chosen warnings are dropped or recorded and the rest are passed on by `forwarding_rule`."""

    _SAME = {"always": None, "once": 2, "module": 3, "location": 4}     # how much of a warning makes it the same one again

    def __init__(self, forwarding_rule="always", _warn=True):
        if _warn:
            _warnings.warn(_DEPRECATED, DeprecationWarning, stacklevel=2)
        if forwarding_rule not in self._SAME:
            raise ValueError("unsupported forwarding rule.")
        self._rule = self._SAME[forwarding_rule]
        self._entered = False
        self._suppressions = []             # (class, message pattern, module, list to record in or None)

    def _let_through(self, category, message, module):
        """Tell the warnings module to show these always, so that they reach _show."""
        where = {} if module is None else {"module": module.__name__.replace(".", r"\.") + "$"}
        _warnings.filterwarnings("always", category=category, message=message, **where)

    def _add(self, category, message, module, record):
        rule = category, _re.compile(message, _re.I), module, record
        if self._entered:
            self._let_through(category, message, module)
            self._inside.append(rule)
        else:
            self._suppressions.append(rule)
        return record

    def filter(self, category=Warning, message="", module=None):
        """Drop warnings of this class whose text starts with a match of `message`."""
        self._add(category, message, module, None)

    def record(self, category=Warning, message="", module=None):
        """Keep such warnings in the list this gives, and in `log`."""
        return self._add(category, message, module, [])

    def __enter__(self):
        if self._entered:
            raise RuntimeError("cannot enter suppress_warnings twice.")
        self._show_before = _warnings.showwarning
        self._caught = _warnings.catch_warnings()
        self._caught.__enter__()
        self._entered = True
        self._inside, self._passed_on, self.log = [], set(), []
        for category, pattern, module, record in self._suppressions:
            if record is not None:
                record.clear()
            self._let_through(category, pattern.pattern, module)
        _warnings.showwarning = self._show
        return self

    def __exit__(self, *exc_info):
        _warnings.showwarning = self._show_before
        self._caught.__exit__(*exc_info)
        self._entered = False

    def _show(self, message, category, filename, lineno, *args, use_warnmsg=None, **kwargs):
        for kind, pattern, module, record in reversed(self._suppressions + self._inside):
            if issubclass(category, kind) and pattern.match(message.args[0]) and \
                    (module is None or module.__file__.startswith(filename)):
                if record is not None:
                    seen = _warnings.WarningMessage(message, category, filename, lineno, **kwargs)
                    self.log.append(seen)
                    record.append(seen)
                return
        if self._rule is not None:
            same = (message.args, category, filename, lineno)[:self._rule]
            if same in self._passed_on:
                return
            self._passed_on.add(same)
        self._show_before(message, category, filename, lineno, *args, **kwargs)

    def __call__(self, func):
        @_wraps(func)
        def inside(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return inside


# ---------------------------------------------------------------- files, memory and threads

@_contextlib.contextmanager
def tempdir(*args, **kwargs):
    """A temporary directory, removed afterwards. Takes mkdtemp's arguments."""
    path = _tempfile.mkdtemp(*args, **kwargs)
    try:
        yield path
    finally:
        _shutil.rmtree(path)


@_contextlib.contextmanager
def temppath(*args, **kwargs):
    """The path of a temporary file, closed, removed afterwards. Takes mkstemp's arguments."""
    fd, path = _tempfile.mkstemp(*args, **kwargs)
    _os.close(fd)
    try:
        yield path
    finally:
        _os.remove(path)


def break_cycles():
    """Free what only refers to itself."""
    for _ in range(5 if IS_PYPY else 1):
        _gc.collect()


@_contextlib.contextmanager
def _no_gc_cycles(name=None):
    __tracebackhide__ = True
    if not HAS_REFCOUNT:
        yield
        return
    assert_(_gc.isenabled())
    _gc.disable()
    debug = _gc.get_debug()
    try:
        if all(_gc.collect() for _ in range(100)):
            raise RuntimeError("Unable to fully collect garbage - perhaps a __del__ method is creating more reference cycles?")
        _gc.set_debug(_gc.DEBUG_SAVEALL)
        yield
        count = _gc.collect()
        found = _gc.garbage[:]
    finally:
        del _gc.garbage[:]
        _gc.set_debug(debug)
        _gc.enable()
    if count:
        shown = "".join(f"\n  {type(o).__name__} object with id={id(o)}:\n    " + _pprint.pformat(o).replace("\n", "\n    ")
                        for o in found)
        raise AssertionError(f"Reference cycles were found{_while_calling(name)}: {count} objects were collected, "
                             f"of which {len(found)} are shown below:{shown}")


def assert_no_gc_cycles(*args, **kwargs):
    """The function leaves nothing for the garbage collector; without a function, a context manager."""
    if not args:
        return _no_gc_cycles()
    func, *args = args
    with _no_gc_cycles(func.__name__):
        func(*args, **kwargs)


def run_threaded(func, max_workers=8, pass_count=False, pass_barrier=False, outer_iterations=1, prepare_args=None):
    """Run a function in several threads at once, and raise what any of them raises."""
    for _ in range(outer_iterations):
        args = list(prepare_args()) if prepare_args else []
        if pass_barrier:
            args.append(_threading.Barrier(max_workers))
        with _ThreadPoolExecutor(max_workers=max_workers) as pool:
            running = [pool.submit(func, *([i] if pass_count else []), *args) for i in range(max_workers)]
            for one in running:
                one.result()


# ---------------------------------------------------------------- what only NumPy's own tests import

def _assert_valid_refcount(op):
    """Calling op(array, array) many times does not lose references to a small number."""
    if not HAS_REFCOUNT:
        return
    b = np.arange(100 * 100).reshape(100, 100)
    one = 1
    _gc.disable()
    try:
        before = _sys.getrefcount(one)
        for _ in range(15):
            kept = op(b, b)
        assert_(_sys.getrefcount(one) >= before)
        del kept
    finally:
        _gc.enable()


def _gen_alignment_data(dtype=np.float32, type="binary", max_size=24):
    """(out, input, ..., description) for arrays that start at different places in memory, some of them shared."""
    inputs = 1 if type == "unary" else 2
    for o in range(3):
        for s in range(o + 2, max(o + 3, max_size)):
            def fresh():
                return np.arange(s, dtype=dtype)[o:]

            def case(arrays, shifts, size, how):
                places = ", ".join(str(o + k) for k in shifts)
                return (*arrays, f"{type} offset=({places}), size={size}, dtype={dtype!r}, {how}")

            out = np.empty((s,), dtype=dtype)[o:]
            yield case([out] + [fresh() for _ in range(inputs)], [0] * (inputs + 1), s, "out of place")
            for k in range(inputs):
                given = [fresh() for _ in range(inputs)]
                yield case([given[k], *given], [0] * (inputs + 1), s, "in place" + (str(k + 1) if inputs == 2 else ""))
            for source, how in ((lambda: out, "out of place"), (fresh, "aliased")):
                for ahead in range(inputs + 1):             # which of them starts one further along
                    made = [source()] + [fresh() for _ in range(inputs)]
                    shifts = [int(k == ahead) for k in range(inputs + 1)]
                    yield case([a[1:] if k else a[:-1] for a, k in zip(made, shifts)], shifts, s - 1, how)


def _no_tracing(func):
    """Switch tracing off while a test runs."""
    @_wraps(func)
    def wrapper(*args, **kwargs):
        trace = _sys.gettrace()
        _sys.settrace(None)
        try:
            return func(*args, **kwargs)
        finally:
            _sys.settrace(trace)
    return wrapper


def _glibc_older_than(version):
    """Whether the C library is glibc and older than this."""
    try:
        have = _os.confstr("CS_GNU_LIBC_VERSION").rsplit(" ")[1]
    except (AttributeError, ValueError, OSError, IndexError):
        return False
    return have < version


_SIZES = {unit + end: base ** power for end, base in (("", 1000), ("b", 1000), ("ib", 1024))
          for power, unit in enumerate(("", "k", "m", "g", "t")) if unit or end != "ib"}


def _parse_size(size_str):
    """A number of bytes from text such as "16GB"."""
    m = _re.match(rf"^\s*(\d+|\d+\.\d+)\s*({'|'.join(_SIZES)})\s*$", size_str, _re.I)
    if not m:
        raise ValueError(f"value {size_str!r} not a valid size")
    return int(float(m.group(1)) * _SIZES[m.group(2).lower()])


def check_free_memory(free_bytes):
    """None when this much memory is free, otherwise a message that says why a test cannot run."""
    said = _os.environ.get("NPY_AVAILABLE_MEM")
    if said is None:
        return ("Could not determine available memory; set NPY_AVAILABLE_MEM environment variable "
                "(e.g. NPY_AVAILABLE_MEM=16GB) to run the test.")
    try:
        free = _parse_size(said)
    except ValueError as e:
        raise ValueError(f"Invalid environment variable NPY_AVAILABLE_MEM: {e}")
    if free < free_bytes:
        return f"{free_bytes / 1e9} GB memory required, but environment variable NPY_AVAILABLE_MEM={said} set"


def requires_memory(free_bytes):
    """Skip a test unless this much memory is free."""
    def decorator(func):
        @_wraps(func)
        def wrapper(*args, **kwargs):
            message = check_free_memory(free_bytes)
            if message is not None:
                raise SkipTest(message)
            return func(*args, **kwargs)
        return wrapper
    return decorator


def requires_deep_recursion(func):
    """Skip a test where Python cannot recurse deeply."""
    @_wraps(func)
    def wrapper(*args, **kwargs):
        if IS_PYSTON or IS_WASM or not IS_64BIT:
            raise SkipTest("this Python has limited stack size")
        return func(*args, **kwargs)
    return wrapper
