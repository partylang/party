"""Checks party/numpy/_testing.py against numpy.testing, name by name.

    path/to/python tests/numpy/testing_.py [name ...]

A case is a function of (np, t): an array module and its testing module. It is run with NumPy and numpy.testing, and
with the cup and its _testing; both must give the same value or raise the same class of exception with the same text.
One line is printed per name, `name: same/total`, then the total. A public name of numpy.testing that _testing does not
have counts as one failure.
"""
import inspect
import os
import re
import sys
import tempfile
import warnings

import numpy
import numpy.testing

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import party.numpy
from party.numpy import _testing

# PARTY_NUMPY_LIB_ON=numpy runs the module on NumPy's arrays: its logic, apart from the cup's arrays
HERE = numpy if os.environ.get("PARTY_NUMPY_LIB_ON") == "numpy" else party.numpy

CASES = {}
STATED = {          # names whose values say what the library is, and so need not be NumPy's
    "HAS_LAPACK64", "BLAS_SUPPORTS_FPE", "IS_INSTALLED", "IS_EDITABLE", "NUMPY_ROOT", "verbose",
}
LEFT_OUT = {"overrides"}        # helpers for testing NumPy's __array_function__ hooks, which the cup does not have


def C(name, *cases):
    CASES.setdefault(name, []).extend(cases)


# every comparison is tried on every pair
PAIRS = [
    lambda np: (1, 1), lambda np: (1, 2), lambda np: (1.5, 1.5), lambda np: (0.0, -0.0), lambda np: (np.nan, np.nan),
    lambda np: (np.nan, 1.0), lambda np: (np.inf, np.inf), lambda np: (np.inf, -np.inf), lambda np: (1, 1.0),
    lambda np: (1.0, 1.00000001), lambda np: (1.0, 1.0001), lambda np: (1e10, 1.00000001e10), lambda np: (0.0, 1e-9),
    lambda np: (1 + 2j, 1 + 2j), lambda np: (1 + 2j, 1 + 3j), lambda np: (1 + 2j, 1.0), lambda np: (complex(1, np.nan), complex(1, np.nan)),
    lambda np: ([1, 2], [1, 2]), lambda np: ([1, 2], [1, 3]), lambda np: ([1, 2], [1, 2, 3]), lambda np: ((1, 2), [1, 2]),
    lambda np: (np.float64(2.5), np.float64(2.5)), lambda np: (np.float32(0.1), 0.1), lambda np: (np.float64(2.5), np.float64(3.5)),
    lambda np: (np.array([1, 2, 3]), np.array([1, 2, 3])), lambda np: (np.array([1, 2, 3]), np.array([1, 5, 3])),
    lambda np: (np.array([1, 2, 3]), np.array([1, 2])), lambda np: (np.array([1, 2, 3]), [1, 2, 3]),
    lambda np: (np.array([1.5, 2.5]), np.array([1.5, 2.25])), lambda np: (np.array([1.0, np.nan]), np.array([1.0, np.nan])),
    lambda np: (np.array([1.0, np.nan]), np.array([np.nan, 1.0])), lambda np: (np.array([np.inf, 1.0]), np.array([np.inf, 1.0])),
    lambda np: (np.array([np.inf, 1.0]), np.array([-np.inf, 1.0])), lambda np: (np.array([np.inf, np.nan, 3.0]), np.array([np.inf, np.nan, 4.0])),
    lambda np: (np.array([np.inf, np.nan]), np.array([np.inf, np.nan])),
    lambda np: (np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[1.0, 2.0], [3.0, 4.5]])),
    lambda np: (np.array([[1.0, 2.0], [3.0, 4.0]]), 1.0), lambda np: (3.0, np.array([3.0, 3.0])), lambda np: (3.0, np.array([3.0, 4.0])),
    lambda np: (np.arange(40), np.arange(40) + 1), lambda np: (np.arange(2000.0), np.arange(2000.0) + 0.5),
    lambda np: (np.arange(24).reshape(2, 3, 4), np.arange(24).reshape(2, 3, 4) * 2),
    lambda np: (np.array([1, 2], dtype=np.float32), np.array([1, 2], dtype=np.float64)),
    lambda np: (np.array([1.0000001, 2], dtype=np.float32), np.array([1, 2], dtype=np.float32)),
    lambda np: (np.array([1, 2], dtype=np.uint8), np.array([3, 1], dtype=np.uint8)), lambda np: (np.array([True, False]), np.array([True, True])),
    lambda np: (np.array([1 + 1j, 2]), np.array([1 + 1j, 2 + 1e-9j])), lambda np: (np.array([1 + 1j, 2]), np.array([1 + 1j, 3])),
    lambda np: (np.array([]), np.array([])), lambda np: (np.array([]), np.array([1.0])), lambda np: (np.array([]), 1.0),
    lambda np: (np.array(1.0), np.array(1.0)), lambda np: (np.array(1.0), np.array([[1.0]])), lambda np: (np.array([1.0, 1e-12]), np.array([1.0, 0.0])),
    lambda np: (np.array([1.0, 2.0]), np.array([1.0 + 2e-16, 2.0 + 4e-16])), lambda np: (np.array([0.1, 0.2]), np.array([0.3, 0.4])),
]
THINGS = [          # what only assert_equal and the text functions take
    lambda np: ("a", "a"), lambda np: ("a", "b"), lambda np: (None, None), lambda np: (None, 1), lambda np: ({"a": 1}, {"a": 1}),
    lambda np: ({"a": 1}, {"a": 2}), lambda np: ({"a": 1}, {"b": 1}), lambda np: (1, {"a": 1}), lambda np: ([1, [2, "x"]], [1, [2, "y"]]),
    lambda np: ({"a": np.array([1, 2])}, {"a": np.array([1, 3])}), lambda np: ((), ()), lambda np: (int, int), lambda np: (int, float),
    lambda np: ([1, np.nan], [1, np.nan]), lambda np: (b"a", b"a"), lambda np: (set([1]), set([1])),
]


def on_pairs(name, pairs, **kwargs):
    for pair in pairs:
        C(name, lambda np, t, pair=pair: getattr(t, name)(*pair(np), **kwargs))


for name in ("assert_equal", "assert_almost_equal", "assert_array_equal", "assert_array_almost_equal", "assert_allclose", "assert_array_less"):
    on_pairs(name, PAIRS)
    on_pairs(name, PAIRS[24:40], err_msg="a message")
    on_pairs(name, PAIRS[24:30], err_msg="a longer message " * 8)
    on_pairs(name, PAIRS[24:30], verbose=False)
for name in ("assert_equal", "assert_array_equal", "assert_allclose", "assert_array_less"):
    on_pairs(name, PAIRS, strict=True)
for name in ("assert_almost_equal", "assert_array_almost_equal"):
    for decimal in (2, 9):
        on_pairs(name, PAIRS, decimal=decimal)
on_pairs("assert_equal", THINGS)
on_pairs("print_assert_equal", [lambda np: ("t", 1, 1), lambda np: ("t", [1, 2], [1, 3]), lambda np: ("long", list(range(40)), {"a": 1})])
for options in ({"rtol": 1e-3}, {"atol": 1e-3}, {"rtol": 0, "atol": 0}, {"equal_nan": False}):
    on_pairs("assert_allclose", PAIRS, **options)
NUMBERS = [pair for i, pair in enumerate(PAIRS) if i < 13]
on_pairs("assert_approx_equal", NUMBERS + [lambda np: (0.12345677777777e-20, 0.1234567e-20), lambda np: (1234567, 1234568), lambda np: (0, 1e-30)])
on_pairs("assert_approx_equal", NUMBERS, significant=3)
on_pairs("assert_approx_equal", NUMBERS, err_msg="told", verbose=False)
on_pairs("assert_array_almost_equal_nulp", PAIRS)
on_pairs("assert_array_almost_equal_nulp", PAIRS, nulp=10)
on_pairs("assert_array_max_ulp", PAIRS)
on_pairs("assert_array_max_ulp", PAIRS, maxulp=10 ** 9)
on_pairs("assert_array_max_ulp", PAIRS, dtype="float32")
C("assert_array_compare", *[lambda np, t, pair=pair: t.assert_array_compare(lambda x, y: x != y, *pair(np), header="Differs")
                            for pair in PAIRS[24:]])
C("assert_array_compare", lambda np, t: t.assert_array_compare(lambda x, y: True, np.arange(3), np.arange(3)),
  lambda np, t: t.assert_array_compare(lambda x, y: False, np.arange(3), np.arange(3), names=("p", "q")),
  lambda np, t: t.assert_array_compare(lambda x, y: x == y, np.arange(3) / 7, np.arange(3) / 3, precision=2, header="h"))
C("assert_", lambda np, t: t.assert_(True), lambda np, t: t.assert_(0, "why"), lambda np, t: t.assert_([], lambda: "made"), lambda np, t: t.assert_(1, "no"))
C("build_err_msg", lambda np, t: t.build_err_msg([1, 2], "m"), lambda np, t: t.build_err_msg([np.arange(3) / 3, "s"], ""),
  lambda np, t: t.build_err_msg([np.arange(200), np.eye(9)], "two\nlines"), lambda np, t: t.build_err_msg([1, 2], "m" * 80),
  lambda np, t: t.build_err_msg([1, 2], "m", verbose=False), lambda np, t: t.build_err_msg([1, 2], 5, header="H", names=("a", "b")),
  lambda np, t: t.build_err_msg([np.arange(3) / 3], "", precision=3), lambda np, t: t.build_err_msg([Unshowable()], "x"))
C("assert_string_equal", *[lambda np, t, a=a, b=b: t.assert_string_equal(a, b) for a, b in (
    ("abc", "abc"), ("abc", "abd"), ("foo\nbar", "foo\nbaz"), ("a\nb\nc\n", "a\nx\nc\n"), ("a", "a\nb"), ("a\nb", "a"),
    ("foo\nbar\n", "foo\nbar \n"), (1, "a"), ("a", 1), ("", "x"), ("x\ny\nz", "p\nq\nr"), ("aaa\nbbb\nccc", "aab\nbbb\ncca"))])


class Unshowable:
    def __repr__(self):
        raise ValueError("no text")


class Seen:
    """A class to decorate, and the names that were."""
    def __init__(self):
        self.names = names = []

        class Some:
            def test_one(self): pass
            def a_test(self): pass
            def contest(self): pass
            def _test(self): pass
            def Test(self): pass
        self.cls = Some
        self.note = lambda f: names.append(f.__name__) or f


def decorated(np, t, *more):
    seen = Seen()
    t.decorate_methods(seen.cls, seen.note, *more)
    return sorted(seen.names)


def raising():
    raise ValueError("bad thing 12")


def warning(category=UserWarning, text="careful", value=7):
    warnings.warn(text, category)
    return value


def caught(run):
    """What running this gives, and the warnings that come out of it."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            value = run()
        except Exception as e:
            value = type(e).__name__, str(e)
        return value, [(w.category.__name__, str(w.message)) for w in seen]


def in_block(make, body):
    """The same for a context manager."""
    def run():
        with make() as entered:
            return body(entered)
    return caught(run)


C("decorate_methods", decorated, lambda np, t: decorated(np, t, "con"), lambda np, t: decorated(np, t, "Test"))
C("assert_raises", lambda np, t: t.assert_raises(ValueError, raising), lambda np, t: t.assert_raises(TypeError, raising),
  lambda np, t: t.assert_raises(ValueError, int, "5"), lambda np, t: t.assert_raises((TypeError, ValueError), raising),
  lambda np, t: in_block(lambda: t.assert_raises(ValueError), lambda e: raising()), lambda np, t: in_block(lambda: t.assert_raises(ValueError), lambda e: 1))
C("assert_raises_regex", lambda np, t: t.assert_raises_regex(ValueError, "thing", raising), lambda np, t: t.assert_raises_regex(ValueError, "other", raising),
  lambda np, t: t.assert_raises_regex(ValueError, r"\d+$", raising), lambda np, t: in_block(lambda: t.assert_raises_regex(ValueError, "x"), lambda e: raising()))
C("assert_warns", lambda np, t: caught(lambda: t.assert_warns(UserWarning, warning)), lambda np, t: caught(lambda: t.assert_warns(UserWarning, int, "3")),
  lambda np, t: caught(lambda: t.assert_warns(RuntimeWarning, warning)), lambda np, t: in_block(lambda: t.assert_warns(UserWarning), lambda e: warning()),
  lambda np, t: in_block(lambda: t.assert_warns(UserWarning), lambda e: 1), lambda np, t: caught(lambda: t.assert_warns(UserWarning, match="x")),
  lambda np, t: caught(lambda: t.assert_warns(UserWarning, func=1)), lambda np, t: caught(lambda: t.assert_warns(UserWarning, warning, value=9)))
C("assert_no_warnings", lambda np, t: t.assert_no_warnings(int, "3"), lambda np, t: caught(lambda: t.assert_no_warnings(int)),
  lambda np, t: in_block(t.assert_no_warnings, lambda e: 1), lambda np, t: no_numbers(lambda: t.assert_no_warnings(warning)),
  lambda np, t: no_numbers(lambda: t.assert_no_warnings(raising)))


def no_numbers(run):
    """The exception's text without line numbers, paths and addresses."""
    try:
        return run()
    except Exception as e:
        return type(e).__name__, re.sub(r"lineno : \d+|filename : '[^']*'|0x[0-9a-f]+|id=\d+", "", str(e))


def suppressed(np, t, *rule, before=(), inside=(), record=False):
    """What a suppress_warnings block lets out and keeps."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sup = t.suppress_warnings(*rule)
    kept = [(sup.record if record else sup.filter)(*f) for f in before]

    def body(entered):
        kept.extend((entered.record if record else entered.filter)(*f) for f in inside)
        for _ in range(2):
            warning()
            warning(text="other")
            warning(RuntimeWarning, "careful now")
        return [[str(w.message) for w in k] if k is not None else None for k in kept], [str(w.message) for w in entered.log]
    return in_block(lambda: sup, body), sup(lambda: 5)()


C("suppress_warnings", *[lambda np, t, options=options: suppressed(np, t, *options[0], **options[1]) for options in (
    ((), {}), ((), {"before": [(UserWarning,)]}), ((), {"before": [(UserWarning, "care")]}), ((), {"inside": [(RuntimeWarning,)]}),
    ((), {"before": [(UserWarning, "oth")], "inside": [(Warning, "careful now")], "record": True}), (("once",), {}), (("module",), {}),
    (("location",), {}), (("always",), {"before": [(UserWarning, "CARE")], "record": True}), (("never",), {}))],
  lambda np, t: caught(t.suppress_warnings)[1], lambda np, t: twice(t))


def twice(t):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sup = t.suppress_warnings()
        with sup:
            return in_block(lambda: sup, lambda e: 1)


def cleared(np, t):
    """A module that has warned before warns again inside the block, and its record is put back."""
    module = type(sys)("some")
    module.__warningregistry__ = {"version": 1, "x": 2}
    with t.clear_and_catch_warnings(record=True, modules=[module]) as seen:
        inside = dict(module.__warningregistry__)
        warnings.simplefilter("always")
        warning()
    return inside, module.__warningregistry__, len(seen)


C("clear_and_catch_warnings", cleared, lambda np, t: t.clear_and_catch_warnings.class_modules)


def a_path(make, options):
    with make(**options) as path:
        there = os.path.exists(path), os.path.isdir(path), os.path.splitext(path)[1]
    return there, os.path.exists(path)


C("temppath", lambda np, t: a_path(t.temppath, {}), lambda np, t: a_path(t.temppath, {"suffix": ".txt"}))
C("tempdir", lambda np, t: a_path(t.tempdir, {}), lambda np, t: a_path(t.tempdir, {"prefix": "x"}))


def with_docs(np, t, text, *more):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "some_docs.py")
        with open(path, "w") as f:
            f.write(f'def f():\n    """\n    {text}\n    """\n')
        try:
            return t.rundocs(path, *more)
        except AssertionError as e:
            return str(e).replace(folder, "")


C("rundocs", lambda np, t: with_docs(np, t, ">>> 1 + 1\n    2"), lambda np, t: with_docs(np, t, ">>> 1 + 1\n    3"),
  lambda np, t: with_docs(np, t, ">>> 1 + 1\n    2", False))
C("runstring", lambda np, t: t.runstring("d['x'] = 5", {"d": {}}), lambda np, t: t.runstring("1 +", {}))
C("measure", lambda np, t: t.measure("pass", times=3), lambda np, t: type(t.measure("x = 1")).__name__)
C("jiffies", lambda np, t: type(t.jiffies()).__name__, lambda np, t: 0 <= t.jiffies() - t.jiffies() + 1 <= 1)
C("memusage", lambda np, t: t.memusage() is not None)


def looped():
    x = []
    x.append(x)


C("break_cycles", lambda np, t: t.break_cycles())
C("assert_no_gc_cycles", lambda np, t: t.assert_no_gc_cycles(int), lambda np, t: no_numbers(lambda: t.assert_no_gc_cycles(looped)),
  lambda np, t: in_block(t.assert_no_gc_cycles, lambda e: 3))
C("run_threaded", lambda np, t: t.run_threaded(int), lambda np, t: t.run_threaded(raising), lambda np, t: threads(t, pass_count=True),
  lambda np, t: threads(t, max_workers=3, outer_iterations=2, pass_count=True), lambda np, t: threads(t, prepare_args=lambda: [10], pass_count=True))


def threads(t, **options):
    seen = []
    t.run_threaded(lambda *args: seen.append(args), **options)
    return sorted(seen)


C("check_support_sve", lambda np, t: t.check_support_sve())
for name in ("IgnoreException", "KnownFailureException", "SkipTest", "TestCase"):
    C(name, lambda np, t, name=name: [k.__name__ for k in getattr(t, name).__mro__])


def outcome(case, np, testing):
    """What a case gives, as text: a value or an exception. Tracebacks and paths inside a message are left out."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            value = case(np, testing)
        except Exception as e:
            return f"{type(e).__name__}: " + re.sub(r"Traceback.*?\n\n", "", str(e), flags=re.S)
    if hasattr(value, "tolist"):
        return f"{value.dtype} {value.shape} {value.tolist()}"
    return repr(value)


def check(name):
    """(same, total, what differs) for one public name."""
    reference = getattr(numpy.testing, name)
    if not hasattr(_testing, name):
        return 0, 1, ["not there"]
    ours = getattr(_testing, name)
    results = []
    if name in STATED:
        results.append((type(reference).__name__, type(ours).__name__))
    elif not callable(reference):
        results.append((repr(reference), repr(ours)))
    elif inspect.isfunction(reference) and name not in ("jiffies", "check_support_sve"):    # whose extra arguments are caches
        results.append((str(inspect.signature(reference)), str(inspect.signature(ours))))
    for case in CASES.get(name, ()):
        results.append((outcome(case, numpy, numpy.testing), outcome(case, HERE, _testing)))
    if callable(reference) and name not in CASES:
        results.append(("a case", "none"))
    wrong = [f"  {i}: NumPy {a[:700]}\n     here  {b[:700]}" for i, (a, b) in enumerate(results) if a != b]
    return len(results) - len(wrong), len(results), wrong


if __name__ == "__main__":
    good = total = 0
    for name in sys.argv[1:] or sorted(set(numpy.testing.__all__) - LEFT_OUT):
        same, count, wrong = check(name)
        good, total = good + same, total + count
        print(f"{name}: {same}/{count}", *wrong, sep="\n")
    print(f"total: {good}/{total}")
    print("answered by NumPy itself:", sorted(party.numpy.fallbacks) or "nothing")
    sys.exit(good != total)
