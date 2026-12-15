#!/usr/bin/env python3
"""Tests for party.accel: every call is made twice, to the Party-compiled
function and to the same function run by CPython, and must give the same
result or raise the same kind of exception. The host process must survive.

    python3 tests/accel/run.py
"""
import collections
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from party import accel  # noqa: E402

failures = checks = 0


def check(ok, label, detail=""):
    global failures, checks
    checks += 1
    failures += not ok
    if not ok:
        print("FAIL", label, detail)


def pure(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def outcome(fn, args, kwargs):
    """("ok", value, type, repr) or ("raised", names of the exception class and its bases, message).
    The repr tells apart what == does not: 1, 1.0 and True, a list and a tuple, the order of a dict."""
    try:
        value = fn(*args, **kwargs)
        return "ok", value, type(value).__name__, repr(value)
    except Exception as e:
        return "raised", [c.__name__ for c in type(e).__mro__], str(e)


def same(compiled, python, name, *args, messages=True, **kwargs):
    """The compiled and the pure function must agree on this call."""
    got = outcome(getattr(compiled, name), list(args), kwargs)
    want = outcome(getattr(python, name), list(args), kwargs)
    label = f"{compiled.__name__}.{name}{args}"
    if want[0] == "raised":
        # the class name must match; a class of the compiled file becomes a subclass of its built-in base
        ok = got[0] == "raised" and got[1][0] == want[1][0] and (not messages or got[2] == want[2])
    else:
        ok = got == want
    check(ok, label, f"\n  compiled: {got}\n  CPython:  {want}")
    return got


# ---- step 1 and 2: ints, bools, exceptions ------------------------------
c, p = accel.load(os.path.join(HERE, "mod_numbers.py")), pure("mod_numbers")
for n in (0, 1, 2, 10, 25):
    same(c, p, "fib", n)
for n in (-5, 0, 1, 2, 97, 98, 7919, 2 ** 31 - 1):
    same(c, p, "is_prime", n)
same(c, p, "count_primes")
same(c, p, "count_primes", 1000)
same(c, p, "count_primes", limit=50)
for args in ((5,), (-3,), (99,), (5, 6), (5, 0, 3)):
    same(c, p, "clamp", *args)
same(c, p, "clamp", 50, high=20)
for args in ((1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 5, 6, 7, 8, 9, 20), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 2.25, False)):
    same(c, p, "weigh", *args)
same(c, p, "weigh", 1, 1, 1, 1, 1, 1, 1, 1, 1, l=False, k=0.5)
for a in (True, False):
    for b in (True, False):
        same(c, p, "both", a, b)
for by in (1, 5, -2):
    same(c, p, "bump", by)      # module-level state lives on between calls
same(c, p, "bump")
same(c, p, "nothing", 1)
check(c.fib(True) == 1, "a bool is accepted where an int is expected")
same(c, p, "div", 7, 2)
same(c, p, "div", -7, 2)
same(c, p, "div", 1, 0, messages=False)
same(c, p, "index", 1)
same(c, p, "index", -1)
same(c, p, "index", 7, messages=False)
same(c, p, "lookup", 2)
same(c, p, "lookup", 9)                     # KeyError carries the key itself
same(c, p, "parse", 0)
same(c, p, "parse", 2)                      # ValueError from int()
same(c, p, "checked", 4)
same(c, p, "checked", -4)                   # a class of the file, derived from ValueError
same(c, p, "checked", 0)                    # a class of the file, derived from Exception
same(c, p, "checked", 13)                   # AssertionError
same(c, p, "none_attribute", 3)
same(c, p, "none_attribute", 0, messages=False)
same(c, p, "caught_inside", -1)
same(c, p, "caught_inside", 5)
for bad, kind in ((("x",), TypeError), ((1.5,), TypeError), ((None,), TypeError), ((2 ** 63,), OverflowError),
                  ((), TypeError), ((1, 2, 3), TypeError)):
    try:
        c.fib(*bad)
        check(False, f"fib{bad} should raise {kind.__name__}")
    except kind:
        check(True, "argument check")
try:
    c.checked(-1)
    check(False, "checked(-1) should raise")
except ValueError as e:    # `except ValueError` catches the file's own subclass of it
    check(type(e) is c.Invalid and type(e).__name__ == "Invalid" and str(e) == "negative: -1", "Invalid", repr(e))
try:
    c.checked(0)
    check(False, "checked(0) should raise")
except RuntimeError as e:   # no built-in base: arrives as a RuntimeError subclass
    check(type(e) is c.Oops and str(e) == "zero", "Oops", repr(e))
got = outcome(c.overflow, [10 ** 6], {})    # Party ints are 64-bit; CPython's are not
check(got[0] == "raised" and got[1][0] == "OverflowError", "overflow raises OverflowError", str(got))
check(c.overflow(1000) == 10 ** 12, "overflow(1000)")
check(not hasattr(c, "_helper"), "names starting with _ are not exported")
try:
    c.takes_box(1)
    check(False, "takes_box should not be callable")
except AttributeError as e:
    check("cannot be passed in from Python" in str(e), "skipped function explains itself", str(e))
check(c.fib(20) == 6765, "the host survived every exception above")

# ---- step 4 and 5: strings and lists ------------------------------------
c, p = accel.load(os.path.join(HERE, "mod_text.py")), pure("mod_text")
texts = ["", "a", "hello world", "héllo wörld", "日本語 text", "tab\tnew\nline", "emoji 🎉 done", "x" * 5000]
for t in texts:
    same(c, p, "shout", t)
    same(c, p, "is_palindrome", t)
    same(c, p, "count_char", t, "l")
    same(c, p, "words", t)
    same(c, p, "maybe", t, 3)
    same(c, p, "maybe", t, 0)
for t in ("racecar", "été", "ab"):
    same(c, p, "is_palindrome", t)
same(c, p, "repeat", "ab", 3)
same(c, p, "repeat", "ab", 0)
same(c, p, "bad_index", "abc", 1)
same(c, p, "bad_index", "abc", 9, messages=False)
lists = [[], [1], [3, -1, 4, 1, -5, 9, 2, 6], list(range(-50, 50)), [2 ** 63 - 1, -2 ** 63, 0]]
for xs in lists:
    same(c, p, "evens", list(xs))
    same(c, p, "sort_desc", list(xs))
    same(c, p, "flags", list(xs))
    if xs != lists[-1]:
        same(c, p, "total", list(xs))
same(c, p, "first", [7, 8])
same(c, p, "first", [], messages=False)
same(c, p, "first", (7, 8))                 # a tuple is accepted where a list is expected
for n in (0, 1, 10, 1000):
    same(c, p, "squares", n)
same(c, p, "count_true", [True, False, True])
same(c, p, "count_true", [])
word_lists = [[], ["one"], ["alpha", "be", "gamma", ""], ["日本", "語", "héllo"], ["w" + str(i) for i in range(300)]]
for ws in word_lists:
    same(c, p, "join", list(ws), ", ")
    same(c, p, "join", list(ws), "")
    same(c, p, "longest", list(ws))
    same(c, p, "lengths", list(ws))
    same(c, p, "upper_all", list(ws))
original = [3, 1, 2]
c.sort_desc(original)
check(original == [3, 1, 2], "a list passed in is copied, not changed")
for bad, kind in ((lambda: c.shout(5), TypeError), (lambda: c.total([1, "2"]), TypeError),
                  (lambda: c.total("12"), TypeError), (lambda: c.total([2 ** 64]), OverflowError),
                  (lambda: c.join(["a", 1], ","), TypeError), (lambda: c.join(["a"], 1), TypeError),
                  (lambda: c.shout(None), TypeError), (lambda: c.count_true([True, "x"]), TypeError),
                  (lambda: c.join(["a", None], ","), TypeError), (lambda: c.join([b"a"], ","), TypeError),
                  (lambda: c.total([1, None]), TypeError), (lambda: c.total([1.0]), TypeError)):
    try:
        bad()
        check(False, "bad argument should raise " + kind.__name__)
    except kind:
        check(True, "argument check")
baseline = c._live.value
for _ in range(300):    # everything that crossed the boundary must have been freed again
    c.shout("leak check"), c.words("a b c"), c.upper_all(["x", "y"]), c.evens([1, 2, 3, 4]), c.join(["a", "b"], "-")
    try:
        c.join(["a", 1], ",")
    except TypeError:
        pass
check(c._live.value == baseline, "no memory is left behind by calls", f"{c._live.value} blocks, was {baseline}")

# ---- many threads --------------------------------------------------------
import threading  # noqa: E402

wrong = []


def worker(seed):
    for i in range(200):
        words = [f"t{seed}", f"n{i}", "x" * (i % 7)]
        if c.join(words, "+") != "+".join(words) or c.evens(list(range(i))) != list(range(0, i, 2)) \
                or c.shout(words[0]) != words[0].upper() + "!":
            wrong.append((seed, i))


threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()
check(not wrong and c._live.value == baseline, "calls from eight threads at once", f"{wrong[:3]} {c._live.value}")

# ... and when the calls raise: every thread must get its own exception, not another thread's, with or
# without the interpreter lock held during calls. Reading an exception takes several steps in the
# compiled code; if two threads could mix theirs, one would find the exception gone (a crash, before the
# module had a lock). So this runs in a process of its own, which ends quietly if it does crash.
script = """
import ctypes, signal, sys, threading
libc = ctypes.CDLL(None)
libc.signal.argtypes, libc.signal.restype = [ctypes.c_int, ctypes.c_void_p], ctypes.c_void_p
for number in (signal.SIGSEGV, signal.SIGBUS):      # exit with the signal's number, without a crash report
    libc.signal(number, ctypes.cast(libc._exit, ctypes.c_void_p))
sys.path.insert(0, %r)
from party import accel
nums = accel.load(%r, **%r)
wrong = []


def worker(seed):
    for i in range(4000):
        try:
            nums.checked(-1 - seed)
            wrong.append((seed, i, "no exception"))
        except ValueError as e:
            if type(e) is not nums.Invalid or str(e) != f"negative: {-1 - seed}":
                wrong.append((seed, i, repr(e)))
        try:
            if nums.clamp(-5) != 0 or nums.lookup(1 + seed %% 2) != 100 * (1 + seed %% 2):
                wrong.append((seed, i, "wrong result"))
            nums.lookup(10 + seed)
            wrong.append((seed, i, "no KeyError"))
        except KeyError as e:
            if e.args != (10 + seed,):
                wrong.append((seed, i, repr(e)))
        except Exception as e:
            wrong.append((seed, i, repr(e)))


threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(wrong[:3] if wrong else "every exception arrived")
"""
for options in ({}, {"nogil": True}):
    r = subprocess.run([sys.executable, "-c", script % (ROOT, os.path.join(HERE, "mod_numbers.py"), options)],
                       capture_output=True, text=True)
    check(r.returncode == 0 and r.stdout.strip() == "every exception arrived",
          f"exceptions in eight threads at once {options}", f"exit {r.returncode}: {r.stdout}{r.stderr[-500:]}")

# ---- containers, nested --------------------------------------------------
c, p = accel.load(os.path.join(HERE, "mod_containers.py")), pure("mod_containers")
BIG, SMALL = 2 ** 63 - 1, -2 ** 63
odd_texts = ["", "héllo", "日本語", "emoji 🎉", "nul\0inside", "tab\tnew\nline", "x" * 300]
float_rows = [[], [[]], [[1.5, 2.5], [], [-0.0, 1e300, 3.0]], [[float(i * j) for j in range(40)] for i in range(40)],
              [[1, 2], [3.5]]]      # ints are accepted where floats are expected
for rows in float_rows:
    same(c, p, "matrix_sum", rows)
    same(c, p, "row_totals", rows)
for rows in ([], [[]], [[1, 2, 3], [4, 5, 6]], [[BIG], [SMALL]], [list(range(i, i + 30)) for i in range(50)]):
    same(c, p, "transpose", rows)
for rows in ([], [[], []], [["a", "é"], [], ["日本", "", "nul\0inside"]], [odd_texts, odd_texts[::-1]],
             [[f"r{i}c{j}" for j in range(20)] for i in range(60)]):
    same(c, p, "shout_table", rows)
same(c, p, "shout_table", (("a", "b"), ["c"]))      # tuples are accepted where lists are expected
for rows in ([], [[]], [[True, False], [], [False], [False, False, True]]):
    same(c, p, "any_per_row", rows)
for n in (0, 1, 2, 5):
    same(c, p, "cube", n)
    same(c, p, "depth_sum", p.cube(n))
same(c, p, "depth_sum", [[], [[]], [[1], [], [2, 3]]])

word_sets = [[], ["one"], ["alpha", "be", "gamma", "", "be"], odd_texts, [f"w{i % 97}" for i in range(500)]]
for ws in word_sets:
    same(c, p, "word_lengths", ws)
    same(c, p, "group_by_length", ws)
    same(c, p, "long_words", ws, 3)         # None items in a list of strings
    same(c, p, "long_words", ws, 0)
for a, b in (({}, {}), ({"a": 1}, {}), ({"a": 1, "b": 2}, {"b": 40, "c": 50}), ({"é": BIG}, {"日本": SMALL}),
             ({f"k{i}": i for i in range(300)}, {f"k{i}": -i for i in range(150, 450)}), ({"nul\0": 1}, {"": 2})):
    same(c, p, "merge", a, b)
    same(c, p, "invert", a)
    same(c, p, "set_key", dict(a))
for d in ({}, {"a": []}, {"a": [1, 2], "b": [], "é": [BIG, SMALL, 1]}, {f"k{i}": list(range(i)) for i in range(60)}):
    same(c, p, "totals", d)
    for key in ("a", "é", "missing"):
        same(c, p, "find", d, key)          # a list or None
    same(c, p, "found", d, ["a", "nope", "é", "k3"])    # None items in a list of lists
for d in ({}, {1: 1.5}, {-3: 0.25, BIG: -1e10, 0: 0.0}, {i: i / 7 for i in range(200)}):
    same(c, p, "scale", d, 2.0)
    same(c, p, "scale", d, 3)               # an int where a float is expected
for d in ({}, {True: ["a"]}, {True: ["a", "b"], False: []}, {False: ["é", "日本", ""]}):
    same(c, p, "count_flags", d)
for d in ({}, {(0, 0): "origin"}, {(1, 2): "a", (-5, BIG): "é", (SMALL, 0): ""},
          {(i, i * i): str(i) for i in range(100)}):
    same(c, p, "shift", d, 3)
for d in ({}, {("a", 1): 1.5}, {("é", -2): 0.5, ("", 0): -1.0, ("日本", BIG): 2.0}):
    same(c, p, "named_cells", d)
for d in ({}, {"x": {}}, {"x": {"y": []}},
          {"a": {"b": [(1, "c"), (2, "é")], "d": []}, "e": {}, "日本": {"": [(SMALL, "")]}}):
    same(c, p, "deep", d)
original = {"a": 1}
c.set_key(original)
check(original == {"a": 1}, "a dict passed in is copied, not changed")
original = {"b": [3, 1], "a": [2]}
c.totals(original)
c.find(original, "b").append(7)
check(original == {"b": [3, 1], "a": [2]}, "nested containers are copied in both directions")

table = [[], [{}], [{"a": 1.5}, {}, {"a": 2.5, "b": -1.0}],
         [{f"c{j}": float(i * j) for j in range(i % 5)} for i in range(80)]]
for rows in table:
    same(c, p, "column", rows, "a")
    same(c, p, "column", rows, "c1")
    same(c, p, "with_total", rows)

for pair in (("a", 1), ("", 0), ("日本語", BIG), ("nul\0", SMALL)):
    same(c, p, "swap", pair)
for xs in ([5], [3, -1, 4], [BIG, SMALL], list(range(1000))):
    same(c, p, "min_max", xs)
same(c, p, "min_max", [], messages=False)
for name, xs in (("", []), ("é", [2.5]), ("many", [3.0, 1.0, 2.0, -0.5])):
    same(c, p, "describe", name, xs)
score_lists = [[], [("a", 1)], [("a", 1), ("é", 30), ("日本", 2), ("", -4)],
               [(f"p{i}", i * 37 % 101) for i in range(400)]]
for scores in score_lists:
    for n in (0, 2, 1000):
        same(c, p, "top", scores, n)
    same(c, p, "unzip", [(name, n / 4) for name, n in scores])
    same(c, p, "lengths", [(name, list(range(n % 5))) for name, n in scores])
    same(c, p, "segments", [(n / 2, -n / 3) for _, n in scores])
for t in ((1, ("a", [True, False]), {"k": 2}), (BIG - 1, ("", []), {}), (0, ("日本", [False]), {"é": SMALL, "": 0})):
    same(c, p, "nest", t)
for n in (3, 0, -1):
    same(c, p, "maybe_pair", n)             # a tuple or None
same(c, p, "pairs_or_none", [1, 0, 25, -3, 7])     # None items in a list of tuples
same(c, p, "pairs_or_none", [0, 0])
same(c, p, "pairs_or_none", [])
same(c, p, "label_or_none", [5, 12, 100, 7])       # None values in a dict
same(c, p, "empty_list")
same(c, p, "empty_dict")
for n in (0, 1, 4):
    same(c, p, "empty_rows", n)


# subclasses of the expected types are accepted, as CPython's own functions accept them
class Text(str):
    pass


class Number(float):
    pass


class Whole(int):
    pass


class Rows(list):
    pass


Pair = collections.namedtuple("Pair", "name score")
same(c, p, "shout_table", Rows([Rows([Text("a"), "é"]), [Text("")]]))
same(c, p, "row_totals", [[Number(1.5), 2.5, Whole(3)], Rows()])
same(c, p, "transpose", [[Whole(1), 2], [3, Whole(4)]])
same(c, p, "any_per_row", [[Whole(0), False], [Whole(2)]])
ranked = [Pair("a", 1), ("é", Whole(30)), Pair(Text("x"), 7)]      # they come back as plain tuples
check(c.top(ranked, 2) == p.top(ranked, 2) == [("é", 30), ("x", 7)], "named tuples are accepted", str(c.top(ranked, 2)))
same(c, p, "swap", Pair("a", 1))
same(c, p, "merge", collections.OrderedDict(b=1, a=2), collections.defaultdict(int, a=5, c=Whole(6)))
same(c, p, "column", [collections.OrderedDict(a=1.5), {"a": Number(2.5)}], Text("a"))

# wrong arguments: the right exception, and a message that names the parameter
bad_calls = [
    (lambda: c.matrix_sum([[1.0], ["2"]]), TypeError, "rows"),
    (lambda: c.matrix_sum([[1.0], 2.0]), TypeError, "rows"),
    (lambda: c.matrix_sum("12"), TypeError, "rows"),
    (lambda: c.matrix_sum([[1.0], [True]]), TypeError, "rows"),
    (lambda: c.matrix_sum([[1.0], None]), TypeError, "rows"),
    (lambda: c.matrix_sum(None), TypeError, "rows"),
    (lambda: c.transpose([[1], [2 ** 63]]), OverflowError, "rows"),
    (lambda: c.transpose([[1], [1.5]]), TypeError, "rows"),
    (lambda: c.shout_table([["a"], ["b", 3]]), TypeError, "rows"),
    (lambda: c.shout_table([["a"], "b"]), TypeError, "rows"),
    (lambda: c.shout_table([["a", None]]), TypeError, "rows"),
    (lambda: c.any_per_row([[True], ["x"]]), TypeError, "rows"),
    (lambda: c.depth_sum([[[1]], [["x"]]]), TypeError, "blocks"),
    (lambda: c.depth_sum([[[1]], [3]]), TypeError, "blocks"),
    (lambda: c.merge({"a": 1}, {"b": "2"}), TypeError, "values of b"),
    (lambda: c.merge({"a": 1}, {2: 2}), TypeError, "keys of b"),
    (lambda: c.merge({"a": 1}, [("b", 2)]), TypeError, "b"),
    (lambda: c.merge({"a": 2 ** 70}, {}), OverflowError, "a"),
    (lambda: c.merge(None, {}), TypeError, "a"),
    (lambda: c.merge({"a": None}, {}), TypeError, "a"),
    (lambda: c.totals({"a": [1], "b": 2}), TypeError, "d"),
    (lambda: c.totals({"a": [1], "b": ["x"]}), TypeError, "d"),
    (lambda: c.scale({1: 1.0, "2": 2.0}, 1.0), TypeError, "d"),
    (lambda: c.scale({1: 1.0}, "x"), TypeError, "by"),
    (lambda: c.scale({1.5: 1.0}, 1.0), TypeError, "d"),
    (lambda: c.count_flags({True: ["a"], "x": []}), TypeError, "d"),
    (lambda: c.shift({(1, 2): "a", (1,): "b"}, 0), TypeError, "d"),
    (lambda: c.shift({(1, 2): "a", 3: "b"}, 0), TypeError, "d"),
    (lambda: c.shift({(1, "2"): "a"}, 0), TypeError, "d"),
    (lambda: c.shift({(1, 2 ** 63): "a"}, 0), OverflowError, "d"),
    (lambda: c.deep({"a": {"b": [(1, "c"), (2, 3)]}}), TypeError, "d"),
    (lambda: c.deep({"a": {"b": [(1, "c"), [2, "d"]]}}), TypeError, "d"),
    (lambda: c.deep({"a": {"b": {}}}), TypeError, "d"),
    (lambda: c.deep({"a": [("b", 1)]}), TypeError, "d"),
    (lambda: c.column([{"a": 1.0}, {"b": "x"}], "a"), TypeError, "rows"),
    (lambda: c.column([{"a": 1.0}, []], "a"), TypeError, "rows"),
    (lambda: c.column([{"a": 1.0}, {1: 1.0}], "a"), TypeError, "rows"),
    (lambda: c.column({"a": 1.0}, "a"), TypeError, "rows"),
    (lambda: c.describe("a", [1.0, "x"]), TypeError, "xs"),
    (lambda: c.describe("a", [1.0, True]), TypeError, "xs"),
    (lambda: c.describe("a", [1.0, None]), TypeError, "xs"),
    (lambda: c.describe("a", 1.0), TypeError, "xs"),
    (lambda: c.swap(("a", "b")), TypeError, "pair"),
    (lambda: c.swap(("a",)), TypeError, "pair"),
    (lambda: c.swap(["a", 1]), TypeError, "pair"),
    (lambda: c.swap(("a", 2 ** 63)), OverflowError, "pair"),
    (lambda: c.swap(None), TypeError, "pair"),
    (lambda: c.top([("a", 1), ("b", "2")], 1), TypeError, "scores"),
    (lambda: c.top([("a", 1), ("b", 2, 3)], 1), TypeError, "scores"),
    (lambda: c.top([("a", 1), ["b", 2]], 1), TypeError, "scores"),
    (lambda: c.top([("a", 1), None], 1), TypeError, "scores"),
    (lambda: c.top([("a", 1)], None), TypeError, "n"),
    (lambda: c.lengths([("a", [1]), ("b", [None])]), TypeError, "lines"),
    (lambda: c.nest((1, ("a", [True, 2.5]), {})), TypeError, "t"),
    (lambda: c.nest((1, ("a", [True]), {"k": "v"})), TypeError, "t"),
    (lambda: c.nest((1, ["a", [True]], {})), TypeError, "t"),
    (lambda: c.nest((1, ("a", [True]))), TypeError, "t"),
]
for bad, kind, mention in bad_calls:
    try:
        bad()
        check(False, "bad argument should raise " + kind.__name__)
    except kind as e:
        check(mention in str(e), "argument check names the parameter", f"{e!r} does not mention {mention!r}")
    except Exception as e:
        check(False, "bad argument should raise " + kind.__name__, repr(e))

# functions that raise: the same exception as in CPython, and their arguments are freed
same(c, p, "refuse", ["a", "b"], "é")
same(c, p, "refuse_nested", {"a": [1]}, ("key", ["x"]), [[1.0]])
same(c, p, "refuse_inside", [1, 2], 1)
same(c, p, "refuse_inside", [1, 2], 5)
same(c, p, "refuse_changed", [1, 2], "now")
baseline = c._live.value
for _ in range(300):
    for fn, args in ((c.refuse, (["leak", "check"], "argument")), (c.min_max, ([],)), (c.find, (None, "a")),
                     (c.refuse_nested, ({"a": [1, 2]}, ("k", ["x", "y"]), [[1.0], []]))):
        try:
            fn(*args)
            check(False, "this call should raise")
        except (ValueError, KeyError, TypeError):
            pass
check(c._live.value == baseline, "arguments of a call that raises are freed", f"{c._live.value} blocks, was {baseline}")
for _ in range(300):    # everything else that crossed the boundary, and what a refused argument had built so far
    c.row_totals(float_rows[2]), c.shout_table([["a", "é"], [], ["nul\0inside"]]), c.cube(3), c.depth_sum([[[1], []]])
    c.group_by_length(word_sets[2]), c.merge({"a": 1}, {"a": 2, "b": 3}), c.totals({"a": [1, 2], "b": []})
    c.shift({(1, 2): "a", (3, 4): "b"}, 1), c.named_cells({("a", 1): 1.5}), c.deep({"a": {"b": [(1, "c")], "d": []}})
    c.with_total(table[2]), c.swap(("a", 1)), c.describe("d", [2.0, 1.0]), c.top(score_lists[2], 2)
    c.segments([(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)]), c.lengths([("a", [1, 2]), ("b", [])]), c.maybe_pair(3)
    c.nest((1, ("a", [True, False]), {"k": 2})), c.long_words(["a", "long", "", "longer"], 3), c.unzip([("a", 1.5)])
    c.pairs_or_none([1, 0, 2])
    c.found({"a": [1]}, ["a", "b"]), c.label_or_none([5, 12]), c.empty_list(), c.empty_dict(), c.empty_rows(3)
    for bad in (lambda: c.merge({"a": 1}, {"b": "2"}), lambda: c.deep({"a": {"b": [(1, "c"), (2, 3)]}}),
                lambda: c.nest((1, ("a", [True]), {"k": "v"})), lambda: c.top([("a", 1), ("b", "2")], 1),
                lambda: c.column([{"a": 1.0}, {"b": "x"}], "a"), lambda: c.refuse_nested({"a": [1]}, ("k", [1]), []),
                lambda: c.lengths([("a", [1]), ("b", [None])]), lambda: c.shout_table([["a"], ["b", 3]])):
        try:
            bad()
        except TypeError:
            pass
check(c._live.value == baseline, "no memory is left behind by containers", f"{c._live.value} blocks, was {baseline}")

for name, reason in (("float_keys", "float cannot be a dict key"), ("boxes_in", "cannot be passed in from Python"),
                     ("boxes_out", "cannot be passed back to Python")):
    try:
        getattr(c, name)
        check(False, name + " should not be callable")
    except AttributeError as e:
        check(reason in str(e), "a type that cannot cross is explained", str(e))
check("rows: list[list[float]]" in c.row_totals.__doc__ and "-> list[float]" in c.row_totals.__doc__, "docstring",
      c.row_totals.__doc__)

# ---- nogil=True: other threads run during a call -------------------------
import time  # noqa: E402

t = accel.load(os.path.join(HERE, "mod_threads.py"), nogil=True)
pt = pure("mod_threads")
start = time.perf_counter()
t.spin(2000000)
long_n = int(2000000 * 0.2 / (time.perf_counter() - start))    # about 200 ms of compiled code
ticks, running = [0], [True]


def tick():
    while running[0]:
        ticks[0] += 1


ticker = threading.Thread(target=tick)
ticker.start()
time.sleep(0.05)
before, start = ticks[0], time.perf_counter()
time.sleep(0.1)
rate = (ticks[0] - before) / (time.perf_counter() - start)      # ticks per second while this thread sleeps
before, start = ticks[0], time.perf_counter()
result = t.spin(long_n)
elapsed, during = time.perf_counter() - start, ticks[0] - before
running[0] = False
ticker.join()
check(result == (long_n // 7) * 21 + sum(range(long_n % 7)), "nogil: the long call is right")
check(during > 0.3 * rate * elapsed, "nogil: another thread runs during a compiled call",
      f"{during} ticks in {elapsed * 1000:.0f} ms, {rate:.0f} per second when nothing else runs")
baseline, wrong = t._live.value, []


def nogil_worker(seed):
    for i in range(150):
        words = [f"w{(seed * i + k) % 11}" for k in range(i % 40)]
        xs = [k * 0.5 + seed for k in range(i)]
        if t.tally(words) != pt.tally(words) or t.stretch(xs, 3.0) != pt.stretch(xs, 3.0) \
                or t.spin(1000 + i) != pt.spin(1000 + i) or t.add(seed, i) != seed + i:
            wrong.append((seed, i))
        try:
            t.tally(words + [seed])
            wrong.append((seed, i, "no TypeError"))
        except TypeError:
            pass


threads = [threading.Thread(target=nogil_worker, args=(k,)) for k in range(8)]
for th in threads:
    th.start()
for th in threads:
    th.join()
check(not wrong and t._live.value == baseline, "nogil: calls from eight threads at once",
      f"{wrong[:3]} {t._live.value}")
try:
    accel.load(os.path.join(HERE, "mod_threads.py"))
    check(False, "a library loaded with nogil=True cannot also be loaded without")
except accel.AccelError as e:
    check("nogil=True" in str(e), "one way of loading per library", str(e))
try:
    accel.load(os.path.join(HERE, "mod_numbers.py"), nogil=True)
    check(False, "a library loaded without nogil cannot also be loaded with it")
except accel.AccelError as e:
    check("nogil=False" in str(e), "one way of loading per library", str(e))

# ---- step 3: output order -----------------------------------------------
script = """
import sys
sys.path.insert(0, %r)
%s
for i in range(3):
    print("host says", i)
    mod.say(i)
print("host done")
"""
outputs = []
for setup in (f"from party import accel\nmod = accel.load({os.path.join(HERE, 'mod_numbers.py')!r})",
              f"sys.path.insert(0, {HERE!r})\nimport mod_numbers as mod"):
    r = subprocess.run([sys.executable, "-c", script % (ROOT, setup)], capture_output=True, text=True)
    outputs.append((r.returncode, r.stdout))
check(outputs[0] == outputs[1] and outputs[0][0] == 0, "output keeps its order through a pipe", str(outputs))

# ---- what must be refused -----------------------------------------------
try:
    accel.load(os.path.join(HERE, "mod_exit.py")).stop
    check(False, "sys.exit() must not be callable from a shared library")
except (accel.AccelError, AttributeError) as e:
    check("sys.exit()" in str(e), "sys.exit() is refused", str(e))

# ---- the command line form ----------------------------------------------
out = os.path.join(accel.cache_dir(os.path.join(HERE, "x")), "cli_numbers.dylib")
r = subprocess.run([sys.executable, "-m", "party", "--shared", os.path.join(HERE, "mod_numbers.py"), "-o", out],
                   capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT))
check(r.returncode == 0 and os.path.isfile(out), "party --shared builds a library", r.stderr)
if r.returncode == 0:
    check(accel.load_library(out).fib(15) == 610, "a library from party --shared loads")

print(f"{checks - failures} of {checks} checks passed")
sys.exit(1 if failures else 0)
