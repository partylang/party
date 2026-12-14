#!/usr/bin/env python3
"""Tests for party.accel: every call is made twice, to the PArty-compiled
function and to the same function run by CPython, and must give the same
result or raise the same kind of exception. The host process must survive.

    python3 tests/accel/run.py
"""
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
    """("ok", value, type) or ("raised", names of the exception class and its bases, message)."""
    try:
        value = fn(*args, **kwargs)
        return "ok", value, type(value).__name__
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
got = outcome(c.overflow, [10 ** 6], {})    # PArty ints are 64-bit; CPython's are not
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
                  (lambda: c.shout(None), TypeError)):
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
