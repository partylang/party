#!/usr/bin/env python3
"""Party against CPython's own test suite (the `test` package that ships with Python).

    python3 tests/cpython/suite.py                 # both measurements
    python3 tests/cpython/suite.py test_grammar    # only these modules

1. The language tests of CPython, run by a Party binary (built with --hybrid
   from driver.py) and by python: both must report the same tests run, failed
   and skipped for every module.
2. Syntax by usage: every statement and expression in CPython's library and
   tests is counted by kind, and the share whose kind Party compiles to
   assembly is reported, with the kinds that are still missing.
"""
import ast
import collections
import concurrent.futures
import json
import os
import subprocess
import sys
import sysconfig
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(HERE))

# The tests of the language itself: syntax, the built-in types, functions,
# classes, exceptions. (The rest of the suite tests library modules.)
LANGUAGE = """test_grammar test_syntax test_int test_long test_float test_bool test_complex test_str test_string
test_bytes test_list test_tuple test_dict test_set test_range test_slice test_scope test_class test_exceptions
test_generators test_genexps test_listcomps test_dictcomps test_setcomps test_fstring test_tstring test_patma
test_named_expressions test_unpack test_unpack_ex test_keywordonlyarg test_positional_only_arg test_decorators
test_with test_raise test_augassign test_binop test_compare test_contains test_types test_unary test_math
test_string_literals test_global test_extcall test_lambda test_opcodes test_pow test_sort test_enumerate
test_iter test_isinstance test_funcattrs test_property test_descr test_builtin test_coroutines test_asyncgen
test_except_star test_exception_group test_type_aliases test_type_params test_dictviews test_index
test_float_format test_userstring test_userlist test_userdict test_closures test_baseexception test_call
test_richcmp test_operator test_itertools test_functools test_collections test_heapq test_bisect""".split()


def results(cmd, module):
    # A folder of its own for each run: some tests make a folder named "tempcwd" where they
    # are started, and two modules doing that in one folder at the same time undo each other.
    with tempfile.TemporaryDirectory() as folder:
        try:
            done = subprocess.run(cmd + [module], capture_output=True, text=True, timeout=900, cwd=folder)
        except subprocess.TimeoutExpired:
            return f"{module} timed-out"
    lines = [line for line in done.stdout.splitlines() if line.startswith(module + " ")]
    return lines[-1] if lines else f"{module} no-result exit={done.returncode}"


def run_tests(modules):
    """[(module, what python reported, what the Party binary reported)]"""
    tests_dir = os.path.join(sysconfig.get_paths()["stdlib"], "test")
    modules = [m for m in modules if os.path.exists(os.path.join(tests_dir, m + ".py"))
               or os.path.isdir(os.path.join(tests_dir, m))]
    tmp = tempfile.mkdtemp()
    binary = os.path.join(tmp, "cpython_tests")
    built = subprocess.run([sys.executable, "-m", "party", "--hybrid", os.path.join(HERE, "driver.py"), "-o", binary],
                           capture_output=True, text=True, cwd=ROOT)
    if built.returncode != 0:
        sys.exit("party --hybrid could not build the driver:\n" + built.stderr)
    with concurrent.futures.ThreadPoolExecutor(max(2, (os.cpu_count() or 4) // 2)) as pool:
        python = {m: pool.submit(results, [sys.executable, os.path.join(HERE, "driver.py")], m) for m in modules}
        party = {m: pool.submit(results, [binary], m) for m in modules}
        return [(m, python[m].result(), party[m].result()) for m in modules]


def syntax_by_usage():
    """(nodes of compiled kinds, all nodes, {missing kind: count}) over CPython's library and tests."""
    from party.lower import Lowerer
    from conformance_kinds import ELSEWHERE
    counts = collections.Counter()
    for root, dirs, names in os.walk(sysconfig.get_paths()["stdlib"]):
        dirs[:] = [d for d in dirs if d not in ("site-packages", "__pycache__")]
        for name in names:
            if name.endswith(".py"):
                try:
                    with open(os.path.join(root, name), encoding="utf-8") as f:
                        tree = ast.parse(f.read())
                except (SyntaxError, UnicodeDecodeError, ValueError):
                    continue        # the suite keeps files that are wrong on purpose
                for node in ast.walk(tree):
                    if isinstance(node, (ast.stmt, ast.expr)):
                        counts[type(node)] += 1
    missing = {}
    for kind, count in counts.items():
        prefix = "stmt_" if issubclass(kind, ast.stmt) else "expr_"
        if not (hasattr(Lowerer, prefix + kind.__name__) or kind.__name__ in ELSEWHERE):
            missing[kind.__name__] = count
    total = sum(counts.values())
    return total - sum(missing.values()), total, missing


def main():
    modules = sys.argv[1:] or LANGUAGE
    rows = run_tests(modules)
    same = sum(py == pa for _, py, pa in rows)
    ran = 0
    print(f"{'module':28} {'python':>26}   Party binary")
    for module, py, pa in rows:
        shown = py[len(module) + 1:].split(" failed=")[0] + " failed=" + py.split(" failed=")[1].split()[0] \
            if " failed=" in py else py[len(module) + 1:]
        if " ran=" in py:
            ran += int(py.split(" ran=")[1].split()[0])
        print(f"{module:28} {shown:>26}   {'same' if py == pa else 'DIFFERENT: ' + pa[len(module) + 1:][:60]}")
    print(f"\nCPython's own tests, run by a Party binary: {same} of {len(rows)} modules report the same as python "
          f"({ran} tests)")
    compiled, total, missing = syntax_by_usage()
    print(f"syntax by usage: {compiled} of {total} statements and expressions in CPython's library and tests "
          f"are of kinds Party compiles ({100 * compiled / total:.2f}%)")
    for kind, count in sorted(missing.items(), key=lambda item: -item[1]):
        print(f"  not yet: {kind:18} {count:7}")
    summary = {"modules": len(rows), "same": same, "tests": ran, "syntax_compiled": compiled, "syntax_total": total,
               "syntax_missing": missing, "different": [m for m, py, pa in rows if py != pa]}
    print("RESULT " + json.dumps(summary))
    sys.exit(0 if same == len(rows) else 1)


if __name__ == "__main__":
    main()
