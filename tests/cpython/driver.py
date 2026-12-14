"""Run modules of CPython's own test suite (Lib/test) and print one line of
results for each. Used by suite.py: once under python, once as a PArty binary."""
import io
import sys
import unittest

for name in sys.argv[1:]:
    try:
        suite = unittest.defaultTestLoader.loadTestsFromName("test." + name)
        result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
        failed = sorted(test.id().split(".", 2)[-1] for test, _ in result.failures + result.errors)
        print(f"{name} ran={result.testsRun} failed={len(failed)} skipped={len(result.skipped)} {' '.join(failed[:5])}")
    except BaseException as e:      # a module that cannot even be loaded
        print(f"{name} did-not-load {type(e).__name__}")
