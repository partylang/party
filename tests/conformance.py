"""How much of Python does PArty compile today? Three measurements:
syntax kinds, standard library modules PArty has its own version of, and
standard library source files that compile as they are."""
import ast, collections, os, sys, sysconfig
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.setrecursionlimit(20000)
from party.cli import RUNTIME
from party.lower import Lowerer
from party.typesys import CompileError

# 1. syntax: statement and expression kinds that have a lowering method.
# These are compiled too, without a method of their own:
ELSEWHERE = {"Nonlocal": "rewritten into cells before lowering (party/vals.py)",
             "FormattedValue": "the {...} of an f-string, in expr_JoinedStr",
             "Slice": "the a:b of a subscript, in expr_Subscript"}


def kinds(base):
    return sorted(c.__name__ for c in vars(ast).values()
                  if isinstance(c, type) and issubclass(c, base) and c is not base and not c.__subclasses__())
for label, base, prefix in (("statements", ast.stmt, "stmt_"), ("expressions", ast.expr, "expr_")):
    all_kinds = kinds(base)
    have = [k for k in all_kinds if hasattr(Lowerer, prefix + k) or k in ELSEWHERE]
    print(f"{label}: {len(have)} of {len(all_kinds)} kinds handled; missing: {', '.join(k for k in all_kinds if k not in have)}")

# 2. the standard library: modules PArty has its own version of
lib = os.path.join(os.path.dirname(RUNTIME), "lib")
native = sorted(n[:-3] for n in os.listdir(lib) if n.endswith(".py"))
public = sorted(m for m in sys.stdlib_module_names if not m.startswith("_"))
print(f"\nstandard library modules with a PArty version: {len([m for m in native if m in public])} of {len(public)}"
      f" ({', '.join(native)}); most of these are partial")

# 3. the standard library: how many of its own source files compile
rt_tree = ast.parse(open(RUNTIME).read())
stdlib = sysconfig.get_paths()["stdlib"]
files = []
for root, dirs, names in os.walk(stdlib):
    dirs[:] = [d for d in dirs if d not in ("test", "tests", "site-packages", "__pycache__", "idlelib", "lib2to3")]
    files += [os.path.join(root, n) for n in names if n.endswith(".py")]
ok, reasons = [], collections.Counter()
for path in files:
    try:
        src = open(path, encoding="utf-8").read()
        Lowerer(src, path, rt_tree).run()
        ok.append(os.path.relpath(path, stdlib))
    except CompileError as e:
        reasons[str(e).split(" (")[0][:60]] += 1
    except (SyntaxError, UnicodeDecodeError, RecursionError) as e:
        reasons[type(e).__name__] += 1
print(f"\nstandard library ({sys.version.split()[0]}): {len(ok)} of {len(files)} files compile")
print("the ones that do:", ", ".join(sorted(ok)[:12]))
print("first obstacle in the others:")
for reason, count in reasons.most_common(8):
    print(f"  {count:5}  {reason}")
