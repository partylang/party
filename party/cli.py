"""Command line driver: source -> IR -> registers -> assembly -> binary."""
import argparse
import ast
import os
import platform
import shutil
import subprocess
import sys
import tempfile

from . import __version__, arm64, hybrid
from .lower import Lowerer
from .typesys import CompileError
from .regalloc import allocate

RUNTIME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rt.py")


def lower(source, filename, leak_check=False, fast=None):
    with open(RUNTIME, encoding="utf-8") as f:
        rt_tree = ast.parse(f.read(), RUNTIME)
    low = Lowerer(source, filename, rt_tree, leak_check, fast=fast)
    low.run()
    return low


def compile_source(source, filename, leak_check=False, fast=None):
    """Returns the assembly for a Python program."""
    low = lower(source, filename, leak_check, fast)
    main = [f for f in low.functions if f.exported]
    user = [f for f in low.functions if not f.exported and not f.symbol.startswith("_rt_")]
    runtime = [f for f in low.functions if f.symbol.startswith("_rt_")]
    sections = [(title, [(f, allocate(f)) for f in fns])
                for title, fns in (("", main + user), ("runtime library, compiled from party/rt.py", runtime))]
    data = [(low.global_sym(name, m), 0) for m in low.modules.values() for name in m.globals]
    data += [(flag, 0) for flag in low.flags]
    data += [("_rtg_" + name, value) for name, value in low.rt_globals.items()]
    records = low.records()     # before the strings are emitted: class records add their names
    return arm64.emit_program(os.path.basename(filename), sections, low.strings, records, data)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="party", description="Party: compile Python straight to assembly.")
    ap.add_argument("--version", action="version", version=f"Party {__version__}")
    ap.add_argument("source", help="Python source file")
    ap.add_argument("-o", "--output", help="output file (with -S or --ir, '-' writes to stdout)")
    ap.add_argument("-S", dest="asm_only", action="store_true", help="emit assembly only, do not assemble")
    ap.add_argument("--ir", action="store_true", help="emit the intermediate representation instead")
    ap.add_argument("-r", "--run", action="store_true", help="run the program after building it")
    ap.add_argument("--strict", action="store_true",
                    help="only compile to assembly: refuse a program that is outside what Party compiles, "
                         "with the line and the reason")
    ap.add_argument("--hybrid", action="store_true",
                    help="what party does anyway unless --strict is given: a program outside what Party "
                         "compiles becomes a binary that runs on the Python inside it")
    ap.add_argument("--no-auto", action="store_true",
                    help="with --hybrid: do not compile any function of a program that runs on CPython")
    ap.add_argument("--exact", action="store_true",
                    help="floats as Python computes them, to the last bit. Without it, a product of two "
                         "matrices written as loops over lists of floats runs on Apple's Accelerate, which "
                         "takes the sums in another order: the result agrees with Python's to rounding")
    ap.add_argument("--fast", action="store_true", help=argparse.SUPPRESS)     # what party does anyway; 0.2.0 asked for it
    ap.add_argument("--leak-check", action="store_true",
                    help="make the program fail at exit if it leaked heap memory")
    ap.add_argument("--shared", action="store_true",
                    help="build a shared library whose functions Python code calls through party.accel, "
                         "instead of a program")
    args = ap.parse_args(argv)

    if args.shared:
        from . import accel
        if args.run or args.hybrid or args.ir or args.leak_check:
            sys.exit("party: --shared cannot be combined with --run, --hybrid, --ir or --leak-check")
        name = os.path.splitext(os.path.basename(args.source))[0]
        try:
            if args.asm_only:
                with open(args.source, encoding="utf-8") as f:
                    text, _ = accel.assembly(f.read(), os.path.abspath(args.source))
                if args.output == "-":
                    sys.stdout.write(text)
                else:
                    with open(args.output or name + ".s", "w", encoding="utf-8") as f:
                        f.write(text)
            else:
                out, manifest = accel.build(args.source, args.output or name + ".dylib")
                for skipped, why in manifest["skipped"].items():
                    print(f"party: {skipped}() is not callable from Python: {why}", file=sys.stderr)
        except accel.AccelError as e:
            sys.exit(f"party: {e}")
        except (OSError, SyntaxError, CompileError) as e:
            sys.exit(f"party: {args.source}: {e}")
        return

    try:
        with open(args.source, encoding="utf-8") as f:
            source = f.read()
    except (OSError, UnicodeDecodeError) as e:
        sys.exit(f"party: {args.source}: {e}")
    link = []   # extra linker inputs
    fast = False if args.exact else None
    try:
        if args.ir:
            text = "\n\n".join(f.dump() for f in lower(source, args.source, args.leak_check, fast).functions) + "\n"
        else:
            text = compile_source(source, args.source, args.leak_check, fast)
    except SyntaxError as e:
        sys.exit(f"{args.source}:{e.lineno}: SyntaxError: {e.msg}")
    except CompileError as e:
        if e.in_runtime:
            sys.exit(f"party: internal error in runtime function {e.in_runtime}(), rt.py line {e.lineno}: {e}")
        problem = f"{e.path or args.source}:{e.lineno}: {e}"
        # Every Python program builds: one Party cannot compile whole becomes a
        # hybrid binary. --strict, and the options that only make sense for
        # pure assembly, ask for the error instead.
        if (args.strict or args.ir or args.leak_check) and not args.hybrid:
            sys.exit(f"{e.path or args.source}:{e.lineno}: error: {e}")
        python_lib = hybrid.library()
        if python_lib is None:
            sys.exit(f"{e.path or args.source}:{e.lineno}: error: {e}\nparty: the program could still be built to "
                     "run on CPython, but that needs a Python built as a shared library, and this one is not")
        print(f"party: not compiled to assembly ({problem}); this binary will run on CPython", file=sys.stderr)
        parts = None if args.no_auto else hybrid.compile_parts(source, args.source)
        if parts:
            print(f"party: compiled to assembly inside it, and used when the argument types fit: "
                  f"{', '.join(parts[1])}", file=sys.stderr)
        text = hybrid.assembly(source, args.source, parts)
        link = [python_lib] + hybrid.library_folders()

    stem = os.path.splitext(os.path.basename(args.source))[0]
    if args.asm_only or args.ir:
        if args.output == "-" or (args.ir and not args.output):
            sys.stdout.write(text)
        else:
            with open(args.output or stem + ".s", "w", encoding="utf-8") as f:
                f.write(text)
        return
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        sys.exit("party: only arm64 macOS is supported as a target; use -S to just emit assembly")
    if shutil.which("cc") is None:
        sys.exit("party: no assembler found; install Apple's command line tools with `xcode-select --install`")
    with tempfile.TemporaryDirectory() as tmp:
        asm_path = os.path.join(tmp, stem + ".s")
        with open(asm_path, "w", encoding="utf-8") as f:
            f.write(text)
        exe = args.output or (os.path.join(tmp, stem) if args.run else stem)
        if "bl _cblas_" in text:       # a matrix product went to Accelerate
            link = link + ["-framework", "Accelerate"]
        if subprocess.run(["cc", "-o", exe, asm_path] + link).returncode:
            sys.exit("party: the assembler rejected the generated code; this is a bug in Party")
        if args.run:
            code = subprocess.run([os.path.abspath(exe)]).returncode
            sys.exit(code if code >= 0 else 128 - code)
