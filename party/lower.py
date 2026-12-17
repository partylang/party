"""Lowering: Python syntax tree -> typed IR.

Types are inferred as the code is lowered. Functions are lowered on demand,
at their first call, so parameter types come from the arguments and code that
is never called is never compiled. The runtime library (rt.py) goes through
the same path, which is how only the needed parts of it end up in a program.

Reference counting protocol: an expression produces a `Val`. If `owned` is
set, whoever asked for the value must either hand it on (`own`) or drop it
(`release`). Reading a local variable borrows it; everything that creates or
loads a heap object from memory owns it. Calls to user functions take over
their arguments, runtime functions only borrow theirs.

This file holds the core: functions, variables, statements, conditions and
arithmetic. lower_data.py adds strings and containers, lower_class.py adds
classes and exceptions.
"""
import ast
import os
import struct

from . import ir
from .kernels import KernelMixin, ProvenMixin
from .nodes import MatchAs, MatchMapping, MatchStar, TypeAlias
from .lower_class import ClassMixin
from .lower_data import DataMixin
from .lower_match import MatchMixin
from .lower_fn import WRAPPED, FnMixin
from .lower_gen import EAGER, GenMixin, is_generator, lazy_genexp_names
from .lower_mod import ModuleMixin
from .typesys import (BOOL, FLOAT, FnT, GenT, INT, NONE, STR, ClassInfo, CompileError, DictT, ListT, ObjT, SetT, TupleT,
                      Var, accept, detach, fits, free_vars, fresh, is_ref, mangle, maybe_ref, resolve, show, unify)
from .vals import (FIELDS, G_FRAME, ITEMS, LEN, FuncInfo, Module, Scope, Template, Val, local_names, stored_names,
                   walk_scope)

ARITH = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.FloorDiv: "floordiv", ast.Mod: "mod",
         ast.BitAnd: "and", ast.BitOr: "orr", ast.BitXor: "eor", ast.LShift: "lsl", ast.RShift: "asr"}
DUNDER = {ast.Add: "__add__", ast.Sub: "__sub__", ast.Mult: "__mul__", ast.FloorDiv: "__floordiv__",
          ast.Mod: "__mod__", ast.Lt: "__lt__", ast.LtE: "__le__", ast.Gt: "__gt__", ast.GtE: "__ge__"}
CONDS = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}
SET_OPS = {ast.BitOr: 0, ast.BitAnd: 1, ast.Sub: 2, ast.BitXor: 3}
INVERT = {"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "gt": "le", "le": "gt", "lo": "hs", "hs": "lo"}
# Float comparisons: "f" + the ARM condition to test after fcmp. The opposite
# of "less than" is not "greater or equal" here: both are false for a NaN.
FCONDS = {ast.Eq: "feq", ast.NotEq: "fne", ast.Lt: "fmi", ast.LtE: "fls", ast.Gt: "fgt", ast.GtE: "fge"}
INVERT.update({"feq": "fne", "fne": "feq", "fmi": "fpl", "fpl": "fmi", "fls": "fhi", "fhi": "fls",
               "fgt": "fle", "fle": "fgt", "fge": "flt", "flt": "fge"})
FLOAT_OPS = {ast.Add: "fadd", ast.Sub: "fsub", ast.Mult: "fmul", ast.Div: "fdiv"}
NUMBER = (INT, BOOL, FLOAT)
INTRINSICS = {"__load64": 8, "__load32": 4, "__load8": 1, "__store64": 8, "__store32": 4, "__store8": 1,
              "__syscall": 0, "__addr": 0, "__exc": 0, "__call1": 0, "__call2": 0, "__umul": 0, "__unwind": 0,
              "__c": 0, "__cd": 0, "__dc": 0, "__dd": 0, "__feq": 0, "__flt": 0, "__ranges": 0,
              # for system modules (vals.Module.system), which are typed: floats in memory, C strings,
              # the address of one of the module's own functions as C calls it, of a name another
              # library defines, and a C call with any mix of arguments
              "__loadf": 8, "__storef": 8, "__cstr": 0, "__fn": 0, "__job": 0, "__extern": 0, "__call": 0}
RANGES = {}     # tables for __ranges, made once per run of the compiler


def unicode_ranges(kind):
    """Where str.isalpha / isdigit / isalnum is true beyond ASCII, as a string
    of (first, last) code point pairs. Asking this Python makes compiled
    programs agree with it exactly."""
    if kind not in RANGES:
        test = {"alpha": str.isalpha, "digit": str.isdigit, "alnum": str.isalnum,
                "printable": str.isprintable}[kind]
        out, start = [], None
        for c in range(128, 0x110000):
            hit = not 0xD800 <= c <= 0xDFFF and test(chr(c))
            if hit and start is None:
                start = c
            elif not hit and start is not None:
                out.append(chr(start) + chr(c - 1))
                start = None
        if start is not None:
            out.append(chr(start) + chr(0x10FFFF))
        RANGES[kind] = "".join(out)
    return RANGES[kind]
EXCEPTIONS = [("Exception", None), ("ArithmeticError", "Exception"), ("ZeroDivisionError", "ArithmeticError"),
              ("OverflowError", "ArithmeticError"), ("LookupError", "Exception"), ("IndexError", "LookupError"),
              ("KeyError", "LookupError"), ("ValueError", "Exception"), ("TypeError", "Exception"),
              ("AttributeError", "Exception"), ("AssertionError", "Exception"), ("RuntimeError", "Exception"),
              ("NotImplementedError", "RuntimeError"), ("RecursionError", "RuntimeError"), ("StopIteration", "Exception"), ("EOFError", "Exception"),
              ("MemoryError", "Exception"),
              ("OSError", "Exception"), ("FileNotFoundError", "OSError"), ("FileExistsError", "OSError"),
              ("PermissionError", "OSError"), ("IsADirectoryError", "OSError"), ("NotADirectoryError", "OSError")]


def is_none(node):
    return isinstance(node, ast.Constant) and node.value is None


# Runtime functions the host calls through entry points of their own: (name, parameters).
HOST_ENTRIES = (("str_new", 1), ("list_new", 2), ("record_new", 2), ("dict_list", 2), ("host_lens", 1),
                ("host_flat", 2), ("host_split", 2), ("host_zip", 3), ("host_column", 3), ("host_dict_flat", 2))


def spec_name(spec):
    """'list[int]', 'dict[str, float]' ...: how a type that crosses to the host is written."""
    if isinstance(spec, str):
        return spec
    parts = spec[1:3] if spec[0] == "dict" else spec[1:]
    return f"{spec[0]}[{', '.join(spec_name(s) for s in parts)}]"


def bound_names(node):
    """Every name that a function, or a function inside it, assigns, deletes or otherwise binds."""
    names = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            names.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not node:
            names.add(n.name)
        elif isinstance(n, ast.alias):
            names.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            names.update(n.names)
        elif isinstance(n, (ast.ExceptHandler, MatchAs, MatchStar)) and n.name:
            names.add(n.name)
        elif isinstance(n, MatchMapping) and n.rest:
            names.add(n.rest)
    return names


class Lowerer(GenMixin, DataMixin, ClassMixin, ModuleMixin, FnMixin, MatchMixin, KernelMixin, ProvenMixin):
    def __init__(self, source, path, rt_tree, leak_check=False, shared=False, fast=None):
        self.rt_tree = rt_tree
        self.leak_check = leak_check
        # Matrix products written as loops go to Accelerate (kernels.py), unless the floats must be
        # Python's to the last bit: `party --exact`, or PARTY_EXACT=1 for what is compiled inside Python.
        self.fast = not os.environ.get("PARTY_EXACT") if fast is None else fast
        self.accelerate = False     # ... and one did: the program must be linked with it
        self.cstrings = {}          # system modules: text -> label of its bytes, ending in zero
        self.entries_wanted = set() # ... functions whose entry point's address was taken
        self.proven = {}            # id of a subscript whose index is known to be in range -> where its items are (kernels.py)
        self.shared = shared        # building a library for a Python host, not a program
        self.exports = {}           # shared: function name -> how the host calls it
        self.skipped = {}           # shared: function name -> why it is not exported
        self.rt_funcs, self.rt_consts, self.rt_globals = {}, {}, {}
        self.builtin_classes = {}   # the exception classes every module sees
        name = os.path.splitext(os.path.basename(path))[0] if shared else "__main__"
        self.main = Module(name, path, source, self.builtin_classes, main=True)
        self.modules = {name: self.main}
        self.cur = self.main        # the module whose code is being lowered
        self.flags = []             # "this module has run" globals
        self.used_classes = []      # classes that need a class record
        self.strings = {}           # literal -> label
        self.fconsts = {}           # registers that hold a float constant -> its value
        self.descs = {}             # type descriptor tables: key -> [label, words]
        self.functions = []         # finished ir.Functions
        self.s = None
        self.nlabels = 0
        self.guard_of = {}          # id of a Val -> (the Val, the check that it is not None)
        self.stubs = set()          # runtime functions that generated checks jump to

    # Names are looked up in the module that the code being lowered is from.
    funcs = property(lambda self: self.cur.funcs)
    classes = property(lambda self: self.cur.classes)
    globals = property(lambda self: self.cur.globals)
    lines = property(lambda self: self.cur.lines)
    filename = property(lambda self: self.cur.filename)

    # ---- driver ---------------------------------------------------------

    def run(self):
        self.declare_runtime()
        for name, base in EXCEPTIONS:
            cls = self.builtin_classes[name] = ClassInfo(name, self.builtin_classes.get(base))
            cls.exception = True
            cls.fields = {"_msg": STR}
        self.lower_module(self.main)
        if self.shared:
            self.lower_exports()
        self.settle_generators()
        done = 0
        while True:
            while done < len(self.functions):
                self.finalize(self.functions[done])
                done += 1
            missing = [name for name in sorted(self.stubs) if self.rt_funcs[name].state == "new"]
            for name in missing:
                self.demand(self.rt_funcs[name])
            if not missing:
                return

    def declare_runtime(self):
        values, mutable = {}, set()
        for st in self.rt_tree.body:
            if isinstance(st, ast.FunctionDef):
                params = [(a.arg, INT) for a in st.args.args]
                self.rt_funcs[st.name] = FuncInfo(st, params, Var(), "_rt_" + st.name, rt=True)
                for n in walk_scope(st.body):
                    if isinstance(n, ast.Global):
                        mutable.update(n.names)
            elif isinstance(st, ast.Assign):
                values[st.targets[0].id] = st.value.value
        for name, value in values.items():
            (self.rt_globals if name in mutable else self.rt_consts)[name] = value
        if self.shared:
            self.rt_consts["HOSTED"] = 1

    def template(self, node, cls=None):
        a = node.args
        if node.decorator_list:
            raise CompileError("decorators are not supported", node)
        if a.kwarg or a.kwonlyargs:
            raise CompileError("**kwargs and keyword-only parameters are not supported", node)
        args = a.posonlyargs + a.args
        if len(args) + (1 if a.vararg else 0) > ir.MOST_PARAMS:
            raise CompileError(f"functions can take at most {ir.MOST_PARAMS} parameters", node)
        # def f[T](x: T): an annotation that names a type parameter says nothing about the type
        open_names = {tp.name for tp in getattr(node, "type_params", [])} | getattr(self, "class_type_params", set())

        def is_open(annotation):
            return bool(open_names & {x.id for x in ast.walk(annotation) if isinstance(x, ast.Name)})

        params = []
        for p in args:
            typ = self.annotation(p.annotation) if p.annotation and not is_open(p.annotation) else None
            if typ is NONE:
                raise CompileError(f"parameter '{p.arg}' cannot be None", p)
            params.append((p.arg, typ))
        if cls is not None:
            if not params:
                raise CompileError("methods need a self parameter", node)
            params[0] = (params[0][0], ObjT(cls, fixed=True))
        defaults = {p.arg: d for p, d in zip(args[len(args) - len(a.defaults):], a.defaults)}
        for d in defaults.values():
            if not (isinstance(d, ast.Constant) or (isinstance(d, ast.UnaryOp) and isinstance(d.operand, ast.Constant))):
                raise CompileError("default values must be literals", d)
        gen = is_generator(node)    # what it returns is a generator then, whatever the annotation says
        ret = self.annotation(node.returns) if node.returns is not None and not gen and not is_open(node.returns) \
            else None
        if a.vararg:    # *args: one more parameter, a tuple of whatever each call passes
            params.append((a.vararg.arg, None))
        tmpl = Template(node, params, ret, defaults, cls)
        tmpl.module = self.cur
        tmpl.vararg = bool(a.vararg)
        tmpl.gen = gen
        return tmpl

    def annotation(self, node):
        if isinstance(node, ast.Constant) and node.value is None:
            return NONE
        alias = self.alias_annotation(node)     # type Pair = tuple[int, int]
        if alias is not None:
            return self.annotation(alias)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in self.classes:
            return ObjT(self.classes[node.value], fixed=True)
        if isinstance(node, ast.Name):
            if node.id in ("int", "bool", "str", "float"):
                return {"int": INT, "bool": BOOL, "str": STR, "float": FLOAT}[node.id]
            if node.id in self.classes:
                return ObjT(self.classes[node.id], fixed=True)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            args = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            if node.value.id == "list" and len(args) == 1:
                return ListT(self.annotation(args[0]))
            if node.value.id == "set" and len(args) == 1:
                return SetT(self.annotation(args[0]))
            if node.value.id == "dict" and len(args) == 2:
                return DictT(self.annotation(args[0]), self.annotation(args[1]))
            if node.value.id == "tuple":
                return TupleT([self.annotation(a) for a in args])
        raise CompileError("unsupported type annotation", node)

    def instance(self, tmpl, types, n):
        """The compiled version of a function for these argument types."""
        name = tmpl.name
        final = []
        for (pname, annotated), t in zip(tmpl.params, types):
            if annotated is not None:
                if not accept(annotated, t):
                    raise CompileError(
                        f"parameter '{pname}' of {name}() is {show(annotated)} but got {show(t)}", n)
                final.append(annotated)
            elif resolve(t) is NONE:
                raise CompileError(f"cannot pass a missing value as '{pname}' of {name}()", n)
            else:
                final.append(detach(t))
        for info in tmpl.instances:
            if all(fits(ptype, t) for (_, ptype), t in zip(info.params, final)):
                break
        else:
            owner = mangle(tmpl.cls.name) + "." if tmpl.cls else ""
            suffix = f"__{len(tmpl.instances) + 1}" if tmpl.instances else ""
            params = [(pname, t) for (pname, _), t in zip(tmpl.params, final)]
            symbol = "_py_" + tmpl.module.prefix + owner + mangle(name) + suffix
            taken = self.__dict__.setdefault("symbols", set())
            base, k = symbol, 1
            while symbol in taken:      # two nested defs of one name, in different functions
                k += 1
                symbol = f"{base}$n{k}"
            taken.add(symbol)
            ret = GenT(Var(), Var(), Var()) if tmpl.gen else tmpl.ret or Var()
            info = FuncInfo(tmpl.node, params, ret, symbol, cls=tmpl.cls)
            info.module = tmpl.module
            info.tmpl = tmpl
            info.gen = tmpl.gen
            tmpl.instances.append(info)
        for (_, ptype), t in zip(info.params, final):
            accept(ptype, t)
        return info

    def demand(self, info):
        if info.state == "new":
            self.lower_function(info)

    def lower_function(self, info):
        outer, outer_cur = self.s, self.cur
        self.cur = info.module or self.cur
        info.state = "lowering"
        seeds = {}
        # A variable can be used before the assignment that tells its type
        # (x = None ... x = "text", in a loop). So the body is lowered twice:
        # a dry pass that only collects variable types, then the real one.
        for dry in ([False] if info.rt else [True, False]):
            # A generator function is lowered as the body of its generators
            # (see lower_gen.py): no parameters, the arguments are in the object.
            fn = ir.Function(info.symbol + ("$body" if info.gen else ""), info.name)
            fn.info = info
            if not info.rt and not info.module.system:      # too deep a recursion raises RecursionError (a system module's functions also run on threads, whose stacks are elsewhere)
                fn.stack_check = True
                self.stubs.add("stack_overflow")
            s = self.s = Scope(info, fn, local_names(info.node))
            s.dry, s.seeds = dry, seeds
            if info.gen:
                fn.gen = len(info.params)
                s.ret = fn.new(INT)
            for i, (name, typ) in enumerate(info.params):
                reg = fn.new(typ, name)
                if info.gen:
                    self.emit("load", reg, [self.gen_self()], (G_FRAME + 8 * i, 8))
                else:
                    fn.params.append(reg)
                s.locals[name] = reg
                s.all_locals.append(reg)
            s.exit = self.label()
            if info.gen:
                self.gen_start()
            try:
                self.block(info.node.body)
            except CompileError as e:
                if info.rt and e.in_runtime is None:
                    e.in_runtime = info.name
                info.state = "new"
                self.s, self.cur = outer, outer_cur
                raise
            seeds = {name: reg.type for name, reg in s.locals.items()}
        if isinstance(resolve(info.ret), Var):
            unify(info.ret, NONE)
        self.emit("const", s.ret, extra=0)  # falling off the end
        self.place(s.exit)
        held = [r for r in s.all_locals + s.hidden if maybe_ref(r.type)]
        for reg in held:
            self.emit("decref", srcs=[reg])
        self.emit("ret", srcs=[s.ret])
        # Heap-typed locals start out null, so releasing them is always safe.
        given = s.all_locals[:len(info.params)]
        fn.code[0:0] = [ir.Ins("const", r, extra=0) for r in held if r not in given]
        self.functions.append(fn)
        if info.gen:
            self.gen_maker(info)
        info.state = "done"
        self.s, self.cur = outer, outer_cur

    def lower_module(self, mod):
        """Declare what a module defines, then lower its top-level code into
        a function: _main for the program, an init function for an import."""
        outer, outer_cur = self.s, self.cur
        self.cur = mod
        mod.state = "lowering"
        try:
            self.lower_module_body(mod)
        except CompileError as e:
            mod.state = "new"
            raise
        finally:
            self.s, self.cur = outer, outer_cur
        mod.state = "done"

    def lower_module_body(self, mod):
        shared = set()
        for st in mod.tree.body:
            if isinstance(st, ast.ClassDef):
                self.declare_class(st)
            elif isinstance(st, ast.FunctionDef):
                self.funcs[st.name] = self.template(st)
            elif isinstance(st, TypeAlias):
                self.stmt_TypeAlias(st)     # the annotations of the functions below may use it
            elif isinstance(st, (ast.Import, ast.ImportFrom)):
                self.bind_import(st)    # classes and functions below may refer to what it brings in
            for lam in ast.walk(st):    # a module-level lambda reads module variables from memory
                if isinstance(lam, ast.Lambda):
                    shared.update(n.id for n in ast.walk(lam) if isinstance(n, ast.Name))
            if not isinstance(st, (ast.FunctionDef, ast.ClassDef)):
                shared.update(lazy_genexp_names(st))    # ... and so does a generator made by (x for x in ...)
            if isinstance(st, (ast.FunctionDef, ast.ClassDef)):
                for n in ast.walk(st):
                    if isinstance(n, ast.Name):
                        shared.add(n.id)
                    elif isinstance(n, ast.Global):
                        shared.update(n.names)
        body = [st for st in mod.tree.body if not isinstance(st, (ast.FunctionDef, ast.ClassDef))]
        # In the program itself, module-level variables that no function
        # mentions can live in registers; all others are globals in memory.
        private = stored_names(body) - shared if mod.main else set()
        seeds = {}
        for dry in (True, False):   # see lower_function
            program = mod.main and not self.shared      # in a library even the main file is only imported
            fn = ir.Function("_main" if program else "_pyinit_" + mod.prefix, f"<module {mod.name}>",
                             exported=program)
            s = self.s = Scope(None, fn, set(private))
            s.dry, s.seeds = dry, seeds
            if program:
                fn.stack_mark = 7 << 20     # of the main thread's 8 MB
            if program:             # keep what the system passed in, for sys.argv and os.environ
                for name in ("argc", "argv", "envp"):
                    fn.params.append(fn.new(INT, name))
                    self.emit("storeg", srcs=[fn.params[-1]], extra="_rtg_" + name)
            self.block(body)
            seeds = {name: reg.type for name, reg in s.locals.items()}
        files = self.modules.get("_io")
        if program and files is not None and files.state == "done":
            # files the program left open still hold text to write
            ready, skip = self.new(INT), self.label()
            self.emit("loadg", ready, extra="_pyg_" + files.prefix + "$ready")
            self.emit("bri", srcs=[ready], extra=("eq", 0, skip))
            self.release(self.call_template(files.funcs["close_all"], [], None))
            self.place(skip)
        held = [r for r in s.all_locals + s.hidden if maybe_ref(r.type)]
        if not program or self.leak_check:
            for reg in held:
                self.emit("decref", srcs=[reg])
        if program and self.leak_check:
            for m in self.modules.values():
                for name, typ in m.globals.items():
                    if maybe_ref(typ):
                        reg = fn.new(typ)
                        self.emit("loadg", reg, extra=self.global_sym(name, m))
                        self.emit("decref", srcs=[reg])
        fn.code[0:0] = [ir.Ins("const", r, extra=0) for r in held]
        if program:
            self.rt("flush")
            if self.leak_check:
                self.rt("leak_report")
        self.emit("const", s.ret, extra=0)
        self.emit("ret", srcs=[s.ret])
        self.functions.append(fn)

    # ---- shared libraries -----------------------------------------------
    # With --shared the output is a library that a Python program loads
    # (party/accel.py). The host calls entry points, never the compiled
    # functions themselves.

    def crossing(self, typ, into, top=True):
        """How values of a type travel between the host and compiled code:
        "int", "bool", "float", "str", "none", ["list", item], ["dict", key,
        value, entry point that builds one] or ["tuple", field, ...]. A
        CompileError says why a type cannot cross, if there is more to say
        than its name. `into` is True for a parameter, False for a result."""
        t = resolve(typ)
        if t in (INT, BOOL, STR, FLOAT):
            return t.name
        if t is NONE or (isinstance(t, Var) and t.nullable):
            if into:
                raise CompileError("" if top else "a value that is always None cannot be passed in")
            return "none"
        if isinstance(t, Var):
            if top:
                raise CompileError("")
            return "int"    # the item type of a container nothing was ever put in: it is always empty
        if isinstance(t, ListT):
            return ["list", self.crossing(t.elem, into, False)]
        if isinstance(t, DictT):
            self.check_keys(t.key, None)
            spec = ["dict", self.crossing(t.key, into, False), self.crossing(t.val, into, False), None]
            if into:
                spec[3] = self.dict_entry(t)[1:]
            return spec
        if isinstance(t, TupleT):
            if len(t.elems) > 60:
                raise CompileError("tuples of more than 60 items are not supported")
            return ["tuple"] + [self.crossing(e, into, False) for e in t.elems]
        raise CompileError("" if top else f"a {show(t)} cannot cross between Python and compiled code")

    def dict_entry(self, t):
        """Symbol of the entry point through which the host builds dicts of
        this type: what the runtime needs to hash the keys is added there."""
        made = self.__dict__.setdefault("dict_entries", {})
        key = show(t)
        if key not in made:
            made[key] = f"_pyx__dict_{len(made)}"
            flags = (1 if is_ref(t.key) else 0) + (2 if is_ref(t.val) else 0)
            self.entry(made[key], self.rt_symbol("host_dict"), 3,
                       more=lambda: [self.desc(t.key), self.const(flags)])
        return made[key]

    def lower_exports(self):
        mod = self.cur = self.main
        self.entry("_pyx__init", "_pyinit_", 0)
        # what the host needs to build and take apart strings and containers, and to read errors
        for name, nparams in HOST_ENTRIES:
            self.entry("_pyx__" + name.replace("host_", ""), self.rt_symbol(name), nparams)
        self.entry("_pyx__error_message", self.rt_symbol("host_error_message"), 0)
        for name in ("decref", "host_error_class", "host_error_clear"):
            self.rt_symbol(name)
        compiled = []
        for name, tmpl in list(mod.funcs.items()):
            if name.startswith("_") or tmpl.module is not mod:
                continue
            try:
                compiled.append((name, tmpl, self.exportable(tmpl)))
            except CompileError as e:
                self.skipped[name] = f"line {e.lineno}: {e}"
        # Only now is every type final: what a function returns can depend on code lowered after it.
        for name, tmpl, info in compiled:
            try:
                self.export(name, tmpl, info)
            except CompileError as e:
                self.skipped[name] = f"line {e.lineno}: {e}"

    def rt_symbol(self, name):
        self.demand(self.rt_funcs[name])
        return self.rt_funcs[name].symbol

    def exportable(self, tmpl):
        """Compile a function for the parameter types it declares (a
        parameter without an annotation is an int)."""
        types = [annotated if annotated is not None else INT for _, annotated in tmpl.params]
        for (pname, _), typ in zip(tmpl.params, types):
            try:
                self.crossing(typ, True)
            except CompileError as e:
                detail = f": {e}" if str(e) else ""
                raise CompileError(f"parameter '{pname}' is {show(typ)}, which cannot be passed in from Python "
                                   f"yet{detail}", tmpl.node)
        info = self.instance(tmpl, types, tmpl.node)
        self.demand(info)
        return info

    def export(self, name, tmpl, info):
        types = [typ for _, typ in info.params]
        specs = [self.crossing(typ, True) for typ in types]
        try:
            ret = self.crossing(info.ret, False)
        except CompileError as e:
            detail = f": {e}" if str(e) else ""
            raise CompileError(f"the result is {show(info.ret)}, which cannot be passed back to Python "
                               f"yet{detail}", tmpl.node)
        symbol = "_pyx_" + mangle(name)
        # If the call fails, the function never got to release its arguments.
        # The entry point does it instead, for the parameters that still hold
        # what was passed in, which is certain only if nothing assigns to them.
        changed = bound_names(tmpl.node)
        release = [i for i, ((pname, _), typ) in enumerate(zip(tmpl.params, types))
                   if is_ref(typ) and pname not in changed]
        self.entry(symbol, info.symbol, len(types), release=release)
        defaults = [ast.literal_eval(tmpl.defaults[pname]) for pname, _ in tmpl.params if pname in tmpl.defaults]
        self.exports[name] = {"symbol": symbol[1:], "params": [pname for pname, _ in tmpl.params],
                              "types": [spec_name(s) for s in specs], "ret": spec_name(ret),
                              "specs": specs, "rspec": ret, "defaults": defaults}

    def entry(self, symbol, target, nparams, more=None, release=()):
        """An entry point for the host. It runs `target`; an exception that
        would otherwise end the process is recorded for the host instead.
        `more` makes arguments to pass after the host's own; `release` lists
        the parameters to drop a reference to when the call fails."""
        outer = self.s
        fn = ir.Function(symbol, symbol[1:], exported=True)
        fn.stack_mark = 1 << 20     # the host's thread may not have much more
        s = self.s = Scope(None, fn, set())
        for _ in range(nparams):
            fn.params.append(fn.new(INT))
        failed, done = self.label(), self.label()
        self.emit("tryenter", srcs=[self.rt("try_push")], extra=failed)
        result = self.new(INT)
        self.emit("call", result, fn.params + (more() if more else []), target)
        self.rt("try_pop", typ=NONE)
        self.emit("mov", s.ret, [result])
        self.emit("jmp", extra=done)
        self.place(failed)
        self.rt("host_error", self.rt("exc_take"), typ=NONE)
        if self.main.system:        # CPython itself calls into such a library: the error has to be one of its own
            self.rt("host_error_python", typ=NONE)
        for i in release:           # a function with `tryenter` keeps its values in memory: they are still there
            self.rt("decref", fn.params[i], typ=NONE)
        self.emit("const", s.ret, extra=0)
        self.place(done)
        self.rt("flush", typ=NONE)      # what was printed must be out before the host prints again
        self.emit("ret", srcs=[s.ret])
        self.functions.append(fn)
        self.s = outer

    def finalize(self, fn):
        """Runs once all types are known: settle the instructions that
        depended on them, then clean up."""
        code = []
        for ins in fn.code:
            if ins.op in ("const", "addr") and isinstance(ins.extra, ir.Lazy):
                ins.extra = ins.extra.fn()
            elif ins.op in ("incref", "decref"):
                if not is_ref(ins.srcs[0].type):
                    continue
            elif ins.op == "tryenter":
                fn.has_try = True
            code.append(ins)
        code = ir.borrow(code)
        for k, ins in enumerate(code):
            if ins.op == "decref":
                self.demand(self.rt_funcs["decref"])
                code[k] = ir.Ins("call", None, ins.srcs, "_rt_decref")
        code = ir.optimize(code)
        if fn.info is not None and not fn.info.rt:      # the runtime writes these words itself: its loops are left as they are
            code = ir.hoist(fn, code, self.label, lambda r: isinstance(r, ir.VReg) and isinstance(resolve(r.type), ListT),
                            (LEN, 8), (ITEMS, 8))
        fn.code = code
        if fn.info is not None and not fn.info.rt:
            owner = fn.info.cls.name + "." if fn.info.cls else ""
            args = ", ".join(show(t) for _, t in fn.info.params)
            fn.name = f"{owner}{fn.info.name}({args}) -> {show(fn.info.ret)}"
            if fn.gen is not None:
                fn.name += ": the body, run once for every value"

    def desc_label(self, t):
        """Label of the descriptor table that tells the runtime how to print,
        compare and hash values of this type."""
        t = resolve(t)
        key = show(t)
        if key in self.descs:
            return self.descs[key][0]
        entry = self.descs[key] = [f"Ldesc{len(self.descs)}", None]
        if isinstance(t, ListT):
            entry[1] = [4, self.desc_label(t.elem)]
        elif isinstance(t, SetT):
            entry[1] = [9, self.desc_label(t.elem)]
        elif isinstance(t, DictT):
            entry[1] = [5, self.desc_label(t.key), self.desc_label(t.val)]
        elif isinstance(t, TupleT):
            entry[1] = [6, len(t.elems)] + [self.desc_label(e) for e in t.elems]
        elif isinstance(t, ObjT):
            entry[1] = [7]
        elif isinstance(t, FnT):
            raise CompileError(f"a function ({t.tmpl.name}) cannot be printed, compared or used as a key")
        elif isinstance(t, GenT):
            raise CompileError("a generator cannot be printed, compared or used as a key")
        elif t is FLOAT:
            entry[1] = [8]
        elif t is INT or (isinstance(t, Var) and not t.nullable):
            entry[1] = [0]
        else:
            entry[1] = [1 if t is BOOL else 2 if t is STR else 3]
        return entry[0]

    def records(self):
        """Read-only tables for the data section: [(label, comment, words)]."""
        out = [(label, key, words) for key, (label, words) in self.descs.items()]
        for cls in self.used_classes:
            words = [self.string(cls.name), cls.base.label if cls.base else 0, 1 if cls.exception else 0]
            for special in ("__str__", "__repr__", "__eq__"):
                words.append(cls.special[special].symbol if special in cls.special else 0)
            for slot in sorted(cls.slots.values(), key=lambda slot: slot.index):
                words.append(cls.vtable[slot.index].symbol if slot.index in cls.vtable else 0)
            out.append((cls.label, "class " + cls.name, words))
        return out

    # ---- emit helpers ---------------------------------------------------

    def new(self, typ, name=None):
        return self.s.fn.new(typ, name)

    def emit(self, op, dst=None, srcs=(), extra=None):
        if op in ir.CHECKED:
            self.stubs.add("overflow")
        elif op == "nonnull":
            self.stubs.add("none_" + extra)
        self.s.fn.code.append(ir.Ins(op, dst, srcs, extra))

    def label(self):
        self.nlabels += 1
        return f"L{self.nlabels}"

    def place(self, label):
        self.emit("label", extra=label)

    def const(self, value, typ=INT):
        reg = self.new(typ)
        self.emit("const", reg, extra=value)
        return reg

    def int_val(self, value):
        return Val(self.const(value), INT, const=value)

    def none_val(self):
        return Val(self.const(0, NONE), NONE)

    def load(self, base, offset, size=8):
        reg = self.new(INT)
        self.emit("load", reg, [base], (offset, size))
        return reg

    def rt(self, name, *args, typ=INT):
        """Call a runtime function. It borrows its arguments."""
        info = self.rt_funcs[name]
        self.demand(info)
        reg = self.new(typ)
        self.emit("call", reg, args, info.symbol)
        return reg

    def string(self, text, node=None):
        if any(0xD800 <= ord(c) <= 0xDFFF for c in text):
            raise CompileError("string literals cannot contain lone surrogates", node)
        return self.strings.setdefault(text, f"Lstr{len(self.strings)}")

    def str_lit(self, text, node=None):
        reg = self.new(STR)
        self.emit("addr", reg, extra=self.string(text, node))
        return reg

    def desc(self, typ):
        reg = self.new(INT)
        self.emit("addr", reg, extra=ir.Lazy(lambda: self.desc_label(typ)))
        return reg

    def lazy(self, fn):
        return self.const(ir.Lazy(fn))

    def kind(self, elem):
        """What a list has to know about its items: 2 if they are heap objects."""
        return self.lazy(lambda: 2 if is_ref(elem) else 1)

    def throw_new(self, cls_name, msg, node):
        """Raise a built-in exception from generated code."""
        where = self.str_lit(f" ({self.filename}, line {node.lineno})")
        self.rt("raise_new", self.cls_addr(self.classes[cls_name]), self.str_lit(msg), where, typ=NONE)

    def global_sym(self, name, mod=None):
        return "_pyg_" + (mod or self.cur).prefix + mangle(name)

    def load_global(self, mod, name):
        typ = mod.globals[name]
        reg = self.new(typ)
        self.emit("loadg", reg, extra=self.global_sym(name, mod))
        val = Val(reg, typ)
        if maybe_ref(typ):
            self.own(val)
            val.owned = True
        return val

    def own(self, v):
        """Register holding a reference the consumer now owns."""
        if not v.owned and maybe_ref(v.type):
            self.emit("incref", srcs=[v.reg])
        return v.reg

    def release(self, v):
        if v.owned and maybe_ref(v.type):
            self.emit("decref", srcs=[v.reg])

    def not_none(self, v, kind="type"):
        """Using None as a string or container raises, like in Python."""
        self.emit("nonnull", srcs=[v.reg], extra=kind)
        self.guard_of[id(v)] = (v, self.s.fn.code[-1])      # for element(), see there

    def known(self, v, node):
        t = resolve(v.type)
        if isinstance(t, Var):
            what = "this is always None here" if t.nullable else "cannot infer the type of this expression yet"
            raise CompileError(f"{what}; add a type annotation", node)
        return t

    def numeric(self, v, node, what="an int"):
        t = resolve(v.type)
        if isinstance(t, Var):
            if not unify(t, INT):
                raise CompileError(f"expected {what} here, got None", node)
        elif t is not INT and t is not BOOL:
            raise CompileError(f"expected {what} here, got {show(t)}", node)
        return v

    def int_reg(self, node):
        return self.numeric(self.expr(node), node).reg

    def float_val(self, value):
        v = Val(self.const(struct.unpack("<q", struct.pack("<d", value))[0], FLOAT), FLOAT)
        self.fconsts[v.reg] = value
        return v

    def float_const(self, v):
        """The value of v if it is a number known at compile time, as a float."""
        t = resolve(v.type)
        if t is FLOAT:
            return self.fconsts.get(v.reg)
        if (t is INT or t is BOOL) and v.const is not None:
            return float(v.const)
        return None

    def as_float(self, v, node):
        """v as a float register; an int is converted."""
        t = resolve(v.type)
        if isinstance(t, Var) and unify(t, FLOAT):
            t = FLOAT
        if t is FLOAT:
            return v.reg
        if t is not INT and t is not BOOL:
            raise CompileError(f"expected a number here, got {show(t)}", node)
        reg = self.new(FLOAT)
        self.emit("itof", reg, [v.reg])
        return reg

    def prelude_module(self, node):
        mod = self.find_module("_float", node)
        if mod.state == "new":
            self.lower_module(mod)
        return mod

    def prelude(self, name, vals, node):
        """Call a helper written in Python, from party/lib/_float.py."""
        return self.call_template(self.prelude_module(node).funcs[name], vals, node)

    def cset(self, dst, cond, a, b):
        if len(cond) == 3:
            self.emit("fcset", dst, [a, b], cond[1:])
        elif isinstance(b, int):
            self.emit("cseti", dst, [a], (cond, b))
        else:
            self.emit("cset", dst, [a, b], cond)

    def branch(self, cond, a, b, label):
        if len(cond) == 3:      # a float comparison
            self.emit("fbr", srcs=[a, b], extra=(cond[1:], label))
        elif isinstance(b, int):
            self.emit("bri", srcs=[a], extra=(cond, b, label))
        else:
            self.emit("br", srcs=[a, b], extra=(cond, label))

    def field(self, base, index, typ):
        """Slot `index` of a record, as an owned value."""
        reg = self.new(typ)
        self.emit("load", reg, [base], (FIELDS + 8 * index, 8))
        val = Val(reg, typ)
        self.own(val)
        val.owned = True
        return val

    # ---- variables ------------------------------------------------------

    def assign(self, target, val):
        if isinstance(target, ast.Name):
            self.assign_name(target, val)
        elif isinstance(target, ast.Subscript):
            self.assign_subscript(target, val)
        elif isinstance(target, ast.Attribute):
            self.assign_attr(target, val)
        elif isinstance(target, (ast.Tuple, ast.List)):
            self.unpack(target, val)
        else:
            raise CompileError("cannot assign to this", target)

    def declare_var(self, node, typ):
        """Returns the local's register, or None for a global."""
        name, s = node.id, self.s
        if resolve(typ) is NONE:
            raise CompileError(f"there is no value to store in '{name}'", node)
        if name in s.local_names:
            if name not in s.locals:
                seed = None if name in s.shadowed else s.seeds.get(name)
                s.locals[name] = self.new(seed or Var(), name)
                s.all_locals.append(s.locals[name])
            old = s.locals[name].type
        elif s.rt:
            return None
        else:
            old = self.globals.setdefault(name, Var())
        if not accept(old, typ):
            hint = "variables keep one type"
            if resolve(old) is INT and resolve(typ) is FLOAT:
                hint += "; if it holds fractions, start it as a float, like 0.0"
            raise CompileError(f"'{name}' is {show(old)} and cannot be assigned {show(typ)} ({hint})", node)
        return s.locals[name] if name in s.local_names else None

    def assign_name(self, node, val):
        var = self.declare_var(node, val.type)
        new = self.own(val)
        heap = maybe_ref(val.type)
        if var is not None:
            if heap:
                old = self.new(var.type)
                self.emit("mov", old, [var])
            self.emit("mov", var, [new])
        else:
            sym = "_rtg_" + node.id if self.s.rt else self.global_sym(node.id)
            if heap:
                old = self.new(val.type)
                self.emit("loadg", old, extra=sym)
            self.emit("storeg", srcs=[new], extra=sym)
        if heap:
            self.emit("decref", srcs=[old])

    def shadow(self, names):
        """Give the variables of a comprehension or an except clause
        registers of their own, whatever the names meant before."""
        s, saved = self.s, {}
        for name in names:
            saved[name] = (name in s.local_names, s.locals.pop(name, None), name in s.shadowed)
            s.local_names.add(name)
            s.shadowed.add(name)
        return saved

    def unshadow(self, saved):
        s = self.s
        for name, (was_local, reg, was_shadowed) in saved.items():
            s.locals.pop(name, None)
            if reg is not None:
                s.locals[name] = reg
            if not was_local:
                s.local_names.discard(name)
            if not was_shadowed:
                s.shadowed.discard(name)

    # ---- statements -----------------------------------------------------

    def block(self, stmts):
        for st in stmts:
            if not self.s.rt:
                self.emit("comment", extra=f"{st.lineno}: {self.lines[st.lineno - 1].strip()}")
            method = getattr(self, "stmt_" + type(st).__name__, None)
            if method is None:
                raise CompileError(f"{type(st).__name__} statements are not supported", st)
            try:
                method(st)
            except CompileError as e:
                if e.path is None:
                    e.path = self.cur.path
                if not self.s.dry:  # the real pass reports it, once more is known
                    raise
                # still look inside: assignments there may be what was missing
                for part in ("body", "orelse", "finalbody"):
                    self.block(getattr(st, part, []))
                for handler in getattr(st, "handlers", []):
                    self.block(handler.body)

    def stmt_Expr(self, n):
        if isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            return  # docstring
        self.yield_at = (n.value, False)    # `yield x` may stand here
        self.release(self.expr(n.value))

    def stmt_Pass(self, n):
        pass

    def stmt_Global(self, n):
        if self.s.info is None:
            raise CompileError("'global' at module level has no effect", n)

    def stmt_ClassDef(self, n):
        raise CompileError("classes must be defined at the top level of the module", n)

    def stmt_Assign(self, n):
        target = n.targets[0]
        if (len(n.targets) == 1 and isinstance(target, ast.Tuple) and isinstance(n.value, ast.Tuple)
                and len(target.elts) == len(n.value.elts)
                and not any(isinstance(e, ast.Starred) for e in target.elts + n.value.elts)):
            vals = []
            for value in n.value.elts:  # a, b = b, a: all values are computed before anything is stored
                v = self.expr(value)
                tmp = self.new(v.type)
                self.emit("mov", tmp, [self.own(v)])
                vals.append(Val(tmp, v.type, owned=True))
            for t, v in zip(target.elts, vals):
                self.assign(t, v)
            return
        self.yield_at = (n.value, True)     # x = yield ...
        val = self.expr(n.value)
        for target in n.targets[:-1]:   # a = b = value
            self.assign(target, Val(val.reg, val.type))
        self.assign(n.targets[-1], val)

    def stmt_AugAssign(self, n):
        target, op = n.target, type(n.op)
        if isinstance(target, ast.Name):
            current = self.expr(ast.copy_location(ast.Name(target.id, ast.Load()), target))
            self.yield_at = (n.value, True)     # total += yield total
            if isinstance(resolve(current.type), SetT) and op in SET_OPS:
                # s |= t changes the set itself, so every other name for it sees the change
                t = resolve(current.type)
                result = self.binop(n, op, Val(current.reg, current.type), self.expr(n.value))
                self.rt("set_assign", current.reg, self.own(result), self.desc(t.elem),
                        self.lazy(lambda: 1 if is_ref(t.elem) else 0), typ=NONE)
                self.release(current)
                return
            self.assign_name(target, self.binop(n, op, current, self.expr(n.value)))
        elif isinstance(target, ast.Subscript):
            self.aug_subscript(n)
        elif isinstance(target, ast.Attribute):
            self.aug_attr(n)
        else:
            raise CompileError("cannot assign to this", n)

    def stmt_AnnAssign(self, n):
        if not isinstance(n.target, ast.Name):
            raise CompileError("only names can be annotated", n)
        typ = self.annotation(n.annotation)
        self.declare_var(n.target, typ)
        if n.value is not None:
            self.yield_at = (n.value, True)     # x: str = yield ...
            val = self.expr(n.value)
            if not accept(typ, val.type):
                raise CompileError(f"'{n.target.id}' is annotated {show(typ)} but assigned {show(val.type)}", n)
            self.assign_name(n.target, val)

    def stmt_If(self, n):
        otherwise = self.label()
        self.jump_if(n.test, otherwise, False)
        self.block(n.body)
        if n.orelse:
            end = self.label()
            self.emit("jmp", extra=end)
            self.place(otherwise)
            self.block(n.orelse)
            self.place(end)
        else:
            self.place(otherwise)

    def stmt_While(self, n):
        if n.orelse:
            raise CompileError("while/else is not supported", n)
        top, end = self.label(), self.label()
        self.place(top)
        self.jump_if(n.test, end, False)
        self.s.loops.append((top, end, len(self.s.tries)))
        self.block(n.body)
        self.s.loops.pop()
        self.emit("jmp", extra=top)
        self.place(end)

    def stmt_For(self, n):
        if n.orelse:
            raise CompileError("for/else is not supported", n)
        slow = self.label() if self.fast else None
        if self.fast and self.matrix_loops(n, slow):
            done = self.label()         # the fast way was taken: over the loops
            self.emit("jmp", extra=done)
            self.place(slow)
            self.fast = False           # the loops as written, all the way in
            try:
                self.loop(n.target, n.iter, lambda: self.block(n.body), n)
            finally:
                self.fast = True
            self.place(done)
            return
        if not self.s.rt and not any(isinstance(x, (ast.For, ast.While)) for st in n.body for x in ast.walk(st)) \
                and self.proven_loop(n):
            return
        self.loop(n.target, n.iter, lambda: self.block(n.body), n)

    def loop(self, target, it, body, n):
        """A for loop or one `for` of a comprehension; body() emits what it runs."""
        if isinstance(it, ast.Tuple):   # for x in (a, b, c): walk it like a list
            it = ast.copy_location(ast.List(it.elts, ast.Load()), it)
        builtin = None
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id not in self.funcs:
            builtin = it.func.id
        if builtin == "range":
            self.loop_range(target, it, body, n)
        elif builtin == "enumerate" and not it.keywords and 1 <= len(it.args) <= 2:
            if not (isinstance(target, ast.Tuple) and len(target.elts) == 2):
                raise CompileError("enumerate() needs two loop variables", n)
            start = self.int_reg(it.args[1]) if len(it.args) == 2 else self.const(0)
            self.loop_each(target.elts[1], it.args[0], body, target.elts[0], start)
        else:
            self.loop_each(target, it, body)

    def loop_range(self, target, it, body, n):
        args = it.args
        if it.keywords or not 1 <= len(args) <= 3:
            raise CompileError("range() takes one to three positional arguments", n)
        counter = self.new(INT)
        self.emit("mov", counter, [self.const(0) if len(args) == 1 else self.int_reg(args[0])])
        stop_node = args[0] if len(args) == 1 else args[1]
        stop_val = self.numeric(self.expr(stop_node), stop_node)
        step_val = self.numeric(self.expr(args[2]), args[2]) if len(args) == 3 else self.int_val(1)
        if stop_val.const is not None and 0 <= stop_val.const <= 4095:
            stop = stop_val.const
        else:
            stop = self.new(INT)  # the bounds are evaluated once
            self.emit("mov", stop, [stop_val.reg])
        step = step_val.const
        top, cont, end = self.label(), self.label(), self.label()
        if step is None:  # only known at run time: the direction is checked on every round
            step, nonzero = self.new(INT), self.label()
            self.emit("mov", step, [step_val.reg])
            self.emit("bri", srcs=[step], extra=("ne", 0, nonzero))
            self.throw_new("ValueError", "range() arg 3 must not be zero", n)
            self.place(nonzero)
            self.place(top)
            down, start = self.label(), self.label()
            self.emit("bri", srcs=[step], extra=("lt", 0, down))
            self.branch("ge", counter, stop, end)
            self.emit("jmp", extra=start)
            self.place(down)
            self.branch("le", counter, stop, end)
            self.place(start)
        elif step == 0:
            raise CompileError("range() arg 3 must not be zero", n)
        else:
            self.place(top)
            self.branch("ge" if step > 0 else "le", counter, stop, end)
        self.assign(target, Val(counter, INT))
        self.loop_body(body, cont, end)
        if isinstance(step, int) and abs(step) <= 4095:
            self.emit("addi" if step > 0 else "subi", counter, [counter], abs(step))
        else:
            self.emit("add", counter, [counter, self.const(step) if isinstance(step, int) else step])
        self.emit("jmp", extra=top)
        self.place(end)

    def loop_each(self, target, it, body, count_target=None, count_start=None):
        v = self.expr(it)
        t = self.known(v, it)
        if isinstance(t, ObjT) and t.cls.find("__iter__"):  # __iter__ gives the list to walk
            v = self.invoke(v, "__iter__", [], it)
            t = self.known(v, it)
        if isinstance(t, TupleT):           # a tuple whose items have one type: as a list
            v = self.listed(v, it)
            t = resolve(v.type)
        if isinstance(t, (DictT, SetT)):    # a dict or set is walked through a snapshot of its keys
            keys = self.rt("dict_list", v.reg, self.const(0), typ=ListT(t.key if isinstance(t, DictT) else t.elem))
            self.release(v)
            v = Val(keys, keys.type, owned=True)
            t = keys.type
        if isinstance(t, GenT):
            return self.loop_gen(target, v, t, body, count_target, count_start)
        if t is not STR and not isinstance(t, ListT):
            raise CompileError(f"cannot iterate over {show(t)}", it)
        self.not_none(v)
        held = self.new(v.type)     # the loop keeps its own reference to the sequence
        self.s.hidden.append(held)
        self.emit("mov", held, [self.own(v)])
        i = self.new(INT)
        self.emit("const", i, extra=0)
        if count_target is not None:
            count = self.new(INT)
            self.emit("mov", count, [count_start])
        top, cont, end = self.label(), self.label(), self.label()
        self.place(top)
        self.emit("br", srcs=[i, self.load(held, LEN)], extra=("ge", end))
        if t is STR:
            item = Val(self.rt("str_index", held, i, typ=STR), STR, owned=True)
        else:
            reg = self.new(t.elem)
            self.emit("loadidx", reg, [self.load(held, ITEMS), i])
            item = Val(reg, t.elem)
            self.own(item)
            item.owned = True
        if count_target is not None:
            self.assign(count_target, Val(count, INT))
        self.assign(target, item)
        self.loop_body(body, cont, end)
        self.emit("addi", i, [i], 1)
        if count_target is not None:
            self.emit("addi", count, [count], 1)
        self.emit("jmp", extra=top)
        self.place(end)
        self.emit("decref", srcs=[held])
        self.emit("const", held, extra=0)

    def loop_body(self, body, cont, end):
        self.s.loops.append((cont, end, len(self.s.tries)))
        body()
        self.s.loops.pop()
        self.place(cont)

    def stmt_Break(self, n):
        if not self.s.loops:
            raise CompileError("'break' outside loop", n)
        self.leave_tries(self.s.loops[-1][2])
        self.emit("jmp", extra=self.s.loops[-1][1])

    def stmt_Continue(self, n):
        if not self.s.loops:
            raise CompileError("'continue' outside loop", n)
        self.leave_tries(self.s.loops[-1][2])
        self.emit("jmp", extra=self.s.loops[-1][0])

    def stmt_Return(self, n):
        s = self.s
        if s.info is None:
            raise CompileError("'return' outside function", n)
        if s.info.gen:
            return self.gen_return(n)
        val = self.expr(n.value) if n.value is not None else Val(self.const(0), Var(nullable=True))
        if not accept(s.info.ret, val.type):
            raise CompileError(
                f"{s.info.name}() returns {show(s.info.ret)} but this returns {show(val.type)}", n)
        self.emit("mov", s.ret, [self.own(val)])
        self.leave_tries(0)
        self.emit("jmp", extra=s.exit)

    def stmt_Assert(self, n):
        ok = self.label()
        self.jump_if(n.test, ok, True)
        msg = n.msg.value if isinstance(n.msg, ast.Constant) and isinstance(n.msg.value, str) else ""
        self.throw_new("AssertionError", msg, n)
        self.place(ok)

    def stmt_Delete(self, n):
        for target in n.targets:
            if not isinstance(target, ast.Subscript):
                raise CompileError("only `del container[key]` is supported", n)
            self.delete_item(target)

    # ---- conditions -----------------------------------------------------

    def truth(self, v, node):
        """Register that is non-zero iff v is truthy. Consumes v."""
        t = resolve(v.type)
        if t is NONE or (isinstance(t, Var) and t.nullable):
            self.release(v)
            return self.const(0)
        t = self.known(v, node)
        if t is INT or t is BOOL:
            return v.reg
        reg = self.new(INT)
        if t is FLOAT:                  # true unless zero (a NaN is true)
            self.emit("fcset", reg, [v.reg, self.float_val(0.0).reg], "ne")
            return reg
        if isinstance(t, (ObjT, GenT)):     # an instance or a generator is true unless it is None
            self.emit("mov", reg, [v.reg])
        else:                           # a string or container is true if it is not empty
            skip = self.label()
            self.emit("const", reg, extra=0)
            self.emit("bri", srcs=[v.reg], extra=("eq", 0, skip))
            self.emit("load", reg, [v.reg], (LEN, 8))
            self.place(skip)
        self.release(v)
        return reg

    def jump_if(self, n, label, when):
        """Jump to label if n is truthy (when=True) or falsy (when=False)."""
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            self.jump_if(n.operand, label, not when)
        elif isinstance(n, ast.BoolOp):
            if isinstance(n.op, ast.And) != when:  # one operand is enough to decide
                for value in n.values:
                    self.jump_if(value, label, when)
            else:
                skip = self.label()
                for value in n.values[:-1]:
                    self.jump_if(value, skip, not when)
                self.jump_if(n.values[-1], label, when)
                self.place(skip)
        elif isinstance(n, ast.Compare) and len(n.ops) == 1:
            cond, a, b = self.compare(n, n.ops[0], n.left, n.comparators[0])
            self.branch(cond if when else INVERT[cond], a, b, label)
        elif isinstance(n, ast.Constant) and isinstance(n.value, (bool, int)):
            if bool(n.value) == when:
                self.emit("jmp", extra=label)
        else:
            reg = self.truth(self.expr(n), n)
            self.emit("bri", srcs=[reg], extra=("ne" if when else "eq", 0, label))

    def compare(self, n, op, left, right):
        """Returns (cond, register, register or immediate) deciding left <op> right."""
        negate = isinstance(op, (ast.NotIn, ast.IsNot, ast.NotEq))
        if isinstance(op, (ast.In, ast.NotIn)):
            return ("eq" if negate else "ne"), self.contains(n, left, right), 0
        if is_none(left) or is_none(right):
            if not isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
                raise CompileError("None can only be compared with is, is not, == and !=", n)
            v = self.expr(left if is_none(right) else right)
            t = resolve(v.type)
            self.release(v)     # only the pointer is looked at from here on
            if t is NONE or t is INT or t is BOOL:
                return ("ne" if negate else "eq"), self.const(0 if t is NONE else 1), 0
            return ("ne" if negate else "eq"), v.reg, 0
        a, b = self.expr(left), self.expr(right)
        if isinstance(op, (ast.Is, ast.IsNot)):
            self.release(a)
            self.release(b)
            return ("ne" if negate else "eq"), a.reg, b.reg
        return self.compare_vals(n, op, a, b)

    def compare_vals(self, n, op, a, b):
        """compare() for values that are already evaluated."""
        negate = isinstance(op, ast.NotEq)
        cond = CONDS[type(op)]
        if isinstance(resolve(a.type), Var) or isinstance(resolve(b.type), Var):
            unify(a.type, b.type)
        ta, tb = self.known(a, n), self.known(b, n)
        if FLOAT in (ta, tb) and ta in NUMBER and tb in NUMBER:
            return FCONDS[type(op)], self.as_float(a, n), self.as_float(b, n)
        if ta in (INT, BOOL) and tb in (INT, BOOL):
            if b.const is not None and 0 <= b.const <= 4095:
                return cond, a.reg, b.const
            return cond, a.reg, b.reg
        if ta is STR and tb is STR:
            if cond in ("eq", "ne"):
                reg, cond = self.rt("str_eq", a.reg, b.reg), INVERT[cond]   # str_eq gives 1 for equal
            else:
                self.not_none(a)
                self.not_none(b)
                reg = self.rt("str_cmp", a.reg, b.reg)
            self.release(a)
            self.release(b)
            return cond, reg, 0
        if isinstance(ta, ObjT) and isinstance(tb, ObjT):
            method = "__eq__" if cond in ("eq", "ne") else DUNDER[type(op)]
            if ta.cls.find(method):
                return ("eq" if negate else "ne"), self.invoke(a, method, [b], n).reg, 0
            if cond in ("eq", "ne"):    # without __eq__, objects are equal only to themselves
                self.release(a)
                self.release(b)
                return cond, a.reg, b.reg
            raise CompileError(f"{ta.cls.name} has no {method}()", n)
        if not unify(ta, tb) or not isinstance(ta, (ListT, TupleT, DictT, SetT)):
            raise CompileError(f"cannot compare {show(ta)} and {show(tb)}", n)
        if cond in ("eq", "ne"):
            reg = self.rt("val_eq", a.reg, b.reg, self.desc(ta))
            cond = INVERT[cond]     # val_eq gives 1 for equal
        elif isinstance(ta, SetT):  # <= and < ask whether one set is inside the other
            self.not_none(a)
            self.not_none(b)
            small, big = (a, b) if cond in ("le", "lt") else (b, a)
            reg = self.rt("set_rel", small.reg, big.reg, self.desc(ta.elem), self.const(1 if cond in ("lt", "gt") else 0))
            cond = "ne"
        elif isinstance(ta, DictT):
            raise CompileError("dicts have no order", n)
        else:
            reg = self.rt("val_cmp", a.reg, b.reg, self.desc(ta))
        self.release(a)
        self.release(b)
        return cond, reg, 0

    # ---- expressions ----------------------------------------------------
    # Every expression returns a Val.

    def expr(self, n):
        method = getattr(self, "expr_" + type(n).__name__, None)
        if method is None:
            raise CompileError(f"{type(n).__name__} expressions are not supported", n)
        return method(n)

    def expr_Constant(self, n):
        v = n.value
        if v is None:
            return Val(self.const(0), Var(nullable=True))
        if isinstance(v, bool):
            return Val(self.const(int(v), BOOL), BOOL)
        if isinstance(v, int):
            if v >= 2 ** 63:
                raise CompileError("integer literal does not fit in 64 bits", n)
            return self.int_val(v)
        if isinstance(v, float):
            return self.float_val(v)
        if isinstance(v, str):
            return Val(self.str_lit(v, n), STR)
        raise CompileError(f"{type(v).__name__} literals are not supported", n)

    def expr_Name(self, n):
        s, name = self.s, n.id
        if name in s.local_names:
            if name not in s.locals:
                if s.info is None:
                    raise CompileError(f"name '{name}' is not defined", n)
                raise CompileError(f"local variable '{name}' is used before it is assigned", n)
            return Val(s.locals[name], s.locals[name].type)
        if s.rt:
            if name in self.rt_consts:
                return self.int_val(self.rt_consts[name])
            if name in self.rt_globals:
                reg = self.new(INT)
                self.emit("loadg", reg, extra="_rtg_" + name)
                return Val(reg, INT)
        elif name in self.cur.consts:       # a system module's own constants
            return self.int_val(self.cur.consts[name])
        elif name in self.globals:
            return self.load_global(self.cur, name)
        elif name in self.cur.aliases:
            return self.load_global(*self.cur.aliases[name])
        elif name == "__name__":
            return Val(self.str_lit(self.cur.name), STR)
        elif name in self.cur.imports:
            raise CompileError(f"module '{name}' can only be used as {name}.something", n)
        elif name in self.funcs:
            return self.fn_ref(self.funcs[name])
        elif name in self.classes:
            raise CompileError(f"'{name}' can only be called; classes are not values yet", n)
        elif name in WRAPPED:   # a built-in function passed around: key=len, map(str, xs)
            return self.fn_ref(self.helper("b_" + name, n))
        raise CompileError(f"name '{name}' is not defined", n)

    def expr_BinOp(self, n):
        return self.binop(n, type(n.op), self.expr(n.left), self.expr(n.right))

    def float_op(self, n, op, a, b):
        """Arithmetic with at least one float, and true division."""
        if op in (ast.FloorDiv, ast.Mod, ast.Pow):
            name = {ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.Pow: "power"}[op]
            return self.prelude(name, [Val(self.as_float(a, n), FLOAT), Val(self.as_float(b, n), FLOAT)], n)
        if op not in FLOAT_OPS:
            raise CompileError(f"operator {op.__name__} does not work on floats", n)
        ca, cb = self.float_const(a), self.float_const(b)
        if ca is not None and cb is not None and not (op is ast.Div and cb == 0.0):
            # both known: computed now, with the same arithmetic the program would use
            return self.float_val({ast.Add: ca + cb, ast.Sub: ca - cb, ast.Mult: ca * cb}[op]
                                  if op is not ast.Div else ca / cb)
        x, y = self.as_float(a, n), self.as_float(b, n)
        if op is ast.Div and (cb is None or cb == 0.0):
            ok = self.label()
            self.emit("fbr", srcs=[y, self.float_val(0.0).reg], extra=("ne", ok))
            self.throw_new("ZeroDivisionError", "division by zero", n)
            self.place(ok)
        dst = self.new(FLOAT)
        self.emit(FLOAT_OPS[op], dst, [x, y])
        return Val(dst, FLOAT)

    def binop(self, n, op, a, b):
        ta, tb = resolve(a.type), resolve(b.type)
        if isinstance(ta, SetT) or isinstance(tb, SetT):
            if op not in SET_OPS or not unify(ta, tb):
                raise CompileError(f"operator {op.__name__} does not work on {show(ta)} and {show(tb)}", n)
            self.not_none(a)
            self.not_none(b)
            elem = resolve(a.type).elem
            reg = self.rt("set_op", a.reg, b.reg, self.desc(elem), self.lazy(lambda: 1 if is_ref(elem) else 0),
                          self.const(SET_OPS[op]), typ=resolve(a.type))
            self.release(a)
            self.release(b)
            return Val(reg, reg.type, owned=True)
        for x, y in ((ta, tb), (tb, ta)):   # an unknown side next to a float is a float
            if isinstance(x, Var) and y is FLOAT:
                unify(x, FLOAT)
        ta, tb = resolve(a.type), resolve(b.type)
        if ta in NUMBER and tb in NUMBER and (op is ast.Div or FLOAT in (ta, tb)):
            return self.float_op(n, op, a, b)
        if op is ast.Pow and b.const is not None and b.const < 0 and ta in NUMBER:
            return self.float_op(n, op, a, b)   # 2 ** -1 is 0.5
        if op is ast.Div:
            raise CompileError(f"cannot divide {show(ta)} by {show(tb)}", n)
        if op not in ARITH and op is not ast.Pow:
            raise CompileError(f"operator {op.__name__} is not supported", n)
        if op is ast.Add:
            for x, y in ((a, b), (b, a)):  # an unknown side takes the type of the other
                if isinstance(resolve(x.type), Var) and is_ref(y.type):
                    unify(x.type, y.type)
        ta, tb = resolve(a.type), resolve(b.type)
        if isinstance(ta, ObjT):
            if op not in DUNDER or not ta.cls.find(DUNDER[op]):
                raise CompileError(f"{ta.cls.name} does not support {op.__name__}", n)
            return self.invoke(a, DUNDER[op], [b], n)
        if op is ast.Add and (is_ref(ta) or is_ref(tb)):
            if not unify(ta, tb) or not (ta is STR or isinstance(ta, ListT)):
                raise CompileError(f"cannot add {show(ta)} and {show(tb)}", n)
            self.not_none(a)
            self.not_none(b)
            reg = self.rt("str_concat" if ta is STR else "list_concat", a.reg, b.reg, typ=ta)
            self.release(a)
            self.release(b)
            return Val(reg, ta, owned=True)
        if op is ast.Mult and (is_ref(ta) or is_ref(tb)):
            seq, count = (a, b) if is_ref(ta) else (b, a)
            self.numeric(count, n)
            t = resolve(seq.type)
            if not (t is STR or isinstance(t, ListT)):
                raise CompileError(f"cannot repeat {show(t)}", n)
            self.not_none(seq)
            reg = self.rt("str_repeat" if t is STR else "list_repeat", seq.reg, count.reg, typ=t)
            self.release(seq)
            return Val(reg, t, owned=True)
        self.numeric(a, n, f"ints for {op.__name__}")
        self.numeric(b, n, f"ints for {op.__name__}")
        if a.const is not None and b.const is not None and op in (ast.Add, ast.Sub, ast.Mult):
            folded = {ast.Add: a.const + b.const, ast.Sub: a.const - b.const, ast.Mult: a.const * b.const}[op]
            if -2 ** 63 <= folded < 2 ** 63:
                return self.int_val(folded)
        if op is ast.Pow:
            return Val(self.rt("pow", a.reg, b.reg), INT)
        x, y, c = a.reg, b.reg, b.const
        if op is ast.Add and c is None and a.const is not None:
            x, y, c = b.reg, a.reg, a.const
        dst = self.new(INT)
        if op in (ast.Add, ast.Sub) and c is not None and abs(c) <= 4095:
            self.emit("addi" if (op is ast.Add) == (c >= 0) else "subi", dst, [x], abs(c))
        elif op in (ast.FloorDiv, ast.Mod):
            if c is not None and c >= 2 and c & (c - 1) == 0:   # power of two
                if op is ast.FloorDiv:
                    self.emit("asri", dst, [x], c.bit_length() - 1)
                else:
                    self.emit("andi", dst, [x], c - 1)
            else:
                if c is None or c == 0:
                    ok = self.label()
                    self.emit("bri", srcs=[y], extra=("ne", 0, ok))
                    self.throw_new("ZeroDivisionError", "division by zero", n)
                    self.place(ok)
                self.emit(ARITH[op], dst, [x, y], c is None or c == -1)
        elif op is ast.RShift and c is not None and 0 <= c <= 63:
            self.emit("asri", dst, [x], c)
        else:
            self.emit(ARITH[op], dst, [x, y])
        both_bool = ta is BOOL and tb is BOOL and op in (ast.BitAnd, ast.BitOr, ast.BitXor)
        dst.type = BOOL if both_bool else INT
        return Val(dst, dst.type)

    def expr_NamedExpr(self, n):
        """(name := value): assign, and the value is also the result."""
        self.assign_name(n.target, self.expr(n.value))
        return self.expr(ast.copy_location(ast.Name(n.target.id, ast.Load()), n))

    def expr_UnaryOp(self, n):
        if isinstance(n.op, ast.Not):
            reg = self.new(BOOL)
            self.emit("cseti", reg, [self.truth(self.expr(n.operand), n)], ("eq", 0))
            return Val(reg, BOOL)
        operand = n.operand
        if isinstance(n.op, ast.USub) and isinstance(operand, ast.Constant) and type(operand.value) is int:
            if operand.value > 2 ** 63:
                raise CompileError("integer literal does not fit in 64 bits", n)
            return self.int_val(-operand.value)
        v = self.expr(operand)
        if resolve(v.type) is FLOAT:
            if isinstance(n.op, ast.Invert):
                raise CompileError("~ does not work on floats", n)
            if isinstance(n.op, ast.UAdd):
                return v
            reg = self.new(FLOAT)
            self.emit("fsub", reg, [self.float_val(-0.0).reg, v.reg])   # -0.0 - x negates x, zeros and NaNs included
            return Val(reg, FLOAT)
        self.numeric(v, n)
        if isinstance(n.op, ast.UAdd):
            return Val(v.reg, INT, const=v.const)
        if isinstance(n.op, ast.USub) and v.const is not None:
            return self.int_val(-v.const)
        reg = self.new(INT)
        self.emit("neg" if isinstance(n.op, ast.USub) else "mvn", reg, [v.reg])
        return Val(reg, INT)

    def expr_BoolOp(self, n):
        """`a or b` / `a and b` as a value: the first operand that decides."""
        end = self.label()
        result = self.new(Var())
        last = len(n.values) - 1
        for i, value in enumerate(n.values):
            v = self.expr(value)
            if resolve(v.type) is NONE or not accept(result.type, v.type):
                raise CompileError("operands of and/or must all have the same type", n)
            self.emit("mov", result, [self.own(v)])
            if i < last:
                test = self.truth(Val(result, result.type), value)
                self.emit("bri", srcs=[test], extra=("ne" if isinstance(n.op, ast.Or) else "eq", 0, end))
                self.emit("decref", srcs=[result])
        self.place(end)
        return Val(result, result.type, owned=True)

    def expr_IfExp(self, n):
        otherwise, end = self.label(), self.label()
        self.jump_if(n.test, otherwise, False)
        result = self.new(Var())
        for branch in (n.body, n.orelse):
            v = self.expr(branch)
            if resolve(v.type) is NONE or not accept(result.type, v.type):
                raise CompileError("both branches of a conditional expression must have the same type", n)
            self.emit("mov", result, [self.own(v)])
            if branch is n.body:
                self.emit("jmp", extra=end)
                self.place(otherwise)
        self.place(end)
        return Val(result, result.type, owned=True)

    def expr_Compare(self, n):
        result = self.new(BOOL)
        if len(n.ops) == 1:
            cond, a, b = self.compare(n, n.ops[0], n.left, n.comparators[0])
            self.cset(result, cond, a, b)
            return Val(result, BOOL)
        # a < b < c: every operand is evaluated once, stopping at the first False
        end = self.label()
        left = self.expr(n.left)
        for i, (op, comparator) in enumerate(zip(n.ops, n.comparators)):
            right = self.expr(comparator)
            if type(op) not in CONDS or resolve(left.type) not in NUMBER or resolve(right.type) not in NUMBER:
                raise CompileError("a chained comparison needs numbers and <, <=, >, >=, == or !=", n)
            cond, x, y = self.compare_vals(n, op, left, right)
            self.cset(result, cond, x, y)
            if i < len(n.ops) - 1:
                self.emit("bri", srcs=[result], extra=("eq", 0, end))
            left = right
        self.place(end)
        return Val(result, BOOL)

    # ---- calls ----------------------------------------------------------

    def expr_Call(self, n):
        if isinstance(n.func, ast.Name) and n.func.id in INTRINSICS and self.cur.system and not self.s.rt:
            return self.intrinsic(n)
        if any(k.arg is None for k in n.keywords):
            raise CompileError("** in calls is not supported", n)
        func = n.func
        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name) \
                    and func.value.func.id == "super":
                return self.super_call(n)
            mod = self.as_module(func.value)
            if mod is not None:
                return self.module_call(mod, n)
            return self.method_call(n)
        if not isinstance(func, ast.Name):      # make_adder(2)(3), handlers[i](x)
            fv = self.expr(func)
            if not isinstance(resolve(fv.type), FnT):
                raise CompileError(f"{show(fv.type)} cannot be called", n)
            return self.call_fn(fv, n)
        name = func.id
        if self.s.rt:
            if name in INTRINSICS:
                return self.intrinsic(n)
            info = self.rt_funcs.get(name)
            if info is None:
                raise CompileError(f"name '{name}' is not defined", n)
            regs = [self.expr(arg).reg for arg in n.args]
            self.demand(info)
            dst = self.new(info.ret)
            self.emit("call", dst, regs, info.symbol)
            return Val(dst, info.ret)
        fv = self.fn_variable(name)     # a variable that holds a function
        if fv is not None:
            return self.call_fn(fv, n)
        again = self.self_call(name, n)
        if again is not None:
            return again
        if self.cur.native and name.startswith("_libm_"):   # a library module calling the C math library
            regs = [self.as_float(self.expr(arg), n) for arg in n.args]
            dst = self.new(FLOAT)
            self.emit("ccall", dst, regs, ("_" + name[6:], len(regs), True))
            return Val(dst, FLOAT)
        if self.cur.native and name.startswith("_rt_"):     # a library module reaching into the runtime
            if self.shared and name == "_rt_exit":
                raise CompileError("sys.exit() would end the Python program that loaded this code; "
                                   "it is not available with --shared", n)
            args = [self.expr(arg) for arg in n.args]
            typ = Var()
            typ.word = True     # the library module says what it is; it is never a float
            reg = self.rt(name[4:], *[v.reg for v in args], typ=typ)
            for v in args:
                self.release(v)
            return Val(reg, reg.type, owned=True)
        if name in self.funcs:
            return self.call_template(self.funcs[name], self.bind_args(self.funcs[name], n), n)
        if name in self.classes:
            return self.construct(self.classes[name], n)
        builtin = getattr(self, "builtin_" + name, None)
        if builtin is None:
            raise CompileError(f"name '{name}' is not defined", n)
        if name in EAGER:   # sum(x * x for x in xs): no generator is made, the values go into a list
            self.keep_lists(n)
        return builtin(n)

    def bind_args(self, tmpl, n, skip=0):
        """Evaluate the arguments of a call, in parameter order."""
        names = [pname for pname, _ in tmpl.params[skip:]]
        if tmpl.vararg:
            names.pop()
        given = []
        for arg in n.args:
            if isinstance(arg, ast.Starred):    # f(*t): the items of a tuple, one argument each
                packed = self.expr(arg.value)
                t = self.known(packed, arg)
                if not isinstance(t, TupleT):
                    raise CompileError(f"only a tuple can be spread with * in a call, not {show(t)} "
                                       "(the number of arguments must be known when compiling)", arg)
                given += [self.field(packed.reg, i, typ) for i, typ in enumerate(t.elems)]
                self.release(packed)
            else:
                given.append(self.expr(arg))
        extra = given[len(names):]
        if extra and not tmpl.vararg:
            raise CompileError(f"{tmpl.name}() takes {len(names)} arguments but {len(given)} were given", n)
        vals = given[:len(names)] + [None] * (len(names) - len(given))
        for kw in n.keywords:
            if kw.arg not in names or vals[names.index(kw.arg)] is not None:
                raise CompileError(f"{tmpl.name}() got an unexpected or repeated argument '{kw.arg}'", n)
            vals[names.index(kw.arg)] = self.expr(kw.value)
        for i, name in enumerate(names):
            if vals[i] is None:
                if name not in tmpl.defaults:
                    raise CompileError(f"{tmpl.name}() is missing the argument '{name}'", n)
                vals[i] = self.expr(tmpl.defaults[name])
        if tmpl.vararg:
            vals.append(self.make_tuple(extra, n))
        return vals

    def call_template(self, tmpl, vals, n):
        info = self.instance(tmpl, [v.type for v in vals], n)
        regs = [self.own(v) for v in vals]
        self.demand(info)
        ret = self.return_type(info)
        dst = self.new(ret)
        self.emit("call", dst, regs, info.symbol)
        return Val(dst, ret, owned=True)

    def return_type(self, info):
        """The type a call gives back. Parts of it the function left open
        (it returned `[]`, say) are open again at every call, unless they
        are tied to a parameter or a global."""
        open_vars = free_vars(info.ret, set())
        if info.state != "done" or not open_vars or info.gen:   # a generator's types belong to its body
            return info.ret
        for typ in [t for _, t in info.params] + [t for m in self.modules.values() for t in m.globals.values()]:
            open_vars -= free_vars(typ, set())
        return fresh(info.ret, {v: Var(v.nullable) for v in open_vars})

    def intrinsic(self, n):
        name, args = n.func.id, n.args
        typed = not self.s.rt       # a system module: values have types, floats are floats
        if name == "__cstr":
            label = self.cstrings.setdefault(args[0].value, f"Lcstr{len(self.cstrings)}")
            reg = self.new(INT)
            self.emit("addr", reg, extra=label)
            return Val(reg, INT)
        if name == "__fn":          # the entry point of an exported function of this module
            reg = self.new(INT)
            self.emit("addr", reg, extra="_pyx_" + mangle(args[0].value))
            self.entries_wanted.add(args[0].value)
            return Val(reg, INT)
        if name == "__job":         # one of the module's functions as a thread of no interpreter may call it: without the entry around it
            reg = self.new(INT)
            self.emit("addr", reg, extra="_py_" + self.cur.prefix + mangle(args[0].value))
            self.entries_wanted.add(args[0].value)
            return Val(reg, INT)
        if name == "__extern":
            reg = self.new(INT)
            self.emit("got", reg, extra="_" + args[0].value)
            return Val(reg, INT)
        if name == "__loadf":
            reg = self.new(FLOAT)
            self.emit("load", reg, [self.int_reg(args[0])], (0, 8))
            return Val(reg, FLOAT)
        if name == "__storef":
            self.emit("store", srcs=[self.as_float(self.expr(args[1]), n), self.int_reg(args[0])], extra=(0, 8))
            return self.none_val()
        if name == "__call":        # __call("name", how many leading float arguments, the result is a float, arguments...)
            floats, gives_float = args[1].value, bool(args[2].value)
            regs = [self.as_float(self.expr(a), n) if i < floats else self.expr(a).reg for i, a in enumerate(args[3:])]
            dst = self.new(FLOAT if gives_float else INT)
            self.emit("ccall", dst, regs, ("_" + args[0].value, floats, gives_float))
            return Val(dst, FLOAT if gives_float else INT)
        if name == "__addr":
            return Val(self.expr(args[0]).reg, INT)
        if name == "__exc":
            return Val(self.cls_addr(self.classes[args[0].value]), INT)
        if name == "__ranges":
            return Val(self.str_lit(unicode_ranges(args[0].value)), INT)
        gives = FLOAT if typed and name in ("__cd", "__dd") else INT
        dst = self.new(gives)
        if name == "__syscall":
            regs = [self.expr(a).reg for a in args[1:]]
            if isinstance(args[0], ast.Constant):
                self.emit("syscall", dst, regs, args[0].value)
            else:   # the number is computed: it travels as the last source
                self.emit("syscall", dst, regs + [self.expr(args[0]).reg], None)
        elif name in ("__call1", "__call2"):
            self.emit("callr", dst, [self.expr(a).reg for a in args])
        elif name == "__umul":
            self.emit("umul", dst, [self.expr(a).reg for a in args])
        elif name == "__unwind":
            self.emit("unwind", srcs=[self.expr(a).reg for a in args])
        elif name in ("__c", "__cd", "__dc", "__dd"):
            regs = [self.expr(a).reg for a in args[1:]]
            floats = {"__c": 0, "__cd": 0, "__dc": 1, "__dd": len(regs)}[name]
            self.emit("ccall", dst, regs, ("_" + args[0].value, floats, name in ("__cd", "__dd")))
        elif name in ("__feq", "__flt"):
            self.emit("fcset", dst, [self.expr(a).reg for a in args], "eq" if name == "__feq" else "mi")
        else:
            size = INTRINSICS[name]
            address, offset = args[0], 0
            if isinstance(address, ast.BinOp) and isinstance(address.op, ast.Add):
                right = address.right
                consts = self.rt_consts if self.s.rt else self.cur.consts
                c = right.value if isinstance(right, ast.Constant) else consts.get(getattr(right, "id", None))
                if c is not None and 0 <= c <= 4095 * size and c % size == 0:
                    address, offset = address.left, c   # use the offset addressing mode
            base = self.expr(address)
            if name.startswith("__load"):
                self.emit("load", dst, [base.reg], (offset, size))
            else:
                self.emit("store", srcs=[self.expr(args[1]).reg, base.reg], extra=(offset, size))
                return self.none_val()
        return Val(dst, gives)
