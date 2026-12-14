"""Lowering of imports.

`import m` looks for m.py next to the program first, then in party/lib, which
holds Party's own versions of standard library modules. A module's top-level
code becomes an init function that runs once, at the first import statement
that executes.
"""
import ast
import os

from .typesys import INT, CompileError
from .vals import Module

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")


class ModuleMixin:
    def find_module(self, name, node):
        if name in self.modules:
            return self.modules[name]
        rel = name.replace(".", os.sep)
        for base, native in ((os.path.dirname(os.path.abspath(self.main.path)), False), (LIB, True)):
            for path in (os.path.join(base, rel + ".py"), os.path.join(base, rel, "__init__.py")):
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as f:
                        source = f.read()
                    try:
                        mod = Module(name, path, source, self.builtin_classes, native=native)
                    except SyntaxError as e:
                        raise CompileError(f"syntax error in module '{name}': {e.msg}", node) from None
                    self.modules[name] = mod
                    return mod
        raise CompileError(f"module '{name}' is not available: Party has no version of it yet, "
                           f"and there is no {rel}.py next to the program", node)

    def run_module(self, mod):
        """Code that runs the module's top-level code, unless it already ran."""
        flag = "_pyg_" + mod.prefix + "$ready"
        if flag not in self.flags:
            self.flags.append(flag)
        ready, done = self.new(INT), self.label()
        self.emit("loadg", ready, extra=flag)
        self.emit("bri", srcs=[ready], extra=("ne", 0, done))
        self.emit("storeg", srcs=[self.const(1)], extra=flag)
        self.emit("call", None, [], "_pyinit_" + mod.prefix)
        self.place(done)

    def stmt_Import(self, n):
        for mod in self.bind_import(n):
            self.run_module(mod)

    stmt_ImportFrom = stmt_Import

    def chain(self, name, node):
        """The modules a dotted name goes through (a, a.b, a.b.c), compiled.
        A part can also be a module that its parent imported: os.path."""
        mods = []
        parts = name.split(".")
        for i, part in enumerate(parts):
            mod = mods[-1].imports.get(part) if mods else None
            if mod is None:
                mod = self.find_module(".".join(parts[:i + 1]), node)
                if mods:
                    mods[-1].imports[part] = mod
            if mod.state == "new":
                self.lower_module(mod)
            mods.append(mod)
        return mods

    def bind_import(self, n):
        """The compile-time half of an import statement: compile the modules
        and make their names known here. Returns the modules to run."""
        if isinstance(n, ast.Import):
            mods = []
            for alias in n.names:
                found = self.chain(alias.name, n)   # import a.b.c runs a, a.b and a.b.c
                self.cur.imports[alias.asname or alias.name.split(".")[0]] = found[-1 if alias.asname else 0]
                mods += found
            return mods
        if n.level or n.module is None:
            raise CompileError("relative imports are not supported", n)
        mods = self.chain(n.module, n)
        mod = mods[-1]
        names = n.names
        if len(names) == 1 and names[0].name == "*":
            public = [k for k in list(mod.funcs) + list(mod.classes.maps[0]) + list(mod.globals)
                      if not k.startswith("_")]
            names = [ast.alias(name=k, asname=None) for k in public]
        for alias in names:
            name, target = alias.name, alias.asname or alias.name
            if name in mod.funcs:
                self.cur.funcs[target] = mod.funcs[name]
            elif name in mod.classes.maps[0]:
                self.cur.classes[target] = mod.classes[name]
            elif name in mod.globals:
                self.cur.aliases[target] = (mod, name)
            elif name in mod.aliases:
                self.cur.aliases[target] = mod.aliases[name]
            elif name in mod.imports:
                self.cur.imports[target] = mod.imports[name]
            else:
                raise CompileError(f"module '{mod.name}' has no '{name}' (yet)", n)
        return mods

    def as_module(self, node):
        """The module an expression names, or None."""
        if isinstance(node, ast.Name):
            if (self.s is not None and node.id in self.s.local_names) or node.id in self.globals:
                return None
            return self.cur.imports.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self.as_module(node.value)
            return base.imports.get(node.attr) if base is not None else None
        return None

    def module_attr(self, mod, name, node):
        if name in mod.globals:
            return self.load_global(mod, name)
        if name in mod.aliases:
            return self.load_global(*mod.aliases[name])
        if name in mod.funcs:
            return self.fn_ref(mod.funcs[name])
        if name in mod.classes.maps[0]:
            raise CompileError(f"'{mod.name}.{name}' can only be called; classes are not values yet", node)
        raise CompileError(f"module '{mod.name}' has no '{name}' (yet)", node)

    def module_call(self, mod, n):
        name = n.func.attr
        if name in mod.funcs:
            return self.call_template(mod.funcs[name], self.bind_args(mod.funcs[name], n), n)
        if name in mod.classes.maps[0]:
            return self.construct(mod.classes[name], n)
        raise CompileError(f"module '{mod.name}' has no function '{name}' (yet)", n)
