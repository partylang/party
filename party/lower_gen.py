"""Lowering of generators: functions that contain `yield`, generator
expressions, and what uses them (for loops, next(), list(), `in` ...).

A generator function is compiled into two functions. The one that calls of it
reach only makes a generator object and puts the arguments in it. The other is
the body: it is called once for every value the generator is asked for, with
the generator object as its only argument. A `yield` returns from the body;
the next call jumps back in behind that `yield` (see ir.py and arm64.py), and
the values that are still needed then live in the generator object, not in
registers or on the stack (regalloc.py).

Whoever asks sets the "mode" field of the object first if it is not a plain
next(): the code behind every `yield` looks at it. That is how close() and a
generator nobody refers to any more are ended: they are woken up to return
from where they wait, as if `return` stood there, which runs their `finally`
blocks and releases their variables like any other return. For that to free
everything, a `yield` may not sit in the middle of an expression, where
values that only the expression knows about would still be pending: it has to
be a statement of its own, or the whole right-hand side of an assignment.
"""
import ast

from . import ir
from .typesys import (BOOL, FLOAT, INT, NONE, CompileError, GenT, ListT, ObjT, Var, accept, is_ref, resolve, show,
                      unify)
from .vals import G_BODY, G_FRAME, G_MODE, G_PC, G_RESULT, G_SENT, G_STATE, Scope, Val, walk_scope

# Built-ins that use up their argument at once. A generator expression written
# directly as their argument is built as a list, in place, which is faster and
# cannot be told apart.
EAGER = ("sum", "min", "max", "any", "all", "list", "sorted", "reversed", "map", "filter", "zip", "set",
         "frozenset", "tuple", "dict")


def is_generator(node):
    """Does this def contain a yield of its own?"""
    return any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in walk_scope(node.body))


def lazy_genexp_names(stmt):
    """Names used by the generator expressions in a statement that become
    generators (not the ones EAGER built-ins and join() turn into lists)."""
    eager, names = set(), set()
    for n in ast.walk(stmt):
        if isinstance(n, ast.Call) and (getattr(n.func, "id", None) in EAGER or getattr(n.func, "attr", None) == "join"):
            eager.update(id(a) for a in n.args)
    for n in ast.walk(stmt):
        if isinstance(n, ast.GeneratorExp) and id(n) not in eager:
            names.update(x.id for x in ast.walk(n) if isinstance(x, ast.Name))
    return names


class GenMixin:
    yield_at = (None, False)    # the yield expression that may be lowered now, and whether its value is used

    # Whether the code being lowered is a copy of the `finally` blocks that a
    # generator runs when it is closed. This belongs to the function being
    # lowered: a generator function that is called there for the first time
    # is lowered in the middle of it, and its own yields are ordinary ones.
    @property
    def closing(self):
        return getattr(self.s, "closing", False)

    @closing.setter
    def closing(self, value):
        self.s.closing = value
    eager = frozenset()         # ids of generator expressions to build as lists

    # ---- inside a generator function ------------------------------------

    def gen_self(self):
        reg = self.new(INT)
        self.emit("genself", reg)
        return reg

    def gen_maker(self, info):
        """What a call of a generator function runs: it makes the generator
        object and leaves the arguments in it. The body, lowered like any
        function but under the name ...$body, starts at the first next()."""
        outer = self.s
        fn = ir.Function(info.symbol, info.name)
        fn.info = info
        self.s = Scope(None, fn, set())
        body, drop = self.new(INT), self.new(INT)
        self.emit("addr", body, extra=info.symbol + "$body")
        # what runs when the last reference goes depends on a type that may not be known yet
        names = [self.rt_symbol("gen_finish"), self.rt_symbol("gen_drop")]
        self.emit("addr", drop, extra=ir.Lazy(lambda: names[1 if is_ref(info.ret.ret) else 0]))
        g = self.rt("gen_new", body, drop, typ=info.ret)
        for i, (name, typ) in enumerate(info.params):
            reg = fn.new(typ, name)
            fn.params.append(reg)
            self.emit("store", srcs=[reg, g], extra=(G_FRAME + 8 * i, 8))
        self.emit("ret", srcs=[g])
        self.functions.append(fn)
        self.s = outer
        self.__dict__.setdefault("generators", []).append(info)

    def settle_generators(self):
        """Once the whole program is lowered: a generator that nothing is
        ever sent to gets None wherever it reads the value of a yield, and
        one that never returns a value gives None to a `yield from`."""
        for info in self.__dict__.get("generators", ()):
            for part in (info.ret.sent, info.ret.ret):
                part = resolve(part)
                if isinstance(part, Var):
                    part.nullable = True

    def gen_start(self):
        """The top of a generator's body. close() on a generator that never
        ran, or dropping it, arrives here: only the arguments are released."""
        g, go = self.gen_self(), self.label()
        self.emit("bri", srcs=[self.load(g, G_MODE)], extra=("eq", 0, go))
        self.rt("gen_woken", g)     # throw() raises here
        self.emit("jmp", extra=self.s.exit)
        self.place(go)

    def gen_info(self, n, what):
        info = self.s.info
        if info is None or not info.gen:
            raise CompileError(f"'{what}' outside function", n)
        return info

    def gen_return(self, n):
        """return in a generator ends it. A value goes into the generator
        object, where the `yield from` that ran the generator finds it."""
        info = self.s.info
        ret = info.ret.ret
        if n.value is None or (isinstance(n.value, ast.Constant) and n.value.value is None):
            if not accept(ret, Var(nullable=True)):
                raise CompileError(f"{info.name}() returns {show(ret)} but this returns None", n)
        else:
            v = self.expr(n.value)
            if resolve(v.type) is NONE or not accept(ret, v.type):
                raise CompileError(f"{info.name}() returns {show(ret)} but this returns {show(v.type)}", n)
            g, old = self.gen_self(), self.new(ret)
            self.emit("load", old, [g], (G_RESULT, 8))
            self.emit("store", srcs=[self.own(v), g], extra=(G_RESULT, 8))
            self.emit("decref", srcs=[old])
        self.leave_tries(0)
        self.emit("jmp", extra=self.s.exit)

    def expr_Yield(self, n):
        info = self.gen_info(n, "yield")
        node, used = self.yield_at
        if node is not n:
            raise CompileError("`yield` inside a larger expression is not supported: write `yield value`, "
                               "`name = yield value` or `name += yield value` as a statement of its own "
                               "(`name: str = yield value` says what send() will pass in)", n)
        self.yield_at = (None, False)
        v = self.expr(n.value) if n.value is not None else Val(self.const(0), Var(nullable=True))
        elem = info.ret.elem
        if not accept(elem, v.type):
            raise CompileError(f"{info.name}() yields {show(elem)} and cannot also yield {show(v.type)} "
                               "(a generator gives values of one type)", n)
        return self.gen_suspend(info, self.own(v), n, used)

    def expr_YieldFrom(self, n):
        """yield from xs. For a generator, see gen_delegate; for anything else
        it is `for x in xs: yield x` with a variable of its own."""
        info = self.gen_info(n, "yield from")
        node, used = self.yield_at
        if node is not n:
            raise CompileError("`yield from` inside a larger expression is not supported: write `yield from xs` "
                               "or `name = yield from xs` as a statement of its own", n)
        self.yield_at = (None, False)
        it, saved = n.value, {}
        in_loop_only = isinstance(it, ast.Call) and isinstance(it.func, ast.Name) \
            and it.func.id in ("range", "enumerate") and it.func.id not in self.funcs
        if not in_loop_only and not isinstance(it, (ast.Tuple, ast.List)):
            v = self.expr(it)
            t = self.known(v, it)
            if isinstance(t, ObjT) and t.cls.find("__iter__"):
                v = self.invoke(v, "__iter__", [], it)
                t = self.known(v, it)
            if isinstance(t, GenT):
                return self.gen_delegate(info, v, t, n, used)
            src = f".of{n.lineno}_{n.col_offset}"       # the sequence, already evaluated
            saved = self.shadow([src])
            self.assign_name(ast.copy_location(ast.Name(src, ast.Store()), n), v)
            it = ast.copy_location(ast.Name(src, ast.Load()), n)
        name = f".from{n.lineno}_{n.col_offset}"
        saved.update(self.shadow([name]))

        def body():
            v = self.expr(ast.copy_location(ast.Name(name, ast.Load()), n))
            if not accept(info.ret.elem, v.type):
                raise CompileError(f"{info.name}() yields {show(info.ret.elem)} and cannot also yield "
                                   f"{show(v.type)} (a generator gives values of one type)", n)
            self.gen_suspend(info, self.own(v), n, False)

        self.loop(ast.copy_location(ast.Name(name, ast.Store()), n), it, body, n)
        self.unshadow(saved)
        return Val(self.const(0), Var(nullable=True)) if used else self.none_val()

    def gen_delegate(self, info, v, t, n, used):
        """yield from another generator: its values are passed on one by one,
        what send() and throw() bring goes to it, and when it is finished the
        value of its `return` is the value of the `yield from`."""
        s = self.s
        if not accept(info.ret.elem, t.elem):
            raise CompileError(f"{info.name}() yields {show(info.ret.elem)} and cannot also yield "
                               f"{show(t.elem)} (a generator gives values of one type)", n)
        if not unify(info.ret.sent, t.sent):
            raise CompileError(f"{info.name}() is sent {show(info.ret.sent)} values, and the generator it yields "
                               f"from {show(t.sent)}", n)
        self.not_none(v)
        inner = self.new(v.type)
        s.hidden.append(inner)
        self.emit("mov", inner, [self.own(v)])
        top, leave, end = self.label(), self.label(), self.label()
        self.place(top)
        item = self.gen_step(inner, t.elem, end)
        if self.closing:        # see gen_suspend
            self.emit("decref", srcs=[item.reg])
            self.leave_tries(0)
            self.emit("jmp", extra=s.exit)
        else:
            self.gen_pause(item.reg)
            g = self.gen_self()
            mode = self.load(g, G_MODE)
            self.emit("bri", srcs=[mode], extra=("eq", 0, top))
            self.emit("bri", srcs=[mode], extra=("eq", 1, leave))
            # send() or throw(): hand it on to the generator this one stands in for
            got = self.load(g, G_SENT)
            self.emit("store", srcs=[self.const(0), g], extra=(G_SENT, 8))
            self.emit("store", srcs=[self.const(0), g], extra=(G_MODE, 8))
            self.emit("store", srcs=[got, inner], extra=(G_SENT, 8))
            self.emit("store", srcs=[mode, inner], extra=(G_MODE, 8))
            self.emit("jmp", extra=top)
            self.place(leave)   # closed: return from here, which lets go of the inner generator too
            self.closing = True
            try:
                self.leave_tries(0)
            finally:
                self.closing = False
            self.emit("jmp", extra=s.exit)
        self.place(end)
        result = self.gen_result(inner, t)
        self.emit("decref", srcs=[inner])
        self.emit("const", inner, extra=0)
        if used:
            return result
        self.release(result)
        return self.none_val()

    def gen_result(self, g, t):
        """Take what the finished generator in register g returned (None if
        it did not return anything, or was closed) out of it."""
        result = self.new(t.ret)
        self.emit("load", result, [g], (G_RESULT, 8))
        self.emit("store", srcs=[self.const(0), g], extra=(G_RESULT, 8))
        return Val(result, t.ret, owned=True)

    def gen_pause(self, reg):
        """The yield itself. Handler records of the `try` blocks around it
        leave the chain while the generator waits; afterwards they are
        entered again, because the body then runs in another stack frame."""
        s = self.s
        tries = s.try_recs[:len(s.tries)]
        if tries:
            self.rt("try_detach", self.const(len(tries)), typ=NONE)
        self.emit("yield", srcs=[reg])
        for rec, handler in tries:
            self.rt("try_attach", rec, typ=NONE)
            self.emit("tryenter", srcs=[rec], extra=handler)

    def gen_suspend(self, info, reg, n, used):
        """Hand the value in `reg` to whoever asked, and go on here when asked
        again. Returns what send() passed in (None after next()) if `used`."""
        s = self.s
        if self.closing:
            # A yield in a `finally` block, on the way out of a generator that
            # is being closed: nobody is there to take the value. The
            # generator returns from here too.
            self.emit("decref", srcs=[reg])
            self.leave_tries(0)
            self.emit("jmp", extra=s.exit)
            return Val(self.const(0), info.ret.sent) if used else self.none_val()
        self.gen_pause(reg)
        sent = info.ret.sent
        plain, leave, go = self.label(), self.label(), self.label()
        result = self.new(sent)
        self.emit("bri", srcs=[self.load(self.gen_self(), G_MODE)], extra=("eq", 0, plain))
        # not woken by next(): close(), throw() or send()
        self.emit("bri", srcs=[self.rt("gen_woken", self.gen_self())], extra=("ne", 0, leave))
        got, g = self.new(sent), self.gen_self()
        self.emit("load", got, [g], (G_SENT, 8))
        self.emit("store", srcs=[self.const(0), g], extra=(G_SENT, 8))
        if used:
            self.emit("mov", result, [got])
        else:
            self.emit("decref", srcs=[got])
        self.emit("jmp", extra=go)
        self.place(leave)       # as if `return` stood here
        self.closing = True
        try:
            self.leave_tries(0)
        finally:
            self.closing = False
        self.emit("jmp", extra=s.exit)
        self.place(plain)
        if not used:
            self.place(go)
            return self.none_val()
        # next() passes in None, which an int, bool or float variable cannot hold
        ok = self.label()
        self.emit("bri", srcs=[self.lazy(lambda: 0 if is_ref(sent) is False else 1)], extra=("ne", 0, ok))
        self.throw_new("TypeError", "this generator reads the value of its yield, which is not a str, list or "
                       "other object: it has to be woken with send(value), next() would pass None", n)
        self.place(ok)
        self.emit("const", result, extra=0)
        self.place(go)
        return Val(result, sent, owned=True)

    # ---- generator expressions ------------------------------------------

    def expr_GeneratorExp(self, n):
        """(x * x for x in xs) is a call of a generator function made for it:

            def genexpr(.0):
                for x in .0:
                    yield x * x

        The first sequence is evaluated where the expression is written, as in
        Python; variables of the surrounding function are passed along like
        those of a lambda."""
        if id(n) in self.eager:
            return self.expr_ListComp(n)
        cache = self.__dict__.setdefault("genexps", {})
        if id(n) not in cache:
            given = []

            def param(expr):
                given.append(expr)
                return ast.copy_location(ast.Name(f".{len(given) - 1}", ast.Load()), expr)

            first = n.generators[0].iter
            if isinstance(first, ast.Call) and isinstance(first.func, ast.Name) and not first.keywords \
                    and first.func.id in ("range", "enumerate") and first.func.id not in self.funcs:
                # these only exist as part of a for loop: their arguments are what is evaluated now
                first = ast.copy_location(ast.Call(first.func, [param(a) for a in first.args], []), first)
            else:
                first = param(first)
            body = ast.Expr(ast.Yield(n.elt))
            for i in range(len(n.generators) - 1, -1, -1):
                g = n.generators[i]
                if g.is_async:
                    raise CompileError("async generator expressions are not supported", n)
                for cond in reversed(g.ifs):
                    body = ast.If(cond, [body], [])
                body = ast.For(g.target, first if i == 0 else g.iter, [body], [])
            args = ast.arguments(posonlyargs=[], args=[ast.arg(arg=f".{i}") for i in range(len(given))],
                                 kwonlyargs=[], kw_defaults=[], defaults=[])
            tmpl = self.closure_template(n, [body], args, f"genexpr_{n.lineno}_{n.col_offset}")
            cache[id(n)] = (tmpl, given)
        tmpl, given = cache[id(n)]
        self.check_captures(tmpl, n, "generator expression")
        vals = [self.expr(ast.copy_location(ast.Name(c, ast.Load()), n)) for c in tmpl.captures]
        return self.call_template(tmpl, vals + [self.expr(e) for e in given], n)

    # ---- using generators ------------------------------------------------

    def gen_type(self, v, node, what):
        t = self.known(v, node)
        if not isinstance(t, GenT):
            raise CompileError(f"{what} needs a generator, not {show(t)}", node)
        self.not_none(v)
        return t

    def gen_step(self, g, elem, done):
        """Ask the generator in register g for its next value: one call of
        its body. Jumps to `done` if it finished instead."""
        item = self.new(elem)
        self.emit("callr", item, [self.load(g, G_BODY), g])
        self.emit("bri", srcs=[self.load(g, G_STATE)], extra=("ne", 0, done))
        return Val(item, elem, owned=True)

    def loop_gen(self, target, v, t, body, count_target=None, count_start=None):
        """for target in generator. Leaving the loop early drops the loop's
        reference; if it was the last one, that ends the generator."""
        self.not_none(v)
        held = self.new(v.type)
        self.s.hidden.append(held)
        self.emit("mov", held, [self.own(v)])
        if count_target is not None:
            count = self.new(INT)
            self.emit("mov", count, [count_start])
        top, cont, end = self.label(), self.label(), self.label()
        self.place(top)
        item = self.gen_step(held, t.elem, end)
        if count_target is not None:
            self.assign(count_target, Val(count, INT))
        self.assign(target, item)
        self.loop_body(body, cont, end)
        if count_target is not None:
            self.emit("addi", count, [count], 1)
        self.emit("jmp", extra=top)
        self.place(end)
        self.emit("decref", srcs=[held])
        self.emit("const", held, extra=0)

    def gen_helper(self, name, node):
        """A function from party/lib/_gen.py, which holds list(g), any(g) ... written as for loops."""
        mod = self.find_module("_gen", node)
        if mod.state == "new":
            self.lower_module(mod)
        return mod.funcs[name]

    def drained(self, v, node):
        """v, or the list of everything it gives if it is a generator."""
        if isinstance(resolve(v.type), GenT):
            self.not_none(v)
            made = self.call_template(self.gen_helper("to_list", node), [v], node)
            return Val(made.reg, resolve(made.type), owned=True)
        return v

    def gen_next(self, v, t, n, default=None):
        """next(v) or next(v, default)."""
        result, done, end = self.new(t.elem), self.label(), self.label()
        if default is not None and (resolve(default.type) is NONE or not accept(t.elem, default.type)):
            raise CompileError(f"the default of next() must be {show(t.elem)} like the values of the generator, "
                               f"not {show(default.type)}", n)
        item = self.gen_step(v.reg, t.elem, done)
        self.emit("mov", result, [item.reg])
        if default is not None:
            self.release(default)
        self.emit("jmp", extra=end)
        self.place(done)
        if default is not None:
            self.emit("mov", result, [self.own(default)])
        else:
            self.throw_new("StopIteration", "", n)
        self.place(end)
        self.release(v)
        return Val(result, t.elem, owned=True)

    def builtin_next(self, n):
        if n.keywords or not 1 <= len(n.args) <= 2:
            raise CompileError("next() takes a generator and at most a default", n)
        v = self.expr(n.args[0])
        t = self.gen_type(v, n, "next()")
        return self.gen_next(v, t, n, self.expr(n.args[1]) if len(n.args) == 2 else None)

    def m_gen___next__(self, recv, t, args, n):
        self.arity(n, args, 0)
        return self.gen_next(Val(recv.reg, recv.type), t, n)

    def m_gen_close(self, recv, t, args, n):
        self.arity(n, args, 0)
        self.rt("gen_finish", recv.reg, typ=NONE)
        return self.none_val()

    def m_gen_send(self, recv, t, args, n):
        self.arity(n, args, 1)
        if isinstance(n.args[0], ast.Constant) and n.args[0].value is None:
            return self.gen_next(Val(recv.reg, recv.type), t, n)
        if resolve(args[0].type) is NONE or not accept(t.sent, args[0].type):
            raise CompileError(f"this generator is sent {show(t.sent)} values, not {show(args[0].type)}", n)
        g = recv.reg
        started, done, end = self.label(), self.label(), self.label()
        self.emit("bri", srcs=[self.load(g, G_PC)], extra=("ne", 0, started))
        self.throw_new("TypeError", "can't send non-None value to a just-started generator", n)
        self.place(started)
        self.emit("store", srcs=[self.take(args[0]), g], extra=(G_SENT, 8))
        self.emit("store", srcs=[self.const(3), g], extra=(G_MODE, 8))
        item = self.gen_step(g, t.elem, done)
        self.emit("jmp", extra=end)
        self.place(done)
        left = self.new(t.sent)     # a finished generator did not take the value
        self.emit("load", left, [g], (G_SENT, 8))
        self.emit("store", srcs=[self.const(0), g], extra=(G_SENT, 8))
        self.emit("decref", srcs=[left])
        self.throw_new("StopIteration", "", n)
        self.place(end)
        return item

    def m_gen_throw(self, recv, t, args, n):
        self.arity(n, args, 1)
        te = self.known(args[0], n)
        if not (isinstance(te, ObjT) and te.cls.exception):
            raise CompileError("throw() takes an exception, as in g.throw(ValueError(\"...\"))", n)
        g = recv.reg
        done, stop, end = self.label(), self.label(), self.label()
        self.emit("store", srcs=[self.take(args[0]), g], extra=(G_SENT, 8))
        self.emit("store", srcs=[self.const(2), g], extra=(G_MODE, 8))
        item = self.gen_step(g, t.elem, done)
        self.emit("jmp", extra=end)
        self.place(done)
        left = self.load(g, G_SENT)
        self.emit("bri", srcs=[left], extra=("eq", 0, stop))
        # the generator had finished before: the exception is raised here instead
        self.emit("store", srcs=[self.const(0), g], extra=(G_SENT, 8))
        self.emit("store", srcs=[self.const(0), g], extra=(G_MODE, 8))
        self.rt("throw", left, self.str_lit(f" ({self.filename}, line {n.lineno})"), typ=NONE)
        self.place(stop)        # it caught the exception and then finished
        self.throw_new("StopIteration", "", n)
        self.place(end)
        return item

    def gen_contains(self, item, box, t, n):
        """item in generator: asks for values until one is equal."""
        if not accept(t.elem, item.type):
            raise CompileError(f"'in' is not supported between {show(item.type)} and {show(t)}", n)
        self.not_none(box)
        return self.call_template(self.gen_helper("contains", n), [box, item], n).reg

    def keep_lists(self, n):
        """The generator expressions among the arguments of call n are built as lists."""
        found = {id(a) for a in n.args if isinstance(a, ast.GeneratorExp)}
        if found:
            self.eager = self.eager | found

    def gen_reduce(self, name, vals, n):
        """sum(), any(), all() and zip() when they are given a generator, already evaluated."""
        types = [resolve(v.type) for v in vals]
        if name == "zip":
            a, b = [isinstance(t, GenT) for t in types]
            helper = "zip_gen_gen" if a and b else "zip_gen_list" if a else "zip_list_gen"
            for v, t in zip(vals, types):
                if not isinstance(t, (GenT, ListT)):
                    raise CompileError("zip() takes two lists or generators", n)
                self.not_none(v)
            return self.call_template(self.gen_helper(helper, n), vals, n)
        elem = resolve(types[0].elem)
        self.not_none(vals[0])
        if name == "sum":
            if elem is FLOAT:   # needs the corrections that sum() of a list of floats makes
                return self.prelude("sum_floats", [self.drained(vals[0], n)], n)
            if elem is not INT and elem is not BOOL:
                raise CompileError(f"sum() needs ints or floats, not {show(elem)}", n)
            return self.call_template(self.gen_helper("total", n), vals, n)
        return self.call_template(self.gen_helper("any_true" if name == "any" else "all_true", n), vals, n)
