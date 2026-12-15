"""Lowering of strings and containers: tuples, lists, dicts, comprehensions,
subscripts, methods of built-in types and built-in functions."""
import ast
import re

from .typesys import (BOOL, FLOAT, INT, NONE, STR, CompileError, DictT, GenT, ListT, ObjT, SetT, TupleT, Var, accept,
                      is_ref, maybe_ref, resolve, show, unify)
from .vals import FIELDS, ITEMS, LEN, Val, target_names

BIG = 2 ** 62
# method -> (runtime function, number of str arguments, extra constant arguments, result type)
STR_METHODS = {
    "upper": ("str_case", 0, [1], STR), "lower": ("str_case", 0, [0], STR),
    "strip": ("str_strip", 0, [1, 1], STR), "lstrip": ("str_strip", 0, [1, 0], STR),
    "rstrip": ("str_strip", 0, [0, 1], STR),
    "startswith": ("str_startswith", 1, [], BOOL), "endswith": ("str_endswith", 1, [], BOOL),
    "find": ("str_find", 1, [0], INT), "count": ("str_count", 1, [], INT),
    "replace": ("str_replace", 2, [], STR), "join": ("str_join", 0, [], STR),
    "isdigit": ("str_isdigit", 0, [], BOOL), "isalpha": ("str_isalpha", 0, [], BOOL),
    "isspace": ("str_isspace", 0, [], BOOL), "isalnum": ("str_isalnum", 0, [], BOOL),
}
SPEC = re.compile(r"(?:(.)?([<>^=]))?([-+ ])?(#)?(0)?(\d+)?([,_])?(?:\.(\d+))?([a-zA-Z%])?")


class DataMixin:
    def take(self, v):
        """Like own(), for a value whose caller will still release it."""
        reg = self.own(v)
        v.owned = False
        return reg

    def check_keys(self, t, node, what="be a dict key"):
        t = resolve(t)
        ok = t in (INT, BOOL, STR) or isinstance(t, Var)
        if isinstance(t, TupleT):
            for e in t.elems:
                self.check_keys(e, node, what)
        elif not ok:
            raise CompileError(f"{show(t)} cannot {what} (use int, bool, str or tuples of those)", node)

    def check_sortable(self, t, node):
        t = resolve(t)
        if isinstance(t, (ListT, TupleT)):
            for e in ([t.elem] if isinstance(t, ListT) else t.elems):
                self.check_sortable(e, node)
        elif t not in (INT, BOOL, STR, FLOAT):
            raise CompileError(f"values of type {show(t)} cannot be ordered", node)

    # ---- literals and comprehensions ------------------------------------

    def expr_Tuple(self, n):
        vals = []
        for e in n.elts:
            if isinstance(e, ast.Starred):      # (*t, x): the items of a tuple, whose length is known
                packed = self.expr(e.value)
                t = self.known(packed, e)
                if not isinstance(t, TupleT):
                    raise CompileError(f"only a tuple can be spread with * inside a tuple, not {show(t)} "
                                       "(the number of items must be known when compiling)", e)
                vals += [self.field(packed.reg, i, typ) for i, typ in enumerate(t.elems)]
                self.release(packed)
            else:
                vals.append(self.expr(e))
        return self.make_tuple(vals, n)

    def make_tuple(self, vals, n):
        """A tuple of these values. Takes them over."""
        types = [v.type for v in vals]
        if any(resolve(t) is NONE for t in types):
            raise CompileError("a tuple item has no value", n)
        if len(vals) > 60:
            raise CompileError("tuples of more than 60 items are not supported", n)
        typ = TupleT(types)
        mask = self.lazy(lambda: sum(1 << i for i, t in enumerate(types) if is_ref(t)))
        rec = self.rt("record_new", self.const(len(vals)), mask, typ=typ)
        for i, v in enumerate(vals):
            self.emit("store", srcs=[self.own(v), rec], extra=(FIELDS + 8 * i, 8))
        return Val(rec, typ, owned=True)

    def expr_List(self, n):
        if any(isinstance(e, ast.Starred) for e in n.elts):     # [*a, x, *b]: the pieces, joined
            acc, run = None, []
            for e in n.elts + [None]:
                if e is not None and not isinstance(e, ast.Starred):
                    run.append(e)
                    continue
                pieces = [self.expr_List(ast.copy_location(ast.List(run, ast.Load()), n))] if run else []
                if e is not None:
                    pieces.append(self.new_list(e.value))
                for piece in pieces:
                    acc = piece if acc is None else self.binop(n, ast.Add, acc, piece)
                run = []
            return acc
        elem = Var()
        typ = ListT(elem)
        count = len(n.elts)
        lst = self.rt("list_new", self.const(count), self.kind(elem), typ=typ)
        if count:
            items = self.load(lst, ITEMS)
            for i, e in enumerate(n.elts):
                if isinstance(e, ast.Starred):
                    raise CompileError("unpacking inside a list is not supported", e)
                v = self.expr(e)
                if resolve(v.type) is NONE or not accept(elem, v.type):
                    raise CompileError(
                        f"all items of a list must have the same type, not {show(elem)} and {show(v.type)}", e)
                self.emit("storeidx", srcs=[self.own(v), items, self.const(i)])
            self.emit("store", srcs=[self.const(count), lst], extra=(LEN, 8))
        return Val(lst, typ, owned=True)

    def expr_Set(self, n):
        typ = SetT(Var())
        s = self.rt("dict_new", typ=typ)
        for e in n.elts:
            if isinstance(e, ast.Starred):      # {*a, x}: every item of a
                items = self.new_list(e.value)
                if not accept(typ.elem, resolve(items.type).elem):
                    raise CompileError(f"cannot put the items of {show(items.type)} into {show(typ)}", e)
                self.check_keys(typ.elem, e, "be in a set")
                self.rt("set_add_all", s, items.reg, self.desc(typ.elem), self.isref(typ.elem), typ=NONE)
                self.release(items)
            else:
                self.set_store(s, typ, self.expr(e), e)
        return Val(s, typ, owned=True)

    def set_store(self, s, typ, item, node):
        """s.add(item). Takes over item."""
        if resolve(item.type) is NONE or not accept(typ.elem, item.type):
            raise CompileError(f"cannot put {show(item.type)} into {show(typ)}", node)
        self.check_keys(typ.elem, node, "be in a set")
        self.rt("dict_set", s, self.own(item), self.const(0), self.desc(typ.elem), self.isref(typ.elem), typ=NONE)

    def isref(self, t):
        return self.lazy(lambda: 1 if is_ref(t) else 0)

    def as_set(self, v, node):
        """v as a set register and whether it is a new one: a set as it is, any other iterable turned into one."""
        t = self.known(v, node)
        if isinstance(t, SetT):
            self.not_none(v)
            return v
        if isinstance(t, ListT):
            self.not_none(v)
            items, made = v, False
        else:       # a str, a dict: through a list of its items (the caller still releases v itself)
            items, made = self.listed(Val(v.reg, v.type), node), True
        elem = resolve(items.type).elem
        self.check_keys(elem, node, "be in a set")
        typ = SetT(elem)
        reg = self.rt("set_from", items.reg, self.desc(elem), self.isref(elem), typ=typ)
        if made:
            self.release(items)
        return Val(reg, typ, owned=True)

    def expr_Dict(self, n):
        typ = DictT(Var(), Var())
        d = self.rt("dict_new", typ=typ)
        for k, v in zip(n.keys, n.values):
            if k is None:       # {**other}: every entry of other
                other = self.expr(v)
                if not isinstance(self.known(other, v), DictT) or not unify(typ, other.type):
                    raise CompileError(f"cannot put the entries of {show(other.type)} into {show(typ)}", v)
                self.not_none(other)
                self.check_keys(typ.key, v)
                flags = self.lazy(lambda: (1 if is_ref(typ.key) else 0) + (2 if is_ref(typ.val) else 0))
                self.rt("dict_merge", d, other.reg, self.desc(typ.key), flags, typ=NONE)
                self.release(other)
            else:
                self.dict_store(d, typ, self.expr(k), self.expr(v), n)
        return Val(d, typ, owned=True)

    def dict_store(self, d, typ, key, val, node):
        """d[key] = val. Takes over key and val."""
        if resolve(val.type) is NONE or not accept(typ.key, key.type) or not accept(typ.val, val.type):
            raise CompileError(f"cannot store {show(key.type)}: {show(val.type)} in {show(typ)}", node)
        self.check_keys(typ.key, node)
        flags = self.lazy(lambda: (1 if is_ref(typ.key) else 0) + (2 if is_ref(typ.val) else 0))
        self.rt("dict_set", d, self.own(key), self.own(val), self.desc(typ.key), flags, typ=NONE)

    def comprehension(self, n, item):
        """Run item() once for every round of the comprehension's loops."""
        saved = self.shadow([name for g in n.generators for name in target_names(g.target)])

        def nest(i):
            if i == len(n.generators):
                item()
                return
            g = n.generators[i]

            def body():
                for cond in g.ifs:
                    self.jump_if(cond, self.s.loops[-1][0], False)
                nest(i + 1)

            self.loop(g.target, g.iter, body, n)

        nest(0)
        self.unshadow(saved)

    def expr_ListComp(self, n):
        elem = Var()
        typ = ListT(elem)
        lst = self.rt("list_new", self.const(0), self.kind(elem), typ=typ)

        def item():
            v = self.expr(n.elt)
            if resolve(v.type) is NONE or not accept(elem, v.type):
                raise CompileError("all items of a list must have the same type", n)
            self.rt("list_append", lst, self.own(v), self.kind(elem), typ=NONE)

        self.comprehension(n, item)
        return Val(lst, typ, owned=True)

    expr_GeneratorExp = expr_ListComp   # generators are built in full, as lists

    def expr_SetComp(self, n):
        typ = SetT(Var())
        s = self.rt("dict_new", typ=typ)
        self.comprehension(n, lambda: self.set_store(s, typ, self.expr(n.elt), n))
        return Val(s, typ, owned=True)

    def expr_DictComp(self, n):
        typ = DictT(Var(), Var())
        d = self.rt("dict_new", typ=typ)
        self.comprehension(n, lambda: self.dict_store(d, typ, self.expr(n.key), self.expr(n.value), n))
        return Val(d, typ, owned=True)

    # ---- subscripts -----------------------------------------------------

    def element(self, base, index, node):
        """Bounds-check base[index] for a list; returns (items pointer, index >= 0)."""
        length = self.load(base.reg, LEN)
        read = self.s.fn.code[-1]
        i, ok = index.reg, self.label()
        if index.const is None or index.const < 0:
            # One comparison in the usual case: read as unsigned, an index below the length is
            # in range and not negative. Only what fails that is looked at again.
            i, bad = self.new(INT), self.label()
            self.emit("mov", i, [index.reg])
            self.emit("br", srcs=[i, length], extra=("lo", ok))
            self.emit("bri", srcs=[i], extra=("ge", 0, bad))
            self.emit("add", i, [i, length])
            self.emit("br", srcs=[i, length], extra=("lo", ok))
            self.place(bad)
        else:
            self.emit("br", srcs=[i, length], extra=("lo", ok))
        # The check that the list is not None, once more, where it costs nothing: ir.hoist can
        # then take the first one out of a loop (it reads the length of None as 0, which no
        # index is below, so None arrives here).
        v, guard = self.guard_of.pop(id(base), (None, None))
        if v is base:
            self.emit("nonnull", srcs=[base.reg], extra=guard.extra)
            self.s.fn.guards.append((guard, read))
        self.throw_new("IndexError", "list index out of range", node)
        self.place(ok)
        return self.load(base.reg, ITEMS), i

    def container(self, v, node, action):
        t = self.known(v, node)
        if not isinstance(t, (ListT, DictT, ObjT)):
            hint = " (strings and tuples cannot be changed)" if t is STR or isinstance(t, TupleT) else ""
            raise CompileError(f"cannot {action} {show(t)}{hint}", node)
        if not isinstance(t, ObjT):
            self.not_none(v)
        return t

    def proven_item(self, n):
        """For a subscript that a test in front of its loop covers (kernels.py, ProvenMixin): where the
        list's items are, the register of the index and the list's type. None for any other."""
        at = self.proven.get(id(n))
        if at is None:
            return None
        index = self.s.locals.get(at[2])
        if index is None:           # the loop variable is not a local of this function: read it where it is
            index = self.numeric(self.expr(ast.copy_location(ast.Name(at[2], ast.Load()), n)), n).reg
        return at[0], index, at[1]

    def expr_Subscript(self, n):
        known = self.proven_item(n)
        if known is not None:
            items, i, t = known
            item = Val(self.new(t.elem), t.elem)
            self.emit("loadidx", item.reg, [items, i])
            self.own(item)
            item.owned = True
            return item
        base = self.expr(n.value)
        t = self.known(base, n.value)
        if isinstance(n.slice, ast.Slice):
            sl = n.slice
            if sl.step is not None or not (t is STR or isinstance(t, ListT)):
                raise CompileError(f"this slice of {show(t)} is not supported", n)
            self.not_none(base)
            lo = self.int_reg(sl.lower) if sl.lower is not None else self.const(0)
            hi = self.int_reg(sl.upper) if sl.upper is not None else self.const(BIG)
            reg = self.rt("str_slice" if t is STR else "list_slice", base.reg, lo, hi, typ=t)
            self.release(base)
            return Val(reg, t, owned=True)
        if isinstance(t, ObjT):
            return self.invoke(base, "__getitem__", [self.expr(n.slice)], n)
        self.not_none(base)
        index = self.expr(n.slice)
        if isinstance(t, DictT):
            if not accept(t.key, index.type):
                raise CompileError(f"{show(t)} has no keys of type {show(index.type)}", n)
            item = Val(self.rt("dict_get", base.reg, index.reg, self.desc(t.key), typ=t.val), t.val)
            self.own(item)
            item.owned = True
            self.release(index)
        elif isinstance(t, TupleT):
            i = index.const
            if i is None and t.elems and all(unify(t.elems[0], e) for e in t.elems[1:]):
                # a computed index: fine when every item has the same type
                count = self.const(len(t.elems))
                at, ok = self.new(INT), self.label()
                self.emit("mov", at, [self.numeric(index, n.slice).reg])
                self.emit("bri", srcs=[at], extra=("ge", 0, ok))
                self.emit("add", at, [at, count])
                self.place(ok)
                ok = self.label()
                self.emit("br", srcs=[at, count], extra=("lo", ok))
                self.throw_new("IndexError", "tuple index out of range", n)
                self.place(ok)
                slots = self.new(INT)
                self.emit("addi", slots, [base.reg], FIELDS)
                item = Val(self.new(t.elems[0]), t.elems[0])
                self.emit("loadidx", item.reg, [slots, at])
                self.own(item)
                item.owned = True
            elif i is None or not -len(t.elems) <= i < len(t.elems):
                raise CompileError("a tuple whose items have different types needs a constant index "
                                   "that is in range", n)
            else:
                item = self.field(base.reg, i % len(t.elems), t.elems[i])
        elif t is STR:
            self.numeric(index, n.slice)
            item = Val(self.rt("str_index", base.reg, index.reg, typ=STR), STR, owned=True)
        elif isinstance(t, ListT):
            items, i = self.element(base, self.numeric(index, n.slice), n)
            item = Val(self.new(t.elem), t.elem)
            self.emit("loadidx", item.reg, [items, i])
            self.own(item)
            item.owned = True
        else:
            raise CompileError(f"{show(t)} cannot be indexed", n)
        self.release(base)
        return item

    def store_item(self, t, items, i, new):
        if maybe_ref(t.elem):
            old = self.new(t.elem)
            self.emit("loadidx", old, [items, i])
            self.emit("storeidx", srcs=[new, items, i])
            self.emit("decref", srcs=[old])
        else:
            self.emit("storeidx", srcs=[new, items, i])

    def assign_subscript(self, target, val):
        if isinstance(target.slice, ast.Slice):
            raise CompileError("assigning to a slice is not supported", target)
        known = self.proven_item(target)
        if known is not None:
            items, i, t = known
            if resolve(val.type) is NONE or not accept(t.elem, val.type):
                raise CompileError(f"cannot put {show(val.type)} into {show(t)}", target)
            self.store_item(t, items, i, self.own(val))
            return
        base = self.expr(target.value)
        t = self.container(base, target, "assign to an item of")
        index = self.expr(target.slice)
        if isinstance(t, ObjT):
            self.release(self.invoke(base, "__setitem__", [index, val], target))
            return
        if isinstance(t, DictT):
            self.dict_store(base.reg, t, index, val, target)
        else:
            if resolve(val.type) is NONE or not accept(t.elem, val.type):
                raise CompileError(f"cannot put {show(val.type)} into {show(t)}", target)
            items, i = self.element(base, self.numeric(index, target.slice), target)
            self.store_item(t, items, i, self.own(val))
        self.release(base)

    def aug_subscript(self, n):
        target, op = n.target, type(n.op)
        known = self.proven_item(target)
        if known is not None:
            items, i, t = known
            value = self.expr(n.value)
            old = Val(self.new(t.elem), t.elem)
            self.emit("loadidx", old.reg, [items, i])
            result = self.binop(n, op, old, value)
            if not accept(t.elem, result.type):
                raise CompileError(f"cannot put {show(result.type)} into {show(t)}", n)
            self.store_item(t, items, i, self.own(result))
            return
        base = self.expr(target.value)
        t = self.container(base, target, "assign to an item of")
        index = self.expr(target.slice)
        value = self.expr(n.value)
        if isinstance(t, DictT):
            if not accept(t.key, index.type):
                raise CompileError(f"{show(t)} has no keys of type {show(index.type)}", n)
            old = Val(self.rt("dict_get", base.reg, index.reg, self.desc(t.key), typ=t.val), t.val)
            self.dict_store(base.reg, t, index, self.binop(n, op, old, value), n)
        elif isinstance(t, ListT):
            items, i = self.element(base, self.numeric(index, target.slice), target)
            old = Val(self.new(t.elem), t.elem)
            self.emit("loadidx", old.reg, [items, i])
            result = self.binop(n, op, old, value)
            if not accept(t.elem, result.type):
                raise CompileError(f"cannot put {show(result.type)} into {show(t)}", n)
            self.store_item(t, items, i, self.own(result))
        else:
            raise CompileError("augmented assignment to an item of an object is not supported", n)
        self.release(base)

    def delete_item(self, target):
        base = self.expr(target.value)
        t = self.container(base, target, "delete an item of")
        index = self.expr(target.slice)
        if isinstance(t, DictT):
            old = self.rt("dict_remove", base.reg, index.reg, self.desc(t.key), typ=t.val)
            self.release(Val(old, t.val, owned=True))
            self.release(index)
        elif isinstance(t, ListT):
            old = self.rt("list_pop", base.reg, self.numeric(index, target).reg, typ=t.elem)
            self.release(Val(old, t.elem, owned=True))
        else:
            raise CompileError("deleting an item of an object is not supported", target)
        self.release(base)

    def unpack(self, target, val):
        """a, b = val"""
        val = self.drained(val, target)     # a generator gives all it has
        t = self.known(val, target)
        count = len(target.elts)
        self.not_none(val)
        stars = [i for i, e in enumerate(target.elts) if isinstance(e, ast.Starred)]
        if stars:
            self.unpack_star(target, val, t, stars[0])
            self.release(val)
            return
        if isinstance(t, TupleT):
            if len(t.elems) != count:
                raise CompileError(f"cannot unpack {len(t.elems)} values into {count} names", target)
            for i, e in enumerate(target.elts):
                self.assign(e, self.field(val.reg, i, t.elems[i]))
        elif isinstance(t, ListT):
            self.rt("unpack_check", val.reg, self.const(count), typ=NONE)
            for i, e in enumerate(target.elts):
                item = Val(self.new(t.elem), t.elem)
                self.emit("loadidx", item.reg, [self.load(val.reg, ITEMS), self.const(i)])
                self.own(item)
                item.owned = True
                self.assign(e, item)
        else:
            raise CompileError(f"cannot unpack {show(t)}", target)
        self.release(val)

    def unpack_star(self, target, val, t, star):
        """first, *middle, last = val"""
        elts = target.elts
        after = len(elts) - star - 1
        if isinstance(t, TupleT):
            n = len(t.elems)
            if n < len(elts) - 1:
                raise CompileError(f"cannot unpack {n} values into at least {len(elts) - 1} names", target)
            for i in list(range(star)) + list(range(n - after, n)):
                self.assign(elts[i if i < star else i - n + len(elts)], self.field(val.reg, i, t.elems[i]))
            middle = self.listed(self.make_tuple([self.field(val.reg, i, t.elems[i]) for i in range(star, n - after)],
                                                 target), target)
            self.assign(elts[star].value, middle)
            return
        if not isinstance(t, ListT):
            raise CompileError(f"cannot unpack {show(t)}", target)
        length = self.rt("unpack_least", val.reg, self.const(len(elts) - 1))
        for i, e in enumerate(elts):
            if i == star:
                continue
            at = self.const(i)
            if i > star:        # counted from the end
                at = self.new(INT)
                self.emit("subi", at, [length], len(elts) - i)
            item = Val(self.new(t.elem), t.elem)
            self.emit("loadidx", item.reg, [self.load(val.reg, ITEMS), at])
            self.own(item)
            item.owned = True
            self.assign(e, item)
        upto = self.new(INT)
        self.emit("subi", upto, [length], after)
        rest = self.rt("list_slice", val.reg, self.const(star), upto, typ=t)
        self.assign(elts[star].value, Val(rest, t, owned=True))

    def contains(self, n, left, right):
        """Register that is non-zero iff `left in right`."""
        if isinstance(right, (ast.Tuple, ast.List, ast.Set)) and isinstance(left, (ast.Name, ast.Constant)):
            # x in (a, b, c) is x == a or x == b or x == c
            result, done = self.new(INT), self.label()
            self.emit("const", result, extra=1)
            for e in right.elts:
                test = ast.copy_location(ast.Compare(left, [ast.Eq()], [e]), n)
                self.jump_if(test, done, True)
            self.emit("const", result, extra=0)
            self.place(done)
            return result
        item = self.expr(left)
        if isinstance(right, (ast.Tuple, ast.Set)):
            right = ast.copy_location(ast.List(right.elts, ast.Load()), right)
        box = self.expr(right)
        t = self.known(box, right)
        if isinstance(t, ObjT):
            return self.invoke(box, "__contains__", [item], n).reg
        if isinstance(t, GenT):
            return self.gen_contains(item, box, t, n)
        self.not_none(box)
        result = self.new(INT)
        if t is STR and unify(item.type, STR):
            self.emit("cseti", result, [self.rt("str_find", box.reg, item.reg, self.const(0))], ("ge", 0))
        elif isinstance(t, ListT) and accept(t.elem, item.type):
            found = self.rt("list_find", box.reg, item.reg, self.desc(t.elem))
            self.emit("cseti", result, [found], ("ge", 0))
        elif isinstance(t, DictT) and accept(t.key, item.type):
            self.emit("mov", result, [self.rt("dict_lookup", box.reg, item.reg, self.desc(t.key))])
        elif isinstance(t, SetT) and accept(t.elem, item.type):
            self.emit("mov", result, [self.rt("dict_lookup", box.reg, item.reg, self.desc(t.elem))])
        else:
            raise CompileError(f"'in' is not supported between {show(item.type)} and {show(t)}", n)
        self.release(item)
        self.release(box)
        return result

    # ---- strings --------------------------------------------------------

    def to_str(self, v, node, quoted=False):
        """str(v), or repr(v) if quoted."""
        t = resolve(v.type)
        if t is STR and not quoted:     # str(None) is "None"
            reg, skip = self.new(STR), self.label()
            self.emit("mov", reg, [v.reg])
            self.emit("bri", srcs=[reg], extra=("ne", 0, skip))
            self.emit("addr", reg, extra=self.string("None"))
            self.place(skip)
            return Val(reg, STR, owned=v.owned)
        if t is INT:
            return Val(self.rt("str_from_int", v.reg, typ=STR), STR, owned=True)
        if t is FLOAT:
            return Val(self.rt("float_str", v.reg, typ=STR), STR, owned=True)
        reg = self.rt("to_str", v.reg, self.desc(v.type), self.const(1 if quoted else 0), typ=STR)
        self.release(v)
        return Val(reg, STR, owned=True)

    def plain(self, part):
        return part.conversion == -1 and part.format_spec is None

    def formatted(self, part):
        """One {...} of an f-string, as a str."""
        if part.conversion not in (-1, 114, 115):
            raise CompileError("this f-string conversion is not supported", part)
        v = self.expr(part.value)
        if part.format_spec is None:
            return self.to_str(v, part, quoted=part.conversion == 114)
        pieces = part.format_spec.values
        spec = pieces[0].value if len(pieces) == 1 and isinstance(pieces[0], ast.Constant) else None
        m = SPEC.fullmatch(spec) if spec is not None else None
        if m is None:
            raise CompileError("this format spec is not supported (one that is computed while the program runs, "
                               "or one Python would not accept either)", part)
        fill, align, sign, alt, zero, width, sep, places, kind = m.groups()

        def bad(why):
            return CompileError(f"format spec '{spec}': {why}", part)

        def helper(name, *args):
            vals = [a if isinstance(a, Val) else Val(self.str_lit(a), STR) if isinstance(a, str)
                    else Val(self.const(int(a), BOOL), BOOL) if isinstance(a, bool) else self.int_val(a) for a in args]
            return self.call_template(self.prelude_module(part).funcs[name], vals, part)

        if part.conversion != -1:       # !r and !s make a str first
            v = self.to_str(v, part, quoted=part.conversion == 114)
        t = resolve(v.type)
        number = t in (INT, BOOL, FLOAT)
        if not number:
            if sign or alt or sep or align == "=" or kind not in (None, "s"):
                raise bad(f"that only works on numbers, and this is {show(t)}")
            s = self.to_str(v, part)
            if places is not None:
                s = helper("clip", s, int(places))
        elif t is not FLOAT and kind in (None, "d", "x", "X", "o", "b"):
            if places is not None:
                raise bad("a precision is not allowed for an integer")
            if kind in (None, "d"):
                s = Val(self.rt("str_from_int", v.reg, typ=STR), STR, owned=True)
            else:
                if sep == ",":
                    raise bad("',' cannot be used with this presentation; '_' can")
                s = helper("int_base", Val(v.reg, INT), {"x": 16, "X": 16, "o": 8, "b": 2}[kind], kind == "X", bool(alt))
        elif kind in (None, "f", "F", "e", "E", "g", "G", "%"):
            x = Val(self.as_float(v, part), FLOAT)
            digits = int(places) if places is not None else 6
            if kind is None:
                if places is None:
                    s = Val(self.rt("float_str", x.reg, typ=STR), STR, owned=True)
                else:
                    s = helper("general", x, digits, bool(alt), True)
            elif kind in "fF%":
                if alt and digits == 0:
                    raise bad("'#' with no decimals is not supported")
                if kind == "%":
                    hundred = self.new(FLOAT)
                    self.emit("fmul", hundred, [x.reg, self.float_val(100.0).reg])
                    x = Val(hundred, FLOAT)
                s = Val(self.rt("float_fixed", x.reg, self.const(digits), typ=STR), STR, owned=True)
            elif kind in "eE":
                s = helper("sci", x, digits, bool(alt))
            else:
                s = helper("general", x, digits, bool(alt), False)
            if kind in ("F", "E", "G"):
                s = helper("upper", s)
        else:
            raise bad(f"'{kind}' is not a presentation Party has for {show(t)}")
        if number:
            if sep:
                if width and (zero or align == "="):
                    raise bad("padding inside the number together with a separator is not supported")
                s = helper("group", s, sep, 4 if kind in ("x", "X", "o", "b") else 3)
            if kind == "%":
                s = self.concat(s, Val(self.str_lit("%"), STR))
            if sign in ("+", " "):
                s = helper("with_sign", s, sign)
        if not width:
            return s
        if number and (align == "=" or (zero and align is None)):
            return helper("pad_number", s, int(width), fill or ("0" if zero else " "))
        fill = fill or ("0" if zero else " ")
        align = align or (">" if number else "<")
        reg = self.rt("str_pad", s.reg, self.const(int(width)), self.const(ord(align)), self.const(ord(fill)),
                      typ=STR)
        self.release(s)
        return Val(reg, STR, owned=True)

    def concat(self, a, b):
        reg = self.rt("str_concat", a.reg, b.reg, typ=STR)
        self.release(a)
        self.release(b)
        return Val(reg, STR, owned=True)

    def expr_JoinedStr(self, n):
        acc = None
        for part in n.values:
            if isinstance(part, ast.Constant):
                v = Val(self.str_lit(part.value, part), STR)
            else:
                v = self.formatted(part)
            if acc is None:
                acc = v
            else:
                reg = self.rt("str_concat", acc.reg, v.reg, typ=STR)
                self.release(acc)
                self.release(v)
                acc = Val(reg, STR, owned=True)
        return acc or Val(self.str_lit(""), STR)

    # ---- methods of built-in types --------------------------------------

    def method_call(self, n):
        name = n.func.attr
        recv = self.expr(n.func.value)
        t = self.known(recv, n.func.value)
        if isinstance(t, ObjT):
            owner = t.cls
            while owner is not None and not t.cls.find(name):   # obj.helper(...): a static or class method
                lifted = self.funcs.get(f"{owner.name}__{name}")
                if lifted is not None:
                    self.release(recv)
                    return self.call_template(lifted, self.bind_args(lifted, n), n)
                owner = owner.base
            return self.object_method(recv, name, n)
        family = "str" if t is STR else "list" if isinstance(t, ListT) else "dict" if isinstance(t, DictT) \
            else "set" if isinstance(t, SetT) else "gen" if isinstance(t, GenT) else ""
        handler = getattr(self, f"m_{family}_{name}", None)
        if handler is None and not (family == "str" and name in STR_METHODS):
            raise CompileError(f"{show(t)} has no supported method '{name}'", n)
        if n.keywords and (family, name) != ("list", "sort"):
            raise CompileError("keyword arguments are not supported here", n)
        self.not_none(recv, "attr")
        if family == "str" and name == "join":
            self.keep_lists(n)      # ", ".join(str(x) for x in xs) builds the list at once
        args = [self.expr(a) for a in n.args]
        result = handler(recv, t, args, n) if handler else self.str_method(recv, name, args, n)
        for v in [recv] + args:
            self.release(v)
        return result

    def arity(self, n, args, *counts):
        if len(args) not in counts:
            raise CompileError(f"{n.func.attr}() takes {' or '.join(str(c) for c in counts)} arguments", n)

    def str_method(self, recv, name, args, n):
        fn, count, extra, ret = STR_METHODS[name]
        if name == "join":
            self.arity(n, args, 1)
            args[0] = self.drained(args[0], n)
            if not unify(args[0].type, ListT(STR)):
                raise CompileError("join() needs a list of str", n)
        else:
            if fn == "str_strip":       # strip() or strip(chars)
                self.arity(n, args, 0, 1)
            else:
                self.arity(n, args, count)
            if not all(unify(a.type, STR) for a in args):
                raise CompileError(f"{name}() needs str arguments", n)
        regs = [recv.reg] + [a.reg for a in args] + [self.const(c) for c in extra]
        if fn == "str_strip" and not args:
            regs.insert(1, self.const(0))
        return Val(self.rt(fn, *regs, typ=ret), ret, owned=ret is STR)

    def m_str_split(self, recv, t, args, n):
        self.arity(n, args, 0, 1)
        if args and not unify(args[0].type, STR):
            raise CompileError("split() needs a str separator", n)
        typ = ListT(STR)
        return Val(self.rt("str_split", recv.reg, args[0].reg if args else self.const(0), typ=typ), typ, owned=True)

    def item_arg(self, t, v, n):
        if resolve(v.type) is NONE or not accept(t.elem, v.type):
            raise CompileError(f"{show(v.type)} does not fit in {show(t)}", n)
        return v

    def m_list_append(self, recv, t, args, n):
        self.arity(n, args, 1)
        self.rt("list_append", recv.reg, self.take(self.item_arg(t, args[0], n)), self.kind(t.elem), typ=NONE)
        return self.none_val()

    def m_list_insert(self, recv, t, args, n):
        self.arity(n, args, 2)
        index = self.numeric(args[0], n).reg
        self.rt("list_insert", recv.reg, index, self.take(self.item_arg(t, args[1], n)), self.kind(t.elem),
                typ=NONE)
        return self.none_val()

    def m_list_pop(self, recv, t, args, n):
        self.arity(n, args, 0, 1)
        index = self.numeric(args[0], n).reg if args else self.const(-1)
        return Val(self.rt("list_pop", recv.reg, index, typ=t.elem), t.elem, owned=True)

    def m_list_remove(self, recv, t, args, n):
        self.arity(n, args, 1)
        self.rt("list_remove", recv.reg, self.item_arg(t, args[0], n).reg, self.desc(t.elem), typ=NONE)
        return self.none_val()

    def m_list_index(self, recv, t, args, n):
        self.arity(n, args, 1)
        return Val(self.rt("list_index", recv.reg, self.item_arg(t, args[0], n).reg, self.desc(t.elem)), INT)

    def m_list_count(self, recv, t, args, n):
        self.arity(n, args, 1)
        return Val(self.rt("list_count", recv.reg, self.item_arg(t, args[0], n).reg, self.desc(t.elem)), INT)

    def m_list_reverse(self, recv, t, args, n):
        self.arity(n, args, 0)
        self.rt("list_reverse", recv.reg, typ=NONE)
        return self.none_val()

    def reverse_flag(self, n):
        for kw in n.keywords:
            if kw.arg != "reverse" or not (isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool)):
                raise CompileError("only reverse=True or reverse=False is supported here", n)
            return self.const(int(kw.value.value))
        return self.const(0)

    def m_list_sort(self, recv, t, args, n):
        self.arity(n, args, 0)
        if self.keyword(n, "key") is not None:
            self.check_keywords(n, "key", "reverse")
            fn = self.fn_arg(self.keyword(n, "key"))
            me = Val(recv.reg, recv.type)
            self.release(self.call_template(self.helper("sort_by", n), [me, fn, self.reverse_val(n)], n))
            return self.none_val()
        self.check_sortable(t.elem, n)
        self.rt("list_sort", recv.reg, self.desc(t.elem), self.reverse_flag(n), typ=NONE)
        return self.none_val()

    def m_list_extend(self, recv, t, args, n):
        self.arity(n, args, 1)
        args[0] = self.drained(args[0], n)
        if not unify(t, args[0].type):
            raise CompileError(f"cannot extend {show(t)} with {show(args[0].type)}", n)
        self.rt("list_extend_list", recv.reg, args[0].reg, typ=NONE)
        return self.none_val()

    def m_list_clear(self, recv, t, args, n):
        self.arity(n, args, 0)
        self.rt("list_clear", recv.reg, typ=NONE)
        return self.none_val()

    def m_list_copy(self, recv, t, args, n):
        self.arity(n, args, 0)
        return Val(self.rt("list_slice", recv.reg, self.const(0), self.const(BIG), typ=t), t, owned=True)

    def key_arg(self, t, v, n):
        if not accept(t.key, v.type):
            raise CompileError(f"{show(t)} has no keys of type {show(v.type)}", n)
        return v.reg

    def m_dict_get(self, recv, t, args, n):
        self.arity(n, args, 1, 2)
        if len(args) == 2 and not accept(t.val, args[1].type):
            raise CompileError(f"the default must be {show(t.val)}, not {show(args[1].type)}", n)
        if len(args) == 1 and is_ref(t.val) is False:
            raise CompileError(f"get() without a default could give None instead of {show(t.val)}; "
                               "pass a default", n)
        entry = self.rt("dict_lookup", recv.reg, self.key_arg(t, args[0], n), self.desc(t.key))
        result, found, done = self.new(t.val), self.label(), self.label()
        spare = args[1].reg if len(args) == 2 and args[1].owned else None
        self.emit("bri", srcs=[entry], extra=("ne", 0, found))
        self.emit("mov", result, [self.take(args[1]) if len(args) == 2 else self.const(0)])
        self.emit("jmp", extra=done)
        self.place(found)
        if spare is not None:   # the default was not needed
            self.emit("decref", srcs=[spare])
        self.emit("load", result, [entry], (16, 8))
        self.emit("incref", srcs=[result])
        self.place(done)
        return Val(result, t.val, owned=True)

    def m_dict_pop(self, recv, t, args, n):
        self.arity(n, args, 1, 2)
        key = self.key_arg(t, args[0], n)
        result = self.new(t.val)
        if len(args) == 2:
            if not accept(t.val, args[1].type):
                raise CompileError(f"the default must be {show(t.val)}, not {show(args[1].type)}", n)
            found, done = self.label(), self.label()
            spare = args[1].reg if args[1].owned else None
            entry = self.rt("dict_lookup", recv.reg, key, self.desc(t.key))
            self.emit("bri", srcs=[entry], extra=("ne", 0, found))
            self.emit("mov", result, [self.take(args[1])])
            self.emit("jmp", extra=done)
            self.place(found)
            if spare is not None:   # the default was not needed
                self.emit("decref", srcs=[spare])
        self.emit("mov", result, [self.rt("dict_remove", recv.reg, key, self.desc(t.key), typ=t.val)])
        if len(args) == 2:
            self.place(done)
        return Val(result, t.val, owned=True)

    def dict_view(self, recv, typ, what, n, args):
        self.arity(n, args, 0)
        return Val(self.rt("dict_list", recv.reg, self.const(what), typ=typ), typ, owned=True)

    def m_dict_keys(self, recv, t, args, n):
        return self.dict_view(recv, ListT(t.key), 0, n, args)

    def m_dict_values(self, recv, t, args, n):
        return self.dict_view(recv, ListT(t.val), 1, n, args)

    def m_dict_items(self, recv, t, args, n):
        return self.dict_view(recv, ListT(TupleT([t.key, t.val])), 2, n, args)

    def m_dict_clear(self, recv, t, args, n):
        self.arity(n, args, 0)
        self.rt("dict_clear", recv.reg, typ=NONE)
        return self.none_val()

    # ---- built-in functions ---------------------------------------------

    def args(self, n, *counts):
        if n.keywords or len(n.args) not in counts:
            raise CompileError(
                f"{n.func.id}() takes {' or '.join(str(c) for c in counts)} positional arguments", n)
        return [self.expr(a) for a in n.args]

    def new_list(self, node):
        """A new list holding the items of an iterable expression."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range" \
                and "range" not in self.funcs and 1 <= len(node.args) <= 3 and not node.keywords:
            regs = [self.int_reg(a) for a in node.args]
            start, stop = (self.const(0), regs[0]) if len(regs) == 1 else regs[:2]
            step = regs[2] if len(regs) == 3 else self.const(1)
            typ = ListT(INT)
            return Val(self.rt("list_range", start, stop, step, typ=typ), typ, owned=True)
        v = self.expr(node)
        if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.List)) and not isinstance(resolve(v.type), GenT):
            return v
        return self.listed(v, node)

    def listed(self, v, node):
        """A new list holding the items of an iterable value. Releases the value."""
        t = self.known(v, node)
        if isinstance(t, GenT):
            return self.drained(v, node)
        if not isinstance(t, ObjT):
            self.not_none(v)
        if t is STR:
            typ, reg = ListT(STR), self.rt("list_chars", v.reg)
        elif isinstance(t, DictT):
            typ, reg = ListT(t.key), self.rt("dict_list", v.reg, self.const(0))
        elif isinstance(t, SetT):
            typ, reg = ListT(t.elem), self.rt("dict_list", v.reg, self.const(0))
        elif isinstance(t, TupleT):
            elem = Var()
            if not all(unify(elem, e) for e in t.elems):
                raise CompileError(f"the items of {show(t)} have different types, so it cannot be walked through "
                                   "or turned into a list", node)
            typ, reg = ListT(elem), self.rt("tuple_list", v.reg, self.kind(elem))
        elif isinstance(t, ListT):
            typ, reg = t, self.rt("list_slice", v.reg, self.const(0), self.const(BIG))
        else:
            raise CompileError(f"cannot make a list from {show(t)}", node)
        reg.type = typ
        self.release(v)
        return Val(reg, typ, owned=True)

    def builtin_print(self, n):
        self.printed = True     # a Python host has to flush its own output before calling in
        opts = {"sep": " ", "end": "\n"}
        target, flush = None, False
        for kw in n.keywords:
            if kw.arg == "file":
                target = kw.value
            elif kw.arg == "flush" and isinstance(kw.value, ast.Constant):
                flush = bool(kw.value.value)
            elif kw.arg not in opts or not (isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)):
                raise CompileError("print() takes sep= and end= as string literals, file= and flush=", n)
            else:
                opts[kw.arg] = kw.value.value
        pieces = []  # literal text is merged, so it is written in one go

        def text(s):
            if pieces and isinstance(pieces[-1], str):
                pieces[-1] += s
            elif s:
                pieces.append(s)

        for i, arg in enumerate(n.args):
            if i:
                text(opts["sep"])
            for part in arg.values if isinstance(arg, ast.JoinedStr) else [arg]:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    text(part.value)
                else:
                    pieces.append(part)
        text(opts["end"])
        # Python evaluates every argument before it prints anything.
        vals = []
        for p in pieces:
            if isinstance(p, ast.FormattedValue):
                p = self.expr(p.value) if self.plain(p) else self.formatted(p)
            elif not isinstance(p, str):
                p = self.expr(p)
            vals.append(p)
        if target is not None:      # collect the text, then hand it to the file's write()
            self.rt("capture_begin", typ=NONE)
        for v in vals:
            if isinstance(v, str):
                self.rt("print_str", self.str_lit(v, n), typ=NONE)
                continue
            t = resolve(v.type)
            if t is INT:
                self.rt("print_int", v.reg, typ=NONE)
            elif t is STR:
                self.rt("print_str", v.reg, typ=NONE)
            else:
                self.rt("print_val", v.reg, self.desc(v.type), self.const(0), typ=NONE)
            self.release(v)
        if target is not None:
            text = Val(self.rt("capture_end", typ=STR), STR, owned=True)
            self.release(self.invoke(self.expr(target), "write", [text], n))
        if flush and target is None:
            self.rt("flush", typ=NONE)
        return self.none_val()

    def builtin_open(self, n):
        mod = self.find_module("_io", n)
        if mod.state == "new":
            self.lower_module(mod)
        self.run_module(mod)
        for kw in n.keywords:
            if kw.arg not in ("mode", "encoding"):
                raise CompileError(f"open() does not take {kw.arg}= yet", n)
        return self.construct(mod.classes["TextFile"], n)

    def builtin_iter(self, n):
        return self.args(n, 1)[0]   # only used where a list will do: `return iter(self.items)`

    def builtin_range(self, n):
        raise CompileError("range() can be used in a for loop or as list(range(...))", n)

    def builtin_enumerate(self, n):
        raise CompileError("enumerate() can only be used directly in a for loop", n)

    def builtin_len(self, n):
        v = self.args(n, 1)[0]
        t = self.known(v, n)
        if isinstance(t, ObjT):
            return self.invoke(v, "__len__", [], n)
        if not is_ref(t) or isinstance(t, GenT):
            raise CompileError(f"{show(t)} has no len()", n)
        self.not_none(v)
        reg = self.load(v.reg, LEN)
        self.release(v)
        return Val(reg, INT)

    def builtin_str(self, n):
        if not n.args:
            return Val(self.str_lit(""), STR)
        return self.to_str(self.args(n, 1)[0], n)

    def builtin_repr(self, n):
        return self.to_str(self.args(n, 1)[0], n, quoted=True)

    def builtin_float(self, n):
        v = self.args(n, 1)[0]
        if self.known(v, n) is not STR:
            return Val(self.as_float(v, n), FLOAT)
        reg = self.rt("float_parse", v.reg, typ=FLOAT)
        self.release(v)
        return Val(reg, FLOAT)

    def builtin___party_single(self, n):
        """The float rounded to the nearest float32: what NumPy's float32 arithmetic gives after every
        step. Not Python: party/arrays.py writes it into the functions it compiles."""
        v = self.args(n, 1)[0]
        out = self.new(FLOAT)
        self.emit("fsingle", out, [self.as_float(v, n)])
        return Val(out, FLOAT)

    def builtin_round(self, n):
        v = self.args(n, 1, 2)
        if len(v) == 2:     # round(x, places): a float stays a float, an int an int
            places = self.numeric(v[1], n)
            if self.known(v[0], n) is FLOAT:
                return Val(self.rt("float_round", v[0].reg, places.reg, typ=FLOAT), FLOAT)
            return self.call_template(self.prelude_module(n).funcs["round_int"], [self.numeric(v[0], n), places], n)
        if self.known(v[0], n) is not FLOAT:
            return Val(self.numeric(v[0], n).reg, INT)
        nearest = self.new(FLOAT)
        self.emit("frint", nearest, [v[0].reg], "n")    # ties go to the even neighbour, as in Python
        return Val(self.rt("float_to_int", nearest), INT)

    def builtin_int(self, n):
        v = self.args(n, 1)[0]
        if self.known(v, n) is FLOAT:
            return Val(self.rt("float_to_int", v.reg), INT)
        if self.known(v, n) is not STR:
            return Val(self.numeric(v, n).reg, INT)
        reg = self.rt("int_from_str", v.reg)
        self.release(v)
        return Val(reg, INT)

    def builtin_bool(self, n):
        reg = self.new(BOOL)
        self.emit("cseti", reg, [self.truth(self.args(n, 1)[0], n)], ("ne", 0))
        return Val(reg, BOOL)

    def builtin_ord(self, n):
        v = self.args(n, 1)[0]
        if self.known(v, n) is not STR:
            raise CompileError("ord() takes a str", n)
        reg = self.rt("str_ord", v.reg)
        self.release(v)
        return Val(reg, INT)

    def builtin_chr(self, n):
        v = self.numeric(self.args(n, 1)[0], n)
        return Val(self.rt("str_char", v.reg, typ=STR), STR, owned=True)

    def builtin_input(self, n):
        args = self.args(n, 0, 1)
        if args and not unify(args[0].type, STR):
            raise CompileError("input() takes a str prompt", n)
        reg = self.rt("input_line", args[0].reg if args else self.str_lit(""), typ=STR)
        for v in args:
            self.release(v)
        return Val(reg, STR, owned=True)

    def builtin_abs(self, n):
        v = self.args(n, 1)[0]
        if resolve(v.type) is FLOAT:
            reg = self.new(FLOAT)
            self.emit("and", reg, [v.reg, self.const(2 ** 63 - 1)])  # clear the sign bit
            return Val(reg, FLOAT)
        self.numeric(v, n)
        reg, skip = self.new(INT), self.label()
        self.emit("mov", reg, [v.reg])
        self.emit("bri", srcs=[reg], extra=("ge", 0, skip))
        self.emit("neg", reg, [reg])
        self.place(skip)
        return Val(reg, INT)

    def builtin_min(self, n, keep="le", sign=-1):
        if len(n.args) == 1 and self.keyword(n, "key") is not None:
            self.check_keywords(n, "key")
            v = self.new_list(n.args[0])
            fn = self.fn_arg(self.keyword(n, "key"))
            return self.call_template(self.helper("min_by" if sign < 0 else "max_by", n), [v, fn], n)
        if len(n.args) == 1 and not n.keywords:     # min(list)
            v = self.new_list(n.args[0]) if isinstance(n.args[0], ast.GeneratorExp) else self.expr(n.args[0])
            v = self.drained(v, n)
            t = self.known(v, n)
            if isinstance(t, (SetT, DictT, TupleT)):
                v = self.listed(v, n)
                t = resolve(v.type)
            if not isinstance(t, ListT):
                raise CompileError(f"{n.func.id}() of {show(t)} is not supported", n)
            self.check_sortable(t.elem, n)
            item = Val(self.rt("list_best", v.reg, self.desc(t.elem), self.const(sign), typ=t.elem), t.elem)
            self.own(item)
            item.owned = True
            self.release(v)
            return item
        if len(n.args) < 2 or n.keywords:
            raise CompileError(f"{n.func.id}() needs a list or at least two ints", n)
        vals = [self.expr(arg) for arg in n.args]
        typ = self.known(vals[0], n)
        if typ not in (INT, FLOAT) or any(self.known(v, n) is not typ for v in vals):
            raise CompileError(f"{n.func.id}() of several values needs all ints or all floats", n)
        best = self.new(typ)
        for i, v in enumerate(vals):
            skip = self.label()
            if i:   # a later value only wins when it is strictly smaller (or larger)
                if typ is INT:
                    self.branch(keep, best, v.reg, skip)
                else:       # ... and never when one of the two is nan: "not smaller" is not "greater or equal" then
                    self.branch({"le": "fpl", "ge": "fle"}[keep], v.reg, best, skip)
            self.emit("mov", best, [v.reg])
            self.place(skip)
        return Val(best, typ)

    def builtin_max(self, n):
        return self.builtin_min(n, "ge", 1)

    def list_arg(self, n, elem=None):
        """The single argument of sum(), any(), sorted() ... as a list."""
        if len(n.args) != 1:
            raise CompileError(f"{n.func.id}() takes one argument", n)
        v = self.expr(n.args[0])
        t = self.known(v, n)
        if isinstance(t, GenT):     # the caller asks it for one value after the other
            return v, t
        if isinstance(t, (SetT, DictT, TupleT)):    # their items, as a list
            v = self.listed(v, n)
            t = resolve(v.type)
        if not isinstance(t, ListT) or (elem is not None and not unify(t.elem, elem)):
            want = f"a list of {show(elem)}" if elem is not None else "a list"
            raise CompileError(f"{n.func.id}() needs {want}, not {show(t)}", n)
        return v, t

    def builtin_sum(self, n):
        if n.keywords:
            raise CompileError("sum() takes no keyword arguments", n)
        v, t = self.list_arg(n)
        if isinstance(t, GenT):
            return self.gen_reduce("sum", [v], n)
        if resolve(t.elem) is FLOAT:
            return self.prelude("sum_floats", [v], n)
        self.numeric(Val(None, t.elem), n, "a list of ints or floats")
        reg = self.rt("list_sum", v.reg)
        self.release(v)
        return Val(reg, INT)

    def any_all(self, n, wanted, cond):
        if n.keywords:
            raise CompileError(f"{n.func.id}() takes no keyword arguments", n)
        v, t = self.list_arg(n, BOOL)
        if isinstance(t, GenT):     # stops at the first value that decides
            return self.gen_reduce(n.func.id, [v], n)
        result = self.new(BOOL)
        found = self.rt("list_find", v.reg, self.const(wanted), self.desc(BOOL))
        self.emit("cseti", result, [found], (cond, 0))
        self.release(v)
        return Val(result, BOOL)

    def builtin_any(self, n):
        return self.any_all(n, 1, "ge")

    def builtin_all(self, n):
        return self.any_all(n, 0, "lt")

    def builtin_list(self, n):
        if not n.args and not n.keywords:
            typ = ListT(Var())
            return Val(self.rt("list_new", self.const(0), self.const(1), typ=typ), typ, owned=True)
        if len(n.args) != 1 or n.keywords:
            raise CompileError("list() takes at most one argument", n)
        return self.new_list(n.args[0])

    def builtin___cell_set(self, n):
        """Assignment to a variable that an inner function changes (see `nonlocal` in vals.py)."""
        cell = self.expr(n.args[0])
        t = self.known(cell, n)
        v = self.expr(n.args[1])
        if resolve(v.type) is NONE or not accept(t.elem, v.type):
            raise CompileError(f"cannot assign {show(v.type)} to a variable that holds {show(t.elem)}", n)
        self.rt("cell_set", cell.reg, self.own(v), self.kind(t.elem), typ=NONE)
        self.release(cell)
        return self.none_val()

    def builtin_set(self, n):
        if n.keywords or len(n.args) > 1:
            raise CompileError("set() takes at most one argument", n)
        if not n.args:
            typ = SetT(Var())
            return Val(self.rt("dict_new", typ=typ), typ, owned=True)
        arg = n.args[0]
        if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "range":
            v = self.new_list(arg)
        else:
            v = self.expr(arg)
        if isinstance(self.known(v, n), SetT):      # set(s) is a copy
            return self.m_set_copy(v, resolve(v.type), [], n, release=True)
        made = self.as_set(v, n)
        self.release(v)
        return made

    # ---- set methods ----------------------------------------------------

    def set_arg(self, t, v, n):
        if resolve(v.type) is NONE or not accept(t.elem, v.type):
            raise CompileError(f"{show(v.type)} does not fit in {show(t)}", n)
        self.check_keys(t.elem, n, "be in a set")
        return v

    def m_set_add(self, recv, t, args, n):
        self.arity(n, args, 1)
        self.rt("dict_set", recv.reg, self.take(self.set_arg(t, args[0], n)), self.const(0), self.desc(t.elem),
                self.isref(t.elem), typ=NONE)
        return self.none_val()

    def m_set_remove(self, recv, t, args, n):
        self.arity(n, args, 1)
        self.rt("dict_remove", recv.reg, self.set_arg(t, args[0], n).reg, self.desc(t.elem), typ=NONE)
        return self.none_val()

    def m_set_discard(self, recv, t, args, n):
        self.arity(n, args, 1)
        self.rt("set_discard", recv.reg, self.set_arg(t, args[0], n).reg, self.desc(t.elem), typ=NONE)
        return self.none_val()

    def m_set_pop(self, recv, t, args, n):
        self.arity(n, args, 0)
        return Val(self.rt("set_pop", recv.reg, typ=t.elem), t.elem, owned=True)

    def m_set_clear(self, recv, t, args, n):
        self.arity(n, args, 0)
        self.rt("dict_clear", recv.reg, typ=NONE)
        return self.none_val()

    def m_set_copy(self, recv, t, args, n, release=False):
        self.arity(n, args, 0) if not release else None
        reg = self.rt("set_op", recv.reg, recv.reg, self.desc(t.elem), self.isref(t.elem), self.const(1), typ=t)
        if release:
            self.release(recv)
        return Val(reg, t, owned=True)

    def set_combine(self, recv, t, args, n, op):
        """recv | arg and the like, as a new set; the argument may be any iterable."""
        self.arity(n, args, 1)
        other = self.as_set(args[0], n)
        if not unify(t, other.type):
            raise CompileError(f"{n.func.attr}() of {show(t)} and {show(other.type)}", n)
        reg = self.rt("set_op", recv.reg, other.reg, self.desc(t.elem), self.isref(t.elem), self.const(op), typ=t)
        if other is not args[0]:
            self.release(other)
        return Val(reg, t, owned=True)

    def m_set_union(self, recv, t, args, n):
        return self.set_combine(recv, t, args, n, 0)

    def m_set_intersection(self, recv, t, args, n):
        return self.set_combine(recv, t, args, n, 1)

    def m_set_difference(self, recv, t, args, n):
        return self.set_combine(recv, t, args, n, 2)

    def m_set_symmetric_difference(self, recv, t, args, n):
        return self.set_combine(recv, t, args, n, 3)

    def set_change(self, recv, t, args, n, op):
        result = self.set_combine(recv, t, args, n, op)
        self.rt("set_assign", recv.reg, result.reg, self.desc(t.elem), self.isref(t.elem), typ=NONE)
        return self.none_val()

    def m_set_update(self, recv, t, args, n):
        return self.set_change(recv, t, args, n, 0)

    def m_set_intersection_update(self, recv, t, args, n):
        return self.set_change(recv, t, args, n, 1)

    def m_set_difference_update(self, recv, t, args, n):
        return self.set_change(recv, t, args, n, 2)

    def m_set_symmetric_difference_update(self, recv, t, args, n):
        return self.set_change(recv, t, args, n, 3)

    def set_relation(self, recv, t, args, n, op, swap=False):
        self.arity(n, args, 1)
        other = self.as_set(args[0], n)
        if not unify(t, other.type):
            raise CompileError(f"{n.func.attr}() of {show(t)} and {show(other.type)}", n)
        a, b = (other, recv) if swap else (recv, other)
        reg = self.rt("set_rel", a.reg, b.reg, self.desc(t.elem), self.const(op), typ=BOOL)
        if other is not args[0]:
            self.release(other)
        return Val(reg, BOOL)

    def m_set_issubset(self, recv, t, args, n):
        return self.set_relation(recv, t, args, n, 0)

    def m_set_issuperset(self, recv, t, args, n):
        return self.set_relation(recv, t, args, n, 0, swap=True)

    def m_set_isdisjoint(self, recv, t, args, n):
        return self.set_relation(recv, t, args, n, 2)

    def builtin_dict(self, n):
        if n.args or n.keywords:
            raise CompileError("dict() with arguments is not supported; use {...}", n)
        typ = DictT(Var(), Var())
        return Val(self.rt("dict_new", typ=typ), typ, owned=True)

    def builtin_sorted(self, n):
        if len(n.args) != 1:
            raise CompileError("sorted() takes one argument", n)
        if self.keyword(n, "key") is not None:
            self.check_keywords(n, "key", "reverse")
            v = self.new_list(n.args[0])
            fn = self.fn_arg(self.keyword(n, "key"))
            return self.call_template(self.helper("sorted_by", n), [v, fn, self.reverse_val(n)], n)
        v = self.new_list(n.args[0])
        self.check_sortable(v.type.elem, n)
        self.rt("list_sort", v.reg, self.desc(v.type.elem), self.reverse_flag(n), typ=NONE)
        return v

    def builtin_reversed(self, n):
        if len(n.args) != 1 or n.keywords:
            raise CompileError("reversed() takes one argument", n)
        v = self.new_list(n.args[0])
        self.rt("list_reverse", v.reg, typ=NONE)
        return v

    def builtin_zip(self, n):
        a, b = self.args(n, 2)
        ta, tb = self.known(a, n), self.known(b, n)
        if isinstance(ta, GenT) or isinstance(tb, GenT):
            return self.gen_reduce("zip", [a, b], n)
        if not isinstance(ta, ListT) or not isinstance(tb, ListT):
            raise CompileError("zip() takes two lists", n)
        typ = ListT(TupleT([ta.elem, tb.elem]))
        reg = self.rt("list_zip", a.reg, b.reg, typ=typ)
        self.release(a)
        self.release(b)
        return Val(reg, typ, owned=True)
