"""Lowering of classes and exceptions.

An instance is a record whose slot 0 points at its class record. A method
that is defined in more than one class of a hierarchy is called through the
class record, so the object decides which one runs; any other method is
called directly.

Exceptions work like setjmp/longjmp: `try` saves the stack state in a handler
record, and raising restores it and jumps to the handler. A function that
contains `try` keeps all its values in memory, because registers do not
survive that jump. Frames an exception passes through are not cleaned up, so
what their locals held is leaked.
"""
import ast

from .lower_fn import STR_FUNCS
from .typesys import (BOOL, FLOAT, FnT, INT, NONE, STR, ClassInfo, CompileError, DictT, ListT, ObjT, SetT, TupleT, Var, accept,
                      common, detach, is_ref, is_subclass, mangle, maybe_ref, resolve, show, unify)
from .vals import C_SLOTS, FIELDS, Slot, Val

PRIMITIVE = {"int": (INT, BOOL), "bool": (BOOL,), "str": (STR,), "float": (FLOAT,)}
CONTAINER = {"list": ListT, "dict": DictT, "tuple": TupleT, "set": SetT}


class ClassMixin:
    # ---- classes --------------------------------------------------------

    def use_class(self, cls):
        while cls is not None and cls not in self.used_classes:
            self.used_classes.append(cls)
            cls = cls.base

    def cls_addr(self, cls):
        self.use_class(cls)
        reg = self.new(INT)
        self.emit("addr", reg, extra=cls.label)
        return reg

    def declare_class(self, node):
        if node.name in self.classes or node.name in self.funcs:
            raise CompileError(f"'{node.name}' is defined twice", node)
        if node.keywords or node.decorator_list or len(node.bases) > 1:
            raise CompileError("decorators, metaclasses and multiple inheritance are not supported", node)
        base = None
        if node.bases:
            b = node.bases[0]
            mod = self.as_module(b.value) if isinstance(b, ast.Attribute) else self.cur
            name = b.attr if isinstance(b, ast.Attribute) else getattr(b, "id", None)
            if mod is None or (name != "object" and name not in mod.classes):
                raise CompileError("the base class must be a class defined earlier", node)
            base = mod.classes.get(name)
        cls = self.classes[node.name] = ClassInfo(node.name, base, node)
        cls.label = "Lcls_" + mangle(self.cur.prefix + node.name)
        # class Box[T]: an annotation that names T says nothing about the type
        self.class_type_params = {tp.name for tp in getattr(node, "type_params", [])}
        for st in node.body:
            if isinstance(st, ast.FunctionDef):
                if len(st.decorator_list) == 1 and isinstance(st.decorator_list[0], ast.Name) \
                        and st.decorator_list[0].id == "property":
                    st.decorator_list = []      # obj.name calls it: see expr_Attribute
                    cls.__dict__.setdefault("properties", set()).add(st.name)
                cls.methods[st.name] = self.template(st, cls)
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is None:
                names = {x.id for x in ast.walk(st.annotation) if isinstance(x, ast.Name)}
                cls.fields.setdefault(st.target.id, Var() if names & self.class_type_params
                                      else self.annotation(st.annotation))
            elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) \
                    and st.targets[0].id == "__match_args__" and isinstance(st.value, (ast.Tuple, ast.List)) \
                    and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in st.value.elts):
                cls.match_args = [e.value for e in st.value.elts]   # for positional patterns in match
            elif not isinstance(st, ast.Pass) and not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant)):
                raise CompileError("a class body can only hold methods and annotated field names", st)
        for st in node.body:    # every `self.x = ...` in a method makes x a field
            if isinstance(st, ast.FunctionDef):
                me = st.args.args[0].arg
                for n in ast.walk(st):
                    if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) \
                            and isinstance(n.value, ast.Name) and n.value.id == me:
                        cls.fields.setdefault(n.attr, Var())
        self.class_type_params = set()
        if len(cls.fields) > 60:
            raise CompileError("a class can have at most 60 fields", node)

    def construct(self, cls, n):
        typ = ObjT(cls)
        fields = cls.fields
        count = self.lazy(lambda: len(fields) + 1)
        mask = self.lazy(lambda: sum(2 << i for i, t in enumerate(fields.values()) if is_ref(t)))
        obj = self.rt("record_new", count, mask, typ=typ)
        self.emit("store", srcs=[self.cls_addr(cls), obj], extra=(FIELDS, 8))
        me = Val(obj, typ)
        found = cls.find("__init__")
        if found:
            tmpl = found[1]
            self.release(self.call_template(tmpl, [me] + self.bind_args(tmpl, n, skip=1), n))
        elif cls.exception:
            self.exception_init(me, n)
        elif n.args or n.keywords:
            raise CompileError(f"{cls.name}() takes no arguments", n)
        self.instantiate(cls, n)
        return Val(obj, typ, owned=True)

    def exception_init(self, me, n):
        """Exception.__init__: keep str(argument) as the message."""
        if n.keywords or len(n.args) > 1:
            raise CompileError("an exception takes at most one argument", n)
        if n.args:      # str(KeyError("k")) is "'k'": a KeyError shows its key the way repr() does
            cls = resolve(me.type).cls
            quoted = is_subclass(cls, self.classes["KeyError"])
            self.set_field(me, "_msg", self.to_str(self.expr(n.args[0]), n, quoted=quoted), n)

    def instantiate(self, cls, n):
        """First creation of an instance: compile what the runtime may call on it."""
        if cls.instantiated:
            return
        cls.instantiated = True
        self.use_class(cls)
        for name, want in (("__str__", STR), ("__repr__", STR), ("__eq__", BOOL)):
            found = cls.find(name)
            if found:
                owner, tmpl = found
                types = [ObjT(owner)] + ([ObjT(cls)] if name == "__eq__" else [])
                if len(tmpl.params) != len(types):
                    raise CompileError(f"{name} takes the wrong number of arguments", tmpl.node)
                info = cls.special[name] = self.instance(tmpl, types, n)
                self.demand(info)
                if not unify(info.ret, want):
                    raise CompileError(f"{name} must return {show(want)}, not {show(info.ret)}", tmpl.node)
        self.fill_slots(cls.root(), n)

    def fill_slots(self, root, n):
        """Compile the implementations of virtual methods for every class that has instances."""
        for slot in list(root.slots.values()):
            for cls in root.subtree():
                found = cls.find(slot.name)
                if not cls.instantiated or slot.index in cls.vtable or not found:
                    continue
                owner, tmpl = found
                if len(tmpl.params) != len(slot.types) + 1:
                    raise CompileError(
                        f"every {slot.name}() in the hierarchy must take the same number of arguments", tmpl.node)
                info = cls.vtable[slot.index] = self.instance(tmpl, [ObjT(owner)] + slot.types, n)
                self.demand(info)
                if not unify(slot.ret, info.ret):
                    raise CompileError(
                        f"every {slot.name}() in the hierarchy must return the same type, "
                        f"not {show(slot.ret)} and {show(info.ret)}", tmpl.node)

    def is_self(self, v):
        info = self.s.info
        return info is not None and info.cls is not None and v.reg is self.s.all_locals[0]

    def null_check(self, v, name, node):
        if self.is_self(v):
            return
        ok = self.label()
        self.emit("bri", srcs=[v.reg], extra=("ne", 0, ok))
        self.throw_new("AttributeError", f"'NoneType' object has no attribute '{name}'", node)
        self.place(ok)

    def instance_type(self, v, name, node):
        t = self.known(v, node)
        if not isinstance(t, ObjT):
            raise CompileError(f"{show(t)} has no attribute '{name}'", node)
        t.requires.append((name, node))
        return t

    def invoke(self, recv, name, args, n):
        """recv.name(args), with the arguments already evaluated."""
        t = self.instance_type(recv, name, n)
        cls = t.cls
        found = cls.find(name)
        if found is None:
            raise CompileError(f"{cls.name} has no method '{name}'", n)
        tmpl = found[1]
        if len(args) != len(tmpl.params) - 1:
            raise CompileError(f"{name}() takes {len(tmpl.params) - 1} arguments but {len(args)} were given", n)
        self.null_check(recv, name, n)
        if sum(1 for c in cls.root().subtree() if name in c.methods) < 2:
            return self.call_template(tmpl, [recv] + args, n)
        # Defined in several classes: the object picks the implementation.
        types = [detach(a.type) for a in args]
        key = (name, tuple(show(x) for x in types))
        if key not in cls.slots:
            cls.slots[key] = Slot(len(cls.slots), name, types, Var())
        slot = cls.slots[key]
        self.fill_slots(cls.root(), n)
        fn = self.load(self.load(recv.reg, FIELDS), C_SLOTS + 8 * slot.index)
        regs = [self.own(recv)] + [self.own(a) for a in args]
        dst = self.new(slot.ret)
        self.emit("callr", dst, [fn] + regs)
        return Val(dst, slot.ret, owned=True)

    def object_method(self, recv, name, n):
        t = self.instance_type(recv, name, n)
        found = t.cls.find(name)
        if found is None and isinstance(resolve(t.cls.fields.get(name)), FnT):
            index, typ = self.field_slot(recv, name, n)     # a field that holds a function
            fv = self.field(recv.reg, index, typ)
            self.release(recv)
            return self.call_fn(fv, n)
        if found is None:
            raise CompileError(f"{t.cls.name} has no method '{name}'", n)
        return self.invoke(recv, name, self.bind_args(found[1], n, skip=1), n)

    def super_call(self, n):
        info, name = self.s.info, n.func.attr
        if info is None or info.cls is None or n.func.value.args:
            raise CompileError("super() is only supported without arguments, inside a method", n)
        reg = self.s.all_locals[0]     # self: the first parameter (a generator's body has none of its own)
        me = Val(reg, reg.type)
        base = info.cls.base
        found = base.find(name) if base else None
        if found:
            return self.call_template(found[1], [me] + self.bind_args(found[1], n, skip=1), n)
        if name != "__init__":
            raise CompileError(f"no base class of {info.cls.name} has a method '{name}'", n)
        if base is not None and base.exception:
            self.exception_init(me, n)
        elif n.args or n.keywords:
            raise CompileError("the base class __init__ takes no arguments", n)
        return self.none_val()

    def field_slot(self, v, name, node):
        t = self.instance_type(v, name, node)
        if name not in t.cls.fields:
            what = "is a method, and methods are not values yet" if t.cls.find(name) else \
                "does not exist (fields are created by assigning to self.x in a method)"
            raise CompileError(f"{t.cls.name}.{name} {what}", node)
        self.null_check(v, name, node)
        return t.cls.field_index(name), t.cls.fields[name]

    def expr_Attribute(self, n):
        mod = self.as_module(n.value)
        if mod is not None:
            return self.module_attr(mod, n.attr, n)
        if isinstance(n.value, ast.Name) and n.value.id == "str" and n.attr in STR_FUNCS \
                and "str" not in self.s.local_names and "str" not in self.globals:
            return self.fn_ref(self.helper("s_" + n.attr, n))   # str.lower as a function
        v = self.expr(n.value)
        t = resolve(v.type)
        if isinstance(t, ObjT) and n.attr not in t.cls.fields:
            owner = t.cls
            while owner is not None:
                if n.attr in getattr(owner, "properties", ()):  # a @property: reading it calls the method
                    return self.invoke(v, n.attr, [], n)
                owner = owner.base
        index, typ = self.field_slot(v, n.attr, n)
        item = self.field(v.reg, index, typ)
        self.release(v)
        return item

    def set_field(self, obj, name, val, node):
        index, typ = self.field_slot(obj, name, node)
        if resolve(val.type) is NONE or not accept(typ, val.type):
            raise CompileError(f"field '{name}' is {show(typ)} and cannot be assigned {show(val.type)}", node)
        new = self.own(val)
        where = (FIELDS + 8 * index, 8)
        if maybe_ref(typ):
            old = self.new(typ)
            self.emit("load", old, [obj.reg], where)
            self.emit("store", srcs=[new, obj.reg], extra=where)
            self.emit("decref", srcs=[old])
        else:
            self.emit("store", srcs=[new, obj.reg], extra=where)

    def assign_attr(self, target, val):
        obj = self.expr(target.value)
        self.set_field(obj, target.attr, val, target)
        self.release(obj)

    def aug_attr(self, n):
        obj = self.expr(n.target.value)
        index, typ = self.field_slot(obj, n.target.attr, n)
        current = self.field(obj.reg, index, typ)
        self.set_field(obj, n.target.attr, self.binop(n, type(n.op), current, self.expr(n.value)), n)
        self.release(obj)

    def builtin_isinstance(self, n):
        if len(n.args) != 2 or n.keywords:
            raise CompileError("isinstance() takes two arguments", n)
        v = self.expr(n.args[0])
        t = resolve(v.type)
        names = n.args[1].elts if isinstance(n.args[1], ast.Tuple) else [n.args[1]]
        result = self.new(BOOL)
        self.emit("const", result, extra=0)
        for name in names:
            if not isinstance(name, ast.Name):
                raise CompileError("isinstance() needs class names", n)
            if name.id in PRIMITIVE or name.id in CONTAINER:
                if t in PRIMITIVE.get(name.id, ()) or (name.id in CONTAINER and isinstance(t, CONTAINER[name.id])):
                    self.emit("const", result, extra=1)
            elif name.id not in self.classes:
                raise CompileError(f"name '{name.id}' is not a class", n)
            elif isinstance(t, ObjT):
                skip = self.label()
                found = self.rt("is_instance", v.reg, self.cls_addr(self.classes[name.id]))
                self.emit("bri", srcs=[found], extra=("eq", 0, skip))
                self.emit("const", result, extra=1)
                self.place(skip)
        self.release(v)
        return Val(result, BOOL)

    # ---- exceptions -----------------------------------------------------

    def exc_classes(self, node):
        if node is None:
            return []
        out = []
        for x in node.elts if isinstance(node, ast.Tuple) else [node]:
            name = "Exception" if isinstance(x, ast.Name) and x.id == "BaseException" else getattr(x, "id", None)
            if name not in self.classes or not self.classes[name].exception:
                raise CompileError("except needs exception classes", node)
            out.append(self.classes[name])
        return out

    def take_exception(self, cur):
        self.emit("decref", srcs=[cur])
        self.emit("mov", cur, [self.rt("exc_take", typ=cur.type)])

    def stmt_Try(self, n):
        s = self.s
        base = self.classes["Exception"]
        cur = self.new(ObjT(base))  # the exception this statement is dealing with
        s.hidden.append(cur)
        end = self.label()
        if n.finalbody:
            on_error = self.label()
            self.try_enter(on_error, n.finalbody)
        if n.handlers:
            handler, after = self.label(), self.label()
            self.try_enter(handler, None)
            self.block(n.body)
            self.try_leave()
            self.block(n.orelse)
            self.emit("jmp", extra=after)
            self.place(handler)
            self.take_exception(cur)
            for h in n.handlers:
                classes = self.exc_classes(h.type)
                skip = self.label()
                if classes:
                    match = self.label()
                    for cls in classes:
                        found = self.rt("is_instance", cur, self.cls_addr(cls))
                        self.emit("bri", srcs=[found], extra=("ne", 0, match))
                    self.emit("jmp", extra=skip)
                    self.place(match)
                saved = self.shadow([h.name] if h.name else [])
                if h.name:
                    caught = base
                    for i, cls in enumerate(classes):
                        caught = cls if i == 0 else common(caught, cls)
                    name = ast.copy_location(ast.Name(h.name, ast.Store()), h)
                    self.assign_name(name, Val(cur, ObjT(caught)))
                s.handling.append(cur)
                self.block(h.body)
                s.handling.pop()
                self.unshadow(saved)
                self.emit("decref", srcs=[cur])
                self.emit("const", cur, extra=0)
                self.emit("jmp", extra=after)
                self.place(skip)
            self.emit("incref", srcs=[cur])     # no handler matched: pass it on
            self.rt("throw", cur, self.const(0), typ=NONE)
            self.place(after)
        else:
            self.block(n.body)
        if n.finalbody:
            self.try_leave()
            self.block(n.finalbody)
            self.emit("jmp", extra=end)
            self.place(on_error)
            self.take_exception(cur)
            self.block(n.finalbody)
            self.emit("incref", srcs=[cur])
            self.rt("throw", cur, self.const(0), typ=NONE)
        self.place(end)

    def stmt_Raise(self, n):
        where = self.str_lit(f" ({self.filename}, line {n.lineno})")
        if n.exc is None:
            if not self.s.handling:
                raise CompileError("a bare `raise` only works inside an except block", n)
            cur = self.s.handling[-1]
            self.emit("incref", srcs=[cur])
            self.rt("throw", cur, where, typ=NONE)
            return
        node = n.exc
        if isinstance(node, ast.Name) and node.id in self.classes:  # raise ValueError
            node = ast.copy_location(ast.Call(node, [], []), node)
        v = self.expr(node)
        t = self.known(v, n)
        if not (isinstance(t, ObjT) and t.cls.exception):
            raise CompileError(f"only exceptions can be raised, not {show(t)}", n)
        self.rt("throw", self.own(v), where, typ=NONE)

    def try_enter(self, handler, leaving):
        """Start a try block: exceptions go to the label `handler` from here
        on. `leaving` is what has to run when the block is left early."""
        rec = self.rt("try_push")
        self.emit("tryenter", srcs=[rec], extra=handler)
        self.s.tries.append(leaving)
        self.s.try_recs.append((rec, handler))

    def try_leave(self):
        self.s.tries.pop()
        self.s.try_recs.pop()
        self.rt("try_pop", typ=NONE)

    def leave_tries(self, depth):
        """Code for leaving try blocks early (return, break, continue): drop
        their handlers and run their `finally` bodies."""
        s = self.s
        saved, saved_recs = s.tries, s.try_recs
        for i in range(len(saved) - 1, depth - 1, -1):
            self.rt("try_pop", typ=NONE)
            s.tries, s.try_recs = saved[:i], saved_recs[:i]
            if callable(saved[i]):      # a `with` block: leave its context manager
                saved[i]()
            elif saved[i] is not None:
                self.block(saved[i])
        s.tries, s.try_recs = saved, saved_recs

    def stmt_With(self, n):
        self.with_item(n, 0)

    def with_item(self, n, index):
        """with manager as name: body  is  name = manager.__enter__(), then
        the body, then manager.__exit__(...) however the body is left."""
        if index == len(n.items):
            self.block(n.body)
            return
        s, item = self.s, n.items[index]
        value = self.expr(item.context_expr)
        t = self.known(value, item.context_expr)
        if not isinstance(t, ObjT) or not t.cls.find("__enter__") or not t.cls.find("__exit__"):
            raise CompileError(f"{show(t)} cannot be used in a with statement: it needs __enter__ and __exit__",
                               item.context_expr)
        manager = self.new(value.type)
        cur = self.new(ObjT(self.classes["Exception"]))
        s.hidden += [manager, cur]
        self.emit("decref", srcs=[manager])
        self.emit("mov", manager, [self.own(value)])
        entered = self.invoke(Val(manager, manager.type), "__enter__", [], n)
        if item.optional_vars is not None:
            self.assign(item.optional_vars, entered)
        else:
            self.release(entered)

        def nothing():
            return Val(self.const(0), Var(nullable=True))

        def leave():
            self.release(self.invoke(Val(manager, manager.type), "__exit__", [nothing(), nothing(), nothing()], n))

        on_error, end = self.label(), self.label()
        self.try_enter(on_error, leave)
        self.with_item(n, index + 1)
        self.try_leave()
        leave()
        self.emit("jmp", extra=end)
        self.place(on_error)
        self.take_exception(cur)
        swallowed = self.invoke(Val(manager, manager.type), "__exit__",
                                [Val(cur, cur.type), Val(cur, cur.type), nothing()], n)
        if resolve(swallowed.type) is BOOL:     # a true result means: the exception is dealt with
            done = self.label()
            self.emit("bri", srcs=[swallowed.reg], extra=("ne", 0, done))
            self.emit("incref", srcs=[cur])
            self.rt("throw", cur, self.const(0), typ=NONE)
            self.place(done)
        else:
            self.release(swallowed)
            self.emit("incref", srcs=[cur])
            self.rt("throw", cur, self.const(0), typ=NONE)
        self.emit("decref", srcs=[cur])
        self.emit("const", cur, extra=0)
        self.place(end)
        self.emit("decref", srcs=[manager])
        self.emit("const", manager, extra=0)
