"""Static types. Every value in a compiled program has exactly one."""


class CompileError(Exception):
    def __init__(self, msg, node=None):
        super().__init__(msg)
        self.lineno = getattr(node, "lineno", None)
        self.in_runtime = None
        self.path = None        # the source file, once known


class Type:
    pass


class Prim(Type):
    def __init__(self, name):
        self.name = name


INT, BOOL, STR, NONE = Prim("int"), Prim("bool"), Prim("str"), Prim("None")
FLOAT = Prim("float")   # a 64-bit IEEE number; its bits travel in an ordinary register


class ListT(Type):
    def __init__(self, elem):
        self.elem = elem


class SetT(Type):
    """A set. At run time it is a dict that only has keys."""

    def __init__(self, elem):
        self.elem = elem


class DictT(Type):
    def __init__(self, key, val):
        self.key, self.val = key, val


class TupleT(Type):
    def __init__(self, elems):
        self.elems = list(elems)


class FnT(Type):
    """A function used as a value. Its type says which function it is, so a
    call through the value is an ordinary direct call; at run time the value
    only carries what the function captured from where it was made (nothing,
    for a plain function)."""

    def __init__(self, tmpl, captures=()):
        self.tmpl = tmpl
        self.captures = list(captures)      # [(name, type)]


class GenT(Type):
    """A generator: it gives values of type `elem`, one at a time. `sent` is
    the type of what send() passes into it, `ret` of what its `return` hands
    to a `yield from`. Which generator function made it is not part of the
    type, so different ones can share a variable."""

    def __init__(self, elem, sent, ret):
        self.elem, self.sent, self.ret = elem, sent, ret


class Var(Type):
    """A type that is not known yet, e.g. the element type of `[]`. A
    nullable one is the type of `None`: it can only become a heap type."""

    def __init__(self, nullable=False):
        self.ref = None
        self.nullable = nullable
        self.word = False       # the result of a runtime function: an int or a pointer, never a float


class ClassInfo:
    """A class. Instances are records: slot 0 points at the class record,
    fields follow, base class fields first."""

    def __init__(self, name, base=None, node=None):
        self.name, self.base, self.node = name, base, node
        self.fields = dict(base.fields) if base else {}     # name -> type
        self.methods = {}                                   # own methods: name -> Template
        self.children = []
        self.exception = base.exception if base else False
        # virtual method slots, shared by the whole hierarchy: (name, signature) -> Slot
        self.slots = base.slots if base else {}
        self.vtable = {}                                    # slot index -> FuncInfo
        self.special = {}                                   # "__str__" ... -> FuncInfo
        self.instantiated = False
        self.label = "Lcls_" + mangle(name)
        if base:
            base.children.append(self)

    def find(self, name):
        """(class that defines the method, its template), or None."""
        cls = self
        while cls is not None:
            if name in cls.methods:
                return cls, cls.methods[name]
            cls = cls.base
        return None

    def has(self, name):
        return name in self.fields or self.find(name) is not None

    def root(self):
        return self.base.root() if self.base else self

    def subtree(self):
        out = [self]
        for child in self.children:
            out += child.subtree()
        return out

    def field_index(self, name):
        return list(self.fields).index(name) + 1


class ObjT(Type):
    """An instance of `cls` or of one of its subclasses. An inferred one can
    widen to a base class later; what was accessed through it is remembered
    so that the base class can be checked for it."""

    def __init__(self, cls, fixed=False):
        self.cls, self.fixed = cls, fixed
        self.ref = None
        self.requires = []      # (attribute name, node)


def mangle(name):
    return "".join(c if c.isascii() else f"_u{ord(c):x}_" for c in name)


def resolve(t):
    while isinstance(t, (Var, ObjT)) and t.ref is not None:
        t = t.ref
    return t


def children(t):
    if isinstance(t, (ListT, SetT)):
        return [t.elem]
    if isinstance(t, DictT):
        return [t.key, t.val]
    if isinstance(t, TupleT):
        return t.elems
    if isinstance(t, FnT):
        return [c for _, c in t.captures]
    if isinstance(t, GenT):
        return [t.elem, t.sent, t.ret]
    return []


def rebuild(t, kids):
    if isinstance(t, ListT):
        return ListT(kids[0])
    if isinstance(t, SetT):
        return SetT(kids[0])
    if isinstance(t, DictT):
        return DictT(kids[0], kids[1])
    if isinstance(t, FnT):
        return FnT(t.tmpl, [(name, kid) for (name, _), kid in zip(t.captures, kids)])
    if isinstance(t, GenT):
        return GenT(kids[0], kids[1], kids[2])
    return TupleT(kids)


def occurs(var, t):
    t = resolve(t)
    return t is var or any(occurs(var, k) for k in children(t))


def is_heap(t):
    return t is STR or isinstance(t, (ListT, DictT, SetT, TupleT, ObjT, GenT)) or (isinstance(t, FnT) and bool(t.captures))


def is_subclass(a, b):
    while a is not None:
        if a is b:
            return True
        a = a.base
    return False


def common(a, b):
    """Nearest common base class, or None."""
    while a is not None:
        if is_subclass(b, a):
            return a
        a = a.base
    return None


def widen(node, cls):
    if node.cls is cls:
        return True
    if node.fixed:
        return False
    old, node.cls = node.cls, cls
    for name, where in node.requires:
        if not cls.has(name):
            raise CompileError(
                f"this value can be a {cls.name}, not only a {old.name}, and {cls.name} has no '{name}'", where)
    return True


def bind(var, t):
    if occurs(var, t):
        return False
    if var.word and (t is FLOAT or (isinstance(t, Var) and not t.word)):
        if t is FLOAT:
            return False
        t.word = True
    if var.nullable:
        if isinstance(t, Var):
            t.nullable = True
        elif t is not NONE and not is_heap(t):
            return False
    var.ref = t
    return True


def unify(a, b):
    """Make a and b the same type. Returns False if they cannot be."""
    a, b = resolve(a), resolve(b)
    if a is b:
        return True
    if isinstance(a, Var):
        return bind(a, b)
    if isinstance(b, Var):
        return bind(b, a)
    if isinstance(a, ObjT) and isinstance(b, ObjT):
        lca = common(a.cls, b.cls)
        if lca is None:
            return False
        if a.fixed:
            a, b = b, a
        if a.fixed:
            return a.cls is b.cls
        b.requires += a.requires
        if not widen(b, lca):
            return False
        a.ref = b
        return True
    if type(a) is not type(b) or isinstance(a, Prim) or (isinstance(a, FnT) and a.tmpl is not b.tmpl):
        return False
    ka, kb = children(a), children(b)
    return len(ka) == len(kb) and all(unify(x, y) for x, y in zip(ka, kb))


def detach(t):
    """A copy of an object type, so that widening one does not widen the other."""
    t = resolve(t)
    return ObjT(t.cls) if isinstance(t, ObjT) else t


def accept(dst, src):
    """Can a value of type src be stored where dst is expected? This may
    refine or widen dst; an object type on the src side is left alone."""
    dst, src = resolve(dst), resolve(src)
    if dst is src:
        return True
    if isinstance(dst, Var):
        return bind(dst, detach(src))
    if isinstance(dst, ObjT) and isinstance(src, ObjT):
        if is_subclass(src.cls, dst.cls):
            return True
        lca = common(dst.cls, src.cls)
        return lca is not None and widen(dst, lca)
    return unify(dst, src)


def fits(a, b):
    """Could a and b be the same type? Unknown parts match anything."""
    a, b = resolve(a), resolve(b)
    if isinstance(a, Var) or isinstance(b, Var):
        var, other = (a, b) if isinstance(a, Var) else (b, a)
        # ... but what is only known to be None so far cannot turn out to be a number
        return not var.nullable or isinstance(other, Var) or other is NONE or is_heap(other)
    if isinstance(a, ObjT) and isinstance(b, ObjT):
        return a.cls is b.cls
    if isinstance(a, GenT) and isinstance(b, GenT):
        # What two generators are sent and what they return stays apart
        # while it is unknown: a function compiled for one must not decide it
        # for the other.
        for x, y in ((resolve(a.sent), resolve(b.sent)), (resolve(a.ret), resolve(b.ret))):
            if x is not y and (isinstance(x, Var) or isinstance(y, Var) or not fits(x, y)):
                return False
        return fits(a.elem, b.elem)
    if type(a) is not type(b) or isinstance(a, Prim):
        return a is b
    if isinstance(a, FnT) and a.tmpl is not b.tmpl:
        return False
    ka, kb = children(a), children(b)
    return len(ka) == len(kb) and all(fits(x, y) for x, y in zip(ka, kb))


def free_vars(t, found):
    t = resolve(t)
    if isinstance(t, Var):
        found.add(t)
    for k in children(t):
        free_vars(k, found)
    return found


def fresh(t, renamed):
    """A copy of t with the given unknowns replaced."""
    t = resolve(t)
    if isinstance(t, Var):
        return renamed.get(t, t)
    kids = children(t)
    return rebuild(t, [fresh(k, renamed) for k in kids]) if kids else t


def show(t):
    t = resolve(t)
    if isinstance(t, ListT):
        return f"list[{show(t.elem)}]"
    if isinstance(t, SetT):
        return f"set[{show(t.elem)}]"
    if isinstance(t, DictT):
        return f"dict[{show(t.key)}, {show(t.val)}]"
    if isinstance(t, TupleT):
        return f"tuple[{', '.join(show(e) for e in t.elems)}]"
    if isinstance(t, ObjT):
        return t.cls.name
    if isinstance(t, FnT):
        return "function " + t.tmpl.name
    if isinstance(t, GenT):
        return f"generator[{show(t.elem)}]"
    if isinstance(t, Var):
        return "None" if t.nullable else "unknown"
    return t.name


def is_ref(t):
    """True for heap objects, False for plain words, None if not known yet."""
    t = resolve(t)
    if isinstance(t, Var):
        return None
    return is_heap(t)


def maybe_ref(t):
    return is_ref(t) is not False
