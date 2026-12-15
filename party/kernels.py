"""Matrix products written as loops, handed to Apple's Accelerate (party --fast).

Numeric Python without NumPy keeps a matrix in one flat list and multiplies
with nested loops:

    for r in range(rows):
        for j in range(n_out):
            s = 0.0
            for i in range(n_in):
                s += w[j * n_in + i] * x[r * n_in + i]
            y[r * n_out + j] = s

Compiled as written that is one multiplication and one addition at a time, in
Python's order, which is what makes the result the same as Python's to the
last bit, and what keeps it many times slower than a tuned matrix product.
With --fast the nest is read for what it computes. If it is a product of two
matrices (or of a matrix and a vector, or of two vectors into a matrix), one
call to cblas_dgemm does it, on the vector and matrix hardware of the chip.

What is recognised, over loops `for v in range(n)` two or three deep:

    T[...] += A[...] * B[...]               in the innermost loop, one or several
    s = 0.0 / s += A[...] * B[...] / T[...] = s     a sum over the innermost loop

where T, A and B are lists of floats and every index is a sum of loop
variables times numbers that do not change in the nest (a stride), written
out or through names set on the way in (`wj = w + j * n_in`). `d = D[...]`
above the innermost loop stands for that item. Which variable an index steps
by one in, and which by a stride, says how each matrix is laid out; any order
of the loops and either layout of each matrix is a dgemm.

The loops stay in the program. In front of them goes a test that the fast way
is the same computation: every index the loops would use is inside its list,
no list is None, the strides are at least the row lengths, and what is
written overlaps nothing that is read. If the test fails the loops run as
written, so errors are raised where Python raises them.

The price is the one NumPy and PyTorch ask: sums are taken in another order,
so results agree with Python's to rounding, not to the last bit. That is why
this is off unless asked for.
"""
import ast
import copy

from .typesys import BOOL, FLOAT, INT, ListT, resolve
from .vals import ITEMS, LEN

LIMIT = 1 << 30         # sizes, strides and starts below this: nothing computed from them can overflow
ROW_MAJOR, NO_TRANS, TRANS = 101, 111, 112


def is_one(e):
    return isinstance(e, ast.Constant) and type(e.value) is int and e.value == 1


def plus(x, y):
    return y if x is None else x if y is None else ast.BinOp(x, ast.Add(), y)


def times(x, y):
    return y if is_one(x) else x if is_one(y) else ast.BinOp(x, ast.Mult(), y)


class Aff:
    """An index: `base` plus, for each loop variable in `coef`, that variable times its coefficient."""

    def __init__(self, base=None, coef=None):
        self.base, self.coef = base, coef or {}

    def unit(self):
        return [v for v, c in self.coef.items() if is_one(c)]


class Ref:
    def __init__(self, name, index):
        self.name, self.index = name, index


class Product:
    def __init__(self, target, a, b, add):
        self.target, self.a, self.b, self.add = target, a, b, add


class Reader:
    """Reads a nest of loops as matrix products, or finds that it is something else."""

    def __init__(self, node):
        self.loops = []         # [(variable, how many turns: an expression)], outermost first
        self.env = {}           # loop variables and names set to indexes: name -> Aff
        self.alias = {}         # names set to one item of a list: name -> Ref
        self.products = []
        self.after = []         # statements that leave the nest's names as the loops would: see matrix_loops
        self.stored = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.ok = self.nest(node)

    def invariant(self, e):
        """An int expression that reads nothing the nest sets."""
        if isinstance(e, ast.Constant):
            return type(e.value) is int
        if isinstance(e, ast.Name):
            return e.id not in self.stored
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub, ast.Mult)):
            return self.invariant(e.left) and self.invariant(e.right)
        return False

    def affine(self, e):
        if isinstance(e, ast.Name) and e.id in self.env:
            known = self.env[e.id]
            return Aff(known.base, dict(known.coef))
        if self.invariant(e):
            return Aff(e)
        if isinstance(e, ast.BinOp):
            left, right = self.affine(e.left), self.affine(e.right)
            if left is None or right is None:
                return None
            if isinstance(e.op, ast.Add):
                coef = dict(left.coef)
                for v, c in right.coef.items():
                    coef[v] = plus(coef.get(v), c)
                return Aff(plus(left.base, right.base), coef)
            if isinstance(e.op, ast.Sub) and not right.coef:
                if right.base is None:
                    return left
                return Aff(ast.BinOp(left.base if left.base is not None else ast.Constant(0), ast.Sub(), right.base), left.coef)
            if isinstance(e.op, ast.Mult) and (not left.coef or not right.coef):
                by, of = (left, right) if not left.coef else (right, left)
                if by.base is None:
                    return Aff()
                return Aff(times(of.base, by.base) if of.base is not None else None,
                           {v: times(c, by.base) for v, c in of.coef.items()})
        return None

    def ref(self, e):
        if isinstance(e, ast.Name) and e.id in self.alias:
            return self.alias[e.id]
        if (isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id not in self.stored
                and not isinstance(e.slice, ast.Slice)):
            index = self.affine(e.slice)
            if index is not None:
                return Ref(e.value.id, index)
        return None

    def factors(self, e):
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            a, b = self.ref(e.left), self.ref(e.right)
            if a is not None and b is not None:
                return a, b
        return None

    def nest(self, loop):
        zeroed = None           # the name of a sum set to 0.0 just above the innermost loop
        while True:
            it = loop.iter
            if (loop.orelse or not isinstance(loop.target, ast.Name) or not isinstance(it, ast.Call)
                    or not isinstance(it.func, ast.Name) or it.func.id != "range" or it.keywords or len(it.args) != 1
                    or not self.invariant(it.args[0]) or loop.target.id in self.env):
                return False
            self.loops.append((loop.target.id, it.args[0]))
            self.env[loop.target.id] = Aff(None, {loop.target.id: ast.Constant(1)})
            self.after.append(ast.Assign([ast.Name(loop.target.id, ast.Store())], ast.BinOp(it.args[0], ast.Sub(), ast.Constant(1))))
            inner = [s for s in loop.body if isinstance(s, ast.For)]
            if not inner:
                break
            at = loop.body.index(inner[0])
            pre, post = loop.body[:at], loop.body[at + 1:]
            if len(inner) > 1 or len(self.loops) > 2:
                return False
            zeroed = None
            self.after += pre
            for s in pre:
                if not (isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)):
                    return False
                name, value = s.targets[0].id, s.value
                if name in self.env or name in self.alias:
                    return False            # set twice: not followed
                if isinstance(value, ast.Constant) and type(value.value) is float and value.value == 0.0:
                    zeroed = name
                elif isinstance(value, ast.Subscript):
                    got = self.ref(value)
                    if got is None:
                        return False
                    self.alias[name] = got
                else:
                    index = self.affine(value)
                    if index is None:
                        return False
                    self.env[name] = index
            if post:
                # only a sum being put away, and only around the innermost loop
                s = post[0]
                if (len(post) != 1 or inner[0].body and any(isinstance(x, ast.For) for x in inner[0].body) or zeroed is None
                        or not isinstance(s, (ast.Assign, ast.AugAssign))):
                    return False
                target = s.targets[0] if isinstance(s, ast.Assign) and len(s.targets) == 1 else getattr(s, "target", None)
                if (isinstance(s, ast.AugAssign) and not isinstance(s.op, ast.Add)) or not isinstance(target, ast.Subscript) \
                        or not isinstance(s.value, ast.Name) or s.value.id != zeroed:
                    return False
                put = self.ref(ast.Subscript(target.value, target.slice, ast.Load()))
                body = inner[0].body
                if put is None or len(body) != 1 or not isinstance(body[0], ast.AugAssign) or not isinstance(body[0].op, ast.Add) \
                        or not isinstance(body[0].target, ast.Name) or body[0].target.id != zeroed:
                    return False
                pair = None
                # the innermost loop's own variable is not known yet: read its header first
                it = inner[0].iter
                if (inner[0].orelse or not isinstance(inner[0].target, ast.Name) or not isinstance(it, ast.Call)
                        or not isinstance(it.func, ast.Name) or it.func.id != "range" or it.keywords or len(it.args) != 1
                        or not self.invariant(it.args[0]) or inner[0].target.id in self.env):
                    return False
                self.loops.append((inner[0].target.id, it.args[0]))
                self.env[inner[0].target.id] = Aff(None, {inner[0].target.id: ast.Constant(1)})
                self.after.append(ast.Assign([ast.Name(inner[0].target.id, ast.Store())], ast.BinOp(it.args[0], ast.Sub(), ast.Constant(1))))
                self.after.append(ast.Assign([ast.Name(zeroed, ast.Store())], ast.Subscript(target.value, target.slice, ast.Load())))
                pair = self.factors(body[0].value)
                if pair is None:
                    return False
                self.products.append(Product(put, pair[0], pair[1], isinstance(s, ast.AugAssign)))
                return len(self.loops) in (2, 3)
            if zeroed is not None:
                return False
            loop = inner[0]
        for s in loop.body:
            if not (isinstance(s, ast.AugAssign) and isinstance(s.op, ast.Add) and isinstance(s.target, ast.Subscript)):
                return False
            target = self.ref(ast.Subscript(s.target.value, s.target.slice, ast.Load()))
            pair = self.factors(s.value)
            if target is None or pair is None:
                return False
            self.products.append(Product(target, pair[0], pair[1], True))
        return len(self.loops) in (2, 3) and bool(self.products)


def layout(ref, first, second):
    """How dgemm must read `ref` as a matrix whose rows go with loop variable `first` and whose
    columns go with `second` (either may be None: one row, or one column): whether it is stored
    the other way round, and the expression for its leading dimension (None: as long as its row)."""
    used = set(ref.index.coef)
    if used != {v for v in (first, second) if v is not None}:
        return None
    unit = ref.index.unit()
    if first is not None and second is not None:
        if len(unit) != 1:
            return None
        return (NO_TRANS, ref.index.coef[first], second) if unit[0] == second else (TRANS, ref.index.coef[second], first)
    if second is not None:      # one row
        return (NO_TRANS, None, second) if unit else (TRANS, ref.index.coef[second], None)
    if first is not None:       # one column
        return (TRANS, None, first) if unit else (NO_TRANS, ref.index.coef[first], None)
    return (NO_TRANS, None, None)


def shape(product, loops):
    """The dgemm for a product: C[p, q] (+)= sum over c of A[p, c] * B[c, q]."""
    names = [v for v, _ in loops]
    t = product.target.index
    unit = t.unit()
    if len(unit) != 1 or not set(t.coef) <= set(names):
        return None
    q = unit[0]
    others = [v for v in t.coef if v != q]
    p = others[0] if others else None
    left = [v for v in names if v != q and v != p]
    if len(left) > 1:
        return None
    c = left[0] if left else None
    for a, b in ((product.a, product.b), (product.b, product.a)):
        la, lb = layout(a, p, c), layout(b, c, q)
        if la is not None and lb is not None:
            return {"p": p, "q": q, "c": c, "a": a, "b": b, "la": la, "lb": lb, "ldc": t.coef[p] if p is not None else None}
    return None


def read(node):
    """The products a nest of loops computes, with the dgemm for each, or None."""
    reader = Reader(node)
    if not reader.ok:
        return None
    shapes = [shape(product, reader.loops) for product in reader.products]
    if any(s is None for s in shapes):
        return None
    return reader, shapes


class KernelMixin:
    """What the lowerer needs to put a dgemm in front of a nest of loops."""

    def matrix_loops(self, n, slow):
        """Emits, in front of the loop nest `n`, the fast way to do it; control goes to `slow` when
        the fast way does not apply, and falls through when it is done. False: nothing was emitted."""
        s = self.s
        if s.info is None or s.rt or s.fn.gen is not None:
            return False
        got = read(n)
        if got is None:
            return False
        reader, shapes = got
        lists = {}
        for product in reader.products:
            for ref in (product.target, product.a, product.b):
                reg = s.locals.get(ref.name)
                t = resolve(reg.type) if reg is not None else None
                if not isinstance(t, ListT) or resolve(t.elem) is not FLOAT:
                    return False
                lists[ref.name] = reg

        made = {}

        def value(e):
            """The register of an int expression of the nest's surroundings, computed once."""
            if e is None:
                return None
            key = ast.dump(e)
            if key not in made:
                v = self.expr(ast.fix_missing_locations(ast.copy_location(e, n)))
                made[key] = v.reg if resolve(v.type) in (INT, BOOL) else None
            return made[key]

        extent = {v: value(e) for v, e in reader.loops}
        refs = []
        for product, shp in zip(reader.products, shapes):
            for ref in (product.target, product.a, product.b):
                refs.append((ref, value(ref.index.base), {v: None if is_one(c) else value(c) for v, c in ref.index.coef.items()}))
            for e in (shp["la"][1], shp["lb"][1], shp["ldc"]):
                value(e)
        if any(reg is None for reg in made.values()):
            return False            # something that is not an int: not ours

        # ---- from here on, branches to `slow` ---------------------------------
        limit, one = self.const(LIMIT), self.const(1)

        def sized(reg):             # 1 <= reg < LIMIT
            self.emit("bri", srcs=[reg], extra=("eq", 0, slow))
            self.emit("br", srcs=[reg, limit], extra=("hs", slow))

        for reg in dict.fromkeys(extent.values()):
            sized(reg)
        less = {}
        for v, reg in extent.items():
            less[v] = self.new(INT)
            self.emit("subi", less[v], [reg], 1)
        length, items = {}, {}
        for name, reg in lists.items():
            self.emit("bri", srcs=[reg], extra=("eq", 0, slow))
            length[name], items[name] = self.load(reg, LEN), self.load(reg, ITEMS)
        checked = set()
        spans = []                  # for each ref: (list register, first index, last index, address of the first item)
        for ref, base, coef in refs:
            first = base if base is not None else self.const(0)
            if base is not None and base not in checked:
                checked.add(base)
                self.emit("br", srcs=[first, limit], extra=("hs", slow))
            last = first
            for v, c in coef.items():
                if c is None:
                    step = less[v]
                else:
                    if c not in checked:
                        checked.add(c)
                        sized(c)
                    step = self.new(INT)
                    self.emit("umul", step, [c, less[v]])
                more = self.new(INT)
                self.emit("add", more, [last, step])
                last = more
            self.emit("br", srcs=[last, length[ref.name]], extra=("hs", slow))
            offset, address = self.new(INT), self.new(INT)
            self.emit("umul", offset, [first, self.const(8)])
            self.emit("add", address, [items[ref.name], offset])
            spans.append((lists[ref.name], first, last, address))

        def apart(x, y):
            """Two refs that are in one list must not share an item."""
            fine = self.label()
            if x[0] is not y[0]:
                self.emit("br", srcs=[x[0], y[0]], extra=("ne", fine))
            self.emit("br", srcs=[x[2], y[1]], extra=("lt", fine))
            self.emit("br", srcs=[y[2], x[1]], extra=("lt", fine))
            self.emit("jmp", extra=slow)
            self.place(fine)

        for k in range(0, len(spans), 3):           # what a product writes, against everything else
            for other in range(len(spans)):
                if other != k and not (other % 3 == 0 and other < k):
                    apart(spans[k], spans[other])

        calls = []
        for k, shp in enumerate(shapes):
            def size(v):
                return extent[v] if v is not None else one

            def leading(lay, rows_of):
                trans, ld, row = lay
                reg = value(ld) if ld is not None else size(row)
                need = size(rows_of)                # a row of what is stored is this long
                self.emit("br", srcs=[reg, need], extra=("lt", slow))
                return reg

            p, q, c = shp["p"], shp["q"], shp["c"]
            lda = leading(shp["la"], c if shp["la"][0] == NO_TRANS else p)
            ldb = leading(shp["lb"], q if shp["lb"][0] == NO_TRANS else c)
            ldc = leading((NO_TRANS, shp["ldc"], q), q)
            target, a, b = spans[3 * k], None, None
            for at, ref in ((3 * k + 1, reader.products[k].a), (3 * k + 2, reader.products[k].b)):
                if ref is shp["a"]:
                    a = spans[at]
                else:
                    b = spans[at]
            calls.append([self.float_val(1.0).reg, self.float_val(1.0 if reader.products[k].add else 0.0).reg,
                          self.const(ROW_MAJOR), self.const(shp["la"][0]), self.const(shp["lb"][0]), size(p), size(q), size(c),
                          a[3], lda, b[3], ldb, target[3], ldc])
        for args in calls:
            self.emit("ccall", None, args, ("_cblas_dgemm", 2, False))
        # What the loops would have left in their own names: each loop variable at its last
        # value, the names set on the way in as that last turn sets them, a sum as it was last put away.
        self.block([ast.fix_missing_locations(ast.copy_location(copy.deepcopy(st), n)) for st in reader.after])
        self.accelerate = True
        return True


# ---- simple loops: every index proven in range once, in front of the loop --------------------

SAFE_CALLS = {"abs", "min", "max", "float", "int", "round", "bool"}
PLAIN = (ast.Assign, ast.AugAssign, ast.If, ast.Expr, ast.Pass, ast.Break, ast.Continue, ast.BinOp, ast.UnaryOp, ast.Compare,
         ast.BoolOp, ast.IfExp, ast.Name, ast.Constant, ast.Subscript, ast.Attribute, ast.Call, ast.operator, ast.unaryop,
         ast.cmpop, ast.boolop, ast.expr_context)


class ProvenMixin:
    """`xs[base + i]` in a loop `for i in range(...)` is checked on every turn: is xs None, is
    the index below the length, is it negative. Where the loop is simple enough that nothing
    in it can make a list longer or shorter (no calls but to math and a few built-ins, no
    loop inside it) one test in front says the same for all its turns: xs is a list, and
    base + the first i and base + the last i are both inside it. Then the loop runs with
    each such item read or written by one instruction. If the test fails, the loop as
    written runs, with its checks: negative indexes and errors behave as before."""

    def proven_loop(self, n):
        """Emits the loop `n` both ways behind such a test. False: nothing was emitted."""
        s = self.s
        loop = copy.deepcopy(n)                 # lowered a second time below: not the same nodes
        it = loop.iter
        if (not isinstance(loop.target, ast.Name) or not isinstance(it, ast.Call) or not isinstance(it.func, ast.Name)
                or it.func.id != "range" or "range" in self.funcs or it.keywords or len(it.args) not in (1, 2)):
            return False
        var = loop.target.id
        stored = set()
        for st in loop.body:
            for x in ast.walk(st):
                if not isinstance(x, PLAIN):
                    return False
                if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                    stored.add(x.id)
                if isinstance(x, ast.Call):
                    f = x.func
                    plain = isinstance(f, ast.Name) and f.id in SAFE_CALLS and f.id not in self.funcs and f.id not in s.locals
                    maths = isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "math" \
                        and "math" not in s.locals
                    if x.keywords or not (plain or maths):
                        return False
                if isinstance(x, ast.Attribute) and not (isinstance(x.value, ast.Name) and x.value.id == "math"):
                    return False
        if var in stored:
            return False

        def invariant(e):
            if isinstance(e, ast.Constant):
                return type(e.value) is int
            if isinstance(e, ast.Name):
                return e.id not in stored and e.id != var
            if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub, ast.Mult)):
                return invariant(e.left) and invariant(e.right)
            return False

        def offset(e):
            """`e` as the loop variable plus something that does not change: that something (None: nothing), or False."""
            if isinstance(e, ast.Name) and e.id == var:
                return None
            if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
                for mine, other in ((e.left, e.right), (e.right, e.left)):
                    if invariant(other):
                        rest = offset(mine)
                        if rest is not False:
                            return other if rest is None else ast.BinOp(rest, ast.Add(), other)
            return False

        if not all(invariant(a) for a in it.args):
            return False
        # `at = base + i` at the top of the body, set nowhere else: xs[at] is xs[base + i]
        named = {}
        for st in loop.body:
            if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
                break
            name = st.targets[0].id
            if sum(isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store) and x.id == name
                   for y in loop.body for x in ast.walk(y)) == 1 and offset(st.value) is not False:
                named[name] = offset(st.value)
        found = []                              # (the subscript, its list's name, what is added to the loop variable)
        for st in loop.body:
            for x in ast.walk(st):
                if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and x.value.id not in stored \
                        and x.value.id != var and not isinstance(x.slice, ast.Slice):
                    base = named[x.slice.id] if isinstance(x.slice, ast.Name) and x.slice.id in named else offset(x.slice)
                    reg = s.locals.get(x.value.id)
                    if base is not False and reg is not None and isinstance(resolve(reg.type), ListT):
                        found.append((x, x.value.id, base))
        if not found:
            return False

        made = {}

        def value(e):
            key = ast.dump(e)
            if key not in made:
                v = self.expr(ast.fix_missing_locations(ast.copy_location(e, n)))
                made[key] = v.reg if resolve(v.type) in (INT, BOOL) else None
            return made[key]

        first = value(it.args[0]) if len(it.args) == 2 else self.const(0)
        stop = value(it.args[-1])
        bases = {ast.dump(base): value(base) for _, _, base in found if base is not None}
        if first is None or stop is None or any(reg is None for reg in bases.values()):
            return False

        slow, done = self.label(), self.label()
        limit, low = self.const(LIMIT), self.const(-LIMIT)
        self.emit("br", srcs=[first, limit], extra=("hs", slow))
        self.emit("br", srcs=[stop, limit], extra=("hs", slow))
        self.emit("br", srcs=[stop, first], extra=("le", slow))         # no turns: nothing to prove, nothing to gain
        last = self.new(INT)
        self.emit("subi", last, [stop], 1)
        length, items, address = {}, {}, {}
        for x, name, base in found:
            reg = s.locals[name]
            if name not in length:
                self.emit("bri", srcs=[reg], extra=("eq", 0, slow))
                length[name], items[name] = self.load(reg, LEN), self.load(reg, ITEMS)
            key = (name, ast.dump(base) if base is not None else None)
            if key not in address:
                if base is None:
                    lo, hi, address[key] = first, last, items[name]
                else:
                    by = bases[key[1]]
                    self.emit("br", srcs=[by, limit], extra=("ge", slow))
                    self.emit("br", srcs=[by, low], extra=("le", slow))
                    lo, hi, shift, at = self.new(INT), self.new(INT), self.new(INT), self.new(INT)
                    self.emit("add", lo, [by, first])
                    self.emit("add", hi, [by, last])
                    self.emit("bri", srcs=[lo], extra=("lt", 0, slow))
                    self.emit("umul", shift, [by, self.const(8)])
                    self.emit("add", at, [items[name], shift])
                    address[key] = at
                self.emit("br", srcs=[hi, length[name]], extra=("hs", slow))
            self.proven[id(x)] = (address[key], resolve(reg.type), var)
        only = loop.body[0] if len(loop.body) == 1 else None
        if (isinstance(only, ast.Assign) and len(only.targets) == 1 and len(found) == 1 and only.targets[0] is found[0][0]
                and isinstance(only.value, ast.Constant) and type(only.value.value) in (int, float) and only.value.value == 0
                and str(only.value.value) != "-0.0"
                and resolve(resolve(s.locals[found[0][1]].type).elem) is (FLOAT if type(only.value.value) is float else INT)):
            # Nothing but zeros put into a run of numbers: the system's own routine for that,
            # then the loop variable as the loop would leave it.
            self.proven.pop(id(found[0][0]), None)
            where, turns, size, shift = self.new(INT), self.new(INT), self.new(INT), self.new(INT)
            self.emit("umul", shift, [first, self.const(8)])
            self.emit("add", where, [address[(found[0][1], ast.dump(found[0][2]) if found[0][2] is not None else None)], shift])
            self.emit("sub", turns, [stop, first])
            self.emit("umul", size, [turns, self.const(8)])
            self.emit("ccall", None, [where, size], ("_bzero", 0, False))
            self.block([ast.fix_missing_locations(ast.copy_location(
                ast.Assign([ast.Name(var, ast.Store())], ast.BinOp(copy.deepcopy(it.args[-1]), ast.Sub(), ast.Constant(1))), n))])
        else:
            try:
                self.loop(loop.target, loop.iter, lambda: self.block(loop.body), loop)
            finally:
                for x, _, _ in found:
                    self.proven.pop(id(x), None)
        self.emit("jmp", extra=done)
        self.place(slow)
        self.loop(n.target, n.iter, lambda: self.block(n.body), n)
        self.place(done)
        return True
