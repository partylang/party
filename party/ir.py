"""The intermediate representation: three-address code over virtual registers.

A function is a flat list of instructions. Each instruction has an opcode, an
optional destination register, source registers, and one opcode-specific
`extra` (an immediate, a label, a symbol ...). Registers can be assigned more
than once; control flow is labels and jumps.

    const   d            extra = value            add sub mul lsl asr   d, a, b   (overflow-checked)
    addr    d            extra = data label       and orr eor   d, a, b
    got     d            extra = symbol: the address of something another library defines
                                                  floordiv mod  d, a, b   extra = divisor may be -1
    mov     d, a                                  addi subi   d, a   extra = imm (checked)
    neg mvn d, a                                  andi asri   d, a   extra = imm
    cset    d, a, b      extra = cond             cseti  d, a        extra = (cond, imm)
    br      a, b         extra = (cond, label)    bri    a           extra = (cond, imm, label)
    jmp                  extra = label            label              extra = name
    call    d?, args     extra = symbol           syscall d, args    extra = number
    load    d, base      extra = (offset, size)   store  v, base     extra = (offset, size)
    loadidx d, base, i                            storeidx v, base, i     (8-byte items)
    loadg   d            extra = symbol           storeg v           extra = symbol
    incref  a                                     decref a           (dropped unless a is a heap object)
    ret     a                                     comment            extra = text
    callr   d?, fn, args (call through a register)   umul d, a, b    (wraps around)
    nonnull a            extra = "attr" or "type": raise AttributeError / TypeError if a is None
    fadd fsub fmul fdiv  d, a, b    floats, as bits in ordinary registers
    fsqrt  d, a          itof d, a  (int to float)      frint d, a   extra = "m" floor, "p" ceil, "z" trunc, "n" nearest
    fsingle d, a         a rounded to the nearest number that fits in 32 bits (a float32), still kept in 64
    fcset  d, a, b       extra = cond     fbr a, b      extra = (cond, label); conds are ARM's: eq ne mi ls gt ge ...
    ccall  d, args       extra = (symbol, number of leading float arguments, result is a float): a C library function
    tryenter rec         extra = handler label: save the stack state in an exception record
    unwind  sp, fp, pc   restore the stack state and jump: how an exception reaches its handler
    yield   a            in the body of a generator: note where to go on, and return a to whoever asked
    genself d            ... the generator object this body runs for

The body of a generator function is a function of its own (`Function.gen`),
called once for every value the generator is asked for. A `yield` returns from
it; the next call jumps back in behind that `yield`. The values that are still
needed then are kept in the generator object instead of in registers or on the
stack: see regalloc.py and the prologue in arm64.py.
"""


class VReg:
    __slots__ = ("id", "type", "name")

    def __init__(self, id, type, name=None):
        self.id, self.type, self.name = id, type, name

    def __repr__(self):
        return f"%{self.name or ''}{self.id}"


class Imm:
    """A constant or address used directly as a call argument."""
    __slots__ = ("op", "value")

    def __init__(self, op, value):
        self.op, self.value = op, value

    def __repr__(self):
        return f"{self.op}:{self.value}"


class Lazy:
    """A constant that is only known once type inference has finished."""

    def __init__(self, fn):
        self.fn = fn


class Ins:
    __slots__ = ("op", "dst", "srcs", "extra")

    def __init__(self, op, dst=None, srcs=(), extra=None):
        self.op, self.dst, self.srcs, self.extra = op, dst, list(srcs), extra

    def __repr__(self):
        if self.op == "label":
            return f"{self.extra}:"
        if self.op == "comment":
            return f"    // {self.extra}"
        parts = [repr(r) for r in self.srcs]
        if self.extra is not None:
            extra = self.extra if isinstance(self.extra, tuple) else (self.extra,)
            parts += [str(e) for e in extra]
        text = f"{self.op} {', '.join(parts)}".rstrip()
        return f"    {self.dst!r} = {text}" if self.dst is not None else f"    {text}"


class Function:
    def __init__(self, symbol, name, exported=False):
        self.symbol, self.name, self.exported = symbol, name, exported
        self.info = None
        self.has_try = False    # exceptions land here: values must survive in memory
        self.stack_check = False    # raise RecursionError instead of running off the stack
        self.stack_mark = 0         # an entry point: allow this many bytes of stack below it
        self.gen = None             # the body of a generator: how many parameters the generator object holds
        self.params = []
        self.guards = []            # (a check that a list is not None, the read of its length that follows): see hoist
        self.code = []
        self.nregs = 0

    def new(self, type, name=None):
        self.nregs += 1
        return VReg(self.nregs, type, name)

    def dump(self):
        params = ", ".join(repr(p) for p in self.params)
        return "\n".join([f"{self.symbol}({params}):"] + [repr(i) for i in self.code])


MOST_PARAMS = 64        # of a function: the first eight arrive in registers, the others on the stack (arm64.py)
CALLS = ("call", "callr", "syscall", "ccall")
CHECKED = ("add", "sub", "mul", "lsl", "asr", "addi", "subi", "neg", "floordiv", "mod")
PURE = ("const", "addr", "got", "mov", "loadg", "load", "cset", "cseti", "genself")


# What may stand between taking a reference and giving it back for the pair
# to be dropped (see `borrow`): nothing that can free an object or run other code.
QUIET = frozenset("""comment const addr got mov neg mvn add sub mul lsl asr and orr eor floordiv mod addi subi andi asri
    cset cseti br bri jmp label load loadidx loadg store storeidx incref nonnull umul
    fadd fsub fmul fdiv fsqrt itof frint fsingle fcset fbr genself""".split())
NO_RETURN = ("_rt_raise_new",)
JUMPS = {"jmp": lambda e: e, "br": lambda e: e[-1], "bri": lambda e: e[-1], "fbr": lambda e: e[-1],
         "tryenter": lambda e: e}


def borrow(code):
    """Drop `incref r ... decref r` around a short read.

    Reading a global list, a field or an item gives a reference that somebody
    else holds (the global, the object, the list). The lowerer takes its own
    with incref and gives it back with decref after use, which is needed when
    something in between could drop the holder's reference. Between most pairs
    nothing can: `xs[i]` on a global list is a length check and a load. Such a
    pair is dropped, and the read becomes a few instructions with no call.

    A pair goes when r is assigned once, by a load; it has this one incref and
    this one decref; r is only used between them, and only to read through it,
    write an item through it or test it for None; and everything between them
    is in QUIET (or raises), with no jump into the middle from outside."""
    while True:
        defs, increfs, decrefs, uses = {}, {}, {}, {}
        for i, ins in enumerate(code):
            if ins.dst is not None:
                defs.setdefault(ins.dst, []).append(i)
            if ins.op in ("incref", "decref"):
                (increfs if ins.op == "incref" else decrefs).setdefault(ins.srcs[0], []).append(i)
            for r in ins.srcs:
                if isinstance(r, VReg):
                    uses.setdefault(r, []).append(i)
        labels = {ins.extra: i for i, ins in enumerate(code) if ins.op == "label"}
        jumps = [(i, labels.get(JUMPS[ins.op](ins.extra))) for i, ins in enumerate(code) if ins.op in JUMPS]
        drop = set()
        for r, (start,) in ((r, at) for r, at in increfs.items() if len(at) == 1):
            if len(decrefs.get(r, ())) != 1 or len(defs.get(r, ())) != 1:
                continue
            made, end = defs[r][0], decrefs[r][0]
            if not made < start < end or code[made].op not in ("loadg", "load", "loadidx"):
                continue
            if any(not made < i <= end for i in uses[r]):
                continue
            ok = True
            for i in range(start + 1, end):
                ins = code[i]
                if ins.op == "call" and ins.extra in NO_RETURN:
                    continue
                if ins.op not in QUIET:
                    ok = False
                elif r in ins.srcs:     # read through it, write an item through it, test it: nothing else
                    through = ins.op in ("load", "loadidx", "nonnull") or \
                        (ins.op in ("store", "storeidx") and ins.srcs[0] is not r)
                    ok = ok and through
                if not ok:
                    break
            if ok and any(start < target < end and not start < at < end for at, target in jumps if target is not None):
                ok = False
            if ok and not any(start <= i <= end for i in drop):     # one at a time where they overlap
                drop.update((start, end))
        if not drop:
            return code
        code = [ins for i, ins in enumerate(code) if i not in drop]


def hoist(fn, code, label, is_list, length, items):
    """Read a list's length and where its items are once, in front of a loop,
    not on every turn.

    `xs[i]` reads two words of the list (how long it is, where its items are)
    before it reads the item. In a loop that cannot change either, they are
    the same on every turn. Such a loop is one where everything is in QUIET
    (or raises): nothing in it calls, so nothing in it can append to a list,
    shorten one, free one or run other code. The loop must be entered from
    above only, and the list's register must not be assigned in it.

    A variable of the module read in such a loop (`loadg`) is the same on every
    turn as well, since nothing in the loop assigns one: that read moves in
    front too, and what was read through it can follow.

    The two reads move in front of the loop, guarded: of a list that is None
    nothing is read, and its length counts as 0. No index is below 0, so with
    None every bounds check in the loop fails, and where it fails the list is
    checked for None before anything else (lower_data.py, element). That makes
    the check for None in front of such a bounds check needless in the loop,
    and it goes too: `fn.guards` says which check belongs to which read."""
    while True:
        labels = {ins.extra: i for i, ins in enumerate(code) if ins.op == "label"}
        jumps = [(i, labels[JUMPS[ins.op](ins.extra)]) for i, ins in enumerate(code)
                 if ins.op in JUMPS and JUMPS[ins.op](ins.extra) in labels]
        ends = {}
        for at, target in jumps:
            if target <= at and code[at].op != "tryenter":
                ends[target] = max(ends.get(target, 0), at)
        defs = {}
        for ins in code:
            if ins.dst is not None:
                defs[ins.dst] = defs.get(ins.dst, 0) + 1
        done = False
        for top, end in sorted(ends.items(), key=lambda loop: (loop[0], -loop[1])):     # outer loops first
            body = code[top:end + 1]
            if top == 0 or code[top - 1].op in ("jmp", "ret") or any(
                    ins.op not in QUIET and not (ins.op == "call" and ins.extra in NO_RETURN) for ins in body):
                continue
            if any((top <= target <= end) and not (top <= at <= end) for at, target in jumps):
                continue        # entered some other way than from above
            assigned = {ins.dst for ins in body if ins.dst is not None}
            if any(ins.op == "store" and is_list(ins.srcs[1]) for ins in body):
                continue
            reads = {}
            for ins in body:
                if (ins.op == "load" and ins.extra in (length, items) and isinstance(ins.srcs[0], VReg)
                        and ins.srcs[0] not in assigned and is_list(ins.srcs[0])):
                    reads.setdefault((ins.srcs[0], ins.extra), []).append(ins)
            globals_read = [ins for ins in body if ins.op == "loadg" and defs[ins.dst] == 1]
            if not reads and not globals_read:
                continue
            front, renamed = [], {}
            first = {}
            for ins in globals_read:
                if ins.extra not in first:
                    first[ins.extra] = fn.new(ins.dst.type)
                    front.append(Ins("loadg", first[ins.extra], extra=ins.extra))
                renamed[ins.dst] = first[ins.extra]
                ins.op, ins.dst, ins.srcs, ins.extra = "comment", None, [], "(read in front of the loop)"
            moved = {id(ins) for (base, field), found in reads.items() if field == length for ins in found}
            inside = {id(ins) for ins in body}
            for guard, read in fn.guards:
                if id(read) in moved and id(guard) in inside and guard.op == "nonnull":
                    guard.op, guard.srcs, guard.extra = "comment", [], "(read in front of the loop)"
            for (base, field), found in reads.items():
                kept, skip = fn.new(found[0].dst.type), label()
                front += [Ins("const", kept, extra=0), Ins("bri", None, [base], ("eq", 0, skip)),
                          Ins("load", kept, [base], field), Ins("label", extra=skip)]
                for ins in found:
                    if defs[ins.dst] == 1:
                        renamed[ins.dst] = kept         # its only value: read `kept` wherever it was read
                        ins.op = "comment"
                        ins.dst, ins.srcs, ins.extra = None, [], "(read in front of the loop)"
                    else:
                        ins.op, ins.srcs, ins.extra = "mov", [kept], None
            code = [ins for ins in code[:top] + front + code[top:] if ins.extra != "(read in front of the loop)"]
            for ins in code:
                ins.srcs = [renamed.get(r, r) for r in ins.srcs]
            done = True
            break
        if not done:
            return code


def optimize(code):
    """Cheap cleanups on finished IR:
    - drop code that cannot be reached, and jumps to the next instruction
    - fold `t = op ...; mov v, t` into `v = op ...`
    - pass constants and addresses straight into call arguments
    - drop instructions whose result is never read"""
    reachable, out = True, []
    for ins in code:
        if ins.op == "label":
            if out and out[-1].op == "jmp" and out[-1].extra == ins.extra:
                out.pop()
            reachable = True
        if reachable or ins.op == "comment":
            out.append(ins)
        if ins.op == "jmp":
            reachable = False
    code = out

    uses, defs, source = {}, {}, {}
    for ins in code:
        for r in ins.srcs:
            uses[r] = uses.get(r, 0) + 1
        if ins.dst is not None:
            defs[ins.dst] = defs.get(ins.dst, 0) + 1
            source[ins.dst] = ins
    out, i = [], 0
    while i < len(code):
        ins = code[i]
        nxt = code[i + 1] if i + 1 < len(code) else None
        if (nxt is not None and nxt.op == "mov" and ins.dst is not None and nxt.srcs[0] is ins.dst
                and uses.get(ins.dst) == 1 and defs[ins.dst] == 1):
            ins.dst = nxt.dst
            source[ins.dst] = ins
            defs[ins.dst] = 2   # also assigned elsewhere, as far as the next step is concerned
            i += 1
        out.append(ins)
        i += 1
    for ins in out:
        if ins.op in ("call", "ret"):
            for k, r in enumerate(ins.srcs):
                made = source.get(r)
                if made is not None and made.op in ("const", "addr") and uses[r] == 1 and defs[r] == 1:
                    ins.srcs[k] = Imm(made.op, made.extra)
    while True:
        used = {r for ins in out for r in ins.srcs}
        kept = [ins for ins in out if not (ins.op in PURE and ins.dst not in used)]
        for ins in kept:
            if ins.op == "call" and ins.dst not in used:
                ins.dst = None
        if len(kept) == len(out):
            return kept
        out = kept
