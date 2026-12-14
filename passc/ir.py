"""The intermediate representation: three-address code over virtual registers.

A function is a flat list of instructions. Each instruction has an opcode, an
optional destination register, source registers, and one opcode-specific
`extra` (an immediate, a label, a symbol ...). Registers can be assigned more
than once; control flow is labels and jumps.

    const   d            extra = value            add sub mul lsl asr   d, a, b   (overflow-checked)
    addr    d            extra = data label       and orr eor   d, a, b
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
    fcset  d, a, b       extra = cond     fbr a, b      extra = (cond, label); conds are ARM's: eq ne mi ls gt ge ...
    ccall  d, args       extra = (symbol, number of leading float arguments, result is a float): a C library function
    tryenter rec         extra = handler label: save the stack state in an exception record
    unwind  sp, fp, pc   restore the stack state and jump: how an exception reaches its handler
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
        self.params = []
        self.code = []
        self.nregs = 0

    def new(self, type, name=None):
        self.nregs += 1
        return VReg(self.nregs, type, name)

    def dump(self):
        params = ", ".join(repr(p) for p in self.params)
        return "\n".join([f"{self.symbol}({params}):"] + [repr(i) for i in self.code])


CALLS = ("call", "callr", "syscall", "ccall")
CHECKED = ("add", "sub", "mul", "lsl", "asr", "addi", "subi", "neg", "floordiv", "mod")
PURE = ("const", "addr", "mov", "loadg", "load", "cset", "cseti")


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
