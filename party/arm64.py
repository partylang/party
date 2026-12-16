"""ARM64 (macOS) backend: turns allocated IR into assembly text.

Register use:
    x0-x7     arguments and results; never hold a value between instructions
              (an argument past the eighth goes on the stack, a word each, as
              the system's own calling convention has it)
    x8-x10    temporaries inside one instruction
    x11-x15   allocatable, lost across calls
    x16, x17  reload registers for values that live on the stack
    x19-x28   allocatable, preserved across calls

The body of a generator (see ir.py) has x28 point at the generator object for
as long as it runs. Its prologue ends by jumping to where the last `yield`
left off; the word in front of its first instruction says how many words of
the object it uses for parameters and kept values.
"""

from .ir import Imm
from .vals import G_FRAME, G_PC, G_STATE

SIMPLE = {"and": "and", "orr": "orr", "eor": "eor"}
SIZES = {8: ("ldr", "str", "x"), 4: ("ldr", "str", "w"), 1: ("ldrb", "strb", "w")}


def sized(reg, prefix):
    return prefix + reg[1:]


class FunctionEmitter:
    def __init__(self, fn, alloc, uid):
        self.fn, self.uid = fn, uid
        self.loc, self.saved, self.nslots = alloc.loc, alloc.saved, alloc.nslots
        self.kept = alloc.kept
        # in a generator, an exception handler has lost x28 like every other register
        self.handlers = {ins.extra for ins in fn.code if ins.op == "tryenter"} if fn.gen is not None else ()
        self.lines = []
        self.nlabels = 0
        self.overflows = False
        self.none_checks = set()

    def o(self, text):
        self.lines.append("    " + text)

    def label(self):
        self.nlabels += 1
        return f"Lm{self.uid}_{self.nlabels}"

    def overflow(self):
        self.overflows = True
        return f"Lovf{self.uid}"

    def imm(self, reg, value):
        if -0x10000 <= value <= 0xFFFF:
            self.o(f"mov {reg}, #{value}")
            return
        op = "movz"
        for shift in (0, 16, 32, 48):
            chunk = (value >> shift) & 0xFFFF
            if chunk:
                self.o(f"{op} {reg}, #{chunk}, lsl #{shift}")
                op = "movk"

    def frame_mem(self, offset):
        """Memory operand for the word `offset` bytes below the frame pointer."""
        if offset <= 256:
            return f"[x29, #-{offset}]"
        self.o(f"sub x10, x29, #{offset & 0xFFF}")
        if offset >> 12:
            self.o(f"sub x10, x10, #{offset >> 12}, lsl #12")
        return "[x10]"

    def slot(self, where):
        if where[0] == "gslot":     # in the generator object, behind its parameters
            offset = G_FRAME + 8 * (self.fn.gen + where[1])
            if offset <= 32760:
                return f"[x28, #{offset}]"
            self.imm("x10", offset)
            return "[x28, x10]"
        return self.frame_mem(8 * (len(self.saved) + where[1] + 1))

    # A value lives in an integer register (x11 ...), in a float register (d8 ...: only values
    # that are floats, see regalloc.py) or in a slot on the stack. src/dst/done give every
    # instruction its operands in integer registers wherever they live; the float instructions
    # use fsrc/fdst/fdone, which do the same with float registers, so that a float that lives in
    # one is computed with where it is.

    def src(self, v, scratch):
        """Integer register holding v, reloading it from the stack or a float register if necessary."""
        where = self.loc[v]
        if isinstance(where, str):
            if where[0] == "d":
                self.o(f"fmov {scratch}, {where}")
                return scratch
            return where
        self.o(f"ldr {scratch}, {self.slot(where)}")
        return scratch

    def dst(self, v):
        where = self.loc[v]
        return where if isinstance(where, str) and where[0] != "d" else "x16"

    def done(self, v):
        where = self.loc[v]
        if not isinstance(where, str):
            self.o(f"str x16, {self.slot(where)}")
        elif where[0] == "d":
            self.o(f"fmov {where}, x16")

    def fsrc(self, v, scratch):
        """Float register holding v; `scratch` is d0 or d1."""
        where = self.loc[v]
        if isinstance(where, str):
            if where[0] == "d":
                return where
            self.o(f"fmov {scratch}, {where}")
            return scratch
        self.o(f"ldr {scratch}, {self.slot(where)}")
        return scratch

    def fdst(self, v):
        where = self.loc[v]
        return where if isinstance(where, str) and where[0] == "d" else "d0"

    def fdone(self, v):
        where = self.loc[v]
        if not isinstance(where, str):
            self.o(f"str d0, {self.slot(where)}")
        elif where[0] != "d":
            self.o(f"fmov {where}, d0")

    def move(self, to, frm):
        """One place to another: registers of either kind, or slots."""
        if to == frm:
            return
        if isinstance(to, str):
            if isinstance(frm, str):
                self.o(f"{'mov' if to[0] == frm[0] == 'x' else 'fmov'} {to}, {frm}")
            else:
                self.o(f"ldr {to}, {self.slot(frm)}")
        elif isinstance(frm, str):
            self.o(f"str {frm}, {self.slot(to)}")
        else:
            self.o(f"ldr x16, {self.slot(frm)}")
            self.o(f"str x16, {self.slot(to)}")

    def to_arg(self, v, reg):
        if isinstance(v, Imm):
            if v.op == "const":
                self.imm(reg, v.value)
            else:
                self.o(f"adrp {reg}, {v.value}@PAGE")
                self.o(f"add {reg}, {reg}, {v.value}@PAGEOFF")
            return
        self.move(reg, self.loc[v])

    def stack_args(self, more):
        """Puts the arguments past the eighth on the stack, in order, and says how much room they took."""
        if not more:
            return 0
        room = (8 * len(more) + 15) & ~15
        self.o(f"sub sp, sp, #{room}")
        for k, v in enumerate(more):
            where = None if isinstance(v, Imm) else self.loc[v]
            if isinstance(where, str) and where[0] == "x":
                reg = where
            else:                   # a constant, a float register or a slot (slots hang from x29, not from sp)
                reg = "x16"
                if where is None:
                    self.to_arg(v, reg)
                else:
                    self.move(reg, where)
            self.o(f"str {reg}, [sp, #{8 * k}]")
        return room

    def from_result(self, v, reg):
        where = self.loc.get(v)
        if where is not None:
            self.move(where, reg)

    def run(self):
        fn = self.fn
        gen = fn.gen is not None
        self.lines += ["", "    .p2align 2"]
        if gen:
            self.lines += ["    .p2align 3", f"    .quad {fn.gen + self.kept}"]
        if fn.exported:
            self.lines.append(f"    .globl {fn.symbol}")
        self.lines.append(f"{fn.symbol}:" + ("" if fn.exported else f"    // {fn.name}"))
        self.o("stp x29, x30, [sp, #-16]!")
        self.o("mov x29, sp")
        if fn.stack_mark:           # megabytes of stack that code called from here may use
            self.o(f"sub x9, sp, #{fn.stack_mark >> 12}, lsl #12")
            self.o("adrp x10, _rtg_stack_limit@PAGE")
            self.o("str x9, [x10, _rtg_stack_limit@PAGEOFF]")
        elif fn.stack_check:
            self.o("adrp x9, _rtg_stack_limit@PAGE")
            self.o("ldr x9, [x9, _rtg_stack_limit@PAGEOFF]")
            self.o("cmp sp, x9")
            self.o(f"b.lo Lstack{self.uid}")
        frame = (8 * (len(self.saved) + self.nslots) + 15) & ~15
        if 0 < frame <= 4095:
            self.o(f"sub sp, sp, #{frame}")
        elif frame:
            self.imm("x9", frame)
            self.o("sub sp, sp, x9")
        for k, reg in enumerate(self.saved):
            self.o(f"str {reg}, {self.frame_mem(8 * (k + 1))}")
        for i, p in enumerate(fn.params):
            if i < 8:
                self.from_result(p, f"x{i}")
            elif self.loc.get(p) is not None:   # past the eighth: on the caller's stack, above our frame record
                self.o(f"ldr x16, [x29, #{16 + 8 * (i - 8)}]")
                self.move(self.loc[p], "x16")
        if gen:
            # Go on behind the last `yield`, or at the top the first time.
            # Until the next `yield` says otherwise the generator counts as
            # finished: asking it again (it raised, say) leads straight out.
            self.o("mov x28, x0")
            if self.handlers:
                self.o(f"str x28, {self.frame_mem(8 * (len(self.saved) + 1))}")
            self.o(f"ldr x9, [x28, #{G_PC}]")
            self.o(f"adr x10, Lgend{self.uid}")
            self.o(f"str x10, [x28, #{G_PC}]")
            self.o("mov x10, #1")
            self.o(f"str x10, [x28, #{G_STATE}]")
            self.o(f"cbz x9, Lgtop{self.uid}")
            self.o("br x9")
            self.lines.append(f"Lgtop{self.uid}:")
        for ins in fn.code:
            self.ins(ins)
        if gen:
            self.lines.append(f"Lgend{self.uid}:")
        for k, reg in enumerate(self.saved):
            self.o(f"ldr {reg}, {self.frame_mem(8 * (k + 1))}")
        self.o("mov sp, x29")
        self.o("ldp x29, x30, [sp], #16")
        self.o("ret")
        if self.overflows:
            self.lines.append(f"Lovf{self.uid}:")
            self.o("bl _rt_overflow")
        if fn.stack_check and not fn.stack_mark:
            self.lines.append(f"Lstack{self.uid}:")
            self.o("bl _rt_stack_overflow")
        for kind in sorted(self.none_checks):
            self.lines.append(f"Lnone_{kind}{self.uid}:")
            self.o(f"bl _rt_none_{kind}")
        return self.lines

    def ins(self, ins):
        op, e, o = ins.op, ins.extra, self.o
        s = ins.srcs
        if op == "comment":
            o("// " + e)
        elif op == "label":
            self.lines.append(e + ":")
            if e in self.handlers:
                o(f"ldr x28, {self.frame_mem(8 * (len(self.saved) + 1))}")
        elif op == "jmp":
            o(f"b {e}")
        elif op == "const":
            self.imm(self.dst(ins.dst), e)
            self.done(ins.dst)
        elif op == "addr":
            d = self.dst(ins.dst)
            o(f"adrp {d}, {e}@PAGE")
            o(f"add {d}, {d}, {e}@PAGEOFF")
            self.done(ins.dst)
        elif op == "got":
            d = self.dst(ins.dst)
            o(f"adrp {d}, {e}@GOTPAGE")
            o(f"ldr {d}, [{d}, {e}@GOTPAGEOFF]")
            self.done(ins.dst)
        elif op == "mov":
            self.move(self.loc[ins.dst], self.loc[s[0]])
        elif op in ("add", "sub"):
            a, b, d = self.src(s[0], "x16"), self.src(s[1], "x17"), self.dst(ins.dst)
            o(f"{op}s {d}, {a}, {b}")
            o(f"b.vs {self.overflow()}")
            self.done(ins.dst)
        elif op in ("addi", "subi"):
            a, d = self.src(s[0], "x16"), self.dst(ins.dst)
            o(f"{op[:3]}s {d}, {a}, #{e}")
            o(f"b.vs {self.overflow()}")
            self.done(ins.dst)
        elif op == "mul":
            a, b, d = self.src(s[0], "x16"), self.src(s[1], "x17"), self.dst(ins.dst)
            o(f"smulh x9, {a}, {b}")
            o(f"mul x10, {a}, {b}")
            o("cmp x9, x10, asr #63")       # the high half must be the sign extension
            o(f"b.ne {self.overflow()}")
            o(f"mov {d}, x10")
            self.done(ins.dst)
        elif op == "lsl":
            a, b, d = self.src(s[0], "x16"), self.src(s[1], "x17"), self.dst(ins.dst)
            o(f"cmp {b}, #63")
            o(f"b.hi {self.overflow()}")
            o(f"lsl x9, {a}, {b}")
            o(f"asr x10, x9, {b}")          # shifting back must give the input again
            o(f"cmp x10, {a}")
            o(f"b.ne {self.overflow()}")
            o(f"mov {d}, x9")
            self.done(ins.dst)
        elif op == "asr":
            a, b, d = self.src(s[0], "x16"), self.src(s[1], "x17"), self.dst(ins.dst)
            o(f"cmp {b}, #0")
            o(f"b.lt {self.overflow()}")    # negative shift count
            o("mov x9, #63")
            o(f"cmp {b}, x9")
            o(f"csel x9, {b}, x9, ls")
            o(f"asr {d}, {a}, x9")
            self.done(ins.dst)
        elif op in SIMPLE:
            a, b, d = self.src(s[0], "x16"), self.src(s[1], "x17"), self.dst(ins.dst)
            o(f"{SIMPLE[op]} {d}, {a}, {b}")
            self.done(ins.dst)
        elif op in ("andi", "asri"):
            a, d = self.src(s[0], "x16"), self.dst(ins.dst)
            o(f"{op[:3]} {d}, {a}, #{e}")
            self.done(ins.dst)
        elif op in ("floordiv", "mod"):
            a, b, d = self.src(s[0], "x16"), self.src(s[1], "x17"), self.dst(ins.dst)
            skip = self.label()
            if e:   # the divisor may be -1, and -(smallest int) does not fit
                usual = self.label()
                o(f"cmn {b}, #1")
                o(f"b.ne {usual}")
                if op == "floordiv":
                    o(f"negs x9, {a}")
                    o(f"b.vs {self.overflow()}")
                o("mov x10, #0")
                o(f"b {skip}")
                self.lines.append(usual + ":")
            o(f"sdiv x9, {a}, {b}")
            o(f"msub x10, x9, {b}, {a}")
            o(f"cbz x10, {skip}")           # Python rounds towards -infinity: fix up
            o(f"eor x8, x10, {b}")          # when the remainder and the divisor
            o(f"tbz x8, #63, {skip}")       # have different signs
            o("sub x9, x9, #1")
            o(f"add x10, x10, {b}")
            self.lines.append(skip + ":")
            o(f"mov {d}, {'x9' if op == 'floordiv' else 'x10'}")
            self.done(ins.dst)
        elif op == "neg":
            a, d = self.src(s[0], "x16"), self.dst(ins.dst)
            o(f"negs {d}, {a}")
            o(f"b.vs {self.overflow()}")
            self.done(ins.dst)
        elif op == "mvn":
            a, d = self.src(s[0], "x16"), self.dst(ins.dst)
            o(f"mvn {d}, {a}")
            self.done(ins.dst)
        elif op == "cset":
            a, b, d = self.src(s[0], "x16"), self.src(s[1], "x17"), self.dst(ins.dst)
            o(f"cmp {a}, {b}")
            o(f"cset {d}, {e}")
            self.done(ins.dst)
        elif op == "cseti":
            a, d = self.src(s[0], "x16"), self.dst(ins.dst)
            o(f"cmp {a}, #{e[1]}")
            o(f"cset {d}, {e[0]}")
            self.done(ins.dst)
        elif op == "br":
            a, b = self.src(s[0], "x16"), self.src(s[1], "x17")
            o(f"cmp {a}, {b}")
            o(f"b.{e[0]} {e[1]}")
        elif op == "bri":
            a = self.src(s[0], "x16")
            cond, value, target = e
            if value == 0 and cond in ("eq", "ne"):
                o(f"{'cbz' if cond == 'eq' else 'cbnz'} {a}, {target}")
            else:
                o(f"cmp {a}, #{value}")
                o(f"b.{cond} {target}")
        elif op == "call":
            room = self.stack_args(s[8:])
            for i, v in enumerate(s[:8]):
                self.to_arg(v, f"x{i}")
            o(f"bl {e}")
            if room:
                o(f"add sp, sp, #{room}")
            if ins.dst is not None:
                self.from_result(ins.dst, "x0")
        elif op == "callr":
            room = self.stack_args(s[9:])
            o(f"mov x9, {self.src(s[0], 'x9')}")
            for i, v in enumerate(s[1:9]):
                self.to_arg(v, f"x{i}")
            o("blr x9")
            if room:
                o(f"add sp, sp, #{room}")
            if ins.dst is not None:
                self.from_result(ins.dst, "x0")
        elif op in ("fadd", "fsub", "fmul", "fdiv"):
            a, b, d = self.fsrc(s[0], "d0"), self.fsrc(s[1], "d1"), self.fdst(ins.dst)
            o(f"{op} {d}, {a}, {b}")
            self.fdone(ins.dst)
        elif op == "itof":
            a, d = self.src(s[0], "x16"), self.fdst(ins.dst)
            o(f"scvtf {d}, {a}")
            self.fdone(ins.dst)
        elif op in ("fsqrt", "frint", "fsingle"):
            a, d = self.fsrc(s[0], "d0"), self.fdst(ins.dst)
            if op == "fsingle":         # to single precision and back: the processor does the rounding
                o(f"fcvt s0, {a}")
                o(f"fcvt {d}, s0")
            else:
                o(f"{'fsqrt' if op == 'fsqrt' else 'frint' + e} {d}, {a}")
            self.fdone(ins.dst)
        elif op in ("fcset", "fbr"):
            a, b = self.fsrc(s[0], "d0"), self.fsrc(s[1], "d1")
            o(f"fcmp {a}, {b}")
            if op == "fbr":
                o(f"b.{e[0]} {e[1]}")
            else:
                o(f"cset {self.dst(ins.dst)}, {e}")
                self.done(ins.dst)
        elif op == "ccall":
            symbol, nfloat, float_result = e
            room = self.stack_args(s[nfloat + 8:])
            for i, v in enumerate(s[nfloat:nfloat + 8]):
                self.to_arg(v, f"x{i}")
            for i, v in enumerate(s[:nfloat]):
                self.move(f"d{i}", self.loc[v])
            o(f"bl {symbol}")
            if room:
                o(f"add sp, sp, #{room}")
            if ins.dst is not None:
                self.from_result(ins.dst, "d0" if float_result else "x0")
        elif op == "nonnull":
            self.none_checks.add(e)
            o(f"cbz {self.src(s[0], 'x16')}, Lnone_{e}{self.uid}")
        elif op == "umul":
            a, b, d = self.src(s[0], "x16"), self.src(s[1], "x17"), self.dst(ins.dst)
            o(f"mul {d}, {a}, {b}")
            self.done(ins.dst)
        elif op == "tryenter":
            rec = self.src(s[0], "x16")
            o("mov x9, sp")
            o(f"str x9, [{rec}]")
            o(f"str x29, [{rec}, #8]")
            o(f"adr x9, {e}")
            o(f"str x9, [{rec}, #16]")
        elif op == "unwind":
            sp, fp, pc = self.src(s[0], "x9"), self.src(s[1], "x16"), self.src(s[2], "x17")
            o(f"mov sp, {sp}")
            o(f"mov x29, {fp}")
            o(f"br {pc}")
        elif op == "yield":
            back = self.label()
            self.to_arg(s[0], "x0")
            o(f"adr x9, {back}")
            o(f"str x9, [x28, #{G_PC}]")
            o(f"str xzr, [x28, #{G_STATE}]")
            o(f"b Lgend{self.uid}")
            self.lines.append(back + ":")
        elif op == "genself":
            o(f"mov {self.dst(ins.dst)}, x28")
            self.done(ins.dst)
        elif op == "syscall":
            for i, v in enumerate(s if e is not None else s[:-1]):
                self.to_arg(v, f"x{i}")
            if e is not None:
                self.imm("x16", e)
            else:
                self.to_arg(s[-1], "x16")
            o("svc #0x80")
            o("csneg x0, x0, x0, cc")       # carry set means error: return -errno
            self.from_result(ins.dst, "x0")
        elif op == "ret":
            self.to_arg(s[0], "x0")
        elif op == "load":
            base, d = self.src(s[0], "x16"), self.dst(ins.dst)
            load, _, prefix = SIZES[e[1]]
            o(f"{load} {sized(d, prefix)}, [{base}, #{e[0]}]")
            self.done(ins.dst)
        elif op == "store":
            v, base = self.src(s[0], "x16"), self.src(s[1], "x17")
            _, store, prefix = SIZES[e[1]]
            o(f"{store} {sized(v, prefix)}, [{base}, #{e[0]}]")
        elif op == "loadidx":
            base, index = self.src(s[0], "x16"), self.src(s[1], "x17")
            where = self.loc[ins.dst]
            if isinstance(where, str) and where[0] == "d":      # a float, loaded where it lives
                o(f"ldr {where}, [{base}, {index}, lsl #3]")
            else:
                d = self.dst(ins.dst)
                o(f"ldr {d}, [{base}, {index}, lsl #3]")
                self.done(ins.dst)
        elif op == "storeidx":
            where = self.loc.get(s[0]) if not isinstance(s[0], Imm) else None
            v = where if isinstance(where, str) and where[0] == "d" else self.src(s[0], "x9")
            base, index = self.src(s[1], "x16"), self.src(s[2], "x17")
            o(f"str {v}, [{base}, {index}, lsl #3]")
        elif op == "loadg":
            d = self.dst(ins.dst)
            o(f"adrp x9, {e}@PAGE")
            o(f"ldr {d}, [x9, {e}@PAGEOFF]")
            self.done(ins.dst)
        elif op == "storeg":
            v = self.src(s[0], "x16")
            o(f"adrp x9, {e}@PAGE")
            o(f"str {v}, [x9, {e}@PAGEOFF]")
        elif op == "incref":
            a, skip = self.src(s[0], "x16"), self.label()
            o(f"cbz {a}, {skip}")           # None
            o(f"ldr x9, [{a}]")
            o(f"tbnz x9, #63, {skip}")      # negative count: immortal object
            o("add x9, x9, #1")
            o(f"str x9, [{a}]")
            self.lines.append(skip + ":")
        else:
            raise AssertionError(f"no code generator for IR instruction '{op}'")


def string_object(label, text):
    """A string literal: an immortal heap-shaped object in read-only data."""
    lines = ["    .p2align 3", f"{label}:    // {text!r}", f"    .quad -1, 0, {len(text)}"]
    codes = [str(ord(c)) for c in text]
    for i in range(0, len(codes), 16):
        lines.append("    .long " + ", ".join(codes[i:i + 16]))
    return lines


def emit_program(filename, sections, strings, records, data, tail=()):
    """sections: [(title, [(function, allocation)])], strings: {text: label},
    records: [(label, comment, [words])] read-only tables (type descriptors,
    class records), data: [(symbol, initial value)], tail: extra lines"""
    lines = [f"// Generated by Party from {filename}", "",
             "    .section __TEXT,__text,regular,pure_instructions"]
    uid = 0
    for title, functions in sections:
        if title and functions:
            lines += ["", f"// ---- {title} ----"]
        for fn, alloc in functions:
            uid += 1
            lines += FunctionEmitter(fn, alloc, uid).run()
    if strings:
        lines += ["", "    .section __TEXT,__const"]
        for text, label in strings.items():
            lines += string_object(label, text)
    if records:
        lines += ["", "    .section __DATA,__const", "    .p2align 3"]
        for label, comment, words in records:
            lines.append(f"{label}:    // {comment}")
            lines.append("    .quad " + ", ".join(str(w) for w in words))
    if data:
        lines += ["", "    .section __DATA,__data", "    .p2align 3"]
        lines += [f"{symbol}: .quad {value}" for symbol, value in data]
    lines += tail
    return "\n".join(lines) + "\n"
