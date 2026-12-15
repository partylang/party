"""Register allocation: liveness analysis followed by linear scan.

Values that must survive a call get a callee-saved register; everything else
prefers a caller-saved one. When registers run out, the value that is used
least for the time it would hold a register is kept on the stack instead,
where a use inside a loop counts eight times one outside it, and one in a
loop inside that eight times again: what the innermost loop reads on every
turn stays in a register. (Of two values worth as much, the one whose
lifetime ends last goes.)

The body of a generator (see ir.py) returns at every `yield` and is entered
again behind it, with the registers and the stack frame of that later call.
So what is live across a `yield` gets a slot in the generator object instead,
which x28 points at for the whole body.
"""
from .ir import CALLS, NO_RETURN, VReg
from .typesys import FLOAT, resolve

CALLER_SAVED = ["x11", "x12", "x13", "x14", "x15"]
CALLEE_SAVED = ["x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28"]
# A value that is a float lives in a float register, so that arithmetic on it needs no moves
# between the two kinds of register. d0 to d7 are left to the instructions themselves and to
# calls into C; of d8 to d15 a function that is called must leave the low halves as they were.
FLOAT_CALLER_SAVED = ["d16", "d17", "d18", "d19", "d20", "d21", "d22", "d23"]
FLOAT_CALLEE_SAVED = ["d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15"]
EVERY_SAVED = CALLEE_SAVED + FLOAT_CALLEE_SAVED


def is_float(v):
    return resolve(v.type) is FLOAT


class Allocation:
    def __init__(self, loc, saved, nslots, kept=0):
        self.loc = loc          # VReg -> register name, ("slot", n), or ("gslot", n) in a generator object
        self.saved = saved      # callee-saved registers the function uses
        self.nslots = nslots
        self.kept = kept        # slots used in the generator object


def allocate(fn):
    code = fn.code
    gen = fn.gen is not None
    if fn.has_try and not gen:
        # An exception arrives with every register lost, so all values of a
        # function that catches one live in memory.
        loc = {}
        for v in fn.params + [r for ins in code for r in [ins.dst] + ins.srcs]:
            if isinstance(v, VReg) and v not in loc:
                loc[v] = ("slot", len(loc))
        return Allocation(loc, list(EVERY_SAVED), len(loc))
    n = len(code)
    vregs, bits = [], {}

    def bit(v):
        if v not in bits:
            bits[v] = 1 << len(vregs)
            vregs.append(v)
        return bits[v]

    labels = {ins.extra: i for i, ins in enumerate(code) if ins.op == "label"}
    use, define, succ = [0] * n, [0] * n, [()] * n
    for i, ins in enumerate(code):
        for v in ins.srcs:
            if isinstance(v, VReg):
                use[i] |= bit(v)
        if ins.dst is not None:
            define[i] = bit(ins.dst)
        if ins.op == "jmp":
            succ[i] = (labels[ins.extra],)
        elif ins.op in ("br", "bri", "fbr"):
            succ[i] = (labels[ins.extra[-1]], i + 1)
        elif ins.op == "call" and ins.extra in NO_RETURN:
            pass        # it raises: nothing has to survive it
        elif ins.op != "ret" and i + 1 < n:
            succ[i] = (i + 1,)
    if fn.has_try:
        # (A generator.) Anything may raise, and then a handler runs next:
        # what a handler reads is needed wherever an exception could start.
        handlers = tuple(labels[ins.extra] for ins in code if ins.op == "tryenter")
        succ = [s + handlers for s in succ]

    live_in, live_out = [0] * n, [0] * n
    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            out = 0
            for s in succ[i]:
                out |= live_in[s]
            inn = use[i] | (out & ~define[i])
            if out != live_out[i] or inn != live_in[i]:
                live_out[i], live_in[i] = out, inn
                changed = True

    # One interval per register: from its first to its last live position.
    start, end = {}, {}
    for p in fn.params:
        if p in bits:
            start[p] = end[p] = -1
    crossing = across_yield = 0
    for i, ins in enumerate(code):
        if ins.op == "yield":
            across_yield |= live_out[i]
        mask = live_in[i] | live_out[i] | use[i] | define[i]
        while mask:
            low = mask & -mask
            v = vregs[low.bit_length() - 1]
            start.setdefault(v, i)
            end[v] = i
            mask ^= low
        if ins.op in CALLS:
            crossing |= live_out[i] & ~define[i]

    # How much each value is used: every instruction that reads or writes it counts,
    # eight times more for each loop it is in. A loop is what a jump back encloses.
    turns = [0] * (n + 1)
    for i, ins in enumerate(code):
        target = labels.get(ins.extra if ins.op == "jmp" else ins.extra[-1]) if ins.op in ("jmp", "br", "bri", "fbr") else None
        if target is not None and target <= i:
            turns[target] += 1
            turns[i + 1] -= 1
    used, depth = {}, 0
    for i, ins in enumerate(code):
        depth += turns[i]
        weight = 8 ** min(depth, 6)
        for v in ins.srcs + [ins.dst]:
            if isinstance(v, VReg):
                used[v] = used.get(v, 0) + weight

    if fn.has_try:
        # A generator that catches exceptions: every value in memory, as
        # above. In the generator object if it is needed after a `yield`,
        # else on the stack, whose slot 0 is where a handler finds x28 again.
        loc, nslots, kept = {}, 1, 0
        for v in vregs:
            if across_yield & bits[v]:
                loc[v] = ("gslot", kept)
                kept += 1
            else:
                loc[v] = ("slot", nslots)
                nslots += 1
        return Allocation(loc, list(EVERY_SAVED), nslots, kept)

    # pools by (is a float, must survive a call)
    free = {(False, False): list(CALLER_SAVED), (False, True): list(CALLEE_SAVED),
            (True, False): list(FLOAT_CALLER_SAVED), (True, True): list(FLOAT_CALLEE_SAVED)}
    callee = set(EVERY_SAVED)
    loc, active, saved, nslots, kept = {}, [], set(), 0, 0
    if gen:
        free[(False, True)].remove("x28")
        saved.add("x28")
    def worth(a):
        """How much a register is worth to a value: its uses (by loop depth), for each instruction it
        would hold the register. A value used in every loop of a long function is not thereby worth
        more, in any one loop, than what that loop alone reads on every turn. (The power was
        chosen by measuring: with 1 a long-lived value that many loops do need loses too often.)"""
        return (used.get(a, 0) / (end[a] - start[a] + 1) ** 0.75, -end[a])

    for v in sorted(start, key=lambda v: (start[v], v.id)):
        if across_yield & bits[v]:
            loc[v] = ("gslot", kept)
            kept += 1
            continue
        for a in [a for a in active if end[a] < start[v]]:
            active.remove(a)
            free[(loc[a][0] == "d", loc[a] in callee)].append(loc[a])
        needs_callee = bool(crossing & bits[v])
        floating = is_float(v)
        if not needs_callee and free[(floating, False)]:
            reg = free[(floating, False)].pop()
        elif free[(floating, True)]:
            reg = free[(floating, True)].pop(0)
        else:
            candidates = [a for a in active if (loc[a][0] == "d") == floating and (not needs_callee or loc[a] in callee)]
            victim = min(candidates, key=worth, default=None)
            if victim is None or worth(victim) >= worth(v):
                loc[v] = ("slot", nslots)
                nslots += 1
                continue
            reg = loc[victim]
            loc[victim] = ("slot", nslots)
            nslots += 1
            active.remove(victim)
        loc[v] = reg
        active.append(v)
        if reg in callee:
            saved.add(reg)
    return Allocation(loc, sorted(saved, key=lambda r: (r[0], int(r[1:]))), nslots, kept)
