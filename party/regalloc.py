"""Register allocation: liveness analysis followed by linear scan.

Values that must survive a call get a callee-saved register; everything else
prefers a caller-saved one. When registers run out, the value whose lifetime
ends last is kept on the stack instead.
"""
from .ir import CALLS, NO_RETURN, VReg

CALLER_SAVED = ["x11", "x12", "x13", "x14", "x15"]
CALLEE_SAVED = ["x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28"]


class Allocation:
    def __init__(self, loc, saved, nslots):
        self.loc = loc          # VReg -> register name, or ("slot", n)
        self.saved = saved      # callee-saved registers the function uses
        self.nslots = nslots


def allocate(fn):
    code = fn.code
    if fn.has_try:
        # An exception arrives with every register lost, so all values of a
        # function that catches one live in memory.
        loc = {}
        for v in fn.params + [r for ins in code for r in [ins.dst] + ins.srcs]:
            if isinstance(v, VReg) and v not in loc:
                loc[v] = ("slot", len(loc))
        return Allocation(loc, list(CALLEE_SAVED), len(loc))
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
    crossing = 0
    for i, ins in enumerate(code):
        mask = live_in[i] | live_out[i] | use[i] | define[i]
        while mask:
            low = mask & -mask
            v = vregs[low.bit_length() - 1]
            start.setdefault(v, i)
            end[v] = i
            mask ^= low
        if ins.op in CALLS:
            crossing |= live_out[i] & ~define[i]

    free = {False: list(CALLER_SAVED), True: list(CALLEE_SAVED)}
    callee = set(CALLEE_SAVED)
    loc, active, saved, nslots = {}, [], set(), 0
    for v in sorted(start, key=lambda v: (start[v], v.id)):
        for a in [a for a in active if end[a] < start[v]]:
            active.remove(a)
            free[loc[a] in callee].append(loc[a])
        needs_callee = bool(crossing & bits[v])
        if not needs_callee and free[False]:
            reg = free[False].pop()
        elif free[True]:
            reg = free[True].pop(0)
        else:
            candidates = [a for a in active if not needs_callee or loc[a] in callee]
            victim = max(candidates, key=end.get, default=None)
            if victim is None or end[victim] <= end[v]:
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
    return Allocation(loc, sorted(saved, key=lambda r: int(r[1:])), nslots)
