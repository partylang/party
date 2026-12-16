// What the processor noted during a loop: a division by zero (2), an overflow (4), an underflow
// (8), an operation without an answer (1). A helper thread leaves what it noted in _pk_fp_shared.
    .section __TEXT,__text,regular,pure_instructions

// pk_fp_open(): forgets what was noted before
    .globl _pk_fp_open
    .p2align 4
_pk_fp_open:
    mrs x9, fpsr
    tst x9, #0xf
    b.ne 1f
    ret
1:  msr fpsr, xzr
    ret

// pk_fp_take(): what was noted since, by this thread and the helpers, which forget it
    .globl _pk_fp_take
    .p2align 4
_pk_fp_take:
    mrs x9, fpsr
    adrp x10, _pk_fp_shared@PAGE
    add x10, x10, _pk_fp_shared@PAGEOFF
    ldr x11, [x10]
    orr x0, x9, x11
    ands x0, x0, #0xf
    b.ne 1f
    ret
1:  msr fpsr, xzr
    swpal xzr, x11, [x10]
    ret

    .globl _pk_fp_shared
    .section __DATA,__data
    .p2align 7
_pk_fp_shared:
    .quad 0
    .space 120
    .text

// pk_spills(op, kind, a, b): whether a + b (1), a - b (2) or a * b (3) of two whole numbers does not fit into their kind
// (1 int8, 2 uint8, 3 int16 ... 8 uint64); a and b are given in 64 bits
    .globl _pk_spills
    .p2align 2
_pk_spills:
    cmp x1, #7
    b.eq 3f
    b.hi 6f
    cmp x0, #2
    add x4, x2, x3
    b.lo 1f
    sub x4, x2, x3
    b.eq 1f
    mul x4, x2, x3
1:  cmp x1, #1
    sxtb x5, w4
    b.eq 2f
    cmp x1, #2
    and x5, x4, #0xff
    b.eq 2f
    cmp x1, #3
    sxth x5, w4
    b.eq 2f
    cmp x1, #4
    and x5, x4, #0xffff
    b.eq 2f
    cmp x1, #5
    sxtw x5, w4
    b.eq 2f
    mov w5, w4
2:  cmp x4, x5
    cset x0, ne
    ret
3:  cmp x0, #2                  // int64
    b.eq 4f
    b.hi 5f
    adds x4, x2, x3
    cset x0, vs
    ret
4:  subs x4, x2, x3
    cset x0, vs
    ret
5:  mul x4, x2, x3
    smulh x5, x2, x3
    cmp x5, x4, asr #63
    cset x0, ne
    ret
6:  cmp x0, #2                  // uint64
    b.eq 7f
    b.hi 8f
    adds x4, x2, x3
    cset x0, cs
    ret
7:  subs x4, x2, x3
    cset x0, lo
    ret
8:  umulh x5, x2, x3
    cmp x5, #0
    cset x0, ne
    ret
