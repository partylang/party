// The inner loops of party.numpy, by hand, for ARM64 with NEON: two doubles to an
// instruction, eight to a turn of each loop. The C calling convention: arguments in
// x0.. and d0.., nothing kept in the registers a caller expects back (x19-x28, d8-d15).
// Every result is the one the same loop gives one number at a time, to the last bit;
// pk_psum adds in the order NumPy's sum does, so its answer is NumPy's to the last bit.

    .section __TEXT,__text,regular,pure_instructions

// pk_<name>(dst, a, b, n): dst[i] = a[i] <op> b[i]. dst may be a or b.
.macro BINARY name, op
    .globl _pk_\name
    .p2align 4
_pk_\name:
    subs x3, x3, #8
    b.lt 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q4, q5, [x2], #32
    ldp q6, q7, [x2], #32
    \op v0.2d, v0.2d, v4.2d
    \op v1.2d, v1.2d, v5.2d
    \op v2.2d, v2.2d, v6.2d
    \op v3.2d, v3.2d, v7.2d
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x3, x3, #8
    b.ge 1b
2:  adds x3, x3, #8
    b.eq 4f
3:  ldr d0, [x1], #8
    ldr d4, [x2], #8
    \op d0, d0, d4
    str d0, [x0], #8
    subs x3, x3, #1
    b.ne 3b
4:  ret
.endm

    BINARY add, fadd
    BINARY sub, fsub
    BINARY mul, fmul
    BINARY div, fdiv

// pk_<name>(dst, a, n, c in d0): dst[i] = a[i] <op> c, or c <op> a[i] for the r... ones.
.macro WITH_NUMBER name, op, swapped
    .globl _pk_\name
    .p2align 4
_pk_\name:
    dup v16.2d, v0.d[0]
    subs x2, x2, #8
    b.lt 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
.if \swapped
    \op v0.2d, v16.2d, v0.2d
    \op v1.2d, v16.2d, v1.2d
    \op v2.2d, v16.2d, v2.2d
    \op v3.2d, v16.2d, v3.2d
.else
    \op v0.2d, v0.2d, v16.2d
    \op v1.2d, v1.2d, v16.2d
    \op v2.2d, v2.2d, v16.2d
    \op v3.2d, v3.2d, v16.2d
.endif
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x2, x2, #8
    b.ge 1b
2:  adds x2, x2, #8
    b.eq 4f
3:  ldr d0, [x1], #8
.if \swapped
    \op d0, d16, d0
.else
    \op d0, d0, d16
.endif
    str d0, [x0], #8
    subs x2, x2, #1
    b.ne 3b
4:  ret
.endm

    WITH_NUMBER adds, fadd, 0
    WITH_NUMBER muls, fmul, 0
    WITH_NUMBER divs, fdiv, 0
    WITH_NUMBER rsubs, fsub, 1
    WITH_NUMBER rdivs, fdiv, 1

// pk_psum(a, n) -> d0: the sum NumPy gives, to the last bit. NumPy adds in pairs: under 8
// numbers one after the other; up to 128 in eight running sums that are then added as
// ((0+1)+(2+3))+((4+5)+(6+7)), the odd ones after; more than that as the sum of two halves,
// the first a whole number of eights. Its eight sums wait on each other, one add at a time.
// Two halves that are both blocks do not wait on each other, so here they run together:
// sixteen sums at once, and the same answer.
    .globl _pk_psum
    .p2align 4
_pk_psum:
    cmp x1, #8
    b.ge 1f
    movi d0, #0
    cbz x1, 9f
0:  ldr d1, [x0], #8
    fadd d0, d0, d1
    subs x1, x1, #1
    b.ne 0b
9:  ret
1:  cmp x1, #128
    b.gt 5f
    ldp q0, q1, [x0]                // one block
    ldp q2, q3, [x0, #32]
    and x9, x1, #-8
    add x10, x0, #64
    add x11, x0, x9, lsl #3         // where its whole eights end
    add x12, x0, x1, lsl #3         // where it ends
    b 3f
2:  ldp q16, q17, [x10]
    ldp q18, q19, [x10, #32]
    add x10, x10, #64
    fadd v0.2d, v0.2d, v16.2d
    fadd v1.2d, v1.2d, v17.2d
    fadd v2.2d, v2.2d, v18.2d
    fadd v3.2d, v3.2d, v19.2d
3:  cmp x10, x11
    b.lo 2b
    faddp d0, v0.2d
    faddp d1, v1.2d
    faddp d2, v2.2d
    faddp d3, v3.2d
    fadd d0, d0, d1
    fadd d2, d2, d3
    fadd d0, d0, d2
4:  cmp x10, x12
    b.hs 9b
    ldr d1, [x10], #8
    fadd d0, d0, d1
    b 4b
5:  lsr x9, x1, #1                  // more than a block: two halves
    and x9, x9, #-8                 // the first half, in whole eights
    sub x3, x1, x9                  // the second
    add x2, x0, x9, lsl #3
    cmp x3, #128
    b.gt 8f
    ldp q0, q1, [x0]                // both are blocks: together
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x2]
    ldp q6, q7, [x2, #32]
    add x10, x0, #64
    add x11, x2, #64
    and x12, x3, #-8
    add x12, x2, x12, lsl #3        // where the second's whole eights end
    add x13, x2, x3, lsl #3         // where the second ends
    b 7f
6:  ldp q16, q17, [x10]
    ldp q18, q19, [x10, #32]
    ldp q20, q21, [x11]
    ldp q22, q23, [x11, #32]
    add x10, x10, #64
    add x11, x11, #64
    fadd v0.2d, v0.2d, v16.2d
    fadd v1.2d, v1.2d, v17.2d
    fadd v2.2d, v2.2d, v18.2d
    fadd v3.2d, v3.2d, v19.2d
    fadd v4.2d, v4.2d, v20.2d
    fadd v5.2d, v5.2d, v21.2d
    fadd v6.2d, v6.2d, v22.2d
    fadd v7.2d, v7.2d, v23.2d
7:  cmp x10, x2
    b.lo 6b
    b 11f
10: ldp q20, q21, [x11]
    ldp q22, q23, [x11, #32]
    add x11, x11, #64
    fadd v4.2d, v4.2d, v20.2d
    fadd v5.2d, v5.2d, v21.2d
    fadd v6.2d, v6.2d, v22.2d
    fadd v7.2d, v7.2d, v23.2d
11: cmp x11, x12
    b.lo 10b
    faddp d0, v0.2d
    faddp d1, v1.2d
    faddp d2, v2.2d
    faddp d3, v3.2d
    fadd d0, d0, d1
    fadd d2, d2, d3
    fadd d0, d0, d2
    faddp d4, v4.2d
    faddp d5, v5.2d
    faddp d6, v6.2d
    faddp d7, v7.2d
    fadd d4, d4, d5
    fadd d6, d6, d7
    fadd d4, d4, d6
12: cmp x11, x13
    b.hs 13f
    ldr d1, [x11], #8
    fadd d4, d4, d1
    b 12b
13: fadd d0, d0, d4
    ret
8:  stp x29, x30, [sp, #-48]!       // halves that are more than blocks: each in turn
    mov x29, sp
    stp x19, x20, [sp, #16]
    str d8, [sp, #32]
    mov x19, x2
    mov x20, x3
    mov x1, x9
    bl _pk_psum
    fmov d8, d0
    mov x0, x19
    mov x1, x20
    bl _pk_psum
    fadd d0, d8, d0
    ldr d8, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// pk_take(dst, src, n, step in bytes): dst[i] = the i-th of the numbers `step` apart from src
    .globl _pk_take
    .p2align 4
_pk_take:
    cbz x2, 2f
1:  ldr d0, [x1]
    add x1, x1, x3
    str d0, [x0], #8
    subs x2, x2, #1
    b.ne 1b
2:  ret

// pk_take2(row, next row, src, n, step in bytes): for two rows of a table at once, the numbers
// above the diagonal that mirror them: n (even) pairs, read from the two columns at src
    .globl _pk_take2
    .p2align 4
_pk_take2:
    cbz x3, 2f
1:  ldr q0, [x2]
    ldr q1, [x2, x4]
    add x2, x2, x4, lsl #1
    trn1 v2.2d, v0.2d, v1.2d
    trn2 v3.2d, v0.2d, v1.2d
    str q2, [x0], #16
    str q3, [x1], #16
    subs x3, x3, #2
    b.ne 1b
2:  ret

// pk_put(dst, src, n, step in bytes): the i-th of the places `step` apart from dst = src[i]
    .globl _pk_put
    .p2align 4
_pk_put:
    cbz x2, 2f
1:  ldr d0, [x1], #8
    str d0, [x0]
    add x0, x0, x3
    subs x2, x2, #1
    b.ne 1b
2:  ret

// pk_fill(dst, n, step in bytes, c in d0)
    .globl _pk_fill
    .p2align 4
_pk_fill:
    cbz x1, 2f
1:  str d0, [x0]
    add x0, x0, x2
    subs x1, x1, #1
    b.ne 1b
2:  ret

// pk_<name>(dst, a, n): dst[i] = <op> a[i]
.macro ONE name, op
    .globl _pk_\name
    .p2align 4
_pk_\name:
    subs x2, x2, #8
    b.lt 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    \op v0.2d, v0.2d
    \op v1.2d, v1.2d
    \op v2.2d, v2.2d
    \op v3.2d, v3.2d
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x2, x2, #8
    b.ge 1b
2:  adds x2, x2, #8
    b.eq 4f
3:  ldr d0, [x1], #8
    \op d0, d0
    str d0, [x0], #8
    subs x2, x2, #1
    b.ne 3b
4:  ret
.endm

    ONE sqrt, fsqrt
    ONE neg, fneg
    ONE abs, fabs

// Comparisons of float64. True and false are bytes, 1 and 0.
// pk_<name>(dst, a, b, n): dst[i] = a[i] <op> b[i]. Eight at a time: each answer is 64 bits of
// ones or zeros, which are narrowed to a byte each.
.macro NARROW8 inverted
    uzp1 v0.4s, v0.4s, v1.4s
    uzp1 v2.4s, v2.4s, v3.4s
    uzp1 v0.8h, v0.8h, v2.8h
    xtn v0.8b, v0.8h
.if \inverted
    bic v0.8b, v31.8b, v0.8b
.else
    and v0.8b, v0.8b, v31.8b
.endif
    str d0, [x0], #8
.endm
.macro ONE_BYTE inverted
    fmov x9, d0
.if \inverted
    mvn x9, x9
.endif
    and x9, x9, #1
    strb w9, [x0], #1
.endm

.macro COMPARE name, op, inverted
    .globl _pk_\name
    .p2align 4
_pk_\name:
    movi v31.8b, #1
    subs x3, x3, #8
    b.lt 2f
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x2]
    ldp q6, q7, [x2, #32]
    add x1, x1, #64
    add x2, x2, #64
    \op v0.2d, v0.2d, v4.2d
    \op v1.2d, v1.2d, v5.2d
    \op v2.2d, v2.2d, v6.2d
    \op v3.2d, v3.2d, v7.2d
    NARROW8 \inverted
    subs x3, x3, #8
    b.ge 1b
2:  adds x3, x3, #8
    b.eq 4f
3:  ldr d0, [x1], #8
    ldr d4, [x2], #8
    \op d0, d0, d4
    ONE_BYTE \inverted
    subs x3, x3, #1
    b.ne 3b
4:  ret
.endm

    COMPARE gt, fcmgt, 0
    COMPARE ge, fcmge, 0
    COMPARE eq, fcmeq, 0
    COMPARE ne, fcmeq, 1

// pk_<name>(dst, a, n, c in d0): dst[i] = a[i] <op> c, or c <op> a[i] where `swapped`
.macro COMPARE_NUMBER name, op, swapped, inverted
    .globl _pk_\name
    .p2align 4
_pk_\name:
    movi v31.8b, #1
    dup v16.2d, v0.d[0]
    subs x2, x2, #8
    b.lt 2f
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
.if \swapped
    \op v0.2d, v16.2d, v0.2d
    \op v1.2d, v16.2d, v1.2d
    \op v2.2d, v16.2d, v2.2d
    \op v3.2d, v16.2d, v3.2d
.else
    \op v0.2d, v0.2d, v16.2d
    \op v1.2d, v1.2d, v16.2d
    \op v2.2d, v2.2d, v16.2d
    \op v3.2d, v3.2d, v16.2d
.endif
    NARROW8 \inverted
    subs x2, x2, #8
    b.ge 1b
2:  adds x2, x2, #8
    b.eq 4f
3:  ldr d0, [x1], #8
.if \swapped
    \op d0, d16, d0
.else
    \op d0, d0, d16
.endif
    ONE_BYTE \inverted
    subs x2, x2, #1
    b.ne 3b
4:  ret
.endm

    COMPARE_NUMBER gts, fcmgt, 0, 0
    COMPARE_NUMBER ges, fcmge, 0, 0
    COMPARE_NUMBER lts, fcmgt, 1, 0
    COMPARE_NUMBER les, fcmge, 1, 0
    COMPARE_NUMBER eqs, fcmeq, 0, 0
    COMPARE_NUMBER nes, fcmeq, 0, 1

// pk_add4(z, rows, n, row bytes): z[i] = (((z[i] + r0[i]) + r1[i]) + r2[i]) + r3[i] for the four
// rows that start at `rows`, in that order: what adding them one row at a time gives.
    .globl _pk_add4
    .p2align 4
_pk_add4:
    add x4, x1, x3
    add x5, x4, x3
    add x6, x5, x3
    subs x2, x2, #4
    b.lt 2f
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x1], #32
    ldp q4, q5, [x4], #32
    ldp q6, q7, [x5], #32
    ldp q16, q17, [x6], #32
    fadd v0.2d, v0.2d, v2.2d
    fadd v1.2d, v1.2d, v3.2d
    fadd v0.2d, v0.2d, v4.2d
    fadd v1.2d, v1.2d, v5.2d
    fadd v0.2d, v0.2d, v6.2d
    fadd v1.2d, v1.2d, v7.2d
    fadd v0.2d, v0.2d, v16.2d
    fadd v1.2d, v1.2d, v17.2d
    stp q0, q1, [x0], #32
    subs x2, x2, #4
    b.ge 1b
2:  adds x2, x2, #4
    b.eq 4f
3:  ldr d0, [x0]
    ldr d2, [x1], #8
    ldr d4, [x4], #8
    ldr d6, [x5], #8
    ldr d16, [x6], #8
    fadd d0, d0, d2
    fadd d0, d0, d4
    fadd d0, d0, d6
    fadd d0, d0, d16
    str d0, [x0], #8
    subs x2, x2, #1
    b.ne 3b
4:  ret

// pk_runs(a, n) -> bit 0: no number is less than the one before it; bit 1: none is more.
// For n of 2 or more. A NaN anywhere clears both.
    .globl _pk_runs
    .p2align 4
_pk_runs:
    movi v30.16b, #0xff
    movi v31.16b, #0xff
    mov x10, #-1
    mov x11, #-1
    sub x1, x1, #1                  // pairs of neighbours
    subs x1, x1, #2
    b.lt 2f
1:  ldr q0, [x0]
    ldur q1, [x0, #8]
    add x0, x0, #16
    fcmge v2.2d, v1.2d, v0.2d
    fcmge v3.2d, v0.2d, v1.2d
    and v30.16b, v30.16b, v2.16b
    and v31.16b, v31.16b, v3.16b
    subs x1, x1, #2
    b.ge 1b
2:  adds x1, x1, #2
    b.eq 3f
    ldr d0, [x0]
    ldr d1, [x0, #8]
    fcmge d2, d1, d0
    fcmge d3, d0, d1
    fmov x10, d2
    fmov x11, d3
3:  fmov x4, d30
    mov x5, v30.d[1]
    and x4, x4, x5
    and x4, x4, x10
    fmov x6, d31
    mov x7, v31.d[1]
    and x6, x6, x7
    and x6, x6, x11
    cmn x4, #1
    cset x0, eq
    cmn x6, #1
    cset x1, eq
    orr x0, x0, x1, lsl #1
    ret

// pk_reverse(a, n): the numbers at a, last first
    .globl _pk_reverse
    .p2align 4
_pk_reverse:
    add x2, x0, x1, lsl #3
    sub x2, x2, #8
1:  cmp x0, x2
    b.hs 2f
    ldr x3, [x0]
    ldr x4, [x2]
    str x4, [x0], #8
    str x3, [x2], #-8
    b 1b
2:  ret

// pk_insert(p, n): the n whole numbers at p in order, by insertion
    .globl _pk_insert
    .p2align 4
_pk_insert:
    cmp x1, #2
    b.lo 9f
    mov x2, #1
1:  ldr x3, [x0, x2, lsl #3]
    mov x4, x2
2:  sub x5, x4, #1
    ldr x6, [x0, x5, lsl #3]
    cmp x6, x3
    b.le 3f
    str x6, [x0, x4, lsl #3]
    mov x4, x5
    cbnz x4, 2b
3:  str x3, [x0, x4, lsl #3]
    add x2, x2, #1
    cmp x2, x1
    b.lo 1b
9:  ret

// pk_merge(dst, a, na, b, nb): two runs of whole numbers, each in order, into one. Which run
// gives the next number is a conditional select, not a branch: nothing to mispredict.
    .globl _pk_merge
    .p2align 4
_pk_merge:
    add x2, x1, x2, lsl #3
    add x4, x3, x4, lsl #3
1:  cmp x1, x2
    b.hs 3f
    cmp x3, x4
    b.hs 4f
    ldr x5, [x1]
    ldr x6, [x3]
    cmp x6, x5
    csel x7, x6, x5, lt
    cset x9, lt
    str x7, [x0], #8
    add x3, x3, x9, lsl #3
    eor x9, x9, #1
    add x1, x1, x9, lsl #3
    b 1b
3:  cmp x3, x4
    b.hs 9f
    ldr x5, [x3], #8
    str x5, [x0], #8
    b 3b
4:  cmp x1, x2
    b.hs 9f
    ldr x5, [x1], #8
    str x5, [x0], #8
    b 4b
9:  ret

// Sorting by digits. pk_keys turns each float at p into a whole number that orders, unsigned,
// as the floats do (NaN, of either sign, last), and counts how often each value of each of
// its eight bytes comes up: counts is eight tables of 256. pk_scatter puts the keys of src in
// dst by one byte, in the order they came: table[v] is where the next key with byte v goes.
// pk_unkeys turns the keys back into floats.
.macro DIGIT lsb, base
    ubfx x6, x5, #\lsb, #8
    ldr x7, [\base, x6, lsl #3]
    add x7, x7, #1
    str x7, [\base, x6, lsl #3]
.endm

    .globl _pk_keys
    .p2align 4
_pk_keys:
    cbz x1, 2f
    mov x9, #0x000fffffffffffff
    add x10, x2, #2048
    add x11, x10, #2048
    add x12, x11, #2048
    add x13, x12, #2048
    add x14, x13, #2048
    add x15, x14, #2048
    add x16, x15, #2048
1:  ldr x5, [x0]
    asr x6, x5, #63
    orr x6, x6, #0x8000000000000000
    eor x5, x5, x6                  // below zero: every bit turned; else the top bit set
    cmp x5, x9
    csinv x5, x5, xzr, hs           // a NaN below zero would come first: it goes last
    str x5, [x0], #8
    DIGIT 0, x2
    DIGIT 8, x10
    DIGIT 16, x11
    DIGIT 24, x12
    DIGIT 32, x13
    DIGIT 40, x14
    DIGIT 48, x15
    DIGIT 56, x16
    subs x1, x1, #1
    b.ne 1b
2:  ret

// pk_scatter(dst, src, n, table, shift)
    .globl _pk_scatter
    .p2align 4
_pk_scatter:
    cbz x2, 2f
1:  ldr x5, [x1], #8
    lsr x6, x5, x4
    and x6, x6, #255
    ldr x7, [x3, x6, lsl #3]
    add x8, x7, #1
    str x8, [x3, x6, lsl #3]
    str x5, [x0, x7, lsl #3]
    subs x2, x2, #1
    b.ne 1b
2:  ret

// pk_unkeys(p, n)
    .globl _pk_unkeys
    .p2align 4
_pk_unkeys:
    cbz x1, 2f
1:  ldr x5, [x0]
    asr x6, x5, #63
    mvn x6, x6
    orr x6, x6, #0x8000000000000000
    eor x5, x5, x6
    str x5, [x0], #8
    subs x1, x1, #1
    b.ne 1b
2:  ret

// ---- several cores -------------------------------------------------------------------
// A big array is worked on by several cores at once, in pieces of CHUNK numbers. Whoever is
// free takes the next piece: the thread that asked, and helper threads that are awake. A
// helper that has had nothing to do for a moment sleeps; one sleeper is woken for each job
// and wakes the next, and nobody waits for them: if they come late the pieces are gone.
// No piece depends on another, so the answer is the one a single core gives, bit for bit.
//
// _pk_pool:  +0 the job's number   +8 the next piece (job number << 32 | piece)   +16 pieces done
//            +24 pieces   +32 the loop   +40 its kind   +48 +56 +64 its pointers   +72 numbers
//            +80 its float   +88 helpers   +96 (unused)   +104 started
//            +128 a helper's own line each: +0 asleep   +8 what wakes it
CHUNK_SHIFT = 13
CHUNK = 8192
PAR_MIN = 32768
SPINS = 20000

    .section __DATA,__data
    .globl _pk_pool
    .p2align 6
_pk_pool:
    .space 128 + 64 * 8

    .section __TEXT,__text,regular,pure_instructions

// Before a word of a new job is written the old one is closed: its pieces are all taken, under
// the new job's number. A helper that comes late to the old job may read the new one's fields;
// it then finds the old one closed and takes nothing.
.macro CLOSE_JOB
    ldr x10, [x19]
    add x10, x10, #1
    lsl x10, x10, #32
    orr x10, x10, #0xffffffff
    add x11, x19, #8
    stlr x10, [x11]
    dmb ish
.endm

// pk_par(loop, kind, p0, p1, p2, n; d0): the loop over n numbers.
//   kind 3: loop(p0, p1, p2, n), all three pointers move with the piece
//   kind 2: loop(p0, p1, n, p2; d0), p0 and p1 move, p2 is handed on as it is
//   kinds 7 and 6: as 3 and 2, with p0 pointing to bytes, one for each number
    .globl _pk_par
    .p2align 4
_pk_par:
    adrp x9, _pk_pool@PAGE
    add x9, x9, _pk_pool@PAGEOFF
    cmp x5, #PAR_MIN
    b.lo 8f
    ldr x10, [x9, #88]
    cbz x10, 8f
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    mov x19, x9
    CLOSE_JOB
    stp x0, x1, [x19, #32]
    stp x2, x3, [x19, #48]
    stp x4, x5, [x19, #64]
    str d0, [x19, #80]
    mov x11, #CHUNK - 1
    add x11, x5, x11
    lsr x11, x11, #CHUNK_SHIFT
Lpar_start:
    str x11, [x19, #24]
    str xzr, [x19, #16]
    ldr x20, [x19]
    add x20, x20, #1
    lsl x12, x20, #32
    add x13, x19, #8
    stlr x12, [x13]                 // the pieces of this job, none taken
    stlr x20, [x19]                 // and the job is there to be seen
    mov x9, x19
    bl _pk_wake
    mov x0, x20
    bl _pk_join
    ldr x11, [x19, #24]
    add x9, x19, #16
1:  ldar x10, [x9]                  // until the pieces others took are done
    cmp x10, x11
    b.eq 2f
    yield
    b 1b
2:  ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
8:  mov x9, x0                      // small, or no helpers: the loop itself
    tbz x1, #0, 9f
    mov x0, x2
    mov x1, x3
    mov x2, x4
    mov x3, x5
    br x9
9:  mov x0, x2
    mov x1, x3
    mov x2, x5
    mov x3, x4
    br x9

// pk_share(loop, what, how many in all, how many to a piece): loop(what, first, count) for every
// piece, on all the cores that are there. A piece is any number of rows or numbers.
    .globl _pk_share
    .p2align 4
_pk_share:
    adrp x9, _pk_pool@PAGE
    add x9, x9, _pk_pool@PAGEOFF
    ldr x10, [x9, #88]
    cbz x10, 8f
    cmp x2, x3
    b.ls 8f
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    mov x19, x9
    CLOSE_JOB
    mov x10, #8                     // the kind: one argument, and the piece as first and count
    stp x0, x10, [x19, #32]
    str x1, [x19, #48]
    str x2, [x19, #72]
    str x3, [x19, #112]
    sub x11, x3, #1
    add x11, x11, x2
    udiv x11, x11, x3
    b Lpar_start
8:  mov x9, x0
    mov x0, x1
    mov x1, #0
    br x9

// pk_wake (the pool in x9): wakes one helper that sleeps, if one does
    .p2align 4
_pk_wake:
    ldr x10, [x9, #88]
    add x11, x9, #128
1:  cbz x10, 9f
    ldar x12, [x11]
    cmp x12, #1
    b.eq 2f
    add x11, x11, #64
    sub x10, x10, #1
    b 1b
2:  ldr x0, [x11, #8]
    b _dispatch_semaphore_signal
9:  ret

// pk_join(job): takes pieces of this job until none is left or the job is another one
    .p2align 4
_pk_join:
    stp x29, x30, [sp, #-112]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    str d8, [sp, #96]
    adrp x19, _pk_pool@PAGE
    add x19, x19, _pk_pool@PAGEOFF
    mov x20, x0
    ldr x21, [x19, #24]
    ldp x22, x23, [x19, #32]
    ldp x24, x25, [x19, #48]
    ldp x26, x27, [x19, #64]
    ldr d8, [x19, #80]
    dmb ishld                       // the fields first, then whose they are
1:  add x9, x19, #8
    ldar x10, [x9]
2:  lsr x11, x10, #32
    cmp x11, x20
    b.ne 9f                         // the job is another one by now
    and x12, x10, #0xffffffff
    cmp x12, x21
    b.hs 9f                         // every piece is taken
    add x13, x10, #1
    mov x14, x10
    casal x14, x13, [x9]            // take piece x12, if nobody did meanwhile
    cmp x14, x10
    b.eq 3f
    mov x10, x14
    b 2b
3:  tbnz x23, #3, 6f
    lsl x13, x12, #CHUNK_SHIFT      // the piece's first number
    sub x14, x27, x13
    mov x15, #CHUNK
    cmp x14, x15
    csel x14, x14, x15, lo          // how many numbers it has
    lsl x16, x13, #3
    tst x23, #4                     // kinds 6 and 7: the first pointer is to bytes, one for each number
    csel x17, x13, x16, ne
    add x0, x24, x17
    add x1, x25, x16
    fmov d0, d8
    tbz x23, #0, 4f
    add x2, x26, x16
    mov x3, x14
    b 5f
4:  mov x2, x14
    mov x3, x26
5:  blr x22
    b 7f
6:  ldr x15, [x19, #112]            // a piece of pk_share
    mul x1, x12, x15
    sub x2, x27, x1
    cmp x2, x15
    csel x2, x2, x15, lo
    mov x0, x24
    blr x22
7:  mrs x10, fpsr                   // what the processor noted, for whoever asked for the loop
    ands x10, x10, #0xf
    b.eq 8f
    adrp x9, _pk_fp_shared@PAGE
    add x9, x9, _pk_fp_shared@PAGEOFF
    ldsetal x10, x10, [x9]
    msr fpsr, xzr
8:  add x9, x19, #16
    mov x10, #1
    ldaddal x10, x10, [x9]
    b 1b
9:  ldr d8, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #112
    ret

// pk_worker(its line in the pool): a helper thread, for as long as the program runs
    .globl _pk_worker
    .p2align 4
_pk_worker:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x19, x0
    adrp x21, _pk_pool@PAGE
    add x21, x21, _pk_pool@PAGEOFF
    mov x20, #0                     // the job it last saw
    mov w0, #0x19                   // among the threads the user waits for: the fast cores
    mov w1, #0
    bl _pthread_set_qos_class_self_np
1:  mov x22, #SPINS
2:  ldar x9, [x21]
    cmp x9, x20
    b.ne 5f
    yield
    subs x22, x22, #1
    b.ne 2b
    mov x9, #1                      // nothing for a while: asleep, unless a job came just now
    swpal x9, x10, [x19]
    ldar x9, [x21]
    cmp x9, x20
    b.ne 4f
    ldr x0, [x19, #8]
    mov x1, #-1
    bl _dispatch_semaphore_wait
4:  stlr xzr, [x19]
    b 1b
5:  mov x20, x9
    mov x9, x21
    bl _pk_wake
    mov x0, x20
    bl _pk_join
    b 1b

// pk_forked(): in a child process the helper threads are not there
    .globl _pk_forked
    .p2align 4
_pk_forked:
    adrp x9, _pk_pool@PAGE
    add x9, x9, _pk_pool@PAGEOFF
    str xzr, [x9, #88]
    str xzr, [x9, #104]
    ret

// pk_vv(dst, src, n, f): Accelerate's f(dst, src, &n), which takes its count by address
    .globl _pk_vv
    .p2align 4
_pk_vv:
    cbz x2, 1f
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    str w2, [sp, #16]
    add x2, sp, #16
    blr x3
    ldp x29, x30, [sp], #32
1:  ret

