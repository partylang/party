// The fast loops of party.numpy: what the loops of _front.types.s do one number at a time, 64
// bytes to a turn. They take the same arguments and stand in the same tables; numbers that do not
// lie one after the other, and rows too short for one vector, go to the loop that was there before.
//
//     two operands:  (x0 to, x1 a, x2 b, x3 how many, x4 a's step, x5 b's step)
//     one operand:   (x0 to, x1 a, x2 how many, x3 a's step)
//     a cast:        (x0 to, x1 from, x2 how many, x3 to's step, x4 from's step)
//     a reduction:   (x0 -> the answer so far, x1 a, x2 how many, x3 a's step)
//
// The end of a row that is no whole number of vectors is done as one more vector that ends where
// the row ends, over numbers that are already done. Where the answer may be written over an
// operand, that last vector is read before anything is written.

    .text

// 98 is the way to the loop that was there before
.macro Q_ENTER name, T
    .globl _pk_q_\name\()_\T
    .p2align 4
    nop
    nop
    nop
98: b _pk_\name\()_\T
_pk_q_\name\()_\T:
.endm

// ---- what is done to vectors: v<d> = v<a> op v<b> ------------------------------------------------

.macro QO_add d, a, b, V
    add v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QO_sub d, a, b, V
    sub v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QO_mul d, a, b, V
    mul v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QO_and d, a, b, V
    and v\d\().16b, v\a\().16b, v\b\().16b
.endm
.macro QO_or d, a, b, V
    orr v\d\().16b, v\a\().16b, v\b\().16b
.endm
.macro QO_xor d, a, b, V
    eor v\d\().16b, v\a\().16b, v\b\().16b
.endm
.macro QO_maxs d, a, b, V
    smax v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QO_mins d, a, b, V
    smin v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QO_maxu d, a, b, V
    umax v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QO_minu d, a, b, V
    umin v\d\().\V, v\a\().\V, v\b\().\V
.endm
// 64-bit numbers have no smax: the greater is picked with a comparison
.macro QO_maxs8 d, a, b, V
    cmgt v29.2d, v\a\().2d, v\b\().2d
    bsl v29.16b, v\a\().16b, v\b\().16b
    mov v\d\().16b, v29.16b
.endm
.macro QO_mins8 d, a, b, V
    cmgt v29.2d, v\b\().2d, v\a\().2d
    bsl v29.16b, v\a\().16b, v\b\().16b
    mov v\d\().16b, v29.16b
.endm
.macro QO_maxu8 d, a, b, V
    cmhi v29.2d, v\a\().2d, v\b\().2d
    bsl v29.16b, v\a\().16b, v\b\().16b
    mov v\d\().16b, v29.16b
.endm
.macro QO_minu8 d, a, b, V
    cmhi v29.2d, v\b\().2d, v\a\().2d
    bsl v29.16b, v\a\().16b, v\b\().16b
    mov v\d\().16b, v29.16b
.endm
// true and false: 1 where either, or both, are not zero (v28 holds ones)
.macro QO_lor d, a, b, V
    orr v\d\().16b, v\a\().16b, v\b\().16b
    cmtst v\d\().16b, v\d\().16b, v\d\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
.macro QO_land d, a, b, V
    cmtst v29.16b, v\a\().16b, v\a\().16b
    cmtst v\d\().16b, v\b\().16b, v\b\().16b
    and v\d\().16b, v\d\().16b, v29.16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
// comparisons, as all ones or zeros
.macro QC_eq d, a, b, V
    cmeq v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QC_ne d, a, b, V
    cmeq v\d\().\V, v\a\().\V, v\b\().\V
    mvn v\d\().16b, v\d\().16b
.endm
.macro QC_lts d, a, b, V
    cmgt v\d\().\V, v\b\().\V, v\a\().\V
.endm
.macro QC_les d, a, b, V
    cmge v\d\().\V, v\b\().\V, v\a\().\V
.endm
.macro QC_gts d, a, b, V
    cmgt v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QC_ges d, a, b, V
    cmge v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QC_ltu d, a, b, V
    cmhi v\d\().\V, v\b\().\V, v\a\().\V
.endm
.macro QC_leu d, a, b, V
    cmhs v\d\().\V, v\b\().\V, v\a\().\V
.endm
.macro QC_gtu d, a, b, V
    cmhi v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QC_geu d, a, b, V
    cmhs v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QC_eqf d, a, b, V
    fcmeq v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QC_nef d, a, b, V
    fcmeq v\d\().\V, v\a\().\V, v\b\().\V
    mvn v\d\().16b, v\d\().16b
.endm
.macro QC_ltf d, a, b, V
    fcmgt v\d\().\V, v\b\().\V, v\a\().\V
.endm
.macro QC_lef d, a, b, V
    fcmge v\d\().\V, v\b\().\V, v\a\().\V
.endm
.macro QC_gtf d, a, b, V
    fcmgt v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QC_gef d, a, b, V
    fcmge v\d\().\V, v\a\().\V, v\b\().\V
.endm
// ... of bytes: 1 and 0 at once
.macro QB_eq d, a, b, V
    cmeq v\d\().16b, v\a\().16b, v\b\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
.macro QB_ne d, a, b, V
    cmeq v\d\().16b, v\a\().16b, v\b\().16b
    bic v\d\().16b, v28.16b, v\d\().16b
.endm
.macro QB_lts d, a, b, V
    cmgt v\d\().16b, v\b\().16b, v\a\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
.macro QB_les d, a, b, V
    cmge v\d\().16b, v\b\().16b, v\a\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
.macro QB_gts d, a, b, V
    cmgt v\d\().16b, v\a\().16b, v\b\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
.macro QB_ges d, a, b, V
    cmge v\d\().16b, v\a\().16b, v\b\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
.macro QB_ltu d, a, b, V
    cmhi v\d\().16b, v\b\().16b, v\a\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
.macro QB_leu d, a, b, V
    cmhs v\d\().16b, v\b\().16b, v\a\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
.macro QB_gtu d, a, b, V
    cmhi v\d\().16b, v\a\().16b, v\b\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm
.macro QB_geu d, a, b, V
    cmhs v\d\().16b, v\a\().16b, v\b\().16b
    and v\d\().16b, v\d\().16b, v28.16b
.endm

// ---- two operands, an answer as wide as they are -------------------------------------------------
// mode 0: both in order. 1: b is one number. 2: a is one number.

.macro Q_RUN2 mode, size, shift, V, op
.if \mode == 2
    ld1r {v26.\V}, [x1]
    mov v24.16b, v26.16b
.else
    add x9, x1, x3, lsl #\shift
    ldur q24, [x9, #-16]
.endif
.if \mode == 1
    ld1r {v27.\V}, [x2]
    mov v25.16b, v27.16b
.else
    add x9, x2, x3, lsl #\shift
    ldur q25, [x9, #-16]
.endif
    \op 24, 24, 25, \V              // the last vector
    add x10, x0, x3, lsl #\shift
    subs x3, x3, #64 / \size
    b.lo 2f
1:
.if \mode == 0
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x2]
    ldp q6, q7, [x2, #32]
    add x1, x1, #64
    add x2, x2, #64
    \op 0, 0, 4, \V
    \op 1, 1, 5, \V
    \op 2, 2, 6, \V
    \op 3, 3, 7, \V
.elseif \mode == 1
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \op 0, 0, 27, \V
    \op 1, 1, 27, \V
    \op 2, 2, 27, \V
    \op 3, 3, 27, \V
.else
    ldp q0, q1, [x2]
    ldp q2, q3, [x2, #32]
    add x2, x2, #64
    \op 0, 26, 0, \V
    \op 1, 26, 1, \V
    \op 2, 26, 2, \V
    \op 3, 26, 3, \V
.endif
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x3, x3, #64 / \size
    b.hs 1b
2:  adds x3, x3, #48 / \size
    b.mi 4f
3:
.if \mode == 0
    ldr q0, [x1], #16
    ldr q4, [x2], #16
    \op 0, 0, 4, \V
.elseif \mode == 1
    ldr q0, [x1], #16
    \op 0, 0, 27, \V
.else
    ldr q0, [x2], #16
    \op 0, 26, 0, \V
.endif
    str q0, [x0], #16
    subs x3, x3, #16 / \size
    b.hs 3b
4:  stur q24, [x10, #-16]
    ret
.endm

.macro Q_TWO name, T, size, shift, V, op
    Q_ENTER \name, \T
    cmp x3, #16 / \size
    b.lo 98b
    movi v28.16b, #1
    cmp x4, #\size
    b.ne 60f
    cmp x5, #\size
    b.ne 50f
    Q_RUN2 0, \size, \shift, \V, \op
50: cbnz x5, 98b
    Q_RUN2 1, \size, \shift, \V, \op
60: cbnz x4, 98b
    cmp x5, #\size
    b.ne 98b
    Q_RUN2 2, \size, \shift, \V, \op
.endm

.macro Q_WHOLES T, size, shift, V, sign
    Q_TWO add, \T, \size, \shift, \V, QO_add
    Q_TWO sub, \T, \size, \shift, \V, QO_sub
    Q_TWO band, \T, \size, \shift, \V, QO_and
    Q_TWO bor, \T, \size, \shift, \V, QO_or
    Q_TWO bxor, \T, \size, \shift, \V, QO_xor
.if \size == 8
    Q_TWO max, \T, \size, \shift, \V, QO_max\sign\()8
    Q_TWO min, \T, \size, \shift, \V, QO_min\sign\()8
.else
    Q_TWO mul, \T, \size, \shift, \V, QO_mul
    Q_TWO max, \T, \size, \shift, \V, QO_max\sign
    Q_TWO min, \T, \size, \shift, \V, QO_min\sign
.endif
.endm
    Q_WHOLES i1, 1, 0, 16b, s
    Q_WHOLES u1, 1, 0, 16b, u
    Q_WHOLES i2, 2, 1, 8h, s
    Q_WHOLES u2, 2, 1, 8h, u
    Q_WHOLES i4, 4, 2, 4s, s
    Q_WHOLES u4, 4, 2, 4s, u
    Q_WHOLES i8, 8, 3, 2d, s
    Q_WHOLES u8, 8, 3, 2d, u
    Q_TWO band, b1, 1, 0, 16b, QO_and
    Q_TWO bor, b1, 1, 0, 16b, QO_or
    Q_TWO bxor, b1, 1, 0, 16b, QO_xor
    Q_TWO lor, b1, 1, 0, 16b, QO_lor
    Q_TWO land, b1, 1, 0, 16b, QO_land

// 64-bit products: vectors have none, so eight at a time in the plain registers
.macro Q_MUL8 T
    Q_ENTER mul, \T
    subs x9, x3, #8
    b.lo 98b
    cmp x4, #8
    b.ne 5f
    cmp x5, #8
    b.ne 3f
1:  ldp x6, x7, [x1]
    ldp x10, x11, [x2]
    ldp x12, x13, [x1, #16]
    ldp x14, x15, [x2, #16]
    mul x6, x6, x10
    mul x7, x7, x11
    mul x12, x12, x14
    mul x13, x13, x15
    stp x6, x7, [x0]
    stp x12, x13, [x0, #16]
    ldp x6, x7, [x1, #32]
    ldp x10, x11, [x2, #32]
    ldp x12, x13, [x1, #48]
    ldp x14, x15, [x2, #48]
    mul x6, x6, x10
    mul x7, x7, x11
    mul x12, x12, x14
    mul x13, x13, x15
    stp x6, x7, [x0, #32]
    stp x12, x13, [x0, #48]
    add x0, x0, #64
    add x1, x1, #64
    add x2, x2, #64
    subs x9, x9, #8
    b.hs 1b
2:  add x3, x9, #8
    b 98b
3:  cbnz x5, 98b
    mov x17, x1
    ldr x16, [x2]                   // one number, and x17 the other row
    mov x8, #0
    b 6f
5:  cbnz x4, 98b
    cmp x5, #8
    b.ne 98b
    mov x17, x2
    ldr x16, [x1]
    mov x8, #1
6:  ldp x6, x7, [x17]
    ldp x10, x11, [x17, #16]
    ldp x12, x13, [x17, #32]
    ldp x14, x15, [x17, #48]
    add x17, x17, #64
    mul x6, x6, x16
    mul x7, x7, x16
    mul x10, x10, x16
    mul x11, x11, x16
    mul x12, x12, x16
    mul x13, x13, x16
    mul x14, x14, x16
    mul x15, x15, x16
    stp x6, x7, [x0]
    stp x10, x11, [x0, #16]
    stp x12, x13, [x0, #32]
    stp x14, x15, [x0, #48]
    add x0, x0, #64
    subs x9, x9, #8
    b.hs 6b
    cmp x8, #0
    csel x1, x17, x1, eq
    csel x2, x17, x2, ne
    b 2b
.endm
    Q_MUL8 i8
    Q_MUL8 u8

// shifts by one number from 0 to 127; any other goes the old way
.macro Q_SHIFT name, T, size, shift, V, op, down
    Q_ENTER \name, \T
    cmp x3, #16 / \size
    b.lo 98b
    cmp x4, #\size
    b.ne 98b
    cbnz x5, 98b
.if \size == 8
    ldr x9, [x2]
.elseif \size == 4
    ldr w9, [x2]
.elseif \size == 2
    ldrh w9, [x2]
.else
    ldrb w9, [x2]
.endif
    cmp x9, #127
    b.hi 98b
.if \down
    neg w9, w9
.endif
    dup v27.16b, w9
    add x9, x1, x3, lsl #\shift
    ldur q24, [x9, #-16]
    \op v24.\V, v24.\V, v27.\V
    add x10, x0, x3, lsl #\shift
    subs x3, x3, #64 / \size
    b.lo 2f
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \op v0.\V, v0.\V, v27.\V
    \op v1.\V, v1.\V, v27.\V
    \op v2.\V, v2.\V, v27.\V
    \op v3.\V, v3.\V, v27.\V
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x3, x3, #64 / \size
    b.hs 1b
2:  adds x3, x3, #48 / \size
    b.mi 4f
3:  ldr q0, [x1], #16
    \op v0.\V, v0.\V, v27.\V
    str q0, [x0], #16
    subs x3, x3, #16 / \size
    b.hs 3b
4:  stur q24, [x10, #-16]
    ret
.endm
.macro Q_SHIFTS T, size, shift, V, op
    Q_SHIFT shl, \T, \size, \shift, \V, \op, 0
    Q_SHIFT shr, \T, \size, \shift, \V, \op, 1
.endm
    Q_SHIFTS i1, 1, 0, 16b, sshl
    Q_SHIFTS u1, 1, 0, 16b, ushl
    Q_SHIFTS i2, 2, 1, 8h, sshl
    Q_SHIFTS u2, 2, 1, 8h, ushl
    Q_SHIFTS i4, 4, 2, 4s, sshl
    Q_SHIFTS u4, 4, 2, 4s, ushl
    Q_SHIFTS i8, 8, 3, 2d, sshl
    Q_SHIFTS u8, 8, 3, 2d, ushl

// ---- answers of true and false, a byte each ------------------------------------------------------
// Four vectors to a turn. The end of the row is a turn that begins earlier: the bytes written are
// never an operand here (for operands that are bytes themselves, the loops above are used).

.macro Q_NARROW size
.if \size == 8
    uzp1 v0.4s, v0.4s, v1.4s
    uzp1 v2.4s, v2.4s, v3.4s
    uzp1 v0.8h, v0.8h, v2.8h
    xtn v0.8b, v0.8h
    and v0.8b, v0.8b, v28.8b
    str d0, [x0], #8
.elseif \size == 4
    uzp1 v0.8h, v0.8h, v1.8h
    uzp1 v2.8h, v2.8h, v3.8h
    uzp1 v0.16b, v0.16b, v2.16b
    and v0.16b, v0.16b, v28.16b
    str q0, [x0], #16
.else
    uzp1 v0.16b, v0.16b, v1.16b
    uzp1 v1.16b, v2.16b, v3.16b
    and v0.16b, v0.16b, v28.16b
    and v1.16b, v1.16b, v28.16b
    stp q0, q1, [x0], #32
.endif
.endm

// what is left of x3 after the last whole turn: back by as many numbers as are missing for another
.macro Q_AGAIN size, shift, one:vararg
    adds x3, x3, #64 / \size
    b.eq 9f
    mov x9, #64 / \size
    sub x9, x9, x3
    sub x0, x0, x9
    .irp p, \one
    sub \p, \p, x9, lsl #\shift
    .endr
    mov x3, #0
    b 1b
9:  ret
.endm

.macro Q_CMPRUN mode, size, shift, V, op
.if \mode == 1
    ld1r {v27.\V}, [x2]
.elseif \mode == 2
    ld1r {v26.\V}, [x1]
.endif
1:
.if \mode == 0
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x2]
    ldp q6, q7, [x2, #32]
    add x1, x1, #64
    add x2, x2, #64
    \op 0, 0, 4, \V
    \op 1, 1, 5, \V
    \op 2, 2, 6, \V
    \op 3, 3, 7, \V
.elseif \mode == 1
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \op 0, 0, 27, \V
    \op 1, 1, 27, \V
    \op 2, 2, 27, \V
    \op 3, 3, 27, \V
.else
    ldp q0, q1, [x2]
    ldp q2, q3, [x2, #32]
    add x2, x2, #64
    \op 0, 26, 0, \V
    \op 1, 26, 1, \V
    \op 2, 26, 2, \V
    \op 3, 26, 3, \V
.endif
    Q_NARROW \size
    subs x3, x3, #64 / \size
    b.hs 1b
.if \mode == 0
    Q_AGAIN \size, \shift, x1, x2
.elseif \mode == 1
    Q_AGAIN \size, \shift, x1
.else
    Q_AGAIN \size, \shift, x2
.endif
.endm

.macro Q_CMP name, T, size, shift, V, op
    Q_ENTER \name, \T
    subs x9, x3, #64 / \size
    b.lo 98b
    movi v28.16b, #1
    cmp x4, #\size
    b.ne 60f
    cmp x5, #\size
    b.ne 50f
    mov x3, x9
    Q_CMPRUN 0, \size, \shift, \V, \op
50: cbnz x5, 98b
    mov x3, x9
    Q_CMPRUN 1, \size, \shift, \V, \op
60: cbnz x4, 98b
    cmp x5, #\size
    b.ne 98b
    mov x3, x9
    Q_CMPRUN 2, \size, \shift, \V, \op
.endm

.macro Q_CMPS T, size, shift, V, sign
    Q_CMP eq, \T, \size, \shift, \V, QC_eq
    Q_CMP ne, \T, \size, \shift, \V, QC_ne
    Q_CMP lt, \T, \size, \shift, \V, QC_lt\sign
    Q_CMP le, \T, \size, \shift, \V, QC_le\sign
    Q_CMP gt, \T, \size, \shift, \V, QC_gt\sign
    Q_CMP ge, \T, \size, \shift, \V, QC_ge\sign
.endm
.macro Q_CMPB T, sign
    Q_TWO eq, \T, 1, 0, 16b, QB_eq
    Q_TWO ne, \T, 1, 0, 16b, QB_ne
    Q_TWO lt, \T, 1, 0, 16b, QB_lt\sign
    Q_TWO le, \T, 1, 0, 16b, QB_le\sign
    Q_TWO gt, \T, 1, 0, 16b, QB_gt\sign
    Q_TWO ge, \T, 1, 0, 16b, QB_ge\sign
.endm
    Q_CMPS i2, 2, 1, 8h, s
    Q_CMPS u2, 2, 1, 8h, u
    Q_CMPS i4, 4, 2, 4s, s
    Q_CMPS u4, 4, 2, 4s, u
    Q_CMPS i8, 8, 3, 2d, s
    Q_CMPS u8, 8, 3, 2d, u
    Q_CMPB b1, u
    Q_CMPB u1, u
    Q_CMPB i1, s
.macro Q_CMPF T, size, shift, V
    Q_CMP eq, \T, \size, \shift, \V, QC_eqf
    Q_CMP ne, \T, \size, \shift, \V, QC_nef
    Q_CMP lt, \T, \size, \shift, \V, QC_ltf
    Q_CMP le, \T, \size, \shift, \V, QC_lef
    Q_CMP gt, \T, \size, \shift, \V, QC_gtf
    Q_CMP ge, \T, \size, \shift, \V, QC_gef
.endm
    Q_CMPF f4, 4, 2, 4s
    Q_CMPF f8, 8, 3, 2d

// ---- one operand ---------------------------------------------------------------------------------

.macro QU_neg d, a, V
    neg v\d\().\V, v\a\().\V
.endm
.macro QU_abs d, a, V
    abs v\d\().\V, v\a\().\V
.endm
.macro QU_invert d, a, V
    mvn v\d\().16b, v\a\().16b
.endm
.macro QU_square d, a, V
    mul v\d\().\V, v\a\().\V, v\a\().\V
.endm
.macro QU_squaref d, a, V
    fmul v\d\().\V, v\a\().\V, v\a\().\V
.endm
.macro QU_recip d, a, V
    fdiv v\d\().\V, v28.\V, v\a\().\V
.endm
.macro QU_not1 d, a, V
    cmeq v\d\().16b, v\a\().16b, #0
    and v\d\().16b, v\d\().16b, v28.16b
.endm

.macro Q_ONE name, T, size, shift, V, op, ones
    Q_ENTER \name, \T
    cmp x2, #16 / \size
    b.lo 98b
    cmp x3, #\size
    b.ne 98b
    \ones
    add x9, x1, x2, lsl #\shift
    ldur q24, [x9, #-16]
    \op 24, 24, \V
    add x10, x0, x2, lsl #\shift
    subs x2, x2, #64 / \size
    b.lo 2f
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \op 0, 0, \V
    \op 1, 1, \V
    \op 2, 2, \V
    \op 3, 3, \V
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x2, x2, #64 / \size
    b.hs 1b
2:  adds x2, x2, #48 / \size
    b.mi 4f
3:  ldr q0, [x1], #16
    \op 0, 0, \V
    str q0, [x0], #16
    subs x2, x2, #16 / \size
    b.hs 3b
4:  stur q24, [x10, #-16]
    ret
.endm
.irp T, i1, i2, i4, i8
.macro Q_V_\T name, op
    .ifc \T, i1
    Q_ONE \name, \T, 1, 0, 16b, \op
    .endif
    .ifc \T, i2
    Q_ONE \name, \T, 2, 1, 8h, \op
    .endif
    .ifc \T, i4
    Q_ONE \name, \T, 4, 2, 4s, \op
    .endif
    .ifc \T, i8
    Q_ONE \name, \T, 8, 3, 2d, \op
    .endif
.endm
    Q_V_\T abs, QU_abs
.endr
.macro Q_UNARY T, size, shift, V
    Q_ONE neg, \T, \size, \shift, \V, QU_neg
    Q_ONE invert, \T, \size, \shift, \V, QU_invert
.if \size < 8
    Q_ONE square, \T, \size, \shift, \V, QU_square
.endif
.endm
    Q_UNARY i1, 1, 0, 16b
    Q_UNARY u1, 1, 0, 16b
    Q_UNARY i2, 2, 1, 8h
    Q_UNARY u2, 2, 1, 8h
    Q_UNARY i4, 4, 2, 4s
    Q_UNARY u4, 4, 2, 4s
    Q_UNARY i8, 8, 3, 2d
    Q_UNARY u8, 8, 3, 2d
    Q_ONE not, b1, 1, 0, 16b, QU_not1, "movi v28.16b, #1"
    Q_ONE square, f4, 4, 2, 4s, QU_squaref
    Q_ONE square, f8, 8, 3, 2d, QU_squaref
    Q_ONE recip, f4, 4, 2, 4s, QU_recip, "fmov v28.4s, #1.0"
    Q_ONE recip, f8, 8, 3, 2d, QU_recip, "fmov v28.2d, #1.0"

// a number as it is (+a, and floor of a whole number)
.macro Q_AS_IT_IS T, shift
    Q_ENTER copy, \T
    cmp x3, #(1 << \shift)
    b.ne 98b
    lsl x2, x2, #\shift
    b _memmove
.endm
    Q_AS_IT_IS b1, 0
    Q_AS_IT_IS i1, 0
    Q_AS_IT_IS u1, 0
    Q_AS_IT_IS i2, 1
    Q_AS_IT_IS u2, 1
    Q_AS_IT_IS f2, 1
    Q_AS_IT_IS i4, 2
    Q_AS_IT_IS u4, 2
    Q_AS_IT_IS f4, 2
    Q_AS_IT_IS i8, 3
    Q_AS_IT_IS u8, 3
    Q_AS_IT_IS f8, 3
    Q_AS_IT_IS c8, 3
    Q_AS_IT_IS c16, 4
    .set _pk_q_abs_u1, _pk_q_copy_u1
    .set _pk_q_abs_u2, _pk_q_copy_u2
    .set _pk_q_abs_u4, _pk_q_copy_u4
    .set _pk_q_abs_u8, _pk_q_copy_u8

// ... with an answer of true and false. v27 holds infinity.
.macro QT_not d, a, V
    cmeq v\d\().\V, v\a\().\V, #0
.endm
.macro QT_notf d, a, V
    fcmeq v\d\().\V, v\a\().\V, #0.0
.endm
.macro QT_isnan d, a, V
    fcmeq v\d\().\V, v\a\().\V, v\a\().\V
    mvn v\d\().16b, v\d\().16b
.endm
.macro QT_isinf d, a, V
    fabs v\d\().\V, v\a\().\V
    fcmeq v\d\().\V, v\d\().\V, v27.\V
.endm
.macro QT_isfinite d, a, V
    fabs v\d\().\V, v\a\().\V
    fcmgt v\d\().\V, v27.\V, v\d\().\V
.endm
.macro Q_TEST name, T, size, shift, V, op
    Q_ENTER \name, \T
    cmp x2, #64 / \size
    b.lo 98b
    cmp x3, #\size
    b.ne 98b
    sub x3, x2, #64 / \size
    movi v28.16b, #1
.if \size == 8
    mov x9, #0x7ff0000000000000
    dup v27.2d, x9
.elseif \size == 4
    mov w9, #0x7f800000
    dup v27.4s, w9
.endif
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \op 0, 0, \V
    \op 1, 1, \V
    \op 2, 2, \V
    \op 3, 3, \V
    Q_NARROW \size
    subs x3, x3, #64 / \size
    b.hs 1b
    Q_AGAIN \size, \shift, x1
.endm
    Q_TEST not, i2, 2, 1, 8h, QT_not
    Q_TEST not, u2, 2, 1, 8h, QT_not
    Q_TEST not, i4, 4, 2, 4s, QT_not
    Q_TEST not, u4, 4, 2, 4s, QT_not
    Q_TEST not, i8, 8, 3, 2d, QT_not
    Q_TEST not, u8, 8, 3, 2d, QT_not
.irp name, not, isnan, isinf, isfinite
    .ifc \name, not
    Q_TEST not, f4, 4, 2, 4s, QT_notf
    Q_TEST not, f8, 8, 3, 2d, QT_notf
    .else
    Q_TEST \name, f4, 4, 2, 4s, QT_\name
    Q_TEST \name, f8, 8, 3, 2d, QT_\name
    .endif
.endr

// ---- one number from many ------------------------------------------------------------------------

// the largest and the smallest
.macro Q_MOST name, T, size, shift, V, op, r
    Q_ENTER r\name, \T
    cmp x2, #16 / \size
    b.lo 98b
    cmp x3, #\size
    b.ne 98b
    ld1r {v16.\V}, [x0]
    add x9, x1, x2, lsl #\shift
    ldur q4, [x9, #-16]             // the last vector; what is in both counts once anyway
    \op 16, 16, 4, \V
    mov v17.16b, v16.16b
    mov v18.16b, v16.16b
    mov v19.16b, v16.16b
    subs x2, x2, #128 / \size
    b.lo 2f
    mov v20.16b, v16.16b
    mov v21.16b, v16.16b
    mov v22.16b, v16.16b
    mov v23.16b, v16.16b
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x1, #64]
    ldp q6, q7, [x1, #96]
    add x1, x1, #128
    \op 16, 16, 0, \V
    \op 17, 17, 1, \V
    \op 18, 18, 2, \V
    \op 19, 19, 3, \V
    \op 20, 20, 4, \V
    \op 21, 21, 5, \V
    \op 22, 22, 6, \V
    \op 23, 23, 7, \V
    subs x2, x2, #128 / \size
    b.hs 1b
    \op 16, 16, 20, \V
    \op 17, 17, 21, \V
    \op 18, 18, 22, \V
    \op 19, 19, 23, \V
2:  adds x2, x2, #112 / \size
    b.mi 4f
3:  ldr q0, [x1], #16
    \op 16, 16, 0, \V
    subs x2, x2, #16 / \size
    b.hs 3b
4:  \op 16, 16, 17, \V
    \op 18, 18, 19, \V
    \op 16, 16, 18, \V
    ext v17.16b, v16.16b, v16.16b, #8
    \op 16, 16, 17, \V
.if \size < 8
    ext v17.16b, v16.16b, v16.16b, #4
    \op 16, 16, 17, \V
.endif
.if \size < 4
    ext v17.16b, v16.16b, v16.16b, #2
    \op 16, 16, 17, \V
.endif
.if \size < 2
    ext v17.16b, v16.16b, v16.16b, #1
    \op 16, 16, 17, \V
.endif
    str \r\()16, [x0]
    ret
.endm
.macro QO_fmax d, a, b, V
    fmax v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QO_fmin d, a, b, V
    fmin v\d\().\V, v\a\().\V, v\b\().\V
.endm
.irp name, max, min
    Q_MOST \name, i1, 1, 0, 16b, QO_\name\()s, b
    Q_MOST \name, u1, 1, 0, 16b, QO_\name\()u, b
    Q_MOST \name, i2, 2, 1, 8h, QO_\name\()s, h
    Q_MOST \name, u2, 2, 1, 8h, QO_\name\()u, h
    Q_MOST \name, i4, 4, 2, 4s, QO_\name\()s, s
    Q_MOST \name, u4, 4, 2, 4s, QO_\name\()u, s
    Q_MOST \name, i8, 8, 3, 2d, QO_\name\()s8, d
    Q_MOST \name, u8, 8, 3, 2d, QO_\name\()u8, d
    Q_MOST \name, f4, 4, 2, 4s, QO_f\name, s
    Q_MOST \name, f8, 8, 3, 2d, QO_f\name, d
.endr

// sums of whole numbers, which wrap around: any order gives the same
.macro Q_SUM8 T
    Q_ENTER rsum, \T
    cmp x2, #16
    b.lo 98b
    cmp x3, #8
    b.ne 98b
    ldr d16, [x0]
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    subs x2, x2, #8
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    add v16.2d, v16.2d, v0.2d
    add v17.2d, v17.2d, v1.2d
    add v18.2d, v18.2d, v2.2d
    add v19.2d, v19.2d, v3.2d
    subs x2, x2, #8
    b.hs 1b
    add v16.2d, v16.2d, v17.2d
    add v18.2d, v18.2d, v19.2d
    add v16.2d, v16.2d, v18.2d
    addp d16, v16.2d
    str d16, [x0]
    adds x2, x2, #8
    b.ne 98b                        // those left over
    ret
.endm
    Q_SUM8 i8
    Q_SUM8 u8

// pk_q_wide_<kind>(x0 -> a 64-bit whole number, x1 a, x2 how many, x3 a's step): small whole
// numbers added into a large one. And pk_q_widen_<kind>, of two operands: x0 and x1 are rows of
// 64-bit numbers, x2 the small ones that are added to them, number by number.
.macro Q_WIDE T, size, shift, load, x, s
    .globl _pk_q_wide_\T
    .p2align 4
_pk_q_wide_\T:
    ldr x9, [x0]
    cmp x3, #\size
    b.ne 6f
    movi v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
.if \size == 1
    movi v28.16b, #1
1:  subs x10, x2, #64               // four bytes at a time into 32 bits: not more than a million turns
    b.lo 5f
    lsr x10, x2, #6
    mov x11, #0x100000
    cmp x10, x11
    csel x10, x10, x11, lo
    sub x2, x2, x10, lsl #6
    movi v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0
2:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \s\()dot v20.4s, v0.16b, v28.16b
    \s\()dot v21.4s, v1.16b, v28.16b
    \s\()dot v22.4s, v2.16b, v28.16b
    \s\()dot v23.4s, v3.16b, v28.16b
    subs x10, x10, #1
    b.ne 2b
    \s\()adalp v16.2d, v20.4s
    \s\()adalp v17.2d, v21.4s
    \s\()adalp v18.2d, v22.4s
    \s\()adalp v19.2d, v23.4s
    b 1b
.else
    subs x2, x2, #64 / \size
    b.lo 4f
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
.if \size == 2
    \s\()addlp v0.4s, v0.8h
    \s\()addlp v1.4s, v1.8h
    \s\()addlp v2.4s, v2.8h
    \s\()addlp v3.4s, v3.8h
.endif
    \s\()adalp v16.2d, v0.4s
    \s\()adalp v17.2d, v1.4s
    \s\()adalp v18.2d, v2.4s
    \s\()adalp v19.2d, v3.4s
    subs x2, x2, #64 / \size
    b.hs 1b
4:  add x2, x2, #64 / \size
.endif
5:  add v16.2d, v16.2d, v17.2d
    add v18.2d, v18.2d, v19.2d
    add v16.2d, v16.2d, v18.2d
    addp d16, v16.2d
    fmov x10, d16
    add x9, x9, x10
6:  cbz x2, 8f
7:  \load \x\()10, [x1]
    add x1, x1, x3
    add x9, x9, x10
    subs x2, x2, #1
    b.ne 7b
8:  str x9, [x0]
    ret

    .globl _pk_q_widen_\T
    .p2align 4
_pk_q_widen_\T:
    cmp x5, #\size
    b.ne 4f
    cmp x4, #8
    b.ne 4f
    subs x3, x3, #8
    b.lo 3f
1:
.if \size == 4
    ldp q4, q6, [x2], #32
.elseif \size == 2
    ldr q4, [x2], #16
    \s\()shll2 v6.4s, v4.8h, #0
    \s\()shll v4.4s, v4.4h, #0
.else
    ldr d4, [x2], #8
    \s\()shll v4.8h, v4.8b, #0
    \s\()shll2 v6.4s, v4.8h, #0
    \s\()shll v4.4s, v4.4h, #0
.endif
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \s\()addw2 v1.2d, v1.2d, v4.4s
    \s\()addw v0.2d, v0.2d, v4.2s
    \s\()addw2 v3.2d, v3.2d, v6.4s
    \s\()addw v2.2d, v2.2d, v6.2s
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x3, x3, #8
    b.hs 1b
3:  add x3, x3, #8
4:  cbz x3, 9f
5:  ldr x9, [x1]
    \load \x\()10, [x2]
    add x1, x1, x4
    add x2, x2, x5
    add x9, x9, x10
    str x9, [x0], #8
    subs x3, x3, #1
    b.ne 5b
9:  ret
.endm
    Q_WIDE b1, 1, 0, ldrb, w, u
    Q_WIDE i1, 1, 0, ldrsb, x, s
    Q_WIDE u1, 1, 0, ldrb, w, u
    Q_WIDE i2, 2, 1, ldrsh, x, s
    Q_WIDE u2, 2, 1, ldrh, w, u
    Q_WIDE i4, 4, 2, ldrsw, x, s
    Q_WIDE u4, 4, 2, ldr, w, u

// products of 64-bit whole numbers: six at a time
.macro Q_PROD8 T
    Q_ENTER rprod, \T
    subs x2, x2, #12
    b.lo 7f
    cmp x3, #8
    b.ne 7f
    ldr x9, [x0]
    mov x10, #1
    mov x11, #1
    mov x12, #1
    mov x13, #1
    mov x14, #1
    add x2, x2, #6
1:  ldp x4, x5, [x1]
    ldp x6, x7, [x1, #16]
    ldp x8, x15, [x1, #32]
    add x1, x1, #48
    mul x9, x9, x4
    mul x10, x10, x5
    mul x11, x11, x6
    mul x12, x12, x7
    mul x13, x13, x8
    mul x14, x14, x15
    subs x2, x2, #6
    b.hs 1b
    mul x9, x9, x10
    mul x11, x11, x12
    mul x13, x13, x14
    mul x9, x9, x11
    mul x9, x9, x13
    str x9, [x0]
    adds x2, x2, #6
    b.ne 98b
    ret
7:  add x2, x2, #12
    b 98b
.endm
    Q_PROD8 i8
    Q_PROD8 u8

// products of floats: one after the other, as they must be, but four to a turn
.macro Q_PROD_F T, R, size
    Q_ENTER rprod, \T
    cmp x3, #\size
    b.ne 98b
    ldr \R\()0, [x0]
    subs x2, x2, #4
    b.lo 2f
1:  ldp \R\()1, \R\()2, [x1]
    ldp \R\()3, \R\()4, [x1, #2 * \size]
    add x1, x1, #4 * \size
    fmul \R\()0, \R\()0, \R\()1
    fmul \R\()0, \R\()0, \R\()2
    fmul \R\()0, \R\()0, \R\()3
    fmul \R\()0, \R\()0, \R\()4
    subs x2, x2, #4
    b.hs 1b
2:  str \R\()0, [x0]
    adds x2, x2, #4
    b.ne 98b
    ret
.endm
    Q_PROD_F f4, s, 4
    Q_PROD_F f8, d, 8

// any and all, of true and false: over as soon as the answer is known
    Q_ENTER rany, b1
    cmp x3, #1
    b.ne 98b
    subs x2, x2, #64
    b.lo 2f
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    orr v0.16b, v0.16b, v1.16b
    orr v2.16b, v2.16b, v3.16b
    orr v0.16b, v0.16b, v2.16b
    umaxp v0.4s, v0.4s, v0.4s
    fmov x9, d0
    cbnz x9, 3f
    subs x2, x2, #64
    b.hs 1b
2:  adds x2, x2, #48
    b.mi 5f
4:  ldr q0, [x1], #16
    umaxp v0.4s, v0.4s, v0.4s
    fmov x9, d0
    cbnz x9, 3f
    subs x2, x2, #16
    b.hs 4b
5:  adds x2, x2, #16
    b.ne 98b
    ret
3:  mov w9, #1
    strb w9, [x0]
    ret

    Q_ENTER rall, b1
    cmp x3, #1
    b.ne 98b
    subs x2, x2, #64
    b.lo 2f
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    umin v0.16b, v0.16b, v1.16b
    umin v2.16b, v2.16b, v3.16b
    umin v0.16b, v0.16b, v2.16b
    cmeq v0.16b, v0.16b, #0
    umaxp v0.4s, v0.4s, v0.4s
    fmov x9, d0
    cbnz x9, 3f
    subs x2, x2, #64
    b.hs 1b
2:  adds x2, x2, #48
    b.mi 5f
4:  ldr q0, [x1], #16
    cmeq v0.16b, v0.16b, #0
    umaxp v0.4s, v0.4s, v0.4s
    fmov x9, d0
    cbnz x9, 3f
    subs x2, x2, #16
    b.hs 4b
5:  adds x2, x2, #16
    b.ne 98b
    ret
3:  strb wzr, [x0]
    ret

// pk_q_arg_rows(x0 loop, x1 to, x2 a, x3 numbers in a row, x4 from number to number, x5 rows, x6 from
// row to row): one of the loops below, for every row
    .globl _pk_q_arg_rows
    .p2align 4
_pk_q_arg_rows:
    cbz x5, 9f
    stp x29, x30, [sp, #-80]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    str x25, [sp, #64]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
    mov x25, x6
1:  mov x0, x21
    mov x1, x22
    mov x2, x23
    blr x19
    str x0, [x20], #8
    add x21, x21, x25
    subs x24, x24, #1
    b.ne 1b
    ldr x25, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #80
9:  ret

// The sum of floats in NumPy's order (see pk_psum in _front.s, which this is for float32: two
// blocks of up to 128 numbers side by side).
    .p2align 4
Lq_psum_f4:                             // x0 a, x1 how many (8 or more) -> s0
    cmp x1, #128
    b.hi 3f
    ldp q0, q1, [x0]
    and x9, x1, #-8
    add x10, x0, #32
    add x11, x0, x9, lsl #2
    add x12, x0, x1, lsl #2
    b 2f
1:  ldp q16, q17, [x10], #32
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
2:  cmp x10, x11
    b.lo 1b
    faddp v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
21: cmp x10, x12
    b.hs 22f
    ldr s1, [x10], #4
    fadd s0, s0, s1
    b 21b
22: ret
3:  lsr x9, x1, #1
    and x9, x9, #-8                 // the first half, in whole eights
    sub x3, x1, x9                  // the second
    add x2, x0, x9, lsl #2
    cmp x3, #128
    b.hi 8f
    ldp q0, q1, [x0]
    ldp q4, q5, [x2]
    add x10, x0, #32
    add x11, x2, #32
    and x12, x3, #-8
    add x12, x2, x12, lsl #2        // where the second's whole eights end
    add x13, x2, x3, lsl #2         // where the second ends
    b 5f
4:  ldp q16, q17, [x10], #32
    ldp q18, q19, [x11], #32
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
    fadd v4.4s, v4.4s, v18.4s
    fadd v5.4s, v5.4s, v19.4s
5:  cmp x10, x2
    b.lo 4b
    b 7f
6:  ldp q18, q19, [x11], #32
    fadd v4.4s, v4.4s, v18.4s
    fadd v5.4s, v5.4s, v19.4s
7:  cmp x11, x12
    b.lo 6b
    faddp v0.4s, v0.4s, v1.4s
    faddp v4.4s, v4.4s, v5.4s
    faddp v0.4s, v0.4s, v4.4s
    faddp v0.4s, v0.4s, v0.4s       // the two sums, side by side
    mov s4, v0.s[1]
71: cmp x11, x13
    b.hs 72f
    ldr s1, [x11], #4
    fadd s4, s4, s1
    b 71b
72: fadd s0, s0, s4
    ret
8:  stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str d8, [sp, #32]
    mov x19, x2
    mov x20, x3
    mov x1, x9
    bl Lq_psum_f4
    fmov s8, s0
    mov x0, x19
    mov x1, x20
    bl Lq_psum_f4
    fadd s0, s8, s0
    ldr d8, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

.macro Q_PSUM T, R, size, sum
    Q_ENTER rsum, \T
    cmp x2, #8
    b.lo 98b
    cmp x3, #\size
    b.ne 98b
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    str x19, [sp, #16]
    mov x19, x0
    mov x0, x1
    mov x1, x2
    bl \sum
    ldr \R\()1, [x19]
    fadd \R\()0, \R\()1, \R\()0
    str \R\()0, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
.endm
    Q_PSUM f4, s, 4, Lq_psum_f4
    Q_PSUM f8, d, 8, _pk_psum

// Where the largest and the smallest are. 1024 bytes at a time: their largest is found, and only
// when it is larger than the best so far is it looked for among them. The first of equals; for
// floats the first that is not a number wins. Out of order: the loop there was before.
// pk_q_arg<max|min>_<kind>(x0 a, x1 how many, x2 step) -> its place
.macro Q_ARG name, T, size, shift, V, op, beats, float
    Q_ENTER arg\name, \T
    cmp x1, #16 / \size
    b.lo 98b
    cmp x2, #\size
    b.ne 98b
    mov x3, x0                      // where this piece starts
    mov x4, x1                      // how many are left
    mov x5, x0                      // where the piece with the best starts
    ld1r {v16.\V}, [x0]             // the best so far, in every place
1:  mov x6, #1024 / \size           // the piece: at least one vector
    cmp x4, x6
    csel x6, x4, x6, lo
    add x7, x3, x6, lsl #\shift     // its end
    cmp x6, #16 / \size
    b.lo 7f
    ldur q17, [x7, #-16]
    mov x9, x3
    subs x10, x6, #64 / \size
    b.lo 3f
    mov v18.16b, v17.16b
    mov v19.16b, v17.16b
    mov v20.16b, v17.16b
2:  ldp q0, q1, [x9]
    ldp q2, q3, [x9, #32]
    add x9, x9, #64
    \op 17, 17, 0, \V
    \op 18, 18, 1, \V
    \op 19, 19, 2, \V
    \op 20, 20, 3, \V
    subs x10, x10, #64 / \size
    b.hs 2b
    \op 17, 17, 18, \V
    \op 19, 19, 20, \V
    \op 17, 17, 19, \V
3:  adds x10, x10, #48 / \size       // a vector at a time
    b.mi 4f
31: ldr q0, [x9], #16
    \op 17, 17, 0, \V
    subs x10, x10, #16 / \size
    b.hs 31b
4:  ext v18.16b, v17.16b, v17.16b, #8
    \op 17, 17, 18, \V
.if \size < 8
    ext v18.16b, v17.16b, v17.16b, #4
    \op 17, 17, 18, \V
.endif
.if \size < 4
    ext v18.16b, v17.16b, v17.16b, #2
    \op 17, 17, 18, \V
.endif
.if \size < 2
    ext v18.16b, v17.16b, v17.16b, #1
    \op 17, 17, 18, \V
.endif
.if \float
    fcmeq v0.\V, v17.\V, v17.\V
    fmov x9, d0
    cbz x9, 8f                      // not a number: it is in this piece, and nothing beats it
.endif
    \beats 0, 17, 16, \V
    fmov x9, d0
    cbz x9, 5f
    mov v16.16b, v17.16b
    mov x5, x3
5:  mov x3, x7
    subs x4, x4, x6
    b.ne 1b
6:  mov x9, x5                      // where in its piece is the best?
61: ldp q0, q1, [x9]
    ldp q2, q3, [x9, #32]
    add x9, x9, #64
.if \float
    fcmeq v0.\V, v0.\V, v16.\V
    fcmeq v1.\V, v1.\V, v16.\V
    fcmeq v2.\V, v2.\V, v16.\V
    fcmeq v3.\V, v3.\V, v16.\V
.else
    cmeq v0.\V, v0.\V, v16.\V
    cmeq v1.\V, v1.\V, v16.\V
    cmeq v2.\V, v2.\V, v16.\V
    cmeq v3.\V, v3.\V, v16.\V
.endif
    orr v4.16b, v0.16b, v1.16b
    orr v5.16b, v2.16b, v3.16b
    orr v4.16b, v4.16b, v5.16b
    umaxp v4.4s, v4.4s, v4.4s
    fmov x10, d4
    cbz x10, 61b
    adrp x11, Lq_bits@PAGE
    ldr q5, [x11, Lq_bits@PAGEOFF]    // a bit for each of the 64 bytes
    and v0.16b, v0.16b, v5.16b
    and v1.16b, v1.16b, v5.16b
    and v2.16b, v2.16b, v5.16b
    and v3.16b, v3.16b, v5.16b
    addp v0.16b, v0.16b, v1.16b
    addp v2.16b, v2.16b, v3.16b
    addp v0.16b, v0.16b, v2.16b
    addp v0.16b, v0.16b, v0.16b
    fmov x10, d0
    rbit x10, x10
    clz x10, x10
    sub x9, x9, #64
    sub x9, x9, x0
    add x0, x9, x10
    lsr x0, x0, #\shift
    ret
7:  sub x3, x7, #16                 // under a vector left: the last vector of the row, part of it done
    mov x6, #16 / \size
    mov x4, x6
    ldr q17, [x3]
    b 4b
.if \float
8:  ldr q0, [x3], #16
    fcmeq v0.\V, v0.\V, v0.\V
    mvn v0.16b, v0.16b
    shrn v0.8b, v0.8h, #4
    fmov x10, d0
    cbz x10, 8b
    rbit x10, x10
    clz x10, x10
    sub x3, x3, #16
    sub x3, x3, x0
    add x0, x3, x10, lsr #2
    lsr x0, x0, #\shift
    ret
.endif
.endm
.macro Q_ARGS T, size, shift, V, sign, wide
    Q_ARG max, \T, \size, \shift, \V, QO_max\sign\wide, QC_gt\sign, 0
    Q_ARG min, \T, \size, \shift, \V, QO_min\sign\wide, QC_lt\sign, 0
.endm
    Q_ARGS i1, 1, 0, 16b, s
    Q_ARGS u1, 1, 0, 16b, u
    Q_ARGS b1, 1, 0, 16b, u
    Q_ARGS i2, 2, 1, 8h, s
    Q_ARGS u2, 2, 1, 8h, u
    Q_ARGS i4, 4, 2, 4s, s
    Q_ARGS u4, 4, 2, 4s, u
    Q_ARGS i8, 8, 3, 2d, s, 8
    Q_ARGS u8, 8, 3, 2d, u, 8
    Q_ARG max, f4, 4, 2, 4s, QO_fmax, QC_gtf, 1
    Q_ARG min, f4, 4, 2, 4s, QO_fmin, QC_ltf, 1
    Q_ARG max, f8, 8, 3, 2d, QO_fmax, QC_gtf, 1
    Q_ARG min, f8, 8, 3, 2d, QO_fmin, QC_ltf, 1

// ---- casts ---------------------------------------------------------------------------------------
// Eight numbers to a turn, through vectors of 32 bits (v0 and v2) or 64 (v0 to v3). What does not
// fill a turn at the end is done as a turn that ends where the row ends.

// what a kind is: 0 whole from 0, 1 whole, 2 a float; and its bytes
.set QK_b1, 0
.set QK_i1, 1
.set QK_u1, 0
.set QK_i2, 1
.set QK_u2, 0
.set QK_i4, 1
.set QK_u4, 0
.set QK_i8, 1
.set QK_u8, 0
.set QK_f4, 2
.set QK_f8, 2
.set QS_b1, 1
.set QS_i1, 1
.set QS_u1, 1
.set QS_i2, 2
.set QS_u2, 2
.set QS_i4, 4
.set QS_u4, 4
.set QS_i8, 8
.set QS_u8, 8
.set QS_f4, 4
.set QS_f8, 8

// eight numbers from x1, small whole ones as 32 bits
.macro Q_READ S
.if QS_\S == 8
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
.elseif QS_\S == 4
    ldp q0, q2, [x1], #32
.elseif QS_\S == 2
    ldr q0, [x1], #16
.if QK_\S == 1
    sshll2 v2.4s, v0.8h, #0
    sshll v0.4s, v0.4h, #0
.else
    ushll2 v2.4s, v0.8h, #0
    ushll v0.4s, v0.4h, #0
.endif
.else
    ldr d0, [x1], #8
.if QK_\S == 1
    sshll v0.8h, v0.8b, #0
    sshll2 v2.4s, v0.8h, #0
    sshll v0.4s, v0.4h, #0
.else
    ushll v0.8h, v0.8b, #0
    ushll2 v2.4s, v0.8h, #0
    ushll v0.4s, v0.4h, #0
.endif
.endif
.endm

// eight numbers to x0, from 32 bits each or, for the large kinds, 64
.macro Q_WRITE D
.if QS_\D == 8
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
.elseif QS_\D == 4
    stp q0, q2, [x0], #32
.elseif QS_\D == 2
    uzp1 v0.8h, v0.8h, v2.8h
    str q0, [x0], #16
.else
    uzp1 v0.8h, v0.8h, v2.8h
    xtn v0.8b, v0.8h
    str d0, [x0], #8
.endif
.endm

// 32 bits to 64, and back
.macro Q_WIDER s
    \s\()shll2 v1.2d, v0.4s, #0
    \s\()shll v0.2d, v0.2s, #0
    \s\()shll2 v3.2d, v2.4s, #0
    \s\()shll v2.2d, v2.2s, #0
.endm
.macro Q_HALVES
    uzp1 v0.4s, v0.4s, v1.4s
    uzp1 v2.4s, v2.4s, v3.4s
.endm
.macro Q_FOUR op:vararg
    \op v0.2d, v0.2d
    \op v1.2d, v1.2d
    \op v2.2d, v2.2d
    \op v3.2d, v3.2d
.endm
.macro Q_PAIR op:vararg
    \op v0.4s, v0.4s
    \op v2.4s, v2.4s
.endm
.macro Q_IS_TRUE T
.if QS_\T == 8
.if QK_\T == 2
    fcmeq v0.2d, v0.2d, #0.0
    fcmeq v1.2d, v1.2d, #0.0
    fcmeq v2.2d, v2.2d, #0.0
    fcmeq v3.2d, v3.2d, #0.0
.else
    cmeq v0.2d, v0.2d, #0
    cmeq v1.2d, v1.2d, #0
    cmeq v2.2d, v2.2d, #0
    cmeq v3.2d, v3.2d, #0
.endif
    Q_HALVES
.elseif QK_\T == 2
    fcmeq v0.4s, v0.4s, #0.0
    fcmeq v2.4s, v2.4s, #0.0
.else
    cmeq v0.4s, v0.4s, #0
    cmeq v2.4s, v2.4s, #0
.endif
    bic v0.16b, v28.16b, v0.16b
    bic v2.16b, v28.16b, v2.16b
.endm

.macro Q_CONVERT S, D
.ifc \D, b1
    Q_IS_TRUE \S
.elseif QK_\S == 2 && QK_\D == 2
.if QS_\S < QS_\D
    fcvtl2 v1.2d, v0.4s
    fcvtl v0.2d, v0.2s
    fcvtl2 v3.2d, v2.4s
    fcvtl v2.2d, v2.2s
.else
    fcvtn v0.2s, v0.2d
    fcvtn2 v0.4s, v1.2d
    fcvtn v2.2s, v2.2d
    fcvtn2 v2.4s, v3.2d
.endif
.elseif QK_\S == 2 && QS_\S == 8        // what does not fit stops at the largest number that does
.ifc \D, u8
    Q_FOUR fcvtzu
.elseif QS_\D == 8
    Q_FOUR fcvtzs
.else
.ifc \D, u4
    Q_FOUR fcvtzu
    uqxtn v0.2s, v0.2d
    uqxtn2 v0.4s, v1.2d
    uqxtn v2.2s, v2.2d
    uqxtn2 v2.4s, v3.2d
.else
    Q_FOUR fcvtzs
    sqxtn v0.2s, v0.2d
    sqxtn2 v0.4s, v1.2d
    sqxtn v2.2s, v2.2d
    sqxtn2 v2.4s, v3.2d
.endif
.endif
.elseif QK_\S == 2                      // from float32
.if QS_\D == 8
    fcvtl2 v1.2d, v0.4s
    fcvtl v0.2d, v0.2s
    fcvtl2 v3.2d, v2.4s
    fcvtl v2.2d, v2.2s
.ifc \D, u8
    Q_FOUR fcvtzu
.else
    Q_FOUR fcvtzs
.endif
.else
.ifc \D, u4
    Q_PAIR fcvtzu
.else
    Q_PAIR fcvtzs
.endif
.endif
.elseif QK_\D == 2                      // from a whole number
.if QS_\D == 4
.if QK_\S == 1
    Q_PAIR scvtf
.else
    Q_PAIR ucvtf
.endif
.else
.if QS_\S < 8
.if QK_\S == 1
    Q_WIDER s
.else
    Q_WIDER u
.endif
.endif
.ifc \S, u8
    Q_FOUR ucvtf
.else
    Q_FOUR scvtf
.endif
.endif
.elseif QS_\S == 8
.if QS_\D < 8
    Q_HALVES
.endif
.elseif QS_\D == 8
.if QK_\S == 1
    Q_WIDER s
.else
    Q_WIDER u
.endif
.endif
.endm

.macro Q_CAST_LOOP S, D, body:vararg
    Q_ENTER cast_\S, \D
    subs x9, x2, #8
    b.lo 98b
    cmp x3, #QS_\D
    b.ne 98b
    cmp x4, #QS_\S
    b.ne 98b
    movi v28.4s, #1
    mov x10, #QS_\S
    mov x11, #QS_\D
1:  \body
    subs x9, x9, #8
    b.hs 1b
    adds x9, x9, #8
    b.eq 9f
    sub x9, x9, #8                  // less than nothing: so many numbers back
    madd x1, x9, x10, x1
    madd x0, x9, x11, x0
    mov x9, #0
    b 1b
9:  ret
.endm
.macro Q_CAST_BODY S, D
    Q_READ \S
    Q_CONVERT \S, \D
    Q_WRITE \D
.endm
.macro Q_CAST S, D
    Q_CAST_LOOP \S, \D, Q_CAST_BODY \S, \D
.endm
.macro Q_CASTS S, to:vararg
    .irp D, \to
    Q_CAST \S, \D
    .endr
.endm
    Q_CASTS b1, i2, u2, i4, u4, i8, u8, f4, f8
    Q_CASTS i1, b1, i2, u2, i4, u4, i8, u8, f4, f8
    Q_CASTS u1, b1, i2, u2, i4, u4, i8, u8, f4, f8
    Q_CASTS i2, b1, i1, u1, i4, u4, i8, u8, f4, f8
    Q_CASTS u2, b1, i1, u1, i4, u4, i8, u8, f4, f8
    Q_CASTS i4, b1, i1, u1, i2, u2, i8, u8, f4, f8
    Q_CASTS u4, b1, i1, u1, i2, u2, i8, u8, f4, f8
    Q_CASTS i8, b1, i1, u1, i2, u2, i4, u4, f8
    Q_CASTS u8, b1, i1, u1, i2, u2, i4, u4, f8
    Q_CASTS f4, b1, i1, u1, i2, u2, i4, u4, i8, u8, f8
    Q_CASTS f8, b1, i1, u1, i2, u2, i4, u4, i8, u8, f4

// From 64-bit whole numbers to float32, rounded once. Vectors can only go through float64, which
// is exact for numbers of up to 53 bits; eight with a larger one among them go one at a time.
.macro Q_BIG_TO_F4 S, cvt, vcvt, signed
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
.if \signed
    abs v4.2d, v0.2d
    abs v5.2d, v1.2d
    abs v6.2d, v2.2d
    abs v7.2d, v3.2d
    orr v4.16b, v4.16b, v5.16b
    orr v6.16b, v6.16b, v7.16b
.else
    orr v4.16b, v0.16b, v1.16b
    orr v6.16b, v2.16b, v3.16b
.endif
    orr v4.16b, v4.16b, v6.16b
    ushr v4.2d, v4.2d, #53
    umaxp v4.4s, v4.4s, v4.4s
    fmov x12, d4
    cbnz x12, 5f
    Q_FOUR \vcvt
    fcvtn v0.2s, v0.2d
    fcvtn2 v0.4s, v1.2d
    fcvtn v2.2s, v2.2d
    fcvtn2 v2.4s, v3.2d
    add x1, x1, #64
    stp q0, q2, [x0], #32
    b 6f
5:
    .rept 4
    ldp x12, x13, [x1], #16
    \cvt s0, x12
    \cvt s1, x13
    stp s0, s1, [x0], #8
    .endr
6:
.endm
    Q_CAST_LOOP i8, f4, Q_BIG_TO_F4 i8, scvtf, scvtf, 1
    Q_CAST_LOOP u8, f4, Q_BIG_TO_F4 u8, ucvtf, ucvtf, 0

// float64 to complex128, and float32 to complex64: the other half is zero
.macro Q_CAST_Z S, D, size, V
    Q_ENTER cast_\S, \D
    subs x9, x2, #64 / \size
    b.lo 98b
    cmp x3, #2 * \size
    b.ne 98b
    cmp x4, #\size
    b.ne 98b
    movi v7.2d, #0
    mov x2, x9
1:  ldp q0, q2, [x1]
    ldp q4, q6, [x1, #32]
    add x1, x1, #64
    zip2 v1.\V, v0.\V, v7.\V
    zip1 v0.\V, v0.\V, v7.\V
    zip2 v3.\V, v2.\V, v7.\V
    zip1 v2.\V, v2.\V, v7.\V
    zip2 v5.\V, v4.\V, v7.\V
    zip1 v4.\V, v4.\V, v7.\V
    zip2 v16.\V, v6.\V, v7.\V
    zip1 v6.\V, v6.\V, v7.\V
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q16, [x0, #96]
    add x0, x0, #128
    subs x2, x2, #64 / \size
    b.hs 1b
    adds x2, x2, #64 / \size
    b.ne 98b
    ret
.endm
    Q_CAST_Z f8, c16, 8, 2d
    Q_CAST_Z f4, c8, 4, 4s

// Copies: to numbers of as many bytes, whatever they are. pk_q_copy_<bytes>, as a cast. In order
// the C library's; one number into every place; every second one; anything else four to a turn.
.macro Q_COPY size, shift, V, r, load, store
    .globl _pk_q_copy_\size
    .p2align 4
_pk_q_copy_\size:
    cbz x2, 9f
    cmp x3, #\size
    b.ne 6f
    cmp x4, #\size
    b.ne 2f
    lsl x2, x2, #\shift
    b _memcpy
2:
.if \size < 16
    cbz x4, 4f
    cmp x4, #2 * \size
    b.ne 6f
    subs x2, x2, #32 / \size + 1    // every second one (and what lies after the last is not read)
    b.lo 31f
3:  ld2 {v0.\V, v1.\V}, [x1], #32
    ld2 {v2.\V, v3.\V}, [x1], #32
    stp q0, q2, [x0], #32
    subs x2, x2, #32 / \size
    b.hs 3b
31: add x2, x2, #32 / \size + 1
    b 6f
4:
.if \size == 1
    ldrb w1, [x1]
    b _memset
.else
    ld1r {v0.\V}, [x1]
    cmp x2, #512 / \size
    b.hs 43f
    subs x2, x2, #64 / \size
    b.lo 42f
41: stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    add x0, x0, #64
    subs x2, x2, #64 / \size
    b.hs 41b
42: add x2, x2, #64 / \size
    b 6f
43: stp x29, x30, [sp, #-32]!       // many: the C library's, which knows how to clear whole lines
    mov x29, sp
    str q0, [sp, #16]
    add x1, sp, #16
    lsl x2, x2, #\shift
    bl _memset_pattern16
    ldp x29, x30, [sp], #32
    ret
.endif
.endif
6:  subs x2, x2, #4
    b.lo 8f
7:  \load \r\()9, [x1]
    \load \r\()10, [x1, x4]
    add x1, x1, x4, lsl #1
    \load \r\()11, [x1]
    \load \r\()12, [x1, x4]
    add x1, x1, x4, lsl #1
    \store \r\()9, [x0]
    \store \r\()10, [x0, x3]
    add x0, x0, x3, lsl #1
    \store \r\()11, [x0]
    \store \r\()12, [x0, x3]
    add x0, x0, x3, lsl #1
    subs x2, x2, #4
    b.hs 7b
8:  adds x2, x2, #4
    b.eq 9f
81: \load \r\()9, [x1]
    add x1, x1, x4
    \store \r\()9, [x0]
    add x0, x0, x3
    subs x2, x2, #1
    b.ne 81b
9:  ret
.endm
    Q_COPY 1, 0, 16b, w, ldrb, strb
    Q_COPY 2, 1, 8h, w, ldrh, strh
    Q_COPY 4, 2, 4s, w, ldr, str
    Q_COPY 8, 3, 2d, x, ldr, str
    Q_COPY 16, 4, 2d, q, ldr, str
.macro Q_SAME size, S, to:vararg
    .irp D, \to
    .set _pk_q_cast_\S\()_\D, _pk_q_copy_\size
    .endr
.endm
    Q_SAME 1, b1, b1, i1, u1
    Q_SAME 1, i1, i1, u1
    Q_SAME 1, u1, i1, u1
    Q_SAME 2, i2, i2, u2
    Q_SAME 2, u2, i2, u2
    Q_SAME 2, f2, f2
    Q_SAME 4, i4, i4, u4
    Q_SAME 4, u4, i4, u4
    Q_SAME 4, f4, f4
    Q_SAME 8, i8, i8, u8
    Q_SAME 8, u8, i8, u8
    Q_SAME 8, f8, f8
    Q_SAME 8, c8, c8
    Q_SAME 16, c16, c16

// ---- a table turned over: rows for columns -------------------------------------------------------
// pk_q_turn_<bytes>(x0 to, x1 from row to row of it, x2 from, x3 from row to row of that, x4 rows,
// x5 columns of the answer): to[r][c] = from[c][r]. In squares, read and written a row of a square
// at a time; what is left over at the right and below goes one number at a time.

// a column of numbers that is left over: x12 from, x13 to, x14 how many; from a step of x3 apart to a row
.macro Q_TURN_REST size, shift, r, load, store, side
    // the columns past the last whole square, for all rows
    and x9, x5, #-\side
    cmp x9, x5
    b.eq 7f
    mov x10, #0                     // the row
5:  madd x12, x9, x3, x2
    add x12, x12, x10, lsl #\shift
    madd x13, x10, x1, x0
    add x13, x13, x9, lsl #\shift
    sub x14, x5, x9
6:  \load \r\()11, [x12]
    add x12, x12, x3
    \store \r\()11, [x13], #\size
    subs x14, x14, #1
    b.ne 6b
    add x10, x10, #1
    cmp x10, x4
    b.lo 5b
7:  // the rows past the last whole square, for the columns before those
    and x10, x4, #-\side
8:  cmp x10, x4
    b.hs 9f
    cbz x9, 9f
    add x12, x2, x10, lsl #\shift
    madd x13, x10, x1, x0
    mov x14, x9
81: \load \r\()11, [x12]
    add x12, x12, x3
    \store \r\()11, [x13], #\size
    subs x14, x14, #1
    b.ne 81b
    add x10, x10, #1
    b 8b
9:  ret
.endm

// the squares: for each \side rows of the answer, every square of them from left to right
.macro Q_TURN size, shift, side, r, load, store, square
    .globl _pk_q_turn_\size
    .p2align 4
_pk_q_turn_\size:
    subs x15, x4, #\side            // rows left after these
    b.lo 4f
    cmp x5, #\side
    b.lo 4f
    mov x16, #0                     // the first row of these
1:  madd x12, x16, x1, x0
    add x13, x2, x16, lsl #\shift
    sub x14, x5, #\side
2:  \square
    add x12, x12, #\side * \size
    add x13, x13, x3, lsl #(\side / 8 + 2)
    subs x14, x14, #\side
    b.hs 2b
    add x16, x16, #\side
    subs x15, x15, #\side
    b.hs 1b
4:  Q_TURN_REST \size, \shift, \r, \load, \store, \side
.endm

// four by four of 8 bytes: x13 from, x12 to
.macro Q_SQUARE_8
    add x9, x13, x3
    add x10, x9, x3
    add x11, x10, x3
    ldp q0, q1, [x13]
    ldp q2, q3, [x9]
    ldp q4, q5, [x10]
    ldp q6, q7, [x11]
    add x9, x12, x1
    add x10, x9, x1
    add x11, x10, x1
    zip1 v16.2d, v0.2d, v2.2d
    zip1 v17.2d, v4.2d, v6.2d
    zip2 v18.2d, v0.2d, v2.2d
    zip2 v19.2d, v4.2d, v6.2d
    stp q16, q17, [x12]
    stp q18, q19, [x9]
    zip1 v16.2d, v1.2d, v3.2d
    zip1 v17.2d, v5.2d, v7.2d
    zip2 v18.2d, v1.2d, v3.2d
    zip2 v19.2d, v5.2d, v7.2d
    stp q16, q17, [x10]
    stp q18, q19, [x11]
.endm
// four by four of 4 bytes
.macro Q_SQUARE_4
    add x9, x13, x3
    add x10, x9, x3
    ldr q0, [x13]
    ldr q1, [x9]
    ldr q2, [x10]
    ldr q3, [x10, x3]
    add x9, x12, x1
    add x10, x9, x1
    zip1 v4.4s, v0.4s, v2.4s
    zip2 v5.4s, v0.4s, v2.4s
    zip1 v6.4s, v1.4s, v3.4s
    zip2 v7.4s, v1.4s, v3.4s
    zip1 v0.4s, v4.4s, v6.4s
    zip2 v1.4s, v4.4s, v6.4s
    zip1 v2.4s, v5.4s, v7.4s
    zip2 v3.4s, v5.4s, v7.4s
    str q0, [x12]
    str q1, [x9]
    str q2, [x10]
    str q3, [x10, x1]
.endm
// eight by eight of 2 bytes, and of 1
.macro Q_ZIPS V, a, b, c, d, e, f, g, h
    zip1 v16.\V, v\a\().\V, v\e\().\V
    zip2 v17.\V, v\a\().\V, v\e\().\V
    zip1 v18.\V, v\b\().\V, v\f\().\V
    zip2 v19.\V, v\b\().\V, v\f\().\V
    zip1 v20.\V, v\c\().\V, v\g\().\V
    zip2 v21.\V, v\c\().\V, v\g\().\V
    zip1 v22.\V, v\d\().\V, v\h\().\V
    zip2 v23.\V, v\d\().\V, v\h\().\V
.endm
.macro Q_ZIPS_BACK V
    zip1 v0.\V, v16.\V, v20.\V
    zip2 v1.\V, v16.\V, v20.\V
    zip1 v2.\V, v17.\V, v21.\V
    zip2 v3.\V, v17.\V, v21.\V
    zip1 v4.\V, v18.\V, v22.\V
    zip2 v5.\V, v18.\V, v22.\V
    zip1 v6.\V, v19.\V, v23.\V
    zip2 v7.\V, v19.\V, v23.\V
.endm
.macro Q_SQUARE_2
    mov x9, x13
    .irp n, 0, 1, 2, 3, 4, 5, 6, 7
    ldr q\n, [x9]
    add x9, x9, x3
    .endr
    Q_ZIPS 8h, 0, 1, 2, 3, 4, 5, 6, 7
    Q_ZIPS_BACK 8h
    zip1 v16.8h, v0.8h, v4.8h
    zip2 v17.8h, v0.8h, v4.8h
    zip1 v18.8h, v1.8h, v5.8h
    zip2 v19.8h, v1.8h, v5.8h
    zip1 v20.8h, v2.8h, v6.8h
    zip2 v21.8h, v2.8h, v6.8h
    zip1 v22.8h, v3.8h, v7.8h
    zip2 v23.8h, v3.8h, v7.8h
    mov x9, x12
    .irp n, 16, 17, 18, 19, 20, 21, 22, 23
    str q\n, [x9]
    add x9, x9, x1
    .endr
.endm
.macro Q_BOTH_HALVES n
    str d\n, [x9]
    add x9, x9, x1
    st1 {v\n\().d}[1], [x9]
    add x9, x9, x1
.endm
.macro Q_SQUARE_1
    mov x9, x13
    .irp n, 0, 1, 2, 3, 4, 5, 6, 7
    ldr d\n, [x9]
    add x9, x9, x3
    .endr
    zip1 v0.16b, v0.16b, v4.16b
    zip1 v1.16b, v1.16b, v5.16b
    zip1 v2.16b, v2.16b, v6.16b
    zip1 v3.16b, v3.16b, v7.16b
    zip1 v4.16b, v0.16b, v2.16b
    zip2 v5.16b, v0.16b, v2.16b
    zip1 v6.16b, v1.16b, v3.16b
    zip2 v7.16b, v1.16b, v3.16b
    zip1 v0.16b, v4.16b, v6.16b
    zip2 v1.16b, v4.16b, v6.16b
    zip1 v2.16b, v5.16b, v7.16b
    zip2 v3.16b, v5.16b, v7.16b
    mov x9, x12
    Q_BOTH_HALVES 0
    Q_BOTH_HALVES 1
    Q_BOTH_HALVES 2
    Q_BOTH_HALVES 3
.endm
    Q_TURN 8, 3, 4, x, ldr, str, Q_SQUARE_8
    Q_TURN 4, 2, 4, w, ldr, str, Q_SQUARE_4
    Q_TURN 2, 1, 8, w, ldrh, strh, Q_SQUARE_2
    Q_TURN 1, 0, 8, w, ldrb, strb, Q_SQUARE_1

    .globl _pk_q_turn_16                // numbers of 16 bytes: one after the other, two rows at a time
    .p2align 4
_pk_q_turn_16:
    cbz x5, 9f
    subs x4, x4, #2
    b.lo 3f
1:  mov x9, x0
    add x10, x0, x1
    mov x11, x2
    mov x12, x5
2:  ldp q0, q1, [x11]
    add x11, x11, x3
    str q0, [x9], #16
    str q1, [x10], #16
    subs x12, x12, #1
    b.ne 2b
    add x0, x0, x1, lsl #1
    add x2, x2, #32
    subs x4, x4, #2
    b.hs 1b
3:  tbz x4, #0, 9f
4:  ldr q0, [x2]
    add x2, x2, x3
    str q0, [x0], #16
    subs x5, x5, #1
    b.ne 4b
9:  ret

// pk_q_turn_job(job, first, count): pieces of sixteen rows of a table that is turned over
    .globl _pk_q_turn_job
    .p2align 4
_pk_q_turn_job:
    mov x6, x2
    ldr x7, [x0]
    ldr x8, [x0, #80]
    ldr x9, [x0, #96]
    ldr x3, [x0, #40]
    ldr x2, [x0, #32]
    ldr x5, [x0, #56]
    mov x10, x1
    ldr x1, [x0, #24]
    ldr x0, [x0, #16]
    madd x0, x10, x8, x0
    madd x2, x10, x9, x2
    lsl x4, x6, #4
    br x7

// ---- pieces of functions -------------------------------------------------------------------------

// pk_q_over_<kind>(x0 p, x1 n; d0): each float divided by d0, as float64
    .globl _pk_q_over_f8
    .p2align 4
_pk_q_over_f8:
    dup v7.2d, v0.d[0]
    subs x1, x1, #8
    b.lo 2f
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    fdiv v0.2d, v0.2d, v7.2d
    fdiv v1.2d, v1.2d, v7.2d
    fdiv v2.2d, v2.2d, v7.2d
    fdiv v3.2d, v3.2d, v7.2d
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x1, x1, #8
    b.hs 1b
2:  adds x1, x1, #8
    b.eq 9f
3:  ldr d0, [x0]
    fdiv d0, d0, d7
    str d0, [x0], #8
    subs x1, x1, #1
    b.ne 3b
9:  ret
    .globl _pk_q_over_f4
    .p2align 4
_pk_q_over_f4:
    dup v7.2d, v0.d[0]
    subs x1, x1, #4
    b.lo 2f
1:  ldr q0, [x0]
    fcvtl2 v1.2d, v0.4s
    fcvtl v0.2d, v0.2s
    fdiv v1.2d, v1.2d, v7.2d
    fdiv v0.2d, v0.2d, v7.2d
    fcvtn v0.2s, v0.2d
    fcvtn2 v0.4s, v1.2d
    str q0, [x0], #16
    subs x1, x1, #4
    b.hs 1b
2:  adds x1, x1, #4
    b.eq 9f
3:  ldr s0, [x0]
    fcvt d0, s0
    fdiv d0, d0, d7
    fcvt s0, d0
    str s0, [x0], #4
    subs x1, x1, #1
    b.ne 3b
9:  ret

// pk_q_apart_<kind>(x0 to, x1 a, x2 n, x3 -> m): (a - m) squared
// pk_q_apart_add_<kind>(x0 sums, x1 a, x2 m, x3 n): the same added to sums; a number of m for each
.macro Q_APART T, R, V, size
    .globl _pk_q_apart_\T
    .p2align 4
_pk_q_apart_\T:
    ld1r {v7.\V}, [x3]
    subs x2, x2, #64 / \size
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    fsub v0.\V, v0.\V, v7.\V
    fsub v1.\V, v1.\V, v7.\V
    fsub v2.\V, v2.\V, v7.\V
    fsub v3.\V, v3.\V, v7.\V
    fmul v0.\V, v0.\V, v0.\V
    fmul v1.\V, v1.\V, v1.\V
    fmul v2.\V, v2.\V, v2.\V
    fmul v3.\V, v3.\V, v3.\V
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x2, x2, #64 / \size
    b.hs 1b
2:  adds x2, x2, #64 / \size
    b.eq 9f
3:  ldr \R\()0, [x1], #\size
    fsub \R\()0, \R\()0, \R\()7
    fmul \R\()0, \R\()0, \R\()0
    str \R\()0, [x0], #\size
    subs x2, x2, #1
    b.ne 3b
9:  ret
    .globl _pk_q_apart_add_\T
    .p2align 4
_pk_q_apart_add_\T:
    subs x3, x3, #32 / \size
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x2], #32
    ldp q4, q5, [x0]
    fsub v0.\V, v0.\V, v2.\V
    fsub v1.\V, v1.\V, v3.\V
    fmul v0.\V, v0.\V, v0.\V
    fmul v1.\V, v1.\V, v1.\V
    fadd v4.\V, v4.\V, v0.\V
    fadd v5.\V, v5.\V, v1.\V
    stp q4, q5, [x0], #32
    subs x3, x3, #32 / \size
    b.hs 1b
2:  adds x3, x3, #32 / \size
    b.eq 9f
3:  ldr \R\()0, [x1], #\size
    ldr \R\()2, [x2], #\size
    ldr \R\()4, [x0]
    fsub \R\()0, \R\()0, \R\()2
    fmul \R\()0, \R\()0, \R\()0
    fadd \R\()4, \R\()4, \R\()0
    str \R\()4, [x0], #\size
    subs x3, x3, #1
    b.ne 3b
9:  ret
.endm
    Q_APART f4, s, 4s, 4
    Q_APART f8, d, 2d, 8

// pk_q_leaf(x0 sum loop, x1 -> the sum, x2 from, x3 n (8192 at most), x4 loop that makes the numbers
// to add, x5 -> the mean, or 0 when that loop is a cast, x6 from number to number at `from`, x7 bytes of
// a number that is added)
    .globl _pk_q_leaf
    .p2align 4
_pk_q_leaf:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    sub sp, sp, #16, lsl #12
    mov x19, x0
    mov x20, x1
    mov x21, x3
    mov x8, x4
    mov x0, sp
    mov x1, x2
    mov x2, x3
    mov x22, x7
    mov x3, x7
    mov x4, x6
    cmp x5, #0
    csel x3, x3, x5, eq
1:  blr x8
    mov x0, x20
    mov x1, sp
    mov x2, x21
    mov x3, x22
    blr x19
    mov sp, x29
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// pk_q_sums_<kind>(x0 to, x1 from, x2 n): each number and all before it; small whole numbers as 64 bits
.macro Q_SUMS T, size, load, r, a, w, b, add
    .p2align 4
Lq_sums_\T:
    .ifc \r, x
    mov x9, #0
    cbz x2, 9f
    .else
    \load \a, [x1], #\size          // the first as it is
    str \r\()9, [x0], #8
    subs x2, x2, #1
    b.eq 9f
    .endif
    subs x2, x2, #4
    b.lo 2f
1:  \load \w\()10, [x1]
    \load \w\()11, [x1, #\size]
    \load \w\()12, [x1, #2 * \size]
    \load \w\()13, [x1, #3 * \size]
    add x1, x1, #4 * \size
    \add \r\()9, \r\()9, \b\()10
    \add \r\()10, \r\()9, \b\()11
    stp \r\()9, \r\()10, [x0]
    \add \r\()11, \r\()10, \b\()12
    \add \r\()9, \r\()11, \b\()13
    stp \r\()11, \r\()9, [x0, #16]
    add x0, x0, #32
    subs x2, x2, #4
    b.hs 1b
2:  adds x2, x2, #4
    b.eq 9f
3:  \load \w\()10, [x1], #\size
    \add \r\()9, \r\()9, \b\()10
    str \r\()9, [x0], #8
    subs x2, x2, #1
    b.ne 3b
9:  ret
.endm
    Q_SUMS b1, 1, ldrb, x, w9, w, x, add
    Q_SUMS i1, 1, ldrsb, x, x9, x, x, add
    Q_SUMS u1, 1, ldrb, x, w9, w, x, add
    Q_SUMS i2, 2, ldrsh, x, x9, x, x, add
    Q_SUMS u2, 2, ldrh, x, w9, w, x, add
    Q_SUMS i4, 4, ldrsw, x, x9, x, x, add
    Q_SUMS u4, 4, ldr, x, w9, w, x, add
    Q_SUMS i8, 8, ldr, x, x9, x, x, add
    .p2align 4
Lq_sums_f8:
    ldr d0, [x1], #8
    str d0, [x0], #8
    subs x2, x2, #1
    b.eq 9f
    subs x2, x2, #4
    b.lo 2f
1:  ldp d1, d2, [x1]
    ldp d3, d4, [x1, #16]
    add x1, x1, #32
    fadd d1, d0, d1
    fadd d2, d1, d2
    fadd d3, d2, d3
    fadd d0, d3, d4
    stp d1, d2, [x0]
    stp d3, d0, [x0, #16]
    add x0, x0, #32
    subs x2, x2, #4
    b.hs 1b
2:  adds x2, x2, #4
    b.eq 9f
3:  ldr d1, [x1], #8
    fadd d0, d0, d1
    str d0, [x0], #8
    subs x2, x2, #1
    b.ne 3b
9:  ret
    .p2align 4
Lq_sums_f4:
    ldr s0, [x1], #4
    str s0, [x0], #4
    subs x2, x2, #1
    b.eq 9f
    subs x2, x2, #4
    b.lo 2f
1:  ldp s1, s2, [x1]
    ldp s3, s4, [x1, #8]
    add x1, x1, #16
    fadd s1, s0, s1
    fadd s2, s1, s2
    fadd s3, s2, s3
    fadd s0, s3, s4
    stp s1, s2, [x0]
    stp s3, s0, [x0, #8]
    add x0, x0, #16
    subs x2, x2, #4
    b.hs 1b
2:  adds x2, x2, #4
    b.eq 9f
3:  ldr s1, [x1], #4
    fadd s0, s0, s1
    str s0, [x0], #4
    subs x2, x2, #1
    b.ne 3b
9:  ret

// pk_q_count(x0 to, x1 n, x2 start, x3 step, x4 a cast from 64-bit whole numbers or 0, x5 bytes of one)
    .globl _pk_q_count
    .p2align 4
_pk_q_count:
    cbz x4, Lq_iota
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    sub sp, sp, #2048               // 256 at a time
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
1:  cbz x20, 9f
    mov x1, #256
    cmp x20, x1
    csel x1, x20, x1, lo
    mov x0, sp
    mov x2, x21
    mov x3, x22
    madd x21, x1, x22, x21
    bl Lq_iota
    mov x9, #256
    cmp x20, x9
    csel x2, x20, x9, lo
    sub x20, x20, x2
    mov x0, x19
    madd x19, x2, x24, x19
    mov x1, sp
    mov x3, x24
    mov x4, #8
    blr x23
    b 1b
9:  mov sp, x29
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
    .p2align 4
Lq_iota:                                // x0 to, x1 n, x2 start, x3 step
    subs x1, x1, #8
    b.lo 2f
    fmov d0, x2
    add x9, x2, x3
    mov v0.d[1], x9
    lsl x9, x3, #1
    dup v4.2d, x9
    lsl x9, x3, #3
    dup v5.2d, x9
    add v1.2d, v0.2d, v4.2d
    add v2.2d, v1.2d, v4.2d
    add v3.2d, v2.2d, v4.2d
1:  stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    add v0.2d, v0.2d, v5.2d
    add v1.2d, v1.2d, v5.2d
    add v2.2d, v2.2d, v5.2d
    add v3.2d, v3.2d, v5.2d
    add x2, x2, x9
    subs x1, x1, #8
    b.hs 1b
2:  adds x1, x1, #8
    b.eq 9f
3:  str x2, [x0], #8
    add x2, x2, x3
    subs x1, x1, #1
    b.ne 3b
9:  ret

// pk_q_line(x0 to, x1 n, x2 first; d0 step, d1 start): i * step + start for i from `first` on,
// rounded twice
    .globl _pk_q_line
    .p2align 4
_pk_q_line:
    dup v6.2d, v0.d[0]
    dup v7.2d, v1.d[0]
    fmov d2, x2
    add x9, x2, #1
    mov v2.d[1], x9
    mov x9, #2
    dup v5.2d, x9
    mov x9, #8
    dup v4.2d, x9
    add v3.2d, v2.2d, v5.2d
    add v16.2d, v3.2d, v5.2d
    add v17.2d, v16.2d, v5.2d
    subs x1, x1, #8
    b.lo 2f
1:  scvtf v18.2d, v2.2d
    scvtf v19.2d, v3.2d
    scvtf v20.2d, v16.2d
    scvtf v21.2d, v17.2d
    fmul v18.2d, v18.2d, v6.2d
    fmul v19.2d, v19.2d, v6.2d
    fmul v20.2d, v20.2d, v6.2d
    fmul v21.2d, v21.2d, v6.2d
    fadd v18.2d, v18.2d, v7.2d
    fadd v19.2d, v19.2d, v7.2d
    fadd v20.2d, v20.2d, v7.2d
    fadd v21.2d, v21.2d, v7.2d
    stp q18, q19, [x0]
    stp q20, q21, [x0, #32]
    add x0, x0, #64
    add v2.2d, v2.2d, v4.2d
    add v3.2d, v3.2d, v4.2d
    add v16.2d, v16.2d, v4.2d
    add v17.2d, v17.2d, v4.2d
    add x2, x2, #8
    subs x1, x1, #8
    b.hs 1b
2:  adds x1, x1, #8
    b.eq 9f
3:  scvtf d2, x2
    add x2, x2, #1
    fmul d2, d2, d6
    fadd d2, d2, d7
    str d2, [x0], #8
    subs x1, x1, #1
    b.ne 3b
9:  ret

// pk_q_clear(x0 p, x1 how many bytes): zeros
    .globl _pk_q_clear
    .p2align 4
_pk_q_clear:
    mov x2, x1
    mov w1, #0
    b _memset

// pk_q_choose_<bytes>(x0 to, x1 mask, x2 a, x3 b, x4 a's step, x5 b's step, x6 how many): a where the
// mask (a byte each) is true, b where it is not. Both in order, or one number (a step of 0). `to`
// may be b.
.macro Q_WIDE_MASK size             // sixteen bytes of mask in v0 as masks of so many bytes: v16 on
.if \size == 1
    cmtst v16.16b, v0.16b, v0.16b
.else
    cmtst v0.16b, v0.16b, v0.16b
    zip1 v16.16b, v0.16b, v0.16b
    zip2 v17.16b, v0.16b, v0.16b
.if \size > 2
    zip2 v19.8h, v17.8h, v17.8h
    zip1 v18.8h, v17.8h, v17.8h
    zip2 v17.8h, v16.8h, v16.8h
    zip1 v16.8h, v16.8h, v16.8h
.endif
.if \size > 4
    zip2 v23.4s, v19.4s, v19.4s
    zip1 v22.4s, v19.4s, v19.4s
    zip2 v21.4s, v18.4s, v18.4s
    zip1 v20.4s, v18.4s, v18.4s
    zip2 v19.4s, v17.4s, v17.4s
    zip1 v18.4s, v17.4s, v17.4s
    zip2 v17.4s, v16.4s, v16.4s
    zip1 v16.4s, v16.4s, v16.4s
.endif
.endif
.endm
.macro Q_PICK_ONE m, at
    ldr q1, [x2, #\at * 16]
    ldr q2, [x3, #\at * 16]
    bsl v\m\().16b, v1.16b, v2.16b
    str q\m, [x0, #\at * 16]
.endm
.macro Q_PICK_NEXT m
    cbz x4, 54f
    ldr q1, [x11], #16
54: cbz x5, 55f
    ldr q2, [x12], #16
55: bsl v\m\().16b, v1.16b, v2.16b
    str q\m, [x0], #16
.endm
.macro Q_CHOOSE size, shift, V, r, load, store
    .p2align 4
Lq_choose_\size:
    subs x7, x6, #16
    b.lo 7f
    cmp x4, #\size
    b.ne 5f
    cmp x5, #\size
    b.ne 5f
1:  ldr q0, [x1], #16
    Q_WIDE_MASK \size
    Q_PICK_ONE 16, 0
.if \size > 1
    Q_PICK_ONE 17, 1
.endif
.if \size > 2
    Q_PICK_ONE 18, 2
    Q_PICK_ONE 19, 3
.endif
.if \size > 4
    Q_PICK_ONE 20, 4
    Q_PICK_ONE 21, 5
    Q_PICK_ONE 22, 6
    Q_PICK_ONE 23, 7
.endif
    add x0, x0, #16 * \size
    add x2, x2, #16 * \size
    add x3, x3, #16 * \size
    subs x7, x7, #16
    b.hs 1b
    b 6f
5:  cbz x4, 51f                     // one of them, or both, is one number
    cmp x4, #\size
    b.ne 7f
51: cbz x5, 52f
    cmp x5, #\size
    b.ne 7f
52: ld1r {v1.\V}, [x2]
    ld1r {v2.\V}, [x3]
    lsl x9, x4, #4                  // how far each moves in a turn
    lsl x10, x5, #4
53: ldr q0, [x1], #16
    Q_WIDE_MASK \size
    mov x11, x2
    mov x12, x3
    Q_PICK_NEXT 16
.if \size > 1
    Q_PICK_NEXT 17
.endif
.if \size > 2
    Q_PICK_NEXT 18
    Q_PICK_NEXT 19
.endif
.if \size > 4
    Q_PICK_NEXT 20
    Q_PICK_NEXT 21
    Q_PICK_NEXT 22
    Q_PICK_NEXT 23
.endif
    add x2, x2, x9
    add x3, x3, x10
    subs x7, x7, #16
    b.hs 53b
6:  add x6, x7, #16
7:  cbz x6, 9f
8:  ldrb w9, [x1], #1
    \load \r\()10, [x2]
    \load \r\()11, [x3]
    add x2, x2, x4
    add x3, x3, x5
    cmp w9, #0
    csel \r\()10, \r\()10, \r\()11, ne
    \store \r\()10, [x0], #\size
    subs x6, x6, #1
    b.ne 8b
9:  ret
.endm
    Q_CHOOSE 1, 0, 16b, w, ldrb, strb
    Q_CHOOSE 2, 1, 8h, w, ldrh, strh
    Q_CHOOSE 4, 2, 4s, w, ldr, str
    Q_CHOOSE 8, 3, 2d, x, ldr, str
    .p2align 4
Lq_choose_16:
    cbz x6, 9f
1:  ldrb w9, [x1], #1
    ldr q1, [x2]
    ldr q2, [x3]
    cmp w9, #0
    csetm x9, ne
    dup v0.2d, x9
    bsl v0.16b, v1.16b, v2.16b
    str q0, [x0], #16
    add x2, x2, x4
    add x3, x3, x5
    subs x6, x6, #1
    b.ne 1b
9:  ret

// pk_q_within(x0 places, x1 how many, x2 rows) -> 1 when a table of so many rows has them all; a place
// below zero counts from the end
    .globl _pk_q_within
    .p2align 4
_pk_q_within:
    lsl x9, x2, #1
    dup v6.2d, x2
    dup v7.2d, x9
    movi v5.2d, #0
    subs x1, x1, #8
    b.lo 2f
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    add x0, x0, #64
    add v0.2d, v0.2d, v6.2d
    add v1.2d, v1.2d, v6.2d
    add v2.2d, v2.2d, v6.2d
    add v3.2d, v3.2d, v6.2d
    cmhs v0.2d, v0.2d, v7.2d
    cmhs v1.2d, v1.2d, v7.2d
    cmhs v2.2d, v2.2d, v7.2d
    cmhs v3.2d, v3.2d, v7.2d
    orr v0.16b, v0.16b, v1.16b
    orr v2.16b, v2.16b, v3.16b
    orr v5.16b, v5.16b, v0.16b
    orr v5.16b, v5.16b, v2.16b
    subs x1, x1, #8
    b.hs 1b
2:  umaxp v5.4s, v5.4s, v5.4s
    fmov x10, d5
    cbnz x10, 8f
    adds x1, x1, #8
    b.eq 7f
3:  ldr x10, [x0], #8
    add x10, x10, x2
    cmp x10, x9
    b.hs 8f
    subs x1, x1, #1
    b.ne 3b
7:  mov x0, #1
    ret
8:  mov x0, #0
    ret

// pk_q_rows(x0 to, x1 a table, x2 places, x3 how many, x4 its rows, x5 bytes of a row): those rows
    .globl _pk_q_rows
    .p2align 4
_pk_q_rows:
    cbz x3, 9f
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
1:  ldr x9, [x21], #8
    cmp x9, #0
    add x10, x9, x23
    csel x9, x10, x9, lt
    madd x1, x9, x24, x20
    mov x0, x19
    mov x2, x24
    bl _memcpy
    add x19, x19, x24
    subs x22, x22, #1
    b.ne 1b
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
9:  ret

// pk_q_find(x0 to, x1 keys in order, x2 how many, x3 what to find, x4 how many, x5 not 0: after
// equals): where each goes among the keys. Eight searches side by side, each halving the same way
// and without a branch, so that none waits for another.
.macro Q_STEP_FIND k, at
    add x15, \at, x9, lsl #3        // the key in the middle of what is left
    ldr x16, [x15, #-8]
    cmp x16, \k
    csel \at, x15, \at, lt
.endm
    .globl _pk_q_find
    .p2align 4
_pk_q_find:
    cbz x4, 9f
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    cmp x5, #0
    cset x17, ne                    // after equals: where the next larger number would go, before its equals
    subs x4, x4, #8
    b.lo 5f
1:  ldp x19, x20, [x3]
    ldp x21, x22, [x3, #16]
    ldp x23, x24, [x3, #32]
    ldp x25, x26, [x3, #48]
    add x3, x3, #64
    cbz x17, 2f
    .irp k, x19, x20, x21, x22, x23, x24, x25, x26
    adds \k, \k, #1
    b.vs 8f                         // the largest number there is has none
    .endr
2:  mov x6, x1
    mov x7, x1
    mov x8, x1
    mov x10, x1
    mov x11, x1
    mov x12, x1
    mov x13, x1
    mov x14, x1
    mov x27, x2                     // how many are left
3:  cmp x27, #1
    b.ls 4f
    lsr x9, x27, #1
    Q_STEP_FIND x19, x6
    Q_STEP_FIND x20, x7
    Q_STEP_FIND x21, x8
    Q_STEP_FIND x22, x10
    Q_STEP_FIND x23, x11
    Q_STEP_FIND x24, x12
    Q_STEP_FIND x25, x13
    Q_STEP_FIND x26, x14
    sub x27, x27, x9
    b 3b
4:  cbz x27, 41f
    mov x9, #1
    Q_STEP_FIND x19, x6
    Q_STEP_FIND x20, x7
    Q_STEP_FIND x21, x8
    Q_STEP_FIND x22, x10
    Q_STEP_FIND x23, x11
    Q_STEP_FIND x24, x12
    Q_STEP_FIND x25, x13
    Q_STEP_FIND x26, x14
41: .irp p, x6, x7, x8, x10, x11, x12, x13, x14
    sub \p, \p, x1
    lsr \p, \p, #3
    .endr
    stp x6, x7, [x0]
    stp x8, x10, [x0, #16]
    stp x11, x12, [x0, #32]
    stp x13, x14, [x0, #48]
    add x0, x0, #64
    subs x4, x4, #8
    b.hs 1b
5:  add x4, x4, #8
    b 7f
8:  sub x3, x3, #64                 // these go the old way
    add x4, x4, #8
7:  ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    cbz x4, 9f
    b _pk_find
9:  ret

// pk_q_once_<kind>(x0 p, x1 n) -> how many: numbers in order, each kept once; for floats what is not
// a number once too
.macro Q_ONCE T, size, r, load, store, float, v
    .p2align 4
Lq_once_\T:
    mov x9, x0
    mov x2, x0
    cbz x1, 9f
    add x9, x9, #\size
    subs x1, x1, #1
    b.eq 9f
    \load \r\()4, [x2], #\size
1:  \load \r\()5, [x2], #\size
    \store \r\()5, [x9]
.if \float
    fmov \v\()0, \r\()4
    fmov \v\()1, \r\()5
.if \size == 2
    fcvt s0, h0
    fcvt s1, h1
    fcmp s0, s1
    cset x6, ne
    fccmp s0, s0, #1, ne            // different and the first is a number: a new one
.else
    fcmp \v\()0, \v\()1
    cset x6, ne
    fccmp \v\()0, \v\()0, #1, ne
.endif
    csel x6, x6, xzr, vc
.else
    cmp \r\()4, \r\()5
    cset x6, ne
.endif
    mov \r\()4, \r\()5
    add x9, x9, x6, lsl #(\size / 2 - \size / 8)
    subs x1, x1, #1
    b.ne 1b
9:  sub x0, x9, x0
    mov x1, #\size
    udiv x0, x0, x1
    ret
.endm
    Q_ONCE 1, 1, w, ldrb, strb, 0
    Q_ONCE 2, 2, w, ldrh, strh, 0
    Q_ONCE 4, 4, w, ldr, str, 0
    Q_ONCE 8, 8, x, ldr, str, 0
    Q_ONCE f2, 2, w, ldrh, strh, 1, h
    Q_ONCE f4, 4, w, ldr, str, 1, s
    Q_ONCE f8, 8, x, ldr, str, 1, d

// Accelerate's products of rows. pk_q_sdot(x0 to, x1 n, x2 a, x3 a's step in numbers, x4 b, x5 its step)
    .globl _pk_q_sdot
    .p2align 2
_pk_q_sdot:
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    str x19, [sp, #16]
    mov x19, x0
    mov x0, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5
    bl _cblas_sdot
    movi d1, #0
    fadd s0, s1, s0
    str s0, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
    .globl _pk_q_ddot
    .p2align 2
_pk_q_ddot:
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    str x19, [sp, #16]
    mov x19, x0
    mov x0, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5
    bl _cblas_ddot
    movi d1, #0
    fadd d0, d1, d0
    str d0, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
// cblas_sgemv and cblas_ssyrk with their two factors, 1 and 0, as single floats; the rest passes through
    .globl _pk_q_sgemv
    .p2align 2
_pk_q_sgemv:
    fmov s0, #1.0
    movi d1, #0
    b _cblas_sgemv
    .globl _pk_q_ssyrk
    .p2align 2
_pk_q_ssyrk:
    fmov s0, #1.0
    movi d1, #0
    b _cblas_ssyrk

// Loops whose operands are of another kind than the loop's: 512 numbers at a time are cast into memory
// of the thread's own, and the loop does those. What they do is in pk_q_mix:
//     [the cast of a, or 0][the cast of b, or 0][the loop][bytes of one of its numbers][bytes of one answer]
// pk_q_mixed takes its arguments as a loop of two operands does, pk_q_mixed_one as one of one.
    .globl _pk_q_mixed
    .p2align 4
_pk_q_mixed:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    sub sp, sp, #4, lsl #12         // room for 512 numbers of each, of 16 bytes at most
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
    adrp x25, _pk_q_mix@PAGE
    add x25, x25, _pk_q_mix@PAGEOFF
1:  cbz x22, 9f
    mov x26, #512
    cmp x22, x26
    csel x26, x22, x26, lo
    ldr x9, [x25]
    cbz x9, 2f
    mov x0, sp
    mov x1, x20
    mov x2, x26
    ldr x3, [x25, #24]
    mov x4, x23
    cmp x4, #0
    csinc x2, x2, xzr, ne           // one number for all: once is enough
    blr x9
2:  ldr x9, [x25, #8]
    cbz x9, 3f
    add x0, sp, #2, lsl #12
    mov x1, x21
    mov x2, x26
    ldr x3, [x25, #24]
    mov x4, x24
    cmp x4, #0
    csinc x2, x2, xzr, ne
    blr x9
3:  ldp x9, x10, [x25]
    ldr x11, [x25, #24]
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x26
    mov x4, x23
    mov x5, x24
    cbz x9, 4f
    mov x1, sp
    cmp x4, #0
    csel x4, x4, x11, eq
4:  cbz x10, 5f
    add x2, sp, #2, lsl #12
    cmp x5, #0
    csel x5, x5, x11, eq
5:  ldr x9, [x25, #16]
    blr x9
    ldr x9, [x25, #32]
    madd x19, x26, x9, x19
    madd x20, x26, x23, x20
    madd x21, x26, x24, x21
    sub x22, x22, x26
    b 1b
9:  mov sp, x29
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret

    .globl _pk_q_mixed_one
    .p2align 4
_pk_q_mixed_one:
    stp x29, x30, [sp, #-80]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    str x25, [sp, #64]
    sub sp, sp, #2, lsl #12
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    adrp x25, _pk_q_mix@PAGE
    add x25, x25, _pk_q_mix@PAGEOFF
1:  cbz x21, 9f
    mov x23, #512
    cmp x21, x23
    csel x23, x21, x23, lo
    ldr x9, [x25]
    mov x0, sp
    mov x1, x20
    mov x2, x23
    ldr x3, [x25, #24]
    mov x4, x22
    blr x9
    mov x0, x19
    mov x1, sp
    mov x2, x23
    ldp x9, x3, [x25, #16]
    blr x9
    ldr x9, [x25, #32]
    madd x19, x23, x9, x19
    madd x20, x23, x22, x20
    sub x21, x21, x23
    b 1b
9:  mov sp, x29
    ldr x25, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #80
    ret

// ---- sorting -------------------------------------------------------------------------------------
// 32- and 64-bit numbers in vectors. A block of 16 vectors is put in order down its columns, by a
// network of 60 exchanges, and turned over: runs of 16. Runs are merged two by two, from both ends
// at once: the front half of the answer from the beginnings of the two runs, the back half from
// their ends. Each end only ever reads as many numbers as it has written and one step more, so
// neither has to look whether a run is over, and neither waits for the other. What is added to fill
// the last block is the largest number there is, so it ends up behind all others.

// v<a>, v<b> in order, v<t> lost
.macro QX_i4 a, b, t
    smin v\t\().4s, v\a\().4s, v\b\().4s
    smax v\b\().4s, v\a\().4s, v\b\().4s
    mov v\a\().16b, v\t\().16b
.endm
.macro QX_f8 a, b, t
    fminnm v\t\().2d, v\a\().2d, v\b\().2d
    fmaxnm v\b\().2d, v\a\().2d, v\b\().2d
    mov v\a\().16b, v\t\().16b
.endm
.macro QX_i8 a, b, t
    cmgt v31.2d, v\a\().2d, v\b\().2d
    mov v\t\().16b, v\a\().16b
    bit v\a\().16b, v\b\().16b, v31.16b
    bit v\b\().16b, v\t\().16b, v31.16b
.endm
// v<lo>, v<hi>: the smaller and the larger of v<a> and v<b>, all four different
.macro QL_i4 lo, hi, a, b
    smin v\lo\().4s, v\a\().4s, v\b\().4s
    smax v\hi\().4s, v\a\().4s, v\b\().4s
.endm
.macro QL_f8 lo, hi, a, b
    fminnm v\lo\().2d, v\a\().2d, v\b\().2d
    fmaxnm v\hi\().2d, v\a\().2d, v\b\().2d
.endm
.macro QL_i8 lo, hi, a, b
    cmgt v\hi\().2d, v\a\().2d, v\b\().2d
    mov v\lo\().16b, v\hi\().16b
    bsl v\lo\().16b, v\b\().16b, v\a\().16b
    bsl v\hi\().16b, v\a\().16b, v\b\().16b
.endm

.macro Q_NETWORK T, t
    QX_\T 0, 1, \t
    QX_\T 2, 3, \t
    QX_\T 4, 5, \t
    QX_\T 6, 7, \t
    QX_\T 8, 9, \t
    QX_\T 10, 11, \t
    QX_\T 12, 13, \t
    QX_\T 14, 15, \t
    QX_\T 0, 2, \t
    QX_\T 4, 6, \t
    QX_\T 8, 10, \t
    QX_\T 12, 14, \t
    QX_\T 1, 3, \t
    QX_\T 5, 7, \t
    QX_\T 9, 11, \t
    QX_\T 13, 15, \t
    QX_\T 0, 4, \t
    QX_\T 8, 12, \t
    QX_\T 1, 5, \t
    QX_\T 9, 13, \t
    QX_\T 2, 6, \t
    QX_\T 10, 14, \t
    QX_\T 3, 7, \t
    QX_\T 11, 15, \t
    QX_\T 0, 8, \t
    QX_\T 1, 9, \t
    QX_\T 2, 10, \t
    QX_\T 3, 11, \t
    QX_\T 4, 12, \t
    QX_\T 5, 13, \t
    QX_\T 6, 14, \t
    QX_\T 7, 15, \t
    QX_\T 5, 10, \t
    QX_\T 6, 9, \t
    QX_\T 3, 12, \t
    QX_\T 13, 14, \t
    QX_\T 7, 11, \t
    QX_\T 1, 2, \t
    QX_\T 4, 8, \t
    QX_\T 1, 4, \t
    QX_\T 7, 13, \t
    QX_\T 2, 8, \t
    QX_\T 11, 14, \t
    QX_\T 5, 6, \t
    QX_\T 9, 10, \t
    QX_\T 2, 4, \t
    QX_\T 11, 13, \t
    QX_\T 3, 8, \t
    QX_\T 7, 12, \t
    QX_\T 6, 8, \t
    QX_\T 10, 12, \t
    QX_\T 3, 5, \t
    QX_\T 7, 9, \t
    QX_\T 3, 4, \t
    QX_\T 5, 6, \t
    QX_\T 7, 8, \t
    QX_\T 9, 10, \t
    QX_\T 11, 12, \t
    QX_\T 6, 7, \t
    QX_\T 8, 9, \t
.endm

// the two halves of eight (four) numbers that rise and then fall, in order: v<x>, v<y>; t and u lost
.macro Q_FINISH T, x, y, t, u
    trn1 v\t\().2d, v\x\().2d, v\y\().2d
    trn2 v\u\().2d, v\x\().2d, v\y\().2d
    QL_\T \x, \y, \t, \u
.ifc \T, i4
    trn1 v\t\().4s, v\x\().4s, v\y\().4s
    trn2 v\u\().4s, v\x\().4s, v\y\().4s
    QL_\T \x, \y, \t, \u
    zip1 v\t\().4s, v\x\().4s, v\y\().4s
    zip2 v\y\().4s, v\x\().4s, v\y\().4s
.else
    zip1 v\t\().2d, v\x\().2d, v\y\().2d
    zip2 v\y\().2d, v\x\().2d, v\y\().2d
.endif
    mov v\x\().16b, v\t\().16b
.endm

// two vectors in order (h0, h1) and two more (n0, n1): the lower half to e, f, the upper to g, i
.macro Q_MEET T, h0, h1, n0, n1, a, b, c, d, e, f, g, i
.ifc \T, i4
    rev64 v\n0\().4s, v\n0\().4s
    rev64 v\n1\().4s, v\n1\().4s
.endif
    ext v\n0\().16b, v\n0\().16b, v\n0\().16b, #8
    ext v\n1\().16b, v\n1\().16b, v\n1\().16b, #8
    QL_\T \a, \c, \h0, \n1
    QL_\T \b, \d, \h1, \n0
    QL_\T \e, \f, \a, \b
    QL_\T \g, \i, \c, \d
    Q_FINISH \T, \e, \f, \a, \b
    Q_FINISH \T, \g, \i, \a, \b
.endm

// x<to> is x<a> when the number at [<a>, #off] is not larger than the one at [<b>, #off]; x12 then 1
.macro Q_SMALLER T, off
.ifc \T, i4
    ldr w9, [x3, #\off]
    ldr w10, [x4, #\off]
    cmp w9, w10
    csel x11, x3, x4, le
    cset x12, le
.endif
.ifc \T, i8
    ldr x9, [x3, #\off]
    ldr x10, [x4, #\off]
    cmp x9, x10
    csel x11, x3, x4, le
    cset x12, le
.endif
.ifc \T, f8
    ldr d16, [x3, #\off]
    ldr d17, [x4, #\off]
    fcmp d16, d17
    csel x11, x3, x4, ls
    cset x12, ls
.endif
.endm
.macro Q_LARGER T, size
.ifc \T, i4
    ldur w9, [x5, #-\size]
    ldur w10, [x6, #-\size]
    cmp w9, w10
    csel x11, x5, x6, gt
    cset x12, gt
.endif
.ifc \T, i8
    ldur x9, [x5, #-\size]
    ldur x10, [x6, #-\size]
    cmp x9, x10
    csel x11, x5, x6, gt
    cset x12, gt
.endif
.ifc \T, f8
    ldur d16, [x5, #-\size]
    ldur d17, [x6, #-\size]
    fcmp d16, d17
    csel x11, x5, x6, gt
    cset x12, gt
.endif
.endm

.macro Q_SORT T, size, shift, V, lanes
// Lq_merge(x0 to, x1 two runs, one after the other, x2 bytes of one: 64 or more)
    .p2align 4
Lq_merge_\T:
    mov x3, x1
    add x4, x1, x2
    mov x5, x4
    add x6, x4, x2
    add x8, x0, x2, lsl #1
    lsr x7, x2, #5                  // steps of 32 bytes
    ldp q0, q1, [x3], #32
    ldp q2, q3, [x4], #32
    ldp q4, q5, [x5, #-32]!
    ldp q6, q7, [x6, #-32]!
    b 2f
    .p2align 4
1:  Q_SMALLER \T, 0
    ldp q2, q3, [x11]
    add x3, x3, x12, lsl #5
    eor x12, x12, #1
    add x4, x4, x12, lsl #5
    Q_LARGER \T, \size
    ldp q6, q7, [x11, #-32]
    sub x5, x5, x12, lsl #5
    eor x12, x12, #1
    sub x6, x6, x12, lsl #5
2:  Q_MEET \T, 0, 1, 2, 3, 16, 17, 18, 19, 20, 21, 22, 23
    stp q20, q21, [x0], #32
    mov v0.16b, v22.16b
    mov v1.16b, v23.16b
    Q_MEET \T, 4, 5, 6, 7, 24, 25, 26, 27, 28, 29, 30, 2
    stp q30, q2, [x8, #-32]!
    mov v4.16b, v28.16b
    mov v5.16b, v29.16b
    subs x7, x7, #1
    b.ne 1b
    ret

// pk_q_sort_<kind>(x0 p, x1 how many, x2 room for twice as many numbers, as x3 says, x3 bytes of one
// half of it: the next whole block of 256 bytes and a power of 2)
    .globl _pk_q_sort_\T
    .p2align 4
_pk_q_sort_\T:
    cbnz x1, 1f
    ret
1:  stp x29, x30, [sp, #-144]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    str x25, [sp, #64]
    stp d8, d9, [sp, #80]
    stp d10, d11, [sp, #96]
    stp d12, d13, [sp, #112]
    stp d14, d15, [sp, #128]
    mov x19, x0
    lsl x20, x1, #\shift            // bytes
    mov x21, x2                     // the runs now
    add x22, x2, x3                 // where they go next
    add x23, x20, #255
    and x23, x23, #-256             // bytes with the last block filled
    add x10, x21, x23
    sub x9, x10, #256               // the last block is filled up with the largest number there is
.ifc \T, i4
    mvni v0.4s, #0x80, lsl #24
.endif
.ifc \T, i8
    mov x11, #0x7fffffffffffffff
    dup v0.2d, x11
.endif
.ifc \T, f8
    mov x11, #0x7ff0000000000000
    dup v0.2d, x11
.endif
    .irp at, 0, 32, 64, 96, 128, 160, 192, 224
    stp q0, q0, [x9, #\at]
    .endr
    mov x0, x21
    mov x1, x19
    mov x2, x20
    bl _memcpy
    add x10, x21, x23
2:  mov x9, x21
3:  ldp q0, q1, [x9]                // a block: down the columns
    ldp q2, q3, [x9, #32]
    ldp q4, q5, [x9, #64]
    ldp q6, q7, [x9, #96]
    ldp q8, q9, [x9, #128]
    ldp q10, q11, [x9, #160]
    ldp q12, q13, [x9, #192]
    ldp q14, q15, [x9, #224]
    Q_NETWORK \T, 16
.if \size == 4
    Q_RUNS_4 0, 1, 2, 3, 0
    Q_RUNS_4 4, 5, 6, 7, 16
    Q_RUNS_4 8, 9, 10, 11, 32
    Q_RUNS_4 12, 13, 14, 15, 48
.else
    Q_RUNS_2 0, 1, 0
    Q_RUNS_2 2, 3, 16
    Q_RUNS_2 4, 5, 32
    Q_RUNS_2 6, 7, 48
    Q_RUNS_2 8, 9, 64
    Q_RUNS_2 10, 11, 80
    Q_RUNS_2 12, 13, 96
    Q_RUNS_2 14, 15, 112
.endif
    add x9, x9, #256
    cmp x9, x10
    b.lo 3b
    mov x24, #16 * \size            // bytes of a run
4:  cmp x24, x23
    b.hs 8f
    mov x25, #0                     // pair after pair
5:  add x9, x25, x24
    cmp x9, x23
    b.hs 6f
    add x0, x22, x25
    add x1, x21, x25
    mov x2, x24
    bl Lq_merge_\T
    add x25, x25, x24, lsl #1
    cmp x25, x23
    b.lo 5b
    b 7f
6:  add x0, x22, x25                // a run without another: as it is, and filled up behind
    add x1, x21, x25
    mov x2, x24
    bl _memcpy
    add x0, x22, x25
    add x0, x0, x24
.ifc \T, i4
    mvni v0.4s, #0x80, lsl #24
.endif
.ifc \T, i8
    mov x9, #0x7fffffffffffffff
    dup v0.2d, x9
.endif
.ifc \T, f8
    mov x9, #0x7ff0000000000000
    dup v0.2d, x9
.endif
    mov x9, x24
61: stp q0, q0, [x0], #32
    subs x9, x9, #32
    b.ne 61b
7:  mov x9, x21
    mov x21, x22
    mov x22, x9
    lsl x24, x24, #1
    b 4b
8:  mov x0, x19
    mov x1, x21
    mov x2, x20
    bl _memcpy
    ldp d14, d15, [sp, #128]
    ldp d12, d13, [sp, #112]
    ldp d10, d11, [sp, #96]
    ldp d8, d9, [sp, #80]
    ldr x25, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #144
    ret
.endm
// four (two) of the columns' vectors turned over, each lane to a run of its own
.macro Q_RUNS_4 a, b, c, d, at
    zip1 v16.4s, v\a\().4s, v\c\().4s
    zip2 v17.4s, v\a\().4s, v\c\().4s
    zip1 v18.4s, v\b\().4s, v\d\().4s
    zip2 v19.4s, v\b\().4s, v\d\().4s
    zip1 v20.4s, v16.4s, v18.4s
    zip2 v21.4s, v16.4s, v18.4s
    zip1 v22.4s, v17.4s, v19.4s
    zip2 v23.4s, v17.4s, v19.4s
    str q20, [x9, #\at]
    str q21, [x9, #\at + 64]
    str q22, [x9, #\at + 128]
    str q23, [x9, #\at + 192]
.endm
.macro Q_RUNS_2 a, b, at
    zip1 v16.2d, v\a\().2d, v\b\().2d
    zip2 v17.2d, v\a\().2d, v\b\().2d
    str q16, [x9, #\at]
    str q17, [x9, #\at + 128]
.endm
    Q_SORT i4, 4, 2, 4s, 4
    Q_SORT i8, 8, 3, 2d, 2
    Q_SORT f8, 8, 3, 2d, 2

// Numbers as whole numbers that order the way they do, and back, where they are. What is not a number
// comes after all others and loses its sign.
// pk_q_keys_f4(x0 p, x1 n), pk_q_unkeys_f4; pk_q_flip4: the highest bit turned over
.macro Q_KEY_F4 a, t
    fcmeq v5.4s, v\a\().4s, v\a\().4s
    sshr v\t\().4s, v\a\().4s, #31
    ushr v\t\().4s, v\t\().4s, #1
    eor v\a\().16b, v\a\().16b, v\t\().16b
    bif v\a\().16b, v6.16b, v5.16b
.endm
    .globl _pk_q_keys_f4
    .p2align 4
_pk_q_keys_f4:
    mvni v6.4s, #0x80, lsl #24      // the largest whole number
    subs x1, x1, #8
    b.lo 2f
1:  ldp q0, q1, [x0]
    Q_KEY_F4 0, 2
    Q_KEY_F4 1, 3
    stp q0, q1, [x0], #32
    subs x1, x1, #8
    b.hs 1b
2:  adds x1, x1, #8
    b.eq 9f
3:  ldr s0, [x0]
    Q_KEY_F4 0, 2
    str s0, [x0], #4
    subs x1, x1, #1
    b.ne 3b
9:  ret
    .globl _pk_q_unkeys_f4
    .p2align 4
_pk_q_unkeys_f4:
    subs x1, x1, #8
    b.lo 2f
1:  ldp q0, q1, [x0]
    sshr v2.4s, v0.4s, #31
    sshr v3.4s, v1.4s, #31
    ushr v2.4s, v2.4s, #1
    ushr v3.4s, v3.4s, #1
    eor v0.16b, v0.16b, v2.16b
    eor v1.16b, v1.16b, v3.16b
    stp q0, q1, [x0], #32
    subs x1, x1, #8
    b.hs 1b
2:  adds x1, x1, #8
    b.eq 9f
3:  ldr s0, [x0]
    sshr v2.4s, v0.4s, #31
    ushr v2.4s, v2.4s, #1
    eor v0.16b, v0.16b, v2.16b
    str s0, [x0], #4
    subs x1, x1, #1
    b.ne 3b
9:  ret
    .globl _pk_q_flip4
    .p2align 4
_pk_q_flip4:
    movi v7.4s, #0x80, lsl #24
    subs x1, x1, #8
    b.lo 2f
1:  ldp q0, q1, [x0]
    eor v0.16b, v0.16b, v7.16b
    eor v1.16b, v1.16b, v7.16b
    stp q0, q1, [x0], #32
    subs x1, x1, #8
    b.hs 1b
2:  adds x1, x1, #8
    b.eq 9f
3:  ldr w9, [x0]
    eor w9, w9, #0x80000000
    str w9, [x0], #4
    subs x1, x1, #1
    b.ne 3b
9:  ret

// pk_q_nans_last_f8(x0 p, x1 n) -> how many are numbers: those first, then what is not a number,
// without its sign
    .globl _pk_q_nans_last_f8
    .p2align 4
_pk_q_nans_last_f8:
    mov x9, x0
    mov x10, x1
    movi v5.16b, #0xff
    subs x10, x10, #8
    b.lo 2f
1:  ldp q0, q1, [x9], #32
    ldp q2, q3, [x9], #32
    fcmeq v0.2d, v0.2d, v0.2d
    fcmeq v1.2d, v1.2d, v1.2d
    fcmeq v2.2d, v2.2d, v2.2d
    fcmeq v3.2d, v3.2d, v3.2d
    and v0.16b, v0.16b, v1.16b
    and v2.16b, v2.16b, v3.16b
    and v5.16b, v5.16b, v0.16b
    and v5.16b, v5.16b, v2.16b
    subs x10, x10, #8
    b.hs 1b
2:  uminp v5.4s, v5.4s, v5.4s
    fmov x11, d5
    cmn x11, #1
    b.ne 4f
    adds x10, x10, #8
    b.eq 8f
3:  ldr d0, [x9], #8
    fcmp d0, d0
    b.vs 4f
    subs x10, x10, #1
    b.ne 3b
8:  mov x0, x1
    ret
4:  mov x9, x0                      // there are some: each goes to the end, the last takes its place
    mov x10, x1
5:  cbz x10, 7f
    ldr d0, [x9]
    fcmp d0, d0
    b.vc 6f
    sub x10, x10, #1
    ldr d1, [x0, x10, lsl #3]
    fabs d0, d0
    str d1, [x9]
    str d0, [x0, x10, lsl #3]
    sub x11, x9, x0
    cmp x10, x11, lsr #3
    b.hi 5b
    b 7f
6:  add x9, x9, #8
    sub x11, x9, x0
    cmp x10, x11, lsr #3
    b.hi 5b
7:  mov x0, x10
    ret

// By digits of 8 bits, for many 32-bit numbers (unsigned). pk_q_counts4(x0 p, x1 n, x2 counts): four
// tables of 256 32-bit counts. pk_q_scatter4(x0 to, x1 from, x2 n, x3 where each goes, x4 shift)
    .globl _pk_q_counts4
    .p2align 4
_pk_q_counts4:
    cbz x1, 9f
    add x3, x2, #1024
    add x4, x2, #2048
    add x5, x2, #3072
1:  ldr w6, [x0], #4
    and x7, x6, #255
    ubfx x8, x6, #8, #8
    ubfx x9, x6, #16, #8
    lsr x10, x6, #24
    ldr w11, [x2, x7, lsl #2]
    ldr w12, [x3, x8, lsl #2]
    ldr w13, [x4, x9, lsl #2]
    ldr w14, [x5, x10, lsl #2]
    add w11, w11, #1
    add w12, w12, #1
    add w13, w13, #1
    add w14, w14, #1
    str w11, [x2, x7, lsl #2]
    str w12, [x3, x8, lsl #2]
    str w13, [x4, x9, lsl #2]
    str w14, [x5, x10, lsl #2]
    subs x1, x1, #1
    b.ne 1b
9:  ret
    .globl _pk_q_scatter4
    .p2align 4
_pk_q_scatter4:
    subs x2, x2, #4
    b.lo 2f
1:  ldp w5, w6, [x1]
    ldp w7, w8, [x1, #8]
    add x1, x1, #16
    .irp r, 5, 6, 7, 8
    lsr w9, w\r, w4
    and x9, x9, #255
    ldr w10, [x3, x9, lsl #2]
    add w11, w10, #1
    str w11, [x3, x9, lsl #2]
    str w\r, [x0, x10, lsl #2]
    .endr
    subs x2, x2, #4
    b.hs 1b
2:  adds x2, x2, #4
    b.eq 9f
3:  ldr w5, [x1], #4
    lsr w9, w5, w4
    and x9, x9, #255
    ldr w10, [x3, x9, lsl #2]
    add w11, w10, #1
    str w11, [x3, x9, lsl #2]
    str w5, [x0, x10, lsl #2]
    subs x2, x2, #1
    b.ne 3b
9:  ret
// pk_q_digits4(x0 p, x1 n, x2 other, x3 counts): all of that; 32-bit numbers from 0 in order at p
    .globl _pk_q_digits4
    .p2align 4
_pk_q_digits4:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x0
    mov x22, x2
    mov x23, x3
    mov x0, x3
    mov x1, #4096
    bl _bzero
    mov x0, x19
    mov x1, x20
    mov x2, x23
    bl _pk_q_counts4
    mov x24, #0                     // the shift
1:  mov x9, #0
    mov w10, #0
2:  ldr w11, [x23, x9, lsl #2]
    cmp w11, w20
    b.eq 4f                         // all alike in this digit
    str w10, [x23, x9, lsl #2]
    add w10, w10, w11
    add x9, x9, #1
    cmp x9, #256
    b.ne 2b
    mov x0, x22
    mov x1, x21
    mov x2, x20
    mov x3, x23
    mov x4, x24
    bl _pk_q_scatter4
    mov x9, x21
    mov x21, x22
    mov x22, x9
4:  add x23, x23, #1024
    add x24, x24, #8
    cmp x24, #32
    b.ne 1b
    cmp x21, x19
    b.eq 5f
    mov x0, x19
    mov x1, x21
    lsl x2, x20, #2
    bl _memcpy
5:  ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// pk_q_sort_<1|2>(x0 p, x1 n, x2 counts, x3 what is turned over to make them order from 0): numbers of
// a byte, or two, by counting how often each comes; counts has 256 or 65536 32-bit ones
    .globl _pk_q_sort_1
    .p2align 4
_pk_q_sort_1:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    str x23, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x23, x3
    mov x0, x2
    mov x1, #4096                   // four tables: equal neighbours do not wait for each other
    bl _bzero
    mov x9, x19
    mov x10, x20
    add x3, x21, #1024
    add x4, x21, #2048
    add x5, x21, #3072
    subs x10, x10, #4
    b.lo 2f
1:  ldrb w11, [x9]
    ldrb w12, [x9, #1]
    ldrb w13, [x9, #2]
    ldrb w14, [x9, #3]
    add x9, x9, #4
    ldr w6, [x21, x11, lsl #2]
    ldr w7, [x3, x12, lsl #2]
    add w6, w6, #1
    add w7, w7, #1
    str w6, [x21, x11, lsl #2]
    str w7, [x3, x12, lsl #2]
    ldr w6, [x4, x13, lsl #2]
    ldr w7, [x5, x14, lsl #2]
    add w6, w6, #1
    add w7, w7, #1
    str w6, [x4, x13, lsl #2]
    str w7, [x5, x14, lsl #2]
    subs x10, x10, #4
    b.hs 1b
2:  adds x10, x10, #4
    b.eq 4f
3:  ldrb w11, [x9], #1
    ldr w6, [x21, x11, lsl #2]
    add w6, w6, #1
    str w6, [x21, x11, lsl #2]
    subs x10, x10, #1
    b.ne 3b
4:  mov x22, #0                     // the value, as it orders
5:  eor x1, x22, x23
    ldr w2, [x21, x1, lsl #2]
    add x9, x21, x1, lsl #2
    ldr w3, [x9, #1024]
    add w2, w2, w3
    ldr w3, [x9, #2048]
    add w2, w2, w3
    ldr w3, [x9, #3072]
    add w2, w2, w3
    cbz w2, 6f
    mov x0, x19
    add x19, x19, x2
    bl _memset
6:  add x22, x22, #1
    cmp x22, #256
    b.ne 5b
    ldr x23, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
    .globl _pk_q_sort_2
    .p2align 4
_pk_q_sort_2:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    str x23, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x23, x3
    mov x0, x2
    mov x1, #0x40000
    bl _bzero
    mov x9, x19
    cbz x20, 9f
1:  ldrh w11, [x9], #2
    ldr w6, [x21, x11, lsl #2]
    add w6, w6, #1
    str w6, [x21, x11, lsl #2]
    subs x20, x20, #1
    b.ne 1b
    mov x22, #0
5:  eor x1, x22, x23
    ldr w2, [x21, x1, lsl #2]
    cbz w2, 6f
    dup v0.8h, w1
51: subs w2, w2, #8
    b.lo 52f
    str q0, [x19], #16
    b 51b
52: adds w2, w2, #8
    b.eq 6f
53: strh w1, [x19], #2
    subs w2, w2, #1
    b.ne 53b
6:  add x22, x22, #1
    cmp x22, #0x10000
    b.ne 5b
9:  ldr x23, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// Places in order, by way of whole numbers that hold the key above and the place below.
// pk_q_pack(x0 to, x1 keys, x2 n, x3 the smallest key, x4 how many low bits of the distance from it to
// drop, x5 bits of a place), pk_q_unpack(x0 places, x1 from, x2 n, x3 bits of a place)
    .globl _pk_q_pack
    .p2align 4
_pk_q_pack:
    cbz x2, 9f
    neg x9, x4
    dup v4.2d, x3
    dup v5.2d, x9
    dup v6.2d, x5
    mov x9, #0x8000000000000000
    dup v7.2d, x9
    movi v16.2d, #0                 // places
    mov x9, #1
    mov v16.d[1], x9
    mov x9, #2
    dup v17.2d, x9
1:  ldr q0, [x1], #16               // (there is room for one more on both sides)
    sub v0.2d, v0.2d, v4.2d
    ushl v0.2d, v0.2d, v5.2d
    ushl v0.2d, v0.2d, v6.2d
    orr v0.16b, v0.16b, v16.16b
    eor v0.16b, v0.16b, v7.16b
    add v16.2d, v16.2d, v17.2d
    str q0, [x0], #16
    subs x2, x2, #2
    b.hi 1b
9:  ret
    .globl _pk_q_unpack
    .p2align 4
_pk_q_unpack:
    cbz x2, 9f
    mov x9, #-1
    lsl x9, x9, x3
    dup v7.2d, x9
    subs x2, x2, #2
    b.lo 2f
1:  ldr q0, [x1], #16
    bic v0.16b, v0.16b, v7.16b
    str q0, [x0], #16
    subs x2, x2, #2
    b.hs 1b
2:  tbz x2, #0, 9f                  // an odd one: not a place further, which may be another row's
    ldr d0, [x1]
    bic v0.16b, v0.16b, v7.16b
    str d0, [x0]
9:  ret

// pk_q_settle(x0 places, x1 packed, x2 n, x3 keys, x4 bits of a place) -> 0 when done: numbers whose
// keys were alike but for the bits that were dropped are put in order, each moved back past those
// with a larger key. 1 when there are too many of them for that.
    .globl _pk_q_settle
    .p2align 4
_pk_q_settle:
    mov x9, #1
    lsl x17, x2, #3                 // so many moves at most
1:  cmp x9, x2
    b.hs 8f
    ldr x10, [x1, x9, lsl #3]
    sub x11, x9, #1
    ldr x12, [x1, x11, lsl #3]
    eor x13, x10, x12
    lsr x13, x13, x4
    cbnz x13, 5f
    ldr x10, [x0, x9, lsl #3]       // the same above: what do the whole keys say?
    ldr x14, [x3, x10, lsl #3]
    mov x13, x9
2:  ldr x12, [x0, x11, lsl #3]
    ldr x15, [x3, x12, lsl #3]
    cmp x15, x14
    b.le 3f
    str x12, [x0, x13, lsl #3]
    mov x13, x11
    subs x17, x17, #1
    b.eq 7f
    sub x11, x11, #1
    cbnz x13, 2b
3:  str x10, [x0, x13, lsl #3]
5:  add x9, x9, #1
    b 1b
7:  mov x0, #1
    ret
8:  mov x0, #0
    ret

// ---- random numbers ------------------------------------------------------------------------------
// The bit generators behind numpy.random, and what is drawn from them, number for number as _rng.py
// has it (which says where each rule comes from). A generator's state is
//     +0 which one: 1 PCG64, 2 PCG64DXSM, 3 MT19937
//     +8 whether half of a 64-bit draw is kept back, +16 that half
//     PCG:      +24 the state, +40 the increment, 128 bits each, the low half first
//     MT19937:  +24 how many of its words are used, +32 the 624 words, 32 bits each

.macro Q_WORD x, a, b, c, d
    movz \x, #\d
    movk \x, #\c, lsl #16
    movk \x, #\b, lsl #32
    movk \x, #\a, lsl #48
.endm
// (<hi>:<lo>) = (<hi>:<lo>) * (<ah>:<al>) + (<ch>:<cl>); t1 and t2 lost
.macro Q_LCG lo, hi, al, ah, cl, ch, t1, t2
    umulh \t1, \lo, \al
    madd \t1, \lo, \ah, \t1
    madd \t1, \hi, \al, \t1
    mul \t2, \lo, \al
    adds \lo, \t2, \cl
    adc \hi, \t1, \ch
.endm
// MT19937: v<a> = the next words for v<a>, the ones after them v<b>, and those far off v<c>
.macro Q_TWIST a, b, c
    and v\a\().16b, v\a\().16b, v7.16b
    bic v3.16b, v\b\().16b, v7.16b
    orr v\a\().16b, v\a\().16b, v3.16b
    shl v3.4s, v\b\().4s, #31         // the lowest bit: the same in both
    sshr v3.4s, v3.4s, #31
    and v3.16b, v3.16b, v6.16b
    ushr v\a\().4s, v\a\().4s, #1
    eor v\a\().16b, v\a\().16b, v3.16b
    eor v\a\().16b, v\a\().16b, v\c\().16b
.endm
.macro Q_TWIST_ONE                  // the same for w7, w8 and w11, to w11
    and w7, w7, #0x80000000
    and w12, w8, #0x7fffffff
    orr w7, w7, w12
    tst w8, #1
    csel w12, w9, wzr, ne
    eor w11, w11, w12
    eor w11, w11, w7, lsr #1
.endm
.macro Q_TEMPER a, t
    ushr v\t\().4s, v\a\().4s, #11
    eor v\a\().16b, v\a\().16b, v\t\().16b
    shl v\t\().4s, v\a\().4s, #7
    and v\t\().16b, v\t\().16b, v4.16b
    eor v\a\().16b, v\a\().16b, v\t\().16b
    shl v\t\().4s, v\a\().4s, #15
    and v\t\().16b, v\t\().16b, v5.16b
    eor v\a\().16b, v\a\().16b, v\t\().16b
    ushr v\t\().4s, v\a\().4s, #18
    eor v\a\().16b, v\a\().16b, v\t\().16b
.endm

// Lq_words(x0 state, x1 to, x2 how many): the generator's next 64-bit draws. Keeps x19 and on.
    .p2align 4
Lq_words:
    ldr x3, [x0]
    cmp x3, #2
    b.eq Lq_words_dxsm
    b.hi Lq_words_mt
    ldp x3, x4, [x0, #24]           // the state
    ldp x5, x6, [x0, #40]           // the increment
    Q_WORD x7, 0x4385, 0xdf64, 0x9fcc, 0xf645
    Q_WORD x8, 0x2360, 0xed05, 0x1fc6, 0x5da4
    cmp x2, #12
    b.lo 5f
    stp x19, x20, [sp, #-64]!       // four streams side by side, each four steps at a time
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    Q_LCG x3, x4, x7, x8, x5, x6, x15, x16
    mov x9, x3
    mov x10, x4
    Q_LCG x9, x10, x7, x8, x5, x6, x15, x16
    mov x11, x9
    mov x12, x10
    Q_LCG x11, x12, x7, x8, x5, x6, x15, x16
    mov x13, x11
    mov x14, x12
    Q_LCG x13, x14, x7, x8, x5, x6, x15, x16
    // four steps at once: times A**4, plus the increment times (A**3 + A**2 + A + 1)
    Q_WORD x19, 0x817f, 0xa187, 0xadef, 0xba1c
    Q_WORD x20, 0x610e, 0x11a1, 0x4b07, 0xe063
    mov x21, x5
    mov x22, x6
    Q_LCG x21, x22, x19, x20, xzr, xzr, x15, x16
    Q_WORD x19, 0xd194, 0xdfbe, 0x42d4, 0x5771
    Q_WORD x20, 0xf4dd, 0x4173, 0x27db, 0x7a9b
    sub x2, x2, #4
1:  eor x23, x4, x3
    lsr x15, x4, #58
    ror x23, x23, x15
    eor x24, x10, x9
    lsr x16, x10, #58
    ror x24, x24, x16
    eor x25, x12, x11
    lsr x15, x12, #58
    ror x25, x25, x15
    eor x26, x14, x13
    lsr x16, x14, #58
    ror x26, x26, x16
    stp x23, x24, [x1]
    stp x25, x26, [x1, #16]
    add x1, x1, #32
    subs x2, x2, #4
    b.lo 2f
    Q_LCG x3, x4, x19, x20, x21, x22, x15, x16
    Q_LCG x9, x10, x19, x20, x21, x22, x17, x23
    Q_LCG x11, x12, x19, x20, x21, x22, x15, x16
    Q_LCG x13, x14, x19, x20, x21, x22, x17, x23
    b 1b
2:  add x2, x2, #4
    mov x3, x13                     // the last of them is where the stream stands
    mov x4, x14
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #64
5:  cbz x2, 7f
6:  Q_LCG x3, x4, x7, x8, x5, x6, x15, x16
    eor x9, x4, x3
    lsr x10, x4, #58
    ror x9, x9, x10
    str x9, [x1], #8
    subs x2, x2, #1
    b.ne 6b
7:  stp x3, x4, [x0, #24]
    ret

Lq_words_dxsm:
    cbz x2, 9f
    ldp x3, x4, [x0, #24]
    ldp x5, x6, [x0, #40]
    Q_WORD x7, 0xda94, 0x2042, 0xe4dd, 0x58b5
1:  orr x9, x3, #1                  // from the state before the step
    eor x10, x4, x4, lsr #32
    mul x10, x10, x7
    eor x10, x10, x10, lsr #48
    mul x9, x10, x9
    str x9, [x1], #8
    Q_LCG x3, x4, x7, xzr, x5, x6, x15, x16
    subs x2, x2, #1
    b.ne 1b
    stp x3, x4, [x0, #24]
9:  ret

Lq_words_mt:                        // two draws of 32 bits each, the first on top
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov x19, x1
    mov x20, x2
    lsl x2, x2, #1
    bl Lq_twister
    subs x20, x20, #4
    b.lo 2f
1:  ldp q0, q1, [x19]
    rev64 v0.4s, v0.4s
    rev64 v1.4s, v1.4s
    stp q0, q1, [x19], #32
    subs x20, x20, #4
    b.hs 1b
2:  adds x20, x20, #4
    b.eq 4f
3:  ldr x9, [x19]
    ror x9, x9, #32
    str x9, [x19], #8
    subs x20, x20, #1
    b.ne 3b
4:  ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// Lq_twister(x0 state, x1 to, x2 how many): 32-bit draws of MT19937
    .p2align 4
Lq_twister:
    ldr x3, [x0, #24]
    add x4, x0, #32                 // the words
    movz w9, #0x5680
    movk w9, #0x9d2c, lsl #16
    dup v4.4s, w9
    mov w9, #0xefc60000
    dup v5.4s, w9
1:  cbz x2, 9f
    cmp x3, #624
    b.ne 2f
    // all used: the words are turned into the next 624
    movz w9, #0xb0df
    movk w9, #0x9908, lsl #16
    dup v6.4s, w9
    movi v7.4s, #0x80, lsl #24      // the top bit
    mov x5, x4
    mov x6, #56                     // 224 words that take the one 397 places on, then 3 more
21: ldr q0, [x5]
    ldur q1, [x5, #4]
    add x7, x5, #1588
    ldr q2, [x7]
    Q_TWIST 0, 1, 2
    str q0, [x5], #16
    subs x6, x6, #1
    b.ne 21b
    .rept 3
    ldp w7, w8, [x5]
    ldr w11, [x5, #1588]
    Q_TWIST_ONE
    str w11, [x5], #4
    .endr
    mov x6, #99                     // 396 that take the new one 227 places back, and the last
22: ldr q0, [x5]
    ldur q1, [x5, #4]
    sub x7, x5, #908
    ldr q2, [x7]
    Q_TWIST 0, 1, 2
    str q0, [x5], #16
    subs x6, x6, #1
    b.ne 22b
    ldr w8, [x4]
    sub x7, x5, #908
    ldr w11, [x7]
    ldr w7, [x5]
    Q_TWIST_ONE
    str w11, [x5]
    mov x3, #0
2:  mov x5, #624                    // as many as are left of these, or are wanted
    sub x5, x5, x3
    cmp x5, x2
    csel x5, x5, x2, lo
    add x6, x4, x3, lsl #2
    add x3, x3, x5
    sub x2, x2, x5
    subs x5, x5, #4
    b.lo 4f
3:  ldr q0, [x6], #16
    Q_TEMPER 0, 1
    str q0, [x1], #16
    subs x5, x5, #4
    b.hs 3b
4:  adds x5, x5, #4
    b.eq 1b
5:  ldr s0, [x6], #4
    Q_TEMPER 0, 1
    str s0, [x1], #4
    subs x5, x5, #1
    b.ne 5b
    b 1b
9:  str x3, [x0, #24]
    ret

// pk_q_words(state, to, how many)
    .globl _pk_q_words
    .p2align 2
_pk_q_words:
    b Lq_words

// pk_q_words32(x0 state, x1 to, x2 how many): draws of 32 bits: the low half of a 64-bit one, then the
// high one, which is kept for the next that asks. (MT19937 draws 32 bits at a time.)
    .globl _pk_q_words32
    .p2align 4
_pk_q_words32:
    ldr x3, [x0]
    cmp x3, #3
    b.eq Lq_twister
    cbz x2, 9f
    ldr x3, [x0, #8]
    cbz x3, 1f
    ldr x3, [x0, #16]
    str xzr, [x0, #8]
    str w3, [x1], #4
    sub x2, x2, #1
1:  stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    lsr x2, x2, #1
    bl Lq_words                     // (this machine keeps the low half first)
    cbz x21, 2f
    tbnz x21, #0, 11f
    add x4, x20, x21, lsl #2        // the half used last stays in the state, as NumPy leaves it
    ldur w3, [x4, #-4]
    str x3, [x19, #16]
    b 2f
11:
    mov x0, x19
    add x1, x29, #40
    mov x2, #1
    bl Lq_words
    ldr x3, [x29, #40]
    and x4, x21, #-2
    str w3, [x20, x4, lsl #2]
    lsr x3, x3, #32
    mov x4, #1
    stp x4, x3, [x19, #8]
2:  ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
9:  ret

// pk_q_doubles(x0 state, x1 to, x2 how many): floats from 0 up to 1, from 53 bits of a draw each
    .globl _pk_q_doubles
    .p2align 4
_pk_q_doubles:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    str x23, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    ldr x23, [x0]
1:  cbz x21, 9f
    mov x22, #512                   // the draws where the floats go, so many at a time, then in place
    cmp x21, x22
    csel x22, x21, x22, lo
    sub x21, x21, x22
    mov x0, x19
    mov x1, x20
    mov x2, x22
    cmp x23, #3
    b.eq 5f
    bl Lq_words
    mov x9, #0x3ca0000000000000     // 2**-53
    dup v7.2d, x9
    subs x22, x22, #8
    b.lo 3f
2:  ldp q0, q1, [x20]
    ldp q2, q3, [x20, #32]
    ushr v0.2d, v0.2d, #11
    ushr v1.2d, v1.2d, #11
    ushr v2.2d, v2.2d, #11
    ushr v3.2d, v3.2d, #11
    ucvtf v0.2d, v0.2d
    ucvtf v1.2d, v1.2d
    ucvtf v2.2d, v2.2d
    ucvtf v3.2d, v3.2d
    fmul v0.2d, v0.2d, v7.2d
    fmul v1.2d, v1.2d, v7.2d
    fmul v2.2d, v2.2d, v7.2d
    fmul v3.2d, v3.2d, v7.2d
    stp q0, q1, [x20]
    stp q2, q3, [x20, #32]
    add x20, x20, #64
    subs x22, x22, #8
    b.hs 2b
3:  adds x22, x22, #8
    b.eq 1b
4:  ldr x9, [x20]
    lsr x9, x9, #11
    ucvtf d0, x9
    fmul d0, d0, d7
    str d0, [x20], #8
    subs x22, x22, #1
    b.ne 4b
    b 1b
5:  lsl x2, x2, #1                  // MT19937: 27 bits of one draw and 26 of the next
    bl Lq_twister
    mov x9, #0x3ca0000000000000
    dup v7.2d, x9
6:  ldp w9, w10, [x20]
    lsr w9, w9, #5
    lsr w10, w10, #6
    add x9, x10, x9, lsl #26
    ucvtf d0, x9
    fmul d0, d0, d7
    str d0, [x20], #8
    subs x22, x22, #1
    b.ne 6b
    b 1b
9:  ldr x23, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// pk_q_floats(x0 p, x1 how many): draws of 32 bits, where they are, as float32 from 0 up to 1
    .globl _pk_q_floats
    .p2align 4
_pk_q_floats:
    mov w9, #0x33800000             // 2**-24
    dup v7.4s, w9
    subs x1, x1, #8
    b.lo 2f
1:  ldp q0, q1, [x0]
    ushr v0.4s, v0.4s, #8
    ushr v1.4s, v1.4s, #8
    ucvtf v0.4s, v0.4s
    ucvtf v1.4s, v1.4s
    fmul v0.4s, v0.4s, v7.4s
    fmul v1.4s, v1.4s, v7.4s
    stp q0, q1, [x0], #32
    subs x1, x1, #8
    b.hs 1b
2:  adds x1, x1, #8
    b.eq 9f
3:  ldr s0, [x0]
    ushr v0.2s, v0.2s, #8
    ucvtf s0, s0
    fmul s0, s0, s7
    str s0, [x0], #4
    subs x1, x1, #1
    b.ne 3b
9:  ret

// pk_q_pcg_jump(x0 state, x1 how many): the state of PCG64 moved on by so many 64-bit draws
    .globl _pk_q_pcg_jump
    .p2align 4
_pk_q_pcg_jump:
    ldp x2, x3, [x0, #24]
    ldp x4, x5, [x0, #40]           // the increment of 1, 2, 4 ... steps
    Q_WORD x6, 0x4385, 0xdf64, 0x9fcc, 0xf645
    Q_WORD x7, 0x2360, 0xed05, 0x1fc6, 0x5da4
1:  cbz x1, 9f
    tbz x1, #0, 2f
    Q_LCG x2, x3, x6, x7, x4, x5, x15, x16
2:  mov x8, x4                      // twice the steps: (a, c) becomes (a * a, a * c + c)
    mov x9, x5
    Q_LCG x4, x5, x6, x7, x8, x9, x15, x16
    mov x10, x6
    mov x11, x7
    Q_LCG x6, x7, x10, x11, xzr, xzr, x15, x16
    lsr x1, x1, #1
    b 1b
9:  stp x2, x3, [x0, #24]
    ret

// Draws are taken from a buffer of 256. It is filled with as many as there are numbers still to make,
// at most: each number takes one draw at least, so none is ever left over.
//     x19 state, x20 to, x21 numbers still to make, x22 tables, x23 the next draw, x24 the end of them
    .p2align 4
Lq_next:                            // the next draw, to x9
    cmp x23, x24
    b.ne 1f
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    mov x2, #256
    cmp x21, x2
    csel x2, x21, x2, lo
    ldr x1, [x22, #6232]            // the buffer
    mov x23, x1
    add x24, x1, x2, lsl #3
    mov x0, x19
    bl Lq_words
    ldp x29, x30, [sp], #16
1:  ldr x9, [x23], #8
    ret
Lq_next_double:                     // ... as a float from 0 up to 1, to d0
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    bl Lq_next
    ldr x10, [x19]
    lsr x11, x9, #11
    ubfx x12, x9, #6, #26           // MT19937: 27 bits of the upper half and 26 of the lower
    lsr x9, x9, #37
    orr x12, x12, x9, lsl #26
    cmp x10, #3
    csel x9, x12, x11, eq
    ucvtf d0, x9
    mov x9, #0x3ca0000000000000
    fmov d1, x9
    fmul d0, d0, d1
    ldp x29, x30, [sp], #16
    ret
Lq_less_log1p:                      // -log1p(-u) of the next one, to d0
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    bl Lq_next_double
    fneg d0, d0
    bl _log1p
    fneg d0, d0
    ldp x29, x30, [sp], #16
    ret

.macro Q_DRAW_BEGIN
    stp x29, x30, [sp, #-112]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp d8, d9, [sp, #80]
    str d10, [sp, #96]
    sub sp, sp, #2048
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x9, sp
    str x9, [x22, #6232]
    mov x23, x9
    mov x24, x9
    cbz x21, 9f
.endm
.macro Q_DRAW_END
9:  mov sp, x29
    ldr d10, [sp, #96]
    ldp d8, d9, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #112
    ret
.endm

// pk_q_normals(x0 state, x1 to, x2 how many, x3 tables): standard normal numbers by the ziggurat.
// The tables: 256 whole numbers k, 256 floats w, 256 floats f, then r, 1 / r; and one word of room.
    .globl _pk_q_normals
    .p2align 4
_pk_q_normals:
    Q_DRAW_BEGIN
    add x25, x22, #2048
1:  cmp x23, x24
    b.eq 7f
    ldr x9, [x23], #8
2:  and x10, x9, #255               // the layer
    ubfx x11, x9, #9, #52
    ldr d1, [x25, x10, lsl #3]
    ldr x12, [x22, x10, lsl #3]
    ucvtf d0, x11
    fmul d0, d0, d1
    fneg d1, d0
    tst x9, #0x100
    fcsel d0, d1, d0, ne
    cmp x11, x12
    b.hs 3f
    str d0, [x20], #8
    subs x21, x21, #1
    b.ne 1b
    b 9f
7:  bl Lq_next
    b 2b
3:  mov x26, x11
    cbz x10, 5f
    add x11, x25, #2048             // between two layers: under the curve or not
    add x11, x11, x10, lsl #3
    ldp d9, d10, [x11, #-8]         // f of the layer before, and of this one
    fsub d9, d9, d10
    fmov d8, d0
    bl Lq_next_double
    fmadd d9, d9, d0, d10
    fmov d0, #-0.5
    fmul d0, d0, d8
    fmul d0, d0, d8
    bl _exp
    fcmp d9, d0
    b.pl 1b                         // not under it: from the beginning
    str d8, [x20], #8
    b 6f
5:  bl Lq_less_log1p                // the tail: xx = 1 / r times one, yy another
    ldr d1, [x22, #6152]
    fmul d8, d0, d1
    bl Lq_less_log1p
    fadd d0, d0, d0
    fmul d1, d8, d8
    fcmp d0, d1
    b.le 5b
    ldr d1, [x22, #6144]
    fadd d0, d1, d8
    fneg d1, d0
    tst x26, #0x100
    fcsel d0, d1, d0, ne
    str d0, [x20], #8
6:  subs x21, x21, #1
    b.ne 1b
    Q_DRAW_END

// pk_q_exponentials(x0 state, x1 to, x2 how many, x3 tables): standard exponential numbers, the same way
    .globl _pk_q_exponentials
    .p2align 4
_pk_q_exponentials:
    Q_DRAW_BEGIN
    add x25, x22, #2048
1:  bl Lq_next
    ubfx x10, x9, #3, #8
    lsr x11, x9, #11
    ldr d1, [x25, x10, lsl #3]
    ldr x12, [x22, x10, lsl #3]
    ucvtf d0, x11
    fmul d0, d0, d1
    cmp x11, x12
    b.hs 3f
2:  str d0, [x20], #8
    subs x21, x21, #1
    b.ne 1b
    b 9f
3:  fmov d8, d0
    cbz x10, 5f
    add x11, x25, #2048
    add x11, x11, x10, lsl #3
    ldp d9, d10, [x11, #-8]
    fsub d9, d9, d10
    bl Lq_next_double
    fmadd d9, d9, d0, d10
    fneg d0, d8
    bl _exp
    fcmp d9, d0
    b.pl 1b
    fmov d0, d8
    b 2b
5:  bl Lq_less_log1p
    ldr d1, [x22, #6144]
    fadd d0, d1, d0
    b 2b
    Q_DRAW_END

// pk_q_scaled(x0 p, x1 n; d0 a, d1 b): a times each number plus b, rounded once
    .globl _pk_q_scaled
    .p2align 4
_pk_q_scaled:
    dup v6.2d, v0.d[0]
    dup v7.2d, v1.d[0]
    subs x1, x1, #4
    b.lo 2f
1:  ldp q0, q1, [x0]
    mov v2.16b, v7.16b
    mov v3.16b, v7.16b
    fmla v2.2d, v0.2d, v6.2d
    fmla v3.2d, v1.2d, v6.2d
    stp q2, q3, [x0], #32
    subs x1, x1, #4
    b.hs 1b
2:  adds x1, x1, #4
    b.eq 9f
3:  ldr d0, [x0]
    fmadd d0, d0, d6, d7
    str d0, [x0], #8
    subs x1, x1, #1
    b.ne 3b
9:  ret

// pk_q_bounded(x0 state, x1 to, x2 how many, x3 r, x4 low, x5 room for 256 draws): whole numbers of 64
// bits from low to low + r, r below 2**32 - 1, from draws of 32 bits by Lemire's multiplication
    .globl _pk_q_bounded
    .p2align 4
_pk_q_bounded:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    str x27, [sp, #80]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    add x22, x3, #1                 // how many numbers there are to pick from
    mov x23, x4
    mov x25, x5
    neg w26, w22                    // 2**32 modulo that: draws whose low half is below it are not used
    udiv w9, w26, w22
    msub w26, w9, w22, w26
1:  cbz x21, 9f
    mov x24, #256
    cmp x21, x24
    csel x24, x21, x24, lo          // each number takes one at least: none is left over
    mov x0, x19
    mov x1, x25
    mov x2, x24
    bl _pk_q_words32
    mov x27, x25
    dup v4.4s, w22
    dup v5.2d, x23
    dup v6.4s, w22
    subs x24, x24, #8
    b.lo 4f
2:  ldp q0, q1, [x27]
    mul v2.4s, v0.4s, v4.4s         // the low halves: one below the count has to be looked at
    mul v3.4s, v1.4s, v4.4s
    cmhi v2.4s, v6.4s, v2.4s
    cmhi v3.4s, v6.4s, v3.4s
    orr v2.16b, v2.16b, v3.16b
    umaxp v2.4s, v2.4s, v2.4s
    fmov x9, d2
    cbnz x9, 4f
    umull v2.2d, v0.2s, v4.2s
    umull2 v3.2d, v0.4s, v4.4s
    umull v16.2d, v1.2s, v4.2s
    umull2 v17.2d, v1.4s, v4.4s
    usra v5.2d, v2.2d, #32
    str q5, [x20]
    dup v5.2d, x23
    ushr v3.2d, v3.2d, #32
    ushr v16.2d, v16.2d, #32
    ushr v17.2d, v17.2d, #32
    add v3.2d, v3.2d, v5.2d
    add v16.2d, v16.2d, v5.2d
    add v17.2d, v17.2d, v5.2d
    str q3, [x20, #16]
    stp q16, q17, [x20, #32]
    add x20, x20, #64
    add x27, x27, #32
    sub x21, x21, #8
    subs x24, x24, #8
    b.hs 2b
4:  adds x24, x24, #8
    b.eq 1b
    mov x10, #8                     // eight one at a time (or the last few), then on as before
    cmp x24, x10
    csel x10, x24, x10, lo
    sub x24, x24, x10
5:  ldr w9, [x27], #4
    umull x9, w9, w22
    cmp w9, w26
    b.lo 6f
    add x9, x23, x9, lsr #32
    str x9, [x20], #8
    sub x21, x21, #1
6:  subs x10, x10, #1
    b.ne 5b
    subs x24, x24, #8
    b.hs 2b
    b 4b
9:  ldr x27, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret

// pk_q_masked(as pk_q_bounded): the legacy way: the bits that can matter of a draw, again when too large
    .globl _pk_q_masked
    .p2align 4
_pk_q_masked:
    stp x29, x30, [sp, #-80]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x25, x5
    clz w9, w3
    mov w26, #-1
    lsr w26, w26, w9
1:  cbz x21, 9f
    mov x24, #256
    cmp x21, x24
    csel x24, x21, x24, lo
    mov x0, x19
    mov x1, x25
    mov x2, x24
    bl _pk_q_words32
    mov x10, x25
2:  ldr w9, [x10], #4
    and w9, w9, w26
    add x11, x9, x23
    str x11, [x20]
    cmp w9, w22
    cset x11, ls
    add x20, x20, x11, lsl #3
    sub x21, x21, x11
    subs x24, x24, #1
    b.ne 2b
    b 1b
9:  ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #80
    ret

// pk_q_polar(x0 state, x1 to, x2 how many, x3 -> [whether one is kept][the one kept]): standard normal
// numbers by the polar method of the legacy generator, which makes two at a time
    .globl _pk_q_polar
    .p2align 4
_pk_q_polar:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp d8, d9, [sp, #48]
    str d10, [sp, #64]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
1:  cbz x21, 9f
    ldr x9, [x22]
    cbz x9, 2f
    ldr d0, [x22, #8]
    stp xzr, xzr, [x22]
    str d0, [x20], #8
    sub x21, x21, #1
    b 1b
2:  mov x0, x19
    add x1, sp, #72
    mov x2, #2
    bl _pk_q_doubles
    ldp d0, d1, [sp, #72]
    fmov d2, #1.0
    fadd d0, d0, d0
    fadd d1, d1, d1
    fsub d8, d0, d2
    fsub d9, d1, d2
    fmul d0, d9, d9
    fmadd d10, d8, d8, d0
    fcmp d10, d2
    b.pl 2b
    fcmp d10, #0.0
    b.eq 2b
    fmov d0, d10
    bl _log
    fmov d1, #-2.0
    fmul d0, d0, d1
    fdiv d0, d0, d10
    fsqrt d0, d0
    fmul d1, d0, d8
    mov x9, #1
    str x9, [x22]
    str d1, [x22, #8]
    fmul d0, d0, d9
    str d0, [x20], #8
    sub x21, x21, #1
    b 1b
9:  ldr d10, [sp, #64]
    ldp d8, d9, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret

// ---- a // b and a % b ----------------------------------------------------------------------------
// Floats: the quotient cut to a whole number, and what is left, a - quotient * b, worked out in one
// rounding, which makes it exact as long as the quotient is (below 2**52, or 2**23). The quotient
// may have been rounded up to the next whole number; then what is left has the other sign, and one
// b goes back. From there on it is pk_divmod of _front.types.s, step for step. A vector with a
// number in it that this does not hold for (a quotient too large, an infinity, a division by zero)
// goes to the loop that was there before, and so do whole numbers with a zero among the divisors.
// What the processor notes on the way is told to the user, so a vector is looked at before anything
// is done to it that would be noted and that NumPy does not do.

// the loop around the bodies below, which take v0 and v1 and leave the answer in v0, and in x9 a
// zero when it holds: x19 to, x20 a, x21 b, x22 how many, x23 and x24 the steps
.macro Q_DIVIDE name, T, size, per, shift, V, r, look, body:vararg
.ifc \T, u1
    .p2align 4                      // (the one in the table takes one divisor for all a faster way first)
98: b _pk_\name\()_u1
Lq_\name\()_bytes:
.else
    Q_ENTER \name, \T
.endif
    cmp x3, #\per
    b.lo 98b
    cmp x4, #\size
    b.ne 98b
    cbz x5, 11f
    cmp x5, #\size
    b.ne 98b
11: stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
1:  ldr \r\()0, [x20]
    cbz x24, 12f
    ldr \r\()1, [x21]
    b 13f
12: ld1r {v1.\V}, [x21]
13: \look \V
    cbnz x9, 3f
    \body
    cbnz x9, 3f
    str \r\()0, [x19]
2:  add x19, x19, #\per * \size
    add x20, x20, #\per * \size
    add x21, x21, x24, lsl #\shift
    sub x22, x22, #\per
    cmp x22, #\per
    b.hs 1b
    cbz x22, 4f
    mov x3, x22                     // the last few
    bl 5f
4:  ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
3:
.ifc \name, mod
    mrs x9, fpsr
    bic x9, x9, #4
    msr fpsr, x9
.endif
    mov x3, #\per
    bl 5f
    b 2b
5:  mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x4, x23
    mov x5, x24
    b _pk_\name\()_\T
.endm

// floats: neither is infinite or not a number, and b is not zero
.macro Q_LOOK_F V
    shl v2.\V, v0.\V, #1           // (without the sign)
    shl v3.\V, v1.\V, #1
.ifc \V, 2d
    mov x9, #0xffe0000000000000
    dup v4.2d, x9
.else
    mov w9, #0xff000000
    dup v4.4s, w9
.endif
    cmhs v2.\V, v2.\V, v4.\V
    cmhs v4.\V, v3.\V, v4.\V
    cmeq v3.\V, v3.\V, #0
    orr v2.16b, v2.16b, v4.16b
    orr v2.16b, v2.16b, v3.16b
    umaxp v2.4s, v2.4s, v2.4s
    fmov x9, d2
.endm
// floats: v2 the quotient, v3 cut, v4 what is left
.macro Q_REMAINS V
    fdiv v2.\V, v0.\V, v1.\V
    frintz v3.\V, v2.\V
    mov v4.16b, v0.16b
    fmls v4.\V, v3.\V, v1.\V
    movi v7.2d, #0
    fneg v7.\V, v7.\V               // only the sign
    fcmeq v5.\V, v4.\V, #0.0        // nothing left
    eor v6.16b, v4.16b, v0.16b
    bic v6.16b, v6.16b, v5.16b
    cmlt v6.\V, v6.\V, #0           // the other sign than a's: a b too many
    fabs v16.\V, v1.\V
    and v17.16b, v0.16b, v7.16b
    orr v16.16b, v16.16b, v17.16b   // the size of b, the sign of a
    and v16.16b, v16.16b, v6.16b
    fadd v4.\V, v4.\V, v16.\V
    fcmeq v5.\V, v4.\V, #0.0
.ifc \V, 2d
    mov x9, #0x4330000000000000     // 2**52
    dup v17.2d, x9
.else
    mov w9, #0x4b000000             // 2**23
    dup v17.4s, w9
.endif
    facgt v17.\V, v17.\V, v3.\V     // the quotient is not too large,
    fcmeq v16.\V, v4.\V, v4.\V      // and what is left is a number
    and v17.16b, v17.16b, v16.16b
    mvn v17.16b, v17.16b
    umaxp v17.4s, v17.4s, v17.4s
    fmov x9, d17
    fcmlt v6.\V, v1.\V, #0.0        // what is left, and b, have different signs
    fcmlt v16.\V, v4.\V, #0.0
    eor v6.16b, v6.16b, v16.16b
    bic v6.16b, v6.16b, v5.16b
.endm
.macro Q_MOD_F V
    Q_REMAINS \V
    and v16.16b, v1.16b, v6.16b
    fadd v4.\V, v4.\V, v16.\V
    and v17.16b, v1.16b, v7.16b     // nothing left: a zero with the sign of b
    bsl v5.16b, v17.16b, v4.16b
    mov v0.16b, v5.16b
.endm
.macro Q_FLOOR_F V
    Q_REMAINS \V
    fsub v0.\V, v0.\V, v4.\V
    fdiv v0.\V, v0.\V, v1.\V
    fmov v16.\V, #1.0
    and v17.16b, v16.16b, v6.16b
    fsub v0.\V, v0.\V, v17.\V
    fcmeq v5.\V, v0.\V, #0.0
    frintm v3.\V, v0.\V
    fsub v4.\V, v0.\V, v3.\V
    fmov v17.\V, #0.5
    fcmgt v4.\V, v4.\V, v17.\V
    and v4.16b, v4.16b, v16.16b
    fadd v3.\V, v3.\V, v4.\V
    and v2.16b, v2.16b, v7.16b      // a quotient of zero: with the sign of a / b
    bsl v5.16b, v2.16b, v3.16b
    mov v0.16b, v5.16b
.endm
    Q_DIVIDE fdiv, f8, 8, 2, 1, 2d, q, Q_LOOK_F, Q_FLOOR_F 2d
    Q_DIVIDE mod, f8, 8, 2, 1, 2d, q, Q_LOOK_F, Q_MOD_F 2d
    Q_DIVIDE fdiv, f4, 4, 4, 2, 4s, q, Q_LOOK_F, Q_FLOOR_F 4s
    Q_DIVIDE mod, f4, 4, 4, 2, 4s, q, Q_LOOK_F, Q_MOD_F 4s

// Whole numbers, as floats that hold them exactly: the quotient, rounded, can only be a whole number
// when the true one is, so its floor is right. s or u: signed or not. `left`: the remainder is wanted.
.macro Q_LOOK_I V
    neg v3.\V, v0.\V                  // the lowest number by -1, which does not fit, is for the loop that notes it
    cmeq v3.\V, v3.\V, v0.\V
    mvn v2.16b, v1.16b
    cmeq v2.\V, v2.\V, #0
    and v3.16b, v3.16b, v2.16b
    cmeq v16.\V, v1.\V, #0
    orr v16.16b, v16.16b, v3.16b
.ifnc \V, 8b
    umaxp v16.4s, v16.4s, v16.4s
.endif
    fmov x9, d16
.endm
// ... of 64 bits: all below 2**53 too
.macro Q_LOOK_s V
    cmeq v16.2d, v1.2d, #0
    abs v2.2d, v0.2d
    abs v3.2d, v1.2d
    orr v2.16b, v2.16b, v3.16b
    ushr v2.2d, v2.2d, #53
    orr v16.16b, v16.16b, v2.16b
    umaxp v16.4s, v16.4s, v16.4s
    fmov x9, d16
.endm
.macro Q_LOOK_u V
    cmeq v16.2d, v1.2d, #0
    orr v2.16b, v0.16b, v1.16b
    ushr v2.2d, v2.2d, #53
    orr v16.16b, v16.16b, v2.16b
    umaxp v16.4s, v16.4s, v16.4s
    fmov x9, d16
.endm
.macro Q_DIV_4 s, left
    \s\()shll2 v3.2d, v0.4s, #0
    \s\()shll v2.2d, v0.2s, #0
    \s\()shll2 v5.2d, v1.4s, #0
    \s\()shll v4.2d, v1.2s, #0
    scvtf v2.2d, v2.2d
    scvtf v3.2d, v3.2d
    scvtf v4.2d, v4.2d
    scvtf v5.2d, v5.2d
    fdiv v2.2d, v2.2d, v4.2d
    fdiv v3.2d, v3.2d, v5.2d
    fcvtms v2.2d, v2.2d
    fcvtms v3.2d, v3.2d
    uzp1 v2.4s, v2.4s, v3.4s
.if \left
    mls v0.4s, v2.4s, v1.4s
.else
    mov v0.16b, v2.16b
.endif
.endm
.macro Q_DIV_2 s, left
    \s\()shll2 v3.4s, v0.8h, #0
    \s\()shll v2.4s, v0.4h, #0
    \s\()shll2 v5.4s, v1.8h, #0
    \s\()shll v4.4s, v1.4h, #0
    scvtf v2.4s, v2.4s
    scvtf v3.4s, v3.4s
    scvtf v4.4s, v4.4s
    scvtf v5.4s, v5.4s
    fdiv v2.4s, v2.4s, v4.4s
    fdiv v3.4s, v3.4s, v5.4s
    fcvtms v2.4s, v2.4s
    fcvtms v3.4s, v3.4s
    uzp1 v2.8h, v2.8h, v3.8h
.if \left
    mls v0.8h, v2.8h, v1.8h
.else
    mov v0.16b, v2.16b
.endif
.endm
.macro Q_DIV_1 s, left              // eight at a time, as numbers of 16 bits
    \s\()shll v0.8h, v0.8b, #0
    \s\()shll v1.8h, v1.8b, #0
    Q_DIV_2 \s, \left
    xtn v0.8b, v0.8h
.endm
.macro Q_DIV_8 s, left
    scvtf v2.2d, v0.2d
    scvtf v3.2d, v1.2d
    fdiv v4.2d, v2.2d, v3.2d
.if \left
    frintm v4.2d, v4.2d
    fmls v2.2d, v4.2d, v3.2d
    fcvtzs v0.2d, v2.2d
.else
    fcvtms v0.2d, v4.2d
.endif
.endm
    Q_DIVIDE fdiv, i4, 4, 4, 2, 4s, q, Q_LOOK_I, Q_DIV_4 s, 0
    Q_DIVIDE mod, i4, 4, 4, 2, 4s, q, Q_LOOK_I, Q_DIV_4 s, 1
    Q_DIVIDE fdiv, u4, 4, 4, 2, 4s, q, Q_LOOK_I, Q_DIV_4 u, 0
    Q_DIVIDE mod, u4, 4, 4, 2, 4s, q, Q_LOOK_I, Q_DIV_4 u, 1
    Q_DIVIDE fdiv, i2, 2, 8, 3, 8h, q, Q_LOOK_I, Q_DIV_2 s, 0
    Q_DIVIDE mod, i2, 2, 8, 3, 8h, q, Q_LOOK_I, Q_DIV_2 s, 1
    Q_DIVIDE fdiv, u2, 2, 8, 3, 8h, q, Q_LOOK_I, Q_DIV_2 u, 0
    Q_DIVIDE mod, u2, 2, 8, 3, 8h, q, Q_LOOK_I, Q_DIV_2 u, 1
    Q_DIVIDE fdiv, i1, 1, 8, 3, 8b, d, Q_LOOK_I, Q_DIV_1 s, 0
    Q_DIVIDE mod, i1, 1, 8, 3, 8b, d, Q_LOOK_I, Q_DIV_1 s, 1
    Q_DIVIDE fdiv, u1, 1, 8, 3, 8b, d, Q_LOOK_I, Q_DIV_1 u, 0
    Q_DIVIDE mod, u1, 1, 8, 3, 8b, d, Q_LOOK_I, Q_DIV_1 u, 1
    Q_DIVIDE fdiv, i8, 8, 2, 1, 2d, q, Q_LOOK_s, Q_DIV_8 s, 0
    Q_DIVIDE mod, i8, 8, 2, 1, 2d, q, Q_LOOK_s, Q_DIV_8 s, 1
    Q_DIVIDE fdiv, u8, 8, 2, 1, 2d, q, Q_LOOK_u, Q_DIV_8 u, 0
    Q_DIVIDE mod, u8, 8, 2, 1, 2d, q, Q_LOOK_u, Q_DIV_8 u, 1

// a ** b for whole numbers with powers up to 7, without a branch; a larger one, or one below zero,
// sends the rest to the loop that was there before
.macro Q_POWER T, size, load, r
    Q_ENTER pow, \T
    cbz x3, 9f
1:  \load x10, [x2]
    ldr \r\()9, [x1]
    cmp x10, #7
    b.hi 98b
    tst x10, #1
    csinc \r\()11, \r\()9, \r\()zr, ne
    mul \r\()12, \r\()9, \r\()9
    mul \r\()13, \r\()11, \r\()12
    tst x10, #2
    csel \r\()11, \r\()13, \r\()11, ne
    mul \r\()12, \r\()12, \r\()12
    mul \r\()13, \r\()11, \r\()12
    tst x10, #4
    csel \r\()11, \r\()13, \r\()11, ne
    str \r\()11, [x0], #\size
    add x1, x1, x4
    add x2, x2, x5
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm
    Q_POWER i8, 8, ldr, x
    Q_POWER i4, 4, ldrsw, w

// ---- complex numbers -----------------------------------------------------------------------------
// The sums are those of twice as many floats; the products are fused where NumPy's are.
.macro QZ_add d, a, b, V
    fadd v\d\().\V, v\a\().\V, v\b\().\V
.endm
.macro QZ_sub d, a, b, V
    fsub v\d\().\V, v\a\().\V, v\b\().\V
.endm
// - ai * bi and ai * br, rounded (v27 holds zeros below zero, which change nothing), then the rest
// of each half in one rounding with it
.macro QZ_mul d, a, b, V
    mov v28.16b, v27.16b
    fcmla v28.\V, v\a\().\V, v\b\().\V, #90
    fcmla v28.\V, v\a\().\V, v\b\().\V, #0
    mov v\d\().16b, v28.16b
.endm
.macro Q_COMPLEX name, T, size, per, shift, V, one
    Q_ENTER \name, \T
    cmp x3, #\per
    b.lo 98b
    movi v27.2d, #0
    fneg v27.\V, v27.\V
    cmp x4, #\size
    b.ne 60f
    cmp x5, #\size
    b.ne 50f
    subs x3, x3, #32 / \size
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x2], #32
    QZ_\name 0, 0, 2, \V
    QZ_\name 1, 1, 3, \V
    stp q0, q1, [x0], #32
    subs x3, x3, #32 / \size
    b.hs 1b
2:  adds x3, x3, #32 / \size
    b.ne 98b
    ret
50: cbnz x5, 98b                    // b is one number
    \one {v4.2d}, [x2]
    subs x3, x3, #32 / \size
    b.lo 2b
51: ldp q0, q1, [x1], #32
    QZ_\name 0, 0, 4, \V
    QZ_\name 1, 1, 4, \V
    stp q0, q1, [x0], #32
    subs x3, x3, #32 / \size
    b.hs 51b
    b 2b
60: cbnz x4, 98b                    // a is one number
    cmp x5, #\size
    b.ne 98b
    \one {v4.2d}, [x1]
    subs x3, x3, #32 / \size
    b.lo 2b
61: ldp q0, q1, [x2], #32
    QZ_\name 0, 4, 0, \V
    QZ_\name 1, 4, 1, \V
    stp q0, q1, [x0], #32
    subs x3, x3, #32 / \size
    b.hs 61b
    b 2b
.endm
.irp name, add, sub, mul
    Q_COMPLEX \name, c16, 16, 2, 4, 2d, ld1
    Q_COMPLEX \name, c8, 8, 4, 3, 4s, ld1r
.endr

// pk_q_mirror4(x0 p, x1 n): the half of an n by n table of float32 below the diagonal, from the half above
    .globl _pk_q_mirror4
    .p2align 4
_pk_q_mirror4:
    lsl x9, x1, #2                  // bytes of a row
    mov x10, #1                     // the row
1:  cmp x10, x1
    b.hs 9f
    madd x11, x10, x9, x0           // its numbers,
    add x12, x0, x10, lsl #2        // and those of the column they come from
    mov x13, x10
2:  ldr w14, [x12]
    add x12, x12, x9
    str w14, [x11], #4
    subs x13, x13, #1
    b.ne 2b
    add x10, x10, #1
    b 1b
9:  ret

// pk_q_insert4(x0 p, x1 n): a few 32-bit whole numbers in order, by insertion
    .globl _pk_q_insert4
    .p2align 4
_pk_q_insert4:
    mov x2, #1
1:  cmp x2, x1
    b.hs 9f
    ldr w3, [x0, x2, lsl #2]
    mov x4, x2
2:  sub x5, x4, #1
    ldr w6, [x0, x5, lsl #2]
    cmp w6, w3
    b.le 3f
    str w6, [x0, x4, lsl #2]
    mov x4, x5
    cbnz x4, 2b
3:  str w3, [x0, x4, lsl #2]
    add x2, x2, #1
    b 1b
9:  ret

// |z| the way ZABS of _front.types.s works it out, eight numbers at a time; where one of them has a
// half that is infinite or not a number, or is zero, they go there.
// two numbers from [x1, #at]: the larger halves to v<hi>, the smaller to v<lo>; what does not fit noted in v5
.macro Q_HALVES_OF at, hi, lo
    ldp q0, q1, [x1, #\at]
    uzp1 v2.2d, v0.2d, v1.2d
    uzp2 v3.2d, v0.2d, v1.2d
    fabs v2.2d, v2.2d
    fabs v3.2d, v3.2d
    fmax v\hi\().2d, v2.2d, v3.2d
    fmin v\lo\().2d, v3.2d, v2.2d
    fcmgt v0.2d, v\hi\().2d, #0.0
    fcmgt v1.2d, v6.2d, v\hi\().2d
    and v5.16b, v5.16b, v0.16b
    and v5.16b, v5.16b, v1.16b
.endm
.macro Q_LENGTH hi, lo
    fdiv v\lo\().2d, v\lo\().2d, v\hi\().2d
    mov v0.16b, v7.16b
    fmla v0.2d, v\lo\().2d, v\lo\().2d
    fsqrt v0.2d, v0.2d
    fmul v\hi\().2d, v\hi\().2d, v0.2d
.endm
    Q_ENTER abs, c16
    cmp x3, #16
    b.ne 98b
    subs x9, x2, #8
    b.lo 98b
    mov x2, x9
1:  mov x9, #0x7ff0000000000000
    dup v6.2d, x9
    fmov v7.2d, #1.0
11: movi v5.16b, #0xff
    Q_HALVES_OF 0, 16, 20
    Q_HALVES_OF 32, 17, 21
    Q_HALVES_OF 64, 18, 22
    Q_HALVES_OF 96, 19, 23
    uminp v5.4s, v5.4s, v5.4s
    fmov x9, d5
    cmn x9, #1
    b.ne 3f
    Q_LENGTH 16, 20
    Q_LENGTH 17, 21
    Q_LENGTH 18, 22
    Q_LENGTH 19, 23
    stp q16, q17, [x0]
    stp q18, q19, [x0, #32]
    add x0, x0, #64
    add x1, x1, #128
    subs x2, x2, #8
    b.hs 11b
2:  adds x2, x2, #8
    b.ne 98b
    ret
3:  stp x29, x30, [sp, #-32]!
    str x2, [sp, #16]
    mov x2, #8
    bl _pk_abs_c16                  // (it leaves x0 and x1 where they should be, and x3 as it is)
    ldr x2, [sp, #16]
    ldp x29, x30, [sp], #32
    subs x2, x2, #8
    b.hs 1b
    b 2b

// pk_q_exchange_<kind>(x0 a, x1 b, x2 how many bytes): the smaller of each pair to a, the larger to b,
// for tables whose columns are put in order all at once
.macro Q_EXCHANGE T, size, r, less
    .globl _pk_q_exchange_\T
    .p2align 4
_pk_q_exchange_\T:
    subs x2, x2, #32
    b.lo 2f
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x1]
    QL_\T 4, 5, 0, 2
    QL_\T 6, 7, 1, 3
    stp q4, q6, [x0], #32
    stp q5, q7, [x1], #32
    subs x2, x2, #32
    b.hs 1b
2:  adds x2, x2, #32
    b.eq 9f
3:  ldr \r\()0, [x0]
    ldr \r\()2, [x1]
    QL_\T 4, 5, 0, 2
    str \r\()4, [x0], #\size
    str \r\()5, [x1], #\size
    subs x2, x2, #\size
    b.ne 3b
9:  ret
.endm
    Q_EXCHANGE i4, 4, s
    Q_EXCHANGE i8, 8, d
    Q_EXCHANGE f8, 8, d

// Bytes by one byte from 2 on: times 65536 / b, rounded up, the upper half of which is the quotient.
// pk_q_fdiv_u1 and pk_q_mod_u1, which leave anything else to the loops above.
.macro Q_BYTES_BY name, left
    .globl _pk_q_\name\()_u1
    .p2align 4
_pk_q_\name\()_u1:
    cmp x3, #16
    ccmp x5, #0, #0, hs
    b.ne 8f
    cmp x4, #1
    b.ne 8f
    ldrb w9, [x2]
    cmp w9, #2
    b.lo 8f
    mov w10, #65535
    add w10, w10, w9
    udiv w10, w10, w9
    dup v6.8h, w10
    dup v7.16b, w9
    subs x3, x3, #16
1:  ldr q0, [x1], #16
    ushll v1.8h, v0.8b, #0
    ushll2 v2.8h, v0.16b, #0
    umull v3.4s, v1.4h, v6.4h
    umull2 v1.4s, v1.8h, v6.8h
    umull v4.4s, v2.4h, v6.4h
    umull2 v2.4s, v2.8h, v6.8h
    uzp2 v3.8h, v3.8h, v1.8h
    uzp2 v4.8h, v4.8h, v2.8h
    uzp1 v3.16b, v3.16b, v4.16b
.if \left
    mls v0.16b, v3.16b, v7.16b
    str q0, [x0], #16
.else
    str q3, [x0], #16
.endif
    subs x3, x3, #16
    b.hs 1b
    adds x3, x3, #16
    b.ne 8f
    ret
8:  b Lq_\name\()_bytes
.endm
    Q_BYTES_BY fdiv, 0
    Q_BYTES_BY mod, 1
// ---- sin and cos of float32 ----------------------------------------------------------------------
// As NumPy has them: x less its quadrant times pi / 2 (in three parts), a polynomial for the sine and
// one for the cosine of what is left, and the quadrant says which of them it is and its sign. Beyond
// some 71,476 (117,435 for sin) and for what is not a number it is the C library's function.
.macro Q_SINCOS name, plus, most, libm
    .globl _pk_q_\name\()_f4
    .p2align 4
_pk_q_\name\()_f4:
    cbz x2, 9f
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp d8, d9, [sp, #64]
    stp d10, d11, [sp, #80]
    sub sp, sp, #192                // sixteen numbers read, sixteen answers, and four to be looked at again
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
1:  mov x23, #16                    // how many of the sixteen there are
    mov x1, x20
    mov x0, x19
    cmp x21, #16
    ccmp x22, #4, #0, hs
    b.eq 3f
    cmp x21, x23                    // spread through memory, or the last few: by way of the stack
    csel x23, x21, x23, lo
    stp xzr, xzr, [sp]
    stp xzr, xzr, [sp, #16]
    stp xzr, xzr, [sp, #32]
    stp xzr, xzr, [sp, #48]
    mov x9, #0
2:  ldr w10, [x1]
    add x1, x1, x22
    str w10, [sp, x9, lsl #2]
    add x9, x9, #1
    cmp x9, x23
    b.ne 2b
    mov x1, sp
    add x0, sp, #64
3:  adrp x9, Lq_trig@PAGE
    add x9, x9, Lq_trig@PAGEOFF
    ldp q16, q17, [x9]              // 2 / pi, and what rounds to a whole number; pi / 2 in three parts
    ldp q18, q19, [x9, #32]         // the two polynomials
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    movz w9, #(\most & 0xffff)
    movk w9, #(\most >> 16), lsl #16
    dup v7.4s, w9
    Q_WITHIN 28, 0
    Q_WITHIN 29, 1
    Q_WITHIN 30, 2
    Q_WITHIN 31, 3
    Q_TRIG 0, \plus
    Q_TRIG 1, \plus
    Q_TRIG 2, \plus
    Q_TRIG 3, \plus
    and v28.16b, v28.16b, v29.16b
    and v30.16b, v30.16b, v31.16b
    and v28.16b, v28.16b, v30.16b
    uminp v28.4s, v28.4s, v28.4s
    fmov x9, d28
    cmn x9, #1
    b.ne 6f
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
4:  cmp x23, #16
    ccmp x22, #4, #0, eq
    b.eq 5f
    mov x9, #0                      // from the stack to where they go
41: add x10, sp, #64
    ldr w10, [x10, x9, lsl #2]
    str w10, [x19, x9, lsl #2]
    add x9, x9, #1
    cmp x9, x23
    b.ne 41b
5:  add x19, x19, x23, lsl #2
    madd x20, x23, x22, x20
    subs x21, x21, x23
    b.ne 1b
    mov sp, x29
    ldp d10, d11, [sp, #80]
    ldp d8, d9, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
9:  ret
6:  ldp q4, q5, [x1]                // some are too large: those again, one at a time
    ldp q6, q7, [x1, #32]
    stp q4, q5, [sp, #128]
    stp q6, q7, [sp, #160]
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    str x0, [x29, #88]
    mov x24, #0
61: add x9, sp, #128
    ldr s0, [x9, x24, lsl #2]
    movz w9, #(\most & 0xffff)
    movk w9, #(\most >> 16), lsl #16
    fmov w10, s0
    and w10, w10, #0x7fffffff
    cmp w10, w9
    b.ls 62f
    bl \libm
    ldr x9, [x29, #88]
    str s0, [x9, x24, lsl #2]
62: add x24, x24, #1
    cmp x24, #16
    b.ne 61b
    b 4b
.endm
// v<m>: which of v<x> are not above v7, sign aside; the others become zero
.macro Q_WITHIN m, x
    mov v\m\().16b, v\x\().16b
    bic v\m\().4s, #0x80, lsl #24
    cmhs v\m\().4s, v7.4s, v\m\().4s
    and v\x\().16b, v\x\().16b, v\m\().16b
.endm
// v<x> in and out; v16 to v19 hold the constants
.macro Q_TRIG x, plus
    dup v20.4s, v16.s[1]
    fmul v4.4s, v\x\().4s, v16.s[0]
    fadd v4.4s, v4.4s, v20.4s
    fsub v4.4s, v4.4s, v20.4s       // the quadrant
    fmla v\x\().4s, v4.4s, v17.s[0]
    fmla v\x\().4s, v4.4s, v17.s[1]
    fmla v\x\().4s, v4.4s, v17.s[2]
    fmul v5.4s, v\x\().4s, v\x\().4s
    dup v21.4s, v18.s[1]            // the cosine
    fmla v21.4s, v5.4s, v18.s[0]
    dup v22.4s, v18.s[2]
    fmla v22.4s, v21.4s, v5.4s
    fmov v21.4s, #-0.5
    fmla v21.4s, v22.4s, v5.4s
    fmov v22.4s, #1.0
    fmla v22.4s, v21.4s, v5.4s
    dup v23.4s, v19.s[1]            // the sine
    fmla v23.4s, v5.4s, v19.s[0]
    dup v24.4s, v19.s[2]
    fmla v24.4s, v23.4s, v5.4s
    dup v23.4s, v19.s[3]
    fmla v23.4s, v24.4s, v5.4s
    movi v26.4s, #0                 // (added to a zero: the sign of a zero depends on it)
    fmla v26.4s, v23.4s, v5.4s
    mov v24.16b, v\x\().16b
    fmla v24.4s, v26.4s, v\x\().4s
    fcvtns v4.4s, v4.4s
.if \plus
    movi v25.4s, #1
    add v4.4s, v4.4s, v25.4s
.endif
    shl v25.4s, v4.4s, #31          // an odd quadrant: the cosine
    sshr v25.4s, v25.4s, #31
    bsl v25.16b, v22.16b, v24.16b
    ushr v4.4s, v4.4s, #1           // its second bit is the sign
    shl v4.4s, v4.4s, #31
    eor v\x\().16b, v25.16b, v4.16b
.endm
    Q_SINCOS sin, 0, 0x47e55dff, _sinf
    Q_SINCOS cos, 1, 0x478b9a08, _cosf

// pk_q_table(x0 loop, x1 kind, x2 p0, x3 p1, x4 p2, x5 numbers in a row, x6, x7 and [sp] the steps along
// it, [sp, #8] rows, [sp, #16] on the steps from row to row): the loop for every row, called as _call in
// _front.py calls it
    .globl _pk_q_table
    .p2align 4
_pk_q_table:
    ldr x9, [sp, #8]
    cbz x9, 9f
    ldr x10, [sp]
    ldp x11, x12, [sp, #16]
    ldr x13, [sp, #32]
    stp x29, x30, [sp, #-112]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    str x13, [sp, #96]
    mov x19, x0
    mov x20, x2
    mov x21, x3
    mov x22, x4
    mov x23, x5
    mov x24, x6
    mov x25, x7
    mov x26, x10
    mov x27, x9
    mov x28, x11
    str x12, [sp, #104]
    cmp x1, #1
    b.eq 4f
    b.lo 5f
    cmp x1, #2
    b.ne 3f
2:  mov x0, x20
    mov x1, x21
    mov x2, x22
    mov x3, x23
    mov x4, x25
    mov x5, x26
    blr x19
    ldp x9, x10, [sp, #96]
    add x20, x20, x28
    add x21, x21, x10
    add x22, x22, x9
    subs x27, x27, #1
    b.ne 2b
    b 8f
3:  mov x0, x20
    mov x1, x20
    mov x2, x21
    mov x3, x23
    mov x4, x24
    mov x5, x25
    blr x19
    ldr x10, [sp, #104]
    add x20, x20, x28
    add x21, x21, x10
    subs x27, x27, #1
    b.ne 3b
    b 8f
4:  mov x0, x20
    mov x1, x21
    mov x2, x23
    mov x3, x25
    blr x19
    ldr x10, [sp, #104]
    add x20, x20, x28
    add x21, x21, x10
    subs x27, x27, #1
    b.ne 4b
    b 8f
5:  mov x0, x20
    mov x1, x21
    mov x2, x23
    mov x3, x24
    mov x4, x25
    blr x19
    ldr x10, [sp, #104]
    add x20, x20, x28
    add x21, x21, x10
    subs x27, x27, #1
    b.ne 5b
8:  ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #112
9:  ret

// Lq_clamp_<kind>(x0 to, x1 a, x2 how many, x3 -> low, x4 -> high): the larger of a and low, then the
// smaller of that and high
.macro Q_CLAMP T, size, V, r, max, min
    .p2align 4
Lq_clamp_\T:
    ld1r {v26.\V}, [x3]
    ld1r {v27.\V}, [x4]
    subs x2, x2, #64 / \size
    b.lo 2f
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \max 0, 0, 26, \V
    \max 1, 1, 26, \V
    \max 2, 2, 26, \V
    \max 3, 3, 26, \V
    \min 0, 0, 27, \V
    \min 1, 1, 27, \V
    \min 2, 2, 27, \V
    \min 3, 3, 27, \V
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x2, x2, #64 / \size
    b.hs 1b
2:  adds x2, x2, #64 / \size
    b.eq 9f
3:  ldr \r\()0, [x1], #\size
    \max 0, 0, 26, \V
    \min 0, 0, 27, \V
    str \r\()0, [x0], #\size
    subs x2, x2, #1
    b.ne 3b
9:  ret
.endm
    Q_CLAMP i1, 1, 16b, b, QO_maxs, QO_mins
    Q_CLAMP u1, 1, 16b, b, QO_maxu, QO_minu
    Q_CLAMP i2, 2, 8h, h, QO_maxs, QO_mins
    Q_CLAMP u2, 2, 8h, h, QO_maxu, QO_minu
    Q_CLAMP i4, 4, 4s, s, QO_maxs, QO_mins
    Q_CLAMP u4, 4, 4s, s, QO_maxu, QO_minu
    Q_CLAMP i8, 8, 2d, d, QO_maxs8, QO_mins8
    Q_CLAMP u8, 8, 2d, d, QO_maxu8, QO_minu8
    Q_CLAMP f4, 4, 4s, s, QO_fmax, QO_fmin
    Q_CLAMP f8, 8, 2d, d, QO_fmax, QO_fmin

// ---- tables --------------------------------------------------------------------------------------
    .section __DATA,__data
    .p2align 4
Lq_trig:
    .long 0x3f22f983, 0x4b400000, 0x00000000, 0x00000000
    .long 0xbfc90fd8, 0xb4a8885a, 0xa7c234c4, 0x00000000
    .long 0x37cc730b, 0xbab6036e, 0x3d2aaa9e, 0x00000000
    .long 0x363e9dde, 0xb95035dd, 0x3c0888cd, 0xbe2aaaab
Lq_bits:
    .byte 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
    .p2align 3
    .globl _pk_q_mix
_pk_q_mix:
    .space 40
    .section __DATA,__data
    .p2align 3
    .globl _pk_q_wides                  // small whole numbers into a 64-bit one, by kind
_pk_q_wides:
    .quad _pk_q_wide_b1, _pk_q_wide_i1, _pk_q_wide_u1, _pk_q_wide_i2, _pk_q_wide_u2, _pk_q_wide_i4, _pk_q_wide_u4
    .globl _pk_q_widens
_pk_q_widens:
    .quad _pk_q_widen_b1, _pk_q_widen_i1, _pk_q_widen_u1, _pk_q_widen_i2, _pk_q_widen_u2, _pk_q_widen_i4, _pk_q_widen_u4
    .globl _pk_q_sums_of                // running sums, by kind
_pk_q_sums_of:
    .quad Lq_sums_b1, Lq_sums_i1, Lq_sums_u1, Lq_sums_i2, Lq_sums_u2, Lq_sums_i4, Lq_sums_u4, Lq_sums_i8, Lq_sums_i8
    .quad 0, Lq_sums_f4, Lq_sums_f8, 0, 0
    .globl _pk_q_choose                 // by how many bytes a number has
_pk_q_choose:
    .quad 0, Lq_choose_1, Lq_choose_2, 0, Lq_choose_4, 0, 0, 0, Lq_choose_8, 0, 0, 0, 0, 0, 0, 0, Lq_choose_16
    .globl _pk_q_pickats
_pk_q_pickats:
    .quad 0, _pk_pickat1, _pk_pickat2, 0, _pk_pickat4, 0, 0, 0, _pk_pickat8, 0, 0, 0, 0, 0, 0, 0, _pk_pickat16
    .globl _pk_q_clamps                 // by kind
_pk_q_clamps:
    .quad 0, Lq_clamp_i1, Lq_clamp_u1, Lq_clamp_i2, Lq_clamp_u2, Lq_clamp_i4, Lq_clamp_u4, Lq_clamp_i8, Lq_clamp_u8
    .quad 0, Lq_clamp_f4, Lq_clamp_f8
    .globl _pk_q_putats
_pk_q_putats:
    .quad 0, _pk_putat1, _pk_putat2, 0, _pk_putat4, 0, 0, 0, _pk_putat8, 0, 0, 0, 0, 0, 0, 0, _pk_putat16
    .globl _pk_q_once                   // by kind
_pk_q_once:
    .quad Lq_once_1, Lq_once_1, Lq_once_1, Lq_once_2, Lq_once_2, Lq_once_4, Lq_once_4, Lq_once_8, Lq_once_8
    .quad Lq_once_f2, Lq_once_f4, Lq_once_f8, 0, 0
    .text
