// The loops of party.numpy for every kind of number, by hand.
//
// The kinds, by number:  0 b1 (true and false)  1 i1  2 u1  3 i2  4 u2  5 i4  6 u4  7 i8  8 u8
//                        9 f2  10 f4  11 f8  12 c8  13 c16
// (i: whole numbers, u: whole numbers from 0, f: floats, c: complex; the digit is the bytes of
// one number, of each half for complex.)
//
// A loop takes its operands with a step each, in bytes, so one loop does numbers that lie one
// after the other, numbers spread through memory, and one number repeated (a step of 0). What
// it writes always lies one number after the other.
//
//     a loop of two operands:  (x0 to, x1 a, x2 b, x3 how many, x4 a's step, x5 b's step)
//     a loop of one operand:   (x0 to, x1 a, x2 how many, x3 a's step)
//     a cast:                  (x0 to, x1 from, x2 how many, x3 to's step, x4 from's step)
//
// Each is named pk_<what>_<kind>; the tables at the end find them by number.
// Whole numbers are worked on in 64 bits and cut to their size when stored, which is how a
// whole number of any size wraps around. Half floats are worked on as single floats.

    .text

.set BITS_b1, 8
.set BITS_i1, 8
.set BITS_u1, 8
.set BITS_i2, 16
.set BITS_u2, 16
.set BITS_i4, 32
.set BITS_u4, 32
.set BITS_i8, 64
.set BITS_u8, 64

// ---- reading and writing one number --------------------------------------------------------
// Whole numbers: LD into x<r>, widened to 64 bits; ST from it, and the pointer moves on.

.macro LD_b1 r, p
    ldrb w\r, [\p]
.endm
.macro LD_i1 r, p
    ldrsb x\r, [\p]
.endm
.macro LD_u1 r, p
    ldrb w\r, [\p]
.endm
.macro LD_i2 r, p
    ldrsh x\r, [\p]
.endm
.macro LD_u2 r, p
    ldrh w\r, [\p]
.endm
.macro LD_i4 r, p
    ldrsw x\r, [\p]
.endm
.macro LD_u4 r, p
    ldr w\r, [\p]
.endm
.macro LD_i8 r, p
    ldr x\r, [\p]
.endm
.macro LD_u8 r, p
    ldr x\r, [\p]
.endm

.macro ST_b1 r, p
    strb w\r, [\p], #1
.endm
.macro ST_i1 r, p
    strb w\r, [\p], #1
.endm
.macro ST_u1 r, p
    strb w\r, [\p], #1
.endm
.macro ST_i2 r, p
    strh w\r, [\p], #2
.endm
.macro ST_u2 r, p
    strh w\r, [\p], #2
.endm
.macro ST_i4 r, p
    str w\r, [\p], #4
.endm
.macro ST_u4 r, p
    str w\r, [\p], #4
.endm
.macro ST_i8 r, p
    str x\r, [\p], #8
.endm
.macro ST_u8 r, p
    str x\r, [\p], #8
.endm

// Floats: f8 in d<r>; f4 and f2 in s<r>.
.macro LD_f2 r, p
    ldr h\r, [\p]
    fcvt s\r, h\r
.endm
.macro LD_f4 r, p
    ldr s\r, [\p]
.endm
.macro LD_f8 r, p
    ldr d\r, [\p]
.endm
.macro ST_f2 r, p
    fcvt h\r, s\r
    str h\r, [\p], #2
.endm
.macro ST_f4 r, p
    str s\r, [\p], #4
.endm
.macro ST_f8 r, p
    str d\r, [\p], #8
.endm

// ---- the loops, as macros -------------------------------------------------------------------

.macro ENTER name, T
    .globl _pk_\name\()_\T
    .p2align 2
_pk_\name\()_\T:
.endm

// whole numbers, two operands: a in x9, b in x10, the answer in x9
.macro KI2 name, T, body
    ENTER \name, \T
    cbz x3, 9f
    mov x15, #0
1:  LD_\T 9, x1
    LD_\T 10, x2
    add x1, x1, x4
    add x2, x2, x5
    \body \T
    ST_\T 9, x0
    subs x3, x3, #1
    b.ne 1b
    cbnz x15, _pk_flag
9:  ret
.endm

// ... the answer is true or false
.macro KI2B name, T, body
    ENTER \name, \T
    cbz x3, 9f
1:  LD_\T 9, x1
    LD_\T 10, x2
    add x1, x1, x4
    add x2, x2, x5
    \body
    strb w9, [x0], #1
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm

// whole numbers, one operand
.macro KI1 name, T, body
    ENTER \name, \T
    cbz x2, 9f
1:  LD_\T 9, x1
    add x1, x1, x3
    \body
    ST_\T 9, x0
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm

.macro KI1B name, T, body
    ENTER \name, \T
    cbz x2, 9f
1:  LD_\T 9, x1
    add x1, x1, x3
    \body
    strb w9, [x0], #1
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm

// floats, two operands: a in <R>0, b in <R>1, the answer in <R>0
.macro KF2 name, T, R, body
    ENTER \name, \T
    cbz x3, 9f
1:  LD_\T 0, x1
    LD_\T 1, x2
    add x1, x1, x4
    add x2, x2, x5
    \body \R
    ST_\T 0, x0
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm

.macro KF2B name, T, R, body
    ENTER \name, \T
    cbz x3, 9f
1:  LD_\T 0, x1
    LD_\T 1, x2
    add x1, x1, x4
    add x2, x2, x5
    \body \R
    strb w9, [x0], #1
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm

.macro KF1 name, T, R, body
    ENTER \name, \T
    cbz x2, 9f
1:  LD_\T 0, x1
    add x1, x1, x3
    \body \R
    ST_\T 0, x0
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm

.macro KF1B name, T, R, body
    ENTER \name, \T
    cbz x2, 9f
1:  LD_\T 0, x1
    add x1, x1, x3
    \body \R
    strb w9, [x0], #1
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm

// floats, two operands, through a function of the C library (pow, atan2 ...)
.macro KF2X name, T, fn
    ENTER \name, \T
    stp x29, x30, [sp, #-64]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
    cbz x22, 9f
1:  LD_\T 0, x20
    LD_\T 1, x21
    add x20, x20, x23
    add x21, x21, x24
    bl \fn
    ST_\T 0, x19
    subs x22, x22, #1
    b.ne 1b
9:  ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
.endm

// ... the second answer of a function that gives two (the remainder, of pk_divmod)
.macro KF2X1 name, T, R, fn
    ENTER \name, \T
    stp x29, x30, [sp, #-64]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
    cbz x22, 9f
1:  LD_\T 0, x20
    LD_\T 1, x21
    add x20, x20, x23
    add x21, x21, x24
    bl \fn
    fmov \R\()0, \R\()1
    ST_\T 0, x19
    subs x22, x22, #1
    b.ne 1b
9:  ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
.endm

.macro KF1X name, T, fn
    ENTER \name, \T
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    cbz x21, 9f
1:  LD_\T 0, x20
    add x20, x20, x22
    bl \fn
    ST_\T 0, x19
    subs x21, x21, #1
    b.ne 1b
9:  ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
.endm

// complex, two operands: a in <R>0 and <R>1, b in <R>2 and <R>3, the answer in <R>0 and <R>1
.macro KZ2 name, T, R, size, body
    ENTER \name, \T
    cbz x3, 9f
1:  ldp \R\()0, \R\()1, [x1]
    ldp \R\()2, \R\()3, [x2]
    add x1, x1, x4
    add x2, x2, x5
    \body \R
    stp \R\()0, \R\()1, [x0], #\size
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm

.macro KZ2B name, T, R, body
    ENTER \name, \T
    cbz x3, 9f
1:  ldp \R\()0, \R\()1, [x1]
    ldp \R\()2, \R\()3, [x2]
    add x1, x1, x4
    add x2, x2, x5
    \body \R
    strb w9, [x0], #1
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm

.macro KZ1 name, T, R, size, body
    ENTER \name, \T
    cbz x2, 9f
1:  ldp \R\()0, \R\()1, [x1]
    add x1, x1, x3
    \body \R
    stp \R\()0, \R\()1, [x0], #\size
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm

.macro KZ1B name, T, R, body
    ENTER \name, \T
    cbz x2, 9f
1:  ldp \R\()0, \R\()1, [x1]
    add x1, x1, x3
    \body \R
    strb w9, [x0], #1
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm

// ---- what is done to whole numbers ------------------------------------------------------------

.macro I_add T
    add x9, x9, x10
.endm
.macro I_sub T
    sub x9, x9, x10
.endm
.macro I_mul T
    mul x9, x9, x10
.endm
.macro I_and T
    and x9, x9, x10
.endm
.macro I_or T
    orr x9, x9, x10
.endm
.macro I_xor T
    eor x9, x9, x10
.endm
.macro I_max_s T
    cmp x9, x10
    csel x9, x9, x10, ge
.endm
.macro I_min_s T
    cmp x9, x10
    csel x9, x9, x10, le
.endm
.macro I_max_u T
    cmp x9, x10
    csel x9, x9, x10, hs
.endm
.macro I_min_u T
    cmp x9, x10
    csel x9, x9, x10, ls
.endm

// a // b, rounded down; by zero gives 0 and is noted
    .set BITS_i1, 8
    .set BITS_i2, 16
    .set BITS_i4, 32
    .set BITS_i8, 64
.macro I_fdiv_s T
    cbz x10, 7f
    sdiv x11, x9, x10
    msub x12, x11, x10, x9
    cbz x12, 6f
    eor x13, x12, x10           // a remainder whose sign is not the divisor's: one less
    tbz x13, #63, 8f
    sub x11, x11, #1
    b 8f
6:  cmn x10, #1                 // the lowest number by -1 does not fit, and is noted
    b.ne 8f
    lsl x13, x9, #(64 - BITS_\T)
    neg x12, x13
    cmp x12, x13
    ccmp x9, #0, #4, eq
    b.eq 8f
    orr x15, x15, #4
    b 8f
7:  mov x11, #0
    orr x15, x15, #1
8:  mov x9, x11
.endm
.macro I_fdiv_u T
    cbz x10, 7f
    udiv x9, x9, x10
    b 8f
7:  mov x9, #0
    orr x15, x15, #1
8:
.endm

// a % b, with the divisor's sign
.macro I_mod_s T
    cbz x10, 7f
    sdiv x11, x9, x10
    msub x9, x11, x10, x9
    cbz x9, 8f
    eor x13, x9, x10
    tbz x13, #63, 8f
    add x9, x9, x10
    b 8f
7:  mov x9, #0
    orr x15, x15, #1
8:
.endm
.macro I_mod_u T
    cbz x10, 7f
    udiv x11, x9, x10
    msub x9, x11, x10, x9
    b 8f
7:  mov x9, #0
    orr x15, x15, #1
8:
.endm

// the remainder with the sign of a, as C's %
.macro I_fmod_s T
    cbz x10, 7f
    sdiv x11, x9, x10
    msub x9, x11, x10, x9
    b 8f
7:  mov x9, #0
    orr x15, x15, #1
8:
.endm

// a ** b by squaring; a power below zero is noted (8) and gives 0
.macro I_pow_s T
    tbnz x10, #63, 7f
    mov x11, #1
6:  cbz x10, 8f
    tst x10, #1
    mul x12, x11, x9
    csel x11, x12, x11, ne
    mul x9, x9, x9
    lsr x10, x10, #1
    b 6b
7:  orr x15, x15, #8
    mov x11, #0
8:  mov x9, x11
.endm
.macro I_pow_u T
    mov x11, #1
6:  cbz x10, 8f
    tst x10, #1
    mul x12, x11, x9
    csel x11, x12, x11, ne
    mul x9, x9, x9
    lsr x10, x10, #1
    b 6b
8:  mov x9, x11
.endm

// shifts: by the number's width or more leaves nothing (or the sign)
.macro I_shl T
    cmp x10, #BITS_\T
    lsl x11, x9, x10
    csel x9, x11, xzr, lo
.endm
.macro I_shr_s T
    cmp x10, #BITS_\T
    asr x11, x9, x10
    asr x12, x9, #63
    csel x9, x11, x12, lo
.endm
.macro I_shr_u T
    cmp x10, #BITS_\T
    lsr x11, x9, x10
    csel x9, x11, xzr, lo
.endm

.macro B_eq
    cmp x9, x10
    cset w9, eq
.endm
.macro B_ne
    cmp x9, x10
    cset w9, ne
.endm
.macro B_lt_s
    cmp x9, x10
    cset w9, lt
.endm
.macro B_le_s
    cmp x9, x10
    cset w9, le
.endm
.macro B_gt_s
    cmp x9, x10
    cset w9, gt
.endm
.macro B_ge_s
    cmp x9, x10
    cset w9, ge
.endm
.macro B_lt_u
    cmp x9, x10
    cset w9, lo
.endm
.macro B_le_u
    cmp x9, x10
    cset w9, ls
.endm
.macro B_gt_u
    cmp x9, x10
    cset w9, hi
.endm
.macro B_ge_u
    cmp x9, x10
    cset w9, hs
.endm
.macro B_land
    cmp x9, #0
    ccmp x10, #0, #4, ne        // both not zero
    cset w9, ne
.endm
.macro B_lor
    orr x9, x9, x10
    cmp x9, #0
    cset w9, ne
.endm
.macro B_lxor
    cmp x9, #0
    cset w9, ne
    cmp x10, #0
    cset w10, ne
    eor w9, w9, w10
.endm

.macro U_neg
    neg x9, x9
.endm
.macro U_abs
    cmp x9, #0
    cneg x9, x9, lt
.endm
.macro U_sign_s
    cmp x9, #0
    cset x11, gt
    csinv x9, x11, xzr, ge
.endm
.macro U_sign_u
    cmp x9, #0
    cset x9, ne
.endm
.macro U_square
    mul x9, x9, x9
.endm
.macro U_invert
    mvn x9, x9
.endm
.macro U_not
    cmp x9, #0
    cset w9, eq
.endm
.macro U_copy
.endm

// ---- what is done to floats -------------------------------------------------------------------

.macro F_add R
    fadd \R\()0, \R\()0, \R\()1
.endm
.macro F_sub R
    fsub \R\()0, \R\()0, \R\()1
.endm
.macro F_mul R
    fmul \R\()0, \R\()0, \R\()1
.endm
.macro F_div R
    fdiv \R\()0, \R\()0, \R\()1
.endm
.macro F_max R
    fmax \R\()0, \R\()0, \R\()1
.endm
.macro F_min R
    fmin \R\()0, \R\()0, \R\()1
.endm
.macro F_fmax R
    fmaxnm \R\()0, \R\()0, \R\()1
.endm
.macro F_fmin R
    fminnm \R\()0, \R\()0, \R\()1
.endm
.macro F_copysign R
    movi v2.2d, #0
    fneg \R\()2, \R\()2         // only the sign bit
    bit v0.16b, v1.16b, v2.16b  // the sign from b, the rest from a
.endm

.macro FB_eq R
    fcmp \R\()0, \R\()1
    cset w9, eq
.endm
.macro FB_ne R
    fcmp \R\()0, \R\()1
    cset w9, ne
.endm
.macro FB_lt R
    fcmp \R\()0, \R\()1
    cset w9, mi
.endm
.macro FB_le R
    fcmp \R\()0, \R\()1
    cset w9, ls
.endm
.macro FB_gt R
    fcmp \R\()0, \R\()1
    cset w9, gt
.endm
.macro FB_ge R
    fcmp \R\()0, \R\()1
    cset w9, ge
.endm
.macro FB_land R
    fcmp \R\()0, #0.0
    cset w9, ne
    fcmp \R\()1, #0.0
    cset w10, ne
    and w9, w9, w10
.endm
.macro FB_lor R
    fcmp \R\()0, #0.0
    cset w9, ne
    fcmp \R\()1, #0.0
    cset w10, ne
    orr w9, w9, w10
.endm
.macro FB_lxor R
    fcmp \R\()0, #0.0
    cset w9, ne
    fcmp \R\()1, #0.0
    cset w10, ne
    eor w9, w9, w10
.endm

.macro G_neg R
    fneg \R\()0, \R\()0
.endm
.macro G_abs R
    fabs \R\()0, \R\()0
.endm
.macro G_sqrt R
    fsqrt \R\()0, \R\()0
.endm
.macro G_square R
    fmul \R\()0, \R\()0, \R\()0
.endm
.macro G_recip R
    fmov \R\()1, #1.0
    fdiv \R\()0, \R\()1, \R\()0
.endm
.macro G_floor R
    frintm \R\()0, \R\()0
.endm
.macro G_ceil R
    frintp \R\()0, \R\()0
.endm
.macro G_trunc R
    frintz \R\()0, \R\()0
.endm
.macro G_rint R
    frintn \R\()0, \R\()0
.endm
.macro G_copy R
.endm
// 1 above zero, -1 below, 0 at zero, and what is not a number stays so
.macro G_sign R
    fcmp \R\()0, #0.0
    fmov \R\()1, #1.0
    fmov \R\()2, #-1.0
    movi d3, #0
    fcsel \R\()4, \R\()1, \R\()3, gt
    fcsel \R\()4, \R\()2, \R\()4, mi
    fcsel \R\()0, \R\()0, \R\()4, vs
.endm

.macro GB_not R
    fcmp \R\()0, #0.0
    cset w9, eq
.endm
.macro GB_isnan R
    fcmp \R\()0, \R\()0
    cset w9, vs
.endm
.macro GB_isinf R
    fabs \R\()0, \R\()0
    fcmp \R\()0, \R\()7         // <R>7 holds infinity: see INF7
    cset w9, eq
.endm
.macro GB_isfinite R
    fabs \R\()0, \R\()0
    fcmp \R\()0, \R\()7
    cset w9, mi                 // below infinity; not so for what is not a number
.endm
.macro GB_signbit R
    umov w9, v0.b[BYTE_\R]
    lsr w9, w9, #7
.endm
.set BYTE_d, 7
.set BYTE_s, 3

// ---- what is done to complex numbers ----------------------------------------------------------

.macro Z_add R
    fadd \R\()0, \R\()0, \R\()2
    fadd \R\()1, \R\()1, \R\()3
.endm
.macro Z_sub R
    fsub \R\()0, \R\()0, \R\()2
    fsub \R\()1, \R\()1, \R\()3
.endm
// (the steps are fused where NumPy's are: the answers are the same to the last bit)
.macro Z_mul R
    fmul \R\()4, \R\()1, \R\()3     // ai * bi
    fmul \R\()5, \R\()1, \R\()2     // ai * br
    fnmsub \R\()4, \R\()0, \R\()2, \R\()4     // ar * br - ai * bi
    fmadd \R\()1, \R\()0, \R\()3, \R\()5      // ar * bi + ai * br
    fmov \R\()0, \R\()4
.endm
// division the way that keeps the middle steps in range: by the larger half of b first
.macro Z_div R
    fabs \R\()4, \R\()2
    fabs \R\()5, \R\()3
    fcmp \R\()4, \R\()5
    b.lt 6f
    fcmp \R\()4, #0.0
    b.ne 5f
    fcmp \R\()5, #0.0
    b.ne 5f
    fdiv \R\()0, \R\()0, \R\()4 // by zero: infinities or not-a-numbers, as the halves divide
    fdiv \R\()1, \R\()1, \R\()4
    b 7f
5:  fdiv \R\()6, \R\()3, \R\()2 // rat = bi / br
    fmadd \R\()7, \R\()3, \R\()6, \R\()2      // br + bi * rat
    fmov \R\()16, #1.0
    fdiv \R\()7, \R\()16, \R\()7
    fmadd \R\()16, \R\()1, \R\()6, \R\()0     // ar + ai * rat
    fmsub \R\()17, \R\()0, \R\()6, \R\()1     // ai - ar * rat
    fmul \R\()0, \R\()16, \R\()7
    fmul \R\()1, \R\()17, \R\()7
    b 7f
6:  fdiv \R\()6, \R\()2, \R\()3 // rat = br / bi
    fmadd \R\()7, \R\()2, \R\()6, \R\()3      // bi + br * rat
    fmov \R\()16, #1.0
    fdiv \R\()7, \R\()16, \R\()7
    fmadd \R\()16, \R\()0, \R\()6, \R\()1     // ar * rat + ai
    fnmsub \R\()17, \R\()1, \R\()6, \R\()0    // ai * rat - ar
    fmul \R\()0, \R\()16, \R\()7
    fmul \R\()1, \R\()17, \R\()7
7:
.endm
// w<to> is 1 when the complex number in <R><a>, <R><b> is not zero
.macro NZ R, a, b, to
    fcmp \R\()\a, #0.0
    cset w\to, ne
    fcmp \R\()\b, #0.0
    cset w11, ne
    orr w\to, w\to, w11
.endm
.macro ZB_eq R
    fcmp \R\()0, \R\()2
    fccmp \R\()1, \R\()3, #0, eq
    cset w9, eq
.endm
.macro ZB_ne R
    fcmp \R\()0, \R\()2
    fccmp \R\()1, \R\()3, #0, eq
    cset w9, ne
.endm
.macro ZB_land R
    NZ \R, 0, 1, 9
    NZ \R, 2, 3, 10
    and w9, w9, w10
.endm
.macro ZB_lor R
    NZ \R, 0, 1, 9
    NZ \R, 2, 3, 10
    orr w9, w9, w10
.endm
.macro ZB_lxor R
    NZ \R, 0, 1, 9
    NZ \R, 2, 3, 10
    eor w9, w9, w10
.endm
.macro Y_neg R
    fneg \R\()0, \R\()0
    fneg \R\()1, \R\()1
.endm
.macro Y_conj R
    fneg \R\()1, \R\()1
.endm
.macro Y_copy R
.endm
.macro Y_square R
    fmul \R\()5, \R\()1, \R\()0     // ai * ar
    fmul \R\()4, \R\()1, \R\()1     // ai * ai
    fnmsub \R\()4, \R\()0, \R\()0, \R\()4     // ar * ar - ai * ai
    fmadd \R\()1, \R\()0, \R\()1, \R\()5      // ar * ai + ai * ar
    fmov \R\()0, \R\()4
.endm
.macro YB_not R
    NZ \R, 0, 1, 9
    eor w9, w9, #1
.endm
.macro YB_isnan R
    fcmp \R\()0, \R\()0
    cset w9, vs
    fcmp \R\()1, \R\()1
    cset w10, vs
    orr w9, w9, w10
.endm

// ---- the loops themselves ---------------------------------------------------------------------

.irp T, b1, i1, u1, i2, u2, i4, u4, i8, u8
    KI2 add, \T, I_add
    KI2 sub, \T, I_sub
    KI2 mul, \T, I_mul
    KI2 band, \T, I_and
    KI2 bor, \T, I_or
    KI2 bxor, \T, I_xor
    KI2 shl, \T, I_shl
    KI2B eq, \T, B_eq
    KI2B ne, \T, B_ne
    KI2B land, \T, B_land
    KI2B lor, \T, B_lor
    KI2B lxor, \T, B_lxor
    KI1 neg, \T, U_neg
    KI1 square, \T, U_square
    KI1 invert, \T, U_invert
    KI1 copy, \T, U_copy
    KI1B not, \T, U_not
.endr
.irp T, i1, i2, i4, i8
    KI2 fdiv, \T, I_fdiv_s
    KI2 mod, \T, I_mod_s
    KI2 fmod, \T, I_fmod_s
    KI2 pow, \T, I_pow_s
    KI2 max, \T, I_max_s
    KI2 min, \T, I_min_s
    KI2 shr, \T, I_shr_s
    KI2B lt, \T, B_lt_s
    KI2B le, \T, B_le_s
    KI2B gt, \T, B_gt_s
    KI2B ge, \T, B_ge_s
    KI1 abs, \T, U_abs
    KI1 sign, \T, U_sign_s
.endr
.irp T, b1, u1, u2, u4, u8
    KI2 fdiv, \T, I_fdiv_u
    KI2 mod, \T, I_mod_u
    KI2 fmod, \T, I_mod_u
    KI2 pow, \T, I_pow_u
    KI2 max, \T, I_max_u
    KI2 min, \T, I_min_u
    KI2 shr, \T, I_shr_u
    KI2B lt, \T, B_lt_u
    KI2B le, \T, B_le_u
    KI2B gt, \T, B_gt_u
    KI2B ge, \T, B_ge_u
    KI1 abs, \T, U_copy
    KI1 sign, \T, U_sign_u
.endr

// each float loop three times: f2 and f4 as single floats, f8 as doubles
.macro F3 kind, name, body
    \kind \name, f2, s, \body
    \kind \name, f4, s, \body
    \kind \name, f8, d, \body
.endm
// ... through the C library: its function for doubles, and the one for single floats
.macro X3 kind, name, fn
    \kind \name, f2, _\fn\()f
    \kind \name, f4, _\fn\()f
    \kind \name, f8, _\fn
.endm

// the larger and smaller of two half floats, by comparing: a zero keeps its sign, and what is
// not a number is handed on (maximum, minimum) or passed over (fmax, fmin)
.macro H_max R
    fcmp s0, s1
    fcsel s2, s0, s1, ge
    fcmp s0, s0
    fcsel s0, s0, s2, vs
.endm
.macro H_min R
    fcmp s0, s1
    fcsel s2, s0, s1, ls
    fcmp s0, s0
    fcsel s0, s0, s2, vs
.endm
.macro H_fmax R
    fcmp s0, s1
    fcsel s2, s0, s1, ge
    fcmp s1, s1
    fcsel s0, s0, s2, vs
.endm
.macro H_fmin R
    fcmp s0, s1
    fcsel s2, s0, s1, ls
    fcmp s1, s1
    fcsel s0, s0, s2, vs
.endm
.macro F2 kind, name, body
    \kind \name, f4, s, \body
    \kind \name, f8, d, \body
.endm

// Floats whose numbers lie one after the other, or that are one number repeated, go four
// vectors to a turn; anything else one number at a time, as above. The answers are the same.
.macro KF2V name, T, R, size, shift, V, per, body, vop
    ENTER \name, \T
    cbz x3, 9f
    cmp x4, #\size
    b.ne 5f
    cmp x5, #\size
    b.eq 2f
    cbnz x5, 1f
    ld1r {v7.\V}, [x2]              // b is one number
    subs x3, x3, #4 * \per
    b.lo 12f
11: ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \vop v0.\V, v0.\V, v7.\V
    \vop v1.\V, v1.\V, v7.\V
    \vop v2.\V, v2.\V, v7.\V
    \vop v3.\V, v3.\V, v7.\V
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x3, x3, #4 * \per
    b.hs 11b
12: adds x3, x3, #4 * \per
    b.ne 1f
    ret
5:  cbnz x4, 1f
    cmp x5, #\size
    b.ne 1f
    ld1r {v7.\V}, [x1]              // a is one number
    subs x3, x3, #4 * \per
    b.lo 22f
21: ldp q0, q1, [x2]
    ldp q2, q3, [x2, #32]
    add x2, x2, #64
    \vop v0.\V, v7.\V, v0.\V
    \vop v1.\V, v7.\V, v1.\V
    \vop v2.\V, v7.\V, v2.\V
    \vop v3.\V, v7.\V, v3.\V
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x3, x3, #4 * \per
    b.hs 21b
22: adds x3, x3, #4 * \per
    b.ne 1f
    ret
2:  subs x3, x3, #4 * \per
    b.lo 32f
31: ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x2]
    ldp q6, q7, [x2, #32]
    add x1, x1, #64
    add x2, x2, #64
    \vop v0.\V, v0.\V, v4.\V
    \vop v1.\V, v1.\V, v5.\V
    \vop v2.\V, v2.\V, v6.\V
    \vop v3.\V, v3.\V, v7.\V
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x3, x3, #4 * \per
    b.hs 31b
32: adds x3, x3, #4 * \per
    b.eq 9f
1:  LD_\T 0, x1
    LD_\T 1, x2
    add x1, x1, x4
    add x2, x2, x5
    \body \R
    ST_\T 0, x0
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm
.macro KF1V name, T, R, size, V, per, body, vop:vararg
    ENTER \name, \T
    cbz x2, 9f
    cmp x3, #\size
    b.ne 1f
    subs x2, x2, #4 * \per
    b.lo 12f
11: ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    \vop v0.\V, v0.\V
    \vop v1.\V, v1.\V
    \vop v2.\V, v2.\V
    \vop v3.\V, v3.\V
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x2, x2, #4 * \per
    b.hs 11b
12: adds x2, x2, #4 * \per
    b.eq 9f
1:  LD_\T 0, x1
    add x1, x1, x3
    \body \R
    ST_\T 0, x0
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm
.macro V2 name, body, vop
    KF2V \name, f4, s, 4, 2, 4s, 4, \body, \vop
    KF2V \name, f8, d, 8, 3, 2d, 2, \body, \vop
.endm
.macro V1 name, body, vop
    KF1V \name, f4, s, 4, 4s, 4, \body, \vop
    KF1V \name, f8, d, 8, 2d, 2, \body, \vop
.endm

    KF2 add, f2, s, F_add
    V2 add, F_add, fadd
    KF2 sub, f2, s, F_sub
    V2 sub, F_sub, fsub
    KF2 mul, f2, s, F_mul
    V2 mul, F_mul, fmul
    KF2 div, f2, s, F_div
    V2 div, F_div, fdiv
    V2 max, F_max, fmax
    KF2 max, f2, s, H_max
    V2 min, F_min, fmin
    KF2 min, f2, s, H_min
    F2 KF2, fmax, F_fmax
    KF2 fmax, f2, s, H_fmax
    F2 KF2, fmin, F_fmin
    KF2 fmin, f2, s, H_fmin
    F3 KF2, copysign, F_copysign
    F3 KF2B, eq, FB_eq
    F3 KF2B, ne, FB_ne
    F3 KF2B, lt, FB_lt
    F3 KF2B, le, FB_le
    F3 KF2B, gt, FB_gt
    F3 KF2B, ge, FB_ge
    F3 KF2B, land, FB_land
    F3 KF2B, lor, FB_lor
    F3 KF2B, lxor, FB_lxor
    KF1 neg, f2, s, G_neg
    V1 neg, G_neg, fneg
    KF1 abs, f2, s, G_abs
    V1 abs, G_abs, fabs
    KF1 sqrt, f2, s, G_sqrt
    V1 sqrt, G_sqrt, fsqrt
    F3 KF1, square, G_square
    F3 KF1, recip, G_recip
    KF1 floor, f2, s, G_floor
    V1 floor, G_floor, frintm
    KF1 ceil, f2, s, G_ceil
    V1 ceil, G_ceil, frintp
    KF1 trunc, f2, s, G_trunc
    V1 trunc, G_trunc, frintz
    KF1 rint, f2, s, G_rint
    V1 rint, G_rint, frintn
    F3 KF1, sign, G_sign
    F3 KF1, copy, G_copy
    F3 KF1B, not, GB_not
    F3 KF1B, isnan, GB_isnan
    F3 KF1B, signbit, GB_signbit

// the two that compare with infinity keep it in <R>7
.macro KF1INF name, T, R, body
    ENTER \name, \T
    cbz x2, 9f
    mov x9, #0x7ff0000000000000
    fmov d7, x9
    .ifc \R, s
    fcvt s7, d7
    .endif
1:  LD_\T 0, x1
    add x1, x1, x3
    \body \R
    strb w9, [x0], #1
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm
    F3 KF1INF, isinf, GB_isinf
    F3 KF1INF, isfinite, GB_isfinite

.irp fn, pow, atan2, hypot, fmod, nextafter
    X3 KF2X, \fn, \fn
.endr
.irp fn, exp, exp2, expm1, log, log2, log10, log1p, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh, cbrt
    X3 KF1X, \fn, \fn
.endr

// a // b and a % b for floats, as Python divides them: one function gives both
.macro DIVMOD name, R, X, sign, fmod
    .p2align 2
_pk_divmod_\name:
    stp x29, x30, [sp, #-32]!
    stp d8, d9, [sp, #16]
    fmov \R\()8, \R\()0
    fmov \R\()9, \R\()1
    bl \fmod                        // the remainder, with a's sign
    fcmp \R\()9, #0.0
    b.ne 1f
    fmov \R\()1, \R\()0             // by zero: the remainder as it came, and a / 0
    fdiv \R\()0, \R\()8, \R\()9
    b 9f
1:  fsub \R\()2, \R\()8, \R\()0
    fdiv \R\()2, \R\()2, \R\()9     // the quotient
    fcmp \R\()0, #0.0
    b.eq 3f
    fcmp \R\()9, #0.0
    cset w9, mi
    fcmp \R\()0, #0.0
    cset w10, mi
    cmp w9, w10
    b.eq 4f
    fadd \R\()0, \R\()0, \R\()9     // the remainder takes the divisor's sign
    fmov \R\()3, #1.0
    fsub \R\()2, \R\()2, \R\()3
    b 4f
3:  fmov \X\()9, \R\()9             // a remainder of zero has the divisor's sign
    and \X\()9, \X\()9, #\sign
    fmov \R\()0, \X\()9
4:  fmov \R\()1, \R\()0
    fcmp \R\()2, #0.0
    b.eq 6f
    frintm \R\()3, \R\()2
    fsub \R\()4, \R\()2, \R\()3
    fmov \R\()5, #0.5
    fmov \R\()6, #1.0
    fadd \R\()6, \R\()3, \R\()6
    fcmp \R\()4, \R\()5
    fcsel \R\()0, \R\()6, \R\()3, gt
    b 9f
6:  fdiv \R\()3, \R\()8, \R\()9     // a quotient of zero has the sign of a / b
    fmov \X\()9, \R\()3
    and \X\()9, \X\()9, #\sign
    fmov \R\()0, \X\()9
9:  ldp d8, d9, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
.endm
    DIVMOD d, d, x, 0x8000000000000000, _fmod
    DIVMOD s, s, w, 0x80000000, _fmodf

    KF2X fdiv, f2, _pk_divmod_s
    KF2X fdiv, f4, _pk_divmod_s
    KF2X fdiv, f8, _pk_divmod_d
    KF2X1 mod, f2, s, _pk_divmod_s
    KF2X1 mod, f4, s, _pk_divmod_s
    KF2X1 mod, f8, d, _pk_divmod_d

.macro Z2 kind, name, body
    \kind \name, c8, s, 8, \body
    \kind \name, c16, d, 16, \body
.endm
.macro Z2B kind, name, body
    \kind \name, c8, s, \body
    \kind \name, c16, d, \body
.endm
    Z2 KZ2, add, Z_add
    Z2 KZ2, sub, Z_sub
    Z2 KZ2, mul, Z_mul
    Z2 KZ2, div, Z_div
    Z2B KZ2B, eq, ZB_eq
    Z2B KZ2B, ne, ZB_ne
    Z2B KZ2B, land, ZB_land
    Z2B KZ2B, lor, ZB_lor
    Z2B KZ2B, lxor, ZB_lxor
    Z2 KZ1, neg, Y_neg
    Z2 KZ1, conj, Y_conj
    Z2 KZ1, copy, Y_copy
    Z2 KZ1, square, Y_square
    Z2B KZ1B, not, YB_not
    Z2B KZ1B, isnan, YB_isnan

// complex numbers in order: by their real halves, and by the imaginary ones when those are
// equal; a half that is not a number makes every comparison false. c1 is the condition on the
// real halves, c2 on the imaginary ones.
.macro ZORDER R, c1, c2
    fcmp \R\()0, \R\()2
    cset w9, \c1
    fcmp \R\()1, \R\()1
    cset w10, vc
    and w9, w9, w10
    fcmp \R\()3, \R\()3
    cset w10, vc
    and w9, w9, w10
    fcmp \R\()0, \R\()2
    cset w10, eq
    fcmp \R\()1, \R\()3
    cset w11, \c2
    and w10, w10, w11
    orr w9, w9, w10
.endm
.macro ZB_lt R
    ZORDER \R, mi, mi
.endm
.macro ZB_le R
    ZORDER \R, mi, ls
.endm
.macro ZB_gt R
    ZORDER \R, gt, gt
.endm
.macro ZB_ge R
    ZORDER \R, gt, ge
.endm
// w12: the number in <R><a>, <R><b> has a half that is not a number
.macro ZNAN R, a, b
    fcmp \R\()\a, \R\()\a
    cset w12, vs
    fcmp \R\()\b, \R\()\b
    cset w13, vs
    orr w12, w12, w13
.endm
.macro ZPICK R, order, a, b
    ZNAN \R, \a, \b
    \order \R
    orr w9, w9, w12
    cmp w9, #0
    fcsel \R\()0, \R\()0, \R\()2, ne
    fcsel \R\()1, \R\()1, \R\()3, ne
.endm
.macro Z_max R
    ZPICK \R, ZB_ge, 0, 1
.endm
.macro Z_min R
    ZPICK \R, ZB_le, 0, 1
.endm
.macro Z_fmax R
    ZPICK \R, ZB_ge, 2, 3
.endm
.macro Z_fmin R
    ZPICK \R, ZB_le, 2, 3
.endm
.macro Y_rint R
    frintn \R\()0, \R\()0
    frintn \R\()1, \R\()1
.endm
// ... and as NumPy orders two complex scalars on their own: without the look at the other half
.macro ZSCALAR R, c1, c2
    fcmp \R\()0, \R\()2
    cset w9, \c1
    cset w10, eq
    fcmp \R\()1, \R\()3
    cset w11, \c2
    and w10, w10, w11
    orr w9, w9, w10
.endm
.macro ZB_slt R
    ZSCALAR \R, mi, mi
.endm
.macro ZB_sle R
    ZSCALAR \R, mi, ls
.endm
.macro ZB_sgt R
    ZSCALAR \R, gt, gt
.endm
.macro ZB_sge R
    ZSCALAR \R, gt, ge
.endm
    Z2B KZ2B, slt, ZB_slt
    Z2B KZ2B, sle, ZB_sle
    Z2B KZ2B, sgt, ZB_sgt
    Z2B KZ2B, sge, ZB_sge
    Z2B KZ2B, lt, ZB_lt
    Z2B KZ2B, le, ZB_le
    Z2B KZ2B, gt, ZB_gt
    Z2B KZ2B, ge, ZB_ge
    Z2 KZ2, max, Z_max
    Z2 KZ2, min, Z_min
    Z2 KZ2, fmax, Z_fmax
    Z2 KZ2, fmin, Z_fmin
    Z2 KZ1, rint, Y_rint

// complex, through a function of the C library
.macro KZ1X name, T, R, size, fn
    ENTER \name, \T
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    cbz x21, 9f
1:  ldp \R\()0, \R\()1, [x20]
    add x20, x20, x22
    bl \fn
    stp \R\()0, \R\()1, [x19], #\size
    subs x21, x21, #1
    b.ne 1b
9:  ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
.endm
.macro KZ2X name, T, R, size, fn
    ENTER \name, \T
    stp x29, x30, [sp, #-64]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
    cbz x22, 9f
1:  ldp \R\()0, \R\()1, [x20]
    ldp \R\()2, \R\()3, [x21]
    add x20, x20, x23
    add x21, x21, x24
    bl \fn
    stp \R\()0, \R\()1, [x19], #\size
    subs x22, x22, #1
    b.ne 1b
9:  ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
.endm
.irp fn, sqrt, exp, log, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh
    KZ1X \fn, c8, s, 8, _c\fn\()f
    KZ1X \fn, c16, d, 16, _c\fn
.endr

// a ** b for complex numbers, as NumPy has it: anything to the power 0 is 1; a whole power
// under 100 is multiplied out (and turned over when it is below zero); the rest is the C library's.
.macro CPOW S, R, lib
    .p2align 2
_pk_cpow_\S:
    fcmp \R\()2, #0.0
    b.ne 21f
    fcmp \R\()3, #0.0
    b.ne 21f
    fmov \R\()0, #1.0
    movi d1, #0
    ret
21: fcmp \R\()0, #0.0
    b.ne 23f
    fcmp \R\()1, #0.0
    b.ne 23f
    fcmp \R\()2, #0.0               // zero to a power: 0 when the power's real half is above 0
    b.le 22f
    movi d0, #0
    movi d1, #0
    ret
22: mov x9, #0x7ff8000000000000
    fmov d0, x9
    .ifc \R, s
    fcvt s0, d0
    .endif
    fmov \R\()1, \R\()0
    ret
23: fcmp \R\()3, #0.0
    b.ne 29f
    fcvtzs x9, \R\()2
    scvtf \R\()4, x9
    fcmp \R\()4, \R\()2
    b.ne 29f                        // not a whole power
    cmp x9, #1
    b.ne 24f
    ret
24: cmp x9, #2
    b.ne 25f
    fmov \R\()2, \R\()0
    fmov \R\()3, \R\()1
    Z_mul \R
    ret
25: cmp x9, #3
    b.ne 26f
    fmov \R\()16, \R\()0
    fmov \R\()17, \R\()1
    fmov \R\()2, \R\()0
    fmov \R\()3, \R\()1
    Z_mul \R
    fmov \R\()2, \R\()0
    fmov \R\()3, \R\()1
    fmov \R\()0, \R\()16
    fmov \R\()1, \R\()17
    Z_mul \R
    ret
26: cmp x9, #100
    b.ge 29f
    cmn x9, #100
    b.le 29f
    cmp x9, #0
    cneg x11, x9, lt                // the size of the power
    fmov \R\()16, #1.0              // the answer so far
    movi d17, #0
    fmov \R\()18, \R\()0            // a, squared again and again
    fmov \R\()19, \R\()1
    mov x10, #1
27: tst x11, x10
    b.eq 28f
    fmov \R\()0, \R\()16
    fmov \R\()1, \R\()17
    fmov \R\()2, \R\()18
    fmov \R\()3, \R\()19
    Z_mul \R
    fmov \R\()16, \R\()0
    fmov \R\()17, \R\()1
28: lsl x10, x10, #1
    cmp x11, x10
    b.lt 30f
    fmov \R\()0, \R\()18
    fmov \R\()1, \R\()19
    fmov \R\()2, \R\()18
    fmov \R\()3, \R\()19
    Z_mul \R
    fmov \R\()18, \R\()0
    fmov \R\()19, \R\()1
    b 27b
30: fmov \R\()0, \R\()16
    fmov \R\()1, \R\()17
    tbz x9, #63, 31f
    fmov \R\()2, \R\()16            // a power below zero: 1 over it
    fmov \R\()3, \R\()17
    fmov \R\()0, #1.0
    movi d1, #0
    Z_div \R
31: ret
29: b \lib
.endm
    CPOW s, s, _cpowf
    CPOW d, d, _cpow
    KZ2X pow, c8, s, 8, _pk_cpow_s
    KZ2X pow, c16, d, 16, _pk_cpow_d

// isinf and isfinite of complex numbers: of either half, and of both
.macro ZINF name, T, R, both
    ENTER \name, \T
    cbz x2, 9f
    mov x9, #0x7ff0000000000000
    fmov d7, x9
    .ifc \R, s
    fcvt s7, d7
    .endif
1:  ldp \R\()0, \R\()1, [x1]
    add x1, x1, x3
    fabs \R\()0, \R\()0
    fabs \R\()1, \R\()1
    fcmp \R\()0, \R\()7
.if \both
    cset w9, mi
    fcmp \R\()1, \R\()7
    cset w10, mi
    and w9, w9, w10
.else
    cset w9, eq
    fcmp \R\()1, \R\()7
    cset w10, eq
    orr w9, w9, w10
.endif
    strb w9, [x0], #1
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm
    ZINF isinf, c8, s, 0
    ZINF isinf, c16, d, 0
    ZINF isfinite, c8, s, 1
    ZINF isfinite, c16, d, 1

// |z|: the answer is a float of half the size. The larger half times the root of 1 + (smaller /
// larger)**2, which is how NumPy's loop does it; abs() of a scalar on its own is the C library's.
.macro ZABS T, R, half
    ENTER abs, \T
    cbz x2, 9f
    mov x9, #0x7ff0000000000000
    fmov d7, x9
    .ifc \R, s
    fcvt s7, d7
    .endif
    fmov \R\()16, #1.0
1:  ldp \R\()0, \R\()1, [x1]
    add x1, x1, x3
    fabs \R\()0, \R\()0
    fabs \R\()1, \R\()1
    fcmp \R\()0, \R\()7             // an infinite half makes the other infinite
    fcsel \R\()2, \R\()7, \R\()1, eq
    fcmp \R\()1, \R\()7
    fcsel \R\()0, \R\()7, \R\()0, eq
    fmov \R\()1, \R\()2
    fcmp \R\()0, \R\()0             // and one that is not a number makes the other so
    fcsel \R\()2, \R\()0, \R\()1, vs
    fcmp \R\()1, \R\()1
    fcsel \R\()0, \R\()1, \R\()0, vs
    fmov \R\()1, \R\()2
    fmax \R\()2, \R\()0, \R\()1   // the larger
    fmin \R\()3, \R\()1, \R\()0   // the smaller
    fcmp \R\()2, #0.0
    cset w9, eq
    fcmp \R\()3, \R\()7
    cset w10, eq
    orr w9, w9, w10
    fdiv \R\()4, \R\()3, \R\()2
    movi d5, #0
    cmp w9, #0
    fcsel \R\()4, \R\()5, \R\()4, ne      // 0 / 0 and inf / inf count as 0
    fmadd \R\()4, \R\()4, \R\()4, \R\()16
    fsqrt \R\()4, \R\()4
    fmul \R\()0, \R\()4, \R\()2
    str \R\()0, [x0], #\half
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm
    ZABS c8, s, 4
    ZABS c16, d, 8

.macro ZHYPOT T, R, half, fn
    ENTER habs, \T
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    cbz x21, 9f
1:  ldp \R\()0, \R\()1, [x20]
    add x20, x20, x22
    bl \fn
    str \R\()0, [x19], #\half
    subs x21, x21, #1
    b.ne 1b
9:  ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
.endm
    ZHYPOT c8, s, 4, _hypotf
    ZHYPOT c16, d, 8, _hypot

// pk_libm(to, from, how many, a function of the C library): the function of each float64
    .globl _pk_libm
    .p2align 2
_pk_libm:
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    cbz x21, 9f
1:  ldr d0, [x20], #8
    blr x22
    str d0, [x19], #8
    subs x21, x21, #1
    b.ne 1b
9:  ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// ---- one number from many -----------------------------------------------------------------------
// pk_r<what>_<kind>(x0 where the answer is, x1 a, x2 how many, x3 a's step): the answer so far is
// read, every number of a is taken into it, and it is written back.

.macro KI2R name, T, body
    ENTER r\name, \T
    cbz x2, 9f
    mov x15, #0
    LD_\T 9, x0
1:  LD_\T 10, x1
    add x1, x1, x3
    \body \T
    subs x2, x2, #1
    b.ne 1b
    ST_\T 9, x0
9:  ret
.endm
.macro KF2R name, T, R, body
    ENTER r\name, \T
    cbz x2, 9f
    LD_\T 0, x0
1:  LD_\T 1, x1
    add x1, x1, x3
    \body \R
    subs x2, x2, #1
    b.ne 1b
    ST_\T 0, x0
9:  ret
.endm
.macro KZ2R name, T, R, body
    ENTER r\name, \T
    cbz x2, 9f
    ldp \R\()0, \R\()1, [x0]
1:  ldp \R\()2, \R\()3, [x1]
    add x1, x1, x3
    \body \R
    subs x2, x2, #1
    b.ne 1b
    stp \R\()0, \R\()1, [x0]
9:  ret
.endm

.irp T, b1, i1, u1, i2, u2, i4, u4, i8, u8
    KI2R sum, \T, I_add
    KI2R prod, \T, I_mul
    KI2R any, \T, I_or
    KI2R all, \T, I_and
.endr
.irp T, i1, i2, i4, i8
    KI2R max, \T, I_max_s
    KI2R min, \T, I_min_s
.endr
.irp T, b1, u1, u2, u4, u8
    KI2R max, \T, I_max_u
    KI2R min, \T, I_min_u
.endr
    F3 KF2R, prod, F_mul
    F2 KF2R, max, F_max
    F2 KF2R, min, F_min
    KF2R max, f2, s, H_max
    KF2R min, f2, s, H_min
    Z2B KZ2R, prod, Z_mul

// The sum of floats, added in NumPy's order, so that the last bit is NumPy's: fewer than 8 one
// after the other; up to 128 as eight sums side by side, put together in pairs; more than that
// as the sums of two halves, the first of them a multiple of 8 long.
// pk_pw_<kind>(x0 a, x1 how many, x2 step) -> the sum in <R>0
.macro PW T, R
    .p2align 2
_pk_pw_\T:
    cmp x1, #8
    b.hs 2f
    movi d0, #0
    cbz x1, 9f
1:  LD_\T 1, x0
    add x0, x0, x2
    fadd \R\()0, \R\()0, \R\()1
    subs x1, x1, #1
    b.ne 1b
9:  ret
2:  cmp x1, #128
    b.hi 6f
    LD_\T 16, x0
    add x0, x0, x2
    LD_\T 17, x0
    add x0, x0, x2
    LD_\T 18, x0
    add x0, x0, x2
    LD_\T 19, x0
    add x0, x0, x2
    LD_\T 20, x0
    add x0, x0, x2
    LD_\T 21, x0
    add x0, x0, x2
    LD_\T 22, x0
    add x0, x0, x2
    LD_\T 23, x0
    add x0, x0, x2
    and x4, x1, #7              // those left over after the eights
    sub x3, x1, x4
    subs x3, x3, #8
    b.eq 4f
3:  LD_\T 0, x0
    add x0, x0, x2
    LD_\T 1, x0
    add x0, x0, x2
    LD_\T 2, x0
    add x0, x0, x2
    LD_\T 3, x0
    add x0, x0, x2
    LD_\T 4, x0
    add x0, x0, x2
    LD_\T 5, x0
    add x0, x0, x2
    LD_\T 6, x0
    add x0, x0, x2
    LD_\T 7, x0
    add x0, x0, x2
    fadd \R\()16, \R\()16, \R\()0
    fadd \R\()17, \R\()17, \R\()1
    fadd \R\()18, \R\()18, \R\()2
    fadd \R\()19, \R\()19, \R\()3
    fadd \R\()20, \R\()20, \R\()4
    fadd \R\()21, \R\()21, \R\()5
    fadd \R\()22, \R\()22, \R\()6
    fadd \R\()23, \R\()23, \R\()7
    subs x3, x3, #8
    b.ne 3b
4:  fadd \R\()16, \R\()16, \R\()17
    fadd \R\()18, \R\()18, \R\()19
    fadd \R\()20, \R\()20, \R\()21
    fadd \R\()22, \R\()22, \R\()23
    fadd \R\()16, \R\()16, \R\()18
    fadd \R\()20, \R\()20, \R\()22
    fadd \R\()0, \R\()16, \R\()20
    cbz x4, 9f
5:  LD_\T 1, x0
    add x0, x0, x2
    fadd \R\()0, \R\()0, \R\()1
    subs x4, x4, #1
    b.ne 5b
9:  ret
6:  stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    lsr x3, x1, #1
    and x3, x3, #-8             // the first half
    sub x20, x1, x3
    madd x19, x3, x2, x0
    mov x21, x2
    mov x1, x3
    bl _pk_pw_\T
    str \R\()0, [sp, #-16]!
    mov x0, x19
    mov x1, x20
    mov x2, x21
    bl _pk_pw_\T
    ldr \R\()1, [sp], #16
    fadd \R\()0, \R\()1, \R\()0
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

    ENTER rsum, \T
    cbz x2, 9f
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x0
    mov x0, x1
    mov x1, x2
    mov x2, x3
    bl _pk_pw_\T
    LD_\T 1, x19
    fadd \R\()0, \R\()1, \R\()0
    ST_\T 0, x19
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
9:  ret
.endm
    PW f2, s
    PW f4, s
    PW f8, d

// ... of complex numbers: the same, with the real and the imaginary halves each summed.
// pk_pwz_<kind>(x0 a, x1 how many, x2 step) -> the sum in <R>0 and <R>1
.macro PWZ T, R
    .p2align 2
_pk_pwz_\T:
    cmp x1, #4
    b.hs 2f
    movi d0, #0
    movi d1, #0
    cbz x1, 9f
1:  ldp \R\()2, \R\()3, [x0]
    add x0, x0, x2
    fadd \R\()0, \R\()0, \R\()2
    fadd \R\()1, \R\()1, \R\()3
    subs x1, x1, #1
    b.ne 1b
9:  ret
2:  cmp x1, #64
    b.hi 6f
    ldp \R\()16, \R\()17, [x0]
    add x0, x0, x2
    ldp \R\()18, \R\()19, [x0]
    add x0, x0, x2
    ldp \R\()20, \R\()21, [x0]
    add x0, x0, x2
    ldp \R\()22, \R\()23, [x0]
    add x0, x0, x2
    and x4, x1, #3
    sub x3, x1, x4
    subs x3, x3, #4
    b.eq 4f
3:  ldp \R\()0, \R\()1, [x0]
    add x0, x0, x2
    ldp \R\()2, \R\()3, [x0]
    add x0, x0, x2
    ldp \R\()4, \R\()5, [x0]
    add x0, x0, x2
    ldp \R\()6, \R\()7, [x0]
    add x0, x0, x2
    fadd \R\()16, \R\()16, \R\()0
    fadd \R\()17, \R\()17, \R\()1
    fadd \R\()18, \R\()18, \R\()2
    fadd \R\()19, \R\()19, \R\()3
    fadd \R\()20, \R\()20, \R\()4
    fadd \R\()21, \R\()21, \R\()5
    fadd \R\()22, \R\()22, \R\()6
    fadd \R\()23, \R\()23, \R\()7
    subs x3, x3, #4
    b.ne 3b
4:  fadd \R\()16, \R\()16, \R\()18
    fadd \R\()20, \R\()20, \R\()22
    fadd \R\()17, \R\()17, \R\()19
    fadd \R\()21, \R\()21, \R\()23
    fadd \R\()0, \R\()16, \R\()20
    fadd \R\()1, \R\()17, \R\()21
    cbz x4, 9f
5:  ldp \R\()2, \R\()3, [x0]
    add x0, x0, x2
    fadd \R\()0, \R\()0, \R\()2
    fadd \R\()1, \R\()1, \R\()3
    subs x4, x4, #1
    b.ne 5b
9:  ret
6:  stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    and x3, x1, #-8             // the first half, in halves of numbers: a multiple of 8 of them
    lsr x3, x3, #1
    sub x20, x1, x3
    madd x19, x3, x2, x0
    mov x21, x2
    mov x1, x3
    bl _pk_pwz_\T
    stp \R\()0, \R\()1, [sp, #-16]!
    mov x0, x19
    mov x1, x20
    mov x2, x21
    bl _pk_pwz_\T
    ldp \R\()2, \R\()3, [sp], #16
    fadd \R\()0, \R\()2, \R\()0
    fadd \R\()1, \R\()3, \R\()1
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

    ENTER rsum, \T
    cbz x2, 9f
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x0
    mov x0, x1
    mov x1, x2
    mov x2, x3
    bl _pk_pwz_\T
    ldp \R\()2, \R\()3, [x19]
    fadd \R\()0, \R\()2, \R\()0
    fadd \R\()1, \R\()3, \R\()1
    stp \R\()0, \R\()1, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
9:  ret
.endm
    PWZ c8, s
    PWZ c16, d

// Where the largest and the smallest are: pk_argmax_<kind>(x0 a, x1 how many, x2 step) -> its
// place. The first of equals; for floats, the first that is not a number wins.
.macro ARGI name, T, cond
    ENTER arg\name, \T
    mov x4, #0                  // the place of the best so far
    LD_\T 9, x0
    mov x5, #1
    cmp x1, #1
    b.ls 9f
1:  add x0, x0, x2
    LD_\T 10, x0
    cmp x10, x9
    csel x9, x10, x9, \cond
    csel x4, x5, x4, \cond
    add x5, x5, #1
    cmp x5, x1
    b.lo 1b
9:  mov x0, x4
    ret
.endm
.irp T, i1, i2, i4, i8
    ARGI max, \T, gt
    ARGI min, \T, lt
.endr
.irp T, b1, u1, u2, u4, u8
    ARGI max, \T, hi
    ARGI min, \T, lo
.endr
.macro ARGF name, T, R, keep
    ENTER arg\name, \T
    mov x4, #0
    LD_\T 0, x0
    fcmp \R\()0, \R\()0
    b.vs 9f
    mov x5, #1
    cmp x1, #1
    b.ls 9f
1:  add x0, x0, x2
    LD_\T 1, x0
    fcmp \R\()1, \R\()0
    b.\keep 2f                  // not better: the best stays
    fmov \R\()0, \R\()1
    mov x4, x5
    fcmp \R\()1, \R\()1
    b.vs 9f
2:  add x5, x5, #1
    cmp x5, x1
    b.lo 1b
9:  mov x0, x4
    ret
.endm
    ARGF max, f2, s, ls
    ARGF max, f4, s, ls
    ARGF max, f8, d, ls
    ARGF min, f2, s, ge
    ARGF min, f4, s, ge
    ARGF min, f8, d, ge

// a loop noted something: the bits are kept for whoever asked for the loop
    .p2align 2
_pk_flag:
    adrp x9, _pk_flags@PAGE
    ldr x10, [x9, _pk_flags@PAGEOFF]
    orr x10, x10, x15
    str x10, [x9, _pk_flags@PAGEOFF]
    ret

    .globl _pk_flags
    .data
    .p2align 3
_pk_flags:
    .quad 0                 // 1: a whole number divided by zero; 4: a quotient that does not fit; 8: a whole number to a power below zero
    .text

// ---- casts: every kind of number to every other ------------------------------------------------
// The number is read into its family's registers: whole numbers in x9, floats as a double in
// d0, complex as two doubles in d0 and d1. CS_<family>_<kind> stores it as the kind.

.macro CL_f2
    ldr h0, [x1]
    fcvt d0, h0
.endm
.macro CL_f4
    ldr s0, [x1]
    fcvt d0, s0
.endm
.macro CL_f8
    ldr d0, [x1]
.endm
.macro CL_c8
    ldp s0, s1, [x1]
    fcvt d0, s0
    fcvt d1, s1
.endm
.macro CL_c16
    ldp d0, d1, [x1]
.endm
.irp T, b1, i1, u1, i2, u2, i4, u4, i8, u8
.macro CL_\T
    LD_\T 9, x1
.endm
.endr

// from a whole number (I), or one from 0 that fills 64 bits (U)
.macro CS_I_b1
    cmp x9, #0
    cset w9, ne
    strb w9, [x0]
.endm
.macro CS_I_i1
    strb w9, [x0]
.endm
.macro CS_I_u1
    strb w9, [x0]
.endm
.macro CS_I_i2
    strh w9, [x0]
.endm
.macro CS_I_u2
    strh w9, [x0]
.endm
.macro CS_I_i4
    str w9, [x0]
.endm
.macro CS_I_u4
    str w9, [x0]
.endm
.macro CS_I_i8
    str x9, [x0]
.endm
.macro CS_I_u8
    str x9, [x0]
.endm
.macro CS_I_f2
    scvtf s0, x9
    fcvt h0, s0
    str h0, [x0]
.endm
.macro CS_I_f4
    scvtf s0, x9
    str s0, [x0]
.endm
.macro CS_I_f8
    scvtf d0, x9
    str d0, [x0]
.endm
.macro CS_I_c8
    scvtf s0, x9
    str s0, [x0]
    str wzr, [x0, #4]
.endm
.macro CS_I_c16
    scvtf d0, x9
    str d0, [x0]
    str xzr, [x0, #8]
.endm
.irp T, b1, i1, u1, i2, u2, i4, u4, i8, u8
.macro CS_U_\T
    CS_I_\T
.endm
.endr
.macro CS_U_f2
    ucvtf s0, x9
    fcvt h0, s0
    str h0, [x0]
.endm
.macro CS_U_f4
    ucvtf s0, x9
    str s0, [x0]
.endm
.macro CS_U_f8
    ucvtf d0, x9
    str d0, [x0]
.endm
.macro CS_U_c8
    ucvtf s0, x9
    str s0, [x0]
    str wzr, [x0, #4]
.endm
.macro CS_U_c16
    ucvtf d0, x9
    str d0, [x0]
    str xzr, [x0, #8]
.endm

// from a float
.macro CS_F_b1
    fcmp d0, #0.0
    cset w9, ne
    strb w9, [x0]
.endm
.macro CS_F_i1
    fcvtzs w9, d0
    strb w9, [x0]
.endm
.macro CS_F_u1
    fcvtzs w9, d0
    strb w9, [x0]
.endm
.macro CS_F_i2
    fcvtzs w9, d0
    strh w9, [x0]
.endm
.macro CS_F_u2
    fcvtzs w9, d0
    strh w9, [x0]
.endm
.macro CS_F_i4
    fcvtzs w9, d0
    str w9, [x0]
.endm
.macro CS_F_u4
    fcvtzu w9, d0
    str w9, [x0]
.endm
.macro CS_F_i8
    fcvtzs x9, d0
    str x9, [x0]
.endm
.macro CS_F_u8
    fcvtzu x9, d0
    str x9, [x0]
.endm
.macro CS_F_f2
    fcvt h0, d0
    str h0, [x0]
.endm
.macro CS_F_f4
    fcvt s0, d0
    str s0, [x0]
.endm
.macro CS_F_f8
    str d0, [x0]
.endm
.macro CS_F_c8
    fcvt s0, d0
    str s0, [x0]
    str wzr, [x0, #4]
.endm
.macro CS_F_c16
    str d0, [x0]
    str xzr, [x0, #8]
.endm

// from a complex number: its real half, but for true-or-false and complex
.irp T, i1, u1, i2, u2, i4, u4, i8, u8, f2, f4, f8
.macro CS_Z_\T
    CS_F_\T
.endm
.endr
.macro CS_Z_b1
    NZ d, 0, 1, 9
    strb w9, [x0]
.endm
.macro CS_Z_c8
    fcvt s0, d0
    fcvt s1, d1
    stp s0, s1, [x0]
.endm
.macro CS_Z_c16
    stp d0, d1, [x0]
.endm

.macro CAST S, C, D
    .p2align 2
_pk_cast_\S\()_\D:
    cbz x2, 9f
1:  CL_\S
    add x1, x1, x4
    CS_\C\()_\D
    add x0, x0, x3
    subs x2, x2, #1
    b.ne 1b
9:  ret
.endm

.macro CASTS_TO D
    .irp S, b1, i1, u1, i2, u2, i4, u4, i8
    CAST \S, I, \D
    .endr
    CAST u8, U, \D
    .irp S, f2, f4, f8
    CAST \S, F, \D
    .endr
    .irp S, c8, c16
    CAST \S, Z, \D
    .endr
.endm
.irp D, b1, i1, u1, i2, u2, i4, u4, i8, u8, f2, f4, f8, c8, c16
    CASTS_TO \D
.endr

// pk_cast(to, from, how many, to's step, from's step, 16 * from's kind + to's kind)
    .globl _pk_cast
    .p2align 2
_pk_cast:
    adrp x9, _pk_casts@PAGE
    add x9, x9, _pk_casts@PAGEOFF
    ldr x9, [x9, x5, lsl #3]
    br x9

// pk_pick(to, from, which, how many, bytes of one) -> how many were kept: the numbers of `from`
// where `which` is true, one after the other. Every number is stored where it would go and
// only the count of trues so far decides where the next lands, so nothing waits on a branch.
// For numbers of 8 bytes, eight at a time: where none is wanted they are not even read, where
// all are they are copied. Up to seven numbers past the last kept one are written.
    .globl _pk_pick
    .p2align 4
_pk_pick:
    mov x5, x0
    cmp x4, #8
    b.ne 20f
    mov x10, #0x0101010101010101
    subs x3, x3, #8
    b.lt 5f
1:  ldr x6, [x2], #8
    cbz x6, 3f                      // none of the eight
    cmp x6, x10
    b.eq 4f                         // all of them
    mul x7, x6, x10                 // byte k: how many of the first k + 1 are kept
    ldp d0, d1, [x1]
    ldp d2, d3, [x1, #16]
    ldp d4, d5, [x1, #32]
    ldp d6, d7, [x1, #48]
    str d0, [x5]
    and x9, x7, #0xff
    str d1, [x5, x9, lsl #3]
    ubfx x9, x7, #8, #8
    str d2, [x5, x9, lsl #3]
    ubfx x9, x7, #16, #8
    str d3, [x5, x9, lsl #3]
    ubfx x9, x7, #24, #8
    str d4, [x5, x9, lsl #3]
    ubfx x9, x7, #32, #8
    str d5, [x5, x9, lsl #3]
    ubfx x9, x7, #40, #8
    str d6, [x5, x9, lsl #3]
    ubfx x9, x7, #48, #8
    str d7, [x5, x9, lsl #3]
    lsr x9, x7, #56
    add x5, x5, x9, lsl #3
3:  add x1, x1, #64
    subs x3, x3, #8
    b.ge 1b
    b 5f
4:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    stp q0, q1, [x5]
    stp q2, q3, [x5, #32]
    add x5, x5, #64
    b 3b
5:  adds x3, x3, #8
    b.eq 9f
6:  ldrb w6, [x2], #1
    ldr x7, [x1], #8
    str x7, [x5]
    add x5, x5, x6, lsl #3
    subs x3, x3, #1
    b.ne 6b
    b 9f
20: cbz x3, 9f
    cmp x4, #4
    b.eq 24f
    cmp x4, #1
    b.eq 21f
    cmp x4, #2
    b.eq 22f
26: ldrb w6, [x2], #1               // 16 bytes each
    ldp x7, x9, [x1], #16
    stp x7, x9, [x5]
    add x5, x5, x6, lsl #4
    subs x3, x3, #1
    b.ne 26b
    b 9f
24: ldrb w6, [x2], #1
    ldr w7, [x1], #4
    str w7, [x5]
    add x5, x5, x6, lsl #2
    subs x3, x3, #1
    b.ne 24b
    b 9f
22: ldrb w6, [x2], #1
    ldrh w7, [x1], #2
    strh w7, [x5]
    add x5, x5, x6, lsl #1
    subs x3, x3, #1
    b.ne 22b
    b 9f
21: ldrb w6, [x2], #1
    ldrb w7, [x1], #1
    strb w7, [x5]
    add x5, x5, x6
    subs x3, x3, #1
    b.ne 21b
9:  sub x0, x5, x0
    udiv x0, x0, x4
    ret

// Numbers picked by their places, and put at places.
// pk_pickat<bytes>(x0 to, x1 from, x2 the places (64-bit whole numbers), x3 how many, x4 how many
// `from` has) -> -1, or which place is the first that `from` does not have. A place below zero
// counts from the end.
// pk_putat<bytes>(x0 to, x1 from, x2 the places, x3 how many, x4 how many `to` has, x5 from's step):
// the other way; where a place comes twice the later number stays.
.macro PLACE
    ldr x6, [x2, x7, lsl #3]
    cmp x6, #0
    add x9, x6, x4
    csel x6, x9, x6, lt
    cmp x6, x4
    b.hs 9f
.endm
.macro PICKAT size, load, store, reg, shift
    .globl _pk_pickat\size
    .p2align 2
_pk_pickat\size:
    mov x7, #0
    cbz x3, 8f
1:  PLACE
    \load \reg\()10, [x1, x6, lsl #\shift]
    \store \reg\()10, [x0], #\size
    add x7, x7, #1
    cmp x7, x3
    b.lo 1b
8:  mov x0, #-1
    ret
9:  mov x0, x7
    ret
    .globl _pk_putat\size
    .p2align 2
_pk_putat\size:
    mov x7, #0
    cbz x3, 8f
1:  PLACE
    \load \reg\()10, [x1]
    add x1, x1, x5
    \store \reg\()10, [x0, x6, lsl #\shift]
    add x7, x7, #1
    cmp x7, x3
    b.lo 1b
8:  mov x0, #-1
    ret
9:  mov x0, x7
    ret
.endm
    PICKAT 1, ldrb, strb, w, 0
    PICKAT 2, ldrh, strh, w, 1
    PICKAT 4, ldr, str, w, 2
    PICKAT 8, ldr, str, x, 3
    .globl _pk_pickat16
    .p2align 2
_pk_pickat16:
    mov x7, #0
    cbz x3, 8f
1:  PLACE
    add x9, x1, x6, lsl #4
    ldp x10, x11, [x9]
    stp x10, x11, [x0], #16
    add x7, x7, #1
    cmp x7, x3
    b.lo 1b
8:  mov x0, #-1
    ret
9:  mov x0, x7
    ret
    .globl _pk_putat16
    .p2align 2
_pk_putat16:
    mov x7, #0
    cbz x3, 8f
1:  PLACE
    ldp x10, x11, [x1]
    add x1, x1, x5
    add x9, x0, x6, lsl #4
    stp x10, x11, [x9]
    add x7, x7, #1
    cmp x7, x3
    b.lo 1b
8:  mov x0, #-1
    ret
9:  mov x0, x7
    ret

// pk_addat_<kind>(x0 to, x1 from, x2 the places, x3 how many, x4 from's step): each number added
// to the one at its place; a place that comes twice gets both. The places are in range.
.macro ADDAT_I T, size
    ENTER addat, \T
    cbz x3, 9f
    mov x7, #\size
1:  ldr x6, [x2], #8
    madd x6, x6, x7, x0
    LD_\T 9, x6
    LD_\T 10, x1
    add x1, x1, x4
    add x9, x9, x10
    ST_\T 9, x6
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm
.macro ADDAT_F T, R, size
    ENTER addat, \T
    cbz x3, 9f
    mov x7, #\size
1:  ldr x6, [x2], #8
    madd x6, x6, x7, x0
    LD_\T 0, x6
    LD_\T 1, x1
    add x1, x1, x4
    fadd \R\()0, \R\()0, \R\()1
    ST_\T 0, x6
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm
.macro ADDAT_Z T, R, size
    ENTER addat, \T
    cbz x3, 9f
    mov x7, #\size
1:  ldr x6, [x2], #8
    madd x6, x6, x7, x0
    ldp \R\()0, \R\()1, [x6]
    ldp \R\()2, \R\()3, [x1]
    add x1, x1, x4
    fadd \R\()0, \R\()0, \R\()2
    fadd \R\()1, \R\()1, \R\()3
    stp \R\()0, \R\()1, [x6]
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm
    ADDAT_I i1, 1
    ADDAT_I u1, 1
    ADDAT_I i2, 2
    ADDAT_I u2, 2
    ADDAT_I i4, 4
    ADDAT_I u4, 4
    ADDAT_I i8, 8
    ADDAT_I u8, 8
    ADDAT_F f2, s, 2
    ADDAT_F f4, s, 4
    ADDAT_F f8, d, 8
    ADDAT_Z c8, s, 8
    ADDAT_Z c16, d, 16

// Accelerate's matrix product of float32: its two factors are single floats (1 and 0), which
// is all that keeps it from being called directly. The other arguments pass through.
    .globl _pk_sgemm
    .p2align 2
_pk_sgemm:
    fmov s0, #1.0
    movi d1, #0
    b _cblas_sgemm

// ... and added to what is already there (both factors 1)
    .globl _pk_sgemm_more
    .p2align 2
_pk_sgemm_more:
    fmov s0, #1.0
    fmov s1, #1.0
    b _cblas_sgemm

// pk_scale_f4(x0 to, x1 from, x2 how many, x3 -> the factor, a float32)
    .globl _pk_scale_f4
    .p2align 4
_pk_scale_f4:
    ld1r {v7.4s}, [x3]
    subs x2, x2, #16
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    fmul v0.4s, v0.4s, v7.4s
    fmul v1.4s, v1.4s, v7.4s
    fmul v2.4s, v2.4s, v7.4s
    fmul v3.4s, v3.4s, v7.4s
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x2, x2, #16
    b.hs 1b
2:  adds x2, x2, #16
    b.eq 9f
3:  ldr s0, [x1], #4
    fmul s0, s0, s7
    str s0, [x0], #4
    subs x2, x2, #1
    b.ne 3b
9:  ret

// pk_fill_f4(x0 to, x1 how many, x2 the bits of the number)
    .globl _pk_fill_f4
    .p2align 4
_pk_fill_f4:
    dup v0.4s, w2
    subs x1, x1, #8
    b.lo 2f
1:  stp q0, q0, [x0], #32
    subs x1, x1, #8
    b.hs 1b
2:  adds x1, x1, #8
    b.eq 9f
3:  str s0, [x0], #4
    subs x1, x1, #1
    b.ne 3b
9:  ret

// pk_softmax_back_f4(x0 to, x1 the gradient g, x2 the probabilities y, x3 how many): one row,
// to = (g - sum(g * y)) * y
    .globl _pk_softmax_back_f4
    .p2align 4
_pk_softmax_back_f4:
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    mov x4, x1
    mov x5, x2
    subs x6, x3, #16
    b.lo 2f
1:  ldp q0, q1, [x4], #32
    ldp q2, q3, [x4], #32
    ldp q4, q5, [x5], #32
    ldp q6, q7, [x5], #32
    fmla v16.4s, v0.4s, v4.4s
    fmla v17.4s, v1.4s, v5.4s
    fmla v18.4s, v2.4s, v6.4s
    fmla v19.4s, v3.4s, v7.4s
    subs x6, x6, #16
    b.hs 1b
2:  fadd v16.4s, v16.4s, v17.4s
    fadd v18.4s, v18.4s, v19.4s
    fadd v16.4s, v16.4s, v18.4s
    faddp v16.4s, v16.4s, v16.4s
    faddp s16, v16.2s
    adds x6, x6, #16
    b.eq 4f
3:  ldr s0, [x4], #4
    ldr s4, [x5], #4
    fmadd s16, s0, s4, s16
    subs x6, x6, #1
    b.ne 3b
4:  dup v16.4s, v16.s[0]
    subs x3, x3, #16
    b.lo 6f
5:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q4, q5, [x2], #32
    ldp q6, q7, [x2], #32
    fsub v0.4s, v0.4s, v16.4s
    fsub v1.4s, v1.4s, v16.4s
    fsub v2.4s, v2.4s, v16.4s
    fsub v3.4s, v3.4s, v16.4s
    fmul v0.4s, v0.4s, v4.4s
    fmul v1.4s, v1.4s, v5.4s
    fmul v2.4s, v2.4s, v6.4s
    fmul v3.4s, v3.4s, v7.4s
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x3, x3, #16
    b.hs 5b
6:  adds x3, x3, #16
    b.eq 9f
7:  ldr s0, [x1], #4
    ldr s4, [x2], #4
    fsub s0, s0, s16
    fmul s0, s0, s4
    str s0, [x0], #4
    subs x3, x3, #1
    b.ne 7b
9:  ret

// pk_t_rest(x0 -> [w][], x1 the kind, f4 or f8): puts 1 - w after w
    .globl _pk_t_rest
    .p2align 2
_pk_t_rest:
    cmp x1, #10
    b.ne 1f
    ldr s0, [x0]
    fmov s1, #1.0
    fsub s1, s1, s0
    str s1, [x0, #4]
    ret
1:  ldr d0, [x0]
    fmov d1, #1.0
    fsub d1, d1, d0
    str d1, [x0, #8]
    ret

// pk_axpy_<kind>(x0 to, x1 x, x2 y, x3 how many, x4 -> a): x + a * y, rounded once
.macro AXPY T, R, V, per, size
    .globl _pk_axpy_\T
    .p2align 4
_pk_axpy_\T:
    ld1r {v7.\V}, [x4]
    subs x3, x3, #4 * \per
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q4, q5, [x2], #32
    ldp q6, q16, [x2], #32
    fmla v0.\V, v4.\V, v7.\V
    fmla v1.\V, v5.\V, v7.\V
    fmla v2.\V, v6.\V, v7.\V
    fmla v3.\V, v16.\V, v7.\V
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x3, x3, #4 * \per
    b.hs 1b
2:  adds x3, x3, #4 * \per
    b.eq 9f
3:  ldr \R\()0, [x1], #\size
    ldr \R\()4, [x2], #\size
    fmadd \R\()0, \R\()4, \R\()7, \R\()0
    str \R\()0, [x0], #\size
    subs x3, x3, #1
    b.ne 3b
9:  ret

// pk_lerp_<kind>(x0 to, x1 x, x2 y, x3 how many, x4 -> [w][1 - w]): from x towards y by w
    .globl _pk_lerp_\T
    .p2align 4
_pk_lerp_\T:
    ldp \R\()6, \R\()7, [x4]
    fmov \R\()5, #0.5
    fcmp \R\()6, \R\()5
    b.ge 5f
    dup v6.\V, v6.\R[0]
    subs x3, x3, #\per
    b.lo 2f
1:  ldr q0, [x1], #16
    ldr q1, [x2], #16
    fsub v1.\V, v1.\V, v0.\V
    fmla v0.\V, v1.\V, v6.\V
    str q0, [x0], #16
    subs x3, x3, #\per
    b.hs 1b
2:  adds x3, x3, #\per
    b.eq 9f
3:  ldr \R\()0, [x1], #\size
    ldr \R\()1, [x2], #\size
    fsub \R\()1, \R\()1, \R\()0
    fmadd \R\()0, \R\()1, \R\()6, \R\()0
    str \R\()0, [x0], #\size
    subs x3, x3, #1
    b.ne 3b
    ret
5:  dup v7.\V, v7.\R[0]
    subs x3, x3, #\per
    b.lo 7f
6:  ldr q0, [x1], #16
    ldr q1, [x2], #16
    fsub v2.\V, v1.\V, v0.\V
    fmls v1.\V, v2.\V, v7.\V
    str q1, [x0], #16
    subs x3, x3, #\per
    b.hs 6b
7:  adds x3, x3, #\per
    b.eq 9f
8:  ldr \R\()0, [x1], #\size
    ldr \R\()1, [x2], #\size
    fsub \R\()2, \R\()1, \R\()0
    fmsub \R\()1, \R\()2, \R\()7, \R\()1
    str \R\()1, [x0], #\size
    subs x3, x3, #1
    b.ne 8b
9:  ret

// pk_addcmul_<kind>(x0 to, x1 x, x2 y, x3 z, x4 how many, x5 -> a): x + a * y * z, in steps of
// their own two vectors at a time, and with the last one fused for the numbers left over
    .globl _pk_addcmul_\T
    .p2align 4
_pk_addcmul_\T:
    ld1r {v7.\V}, [x5]
    subs x4, x4, #2 * \per
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x2], #32
    ldp q4, q5, [x3], #32
    fmul v2.\V, v7.\V, v2.\V
    fmul v3.\V, v7.\V, v3.\V
    fmul v2.\V, v2.\V, v4.\V
    fmul v3.\V, v3.\V, v5.\V
    fadd v0.\V, v0.\V, v2.\V
    fadd v1.\V, v1.\V, v3.\V
    stp q0, q1, [x0], #32
    subs x4, x4, #2 * \per
    b.hs 1b
2:  adds x4, x4, #2 * \per
    b.eq 9f
3:  ldr \R\()0, [x1], #\size
    ldr \R\()2, [x2], #\size
    ldr \R\()4, [x3], #\size
    fmul \R\()2, \R\()7, \R\()2
    fmadd \R\()0, \R\()2, \R\()4, \R\()0
    str \R\()0, [x0], #\size
    subs x4, x4, #1
    b.ne 3b
9:  ret
.endm
    AXPY f4, s, 4s, 4, 4
    AXPY f8, d, 2d, 2, 8

// pk_t_nll(log-probabilities, targets, rows, n, ignore, x5 -> where the loss goes) -> how many rows
// counted: pk_n_nll, for a caller that takes the float32 from memory
    .globl _pk_t_nll
    .p2align 2
_pk_t_nll:
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x5
    bl _pk_n_nll
    str s0, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
    .globl _pk_t_nll_f8
    .p2align 2
_pk_t_nll_f8:
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x5
    bl _pk_n_nll_f8
    str d0, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
// pk_t_over(x0 to, x1 -> a float32, x2 a whole number): the one over the other
    .globl _pk_t_over
    .p2align 2
_pk_t_over:
    ldr s0, [x1]
    scvtf s1, x2
    fdiv s0, s0, s1
    str s0, [x0]
    ret
    .globl _pk_t_over_f8
    .p2align 2
_pk_t_over_f8:
    ldr d0, [x1]
    scvtf d1, x2
    fdiv d0, d0, d1
    str d0, [x0]
    ret

// pk_each_<kind>(x0 to, x1 from, x2 how many, x3 a function of the C library): it, of every number
.macro EACHF T, R, size
    .globl _pk_each_\T
    .p2align 2
_pk_each_\T:
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    cbz x21, 9f
1:  ldr \R\()0, [x20], #\size
    blr x22
    str \R\()0, [x19], #\size
    subs x21, x21, #1
    b.ne 1b
9:  ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
.endm
    EACHF f4, s, 4
    EACHF f8, d, 8

// 1 / (1 + exp(-x)) of one number, as pk_each takes a function
    .p2align 2
    .globl _pk_one_sigmoid_f4
_pk_one_sigmoid_f4:
    stp x29, x30, [sp, #-16]!
    fneg s0, s0
    bl _expf
    fmov s1, #1.0
    fadd s0, s0, s1
    fdiv s0, s1, s0
    ldp x29, x30, [sp], #16
    ret
    .p2align 2
    .globl _pk_one_sigmoid_f8
_pk_one_sigmoid_f8:
    stp x29, x30, [sp, #-16]!
    fneg d0, d0
    bl _exp
    fmov d1, #1.0
    fadd d0, d0, d1
    fdiv d0, d1, d0
    ldp x29, x30, [sp], #16
    ret

// pk_put<bytes>(x0 to, x1 mask, x2 a, x3 how many, x4 mask's step, x5 a's step): a, where the mask
// (a byte each) is true; what is there already stays elsewhere
.macro PUTS size, load, store, reg
    .p2align 4
_pk_put_\size:
    cbz x3, 9f
1:  ldrb w9, [x1]
    \load \reg\()10, [x2]
    \load \reg\()11, [x0]
    cmp w9, #0
    csel \reg\()10, \reg\()10, \reg\()11, ne
    \store \reg\()10, [x0], #\size
    add x1, x1, x4
    add x2, x2, x5
    subs x3, x3, #1
    b.ne 1b
9:  ret
.endm
    PUTS 1, ldrb, strb, w
    PUTS 2, ldrh, strh, w
    .p2align 4
_pk_put_4:
    cmp x4, #1                      // the mask in order, and a one number or in order: 8 at a time
    b.ne 5f
    cbz x5, 2f
    cmp x5, #4
    b.ne 5f
2:  ld1r {v6.4s}, [x2]
    mov v7.16b, v6.16b
    subs x3, x3, #8
    b.lo 4f
3:  ldr d0, [x1], #8
    cmtst v0.8b, v0.8b, v0.8b
    sshll v0.8h, v0.8b, #0
    sshll2 v1.4s, v0.8h, #0
    sshll v0.4s, v0.4h, #0
    cbz x5, 31f
    ldp q6, q7, [x2], #32
31: ldp q2, q3, [x0]
    bif v6.16b, v2.16b, v0.16b
    bif v7.16b, v3.16b, v1.16b
    stp q6, q7, [x0], #32
    cbnz x5, 32f
    ld1r {v6.4s}, [x2]
    mov v7.16b, v6.16b
32: subs x3, x3, #8
    b.hs 3b
4:  adds x3, x3, #8
5:  cbz x3, 9f
1:  ldrb w9, [x1]
    ldr w10, [x2]
    ldr w11, [x0]
    cmp w9, #0
    csel w10, w10, w11, ne
    str w10, [x0], #4
    add x1, x1, x4
    add x2, x2, x5
    subs x3, x3, #1
    b.ne 1b
9:  ret
    PUTS 8, ldr, str, x
    .p2align 4
_pk_put_16:
    cbz x3, 9f
1:  ldrb w9, [x1]
    cbz w9, 2f
    ldr q0, [x2]
    str q0, [x0]
2:  add x0, x0, #16
    add x1, x1, x4
    add x2, x2, x5
    subs x3, x3, #1
    b.ne 1b
9:  ret
    .section __DATA,__data
    .p2align 3
    .globl _pk_puts
_pk_puts:                               // by how many bytes a number has
    .quad 0, _pk_put_1, _pk_put_2, 0, _pk_put_4, 0, 0, 0, _pk_put_8, 0, 0, 0, 0, 0, 0, 0, _pk_put_16
    .text

// an entry of a table: the fast loop of _front.fast.s where there is one (that file comes first),
// or the one of this file
.macro Q name, T
    .ifc \name, 0
    .quad 0
    .else
    .ifdef _pk_q_\name\()_\T
    .quad _pk_q_\name\()_\T
    .else
    .quad _pk_\name\()_\T
    .endif
    .endif
.endm
.macro ROW bools, wholes, floats, complexes
    Q \bools, b1
    .irp T, i1, u1, i2, u2, i4, u4, i8, u8
    Q \wholes, \T
    .endr
    .irp T, f2, f4, f8
    Q \floats, \T
    .endr
    .irp T, c8, c16
    Q \complexes, \T
    .endr
    .quad 0, 0
.endm

// ---- order ---------------------------------------------------------------------------------------

// pk_fkeys(x0 p, x1 n, x2 not 0: the two zeros are equal): float64 numbers as whole numbers in the
// same order, what is not a number after all others
    .globl _pk_fkeys
    .p2align 4
_pk_fkeys:
    cbz x1, 9f
    mov x4, #0x7fffffffffffffff
    mov x5, #0x8000000000000000
1:  ldr d0, [x0]
    fmov x3, d0
    fcmp d0, d0
    asr x6, x3, #63
    and x6, x6, x4
    eor x6, x3, x6
    csel x6, x4, x6, vs
    cbz x2, 2f
    cmp x3, x5
    csel x6, xzr, x6, eq
2:  str x6, [x0], #8
    subs x1, x1, #1
    b.ne 1b
9:  ret

// pk_flip(x0 p, x1 n): the highest bit of each 64-bit number turned over
    .globl _pk_flip
    .p2align 4
_pk_flip:
    cbz x1, 9f
1:  ldr x2, [x0]
    eor x2, x2, #0x8000000000000000
    str x2, [x0], #8
    subs x1, x1, #1
    b.ne 1b
9:  ret

// pk_iota(x0 to, x1 n, x2 start, x3 step)
    .globl _pk_iota
    .p2align 4
_pk_iota:
    cbz x1, 9f
1:  str x2, [x0], #8
    add x2, x2, x3
    subs x1, x1, #1
    b.ne 1b
9:  ret

// pk_counts(x0 p, x1 n, x2 counts): how often each byte comes in each of the 8 places: 8 tables of 256
    .globl _pk_counts
    .p2align 4
_pk_counts:
    cbz x1, 9f
1:  ldr x3, [x0], #8
    mov x5, x2
    .rept 8
    and x4, x3, #255
    lsr x3, x3, #8
    ldr x6, [x5, x4, lsl #3]
    add x6, x6, #1
    str x6, [x5, x4, lsl #3]
    add x5, x5, #2048
    .endr
    subs x1, x1, #1
    b.ne 1b
9:  ret

// pk_scatter2(x0 keys to, x1 places to, x2 keys, x3 places, x4 n, x5 table, x6 shift)
    .globl _pk_scatter2
    .p2align 4
_pk_scatter2:
    cbz x4, 9f
1:  ldr x7, [x2], #8
    ldr x8, [x3], #8
    lsr x9, x7, x6
    and x9, x9, #255
    ldr x10, [x5, x9, lsl #3]
    add x11, x10, #1
    str x11, [x5, x9, lsl #3]
    str x7, [x0, x10, lsl #3]
    str x8, [x1, x10, lsl #3]
    subs x4, x4, #1
    b.ne 1b
9:  ret

// pk_insert2(x0 keys, x1 places, x2 n): by insertion, equal keys in the order they came
    .globl _pk_insert2
    .p2align 4
_pk_insert2:
    mov x3, #1
1:  cmp x3, x2
    b.hs 9f
    ldr x4, [x0, x3, lsl #3]
    ldr x5, [x1, x3, lsl #3]
    mov x6, x3
2:  sub x7, x6, #1
    ldr x8, [x0, x7, lsl #3]
    cmp x8, x4
    b.le 3f
    ldr x9, [x1, x7, lsl #3]
    str x8, [x0, x6, lsl #3]
    str x9, [x1, x6, lsl #3]
    mov x6, x7
    cbnz x6, 2b
3:  str x4, [x0, x6, lsl #3]
    str x5, [x1, x6, lsl #3]
    add x3, x3, #1
    b 1b
9:  ret

// pk_find(x0 to, x1 keys in order, x2 how many, x3 what to find, x4 how many, x5 not 0: after equals)
    .globl _pk_find
    .p2align 4
_pk_find:
    cbz x4, 9f
1:  ldr x6, [x3], #8
    mov x7, #0                      // the first place it can be
    mov x8, x2                      // how many places are left
2:  cbz x8, 4f
    lsr x9, x8, #1
    add x10, x7, x9
    ldr x11, [x1, x10, lsl #3]
    cmp x11, x6
    cset w12, lt                    // 1: it comes later
    cset w13, eq
    cmp x5, #0
    csel w13, w13, wzr, ne
    orr w12, w12, w13
    add x10, x10, #1
    sub x13, x8, x9
    sub x13, x13, #1
    cmp w12, #0
    csel x7, x10, x7, ne
    csel x8, x13, x9, ne
    b 2b
4:  str x7, [x0], #8
    subs x4, x4, #1
    b.ne 1b
9:  ret

// pk_run<add|mul>_<kind>(x0 p, x1 step, x2 n): each number taken with all before it, where they are
.macro RUN_I name, T, body
    ENTER run\name, \T
    cbz x2, 9f
    LD_\T 9, x0
1:  subs x2, x2, #1
    b.eq 9f
    add x0, x0, x1
    LD_\T 10, x0
    \body \T
    mov x3, x0
    ST_\T 9, x3
    LD_\T 9, x0
    b 1b
9:  ret
.endm
.macro RUN_F name, T, R, body
    ENTER run\name, \T
    cbz x2, 9f
    LD_\T 0, x0
1:  subs x2, x2, #1
    b.eq 9f
    add x0, x0, x1
    LD_\T 1, x0
    \body \R
    mov x3, x0
    ST_\T 0, x3
    LD_\T 0, x0
    b 1b
9:  ret
.endm
.macro RUN_Z name, T, R, body
    ENTER run\name, \T
    cbz x2, 9f
    ldp \R\()0, \R\()1, [x0]
1:  subs x2, x2, #1
    b.eq 9f
    add x0, x0, x1
    ldp \R\()2, \R\()3, [x0]
    \body \R
    stp \R\()0, \R\()1, [x0]
    b 1b
9:  ret
.endm
.macro RUN_FAST name, T, r, R, size, op
    ENTER run\name, \T
    cbz x2, 9f
    ldr \r\()9, [x0]
    subs x2, x2, #1
    b.eq 9f
    cmp x1, #\size
    b.ne 2f
1:  ldr \r\()10, [x0, #\size]!
    \op \r\()9, \r\()9, \r\()10
    str \r\()9, [x0]
    subs x2, x2, #1
    b.ne 1b
    ret
2:  add x0, x0, x1
    ldr \r\()10, [x0]
    \op \r\()9, \r\()9, \r\()10
    str \r\()9, [x0]
    subs x2, x2, #1
    b.ne 2b
9:  ret
.endm
.irp T, i1, u1, i2, u2
    RUN_I add, \T, I_add
    RUN_I mul, \T, I_mul
.endr
    RUN_FAST add, i4, w, w, 4, add
    RUN_FAST mul, i4, w, w, 4, mul
    RUN_FAST add, u4, w, w, 4, add
    RUN_FAST mul, u4, w, w, 4, mul
    RUN_FAST add, i8, x, x, 8, add
    RUN_FAST mul, i8, x, x, 8, mul
    RUN_FAST add, u8, x, x, 8, add
    RUN_FAST mul, u8, x, x, 8, mul
    RUN_F add, f2, s, F_add
    RUN_F mul, f2, s, F_mul
    RUN_FAST add, f4, s, s, 4, fadd
    RUN_FAST mul, f4, s, s, 4, fmul
    RUN_FAST add, f8, d, d, 8, fadd
    RUN_FAST mul, f8, d, d, 8, fmul
    Z2B RUN_Z, add, Z_add
    Z2B RUN_Z, mul, Z_mul

    .section __DATA,__data
    .p2align 3
    .globl _pk_runs_of
_pk_runs_of:
    ROW 0, runadd, runadd, runadd
    ROW 0, runmul, runmul, runmul
    .text

// pk_chain_<kind>(x0 to, x1 a, x2 a's step, x3 b, x4 b's step, x5 how many): the sum of a * b, each
// product fused into the sum so far, one after the other. Where both lie one number after the other
// PyTorch's compiler made products four float32 (eight float64) at a time, each rounded before it is
// added, and fused only what is left over.
.macro CHAIN T, R, ITEM, BLOCK
    .globl _pk_chain_\T
    .p2align 4
_pk_chain_\T:
    movi d0, #0
    cbz x5, 9f
    cmp x2, #\ITEM
    ccmp x4, #\ITEM, #0, eq
    b.ne 1f
    and x6, x5, #-\BLOCK
    sub x5, x5, x6
    cbz x6, 1f
2:  ldr \R\()1, [x1], #\ITEM
    ldr \R\()2, [x3], #\ITEM
    fmul \R\()1, \R\()1, \R\()2
    fadd \R\()0, \R\()0, \R\()1
    subs x6, x6, #1
    b.ne 2b
    cbz x5, 9f
1:  ldr \R\()1, [x1]
    ldr \R\()2, [x3]
    add x1, x1, x2
    add x3, x3, x4
    fmadd \R\()0, \R\()1, \R\()2, \R\()0
    subs x5, x5, #1
    b.ne 1b
9:  str \R\()0, [x0]
    ret
.endm
    CHAIN f4, s, 4, 4
    CHAIN f8, d, 8, 8

// pk_trues(x0 to, x1 trues and falses, x2 how many) -> how many are true: the places of the
// true ones, as 64-bit whole numbers. `to` has room for one more than it keeps.
    .globl _pk_trues
    .p2align 2
_pk_trues:
    mov x3, x0
    mov x4, #0
    cbz x2, 9f
1:  ldrb w5, [x1, x4]
    cmp w5, #0
    str x4, [x3]
    cset x5, ne
    add x3, x3, x5, lsl #3
    add x4, x4, #1
    cmp x4, x2
    b.lo 1b
9:  sub x0, x3, x0
    lsr x0, x0, #3
    ret

// pk_job(what, first, count): one piece of a loop that is shared among the cores. `what` is
//     [the loop][which of its arguments is the count][argument 0 ... 7][the step of each, for
//      one number or row][a float]
// Each argument moves on by its step times `first`; the loop does `count` numbers or rows.
    .globl _pk_job
    .p2align 4
_pk_job:
    mov x16, x0
    mov x9, x1
    mov x10, x2
    ldr x17, [x16]
    ldr x11, [x16, #8]
    ldr d0, [x16, #144]             // a float64, or a float32 with nothing after it
    add x12, x16, #16
    sub sp, sp, #64
    mov x13, #0
1:  ldr x14, [x12, x13, lsl #3]
    add x15, x12, #64
    ldr x15, [x15, x13, lsl #3]
    madd x14, x15, x9, x14
    str x14, [sp, x13, lsl #3]
    add x13, x13, #1
    cmp x13, #8
    b.ne 1b
    str x10, [sp, x11, lsl #3]
    ldp x0, x1, [sp]
    ldp x2, x3, [sp, #16]
    ldp x4, x5, [sp, #32]
    ldp x6, x7, [sp, #48]
    add sp, sp, #64
    br x17

// pk_go(loop, up to seven arguments): the loop, called with them
    .globl _pk_go
    .p2align 2
_pk_go:
    mov x16, x0
    mov x0, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5
    mov x5, x6
    mov x6, x7
    br x16

// ---- the tables ---------------------------------------------------------------------------------

    .data
    .p2align 3
.macro CASTS_FROM S
    .irp D, b1, i1, u1, i2, u2, i4, u4, i8, u8, f2, f4, f8, c8, c16
    Q cast_\S, \D
    .endr
    .quad 0, 0
.endm
_pk_casts:
.irp S, b1, i1, u1, i2, u2, i4, u4, i8, u8, f2, f4, f8, c8, c16
    CASTS_FROM \S
.endr

// one row for each operation, 16 across: the loop for each kind, or 0 where there is none
    .globl _pk_twos
_pk_twos:
    ROW 0, 0, 0, 0                      //  0
    ROW lor, add, add, add              //  1 +   (true + true is true)
    ROW 0, sub, sub, sub                //  2 -
    ROW land, mul, mul, mul             //  3 *
    ROW 0, 0, div, div                  //  4 /
    ROW 0, fdiv, fdiv, 0                //  5 //
    ROW 0, mod, mod, 0                  //  6 %
    ROW 0, pow, pow, pow                //  7 **
    ROW lor, max, max, max              //  8 maximum
    ROW land, min, min, min             //  9 minimum
    ROW eq, eq, eq, eq                  // 10 ==
    ROW ne, ne, ne, ne                  // 11 !=
    ROW lt, lt, lt, lt                  // 12 <
    ROW le, le, le, le                  // 13 <=
    ROW gt, gt, gt, gt                  // 14 >
    ROW ge, ge, ge, ge                  // 15 >=
    ROW land, land, land, land          // 16 logical_and
    ROW lor, lor, lor, lor              // 17 logical_or
    ROW lxor, lxor, lxor, lxor          // 18 logical_xor
    ROW 0, 0, atan2, 0                  // 19 arctan2
    ROW 0, 0, hypot, 0                  // 20 hypot
    ROW band, band, 0, 0                // 21 &
    ROW bor, bor, 0, 0                  // 22 |
    ROW bxor, bxor, 0, 0                // 23 ^
    ROW 0, shl, 0, 0                    // 24 <<
    ROW 0, shr, 0, 0                    // 25 >>
    ROW lor, max, fmax, fmax            // 26 fmax
    ROW land, min, fmin, fmin           // 27 fmin
    ROW 0, 0, copysign, 0               // 28 copysign
    ROW 0, fmod, fmod, 0                // 29 fmod
    ROW 0, 0, 0, 0                      // 30
    ROW 0, 0, nextafter, 0              // 31 nextafter
    ROW 0, 0, 0, slt                    // 32 to 35: < <= > >= between two complex scalars
    ROW 0, 0, 0, sle
    ROW 0, 0, 0, sgt
    ROW 0, 0, 0, sge

    .globl _pk_reds
_pk_reds:
    ROW 0, 0, 0, 0                      //  0
    ROW rsum, rsum, rsum, rsum          //  1 sum
    ROW rprod, rprod, rprod, rprod      //  2 prod
    ROW rmin, rmin, rmin, 0             //  3 min
    ROW rmax, rmax, rmax, 0             //  4 max
    ROW 0, 0, 0, 0                      //  5
    ROW rany, 0, 0, 0                   //  6 any
    ROW rall, 0, 0, 0                   //  7 all
    ROW argmin, argmin, argmin, 0       //  8 argmin
    ROW argmax, argmax, argmax, 0       //  9 argmax

    .globl _pk_addats
_pk_addats:
    ROW 0, addat, addat, addat

    .globl _pk_math
_pk_math:                               // PyTorch's mathematics: float32, float64
    .quad _pk_m_exp_f4, _pk_m_exp_f8     // 0 exp
    .quad _pk_m_expm1_f4, _pk_m_expm1_f8     // 1 expm1
    .quad _pk_m_log_f4, _pk_m_log_f8     // 2 log
    .quad _pk_m_log2_f4, _pk_m_log2_f8     // 3 log2
    .quad _pk_m_log10_f4, _pk_m_log10_f8     // 4 log10
    .quad _pk_m_log1p_f4, _pk_m_log1p_f8     // 5 log1p
    .quad _pk_m_sin_f4, _pk_m_sin_f8     // 6 sin
    .quad _pk_m_cos_f4, _pk_m_cos_f8     // 7 cos
    .quad _pk_m_tan_f4, _pk_m_tan_f8     // 8 tan
    .quad _pk_m_asin_f4, _pk_m_asin_f8     // 9 asin
    .quad _pk_m_acos_f4, _pk_m_acos_f8     // 10 acos
    .quad _pk_m_atan_f4, _pk_m_atan_f8     // 11 atan
    .quad 0, _pk_m_sinh_f8     // 12 sinh
    .quad 0, _pk_m_cosh_f8     // 13 cosh
    .quad _pk_m_tanh_f4, _pk_m_tanh_f8     // 14 tanh
    .quad _pk_m_atanh_f4, _pk_m_atanh_f8     // 15 atanh
    .quad _pk_m_erf_f4, _pk_m_erf_f8     // 16 erf
    .quad _pk_m_erfc_f4, _pk_m_erfc_f8     // 17 erfc
    .quad _pk_m_exp2_f4, _pk_m_exp2_f8     // 18 exp2
    .quad _pk_m_sigmoid_f4, _pk_m_sigmoid_f8     // 19 sigmoid

    .globl _pk_ones
_pk_ones:
    ROW 0, 0, 0, 0                      //  0
    ROW 0, neg, neg, neg                //  1 -a
    ROW copy, abs, abs, abs             //  2 |a|
    ROW 0, 0, sqrt, sqrt                //  3
    ROW 0, 0, exp, exp                  //  4
    ROW 0, 0, log, log                  //  5
    ROW 0, 0, log2, 0                   //  6
    ROW 0, 0, log10, 0                  //  7
    ROW 0, 0, sin, sin                  //  8
    ROW 0, 0, cos, cos                  //  9
    ROW 0, 0, tan, tan                  // 10
    ROW 0, 0, asin, asin                // 11
    ROW 0, 0, acos, acos                // 12
    ROW 0, 0, atan, atan                // 13
    ROW 0, 0, sinh, sinh                // 14
    ROW 0, 0, cosh, cosh                // 15
    ROW 0, 0, tanh, tanh                // 16
    ROW copy, copy, floor, 0            // 17 floor: a whole number is its own
    ROW copy, copy, ceil, 0             // 18
    ROW copy, copy, trunc, 0            // 19
    ROW 0, 0, rint, rint                // 20
    ROW copy, sign, sign, 0             // 21
    ROW copy, square, square, square    // 22
    ROW 0, 0, recip, 0                  // 23
    ROW not, not, not, not              // 24 logical_not
    ROW 0, 0, isnan, isnan              // 25
    ROW 0, 0, isinf, isinf              // 26
    ROW 0, 0, isfinite, isfinite        // 27
    ROW 0, 0, expm1, 0                  // 28
    ROW 0, 0, log1p, 0                  // 29
    ROW 0, 0, cbrt, 0                   // 30
    ROW copy, copy, copy, copy          // 31 +a
    ROW not, invert, 0, 0               // 32 ~a
    ROW copy, copy, copy, conj          // 33 conjugate
    ROW 0, 0, exp2, 0                   // 34
    ROW 0, 0, asinh, asinh              // 35
    ROW 0, 0, acosh, acosh              // 36
    ROW 0, 0, atanh, atanh              // 37
    ROW 0, 0, signbit, 0                // 38
    .text
