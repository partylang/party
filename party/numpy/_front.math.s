// The mathematics of party.torch, by hand for ARM64 with NEON: exp, log, sine and the rest
// for float32 (f4) and float64 (f8), giving to the last bit what PyTorch 2.15 gives here.
//
//     _pk_m_<name>_<T>(x0 to, x1 from, x2 how many)
//
// Numbers lie one after the other in both, and `to` may be `from`. PyTorch computes these with
// SLEEF (sleef.org, by Naoki Shibata, Boost licence), four float32 or two float64 at a time, so
// the steps here are SLEEF's: the same constants, and a rounding wherever SLEEF's rounding shows
// in the result. Where a step of SLEEF's never shows it is left out: for f4 that was found by
// trying, and checked against SLEEF for every one of the 2^32 numbers there are.
//
// How a function is laid out: a loop takes four vectors (or two) at once, each instruction for
// all of them before the next, so that none waits for the one before. Numbers the short way does
// not cover (overflow, not a number, a sine far from 0) send their block to the long way, one
// vector at a time, with everything SLEEF does. What is left over at the end is put on the stack
// with zeros after it, as PyTorch does, and goes once more through the loop.
//
// Registers: x3 the function's constants, x5 how many are left over (0 until then), x4 where
// those go, x9 to x12 spare. d8 to d15 are put back at the end.

    .text

// M_<register>_<j>: the register j after it. A group of vectors is named by its first register.
.macro M_names a, b, c, d
    M_\a\()_0 .req v\a
    M_\a\()_1 .req v\b
    M_\a\()_2 .req v\c
    M_\a\()_3 .req v\d
    M_q\a\()_0 .req q\a
    M_q\a\()_1 .req q\b
    M_q\a\()_2 .req q\c
    M_q\a\()_3 .req q\d
.endm
    M_names 0, 1, 2, 3
    M_names 1, 2, 3, 4
    M_names 2, 3, 4, 5
    M_names 3, 4, 5, 6
    M_names 4, 5, 6, 7
    M_names 5, 6, 7, 8
    M_names 6, 7, 8, 9
    M_names 7, 8, 9, 10
    M_names 8, 9, 10, 11
    M_names 9, 10, 11, 12
    M_names 10, 11, 12, 13
    M_names 11, 12, 13, 14
    M_names 12, 13, 14, 15
    M_names 13, 14, 15, 16
    M_names 14, 15, 16, 17
    M_names 15, 16, 17, 18
    M_names 16, 17, 18, 19
    M_names 17, 18, 19, 20
    M_names 18, 19, 20, 21
    M_names 19, 20, 21, 22
    M_names 20, 21, 22, 23
    M_names 21, 22, 23, 24
    M_names 22, 23, 24, 25
    M_names 23, 24, 25, 26
    M_names 24, 25, 26, 27
    M_names 25, 26, 27, 28
    M_names 26, 27, 28, 29
    M_names 27, 28, 29, 30
    M_names 28, 29, 30, 31
    M_names 29, 30, 31, 0
    M_names 30, 31, 0, 1
    M_names 31, 0, 1, 2

// One instruction for a whole group. M4s is four vectors of float32, M2d two of float64. After the
// dot: v (to, a, b)  k (to, a, one register)  r (to, one register, a)  u (to, a)  i (to, a, number)
//      bv bk br the same for bits   c (to, where in the constants)  m (to, a)  mk (to, one register)
.macro M4s.v op, d, a, b
    \op M_\d\()_0.4s, M_\a\()_0.4s, M_\b\()_0.4s
    \op M_\d\()_1.4s, M_\a\()_1.4s, M_\b\()_1.4s
    \op M_\d\()_2.4s, M_\a\()_2.4s, M_\b\()_2.4s
    \op M_\d\()_3.4s, M_\a\()_3.4s, M_\b\()_3.4s
.endm
.macro M4s.k op, d, a, k
    \op M_\d\()_0.4s, M_\a\()_0.4s, \k
    \op M_\d\()_1.4s, M_\a\()_1.4s, \k
    \op M_\d\()_2.4s, M_\a\()_2.4s, \k
    \op M_\d\()_3.4s, M_\a\()_3.4s, \k
.endm
.macro M4s.r op, d, k, a
    \op M_\d\()_0.4s, \k, M_\a\()_0.4s
    \op M_\d\()_1.4s, \k, M_\a\()_1.4s
    \op M_\d\()_2.4s, \k, M_\a\()_2.4s
    \op M_\d\()_3.4s, \k, M_\a\()_3.4s
.endm
.macro M4s.u op, d, a
    \op M_\d\()_0.4s, M_\a\()_0.4s
    \op M_\d\()_1.4s, M_\a\()_1.4s
    \op M_\d\()_2.4s, M_\a\()_2.4s
    \op M_\d\()_3.4s, M_\a\()_3.4s
.endm
.macro M4s.i op, d, a, i
    \op M_\d\()_0.4s, M_\a\()_0.4s, #\i
    \op M_\d\()_1.4s, M_\a\()_1.4s, #\i
    \op M_\d\()_2.4s, M_\a\()_2.4s, #\i
    \op M_\d\()_3.4s, M_\a\()_3.4s, #\i
.endm
.macro M4s.bv op, d, a, b
    \op M_\d\()_0.16b, M_\a\()_0.16b, M_\b\()_0.16b
    \op M_\d\()_1.16b, M_\a\()_1.16b, M_\b\()_1.16b
    \op M_\d\()_2.16b, M_\a\()_2.16b, M_\b\()_2.16b
    \op M_\d\()_3.16b, M_\a\()_3.16b, M_\b\()_3.16b
.endm
.macro M4s.bk op, d, a, k
    \op M_\d\()_0.16b, M_\a\()_0.16b, \k
    \op M_\d\()_1.16b, M_\a\()_1.16b, \k
    \op M_\d\()_2.16b, M_\a\()_2.16b, \k
    \op M_\d\()_3.16b, M_\a\()_3.16b, \k
.endm
.macro M4s.br op, d, k, a
    \op M_\d\()_0.16b, \k, M_\a\()_0.16b
    \op M_\d\()_1.16b, \k, M_\a\()_1.16b
    \op M_\d\()_2.16b, \k, M_\a\()_2.16b
    \op M_\d\()_3.16b, \k, M_\a\()_3.16b
.endm
.macro M4s.c d, o
    ldr M_q\d\()_0, [x3, #\o]
    ldr M_q\d\()_1, [x3, #\o]
    ldr M_q\d\()_2, [x3, #\o]
    ldr M_q\d\()_3, [x3, #\o]
.endm
.macro M4s.m d, a
    mov M_\d\()_0.16b, M_\a\()_0.16b
    mov M_\d\()_1.16b, M_\a\()_1.16b
    mov M_\d\()_2.16b, M_\a\()_2.16b
    mov M_\d\()_3.16b, M_\a\()_3.16b
.endm
.macro M4s.mk d, k
    mov M_\d\()_0.16b, \k\().16b
    mov M_\d\()_1.16b, \k\().16b
    mov M_\d\()_2.16b, \k\().16b
    mov M_\d\()_3.16b, \k\().16b
.endm
.macro M4d.v op, d, a, b
    \op M_\d\()_0.2d, M_\a\()_0.2d, M_\b\()_0.2d
    \op M_\d\()_1.2d, M_\a\()_1.2d, M_\b\()_1.2d
    \op M_\d\()_2.2d, M_\a\()_2.2d, M_\b\()_2.2d
    \op M_\d\()_3.2d, M_\a\()_3.2d, M_\b\()_3.2d
.endm
.macro M4d.k op, d, a, k
    \op M_\d\()_0.2d, M_\a\()_0.2d, \k
    \op M_\d\()_1.2d, M_\a\()_1.2d, \k
    \op M_\d\()_2.2d, M_\a\()_2.2d, \k
    \op M_\d\()_3.2d, M_\a\()_3.2d, \k
.endm
.macro M4d.r op, d, k, a
    \op M_\d\()_0.2d, \k, M_\a\()_0.2d
    \op M_\d\()_1.2d, \k, M_\a\()_1.2d
    \op M_\d\()_2.2d, \k, M_\a\()_2.2d
    \op M_\d\()_3.2d, \k, M_\a\()_3.2d
.endm
.macro M4d.u op, d, a
    \op M_\d\()_0.2d, M_\a\()_0.2d
    \op M_\d\()_1.2d, M_\a\()_1.2d
    \op M_\d\()_2.2d, M_\a\()_2.2d
    \op M_\d\()_3.2d, M_\a\()_3.2d
.endm
.macro M4d.i op, d, a, i
    \op M_\d\()_0.2d, M_\a\()_0.2d, #\i
    \op M_\d\()_1.2d, M_\a\()_1.2d, #\i
    \op M_\d\()_2.2d, M_\a\()_2.2d, #\i
    \op M_\d\()_3.2d, M_\a\()_3.2d, #\i
.endm
.macro M4d.bv op, d, a, b
    \op M_\d\()_0.16b, M_\a\()_0.16b, M_\b\()_0.16b
    \op M_\d\()_1.16b, M_\a\()_1.16b, M_\b\()_1.16b
    \op M_\d\()_2.16b, M_\a\()_2.16b, M_\b\()_2.16b
    \op M_\d\()_3.16b, M_\a\()_3.16b, M_\b\()_3.16b
.endm
.macro M4d.bk op, d, a, k
    \op M_\d\()_0.16b, M_\a\()_0.16b, \k
    \op M_\d\()_1.16b, M_\a\()_1.16b, \k
    \op M_\d\()_2.16b, M_\a\()_2.16b, \k
    \op M_\d\()_3.16b, M_\a\()_3.16b, \k
.endm
.macro M4d.br op, d, k, a
    \op M_\d\()_0.16b, \k, M_\a\()_0.16b
    \op M_\d\()_1.16b, \k, M_\a\()_1.16b
    \op M_\d\()_2.16b, \k, M_\a\()_2.16b
    \op M_\d\()_3.16b, \k, M_\a\()_3.16b
.endm
.macro M4d.c d, o
    ldr M_q\d\()_0, [x3, #\o]
    ldr M_q\d\()_1, [x3, #\o]
    ldr M_q\d\()_2, [x3, #\o]
    ldr M_q\d\()_3, [x3, #\o]
.endm
.macro M4d.m d, a
    mov M_\d\()_0.16b, M_\a\()_0.16b
    mov M_\d\()_1.16b, M_\a\()_1.16b
    mov M_\d\()_2.16b, M_\a\()_2.16b
    mov M_\d\()_3.16b, M_\a\()_3.16b
.endm
.macro M4d.mk d, k
    mov M_\d\()_0.16b, \k\().16b
    mov M_\d\()_1.16b, \k\().16b
    mov M_\d\()_2.16b, \k\().16b
    mov M_\d\()_3.16b, \k\().16b
.endm
.macro M2s.v op, d, a, b
    \op M_\d\()_0.4s, M_\a\()_0.4s, M_\b\()_0.4s
    \op M_\d\()_1.4s, M_\a\()_1.4s, M_\b\()_1.4s
.endm
.macro M2s.k op, d, a, k
    \op M_\d\()_0.4s, M_\a\()_0.4s, \k
    \op M_\d\()_1.4s, M_\a\()_1.4s, \k
.endm
.macro M2s.r op, d, k, a
    \op M_\d\()_0.4s, \k, M_\a\()_0.4s
    \op M_\d\()_1.4s, \k, M_\a\()_1.4s
.endm
.macro M2s.u op, d, a
    \op M_\d\()_0.4s, M_\a\()_0.4s
    \op M_\d\()_1.4s, M_\a\()_1.4s
.endm
.macro M2s.i op, d, a, i
    \op M_\d\()_0.4s, M_\a\()_0.4s, #\i
    \op M_\d\()_1.4s, M_\a\()_1.4s, #\i
.endm
.macro M2s.bv op, d, a, b
    \op M_\d\()_0.16b, M_\a\()_0.16b, M_\b\()_0.16b
    \op M_\d\()_1.16b, M_\a\()_1.16b, M_\b\()_1.16b
.endm
.macro M2s.bk op, d, a, k
    \op M_\d\()_0.16b, M_\a\()_0.16b, \k
    \op M_\d\()_1.16b, M_\a\()_1.16b, \k
.endm
.macro M2s.br op, d, k, a
    \op M_\d\()_0.16b, \k, M_\a\()_0.16b
    \op M_\d\()_1.16b, \k, M_\a\()_1.16b
.endm
.macro M2s.c d, o
    ldr M_q\d\()_0, [x3, #\o]
    ldr M_q\d\()_1, [x3, #\o]
.endm
.macro M2s.m d, a
    mov M_\d\()_0.16b, M_\a\()_0.16b
    mov M_\d\()_1.16b, M_\a\()_1.16b
.endm
.macro M2s.mk d, k
    mov M_\d\()_0.16b, \k\().16b
    mov M_\d\()_1.16b, \k\().16b
.endm
.macro M2d.v op, d, a, b
    \op M_\d\()_0.2d, M_\a\()_0.2d, M_\b\()_0.2d
    \op M_\d\()_1.2d, M_\a\()_1.2d, M_\b\()_1.2d
.endm
.macro M2d.k op, d, a, k
    \op M_\d\()_0.2d, M_\a\()_0.2d, \k
    \op M_\d\()_1.2d, M_\a\()_1.2d, \k
.endm
.macro M2d.r op, d, k, a
    \op M_\d\()_0.2d, \k, M_\a\()_0.2d
    \op M_\d\()_1.2d, \k, M_\a\()_1.2d
.endm
.macro M2d.u op, d, a
    \op M_\d\()_0.2d, M_\a\()_0.2d
    \op M_\d\()_1.2d, M_\a\()_1.2d
.endm
.macro M2d.i op, d, a, i
    \op M_\d\()_0.2d, M_\a\()_0.2d, #\i
    \op M_\d\()_1.2d, M_\a\()_1.2d, #\i
.endm
.macro M2d.bv op, d, a, b
    \op M_\d\()_0.16b, M_\a\()_0.16b, M_\b\()_0.16b
    \op M_\d\()_1.16b, M_\a\()_1.16b, M_\b\()_1.16b
.endm
.macro M2d.bk op, d, a, k
    \op M_\d\()_0.16b, M_\a\()_0.16b, \k
    \op M_\d\()_1.16b, M_\a\()_1.16b, \k
.endm
.macro M2d.br op, d, k, a
    \op M_\d\()_0.16b, \k, M_\a\()_0.16b
    \op M_\d\()_1.16b, \k, M_\a\()_1.16b
.endm
.macro M2d.c d, o
    ldr M_q\d\()_0, [x3, #\o]
    ldr M_q\d\()_1, [x3, #\o]
.endm
.macro M2d.m d, a
    mov M_\d\()_0.16b, M_\a\()_0.16b
    mov M_\d\()_1.16b, M_\a\()_1.16b
.endm
.macro M2d.mk d, k
    mov M_\d\()_0.16b, \k\().16b
    mov M_\d\()_1.16b, \k\().16b
.endm

// In: nothing to do, or x3 the constants, d8 to d15 kept, 64 bytes on the stack for what is left over.
.macro M_enter constants
    cbz x2, 0f
    stp d8, d9, [sp, #-128]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    mov x5, #0
    adrp x3, \constants@PAGE
    add x3, x3, \constants@PAGEOFF
.endm
.macro M_leave
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp d8, d9, [sp], #128
0:  ret
.endm

// After the last whole block (x2 is how many are left, less a block): numbers left over go to the
// stack and through the loop at 1 once, and then from the stack to where they belong.
.macro M_rest T, block
    cbnz x5, 8f
    adds x5, x2, #\block
    b.eq 9f
    add x10, sp, #64
    stp xzr, xzr, [x10]
    stp xzr, xzr, [x10, #16]
    stp xzr, xzr, [x10, #32]
    stp xzr, xzr, [x10, #48]
    M_few_\T x1, x10
    mov x4, x0
    add x0, sp, #64
    add x1, sp, #64
    mov x2, #0
    b 1b
8:  add x1, sp, #64
    M_few_\T x1, x4
9:
.endm
.macro M_few_f4 from, to       // x5 numbers, under 16
    tbz x5, #3, 3f
    ldp q0, q1, [\from], #32
    stp q0, q1, [\to], #32
3:  tbz x5, #2, 3f
    ldr q0, [\from], #16
    str q0, [\to], #16
3:  tbz x5, #1, 3f
    ldr d0, [\from], #8
    str d0, [\to], #8
3:  tbz x5, #0, 3f
    ldr s0, [\from]
    str s0, [\to]
3:
.endm
.macro M_few_f8 from, to       // x5 numbers, under 8
    tbz x5, #2, 3f
    ldp q0, q1, [\from], #32
    stp q0, q1, [\to], #32
3:  tbz x5, #1, 3f
    ldr q0, [\from], #16
    str q0, [\to], #16
3:  tbz x5, #0, 3f
    ldr d0, [\from]
    str d0, [\to]
3:
.endm

// exp. x = n ln2 + s, a polynomial in s, and n added to the exponent.
    .globl _pk_m_exp_f4
    .p2align 4
_pk_m_exp_f4:
    M_enter M_k_exp_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldr q23, [x3, #128]
    subs x2, x2, #16
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4s.r facge, 4, v30.4s, 0   // |x| <= 87.33, all of them?
    and v4.16b, v4.16b, v5.16b
    and v6.16b, v6.16b, v7.16b
    and v4.16b, v4.16b, v6.16b
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, 5f
    M4s.k fmul, 4, 0, v31.s[0]   // 1.44269502
    M4s.r fadd, 4, v29.4s, 4   // 12582912
    M4s.k fsub, 8, 4, v29.4s   // 12582912
    M4s.k fmls, 0, 8, v31.s[1]   // 0.693145752
    M4s.k fmls, 0, 8, v31.s[2]   // 1.42860677e-06
    M4s.mk 8, v27
    M4s.k fmla, 8, 0, v31.s[3]   // 0.000198527618
    M4s.mk 12, v26
    M4s.v fmla, 12, 0, 8
    M4s.mk 8, v25
    M4s.v fmla, 8, 0, 12
    M4s.mk 12, v24
    M4s.v fmla, 12, 0, 8
    M4s.mk 8, v23
    M4s.v fmla, 8, 0, 12
    M4s.v fmul, 12, 0, 0
    M4s.v fmla, 0, 8, 12
    M4s.r fadd, 0, v28.4s, 0   // 1
    M4s.i shl, 4, 4, 23
    M4s.v add, 0, 0, 4
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
2:  subs x2, x2, #16
    b.hs 1b
7:  M_rest f4, 16
    M_leave
5:  sub x10, x1, #64   // the long way, a vector at a time
    mov x12, #4
6:  ldr q0, [x10], #16
    fmul v1.4s, v0.4s, v31.s[0]   // 1.44269502
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v31.s[1]   // 0.693145752
    fmls v3.4s, v2.4s, v31.s[2]   // 1.42860677e-06
    mov v2.16b, v27.16b
    fmla v2.4s, v3.4s, v31.s[3]   // 0.000198527618
    mov v4.16b, v26.16b
    fmla v4.4s, v3.4s, v2.4s
    mov v2.16b, v25.16b
    fmla v2.4s, v3.4s, v4.4s
    mov v4.16b, v24.16b
    fmla v4.4s, v3.4s, v2.4s
    fmul v2.4s, v3.4s, v3.4s
    mov v5.16b, v23.16b
    fmla v5.4s, v3.4s, v4.4s
    fmla v3.4s, v5.4s, v2.4s
    sshr v2.4s, v1.4s, #1
    sub v1.4s, v1.4s, v2.4s
    ldr q21, [x3, #144]   // 127
    add v2.4s, v2.4s, v21.4s   // 127
    shl v2.4s, v2.4s, #23
    add v1.4s, v21.4s, v1.4s   // 127
    fadd v3.4s, v28.4s, v3.4s   // 1
    shl v1.4s, v1.4s, #23
    fmul v2.4s, v3.4s, v2.4s
    fmul v1.4s, v2.4s, v1.4s
    ldr q22, [x3, #160]   // -104
    fcmgt v2.4s, v22.4s, v0.4s   // -104
    ldr q21, [x3, #176]   // 100
    fcmgt v0.4s, v0.4s, v21.4s   // 100
    bic v1.16b, v1.16b, v2.16b
    ldr q22, [x3, #192]   // inf
    bsl v0.16b, v22.16b, v1.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// sigmoid: 1 / (1 + exp(-x)), exp as above; s is kept with the other sign, which saves turning x.
    .globl _pk_m_sigmoid_f4
    .p2align 4
_pk_m_sigmoid_f4:
    M_enter M_k_sigmoid_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldr q23, [x3, #128]
    subs x2, x2, #16
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4s.r facge, 4, v30.4s, 0   // |x| <= 87.33, all of them?
    and v4.16b, v4.16b, v5.16b
    and v6.16b, v6.16b, v7.16b
    and v4.16b, v4.16b, v6.16b
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, 5f
    M4s.k fmul, 4, 0, v31.s[0]   // 1.44269502
    M4s.r fadd, 4, v28.4s, 4   // 12582912
    M4s.k fsub, 8, 4, v28.4s   // 12582912
    M4s.k fmls, 0, 8, v31.s[1]   // 0.693145752
    M4s.k fmls, 0, 8, v31.s[2]   // 1.42860677e-06
    M4s.mk 8, v27
    M4s.k fmls, 8, 0, v31.s[3]   // 0.000198527618
    M4s.mk 12, v26
    M4s.v fmls, 12, 0, 8
    M4s.mk 8, v25
    M4s.v fmls, 8, 0, 12
    M4s.mk 12, v24
    M4s.v fmls, 12, 0, 8
    M4s.mk 8, v23
    M4s.v fmls, 8, 0, 12
    M4s.v fmul, 12, 0, 0
    M4s.v fmls, 0, 8, 12
    M4s.r fsub, 0, v29.4s, 0   // 1
    M4s.i shl, 4, 4, 23
    M4s.v sub, 0, 0, 4
    M4s.r fadd, 0, v29.4s, 0   // 1
    M4s.r fdiv, 0, v29.4s, 0   // 1
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
2:  subs x2, x2, #16
    b.hs 1b
7:  M_rest f4, 16
    M_leave
5:  sub x10, x1, #64   // the long way, a vector at a time
    mov x12, #4
6:  ldr q0, [x10], #16
    fneg v0.4s, v0.4s
    fmul v1.4s, v0.4s, v31.s[0]   // 1.44269502
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v31.s[1]   // 0.693145752
    fmls v3.4s, v2.4s, v31.s[2]   // 1.42860677e-06
    mov v2.16b, v27.16b
    fmla v2.4s, v3.4s, v31.s[3]   // 0.000198527618
    mov v4.16b, v26.16b
    fmla v4.4s, v3.4s, v2.4s
    mov v2.16b, v25.16b
    fmla v2.4s, v3.4s, v4.4s
    mov v4.16b, v24.16b
    fmla v4.4s, v3.4s, v2.4s
    mov v2.16b, v23.16b
    fmla v2.4s, v3.4s, v4.4s
    fmul v4.4s, v3.4s, v3.4s
    fmla v3.4s, v2.4s, v4.4s
    sshr v2.4s, v1.4s, #1
    sub v1.4s, v1.4s, v2.4s
    ldr q21, [x3, #144]   // 127
    add v2.4s, v2.4s, v21.4s   // 127
    fadd v3.4s, v29.4s, v3.4s   // 1
    add v1.4s, v21.4s, v1.4s   // 127
    shl v2.4s, v2.4s, #23
    fmul v2.4s, v3.4s, v2.4s
    shl v1.4s, v1.4s, #23
    fmul v1.4s, v2.4s, v1.4s
    ldr q22, [x3, #160]   // -104
    fcmgt v2.4s, v22.4s, v0.4s   // -104
    bic v1.16b, v1.16b, v2.16b
    ldr q21, [x3, #176]   // 100
    fcmgt v0.4s, v0.4s, v21.4s   // 100
    ldr q22, [x3, #192]   // inf
    bsl v0.16b, v22.16b, v1.16b
    fadd v0.4s, v29.4s, v0.4s   // 1
    fdiv v0.4s, v29.4s, v0.4s   // 1
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// tanh: exp(|x|) in two floats, d, then (d - 1/d) / (d + 1/d); 1 from 8.66 on.
    .globl _pk_m_tanh_f4
    .p2align 4
_pk_m_tanh_f4:
    M_enter M_k_tanh_f4
    ldp q31, q30, [x3, #0]
    ldp q24, q29, [x3, #16]
    ldp q28, q27, [x3, #48]
    ldp q23, q26, [x3, #64]
    ldp q25, q22, [x3, #96]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.u fabs, 2, 0
    M2s.mk 4, v23
    M2s.k fmla, 4, 2, v31.s[0]   // 1.44269502
    M2s.k fsub, 6, 4, v23.4s   // 12582912
    M2s.m 8, 2
    M2s.k fmla, 8, 6, v31.s[1]   // -0.693145752
    M2s.k fmul, 6, 6, v31.s[2]   // -1.42860677e-06
    M2s.v fadd, 10, 8, 6
    M2s.mk 12, v22
    M2s.k fmla, 12, 10, v31.s[3]   // 0.000198096022
    M2s.c 14, 128   // 0.0083334567
    M2s.v fmla, 14, 10, 12
    M2s.c 12, 144   // 0.0416663736
    M2s.v fmla, 12, 10, 14
    M2s.v fsub, 8, 10, 8
    M2s.v fmul, 14, 10, 12
    M2s.v fsub, 6, 6, 8
    M2s.k fadd, 8, 14, v29.4s   // 0.166666657
    M2s.v fmul, 16, 10, 8
    M2s.m 18, 14
    M2s.v fmls, 18, 10, 12
    M2s.k fsub, 20, 8, v29.4s   // 0.166666657
    M2s.v fsub, 14, 14, 20
    M2s.v fmls, 18, 6, 12
    M2s.k fadd, 12, 16, v28.4s   // 0.5
    M2s.v fsub, 14, 14, 18
    M2s.m 18, 16
    M2s.v fmls, 18, 10, 8
    M2s.v fmls, 18, 6, 8
    M2s.v fmul, 8, 10, 10
    M2s.v fmls, 18, 10, 14
    M2s.v fadd, 14, 10, 10
    M2s.m 20, 8
    M2s.v fmls, 20, 10, 10
    M2s.v fmls, 20, 6, 14
    M2s.r fsub, 14, v28.4s, 12   // 0.5
    M2s.v fadd, 14, 16, 14
    M2s.v fsub, 14, 14, 18
    M2s.v fmul, 16, 12, 8
    M2s.m 18, 16
    M2s.v fmls, 18, 12, 8
    M2s.v fmla, 18, 12, 20
    M2s.v fmls, 18, 14, 8
    M2s.v fadd, 8, 10, 16
    M2s.i shl, 4, 4, 23
    M2s.k fadd, 12, 8, v24.4s   // 1
    M2s.v fsub, 6, 6, 18
    M2s.v fsub, 10, 8, 10
    M2s.v fsub, 10, 16, 10
    M2s.v fadd, 6, 10, 6
    M2s.v add, 10, 12, 4
    M2s.r fsub, 12, v24.4s, 12   // 1
    M2s.v fadd, 8, 8, 12
    M2s.r fdiv, 12, v24.4s, 10   // 1
    M2s.u fneg, 14, 12
    M2s.r add, 4, v24.4s, 4   // 1
    M2s.v fadd, 6, 6, 8
    M2s.v fadd, 8, 10, 14
    M2s.v fadd, 16, 10, 12
    M2s.v fmul, 4, 6, 4
    M2s.v fsub, 6, 10, 8
    M2s.mk 18, v24
    M2s.v fmls, 18, 10, 12
    M2s.v fsub, 10, 10, 16
    M2s.v fmls, 18, 4, 12
    M2s.v fadd, 6, 14, 6
    M2s.v fadd, 10, 12, 10
    M2s.v fadd, 10, 4, 10
    M2s.v fmul, 12, 12, 18
    M2s.r fdiv, 14, v24.4s, 16   // 1
    M2s.v fadd, 4, 4, 6
    M2s.mk 6, v24
    M2s.v fmls, 6, 16, 14
    M2s.v fadd, 10, 12, 10
    M2s.v fmul, 16, 8, 14
    M2s.v fsub, 4, 4, 12
    M2s.m 12, 16
    M2s.v fmls, 12, 8, 14
    M2s.v fmls, 6, 10, 14
    M2s.v fmls, 12, 4, 14
    M2s.v fmls, 12, 16, 6
    M2s.v fsub, 4, 16, 12
    M2s.k fcmgt, 2, 2, v26.4s   // 8.66434002
    M2s.br bit, 4, v24.16b, 2   // 1
    M2s.bk bit, 4, 0, v25.16b   // -0
    stp q4, q5, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave

// log. x = m 2^e with m from 3/4 to 3/2, then the series of log m in (m-1)/(m+1), carried in two floats.
    .globl _pk_m_log_f4
    .p2align 4
_pk_m_log_f4:
    M_enter M_k_log_f4
    ldp q31, q30, [x3, #0]
    ldr q29, [x3, #32]
    ldp q25, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q24, q23, [x3, #96]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.k sub, 2, 0, v30.4s   // an ordinary number over 0, all of them?
    umax v2.4s, v2.4s, v3.4s
    umaxv s2, v2.4s
    fmov w9, s2
    movz w10, #0x7f00, lsl #16
    cmp w9, w10
    b.hs 5f
    M2s.k sub, 2, 0, v28.4s   // 0.75
    M2s.bk and, 2, 2, v27.16b   // -inf
    M2s.v sub, 0, 0, 2
    M2s.i scvtf, 2, 2, 23
    M2s.k fadd, 4, 0, v26.4s   // -1
    M2s.k fadd, 6, 0, v25.4s   // 1
    M2s.r fdiv, 8, v25.4s, 6   // 1
    M2s.k fsub, 10, 6, v25.4s   // 1
    M2s.v fsub, 0, 0, 10
    M2s.mk 10, v25
    M2s.v fmls, 10, 6, 8
    M2s.v fmls, 10, 0, 8
    M2s.v fmul, 0, 4, 8
    M2s.v fmul, 6, 0, 0
    M2s.m 12, 0
    M2s.v fmls, 12, 4, 8
    M2s.v fmls, 12, 0, 10
    M2s.mk 4, v24
    M2s.k fmla, 4, 6, v31.s[3]   // 0.302729487
    M2s.mk 8, v23
    M2s.v fmla, 8, 6, 4
    M2s.v fmul, 4, 0, 6
    M2s.v fmul, 4, 8, 4
    M2s.k fmul, 0, 0, v31.s[1]   // 2
    M2s.k fmul, 6, 2, v31.s[0]   // 0.693147182
    M2s.m 8, 6
    M2s.k fmls, 8, 2, v31.s[0]   // 0.693147182
    M2s.k fmls, 8, 2, v31.s[2]   // -1.90465421e-09
    M2s.v fadd, 2, 6, 0
    M2s.v fsub, 6, 6, 2
    M2s.v fadd, 0, 0, 6
    M2s.v fsub, 0, 0, 8
    M2s.k fmls, 0, 12, v31.s[1]   // 2
    M2s.v fadd, 6, 2, 4
    M2s.v fsub, 2, 2, 6
    M2s.v fadd, 2, 4, 2
    M2s.v fadd, 0, 0, 2
    M2s.v fadd, 0, 6, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    ldr q21, [x3, #128]   // 1.84467441e+19
    fmul v1.4s, v0.4s, v21.4s   // 1.84467441e+19
    fcmgt v2.4s, v30.4s, v0.4s   // 1.17549435e-38
    bif v1.16b, v0.16b, v2.16b
    ldr q22, [x3, #144]   // 1.33333337
    fmul v3.4s, v1.4s, v22.4s   // 1.33333337
    ushr v3.4s, v3.4s, #23
    ldr q21, [x3, #160]   // 255
    and v3.16b, v3.16b, v21.16b   // 255
    ldr q22, [x3, #176]   // 127
    sub v3.4s, v3.4s, v22.4s   // 127
    shl v4.4s, v3.4s, #23
    sub v1.4s, v1.4s, v4.4s
    ldr q21, [x3, #192]   // 64
    sub v4.4s, v3.4s, v21.4s   // 64
    bsl v2.16b, v4.16b, v3.16b
    scvtf v2.4s, v2.4s
    fadd v3.4s, v1.4s, v25.4s   // 1
    fadd v4.4s, v1.4s, v26.4s   // -1
    fsub v5.4s, v3.4s, v25.4s   // 1
    fdiv v6.4s, v25.4s, v3.4s   // 1
    fsub v7.4s, v3.4s, v5.4s
    fsub v5.4s, v1.4s, v5.4s
    fsub v7.4s, v25.4s, v7.4s   // 1
    fadd v5.4s, v7.4s, v5.4s
    mov v7.16b, v25.16b
    fmls v7.4s, v3.4s, v6.4s
    fmls v7.4s, v5.4s, v6.4s
    fmul v3.4s, v4.4s, v6.4s
    fsub v5.4s, v4.4s, v26.4s   // -1
    fsub v1.4s, v1.4s, v5.4s
    fsub v5.4s, v4.4s, v5.4s
    fsub v5.4s, v26.4s, v5.4s   // -1
    fadd v1.4s, v5.4s, v1.4s
    fneg v5.4s, v3.4s
    fmla v5.4s, v4.4s, v6.4s
    fmla v5.4s, v1.4s, v6.4s
    fmla v5.4s, v3.4s, v7.4s
    fmul v1.4s, v3.4s, v3.4s
    mov v4.16b, v24.16b
    fmla v4.4s, v1.4s, v31.s[3]   // 0.302729487
    mov v6.16b, v23.16b
    fmla v6.4s, v1.4s, v4.4s
    fmul v1.4s, v3.4s, v1.4s
    fmul v1.4s, v6.4s, v1.4s
    fmul v3.4s, v3.4s, v31.s[1]   // 2
    fmul v4.4s, v5.4s, v31.s[1]   // 2
    fmul v5.4s, v2.4s, v31.s[0]   // 0.693147182
    fneg v6.4s, v5.4s
    fmla v6.4s, v2.4s, v31.s[0]   // 0.693147182
    fmla v6.4s, v2.4s, v31.s[2]   // -1.90465421e-09
    fadd v2.4s, v5.4s, v3.4s
    fsub v5.4s, v5.4s, v2.4s
    fadd v3.4s, v3.4s, v5.4s
    fadd v3.4s, v6.4s, v3.4s
    fadd v3.4s, v4.4s, v3.4s
    fadd v4.4s, v2.4s, v1.4s
    fsub v2.4s, v2.4s, v4.4s
    fadd v1.4s, v1.4s, v2.4s
    fadd v1.4s, v3.4s, v1.4s
    fadd v1.4s, v4.4s, v1.4s
    fcmeq v2.4s, v0.4s, v0.4s
    ldr q22, [x3, #208]   // nan
    eor v2.16b, v2.16b, v22.16b   // nan
    fcmlt v3.4s, v0.4s, #0.0
    orr v2.16b, v3.16b, v2.16b
    ldr q21, [x3, #224]   // inf
    fcmeq v3.4s, v0.4s, v21.4s   // inf
    bsl v3.16b, v21.16b, v1.16b
    ldr q22, [x3, #240]   // nan
    bsl v2.16b, v22.16b, v3.16b
    fcmeq v0.4s, v0.4s, #0.0
    bsl v0.16b, v27.16b, v2.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// sin: the nearest multiple of pi is taken off in three parts, then a polynomial; its sign is the multiple's
// lowest bit. Above 125 pi goes off in four parts, above 39000 with the digits of 1/(2 pi) from a table.
// SLEEF takes the long road for all four numbers of a vector when one of them needs it, and so does this.
    .globl _pk_m_sin_f4
    .p2align 4
_pk_m_sin_f4:
    M_enter M_k_sin_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldr q25, [x3, #96]
    subs x2, x2, #16
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4s.r facge, 4, v29.4s, 0   // |x| <= 124.99, all of them?
    and v4.16b, v4.16b, v5.16b
    and v6.16b, v6.16b, v7.16b
    and v4.16b, v4.16b, v6.16b
    smin v5.4s, v0.4s, v1.4s
    smin v5.4s, v5.4s, v2.4s
    smin v5.4s, v5.4s, v3.4s
    ldr q6, [x3, #112]
    cmeq v5.4s, v5.4s, v6.4s   // and no -0.0: its bits are the lowest whole number
    bic v4.16b, v4.16b, v5.16b
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, 5f
    M4s.k fmul, 4, 0, v31.s[0]   // 0.318309873
    M4s.r fadd, 4, v28.4s, 4   // 12582912
    M4s.k fsub, 8, 4, v28.4s   // 12582912
    M4s.k fmls, 0, 8, v31.s[1]   // 3.14147949
    M4s.k fmls, 0, 8, v31.s[2]   // 0.000113159418
    M4s.k fmls, 0, 8, v31.s[3]   // 1.98418726e-09
    M4s.i shl, 4, 4, 31
    M4s.bv eor, 0, 0, 4
    M4s.v fmul, 4, 0, 0
    M4s.mk 8, v27
    M4s.k fmla, 8, 4, v30.s[0]   // 2.60831598e-06
    M4s.mk 12, v26
    M4s.v fmla, 12, 4, 8
    M4s.mk 8, v25
    M4s.v fmla, 8, 4, 12
    M4s.v fmul, 8, 0, 8
    M4s.v fmul, 4, 4, 8
    M4s.v fadd, 0, 0, 4
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
2:  subs x2, x2, #16
    b.hs 1b
7:  M_rest f4, 16
    M_leave
5:  sub x10, x1, #64   // the long way, a vector at a time
    mov x12, #4
    adrp x11, M_pi_f4@PAGE
    add x11, x11, M_pi_f4@PAGEOFF
6:  ldr q0, [x10], #16
    ldr q1, [x3, #128]
    facgt v1.4s, v1.4s, v0.4s   // |x| < 125, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 13f
    fmul v1.4s, v0.4s, v31.s[0]   // 0.318309873
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v31.s[1]   // 3.14147949
    fmls v3.4s, v2.4s, v31.s[2]   // 0.000113159418
    fmls v3.4s, v2.4s, v31.s[3]   // 1.98418726e-09
    shl v1.4s, v1.4s, #31
    eor v1.16b, v3.16b, v1.16b
    fmul v2.4s, v1.4s, v1.4s
    mov v3.16b, v27.16b
    fmla v3.4s, v2.4s, v30.s[0]   // 2.60831598e-06
    mov v4.16b, v26.16b
    fmla v4.4s, v2.4s, v3.4s
    mov v3.16b, v25.16b
    fmla v3.4s, v2.4s, v4.4s
    fmul v3.4s, v1.4s, v3.4s
    fmul v2.4s, v2.4s, v3.4s
    fadd v1.4s, v1.4s, v2.4s
    ldr q23, [x3, #112]   // -0
    cmeq v2.4s, v0.4s, v23.4s   // -0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
    b 10f
13:
    ldr q1, [x3, #144]
    facgt v1.4s, v1.4s, v0.4s   // |x| < 39000, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 14f
    fmul v1.4s, v0.4s, v31.s[0]   // 0.318309873
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    ldr q23, [x3, #160]   // 3.140625
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v23.4s   // 3.140625
    ldr q24, [x3, #176]   // 0.000967025757
    fmls v3.4s, v2.4s, v24.4s   // 0.000967025757
    ldr q23, [x3, #192]   // 6.27711415e-07
    fmls v3.4s, v2.4s, v23.4s   // 6.27711415e-07
    ldr q24, [x3, #208]   // 1.21542013e-10
    fmls v3.4s, v2.4s, v24.4s   // 1.21542013e-10
    shl v1.4s, v1.4s, #31
    eor v1.16b, v3.16b, v1.16b
    fmul v2.4s, v1.4s, v1.4s
    mov v3.16b, v27.16b
    fmla v3.4s, v2.4s, v30.s[0]   // 2.60831598e-06
    mov v4.16b, v26.16b
    fmla v4.4s, v2.4s, v3.4s
    mov v3.16b, v25.16b
    fmla v3.4s, v2.4s, v4.4s
    fmul v3.4s, v1.4s, v3.4s
    fmul v2.4s, v2.4s, v3.4s
    fadd v1.4s, v1.4s, v2.4s
    ldr q23, [x3, #112]   // -0
    cmeq v2.4s, v0.4s, v23.4s   // -0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
    b 10f
14:
    ushr v1.4s, v0.4s, #23
    ldr q23, [x3, #224]   // 255
    and v1.16b, v1.16b, v23.16b   // 255
    ldr q24, [x3, #240]   // 127
    sub v1.4s, v1.4s, v24.4s   // 127
    ldr q23, [x3, #256]   // 25
    sub v1.4s, v1.4s, v23.4s   // 25
    sshr v2.4s, v1.4s, #31
    bic v2.16b, v1.16b, v2.16b
    ldr q24, [x3, #272]   // 65
    cmgt v1.4s, v1.4s, v24.4s   // 65
    shl v2.4s, v2.4s, #2
    ldr q23, [x3, #288]   // nan
    and v1.16b, v1.16b, v23.16b   // nan
    shl v1.4s, v1.4s, #23
    add v1.4s, v0.4s, v1.4s
    smov x9, v2.s[0]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[0], [x9]
    smov x9, v2.s[1]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[1], [x9]
    smov x9, v2.s[2]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[2], [x9]
    smov x9, v2.s[3]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[3], [x9]
    fmul v7.4s, v1.4s, v3.4s
    ldr q24, [x3, #304]   // 4
    fmul v8.4s, v7.4s, v24.4s   // 4
    frintn v8.4s, v8.4s
    fneg v9.4s, v7.4s
    fmla v9.4s, v1.4s, v3.4s
    fmul v3.4s, v1.4s, v4.4s
    ldr q23, [x3, #320]   // 0.25
    fmul v10.4s, v8.4s, v23.4s   // 0.25
    fsub v10.4s, v7.4s, v10.4s
    frintn v7.4s, v7.4s
    fmul v7.4s, v7.4s, v24.4s   // 4
    fsub v7.4s, v8.4s, v7.4s
    fcvtzs v7.4s, v7.4s
    fadd v8.4s, v9.4s, v10.4s
    fsub v10.4s, v10.4s, v8.4s
    fadd v9.4s, v9.4s, v10.4s
    fneg v10.4s, v3.4s
    fmla v10.4s, v1.4s, v4.4s
    fadd v4.4s, v9.4s, v10.4s
    fadd v9.4s, v8.4s, v3.4s
    fsub v10.4s, v9.4s, v8.4s
    fsub v3.4s, v3.4s, v10.4s
    fsub v10.4s, v9.4s, v10.4s
    fsub v8.4s, v8.4s, v10.4s
    fadd v3.4s, v8.4s, v3.4s
    fadd v3.4s, v3.4s, v4.4s
    fmul v4.4s, v9.4s, v24.4s   // 4
    frintn v4.4s, v4.4s
    fmul v2.4s, v4.4s, v23.4s   // 0.25
    fsub v2.4s, v9.4s, v2.4s
    frintn v8.4s, v9.4s
    fmul v8.4s, v8.4s, v24.4s   // 4
    fsub v4.4s, v4.4s, v8.4s
    fcvtzs v4.4s, v4.4s
    add v4.4s, v7.4s, v4.4s
    fadd v7.4s, v3.4s, v2.4s
    fsub v2.4s, v2.4s, v7.4s
    fadd v2.4s, v3.4s, v2.4s
    fmul v3.4s, v1.4s, v5.4s
    fneg v8.4s, v3.4s
    fmla v8.4s, v1.4s, v5.4s
    fmla v8.4s, v1.4s, v6.4s
    fadd v2.4s, v2.4s, v8.4s
    fadd v5.4s, v7.4s, v3.4s
    fsub v6.4s, v5.4s, v7.4s
    fsub v3.4s, v3.4s, v6.4s
    fsub v6.4s, v5.4s, v6.4s
    fsub v6.4s, v7.4s, v6.4s
    fadd v3.4s, v6.4s, v3.4s
    fadd v2.4s, v3.4s, v2.4s
    fadd v3.4s, v5.4s, v2.4s
    fsub v5.4s, v5.4s, v3.4s
    fadd v2.4s, v2.4s, v5.4s
    ldr q24, [x3, #336]   // 6.28318548
    fmul v5.4s, v3.4s, v24.4s   // 6.28318548
    fabs v6.4s, v1.4s
    ldr q23, [x3, #352]   // 0.699999988
    fcmgt v6.4s, v23.4s, v6.4s   // 0.699999988
    bif v1.16b, v5.16b, v6.16b
    fneg v5.4s, v5.4s
    fmla v5.4s, v3.4s, v24.4s   // 6.28318548
    fmla v5.4s, v2.4s, v24.4s   // 6.28318548
    ldr q24, [x3, #368]   // -1.74845553e-07
    fmla v5.4s, v3.4s, v24.4s   // -1.74845553e-07
    bic v2.16b, v5.16b, v6.16b
    ldr q23, [x3, #112]   // -0
    and v3.16b, v1.16b, v23.16b   // -0
    ldr q24, [x3, #384]   // -1.57079637
    eor v5.16b, v3.16b, v24.16b   // -1.57079637
    ldr q23, [x3, #400]   // 4.37113883e-08
    eor v3.16b, v3.16b, v23.16b   // 4.37113883e-08
    fadd v3.4s, v2.4s, v3.4s
    fadd v6.4s, v1.4s, v5.4s
    fsub v7.4s, v6.4s, v1.4s
    fsub v5.4s, v5.4s, v7.4s
    fsub v7.4s, v6.4s, v7.4s
    fsub v7.4s, v1.4s, v7.4s
    fadd v5.4s, v7.4s, v5.4s
    fadd v3.4s, v5.4s, v3.4s
    fcmgt v5.4s, v1.4s, #0.0
    ldr q24, [x3, #416]   // 2
    ldr q23, [x3, #432]   // 1
    bsl v5.16b, v24.16b, v23.16b
    and v7.16b, v4.16b, v23.16b   // 1
    ldr q24, [x3, #448]   // 3
    and v4.16b, v4.16b, v24.16b   // 3
    cmeq v7.4s, v23.4s, v7.4s   // 1
    bit v1.16b, v6.16b, v7.16b
    bsl v7.16b, v3.16b, v2.16b
    fadd v1.4s, v1.4s, v7.4s
    add v2.4s, v4.4s, v4.4s
    add v2.4s, v2.4s, v5.4s
    sshr v2.4s, v2.4s, #2
    shl v2.4s, v2.4s, #31
    fcmeq v3.4s, v0.4s, v0.4s
    ldr q23, [x3, #464]   // nan
    eor v3.16b, v3.16b, v23.16b   // nan
    fabs v4.4s, v0.4s
    ldr q24, [x3, #480]   // inf
    fcmeq v4.4s, v4.4s, v24.4s   // inf
    orr v3.16b, v4.16b, v3.16b
    orr v1.16b, v1.16b, v3.16b
    eor v1.16b, v1.16b, v2.16b
    fmul v2.4s, v1.4s, v1.4s
    mov v3.16b, v27.16b
    fmla v3.4s, v2.4s, v30.s[0]   // 2.60831598e-06
    mov v4.16b, v26.16b
    fmla v4.4s, v2.4s, v3.4s
    mov v3.16b, v25.16b
    fmla v3.4s, v2.4s, v4.4s
    fmul v3.4s, v1.4s, v3.4s
    fmul v2.4s, v2.4s, v3.4s
    fadd v1.4s, v1.4s, v2.4s
    ldr q23, [x3, #112]   // -0
    cmeq v2.4s, v0.4s, v23.4s   // -0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// cos: as sin, from the nearest odd multiple of pi/2.
    .globl _pk_m_cos_f4
    .p2align 4
_pk_m_cos_f4:
    M_enter M_k_cos_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    subs x2, x2, #16
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4s.r facge, 4, v29.4s, 0   // |x| <= 124.99, all of them?
    and v4.16b, v4.16b, v5.16b
    and v6.16b, v6.16b, v7.16b
    and v4.16b, v4.16b, v6.16b
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, 5f
    M4s.k fmul, 4, 0, v31.s[0]   // 0.318309873
    M4s.k fsub, 4, 4, v28.4s   // 0.5
    M4s.r fadd, 4, v27.4s, 4   // 12582912
    M4s.k fsub, 8, 4, v27.4s   // 12582912
    M4s.r fadd, 8, v28.4s, 8   // 0.5
    M4s.k fmls, 0, 8, v31.s[1]   // 3.14147949
    M4s.k fmls, 0, 8, v31.s[2]   // 0.000113159418
    M4s.k fmls, 0, 8, v31.s[3]   // 1.98418726e-09
    M4s.i shl, 4, 4, 31
    M4s.bv eor, 0, 0, 4
    M4s.v fmul, 4, 0, 0
    M4s.mk 8, v26
    M4s.k fmla, 8, 4, v30.s[0]   // -2.60831598e-06
    M4s.mk 12, v25
    M4s.v fmla, 12, 4, 8
    M4s.mk 8, v24
    M4s.v fmla, 8, 4, 12
    M4s.v fmul, 8, 0, 8
    M4s.v fmul, 4, 4, 8
    M4s.v fsub, 0, 4, 0
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
2:  subs x2, x2, #16
    b.hs 1b
7:  M_rest f4, 16
    M_leave
5:  sub x10, x1, #64   // the long way, a vector at a time
    mov x12, #4
    adrp x11, M_pi_f4@PAGE
    add x11, x11, M_pi_f4@PAGEOFF
6:  ldr q0, [x10], #16
    ldr q1, [x3, #128]
    facgt v1.4s, v1.4s, v0.4s   // |x| < 125, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 13f
    fmul v1.4s, v0.4s, v31.s[0]   // 0.318309873
    fsub v1.4s, v1.4s, v28.4s   // 0.5
    fcvtns v1.4s, v1.4s
    add v1.4s, v1.4s, v1.4s
    ldr q22, [x3, #144]   // 1
    add v1.4s, v1.4s, v22.4s   // 1
    scvtf v2.4s, v1.4s
    ldr q23, [x3, #160]   // 1.57073975
    fmls v0.4s, v2.4s, v23.4s   // 1.57073975
    ldr q22, [x3, #176]   // 2
    and v1.16b, v1.16b, v22.16b   // 2
    cmeq v1.4s, v1.4s, #0
    ldr q23, [x3, #192]   // 5.65797091e-05
    fmls v0.4s, v2.4s, v23.4s   // 5.65797091e-05
    ldr q22, [x3, #208]   // 9.92093629e-10
    fmls v0.4s, v2.4s, v22.4s   // 9.92093629e-10
    ldr q23, [x3, #224]   // -0
    and v1.16b, v1.16b, v23.16b   // -0
    eor v0.16b, v0.16b, v1.16b
    fmul v1.4s, v0.4s, v0.4s
    ldr q22, [x3, #240]   // 2.60831598e-06
    ldr q2, [x3, #256]   // -0.000198106907
    fmla v2.4s, v1.4s, v22.4s   // 2.60831598e-06
    ldr q3, [x3, #272]   // 0.00833307859
    fmla v3.4s, v1.4s, v2.4s
    ldr q2, [x3, #288]   // -0.166666597
    fmla v2.4s, v1.4s, v3.4s
    fmul v2.4s, v0.4s, v2.4s
    fmul v1.4s, v1.4s, v2.4s
    fadd v0.4s, v0.4s, v1.4s
    b 10f
13:
    ldr q1, [x3, #304]
    facgt v1.4s, v1.4s, v0.4s   // |x| < 39000, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 14f
    fmul v1.4s, v0.4s, v31.s[0]   // 0.318309873
    fsub v1.4s, v1.4s, v28.4s   // 0.5
    fcvtns v1.4s, v1.4s
    add v1.4s, v1.4s, v1.4s
    ldr q22, [x3, #144]   // 1
    add v1.4s, v1.4s, v22.4s   // 1
    scvtf v2.4s, v1.4s
    ldr q23, [x3, #320]   // 1.5703125
    fmls v0.4s, v2.4s, v23.4s   // 1.5703125
    ldr q22, [x3, #176]   // 2
    and v1.16b, v1.16b, v22.16b   // 2
    ldr q23, [x3, #336]   // 0.000483512878
    fmls v0.4s, v2.4s, v23.4s   // 0.000483512878
    cmeq v1.4s, v1.4s, #0
    ldr q22, [x3, #352]   // 3.13855708e-07
    fmls v0.4s, v2.4s, v22.4s   // 3.13855708e-07
    ldr q23, [x3, #368]   // 6.07710063e-11
    fmls v0.4s, v2.4s, v23.4s   // 6.07710063e-11
    ldr q22, [x3, #224]   // -0
    and v1.16b, v1.16b, v22.16b   // -0
    eor v0.16b, v0.16b, v1.16b
    fmul v1.4s, v0.4s, v0.4s
    ldr q23, [x3, #240]   // 2.60831598e-06
    ldr q2, [x3, #256]   // -0.000198106907
    fmla v2.4s, v1.4s, v23.4s   // 2.60831598e-06
    ldr q3, [x3, #272]   // 0.00833307859
    fmla v3.4s, v1.4s, v2.4s
    ldr q2, [x3, #288]   // -0.166666597
    fmla v2.4s, v1.4s, v3.4s
    fmul v2.4s, v0.4s, v2.4s
    fmul v1.4s, v1.4s, v2.4s
    fadd v0.4s, v0.4s, v1.4s
    b 10f
14:
    ushr v1.4s, v0.4s, #23
    ldr q22, [x3, #384]   // 255
    and v1.16b, v1.16b, v22.16b   // 255
    ldr q23, [x3, #400]   // 127
    sub v1.4s, v1.4s, v23.4s   // 127
    ldr q22, [x3, #416]   // 25
    sub v1.4s, v1.4s, v22.4s   // 25
    sshr v2.4s, v1.4s, #31
    bic v2.16b, v1.16b, v2.16b
    shl v2.4s, v2.4s, #2
    ldr q23, [x3, #432]   // 65
    cmgt v1.4s, v1.4s, v23.4s   // 65
    ldr q22, [x3, #448]   // nan
    and v1.16b, v1.16b, v22.16b   // nan
    shl v1.4s, v1.4s, #23
    add v1.4s, v0.4s, v1.4s
    smov x9, v2.s[0]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[0], [x9]
    smov x9, v2.s[1]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[1], [x9]
    smov x9, v2.s[2]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[2], [x9]
    smov x9, v2.s[3]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[3], [x9]
    fmul v7.4s, v1.4s, v3.4s
    fmul v8.4s, v1.4s, v4.4s
    fneg v9.4s, v7.4s
    fmla v9.4s, v1.4s, v3.4s
    ldr q23, [x3, #464]   // 4
    fmul v3.4s, v7.4s, v23.4s   // 4
    frintn v3.4s, v3.4s
    fneg v10.4s, v8.4s
    fmla v10.4s, v1.4s, v4.4s
    ldr q22, [x3, #480]   // 0.25
    fmul v4.4s, v3.4s, v22.4s   // 0.25
    fsub v4.4s, v7.4s, v4.4s
    frintn v7.4s, v7.4s
    fmul v7.4s, v7.4s, v23.4s   // 4
    fsub v3.4s, v3.4s, v7.4s
    fcvtzs v3.4s, v3.4s
    fadd v7.4s, v9.4s, v4.4s
    fsub v4.4s, v4.4s, v7.4s
    fadd v4.4s, v9.4s, v4.4s
    fadd v4.4s, v4.4s, v10.4s
    fadd v9.4s, v7.4s, v8.4s
    fsub v10.4s, v9.4s, v7.4s
    fsub v8.4s, v8.4s, v10.4s
    fsub v10.4s, v9.4s, v10.4s
    fsub v7.4s, v7.4s, v10.4s
    fadd v7.4s, v7.4s, v8.4s
    fadd v4.4s, v7.4s, v4.4s
    fmul v7.4s, v9.4s, v23.4s   // 4
    frintn v7.4s, v7.4s
    fmul v2.4s, v7.4s, v22.4s   // 0.25
    fsub v2.4s, v9.4s, v2.4s
    frintn v8.4s, v9.4s
    fmul v8.4s, v8.4s, v23.4s   // 4
    fsub v7.4s, v7.4s, v8.4s
    fcvtzs v7.4s, v7.4s
    add v3.4s, v3.4s, v7.4s
    fmul v7.4s, v1.4s, v5.4s
    fadd v8.4s, v4.4s, v2.4s
    fsub v2.4s, v2.4s, v8.4s
    fadd v2.4s, v4.4s, v2.4s
    fneg v4.4s, v7.4s
    fmla v4.4s, v1.4s, v5.4s
    fmla v4.4s, v1.4s, v6.4s
    fadd v2.4s, v2.4s, v4.4s
    fabs v4.4s, v1.4s
    ldr q23, [x3, #496]   // 0.699999988
    fcmgt v4.4s, v23.4s, v4.4s   // 0.699999988
    fadd v5.4s, v8.4s, v7.4s
    fsub v6.4s, v5.4s, v8.4s
    fsub v7.4s, v7.4s, v6.4s
    fsub v6.4s, v5.4s, v6.4s
    fsub v6.4s, v8.4s, v6.4s
    fadd v6.4s, v6.4s, v7.4s
    fadd v2.4s, v6.4s, v2.4s
    fadd v6.4s, v5.4s, v2.4s
    fsub v5.4s, v5.4s, v6.4s
    fadd v2.4s, v2.4s, v5.4s
    ldr q22, [x3, #512]   // 6.28318548
    fmul v5.4s, v6.4s, v22.4s   // 6.28318548
    bif v1.16b, v5.16b, v4.16b
    fneg v5.4s, v5.4s
    fmla v5.4s, v6.4s, v22.4s   // 6.28318548
    fmla v5.4s, v2.4s, v22.4s   // 6.28318548
    ldr q23, [x3, #528]   // -1.74845553e-07
    fmla v5.4s, v6.4s, v23.4s   // -1.74845553e-07
    bic v2.16b, v5.16b, v4.16b
    fcmgt v4.4s, v1.4s, #0.0
    mov v5.16b, v4.16b
    ldr q22, [x3, #544]   // 0
    ldr q23, [x3, #560]   // -1
    bsl v5.16b, v22.16b, v23.16b
    ldr q22, [x3, #224]   // -0
    and v5.16b, v5.16b, v22.16b   // -0
    ldr q23, [x3, #576]   // 8
    ldr q22, [x3, #592]   // 7
    bsl v4.16b, v23.16b, v22.16b
    ldr q23, [x3, #608]   // -1.57079637
    eor v6.16b, v5.16b, v23.16b   // -1.57079637
    ldr q22, [x3, #624]   // 4.37113883e-08
    eor v5.16b, v5.16b, v22.16b   // 4.37113883e-08
    fadd v5.4s, v2.4s, v5.4s
    fadd v7.4s, v1.4s, v6.4s
    ldr q23, [x3, #640]   // 3
    and v8.16b, v3.16b, v23.16b   // 3
    add v8.4s, v8.4s, v8.4s
    add v4.4s, v8.4s, v4.4s
    sshr v4.4s, v4.4s, #1
    ldr q22, [x3, #144]   // 1
    and v3.16b, v3.16b, v22.16b   // 1
    ldr q23, [x3, #176]   // 2
    and v4.16b, v4.16b, v23.16b   // 2
    cmeq v3.4s, v3.4s, #0
    cmeq v4.4s, v4.4s, #0
    ldr q22, [x3, #224]   // -0
    and v4.16b, v4.16b, v22.16b   // -0
    fsub v8.4s, v7.4s, v1.4s
    fsub v6.4s, v6.4s, v8.4s
    fsub v8.4s, v7.4s, v8.4s
    fsub v8.4s, v1.4s, v8.4s
    fadd v6.4s, v8.4s, v6.4s
    fadd v5.4s, v6.4s, v5.4s
    bit v1.16b, v7.16b, v3.16b
    bsl v3.16b, v5.16b, v2.16b
    fadd v1.4s, v1.4s, v3.4s
    fabs v2.4s, v0.4s
    ldr q23, [x3, #656]   // inf
    fcmeq v2.4s, v2.4s, v23.4s   // inf
    fcmeq v0.4s, v0.4s, v0.4s
    ldr q22, [x3, #672]   // nan
    eor v0.16b, v0.16b, v22.16b   // nan
    orr v0.16b, v2.16b, v0.16b
    orr v0.16b, v1.16b, v0.16b
    eor v0.16b, v0.16b, v4.16b
    fmul v1.4s, v0.4s, v0.4s
    ldr q23, [x3, #240]   // 2.60831598e-06
    ldr q2, [x3, #256]   // -0.000198106907
    fmla v2.4s, v1.4s, v23.4s   // 2.60831598e-06
    ldr q3, [x3, #272]   // 0.00833307859
    fmla v3.4s, v1.4s, v2.4s
    ldr q2, [x3, #288]   // -0.166666597
    fmla v2.4s, v1.4s, v3.4s
    fmul v2.4s, v0.4s, v2.4s
    fmul v1.4s, v1.4s, v2.4s
    fadd v0.4s, v0.4s, v1.4s
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// erf: PyTorch's own, after Abramowitz and Stegun 7.1.26, with the exp of Arm's optimized-routines;
// where one of four has x*x over 87.3 PyTorch takes SLEEF's exp for all four.
    .globl _pk_m_erf_f4
    .p2align 4
_pk_m_erf_f4:
    M_enter M_k_erf_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldr q27, [x3, #64]
    ldp q25, q26, [x3, #64]
    ldp q24, q23, [x3, #96]
    ldp q22, q21, [x3, #128]
    ldp q20, q19, [x3, #160]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.r facge, 2, v29.4s, 0   // |x| <= 9.34, all of them?
    and v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2s.v fmul, 2, 0, 0
    M2s.k fmul, 4, 2, v31.s[0]   // 1.44269502
    M2s.r fadd, 4, v28.4s, 4   // 12582912
    M2s.k fsub, 6, 4, v28.4s   // 12582912
    M2s.k fmls, 2, 6, v31.s[1]   // 0.693145752
    M2s.k fmls, 2, 6, v31.s[2]   // 1.42860677e-06
    M2s.mk 6, v23
    M2s.k fmls, 6, 2, v30.s[0]   // 0.166683957
    M2s.v fmul, 8, 2, 2
    M2s.mk 10, v24
    M2s.k fmls, 10, 2, v31.s[3]   // 0.00824739039
    M2s.v fmla, 6, 8, 10
    M2s.i shl, 4, 4, 23
    M2s.u fabs, 10, 0
    M2s.r sub, 4, v25.4s, 4   // 1
    M2s.mk 12, v25
    M2s.k fmla, 12, 10, v30.s[2]   // 0.327591091
    M2s.r fdiv, 10, v25.4s, 12   // 1
    M2s.k fmul, 2, 2, v30.s[1]   // 0.999999404
    M2s.v fmls, 2, 8, 6
    M2s.m 6, 4
    M2s.v fmls, 6, 4, 2
    M2s.v fmul, 2, 6, 10
    M2s.mk 4, v22
    M2s.k fmla, 4, 10, v30.s[3]   // 1.06140542
    M2s.mk 6, v21
    M2s.v fmla, 6, 10, 4
    M2s.mk 4, v20
    M2s.v fmla, 4, 10, 6
    M2s.mk 6, v19
    M2s.v fmla, 6, 10, 4
    M2s.mk 4, v25
    M2s.v fmls, 4, 6, 2
    M2s.bk bit, 4, 0, v26.16b   // -0
    stp q4, q5, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    ldr q1, [x3, #192]
    facgt v1.4s, v0.4s, v1.4s   // |x| > 9.34569, any of them?
    umaxv s1, v1.4s
    fmov w9, s1
    cbnz w9, 13f
    fmul v1.4s, v0.4s, v0.4s
    fmul v2.4s, v1.4s, v31.s[0]   // 1.44269502
    fadd v2.4s, v28.4s, v2.4s   // 12582912
    fsub v3.4s, v2.4s, v28.4s   // 12582912
    fmls v1.4s, v3.4s, v31.s[1]   // 0.693145752
    fmls v1.4s, v3.4s, v31.s[2]   // 1.42860677e-06
    mov v3.16b, v23.16b
    fmls v3.4s, v1.4s, v30.s[0]   // 0.166683957
    fmul v4.4s, v1.4s, v1.4s
    mov v5.16b, v24.16b
    fmls v5.4s, v1.4s, v31.s[3]   // 0.00824739039
    fmla v3.4s, v4.4s, v5.4s
    shl v2.4s, v2.4s, #23
    fabs v5.4s, v0.4s
    sub v2.4s, v25.4s, v2.4s   // 1
    mov v6.16b, v25.16b
    fmla v6.4s, v5.4s, v30.s[2]   // 0.327591091
    fdiv v5.4s, v25.4s, v6.4s   // 1
    fmul v1.4s, v1.4s, v30.s[1]   // 0.999999404
    fmls v1.4s, v4.4s, v3.4s
    mov v3.16b, v2.16b
    fmls v3.4s, v2.4s, v1.4s
    fmul v1.4s, v3.4s, v5.4s
    mov v2.16b, v22.16b
    fmla v2.4s, v5.4s, v30.s[3]   // 1.06140542
    mov v3.16b, v21.16b
    fmla v3.4s, v5.4s, v2.4s
    mov v2.16b, v20.16b
    fmla v2.4s, v5.4s, v3.4s
    mov v3.16b, v19.16b
    fmla v3.4s, v5.4s, v2.4s
    mov v2.16b, v25.16b
    fmls v2.4s, v3.4s, v1.4s
    bit v2.16b, v0.16b, v26.16b   // -0
    mov v0.16b, v2.16b
    b 10f
13:
    fmul v1.4s, v0.4s, v0.4s
    fneg v1.4s, v1.4s
    fmul v2.4s, v1.4s, v31.s[0]   // 1.44269502
    fcvtns v2.4s, v2.4s
    scvtf v3.4s, v2.4s
    mov v4.16b, v1.16b
    fmls v4.4s, v3.4s, v31.s[1]   // 0.693145752
    fmls v4.4s, v3.4s, v31.s[2]   // 1.42860677e-06
    ldr q17, [x3, #208]   // 0.000198527618
    ldr q3, [x3, #224]   // 0.00139304355
    fmla v3.4s, v4.4s, v17.4s   // 0.000198527618
    ldr q5, [x3, #240]   // 0.00833336078
    fmla v5.4s, v4.4s, v3.4s
    ldr q3, [x3, #256]   // 0.0416664854
    fmla v3.4s, v4.4s, v5.4s
    ldr q5, [x3, #272]   // 0.166666672
    fmla v5.4s, v4.4s, v3.4s
    ldr q3, [x3, #288]   // 0.5
    fmla v3.4s, v4.4s, v5.4s
    fmul v5.4s, v4.4s, v4.4s
    fmla v4.4s, v3.4s, v5.4s
    sshr v3.4s, v2.4s, #1
    sub v2.4s, v2.4s, v3.4s
    ldr q18, [x3, #304]   // 127
    add v3.4s, v3.4s, v18.4s   // 127
    fabs v5.4s, v0.4s
    shl v3.4s, v3.4s, #23
    fadd v4.4s, v25.4s, v4.4s   // 1
    add v2.4s, v18.4s, v2.4s   // 127
    mov v6.16b, v25.16b
    fmla v6.4s, v5.4s, v30.s[2]   // 0.327591091
    fmul v3.4s, v4.4s, v3.4s
    fdiv v4.4s, v25.4s, v6.4s   // 1
    shl v2.4s, v2.4s, #23
    fmul v2.4s, v3.4s, v2.4s
    ldr q17, [x3, #320]   // -104
    fcmgt v3.4s, v17.4s, v1.4s   // -104
    mov v5.16b, v22.16b
    fmla v5.4s, v4.4s, v30.s[3]   // 1.06140542
    bic v2.16b, v2.16b, v3.16b
    mov v3.16b, v21.16b
    fmla v3.4s, v4.4s, v5.4s
    ldr q18, [x3, #336]   // 100
    fcmgt v1.4s, v1.4s, v18.4s   // 100
    ldr q17, [x3, #352]   // inf
    bsl v1.16b, v17.16b, v2.16b
    mov v2.16b, v20.16b
    fmla v2.4s, v4.4s, v3.4s
    fmul v1.4s, v1.4s, v4.4s
    mov v3.16b, v19.16b
    fmla v3.4s, v4.4s, v2.4s
    mov v2.16b, v25.16b
    fmls v2.4s, v3.4s, v1.4s
    and v0.16b, v0.16b, v26.16b   // -0
    eor v0.16b, v2.16b, v0.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// exp2.
    .globl _pk_m_exp2_f4
    .p2align 4
_pk_m_exp2_f4:
    M_enter M_k_exp2_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldr q23, [x3, #128]
    subs x2, x2, #16
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4s.r facge, 4, v30.4s, 0   // |x| <= 125.9, all of them?
    and v4.16b, v4.16b, v5.16b
    and v6.16b, v6.16b, v7.16b
    and v4.16b, v4.16b, v6.16b
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, 5f
    M4s.k fadd, 4, 0, v29.4s   // 12582912
    M4s.k fsub, 8, 4, v29.4s   // 12582912
    M4s.v fsub, 0, 0, 8
    M4s.mk 8, v28
    M4s.k fmla, 8, 0, v31.s[0]   // 0.000153592089
    M4s.mk 12, v27
    M4s.v fmla, 12, 0, 8
    M4s.mk 8, v26
    M4s.v fmla, 8, 0, 12
    M4s.mk 12, v25
    M4s.v fmla, 12, 0, 8
    M4s.mk 8, v24
    M4s.v fmla, 8, 0, 12
    M4s.mk 12, v23
    M4s.v fmla, 12, 0, 8
    M4s.i shl, 0, 4, 23
    M4s.v add, 0, 12, 0
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
2:  subs x2, x2, #16
    b.hs 1b
7:  M_rest f4, 16
    M_leave
5:  sub x10, x1, #64   // the long way, a vector at a time
    mov x12, #4
6:  ldr q0, [x10], #16
    frintn v1.4s, v0.4s
    fsub v2.4s, v0.4s, v1.4s
    mov v3.16b, v28.16b
    fmla v3.4s, v2.4s, v31.s[0]   // 0.000153592089
    mov v4.16b, v27.16b
    fmla v4.4s, v2.4s, v3.4s
    fcvtns v1.4s, v1.4s
    mov v3.16b, v26.16b
    fmla v3.4s, v2.4s, v4.4s
    mov v4.16b, v25.16b
    fmla v4.4s, v2.4s, v3.4s
    mov v3.16b, v24.16b
    fmla v3.4s, v2.4s, v4.4s
    mov v4.16b, v23.16b
    fmla v4.4s, v2.4s, v3.4s
    sshr v2.4s, v1.4s, #1
    sub v1.4s, v1.4s, v2.4s
    ldr q21, [x3, #144]   // 127
    add v2.4s, v2.4s, v21.4s   // 127
    add v1.4s, v21.4s, v1.4s   // 127
    shl v2.4s, v2.4s, #23
    fmul v2.4s, v4.4s, v2.4s
    shl v1.4s, v1.4s, #23
    fmul v1.4s, v2.4s, v1.4s
    ldr q22, [x3, #160]   // 128
    fcmge v2.4s, v0.4s, v22.4s   // 128
    ldr q21, [x3, #176]   // inf
    bsl v2.16b, v21.16b, v1.16b
    ldr q22, [x3, #192]   // -150
    fcmgt v0.4s, v22.4s, v0.4s   // -150
    bic v0.16b, v2.16b, v0.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// expm1: exp(x) in two floats, less 1.
    .globl _pk_m_expm1_f4
    .p2align 4
_pk_m_expm1_f4:
    M_enter M_k_expm1_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldr q25, [x3, #96]
    ldp q24, q23, [x3, #96]
    ldp q22, q21, [x3, #128]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.r facge, 2, v30.4s, 0   // |x| <= 16.6, all of them?
    and v2.16b, v2.16b, v3.16b
    smin v3.4s, v0.4s, v1.4s
    ldr q4, [x3, #160]
    cmeq v3.4s, v3.4s, v4.4s   // and no -0.0: its bits are the lowest whole number
    bic v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2s.mk 2, v24
    M2s.k fmla, 2, 0, v31.s[0]   // 1.44269502
    M2s.k fsub, 4, 2, v24.4s   // 12582912
    M2s.k fmla, 0, 4, v31.s[1]   // -0.693145752
    M2s.k fmul, 4, 4, v31.s[2]   // -1.42860677e-06
    M2s.v fadd, 6, 0, 4
    M2s.mk 8, v23
    M2s.k fmla, 8, 6, v31.s[3]   // 0.000198096022
    M2s.mk 10, v22
    M2s.v fmla, 10, 6, 8
    M2s.mk 8, v21
    M2s.v fmla, 8, 6, 10
    M2s.v fmul, 10, 6, 8
    M2s.k fadd, 12, 10, v28.4s   // 0.166666657
    M2s.v fsub, 0, 6, 0
    M2s.v fsub, 0, 4, 0
    M2s.v fmul, 4, 6, 12
    M2s.k fsub, 14, 12, v28.4s   // 0.166666657
    M2s.k fadd, 16, 4, v27.4s   // 0.5
    M2s.v fsub, 14, 10, 14
    M2s.v fmls, 10, 6, 8
    M2s.v fmls, 10, 0, 8
    M2s.v fsub, 8, 14, 10
    M2s.r fsub, 10, v27.4s, 16   // 0.5
    M2s.m 14, 4
    M2s.v fmls, 14, 6, 12
    M2s.v fmls, 14, 0, 12
    M2s.v fmls, 14, 6, 8
    M2s.i shl, 2, 2, 23
    M2s.v fadd, 4, 4, 10
    M2s.v fsub, 4, 4, 14
    M2s.v fmul, 8, 6, 6
    M2s.v fadd, 10, 6, 6
    M2s.m 12, 8
    M2s.v fmls, 12, 6, 6
    M2s.v fmls, 12, 0, 10
    M2s.v fmul, 10, 16, 8
    M2s.m 14, 10
    M2s.v fmls, 14, 16, 8
    M2s.v fmla, 14, 16, 12
    M2s.v fmls, 14, 4, 8
    M2s.v fadd, 4, 6, 10
    M2s.v fsub, 6, 4, 6
    M2s.v fsub, 6, 10, 6
    M2s.v fsub, 0, 0, 14
    M2s.k fadd, 8, 4, v29.4s   // 1
    M2s.v add, 10, 8, 2
    M2s.k fadd, 12, 10, v26.4s   // -1
    M2s.r fsub, 8, v29.4s, 8   // 1
    M2s.v fadd, 4, 4, 8
    M2s.v fadd, 0, 6, 0
    M2s.v fadd, 0, 0, 4
    M2s.v fsub, 4, 12, 10
    M2s.r add, 2, v29.4s, 2   // 1
    M2s.v fmul, 0, 0, 2
    M2s.v fsub, 2, 12, 4
    M2s.v fsub, 2, 10, 2
    M2s.r fsub, 4, v26.4s, 4   // -1
    M2s.v fadd, 2, 2, 4
    M2s.v fadd, 0, 0, 2
    M2s.v fadd, 0, 12, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fmul v1.4s, v0.4s, v31.s[0]   // 1.44269502
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    fmul v3.4s, v2.4s, v31.s[2]   // -1.42860677e-06
    fmul v2.4s, v2.4s, v31.s[1]   // -0.693145752
    fadd v4.4s, v0.4s, v2.4s
    fadd v5.4s, v4.4s, v3.4s
    mov v6.16b, v23.16b
    fmla v6.4s, v5.4s, v31.s[3]   // 0.000198096022
    mov v7.16b, v22.16b
    fmla v7.4s, v5.4s, v6.4s
    mov v6.16b, v21.16b
    fmla v6.4s, v5.4s, v7.4s
    fmul v7.4s, v5.4s, v6.4s
    fsub v8.4s, v4.4s, v0.4s
    fsub v2.4s, v2.4s, v8.4s
    fsub v8.4s, v4.4s, v8.4s
    fsub v8.4s, v0.4s, v8.4s
    fadd v2.4s, v8.4s, v2.4s
    ldr q19, [x3, #176]   // 0
    fadd v2.4s, v19.4s, v2.4s   // 0
    fadd v8.4s, v7.4s, v28.4s   // 0.166666657
    fsub v9.4s, v5.4s, v4.4s
    fsub v3.4s, v3.4s, v9.4s
    fsub v9.4s, v5.4s, v9.4s
    fsub v4.4s, v4.4s, v9.4s
    fadd v3.4s, v4.4s, v3.4s
    fadd v2.4s, v2.4s, v3.4s
    fsub v3.4s, v8.4s, v7.4s
    fsub v4.4s, v28.4s, v3.4s   // 0.166666657
    fsub v3.4s, v8.4s, v3.4s
    fsub v3.4s, v7.4s, v3.4s
    fadd v3.4s, v3.4s, v4.4s
    fneg v4.4s, v7.4s
    fmla v4.4s, v5.4s, v6.4s
    fmla v4.4s, v2.4s, v6.4s
    fadd v3.4s, v4.4s, v3.4s
    fmul v4.4s, v5.4s, v8.4s
    fadd v6.4s, v4.4s, v27.4s   // 0.5
    fsub v7.4s, v6.4s, v4.4s
    fsub v9.4s, v6.4s, v7.4s
    fsub v7.4s, v27.4s, v7.4s   // 0.5
    fsub v9.4s, v4.4s, v9.4s
    fadd v7.4s, v9.4s, v7.4s
    fneg v4.4s, v4.4s
    fmla v4.4s, v5.4s, v8.4s
    fmla v4.4s, v2.4s, v8.4s
    fmla v4.4s, v5.4s, v3.4s
    fadd v3.4s, v4.4s, v7.4s
    fmul v4.4s, v5.4s, v5.4s
    fneg v7.4s, v4.4s
    fmla v7.4s, v5.4s, v5.4s
    fadd v8.4s, v5.4s, v5.4s
    fmla v7.4s, v2.4s, v8.4s
    fmul v8.4s, v6.4s, v4.4s
    fneg v9.4s, v8.4s
    fmla v9.4s, v6.4s, v4.4s
    fmla v9.4s, v6.4s, v7.4s
    fmla v9.4s, v3.4s, v4.4s
    fadd v2.4s, v2.4s, v9.4s
    sshr v3.4s, v1.4s, #1
    sub v1.4s, v1.4s, v3.4s
    ldr q20, [x3, #192]   // 127
    add v1.4s, v20.4s, v1.4s   // 127
    add v3.4s, v3.4s, v20.4s   // 127
    shl v3.4s, v3.4s, #23
    shl v1.4s, v1.4s, #23
    fadd v4.4s, v5.4s, v8.4s
    fsub v6.4s, v4.4s, v5.4s
    fsub v7.4s, v8.4s, v6.4s
    fsub v6.4s, v4.4s, v6.4s
    fsub v5.4s, v5.4s, v6.4s
    fadd v5.4s, v5.4s, v7.4s
    fadd v2.4s, v5.4s, v2.4s
    fadd v5.4s, v4.4s, v29.4s   // 1
    ldr q19, [x3, #208]   // -104
    fcmgt v6.4s, v19.4s, v0.4s   // -104
    fmul v7.4s, v5.4s, v3.4s
    fmul v7.4s, v7.4s, v1.4s
    bic v7.16b, v7.16b, v6.16b
    fsub v5.4s, v29.4s, v5.4s   // 1
    fadd v4.4s, v4.4s, v5.4s
    fadd v2.4s, v2.4s, v4.4s
    fmul v2.4s, v2.4s, v3.4s
    fmul v1.4s, v1.4s, v2.4s
    bic v1.16b, v1.16b, v6.16b
    fadd v2.4s, v7.4s, v26.4s   // -1
    fsub v3.4s, v2.4s, v7.4s
    fsub v4.4s, v26.4s, v3.4s   // -1
    fsub v3.4s, v2.4s, v3.4s
    fsub v3.4s, v7.4s, v3.4s
    fadd v3.4s, v3.4s, v4.4s
    fadd v1.4s, v1.4s, v3.4s
    fadd v1.4s, v2.4s, v1.4s
    ldr q20, [x3, #224]   // 88.7228317
    fcmgt v2.4s, v0.4s, v20.4s   // 88.7228317
    ldr q19, [x3, #240]   // inf
    bsl v2.16b, v19.16b, v1.16b
    ldr q20, [x3, #256]   // -16.6355324
    fcmgt v1.4s, v20.4s, v0.4s   // -16.6355324
    bsl v1.16b, v26.16b, v2.16b
    ldr q19, [x3, #160]   // -0
    cmeq v2.4s, v0.4s, v19.4s   // -0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// log2, log10 and log1p: as log.
    .globl _pk_m_log2_f4
    .p2align 4
_pk_m_log2_f4:
    M_enter M_k_log2_f4
    ldp q31, q30, [x3, #0]
    ldr q29, [x3, #32]
    ldp q25, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldr q24, [x3, #96]
    subs x2, x2, #16
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4s.k sub, 4, 0, v30.4s   // an ordinary number over 0, all of them?
    umax v4.4s, v4.4s, v5.4s
    umax v6.4s, v6.4s, v7.4s
    umax v4.4s, v4.4s, v6.4s
    umaxv s4, v4.4s
    fmov w9, s4
    movz w10, #0x7f00, lsl #16
    cmp w9, w10
    b.hs 5f
    M4s.k sub, 4, 0, v27.4s   // 0.75
    M4s.bk and, 4, 4, v26.16b   // -inf
    M4s.v sub, 0, 0, 4
    M4s.k fadd, 8, 0, v25.4s   // 1
    M4s.k fadd, 12, 0, v28.4s   // -1
    M4s.i scvtf, 4, 4, 23
    M4s.k fsub, 16, 8, v25.4s   // 1
    M4s.v fsub, 0, 0, 16
    M4s.r fdiv, 16, v25.4s, 8   // 1
    M4s.mk 20, v25
    M4s.v fmls, 20, 8, 16
    M4s.v fmls, 20, 16, 0
    M4s.v fmul, 0, 12, 16
    M4s.m 8, 0
    M4s.v fmls, 8, 16, 12
    M4s.v fmls, 8, 0, 20
    M4s.k fmul, 12, 0, v31.s[0]   // 2.88539004
    M4s.m 16, 12
    M4s.k fmls, 16, 0, v31.s[0]   // 2.88539004
    M4s.k fmla, 16, 8, v31.s[0]   // 2.88539004
    M4s.k fmls, 16, 0, v31.s[2]   // 3.27344729e-08
    M4s.v fadd, 8, 4, 12
    M4s.v fsub, 4, 8, 4
    M4s.v fsub, 4, 12, 4
    M4s.v fsub, 4, 4, 16
    M4s.v fmul, 12, 0, 0
    M4s.v fmul, 0, 0, 12
    M4s.mk 16, v24
    M4s.k fmla, 16, 12, v31.s[1]   // 0.437455028
    M4s.c 20, 112   // 0.961801291
    M4s.v fmla, 20, 12, 16
    M4s.v fmul, 0, 20, 0
    M4s.v fadd, 12, 8, 0
    M4s.v fsub, 8, 12, 8
    M4s.v fsub, 0, 0, 8
    M4s.k fmls, 4, 0, v28.s[0]   // -1
    M4s.v fadd, 0, 12, 4
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
2:  subs x2, x2, #16
    b.hs 1b
7:  M_rest f4, 16
    M_leave
5:  sub x10, x1, #64   // the long way, a vector at a time
    mov x12, #4
6:  ldr q0, [x10], #16
    fcmgt v1.4s, v30.4s, v0.4s   // 1.17549435e-38
    ldr q22, [x3, #128]   // 1.84467441e+19
    fmul v2.4s, v0.4s, v22.4s   // 1.84467441e+19
    bif v2.16b, v0.16b, v1.16b
    ldr q23, [x3, #144]   // 1.33333337
    fmul v3.4s, v2.4s, v23.4s   // 1.33333337
    ushr v3.4s, v3.4s, #23
    ldr q22, [x3, #160]   // 255
    and v3.16b, v3.16b, v22.16b   // 255
    ldr q23, [x3, #176]   // 127
    sub v3.4s, v3.4s, v23.4s   // 127
    shl v4.4s, v3.4s, #23
    sub v2.4s, v2.4s, v4.4s
    fadd v4.4s, v2.4s, v25.4s   // 1
    ldr q22, [x3, #192]   // 64
    sub v5.4s, v3.4s, v22.4s   // 64
    bsl v1.16b, v5.16b, v3.16b
    scvtf v1.4s, v1.4s
    fdiv v3.4s, v25.4s, v4.4s   // 1
    fadd v5.4s, v2.4s, v28.4s   // -1
    fsub v6.4s, v4.4s, v25.4s   // 1
    fsub v7.4s, v2.4s, v6.4s
    fsub v6.4s, v4.4s, v6.4s
    mov v8.16b, v25.16b
    fmls v8.4s, v4.4s, v3.4s
    fsub v4.4s, v25.4s, v6.4s   // 1
    fadd v4.4s, v4.4s, v7.4s
    fmls v8.4s, v4.4s, v3.4s
    fmul v4.4s, v5.4s, v3.4s
    fsub v6.4s, v5.4s, v28.4s   // -1
    fsub v2.4s, v2.4s, v6.4s
    fsub v6.4s, v5.4s, v6.4s
    fsub v6.4s, v28.4s, v6.4s   // -1
    fadd v2.4s, v6.4s, v2.4s
    fneg v6.4s, v4.4s
    fmla v6.4s, v5.4s, v3.4s
    fmla v6.4s, v2.4s, v3.4s
    fmla v6.4s, v4.4s, v8.4s
    fmul v2.4s, v4.4s, v4.4s
    mov v3.16b, v24.16b
    fmla v3.4s, v2.4s, v31.s[1]   // 0.437455028
    ldr q5, [x3, #112]   // 0.961801291
    fmla v5.4s, v2.4s, v3.4s
    fmul v2.4s, v4.4s, v2.4s
    fmul v2.4s, v5.4s, v2.4s
    fmul v3.4s, v4.4s, v31.s[0]   // 2.88539004
    fadd v5.4s, v1.4s, v3.4s
    fneg v7.4s, v3.4s
    fmla v7.4s, v4.4s, v31.s[0]   // 2.88539004
    fmla v7.4s, v6.4s, v31.s[0]   // 2.88539004
    fmla v7.4s, v4.4s, v31.s[2]   // 3.27344729e-08
    fadd v4.4s, v5.4s, v2.4s
    fsub v6.4s, v4.4s, v5.4s
    fsub v2.4s, v2.4s, v6.4s
    fsub v6.4s, v4.4s, v6.4s
    fsub v6.4s, v5.4s, v6.4s
    fadd v2.4s, v6.4s, v2.4s
    fsub v6.4s, v5.4s, v1.4s
    fsub v3.4s, v3.4s, v6.4s
    fsub v5.4s, v5.4s, v6.4s
    fsub v1.4s, v1.4s, v5.4s
    fadd v1.4s, v1.4s, v3.4s
    fadd v1.4s, v7.4s, v1.4s
    fadd v1.4s, v1.4s, v2.4s
    fadd v1.4s, v4.4s, v1.4s
    fcmeq v2.4s, v0.4s, v0.4s
    ldr q23, [x3, #208]   // nan
    eor v2.16b, v2.16b, v23.16b   // nan
    fcmeq v3.4s, v0.4s, #0.0
    fcmlt v4.4s, v0.4s, #0.0
    orr v2.16b, v4.16b, v2.16b
    ldr q22, [x3, #224]   // inf
    fcmeq v0.4s, v0.4s, v22.4s   // inf
    bsl v0.16b, v22.16b, v1.16b
    ldr q23, [x3, #240]   // nan
    bsl v2.16b, v23.16b, v0.16b
    bsl v3.16b, v26.16b, v2.16b
    mov v0.16b, v3.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_log10_f4
    .p2align 4
_pk_m_log10_f4:
    M_enter M_k_log10_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q24, q27, [x3, #48]
    ldp q26, q25, [x3, #80]
    ldp q23, q22, [x3, #112]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.k sub, 2, 0, v29.4s   // an ordinary number over 0, all of them?
    umax v2.4s, v2.4s, v3.4s
    umaxv s2, v2.4s
    fmov w9, s2
    movz w10, #0x7f00, lsl #16
    cmp w9, w10
    b.hs 5f
    M2s.k sub, 2, 0, v27.4s   // 0.75
    M2s.bk and, 2, 2, v26.16b   // -inf
    M2s.v sub, 0, 0, 2
    M2s.i scvtf, 2, 2, 23
    M2s.k fadd, 4, 0, v24.4s   // 1
    M2s.k fadd, 6, 0, v25.4s   // -1
    M2s.r fdiv, 8, v24.4s, 4   // 1
    M2s.k fsub, 10, 4, v24.4s   // 1
    M2s.v fsub, 0, 0, 10
    M2s.mk 10, v24
    M2s.v fmls, 10, 4, 8
    M2s.v fmls, 10, 8, 0
    M2s.v fmul, 0, 6, 8
    M2s.m 4, 0
    M2s.v fmls, 4, 6, 8
    M2s.v fmls, 4, 0, 10
    M2s.v fmul, 6, 0, 0
    M2s.k fmul, 8, 0, v31.s[0]   // 0.868588984
    M2s.mk 10, v23
    M2s.k fmla, 10, 6, v31.s[2]   // 0.131428987
    M2s.mk 12, v22
    M2s.v fmla, 12, 6, 10
    M2s.v fmul, 6, 0, 6
    M2s.v fmul, 6, 12, 6
    M2s.m 10, 8
    M2s.k fmls, 10, 0, v31.s[0]   // 0.868588984
    M2s.k fmla, 10, 4, v31.s[0]   // 0.868588984
    M2s.k fmls, 10, 0, v30.s[0]   // -2.17075726e-08
    M2s.k fmul, 0, 2, v31.s[1]   // 0.30103001
    M2s.m 4, 0
    M2s.k fmls, 4, 2, v31.s[1]   // 0.30103001
    M2s.k fmls, 4, 2, v31.s[3]   // -1.43209888e-08
    M2s.v fadd, 2, 0, 8
    M2s.v fsub, 0, 0, 2
    M2s.v fadd, 0, 8, 0
    M2s.v fsub, 0, 0, 4
    M2s.v fsub, 0, 0, 10
    M2s.v fadd, 4, 2, 6
    M2s.v fsub, 2, 2, 4
    M2s.v fadd, 2, 6, 2
    M2s.v fadd, 0, 0, 2
    M2s.v fadd, 0, 4, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    ldr q20, [x3, #144]   // 1.84467441e+19
    fmul v1.4s, v0.4s, v20.4s   // 1.84467441e+19
    fcmgt v2.4s, v29.4s, v0.4s   // 1.17549435e-38
    bif v1.16b, v0.16b, v2.16b
    ldr q21, [x3, #160]   // 1.33333337
    fmul v3.4s, v1.4s, v21.4s   // 1.33333337
    ushr v3.4s, v3.4s, #23
    ldr q20, [x3, #176]   // 255
    and v3.16b, v3.16b, v20.16b   // 255
    ldr q21, [x3, #192]   // 127
    sub v3.4s, v3.4s, v21.4s   // 127
    shl v4.4s, v3.4s, #23
    sub v1.4s, v1.4s, v4.4s
    fadd v4.4s, v1.4s, v24.4s   // 1
    fadd v5.4s, v1.4s, v25.4s   // -1
    fsub v6.4s, v5.4s, v25.4s   // -1
    ldr q20, [x3, #208]   // 64
    sub v7.4s, v3.4s, v20.4s   // 64
    bsl v2.16b, v7.16b, v3.16b
    scvtf v2.4s, v2.4s
    fsub v3.4s, v5.4s, v6.4s
    fsub v6.4s, v1.4s, v6.4s
    fsub v3.4s, v25.4s, v3.4s   // -1
    fadd v3.4s, v3.4s, v6.4s
    fdiv v6.4s, v24.4s, v4.4s   // 1
    fsub v7.4s, v4.4s, v24.4s   // 1
    fsub v1.4s, v1.4s, v7.4s
    fsub v7.4s, v4.4s, v7.4s
    fsub v7.4s, v24.4s, v7.4s   // 1
    fadd v1.4s, v7.4s, v1.4s
    mov v7.16b, v24.16b
    fmls v7.4s, v4.4s, v6.4s
    fmls v7.4s, v1.4s, v6.4s
    fmul v1.4s, v5.4s, v6.4s
    fneg v4.4s, v1.4s
    fmla v4.4s, v5.4s, v6.4s
    fmla v4.4s, v3.4s, v6.4s
    fmla v4.4s, v1.4s, v7.4s
    fmul v3.4s, v1.4s, v1.4s
    fmul v5.4s, v2.4s, v31.s[1]   // 0.30103001
    fmul v6.4s, v1.4s, v31.s[0]   // 0.868588984
    mov v7.16b, v23.16b
    fmla v7.4s, v3.4s, v31.s[2]   // 0.131428987
    mov v8.16b, v22.16b
    fmla v8.4s, v3.4s, v7.4s
    fmul v3.4s, v1.4s, v3.4s
    fmul v3.4s, v8.4s, v3.4s
    fneg v7.4s, v5.4s
    fmla v7.4s, v2.4s, v31.s[1]   // 0.30103001
    fmla v7.4s, v2.4s, v31.s[3]   // -1.43209888e-08
    fneg v2.4s, v6.4s
    fmla v2.4s, v1.4s, v31.s[0]   // 0.868588984
    fmla v2.4s, v4.4s, v31.s[0]   // 0.868588984
    fmla v2.4s, v1.4s, v30.s[0]   // -2.17075726e-08
    fadd v1.4s, v5.4s, v6.4s
    fsub v4.4s, v5.4s, v1.4s
    fadd v4.4s, v6.4s, v4.4s
    fadd v4.4s, v7.4s, v4.4s
    fadd v2.4s, v2.4s, v4.4s
    fadd v4.4s, v1.4s, v3.4s
    fsub v1.4s, v1.4s, v4.4s
    fadd v1.4s, v3.4s, v1.4s
    fadd v1.4s, v2.4s, v1.4s
    fadd v1.4s, v4.4s, v1.4s
    fcmeq v2.4s, v0.4s, v0.4s
    ldr q21, [x3, #224]   // nan
    eor v2.16b, v2.16b, v21.16b   // nan
    fcmlt v3.4s, v0.4s, #0.0
    orr v2.16b, v3.16b, v2.16b
    ldr q20, [x3, #240]   // inf
    fcmeq v3.4s, v0.4s, v20.4s   // inf
    bsl v3.16b, v20.16b, v1.16b
    ldr q21, [x3, #256]   // nan
    bsl v2.16b, v21.16b, v3.16b
    fcmeq v0.4s, v0.4s, #0.0
    bsl v0.16b, v26.16b, v2.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_log1p_f4
    .p2align 4
_pk_m_log1p_f4:
    M_enter M_k_log1p_f4
    ldp q31, q30, [x3, #0]
    ldp q25, q29, [x3, #16]
    ldp q28, q27, [x3, #48]
    ldp q26, q24, [x3, #80]
    ldr q23, [x3, #112]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.k fadd, 2, 0, v25.4s
    M2s.k sub, 2, 2, v29.4s   // an ordinary number over 0, all of them?
    umax v2.4s, v2.4s, v3.4s
    umaxv s2, v2.4s
    fmov w9, s2
    movz w10, #0x7e00, lsl #16
    cmp w9, w10
    b.hs 5f
    smin v2.4s, v0.4s, v1.4s
    ldr q3, [x3, #128]
    cmeq v2.4s, v2.4s, v3.4s   // and no -0.0: its bits are the lowest whole number
    umaxv s2, v2.4s
    fmov w9, s2
    cbnz w9, 5f
    M2s.k fadd, 2, 0, v25.4s   // 1
    M2s.k sub, 2, 2, v27.4s   // 0.75
    M2s.bk and, 2, 2, v26.16b   // -inf
    M2s.r sub, 4, v25.4s, 2   // 1
    M2s.i scvtf, 2, 2, 23
    M2s.k fsub, 6, 4, v25.4s   // 1
    M2s.v fmla, 6, 0, 4
    M2s.k fadd, 0, 6, v28.4s   // 2
    M2s.r fdiv, 4, v25.4s, 0   // 1
    M2s.v fmul, 8, 6, 4
    M2s.r fsub, 10, v28.4s, 0   // 2
    M2s.v fadd, 10, 6, 10
    M2s.mk 12, v25
    M2s.v fmls, 12, 0, 4
    M2s.v fmls, 12, 10, 4
    M2s.m 0, 8
    M2s.v fmls, 0, 6, 4
    M2s.v fmls, 0, 8, 12
    M2s.v fmul, 4, 8, 8
    M2s.k fmul, 6, 2, v31.s[0]   // 0.693147182
    M2s.mk 10, v24
    M2s.k fmla, 10, 4, v31.s[2]   // 0.302729487
    M2s.mk 12, v23
    M2s.v fmla, 12, 4, 10
    M2s.v fmul, 4, 8, 4
    M2s.v fmul, 4, 12, 4
    M2s.k fmul, 8, 8, v28.s[0]   // 2
    M2s.m 10, 6
    M2s.k fmls, 10, 2, v31.s[0]   // 0.693147182
    M2s.k fmls, 10, 2, v31.s[1]   // -1.90465421e-09
    M2s.v fadd, 2, 6, 8
    M2s.v fsub, 6, 6, 2
    M2s.v fadd, 6, 8, 6
    M2s.v fsub, 6, 6, 10
    M2s.k fmls, 6, 0, v28.s[0]   // 2
    M2s.v fadd, 0, 2, 4
    M2s.v fsub, 2, 2, 0
    M2s.v fadd, 2, 4, 2
    M2s.v fadd, 2, 6, 2
    M2s.v fadd, 0, 0, 2
    stp q0, q1, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fadd v1.4s, v0.4s, v25.4s   // 1
    ldr q21, [x3, #144]   // 1.84467441e+19
    fmul v2.4s, v0.4s, v21.4s   // 1.84467441e+19
    fcmgt v3.4s, v29.4s, v0.4s   // 1.17549435e-38
    bif v2.16b, v0.16b, v3.16b
    fcmgt v4.4s, v29.4s, v1.4s   // 1.17549435e-38
    fmul v5.4s, v1.4s, v21.4s   // 1.84467441e+19
    bit v1.16b, v5.16b, v4.16b
    ldr q22, [x3, #160]   // 1.33333337
    fmul v1.4s, v1.4s, v22.4s   // 1.33333337
    ushr v1.4s, v1.4s, #23
    ldr q21, [x3, #176]   // 255
    and v1.16b, v1.16b, v21.16b   // 255
    ldr q22, [x3, #192]   // 127
    sub v1.4s, v1.4s, v22.4s   // 127
    ldr q21, [x3, #160]   // 1.33333337
    fmul v5.4s, v2.4s, v21.4s   // 1.33333337
    ushr v5.4s, v5.4s, #23
    ldr q22, [x3, #176]   // 255
    and v5.16b, v5.16b, v22.16b   // 255
    ldr q21, [x3, #192]   // 127
    sub v5.4s, v5.4s, v21.4s   // 127
    shl v6.4s, v5.4s, #23
    sub v2.4s, v2.4s, v6.4s
    shl v6.4s, v1.4s, #23
    sub v6.4s, v25.4s, v6.4s   // 1
    ldr q22, [x3, #208]   // -1
    fadd v7.4s, v2.4s, v22.4s   // -1
    ldr q21, [x3, #224]   // 64
    sub v8.4s, v5.4s, v21.4s   // 64
    bsl v3.16b, v8.16b, v5.16b
    scvtf v3.4s, v3.4s
    fadd v5.4s, v25.4s, v2.4s   // 1
    fsub v8.4s, v5.4s, v25.4s   // 1
    fsub v9.4s, v6.4s, v25.4s   // 1
    fmla v9.4s, v0.4s, v6.4s
    fsub v6.4s, v7.4s, v22.4s   // -1
    fsub v10.4s, v7.4s, v6.4s
    fsub v6.4s, v2.4s, v6.4s
    fsub v10.4s, v22.4s, v10.4s   // -1
    fadd v6.4s, v10.4s, v6.4s
    fsub v2.4s, v2.4s, v8.4s
    fsub v8.4s, v5.4s, v8.4s
    fsub v8.4s, v25.4s, v8.4s   // 1
    fadd v2.4s, v8.4s, v2.4s
    fmul v8.4s, v3.4s, v31.s[0]   // 0.693147182
    fdiv v10.4s, v25.4s, v5.4s   // 1
    mov v11.16b, v25.16b
    fmls v11.4s, v5.4s, v10.4s
    fmls v11.4s, v2.4s, v10.4s
    sub v2.4s, v1.4s, v21.4s   // 64
    bsl v4.16b, v2.16b, v1.16b
    scvtf v1.4s, v4.4s
    fmul v2.4s, v7.4s, v10.4s
    fneg v4.4s, v2.4s
    fmla v4.4s, v7.4s, v10.4s
    fmla v4.4s, v6.4s, v10.4s
    fmla v4.4s, v2.4s, v11.4s
    fmul v4.4s, v4.4s, v28.s[0]   // 2
    fmul v5.4s, v2.4s, v2.4s
    fmul v6.4s, v2.4s, v28.s[0]   // 2
    fmul v2.4s, v2.4s, v5.4s
    fadd v7.4s, v8.4s, v6.4s
    mov v10.16b, v24.16b
    fmla v10.4s, v5.4s, v31.s[2]   // 0.302729487
    mov v11.16b, v23.16b
    fmla v11.4s, v5.4s, v10.4s
    fmul v2.4s, v11.4s, v2.4s
    fadd v5.4s, v9.4s, v28.4s   // 2
    fneg v10.4s, v8.4s
    fmla v10.4s, v3.4s, v31.s[0]   // 0.693147182
    fmla v10.4s, v3.4s, v31.s[1]   // -1.90465421e-09
    fsub v3.4s, v8.4s, v7.4s
    fadd v3.4s, v6.4s, v3.4s
    fadd v3.4s, v10.4s, v3.4s
    fadd v3.4s, v4.4s, v3.4s
    fdiv v4.4s, v25.4s, v5.4s   // 1
    fadd v6.4s, v7.4s, v2.4s
    fsub v7.4s, v7.4s, v6.4s
    fadd v2.4s, v2.4s, v7.4s
    fadd v2.4s, v3.4s, v2.4s
    fadd v2.4s, v6.4s, v2.4s
    fmul v3.4s, v9.4s, v4.4s
    fmul v6.4s, v3.4s, v3.4s
    fmul v7.4s, v3.4s, v28.s[0]   // 2
    mov v8.16b, v24.16b
    fmla v8.4s, v6.4s, v31.s[2]   // 0.302729487
    mov v10.16b, v23.16b
    fmla v10.4s, v6.4s, v8.4s
    fmul v6.4s, v3.4s, v6.4s
    fmul v6.4s, v10.4s, v6.4s
    mov v8.16b, v25.16b
    fmls v8.4s, v5.4s, v4.4s
    fsub v5.4s, v28.4s, v5.4s   // 2
    fadd v5.4s, v9.4s, v5.4s
    fmls v8.4s, v5.4s, v4.4s
    fmul v5.4s, v1.4s, v31.s[0]   // 0.693147182
    fneg v10.4s, v3.4s
    fmla v10.4s, v9.4s, v4.4s
    ldr q22, [x3, #240]   // 0
    fmla v10.4s, v4.4s, v22.4s   // 0
    fmla v10.4s, v3.4s, v8.4s
    fmul v3.4s, v10.4s, v28.s[0]   // 2
    fcmeq v4.4s, v0.4s, v0.4s
    ldr q21, [x3, #256]   // nan
    eor v4.16b, v4.16b, v21.16b   // nan
    fneg v8.4s, v5.4s
    fmla v8.4s, v1.4s, v31.s[0]   // 0.693147182
    fmla v8.4s, v1.4s, v31.s[1]   // -1.90465421e-09
    fcmlt v1.4s, v0.4s, #0.0
    orr v1.16b, v1.16b, v4.16b
    fadd v4.4s, v5.4s, v7.4s
    fsub v5.4s, v5.4s, v4.4s
    fadd v5.4s, v7.4s, v5.4s
    fadd v5.4s, v8.4s, v5.4s
    fadd v3.4s, v3.4s, v5.4s
    fadd v5.4s, v4.4s, v6.4s
    fsub v4.4s, v4.4s, v5.4s
    fadd v4.4s, v6.4s, v4.4s
    fadd v3.4s, v3.4s, v4.4s
    fadd v3.4s, v5.4s, v3.4s
    ldr q22, [x3, #272]   // inf
    fcmeq v4.4s, v0.4s, v22.4s   // inf
    bsl v4.16b, v22.16b, v2.16b
    ldr q21, [x3, #288]   // nan
    bsl v1.16b, v21.16b, v4.16b
    fcmeq v2.4s, v0.4s, #0.0
    bsl v2.16b, v26.16b, v1.16b
    ldr q22, [x3, #208]   // -1
    fcmeq v1.4s, v0.4s, v22.4s   // -1
    fcmgt v4.4s, v22.4s, v0.4s   // -1
    ldr q21, [x3, #304]   // 9.99662469e+37
    fcmge v5.4s, v21.4s, v0.4s   // 9.99662469e+37
    bsl v5.16b, v3.16b, v2.16b
    orr v2.16b, v5.16b, v4.16b
    bsl v1.16b, v26.16b, v2.16b
    ldr q22, [x3, #128]   // -0
    cmeq v2.4s, v0.4s, v22.4s   // -0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// tan: the nearest multiple of pi/2 goes off, then a polynomial in two floats, and 1 over it for the odd ones.
    .globl _pk_m_tan_f4
    .p2align 4
_pk_m_tan_f4:
    M_enter M_k_tan_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q18, q27, [x3, #48]
    ldp q26, q25, [x3, #80]
    ldp q24, q23, [x3, #112]
    ldp q22, q21, [x3, #144]
    ldp q20, q19, [x3, #176]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.r facge, 2, v29.4s, 0   // |x| <= 124.99, all of them?
    and v2.16b, v2.16b, v3.16b
    smin v3.4s, v0.4s, v1.4s
    ldr q4, [x3, #128]
    cmeq v3.4s, v3.4s, v4.4s   // and no -0.0: its bits are the lowest whole number
    bic v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2s.k fmul, 2, 0, v31.s[0]   // 0.636619747
    M2s.r fadd, 2, v27.4s, 2   // 12582912
    M2s.k fsub, 4, 2, v27.4s   // 12582912
    M2s.k fmls, 0, 4, v31.s[1]   // 1.57073975
    M2s.k fmul, 6, 4, v31.s[2]   // -5.65797091e-05
    M2s.k fmul, 4, 4, v31.s[3]   // -9.92093629e-10
    M2s.bk and, 2, 2, v26.16b   // 1
    M2s.r cmeq, 2, v26.4s, 2   // 1
    M2s.v fadd, 8, 0, 6
    M2s.v fsub, 0, 8, 0
    M2s.v fadd, 10, 8, 4
    M2s.v fsub, 0, 6, 0
    M2s.v fsub, 6, 8, 10
    M2s.v fadd, 4, 4, 6
    M2s.v fadd, 0, 0, 4
    M2s.bk and, 4, 2, v23.16b   // -0
    M2s.bv eor, 6, 10, 4
    M2s.bv eor, 0, 0, 4
    M2s.v fmul, 4, 6, 6
    M2s.v fadd, 8, 6, 6
    M2s.m 10, 4
    M2s.v fmls, 10, 6, 6
    M2s.v fmls, 10, 0, 8
    M2s.v fsub, 8, 4, 10
    M2s.mk 12, v22
    M2s.k fmla, 12, 8, v30.s[0]   // 0.00446636463
    M2s.mk 14, v21
    M2s.v fmla, 14, 8, 12
    M2s.mk 12, v20
    M2s.v fmla, 12, 8, 14
    M2s.mk 14, v19
    M2s.v fmla, 14, 8, 12
    M2s.v fmul, 12, 8, 14
    M2s.v fsub, 4, 4, 8
    M2s.r fadd, 14, v25.4s, 12   // 0.133325666
    M2s.v fsub, 4, 4, 10
    M2s.v fmul, 10, 8, 14
    M2s.r fsub, 16, v25.4s, 14   // 0.133325666
    M2s.v fadd, 12, 12, 16
    M2s.m 16, 10
    M2s.v fmls, 16, 8, 14
    M2s.v fmls, 16, 4, 14
    M2s.v fmls, 16, 8, 12
    M2s.r fadd, 12, v24.4s, 10   // 0.333333611
    M2s.r fsub, 14, v24.4s, 12   // 0.333333611
    M2s.v fadd, 10, 10, 14
    M2s.v fsub, 10, 10, 16
    M2s.v fmul, 14, 8, 12
    M2s.m 16, 14
    M2s.v fmls, 16, 8, 12
    M2s.v fmls, 16, 8, 10
    M2s.v fmls, 16, 4, 12
    M2s.r fadd, 4, v18.4s, 14   // 1
    M2s.v fmul, 8, 6, 4
    M2s.u fneg, 10, 8
    M2s.v fmla, 10, 6, 4
    M2s.r fsub, 12, v18.4s, 4   // 1
    M2s.v fadd, 12, 14, 12
    M2s.v fmla, 10, 0, 4
    M2s.v fsub, 0, 12, 16
    M2s.v fmla, 10, 6, 0
    M2s.r fdiv, 0, v18.4s, 8   // 1
    M2s.mk 4, v18
    M2s.v fmls, 4, 8, 0
    M2s.v fmls, 4, 10, 0
    M2s.v fmul, 4, 0, 4
    M2s.bv bit, 10, 4, 2
    M2s.bv bsl, 2, 0, 8
    M2s.v fadd, 0, 2, 10
    stp q0, q1, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
    adrp x11, M_pi_f4@PAGE
    add x11, x11, M_pi_f4@PAGEOFF
6:  ldr q0, [x10], #16
    ldr q1, [x3, #208]
    facgt v1.4s, v1.4s, v0.4s   // |x| < 125, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 13f
    fmul v1.4s, v0.4s, v31.s[0]   // 0.636619747
    frintn v1.4s, v1.4s
    fcvtns v2.4s, v1.4s
    and v2.16b, v2.16b, v26.16b   // 1
    mov v3.16b, v0.16b
    fmls v3.4s, v1.4s, v31.s[1]   // 1.57073975
    cmeq v2.4s, v26.4s, v2.4s   // 1
    fmul v4.4s, v1.4s, v31.s[2]   // -5.65797091e-05
    fmul v1.4s, v1.4s, v31.s[3]   // -9.92093629e-10
    fadd v5.4s, v3.4s, v4.4s
    fsub v6.4s, v5.4s, v3.4s
    fsub v4.4s, v4.4s, v6.4s
    fsub v6.4s, v5.4s, v6.4s
    fsub v3.4s, v3.4s, v6.4s
    fadd v3.4s, v3.4s, v4.4s
    and v4.16b, v2.16b, v23.16b   // -0
    fadd v6.4s, v5.4s, v1.4s
    fsub v5.4s, v5.4s, v6.4s
    eor v6.16b, v6.16b, v4.16b
    fadd v1.4s, v1.4s, v5.4s
    fadd v1.4s, v3.4s, v1.4s
    eor v1.16b, v1.16b, v4.16b
    fmul v3.4s, v6.4s, v6.4s
    fadd v4.4s, v6.4s, v6.4s
    fneg v5.4s, v3.4s
    fmla v5.4s, v6.4s, v6.4s
    fmla v5.4s, v1.4s, v4.4s
    fadd v4.4s, v3.4s, v5.4s
    mov v7.16b, v22.16b
    fmla v7.4s, v4.4s, v30.s[0]   // 0.00446636463
    mov v8.16b, v21.16b
    fmla v8.4s, v4.4s, v7.4s
    mov v7.16b, v20.16b
    fmla v7.4s, v4.4s, v8.4s
    mov v8.16b, v19.16b
    fmla v8.4s, v4.4s, v7.4s
    fmul v7.4s, v4.4s, v8.4s
    fadd v8.4s, v25.4s, v7.4s   // 0.133325666
    fsub v3.4s, v3.4s, v4.4s
    fadd v3.4s, v5.4s, v3.4s
    fmul v5.4s, v4.4s, v8.4s
    fneg v9.4s, v5.4s
    fmla v9.4s, v4.4s, v8.4s
    fmla v9.4s, v3.4s, v8.4s
    fsub v8.4s, v25.4s, v8.4s   // 0.133325666
    fadd v7.4s, v7.4s, v8.4s
    fmla v9.4s, v4.4s, v7.4s
    fadd v7.4s, v24.4s, v5.4s   // 0.333333611
    fsub v8.4s, v24.4s, v7.4s   // 0.333333611
    fadd v5.4s, v5.4s, v8.4s
    fadd v5.4s, v9.4s, v5.4s
    fmul v8.4s, v4.4s, v7.4s
    fneg v9.4s, v8.4s
    fmla v9.4s, v4.4s, v7.4s
    fmla v9.4s, v4.4s, v5.4s
    fmla v9.4s, v3.4s, v7.4s
    fadd v3.4s, v18.4s, v8.4s   // 1
    fmul v4.4s, v6.4s, v3.4s
    fsub v5.4s, v18.4s, v3.4s   // 1
    fadd v5.4s, v8.4s, v5.4s
    fadd v5.4s, v9.4s, v5.4s
    fneg v7.4s, v4.4s
    fmla v7.4s, v6.4s, v3.4s
    fmla v7.4s, v1.4s, v3.4s
    fmla v7.4s, v6.4s, v5.4s
    fdiv v1.4s, v18.4s, v4.4s   // 1
    mov v3.16b, v18.16b
    fmls v3.4s, v4.4s, v1.4s
    fmls v3.4s, v7.4s, v1.4s
    fmul v3.4s, v1.4s, v3.4s
    bit v7.16b, v3.16b, v2.16b
    bsl v2.16b, v1.16b, v4.16b
    fadd v1.4s, v2.4s, v7.4s
    cmeq v2.4s, v0.4s, v23.4s   // -0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
    b 10f
13:
    ushr v1.4s, v0.4s, #23
    ldr q16, [x3, #224]   // 255
    and v1.16b, v1.16b, v16.16b   // 255
    ldr q17, [x3, #240]   // 127
    sub v1.4s, v1.4s, v17.4s   // 127
    ldr q16, [x3, #256]   // 25
    sub v1.4s, v1.4s, v16.4s   // 25
    ldr q17, [x3, #272]   // 65
    cmgt v2.4s, v1.4s, v17.4s   // 65
    ldr q16, [x3, #288]   // nan
    and v2.16b, v2.16b, v16.16b   // nan
    shl v2.4s, v2.4s, #23
    add v2.4s, v0.4s, v2.4s
    sshr v3.4s, v1.4s, #31
    bic v1.16b, v1.16b, v3.16b
    shl v1.4s, v1.4s, #2
    smov x9, v1.s[0]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[0], [x9]
    smov x9, v1.s[1]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[1], [x9]
    smov x9, v1.s[2]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[2], [x9]
    smov x9, v1.s[3]
    add x9, x11, x9, lsl #2
    ld4 {v3.s, v4.s, v5.s, v6.s}[3], [x9]
    fmul v7.4s, v2.4s, v3.4s
    ldr q17, [x3, #304]   // 4
    fmul v8.4s, v7.4s, v17.4s   // 4
    frintn v8.4s, v8.4s
    ldr q16, [x3, #320]   // 0.25
    fmul v9.4s, v8.4s, v16.4s   // 0.25
    fsub v9.4s, v7.4s, v9.4s
    fneg v10.4s, v7.4s
    fmla v10.4s, v2.4s, v3.4s
    fadd v3.4s, v10.4s, v9.4s
    fsub v9.4s, v9.4s, v3.4s
    fadd v9.4s, v10.4s, v9.4s
    fmul v10.4s, v2.4s, v4.4s
    fneg v11.4s, v10.4s
    fmla v11.4s, v2.4s, v4.4s
    fadd v4.4s, v9.4s, v11.4s
    fadd v9.4s, v3.4s, v10.4s
    fsub v11.4s, v9.4s, v3.4s
    fsub v10.4s, v10.4s, v11.4s
    fsub v11.4s, v9.4s, v11.4s
    fsub v3.4s, v3.4s, v11.4s
    fadd v3.4s, v3.4s, v10.4s
    fadd v3.4s, v3.4s, v4.4s
    frintn v4.4s, v7.4s
    fmul v7.4s, v9.4s, v17.4s   // 4
    frintn v7.4s, v7.4s
    fmul v4.4s, v4.4s, v17.4s   // 4
    fsub v4.4s, v8.4s, v4.4s
    fcvtzs v1.4s, v4.4s
    fmul v4.4s, v7.4s, v16.4s   // 0.25
    fsub v4.4s, v9.4s, v4.4s
    frintn v8.4s, v9.4s
    fmul v8.4s, v8.4s, v17.4s   // 4
    fsub v7.4s, v7.4s, v8.4s
    fcvtzs v7.4s, v7.4s
    add v1.4s, v1.4s, v7.4s
    fmul v7.4s, v2.4s, v5.4s
    fadd v8.4s, v3.4s, v4.4s
    fsub v4.4s, v4.4s, v8.4s
    fadd v3.4s, v3.4s, v4.4s
    and v1.16b, v1.16b, v26.16b   // 1
    fadd v4.4s, v8.4s, v7.4s
    cmeq v1.4s, v26.4s, v1.4s   // 1
    fneg v9.4s, v7.4s
    fmla v9.4s, v2.4s, v5.4s
    fmla v9.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v9.4s
    fsub v5.4s, v4.4s, v8.4s
    fsub v6.4s, v7.4s, v5.4s
    fsub v5.4s, v4.4s, v5.4s
    fsub v5.4s, v8.4s, v5.4s
    fadd v5.4s, v5.4s, v6.4s
    fadd v3.4s, v5.4s, v3.4s
    fadd v5.4s, v4.4s, v3.4s
    fsub v4.4s, v4.4s, v5.4s
    fadd v3.4s, v3.4s, v4.4s
    fabs v4.4s, v2.4s
    ldr q17, [x3, #336]   // 0.699999988
    fcmgt v4.4s, v17.4s, v4.4s   // 0.699999988
    fcmeq v6.4s, v0.4s, v0.4s
    ldr q16, [x3, #352]   // nan
    eor v6.16b, v6.16b, v16.16b   // nan
    fabs v7.4s, v0.4s
    ldr q17, [x3, #368]   // inf
    fcmeq v7.4s, v7.4s, v17.4s   // inf
    orr v6.16b, v7.16b, v6.16b
    ldr q16, [x3, #384]   // 6.28318548
    fmul v7.4s, v5.4s, v16.4s   // 6.28318548
    bif v2.16b, v7.16b, v4.16b
    fneg v7.4s, v7.4s
    fmla v7.4s, v5.4s, v16.4s   // 6.28318548
    fmla v7.4s, v3.4s, v16.4s   // 6.28318548
    ldr q17, [x3, #400]   // -1.74845553e-07
    fmla v7.4s, v5.4s, v17.4s   // -1.74845553e-07
    bic v3.16b, v7.16b, v4.16b
    orr v2.16b, v2.16b, v6.16b
    orr v3.16b, v3.16b, v6.16b
    and v4.16b, v1.16b, v23.16b   // -0
    eor v2.16b, v2.16b, v4.16b
    eor v3.16b, v3.16b, v4.16b
    fmul v4.4s, v2.4s, v2.4s
    fneg v5.4s, v4.4s
    fmla v5.4s, v2.4s, v2.4s
    fadd v6.4s, v2.4s, v2.4s
    fmla v5.4s, v3.4s, v6.4s
    fadd v6.4s, v4.4s, v5.4s
    fsub v4.4s, v4.4s, v6.4s
    fadd v4.4s, v5.4s, v4.4s
    mov v5.16b, v22.16b
    fmla v5.4s, v6.4s, v30.s[0]   // 0.00446636463
    mov v7.16b, v21.16b
    fmla v7.4s, v6.4s, v5.4s
    mov v5.16b, v20.16b
    fmla v5.4s, v6.4s, v7.4s
    mov v7.16b, v19.16b
    fmla v7.4s, v6.4s, v5.4s
    fmul v5.4s, v6.4s, v7.4s
    fadd v7.4s, v25.4s, v5.4s   // 0.133325666
    fsub v8.4s, v25.4s, v7.4s   // 0.133325666
    fadd v5.4s, v5.4s, v8.4s
    fmul v8.4s, v6.4s, v7.4s
    fneg v9.4s, v8.4s
    fmla v9.4s, v6.4s, v7.4s
    fmla v9.4s, v4.4s, v7.4s
    fmla v9.4s, v6.4s, v5.4s
    fadd v5.4s, v24.4s, v8.4s   // 0.333333611
    fsub v7.4s, v24.4s, v5.4s   // 0.333333611
    fadd v7.4s, v8.4s, v7.4s
    fadd v7.4s, v9.4s, v7.4s
    fmul v8.4s, v6.4s, v5.4s
    fneg v9.4s, v8.4s
    fmla v9.4s, v6.4s, v5.4s
    fmla v9.4s, v6.4s, v7.4s
    fmla v9.4s, v4.4s, v5.4s
    fadd v4.4s, v18.4s, v8.4s   // 1
    fmul v5.4s, v2.4s, v4.4s
    fsub v6.4s, v18.4s, v4.4s   // 1
    fadd v6.4s, v8.4s, v6.4s
    fadd v6.4s, v9.4s, v6.4s
    fneg v7.4s, v5.4s
    fmla v7.4s, v2.4s, v4.4s
    fmla v7.4s, v3.4s, v4.4s
    fmla v7.4s, v2.4s, v6.4s
    fdiv v2.4s, v18.4s, v5.4s   // 1
    mov v3.16b, v18.16b
    fmls v3.4s, v5.4s, v2.4s
    fmls v3.4s, v7.4s, v2.4s
    bit v5.16b, v2.16b, v1.16b
    fmul v2.4s, v2.4s, v3.4s
    bsl v1.16b, v2.16b, v7.16b
    fadd v1.4s, v5.4s, v1.4s
    cmeq v2.4s, v0.4s, v23.4s   // -0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// asin and acos: a polynomial below 1/2; above it, the same of sqrt((1 - |x|) / 2).
    .globl _pk_m_asin_f4
    .p2align 4
_pk_m_asin_f4:
    M_enter M_k_asin_f4
    ldp q31, q30, [x3, #0]
    ldr q29, [x3, #32]
    ldp q24, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q23, [x3, #96]
    ldp q22, q21, [x3, #128]
    ldr q20, [x3, #160]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.u fabs, 2, 0
    M2s.r fsub, 4, v24.4s, 2   // 1
    M2s.k fmul, 6, 4, v30.s[0]   // 0.5
    M2s.v fmul, 8, 0, 0
    M2s.r fcmgt, 10, v30.4s, 2   // 0.5
    M2s.bv bif, 8, 6, 10
    M2s.u fsqrt, 12, 8
    M2s.r fdiv, 14, v24.4s, 12   // 1
    M2s.v fmul, 16, 4, 14
    M2s.v fmls, 6, 12, 12
    M2s.mk 18, v24
    M2s.v fmls, 18, 12, 14
    M2s.u fneg, 12, 16
    M2s.v fmla, 12, 4, 14
    M2s.v fmls, 12, 14, 6
    M2s.v fmla, 12, 16, 18
    M2s.k fmul, 4, 16, v30.s[0]   // 0.5
    M2s.bv bit, 4, 2, 10
    M2s.k fcmeq, 2, 2, v24.4s   // 1
    M2s.bv bic, 4, 4, 2
    M2s.mk 6, v23
    M2s.k fmla, 6, 8, v31.s[0]   // 0.0419745483
    M2s.mk 14, v22
    M2s.v fmla, 14, 8, 6
    M2s.mk 6, v21
    M2s.v fmla, 6, 8, 14
    M2s.mk 14, v20
    M2s.v fmla, 14, 8, 6
    M2s.v fmul, 6, 8, 4
    M2s.v fmul, 6, 14, 6
    M2s.m 8, 12
    M2s.k fmls, 8, 12, v30.s[0]   // 0.5
    M2s.bv bic, 2, 8, 2
    M2s.r fsub, 8, v27.4s, 4   // 0.785398185
    M2s.r fsub, 12, v27.4s, 8   // 0.785398185
    M2s.v fsub, 12, 12, 4
    M2s.r fadd, 12, v26.4s, 12   // -2.18556941e-08
    M2s.v fsub, 2, 12, 2
    M2s.v fsub, 12, 8, 6
    M2s.v fsub, 8, 8, 12
    M2s.v fsub, 8, 8, 6
    M2s.v fadd, 2, 2, 8
    M2s.v fadd, 2, 12, 2
    M2s.v fadd, 4, 4, 6
    M2s.k fmul, 2, 2, v31.s[1]   // 2
    M2s.bv bsl, 10, 4, 2
    M2s.bk and, 0, 0, v25.16b   // -0
    M2s.bv eor, 0, 10, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave

    .globl _pk_m_acos_f4
    .p2align 4
_pk_m_acos_f4:
    M_enter M_k_acos_f4
    ldp q31, q30, [x3, #0]
    ldp q22, q29, [x3, #16]
    ldp q21, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q20, [x3, #128]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.v fmul, 2, 0, 0
    M2s.u fabs, 4, 0
    M2s.r fcmgt, 6, v22.4s, 4   // 0.5
    M2s.mk 8, v22
    M2s.k fmls, 8, 4, v22.s[0]   // 0.5
    M2s.bv bit, 8, 2, 6
    M2s.v fadd, 2, 8, 8
    M2s.u fsqrt, 10, 8
    M2s.r fdiv, 12, v21.4s, 10   // 1
    M2s.v fmul, 14, 2, 12
    M2s.k fmul, 16, 14, v22.s[0]   // 0.5
    M2s.u fneg, 14, 14
    M2s.m 18, 14
    M2s.v fmla, 18, 2, 12
    M2s.bv bit, 16, 4, 6
    M2s.k fcmeq, 2, 4, v21.4s   // 1
    M2s.bv bic, 4, 16, 2
    M2s.m 16, 8
    M2s.v fmls, 16, 10, 10
    M2s.v fmls, 18, 12, 16
    M2s.mk 16, v21
    M2s.v fmls, 16, 10, 12
    M2s.v fmls, 18, 14, 16
    M2s.m 10, 18
    M2s.k fmls, 10, 18, v22.s[0]   // 0.5
    M2s.bv bic, 2, 10, 2
    M2s.mk 10, v20
    M2s.k fmla, 10, 8, v31.s[1]   // 0.0419745483
    M2s.c 12, 160   // 0.0454742387
    M2s.v fmla, 12, 8, 10
    M2s.c 10, 176   // 0.0749502927
    M2s.v fmla, 10, 8, 12
    M2s.c 12, 192   // 0.16666773
    M2s.v fmla, 12, 8, 10
    M2s.v fmul, 8, 8, 4
    M2s.v fmul, 8, 12, 8
    M2s.bk and, 10, 0, v25.16b   // -0
    M2s.bv eor, 10, 8, 10
    M2s.v fadd, 12, 4, 8
    M2s.v fsub, 4, 4, 12
    M2s.v fadd, 4, 8, 4
    M2s.v fadd, 2, 2, 4
    M2s.k fmul, 4, 12, v31.s[0]   // 2
    M2s.k fmul, 2, 2, v31.s[0]   // 2
    M2s.v fadd, 8, 0, 10
    M2s.r fsub, 12, v27.4s, 8   // 1.57079637
    M2s.bv bit, 4, 12, 6
    M2s.r fsub, 12, v27.4s, 12   // 1.57079637
    M2s.v fsub, 12, 12, 8
    M2s.v fsub, 8, 0, 8
    M2s.v fadd, 8, 10, 8
    M2s.r fadd, 10, v24.4s, 12   // -4.37113883e-08
    M2s.v fsub, 8, 10, 8
    M2s.bv bit, 2, 8, 6
    M2s.i fcmlt, 0, 0, 0.0
    M2s.bv bic, 0, 0, 6
    M2s.r fsub, 6, v26.4s, 4   // 3.14159274
    M2s.r fsub, 8, v26.4s, 6   // 3.14159274
    M2s.v fsub, 8, 8, 4
    M2s.bv bit, 4, 6, 0
    M2s.r fadd, 6, v23.4s, 8   // -8.74227766e-08
    M2s.v fsub, 6, 6, 2
    M2s.bv bsl, 0, 6, 2
    M2s.v fadd, 0, 4, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave

// atan: of x or of -1/x, whichever is the smaller, as two floats.
    .globl _pk_m_atan_f4
    .p2align 4
_pk_m_atan_f4:
    M_enter M_k_atan_f4
    ldp q31, q30, [x3, #0]
    ldp q23, q29, [x3, #16]
    ldp q28, q27, [x3, #48]
    ldp q26, q25, [x3, #80]
    ldp q24, q22, [x3, #112]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.u fabs, 2, 0
    M2s.k fcmgt, 4, 2, v23.4s   // 1
    M2s.mk 6, v23
    M2s.bv bit, 6, 2, 4
    M2s.m 8, 2
    M2s.br bit, 8, v25.16b, 4   // -1
    M2s.r fdiv, 10, v23.4s, 6   // 1
    M2s.mk 12, v23
    M2s.v fmls, 12, 6, 10
    M2s.v fmul, 6, 8, 10
    M2s.mk 14, v29
    M2s.br bit, 14, v27.16b, 4   // -0
    M2s.u fneg, 16, 6
    M2s.v fmla, 16, 8, 10
    M2s.v fmla, 16, 14, 10
    M2s.mk 8, v29
    M2s.br bit, 8, v29.16b, 4   // 0
    M2s.v fmls, 12, 8, 10
    M2s.v fmla, 16, 6, 12
    M2s.v fmul, 8, 6, 6
    M2s.v fadd, 10, 6, 6
    M2s.u fneg, 12, 8
    M2s.v fmla, 12, 6, 6
    M2s.v fmla, 12, 16, 10
    M2s.v fadd, 10, 8, 12
    M2s.mk 14, v22
    M2s.k fmla, 14, 10, v31.s[0]   // -0.00176397909
    M2s.c 18, 144   // -0.0309564602
    M2s.v fmla, 18, 10, 14
    M2s.c 14, 160   // 0.0577365085
    M2s.v fmla, 14, 10, 18
    M2s.c 18, 176   // -0.0838950723
    M2s.v fmla, 18, 10, 14
    M2s.c 14, 192   // 0.109463558
    M2s.v fmla, 14, 10, 18
    M2s.c 18, 208   // -0.142626822
    M2s.v fmla, 18, 10, 14
    M2s.c 14, 224   // 0.199983194
    M2s.v fmla, 14, 10, 18
    M2s.v fmul, 14, 10, 14
    M2s.bk and, 4, 4, v23.16b   // 1
    M2s.r fadd, 18, v26.4s, 14   // -0.333332866
    M2s.v fsub, 8, 8, 10
    M2s.v fadd, 8, 12, 8
    M2s.v fmul, 12, 10, 18
    M2s.u fneg, 20, 12
    M2s.v fmla, 20, 10, 18
    M2s.v fmla, 20, 8, 18
    M2s.r fadd, 8, v23.4s, 12   // 1
    M2s.r fsub, 18, v26.4s, 18   // -0.333332866
    M2s.v fadd, 14, 14, 18
    M2s.v fmla, 20, 10, 14
    M2s.k fmul, 10, 4, v28.s[0]   // 1.57079637
    M2s.r fsub, 14, v23.4s, 8   // 1
    M2s.v fadd, 12, 12, 14
    M2s.v fadd, 12, 20, 12
    M2s.v fmul, 14, 6, 8
    M2s.v fadd, 18, 14, 10
    M2s.u fneg, 20, 10
    M2s.v fsub, 10, 10, 18
    M2s.v fadd, 10, 14, 10
    M2s.u fneg, 14, 14
    M2s.k fmla, 20, 4, v28.s[0]   // 1.57079637
    M2s.k fmla, 20, 4, v31.s[1]   // -4.37113883e-08
    M2s.v fmla, 14, 6, 8
    M2s.v fmla, 14, 16, 8
    M2s.v fmla, 14, 6, 12
    M2s.v fadd, 4, 20, 10
    M2s.v fadd, 4, 14, 4
    M2s.v fadd, 4, 18, 4
    M2s.bk and, 0, 0, v27.16b   // -0
    M2s.k fcmeq, 2, 2, v24.4s   // inf
    M2s.br bit, 4, v28.16b, 2   // 1.57079637
    M2s.bv eor, 0, 4, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave

// atanh: half the log of (1 + x) / (1 - x).
    .globl _pk_m_atanh_f4
    .p2align 4
_pk_m_atanh_f4:
    M_enter M_k_atanh_f4
    ldp q31, q30, [x3, #0]
    ldr q29, [x3, #32]
    ldp q23, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q22, q21, [x3, #128]
    ldr q20, [x3, #160]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2s.r facge, 2, v28.4s, 0   // |x| <= 0.99999994, all of them?
    and v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2s.u fabs, 2, 0
    M2s.u fneg, 4, 2
    M2s.r fadd, 6, v23.4s, 4   // 1
    M2s.k fadd, 8, 2, v23.4s   // 1
    M2s.r fdiv, 10, v23.4s, 6   // 1
    M2s.bk and, 0, 0, v24.16b   // -0
    M2s.v fmul, 12, 8, 10
    M2s.k sub, 14, 12, v26.4s   // 0.75
    M2s.bk and, 14, 14, v25.16b   // -inf
    M2s.k fsub, 16, 6, v23.4s   // 1
    M2s.v fsub, 4, 4, 16
    M2s.mk 16, v23
    M2s.v fmls, 16, 6, 10
    M2s.v fmls, 16, 4, 10
    M2s.r sub, 4, v23.4s, 14   // 1
    M2s.m 6, 12
    M2s.v fmls, 6, 8, 10
    M2s.k fsub, 8, 8, v23.4s   // 1
    M2s.v fsub, 2, 2, 8
    M2s.v fmls, 6, 2, 10
    M2s.v fmls, 6, 12, 16
    M2s.v fmul, 2, 12, 4
    M2s.v fmul, 4, 6, 4
    M2s.i scvtf, 6, 14, 23
    M2s.k fadd, 8, 2, v27.4s   // -1
    M2s.r fadd, 10, v23.4s, 2   // 1
    M2s.r fdiv, 12, v23.4s, 10   // 1
    M2s.k fsub, 14, 10, v23.4s   // 1
    M2s.v fsub, 2, 2, 14
    M2s.k fmla, 2, 4, v27.s[0]   // -1
    M2s.mk 14, v23
    M2s.v fmls, 14, 10, 12
    M2s.v fmls, 14, 2, 12
    M2s.v fmul, 2, 8, 12
    M2s.m 10, 2
    M2s.v fmls, 10, 8, 12
    M2s.v fmla, 10, 12, 4
    M2s.v fmls, 10, 2, 14
    M2s.v fmul, 4, 2, 2
    M2s.v fmul, 8, 2, 4
    M2s.v fadd, 12, 2, 2
    M2s.m 14, 4
    M2s.v fmls, 14, 2, 2
    M2s.v fmla, 14, 10, 12
    M2s.m 16, 8
    M2s.v fmls, 16, 2, 4
    M2s.v fmla, 16, 2, 14
    M2s.mk 2, v22
    M2s.k fmla, 2, 4, v31.s[1]   // 0.239282846
    M2s.mk 14, v21
    M2s.v fmla, 14, 4, 2
    M2s.v fmla, 16, 10, 4
    M2s.mk 2, v20
    M2s.v fmla, 2, 4, 14
    M2s.k fmul, 4, 6, v31.s[0]   // 0.693147182
    M2s.m 14, 4
    M2s.k fmls, 14, 6, v31.s[0]   // 0.693147182
    M2s.k fmls, 14, 6, v31.s[2]   // -1.90465421e-09
    M2s.v fmul, 6, 2, 8
    M2s.m 18, 6
    M2s.v fmls, 18, 2, 8
    M2s.v fmla, 18, 2, 16
    M2s.v fadd, 2, 4, 12
    M2s.v fsub, 4, 4, 2
    M2s.v fadd, 4, 12, 4
    M2s.v fsub, 4, 4, 14
    M2s.k fmls, 4, 10, v31.s[3]   // 2
    M2s.v fadd, 8, 2, 6
    M2s.v fsub, 2, 2, 8
    M2s.v fadd, 2, 6, 2
    M2s.v fadd, 2, 4, 2
    M2s.v fsub, 2, 2, 18
    M2s.v fadd, 2, 8, 2
    M2s.k fmul, 2, 2, v30.s[0]   // 0.5
    M2s.bv eor, 0, 2, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f4, 8
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fabs v1.4s, v0.4s
    fneg v2.4s, v1.4s
    fadd v3.4s, v23.4s, v2.4s   // 1
    fadd v4.4s, v1.4s, v23.4s   // 1
    fdiv v5.4s, v23.4s, v3.4s   // 1
    fmul v6.4s, v4.4s, v5.4s
    ldr q18, [x3, #176]   // 1.33333337
    fmul v7.4s, v6.4s, v18.4s   // 1.33333337
    ldr q19, [x3, #192]   // 5.42101086e-20
    fcmgt v8.4s, v19.4s, v7.4s   // 5.42101086e-20
    ldr q18, [x3, #208]   // 1.84467441e+19
    fmul v9.4s, v7.4s, v18.4s   // 1.84467441e+19
    bit v7.16b, v9.16b, v8.16b
    ushr v7.4s, v7.4s, #23
    ldr q19, [x3, #224]   // 191
    ldr q18, [x3, #240]   // 127
    bsl v8.16b, v19.16b, v18.16b
    ldr q19, [x3, #256]   // 255
    and v7.16b, v7.16b, v19.16b   // 255
    sub v7.4s, v7.4s, v8.4s
    neg v8.4s, v7.4s
    add v8.4s, v18.4s, v8.4s   // 127
    shl v8.4s, v8.4s, #23
    fsub v9.4s, v3.4s, v23.4s   // 1
    fsub v2.4s, v2.4s, v9.4s
    fsub v9.4s, v3.4s, v9.4s
    fsub v9.4s, v23.4s, v9.4s   // 1
    fadd v2.4s, v9.4s, v2.4s
    mov v9.16b, v23.16b
    fmls v9.4s, v3.4s, v5.4s
    fmls v9.4s, v2.4s, v5.4s
    fsub v2.4s, v4.4s, v23.4s   // 1
    fmul v3.4s, v6.4s, v8.4s
    fsub v10.4s, v4.4s, v2.4s
    fsub v2.4s, v1.4s, v2.4s
    fsub v10.4s, v23.4s, v10.4s   // 1
    fadd v2.4s, v10.4s, v2.4s
    fneg v10.4s, v6.4s
    fmla v10.4s, v4.4s, v5.4s
    fmla v10.4s, v2.4s, v5.4s
    fmla v10.4s, v6.4s, v9.4s
    fmul v2.4s, v10.4s, v8.4s
    fadd v4.4s, v3.4s, v27.4s   // -1
    fadd v5.4s, v23.4s, v3.4s   // 1
    scvtf v6.4s, v7.4s
    fdiv v7.4s, v23.4s, v5.4s   // 1
    fsub v8.4s, v4.4s, v3.4s
    fsub v9.4s, v5.4s, v3.4s
    fsub v10.4s, v5.4s, v9.4s
    fsub v10.4s, v3.4s, v10.4s
    fsub v9.4s, v23.4s, v9.4s   // 1
    fadd v9.4s, v10.4s, v9.4s
    fadd v9.4s, v2.4s, v9.4s
    mov v10.16b, v23.16b
    fmls v10.4s, v5.4s, v7.4s
    fmls v10.4s, v9.4s, v7.4s
    fsub v5.4s, v4.4s, v8.4s
    fsub v3.4s, v3.4s, v5.4s
    fsub v5.4s, v27.4s, v8.4s   // -1
    fadd v3.4s, v3.4s, v5.4s
    fadd v2.4s, v2.4s, v3.4s
    fmul v3.4s, v4.4s, v7.4s
    fmul v5.4s, v3.4s, v3.4s
    mov v8.16b, v22.16b
    fmla v8.4s, v5.4s, v31.s[1]   // 0.239282846
    mov v9.16b, v21.16b
    fmla v9.4s, v5.4s, v8.4s
    mov v8.16b, v20.16b
    fmla v8.4s, v5.4s, v9.4s
    fneg v9.4s, v3.4s
    fmla v9.4s, v4.4s, v7.4s
    fmla v9.4s, v2.4s, v7.4s
    fmla v9.4s, v3.4s, v10.4s
    fmul v2.4s, v3.4s, v31.s[3]   // 2
    fmul v4.4s, v6.4s, v31.s[0]   // 0.693147182
    fneg v7.4s, v4.4s
    fmla v7.4s, v6.4s, v31.s[0]   // 0.693147182
    fmla v7.4s, v6.4s, v31.s[2]   // -1.90465421e-09
    fadd v6.4s, v4.4s, v2.4s
    fsub v4.4s, v4.4s, v6.4s
    fadd v2.4s, v2.4s, v4.4s
    fadd v2.4s, v7.4s, v2.4s
    fneg v4.4s, v5.4s
    fmla v4.4s, v3.4s, v3.4s
    fmul v7.4s, v3.4s, v5.4s
    fadd v10.4s, v3.4s, v3.4s
    fmla v4.4s, v9.4s, v10.4s
    fneg v10.4s, v7.4s
    fmla v10.4s, v3.4s, v5.4s
    fmla v10.4s, v3.4s, v4.4s
    fmla v10.4s, v9.4s, v5.4s
    fmul v3.4s, v9.4s, v31.s[3]   // 2
    fadd v2.4s, v3.4s, v2.4s
    fmul v3.4s, v8.4s, v7.4s
    fadd v4.4s, v6.4s, v3.4s
    fsub v5.4s, v6.4s, v4.4s
    fadd v5.4s, v3.4s, v5.4s
    fadd v2.4s, v2.4s, v5.4s
    fneg v3.4s, v3.4s
    fmla v3.4s, v8.4s, v7.4s
    fmla v3.4s, v8.4s, v10.4s
    fadd v2.4s, v3.4s, v2.4s
    fadd v2.4s, v4.4s, v2.4s
    fmul v2.4s, v2.4s, v30.s[0]   // 0.5
    fcmeq v3.4s, v1.4s, v23.4s   // 1
    ldr q18, [x3, #272]   // inf
    bsl v3.16b, v18.16b, v2.16b
    fcmgt v2.4s, v1.4s, v23.4s   // 1
    orr v2.16b, v2.16b, v3.16b
    fcmeq v1.4s, v1.4s, v18.4s   // inf
    fcmeq v3.4s, v2.4s, v2.4s
    ldr q19, [x3, #288]   // nan
    eor v3.16b, v3.16b, v19.16b   // nan
    orr v1.16b, v1.16b, v3.16b
    orr v1.16b, v2.16b, v1.16b
    and v2.16b, v0.16b, v24.16b   // -0
    eor v1.16b, v1.16b, v2.16b
    fcmeq v0.4s, v0.4s, v0.4s
    eor v0.16b, v0.16b, v19.16b   // nan
    orr v0.16b, v0.16b, v1.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// erfc: one of four polynomials in x or 1/x, by how large x is, and exp of it.
    .globl _pk_m_erfc_f4
    .p2align 4
_pk_m_erfc_f4:
    M_enter M_k_erfc_f4
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    ldp q21, q20, [x3, #160]
    ldp q19, q18, [x3, #192]
    ldr q17, [x3, #224]
    subs x2, x2, #4
    b.lo 7f
1:  ldr q0, [x1], #16
    fabs v1.4s, v0.4s
    fcmgt v2.4s, v24.4s, v1.4s   // 4.30000019
    mov v3.16b, v2.16b
    bsl v3.16b, v18.16b, v17.16b
    fdiv v4.4s, v30.4s, v1.4s   // 1
    mov v5.16b, v2.16b
    bsl v5.16b, v22.16b, v21.16b
    fcmgt v6.4s, v25.4s, v1.4s   // 2.20000005
    ldr q15, [x3, #240]   // 5.7498215e-05
    bit v3.16b, v15.16b, v6.16b   // 5.7498215e-05
    bit v5.16b, v20.16b, v6.16b   // -6.23697724e-06
    mov v7.16b, v2.16b
    ldr q16, [x3, #256]   // -1.81680322
    ldr q15, [x3, #272]   // -0.366725951
    bsl v7.16b, v16.16b, v15.16b
    ldr q16, [x3, #288]   // 6.00285148e-06
    bit v7.16b, v16.16b, v6.16b   // 6.00285148e-06
    fmul v8.4s, v4.4s, v30.s[0]   // 1
    fcmgt v9.4s, v30.4s, v1.4s   // 1
    bit v5.16b, v19.16b, v9.16b   // -8.63804162e-05
    ldr q15, [x3, #304]   // 0.000600016618
    bit v3.16b, v15.16b, v9.16b   // 0.000600016618
    ldr q16, [x3, #320]   // -0.0016657036
    bit v7.16b, v16.16b, v9.16b   // -0.0016657036
    mov v10.16b, v6.16b
    bsl v10.16b, v1.16b, v8.16b
    fmla v3.4s, v10.4s, v5.4s
    fmla v7.4s, v10.4s, v3.4s
    mov v3.16b, v2.16b
    ldr q15, [x3, #336]   // 1.24915087
    ldr q16, [x3, #352]   // 0.715566337
    bsl v3.16b, v15.16b, v16.16b
    ldr q15, [x3, #368]   // -0.00285103638
    bit v3.16b, v15.16b, v6.16b   // -0.00285103638
    ldr q16, [x3, #384]   // 0.000179515628
    bit v3.16b, v16.16b, v9.16b   // 0.000179515628
    fmla v3.4s, v10.4s, v7.4s
    mov v5.16b, v2.16b
    ldr q15, [x3, #400]   // -0.132885799
    ldr q16, [x3, #416]   // -0.0126294727
    bsl v5.16b, v15.16b, v16.16b
    ldr q15, [x3, #432]   // 0.0226051807
    bit v5.16b, v15.16b, v6.16b   // 0.0226051807
    ldr q16, [x3, #448]   // 0.0191410612
    bit v5.16b, v16.16b, v9.16b   // 0.0191410612
    fmla v5.4s, v10.4s, v3.4s
    mov v3.16b, v2.16b
    ldr q15, [x3, #464]   // -0.48236531
    ldr q16, [x3, #480]   // -0.498961538
    bsl v3.16b, v15.16b, v16.16b
    ldr q15, [x3, #496]   // -0.105247587
    bit v3.16b, v15.16b, v6.16b   // -0.105247587
    ldr q16, [x3, #512]   // -0.102775358
    bit v3.16b, v16.16b, v9.16b   // -0.102775358
    fneg v7.4s, v8.4s
    fmla v7.4s, v4.4s, v30.s[0]   // 1
    fmla v7.4s, v4.4s, v29.s[0]   // 0
    fmul v11.4s, v10.4s, v5.4s
    mov v12.16b, v30.16b
    fmls v12.4s, v1.4s, v4.4s
    fmls v12.4s, v4.4s, v29.s[0]   // 0
    fmla v7.4s, v8.4s, v12.4s
    bic v4.16b, v7.16b, v6.16b
    mov v7.16b, v2.16b
    ldr q15, [x3, #528]   // -1.40937151e-10
    ldr q16, [x3, #544]   // -8.17813728e-09
    bsl v7.16b, v15.16b, v16.16b
    fadd v8.4s, v11.4s, v3.4s
    ldr q15, [x3, #560]   // 3.5062222e-09
    bit v7.16b, v15.16b, v6.16b   // 3.5062222e-09
    ldr q16, [x3, #576]   // -1.68029879e-09
    bit v7.16b, v16.16b, v9.16b   // -1.68029879e-09
    fneg v12.4s, v11.4s
    fmla v12.4s, v10.4s, v5.4s
    fmla v12.4s, v4.4s, v5.4s
    fadd v5.4s, v12.4s, v7.4s
    fsub v7.4s, v8.4s, v11.4s
    fsub v3.4s, v3.4s, v7.4s
    fsub v7.4s, v8.4s, v7.4s
    fsub v7.4s, v11.4s, v7.4s
    fadd v3.4s, v7.4s, v3.4s
    fadd v3.4s, v3.4s, v5.4s
    mov v5.16b, v2.16b
    ldr q15, [x3, #592]   // -0.00134450209
    ldr q16, [x3, #608]   // -4.71199528e-05
    bsl v5.16b, v15.16b, v16.16b
    ldr q15, [x3, #624]   // -0.635609448
    bit v5.16b, v15.16b, v6.16b   // -0.635609448
    ldr q16, [x3, #640]   // -0.636619508
    bit v5.16b, v16.16b, v9.16b   // -0.636619508
    fmul v7.4s, v10.4s, v8.4s
    fadd v11.4s, v7.4s, v5.4s
    fneg v12.4s, v7.4s
    fmla v12.4s, v10.4s, v8.4s
    fmla v12.4s, v10.4s, v3.4s
    fmla v12.4s, v4.4s, v8.4s
    mov v3.16b, v2.16b
    ldr q15, [x3, #656]   // -0.572319806
    ldr q16, [x3, #672]   // -0.572364032
    bsl v3.16b, v15.16b, v16.16b
    ldr q15, [x3, #688]   // -1.12855983
    bit v3.16b, v15.16b, v6.16b   // -1.12855983
    ldr q16, [x3, #704]   // -1.12837923
    bit v3.16b, v16.16b, v9.16b   // -1.12837923
    fsub v8.4s, v11.4s, v7.4s
    fsub v5.4s, v5.4s, v8.4s
    fsub v8.4s, v11.4s, v8.4s
    fsub v7.4s, v7.4s, v8.4s
    fadd v5.4s, v7.4s, v5.4s
    mov v7.16b, v2.16b
    ldr q15, [x3, #720]   // 5.63684689e-11
    ldr q16, [x3, #736]   // -1.54579214e-12
    bsl v7.16b, v15.16b, v16.16b
    ldr q15, [x3, #752]   // -1.56185038e-08
    bit v7.16b, v15.16b, v6.16b   // -1.56185038e-08
    ldr q16, [x3, #768]   // 2.50579664e-08
    bit v7.16b, v16.16b, v9.16b   // 2.50579664e-08
    fadd v7.4s, v12.4s, v7.4s
    fadd v5.4s, v5.4s, v7.4s
    ldr q15, [x3, #784]   // 2.44716283e-08
    ldr q16, [x3, #800]   // 1.94055816e-09
    bsl v2.16b, v15.16b, v16.16b
    fmul v7.4s, v10.4s, v11.4s
    ldr q15, [x3, #816]   // -4.59621212e-08
    bit v2.16b, v15.16b, v6.16b   // -4.59621212e-08
    ldr q16, [x3, #832]   // 4.78255231e-08
    bsl v9.16b, v16.16b, v2.16b
    fadd v2.4s, v7.4s, v3.4s
    fneg v8.4s, v7.4s
    fmla v8.4s, v10.4s, v11.4s
    fmla v8.4s, v10.4s, v5.4s
    fmla v8.4s, v4.4s, v11.4s
    fadd v5.4s, v8.4s, v9.4s
    fneg v8.4s, v1.4s
    bit v8.16b, v2.16b, v6.16b
    fsub v9.4s, v2.4s, v7.4s
    fsub v3.4s, v3.4s, v9.4s
    fsub v9.4s, v2.4s, v9.4s
    fsub v7.4s, v7.4s, v9.4s
    fadd v3.4s, v7.4s, v3.4s
    fadd v3.4s, v3.4s, v5.4s
    fmul v5.4s, v1.4s, v8.4s
    fadd v7.4s, v2.4s, v5.4s
    fsub v9.4s, v7.4s, v5.4s
    fsub v2.4s, v2.4s, v9.4s
    fneg v11.4s, v5.4s
    fmla v11.4s, v1.4s, v8.4s
    fsub v8.4s, v7.4s, v9.4s
    fsub v8.4s, v5.4s, v8.4s
    fadd v2.4s, v8.4s, v2.4s
    bit v7.16b, v5.16b, v6.16b
    and v5.16b, v6.16b, v3.16b
    fmla v11.4s, v1.4s, v5.4s
    fadd v3.4s, v3.4s, v11.4s
    fadd v2.4s, v2.4s, v3.4s
    bit v2.16b, v11.16b, v6.16b
    fadd v3.4s, v7.4s, v2.4s
    fmul v3.4s, v3.4s, v31.s[0]   // 1.44269502
    fcvtns v3.4s, v3.4s
    scvtf v5.4s, v3.4s
    fmul v8.4s, v5.4s, v31.s[2]   // -1.42860677e-06
    fmul v5.4s, v5.4s, v31.s[1]   // -0.693145752
    fadd v9.4s, v7.4s, v5.4s
    fadd v11.4s, v9.4s, v8.4s
    ldr q12, [x3, #848]   // 0.00139425648
    fmla v12.4s, v11.4s, v31.s[3]   // 0.000198096022
    ldr q13, [x3, #864]   // 0.0083334567
    fmla v13.4s, v11.4s, v12.4s
    ldr q12, [x3, #880]   // 0.0416663736
    fmla v12.4s, v11.4s, v13.4s
    fsub v13.4s, v9.4s, v7.4s
    fmul v14.4s, v11.4s, v12.4s
    fsub v5.4s, v5.4s, v13.4s
    fsub v13.4s, v9.4s, v13.4s
    fsub v13.4s, v7.4s, v13.4s
    fadd v5.4s, v13.4s, v5.4s
    fadd v2.4s, v2.4s, v5.4s
    fsub v5.4s, v11.4s, v9.4s
    fsub v8.4s, v8.4s, v5.4s
    fsub v5.4s, v11.4s, v5.4s
    fsub v5.4s, v9.4s, v5.4s
    fadd v5.4s, v5.4s, v8.4s
    fadd v2.4s, v2.4s, v5.4s
    fadd v5.4s, v14.4s, v28.4s   // 0.166666657
    fmul v8.4s, v11.4s, v5.4s
    fsub v9.4s, v5.4s, v14.4s
    fneg v13.4s, v14.4s
    fmla v13.4s, v11.4s, v12.4s
    fmla v13.4s, v2.4s, v12.4s
    fsub v12.4s, v5.4s, v9.4s
    fsub v12.4s, v14.4s, v12.4s
    fsub v9.4s, v28.4s, v9.4s   // 0.166666657
    fadd v9.4s, v12.4s, v9.4s
    fadd v9.4s, v13.4s, v9.4s
    fadd v12.4s, v8.4s, v27.4s   // 0.5
    fneg v13.4s, v8.4s
    fmla v13.4s, v11.4s, v5.4s
    fmla v13.4s, v2.4s, v5.4s
    fmla v13.4s, v11.4s, v9.4s
    fsub v5.4s, v12.4s, v8.4s
    fmul v9.4s, v11.4s, v11.4s
    fsub v14.4s, v12.4s, v5.4s
    fsub v8.4s, v8.4s, v14.4s
    fsub v5.4s, v27.4s, v5.4s   // 0.5
    fadd v5.4s, v8.4s, v5.4s
    fadd v5.4s, v13.4s, v5.4s
    fneg v8.4s, v9.4s
    fmla v8.4s, v11.4s, v11.4s
    fmul v13.4s, v12.4s, v9.4s
    fadd v14.4s, v11.4s, v11.4s
    fmla v8.4s, v2.4s, v14.4s
    fneg v14.4s, v13.4s
    fmla v14.4s, v12.4s, v9.4s
    fmla v14.4s, v12.4s, v8.4s
    fmla v14.4s, v5.4s, v9.4s
    fadd v2.4s, v2.4s, v14.4s
    fadd v5.4s, v11.4s, v13.4s
    fsub v8.4s, v5.4s, v11.4s
    fsub v9.4s, v13.4s, v8.4s
    fsub v8.4s, v5.4s, v8.4s
    fsub v8.4s, v11.4s, v8.4s
    fadd v8.4s, v8.4s, v9.4s
    sshr v9.4s, v3.4s, #1
    sub v3.4s, v3.4s, v9.4s
    add v9.4s, v9.4s, v26.4s   // 127
    fadd v2.4s, v8.4s, v2.4s
    add v3.4s, v26.4s, v3.4s   // 127
    shl v3.4s, v3.4s, #23
    shl v8.4s, v9.4s, #23
    ldr q15, [x3, #896]   // -104
    fcmgt v7.4s, v15.4s, v7.4s   // -104
    fadd v9.4s, v30.4s, v5.4s   // 1
    fsub v11.4s, v30.4s, v9.4s   // 1
    fadd v5.4s, v5.4s, v11.4s
    fadd v2.4s, v2.4s, v5.4s
    fmul v5.4s, v9.4s, v8.4s
    fmul v2.4s, v2.4s, v8.4s
    fmul v5.4s, v5.4s, v3.4s
    bic v5.16b, v5.16b, v7.16b
    fmul v2.4s, v3.4s, v2.4s
    bic v2.16b, v2.16b, v7.16b
    fmul v3.4s, v10.4s, v5.4s
    fneg v7.4s, v3.4s
    fmla v7.4s, v10.4s, v5.4s
    fmla v7.4s, v10.4s, v2.4s
    fmla v7.4s, v4.4s, v5.4s
    bit v7.16b, v2.16b, v6.16b
    bsl v6.16b, v5.16b, v3.16b
    fadd v2.4s, v6.4s, v7.4s
    fcmgt v1.4s, v23.4s, v1.4s   // 10.1000004
    and v1.16b, v1.16b, v2.16b
    cmlt v2.4s, v0.4s, #0
    fcmeq v0.4s, v0.4s, v0.4s
    ldr q16, [x3, #912]   // nan
    eor v0.16b, v0.16b, v16.16b   // nan
    ldr q15, [x3, #928]   // 2
    fsub v3.4s, v15.4s, v1.4s   // 2
    bsl v2.16b, v3.16b, v1.16b
    ldr q16, [x3, #944]   // nan
    bsl v0.16b, v16.16b, v2.16b
    str q0, [x0], #16
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f4, 4
    M_leave

// The same for float64, two to a vector. Here every step is kept that cannot be shown to change nothing.
    .globl _pk_m_exp_f8
    .p2align 4
_pk_m_exp_f8:
    M_enter M_k_exp_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4d.r facge, 4, v27.2d, 0   // |x| <= 708, all of them?
    and v4.16b, v4.16b, v5.16b
    and v6.16b, v6.16b, v7.16b
    and v4.16b, v4.16b, v6.16b
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, 5f
    M4d.k fmul, 4, 0, v31.d[0]   // 1.4426950408889634
    M4d.r fadd, 4, v26.2d, 4   // 6755399441055744.0
    M4d.k fsub, 8, 4, v26.2d   // 6755399441055744.0
    M4d.k fmls, 0, 8, v31.d[1]   // 0.693147180559663
    M4d.k fmls, 0, 8, v30.d[0]   // 2.8235290563031577e-13
    M4d.c 8, 128   // 2.7557234020253882e-06
    M4d.k fmla, 8, 0, v28.d[0]   // 2.755762628169491e-07
    M4d.c 12, 144   // 0.008333333333314938
    M4d.k fmla, 12, 0, v29.d[0]   // 0.0013888888889144978
    M4d.c 16, 160   // 0.00019841269898558658
    M4d.k fmla, 16, 0, v29.d[1]   // 2.4801586874796863e-05
    M4d.v fmul, 20, 0, 0
    M4d.v fmla, 16, 20, 8
    M4d.mk 8, v24
    M4d.k fmla, 8, 0, v30.d[1]   // 0.041666666666666026
    M4d.v fmla, 8, 20, 12
    M4d.v fmul, 12, 20, 20
    M4d.v fmla, 8, 12, 16
    M4d.v fmul, 12, 12, 12
    M4d.c 16, 176   // 2.511210703042288e-08
    M4d.k fmla, 16, 0, v28.d[1]   // 2.0812763782371645e-09
    M4d.v fmla, 8, 12, 16
    M4d.c 12, 192   // 0.5
    M4d.v fmla, 12, 0, 8
    M4d.mk 8, v25
    M4d.v fmla, 8, 0, 12
    M4d.i shl, 4, 4, 52
    M4d.mk 12, v25
    M4d.v fmla, 12, 0, 8
    M4d.v add, 0, 12, 4
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f8, 8
    M_leave
5:  sub x10, x1, #64   // the long way, a vector at a time
    mov x12, #4
6:  ldr q0, [x10], #16
    fmul v1.2d, v0.2d, v31.d[0]   // 1.4426950408889634
    frintn v1.2d, v1.2d
    mov v2.16b, v0.16b
    fmls v2.2d, v1.2d, v31.d[1]   // 0.693147180559663
    fmls v2.2d, v1.2d, v30.d[0]   // 2.8235290563031577e-13
    fmul v3.2d, v2.2d, v2.2d
    mov v4.16b, v24.16b
    fmla v4.2d, v2.2d, v30.d[1]   // 0.041666666666666026
    ldr q5, [x3, #160]   // 0.00019841269898558658
    fmla v5.2d, v2.2d, v29.d[1]   // 2.4801586874796863e-05
    ldr q6, [x3, #144]   // 0.008333333333314938
    fmla v6.2d, v2.2d, v29.d[0]   // 0.0013888888889144978
    fmla v4.2d, v3.2d, v6.2d
    ldr q6, [x3, #128]   // 2.7557234020253882e-06
    fmla v6.2d, v2.2d, v28.d[0]   // 2.755762628169491e-07
    fmla v5.2d, v3.2d, v6.2d
    fmul v3.2d, v3.2d, v3.2d
    fmla v4.2d, v3.2d, v5.2d
    fmul v3.2d, v3.2d, v3.2d
    ldr q5, [x3, #176]   // 2.511210703042288e-08
    fmla v5.2d, v2.2d, v28.d[1]   // 2.0812763782371645e-09
    fmla v4.2d, v3.2d, v5.2d
    fcvtzs v1.2d, v1.2d
    ldr q3, [x3, #192]   // 0.5
    fmla v3.2d, v2.2d, v4.2d
    sshr v4.2d, v1.2d, #1
    sub v1.2d, v1.2d, v4.2d
    ldr q22, [x3, #208]   // 1023
    add v4.2d, v4.2d, v22.2d   // 1023
    mov v5.16b, v25.16b
    fmla v5.2d, v2.2d, v3.2d
    mov v3.16b, v25.16b
    fmla v3.2d, v2.2d, v5.2d
    add v1.2d, v22.2d, v1.2d   // 1023
    shl v2.2d, v4.2d, #52
    fmul v2.2d, v3.2d, v2.2d
    shl v1.2d, v1.2d, #52
    fmul v1.2d, v2.2d, v1.2d
    ldr q23, [x3, #224]   // 709.782712893384
    fcmgt v2.2d, v0.2d, v23.2d   // 709.782712893384
    ldr q22, [x3, #240]   // inf
    bsl v2.16b, v22.16b, v1.16b
    ldr q23, [x3, #256]   // -1000.0
    fcmgt v0.2d, v23.2d, v0.2d   // -1000.0
    bic v0.16b, v2.16b, v0.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_sigmoid_f8
    .p2align 4
_pk_m_sigmoid_f8:
    M_enter M_k_sigmoid_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldr q25, [x3, #96]
    ldr q24, [x3, #96]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4d.r facge, 4, v27.2d, 0   // |x| <= 708, all of them?
    and v4.16b, v4.16b, v5.16b
    and v6.16b, v6.16b, v7.16b
    and v4.16b, v4.16b, v6.16b
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, 5f
    M4d.k fmul, 4, 0, v31.d[0]   // 1.4426950408889634
    M4d.r fadd, 4, v26.2d, 4   // 6755399441055744.0
    M4d.k fsub, 8, 4, v26.2d   // 6755399441055744.0
    M4d.k fmls, 0, 8, v31.d[1]   // 0.693147180559663
    M4d.k fmls, 0, 8, v30.d[0]   // 2.8235290563031577e-13
    M4d.c 8, 112   // 0.1666666666666669
    M4d.k fmla, 8, 0, v30.d[1]   // -0.041666666666666026
    M4d.v fmul, 12, 0, 0
    M4d.c 16, 128   // 2.7557234020253882e-06
    M4d.k fmla, 16, 0, v28.d[0]   // -2.755762628169491e-07
    M4d.c 20, 144   // 0.008333333333314938
    M4d.k fmla, 20, 0, v29.d[0]   // -0.0013888888889144978
    M4d.v fmla, 8, 12, 20
    M4d.c 20, 160   // 0.00019841269898558658
    M4d.k fmla, 20, 0, v29.d[1]   // -2.4801586874796863e-05
    M4d.v fmla, 20, 12, 16
    M4d.v fmul, 12, 12, 12
    M4d.v fmla, 8, 12, 20
    M4d.v fmul, 12, 12, 12
    M4d.c 16, 176   // 2.511210703042288e-08
    M4d.k fmla, 16, 0, v28.d[1]   // -2.0812763782371645e-09
    M4d.v fmla, 8, 12, 16
    M4d.c 12, 192   // 0.5
    M4d.v fmls, 12, 0, 8
    M4d.mk 8, v24
    M4d.v fmls, 8, 0, 12
    M4d.mk 12, v24
    M4d.v fmls, 12, 0, 8
    M4d.i shl, 0, 4, 52
    M4d.v sub, 0, 12, 0
    M4d.r fadd, 0, v24.2d, 0   // 1.0
    M4d.r fdiv, 0, v24.2d, 0   // 1.0
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f8, 8
    M_leave
5:  sub x10, x1, #64   // the long way, a vector at a time
    mov x12, #4
6:  ldr q0, [x10], #16
    fneg v0.2d, v0.2d
    fmul v1.2d, v0.2d, v31.d[0]   // 1.4426950408889634
    frintn v1.2d, v1.2d
    mov v2.16b, v0.16b
    fmls v2.2d, v1.2d, v31.d[1]   // 0.693147180559663
    fmls v2.2d, v1.2d, v30.d[0]   // 2.8235290563031577e-13
    ldr q22, [x3, #208]   // 0.0013888888889144978
    ldr q3, [x3, #144]   // 0.008333333333314938
    fmla v3.2d, v2.2d, v22.2d   // 0.0013888888889144978
    fmul v4.2d, v2.2d, v2.2d
    ldr q23, [x3, #224]   // 2.4801586874796863e-05
    ldr q5, [x3, #160]   // 0.00019841269898558658
    fmla v5.2d, v2.2d, v23.2d   // 2.4801586874796863e-05
    ldr q22, [x3, #240]   // 2.755762628169491e-07
    ldr q6, [x3, #128]   // 2.7557234020253882e-06
    fmla v6.2d, v2.2d, v22.2d   // 2.755762628169491e-07
    fmla v5.2d, v4.2d, v6.2d
    ldr q23, [x3, #256]   // 0.041666666666666026
    ldr q6, [x3, #112]   // 0.1666666666666669
    fmla v6.2d, v2.2d, v23.2d   // 0.041666666666666026
    fmla v6.2d, v4.2d, v3.2d
    fmul v3.2d, v4.2d, v4.2d
    fmla v6.2d, v3.2d, v5.2d
    fmul v3.2d, v3.2d, v3.2d
    ldr q22, [x3, #272]   // 2.0812763782371645e-09
    ldr q4, [x3, #176]   // 2.511210703042288e-08
    fmla v4.2d, v2.2d, v22.2d   // 2.0812763782371645e-09
    fmla v6.2d, v3.2d, v4.2d
    fcvtzs v1.2d, v1.2d
    ldr q3, [x3, #192]   // 0.5
    fmla v3.2d, v2.2d, v6.2d
    sshr v4.2d, v1.2d, #1
    mov v5.16b, v24.16b
    fmla v5.2d, v2.2d, v3.2d
    sub v1.2d, v1.2d, v4.2d
    ldr q23, [x3, #288]   // 1023
    add v3.2d, v4.2d, v23.2d   // 1023
    mov v4.16b, v24.16b
    fmla v4.2d, v2.2d, v5.2d
    add v1.2d, v23.2d, v1.2d   // 1023
    shl v2.2d, v3.2d, #52
    fmul v2.2d, v4.2d, v2.2d
    shl v1.2d, v1.2d, #52
    fmul v1.2d, v2.2d, v1.2d
    ldr q22, [x3, #304]   // 709.782712893384
    fcmgt v2.2d, v0.2d, v22.2d   // 709.782712893384
    ldr q23, [x3, #320]   // inf
    bsl v2.16b, v23.16b, v1.16b
    ldr q22, [x3, #336]   // -1000.0
    fcmgt v0.2d, v22.2d, v0.2d   // -1000.0
    bic v0.16b, v2.16b, v0.16b
    fadd v0.2d, v24.2d, v0.2d   // 1.0
    fdiv v0.2d, v24.2d, v0.2d   // 1.0
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_log_f8
    .p2align 4
_pk_m_log_f8:
    M_enter M_k_log_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q23, q25, [x3, #80]
    ldp q24, q22, [x3, #112]
    ldp q21, q20, [x3, #144]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.k sub, 2, 0, v27.2d   // an ordinary number over 0, all of them?
    umax v2.4s, v2.4s, v3.4s
    ushr v2.2d, v2.2d, #32   // the upper half tells
    umaxv s2, v2.4s
    fmov w9, s2
    movz w10, #0x7fe0, lsl #16
    cmp w9, w10
    b.hs 5f
    M2d.k sub, 2, 0, v25.2d   // 0.75
    M2d.bk and, 2, 2, v24.16b   // -inf
    M2d.v sub, 0, 0, 2
    M2d.i scvtf, 2, 2, 52
    M2d.k fsub, 4, 0, v23.2d   // 1.0
    M2d.k fadd, 6, 0, v23.2d   // 1.0
    M2d.r fdiv, 8, v23.2d, 6   // 1.0
    M2d.k fsub, 10, 6, v23.2d   // 1.0
    M2d.v fsub, 0, 0, 10
    M2d.v fmul, 10, 4, 8
    M2d.v fmul, 12, 10, 10
    M2d.m 14, 10
    M2d.v fmls, 14, 4, 8
    M2d.mk 4, v23
    M2d.v fmls, 4, 6, 8
    M2d.v fmls, 4, 0, 8
    M2d.v fmls, 14, 10, 4
    M2d.mk 0, v21
    M2d.k fmla, 0, 12, v30.d[1]   // 0.222221451983938
    M2d.mk 4, v22
    M2d.k fmla, 4, 12, v30.d[0]   // 0.3999999999635252
    M2d.v fmul, 6, 12, 12
    M2d.v fmla, 4, 6, 0
    M2d.mk 0, v20
    M2d.k fmla, 0, 12, v29.d[0]   // 0.15256290510034287
    M2d.k fmla, 0, 6, v29.d[1]   // 0.15320769885027014
    M2d.v fmul, 6, 6, 6
    M2d.v fmla, 4, 6, 0
    M2d.v fmul, 0, 10, 12
    M2d.v fmul, 0, 4, 0
    M2d.v fadd, 4, 10, 10
    M2d.k fmul, 6, 2, v31.d[0]   // 0.6931471805599453
    M2d.v fadd, 8, 6, 4
    M2d.m 10, 6
    M2d.k fmls, 10, 2, v31.d[0]   // 0.6931471805599453
    M2d.k fmls, 10, 2, v31.d[1]   // 2.3190468138462996e-17
    M2d.v fsub, 2, 6, 8
    M2d.v fadd, 2, 4, 2
    M2d.v fsub, 2, 2, 10
    M2d.k fmls, 2, 14, v28.d[0]   // 2.0
    M2d.v fadd, 4, 8, 0
    M2d.v fsub, 6, 8, 4
    M2d.v fadd, 0, 0, 6
    M2d.v fadd, 0, 2, 0
    M2d.v fadd, 0, 4, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fcmgt v1.2d, v27.2d, v0.2d   // 2.2250738585072014e-308
    ldr q18, [x3, #176]   // 1.8446744073709552e+19
    fmul v2.2d, v0.2d, v18.2d   // 1.8446744073709552e+19
    bif v2.16b, v0.16b, v1.16b
    ldr q19, [x3, #192]   // 1.3333333333333333
    fmul v3.2d, v2.2d, v19.2d   // 1.3333333333333333
    ushr v3.2d, v3.2d, #52
    ldr q18, [x3, #208]   // 2047
    and v3.16b, v3.16b, v18.16b   // 2047
    ldr q19, [x3, #224]   // 1023
    sub v3.2d, v3.2d, v19.2d   // 1023
    shl v4.2d, v3.2d, #52
    sub v2.2d, v2.2d, v4.2d
    fadd v4.2d, v2.2d, v23.2d   // 1.0
    fsub v5.2d, v2.2d, v23.2d   // 1.0
    ldr q18, [x3, #240]   // 64
    sub v6.2d, v3.2d, v18.2d   // 64
    bsl v1.16b, v6.16b, v3.16b
    scvtf v1.2d, v1.2d
    fsub v3.2d, v4.2d, v23.2d   // 1.0
    fsub v2.2d, v2.2d, v3.2d
    fdiv v3.2d, v23.2d, v4.2d   // 1.0
    mov v6.16b, v23.16b
    fmls v6.2d, v4.2d, v3.2d
    fmls v6.2d, v2.2d, v3.2d
    fmul v2.2d, v5.2d, v3.2d
    mov v4.16b, v2.16b
    fmls v4.2d, v5.2d, v3.2d
    fmls v4.2d, v2.2d, v6.2d
    fmul v3.2d, v2.2d, v2.2d
    mov v5.16b, v21.16b
    fmla v5.2d, v3.2d, v30.d[1]   // 0.222221451983938
    mov v6.16b, v22.16b
    fmla v6.2d, v3.2d, v30.d[0]   // 0.3999999999635252
    fmul v7.2d, v3.2d, v3.2d
    fmla v6.2d, v7.2d, v5.2d
    mov v5.16b, v20.16b
    fmla v5.2d, v3.2d, v29.d[0]   // 0.15256290510034287
    fmul v3.2d, v2.2d, v3.2d
    fadd v2.2d, v2.2d, v2.2d
    fmla v5.2d, v7.2d, v29.d[1]   // 0.15320769885027014
    fmul v7.2d, v7.2d, v7.2d
    fmla v6.2d, v7.2d, v5.2d
    fmul v3.2d, v6.2d, v3.2d
    fmul v5.2d, v1.2d, v31.d[0]   // 0.6931471805599453
    fadd v6.2d, v5.2d, v2.2d
    mov v7.16b, v5.16b
    fmls v7.2d, v1.2d, v31.d[0]   // 0.6931471805599453
    fmls v7.2d, v1.2d, v31.d[1]   // 2.3190468138462996e-17
    fsub v1.2d, v5.2d, v6.2d
    fadd v1.2d, v2.2d, v1.2d
    fsub v1.2d, v1.2d, v7.2d
    fmls v1.2d, v4.2d, v28.d[0]   // 2.0
    fadd v2.2d, v6.2d, v3.2d
    fsub v4.2d, v6.2d, v2.2d
    fadd v3.2d, v3.2d, v4.2d
    fadd v1.2d, v1.2d, v3.2d
    fadd v1.2d, v2.2d, v1.2d
    fcmeq v2.2d, v0.2d, v0.2d
    ldr q19, [x3, #256]   // nan
    eor v2.16b, v2.16b, v19.16b   // nan
    ldr q18, [x3, #272]   // inf
    fcmeq v3.2d, v0.2d, v18.2d   // inf
    bsl v3.16b, v18.16b, v1.16b
    fcmlt v1.2d, v0.2d, #0.0
    orr v1.16b, v1.16b, v2.16b
    ldr q19, [x3, #288]   // nan
    bsl v1.16b, v19.16b, v3.16b
    fcmeq v0.2d, v0.2d, #0.0
    bsl v0.16b, v24.16b, v1.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// sin, cos and tan: below 15 pi goes off in two parts, below 1e14 in four, and above with the table.
    .globl _pk_m_sin_f8
    .p2align 4
_pk_m_sin_f8:
    M_enter M_k_sin_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    ldr q21, [x3, #160]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.r facge, 2, v28.2d, 0   // |x| <= 14.9999, all of them?
    and v2.16b, v2.16b, v3.16b
    smin v3.4s, v0.4s, v1.4s
    ldr q4, [x3, #176]
    cmeq v3.4s, v3.4s, v4.4s   // and no -0.0: its bits are the lowest whole number
    bic v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2d.k fmul, 2, 0, v31.d[0]   // 0.3183098861837907
    M2d.r fadd, 2, v27.2d, 2   // 6755399441055744.0
    M2d.k fsub, 4, 2, v27.2d   // 6755399441055744.0
    M2d.k fmls, 0, 4, v31.d[1]   // 3.141592653589793
    M2d.k fmul, 4, 4, v30.d[0]   // -1.2246467991473532e-16
    M2d.v fadd, 6, 0, 4
    M2d.v fmul, 8, 6, 6
    M2d.v fmul, 10, 8, 8
    M2d.mk 12, v24
    M2d.k fmla, 12, 8, v30.d[1]   // 2.7557319210442822e-06
    M2d.mk 14, v23
    M2d.k fmla, 14, 8, v29.d[0]   // 1.605893701172779e-10
    M2d.v fmla, 12, 10, 14
    M2d.v fmul, 10, 10, 10
    M2d.mk 14, v22
    M2d.k fmla, 14, 8, v29.d[1]   // 2.7205241613852957e-15
    M2d.v fmla, 12, 10, 14
    M2d.mk 10, v21
    M2d.v fmla, 10, 8, 12
    M2d.v fmul, 10, 8, 10
    M2d.r fadd, 12, v26.2d, 10   // -0.16666666666666666
    M2d.v fsub, 0, 0, 6
    M2d.v fadd, 0, 4, 0
    M2d.v fmul, 4, 8, 12
    M2d.r fsub, 14, v26.2d, 12   // -0.16666666666666666
    M2d.v fadd, 10, 10, 14
    M2d.m 14, 4
    M2d.v fmls, 14, 8, 12
    M2d.v fmls, 14, 8, 10
    M2d.v fmls, 8, 6, 6
    M2d.v fadd, 10, 6, 6
    M2d.v fmls, 8, 0, 10
    M2d.v fmla, 14, 8, 12
    M2d.r fadd, 8, v25.2d, 4   // 1.0
    M2d.r fsub, 10, v25.2d, 8   // 1.0
    M2d.v fadd, 4, 4, 10
    M2d.v fsub, 4, 4, 14
    M2d.v fmul, 4, 6, 4
    M2d.v fmla, 4, 0, 8
    M2d.v fmla, 4, 6, 8
    M2d.i shl, 0, 2, 63
    M2d.bv eor, 0, 0, 4
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
    adrp x11, M_pi_f8@PAGE
    add x11, x11, M_pi_f8@PAGEOFF
6:  ldr q0, [x10], #16
    ldr q1, [x3, #192]
    facgt v1.2d, v1.2d, v0.2d   // |x| < 15, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 13f
    fmul v1.2d, v0.2d, v31.d[0]   // 0.3183098861837907
    frintn v1.2d, v1.2d
    fmul v2.2d, v1.2d, v30.d[0]   // -1.2246467991473532e-16
    mov v3.16b, v0.16b
    fmls v3.2d, v1.2d, v31.d[1]   // 3.141592653589793
    fadd v4.2d, v3.2d, v2.2d
    fmul v5.2d, v4.2d, v4.2d
    mov v6.16b, v24.16b
    fmla v6.2d, v5.2d, v30.d[1]   // 2.7557319210442822e-06
    mov v7.16b, v23.16b
    fmla v7.2d, v5.2d, v29.d[0]   // 1.605893701172779e-10
    fmul v8.2d, v5.2d, v5.2d
    fmla v6.2d, v8.2d, v7.2d
    fmul v7.2d, v8.2d, v8.2d
    mov v8.16b, v22.16b
    fmla v8.2d, v5.2d, v29.d[1]   // 2.7205241613852957e-15
    fmla v6.2d, v7.2d, v8.2d
    mov v7.16b, v21.16b
    fmla v7.2d, v5.2d, v6.2d
    fmul v6.2d, v5.2d, v7.2d
    fsub v3.2d, v3.2d, v4.2d
    fadd v2.2d, v2.2d, v3.2d
    fadd v3.2d, v26.2d, v6.2d   // -0.16666666666666666
    fsub v7.2d, v26.2d, v3.2d   // -0.16666666666666666
    fadd v6.2d, v6.2d, v7.2d
    fmul v7.2d, v5.2d, v3.2d
    mov v8.16b, v7.16b
    fmls v8.2d, v5.2d, v3.2d
    fmls v8.2d, v5.2d, v6.2d
    fmls v5.2d, v4.2d, v4.2d
    fadd v6.2d, v4.2d, v4.2d
    fmls v5.2d, v2.2d, v6.2d
    fmla v8.2d, v5.2d, v3.2d
    fadd v3.2d, v25.2d, v7.2d   // 1.0
    fsub v5.2d, v25.2d, v3.2d   // 1.0
    fadd v5.2d, v7.2d, v5.2d
    fsub v5.2d, v5.2d, v8.2d
    fmul v5.2d, v4.2d, v5.2d
    fmla v5.2d, v2.2d, v3.2d
    fmla v5.2d, v4.2d, v3.2d
    fcvtzs v1.2d, v1.2d
    shl v1.2d, v1.2d, #63
    eor v1.16b, v1.16b, v5.16b
    fcmeq v2.2d, v0.2d, #0.0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
    b 10f
13:
    ldr q1, [x3, #208]
    facgt v1.2d, v1.2d, v0.2d   // |x| < 1e+14, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 14f
    ldr q19, [x3, #224]   // 1.8972747694479864e-08
    fmul v1.2d, v0.2d, v19.2d   // 1.8972747694479864e-08
    fcvtzs v1.2d, v1.2d
    scvtf v1.2d, v1.2d
    ldr q20, [x3, #240]   // 16777216.0
    fmul v1.2d, v1.2d, v20.2d   // 16777216.0
    mov v2.16b, v1.16b
    fmls v2.2d, v0.2d, v31.d[0]   // 0.3183098861837907
    fneg v2.2d, v2.2d
    frintn v2.2d, v2.2d
    ldr q19, [x3, #256]   // 3.1415926218032837
    mov v3.16b, v0.16b
    fmls v3.2d, v1.2d, v19.2d   // 3.1415926218032837
    ldr q20, [x3, #272]   // -3.1786509424591713e-08
    fmul v4.2d, v2.2d, v20.2d   // -3.1786509424591713e-08
    fmul v5.2d, v1.2d, v20.2d   // -3.1786509424591713e-08
    ldr q19, [x3, #288]   // -1.2246467864107189e-16
    fmul v6.2d, v1.2d, v19.2d   // -1.2246467864107189e-16
    fadd v1.2d, v1.2d, v2.2d
    ldr q20, [x3, #304]   // -1.27366343270219e-24
    fmul v1.2d, v1.2d, v20.2d   // -1.27366343270219e-24
    ldr q19, [x3, #320]   // -3.1415926218032837
    fmul v7.2d, v2.2d, v19.2d   // -3.1415926218032837
    fadd v8.2d, v3.2d, v7.2d
    fsub v3.2d, v3.2d, v8.2d
    fadd v3.2d, v7.2d, v3.2d
    fadd v7.2d, v8.2d, v5.2d
    fsub v9.2d, v7.2d, v8.2d
    fsub v5.2d, v5.2d, v9.2d
    fsub v9.2d, v7.2d, v9.2d
    fsub v8.2d, v8.2d, v9.2d
    fadd v5.2d, v8.2d, v5.2d
    fadd v3.2d, v3.2d, v5.2d
    ldr q20, [x3, #288]   // -1.2246467864107189e-16
    fmul v5.2d, v2.2d, v20.2d   // -1.2246467864107189e-16
    fcvtzs v2.2d, v2.2d
    shl v2.2d, v2.2d, #63
    fadd v8.2d, v7.2d, v4.2d
    fsub v9.2d, v8.2d, v7.2d
    fsub v4.2d, v4.2d, v9.2d
    fsub v9.2d, v8.2d, v9.2d
    fsub v7.2d, v7.2d, v9.2d
    fadd v4.2d, v7.2d, v4.2d
    fadd v3.2d, v3.2d, v4.2d
    fadd v4.2d, v8.2d, v6.2d
    fsub v7.2d, v4.2d, v8.2d
    fsub v6.2d, v6.2d, v7.2d
    fsub v7.2d, v4.2d, v7.2d
    fsub v7.2d, v8.2d, v7.2d
    fadd v6.2d, v7.2d, v6.2d
    fadd v3.2d, v3.2d, v6.2d
    fadd v6.2d, v4.2d, v5.2d
    fadd v7.2d, v6.2d, v1.2d
    fsub v8.2d, v6.2d, v4.2d
    fsub v5.2d, v5.2d, v8.2d
    fsub v8.2d, v6.2d, v8.2d
    fsub v4.2d, v4.2d, v8.2d
    fadd v4.2d, v4.2d, v5.2d
    fadd v3.2d, v3.2d, v4.2d
    fsub v4.2d, v6.2d, v7.2d
    fadd v1.2d, v1.2d, v4.2d
    fadd v1.2d, v3.2d, v1.2d
    fmul v3.2d, v7.2d, v7.2d
    mov v4.16b, v22.16b
    fmla v4.2d, v3.2d, v29.d[1]   // 2.7205241613852957e-15
    mov v5.16b, v24.16b
    fmla v5.2d, v3.2d, v30.d[1]   // 2.7557319210442822e-06
    fmul v6.2d, v3.2d, v3.2d
    fmul v8.2d, v6.2d, v6.2d
    mov v9.16b, v23.16b
    fmla v9.2d, v3.2d, v29.d[0]   // 1.605893701172779e-10
    fmla v5.2d, v6.2d, v9.2d
    fmla v5.2d, v8.2d, v4.2d
    mov v4.16b, v21.16b
    fmla v4.2d, v3.2d, v5.2d
    fmul v4.2d, v3.2d, v4.2d
    mov v5.16b, v3.16b
    fmls v5.2d, v7.2d, v7.2d
    fadd v6.2d, v26.2d, v4.2d   // -0.16666666666666666
    fsub v8.2d, v26.2d, v6.2d   // -0.16666666666666666
    fadd v4.2d, v4.2d, v8.2d
    fmul v8.2d, v3.2d, v6.2d
    mov v9.16b, v8.16b
    fmls v9.2d, v3.2d, v6.2d
    fmls v9.2d, v3.2d, v4.2d
    fadd v3.2d, v7.2d, v7.2d
    fmls v5.2d, v1.2d, v3.2d
    fmla v9.2d, v5.2d, v6.2d
    fadd v3.2d, v25.2d, v8.2d   // 1.0
    fsub v4.2d, v25.2d, v3.2d   // 1.0
    fadd v4.2d, v8.2d, v4.2d
    fsub v4.2d, v4.2d, v9.2d
    fmul v4.2d, v7.2d, v4.2d
    fmla v4.2d, v1.2d, v3.2d
    fmla v4.2d, v7.2d, v3.2d
    eor v1.16b, v2.16b, v4.16b
    fcmeq v2.2d, v0.2d, #0.0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
    b 10f
14:
    ushr v1.2d, v0.2d, #52
    ldr q19, [x3, #336]   // 2047
    and v1.16b, v1.16b, v19.16b   // 2047
    ldr q20, [x3, #352]   // 1023
    sub v1.2d, v1.2d, v20.2d   // 1023
    ldr q19, [x3, #368]   // 55
    sub v1.2d, v1.2d, v19.2d   // 55
    sshr v2.2d, v1.2d, #63
    bic v2.16b, v1.16b, v2.16b
    ldr q20, [x3, #384]   // 645
    cmgt v1.2d, v1.2d, v20.2d   // 645
    shl v2.2d, v2.2d, #2
    ldr q19, [x3, #400]   // nan
    and v1.16b, v1.16b, v19.16b   // nan
    shl v1.2d, v1.2d, #52
    add v1.2d, v0.2d, v1.2d
    mov x9, v2.d[0]
    add x9, x11, x9, lsl #3
    ld4 {v3.d, v4.d, v5.d, v6.d}[0], [x9]
    mov x9, v2.d[1]
    add x9, x11, x9, lsl #3
    ld4 {v3.d, v4.d, v5.d, v6.d}[1], [x9]
    fmul v7.2d, v1.2d, v3.2d
    mov v8.16b, v7.16b
    fmls v8.2d, v1.2d, v3.2d
    ldr q20, [x3, #416]   // 4.0
    fmul v3.2d, v7.2d, v20.2d   // 4.0
    frintn v3.2d, v3.2d
    ldr q19, [x3, #432]   // 0.25
    fmul v9.2d, v3.2d, v19.2d   // 0.25
    fsub v9.2d, v7.2d, v9.2d
    fsub v10.2d, v9.2d, v8.2d
    fsub v9.2d, v9.2d, v10.2d
    fsub v8.2d, v9.2d, v8.2d
    fmul v9.2d, v1.2d, v4.2d
    mov v11.16b, v9.16b
    fmls v11.2d, v1.2d, v4.2d
    fsub v4.2d, v8.2d, v11.2d
    frintn v7.2d, v7.2d
    fmul v7.2d, v7.2d, v20.2d   // 4.0
    fsub v3.2d, v3.2d, v7.2d
    fadd v7.2d, v10.2d, v9.2d
    fsub v8.2d, v7.2d, v10.2d
    fsub v9.2d, v9.2d, v8.2d
    fsub v8.2d, v7.2d, v8.2d
    fsub v8.2d, v10.2d, v8.2d
    fadd v8.2d, v8.2d, v9.2d
    fadd v4.2d, v8.2d, v4.2d
    fmul v8.2d, v7.2d, v20.2d   // 4.0
    frintn v8.2d, v8.2d
    fcvtzs v2.2d, v3.2d
    fmul v3.2d, v8.2d, v19.2d   // 0.25
    fsub v3.2d, v7.2d, v3.2d
    frintn v7.2d, v7.2d
    fmul v7.2d, v7.2d, v20.2d   // 4.0
    fsub v7.2d, v8.2d, v7.2d
    fcvtzs v7.2d, v7.2d
    add v2.2d, v2.2d, v7.2d
    fadd v7.2d, v4.2d, v3.2d
    fsub v3.2d, v3.2d, v7.2d
    fadd v3.2d, v4.2d, v3.2d
    fmul v4.2d, v1.2d, v5.2d
    mov v8.16b, v4.16b
    fmls v8.2d, v1.2d, v5.2d
    fmls v8.2d, v1.2d, v6.2d
    fsub v3.2d, v3.2d, v8.2d
    fadd v5.2d, v7.2d, v4.2d
    fsub v6.2d, v5.2d, v7.2d
    fsub v4.2d, v4.2d, v6.2d
    fsub v6.2d, v5.2d, v6.2d
    fsub v6.2d, v7.2d, v6.2d
    fadd v4.2d, v6.2d, v4.2d
    fadd v3.2d, v4.2d, v3.2d
    fadd v4.2d, v5.2d, v3.2d
    fsub v5.2d, v5.2d, v4.2d
    fadd v3.2d, v3.2d, v5.2d
    fabs v5.2d, v1.2d
    ldr q20, [x3, #448]   // 0.7
    fcmgt v5.2d, v20.2d, v5.2d   // 0.7
    ldr q19, [x3, #464]   // 6.283185307179586
    fmul v6.2d, v4.2d, v19.2d   // 6.283185307179586
    bif v1.16b, v6.16b, v5.16b
    fmls v6.2d, v4.2d, v19.2d   // 6.283185307179586
    fmls v6.2d, v3.2d, v19.2d   // 6.283185307179586
    ldr q20, [x3, #480]   // 2.4492935982947064e-16
    fmls v6.2d, v4.2d, v20.2d   // 2.4492935982947064e-16
    fneg v3.2d, v6.2d
    bic v3.16b, v3.16b, v5.16b
    ldr q19, [x3, #496]   // -0.0
    and v4.16b, v1.16b, v19.16b   // -0.0
    ldr q20, [x3, #512]   // -1.5707963267948966
    eor v5.16b, v4.16b, v20.16b   // -1.5707963267948966
    ldr q19, [x3, #528]   // -6.123233995736766e-17
    eor v4.16b, v4.16b, v19.16b   // -6.123233995736766e-17
    fadd v4.2d, v3.2d, v4.2d
    fadd v6.2d, v1.2d, v5.2d
    fsub v7.2d, v6.2d, v1.2d
    fsub v5.2d, v5.2d, v7.2d
    fsub v7.2d, v6.2d, v7.2d
    fsub v7.2d, v1.2d, v7.2d
    fadd v5.2d, v7.2d, v5.2d
    fadd v4.2d, v5.2d, v4.2d
    ldr q20, [x3, #544]   // 1
    and v5.16b, v2.16b, v20.16b   // 1
    cmeq v5.2d, v20.2d, v5.2d   // 1
    bit v3.16b, v4.16b, v5.16b
    bsl v5.16b, v6.16b, v1.16b
    fcmgt v1.2d, v1.2d, #0.0
    ldr q19, [x3, #560]   // 3
    and v2.16b, v2.16b, v19.16b   // 3
    ldr q20, [x3, #576]   // 2
    ldr q19, [x3, #544]   // 1
    bsl v1.16b, v20.16b, v19.16b
    fabs v4.2d, v0.2d
    ldr q20, [x3, #592]   // inf
    fcmeq v4.2d, v4.2d, v20.2d   // inf
    add v2.2d, v2.2d, v2.2d
    add v1.2d, v2.2d, v1.2d
    fcmeq v2.2d, v0.2d, v0.2d
    ldr q19, [x3, #608]   // nan
    eor v2.16b, v2.16b, v19.16b   // nan
    orr v2.16b, v4.16b, v2.16b
    sshr v1.2d, v1.2d, #2
    shl v1.2d, v1.2d, #63
    fadd v4.2d, v5.2d, v3.2d
    orr v2.16b, v4.16b, v2.16b
    fsub v4.2d, v5.2d, v4.2d
    fadd v3.2d, v3.2d, v4.2d
    fmul v4.2d, v2.2d, v2.2d
    mov v5.16b, v23.16b
    fmla v5.2d, v4.2d, v29.d[0]   // 1.605893701172779e-10
    mov v6.16b, v22.16b
    fmla v6.2d, v4.2d, v29.d[1]   // 2.7205241613852957e-15
    mov v7.16b, v24.16b
    fmla v7.2d, v4.2d, v30.d[1]   // 2.7557319210442822e-06
    fmul v8.2d, v4.2d, v4.2d
    fmla v7.2d, v8.2d, v5.2d
    fmul v5.2d, v8.2d, v8.2d
    fmla v7.2d, v5.2d, v6.2d
    mov v5.16b, v21.16b
    fmla v5.2d, v4.2d, v7.2d
    fmul v5.2d, v4.2d, v5.2d
    fadd v6.2d, v26.2d, v5.2d   // -0.16666666666666666
    fsub v7.2d, v26.2d, v6.2d   // -0.16666666666666666
    fadd v5.2d, v5.2d, v7.2d
    fmul v7.2d, v4.2d, v6.2d
    mov v8.16b, v7.16b
    fmls v8.2d, v4.2d, v6.2d
    fmls v8.2d, v4.2d, v5.2d
    fmls v4.2d, v2.2d, v2.2d
    fadd v5.2d, v2.2d, v2.2d
    fmls v4.2d, v3.2d, v5.2d
    fmla v8.2d, v4.2d, v6.2d
    fadd v4.2d, v25.2d, v7.2d   // 1.0
    fsub v5.2d, v25.2d, v4.2d   // 1.0
    fadd v5.2d, v7.2d, v5.2d
    fsub v5.2d, v5.2d, v8.2d
    fmul v5.2d, v2.2d, v5.2d
    fmla v5.2d, v3.2d, v4.2d
    fmla v5.2d, v2.2d, v4.2d
    eor v1.16b, v1.16b, v5.16b
    fcmeq v2.2d, v0.2d, #0.0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_cos_f8
    .p2align 4
_pk_m_cos_f8:
    M_enter M_k_cos_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    ldp q21, q20, [x3, #160]
    ldp q19, q18, [x3, #192]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.r facge, 2, v28.2d, 0   // |x| <= 14.9999, all of them?
    and v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2d.mk 2, v22
    M2d.k fmla, 2, 0, v31.d[0]   // 0.3183098861837907
    M2d.r fadd, 2, v27.2d, 2   // 6755399441055744.0
    M2d.k fsub, 4, 2, v27.2d   // 6755399441055744.0
    M2d.k fadd, 4, 4, v24.2d   // 0.5
    M2d.i shl, 2, 2, 63
    M2d.bk eor, 2, 2, v23.16b   // -0.0
    M2d.k fmul, 6, 4, v31.d[1]   // -3.141592653589793
    M2d.k fmul, 4, 4, v30.d[0]   // -1.2246467991473532e-16
    M2d.v fadd, 8, 0, 6
    M2d.v fadd, 10, 8, 4
    M2d.v fsub, 12, 8, 0
    M2d.v fsub, 6, 6, 12
    M2d.v fsub, 12, 8, 12
    M2d.v fsub, 0, 0, 12
    M2d.v fadd, 0, 0, 6
    M2d.v fsub, 6, 8, 10
    M2d.v fadd, 4, 4, 6
    M2d.v fadd, 0, 0, 4
    M2d.v fmul, 4, 10, 10
    M2d.mk 6, v20
    M2d.k fmla, 6, 4, v29.d[0]   // 1.605893701172779e-10
    M2d.mk 8, v19
    M2d.k fmla, 8, 4, v29.d[1]   // 2.7205241613852957e-15
    M2d.mk 12, v21
    M2d.k fmla, 12, 4, v30.d[1]   // 2.7557319210442822e-06
    M2d.v fmul, 14, 4, 4
    M2d.v fmla, 12, 14, 6
    M2d.v fmul, 6, 14, 14
    M2d.v fmla, 12, 6, 8
    M2d.mk 6, v18
    M2d.v fmla, 6, 4, 12
    M2d.v fmul, 6, 4, 6
    M2d.r fadd, 8, v26.2d, 6   // -0.16666666666666666
    M2d.r fsub, 12, v26.2d, 8   // -0.16666666666666666
    M2d.v fadd, 6, 6, 12
    M2d.v fmul, 12, 4, 8
    M2d.m 14, 12
    M2d.v fmls, 14, 4, 8
    M2d.v fmls, 14, 4, 6
    M2d.v fmls, 4, 10, 10
    M2d.v fadd, 6, 10, 10
    M2d.v fmls, 4, 0, 6
    M2d.v fmla, 14, 4, 8
    M2d.r fadd, 4, v25.2d, 12   // 1.0
    M2d.r fsub, 6, v25.2d, 4   // 1.0
    M2d.v fadd, 6, 12, 6
    M2d.v fsub, 6, 6, 14
    M2d.v fmul, 6, 10, 6
    M2d.v fmla, 6, 0, 4
    M2d.v fmla, 6, 10, 4
    M2d.bv eor, 0, 2, 6
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
    adrp x11, M_pi_f8@PAGE
    add x11, x11, M_pi_f8@PAGEOFF
6:  ldr q0, [x10], #16
    ldr q1, [x3, #224]
    facgt v1.2d, v1.2d, v0.2d   // |x| < 15, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 13f
    mov v1.16b, v22.16b
    fmla v1.2d, v0.2d, v31.d[0]   // 0.3183098861837907
    frintn v1.2d, v1.2d
    ldr q16, [x3, #240]   // 2.0
    mov v2.16b, v25.16b
    fmla v2.2d, v1.2d, v16.2d   // 2.0
    ldr q17, [x3, #256]   // -1.5707963267948966
    fmul v1.2d, v2.2d, v17.2d   // -1.5707963267948966
    fadd v3.2d, v0.2d, v1.2d
    ldr q16, [x3, #272]   // -6.123233995736766e-17
    fmul v4.2d, v2.2d, v16.2d   // -6.123233995736766e-17
    fcvtzs v2.2d, v2.2d
    ldr q17, [x3, #288]   // 2
    and v2.16b, v2.16b, v17.16b   // 2
    cmeq v2.2d, v2.2d, #0
    and v2.16b, v2.16b, v23.16b   // -0.0
    fadd v5.2d, v3.2d, v4.2d
    fmul v6.2d, v5.2d, v5.2d
    fsub v7.2d, v3.2d, v0.2d
    fsub v1.2d, v1.2d, v7.2d
    fsub v7.2d, v3.2d, v7.2d
    fsub v0.2d, v0.2d, v7.2d
    fadd v0.2d, v0.2d, v1.2d
    fsub v1.2d, v3.2d, v5.2d
    fadd v1.2d, v4.2d, v1.2d
    fadd v0.2d, v0.2d, v1.2d
    mov v1.16b, v20.16b
    fmla v1.2d, v6.2d, v29.d[0]   // 1.605893701172779e-10
    fmul v3.2d, v6.2d, v6.2d
    mov v4.16b, v19.16b
    fmla v4.2d, v6.2d, v29.d[1]   // 2.7205241613852957e-15
    mov v7.16b, v21.16b
    fmla v7.2d, v6.2d, v30.d[1]   // 2.7557319210442822e-06
    fmla v7.2d, v3.2d, v1.2d
    fmul v1.2d, v3.2d, v3.2d
    fmla v7.2d, v1.2d, v4.2d
    mov v1.16b, v18.16b
    fmla v1.2d, v6.2d, v7.2d
    fmul v1.2d, v6.2d, v1.2d
    fadd v3.2d, v26.2d, v1.2d   // -0.16666666666666666
    fmul v4.2d, v6.2d, v3.2d
    fsub v7.2d, v26.2d, v3.2d   // -0.16666666666666666
    fadd v1.2d, v1.2d, v7.2d
    mov v7.16b, v4.16b
    fmls v7.2d, v6.2d, v3.2d
    fmls v7.2d, v6.2d, v1.2d
    fmls v6.2d, v5.2d, v5.2d
    fadd v1.2d, v5.2d, v5.2d
    fmls v6.2d, v0.2d, v1.2d
    fmla v7.2d, v6.2d, v3.2d
    fadd v1.2d, v25.2d, v4.2d   // 1.0
    fsub v3.2d, v25.2d, v1.2d   // 1.0
    fadd v3.2d, v4.2d, v3.2d
    fsub v3.2d, v3.2d, v7.2d
    fmul v3.2d, v5.2d, v3.2d
    fmla v3.2d, v0.2d, v1.2d
    fmla v3.2d, v5.2d, v1.2d
    eor v0.16b, v2.16b, v3.16b
    b 10f
13:
    ldr q1, [x3, #304]
    facgt v1.2d, v1.2d, v0.2d   // |x| < 1e+14, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 14f
    ldr q16, [x3, #320]   // 3.794549538895973e-08
    ldr q1, [x3, #336]   // -1.8972747694479864e-08
    fmla v1.2d, v0.2d, v16.2d   // 3.794549538895973e-08
    fcvtzs v1.2d, v1.2d
    scvtf v1.2d, v1.2d
    fmul v2.2d, v0.2d, v31.d[0]   // 0.3183098861837907
    ldr q17, [x3, #352]   // -8388608.0
    mov v3.16b, v22.16b
    fmla v3.2d, v1.2d, v17.2d   // -8388608.0
    fadd v2.2d, v2.2d, v3.2d
    fcvtns v2.2d, v2.2d
    ldr q16, [x3, #368]   // 16777216.0
    fmul v1.2d, v1.2d, v16.2d   // 16777216.0
    add v2.2d, v2.2d, v2.2d
    ldr q17, [x3, #384]   // 1
    add v2.2d, v2.2d, v17.2d   // 1
    scvtf v3.2d, v2.2d
    ldr q16, [x3, #400]   // -1.5707963109016418
    fmla v0.2d, v1.2d, v16.2d   // -1.5707963109016418
    fmul v4.2d, v3.2d, v16.2d   // -1.5707963109016418
    fadd v5.2d, v0.2d, v4.2d
    fsub v6.2d, v5.2d, v0.2d
    fsub v7.2d, v5.2d, v6.2d
    fsub v0.2d, v0.2d, v7.2d
    fsub v4.2d, v4.2d, v6.2d
    fadd v0.2d, v0.2d, v4.2d
    ldr q17, [x3, #416]   // -1.5893254712295857e-08
    fmul v4.2d, v1.2d, v17.2d   // -1.5893254712295857e-08
    fadd v6.2d, v5.2d, v4.2d
    fsub v7.2d, v6.2d, v5.2d
    fsub v8.2d, v6.2d, v7.2d
    fsub v5.2d, v5.2d, v8.2d
    fsub v4.2d, v4.2d, v7.2d
    fadd v4.2d, v5.2d, v4.2d
    fadd v0.2d, v0.2d, v4.2d
    fmul v4.2d, v3.2d, v17.2d   // -1.5893254712295857e-08
    fadd v5.2d, v6.2d, v4.2d
    fsub v7.2d, v5.2d, v6.2d
    fsub v8.2d, v5.2d, v7.2d
    fsub v6.2d, v6.2d, v8.2d
    fsub v4.2d, v4.2d, v7.2d
    fadd v4.2d, v6.2d, v4.2d
    fadd v0.2d, v0.2d, v4.2d
    ldr q16, [x3, #432]   // -6.123233932053594e-17
    fmul v4.2d, v1.2d, v16.2d   // -6.123233932053594e-17
    fadd v6.2d, v5.2d, v4.2d
    fsub v7.2d, v6.2d, v5.2d
    fsub v8.2d, v6.2d, v7.2d
    fsub v5.2d, v5.2d, v8.2d
    fsub v4.2d, v4.2d, v7.2d
    fadd v4.2d, v5.2d, v4.2d
    fadd v0.2d, v0.2d, v4.2d
    fmul v4.2d, v3.2d, v16.2d   // -6.123233932053594e-17
    fadd v5.2d, v6.2d, v4.2d
    fsub v7.2d, v5.2d, v6.2d
    fsub v8.2d, v5.2d, v7.2d
    fsub v6.2d, v6.2d, v8.2d
    fsub v4.2d, v4.2d, v7.2d
    fadd v4.2d, v6.2d, v4.2d
    fadd v0.2d, v0.2d, v4.2d
    fadd v1.2d, v1.2d, v3.2d
    ldr q17, [x3, #448]   // -6.36831716351095e-25
    fmul v1.2d, v1.2d, v17.2d   // -6.36831716351095e-25
    fadd v3.2d, v5.2d, v1.2d
    fsub v4.2d, v5.2d, v3.2d
    fadd v1.2d, v1.2d, v4.2d
    fadd v0.2d, v0.2d, v1.2d
    ldr q16, [x3, #288]   // 2
    and v1.16b, v2.16b, v16.16b   // 2
    cmeq v1.2d, v1.2d, #0
    and v1.16b, v1.16b, v23.16b   // -0.0
    fmul v2.2d, v3.2d, v3.2d
    fadd v4.2d, v3.2d, v3.2d
    mov v5.16b, v2.16b
    fmls v5.2d, v3.2d, v3.2d
    fmls v5.2d, v0.2d, v4.2d
    fmul v4.2d, v2.2d, v2.2d
    fmul v6.2d, v4.2d, v4.2d
    mov v7.16b, v21.16b
    fmla v7.2d, v2.2d, v30.d[1]   // 2.7557319210442822e-06
    mov v8.16b, v20.16b
    fmla v8.2d, v2.2d, v29.d[0]   // 1.605893701172779e-10
    fmla v7.2d, v4.2d, v8.2d
    mov v4.16b, v19.16b
    fmla v4.2d, v2.2d, v29.d[1]   // 2.7205241613852957e-15
    fmla v7.2d, v6.2d, v4.2d
    mov v4.16b, v18.16b
    fmla v4.2d, v2.2d, v7.2d
    fmul v4.2d, v2.2d, v4.2d
    fadd v6.2d, v26.2d, v4.2d   // -0.16666666666666666
    fsub v7.2d, v26.2d, v6.2d   // -0.16666666666666666
    fadd v4.2d, v4.2d, v7.2d
    fmul v7.2d, v2.2d, v6.2d
    mov v8.16b, v7.16b
    fmls v8.2d, v2.2d, v6.2d
    fmls v8.2d, v2.2d, v4.2d
    fmla v8.2d, v5.2d, v6.2d
    fadd v2.2d, v25.2d, v7.2d   // 1.0
    fsub v4.2d, v25.2d, v2.2d   // 1.0
    fadd v4.2d, v7.2d, v4.2d
    fsub v4.2d, v4.2d, v8.2d
    fmul v4.2d, v3.2d, v4.2d
    fmla v4.2d, v0.2d, v2.2d
    fmla v4.2d, v3.2d, v2.2d
    eor v0.16b, v1.16b, v4.16b
    b 10f
14:
    ushr v1.2d, v0.2d, #52
    ldr q16, [x3, #464]   // 2047
    and v1.16b, v1.16b, v16.16b   // 2047
    ldr q17, [x3, #480]   // 1023
    sub v1.2d, v1.2d, v17.2d   // 1023
    ldr q16, [x3, #496]   // 55
    sub v1.2d, v1.2d, v16.2d   // 55
    ldr q17, [x3, #512]   // 645
    cmgt v2.2d, v1.2d, v17.2d   // 645
    ldr q16, [x3, #528]   // nan
    and v2.16b, v2.16b, v16.16b   // nan
    shl v2.2d, v2.2d, #52
    add v2.2d, v0.2d, v2.2d
    sshr v3.2d, v1.2d, #63
    bic v1.16b, v1.16b, v3.16b
    shl v1.2d, v1.2d, #2
    mov x9, v1.d[0]
    add x9, x11, x9, lsl #3
    ld4 {v3.d, v4.d, v5.d, v6.d}[0], [x9]
    mov x9, v1.d[1]
    add x9, x11, x9, lsl #3
    ld4 {v3.d, v4.d, v5.d, v6.d}[1], [x9]
    fmul v7.2d, v2.2d, v3.2d
    mov v8.16b, v7.16b
    fmls v8.2d, v2.2d, v3.2d
    ldr q17, [x3, #544]   // 4.0
    fmul v3.2d, v7.2d, v17.2d   // 4.0
    frintn v3.2d, v3.2d
    ldr q16, [x3, #560]   // 0.25
    fmul v9.2d, v3.2d, v16.2d   // 0.25
    fsub v9.2d, v7.2d, v9.2d
    fsub v10.2d, v9.2d, v8.2d
    fsub v9.2d, v9.2d, v10.2d
    fsub v8.2d, v9.2d, v8.2d
    frintn v7.2d, v7.2d
    fmul v9.2d, v2.2d, v4.2d
    mov v11.16b, v9.16b
    fmls v11.2d, v2.2d, v4.2d
    fsub v4.2d, v8.2d, v11.2d
    fadd v8.2d, v10.2d, v9.2d
    fmul v7.2d, v7.2d, v17.2d   // 4.0
    fsub v3.2d, v3.2d, v7.2d
    fcvtzs v3.2d, v3.2d
    fsub v7.2d, v8.2d, v10.2d
    fsub v9.2d, v9.2d, v7.2d
    fsub v7.2d, v8.2d, v7.2d
    fsub v7.2d, v10.2d, v7.2d
    fadd v7.2d, v7.2d, v9.2d
    fadd v4.2d, v7.2d, v4.2d
    fmul v1.2d, v8.2d, v17.2d   // 4.0
    frintn v1.2d, v1.2d
    fmul v7.2d, v1.2d, v16.2d   // 0.25
    fsub v7.2d, v8.2d, v7.2d
    frintn v8.2d, v8.2d
    fmul v8.2d, v8.2d, v17.2d   // 4.0
    fsub v1.2d, v1.2d, v8.2d
    fadd v8.2d, v4.2d, v7.2d
    fsub v7.2d, v7.2d, v8.2d
    fadd v4.2d, v4.2d, v7.2d
    fcvtzs v1.2d, v1.2d
    add v1.2d, v3.2d, v1.2d
    fmul v3.2d, v2.2d, v5.2d
    mov v7.16b, v3.16b
    fmls v7.2d, v2.2d, v5.2d
    fmls v7.2d, v2.2d, v6.2d
    fsub v4.2d, v4.2d, v7.2d
    fadd v5.2d, v8.2d, v3.2d
    fsub v6.2d, v5.2d, v8.2d
    fsub v3.2d, v3.2d, v6.2d
    fsub v6.2d, v5.2d, v6.2d
    fsub v6.2d, v8.2d, v6.2d
    fadd v3.2d, v6.2d, v3.2d
    fadd v3.2d, v3.2d, v4.2d
    fabs v4.2d, v2.2d
    ldr q17, [x3, #576]   // 0.7
    fcmgt v4.2d, v17.2d, v4.2d   // 0.7
    fadd v6.2d, v5.2d, v3.2d
    fsub v5.2d, v5.2d, v6.2d
    fadd v3.2d, v3.2d, v5.2d
    ldr q16, [x3, #592]   // 6.283185307179586
    fmul v5.2d, v6.2d, v16.2d   // 6.283185307179586
    bif v2.16b, v5.16b, v4.16b
    fmls v5.2d, v6.2d, v16.2d   // 6.283185307179586
    fmls v5.2d, v3.2d, v16.2d   // 6.283185307179586
    ldr q17, [x3, #608]   // 2.4492935982947064e-16
    fmls v5.2d, v6.2d, v17.2d   // 2.4492935982947064e-16
    fneg v3.2d, v5.2d
    bic v3.16b, v3.16b, v4.16b
    fcmeq v4.2d, v0.2d, v0.2d
    fabs v0.2d, v0.2d
    ldr q16, [x3, #624]   // nan
    eor v4.16b, v4.16b, v16.16b   // nan
    ldr q17, [x3, #640]   // inf
    fcmeq v0.2d, v0.2d, v17.2d   // inf
    orr v0.16b, v0.16b, v4.16b
    fcmgt v4.2d, v2.2d, #0.0
    mov v5.16b, v4.16b
    ldr q16, [x3, #656]   // 0
    ldr q17, [x3, #672]   // -1.0
    bsl v5.16b, v16.16b, v17.16b
    and v5.16b, v5.16b, v23.16b   // -0.0
    ldr q16, [x3, #256]   // -1.5707963267948966
    eor v6.16b, v5.16b, v16.16b   // -1.5707963267948966
    ldr q17, [x3, #272]   // -6.123233995736766e-17
    eor v5.16b, v5.16b, v17.16b   // -6.123233995736766e-17
    fadd v5.2d, v3.2d, v5.2d
    fadd v7.2d, v2.2d, v6.2d
    fsub v8.2d, v7.2d, v2.2d
    fsub v6.2d, v6.2d, v8.2d
    fsub v8.2d, v7.2d, v8.2d
    fsub v8.2d, v2.2d, v8.2d
    fadd v6.2d, v8.2d, v6.2d
    fadd v5.2d, v6.2d, v5.2d
    ldr q16, [x3, #688]   // 8
    ldr q17, [x3, #704]   // 7
    bsl v4.16b, v16.16b, v17.16b
    ldr q16, [x3, #384]   // 1
    and v6.16b, v1.16b, v16.16b   // 1
    cmeq v6.2d, v6.2d, #0
    bit v2.16b, v7.16b, v6.16b
    bsl v6.16b, v5.16b, v3.16b
    ldr q17, [x3, #720]   // 3
    and v1.16b, v1.16b, v17.16b   // 3
    add v1.2d, v1.2d, v1.2d
    add v1.2d, v1.2d, v4.2d
    sshr v1.2d, v1.2d, #1
    ldr q16, [x3, #288]   // 2
    and v1.16b, v1.16b, v16.16b   // 2
    cmeq v1.2d, v1.2d, #0
    and v1.16b, v1.16b, v23.16b   // -0.0
    fadd v3.2d, v2.2d, v6.2d
    orr v0.16b, v3.16b, v0.16b
    fsub v2.2d, v2.2d, v3.2d
    fadd v2.2d, v6.2d, v2.2d
    fmul v3.2d, v0.2d, v0.2d
    fmul v4.2d, v3.2d, v3.2d
    mov v5.16b, v21.16b
    fmla v5.2d, v3.2d, v30.d[1]   // 2.7557319210442822e-06
    mov v6.16b, v20.16b
    fmla v6.2d, v3.2d, v29.d[0]   // 1.605893701172779e-10
    fmla v5.2d, v4.2d, v6.2d
    fmul v4.2d, v4.2d, v4.2d
    fadd v6.2d, v0.2d, v0.2d
    mov v7.16b, v3.16b
    fmls v7.2d, v0.2d, v0.2d
    fmls v7.2d, v2.2d, v6.2d
    mov v6.16b, v19.16b
    fmla v6.2d, v3.2d, v29.d[1]   // 2.7205241613852957e-15
    fmla v5.2d, v4.2d, v6.2d
    mov v4.16b, v18.16b
    fmla v4.2d, v3.2d, v5.2d
    fmul v4.2d, v3.2d, v4.2d
    fadd v5.2d, v26.2d, v4.2d   // -0.16666666666666666
    fsub v6.2d, v26.2d, v5.2d   // -0.16666666666666666
    fadd v4.2d, v4.2d, v6.2d
    fmul v6.2d, v3.2d, v5.2d
    mov v8.16b, v6.16b
    fmls v8.2d, v3.2d, v5.2d
    fmls v8.2d, v3.2d, v4.2d
    fmla v8.2d, v7.2d, v5.2d
    fadd v3.2d, v25.2d, v6.2d   // 1.0
    fsub v4.2d, v25.2d, v3.2d   // 1.0
    fadd v4.2d, v6.2d, v4.2d
    fsub v4.2d, v4.2d, v8.2d
    fmul v4.2d, v0.2d, v4.2d
    fmla v4.2d, v2.2d, v3.2d
    fmla v4.2d, v0.2d, v3.2d
    eor v0.16b, v1.16b, v4.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_tanh_f8
    .p2align 4
_pk_m_tanh_f8:
    M_enter M_k_tanh_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.r facge, 2, v26.2d, 0   // |x| <= 18.7149739, all of them?
    and v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2d.u fabs, 2, 0
    M2d.k fmul, 4, 2, v31.d[1]   // 1.4426950408889634
    M2d.r fadd, 4, v24.2d, 4   // 6755399441055744.0
    M2d.k fsub, 6, 4, v24.2d   // 6755399441055744.0
    M2d.k fmls, 2, 6, v30.d[0]   // 0.693147180559663
    M2d.k fmul, 6, 6, v30.d[1]   // -2.8235290563031577e-13
    M2d.v fadd, 8, 2, 6
    M2d.v fsub, 10, 8, 2
    M2d.v fsub, 6, 6, 10
    M2d.v fsub, 10, 8, 10
    M2d.v fsub, 2, 2, 10
    M2d.v fadd, 2, 2, 6
    M2d.k fmul, 6, 8, v31.d[0]   // 0.16666666666666666
    M2d.r fadd, 10, v23.2d, 6   // 0.5
    M2d.r fsub, 12, v23.2d, 10   // 0.5
    M2d.v fadd, 12, 6, 12
    M2d.k fmls, 6, 8, v31.d[0]   // 0.16666666666666666
    M2d.k fmls, 6, 2, v31.d[0]   // 0.16666666666666666
    M2d.v fsub, 6, 12, 6
    M2d.c 12, 160   // 0.0013888888888867633
    M2d.k fmla, 12, 8, v29.d[1]   // 0.00019841269841480719
    M2d.v fmul, 14, 8, 8
    M2d.c 16, 176   // 0.0416666666666667
    M2d.k fmla, 16, 8, v29.d[0]   // 0.008333333333333347
    M2d.v fmla, 16, 14, 12
    M2d.c 12, 192   // 2.480158735605815e-05
    M2d.k fmla, 12, 8, v28.d[0]   // 2.7557318923860444e-06
    M2d.v fmul, 18, 8, 10
    M2d.c 20, 208   // 2.7557248009021353e-07
    M2d.k fmla, 20, 8, v28.d[1]   // 2.5052300237826445e-08
    M2d.v fmla, 12, 14, 20
    M2d.m 20, 18
    M2d.v fmls, 20, 8, 10
    M2d.v fmls, 20, 8, 6
    M2d.v fmls, 20, 2, 10
    M2d.i shl, 4, 4, 52
    M2d.r fadd, 6, v25.2d, 18   // 1.0
    M2d.r fsub, 10, v25.2d, 6   // 1.0
    M2d.v fadd, 10, 18, 10
    M2d.v fsub, 10, 10, 20
    M2d.v fmul, 18, 14, 14
    M2d.v fmla, 16, 18, 12
    M2d.c 12, 224   // 2.092255183563157e-09
    M2d.k fmla, 12, 8, v27.d[0]   // 1.602472219709932e-10
    M2d.v fmul, 20, 18, 18
    M2d.v fmla, 16, 20, 12
    M2d.v fmul, 12, 8, 6
    M2d.m 20, 12
    M2d.v fmls, 20, 8, 6
    M2d.v fmls, 20, 8, 10
    M2d.v fmls, 20, 2, 6
    M2d.r fadd, 6, v25.2d, 12   // 1.0
    M2d.m 10, 14
    M2d.v fmls, 10, 8, 8
    M2d.v fadd, 8, 8, 8
    M2d.v fmls, 10, 2, 8
    M2d.v fmul, 2, 18, 16
    M2d.r fsub, 8, v25.2d, 6   // 1.0
    M2d.v fadd, 8, 12, 8
    M2d.v fsub, 8, 8, 20
    M2d.v fadd, 12, 6, 2
    M2d.v fsub, 6, 6, 12
    M2d.v fadd, 6, 2, 6
    M2d.v fadd, 6, 8, 6
    M2d.v fmls, 2, 18, 16
    M2d.v fmls, 18, 14, 14
    M2d.v fadd, 8, 14, 14
    M2d.v fmla, 18, 10, 8
    M2d.v fmla, 2, 18, 16
    M2d.v fsub, 2, 6, 2
    M2d.v add, 6, 12, 4
    M2d.r add, 4, v25.2d, 4   // 1.0
    M2d.v fmul, 2, 2, 4
    M2d.r fdiv, 4, v25.2d, 6   // 1.0
    M2d.v fadd, 8, 6, 4
    M2d.mk 10, v25
    M2d.v fmls, 10, 6, 4
    M2d.v fmls, 10, 2, 4
    M2d.v fmul, 10, 4, 10
    M2d.v fsub, 12, 6, 4
    M2d.v fsub, 14, 6, 12
    M2d.v fsub, 6, 6, 8
    M2d.v fadd, 6, 4, 6
    M2d.v fsub, 4, 14, 4
    M2d.v fadd, 14, 2, 10
    M2d.v fsub, 2, 2, 10
    M2d.v fadd, 6, 6, 14
    M2d.v fadd, 2, 4, 2
    M2d.r fdiv, 4, v25.2d, 8   // 1.0
    M2d.mk 10, v25
    M2d.v fmls, 10, 8, 4
    M2d.v fmls, 10, 6, 4
    M2d.v fmul, 6, 12, 4
    M2d.m 8, 6
    M2d.v fmls, 8, 12, 4
    M2d.v fmls, 8, 2, 4
    M2d.v fmls, 8, 6, 10
    M2d.v fsub, 2, 6, 8
    M2d.bk bit, 2, 0, v22.16b   // -0.0
    stp q2, q3, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fabs v1.2d, v0.2d
    fmul v2.2d, v1.2d, v31.d[1]   // 1.4426950408889634
    frintn v2.2d, v2.2d
    ldr q20, [x3, #240]   // -0.693147180559663
    fmul v3.2d, v2.2d, v20.2d   // -0.693147180559663
    fmul v4.2d, v2.2d, v30.d[1]   // -2.8235290563031577e-13
    fcvtzs v2.2d, v2.2d
    fadd v5.2d, v1.2d, v3.2d
    fsub v6.2d, v5.2d, v1.2d
    fsub v3.2d, v3.2d, v6.2d
    fsub v6.2d, v5.2d, v6.2d
    fsub v6.2d, v1.2d, v6.2d
    fadd v3.2d, v6.2d, v3.2d
    fadd v6.2d, v5.2d, v4.2d
    fsub v7.2d, v6.2d, v5.2d
    fsub v4.2d, v4.2d, v7.2d
    fsub v7.2d, v6.2d, v7.2d
    fsub v5.2d, v5.2d, v7.2d
    fadd v4.2d, v5.2d, v4.2d
    fadd v3.2d, v3.2d, v4.2d
    ldr q4, [x3, #192]   // 2.480158735605815e-05
    fmla v4.2d, v6.2d, v28.d[0]   // 2.7557318923860444e-06
    fmul v5.2d, v6.2d, v31.d[0]   // 0.16666666666666666
    ldr q7, [x3, #160]   // 0.0013888888888867633
    fmla v7.2d, v6.2d, v29.d[1]   // 0.00019841269841480719
    fadd v8.2d, v23.2d, v5.2d   // 0.5
    ldr q9, [x3, #208]   // 2.7557248009021353e-07
    fmla v9.2d, v6.2d, v28.d[1]   // 2.5052300237826445e-08
    fmul v10.2d, v6.2d, v6.2d
    fmla v4.2d, v10.2d, v9.2d
    fsub v9.2d, v23.2d, v8.2d   // 0.5
    fadd v9.2d, v5.2d, v9.2d
    fmls v5.2d, v6.2d, v31.d[0]   // 0.16666666666666666
    fmls v5.2d, v3.2d, v31.d[0]   // 0.16666666666666666
    fsub v5.2d, v9.2d, v5.2d
    fmul v9.2d, v6.2d, v8.2d
    ldr q11, [x3, #176]   // 0.0416666666666667
    fmla v11.2d, v6.2d, v29.d[0]   // 0.008333333333333347
    fmla v11.2d, v10.2d, v7.2d
    fmul v7.2d, v10.2d, v10.2d
    fmla v11.2d, v7.2d, v4.2d
    mov v4.16b, v9.16b
    fmls v4.2d, v6.2d, v8.2d
    fmls v4.2d, v6.2d, v5.2d
    fmls v4.2d, v3.2d, v8.2d
    ldr q5, [x3, #224]   // 2.092255183563157e-09
    fmla v5.2d, v6.2d, v27.d[0]   // 1.602472219709932e-10
    fmul v8.2d, v7.2d, v7.2d
    fmla v11.2d, v8.2d, v5.2d
    fadd v5.2d, v25.2d, v9.2d   // 1.0
    fsub v8.2d, v25.2d, v5.2d   // 1.0
    fadd v8.2d, v9.2d, v8.2d
    fsub v4.2d, v8.2d, v4.2d
    fmul v8.2d, v6.2d, v5.2d
    mov v9.16b, v8.16b
    fmls v9.2d, v6.2d, v5.2d
    fmls v9.2d, v6.2d, v4.2d
    fmls v9.2d, v3.2d, v5.2d
    fadd v4.2d, v10.2d, v10.2d
    mov v5.16b, v10.16b
    fmls v5.2d, v6.2d, v6.2d
    mov v12.16b, v7.16b
    fmls v12.2d, v10.2d, v10.2d
    fadd v6.2d, v6.2d, v6.2d
    fmls v5.2d, v3.2d, v6.2d
    fmla v12.2d, v5.2d, v4.2d
    fmul v3.2d, v7.2d, v11.2d
    mov v4.16b, v3.16b
    fmls v4.2d, v7.2d, v11.2d
    fmla v4.2d, v12.2d, v11.2d
    fadd v5.2d, v25.2d, v8.2d   // 1.0
    fsub v6.2d, v25.2d, v5.2d   // 1.0
    fadd v6.2d, v8.2d, v6.2d
    fsub v6.2d, v6.2d, v9.2d
    sshr v7.2d, v2.2d, #1
    sub v2.2d, v2.2d, v7.2d
    ldr q21, [x3, #256]   // 1023
    add v7.2d, v7.2d, v21.2d   // 1023
    add v2.2d, v21.2d, v2.2d   // 1023
    shl v7.2d, v7.2d, #52
    shl v2.2d, v2.2d, #52
    fadd v8.2d, v5.2d, v3.2d
    fsub v5.2d, v5.2d, v8.2d
    fadd v3.2d, v3.2d, v5.2d
    fadd v3.2d, v6.2d, v3.2d
    fsub v3.2d, v3.2d, v4.2d
    fmul v4.2d, v8.2d, v7.2d
    fmul v3.2d, v3.2d, v7.2d
    fmul v4.2d, v4.2d, v2.2d
    fmul v2.2d, v2.2d, v3.2d
    ldr q20, [x3, #272]   // -1000.0
    fcmgt v3.2d, v20.2d, v1.2d   // -1000.0
    bic v4.16b, v4.16b, v3.16b
    bic v2.16b, v2.16b, v3.16b
    fcmgt v1.2d, v1.2d, v26.2d   // 18.714973875
    fdiv v3.2d, v25.2d, v4.2d   // 1.0
    fsub v5.2d, v4.2d, v3.2d
    fsub v6.2d, v5.2d, v4.2d
    fadd v7.2d, v3.2d, v6.2d
    fsub v6.2d, v5.2d, v6.2d
    fsub v6.2d, v4.2d, v6.2d
    fsub v6.2d, v6.2d, v7.2d
    fadd v7.2d, v4.2d, v3.2d
    fsub v8.2d, v7.2d, v4.2d
    fsub v9.2d, v7.2d, v8.2d
    fsub v9.2d, v4.2d, v9.2d
    mov v10.16b, v25.16b
    fmls v10.2d, v4.2d, v3.2d
    fmls v10.2d, v2.2d, v3.2d
    fmul v4.2d, v3.2d, v10.2d
    fsub v3.2d, v3.2d, v8.2d
    fadd v3.2d, v9.2d, v3.2d
    fdiv v8.2d, v25.2d, v7.2d   // 1.0
    mov v9.16b, v25.16b
    fmls v9.2d, v7.2d, v8.2d
    fsub v7.2d, v2.2d, v4.2d
    fadd v2.2d, v2.2d, v4.2d
    fadd v4.2d, v6.2d, v7.2d
    fadd v2.2d, v3.2d, v2.2d
    fmls v9.2d, v2.2d, v8.2d
    fmul v2.2d, v5.2d, v8.2d
    mov v3.16b, v2.16b
    fmls v3.2d, v5.2d, v8.2d
    fmls v3.2d, v4.2d, v8.2d
    fmls v3.2d, v2.2d, v9.2d
    fsub v2.2d, v2.2d, v3.2d
    fcmeq v3.2d, v2.2d, v2.2d
    ldr q21, [x3, #288]   // nan
    eor v3.16b, v3.16b, v21.16b   // nan
    orr v1.16b, v1.16b, v3.16b
    bsl v1.16b, v25.16b, v2.16b
    fcmeq v2.2d, v0.2d, v0.2d
    and v0.16b, v0.16b, v22.16b   // -0.0
    eor v0.16b, v1.16b, v0.16b
    eor v1.16b, v2.16b, v21.16b   // nan
    orr v0.16b, v1.16b, v0.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

// erf: below 2.5, 1 - 1/p^16 with p a polynomial in two floats; above, 1 - exp(p).
    .globl _pk_m_erf_f8
    .p2align 4
_pk_m_erf_f8:
    M_enter M_k_erf_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    ldp q21, q20, [x3, #160]
    ldr q19, [x3, #192]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.r facge, 2, v24.2d, 0   // |x| <= 2.5, all of them?
    and v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2d.u fabs, 2, 0
    M2d.c 4, 256   // -1.1439398957586285e-08
    M2d.k fmla, 4, 2, v28.d[1]   // 5.435081826716212e-09
    M2d.c 6, 272   // 3.860236356493129e-06
    M2d.k fmla, 6, 2, v30.d[1]   // 3.417987836115362e-06
    M2d.c 8, 288   // 0.00010608629225975795
    M2d.k fmla, 8, 2, v30.d[0]   // -3.3094030727499475e-05
    M2d.c 10, 304   // -1.8429182730039983e-06
    M2d.k fmla, 10, 2, v29.d[0]   // 2.945514529987332e-07
    M2d.v fmul, 12, 2, 2
    M2d.v fmla, 6, 12, 10
    M2d.c 10, 320   // 0.00014901497191455447
    M2d.k fmla, 10, 2, v31.d[1]   // 0.00023232531552130762
    M2d.v fmla, 10, 12, 8
    M2d.c 8, 336   // 1.6698787561812504e-08
    M2d.k fmla, 8, 2, v28.d[0]   // 1.2154423626808892e-08
    M2d.c 14, 352   // -1.808044474288849e-09
    M2d.k fmla, 14, 2, v27.d[0]   // 4.5076474625988416e-10
    M2d.v fmla, 4, 12, 14
    M2d.v fmul, 14, 12, 12
    M2d.v fmla, 10, 14, 6
    M2d.c 6, 368   // 1.3890005578658372e-07
    M2d.k fmla, 6, 2, v29.d[1]   // -9.808074602255194e-08
    M2d.v fmla, 6, 12, 8
    M2d.v fmla, 6, 14, 4
    M2d.c 4, 384   // -1.1622382201109994e-12
    M2d.k fmla, 4, 2, v26.d[0]   // 7.151909970790897e-14
    M2d.c 8, 400   // -8.499973178354613e-11
    M2d.k fmla, 8, 2, v27.d[1]   // 1.1864742308215853e-11
    M2d.v fmla, 8, 12, 4
    M2d.k fmla, 8, 14, v26.d[1]   // -2.083271002525222e-15
    M2d.v fmul, 4, 14, 14
    M2d.v fmla, 10, 4, 6
    M2d.v fmul, 4, 4, 4
    M2d.v fmla, 10, 4, 8
    M2d.k fmul, 4, 2, v31.d[0]   // 0.04227553175878469
    M2d.v fmul, 6, 2, 10
    M2d.m 8, 6
    M2d.v fmls, 8, 2, 10
    M2d.r fadd, 10, v22.2d, 6   // 0.00928779583922756
    M2d.r fsub, 14, v22.2d, 10   // 0.00928779583922756
    M2d.v fadd, 6, 6, 14
    M2d.r fadd, 6, v19.2d, 6   // 7.928755946396111e-19
    M2d.v fsub, 6, 6, 8
    M2d.r fadd, 8, v21.2d, 4   // 0.07052369794346953
    M2d.v fmul, 14, 12, 10
    M2d.m 16, 14
    M2d.v fmls, 16, 12, 10
    M2d.v fmls, 16, 12, 6
    M2d.r fsub, 6, v21.2d, 8   // 0.07052369794346953
    M2d.v fadd, 6, 4, 6
    ldr q18, [x3, #208]   // 9.58466280707921e-19
    M2d.r fadd, 6, v18.2d, 6   // 9.58466280707921e-19
    M2d.k fmls, 4, 2, v31.d[0]   // 0.04227553175878469
    M2d.k fmls, 4, 2, v25.d[0]   // 1.3785226620501015e-19
    M2d.v fsub, 4, 6, 4
    M2d.v fadd, 6, 8, 14
    M2d.v fsub, 8, 8, 6
    M2d.v fadd, 8, 14, 8
    M2d.v fadd, 4, 4, 8
    M2d.v fsub, 4, 4, 16
    M2d.v fmul, 8, 2, 6
    M2d.m 10, 8
    M2d.v fmls, 10, 2, 6
    M2d.v fmls, 10, 2, 4
    M2d.r fadd, 4, v23.2d, 8   // 1.0
    M2d.v fmul, 6, 4, 4
    M2d.r fsub, 12, v23.2d, 4   // 1.0
    M2d.v fadd, 8, 8, 12
    M2d.v fsub, 8, 8, 10
    M2d.v fmul, 10, 6, 6
    M2d.m 12, 6
    M2d.v fmls, 12, 4, 4
    M2d.v fadd, 4, 4, 4
    M2d.v fmls, 12, 8, 4
    M2d.v fmul, 4, 10, 10
    M2d.v fadd, 8, 6, 6
    M2d.m 14, 10
    M2d.v fmls, 14, 6, 6
    M2d.v fmla, 14, 12, 8
    M2d.v fmul, 6, 4, 4
    M2d.v fadd, 8, 10, 10
    M2d.m 12, 4
    M2d.v fmls, 12, 10, 10
    M2d.v fmla, 12, 14, 8
    M2d.r fdiv, 8, v23.2d, 6   // 1.0
    M2d.m 10, 6
    M2d.v fmls, 10, 4, 4
    M2d.v fadd, 4, 4, 4
    M2d.v fmla, 10, 12, 4
    M2d.mk 4, v23
    M2d.v fmls, 4, 6, 8
    M2d.v fmla, 4, 10, 8
    M2d.v fmul, 4, 8, 4
    M2d.k fadd, 6, 8, v20.2d   // -1.0
    M2d.v fsub, 10, 6, 8
    M2d.v fsub, 12, 6, 10
    M2d.v fsub, 8, 8, 12
    M2d.r fsub, 10, v20.2d, 10   // -1.0
    M2d.v fadd, 8, 8, 10
    M2d.v fadd, 4, 4, 8
    M2d.v fadd, 4, 6, 4
    M2d.u fneg, 4, 4
    M2d.k fmul, 6, 2, v25.d[1]   // 1.1283791670955126
    ldr q18, [x3, #224]   // 1e-08
    M2d.r fcmgt, 2, v18.2d, 2   // 1e-08
    M2d.bv bsl, 2, 6, 4
    ldr q18, [x3, #240]   // -0.0
    M2d.bk bit, 2, 0, v18.16b   // -0.0
    stp q2, q3, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fabs v1.2d, v0.2d
    fcmge v2.2d, v24.2d, v1.2d   // 2.5
    mov v3.16b, v2.16b
    ldr q17, [x3, #304]   // -1.8429182730039983e-06
    ldr q18, [x3, #416]   // 6.539731269664908e-05
    bsl v3.16b, v17.16b, v18.16b
    fmul v4.2d, v1.2d, v1.2d
    mov v5.16b, v2.16b
    ldr q17, [x3, #368]   // 1.3890005578658372e-07
    ldr q18, [x3, #432]   // -3.3416341273172017e-06
    bsl v5.16b, v17.16b, v18.16b
    mov v6.16b, v2.16b
    ldr q17, [x3, #448]   // 3.417987836115362e-06
    ldr q18, [x3, #464]   // -0.00035510650974283887
    bsl v6.16b, v17.16b, v18.16b
    mov v7.16b, v2.16b
    ldr q17, [x3, #480]   // -9.808074602255194e-08
    ldr q18, [x3, #496]   // 1.5172726600085885e-06
    bsl v7.16b, v17.16b, v18.16b
    fmla v5.2d, v1.2d, v7.2d
    mov v7.16b, v2.16b
    ldr q17, [x3, #512]   // 2.945514529987332e-07
    ldr q18, [x3, #528]   // -2.5150233958797245e-06
    bsl v7.16b, v17.16b, v18.16b
    fmla v3.2d, v1.2d, v7.2d
    mov v7.16b, v2.16b
    ldr q17, [x3, #272]   // 3.860236356493129e-06
    ldr q18, [x3, #544]   // 0.0012107360979583689
    bsl v7.16b, v17.16b, v18.16b
    fmla v7.2d, v1.2d, v6.2d
    fmla v7.2d, v4.2d, v3.2d
    mov v3.16b, v2.16b
    ldr q17, [x3, #560]   // 0.00023232531552130762
    ldr q18, [x3, #576]   // 0.018201913952633132
    bsl v3.16b, v17.16b, v18.16b
    mov v6.16b, v2.16b
    ldr q17, [x3, #592]   // -3.3094030727499475e-05
    ldr q18, [x3, #608]   // -0.0026055669125799987
    bsl v6.16b, v17.16b, v18.16b
    mov v8.16b, v2.16b
    ldr q17, [x3, #320]   // 0.00014901497191455447
    ldr q18, [x3, #624]   // -0.1021557155453466
    bsl v8.16b, v17.16b, v18.16b
    fmla v8.2d, v1.2d, v3.2d
    mov v3.16b, v2.16b
    ldr q17, [x3, #256]   // -1.1439398957586285e-08
    ldr q18, [x3, #640]   // -1.3807453423550331e-08
    bsl v3.16b, v17.16b, v18.16b
    mov v9.16b, v2.16b
    ldr q17, [x3, #656]   // 4.5076474625988416e-10
    ldr q18, [x3, #672]   // 1.5736955593319456e-11
    bsl v9.16b, v17.16b, v18.16b
    mov v10.16b, v2.16b
    ldr q17, [x3, #288]   // 0.00010608629225975795
    ldr q18, [x3, #688]   // 0.0012528232024360932
    bsl v10.16b, v17.16b, v18.16b
    fmla v10.2d, v1.2d, v6.2d
    fmla v8.2d, v4.2d, v10.2d
    mov v6.16b, v2.16b
    ldr q17, [x3, #704]   // 1.2154423626808892e-08
    ldr q18, [x3, #720]   // 8.525705726469103e-08
    bsl v6.16b, v17.16b, v18.16b
    mov v10.16b, v2.16b
    ldr q17, [x3, #736]   // 1.1864742308215853e-11
    ldr q18, [x3, #752]   // 5.029618322872873e-14
    bsl v10.16b, v17.16b, v18.16b
    mov v11.16b, v2.16b
    ldr q17, [x3, #768]   // 5.435081826716212e-09
    ldr q18, [x3, #784]   // 1.7981678530321593e-09
    bsl v11.16b, v17.16b, v18.16b
    fmla v3.2d, v1.2d, v11.2d
    mov v11.16b, v2.16b
    ldr q17, [x3, #336]   // 1.6698787561812504e-08
    ldr q18, [x3, #800]   // -4.1604480581013034e-07
    bsl v11.16b, v17.16b, v18.16b
    fmla v11.2d, v1.2d, v6.2d
    fmla v5.2d, v4.2d, v11.2d
    mov v6.16b, v2.16b
    ldr q17, [x3, #816]   // 7.151909970790897e-14
    ldr q18, [x3, #832]   // 3.847193332817048e-17
    bsl v6.16b, v17.16b, v18.16b
    mov v11.16b, v2.16b
    ldr q17, [x3, #352]   // -1.808044474288849e-09
    ldr q18, [x3, #848]   // -1.8846585580402037e-10
    bsl v11.16b, v17.16b, v18.16b
    fmla v11.2d, v1.2d, v9.2d
    fmla v3.2d, v4.2d, v11.2d
    mov v9.16b, v2.16b
    ldr q17, [x3, #384]   // -1.1622382201109994e-12
    ldr q18, [x3, #864]   // -1.749316241455644e-15
    bsl v9.16b, v17.16b, v18.16b
    fmla v9.2d, v1.2d, v6.2d
    mov v6.16b, v2.16b
    ldr q17, [x3, #880]   // -2.083271002525222e-15
    ldr q18, [x3, #896]   // -4.024015130752622e-19
    bsl v6.16b, v17.16b, v18.16b
    fmul v11.2d, v4.2d, v4.2d
    fmla v8.2d, v11.2d, v7.2d
    fmla v5.2d, v11.2d, v3.2d
    mov v3.16b, v2.16b
    ldr q17, [x3, #400]   // -8.499973178354613e-11
    ldr q18, [x3, #912]   // -1.0252214668514632e-12
    bsl v3.16b, v17.16b, v18.16b
    fmla v3.2d, v1.2d, v10.2d
    fmla v3.2d, v4.2d, v9.2d
    fmla v3.2d, v11.2d, v6.2d
    fmul v6.2d, v11.2d, v11.2d
    fmla v8.2d, v6.2d, v5.2d
    fmul v5.2d, v6.2d, v6.2d
    fmla v8.2d, v5.2d, v3.2d
    mov v3.16b, v2.16b
    ldr q17, [x3, #928]   // 0.04227553175878469
    ldr q18, [x3, #944]   // -1.1282926061803962
    bsl v3.16b, v17.16b, v18.16b
    fmul v5.2d, v1.2d, v8.2d
    mov v6.16b, v5.16b
    fmls v6.2d, v1.2d, v8.2d
    mov v7.16b, v2.16b
    ldr q17, [x3, #960]   // -0.6369104438364175
    bsl v7.16b, v22.16b, v17.16b
    ldr q18, [x3, #240]   // -0.0
    and v0.16b, v0.16b, v18.16b   // -0.0
    fmul v8.2d, v1.2d, v3.2d
    mov v9.16b, v8.16b
    fmls v9.2d, v1.2d, v3.2d
    mov v3.16b, v2.16b
    ldr q17, [x3, #208]   // 9.58466280707921e-19
    ldr q18, [x3, #976]   // -5.532970751449011e-22
    bsl v3.16b, v17.16b, v18.16b
    mov v10.16b, v2.16b
    ldr q17, [x3, #992]   // -1.2261313785184805e-05
    bsl v10.16b, v21.16b, v17.16b
    fadd v11.2d, v7.2d, v5.2d
    fsub v7.2d, v7.2d, v11.2d
    fadd v5.2d, v5.2d, v7.2d
    mov v7.16b, v2.16b
    ldr q18, [x3, #1008]   // 1.3785226620501015e-19
    ldr q17, [x3, #1024]   // -6.2970338860411e-17
    bsl v7.16b, v18.16b, v17.16b
    fmls v9.2d, v1.2d, v7.2d
    fadd v7.2d, v10.2d, v8.2d
    fsub v10.2d, v10.2d, v7.2d
    fadd v8.2d, v8.2d, v10.2d
    fadd v3.2d, v3.2d, v8.2d
    fsub v3.2d, v3.2d, v9.2d
    fmul v8.2d, v4.2d, v11.2d
    mov v9.16b, v8.16b
    fmls v9.2d, v4.2d, v11.2d
    fadd v10.2d, v7.2d, v8.2d
    fsub v7.2d, v7.2d, v10.2d
    fadd v7.2d, v8.2d, v7.2d
    fadd v3.2d, v3.2d, v7.2d
    mov v7.16b, v2.16b
    ldr q18, [x3, #1040]   // -2.4249477526539433e-17
    bsl v7.16b, v19.16b, v18.16b
    fadd v5.2d, v7.2d, v5.2d
    fsub v5.2d, v5.2d, v6.2d
    fmls v9.2d, v4.2d, v5.2d
    fsub v3.2d, v3.2d, v9.2d
    fadd v4.2d, v10.2d, v3.2d
    ldr q17, [x3, #1056]   // 1.4426950408889634
    fmul v4.2d, v4.2d, v17.2d   // 1.4426950408889634
    frintn v4.2d, v4.2d
    ldr q18, [x3, #1072]   // -0.693147180559663
    fmul v5.2d, v4.2d, v18.2d   // -0.693147180559663
    fadd v6.2d, v10.2d, v5.2d
    ldr q17, [x3, #1088]   // -2.8235290563031577e-13
    fmul v7.2d, v4.2d, v17.2d   // -2.8235290563031577e-13
    fcvtzs v4.2d, v4.2d
    fsub v8.2d, v6.2d, v10.2d
    fsub v5.2d, v5.2d, v8.2d
    fsub v8.2d, v6.2d, v8.2d
    fsub v8.2d, v10.2d, v8.2d
    fadd v5.2d, v8.2d, v5.2d
    fadd v5.2d, v3.2d, v5.2d
    fadd v8.2d, v6.2d, v7.2d
    fsub v9.2d, v8.2d, v6.2d
    fsub v7.2d, v7.2d, v9.2d
    fsub v9.2d, v8.2d, v9.2d
    fsub v6.2d, v6.2d, v9.2d
    fadd v6.2d, v6.2d, v7.2d
    fadd v5.2d, v5.2d, v6.2d
    fadd v6.2d, v8.2d, v5.2d
    fsub v7.2d, v8.2d, v6.2d
    fadd v5.2d, v5.2d, v7.2d
    ldr q18, [x3, #1104]   // 2.7557249672502357e-06
    ldr q7, [x3, #1120]   // 2.480149739898198e-05
    fmla v7.2d, v6.2d, v18.2d   // 2.7557249672502357e-06
    ldr q17, [x3, #1136]   // 0.008333333333323714
    ldr q8, [x3, #1152]   // 0.04166666666654095
    fmla v8.2d, v6.2d, v17.2d   // 0.008333333333323714
    ldr q18, [x3, #1168]   // 0.16666666666666674
    ldr q9, [x3, #1184]   // 0.500000000000001
    fmla v9.2d, v6.2d, v18.2d   // 0.16666666666666674
    fmul v11.2d, v6.2d, v6.2d
    fmla v9.2d, v11.2d, v8.2d
    ldr q17, [x3, #1200]   // 0.0001984126988090698
    ldr q8, [x3, #1216]   // 0.001388888893997713
    fmla v8.2d, v6.2d, v17.2d   // 0.0001984126988090698
    fmla v8.2d, v11.2d, v7.2d
    fmul v7.2d, v11.2d, v11.2d
    fmla v9.2d, v7.2d, v8.2d
    fmul v7.2d, v7.2d, v7.2d
    ldr q18, [x3, #1232]   // 2.5106968342095042e-08
    ldr q8, [x3, #1248]   // 2.7628616677027065e-07
    fmla v8.2d, v6.2d, v18.2d   // 2.5106968342095042e-08
    fmla v9.2d, v7.2d, v8.2d
    fadd v7.2d, v6.2d, v6.2d
    mov v8.16b, v11.16b
    fmls v8.2d, v6.2d, v6.2d
    fmls v8.2d, v5.2d, v7.2d
    fmul v7.2d, v11.2d, v9.2d
    mov v12.16b, v7.16b
    fmls v12.2d, v11.2d, v9.2d
    fmla v12.2d, v9.2d, v8.2d
    fadd v8.2d, v23.2d, v6.2d   // 1.0
    fsub v9.2d, v23.2d, v8.2d   // 1.0
    fadd v6.2d, v6.2d, v9.2d
    fadd v5.2d, v5.2d, v6.2d
    fmul v6.2d, v1.2d, v10.2d
    fadd v9.2d, v8.2d, v7.2d
    fsub v8.2d, v8.2d, v9.2d
    fadd v7.2d, v7.2d, v8.2d
    fadd v5.2d, v5.2d, v7.2d
    fsub v5.2d, v5.2d, v12.2d
    fadd v5.2d, v9.2d, v5.2d
    fadd v7.2d, v23.2d, v6.2d   // 1.0
    sshr v8.2d, v4.2d, #1
    sub v4.2d, v4.2d, v8.2d
    ldr q17, [x3, #1264]   // 1023
    add v8.2d, v8.2d, v17.2d   // 1023
    add v4.2d, v17.2d, v4.2d   // 1023
    shl v8.2d, v8.2d, #52
    fmul v5.2d, v5.2d, v8.2d
    shl v4.2d, v4.2d, #52
    fmul v4.2d, v5.2d, v4.2d
    fmul v5.2d, v7.2d, v7.2d
    mov v8.16b, v6.16b
    fmls v8.2d, v1.2d, v10.2d
    fmls v8.2d, v1.2d, v3.2d
    ldr q18, [x3, #1280]   // -1000.0
    fcmgt v3.2d, v18.2d, v10.2d   // -1000.0
    bic v3.16b, v4.16b, v3.16b
    fmul v4.2d, v5.2d, v5.2d
    fsub v9.2d, v23.2d, v7.2d   // 1.0
    fadd v6.2d, v6.2d, v9.2d
    fsub v6.2d, v6.2d, v8.2d
    fadd v8.2d, v7.2d, v7.2d
    mov v9.16b, v5.16b
    fmls v9.2d, v7.2d, v7.2d
    fmls v9.2d, v6.2d, v8.2d
    fadd v6.2d, v4.2d, v4.2d
    fmul v7.2d, v4.2d, v4.2d
    mov v8.16b, v4.16b
    fmls v8.2d, v5.2d, v5.2d
    mov v10.16b, v7.16b
    fmls v10.2d, v4.2d, v4.2d
    fadd v4.2d, v5.2d, v5.2d
    fmla v8.2d, v9.2d, v4.2d
    fmla v10.2d, v8.2d, v6.2d
    fadd v4.2d, v7.2d, v7.2d
    fmul v5.2d, v7.2d, v7.2d
    mov v6.16b, v5.16b
    fmls v6.2d, v7.2d, v7.2d
    fmla v6.2d, v10.2d, v4.2d
    fdiv v4.2d, v23.2d, v5.2d   // 1.0
    bit v3.16b, v4.16b, v2.16b
    mov v7.16b, v23.16b
    fmls v7.2d, v5.2d, v4.2d
    fmla v7.2d, v6.2d, v4.2d
    fmul v4.2d, v4.2d, v7.2d
    and v2.16b, v2.16b, v4.16b
    fadd v4.2d, v3.2d, v20.2d   // -1.0
    fsub v5.2d, v4.2d, v3.2d
    fsub v6.2d, v20.2d, v5.2d   // -1.0
    fsub v5.2d, v4.2d, v5.2d
    fsub v3.2d, v3.2d, v5.2d
    fadd v3.2d, v3.2d, v6.2d
    fadd v2.2d, v2.2d, v3.2d
    fadd v2.2d, v4.2d, v2.2d
    fneg v2.2d, v2.2d
    ldr q17, [x3, #224]   // 1e-08
    fcmgt v3.2d, v17.2d, v1.2d   // 1e-08
    ldr q18, [x3, #1296]   // 6.0
    fcmge v4.2d, v1.2d, v18.2d   // 6.0
    fmul v1.2d, v1.2d, v25.d[1]   // 1.1283791670955126
    bsl v3.16b, v1.16b, v2.16b
    bsl v4.16b, v23.16b, v3.16b
    eor v0.16b, v4.16b, v0.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_exp2_f8
    .p2align 4
_pk_m_exp2_f8:
    M_enter M_k_exp2_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    subs x2, x2, #8
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4d.r facge, 4, v28.2d, 0   // |x| <= 1021, all of them?
    and v4.16b, v4.16b, v5.16b
    and v6.16b, v6.16b, v7.16b
    and v4.16b, v4.16b, v6.16b
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, 5f
    M4d.k fadd, 4, 0, v27.2d   // 6755399441055744.0
    M4d.k fsub, 8, 4, v27.2d   // 6755399441055744.0
    M4d.v fsub, 0, 0, 8
    M4d.mk 8, v26
    M4d.k fmla, 8, 0, v31.d[0]   // 0.055504108664820466
    M4d.mk 12, v24
    M4d.k fmla, 12, 0, v30.d[0]   // 1.5252733535175847e-05
    M4d.v fmul, 16, 0, 0
    M4d.c 20, 128   // 1.3215438725113276e-06
    M4d.k fmla, 20, 0, v30.d[1]   // 1.0178192609217605e-07
    M4d.v fmla, 12, 16, 20
    M4d.mk 20, v25
    M4d.k fmla, 20, 0, v31.d[1]   // 0.001333355814670499
    M4d.v fmla, 8, 16, 20
    M4d.v fmul, 16, 16, 16
    M4d.v fmla, 8, 16, 12
    M4d.v fmul, 12, 16, 16
    M4d.c 16, 144   // 7.0731645980857074e-09
    M4d.k fmla, 16, 0, v29.d[0]   // 4.4343590829265295e-10
    M4d.v fmla, 8, 12, 16
    M4d.c 12, 160   // 0.6931471805599453
    M4d.v fmla, 12, 0, 8
    M4d.c 8, 176   // 1.0
    M4d.v fmla, 8, 0, 12
    M4d.i shl, 0, 4, 52
    M4d.v add, 0, 8, 0
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
2:  subs x2, x2, #8
    b.hs 1b
7:  M_rest f8, 8
    M_leave
5:  sub x10, x1, #64   // the long way, a vector at a time
    mov x12, #4
6:  ldr q0, [x10], #16
    frintn v1.2d, v0.2d
    fsub v2.2d, v0.2d, v1.2d
    mov v3.16b, v25.16b
    fmla v3.2d, v2.2d, v31.d[1]   // 0.001333355814670499
    ldr q4, [x3, #128]   // 1.3215438725113276e-06
    fmla v4.2d, v2.2d, v30.d[1]   // 1.0178192609217605e-07
    fmul v5.2d, v2.2d, v2.2d
    mov v6.16b, v26.16b
    fmla v6.2d, v2.2d, v31.d[0]   // 0.055504108664820466
    fmla v6.2d, v5.2d, v3.2d
    mov v3.16b, v24.16b
    fmla v3.2d, v2.2d, v30.d[0]   // 1.5252733535175847e-05
    fmla v3.2d, v5.2d, v4.2d
    fmul v4.2d, v5.2d, v5.2d
    fmla v6.2d, v4.2d, v3.2d
    fmul v3.2d, v4.2d, v4.2d
    fcvtzs v1.2d, v1.2d
    ldr q4, [x3, #144]   // 7.0731645980857074e-09
    fmla v4.2d, v2.2d, v29.d[0]   // 4.4343590829265295e-10
    fmla v6.2d, v3.2d, v4.2d
    sshr v3.2d, v1.2d, #1
    sub v1.2d, v1.2d, v3.2d
    ldr q22, [x3, #192]   // 1023
    add v3.2d, v3.2d, v22.2d   // 1023
    ldr q4, [x3, #160]   // 0.6931471805599453
    fmla v4.2d, v2.2d, v6.2d
    ldr q5, [x3, #176]   // 1.0
    fmla v5.2d, v2.2d, v4.2d
    shl v2.2d, v3.2d, #52
    add v1.2d, v22.2d, v1.2d   // 1023
    fmul v2.2d, v5.2d, v2.2d
    shl v1.2d, v1.2d, #52
    fmul v1.2d, v2.2d, v1.2d
    ldr q23, [x3, #208]   // 1024.0
    fcmge v2.2d, v0.2d, v23.2d   // 1024.0
    ldr q22, [x3, #224]   // inf
    bsl v2.16b, v22.16b, v1.16b
    ldr q23, [x3, #240]   // -2000.0
    fcmgt v0.2d, v23.2d, v0.2d   // -2000.0
    bic v0.16b, v2.16b, v0.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_expm1_f8
    .p2align 4
_pk_m_expm1_f8:
    M_enter M_k_expm1_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    ldp q21, q20, [x3, #160]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.r facge, 2, v26.2d, 0   // |x| <= 36.7, all of them?
    and v2.16b, v2.16b, v3.16b
    smin v3.4s, v0.4s, v1.4s
    ldr q4, [x3, #240]
    cmeq v3.4s, v3.4s, v4.4s   // and no -0.0: its bits are the lowest whole number
    bic v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2d.k fmul, 2, 0, v31.d[1]   // 1.4426950408889634
    M2d.r fadd, 2, v24.2d, 2   // 6755399441055744.0
    M2d.k fsub, 4, 2, v24.2d   // 6755399441055744.0
    M2d.k fmls, 0, 4, v30.d[0]   // 0.693147180559663
    M2d.k fmul, 4, 4, v30.d[1]   // -2.8235290563031577e-13
    M2d.i shl, 2, 2, 52
    M2d.v fadd, 6, 0, 4
    M2d.v fsub, 8, 6, 0
    M2d.v fsub, 4, 4, 8
    M2d.v fsub, 8, 6, 8
    M2d.v fsub, 0, 0, 8
    M2d.v fadd, 0, 0, 4
    M2d.mk 4, v21
    M2d.k fmla, 4, 6, v29.d[0]   // 0.008333333333333347
    M2d.k fmul, 8, 6, v31.d[0]   // 0.16666666666666666
    M2d.c 10, 192   // 2.480158735605815e-05
    M2d.k fmla, 10, 6, v28.d[0]   // 2.7557318923860444e-06
    M2d.v fmul, 12, 6, 6
    M2d.m 14, 8
    M2d.k fmls, 14, 6, v31.d[0]   // 0.16666666666666666
    M2d.k fmls, 14, 0, v31.d[0]   // 0.16666666666666666
    M2d.r fadd, 16, v23.2d, 8   // 0.5
    M2d.r fsub, 18, v23.2d, 16   // 0.5
    M2d.v fadd, 8, 8, 18
    M2d.v fsub, 8, 8, 14
    M2d.mk 14, v20
    M2d.k fmla, 14, 6, v29.d[1]   // 0.00019841269841480719
    M2d.v fmla, 4, 12, 14
    M2d.c 14, 208   // 2.7557248009021353e-07
    M2d.k fmla, 14, 6, v28.d[1]   // 2.5052300237826445e-08
    M2d.v fmla, 10, 12, 14
    M2d.v fmul, 14, 6, 16
    M2d.m 18, 14
    M2d.v fmls, 18, 6, 16
    M2d.v fmls, 18, 6, 8
    M2d.v fmls, 18, 0, 16
    M2d.r fadd, 8, v25.2d, 14   // 1.0
    M2d.v fmul, 16, 12, 12
    M2d.v fmla, 4, 16, 10
    M2d.r fsub, 10, v25.2d, 8   // 1.0
    M2d.v fadd, 10, 14, 10
    M2d.v fsub, 10, 10, 18
    M2d.v fmul, 14, 16, 16
    M2d.c 18, 224   // 2.092255183563157e-09
    M2d.k fmla, 18, 6, v27.d[0]   // 1.602472219709932e-10
    M2d.v fmla, 4, 14, 18
    M2d.v fmul, 14, 6, 8
    M2d.m 18, 14
    M2d.v fmls, 18, 6, 8
    M2d.v fmls, 18, 6, 10
    M2d.v fmls, 18, 0, 8
    M2d.r fadd, 8, v25.2d, 14   // 1.0
    M2d.m 10, 12
    M2d.v fmls, 10, 6, 6
    M2d.v fadd, 6, 6, 6
    M2d.v fmls, 10, 0, 6
    M2d.v fmul, 0, 16, 4
    M2d.r fsub, 6, v25.2d, 8   // 1.0
    M2d.v fadd, 6, 14, 6
    M2d.v fsub, 6, 6, 18
    M2d.v fadd, 14, 8, 0
    M2d.v fsub, 8, 8, 14
    M2d.v add, 14, 14, 2
    M2d.v fadd, 8, 0, 8
    M2d.v fadd, 6, 6, 8
    M2d.v fmls, 0, 16, 4
    M2d.v fmls, 16, 12, 12
    M2d.v fadd, 8, 12, 12
    M2d.v fmla, 16, 10, 8
    M2d.v fmla, 0, 16, 4
    M2d.v fsub, 0, 6, 0
    M2d.r add, 2, v25.2d, 2   // 1.0
    M2d.v fmul, 0, 0, 2
    M2d.k fadd, 2, 14, v22.2d   // -1.0
    M2d.v fsub, 4, 2, 14
    M2d.v fsub, 6, 2, 4
    M2d.v fsub, 6, 14, 6
    M2d.r fsub, 4, v22.2d, 4   // -1.0
    M2d.v fadd, 4, 6, 4
    M2d.v fadd, 0, 0, 4
    M2d.v fadd, 0, 2, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fmul v1.2d, v0.2d, v31.d[1]   // 1.4426950408889634
    frintn v1.2d, v1.2d
    ldr q18, [x3, #256]   // -0.693147180559663
    fmul v2.2d, v1.2d, v18.2d   // -0.693147180559663
    fadd v3.2d, v0.2d, v2.2d
    fsub v4.2d, v3.2d, v0.2d
    fsub v5.2d, v3.2d, v4.2d
    fsub v5.2d, v0.2d, v5.2d
    fsub v2.2d, v2.2d, v4.2d
    fadd v2.2d, v5.2d, v2.2d
    fmul v4.2d, v1.2d, v30.d[1]   // -2.8235290563031577e-13
    fadd v5.2d, v3.2d, v4.2d
    fsub v6.2d, v5.2d, v3.2d
    fsub v7.2d, v5.2d, v6.2d
    fsub v3.2d, v3.2d, v7.2d
    fsub v4.2d, v4.2d, v6.2d
    fadd v3.2d, v3.2d, v4.2d
    fadd v2.2d, v2.2d, v3.2d
    fmul v3.2d, v5.2d, v5.2d
    fadd v4.2d, v5.2d, v5.2d
    mov v6.16b, v3.16b
    fmls v6.2d, v5.2d, v5.2d
    fmls v6.2d, v2.2d, v4.2d
    fmul v4.2d, v3.2d, v3.2d
    fadd v7.2d, v3.2d, v3.2d
    mov v8.16b, v4.16b
    fmls v8.2d, v3.2d, v3.2d
    fmla v8.2d, v6.2d, v7.2d
    fmul v6.2d, v4.2d, v4.2d
    mov v7.16b, v21.16b
    fmla v7.2d, v5.2d, v29.d[0]   // 0.008333333333333347
    mov v9.16b, v20.16b
    fmla v9.2d, v5.2d, v29.d[1]   // 0.00019841269841480719
    fmla v7.2d, v3.2d, v9.2d
    ldr q9, [x3, #192]   // 2.480158735605815e-05
    fmla v9.2d, v5.2d, v28.d[0]   // 2.7557318923860444e-06
    ldr q10, [x3, #208]   // 2.7557248009021353e-07
    fmla v10.2d, v5.2d, v28.d[1]   // 2.5052300237826445e-08
    fmla v9.2d, v3.2d, v10.2d
    fmla v7.2d, v4.2d, v9.2d
    ldr q3, [x3, #224]   // 2.092255183563157e-09
    fmla v3.2d, v5.2d, v27.d[0]   // 1.602472219709932e-10
    fmla v7.2d, v6.2d, v3.2d
    fmul v3.2d, v5.2d, v31.d[0]   // 0.16666666666666666
    mov v6.16b, v3.16b
    fmls v6.2d, v5.2d, v31.d[0]   // 0.16666666666666666
    fmls v6.2d, v2.2d, v31.d[0]   // 0.16666666666666666
    fadd v9.2d, v23.2d, v3.2d   // 0.5
    fsub v10.2d, v23.2d, v9.2d   // 0.5
    fadd v3.2d, v3.2d, v10.2d
    fsub v3.2d, v3.2d, v6.2d
    fmul v6.2d, v5.2d, v9.2d
    mov v10.16b, v6.16b
    fmls v10.2d, v5.2d, v9.2d
    fmls v10.2d, v5.2d, v3.2d
    fmls v10.2d, v2.2d, v9.2d
    fadd v3.2d, v25.2d, v6.2d   // 1.0
    fsub v9.2d, v25.2d, v3.2d   // 1.0
    fadd v6.2d, v6.2d, v9.2d
    fsub v6.2d, v6.2d, v10.2d
    fmul v9.2d, v5.2d, v3.2d
    mov v10.16b, v9.16b
    fmls v10.2d, v5.2d, v3.2d
    fmls v10.2d, v5.2d, v6.2d
    fmls v10.2d, v2.2d, v3.2d
    fadd v2.2d, v25.2d, v9.2d   // 1.0
    fsub v3.2d, v25.2d, v2.2d   // 1.0
    fadd v3.2d, v9.2d, v3.2d
    fsub v3.2d, v3.2d, v10.2d
    fmul v5.2d, v4.2d, v7.2d
    mov v6.16b, v5.16b
    fmls v6.2d, v4.2d, v7.2d
    fmla v6.2d, v8.2d, v7.2d
    fadd v4.2d, v2.2d, v5.2d
    fsub v2.2d, v2.2d, v4.2d
    fadd v2.2d, v5.2d, v2.2d
    fadd v2.2d, v3.2d, v2.2d
    fsub v2.2d, v2.2d, v6.2d
    fcvtzs v1.2d, v1.2d
    ldr q19, [x3, #272]   // -1000.0
    fcmgt v3.2d, v19.2d, v0.2d   // -1000.0
    sshr v5.2d, v1.2d, #1
    ldr q18, [x3, #288]   // 1023
    add v6.2d, v5.2d, v18.2d   // 1023
    shl v6.2d, v6.2d, #52
    fmul v4.2d, v4.2d, v6.2d
    sub v1.2d, v1.2d, v5.2d
    add v1.2d, v18.2d, v1.2d   // 1023
    shl v1.2d, v1.2d, #52
    fmul v4.2d, v4.2d, v1.2d
    bic v4.16b, v4.16b, v3.16b
    fmul v2.2d, v2.2d, v6.2d
    fmul v1.2d, v1.2d, v2.2d
    bic v1.16b, v1.16b, v3.16b
    fadd v2.2d, v4.2d, v22.2d   // -1.0
    fsub v3.2d, v2.2d, v4.2d
    fsub v5.2d, v2.2d, v3.2d
    fsub v4.2d, v4.2d, v5.2d
    fsub v3.2d, v22.2d, v3.2d   // -1.0
    fadd v3.2d, v4.2d, v3.2d
    fadd v1.2d, v1.2d, v3.2d
    fadd v1.2d, v2.2d, v1.2d
    ldr q19, [x3, #304]   // 709.782712893384
    fcmgt v2.2d, v0.2d, v19.2d   // 709.782712893384
    ldr q18, [x3, #320]   // inf
    bsl v2.16b, v18.16b, v1.16b
    ldr q19, [x3, #336]   // -36.7368005696771
    fcmgt v1.2d, v19.2d, v0.2d   // -36.7368005696771
    bsl v1.16b, v22.16b, v2.16b
    ldr q18, [x3, #352]   // -0.0
    cmeq v2.2d, v0.2d, v18.2d   // -0.0
    bsl v2.16b, v0.16b, v1.16b
    mov v0.16b, v2.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_log2_f8
    .p2align 4
_pk_m_log2_f8:
    M_enter M_k_log2_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldr q27, [x3, #64]
    ldp q24, q26, [x3, #64]
    ldp q25, q23, [x3, #96]
    ldp q22, q21, [x3, #128]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.k sub, 2, 0, v28.2d   // an ordinary number over 0, all of them?
    umax v2.4s, v2.4s, v3.4s
    ushr v2.2d, v2.2d, #32   // the upper half tells
    umaxv s2, v2.4s
    fmov w9, s2
    movz w10, #0x7fe0, lsl #16
    cmp w9, w10
    b.hs 5f
    M2d.k sub, 2, 0, v26.2d   // 0.75
    M2d.bk and, 2, 2, v25.16b   // -inf
    M2d.v sub, 0, 0, 2
    M2d.i scvtf, 2, 2, 52
    M2d.k fadd, 4, 0, v24.2d   // 1.0
    M2d.r fdiv, 6, v24.2d, 4   // 1.0
    M2d.k fsub, 8, 0, v24.2d   // 1.0
    M2d.k fsub, 10, 4, v24.2d   // 1.0
    M2d.v fsub, 0, 0, 10
    M2d.v fmul, 10, 8, 6
    M2d.v fmul, 12, 10, 10
    M2d.mk 14, v24
    M2d.v fmls, 14, 4, 6
    M2d.v fmls, 14, 0, 6
    M2d.m 0, 10
    M2d.v fmls, 0, 8, 6
    M2d.v fmls, 0, 10, 14
    M2d.mk 4, v22
    M2d.k fmla, 4, 12, v30.d[0]   // 0.32059774779444955
    M2d.mk 6, v23
    M2d.k fmla, 6, 12, v31.d[1]   // 0.5770780162997059
    M2d.v fmul, 8, 12, 12
    M2d.v fmla, 6, 8, 4
    M2d.v fmul, 4, 10, 12
    M2d.mk 14, v21
    M2d.k fmla, 14, 12, v30.d[1]   // 0.22007686931522777
    M2d.k fmla, 14, 8, v29.d[0]   // 0.22119417504560815
    M2d.v fmul, 8, 8, 8
    M2d.v fmla, 6, 8, 14
    M2d.v fmul, 4, 6, 4
    M2d.k fmul, 6, 10, v31.d[0]   // 2.8853900817779268
    M2d.m 8, 6
    M2d.k fmls, 8, 10, v31.d[0]   // 2.8853900817779268
    M2d.k fmla, 8, 0, v31.d[0]   // 2.8853900817779268
    M2d.k fmls, 8, 10, v29.d[1]   // 6.056160499551674e-18
    M2d.v fadd, 0, 2, 6
    M2d.v fsub, 10, 0, 2
    M2d.v fsub, 6, 6, 10
    M2d.v fsub, 10, 0, 10
    M2d.v fsub, 2, 2, 10
    M2d.v fadd, 2, 2, 6
    M2d.v fsub, 2, 2, 8
    M2d.v fadd, 6, 0, 4
    M2d.v fsub, 8, 6, 0
    M2d.v fsub, 4, 4, 8
    M2d.v fsub, 8, 6, 8
    M2d.v fsub, 0, 0, 8
    M2d.v fadd, 0, 0, 4
    M2d.v fadd, 0, 2, 0
    M2d.v fadd, 0, 6, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fcmgt v1.2d, v28.2d, v0.2d   // 2.2250738585072014e-308
    ldr q19, [x3, #160]   // 1.8446744073709552e+19
    fmul v2.2d, v0.2d, v19.2d   // 1.8446744073709552e+19
    bif v2.16b, v0.16b, v1.16b
    ldr q20, [x3, #176]   // 1.3333333333333333
    fmul v3.2d, v2.2d, v20.2d   // 1.3333333333333333
    ushr v3.2d, v3.2d, #52
    ldr q19, [x3, #192]   // 2047
    and v3.16b, v3.16b, v19.16b   // 2047
    ldr q20, [x3, #208]   // 1023
    sub v3.2d, v3.2d, v20.2d   // 1023
    shl v4.2d, v3.2d, #52
    sub v2.2d, v2.2d, v4.2d
    fadd v4.2d, v2.2d, v24.2d   // 1.0
    fdiv v5.2d, v24.2d, v4.2d   // 1.0
    fsub v6.2d, v2.2d, v24.2d   // 1.0
    ldr q19, [x3, #224]   // 64
    sub v7.2d, v3.2d, v19.2d   // 64
    bsl v1.16b, v7.16b, v3.16b
    scvtf v1.2d, v1.2d
    fmul v3.2d, v6.2d, v5.2d
    mov v7.16b, v3.16b
    fmls v7.2d, v6.2d, v5.2d
    fsub v6.2d, v4.2d, v24.2d   // 1.0
    fsub v2.2d, v2.2d, v6.2d
    mov v6.16b, v24.16b
    fmls v6.2d, v4.2d, v5.2d
    fmls v6.2d, v2.2d, v5.2d
    fmls v7.2d, v3.2d, v6.2d
    fmul v2.2d, v3.2d, v3.2d
    mov v4.16b, v22.16b
    fmla v4.2d, v2.2d, v30.d[0]   // 0.32059774779444955
    mov v5.16b, v23.16b
    fmla v5.2d, v2.2d, v31.d[1]   // 0.5770780162997059
    fmul v6.2d, v2.2d, v2.2d
    fmla v5.2d, v6.2d, v4.2d
    mov v4.16b, v21.16b
    fmla v4.2d, v2.2d, v30.d[1]   // 0.22007686931522777
    fmla v4.2d, v6.2d, v29.d[0]   // 0.22119417504560815
    fmul v6.2d, v6.2d, v6.2d
    fmla v5.2d, v6.2d, v4.2d
    fmul v2.2d, v3.2d, v2.2d
    fmul v2.2d, v5.2d, v2.2d
    fmul v4.2d, v3.2d, v31.d[0]   // 2.8853900817779268
    mov v5.16b, v4.16b
    fmls v5.2d, v3.2d, v31.d[0]   // 2.8853900817779268
    fmla v5.2d, v7.2d, v31.d[0]   // 2.8853900817779268
    fmls v5.2d, v3.2d, v29.d[1]   // 6.056160499551674e-18
    fadd v3.2d, v1.2d, v4.2d
    fadd v6.2d, v3.2d, v2.2d
    fsub v7.2d, v6.2d, v3.2d
    fsub v2.2d, v2.2d, v7.2d
    fsub v7.2d, v6.2d, v7.2d
    fsub v7.2d, v3.2d, v7.2d
    fadd v2.2d, v7.2d, v2.2d
    fsub v7.2d, v3.2d, v1.2d
    fsub v4.2d, v4.2d, v7.2d
    fsub v3.2d, v3.2d, v7.2d
    fsub v1.2d, v1.2d, v3.2d
    fadd v1.2d, v1.2d, v4.2d
    fsub v1.2d, v1.2d, v5.2d
    fadd v1.2d, v1.2d, v2.2d
    fadd v1.2d, v6.2d, v1.2d
    ldr q20, [x3, #240]   // inf
    fcmeq v2.2d, v0.2d, v20.2d   // inf
    bsl v2.16b, v20.16b, v1.16b
    fcmlt v1.2d, v0.2d, #0.0
    fcmeq v3.2d, v0.2d, v0.2d
    ldr q19, [x3, #256]   // nan
    eor v3.16b, v3.16b, v19.16b   // nan
    orr v1.16b, v1.16b, v3.16b
    ldr q20, [x3, #272]   // nan
    bsl v1.16b, v20.16b, v2.16b
    fcmeq v0.2d, v0.2d, #0.0
    bsl v0.16b, v25.16b, v1.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_log10_f8
    .p2align 4
_pk_m_log10_f8:
    M_enter M_k_log10_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q23, q25, [x3, #80]
    ldp q24, q22, [x3, #112]
    ldp q21, q20, [x3, #144]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.k sub, 2, 0, v27.2d   // an ordinary number over 0, all of them?
    umax v2.4s, v2.4s, v3.4s
    ushr v2.2d, v2.2d, #32   // the upper half tells
    umaxv s2, v2.4s
    fmov w9, s2
    movz w10, #0x7fe0, lsl #16
    cmp w9, w10
    b.hs 5f
    M2d.k sub, 2, 0, v25.2d   // 0.75
    M2d.bk and, 2, 2, v24.16b   // -inf
    M2d.v sub, 0, 0, 2
    M2d.i scvtf, 2, 2, 52
    M2d.k fadd, 4, 0, v23.2d   // 1.0
    M2d.k fsub, 6, 0, v23.2d   // 1.0
    M2d.r fdiv, 8, v23.2d, 4   // 1.0
    M2d.v fmul, 10, 6, 8
    M2d.m 12, 10
    M2d.v fmls, 12, 6, 8
    M2d.k fsub, 6, 4, v23.2d   // 1.0
    M2d.v fsub, 0, 0, 6
    M2d.mk 6, v23
    M2d.v fmls, 6, 4, 8
    M2d.v fmls, 6, 0, 8
    M2d.v fmls, 12, 10, 6
    M2d.v fmul, 0, 10, 10
    M2d.mk 4, v22
    M2d.k fmla, 4, 0, v30.d[0]   // 0.1737177927454605
    M2d.v fmul, 6, 0, 0
    M2d.mk 8, v21
    M2d.k fmla, 8, 0, v30.d[1]   // 0.09650955035715275
    M2d.v fmla, 4, 6, 8
    M2d.mk 8, v20
    M2d.k fmla, 8, 0, v29.d[0]   // 0.06625722782820834
    M2d.k fmla, 8, 6, v29.d[1]   // 0.06653725819576758
    M2d.v fmul, 6, 6, 6
    M2d.v fmla, 4, 6, 8
    M2d.v fmul, 0, 10, 0
    M2d.v fmul, 0, 4, 0
    M2d.k fmul, 4, 10, v31.d[0]   // 0.8685889638065036
    M2d.k fmul, 6, 2, v31.d[1]   // 0.3010299956639812
    M2d.m 8, 6
    M2d.k fmls, 8, 2, v31.d[1]   // 0.3010299956639812
    M2d.k fmls, 8, 2, v28.d[0]   // -2.8037281277851704e-18
    M2d.v fadd, 2, 6, 4
    M2d.v fsub, 6, 6, 2
    M2d.v fadd, 6, 4, 6
    M2d.v fsub, 6, 6, 8
    M2d.k fmls, 4, 10, v31.d[0]   // 0.8685889638065036
    M2d.k fmla, 4, 12, v31.d[0]   // 0.8685889638065036
    M2d.k fmls, 4, 10, v28.d[1]   // 1.1430059694096389e-17
    M2d.v fsub, 4, 6, 4
    M2d.v fadd, 6, 2, 0
    M2d.v fsub, 2, 2, 6
    M2d.v fadd, 0, 0, 2
    M2d.v fadd, 0, 4, 0
    M2d.v fadd, 0, 6, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fcmgt v1.2d, v27.2d, v0.2d   // 2.2250738585072014e-308
    ldr q18, [x3, #176]   // 1.8446744073709552e+19
    fmul v2.2d, v0.2d, v18.2d   // 1.8446744073709552e+19
    bif v2.16b, v0.16b, v1.16b
    ldr q19, [x3, #192]   // 1.3333333333333333
    fmul v3.2d, v2.2d, v19.2d   // 1.3333333333333333
    ushr v3.2d, v3.2d, #52
    ldr q18, [x3, #208]   // 2047
    and v3.16b, v3.16b, v18.16b   // 2047
    ldr q19, [x3, #224]   // 1023
    sub v3.2d, v3.2d, v19.2d   // 1023
    shl v4.2d, v3.2d, #52
    sub v2.2d, v2.2d, v4.2d
    fadd v4.2d, v2.2d, v23.2d   // 1.0
    fdiv v5.2d, v23.2d, v4.2d   // 1.0
    fsub v6.2d, v2.2d, v23.2d   // 1.0
    ldr q18, [x3, #240]   // 64
    sub v7.2d, v3.2d, v18.2d   // 64
    bsl v1.16b, v7.16b, v3.16b
    scvtf v1.2d, v1.2d
    fmul v3.2d, v6.2d, v5.2d
    mov v7.16b, v3.16b
    fmls v7.2d, v6.2d, v5.2d
    fsub v6.2d, v4.2d, v23.2d   // 1.0
    fsub v2.2d, v2.2d, v6.2d
    mov v6.16b, v23.16b
    fmls v6.2d, v4.2d, v5.2d
    fmls v6.2d, v2.2d, v5.2d
    fmls v7.2d, v3.2d, v6.2d
    fmul v2.2d, v3.2d, v3.2d
    mov v4.16b, v22.16b
    fmla v4.2d, v2.2d, v30.d[0]   // 0.1737177927454605
    mov v5.16b, v21.16b
    fmla v5.2d, v2.2d, v30.d[1]   // 0.09650955035715275
    fmul v6.2d, v2.2d, v2.2d
    fmla v4.2d, v6.2d, v5.2d
    mov v5.16b, v20.16b
    fmla v5.2d, v2.2d, v29.d[0]   // 0.06625722782820834
    fmla v5.2d, v6.2d, v29.d[1]   // 0.06653725819576758
    fmul v6.2d, v6.2d, v6.2d
    fmla v4.2d, v6.2d, v5.2d
    fmul v2.2d, v3.2d, v2.2d
    fmul v2.2d, v4.2d, v2.2d
    fmul v4.2d, v3.2d, v31.d[0]   // 0.8685889638065036
    fmul v5.2d, v1.2d, v31.d[1]   // 0.3010299956639812
    mov v6.16b, v4.16b
    fmls v6.2d, v3.2d, v31.d[0]   // 0.8685889638065036
    fmla v6.2d, v7.2d, v31.d[0]   // 0.8685889638065036
    fmls v6.2d, v3.2d, v28.d[1]   // 1.1430059694096389e-17
    fadd v3.2d, v5.2d, v4.2d
    mov v7.16b, v5.16b
    fmls v7.2d, v1.2d, v31.d[1]   // 0.3010299956639812
    fmls v7.2d, v1.2d, v28.d[0]   // -2.8037281277851704e-18
    fsub v1.2d, v5.2d, v3.2d
    fadd v1.2d, v4.2d, v1.2d
    fsub v1.2d, v1.2d, v7.2d
    fsub v1.2d, v1.2d, v6.2d
    fadd v4.2d, v3.2d, v2.2d
    fsub v3.2d, v3.2d, v4.2d
    fadd v2.2d, v2.2d, v3.2d
    fadd v1.2d, v1.2d, v2.2d
    fadd v1.2d, v4.2d, v1.2d
    fcmeq v2.2d, v0.2d, v0.2d
    ldr q19, [x3, #256]   // nan
    eor v2.16b, v2.16b, v19.16b   // nan
    ldr q18, [x3, #272]   // inf
    fcmeq v3.2d, v0.2d, v18.2d   // inf
    bsl v3.16b, v18.16b, v1.16b
    fcmlt v1.2d, v0.2d, #0.0
    orr v1.16b, v1.16b, v2.16b
    ldr q19, [x3, #288]   // nan
    bsl v1.16b, v19.16b, v3.16b
    fcmeq v0.2d, v0.2d, #0.0
    bsl v0.16b, v24.16b, v1.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_log1p_f8
    .p2align 4
_pk_m_log1p_f8:
    M_enter M_k_log1p_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q23, q27, [x3, #48]
    ldp q26, q25, [x3, #80]
    ldp q24, q22, [x3, #112]
    ldp q21, q20, [x3, #144]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.k fadd, 2, 0, v23.2d
    M2d.k sub, 2, 2, v27.2d   // an ordinary number over 0, all of them?
    umax v2.4s, v2.4s, v3.4s
    ushr v2.2d, v2.2d, #32   // the upper half tells
    umaxv s2, v2.4s
    fmov w9, s2
    movz w10, #0x7f80, lsl #16
    cmp w9, w10
    b.hs 5f
    smin v2.4s, v0.4s, v1.4s
    ldr q3, [x3, #176]
    cmeq v2.4s, v2.4s, v3.4s   // and no -0.0: its bits are the lowest whole number
    umaxv s2, v2.4s
    fmov w9, s2
    cbnz w9, 5f
    M2d.k fadd, 2, 0, v23.2d   // 1.0
    M2d.k sub, 2, 2, v25.2d   // 0.75
    M2d.bk and, 2, 2, v24.16b   // -inf
    M2d.r sub, 4, v23.2d, 2   // 1.0
    M2d.i scvtf, 2, 2, 52
    M2d.k fsub, 6, 4, v23.2d   // 1.0
    M2d.v fmla, 6, 0, 4
    M2d.k fadd, 0, 6, v26.2d   // 2.0
    M2d.r fdiv, 4, v23.2d, 0   // 1.0
    M2d.mk 8, v23
    M2d.v fmls, 8, 0, 4
    M2d.r fsub, 0, v26.2d, 0   // 2.0
    M2d.v fadd, 0, 6, 0
    M2d.v fmls, 8, 0, 4
    M2d.v fmul, 0, 6, 4
    M2d.m 10, 0
    M2d.v fmls, 10, 6, 4
    M2d.v fmls, 10, 0, 8
    M2d.v fmul, 4, 0, 0
    M2d.v fmul, 6, 4, 4
    M2d.mk 8, v22
    M2d.k fmla, 8, 4, v30.d[0]   // 0.3999999999635252
    M2d.mk 12, v21
    M2d.k fmla, 12, 4, v30.d[1]   // 0.222221451983938
    M2d.v fmla, 8, 6, 12
    M2d.mk 12, v20
    M2d.k fmla, 12, 4, v29.d[0]   // 0.15256290510034287
    M2d.v fmul, 4, 0, 4
    M2d.k fmla, 12, 6, v29.d[1]   // 0.15320769885027014
    M2d.v fmul, 6, 6, 6
    M2d.v fmla, 8, 6, 12
    M2d.v fmul, 4, 8, 4
    M2d.v fadd, 0, 0, 0
    M2d.k fmul, 6, 2, v31.d[0]   // 0.6931471805599453
    M2d.m 8, 6
    M2d.k fmls, 8, 2, v31.d[0]   // 0.6931471805599453
    M2d.k fmls, 8, 2, v31.d[1]   // 2.3190468138462996e-17
    M2d.v fadd, 2, 6, 0
    M2d.v fsub, 6, 6, 2
    M2d.v fadd, 0, 0, 6
    M2d.v fsub, 0, 0, 8
    M2d.k fmls, 0, 10, v26.d[0]   // 2.0
    M2d.v fadd, 6, 2, 4
    M2d.v fsub, 2, 2, 6
    M2d.v fadd, 2, 4, 2
    M2d.v fadd, 0, 0, 2
    M2d.v fadd, 0, 6, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fcmgt v1.2d, v27.2d, v0.2d   // 2.2250738585072014e-308
    ldr q18, [x3, #192]   // 1.8446744073709552e+19
    fmul v2.2d, v0.2d, v18.2d   // 1.8446744073709552e+19
    bif v2.16b, v0.16b, v1.16b
    fadd v3.2d, v0.2d, v23.2d   // 1.0
    ldr q19, [x3, #208]   // 1.3333333333333333
    fmul v4.2d, v2.2d, v19.2d   // 1.3333333333333333
    ushr v4.2d, v4.2d, #52
    ldr q18, [x3, #224]   // 2047
    and v4.16b, v4.16b, v18.16b   // 2047
    ldr q19, [x3, #240]   // 1023
    sub v4.2d, v4.2d, v19.2d   // 1023
    ldr q18, [x3, #192]   // 1.8446744073709552e+19
    fmul v5.2d, v3.2d, v18.2d   // 1.8446744073709552e+19
    fcmgt v6.2d, v27.2d, v3.2d   // 2.2250738585072014e-308
    bit v3.16b, v5.16b, v6.16b
    ldr q19, [x3, #208]   // 1.3333333333333333
    fmul v3.2d, v3.2d, v19.2d   // 1.3333333333333333
    ushr v3.2d, v3.2d, #52
    ldr q18, [x3, #224]   // 2047
    and v3.16b, v3.16b, v18.16b   // 2047
    ldr q19, [x3, #240]   // 1023
    sub v3.2d, v3.2d, v19.2d   // 1023
    shl v5.2d, v4.2d, #52
    sub v2.2d, v2.2d, v5.2d
    shl v5.2d, v3.2d, #52
    sub v5.2d, v23.2d, v5.2d   // 1.0
    ldr q18, [x3, #256]   // 64
    sub v7.2d, v4.2d, v18.2d   // 64
    bsl v1.16b, v7.16b, v4.16b
    scvtf v1.2d, v1.2d
    fsub v4.2d, v2.2d, v23.2d   // 1.0
    fsub v7.2d, v5.2d, v23.2d   // 1.0
    fmla v7.2d, v0.2d, v5.2d
    fadd v5.2d, v23.2d, v2.2d   // 1.0
    fdiv v8.2d, v23.2d, v5.2d   // 1.0
    mov v9.16b, v23.16b
    fmls v9.2d, v5.2d, v8.2d
    fsub v5.2d, v5.2d, v23.2d   // 1.0
    fsub v2.2d, v2.2d, v5.2d
    fmls v9.2d, v2.2d, v8.2d
    fadd v2.2d, v7.2d, v26.2d   // 2.0
    fmul v5.2d, v4.2d, v8.2d
    mov v10.16b, v5.16b
    fmls v10.2d, v4.2d, v8.2d
    fmls v10.2d, v5.2d, v9.2d
    fmul v4.2d, v5.2d, v5.2d
    mov v8.16b, v21.16b
    fmla v8.2d, v4.2d, v30.d[1]   // 0.222221451983938
    mov v9.16b, v22.16b
    fmla v9.2d, v4.2d, v30.d[0]   // 0.3999999999635252
    fmul v11.2d, v4.2d, v4.2d
    fmla v9.2d, v11.2d, v8.2d
    sub v8.2d, v3.2d, v18.2d   // 64
    bsl v6.16b, v8.16b, v3.16b
    scvtf v3.2d, v6.2d
    fadd v6.2d, v5.2d, v5.2d
    fmul v5.2d, v5.2d, v4.2d
    mov v8.16b, v20.16b
    fmla v8.2d, v4.2d, v29.d[0]   // 0.15256290510034287
    fmla v8.2d, v11.2d, v29.d[1]   // 0.15320769885027014
    fmul v4.2d, v11.2d, v11.2d
    fmla v9.2d, v4.2d, v8.2d
    fmul v4.2d, v9.2d, v5.2d
    fmul v5.2d, v1.2d, v31.d[0]   // 0.6931471805599453
    fadd v8.2d, v5.2d, v6.2d
    fsub v9.2d, v5.2d, v8.2d
    fadd v6.2d, v6.2d, v9.2d
    fmls v5.2d, v1.2d, v31.d[0]   // 0.6931471805599453
    fmls v5.2d, v1.2d, v31.d[1]   // 2.3190468138462996e-17
    fsub v1.2d, v6.2d, v5.2d
    fmls v1.2d, v10.2d, v26.d[0]   // 2.0
    fadd v5.2d, v8.2d, v4.2d
    fsub v6.2d, v8.2d, v5.2d
    fadd v4.2d, v4.2d, v6.2d
    fadd v1.2d, v1.2d, v4.2d
    fadd v1.2d, v5.2d, v1.2d
    fdiv v4.2d, v23.2d, v2.2d   // 1.0
    fsub v5.2d, v26.2d, v2.2d   // 2.0
    mov v6.16b, v23.16b
    fmls v6.2d, v2.2d, v4.2d
    fadd v2.2d, v7.2d, v5.2d
    fmls v6.2d, v2.2d, v4.2d
    fmul v2.2d, v7.2d, v4.2d
    mov v5.16b, v2.16b
    fmls v5.2d, v7.2d, v4.2d
    fmls v5.2d, v2.2d, v6.2d
    fmul v4.2d, v3.2d, v31.d[0]   // 0.6931471805599453
    fmul v6.2d, v2.2d, v2.2d
    mov v7.16b, v22.16b
    fmla v7.2d, v6.2d, v30.d[0]   // 0.3999999999635252
    ldr q19, [x3, #272]   // inf
    fcmeq v8.2d, v0.2d, v19.2d   // inf
    bsl v8.16b, v19.16b, v1.16b
    fmul v1.2d, v6.2d, v6.2d
    mov v9.16b, v20.16b
    fmla v9.2d, v6.2d, v29.d[0]   // 0.15256290510034287
    fmla v9.2d, v1.2d, v29.d[1]   // 0.15320769885027014
    fmul v10.2d, v1.2d, v1.2d
    fmul v11.2d, v2.2d, v6.2d
    fadd v2.2d, v2.2d, v2.2d
    mov v12.16b, v21.16b
    fmla v12.2d, v6.2d, v30.d[1]   // 0.222221451983938
    fmla v7.2d, v1.2d, v12.2d
    fmla v7.2d, v10.2d, v9.2d
    fmul v1.2d, v7.2d, v11.2d
    ldr q18, [x3, #288]   // -1.0
    fcmgt v6.2d, v18.2d, v0.2d   // -1.0
    mov v7.16b, v4.16b
    fmls v7.2d, v3.2d, v31.d[0]   // 0.6931471805599453
    fmls v7.2d, v3.2d, v31.d[1]   // 2.3190468138462996e-17
    fcmeq v3.2d, v0.2d, #0.0
    fcmlt v9.2d, v0.2d, #0.0
    fadd v10.2d, v4.2d, v2.2d
    fsub v4.2d, v4.2d, v10.2d
    fadd v2.2d, v2.2d, v4.2d
    fsub v2.2d, v2.2d, v7.2d
    fmls v2.2d, v5.2d, v26.d[0]   // 2.0
    fcmeq v4.2d, v0.2d, v0.2d
    ldr q19, [x3, #304]   // nan
    eor v4.16b, v4.16b, v19.16b   // nan
    orr v5.16b, v9.16b, v4.16b
    orr v4.16b, v4.16b, v6.16b
    ldr q18, [x3, #320]   // nan
    bsl v5.16b, v18.16b, v8.16b
    bsl v3.16b, v24.16b, v5.16b
    fadd v5.2d, v10.2d, v1.2d
    fsub v6.2d, v10.2d, v5.2d
    fadd v1.2d, v1.2d, v6.2d
    fadd v1.2d, v2.2d, v1.2d
    fadd v1.2d, v5.2d, v1.2d
    ldr q19, [x3, #336]   // 1e+307
    fcmge v2.2d, v19.2d, v0.2d   // 1e+307
    bsl v2.16b, v1.16b, v3.16b
    bsl v4.16b, v18.16b, v2.16b
    ldr q18, [x3, #352]   // -0.0
    cmeq v1.2d, v0.2d, v18.2d   // -0.0
    ldr q19, [x3, #288]   // -1.0
    fcmeq v2.2d, v0.2d, v19.2d   // -1.0
    bsl v2.16b, v24.16b, v4.16b
    bsl v1.16b, v0.16b, v2.16b
    mov v0.16b, v1.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_tan_f8
    .p2align 4
_pk_m_tan_f8:
    M_enter M_k_tan_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    ldp q16, q21, [x3, #144]
    ldp q20, q19, [x3, #176]
    ldp q18, q17, [x3, #208]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.r facge, 2, v26.2d, 0   // |x| <= 14.9999, all of them?
    and v2.16b, v2.16b, v3.16b
    smin v3.4s, v0.4s, v1.4s
    ldr q4, [x3, #240]
    cmeq v3.4s, v3.4s, v4.4s   // and no -0.0: its bits are the lowest whole number
    bic v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2d.k fmul, 2, 0, v30.d[0]   // 0.6366197723675814
    M2d.r fadd, 2, v25.2d, 2   // 6755399441055744.0
    M2d.k fsub, 4, 2, v25.2d   // 6755399441055744.0
    M2d.k fmls, 0, 4, v30.d[1]   // 1.5707963267948966
    M2d.k fmul, 4, 4, v29.d[0]   // -6.123233995736766e-17
    M2d.v fadd, 6, 0, 4
    M2d.k fmul, 8, 6, v31.d[0]   // 0.5
    M2d.v fsub, 0, 0, 6
    M2d.v fmul, 6, 8, 8
    M2d.v fadd, 0, 4, 0
    M2d.mk 4, v19
    M2d.k fmla, 4, 6, v28.d[1]   // 0.0014607815024027845
    M2d.v fmul, 10, 6, 6
    M2d.mk 12, v21
    M2d.k fmla, 12, 6, v29.d[1]   // 0.05396825399517273
    M2d.mk 14, v20
    M2d.k fmla, 14, 6, v28.d[0]   // 0.008863268409563113
    M2d.v fmla, 12, 10, 14
    M2d.mk 14, v18
    M2d.k fmla, 14, 6, v27.d[0]   // 0.00032450988266392763
    M2d.v fmla, 4, 10, 14
    M2d.v fmul, 10, 10, 10
    M2d.v fmla, 12, 10, 4
    M2d.mk 4, v17
    M2d.v fmla, 4, 6, 12
    M2d.k fmul, 0, 0, v31.d[0]   // 0.5
    M2d.v fadd, 10, 8, 8
    M2d.v fmul, 12, 8, 6
    M2d.m 14, 6
    M2d.v fmls, 14, 8, 8
    M2d.v fmls, 14, 0, 10
    M2d.m 10, 12
    M2d.v fmls, 10, 8, 6
    M2d.v fmla, 10, 8, 14
    M2d.v fmls, 10, 0, 6
    M2d.v fmul, 6, 4, 12
    M2d.v fadd, 14, 8, 6
    M2d.v fsub, 8, 8, 14
    M2d.v fadd, 8, 6, 8
    M2d.v fmls, 6, 4, 12
    M2d.v fmla, 6, 4, 10
    M2d.v fadd, 0, 0, 8
    M2d.v fsub, 0, 0, 6
    M2d.bk and, 2, 2, v23.16b   // 1
    M2d.v fmul, 4, 14, 14
    M2d.r cmeq, 2, v23.2d, 2   // 1
    M2d.r fadd, 6, v24.2d, 4   // -1.0
    M2d.v fadd, 8, 14, 14
    M2d.m 10, 4
    M2d.v fmls, 10, 14, 14
    M2d.v fmls, 10, 0, 8
    M2d.k fmul, 8, 14, v31.d[1]   // -2.0
    M2d.u fneg, 12, 6
    M2d.r fsub, 14, v24.2d, 6   // -1.0
    M2d.v fadd, 4, 4, 14
    M2d.v fsub, 4, 4, 10
    M2d.bv bit, 6, 8, 2
    M2d.bv bit, 8, 12, 2
    M2d.k fmul, 0, 0, v31.d[1]   // -2.0
    M2d.r fdiv, 10, v16.2d, 6   // 1.0
    M2d.mk 12, v16
    M2d.v fmls, 12, 6, 10
    M2d.v fmul, 6, 8, 10
    M2d.m 14, 6
    M2d.v fmls, 14, 8, 10
    M2d.u fneg, 8, 4
    M2d.bv bif, 8, 0, 2
    M2d.bv bsl, 2, 0, 4
    M2d.v fmls, 12, 2, 10
    M2d.v fmls, 14, 8, 10
    M2d.v fmls, 14, 6, 12
    M2d.v fsub, 0, 6, 14
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
    adrp x11, M_pi_f8@PAGE
    add x11, x11, M_pi_f8@PAGEOFF
6:  ldr q0, [x10], #16
    ldr q1, [x3, #256]
    facgt v1.2d, v1.2d, v0.2d   // |x| < 15, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 13f
    fmul v1.2d, v0.2d, v30.d[0]   // 0.6366197723675814
    frintn v1.2d, v1.2d
    fmul v2.2d, v1.2d, v29.d[0]   // -6.123233995736766e-17
    mov v3.16b, v0.16b
    fmls v3.2d, v1.2d, v30.d[1]   // 1.5707963267948966
    fadd v4.2d, v3.2d, v2.2d
    fmul v5.2d, v4.2d, v31.d[0]   // 0.5
    fsub v3.2d, v3.2d, v4.2d
    fadd v2.2d, v2.2d, v3.2d
    fmul v3.2d, v5.2d, v5.2d
    mov v4.16b, v21.16b
    fmla v4.2d, v3.2d, v29.d[1]   // 0.05396825399517273
    mov v6.16b, v18.16b
    fmla v6.2d, v3.2d, v27.d[0]   // 0.00032450988266392763
    mov v7.16b, v20.16b
    fmla v7.2d, v3.2d, v28.d[0]   // 0.008863268409563113
    fmul v8.2d, v3.2d, v3.2d
    fmla v4.2d, v8.2d, v7.2d
    mov v7.16b, v19.16b
    fmla v7.2d, v3.2d, v28.d[1]   // 0.0014607815024027845
    fmla v7.2d, v8.2d, v6.2d
    fmul v6.2d, v8.2d, v8.2d
    fmla v4.2d, v6.2d, v7.2d
    mov v6.16b, v17.16b
    fmla v6.2d, v3.2d, v4.2d
    fadd v4.2d, v5.2d, v5.2d
    fmul v2.2d, v2.2d, v31.d[0]   // 0.5
    mov v7.16b, v3.16b
    fmls v7.2d, v5.2d, v5.2d
    fmls v7.2d, v2.2d, v4.2d
    fmul v4.2d, v5.2d, v3.2d
    fcvtzs v1.2d, v1.2d
    mov v8.16b, v4.16b
    fmls v8.2d, v5.2d, v3.2d
    fmla v8.2d, v5.2d, v7.2d
    fmls v8.2d, v2.2d, v3.2d
    and v1.16b, v1.16b, v23.16b   // 1
    fmul v3.2d, v6.2d, v4.2d
    cmeq v1.2d, v23.2d, v1.2d   // 1
    mov v7.16b, v3.16b
    fmls v7.2d, v6.2d, v4.2d
    fmla v7.2d, v6.2d, v8.2d
    fadd v4.2d, v5.2d, v3.2d
    fsub v5.2d, v5.2d, v4.2d
    fadd v3.2d, v3.2d, v5.2d
    fadd v2.2d, v2.2d, v3.2d
    fsub v2.2d, v2.2d, v7.2d
    fadd v3.2d, v4.2d, v4.2d
    fmul v5.2d, v4.2d, v4.2d
    fadd v6.2d, v24.2d, v5.2d   // -1.0
    mov v7.16b, v5.16b
    fmls v7.2d, v4.2d, v4.2d
    fmls v7.2d, v2.2d, v3.2d
    fmul v3.2d, v4.2d, v31.d[1]   // -2.0
    mov v4.16b, v1.16b
    bsl v4.16b, v3.16b, v6.16b
    fmul v2.2d, v2.2d, v31.d[1]   // -2.0
    fsub v8.2d, v24.2d, v6.2d   // -1.0
    fadd v5.2d, v5.2d, v8.2d
    fsub v5.2d, v5.2d, v7.2d
    fneg v6.2d, v6.2d
    bit v3.16b, v6.16b, v1.16b
    mov v6.16b, v1.16b
    bsl v6.16b, v2.16b, v5.16b
    fneg v5.2d, v5.2d
    bsl v1.16b, v5.16b, v2.16b
    fdiv v2.2d, v16.2d, v4.2d   // 1.0
    fmul v5.2d, v3.2d, v2.2d
    mov v7.16b, v5.16b
    fmls v7.2d, v3.2d, v2.2d
    fmls v7.2d, v1.2d, v2.2d
    mov v1.16b, v16.16b
    fmls v1.2d, v4.2d, v2.2d
    fmls v1.2d, v6.2d, v2.2d
    fmls v7.2d, v5.2d, v1.2d
    fsub v1.2d, v5.2d, v7.2d
    fcmeq v2.2d, v0.2d, #0.0
    bsl v2.16b, v0.16b, v1.16b
    ldr q14, [x3, #272]   // -5e-324
    cmeq v0.2d, v0.2d, v14.2d   // -5e-324
    bic v0.16b, v2.16b, v0.16b
    b 10f
13:
    ldr q1, [x3, #288]
    facgt v1.2d, v1.2d, v0.2d   // |x| < 1e+14, all of them?
    uminv s1, v1.4s
    fmov w9, s1
    cbz w9, 14f
    ldr q14, [x3, #304]   // 3.794549538895973e-08
    fmul v1.2d, v0.2d, v14.2d   // 3.794549538895973e-08
    fcvtzs v1.2d, v1.2d
    scvtf v1.2d, v1.2d
    ldr q15, [x3, #320]   // 16777216.0
    fmul v1.2d, v1.2d, v15.2d   // 16777216.0
    fcmlt v2.2d, v0.2d, #0.0
    ldr q14, [x3, #336]   // -0.5
    ldr q15, [x3, #352]   // 0.5
    bsl v2.16b, v14.16b, v15.16b
    fsub v2.2d, v2.2d, v1.2d
    fmul v3.2d, v0.2d, v30.d[0]   // 0.6366197723675814
    fadd v4.2d, v3.2d, v2.2d
    fsub v5.2d, v4.2d, v3.2d
    fsub v2.2d, v2.2d, v5.2d
    fsub v5.2d, v4.2d, v5.2d
    fsub v5.2d, v3.2d, v5.2d
    fadd v2.2d, v5.2d, v2.2d
    fmls v3.2d, v0.2d, v30.d[0]   // 0.6366197723675814
    ldr q14, [x3, #368]   // -3.935735335036497e-17
    fmls v3.2d, v0.2d, v14.2d   // -3.935735335036497e-17
    fsub v2.2d, v2.2d, v3.2d
    fadd v2.2d, v4.2d, v2.2d
    fcvtzs v2.2d, v2.2d
    scvtf v2.2d, v2.2d
    ldr q15, [x3, #384]   // -1.5707963109016418
    fmul v3.2d, v2.2d, v15.2d   // -1.5707963109016418
    mov v4.16b, v0.16b
    fmla v4.2d, v1.2d, v15.2d   // -1.5707963109016418
    ldr q14, [x3, #400]   // -1.5893254712295857e-08
    fmul v5.2d, v1.2d, v14.2d   // -1.5893254712295857e-08
    fadd v6.2d, v4.2d, v3.2d
    fmul v7.2d, v2.2d, v14.2d   // -1.5893254712295857e-08
    fadd v8.2d, v6.2d, v5.2d
    fsub v4.2d, v4.2d, v6.2d
    fadd v3.2d, v3.2d, v4.2d
    ldr q15, [x3, #416]   // -6.123233932053594e-17
    fmul v4.2d, v1.2d, v15.2d   // -6.123233932053594e-17
    fadd v1.2d, v1.2d, v2.2d
    ldr q14, [x3, #432]   // -6.36831716351095e-25
    fmul v1.2d, v1.2d, v14.2d   // -6.36831716351095e-25
    fsub v9.2d, v8.2d, v6.2d
    fsub v5.2d, v5.2d, v9.2d
    fsub v9.2d, v8.2d, v9.2d
    fsub v6.2d, v6.2d, v9.2d
    fadd v5.2d, v6.2d, v5.2d
    fadd v3.2d, v3.2d, v5.2d
    fadd v5.2d, v8.2d, v7.2d
    fadd v6.2d, v5.2d, v4.2d
    fsub v9.2d, v5.2d, v8.2d
    fsub v7.2d, v7.2d, v9.2d
    fsub v9.2d, v5.2d, v9.2d
    fsub v8.2d, v8.2d, v9.2d
    fadd v7.2d, v8.2d, v7.2d
    fadd v3.2d, v3.2d, v7.2d
    fmul v7.2d, v2.2d, v15.2d   // -6.123233932053594e-17
    fadd v8.2d, v6.2d, v7.2d
    fsub v9.2d, v6.2d, v5.2d
    fsub v4.2d, v4.2d, v9.2d
    fsub v9.2d, v6.2d, v9.2d
    fsub v5.2d, v5.2d, v9.2d
    fadd v4.2d, v5.2d, v4.2d
    fadd v3.2d, v3.2d, v4.2d
    fadd v4.2d, v8.2d, v1.2d
    fsub v5.2d, v8.2d, v6.2d
    fsub v7.2d, v7.2d, v5.2d
    fsub v5.2d, v8.2d, v5.2d
    fsub v5.2d, v6.2d, v5.2d
    fadd v5.2d, v5.2d, v7.2d
    fadd v3.2d, v3.2d, v5.2d
    fsub v5.2d, v8.2d, v4.2d
    fadd v1.2d, v1.2d, v5.2d
    fadd v1.2d, v3.2d, v1.2d
    fmul v3.2d, v4.2d, v31.d[0]   // 0.5
    fmul v4.2d, v3.2d, v3.2d
    fmul v5.2d, v4.2d, v4.2d
    mov v6.16b, v21.16b
    fmla v6.2d, v4.2d, v29.d[1]   // 0.05396825399517273
    mov v7.16b, v19.16b
    fmla v7.2d, v4.2d, v28.d[1]   // 0.0014607815024027845
    mov v8.16b, v20.16b
    fmla v8.2d, v4.2d, v28.d[0]   // 0.008863268409563113
    fmla v6.2d, v5.2d, v8.2d
    fmul v1.2d, v1.2d, v31.d[0]   // 0.5
    mov v8.16b, v18.16b
    fmla v8.2d, v4.2d, v27.d[0]   // 0.00032450988266392763
    fmla v7.2d, v5.2d, v8.2d
    fmul v5.2d, v5.2d, v5.2d
    fmla v6.2d, v5.2d, v7.2d
    mov v5.16b, v17.16b
    fmla v5.2d, v4.2d, v6.2d
    fcvtzs v2.2d, v2.2d
    fmul v6.2d, v3.2d, v4.2d
    and v2.16b, v2.16b, v23.16b   // 1
    mov v7.16b, v4.16b
    fmls v7.2d, v3.2d, v3.2d
    fmul v8.2d, v5.2d, v6.2d
    fadd v9.2d, v3.2d, v3.2d
    fmls v7.2d, v1.2d, v9.2d
    cmeq v2.2d, v23.2d, v2.2d   // 1
    mov v9.16b, v6.16b
    fmls v9.2d, v3.2d, v4.2d
    fmla v9.2d, v3.2d, v7.2d
    fmls v9.2d, v1.2d, v4.2d
    mov v4.16b, v8.16b
    fmls v4.2d, v5.2d, v6.2d
    fmla v4.2d, v5.2d, v9.2d
    fadd v5.2d, v3.2d, v8.2d
    fsub v3.2d, v3.2d, v5.2d
    fadd v3.2d, v8.2d, v3.2d
    fadd v1.2d, v1.2d, v3.2d
    fsub v1.2d, v1.2d, v4.2d
    fmul v3.2d, v5.2d, v5.2d
    mov v4.16b, v3.16b
    fmls v4.2d, v5.2d, v5.2d
    fadd v6.2d, v24.2d, v3.2d   // -1.0
    fmul v7.2d, v5.2d, v31.d[1]   // -2.0
    fadd v5.2d, v5.2d, v5.2d
    fmls v4.2d, v1.2d, v5.2d
    fmul v1.2d, v1.2d, v31.d[1]   // -2.0
    fsub v5.2d, v24.2d, v6.2d   // -1.0
    fadd v3.2d, v3.2d, v5.2d
    fsub v3.2d, v3.2d, v4.2d
    fneg v4.2d, v6.2d
    bit v6.16b, v7.16b, v2.16b
    bit v7.16b, v4.16b, v2.16b
    fdiv v4.2d, v16.2d, v6.2d   // 1.0
    mov v5.16b, v16.16b
    fmls v5.2d, v6.2d, v4.2d
    fmul v6.2d, v7.2d, v4.2d
    mov v8.16b, v6.16b
    fmls v8.2d, v7.2d, v4.2d
    fneg v7.2d, v3.2d
    bit v3.16b, v1.16b, v2.16b
    bsl v2.16b, v7.16b, v1.16b
    fmls v5.2d, v3.2d, v4.2d
    fmls v8.2d, v2.2d, v4.2d
    fmls v8.2d, v6.2d, v5.2d
    fsub v1.2d, v6.2d, v8.2d
    fcmeq v2.2d, v0.2d, #0.0
    bsl v2.16b, v0.16b, v1.16b
    ldr q15, [x3, #272]   // -5e-324
    cmeq v0.2d, v0.2d, v15.2d   // -5e-324
    bic v0.16b, v2.16b, v0.16b
    b 10f
14:
    ushr v1.2d, v0.2d, #52
    ldr q14, [x3, #448]   // 2047
    and v1.16b, v1.16b, v14.16b   // 2047
    ldr q15, [x3, #464]   // 1023
    sub v1.2d, v1.2d, v15.2d   // 1023
    ldr q14, [x3, #480]   // 55
    sub v1.2d, v1.2d, v14.2d   // 55
    ldr q15, [x3, #496]   // 645
    cmgt v2.2d, v1.2d, v15.2d   // 645
    ldr q14, [x3, #512]   // nan
    and v2.16b, v2.16b, v14.16b   // nan
    shl v2.2d, v2.2d, #52
    add v2.2d, v0.2d, v2.2d
    sshr v3.2d, v1.2d, #63
    bic v1.16b, v1.16b, v3.16b
    shl v1.2d, v1.2d, #2
    mov x9, v1.d[0]
    add x9, x11, x9, lsl #3
    ld4 {v3.d, v4.d, v5.d, v6.d}[0], [x9]
    mov x9, v1.d[1]
    add x9, x11, x9, lsl #3
    ld4 {v3.d, v4.d, v5.d, v6.d}[1], [x9]
    fmul v7.2d, v2.2d, v3.2d
    mov v8.16b, v7.16b
    fmls v8.2d, v2.2d, v3.2d
    ldr q15, [x3, #528]   // 4.0
    fmul v3.2d, v7.2d, v15.2d   // 4.0
    frintn v3.2d, v3.2d
    ldr q14, [x3, #544]   // 0.25
    fmul v9.2d, v3.2d, v14.2d   // 0.25
    fsub v9.2d, v7.2d, v9.2d
    frintn v7.2d, v7.2d
    fmul v7.2d, v7.2d, v15.2d   // 4.0
    fsub v3.2d, v3.2d, v7.2d
    fcvtzs v3.2d, v3.2d
    fsub v7.2d, v9.2d, v8.2d
    fsub v9.2d, v9.2d, v7.2d
    fsub v8.2d, v9.2d, v8.2d
    fmul v9.2d, v2.2d, v4.2d
    mov v10.16b, v9.16b
    fmls v10.2d, v2.2d, v4.2d
    fsub v4.2d, v8.2d, v10.2d
    fadd v8.2d, v7.2d, v9.2d
    fsub v10.2d, v8.2d, v7.2d
    fsub v9.2d, v9.2d, v10.2d
    fsub v10.2d, v8.2d, v10.2d
    fsub v7.2d, v7.2d, v10.2d
    fadd v7.2d, v7.2d, v9.2d
    fadd v4.2d, v7.2d, v4.2d
    fmul v1.2d, v8.2d, v15.2d   // 4.0
    frintn v1.2d, v1.2d
    fmul v7.2d, v2.2d, v5.2d
    mov v9.16b, v7.16b
    fmls v9.2d, v2.2d, v5.2d
    fmls v9.2d, v2.2d, v6.2d
    fmul v5.2d, v1.2d, v14.2d   // 0.25
    fsub v5.2d, v8.2d, v5.2d
    frintn v6.2d, v8.2d
    fmul v6.2d, v6.2d, v15.2d   // 4.0
    fsub v1.2d, v1.2d, v6.2d
    fcvtzs v1.2d, v1.2d
    add v1.2d, v3.2d, v1.2d
    and v1.16b, v1.16b, v23.16b   // 1
    cmeq v1.2d, v23.2d, v1.2d   // 1
    fadd v3.2d, v4.2d, v5.2d
    fsub v5.2d, v5.2d, v3.2d
    fadd v4.2d, v4.2d, v5.2d
    fsub v4.2d, v4.2d, v9.2d
    fadd v5.2d, v3.2d, v7.2d
    fsub v6.2d, v5.2d, v3.2d
    fsub v7.2d, v7.2d, v6.2d
    fsub v6.2d, v5.2d, v6.2d
    fsub v3.2d, v3.2d, v6.2d
    fadd v3.2d, v3.2d, v7.2d
    fadd v3.2d, v3.2d, v4.2d
    fabs v4.2d, v0.2d
    ldr q15, [x3, #560]   // inf
    fcmeq v4.2d, v4.2d, v15.2d   // inf
    fadd v6.2d, v5.2d, v3.2d
    fsub v5.2d, v5.2d, v6.2d
    fadd v3.2d, v3.2d, v5.2d
    fcmeq v5.2d, v0.2d, v0.2d
    ldr q14, [x3, #576]   // nan
    eor v5.16b, v5.16b, v14.16b   // nan
    orr v4.16b, v4.16b, v5.16b
    fabs v5.2d, v2.2d
    ldr q15, [x3, #592]   // 0.7
    fcmgt v5.2d, v15.2d, v5.2d   // 0.7
    ldr q14, [x3, #608]   // 6.283185307179586
    fmul v7.2d, v6.2d, v14.2d   // 6.283185307179586
    bif v2.16b, v7.16b, v5.16b
    orr v2.16b, v2.16b, v4.16b
    fmls v7.2d, v6.2d, v14.2d   // 6.283185307179586
    fmls v7.2d, v3.2d, v14.2d   // 6.283185307179586
    ldr q15, [x3, #624]   // 2.4492935982947064e-16
    fmls v7.2d, v6.2d, v15.2d   // 2.4492935982947064e-16
    fmul v2.2d, v2.2d, v31.d[0]   // 0.5
    fneg v3.2d, v7.2d
    bic v3.16b, v3.16b, v5.16b
    orr v3.16b, v3.16b, v4.16b
    fmul v3.2d, v3.2d, v31.d[0]   // 0.5
    fmul v4.2d, v2.2d, v2.2d
    mov v5.16b, v20.16b
    fmla v5.2d, v4.2d, v28.d[0]   // 0.008863268409563113
    fmul v6.2d, v4.2d, v4.2d
    mov v7.16b, v18.16b
    fmla v7.2d, v4.2d, v27.d[0]   // 0.00032450988266392763
    mov v8.16b, v21.16b
    fmla v8.2d, v4.2d, v29.d[1]   // 0.05396825399517273
    fmla v8.2d, v6.2d, v5.2d
    mov v5.16b, v19.16b
    fmla v5.2d, v4.2d, v28.d[1]   // 0.0014607815024027845
    fmla v5.2d, v6.2d, v7.2d
    fmul v6.2d, v6.2d, v6.2d
    fmla v8.2d, v6.2d, v5.2d
    mov v5.16b, v17.16b
    fmla v5.2d, v4.2d, v8.2d
    fmul v6.2d, v2.2d, v4.2d
    fadd v7.2d, v2.2d, v2.2d
    mov v8.16b, v4.16b
    fmls v8.2d, v2.2d, v2.2d
    fmls v8.2d, v3.2d, v7.2d
    mov v7.16b, v6.16b
    fmls v7.2d, v2.2d, v4.2d
    fmla v7.2d, v2.2d, v8.2d
    fmls v7.2d, v3.2d, v4.2d
    fmul v4.2d, v5.2d, v6.2d
    mov v8.16b, v4.16b
    fmls v8.2d, v5.2d, v6.2d
    fmla v8.2d, v5.2d, v7.2d
    fadd v5.2d, v2.2d, v4.2d
    fsub v2.2d, v2.2d, v5.2d
    fadd v2.2d, v4.2d, v2.2d
    fadd v2.2d, v3.2d, v2.2d
    fsub v2.2d, v2.2d, v8.2d
    fmul v3.2d, v5.2d, v31.d[1]   // -2.0
    fadd v4.2d, v5.2d, v5.2d
    fmul v6.2d, v5.2d, v5.2d
    mov v7.16b, v6.16b
    fmls v7.2d, v5.2d, v5.2d
    fmls v7.2d, v2.2d, v4.2d
    fmul v2.2d, v2.2d, v31.d[1]   // -2.0
    fadd v4.2d, v24.2d, v6.2d   // -1.0
    mov v5.16b, v1.16b
    bsl v5.16b, v3.16b, v4.16b
    fneg v8.2d, v4.2d
    bit v3.16b, v8.16b, v1.16b
    fsub v4.2d, v24.2d, v4.2d   // -1.0
    fadd v4.2d, v6.2d, v4.2d
    fsub v4.2d, v4.2d, v7.2d
    fdiv v6.2d, v16.2d, v5.2d   // 1.0
    mov v7.16b, v16.16b
    fmls v7.2d, v5.2d, v6.2d
    fneg v5.2d, v4.2d
    bit v4.16b, v2.16b, v1.16b
    bsl v1.16b, v5.16b, v2.16b
    fmls v7.2d, v4.2d, v6.2d
    fmul v2.2d, v3.2d, v6.2d
    mov v4.16b, v2.16b
    fmls v4.2d, v3.2d, v6.2d
    fmls v4.2d, v1.2d, v6.2d
    fmls v4.2d, v2.2d, v7.2d
    fsub v1.2d, v2.2d, v4.2d
    fcmeq v2.2d, v0.2d, #0.0
    bsl v2.16b, v0.16b, v1.16b
    ldr q14, [x3, #272]   // -5e-324
    cmeq v0.2d, v0.2d, v14.2d   // -5e-324
    bic v0.16b, v2.16b, v0.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_asin_f8
    .p2align 4
_pk_m_asin_f8:
    M_enter M_k_asin_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldr q27, [x3, #64]
    ldp q22, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q21, [x3, #128]
    ldr q20, [x3, #160]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.u fabs, 2, 0
    M2d.r fsub, 4, v22.2d, 2   // 1.0
    M2d.k fmul, 4, 4, v28.d[0]   // 0.5
    M2d.r fcmgt, 6, v28.2d, 2   // 0.5
    M2d.v fmul, 8, 0, 0
    M2d.bv bit, 4, 8, 6
    M2d.u fsqrt, 8, 4
    M2d.v fmul, 10, 8, 8
    M2d.v fadd, 12, 4, 10
    M2d.v fsub, 14, 12, 4
    M2d.v fsub, 16, 12, 14
    M2d.v fsub, 14, 10, 14
    M2d.v fsub, 16, 4, 16
    M2d.v fadd, 14, 16, 14
    M2d.v fmls, 10, 8, 8
    M2d.v fsub, 10, 14, 10
    M2d.r fdiv, 14, v22.2d, 8   // 1.0
    M2d.mk 16, v22
    M2d.v fmls, 16, 8, 14
    M2d.v fmul, 8, 14, 16
    M2d.v fmul, 16, 12, 14
    M2d.k fmul, 18, 16, v28.d[0]   // 0.5
    M2d.v fmls, 16, 12, 14
    M2d.v fmls, 16, 10, 14
    M2d.v fmls, 16, 12, 8
    M2d.bv bit, 18, 2, 6
    M2d.k fcmeq, 2, 2, v22.2d   // 1.0
    M2d.bv bic, 8, 18, 2
    M2d.v fmul, 10, 4, 4
    M2d.k fmul, 12, 16, v28.d[0]   // 0.5
    M2d.mk 14, v21
    M2d.k fmla, 14, 4, v31.d[0]   // 0.07500000000378582
    M2d.c 16, 176   // 0.022371761819320483
    M2d.k fmla, 16, 4, v30.d[0]   // 0.017359569912236146
    M2d.mk 18, v20
    M2d.k fmla, 18, 4, v31.d[1]   // 0.030381959280381322
    M2d.v fmla, 14, 10, 18
    M2d.c 18, 192   // 0.013887151845016092
    M2d.k fmla, 18, 4, v30.d[1]   // 0.012153605255773773
    M2d.v fmla, 16, 10, 18
    M2d.u fneg, 12, 12
    M2d.c 18, 208   // 0.006606077476277171
    M2d.k fmla, 18, 4, v29.d[0]   // 0.019290454772679107
    M2d.bv bic, 12, 12, 6
    M2d.bv bic, 2, 12, 2
    M2d.v fmul, 12, 10, 10
    M2d.v fmla, 14, 12, 16
    M2d.v fmul, 12, 12, 12
    M2d.c 16, 224   // -0.015819182433299966
    M2d.k fmla, 16, 4, v29.d[1]   // 0.031615876506539346
    M2d.v fmla, 18, 10, 16
    M2d.v fmla, 14, 12, 18
    M2d.v fmul, 4, 4, 8
    M2d.v fmul, 4, 14, 4
    M2d.r fsub, 10, v26.2d, 8   // 0.7853981633974483
    M2d.r fsub, 12, v26.2d, 10   // 0.7853981633974483
    M2d.v fsub, 12, 12, 8
    M2d.r fadd, 12, v24.2d, 12   // 3.061616997868383e-17
    M2d.v fsub, 2, 12, 2
    M2d.v fsub, 12, 10, 4
    M2d.v fsub, 10, 10, 12
    M2d.v fsub, 10, 10, 4
    M2d.v fadd, 2, 2, 10
    M2d.v fadd, 2, 12, 2
    M2d.v fadd, 4, 8, 4
    M2d.v fadd, 2, 2, 2
    M2d.bv bsl, 6, 4, 2
    M2d.bk and, 0, 0, v23.16b   // -0.0
    M2d.bv eor, 0, 6, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave

    .globl _pk_m_acos_f8
    .p2align 4
_pk_m_acos_f8:
    M_enter M_k_acos_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldr q23, [x3, #128]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.u fabs, 2, 0
    M2d.r fsub, 4, v27.2d, 2   // 1.0
    M2d.k fmul, 4, 4, v28.d[0]   // 0.5
    M2d.v fmul, 6, 0, 0
    M2d.r fcmgt, 8, v28.2d, 2   // 0.5
    M2d.bv bit, 4, 6, 8
    M2d.u fsqrt, 6, 4
    M2d.v fmul, 10, 6, 6
    M2d.r fdiv, 12, v27.2d, 6   // 1.0
    M2d.v fadd, 14, 4, 10
    M2d.v fsub, 16, 14, 4
    M2d.v fmul, 18, 14, 12
    M2d.v fsub, 20, 14, 16
    M2d.v fsub, 20, 4, 20
    M2d.v fsub, 16, 10, 16
    M2d.v fadd, 16, 20, 16
    M2d.v fmls, 10, 6, 6
    M2d.v fsub, 10, 16, 10
    M2d.mk 16, v27
    M2d.v fmls, 16, 6, 12
    M2d.k fmul, 6, 18, v28.d[0]   // 0.5
    M2d.bv bit, 6, 2, 8
    M2d.k fcmeq, 2, 2, v27.2d   // 1.0
    M2d.bv bic, 6, 6, 2
    M2d.v fmls, 18, 14, 12
    M2d.v fmls, 18, 10, 12
    M2d.v fmul, 10, 12, 16
    M2d.v fmls, 18, 14, 10
    M2d.c 10, 144   // 0.013887151845016092
    M2d.k fmla, 10, 4, v30.d[1]   // 0.012153605255773773
    M2d.c 12, 160   // 0.044642856813771024
    M2d.k fmla, 12, 4, v31.d[1]   // 0.030381959280381322
    M2d.v fmul, 14, 4, 4
    M2d.c 16, 176   // 0.022371761819320483
    M2d.k fmla, 16, 4, v30.d[0]   // 0.017359569912236146
    M2d.v fmla, 16, 14, 10
    M2d.c 10, 192   // 0.16666666666664975
    M2d.k fmla, 10, 4, v31.d[0]   // 0.07500000000378582
    M2d.v fmla, 10, 14, 12
    M2d.c 12, 208   // -0.015819182433299966
    M2d.k fmla, 12, 4, v29.d[1]   // 0.031615876506539346
    M2d.v fmul, 20, 14, 14
    M2d.v fmla, 10, 20, 16
    M2d.v fmul, 16, 20, 20
    M2d.k fmul, 18, 18, v28.d[0]   // 0.5
    M2d.c 20, 224   // 0.006606077476277171
    M2d.k fmla, 20, 4, v29.d[0]   // 0.019290454772679107
    M2d.v fmla, 20, 14, 12
    M2d.v fmla, 10, 16, 20
    M2d.v fmul, 4, 4, 6
    M2d.v fmul, 4, 10, 4
    M2d.u fneg, 10, 18
    M2d.bv bic, 10, 10, 8
    M2d.bv bic, 2, 10, 2
    M2d.bk and, 10, 0, v23.16b   // -0.0
    M2d.bv eor, 12, 6, 10
    M2d.bv eor, 10, 4, 10
    M2d.v fadd, 14, 6, 4
    M2d.v fsub, 6, 6, 14
    M2d.v fadd, 4, 4, 6
    M2d.v fadd, 2, 2, 4
    M2d.v fadd, 4, 14, 14
    M2d.v fadd, 6, 12, 10
    M2d.v fsub, 12, 12, 6
    M2d.v fadd, 10, 10, 12
    M2d.v fadd, 2, 2, 2
    M2d.r fsub, 12, v26.2d, 6   // 1.5707963267948966
    M2d.bv bit, 4, 12, 8
    M2d.r fsub, 12, v26.2d, 12   // 1.5707963267948966
    M2d.v fsub, 6, 12, 6
    ldr q22, [x3, #240]   // 6.123233995736766e-17
    M2d.r fadd, 6, v22.2d, 6   // 6.123233995736766e-17
    M2d.v fsub, 6, 6, 10
    M2d.bv bit, 2, 6, 8
    M2d.i fcmlt, 0, 0, 0.0
    M2d.bv bic, 0, 0, 8
    M2d.r fsub, 6, v25.2d, 4   // 3.141592653589793
    M2d.r fsub, 8, v25.2d, 6   // 3.141592653589793
    M2d.v fsub, 8, 8, 4
    M2d.bv bit, 4, 6, 0
    ldr q22, [x3, #256]   // 1.2246467991473532e-16
    M2d.r fadd, 6, v22.2d, 8   // 1.2246467991473532e-16
    M2d.v fsub, 6, 6, 2
    M2d.bv bsl, 0, 6, 2
    M2d.v fadd, 0, 4, 0
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave

    .globl _pk_m_atan_f8
    .p2align 4
_pk_m_atan_f8:
    M_enter M_k_atan_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldr q27, [x3, #64]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.u fabs, 2, 0
    M2d.k fcmgt, 4, 2, v27.2d   // 1.0
    M2d.mk 6, v27
    M2d.bv bit, 6, 2, 4
    M2d.r fdiv, 8, v27.2d, 6   // 1.0
    M2d.mk 10, v27
    M2d.v fmls, 10, 6, 8
    M2d.m 6, 2
    ldr q26, [x3, #80]   // -1.0
    M2d.br bit, 6, v26.16b, 4   // -1.0
    M2d.v fmul, 12, 6, 8
    M2d.m 14, 12
    M2d.v fmls, 14, 6, 8
    M2d.v fmls, 14, 12, 10
    M2d.v fadd, 6, 12, 12
    M2d.v fmul, 8, 12, 12
    M2d.m 10, 8
    M2d.v fmls, 10, 12, 12
    M2d.v fmla, 10, 14, 6
    M2d.v fsub, 6, 8, 10
    M2d.c 16, 96   // -0.00012562064996728687
    M2d.k fmla, 16, 6, v28.d[1]   // 1.0629848419144875e-05
    M2d.c 18, 112   // -0.06666208847787955
    M2d.k fmla, 18, 6, v31.d[1]   // 0.0587946590969581
    M2d.c 20, 128   // -0.09090904427733876
    M2d.k fmla, 20, 6, v31.d[0]   // 0.07692253302962038
    M2d.c 22, 144   // -0.04184857970359251
    M2d.k fmla, 22, 6, v30.d[1]   // 0.03597850050351046
    M2d.v fmul, 24, 6, 6
    M2d.v fmla, 20, 24, 18
    M2d.c 18, 160   // -0.05249142105884484
    M2d.k fmla, 18, 6, v30.d[0]   // 0.0470843011653284
    M2d.v fmla, 18, 24, 22
    M2d.c 22, 176   // -0.0025186561449871336
    M2d.k fmla, 22, 6, v28.d[0]   // 0.0007055766429639341
    M2d.v fmla, 22, 24, 16
    M2d.c 16, 192   // -0.012828133366339903
    M2d.k fmla, 16, 6, v29.d[1]   // 0.006462628990369912
    M2d.v fsub, 8, 8, 6
    M2d.v fsub, 8, 8, 10
    M2d.c 10, 208   // -0.02890023447847403
    M2d.k fmla, 10, 6, v29.d[0]   // 0.02080247999241458
    M2d.v fmla, 10, 24, 16
    M2d.v fmul, 16, 24, 24
    M2d.v fmla, 20, 16, 18
    M2d.v fmla, 10, 16, 22
    M2d.v fmul, 16, 16, 16
    M2d.v fmla, 20, 16, 10
    M2d.c 10, 224   // 0.11111110837689624
    M2d.v fmla, 10, 6, 20
    M2d.c 16, 240   // -0.14285714275626857
    M2d.v fmla, 16, 6, 10
    M2d.c 10, 256   // 0.19999999999797735
    M2d.v fmla, 10, 6, 16
    M2d.c 16, 272   // -0.3333333333333176
    M2d.v fmla, 16, 6, 10
    M2d.v fmul, 10, 12, 6
    M2d.v fmul, 18, 16, 10
    ldr q26, [x3, #288]   // inf
    M2d.k fcmeq, 2, 2, v26.2d   // inf
    M2d.v fadd, 20, 12, 18
    M2d.m 22, 10
    M2d.v fmls, 22, 12, 6
    M2d.v fmla, 22, 14, 6
    M2d.v fmls, 22, 12, 8
    M2d.m 6, 18
    M2d.v fmls, 6, 16, 10
    M2d.v fmla, 6, 16, 22
    M2d.v fsub, 8, 12, 20
    M2d.v fadd, 8, 18, 8
    M2d.v fsub, 8, 8, 14
    M2d.v fsub, 6, 8, 6
    ldr q26, [x3, #304]   // 1.5707963267948966
    M2d.bk and, 8, 4, v26.16b   // 1.5707963267948966
    ldr q26, [x3, #320]   // 6.123233995736766e-17
    M2d.bk and, 4, 4, v26.16b   // 6.123233995736766e-17
    M2d.v fadd, 10, 20, 8
    M2d.v fsub, 8, 8, 10
    M2d.v fadd, 8, 20, 8
    M2d.v fadd, 4, 4, 8
    M2d.v fadd, 4, 6, 4
    M2d.v fadd, 4, 10, 4
    ldr q26, [x3, #304]   // 1.5707963267948966
    M2d.br bit, 4, v26.16b, 2   // 1.5707963267948966
    ldr q26, [x3, #336]   // -0.0
    M2d.bk bit, 4, 0, v26.16b   // -0.0
    stp q4, q5, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave

// sinh and cosh: exp(|x|) in two floats, less or with 1 over it, halved.
    .globl _pk_m_sinh_f8
    .p2align 4
_pk_m_sinh_f8:
    M_enter M_k_sinh_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.r facge, 2, v26.2d, 0   // |x| <= 708, all of them?
    and v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2d.u fabs, 2, 0
    M2d.k fmul, 4, 2, v31.d[1]   // 1.4426950408889634
    M2d.r fadd, 4, v23.2d, 4   // 6755399441055744.0
    M2d.k fsub, 6, 4, v23.2d   // 6755399441055744.0
    M2d.k fmls, 2, 6, v30.d[0]   // 0.693147180559663
    M2d.k fmul, 6, 6, v30.d[1]   // -2.8235290563031577e-13
    M2d.i shl, 4, 4, 52
    M2d.v fadd, 8, 2, 6
    M2d.v fsub, 10, 8, 2
    M2d.v fsub, 6, 6, 10
    M2d.v fsub, 10, 8, 10
    M2d.v fsub, 2, 2, 10
    M2d.v fadd, 2, 2, 6
    M2d.k fmul, 6, 8, v31.d[0]   // 0.16666666666666666
    M2d.r fadd, 10, v24.2d, 6   // 0.5
    M2d.v fmul, 12, 8, 10
    M2d.r fsub, 14, v24.2d, 10   // 0.5
    M2d.v fadd, 14, 6, 14
    M2d.k fmls, 6, 8, v31.d[0]   // 0.16666666666666666
    M2d.k fmls, 6, 2, v31.d[0]   // 0.16666666666666666
    M2d.v fsub, 6, 14, 6
    M2d.c 14, 160   // 0.0416666666666667
    M2d.k fmla, 14, 8, v29.d[0]   // 0.008333333333333347
    M2d.v fmul, 16, 8, 8
    M2d.c 18, 176   // 2.7557248009021353e-07
    M2d.k fmla, 18, 8, v28.d[1]   // 2.5052300237826445e-08
    M2d.c 20, 192   // 2.480158735605815e-05
    M2d.k fmla, 20, 8, v28.d[0]   // 2.7557318923860444e-06
    M2d.v fmla, 20, 16, 18
    M2d.c 18, 208   // 0.0013888888888867633
    M2d.k fmla, 18, 8, v29.d[1]   // 0.00019841269841480719
    M2d.v fmla, 14, 16, 18
    M2d.m 18, 12
    M2d.v fmls, 18, 8, 10
    M2d.v fmls, 18, 8, 6
    M2d.v fmls, 18, 2, 10
    M2d.v fmul, 6, 16, 16
    M2d.v fmla, 14, 6, 20
    M2d.r fadd, 10, v25.2d, 12   // 1.0
    M2d.r fsub, 20, v25.2d, 10   // 1.0
    M2d.v fadd, 12, 12, 20
    M2d.v fsub, 12, 12, 18
    M2d.v fmul, 18, 6, 6
    M2d.c 20, 224   // 2.092255183563157e-09
    M2d.k fmla, 20, 8, v27.d[0]   // 1.602472219709932e-10
    M2d.v fmla, 14, 18, 20
    M2d.v fmul, 18, 8, 10
    M2d.m 20, 18
    M2d.v fmls, 20, 8, 10
    M2d.v fmls, 20, 8, 12
    M2d.v fmls, 20, 2, 10
    M2d.m 10, 16
    M2d.v fmls, 10, 8, 8
    M2d.v fadd, 8, 8, 8
    M2d.v fmls, 10, 2, 8
    M2d.v fmul, 2, 6, 14
    M2d.r fadd, 8, v25.2d, 18   // 1.0
    M2d.m 12, 6
    M2d.v fmls, 12, 16, 16
    M2d.v fadd, 16, 16, 16
    M2d.v fmla, 12, 10, 16
    M2d.m 10, 2
    M2d.v fmls, 10, 6, 14
    M2d.v fmla, 10, 12, 14
    M2d.v fadd, 6, 8, 2
    M2d.r fsub, 12, v25.2d, 8   // 1.0
    M2d.v fadd, 12, 18, 12
    M2d.v fsub, 12, 12, 20
    M2d.v fsub, 8, 8, 6
    M2d.v fadd, 2, 2, 8
    M2d.v fadd, 2, 12, 2
    M2d.v fsub, 2, 2, 10
    M2d.v add, 6, 6, 4
    M2d.r add, 4, v25.2d, 4   // 1.0
    M2d.v fmul, 2, 2, 4
    M2d.r fdiv, 4, v25.2d, 6   // 1.0
    M2d.v fsub, 8, 6, 4
    M2d.mk 10, v25
    M2d.v fmls, 10, 6, 4
    M2d.v fsub, 6, 6, 8
    M2d.v fmls, 10, 2, 4
    M2d.v fsub, 6, 6, 4
    M2d.v fmul, 4, 4, 10
    M2d.v fadd, 2, 2, 6
    M2d.v fsub, 2, 2, 4
    M2d.v fadd, 2, 8, 2
    M2d.k fmul, 2, 2, v24.d[0]   // 0.5
    M2d.bk bit, 2, 0, v22.16b   // -0.0
    stp q2, q3, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fabs v1.2d, v0.2d
    fmul v2.2d, v1.2d, v31.d[1]   // 1.4426950408889634
    frintn v2.2d, v2.2d
    ldr q20, [x3, #240]   // -0.693147180559663
    fmul v3.2d, v2.2d, v20.2d   // -0.693147180559663
    fadd v4.2d, v1.2d, v3.2d
    fsub v5.2d, v4.2d, v1.2d
    fsub v6.2d, v4.2d, v5.2d
    fsub v6.2d, v1.2d, v6.2d
    fsub v3.2d, v3.2d, v5.2d
    fadd v3.2d, v6.2d, v3.2d
    fmul v5.2d, v2.2d, v30.d[1]   // -2.8235290563031577e-13
    fadd v6.2d, v4.2d, v5.2d
    fsub v7.2d, v6.2d, v4.2d
    fsub v8.2d, v6.2d, v7.2d
    fsub v4.2d, v4.2d, v8.2d
    fsub v5.2d, v5.2d, v7.2d
    fadd v4.2d, v4.2d, v5.2d
    fadd v3.2d, v3.2d, v4.2d
    fmul v4.2d, v6.2d, v6.2d
    fadd v5.2d, v6.2d, v6.2d
    mov v7.16b, v4.16b
    fmls v7.2d, v6.2d, v6.2d
    fmls v7.2d, v3.2d, v5.2d
    fmul v5.2d, v4.2d, v4.2d
    fadd v8.2d, v4.2d, v4.2d
    mov v9.16b, v5.16b
    fmls v9.2d, v4.2d, v4.2d
    fmla v9.2d, v7.2d, v8.2d
    fmul v7.2d, v5.2d, v5.2d
    ldr q8, [x3, #160]   // 0.0416666666666667
    fmla v8.2d, v6.2d, v29.d[0]   // 0.008333333333333347
    ldr q10, [x3, #208]   // 0.0013888888888867633
    fmla v10.2d, v6.2d, v29.d[1]   // 0.00019841269841480719
    fmla v8.2d, v4.2d, v10.2d
    ldr q10, [x3, #192]   // 2.480158735605815e-05
    fmla v10.2d, v6.2d, v28.d[0]   // 2.7557318923860444e-06
    ldr q11, [x3, #176]   // 2.7557248009021353e-07
    fmla v11.2d, v6.2d, v28.d[1]   // 2.5052300237826445e-08
    fmla v10.2d, v4.2d, v11.2d
    fmla v8.2d, v5.2d, v10.2d
    ldr q4, [x3, #224]   // 2.092255183563157e-09
    fmla v4.2d, v6.2d, v27.d[0]   // 1.602472219709932e-10
    fmla v8.2d, v7.2d, v4.2d
    fmul v4.2d, v6.2d, v31.d[0]   // 0.16666666666666666
    mov v7.16b, v4.16b
    fmls v7.2d, v6.2d, v31.d[0]   // 0.16666666666666666
    fmls v7.2d, v3.2d, v31.d[0]   // 0.16666666666666666
    fadd v10.2d, v24.2d, v4.2d   // 0.5
    fsub v11.2d, v24.2d, v10.2d   // 0.5
    fadd v4.2d, v4.2d, v11.2d
    fsub v4.2d, v4.2d, v7.2d
    fmul v7.2d, v6.2d, v10.2d
    mov v11.16b, v7.16b
    fmls v11.2d, v6.2d, v10.2d
    fmls v11.2d, v6.2d, v4.2d
    fmls v11.2d, v3.2d, v10.2d
    fadd v4.2d, v25.2d, v7.2d   // 1.0
    fsub v10.2d, v25.2d, v4.2d   // 1.0
    fadd v7.2d, v7.2d, v10.2d
    fsub v7.2d, v7.2d, v11.2d
    fmul v10.2d, v6.2d, v4.2d
    mov v11.16b, v10.16b
    fmls v11.2d, v6.2d, v4.2d
    fmls v11.2d, v6.2d, v7.2d
    fmls v11.2d, v3.2d, v4.2d
    fadd v3.2d, v25.2d, v10.2d   // 1.0
    fsub v4.2d, v25.2d, v3.2d   // 1.0
    fadd v4.2d, v10.2d, v4.2d
    fsub v4.2d, v4.2d, v11.2d
    fmul v6.2d, v5.2d, v8.2d
    mov v7.16b, v6.16b
    fmls v7.2d, v5.2d, v8.2d
    fmla v7.2d, v9.2d, v8.2d
    fadd v5.2d, v3.2d, v6.2d
    fsub v3.2d, v3.2d, v5.2d
    fadd v3.2d, v6.2d, v3.2d
    fadd v3.2d, v4.2d, v3.2d
    fsub v3.2d, v3.2d, v7.2d
    fcvtzs v2.2d, v2.2d
    ldr q21, [x3, #256]   // -1000.0
    fcmgt v4.2d, v21.2d, v1.2d   // -1000.0
    sshr v6.2d, v2.2d, #1
    ldr q20, [x3, #272]   // 1023
    add v7.2d, v6.2d, v20.2d   // 1023
    shl v7.2d, v7.2d, #52
    fmul v5.2d, v5.2d, v7.2d
    sub v2.2d, v2.2d, v6.2d
    add v2.2d, v20.2d, v2.2d   // 1023
    shl v2.2d, v2.2d, #52
    fmul v5.2d, v5.2d, v2.2d
    bic v5.16b, v5.16b, v4.16b
    fmul v3.2d, v3.2d, v7.2d
    fmul v2.2d, v2.2d, v3.2d
    bic v2.16b, v2.16b, v4.16b
    fdiv v3.2d, v25.2d, v5.2d   // 1.0
    mov v4.16b, v25.16b
    fmls v4.2d, v5.2d, v3.2d
    fmls v4.2d, v2.2d, v3.2d
    fmul v4.2d, v3.2d, v4.2d
    fsub v6.2d, v5.2d, v3.2d
    fsub v5.2d, v5.2d, v6.2d
    fsub v3.2d, v5.2d, v3.2d
    fadd v2.2d, v2.2d, v3.2d
    fsub v2.2d, v2.2d, v4.2d
    fadd v2.2d, v6.2d, v2.2d
    fmul v2.2d, v2.2d, v24.d[0]   // 0.5
    fcmeq v3.2d, v0.2d, v0.2d
    ldr q21, [x3, #288]   // nan
    eor v3.16b, v3.16b, v21.16b   // nan
    ldr q20, [x3, #304]   // 710.0
    fcmgt v1.2d, v1.2d, v20.2d   // 710.0
    fcmeq v4.2d, v2.2d, v2.2d
    eor v4.16b, v4.16b, v21.16b   // nan
    orr v1.16b, v1.16b, v4.16b
    ldr q21, [x3, #320]   // inf
    bsl v1.16b, v21.16b, v2.16b
    and v0.16b, v0.16b, v22.16b   // -0.0
    eor v0.16b, v1.16b, v0.16b
    orr v0.16b, v3.16b, v0.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_cosh_f8
    .p2align 4
_pk_m_cosh_f8:
    M_enter M_k_cosh_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.r facge, 2, v26.2d, 0   // |x| <= 708, all of them?
    and v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2d.u fabs, 0, 0
    M2d.k fmul, 2, 0, v31.d[1]   // 1.4426950408889634
    M2d.r fadd, 2, v23.2d, 2   // 6755399441055744.0
    M2d.k fsub, 4, 2, v23.2d   // 6755399441055744.0
    M2d.k fmls, 0, 4, v30.d[0]   // 0.693147180559663
    M2d.k fmul, 4, 4, v30.d[1]   // -2.8235290563031577e-13
    M2d.v fadd, 6, 0, 4
    M2d.v fsub, 8, 6, 0
    M2d.v fsub, 4, 4, 8
    M2d.v fsub, 8, 6, 8
    M2d.v fsub, 0, 0, 8
    M2d.v fadd, 0, 0, 4
    M2d.k fmul, 4, 6, v31.d[0]   // 0.16666666666666666
    M2d.v fmul, 8, 6, 6
    M2d.m 10, 4
    M2d.k fmls, 10, 6, v31.d[0]   // 0.16666666666666666
    M2d.k fmls, 10, 0, v31.d[0]   // 0.16666666666666666
    M2d.mk 12, v22
    M2d.k fmla, 12, 6, v29.d[0]   // 0.008333333333333347
    M2d.r fadd, 14, v24.2d, 4   // 0.5
    M2d.i shl, 2, 2, 52
    M2d.r fsub, 16, v24.2d, 14   // 0.5
    M2d.v fadd, 4, 4, 16
    M2d.v fsub, 4, 4, 10
    M2d.c 10, 176   // 2.480158735605815e-05
    M2d.k fmla, 10, 6, v28.d[0]   // 2.7557318923860444e-06
    M2d.c 16, 160   // 0.0013888888888867633
    M2d.k fmla, 16, 6, v29.d[1]   // 0.00019841269841480719
    M2d.v fmla, 12, 8, 16
    M2d.c 16, 192   // 2.7557248009021353e-07
    M2d.k fmla, 16, 6, v28.d[1]   // 2.5052300237826445e-08
    M2d.v fmla, 10, 8, 16
    M2d.v fmul, 16, 6, 14
    M2d.v fmul, 18, 8, 8
    M2d.v fmla, 12, 18, 10
    M2d.m 10, 16
    M2d.v fmls, 10, 6, 14
    M2d.v fmls, 10, 6, 4
    M2d.v fmls, 10, 0, 14
    M2d.v fmul, 4, 18, 18
    M2d.c 14, 208   // 2.092255183563157e-09
    M2d.k fmla, 14, 6, v27.d[0]   // 1.602472219709932e-10
    M2d.v fmla, 12, 4, 14
    M2d.r fadd, 4, v25.2d, 16   // 1.0
    M2d.r fsub, 14, v25.2d, 4   // 1.0
    M2d.v fadd, 14, 16, 14
    M2d.v fsub, 10, 14, 10
    M2d.v fmul, 14, 6, 4
    M2d.m 16, 14
    M2d.v fmls, 16, 6, 4
    M2d.v fmls, 16, 6, 10
    M2d.v fmls, 16, 0, 4
    M2d.v fmul, 4, 18, 12
    M2d.m 10, 8
    M2d.v fmls, 10, 6, 6
    M2d.v fadd, 6, 6, 6
    M2d.v fmls, 10, 0, 6
    M2d.r fadd, 0, v25.2d, 14   // 1.0
    M2d.v fadd, 6, 8, 8
    M2d.m 20, 18
    M2d.v fmls, 20, 8, 8
    M2d.v fmla, 20, 10, 6
    M2d.m 6, 4
    M2d.v fmls, 6, 18, 12
    M2d.v fmla, 6, 20, 12
    M2d.v fadd, 8, 0, 4
    M2d.v fsub, 10, 0, 8
    M2d.v fadd, 4, 4, 10
    M2d.r fsub, 0, v25.2d, 0   // 1.0
    M2d.v fadd, 0, 14, 0
    M2d.v fsub, 0, 0, 16
    M2d.v fadd, 0, 0, 4
    M2d.v fsub, 0, 0, 6
    M2d.v add, 4, 8, 2
    M2d.r add, 2, v25.2d, 2   // 1.0
    M2d.v fmul, 0, 0, 2
    M2d.r fdiv, 2, v25.2d, 4   // 1.0
    M2d.v fadd, 6, 4, 2
    M2d.v fsub, 8, 4, 6
    M2d.mk 10, v25
    M2d.v fmls, 10, 4, 2
    M2d.v fadd, 4, 2, 8
    M2d.v fadd, 4, 0, 4
    M2d.v fmls, 10, 0, 2
    M2d.v fmul, 0, 2, 10
    M2d.v fadd, 0, 0, 4
    M2d.v fadd, 0, 6, 0
    M2d.k fmul, 0, 0, v24.d[0]   // 0.5
    stp q0, q1, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fabs v1.2d, v0.2d
    fmul v2.2d, v1.2d, v31.d[1]   // 1.4426950408889634
    frintn v2.2d, v2.2d
    ldr q20, [x3, #224]   // -0.693147180559663
    fmul v3.2d, v2.2d, v20.2d   // -0.693147180559663
    fadd v4.2d, v1.2d, v3.2d
    fsub v5.2d, v4.2d, v1.2d
    fsub v6.2d, v4.2d, v5.2d
    fsub v6.2d, v1.2d, v6.2d
    fsub v3.2d, v3.2d, v5.2d
    fadd v3.2d, v6.2d, v3.2d
    fmul v5.2d, v2.2d, v30.d[1]   // -2.8235290563031577e-13
    fadd v6.2d, v4.2d, v5.2d
    fsub v7.2d, v6.2d, v4.2d
    fsub v8.2d, v6.2d, v7.2d
    fsub v4.2d, v4.2d, v8.2d
    fsub v5.2d, v5.2d, v7.2d
    fadd v4.2d, v4.2d, v5.2d
    fadd v3.2d, v3.2d, v4.2d
    fmul v4.2d, v6.2d, v6.2d
    fadd v5.2d, v6.2d, v6.2d
    mov v7.16b, v4.16b
    fmls v7.2d, v6.2d, v6.2d
    fmls v7.2d, v3.2d, v5.2d
    fmul v5.2d, v4.2d, v4.2d
    fadd v8.2d, v4.2d, v4.2d
    mov v9.16b, v5.16b
    fmls v9.2d, v4.2d, v4.2d
    fmla v9.2d, v7.2d, v8.2d
    fmul v7.2d, v5.2d, v5.2d
    mov v8.16b, v22.16b
    fmla v8.2d, v6.2d, v29.d[0]   // 0.008333333333333347
    ldr q10, [x3, #160]   // 0.0013888888888867633
    fmla v10.2d, v6.2d, v29.d[1]   // 0.00019841269841480719
    fmla v8.2d, v4.2d, v10.2d
    ldr q10, [x3, #176]   // 2.480158735605815e-05
    fmla v10.2d, v6.2d, v28.d[0]   // 2.7557318923860444e-06
    ldr q11, [x3, #192]   // 2.7557248009021353e-07
    fmla v11.2d, v6.2d, v28.d[1]   // 2.5052300237826445e-08
    fmla v10.2d, v4.2d, v11.2d
    fmla v8.2d, v5.2d, v10.2d
    ldr q4, [x3, #208]   // 2.092255183563157e-09
    fmla v4.2d, v6.2d, v27.d[0]   // 1.602472219709932e-10
    fmla v8.2d, v7.2d, v4.2d
    fmul v4.2d, v6.2d, v31.d[0]   // 0.16666666666666666
    mov v7.16b, v4.16b
    fmls v7.2d, v6.2d, v31.d[0]   // 0.16666666666666666
    fmls v7.2d, v3.2d, v31.d[0]   // 0.16666666666666666
    fadd v10.2d, v24.2d, v4.2d   // 0.5
    fsub v11.2d, v24.2d, v10.2d   // 0.5
    fadd v4.2d, v4.2d, v11.2d
    fsub v4.2d, v4.2d, v7.2d
    fmul v7.2d, v6.2d, v10.2d
    mov v11.16b, v7.16b
    fmls v11.2d, v6.2d, v10.2d
    fmls v11.2d, v6.2d, v4.2d
    fmls v11.2d, v3.2d, v10.2d
    fadd v4.2d, v25.2d, v7.2d   // 1.0
    fsub v10.2d, v25.2d, v4.2d   // 1.0
    fadd v7.2d, v7.2d, v10.2d
    fsub v7.2d, v7.2d, v11.2d
    fmul v10.2d, v6.2d, v4.2d
    mov v11.16b, v10.16b
    fmls v11.2d, v6.2d, v4.2d
    fmls v11.2d, v6.2d, v7.2d
    fmls v11.2d, v3.2d, v4.2d
    fadd v3.2d, v25.2d, v10.2d   // 1.0
    fsub v4.2d, v25.2d, v3.2d   // 1.0
    fadd v4.2d, v10.2d, v4.2d
    fsub v4.2d, v4.2d, v11.2d
    fmul v6.2d, v5.2d, v8.2d
    mov v7.16b, v6.16b
    fmls v7.2d, v5.2d, v8.2d
    fmla v7.2d, v9.2d, v8.2d
    fadd v5.2d, v3.2d, v6.2d
    fsub v3.2d, v3.2d, v5.2d
    fadd v3.2d, v6.2d, v3.2d
    fadd v3.2d, v4.2d, v3.2d
    fsub v3.2d, v3.2d, v7.2d
    fcvtzs v2.2d, v2.2d
    ldr q21, [x3, #240]   // -1000.0
    fcmgt v4.2d, v21.2d, v1.2d   // -1000.0
    sshr v6.2d, v2.2d, #1
    ldr q20, [x3, #256]   // 1023
    add v7.2d, v6.2d, v20.2d   // 1023
    shl v7.2d, v7.2d, #52
    fmul v5.2d, v5.2d, v7.2d
    sub v2.2d, v2.2d, v6.2d
    add v2.2d, v20.2d, v2.2d   // 1023
    shl v2.2d, v2.2d, #52
    fmul v5.2d, v5.2d, v2.2d
    bic v5.16b, v5.16b, v4.16b
    fmul v3.2d, v3.2d, v7.2d
    fmul v2.2d, v2.2d, v3.2d
    bic v2.16b, v2.16b, v4.16b
    fdiv v3.2d, v25.2d, v5.2d   // 1.0
    mov v4.16b, v25.16b
    fmls v4.2d, v5.2d, v3.2d
    fmls v4.2d, v2.2d, v3.2d
    fmul v4.2d, v3.2d, v4.2d
    fadd v6.2d, v5.2d, v3.2d
    fsub v5.2d, v5.2d, v6.2d
    fadd v3.2d, v3.2d, v5.2d
    fadd v2.2d, v2.2d, v3.2d
    fadd v2.2d, v4.2d, v2.2d
    fadd v2.2d, v6.2d, v2.2d
    fmul v2.2d, v2.2d, v24.d[0]   // 0.5
    fcmeq v0.2d, v0.2d, v0.2d
    ldr q21, [x3, #272]   // nan
    eor v0.16b, v0.16b, v21.16b   // nan
    ldr q20, [x3, #288]   // 710.0
    fcmgt v1.2d, v1.2d, v20.2d   // 710.0
    fcmeq v3.2d, v2.2d, v2.2d
    eor v3.16b, v3.16b, v21.16b   // nan
    orr v1.16b, v1.16b, v3.16b
    ldr q21, [x3, #304]   // inf
    bsl v1.16b, v21.16b, v2.16b
    orr v0.16b, v0.16b, v1.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_atanh_f8
    .p2align 4
_pk_m_atanh_f8:
    M_enter M_k_atanh_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldr q27, [x3, #64]
    ldp q22, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q21, [x3, #128]
    ldr q20, [x3, #160]
    subs x2, x2, #4
    b.lo 7f
1:  ldp q0, q1, [x1], #32
    M2d.r facge, 2, v26.2d, 0   // |x| <= 1, all of them?
    and v2.16b, v2.16b, v3.16b
    uminv s2, v2.4s
    fmov w9, s2
    cbz w9, 5f
    M2d.u fabs, 2, 0
    M2d.r fsub, 4, v22.2d, 2   // 1.0
    M2d.r fdiv, 6, v22.2d, 4   // 1.0
    M2d.k fadd, 8, 2, v22.2d   // 1.0
    M2d.v fmul, 10, 8, 6
    M2d.k sub, 12, 10, v25.2d   // 0.75
    M2d.bk and, 12, 12, v24.16b   // -inf
    M2d.r sub, 14, v22.2d, 12   // 1.0
    M2d.i scvtf, 12, 12, 52
    M2d.r fsub, 16, v22.2d, 8   // 1.0
    M2d.m 18, 10
    M2d.v fmls, 18, 8, 6
    M2d.v fadd, 8, 2, 16
    M2d.v fmls, 18, 8, 6
    M2d.r fsub, 8, v22.2d, 4   // 1.0
    M2d.v fsub, 2, 8, 2
    M2d.mk 8, v22
    M2d.v fmls, 8, 4, 6
    M2d.v fmls, 8, 2, 6
    M2d.v fmls, 18, 10, 8
    M2d.v fmul, 2, 10, 14
    M2d.v fmul, 4, 18, 14
    M2d.r fadd, 6, v22.2d, 2   // 1.0
    M2d.r fdiv, 8, v22.2d, 6   // 1.0
    M2d.k fsub, 10, 2, v22.2d   // 1.0
    M2d.v fmul, 14, 10, 8
    M2d.m 16, 14
    M2d.v fmls, 16, 10, 8
    M2d.v fmla, 16, 4, 8
    M2d.v fmul, 10, 14, 14
    M2d.k fsub, 18, 6, v22.2d   // 1.0
    M2d.v fsub, 2, 2, 18
    M2d.v fsub, 2, 2, 4
    M2d.mk 4, v22
    M2d.v fmls, 4, 6, 8
    M2d.v fmls, 4, 2, 8
    M2d.v fmls, 16, 14, 4
    M2d.mk 2, v21
    M2d.k fmla, 2, 10, v31.d[1]   // 0.2857142855111341
    M2d.mk 4, v20
    M2d.k fmla, 4, 10, v30.d[0]   // 0.1818165239415646
    M2d.c 6, 176   // 0.15391416834627195
    M2d.k fmla, 6, 10, v30.d[1]   // 0.13169983884161537
    M2d.v fmul, 8, 10, 10
    M2d.v fmla, 2, 8, 4
    M2d.k fmla, 6, 8, v29.d[0]   // 0.13860436390467168
    M2d.v fmul, 4, 8, 8
    M2d.v fmla, 2, 4, 6
    M2d.c 4, 192   // 0.6666666666666649
    M2d.v fmla, 4, 10, 2
    M2d.v fadd, 2, 14, 14
    M2d.k fmul, 6, 12, v31.d[0]   // 0.6931471805599453
    M2d.v fadd, 8, 2, 6
    M2d.v fsub, 18, 6, 8
    M2d.k fmls, 6, 12, v31.d[0]   // 0.6931471805599453
    M2d.k fmls, 6, 12, v29.d[1]   // 2.3190468138462996e-17
    M2d.v fadd, 12, 2, 18
    M2d.v fsub, 6, 12, 6
    M2d.k fmls, 6, 16, v28.d[0]   // 2.0
    M2d.v fmul, 12, 14, 10
    M2d.m 18, 10
    M2d.v fmls, 18, 14, 14
    M2d.v fmla, 18, 16, 2
    M2d.m 2, 12
    M2d.v fmls, 2, 14, 10
    M2d.v fmla, 2, 14, 18
    M2d.v fmla, 2, 16, 10
    M2d.v fmul, 10, 4, 12
    M2d.m 14, 10
    M2d.v fmls, 14, 4, 12
    M2d.v fmla, 14, 4, 2
    M2d.v fadd, 2, 8, 10
    M2d.v fsub, 4, 8, 2
    M2d.v fadd, 4, 10, 4
    M2d.v fadd, 4, 6, 4
    M2d.v fsub, 4, 4, 14
    M2d.v fadd, 2, 2, 4
    M2d.k fmul, 2, 2, v28.d[1]   // 0.5
    M2d.bk bit, 2, 0, v23.16b   // -0.0
    stp q2, q3, [x0], #32
2:  subs x2, x2, #4
    b.hs 1b
7:  M_rest f8, 4
    M_leave
5:  sub x10, x1, #32   // the long way, a vector at a time
    mov x12, #2
6:  ldr q0, [x10], #16
    fabs v1.2d, v0.2d
    fadd v2.2d, v1.2d, v22.2d   // 1.0
    fsub v3.2d, v22.2d, v1.2d   // 1.0
    fdiv v4.2d, v22.2d, v3.2d   // 1.0
    fmul v5.2d, v2.2d, v4.2d
    mov v6.16b, v22.16b
    fmls v6.2d, v3.2d, v4.2d
    fsub v7.2d, v2.2d, v22.2d   // 1.0
    ldr q18, [x3, #208]   // 1.3333333333333333
    fmul v8.2d, v5.2d, v18.2d   // 1.3333333333333333
    ldr q19, [x3, #224]   // 2.037035976334486e+90
    fmul v9.2d, v8.2d, v19.2d   // 2.037035976334486e+90
    fsub v10.2d, v3.2d, v22.2d   // 1.0
    fsub v3.2d, v3.2d, v10.2d
    fadd v10.2d, v1.2d, v10.2d
    fsub v3.2d, v22.2d, v3.2d   // 1.0
    fsub v3.2d, v3.2d, v10.2d
    fmls v6.2d, v3.2d, v4.2d
    ldr q18, [x3, #240]   // 4.909093465297727e-91
    fcmgt v3.2d, v18.2d, v8.2d   // 4.909093465297727e-91
    bit v8.16b, v9.16b, v3.16b
    ldr q19, [x3, #256]   // 1323
    ldr q18, [x3, #272]   // 1023
    bsl v3.16b, v19.16b, v18.16b
    ushr v8.2d, v8.2d, #52
    ldr q19, [x3, #288]   // 2047
    and v8.16b, v8.16b, v19.16b   // 2047
    sub v3.2d, v8.2d, v3.2d
    neg v8.2d, v3.2d
    scvtf v3.2d, v3.2d
    sshr v9.2d, v8.2d, #1
    sub v8.2d, v8.2d, v9.2d
    add v9.2d, v18.2d, v9.2d   // 1023
    shl v9.2d, v9.2d, #52
    add v8.2d, v18.2d, v8.2d   // 1023
    shl v8.2d, v8.2d, #52
    fsub v10.2d, v1.2d, v7.2d
    fsub v7.2d, v2.2d, v7.2d
    fsub v7.2d, v22.2d, v7.2d   // 1.0
    fadd v7.2d, v7.2d, v10.2d
    mov v10.16b, v5.16b
    fmls v10.2d, v2.2d, v4.2d
    fmls v10.2d, v7.2d, v4.2d
    fmls v10.2d, v5.2d, v6.2d
    fmul v2.2d, v5.2d, v9.2d
    fmul v4.2d, v10.2d, v9.2d
    fmul v2.2d, v2.2d, v8.2d
    fmul v4.2d, v8.2d, v4.2d
    ldr q18, [x3, #304]   // -1.0
    fadd v5.2d, v2.2d, v18.2d   // -1.0
    fadd v6.2d, v22.2d, v2.2d   // 1.0
    fsub v7.2d, v5.2d, v2.2d
    fmul v8.2d, v3.2d, v31.d[0]   // 0.6931471805599453
    fsub v9.2d, v6.2d, v2.2d
    fsub v10.2d, v5.2d, v7.2d
    fsub v10.2d, v2.2d, v10.2d
    fsub v7.2d, v18.2d, v7.2d   // -1.0
    fadd v7.2d, v10.2d, v7.2d
    fsub v7.2d, v7.2d, v4.2d
    mov v10.16b, v8.16b
    fmls v10.2d, v3.2d, v31.d[0]   // 0.6931471805599453
    fmls v10.2d, v3.2d, v29.d[1]   // 2.3190468138462996e-17
    fsub v3.2d, v6.2d, v9.2d
    fsub v2.2d, v2.2d, v3.2d
    fsub v3.2d, v22.2d, v9.2d   // 1.0
    fadd v2.2d, v2.2d, v3.2d
    fsub v2.2d, v2.2d, v4.2d
    fdiv v3.2d, v22.2d, v6.2d   // 1.0
    mov v4.16b, v22.16b
    fmls v4.2d, v6.2d, v3.2d
    fmls v4.2d, v2.2d, v3.2d
    fmul v2.2d, v5.2d, v3.2d
    mov v6.16b, v2.16b
    fmls v6.2d, v5.2d, v3.2d
    fmls v6.2d, v7.2d, v3.2d
    fmls v6.2d, v2.2d, v4.2d
    fmul v3.2d, v2.2d, v2.2d
    ldr q4, [x3, #176]   // 0.15391416834627195
    fmla v4.2d, v3.2d, v30.d[1]   // 0.13169983884161537
    mov v5.16b, v21.16b
    fmla v5.2d, v3.2d, v31.d[1]   // 0.2857142855111341
    mov v7.16b, v20.16b
    fmla v7.2d, v3.2d, v30.d[0]   // 0.1818165239415646
    fmul v9.2d, v3.2d, v3.2d
    fmla v5.2d, v9.2d, v7.2d
    fmla v4.2d, v9.2d, v29.d[0]   // 0.13860436390467168
    fmul v7.2d, v9.2d, v9.2d
    fmla v5.2d, v7.2d, v4.2d
    ldr q4, [x3, #192]   // 0.6666666666666649
    fmla v4.2d, v3.2d, v5.2d
    fmul v5.2d, v2.2d, v3.2d
    fadd v7.2d, v2.2d, v2.2d
    fadd v9.2d, v7.2d, v8.2d
    fsub v8.2d, v8.2d, v9.2d
    fadd v8.2d, v7.2d, v8.2d
    fsub v8.2d, v8.2d, v10.2d
    fmls v8.2d, v6.2d, v28.d[0]   // 2.0
    mov v10.16b, v3.16b
    fmls v10.2d, v2.2d, v2.2d
    fmla v10.2d, v6.2d, v7.2d
    mov v7.16b, v5.16b
    fmls v7.2d, v2.2d, v3.2d
    fmla v7.2d, v2.2d, v10.2d
    fmla v7.2d, v6.2d, v3.2d
    fcmgt v2.2d, v1.2d, v22.2d   // 1.0
    fmul v3.2d, v4.2d, v5.2d
    mov v6.16b, v3.16b
    fmls v6.2d, v4.2d, v5.2d
    fmla v6.2d, v4.2d, v7.2d
    fadd v4.2d, v9.2d, v3.2d
    fsub v5.2d, v9.2d, v4.2d
    fadd v3.2d, v3.2d, v5.2d
    fadd v3.2d, v8.2d, v3.2d
    fsub v3.2d, v3.2d, v6.2d
    fadd v3.2d, v4.2d, v3.2d
    fmul v3.2d, v3.2d, v28.d[1]   // 0.5
    fcmeq v4.2d, v1.2d, v22.2d   // 1.0
    ldr q19, [x3, #320]   // inf
    bsl v4.16b, v19.16b, v3.16b
    orr v2.16b, v2.16b, v4.16b
    fcmeq v1.2d, v1.2d, v19.2d   // inf
    fcmeq v3.2d, v0.2d, v0.2d
    and v0.16b, v0.16b, v23.16b   // -0.0
    eor v0.16b, v2.16b, v0.16b
    ldr q18, [x3, #336]   // nan
    eor v2.16b, v3.16b, v18.16b   // nan
    fcmeq v3.2d, v0.2d, v0.2d
    eor v3.16b, v3.16b, v18.16b   // nan
    orr v1.16b, v1.16b, v3.16b
    orr v0.16b, v0.16b, v1.16b
    orr v0.16b, v0.16b, v2.16b
10: str q0, [x0], #16
    subs x12, x12, #1
    b.ne 6b
    b 2b

    .globl _pk_m_erfc_f8
    .p2align 4
_pk_m_erfc_f8:
    M_enter M_k_erfc_f8
    ldp q31, q30, [x3, #0]
    ldp q29, q28, [x3, #32]
    ldp q27, q26, [x3, #64]
    ldp q25, q24, [x3, #96]
    ldp q23, q22, [x3, #128]
    ldr q21, [x3, #160]
    subs x2, x2, #2
    b.lo 7f
1:  ldr q0, [x1], #16
    fabs v1.2d, v0.2d
    fcmgt v2.2d, v21.2d, v1.2d   // 4.2
    fdiv v3.2d, v26.2d, v1.2d   // 1.0
    mov v4.16b, v2.16b
    ldr q19, [x3, #208]   // 466.92896544981045
    ldr q20, [x3, #224]   // -46956.61044933108
    bsl v4.16b, v19.16b, v20.16b
    fcmgt v5.2d, v22.2d, v1.2d   // 2.2
    ldr q19, [x3, #240]   // -1.2370211881605983e-11
    bit v4.16b, v19.16b, v5.16b   // -1.2370211881605983e-11
    mov v6.16b, v2.16b
    ldr q20, [x3, #192]   // -57.578195364207104
    ldr q19, [x3, #256]   // 23342.497296387013
    bsl v6.16b, v20.16b, v19.16b
    ldr q20, [x3, #272]   // 3.4380103413625853e-13
    bit v6.16b, v20.16b, v5.16b   // 3.4380103413625853e-13
    fmul v7.2d, v3.2d, v26.d[0]   // 1.0
    mov v8.16b, v2.16b
    ldr q19, [x3, #288]   // -1796.3298794613559
    ldr q20, [x3, #304]   // 31734.031087486434
    bsl v8.16b, v19.16b, v20.16b
    ldr q19, [x3, #320]   // 2.1179858398776279e-10
    bit v8.16b, v19.16b, v5.16b   // 2.1179858398776279e-10
    mov v9.16b, v5.16b
    bsl v9.16b, v1.16b, v7.16b
    mov v10.16b, v2.16b
    ldr q20, [x3, #336]   // 4355.892193699576
    ldr q19, [x3, #352]   // 3242.982786959574
    bsl v10.16b, v20.16b, v19.16b
    ldr q20, [x3, #368]   // -2.2905609291773695e-09
    bit v10.16b, v20.16b, v5.16b   // -2.2905609291773695e-09
    fmul v11.2d, v1.2d, v1.2d
    fcmgt v12.2d, v26.2d, v1.2d   // 1.0
    bit v9.16b, v11.16b, v12.16b
    ldr q19, [x3, #384]   // 4.695919173301596e-18
    bit v8.16b, v19.16b, v12.16b   // 4.695919173301596e-18
    ldr q20, [x3, #400]   // -2.1617662475700557e-19
    bit v4.16b, v20.16b, v12.16b   // -2.1617662475700557e-19
    ldr q19, [x3, #416]   // 6.801072401395386e-21
    bit v6.16b, v19.16b, v12.16b   // 6.801072401395386e-21
    fmla v4.2d, v9.2d, v6.2d
    fmla v8.2d, v9.2d, v4.2d
    ldr q20, [x3, #432]   // -9.049140419888007e-17
    bit v10.16b, v20.16b, v12.16b   // -9.049140419888007e-17
    fmla v10.2d, v9.2d, v8.2d
    mov v4.16b, v2.16b
    ldr q19, [x3, #448]   // -7456.258884965765
    ldr q20, [x3, #464]   // -20147.179997603478
    bsl v4.16b, v19.16b, v20.16b
    ldr q19, [x3, #480]   // 1.7489316216981495e-08
    bit v4.16b, v19.16b, v5.16b   // 1.7489316216981495e-08
    ldr q20, [x3, #496]   // 1.6340189035574107e-15
    bit v4.16b, v20.16b, v12.16b   // 1.6340189035574107e-15
    fmla v4.2d, v9.2d, v10.2d
    fmls v11.2d, v1.2d, v1.2d
    mov v6.16b, v2.16b
    ldr q19, [x3, #512]   // 9553.977358167022
    ldr q20, [x3, #528]   // 15540.069709671183
    bsl v6.16b, v19.16b, v20.16b
    ldr q19, [x3, #544]   // -9.956602606623249e-08
    bit v6.16b, v19.16b, v5.16b   // -9.956602606623249e-08
    ldr q20, [x3, #560]   // -2.7834857863334517e-14
    bit v6.16b, v20.16b, v12.16b   // -2.7834857863334517e-14
    fmla v6.2d, v9.2d, v4.2d
    fneg v4.2d, v11.2d
    mov v8.16b, v2.16b
    ldr q19, [x3, #576]   // -9470.01990544423
    ldr q20, [x3, #592]   // -6150.874190563554
    bsl v8.16b, v19.16b, v20.16b
    ldr q19, [x3, #608]   // 4.330010240640327e-07
    bit v8.16b, v19.16b, v5.16b   // 4.330010240640327e-07
    ldr q20, [x3, #624]   // 4.463221276786416e-13
    bit v8.16b, v20.16b, v12.16b   // 4.463221276786416e-13
    fmla v8.2d, v9.2d, v6.2d
    mov v6.16b, v2.16b
    ldr q19, [x3, #640]   // 7387.344321849855
    ldr q20, [x3, #656]   // 1240.0477656348157
    bsl v6.16b, v19.16b, v20.16b
    ldr q19, [x3, #672]   // -1.4350506009917633e-06
    bit v6.16b, v19.16b, v5.16b   // -1.4350506009917633e-06
    ldr q20, [x3, #688]   // -6.7113666228501366e-12
    bit v6.16b, v20.16b, v12.16b   // -6.7113666228501366e-12
    fmla v6.2d, v9.2d, v8.2d
    mov v8.16b, v2.16b
    ldr q19, [x3, #704]   // -4557.713054166383
    ldr q20, [x3, #720]   // -82.103254757527
    bsl v8.16b, v19.16b, v20.16b
    ldr q19, [x3, #736]   // 3.4601394796506957e-06
    bit v8.16b, v19.16b, v5.16b   // 3.4601394796506957e-06
    ldr q20, [x3, #752]   // 9.422759050232662e-11
    bit v8.16b, v20.16b, v12.16b   // 9.422759050232662e-11
    fmla v8.2d, v9.2d, v6.2d
    mov v6.16b, v2.16b
    ldr q19, [x3, #768]   // 2207.8669673540553
    ldr q20, [x3, #784]   // 32.42443880839931
    bsl v6.16b, v19.16b, v20.16b
    ldr q19, [x3, #800]   // -4.988908180632898e-06
    bit v6.16b, v19.16b, v5.16b   // -4.988908180632898e-06
    ldr q20, [x3, #816]   // -1.229055530100229e-09
    bit v6.16b, v20.16b, v12.16b   // -1.229055530100229e-09
    fmla v6.2d, v9.2d, v8.2d
    mov v8.16b, v2.16b
    ldr q19, [x3, #832]   // -821.7975658621755
    ldr q20, [x3, #848]   // -29.234188638331606
    bsl v8.16b, v19.16b, v20.16b
    ldr q19, [x3, #864]   // -1.308775976326352e-06
    bit v8.16b, v19.16b, v5.16b   // -1.308775976326352e-06
    ldr q20, [x3, #880]   // 1.4807192815850865e-08
    bit v8.16b, v20.16b, v12.16b   // 1.4807192815850865e-08
    fmla v8.2d, v9.2d, v6.2d
    mov v6.16b, v2.16b
    ldr q19, [x3, #896]   // 226.86594835079174
    ldr q20, [x3, #912]   // 0.3457461732814383
    bsl v6.16b, v19.16b, v20.16b
    ldr q19, [x3, #928]   // 2.82508654085031e-05
    bit v6.16b, v19.16b, v5.16b   // 2.82508654085031e-05
    ldr q20, [x3, #944]   // -1.6365844691233998e-07
    bit v6.16b, v20.16b, v12.16b   // -1.6365844691233998e-07
    fmla v6.2d, v9.2d, v8.2d
    mov v8.16b, v2.16b
    ldr q19, [x3, #960]   // -46.33361260318561
    ldr q20, [x3, #976]   // 5.489730155952393
    bsl v8.16b, v19.16b, v20.16b
    ldr q19, [x3, #992]   // -6.393913713069986e-05
    bit v8.16b, v19.16b, v5.16b   // -6.393913713069986e-05
    ldr q20, [x3, #1008]   // 1.6462114365889236e-06
    bit v8.16b, v20.16b, v12.16b   // 1.6462114365889236e-06
    fmla v8.2d, v9.2d, v6.2d
    mov v6.16b, v2.16b
    ldr q19, [x3, #1024]   // 9.557380123733946
    ldr q20, [x3, #1040]   // 0.0015599341322512941
    bsl v6.16b, v19.16b, v20.16b
    ldr q19, [x3, #1056]   // -2.566436514695079e-05
    bit v6.16b, v19.16b, v5.16b   // -2.566436514695079e-05
    ldr q20, [x3, #1072]   // -1.4925650358406235e-05
    bit v6.16b, v20.16b, v12.16b   // -1.4925650358406235e-05
    fmla v6.2d, v9.2d, v8.2d
    mov v8.16b, v2.16b
    ldr q19, [x3, #1088]   // -2.9584293319396613
    ldr q20, [x3, #1104]   // -1.5417415668315206
    bsl v8.16b, v19.16b, v20.16b
    ldr q19, [x3, #1120]   // 0.000589579237565944
    bit v8.16b, v19.16b, v5.16b   // 0.000589579237565944
    ldr q20, [x3, #1136]   // 0.00012055332981789679
    bit v8.16b, v20.16b, v12.16b   // 0.00012055332981789679
    fmla v8.2d, v9.2d, v6.2d
    mov v6.16b, v2.16b
    ldr q19, [x3, #1152]   // 0.6096615680115419
    ldr q20, [x3, #1168]   // 0.6249999184195343
    bsl v6.16b, v19.16b, v20.16b
    ldr q19, [x3, #1184]   // 0.00020891164349180551
    bit v6.16b, v19.16b, v5.16b   // 0.00020891164349180551
    ldr q20, [x3, #1200]   // 0.005223977625442188
    bit v6.16b, v20.16b, v12.16b   // 0.005223977625442188
    mov v10.16b, v2.16b
    ldr q19, [x3, #1216]   // 0.16703295080927655
    ldr q20, [x3, #1232]   // 2.823152230558364e-06
    bsl v10.16b, v19.16b, v20.16b
    ldr q19, [x3, #1248]   // -0.0016957155791635886
    bit v10.16b, v19.16b, v5.16b   // -0.0016957155791635886
    ldr q20, [x3, #1264]   // -0.000854832702345085
    bit v10.16b, v20.16b, v12.16b   // -0.000854832702345085
    fmla v10.2d, v9.2d, v8.2d
    fmla v6.2d, v9.2d, v10.2d
    mov v8.16b, v2.16b
    ldr q19, [x3, #1280]   // 0.0010592124431935436
    ldr q20, [x3, #1296]   // 1.7417494164087013e-09
    bsl v8.16b, v19.16b, v20.16b
    ldr q19, [x3, #1312]   // 0.019128559495849178
    bit v8.16b, v19.16b, v5.16b   // 0.019128559495849178
    ldr q20, [x3, #1328]   // -0.026866170645131252
    bit v8.16b, v20.16b, v12.16b   // -0.026866170645131252
    fmla v8.2d, v9.2d, v6.2d
    mov v6.16b, v2.16b
    ldr q19, [x3, #1344]   // -0.5000518047399902
    ldr q20, [x3, #1360]   // -0.5000000000258444
    bsl v6.16b, v19.16b, v20.16b
    ldr q19, [x3, #1376]   // -0.10277263343147647
    bit v6.16b, v19.16b, v5.16b   // -0.10277263343147647
    ldr q20, [x3, #1392]   // 0.11283791670955126
    bit v6.16b, v20.16b, v12.16b   // 0.11283791670955126
    mov v10.16b, v26.16b
    fmls v10.2d, v1.2d, v3.2d
    mov v11.16b, v7.16b
    fmls v11.2d, v3.2d, v26.d[0]   // 1.0
    fmls v11.2d, v7.2d, v10.2d
    fneg v3.2d, v11.2d
    bic v3.16b, v3.16b, v5.16b
    bit v3.16b, v4.16b, v12.16b
    fmul v4.2d, v9.2d, v8.2d
    fadd v7.2d, v4.2d, v6.2d
    mov v10.16b, v2.16b
    ldr q19, [x3, #1408]   // 2.6362140569041996e-17
    ldr q20, [x3, #1424]   // -4.007404471238699e-17
    bsl v10.16b, v19.16b, v20.16b
    ldr q19, [x3, #1440]   // -6.23387140834049e-18
    bit v10.16b, v19.16b, v5.16b   // -6.23387140834049e-18
    ldr q20, [x3, #1456]   // -4.017569162593212e-18
    bit v10.16b, v20.16b, v12.16b   // -4.017569162593212e-18
    fsub v11.2d, v7.2d, v4.2d
    fsub v6.2d, v6.2d, v11.2d
    fsub v11.2d, v7.2d, v11.2d
    fsub v11.2d, v4.2d, v11.2d
    fadd v6.2d, v11.2d, v6.2d
    fmls v4.2d, v9.2d, v8.2d
    fmls v4.2d, v3.2d, v8.2d
    fsub v4.2d, v10.2d, v4.2d
    fadd v4.2d, v6.2d, v4.2d
    mov v6.16b, v2.16b
    ldr q19, [x3, #1472]   // 1.6011062739249634e-06
    ldr q20, [x3, #1488]   // 2.3761973137523365e-13
    bsl v6.16b, v19.16b, v20.16b
    ldr q19, [x3, #1504]   // -0.6366197674291636
    bit v6.16b, v19.16b, v5.16b   // -0.6366197674291636
    ldr q20, [x3, #1520]   // -0.37612638903183754
    bit v6.16b, v20.16b, v12.16b   // -0.37612638903183754
    fmul v8.2d, v9.2d, v7.2d
    fadd v10.2d, v8.2d, v6.2d
    mov v11.16b, v2.16b
    ldr q19, [x3, #1536]   // -0.5723649664514543
    ldr q20, [x3, #1552]   // -0.5723649429247011
    bsl v11.16b, v19.16b, v20.16b
    ldr q19, [x3, #1568]   // -1.1283791674717296
    bit v11.16b, v19.16b, v5.16b   // -1.1283791674717296
    ldr q20, [x3, #1584]   // 1.1283791670955126
    bit v11.16b, v20.16b, v12.16b   // 1.1283791670955126
    mov v13.16b, v2.16b
    ldr q19, [x3, #1600]   // 1.1974001857764477e-23
    ldr q20, [x3, #1616]   // -1.1670076950531027e-29
    bsl v13.16b, v19.16b, v20.16b
    ldr q19, [x3, #1632]   // 7.632101915908572e-18
    bit v13.16b, v19.16b, v5.16b   // 7.632101915908572e-18
    ldr q20, [x3, #1648]   // 1.3391897206042552e-17
    bit v13.16b, v20.16b, v12.16b   // 1.3391897206042552e-17
    ldr q19, [x3, #1664]   // 3.070455324587203e-17
    ldr q20, [x3, #1680]   // -2.3984352208056898e-17
    bsl v2.16b, v19.16b, v20.16b
    ldr q19, [x3, #1696]   // 8.089684775596538e-17
    bit v2.16b, v19.16b, v5.16b   // 8.089684775596538e-17
    ldr q20, [x3, #1712]   // 1.5335459613165823e-17
    bit v2.16b, v20.16b, v12.16b   // 1.5335459613165823e-17
    fsub v14.2d, v10.2d, v8.2d
    fsub v6.2d, v6.2d, v14.2d
    fsub v14.2d, v10.2d, v14.2d
    fsub v14.2d, v8.2d, v14.2d
    fadd v6.2d, v14.2d, v6.2d
    fmls v8.2d, v9.2d, v7.2d
    fmls v8.2d, v9.2d, v4.2d
    fmls v8.2d, v3.2d, v7.2d
    fsub v4.2d, v13.2d, v8.2d
    fadd v4.2d, v6.2d, v4.2d
    fmul v6.2d, v9.2d, v10.2d
    fadd v7.2d, v6.2d, v11.2d
    fsub v8.2d, v7.2d, v6.2d
    fsub v11.2d, v11.2d, v8.2d
    fsub v8.2d, v7.2d, v8.2d
    fsub v8.2d, v6.2d, v8.2d
    fadd v8.2d, v8.2d, v11.2d
    fmls v6.2d, v9.2d, v10.2d
    fmls v6.2d, v9.2d, v4.2d
    fmls v6.2d, v3.2d, v10.2d
    fsub v2.2d, v2.2d, v6.2d
    fadd v2.2d, v8.2d, v2.2d
    fneg v4.2d, v1.2d
    bit v4.16b, v7.16b, v5.16b
    fmul v6.2d, v1.2d, v4.2d
    mov v8.16b, v6.16b
    fmls v8.2d, v1.2d, v4.2d
    fadd v4.2d, v7.2d, v6.2d
    fsub v10.2d, v4.2d, v6.2d
    fsub v7.2d, v7.2d, v10.2d
    fsub v10.2d, v4.2d, v10.2d
    fsub v10.2d, v6.2d, v10.2d
    fadd v7.2d, v10.2d, v7.2d
    bit v4.16b, v6.16b, v5.16b
    and v6.16b, v5.16b, v2.16b
    fmls v8.2d, v1.2d, v6.2d
    fsub v2.2d, v2.2d, v8.2d
    fadd v2.2d, v7.2d, v2.2d
    fneg v6.2d, v8.2d
    bit v2.16b, v6.16b, v5.16b
    fadd v6.2d, v4.2d, v2.2d
    fmul v6.2d, v6.2d, v31.d[1]   // 1.4426950408889634
    frintn v6.2d, v6.2d
    fmul v7.2d, v6.2d, v30.d[0]   // -0.693147180559663
    fadd v8.2d, v4.2d, v7.2d
    fmul v10.2d, v6.2d, v30.d[1]   // -2.8235290563031577e-13
    fcvtzs v6.2d, v6.2d
    fadd v11.2d, v8.2d, v10.2d
    fsub v13.2d, v8.2d, v4.2d
    fsub v7.2d, v7.2d, v13.2d
    fsub v13.2d, v8.2d, v13.2d
    fsub v13.2d, v4.2d, v13.2d
    fadd v7.2d, v13.2d, v7.2d
    fadd v7.2d, v2.2d, v7.2d
    fsub v13.2d, v11.2d, v8.2d
    fsub v10.2d, v10.2d, v13.2d
    fsub v13.2d, v11.2d, v13.2d
    fsub v8.2d, v8.2d, v13.2d
    fadd v8.2d, v8.2d, v10.2d
    fadd v7.2d, v7.2d, v8.2d
    fmul v8.2d, v11.2d, v31.d[0]   // 0.16666666666666666
    fadd v10.2d, v24.2d, v8.2d   // 0.5
    mov v13.16b, v8.16b
    fmls v13.2d, v11.2d, v31.d[0]   // 0.16666666666666666
    fmls v13.2d, v7.2d, v31.d[0]   // 0.16666666666666666
    fsub v14.2d, v24.2d, v10.2d   // 0.5
    fadd v8.2d, v8.2d, v14.2d
    fsub v8.2d, v8.2d, v13.2d
    fmul v13.2d, v11.2d, v10.2d
    ldr q19, [x3, #176]   // 27.3
    fcmgt v1.2d, v19.2d, v1.2d   // 27.3
    ldr q14, [x3, #1728]   // 2.7557248009021353e-07
    fmla v14.2d, v11.2d, v28.d[1]   // 2.5052300237826445e-08
    ldr q15, [x3, #1744]   // 0.0416666666666667
    fmla v15.2d, v11.2d, v29.d[0]   // 0.008333333333333347
    fmul v16.2d, v11.2d, v11.2d
    ldr q17, [x3, #1760]   // 2.480158735605815e-05
    fmla v17.2d, v11.2d, v28.d[0]   // 2.7557318923860444e-06
    fmla v17.2d, v16.2d, v14.2d
    mov v14.16b, v13.16b
    fmls v14.2d, v11.2d, v10.2d
    fmls v14.2d, v11.2d, v8.2d
    fmls v14.2d, v7.2d, v10.2d
    ldr q8, [x3, #1776]   // 0.0013888888888867633
    fmla v8.2d, v11.2d, v29.d[1]   // 0.00019841269841480719
    fmla v15.2d, v16.2d, v8.2d
    fmul v8.2d, v16.2d, v16.2d
    fmla v15.2d, v8.2d, v17.2d
    fadd v10.2d, v26.2d, v13.2d   // 1.0
    fsub v17.2d, v26.2d, v10.2d   // 1.0
    fadd v13.2d, v13.2d, v17.2d
    fsub v13.2d, v13.2d, v14.2d
    fmul v14.2d, v8.2d, v8.2d
    ldr q17, [x3, #1792]   // 2.092255183563157e-09
    fmla v17.2d, v11.2d, v27.d[0]   // 1.602472219709932e-10
    fmla v15.2d, v14.2d, v17.2d
    fmul v14.2d, v11.2d, v10.2d
    mov v17.16b, v14.16b
    fmls v17.2d, v11.2d, v10.2d
    fmls v17.2d, v11.2d, v13.2d
    fmls v17.2d, v7.2d, v10.2d
    fmul v10.2d, v8.2d, v15.2d
    fadd v13.2d, v11.2d, v11.2d
    mov v18.16b, v16.16b
    fmls v18.2d, v11.2d, v11.2d
    fmls v18.2d, v7.2d, v13.2d
    fadd v7.2d, v26.2d, v14.2d   // 1.0
    fsub v11.2d, v26.2d, v7.2d   // 1.0
    fadd v11.2d, v14.2d, v11.2d
    fsub v11.2d, v11.2d, v17.2d
    fadd v13.2d, v16.2d, v16.2d
    mov v14.16b, v8.16b
    fmls v14.2d, v16.2d, v16.2d
    fmla v14.2d, v18.2d, v13.2d
    mov v13.16b, v10.16b
    fmls v13.2d, v8.2d, v15.2d
    fmla v13.2d, v14.2d, v15.2d
    fadd v8.2d, v7.2d, v10.2d
    fsub v7.2d, v7.2d, v8.2d
    fadd v7.2d, v10.2d, v7.2d
    fadd v7.2d, v11.2d, v7.2d
    fsub v7.2d, v7.2d, v13.2d
    sshr v10.2d, v6.2d, #1
    sub v6.2d, v6.2d, v10.2d
    add v10.2d, v10.2d, v23.2d   // 1023
    add v6.2d, v23.2d, v6.2d   // 1023
    shl v10.2d, v10.2d, #52
    shl v6.2d, v6.2d, #52
    fmul v8.2d, v8.2d, v10.2d
    fmul v7.2d, v7.2d, v10.2d
    fmul v8.2d, v8.2d, v6.2d
    fmul v6.2d, v6.2d, v7.2d
    ldr q20, [x3, #1808]   // -1000.0
    fcmgt v7.2d, v20.2d, v4.2d   // -1000.0
    bic v8.16b, v8.16b, v7.16b
    bic v6.16b, v6.16b, v7.16b
    fsub v7.2d, v26.2d, v4.2d   // 1.0
    bit v8.16b, v7.16b, v12.16b
    fsub v7.2d, v26.2d, v7.2d   // 1.0
    fsub v4.2d, v7.2d, v4.2d
    fsub v2.2d, v4.2d, v2.2d
    bsl v12.16b, v2.16b, v6.16b
    fmul v2.2d, v9.2d, v8.2d
    mov v4.16b, v2.16b
    fmls v4.2d, v9.2d, v8.2d
    fmls v4.2d, v9.2d, v12.2d
    fmls v4.2d, v3.2d, v8.2d
    bit v2.16b, v8.16b, v5.16b
    fneg v3.2d, v4.2d
    bsl v5.16b, v12.16b, v3.16b
    fadd v2.2d, v2.2d, v5.2d
    and v1.16b, v1.16b, v2.16b
    ldr q19, [x3, #1824]   // 2.0
    fsub v2.2d, v19.2d, v1.2d   // 2.0
    fcmeq v3.2d, v0.2d, v0.2d
    cmlt v0.2d, v0.2d, #0
    bsl v0.16b, v2.16b, v1.16b
    ldr q20, [x3, #1840]   // nan
    eor v1.16b, v3.16b, v20.16b   // nan
    ldr q19, [x3, #1856]   // nan
    bsl v1.16b, v19.16b, v0.16b
    str q1, [x0], #16
2:  subs x2, x2, #2
    b.hs 1b
7:  M_rest f8, 2
    M_leave

// ---- the C library's ----------------------------------------------------------------------
// PyTorch gives the C library's answer for these, and Apple's library rounds in its own way, so
// the answer is asked for there, one number at a time.
.macro M_call name, T, s, sz, fn
    .globl _pk_m_\name\()_\T
    .p2align 4
_pk_m_\name\()_\T:
    cbz x2, 2f
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, x2
1:  ldr \s\()0, [x20], #\sz
    bl \fn
    str \s\()0, [x19], #\sz
    subs x21, x21, #1
    b.ne 1b
    ldp x19, x20, [sp, #16]
    ldr x21, [sp, #32]
    ldp x29, x30, [sp], #48
2:  ret
.endm
    M_call sinh, f4, s, 4, _sinhf
    M_call cosh, f4, s, 4, _coshf
    M_call asinh, f4, s, 4, _asinhf
    M_call acosh, f4, s, 4, _acoshf
    M_call asinh, f8, d, 8, _asinh
    M_call acosh, f8, d, 8, _acosh

// Five functions PyTorch does two vectors at a time, and what is left over, under 8 float32 or 4
// float64, one number at a time with the C library, whose last bit can be another.
//     _pk_m_<name>_one_<T>   every number that second way (what PyTorch does for numbers with a step)
//     _pk_m_<name>_row_<T>   a row both ways, as PyTorch does one whose numbers lie one after the other
M_sigmoidf:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    fneg s0, s0
    bl _expf
    fmov s1, #1.0
    fadd s0, s0, s1
    fdiv s0, s1, s0
    ldp x29, x30, [sp], #16
    ret
M_sigmoid:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    fneg d0, d0
    bl _exp
    fmov d1, #1.0
    fadd d0, d0, d1
    fdiv d0, d1, d0
    ldp x29, x30, [sp], #16
    ret
.macro M_row name, T, s, sz, shift, fn
    M_call \name\()_one, \T, \s, \sz, \fn
    .globl _pk_m_\name\()_row_\T
    .p2align 4
_pk_m_\name\()_row_\T:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    and x9, x2, #-(32 / \sz)
    add x19, x0, x9, lsl #\shift
    add x20, x1, x9, lsl #\shift
    sub x21, x2, x9
    mov x2, x9
    bl _pk_m_\name\()_\T
    mov x0, x19
    mov x1, x20
    mov x2, x21
    ldp x19, x20, [sp, #16]
    ldr x21, [sp, #32]
    ldp x29, x30, [sp], #48
    b _pk_m_\name\()_one_\T
.endm
    M_row sigmoid, f4, s, 4, 2, M_sigmoidf
    M_row exp2, f4, s, 4, 2, _exp2f
    M_row atanh, f4, s, 4, 2, _atanhf
    M_row sigmoid, f8, d, 8, 3, M_sigmoid
    M_row exp2, f8, d, 8, 3, _exp2
    M_row atanh, f8, d, 8, 3, _atanh
    M_row sinh, f8, d, 8, 3, _sinh
    M_row cosh, f8, d, 8, 3, _cosh

// ---- softmax ----------------------------------------------------------------------------------
// One row as PyTorch's softmax over the last dimension does it: the largest number taken off, exp,
// and times 1 / sum. The sum is kept in as many parts as a vector has lanes, so that its roundings
// are PyTorch's: the order of the additions is part of the answer. log_softmax: x - largest - log(sum).

.macro M_peak t, s, lanes, sz      // the largest of x2 numbers at x1, into every lane of v31
    ld1r {v31.\t}, [x1]
    mov v4.16b, v31.16b
    mov v5.16b, v31.16b
    mov v6.16b, v31.16b
    mov x10, x1
    subs x12, x2, #4 * \lanes
    b.lo 2f
1:  ldp q0, q1, [x10], #32
    ldp q2, q3, [x10], #32
    fmax v31.\t, v31.\t, v0.\t
    fmax v4.\t, v4.\t, v1.\t
    fmax v5.\t, v5.\t, v2.\t
    fmax v6.\t, v6.\t, v3.\t
    subs x12, x12, #4 * \lanes
    b.hs 1b
2:  adds x12, x12, #4 * \lanes
    b.eq 4f
3:  ldr \s\()0, [x10], #\sz
    dup v0.\t, v0.\s[0]
    fmax v31.\t, v31.\t, v0.\t
    subs x12, x12, #1
    b.ne 3b
4:  fmax v31.\t, v31.\t, v4.\t
    fmax v5.\t, v5.\t, v6.\t
    fmax v31.\t, v31.\t, v5.\t
    ext v0.16b, v31.16b, v31.16b, #8
    fmax v31.\t, v31.\t, v0.\t
    ext v0.16b, v31.16b, v31.16b, #4 * (\lanes / 4)
    fmax v31.\t, v31.\t, v0.\t
.endm
.macro M_scale t, s, lanes, sz     // x2 numbers at x0 times the one in v30
    subs x2, x2, #8 * \lanes
    b.lo 2f
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    M4\s\().k fmul, 0, 0, v30.\s[0]
    M4\s\().k fmul, 4, 4, v30.\s[0]
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    stp q4, q5, [x0], #32
    stp q6, q7, [x0], #32
    subs x2, x2, #8 * \lanes
    b.hs 1b
2:  adds x2, x2, #8 * \lanes
    b.eq 5f
3:  subs x2, x2, #\lanes
    b.lo 4f
    ldr q0, [x0]
    fmul v0.\t, v0.\t, v30.\s[0]
    str q0, [x0], #16
    b.ne 3b
    b 5f
4:  add x2, x2, #\lanes
6:  ldr \s\()0, [x0]
    fmul \s\()0, \s\()0, \s\()30
    str \s\()0, [x0], #\sz
    subs x2, x2, #1
    b.ne 6b
5:
.endm
.macro M_twice t, s, lanes, sz     // x2 numbers at x1, less v31, less v30, to x0
    subs x2, x2, #4 * \lanes
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    M4\s\().k fsub, 0, 0, v31.\t
    M4\s\().k fsub, 0, 0, v30.\t
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x2, x2, #4 * \lanes
    b.hs 1b
2:  adds x2, x2, #4 * \lanes
    b.eq 5f
6:  ldr \s\()0, [x1], #\sz
    fsub \s\()0, \s\()0, \s\()31
    fsub \s\()0, \s\()0, \s\()30
    str \s\()0, [x0], #\sz
    subs x2, x2, #1
    b.ne 6b
5:
.endm

    .globl _pk_m_softmax_f4
    .p2align 4
_pk_m_softmax_f4:
    M_enter M_k_softmax_f4
    M_peak 4s, s, 4, 4   // v31: the largest, in every lane
    ldr q28, [x3, #0]
    ldr q27, [x3, #16]
    ldr q26, [x3, #32]
    ldr q29, [x3, #128]   // -87.33
    movi v30.2d, #0   // the sums, one a lane
    mov x10, x1
    mov x11, x0
    subs x12, x2, #16
    b.lo 4f
1:  ldp q0, q1, [x10], #32
    ldp q2, q3, [x10], #32
    M4s.k fsub, 0, 0, v31.4s
    fmin v4.4s, v0.4s, v1.4s
    fmin v5.4s, v2.4s, v3.4s
    fmin v4.4s, v4.4s, v5.4s
    fcmge v4.4s, v4.4s, v29.4s   // all of them where the short way will do?
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, LM_softmax_f4_far
    M4s.k fmul, 4, 0, v28.s[0]   // 1.44269502
    M4s.r fadd, 4, v27.4s, 4   // 12582912
    M4s.k fsub, 8, 4, v27.4s   // 12582912
    M4s.k fmls, 0, 8, v28.s[1]   // 0.693145752
    M4s.k fmls, 0, 8, v28.s[2]   // 1.42860677e-06
    M4s.c 8, 48   // 0.00139304355
    M4s.k fmla, 8, 0, v28.s[3]   // 0.000198527618
    M4s.c 12, 64   // 0.00833336078
    M4s.v fmla, 12, 0, 8
    M4s.c 8, 80   // 0.0416664854
    M4s.v fmla, 8, 0, 12
    M4s.c 12, 96   // 0.166666672
    M4s.v fmla, 12, 0, 8
    M4s.c 8, 112   // 0.5
    M4s.v fmla, 8, 0, 12
    M4s.v fmul, 12, 0, 0
    M4s.v fmla, 0, 8, 12
    M4s.r fadd, 0, v26.4s, 0   // 1
    M4s.i shl, 4, 4, 23
    M4s.v add, 0, 0, 4
    stp q0, q1, [x11], #32
    stp q2, q3, [x11], #32
    fadd v30.4s, v30.4s, v0.4s
    fadd v30.4s, v30.4s, v1.4s
    fadd v30.4s, v30.4s, v2.4s
    fadd v30.4s, v30.4s, v3.4s
LM_softmax_f4:
    subs x12, x12, #16
    b.hs 1b
4:  adds x12, x12, #16   // what is left, a vector at a time
    b.eq 8f
3:  subs x12, x12, #4
    b.lo 6f
    ldr q0, [x10], #16
    fsub v0.4s, v0.4s, v31.4s
    fmul v1.4s, v0.4s, v28.s[0]   // 1.44269502
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v28.s[1]   // 0.693145752
    fmls v3.4s, v2.4s, v28.s[2]   // 1.42860677e-06
    ldr q2, [x3, #48]   // 0.00139304355
    fmla v2.4s, v3.4s, v28.s[3]   // 0.000198527618
    ldr q4, [x3, #64]   // 0.00833336078
    fmla v4.4s, v3.4s, v2.4s
    ldr q2, [x3, #80]   // 0.0416664854
    fmla v2.4s, v3.4s, v4.4s
    ldr q4, [x3, #96]   // 0.166666672
    fmla v4.4s, v3.4s, v2.4s
    fmul v2.4s, v3.4s, v3.4s
    ldr q5, [x3, #112]   // 0.5
    fmla v5.4s, v3.4s, v4.4s
    fmla v3.4s, v5.4s, v2.4s
    sshr v2.4s, v1.4s, #1
    sub v1.4s, v1.4s, v2.4s
    ldr q24, [x3, #144]   // 127
    add v2.4s, v2.4s, v24.4s   // 127
    shl v2.4s, v2.4s, #23
    add v1.4s, v24.4s, v1.4s   // 127
    fadd v3.4s, v26.4s, v3.4s   // 1
    shl v1.4s, v1.4s, #23
    fmul v2.4s, v3.4s, v2.4s
    fmul v1.4s, v2.4s, v1.4s
    ldr q25, [x3, #160]   // -104
    fcmgt v2.4s, v25.4s, v0.4s   // -104
    ldr q24, [x3, #176]   // 100
    fcmgt v0.4s, v0.4s, v24.4s   // 100
    bic v1.16b, v1.16b, v2.16b
    ldr q25, [x3, #192]   // inf
    bsl v0.16b, v25.16b, v1.16b
    str q0, [x11], #16
    fadd v30.4s, v30.4s, v0.4s
    cbnz x12, 3b
    b 8f
6:  add x12, x12, #4   // one to three more: the other lanes add nothing
    ldr s0, [x10]
    cmp x12, #2
    b.lo 7f
    ldr d0, [x10]
    b.eq 7f
    add x9, x10, #8
    ld1 {v0.s}[2], [x9]
7:  fsub v0.4s, v0.4s, v31.4s
    fmul v1.4s, v0.4s, v28.s[0]   // 1.44269502
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v28.s[1]   // 0.693145752
    fmls v3.4s, v2.4s, v28.s[2]   // 1.42860677e-06
    ldr q2, [x3, #48]   // 0.00139304355
    fmla v2.4s, v3.4s, v28.s[3]   // 0.000198527618
    ldr q4, [x3, #64]   // 0.00833336078
    fmla v4.4s, v3.4s, v2.4s
    ldr q2, [x3, #80]   // 0.0416664854
    fmla v2.4s, v3.4s, v4.4s
    ldr q4, [x3, #96]   // 0.166666672
    fmla v4.4s, v3.4s, v2.4s
    fmul v2.4s, v3.4s, v3.4s
    ldr q5, [x3, #112]   // 0.5
    fmla v5.4s, v3.4s, v4.4s
    fmla v3.4s, v5.4s, v2.4s
    sshr v2.4s, v1.4s, #1
    sub v1.4s, v1.4s, v2.4s
    ldr q24, [x3, #144]   // 127
    add v2.4s, v2.4s, v24.4s   // 127
    shl v2.4s, v2.4s, #23
    add v1.4s, v24.4s, v1.4s   // 127
    fadd v3.4s, v26.4s, v3.4s   // 1
    shl v1.4s, v1.4s, #23
    fmul v2.4s, v3.4s, v2.4s
    fmul v1.4s, v2.4s, v1.4s
    ldr q25, [x3, #160]   // -104
    fcmgt v2.4s, v25.4s, v0.4s   // -104
    ldr q24, [x3, #176]   // 100
    fcmgt v0.4s, v0.4s, v24.4s   // 100
    bic v1.16b, v1.16b, v2.16b
    ldr q25, [x3, #192]   // inf
    bsl v0.16b, v25.16b, v1.16b
    adr x9, 9f
    sub x9, x9, x12, lsl #2
    ldr q1, [x9]
    and v0.16b, v0.16b, v1.16b
    tbz x12, #1, 7f
    str d0, [x11], #8
    tbz x12, #0, 6f
    mov s1, v0.s[2]
    str s1, [x11]
    b 6f
7:  str s0, [x11]
6:
    fadd v30.4s, v30.4s, v0.4s
8:  cmp x2, #4   // the four sums: (0 + 2) + (1 + 3), or one after the other when there are not four numbers
    ext v1.16b, v30.16b, v30.16b, #8
    b.lo 7f
    fadd v30.4s, v30.4s, v1.4s
    mov s1, v30.s[1]
    fadd s0, s30, s1
    b 6f
7:  mov s2, v30.s[1]
    fadd s0, s30, s2
    fadd s0, s0, s1
6:
    fmov s1, #1.0
    fdiv s30, s1, s0
    M_scale 4s, s, 4, 4   // times 1 / sum
    M_leave
    .long -1, -1, -1, -1   // as many lanes as there are
9:  .long 0, 0, 0, 0
LM_softmax_f4_far:   // the long way: far below the largest, or not numbers
    sub x10, x10, #64
    ldr q4, [x3, #208]   // -104.5
    fmax v5.4s, v0.4s, v1.4s
    fmax v6.4s, v2.4s, v3.4s
    fmax v5.4s, v5.4s, v6.4s
    fcmgt v5.4s, v4.4s, v5.4s
    uminv s5, v5.4s
    fmov w9, s5
    cbz w9, 10f
    add x10, x10, #64   // all of them so far that e^x is 0
    stp xzr, xzr, [x11], #16
    stp xzr, xzr, [x11], #16
    stp xzr, xzr, [x11], #16
    stp xzr, xzr, [x11], #16
    b LM_softmax_f4
10: mov x13, #4
11: ldr q0, [x10], #16
    fsub v0.4s, v0.4s, v31.4s
    fmul v1.4s, v0.4s, v28.s[0]   // 1.44269502
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v28.s[1]   // 0.693145752
    fmls v3.4s, v2.4s, v28.s[2]   // 1.42860677e-06
    ldr q2, [x3, #48]   // 0.00139304355
    fmla v2.4s, v3.4s, v28.s[3]   // 0.000198527618
    ldr q4, [x3, #64]   // 0.00833336078
    fmla v4.4s, v3.4s, v2.4s
    ldr q2, [x3, #80]   // 0.0416664854
    fmla v2.4s, v3.4s, v4.4s
    ldr q4, [x3, #96]   // 0.166666672
    fmla v4.4s, v3.4s, v2.4s
    fmul v2.4s, v3.4s, v3.4s
    ldr q5, [x3, #112]   // 0.5
    fmla v5.4s, v3.4s, v4.4s
    fmla v3.4s, v5.4s, v2.4s
    sshr v2.4s, v1.4s, #1
    sub v1.4s, v1.4s, v2.4s
    ldr q24, [x3, #144]   // 127
    add v2.4s, v2.4s, v24.4s   // 127
    shl v2.4s, v2.4s, #23
    add v1.4s, v24.4s, v1.4s   // 127
    fadd v3.4s, v26.4s, v3.4s   // 1
    shl v1.4s, v1.4s, #23
    fmul v2.4s, v3.4s, v2.4s
    fmul v1.4s, v2.4s, v1.4s
    ldr q25, [x3, #160]   // -104
    fcmgt v2.4s, v25.4s, v0.4s   // -104
    ldr q24, [x3, #176]   // 100
    fcmgt v0.4s, v0.4s, v24.4s   // 100
    bic v1.16b, v1.16b, v2.16b
    ldr q25, [x3, #192]   // inf
    bsl v0.16b, v25.16b, v1.16b
    str q0, [x11], #16
    fadd v30.4s, v30.4s, v0.4s
    subs x13, x13, #1
    b.ne 11b
    b LM_softmax_f4

    .globl _pk_m_log_softmax_f4
    .p2align 4
_pk_m_log_softmax_f4:
    M_enter M_k_log_softmax_f4
    M_peak 4s, s, 4, 4   // v31: the largest, in every lane
    ldr q28, [x3, #0]
    ldr q27, [x3, #16]
    ldr q26, [x3, #32]
    ldr q29, [x3, #128]   // -87.33
    movi v30.2d, #0   // the sums, one a lane
    mov x10, x1
    mov x11, x0
    subs x12, x2, #16
    b.lo 4f
1:  ldp q0, q1, [x10], #32
    ldp q2, q3, [x10], #32
    M4s.k fsub, 0, 0, v31.4s
    fmin v4.4s, v0.4s, v1.4s
    fmin v5.4s, v2.4s, v3.4s
    fmin v4.4s, v4.4s, v5.4s
    fcmge v4.4s, v4.4s, v29.4s   // all of them where the short way will do?
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, LM_log_softmax_f4_far
    M4s.k fmul, 4, 0, v28.s[0]   // 1.44269502
    M4s.r fadd, 4, v27.4s, 4   // 12582912
    M4s.k fsub, 8, 4, v27.4s   // 12582912
    M4s.k fmls, 0, 8, v28.s[1]   // 0.693145752
    M4s.k fmls, 0, 8, v28.s[2]   // 1.42860677e-06
    M4s.c 8, 48   // 0.00139304355
    M4s.k fmla, 8, 0, v28.s[3]   // 0.000198527618
    M4s.c 12, 64   // 0.00833336078
    M4s.v fmla, 12, 0, 8
    M4s.c 8, 80   // 0.0416664854
    M4s.v fmla, 8, 0, 12
    M4s.c 12, 96   // 0.166666672
    M4s.v fmla, 12, 0, 8
    M4s.c 8, 112   // 0.5
    M4s.v fmla, 8, 0, 12
    M4s.v fmul, 12, 0, 0
    M4s.v fmla, 0, 8, 12
    M4s.r fadd, 0, v26.4s, 0   // 1
    M4s.i shl, 4, 4, 23
    M4s.v add, 0, 0, 4
    fadd v30.4s, v30.4s, v0.4s
    fadd v30.4s, v30.4s, v1.4s
    fadd v30.4s, v30.4s, v2.4s
    fadd v30.4s, v30.4s, v3.4s
LM_log_softmax_f4:
    subs x12, x12, #16
    b.hs 1b
4:  adds x12, x12, #16   // what is left, a vector at a time
    b.eq 8f
3:  subs x12, x12, #4
    b.lo 6f
    ldr q0, [x10], #16
    fsub v0.4s, v0.4s, v31.4s
    fmul v1.4s, v0.4s, v28.s[0]   // 1.44269502
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v28.s[1]   // 0.693145752
    fmls v3.4s, v2.4s, v28.s[2]   // 1.42860677e-06
    ldr q2, [x3, #48]   // 0.00139304355
    fmla v2.4s, v3.4s, v28.s[3]   // 0.000198527618
    ldr q4, [x3, #64]   // 0.00833336078
    fmla v4.4s, v3.4s, v2.4s
    ldr q2, [x3, #80]   // 0.0416664854
    fmla v2.4s, v3.4s, v4.4s
    ldr q4, [x3, #96]   // 0.166666672
    fmla v4.4s, v3.4s, v2.4s
    fmul v2.4s, v3.4s, v3.4s
    ldr q5, [x3, #112]   // 0.5
    fmla v5.4s, v3.4s, v4.4s
    fmla v3.4s, v5.4s, v2.4s
    sshr v2.4s, v1.4s, #1
    sub v1.4s, v1.4s, v2.4s
    ldr q24, [x3, #144]   // 127
    add v2.4s, v2.4s, v24.4s   // 127
    shl v2.4s, v2.4s, #23
    add v1.4s, v24.4s, v1.4s   // 127
    fadd v3.4s, v26.4s, v3.4s   // 1
    shl v1.4s, v1.4s, #23
    fmul v2.4s, v3.4s, v2.4s
    fmul v1.4s, v2.4s, v1.4s
    ldr q25, [x3, #160]   // -104
    fcmgt v2.4s, v25.4s, v0.4s   // -104
    ldr q24, [x3, #176]   // 100
    fcmgt v0.4s, v0.4s, v24.4s   // 100
    bic v1.16b, v1.16b, v2.16b
    ldr q25, [x3, #192]   // inf
    bsl v0.16b, v25.16b, v1.16b
    fadd v30.4s, v30.4s, v0.4s
    cbnz x12, 3b
    b 8f
6:  add x12, x12, #4   // one to three more: the other lanes add nothing
    ldr s0, [x10]
    cmp x12, #2
    b.lo 7f
    ldr d0, [x10]
    b.eq 7f
    add x9, x10, #8
    ld1 {v0.s}[2], [x9]
7:  fsub v0.4s, v0.4s, v31.4s
    fmul v1.4s, v0.4s, v28.s[0]   // 1.44269502
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v28.s[1]   // 0.693145752
    fmls v3.4s, v2.4s, v28.s[2]   // 1.42860677e-06
    ldr q2, [x3, #48]   // 0.00139304355
    fmla v2.4s, v3.4s, v28.s[3]   // 0.000198527618
    ldr q4, [x3, #64]   // 0.00833336078
    fmla v4.4s, v3.4s, v2.4s
    ldr q2, [x3, #80]   // 0.0416664854
    fmla v2.4s, v3.4s, v4.4s
    ldr q4, [x3, #96]   // 0.166666672
    fmla v4.4s, v3.4s, v2.4s
    fmul v2.4s, v3.4s, v3.4s
    ldr q5, [x3, #112]   // 0.5
    fmla v5.4s, v3.4s, v4.4s
    fmla v3.4s, v5.4s, v2.4s
    sshr v2.4s, v1.4s, #1
    sub v1.4s, v1.4s, v2.4s
    ldr q24, [x3, #144]   // 127
    add v2.4s, v2.4s, v24.4s   // 127
    shl v2.4s, v2.4s, #23
    add v1.4s, v24.4s, v1.4s   // 127
    fadd v3.4s, v26.4s, v3.4s   // 1
    shl v1.4s, v1.4s, #23
    fmul v2.4s, v3.4s, v2.4s
    fmul v1.4s, v2.4s, v1.4s
    ldr q25, [x3, #160]   // -104
    fcmgt v2.4s, v25.4s, v0.4s   // -104
    ldr q24, [x3, #176]   // 100
    fcmgt v0.4s, v0.4s, v24.4s   // 100
    bic v1.16b, v1.16b, v2.16b
    ldr q25, [x3, #192]   // inf
    bsl v0.16b, v25.16b, v1.16b
    adr x9, 9f
    sub x9, x9, x12, lsl #2
    ldr q1, [x9]
    and v0.16b, v0.16b, v1.16b
    fadd v30.4s, v30.4s, v0.4s
8:  cmp x2, #4   // the four sums: (0 + 2) + (1 + 3), or one after the other when there are not four numbers
    ext v1.16b, v30.16b, v30.16b, #8
    b.lo 7f
    fadd v30.4s, v30.4s, v1.4s
    mov s1, v30.s[1]
    fadd s0, s30, s1
    b 6f
7:  mov s2, v30.s[1]
    fadd s0, s30, s2
    fadd s0, s0, s1
6:
    dup v0.4s, v0.s[0]   // its log
    ldr q24, [x3, #208]   // 1.84467441e+19
    fmul v1.4s, v0.4s, v24.4s   // 1.84467441e+19
    ldr q25, [x3, #224]   // 1.17549435e-38
    fcmgt v2.4s, v25.4s, v0.4s   // 1.17549435e-38
    bif v1.16b, v0.16b, v2.16b
    ldr q24, [x3, #240]   // 1.33333337
    fmul v3.4s, v1.4s, v24.4s   // 1.33333337
    ushr v3.4s, v3.4s, #23
    ldr q25, [x3, #256]   // 255
    and v3.16b, v3.16b, v25.16b   // 255
    ldr q24, [x3, #144]   // 127
    sub v3.4s, v3.4s, v24.4s   // 127
    shl v4.4s, v3.4s, #23
    sub v1.4s, v1.4s, v4.4s
    ldr q25, [x3, #272]   // 64
    sub v4.4s, v3.4s, v25.4s   // 64
    bsl v2.16b, v4.16b, v3.16b
    scvtf v2.4s, v2.4s
    fadd v3.4s, v1.4s, v26.4s   // 1
    ldr q24, [x3, #288]   // -1
    fadd v4.4s, v1.4s, v24.4s   // -1
    fsub v5.4s, v3.4s, v26.4s   // 1
    fdiv v6.4s, v26.4s, v3.4s   // 1
    fsub v7.4s, v3.4s, v5.4s
    fsub v5.4s, v1.4s, v5.4s
    fsub v7.4s, v26.4s, v7.4s   // 1
    fadd v5.4s, v7.4s, v5.4s
    mov v7.16b, v26.16b
    fmls v7.4s, v3.4s, v6.4s
    fmls v7.4s, v5.4s, v6.4s
    fmul v3.4s, v4.4s, v6.4s
    fsub v5.4s, v4.4s, v24.4s   // -1
    fsub v1.4s, v1.4s, v5.4s
    fsub v5.4s, v4.4s, v5.4s
    fsub v5.4s, v24.4s, v5.4s   // -1
    fadd v1.4s, v5.4s, v1.4s
    fneg v5.4s, v3.4s
    fmla v5.4s, v4.4s, v6.4s
    fmla v5.4s, v1.4s, v6.4s
    fmla v5.4s, v3.4s, v7.4s
    fmul v1.4s, v3.4s, v3.4s
    ldr q25, [x3, #304]   // 0.302729487
    ldr q4, [x3, #320]   // 0.399610817
    fmla v4.4s, v1.4s, v25.4s   // 0.302729487
    ldr q6, [x3, #336]   // 0.666669488
    fmla v6.4s, v1.4s, v4.4s
    fmul v1.4s, v3.4s, v1.4s
    fmul v1.4s, v6.4s, v1.4s
    ldr q24, [x3, #352]   // 2
    fmul v3.4s, v3.4s, v24.4s   // 2
    fmul v4.4s, v5.4s, v24.4s   // 2
    ldr q25, [x3, #368]   // 0.693147182
    fmul v5.4s, v2.4s, v25.4s   // 0.693147182
    fneg v6.4s, v5.4s
    fmla v6.4s, v2.4s, v25.4s   // 0.693147182
    ldr q24, [x3, #384]   // -1.90465421e-09
    fmla v6.4s, v2.4s, v24.4s   // -1.90465421e-09
    fadd v2.4s, v5.4s, v3.4s
    fsub v5.4s, v5.4s, v2.4s
    fadd v3.4s, v3.4s, v5.4s
    fadd v3.4s, v6.4s, v3.4s
    fadd v3.4s, v4.4s, v3.4s
    fadd v4.4s, v2.4s, v1.4s
    fsub v2.4s, v2.4s, v4.4s
    fadd v1.4s, v1.4s, v2.4s
    fadd v1.4s, v3.4s, v1.4s
    fadd v1.4s, v4.4s, v1.4s
    fcmeq v2.4s, v0.4s, v0.4s
    ldr q25, [x3, #400]   // nan
    eor v2.16b, v2.16b, v25.16b   // nan
    fcmlt v3.4s, v0.4s, #0.0
    orr v2.16b, v3.16b, v2.16b
    ldr q24, [x3, #192]   // inf
    fcmeq v3.4s, v0.4s, v24.4s   // inf
    bsl v3.16b, v24.16b, v1.16b
    ldr q25, [x3, #416]   // nan
    bsl v2.16b, v25.16b, v3.16b
    fcmeq v0.4s, v0.4s, #0.0
    ldr q24, [x3, #432]   // -inf
    bsl v0.16b, v24.16b, v2.16b
    dup v30.4s, v0.s[0]
    M_twice 4s, s, 4, 4   // x - largest - log of the sum
    M_leave
    .long -1, -1, -1, -1   // as many lanes as there are
9:  .long 0, 0, 0, 0
LM_log_softmax_f4_far:   // the long way: far below the largest, or not numbers
    sub x10, x10, #64
    ldr q4, [x3, #448]   // -104.5
    fmax v5.4s, v0.4s, v1.4s
    fmax v6.4s, v2.4s, v3.4s
    fmax v5.4s, v5.4s, v6.4s
    fcmgt v5.4s, v4.4s, v5.4s
    uminv s5, v5.4s
    fmov w9, s5
    cbz w9, 10f
    add x10, x10, #64   // all of them so far that e^x is 0
    b LM_log_softmax_f4
10: mov x13, #4
11: ldr q0, [x10], #16
    fsub v0.4s, v0.4s, v31.4s
    fmul v1.4s, v0.4s, v28.s[0]   // 1.44269502
    fcvtns v1.4s, v1.4s
    scvtf v2.4s, v1.4s
    mov v3.16b, v0.16b
    fmls v3.4s, v2.4s, v28.s[1]   // 0.693145752
    fmls v3.4s, v2.4s, v28.s[2]   // 1.42860677e-06
    ldr q2, [x3, #48]   // 0.00139304355
    fmla v2.4s, v3.4s, v28.s[3]   // 0.000198527618
    ldr q4, [x3, #64]   // 0.00833336078
    fmla v4.4s, v3.4s, v2.4s
    ldr q2, [x3, #80]   // 0.0416664854
    fmla v2.4s, v3.4s, v4.4s
    ldr q4, [x3, #96]   // 0.166666672
    fmla v4.4s, v3.4s, v2.4s
    fmul v2.4s, v3.4s, v3.4s
    ldr q5, [x3, #112]   // 0.5
    fmla v5.4s, v3.4s, v4.4s
    fmla v3.4s, v5.4s, v2.4s
    sshr v2.4s, v1.4s, #1
    sub v1.4s, v1.4s, v2.4s
    ldr q24, [x3, #144]   // 127
    add v2.4s, v2.4s, v24.4s   // 127
    shl v2.4s, v2.4s, #23
    add v1.4s, v24.4s, v1.4s   // 127
    fadd v3.4s, v26.4s, v3.4s   // 1
    shl v1.4s, v1.4s, #23
    fmul v2.4s, v3.4s, v2.4s
    fmul v1.4s, v2.4s, v1.4s
    ldr q25, [x3, #160]   // -104
    fcmgt v2.4s, v25.4s, v0.4s   // -104
    ldr q24, [x3, #176]   // 100
    fcmgt v0.4s, v0.4s, v24.4s   // 100
    bic v1.16b, v1.16b, v2.16b
    ldr q25, [x3, #192]   // inf
    bsl v0.16b, v25.16b, v1.16b
    fadd v30.4s, v30.4s, v0.4s
    subs x13, x13, #1
    b.ne 11b
    b LM_log_softmax_f4

    .globl _pk_m_softmax_f8
    .p2align 4
_pk_m_softmax_f8:
    M_enter M_k_softmax_f8
    M_peak 2d, d, 2, 8   // v31: the largest, in every lane
    ldr q28, [x3, #0]
    ldr q27, [x3, #16]
    ldr q26, [x3, #32]
    ldr q25, [x3, #48]
    ldr q29, [x3, #192]   // -708.0
    movi v30.2d, #0   // the sums, one a lane
    mov x10, x1
    mov x11, x0
    subs x12, x2, #8
    b.lo 4f
1:  ldp q0, q1, [x10], #32
    ldp q2, q3, [x10], #32
    M4d.k fsub, 0, 0, v31.2d
    fmin v4.2d, v0.2d, v1.2d
    fmin v5.2d, v2.2d, v3.2d
    fmin v4.2d, v4.2d, v5.2d
    fcmge v4.2d, v4.2d, v29.2d   // all of them where the short way will do?
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, LM_softmax_f8_far
    M4d.k fmul, 4, 0, v28.d[0]   // 1.4426950408889634
    ldr q24, [x3, #64]   // 6755399441055744.0
    M4d.r fadd, 4, v24.2d, 4   // 6755399441055744.0
    M4d.k fsub, 8, 4, v24.2d   // 6755399441055744.0
    M4d.k fmls, 0, 8, v28.d[1]   // 0.693147180559663
    M4d.k fmls, 0, 8, v27.d[0]   // 2.8235290563031577e-13
    M4d.c 8, 80   // 2.7557234020253882e-06
    M4d.k fmla, 8, 0, v25.d[0]   // 2.755762628169491e-07
    M4d.c 12, 96   // 0.008333333333314938
    M4d.k fmla, 12, 0, v26.d[0]   // 0.0013888888889144978
    M4d.c 16, 112   // 0.00019841269898558658
    M4d.k fmla, 16, 0, v26.d[1]   // 2.4801586874796863e-05
    M4d.v fmul, 20, 0, 0
    M4d.v fmla, 16, 20, 8
    M4d.c 8, 128   // 0.1666666666666669
    M4d.k fmla, 8, 0, v27.d[1]   // 0.041666666666666026
    M4d.v fmla, 8, 20, 12
    M4d.v fmul, 12, 20, 20
    M4d.v fmla, 8, 12, 16
    M4d.v fmul, 12, 12, 12
    M4d.c 16, 144   // 2.511210703042288e-08
    M4d.k fmla, 16, 0, v25.d[1]   // 2.0812763782371645e-09
    M4d.v fmla, 8, 12, 16
    M4d.c 12, 160   // 0.5
    M4d.v fmla, 12, 0, 8
    M4d.c 8, 176   // 1.0
    M4d.v fmla, 8, 0, 12
    M4d.i shl, 4, 4, 52
    M4d.c 12, 176   // 1.0
    M4d.v fmla, 12, 0, 8
    M4d.v add, 0, 12, 4
    stp q0, q1, [x11], #32
    stp q2, q3, [x11], #32
    fadd v30.2d, v30.2d, v0.2d
    fadd v30.2d, v30.2d, v1.2d
    fadd v30.2d, v30.2d, v2.2d
    fadd v30.2d, v30.2d, v3.2d
LM_softmax_f8:
    subs x12, x12, #8
    b.hs 1b
4:  adds x12, x12, #8   // what is left, a vector at a time
    b.eq 8f
3:  subs x12, x12, #2
    b.lo 6f
    ldr q0, [x10], #16
    fsub v0.2d, v0.2d, v31.2d
    fmul v1.2d, v0.2d, v28.d[0]   // 1.4426950408889634
    frintn v1.2d, v1.2d
    mov v2.16b, v0.16b
    fmls v2.2d, v1.2d, v28.d[1]   // 0.693147180559663
    fmls v2.2d, v1.2d, v27.d[0]   // 2.8235290563031577e-13
    fmul v3.2d, v2.2d, v2.2d
    ldr q4, [x3, #128]   // 0.1666666666666669
    fmla v4.2d, v2.2d, v27.d[1]   // 0.041666666666666026
    ldr q5, [x3, #112]   // 0.00019841269898558658
    fmla v5.2d, v2.2d, v26.d[1]   // 2.4801586874796863e-05
    ldr q6, [x3, #96]   // 0.008333333333314938
    fmla v6.2d, v2.2d, v26.d[0]   // 0.0013888888889144978
    fmla v4.2d, v3.2d, v6.2d
    ldr q6, [x3, #80]   // 2.7557234020253882e-06
    fmla v6.2d, v2.2d, v25.d[0]   // 2.755762628169491e-07
    fmla v5.2d, v3.2d, v6.2d
    fmul v3.2d, v3.2d, v3.2d
    fmla v4.2d, v3.2d, v5.2d
    fmul v3.2d, v3.2d, v3.2d
    ldr q5, [x3, #144]   // 2.511210703042288e-08
    fmla v5.2d, v2.2d, v25.d[1]   // 2.0812763782371645e-09
    fmla v4.2d, v3.2d, v5.2d
    fcvtzs v1.2d, v1.2d
    ldr q3, [x3, #160]   // 0.5
    fmla v3.2d, v2.2d, v4.2d
    sshr v4.2d, v1.2d, #1
    sub v1.2d, v1.2d, v4.2d
    ldr q23, [x3, #208]   // 1023
    add v4.2d, v4.2d, v23.2d   // 1023
    ldr q5, [x3, #176]   // 1.0
    fmla v5.2d, v2.2d, v3.2d
    ldr q3, [x3, #176]   // 1.0
    fmla v3.2d, v2.2d, v5.2d
    add v1.2d, v23.2d, v1.2d   // 1023
    shl v2.2d, v4.2d, #52
    fmul v2.2d, v3.2d, v2.2d
    shl v1.2d, v1.2d, #52
    fmul v1.2d, v2.2d, v1.2d
    ldr q24, [x3, #224]   // 709.782712893384
    fcmgt v2.2d, v0.2d, v24.2d   // 709.782712893384
    ldr q23, [x3, #240]   // inf
    bsl v2.16b, v23.16b, v1.16b
    ldr q24, [x3, #256]   // -1000.0
    fcmgt v0.2d, v24.2d, v0.2d   // -1000.0
    bic v0.16b, v2.16b, v0.16b
    str q0, [x11], #16
    fadd v30.2d, v30.2d, v0.2d
    cbnz x12, 3b
    b 8f
6:  ldr d0, [x10]   // one more
    fsub d0, d0, d31
    fmul v1.2d, v0.2d, v28.d[0]   // 1.4426950408889634
    frintn v1.2d, v1.2d
    mov v2.16b, v0.16b
    fmls v2.2d, v1.2d, v28.d[1]   // 0.693147180559663
    fmls v2.2d, v1.2d, v27.d[0]   // 2.8235290563031577e-13
    fmul v3.2d, v2.2d, v2.2d
    ldr q4, [x3, #128]   // 0.1666666666666669
    fmla v4.2d, v2.2d, v27.d[1]   // 0.041666666666666026
    ldr q5, [x3, #112]   // 0.00019841269898558658
    fmla v5.2d, v2.2d, v26.d[1]   // 2.4801586874796863e-05
    ldr q6, [x3, #96]   // 0.008333333333314938
    fmla v6.2d, v2.2d, v26.d[0]   // 0.0013888888889144978
    fmla v4.2d, v3.2d, v6.2d
    ldr q6, [x3, #80]   // 2.7557234020253882e-06
    fmla v6.2d, v2.2d, v25.d[0]   // 2.755762628169491e-07
    fmla v5.2d, v3.2d, v6.2d
    fmul v3.2d, v3.2d, v3.2d
    fmla v4.2d, v3.2d, v5.2d
    fmul v3.2d, v3.2d, v3.2d
    ldr q5, [x3, #144]   // 2.511210703042288e-08
    fmla v5.2d, v2.2d, v25.d[1]   // 2.0812763782371645e-09
    fmla v4.2d, v3.2d, v5.2d
    fcvtzs v1.2d, v1.2d
    ldr q3, [x3, #160]   // 0.5
    fmla v3.2d, v2.2d, v4.2d
    sshr v4.2d, v1.2d, #1
    sub v1.2d, v1.2d, v4.2d
    ldr q23, [x3, #208]   // 1023
    add v4.2d, v4.2d, v23.2d   // 1023
    ldr q5, [x3, #176]   // 1.0
    fmla v5.2d, v2.2d, v3.2d
    ldr q3, [x3, #176]   // 1.0
    fmla v3.2d, v2.2d, v5.2d
    add v1.2d, v23.2d, v1.2d   // 1023
    shl v2.2d, v4.2d, #52
    fmul v2.2d, v3.2d, v2.2d
    shl v1.2d, v1.2d, #52
    fmul v1.2d, v2.2d, v1.2d
    ldr q24, [x3, #224]   // 709.782712893384
    fcmgt v2.2d, v0.2d, v24.2d   // 709.782712893384
    ldr q23, [x3, #240]   // inf
    bsl v2.16b, v23.16b, v1.16b
    ldr q24, [x3, #256]   // -1000.0
    fcmgt v0.2d, v24.2d, v0.2d   // -1000.0
    bic v0.16b, v2.16b, v0.16b
    fmov d0, d0   // the other lane adds nothing
    str d0, [x11]
    fadd v30.2d, v30.2d, v0.2d
8:  faddp d0, v30.2d
    fmov d1, #1.0
    fdiv d30, d1, d0
    M_scale 2d, d, 2, 8   // times 1 / sum
    M_leave
LM_softmax_f8_far:   // the long way: far below the largest, or not numbers
    sub x10, x10, #64
    ldr q4, [x3, #272]   // -1001.0
    fmax v5.2d, v0.2d, v1.2d
    fmax v6.2d, v2.2d, v3.2d
    fmax v5.2d, v5.2d, v6.2d
    fcmgt v5.2d, v4.2d, v5.2d
    uminv s5, v5.4s
    fmov w9, s5
    cbz w9, 10f
    add x10, x10, #64   // all of them so far that e^x is 0
    stp xzr, xzr, [x11], #16
    stp xzr, xzr, [x11], #16
    stp xzr, xzr, [x11], #16
    stp xzr, xzr, [x11], #16
    b LM_softmax_f8
10: mov x13, #4
11: ldr q0, [x10], #16
    fsub v0.2d, v0.2d, v31.2d
    fmul v1.2d, v0.2d, v28.d[0]   // 1.4426950408889634
    frintn v1.2d, v1.2d
    mov v2.16b, v0.16b
    fmls v2.2d, v1.2d, v28.d[1]   // 0.693147180559663
    fmls v2.2d, v1.2d, v27.d[0]   // 2.8235290563031577e-13
    fmul v3.2d, v2.2d, v2.2d
    ldr q4, [x3, #128]   // 0.1666666666666669
    fmla v4.2d, v2.2d, v27.d[1]   // 0.041666666666666026
    ldr q5, [x3, #112]   // 0.00019841269898558658
    fmla v5.2d, v2.2d, v26.d[1]   // 2.4801586874796863e-05
    ldr q6, [x3, #96]   // 0.008333333333314938
    fmla v6.2d, v2.2d, v26.d[0]   // 0.0013888888889144978
    fmla v4.2d, v3.2d, v6.2d
    ldr q6, [x3, #80]   // 2.7557234020253882e-06
    fmla v6.2d, v2.2d, v25.d[0]   // 2.755762628169491e-07
    fmla v5.2d, v3.2d, v6.2d
    fmul v3.2d, v3.2d, v3.2d
    fmla v4.2d, v3.2d, v5.2d
    fmul v3.2d, v3.2d, v3.2d
    ldr q5, [x3, #144]   // 2.511210703042288e-08
    fmla v5.2d, v2.2d, v25.d[1]   // 2.0812763782371645e-09
    fmla v4.2d, v3.2d, v5.2d
    fcvtzs v1.2d, v1.2d
    ldr q3, [x3, #160]   // 0.5
    fmla v3.2d, v2.2d, v4.2d
    sshr v4.2d, v1.2d, #1
    sub v1.2d, v1.2d, v4.2d
    ldr q23, [x3, #208]   // 1023
    add v4.2d, v4.2d, v23.2d   // 1023
    ldr q5, [x3, #176]   // 1.0
    fmla v5.2d, v2.2d, v3.2d
    ldr q3, [x3, #176]   // 1.0
    fmla v3.2d, v2.2d, v5.2d
    add v1.2d, v23.2d, v1.2d   // 1023
    shl v2.2d, v4.2d, #52
    fmul v2.2d, v3.2d, v2.2d
    shl v1.2d, v1.2d, #52
    fmul v1.2d, v2.2d, v1.2d
    ldr q24, [x3, #224]   // 709.782712893384
    fcmgt v2.2d, v0.2d, v24.2d   // 709.782712893384
    ldr q23, [x3, #240]   // inf
    bsl v2.16b, v23.16b, v1.16b
    ldr q24, [x3, #256]   // -1000.0
    fcmgt v0.2d, v24.2d, v0.2d   // -1000.0
    bic v0.16b, v2.16b, v0.16b
    str q0, [x11], #16
    fadd v30.2d, v30.2d, v0.2d
    subs x13, x13, #1
    b.ne 11b
    b LM_softmax_f8

    .globl _pk_m_log_softmax_f8
    .p2align 4
_pk_m_log_softmax_f8:
    M_enter M_k_log_softmax_f8
    M_peak 2d, d, 2, 8   // v31: the largest, in every lane
    ldr q28, [x3, #0]
    ldr q27, [x3, #16]
    ldr q26, [x3, #32]
    ldr q25, [x3, #48]
    ldr q29, [x3, #192]   // -708.0
    movi v30.2d, #0   // the sums, one a lane
    mov x10, x1
    mov x11, x0
    subs x12, x2, #8
    b.lo 4f
1:  ldp q0, q1, [x10], #32
    ldp q2, q3, [x10], #32
    M4d.k fsub, 0, 0, v31.2d
    fmin v4.2d, v0.2d, v1.2d
    fmin v5.2d, v2.2d, v3.2d
    fmin v4.2d, v4.2d, v5.2d
    fcmge v4.2d, v4.2d, v29.2d   // all of them where the short way will do?
    uminv s4, v4.4s
    fmov w9, s4
    cbz w9, LM_log_softmax_f8_far
    M4d.k fmul, 4, 0, v28.d[0]   // 1.4426950408889634
    ldr q24, [x3, #64]   // 6755399441055744.0
    M4d.r fadd, 4, v24.2d, 4   // 6755399441055744.0
    M4d.k fsub, 8, 4, v24.2d   // 6755399441055744.0
    M4d.k fmls, 0, 8, v28.d[1]   // 0.693147180559663
    M4d.k fmls, 0, 8, v27.d[0]   // 2.8235290563031577e-13
    M4d.c 8, 80   // 2.7557234020253882e-06
    M4d.k fmla, 8, 0, v25.d[0]   // 2.755762628169491e-07
    M4d.c 12, 96   // 0.008333333333314938
    M4d.k fmla, 12, 0, v26.d[0]   // 0.0013888888889144978
    M4d.c 16, 112   // 0.00019841269898558658
    M4d.k fmla, 16, 0, v26.d[1]   // 2.4801586874796863e-05
    M4d.v fmul, 20, 0, 0
    M4d.v fmla, 16, 20, 8
    M4d.c 8, 128   // 0.1666666666666669
    M4d.k fmla, 8, 0, v27.d[1]   // 0.041666666666666026
    M4d.v fmla, 8, 20, 12
    M4d.v fmul, 12, 20, 20
    M4d.v fmla, 8, 12, 16
    M4d.v fmul, 12, 12, 12
    M4d.c 16, 144   // 2.511210703042288e-08
    M4d.k fmla, 16, 0, v25.d[1]   // 2.0812763782371645e-09
    M4d.v fmla, 8, 12, 16
    M4d.c 12, 160   // 0.5
    M4d.v fmla, 12, 0, 8
    M4d.c 8, 176   // 1.0
    M4d.v fmla, 8, 0, 12
    M4d.i shl, 4, 4, 52
    M4d.c 12, 176   // 1.0
    M4d.v fmla, 12, 0, 8
    M4d.v add, 0, 12, 4
    fadd v30.2d, v30.2d, v0.2d
    fadd v30.2d, v30.2d, v1.2d
    fadd v30.2d, v30.2d, v2.2d
    fadd v30.2d, v30.2d, v3.2d
LM_log_softmax_f8:
    subs x12, x12, #8
    b.hs 1b
4:  adds x12, x12, #8   // what is left, a vector at a time
    b.eq 8f
3:  subs x12, x12, #2
    b.lo 6f
    ldr q0, [x10], #16
    fsub v0.2d, v0.2d, v31.2d
    fmul v1.2d, v0.2d, v28.d[0]   // 1.4426950408889634
    frintn v1.2d, v1.2d
    mov v2.16b, v0.16b
    fmls v2.2d, v1.2d, v28.d[1]   // 0.693147180559663
    fmls v2.2d, v1.2d, v27.d[0]   // 2.8235290563031577e-13
    fmul v3.2d, v2.2d, v2.2d
    ldr q4, [x3, #128]   // 0.1666666666666669
    fmla v4.2d, v2.2d, v27.d[1]   // 0.041666666666666026
    ldr q5, [x3, #112]   // 0.00019841269898558658
    fmla v5.2d, v2.2d, v26.d[1]   // 2.4801586874796863e-05
    ldr q6, [x3, #96]   // 0.008333333333314938
    fmla v6.2d, v2.2d, v26.d[0]   // 0.0013888888889144978
    fmla v4.2d, v3.2d, v6.2d
    ldr q6, [x3, #80]   // 2.7557234020253882e-06
    fmla v6.2d, v2.2d, v25.d[0]   // 2.755762628169491e-07
    fmla v5.2d, v3.2d, v6.2d
    fmul v3.2d, v3.2d, v3.2d
    fmla v4.2d, v3.2d, v5.2d
    fmul v3.2d, v3.2d, v3.2d
    ldr q5, [x3, #144]   // 2.511210703042288e-08
    fmla v5.2d, v2.2d, v25.d[1]   // 2.0812763782371645e-09
    fmla v4.2d, v3.2d, v5.2d
    fcvtzs v1.2d, v1.2d
    ldr q3, [x3, #160]   // 0.5
    fmla v3.2d, v2.2d, v4.2d
    sshr v4.2d, v1.2d, #1
    sub v1.2d, v1.2d, v4.2d
    ldr q23, [x3, #208]   // 1023
    add v4.2d, v4.2d, v23.2d   // 1023
    ldr q5, [x3, #176]   // 1.0
    fmla v5.2d, v2.2d, v3.2d
    ldr q3, [x3, #176]   // 1.0
    fmla v3.2d, v2.2d, v5.2d
    add v1.2d, v23.2d, v1.2d   // 1023
    shl v2.2d, v4.2d, #52
    fmul v2.2d, v3.2d, v2.2d
    shl v1.2d, v1.2d, #52
    fmul v1.2d, v2.2d, v1.2d
    ldr q24, [x3, #224]   // 709.782712893384
    fcmgt v2.2d, v0.2d, v24.2d   // 709.782712893384
    ldr q23, [x3, #240]   // inf
    bsl v2.16b, v23.16b, v1.16b
    ldr q24, [x3, #256]   // -1000.0
    fcmgt v0.2d, v24.2d, v0.2d   // -1000.0
    bic v0.16b, v2.16b, v0.16b
    fadd v30.2d, v30.2d, v0.2d
    cbnz x12, 3b
    b 8f
6:  ldr d0, [x10]   // one more
    fsub d0, d0, d31
    fmul v1.2d, v0.2d, v28.d[0]   // 1.4426950408889634
    frintn v1.2d, v1.2d
    mov v2.16b, v0.16b
    fmls v2.2d, v1.2d, v28.d[1]   // 0.693147180559663
    fmls v2.2d, v1.2d, v27.d[0]   // 2.8235290563031577e-13
    fmul v3.2d, v2.2d, v2.2d
    ldr q4, [x3, #128]   // 0.1666666666666669
    fmla v4.2d, v2.2d, v27.d[1]   // 0.041666666666666026
    ldr q5, [x3, #112]   // 0.00019841269898558658
    fmla v5.2d, v2.2d, v26.d[1]   // 2.4801586874796863e-05
    ldr q6, [x3, #96]   // 0.008333333333314938
    fmla v6.2d, v2.2d, v26.d[0]   // 0.0013888888889144978
    fmla v4.2d, v3.2d, v6.2d
    ldr q6, [x3, #80]   // 2.7557234020253882e-06
    fmla v6.2d, v2.2d, v25.d[0]   // 2.755762628169491e-07
    fmla v5.2d, v3.2d, v6.2d
    fmul v3.2d, v3.2d, v3.2d
    fmla v4.2d, v3.2d, v5.2d
    fmul v3.2d, v3.2d, v3.2d
    ldr q5, [x3, #144]   // 2.511210703042288e-08
    fmla v5.2d, v2.2d, v25.d[1]   // 2.0812763782371645e-09
    fmla v4.2d, v3.2d, v5.2d
    fcvtzs v1.2d, v1.2d
    ldr q3, [x3, #160]   // 0.5
    fmla v3.2d, v2.2d, v4.2d
    sshr v4.2d, v1.2d, #1
    sub v1.2d, v1.2d, v4.2d
    ldr q23, [x3, #208]   // 1023
    add v4.2d, v4.2d, v23.2d   // 1023
    ldr q5, [x3, #176]   // 1.0
    fmla v5.2d, v2.2d, v3.2d
    ldr q3, [x3, #176]   // 1.0
    fmla v3.2d, v2.2d, v5.2d
    add v1.2d, v23.2d, v1.2d   // 1023
    shl v2.2d, v4.2d, #52
    fmul v2.2d, v3.2d, v2.2d
    shl v1.2d, v1.2d, #52
    fmul v1.2d, v2.2d, v1.2d
    ldr q24, [x3, #224]   // 709.782712893384
    fcmgt v2.2d, v0.2d, v24.2d   // 709.782712893384
    ldr q23, [x3, #240]   // inf
    bsl v2.16b, v23.16b, v1.16b
    ldr q24, [x3, #256]   // -1000.0
    fcmgt v0.2d, v24.2d, v0.2d   // -1000.0
    bic v0.16b, v2.16b, v0.16b
    fmov d0, d0   // the other lane adds nothing
    fadd v30.2d, v30.2d, v0.2d
8:  faddp d0, v30.2d
    dup v0.2d, v0.d[0]   // its log
    ldr q23, [x3, #272]   // 2.2250738585072014e-308
    fcmgt v1.2d, v23.2d, v0.2d   // 2.2250738585072014e-308
    ldr q24, [x3, #288]   // 1.8446744073709552e+19
    fmul v2.2d, v0.2d, v24.2d   // 1.8446744073709552e+19
    bif v2.16b, v0.16b, v1.16b
    ldr q23, [x3, #304]   // 1.3333333333333333
    fmul v3.2d, v2.2d, v23.2d   // 1.3333333333333333
    ushr v3.2d, v3.2d, #52
    ldr q24, [x3, #320]   // 2047
    and v3.16b, v3.16b, v24.16b   // 2047
    ldr q23, [x3, #208]   // 1023
    sub v3.2d, v3.2d, v23.2d   // 1023
    shl v4.2d, v3.2d, #52
    sub v2.2d, v2.2d, v4.2d
    ldr q24, [x3, #176]   // 1.0
    fadd v4.2d, v2.2d, v24.2d   // 1.0
    fsub v5.2d, v2.2d, v24.2d   // 1.0
    ldr q23, [x3, #336]   // 64
    sub v6.2d, v3.2d, v23.2d   // 64
    bsl v1.16b, v6.16b, v3.16b
    scvtf v1.2d, v1.2d
    fsub v3.2d, v4.2d, v24.2d   // 1.0
    fsub v2.2d, v2.2d, v3.2d
    fdiv v3.2d, v24.2d, v4.2d   // 1.0
    ldr q6, [x3, #176]   // 1.0
    fmls v6.2d, v4.2d, v3.2d
    fmls v6.2d, v2.2d, v3.2d
    fmul v2.2d, v5.2d, v3.2d
    mov v4.16b, v2.16b
    fmls v4.2d, v5.2d, v3.2d
    fmls v4.2d, v2.2d, v6.2d
    fmul v3.2d, v2.2d, v2.2d
    ldr q24, [x3, #352]   // 0.222221451983938
    ldr q5, [x3, #368]   // 0.28571429327942993
    fmla v5.2d, v3.2d, v24.2d   // 0.222221451983938
    ldr q23, [x3, #384]   // 0.3999999999635252
    ldr q6, [x3, #400]   // 0.6666666666667334
    fmla v6.2d, v3.2d, v23.2d   // 0.3999999999635252
    fmul v7.2d, v3.2d, v3.2d
    fmla v6.2d, v7.2d, v5.2d
    ldr q24, [x3, #416]   // 0.15256290510034287
    ldr q5, [x3, #432]   // 0.1818605932937786
    fmla v5.2d, v3.2d, v24.2d   // 0.15256290510034287
    fmul v3.2d, v2.2d, v3.2d
    fadd v2.2d, v2.2d, v2.2d
    ldr q23, [x3, #448]   // 0.15320769885027014
    fmla v5.2d, v7.2d, v23.2d   // 0.15320769885027014
    fmul v7.2d, v7.2d, v7.2d
    fmla v6.2d, v7.2d, v5.2d
    fmul v3.2d, v6.2d, v3.2d
    ldr q24, [x3, #464]   // 0.6931471805599453
    fmul v5.2d, v1.2d, v24.2d   // 0.6931471805599453
    fadd v6.2d, v5.2d, v2.2d
    mov v7.16b, v5.16b
    fmls v7.2d, v1.2d, v24.2d   // 0.6931471805599453
    ldr q23, [x3, #480]   // 2.3190468138462996e-17
    fmls v7.2d, v1.2d, v23.2d   // 2.3190468138462996e-17
    fsub v1.2d, v5.2d, v6.2d
    fadd v1.2d, v2.2d, v1.2d
    fsub v1.2d, v1.2d, v7.2d
    ldr q24, [x3, #496]   // 2.0
    fmls v1.2d, v4.2d, v24.2d   // 2.0
    fadd v2.2d, v6.2d, v3.2d
    fsub v4.2d, v6.2d, v2.2d
    fadd v3.2d, v3.2d, v4.2d
    fadd v1.2d, v1.2d, v3.2d
    fadd v1.2d, v2.2d, v1.2d
    fcmeq v2.2d, v0.2d, v0.2d
    ldr q23, [x3, #512]   // nan
    eor v2.16b, v2.16b, v23.16b   // nan
    ldr q24, [x3, #240]   // inf
    fcmeq v3.2d, v0.2d, v24.2d   // inf
    bsl v3.16b, v24.16b, v1.16b
    fcmlt v1.2d, v0.2d, #0.0
    orr v1.16b, v1.16b, v2.16b
    ldr q23, [x3, #528]   // nan
    bsl v1.16b, v23.16b, v3.16b
    fcmeq v0.2d, v0.2d, #0.0
    ldr q24, [x3, #544]   // -inf
    bsl v0.16b, v24.16b, v1.16b
    dup v30.2d, v0.d[0]
    M_twice 2d, d, 2, 8   // x - largest - log of the sum
    M_leave
LM_log_softmax_f8_far:   // the long way: far below the largest, or not numbers
    sub x10, x10, #64
    ldr q4, [x3, #560]   // -1001.0
    fmax v5.2d, v0.2d, v1.2d
    fmax v6.2d, v2.2d, v3.2d
    fmax v5.2d, v5.2d, v6.2d
    fcmgt v5.2d, v4.2d, v5.2d
    uminv s5, v5.4s
    fmov w9, s5
    cbz w9, 10f
    add x10, x10, #64   // all of them so far that e^x is 0
    b LM_log_softmax_f8
10: mov x13, #4
11: ldr q0, [x10], #16
    fsub v0.2d, v0.2d, v31.2d
    fmul v1.2d, v0.2d, v28.d[0]   // 1.4426950408889634
    frintn v1.2d, v1.2d
    mov v2.16b, v0.16b
    fmls v2.2d, v1.2d, v28.d[1]   // 0.693147180559663
    fmls v2.2d, v1.2d, v27.d[0]   // 2.8235290563031577e-13
    fmul v3.2d, v2.2d, v2.2d
    ldr q4, [x3, #128]   // 0.1666666666666669
    fmla v4.2d, v2.2d, v27.d[1]   // 0.041666666666666026
    ldr q5, [x3, #112]   // 0.00019841269898558658
    fmla v5.2d, v2.2d, v26.d[1]   // 2.4801586874796863e-05
    ldr q6, [x3, #96]   // 0.008333333333314938
    fmla v6.2d, v2.2d, v26.d[0]   // 0.0013888888889144978
    fmla v4.2d, v3.2d, v6.2d
    ldr q6, [x3, #80]   // 2.7557234020253882e-06
    fmla v6.2d, v2.2d, v25.d[0]   // 2.755762628169491e-07
    fmla v5.2d, v3.2d, v6.2d
    fmul v3.2d, v3.2d, v3.2d
    fmla v4.2d, v3.2d, v5.2d
    fmul v3.2d, v3.2d, v3.2d
    ldr q5, [x3, #144]   // 2.511210703042288e-08
    fmla v5.2d, v2.2d, v25.d[1]   // 2.0812763782371645e-09
    fmla v4.2d, v3.2d, v5.2d
    fcvtzs v1.2d, v1.2d
    ldr q3, [x3, #160]   // 0.5
    fmla v3.2d, v2.2d, v4.2d
    sshr v4.2d, v1.2d, #1
    sub v1.2d, v1.2d, v4.2d
    ldr q23, [x3, #208]   // 1023
    add v4.2d, v4.2d, v23.2d   // 1023
    ldr q5, [x3, #176]   // 1.0
    fmla v5.2d, v2.2d, v3.2d
    ldr q3, [x3, #176]   // 1.0
    fmla v3.2d, v2.2d, v5.2d
    add v1.2d, v23.2d, v1.2d   // 1023
    shl v2.2d, v4.2d, #52
    fmul v2.2d, v3.2d, v2.2d
    shl v1.2d, v1.2d, #52
    fmul v1.2d, v2.2d, v1.2d
    ldr q24, [x3, #224]   // 709.782712893384
    fcmgt v2.2d, v0.2d, v24.2d   // 709.782712893384
    ldr q23, [x3, #240]   // inf
    bsl v2.16b, v23.16b, v1.16b
    ldr q24, [x3, #256]   // -1000.0
    fcmgt v0.2d, v24.2d, v0.2d   // -1000.0
    bic v0.16b, v2.16b, v0.16b
    fadd v30.2d, v30.2d, v0.2d
    subs x13, x13, #1
    b.ne 11b
    b LM_log_softmax_f8

// ---- constants: each in every lane, or the ones that multiply packed together
    .section __TEXT,__const
    .p2align 4
M_k_exp_f4:
    .long 0x3fb8aa3b, 0x3f317200, 0x35bfbe8e, 0x39502bda   // 1.44269502, 0.693145752, 1.42860677e-06, 0.000198527618
    .long 0x42aea8f6, 0x42aea8f6, 0x42aea8f6, 0x42aea8f6   // 87.3300018
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x3ab696c9, 0x3ab696c9, 0x3ab696c9, 0x3ab696c9   // 0.00139304355
    .long 0x3c0888a6, 0x3c0888a6, 0x3c0888a6, 0x3c0888a6   // 0.00833336078
    .long 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a   // 0.0416664854
    .long 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab   // 0.166666672
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0xc2d00000, 0xc2d00000, 0xc2d00000, 0xc2d00000   // -104
    .long 0x42c80000, 0x42c80000, 0x42c80000, 0x42c80000   // 100
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .p2align 4
M_k_sigmoid_f4:
    .long 0x3fb8aa3b, 0x3f317200, 0x35bfbe8e, 0x39502bda   // 1.44269502, 0.693145752, 1.42860677e-06, 0.000198527618
    .long 0x42aea8f6, 0x42aea8f6, 0x42aea8f6, 0x42aea8f6   // 87.3300018
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x3ab696c9, 0x3ab696c9, 0x3ab696c9, 0x3ab696c9   // 0.00139304355
    .long 0x3c0888a6, 0x3c0888a6, 0x3c0888a6, 0x3c0888a6   // 0.00833336078
    .long 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a   // 0.0416664854
    .long 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab   // 0.166666672
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0xc2d00000, 0xc2d00000, 0xc2d00000, 0xc2d00000   // -104
    .long 0x42c80000, 0x42c80000, 0x42c80000, 0x42c80000   // 100
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .p2align 4
M_k_tanh_f4:
    .long 0x3fb8aa3b, 0xbf317200, 0xb5bfbe8e, 0x394fb7ff   // 1.44269502, -0.693145752, -1.42860677e-06, 0.000198096022
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x3e2aaaaa, 0x3e2aaaaa, 0x3e2aaaaa, 0x3e2aaaaa   // 0.166666657
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x410aa123, 0x410aa123, 0x410aa123, 0x410aa123   // 8.66434002
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0x3ab6bf7c, 0x3ab6bf7c, 0x3ab6bf7c, 0x3ab6bf7c   // 0.00139425648
    .long 0x3c08890d, 0x3c08890d, 0x3c08890d, 0x3c08890d   // 0.0083334567
    .long 0x3d2aaa5c, 0x3d2aaa5c, 0x3d2aaa5c, 0x3d2aaa5c   // 0.0416663736
    .p2align 4
M_k_log_f4:
    .long 0x3f317218, 0x40000000, 0xb102e308, 0x3e9aff5c   // 0.693147182, 2, -1.90465421e-09, 0.302729487
    .long 0x00800000, 0x00800000, 0x00800000, 0x00800000   // 1.17549435e-38
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x3f400000, 0x3f400000, 0x3f400000, 0x3f400000   // 0.75
    .long 0xff800000, 0xff800000, 0xff800000, 0xff800000   // -inf
    .long 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000   // -1
    .long 0x3ecc99ca, 0x3ecc99ca, 0x3ecc99ca, 0x3ecc99ca   // 0.399610817
    .long 0x3f2aaada, 0x3f2aaada, 0x3f2aaada, 0x3f2aaada   // 0.666669488
    .long 0x5f800000, 0x5f800000, 0x5f800000, 0x5f800000   // 1.84467441e+19
    .long 0x3faaaaab, 0x3faaaaab, 0x3faaaaab, 0x3faaaaab   // 1.33333337
    .long 0x000000ff, 0x000000ff, 0x000000ff, 0x000000ff   // 255
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0x00000040, 0x00000040, 0x00000040, 0x00000040   // 64
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000   // nan
    .p2align 4
M_k_sin_f4:
    .long 0x3ea2f983, 0x40490e00, 0x38ed5000, 0x31085a31   // 0.318309873, 3.14147949, 0.000113159418, 1.98418726e-09
    .long 0x362f0a87, 0x00000000, 0x00000000, 0x00000000   // 2.60831598e-06, 0, 0, 0
    .long 0x42f9fae1, 0x42f9fae1, 0x42f9fae1, 0x42f9fae1   // 124.989998
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0xb94fbaeb, 0xb94fbaeb, 0xb94fbaeb, 0xb94fbaeb   // -0.000198106907
    .long 0x3c088777, 0x3c088777, 0x3c088777, 0x3c088777   // 0.00833307859
    .long 0xbe2aaaa6, 0xbe2aaaa6, 0xbe2aaaa6, 0xbe2aaaa6   // -0.166666597
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0x42fa0000, 0x42fa0000, 0x42fa0000, 0x42fa0000   // 125
    .long 0x47185800, 0x47185800, 0x47185800, 0x47185800   // 39000
    .long 0x40490000, 0x40490000, 0x40490000, 0x40490000   // 3.140625
    .long 0x3a7d8000, 0x3a7d8000, 0x3a7d8000, 0x3a7d8000   // 0.000967025757
    .long 0x35288000, 0x35288000, 0x35288000, 0x35288000   // 6.27711415e-07
    .long 0x2f05a309, 0x2f05a309, 0x2f05a309, 0x2f05a309   // 1.21542013e-10
    .long 0x000000ff, 0x000000ff, 0x000000ff, 0x000000ff   // 255
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0x00000019, 0x00000019, 0x00000019, 0x00000019   // 25
    .long 0x00000041, 0x00000041, 0x00000041, 0x00000041   // 65
    .long 0xffffffc0, 0xffffffc0, 0xffffffc0, 0xffffffc0   // nan
    .long 0x40800000, 0x40800000, 0x40800000, 0x40800000   // 4
    .long 0x3e800000, 0x3e800000, 0x3e800000, 0x3e800000   // 0.25
    .long 0x40c90fdb, 0x40c90fdb, 0x40c90fdb, 0x40c90fdb   // 6.28318548
    .long 0x3f333333, 0x3f333333, 0x3f333333, 0x3f333333   // 0.699999988
    .long 0xb43bbd2e, 0xb43bbd2e, 0xb43bbd2e, 0xb43bbd2e   // -1.74845553e-07
    .long 0xbfc90fdb, 0xbfc90fdb, 0xbfc90fdb, 0xbfc90fdb   // -1.57079637
    .long 0x333bbd2e, 0x333bbd2e, 0x333bbd2e, 0x333bbd2e   // 4.37113883e-08
    .long 0x00000002, 0x00000002, 0x00000002, 0x00000002   // 2
    .long 0x00000001, 0x00000001, 0x00000001, 0x00000001   // 1
    .long 0x00000003, 0x00000003, 0x00000003, 0x00000003   // 3
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .p2align 4
M_k_cos_f4:
    .long 0x3ea2f983, 0x40490e00, 0x38ed5000, 0x31085a31   // 0.318309873, 3.14147949, 0.000113159418, 1.98418726e-09
    .long 0xb62f0a87, 0x00000000, 0x00000000, 0x00000000   // -2.60831598e-06, 0, 0, 0
    .long 0x42f9fae1, 0x42f9fae1, 0x42f9fae1, 0x42f9fae1   // 124.989998
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x394fbaeb, 0x394fbaeb, 0x394fbaeb, 0x394fbaeb   // 0.000198106907
    .long 0xbc088777, 0xbc088777, 0xbc088777, 0xbc088777   // -0.00833307859
    .long 0x3e2aaaa6, 0x3e2aaaa6, 0x3e2aaaa6, 0x3e2aaaa6   // 0.166666597
    .long 0x42fa0000, 0x42fa0000, 0x42fa0000, 0x42fa0000   // 125
    .long 0x00000001, 0x00000001, 0x00000001, 0x00000001   // 1
    .long 0x3fc90e00, 0x3fc90e00, 0x3fc90e00, 0x3fc90e00   // 1.57073975
    .long 0x00000002, 0x00000002, 0x00000002, 0x00000002   // 2
    .long 0x386d5000, 0x386d5000, 0x386d5000, 0x386d5000   // 5.65797091e-05
    .long 0x30885a31, 0x30885a31, 0x30885a31, 0x30885a31   // 9.92093629e-10
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0x362f0a87, 0x362f0a87, 0x362f0a87, 0x362f0a87   // 2.60831598e-06
    .long 0xb94fbaeb, 0xb94fbaeb, 0xb94fbaeb, 0xb94fbaeb   // -0.000198106907
    .long 0x3c088777, 0x3c088777, 0x3c088777, 0x3c088777   // 0.00833307859
    .long 0xbe2aaaa6, 0xbe2aaaa6, 0xbe2aaaa6, 0xbe2aaaa6   // -0.166666597
    .long 0x47185800, 0x47185800, 0x47185800, 0x47185800   // 39000
    .long 0x3fc90000, 0x3fc90000, 0x3fc90000, 0x3fc90000   // 1.5703125
    .long 0x39fd8000, 0x39fd8000, 0x39fd8000, 0x39fd8000   // 0.000483512878
    .long 0x34a88000, 0x34a88000, 0x34a88000, 0x34a88000   // 3.13855708e-07
    .long 0x2e85a309, 0x2e85a309, 0x2e85a309, 0x2e85a309   // 6.07710063e-11
    .long 0x000000ff, 0x000000ff, 0x000000ff, 0x000000ff   // 255
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0x00000019, 0x00000019, 0x00000019, 0x00000019   // 25
    .long 0x00000041, 0x00000041, 0x00000041, 0x00000041   // 65
    .long 0xffffffc0, 0xffffffc0, 0xffffffc0, 0xffffffc0   // nan
    .long 0x40800000, 0x40800000, 0x40800000, 0x40800000   // 4
    .long 0x3e800000, 0x3e800000, 0x3e800000, 0x3e800000   // 0.25
    .long 0x3f333333, 0x3f333333, 0x3f333333, 0x3f333333   // 0.699999988
    .long 0x40c90fdb, 0x40c90fdb, 0x40c90fdb, 0x40c90fdb   // 6.28318548
    .long 0xb43bbd2e, 0xb43bbd2e, 0xb43bbd2e, 0xb43bbd2e   // -1.74845553e-07
    .long 0x00000000, 0x00000000, 0x00000000, 0x00000000   // 0
    .long 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000   // -1
    .long 0x00000008, 0x00000008, 0x00000008, 0x00000008   // 8
    .long 0x00000007, 0x00000007, 0x00000007, 0x00000007   // 7
    .long 0xbfc90fdb, 0xbfc90fdb, 0xbfc90fdb, 0xbfc90fdb   // -1.57079637
    .long 0x333bbd2e, 0x333bbd2e, 0x333bbd2e, 0x333bbd2e   // 4.37113883e-08
    .long 0x00000003, 0x00000003, 0x00000003, 0x00000003   // 3
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .p2align 4
M_k_erf_f4:
    .long 0x3fb8aa3b, 0x3f317200, 0x35bfbe8e, 0x3c072010   // 1.44269502, 0.693145752, 1.42860677e-06, 0.00824739039
    .long 0x3e2aaf33, 0x3f7ffff6, 0x3ea7ba05, 0x3f87dc22   // 0.166683957, 0.999999404, 0.327591091, 1.06140542
    .long 0x411570a4, 0x411570a4, 0x411570a4, 0x411570a4   // 9.34000015
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0x3d2b9f17, 0x3d2b9f17, 0x3d2b9f17, 0x3d2b9f17   // 0.0418997668
    .long 0x3efffedb, 0x3efffedb, 0x3efffedb, 0x3efffedb   // 0.499991268
    .long 0xbfba00e3, 0xbfba00e3, 0xbfba00e3, 0xbfba00e3   // -1.45315206
    .long 0x3fb5f0e3, 0x3fb5f0e3, 0x3fb5f0e3, 0x3fb5f0e3   // 1.42141378
    .long 0xbe91a98e, 0xbe91a98e, 0xbe91a98e, 0xbe91a98e   // -0.284496725
    .long 0x3e827906, 0x3e827906, 0x3e827906, 0x3e827906   // 0.254829586
    .long 0x411587f4, 0x411587f4, 0x411587f4, 0x411587f4   // 9.34569168
    .long 0x39502bda, 0x39502bda, 0x39502bda, 0x39502bda   // 0.000198527618
    .long 0x3ab696c9, 0x3ab696c9, 0x3ab696c9, 0x3ab696c9   // 0.00139304355
    .long 0x3c0888a6, 0x3c0888a6, 0x3c0888a6, 0x3c0888a6   // 0.00833336078
    .long 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a   // 0.0416664854
    .long 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab   // 0.166666672
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0xc2d00000, 0xc2d00000, 0xc2d00000, 0xc2d00000   // -104
    .long 0x42c80000, 0x42c80000, 0x42c80000, 0x42c80000   // 100
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .p2align 4
M_k_exp2_f4:
    .long 0x39210d90, 0x00000000, 0x00000000, 0x00000000   // 0.000153592089, 0, 0, 0
    .long 0x42fbcccd, 0x42fbcccd, 0x42fbcccd, 0x42fbcccd   // 125.900002
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x3aaf8a33, 0x3aaf8a33, 0x3aaf8a33, 0x3aaf8a33   // 0.0013392627
    .long 0x3c1d966e, 0x3c1d966e, 0x3c1d966e, 0x3c1d966e   // 0.00961838476
    .long 0x3d63579c, 0x3d63579c, 0x3d63579c, 0x3d63579c   // 0.0555034727
    .long 0x3e75fdec, 0x3e75fdec, 0x3e75fdec, 0x3e75fdec   // 0.240226448
    .long 0x3f317218, 0x3f317218, 0x3f317218, 0x3f317218   // 0.693147182
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0x43000000, 0x43000000, 0x43000000, 0x43000000   // 128
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0xc3160000, 0xc3160000, 0xc3160000, 0xc3160000   // -150
    .p2align 4
M_k_expm1_f4:
    .long 0x3fb8aa3b, 0xbf317200, 0xb5bfbe8e, 0x394fb7ff   // 1.44269502, -0.693145752, -1.42860677e-06, 0.000198096022
    .long 0x4184cccd, 0x4184cccd, 0x4184cccd, 0x4184cccd   // 16.6000004
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x3e2aaaaa, 0x3e2aaaaa, 0x3e2aaaaa, 0x3e2aaaaa   // 0.166666657
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000   // -1
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x3ab6bf7c, 0x3ab6bf7c, 0x3ab6bf7c, 0x3ab6bf7c   // 0.00139425648
    .long 0x3c08890d, 0x3c08890d, 0x3c08890d, 0x3c08890d   // 0.0083334567
    .long 0x3d2aaa5c, 0x3d2aaa5c, 0x3d2aaa5c, 0x3d2aaa5c   // 0.0416663736
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0x00000000, 0x00000000, 0x00000000, 0x00000000   // 0
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0xc2d00000, 0xc2d00000, 0xc2d00000, 0xc2d00000   // -104
    .long 0x42b17217, 0x42b17217, 0x42b17217, 0x42b17217   // 88.7228317
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0xc1851592, 0xc1851592, 0xc1851592, 0xc1851592   // -16.6355324
    .p2align 4
M_k_log2_f4:
    .long 0x4038aa3b, 0x3edffa1b, 0x330c97ef, 0x00000000   // 2.88539004, 0.437455028, 3.27344729e-08, 0
    .long 0x00800000, 0x00800000, 0x00800000, 0x00800000   // 1.17549435e-38
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000   // -1
    .long 0x3f400000, 0x3f400000, 0x3f400000, 0x3f400000   // 0.75
    .long 0xff800000, 0xff800000, 0xff800000, 0xff800000   // -inf
    .long 0x3f139421, 0x3f139421, 0x3f139421, 0x3f139421   // 0.576479018
    .long 0x3f76389c, 0x3f76389c, 0x3f76389c, 0x3f76389c   // 0.961801291
    .long 0x5f800000, 0x5f800000, 0x5f800000, 0x5f800000   // 1.84467441e+19
    .long 0x3faaaaab, 0x3faaaaab, 0x3faaaaab, 0x3faaaaab   // 1.33333337
    .long 0x000000ff, 0x000000ff, 0x000000ff, 0x000000ff   // 255
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0x00000040, 0x00000040, 0x00000040, 0x00000040   // 64
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000   // nan
    .p2align 4
M_k_log10_f4:
    .long 0x3f5e5bd9, 0x3e9a209b, 0x3e069552, 0xb2760860   // 0.868588984, 0.30103001, 0.131428987, -1.43209888e-08
    .long 0xb2ba7775, 0x00000000, 0x00000000, 0x00000000   // -2.17075726e-08, 0, 0, 0
    .long 0x00800000, 0x00800000, 0x00800000, 0x00800000   // 1.17549435e-38
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x3f400000, 0x3f400000, 0x3f400000, 0x3f400000   // 0.75
    .long 0xff800000, 0xff800000, 0xff800000, 0xff800000   // -inf
    .long 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000   // -1
    .long 0x3e31b6ec, 0x3e31b6ec, 0x3e31b6ec, 0x3e31b6ec   // 0.173549354
    .long 0x3e943d67, 0x3e943d67, 0x3e943d67, 0x3e943d67   // 0.289530963
    .long 0x5f800000, 0x5f800000, 0x5f800000, 0x5f800000   // 1.84467441e+19
    .long 0x3faaaaab, 0x3faaaaab, 0x3faaaaab, 0x3faaaaab   // 1.33333337
    .long 0x000000ff, 0x000000ff, 0x000000ff, 0x000000ff   // 255
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0x00000040, 0x00000040, 0x00000040, 0x00000040   // 64
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000   // nan
    .p2align 4
M_k_log1p_f4:
    .long 0x3f317218, 0xb102e308, 0x3e9aff5c, 0x00000000   // 0.693147182, -1.90465421e-09, 0.302729487, 0
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x00800000, 0x00800000, 0x00800000, 0x00800000   // 1.17549435e-38
    .long 0x40000000, 0x40000000, 0x40000000, 0x40000000   // 2
    .long 0x3f400000, 0x3f400000, 0x3f400000, 0x3f400000   // 0.75
    .long 0xff800000, 0xff800000, 0xff800000, 0xff800000   // -inf
    .long 0x3ecc99ca, 0x3ecc99ca, 0x3ecc99ca, 0x3ecc99ca   // 0.399610817
    .long 0x3f2aaada, 0x3f2aaada, 0x3f2aaada, 0x3f2aaada   // 0.666669488
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0x5f800000, 0x5f800000, 0x5f800000, 0x5f800000   // 1.84467441e+19
    .long 0x3faaaaab, 0x3faaaaab, 0x3faaaaab, 0x3faaaaab   // 1.33333337
    .long 0x000000ff, 0x000000ff, 0x000000ff, 0x000000ff   // 255
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000   // -1
    .long 0x00000040, 0x00000040, 0x00000040, 0x00000040   // 64
    .long 0x00000000, 0x00000000, 0x00000000, 0x00000000   // 0
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000   // nan
    .long 0x7e966999, 0x7e966999, 0x7e966999, 0x7e966999   // 9.99662469e+37
    .p2align 4
M_k_tan_f4:
    .long 0x3f22f983, 0x3fc90e00, 0xb86d5000, 0xb0885a31   // 0.636619747, 1.57073975, -5.65797091e-05, -9.92093629e-10
    .long 0x3b925a95, 0x00000000, 0x00000000, 0x00000000   // 0.00446636463, 0, 0, 0
    .long 0x42f9fae1, 0x42f9fae1, 0x42f9fae1, 0x42f9fae1   // 124.989998
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x00000001, 0x00000001, 0x00000001, 0x00000001   // 1
    .long 0x3e088686, 0x3e088686, 0x3e088686, 0x3e088686   // 0.133325666
    .long 0x3eaaaab4, 0x3eaaaab4, 0x3eaaaab4, 0x3eaaaab4   // 0.333333611
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0xb8affe4e, 0xb8affe4e, 0xb8affe4e, 0xb8affe4e   // -8.39201821e-05
    .long 0x3c33a208, 0x3c33a208, 0x3c33a208, 0x3c33a208   // 0.0109639242
    .long 0x3cadf72f, 0x3cadf72f, 0x3cadf72f, 0x3cadf72f   // 0.0212360304
    .long 0x3d5d7728, 0x3d5d7728, 0x3d5d7728, 0x3d5d7728   // 0.0540687144
    .long 0x42fa0000, 0x42fa0000, 0x42fa0000, 0x42fa0000   // 125
    .long 0x000000ff, 0x000000ff, 0x000000ff, 0x000000ff   // 255
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0x00000019, 0x00000019, 0x00000019, 0x00000019   // 25
    .long 0x00000041, 0x00000041, 0x00000041, 0x00000041   // 65
    .long 0xffffffc0, 0xffffffc0, 0xffffffc0, 0xffffffc0   // nan
    .long 0x40800000, 0x40800000, 0x40800000, 0x40800000   // 4
    .long 0x3e800000, 0x3e800000, 0x3e800000, 0x3e800000   // 0.25
    .long 0x3f333333, 0x3f333333, 0x3f333333, 0x3f333333   // 0.699999988
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0x40c90fdb, 0x40c90fdb, 0x40c90fdb, 0x40c90fdb   // 6.28318548
    .long 0xb43bbd2e, 0xb43bbd2e, 0xb43bbd2e, 0xb43bbd2e   // -1.74845553e-07
    .p2align 4
M_k_asin_f4:
    .long 0x3d2bed81, 0x40000000, 0x00000000, 0x00000000   // 0.0419745483, 2, 0, 0
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x00000000, 0x00000000, 0x00000000, 0x00000000   // 0
    .long 0x3f490fdb, 0x3f490fdb, 0x3f490fdb, 0x3f490fdb   // 0.785398185
    .long 0xb2bbbd2e, 0xb2bbbd2e, 0xb2bbbd2e, 0xb2bbbd2e   // -2.18556941e-08
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0x3cc693ee, 0x3cc693ee, 0x3cc693ee, 0x3cc693ee   // 0.0242404602
    .long 0x3d3a4332, 0x3d3a4332, 0x3d3a4332, 0x3d3a4332   // 0.0454742387
    .long 0x3d997f8a, 0x3d997f8a, 0x3d997f8a, 0x3d997f8a   // 0.0749502927
    .long 0x3e2aaaf2, 0x3e2aaaf2, 0x3e2aaaf2, 0x3e2aaaf2   // 0.16666773
    .p2align 4
M_k_acos_f4:
    .long 0x40000000, 0x3d2bed81, 0x00000000, 0x00000000   // 2, 0.0419745483, 0, 0
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x00000000, 0x00000000, 0x00000000, 0x00000000   // 0
    .long 0x3fc90fdb, 0x3fc90fdb, 0x3fc90fdb, 0x3fc90fdb   // 1.57079637
    .long 0x40490fdb, 0x40490fdb, 0x40490fdb, 0x40490fdb   // 3.14159274
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0xb33bbd2e, 0xb33bbd2e, 0xb33bbd2e, 0xb33bbd2e   // -4.37113883e-08
    .long 0xb3bbbd2e, 0xb3bbbd2e, 0xb3bbbd2e, 0xb3bbbd2e   // -8.74227766e-08
    .long 0x3cc693ee, 0x3cc693ee, 0x3cc693ee, 0x3cc693ee   // 0.0242404602
    .long 0x3d3a4332, 0x3d3a4332, 0x3d3a4332, 0x3d3a4332   // 0.0454742387
    .long 0x3d997f8a, 0x3d997f8a, 0x3d997f8a, 0x3d997f8a   // 0.0749502927
    .long 0x3e2aaaf2, 0x3e2aaaf2, 0x3e2aaaf2, 0x3e2aaaf2   // 0.16666773
    .p2align 4
M_k_atan_f4:
    .long 0xbae73551, 0xb33bbd2e, 0x00000000, 0x00000000   // -0.00176397909, -4.37113883e-08, 0, 0
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x00000000, 0x00000000, 0x00000000, 0x00000000   // 0
    .long 0x3fc90fdb, 0x3fc90fdb, 0x3fc90fdb, 0x3fc90fdb   // 1.57079637
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0xbeaaaa9b, 0xbeaaaa9b, 0xbeaaaa9b, 0xbeaaaa9b   // -0.333332866
    .long 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000   // -1
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0x3c30c8eb, 0x3c30c8eb, 0x3c30c8eb, 0x3c30c8eb   // 0.0107900901
    .long 0xbcfd9867, 0xbcfd9867, 0xbcfd9867, 0xbcfd9867   // -0.0309564602
    .long 0x3d6c7d1e, 0x3d6c7d1e, 0x3d6c7d1e, 0x3d6c7d1e   // 0.0577365085
    .long 0xbdabd12e, 0xbdabd12e, 0xbdabd12e, 0xbdabd12e   // -0.0838950723
    .long 0x3de02e6e, 0x3de02e6e, 0x3de02e6e, 0x3de02e6e   // 0.109463558
    .long 0xbe120cc4, 0xbe120cc4, 0xbe120cc4, 0xbe120cc4   // -0.142626822
    .long 0x3e4cc865, 0x3e4cc865, 0x3e4cc865, 0x3e4cc865   // 0.199983194
    .p2align 4
M_k_atanh_f4:
    .long 0x3f317218, 0x3e750690, 0xb102e308, 0x40000000   // 0.693147182, 0.239282846, -1.90465421e-09, 2
    .long 0x3f000000, 0x00000000, 0x00000000, 0x00000000   // 0.5, 0, 0, 0
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x3f7fffff, 0x3f7fffff, 0x3f7fffff, 0x3f7fffff   // 0.99999994
    .long 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000   // -1
    .long 0x3f400000, 0x3f400000, 0x3f400000, 0x3f400000   // 0.75
    .long 0xff800000, 0xff800000, 0xff800000, 0xff800000   // -inf
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   // -0
    .long 0x3e920364, 0x3e920364, 0x3e920364, 0x3e920364   // 0.285182118
    .long 0x3ecccd92, 0x3ecccd92, 0x3ecccd92, 0x3ecccd92   // 0.400005877
    .long 0x3f2aaaab, 0x3f2aaaab, 0x3f2aaaab, 0x3f2aaaab   // 0.666666687
    .long 0x3faaaaab, 0x3faaaaab, 0x3faaaaab, 0x3faaaaab   // 1.33333337
    .long 0x1f800000, 0x1f800000, 0x1f800000, 0x1f800000   // 5.42101086e-20
    .long 0x5f800000, 0x5f800000, 0x5f800000, 0x5f800000   // 1.84467441e+19
    .long 0x000000bf, 0x000000bf, 0x000000bf, 0x000000bf   // 191
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0x000000ff, 0x000000ff, 0x000000ff, 0x000000ff   // 255
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .p2align 4
M_k_erfc_f4:
    .long 0x3fb8aa3b, 0xbf317200, 0xb5bfbe8e, 0x394fb7ff   // 1.44269502, -0.693145752, -1.42860677e-06, 0.000198096022
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x00000000, 0x00000000, 0x00000000, 0x00000000   // 0
    .long 0x3e2aaaaa, 0x3e2aaaaa, 0x3e2aaaaa, 0x3e2aaaaa   // 0.166666657
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0x400ccccd, 0x400ccccd, 0x400ccccd, 0x400ccccd   // 2.20000005
    .long 0x4089999a, 0x4089999a, 0x4089999a, 0x4089999a   // 4.30000019
    .long 0x4121999a, 0x4121999a, 0x4121999a, 0x4121999a   // 10.1000004
    .long 0xbec61e5d, 0xbec61e5d, 0xbec61e5d, 0xbec61e5d   // -0.386950403
    .long 0x3f8ec399, 0x3f8ec399, 0x3f8ec399, 0x3f8ec399   // 1.11534417
    .long 0xb6d1473a, 0xb6d1473a, 0xb6d1473a, 0xb6d1473a   // -6.23697724e-06
    .long 0xb8b52722, 0xb8b52722, 0xb8b52722, 0xb8b52722   // -8.63804162e-05
    .long 0x3fa4dfb7, 0x3fa4dfb7, 0x3fa4dfb7, 0x3fa4dfb7   // 1.28807724
    .long 0xbf720ba9, 0xbf720ba9, 0xbf720ba9, 0xbf720ba9   // -0.94549042
    .long 0x38712a3d, 0x38712a3d, 0x38712a3d, 0x38712a3d   // 5.7498215e-05
    .long 0xbfe88d02, 0xbfe88d02, 0xbfe88d02, 0xbfe88d02   // -1.81680322
    .long 0xbebbc381, 0xbebbc381, 0xbebbc381, 0xbebbc381   // -0.366725951
    .long 0x36c96c1a, 0x36c96c1a, 0x36c96c1a, 0x36c96c1a   // 6.00285148e-06
    .long 0x3a1d4a6f, 0x3a1d4a6f, 0x3a1d4a6f, 0x3a1d4a6f   // 0.000600016618
    .long 0xbada53bd, 0xbada53bd, 0xbada53bd, 0xbada53bd   // -0.0016657036
    .long 0x3f9fe42d, 0x3f9fe42d, 0x3f9fe42d, 0x3f9fe42d   // 1.24915087
    .long 0x3f372f5b, 0x3f372f5b, 0x3f372f5b, 0x3f372f5b   // 0.715566337
    .long 0xbb3ad874, 0xbb3ad874, 0xbb3ad874, 0xbb3ad874   // -0.00285103638
    .long 0x393c3c5c, 0x393c3c5c, 0x393c3c5c, 0x393c3c5c   // 0.000179515628
    .long 0xbe081337, 0xbe081337, 0xbe081337, 0xbe081337   // -0.132885799
    .long 0xbc4eebd9, 0xbc4eebd9, 0xbc4eebd9, 0xbc4eebd9   // -0.0126294727
    .long 0x3cb92e80, 0x3cb92e80, 0x3cb92e80, 0x3cb92e80   // 0.0226051807
    .long 0x3c9ccdb7, 0x3c9ccdb7, 0x3c9ccdb7, 0x3c9ccdb7   // 0.0191410612
    .long 0xbef6f896, 0xbef6f896, 0xbef6f896, 0xbef6f896   // -0.48236531
    .long 0xbeff77e3, 0xbeff77e3, 0xbeff77e3, 0xbeff77e3   // -0.498961538
    .long 0xbdd78c0c, 0xbdd78c0c, 0xbdd78c0c, 0xbdd78c0c   // -0.105247587
    .long 0xbdd27be3, 0xbdd27be3, 0xbdd27be3, 0xbdd27be3   // -0.102775358
    .long 0xaf1af648, 0xaf1af648, 0xaf1af648, 0xaf1af648   // -1.40937151e-10
    .long 0xb20c7fd4, 0xb20c7fd4, 0xb20c7fd4, 0xb20c7fd4   // -8.17813728e-09
    .long 0x3170f21d, 0x3170f21d, 0x3170f21d, 0x3170f21d   // 3.5062222e-09
    .long 0xb0e6f042, 0xb0e6f042, 0xb0e6f042, 0xb0e6f042   // -1.68029879e-09
    .long 0xbab03a01, 0xbab03a01, 0xbab03a01, 0xbab03a01   // -0.00134450209
    .long 0xb845a2aa, 0xb845a2aa, 0xb845a2aa, 0xb845a2aa   // -4.71199528e-05
    .long 0xbf22b74d, 0xbf22b74d, 0xbf22b74d, 0xbf22b74d   // -0.635609448
    .long 0xbf22f97f, 0xbf22f97f, 0xbf22f97f, 0xbf22f97f   // -0.636619508
    .long 0xbf12838d, 0xbf12838d, 0xbf12838d, 0xbf12838d   // -0.572319806
    .long 0xbf128673, 0xbf128673, 0xbf128673, 0xbf128673   // -0.572364032
    .long 0xbf9074a6, 0xbf9074a6, 0xbf9074a6, 0xbf9074a6   // -1.12855983
    .long 0xbf906ebb, 0xbf906ebb, 0xbf906ebb, 0xbf906ebb   // -1.12837923
    .long 0x2e77e941, 0x2e77e941, 0x2e77e941, 0x2e77e941   // 5.63684689e-11
    .long 0xabd98d08, 0xabd98d08, 0xabd98d08, 0xabd98d08   // -1.54579214e-12
    .long 0xb2862974, 0xb2862974, 0xb2862974, 0xb2862974   // -1.56185038e-08
    .long 0x32d73f0d, 0x32d73f0d, 0x32d73f0d, 0x32d73f0d   // 2.50579664e-08
    .long 0x32d235ae, 0x32d235ae, 0x32d235ae, 0x32d235ae   // 2.44716283e-08
    .long 0x31055aa9, 0x31055aa9, 0x31055aa9, 0x31055aa9   // 1.94055816e-09
    .long 0xb34567e3, 0xb34567e3, 0xb34567e3, 0xb34567e3   // -4.59621212e-08
    .long 0x334d68b8, 0x334d68b8, 0x334d68b8, 0x334d68b8   // 4.78255231e-08
    .long 0x3ab6bf7c, 0x3ab6bf7c, 0x3ab6bf7c, 0x3ab6bf7c   // 0.00139425648
    .long 0x3c08890d, 0x3c08890d, 0x3c08890d, 0x3c08890d   // 0.0083334567
    .long 0x3d2aaa5c, 0x3d2aaa5c, 0x3d2aaa5c, 0x3d2aaa5c   // 0.0416663736
    .long 0xc2d00000, 0xc2d00000, 0xc2d00000, 0xc2d00000   // -104
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .long 0x40000000, 0x40000000, 0x40000000, 0x40000000   // 2
    .long 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000   // nan
    .p2align 4
M_k_exp_f8:
    .quad 0x3ff71547652b82fe, 0x3fe62e42fefa3000   // 1.4426950408889634, 0.693147180559663
    .quad 0x3d53de6af278ece6, 0x3fa55555555554f9   // 2.8235290563031577e-13, 0.041666666666666026
    .quad 0x3f56c16c16c3396b, 0x3efa01a0127f883a   // 0.0013888888889144978, 2.4801586874796863e-05
    .quad 0x3e927e5d38a23654, 0x3e21e0c670afff06   // 2.755762628169491e-07, 2.0812763782371645e-09
    .quad 0x4086200000000000, 0x4086200000000000   // 708.0
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fc555555555555e, 0x3fc555555555555e   // 0.1666666666666669
    .quad 0x3ec71ddef633fb47, 0x3ec71ddef633fb47   // 2.7557234020253882e-06
    .quad 0x3f8111111110e7a5, 0x3f8111111110e7a5   // 0.008333333333314938
    .quad 0x3f2a01a01b4421fd, 0x3f2a01a01b4421fd   // 0.00019841269898558658
    .quad 0x3e5af6c36f75740c, 0x3e5af6c36f75740c   // 2.511210703042288e-08
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x40862e42fefa39ef, 0x40862e42fefa39ef   // 709.782712893384
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .p2align 4
M_k_sigmoid_f8:
    .quad 0x3ff71547652b82fe, 0x3fe62e42fefa3000   // 1.4426950408889634, 0.693147180559663
    .quad 0x3d53de6af278ece6, 0xbfa55555555554f9   // 2.8235290563031577e-13, -0.041666666666666026
    .quad 0xbf56c16c16c3396b, 0xbefa01a0127f883a   // -0.0013888888889144978, -2.4801586874796863e-05
    .quad 0xbe927e5d38a23654, 0xbe21e0c670afff06   // -2.755762628169491e-07, -2.0812763782371645e-09
    .quad 0x4086200000000000, 0x4086200000000000   // 708.0
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fc555555555555e, 0x3fc555555555555e   // 0.1666666666666669
    .quad 0x3ec71ddef633fb47, 0x3ec71ddef633fb47   // 2.7557234020253882e-06
    .quad 0x3f8111111110e7a5, 0x3f8111111110e7a5   // 0.008333333333314938
    .quad 0x3f2a01a01b4421fd, 0x3f2a01a01b4421fd   // 0.00019841269898558658
    .quad 0x3e5af6c36f75740c, 0x3e5af6c36f75740c   // 2.511210703042288e-08
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x3f56c16c16c3396b, 0x3f56c16c16c3396b   // 0.0013888888889144978
    .quad 0x3efa01a0127f883a, 0x3efa01a0127f883a   // 2.4801586874796863e-05
    .quad 0x3e927e5d38a23654, 0x3e927e5d38a23654   // 2.755762628169491e-07
    .quad 0x3fa55555555554f9, 0x3fa55555555554f9   // 0.041666666666666026
    .quad 0x3e21e0c670afff06, 0x3e21e0c670afff06   // 2.0812763782371645e-09
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x40862e42fefa39ef, 0x40862e42fefa39ef   // 709.782712893384
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .p2align 4
M_k_log_f8:
    .quad 0x3fe62e42fefa39ef, 0x3c7abc9e3b39803f   // 0.6931471805599453, 2.3190468138462996e-17
    .quad 0x3fd99999998f92ea, 0x3fcc71c0a65ecd8e   // 0.3999999999635252, 0.222221451983938
    .quad 0x3fc3872e67fe8e84, 0x3fc39c4f5407567e   // 0.15256290510034287, 0.15320769885027014
    .quad 0x4000000000000000, 0x0000000000000000   // 2.0, 0
    .quad 0x0010000000000000, 0x0010000000000000   // 2.2250738585072014e-308
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fe8000000000000, 0x3fe8000000000000   // 0.75
    .quad 0xfff0000000000000, 0xfff0000000000000   // -inf
    .quad 0x3fe55555555557ae, 0x3fe55555555557ae   // 0.6666666666667334
    .quad 0x3fd249249a68a245, 0x3fd249249a68a245   // 0.28571429327942993
    .quad 0x3fc747353a506035, 0x3fc747353a506035   // 0.1818605932937786
    .quad 0x43f0000000000000, 0x43f0000000000000   // 1.8446744073709552e+19
    .quad 0x3ff5555555555555, 0x3ff5555555555555   // 1.3333333333333333
    .quad 0x00000000000007ff, 0x00000000000007ff   // 2047
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x0000000000000040, 0x0000000000000040   // 64
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0x7ff8000000000000, 0x7ff8000000000000   // nan
    .p2align 4
M_k_sin_f8:
    .quad 0x3fd45f306dc9c883, 0x400921fb54442d18   // 0.3183098861837907, 3.141592653589793
    .quad 0xbca1a62633145c07, 0x3ec71de3a525fbed   // -1.2246467991473532e-16, 2.7557319210442822e-06
    .quad 0x3de6123c74705f67, 0x3ce8811a03b2b11d   // 1.605893701172779e-10, 2.7205241613852957e-15
    .quad 0x402dfff2e48e8a72, 0x402dfff2e48e8a72   // 14.9999
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0xbfc5555555555555, 0xbfc5555555555555   // -0.16666666666666666
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0xbf2a01a01a014225, 0xbf2a01a01a014225   // -0.00019841269841204645
    .quad 0xbe5ae6454baa2959, 0xbe5ae6454baa2959   // -2.5052106814843123e-08
    .quad 0xbd6ae422bc319350, 0xbd6ae422bc319350   // -7.642925941139545e-13
    .quad 0x3f811111111110b9, 0x3f811111111110b9   // 0.00833333333333318
    .quad 0x8000000080000000, 0x8000000080000000   // -1.0609978955e-314
    .quad 0x402e000000000000, 0x402e000000000000   // 15.0
    .quad 0x42d6bcc41e900000, 0x42d6bcc41e900000   // 100000000000000.0
    .quad 0x3e545f306dc9c883, 0x3e545f306dc9c883   // 1.8972747694479864e-08
    .quad 0x4170000000000000, 0x4170000000000000   // 16777216.0
    .quad 0x400921fb50000000, 0x400921fb50000000   // 3.1415926218032837
    .quad 0xbe6110b460000000, 0xbe6110b460000000   // -3.1786509424591713e-08
    .quad 0xbca1a62630000000, 0xbca1a62630000000   // -1.2246467864107189e-16
    .quad 0xbaf8a2e03707344a, 0xbaf8a2e03707344a   // -1.27366343270219e-24
    .quad 0xc00921fb50000000, 0xc00921fb50000000   // -3.1415926218032837
    .quad 0x00000000000007ff, 0x00000000000007ff   // 2047
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x0000000000000037, 0x0000000000000037   // 55
    .quad 0x0000000000000285, 0x0000000000000285   // 645
    .quad 0xffffffffffffffc0, 0xffffffffffffffc0   // nan
    .quad 0x4010000000000000, 0x4010000000000000   // 4.0
    .quad 0x3fd0000000000000, 0x3fd0000000000000   // 0.25
    .quad 0x3fe6666666666666, 0x3fe6666666666666   // 0.7
    .quad 0x401921fb54442d18, 0x401921fb54442d18   // 6.283185307179586
    .quad 0x3cb1a62633145c07, 0x3cb1a62633145c07   // 2.4492935982947064e-16
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .quad 0xbff921fb54442d18, 0xbff921fb54442d18   // -1.5707963267948966
    .quad 0xbc91a62633145c07, 0xbc91a62633145c07   // -6.123233995736766e-17
    .quad 0x0000000000000001, 0x0000000000000001   // 1
    .quad 0x0000000000000003, 0x0000000000000003   // 3
    .quad 0x0000000000000002, 0x0000000000000002   // 2
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .p2align 4
M_k_cos_f8:
    .quad 0x3fd45f306dc9c883, 0xc00921fb54442d18   // 0.3183098861837907, -3.141592653589793
    .quad 0xbca1a62633145c07, 0x3ec71de3a525fbed   // -1.2246467991473532e-16, 2.7557319210442822e-06
    .quad 0x3de6123c74705f67, 0x3ce8811a03b2b11d   // 1.605893701172779e-10, 2.7205241613852957e-15
    .quad 0x402dfff2e48e8a72, 0x402dfff2e48e8a72   // 14.9999
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0xbfc5555555555555, 0xbfc5555555555555   // -0.16666666666666666
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .quad 0xbfe0000000000000, 0xbfe0000000000000   // -0.5
    .quad 0xbf2a01a01a014225, 0xbf2a01a01a014225   // -0.00019841269841204645
    .quad 0xbe5ae6454baa2959, 0xbe5ae6454baa2959   // -2.5052106814843123e-08
    .quad 0xbd6ae422bc319350, 0xbd6ae422bc319350   // -7.642925941139545e-13
    .quad 0x3f811111111110b9, 0x3f811111111110b9   // 0.00833333333333318
    .quad 0x402e000000000000, 0x402e000000000000   // 15.0
    .quad 0x4000000000000000, 0x4000000000000000   // 2.0
    .quad 0xbff921fb54442d18, 0xbff921fb54442d18   // -1.5707963267948966
    .quad 0xbc91a62633145c07, 0xbc91a62633145c07   // -6.123233995736766e-17
    .quad 0x0000000000000002, 0x0000000000000002   // 2
    .quad 0x42d6bcc41e900000, 0x42d6bcc41e900000   // 100000000000000.0
    .quad 0x3e645f306dc9c883, 0x3e645f306dc9c883   // 3.794549538895973e-08
    .quad 0xbe545f306dc9c883, 0xbe545f306dc9c883   // -1.8972747694479864e-08
    .quad 0xc160000000000000, 0xc160000000000000   // -8388608.0
    .quad 0x4170000000000000, 0x4170000000000000   // 16777216.0
    .quad 0x0000000000000001, 0x0000000000000001   // 1
    .quad 0xbff921fb50000000, 0xbff921fb50000000   // -1.5707963109016418
    .quad 0xbe5110b460000000, 0xbe5110b460000000   // -1.5893254712295857e-08
    .quad 0xbc91a62630000000, 0xbc91a62630000000   // -6.123233932053594e-17
    .quad 0xbae8a2e03707344a, 0xbae8a2e03707344a   // -6.36831716351095e-25
    .quad 0x00000000000007ff, 0x00000000000007ff   // 2047
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x0000000000000037, 0x0000000000000037   // 55
    .quad 0x0000000000000285, 0x0000000000000285   // 645
    .quad 0xffffffffffffffc0, 0xffffffffffffffc0   // nan
    .quad 0x4010000000000000, 0x4010000000000000   // 4.0
    .quad 0x3fd0000000000000, 0x3fd0000000000000   // 0.25
    .quad 0x3fe6666666666666, 0x3fe6666666666666   // 0.7
    .quad 0x401921fb54442d18, 0x401921fb54442d18   // 6.283185307179586
    .quad 0x3cb1a62633145c07, 0x3cb1a62633145c07   // 2.4492935982947064e-16
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0x0000000000000000, 0x0000000000000000   // 0
    .quad 0xbff0000000000000, 0xbff0000000000000   // -1.0
    .quad 0x0000000000000008, 0x0000000000000008   // 8
    .quad 0x0000000000000007, 0x0000000000000007   // 7
    .quad 0x0000000000000003, 0x0000000000000003   // 3
    .p2align 4
M_k_tanh_f8:
    .quad 0x3fc5555555555555, 0x3ff71547652b82fe   // 0.16666666666666666, 1.4426950408889634
    .quad 0x3fe62e42fefa3000, 0xbd53de6af278ece6   // 0.693147180559663, -2.8235290563031577e-13
    .quad 0x3f81111111111119, 0x3f2a01a01a02d002   // 0.008333333333333347, 0.00019841269841480719
    .quad 0x3ec71de3a11d7656, 0x3e5ae652e8103ab6   // 2.7557318923860444e-06, 2.5052300237826445e-08
    .quad 0x3de60632a887194c, 0x0000000000000000   // 1.602472219709932e-10, 0
    .quad 0x4032b70887229e90, 0x4032b70887229e90   // 18.714973875
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .quad 0x3f56c16c16c145cc, 0x3f56c16c16c145cc   // 0.0013888888888867633
    .quad 0x3fa555555555555a, 0x3fa555555555555a   // 0.0416666666666667
    .quad 0x3efa01a01af6f0b7, 0x3efa01a01af6f0b7   // 2.480158735605815e-05
    .quad 0x3e927e4c95a9765c, 0x3e927e4c95a9765c   // 2.7557248009021353e-07
    .quad 0x3e21f8eaf54829dc, 0x3e21f8eaf54829dc   // 2.092255183563157e-09
    .quad 0xbfe62e42fefa3000, 0xbfe62e42fefa3000   // -0.693147180559663
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .p2align 4
M_k_erf_f8:
    .quad 0x3fa5a52374a6650a, 0x3f2e738b43af4fce   // 0.04227553175878469, 0.00023232531552130762
    .quad 0xbf0159ce3cc246f6, 0x3eccac12af48b032   // -3.3094030727499475e-05, 3.417987836115362e-06
    .quad 0x3e93c45afd7ddbad, 0xbe7a540ebb3d4859   // 2.945514529987332e-07, -9.808074602255194e-08
    .quad 0x3e4a19f70dbb989d, 0x3e3757ef87d51a91   // 1.2154423626808892e-08, 5.435081826716212e-09
    .quad 0x3dfef9eff17b4ead, 0x3daa174191b8686f   // 4.5076474625988416e-10, 1.1864742308215853e-11
    .quad 0x3d34217e87587bf7, 0xbce2c3b22506a156   // 7.151909970790897e-14, -2.083271002525222e-15
    .quad 0x3c0457e94faecd28, 0x3ff20dd750429b6d   // 1.3785226620501015e-19, 1.1283791670955126
    .quad 0x4004000000000000, 0x4004000000000000   // 2.5
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3f83057adb0d1f3e, 0x3f83057adb0d1f3e   // 0.00928779583922756
    .quad 0x3fb20dd750429b6d, 0x3fb20dd750429b6d   // 0.07052369794346953
    .quad 0xbff0000000000000, 0xbff0000000000000   // -1.0
    .quad 0x3c2d407f8e6366f4, 0x3c2d407f8e6366f4   // 7.928755946396111e-19
    .quad 0x3c31ae3aa24c5ea2, 0x3c31ae3aa24c5ea2   // 9.58466280707921e-19
    .quad 0x3e45798ee2308c3a, 0x3e45798ee2308c3a   // 1e-08
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .quad 0xbe4890e0470fd3b7, 0xbe4890e0470fd3b7   // -1.1439398957586285e-08
    .quad 0x3ed030e5b0a2a872, 0x3ed030e5b0a2a872   // 3.860236356493129e-06
    .quad 0x3f1bcf549f8c8a76, 0x3f1bcf549f8c8a76   // 0.00010608629225975795
    .quad 0xbebeeb4611f9338c, 0xbebeeb4611f9338c   // -1.8429182730039983e-06
    .quad 0x3f23881cdcaa6066, 0x3f23881cdcaa6066   // 0.00014901497191455447
    .quad 0x3e51ee20b5c37ff9, 0x3e51ee20b5c37ff9   // 1.6698787561812504e-08
    .quad 0xbe1f0fdd1aec5d50, 0xbe1f0fdd1aec5d50   // -1.808044474288849e-09
    .quad 0x3e82a491cfbdb8b7, 0x3e82a491cfbdb8b7   // 1.3890005578658372e-07
    .quad 0xbd7472416ffc3234, 0xbd7472416ffc3234   // -1.1622382201109994e-12
    .quad 0xbdd75d530aa2e1ca, 0xbdd75d530aa2e1ca   // -8.499973178354613e-11
    .quad 0x3f1124bd46f0ea47, 0x3f1124bd46f0ea47   // 6.539731269664908e-05
    .quad 0xbecc081aca14c117, 0xbecc081aca14c117   // -3.3416341273172017e-06
    .quad 0x3eccac12af48b032, 0x3eccac12af48b032   // 3.417987836115362e-06
    .quad 0xbf3745b2d88faafc, 0xbf3745b2d88faafc   // -0.00035510650974283887
    .quad 0xbe7a540ebb3d4859, 0xbe7a540ebb3d4859   // -9.808074602255194e-08
    .quad 0x3eb974a2eea3bef5, 0x3eb974a2eea3bef5   // 1.5172726600085885e-06
    .quad 0x3e93c45afd7ddbad, 0x3e93c45afd7ddbad   // 2.945514529987332e-07
    .quad 0xbec518f8bbe41897, 0xbec518f8bbe41897   // -2.5150233958797245e-06
    .quad 0x3f53d631fc77e546, 0x3f53d631fc77e546   // 0.0012107360979583689
    .quad 0x3f2e738b43af4fce, 0x3f2e738b43af4fce   // 0.00023232531552130762
    .quad 0x3f92a385c49acb1a, 0x3f92a385c49acb1a   // 0.018201913952633132
    .quad 0xbf0159ce3cc246f6, 0xbf0159ce3cc246f6   // -3.3094030727499475e-05
    .quad 0xbf65584515aa905a, 0xbf65584515aa905a   // -0.0026055669125799987
    .quad 0xbfba26e0815de2d5, 0xbfba26e0815de2d5   // -0.1021557155453466
    .quad 0xbe4da6ba50bef2e9, 0xbe4da6ba50bef2e9   // -1.3807453423550331e-08
    .quad 0x3dfef9eff17b4ead, 0x3dfef9eff17b4ead   // 4.5076474625988416e-10
    .quad 0x3db14d8f28544cbf, 0x3db14d8f28544cbf   // 1.5736955593319456e-11
    .quad 0x3f5486b8aba81134, 0x3f5486b8aba81134   // 0.0012528232024360932
    .quad 0x3e4a19f70dbb989d, 0x3e4a19f70dbb989d   // 1.2154423626808892e-08
    .quad 0x3e76e2d20353f5af, 0x3e76e2d20353f5af   // 8.525705726469103e-08
    .quad 0x3daa174191b8686f, 0x3daa174191b8686f   // 1.1864742308215853e-11
    .quad 0x3d2c5071a3ca8e90, 0x3d2c5071a3ca8e90   // 5.029618322872873e-14
    .quad 0x3e3757ef87d51a91, 0x3e3757ef87d51a91   // 5.435081826716212e-09
    .quad 0x3e1ee46d04a9d2f5, 0x3e1ee46d04a9d2f5   // 1.7981678530321593e-09
    .quad 0xbe9beb98681a9ea7, 0xbe9beb98681a9ea7   // -4.1604480581013034e-07
    .quad 0x3d34217e87587bf7, 0x3d34217e87587bf7   // 7.151909970790897e-14
    .quad 0x3c862d748c3f51de, 0x3c862d748c3f51de   // 3.847193332817048e-17
    .quad 0xbde9e70d8414c7fb, 0xbde9e70d8414c7fb   // -1.8846585580402037e-10
    .quad 0xbcdf834c18bde276, 0xbcdf834c18bde276   // -1.749316241455644e-15
    .quad 0xbce2c3b22506a156, 0xbce2c3b22506a156   // -2.083271002525222e-15
    .quad 0xbc1db12650e7a6a5, 0xbc1db12650e7a6a5   // -4.024015130752622e-19
    .quad 0xbd72092fe0493eae, 0xbd72092fe0493eae   // -1.0252214668514632e-12
    .quad 0x3fa5a52374a6650a, 0x3fa5a52374a6650a   // 0.04227553175878469
    .quad 0xbff20d7c8c3dd086, 0xbff20d7c8c3dd086   // -1.1282926061803962
    .quad 0xbfe4619202d843a6, 0xbfe4619202d843a6   // -0.6369104438364175
    .quad 0xbb84e72934b4bb07, 0xbb84e72934b4bb07   // -5.532970751449011e-22
    .quad 0xbee9b6be22840fe1, 0xbee9b6be22840fe1   // -1.2261313785184805e-05
    .quad 0x3c0457e94faecd28, 0x3c0457e94faecd28   // 1.3785226620501015e-19
    .quad 0xbc9226641212abc0, 0xbc9226641212abc0   // -6.2970338860411e-17
    .quad 0xbc7bf52eb7e76aac, 0xbc7bf52eb7e76aac   // -2.4249477526539433e-17
    .quad 0x3ff71547652b82fe, 0x3ff71547652b82fe   // 1.4426950408889634
    .quad 0xbfe62e42fefa3000, 0xbfe62e42fefa3000   // -0.693147180559663
    .quad 0xbd53de6af278ece6, 0xbd53de6af278ece6   // -2.8235290563031577e-13
    .quad 0x3ec71ddfd27d265e, 0x3ec71ddfd27d265e   // 2.7557249672502357e-06
    .quad 0x3efa0199ec6c491b, 0x3efa0199ec6c491b   // 2.480149739898198e-05
    .quad 0x3f8111111110fb68, 0x3f8111111110fb68   // 0.008333333333323714
    .quad 0x3fa5555555550e90, 0x3fa5555555550e90   // 0.04166666666654095
    .quad 0x3fc5555555555558, 0x3fc5555555555558   // 0.16666666666666674
    .quad 0x3fe0000000000009, 0x3fe0000000000009   // 0.500000000000001
    .quad 0x3f2a01a01ae0c33d, 0x3f2a01a01ae0c33d   // 0.0001984126988090698
    .quad 0x3f56c16c1828ec7b, 0x3f56c16c1828ec7b   // 0.001388888893997713
    .quad 0x3e5af559d51456b9, 0x3e5af559d51456b9   // 2.5106968342095042e-08
    .quad 0x3e928a8f696db5ad, 0x3e928a8f696db5ad   // 2.7628616677027065e-07
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .quad 0x4018000000000000, 0x4018000000000000   // 6.0
    .p2align 4
M_k_exp2_f8:
    .quad 0x3fac6b08d704a01f, 0x3f55d87fe78c5960   // 0.055504108664820466, 0.001333355814670499
    .quad 0x3eeffcbfbc12cc80, 0x3e7b5266946bf979   // 1.5252733535175847e-05, 1.0178192609217605e-07
    .quad 0x3dfe7901ca95e150, 0x0000000000000000   // 4.4343590829265295e-10, 0
    .quad 0x408fe80000000000, 0x408fe80000000000   // 1021.0
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0x3fcebfbdff82c5a1, 0x3fcebfbdff82c5a1   // 0.24022650695910122
    .quad 0x3f83b2ab6fba08f0, 0x3f83b2ab6fba08f0   // 0.0096181291075976
    .quad 0x3f24309130cb34ec, 0x3f24309130cb34ec   // 0.00015403530451011478
    .quad 0x3eb62bfcdabcbb81, 0x3eb62bfcdabcbb81   // 1.3215438725113276e-06
    .quad 0x3e3e6106d72c1c17, 0x3e3e6106d72c1c17   // 7.0731645980857074e-09
    .quad 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef   // 0.6931471805599453
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x4090000000000000, 0x4090000000000000   // 1024.0
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xc09f400000000000, 0xc09f400000000000   // -2000.0
    .p2align 4
M_k_expm1_f8:
    .quad 0x3fc5555555555555, 0x3ff71547652b82fe   // 0.16666666666666666, 1.4426950408889634
    .quad 0x3fe62e42fefa3000, 0xbd53de6af278ece6   // 0.693147180559663, -2.8235290563031577e-13
    .quad 0x3f81111111111119, 0x3f2a01a01a02d002   // 0.008333333333333347, 0.00019841269841480719
    .quad 0x3ec71de3a11d7656, 0x3e5ae652e8103ab6   // 2.7557318923860444e-06, 2.5052300237826445e-08
    .quad 0x3de60632a887194c, 0x0000000000000000   // 1.602472219709932e-10, 0
    .quad 0x404259999999999a, 0x404259999999999a   // 36.7
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0xbff0000000000000, 0xbff0000000000000   // -1.0
    .quad 0x3fa555555555555a, 0x3fa555555555555a   // 0.0416666666666667
    .quad 0x3f56c16c16c145cc, 0x3f56c16c16c145cc   // 0.0013888888888867633
    .quad 0x3efa01a01af6f0b7, 0x3efa01a01af6f0b7   // 2.480158735605815e-05
    .quad 0x3e927e4c95a9765c, 0x3e927e4c95a9765c   // 2.7557248009021353e-07
    .quad 0x3e21f8eaf54829dc, 0x3e21f8eaf54829dc   // 2.092255183563157e-09
    .quad 0x8000000080000000, 0x8000000080000000   // -1.0609978955e-314
    .quad 0xbfe62e42fefa3000, 0xbfe62e42fefa3000   // -0.693147180559663
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x40862e42fefa39ef, 0x40862e42fefa39ef   // 709.782712893384
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xc0425e4f7b2737fa, 0xc0425e4f7b2737fa   // -36.7368005696771
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .p2align 4
M_k_log2_f8:
    .quad 0x40071547652b82fe, 0x3fe2776c50e7ede9   // 2.8853900817779268, 0.5770780162997059
    .quad 0x3fd484ac6a7cb2dd, 0x3fcc2b7a962850e9   // 0.32059774779444955, 0.22007686931522777
    .quad 0x3fcc501739f17ba9, 0x3c5bedda32ebbcb1   // 0.22119417504560815, 6.056160499551674e-18
    .quad 0x0010000000000000, 0x0010000000000000   // 2.2250738585072014e-308
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fe8000000000000, 0x3fe8000000000000   // 0.75
    .quad 0xfff0000000000000, 0xfff0000000000000   // -inf
    .quad 0x3feec709dc3a07b2, 0x3feec709dc3a07b2   // 0.9617966939260809
    .quad 0x3fda617636c2c254, 0x3fda617636c2c254   // 0.41219859454853247
    .quad 0x3fd0caaeeb877481, 0x3fd0caaeeb877481   // 0.26237080574885147
    .quad 0x43f0000000000000, 0x43f0000000000000   // 1.8446744073709552e+19
    .quad 0x3ff5555555555555, 0x3ff5555555555555   // 1.3333333333333333
    .quad 0x00000000000007ff, 0x00000000000007ff   // 2047
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x0000000000000040, 0x0000000000000040   // 64
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x7ff8000000000000, 0x7ff8000000000000   // nan
    .p2align 4
M_k_log10_f8:
    .quad 0x3febcb7b1526e50e, 0x3fd34413509f79ff   // 0.8685889638065036, 0.3010299956639812
    .quad 0x3fc63c6277499b88, 0x3fb8b4d992891f74   // 0.1737177927454605, 0.09650955035715275
    .quad 0x3fb0f63bd2a55192, 0x3fb10895f3ea9496   // 0.06625722782820834, 0.06653725819576758
    .quad 0xbc49dc1da994fd21, 0x3c6a5b1dc915f38f   // -2.8037281277851704e-18, 1.1430059694096389e-17
    .quad 0x0010000000000000, 0x0010000000000000   // 2.2250738585072014e-308
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fe8000000000000, 0x3fe8000000000000   // 0.75
    .quad 0xfff0000000000000, 0xfff0000000000000   // -inf
    .quad 0x3fd287a7636f4570, 0x3fd287a7636f4570   // 0.28952965460219726
    .quad 0x3fbfc3fa6f6d7821, 0x3fbfc3fa6f6d7821   // 0.1240841409721445
    .quad 0x3fb4381a2bf55d48, 0x3fb4381a2bf55d48   // 0.07898105214313944
    .quad 0x43f0000000000000, 0x43f0000000000000   // 1.8446744073709552e+19
    .quad 0x3ff5555555555555, 0x3ff5555555555555   // 1.3333333333333333
    .quad 0x00000000000007ff, 0x00000000000007ff   // 2047
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x0000000000000040, 0x0000000000000040   // 64
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0x7ff8000000000000, 0x7ff8000000000000   // nan
    .p2align 4
M_k_log1p_f8:
    .quad 0x3fe62e42fefa39ef, 0x3c7abc9e3b39803f   // 0.6931471805599453, 2.3190468138462996e-17
    .quad 0x3fd99999998f92ea, 0x3fcc71c0a65ecd8e   // 0.3999999999635252, 0.222221451983938
    .quad 0x3fc3872e67fe8e84, 0x3fc39c4f5407567e   // 0.15256290510034287, 0.15320769885027014
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x0010000000000000, 0x0010000000000000   // 2.2250738585072014e-308
    .quad 0x4000000000000000, 0x4000000000000000   // 2.0
    .quad 0x3fe8000000000000, 0x3fe8000000000000   // 0.75
    .quad 0xfff0000000000000, 0xfff0000000000000   // -inf
    .quad 0x3fe55555555557ae, 0x3fe55555555557ae   // 0.6666666666667334
    .quad 0x3fd249249a68a245, 0x3fd249249a68a245   // 0.28571429327942993
    .quad 0x3fc747353a506035, 0x3fc747353a506035   // 0.1818605932937786
    .quad 0x8000000080000000, 0x8000000080000000   // -1.0609978955e-314
    .quad 0x43f0000000000000, 0x43f0000000000000   // 1.8446744073709552e+19
    .quad 0x3ff5555555555555, 0x3ff5555555555555   // 1.3333333333333333
    .quad 0x00000000000007ff, 0x00000000000007ff   // 2047
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x0000000000000040, 0x0000000000000040   // 64
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xbff0000000000000, 0xbff0000000000000   // -1.0
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x7ff8000000000000, 0x7ff8000000000000   // nan
    .quad 0x7fac7b1f3cac7433, 0x7fac7b1f3cac7433   // 1e+307
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .p2align 4
M_k_tan_f8:
    .quad 0x3fe0000000000000, 0xc000000000000000   // 0.5, -2.0
    .quad 0x3fe45f306dc9c883, 0x3ff921fb54442d18   // 0.6366197723675814, 1.5707963267948966
    .quad 0xbc91a62633145c07, 0x3faba1ba1bdcec06   // -6.123233995736766e-17, 0.05396825399517273
    .quad 0x3f8226e7bfa35090, 0x3f57eef631e20b93   // 0.008863268409563113, 0.0014607815024027845
    .quad 0x3f35445f555134ed, 0x0000000000000000   // 0.00032450988266392763, 0
    .quad 0x402dfff2e48e8a72, 0x402dfff2e48e8a72   // 14.9999
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0xbff0000000000000, 0xbff0000000000000   // -1.0
    .quad 0x0000000000000001, 0x0000000000000001   // 1
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fc111111110e933, 0x3fc111111110e933   // 0.13333333333305006
    .quad 0x3f9664f4729f98e5, 0x3f9664f4729f98e5   // 0.021869487281855355
    .quad 0x3f6d6c27c371c959, 0x3f6d6c27c371c959   // 0.0035916115407924995
    .quad 0x3f4269be400de3af, 0x3f4269be400de3af   // 0.0005619219738114324
    .quad 0x3fd5555555555568, 0x3fd5555555555568   // 0.33333333333333437
    .quad 0x8000000080000000, 0x8000000080000000   // -1.0609978955e-314
    .quad 0x402e000000000000, 0x402e000000000000   // 15.0
    .quad 0x8000000000000001, 0x8000000000000001   // -5e-324
    .quad 0x42d6bcc41e900000, 0x42d6bcc41e900000   // 100000000000000.0
    .quad 0x3e645f306dc9c883, 0x3e645f306dc9c883   // 3.794549538895973e-08
    .quad 0x4170000000000000, 0x4170000000000000   // 16777216.0
    .quad 0xbfe0000000000000, 0xbfe0000000000000   // -0.5
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0xbc86b01ec5417056, 0xbc86b01ec5417056   // -3.935735335036497e-17
    .quad 0xbff921fb50000000, 0xbff921fb50000000   // -1.5707963109016418
    .quad 0xbe5110b460000000, 0xbe5110b460000000   // -1.5893254712295857e-08
    .quad 0xbc91a62630000000, 0xbc91a62630000000   // -6.123233932053594e-17
    .quad 0xbae8a2e03707344a, 0xbae8a2e03707344a   // -6.36831716351095e-25
    .quad 0x00000000000007ff, 0x00000000000007ff   // 2047
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x0000000000000037, 0x0000000000000037   // 55
    .quad 0x0000000000000285, 0x0000000000000285   // 645
    .quad 0xffffffffffffffc0, 0xffffffffffffffc0   // nan
    .quad 0x4010000000000000, 0x4010000000000000   // 4.0
    .quad 0x3fd0000000000000, 0x3fd0000000000000   // 0.25
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x3fe6666666666666, 0x3fe6666666666666   // 0.7
    .quad 0x401921fb54442d18, 0x401921fb54442d18   // 6.283185307179586
    .quad 0x3cb1a62633145c07, 0x3cb1a62633145c07   // 2.4492935982947064e-16
    .p2align 4
M_k_asin_f8:
    .quad 0x3fb3333333375cd0, 0x3f9f1c72c5fd95ba   // 0.07500000000378582, 0.030381959280381322
    .quad 0x3f91c6b5042ec6b2, 0x3f88e3fd48d0fb6f   // 0.017359569912236146, 0.012153605255773773
    .quad 0x3f93c0e0817e9742, 0x3fa02ff4c7428a47   // 0.019290454772679107, 0.031615876506539346
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fe921fb54442d18, 0x3fe921fb54442d18   // 0.7853981633974483
    .quad 0x0000000000000000, 0x0000000000000000   // 0
    .quad 0x3c81a62633145c07, 0x3c81a62633145c07   // 3.061616997868383e-17
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .quad 0x3fc55555555552f4, 0x3fc55555555552f4   // 0.16666666666664975
    .quad 0x3fa6db6db407c2b3, 0x3fa6db6db407c2b3   // 0.044642856813771024
    .quad 0x3f96e89f8578b64e, 0x3f96e89f8578b64e   // 0.022371761819320483
    .quad 0x3f8c70ddf81249fc, 0x3f8c70ddf81249fc   // 0.013887151845016092
    .quad 0x3f7b0ef96b727e7e, 0x3f7b0ef96b727e7e   // 0.006606077476277171
    .quad 0xbf9032e75ccd4ae8, 0xbf9032e75ccd4ae8   // -0.015819182433299966
    .p2align 4
M_k_acos_f8:
    .quad 0x3fb3333333375cd0, 0x3f9f1c72c5fd95ba   // 0.07500000000378582, 0.030381959280381322
    .quad 0x3f91c6b5042ec6b2, 0x3f88e3fd48d0fb6f   // 0.017359569912236146, 0.012153605255773773
    .quad 0x3f93c0e0817e9742, 0x3fa02ff4c7428a47   // 0.019290454772679107, 0.031615876506539346
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3ff921fb54442d18, 0x3ff921fb54442d18   // 1.5707963267948966
    .quad 0x400921fb54442d18, 0x400921fb54442d18   // 3.141592653589793
    .quad 0x0000000000000000, 0x0000000000000000   // 0
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .quad 0x3f8c70ddf81249fc, 0x3f8c70ddf81249fc   // 0.013887151845016092
    .quad 0x3fa6db6db407c2b3, 0x3fa6db6db407c2b3   // 0.044642856813771024
    .quad 0x3f96e89f8578b64e, 0x3f96e89f8578b64e   // 0.022371761819320483
    .quad 0x3fc55555555552f4, 0x3fc55555555552f4   // 0.16666666666664975
    .quad 0xbf9032e75ccd4ae8, 0xbf9032e75ccd4ae8   // -0.015819182433299966
    .quad 0x3f7b0ef96b727e7e, 0x3f7b0ef96b727e7e   // 0.006606077476277171
    .quad 0x3c91a62633145c07, 0x3c91a62633145c07   // 6.123233995736766e-17
    .quad 0x3ca1a62633145c07, 0x3ca1a62633145c07   // 1.2246467991473532e-16
    .p2align 4
M_k_atan_f8:
    .quad 0x3fb3b131f3b00d10, 0x3fae1a556400767b   // 0.07692253302962038, 0.0587946590969581
    .quad 0x3fa81b6efb51f8a6, 0x3fa26bc6260b1bdd   // 0.0470843011653284, 0.03597850050351046
    .quad 0x3f954d3eccf8f320, 0x3f7a788ec28e9fb3   // 0.02080247999241458, 0.006462628990369912
    .quad 0x3f471ece4d9ced98, 0x3ee64adb3e06ee72   // 0.0007055766429639341, 1.0629848419144875e-05
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0xbff0000000000000, 0xbff0000000000000   // -1.0
    .quad 0xbf2077212aa7d6ce, 0xbf2077212aa7d6ce   // -0.00012562064996728687
    .quad 0xbfb110c441e542d6, 0xbfb110c441e542d6   // -0.06666208847787955
    .quad 0xbfb745d0ac14efec, 0xbfb745d0ac14efec   // -0.09090904427733876
    .quad 0xbfa56d2d526c0577, 0xbfa56d2d526c0577   // -0.04184857970359251
    .quad 0xbfaae027d1895f2e, 0xbfaae027d1895f2e   // -0.05249142105884484
    .quad 0xbf64a20138b90cee, 0xbf64a20138b90cee   // -0.0025186561449871336
    .quad 0xbf8a45a2ea379db5, 0xbf8a45a2ea379db5   // -0.012828133366339903
    .quad 0xbf9d9805e7ba23e7, 0xbf9d9805e7ba23e7   // -0.02890023447847403
    .quad 0x3fbc71c710b37a0b, 0x3fbc71c710b37a0b   // 0.11111110837689624
    .quad 0xbfc249249211afc7, 0xbfc249249211afc7   // -0.14285714275626857
    .quad 0x3fc9999999987cf0, 0x3fc9999999987cf0   // 0.19999999999797735
    .quad 0xbfd555555555543a, 0xbfd555555555543a   // -0.3333333333333176
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0x3ff921fb54442d18, 0x3ff921fb54442d18   // 1.5707963267948966
    .quad 0x3c91a62633145c07, 0x3c91a62633145c07   // 6.123233995736766e-17
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .p2align 4
M_k_sinh_f8:
    .quad 0x3fc5555555555555, 0x3ff71547652b82fe   // 0.16666666666666666, 1.4426950408889634
    .quad 0x3fe62e42fefa3000, 0xbd53de6af278ece6   // 0.693147180559663, -2.8235290563031577e-13
    .quad 0x3f81111111111119, 0x3f2a01a01a02d002   // 0.008333333333333347, 0.00019841269841480719
    .quad 0x3ec71de3a11d7656, 0x3e5ae652e8103ab6   // 2.7557318923860444e-06, 2.5052300237826445e-08
    .quad 0x3de60632a887194c, 0x0000000000000000   // 1.602472219709932e-10, 0
    .quad 0x4086200000000000, 0x4086200000000000   // 708.0
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .quad 0x3fa555555555555a, 0x3fa555555555555a   // 0.0416666666666667
    .quad 0x3e927e4c95a9765c, 0x3e927e4c95a9765c   // 2.7557248009021353e-07
    .quad 0x3efa01a01af6f0b7, 0x3efa01a01af6f0b7   // 2.480158735605815e-05
    .quad 0x3f56c16c16c145cc, 0x3f56c16c16c145cc   // 0.0013888888888867633
    .quad 0x3e21f8eaf54829dc, 0x3e21f8eaf54829dc   // 2.092255183563157e-09
    .quad 0xbfe62e42fefa3000, 0xbfe62e42fefa3000   // -0.693147180559663
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x4086300000000000, 0x4086300000000000   // 710.0
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .p2align 4
M_k_cosh_f8:
    .quad 0x3fc5555555555555, 0x3ff71547652b82fe   // 0.16666666666666666, 1.4426950408889634
    .quad 0x3fe62e42fefa3000, 0xbd53de6af278ece6   // 0.693147180559663, -2.8235290563031577e-13
    .quad 0x3f81111111111119, 0x3f2a01a01a02d002   // 0.008333333333333347, 0.00019841269841480719
    .quad 0x3ec71de3a11d7656, 0x3e5ae652e8103ab6   // 2.7557318923860444e-06, 2.5052300237826445e-08
    .quad 0x3de60632a887194c, 0x0000000000000000   // 1.602472219709932e-10, 0
    .quad 0x4086200000000000, 0x4086200000000000   // 708.0
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0x3fa555555555555a, 0x3fa555555555555a   // 0.0416666666666667
    .quad 0x3f56c16c16c145cc, 0x3f56c16c16c145cc   // 0.0013888888888867633
    .quad 0x3efa01a01af6f0b7, 0x3efa01a01af6f0b7   // 2.480158735605815e-05
    .quad 0x3e927e4c95a9765c, 0x3e927e4c95a9765c   // 2.7557248009021353e-07
    .quad 0x3e21f8eaf54829dc, 0x3e21f8eaf54829dc   // 2.092255183563157e-09
    .quad 0xbfe62e42fefa3000, 0xbfe62e42fefa3000   // -0.693147180559663
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x4086300000000000, 0x4086300000000000   // 710.0
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .p2align 4
M_k_atanh_f8:
    .quad 0x3fe62e42fefa39ef, 0x3fd2492492114d0c   // 0.6931471805599453, 0.2857142855111341
    .quad 0x3fc745c38c19c82a, 0x3fc0db8a525b4a6b   // 0.1818165239415646, 0.13169983884161537
    .quad 0x3fc1bdc9ad06d760, 0x3c7abc9e3b39803f   // 0.13860436390467168, 2.3190468138462996e-17
    .quad 0x4000000000000000, 0x3fe0000000000000   // 2.0, 0.5
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x3fefffffffffffff, 0x3fefffffffffffff   // 0.9999999999999999
    .quad 0x3fe8000000000000, 0x3fe8000000000000   // 0.75
    .quad 0xfff0000000000000, 0xfff0000000000000   // -inf
    .quad 0x8000000000000000, 0x8000000000000000   // -0.0
    .quad 0x3fd999999999d9eb, 0x3fd999999999d9eb   // 0.400000000000914
    .quad 0x3fcc71c750354f90, 0x3fcc71c750354f90   // 0.22222224632662035
    .quad 0x3fc3b3759fb81971, 0x3fc3b3759fb81971   // 0.15391416834627195
    .quad 0x3fe5555555555545, 0x3fe5555555555545   // 0.6666666666666649
    .quad 0x3ff5555555555555, 0x3ff5555555555555   // 1.3333333333333333
    .quad 0x52b0000000000000, 0x52b0000000000000   // 2.037035976334486e+90
    .quad 0x2d30000000000000, 0x2d30000000000000   // 4.909093465297727e-91
    .quad 0x000000000000052b, 0x000000000000052b   // 1323
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x00000000000007ff, 0x00000000000007ff   // 2047
    .quad 0xbff0000000000000, 0xbff0000000000000   // -1.0
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .p2align 4
M_k_erfc_f8:
    .quad 0x3fc5555555555555, 0x3ff71547652b82fe   // 0.16666666666666666, 1.4426950408889634
    .quad 0xbfe62e42fefa3000, 0xbd53de6af278ece6   // -0.693147180559663, -2.8235290563031577e-13
    .quad 0x3f81111111111119, 0x3f2a01a01a02d002   // 0.008333333333333347, 0.00019841269841480719
    .quad 0x3ec71de3a11d7656, 0x3e5ae652e8103ab6   // 2.7557318923860444e-06, 2.5052300237826445e-08
    .quad 0x3de60632a887194c, 0x0000000000000000   // 1.602472219709932e-10, 0
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0x0000000000000000, 0x0000000000000000   // 0
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x400199999999999a, 0x400199999999999a   // 2.2
    .quad 0x4010cccccccccccd, 0x4010cccccccccccd   // 4.2
    .quad 0x403b4ccccccccccd, 0x403b4ccccccccccd   // 27.3
    .quad 0xc04cca024e41fbf2, 0xc04cca024e41fbf2   // -57.578195364207104
    .quad 0x407d2edd0ae020cc, 0x407d2edd0ae020cc   // 466.92896544981045
    .quad 0xc0e6ed9388cd091b, 0xc0e6ed9388cd091b   // -46956.61044933108
    .quad 0xbdab33cf696f6246, 0xbdab33cf696f6246   // -1.2370211881605983e-11
    .quad 0x40d6cb9fd3b439a9, 0x40d6cb9fd3b439a9   // 23342.497296387013
    .quad 0x3d58315e6c186224, 0x3d58315e6c186224   // 3.4380103413625853e-13
    .quad 0xc09c1151cbebe895, 0xc09c1151cbebe895   // -1796.3298794613559
    .quad 0x40defd81fd565e63, 0x40defd81fd565e63   // 31734.031087486434
    .quad 0x3ded1c000c3fe200, 0x3ded1c000c3fe200   // 2.1179858398776279e-10
    .quad 0x40b103e466ce6960, 0x40b103e466ce6960   // 4355.892193699576
    .quad 0x40a955f72fda349c, 0x40a955f72fda349c   // 3242.982786959574
    .quad 0xbe23acff2b1b8bec, 0xbe23acff2b1b8bec   // -2.2905609291773695e-09
    .quad 0x3c55a7f67bde0c13, 0x3c55a7f67bde0c13   // 4.695919173301596e-18
    .quad 0xbc0fe6ec06b043f2, 0xbc0fe6ec06b043f2   // -2.1617662475700557e-19
    .quad 0x3bc00efefabe9897, 0x3bc00efefabe9897   // 6.801072401395386e-21
    .quad 0xbc9a15164bf4f369, 0xbc9a15164bf4f369   // -9.049140419888007e-17
    .quad 0xc0bd20424648fd63, 0xc0bd20424648fd63   // -7456.258884965765
    .quad 0xc0d3accb8514ab13, 0xc0d3accb8514ab13   // -20147.179997603478
    .quad 0x3e52c76d37fdb57d, 0x3e52c76d37fdb57d   // 1.7489316216981495e-08
    .quad 0x3cdd6f95068feea4, 0x3cdd6f95068feea4   // 1.6340189035574107e-15
    .quad 0x40c2a8fd1a1289eb, 0x40c2a8fd1a1289eb   // 9553.977358167022
    .quad 0x40ce5a08ec3f1af9, 0x40ce5a08ec3f1af9   // 15540.069709671183
    .quad 0xbe7aba200de4015c, 0xbe7aba200de4015c   // -9.956602606623249e-08
    .quad 0xbd1f56d9ff51274f, 0xbd1f56d9ff51274f   // -2.7834857863334517e-14
    .quad 0xc0c27f028c42f7fd, 0xc0c27f028c42f7fd   // -9470.01990544423
    .quad 0xc0b806dfcaf3e8f0, 0xc0b806dfcaf3e8f0   // -6150.874190563554
    .quad 0x3e9d0ee6a4a80d73, 0x3e9d0ee6a4a80d73   // 4.330010240640327e-07
    .quad 0x3d5f683984140301, 0x3d5f683984140301   // 4.463221276786416e-13
    .quad 0x40bcdb58257a0c6d, 0x40bcdb58257a0c6d   // 7387.344321849855
    .quad 0x40936030e9797da0, 0x40936030e9797da0   // 1240.0477656348157
    .quad 0xbeb8137ed27e2624, 0xbeb8137ed27e2624   // -1.4350506009917633e-06
    .quad 0xbd9d8453b9e7fd78, 0xbd9d8453b9e7fd78   // -6.7113666228501366e-12
    .quad 0xc0b1cdb68ab7c4e4, 0xc0b1cdb68ab7c4e4   // -4557.713054166383
    .quad 0xc054869bb9d7af08, 0xc054869bb9d7af08   // -82.103254757527
    .quad 0x3ecd0697cbb9a376, 0x3ecd0697cbb9a376   // 3.4601394796506957e-06
    .quad 0x3dd9e6ad5dab7037, 0x3dd9e6ad5dab7037   // 9.422759050232662e-11
    .quad 0x40a13fbbe32520bc, 0x40a13fbbe32520bc   // 2207.8669673540553
    .quad 0x4040365402c89d37, 0x4040365402c89d37   // 32.42443880839931
    .quad 0xbed4eccca37d22c1, 0xbed4eccca37d22c1   // -4.988908180632898e-06
    .quad 0xbe151d7181c08ba0, 0xbe151d7181c08ba0   // -1.229055530100229e-09
    .quad 0xc089ae616a35f399, 0xc089ae616a35f399   // -821.7975658621755
    .quad 0xc03d3bf3c95ebaa1, 0xc03d3bf3c95ebaa1   // -29.234188638331606
    .quad 0xbeb5f5266774b791, 0xbeb5f5266774b791   // -1.308775976326352e-06
    .quad 0x3e4fcc572062092a, 0x3e4fcc572062092a   // 1.4807192815850865e-08
    .quad 0x406c5bb5d950d59f, 0x406c5bb5d950d59f   // 226.86594835079174
    .quad 0x3fd620b48ebd7fd2, 0x3fd620b48ebd7fd2   // 0.3457461732814383
    .quad 0x3efd9f88b02ea0ec, 0x3efd9f88b02ea0ec   // 2.82508654085031e-05
    .quad 0xbe85f742ec43e5bc, 0xbe85f742ec43e5bc   // -1.6365844691233998e-07
    .quad 0xc0472ab3d15a1b99, 0xc0472ab3d15a1b99   // -46.33361260318561
    .quad 0x4015f57bd26eb8d7, 0x4015f57bd26eb8d7   // 5.489730155952393
    .quad 0xbf10c2e202fb0d80, 0xbf10c2e202fb0d80   // -6.393913713069986e-05
    .quad 0x3ebb9e6c9dc6519d, 0x3ebb9e6c9dc6519d   // 1.6462114365889236e-06
    .quad 0x40231d60ed75c166, 0x40231d60ed75c166   // 9.557380123733946
    .quad 0x3f598ed6853e65c9, 0x3f598ed6853e65c9   // 0.0015599341322512941
    .quad 0xbefae939be608207, 0xbefae939be608207   // -2.566436514695079e-05
    .quad 0xbeef4d25c3e0c2e2, 0xbeef4d25c3e0c2e2   // -1.4925650358406235e-05
    .quad 0xc007aadcff61a9ee, 0xc007aadcff61a9ee   // -2.9584293319396613
    .quad 0xbff8aaf93486cd89, 0xbff8aaf93486cd89   // -1.5417415668315206
    .quad 0x3f4351bfc5997aef, 0x3f4351bfc5997aef   // 0.000589579237565944
    .quad 0x3f1f9a326f9b89c2, 0x3f1f9a326f9b89c2   // 0.00012055332981789679
    .quad 0x3fe38258fa079ad9, 0x3fe38258fa079ad9   // 0.6096615680115419
    .quad 0x3fe3ffffd433aa8a, 0x3fe3ffffd433aa8a   // 0.6249999184195343
    .quad 0x3f2b61e95a64e1b4, 0x3f2b61e95a64e1b4   // 0.00020891164349180551
    .quad 0x3f7565bcd0e6a53f, 0x3f7565bcd0e6a53f   // 0.005223977625442188
    .quad 0x3fc56155f28a44a2, 0x3fc56155f28a44a2   // 0.16703295080927655
    .quad 0x3ec7aeac5a2c6c34, 0x3ec7aeac5a2c6c34   // 2.823152230558364e-06
    .quad 0xbf5bc858bd2c3dee, 0xbf5bc858bd2c3dee   // -0.0016957155791635886
    .quad 0xbf4c02db40040b83, 0xbf4c02db40040b83   // -0.000854832702345085
    .quad 0x3f515aa8b364e28b, 0x3f515aa8b364e28b   // 0.0010592124431935436
    .quad 0x3e1dec4b817418dd, 0x3e1dec4b817418dd   // 1.7417494164087013e-09
    .quad 0x3f93966fe5d12a2e, 0x3f93966fe5d12a2e   // 0.019128559495849178
    .quad 0xbf9b82ce31288b51, 0xbf9b82ce31288b51   // -0.026866170645131252
    .quad 0xbfe0006ca4753fc8, 0xbfe0006ca4753fc8   // -0.5000518047399902
    .quad 0xbfe0000000038d52, 0xbfe0000000038d52   // -0.5000000000258444
    .quad 0xbfba4f4eab8311a0, 0xbfba4f4eab8311a0   // -0.10277263343147647
    .quad 0x3fbce2f21a042be2, 0x3fbce2f21a042be2   // 0.11283791670955126
    .quad 0x3c7e64bb064ebf0b, 0x3c7e64bb064ebf0b   // 2.6362140569041996e-17
    .quad 0xbc8719e29acb2723, 0xbc8719e29acb2723   // -4.007404471238699e-17
    .quad 0xbc5cbfa8068241ae, 0xbc5cbfa8068241ae   // -6.23387140834049e-18
    .quad 0xbc52871bc5ef8ed7, 0xbc52871bc5ef8ed7   // -4.017569162593212e-18
    .quad 0x3ebadcb2f72a1080, 0x3ebadcb2f72a1080   // 1.6011062739249634e-06
    .quad 0x3d50b89397c75a64, 0x3d50b89397c75a64   // 2.3761973137523365e-13
    .quad 0xbfe45f306b230d62, 0xbfe45f306b230d62   // -0.6366197674291636
    .quad 0xbfd812746b0379e7, 0xbfd812746b0379e7   // -0.37612638903183754
    .quad 0xbfe250d055891fd0, 0xbfe250d055891fd0   // -0.5723649664514543
    .quad 0xbfe250d048e7a1c6, 0xbfe250d048e7a1c6   // -0.5723649429247011
    .quad 0xbff20dd7505c75e8, 0xbff20dd7505c75e8   // -1.1283791674717296
    .quad 0x3ff20dd750429b6d, 0x3ff20dd750429b6d   // 1.1283791670955126
    .quad 0x3b2cf38c548c5245, 0x3b2cf38c548c5245   // 1.1974001857764477e-23
    .quad 0xb9ed96501fdc09b6, 0xb9ed96501fdc09b6   // -1.1670076950531027e-29
    .quad 0x3c619932a20ce10b, 0x3c619932a20ce10b   // 7.632101915908572e-18
    .quad 0x3c6ee12e49cad52e, 0x3c6ee12e49cad52e   // 1.3391897206042552e-17
    .quad 0x3c81b3313996dea7, 0x3c81b3313996dea7   // 3.070455324587203e-17
    .quad 0xbc7ba6ee6a6ab496, 0xbc7ba6ee6a6ab496   // -2.3984352208056898e-17
    .quad 0x3c9751223fe9154d, 0x3c9751223fe9154d   // 8.089684775596538e-17
    .quad 0x3c71ae3a914fed6d, 0x3c71ae3a914fed6d   // 1.5335459613165823e-17
    .quad 0x3e927e4c95a9765c, 0x3e927e4c95a9765c   // 2.7557248009021353e-07
    .quad 0x3fa555555555555a, 0x3fa555555555555a   // 0.0416666666666667
    .quad 0x3efa01a01af6f0b7, 0x3efa01a01af6f0b7   // 2.480158735605815e-05
    .quad 0x3f56c16c16c145cc, 0x3f56c16c16c145cc   // 0.0013888888888867633
    .quad 0x3e21f8eaf54829dc, 0x3e21f8eaf54829dc   // 2.092255183563157e-09
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .quad 0x4000000000000000, 0x4000000000000000   // 2.0
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x7ff8000000000000, 0x7ff8000000000000   // nan
    .p2align 4
M_k_softmax_f4:
    .long 0x3fb8aa3b, 0x3f317200, 0x35bfbe8e, 0x39502bda   // 1.44269502, 0.693145752, 1.42860677e-06, 0.000198527618
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x3ab696c9, 0x3ab696c9, 0x3ab696c9, 0x3ab696c9   // 0.00139304355
    .long 0x3c0888a6, 0x3c0888a6, 0x3c0888a6, 0x3c0888a6   // 0.00833336078
    .long 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a   // 0.0416664854
    .long 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab   // 0.166666672
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0xc2aea8f6, 0xc2aea8f6, 0xc2aea8f6, 0xc2aea8f6   // -87.3300018
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0xc2d00000, 0xc2d00000, 0xc2d00000, 0xc2d00000   // -104
    .long 0x42c80000, 0x42c80000, 0x42c80000, 0x42c80000   // 100
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0xc2d10000, 0xc2d10000, 0xc2d10000, 0xc2d10000   // -104.5
    .p2align 4
M_k_log_softmax_f4:
    .long 0x3fb8aa3b, 0x3f317200, 0x35bfbe8e, 0x39502bda   // 1.44269502, 0.693145752, 1.42860677e-06, 0.000198527618
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   // 12582912
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000   // 1
    .long 0x3ab696c9, 0x3ab696c9, 0x3ab696c9, 0x3ab696c9   // 0.00139304355
    .long 0x3c0888a6, 0x3c0888a6, 0x3c0888a6, 0x3c0888a6   // 0.00833336078
    .long 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a, 0x3d2aaa7a   // 0.0416664854
    .long 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab   // 0.166666672
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 0.5
    .long 0xc2aea8f6, 0xc2aea8f6, 0xc2aea8f6, 0xc2aea8f6   // -87.3300018
    .long 0x0000007f, 0x0000007f, 0x0000007f, 0x0000007f   // 127
    .long 0xc2d00000, 0xc2d00000, 0xc2d00000, 0xc2d00000   // -104
    .long 0x42c80000, 0x42c80000, 0x42c80000, 0x42c80000   // 100
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // inf
    .long 0x5f800000, 0x5f800000, 0x5f800000, 0x5f800000   // 1.84467441e+19
    .long 0x00800000, 0x00800000, 0x00800000, 0x00800000   // 1.17549435e-38
    .long 0x3faaaaab, 0x3faaaaab, 0x3faaaaab, 0x3faaaaab   // 1.33333337
    .long 0x000000ff, 0x000000ff, 0x000000ff, 0x000000ff   // 255
    .long 0x00000040, 0x00000040, 0x00000040, 0x00000040   // 64
    .long 0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000   // -1
    .long 0x3e9aff5c, 0x3e9aff5c, 0x3e9aff5c, 0x3e9aff5c   // 0.302729487
    .long 0x3ecc99ca, 0x3ecc99ca, 0x3ecc99ca, 0x3ecc99ca   // 0.399610817
    .long 0x3f2aaada, 0x3f2aaada, 0x3f2aaada, 0x3f2aaada   // 0.666669488
    .long 0x40000000, 0x40000000, 0x40000000, 0x40000000   // 2
    .long 0x3f317218, 0x3f317218, 0x3f317218, 0x3f317218   // 0.693147182
    .long 0xb102e308, 0xb102e308, 0xb102e308, 0xb102e308   // -1.90465421e-09
    .long 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff   // nan
    .long 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000   // nan
    .long 0xff800000, 0xff800000, 0xff800000, 0xff800000   // -inf
    .long 0xc2d10000, 0xc2d10000, 0xc2d10000, 0xc2d10000   // -104.5
    .p2align 4
M_k_softmax_f8:
    .quad 0x3ff71547652b82fe, 0x3fe62e42fefa3000   // 1.4426950408889634, 0.693147180559663
    .quad 0x3d53de6af278ece6, 0x3fa55555555554f9   // 2.8235290563031577e-13, 0.041666666666666026
    .quad 0x3f56c16c16c3396b, 0x3efa01a0127f883a   // 0.0013888888889144978, 2.4801586874796863e-05
    .quad 0x3e927e5d38a23654, 0x3e21e0c670afff06   // 2.755762628169491e-07, 2.0812763782371645e-09
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0x3ec71ddef633fb47, 0x3ec71ddef633fb47   // 2.7557234020253882e-06
    .quad 0x3f8111111110e7a5, 0x3f8111111110e7a5   // 0.008333333333314938
    .quad 0x3f2a01a01b4421fd, 0x3f2a01a01b4421fd   // 0.00019841269898558658
    .quad 0x3fc555555555555e, 0x3fc555555555555e   // 0.1666666666666669
    .quad 0x3e5af6c36f75740c, 0x3e5af6c36f75740c   // 2.511210703042288e-08
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0xc086200000000000, 0xc086200000000000   // -708.0
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x40862e42fefa39ef, 0x40862e42fefa39ef   // 709.782712893384
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .quad 0xc08f480000000000, 0xc08f480000000000   // -1001.0
    .p2align 4
M_k_log_softmax_f8:
    .quad 0x3ff71547652b82fe, 0x3fe62e42fefa3000   // 1.4426950408889634, 0.693147180559663
    .quad 0x3d53de6af278ece6, 0x3fa55555555554f9   // 2.8235290563031577e-13, 0.041666666666666026
    .quad 0x3f56c16c16c3396b, 0x3efa01a0127f883a   // 0.0013888888889144978, 2.4801586874796863e-05
    .quad 0x3e927e5d38a23654, 0x3e21e0c670afff06   // 2.755762628169491e-07, 2.0812763782371645e-09
    .quad 0x4338000000000000, 0x4338000000000000   // 6755399441055744.0
    .quad 0x3ec71ddef633fb47, 0x3ec71ddef633fb47   // 2.7557234020253882e-06
    .quad 0x3f8111111110e7a5, 0x3f8111111110e7a5   // 0.008333333333314938
    .quad 0x3f2a01a01b4421fd, 0x3f2a01a01b4421fd   // 0.00019841269898558658
    .quad 0x3fc555555555555e, 0x3fc555555555555e   // 0.1666666666666669
    .quad 0x3e5af6c36f75740c, 0x3e5af6c36f75740c   // 2.511210703042288e-08
    .quad 0x3fe0000000000000, 0x3fe0000000000000   // 0.5
    .quad 0x3ff0000000000000, 0x3ff0000000000000   // 1.0
    .quad 0xc086200000000000, 0xc086200000000000   // -708.0
    .quad 0x00000000000003ff, 0x00000000000003ff   // 1023
    .quad 0x40862e42fefa39ef, 0x40862e42fefa39ef   // 709.782712893384
    .quad 0x7ff0000000000000, 0x7ff0000000000000   // inf
    .quad 0xc08f400000000000, 0xc08f400000000000   // -1000.0
    .quad 0x0010000000000000, 0x0010000000000000   // 2.2250738585072014e-308
    .quad 0x43f0000000000000, 0x43f0000000000000   // 1.8446744073709552e+19
    .quad 0x3ff5555555555555, 0x3ff5555555555555   // 1.3333333333333333
    .quad 0x00000000000007ff, 0x00000000000007ff   // 2047
    .quad 0x0000000000000040, 0x0000000000000040   // 64
    .quad 0x3fcc71c0a65ecd8e, 0x3fcc71c0a65ecd8e   // 0.222221451983938
    .quad 0x3fd249249a68a245, 0x3fd249249a68a245   // 0.28571429327942993
    .quad 0x3fd99999998f92ea, 0x3fd99999998f92ea   // 0.3999999999635252
    .quad 0x3fe55555555557ae, 0x3fe55555555557ae   // 0.6666666666667334
    .quad 0x3fc3872e67fe8e84, 0x3fc3872e67fe8e84   // 0.15256290510034287
    .quad 0x3fc747353a506035, 0x3fc747353a506035   // 0.1818605932937786
    .quad 0x3fc39c4f5407567e, 0x3fc39c4f5407567e   // 0.15320769885027014
    .quad 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef   // 0.6931471805599453
    .quad 0x3c7abc9e3b39803f, 0x3c7abc9e3b39803f   // 2.3190468138462996e-17
    .quad 0x4000000000000000, 0x4000000000000000   // 2.0
    .quad 0xffffffffffffffff, 0xffffffffffffffff   // nan
    .quad 0x7ff8000000000000, 0x7ff8000000000000   // nan
    .quad 0xfff0000000000000, 0xfff0000000000000   // -inf
    .quad 0xc08f480000000000, 0xc08f480000000000   // -1001.0
    .p2align 4
M_pi_f4:
    .long 0x3e22f980, 0x335b9390, 0x2782a540, 0x9b762a0c, 0x3d0be60c, 0x31dc9c88, 0x24a94fe0, 0x191d5f48
    .long 0x3d0be60c, 0x31dc9c88, 0x24a94fe0, 0x191d5f48, 0x3b3e60dc, 0xaed8ddf4, 0xa33580f4, 0x980a82e1
    .long 0x3b3e60dc, 0xaed8ddf4, 0xa33580f4, 0x980a82e1, 0x3b3e60dc, 0xaed8ddf4, 0xa33580f4, 0x980a82e1
    .long 0x3b3e60dc, 0xaed8ddf4, 0xa33580f4, 0x980a82e1, 0x3a79836c, 0x2f139104, 0x23a53f84, 0x17eafa3f
    .long 0x3a79836c, 0x2f139104, 0x23a53f84, 0x17eafa3f, 0x39f306dc, 0x2d9c8828, 0x2294fe14, 0x96282e0b
    .long 0x39660db8, 0x2d9c8828, 0x2294fe14, 0x96282e0b, 0x38cc1b70, 0x2d9c8828, 0x2294fe14, 0x96282e0b
    .long 0x381836e4, 0x2c644150, 0x2127f09c, 0x15afa3ea, 0x36c1b724, 0x2bc882a4, 0x201fc274, 0x14be8faa
    .long 0x36c1b724, 0x2bc882a4, 0x201fc274, 0x14be8faa, 0x36c1b724, 0x2bc882a4, 0x201fc274, 0x14be8faa
    .long 0x36036e4c, 0x2b110548, 0x201fc274, 0x14be8faa, 0x335b9390, 0x2782a540, 0x9b762a0c, 0x0efa9a6f
    .long 0x335b9390, 0x2782a540, 0x9b762a0c, 0x0efa9a6f, 0x335b9390, 0x2782a540, 0x9b762a0c, 0x0efa9a6f
    .long 0x335b9390, 0x2782a540, 0x9b762a0c, 0x0efa9a6f, 0x335b9390, 0x2782a540, 0x9b762a0c, 0x0efa9a6f
    .long 0x335b9390, 0x2782a540, 0x9b762a0c, 0x0efa9a6f, 0x32b72720, 0x2782a540, 0x9b762a0c, 0x0efa9a6f
    .long 0x31dc9c88, 0x24a94fe0, 0x191d5f48, 0x8c2cb224, 0x31dc9c88, 0x24a94fe0, 0x191d5f48, 0x8c2cb224
    .long 0x31393910, 0x24a94fe0, 0x191d5f48, 0x8c2cb224, 0x3064e440, 0x24a94fe0, 0x191d5f48, 0x8c2cb224
    .long 0x3064e440, 0x24a94fe0, 0x191d5f48, 0x8c2cb224, 0x2fc9c880, 0x24a94fe0, 0x191d5f48, 0x8c2cb224
    .long 0x2f139104, 0x23a53f84, 0x17eafa3c, 0x0ca9a6ee, 0x2d9c8828, 0x2294fe14, 0x96282e08, 0x8b32c890
    .long 0x2d9c8828, 0x2294fe14, 0x96282e08, 0x8b32c890, 0x2d9c8828, 0x2294fe14, 0x96282e08, 0x8b32c890
    .long 0x2c644150, 0x2127f09c, 0x15afa3e8, 0x0a9a6ee0, 0x2c644150, 0x2127f09c, 0x15afa3e8, 0x0a9a6ee0
    .long 0x2c644150, 0x2127f09c, 0x15afa3e8, 0x0a9a6ee0, 0x2bc882a4, 0x201fc274, 0x14be8fa8, 0x09537703
    .long 0x2b110548, 0x201fc274, 0x14be8fa8, 0x09537703, 0x29882a54, 0x9b762a0c, 0x0efa9a6c, 0x03b81b6c
    .long 0x29882a54, 0x9b762a0c, 0x0efa9a6c, 0x03b81b6c, 0x29882a54, 0x9b762a0c, 0x0efa9a6c, 0x03b81b6c
    .long 0x2782a540, 0x9b762a0c, 0x0efa9a6c, 0x03b81b6c, 0x2782a540, 0x9b762a0c, 0x0efa9a6c, 0x03b81b6c
    .long 0x2782a540, 0x9b762a0c, 0x0efa9a6c, 0x03b81b6c, 0x2782a540, 0x9b762a0c, 0x0efa9a6c, 0x03b81b6c
    .long 0x24a94fe0, 0x191d5f48, 0x8c2cb224, 0x0006db15, 0x24a94fe0, 0x191d5f48, 0x8c2cb224, 0x0006db15
    .long 0x24a94fe0, 0x191d5f48, 0x8c2cb224, 0x0006db15, 0x24a94fe0, 0x191d5f48, 0x8c2cb224, 0x0006db15
    .long 0x24a94fe0, 0x191d5f48, 0x8c2cb224, 0x0006db15, 0x24a94fe0, 0x191d5f48, 0x8c2cb224, 0x0006db15
    .long 0x23a53f84, 0x17eafa3c, 0x0ca9a6ec, 0x0181b6c5, 0x23a53f84, 0x17eafa3c, 0x0ca9a6ec, 0x0181b6c5
    .long 0x2294fe14, 0x96282e08, 0x8b32c890, 0x0006db15, 0x2294fe14, 0x96282e08, 0x8b32c890, 0x0006db15
    .long 0x2127f09c, 0x15afa3e8, 0x0a9a6ee0, 0x0006db15, 0x2127f09c, 0x15afa3e8, 0x0a9a6ee0, 0x0006db15
    .long 0x2127f09c, 0x15afa3e8, 0x0a9a6ee0, 0x0006db15, 0x201fc274, 0x14be8fa8, 0x09537700, 0x0006db15
    .long 0x201fc274, 0x14be8fa8, 0x09537700, 0x0006db15, 0x1efe13ac, 0x91382b2c, 0x8508fc90, 0x800004eb
    .long 0x1efe13ac, 0x91382b2c, 0x8508fc90, 0x800004eb, 0x1efe13ac, 0x91382b2c, 0x8508fc90, 0x800004eb
    .long 0x1e7c2758, 0x91382b2c, 0x8508fc90, 0x800004eb, 0x1df84eb0, 0x91382b2c, 0x8508fc90, 0x800004eb
    .long 0x3d709d5c, 0x3251f534, 0x265dc0d8, 0x1b58a566, 0x3ce13abc, 0x31a3ea68, 0x265dc0d8, 0x1b58a566
    .long 0x3c42757c, 0x308fa9a4, 0x25bb81b4, 0x1ab14acd, 0x3b84eaf8, 0x308fa9a4, 0x25bb81b4, 0x1ab14acd
    .long 0x391d5f48, 0xac2cb224, 0x1e5b6294, 0x12cc9e22, 0x391d5f48, 0xac2cb224, 0x1e5b6294, 0x12cc9e22
    .long 0x391d5f48, 0xac2cb224, 0x1e5b6294, 0x12cc9e22, 0x391d5f48, 0xac2cb224, 0x1e5b6294, 0x12cc9e22
    .long 0x391d5f48, 0xac2cb224, 0x1e5b6294, 0x12cc9e22, 0x37eafa3c, 0x2ca9a6ec, 0x2181b6c4, 0x1615993c
    .long 0x37eafa3c, 0x2ca9a6ec, 0x2181b6c4, 0x1615993c, 0x37eafa3c, 0x2ca9a6ec, 0x2181b6c4, 0x1615993c
    .long 0x3755f47c, 0x2ba69bb8, 0x1e5b6294, 0x12cc9e22, 0x36abe8f8, 0x2ba69bb8, 0x1e5b6294, 0x12cc9e22
    .long 0x35afa3e8, 0x2a9a6ee0, 0x1e5b6294, 0x12cc9e22, 0x35afa3e8, 0x2a9a6ee0, 0x1e5b6294, 0x12cc9e22
    .long 0x34be8fa8, 0x29537700, 0x1e5b6294, 0x12cc9e22, 0x34be8fa8, 0x29537700, 0x1e5b6294, 0x12cc9e22
    .long 0x33fa3ea4, 0x28a6ee04, 0x1db6c528, 0x12cc9e22, 0x33fa3ea4, 0x28a6ee04, 0x1db6c528, 0x12cc9e22
    .long 0x33747d4c, 0x279bb818, 0x1cdb14ac, 0x10c9e21d, 0x32e8fa98, 0x279bb818, 0x1cdb14ac, 0x10c9e21d
    .long 0x3251f534, 0x265dc0d8, 0x1b58a564, 0x1013c439, 0x31a3ea68, 0x265dc0d8, 0x1b58a564, 0x1013c439
    .long 0x308fa9a4, 0x25bb81b4, 0x1ab14acc, 0x0e9e21c8, 0x308fa9a4, 0x25bb81b4, 0x1ab14acc, 0x0e9e21c8
    .long 0x2efa9a6c, 0x23b81b6c, 0x1725664c, 0x0c443904, 0x2efa9a6c, 0x23b81b6c, 0x1725664c, 0x0c443904
    .long 0x2efa9a6c, 0x23b81b6c, 0x1725664c, 0x0c443904, 0x2efa9a6c, 0x23b81b6c, 0x1725664c, 0x0c443904
    .long 0x2e7534dc, 0x22e06db0, 0x1725664c, 0x0c443904, 0x2dea69bc, 0xa17c9274, 0x95d4cd84, 0x8ade37df
    .long 0x2d54d374, 0x2240db60, 0x1725664c, 0x0c443904, 0x2ca9a6ec, 0x2181b6c4, 0x1615993c, 0x09872084
    .long 0x2ba69bb8, 0x1e5b6294, 0x12cc9e20, 0x07641080, 0x2ba69bb8, 0x1e5b6294, 0x12cc9e20, 0x07641080
    .long 0x2a9a6ee0, 0x1e5b6294, 0x12cc9e20, 0x07641080, 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .p2align 4
M_pi_f8:
    .quad 0x3fc45f306dc9c882, 0x3c74a7f09d5f47d4, 0x392a6ee06db14acc, 0x35d3c439041fe516, 0x3fa17cc1b727220a, 0x3c529fc2757d1f52, 0x3914ddc0db629598, 0x35d3c439041fe516
    .quad 0x3fa17cc1b727220a, 0x3c529fc2757d1f52, 0x3914ddc0db629598, 0x35d3c439041fe516, 0x3f67cc1b727220a8, 0x3c24fe13abe8fa9a, 0x38cbb81b6c52b328, 0xb56de37df00d74e3
    .quad 0x3f67cc1b727220a8, 0x3c24fe13abe8fa9a, 0x38cbb81b6c52b328, 0xb56de37df00d74e3, 0x3f67cc1b727220a8, 0x3c24fe13abe8fa9a, 0x38cbb81b6c52b328, 0xb56de37df00d74e3
    .quad 0x3f67cc1b727220a8, 0x3c24fe13abe8fa9a, 0x38cbb81b6c52b328, 0xb56de37df00d74e3, 0x3f4f306dc9c882a4, 0x3c03f84eafa3ea6a, 0xb8a11f924eb53362, 0x3530e4107f9458eb
    .quad 0x3f4f306dc9c882a4, 0x3c03f84eafa3ea6a, 0xb8a11f924eb53362, 0x3530e4107f9458eb, 0x3f3e60db9391054a, 0x3bdfc2757d1f534e, 0xb861f924eb53361e, 0x34ec820ff28b1d5f
    .quad 0x3f2cc1b727220a94, 0x3bdfc2757d1f534e, 0xb861f924eb53361e, 0x34ec820ff28b1d5f, 0x3f19836e4e44152a, 0xbb6ec54170565912, 0x37cb6c52b3278872, 0x34307f9458eaf7af
    .quad 0x3f0306dc9c882a54, 0xbb6ec54170565912, 0x37cb6c52b3278872, 0x34307f9458eaf7af, 0x3ed836e4e44152a0, 0xbb6ec54170565912, 0x37cb6c52b3278872, 0x34307f9458eaf7af
    .quad 0x3ed836e4e44152a0, 0xbb6ec54170565912, 0x37cb6c52b3278872, 0x34307f9458eaf7af, 0x3ed836e4e44152a0, 0xbb6ec54170565912, 0x37cb6c52b3278872, 0x34307f9458eaf7af
    .quad 0x3ec06dc9c882a540, 0xbb6ec54170565912, 0x37cb6c52b3278872, 0x34307f9458eaf7af, 0x3e6b727220a94fe0, 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7af
    .quad 0x3e6b727220a94fe0, 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7af, 0x3e6b727220a94fe0, 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7af
    .quad 0x3e6b727220a94fe0, 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7af, 0x3e6b727220a94fe0, 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7af
    .quad 0x3e6b727220a94fe0, 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7af, 0x3e56e4e441529fc2, 0x3afd5f47d4d37702, 0x37b6d8a5664f10e4, 0x34307f9458eaf7af
    .quad 0x3e3b9391054a7f0a, 0xbac505c1596447e4, 0xb77275a99b0ef1be, 0xb42f00d74e2a10a2, 0x3e3b9391054a7f0a, 0xbac505c1596447e4, 0xb77275a99b0ef1be, 0xb42f00d74e2a10a2
    .quad 0x3e2727220a94fe14, 0xbac505c1596447e4, 0xb77275a99b0ef1be, 0xb42f00d74e2a10a2, 0x3e0c9c882a53f84e, 0x3ab5f47d4d377036, 0x376b14acc9e21c82, 0x33dfe5163abdebbc
    .quad 0x3e0c9c882a53f84e, 0x3ab5f47d4d377036, 0x376b14acc9e21c82, 0x33dfe5163abdebbc, 0x3df9391054a7f09c, 0x3ab5f47d4d377036, 0x376b14acc9e21c82, 0x33dfe5163abdebbc
    .quad 0x3de27220a94fe13a, 0x3a97d1f534ddc0da, 0x3756295993c43904, 0x33dfe5163abdebbc, 0x3db391054a7f09d6, 0xba270565911f924e, 0xb6d6a66c3bc6fbe0, 0xb35ae9c5421443aa
    .quad 0x3db391054a7f09d6, 0xba270565911f924e, 0xb6d6a66c3bc6fbe0, 0xb35ae9c5421443aa, 0x3db391054a7f09d6, 0xba270565911f924e, 0xb6d6a66c3bc6fbe0, 0xb35ae9c5421443aa
    .quad 0x3d8c882a53f84eb0, 0xba270565911f924e, 0xb6d6a66c3bc6fbe0, 0xb35ae9c5421443aa, 0x3d8c882a53f84eb0, 0xba270565911f924e, 0xb6d6a66c3bc6fbe0, 0xb35ae9c5421443aa
    .quad 0x3d8c882a53f84eb0, 0xba270565911f924e, 0xb6d6a66c3bc6fbe0, 0xb35ae9c5421443aa, 0x3d791054a7f09d5e, 0x3a347d4d377036d8, 0x36e4acc9e21c8210, 0xb35ae9c5421443aa
    .quad 0x3d6220a94fe13abe, 0x3a11f534ddc0db62, 0x36c2b32788720840, 0xb35ae9c5421443aa, 0x3d31054a7f09d5f4, 0x39df534ddc0db628, 0x3695993c439041fe, 0x333458eaf7aef158
    .quad 0x3d31054a7f09d5f4, 0x39df534ddc0db628, 0x3695993c439041fe, 0x333458eaf7aef158, 0x3d31054a7f09d5f4, 0x39df534ddc0db628, 0x3695993c439041fe, 0x333458eaf7aef158
    .quad 0x3cf054a7f09d5f48, 0xb98596447e493ad4, 0xb639b0ef1bef806c, 0x32d63abdebbc561b, 0x3cf054a7f09d5f48, 0xb98596447e493ad4, 0xb639b0ef1bef806c, 0x32d63abdebbc561b
    .quad 0x3cf054a7f09d5f48, 0xb98596447e493ad4, 0xb639b0ef1bef806c, 0x32d63abdebbc561b, 0x3cf054a7f09d5f48, 0xb98596447e493ad4, 0xb639b0ef1bef806c, 0x32d63abdebbc561b
    .quad 0x3c9529fc2757d1f4, 0x39534ddc0db6295a, 0xb5fb0ef1bef806ba, 0xb29c5421443a9e49, 0x3c9529fc2757d1f4, 0x39534ddc0db6295a, 0xb5fb0ef1bef806ba, 0xb29c5421443a9e49
    .quad 0x3c9529fc2757d1f4, 0x39534ddc0db6295a, 0xb5fb0ef1bef806ba, 0xb29c5421443a9e49, 0x3c9529fc2757d1f4, 0x39534ddc0db6295a, 0xb5fb0ef1bef806ba, 0xb29c5421443a9e49
    .quad 0x3c9529fc2757d1f4, 0x39534ddc0db6295a, 0xb5fb0ef1bef806ba, 0xb29c5421443a9e49, 0x3c9529fc2757d1f4, 0x39534ddc0db6295a, 0xb5fb0ef1bef806ba, 0xb29c5421443a9e49
    .quad 0x3c74a7f09d5f47d4, 0x392a6ee06db14acc, 0x35d3c439041fe516, 0x326d5ef5de2b0db9, 0x3c74a7f09d5f47d4, 0x392a6ee06db14acc, 0x35d3c439041fe516, 0x326d5ef5de2b0db9
    .quad 0x3c529fc2757d1f52, 0x3914ddc0db629598, 0x35d3c439041fe516, 0x326d5ef5de2b0db9, 0x3c529fc2757d1f52, 0x3914ddc0db629598, 0x35d3c439041fe516, 0x326d5ef5de2b0db9
    .quad 0x3c24fe13abe8fa9a, 0x38cbb81b6c52b328, 0xb56de37df00d74e2, 0xb21421443a9e48dc, 0x3c24fe13abe8fa9a, 0x38cbb81b6c52b328, 0xb56de37df00d74e2, 0xb21421443a9e48dc
    .quad 0x3c24fe13abe8fa9a, 0x38cbb81b6c52b328, 0xb56de37df00d74e2, 0xb21421443a9e48dc, 0x3c03f84eafa3ea6a, 0xb8a11f924eb53362, 0x3530e4107f9458ea, 0x31eef5de2b0db923
    .quad 0x3c03f84eafa3ea6a, 0xb8a11f924eb53362, 0x3530e4107f9458ea, 0x31eef5de2b0db923, 0x3bdfc2757d1f534e, 0xb861f924eb53361e, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e
    .quad 0x3bdfc2757d1f534e, 0xb861f924eb53361e, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x3bdfc2757d1f534e, 0xb861f924eb53361e, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e
    .quad 0x3bcf84eafa3ea69c, 0xb861f924eb53361e, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x3bbf09d5f47d4d36, 0x3877036d8a5664f0, 0x3530e4107f9458ea, 0x31eef5de2b0db923
    .quad 0x3bae13abe8fa9a6e, 0x385c0db6295993c4, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x3b9c2757d1f534de, 0xb82f924eb53361de, 0xb4bbef806ba71508, 0xb15443a9e48db91c
    .quad 0x3b884eafa3ea69bc, 0xb82f924eb53361de, 0xb4bbef806ba71508, 0xb15443a9e48db91c, 0x3b709d5f47d4d376, 0x383036d8a5664f10, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e
    .quad 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2
    .quad 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2
    .quad 0x3b23abe8fa9a6ee0, 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x3afd5f47d4d37702, 0x37b6d8a5664f10e4, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2
    .quad 0x3afd5f47d4d37702, 0x37b6d8a5664f10e4, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x3afd5f47d4d37702, 0x37b6d8a5664f10e4, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2
    .quad 0x3aeabe8fa9a6ee06, 0x379b6295993c4390, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x3ad57d1f534ddc0e, 0xb77275a99b0ef1be, 0xb42f00d74e2a10a2, 0xb0ad4f246dc8e2df
    .quad 0x3ab5f47d4d377036, 0x376b14acc9e21c82, 0x33dfe5163abdebbc, 0x307586dc91b8e909, 0x3ab5f47d4d377036, 0x376b14acc9e21c82, 0x33dfe5163abdebbc, 0x307586dc91b8e909
    .quad 0x3a97d1f534ddc0da, 0x3756295993c43904, 0x33dfe5163abdebbc, 0x307586dc91b8e909, 0x3a97d1f534ddc0da, 0x3756295993c43904, 0x33dfe5163abdebbc, 0x307586dc91b8e909
    .quad 0x3a7f47d4d377036e, 0xb71d6a66c3bc6fbe, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dd, 0x3a7f47d4d377036e, 0xb71d6a66c3bc6fbe, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dd
    .quad 0x3a6e8fa9a6ee06da, 0x37214acc9e21c820, 0x33dfe5163abdebbc, 0x307586dc91b8e909, 0x3a5d1f534ddc0db6, 0x36e4acc9e21c8210, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dd
    .quad 0x3a4a3ea69bb81b6c, 0x36e4acc9e21c8210, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dd, 0x3a347d4d377036d8, 0x36e4acc9e21c8210, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dd
    .quad 0x3a11f534ddc0db62, 0x36c2b32788720840, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dd, 0x3a11f534ddc0db62, 0x36c2b32788720840, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dd
    .quad 0x39df534ddc0db628, 0x3695993c439041fe, 0x333458eaf7aef158, 0x2fdb7246e3a424dd, 0x39df534ddc0db628, 0x3695993c439041fe, 0x333458eaf7aef158, 0x2fdb7246e3a424dd
    .quad 0x39df534ddc0db628, 0x3695993c439041fe, 0x333458eaf7aef158, 0x2fdb7246e3a424dd, 0x39df534ddc0db628, 0x3695993c439041fe, 0x333458eaf7aef158, 0x2fdb7246e3a424dd
    .quad 0x39cea69bb81b6c52, 0x367664f10e4107f8, 0x333458eaf7aef158, 0x2fdb7246e3a424dd, 0x39bd4d377036d8a4, 0x367664f10e4107f8, 0x333458eaf7aef158, 0x2fdb7246e3a424dd
    .quad 0x39aa9a6ee06db14a, 0x365993c439041fe4, 0x331163abdebbc562, 0xafb236e4716f6c8b, 0x399534ddc0db6296, 0xb639b0ef1bef806c, 0x32d63abdebbc561a, 0x2f97246e3a424dd3
    .quad 0x3974d377036d8a56, 0x36193c439041fe50, 0x32d63abdebbc561a, 0x2f97246e3a424dd3, 0x3974d377036d8a56, 0x36193c439041fe50, 0x32d63abdebbc561a, 0x2f97246e3a424dd3
    .quad 0x39534ddc0db6295a, 0xb5fb0ef1bef806ba, 0xb29c5421443a9e48, 0xaf4b7238b7b645a4, 0x39534ddc0db6295a, 0xb5fb0ef1bef806ba, 0xb29c5421443a9e48, 0xaf4b7238b7b645a4
    .quad 0x392a6ee06db14acc, 0x35d3c439041fe516, 0x326d5ef5de2b0db8, 0x2f22371d2126e970, 0x392a6ee06db14acc, 0x35d3c439041fe516, 0x326d5ef5de2b0db8, 0x2f22371d2126e970
    .quad 0x392a6ee06db14acc, 0x35d3c439041fe516, 0x326d5ef5de2b0db8, 0x2f22371d2126e970, 0x3914ddc0db629598, 0x35d3c439041fe516, 0x326d5ef5de2b0db8, 0x2f22371d2126e970
    .quad 0x38f377036d8a5664, 0x35ae21c820ff28b2, 0xb23508510ea79236, 0xaeec8e2ded916900, 0x38f377036d8a5664, 0x35ae21c820ff28b2, 0xb23508510ea79236, 0xaeec8e2ded916900
    .quad 0x38cbb81b6c52b328, 0xb56de37df00d74e2, 0xb21421443a9e48dc, 0x2ebb8e909374b802, 0x38cbb81b6c52b328, 0xb56de37df00d74e2, 0xb21421443a9e48dc, 0x2ebb8e909374b802
    .quad 0x38cbb81b6c52b328, 0xb56de37df00d74e2, 0xb21421443a9e48dc, 0x2ebb8e909374b802, 0x38b77036d8a5664e, 0x35710e4107f9458e, 0x3225ef5de2b0db92, 0x2ebb8e909374b802
    .quad 0x389dc0db6295993c, 0x3530e4107f9458ea, 0x31eef5de2b0db922, 0x2ea71d2126e97003, 0x389dc0db6295993c, 0x3530e4107f9458ea, 0x31eef5de2b0db922, 0x2ea71d2126e97003
    .quad 0x388b81b6c52b3278, 0x3530e4107f9458ea, 0x31eef5de2b0db922, 0x2ea71d2126e97003, 0x3877036d8a5664f0, 0x3530e4107f9458ea, 0x31eef5de2b0db922, 0x2ea71d2126e97003
    .quad 0x385c0db6295993c4, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x2e2d2126e9700325, 0x385c0db6295993c4, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x2e2d2126e9700325
    .quad 0x38481b6c52b32788, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x2e2d2126e9700325, 0x383036d8a5664f10, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x2e2d2126e9700325
    .quad 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977, 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977
    .quad 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977, 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977
    .quad 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977, 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977
    .quad 0x37cb6c52b3278872, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977, 0x37b6d8a5664f10e4, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977
    .quad 0x379b6295993c4390, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977, 0x379b6295993c4390, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977
    .quad 0x3786c52b32788720, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324977, 0x376b14acc9e21c82, 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bbb
    .quad 0x376b14acc9e21c82, 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bbb, 0x3756295993c43904, 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bbb
    .quad 0x3738a5664f10e410, 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bbb, 0x3738a5664f10e410, 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bbb
    .quad 0x37214acc9e21c820, 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bbb, 0x36e4acc9e21c8210, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a
    .quad 0x36e4acc9e21c8210, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0x36e4acc9e21c8210, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a
    .quad 0x36e4acc9e21c8210, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0x36c2b32788720840, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a
    .quad 0x36c2b32788720840, 0xb35ae9c5421443aa, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0x3695993c439041fe, 0x333458eaf7aef158, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a
    .quad 0x3695993c439041fe, 0x333458eaf7aef158, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0x3695993c439041fe, 0x333458eaf7aef158, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a
    .quad 0x367664f10e4107f8, 0x333458eaf7aef158, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0x367664f10e4107f8, 0x333458eaf7aef158, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a
    .quad 0x365993c439041fe4, 0x331163abdebbc562, 0xafb236e4716f6c8a, 0xac747fe6db4457d9, 0x365993c439041fe4, 0x331163abdebbc562, 0xafb236e4716f6c8a, 0xac747fe6db4457d9
    .quad 0x3643278872083fca, 0x32d63abdebbc561a, 0x2f97246e3a424dd2, 0x2c4c00c925dd413a, 0x36193c439041fe50, 0x32d63abdebbc561a, 0x2f97246e3a424dd2, 0x2c4c00c925dd413a
    .quad 0x36193c439041fe50, 0x32d63abdebbc561a, 0x2f97246e3a424dd2, 0x2c4c00c925dd413a, 0x36193c439041fe50, 0x32d63abdebbc561a, 0x2f97246e3a424dd2, 0x2c4c00c925dd413a
    .quad 0x360278872083fca2, 0x32b8eaf7aef1586e, 0xaf4b7238b7b645a4, 0x2b7924bba8274648, 0x35d3c439041fe516, 0x326d5ef5de2b0db8, 0x2f22371d2126e970, 0x2b7924bba8274648
    .quad 0x35d3c439041fe516, 0x326d5ef5de2b0db8, 0x2f22371d2126e970, 0x2b7924bba8274648, 0x35d3c439041fe516, 0x326d5ef5de2b0db8, 0x2f22371d2126e970, 0x2b7924bba8274648
    .quad 0x35ae21c820ff28b2, 0xb23508510ea79236, 0xaeec8e2ded916900, 0x2b7924bba8274648, 0x35ae21c820ff28b2, 0xb23508510ea79236, 0xaeec8e2ded916900, 0x2b7924bba8274648
    .quad 0x35ae21c820ff28b2, 0xb23508510ea79236, 0xaeec8e2ded916900, 0x2b7924bba8274648, 0x359c439041fe5164, 0xb23508510ea79236, 0xaeec8e2ded916900, 0x2b7924bba8274648
    .quad 0x3588872083fca2c6, 0x32457bd778ac36e4, 0x2ef1b8e909374b80, 0x2b7924bba8274648, 0x35710e4107f9458e, 0x3225ef5de2b0db92, 0x2ebb8e909374b802, 0xab5b6d115f62e6de
    .quad 0x3530e4107f9458ea, 0x31eef5de2b0db922, 0x2ea71d2126e97002, 0x2b624977504e8c91, 0x3530e4107f9458ea, 0x31eef5de2b0db922, 0x2ea71d2126e97002, 0x2b624977504e8c91
    .quad 0x3530e4107f9458ea, 0x31eef5de2b0db922, 0x2ea71d2126e97002, 0x2b624977504e8c91, 0x3530e4107f9458ea, 0x31eef5de2b0db922, 0x2ea71d2126e97002, 0x2b624977504e8c91
    .quad 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0
    .quad 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0
    .quad 0x34ec820ff28b1d5e, 0x319ebbc561b7246e, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0x34d9041fe5163abe, 0xb15443a9e48db91c, 0xadf6f6c8b47fe6da, 0xaab4457d8b9b78c0
    .quad 0x34c2083fca2c757c, 0xb15443a9e48db91c, 0xadf6f6c8b47fe6da, 0xaab4457d8b9b78c0, 0x349041fe5163abde, 0x314778ac36e48dc6, 0x2e04849ba5c00c92, 0x2aa77504e8c90e7f
    .quad 0x349041fe5163abde, 0x314778ac36e48dc6, 0x2e04849ba5c00c92, 0x2aa77504e8c90e7f, 0x349041fe5163abde, 0x314778ac36e48dc6, 0x2e04849ba5c00c92, 0x2aa77504e8c90e7f
    .quad 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324976, 0x2a2504e8c90e7f0f, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324976, 0x2a2504e8c90e7f0f
    .quad 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324976, 0x2a2504e8c90e7f0f, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324976, 0x2a2504e8c90e7f0f
    .quad 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324976, 0x2a2504e8c90e7f0f, 0x34307f9458eaf7ae, 0x30ee2b0db92371d2, 0x2d626e9700324976, 0x2a2504e8c90e7f0f
    .quad 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ef, 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ef
    .quad 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ef, 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ef
    .quad 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ef, 0x33dfe5163abdebbc, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ef
    .quad 0x33cfca2c757bd778, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ef, 0x33bf9458eaf7aef0, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ef
    .quad 0x33af28b1d5ef5de2, 0x30561b7246e3a424, 0x2d0ba5c00c925dd4, 0x2983a32439fc3bd6, 0x339e5163abdebbc4, 0x30561b7246e3a424, 0x2d0ba5c00c925dd4, 0x2983a32439fc3bd6
    .quad 0x338ca2c757bd778a, 0x30386dc91b8e9092, 0x2cf74b801924bba8, 0x2983a32439fc3bd6, 0x3379458eaf7aef16, 0xb01e48db91c5bdb2, 0xaca68ffcdb688afa, 0xa961736f180f10a7
    .quad 0x33628b1d5ef5de2a, 0x3020db92371d2126, 0x2cdd2e006492eea0, 0x2983a32439fc3bd6, 0x333458eaf7aef158, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0xa92736f180f10a72
    .quad 0x333458eaf7aef158, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0xa92736f180f10a72, 0x333458eaf7aef158, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0xa92736f180f10a72
    .quad 0x331163abdebbc562, 0xafb236e4716f6c8a, 0xac747fe6db4457d8, 0xa92736f180f10a72, 0x331163abdebbc562, 0xafb236e4716f6c8a, 0xac747fe6db4457d8, 0xa92736f180f10a72
    .quad 0x32d63abdebbc561a, 0x2f97246e3a424dd2, 0x2c4c00c925dd413a, 0x28d921cfe1deb1cb, 0x32d63abdebbc561a, 0x2f97246e3a424dd2, 0x2c4c00c925dd413a, 0x28d921cfe1deb1cb
    .quad 0x32d63abdebbc561a, 0x2f97246e3a424dd2, 0x2c4c00c925dd413a, 0x28d921cfe1deb1cb, 0x32d63abdebbc561a, 0x2f97246e3a424dd2, 0x2c4c00c925dd413a, 0x28d921cfe1deb1cb
    .quad 0x32b8eaf7aef1586e, 0xaf4b7238b7b645a4, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0x32b8eaf7aef1586e, 0xaf4b7238b7b645a4, 0x2b7924bba8274648, 0x281cfe1deb1cb12a
    .quad 0x32a1d5ef5de2b0dc, 0xaf4b7238b7b645a4, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0x326d5ef5de2b0db8, 0x2f22371d2126e970, 0x2b7924bba8274648, 0x281cfe1deb1cb12a
    .quad 0x326d5ef5de2b0db8, 0x2f22371d2126e970, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0x326d5ef5de2b0db8, 0x2f22371d2126e970, 0x2b7924bba8274648, 0x281cfe1deb1cb12a
    .quad 0x326d5ef5de2b0db8, 0x2f22371d2126e970, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0x325abdebbc561b72, 0x2ef1b8e909374b80, 0x2b7924bba8274648, 0x281cfe1deb1cb12a
    .quad 0x32457bd778ac36e4, 0x2ef1b8e909374b80, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0x3225ef5de2b0db92, 0x2ebb8e909374b802, 0xab5b6d115f62e6de, 0xa7e80f10a71a76b3
    .quad 0x3225ef5de2b0db92, 0x2ebb8e909374b802, 0xab5b6d115f62e6de, 0xa7e80f10a71a76b3, 0x3207bd778ac36e48, 0x2ebb8e909374b802, 0xab5b6d115f62e6de, 0xa7e80f10a71a76b3
    .quad 0x3207bd778ac36e48, 0x2ebb8e909374b802, 0xab5b6d115f62e6de, 0xa7e80f10a71a76b3, 0x31eef5de2b0db922, 0x2ea71d2126e97002, 0x2b624977504e8c90, 0x281cfe1deb1cb12a
    .quad 0x31eef5de2b0db922, 0x2ea71d2126e97002, 0x2b624977504e8c90, 0x281cfe1deb1cb12a, 0x31ddebbc561b7246, 0x2e8c74849ba5c00c, 0x2b324bba82746486, 0x27f3f877ac72c4a7
    .quad 0x31cbd778ac36e48e, 0xae5c5bdb22d1ff9a, 0xab16d115f62e6de2, 0xa7d01e214e34ed66, 0x31b7aef1586dc91c, 0xae5c5bdb22d1ff9a, 0xab16d115f62e6de2, 0xa7d01e214e34ed66
    .quad 0x319ebbc561b7246e, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0x319ebbc561b7246e, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c
    .quad 0x318d778ac36e48dc, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0x317aef1586dc91b8, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c
    .quad 0x3165de2b0db92372, 0xadf6f6c8b47fe6da, 0xaab4457d8b9b78c0, 0xa75e214e34ed658c, 0x314778ac36e48dc6, 0x2e04849ba5c00c92, 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a
    .quad 0x314778ac36e48dc6, 0x2e04849ba5c00c92, 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a, 0x312de2b0db92371c, 0x2de2126e97003248, 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a
    .quad 0x312de2b0db92371c, 0x2de2126e97003248, 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a, 0x311bc561b7246e3a, 0x2db09374b801924c, 0xaa515f62e6de301e, 0xa6e0a71a76b2c609
    .quad 0x31078ac36e48dc74, 0x2db09374b801924c, 0xaa515f62e6de301e, 0xa6e0a71a76b2c609, 0x30ee2b0db92371d2, 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ef
    .quad 0x30ee2b0db92371d2, 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ef, 0x30dc561b7246e3a4, 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ef
    .quad 0x30c8ac36e48dc748, 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ef, 0x30b1586dc91b8e90, 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ef
    .quad 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ee, 0x26a58e5894d39f74, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ee, 0x26a58e5894d39f74
    .quad 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ee, 0x26a58e5894d39f74, 0x307586dc91b8e908, 0x2d3374b801924bba, 0x29e04e8c90e7f0ee, 0x26a58e5894d39f74
    .quad 0x30561b7246e3a424, 0x2d0ba5c00c925dd4, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x30561b7246e3a424, 0x2d0ba5c00c925dd4, 0x2983a32439fc3bd6, 0x261cb129a73ee882
    .quad 0x30386dc91b8e9092, 0x2cf74b801924bba8, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x30386dc91b8e9092, 0x2cf74b801924bba8, 0x2983a32439fc3bd6, 0x261cb129a73ee882
    .quad 0x3020db92371d2126, 0x2cdd2e006492eea0, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0xa92736f180f10a72, 0x25c62534e7dd1047
    .quad 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0xa92736f180f10a72, 0x25c62534e7dd1047, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0xa92736f180f10a72, 0x25c62534e7dd1047
    .quad 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0xa92736f180f10a72, 0x25c62534e7dd1047, 0x2fdb7246e3a424dc, 0x2c92e006492eea0a, 0xa92736f180f10a72, 0x25c62534e7dd1047
    .quad 0x2fc6e48dc74849ba, 0x2c6700324977504e, 0x2911921cfe1deb1c, 0x25c62534e7dd1047, 0x2fab92371d2126e8, 0x2c6700324977504e, 0x2911921cfe1deb1c, 0x25c62534e7dd1047
    .quad 0x2fab92371d2126e8, 0x2c6700324977504e, 0x2911921cfe1deb1c, 0x25c62534e7dd1047, 0x2f97246e3a424dd2, 0x2c4c00c925dd413a, 0x28d921cfe1deb1ca, 0x259129a73ee88236
    .quad 0x2f7c91b8e909374c, 0xac1ff9b6d115f62e, 0xa8bb78c0788538d4, 0x25529a73ee88235f, 0x2f7c91b8e909374c, 0xac1ff9b6d115f62e, 0xa8bb78c0788538d4, 0x25529a73ee88235f
    .quad 0x2f692371d2126e96, 0x2c200324977504e8, 0x28d921cfe1deb1ca, 0x259129a73ee88236, 0x2f5246e3a424dd2e, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4
    .quad 0x2f22371d2126e970, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0x2f22371d2126e970, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4
    .quad 0x2f22371d2126e970, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0x2ef1b8e909374b80, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4
    .quad 0x2ef1b8e909374b80, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0x2ef1b8e909374b80, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4
    .quad 0x2ebb8e909374b802, 0xab5b6d115f62e6de, 0xa7e80f10a71a76b2, 0xa498c1177dca0ad1, 0x2ebb8e909374b802, 0xab5b6d115f62e6de, 0xa7e80f10a71a76b2, 0xa498c1177dca0ad1
    .quad 0x2ebb8e909374b802, 0xab5b6d115f62e6de, 0xa7e80f10a71a76b2, 0xa498c1177dca0ad1, 0x2ebb8e909374b802, 0xab5b6d115f62e6de, 0xa7e80f10a71a76b2, 0xa498c1177dca0ad1
    .quad 0x2ea71d2126e97002, 0x2b624977504e8c90, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0x2e8c74849ba5c00c, 0x2b324bba82746486, 0x27f3f877ac72c4a6, 0x24a39f74411afa97
    .quad 0x2e8c74849ba5c00c, 0x2b324bba82746486, 0x27f3f877ac72c4a6, 0x24a39f74411afa97, 0x2e78e909374b8018, 0x2b324bba82746486, 0x27f3f877ac72c4a6, 0x24a39f74411afa97
    .quad 0x2e61d2126e970032, 0x2b025dd413a3243a, 0xa75e214e34ed658c, 0xa3d177dca0ad144c, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0xa3d177dca0ad144c
    .quad 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0xa3d177dca0ad144c, 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0xa3d177dca0ad144c
    .quad 0x2e2d2126e9700324, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0xa3d177dca0ad144c, 0x2e1a424dd2e00648, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0xa3d177dca0ad144c
    .quad 0x2e04849ba5c00c92, 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a, 0xa3d177dca0ad144c, 0x2de2126e97003248, 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a, 0xa3d177dca0ad144c
    .quad 0x2de2126e97003248, 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a, 0xa3d177dca0ad144c, 0x2db09374b801924c, 0xaa515f62e6de301e, 0xa6e0a71a76b2c608, 0xa3977dca0ad144bb
    .quad 0x2db09374b801924c, 0xaa515f62e6de301e, 0xa6e0a71a76b2c608, 0xa3977dca0ad144bb, 0x2db09374b801924c, 0xaa515f62e6de301e, 0xa6e0a71a76b2c608, 0xa3977dca0ad144bb
    .quad 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ee, 0x2381046bea5d7689, 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ee, 0x2381046bea5d7689
    .quad 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ee, 0x2381046bea5d7689, 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ee, 0x2381046bea5d7689
    .quad 0x2d626e9700324976, 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ee, 0x2381046bea5d7689, 0x2d3374b801924bba, 0x29e04e8c90e7f0ee, 0x26a58e5894d39f74, 0x234046bea5d76891
    .quad 0x2d3374b801924bba, 0x29e04e8c90e7f0ee, 0x26a58e5894d39f74, 0x234046bea5d76891, 0x2d3374b801924bba, 0x29e04e8c90e7f0ee, 0x26a58e5894d39f74, 0x234046bea5d76891
    .quad 0x2d0ba5c00c925dd4, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24275, 0x2d0ba5c00c925dd4, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24275
    .quad 0x2d0ba5c00c925dd4, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24275, 0x2cf74b801924bba8, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24275
    .quad 0x2cdd2e006492eea0, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24275, 0x2cdd2e006492eea0, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24275
    .quad 0x2cca5c00c925dd40, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24275, 0x2cb4b801924bba82, 0x295d1921cfe1deb2, 0xa5ea76b2c608bbee, 0xa28415a28976f62d
    .quad 0x2c92e006492eea0a, 0xa92736f180f10a72, 0x25c62534e7dd1046, 0x2277d4baed1213a6, 0x2c92e006492eea0a, 0xa92736f180f10a72, 0x25c62534e7dd1046, 0x2277d4baed1213a6
    .quad 0x2c6700324977504e, 0x2911921cfe1deb1c, 0x25c62534e7dd1046, 0x2277d4baed1213a6, 0x2c6700324977504e, 0x2911921cfe1deb1c, 0x25c62534e7dd1046, 0x2277d4baed1213a6
    .quad 0x2c6700324977504e, 0x2911921cfe1deb1c, 0x25c62534e7dd1046, 0x2277d4baed1213a6, 0x2c4c00c925dd413a, 0x28d921cfe1deb1ca, 0x259129a73ee88236, 0xa205a28976f62cc7
    .quad 0x2c4c00c925dd413a, 0x28d921cfe1deb1ca, 0x259129a73ee88236, 0xa205a28976f62cc7, 0x2c3801924bba8274, 0x28d921cfe1deb1ca, 0x259129a73ee88236, 0xa205a28976f62cc7
    .quad 0x2c200324977504e8, 0x28d921cfe1deb1ca, 0x259129a73ee88236, 0xa205a28976f62cc7, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe
    .quad 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe
    .quad 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe
    .quad 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe
    .quad 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe
    .quad 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x2b7924bba8274648, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe
    .quad 0x2b624977504e8c90, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x2b324bba82746486, 0x27f3f877ac72c4a6, 0x24a39f74411afa96, 0x2165da24274ce381
    .quad 0x2b324bba82746486, 0x27f3f877ac72c4a6, 0x24a39f74411afa96, 0x2165da24274ce381, 0x2b324bba82746486, 0x27f3f877ac72c4a6, 0x24a39f74411afa96, 0x2165da24274ce381
    .quad 0x2b025dd413a3243a, 0xa75e214e34ed658c, 0xa3d177dca0ad144c, 0x207213a671c09ad1, 0x2b025dd413a3243a, 0xa75e214e34ed658c, 0xa3d177dca0ad144c, 0x207213a671c09ad1
    .quad 0x2b025dd413a3243a, 0xa75e214e34ed658c, 0xa3d177dca0ad144c, 0x207213a671c09ad1, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0xa3d177dca0ad144c, 0x207213a671c09ad1
    .quad 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0xa3d177dca0ad144c, 0x207213a671c09ad1, 0x2ad2eea09d1921d0, 0xa75e214e34ed658c, 0xa3d177dca0ad144c, 0x207213a671c09ad1
    .quad 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a, 0xa3d177dca0ad144c, 0x207213a671c09ad1, 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a, 0xa3d177dca0ad144c, 0x207213a671c09ad1
    .quad 0x2aa77504e8c90e7e, 0x2760ef58e5894d3a, 0xa3d177dca0ad144c, 0x207213a671c09ad1, 0x2a8dd413a32439fc, 0x271deb1cb129a73e, 0x23cd1046bea5d768, 0x207213a671c09ad1
    .quad 0x2a8dd413a32439fc, 0x271deb1cb129a73e, 0x23cd1046bea5d768, 0x207213a671c09ad1, 0x2a7ba827464873f8, 0x271deb1cb129a73e, 0x23cd1046bea5d768, 0x207213a671c09ad1
    .quad 0x2a67504e8c90e7f0, 0x271deb1cb129a73e, 0x23cd1046bea5d768, 0x207213a671c09ad1, 0x2a4d413a32439fc4, 0xa6e0a71a76b2c608, 0xa3977dca0ad144ba, 0xa057b16638fd94ba
    .quad 0x2a4d413a32439fc4, 0xa6e0a71a76b2c608, 0xa3977dca0ad144ba, 0xa057b16638fd94ba, 0x2a3a827464873f86, 0x26f7ac72c4a69cfc, 0xa3977dca0ad144ba, 0xa057b16638fd94ba
    .quad 0x2a2504e8c90e7f0e, 0x26deb1cb129a73ee, 0x2381046bea5d7688, 0x20409d338e04d68c, 0x2a0413a32439fc3c, 0xa694e34ed658c116, 0xa357dca0ad144bb8, 0x1ff3a671c09ad17e
    .quad 0x2a0413a32439fc3c, 0xa694e34ed658c116, 0xa357dca0ad144bb8, 0x1ff3a671c09ad17e, 0x29e04e8c90e7f0ee, 0x26a58e5894d39f74, 0x234046bea5d76890, 0x1ff3a671c09ad17e
    .quad 0x29e04e8c90e7f0ee, 0x26a58e5894d39f74, 0x234046bea5d76890, 0x1ff3a671c09ad17e, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4
    .quad 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4
    .quad 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4
    .quad 0x2983a32439fc3bd6, 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x295d1921cfe1deb2, 0xa5ea76b2c608bbee, 0xa28415a28976f62c, 0x9f38e3f652e82070
    .quad 0x295d1921cfe1deb2, 0xa5ea76b2c608bbee, 0xa28415a28976f62c, 0x9f38e3f652e82070, 0x295d1921cfe1deb2, 0xa5ea76b2c608bbee, 0xa28415a28976f62c, 0x9f38e3f652e82070
    .quad 0x294a32439fc3bd64, 0xa5ea76b2c608bbee, 0xa28415a28976f62c, 0x9f38e3f652e82070, 0x293464873f877ac6, 0x25f2c4a69cfba208, 0x22aafa975da24274, 0x1f59c7026b45f7e4
    .quad 0x2911921cfe1deb1c, 0x25c62534e7dd1046, 0x2277d4baed1213a6, 0x1f1c7026b45f7e41, 0x2911921cfe1deb1c, 0x25c62534e7dd1046, 0x2277d4baed1213a6, 0x1f1c7026b45f7e41
    .quad 0x28d921cfe1deb1ca, 0x259129a73ee88236, 0xa205a28976f62cc6, 0x9ec1fb29741037d9, 0x28d921cfe1deb1ca, 0x259129a73ee88236, 0xa205a28976f62cc6, 0x9ec1fb29741037d9
    .quad 0x28d921cfe1deb1ca, 0x259129a73ee88236, 0xa205a28976f62cc6, 0x9ec1fb29741037d9, 0x28d921cfe1deb1ca, 0x259129a73ee88236, 0xa205a28976f62cc6, 0x9ec1fb29741037d9
    .quad 0x28c2439fc3bd6396, 0x25529a73ee88235e, 0x22152ebb4484e99c, 0x1ebc09ad17df904e, 0x28921cfe1deb1cb0, 0x25529a73ee88235e, 0x22152ebb4484e99c, 0x1ebc09ad17df904e
    .quad 0x28921cfe1deb1cb0, 0x25529a73ee88235e, 0x22152ebb4484e99c, 0x1ebc09ad17df904e, 0x28921cfe1deb1cb0, 0x25529a73ee88235e, 0x22152ebb4484e99c, 0x1ebc09ad17df904e
    .quad 0x2860e7f0ef58e588, 0x2524d39f74411afa, 0x21d2ebb4484e99c6, 0x1e9026b45f7e413a, 0x2860e7f0ef58e588, 0x2524d39f74411afa, 0x21d2ebb4484e99c6, 0x1e9026b45f7e413a
    .quad 0x2860e7f0ef58e588, 0x2524d39f74411afa, 0x21d2ebb4484e99c6, 0x1e9026b45f7e413a, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x1dfad17df904e647
    .quad 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x1dfad17df904e647, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x1dfad17df904e647
    .quad 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x1dfad17df904e647, 0x281cfe1deb1cb12a, 0xa4b63045df7282b4, 0xa1544bb7b16638fe, 0x1dfad17df904e647
    .quad 0x2809fc3bd6396252, 0x24c4e7dd1046bea6, 0xa1544bb7b16638fe, 0x1dfad17df904e647, 0x27f3f877ac72c4a6, 0x24a39f74411afa96, 0x2165da24274ce380, 0x1e235a2fbf209cc9
    .quad 0x27cfc3bd63962534, 0x247cfba208d7d4ba, 0x212da24274ce3812, 0x1de5a2fbf209cc8f, 0x27cfc3bd63962534, 0x247cfba208d7d4ba, 0x212da24274ce3812, 0x1de5a2fbf209cc8f
    .quad 0x27cfc3bd63962534, 0x247cfba208d7d4ba, 0x212da24274ce3812, 0x1de5a2fbf209cc8f, 0x27bf877ac72c4a6a, 0xa44822efb9415a28, 0xa0f2edec598e3f64, 0x9db2e8206fb19b8a
    .quad 0x27af0ef58e5894d4, 0xa44822efb9415a28, 0xa0f2edec598e3f64, 0x9db2e8206fb19b8a, 0x279e1deb1cb129a6, 0x2453ee88235f52ec, 0xa0f2edec598e3f64, 0x9db2e8206fb19b8a
    .quad 0x278c3bd63962534e, 0x242f74411afa975e, 0xa0c76f62cc71fb28, 0x9d8741037d8cdc54, 0x277877ac72c4a69c, 0x242f74411afa975e, 0xa0c76f62cc71fb28, 0x9d8741037d8cdc54
    .quad 0x2760ef58e5894d3a, 0xa3d177dca0ad144c, 0x207213a671c09ad0, 0x1d37df904e64758e, 0x271deb1cb129a73e, 0x23cd1046bea5d768, 0x207213a671c09ad0, 0x1d37df904e64758e
    .quad 0x271deb1cb129a73e, 0x23cd1046bea5d768, 0x207213a671c09ad0, 0x1d37df904e64758e, 0x271deb1cb129a73e, 0x23cd1046bea5d768, 0x207213a671c09ad0, 0x1d37df904e64758e
    .quad 0x271deb1cb129a73e, 0x23cd1046bea5d768, 0x207213a671c09ad0, 0x1d37df904e64758e, 0x271deb1cb129a73e, 0x23cd1046bea5d768, 0x207213a671c09ad0, 0x1d37df904e64758e
    .quad 0x270bd63962534e7e, 0xa3977dca0ad144ba, 0xa057b16638fd94ba, 0x9cc037d8cdc538d0, 0x26f7ac72c4a69cfc, 0xa3977dca0ad144ba, 0xa057b16638fd94ba, 0x9cc037d8cdc538d0
    .quad 0x26deb1cb129a73ee, 0x2381046bea5d7688, 0x20409d338e04d68c, 0x9cc037d8cdc538d0, 0x26deb1cb129a73ee, 0x2381046bea5d7688, 0x20409d338e04d68c, 0x9cc037d8cdc538d0
    .quad 0x26cd63962534e7dc, 0x2381046bea5d7688, 0x20409d338e04d68c, 0x9cc037d8cdc538d0, 0x26bac72c4a69cfba, 0x234046bea5d76890, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67cb
    .quad 0x26a58e5894d39f74, 0x234046bea5d76890, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67cb, 0x26863962534e7dd0, 0x234046bea5d76890, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67cb
    .quad 0x26863962534e7dd0, 0x234046bea5d76890, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67cb, 0x2668e5894d39f744, 0x22e1afa975da2426, 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1b
    .quad 0x2668e5894d39f744, 0x22e1afa975da2426, 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1b, 0x2651cb129a73ee88, 0x22e1afa975da2426, 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1b
    .quad 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534
    .quad 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x261cb129a73ee882, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534
    .quad 0x260962534e7dd104, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x25f2c4a69cfba208, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534
    .quad 0x25c62534e7dd1046, 0x2277d4baed1213a6, 0x1f1c7026b45f7e40, 0x1bd3991d63983534, 0x25c62534e7dd1046, 0x2277d4baed1213a6, 0x1f1c7026b45f7e40, 0x1bd3991d63983534
    .quad 0x25c62534e7dd1046, 0x2277d4baed1213a6, 0x1f1c7026b45f7e40, 0x1bd3991d63983534, 0x25a894d39f74411a, 0x225f52ebb4484e9a, 0x9eec7eca5d040df6, 0x9b79b8a719f2b318
    .quad 0x25a894d39f74411a, 0x225f52ebb4484e9a, 0x9eec7eca5d040df6, 0x9b79b8a719f2b318, 0x259129a73ee88236, 0xa205a28976f62cc6, 0x9ec1fb29741037d8, 0x9b79b8a719f2b318
    .quad 0x25529a73ee88235e, 0x22152ebb4484e99c, 0x1ebc09ad17df904e, 0x1b591d639835339f, 0x25529a73ee88235e, 0x22152ebb4484e99c, 0x1ebc09ad17df904e, 0x1b591d639835339f
    .quad 0x25529a73ee88235e, 0x22152ebb4484e99c, 0x1ebc09ad17df904e, 0x1b591d639835339f, 0x25529a73ee88235e, 0x22152ebb4484e99c, 0x1ebc09ad17df904e, 0x1b591d639835339f
    .quad 0x2524d39f74411afa, 0x21d2ebb4484e99c6, 0x1e9026b45f7e413a, 0x9b3b8a719f2b3183, 0x2524d39f74411afa, 0x21d2ebb4484e99c6, 0x1e9026b45f7e413a, 0x9b3b8a719f2b3183
    .quad 0x2524d39f74411afa, 0x21d2ebb4484e99c6, 0x1e9026b45f7e413a, 0x9b3b8a719f2b3183, 0x25034e7dd1046bea, 0x21a75da24274ce38, 0x1e235a2fbf209cc8, 0x1add639835339f4a
    .quad 0x25034e7dd1046bea, 0x21a75da24274ce38, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x24da73ee88235f52, 0x218d768909d338e0, 0x1e235a2fbf209cc8, 0x1add639835339f4a
    .quad 0x24da73ee88235f52, 0x218d768909d338e0, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x24da73ee88235f52, 0x218d768909d338e0, 0x1e235a2fbf209cc8, 0x1add639835339f4a
    .quad 0x24c4e7dd1046bea6, 0xa1544bb7b16638fe, 0x1dfad17df904e646, 0x1ab58e60d4ce7d27, 0x24a39f74411afa96, 0x2165da24274ce380, 0x1e235a2fbf209cc8, 0x1add639835339f4a
    .quad 0x24a39f74411afa96, 0x2165da24274ce380, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x247cfba208d7d4ba, 0x212da24274ce3812, 0x1de5a2fbf209cc8e, 0x1a9639835339f49d
    .quad 0x247cfba208d7d4ba, 0x212da24274ce3812, 0x1de5a2fbf209cc8e, 0x1a9639835339f49d, 0x247cfba208d7d4ba, 0x212da24274ce3812, 0x1de5a2fbf209cc8e, 0x1a9639835339f49d
    .quad 0x2469f74411afa976, 0xa0f2edec598e3f64, 0x9db2e8206fb19b8a, 0x9a5c67cacc60b638, 0x2453ee88235f52ec, 0xa0f2edec598e3f64, 0x9db2e8206fb19b8a, 0x9a5c67cacc60b638
    .quad 0x242f74411afa975e, 0xa0c76f62cc71fb28, 0x9d8741037d8cdc54, 0x1a2cc1a99cfa4e42, 0x242f74411afa975e, 0xa0c76f62cc71fb28, 0x9d8741037d8cdc54, 0x1a2cc1a99cfa4e42
    .quad 0x242f74411afa975e, 0xa0c76f62cc71fb28, 0x9d8741037d8cdc54, 0x1a2cc1a99cfa4e42, 0x241ee88235f52eba, 0x20d4484e99c7026a, 0x1d945f7e413991d6, 0x1a2cc1a99cfa4e42
    .quad 0x240dd1046bea5d76, 0x20b1213a671c09ac, 0x1d717df904e64758, 0x1a2cc1a99cfa4e42, 0x23fba208d7d4baec, 0x20b1213a671c09ac, 0x1d717df904e64758, 0x1a2cc1a99cfa4e42
    .quad 0x23e74411afa975da, 0x207213a671c09ad0, 0x1d37df904e64758e, 0x19d835339f49c846, 0x23cd1046bea5d768, 0x207213a671c09ad0, 0x1d37df904e64758e, 0x19d835339f49c846
    .quad 0x23cd1046bea5d768, 0x207213a671c09ad0, 0x1d37df904e64758e, 0x19d835339f49c846, 0x23ba208d7d4baed0, 0x207213a671c09ad0, 0x1d37df904e64758e, 0x19d835339f49c846
    .quad 0x23a4411afa975da2, 0x20409d338e04d68c, 0x9cc037d8cdc538d0, 0x196a99cfa4e422fc, 0x2381046bea5d7688, 0x20409d338e04d68c, 0x9cc037d8cdc538d0, 0x196a99cfa4e422fc
    .quad 0x2381046bea5d7688, 0x20409d338e04d68c, 0x9cc037d8cdc538d0, 0x196a99cfa4e422fc, 0x234046bea5d76890, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67ca, 0x99098c16c6f740e9
    .quad 0x234046bea5d76890, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67ca, 0x99098c16c6f740e9, 0x234046bea5d76890, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67ca, 0x99098c16c6f740e9
    .quad 0x234046bea5d76890, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67ca, 0x99098c16c6f740e9, 0x22e1afa975da2426, 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1a, 0x191339f49c845f8c
    .quad 0x22e1afa975da2426, 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1a, 0x191339f49c845f8c, 0x22e1afa975da2426, 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1a, 0x191339f49c845f8c
    .quad 0x22e1afa975da2426, 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1a, 0x191339f49c845f8c, 0x22e1afa975da2426, 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1a, 0x191339f49c845f8c
    .quad 0x22e1afa975da2426, 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1a, 0x191339f49c845f8c, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x98782d8dee81d108
    .quad 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x98782d8dee81d108
    .quad 0x22aafa975da24274, 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x2295f52ebb4484ea, 0x9f38e3f652e82070, 0x1bd3991d63983534, 0x98782d8dee81d108
    .quad 0x2277d4baed1213a6, 0x1f1c7026b45f7e40, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x2277d4baed1213a6, 0x1f1c7026b45f7e40, 0x1bd3991d63983534, 0x98782d8dee81d108
    .quad 0x225f52ebb4484e9a, 0x9eec7eca5d040df6, 0x9b79b8a719f2b318, 0x9806c6f740e8840e, 0x225f52ebb4484e9a, 0x9eec7eca5d040df6, 0x9b79b8a719f2b318, 0x9806c6f740e8840e
    .quad 0x224ea5d768909d34, 0x9eec7eca5d040df6, 0x9b79b8a719f2b318, 0x9806c6f740e8840e, 0x223d4baed1213a66, 0x1ef1c09ad17df904, 0x1bacc8eb1cc1a99c, 0x185f49c845f8bbe0
    .quad 0x222a975da24274ce, 0x1ebc09ad17df904e, 0x1b591d639835339e, 0x18149c845f8bbdf9, 0x22152ebb4484e99c, 0x1ebc09ad17df904e, 0x1b591d639835339e, 0x18149c845f8bbdf9
    .quad 0x21f4baed1213a672, 0x9e8fb29741037d8c, 0x9b3b8a719f2b3182, 0x97eb1bdd03a21037, 0x21f4baed1213a672, 0x9e8fb29741037d8c, 0x9b3b8a719f2b3182, 0x97eb1bdd03a21037
    .quad 0x21d2ebb4484e99c6, 0x1e9026b45f7e413a, 0x9b3b8a719f2b3182, 0x97eb1bdd03a21037, 0x21d2ebb4484e99c6, 0x1e9026b45f7e413a, 0x9b3b8a719f2b3182, 0x97eb1bdd03a21037
    .quad 0x21a75da24274ce38, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x21a75da24274ce38, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be
    .quad 0x21a75da24274ce38, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x218d768909d338e0, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be
    .quad 0x218d768909d338e0, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x217aed1213a671c0, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be
    .quad 0x2165da24274ce380, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x214768909d338e04, 0x1dfad17df904e646, 0x1ab58e60d4ce7d26, 0x1772117e2ef7e4a1
    .quad 0x214768909d338e04, 0x1dfad17df904e646, 0x1ab58e60d4ce7d26, 0x1772117e2ef7e4a1, 0x212da24274ce3812, 0x1de5a2fbf209cc8e, 0x1a9639835339f49c, 0x17408bf177bf2507
    .quad 0x212da24274ce3812, 0x1de5a2fbf209cc8e, 0x1a9639835339f49c, 0x17408bf177bf2507, 0x211b4484e99c7026, 0x1dc68befc827323a, 0x1a78e60d4ce7d272, 0x16f17e2ef7e4a0ec
    .quad 0x21068909d338e04c, 0x1dc68befc827323a, 0x1a78e60d4ce7d272, 0x16f17e2ef7e4a0ec, 0x20ea24274ce38136, 0x9d8741037d8cdc54, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8
    .quad 0x20ea24274ce38136, 0x9d8741037d8cdc54, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8, 0x20d4484e99c7026a, 0x1d945f7e413991d6, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8
    .quad 0x20b1213a671c09ac, 0x1d717df904e64758, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8, 0x20b1213a671c09ac, 0x1d717df904e64758, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8
    .quad 0x207213a671c09ad0, 0x1d37df904e64758e, 0x19d835339f49c846, 0x963d1081b5f13802, 0x207213a671c09ad0, 0x1d37df904e64758e, 0x19d835339f49c846, 0x963d1081b5f13802
    .quad 0x207213a671c09ad0, 0x1d37df904e64758e, 0x19d835339f49c846, 0x963d1081b5f13802, 0x207213a671c09ad0, 0x1d37df904e64758e, 0x19d835339f49c846, 0x963d1081b5f13802
    .quad 0x20409d338e04d68c, 0x9cc037d8cdc538d0, 0x196a99cfa4e422fc, 0x16077bf250763ff1, 0x20409d338e04d68c, 0x9cc037d8cdc538d0, 0x196a99cfa4e422fc, 0x16077bf250763ff1
    .quad 0x20409d338e04d68c, 0x9cc037d8cdc538d0, 0x196a99cfa4e422fc, 0x16077bf250763ff1, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67ca, 0x99098c16c6f740e8, 0x95b081b5f13801da
    .quad 0x1ff3a671c09ad17e, 0x9c5bec66e29c67ca, 0x99098c16c6f740e8, 0x95b081b5f13801da, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67ca, 0x99098c16c6f740e8, 0x95b081b5f13801da
    .quad 0x1ff3a671c09ad17e, 0x9c5bec66e29c67ca, 0x99098c16c6f740e8, 0x95b081b5f13801da, 0x1ff3a671c09ad17e, 0x9c5bec66e29c67ca, 0x99098c16c6f740e8, 0x95b081b5f13801da
    .quad 0x1fcd338e04d68bf0, 0x9c5bec66e29c67ca, 0x99098c16c6f740e8, 0x95b081b5f13801da, 0x1fcd338e04d68bf0, 0x9c5bec66e29c67ca, 0x99098c16c6f740e8, 0x95b081b5f13801da
    .quad 0x1fcd338e04d68bf0, 0x9c5bec66e29c67ca, 0x99098c16c6f740e8, 0x95b081b5f13801da, 0x1fba671c09ad17e0, 0x9c5bec66e29c67ca, 0x99098c16c6f740e8, 0x95b081b5f13801da
    .quad 0x1fa4ce38135a2fbe, 0x1c6209cc8eb1cc1a, 0x191339f49c845f8c, 0x95b081b5f13801da, 0x1f8338e04d68befc, 0x1c304e64758e60d4, 0x18e9cfa4e422fc5e, 0x956036be27003b40
    .quad 0x1f8338e04d68befc, 0x1c304e64758e60d4, 0x18e9cfa4e422fc5e, 0x956036be27003b40, 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da001
    .quad 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da001, 0x1f59c7026b45f7e4, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da001
    .quad 0x1f438e04d68befc8, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da001, 0x1f1c7026b45f7e40, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da001
    .quad 0x1f1c7026b45f7e40, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da001, 0x1f1c7026b45f7e40, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da001
    .quad 0x1f08e04d68befc82, 0x1bacc8eb1cc1a99c, 0x185f49c845f8bbe0, 0x94fb5f13801da001, 0x1ef1c09ad17df904, 0x1bacc8eb1cc1a99c, 0x185f49c845f8bbe0, 0x94fb5f13801da001
    .quad 0x1ebc09ad17df904e, 0x1b591d639835339e, 0x18149c845f8bbdf8, 0x14d283b1ff897ffe, 0x1ebc09ad17df904e, 0x1b591d639835339e, 0x18149c845f8bbdf8, 0x14d283b1ff897ffe
    .quad 0x1ebc09ad17df904e, 0x1b591d639835339e, 0x18149c845f8bbdf8, 0x14d283b1ff897ffe, 0x1ebc09ad17df904e, 0x1b591d639835339e, 0x18149c845f8bbdf8, 0x14d283b1ff897ffe
    .quad 0x1ea8135a2fbf209c, 0x1b591d639835339e, 0x18149c845f8bbdf8, 0x14d283b1ff897ffe, 0x1e9026b45f7e413a, 0x9b3b8a719f2b3182, 0x97eb1bdd03a21036, 0x9497c4e007680022
    .quad 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea
    .quad 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea
    .quad 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea, 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea
    .quad 0x1e235a2fbf209cc8, 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea, 0x1dfad17df904e646, 0x1ab58e60d4ce7d26, 0x1772117e2ef7e4a0, 0x142d8ffc4bffef03
    .quad 0x1dfad17df904e646, 0x1ab58e60d4ce7d26, 0x1772117e2ef7e4a0, 0x142d8ffc4bffef03, 0x1dfad17df904e646, 0x1ab58e60d4ce7d26, 0x1772117e2ef7e4a0, 0x142d8ffc4bffef03
    .quad 0x1de5a2fbf209cc8e, 0x1a9639835339f49c, 0x17408bf177bf2506, 0x14063ff12fffbc0b, 0x1dc68befc827323a, 0x1a78e60d4ce7d272, 0x16f17e2ef7e4a0ec, 0x139ff897ffde0598
    .quad 0x1dc68befc827323a, 0x1a78e60d4ce7d272, 0x16f17e2ef7e4a0ec, 0x139ff897ffde0598, 0x1daa2fbf209cc8ea, 0x1a61cc1a99cfa4e4, 0x16f17e2ef7e4a0ec, 0x139ff897ffde0598
    .quad 0x1daa2fbf209cc8ea, 0x1a61cc1a99cfa4e4, 0x16f17e2ef7e4a0ec, 0x139ff897ffde0598, 0x1d945f7e413991d6, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8, 0x92fda00087e99fc0
    .quad 0x1d717df904e64758, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8, 0x92fda00087e99fc0, 0x1d717df904e64758, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8, 0x92fda00087e99fc0
    .quad 0x1d37df904e64758e, 0x19d835339f49c846, 0x963d1081b5f13802, 0x12c2fffbc0b301fe, 0x1d37df904e64758e, 0x19d835339f49c846, 0x963d1081b5f13802, 0x12c2fffbc0b301fe
    .quad 0x1d37df904e64758e, 0x19d835339f49c846, 0x963d1081b5f13802, 0x12c2fffbc0b301fe, 0x1d37df904e64758e, 0x19d835339f49c846, 0x963d1081b5f13802, 0x12c2fffbc0b301fe
    .quad 0x1d1f7e413991d63a, 0x99bf2b3182d8dee8, 0x963d1081b5f13802, 0x12c2fffbc0b301fe, 0x1d1f7e413991d63a, 0x99bf2b3182d8dee8, 0x963d1081b5f13802, 0x12c2fffbc0b301fe
    .quad 0x1d0efc827323ac72, 0x19c06a673e93908c, 0x963d1081b5f13802, 0x12c2fffbc0b301fe, 0x1cfdf904e64758e6, 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe
    .quad 0x1cebf209cc8eb1cc, 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe, 0x1cd7e413991d6398, 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe
    .quad 0x1cbf904e64758e60, 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe, 0x1cbf904e64758e60, 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe
    .quad 0x1caf209cc8eb1cc2, 0x994598c16c6f740e, 0x95f1081b5f13801e, 0x1297ffde05980fef, 0x1c9e413991d63982, 0x1955339f49c845f8, 0x16077bf250763ff0, 0x12c2fffbc0b301fe
    .quad 0x1c8c827323ac7306, 0x1934ce7d272117e2, 0x15edefc941d8ffc4, 0x1297ffde05980fef, 0x1c7904e64758e60c, 0x1934ce7d272117e2, 0x15edefc941d8ffc4, 0x1297ffde05980fef
    .quad 0x1c6209cc8eb1cc1a, 0x191339f49c845f8c, 0x95b081b5f13801da, 0x91a0fd33f8086877, 0x1c304e64758e60d4, 0x18e9cfa4e422fc5e, 0x956036be27003b40, 0x91a0fd33f8086877
    .quad 0x1c304e64758e60d4, 0x18e9cfa4e422fc5e, 0x956036be27003b40, 0x91a0fd33f8086877, 0x1c304e64758e60d4, 0x18e9cfa4e422fc5e, 0x956036be27003b40, 0x91a0fd33f8086877
    .quad 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da000, 0x91a0fd33f8086877, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da000, 0x91a0fd33f8086877
    .quad 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da000, 0x91a0fd33f8086877, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da000, 0x91a0fd33f8086877
    .quad 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da000, 0x91a0fd33f8086877, 0x1bd3991d63983534, 0x98782d8dee81d108, 0x94fb5f13801da000, 0x91a0fd33f8086877
    .quad 0x1bacc8eb1cc1a99c, 0x185f49c845f8bbe0, 0x94fb5f13801da000, 0x91a0fd33f8086877, 0x1bacc8eb1cc1a99c, 0x185f49c845f8bbe0, 0x94fb5f13801da000, 0x91a0fd33f8086877
    .quad 0x1bacc8eb1cc1a99c, 0x185f49c845f8bbe0, 0x94fb5f13801da000, 0x91a0fd33f8086877, 0x1b9991d63983533a, 0x9806c6f740e8840e, 0x14a41d8ffc4bffee, 0x11602cc07f79788c
    .quad 0x1b8323ac7306a674, 0x9806c6f740e8840e, 0x14a41d8ffc4bffee, 0x11602cc07f79788c, 0x1b591d639835339e, 0x18149c845f8bbdf8, 0x14d283b1ff897ffe, 0x915fa67f010d0ee7
    .quad 0x1b591d639835339e, 0x18149c845f8bbdf8, 0x14d283b1ff897ffe, 0x915fa67f010d0ee7, 0x1b591d639835339e, 0x18149c845f8bbdf8, 0x14d283b1ff897ffe, 0x915fa67f010d0ee7
    .quad 0x1b423ac7306a673e, 0x17f272117e2ef7e4, 0x14a41d8ffc4bffee, 0x11602cc07f79788c, 0x1b11d639835339f4, 0x17c3908bf177bf24, 0x1480763ff12fffbc, 0x10f6603fbcbc462d
    .quad 0x1b11d639835339f4, 0x17c3908bf177bf24, 0x1480763ff12fffbc, 0x10f6603fbcbc462d, 0x1b11d639835339f4, 0x17c3908bf177bf24, 0x1480763ff12fffbc, 0x10f6603fbcbc462d
    .quad 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea, 0x10980fef2f118b5a, 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea, 0x10980fef2f118b5a
    .quad 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea, 0x10980fef2f118b5a, 0x1add639835339f4a, 0x976bdd03a21036be, 0x93f3801da00087ea, 0x10980fef2f118b5a
    .quad 0x1acac7306a673e94, 0x976bdd03a21036be, 0x93f3801da00087ea, 0x10980fef2f118b5a, 0x1ab58e60d4ce7d26, 0x1772117e2ef7e4a0, 0x142d8ffc4bffef02, 0x10d980fef2f118b6
    .quad 0x1a9639835339f49c, 0x17408bf177bf2506, 0x14063ff12fffbc0a, 0x10c301fde5e2316b, 0x1a9639835339f49c, 0x17408bf177bf2506, 0x14063ff12fffbc0a, 0x10c301fde5e2316b
    .quad 0x1a78e60d4ce7d272, 0x16f17e2ef7e4a0ec, 0x139ff897ffde0598, 0x100fde5e2316b415, 0x1a78e60d4ce7d272, 0x16f17e2ef7e4a0ec, 0x139ff897ffde0598, 0x100fde5e2316b415
    .quad 0x1a61cc1a99cfa4e4, 0x16f17e2ef7e4a0ec, 0x139ff897ffde0598, 0x100fde5e2316b415, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8, 0x92fda00087e99fc0, 0x8f90d0ee74a5f593
    .quad 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8, 0x92fda00087e99fc0, 0x8f90d0ee74a5f593, 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8, 0x92fda00087e99fc0, 0x8f90d0ee74a5f593
    .quad 0x1a2cc1a99cfa4e42, 0x16b7e2ef7e4a0ec8, 0x92fda00087e99fc0, 0x8f90d0ee74a5f593, 0x1a19835339f49c84, 0x16b7e2ef7e4a0ec8, 0x92fda00087e99fc0, 0x8f90d0ee74a5f593
    .quad 0x1a0306a673e93908, 0x16b7e2ef7e4a0ec8, 0x92fda00087e99fc0, 0x8f90d0ee74a5f593, 0x19d835339f49c846, 0x963d1081b5f13802, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c
    .quad 0x19d835339f49c846, 0x963d1081b5f13802, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c, 0x19d835339f49c846, 0x963d1081b5f13802, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c
    .quad 0x19c06a673e93908c, 0x963d1081b5f13802, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c, 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c
    .quad 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c, 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c
    .quad 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c, 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c
    .quad 0x196a99cfa4e422fc, 0x16077bf250763ff0, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c, 0x1955339f49c845f8, 0x16077bf250763ff0, 0x12c2fffbc0b301fe, 0x8f4a1dce94beb25c
    .quad 0x1934ce7d272117e2, 0x15edefc941d8ffc4, 0x1297ffde05980fee, 0x0f52f118b5a0a6d2, 0x1934ce7d272117e2, 0x15edefc941d8ffc4, 0x1297ffde05980fee, 0x0f52f118b5a0a6d2
    .quad 0x191339f49c845f8c, 0x95b081b5f13801da, 0x91a0fd33f8086876, 0x8e63a52fac970496, 0x191339f49c845f8c, 0x95b081b5f13801da, 0x91a0fd33f8086876, 0x8e63a52fac970496
    .quad 0x18e9cfa4e422fc5e, 0x956036be27003b40, 0x91a0fd33f8086876, 0x8e63a52fac970496, 0x18e9cfa4e422fc5e, 0x956036be27003b40, 0x91a0fd33f8086876, 0x8e63a52fac970496
    .quad 0x18e9cfa4e422fc5e, 0x956036be27003b40, 0x91a0fd33f8086876, 0x8e63a52fac970496, 0x18d39f49c845f8bc, 0x956036be27003b40, 0x91a0fd33f8086876, 0x8e63a52fac970496
    .quad 0x18acfa4e422fc5de, 0x155f9283b1ff8980, 0x91a0fd33f8086876, 0x8e63a52fac970496, 0x18acfa4e422fc5de, 0x155f9283b1ff8980, 0x91a0fd33f8086876, 0x8e63a52fac970496
    .quad 0x18acfa4e422fc5de, 0x155f9283b1ff8980, 0x91a0fd33f8086876, 0x8e63a52fac970496, 0x1899f49c845f8bbe, 0x94fb5f13801da000, 0x91a0fd33f8086876, 0x8e63a52fac970496
    .quad 0x1883e93908bf177c, 0x94fb5f13801da000, 0x91a0fd33f8086876, 0x8e63a52fac970496, 0x185f49c845f8bbe0, 0x94fb5f13801da000, 0x91a0fd33f8086876, 0x8e63a52fac970496
    .quad 0x185f49c845f8bbe0, 0x94fb5f13801da000, 0x91a0fd33f8086876, 0x8e63a52fac970496, 0x185f49c845f8bbe0, 0x94fb5f13801da000, 0x91a0fd33f8086876, 0x8e63a52fac970496
    .quad 0x184e93908bf177be, 0x150250763ff13000, 0x91a0fd33f8086876, 0x8e63a52fac970496, 0x183d272117e2ef7e, 0x14d283b1ff897ffe, 0x915fa67f010d0ee6, 0x8e14a5f592e092ca
    .quad 0x182a4e422fc5defc, 0x14d283b1ff897ffe, 0x915fa67f010d0ee6, 0x8e14a5f592e092ca, 0x18149c845f8bbdf8, 0x14d283b1ff897ffe, 0x915fa67f010d0ee6, 0x8e14a5f592e092ca
    .quad 0x17f272117e2ef7e4, 0x14a41d8ffc4bffee, 0x11602cc07f79788c, 0x0e06b414da3eda6d, 0x17f272117e2ef7e4, 0x14a41d8ffc4bffee, 0x11602cc07f79788c, 0x0e06b414da3eda6d
    .quad 0x17c3908bf177bf24, 0x1480763ff12fffbc, 0x10f6603fbcbc462c, 0x0db6829b47db4da0, 0x17c3908bf177bf24, 0x1480763ff12fffbc, 0x10f6603fbcbc462c, 0x0db6829b47db4da0
    .quad 0x17c3908bf177bf24, 0x1480763ff12fffbc, 0x10f6603fbcbc462c, 0x0db6829b47db4da0, 0x179c845f8bbdf928, 0x142d8ffc4bffef02, 0x10d980fef2f118b6, 0x8d77d64b824b2605
    .quad 0x179c845f8bbdf928, 0x142d8ffc4bffef02, 0x10d980fef2f118b6, 0x8d77d64b824b2605, 0x179c845f8bbdf928, 0x142d8ffc4bffef02, 0x10d980fef2f118b6, 0x8d77d64b824b2605
    .quad 0x178908bf177bf250, 0x142d8ffc4bffef02, 0x10d980fef2f118b6, 0x8d77d64b824b2605, 0x1772117e2ef7e4a0, 0x142d8ffc4bffef02, 0x10d980fef2f118b6, 0x8d77d64b824b2605
    .quad 0x1b408bf177bf2506, 0x18063ff12fffbc0a, 0x14c301fde5e2316a, 0x118414da3eda6cfe, 0x1b408bf177bf2506, 0x18063ff12fffbc0a, 0x14c301fde5e2316a, 0x118414da3eda6cfe
    .quad 0x1b408bf177bf2506, 0x18063ff12fffbc0a, 0x14c301fde5e2316a, 0x118414da3eda6cfe, 0x1af17e2ef7e4a0ec, 0x179ff897ffde0598, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca
    .quad 0x1af17e2ef7e4a0ec, 0x179ff897ffde0598, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x1af17e2ef7e4a0ec, 0x179ff897ffde0598, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca
    .quad 0x1af17e2ef7e4a0ec, 0x179ff897ffde0598, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x1af17e2ef7e4a0ec, 0x179ff897ffde0598, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca
    .quad 0x1ab7e2ef7e4a0ec8, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07, 0x1ab7e2ef7e4a0ec8, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07
    .quad 0x1ab7e2ef7e4a0ec8, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07, 0x1ab7e2ef7e4a0ec8, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07
    .quad 0x1a9f8bbdf9283b20, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07, 0x1a9f8bbdf9283b20, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07
    .quad 0x1a8f177bf2507640, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07, 0x1a7e2ef7e4a0ec80, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07
    .quad 0x1a6c5defc941d900, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07, 0x1a58bbdf9283b200, 0x96fda00087e99fc0, 0x9390d0ee74a5f592, 0x904c125930261b07
    .quad 0x1a4177bf250763fe, 0x17012fffbc0b3020, 0x9390d0ee74a5f592, 0x904c125930261b07, 0x1a077bf250763ff0, 0x16c2fffbc0b301fe, 0x934a1dce94beb25c, 0x8fc25930261b069f
    .quad 0x1a077bf250763ff0, 0x16c2fffbc0b301fe, 0x934a1dce94beb25c, 0x8fc25930261b069f, 0x1a077bf250763ff0, 0x16c2fffbc0b301fe, 0x934a1dce94beb25c, 0x8fc25930261b069f
    .quad 0x1a077bf250763ff0, 0x16c2fffbc0b301fe, 0x934a1dce94beb25c, 0x8fc25930261b069f, 0x19edefc941d8ffc4, 0x1697ffde05980fee, 0x1352f118b5a0a6d2, 0x8fc25930261b069f
    .quad 0x19edefc941d8ffc4, 0x1697ffde05980fee, 0x1352f118b5a0a6d2, 0x8fc25930261b069f, 0x19dbdf9283b1ff88, 0x1697ffde05980fee, 0x1352f118b5a0a6d2, 0x8fc25930261b069f
    .quad 0x19c7bf250763ff12, 0x167fff7816603fbc, 0x132788c5ad053690, 0x8fc25930261b069f, 0x19aefc941d8ffc4c, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91
    .quad 0x19aefc941d8ffc4c, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91, 0x199df9283b1ff898, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91
    .quad 0x198bf250763ff130, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91, 0x1977e4a0ec7fe260, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91
    .quad 0x195f9283b1ff8980, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91, 0x195f9283b1ff8980, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91
    .quad 0x194f250763ff1300, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91, 0x193e4a0ec7fe2600, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91
    .quad 0x192c941d8ffc4c00, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91, 0x1919283b1ff89800, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91
    .quad 0x190250763ff13000, 0x95a0fd33f8086876, 0x9263a52fac970496, 0x8f030261b069ec91, 0x18d283b1ff897ffe, 0x955fa67f010d0ee6, 0x9214a5f592e092ca, 0x0ebfb3c9f2c26dd4
    .quad 0x18d283b1ff897ffe, 0x955fa67f010d0ee6, 0x9214a5f592e092ca, 0x0ebfb3c9f2c26dd4, 0x18d283b1ff897ffe, 0x955fa67f010d0ee6, 0x9214a5f592e092ca, 0x0ebfb3c9f2c26dd4
    .quad 0x18a41d8ffc4bffee, 0x15602cc07f79788c, 0x1206b414da3eda6c, 0x0ebfb3c9f2c26dd4, 0x18a41d8ffc4bffee, 0x15602cc07f79788c, 0x1206b414da3eda6c, 0x0ebfb3c9f2c26dd4
    .quad 0x18a41d8ffc4bffee, 0x15602cc07f79788c, 0x1206b414da3eda6c, 0x0ebfb3c9f2c26dd4, 0x1880763ff12fffbc, 0x14f6603fbcbc462c, 0x11b6829b47db4da0, 0x8e530d834f648b0c
    .quad 0x1880763ff12fffbc, 0x14f6603fbcbc462c, 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x182d8ffc4bffef02, 0x14d980fef2f118b6, 0x9177d64b824b2604, 0x8e286c1a7b24585d
    .quad 0x182d8ffc4bffef02, 0x14d980fef2f118b6, 0x9177d64b824b2604, 0x8e286c1a7b24585d, 0x182d8ffc4bffef02, 0x14d980fef2f118b6, 0x9177d64b824b2604, 0x8e286c1a7b24585d
    .quad 0x182d8ffc4bffef02, 0x14d980fef2f118b6, 0x9177d64b824b2604, 0x8e286c1a7b24585d, 0x182d8ffc4bffef02, 0x14d980fef2f118b6, 0x9177d64b824b2604, 0x8e286c1a7b24585d
    .quad 0x182d8ffc4bffef02, 0x14d980fef2f118b6, 0x9177d64b824b2604, 0x8e286c1a7b24585d, 0x181b1ff897ffde06, 0x94b9fc04343b9d28, 0x9177d64b824b2604, 0x8e286c1a7b24585d
    .quad 0x18063ff12fffbc0a, 0x14c301fde5e2316a, 0x118414da3eda6cfe, 0x8e286c1a7b24585d, 0x17e8ffc4bffef02c, 0x14980fef2f118b5a, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320
    .quad 0x17e8ffc4bffef02c, 0x14980fef2f118b5a, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x17d1ff897ffde05a, 0x947fc04343b9d298, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320
    .quad 0x179ff897ffde0598, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04d, 0x179ff897ffde0598, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04d
    .quad 0x179ff897ffde0598, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04d, 0x179ff897ffde0598, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04d
    .quad 0x178ff12fffbc0b30, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04d, 0x177fe25fff781660, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04d
    .quad 0x176fc4bffef02cc0, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04d, 0x175f897ffde05980, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04d
    .quad 0x174f12fffbc0b302, 0x9390d0ee74a5f592, 0x904c125930261b06, 0x8cf3d922c2e70266, 0x173e25fff7816604, 0x9390d0ee74a5f592, 0x904c125930261b06, 0x8cf3d922c2e70266
    .quad 0x172c4bffef02cc08, 0x9390d0ee74a5f592, 0x904c125930261b06, 0x8cf3d922c2e70266, 0x171897ffde059810, 0x9390d0ee74a5f592, 0x904c125930261b06, 0x8cf3d922c2e70266
    .quad 0x17012fffbc0b3020, 0x9390d0ee74a5f592, 0x904c125930261b06, 0x8cf3d922c2e70266, 0x16c2fffbc0b301fe, 0x934a1dce94beb25c, 0x8fc25930261b069e, 0x8c7922c2e7026587
    .quad 0x16c2fffbc0b301fe, 0x934a1dce94beb25c, 0x8fc25930261b069e, 0x8c7922c2e7026587, 0x16c2fffbc0b301fe, 0x934a1dce94beb25c, 0x8fc25930261b069e, 0x8c7922c2e7026587
    .quad 0x16c2fffbc0b301fe, 0x934a1dce94beb25c, 0x8fc25930261b069e, 0x8c7922c2e7026587, 0x1697ffde05980fee, 0x1352f118b5a0a6d2, 0x8fc25930261b069e, 0x8c7922c2e7026587
    .quad 0x1697ffde05980fee, 0x1352f118b5a0a6d2, 0x8fc25930261b069e, 0x8c7922c2e7026587, 0x1697ffde05980fee, 0x1352f118b5a0a6d2, 0x8fc25930261b069e, 0x8c7922c2e7026587
    .quad 0x167fff7816603fbc, 0x132788c5ad053690, 0x8fc25930261b069e, 0x8c7922c2e7026587, 0x167fff7816603fbc, 0x132788c5ad053690, 0x8fc25930261b069e, 0x8c7922c2e7026587
    .quad 0x166ffef02cc07f78, 0x132788c5ad053690, 0x8fc25930261b069e, 0x8c7922c2e7026587, 0x165ffde05980fef2, 0x130e2316b414da3e, 0x0fbb4d9fb3c9f2c2, 0x0c5b74f463f669e6
    .quad 0x164ffbc0b301fde6, 0x92cdce94beb25c12, 0x8f664c0986c1a7b2, 0x8c0161738132c340, 0x163ff7816603fbcc, 0x92cdce94beb25c12, 0x8f664c0986c1a7b2, 0x8c0161738132c340
    .quad 0x162fef02cc07f798, 0x92cdce94beb25c12, 0x8f664c0986c1a7b2, 0x8c0161738132c340, 0x161fde05980fef2e, 0x12d118b5a0a6d1f6, 0x0f8a6cfd9e4f9612, 0x0c46e9e8c7ecd3cc
    .quad 0x160fbc0b301fde5e, 0x12918b5a0a6d1f6c, 0x0f5367ecf27cb09a, 0x0c174f463f669e60, 0x15ff7816603fbcbc, 0x12918b5a0a6d1f6c, 0x0f5367ecf27cb09a, 0x0c174f463f669e60
    .quad 0x15eef02cc07f7978, 0x12918b5a0a6d1f6c, 0x0f5367ecf27cb09a, 0x0c174f463f669e60, 0x15dde05980fef2f0, 0x12918b5a0a6d1f6c, 0x0f5367ecf27cb09a, 0x0c174f463f669e60
    .quad 0x15cbc0b301fde5e2, 0x1258b5a0a6d1f6d2, 0x0f167ecf27cb09b6, 0x0bd4f463f669e5ff, 0x15b7816603fbcbc4, 0x1258b5a0a6d1f6d2, 0x0f167ecf27cb09b6, 0x0bd4f463f669e5ff
    .quad 0x159e05980fef2f12, 0x923d297d64b824b2, 0x8ed8130d834f648a, 0x8b90b9c09961a016, 0x159e05980fef2f12, 0x923d297d64b824b2, 0x8ed8130d834f648a, 0x8b90b9c09961a016
    .quad 0x158c0b301fde5e22, 0x12416b414da3eda6, 0x0ef9fb3c9f2c26dc, 0x0bb3d18fd9a797fb, 0x157816603fbcbc46, 0x1206b414da3eda6c, 0x0ebfb3c9f2c26dd4, 0x8b4738132c3402ba
    .quad 0x15602cc07f79788c, 0x1206b414da3eda6c, 0x0ebfb3c9f2c26dd4, 0x8b4738132c3402ba, 0x14f6603fbcbc462c, 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6
    .quad 0x14f6603fbcbc462c, 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6, 0x14f6603fbcbc462c, 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6
    .quad 0x14f6603fbcbc462c, 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6, 0x14f6603fbcbc462c, 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6
    .quad 0x14f6603fbcbc462c, 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6, 0x14f6603fbcbc462c, 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6
    .quad 0x14d980fef2f118b6, 0x9177d64b824b2604, 0x8e286c1a7b24585c, 0x8adc09961a015d29, 0x14d980fef2f118b6, 0x9177d64b824b2604, 0x8e286c1a7b24585c, 0x8adc09961a015d29
    .quad 0x14c301fde5e2316a, 0x118414da3eda6cfe, 0x8e286c1a7b24585c, 0x8adc09961a015d29, 0x14980fef2f118b5a, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515b
    .quad 0x14980fef2f118b5a, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515b, 0x14980fef2f118b5a, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515b
    .quad 0x14801fde5e2316b4, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515b, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84
    .quad 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84
    .quad 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84
    .quad 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84
    .quad 0x140fde5e2316b414, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x13ffbcbc462d682a, 0x9092e092c98130d8, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84
    .quad 0x13ef79788c5ad052, 0x10a68fb69b3f6794, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x13def2f118b5a0a6, 0x108a3eda6cfd9e50, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84
    .quad 0x13cde5e2316b414e, 0x906704964c0986c2, 0x0d06136e9e8c7ecc, 0x09c3cbfd45aea4f7, 0x13bbcbc462d6829a, 0x10747db4d9fb3c9e, 0x0d32c26dd3d18fda, 0x89d61a015d28ad84
    .quad 0x13a79788c5ad0536, 0x1051f6d367ecf27c, 0x0d06136e9e8c7ecc, 0x09c3cbfd45aea4f7, 0x138e5e2316b414da, 0x101f6d367ecf27ca, 0x0cd09b74f463f66a, 0x895a015d28ad8454
    .quad 0x138e5e2316b414da, 0x101f6d367ecf27ca, 0x0cd09b74f463f66a, 0x895a015d28ad8454, 0x137cbc462d6829b4, 0x101f6d367ecf27ca, 0x0cd09b74f463f66a, 0x895a015d28ad8454
    .quad 0x1369788c5ad05368, 0x101f6d367ecf27ca, 0x0cd09b74f463f66a, 0x895a015d28ad8454, 0x1352f118b5a0a6d2, 0x8fc25930261b069e, 0x8c7922c2e7026586, 0x89200ae9456c229c
    .quad 0x132788c5ad053690, 0x8fc25930261b069e, 0x8c7922c2e7026586, 0x89200ae9456c229c, 0x132788c5ad053690, 0x8fc25930261b069e, 0x8c7922c2e7026586, 0x89200ae9456c229c
    .quad 0x132788c5ad053690, 0x8fc25930261b069e, 0x8c7922c2e7026586, 0x89200ae9456c229c, 0x130e2316b414da3e, 0x0fbb4d9fb3c9f2c2, 0x0c5b74f463f669e6, 0x8895d28ad8453814
    .quad 0x130e2316b414da3e, 0x0fbb4d9fb3c9f2c2, 0x0c5b74f463f669e6, 0x8895d28ad8453814, 0x12fc462d6829b47e, 0x8f92c98130d834f6, 0x8c322c2e70265868, 0x8895d28ad8453814
    .quad 0x12e88c5ad05368fa, 0x0fa69b3f6793e584, 0x0c5b74f463f669e6, 0x8895d28ad8453814, 0x12d118b5a0a6d1f6, 0x0f8a6cfd9e4f9612, 0x0c46e9e8c7ecd3cc, 0x8895d28ad8453814
    .quad 0x12918b5a0a6d1f6c, 0x0f5367ecf27cb09a, 0x0c174f463f669e60, 0x8895d28ad8453814, 0x12918b5a0a6d1f6c, 0x0f5367ecf27cb09a, 0x0c174f463f669e60, 0x8895d28ad8453814
    .quad 0x12918b5a0a6d1f6c, 0x0f5367ecf27cb09a, 0x0c174f463f669e60, 0x8895d28ad8453814, 0x12918b5a0a6d1f6c, 0x0f5367ecf27cb09a, 0x0c174f463f669e60, 0x8895d28ad8453814
    .quad 0x1258b5a0a6d1f6d2, 0x0f167ecf27cb09b6, 0x0bd4f463f669e5fe, 0x08845aea4f758fd8, 0x1258b5a0a6d1f6d2, 0x0f167ecf27cb09b6, 0x0bd4f463f669e5fe, 0x08845aea4f758fd8
    .quad 0x1258b5a0a6d1f6d2, 0x0f167ecf27cb09b6, 0x0bd4f463f669e5fe, 0x08845aea4f758fd8, 0x1258b5a0a6d1f6d2, 0x0f167ecf27cb09b6, 0x0bd4f463f669e5fe, 0x08845aea4f758fd8
    .quad 0x12416b414da3eda6, 0x0ef9fb3c9f2c26dc, 0x0bb3d18fd9a797fa, 0x08616ba93dd63f5f, 0x1206b414da3eda6c, 0x0ebfb3c9f2c26dd4, 0x8b4738132c3402ba, 0x87e456c229c0a0d0
    .quad 0x1206b414da3eda6c, 0x0ebfb3c9f2c26dd4, 0x8b4738132c3402ba, 0x87e456c229c0a0d0, 0x1206b414da3eda6c, 0x0ebfb3c9f2c26dd4, 0x8b4738132c3402ba, 0x87e456c229c0a0d0
    .quad 0x1206b414da3eda6c, 0x0ebfb3c9f2c26dd4, 0x8b4738132c3402ba, 0x87e456c229c0a0d0, 0x11ead05368fb69b4, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6, 0x8785b08a7028341d
    .quad 0x11ead05368fb69b4, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6, 0x8785b08a7028341d, 0x11d5a0a6d1f6d368, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6, 0x8785b08a7028341d
    .quad 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6, 0x8785b08a7028341d, 0x11b6829b47db4da0, 0x8e530d834f648b0c, 0x0af8fd9a797fa8b6, 0x8785b08a7028341d
    .quad 0x119a0a6d1f6d367e, 0x0e49e4f96136e9e8, 0x0af8fd9a797fa8b6, 0x8785b08a7028341d, 0x119a0a6d1f6d367e, 0x0e49e4f96136e9e8, 0x0af8fd9a797fa8b6, 0x8785b08a7028341d
    .quad 0x118414da3eda6cfe, 0x8e286c1a7b24585c, 0x8adc09961a015d28, 0x8785b08a7028341d, 0x11605368fb69b3f6, 0x0e0e4f96136e9e8c, 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18
    .quad 0x11605368fb69b3f6, 0x0e0e4f96136e9e8c, 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a
    .quad 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a
    .quad 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a, 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a
    .quad 0x1104da3eda6cfd9e, 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a, 0x10e368fb69b3f678, 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a
    .quad 0x10e368fb69b3f678, 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x8674e050683a130c
    .quad 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x8674e050683a130c, 0x10bb47db4d9fb3ca, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x8674e050683a130c
    .quad 0x10a68fb69b3f6794, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x8674e050683a130c, 0x108a3eda6cfd9e50, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x8674e050683a130c
    .quad 0x108a3eda6cfd9e50, 0x8d2a7b24585ce04c, 0x89d61a015d28ad84, 0x8674e050683a130c, 0x10747db4d9fb3c9e, 0x0d32c26dd3d18fda, 0x89d61a015d28ad84, 0x8674e050683a130c
    .quad 0x1051f6d367ecf27c, 0x0d06136e9e8c7ecc, 0x09c3cbfd45aea4f6, 0x06858fd7cbe2f67a, 0x1051f6d367ecf27c, 0x0d06136e9e8c7ecc, 0x09c3cbfd45aea4f6, 0x06858fd7cbe2f67a
    .quad 0x101f6d367ecf27ca, 0x0cd09b74f463f66a, 0x895a015d28ad8454, 0x05ffaf97c5ecf41d, 0x101f6d367ecf27ca, 0x0cd09b74f463f66a, 0x895a015d28ad8454, 0x05ffaf97c5ecf41d
    .quad 0x101f6d367ecf27ca, 0x0cd09b74f463f66a, 0x895a015d28ad8454, 0x05ffaf97c5ecf41d, 0x101f6d367ecf27ca, 0x0cd09b74f463f66a, 0x895a015d28ad8454, 0x05ffaf97c5ecf41d
    .quad 0x100eda6cfd9e4f96, 0x0c836e9e8c7ecd3c, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x0ffdb4d9fb3c9f2c, 0x0c836e9e8c7ecd3c, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6
    .quad 0x0feb69b3f6793e58, 0x0c836e9e8c7ecd3c, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x0fd6d367ecf27cb0, 0x0c836e9e8c7ecd3c, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6
    .quad 0x0fbb4d9fb3c9f2c2, 0x0c5b74f463f669e6, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x0fbb4d9fb3c9f2c2, 0x0c5b74f463f669e6, 0x8895d28ad8453814, 0x851a0e84c2f8c608
    .quad 0x0fa69b3f6793e584, 0x0c5b74f463f669e6, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x0f8a6cfd9e4f9612, 0x0c46e9e8c7ecd3cc, 0x8895d28ad8453814, 0x851a0e84c2f8c608
    .quad 0x0f8a6cfd9e4f9612, 0x0c46e9e8c7ecd3cc, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x0f74d9fb3c9f2c26, 0x0c2ba7a31fb34f30, 0x8895d28ad8453814, 0x851a0e84c2f8c608
    .quad 0x0f5367ecf27cb09a, 0x0c174f463f669e60, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x0f5367ecf27cb09a, 0x0c174f463f669e60, 0x8895d28ad8453814, 0x851a0e84c2f8c608
    .quad 0x0f2b3f6793e584dc, 0x8bc61738132c3402, 0x88774a2b6114e050, 0x851a0e84c2f8c608, 0x0f2b3f6793e584dc, 0x8bc61738132c3402, 0x88774a2b6114e050, 0x851a0e84c2f8c608
    .quad 0x0f2b3f6793e584dc, 0x8bc61738132c3402, 0x88774a2b6114e050, 0x851a0e84c2f8c608, 0x0f167ecf27cb09b6, 0x0bd4f463f669e5fe, 0x08845aea4f758fd8, 0x851a0e84c2f8c608
    .quad 0x0ef9fb3c9f2c26dc, 0x0bb3d18fd9a797fa, 0x08616ba93dd63f5e, 0x0522f8bd9e839cfc, 0x0ef9fb3c9f2c26dc, 0x0bb3d18fd9a797fa, 0x08616ba93dd63f5e, 0x0522f8bd9e839cfc
    .quad 0x0ee3f6793e584dba, 0x0b8e8c7ecd3cbfd4, 0x0826ba93dd63f5f2, 0x04df17b3d0739f79, 0x0ebfb3c9f2c26dd4, 0x8b4738132c3402ba, 0x87e456c229c0a0d0, 0x848d0985f18c10eb
    .quad 0x0ebfb3c9f2c26dd4, 0x8b4738132c3402ba, 0x87e456c229c0a0d0, 0x848d0985f18c10eb, 0x0ebfb3c9f2c26dd4, 0x8b4738132c3402ba, 0x87e456c229c0a0d0, 0x848d0985f18c10eb
    .quad 0x0eaf6793e584dba8, 0x8b4738132c3402ba, 0x87e456c229c0a0d0, 0x848d0985f18c10eb, 0x0e9ecf27cb09b74e, 0x0b5463f669e5fea2, 0x080aea4f758fd7cc, 0x848d0985f18c10eb
    .quad 0x0e8d9e4f96136e9e, 0x0b318fd9a797fa8a, 0x07f5d49eeb1faf98, 0x848d0985f18c10eb, 0x0e7b3c9f2c26dd3c, 0x0b318fd9a797fa8a, 0x07f5d49eeb1faf98, 0x848d0985f18c10eb
    .quad 0x0e66793e584dba7a, 0x0af8fd9a797fa8b6, 0x8785b08a7028341c, 0x8440985f18c10eb6, 0x0e49e4f96136e9e8, 0x0af8fd9a797fa8b6, 0x8785b08a7028341c, 0x8440985f18c10eb6
    .quad 0x0e49e4f96136e9e8, 0x0af8fd9a797fa8b6, 0x8785b08a7028341c, 0x8440985f18c10eb6, 0x0e33c9f2c26dd3d2, 0x8adc09961a015d28, 0x8785b08a7028341c, 0x8440985f18c10eb6
    .quad 0x0e0e4f96136e9e8c, 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18, 0x83f30be31821d6b6, 0x0e0e4f96136e9e8c, 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18, 0x83f30be31821d6b6
    .quad 0x0e0e4f96136e9e8c, 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18, 0x83f30be31821d6b6, 0x0dfc9f2c26dd3d18, 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18, 0x83f30be31821d6b6
    .quad 0x0de93e584dba7a32, 0x8a432c3402ba515a, 0x87008a7028341d0a, 0x03ae839cfbc52949, 0x0dd27cb09b74f464, 0x8a432c3402ba515a, 0x87008a7028341d0a, 0x03ae839cfbc52949
    .quad 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a, 0x03ae839cfbc52949, 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a, 0x03ae839cfbc52949
    .quad 0x0da3e584dba7a320, 0x8a432c3402ba515a, 0x87008a7028341d0a, 0x03ae839cfbc52949, 0x0d7f2c26dd3d18fe, 0x8a1961a015d28ad8, 0x86b14e050683a130, 0x8367c63043ad6b69
    .quad 0x0d7f2c26dd3d18fe, 0x8a1961a015d28ad8, 0x86b14e050683a130, 0x8367c63043ad6b69, 0x0d7f2c26dd3d18fe, 0x8a1961a015d28ad8, 0x86b14e050683a130, 0x8367c63043ad6b69
    .quad 0x0d6e584dba7a31fa, 0x0a234f2ff516ba94, 0x86b14e050683a130, 0x8367c63043ad6b69, 0x0d5cb09b74f463f6, 0x09fa797fa8b5d49e, 0x06ad63f5f2f8bd9e, 0x0350739f78a5292f
    .quad 0x0d496136e9e8c7ec, 0x09fa797fa8b5d49e, 0x06ad63f5f2f8bd9e, 0x0350739f78a5292f, 0x0d32c26dd3d18fda, 0x89d61a015d28ad84, 0x8674e050683a130c, 0x02fce7de294a4baa
    .quad 0x0d06136e9e8c7ecc, 0x09c3cbfd45aea4f6, 0x06858fd7cbe2f67a, 0x02fce7de294a4baa, 0x0d06136e9e8c7ecc, 0x09c3cbfd45aea4f6, 0x06858fd7cbe2f67a, 0x02fce7de294a4baa
    .quad 0x0d06136e9e8c7ecc, 0x09c3cbfd45aea4f6, 0x06858fd7cbe2f67a, 0x02fce7de294a4baa, 0x0ce84dba7a31fb34, 0x099e5fea2d7527ba, 0x0648fd7cbe2f67a0, 0x02fce7de294a4baa
    .quad 0x0ce84dba7a31fb34, 0x099e5fea2d7527ba, 0x0648fd7cbe2f67a0, 0x02fce7de294a4baa, 0x0cd09b74f463f66a, 0x895a015d28ad8454, 0x05ffaf97c5ecf41c, 0x02acfbc529497536
    .quad 0x0c836e9e8c7ecd3c, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2809, 0x0c836e9e8c7ecd3c, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2809
    .quad 0x0c836e9e8c7ecd3c, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2809, 0x0c836e9e8c7ecd3c, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2809
    .quad 0x0c836e9e8c7ecd3c, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2809, 0x0c5b74f463f669e6, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x81bd6b5b45650128
    .quad 0x0c5b74f463f669e6, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x81bd6b5b45650128, 0x0c5b74f463f669e6, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x81bd6b5b45650128
    .quad 0x0c46e9e8c7ecd3cc, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x81bd6b5b45650128, 0x0c2ba7a31fb34f30, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x81bd6b5b45650128
    .quad 0x0c2ba7a31fb34f30, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x81bd6b5b45650128, 0x0c174f463f669e60, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x81bd6b5b45650128
    .quad 0x0bfd3d18fd9a7980, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x81bd6b5b45650128, 0x0bfd3d18fd9a7980, 0x8895d28ad8453814, 0x851a0e84c2f8c608, 0x81bd6b5b45650128
    .quad 0x0bea7a31fb34f2fe, 0x08a516ba93dd63f6, 0x851a0e84c2f8c608, 0x81bd6b5b45650128, 0x0bd4f463f669e5fe, 0x08845aea4f758fd8, 0x851a0e84c2f8c608, 0x81bd6b5b45650128
    .quad 0x0bb3d18fd9a797fa, 0x08616ba93dd63f5e, 0x0522f8bd9e839cfc, 0x81bd6b5b45650128, 0x0bb3d18fd9a797fa, 0x08616ba93dd63f5e, 0x0522f8bd9e839cfc, 0x81bd6b5b45650128
    .quad 0x0b8e8c7ecd3cbfd4, 0x0826ba93dd63f5f2, 0x04df17b3d0739f78, 0x0184a525d4d7f6bf, 0x0b8e8c7ecd3cbfd4, 0x0826ba93dd63f5f2, 0x04df17b3d0739f78, 0x0184a525d4d7f6bf
    .quad 0x0b8e8c7ecd3cbfd4, 0x0826ba93dd63f5f2, 0x04df17b3d0739f78, 0x0184a525d4d7f6bf, 0x0b7d18fd9a797fa8, 0x0826ba93dd63f5f2, 0x04df17b3d0739f78, 0x0184a525d4d7f6bf
    .quad 0x0b6a31fb34f2ff50, 0x0826ba93dd63f5f2, 0x04df17b3d0739f78, 0x0184a525d4d7f6bf, 0x0b5463f669e5fea2, 0x080aea4f758fd7cc, 0x848d0985f18c10ea, 0x8145ada2b280940a
    .quad 0x0b318fd9a797fa8a, 0x07f5d49eeb1faf98, 0x848d0985f18c10ea, 0x8145ada2b280940a, 0x0b318fd9a797fa8a, 0x07f5d49eeb1faf98, 0x848d0985f18c10ea, 0x8145ada2b280940a
    .quad 0x0af8fd9a797fa8b6, 0x8785b08a7028341c, 0x8440985f18c10eb6, 0x00e497535fdafd89, 0x0af8fd9a797fa8b6, 0x8785b08a7028341c, 0x8440985f18c10eb6, 0x00e497535fdafd89
    .quad 0x0af8fd9a797fa8b6, 0x8785b08a7028341c, 0x8440985f18c10eb6, 0x00e497535fdafd89, 0x0af8fd9a797fa8b6, 0x8785b08a7028341c, 0x8440985f18c10eb6, 0x00e497535fdafd89
    .quad 0x0ae1fb34f2ff516c, 0x8785b08a7028341c, 0x8440985f18c10eb6, 0x00e497535fdafd89, 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18, 0x83f30be31821d6b6, 0x0092ea6bfb5fb120
    .quad 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18, 0x83f30be31821d6b6, 0x0092ea6bfb5fb120, 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18, 0x83f30be31821d6b6, 0x0092ea6bfb5fb120
    .quad 0x0aafb34f2ff516ba, 0x07527bac7ebe5f18, 0x83f30be31821d6b6, 0x0092ea6bfb5fb120, 0x0a9f669e5fea2d74, 0x07527bac7ebe5f18, 0x83f30be31821d6b6, 0x0092ea6bfb5fb120
    .quad 0x0a8ecd3cbfd45aea, 0x0723dd63f5f2f8be, 0x83c85f18c10eb5ae, 0x0067535fdafd88fc, 0x0a7d9a797fa8b5d4, 0x0723dd63f5f2f8be, 0x83c85f18c10eb5ae, 0x0067535fdafd88fc
    .quad 0x0a6b34f2ff516ba8, 0x0723dd63f5f2f8be, 0x83c85f18c10eb5ae, 0x0067535fdafd88fc, 0x0a5669e5fea2d752, 0x06feeb1faf97c5ec, 0x03ae839cfbc52948, 0x0067535fdafd88fc
    .quad 0x0a39a797fa8b5d4a, 0x86b14e050683a130, 0x8367c63043ad6b68, 0x80159404a04ee073, 0x0a39a797fa8b5d4a, 0x86b14e050683a130, 0x8367c63043ad6b68, 0x80159404a04ee073
    .quad 0x0a234f2ff516ba94, 0x86b14e050683a130, 0x8367c63043ad6b68, 0x80159404a04ee073, 0x09fa797fa8b5d49e, 0x06ad63f5f2f8bd9e, 0x0350739f78a5292e, 0x000a6bfb5fb11f8d
    .quad 0x09fa797fa8b5d49e, 0x06ad63f5f2f8bd9e, 0x0350739f78a5292e, 0x000a6bfb5fb11f8d, 0x09fa797fa8b5d49e, 0x06ad63f5f2f8bd9e, 0x0350739f78a5292e, 0x000a6bfb5fb11f8d
    .quad 0x09e4f2ff516ba93e, 0x8674e050683a130c, 0x02fce7de294a4baa, 0x80001404a04ee073, 0x09c3cbfd45aea4f6, 0x06858fd7cbe2f67a, 0x02fce7de294a4baa, 0x80001404a04ee073
    .quad 0x09c3cbfd45aea4f6, 0x06858fd7cbe2f67a, 0x02fce7de294a4baa, 0x80001404a04ee073, 0x099e5fea2d7527ba, 0x0648fd7cbe2f67a0, 0x02fce7de294a4baa, 0x80001404a04ee073
    .quad 0x099e5fea2d7527ba, 0x0648fd7cbe2f67a0, 0x02fce7de294a4baa, 0x80001404a04ee073, 0x099e5fea2d7527ba, 0x0648fd7cbe2f67a0, 0x02fce7de294a4baa, 0x80001404a04ee073
    .quad 0x098cbfd45aea4f76, 0x862c0a0d0742617c, 0x82c8c10eb5ada2b2, 0x80000404a04ee073, 0x09797fa8b5d49eea, 0x0631faf97c5ecf42, 0x82c8c10eb5ada2b2, 0x80000404a04ee073
    .quad 0x0962ff516ba93dd6, 0x05ffaf97c5ecf41c, 0x02acfbc529497536, 0x80000004a04ee073, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2808, 0x80000000a04ee073
    .quad 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2808, 0x80000000a04ee073, 0x0937fa8b5d49eeb2, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2808, 0x80000000a04ee073
    .quad 0x091fea2d7527bac8, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2808, 0x80000000a04ee073, 0x091fea2d7527bac8, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2808, 0x80000000a04ee073
    .quad 0x090fd45aea4f7590, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2808, 0x80000000a04ee073, 0x08ffa8b5d49eeb20, 0x85941a0e84c2f8c6, 0x8200eb5ada2b2808, 0x80000000a04ee073
    .quad 0x08ef516ba93dd63e, 0x05a5f2f8bd9e839c, 0x025f78a5292ea6c0, 0x80000004a04ee073, 0x08dea2d7527bac7e, 0x0587cbe2f67a0e74, 0x8200eb5ada2b2808, 0x80000000a04ee073
    .quad 0x08cd45aea4f758fc, 0x0587cbe2f67a0e74, 0x8200eb5ada2b2808, 0x80000000a04ee073, 0x08ba8b5d49eeb1fa, 0x056f2f8bd9e839d0, 0x8200eb5ada2b2808, 0x80000000a04ee073
    .quad 0x08a516ba93dd63f6, 0x851a0e84c2f8c608, 0x81bd6b5b45650128, 0x80000000004ee073, 0x08845aea4f758fd8, 0x851a0e84c2f8c608, 0x81bd6b5b45650128, 0x80000000004ee073
    .quad 0x08845aea4f758fd8, 0x851a0e84c2f8c608, 0x81bd6b5b45650128, 0x80000000004ee073, 0x08616ba93dd63f5e, 0x0522f8bd9e839cfc, 0x81bd6b5b45650128, 0x80000000004ee073
    .quad 0x08616ba93dd63f5e, 0x0522f8bd9e839cfc, 0x81bd6b5b45650128, 0x80000000004ee073, 0x0826ba93dd63f5f2, 0x04df17b3d0739f78, 0x0184a525d4d7f6be, 0x0000000000b11f8d
    .quad 0x0826ba93dd63f5f2, 0x04df17b3d0739f78, 0x0184a525d4d7f6be, 0x0000000000b11f8d, 0x0826ba93dd63f5f2, 0x04df17b3d0739f78, 0x0184a525d4d7f6be, 0x0000000000b11f8d
    .quad 0x0826ba93dd63f5f2, 0x04df17b3d0739f78, 0x0184a525d4d7f6be, 0x0000000000b11f8d, 0x080aea4f758fd7cc, 0x848d0985f18c10ea, 0x8145ada2b280940a, 0x0000000000011f8d
    .quad 0x080aea4f758fd7cc, 0x848d0985f18c10ea, 0x8145ada2b280940a, 0x0000000000011f8d, 0x07f5d49eeb1faf98, 0x848d0985f18c10ea, 0x8145ada2b280940a, 0x0000000000011f8d
    .quad 0x07d7527bac7ebe5e, 0x04917b3d0739f78a, 0x0134a4ba9afed7ec, 0x0000000000011f8d, 0x07d7527bac7ebe5e, 0x04917b3d0739f78a, 0x0134a4ba9afed7ec, 0x0000000000011f8d
    .quad 0x07bd49eeb1faf97c, 0x0457b3d0739f78a4, 0x011292ea6bfb5fb0, 0x0000000000011f8d, 0x07bd49eeb1faf97c, 0x0457b3d0739f78a4, 0x011292ea6bfb5fb0, 0x0000000000011f8d
    .quad 0x07aa93dd63f5f2f8, 0x0457b3d0739f78a4, 0x011292ea6bfb5fb0, 0x0000000000011f8d, 0x079527bac7ebe5f0, 0x0457b3d0739f78a4, 0x011292ea6bfb5fb0, 0x0000000000011f8d
    .quad 0x07749eeb1faf97c6, 0x83f30be31821d6b6, 0x0092ea6bfb5fb120, 0x8000000000000073, 0x07749eeb1faf97c6, 0x83f30be31821d6b6, 0x0092ea6bfb5fb120, 0x8000000000000073
    .quad 0x07527bac7ebe5f18, 0x83f30be31821d6b6, 0x0092ea6bfb5fb120, 0x8000000000000073, 0x07527bac7ebe5f18, 0x83f30be31821d6b6, 0x0092ea6bfb5fb120, 0x8000000000000073
    .quad 0x0723dd63f5f2f8be, 0x83c85f18c10eb5ae, 0x0067535fdafd88fc, 0x000000000000000d, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000
    .text
