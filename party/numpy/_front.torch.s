// Small loops of party.torch, by hand, for ARM64 with NEON. The C calling convention; x18 not touched.

    .section __TEXT,__text,regular,pure_instructions

// pk_over_f4(x, n, &limit): the first place from which on a number is above the limit or not a
// number, rounded down to 16 places; n when there is none before the last n % 16.
    .globl _pk_over_f4
    .p2align 4
_pk_over_f4:
    ld1r {v7.4s}, [x2]
    mov x3, #0
    subs x1, x1, #16
    b.lo 2f
1:  ldp q0, q1, [x0], #32
    ldp q2, q3, [x0], #32
    fcmge v0.4s, v7.4s, v0.4s
    fcmge v1.4s, v7.4s, v1.4s
    fcmge v2.4s, v7.4s, v2.4s
    fcmge v3.4s, v7.4s, v3.4s
    and v0.16b, v0.16b, v1.16b
    and v2.16b, v2.16b, v3.16b
    and v0.16b, v0.16b, v2.16b
    uminv s0, v0.4s
    fmov w4, s0
    cbz w4, 3f
    add x3, x3, #16
    subs x1, x1, #16
    b.hs 1b
2:
3:  mov x0, x3
    ret

// pk_over_f8(x, n, &limit): the same for float64, rounded down to 8 places.
    .globl _pk_over_f8
    .p2align 4
_pk_over_f8:
    ld1r {v7.2d}, [x2]
    mov x3, #0
    subs x1, x1, #8
    b.lo 2f
1:  ldp q0, q1, [x0], #32
    ldp q2, q3, [x0], #32
    fcmge v0.2d, v7.2d, v0.2d
    fcmge v1.2d, v7.2d, v1.2d
    fcmge v2.2d, v7.2d, v2.2d
    fcmge v3.2d, v7.2d, v3.2d
    and v0.16b, v0.16b, v1.16b
    and v2.16b, v2.16b, v3.16b
    and v0.16b, v0.16b, v2.16b
    uminv s0, v0.4s
    fmov w4, s0
    cbz w4, 3f
    add x3, x3, #8
    subs x1, x1, #8
    b.hs 1b
2:
3:  mov x0, x3
    ret

// pk_dot_f4(to, n, x, x's step, y, y's step): Accelerate's dot product; steps in numbers.
    .globl _pk_dot_f4
    .p2align 4
_pk_dot_f4:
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
    str s0, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

    .globl _pk_dot_f8
    .p2align 4
_pk_dot_f8:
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
    str d0, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

// pk_norm_f4(to, x, n): the root of the sum of the squares, as PyTorch has it: eight running sums, put
// together one after the other, then what is left over: four at a time with each square rounded before it is
// added, and the last ones fused.
    .globl _pk_norm_f4
    .p2align 4
_pk_norm_f4:
    movi v0.4s, #0
    movi v1.4s, #0
    subs x2, x2, #8
    b.lo 2f
1:  ldp q2, q3, [x1], #32
    fmul v2.4s, v2.4s, v2.4s
    fmul v3.4s, v3.4s, v3.4s
    fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    subs x2, x2, #8
    b.hs 1b
2:  mov s4, v0.s[1]
    mov s5, v0.s[2]
    mov s6, v0.s[3]
    fadd s0, s0, s4
    fadd s0, s0, s5
    fadd s0, s0, s6
    mov s4, v1.s[1]
    mov s5, v1.s[2]
    mov s6, v1.s[3]
    fadd s0, s0, s1
    fadd s0, s0, s4
    fadd s0, s0, s5
    fadd s0, s0, s6
    adds x2, x2, #8
    b.eq 4f
    tbz x2, #2, 3f
    ldr q2, [x1], #16
    fmul v2.4s, v2.4s, v2.4s
    fadd s0, s0, s2
    mov s4, v2.s[1]
    mov s5, v2.s[2]
    mov s6, v2.s[3]
    fadd s0, s0, s4
    fadd s0, s0, s5
    fadd s0, s0, s6
    subs x2, x2, #4
    b.eq 4f
3:  ldr s2, [x1], #4
    fmadd s0, s2, s2, s0
    subs x2, x2, #1
    b.ne 3b
4:  fsqrt s0, s0
    str s0, [x0]
    ret

// pk_norm_f8(to, x, n): the same for float64, with four running sums, and what is left over fused.
    .globl _pk_norm_f8
    .p2align 4
_pk_norm_f8:
    movi v0.2d, #0
    movi v1.2d, #0
    subs x2, x2, #4
    b.lo 2f
1:  ldp q2, q3, [x1], #32
    fmul v2.2d, v2.2d, v2.2d
    fmul v3.2d, v3.2d, v3.2d
    fadd v0.2d, v0.2d, v2.2d
    fadd v1.2d, v1.2d, v3.2d
    subs x2, x2, #4
    b.hs 1b
2:  mov d4, v0.d[1]
    mov d5, v1.d[1]
    fadd d0, d0, d4
    fadd d0, d0, d1
    fadd d0, d0, d5
    adds x2, x2, #4
    b.eq 4f
3:  ldr d2, [x1], #8
    fmadd d0, d2, d2, d0
    subs x2, x2, #1
    b.ne 3b
4:  fsqrt d0, d0
    str d0, [x0]
    ret
