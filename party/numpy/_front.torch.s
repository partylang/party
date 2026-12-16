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
