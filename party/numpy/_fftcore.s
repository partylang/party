// The loops of numpy.fft in party.numpy, by hand, for ARM64 with NEON. The C calling
// convention: arguments in x0.. and d0.., the registers a caller expects back (x19-x28,
// d8-d15) kept, x18 never touched.

    .section __TEXT,__text,regular,pure_instructions

// ---- single numbers: what Party's own arithmetic does not do as C does ----

// pk_f_less(a, b, c): a * b - c, rounded once
    .globl _pk_f_less
    .p2align 4
_pk_f_less:
    fnmsub d0, d0, d1, d2
    ret

// pk_f_over(a, b): a / b, also when b is 0
    .globl _pk_f_over
    .p2align 4
_pk_f_over:
    fdiv d0, d0, d1
    ret

// ---- numpy.linalg: products ----

// Accelerate's single precision routines take their 1 and 0 as floats and give a float back,
// which Party does not pass. All their other arguments go through as they came.
    .p2align 4
    .globl _pk_f_sgemm
_pk_f_sgemm:
    fmov s0, #1.0
    movi d1, #0
    b _cblas_sgemm$NEWLAPACK$ILP64
    .globl _pk_f_sgemv
_pk_f_sgemv:
    fmov s0, #1.0
    movi d1, #0
    b _cblas_sgemv$NEWLAPACK$ILP64
    .globl _pk_f_ssyrk
_pk_f_ssyrk:
    fmov s0, #1.0
    movi d1, #0
    b _cblas_ssyrk$NEWLAPACK$ILP64
    .globl _pk_f_sdot
_pk_f_sdot:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    bl _cblas_sdot$NEWLAPACK$ILP64
    fcvt d0, s0
    ldp x29, x30, [sp], #16
    ret

// pk_f_saxpy(n, where a is, x, step, z, step)
    .globl _pk_f_saxpy
    .p2align 4
_pk_f_saxpy:
    ldr s0, [x1]
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5
    b _cblas_saxpy$NEWLAPACK$ILP64

// pk_f_row_<kind>(x, its step, y, its step, n, z): *z = the sum of x[i] * y[i], one after the
// other and fused, as NumPy adds where it does not call BLAS. Steps in bytes.
.macro ROW kind, r
    .globl _pk_f_row_\kind
    .p2align 4
_pk_f_row_\kind:
    movi d0, #0
    cbz x4, 2f
1:  ldr \r\()1, [x0]
    ldr \r\()2, [x2]
    add x0, x0, x1
    add x2, x2, x3
    fmadd \r\()0, \r\()1, \r\()2, \r\()0
    subs x4, x4, #1
    b.ne 1b
2:  str \r\()0, [x5]
    ret
.endm

    ROW float32, s
    ROW float64, d

// the same for complex numbers; x6: x is conjugated
.macro COMPLEX_ROW kind, r, wide
    .globl _pk_f_row_\kind
    .p2align 4
_pk_f_row_\kind:
    movi d0, #0
    movi d1, #0
    cbz x4, 2f
1:  ldp \r\()2, \r\()3, [x0]
    ldp \r\()4, \r\()5, [x2]
    add x0, x0, x1
    add x2, x2, x3
    fmul \r\()6, \r\()3, \r\()5
    fmul \r\()7, \r\()3, \r\()4
    cbnz x6, 3f
    fnmsub \r\()6, \r\()2, \r\()4, \r\()6
    fmadd \r\()7, \r\()2, \r\()5, \r\()7
    b 4f
3:  fmadd \r\()6, \r\()2, \r\()4, \r\()6
    fnmsub \r\()7, \r\()2, \r\()5, \r\()7
4:
.if \wide                       // a conjugated dot product of complex64 adds in float64
    fcvt d6, s6
    fcvt d7, s7
    fadd d0, d0, d6
    fadd d1, d1, d7
.else
    fadd \r\()0, \r\()0, \r\()6
    fadd \r\()1, \r\()1, \r\()7
.endif
    subs x4, x4, #1
    b.ne 1b
2:
.if \wide
    fcvt s0, d0
    fcvt s1, d1
.endif
    stp \r\()0, \r\()1, [x5]
    ret
.endm

    COMPLEX_ROW complex64, s, 0
    COMPLEX_ROW complex64_wide, s, 1
    COMPLEX_ROW complex128, d, 0

// pk_f_round(z, x in d0): *z = x as a float32
    .globl _pk_f_round
    .p2align 4
_pk_f_round:
    fcvt s0, d0
    str s0, [x0]
    ret

// pk_f_single(x): the float32 at x
    .globl _pk_f_single
    .p2align 4
_pk_f_single:
    ldr s0, [x0]
    fcvt d0, s0
    ret

// ---- numpy.linalg: matrices to LAPACK's memory and back ----

// pk_f_gather(to, from, lines, n, step from line to line, step along a line, size of a number):
// `to` gets the lines one after the other. A line of `to` is most often a column of `from`, so
// four are read at once where the numbers of neighbouring lines are next to each other.
    .globl _pk_f_gather
    .p2align 4
_pk_f_gather:
    cbz x2, 9f
    cbz x3, 9f
    cmp x6, #16
    b.eq 5f
    cmp x4, #8
    b.ne 3f
    lsl x13, x3, #3                 // the bytes of a line
1:  cmp x2, #4
    b.lt 3f
    mov x7, x1
    mov x8, x3
    add x9, x0, x13
    add x10, x9, x13
    add x11, x10, x13
2:  ldp q0, q1, [x7]
    add x7, x7, x5
    str d0, [x0], #8
    st1 {v0.d}[1], [x9], #8
    str d1, [x10], #8
    st1 {v1.d}[1], [x11], #8
    subs x8, x8, #1
    b.ne 2b
    mov x0, x11
    add x1, x1, #32
    subs x2, x2, #4
    b.ne 1b
    ret
3:  mov x7, x1
    mov x8, x3
4:  ldr d0, [x7]
    add x7, x7, x5
    str d0, [x0], #8
    subs x8, x8, #1
    b.ne 4b
    add x1, x1, x4
    subs x2, x2, #1
    b.ne 3b
    ret
5:  mov x7, x1
    mov x8, x3
6:  ldr q0, [x7]
    add x7, x7, x5
    str q0, [x0], #16
    subs x8, x8, #1
    b.ne 6b
    add x1, x1, x4
    subs x2, x2, #1
    b.ne 5b
9:  ret

// pk_f_scatter: the same the other way, from lines one after the other at x0 to wherever x1 says
    .globl _pk_f_scatter
    .p2align 4
_pk_f_scatter:
    cbz x2, 9f
    cbz x3, 9f
    cmp x6, #16
    b.eq 5f
    cmp x4, #8
    b.ne 3f
    lsl x13, x3, #3
1:  cmp x2, #4
    b.lt 3f
    mov x7, x1
    mov x8, x3
    add x9, x0, x13
    add x10, x9, x13
    add x11, x10, x13
2:  ldr d0, [x0], #8
    ld1 {v0.d}[1], [x9], #8
    ldr d1, [x10], #8
    ld1 {v1.d}[1], [x11], #8
    stp q0, q1, [x7]
    add x7, x7, x5
    subs x8, x8, #1
    b.ne 2b
    mov x0, x11
    add x1, x1, #32
    subs x2, x2, #4
    b.ne 1b
    ret
3:  mov x7, x1
    mov x8, x3
4:  ldr d0, [x0], #8
    str d0, [x7]
    add x7, x7, x5
    subs x8, x8, #1
    b.ne 4b
    add x1, x1, x4
    subs x2, x2, #1
    b.ne 3b
    ret
5:  mov x7, x1
    mov x8, x3
6:  ldr q0, [x0], #16
    str q0, [x7]
    add x7, x7, x5
    subs x8, x8, #1
    b.ne 6b
    add x1, x1, x4
    subs x2, x2, #1
    b.ne 5b
9:  ret

// pk_f_unfit(x, n): is one of these n doubles an inf or a nan?
    .globl _pk_f_unfit
    .p2align 4
_pk_f_unfit:
    movi d1, #0
1:  cbz x1, 2f
    ldr d0, [x0], #8
    fsub d0, d0, d0                 // 0 for a number, nan for the others
    fadd d1, d1, d0
    sub x1, x1, #1
    b 1b
2:  fcmp d1, d1
    cset x0, vs
    ret

// ==== numpy.fft ====
//
// A transform of n numbers is one pass for each factor of n. A pass of radix r takes l1 * ido
// small transforms of r numbers: number i of block k of input j is at in[i + ido * (j + r * k)],
// output j goes to out[i + ido * (k + l1 * j)], times a twiddle factor when i is not 0 and j is
// not 0. The factors, their order and every operation are pocketfft's, as NumPy's build of it
// rounds them: a * b + c * d is the second product rounded and the first one fused to it. NumPy
// does one transform at a time; here two columns (i and i + 1, or k and k + 1 where ido is 1) go
// side by side, their real parts in one register and their imaginary parts in another.
//
// The same macros make the passes for complex128 and for complex64. What differs:
//     t  the two numbers of a register (2d, 2s)      e  one of them (d, s)
//     q  a register that holds both (q, d)           c  the bytes of a complex number (16, 8)
// fwd is 1 for the forward transform and 0 for the backward one. how says which columns:
//     pair   i and i + 1, each output times its twiddle factor
//     first  i = 0 and 1: the same, but the output of i = 0 stays as it is
//     one    i = 0 alone
//     last   ido is 1: k and k + 1            last1  ido is 1: k alone
//
// Registers of a pass: x0 ido, x1 blocks to go, x2 in, x3 out, x4 twiddles, x10 those of this i,
// x5 the bytes from one input to the next and x11 x12 x13 x19 3, 5, 7 and 9 times that, x6 and
// x14 x15 x16 x17 the same for the outputs, x7 from the end of one block to the next, x8 columns
// to go, x9 an address. v28 to v31 belong to the macros that load and store.

.macro STEP_TO to, base, s1, s3, s5, s7, s9, j          // to = base + j * s1
.if \j == 0
    mov \to, \base
.elseif \j == 1
    add \to, \base, \s1
.elseif \j == 2
    add \to, \base, \s1, lsl #1
.elseif \j == 3
    add \to, \base, \s3
.elseif \j == 4
    add \to, \base, \s1, lsl #2
.elseif \j == 5
    add \to, \base, \s5
.elseif \j == 6
    add \to, \base, \s3, lsl #1
.elseif \j == 7
    add \to, \base, \s7
.elseif \j == 8
    add \to, \base, \s1, lsl #3
.elseif \j == 9
    add \to, \base, \s9
.else
    add \to, \base, \s5, lsl #1
.endif
.endm

// input j of these columns, of a pass of radix r
.macro IN t, e, q, c, how, r, j, re, im
.ifc \how, last
    ldr \q\()30, [x2, #\j * \c]
    ldr \q\()31, [x2, #(\r + \j) * \c]
    uzp1 v\re\().\t, v30.\t, v31.\t
    uzp2 v\im\().\t, v30.\t, v31.\t
.else
.ifc \how, last1
    ldp \e\re, \e\im, [x2, #\j * \c]
.else
    STEP_TO x9, x2, x5, x11, x12, x13, x19, \j
.ifc \how, one
    ldp \e\re, \e\im, [x9]
.else
    ldp \q\()30, \q\()31, [x9]
    uzp1 v\re\().\t, v30.\t, v31.\t
    uzp2 v\im\().\t, v30.\t, v31.\t
.endif
.endif
.endif
.endm

// output j: times its twiddle factors for how = pair and first
.macro OUT t, e, q, c, how, fwd, j, re, im
    STEP_TO x9, x3, x6, x14, x15, x16, x17, \j
.ifc \how, one
    stp \e\re, \e\im, [x9]
.else
.ifc \how, last1
    stp \e\re, \e\im, [x9]
.else
.ifc \how, last
    zip1 v30.\t, v\re\().\t, v\im\().\t
    zip2 v31.\t, v\re\().\t, v\im\().\t
    stp \q\()30, \q\()31, [x9]
.else
.if \j == 0
    zip1 v30.\t, v\re\().\t, v\im\().\t
    zip2 v31.\t, v\re\().\t, v\im\().\t
.else
    ldp \q\()28, \q\()29, [x10, #(\j - 1) * 2 * \c]
.if \fwd
    fmul v30.\t, v\im\().\t, v29.\t         // re * wr + im * wi
    fmul v31.\t, v\re\().\t, v29.\t         // im * wr - re * wi
    fmla v30.\t, v\re\().\t, v28.\t
    fneg v31.\t, v31.\t
    fmla v31.\t, v\im\().\t, v28.\t
.else
    fmul v30.\t, v\im\().\t, v29.\t         // re * wr - im * wi
    fmul v31.\t, v\im\().\t, v28.\t         // re * wi + im * wr
    fneg v30.\t, v30.\t
    fmla v31.\t, v\re\().\t, v29.\t
    fmla v30.\t, v\re\().\t, v28.\t
.endif
.ifc \how, first
    mov v30.\e[0], v\re\().\e[0]
    mov v31.\e[0], v\im\().\e[0]
.endif
    zip1 v28.\t, v30.\t, v31.\t
    zip2 v31.\t, v30.\t, v31.\t
    mov v30.16b, v28.16b
.endif
    stp \q\()30, \q\()31, [x9]
.endif
.endif
.endif
.endm

// p = a + b and m = a - b, complex numbers; m may be a or b
.macro SUM_DIFF t, pr, pi, mr, mi, ar, ai, br, bi
    fadd v\pr\().\t, v\ar\().\t, v\br\().\t
    fadd v\pi\().\t, v\ai\().\t, v\bi\().\t
    fsub v\mr\().\t, v\ar\().\t, v\br\().\t
    fsub v\mi\().\t, v\ai\().\t, v\bi\().\t
.endm

// the same with b turned by a quarter: times -i forward, times i backward
.macro SUM_DIFF_TURNED t, fwd, pr, pi, mr, mi, ar, ai, br, bi
.if \fwd
    fadd v\pr\().\t, v\ar\().\t, v\bi\().\t
    fsub v\pi\().\t, v\ai\().\t, v\br\().\t
    fsub v\mr\().\t, v\ar\().\t, v\bi\().\t
    fadd v\mi\().\t, v\ai\().\t, v\br\().\t
.else
    fsub v\pr\().\t, v\ar\().\t, v\bi\().\t
    fadd v\pi\().\t, v\ai\().\t, v\br\().\t
    fadd v\mr\().\t, v\ar\().\t, v\bi\().\t
    fsub v\mi\().\t, v\ai\().\t, v\br\().\t
.endif
.endm

// ---- the small transforms ----

.macro RADIX2 t, e, q, c, how, fwd
    IN \t, \e, \q, \c, \how, 2, 0, 0, 1
    IN \t, \e, \q, \c, \how, 2, 1, 2, 3
    SUM_DIFF \t, 4, 5, 6, 7, 0, 1, 2, 3
    OUT \t, \e, \q, \c, \how, \fwd, 0, 4, 5
    OUT \t, \e, \q, \c, \how, \fwd, 1, 6, 7
.endm

.macro RADIX3 t, e, q, c, how, fwd                      // v27: -0.5, sin(120 degrees)
    IN \t, \e, \q, \c, \how, 3, 0, 0, 1
    IN \t, \e, \q, \c, \how, 3, 1, 2, 3
    IN \t, \e, \q, \c, \how, 3, 2, 4, 5
    SUM_DIFF \t, 6, 7, 2, 3, 2, 3, 4, 5
    fadd v4.\t, v0.\t, v6.\t
    fadd v5.\t, v1.\t, v7.\t
    OUT \t, \e, \q, \c, \how, \fwd, 0, 4, 5
    fmul v6.\t, v6.\t, v27.\e[0]
    fmul v7.\t, v7.\t, v27.\e[0]
    fmul v2.\t, v2.\t, v27.\e[1]
    fmul v3.\t, v3.\t, v27.\e[1]
    fadd v0.\t, v0.\t, v6.\t
    fadd v1.\t, v1.\t, v7.\t
    SUM_DIFF_TURNED \t, \fwd, 4, 5, 6, 7, 0, 1, 2, 3
    OUT \t, \e, \q, \c, \how, \fwd, 1, 4, 5
    OUT \t, \e, \q, \c, \how, \fwd, 2, 6, 7
.endm

.macro RADIX4 t, e, q, c, how, fwd
    IN \t, \e, \q, \c, \how, 4, 0, 0, 1
    IN \t, \e, \q, \c, \how, 4, 1, 2, 3
    IN \t, \e, \q, \c, \how, 4, 2, 4, 5
    IN \t, \e, \q, \c, \how, 4, 3, 6, 7
    SUM_DIFF \t, 16, 17, 18, 19, 0, 1, 4, 5
    SUM_DIFF \t, 20, 21, 22, 23, 2, 3, 6, 7
    SUM_DIFF \t, 0, 1, 2, 3, 16, 17, 20, 21
    SUM_DIFF_TURNED \t, \fwd, 4, 5, 6, 7, 18, 19, 22, 23
    OUT \t, \e, \q, \c, \how, \fwd, 0, 0, 1
    OUT \t, \e, \q, \c, \how, \fwd, 1, 4, 5
    OUT \t, \e, \q, \c, \how, \fwd, 2, 2, 3
    OUT \t, \e, \q, \c, \how, \fwd, 3, 6, 7
.endm

.macro RADIX5 t, e, q, c, how, fwd                      // v26: cosines of 72 and 144 degrees, v27: sines
    IN \t, \e, \q, \c, \how, 5, 0, 0, 1
    IN \t, \e, \q, \c, \how, 5, 1, 2, 3
    IN \t, \e, \q, \c, \how, 5, 4, 8, 9
    IN \t, \e, \q, \c, \how, 5, 2, 4, 5
    IN \t, \e, \q, \c, \how, 5, 3, 6, 7
    SUM_DIFF \t, 10, 11, 2, 3, 2, 3, 8, 9               // t1, t4
    SUM_DIFF \t, 12, 13, 4, 5, 4, 5, 6, 7               // t2, t3
    fadd v6.\t, v0.\t, v10.\t
    fadd v7.\t, v1.\t, v11.\t
    fadd v6.\t, v6.\t, v12.\t
    fadd v7.\t, v7.\t, v13.\t
    OUT \t, \e, \q, \c, \how, \fwd, 0, 6, 7
    mov v14.16b, v0.16b
    mov v15.16b, v1.16b
    fmla v0.\t, v10.\t, v26.\e[0]
    fmla v1.\t, v11.\t, v26.\e[0]
    fmla v14.\t, v10.\t, v26.\e[1]
    fmla v15.\t, v11.\t, v26.\e[1]
    fmla v0.\t, v12.\t, v26.\e[1]
    fmla v1.\t, v13.\t, v26.\e[1]
    fmla v14.\t, v12.\t, v26.\e[0]
    fmla v15.\t, v13.\t, v26.\e[0]
    fmul v6.\t, v4.\t, v27.\e[1]
    fmul v7.\t, v5.\t, v27.\e[1]
    fmul v8.\t, v4.\t, v27.\e[0]
    fmul v9.\t, v5.\t, v27.\e[0]
    fneg v8.\t, v8.\t
    fneg v9.\t, v9.\t
    fmla v6.\t, v2.\t, v27.\e[0]
    fmla v7.\t, v3.\t, v27.\e[0]
    fmla v8.\t, v2.\t, v27.\e[1]
    fmla v9.\t, v3.\t, v27.\e[1]
    SUM_DIFF_TURNED \t, \fwd, 2, 3, 4, 5, 0, 1, 6, 7
    SUM_DIFF_TURNED \t, \fwd, 10, 11, 12, 13, 14, 15, 8, 9
    OUT \t, \e, \q, \c, \how, \fwd, 1, 2, 3
    OUT \t, \e, \q, \c, \how, \fwd, 2, 10, 11
    OUT \t, \e, \q, \c, \how, \fwd, 3, 12, 13
    OUT \t, \e, \q, \c, \how, \fwd, 4, 4, 5
.endm

// outputs u and 7 - u. v24 to v26: the cosines and then the sines of 1, 2 and 3 sevenths. x1 to x3 and y1 to y3 say
// which; less2 and less3: that product is subtracted
.macro ROW7 t, e, q, c, how, fwd, u, v, x1, x2, x3, y1, y2, less2, y3, less3
    mov v14.16b, v0.16b
    mov v15.16b, v1.16b
    fmul v16.\t, v10.\t, v\y2
    fmul v17.\t, v11.\t, v\y2
    fmla v14.\t, v2.\t, v\x1
    fmla v15.\t, v3.\t, v\x1
.if \less2
    fneg v16.\t, v16.\t
    fneg v17.\t, v17.\t
.endif
    fmla v16.\t, v8.\t, v\y1
    fmla v17.\t, v9.\t, v\y1
    fmla v14.\t, v4.\t, v\x2
    fmla v15.\t, v5.\t, v\x2
.if \less3
    fmls v16.\t, v12.\t, v\y3
    fmls v17.\t, v13.\t, v\y3
.else
    fmla v16.\t, v12.\t, v\y3
    fmla v17.\t, v13.\t, v\y3
.endif
    fmla v14.\t, v6.\t, v\x3
    fmla v15.\t, v7.\t, v\x3
    SUM_DIFF_TURNED \t, \fwd, 18, 19, 20, 21, 14, 15, 16, 17
    OUT \t, \e, \q, \c, \how, \fwd, \u, 18, 19
    OUT \t, \e, \q, \c, \how, \fwd, \v, 20, 21
.endm

.macro RADIX7 t, e, q, c, how, fwd
    IN \t, \e, \q, \c, \how, 7, 0, 0, 1
    IN \t, \e, \q, \c, \how, 7, 1, 14, 15
    IN \t, \e, \q, \c, \how, 7, 6, 16, 17
    IN \t, \e, \q, \c, \how, 7, 2, 18, 19
    IN \t, \e, \q, \c, \how, 7, 5, 20, 21
    IN \t, \e, \q, \c, \how, 7, 3, 22, 23
    IN \t, \e, \q, \c, \how, 7, 4, 12, 13
    SUM_DIFF \t, 2, 3, 8, 9, 14, 15, 16, 17
    SUM_DIFF \t, 4, 5, 10, 11, 18, 19, 20, 21
    SUM_DIFF \t, 6, 7, 12, 13, 22, 23, 12, 13
    fadd v14.\t, v0.\t, v2.\t
    fadd v15.\t, v1.\t, v3.\t
    fadd v14.\t, v14.\t, v4.\t
    fadd v15.\t, v15.\t, v5.\t
    fadd v14.\t, v14.\t, v6.\t
    fadd v15.\t, v15.\t, v7.\t
    OUT \t, \e, \q, \c, \how, \fwd, 0, 14, 15
    ROW7 \t, \e, \q, \c, \how, \fwd, 1, 6, 24.\e[0], 24.\e[1], 25.\e[0], 25.\e[1], 26.\e[0], 0, 26.\e[1], 0
    ROW7 \t, \e, \q, \c, \how, \fwd, 2, 5, 24.\e[1], 25.\e[0], 24.\e[0], 26.\e[0], 26.\e[1], 1, 25.\e[1], 1
    ROW7 \t, \e, \q, \c, \how, \fwd, 3, 4, 25.\e[0], 24.\e[0], 24.\e[1], 26.\e[1], 25.\e[1], 1, 26.\e[0], 0
.endm

.macro RADIX8 t, e, q, c, how, fwd                      // v27: the square root of a half
    IN \t, \e, \q, \c, \how, 8, 0, 0, 1
    IN \t, \e, \q, \c, \how, 8, 1, 2, 3
    IN \t, \e, \q, \c, \how, 8, 2, 4, 5
    IN \t, \e, \q, \c, \how, 8, 3, 6, 7
    IN \t, \e, \q, \c, \how, 8, 4, 8, 9
    IN \t, \e, \q, \c, \how, 8, 5, 10, 11
    IN \t, \e, \q, \c, \how, 8, 6, 12, 13
    IN \t, \e, \q, \c, \how, 8, 7, 14, 15
    SUM_DIFF \t, 16, 17, 2, 3, 2, 3, 10, 11             // the odd ones
    SUM_DIFF \t, 10, 11, 6, 7, 6, 7, 14, 15
    SUM_DIFF \t, 14, 15, 16, 17, 16, 17, 10, 11
    SUM_DIFF_TURNED \t, \fwd, 10, 11, 18, 19, 2, 3, 6, 7
.if \fwd
    fadd v6.\t, v10.\t, v11.\t                          // turned by an eighth
    fsub v7.\t, v11.\t, v10.\t
    fneg v2.\t, v18.\t                                  // and by three eighths
    fsub v20.\t, v19.\t, v18.\t
    fsub v21.\t, v2.\t, v19.\t
.else
    fsub v6.\t, v10.\t, v11.\t
    fadd v7.\t, v11.\t, v10.\t
    fneg v2.\t, v18.\t
    fsub v20.\t, v2.\t, v19.\t
    fsub v21.\t, v18.\t, v19.\t
.endif
    fmul v6.\t, v6.\t, v27.\e[0]
    fmul v7.\t, v7.\t, v27.\e[0]
    fmul v10.\t, v20.\t, v27.\e[0]
    fmul v11.\t, v21.\t, v27.\e[0]
    SUM_DIFF \t, 2, 3, 0, 1, 0, 1, 8, 9                 // the even ones
    SUM_DIFF \t, 8, 9, 4, 5, 4, 5, 12, 13
    SUM_DIFF \t, 12, 13, 2, 3, 2, 3, 8, 9
    SUM_DIFF_TURNED \t, \fwd, 8, 9, 0, 1, 0, 1, 4, 5
    SUM_DIFF \t, 4, 5, 18, 19, 12, 13, 14, 15
    SUM_DIFF_TURNED \t, \fwd, 20, 21, 22, 23, 2, 3, 16, 17
    SUM_DIFF \t, 12, 13, 24, 25, 8, 9, 6, 7
    SUM_DIFF \t, 14, 15, 2, 3, 0, 1, 10, 11
    OUT \t, \e, \q, \c, \how, \fwd, 0, 4, 5
    OUT \t, \e, \q, \c, \how, \fwd, 1, 12, 13
    OUT \t, \e, \q, \c, \how, \fwd, 2, 20, 21
    OUT \t, \e, \q, \c, \how, \fwd, 3, 14, 15
    OUT \t, \e, \q, \c, \how, \fwd, 4, 18, 19
    OUT \t, \e, \q, \c, \how, \fwd, 5, 24, 25
    OUT \t, \e, \q, \c, \how, \fwd, 6, 22, 23
    OUT \t, \e, \q, \c, \how, \fwd, 7, 2, 3
.endm

// The results of row u for radix 11, left on the stack: there are no registers for them and the twiddle factors.
// v22 to v26: the cosines and then the sines of 1 to 5 elevenths
.macro ADD11 t, x, r, i
    fmul v31.\t, v\r\().\t, v\x
    fadd v27.\t, v27.\t, v31.\t
    fmul v31.\t, v\i\().\t, v\x
    fadd v28.\t, v28.\t, v31.\t
.endm

.macro TURN11 t, y, less, r, i
.if \less
    fmls v29.\t, v\r\().\t, v\y
    fmls v30.\t, v\i\().\t, v\y
.else
    fmla v29.\t, v\r\().\t, v\y
    fmla v30.\t, v\i\().\t, v\y
.endif
.endm

.macro ROW11 t, fwd, u, x1, x2, x3, x4, x5, y1, y2, less2, y3, less3, y4, less4, y5, less5
    mov v27.16b, v0.16b
    mov v28.16b, v1.16b
    ADD11 \t, \x1, 2, 3
    ADD11 \t, \x2, 4, 5
    ADD11 \t, \x3, 6, 7
    ADD11 \t, \x4, 8, 9
    ADD11 \t, \x5, 10, 11
    fmul v29.\t, v14.\t, v\y2
    fmul v30.\t, v15.\t, v\y2
.if \less2
    fneg v29.\t, v29.\t
    fneg v30.\t, v30.\t
.endif
    TURN11 \t, \y1, 0, 12, 13
    TURN11 \t, \y3, \less3, 16, 17
    TURN11 \t, \y4, \less4, 18, 19
    TURN11 \t, \y5, \less5, 20, 21
.if \fwd
    fadd v31.\t, v27.\t, v30.\t
    str q31, [sp, #(\u - 1) * 32]
    fsub v31.\t, v28.\t, v29.\t
    str q31, [sp, #(\u - 1) * 32 + 16]
    fsub v31.\t, v27.\t, v30.\t
    str q31, [sp, #(10 - \u) * 32]
    fadd v31.\t, v28.\t, v29.\t
    str q31, [sp, #(10 - \u) * 32 + 16]
.else
    fsub v31.\t, v27.\t, v30.\t
    str q31, [sp, #(\u - 1) * 32]
    fadd v31.\t, v28.\t, v29.\t
    str q31, [sp, #(\u - 1) * 32 + 16]
    fadd v31.\t, v27.\t, v30.\t
    str q31, [sp, #(10 - \u) * 32]
    fsub v31.\t, v28.\t, v29.\t
    str q31, [sp, #(10 - \u) * 32 + 16]
.endif
.endm

.macro RADIX11 t, e, q, c, how, fwd
    IN \t, \e, \q, \c, \how, 11, 0, 0, 1
.irp n, 1, 2, 3, 4, 5
    IN \t, \e, \q, \c, \how, 11, \n, 27, 28
    str q27, [sp, #(\n - 1) * 32]
    str q28, [sp, #(\n - 1) * 32 + 16]
.endr
    IN \t, \e, \q, \c, \how, 11, 10, 12, 13
    IN \t, \e, \q, \c, \how, 11, 9, 14, 15
    IN \t, \e, \q, \c, \how, 11, 8, 16, 17
    IN \t, \e, \q, \c, \how, 11, 7, 18, 19
    IN \t, \e, \q, \c, \how, 11, 6, 20, 21
    ldp q28, q29, [sp]
    SUM_DIFF \t, 2, 3, 12, 13, 28, 29, 12, 13
    ldp q28, q29, [sp, #32]
    SUM_DIFF \t, 4, 5, 14, 15, 28, 29, 14, 15
    ldp q28, q29, [sp, #64]
    SUM_DIFF \t, 6, 7, 16, 17, 28, 29, 16, 17
    ldp q28, q29, [sp, #96]
    SUM_DIFF \t, 8, 9, 18, 19, 28, 29, 18, 19
    ldp q28, q29, [sp, #128]
    SUM_DIFF \t, 10, 11, 20, 21, 28, 29, 20, 21
    ROW11 \t, \fwd, 1, 22.\e[0], 22.\e[1], 23.\e[0], 23.\e[1], 24.\e[0], 24.\e[1], 25.\e[0], 0, 25.\e[1], 0, 26.\e[0], 0, 26.\e[1], 0
    ROW11 \t, \fwd, 2, 22.\e[1], 23.\e[1], 24.\e[0], 23.\e[0], 22.\e[0], 25.\e[0], 26.\e[0], 0, 26.\e[1], 1, 25.\e[1], 1, 24.\e[1], 1
    ROW11 \t, \fwd, 3, 23.\e[0], 24.\e[0], 22.\e[1], 22.\e[0], 23.\e[1], 25.\e[1], 26.\e[1], 1, 25.\e[0], 1, 24.\e[1], 0, 26.\e[0], 0
    ROW11 \t, \fwd, 4, 23.\e[1], 23.\e[0], 22.\e[0], 24.\e[0], 22.\e[1], 26.\e[0], 25.\e[1], 1, 24.\e[1], 0, 26.\e[1], 0, 25.\e[0], 1
    ROW11 \t, \fwd, 5, 24.\e[0], 22.\e[0], 23.\e[1], 22.\e[1], 23.\e[0], 26.\e[1], 24.\e[1], 1, 26.\e[0], 0, 25.\e[0], 1, 25.\e[1], 0
    fadd v27.\t, v0.\t, v2.\t
    fadd v28.\t, v1.\t, v3.\t
    fadd v27.\t, v27.\t, v4.\t
    fadd v28.\t, v28.\t, v5.\t
    fadd v27.\t, v27.\t, v6.\t
    fadd v28.\t, v28.\t, v7.\t
    fadd v27.\t, v27.\t, v8.\t
    fadd v28.\t, v28.\t, v9.\t
    fadd v27.\t, v27.\t, v10.\t
    fadd v28.\t, v28.\t, v11.\t
    OUT \t, \e, \q, \c, \how, \fwd, 0, 27, 28
.irp n, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
    ldp q0, q1, [sp, #(\n - 1) * 32]
    OUT \t, \e, \q, \c, \how, \fwd, \n, 0, 1
.endr
.endm

// ---- what the radices count with ----

    .section __TEXT,__const
    .p2align 4
Lfft_numbers:                       // for each radix, as doubles and then as floats
.irp kind, double, float
    .\kind -0.5, 0.8660254037844386467637231707529362
    .\kind 0.3090169943749474241022934171828191, -0.8090169943749474241022934171828191
    .\kind 0.9510565162951535721164393333793821, 0.5877852522924731291687059546390728
    .\kind 0.6234898018587335305250048840042398, -0.2225209339563144042889025644967948
    .\kind -0.9009688679024191262361023195074451, 0.7818314824680298087084445266740578
    .\kind 0.9749279121818236070181316829939312, 0.433883739117558120475768332848359
    .\kind 0.707106781186547524400844362104849, 0.707106781186547524400844362104849
    .\kind 0.8412535328311811688618116489193677, 0.4154150130018864255292741492296232
    .\kind -0.1423148382732851404437926686163697, -0.6548607339452850640569250724662936
    .\kind -0.9594929736144973898903680570663277, 0.5406408174555975821076359543186917
    .\kind 0.9096319953545183714117153830790285, 0.9898214418809327323760920377767188
    .\kind 0.7557495743542582837740358439723444, 0.2817325568414296977114179153466169
.endr
    .section __TEXT,__text,regular,pure_instructions

.macro NUMBERS q, c, to, at         // pair number `at` of the table
.if \c == 16
    ldr \q\to, [x9, #\at * 16]
.else
    ldr \q\to, [x9, #12 * 16 + \at * 8]
.endif
.endm

// ---- a pass ----

// pk_f_pass<radix>_<kind>_<fwd>(ido, l1, in, out, twiddles). The twiddles are in the order they are
// used: for each pair of columns, for each output from 1 on, two real and two imaginary parts. Where
// ido is even the first pair is i = 0 and 1, otherwise it is i = 1 and 2.
.macro PASS radix, name, t, e, q, c, shift, fwd
    .globl _pk_f_pass\radix\()_\name\()_\fwd
    .p2align 4
_pk_f_pass\radix\()_\name\()_\fwd:
    stp d8, d9, [sp, #-80]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    str x19, [sp, #64]
    adrp x9, Lfft_numbers@PAGE
    add x9, x9, Lfft_numbers@PAGEOFF
.if \radix == 3
    NUMBERS \q, \c, 27, 0
.elseif \radix == 5
    NUMBERS \q, \c, 26, 1
    NUMBERS \q, \c, 27, 2
.elseif \radix == 7
    NUMBERS \q, \c, 24, 3
    NUMBERS \q, \c, 25, 4
    NUMBERS \q, \c, 26, 5
.elseif \radix == 8
    NUMBERS \q, \c, 27, 6
.elseif \radix == 11
    NUMBERS \q, \c, 22, 7
    NUMBERS \q, \c, 23, 8
    NUMBERS \q, \c, 24, 9
    NUMBERS \q, \c, 25, 10
    NUMBERS \q, \c, 26, 11
    sub sp, sp, #320
.endif
    lsl x5, x0, #\shift
    mul x6, x5, x1
    add x11, x5, x5, lsl #1
    add x12, x5, x5, lsl #2
    sub x13, x11, x5, lsl #1
    add x13, x13, x11, lsl #1
    add x19, x5, x5, lsl #3
    add x14, x6, x6, lsl #1
    add x15, x6, x6, lsl #2
    sub x16, x14, x6, lsl #1
    add x16, x16, x14, lsl #1
    add x17, x6, x6, lsl #3
    mov x9, #\radix - 1
    mul x7, x5, x9
    cmp x0, #1
    b.eq 5f
1:  mov x10, x4                     // the next block
    tbnz x0, #0, 2f
    RADIX\radix \t, \e, \q, \c, first, \fwd
    add x2, x2, #2 * \c
    add x3, x3, #2 * \c
    add x10, x10, #(\radix - 1) * 2 * \c
    sub x8, x0, #2
    cbnz x8, 3f
    b 4f
2:  RADIX\radix \t, \e, \q, \c, one, \fwd
    add x2, x2, #\c
    add x3, x3, #\c
    sub x8, x0, #1
3:  RADIX\radix \t, \e, \q, \c, pair, \fwd
    add x2, x2, #2 * \c
    add x3, x3, #2 * \c
    add x10, x10, #(\radix - 1) * 2 * \c
    subs x8, x8, #2
    b.ne 3b
4:  add x2, x2, x7
    subs x1, x1, #1
    b.ne 1b
    b 8f
5:  subs x1, x1, #2                 // ido is 1: no twiddles
    b.lt 7f
6:  RADIX\radix \t, \e, \q, \c, last, \fwd
    add x2, x2, #\radix * 2 * \c
    add x3, x3, #2 * \c
    subs x1, x1, #2
    b.ge 6b
7:  tbz x1, #0, 8f
    RADIX\radix \t, \e, \q, \c, last1, \fwd
8:
.if \radix == 11
    add sp, sp, #320
.endif
    ldr x19, [sp, #64]
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #80
    ret
.endm

.irp radix, 2, 3, 4, 5, 7, 8, 11
    PASS \radix, f64, 2d, d, q, 16, 4, 1
    PASS \radix, f64, 2d, d, q, 16, 4, 0
    PASS \radix, f32, 2s, s, d, 8, 3, 1
    PASS \radix, f32, 2s, s, d, 8, 3, 0
.endr

// pk_f_pass(ido, l1, in, out, twiddles, which): the pass number `which`, four to a radix
    .globl _pk_f_pass
    .p2align 4
_pk_f_pass:
    adr x9, Lfft_passes
    ldrsw x10, [x9, x5, lsl #2]
    add x9, x9, x10
    br x9
    .p2align 2
Lfft_passes:
.irp radix, 2, 3, 4, 5, 7, 8, 11
    .long _pk_f_pass\radix\()_f64_0 - Lfft_passes
    .long _pk_f_pass\radix\()_f64_1 - Lfft_passes
    .long _pk_f_pass\radix\()_f32_0 - Lfft_passes
    .long _pk_f_pass\radix\()_f32_1 - Lfft_passes
.endr

// ---- the pass for any other factor, as loops over whole rows ----
// Here a register holds one complex number, its real and its imaginary part.

// v\out = v\x times the twiddle factor in memory at `at`
//   how 1, forward:          re * wr + im * wi,  im * wr - re * wi     each the second product, the first fused
//   how 0, backward:         re * wr - im * wi,  re * wi + im * wr
//   how 2, backward, real:   re * wr - im * wi,  im * wr + re * wi
// v29 has the sign bit set in its first number, v28 in its second.
.macro TWIST t, e, q, c, how, out, x, at
    ldr \q\()26, \at
.if \how == 0
    TURN \c, 27, 26
    eor v27.16b, v27.16b, v29.16b           // -wi, wr
    fmul v30.\t, v27.\t, v\x\().\e[1]
    fmla v30.\t, v26.\t, v\x\().\e[0]
.else
    TURN \c, 27, \x
    fmul v30.\t, v27.\t, v26.\e[1]
.if \how == 1
    eor v30.16b, v30.16b, v28.16b
.else
    eor v30.16b, v30.16b, v29.16b
.endif
    fmla v30.\t, v\x\().\t, v26.\e[0]
.endif
    mov v\out\().16b, v30.16b
.endm

.macro SIGNS c
.if \c == 16
    mov x9, #0x8000000000000000
    movi v28.2d, #0
    movi v29.2d, #0
    mov v29.d[0], x9
    mov v28.d[1], x9
.else
    mov w9, #0x80000000
    movi v28.2d, #0
    movi v29.2d, #0
    mov v29.s[0], w9
    mov v28.s[1], w9
.endif
.endm

// v\to = v\x with its two parts changed over
.macro TURN c, to, x
.if \c == 8
    rev64 v\to\().2s, v\x\().2s
.else
    ext v\to\().16b, v\x\().16b, v\x\().16b, #8
.endif
.endm

.macro ROWS name, t, e, q, c
// pk_f_split(p, m, a, b, ido, l1, step): p = a + b and m = a - b, l1 runs of ido numbers; a and b
// go on by `step` bytes from run to run, p and m without a gap
    .globl _pk_f_split_\name
    .p2align 4
_pk_f_split_\name:
1:  mov x8, #0
    mov x9, x4
2:  ldr \q\()0, [x2, x8]
    ldr \q\()1, [x3, x8]
    add x8, x8, #\c
    fadd v2.\t, v0.\t, v1.\t
    fsub v3.\t, v0.\t, v1.\t
    str \q\()2, [x0], #\c
    str \q\()3, [x1], #\c
    subs x9, x9, #1
    b.ne 2b
    add x2, x2, x6
    add x3, x3, x6
    subs x5, x5, #1
    b.ne 1b
    ret

// pk_f_runs(to, from, ido, l1, step): runs of ido numbers, `step` bytes apart, one after the other
    .globl _pk_f_runs_\name
    .p2align 4
_pk_f_runs_\name:
1:  mov x8, #0
    mov x9, x2
2:  ldr \q\()0, [x1, x8]
    add x8, x8, #\c
    str \q\()0, [x0], #\c
    subs x9, x9, #1
    b.ne 2b
    add x1, x1, x4
    subs x3, x3, #1
    b.ne 1b
    ret

// The weights of these are in memory at x4 (and x5), in the kind itself. n counts real numbers here.
.macro WEIGHTS_\name
.if \c == 16
    ldr d4, [x4]
    ldr d5, [x5]
.else
    ldr s4, [x4]
    ldr s5, [x5]
.endif
.endm

// pk_f_sum(z, x, n): z += x
    .globl _pk_f_sum_\name
    .p2align 4
_pk_f_sum_\name:
    subs x2, x2, #2
    b.lt 2f
1:  ldr \q\()0, [x0]
    ldr \q\()1, [x1], #\c
    fadd v0.\t, v0.\t, v1.\t
    str \q\()0, [x0], #\c
    subs x2, x2, #2
    b.ge 1b
2:  tbz x2, #0, 3f
    ldr \e\()0, [x0]
    ldr \e\()1, [x1]
    fadd v0.\t, v0.\t, v1.\t
    str \e\()0, [x0]
3:  ret

// pk_f_lead(z, a, b, n, where v is, where w is, c): z = a + b * v + c * w
    .globl _pk_f_lead_\name
    .p2align 4
_pk_f_lead_\name:
    WEIGHTS_\name
    subs x3, x3, #2
    b.lt 2f
1:  ldr \q\()0, [x1], #\c
    ldr \q\()1, [x2], #\c
    ldr \q\()2, [x6], #\c
    fmla v0.\t, v1.\t, v4.\e[0]
    fmla v0.\t, v2.\t, v5.\e[0]
    str \q\()0, [x0], #\c
    subs x3, x3, #2
    b.ge 1b
2:  tbz x3, #0, 3f
    ldr \e\()0, [x1]
    ldr \e\()1, [x2]
    ldr \e\()2, [x6]
    fmla v0.\t, v1.\t, v4.\e[0]
    fmla v0.\t, v2.\t, v5.\e[0]
    str \e\()0, [x0]
3:  ret

// pk_f_two(z, a, b, n, v, w): z = a * v + b * w
    .globl _pk_f_two_\name
    .p2align 4
_pk_f_two_\name:
    WEIGHTS_\name
    subs x3, x3, #2
    b.lt 2f
1:  ldr \q\()1, [x1], #\c
    ldr \q\()2, [x2], #\c
    fmul v2.\t, v2.\t, v5.\e[0]
    fmla v2.\t, v1.\t, v4.\e[0]
    str \q\()2, [x0], #\c
    subs x3, x3, #2
    b.ge 1b
2:  tbz x3, #0, 3f
    ldr \e\()1, [x1]
    ldr \e\()2, [x2]
    fmul v2.\t, v2.\t, v5.\e[0]
    fmla v2.\t, v1.\t, v4.\e[0]
    str \e\()2, [x0]
3:  ret

// pk_f_more(z, a, b, n, v, w): z += a * v + b * w
    .globl _pk_f_more_\name
    .p2align 4
_pk_f_more_\name:
    WEIGHTS_\name
    subs x3, x3, #2
    b.lt 2f
1:  ldr \q\()0, [x0]
    ldr \q\()1, [x1], #\c
    ldr \q\()2, [x2], #\c
    fmul v2.\t, v2.\t, v5.\e[0]
    fmla v2.\t, v1.\t, v4.\e[0]
    fadd v0.\t, v0.\t, v2.\t
    str \q\()0, [x0], #\c
    subs x3, x3, #2
    b.ge 1b
2:  tbz x3, #0, 3f
    ldr \e\()0, [x0]
    ldr \e\()1, [x1]
    ldr \e\()2, [x2]
    fmul v2.\t, v2.\t, v5.\e[0]
    fmla v2.\t, v1.\t, v4.\e[0]
    fadd v0.\t, v0.\t, v2.\t
    str \e\()0, [x0]
3:  ret

// pk_f_four(z, a, step, n, weights): z += the rows at a, a + step, a + 2 step and a + 3 step times the
// weights at x4, 16 bytes apart
    .globl _pk_f_four_\name
    .p2align 4
_pk_f_four_\name:
    add x5, x1, x2
    add x6, x5, x2
    add x7, x6, x2
    ldr \e\()4, [x4]
    ldr \e\()5, [x4, #16]
    ldr \e\()6, [x4, #32]
    ldr \e\()7, [x4, #48]
    subs x3, x3, #2
    b.lt 2f
1:  ldr \q\()0, [x0]
    ldr \q\()1, [x1], #\c
    ldr \q\()2, [x5], #\c
    ldr \q\()3, [x6], #\c
    ldr \q\()16, [x7], #\c
    fmul v2.\t, v2.\t, v5.\e[0]
    fmla v2.\t, v1.\t, v4.\e[0]
    fmla v2.\t, v3.\t, v6.\e[0]
    fmla v2.\t, v16.\t, v7.\e[0]
    fadd v0.\t, v0.\t, v2.\t
    str \q\()0, [x0], #\c
    subs x3, x3, #2
    b.ge 1b
2:  tbz x3, #0, 3f
    ldr \e\()0, [x0]
    ldr \e\()1, [x1]
    ldr \e\()2, [x5]
    ldr \e\()3, [x6]
    ldr \e\()16, [x7]
    fmul v2.\t, v2.\t, v5.\e[0]
    fmla v2.\t, v1.\t, v4.\e[0]
    fmla v2.\t, v3.\t, v6.\e[0]
    fmla v2.\t, v16.\t, v7.\e[0]
    fadd v0.\t, v0.\t, v2.\t
    str \e\()0, [x0]
3:  ret

// pk_f_last(z, a, unused, n, v, v): z += a * v
    .globl _pk_f_last_\name
    .p2align 4
_pk_f_last_\name:
    WEIGHTS_\name
    subs x3, x3, #2
    b.lt 2f
1:  ldr \q\()0, [x0]
    ldr \q\()1, [x1], #\c
    fmla v0.\t, v1.\t, v4.\e[0]
    str \q\()0, [x0], #\c
    subs x3, x3, #2
    b.ge 1b
2:  tbz x3, #0, 3f
    ldr \e\()0, [x0]
    ldr \e\()1, [x1]
    fmla v0.\t, v1.\t, v4.\e[0]
    str \e\()0, [x0]
3:  ret

// The same for the parts that are turned: a and b times i. Here n counts complex numbers.
    .globl _pk_f_turned_lead_\name
    .p2align 4
_pk_f_turned_lead_\name:
    WEIGHTS_\name
    SIGNS \c
    dup v4.\t, v4.\e[0]
    dup v5.\t, v5.\e[0]
    eor v4.16b, v4.16b, v29.16b
    eor v5.16b, v5.16b, v29.16b
1:  ldr \q\()1, [x1], #\c
    ldr \q\()2, [x2], #\c
    TURN \c, 1, 1
    TURN \c, 2, 2
    fmul v2.\t, v2.\t, v5.\t
    fmla v2.\t, v1.\t, v4.\t
    str \q\()2, [x0], #\c
    subs x3, x3, #1
    b.ne 1b
    ret

    .globl _pk_f_turned_more_\name
    .p2align 4
_pk_f_turned_more_\name:
    WEIGHTS_\name
    SIGNS \c
1:  ldr \q\()0, [x0]
    ldr \q\()1, [x1], #\c
    ldr \q\()2, [x2], #\c
    TURN \c, 1, 1
    TURN \c, 2, 2
    fmul v2.\t, v2.\t, v5.\e[0]
    fmla v2.\t, v1.\t, v4.\e[0]
    eor v2.16b, v2.16b, v29.16b
    fadd v0.\t, v0.\t, v2.\t
    str \q\()0, [x0], #\c
    subs x3, x3, #1
    b.ne 1b
    ret

    .globl _pk_f_turned_last_\name
    .p2align 4
_pk_f_turned_last_\name:
    WEIGHTS_\name
    SIGNS \c
    dup v4.\t, v4.\e[0]
    eor v4.16b, v4.16b, v29.16b
1:  ldr \q\()0, [x0]
    ldr \q\()1, [x1], #\c
    TURN \c, 1, 1
    fmla v0.\t, v1.\t, v4.\t
    str \q\()0, [x0], #\c
    subs x3, x3, #1
    b.ne 1b
    ret

// pk_f_join(a, b, va, vb, ido, l1): a, b = a + b, a - b, times the twiddle factors at va and vb from
// the second number of each run on; l1 runs
.irp way, 0, 1
    .globl _pk_f_join_\name\()_\way
    .p2align 4
_pk_f_join_\name\()_\way:
    SIGNS \c
1:  mov x8, x2
    mov x10, x3
    ldr \q\()0, [x0]
    ldr \q\()1, [x1]
    fadd v2.\t, v0.\t, v1.\t
    fsub v3.\t, v0.\t, v1.\t
    str \q\()2, [x0], #\c
    str \q\()3, [x1], #\c
    subs x9, x4, #1
    b.eq 3f
2:  ldr \q\()0, [x0]
    ldr \q\()1, [x1]
    fadd v2.\t, v0.\t, v1.\t
    fsub v3.\t, v0.\t, v1.\t
    TWIST \t, \e, \q, \c, \way, 4, 2, [x8]
    TWIST \t, \e, \q, \c, \way, 5, 3, [x10]
    add x8, x8, #\c
    add x10, x10, #\c
    str \q\()4, [x0], #\c
    str \q\()5, [x1], #\c
    subs x9, x9, #1
    b.ne 2b
3:  subs x5, x5, #1
    b.ne 1b
    ret

// pk_f_mul(z, x, w, n): z = x times the twiddle factors w
    .globl _pk_f_mul_\name\()_\way
    .p2align 4
_pk_f_mul_\name\()_\way:
    SIGNS \c
1:  ldr \q\()0, [x1], #\c
    TWIST \t, \e, \q, \c, \way, 1, 0, [x2]
    add x2, x2, #\c
    str \q\()1, [x0], #\c
    subs x3, x3, #1
    b.ne 1b
    ret
.endr

// pk_f_scale(z, x, n, where c is): z = x * c, n real numbers
    .globl _pk_f_scale_\name
    .p2align 4
_pk_f_scale_\name:
    ldr \e\()4, [x3]
    subs x2, x2, #8
    b.lt 2f
1:  ldp \q\()0, \q\()1, [x1], #2 * \c
    ldp \q\()2, \q\()3, [x1], #2 * \c
    fmul v0.\t, v0.\t, v4.\e[0]
    fmul v1.\t, v1.\t, v4.\e[0]
    fmul v2.\t, v2.\t, v4.\e[0]
    fmul v3.\t, v3.\t, v4.\e[0]
    stp \q\()0, \q\()1, [x0], #2 * \c
    stp \q\()2, \q\()3, [x0], #2 * \c
    subs x2, x2, #8
    b.ge 1b
2:  adds x2, x2, #8
    b.eq 4f
3:  ldr \e\()0, [x1], #\c / 2
    fmul \e\()0, \e\()0, \e\()4
    str \e\()0, [x0], #\c / 2
    subs x2, x2, #1
    b.ne 3b
4:  ret

// ---- the passes for any factor, of real transforms ----
// A run is one real number and then (ido - 1) / 2 complex ones. l1 runs in each of these.

// pk_f_fold(a, b, va, vb, ido, l1): the complex numbers of a and b times their twiddle factors, as x and y, then
// a = (y.re + x.re, x.im + y.im) and b = (x.im - y.im, y.re - x.re); of the real ones a = b + a and b = b - a
    .globl _pk_f_fold_\name
    .p2align 4
_pk_f_fold_\name:
    SIGNS \c
1:  mov x8, x2
    mov x10, x3
    ldr \e\()0, [x0]
    ldr \e\()1, [x1]
    fadd \e\()2, \e\()1, \e\()0
    fsub \e\()3, \e\()1, \e\()0
    str \e\()2, [x0], #\c / 2
    str \e\()3, [x1], #\c / 2
    subs x9, x4, #1
    b.eq 3f
2:  ldr \q\()0, [x0]
    ldr \q\()1, [x1]
    TWIST \t, \e, \q, \c, 1, 4, 0, [x8]
    TWIST \t, \e, \q, \c, 1, 5, 1, [x10]
    add x8, x8, #\c
    add x10, x10, #\c
    fadd v2.\t, v5.\t, v4.\t
    eor v4.16b, v4.16b, v29.16b         // -x.re, x.im
    eor v5.16b, v5.16b, v28.16b         // y.re, -y.im
    fadd v3.\t, v5.\t, v4.\t
    TURN \c, 3, 3
    str \q\()2, [x0], #\c
    str \q\()3, [x1], #\c
    subs x9, x9, #2
    b.ne 2b
3:  subs x5, x5, #1
    b.ne 1b
    ret

// pk_f_unfold(up, down, a, b, ido, l1, step): to the order real transforms have: sums upwards in one run, differences
// (a.re - b.re, b.im - a.im) downwards in another; `up` and `down` go on by `step` bytes from run to run
    .globl _pk_f_unfold_\name
    .p2align 4
_pk_f_unfold_\name:
    SIGNS \c
1:  add x8, x0, #\c / 2
.if \c == 16
    add x10, x1, x4, lsl #3
.else
    add x10, x1, x4, lsl #2
.endif
    ldr \e\()0, [x2], #\c / 2
    ldr \e\()1, [x3], #\c / 2
    str \e\()0, [x10, #-\c / 2]!
    str \e\()1, [x0]
    subs x9, x4, #1
    b.eq 3f
2:  ldr \q\()0, [x2], #\c
    ldr \q\()1, [x3], #\c
    fadd v2.\t, v0.\t, v1.\t
    eor v0.16b, v0.16b, v28.16b
    eor v1.16b, v1.16b, v29.16b
    fadd v3.\t, v0.\t, v1.\t
    str \q\()2, [x8], #\c
    str \q\()3, [x10, #-\c]!
    subs x9, x9, #2
    b.ne 2b
3:  add x0, x0, x6
    add x1, x1, x6
    subs x5, x5, #1
    b.ne 1b
    ret

// pk_f_part(a, b, up, down, ido, l1, step): the other way: a = (up.re + down.re, up.im - down.im),
// b = (up.re - down.re, up.im + down.im); the real ones twice what they were
    .globl _pk_f_part_\name
    .p2align 4
_pk_f_part_\name:
    SIGNS \c
1:  add x8, x2, #\c / 2
.if \c == 16
    add x10, x3, x4, lsl #3
.else
    add x10, x3, x4, lsl #2
.endif
    ldr \e\()0, [x10, #-\c / 2]!
    ldr \e\()1, [x2]
    fadd \e\()0, \e\()0, \e\()0
    fadd \e\()1, \e\()1, \e\()1
    str \e\()0, [x0], #\c / 2
    str \e\()1, [x1], #\c / 2
    subs x9, x4, #1
    b.eq 3f
2:  ldr \q\()0, [x8], #\c
    ldr \q\()1, [x10, #-\c]!
    eor v2.16b, v1.16b, v28.16b
    eor v3.16b, v1.16b, v29.16b
    fadd v2.\t, v0.\t, v2.\t
    fadd v3.\t, v0.\t, v3.\t
    str \q\()2, [x0], #\c
    str \q\()3, [x1], #\c
    subs x9, x9, #2
    b.ne 2b
3:  add x2, x2, x6
    add x3, x3, x6
    subs x5, x5, #1
    b.ne 1b
    ret

// pk_f_open(a, b, c, d, va, vb, ido, l1): a = c + i d and b = c - i d, times their twiddle factors;
// of the real ones a = c - d and b = c + d
    .globl _pk_f_open_\name
    .p2align 4
_pk_f_open_\name:
    SIGNS \c
1:  mov x8, x4
    mov x10, x5
    ldr \e\()0, [x2], #\c / 2
    ldr \e\()1, [x3], #\c / 2
    fsub \e\()2, \e\()0, \e\()1
    fadd \e\()3, \e\()0, \e\()1
    str \e\()2, [x0], #\c / 2
    str \e\()3, [x1], #\c / 2
    subs x9, x6, #1
    b.eq 3f
2:  ldr \q\()0, [x2], #\c
    ldr \q\()1, [x3], #\c
    TURN \c, 1, 1
    eor v2.16b, v1.16b, v29.16b
    eor v3.16b, v1.16b, v28.16b
    fadd v2.\t, v0.\t, v2.\t
    fadd v3.\t, v0.\t, v3.\t
    TWIST \t, \e, \q, \c, 2, 4, 2, [x8]
    TWIST \t, \e, \q, \c, 2, 5, 3, [x10]
    add x8, x8, #\c
    add x10, x10, #\c
    str \q\()4, [x0], #\c
    str \q\()5, [x1], #\c
    subs x9, x9, #2
    b.ne 2b
3:  subs x7, x7, #1
    b.ne 1b
    ret

// pk_f_put_runs(to, from, the bytes of a run, l1, step): runs one after the other, put `step` bytes apart;
// pk_f_get_runs: the other way
    .globl _pk_f_put_runs_\name
    .p2align 4
_pk_f_put_runs_\name:
1:  mov x8, #0
2:  ldr \e\()0, [x1], #\c / 2
    str \e\()0, [x0, x8]
    add x8, x8, #\c / 2
    cmp x8, x2
    b.ne 2b
    add x0, x0, x4
    subs x3, x3, #1
    b.ne 1b
    ret
    .globl _pk_f_get_runs_\name
    .p2align 4
_pk_f_get_runs_\name:
1:  mov x8, #0
2:  ldr \e\()0, [x1, x8]
    str \e\()0, [x0], #\c / 2
    add x8, x8, #\c / 2
    cmp x8, x2
    b.ne 2b
    add x1, x1, x4
    subs x3, x3, #1
    b.ne 1b
    ret
.endm

    ROWS f64, 2d, d, q, 16
    ROWS f32, 2s, s, d, 8

// ---- real transforms ----
//
// n real numbers give n / 2 + 1 complex ones; a pass keeps of every ido results the real one, the
// complex ones (real part, imaginary part) and, where ido is even, the real part of the last. What
// a block of the forward pass gives (pk_f_real, and the backward pass pk_f_back takes) is radix runs
// of ido numbers: run 0 and the even ones upwards, each odd one downwards from its end.
//
// Two blocks go side by side for what is real, two complex numbers of a block for the rest.
// Registers: x0 ido, x1 l1, x2 in, x3 out, x4 twiddles, x5 the bytes of a run, x12 three times
// that, x6 the bytes from one input of the forward pass to the next (l1 runs), x11 three times
// that, x7 those of a whole block, x13 the bytes of a run but its last number. In the loop over
// complex numbers: x14 where the next ones are going up, x15 going down, x16 in the far runs, x10
// twiddles, x8 how many to go, x17 blocks to go.

// v\reg = number 0 (end = 0) or the last (end = 1) of run j from `base`, for one block (two = 0) or two, `next` bytes
// apart; two = 3: runs of one number (ido is 1), so that in the far runs the two are next to each other
.macro REAL_AT base, s1, s3, j, end
    STEP_TO x9, \base, \s1, \s3, x9, x9, x9, \j
.if \end
    add x9, x9, x13
.endif
.endm
.macro REAL_GET e, two, reg, base, s1, s3, j, end, next
    REAL_AT \base, \s1, \s3, \j, \end
.ifc \two\next, 3x5
.ifc \e, d
    ldr q\reg, [x9]
.else
    ldr d\reg, [x9]
.endif
.else
    ldr \e\reg, [x9]
.if \two
    add x9, x9, \next
    ld1 {v\reg\().\e}[1], [x9]
.endif
.endif
.endm
.macro REAL_PUT e, two, reg, base, s1, s3, j, end, next
    REAL_AT \base, \s1, \s3, \j, \end
.ifc \two\next, 3x5
.ifc \e, d
    str q\reg, [x9]
.else
    str d\reg, [x9]
.endif
.else
    str \e\reg, [x9]
.if \two
    add x9, x9, \next
    st1 {v\reg\().\e}[1], [x9]
.endif
.endif
.endm
// of the runs of a block (near) and of those l1 runs apart (far)
.macro FAR_GET e, two, reg, j, end
    REAL_GET \e, \two, \reg, x2, x6, x11, \j, \end, x5
.endm
.macro NEAR_PUT e, two, reg, j, end
    REAL_PUT \e, \two, \reg, x3, x5, x12, \j, \end, x7
.endm
.macro NEAR_GET e, two, reg, j, end
    REAL_GET \e, \two, \reg, x2, x5, x12, \j, \end, x7
.endm
.macro FAR_PUT e, two, reg, j, end
    REAL_PUT \e, \two, \reg, x3, x6, x11, \j, \end, x5
.endm

// complex numbers: two from here upwards, or two from here downwards (two = 1), or one (0), or one of
// this block and the same one of the next (2): that is x7 bytes on in the near runs and x5 in the far ones
.macro NEXT_BLOCK to, s1
.ifc \s1, x5
    add \to, x9, x7
.else
    add \to, x9, x5
.endif
.endm
.macro UP_GET t, e, q, c, two, re, im, base, s1, s3, j
    STEP_TO x9, \base, \s1, \s3, x9, x9, x9, \j
.if \two
.if \two == 2
    ldr \q\()30, [x9]
    NEXT_BLOCK x9, \s1
    ldr \q\()31, [x9]
.else
    ldp \q\()30, \q\()31, [x9]
.endif
    uzp1 v\re\().\t, v30.\t, v31.\t
    uzp2 v\im\().\t, v30.\t, v31.\t
.else
    ldp \e\re, \e\im, [x9]
.endif
.endm
.macro DOWN_GET t, e, q, c, two, re, im, base, s1, s3, j
    STEP_TO x9, \base, \s1, \s3, x9, x9, x9, \j
.if \two
.if \two == 2
    ldr \q\()30, [x9]
    NEXT_BLOCK x9, \s1
    ldr \q\()31, [x9]
.else
    ldp \q\()31, \q\()30, [x9, #-\c]
.endif
    uzp1 v\re\().\t, v30.\t, v31.\t
    uzp2 v\im\().\t, v30.\t, v31.\t
.else
    ldp \e\re, \e\im, [x9]
.endif
.endm
.macro UP_PUT t, e, q, c, two, re, im, base, s1, s3, j
    STEP_TO x9, \base, \s1, \s3, x9, x9, x9, \j
.if \two
    zip1 v30.\t, v\re\().\t, v\im\().\t
    zip2 v31.\t, v\re\().\t, v\im\().\t
.if \two == 2
    str \q\()30, [x9]
    NEXT_BLOCK x9, \s1
    str \q\()31, [x9]
.else
    stp \q\()30, \q\()31, [x9]
.endif
.else
    stp \e\re, \e\im, [x9]
.endif
.endm
.macro DOWN_PUT t, e, q, c, two, re, im, base, s1, s3, j
    STEP_TO x9, \base, \s1, \s3, x9, x9, x9, \j
.if \two
    zip1 v30.\t, v\re\().\t, v\im\().\t
    zip2 v31.\t, v\re\().\t, v\im\().\t
.if \two == 2
    str \q\()30, [x9]
    NEXT_BLOCK x9, \s1
    str \q\()31, [x9]
.else
    stp \q\()31, \q\()30, [x9, #-\c]
.endif
.else
    stp \e\re, \e\im, [x9]
.endif
.endm

// input j of the forward pass times its twiddle factor
.macro TURNED_GET t, e, q, c, two, j, re, im
    UP_GET \t, \e, \q, \c, \two, 28, 29, x16, x6, x11, \j
    ldp \q\()30, \q\()31, [x10, #(\j - 1) * 2 * \c]
    fmul v\re\().\t, v29.\t, v31.\t           // re * wr + im * wi
    fmul v\im\().\t, v28.\t, v31.\t           // im * wr - re * wi
    fneg v\im\().\t, v\im\().\t
    fmla v\re\().\t, v28.\t, v30.\t
    fmla v\im\().\t, v29.\t, v30.\t
.endm
// output j of the backward pass times its twiddle factor
.macro TURNED_PUT t, e, q, c, two, j, re, im
    ldp \q\()30, \q\()31, [x10, #(\j - 1) * 2 * \c]
    fmul v28.\t, v\im\().\t, v31.\t           // re * wr - im * wi
    fmul v29.\t, v\re\().\t, v31.\t           // im * wr + re * wi
    fneg v28.\t, v28.\t
    fmla v28.\t, v\re\().\t, v30.\t
    fmla v29.\t, v\im\().\t, v30.\t
    UP_PUT \t, \e, \q, \c, \two, 28, 29, x16, x6, x11, \j
.endm

// ---- forward: for each radix the first numbers of the runs, the last ones, and the complex ones between ----

.macro REAL_FIRST2 t, e, two
    FAR_GET \e, \two, 0, 0, 0
    FAR_GET \e, \two, 1, 1, 0
    fadd v2.\t, v0.\t, v1.\t
    fsub v3.\t, v0.\t, v1.\t
    NEAR_PUT \e, \two, 2, 0, 0
    NEAR_PUT \e, \two, 3, 1, 1
.endm
.macro REAL_END2 t, e, two
    FAR_GET \e, \two, 0, 0, 1
    FAR_GET \e, \two, 1, 1, 1
    fneg v1.\t, v1.\t
    NEAR_PUT \e, \two, 1, 1, 0
    NEAR_PUT \e, \two, 0, 0, 1
.endm
.macro REAL_REST2 t, e, q, c, two
    UP_GET \t, \e, \q, \c, \two, 0, 1, x16, x6, x11, 0
    TURNED_GET \t, \e, \q, \c, \two, 1, 2, 3
    fadd v4.\t, v0.\t, v2.\t
    fsub v5.\t, v0.\t, v2.\t
    fadd v6.\t, v3.\t, v1.\t
    fsub v7.\t, v3.\t, v1.\t
    UP_PUT \t, \e, \q, \c, \two, 4, 6, x14, x5, x12, 0
    DOWN_PUT \t, \e, \q, \c, \two, 5, 7, x15, x5, x12, 1
.endm

.macro REAL_FIRST3 t, e, two                    // v27: -0.5, sin(120 degrees)
    FAR_GET \e, \two, 0, 0, 0
    FAR_GET \e, \two, 1, 1, 0
    FAR_GET \e, \two, 2, 2, 0
    fadd v3.\t, v1.\t, v2.\t
    fsub v4.\t, v2.\t, v1.\t
    fadd v5.\t, v0.\t, v3.\t
    fmul v4.\t, v4.\t, v27.\e[1]
    fmla v0.\t, v3.\t, v27.\e[0]
    NEAR_PUT \e, \two, 5, 0, 0
    NEAR_PUT \e, \two, 4, 2, 0
    NEAR_PUT \e, \two, 0, 1, 1
.endm
.macro REAL_REST3 t, e, q, c, two
    UP_GET \t, \e, \q, \c, \two, 0, 1, x16, x6, x11, 0
    TURNED_GET \t, \e, \q, \c, \two, 1, 2, 3
    TURNED_GET \t, \e, \q, \c, \two, 2, 4, 5
    fadd v6.\t, v2.\t, v4.\t
    fsub v7.\t, v4.\t, v2.\t
    fadd v16.\t, v3.\t, v5.\t
    fsub v17.\t, v3.\t, v5.\t
    fadd v2.\t, v0.\t, v6.\t
    fadd v3.\t, v1.\t, v16.\t
    fmla v0.\t, v6.\t, v27.\e[0]
    fmla v1.\t, v16.\t, v27.\e[0]
    fmul v17.\t, v17.\t, v27.\e[1]
    fmul v7.\t, v7.\t, v27.\e[1]
    UP_PUT \t, \e, \q, \c, \two, 2, 3, x14, x5, x12, 0
    fadd v2.\t, v0.\t, v17.\t
    fsub v4.\t, v0.\t, v17.\t
    fadd v3.\t, v7.\t, v1.\t
    fsub v5.\t, v7.\t, v1.\t
    UP_PUT \t, \e, \q, \c, \two, 2, 3, x14, x5, x12, 2
    DOWN_PUT \t, \e, \q, \c, \two, 4, 5, x15, x5, x12, 1
.endm

.macro REAL_FIRST4 t, e, two
    FAR_GET \e, \two, 0, 0, 0
    FAR_GET \e, \two, 1, 1, 0
    FAR_GET \e, \two, 2, 2, 0
    FAR_GET \e, \two, 3, 3, 0
    fadd v4.\t, v3.\t, v1.\t
    fsub v5.\t, v3.\t, v1.\t
    fadd v6.\t, v0.\t, v2.\t
    fsub v7.\t, v0.\t, v2.\t
    fadd v0.\t, v6.\t, v4.\t
    fsub v1.\t, v6.\t, v4.\t
.if \two == 3                           // 0, 7, 5, 1 of one block and then of the other
    zip1 v2.\t, v0.\t, v7.\t
    zip1 v3.\t, v5.\t, v1.\t
    zip2 v16.\t, v0.\t, v7.\t
    zip2 v17.\t, v5.\t, v1.\t
.ifc \e, d
    stp q2, q3, [x3]
    stp q16, q17, [x3, #32]
.else
    stp d2, d3, [x3]
    stp d16, d17, [x3, #16]
.endif
.else
    NEAR_PUT \e, \two, 0, 0, 0
    NEAR_PUT \e, \two, 7, 1, 1
    NEAR_PUT \e, \two, 5, 2, 0
    NEAR_PUT \e, \two, 1, 3, 1
.endif
.endm
.macro REAL_END4 t, e, two                      // v27: the square root of a half
    FAR_GET \e, \two, 0, 0, 1
    FAR_GET \e, \two, 1, 1, 1
    FAR_GET \e, \two, 2, 2, 1
    FAR_GET \e, \two, 3, 3, 1
    fadd v4.\t, v1.\t, v3.\t
    fsub v5.\t, v1.\t, v3.\t
    fmul v4.\t, v4.\t, v27.\e[0]
    fmul v5.\t, v5.\t, v27.\e[0]
    fneg v4.\t, v4.\t
    fadd v6.\t, v0.\t, v5.\t
    fsub v7.\t, v0.\t, v5.\t
    fadd v0.\t, v4.\t, v2.\t
    fsub v1.\t, v4.\t, v2.\t
    NEAR_PUT \e, \two, 6, 0, 1
    NEAR_PUT \e, \two, 7, 2, 1
    NEAR_PUT \e, \two, 0, 3, 0
    NEAR_PUT \e, \two, 1, 1, 0
.endm
.macro REAL_REST4 t, e, q, c, two
    UP_GET \t, \e, \q, \c, \two, 0, 1, x16, x6, x11, 0
    TURNED_GET \t, \e, \q, \c, \two, 1, 2, 3
    TURNED_GET \t, \e, \q, \c, \two, 2, 4, 5
    TURNED_GET \t, \e, \q, \c, \two, 3, 6, 7
    fadd v16.\t, v6.\t, v2.\t                  // tr1, tr4
    fsub v17.\t, v6.\t, v2.\t
    fadd v18.\t, v3.\t, v7.\t                  // ti1, ti4
    fsub v19.\t, v3.\t, v7.\t
    fadd v20.\t, v0.\t, v4.\t                  // tr2, tr3
    fsub v21.\t, v0.\t, v4.\t
    fadd v22.\t, v1.\t, v5.\t                  // ti2, ti3
    fsub v23.\t, v1.\t, v5.\t
    fadd v0.\t, v20.\t, v16.\t
    fsub v2.\t, v20.\t, v16.\t
    fadd v1.\t, v18.\t, v22.\t
    fsub v3.\t, v18.\t, v22.\t
    fadd v4.\t, v21.\t, v19.\t
    fsub v6.\t, v21.\t, v19.\t
    fadd v5.\t, v17.\t, v23.\t
    fsub v7.\t, v17.\t, v23.\t
    UP_PUT \t, \e, \q, \c, \two, 0, 1, x14, x5, x12, 0
    DOWN_PUT \t, \e, \q, \c, \two, 6, 7, x15, x5, x12, 1
    UP_PUT \t, \e, \q, \c, \two, 4, 5, x14, x5, x12, 2
    DOWN_PUT \t, \e, \q, \c, \two, 2, 3, x15, x5, x12, 3
.endm

// p = a + b cos72 + c cos144, m = a + b cos144 + c cos72. v26: the cosines, v27: the sines
.macro COSINES5 t, e, p, m, a, b, c
    mov v\p\().16b, v\a\().16b
    mov v\m\().16b, v\a\().16b
    fmla v\p\().\t, v\b\().\t, v26.\e[0]
    fmla v\m\().\t, v\b\().\t, v26.\e[1]
    fmla v\p\().\t, v\c\().\t, v26.\e[1]
    fmla v\m\().\t, v\c\().\t, v26.\e[0]
.endm
// p = a sin72 + b sin144, m = a sin144 - b sin72
.macro SINES5 t, e, p, m, a, b
    fmul v\p\().\t, v\b\().\t, v27.\e[1]
    fmul v\m\().\t, v\b\().\t, v27.\e[0]
    fneg v\m\().\t, v\m\().\t
    fmla v\p\().\t, v\a\().\t, v27.\e[0]
    fmla v\m\().\t, v\a\().\t, v27.\e[1]
.endm

.macro REAL_FIRST5 t, e, two
    FAR_GET \e, \two, 0, 0, 0
    FAR_GET \e, \two, 1, 1, 0
    FAR_GET \e, \two, 2, 2, 0
    FAR_GET \e, \two, 3, 3, 0
    FAR_GET \e, \two, 4, 4, 0
    fadd v5.\t, v4.\t, v1.\t                   // cr2, ci5
    fsub v6.\t, v4.\t, v1.\t
    fadd v7.\t, v3.\t, v2.\t                   // cr3, ci4
    fsub v16.\t, v3.\t, v2.\t
    fadd v1.\t, v0.\t, v5.\t
    fadd v1.\t, v1.\t, v7.\t
    COSINES5 \t, \e, 2, 3, 0, 5, 7
    SINES5 \t, \e, 4, 17, 6, 16
    NEAR_PUT \e, \two, 1, 0, 0
    NEAR_PUT \e, \two, 2, 1, 1
    NEAR_PUT \e, \two, 4, 2, 0
    NEAR_PUT \e, \two, 3, 3, 1
    NEAR_PUT \e, \two, 17, 4, 0
.endm
.macro REAL_REST5 t, e, q, c, two
    UP_GET \t, \e, \q, \c, \two, 0, 1, x16, x6, x11, 0
    TURNED_GET \t, \e, \q, \c, \two, 1, 2, 3
    TURNED_GET \t, \e, \q, \c, \two, 2, 4, 5
    TURNED_GET \t, \e, \q, \c, \two, 3, 6, 7
    TURNED_GET \t, \e, \q, \c, \two, 4, 16, 17
    fadd v18.\t, v2.\t, v16.\t                 // dr2, di5, di2, dr5
    fsub v19.\t, v16.\t, v2.\t
    fadd v20.\t, v3.\t, v17.\t
    fsub v21.\t, v3.\t, v17.\t
    fadd v22.\t, v4.\t, v6.\t                  // dr3, di4, di3, dr4
    fsub v23.\t, v6.\t, v4.\t
    fadd v24.\t, v5.\t, v7.\t
    fsub v25.\t, v5.\t, v7.\t
    fadd v2.\t, v0.\t, v18.\t
    fadd v3.\t, v1.\t, v20.\t
    fadd v2.\t, v2.\t, v22.\t
    fadd v3.\t, v3.\t, v24.\t
    UP_PUT \t, \e, \q, \c, \two, 2, 3, x14, x5, x12, 0
    COSINES5 \t, \e, 2, 4, 0, 18, 22              // tr2, tr3
    COSINES5 \t, \e, 3, 5, 1, 20, 24              // ti2, ti3
    SINES5 \t, \e, 6, 16, 21, 25                  // tr5, tr4
    SINES5 \t, \e, 7, 17, 19, 23                  // ti5, ti4
    fadd v0.\t, v2.\t, v6.\t
    fsub v2.\t, v2.\t, v6.\t
    fadd v1.\t, v7.\t, v3.\t
    fsub v3.\t, v7.\t, v3.\t
    UP_PUT \t, \e, \q, \c, \two, 0, 1, x14, x5, x12, 2
    DOWN_PUT \t, \e, \q, \c, \two, 2, 3, x15, x5, x12, 1
    fadd v0.\t, v4.\t, v16.\t
    fsub v4.\t, v4.\t, v16.\t
    fadd v1.\t, v17.\t, v5.\t
    fsub v5.\t, v17.\t, v5.\t
    UP_PUT \t, \e, \q, \c, \two, 0, 1, x14, x5, x12, 4
    DOWN_PUT \t, \e, \q, \c, \two, 4, 5, x15, x5, x12, 3
.endm

// ---- backward ----

.macro BACK_FIRST2 t, e, two
    NEAR_GET \e, \two, 0, 0, 0
    NEAR_GET \e, \two, 1, 1, 1
    fadd v2.\t, v0.\t, v1.\t
    fsub v3.\t, v0.\t, v1.\t
    FAR_PUT \e, \two, 2, 0, 0
    FAR_PUT \e, \two, 3, 1, 0
.endm
.macro BACK_END2 t, e, two
    NEAR_GET \e, \two, 0, 0, 1
    NEAR_GET \e, \two, 1, 1, 0
    fadd v0.\t, v0.\t, v0.\t
    fadd v1.\t, v1.\t, v1.\t
    fneg v1.\t, v1.\t
    FAR_PUT \e, \two, 0, 0, 1
    FAR_PUT \e, \two, 1, 1, 1
.endm
.macro BACK_REST2 t, e, q, c, two
    UP_GET \t, \e, \q, \c, \two, 0, 1, x14, x5, x12, 0
    DOWN_GET \t, \e, \q, \c, \two, 2, 3, x15, x5, x12, 1
    fadd v4.\t, v0.\t, v2.\t
    fsub v6.\t, v0.\t, v2.\t
    fsub v5.\t, v1.\t, v3.\t
    fadd v7.\t, v1.\t, v3.\t
    UP_PUT \t, \e, \q, \c, \two, 4, 5, x16, x6, x11, 0
    TURNED_PUT \t, \e, \q, \c, \two, 1, 6, 7
.endm

.macro BACK_FIRST3 t, e, two
    NEAR_GET \e, \two, 0, 0, 0
    NEAR_GET \e, \two, 1, 1, 1
    NEAR_GET \e, \two, 2, 2, 0
    fadd v1.\t, v1.\t, v1.\t
    fadd v2.\t, v2.\t, v2.\t
    fadd v3.\t, v0.\t, v1.\t
    fmul v2.\t, v2.\t, v27.\e[1]
    fmla v0.\t, v1.\t, v27.\e[0]
    fadd v4.\t, v0.\t, v2.\t
    fsub v5.\t, v0.\t, v2.\t
    FAR_PUT \e, \two, 3, 0, 0
    FAR_PUT \e, \two, 4, 2, 0
    FAR_PUT \e, \two, 5, 1, 0
.endm
.macro BACK_REST3 t, e, q, c, two
    UP_GET \t, \e, \q, \c, \two, 0, 1, x14, x5, x12, 0
    UP_GET \t, \e, \q, \c, \two, 2, 3, x14, x5, x12, 2
    DOWN_GET \t, \e, \q, \c, \two, 4, 5, x15, x5, x12, 1
    fadd v6.\t, v2.\t, v4.\t                   // tr2, cr3
    fsub v7.\t, v2.\t, v4.\t
    fsub v16.\t, v3.\t, v5.\t                  // ti2, ci3
    fadd v17.\t, v3.\t, v5.\t
    fadd v2.\t, v0.\t, v6.\t
    fadd v3.\t, v1.\t, v16.\t
    fmla v0.\t, v6.\t, v27.\e[0]
    fmla v1.\t, v16.\t, v27.\e[0]
    fmul v7.\t, v7.\t, v27.\e[1]
    fmul v17.\t, v17.\t, v27.\e[1]
    UP_PUT \t, \e, \q, \c, \two, 2, 3, x16, x6, x11, 0
    fadd v4.\t, v0.\t, v17.\t                  // dr3, dr2
    fsub v2.\t, v0.\t, v17.\t
    fadd v3.\t, v1.\t, v7.\t                   // di2, di3
    fsub v5.\t, v1.\t, v7.\t
    TURNED_PUT \t, \e, \q, \c, \two, 1, 2, 3
    TURNED_PUT \t, \e, \q, \c, \two, 2, 4, 5
.endm

.macro BACK_FIRST4 t, e, two
.if \two == 3
.ifc \e, d
    ldp q4, q5, [x2]
    ldp q6, q7, [x2, #32]
.else
    ldp d4, d5, [x2]
    ldp d6, d7, [x2, #16]
.endif
    zip1 v0.\t, v4.\t, v6.\t
    zip2 v1.\t, v4.\t, v6.\t
    zip1 v2.\t, v5.\t, v7.\t
    zip2 v3.\t, v5.\t, v7.\t
.else
    NEAR_GET \e, \two, 0, 0, 0
    NEAR_GET \e, \two, 1, 1, 1
    NEAR_GET \e, \two, 2, 2, 0
    NEAR_GET \e, \two, 3, 3, 1
.endif
    fadd v4.\t, v0.\t, v3.\t                   // tr2, tr1
    fsub v5.\t, v0.\t, v3.\t
    fadd v1.\t, v1.\t, v1.\t
    fadd v2.\t, v2.\t, v2.\t
    fadd v0.\t, v4.\t, v1.\t
    fsub v3.\t, v4.\t, v1.\t
    fadd v6.\t, v5.\t, v2.\t
    fsub v7.\t, v5.\t, v2.\t
    FAR_PUT \e, \two, 0, 0, 0
    FAR_PUT \e, \two, 7, 1, 0
    FAR_PUT \e, \two, 3, 2, 0
    FAR_PUT \e, \two, 6, 3, 0
.endm
.macro BACK_END4 t, e, two                      // v27: the square root of 2
    NEAR_GET \e, \two, 0, 0, 1
    NEAR_GET \e, \two, 1, 1, 0
    NEAR_GET \e, \two, 2, 2, 1
    NEAR_GET \e, \two, 3, 3, 0
    fadd v4.\t, v3.\t, v1.\t                   // ti1, ti2
    fsub v5.\t, v3.\t, v1.\t
    fadd v6.\t, v0.\t, v2.\t                   // tr2, tr1
    fsub v7.\t, v0.\t, v2.\t
    fadd v6.\t, v6.\t, v6.\t
    fadd v5.\t, v5.\t, v5.\t
    fsub v0.\t, v7.\t, v4.\t
    fadd v1.\t, v7.\t, v4.\t
    fmul v0.\t, v0.\t, v27.\e[0]
    fmul v1.\t, v1.\t, v27.\e[0]
    fneg v1.\t, v1.\t
    FAR_PUT \e, \two, 6, 0, 1
    FAR_PUT \e, \two, 0, 1, 1
    FAR_PUT \e, \two, 5, 2, 1
    FAR_PUT \e, \two, 1, 3, 1
.endm
.macro BACK_REST4 t, e, q, c, two
    UP_GET \t, \e, \q, \c, \two, 0, 1, x14, x5, x12, 0
    DOWN_GET \t, \e, \q, \c, \two, 2, 3, x15, x5, x12, 1
    UP_GET \t, \e, \q, \c, \two, 4, 5, x14, x5, x12, 2
    DOWN_GET \t, \e, \q, \c, \two, 6, 7, x15, x5, x12, 3
    fadd v16.\t, v0.\t, v6.\t                  // tr2, tr1
    fsub v17.\t, v0.\t, v6.\t
    fadd v18.\t, v1.\t, v7.\t                  // ti1, ti2
    fsub v19.\t, v1.\t, v7.\t
    fadd v20.\t, v5.\t, v3.\t                  // tr4, ti3
    fsub v21.\t, v5.\t, v3.\t
    fadd v22.\t, v4.\t, v2.\t                  // tr3, ti4
    fsub v23.\t, v4.\t, v2.\t
    fadd v0.\t, v16.\t, v22.\t
    fsub v4.\t, v16.\t, v22.\t
    fadd v1.\t, v19.\t, v21.\t
    fsub v5.\t, v19.\t, v21.\t
    fadd v6.\t, v17.\t, v20.\t                 // cr4, cr2
    fsub v2.\t, v17.\t, v20.\t
    fadd v3.\t, v18.\t, v23.\t                 // ci2, ci4
    fsub v7.\t, v18.\t, v23.\t
    UP_PUT \t, \e, \q, \c, \two, 0, 1, x16, x6, x11, 0
    TURNED_PUT \t, \e, \q, \c, \two, 1, 2, 3
    TURNED_PUT \t, \e, \q, \c, \two, 2, 4, 5
    TURNED_PUT \t, \e, \q, \c, \two, 3, 6, 7
.endm

.macro BACK_FIRST5 t, e, two
    NEAR_GET \e, \two, 0, 0, 0
    NEAR_GET \e, \two, 1, 1, 1
    NEAR_GET \e, \two, 2, 2, 0
    NEAR_GET \e, \two, 3, 3, 1
    NEAR_GET \e, \two, 4, 4, 0
    fadd v1.\t, v1.\t, v1.\t                   // tr2
    fadd v2.\t, v2.\t, v2.\t                   // ti5
    fadd v3.\t, v3.\t, v3.\t                   // tr3
    fadd v4.\t, v4.\t, v4.\t                   // ti4
    fadd v5.\t, v0.\t, v1.\t
    fadd v5.\t, v5.\t, v3.\t
    COSINES5 \t, \e, 6, 7, 0, 1, 3
    SINES5 \t, \e, 16, 17, 2, 4
    fadd v18.\t, v6.\t, v16.\t
    fsub v19.\t, v6.\t, v16.\t
    fadd v20.\t, v7.\t, v17.\t
    fsub v21.\t, v7.\t, v17.\t
    FAR_PUT \e, \two, 5, 0, 0
    FAR_PUT \e, \two, 19, 1, 0
    FAR_PUT \e, \two, 21, 2, 0
    FAR_PUT \e, \two, 20, 3, 0
    FAR_PUT \e, \two, 18, 4, 0
.endm
.macro BACK_REST5 t, e, q, c, two
    UP_GET \t, \e, \q, \c, \two, 0, 1, x14, x5, x12, 0
    DOWN_GET \t, \e, \q, \c, \two, 2, 3, x15, x5, x12, 1
    UP_GET \t, \e, \q, \c, \two, 4, 5, x14, x5, x12, 2
    DOWN_GET \t, \e, \q, \c, \two, 6, 7, x15, x5, x12, 3
    UP_GET \t, \e, \q, \c, \two, 16, 17, x14, x5, x12, 4
    fadd v18.\t, v4.\t, v2.\t                  // tr2, tr5
    fsub v19.\t, v4.\t, v2.\t
    fadd v20.\t, v5.\t, v3.\t                  // ti5, ti2
    fsub v21.\t, v5.\t, v3.\t
    fadd v22.\t, v16.\t, v6.\t                 // tr3, tr4
    fsub v23.\t, v16.\t, v6.\t
    fadd v24.\t, v17.\t, v7.\t                 // ti4, ti3
    fsub v25.\t, v17.\t, v7.\t
    fadd v2.\t, v0.\t, v18.\t
    fadd v3.\t, v1.\t, v21.\t
    fadd v2.\t, v2.\t, v22.\t
    fadd v3.\t, v3.\t, v25.\t
    UP_PUT \t, \e, \q, \c, \two, 2, 3, x16, x6, x11, 0
    COSINES5 \t, \e, 2, 4, 0, 18, 22              // cr2, cr3
    COSINES5 \t, \e, 3, 5, 1, 21, 25              // ci2, ci3
    SINES5 \t, \e, 6, 16, 19, 23                  // cr5, cr4
    SINES5 \t, \e, 7, 17, 20, 24                  // ci5, ci4
    fsub v18.\t, v2.\t, v7.\t                  // 2
    fadd v19.\t, v3.\t, v6.\t
    fsub v20.\t, v4.\t, v17.\t                 // 3
    fadd v21.\t, v5.\t, v16.\t
    fadd v22.\t, v4.\t, v17.\t                 // 4
    fsub v23.\t, v5.\t, v16.\t
    fadd v24.\t, v2.\t, v7.\t                  // 5
    fsub v25.\t, v3.\t, v6.\t
    TURNED_PUT \t, \e, \q, \c, \two, 1, 18, 19
    TURNED_PUT \t, \e, \q, \c, \two, 2, 20, 21
    TURNED_PUT \t, \e, \q, \c, \two, 3, 22, 23
    TURNED_PUT \t, \e, \q, \c, \two, 4, 24, 25
.endm

// pk_f_<way><radix>_<kind>(ido, l1, in, out, twiddles); way: real, forward, or back
.macro REAL_PASS way, WAY, radix, name, t, e, q, c, shift
    .globl _pk_f_\way\radix\()_\name
    .p2align 4
_pk_f_\way\radix\()_\name:
    adrp x9, Lfft_numbers@PAGE
    add x9, x9, Lfft_numbers@PAGEOFF
.if \radix == 3
    NUMBERS \q, \c, 27, 0
.elseif \radix == 4
    NUMBERS \q, \c, 27, 6
.ifc \way, back
    fadd v27.\t, v27.\t, v27.\t
.endif
.elseif \radix == 5
    NUMBERS \q, \c, 26, 1
    NUMBERS \q, \c, 27, 2
.endif
    lsl x5, x0, #\shift
    mul x6, x5, x1
    add x12, x5, x5, lsl #1
    add x11, x6, x6, lsl #1
    sub x13, x5, #\c / 2
    mov x9, #\radix
    mul x7, x5, x9
    add x14, x2, #\c / 2                        // for the loop over complex numbers
    add x15, x2, x5
    sub x15, x15, #3 * \c / 2
    add x16, x3, #\c / 2
.ifc \way, real
    add x14, x3, #\c / 2
    add x15, x3, x5
    sub x15, x15, #3 * \c / 2
    add x16, x2, #\c / 2
.endif
    mov x17, x1
    cmp x0, #1
    b.ne 1f
0:  subs x1, x1, #2                             // runs of one number: that is all
    b.lt 3f
    \WAY\()_FIRST\radix \t, \e, 3
.ifc \way, real
    add x2, x2, x5, lsl #1
    add x3, x3, x7, lsl #1
.else
    add x2, x2, x7, lsl #1
    add x3, x3, x5, lsl #1
.endif
    b 0b
1:  subs x1, x1, #2                             // what is real, of two blocks
    b.lt 3f
    \WAY\()_FIRST\radix \t, \e, 1
.if (\radix & 1) == 0
    tbnz x0, #0, 2f
    \WAY\()_END\radix \t, \e, 1
2:
.endif
.ifc \way, real
    add x2, x2, x5, lsl #1
    add x3, x3, x7, lsl #1
.else
    add x2, x2, x7, lsl #1
    add x3, x3, x5, lsl #1
.endif
    b 1b
3:  tbz x1, #0, 4f
    \WAY\()_FIRST\radix \t, \e, 0
.if (\radix & 1) == 0
    tbnz x0, #0, 4f
    \WAY\()_END\radix \t, \e, 0
.endif
4:  cmp x0, #2
    b.le 9f
    sub x8, x0, #1                              // how many complex numbers a block has
    lsr x8, x8, #1
    tbz x8, #0, 8f
    mov x1, x14                                 // the last one, where they are odd: that of two blocks together
    mov x2, x15
    mov x3, x16
    lsr x8, x8, #1
    lsl x13, x8, #\shift + 2
    add x14, x14, x13
    sub x15, x15, x13
    add x16, x16, x13
    mov x10, #\radix - 1
    madd x10, x13, x10, x4
    subs x13, x17, #2
    b.lt 6f
5:  \WAY\()_REST\radix \t, \e, \q, \c, 2
    add x14, x14, x7, lsl #1
    add x15, x15, x7, lsl #1
    add x16, x16, x5, lsl #1
    subs x13, x13, #2
    b.ge 5b
6:  tbz x13, #0, 7f
    \WAY\()_REST\radix \t, \e, \q, \c, 0
7:  mov x14, x1
    mov x15, x2
    mov x16, x3
8:  cmp x0, #5
    b.lt 9f
1:  mov x10, x4                                 // the others, two at a time
    sub x8, x0, #1
    lsr x8, x8, #2
    mov x1, x14
    mov x2, x15
    mov x3, x16
2:  \WAY\()_REST\radix \t, \e, \q, \c, 1
    add x14, x14, #2 * \c
    sub x15, x15, #2 * \c
    add x16, x16, #2 * \c
    add x10, x10, #(\radix - 1) * 2 * \c
    subs x8, x8, #1
    b.ne 2b
    add x14, x1, x7
    add x15, x2, x7
    add x16, x3, x5
    subs x17, x17, #1
    b.ne 1b
9:  ret
.endm

.irp radix, 2, 3, 4, 5
    REAL_PASS real, REAL, \radix, f64, 2d, d, q, 16, 3
    REAL_PASS real, REAL, \radix, f32, 2s, s, d, 8, 2
    REAL_PASS back, BACK, \radix, f64, 2d, d, q, 16, 3
    REAL_PASS back, BACK, \radix, f32, 2s, s, d, 8, 2
.endr

// pk_f_real_pass(ido, l1, in, out, twiddles, which): four to a radix: backward and forward, doubles and floats
    .globl _pk_f_real_pass
    .p2align 4
_pk_f_real_pass:
    adr x9, Lfft_real_passes
    ldrsw x10, [x9, x5, lsl #2]
    add x9, x9, x10
    br x9
    .p2align 2
Lfft_real_passes:
.irp radix, 2, 3, 4, 5
    .long _pk_f_back\radix\()_f64 - Lfft_real_passes
    .long _pk_f_real\radix\()_f64 - Lfft_real_passes
    .long _pk_f_back\radix\()_f32 - Lfft_real_passes
    .long _pk_f_real\radix\()_f32 - Lfft_real_passes
.endr
