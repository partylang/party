// The loops of numpy.random's distributions, for _draws.py. Every number comes out as NumPy's C makes it: the same
// draws in the same order, the same roundings (its compiler rounds a * b + c once in places), the same library functions.
//
// Draws are taken from a stream, which fetches up to 256 at once and gives back what is left at the end:
//
//     +0  the next draw          +32 tables, normal        +64 -> the legacy normal number kept back
//     +8  the end of them        +40 tables, exponential   +72 not 0: the legacy ways
//     +16 numbers to make after  +48 the generator's loop  +80 the state as it was before they were fetched
//         this call              +56 not 0: MT19937        +88 the bytes of a state
//     +24 the generator's state  +96 its loop for 32-bit draws          +104 not 0: MT19937's words were made anew since
//     +1024 the draws, as 64 bits                          +3072 the same draws, as floats from 0 up to 1
//
// In a loop: x19 the stream, x20 and x21 its next draw and their end, x22 to, x23 how many, x24 and x25 the tables,
// x26 what follows from the parameters. All of those and d8 to d15 are put back.
    .text

.macro D_BEGIN                          // (x0 stream, x1 to, x2 how many, x3 parameters); 56 bytes free from sp + 168 on
    stp x29, x30, [sp, #-224]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    mov x19, x0
    mov x22, x1
    mov x23, x2
    mov x26, x3
    ldp x20, x21, [x0]
    ldp x24, x25, [x0, #32]
.endm
.macro D_END
    str x20, [x19]
    ldp d14, d15, [sp, #144]
    ldp d12, d13, [sp, #128]
    ldp d10, d11, [sp, #112]
    ldp d8, d9, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #224
    ret
.endm
.macro D_ANY                            // sees to it that there is a draw; nothing is lost but x16, x17 and the flags
    cmp x20, x21
    b.ne 99f
    bl Ld_more
99:
.endm
.macro D_EVEN d                         // a float from 0 up to 1
    D_ANY
    ldr \d, [x20, #2048]
    add x20, x20, #8
.endm
.macro D_NORMAL                         // -> d0, a standard normal number; x0 to x18 and v0 to v7 lost
    D_ANY
    ldr x9, [x20], #8
    and x10, x9, #255
    ubfx x11, x9, #9, #52
    add x13, x24, #2048
    ldr x12, [x24, x10, lsl #3]
    ldr d1, [x13, x10, lsl #3]
    ucvtf d0, x11
    fmul d0, d0, d1
    fneg d1, d0
    tst x9, #0x100
    fcsel d0, d1, d0, ne
    cmp x11, x12
    b.lo 98f
    bl Ld_normal_far
98:
.endm
.macro D_EXPONENTIAL                    // -> d0, a standard exponential number
    D_ANY
    ldr x9, [x20], #8
    ubfx x10, x9, #3, #8
    lsr x11, x9, #11
    add x13, x25, #2048
    ldr x12, [x25, x10, lsl #3]
    ldr d1, [x13, x10, lsl #3]
    ucvtf d0, x11
    fmul d0, d0, d1
    cmp x11, x12
    b.lo 98f
    bl Ld_exponential_far
98:
.endm

    .p2align 3
Lk_0331:    .double 0.0331
Lk_043:     .double 0.43
Lk_007:     .double 0.07
Lk_0013:    .double 0.013
Lk_fifth:   .double 0.2
Lk_twelfth: .double 0.08333333333333333, 360.0, 0.9189385332046728
Lk_philox:  .quad 0xd2e7470ee14c6c93, 0xca5a826395121157
Lk_2195:    .double 2.195, 4.6, 15.3, 20.5, 0.134
Lk_ratios:  .double 1.7155277699214135, 0.8989161620588988
Lk_34:      .double 3.4
Lk_11328:   .double 1.1328
Lk_11239:   .double 1.1239
Lk_253:     .double 2.53, 0.931
Lk_002483:  .double 0.02483, 0.059
Lk_36224:   .double 3.6224
Lk_09277:   .double 0.9277
Lk_logpi:   .double 0.91893853320467265 // half the logarithm of 2 pi, as half of 1.8378770664093453
Lk_pi:      .double 3.141592653589793
Lk_2pi:     .double 6.283185307179586
Lk_4pi:     .double 12.566370614359172
Lk_sixth:   .double 0.16666666666666666
Lk_166320:  .double 166320.0
Lk_13860:   .double 13860.0, 13680.0    // the second is the legacy stream's: an old slip it has to keep
Lk_tail:    .double 462.0, 132.0, 99.0, 140.0
Lk_series:  .double -1.39243221690590e+00, 1.796443723688307e-01, -2.955065359477124e-02, 6.410256410256410e-03, -1.917526917526918e-03
            .double 8.417508417508418e-04, -5.952380952380952e-04, 7.936507936507937e-04, -2.777777777777778e-03, 8.333333333333333e-02

// Fetches draws when there are none: as many as are sure to be wanted and a few more, 256 at most
    .p2align 4
Ld_more:
    stp x29, x30, [sp, #-288]!
    mov x29, sp
    stp x0, x1, [sp, #16]
    stp x2, x3, [sp, #32]
    stp x4, x5, [sp, #48]
    stp x6, x7, [sp, #64]
    stp x8, x9, [sp, #80]
    stp x10, x11, [sp, #96]
    stp x12, x13, [sp, #112]
    stp x14, x15, [sp, #128]
    stp q0, q1, [sp, #144]
    stp q2, q3, [sp, #176]
    stp q4, q5, [sp, #208]
    stp q6, q7, [sp, #240]
    mov x0, x19
    mov x1, x23
    bl _pk_d_fetch
    ldp x20, x21, [x19]
    ldp q6, q7, [sp, #240]
    ldp q4, q5, [sp, #208]
    ldp q2, q3, [sp, #176]
    ldp q0, q1, [sp, #144]
    ldp x14, x15, [sp, #128]
    ldp x12, x13, [sp, #112]
    ldp x10, x11, [sp, #96]
    ldp x8, x9, [sp, #80]
    ldp x6, x7, [sp, #64]
    ldp x4, x5, [sp, #48]
    ldp x2, x3, [sp, #32]
    ldp x0, x1, [sp, #16]
    ldp x29, x30, [sp], #288
    ret

// pk_d_fetch(x0 stream, x1 how many numbers are still to be made in this call): the stream is empty, and is filled
    .globl _pk_d_fetch
    .p2align 4
_pk_d_fetch:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    mov x19, x0
    ldr x9, [x0, #16]
    add x9, x9, x1
    mov x10, #126
    cmp x9, x10
    csel x9, x9, x10, lo
    lsl x9, x9, #1
    add x20, x9, #2
    ldr x1, [x0, #24]
    ldr x9, [x0, #56]
    cbz x9, 11f
    ldr x10, [x1, #24]                  // MT19937: as many as its 624 words still give, and then the place is all there
    mov x11, #624                       // is to give back
    sub x11, x11, x10
    lsr x11, x11, #1
    cmp x20, x11
    csel x20, x20, x11, lo
    str xzr, [x0, #104]
    cbnz x20, 12f
    mov x20, #64                        // none: they are made anew, and the old ones are kept
    mov x11, #1
    str x11, [x0, #104]
11: ldr x2, [x0, #88]
    ldr x0, [x0, #80]
    bl _memcpy
12:
    ldr x9, [x19, #48]
    ldr x0, [x19, #24]
    add x1, x19, #1024
    mov x2, x20
    blr x9
    add x1, x19, #1024
    add x3, x1, x20, lsl #3
    stp x1, x3, [x19]
    add x2, x1, #2048
    ldr x9, [x19, #56]
    cbnz x9, 2f
1:  ldp q0, q1, [x1], #32               // the upper 53 bits
    ushr v0.2d, v0.2d, #11
    ushr v1.2d, v1.2d, #11
    ucvtf v0.2d, v0.2d, #53
    ucvtf v1.2d, v1.2d, #53
    stp q0, q1, [x2], #32
    cmp x1, x3
    b.lo 1b
    b 3f
2:  mov x9, #0x3ffffff                  // MT19937: 27 bits of the upper half, then 26 of the lower
    dup v3.2d, x9
21: ldr q0, [x1], #16
    ushr v1.2d, v0.2d, #37
    ushr v0.2d, v0.2d, #6
    and v0.16b, v0.16b, v3.16b
    shl v1.2d, v1.2d, #26
    orr v0.16b, v0.16b, v1.16b
    ucvtf v0.2d, v0.2d, #53
    str q0, [x2], #16
    cmp x1, x3
    b.lo 21b
3:  ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// Where the ziggurats are not done with one draw. x9 to x12 and d0 are as the macros leave them
    .p2align 4
Ld_normal_far:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x27, x28, [sp, #16]
    stp d8, d9, [sp, #32]
    str d10, [sp, #48]
1:  mov x27, x11
    fmov d8, d0
    cbz x10, 5f
    add x12, x24, #4096
    add x12, x12, x10, lsl #3
    ldp d9, d10, [x12, #-8]
    fsub d9, d9, d10
    D_EVEN d1
    fmadd d9, d9, d1, d10
    fmov d1, #-0.5
    fmul d1, d1, d0
    fmul d0, d1, d0
    bl _exp
    fcmp d9, d0
    b.mi 7f
    D_ANY                               // not under the curve: from the beginning
    ldr x9, [x20], #8
    and x10, x9, #255
    ubfx x11, x9, #9, #52
    add x13, x24, #2048
    ldr x12, [x24, x10, lsl #3]
    ldr d1, [x13, x10, lsl #3]
    ucvtf d0, x11
    fmul d0, d0, d1
    fneg d1, d0
    tst x9, #0x100
    fcsel d0, d1, d0, ne
    cmp x11, x12
    b.hs 1b
    b 8f
5:  D_EVEN d0                           // the tail
    fneg d0, d0
    bl _log1p
    ldr d1, [x24, #6152]
    fnmul d8, d0, d1
    D_EVEN d0
    fneg d0, d0
    bl _log1p
    fneg d0, d0
    fadd d0, d0, d0
    fmul d1, d8, d8
    fcmp d0, d1
    b.le 5b
    ldr d1, [x24, #6144]
    fadd d0, d1, d8
    fneg d1, d0
    tst x27, #0x100
    fcsel d8, d1, d0, ne
7:  fmov d0, d8
8:  ldr d10, [sp, #48]
    ldp d8, d9, [sp, #32]
    ldp x27, x28, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

    .p2align 4
Ld_exponential_far:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp d8, d9, [sp, #16]
    str d10, [sp, #32]
1:  fmov d8, d0
    cbz x10, 5f
    add x12, x25, #4096
    add x12, x12, x10, lsl #3
    ldp d9, d10, [x12, #-8]
    fsub d9, d9, d10
    D_EVEN d1
    fmadd d9, d9, d1, d10
    fneg d0, d0
    bl _exp
    fcmp d9, d0
    b.mi 7f
    D_ANY
    ldr x9, [x20], #8
    ubfx x10, x9, #3, #8
    lsr x11, x9, #11
    add x13, x25, #2048
    ldr x12, [x25, x10, lsl #3]
    ldr d1, [x13, x10, lsl #3]
    ucvtf d0, x11
    fmul d0, d0, d1
    cmp x11, x12
    b.hs 1b
    b 8f
5:  D_EVEN d0
    fneg d0, d0
    bl _log1p
    ldr d1, [x25, #6144]
    fsub d8, d1, d0
7:  fmov d0, d8
8:  ldr d10, [sp, #32]
    ldp d8, d9, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// The legacy normal number: the polar method makes two, and one is kept for the next call
    .p2align 4
Ld_gauss:
    ldr x9, [x19, #64]
    ldr x10, [x9]
    cbz x10, 1f
    ldr d0, [x9, #8]
    stp xzr, xzr, [x9]
    ret
1:  stp x29, x30, [sp, #-48]!
    mov x29, sp
    fmov d4, #2.0
    fmov d5, #1.0
2:  D_EVEN d0
    D_EVEN d1
    fnmsub d0, d0, d4, d5
    fnmsub d1, d1, d4, d5
    fmul d2, d1, d1
    fmadd d2, d0, d0, d2
    fcmp d2, d5
    b.ge 2b
    fcmp d2, #0.0
    b.eq 2b
    stp d0, d1, [sp, #16]
    str d2, [sp, #32]
    fmov d0, d2
    bl _log
    fmov d1, #-2.0
    ldr d2, [sp, #32]
    fmul d0, d0, d1
    fdiv d0, d0, d2
    fsqrt d0, d0
    ldp d1, d2, [sp, #16]
    fmul d1, d0, d1
    fmul d0, d0, d2
    ldr x9, [x19, #64]
    mov x10, #1
    str x10, [x9]
    str d1, [x9, #8]
    ldp x29, x30, [sp], #48
    ret

// One number of a kind each, for the loops of this file: x0 -> [shape][which of these][b][c] -> d0
.macro D_GAMMA name, old                // Marsaglia and Tsang, for shapes above 1
    .globl _pk_d_in_\name
    .p2align 4
_pk_d_in_\name:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    str x0, [sp, #16]
1:
    .if \old
    bl Ld_gauss
    .else
    D_NORMAL
    .endif
    ldr x0, [sp, #16]
    ldp d4, d5, [x0, #16]
    fmov d6, #1.0
    fmadd d1, d5, d0, d6
    fcmp d1, #0.0
    b.ls 1b
    fmul d2, d1, d1
    fmul d1, d2, d1                     // v
    D_EVEN d3
    fmul d2, d0, d0
    ldr d7, Lk_0331
    fmul d7, d7, d2
    fmsub d7, d7, d2, d6
    fcmp d3, d7
    b.pl 2f
    fmul d0, d4, d1
    ldp x29, x30, [sp], #64
    ret
2:  stp d0, d1, [sp, #24]
    fmov d0, d3
    bl _log
    str d0, [sp, #40]
    ldr d0, [sp, #32]
    bl _log
    ldr x0, [sp, #16]
    ldr d4, [x0, #16]
    ldp d3, d1, [sp, #24]
    ldr d7, [sp, #40]
    fmov d6, #1.0
    fmov d5, #0.5
    fsub d2, d6, d1
    fadd d2, d2, d0
    fmul d2, d4, d2
    fmul d5, d5, d3
    fmadd d2, d5, d3, d2
    fcmp d7, d2
    b.pl 1b
    fmul d0, d4, d1
    ldp x29, x30, [sp], #64
    ret
.endm
    D_GAMMA gamma, 0
    D_GAMMA old_gamma, 1

.macro D_SMALL_GAMMA name, old          // Ahrens and Dieter, for shapes below 1. [shape][][1 - shape][1 / shape]
    .globl _pk_d_in_\name
    .p2align 4
_pk_d_in_\name:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    str x0, [sp, #16]
1:  D_EVEN d0
    str d0, [sp, #24]
    .if \old
    D_EVEN d1
    fmov d0, #1.0
    fsub d0, d0, d1
    bl _log
    fneg d0, d0
    .else
    D_EXPONENTIAL
    .endif
    str d0, [sp, #32]
    ldr x0, [sp, #16]
    ldr d0, [sp, #24]
    ldp d2, d1, [x0, #16]
    fcmp d0, d2
    b.hi 2f
    bl _pow
    ldr d1, [sp, #32]
    fcmp d0, d1
    b.hi 1b
    ldp x29, x30, [sp], #48
    ret
2:  fmov d3, #1.0
    fsub d0, d3, d0
    ldr d4, [x0]
    fdiv d0, d0, d4
    bl _log
    fneg d0, d0
    str d0, [sp, #40]
    ldr x0, [sp, #16]
    ldr d4, [x0]
    ldp d2, d1, [x0, #16]
    fmadd d0, d4, d0, d2
    bl _pow
    ldp d1, d2, [sp, #32]
    fadd d1, d1, d2
    fcmp d0, d1
    b.hi 1b
    ldp x29, x30, [sp], #48
    ret
.endm
    D_SMALL_GAMMA small_gamma, 0
    D_SMALL_GAMMA old_small_gamma, 1

    .globl _pk_d_in_normal
    .p2align 4
_pk_d_in_normal:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    D_NORMAL
    ldp x29, x30, [sp], #16
    ret
    .globl _pk_d_in_old_normal
_pk_d_in_old_normal:
    b Ld_gauss
    .globl _pk_d_in_exponential
    .p2align 4
_pk_d_in_exponential:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    D_EXPONENTIAL
    ldp x29, x30, [sp], #16
    ret
    .globl _pk_d_in_old_exponential
    .p2align 4
_pk_d_in_old_exponential:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    D_EVEN d1
    fmov d0, #1.0
    fsub d0, d0, d1
    bl _log
    fneg d0, d0
    ldp x29, x30, [sp], #16
    ret
    .globl _pk_d_in_even
    .p2align 4
_pk_d_in_even:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    D_EVEN d0
    ldp x29, x30, [sp], #16
    ret
    .globl _pk_d_in_zero
_pk_d_in_zero:
    movi d0, #0
    ret

// pk_d_fill(x0 stream, x1 to, x2 how many, x3 -> the kind of number, x4 to, x5 -> another kind or 0, x6 to, x7 -> a third
// or 0): one of the first kind, one of the second and one of the third, in turn
    .globl _pk_d_fill
    .p2align 4
_pk_d_fill:
    D_BEGIN
    mov x27, x4
    mov x28, x5
    stp x6, x7, [sp, #168]
    cbz x23, 9f
    cbz x5, 2f
1:  mov x0, x26
    ldr x9, [x26, #8]
    blr x9
    str d0, [x22], #8
    mov x0, x28
    ldr x9, [x28, #8]
    blr x9
    str d0, [x27], #8
    ldp x9, x0, [sp, #168]
    cbz x0, 11f
    ldr x9, [x0, #8]
    blr x9
    ldr x9, [sp, #168]
    str d0, [x9], #8
    str x9, [sp, #168]
11: subs x23, x23, #1
    b.ne 1b
    b 9f
2:  ldr x9, [x26, #8]
    mov x0, x26
    blr x9
    str d0, [x22], #8
    subs x23, x23, #1
    b.ne 2b
9:  D_END

// pk_d_gammas(x0 stream, x1 to, x2 how many, x3 -> their shapes, x4 what those are divided by as a shift: 1 for degrees of
// freedom): gamma numbers, each of its own shape
    .globl _pk_d_gammas
    .p2align 4
_pk_d_gammas:
    D_BEGIN
    mov x27, x4
    ldr x28, [x0, #72]
    cbz x23, 9f
1:  ldr d0, [x26], #8
    cbz x27, 2f
    fmov d1, #0.5
    fmul d0, d0, d1
2:  fmov d1, #1.0
    add x0, sp, #176
    fcmp d0, d1
    b.eq 5f
    b.mi 4f
    fmov d2, #3.0
    fdiv d2, d1, d2
    fsub d2, d0, d2
    fmov d3, #9.0
    fmul d3, d3, d2
    fsqrt d3, d3
    fdiv d3, d1, d3
    stp d2, d3, [x0, #16]
    cbnz x28, 3f
    bl _pk_d_in_gamma
    b 8f
3:  bl _pk_d_in_old_gamma
    b 8f
4:  fcmp d0, #0.0
    b.eq 8f
    str d0, [x0]
    fsub d2, d1, d0
    fdiv d3, d1, d0
    stp d2, d3, [x0, #16]
    cbnz x28, 41f
    bl _pk_d_in_small_gamma
    b 8f
41: bl _pk_d_in_old_small_gamma
    b 8f
5:  cbnz x28, 51f
    bl _pk_d_in_exponential
    b 8f
51: bl _pk_d_in_old_exponential
8:  str d0, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_turns(x0 stream, x1 to, x2 how many, x3 -> as many kinds, 32 bytes each): one number of each
    .globl _pk_d_turns
    .p2align 4
_pk_d_turns:
    D_BEGIN
    cbz x23, 9f
1:  ldr x9, [x26, #8]
    mov x0, x26
    blr x9
    str d0, [x22], #8
    add x26, x26, #32
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// Ld_loggam(d0): the logarithm of gamma, as NumPy's rejections have it: Stirling's series from 7 on
    .p2align 4
Ld_loggam:
    fmov d1, #1.0
    fmov d2, #2.0
    fcmp d0, d1
    fccmp d0, d2, #4, ne
    b.ne 1f
    movi d0, #0
    ret
1:  stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x27, x28, [sp, #16]
    stp d8, d9, [sp, #32]
    mov x27, #0
    fmov d3, #7.0
    fcmp d0, d3
    b.pl 2f
    fsub d3, d3, d0
    fcvtzs x27, d3
    ucvtf d3, x27
    fadd d0, d0, d3
2:  fmov d8, d0                         // x0
    fdiv d1, d1, d0
    fmul d1, d1, d1
    adr x9, Lk_series
    ldr d2, [x9], #8
    mov x10, #9
3:  ldr d3, [x9], #8
    fmul d2, d2, d1
    fadd d2, d2, d3
    subs x10, x10, #1
    b.ne 3b
    fdiv d2, d2, d0
    ldr d3, Lk_logpi
    fadd d9, d2, d3
    bl _log
    fmov d1, #0.5
    fsub d1, d8, d1
    fmadd d0, d1, d0, d9
    fsub d9, d0, d8
    cbz x27, 5f
4:  fmov d0, #1.0
    fsub d8, d8, d0
    fmov d0, d8
    bl _log
    fsub d9, d9, d0
    subs x27, x27, #1
    b.ne 4b
5:  fmov d0, d9
    ldp d8, d9, [sp, #32]
    ldp x27, x28, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// The poisson numbers, one at a time for the loops after them: -> x0.
// Ld_ptrs(x0 -> [lam][log lam][b][2 a][log of 1 / alpha][vr][whether the two logarithms are there]): from 10 on,
// Hormann's transformed rejection. The logarithms are asked for only when a number is not taken at first sight.
    .p2align 4
Ld_ptrs:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp d8, d9, [sp, #16]
    str x0, [sp, #32]
1:  D_EVEN d0
    D_EVEN d1
    ldr d17, [x0]
    ldp d6, d7, [x0, #16]
    ldr d16, [x0, #40]
    fmov d2, #0.5
    fsub d0, d0, d2
    fabs d3, d0
    fsub d3, d2, d3                     // us
    fdiv d4, d7, d3
    fadd d4, d4, d6
    fmadd d4, d4, d0, d17
    ldr d5, Lk_043
    fadd d4, d4, d5
    frintm d4, d4
    ldr d5, Lk_007
    fcmp d3, d5
    fccmp d1, d16, #2, ge
    b.hi 2f
    fcvtzs x0, d4
    ldp d8, d9, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
2:  fcmp d4, #0.0
    b.mi 1b
    ldr d5, Lk_0013
    fcmp d3, d5
    fccmp d1, d3, #4, mi
    b.gt 1b
    fmov d8, d4
    stp d3, d1, [sp, #40]
    ldr x9, [x0, #48]
    cbnz x9, 3f
    mov x9, #1
    str x9, [x0, #48]
    fmov d0, d17
    bl _log
    ldr x0, [sp, #32]
    str d0, [x0, #8]
    ldr d0, [x0, #16]
    ldr d1, Lk_34
    fsub d0, d0, d1
    ldr d1, Lk_11328
    fdiv d0, d1, d0
    ldr d1, Lk_11239
    fadd d0, d1, d0
    bl _log
    ldr x0, [sp, #32]
    str d0, [x0, #32]
3:  ldr d0, [sp, #48]
    bl _log
    ldr x0, [sp, #32]
    ldr d1, [x0, #32]
    fadd d9, d0, d1
    ldr d3, [sp, #40]
    fmul d1, d3, d3
    ldp d6, d7, [x0, #16]
    fmov d2, #0.5
    fmul d2, d7, d2
    fdiv d1, d2, d1
    fadd d0, d1, d6
    bl _log
    fsub d9, d9, d0
    fmov d0, #1.0
    fadd d0, d8, d0
    bl Ld_loggam
    ldr x0, [sp, #32]
    ldp d1, d2, [x0]
    fnmsub d1, d8, d2, d1               // k * log lam - lam
    fsub d1, d1, d0
    fcmp d9, d1
    b.hi 1b
    fcvtzs x0, d8
    ldp d8, d9, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// Ld_product(x0 -> [exp(-lam)]): below 10: how many uniform numbers are multiplied before the product is no longer above
// that. Eight at a time, and they are counted without a jump.
    .p2align 4
Ld_product:
    sub x9, x21, x20
    ldr d16, [x0]
    cmp x9, #64
    b.lt 4f
    fmov d0, #0.5625
    fcmp d16, d0
    b.gt 4f                             // (the first or the second, mostly)
    ldr d5, Lk_fifth                    // (above a fifth: less than 1.6 are expected, and four will do)
    add x10, x20, #2048
    dup v17.2d, v16.d[0]
    fcmp d16, d5
    b.gt 2f
    ldp d0, d1, [x10]
    ldp d2, d3, [x10, #16]
    ldp d4, d5, [x10, #32]
    ldp d6, d7, [x10, #48]
    fmul d1, d1, d0
    fmul d2, d2, d1
    fmul d3, d3, d2
    mov v0.d[1], v1.d[0]
    fmul d4, d4, d3
    mov v2.d[1], v3.d[0]
    fmul d5, d5, d4
    fcmgt v0.2d, v0.2d, v17.2d
    fmul d6, d6, d5
    mov v4.d[1], v5.d[0]
    fcmgt v2.2d, v2.2d, v17.2d
    fmul d7, d7, d6
    fcmgt v4.2d, v4.2d, v17.2d
    add v0.2d, v0.2d, v2.2d
    fcmp d7, d16
    b.gt 3f
    mov v6.d[1], v7.d[0]
    fcmgt v6.2d, v6.2d, v17.2d
    add v0.2d, v0.2d, v4.2d
    add v0.2d, v0.2d, v6.2d
    addp d0, v0.2d
    fmov x9, d0
    neg x0, x9
    add x20, x20, x0, lsl #3
    add x20, x20, #8
    ret
2:  ldp d0, d1, [x10]
    ldp d2, d3, [x10, #16]
    fmul d1, d1, d0
    fmul d2, d2, d1
    fmul d7, d3, d2
    mov v0.d[1], v1.d[0]
    fcmp d7, d16
    b.gt 21f
    mov v2.d[1], v7.d[0]
    fcmgt v0.2d, v0.2d, v17.2d
    fcmgt v2.2d, v2.2d, v17.2d
    add v0.2d, v0.2d, v2.2d
    addp d0, v0.2d
    fmov x9, d0
    neg x0, x9
    add x20, x20, x0, lsl #3
    add x20, x20, #8
    ret
21: add x20, x20, #32
    mov x9, #4
    fmov d0, d7
    b 5f
3:  add x20, x20, #64                   // all eight were: one at a time from here
    mov x9, #8
    fmov d0, d7
    b 5f
4:  mov x9, #0
    fmov d0, #1.0
5:  stp x29, x30, [sp, #-16]!
    mov x29, sp
6:  D_EVEN d1
    ldr d2, [x0]
    fmul d0, d0, d1
    fcmp d0, d2
    cinc x9, x9, gt
    b.gt 6b
    mov x0, x9
    ldp x29, x30, [sp], #16
    ret

// Ld_poisson(d0 lam, x0 -> 56 bytes): where every number has its own lam
    .p2align 4
Ld_poisson:
    fmov d1, #10.0
    fcmp d0, d1
    b.ge 1f
    fcmp d0, #0.0
    b.eq 2f
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    str x0, [sp, #16]
    fneg d0, d0
    bl _exp
    ldr x0, [sp, #16]
    str d0, [x0]
    bl Ld_product
    ldp x29, x30, [sp], #32
    ret
1:  fsqrt d1, d0
    adr x9, Lk_253
    ldp d2, d3, [x9]
    fmadd d1, d1, d2, d3                // b
    adr x9, Lk_002483
    ldp d2, d3, [x9]
    fnmsub d2, d1, d2, d3
    fadd d2, d2, d2                     // 2 a
    str d0, [x0]
    stp d1, d2, [x0, #16]
    fmov d3, #2.0
    fsub d3, d1, d3
    ldr d2, Lk_36224
    fdiv d3, d2, d3
    ldr d2, Lk_09277
    fsub d2, d2, d3
    str d2, [x0, #40]
    str xzr, [x0, #48]
    b Ld_ptrs
2:  mov x0, #0
    ret

.macro D_POISSONS name, one             // (x0 stream, x1 to, x2 how many, x3 -> its numbers)
    .globl _pk_d_\name
    .p2align 4
_pk_d_\name:
    D_BEGIN
    cbz x23, 9f
1:  mov x0, x26
    bl \one
    str x0, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END
.endm
    D_POISSONS ptrs, Ld_ptrs
    D_POISSONS product, Ld_product
// pk_d_poisson(x0 stream, x1 to, x2 how many, x3 room, x4 -> lam, x5 how many bytes from one to the next)
    .globl _pk_d_poisson
    .p2align 4
_pk_d_poisson:
    D_BEGIN
    mov x27, x4
    mov x28, x5
    cbz x23, 9f
1:  mov x0, x26
    ldr d0, [x27]
    add x27, x27, x28
    bl Ld_poisson
    str x0, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_negative(x0 stream, x1 to, x2 how many, x3 -> a kind of gamma, x4 room, d0 (1 - p) / p): negative binomial: poisson
// numbers, each of its own gamma number
    .globl _pk_d_negative
    .p2align 4
_pk_d_negative:
    D_BEGIN
    mov x27, x4
    fmov d8, d0
    cbz x23, 9f
1:  mov x0, x26
    ldr x9, [x26, #8]
    blr x9
    fmul d0, d8, d0
    mov x0, x27
    bl Ld_poisson
    str x0, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_noncentral(x0 stream, x1 to, x2 how many, x3 -> kinds of gamma, of df / 2, df / 2 + 1 ..., x4 room, x5 how many kinds,
// 3 at least, d0 half the noncentrality, d1 df): the noncentral chisquare with one degree of freedom or less: a chisquare with a poisson number of
// them more
    .globl _pk_d_noncentral
    .p2align 4
_pk_d_noncentral:
    D_BEGIN
    mov x27, x4
    mov x28, x5
    fmov d8, d0
    fmov d9, d1
    cbz x23, 9f
1:  mov x0, x27
    fmov d0, d8
    bl Ld_poisson
    cmp x0, x28
    b.hs 3f
    add x0, x26, x0, lsl #5
2:  ldr x9, [x0, #8]
    blr x9
    fadd d0, d0, d0
    str d0, [x22], #8
    subs x23, x23, #1
    b.ne 1b
    b 9f
3:  lsl x9, x0, #1                      // more than were worked out
    scvtf d0, x9
    fadd d0, d9, d0
    fmov d1, #0.5
    fmul d0, d0, d1
    fmov d2, #1.0
    fmov d1, #3.0
    fdiv d1, d2, d1
    fsub d1, d0, d1
    fmov d3, #9.0
    fmul d3, d3, d1
    fsqrt d3, d3
    fdiv d3, d2, d3
    add x9, x26, x28, lsl #5            // (the last of those is one of these)
    ldur x9, [x9, #-24]
    add x0, x27, #64
    str d0, [x0]
    str x9, [x0, #8]
    stp d1, d3, [x0, #16]
    b 2b
9:  D_END

// pk_d_walk(x0 stream, x1 to, x2 how many, x3 the chances of 0, 1, 2 ..., x4 how many of those): binomial by inversion:
// the chances are taken off a uniform number until it is no longer above the next one
    .globl _pk_d_walk
    .p2align 4
_pk_d_walk:
    D_BEGIN
    cbz x23, 9f
    add x27, x3, x4, lsl #3
1:  D_EVEN d0
    mov x9, x26
2:  ldr d1, [x9], #8
    fcmp d0, d1
    b.le 3f
    fsub d0, d0, d1
    cmp x9, x27
    b.ne 2b
    b 1b                                // past the last: another number
3:  sub x9, x9, x26
    lsr x9, x9, #3
    sub x9, x9, #1
    str x9, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_btpe(x0 stream, x1 to, x2 how many, x3 -> what _btpe_slot in _draws.py puts there): binomial where many are
// expected, by Kachitvichyanukul and Schmeiser: a triangle, two parallelograms and two tails
//     +0 n  +16 r  +24 q  +32 nrq  +40 p1  +48 xm  +56 xl  +64 xr  +72 c  +80 laml  +88 lamr  +96 p2  +104 p3  +112 p4
//     +120 the middle m  +128 r / q  +136 r / q * (n + 1)  +144 legacy  +152 the ratios at m - 20 to m + 20, or -1
//     +480 whether there are those
    .globl _pk_d_btpe
    .p2align 4
_pk_d_btpe:
    D_BEGIN
    cbz x23, 9f
    ldr d8, [x26, #112]
    ldp d9, d10, [x26, #40]
    ldp d11, d12, [x26, #96]
    ldr x27, [x26, #120]
    ldr x28, [x26]
1:  D_EVEN d0
    D_EVEN d1
    fmul d0, d0, d8                     // u
    fcmp d0, d9
    b.hi 2f
    fmsub d2, d1, d9, d10               // the triangle: always taken
    fadd d2, d2, d0
    fcvtms x9, d2
8:  str x9, [x22], #8
    subs x23, x23, #1
    b.ne 1b
    b 9f
2:  fcmp d0, d11
    b.hi 3f
    ldr d3, [x26, #72]                  // the parallelograms
    ldr d4, [x26, #56]
    fsub d2, d0, d9
    fdiv d2, d2, d3
    fadd d2, d4, d2                     // x
    fmov d5, #1.0
    fmadd d1, d1, d3, d5
    scvtf d4, x27
    fsub d4, d4, d2
    fmov d3, #0.5
    fadd d4, d4, d3
    fabs d4, d4
    fdiv d4, d4, d9
    fsub d13, d1, d4                    // v
    fcmp d13, d5
    b.gt 1b
    fcvtms x15, d2
    b 5f
3:  fmov d14, d0
    fmov d13, d1
    fcmp d1, #0.0
    b.eq 1b
    fmov d0, d1
    bl _log
    fcmp d14, d12
    b.hi 4f
    ldr d1, [x26, #80]                  // the left tail
    ldr d2, [x26, #56]
    fdiv d0, d0, d1
    fadd d0, d2, d0
    fcvtms x15, d0
    tbnz x15, #63, 1b
    fsub d2, d14, d11
    fmul d13, d13, d2
    fmul d13, d13, d1
    b 5f
4:  ldr d1, [x26, #88]                  // the right tail
    ldr d2, [x26, #64]
    fdiv d0, d0, d1
    fsub d0, d2, d0
    fcvtms x15, d0
    cmp x15, x28
    b.gt 1b
    fsub d2, d14, d12
    fmul d13, d13, d2
    fmul d13, d13, d1
5:  subs x9, x15, x27                   // how far from the middle
    cneg x10, x9, mi
    cmp x10, #20
    b.gt 6f
    add x11, x26, #312                  // near: the ratio itself, from the table when it has been worked out
    ldr x12, [x26, #480]
    cbz x12, 51f
    ldr d0, [x11, x9, lsl #3]
    fcmp d0, #0.0
    b.mi 51f
    fcmp d13, d0
    b.gt 1b
    mov x9, x15
    b 8b
51: add x14, x11, x9, lsl #3
    bl Ld_ratio
    ldr x12, [x26, #480]
    cbz x12, 52f                        // (for a few numbers no table is kept)
    str d0, [x14]
52:
    fcmp d13, d0
    b.gt 1b
    mov x9, x15
    b 8b
6:  ldr d1, [x26, #32]
    fmov d2, #0.5
    fmul d2, d1, d2
    fmov d3, #1.0
    fsub d2, d2, d3
    scvtf d4, x10                       // k
    fcmp d4, d2
    b.lt 7f
    bl Ld_ratio
    fcmp d13, d0
    b.gt 1b
    mov x9, x15
    b 8b
7:  str x15, [sp, #168]                 // far: two bounds first, then Stirling's series
    fmov d5, #3.0
    fdiv d5, d4, d5
    fmov d6, #0.625
    fadd d5, d5, d6
    ldr d6, Lk_sixth
    fmadd d5, d4, d5, d6
    fdiv d5, d5, d1
    fmov d6, #0.5
    fadd d5, d5, d6
    fdiv d6, d4, d1
    fmul d14, d6, d5                    // rho
    mul x10, x10, x10
    neg x10, x10
    scvtf d4, x10
    fadd d6, d1, d1
    fdiv d15, d4, d6                    // t
    fmov d0, d13
    bl _log
    fmov d13, d0
    fsub d1, d15, d14
    fcmp d0, d1
    b.mi 75f
    fadd d1, d15, d14
    fcmp d0, d1
    b.gt 1b
    ldr x15, [sp, #168]
    fmov d5, #1.0
    scvtf d0, x15
    scvtf d1, x28
    fsub d2, d1, d0
    fadd d2, d2, d5                     // w = n - y + 1
    fadd d0, d0, d5                     // x1 = y + 1
    stp d0, d2, [sp, #176]
    scvtf d3, x27
    fadd d3, d3, d5                     // f1 = m + 1
    fadd d4, d1, d5
    scvtf d6, x27
    fsub d4, d4, d6                     // z = n + 1 - m
    stp d3, d4, [sp, #192]
    fdiv d0, d4, d2
    bl _log
    sub x9, x28, x27
    scvtf d1, x9
    fmov d2, #0.5
    fadd d1, d1, d2
    fmul d15, d1, d0
    ldr d0, [sp, #192]
    ldr d1, [sp, #176]
    fdiv d0, d0, d1
    bl _log
    fmadd d15, d10, d0, d15
    ldp d1, d2, [sp, #176]
    ldp d3, d4, [x26, #16]
    fmul d0, d2, d3
    fmul d1, d1, d4
    fdiv d0, d0, d1
    bl _log
    ldr x15, [sp, #168]
    sub x9, x15, x27
    scvtf d1, x9
    fmadd d15, d1, d0, d15
    adr x9, Lk_13860
    ldr x10, [x26, #144]
    ldr d7, [x9, x10, lsl #3]
    ldr d0, [sp, #192]
    bl Ld_stirling
    fadd d15, d15, d0
    ldr d0, [sp, #200]
    bl Ld_stirling
    fadd d15, d15, d0
    ldr d0, [sp, #176]
    bl Ld_stirling
    fneg d1, d0
    cmp x10, #0
    fcsel d0, d1, d0, eq
    fadd d15, d15, d0
    ldr d0, [sp, #184]
    bl Ld_stirling
    fneg d1, d0
    cmp x10, #0
    fcsel d0, d1, d0, eq
    fadd d15, d15, d0
    fcmp d13, d15
    b.gt 1b
75: ldr x9, [sp, #168]
    b 8b
9:  D_END
// pk_d_btpe_slot(x0 -> the same, x1 n, d0 p): puts it there, but for +0, +8, +144 and what comes after
    .globl _pk_d_btpe_slot
    .p2align 4
_pk_d_btpe_slot:
    fmov d31, #1.0
    fsub d1, d31, d0
    fcmp d0, d1
    fcsel d0, d0, d1, mi                // r
    fsub d1, d31, d0                    // q
    stp d0, d1, [x0, #16]
    scvtf d2, x1
    fmadd d3, d2, d0, d0                // fm
    frintm d4, d3                       // m
    fmul d5, d2, d0
    fmul d5, d5, d1                     // nrq
    fsqrt d6, d5
    adr x9, Lk_2195
    ldp d16, d17, [x9]
    fmul d7, d17, d1                    // 4.6 q
    fnmsub d6, d6, d16, d7
    frintm d6, d6
    fmov d18, #0.5
    fadd d6, d6, d18                    // p1
    stp d5, d6, [x0, #32]
    fadd d7, d4, d18                    // xm
    fsub d16, d7, d6                    // xl
    fadd d17, d7, d6                    // xr
    stp d7, d16, [x0, #48]
    ldp d19, d20, [x9, #16]
    ldr d21, [x9, #32]
    fadd d19, d19, d4                   // 15.3 + m
    fdiv d19, d20, d19
    fadd d19, d21, d19                  // c
    stp d17, d19, [x0, #64]
    fsub d20, d3, d16
    fmsub d21, d0, d16, d3
    fdiv d20, d20, d21
    fmul d21, d20, d18
    fadd d21, d31, d21
    fmul d20, d20, d21                  // laml
    fsub d21, d17, d3
    fmul d22, d17, d1
    fdiv d21, d21, d22
    fmul d22, d21, d18
    fadd d22, d31, d22
    fmul d21, d21, d22                  // lamr
    stp d20, d21, [x0, #80]
    fadd d22, d19, d19
    fadd d22, d31, d22
    fmul d22, d6, d22                   // p2
    fdiv d23, d19, d20
    fadd d23, d22, d23                  // p3
    stp d22, d23, [x0, #96]
    fdiv d24, d19, d21
    fadd d24, d23, d24                  // p4
    fcvtzs x9, d4
    str d24, [x0, #112]
    str x9, [x0, #120]
    fdiv d25, d0, d1
    add x9, x1, #1
    scvtf d26, x9
    fmul d26, d25, d26
    stp d25, d26, [x0, #128]
    ret

// Ld_steps(x0 n, d0 p, above 0 and up to a half) -> x0: one binomial number by inversion, the chances worked out on the way
    .p2align 4
Ld_steps:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    str x27, [sp, #16]
    stp d8, d9, [sp, #24]
    stp d10, d11, [sp, #40]
    str x0, [sp, #56]
    fmov d8, d0
    scvtf d9, x0                        // n
    fmov d1, #1.0
    fsub d10, d1, d0                    // q
    ldr x9, [x19, #72]
    cbnz x9, 1f
    fneg d0, d0
    bl _log1p
    b 2f
1:  fmov d0, d10
    bl _log
2:  fmul d0, d9, d0
    bl _exp
    fmov d11, d0                        // the chance of 0
    ldr x11, [sp, #56]
    fmul d1, d9, d8
    fmov d2, #1.0
    fmadd d2, d1, d10, d2
    fsqrt d2, d2
    fmov d3, #10.0
    fmadd d2, d2, d3, d1
    fcmp d2, d9
    fcsel d2, d9, d2, gt
    fcvtzs x27, d2                      // the last that can be
3:  D_EVEN d0
    fmov d1, d11
    mov x9, #0
    fcmp d0, d1
    b.le 5f
4:  add x9, x9, #1
    cmp x9, x27
    b.gt 3b
    fsub d0, d0, d1
    sub x10, x11, x9
    add x10, x10, #1
    scvtf d2, x10
    fmul d2, d2, d8
    fmul d1, d2, d1
    scvtf d2, x9
    fmul d2, d2, d10
    fdiv d1, d1, d2
    fcmp d0, d1
    b.gt 4b
5:  mov x0, x9
    ldp d10, d11, [sp, #40]
    ldp d8, d9, [sp, #24]
    ldr x27, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// Ld_binomial(x0 n, d0 p, x1 -> room for what pk_d_btpe wants) -> x0: one binomial number
    .p2align 4
Ld_binomial:
    ldr x9, [x19, #72]
    cbnz x9, 1f
    cbz x0, 9f                          // (the legacy stream draws for these too)
    fcmp d0, #0.0
    b.eq 8f
1:  stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x0, x1, [sp, #16]
    str xzr, [sp, #32]
    fmov d1, #0.5
    fcmp d0, d1
    b.ls 2f
    mov x9, #1                          // the others are counted, of which there are fewer
    str x9, [sp, #32]
    fmov d1, #1.0
    fsub d0, d1, d0
2:  scvtf d1, x0
    fmul d1, d0, d1
    fmov d2, #30.0
    fcmp d1, d2
    b.hi 4f
    bl Ld_steps
    b 5f
4:  ldp x9, x10, [x1]
    fmov x11, d0
    cmp x9, x0
    ccmp x10, x11, #0, eq
    b.eq 41f
    stp x0, x11, [x1]
    ldr x9, [x19, #72]
    str x9, [x1, #144]
    str xzr, [x1, #480]
    mov x9, x1
    mov x1, x0
    mov x0, x9
    bl _pk_d_btpe_slot
41: ldr x3, [sp, #24]
    sub x9, x21, x20                    // mostly the next two draws are in the triangle, and that is that
    cmp x9, #16
    b.lt 43f
    add x9, x20, #2048
    ldp d0, d1, [x9]
    ldr d2, [x3, #112]
    fmul d0, d0, d2
    ldp d3, d4, [x3, #40]
    fcmp d0, d3
    b.hi 43f
    add x20, x20, #16
    fmsub d1, d1, d3, d4
    fadd d1, d1, d0
    fcvtms x0, d1
    b 5f
43:
    add x1, sp, #40
    mov x2, #1
    mov x0, x19
    ldr x9, [x19, #16]                  // (numbers that come after this one)
    str x9, [sp, #48]
    add x9, x9, x23
    str x9, [x19, #16]
    str x20, [x19]
    bl _pk_d_btpe
    ldp x20, x21, [x19]
    ldr x9, [sp, #48]
    str x9, [x19, #16]
    ldr x0, [sp, #40]
5:  ldr x9, [sp, #32]
    cbz x9, 6f
    ldr x9, [sp, #16]
    sub x0, x9, x0
6:  ldp x29, x30, [sp], #64
    ret
8:  mov x0, #0
9:  ret

// pk_d_binomials(x0 stream, x1 to, x2 how many, x3 -> n, x4 bytes to the next, x5 -> p, x6 bytes to the next, x7 room):
// binomial numbers, each with n and p of its own
    .globl _pk_d_binomials
    .p2align 4
_pk_d_binomials:
    D_BEGIN
    mov x27, x5
    str x7, [sp, #168]
    stp x4, x6, [sp, #176]
    cbz x23, 9f
1:  ldr x0, [x26]
    ldr d0, [x27]
    ldp x4, x6, [sp, #176]
    add x26, x26, x4
    add x27, x27, x6
    ldr x1, [sp, #168]
    bl Ld_binomial
    str x0, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_deal(x0 stream, x1 to, x2 rows, x3 -> n, x4 bytes to the next, x5 -> chances, x6 bytes to those of the next row,
// x7 how many, x8 room): rows of multinomial numbers: one binomial after the other, of what is left. `to` is all 0
    .globl _pk_d_deal
    .p2align 4
_pk_d_deal:
    D_BEGIN
    ldr x9, [sp, #224]                  // (the ninth argument)
    str x9, [sp, #168]
    stp x4, x6, [sp, #176]
    str x7, [sp, #192]
    mov x27, x5
    cbz x23, 9f
1:  ldr x28, [x26]                      // what is left
    fmov d8, #1.0
    mov x9, #0
2:  str x9, [sp, #200]
    ldr x10, [sp, #192]
    sub x10, x10, #1
    cmp x9, x10
    b.hs 3f
    ldr d9, [x27, x9, lsl #3]
    fdiv d0, d9, d8
    mov x0, x28
    ldr x1, [sp, #168]
    bl Ld_binomial
    ldr x9, [sp, #200]
    str x0, [x22, x9, lsl #3]
    sub x28, x28, x0
    cmp x28, #0
    b.le 4f
    fsub d8, d8, d9
    add x9, x9, #1
    b 2b
3:  cmp x28, #0
    b.le 4f
    str x28, [x22, x9, lsl #3]
4:  ldp x4, x6, [sp, #176]
    ldr x7, [sp, #192]
    add x26, x26, x4
    add x27, x27, x6
    add x22, x22, x7, lsl #3
    subs x23, x23, #1
    b.ne 1b
9:  D_END
Ld_ratio:                               // x15 y, x27 m -> d0 the chance of y over that of m; x14 and x15 kept
    ldp d3, d4, [x26, #128]
    fmov d0, #1.0
    mov x12, x27
    cmp x12, x15
    b.eq 3f
    b.gt 2f
1:  add x12, x12, #1
    scvtf d1, x12
    fdiv d1, d4, d1
    fsub d1, d1, d3
    fmul d0, d0, d1
    cmp x12, x15
    b.ne 1b
    ret
2:  mov x13, x15
21: add x13, x13, #1
    scvtf d1, x13
    fdiv d1, d4, d1
    fsub d1, d1, d3
    fdiv d0, d0, d1
    cmp x13, x12
    b.ne 21b
3:  ret
Ld_stirling:                            // d0 x, d7 the first of the numbers -> what Stirling's formula leaves out; x9, x10 kept
    fmul d1, d0, d0
    adr x11, Lk_tail
    ldp d2, d3, [x11]
    ldp d4, d5, [x11, #16]
    fdiv d5, d5, d1
    fsub d4, d4, d5
    fdiv d4, d4, d1
    fsub d3, d3, d4
    fdiv d3, d3, d1
    fsub d2, d2, d3
    fdiv d2, d2, d1
    fsub d2, d7, d2
    fdiv d2, d2, d0
    ldr d3, Lk_166320
    fdiv d0, d2, d3
    ret

// pk_d_logseries(x0 stream, x1 to, x2 how many, x3 -> [p][log(1 - p)])
    .globl _pk_d_logseries
    .p2align 4
_pk_d_logseries:
    D_BEGIN
    cbz x23, 9f
    ldp d8, d9, [x26]
1:  D_EVEN d10                          // v
    mov x9, #1
    fcmp d10, d8
    b.ge 8f
    D_EVEN d0
    fmul d0, d9, d0
    bl _expm1
    fneg d11, d0                        // q
    fmul d1, d11, d11
    fcmp d10, d1
    b.hi 7f
    fcmp d10, #0.0
    b.eq 1b
    fmov d0, d11
    bl _log
    fmov d12, d0
    fmov d0, d10
    bl _log
    fdiv d0, d0, d12
    fmov d1, #1.0
    fadd d0, d1, d0
    fcvtms x9, d0
    cmp x9, #1
    b.lt 1b
    b 8f
7:  fcmp d10, d11
    mov x9, #1
    cinc x9, x9, lt
8:  str x9, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_vonmises(x0 stream, x1 to, x2 how many, x3 -> [mu][kappa][s])
    .globl _pk_d_vonmises
    .p2align 4
_pk_d_vonmises:
    D_BEGIN
    cbz x23, 9f
    ldp d8, d9, [x26]
    ldr d10, [x26, #16]
    ldr d11, Lk_pi
1:  D_EVEN d0
    fmul d0, d11, d0
    bl _cos
    fmov d7, #1.0
    fmadd d1, d10, d0, d7
    fadd d2, d10, d0
    fdiv d12, d1, d2                    // w
    fsub d1, d10, d12
    fmul d13, d9, d1                    // y
    D_EVEN d0
    fmov d1, #2.0
    fsub d1, d1, d13
    fnmsub d1, d13, d1, d0
    fcmp d1, #0.0
    b.ge 2f
    fdiv d0, d13, d0
    bl _log
    fmov d7, #1.0
    fadd d0, d0, d7
    fsub d0, d0, d13
    fcmp d0, #0.0
    b.lt 1b
2:  D_EVEN d14
    fmov d0, d12
    bl _acos
    fmov d1, #0.5
    fneg d2, d0
    fcmp d14, d1
    fcsel d0, d2, d0, mi
    fadd d14, d0, d8
    fabs d0, d14
    fadd d0, d0, d11                    // the rest of a division by 2 pi; nearly always that takes nothing or one off
    ldr d1, Lk_2pi
    fcmp d0, d1
    b.mi 4f
    ldr d2, Lk_4pi
    fcmp d0, d2
    b.pl 3f
    fsub d0, d0, d1
    b 4f
3:  bl _fmod
4:  fsub d0, d0, d11
    fneg d1, d0
    fcmp d14, #0.0
    fcsel d0, d1, d0, mi
    str d0, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_first(x0 stream, x1 to, x2 how many, x3 -> 16 sums that only grow, x4 -> [the last of them][the last step][what a
// step is multiplied with]): how many of the sums a uniform number is above, and 1
    .globl _pk_d_first
    .p2align 4
_pk_d_first:
    D_BEGIN
    cbz x23, 9f
    mov x27, x4
1:  D_EVEN d0
    dup v0.2d, v0.d[0]
    ldp q1, q2, [x26]
    ldp q3, q4, [x26, #32]
    fcmgt v1.2d, v0.2d, v1.2d
    fcmgt v2.2d, v0.2d, v2.2d
    fcmgt v3.2d, v0.2d, v3.2d
    fcmgt v5.2d, v0.2d, v4.2d
    add v1.2d, v1.2d, v2.2d
    add v3.2d, v3.2d, v5.2d
    add v1.2d, v1.2d, v3.2d
    mov d4, v4.d[1]
    fcmp d0, d4
    b.gt 3f
2:  addp d1, v1.2d
    fmov x9, d1
    neg x9, x9
    add x9, x9, #1
22: str x9, [x22], #8
    subs x23, x23, #1
    b.ne 1b
    b 9f
3:  ldp q4, q5, [x26, #64]
    ldp q6, q7, [x26, #96]
    fcmgt v4.2d, v0.2d, v4.2d
    fcmgt v5.2d, v0.2d, v5.2d
    fcmgt v6.2d, v0.2d, v6.2d
    mov d3, v7.d[1]
    fcmgt v7.2d, v0.2d, v7.2d
    add v4.2d, v4.2d, v5.2d
    add v6.2d, v6.2d, v7.2d
    add v1.2d, v1.2d, v4.2d
    add v1.2d, v1.2d, v6.2d
    fcmp d0, d3
    b.le 2b
    ldp d1, d2, [x27]                   // above them all: one step after the other
    ldr d3, [x27, #16]
    mov x9, #16
4:  add x9, x9, #1
    fmul d2, d2, d3
    fadd d1, d1, d2
    fcmp d0, d1
    b.gt 4b
    b 22b
9:  D_END

// pk_d_take(x0 stream, x1 to, x2 how many): uniform numbers, out of the stream
    .globl _pk_d_take
    .p2align 4
_pk_d_take:
    D_BEGIN
    cbz x23, 9f
1:  D_EVEN d0
    str d0, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// Single operations, for the Python beside this: rounded once (d0 * d1 + d2), down, up, cut to a whole number
    .globl _pk_d_fma
    .p2align 2
_pk_d_fma:
    fmadd d0, d0, d1, d2
    ret
    .globl _pk_d_down
    .p2align 2
_pk_d_down:
    frintm d0, d0
    ret
    .globl _pk_d_up
    .p2align 2
_pk_d_up:
    frintp d0, d0
    ret
    .globl _pk_d_wide                   // the 32-bit float at x0
    .p2align 2
_pk_d_wide:
    ldr s0, [x0]
    fcvt d0, s0
    ret
    .globl _pk_d_single                 // as a 32-bit float, in 64 bits again
    .p2align 2
_pk_d_single:
    fcvt s0, d0
    fcvt d0, s0
    ret
    .globl _pk_d_cut
    .p2align 2
_pk_d_cut:
    fcvtzs x0, d0
    ret

// pk_d_scaled(d0 b, d1 a, x0 p, x1 how many): each x becomes b * x + a, rounded once
    .globl _pk_d_scaled
    .p2align 4
_pk_d_scaled:
    dup v0.2d, v0.d[0]
    dup v1.2d, v1.d[0]
    subs x1, x1, #8
    b.lo 2f
1:  ldp q2, q3, [x0]
    ldp q4, q5, [x0, #32]
    mov v16.16b, v1.16b
    mov v17.16b, v1.16b
    mov v18.16b, v1.16b
    mov v19.16b, v1.16b
    fmla v16.2d, v2.2d, v0.2d
    fmla v17.2d, v3.2d, v0.2d
    fmla v18.2d, v4.2d, v0.2d
    fmla v19.2d, v5.2d, v0.2d
    stp q16, q17, [x0], #32
    stp q18, q19, [x0], #32
    subs x1, x1, #8
    b.hs 1b
2:  adds x1, x1, #8
    b.eq 9f
3:  ldr d2, [x0]
    fmadd d2, d2, d0, d1
    str d2, [x0], #8
    subs x1, x1, #1
    b.ne 3b
9:  ret

// Where a formula has a jump that every second number takes, the jump is the dear part: these two choose without one.
// pk_d_laplace(x0 p, x1 how many) -> 0, or not 0 when there was a 0 among them: log(2 u) below a half, -log(2 - 2 u) above
    .globl _pk_d_laplace
    .p2align 4
_pk_d_laplace:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    stp d8, d9, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, #0
    fmov d8, #2.0
    cbz x20, 9f
1:  ldr d0, [x19]
    fsub d1, d8, d0
    fsub d1, d1, d0
    fadd d2, d0, d0
    fcmp d0, #0.0
    cinc x21, x21, eq
    fmov d3, #0.5
    fcmp d0, d3
    fcsel d0, d1, d2, ge
    fmov d3, #1.0
    fneg d4, d3
    fcsel d9, d4, d3, ge
    bl _log
    fmul d0, d0, d9
    str d0, [x19], #8
    subs x20, x20, #1
    b.ne 1b
9:  mov x0, x21
    ldp d8, d9, [sp, #48]
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// pk_d_triangular(x0 p, x1 how many, x2 -> [left][mode][right])
    .globl _pk_d_triangular
    .p2align 4
_pk_d_triangular:
    ldp d1, d2, [x2]
    ldr d3, [x2, #16]
    fsub d4, d3, d1                     // the base
    fsub d5, d2, d1                     // its left part
    fsub d6, d3, d2
    fdiv d7, d5, d4
    fmul d5, d5, d4
    fmul d6, d6, d4
    fmov d16, #1.0
    cbz x1, 9f
1:  ldr d0, [x0]
    fsub d17, d16, d0
    fcmp d0, d7
    fcsel d17, d0, d17, ls
    fcsel d18, d5, d6, ls
    fmul d17, d17, d18
    fsqrt d17, d17
    fadd d18, d1, d17
    fsub d19, d3, d17
    fcsel d0, d18, d19, ls
    str d0, [x0], #8
    subs x1, x1, #1
    b.ne 1b
9:  ret

// Two numbers for each, at x0 and x1, x2 how many, d0 and d1 the parameters: the first become
//     pk_d_shared  x / (x + y)        pk_d_ratio  x / y        pk_d_f  2 x d1 / (2 y d0)        pk_d_student  d0 x / sqrt(y)
.macro D_TWO name
    .globl _pk_d_\name
    .p2align 4
_pk_d_\name:
    dup v0.2d, v0.d[0]
    dup v1.2d, v1.d[0]
    cbz x2, 9f
1:  subs x2, x2, #2
    b.lo 2f
    ldr q2, [x0]
    ldr q3, [x1], #16
    D_\name
    str q2, [x0], #16
    b.ne 1b
9:  ret
2:  ldr d2, [x0]
    ldr d3, [x1]
    D_\name
    str d2, [x0]
    ret
.endm
.macro D_shared
    fadd v3.2d, v2.2d, v3.2d
    fdiv v2.2d, v2.2d, v3.2d
.endm
.macro D_ratio
    fdiv v2.2d, v2.2d, v3.2d
.endm
.macro D_f
    fadd v2.2d, v2.2d, v2.2d
    fadd v3.2d, v3.2d, v3.2d
    fmul v2.2d, v2.2d, v1.2d
    fmul v3.2d, v3.2d, v0.2d
    fdiv v2.2d, v2.2d, v3.2d
.endm
.macro D_student
    fmul v2.2d, v2.2d, v0.2d
    fsqrt v3.2d, v3.2d
    fdiv v2.2d, v2.2d, v3.2d
.endm
    D_TWO shared
    D_TWO ratio
    D_TWO f
    D_TWO student

// pk_d_wald(d0 mean, d1 scale, x0 normal numbers, and where these go, x1 uniform ones, x2 how many, x3 not 0: legacy)
    .globl _pk_d_wald
    .p2align 4
_pk_d_wald:
    cbz x2, 9f
    fadd d2, d1, d1
    fdiv d2, d0, d2                     // mean / (2 scale)
    fmov d3, #4.0
    fmul d3, d3, d1
    fmul d4, d0, d0
    fmov d5, #1.0
    fmov d6, #2.0
1:  ldr d7, [x0]
    ldr d16, [x1], #8
    fmul d17, d0, d7
    fmul d7, d17, d7                    // y
    cbnz x3, 3f
    fdiv d17, d3, d7
    fadd d17, d5, d17
    fsqrt d17, d17
    fadd d17, d5, d17
    fdiv d17, d6, d17
    fsub d17, d5, d17
    fmul d17, d0, d17                   // x
2:  fadd d18, d0, d17
    fdiv d18, d0, d18
    fdiv d19, d4, d17
    fcmp d16, d18
    fcsel d17, d17, d19, ls
    str d17, [x0], #8
    subs x2, x2, #1
    b.ne 1b
9:  ret
3:  fmul d17, d7, d7
    fmadd d17, d3, d7, d17
    fsqrt d17, d17
    fsub d17, d7, d17
    fmadd d17, d2, d17, d0
    b 2b

// pk_d_over(d0, d1): d0 / d1, also where d1 is 0
    .globl _pk_d_over
    .p2align 2
_pk_d_over:
    fdiv d0, d0, d1
    ret
// pk_d_times(d0, x0 p, x1 how many): each multiplied by d0
    .globl _pk_d_times
    .p2align 4
_pk_d_times:
    dup v0.2d, v0.d[0]
    subs x1, x1, #4
    b.lo 2f
1:  ldp q1, q2, [x0]
    fmul v1.2d, v1.2d, v0.2d
    fmul v2.2d, v2.2d, v0.2d
    stp q1, q2, [x0], #32
    subs x1, x1, #4
    b.hs 1b
2:  adds x1, x1, #4
    b.eq 9f
3:  ldr d1, [x0]
    fmul d1, d1, d0
    str d1, [x0], #8
    subs x1, x1, #1
    b.ne 3b
9:  ret
// pk_d_coins(d0 p, d1 scale, x0 p, x1 how many): 1 where scale * x is below p, else 0
    .globl _pk_d_coins
    .p2align 4
_pk_d_coins:
    cbz x1, 9f
    fmov d3, #1.0
    movi d4, #0
1:  ldr d2, [x0]
    fmul d2, d1, d2
    fcmp d2, d0
    fcsel d2, d3, d4, mi
    str d2, [x0], #8
    subs x1, x1, #1
    b.ne 1b
9:  ret

// pk_d_from_logs(x0 p, x1 how many): d, the difference of two logarithms, becomes the share the first has of both:
// 1 / (1 + exp(-d)), without a number that is too large on the way
    .globl _pk_d_from_logs
    .p2align 4
_pk_d_from_logs:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str d8, [sp, #32]
    mov x19, x0
    mov x20, x1
    cbz x20, 9f
1:  ldr d8, [x19]
    fabs d0, d8
    fneg d0, d0
    bl _exp
    bl _log1p
    movi d1, #0
    fcmp d8, #0.0
    fcsel d1, d1, d8, gt
    fsub d0, d1, d0
    bl _exp
    str d0, [x19], #8
    subs x20, x20, #1
    b.ne 1b
9:  ldr d8, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// Ld_32 -> w0: a draw of 32 bits: the half that was kept of the last one of 64, or the low half of a new one, whose
// other half is kept in the state. MT19937 is asked itself: its stream has to be empty then. All but x0 and x9 to x17 kept.
    .p2align 4
Ld_32:
    ldr x9, [x19, #24]
    ldr x10, [x19, #56]
    cbnz x10, 3f
    ldr x10, [x9, #8]
    cbz x10, 1f
    ldr x0, [x9, #16]
    str xzr, [x9, #8]
    ret
1:  cmp x20, x21
    b.eq 2f
11: ldr x0, [x20], #8
    ldr x9, [x19, #24]
    lsr x11, x0, #32
    mov x10, #1
    stp x10, x11, [x9, #8]
    mov w0, w0
    ret
2:  stp x29, x30, [sp, #-16]!
    mov x29, sp
    bl Ld_more
    ldp x29, x30, [sp], #16
    b 11b
3:  ldr x10, [x9, #24]                  // its next word, mixed as it has it
    cmp x10, #624
    b.eq 4f
    add x11, x9, #32
    ldr w0, [x11, x10, lsl #2]
    add x10, x10, #1
    str x10, [x9, #24]
    eor w0, w0, w0, lsr #11
    movz w10, #0x5680
    movk w10, #0x9d2c, lsl #16
    and w10, w10, w0, lsl #7
    eor w0, w0, w10
    mov w10, #0xefc60000
    and w10, w10, w0, lsl #15
    eor w0, w0, w10
    eor w0, w0, w0, lsr #18
    ret
4:  stp x29, x30, [sp, #-128]!
    mov x29, sp
    stp x1, x2, [sp, #16]
    stp x3, x4, [sp, #32]
    stp x5, x6, [sp, #48]
    stp x7, x8, [sp, #64]
    mov x0, x9
    add x1, sp, #80
    mov x2, #1
    ldr x9, [x19, #96]
    blr x9
    ldr w0, [sp, #80]
    ldp x7, x8, [sp, #64]
    ldp x5, x6, [sp, #48]
    ldp x3, x4, [sp, #32]
    ldp x1, x2, [sp, #16]
    ldp x29, x30, [sp], #128
    ret

// pk_d_urn(x0 stream, x1 to, x2 how many, x3 -> [good][good and bad][how often]): how many good ones are left when balls
// are taken out of an urn one by one, each a whole number below those that are there, by the bits that can matter
    .globl _pk_d_urn
    .p2align 4
_pk_d_urn:
    D_BEGIN
    cbz x23, 9f
1:  ldp x1, x2, [x26]                   // rest, left
    ldr x3, [x26, #16]
2:  cmp x3, #0
    ccmp x1, #0, #4, gt
    ccmp x2, x1, #4, ne                 // (none to take, none good, or only good ones: done)
    b.le 5f
    sub x2, x2, #1
    cbz x2, 4f
    clz x4, x2
    mov x5, #-1
    lsr x5, x5, x4
3:  bl Ld_32
    and x0, x0, x5
    cmp x0, x2
    b.hi 3b
31: cmp x0, x1
    cset x0, lo
    sub x1, x1, x0
    sub x3, x3, #1
    b 2b
4:  mov x0, #0
    b 31b
5:  sub x4, x1, x3
    cmp x2, x1
    csel x1, x4, x1, eq
    str x1, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_old_urn(x0 stream, x1 to, x2 how many, x3 -> [the fewer, a float][all but those taken, a float][how often]):
// the legacy way to the same -> how many of the fewer were taken
    .globl _pk_d_old_urn
    .p2align 4
_pk_d_old_urn:
    D_BEGIN
    cbz x23, 9f
1:  ldp d1, d2, [x26]
    fmov d3, d1
    ldr x3, [x26, #16]
2:  fcmp d3, #0.0
    b.le 3f
    D_EVEN d0
    scvtf d4, x3
    fadd d4, d2, d4
    fdiv d4, d3, d4
    fadd d0, d0, d4
    frintm d0, d0
    fsub d3, d3, d0
    subs x3, x3, #1
    b.ne 2b
3:  fsub d3, d1, d3
    fcvtzs x9, d3
    str x9, [x22], #8
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// Ld_ways(x1 the place in [few][m][many - m] at x26 + 32, x27 k) -> d0: log k! + log (few - k)! + log (m - k)! +
// log (many - m + k)!; up to 125! out of the table behind those of the ziggurats
    .p2align 4
Ld_ways:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp d8, d9, [sp, #16]
    stp x1, x2, [sp, #32]
    ldp x1, x2, [x26, #32]
    ldr x3, [x26, #48]
    sub x1, x1, x27
    sub x2, x2, x27
    add x3, x3, x27
    orr x9, x27, x1
    orr x10, x2, x3
    orr x9, x9, x10
    cmp x9, #126
    add x10, x25, #2080
    add x10, x10, #4096                 // the table is 6240 bytes on; 64 were not taken yet
    add x10, x10, #64
    b.hs 1f
    ldr d0, [x10, x27, lsl #3]
    ldr d1, [x10, x1, lsl #3]
    ldr d2, [x10, x2, lsl #3]
    ldr d3, [x10, x3, lsl #3]
    fadd d0, d0, d1
    fadd d0, d0, d2
    fadd d0, d0, d3
    ldp d8, d9, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
1:  stp x2, x3, [sp, #48]
    str x1, [sp, #32]
    mov x0, x27
    bl Ld_log_factorial
    fmov d8, d0
    ldr x0, [sp, #32]
    bl Ld_log_factorial
    fadd d8, d8, d0
    ldr x0, [sp, #48]
    bl Ld_log_factorial
    fadd d8, d8, d0
    ldr x0, [sp, #56]
    bl Ld_log_factorial
    fadd d0, d8, d0
    ldp d8, d9, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
Ld_log_factorial:                       // x0 k
    cmp x0, #126
    b.hs 1f
    add x10, x25, #2144
    add x10, x10, #4096
    ldr d0, [x10, x0, lsl #3]
    ret
1:  stp x29, x30, [sp, #-32]!
    mov x29, sp
    scvtf d0, x0
    str d0, [sp, #16]
    bl _log
    ldr d1, [sp, #16]
    fmov d2, #0.5
    fadd d2, d1, d2
    fnmsub d0, d2, d0, d1               // (k + 1/2) log k - k
    adr x9, Lk_twelfth
    ldp d3, d4, [x9]
    ldr d5, [x9, #16]
    fmov d6, #1.0
    fdiv d7, d6, d1
    fmul d4, d4, d1
    fmul d4, d4, d1
    fdiv d4, d6, d4
    fsub d3, d3, d4
    fmul d3, d7, d3
    fadd d3, d5, d3
    fadd d0, d0, d3
    ldp x29, x30, [sp], #32
    ret
Ld_old_ways:                            // the same of the legacy stream: the logarithm of gamma each time
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    str d8, [sp, #16]
    add x9, x27, #1
    scvtf d0, x9
    bl Ld_loggam
    fmov d8, d0
    ldr x9, [x26, #32]
    sub x9, x9, x27
    add x9, x9, #1
    scvtf d0, x9
    bl Ld_loggam
    fadd d8, d8, d0
    ldr x9, [x26, #40]
    sub x9, x9, x27
    add x9, x9, #1
    scvtf d0, x9
    bl Ld_loggam
    fadd d8, d8, d0
    ldr x9, [x26, #48]
    add x9, x9, x27
    add x9, x9, #1
    scvtf d0, x9
    bl Ld_loggam
    fadd d0, d8, d0
    ldr d8, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// pk_d_ways(x0 stream, x1 k, x3 -> as pk_d_ratios) -> d0
    .globl _pk_d_ways
    .p2align 4
_pk_d_ways:
    D_BEGIN
    mov x27, x22
    mov x22, #0
    ldr x9, [x19, #72]
    cbnz x9, 1f
    bl Ld_ways
    b 2f
1:  bl Ld_old_ways
2:  D_END

// pk_d_ratio_slot(x0 -> as pk_d_ratios, x1 good and bad, x2 the fewer of them, x3 the many, x4 m, x5 sample, x6 not 0: legacy)
// -> x0 the number that is most likely. g is still to be worked out
    .globl _pk_d_ratio_slot
    .p2align 4
_pk_d_ratio_slot:
    stp x2, x4, [x0, #32]
    sub x9, x3, x4
    str x9, [x0, #48]
    scvtf d0, x2
    scvtf d1, x1
    fdiv d2, d0, d1                     // p
    scvtf d3, x3
    fdiv d3, d3, d1                     // q
    scvtf d4, x4
    fmov d5, #0.5
    fmov d17, #1.0
    fmul d6, d4, d2
    fadd d6, d6, d5                     // a
    mov x9, x4
    cbz x6, 1f
    fmadd d6, d4, d2, d5
    fsub d3, d17, d2
    mov x9, x5
1:  sub x10, x1, x4
    scvtf d7, x10
    scvtf d16, x9
    fmul d7, d7, d16
    fmul d7, d7, d2
    fmul d7, d7, d3
    sub x10, x1, #1
    scvtf d16, x10
    fdiv d7, d7, d16
    fadd d7, d7, d5
    fsqrt d7, d7                        // c
    adr x10, Lk_ratios
    ldp d16, d18, [x10]
    fmadd d16, d16, d7, d18
    stp d6, d16, [x0]
    fmov d16, #16.0
    fmadd d16, d16, d7, d6
    frintm d16, d16
    cmp x4, x2
    csel x9, x4, x2, lt
    add x9, x9, #1
    scvtf d18, x9
    fcmp d18, d16
    fcsel d16, d18, d16, mi
    str d16, [x0, #24]
    add x9, x4, #1
    scvtf d0, x9
    add x9, x2, #1
    scvtf d1, x9
    fmul d0, d0, d1
    add x9, x1, #2
    scvtf d1, x9
    fdiv d0, d0, d1
    fcvtms x0, d0
    ret

// pk_d_ratios(x0 stream, x1 to, x2 how many, x3 -> [a][h][g][b][few][m][many - m]): hypergeometric by Stadlober's ratio
// of two uniform numbers
    .globl _pk_d_ratios
    .p2align 4
_pk_d_ratios:
    D_BEGIN
    cbz x23, 9f
    ldp d8, d9, [x26]
    ldp d10, d11, [x26, #16]
    ldr x28, [x19, #72]
1:  D_EVEN d0
    D_EVEN d1
    fmov d2, #0.5
    fsub d1, d1, d2
    fmul d1, d9, d1
    fdiv d1, d1, d0
    fadd d1, d8, d1
    fcmp d1, #0.0
    b.mi 1b
    fcmp d1, d11
    b.ge 1b
    fmov d12, d0
    fcvtms x27, d1
    cbnz x28, 3f
    bl Ld_ways
2:  fsub d13, d10, d0                   // t
    fmov d1, #4.0
    fmov d2, #3.0
    fsub d1, d1, d12
    fnmsub d1, d12, d1, d2
    fcmp d1, d13
    b.ls 4f
    fsub d1, d12, d13
    fmul d1, d12, d1
    fmov d2, #1.0
    fcmp d1, d2
    b.ge 1b
    fmov d0, d12
    bl _log
    fadd d0, d0, d0
    fcmp d0, d13
    b.hi 1b
4:  str x27, [x22], #8
    subs x23, x23, #1
    b.ne 1b
    b 9f
3:  bl Ld_old_ways
    b 2b
9:  D_END

// What CPython calls: the methods of _draws.py. Door i puts i behind the arguments and goes to what pk_d_go points to
    .globl _pk_d_doors
    .p2align 4
_pk_d_doors:
    .set D_i, 0
    .rept 96
    mov x4, #D_i
    b Ld_door
    .set D_i, D_i + 1
    .endr
Ld_door:
    adrp x9, _pk_d_go@PAGE
    ldr x9, [x9, _pk_d_go@PAGEOFF]
    br x9
    .section __DATA,__data
    .globl _pk_d_go
    .p2align 3
_pk_d_go:
    .quad 0
    .text

// The shuffles. pk_d_swaps(x0 p, x1 from, x2 down to, x3 draws of 32 bits, x4 how many, x5 -> where the first draw not used
// is put) -> the place it got to. The 64-bit number at each place from x1 down to x2 changes places with one below it or
// with itself, as the bits of a draw that can matter say. A draw that is too large counts for nothing; it makes the number
// change places with itself, so that nothing has to be guessed.
    .globl _pk_d_swaps
    .p2align 4
_pk_d_swaps:
    add x4, x3, x4, lsl #2
    cmp x1, x2
    b.lt 3f
    cbz x1, 3f
    clz x9, x1
    mov x10, #-1
    lsr x10, x10, x9                    // the mask
1:  cmp x3, x4
    b.eq 3f
    cmp x1, x2
    b.lt 3f
    ldr w11, [x3], #4
    and x11, x11, x10
    cmp x11, x1
    csel x12, x11, x1, ls
    cset x15, ls
    ldr x13, [x0, x1, lsl #3]
    ldr x14, [x0, x12, lsl #3]
    str x13, [x0, x12, lsl #3]
    str x14, [x0, x1, lsl #3]
    sub x1, x1, x15
    cmp x1, x10, lsr #1                 // one bit fewer is enough from here on
    b.hi 1b
    cbz x1, 3f
    lsr x10, x10, #1
    b 1b
3:  str x3, [x5]
    mov x0, x1
    ret
// pk_d_lemire_swaps: the same, the place chosen by Lemire's way: the upper half of a draw times the number of places
    .globl _pk_d_lemire_swaps
    .p2align 4
_pk_d_lemire_swaps:
    add x4, x3, x4, lsl #2
1:  cmp x3, x4
    b.eq 3f
    cmp x1, x2
    b.lt 3f
    cbz x1, 3f
    ldr w11, [x3], #4
    add x9, x1, #1
    mul x12, x11, x9
    cmp w12, w9
    b.lo 4f
2:  lsr x12, x12, #32
    ldr x13, [x0, x1, lsl #3]
    ldr x14, [x0, x12, lsl #3]
    str x13, [x0, x12, lsl #3]
    str x14, [x0, x1, lsl #3]
    sub x1, x1, #1
    b 1b
4:  mvn w13, w1                         // one of the few that would come too often?
    udiv w14, w13, w9
    msub w13, w14, w9, w13
    cmp w12, w13
    b.hs 2b
    b 1b
3:  str x3, [x5]
    mov x0, x1
    ret

// pk_d_floyd(x0 stream, x1 to, x2 how many, x3 of how many, x4 a table of 64-bit places, all -1, x5 their number less 1,
// a power of two less 1): different whole numbers, by Floyd's way: for each j from x3 - x2 on one from 0 to j, or j itself
// when that was there already
    .globl _pk_d_floyd
    .p2align 4
_pk_d_floyd:
    D_BEGIN
    cbz x23, 9f
    sub x6, x3, x2                      // j
    mov x27, x4
    mov x28, x5
1:  mov x8, x6
    cbz x6, 4f
    add x7, x6, #1
2:  bl Ld_32
    mul x8, x0, x7
    cmp w8, w7
    b.hs 3f
    mvn w12, w6
    udiv w13, w12, w7
    msub w12, w13, w7, w12
    cmp w8, w12
    b.lo 2b
3:  lsr x8, x8, #32
4:  and x9, x8, x28
5:  ldr x10, [x27, x9, lsl #3]
    cmp x10, x8
    b.eq 6f
    tbnz x10, #63, 7f
    add x9, x9, #1
    and x9, x9, x28
    b 5b
6:  mov x8, x6                          // there already: j, which cannot be
    and x9, x8, x28
61: ldr x10, [x27, x9, lsl #3]
    tbnz x10, #63, 7f
    add x9, x9, #1
    and x9, x9, x28
    b 61b
7:  str x8, [x27, x9, lsl #3]
    str x8, [x22], #8
    add x6, x6, #1
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_scaled_each(x0 p, x1 how many, x2 -> b, x3 -> a, x4 and x5 how many bytes from one to the next): b * x + a, rounded once
    .globl _pk_d_scaled_each
    .p2align 4
_pk_d_scaled_each:
    cbz x1, 9f
    cmp x4, #8
    ccmp x5, #8, #0, eq
    b.ne 3f
2:  subs x1, x1, #2
    b.lo 21f
    ldr q0, [x0]
    ldr q1, [x2], #16
    ldr q2, [x3], #16
    fmla v2.2d, v0.2d, v1.2d
    str q2, [x0], #16
    b.ne 2b
9:  ret
21: mov x1, #1
3:  ldr d0, [x0]
    ldr d1, [x2]
    ldr d2, [x3]
    add x2, x2, x4
    add x3, x3, x5
    fmadd d0, d0, d1, d2
    str d0, [x0], #8
    subs x1, x1, #1
    b.ne 3b
    ret
// pk_d_times_each(x0 p, x1 how many, x2 -> b, x3 how many bytes from one to the next): b * x
    .globl _pk_d_times_each
    .p2align 4
_pk_d_times_each:
    cbz x1, 9f
1:  ldr d0, [x0]
    ldr d1, [x2]
    add x2, x2, x3
    fmul d0, d1, d0
    str d0, [x0], #8
    subs x1, x1, #1
    b.ne 1b
9:  ret

// ---- 32-bit floats ----------------------------------------------------------------------------------
// A stream of 32-bit draws: +0 the next, +8 the end, +16 the state, +24 and +32 the tables (256 whole numbers k, 256 floats w
// and 256 floats f of 32 bits, then r and 1 / r), +40 the generator's loop, +48 room for 512 draws. Every number takes one at
// least, so that as many as are still to be made are never too many, and nothing has to be given back.
    .p2align 4
Ld_more_f:                              // only x16, x17 and the flags are lost
    stp x29, x30, [sp, #-208]!
    mov x29, sp
    stp x0, x1, [sp, #16]
    stp x2, x3, [sp, #32]
    stp x4, x5, [sp, #48]
    stp x6, x7, [sp, #64]
    stp x8, x9, [sp, #80]
    stp x10, x11, [sp, #96]
    stp x12, x13, [sp, #112]
    stp x14, x15, [sp, #128]
    stp d0, d1, [sp, #144]
    stp d2, d3, [sp, #160]
    stp d4, d5, [sp, #176]
    stp d6, d7, [sp, #192]
    mov x2, #512
    cmp x23, x2
    csel x2, x23, x2, lo
    ldr x1, [x19, #48]
    mov x20, x1
    add x21, x1, x2, lsl #2
    str x21, [x19, #8]
    ldr x0, [x19, #16]
    ldr x9, [x19, #40]
    blr x9
    ldp d6, d7, [sp, #192]
    ldp d4, d5, [sp, #176]
    ldp d2, d3, [sp, #160]
    ldp d0, d1, [sp, #144]
    ldp x14, x15, [sp, #128]
    ldp x12, x13, [sp, #112]
    ldp x10, x11, [sp, #96]
    ldp x8, x9, [sp, #80]
    ldp x6, x7, [sp, #64]
    ldp x4, x5, [sp, #48]
    ldp x2, x3, [sp, #32]
    ldp x0, x1, [sp, #16]
    ldp x29, x30, [sp], #208
    ret
.macro D_ANY_F
    cmp x20, x21
    b.ne 99f
    bl Ld_more_f
99:
.endm
.macro D_EVEN_F d
    D_ANY_F
    ldr w9, [x20], #4
    lsr w9, w9, #8
    ucvtf \d, w9, #24
.endm
.macro D_NORMAL_F                       // -> s0
    D_ANY_F
    ldr w9, [x20], #4
    and x10, x9, #255
    lsr w11, w9, #9
    add x13, x24, #1024
    ldr w12, [x24, x10, lsl #2]
    ldr s1, [x13, x10, lsl #2]
    ucvtf s0, w11
    fmul s0, s0, s1
    fneg s1, s0
    tst w9, #0x100
    fcsel s0, s1, s0, ne
    cmp w11, w12
    b.lo 98f
    bl Ld_normal_far_f
98:
.endm
.macro D_EXPONENTIAL_F
    D_ANY_F
    ldr w9, [x20], #4
    ubfx x10, x9, #1, #8
    lsr w11, w9, #9
    add x13, x25, #1024
    ldr w12, [x25, x10, lsl #2]
    ldr s1, [x13, x10, lsl #2]
    ucvtf s0, w11
    fmul s0, s0, s1
    cmp w11, w12
    b.lo 98f
    bl Ld_exponential_far_f
98:
.endm
    .p2align 4
Ld_normal_far_f:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    str x27, [sp, #16]
    stp d8, d9, [sp, #24]
    str d10, [sp, #40]
1:  mov w27, w11
    fmov s8, s0
    cbz x10, 5f
    add x12, x24, #2048
    add x12, x12, x10, lsl #2
    ldp s9, s10, [x12, #-4]
    fsub s9, s9, s10
    D_EVEN_F s1
    fmadd s9, s9, s1, s10
    fcvt d1, s8
    fmov d0, #-0.5
    fmul d0, d0, d1
    fmul d0, d0, d1
    bl _exp
    fcvt d1, s9
    fcmp d1, d0
    b.mi 7f
    D_ANY_F
    ldr w9, [x20], #4
    and x10, x9, #255
    lsr w11, w9, #9
    add x13, x24, #1024
    ldr w12, [x24, x10, lsl #2]
    ldr s1, [x13, x10, lsl #2]
    ucvtf s0, w11
    fmul s0, s0, s1
    fneg s1, s0
    tst w9, #0x100
    fcsel s0, s1, s0, ne
    cmp w11, w12
    b.hs 1b
    b 8f
5:  D_EVEN_F s0
    fneg s0, s0
    bl _log1pf
    ldr s1, [x24, #3076]
    fnmul s8, s1, s0
    D_EVEN_F s0
    fneg s0, s0
    bl _log1pf
    fneg s0, s0
    fadd s0, s0, s0
    fmul s1, s8, s8
    fcmp s0, s1
    b.le 5b
    ldr s1, [x24, #3072]
    fadd s8, s1, s8
    fneg s1, s8
    tst w27, #0x100
    fcsel s8, s1, s8, ne
7:  fmov s0, s8
8:  ldr d10, [sp, #40]
    ldp d8, d9, [sp, #24]
    ldr x27, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
    .p2align 4
Ld_exponential_far_f:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp d8, d9, [sp, #16]
    str d10, [sp, #32]
1:  fmov s8, s0
    cbz x10, 5f
    add x12, x25, #2048
    add x12, x12, x10, lsl #2
    ldp s9, s10, [x12, #-4]
    fsub s9, s9, s10
    D_EVEN_F s1
    fmadd s9, s9, s1, s10
    fneg s0, s0
    bl _expf
    fcmp s9, s0
    b.mi 7f
    D_ANY_F
    ldr w9, [x20], #4
    ubfx x10, x9, #1, #8
    lsr w11, w9, #9
    add x13, x25, #1024
    ldr w12, [x25, x10, lsl #2]
    ldr s1, [x13, x10, lsl #2]
    ucvtf s0, w11
    fmul s0, s0, s1
    cmp w11, w12
    b.hs 1b
    b 8f
5:  D_EVEN_F s0
    fneg s0, s0
    bl _log1pf
    ldr s1, [x25, #3072]
    fsub s8, s1, s0
7:  fmov s0, s8
8:  ldr d10, [sp, #32]
    ldp d8, d9, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
.macro D_BEGIN_F
    D_BEGIN
    ldp x24, x25, [x0, #24]
.endm

// pk_d_normals_f(x0 stream, x1 to, x2 how many), and the same for the others
    .globl _pk_d_normals_f
    .p2align 4
_pk_d_normals_f:
    D_BEGIN_F
    cbz x23, 9f
1:  D_NORMAL_F
    str s0, [x22], #4
    subs x23, x23, #1
    b.ne 1b
9:  D_END
    .globl _pk_d_exponentials_f
    .p2align 4
_pk_d_exponentials_f:
    D_BEGIN_F
    cbz x23, 9f
1:  D_EXPONENTIAL_F
    str s0, [x22], #4
    subs x23, x23, #1
    b.ne 1b
9:  D_END
    .globl _pk_d_inverses_f             // exponential numbers by the logarithm, which is asked for as a 64-bit float
    .p2align 4
_pk_d_inverses_f:
    D_BEGIN_F
    cbz x23, 9f
1:  D_EVEN_F s0
    fcvt d0, s0
    fneg d0, d0
    bl _log1p
    fneg d0, d0
    fcvt s0, d0
    str s0, [x22], #4
    subs x23, x23, #1
    b.ne 1b
9:  D_END
    .globl _pk_d_evens_f                // from the draws themselves, which are at x0: x1 how many
    .p2align 4
_pk_d_evens_f:
    subs x1, x1, #16
    b.lo 2f
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ushr v0.4s, v0.4s, #8
    ushr v1.4s, v1.4s, #8
    ushr v2.4s, v2.4s, #8
    ushr v3.4s, v3.4s, #8
    ucvtf v0.4s, v0.4s, #24
    ucvtf v1.4s, v1.4s, #24
    ucvtf v2.4s, v2.4s, #24
    ucvtf v3.4s, v3.4s, #24
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x1, x1, #16
    b.hs 1b
2:  adds x1, x1, #16
    b.eq 9f
3:  ldr w9, [x0]
    lsr w9, w9, #8
    ucvtf s0, w9, #24
    str s0, [x0], #4
    subs x1, x1, #1
    b.ne 3b
9:  ret
// pk_d_gammas_f(x0 stream, x1 to, x2 how many, x3 -> shapes as 64-bit floats, x4 how many bytes from one to the next)
    .globl _pk_d_gammas_f
    .p2align 4
_pk_d_gammas_f:
    D_BEGIN_F
    mov x28, x4
    cbz x23, 9f
1:  ldr d0, [x26]
    add x26, x26, x28
    fcvt s11, d0                        // the shape
    fmov s12, #1.0
    fcmp s11, s12
    b.eq 5f
    b.mi 4f
    mov w9, #0xaaab                     // a third
    movk w9, #0x3eaa, lsl #16
    fmov s0, w9
    fsub s9, s11, s0                    // b
    fmov s0, #9.0
    fmul s0, s0, s9
    fsqrt s0, s0
    fdiv s10, s12, s0                   // c
2:  D_NORMAL_F
    fmov s8, s0
    fmadd s11, s10, s0, s12
    fcmp s11, #0.0
    b.ls 2b
    fmul s0, s11, s11
    fmul s11, s0, s11
    D_EVEN_F s0
    fmul s1, s8, s8
    mov w9, #0x9724                     // 0.0331
    movk w9, #0x3d07, lsl #16
    fmov s2, w9
    fmul s2, s2, s1
    fmsub s2, s2, s1, s12
    fcmp s0, s2
    b.mi 3f
    bl _logf
    fmov s13, s0
    fmov s0, s11
    bl _logf
    fsub s1, s12, s11
    fadd s1, s1, s0
    fmul s1, s9, s1
    fmov s2, #0.5
    fmul s2, s2, s8
    fmadd s1, s2, s8, s1
    fcmp s13, s1
    b.pl 2b
3:  fmul s0, s9, s11
    b 8f
4:  fcmp s11, #0.0
    b.eq 6f
41: D_EVEN_F s8                         // below 1
    D_EXPONENTIAL_F
    fmov s9, s0
    fsub s1, s12, s11
    fcmp s8, s1
    b.hi 42f
    fdiv s1, s12, s11
    fmov s0, s8
    bl _powf
    fcmp s0, s9
    b.hi 41b
    b 8f
42: fsub s0, s12, s8
    fdiv s0, s0, s11
    bl _logf
    fneg s10, s0
    fsub s1, s12, s11
    fmadd s0, s11, s10, s1
    fdiv s1, s12, s11
    bl _powf
    fadd s1, s9, s10
    fcmp s0, s1
    b.hi 41b
    b 8f
5:  D_EXPONENTIAL_F
    b 8f
6:  movi d0, #0
8:  str s0, [x22], #4
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// ---- two more generators ----------------------------------------------------------------------------
// The rest are in _front.fast.s. (x0 state, x1 to, x2 how many), keeping x19 and on.
// pk_d_sfc64: a small chaotic one. Its state: +24 a, b, c, a counter
    .globl _pk_d_sfc64
    .p2align 4
_pk_d_sfc64:
    cbz x2, 9f
    ldp x3, x4, [x0, #24]
    ldp x5, x6, [x0, #40]
1:  add x7, x3, x4
    add x7, x7, x6
    add x6, x6, #1
    eor x3, x4, x4, lsr #11
    add x4, x5, x5, lsl #3
    ror x5, x5, #40
    add x5, x5, x7
    str x7, [x1], #8
    subs x2, x2, #1
    b.ne 1b
    stp x3, x4, [x0, #24]
    stp x5, x6, [x0, #40]
9:  ret
// pk_d_philox: ten rounds over a counter. +24 the counter (4 words), +56 the key (2), +72 the draws of the last one (4),
// +104 how many of those are used
    .globl _pk_d_philox
    .p2align 4
_pk_d_philox:
    cbz x2, 9f
    ldr x3, [x0, #104]
1:  cmp x3, #4
    b.eq 2f
    add x4, x0, #72
    ldr x5, [x4, x3, lsl #3]
    add x3, x3, #1
    str x5, [x1], #8
    subs x2, x2, #1
    b.ne 1b
    str x3, [x0, #104]
9:  ret
2:  ldp x4, x5, [x0, #24]
    ldp x6, x7, [x0, #40]
    adds x4, x4, #1
    adcs x5, x5, xzr
    adcs x6, x6, xzr
    adc x7, x7, xzr
    stp x4, x5, [x0, #24]
    stp x6, x7, [x0, #40]
    ldp x8, x9, [x0, #56]
    movz x10, #0x7c15                   // the multipliers and what is added to the key
    movk x10, #0x7f4a, lsl #16
    movk x10, #0x79b9, lsl #32
    movk x10, #0x9e37, lsl #48
    movz x11, #0xa73b
    movk x11, #0x84ca, lsl #16
    movk x11, #0xae85, lsl #32
    movk x11, #0xbb67, lsl #48
    ldr x12, Lk_philox
    ldr x13, Lk_philox + 8
    mov x14, #10
3:  umulh x15, x12, x4
    mul x16, x12, x4
    umulh x17, x13, x6
    mul x3, x13, x6
    eor x4, x17, x5
    eor x4, x4, x8
    eor x6, x15, x7
    eor x6, x6, x9
    mov x5, x3
    mov x7, x16
    add x8, x8, x10
    add x9, x9, x11
    subs x14, x14, #1
    b.ne 3b
    stp x4, x5, [x0, #72]
    stp x6, x7, [x0, #88]
    mov x3, #0
    b 1b
// pk_d_halves(x0 state, x1 to, x2 how many): draws of 32 bits of these two: the low half of a draw first, the other kept
    .globl _pk_d_halves
    .p2align 4
_pk_d_halves:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    adr x22, _pk_d_sfc64
    adr x9, _pk_d_philox
    ldr x10, [x0]
    cmp x10, #5
    csel x22, x9, x22, eq
    cbz x21, 9f
    ldr x9, [x19, #8]
    cbz x9, 1f
    ldr x9, [x19, #16]
    str xzr, [x19, #8]
    str w9, [x20], #4
    subs x21, x21, #1
    b.eq 9f
1:  lsr x2, x21, #1
    cbz x2, 2f
    mov x0, x19
    mov x1, x20
    blr x22
    bic x9, x21, #1
    add x20, x20, x9, lsl #2
    ldur w9, [x20, #-4]                 // the half used last stays in the state, as NumPy leaves it
    str x9, [x19, #16]
2:  tbz x21, #0, 9f
    mov x0, x19
    add x1, sp, #48
    mov x2, #1
    blr x22
    ldr x9, [sp, #48]
    str w9, [x20]
    lsr x9, x9, #32
    mov x10, #1
    stp x10, x9, [x19, #8]
9:  ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// pk_d_count(x0 stream, x1 a row of counts, x2 how many are taken, x3 the balls, each the place of its color, x4 how many
// those are): that many are shuffled to the front and counted
    .globl _pk_d_count
    .p2align 4
_pk_d_count:
    D_BEGIN
    cbz x23, 9f
    sub x27, x4, #1                     // the last that can be chosen, from here
1:  mov x0, #0
    cbz x27, 3f
    clz x4, x27
    mov x5, #-1
    lsr x5, x5, x4
2:  bl Ld_32
    and x0, x0, x5
    cmp x0, x27
    b.hi 2b
3:  ldr x1, [x26, x0, lsl #3]
    ldr x2, [x26]
    str x2, [x26, x0, lsl #3]
    str x1, [x26], #8
    ldr x2, [x22, x1, lsl #3]
    add x2, x2, #1
    str x2, [x22, x1, lsl #3]
    sub x27, x27, #1
    subs x23, x23, #1
    b.ne 1b
9:  D_END

// pk_d_gather(x0 to, x1 from, x2 places, x3 how many, x4 bytes of an item, 1, 2, 4 or 8)
    .globl _pk_d_gather
    .p2align 4
_pk_d_gather:
    cbz x3, 9f
    cmp x4, #2
    b.lo 1f
    b.eq 2f
    cmp x4, #8
    b.eq 8f
4:  ldr x9, [x2], #8
    ldr w10, [x1, x9, lsl #2]
    str w10, [x0], #4
    subs x3, x3, #1
    b.ne 4b
9:  ret
1:  ldr x9, [x2], #8
    ldrb w10, [x1, x9]
    strb w10, [x0], #1
    subs x3, x3, #1
    b.ne 1b
    ret
2:  ldr x9, [x2], #8
    ldrh w10, [x1, x9, lsl #1]
    strh w10, [x0], #2
    subs x3, x3, #1
    b.ne 2b
    ret
8:  ldr x9, [x2], #8
    ldr x10, [x1, x9, lsl #3]
    str x10, [x0], #8
    subs x3, x3, #1
    b.ne 8b
    ret
