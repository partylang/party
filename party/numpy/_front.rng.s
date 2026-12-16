// PyTorch's random numbers, by hand, for ARM64 with NEON: the mt19937 generator and the
// steps from its words to uniform, normal and the other numbers, with PyTorch's bits.
//
// The C calling convention: arguments in x0.. and d0.., x19-x28 and d8-d15 given back as
// they were, x18 not touched. Pointers need no alignment; every count may be 0.

    .section __TEXT,__text,regular,pure_instructions

    .set RK_OFF, 0
    .set RK_EXPM, 16
    .set RK_LN2, 32
    .set RK_LEPS, 48
    .set RK_L3, 64
    .set RK_L5, 80
    .set RK_L7, 96
    .set RK_L9, 112
    .set RK_L11, 128
    .set RK_L13, 144
    .set RK_L15, 160
    .set RK_TAU, 176
    .set RK_TOPI, 192
    .set RK_PIO2, 208
    .set RK_PIO2L, 224
    .set RK_SEPS, 240
    .set RK_S1, 256
    .set RK_S2, 272
    .set RK_S3, 288
    .set RK_S4, 304
    .set RK_S5, 320
    .set RK_S6, 336
    .set RK_C1, 352
    .set RK_C2, 368
    .set RK_C3, 384
    .set RK_C4, 400
    .set RK_C5, 416
    .set RK_C6, 432

.macro R_ENTER name
    .globl _pk_r_\name
    .p2align 4
_pk_r_\name:
.endm

// ---- the generator -----------------------------------------------------------------------

// Four new words: v31 = 0x80000000, v30 = 1, v29 = 0x9908b0df
.macro R_MIX out, a, b, m
    bit \b\().16b, \a\().16b, v31.16b       // the top bit of one word, the rest of the next
    cmtst \out\().4s, \b\().4s, v30.4s
    ushr \b\().4s, \b\().4s, #1
    and \out\().16b, \out\().16b, v29.16b
    eor \b\().16b, \b\().16b, \m\().16b
    eor \out\().16b, \out\().16b, \b\().16b
.endm

.macro R_ONE at, next, far          // one new word, for the ends
    ldr w3, [x0, #\at * 4]
    ldr w4, [x0, #\next * 4]
    ldr w5, [x0, #\far * 4]
    bfxil w3, w4, #0, #31
    and w4, w3, #1
    eor w5, w5, w3, lsr #1
    mul w4, w4, w6
    eor w5, w5, w4
    str w5, [x0, #\at * 4]
.endm

// pk_r_twist(words): the 624 words become the next 624.
R_ENTER twist
    movi v31.4s, #0x80, lsl #24
    movi v30.4s, #1
    mov w6, #0xb0df
    movk w6, #0x9908, lsl #16
    dup v29.4s, w6
    mov x1, x0
    add x2, x0, #397 * 4
    mov w7, #14                     // words 0 to 223
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldur q4, [x1, #4]
    ldur q5, [x1, #20]
    ldur q6, [x1, #36]
    ldur q7, [x1, #52]
    ldp q16, q17, [x2], #32
    ldp q18, q19, [x2], #32
    R_MIX v20, v0, v4, v16
    R_MIX v21, v1, v5, v17
    R_MIX v22, v2, v6, v18
    R_MIX v23, v3, v7, v19
    stp q20, q21, [x1], #32
    stp q22, q23, [x1], #32
    subs w7, w7, #1
    b.ne 1b
    R_ONE 224, 225, 621
    R_ONE 225, 226, 622
    R_ONE 226, 227, 623
    add x1, x0, #227 * 4
    mov x2, x0
    mov w7, #24                     // words 227 to 610
2:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldur q4, [x1, #4]
    ldur q5, [x1, #20]
    ldur q6, [x1, #36]
    ldur q7, [x1, #52]
    ldp q16, q17, [x2], #32
    ldp q18, q19, [x2], #32
    R_MIX v20, v0, v4, v16
    R_MIX v21, v1, v5, v17
    R_MIX v22, v2, v6, v18
    R_MIX v23, v3, v7, v19
    stp q20, q21, [x1], #32
    stp q22, q23, [x1], #32
    subs w7, w7, #1
    b.ne 2b
    mov w7, #3                      // and 611 to 622
3:  ldr q0, [x1]
    ldur q4, [x1, #4]
    ldr q16, [x2], #16
    R_MIX v20, v0, v4, v16
    str q20, [x1], #16
    subs w7, w7, #1
    b.ne 3b
    R_ONE 623, 0, 396
    ret

.macro R_TEMPER r, t
    ushr \t\().4s, \r\().4s, #11
    eor \r\().16b, \r\().16b, \t\().16b
    shl \t\().4s, \r\().4s, #7
    and \t\().16b, \t\().16b, v30.16b
    eor \r\().16b, \r\().16b, \t\().16b
    shl \t\().4s, \r\().4s, #15
    and \t\().16b, \t\().16b, v31.16b
    eor \r\().16b, \r\().16b, \t\().16b
    ushr \t\().4s, \r\().4s, #18
    eor \r\().16b, \r\().16b, \t\().16b
.endm

// pk_r_temper(to, words, n): the numbers that n of the words are given out as.
R_ENTER temper
    mov w4, #0x5680
    movk w4, #0x9d2c, lsl #16
    dup v30.4s, w4
    mov w4, #0xefc60000
    dup v31.4s, w4
    subs x2, x2, #16
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    R_TEMPER v0, v4
    R_TEMPER v1, v5
    R_TEMPER v2, v6
    R_TEMPER v3, v7
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x2, x2, #16
    b.hs 1b
2:  adds x2, x2, #16
    b.eq 4f
3:  ldr s0, [x1], #4
    R_TEMPER v0, v4
    str s0, [x0], #4
    subs x2, x2, #1
    b.ne 3b
4:  ret

// ---- evenly spread -----------------------------------------------------------------------

// pk_r_uniform_f4(to, words, n, {span, base, end, start}): base + span * the low 24 bits of a word
// / 2^24, rounded once; what comes out as the end becomes the start.
R_ENTER uniform_f4
    ld4r {v28.4s, v29.4s, v30.4s, v31.4s}, [x3]
    subs x2, x2, #16
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    mov v4.16b, v29.16b
    mov v5.16b, v29.16b
    mov v6.16b, v29.16b
    mov v7.16b, v29.16b
    bic v0.4s, #0xff, lsl #24
    bic v1.4s, #0xff, lsl #24
    bic v2.4s, #0xff, lsl #24
    bic v3.4s, #0xff, lsl #24
    ucvtf v0.4s, v0.4s, #24
    ucvtf v1.4s, v1.4s, #24
    ucvtf v2.4s, v2.4s, #24
    ucvtf v3.4s, v3.4s, #24
    fmla v4.4s, v0.4s, v28.4s
    fmla v5.4s, v1.4s, v28.4s
    fmla v6.4s, v2.4s, v28.4s
    fmla v7.4s, v3.4s, v28.4s
    fcmeq v0.4s, v4.4s, v30.4s
    fcmeq v1.4s, v5.4s, v30.4s
    fcmeq v2.4s, v6.4s, v30.4s
    fcmeq v3.4s, v7.4s, v30.4s
    bit v4.16b, v31.16b, v0.16b
    bit v5.16b, v31.16b, v1.16b
    bit v6.16b, v31.16b, v2.16b
    bit v7.16b, v31.16b, v3.16b
    stp q4, q5, [x0], #32
    stp q6, q7, [x0], #32
    subs x2, x2, #16
    b.hs 1b
2:  adds x2, x2, #16
    b.eq 4f
3:  ldr s0, [x1], #4
    mov v4.16b, v29.16b
    bic v0.4s, #0xff, lsl #24
    ucvtf v0.4s, v0.4s, #24
    fmla v4.4s, v0.4s, v28.4s
    fcmeq v0.4s, v4.4s, v30.4s
    bit v4.16b, v31.16b, v0.16b
    str s4, [x0], #4
    subs x2, x2, #1
    b.ne 3b
4:  ret

.macro R_WIDE r                     // two words to a number below 2^53: the first on top. v27 = 2^53 - 1
    rev64 \r\().4s, \r\().4s
    and \r\().16b, \r\().16b, v27.16b
    ucvtf \r\().2d, \r\().2d, #53
.endm

// pk_r_uniform_f8(to, pairs of words, n, {span, base, end, start}): the same from 53 bits.
R_ENTER uniform_f8
    ld4r {v28.2d, v29.2d, v30.2d, v31.2d}, [x3]
    mov x4, #0x1fffffffffffff
    dup v27.2d, x4
    subs x2, x2, #4
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    R_WIDE v0
    R_WIDE v1
    mov v4.16b, v29.16b
    mov v5.16b, v29.16b
    fmla v4.2d, v0.2d, v28.2d
    fmla v5.2d, v1.2d, v28.2d
    fcmeq v0.2d, v4.2d, v30.2d
    fcmeq v1.2d, v5.2d, v30.2d
    bit v4.16b, v31.16b, v0.16b
    bit v5.16b, v31.16b, v1.16b
    stp q4, q5, [x0], #32
    subs x2, x2, #4
    b.hs 1b
2:  adds x2, x2, #4
    b.eq 4f
3:  ldr d0, [x1], #8
    R_WIDE v0
    mov v4.16b, v29.16b
    fmla v4.2d, v0.2d, v28.2d
    fcmeq v0.2d, v4.2d, v30.2d
    bit v4.16b, v31.16b, v0.16b
    str d4, [x0], #8
    subs x2, x2, #1
    b.ne 3b
4:  ret

// ---- yes or no ---------------------------------------------------------------------------

// pk_r_below_f4(to, pairs of words, n, {chance, value}; both float64, the value then a float32):
// the value where a uniform float64 is below the chance, 0 elsewhere.
R_ENTER below_f4
    ldp d28, d29, [x3]
    dup v28.2d, v28.d[0]
    fcvt s29, d29
    dup v29.4s, v29.s[0]
    mov x4, #0x1fffffffffffff
    dup v27.2d, x4
    subs x2, x2, #8
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    R_WIDE v0
    R_WIDE v1
    R_WIDE v2
    R_WIDE v3
    fcmgt v0.2d, v28.2d, v0.2d
    fcmgt v1.2d, v28.2d, v1.2d
    fcmgt v2.2d, v28.2d, v2.2d
    fcmgt v3.2d, v28.2d, v3.2d
    uzp1 v0.4s, v0.4s, v1.4s
    uzp1 v2.4s, v2.4s, v3.4s
    and v0.16b, v0.16b, v29.16b
    and v2.16b, v2.16b, v29.16b
    stp q0, q2, [x0], #32
    subs x2, x2, #8
    b.hs 1b
2:  adds x2, x2, #8
    b.eq 4f
3:  ldr d0, [x1], #8
    R_WIDE v0
    fcmgt v0.2d, v28.2d, v0.2d
    and v0.16b, v0.16b, v29.16b
    str s0, [x0], #4
    subs x2, x2, #1
    b.ne 3b
4:  ret

// pk_r_below_f8(to, pairs of words, n, {chance, value}): the same into float64.
R_ENTER below_f8
    ld2r {v28.2d, v29.2d}, [x3]
    mov x4, #0x1fffffffffffff
    dup v27.2d, x4
    subs x2, x2, #4
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    R_WIDE v0
    R_WIDE v1
    fcmgt v0.2d, v28.2d, v0.2d
    fcmgt v1.2d, v28.2d, v1.2d
    and v0.16b, v0.16b, v29.16b
    and v1.16b, v1.16b, v29.16b
    stp q0, q1, [x0], #32
    subs x2, x2, #4
    b.hs 1b
2:  adds x2, x2, #4
    b.eq 4f
3:  ldr d0, [x1], #8
    R_WIDE v0
    fcmgt v0.2d, v28.2d, v0.2d
    and v0.16b, v0.16b, v29.16b
    str d0, [x0], #8
    subs x2, x2, #1
    b.ne 3b
4:  ret

// pk_r_chance_f4(to, words, n, chances): 1 where a uniform float32 is below its own chance.
R_ENTER chance_f4
    fmov v29.4s, #1.0
    subs x2, x2, #8
    b.lo 2f
1:  ldp q0, q1, [x1], #32
    ldp q2, q3, [x3], #32
    bic v0.4s, #0xff, lsl #24
    bic v1.4s, #0xff, lsl #24
    ucvtf v0.4s, v0.4s, #24
    ucvtf v1.4s, v1.4s, #24
    fcmgt v0.4s, v2.4s, v0.4s
    fcmgt v1.4s, v3.4s, v1.4s
    and v0.16b, v0.16b, v29.16b
    and v1.16b, v1.16b, v29.16b
    stp q0, q1, [x0], #32
    subs x2, x2, #8
    b.hs 1b
2:  adds x2, x2, #8
    b.eq 4f
3:  ldr s0, [x1], #4
    ldr s2, [x3], #4
    bic v0.4s, #0xff, lsl #24
    ucvtf v0.4s, v0.4s, #24
    fcmgt v0.4s, v2.4s, v0.4s
    and v0.16b, v0.16b, v29.16b
    str s0, [x0], #4
    subs x2, x2, #1
    b.ne 3b
4:  ret

// pk_r_chance_f8(to, pairs of words, n, chances): the same in float64.
R_ENTER chance_f8
    fmov v29.2d, #1.0
    mov x4, #0x1fffffffffffff
    dup v27.2d, x4
    cbz x2, 2f
1:  ldr d0, [x1], #8
    ldr d2, [x3], #8
    R_WIDE v0
    fcmgt v0.2d, v2.2d, v0.2d
    and v0.16b, v0.16b, v29.16b
    str d0, [x0], #8
    subs x2, x2, #1
    b.ne 1b
2:  ret

// ---- whole numbers -----------------------------------------------------------------------

// pk_r_whole(to, words, n, span, base): base + a word % span, as int64; the span fits 32 bits.
R_ENTER whole
    subs x2, x2, #2
    b.lo 2f
1:  ldp w5, w6, [x1], #8
    udiv w7, w5, w3
    udiv w8, w6, w3
    msub w5, w7, w3, w5
    msub w6, w8, w3, w6
    add x5, x4, w5, uxtw
    add x6, x4, w6, uxtw
    stp x5, x6, [x0], #16
    subs x2, x2, #2
    b.hs 1b
2:  tbz x2, #0, 3f
    ldr w5, [x1]
    udiv w7, w5, w3
    msub w5, w7, w3, w5
    add x5, x4, w5, uxtw
    str x5, [x0]
3:  ret

// pk_r_whole64(to, pairs of words, n, span, base): the same from 64 bits; span 0 is 2^64.
R_ENTER whole64
    cbz x2, 2f
1:  ldr x5, [x1], #8
    ror x5, x5, #32
    udiv x7, x5, x3
    msub x5, x7, x3, x5
    add x5, x5, x4
    str x5, [x0], #8
    subs x2, x2, #1
    b.ne 1b
2:  ret

// pk_r_swaps(order, words, count, left): the next `count` steps of a shuffle: the first of the
// `left` numbers at `order` changes places with one of them, then the same with the rest.
R_ENTER swaps
    cbz x2, 2f
1:  ldr w5, [x1], #4
    udiv w7, w5, w3
    msub w5, w7, w3, w5
    ldr x6, [x0]
    ldr x7, [x0, w5, uxtw #3]
    str x6, [x0, w5, uxtw #3]
    str x7, [x0], #8
    sub w3, w3, #1
    subs x2, x2, #1
    b.ne 1b
2:  ret

// ---- with the C library, one number at a time -----------------------------------------------

// pk_r_log1p(to, pairs of words, n, {scale}): scale * log1p(-a uniform float64); `to` may be the words.
R_ENTER log1p
    cbz x2, 2f
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    str d8, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    ldr d8, [x3]
1:  ldr x5, [x20], #8
    ror x5, x5, #32
    and x5, x5, #0x1fffffffffffff
    ucvtf d0, x5, #53
    fneg d0, d0
    bl _log1p
    fmul d0, d0, d8
    str d0, [x19], #8
    subs x21, x21, #1
    b.ne 1b
    ldr d8, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
2:  ret

// pk_r_normal_f8(x, blocks, {mean, std}): blocks of 16 uniform float64 to normal ones, in place: the
// first 8 with the last 8 in pairs.
R_ENTER normal_f8
    cbz x1, 3f
    stp x29, x30, [sp, #-80]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    stp d8, d9, [sp, #48]
    str d10, [sp, #64]
    mov x19, x0
    mov x20, x1
    ldp d8, d9, [x2]
1:  mov w21, #8
2:  ldr d0, [x19]
    fmov d1, #1.0
    fsub d0, d1, d0
    bl _log
    fmov d1, #-2.0
    fmul d0, d0, d1
    fsqrt d10, d0
    ldr d0, [x19, #64]
    adrp x9, R_K@PAGE
    add x9, x9, R_K@PAGEOFF
    ldr d1, [x9, #RK_TAU]
    fmul d0, d0, d1
    bl ___sincos_stret
    fmul d1, d1, d10
    fmul d0, d0, d10
    fmadd d1, d1, d9, d8
    fmadd d0, d0, d9, d8
    str d1, [x19]
    str d0, [x19, #64]
    add x19, x19, #8
    subs w21, w21, #1
    b.ne 2b
    add x19, x19, #64
    subs x20, x20, #1
    b.ne 1b
    ldr d10, [sp, #64]
    ldp d8, d9, [sp, #48]
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #80
3:  ret

// ---- float32 normals ----------------------------------------------------------------------
// PyTorch takes the logarithm, the sine and the cosine from the C library, whose float32 ones are
// the exact value rounded, but for about 1 number in 3,600, where the exact value lies close to the
// middle between two float32 and the library comes out on the other side. Here they are worked
// out four at a time in float64; where one lies that close, the library is asked.

    .section __TEXT,__const
    .p2align 4
    .globl _pk_r_plain
_pk_r_plain:                            // a span of 1 from 0 to 1
    .double 1.0, 0.0, 1.0, 0.0
R_K:
    .quad 0x3fe6a09e667f3bcd, 0x3fe6a09e667f3bcd
    .quad 0xfff0000000000000, 0xfff0000000000000
    .quad 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef
    .quad 0x3dc0000000000000, 0x3dc0000000000000
    .quad 0x3fd5555555555555, 0x3fd5555555555555
    .quad 0x3fc999999999999a, 0x3fc999999999999a
    .quad 0x3fc2492492492492, 0x3fc2492492492492
    .quad 0x3fbc71c71c71c71c, 0x3fbc71c71c71c71c
    .quad 0x3fb745d1745d1746, 0x3fb745d1745d1746
    .quad 0x3fb3b13b13b13b14, 0x3fb3b13b13b13b14
    .quad 0x3fb1111111111111, 0x3fb1111111111111
    .quad 0x401921fb54442d18, 0x401921fb54442d18
    .quad 0x3fe45f306dc9c883, 0x3fe45f306dc9c883
    .quad 0x3ff921fb54442d18, 0x3ff921fb54442d18
    .quad 0x3c91a62633145c07, 0x3c91a62633145c07
    .quad 0x3de0000000000000, 0x3de0000000000000
    .quad 0xbfc5555555555555, 0xbfc5555555555555
    .quad 0x3f81111111111111, 0x3f81111111111111
    .quad 0xbf2a01a01a01a01a, 0xbf2a01a01a01a01a
    .quad 0x3ec71de3a556c734, 0x3ec71de3a556c734
    .quad 0xbe5ae64567f544e4, 0xbe5ae64567f544e4
    .quad 0x3de6124613a86d09, 0x3de6124613a86d09
    .quad 0x3fa5555555555555, 0x3fa5555555555555
    .quad 0xbf56c16c16c16c17, 0xbf56c16c16c16c17
    .quad 0x3efa01a01a01a01a, 0x3efa01a01a01a01a
    .quad 0xbe927e4fb7789f5c, 0xbe927e4fb7789f5c
    .quad 0x3e21eed8eff8d898, 0x3e21eed8eff8d898
    .quad 0xbda93974a8c07c9d, 0xbda93974a8c07c9d
    .section __TEXT,__text,regular,pure_instructions


// pk_r_normal_f4(x, blocks, {mean, std; float32}): blocks of 16 uniform float32 to normal ones, in
// place: the first 8 with the last 8 in pairs.
R_ENTER normal_f4
    cbz x1, 9f
    stp x29, x30, [sp, #-112]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp d8, d9, [sp, #48]
    stp d10, d11, [sp, #64]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov w22, #2
    adrp x9, R_K@PAGE
    add x9, x9, R_K@PAGEOFF
1:  ldr q0, [x19]                       // the logarithm of 1 - u
    ldr q1, [x19, #32]
    fmov v2.4s, #1.0
    fsub v0.4s, v2.4s, v0.4s
    fcvtl v2.2d, v0.2s
    fcvtl2 v3.2d, v0.4s
    ldr q16, [x9, #RK_OFF]
    ldr q17, [x9, #RK_EXPM]
    sub v4.2d, v2.2d, v16.2d            // 2^e * m, m from sqrt(1/2) to sqrt(2)
    sub v5.2d, v3.2d, v16.2d
    and v6.16b, v4.16b, v17.16b
    and v7.16b, v5.16b, v17.16b
    sub v2.2d, v2.2d, v6.2d
    sub v3.2d, v3.2d, v7.2d
    sshr v4.2d, v4.2d, #52
    sshr v5.2d, v5.2d, #52
    scvtf v4.2d, v4.2d
    scvtf v5.2d, v5.2d
    fmov v16.2d, #1.0
    fsub v6.2d, v2.2d, v16.2d
    fsub v7.2d, v3.2d, v16.2d
    fadd v2.2d, v2.2d, v16.2d
    fadd v3.2d, v3.2d, v16.2d
    fdiv v6.2d, v6.2d, v2.2d
    fdiv v7.2d, v7.2d, v3.2d
    fmul v2.2d, v6.2d, v6.2d
    fmul v3.2d, v7.2d, v7.2d
    fadd v6.2d, v6.2d, v6.2d
    fadd v7.2d, v7.2d, v7.2d
    ldr q18, [x9, #RK_L15]
    mov v19.16b, v18.16b
    ldr q20, [x9, #RK_L13]
    mov v21.16b, v20.16b
    fmla v20.2d, v18.2d, v2.2d
    fmla v21.2d, v19.2d, v3.2d
    ldr q18, [x9, #RK_L11]
    mov v19.16b, v18.16b
    fmla v18.2d, v20.2d, v2.2d
    fmla v19.2d, v21.2d, v3.2d
    ldr q20, [x9, #RK_L9]
    mov v21.16b, v20.16b
    fmla v20.2d, v18.2d, v2.2d
    fmla v21.2d, v19.2d, v3.2d
    ldr q18, [x9, #RK_L7]
    mov v19.16b, v18.16b
    fmla v18.2d, v20.2d, v2.2d
    fmla v19.2d, v21.2d, v3.2d
    ldr q20, [x9, #RK_L5]
    mov v21.16b, v20.16b
    fmla v20.2d, v18.2d, v2.2d
    fmla v21.2d, v19.2d, v3.2d
    ldr q18, [x9, #RK_L3]
    mov v19.16b, v18.16b
    fmla v18.2d, v20.2d, v2.2d
    fmla v19.2d, v21.2d, v3.2d
    fmul v2.2d, v18.2d, v2.2d
    fmul v3.2d, v19.2d, v3.2d
    ldr q16, [x9, #RK_LN2]
    fmla v6.2d, v6.2d, v2.2d
    fmla v7.2d, v7.2d, v3.2d
    fmla v6.2d, v4.2d, v16.2d
    fmla v7.2d, v5.2d, v16.2d
    ldr q16, [x9, #RK_LEPS]
    fsub v2.2d, v6.2d, v16.2d
    fsub v3.2d, v7.2d, v16.2d
    fadd v6.2d, v6.2d, v16.2d
    fadd v7.2d, v7.2d, v16.2d
    fcvtn v2.2s, v2.2d
    fcvtn2 v2.4s, v3.2d
    fcvtn v6.2s, v6.2d
    fcvtn2 v6.4s, v7.2d
    cmeq v31.4s, v2.4s, v6.4s           // all ones where the library can only say the same
    fmov v3.4s, #-2.0
    fmul v2.4s, v2.4s, v3.4s
    fsqrt v30.4s, v2.4s                 // the radius
    ldr q16, [x9, #RK_TAU]                 // the angle
    fcvtl v2.2d, v1.2s
    fcvtl2 v3.2d, v1.4s
    fmul v2.2d, v2.2d, v16.2d
    fmul v3.2d, v3.2d, v16.2d
    fcvtn v2.2s, v2.2d
    fcvtn v3.2s, v3.2d
    fcvtl v2.2d, v2.2s
    fcvtl v3.2d, v3.2s
    ldr q16, [x9, #RK_TOPI]
    fmul v4.2d, v2.2d, v16.2d
    fmul v5.2d, v3.2d, v16.2d
    frintn v4.2d, v4.2d
    frintn v5.2d, v5.2d
    ldr q16, [x9, #RK_PIO2]
    fmls v2.2d, v4.2d, v16.2d
    fmls v3.2d, v5.2d, v16.2d
    ldr q16, [x9, #RK_PIO2L]
    fmls v2.2d, v4.2d, v16.2d
    fmls v3.2d, v5.2d, v16.2d
    fcvtzs v4.2d, v4.2d
    fcvtzs v5.2d, v5.2d
    fmul v6.2d, v2.2d, v2.2d
    fmul v7.2d, v3.2d, v3.2d
    ldr q18, [x9, #RK_S6]
    mov v19.16b, v18.16b
    ldr q20, [x9, #RK_S5]
    mov v21.16b, v20.16b
    fmla v20.2d, v18.2d, v6.2d
    fmla v21.2d, v19.2d, v7.2d
    ldr q18, [x9, #RK_S4]
    mov v19.16b, v18.16b
    fmla v18.2d, v20.2d, v6.2d
    fmla v19.2d, v21.2d, v7.2d
    ldr q20, [x9, #RK_S3]
    mov v21.16b, v20.16b
    fmla v20.2d, v18.2d, v6.2d
    fmla v21.2d, v19.2d, v7.2d
    ldr q18, [x9, #RK_S2]
    mov v19.16b, v18.16b
    fmla v18.2d, v20.2d, v6.2d
    fmla v19.2d, v21.2d, v7.2d
    ldr q20, [x9, #RK_S1]
    mov v21.16b, v20.16b
    fmla v20.2d, v18.2d, v6.2d
    fmla v21.2d, v19.2d, v7.2d
    fmul v16.2d, v20.2d, v6.2d
    fmul v17.2d, v21.2d, v7.2d
    fmla v2.2d, v2.2d, v16.2d           // the sine
    fmla v3.2d, v3.2d, v17.2d
    ldr q18, [x9, #RK_C6]
    mov v19.16b, v18.16b
    ldr q20, [x9, #RK_C5]
    mov v21.16b, v20.16b
    fmla v20.2d, v18.2d, v6.2d
    fmla v21.2d, v19.2d, v7.2d
    ldr q18, [x9, #RK_C4]
    mov v19.16b, v18.16b
    fmla v18.2d, v20.2d, v6.2d
    fmla v19.2d, v21.2d, v7.2d
    ldr q20, [x9, #RK_C3]
    mov v21.16b, v20.16b
    fmla v20.2d, v18.2d, v6.2d
    fmla v21.2d, v19.2d, v7.2d
    ldr q18, [x9, #RK_C2]
    mov v19.16b, v18.16b
    fmla v18.2d, v20.2d, v6.2d
    fmla v19.2d, v21.2d, v7.2d
    ldr q20, [x9, #RK_C1]
    mov v21.16b, v20.16b
    fmla v20.2d, v18.2d, v6.2d
    fmla v21.2d, v19.2d, v7.2d
    fmov v22.2d, #-0.5
    fmov v23.2d, #-0.5
    fmla v22.2d, v20.2d, v6.2d
    fmla v23.2d, v21.2d, v7.2d
    fmov v16.2d, #1.0
    fmov v17.2d, #1.0
    fmla v16.2d, v22.2d, v6.2d          // the cosine
    fmla v17.2d, v23.2d, v7.2d
    mov x10, #1
    dup v24.2d, x10
    cmtst v18.2d, v4.2d, v24.2d         // an odd quarter: they change places
    cmtst v19.2d, v5.2d, v24.2d
    mov v20.16b, v18.16b
    mov v21.16b, v19.16b
    bsl v18.16b, v16.16b, v2.16b        // the sine, but for its sign
    bsl v19.16b, v17.16b, v3.16b
    bsl v20.16b, v2.16b, v16.16b        // the cosine
    bsl v21.16b, v3.16b, v17.16b
    add v22.2d, v4.2d, v24.2d
    add v23.2d, v5.2d, v24.2d
    ushr v4.2d, v4.2d, #1
    ushr v5.2d, v5.2d, #1
    ushr v22.2d, v22.2d, #1
    ushr v23.2d, v23.2d, #1
    shl v4.2d, v4.2d, #63
    shl v5.2d, v5.2d, #63
    shl v22.2d, v22.2d, #63
    shl v23.2d, v23.2d, #63
    eor v18.16b, v18.16b, v4.16b
    eor v19.16b, v19.16b, v5.16b
    eor v20.16b, v20.16b, v22.16b
    eor v21.16b, v21.16b, v23.16b
    ldr q16, [x9, #RK_SEPS]
    fmul v2.2d, v18.2d, v16.2d
    fmul v3.2d, v19.2d, v16.2d
    fmul v4.2d, v20.2d, v16.2d
    fmul v5.2d, v21.2d, v16.2d
    fsub v6.2d, v18.2d, v2.2d
    fsub v7.2d, v19.2d, v3.2d
    fsub v22.2d, v20.2d, v4.2d
    fsub v23.2d, v21.2d, v5.2d
    fadd v18.2d, v18.2d, v2.2d
    fadd v19.2d, v19.2d, v3.2d
    fadd v20.2d, v20.2d, v4.2d
    fadd v21.2d, v21.2d, v5.2d
    fcvtn v6.2s, v6.2d
    fcvtn2 v6.4s, v7.2d
    fcvtn v22.2s, v22.2d
    fcvtn2 v22.4s, v23.2d
    fcvtn v18.2s, v18.2d
    fcvtn2 v18.4s, v19.2d
    fcvtn v20.2s, v20.2d
    fcvtn2 v20.4s, v21.2d
    cmeq v2.4s, v6.4s, v18.4s
    cmeq v3.4s, v22.4s, v20.4s
    and v31.16b, v31.16b, v2.16b
    and v31.16b, v31.16b, v3.16b
    uminv s2, v31.4s
    fmov w10, s2
    cbz w10, 5f
    ldp s16, s17, [x21]
    dup v4.4s, v16.s[0]
    mov v5.16b, v4.16b
    fmul v20.4s, v20.4s, v30.4s
    fmul v18.4s, v18.4s, v30.4s
    fmla v4.4s, v20.4s, v17.s[0]
    fmla v5.4s, v18.4s, v17.s[0]
    str q4, [x19]
    str q5, [x19, #32]
    add x19, x19, #16
3:  subs w22, w22, #1
    b.ne 1b
    mov w22, #2
    add x19, x19, #32
    subs x20, x20, #1
    b.ne 1b
    ldp d10, d11, [sp, #64]
    ldp d8, d9, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #112
9:  ret
5:  str x20, [sp, #80]                  // these four pairs with the library
    mov w20, #4
6:  ldr s0, [x19]
    fmov s1, #1.0
    fsub s0, s1, s0
    bl _logf
    fmov s1, #-2.0
    fmul s0, s0, s1
    fsqrt s8, s0
    ldr s0, [x19, #32]
    adrp x9, R_K@PAGE
    add x9, x9, R_K@PAGEOFF
    ldr d1, [x9, #RK_TAU]
    fcvt d0, s0
    fmul d0, d0, d1
    fcvt s0, d0
    bl ___sincosf_stret
    ldp s16, s17, [x21]
    fmul s1, s1, s8
    fmul s0, s0, s8
    fmadd s1, s1, s17, s16
    fmadd s0, s0, s17, s16
    str s1, [x19]
    str s0, [x19, #32]
    add x19, x19, #4
    subs w20, w20, #1
    b.ne 6b
    ldr x20, [sp, #80]
    adrp x9, R_K@PAGE
    add x9, x9, R_K@PAGEOFF
    b 3b

