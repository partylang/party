// The inner loops of party.torch, by hand, for ARM64 with NEON: the float32 loops that
// neural networks spend their time in, outside matrix products. Each does in one pass what
// PyTorch does in several, with the same float32 operations in the same order, so the
// answers are PyTorch's to the last bit. Where PyTorch adds numbers one after the other and
// has to wait for every sum, several rows run here side by side, which changes no answer.
//
// The C calling convention: arguments in x0.. and s0.., x19-x28 and d8-d15 given back as
// they were, x18 not touched. Pointers need no alignment; every count may be 0.
//
// Sharing among threads: every function works on the rows or numbers it is given. PyTorch
// gives each of T threads ceil(n / k) numbers in a row, with k the smaller of T and
// ceil(n / 32768) (for gelu's answer, not its gradient: k = T from 16385 numbers on), and
// the last n % 8 numbers of each share go another way than the rest. So for n % 8 other than
// 0 the answer depends on the shares, and the same shares give the same bits. For a layer
// norm's gradients k is the smaller of T and the rows; each share adds up from 0 and the
// shares are then added in order, starting from 0.

    .section __TEXT,__text,regular,pure_instructions
    .arch_extension sha3

// ---- what every function starts and ends with ---------------------------------------------

.macro N_ENTER name
    .globl _pk_n_\name
    .p2align 4
_pk_n_\name:
.endm

.macro N_SAVE                       // keep the registers a caller expects back
    stp x29, x30, [sp, #-160]!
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
.endm

.macro N_DONE                       // give them back, and return
    mov sp, x29
    ldp x19, x20, [sp, #16]
    ldp x21, x22, [sp, #32]
    ldp x23, x24, [sp, #48]
    ldp x25, x26, [sp, #64]
    ldp x27, x28, [sp, #80]
    ldp d8, d9, [sp, #96]
    ldp d10, d11, [sp, #112]
    ldp d12, d13, [sp, #128]
    ldp d14, d15, [sp, #144]
    ldp x29, x30, [sp], #160
    ret
.endm

.macro N_TABLE reg, name            // the address of a table
    adrp \reg, \name\()@PAGE
    add \reg, \reg, \name\()@PAGEOFF
.endm

// ---- layer norm ---------------------------------------------------------------------------
//
// PyTorch finds the mean and the variance of a row with Welford's running formula, four
// lanes at a time, in chunks of 16 vectors; the chunks are put together in pairs, pairs of
// pairs and so on (level 0, 1, 2 ...), and at the end the four lanes one after the other,
// onto what the 0 to 3 numbers left over gave. Each step of the running formula waits for
// the one before (5 cycles for 5 operations, where the processor can do 4 a cycle), so four
// rows go side by side.

    .section __TEXT,__const
    .p2align 4
l_n_over:                           // 1/1 1/2 ... 1/16, rounded
    .single 1.0, 0.5, 0.333333333333333333, 0.25, 0.2, 0.166666666666666667, 0.142857142857142857, 0.125
    .single 0.111111111111111111, 0.1, 0.0909090909090909091, 0.0833333333333333333
    .single 0.0769230769230769231, 0.0714285714285714286, 0.0666666666666666667, 0.0625
l_n_ones:
    .single 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
l_n_zeros:
    .single 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    .section __TEXT,__text,regular,pure_instructions

// one step of a chunk: the mean moves by 1/k of the distance, the squares by the product
// of the distances before and after. Means in v0.., squares in v4.., for W rows
.macro N_LN_STEP W, c, k, at
    ldr q16, [x9, #\at]
.if \W == 4
    ldr q17, [x10, #\at]
    ldr q18, [x11, #\at]
    ldr q19, [x12, #\at]
.endif
    fsub v20.4s, v16.4s, v0.4s
.if \W == 4
    fsub v21.4s, v17.4s, v1.4s
    fsub v22.4s, v18.4s, v2.4s
    fsub v23.4s, v19.4s, v3.4s
.endif
    fmla v0.4s, v20.4s, \c\().s[\k]
.if \W == 4
    fmla v1.4s, v21.4s, \c\().s[\k]
    fmla v2.4s, v22.4s, \c\().s[\k]
    fmla v3.4s, v23.4s, \c\().s[\k]
.endif
    subs x14, x14, #1
    fsub v16.4s, v16.4s, v0.4s
.if \W == 4
    fsub v17.4s, v17.4s, v1.4s
    fsub v18.4s, v18.4s, v2.4s
    fsub v19.4s, v19.4s, v3.4s
.endif
    fmla v4.4s, v20.4s, v16.4s
.if \W == 4
    fmla v5.4s, v21.4s, v17.4s
    fmla v6.4s, v22.4s, v18.4s
    fmla v7.4s, v23.4s, v19.4s
.endif
.endm

// put the moments in v0-v7 (of x25 vectors) together with those at [x23] (of x28 vectors)
.macro N_LN_JOIN W
    add x27, x25, x28
    scvtf s29, x28
    scvtf s28, x25
    scvtf s30, x27
    fdiv s28, s28, s30
.if \W == 4
    ldp q16, q17, [x23]
    ldp q18, q19, [x23, #32]
    ldp q20, q21, [x23, #64]
    ldp q22, q23, [x23, #96]
.else
    ldr q16, [x23]
    ldr q20, [x23, #64]
.endif
    N_LN_JOIN1 v0, v4, v16, v20
.if \W == 4
    N_LN_JOIN1 v1, v5, v17, v21
    N_LN_JOIN1 v2, v6, v18, v22
    N_LN_JOIN1 v3, v7, v19, v23
.endif
.endm
.macro N_LN_JOIN1 m, q, m0, q0
    fsub \m\().4s, \m\().4s, \m0\().4s          // how far apart the two means are
    fadd \q\().4s, \q0\().4s, \q\().4s
    fmul \q0\().4s, \m\().4s, v29.s[0]
    fmul \m\().4s, \m\().4s, v28.s[0]
    fmla \q\().4s, \q0\().4s, \m\().4s
    fadd \m\().4s, \m0\().4s, \m\().4s
.endm
.macro N_LN_KEEP W
.if \W == 4
    stp q0, q1, [x23]
    stp q2, q3, [x23, #32]
    stp q4, q5, [x23, #64]
    stp q6, q7, [x23, #96]
.else
    str q0, [x23]
    str q4, [x23, #64]
.endif
.endm

// the next lane, its means in m and squares in q, joins what is in v0 and v4; its number
// is k: c and the count so far were worked out beforehand
.macro N_LN_LANE m, q, k
    fsub v16.4s, \m\().4s, v0.4s
    fmla v0.4s, v16.4s, v10.s[\k]
    fmul v17.4s, v16.4s, v16.4s
    fmul v17.4s, v17.4s, v10.s[\k]
    fmla \q\().4s, v17.4s, v11.s[\k]
    fadd v4.4s, v4.4s, \q\().4s
.endm

// the mean and 1/deviation of W rows of x from x1 on, to [x6] and [x7]
.macro N_LN_MOMENTS W
    mov x9, x1
.if \W == 4
    add x10, x1, x8
    add x11, x1, x8, lsl #1
    add x12, x10, x8, lsl #1
.endif
    movi v0.2d, #0
    movi v4.2d, #0
.if \W == 4
    movi v1.2d, #0
    movi v2.2d, #0
    movi v3.2d, #0
    movi v5.2d, #0
    movi v6.2d, #0
    movi v7.2d, #0
.endif
    cbz x16, 8f
    mov x15, #0                     // which chunk
    mov x22, x19                    // vectors to go
    mov x27, x20
    mov x28, x17                    // no level holds anything yet
1:  str xzr, [x27], #8
    subs x28, x28, #1
    b.gt 1b
    b 3f
    .p2align 4
2:  movi v0.2d, #0                  // a chunk
    movi v4.2d, #0
.if \W == 4
    movi v1.2d, #0
    movi v2.2d, #0
    movi v3.2d, #0
    movi v5.2d, #0
    movi v6.2d, #0
    movi v7.2d, #0
.endif
3:  cmp x22, #16
    csel x25, x22, x13, lt          // x13 is 16
    sub x22, x22, x25
    mov x14, x25
    N_LN_STEP \W, v24, 0, 0
    b.eq 4f
    N_LN_STEP \W, v24, 1, 16
    b.eq 4f
    N_LN_STEP \W, v24, 2, 32
    b.eq 4f
    N_LN_STEP \W, v24, 3, 48
    b.eq 4f
    N_LN_STEP \W, v25, 0, 64
    b.eq 4f
    N_LN_STEP \W, v25, 1, 80
    b.eq 4f
    N_LN_STEP \W, v25, 2, 96
    b.eq 4f
    N_LN_STEP \W, v25, 3, 112
    b.eq 4f
    N_LN_STEP \W, v26, 0, 128
    b.eq 4f
    N_LN_STEP \W, v26, 1, 144
    b.eq 4f
    N_LN_STEP \W, v26, 2, 160
    b.eq 4f
    N_LN_STEP \W, v26, 3, 176
    b.eq 4f
    N_LN_STEP \W, v27, 0, 192
    b.eq 4f
    N_LN_STEP \W, v27, 1, 208
    b.eq 4f
    N_LN_STEP \W, v27, 2, 224
    b.eq 4f
    N_LN_STEP \W, v27, 3, 240
4:  add x9, x9, #256
.if \W == 4
    add x10, x10, #256
    add x11, x11, #256
    add x12, x12, #256
.endif
    add x15, x15, #1
    mov x24, x15                    // its low zeros say how many levels are complete
    mov x23, x21
    mov x26, x20
    mov x14, x17
5:  ldr x28, [x26]
    cbz x28, 6f
    N_LN_JOIN \W
    mov x25, x27
6:  subs x14, x14, #1
    b.le 7f
    tbnz x24, #0, 7f
    str xzr, [x26], #8              // this level is complete: on to the next
    add x23, x23, #128
    lsr x24, x24, #1
    b 5b
7:  str x25, [x26]
    cmp x15, x16
    b.eq 10f
    N_LN_KEEP \W
    b 2b
10: cmp x17, #1                     // all chunks done; with one level, so is the row
    b.eq 8f
    N_LN_KEEP \W
    mov x24, #1
11: ldr x25, [x20, x24, lsl #3]     // the levels above, onto level 0
    cbz x25, 14f
    add x9, x21, x24, lsl #7
    ldp q0, q1, [x9]
    ldp q2, q3, [x9, #32]
    ldp q4, q5, [x9, #64]
    ldp q6, q7, [x9, #96]
    mov x23, x21
    ldr x28, [x20]
    cbz x28, 13f
    N_LN_JOIN \W
    mov x25, x27
13: str x25, [x20]
    N_LN_KEEP \W
14: add x24, x24, #1
    cmp x24, x17
    b.lt 11b
    ldp q0, q1, [x21]
    ldp q2, q3, [x21, #32]
    ldp q4, q5, [x21, #64]
    ldp q6, q7, [x21, #96]
8:                                  // the lanes of each row become a vector per lane
.if \W == 4
    trn1 v16.4s, v0.4s, v1.4s
    trn2 v17.4s, v0.4s, v1.4s
    trn1 v18.4s, v2.4s, v3.4s
    trn2 v19.4s, v2.4s, v3.4s
    trn1 v20.2d, v16.2d, v18.2d
    trn1 v21.2d, v17.2d, v19.2d
    trn2 v22.2d, v16.2d, v18.2d
    trn2 v23.2d, v17.2d, v19.2d
    trn1 v16.4s, v4.4s, v5.4s
    trn2 v17.4s, v4.4s, v5.4s
    trn1 v18.4s, v6.4s, v7.4s
    trn2 v19.4s, v6.4s, v7.4s
    trn1 v28.2d, v16.2d, v18.2d
    trn1 v29.2d, v17.2d, v19.2d
    trn2 v30.2d, v16.2d, v18.2d
    trn2 v31.2d, v17.2d, v19.2d
.else
    dup v20.4s, v0.s[0]
    dup v21.4s, v0.s[1]
    dup v22.4s, v0.s[2]
    dup v23.4s, v0.s[3]
    dup v28.4s, v4.s[0]
    dup v29.4s, v4.s[1]
    dup v30.4s, v4.s[2]
    dup v31.4s, v4.s[3]
.endif
    movi v0.2d, #0                  // the numbers that fill no vector, one by one
    movi v4.2d, #0
    ands x14, x3, #3
    b.eq 16f
    add x9, x1, x19, lsl #4
    add x10, x9, x8
    add x11, x9, x8, lsl #1
    add x12, x10, x8, lsl #1
    fmov v5.4s, #1.0
    fmov v6.4s, #1.0
15:
.if \W == 4
    ldr s16, [x9], #4
    ld1 {v16.s}[1], [x10], #4
    ld1 {v16.s}[2], [x11], #4
    ld1 {v16.s}[3], [x12], #4
.else
    ld1r {v16.4s}, [x9], #4
.endif
    fsub v17.4s, v16.4s, v0.4s
    fdiv v18.4s, v17.4s, v5.4s
    fadd v0.4s, v0.4s, v18.4s
    fsub v16.4s, v16.4s, v0.4s
    fmla v4.4s, v17.4s, v16.4s
    fadd v5.4s, v5.4s, v6.4s
    subs x14, x14, #1
    b.ne 15b
16: N_LN_LANE v20, v28, 0
    N_LN_LANE v21, v29, 1
    N_LN_LANE v22, v30, 2
    N_LN_LANE v23, v31, 3
    fdiv v4.4s, v4.4s, v9.4s
    fadd v4.4s, v4.4s, v8.4s
    fsqrt v4.4s, v4.4s
    fdiv v1.4s, v12.4s, v4.4s
.if \W == 4
    str q0, [x6], #16
    str q1, [x7], #16
.else
    str s0, [x6], #4
    str s1, [x7], #4
.endif
.endm

// (x - mean) / deviation * weight + bias, for W rows. The moments are at [x6] and [x7]
.macro N_LN_OUT W
.if \W == 4
    ldr q0, [x6], #16
    ldr q13, [x7], #16
    dup v20.4s, v0.s[0]
    dup v21.4s, v0.s[1]
    dup v22.4s, v0.s[2]
    dup v23.4s, v0.s[3]
.else
    ld1r {v20.4s}, [x6], #4
    ldr s13, [x7], #4
.endif
    mov x9, x1
    mov x23, x0
.if \W == 4
    add x10, x1, x8
    add x11, x1, x8, lsl #1
    add x12, x10, x8, lsl #1
    add x24, x0, x8
    add x25, x0, x8, lsl #1
    add x26, x24, x8, lsl #1
.endif
    mov x14, x4
    mov x15, x5
    subs x28, x3, #8
    b.lt 2f
    .p2align 4
1:  ldp q28, q29, [x14]             // the weights
    ldp q30, q31, [x15]             // the bias
    add x14, x14, x2, lsl #1        // 16 bytes a step, or 0 where there is none
    add x15, x15, x22, lsl #1
    ldp q0, q1, [x9], #32
.if \W == 4
    ldp q2, q3, [x10], #32
    ldp q4, q5, [x11], #32
    ldp q6, q7, [x12], #32
.endif
    N_LN_OUT1 fsub, v20.4s, v20.4s, v21.4s, v21.4s, v22.4s, v22.4s, v23.4s, v23.4s, \W
    N_LN_OUT1 fmul, v13.s[0], v13.s[0], v13.s[1], v13.s[1], v13.s[2], v13.s[2], v13.s[3], v13.s[3], \W
    N_LN_OUT1 fmul, v28.4s, v29.4s, v28.4s, v29.4s, v28.4s, v29.4s, v28.4s, v29.4s, \W
    N_LN_OUT1 fadd, v30.4s, v31.4s, v30.4s, v31.4s, v30.4s, v31.4s, v30.4s, v31.4s, \W
    stp q0, q1, [x23], #32
.if \W == 4
    stp q2, q3, [x24], #32
    stp q4, q5, [x25], #32
    stp q6, q7, [x26], #32
.endif
    subs x28, x28, #8
    b.ge 1b
2:  adds x28, x28, #8
    b.eq 4f
3:  ldr s28, [x14]                  // and the rest of the columns, one at a time
    ldr s30, [x15]
    add x14, x14, x2, lsr #2
    add x15, x15, x22, lsr #2
    N_LN_OUT2 x9, x23, s20, v13.s[0]
.if \W == 4
    N_LN_OUT2 x10, x24, s21, v13.s[1]
    N_LN_OUT2 x11, x25, s22, v13.s[2]
    N_LN_OUT2 x12, x26, s23, v13.s[3]
.endif
    subs x28, x28, #1
    b.ne 3b
4:
.endm
.macro N_LN_OUT1 op, a, b, c, d, e, f, g, h, W
    \op v0.4s, v0.4s, \a
    \op v1.4s, v1.4s, \b
.if \W == 4
    \op v2.4s, v2.4s, \c
    \op v3.4s, v3.4s, \d
    \op v4.4s, v4.4s, \e
    \op v5.4s, v5.4s, \f
    \op v6.4s, v6.4s, \g
    \op v7.4s, v7.4s, \h
.endif
.endm
.macro N_LN_OUT2 from, to, mean, scale
    ldr s0, [\from], #4
    fsub s0, s0, \mean
    fmul s0, s0, \scale
    fmul s0, s0, s28
    fadd s0, s0, s30
    str s0, [\to], #4
.endm

// pk_n_layer_norm(to, x, rows, n, weight or 0, bias or 0, mean, 1/deviation, eps in s0):
// each row of n numbers less its mean, over its deviation, times the weights, plus the
// bias. The mean and 1/deviation of each row go to x6 and x7 (the way back needs them).
// `to` may be x.
    N_ENTER layer_norm
    cbz x2, 99f
    N_SAVE
    sub sp, sp, #4080               // 28 counts, 28 levels of 128 bytes, and what is put by
    mov x20, sp
    add x21, sp, #240
    lsl x8, x3, #2                  // bytes to a row
    lsr x19, x3, #2                 // whole vectors to a row
    add x16, x19, #15
    lsr x16, x16, #4                // chunks
    mov x17, #1                     // levels: the log of the chunks, rounded up, at least 1
    cmp x16, #2
    b.le 1f
    sub x9, x16, #1
    clz x9, x9
    mov x17, #64
    sub x17, x17, x9
1:  mov x13, #16
    N_TABLE x9, l_n_over
    ldp q24, q25, [x9]
    ldp q26, q27, [x9, #32]
    dup v8.4s, v0.s[0]
    scvtf s9, x3
    dup v9.4s, v9.s[0]
    fmov v12.4s, #1.0
    and x14, x3, #3                 // joining the lanes: how many numbers there are before
    sub sp, sp, #32                 // each of the four, and the share that each brings
    mov x15, #0
2:  scvtf s16, x14
    add x9, x14, x19
    scvtf s17, x19
    scvtf s18, x9
    fdiv s17, s17, s18
    cmp x9, #0
    fmov s18, wzr
    fcsel s17, s18, s17, eq
    add x10, sp, x15, lsl #2
    str s17, [x10]
    str s16, [x10, #16]
    mov x14, x9
    add x15, x15, #1
    cmp x15, #4
    b.ne 2b
    ldp q10, q11, [sp], #32
    N_TABLE x9, l_n_ones
    cmp x4, #0
    csel x4, x9, x4, eq             // no weights: ones, and the pointer stands still
    mov x10, #16
    csel x11, xzr, x10, eq
    add x9, x9, #32                 // (zeros)
    cmp x5, #0
    csel x5, x9, x5, eq
    csel x12, xzr, x10, eq
    stp x11, x12, [x29, #-32]
    mov x9, #16                     // the moments of up to 16 rows, then those rows again:
    mov x10, #4                     // what the last steps of the moments wait for then
    cmp x3, #1024                   // overlaps with the next rows
    csel x9, x9, x10, le
    str x9, [x29, #-40]
20: ldr x9, [x29, #-40]             // a block of rows
    cmp x2, x9
    csel x9, x2, x9, lt
    sub x2, x2, x9
    stp x9, x2, [x29, #-56]
    stp x6, x7, [x29, #-72]
    str x1, [x29, #-80]
    subs x2, x9, #4
    b.lt 22f
21: N_LN_MOMENTS 4
    add x1, x1, x8, lsl #2
    subs x2, x2, #4
    b.ge 21b
22: adds x2, x2, #4
    b.eq 24f
23: N_LN_MOMENTS 1
    add x1, x1, x8
    subs x2, x2, #1
    b.ne 23b
24: ldp x6, x7, [x29, #-72]
    ldr x1, [x29, #-80]
    ldp x2, x22, [x29, #-32]
    ldr x16, [x29, #-56]
    subs x16, x16, #4
    b.lt 26f
25: N_LN_OUT 4
    add x0, x0, x8, lsl #2
    add x1, x1, x8, lsl #2
    subs x16, x16, #4
    b.ge 25b
26: adds x16, x16, #4
    b.eq 28f
27: N_LN_OUT 1
    add x0, x0, x8
    add x1, x1, x8
    subs x16, x16, #1
    b.ne 27b
28: ldr x2, [x29, #-48]
    add x16, x19, #15               // (chunks, again)
    lsr x16, x16, #4
    cbnz x2, 20b
    N_DONE
99: ret

// ---- the way back through a layer norm ----------------------------------------------------

    .section __TEXT,__const
    .p2align 4
l_n_first:                          // all ones in the first 0, 1, 2 or 3 lanes
    .long 0, 0, 0, 0
    .long -1, 0, 0, 0
    .long -1, -1, 0, 0
    .long -1, -1, -1, 0
    .section __TEXT,__text,regular,pure_instructions

// the first 1 to 3 (in w-register k) numbers at `from` as a vector, zeros after them
.macro N_LOAD_PART r, from, k
    tbnz \k, #1, 71f
    ldr s\r, [\from]
    b 72f
71: ldr d\r, [\from]
    tbz \k, #0, 72f
    add x17, \from, #8
    ld1 {v\r\().s}[2], [x17]
72:
.endm
.macro N_STORE_PART r, to, k
    tbnz \k, #1, 71f
    str s\r, [\to]
    b 72f
71: str d\r, [\to]
    tbz \k, #0, 72f
    add x17, \to, #8
    st1 {v\r\().s}[2], [x17]
72:
.endm

// gy in v0, x in v2, weights in v4: the terms of the two sums in v24 and v26, and the
// gradients of the weights (v6) and the bias (v22) with theirs added
.macro N_LNB_ONE
    fmul v24.4s, v0.4s, v2.4s
    fmul v26.4s, v0.4s, v4.4s
    fmul v28.4s, v2.4s, v18.s[0]
    fmul v24.4s, v24.4s, v4.4s
    fadd v28.4s, v28.4s, v20.4s
    fadd v22.4s, v22.4s, v0.4s
    fmul v28.4s, v28.4s, v0.4s
    fadd v6.4s, v6.4s, v28.4s
.endm

// pk_n_layer_norm_back(gx or 0, gy, x, rows, n, weight or 0, {mean, 1/deviation, gweight or 0,
// gbias or 0}): what the gradient of a layer norm's answer (gy) says about its input (into
// gx), and, added to what is there already, about the weights and the bias.
    N_ENTER layer_norm_back
    cbz x3, 99f
    cbz x4, 99f
    N_SAVE
    sub sp, sp, #32                 // where gradients nobody asked for go
    movi v0.2d, #0
    stp q0, q0, [sp]
    ldp x7, x8, [x6]
    ldp x9, x10, [x6, #16]
    mov x14, #32                    // 32 bytes a turn, or 0 where there is nothing to walk
    cmp x9, #0
    csel x12, xzr, x14, eq
    mov x15, sp
    csel x9, x15, x9, eq
    cmp x10, #0
    csel x13, xzr, x14, eq
    csel x10, x15, x10, eq
    N_TABLE x15, l_n_ones
    cmp x5, #0
    csel x11, xzr, x14, eq
    csel x5, x15, x5, eq
    scvtf s8, x4
    fmov s9, #1.0
    fdiv s8, s9, s8                 // 1/n
    N_TABLE x15, l_n_first
    and x16, x4, #3
    ldr q9, [x15, x16, lsl #4]      // the lanes of the last, partial vector
1:  ldr s18, [x8], #4               // a row: a = 1/deviation
    ldr s19, [x7], #4               // the mean
    fnmul s20, s18, s19
    dup v20.4s, v20.s[0]            // b = -a * mean
    movi v16.4s, #0x80, lsl #24     // the sum of gy * x * weight, from -0
    movi v17.4s, #0x80, lsl #24     // the sum of gy * weight
    mov x19, x1
    mov x20, x2
    mov x21, x5
    mov x22, x9
    mov x23, x10
    subs x15, x4, #8
    b.lt 3f
    .p2align 4
2:  ldp q0, q1, [x19], #32
    ldp q2, q3, [x20], #32
    ldp q4, q5, [x21]
    ldp q6, q7, [x22]
    ldp q22, q23, [x23]
    add x21, x21, x11
    fmul v24.4s, v0.4s, v2.4s
    fmul v25.4s, v1.4s, v3.4s
    fmul v26.4s, v0.4s, v4.4s
    fmul v27.4s, v1.4s, v5.4s
    fmul v28.4s, v2.4s, v18.s[0]
    fmul v29.4s, v3.4s, v18.s[0]
    fadd v17.4s, v17.4s, v26.4s
    fmul v24.4s, v24.4s, v4.4s
    fmul v25.4s, v25.4s, v5.4s
    fadd v28.4s, v28.4s, v20.4s
    fadd v29.4s, v29.4s, v20.4s
    fadd v17.4s, v17.4s, v27.4s
    fadd v16.4s, v16.4s, v24.4s
    fmul v28.4s, v28.4s, v0.4s
    fmul v29.4s, v29.4s, v1.4s
    fadd v22.4s, v22.4s, v0.4s
    fadd v23.4s, v23.4s, v1.4s
    fadd v16.4s, v16.4s, v25.4s
    fadd v6.4s, v6.4s, v28.4s
    fadd v7.4s, v7.4s, v29.4s
    stp q22, q23, [x23]
    add x23, x23, x13
    stp q6, q7, [x22]
    add x22, x22, x12
    subs x15, x15, #8
    b.ge 2b
3:  tbz x4, #2, 4f                  // four more
    ldr q0, [x19], #16
    ldr q2, [x20], #16
    ldr q4, [x21]
    ldr q6, [x22]
    ldr q22, [x23]
    N_LNB_ONE
    fadd v16.4s, v16.4s, v24.4s
    fadd v17.4s, v17.4s, v26.4s
    str q6, [x22]
    str q22, [x23]
    add x21, x21, x11, lsr #1
    add x22, x22, x12, lsr #1
    add x23, x23, x13, lsr #1
4:  cbz x16, 5f                     // and the last 1 to 3: the other lanes of the sums stay
    N_LOAD_PART 0, x19, w16
    N_LOAD_PART 2, x20, w16
    N_LOAD_PART 4, x21, w16
    N_LOAD_PART 6, x22, w16
    N_LOAD_PART 22, x23, w16
    N_LNB_ONE
    fadd v24.4s, v16.4s, v24.4s
    fadd v26.4s, v17.4s, v26.4s
    bit v16.16b, v24.16b, v9.16b
    bit v17.16b, v26.16b, v9.16b
    N_STORE_PART 6, x22, w16
    N_STORE_PART 22, x23, w16
    cmp x4, #4
    b.ge 5f
    mov s24, v16.s[1]               // under four numbers: one after the other
    mov s25, v16.s[2]
    mov s26, v17.s[1]
    mov s27, v17.s[2]
    cmp x4, #2
    b.lt 6f
    fadd s16, s16, s24
    fadd s17, s17, s26
    b.eq 6f
    fadd s16, s16, s25
    fadd s17, s17, s27
    b 6f
5:  ext v24.16b, v16.16b, v16.16b, #8
    ext v25.16b, v17.16b, v17.16b, #8
    fadd v16.4s, v16.4s, v24.4s     // (0+2)+(1+3)
    fadd v17.4s, v17.4s, v25.4s
    faddp s16, v16.2s
    faddp s17, v17.2s
6:  cbz x0, 11f
    fnmsub s21, s17, s19, s16       // b = (db * mean - ds) * a * a * a / n
    fmul s21, s21, s18
    fmul s21, s21, s18
    fmul s21, s21, s18
    fmul s21, s21, s8
    fmul s22, s17, s18
    fmul s22, s22, s8
    fnmadd s20, s21, s19, s22       // c = -b * mean - db * a / n
    dup v20.4s, v20.s[0]
    mov x19, x1
    mov x20, x2
    mov x21, x5
    subs x15, x4, #16
    b.lt 8f
    .p2align 4
7:  ldp q0, q1, [x19], #32          // gx = a * gy * weight + b * x + c
    ldp q2, q3, [x19], #32
    ldp q4, q5, [x20], #32
    ldp q6, q7, [x20], #32
    ldp q24, q25, [x21]
    add x21, x21, x11
    ldp q26, q27, [x21]
    add x21, x21, x11
.irp r, 0, 1, 2, 3
    fmul v\r\().4s, v\r\().4s, v18.s[0]
.endr
.irp r, 4, 5, 6, 7
    fmul v\r\().4s, v\r\().4s, v21.s[0]
.endr
    fmul v0.4s, v0.4s, v24.4s
    fmul v1.4s, v1.4s, v25.4s
    fmul v2.4s, v2.4s, v26.4s
    fmul v3.4s, v3.4s, v27.4s
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s
.irp r, 0, 1, 2, 3
    fadd v\r\().4s, v\r\().4s, v20.4s
.endr
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x15, x15, #16
    b.ge 7b
8:  adds x15, x15, #16
    b.eq 11f
    cmp x11, #0                     // the weights' step for one number
    cset x17, ne
    lsl x17, x17, #2
9:  ldr s0, [x19], #4
    ldr s4, [x20], #4
    ldr s24, [x21]
    add x21, x21, x17
    fmul s0, s0, s18
    fmul s4, s4, s21
    fmul s0, s0, s24
    fadd s0, s0, s4
    fadd s0, s0, s20
    str s0, [x0], #4
    subs x15, x15, #1
    b.ne 9b
    b 11f
11: add x1, x1, x4, lsl #2
    add x2, x2, x4, lsl #2
    subs x3, x3, #1
    b.ne 1b
    N_DONE
99: ret

// ---- e^x and erf, the parts -----------------------------------------------------------------
//
// PyTorch has two exponentials here: the one from SLEEF (good to 1 unit in the last place;
// silu, the softmaxes and the bell curve in gelu's gradient) and a quicker one inside its
// erf. Both round x / ln 2 to a whole number q, take the rest s = x - q ln 2 (ln 2 in two
// pieces), sum a polynomial in s and scale by 2^q. The loops below do four vectors side by
// side with the constants at hand, and fold exact steps into one another: signs go into the
// constants, halves into the exponent, and 2^q is added to the exponent bits, which is right
// while the answer is an ordinary number. Every group of 16 is checked for that first; one
// that has a number out of range goes through the plain versions, a vector at a time.

    .section __TEXT,__const
    .p2align 5
.macro N_8 bits                     // a constant, eight times: two registers at one load
    .long \bits, \bits, \bits, \bits, \bits, \bits, \bits, \bits
.endm
l_n_k:
// lanes: constants that multiply
    .long 0x3f3504f3, 0x3ea7ba05, 0x3f87dc22, 0x3fb8aa3b    // 0: sqrt 1/2; erf: p, p5; 1/ln 2
    .long 0x3f317200, 0x35bfbe8e, 0x3c072010, 0x3e2aaf33    // 16: ln 2 in two pieces; quick e^x: c0, c2
    .long 0x3f7ffff6, 0x3ecc422a, 0xb6502bda, 0x3f38aa3b    // 32: c4; 1/sqrt(2 pi); -a7/64; 1/ln 2 /2
    .long 0x3fb17200, 0x363fbe8e, 0x39502bda, 0xb9502bda    // 48: 2 ln 2 in two pieces; a7, -a7
// eight times each: constants that are added to
.set N_P4, 64
    N_8 0xbfba00e3                  // erf: p4
    N_8 0x3fb5f0e3                  // p3
    N_8 0xbe91a98e                  // p2
    N_8 0x3e827906                  // p1
.set N_C1, 192
    N_8 0x3d2b9f17                  // the quick e^x: c1
    N_8 0x3efffedb                  // c3
.set N_A6, 256
    N_8 0x3ab696c9                  // SLEEF's e^x: 1/6! or so
    N_8 0x3c0888a6                  // 1/5!
    N_8 0x3d2aaa7a                  // 1/4!
    N_8 0x3e2aaaab                  // 1/3!
.set N_B5, 384
    N_8 0xbc0888a6                  // the same for e^-x: -1/5!
    N_8 0xbe2aaaab                  // -1/3!
.set N_G6, 448
    N_8 0x383696c9                  // the same for e^(-x/2), each also over a power of 2
    N_8 0xba0888a6
    N_8 0x3baaaa7a
    N_8 0xbd2aaaab
    N_8 0x3e800000                  // 1/4
    .section __TEXT,__text,regular,pure_instructions

// Four vectors at a time: registers go in sets of four, named by their first, and the sets
// are 0, 4, 8, 16, 20 and 24.
.macro N_VVV op, d, a, b
    \op v\d\().4s, v\a\().4s, v\b\().4s
.endm
.macro N_VVX op, d, a, x
    \op v\d\().4s, v\a\().4s, \x
.endm
.macro N_VV op, d, a
    \op v\d\().4s, v\a\().4s
.endm
.macro N_LDP d, e, from, at
    ldp q\d, q\e, [\from, #\at]
.endm
.macro N_STP d, e, to, at
    stp q\d, q\e, [\to, #\at]
.endm
.macro N4 op, d, a, b               // set <op>= set, set
.altmacro
    N_VVV \op, %\d, %\a, %\b
    N_VVV \op, %\d+1, %\a+1, %\b+1
    N_VVV \op, %\d+2, %\a+2, %\b+2
    N_VVV \op, %\d+3, %\a+3, %\b+3
.noaltmacro
.endm
.macro N4X op, d, a, x              // set <op>= set, the same for all (a lane, a register, a shift)
.altmacro
    N_VVX \op, %\d, %\a, \x
    N_VVX \op, %\d+1, %\a+1, \x
    N_VVX \op, %\d+2, %\a+2, \x
    N_VVX \op, %\d+3, %\a+3, \x
.noaltmacro
.endm
.macro N_VXV op, d, r, b
    \op v\d\().4s, v\r\().4s, v\b\().4s
.endm
.macro N4R op, d, r, b              // set <op>= the same register for all, set
.altmacro
    N_VXV \op, %\d, \r, %\b
    N_VXV \op, %\d+1, \r, %\b+1
    N_VXV \op, %\d+2, \r, %\b+2
    N_VXV \op, %\d+3, \r, %\b+3
.noaltmacro
.endm
.macro N4SET d, r                   // set = the same register for all
.altmacro
    N_MOV %\d, \r
    N_MOV %\d+1, \r
    N_MOV %\d+2, \r
    N_MOV %\d+3, \r
.noaltmacro
.endm
.macro N_MOV d, r
    mov v\d\().16b, v\r\().16b
.endm
.macro N4MV d, a                    // set = set
.altmacro
    N_MOV %\d, %\a
    N_MOV %\d+1, %\a+1
    N_MOV %\d+2, %\a+2
    N_MOV %\d+3, %\a+3
.noaltmacro
.endm
.macro N_SIGNED d, e, x             // d = e with its sign turned where x is below zero
    bcax v\d\().16b, v\e\().16b, v\x\().16b, v29.16b
.endm
.macro N4SIGN d, e, x
.altmacro
    N_SIGNED %\d, %\e, %\x
    N_SIGNED %\d+1, %\e+1, %\x+1
    N_SIGNED %\d+2, %\e+2, %\x+2
    N_SIGNED %\d+3, %\e+3, %\x+3
.noaltmacro
.endm
.macro N4U op, d, a                 // set = op set
.altmacro
    N_VV \op, %\d, %\a
    N_VV \op, %\d+1, %\a+1
    N_VV \op, %\d+2, %\a+2
    N_VV \op, %\d+3, %\a+3
.noaltmacro
.endm
.macro N4K d, at                    // set = a constant of the table at x16
.altmacro
    N_LDP %\d, %\d+1, x16, \at
    N_LDP %\d+2, %\d+3, x16, \at
.noaltmacro
.endm
.macro N4LD d, from                 // set = 16 numbers
.altmacro
    N_LDP %\d, %\d+1, \from, 0
    N_LDP %\d+2, %\d+3, \from, 32
.noaltmacro
.endm
.macro N4ST d, to
.altmacro
    N_STP %\d, %\d+1, \to, 0
    N_STP %\d+2, %\d+3, \to, 32
.noaltmacro
.endm

.macro N_CONSTANTS                  // the table at x16, its lanes in v12-v15, and
    N_TABLE x16, l_n_k
    ldp q12, q13, [x16]
    ldp q14, q15, [x16, #32]
    fmov v28.4s, #1.0
    mvni v29.4s, #0x80, lsl #24     // everything but the sign
    fmov v30.4s, #0.5               // (also the exponent of 1/2, as a whole number)
.endm

// where any of the 16 numbers in set a (their absolute values) is above s31, or is not a
// number, go to `far`. Uses set t
.macro N_NEAR a, t, far
.altmacro
    N_VVV fmax, %\t, %\a, %\a+1
    N_VVV fmax, %\t+1, %\a+2, %\a+3
    N_VVV fmax, %\t, %\t, %\t+1
    N_MAXV %\t
.noaltmacro
    b.hi \far
.endm
.macro N_MAXV t
    fmaxv s\t, v\t\().4s
    fcmp s\t, s31
.endm

// 16 numbers at [from], in set 0: (1 + erf(x * sqrt 1/2)) / 2 into set 24, x again in set 0.
// v31 is the limit of |x * sqrt 1/2|, above which to go to `far`
.macro N_CDF4 from, far
    N4X fmul, 4, 0, v12.s[0]        // y = x * sqrt 1/2
    N4 fmul, 16, 4, 4               // y * y
    N4U fabs, 4, 4
    N_NEAR 4, 0, \far
    N4SET 20, 28
    N4X fmul, 24, 16, v12.s[3]      // e^(-y*y): q = round(y*y / ln 2), away from 0 at a half
    N4X fmla, 20, 4, v12.s[1]
    N4U frinta, 24, 24
    N4R fdiv, 4, 28, 20             // t = 1 / (1 + p |y|)
    N4X fmls, 16, 24, v13.s[0]      // s = y*y - q ln 2 (the sign turned)
    N4X fmls, 16, 24, v13.s[1]
    N4X fcvtzs, 24, 24, #23
    N4K 20, N_C1
    N4K 8, N_C1+32
    N4R sub, 24, 30, 24             // 2^-q / 2
    N4 fmul, 0, 16, 16
    N4X fmls, 20, 16, v13.s[2]
    N4X fmls, 8, 16, v13.s[3]
    N4X fmul, 16, 16, v14.s[0]
    N4 fmla, 8, 20, 0
    N4 fmls, 16, 8, 0
    N4MV 20, 24
    N4 fmls, 20, 24, 16             // e^(-y*y) / 2
    N4K 24, N_P4
    N4K 8, N_P4+32
    N4K 0, N_P4+64
    N4X fmla, 24, 4, v12.s[2]       // the polynomial of erf in t
    N4 fmul, 20, 20, 4
    N4 fmla, 8, 24, 4
    N4K 16, N_P4+96
    N4SET 24, 30
    N4 fmla, 0, 8, 4
    N4 fmla, 16, 0, 4
    N4LD 0, \from
    N4 fmls, 24, 20, 16             // erf |y| / 2
    N4SIGN 24, 24, 0
    N4X fadd, 24, 24, v30.4s
.endm

// the plain versions: one vector, v0 to v0, any numbers at all. They use v1-v7 and v16-v19
    .p2align 4
l_n_exp1:                           // SLEEF's e^x, good to 1 unit in the last place
    fmul v1.4s, v0.4s, v12.s[3]
    frintn v1.4s, v1.4s
    mov v2.16b, v0.16b
    fmls v2.4s, v1.4s, v13.s[0]
    fmls v2.4s, v1.4s, v13.s[1]
    ldr q3, [x16, #N_A6]
    fmla v3.4s, v2.4s, v15.s[2]
    ldr q4, [x16, #N_A6+32]
    fmla v4.4s, v3.4s, v2.4s
    ldr q3, [x16, #N_A6+64]
    fmla v3.4s, v4.4s, v2.4s
    ldr q4, [x16, #N_A6+96]
    fmla v4.4s, v3.4s, v2.4s
    mov v3.16b, v30.16b
    fmla v3.4s, v4.4s, v2.4s
    fmul v4.4s, v2.4s, v2.4s
    fmla v2.4s, v3.4s, v4.4s
    fadd v2.4s, v2.4s, v28.4s
    fcvtzs v1.4s, v1.4s             // times 2^q in two steps: the answer may be too small
    sshr v3.4s, v1.4s, #1           // to be an ordinary number
    sub v1.4s, v1.4s, v3.4s
    shl v3.4s, v3.4s, #23
    shl v1.4s, v1.4s, #23
    add v3.4s, v3.4s, v28.4s
    add v1.4s, v1.4s, v28.4s
    fmul v2.4s, v2.4s, v3.4s
    fmul v2.4s, v2.4s, v1.4s
    mov w17, #0x42c80000            // above 100: infinite
    dup v3.4s, w17
    fcmgt v3.4s, v0.4s, v3.4s
    mvni v4.4s, #0x7f, msl #16
    fneg v4.4s, v4.4s
    bit v2.16b, v4.16b, v3.16b
    mov w17, #-0x3d300000           // below -104: 0
    dup v3.4s, w17
    fcmgt v3.4s, v3.4s, v0.4s
    bic v0.16b, v2.16b, v3.16b
    ret
    .p2align 4
l_n_cdf1:                           // (1 + erf(x * sqrt 1/2)) / 2
    mov x15, x30
    mov v7.16b, v0.16b
    fmul v16.4s, v0.4s, v12.s[0]
    fmul v0.4s, v16.4s, v16.4s
    mov w17, #0xaf15                // at 87.3 and over, the quick e^x leaves it to the other
    movk w17, #0x42ae, lsl #16
    dup v1.4s, w17
    fcmgt v1.4s, v0.4s, v1.4s
    umaxv s1, v1.4s
    fmov w17, s1
    cbz w17, 1f
    fneg v0.4s, v0.4s
    bl l_n_exp1
    b 2f
1:  fneg v0.4s, v0.4s
    fmul v1.4s, v0.4s, v12.s[3]
    frinta v1.4s, v1.4s
    fmls v0.4s, v1.4s, v13.s[0]
    fmls v0.4s, v1.4s, v13.s[1]
    fcvtzs v1.4s, v1.4s, #23
    add v1.4s, v1.4s, v28.4s
    fmul v2.4s, v0.4s, v0.4s
    ldr q3, [x16, #N_C1]
    fmla v3.4s, v0.4s, v13.s[2]
    ldr q4, [x16, #N_C1+32]
    fmla v4.4s, v0.4s, v13.s[3]
    fmla v4.4s, v3.4s, v2.4s
    fmul v0.4s, v0.4s, v14.s[0]
    fmla v0.4s, v4.4s, v2.4s
    mov v2.16b, v1.16b
    fmla v2.4s, v0.4s, v1.4s
    mov v0.16b, v2.16b
2:  fabs v16.4s, v16.4s
    mov v1.16b, v28.16b
    fmla v1.4s, v16.4s, v12.s[1]
    fdiv v1.4s, v28.4s, v1.4s
    ldr q2, [x16, #N_P4]
    fmla v2.4s, v1.4s, v12.s[2]
    ldr q3, [x16, #N_P4+32]
    fmla v3.4s, v2.4s, v1.4s
    ldr q2, [x16, #N_P4+64]
    fmla v2.4s, v3.4s, v1.4s
    ldr q3, [x16, #N_P4+96]
    fmla v3.4s, v2.4s, v1.4s
    fmul v1.4s, v1.4s, v0.4s
    mov v0.16b, v28.16b
    fmls v0.4s, v1.4s, v3.4s
    bcax v0.16b, v0.16b, v7.16b, v29.16b
    fadd v0.4s, v0.4s, v28.4s
    fmul v0.4s, v0.4s, v30.4s
    ret x15

// e^x of the 16 numbers in set 16, all within 87 of 0: SLEEF's. Uses sets 8, 20 and 24
.macro N_EXP4
    N4X fmul, 20, 16, v12.s[3]
    N4U frintn, 20, 20
    N4X fmls, 16, 20, v13.s[0]
    N4K 24, N_A6
    N4X fmls, 16, 20, v13.s[1]
    N4K 8, N_A6+32
    N4X fcvtzs, 20, 20, #23
    N4X fmla, 24, 16, v15.s[2]
    N4 fmla, 8, 24, 16
    N4K 24, N_A6+64
    N4 fmla, 24, 8, 16
    N4K 8, N_A6+96
    N4 fmla, 8, 24, 16
    N4SET 24, 30
    N4 fmla, 24, 8, 16
    N4 fmul, 8, 16, 16
    N4 fmla, 16, 24, 8
    N4X fadd, 16, 16, v28.4s
    N4 add, 16, 16, 20
.endm
// the same of -x: the minus goes into every other constant
.macro N_EXPNEG4
    N4X fmul, 20, 16, v12.s[3]
    N4U frintn, 20, 20
    N4X fmls, 16, 20, v13.s[0]
    N4K 24, N_A6
    N4X fmls, 16, 20, v13.s[1]
    N4K 8, N_B5
    N4X fcvtzs, 20, 20, #23
    N4X fmla, 24, 16, v15.s[3]
    N4 fmla, 8, 24, 16
    N4K 24, N_A6+64
    N4 fmla, 24, 8, 16
    N4K 8, N_B5+32
    N4 fmla, 8, 24, 16
    N4SET 24, 30
    N4 fmla, 24, 8, 16
    N4 fmul, 8, 16, 16
    N4 fmls, 16, 24, 8
    N4R fsub, 16, 28, 16
    N4 sub, 16, 16, 20
.endm
// the same of -x/2, for x from 0 to 174: the halves go into the constants as well. Into set 24
.macro N_EXPHALF4
    N4X fmul, 20, 16, v14.s[3]
    N4U frintn, 20, 20
    N4X fmls, 16, 20, v15.s[0]
    N4K 24, N_G6
    N4X fmls, 16, 20, v15.s[1]
    N4K 8, N_G6+32
    N4X fcvtzs, 20, 20, #23
    N4X fmla, 24, 16, v14.s[2]
    N4 fmla, 8, 24, 16
    N4K 24, N_G6+64
    N4 fmla, 24, 8, 16
    N4K 8, N_G6+96
    N4 fmla, 8, 24, 16
    N4K 24, N_G6+128
    N4 fmla, 24, 8, 16
    N4 fmul, 8, 16, 16
    N4 fmls, 16, 24, 8
    N4SET 24, 28
    N4X fmls, 24, 16, v30.4s
    N4 sub, 24, 24, 20
.endm

// ---- functions of one number at a time --------------------------------------------------------
//
// PyTorch's loops take 8 numbers a turn and leave the 0 to 7 at the end of an array to plain
// C++, where e^x, erf and tanh are the C library's (other functions in the last place) and
// a * b + c is one fused operation. So do these: 16 a turn, then 8, then one by one.
//
// N_EACH name, two, limit: the whole function pk_n_<name>(to, x, n), or with two
// pk_n_<name>(to, g, x, n), out of three macros that take x (at x20) and g (at x21):
// N_FOUR_<name> far: 16 answers to [x19], or go to `far` if some number is over the limit;
// N_ONE_<name>: x in v20, g in v21, the answer in v0; any numbers;
// N_LAST_<name>: x in s8, g in s9, the answer in s0.
.macro N_EACH name, two, limit
    N_ENTER \name
.if \two
    cbz x3, 99f
.else
    cbz x2, 99f
.endif
    N_SAVE
    mov x19, x0
.if \two
    mov x21, x1
    mov x20, x2
    mov x22, x3
.else
    mov x20, x1
    mov x22, x2
.endif
    N_CONSTANTS
    mov w9, #\limit
    movk w9, #\limit >> 16, lsl #16
    dup v31.4s, w9
    mov x24, #0
    subs x22, x22, #16
    b.lt 4f
    .p2align 4
1:  N_FOUR_\name 2f
    add x20, x20, #64
.if \two
    add x21, x21, #64
.endif
    add x19, x19, #64
    subs x22, x22, #16
    b.ge 1b
    b 4f
2:  mov x23, #4                     // one or more of these 16 are far out
3:  ldr q20, [x20], #16
.if \two
    ldr q21, [x21], #16
.endif
    N_ONE_\name
    str q0, [x19], #16
    subs x23, x23, #1
    b.ne 3b
    cbnz x24, 5f
    subs x22, x22, #16
    b.ge 1b
4:  mov x24, #1                     // eight more
    mov x23, #2
    tbnz x22, #3, 3b
5:  ands x22, x22, #7
    b.eq 7f
6:  ldr s8, [x20], #4
.if \two
    ldr s9, [x21], #4
.endif
    N_LAST_\name
    str s0, [x19], #4
    subs x22, x22, #1
    b.ne 6b
7:  N_DONE
99: ret
.endm

// gelu: x * 0.5 * (1 + erf(x * sqrt 1/2))
.macro N_FOUR_gelu far
    N4LD 0, x20
    N_CDF4 x20, \far
    N4 fmul, 0, 0, 24
    N4ST 0, x19
.endm
.macro N_ONE_gelu
    mov v0.16b, v20.16b
    bl l_n_cdf1
    fmul v1.4s, v20.4s, v30.4s
    fadd v0.4s, v0.4s, v0.4s
    fmul v0.4s, v1.4s, v0.4s
.endm
.macro N_LAST_gelu
    fmul s0, s8, s12
    bl _erff
    fmov s1, #1.0
    fmov s2, #0.5
    fadd s0, s0, s1
    fmul s1, s8, s2
    fmul s0, s1, s0
.endm

// its gradient: g * (0.5 * (1 + erf(x * sqrt 1/2)) + x * (e^(x * x * -0.5) / sqrt(2 pi)))
.macro N_FOUR_gelu_back far
    N4LD 0, x20
    N_CDF4 x20, \far
    N4 fmul, 16, 0, 0
    N4MV 4, 24
    N_EXPHALF4
    N4LD 16, x21
    N4X fmul, 24, 24, v14.s[1]
    N4 fmul, 24, 24, 0
    N4 fadd, 4, 4, 24
    N4 fmul, 4, 4, 16
    N4ST 4, x19
.endm
.macro N_ONE_gelu_back
    mov v0.16b, v20.16b
    bl l_n_cdf1
    mov v22.16b, v0.16b
    fmul v0.4s, v20.4s, v20.4s
    fmul v0.4s, v0.4s, v30.4s
    fneg v0.4s, v0.4s
    bl l_n_exp1
    fmul v0.4s, v0.4s, v14.s[1]
    fmul v0.4s, v0.4s, v20.4s
    fadd v0.4s, v0.4s, v22.4s
    fmul v0.4s, v0.4s, v21.4s
.endm
.macro N_LAST_gelu_back
    fmul s0, s8, s12
    bl _erff
    fmov s1, #1.0
    fmov s2, #0.5
    fadd s0, s0, s1
    fmul s10, s0, s2
    fmul s0, s8, s8
    fmov s2, #-0.5
    fmul s0, s0, s2
    bl _expf
    fmul s0, s0, v14.s[1]
    fmadd s0, s8, s0, s10
    fmul s0, s9, s0
.endm

// silu: x / (1 + e^-x)
.macro N_FOUR_silu far
    N4LD 0, x20
    N4U fabs, 4, 0
    N_NEAR 4, 20, \far
    N4MV 16, 0
    N_EXPNEG4
    N4X fadd, 16, 16, v28.4s
    N4 fdiv, 0, 0, 16
    N4ST 0, x19
.endm
.macro N_ONE_silu
    fneg v0.4s, v20.4s
    bl l_n_exp1
    fadd v0.4s, v0.4s, v28.4s
    fdiv v0.4s, v20.4s, v0.4s
.endm
.macro N_LAST_silu
    fneg s0, s8
    bl _expf
    fmov s1, #1.0
    fadd s0, s0, s1
    fdiv s0, s8, s0
.endm

// its gradient, with s = 1 / (1 + e^-x): g * s * (1 + x * (1 - s))
.macro N_FOUR_silu_back far
    N4LD 0, x20
    N4U fabs, 4, 0
    N_NEAR 4, 20, \far
    N4MV 16, 0
    N_EXPNEG4
    N4LD 4, x21
    N4X fadd, 16, 16, v28.4s
    N4R fdiv, 16, 28, 16
    N4R fsub, 20, 28, 16
    N4 fmul, 4, 4, 16
    N4 fmul, 20, 20, 0
    N4X fadd, 20, 20, v28.4s
    N4 fmul, 4, 4, 20
    N4ST 4, x19
.endm
.macro N_ONE_silu_back
    fneg v0.4s, v20.4s
    bl l_n_exp1
    fadd v0.4s, v0.4s, v28.4s
    fdiv v0.4s, v28.4s, v0.4s
    fsub v1.4s, v28.4s, v0.4s
    fmul v0.4s, v21.4s, v0.4s
    fmul v1.4s, v1.4s, v20.4s
    fadd v1.4s, v1.4s, v28.4s
    fmul v0.4s, v0.4s, v1.4s
.endm
.macro N_LAST_silu_back
    fneg s0, s8
    bl _expf
    fmov s2, #1.0
    fadd s0, s0, s2
    fdiv s0, s2, s0
    fsub s1, s2, s0
    fmul s0, s9, s0
    fmadd s1, s8, s1, s2
    fmul s0, s0, s1
.endm

    N_EACH gelu, 0, 0x41140000       // |x sqrt 1/2| to 9.25, whose square is 85.6
    N_EACH gelu_back, 1, 0x41140000
    N_EACH silu, 0, 0x42ae0000       // |x| to 87
    N_EACH silu_back, 1, 0x42ae0000

// ---- optimizers -------------------------------------------------------------------------------
//
// One parameter of n numbers. PyTorch walks over whole arrays eight to ten times a step; this is
// one walk, with every number going through the same float32 operations in the same order.
// Its vector loops round after every multiplication except in lerp_ and in add_ with alpha,
// and the last n % 8 numbers of addcmul_, in plain C++, are fused: so here.

// pk_n_adam(p, g, exp_avg, exp_avg_sq, max_exp_avg_sq or 0, n, constants): Adam and AdamW.
// The constants are eight float32 and a 32-bit whole number, each worked out in float64 and
// rounded once:
//      0 shrink    1 - lr * weight_decay for AdamW, else 1
//      4 decay     weight_decay for Adam, else 0
//      8 one1      1 - beta1
//     12 beta2
//     16 one2      1 - beta2
//     20 root      (1 - beta2 ** step) ** 0.5
//     24 eps
//     28 size      -lr / (1 - beta1 ** step)
//     32 flags     1: maximize
// step counts from 1. With max_exp_avg_sq the step is amsgrad's.

// the step for the numbers in registers p, g, m (exp_avg), v (exp_avg_sq), u (its largest)
.macro N_ADAM1 p, g, m, v, t, decay, high
    fmul v\p\().4s, v\p\().4s, v24.s[0]
    eor v\g\().16b, v\g\().16b, v28.16b
.if \decay
    fmla v\g\().4s, v\p\().4s, v24.s[1]
.endif
    fsub v\t\().4s, v\g\().4s, v\m\().4s
.if \high                           // lerp_ starts from the end for weights of 1/2 and over
    mov v\m\().16b, v\g\().16b
.endif
    fmla v\m\().4s, v\t\().4s, v24.s[2]
    fmul v\t\().4s, v\g\().4s, v25.s[0]
    fmul v\v\().4s, v\v\().4s, v24.s[3]
.endm
.macro N_ADAM2 p, g, m, v, u, t, ams
.if \ams
    fmax v\u\().4s, v\u\().4s, v\v\().4s
    fsqrt v\g\().4s, v\u\().4s
.else
    fsqrt v\g\().4s, v\v\().4s
.endif
    fmul v\t\().4s, v\m\().4s, v25.s[3]
    fdiv v\g\().4s, v\g\().4s, v26.4s
    fadd v\g\().4s, v\g\().4s, v27.4s
    fdiv v\t\().4s, v\t\().4s, v\g\().4s
    fadd v\p\().4s, v\p\().4s, v\t\().4s
.endm
.macro N_ADAM decay, high, ams
    subs x5, x5, #8
    b.lt 2f
    .p2align 4
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x1], #32
    ldp q4, q5, [x2]
    ldp q6, q7, [x3]
.if \ams
    ldp q18, q19, [x4]
.endif
    N_ADAM1 0, 2, 4, 6, 16, \decay, \high
    N_ADAM1 1, 3, 5, 7, 17, \decay, \high
    fmul v16.4s, v16.4s, v2.4s
    fmul v17.4s, v17.4s, v3.4s
    fadd v6.4s, v6.4s, v16.4s
    fadd v7.4s, v7.4s, v17.4s
    N_ADAM2 0, 2, 4, 6, 18, 16, \ams
    N_ADAM2 1, 3, 5, 7, 19, 17, \ams
    stp q4, q5, [x2], #32
    stp q6, q7, [x3], #32
.if \ams
    stp q18, q19, [x4], #32
.endif
    stp q0, q1, [x0], #32
    subs x5, x5, #8
    b.ge 1b
2:  adds x5, x5, #8
    b.eq 99f
3:  ldr s0, [x0]                    // the last ones: the squares are added fused
    ldr s2, [x1], #4
    ldr s4, [x2]
    ldr s6, [x3]
.if \ams
    ldr s18, [x4]
.endif
    N_ADAM1 0, 2, 4, 6, 16, \decay, \high
    fmla v6.4s, v16.4s, v2.4s
    N_ADAM2 0, 2, 4, 6, 18, 16, \ams
    str s4, [x2], #4
    str s6, [x3], #4
.if \ams
    str s18, [x4], #4
.endif
    str s0, [x0], #4
    subs x5, x5, #1
    b.ne 3b
99: ret
.endm

    N_ENTER adam
    ldp q24, q25, [x6]
    dup v26.4s, v25.s[1]
    dup v27.4s, v25.s[2]
    ldr w9, [x6, #32]
    and w9, w9, #1                  // maximize: the gradient's sign turns
    lsl w9, w9, #31
    dup v28.4s, w9
    mov s0, v24.s[1]
    fcmp s0, #0.0
    cset w10, ne                    // 1: weight decay goes into the gradient
    mov s0, v24.s[2]
    fabs s1, s0
    fmov s2, #0.5
    fcmp s1, s2
    b.lt 50f
    fmov s1, #1.0
    fsub s0, s0, s1                 // 2: lerp_ from the end, with the weight less 1
    mov v24.s[2], v0.s[0]
    orr w10, w10, #2
50: cbz x4, 51f
    orr w10, w10, #4                // 4: amsgrad
51: tbnz w10, #2, 61f
    tbnz w10, #1, 60f
    tbnz w10, #0, 52f
    N_ADAM 0, 0, 0
52: N_ADAM 1, 0, 0
60: tbnz w10, #0, 62f
    N_ADAM 0, 1, 0
62: N_ADAM 1, 1, 0
61: tbnz w10, #1, 64f
    tbnz w10, #0, 63f
    N_ADAM 0, 0, 1
63: N_ADAM 1, 0, 1
64: tbnz w10, #0, 65f
    N_ADAM 0, 1, 1
65: N_ADAM 1, 1, 1

// pk_n_sgd(p, g, momentum_buffer or 0, n, constants). The constants, as above:
//      0 decay     weight_decay
//      4 momentum
//      8 rest      1 - dampening
//     12 size      -lr
//     16 flags     1: maximize, 2: nesterov, 4: the buffer is empty and becomes the gradient
.macro N_SGD1 p, g, b, t, decay, buffer, nesterov
    eor v\g\().16b, v\g\().16b, v28.16b
.if \decay
    fmla v\g\().4s, v\p\().4s, v24.s[0]
.endif
.if \buffer == 1
    fmul v\b\().4s, v\b\().4s, v24.s[1]
    fmla v\b\().4s, v\g\().4s, v24.s[2]
.endif
.if \buffer == 2
    mov v\b\().16b, v\g\().16b
.endif
.if \nesterov
    fmla v\g\().4s, v\b\().4s, v24.s[1]
.endif
.if \buffer && !\nesterov
    fmla v\p\().4s, v\b\().4s, v24.s[3]
.else
    fmla v\p\().4s, v\g\().4s, v24.s[3]
.endif
.endm
.macro N_SGD decay, buffer, nesterov
    subs x3, x3, #16
    b.lt 2f
    .p2align 4
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x1], #32
    ldp q6, q7, [x1], #32
.if \buffer == 1
    ldp q16, q17, [x2]
    ldp q18, q19, [x2, #32]
.endif
    N_SGD1 0, 4, 16, 20, \decay, \buffer, \nesterov
    N_SGD1 1, 5, 17, 21, \decay, \buffer, \nesterov
    N_SGD1 2, 6, 18, 22, \decay, \buffer, \nesterov
    N_SGD1 3, 7, 19, 23, \decay, \buffer, \nesterov
.if \buffer
    stp q16, q17, [x2], #32
    stp q18, q19, [x2], #32
.endif
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x3, x3, #16
    b.ge 1b
2:  adds x3, x3, #16
    b.eq 99f
3:  ldr s0, [x0]
    ldr s4, [x1], #4
.if \buffer == 1
    ldr s16, [x2]
.endif
    N_SGD1 0, 4, 16, 20, \decay, \buffer, \nesterov
.if \buffer
    str s16, [x2], #4
.endif
    str s0, [x0], #4
    subs x3, x3, #1
    b.ne 3b
99: ret
.endm

    N_ENTER sgd
    ldr q24, [x4]
    ldr w9, [x4, #16]
    lsl w10, w9, #31
    dup v28.4s, w10
    fcmp s24, #0.0
    cset w10, ne                    // weight decay
    cbz x2, 60f
    tbnz w9, #2, 70f
    tbnz w9, #1, 52f
    cbnz w10, 51f
    N_SGD 0, 1, 0
51: N_SGD 1, 1, 0
52: cbnz w10, 53f
    N_SGD 0, 1, 1
53: N_SGD 1, 1, 1
60: cbnz w10, 61f
    N_SGD 0, 0, 0
61: N_SGD 1, 0, 0
70: tbnz w9, #1, 72f
    cbnz w10, 71f
    N_SGD 0, 2, 0
71: N_SGD 1, 2, 0
72: cbnz w10, 73f
    N_SGD 0, 2, 1
73: N_SGD 1, 2, 1

// ---- softmax, log softmax and the cross entropy -----------------------------------------------

// where the least of the 16 numbers (none above 0) in set a is under s31, or one is not a
// number, go to `far`. Uses set t
.macro N_NOTLOW a, t, far
.altmacro
    N_VVV fmin, %\t, %\a, %\a+1
    N_VVV fmin, %\t+1, %\a+2, %\a+3
    N_VVV fmin, %\t, %\t, %\t+1
    N_MINV %\t
.noaltmacro
    b.lt \far
.endm
.macro N_MINV t
    fminv s\t, v\t\().4s
    fcmp s\t, s31
.endm

    .section __TEXT,__const
    .p2align 4
l_n_log:                            // SLEEF's log, in the order it needs them
    .single 0x1p64, 1.3333333333333333
    .long 0x3f317218, 0xb102e308, 0x3e9aff5c, 0x3ecc99ca, 0x3f2aaada, 0
    .section __TEXT,__text,regular,pure_instructions

// log of v0, SLEEF's to the last bit: the number as m * 2^e with m from 3/4 to 3/2, then
// x = (m - 1) / (m + 1), and e ln 2 + 2 x + x^3 (...) in pairs of numbers, the second
// holding what the first had to round away. Uses v1-v7, v16-v25
    .p2align 4
l_n_log1:
    N_TABLE x17, l_n_log
    ldp q24, q25, [x17]
    movi v1.4s, #0x80, lsl #16
    fcmgt v1.4s, v1.4s, v0.4s       // under the ordinary numbers
    mvn v2.16b, v1.16b
    fmul v3.4s, v0.4s, v24.s[0]
    bit v0.16b, v3.16b, v1.16b
    fmul v3.4s, v0.4s, v24.s[1]
    ushr v3.4s, v3.4s, #23
    bic v3.4s, #1, lsl #8
    shl v4.4s, v3.4s, #23
    sub v4.4s, v0.4s, v4.4s
    fmov v5.4s, #1.0
    add v4.4s, v4.4s, v5.4s         // m
    bic v1.4s, #0xbe
    bic v2.4s, #0x7e
    orr v1.16b, v2.16b, v1.16b
    add v1.4s, v3.4s, v1.4s
    scvtf v1.4s, v1.4s              // e
    dup v2.4s, v24.s[2]
    fmul v3.4s, v1.4s, v2.4s
    fneg v6.4s, v3.4s
    fmla v6.4s, v2.4s, v1.4s
    fmla v6.4s, v1.4s, v24.s[3]     // e ln 2 in v3 and v6
    fmov v1.4s, #-1.0
    fadd v2.4s, v4.4s, v1.4s        // m - 1 in v2 and v7
    fadd v7.4s, v2.4s, v5.4s
    fsub v16.4s, v7.4s, v2.4s
    fadd v16.4s, v16.4s, v1.4s
    fsub v7.4s, v4.4s, v7.4s
    fadd v7.4s, v7.4s, v16.4s
    fadd v16.4s, v4.4s, v5.4s       // m + 1 in v16 and v1
    fadd v1.4s, v16.4s, v1.4s
    fsub v17.4s, v1.4s, v16.4s
    fadd v17.4s, v17.4s, v5.4s
    fsub v1.4s, v4.4s, v1.4s
    fadd v1.4s, v1.4s, v17.4s
    fdiv v4.4s, v5.4s, v16.4s
    fmul v17.4s, v2.4s, v4.4s       // x in v17 and v18
    fneg v18.4s, v17.4s
    fmla v18.4s, v2.4s, v4.4s
    fmls v5.4s, v4.4s, v16.4s
    fmls v5.4s, v4.4s, v1.4s
    fmla v18.4s, v4.4s, v7.4s
    fmla v18.4s, v5.4s, v17.4s
    fmul v1.4s, v17.4s, v17.4s
    dup v4.4s, v25.s[1]
    fmla v4.4s, v1.4s, v25.s[0]
    dup v2.4s, v25.s[2]
    fmla v2.4s, v1.4s, v4.4s
    fadd v4.4s, v17.4s, v17.4s
    fadd v5.4s, v18.4s, v18.4s
    fadd v7.4s, v3.4s, v4.4s
    fsub v3.4s, v3.4s, v7.4s
    fadd v3.4s, v4.4s, v3.4s
    fadd v3.4s, v6.4s, v3.4s
    fadd v3.4s, v3.4s, v5.4s
    fmul v1.4s, v17.4s, v1.4s
    fmul v1.4s, v1.4s, v2.4s
    fadd v2.4s, v7.4s, v1.4s
    fsub v4.4s, v7.4s, v2.4s
    fadd v1.4s, v1.4s, v4.4s
    fadd v1.4s, v3.4s, v1.4s
    fadd v1.4s, v2.4s, v1.4s
    mvni v2.4s, #0x7f, msl #16
    fneg v3.4s, v2.4s
    fcmeq v4.4s, v0.4s, v3.4s       // infinite
    fcmge v5.4s, v0.4s, #0.0        // below 0, or not a number
    fcmeq v0.4s, v0.4s, #0.0
    bit v1.16b, v3.16b, v4.16b
    mvni v3.4s, #0x3f, msl #16
    fneg v3.4s, v3.4s
    bif v1.16b, v3.16b, v5.16b
    bsl v0.16b, v2.16b, v1.16b
    ret

// the sum of vector r as PyTorch's reduce_all does it, for a row of `many`: into s-r, through t
.macro N_ACROSS r, t, many
    cmp \many, #4
    b.ge 73f
    mov v\t\().16b, v\r\().16b      // under four numbers: one after the other
    cmp \many, #2
    b.lt 74f
    ext v\t\().16b, v\t\().16b, v\t\().16b, #4
    fadd s\r, s\r, s\t
    b.eq 74f
    ext v\t\().16b, v\t\().16b, v\t\().16b, #4
    fadd s\r, s\r, s\t
    b 74f
73: ext v\t\().16b, v\r\().16b, v\r\().16b, #8
    fadd v\r\().4s, v\r\().4s, v\t\().4s
    faddp s\r, v\r\().2s
74:
.endm

// pk_n_log_softmax(to, x, rows, n): x - max(x) - log(sum(e^(x - max(x)))) along each row
    N_ENTER log_softmax
    cbz x2, 99f
    cbz x3, 99f
    N_SAVE
    bl l_n_log_softmax
    N_DONE
99: ret

    .p2align 4
l_n_log_softmax:                    // the same, inside: keeps x0-x7 and x19-x24, uses the rest
    sub sp, sp, #160                // the largest of up to 16 rows, then their sums, then x30
    str x30, [sp, #128]
    N_CONSTANTS
    mov w9, #0xc2ae0000             // -87
    dup v31.4s, w9
    N_TABLE x9, l_n_first
    and x28, x3, #3
    ldr q9, [x9, x28, lsl #4]
    str q9, [sp, #144]
    mov x25, x0
    mov x26, x1
    mov x27, x2
1:  mov x14, #16                    // a block of rows: what one step waits for at the end of
    cmp x3, #1024                   // a row, the next row does not
    mov x9, #4
    csel x14, x14, x9, le
    cmp x27, x14
    csel x14, x27, x14, lt
    sub x27, x27, x14
    mov x15, x14
    mov x9, x26
    mov x13, sp
2:  ld1r {v0.4s}, [x9]              // the largest of each
    mov v1.16b, v0.16b
    mov v2.16b, v0.16b
    mov v3.16b, v0.16b
    mov v4.16b, v0.16b
    mov v5.16b, v0.16b
    mov v6.16b, v0.16b
    mov v7.16b, v0.16b
    subs x10, x3, #32
    b.lt 4f
    .p2align 4
3:  ldp q16, q17, [x9], #32
    ldp q18, q19, [x9], #32
    ldp q20, q21, [x9], #32
    ldp q22, q23, [x9], #32
    fmax v0.4s, v0.4s, v16.4s
    fmax v1.4s, v1.4s, v17.4s
    fmax v2.4s, v2.4s, v18.4s
    fmax v3.4s, v3.4s, v19.4s
    fmax v4.4s, v4.4s, v20.4s
    fmax v5.4s, v5.4s, v21.4s
    fmax v6.4s, v6.4s, v22.4s
    fmax v7.4s, v7.4s, v23.4s
    subs x10, x10, #32
    b.ge 3b
4:  adds x10, x10, #32
    b.eq 6f
5:  subs x10, x10, #4
    b.lt 51f
    ldr q16, [x9], #16
    fmax v0.4s, v0.4s, v16.4s
    b.ne 5b
    b 6f
51: add x10, x10, #4
52: ld1r {v16.4s}, [x9], #4
    fmax v1.4s, v1.4s, v16.4s
    subs x10, x10, #1
    b.ne 52b
6:  fmax v0.4s, v0.4s, v1.4s
    fmax v2.4s, v2.4s, v3.4s
    fmax v4.4s, v4.4s, v5.4s
    fmax v6.4s, v6.4s, v7.4s
    fmax v0.4s, v0.4s, v2.4s
    fmax v4.4s, v4.4s, v6.4s
    fmax v0.4s, v0.4s, v4.4s
    fmaxv s0, v0.4s
    str s0, [x13], #4
    subs x15, x15, #1
    b.ne 2b
    mov x15, x14
    mov x9, x26
    mov x13, sp
61: ld1r {v7.4s}, [x13]             // the sum of e^(x - largest) of each
    movi v6.4s, #0x80, lsl #24      // from -0
    subs x10, x3, #16
    b.lt 9f
    .p2align 4
7:  N4LD 16, x9
    N4X fsub, 16, 16, v7.4s
    N_NOTLOW 16, 20, 8f
    N_EXP4
    add x9, x9, #64
    fadd v6.4s, v6.4s, v16.4s
    subs x10, x10, #16
    fadd v6.4s, v6.4s, v17.4s
    fadd v6.4s, v6.4s, v18.4s
    fadd v6.4s, v6.4s, v19.4s
    b.ge 7b
    b 9f
8:  mov x11, #4                     // some of these 16 are far below
81: ldr q0, [x9], #16
    fsub v0.4s, v0.4s, v7.4s
    bl l_n_exp1                     // (leaves v6 and v7 alone)
    fadd v6.4s, v6.4s, v0.4s
    subs x11, x11, #1
    b.ne 81b
    subs x10, x10, #16
    b.ge 7b
9:  ands x10, x10, #15              // what is left of the row
    b.eq 12f
    lsr x11, x10, #2
    cbz x11, 11f
10: ldr q0, [x9], #16
    fsub v0.4s, v0.4s, v7.4s
    bl l_n_exp1
    fadd v6.4s, v6.4s, v0.4s
    subs x11, x11, #1
    b.ne 10b
11: cbz x28, 12f
    N_LOAD_PART 0, x9, w28
    add x9, x9, x28, lsl #2
    fsub v0.4s, v0.4s, v7.4s
    bl l_n_exp1
    ldr q1, [sp, #144]
    fadd v0.4s, v6.4s, v0.4s
    bit v6.16b, v0.16b, v1.16b      // the other lanes of the sum stay
12: N_ACROSS 6, 0, x3
    str s6, [x13, #64]
    add x13, x13, #4
    subs x15, x15, #1
    b.ne 61b
    add x13, sp, #64                // their logs
    mov x15, x14
14: ldr q0, [x13]
    bl l_n_log1
    str q0, [x13], #16
    subs x15, x15, #4
    b.gt 14b
    mov x13, sp
15: ld1r {v6.4s}, [x13]             // x - largest - log of the sum
    add x9, x13, #64
    ld1r {v7.4s}, [x9]
    subs x10, x3, #16
    b.lt 17f
    .p2align 4
16: N4LD 0, x26
    N4X fsub, 0, 0, v6.4s
    N4X fsub, 0, 0, v7.4s
    N4ST 0, x25
    add x26, x26, #64
    add x25, x25, #64
    subs x10, x10, #16
    b.ge 16b
17: adds x10, x10, #16
    b.eq 19f
18: ldr s0, [x26], #4
    fsub s0, s0, s6
    fsub s0, s0, s7
    str s0, [x25], #4
    subs x10, x10, #1
    b.ne 18b
19: add x13, x13, #4
    subs x14, x14, #1
    b.ne 15b
    cbnz x27, 1b
    ldr x30, [sp, #128]
    add sp, sp, #160
    ret

// PyTorch's nll_loss adds up one row after the other, and at every 16th row (the first
// included) moves the sum a level up, at every 256th the next level, and so on, 8 levels.

// pk_n_nll(logprobs, targets, rows, n, ignore_index) -> s0, x0: the sum of -logprobs[target]
// over the rows whose target is not ignore_index, in PyTorch's order, and how many they are.
// If a target is no column, x0 is -1 - its row.
    N_ENTER nll
    sub sp, sp, #32                 // the levels; level 0 is in s0
    stp xzr, xzr, [sp]
    stp xzr, xzr, [sp, #16]
    movi d0, #0
    mov x15, #0                     // rows counted
    mov x8, #0                      // the row
    cbz x2, 7f
1:  ldr x9, [x1, x8, lsl #3]
    cmp x9, x4
    b.eq 5f
    cmp x9, x3
    b.hs 8f
    ldr s1, [x0, x9, lsl #2]
    add x15, x15, #1
    fsub s0, s0, s1
    mov x10, #15
    mov x11, sp
    add x12, sp, #28
2:  tst x8, x10
    b.ne 4f
    ldr s1, [x11, #4]!              // onto the next level
    fadd s1, s1, s0
    str s1, [x11]
    stur wzr, [x11, #-4]
    fmov s0, s1
    lsl x10, x10, #4
    cmp x11, x12
    b.ne 2b
4:  str s0, [x11]                   // (level 0 itself, if it did not move)
    ldr s0, [sp]
5:  add x8, x8, #1
    add x0, x0, x3, lsl #2
    cmp x8, x2
    b.ne 1b
    str s0, [sp]
7:  movi d0, #0
    mov x11, #8
    mov x10, sp
6:  ldr s1, [x10], #4
    fadd s0, s0, s1
    subs x11, x11, #1
    b.ne 6b
    mov x0, x15
    add sp, sp, #32
    ret
8:  movi d0, #0
    mvn x0, x8
    add sp, sp, #32
    ret

// pk_n_cross_entropy(logits, targets, rows, n, logprobs, ignore_index) -> s0, x0: log softmax
// of every row into logprobs, then pk_n_nll of those. (Threads: each calls pk_n_log_softmax on
// its rows, then one calls pk_n_nll on all.)
    N_ENTER cross_entropy
    N_SAVE
    mov x19, x1
    mov x20, x2
    mov x21, x3
    mov x22, x4
    mov x23, x5
    cbz x2, 1f
    cbz x3, 1f
    mov x1, x0
    mov x0, x4
    bl l_n_log_softmax
1:  mov x0, x22
    mov x1, x19
    mov x2, x20
    mov x3, x21
    mov x4, x23
    bl _pk_n_nll
    N_DONE

// pk_n_cross_entropy_back(glogits, logprobs, targets, rows, n, ignore_index, scale in s0): the
// gradient of the loss about the logits: e^logprob * scale, less scale at the target. scale
// is 1/count for the mean (both float32), 1 for the sum, times the gradient of the loss
// itself. Rows whose target is ignore_index get zeros. (PyTorch's way there is the gradient
// of nll_loss, -scale at the target and 0 elsewhere, and then that of log softmax.)
    N_ENTER cross_entropy_back
    cbz x3, 99f
    cbz x4, 99f
    N_SAVE
    N_CONSTANTS
    mov w9, #0xc2ae0000             // -87
    dup v31.4s, w9
    dup v7.4s, v0.s[0]
    and x28, x4, #3
1:  ldr x12, [x2], #8
    cmp x12, x5
    b.eq 10f
    mov x13, x0
    subs x10, x4, #16
    b.lt 4f
    .p2align 4
2:  N4LD 16, x1
    N_NOTLOW 16, 20, 3f
    N_EXP4
    N4X fmul, 16, 16, v7.4s
    add x1, x1, #64
    N4ST 16, x0
    add x0, x0, #64
    subs x10, x10, #16
    b.ge 2b
    b 4f
3:  mov x11, #4                     // some of these 16 are far below
31: ldr q0, [x1], #16
    bl l_n_exp1
    fmul v0.4s, v0.4s, v7.4s
    str q0, [x0], #16
    subs x11, x11, #1
    b.ne 31b
    subs x10, x10, #16
    b.ge 2b
4:  and x10, x10, #15
    lsr x11, x10, #2
    cbz x11, 6f
5:  ldr q0, [x1], #16
    bl l_n_exp1
    fmul v0.4s, v0.4s, v7.4s
    str q0, [x0], #16
    subs x11, x11, #1
    b.ne 5b
6:  cbz x28, 7f
    N_LOAD_PART 0, x1, w28
    bl l_n_exp1
    fmul v0.4s, v0.4s, v7.4s
    N_STORE_PART 0, x0, w28
    add x0, x0, x28, lsl #2
    add x1, x1, x28, lsl #2
7:  cmp x12, x4
    b.hs 8f
    ldr s0, [x13, x12, lsl #2]
    fsub s0, s0, s7
    str s0, [x13, x12, lsl #2]
8:  subs x3, x3, #1
    b.ne 1b
    N_DONE
10: movi v0.2d, #0                  // a row that does not count
    subs x10, x4, #4
    b.lt 12f
11: str q0, [x0], #16
    subs x10, x10, #4
    b.ge 11b
12: adds x10, x10, #4
    b.eq 14f
13: str s0, [x0], #4
    subs x10, x10, #1
    b.ne 13b
14: add x1, x1, x4, lsl #2
    b 8b
99: ret

// ---- the way back through softmax and log softmax -----------------------------------------------

// pk_n_log_softmax_back(to, g, y, rows, n): along each row of y, an answer of log softmax,
// g - e^y * sum(g)
    N_ENTER log_softmax_back
    cbz x3, 99f
    cbz x4, 99f
    N_SAVE
    N_CONSTANTS
    mov w9, #0xc2ae0000             // -87
    dup v31.4s, w9
    N_TABLE x9, l_n_first
    and x28, x4, #3
    ldr q22, [x9, x28, lsl #4]
1:  movi v7.4s, #0x80, lsl #24
    mov x9, x1
    lsr x10, x4, #2
    cbz x10, 3f
2:  ldr q0, [x9], #16
    fadd v7.4s, v7.4s, v0.4s
    subs x10, x10, #1
    b.ne 2b
3:  cbz x28, 4f
    N_LOAD_PART 0, x9, w28
    fadd v0.4s, v7.4s, v0.4s
    bit v7.16b, v0.16b, v22.16b
4:  N_ACROSS 7, 0, x4
    dup v7.4s, v7.s[0]
    subs x10, x4, #16
    b.lt 7f
    .p2align 4
5:  N4LD 16, x2
    N_NOTLOW 16, 20, 6f
    N_EXP4
    N4LD 0, x1
    N4X fmul, 16, 16, v7.4s
    add x1, x1, #64
    add x2, x2, #64
    N4 fsub, 0, 0, 16
    N4ST 0, x0
    add x0, x0, #64
    subs x10, x10, #16
    b.ge 5b
    N_TABLE x9, l_n_first           // (the fast way used v22)
    ldr q22, [x9, x28, lsl #4]
    b 7f
6:  mov x11, #4                     // some of these 16 are far below
61: ldr q0, [x2], #16
    bl l_n_exp1
    ldr q1, [x1], #16
    fmul v0.4s, v0.4s, v7.4s
    fsub v0.4s, v1.4s, v0.4s
    str q0, [x0], #16
    subs x11, x11, #1
    b.ne 61b
    subs x10, x10, #16
    b.ge 5b
7:  and x10, x10, #15
    lsr x11, x10, #2
    cbz x11, 9f
8:  ldr q0, [x2], #16
    bl l_n_exp1
    ldr q1, [x1], #16
    fmul v0.4s, v0.4s, v7.4s
    fsub v0.4s, v1.4s, v0.4s
    str q0, [x0], #16
    subs x11, x11, #1
    b.ne 8b
9:  cbz x28, 10f
    N_LOAD_PART 0, x2, w28
    bl l_n_exp1
    N_LOAD_PART 1, x1, w28
    fmul v0.4s, v0.4s, v7.4s
    fsub v0.4s, v1.4s, v0.4s
    N_STORE_PART 0, x0, w28
    add x0, x0, x28, lsl #2
    add x1, x1, x28, lsl #2
    add x2, x2, x28, lsl #2
10: subs x3, x3, #1
    b.ne 1b
    N_DONE
99: ret

// pk_n_softmax_back(to, g, y, rows, n): along each row of y, an answer of softmax,
// (g - sum(g * y)) * y
.macro N_SB_TERM r
.altmacro
    N_SB_TERM_ %\r, %9+\r, %13+\r, %24+\r
.noaltmacro
.endm
.macro N_SB_TERM_ r, g, y, s
    ldr q\r, [x\g], #16
    ldr q4, [x\y], #16
    fmul v\r\().4s, v\r\().4s, v4.4s
    fadd v\s\().4s, v\s\().4s, v\r\().4s
.endm
.macro N_SB_PART s, g, y
    N_LOAD_PART 0, \g, w28
    N_LOAD_PART 1, \y, w28
    fmul v0.4s, v0.4s, v1.4s
    fadd v0.4s, v\s\().4s, v0.4s
    bit v\s\().16b, v0.16b, v29.16b
.endm
.macro N_SB_ROW s                   // one row of answers, its sum in s-s
    dup v30.4s, v\s\().s[0]
    subs x6, x4, #16
    b.lt 76f
    .p2align 4
75: N4LD 0, x1
    N4LD 4, x2
    N4X fsub, 0, 0, v30.4s
    add x1, x1, #64
    add x2, x2, #64
    N4 fmul, 0, 0, 4
    N4ST 0, x0
    add x0, x0, #64
    subs x6, x6, #16
    b.ge 75b
76: adds x6, x6, #16
    b.eq 78f
77: ldr s0, [x1], #4
    ldr s4, [x2], #4
    fsub s0, s0, s30
    fmul s0, s0, s4
    str s0, [x0], #4
    subs x6, x6, #1
    b.ne 77b
78:
.endm
    N_ENTER softmax_back
    cbz x3, 99f
    cbz x4, 99f
    N_SAVE
    lsl x8, x4, #2
    lsr x7, x4, #2
    and x28, x4, #3
    N_TABLE x9, l_n_first
    ldr q29, [x9, x28, lsl #4]
1:  subs x3, x3, #4                 // four rows: each sum waits for itself, not for the others
    b.lt 20f
    mov x9, x1
    add x10, x1, x8
    add x11, x1, x8, lsl #1
    add x12, x10, x8, lsl #1
    mov x13, x2
    add x14, x2, x8
    add x15, x2, x8, lsl #1
    add x16, x14, x8, lsl #1
    movi v24.4s, #0x80, lsl #24
    mov v25.16b, v24.16b
    mov v26.16b, v24.16b
    mov v27.16b, v24.16b
    mov x6, x7
    cbz x6, 3f
    .p2align 4
2:
.irp r, 0, 1, 2, 3
    N_SB_TERM \r
.endr
    subs x6, x6, #1
    b.ne 2b
3:  cbz x28, 4f
    N_SB_PART 24, x9, x13
    N_SB_PART 25, x10, x14
    N_SB_PART 26, x11, x15
    N_SB_PART 27, x12, x16
4:  N_ACROSS 24, 0, x4
    N_ACROSS 25, 0, x4
    N_ACROSS 26, 0, x4
    N_ACROSS 27, 0, x4
    N_SB_ROW 24
    N_SB_ROW 25
    N_SB_ROW 26
    N_SB_ROW 27
    b 1b
20: adds x3, x3, #4
    b.eq 23f
21: mov x9, x1                      // and the rest one at a time
    mov x13, x2
    movi v24.4s, #0x80, lsl #24
    mov x6, x7
    cbz x6, 25f
22: N_SB_TERM 0
    subs x6, x6, #1
    b.ne 22b
25: cbz x28, 24f
    N_SB_PART 24, x9, x13
24: N_ACROSS 24, 0, x4
    N_SB_ROW 24
    subs x3, x3, #1
    b.ne 21b
23: N_DONE
99: ret

// ---- functions of a few operations ----------------------------------------------------------------

// pk_n_relu(to, x, n): the larger of x and 0. (A -0 becomes 0, but among the last n % 8
// numbers it stays -0, as with PyTorch.)
    N_ENTER relu
    movi v31.2d, #0
    subs x2, x2, #32
    b.lt 2f
    .p2align 4
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x1, #64]
    ldp q6, q7, [x1, #96]
    add x1, x1, #128
.irp r, 0, 1, 2, 3, 4, 5, 6, 7
    fmax v\r\().4s, v\r\().4s, v31.4s
.endr
    subs x2, x2, #32
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    add x0, x0, #128
    b.ge 1b
2:  and x3, x2, #31
    subs x3, x3, #8
    b.lt 4f
3:  ldp q0, q1, [x1], #32
    fmax v0.4s, v0.4s, v31.4s
    fmax v1.4s, v1.4s, v31.4s
    stp q0, q1, [x0], #32
    subs x3, x3, #8
    b.ge 3b
4:  ands x3, x3, #7
    b.eq 6f
5:  ldr s0, [x1], #4
    fcmp s0, #0.0
    fcsel s0, s31, s0, mi           // (not a number stays so)
    str s0, [x0], #4
    subs x3, x3, #1
    b.ne 5b
6:  ret

// the whole function pk_n_<name>(to, g, y, n) out of two macros: N_VEC_<name> takes g in
// v<g> and y in v<y> and leaves the answer in v<g>; N_LAST_<name> has them in s0 and s4
.macro N_PAIRS name
    N_ENTER \name
    movi v31.2d, #0
    fmov v30.4s, #1.0
    subs x3, x3, #16
    b.lt 2f
    .p2align 4
1:  N4LD 0, x1
    N4LD 4, x2
    add x1, x1, #64
    add x2, x2, #64
    N_VEC_\name 0, 4, 16
    N_VEC_\name 1, 5, 17
    N_VEC_\name 2, 6, 18
    N_VEC_\name 3, 7, 19
    subs x3, x3, #16
    N4ST 0, x0
    add x0, x0, #64
    b.ge 1b
2:  tbz x3, #3, 3f
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x2], #32
    N_VEC_\name 0, 4, 16
    N_VEC_\name 1, 5, 17
    stp q0, q1, [x0], #32
3:  ands x3, x3, #7
    b.eq 5f
4:  ldr s0, [x1], #4
    ldr s4, [x2], #4
    N_LAST_\name
    str s0, [x0], #4
    subs x3, x3, #1
    b.ne 4b
5:  ret
.endm

.macro N_VEC_relu_back g, y, t      // g where y is above 0 (or not a number)
    fcmle v\t\().4s, v\y\().4s, #0.0
    bic v\g\().16b, v\g\().16b, v\t\().16b
.endm
.macro N_LAST_relu_back
    fcmp s4, #0.0
    fcsel s0, s31, s0, ls
.endm
.macro N_VEC_sigmoid_back g, y, t   // g * (1 - y) * y
    fsub v\t\().4s, v30.4s, v\y\().4s
    fmul v\g\().4s, v\g\().4s, v\t\().4s
    fmul v\g\().4s, v\g\().4s, v\y\().4s
.endm
.macro N_LAST_sigmoid_back
    fsub s1, s30, s4
    fmul s0, s0, s1
    fmul s0, s0, s4
.endm
.macro N_VEC_tanh_back g, y, t      // g * (1 - y * y), the last n % 8 fused
    fmul v\t\().4s, v\y\().4s, v\y\().4s
    fsub v\t\().4s, v30.4s, v\t\().4s
    fmul v\g\().4s, v\g\().4s, v\t\().4s
.endm
.macro N_LAST_tanh_back
    fmsub s1, s4, s4, s30
    fmul s0, s0, s1
.endm

    N_PAIRS relu_back               // y: what relu gave, or what it was given
    N_PAIRS sigmoid_back
    N_PAIRS tanh_back

// pk_n_scale(to, x, n, by in s0): x * by
    N_ENTER scale
    subs x2, x2, #32
    b.lt 2f
    .p2align 4
1:  ldp q16, q17, [x1]
    ldp q18, q19, [x1, #32]
    ldp q20, q21, [x1, #64]
    ldp q22, q23, [x1, #96]
    add x1, x1, #128
.irp r, 16, 17, 18, 19, 20, 21, 22, 23
    fmul v\r\().4s, v\r\().4s, v0.s[0]
.endr
    subs x2, x2, #32
    stp q16, q17, [x0]
    stp q18, q19, [x0, #32]
    stp q20, q21, [x0, #64]
    stp q22, q23, [x0, #96]
    add x0, x0, #128
    b.ge 1b
2:  ands x3, x2, #31
    b.eq 5f
    subs x3, x3, #4
    b.lt 4f
3:  ldr q16, [x1], #16
    fmul v16.4s, v16.4s, v0.s[0]
    str q16, [x0], #16
    subs x3, x3, #4
    b.ge 3b
4:  ands x3, x3, #3
    b.eq 5f
41: ldr s16, [x1], #4
    fmul s16, s16, s0
    str s16, [x0], #4
    subs x3, x3, #1
    b.ne 41b
5:  ret

// pk_n_causal_mask(scores, rows, n, first): minus infinity over the diagonal. The rows are
// rows first, first + 1 ... of a table with n columns; row r keeps its columns 0 to r.
    N_ENTER causal_mask
    cbz x1, 9f
    mvni v0.4s, #0x7f, msl #16      // -infinity
    lsl x8, x2, #2
1:  add x3, x3, #1
    cmp x3, x2
    b.ge 9f                         // this row and the ones after keep everything
    add x9, x0, x3, lsl #2
    sub x10, x2, x3
    subs x10, x10, #16
    b.lt 3f
2:  stp q0, q0, [x9], #32
    stp q0, q0, [x9], #32
    subs x10, x10, #16
    b.ge 2b
3:  tbz x10, #3, 4f
    stp q0, q0, [x9], #32
4:  tbz x10, #2, 5f
    str q0, [x9], #16
5:  tbz x10, #1, 6f
    str d0, [x9], #8
6:  tbz x10, #0, 7f
    str s0, [x9]
7:  add x0, x0, x8
    subs x1, x1, #1
    b.ne 1b
9:  ret

// ---- gelu with approximate="tanh" ------------------------------------------------------------------
//
// 0.5 * x * (1 + tanh(b * (x + k * x^3))). PyTorch's tanh is SLEEF's: e^|x| in pairs of
// numbers (the second holds what the first had to round away), then (e - 1/e) / (e + 1/e) in
// pairs. SLEEF finds what a sum rounds away in six operations; where one of the two numbers
// is known to be the larger, or a multiple of the other's last place, three give the same
// number. Here that is so everywhere, and x less q ln 2 is exact. Two vectors go side by side.

    .section __TEXT,__const
    .p2align 5
l_n_t:
    .long 0x3fb8aa3b, 0x3f317200, 0x35bfbe8e, 0x394fb7ff    // 1/ln 2, ln 2 in two pieces, 1/7! or so
    .long 0x3d372713, 0x3f4c422a, 0x3e095d4e, 0x410aa123    // k, b, 3 k; from where on tanh is 1
    N_8 0x3ab6bf7c                  // 32: 1/6!, 1/5!, 1/4!, 1/3! or so
    N_8 0x3c08890d
    N_8 0x3d2aaa5c
    N_8 0x3e2aaaaa
    .section __TEXT,__text,regular,pure_instructions

.macro N2 op, d, a, b               // registers in twos here, named by the first
.altmacro
    N_VVV \op, %\d, %\a, %\b
    N_VVV \op, %\d+1, %\a+1, %\b+1
.noaltmacro
.endm
.macro N2X op, d, a, x
.altmacro
    N_VVX \op, %\d, %\a, \x
    N_VVX \op, %\d+1, %\a+1, \x
.noaltmacro
.endm
.macro N2R op, d, r, b
.altmacro
    N_VXV \op, %\d, \r, %\b
    N_VXV \op, %\d+1, \r, %\b+1
.noaltmacro
.endm
.macro N2U op, d, a
.altmacro
    N_VV \op, %\d, %\a
    N_VV \op, %\d+1, %\a+1
.noaltmacro
.endm
.macro N2MV d, a
.altmacro
    N_MOV %\d, %\a
    N_MOV %\d+1, %\a+1
.noaltmacro
.endm
.macro N2SET d, r
.altmacro
    N_MOV %\d, \r
    N_MOV %\d+1, \r
.noaltmacro
.endm

// tanh of v0 and v1, SLEEF's to the last bit, into v2 and v3. Leaves v0 and v1; uses the rest
// up to v25, with the table's lanes in v26 and v27 and v28-v30 as N_CONSTANTS leaves them
.macro N_TANH2
    N2U fabs, 2, 0
    N2X fmul, 4, 2, v26.s[0]
    N2U frintn, 4, 4                // q
    N2X fmls, 2, 4, v26.s[1]        // x - q ln 2 in 6 and 8
    N2X fmul, 10, 4, v26.s[2]
    N2 fsub, 6, 2, 10
    N2 fsub, 8, 6, 2
    N2 fadd, 8, 8, 10
    ldp q12, q13, [x17, #32]
    N2X fmla, 12, 6, v26.s[3]
    ldp q14, q15, [x17, #64]
    N2 fmla, 14, 12, 6
    ldp q12, q13, [x17, #96]
    N2 fmla, 12, 14, 6
    ldp q16, q17, [x17, #128]
    N2 fmul, 14, 12, 6              // the rest of the series in pairs: times s,
    N2MV 10, 14
    N2 fmls, 10, 12, 6              // (what was rounded away, its sign turned)
    N2 fmla, 10, 12, 8
    N2 fadd, 18, 14, 16             // plus 1/3!
    N2 fsub, 20, 18, 16
    N2 fsub, 14, 14, 20
    N2 fsub, 14, 14, 10
    N2 fmul, 12, 6, 18              // times s
    N2MV 10, 12
    N2 fmls, 10, 18, 6
    N2 fmla, 10, 18, 8
    N2 fmls, 10, 14, 6
    N2X fadd, 18, 12, v30.4s        // plus 1/2
    N2X fsub, 20, 18, v30.4s
    N2 fsub, 12, 12, 20
    N2 fsub, 14, 12, 10
    N2 fmul, 16, 6, 6               // s * s
    N2 fadd, 22, 6, 6
    N2MV 20, 16
    N2 fmls, 20, 6, 6
    N2 fmla, 20, 8, 22
    N2 fmul, 12, 16, 18             // times that
    N2MV 10, 12
    N2 fmls, 10, 18, 16
    N2 fmla, 10, 18, 20
    N2 fmls, 10, 14, 16
    N2 fadd, 14, 6, 12              // plus s
    N2 fsub, 16, 14, 6
    N2 fsub, 12, 12, 16
    N2 fadd, 8, 8, 10
    N2 fsub, 12, 12, 8
    N2X fadd, 16, 14, v28.4s        // plus 1
    N2R fsub, 18, 28, 16
    N2 fadd, 14, 14, 18
    N2 fadd, 14, 14, 12
    N2X fcvtzs, 4, 4, #23           // times 2^q: e^|x| in 4 and 6
    N2X add, 8, 4, v28.4s
    N2 add, 4, 16, 4
    N2 fmul, 6, 14, 8
    N2R fdiv, 8, 28, 4              // 1/e^|x| in 8 and 10
    N2SET 10, 28
    N2 fmls, 10, 8, 4
    N2 fmls, 10, 8, 6
    N2 fmul, 10, 8, 10
    N2 fsub, 12, 4, 8               // the difference in 12 and 14
    N2 fsub, 14, 4, 12
    N2 fsub, 14, 14, 8
    N2 fadd, 14, 14, 6
    N2 fsub, 14, 14, 10
    N2 fadd, 16, 4, 8               // the sum in 16 and 8
    N2 fsub, 18, 4, 16
    N2 fadd, 8, 8, 18
    N2 fadd, 8, 8, 6
    N2 fadd, 8, 8, 10
    N2R fdiv, 18, 28, 16            // one over the other
    N2 fmul, 20, 12, 18
    N2MV 10, 20
    N2 fmls, 10, 12, 18
    N2SET 22, 28
    N2 fmls, 22, 18, 16
    N2 fmls, 22, 18, 8
    N2 fmls, 10, 18, 14
    N2 fmls, 10, 22, 20
    N2 fsub, 20, 20, 10
    N2U fabs, 2, 0
    N2X fcmgt, 2, 2, v31.4s
    bit v20.16b, v28.16b, v2.16b
    bit v21.16b, v28.16b, v3.16b
    N_SIGNED 2, 20, 0
    N_SIGNED 3, 21, 1
.endm

// 0.5 * x * (1 + tanh(b * (x + k * x * x * x)))
.macro N_TWO_gelu_tanh
    N2 fmul, 2, 0, 0
    N2MV 24, 0
    N2 fmul, 2, 2, 0
    N2X fmul, 2, 2, v27.s[0]
    N2 fadd, 2, 2, 0
    N2X fmul, 0, 2, v27.s[1]
    N_TANH2
    N2X fmul, 24, 24, v30.4s
    N2X fadd, 2, 2, v28.4s
    N2 fmul, 0, 24, 2
.endm
.macro N_LAST_gelu_tanh
    fmul s0, s8, s8
    fmul s0, s0, s8
    fmadd s0, s0, s11, s8
    fmul s0, s0, s12
    bl _tanhf
    fmov s1, #1.0
    fmov s2, #0.5
    fadd s0, s0, s1
    fmul s1, s8, s2
    fmul s0, s1, s0
.endm

// its gradient, with t that tanh: g * (0.5 * (1 + t) + 0.5 * x * (1 - t * t) * (b * (1 + 3 k x * x)))
.macro N_TWO_gelu_back_tanh
    N_TWO_gelu_back_tanh_
    ldp q4, q5, [x21], #32
    N2 fmul, 0, 4, 2
.endm
.macro N_TWO_gelu_back_tanh_
    N2 fmul, 2, 0, 0
    N2MV 24, 0
    N2 fmul, 2, 2, 0
    N2X fmul, 2, 2, v27.s[0]
    N2 fadd, 2, 2, 0
    N2X fmul, 0, 2, v27.s[1]
    N_TANH2
    N2 fmul, 4, 24, 24
    N2 fmul, 6, 2, 2
    N2X fmul, 4, 4, v27.s[2]
    N2X fadd, 2, 2, v28.4s
    N2R fsub, 6, 28, 6
    N2X fadd, 4, 4, v28.4s
    N2X fmul, 24, 24, v30.4s
    N2X fmul, 4, 4, v27.s[1]
    N2 fmul, 6, 6, 24
    N2X fmul, 2, 2, v30.4s
    N2 fmul, 6, 6, 4
    N2 fadd, 2, 2, 6
.endm
.macro N_LAST_gelu_back_tanh
    fmul s10, s8, s8
    fmul s0, s10, s8
    fmadd s0, s0, s11, s8
    fmul s0, s0, s12
    bl _tanhf
    fmov s1, #1.0
    fmov s2, #0.5
    fadd s3, s0, s1
    fmul s3, s3, s2                 // 0.5 * (1 + t)
    fmsub s4, s0, s0, s1            // 1 - t * t
    fmadd s5, s13, s10, s1
    fmul s5, s5, s12
    fmul s6, s8, s2
    fmul s6, s6, s4
    fmul s6, s6, s5
    fadd s3, s3, s6
    fmul s0, s9, s3
.endm

.macro N_EACH_TANH name, two
    N_ENTER \name
.if \two
    cbz x3, 99f
.else
    cbz x2, 99f
.endif
    N_SAVE
    mov x19, x0
.if \two
    mov x21, x1
    mov x20, x2
    mov x22, x3
.else
    mov x20, x1
    mov x22, x2
.endif
    N_CONSTANTS
    N_TABLE x17, l_n_t
    ldp q26, q27, [x17]
    dup v31.4s, v27.s[3]
    subs x22, x22, #8
    b.lt 2f
    .p2align 4
1:  ldp q0, q1, [x20], #32
    N_TWO_\name
    subs x22, x22, #8
    stp q0, q1, [x19], #32
    b.ge 1b
2:  ands x22, x22, #7
    b.eq 7f
    N_TABLE x17, l_n_t              // the last ones, with the C library's tanh
    ldp s11, s12, [x17, #16]        // (k, b, 3 k where calls leave them alone)
    ldr s13, [x17, #24]
6:  ldr s8, [x20], #4
.if \two
    ldr s9, [x21], #4
.endif
    N_LAST_\name
    str s0, [x19], #4
    subs x22, x22, #1
    b.ne 6b
7:  N_DONE
99: ret
.endm

    N_EACH_TANH gelu_tanh, 0        // pk_n_gelu_tanh(to, x, n)
    N_EACH_TANH gelu_back_tanh, 1   // pk_n_gelu_back_tanh(to, g, x, n)

// ======== float64 ================================================================================
//
// The same functions for float64, named .._f8: two numbers to a vector where there were four,
// so PyTorch's lanes are two, its loops take 4 numbers a turn, and the last n % 4 go the
// other way. e^x, log and erf are those of _front.math.s (SLEEF's as well), called on blocks.

    .section __TEXT,__const
    .p2align 4
l_n_over_f8:                        // 1/1 1/2 ... 1/16, rounded
    .double 1.0, 0.5, 0.333333333333333333, 0.25, 0.2, 0.166666666666666667, 0.142857142857142857, 0.125
    .double 0.111111111111111111, 0.1, 0.0909090909090909091, 0.0833333333333333333
    .double 0.0769230769230769231, 0.0714285714285714286, 0.0666666666666666667, 0.0625
l_n_ones_f8:
    .double 1.0, 1.0, 1.0, 1.0
    .double 0.0, 0.0, 0.0, 0.0
    .section __TEXT,__text,regular,pure_instructions

// ---- layer norm ----------------------------------------------------------------------------------

// one step of a chunk: the mean moves by 1/k of the distance, the squares by the product
// of the distances before and after. Means in v0.., squares in v4.., for W rows
.macro N_DLN_STEP W, c, k, at
    ldr q16, [x9, #\at]
.if \W == 4
    ldr q17, [x10, #\at]
    ldr q18, [x11, #\at]
    ldr q19, [x12, #\at]
.endif
    fsub v20.2d, v16.2d, v0.2d
.if \W == 4
    fsub v21.2d, v17.2d, v1.2d
    fsub v22.2d, v18.2d, v2.2d
    fsub v23.2d, v19.2d, v3.2d
.endif
    fmla v0.2d, v20.2d, \c\().d[\k]
.if \W == 4
    fmla v1.2d, v21.2d, \c\().d[\k]
    fmla v2.2d, v22.2d, \c\().d[\k]
    fmla v3.2d, v23.2d, \c\().d[\k]
.endif
    subs x14, x14, #1
    fsub v16.2d, v16.2d, v0.2d
.if \W == 4
    fsub v17.2d, v17.2d, v1.2d
    fsub v18.2d, v18.2d, v2.2d
    fsub v19.2d, v19.2d, v3.2d
.endif
    fmla v4.2d, v20.2d, v16.2d
.if \W == 4
    fmla v5.2d, v21.2d, v17.2d
    fmla v6.2d, v22.2d, v18.2d
    fmla v7.2d, v23.2d, v19.2d
.endif
.endm

// put the moments in v0-v7 (of x25 vectors) together with those at [x23] (of x28 vectors)
.macro N_DLN_JOIN W
    add x27, x25, x28
    scvtf d29, x28
    scvtf d28, x25
    scvtf d30, x27
    fdiv d28, d28, d30
.if \W == 4
    ldp q16, q17, [x23]
    ldp q18, q19, [x23, #32]
    ldp q20, q21, [x23, #64]
    ldp q22, q23, [x23, #96]
.else
    ldr q16, [x23]
    ldr q20, [x23, #64]
.endif
    N_DLN_JOIN1 v0, v4, v16, v20
.if \W == 4
    N_DLN_JOIN1 v1, v5, v17, v21
    N_DLN_JOIN1 v2, v6, v18, v22
    N_DLN_JOIN1 v3, v7, v19, v23
.endif
.endm
.macro N_DLN_JOIN1 m, q, m0, q0
    fsub \m\().2d, \m\().2d, \m0\().2d          // how far apart the two means are
    fadd \q\().2d, \q0\().2d, \q\().2d
    fmul \q0\().2d, \m\().2d, v29.d[0]
    fmul \m\().2d, \m\().2d, v28.d[0]
    fmla \q\().2d, \q0\().2d, \m\().2d
    fadd \m\().2d, \m0\().2d, \m\().2d
.endm
.macro N_DLN_KEEP W
.if \W == 4
    stp q0, q1, [x23]
    stp q2, q3, [x23, #32]
    stp q4, q5, [x23, #64]
    stp q6, q7, [x23, #96]
.else
    str q0, [x23]
    str q4, [x23, #64]
.endif
.endm

// two rows at once: the odd number at the end of each (in x, if n is odd) gives the first mean
// and 0 squares; lane 0 (means in a, squares in c) and lane 1 (b and d) join that one after the
// other. How many numbers there were before each, and the share it brings, are in v11 and v10.
// Leaves the mean in m and 1/deviation in r
.macro N_DLN_LANES m, r, x, a, b, c, d
    movi \m\().2d, #0
    movi \r\().2d, #0
    tbz x3, #0, 70f
    fadd \m\().2d, \m\().2d, \x\().2d
    fsub \x\().2d, \x\().2d, \m\().2d
    fmla \r\().2d, \m\().2d, \x\().2d
70: N_DLN_LANE \m, \r, \a, \c, 0
    N_DLN_LANE \m, \r, \b, \d, 1
    fdiv \r\().2d, \r\().2d, v9.2d
    fadd \r\().2d, \r\().2d, v8.2d
    fsqrt \r\().2d, \r\().2d
    fdiv \r\().2d, v12.2d, \r\().2d
.endm
.macro N_DLN_LANE m, r, a, c, k
    fsub v28.2d, \a\().2d, \m\().2d
    fmla \m\().2d, v28.2d, v10.d[\k]
    fmul v29.2d, v28.2d, v28.2d
    fmul v29.2d, v29.2d, v10.d[\k]
    fmla \c\().2d, v29.2d, v11.d[\k]
    fadd \r\().2d, \r\().2d, \c\().2d
.endm

// the mean and 1/deviation of W rows of x from x1 on, to [x6] and [x7]
.macro N_DLN_MOMENTS W
    mov x9, x1
.if \W == 4
    add x10, x1, x8
    add x11, x1, x8, lsl #1
    add x12, x10, x8, lsl #1
.endif
    movi v0.2d, #0
    movi v4.2d, #0
.if \W == 4
    movi v1.2d, #0
    movi v2.2d, #0
    movi v3.2d, #0
    movi v5.2d, #0
    movi v6.2d, #0
    movi v7.2d, #0
.endif
    cbz x16, 8f
    mov x15, #0                     // which chunk
    mov x22, x19                    // vectors to go
    mov x27, x20
    mov x28, x17                    // no level holds anything yet
1:  str xzr, [x27], #8
    subs x28, x28, #1
    b.gt 1b
    b 3f
    .p2align 4
2:  movi v0.2d, #0                  // a chunk
    movi v4.2d, #0
.if \W == 4
    movi v1.2d, #0
    movi v2.2d, #0
    movi v3.2d, #0
    movi v5.2d, #0
    movi v6.2d, #0
    movi v7.2d, #0
.endif
3:  cmp x22, #16
    csel x25, x22, x13, lt          // x13 is 16
    sub x22, x22, x25
    mov x14, x25
    ldr q24, [x30, #0]
    N_DLN_STEP \W, v24, 0, 0
    b.eq 4f
    N_DLN_STEP \W, v24, 1, 16
    b.eq 4f
    ldr q24, [x30, #16]
    N_DLN_STEP \W, v24, 0, 32
    b.eq 4f
    N_DLN_STEP \W, v24, 1, 48
    b.eq 4f
    ldr q24, [x30, #32]
    N_DLN_STEP \W, v24, 0, 64
    b.eq 4f
    N_DLN_STEP \W, v24, 1, 80
    b.eq 4f
    ldr q24, [x30, #48]
    N_DLN_STEP \W, v24, 0, 96
    b.eq 4f
    N_DLN_STEP \W, v24, 1, 112
    b.eq 4f
    ldr q24, [x30, #64]
    N_DLN_STEP \W, v24, 0, 128
    b.eq 4f
    N_DLN_STEP \W, v24, 1, 144
    b.eq 4f
    ldr q24, [x30, #80]
    N_DLN_STEP \W, v24, 0, 160
    b.eq 4f
    N_DLN_STEP \W, v24, 1, 176
    b.eq 4f
    ldr q24, [x30, #96]
    N_DLN_STEP \W, v24, 0, 192
    b.eq 4f
    N_DLN_STEP \W, v24, 1, 208
    b.eq 4f
    ldr q24, [x30, #112]
    N_DLN_STEP \W, v24, 0, 224
    b.eq 4f
    N_DLN_STEP \W, v24, 1, 240
4:  add x9, x9, #256
.if \W == 4
    add x10, x10, #256
    add x11, x11, #256
    add x12, x12, #256
.endif
    add x15, x15, #1
    mov x24, x15                    // its low zeros say how many levels are complete
    mov x23, x21
    mov x26, x20
    mov x14, x17
5:  ldr x28, [x26]
    cbz x28, 6f
    N_DLN_JOIN \W
    mov x25, x27
6:  subs x14, x14, #1
    b.le 7f
    tbnz x24, #0, 7f
    str xzr, [x26], #8              // this level is complete: on to the next
    add x23, x23, #128
    lsr x24, x24, #1
    b 5b
7:  str x25, [x26]
    cmp x15, x16
    b.eq 10f
    N_DLN_KEEP \W
    b 2b
10: cmp x17, #1                     // all chunks done; with one level, so is the row
    b.eq 8f
    N_DLN_KEEP \W
    mov x24, #1
11: ldr x25, [x20, x24, lsl #3]     // the levels above, onto level 0
    cbz x25, 14f
    add x9, x21, x24, lsl #7
    ldp q0, q1, [x9]
    ldp q2, q3, [x9, #32]
    ldp q4, q5, [x9, #64]
    ldp q6, q7, [x9, #96]
    mov x23, x21
    ldr x28, [x20]
    cbz x28, 13f
    N_DLN_JOIN \W
    mov x25, x27
13: str x25, [x20]
    N_DLN_KEEP \W
14: add x24, x24, #1
    cmp x24, x17
    b.lt 11b
    ldp q0, q1, [x21]
    ldp q2, q3, [x21, #32]
    ldp q4, q5, [x21, #64]
    ldp q6, q7, [x21, #96]
8:  add x9, x1, x19, lsl #4         // (the odd number at the end of each row, if there is one)
    add x10, x9, x8
    add x11, x9, x8, lsl #1
    add x12, x10, x8, lsl #1
    movi v24.2d, #0
    movi v25.2d, #0
    tbz x3, #0, 9f
.if \W == 4
    ldr d24, [x9]
    ld1 {v24.d}[1], [x10]
    ldr d25, [x11]
    ld1 {v25.d}[1], [x12]
.else
    ld1r {v24.2d}, [x9]
.endif
9:
.if \W == 4
    zip1 v16.2d, v0.2d, v1.2d       // lanes of rows become rows of lanes
    zip2 v17.2d, v0.2d, v1.2d
    zip1 v18.2d, v4.2d, v5.2d
    zip2 v19.2d, v4.2d, v5.2d
    zip1 v20.2d, v2.2d, v3.2d
    zip2 v21.2d, v2.2d, v3.2d
    zip1 v22.2d, v6.2d, v7.2d
    zip2 v23.2d, v6.2d, v7.2d
    N_DLN_LANES v0, v1, v24, v16, v17, v18, v19
    N_DLN_LANES v2, v3, v25, v20, v21, v22, v23
    stp q0, q2, [x6], #32
    stp q1, q3, [x7], #32
.else
    dup v16.2d, v0.d[0]
    dup v17.2d, v0.d[1]
    dup v18.2d, v4.d[0]
    dup v19.2d, v4.d[1]
    N_DLN_LANES v0, v1, v24, v16, v17, v18, v19
    str d0, [x6], #8
    str d1, [x7], #8
.endif
.endm

// (x - mean) / deviation * weight + bias, for W rows. The moments are at [x6] and [x7]
.macro N_DLN_OUT W
    ld1r {v20.2d}, [x6], #8
.if \W == 4
    ld1r {v21.2d}, [x6], #8
    ld1r {v22.2d}, [x6], #8
    ld1r {v23.2d}, [x6], #8
    ldp q13, q14, [x7], #32
.else
    ldr d13, [x7], #8
.endif
    mov x9, x1
    mov x23, x0
.if \W == 4
    add x10, x1, x8
    add x11, x1, x8, lsl #1
    add x12, x10, x8, lsl #1
    add x24, x0, x8
    add x25, x0, x8, lsl #1
    add x26, x24, x8, lsl #1
.endif
    mov x14, x4
    mov x15, x5
    subs x28, x3, #4
    b.lt 2f
    .p2align 4
1:  ldp q28, q29, [x14]             // the weights
    ldp q30, q31, [x15]             // the bias
    add x14, x14, x2, lsl #1        // 16 bytes a step, or 0 where there is none
    add x15, x15, x22, lsl #1
    ldp q0, q1, [x9], #32
.if \W == 4
    ldp q2, q3, [x10], #32
    ldp q4, q5, [x11], #32
    ldp q6, q7, [x12], #32
.endif
    N_DLN_OUT1 fsub, v20.2d, v20.2d, v21.2d, v21.2d, v22.2d, v22.2d, v23.2d, v23.2d, \W
    N_DLN_OUT1 fmul, v13.d[0], v13.d[0], v13.d[1], v13.d[1], v14.d[0], v14.d[0], v14.d[1], v14.d[1], \W
    N_DLN_OUT1 fmul, v28.2d, v29.2d, v28.2d, v29.2d, v28.2d, v29.2d, v28.2d, v29.2d, \W
    N_DLN_OUT1 fadd, v30.2d, v31.2d, v30.2d, v31.2d, v30.2d, v31.2d, v30.2d, v31.2d, \W
    stp q0, q1, [x23], #32
.if \W == 4
    stp q2, q3, [x24], #32
    stp q4, q5, [x25], #32
    stp q6, q7, [x26], #32
.endif
    subs x28, x28, #4
    b.ge 1b
2:  adds x28, x28, #4
    b.eq 4f
3:  ldr d28, [x14]                  // and the rest of the columns, one at a time
    ldr d30, [x15]
    add x14, x14, x2, lsr #1
    add x15, x15, x22, lsr #1
    N_DLN_OUT2 x9, x23, d20, v13.d[0]
.if \W == 4
    N_DLN_OUT2 x10, x24, d21, v13.d[1]
    N_DLN_OUT2 x11, x25, d22, v14.d[0]
    N_DLN_OUT2 x12, x26, d23, v14.d[1]
.endif
    subs x28, x28, #1
    b.ne 3b
4:
.endm
.macro N_DLN_OUT1 op, a, b, c, d, e, f, g, h, W
    \op v0.2d, v0.2d, \a
    \op v1.2d, v1.2d, \b
.if \W == 4
    \op v2.2d, v2.2d, \c
    \op v3.2d, v3.2d, \d
    \op v4.2d, v4.2d, \e
    \op v5.2d, v5.2d, \f
    \op v6.2d, v6.2d, \g
    \op v7.2d, v7.2d, \h
.endif
.endm
.macro N_DLN_OUT2 from, to, mean, scale
    ldr d0, [\from], #8
    fsub d0, d0, \mean
    fmul d0, d0, \scale
    fmul d0, d0, d28
    fadd d0, d0, d30
    str d0, [\to], #8
.endm

// pk_n_layer_norm_f8(to, x, rows, n, weight or 0, bias or 0, mean, 1/deviation, eps in d0)
    N_ENTER layer_norm_f8
    cbz x2, 99f
    N_SAVE
    sub sp, sp, #4080               // 28 counts, 28 levels of 128 bytes, and what is put by
    mov x20, sp
    add x21, sp, #240
    lsl x8, x3, #3                  // bytes to a row
    lsr x19, x3, #1                 // whole vectors to a row
    add x16, x19, #15
    lsr x16, x16, #4                // chunks
    mov x17, #1                     // levels: the log of the chunks, rounded up, at least 1
    cmp x16, #2
    b.le 1f
    sub x9, x16, #1
    clz x9, x9
    mov x17, #64
    sub x17, x17, x9
1:  mov x13, #16
    N_TABLE x30, l_n_over_f8        // (nothing is called from here on)
    dup v8.2d, v0.d[0]
    scvtf d9, x3
    dup v9.2d, v9.d[0]
    fmov v12.2d, #1.0
    and x14, x3, #1                 // joining the lanes: how many numbers there are before
    add x9, x14, x19                // each of the two, and the share that each brings
    add x10, x9, x19
    scvtf d11, x14
    scvtf d16, x9
    mov v11.d[1], v16.d[0]
    scvtf d17, x10
    mov v16.d[1], v17.d[0]
    scvtf d10, x19
    dup v10.2d, v10.d[0]
    fdiv v10.2d, v10.2d, v16.2d     // (0 of 1 for a single number)
    N_TABLE x9, l_n_ones_f8
    cmp x4, #0
    csel x4, x9, x4, eq             // no weights: ones, and the pointer stands still
    mov x10, #16
    csel x11, xzr, x10, eq
    add x9, x9, #32                 // (zeros)
    cmp x5, #0
    csel x5, x9, x5, eq
    csel x12, xzr, x10, eq
    stp x11, x12, [x29, #-32]
    mov x9, #16                     // the moments of up to 16 rows, then those rows again:
    mov x10, #4                     // what the last steps of the moments wait for then
    cmp x3, #512                    // overlaps with the next rows
    csel x9, x9, x10, le
    str x9, [x29, #-40]
20: ldr x9, [x29, #-40]             // a block of rows
    cmp x2, x9
    csel x9, x2, x9, lt
    sub x2, x2, x9
    stp x9, x2, [x29, #-56]
    stp x6, x7, [x29, #-72]
    str x1, [x29, #-80]
    subs x2, x9, #4
    b.lt 22f
21: N_DLN_MOMENTS 4
    add x1, x1, x8, lsl #2
    subs x2, x2, #4
    b.ge 21b
22: adds x2, x2, #4
    b.eq 24f
23: N_DLN_MOMENTS 1
    add x1, x1, x8
    subs x2, x2, #1
    b.ne 23b
24: ldp x6, x7, [x29, #-72]
    ldr x1, [x29, #-80]
    ldp x2, x22, [x29, #-32]
    ldr x16, [x29, #-56]
    subs x16, x16, #4
    b.lt 26f
25: N_DLN_OUT 4
    add x0, x0, x8, lsl #2
    add x1, x1, x8, lsl #2
    subs x16, x16, #4
    b.ge 25b
26: adds x16, x16, #4
    b.eq 28f
27: N_DLN_OUT 1
    add x0, x0, x8
    add x1, x1, x8
    subs x16, x16, #1
    b.ne 27b
28: ldr x2, [x29, #-48]
    add x16, x19, #15               // (chunks, again)
    lsr x16, x16, #4
    cbnz x2, 20b
    N_DONE
99: ret

// gy in v0, x in v2, weights in v4: the terms of the two sums in v24 and v26, and the
// gradients of the weights (v6) and the bias (v22) with theirs added
.macro N_DLNB_ONE
    fmul v24.2d, v0.2d, v2.2d
    fmul v26.2d, v0.2d, v4.2d
    fmul v28.2d, v2.2d, v18.d[0]
    fmul v24.2d, v24.2d, v4.2d
    fadd v28.2d, v28.2d, v20.2d
    fadd v22.2d, v22.2d, v0.2d
    fmul v28.2d, v28.2d, v0.2d
    fadd v6.2d, v6.2d, v28.2d
.endm

// pk_n_layer_norm_back_f8(gx or 0, gy, x, rows, n, weight or 0, {mean, 1/deviation,
// gweight or 0, gbias or 0})
    N_ENTER layer_norm_back_f8
    cbz x3, 99f
    cbz x4, 99f
    N_SAVE
    sub sp, sp, #32                 // where gradients nobody asked for go
    movi v0.2d, #0
    stp q0, q0, [sp]
    ldp x7, x8, [x6]
    ldp x9, x10, [x6, #16]
    mov x14, #32                    // 32 bytes a turn, or 0 where there is nothing to walk
    cmp x9, #0
    csel x12, xzr, x14, eq
    mov x15, sp
    csel x9, x15, x9, eq
    cmp x10, #0
    csel x13, xzr, x14, eq
    csel x10, x15, x10, eq
    N_TABLE x15, l_n_ones_f8
    cmp x5, #0
    csel x11, xzr, x14, eq
    csel x5, x15, x5, eq
    scvtf d8, x4
    fmov d9, #1.0
    fdiv d8, d9, d8                 // 1/n
1:  ldr d18, [x8], #8               // a row: a = 1/deviation
    ldr d19, [x7], #8               // the mean
    fnmul d20, d18, d19
    dup v20.2d, v20.d[0]            // b = -a * mean
    movi v16.2d, #0                 // the sum of gy * x * weight, from -0
    fneg v16.2d, v16.2d
    mov v17.16b, v16.16b            // the sum of gy * weight
    mov x19, x1
    mov x20, x2
    mov x21, x5
    mov x22, x9
    mov x23, x10
    subs x15, x4, #4
    b.lt 3f
    .p2align 4
2:  ldp q0, q1, [x19], #32
    ldp q2, q3, [x20], #32
    ldp q4, q5, [x21]
    ldp q6, q7, [x22]
    ldp q22, q23, [x23]
    add x21, x21, x11
    fmul v24.2d, v0.2d, v2.2d
    fmul v25.2d, v1.2d, v3.2d
    fmul v26.2d, v0.2d, v4.2d
    fmul v27.2d, v1.2d, v5.2d
    fmul v28.2d, v2.2d, v18.d[0]
    fmul v29.2d, v3.2d, v18.d[0]
    fadd v17.2d, v17.2d, v26.2d
    fmul v24.2d, v24.2d, v4.2d
    fmul v25.2d, v25.2d, v5.2d
    fadd v28.2d, v28.2d, v20.2d
    fadd v29.2d, v29.2d, v20.2d
    fadd v17.2d, v17.2d, v27.2d
    fadd v16.2d, v16.2d, v24.2d
    fmul v28.2d, v28.2d, v0.2d
    fmul v29.2d, v29.2d, v1.2d
    fadd v22.2d, v22.2d, v0.2d
    fadd v23.2d, v23.2d, v1.2d
    fadd v16.2d, v16.2d, v25.2d
    fadd v6.2d, v6.2d, v28.2d
    fadd v7.2d, v7.2d, v29.2d
    stp q22, q23, [x23]
    add x23, x23, x13
    stp q6, q7, [x22]
    add x22, x22, x12
    subs x15, x15, #4
    b.ge 2b
3:  tbz x4, #1, 4f                  // two more
    ldr q0, [x19], #16
    ldr q2, [x20], #16
    ldr q4, [x21]
    ldr q6, [x22]
    ldr q22, [x23]
    N_DLNB_ONE
    fadd v16.2d, v16.2d, v24.2d
    fadd v17.2d, v17.2d, v26.2d
    str q6, [x22]
    str q22, [x23]
    add x21, x21, x11, lsr #1
    add x22, x22, x12, lsr #1
    add x23, x23, x13, lsr #1
4:  tbz x4, #0, 5f                  // and the last one: the other lane of the sums stays
    ldr d0, [x19]
    ldr d2, [x20]
    ldr d4, [x21]
    ldr d6, [x22]
    ldr d22, [x23]
    N_DLNB_ONE
    fadd d24, d16, d24
    fadd d26, d17, d26
    mov v16.d[0], v24.d[0]
    mov v17.d[0], v26.d[0]
    str d6, [x22]
    str d22, [x23]
    cmp x4, #1
    b.eq 6f
5:  faddp d16, v16.2d
    faddp d17, v17.2d
6:  cbz x0, 11f
    fnmsub d21, d17, d19, d16       // b = (db * mean - ds) * a * a * a / n
    fmul d21, d21, d18
    fmul d21, d21, d18
    fmul d21, d21, d18
    fmul d21, d21, d8
    fmul d22, d17, d18
    fmul d22, d22, d8
    fnmadd d20, d21, d19, d22       // c = -b * mean - db * a / n
    dup v20.2d, v20.d[0]
    mov x19, x1
    mov x20, x2
    mov x21, x5
    subs x15, x4, #8
    b.lt 8f
    .p2align 4
7:  ldp q0, q1, [x19], #32          // gx = a * gy * weight + b * x + c
    ldp q2, q3, [x19], #32
    ldp q4, q5, [x20], #32
    ldp q6, q7, [x20], #32
    ldp q24, q25, [x21]
    add x21, x21, x11
    ldp q26, q27, [x21]
    add x21, x21, x11
.irp r, 0, 1, 2, 3
    fmul v\r\().2d, v\r\().2d, v18.d[0]
.endr
.irp r, 4, 5, 6, 7
    fmul v\r\().2d, v\r\().2d, v21.d[0]
.endr
    fmul v0.2d, v0.2d, v24.2d
    fmul v1.2d, v1.2d, v25.2d
    fmul v2.2d, v2.2d, v26.2d
    fmul v3.2d, v3.2d, v27.2d
    fadd v0.2d, v0.2d, v4.2d
    fadd v1.2d, v1.2d, v5.2d
    fadd v2.2d, v2.2d, v6.2d
    fadd v3.2d, v3.2d, v7.2d
.irp r, 0, 1, 2, 3
    fadd v\r\().2d, v\r\().2d, v20.2d
.endr
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x15, x15, #8
    b.ge 7b
8:  adds x15, x15, #8
    b.eq 11f
    cmp x11, #0                     // the weights' step for one number
    cset x17, ne
    lsl x17, x17, #3
9:  ldr d0, [x19], #8
    ldr d4, [x20], #8
    ldr d24, [x21]
    add x21, x21, x17
    fmul d0, d0, d18
    fmul d4, d4, d21
    fmul d0, d0, d24
    fadd d0, d0, d4
    fadd d0, d0, d20
    str d0, [x0], #8
    subs x15, x15, #1
    b.ne 9b
    b 11f
11: add x1, x1, x4, lsl #3
    add x2, x2, x4, lsl #3
    subs x3, x3, #1
    b.ne 1b
    N_DONE
99: ret

// ---- softmax, log softmax and the cross entropy ------------------------------------------------------

.macro N_DVVV op, d, a, b
    \op v\d\().2d, v\a\().2d, v\b\().2d
.endm
.macro N_DVVX op, d, a, x
    \op v\d\().2d, v\a\().2d, \x
.endm
.macro N_DVXV op, d, r, b
    \op v\d\().2d, v\r\().2d, v\b\().2d
.endm
.macro N4D op, d, a, b              // the sets of four registers again, for float64
.altmacro
    N_DVVV \op, %\d, %\a, %\b
    N_DVVV \op, %\d+1, %\a+1, %\b+1
    N_DVVV \op, %\d+2, %\a+2, %\b+2
    N_DVVV \op, %\d+3, %\a+3, %\b+3
.noaltmacro
.endm
.macro N4DX op, d, a, x
.altmacro
    N_DVVX \op, %\d, %\a, \x
    N_DVVX \op, %\d+1, %\a+1, \x
    N_DVVX \op, %\d+2, %\a+2, \x
    N_DVVX \op, %\d+3, %\a+3, \x
.noaltmacro
.endm

    .section __TEXT,__const
    .p2align 5
.macro N_4D bits                    // a constant, four times: two registers at one load
    .quad \bits, \bits, \bits, \bits
.endm
l_n_kx:                             // SLEEF's e^x for float64
    .quad 0x3ff71547652b82fe, 0x3fe62e42fefa3000    // 1/ln 2; ln 2 in two pieces, 1/4! or so
    .quad 0x3d53de6af278ece6, 0x3fa55555555554f9
    .quad 0x3f56c16c16c3396b, 0x3efa01a0127f883a    // 1/6!, 1/8!, 1/10!, 1/12! or so
    .quad 0x3e927e5d38a23654, 0x3e21e0c670afff06
    .quad 0x4338000000000000, 0x4338000000000000    // 64: 1.5 * 2^52
    .quad 0xc086200000000000, 0                     // 80: -708
    N_4D 0x3ec71ddef633fb47         // 96: 1/9!, 1/5!, 1/7!, 1/3!, 1/11! or so, 1/2
    N_4D 0x3f8111111110e7a5
    N_4D 0x3f2a01a01b4421fd
    N_4D 0x3fc555555555555e
    N_4D 0x3e5af6c36f75740c
    N_4D 0x3fe0000000000000
    .section __TEXT,__text,regular,pure_instructions

.macro N_DCONSTANTS                 // the table at x16, and v12-v15, v28 and v29
    N_TABLE x16, l_n_kx
    ldp q12, q13, [x16]
    ldp q14, q15, [x16, #32]
    ldr q28, [x16, #64]
    fmov v29.2d, #1.0
.endm

// e^x of the 8 numbers in set 16, none above 0; if one is under -708 or is not a number, to
// `far`. Uses the other sets; v30 and v31 are left alone. The whole part of x / ln 2 is
// found by adding 1.5 * 2^52, whose last bits then hold it
.macro N_DEXP4 far
    fmin v24.2d, v16.2d, v17.2d
    fmin v25.2d, v18.2d, v19.2d
    ldr d26, [x16, #80]
    fmin v24.2d, v24.2d, v25.2d
    fminp d24, v24.2d
    fcmp d24, d26
    b.lt \far
    N4DX fmul, 20, 16, v12.d[0]
    N4DX fadd, 20, 20, v28.2d
    N4DX fsub, 24, 20, v28.2d
    N4DX fmls, 16, 24, v12.d[1]
    N4DX fmls, 16, 24, v13.d[0]
    N4K 24, 96
    N4DX fmla, 24, 16, v15.d[0]
    N4K 0, 128
    N4DX fmla, 0, 16, v14.d[0]
    N4K 4, 160
    N4DX fmla, 4, 16, v14.d[1]
    N4D fmul, 8, 16, 16             // x^2
    N4D fmla, 4, 8, 24
    N4K 24, 192
    N4DX fmla, 24, 16, v13.d[1]
    N4D fmla, 24, 8, 0
    N4D fmul, 8, 8, 8               // x^4
    N4D fmla, 24, 8, 4
    N4D fmul, 8, 8, 8               // x^8
    N4K 4, 224
    N4DX fmla, 4, 16, v15.d[1]
    N4D fmla, 24, 8, 4
    N4K 0, 256
    N4D fmla, 0, 16, 24
    N4SET 24, 29
    N4D fmla, 24, 16, 0
    N4DX shl, 20, 20, #52
    N4SET 0, 29
    N4D fmla, 0, 16, 24
    N4D add, 16, 0, 20
.endm

// pk_n_log_softmax_f8(to, x, rows, n)
    N_ENTER log_softmax_f8
    cbz x2, 99f
    cbz x3, 99f
    N_SAVE
    sub sp, sp, #320                // 8 numbers at work, then the largest of up to 16 rows,
    mov x19, x0                     // then their sums
    mov x20, x1
    mov x21, x2
    mov x22, x3
    lsl x28, x3, #3                 // bytes to a row
1:  mov x23, #16                    // a block of rows
    mov x9, #4
    cmp x22, #512
    csel x23, x23, x9, le
    cmp x21, x23
    csel x23, x21, x23, lt
    sub x21, x21, x23
    mov x9, x20
    mov x15, x23
    add x13, sp, #64
2:  ld1r {v0.2d}, [x9]              // the largest of each
    mov v1.16b, v0.16b
    mov v2.16b, v0.16b
    mov v3.16b, v0.16b
    mov v4.16b, v0.16b
    mov v5.16b, v0.16b
    mov v6.16b, v0.16b
    mov v7.16b, v0.16b
    subs x10, x22, #16
    b.lt 4f
    .p2align 4
3:  ldp q16, q17, [x9], #32
    ldp q18, q19, [x9], #32
    ldp q20, q21, [x9], #32
    ldp q22, q23, [x9], #32
    fmax v0.2d, v0.2d, v16.2d
    fmax v1.2d, v1.2d, v17.2d
    fmax v2.2d, v2.2d, v18.2d
    fmax v3.2d, v3.2d, v19.2d
    fmax v4.2d, v4.2d, v20.2d
    fmax v5.2d, v5.2d, v21.2d
    fmax v6.2d, v6.2d, v22.2d
    fmax v7.2d, v7.2d, v23.2d
    subs x10, x10, #16
    b.ge 3b
4:  adds x10, x10, #16
    b.eq 6f
5:  ld1r {v16.2d}, [x9], #8
    fmax v1.2d, v1.2d, v16.2d
    subs x10, x10, #1
    b.ne 5b
6:  fmax v0.2d, v0.2d, v1.2d
    fmax v2.2d, v2.2d, v3.2d
    fmax v4.2d, v4.2d, v5.2d
    fmax v6.2d, v6.2d, v7.2d
    fmax v0.2d, v0.2d, v2.2d
    fmax v4.2d, v4.2d, v6.2d
    fmax v0.2d, v0.2d, v4.2d
    fmaxp d0, v0.2d
    str d0, [x13], #8
    subs x15, x15, #1
    b.ne 2b
    mov x25, x20
    mov x24, #0
7:  N_DCONSTANTS                    // the sum of e^(x - largest) of each
    add x9, sp, #64
    add x9, x9, x24, lsl #3
    ld1r {v31.2d}, [x9]
    movi v30.2d, #0
    fneg v30.2d, v30.2d             // from -0
    subs x26, x22, #8
    b.lt 10f
    .p2align 4
8:  N4LD 16, x25
    N4DX fsub, 16, 16, v31.2d
    N_DEXP4 9f
    add x25, x25, #64
    fadd v30.2d, v30.2d, v16.2d
    subs x26, x26, #8
    fadd v30.2d, v30.2d, v17.2d
    fadd v30.2d, v30.2d, v18.2d
    fadd v30.2d, v30.2d, v19.2d
    b.ge 8b
    b 10f
9:  mov x27, #8                     // some of these 8 are far below
    b 11f
10: ands x27, x26, #7               // what is left of the row
    b.eq 15f
11: fmov d8, d31
    fmov d9, d30                    // (a call keeps the first half of a register)
    mov d10, v30.d[1]
    mov x9, sp
    mov x10, x27
12: ldr d0, [x25], #8
    fsub d0, d0, d31
    str d0, [x9], #8
    subs x10, x10, #1
    b.ne 12b
    mov x0, sp
    mov x1, sp
    mov x2, x27
    bl _pk_m_exp_f8
    N_DCONSTANTS
    dup v31.2d, v8.d[0]
    fmov d30, d9
    mov v30.d[1], v10.d[0]
    mov x9, sp
    lsr x10, x27, #1
    cbz x10, 14f
13: ldr q0, [x9], #16
    fadd v30.2d, v30.2d, v0.2d
    subs x10, x10, #1
    b.ne 13b
14: tbz x27, #0, 141f
    ldr d0, [x9]                    // the last of an odd row: the other lane stays
    fadd d0, d30, d0
    mov v30.d[0], v0.d[0]
141:
    cmp x27, #8
    b.ne 15f
    subs x26, x26, #8
    b.ge 8b
    b 10b
15: cmp x22, #1
    b.eq 16f
    faddp d30, v30.2d
16: add x9, sp, #192
    str d30, [x9, x24, lsl #3]
    add x24, x24, #1
    cmp x24, x23
    b.ne 7b
    add x0, sp, #192                // their logs
    mov x1, x0
    mov x2, x23
    bl _pk_m_log_f8
    add x13, sp, #64
17: ld1r {v6.2d}, [x13]             // x - largest - log of the sum
    add x9, x13, #128
    ld1r {v7.2d}, [x9]
    subs x10, x22, #8
    b.lt 19f
    .p2align 4
18: ldp q0, q1, [x20], #32
    ldp q2, q3, [x20], #32
.irp r, 0, 1, 2, 3
    fsub v\r\().2d, v\r\().2d, v6.2d
.endr
.irp r, 0, 1, 2, 3
    fsub v\r\().2d, v\r\().2d, v7.2d
.endr
    stp q0, q1, [x19], #32
    stp q2, q3, [x19], #32
    subs x10, x10, #8
    b.ge 18b
19: adds x10, x10, #8
    b.eq 21f
20: ldr d0, [x20], #8
    fsub d0, d0, d6
    fsub d0, d0, d7
    str d0, [x19], #8
    subs x10, x10, #1
    b.ne 20b
21: add x13, x13, #8
    subs x23, x23, #1
    b.ne 17b
    cbnz x21, 1b
    N_DONE
99: ret

// pk_n_cross_entropy_f8(logits, targets, rows, n, logprobs, ignore_index) -> d0, x0
    N_ENTER cross_entropy_f8
    N_SAVE
    mov x19, x1
    mov x20, x2
    mov x21, x3
    mov x22, x4
    mov x23, x5
    mov x1, x0
    mov x0, x4
    bl _pk_n_log_softmax_f8
    mov x0, x22
    mov x1, x19
    mov x2, x20
    mov x3, x21
    mov x4, x23
    bl _pk_n_nll_f8
    N_DONE

// pk_n_cross_entropy_back_f8(glogits, logprobs, targets, rows, n, ignore_index, scale in d0)
    N_ENTER cross_entropy_back_f8
    cbz x3, 99f
    cbz x4, 99f
    N_SAVE
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
    str d0, [sp, #-16]!             // (the fast way needs every register)
    N_DCONSTANTS
    ld1r {v31.2d}, [sp]
1:  ldr x25, [x21], #8
    mov x28, x19                    // where the row starts
    cmp x25, x24
    b.eq 6f
    subs x26, x23, #8
    b.lt 10f
    .p2align 4
2:  N4LD 16, x20
    N_DEXP4 9f
    N4DX fmul, 16, 16, v31.2d
    add x20, x20, #64
    N4ST 16, x19
    add x19, x19, #64
    subs x26, x26, #8
    b.ge 2b
    b 10f
9:  mov x27, #8                     // some of these 8 are far below
    b 11f
10: ands x27, x26, #7               // what is left of the row
    b.eq 5f
11: mov x0, x19
    mov x1, x20
    mov x2, x27
    add x20, x20, x27, lsl #3
    bl _pk_m_exp_f8
    N_DCONSTANTS
    ld1r {v31.2d}, [sp]
    mov x10, x27
41: ldr d0, [x19]
    fmul d0, d0, d31
    str d0, [x19], #8
    subs x10, x10, #1
    b.ne 41b
    cmp x27, #8
    b.ne 5f
    subs x26, x26, #8
    b.ge 2b
    b 10b
5:  cmp x25, x23
    b.hs 8f
    ldr d0, [x28, x25, lsl #3]
    fsub d0, d0, d31
    str d0, [x28, x25, lsl #3]
    b 8f
6:  mov x26, x23                    // a row that does not count
61: str xzr, [x19], #8
    subs x26, x26, #1
    b.ne 61b
    add x20, x20, x23, lsl #3
8:  subs x22, x22, #1
    b.ne 1b
    N_DONE
99: ret

// pk_n_log_softmax_back_f8(to, g, y, rows, n)
    N_ENTER log_softmax_back_f8
    cbz x3, 99f
    cbz x4, 99f
    N_SAVE
    sub sp, sp, #80                 // 8 numbers at work and a sum
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
1:  movi v6.2d, #0                  // the sum of g, from -0
    fneg v6.2d, v6.2d
    mov x9, x20
    lsr x10, x23, #1
    cbz x10, 3f
2:  ldr q0, [x9], #16
    fadd v6.2d, v6.2d, v0.2d
    subs x10, x10, #1
    b.ne 2b
3:  mov d7, v6.d[1]
    tbz x23, #0, 4f
    ldr d0, [x9]
    fadd d6, d6, d0
4:  cmp x23, #1
    b.eq 5f
    fadd d6, d6, d7
5:  str d6, [sp, #64]
    N_DCONSTANTS
    dup v31.2d, v6.d[0]
    subs x26, x23, #8
    b.lt 10f
    .p2align 4
6:  N4LD 16, x21
    N_DEXP4 9f
    N4LD 0, x20
    N4DX fmul, 16, 16, v31.2d
    add x20, x20, #64
    add x21, x21, #64
    N4D fsub, 0, 0, 16
    N4ST 0, x19
    add x19, x19, #64
    subs x26, x26, #8
    b.ge 6b
    b 10f
9:  mov x27, #8                     // some of these 8 are far below
    b 11f
10: ands x27, x26, #7               // what is left of the row
    b.eq 13f
11: mov x0, sp
    mov x1, x21
    mov x2, x27
    add x21, x21, x27, lsl #3
    bl _pk_m_exp_f8
    N_DCONSTANTS
    ldr d31, [sp, #64]
    dup v31.2d, v31.d[0]
    mov x9, sp
    mov x10, x27
12: ldr d16, [x9], #8
    ldr d0, [x20], #8
    fmul d16, d16, d31
    fsub d0, d0, d16
    str d0, [x19], #8
    subs x10, x10, #1
    b.ne 12b
    cmp x27, #8
    b.ne 13f
    subs x26, x26, #8
    b.ge 6b
    b 10b
13: subs x22, x22, #1
    b.ne 1b
    N_DONE
99: ret

// pk_n_softmax_back_f8(to, g, y, rows, n)
.macro N_DSB_TERM r
.altmacro
    N_DSB_TERM_ %\r, %9+\r, %13+\r, %24+\r
.noaltmacro
.endm
.macro N_DSB_TERM_ r, g, y, s
    ldr q\r, [x\g], #16
    ldr q4, [x\y], #16
    fmul v\r\().2d, v\r\().2d, v4.2d
    fadd v\s\().2d, v\s\().2d, v\r\().2d
.endm
.macro N_DSB_ROW s, g, y            // the end of a row's sum, in v<s>, and its answers
    ext v5.16b, v\s\().16b, v\s\().16b, #8
    tbz x4, #0, 75f
    ldr d0, [\g]
    ldr d1, [\y]
    fmul d0, d0, d1
    fadd d\s, d\s, d0
75: cmp x4, #1
    b.eq 76f
    fadd d\s, d\s, d5
76: dup v30.2d, v\s\().d[0]
    subs x6, x4, #8
    b.lt 78f
    .p2align 4
77: N4LD 0, x1
    N4LD 4, x2
    fsub v0.2d, v0.2d, v30.2d
    fsub v1.2d, v1.2d, v30.2d
    fsub v2.2d, v2.2d, v30.2d
    fsub v3.2d, v3.2d, v30.2d
    add x1, x1, #64
    add x2, x2, #64
    fmul v0.2d, v0.2d, v4.2d
    fmul v1.2d, v1.2d, v5.2d
    fmul v2.2d, v2.2d, v6.2d
    fmul v3.2d, v3.2d, v7.2d
    N4ST 0, x0
    add x0, x0, #64
    subs x6, x6, #8
    b.ge 77b
78: adds x6, x6, #8
    b.eq 80f
79: ldr d0, [x1], #8
    ldr d4, [x2], #8
    fsub d0, d0, d30
    fmul d0, d0, d4
    str d0, [x0], #8
    subs x6, x6, #1
    b.ne 79b
80:
.endm
    N_ENTER softmax_back_f8
    cbz x3, 99f
    cbz x4, 99f
    N_SAVE
    lsl x8, x4, #3
    lsr x7, x4, #1
1:  subs x3, x3, #4                 // four rows side by side
    b.lt 20f
    mov x9, x1
    add x10, x1, x8
    add x11, x1, x8, lsl #1
    add x12, x10, x8, lsl #1
    mov x13, x2
    add x14, x2, x8
    add x15, x2, x8, lsl #1
    add x16, x14, x8, lsl #1
    movi v24.2d, #0
    fneg v24.2d, v24.2d
    mov v25.16b, v24.16b
    mov v26.16b, v24.16b
    mov v27.16b, v24.16b
    mov x6, x7
    cbz x6, 3f
    .p2align 4
2:
.irp r, 0, 1, 2, 3
    N_DSB_TERM \r
.endr
    subs x6, x6, #1
    b.ne 2b
3:  N_DSB_ROW 24, x9, x13
    N_DSB_ROW 25, x10, x14
    N_DSB_ROW 26, x11, x15
    N_DSB_ROW 27, x12, x16
    b 1b
20: adds x3, x3, #4
    b.eq 23f
21: mov x9, x1                      // and the rest one at a time
    mov x13, x2
    movi v24.2d, #0
    fneg v24.2d, v24.2d
    mov x6, x7
    cbz x6, 25f
22: N_DSB_TERM 0
    subs x6, x6, #1
    b.ne 22b
25: N_DSB_ROW 24, x9, x13
    subs x3, x3, #1
    b.ne 21b
23: N_DONE
99: ret

// pk_n_nll_f8(logprobs, targets, rows, n, ignore_index) -> d0, x0
    N_ENTER nll_f8
    sub sp, sp, #64                 // the levels; level 0 is in d0
    stp xzr, xzr, [sp]
    stp xzr, xzr, [sp, #16]
    stp xzr, xzr, [sp, #32]
    stp xzr, xzr, [sp, #48]
    movi d0, #0
    mov x15, #0                     // rows counted
    mov x8, #0                      // the row
    cbz x2, 7f
1:  ldr x9, [x1, x8, lsl #3]
    cmp x9, x4
    b.eq 5f
    cmp x9, x3
    b.hs 8f
    ldr d1, [x0, x9, lsl #3]
    add x15, x15, #1
    fsub d0, d0, d1
    mov x10, #15
    mov x11, sp
    add x12, sp, #56
2:  tst x8, x10
    b.ne 4f
    ldr d1, [x11, #8]!              // onto the next level
    fadd d1, d1, d0
    str d1, [x11]
    stur xzr, [x11, #-8]
    fmov d0, d1
    lsl x10, x10, #4
    cmp x11, x12
    b.ne 2b
4:  str d0, [x11]                   // (level 0 itself, if it did not move)
    ldr d0, [sp]
5:  add x8, x8, #1
    add x0, x0, x3, lsl #3
    cmp x8, x2
    b.ne 1b
    str d0, [sp]
7:  movi d0, #0
    mov x11, #8
    mov x10, sp
6:  ldr d1, [x10], #8
    fadd d0, d0, d1
    subs x11, x11, #1
    b.ne 6b
    mov x0, x15
    add sp, sp, #64
    ret
8:  movi d0, #0
    mvn x0, x8
    add sp, sp, #64
    ret


// ---- optimizers ------------------------------------------------------------------------------------
//
// The constants are those of the float32 ones, in the same order, each a float64, and the
// flags a 64-bit whole number after them.

// pk_n_adam_f8(p, g, exp_avg, exp_avg_sq, max_exp_avg_sq or 0, n, constants):
//      0 shrink, 8 decay, 16 one1, 24 beta2, 32 one2, 40 root, 48 eps, 56 size, 64 flags
.macro N_DADAM1 p, g, m, v, t, decay, high
    fmul v\p\().2d, v\p\().2d, v24.d[0]
    eor v\g\().16b, v\g\().16b, v28.16b
.if \decay
    fmla v\g\().2d, v\p\().2d, v24.d[1]
.endif
    fsub v\t\().2d, v\g\().2d, v\m\().2d
.if \high                           // lerp_ starts from the end for weights of 1/2 and over
    mov v\m\().16b, v\g\().16b
.endif
    fmla v\m\().2d, v\t\().2d, v25.d[0]
    fmul v\t\().2d, v\g\().2d, v29.d[0]
    fmul v\v\().2d, v\v\().2d, v25.d[1]
.endm
.macro N_DADAM2 p, g, m, v, u, t, ams
.if \ams
    fmax v\u\().2d, v\u\().2d, v\v\().2d
    fsqrt v\g\().2d, v\u\().2d
.else
    fsqrt v\g\().2d, v\v\().2d
.endif
    fmul v\t\().2d, v\m\().2d, v30.d[0]
    fdiv v\g\().2d, v\g\().2d, v26.2d
    fadd v\g\().2d, v\g\().2d, v27.2d
    fdiv v\t\().2d, v\t\().2d, v\g\().2d
    fadd v\p\().2d, v\p\().2d, v\t\().2d
.endm
.macro N_DADAM decay, high, ams
    subs x5, x5, #4
    b.lt 2f
    .p2align 4
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x1], #32
    ldp q4, q5, [x2]
    ldp q6, q7, [x3]
.if \ams
    ldp q18, q19, [x4]
.endif
    N_DADAM1 0, 2, 4, 6, 16, \decay, \high
    N_DADAM1 1, 3, 5, 7, 17, \decay, \high
    fmul v16.2d, v16.2d, v2.2d
    fmul v17.2d, v17.2d, v3.2d
    fadd v6.2d, v6.2d, v16.2d
    fadd v7.2d, v7.2d, v17.2d
    N_DADAM2 0, 2, 4, 6, 18, 16, \ams
    N_DADAM2 1, 3, 5, 7, 19, 17, \ams
    stp q4, q5, [x2], #32
    stp q6, q7, [x3], #32
.if \ams
    stp q18, q19, [x4], #32
.endif
    stp q0, q1, [x0], #32
    subs x5, x5, #4
    b.ge 1b
2:  adds x5, x5, #4
    b.eq 99f
3:  ldr d0, [x0]                    // the last ones: the squares are added fused
    ldr d2, [x1], #8
    ldr d4, [x2]
    ldr d6, [x3]
.if \ams
    ldr d18, [x4]
.endif
    N_DADAM1 0, 2, 4, 6, 16, \decay, \high
    fmla v6.2d, v16.2d, v2.2d
    N_DADAM2 0, 2, 4, 6, 18, 16, \ams
    str d4, [x2], #8
    str d6, [x3], #8
.if \ams
    str d18, [x4], #8
.endif
    str d0, [x0], #8
    subs x5, x5, #1
    b.ne 3b
99: ret
.endm

    N_ENTER adam_f8
    ldp q24, q25, [x6]
    ldr d29, [x6, #32]
    add x9, x6, #40
    ld1r {v26.2d}, [x9], #8
    ld1r {v27.2d}, [x9], #8
    ldr d30, [x9], #8
    ldr x9, [x9]
    lsl x9, x9, #63                 // maximize: the gradient's sign turns
    dup v28.2d, x9
    mov d0, v24.d[1]
    fcmp d0, #0.0
    cset w10, ne                    // 1: weight decay goes into the gradient
    fabs d1, d25
    fmov d2, #0.5
    fcmp d1, d2
    b.lt 50f
    fmov d1, #1.0
    fsub d0, d25, d1                // 2: lerp_ from the end, with the weight less 1
    mov v25.d[0], v0.d[0]
    orr w10, w10, #2
50: cbz x4, 51f
    orr w10, w10, #4                // 4: amsgrad
51: tbnz w10, #2, 61f
    tbnz w10, #1, 60f
    tbnz w10, #0, 52f
    N_DADAM 0, 0, 0
52: N_DADAM 1, 0, 0
60: tbnz w10, #0, 62f
    N_DADAM 0, 1, 0
62: N_DADAM 1, 1, 0
61: tbnz w10, #1, 64f
    tbnz w10, #0, 63f
    N_DADAM 0, 0, 1
63: N_DADAM 1, 0, 1
64: tbnz w10, #0, 65f
    N_DADAM 0, 1, 1
65: N_DADAM 1, 1, 1

// pk_n_sgd_f8(p, g, momentum_buffer or 0, n, constants):
//      0 decay, 8 momentum, 16 rest, 24 size, 32 flags
.macro N_DSGD1 p, g, b, t, decay, buffer, nesterov
    eor v\g\().16b, v\g\().16b, v28.16b
.if \decay
    fmla v\g\().2d, v\p\().2d, v24.d[0]
.endif
.if \buffer == 1
    fmul v\b\().2d, v\b\().2d, v24.d[1]
    fmla v\b\().2d, v\g\().2d, v25.d[0]
.endif
.if \buffer == 2
    mov v\b\().16b, v\g\().16b
.endif
.if \nesterov
    fmla v\g\().2d, v\b\().2d, v24.d[1]
.endif
.if \buffer && !\nesterov
    fmla v\p\().2d, v\b\().2d, v25.d[1]
.else
    fmla v\p\().2d, v\g\().2d, v25.d[1]
.endif
.endm
.macro N_DSGD decay, buffer, nesterov
    subs x3, x3, #8
    b.lt 2f
    .p2align 4
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x1], #32
    ldp q6, q7, [x1], #32
.if \buffer == 1
    ldp q16, q17, [x2]
    ldp q18, q19, [x2, #32]
.endif
    N_DSGD1 0, 4, 16, 20, \decay, \buffer, \nesterov
    N_DSGD1 1, 5, 17, 21, \decay, \buffer, \nesterov
    N_DSGD1 2, 6, 18, 22, \decay, \buffer, \nesterov
    N_DSGD1 3, 7, 19, 23, \decay, \buffer, \nesterov
.if \buffer
    stp q16, q17, [x2], #32
    stp q18, q19, [x2], #32
.endif
    stp q0, q1, [x0], #32
    stp q2, q3, [x0], #32
    subs x3, x3, #8
    b.ge 1b
2:  adds x3, x3, #8
    b.eq 99f
3:  ldr d0, [x0]
    ldr d4, [x1], #8
.if \buffer == 1
    ldr d16, [x2]
.endif
    N_DSGD1 0, 4, 16, 20, \decay, \buffer, \nesterov
.if \buffer
    str d16, [x2], #8
.endif
    str d0, [x0], #8
    subs x3, x3, #1
    b.ne 3b
99: ret
.endm

    N_ENTER sgd_f8
    ldp q24, q25, [x4]
    ldr x9, [x4, #32]
    lsl x10, x9, #63
    dup v28.2d, x10
    fcmp d24, #0.0
    cset w10, ne                    // weight decay
    cbz x2, 60f
    tbnz w9, #2, 70f
    tbnz w9, #1, 52f
    cbnz w10, 51f
    N_DSGD 0, 1, 0
51: N_DSGD 1, 1, 0
52: cbnz w10, 53f
    N_DSGD 0, 1, 1
53: N_DSGD 1, 1, 1
60: cbnz w10, 61f
    N_DSGD 0, 0, 0
61: N_DSGD 1, 0, 0
70: tbnz w9, #1, 72f
    cbnz w10, 71f
    N_DSGD 0, 2, 0
71: N_DSGD 1, 2, 0
72: cbnz w10, 73f
    N_DSGD 0, 2, 1
73: N_DSGD 1, 2, 1

// ---- functions of a few operations ---------------------------------------------------------------------

// pk_n_relu_f8(to, x, n)
    N_ENTER relu_f8
    movi v31.2d, #0
    subs x2, x2, #16
    b.lt 2f
    .p2align 4
1:  ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x1, #64]
    ldp q6, q7, [x1, #96]
    add x1, x1, #128
.irp r, 0, 1, 2, 3, 4, 5, 6, 7
    fmax v\r\().2d, v\r\().2d, v31.2d
.endr
    subs x2, x2, #16
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    add x0, x0, #128
    b.ge 1b
2:  and x3, x2, #15
    subs x3, x3, #4
    b.lt 4f
3:  ldp q0, q1, [x1], #32
    fmax v0.2d, v0.2d, v31.2d
    fmax v1.2d, v1.2d, v31.2d
    stp q0, q1, [x0], #32
    subs x3, x3, #4
    b.ge 3b
4:  ands x3, x3, #3
    b.eq 6f
5:  ldr d0, [x1], #8
    fcmp d0, #0.0
    fcsel d0, d31, d0, mi           // (not a number stays so)
    str d0, [x0], #8
    subs x3, x3, #1
    b.ne 5b
6:  ret

// the whole function pk_n_<name>(to, g, y, n) out of two macros: N_DVEC_<name> takes g in
// v<g> and y in v<y> and leaves the answer in v<g>; N_DLAST_<name> has them in d0 and d4
.macro N_DPAIRS name
    N_ENTER \name
    movi v31.2d, #0
    fmov v30.2d, #1.0
    subs x3, x3, #8
    b.lt 2f
    .p2align 4
1:  N4LD 0, x1
    N4LD 4, x2
    add x1, x1, #64
    add x2, x2, #64
    N_DVEC_\name 0, 4, 16
    N_DVEC_\name 1, 5, 17
    N_DVEC_\name 2, 6, 18
    N_DVEC_\name 3, 7, 19
    subs x3, x3, #8
    N4ST 0, x0
    add x0, x0, #64
    b.ge 1b
2:  tbz x3, #2, 3f
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x2], #32
    N_DVEC_\name 0, 4, 16
    N_DVEC_\name 1, 5, 17
    stp q0, q1, [x0], #32
3:  ands x3, x3, #3
    b.eq 5f
4:  ldr d0, [x1], #8
    ldr d4, [x2], #8
    N_DLAST_\name
    str d0, [x0], #8
    subs x3, x3, #1
    b.ne 4b
5:  ret
.endm

.macro N_DVEC_relu_back_f8 g, y, t      // g where y is above 0 (or not a number)
    fcmle v\t\().2d, v\y\().2d, #0.0
    bic v\g\().16b, v\g\().16b, v\t\().16b
.endm
.macro N_DLAST_relu_back_f8
    fcmp d4, #0.0
    fcsel d0, d31, d0, ls
.endm
.macro N_DVEC_sigmoid_back_f8 g, y, t   // g * (1 - y) * y
    fsub v\t\().2d, v30.2d, v\y\().2d
    fmul v\g\().2d, v\g\().2d, v\t\().2d
    fmul v\g\().2d, v\g\().2d, v\y\().2d
.endm
.macro N_DLAST_sigmoid_back_f8
    fsub d1, d30, d4
    fmul d0, d0, d1
    fmul d0, d0, d4
.endm
.macro N_DVEC_tanh_back_f8 g, y, t      // g * (1 - y * y), the last n % 4 fused
    fmul v\t\().2d, v\y\().2d, v\y\().2d
    fsub v\t\().2d, v30.2d, v\t\().2d
    fmul v\g\().2d, v\g\().2d, v\t\().2d
.endm
.macro N_DLAST_tanh_back_f8
    fmsub d1, d4, d4, d30
    fmul d0, d0, d1
.endm

    N_DPAIRS relu_back_f8               // y: what relu gave, or what it was given
    N_DPAIRS sigmoid_back_f8
    N_DPAIRS tanh_back_f8


// ---- gelu and silu ---------------------------------------------------------------------------------------
//
// 248 numbers at a time: what e^x and erf are asked goes to the stack, then the answers are
// put together. The last n % 4 numbers go through the C library, as in PyTorch.
//
// N_DEACH name, two: the whole function pk_n_<name>(to, x, n), or with two (to, g, x, n), from
// N_DASK_<name>: x in v0, v1; stores what to ask at [x9] (for erf) and [x11] (for e^x);
// N_DPUT_<name>: x in v0, v1, g in v2, v3, the answers at the same places; the result in v0, v1;
// N_DEND_<name>: x in d8, g in d9, the result in d0.

    .section __TEXT,__const
    .p2align 4
l_n_kd:
    .quad 0x3fe6a09e667f3bcd, 0x3fd9884533d43651    // sqrt 1/2, 1/sqrt(2 pi)
    .section __TEXT,__text,regular,pure_instructions

.macro N_DEACH name, two, erf, exp
    N_ENTER \name
.if \two
    cbz x3, 99f
.else
    cbz x2, 99f
.endif
    N_SAVE
    sub sp, sp, #4064               // two buffers
    mov x19, x0
.if \two
    mov x21, x1
    mov x20, x2
    mov x22, x3
.else
    mov x20, x1
    mov x22, x2
.endif
    and x24, x22, #3
    and x22, x22, #-4
    cbz x22, 5f
1:  mov x23, #248
    cmp x22, x23
    csel x23, x22, x23, lt
    sub x22, x22, x23
    N_TABLE x10, l_n_kd
    ldr q30, [x10]
    fmov v31.2d, #1.0
    fmov v29.2d, #0.5
    mov x9, sp
    add x11, sp, #2032
    mov x12, x20
    mov x13, x23
    .p2align 4
2:  ldp q0, q1, [x12], #32
    N_DASK_\name
    add x9, x9, #32
    add x11, x11, #32
    subs x13, x13, #4
    b.ne 2b
.if \erf
    mov x0, sp
    mov x1, sp
    mov x2, x23
    bl _pk_m_erf_f8
.endif
.if \exp
    add x0, sp, #2032
    mov x1, x0
    mov x2, x23
    bl _pk_m_exp_f8
.endif
    N_TABLE x10, l_n_kd
    ldr q30, [x10]
    fmov v31.2d, #1.0
    fmov v29.2d, #0.5
    mov x9, sp
    add x11, sp, #2032
    .p2align 4
3:  ldp q0, q1, [x20], #32
.if \two
    ldp q2, q3, [x21], #32
.endif
    N_DPUT_\name
    stp q0, q1, [x19], #32
    add x9, x9, #32
    add x11, x11, #32
    subs x23, x23, #4
    b.ne 3b
    cbnz x22, 1b
5:  cbz x24, 7f
    N_TABLE x10, l_n_kd
    ldp d12, d13, [x10]
    fmov d14, #1.0
    fmov d15, #0.5
6:  ldr d8, [x20], #8
.if \two
    ldr d9, [x21], #8
.endif
    N_DEND_\name
    str d0, [x19], #8
    subs x24, x24, #1
    b.ne 6b
7:  N_DONE
99: ret
.endm

.macro N_DASK_gelu_f8
    fmul v0.2d, v0.2d, v30.d[0]
    fmul v1.2d, v1.2d, v30.d[0]
    stp q0, q1, [x9]
.endm
.macro N_DPUT_gelu_f8
    ldp q4, q5, [x9]
    fmul v0.2d, v0.2d, v29.2d
    fmul v1.2d, v1.2d, v29.2d
    fadd v4.2d, v4.2d, v31.2d
    fadd v5.2d, v5.2d, v31.2d
    fmul v0.2d, v0.2d, v4.2d
    fmul v1.2d, v1.2d, v5.2d
.endm
.macro N_DEND_gelu_f8
    fmul d0, d8, d12
    bl _erf
    fadd d0, d0, d14
    fmul d1, d8, d15
    fmul d0, d1, d0
.endm

.macro N_DASK_gelu_back_f8
    fmul v2.2d, v0.2d, v30.d[0]
    fmul v3.2d, v1.2d, v30.d[0]
    fmul v0.2d, v0.2d, v0.2d
    fmul v1.2d, v1.2d, v1.2d
    stp q2, q3, [x9]
    fmul v0.2d, v0.2d, v29.2d
    fmul v1.2d, v1.2d, v29.2d
    fneg v0.2d, v0.2d
    fneg v1.2d, v1.2d
    stp q0, q1, [x11]
.endm
.macro N_DPUT_gelu_back_f8
    ldp q4, q5, [x9]
    ldp q6, q7, [x11]
    fadd v4.2d, v4.2d, v31.2d
    fadd v5.2d, v5.2d, v31.2d
    fmul v6.2d, v6.2d, v30.d[1]
    fmul v7.2d, v7.2d, v30.d[1]
    fmul v4.2d, v4.2d, v29.2d
    fmul v5.2d, v5.2d, v29.2d
    fmul v6.2d, v6.2d, v0.2d
    fmul v7.2d, v7.2d, v1.2d
    fadd v4.2d, v4.2d, v6.2d
    fadd v5.2d, v5.2d, v7.2d
    fmul v0.2d, v2.2d, v4.2d
    fmul v1.2d, v3.2d, v5.2d
.endm
.macro N_DEND_gelu_back_f8
    fmul d0, d8, d12
    bl _erf
    fadd d0, d0, d14
    fmul d10, d0, d15
    fmul d0, d8, d8
    fnmul d0, d0, d15
    bl _exp
    fmul d0, d0, d13
    fmadd d0, d8, d0, d10
    fmul d0, d9, d0
.endm

.macro N_DASK_silu_f8
    fneg v0.2d, v0.2d
    fneg v1.2d, v1.2d
    stp q0, q1, [x11]
.endm
.macro N_DPUT_silu_f8
    ldp q6, q7, [x11]
    fadd v6.2d, v6.2d, v31.2d
    fadd v7.2d, v7.2d, v31.2d
    fdiv v0.2d, v0.2d, v6.2d
    fdiv v1.2d, v1.2d, v7.2d
.endm
.macro N_DEND_silu_f8
    fneg d0, d8
    bl _exp
    fadd d0, d0, d14
    fdiv d0, d8, d0
.endm

.macro N_DASK_silu_back_f8
    N_DASK_silu_f8
.endm
.macro N_DPUT_silu_back_f8
    ldp q6, q7, [x11]
    fadd v6.2d, v6.2d, v31.2d
    fadd v7.2d, v7.2d, v31.2d
    fdiv v6.2d, v31.2d, v6.2d
    fdiv v7.2d, v31.2d, v7.2d
    fsub v4.2d, v31.2d, v6.2d
    fsub v5.2d, v31.2d, v7.2d
    fmul v2.2d, v2.2d, v6.2d
    fmul v3.2d, v3.2d, v7.2d
    fmul v0.2d, v0.2d, v4.2d
    fmul v1.2d, v1.2d, v5.2d
    fadd v0.2d, v0.2d, v31.2d
    fadd v1.2d, v1.2d, v31.2d
    fmul v0.2d, v2.2d, v0.2d
    fmul v1.2d, v3.2d, v1.2d
.endm
.macro N_DEND_silu_back_f8
    fneg d0, d8
    bl _exp
    fadd d0, d0, d14
    fdiv d0, d14, d0
    fsub d1, d14, d0
    fmul d0, d9, d0
    fmadd d1, d8, d1, d14
    fmul d0, d0, d1
.endm

    N_DEACH gelu_f8, 0, 1, 0
    N_DEACH gelu_back_f8, 1, 1, 1
    N_DEACH silu_f8, 0, 0, 1
    N_DEACH silu_back_f8, 1, 0, 1
