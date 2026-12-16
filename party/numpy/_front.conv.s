// The inner loops of convolutional and recurrent networks, for party.torch, by hand, for ARM64
// with NEON, all float32: convolutions, pooling, batch norm, LSTM, GRU and plain RNN, each with
// its way back. The numbers come out as PyTorch's do wherever PyTorch has an order of its own
// that can be followed; where it has not, the comment says so.
//
// Every public function, pk_c_<name>(x0 -> its arguments), takes one pointer: to a row of 64-bit
// fields, listed above it. Pointers that say "or 0" may be 0. Arrays are in order, without gaps,
// and need no alignment. Counts may be 0 where that makes sense (no images, no steps). All fields
// are read on the way there too, so the row is always of full length. The functions share the
// work among the threads of _front.s themselves when there is enough of it: as many as
// _pk_pool says there are, so whoever calls starts them first. Only one thread may call at a time.
//
// What Accelerate's matrix product gives, to the last bit (found by trying 7,600 shapes): when
// both sides of the answer are 2 or more and rows * columns * depth is 26,000 or more, every
// number is C + a0 * b0 + a1 * b1 + ..., one fused step after the other in that order, however the
// work is cut. So such a product may be cut anywhere, along the depth too as long as the pieces
// follow one another, and gives the same bits. Smaller ones go other ways that depend on the
// exact shape: those are left whole, as PyTorch calls them.

    .section __TEXT,__text,regular,pure_instructions

// ---- what every function starts and ends with ---------------------------------------------

.macro C_ENTER name
    .globl _pk_c_\name
    .p2align 4
_pk_c_\name:
.endm

.macro C_SAVE                       // keep the registers a caller expects back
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

.macro C_DONE                       // give them back, and return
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

// ---- room to work in, and the threads ---------------------------------------------------------
//
// Memory fresh from the system costs more than most of these loops, so two blocks are kept from
// one call to the next. A block is taken out of its place while it is used; whoever comes
// meanwhile finds the place empty and gets a block of its own.

    .section __DATA,__data
    .p2align 3
l_c_kept:
    .quad 0, 0
    .section __TEXT,__text,regular,pure_instructions

// l_c_take(how many bytes, which place: 0 or 1) -> memory that starts on a page, its size in front
    .p2align 4
l_c_take:
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    str x19, [sp, #16]
    add x19, x0, #256
    adrp x9, l_c_kept@PAGE
    add x9, x9, l_c_kept@PAGEOFF
    add x9, x9, x1, lsl #3
    swpal xzr, x0, [x9]
    cbz x0, 2f
    ldr x10, [x0]
    cmp x10, x19
    b.hs 3f
    bl _free
2:  mov x0, x19
    bl _valloc
    str x19, [x0]
3:  add x0, x0, #128
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

// l_c_give(what l_c_take gave, its place)
    .p2align 4
l_c_give:
    sub x0, x0, #128
    ldr x10, [x0]
    lsr x10, x10, #26               // 64 MB and more go back to the system
    cbnz x10, 1f
    adrp x9, l_c_kept@PAGE
    add x9, x9, l_c_kept@PAGEOFF
    add x9, x9, x1, lsl #3
    swpal x0, x11, [x9]
    cbz x11, 2f
    mov x0, x11
1:  b _free
2:  ret

// l_c_team(x0 what does one item: f(job, item, its room), x1 job, x2 how many items, x3 how many
// bytes of room each thread needs, x4 how many threads at most): every item once, by whichever
// thread is free, a few at a time when there are many
.set C_T_FN, 0
.set C_T_JOB, 8
.set C_T_ITEMS, 16
.set C_T_NEXT, 24
.set C_T_ROOM, 32
.set C_T_EACH, 40
.set C_T_FEW, 48
    .p2align 4
l_c_team:
    cbz x2, 9f
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    str x19, [sp, #16]
    stp x0, x1, [sp, #32]
    stp x2, xzr, [sp, #48]
    cmp x4, x2
    csel x19, x4, x2, lo
    lsl x9, x19, #3                 // eight helpings to a thread
    udiv x9, x2, x9
    cmp x9, #1
    csinc x9, x9, xzr, hi
    str x9, [sp, #80]
    add x3, x3, #255
    and x3, x3, #-128
    str x3, [sp, #72]
    mul x0, x3, x19
    mov x1, #0
    bl l_c_take
    str x0, [sp, #64]
    adr x0, l_c_lane
    add x1, sp, #32
    mov x2, x19
    mov x3, #1
    bl _pk_share
    ldr x0, [sp, #64]
    mov x1, #0
    bl l_c_give
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #96
9:  ret

// l_c_lane(team, first, count): the work of one thread (or of several, one after the other)
    .p2align 4
l_c_lane:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
1:  ldp x9, x10, [x19, #C_T_ROOM]
    madd x22, x20, x10, x9
2:  add x9, x19, #C_T_NEXT
    ldr x10, [x19, #C_T_FEW]
    ldadd x10, x23, [x9]
    ldr x11, [x19, #C_T_ITEMS]
    cmp x23, x11
    b.hs 4f
    add x24, x23, x10
    cmp x24, x11
    csel x24, x24, x11, lo
3:  ldp x9, x0, [x19, #C_T_FN]
    mov x1, x23
    mov x2, x22
    blr x9
    add x23, x23, #1
    cmp x23, x24
    b.lo 3b
    b 2b
4:  add x20, x20, #1
    subs x21, x21, #1
    b.gt 1b
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// how many threads a job of \much (multiplications, or numbers) is worth: one under \least, else all
// that _front.s has going. Uses x10
.macro C_THREADS to, much, least
    adrp \to, _pk_pool@PAGE
    add \to, \to, _pk_pool@PAGEOFF
    ldr \to, [\to, #88]
    add \to, \to, #1
    mov x10, #\least
    cmp \much, x10
    csinc \to, \to, xzr, hs
.endm

// ---- short runs of numbers ---------------------------------------------------------------------

// the number in v31 (four times), n times from `to` on, which moves past them; n ends as 0
.macro C_ZEROS to, n
    subs \n, \n, #8
    b.lo 72f
71: stp q31, q31, [\to], #32
    subs \n, \n, #8
    b.hs 71b
72: adds \n, \n, #8
    b.eq 74f
73: str s31, [\to], #4
    subs \n, \n, #1
    b.ne 73b
74:
.endm

// n numbers copied; both pointers move past them. Uses v0-v3; n ends as rubbish
.macro C_COPY to, from, n
    subs \n, \n, #16
    b.lo 72f
71: ldp q0, q1, [\from], #32
    ldp q2, q3, [\from], #32
    subs \n, \n, #16
    stp q0, q1, [\to], #32
    stp q2, q3, [\to], #32
    b.hs 71b
72: tbz \n, #3, 73f
    ldp q0, q1, [\from], #32
    stp q0, q1, [\to], #32
73: tbz \n, #2, 74f
    ldr q0, [\from], #16
    str q0, [\to], #16
74: tbz \n, #1, 75f
    ldr d0, [\from], #8
    str d0, [\to], #8
75: tbz \n, #0, 76f
    ldr s0, [\from], #4
    str s0, [\to], #4
76:
.endm

// n numbers of `from` added to those at `to`; both move past them. Uses v0-v7
.macro C_ADD to, from, n
    subs \n, \n, #16
    b.lo 72f
71: ldp q0, q1, [\from], #32
    ldp q2, q3, [\from], #32
    ldp q4, q5, [\to]
    ldp q6, q7, [\to, #32]
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s
    subs \n, \n, #16
    stp q0, q1, [\to], #32
    stp q2, q3, [\to], #32
    b.hs 71b
72: tbz \n, #3, 73f
    ldp q0, q1, [\from], #32
    ldp q4, q5, [\to]
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    stp q0, q1, [\to], #32
73: tbz \n, #2, 74f
    ldr q0, [\from], #16
    ldr q4, [\to]
    fadd v0.4s, v0.4s, v4.4s
    str q0, [\to], #16
74: tbz \n, #1, 75f
    ldr d0, [\from], #8
    ldr d4, [\to]
    fadd v0.2s, v0.2s, v4.2s
    str d0, [\to], #8
75: tbz \n, #0, 76f
    ldr s0, [\from], #4
    ldr s4, [\to]
    fadd s0, s0, s4
    str s0, [\to], #4
76:
.endm

// n numbers of `from`, times v30 (four times the same), added to those at `to`, rounded after
// each step. Uses v0-v7
.macro C_ADDTIMES to, from, n
    subs \n, \n, #16
    b.lo 72f
71: ldp q0, q1, [\from], #32
    ldp q2, q3, [\from], #32
    ldp q4, q5, [\to]
    ldp q6, q7, [\to, #32]
    fmul v0.4s, v0.4s, v30.4s
    fmul v1.4s, v1.4s, v30.4s
    fmul v2.4s, v2.4s, v30.4s
    fmul v3.4s, v3.4s, v30.4s
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s
    subs \n, \n, #16
    stp q0, q1, [\to], #32
    stp q2, q3, [\to], #32
    b.hs 71b
72: tbz \n, #3, 73f
    ldp q0, q1, [\from], #32
    ldp q4, q5, [\to]
    fmul v0.4s, v0.4s, v30.4s
    fmul v1.4s, v1.4s, v30.4s
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    stp q0, q1, [\to], #32
73: tbz \n, #2, 74f
    ldr q0, [\from], #16
    ldr q4, [\to]
    fmul v0.4s, v0.4s, v30.4s
    fadd v0.4s, v0.4s, v4.4s
    str q0, [\to], #16
74: ands \n, \n, #3
    b.eq 76f
75: ldr s0, [\from], #4
    ldr s4, [\to]
    fmul s0, s0, s30
    fadd s0, s0, s4
    str s0, [\to], #4
    subs \n, \n, #1
    b.ne 75b
76:
.endm

// ---- convolutions -------------------------------------------------------------------------------
//
// PyTorch's plain convolution on this machine copies what every window covers into a table (a
// row for each input channel and place in the kernel, a column for each window), and each image
// of each group is one matrix product: weights @ table, added onto the bias. Its gradients are
// the same three matrices multiplied the other ways round, whatever made the answer. Here the
// table is made a few rows of windows at a time, so it stays in the cache, and the images go to
// several threads. The order in which each number is added up does not change.
//
// For 16 images and more PyTorch makes the answer with NNPACK instead, which goes through
// transformed blocks of 8 x 8 and comes out a little different and less exact: there this gives
// what the plain way does. And a 3 x 3 kernel of stride 1 with one input channel to a group has
// a transformation of its own (below), which is followed to the last bit.

// The arguments, for the way there and the way back alike:
.set C_X, 0             // x: N, C, H, W
.set C_W, 8             // the weights: M, C / G, KH, KW
.set C_B, 16            // the bias: M, or 0
.set C_Y, 24            // the answer: N, M, OH, OW. On the way back, its gradient
.set C_N, 32
.set C_C, 40
.set C_H, 48
.set C_WD, 56
.set C_M, 64
.set C_OH, 72
.set C_OW, 80
.set C_KH, 88
.set C_KW, 96
.set C_SH, 104          // strides
.set C_SW, 112
.set C_PH, 120          // how much is padded above and to the left (OH and OW say how much after)
.set C_PW, 128
.set C_DH, 136          // dilation
.set C_DW, 144
.set C_G, 152           // groups
.set C_GX, 160          // only on the way back: where the gradients go, or 0: of x,
.set C_GW, 168          // of the weights,
.set C_GB, 176          // and of the bias
.set C_ARGS, 184
// and what is worked out from them
.set C_CG, 192          // channels to a group, in and out
.set C_MG, 200
.set C_K, 208           // rows of the table: C / G * KH * KW
.set C_KK, 216          // KH * KW
.set C_OHW, 224
.set C_HW, 232
.set C_CR, 240          // the windows go in pieces: so many along the rows,
.set C_CC, 248          // and along the columns (1, unless a piece is part of one row)
.set C_PLAIN, 256       // 1: the table would be x itself (1 x 1 kernels)
.set C_PC, 264          // the way back: parts of a group's input channels,
.set C_PM, 272          // and of its output channels
.set C_MUCH, 280        // multiplications in all
.set C_PLANE, 288        // where in the room the padded image is
.set C_CHAIN, 296        // 1: the products are big enough to be cut and turned
.set C_WT, 304          // the weights turned, for the way there
.set C_LDT, 312         // the way back to the weights: from one window to the next in a turned table, in
.set C_TT, 320          // bytes; that table, for the images in hand,
.set C_GT, 328          // and their gradient, turned
.set C_FROM, 336        // the first of those images,
.set C_MANY, 344        // and how many they are
.set C_GATHER, 352      // the way back to the bias: 1: a channel is copied together first
.set C_JOB, 368
.set C_TABLE, 18         // numbers in a piece of the table, as a power of 2

// the job at x19 from the arguments at x0. Gives 0 in x0 if there is nothing to do
    .p2align 4
l_c_conv_job:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldr q18, [x0, #160]
    ldr x9, [x0, #176]
    stp q0, q1, [x19]
    stp q2, q3, [x19, #32]
    stp q4, q5, [x19, #64]
    stp q6, q7, [x19, #96]
    stp q16, q17, [x19, #128]
    str q18, [x19, #160]
    str x9, [x19, #176]
    ldp x1, x2, [x19, #C_N]
    ldp x3, x4, [x19, #C_H]
    ldp x5, x6, [x19, #C_M]
    ldp x7, x8, [x19, #C_OW]
    ldr x9, [x19, #C_KW]
    ldr x10, [x19, #C_G]
    mul x15, x6, x7                 // windows
    mul x11, x1, x5
    mul x0, x11, x15                // numbers in the answer
    cbz x0, 9f
    udiv x11, x2, x10
    udiv x12, x5, x10
    mul x13, x8, x9
    mul x14, x11, x13
    mul x16, x3, x4
    stp x11, x12, [x19, #C_CG]
    stp x14, x13, [x19, #C_K]
    stp x15, x16, [x19, #C_OHW]
    mul x0, x0, x14
    str x0, [x19, #C_MUCH]
    cbz x0, 9f
    // 1 x 1, step 1, no padding: x is its own table
    ldp x1, x2, [x19, #C_SH]
    ldp x3, x4, [x19, #C_PH]
    cmp x13, #1
    ccmp x1, #1, #0, eq
    ccmp x2, #1, #0, eq
    ccmp x3, #0, #0, eq
    ccmp x4, #0, #0, eq
    ccmp x15, x16, #0, eq
    cset x9, eq
    str x9, [x19, #C_PLAIN]
    mul x1, x14, x12
    mul x1, x1, x15
    mov x2, #26000
    cmp x1, x2
    ccmp x12, #1, #4, hs
    ccmp x14, #1, #4, ne
    ccmp x15, #1, #4, ne
    cset x9, ne
    str x9, [x19, #C_CHAIN]
    // the pieces: each half a megabyte of table or so, and none so small that its product would
    // go another way
    mul x1, x14, x15
    lsr x2, x1, #C_TABLE
    add x2, x2, #1
    mul x3, x1, x12
    lsr x3, x3, #17                 // (104,000 is enough: pieces may come out uneven)
    cmp x2, x3
    csel x2, x2, x3, lo
    cmp x12, #1
    csinc x2, x2, xzr, ne           // one output channel: whole, too
    cmp x2, #1
    csinc x2, x2, xzr, hi
    mov x3, #1
    cmp x2, x6
    b.ls 1f
    add x3, x2, x6
    sub x3, x3, #1
    udiv x3, x3, x6
    mov x2, x6
1:  stp x2, x3, [x19, #C_CR]
    mov x0, #1
9:  ret

// piece x0 of the windows of the job at x19: from row x3 on x4 rows, from column x5 on x6 columns
    .p2align 4
l_c_piece:
    ldp x9, x10, [x19, #C_CR]
    ldp x11, x12, [x19, #C_OH]
    udiv x13, x0, x10
    msub x14, x13, x10, x0
    mul x3, x13, x11
    add x4, x3, x11
    udiv x3, x3, x9
    udiv x4, x4, x9
    sub x4, x4, x3
    mul x5, x14, x12
    add x6, x5, x12
    udiv x5, x5, x10
    udiv x6, x6, x10
    sub x6, x6, x5
    ret

// l_c_spans(x0 to, x1 places in the kernel, x2 the first window, x3 windows, x4 stride, x5 padding,
// x6 dilation, x7 size): for each place in the kernel, along one dimension: how many of the
// windows have it before the edge, how many inside, how many behind the other edge, and where
// the first one inside is. Four fields each. Uses x9-x13
    .p2align 4
l_c_spans:
    msub x9, x2, x4, x5             // how far before the edge the first window has it
1:  add x10, x9, x4
    sub x10, x10, #1
    sdiv x10, x10, x4
    cmp x9, #0
    csel x10, xzr, x10, le
    cmp x10, x3
    csel x10, x10, x3, lo           // so many before
    adds x11, x9, x7
    add x12, x11, x4
    sub x12, x12, #1
    sdiv x12, x12, x4
    cmp x11, #0
    csel x12, xzr, x12, le
    cmp x12, x3
    csel x12, x12, x3, lo
    cmp x12, x10
    csel x12, x12, x10, hi          // up to here inside
    msub x13, x10, x4, x9
    neg x13, x13
    sub x11, x12, x10
    sub x12, x3, x12
    stp x10, x11, [x0], #16
    stp x12, x13, [x0], #16
    sub x9, x9, x6
    subs x1, x1, #1
    b.ne 1b
    ret

// Both tables of spans for a piece (x3 to x6 as l_c_piece gives them), at x7: rows, then columns
    .p2align 4
l_c_both_spans:
    stp x29, x30, [sp, #-32]!
    stp x5, x6, [sp, #16]
    mov x0, x7
    mov x2, x3
    mov x3, x4
    ldr x1, [x19, #C_KH]
    ldr x4, [x19, #C_SH]
    ldr x5, [x19, #C_PH]
    ldr x6, [x19, #C_DH]
    ldr x7, [x19, #C_H]
    bl l_c_spans
    ldp x2, x3, [sp, #16]
    ldr x1, [x19, #C_KW]
    ldr x4, [x19, #C_SW]
    ldr x5, [x19, #C_PW]
    ldr x6, [x19, #C_DW]
    ldr x7, [x19, #C_WD]
    bl l_c_spans
    ldp x29, x30, [sp], #32
    ret

// From the table (or the gradient itself) back to the image: a walk over channels, places in the
// kernel (down, then across) and rows of windows. In: x0 the table, x1 the first channel's image,
// x2 how many channels, x3 the spans, x6 the windows in a row of the piece. Uses x4-x17, v0-v7
.macro C_WALK name, place, STEP1, STEPS
    .p2align 4
l_c_\name:
    ldr x4, [x19, #C_KH]
    add x4, x3, x4, lsl #5          // the columns' spans
    ldr x15, [x19, #C_WD]
    ldr x7, [x19, #C_SH]
    mul x7, x7, x15
    lsl x7, x7, #2                  // from one row of windows to the next
    ldr x17, [x19, #C_SW]
1:  mov x5, x3                      // a channel
    ldr x8, [x19, #C_KH]
2:  mov x9, x4                      // a row of the kernel
    ldr x10, [x19, #C_KW]
3:  \place                          // a place in it
    ldp x11, x12, [x5]
    ldr x13, [x5, #24]
    ldr x14, [x9, #24]
    madd x13, x13, x15, x14
    add x13, x1, x13, lsl #2        // the first window's number
    mul x11, x11, x6
    add x0, x0, x11, lsl #2
    cbz x12, 6f
    cmp x17, #1
    b.ne 5f
    \STEP1
    b 6f
5:  \STEPS
6:  ldr x11, [x5, #16]
    mul x11, x11, x6
    add x0, x0, x11, lsl #2
    add x9, x9, #32
    subs x10, x10, #1
    b.ne 3b
    add x5, x5, #32
    subs x8, x8, #1
    b.ne 2b
    ldr x11, [x19, #C_HW]
    add x1, x1, x11, lsl #2
    subs x2, x2, #1
    b.ne 1b
    ret
.endm
// the way back: the table's numbers added to the image they came from
.macro C_IN1
4:  mov x16, x13
    ldp x11, x14, [x9]
    add x0, x0, x11, lsl #2
    C_ADD x16, x0, x14
    ldr x11, [x9, #16]
    add x0, x0, x11, lsl #2
    add x13, x13, x7
    subs x12, x12, #1
    b.ne 4b
.endm
.macro C_INS
5:  mov x16, x13
    ldp x11, x14, [x9]
    add x0, x0, x11, lsl #2
    cbz x14, 52f
51: ldr s0, [x0], #4
    ldr s1, [x16]
    fadd s0, s1, s0
    str s0, [x16]
    add x16, x16, x17, lsl #2
    subs x14, x14, #1
    b.ne 51b
52: ldr x11, [x9, #16]
    add x0, x0, x11, lsl #2
    add x13, x13, x7
    subs x12, x12, #1
    b.ne 5b
.endm
// the way back for a kernel of one channel in and out: the gradient at x0 times the kernel's
// number (the next at x14 each time) goes straight into the image
.macro C_TIMES1
4:  mov x16, x13
    ldp x11, x14, [x9]
    add x0, x0, x11, lsl #2
    C_ADDTIMES x16, x0, x14
    ldr x11, [x9, #16]
    add x0, x0, x11, lsl #2
    add x13, x13, x7
    subs x12, x12, #1
    b.ne 4b
.endm
.macro C_TIMESS
5:  mov x16, x13
    ldp x11, x14, [x9]
    add x0, x0, x11, lsl #2
    cbz x14, 52f
51: ldr s0, [x0], #4
    ldr s1, [x16]
    fmul s0, s0, s30
    fadd s0, s1, s0
    str s0, [x16]
    add x16, x16, x17, lsl #2
    subs x14, x14, #1
    b.ne 51b
52: ldr x11, [x9, #16]
    add x0, x0, x11, lsl #2
    add x13, x13, x7
    subs x12, x12, #1
    b.ne 5b
.endm
.macro C_AGAIN                      // the gradient from its start, and the kernel's next number
    ldp x0, x11, [sp]
    ld1r {v30.4s}, [x11], #4
    str x11, [sp, #8]
.endm
.macro C_ON
.endm
    C_WALK fold, C_ON, C_IN1, C_INS
    C_WALK fold_times, C_AGAIN, C_TIMES1, C_TIMESS

// The table. Each channel is copied first, with the zeros around it, and then the rows of the
// table out of that copy: they are all of one length then, and may be written with a few
// numbers too many, which the next row puts right. (The room has 16 to spare at each end.)

// l_c_unfold(x0 the table, x1 the first channel's image, x2 how many channels, x3 to x6 the piece as
// l_c_piece gives it, x7 room for the copy, x8 0, or for the table turned (a row for each window):
// the bytes from one window to the next, room for 3 numbers more than it has), for the job at x19
    .p2align 4
l_c_unfold:
    stp x29, x30, [sp, #-96]!
    stp x20, x21, [sp, #16]
    stp x22, x23, [sp, #32]
    stp x24, x25, [sp, #48]
    stp x26, x27, [sp, #64]
    str x28, [sp, #80]
    str x8, [sp, #88]
    movi v31.2d, #0
    ldp x8, x9, [x19, #C_KH]
    ldp x10, x11, [x19, #C_SH]
    ldp x12, x13, [x19, #C_PH]
    ldp x14, x15, [x19, #C_DH]
    ldp x16, x17, [x19, #C_H]
    sub x20, x4, #1                 // how many rows and columns the copy has
    sub x21, x8, #1
    mul x20, x20, x10
    madd x20, x21, x14, x20
    add x20, x20, #1
    sub x21, x6, #1
    sub x22, x9, #1
    mul x21, x21, x11
    madd x21, x22, x15, x21
    add x21, x21, #1
    msub x22, x3, x10, x12
    neg x22, x22                    // its first row and column in the image
    msub x23, x5, x11, x13
    neg x23, x23
    mul x24, x22, x17
    cmp x23, #0
    csel x25, x23, xzr, gt
    add x24, x24, x25
    lsl x24, x24, #2                // the first number to copy
    neg x26, x23
    cmp x26, #0
    csel x26, x26, xzr, gt
    cmp x26, x21
    csel x26, x26, x21, lo          // zeros before a row
    sub x27, x21, x26
    subs x28, x17, x25
    csel x28, x28, xzr, gt
    cmp x27, x28
    csel x27, x27, x28, lo          // numbers of x in it
    sub x28, x21, x26
    sub x28, x28, x27               // zeros after them
    mul x10, x10, x21
    lsl x10, x10, #2                // from one row of windows to the next, in the copy
    mul x14, x14, x21
    lsl x14, x14, #2                // from one row of the kernel to the next
    lsl x15, x15, #2
1:  mov x5, x7                      // a channel: the copy
    add x9, x1, x24
    mov x8, x20
    mov x3, x22
2:  cmp x3, x16
    b.hs 24f
    mov x12, x26
    cbz x12, 22f
21: str s31, [x5], #4
    subs x12, x12, #1
    b.ne 21b
22: mov x13, x9
    mov x12, x27
    C_COPY x5, x13, x12
    mov x12, x28
    cbz x12, 25f
23: str s31, [x5], #4
    subs x12, x12, #1
    b.ne 23b
    b 25f
24: mov x12, x21
    C_ZEROS x5, x12
25: add x3, x3, #1
    add x9, x9, x17, lsl #2
    subs x8, x8, #1
    b.ne 2b
    stp q31, q31, [x5]
    stp q31, q31, [x5, #32]
    mov x9, x7                      // and the rows of the table
    ldr x8, [x19, #C_KH]
    ldr x3, [sp, #88]
    cbnz x3, 30f
3:  mov x3, x9
    ldr x12, [x19, #C_KW]
4:  mov x5, x3
    mov x13, x4
    cmp x11, #1
    b.ne 6f
    .p2align 4
5:  mov x23, x5
    mov x25, x0
    mov x30, x6
51: ldp q0, q1, [x23], #32
    ldp q2, q3, [x23], #32
    subs x30, x30, #16
    stp q0, q1, [x25], #32
    stp q2, q3, [x25], #32
    b.hi 51b
    add x0, x0, x6, lsl #2
    add x5, x5, x10
    subs x13, x13, #1
    b.ne 5b
    b 9f
6:  cmp x11, #2
    b.ne 8f
7:  mov x23, x5
    mov x25, x0
    mov x30, x6
71: subs x30, x30, #4
    ld2 {v0.4s, v1.4s}, [x23], #32
    str q0, [x25], #16
    b.hi 71b
    add x0, x0, x6, lsl #2
    add x5, x5, x10
    subs x13, x13, #1
    b.ne 7b
    b 9f
8:  mov x23, x5
    mov x30, x6
81: ldr s0, [x23]
    add x23, x23, x11, lsl #2
    str s0, [x0], #4
    subs x30, x30, #1
    b.ne 81b
    add x5, x5, x10
    subs x13, x13, #1
    b.ne 8b
9:  add x3, x3, x15
    subs x12, x12, #1
    b.ne 4b
    add x9, x9, x14
    subs x8, x8, #1
    b.ne 3b
29: ldr x12, [x19, #C_HW]
    add x1, x1, x12, lsl #2
    subs x2, x2, #1
    b.ne 1b
    b 40f
30: stp x27, x28, [sp, #-16]!
    lsl x11, x11, #2                // turned: a row of the kernel goes to each window in turn
31: ldr x12, [x19, #C_KW]
    cmp x15, #4
    b.ne 37f
    mov x23, x9                     // four numbers at a time, the last ones with rubbish after
    mov x25, x0
    add x0, x0, x12, lsl #2
32: mov x5, x23
    mov x28, x25
    mov x13, x4
33: mov x27, x5
    subs x30, x6, #4
    b.lo 35f
34: ld1 {v0.4s}, [x27], x11
    ld1 {v1.4s}, [x27], x11
    ld1 {v2.4s}, [x27], x11
    ld1 {v3.4s}, [x27], x11
    subs x30, x30, #4
    st1 {v0.4s}, [x28], x3
    st1 {v1.4s}, [x28], x3
    st1 {v2.4s}, [x28], x3
    st1 {v3.4s}, [x28], x3
    b.hs 34b
35: adds x30, x30, #4
    b.eq 36f
351: ld1 {v0.4s}, [x27], x11
    st1 {v0.4s}, [x28], x3
    subs x30, x30, #1
    b.ne 351b
36: add x5, x5, x10
    subs x13, x13, #1
    b.ne 33b
    add x23, x23, #16
    add x25, x25, #16
    subs x12, x12, #4
    b.hi 32b
    b 39f
37: mov x23, x9                     // a dilated kernel: number by number
38: mov x5, x23
    mov x28, x0
    mov x13, x4
381: mov x27, x5
    mov x30, x6
382: ldr s0, [x27]
    add x27, x27, x11
    str s0, [x28]
    add x28, x28, x3
    subs x30, x30, #1
    b.ne 382b
    add x5, x5, x10
    subs x13, x13, #1
    b.ne 381b
    add x23, x23, x15
    add x0, x0, #4
    subs x12, x12, #1
    b.ne 38b
39: add x9, x9, x14
    subs x8, x8, #1
    b.ne 31b
    lsr x11, x11, #2
    ldp x27, x28, [sp], #16
    b 29b
40: ldr x28, [sp, #80]
    ldp x26, x27, [sp, #64]
    ldp x24, x25, [sp, #48]
    ldp x22, x23, [sp, #32]
    ldp x20, x21, [sp, #16]
    ldp x29, x30, [sp], #96
    ret

// l_c_turn(x0 to, x1 bytes from row to row there, x2 from, x3 bytes from row to row, x4 rows, x5
// columns): to[column][row] = from[row][column]. Eight rows at a time, four columns
.macro C_TURN4 a, b, c, d           // four by four, through v16-v19
    zip1 v16.4s, v\a\().4s, v\c\().4s
    zip2 v17.4s, v\a\().4s, v\c\().4s
    zip1 v18.4s, v\b\().4s, v\d\().4s
    zip2 v19.4s, v\b\().4s, v\d\().4s
    zip1 v\a\().4s, v16.4s, v18.4s
    zip2 v\b\().4s, v16.4s, v18.4s
    zip1 v\c\().4s, v17.4s, v19.4s
    zip2 v\d\().4s, v17.4s, v19.4s
.endm
    .p2align 4
l_c_turn:
1:  subs x4, x4, #8
    b.lo 5f
    mov x6, x0
    mov x7, x2
    add x8, x2, x3
    add x9, x8, x3
    add x10, x9, x3
    add x11, x10, x3
    add x12, x11, x3
    add x13, x12, x3
    add x14, x13, x3
    add x2, x14, x3
    subs x15, x5, #4
    b.lo 3f
2:  ldr q0, [x7], #16
    ldr q1, [x8], #16
    ldr q2, [x9], #16
    ldr q3, [x10], #16
    ldr q4, [x11], #16
    ldr q5, [x12], #16
    ldr q6, [x13], #16
    ldr q7, [x14], #16
    C_TURN4 0, 1, 2, 3
    C_TURN4 4, 5, 6, 7
    stp q0, q4, [x6]
    add x6, x6, x1
    stp q1, q5, [x6]
    add x6, x6, x1
    stp q2, q6, [x6]
    add x6, x6, x1
    stp q3, q7, [x6]
    add x6, x6, x1
    subs x15, x15, #4
    b.hs 2b
3:  adds x15, x15, #4
    b.eq 4f
31: mov x16, x6
.irp r, 7, 8, 9, 10, 11, 12, 13, 14
    ldr s0, [x\r], #4
    str s0, [x16], #4
.endr
    add x6, x6, x1
    subs x15, x15, #1
    b.ne 31b
4:  add x0, x0, #32
    b 1b
5:  adds x4, x4, #8
    b.eq 9f
6:  mov x6, x0
    mov x7, x2
    mov x15, x5
    cbz x15, 8f
7:  ldr s0, [x7], #4
    str s0, [x6]
    add x6, x6, x1
    subs x15, x15, #1
    b.ne 7b
8:  add x0, x0, #4
    add x2, x2, x3
    subs x4, x4, #1
    b.ne 6b
9:  ret

    .section __TEXT,__const
    .p2align 4
l_c_mask:                           // 16 times all ones, 16 times nothing
    .quad -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0
    .section __TEXT,__text,regular,pure_instructions

// The same way back, for windows one column apart and a table that is all in one piece: the rows
// are added up in a copy with room around it, and that goes to the image (x1), over whatever is
// there. l_c_fold_whole(x0 the table, x1 the image, x2 channels, x7 room for the copy)
    .p2align 4
l_c_fold_whole:
    stp x29, x30, [sp, #-64]!
    stp x20, x21, [sp, #16]
    stp x22, x23, [sp, #32]
    str x24, [sp, #48]
    ldp x4, x6, [x19, #C_OH]
    ldp x8, x9, [x19, #C_KH]
    ldr x10, [x19, #C_SH]
    ldp x14, x15, [x19, #C_DH]
    sub x20, x4, #1                 // its rows and columns, as above
    sub x21, x8, #1
    mul x20, x20, x10
    madd x20, x21, x14, x20
    add x20, x20, #1
    sub x22, x9, #1
    madd x21, x22, x15, x6
    mul x10, x10, x21
    lsl x10, x10, #2
    mul x14, x14, x21
    lsl x14, x14, #2
    lsl x15, x15, #2
    sub x9, x6, #1                  // the last 1 to 16 of a row: which of 16 count
    and x9, x9, #15
    adrp x11, l_c_mask@PAGE
    add x11, x11, l_c_mask@PAGEOFF
    add x11, x11, #60
    sub x11, x11, x9, lsl #2
    ldp q28, q29, [x11]
    ldp q30, q31, [x11, #32]
1:  mov x5, x7
    mul x8, x20, x21
    add x8, x8, #16
    movi v0.2d, #0
11: stp q0, q0, [x5], #32
    subs x8, x8, #8
    b.hi 11b
    mov x9, x7
    ldr x8, [x19, #C_KH]
3:  mov x3, x9
    ldr x12, [x19, #C_KW]
4:  mov x5, x3
    mov x13, x4
    .p2align 4
5:  mov x23, x5
    mov x24, x0
    subs x30, x6, #16
    b.ls 52f
51: ldp q0, q1, [x24], #32
    ldp q2, q3, [x24], #32
    ldp q4, q5, [x23]
    ldp q6, q7, [x23, #32]
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s
    subs x30, x30, #16
    stp q0, q1, [x23], #32
    stp q2, q3, [x23], #32
    b.hi 51b
52: ldp q0, q1, [x24]
    ldp q2, q3, [x24, #32]
    ldp q4, q5, [x23]
    ldp q6, q7, [x23, #32]
    and v0.16b, v0.16b, v28.16b
    and v1.16b, v1.16b, v29.16b
    and v2.16b, v2.16b, v30.16b
    and v3.16b, v3.16b, v31.16b
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s
    stp q0, q1, [x23]
    stp q2, q3, [x23, #32]
    add x0, x0, x6, lsl #2
    add x5, x5, x10
    subs x13, x13, #1
    b.ne 5b
    add x3, x3, x15
    subs x12, x12, #1
    b.ne 4b
    add x9, x9, x14
    subs x8, x8, #1
    b.ne 3b
    ldp x16, x17, [x19, #C_H]       // and the image out of the middle
    ldp x12, x13, [x19, #C_PH]
    madd x3, x12, x21, x13
    add x3, x7, x3, lsl #2
    sub x24, x20, x12               // rows that a window saw
6:  mov x5, x3
    mov x11, x17
    cmp x24, #0
    b.le 7f
    C_COPY x1, x5, x11
    b 8f
7:  movi v0.2d, #0
71: str s0, [x1], #4
    subs x11, x11, #1
    b.ne 71b
8:  sub x24, x24, #1
    add x3, x3, x21, lsl #2
    subs x16, x16, #1
    b.ne 6b
    subs x2, x2, #1
    b.ne 1b
    ldr x24, [sp, #48]
    ldp x22, x23, [sp, #32]
    ldp x20, x21, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// pk_c_conv2d: the answer, at y
    C_ENTER conv2d
    C_SAVE
    sub sp, sp, #C_JOB
    mov x19, sp
    bl l_c_conv_job
    cbz x0, 9f
    ldr x9, [x19, #C_CG]            // 3 x 3, one step, one input channel to a group?
    ldp x10, x11, [x19, #C_KH]
    ldp x12, x13, [x19, #C_SH]
    ldp x14, x15, [x19, #C_DH]
    cmp x9, #1
    ccmp x10, #3, #0, eq
    ccmp x11, #3, #0, eq
    ccmp x12, #1, #0, eq
    ccmp x13, #1, #0, eq
    ccmp x14, #1, #0, eq
    ccmp x15, #1, #0, eq
    b.eq 2f
    ldp x9, x10, [x19, #C_CR]
    mul x9, x9, x10
    ldr x2, [x19, #C_N]
    ldr x10, [x19, #C_G]
    mul x2, x2, x10
    mul x2, x2, x9                  // items: pieces of groups of images
    mov x20, x2
    ldr x9, [x19, #C_CHAIN]         // Accelerate is quickest when both tables have their rows along
    cbz x9, 1f                      // the depth of the product: so the weights are turned
    ldr x0, [x19, #C_M]
    ldr x9, [x19, #C_K]
    mul x0, x0, x9
    lsl x0, x0, #2
    mov x1, #1
    bl l_c_take
    str x0, [x19, #C_WT]
    mov x21, #0
8:  ldp x4, x5, [x19, #C_MG]
    mul x9, x4, x5
    mul x9, x9, x21
    ldr x0, [x19, #C_WT]
    add x0, x0, x9, lsl #2
    ldr x2, [x19, #C_W]
    add x2, x2, x9, lsl #2
    lsl x1, x4, #2
    lsl x3, x5, #2
    bl l_c_turn
    add x21, x21, #1
    ldr x9, [x19, #C_G]
    cmp x21, x9
    b.lo 8b
1:  bl l_c_table_room
    mov x2, x20
    ldr x9, [x19, #C_MUCH]
    C_THREADS x4, x9, 0x80000
    adr x0, l_c_conv_item
    mov x1, x19
    bl l_c_team
    ldr x9, [x19, #C_CHAIN]
    cbz x9, 9f
    ldr x0, [x19, #C_WT]
    mov x1, #1
    bl l_c_give
9:  C_DONE
2:  ldp x9, x10, [x19, #C_N]        // items: channels of images
    mul x2, x9, x10
    ldr x3, [x19, #C_MG]
    lsl x3, x3, #6                  // room: 16 numbers for each kernel, then 4 rows and one of zeros
    ldr x10, [x19, #C_OW]
    ldr x11, [x19, #C_WD]
    add x10, x10, #32
    cmp x10, x11
    csel x10, x10, x11, hs
    add x10, x10, #32
    mov x11, #20
    madd x3, x10, x11, x3
    ldr x9, [x19, #C_MUCH]
    C_THREADS x4, x9, 0x40000
    adr x0, l_c_wino_item
    mov x1, x19
    bl l_c_team
    C_DONE

// the room for a piece of the job at x19, in x3: the spans, the table, the padded copy. Uses x9-x15
    .p2align 4
l_c_table_room:
    mov x3, #128
    ldr x9, [x19, #C_PLAIN]
    cbnz x9, 1f
    ldp x9, x10, [x19, #C_CR]
    ldp x11, x12, [x19, #C_OH]
    udiv x11, x11, x9
    udiv x12, x12, x10
    add x11, x11, #1                // rows and columns of windows in the largest piece
    add x12, x12, #1
    mul x13, x11, x12
    ldr x9, [x19, #C_K]
    add x9, x9, #18
    and x9, x9, #-16
    lsl x10, x9, #2
    str x10, [x19, #C_LDT]
    mul x3, x13, x9
    ldp x9, x10, [x19, #C_KH]
    add x13, x9, x10
    add x3, x3, x13, lsl #3
    add x3, x3, #64
    lsl x3, x3, #2
    str x3, [x19, #C_PLANE]
    ldp x13, x14, [x19, #C_SH]
    mul x11, x11, x13
    mul x12, x12, x14
    ldp x13, x14, [x19, #C_DH]
    madd x11, x9, x13, x11
    madd x12, x10, x14, x12
    mul x11, x11, x12
    add x11, x11, #64
    add x3, x3, x11, lsl #2
1:  ret

// one piece of one group of one image
    .p2align 4
l_c_conv_item:
    C_SAVE
    sub sp, sp, #32                 // Accelerate's last arguments
    mov x19, x0
    mov x20, x2
    ldp x9, x10, [x19, #C_CR]
    mul x9, x9, x10
    udiv x21, x1, x9
    msub x0, x21, x9, x1
    bl l_c_piece
    ldr x9, [x19, #C_G]
    udiv x22, x21, x9               // the image
    msub x23, x22, x9, x21          // the group
    mul x28, x4, x6                 // windows
    ldp x10, x11, [x19, #C_CG]
    ldp x12, x13, [x19, #C_OHW]
    ldr x14, [x19, #C_X]
    ldr x15, [x19, #C_Y]
    madd x9, x21, x10, xzr
    madd x25, x9, x13, xzr
    add x25, x14, x25, lsl #2       // its x
    madd x9, x21, x11, xzr
    mul x27, x9, x12
    add x27, x15, x27, lsl #2       // its answer,
    ldr x9, [x19, #C_OW]
    madd x24, x3, x9, x5            // (the first window)
    add x27, x27, x24, lsl #2       // and the piece's part of it
    ldr x14, [x19, #C_B]
    cbz x14, 3f
    mul x9, x23, x11
    add x14, x14, x9, lsl #2        // the bias first
    mov x15, x27
1:  ld1r {v31.4s}, [x14], #4
    mov x16, x15
    mov x17, x28
    C_ZEROS x16, x17
    add x15, x15, x12, lsl #2
    subs x11, x11, #1
    b.ne 1b
3:  ldr x9, [x19, #C_PLAIN]
    cbz x9, 4f
    add x26, x25, x24, lsl #2       // the table is there
    ldr x24, [x19, #C_HW]
    b 5f
4:  mov x26, x20
    mov x0, x26
    mov x1, x25
    ldr x2, [x19, #C_CG]
    ldr x7, [x19, #C_PLANE]
    add x7, x20, x7
    mov x8, #0
    bl l_c_unfold
    mov x24, x28
5:  ldr x3, [x19, #C_MG]
    ldr x5, [x19, #C_K]
    mul x9, x23, x3
    mul x9, x9, x5
    ldr x6, [x19, #C_W]
    add x6, x6, x9, lsl #2
    mov x0, #101
    mov x1, #111
    mov x2, #111
    mov x4, x28
    mov x7, x5
    ldr x10, [x19, #C_CHAIN]
    cbz x10, 51f
    ldr x6, [x19, #C_WT]
    add x6, x6, x9, lsl #2
    mov x1, #112
    mov x7, x3
51: stp x26, x24, [sp]
    ldr x9, [x19, #C_OHW]
    stp x27, x9, [sp, #16]
    ldr x9, [x19, #C_B]
    cbz x9, 6f
    bl _pk_sgemm_more
    C_DONE
6:  bl _pk_sgemm
    C_DONE

// ---- 3 x 3 with one input channel ------------------------------------------------------------------
//
// PyTorch's way: 2 x 2 answers at a time, out of 4 x 4 numbers of x: those are added and
// subtracted among each other, down and across, multiplied with a 4 x 4 table made of the
// kernel, and the 16 products added and subtracted into the 4 answers. 16 multiplications take
// the place of 36. Here the sums down the columns are made for a whole pair of rows first, once
// for all the kernels that read this channel, and then four such blocks go side by side.
// What lies outside of the image is 0. The order of the sums is PyTorch's.

// one of the 4 lines at [x\p] for the 4 blocks from byte x13 on: their sums across times the
// kernel's numbers (lanes \i of v0-v3), and those together: the left answers' share in v\l, the
// right ones' in v\r. v4 is the bias
.macro C_WINO_LINE p, i, l, r
    add x14, x\p, x13
    add x15, x14, #8
    ld2 {v24.4s, v25.4s}, [x14]
    ld2 {v26.4s, v27.4s}, [x15]
    fsub v28.4s, v24.4s, v26.4s
    fadd v29.4s, v25.4s, v26.4s
    fsub v30.4s, v26.4s, v25.4s
    fsub v31.4s, v25.4s, v27.4s
    fmul v28.4s, v28.4s, v0.s[\i]
    fmul v29.4s, v29.4s, v1.s[\i]
    fmul v30.4s, v30.4s, v2.s[\i]
    fmul v31.4s, v31.4s, v3.s[\i]
.if \i == 1
    fadd v29.4s, v29.4s, v4.4s
.endif
    fadd v\l\().4s, v28.4s, v29.4s
    fsub v\r\().4s, v29.4s, v30.4s
    fadd v\l\().4s, v\l\().4s, v30.4s
    fsub v\r\().4s, v\r\().4s, v31.4s
.endm

// one input channel of one image, with all its kernels
    .p2align 4
l_c_wino_item:
    C_SAVE
    sub sp, sp, #64
    mov x19, x0
    mov x20, x2                     // the kernels' tables
    ldr x9, [x19, #C_C]
    udiv x10, x1, x9
    msub x11, x10, x9, x1           // the channel
    ldp x12, x21, [x19, #C_MG]      // how many kernels it has (x21 is not needed)
    ldp x13, x14, [x19, #C_OHW]
    ldr x15, [x19, #C_X]
    mul x9, x1, x14
    add x22, x15, x9, lsl #2        // its image
    ldr x15, [x19, #C_Y]
    ldr x9, [x19, #C_M]
    mul x9, x9, x10
    mul x10, x11, x12
    add x9, x9, x10
    mul x9, x9, x13
    add x23, x15, x9, lsl #2        // its first answer
    ldr x15, [x19, #C_B]
    add x16, x15, x10, lsl #2
    cmp x15, #0
    csel x24, xzr, x16, eq          // its bias
    ldr x15, [x19, #C_W]
    add x10, x10, x10, lsl #3
    add x15, x15, x10, lsl #2
    mov x25, x20
    movi v20.4s, #0x3f, lsl #24     // 1/2
1:  ldr q0, [x15]                   // the table of a kernel: first down its columns
    ldur q1, [x15, #12]
    ldur q2, [x15, #20]
    ext v2.16b, v2.16b, v2.16b, #4  // (the fourth lane is rubbish and is not used)
    fadd v3.4s, v0.4s, v2.4s
    fmul v3.4s, v3.4s, v20.4s
    mov v4.16b, v3.16b
    fmla v3.4s, v1.4s, v20.4s
    fmls v4.4s, v1.4s, v20.4s
    trn1 v5.4s, v0.4s, v3.4s        // turned: v16-v18 are the columns of what that gave
    trn2 v6.4s, v0.4s, v3.4s
    trn1 v7.4s, v4.4s, v2.4s
    trn2 v19.4s, v4.4s, v2.4s
    trn1 v16.2d, v5.2d, v7.2d
    trn1 v17.2d, v6.2d, v19.2d
    trn2 v18.2d, v5.2d, v7.2d
    fadd v3.4s, v16.4s, v18.4s      // and the same across
    fmul v3.4s, v3.4s, v20.4s
    mov v4.16b, v3.16b
    fmla v3.4s, v17.4s, v20.4s
    fmls v4.4s, v17.4s, v20.4s
    stp q16, q3, [x25], #32
    stp q4, q18, [x25], #32
    add x15, x15, #36
    subs x12, x12, #1
    b.ne 1b
    // x25: the four lines, each of x26 bytes, then a line of zeros
    ldr x9, [x19, #C_OW]
    add x9, x9, #7
    and x9, x9, #-8
    ldr x10, [x19, #C_WD]
    add x9, x9, #8
    cmp x9, x10
    csel x9, x9, x10, hs
    add x9, x9, #7
    and x9, x9, #-8
    lsl x26, x9, #2
    add x10, x26, x26, lsl #2
    mov x11, x25
    movi v0.2d, #0
2:  stp q0, q0, [x11], #32
    subs x10, x10, #32
    b.gt 2b
    mov x27, #0                     // the row of answers
3:  ldr x9, [x19, #C_PH]            // a pair of rows: the four rows of x they need
    sub x9, x27, x9
    ldp x10, x11, [x19, #C_H]
    add x12, x25, x26, lsl #2       // (zeros)
    lsl x13, x11, #2
    madd x14, x9, x13, x22
.irp r, 1, 2, 3, 4
    cmp x9, x10                     // outside, above or below?
    csel x\r, x14, x12, lo
    add x9, x9, #1
    add x14, x14, x13
.endr
    ldr x9, [x19, #C_PW]
    add x5, x25, x9, lsl #2         // the lines start where the image does
    add x6, x5, x26
    add x7, x6, x26
    add x8, x7, x26
    subs x11, x11, #8
    b.lt 5f
4:  ldp q0, q1, [x1], #32           // d0 - d2, d1 + d2, d2 - d1, d1 - d3
    ldp q2, q3, [x2], #32
    ldp q4, q5, [x3], #32
    ldp q6, q7, [x4], #32
    fsub v0.4s, v0.4s, v4.4s
    fsub v1.4s, v1.4s, v5.4s
    fadd v16.4s, v2.4s, v4.4s
    fadd v17.4s, v3.4s, v5.4s
    fsub v4.4s, v4.4s, v2.4s
    fsub v5.4s, v5.4s, v3.4s
    fsub v2.4s, v2.4s, v6.4s
    fsub v3.4s, v3.4s, v7.4s
    stp q0, q1, [x5], #32
    stp q16, q17, [x6], #32
    stp q4, q5, [x7], #32
    stp q2, q3, [x8], #32
    subs x11, x11, #8
    b.ge 4b
5:  adds x11, x11, #8
    b.eq 7f
6:  ldr s0, [x1], #4
    ldr s2, [x2], #4
    ldr s4, [x3], #4
    ldr s6, [x4], #4
    fsub s0, s0, s4
    fadd s16, s2, s4
    fsub s4, s4, s2
    fsub s2, s2, s6
    str s0, [x5], #4
    str s16, [x6], #4
    str s4, [x7], #4
    str s2, [x8], #4
    subs x11, x11, #1
    b.ne 6b
7:  // and with every kernel
    ldr x28, [x19, #C_MG]
    mov x16, x20                    // its table,
    mov x17, x23                    // its answer
    mov x9, x24                     // and its bias
    ldp x10, x11, [x19, #C_OH]
    mul x10, x10, x11
    lsl x21, x10, #2
    mov x5, x25
    add x6, x5, x26
    add x7, x6, x26
    add x8, x7, x26
8:  ldp q0, q1, [x16], #32
    ldp q2, q3, [x16], #32
    movi v4.2d, #0
    cbz x9, 81f
    ld1r {v4.4s}, [x9], #4
81: ldp x10, x11, [x19, #C_OH]
    add x1, x17, x11, lsl #2        // the lower row of the two; for the last, odd one: nowhere
    mov x2, x17
    add x3, x27, #1
    cmp x3, x10
    cset x4, lo
    mov x13, #0
    subs x12, x11, #8
    b.lt 84f
    .p2align 4
82: C_WINO_LINE 5, 0, 16, 20
    C_WINO_LINE 6, 1, 17, 21
    C_WINO_LINE 7, 2, 18, 22
    C_WINO_LINE 8, 3, 19, 23
    fadd v24.4s, v16.4s, v17.4s
    fadd v25.4s, v20.4s, v21.4s
    fsub v26.4s, v17.4s, v18.4s
    fsub v27.4s, v21.4s, v22.4s
    fadd v24.4s, v24.4s, v18.4s
    fadd v25.4s, v25.4s, v22.4s
    fsub v26.4s, v26.4s, v19.4s
    fsub v27.4s, v27.4s, v23.4s
    add x13, x13, #32
    cmp x12, #0
    b.lt 85f                        // (the last ones, not eight)
    st2 {v24.4s, v25.4s}, [x2], #32
    cbz x4, 83f
    st2 {v26.4s, v27.4s}, [x1], #32
83: subs x12, x12, #8
    b.ge 82b
84: cmn x12, #8
    b.ne 82b
    b 88f
85: zip1 v28.4s, v24.4s, v25.4s     // the last 1 to 7 of the row
    zip2 v29.4s, v24.4s, v25.4s
    zip1 v30.4s, v26.4s, v27.4s
    zip2 v31.4s, v26.4s, v27.4s
    tbz x12, #2, 86f
    str q28, [x2], #16
    mov v28.16b, v29.16b
    cbz x4, 86f
    str q30, [x1], #16
    mov v30.16b, v31.16b
86: tbz x12, #1, 87f
    str d28, [x2], #8
    ext v28.16b, v28.16b, v28.16b, #8
    cbz x4, 87f
    str d30, [x1], #8
    ext v30.16b, v30.16b, v30.16b, #8
87: tbz x12, #0, 88f
    str s28, [x2]
    cbz x4, 88f
    str s30, [x1]
88: add x17, x17, x21
    subs x28, x28, #1
    b.ne 8b
    ldp x10, x11, [x19, #C_OH]
    add x23, x23, x11, lsl #3
    add x27, x27, #2
    cmp x27, x10
    b.lt 3b
    C_DONE

// ---- the way back through a convolution ---------------------------------------------------------------

// pk_c_conv2d_back: the gradients of x, the weights and the bias (those whose pointers are not
// 0), from y, the gradient of the answer
    C_ENTER conv2d_back
    C_SAVE
    sub sp, sp, #C_JOB
    mov x19, sp
    bl l_c_conv_job
    cbz x0, 9f
    str xzr, [x19, #C_B]
    ldr x9, [x19, #C_GX]
    cbz x9, 1f
    bl l_c_back_x
1:  ldr x9, [x19, #C_GW]
    cbz x9, 2f
    bl l_c_back_w
2:  ldr x9, [x19, #C_GB]
    cbz x9, 9f
    ldr x2, [x19, #C_M]             // items: output channels
    ldr x9, [x19, #C_N]
    ldr x10, [x19, #C_OHW]
    // PyTorch sums image by image when it would have made the answer with NNPACK or with
    // dilation. Else it is one sum over everything, which is another order in two cases: one
    // channel (to a group: those are copied apart first), whose images lie one behind the other,
    // and one number to an image
    str xzr, [x19, #C_GATHER]
    ldp x11, x12, [x19, #C_DH]
    cmp x11, #1
    ccmp x12, #1, #0, eq
    b.ne 5f
    ldp x11, x12, [x19, #C_KH]
    cmp x11, x12
    csel x11, x11, x12, hi
    cmp x11, #16                    // NNPACK: 16 images or more, kernels up to 16, less padding
    ccmp x9, #16, #0, ls            // than kernel
    ldp x11, x12, [x19, #C_PH]
    ldp x13, x14, [x19, #C_KH]
    ccmp x13, x11, #0, hs
    ccmp x14, x12, #0, hi
    b.hi 5f
    cmp x2, #1
    b.eq 4f
    ldr x11, [x19, #C_MG]
    cmp x11, #1
    cset x11, eq
    str x11, [x19, #C_GATHER]
    cbnz x11, 5f
    cmp x10, #1
    b.ne 5f
    ldr x0, [x19, #C_GB]            // a table of N rows and M columns, summed group by group
    lsl x1, x2, #2
    bl _bzero
    mov x20, #0
3:  ldr x0, [x19, #C_GB]
    add x0, x0, x20, lsl #2
    ldr x1, [x19, #C_Y]
    add x1, x1, x20, lsl #2
    ldr x2, [x19, #C_M]
    lsl x2, x2, #2
    ldr x3, [x19, #C_N]
    ldr x4, [x19, #C_MG]
    add x20, x20, x4
    bl l_c_down
    ldr x9, [x19, #C_M]
    cmp x20, x9
    b.lo 3b
    C_DONE
4:  ldr x0, [x19, #C_GB]
    ldr x1, [x19, #C_Y]
    str wzr, [x0]
    mul x2, x9, x10
    bl _pk_s_row_f4
    C_DONE
5:
    mul x9, x9, x10
    mul x9, x9, x2
    C_THREADS x4, x9, 0x40000
    ldr x3, [x19, #C_N]             // room for one channel of all images
    ldr x9, [x19, #C_OHW]
    mul x3, x3, x9
    lsl x3, x3, #2
    ldr x9, [x19, #C_GATHER]
    cmp x9, #0
    csel x3, xzr, x3, eq
    adr x0, l_c_back_b
    mov x1, x19
    bl l_c_team
9:  C_DONE

// pk_c_conv_transpose2d: the way back to x is also a transposed convolution, whose input is y (N,
// M, OH, OW) and whose answer is gx (N, C, H, W): so it takes the same arguments, with the
// weights M, C / G, KH, KW as PyTorch keeps them for a transposed convolution, and the bias C.
// (Its own way back: of its input, pk_c_conv2d with x = the gradient and no bias; of the
// weights, pk_c_conv2d_back with x = the gradient, y = its input and only gw; of the bias, the
// gradient's sums, which pk_c_conv2d_back gives as gb for y = the gradient.)
    C_ENTER conv_transpose2d
    C_SAVE
    sub sp, sp, #C_JOB
    mov x19, sp
    bl l_c_conv_job
    cbz x0, 9f
    bl l_c_back_x
9:  C_DONE

// the gradient of x, for the job at x19
    .p2align 4
l_c_back_x:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    mov x9, #1
    str x9, [x19, #C_PC]
    ldr x2, [x19, #C_N]
    ldr x10, [x19, #C_G]
    mul x2, x2, x10                 // items: groups of images. Fewer than four: their
    cmp x2, #4                      // channels in parts, where the products stay big enough
    b.hs 1f
    ldp x11, x12, [x19, #C_CR]
    mul x11, x11, x12
    ldr x12, [x19, #C_K]
    ldr x13, [x19, #C_OHW]
    mul x12, x12, x13
    ldr x13, [x19, #C_MG]
    mul x12, x12, x13
    udiv x12, x12, x11
    lsr x12, x12, #17
    cmp x13, #1
    csel x12, xzr, x12, eq
    mov x9, #4
    cmp x12, x9
    csel x9, x12, x9, lo
    ldr x13, [x19, #C_CG]
    ldr x12, [x19, #C_KK]           // (and no part of a single row)
    cmp x12, #1
    cset x12, eq
    lsr x13, x13, x12
    cmp x9, x13
    csel x9, x9, x13, lo
    cmp x9, #1
    csinc x9, x9, xzr, hi
    str x9, [x19, #C_PC]
    mul x2, x2, x9
1:  bl l_c_table_room
    ldr x9, [x19, #C_MUCH]
    C_THREADS x4, x9, 0x80000
    adr x0, l_c_back_x_item
    mov x1, x19
    bl l_c_team
    ldp x29, x30, [sp], #16
    ret

// a group of an image, or some of its channels. A number of x is the sum over the places of the
// kernel, first to last, of what the window that has it there says: those windows come last to
// first. So the pieces do too, and each number is added up in the one order
    .p2align 4
l_c_back_x_item:
    C_SAVE
    sub sp, sp, #80
    mov x19, x0
    mov x20, x2
    ldr x9, [x19, #C_PC]
    udiv x21, x1, x9                // which group of all
    msub x10, x21, x9, x1
    ldp x11, x12, [x19, #C_CG]
    mul x22, x10, x11
    add x23, x22, x11
    udiv x22, x22, x9               // the first channel,
    udiv x23, x23, x9
    sub x23, x23, x22               // and how many
    ldp x13, x14, [x19, #C_OHW]
    madd x9, x21, x11, x22
    mul x9, x9, x14
    ldr x10, [x19, #C_GX]
    add x25, x10, x9, lsl #2        // where they go
    mul x9, x21, x12
    mul x9, x9, x13
    ldr x10, [x19, #C_Y]
    add x27, x10, x9, lsl #2        // the gradient
    ldr x9, [x19, #C_G]
    udiv x10, x21, x9
    msub x24, x10, x9, x21          // the group in its image
    mul x9, x24, x12
    ldp x10, x15, [x19, #C_K]
    mul x9, x9, x10
    madd x9, x22, x15, x9
    ldr x10, [x19, #C_W]
    add x26, x10, x9, lsl #2        // the weights
    ldr x9, [x19, #C_PLAIN]
    cbz x9, 1f
    mov x0, #101                    // no table: the product goes where it belongs
    mov x1, #112
    mov x2, #111
    mov x3, x23
    mov x4, x14
    mov x5, x12
    mov x6, x26
    ldr x7, [x19, #C_K]
    stp x27, x13, [sp]
    stp x25, x14, [sp, #16]
    bl _pk_sgemm
    b 8f
1:  ldp x9, x10, [x19, #C_CR]
    mul x28, x9, x10
    ldp x9, x10, [x19, #C_CG]
    mul x9, x9, x10
    cmp x9, #1
    b.eq 3f
    ldr x9, [x19, #C_SW]
    cmp x28, #1
    ccmp x9, #1, #0, eq
    b.ne 3f
    stp x27, x13, [sp]              // one piece, one step
    stp x20, x13, [sp, #16]
    mov x0, #101
    mov x1, #112
    mov x2, #111
    mul x3, x23, x15
    mov x4, x13
    mov x5, x12
    mov x6, x26
    ldr x7, [x19, #C_K]
    bl _pk_sgemm
    mov x0, x20
    mov x1, x25
    mov x2, x23
    ldr x7, [x19, #C_PLANE]
    add x7, x20, x7
    bl l_c_fold_whole
    b 8f
3:  mov x0, x25
    mul x1, x23, x14
    lsl x1, x1, #2
    bl _bzero
    ldp x9, x10, [x19, #C_CG]
    mul x9, x9, x10
    cmp x9, #1
    b.eq 4f
    ldp x9, x10, [x19, #C_KH]
    add x9, x9, x10
    add x9, x20, x9, lsl #5
    add x9, x9, #63
    and x21, x9, #-64               // the table
2:  sub x28, x28, #1
    mov x0, x28
    bl l_c_piece
    stp x3, x4, [sp, #32]
    stp x5, x6, [sp, #48]
    mul x9, x4, x6
    ldr x10, [x19, #C_OW]
    madd x10, x3, x10, x5
    add x10, x27, x10, lsl #2
    ldr x11, [x19, #C_OHW]
    stp x10, x11, [sp]
    stp x21, x9, [sp, #16]
    mov x0, #101
    mov x1, #112
    mov x2, #111
    ldr x10, [x19, #C_KK]
    mul x3, x23, x10
    mov x4, x9
    ldr x5, [x19, #C_MG]
    mov x6, x26
    ldr x7, [x19, #C_K]
    bl _pk_sgemm
    ldp x3, x4, [sp, #32]
    ldp x5, x6, [sp, #48]
    mov x7, x20
    bl l_c_both_spans
    mov x0, x21
    mov x1, x25
    mov x2, x23
    mov x3, x20
    ldr x6, [sp, #56]
    bl l_c_fold
    cbnz x28, 2b
    b 8f
4:  mov x0, #0                      // one channel in and out: no product and no table
    bl l_c_piece
    str x6, [sp, #56]
    mov x7, x20
    bl l_c_both_spans
    mov x1, x25
    mov x2, #1
    mov x3, x20
    ldr x6, [sp, #56]
    stp x27, x26, [sp, #-16]!
    bl l_c_fold_times
    add sp, sp, #16
8:  ldr x9, [x19, #C_B]             // a transposed convolution's bias
    cbz x9, 9f
    ldr x10, [x19, #C_CG]
    madd x10, x24, x10, x22
    add x9, x9, x10, lsl #2
6:  ld1r {v1.4s}, [x9], #4
    ldr x11, [x19, #C_HW]
    subs x11, x11, #4
    b.lo 72f
71: ldr q0, [x25]
    fadd v0.4s, v0.4s, v1.4s
    str q0, [x25], #16
    subs x11, x11, #4
    b.hs 71b
72: ands x11, x11, #3
    b.eq 74f
73: ldr s0, [x25]
    fadd s0, s0, s1
    str s0, [x25], #4
    subs x11, x11, #1
    b.ne 73b
74: subs x23, x23, #1
    b.ne 6b
9:  C_DONE

// the gradient of the weights, for the job at x19. Its numbers add up over all the windows of one
// image after the other, so the images cannot be shared out: the threads take parts of the
// table instead, some output and some input channels each
    .p2align 4
l_c_back_w:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    mov x12, #1
    mov x13, #1
    ldr x9, [x19, #C_G]
    ldr x10, [x19, #C_MUCH]
    lsr x10, x10, #18
    cbz x10, 2f                     // too little for more than one thread
    cmp x9, #4
    b.hs 2f
    ldp x14, x15, [x19, #C_CG]
    cmp x15, #1
    b.eq 2f
    ldp x10, x11, [x19, #C_CR]
    mul x10, x10, x11
    ldr x11, [x19, #C_K]
    mul x11, x11, x15
    ldr x16, [x19, #C_OHW]
    mul x11, x11, x16
    udiv x11, x11, x10
    mov x14, #52000                 // so many parts may a piece's product have
    cmp x10, #1
    cset x10, ne
    lsl x14, x14, x10
    udiv x11, x11, x14
    ldr x14, [x19, #C_CG]
    mov x10, #4
    cmp x11, x10
    csel x11, x11, x10, lo
    cmp x11, #2
    b.lo 2f
    ldr x16, [x19, #C_KK]           // (and no part of one row or column)
    cmp x16, #1
    cset x16, eq
    lsr x14, x14, x16
    cmp x14, x11
    csel x12, x14, x11, lo          // parts of the input channels,
    cmp x12, #1
    csinc x12, x12, xzr, hi
    udiv x13, x11, x12              // and of the output channels
    lsr x15, x15, #1
    cmp x13, x15
    csel x13, x13, x15, lo
2:  stp x12, x13, [x19, #C_PC]
    mul x2, x12, x13
    mul x2, x2, x9
    bl l_c_table_room
    ldr x9, [x19, #C_PLAIN]
    cbnz x9, 4f
    ldr x9, [x19, #C_G]
    ldr x10, [x19, #C_CHAIN]
    cmp x9, #1
    ccmp x10, #1, #0, eq
    b.ne 4f
    ldp x9, x10, [x19, #C_CR]
    mul x9, x9, x10
    ldr x10, [x19, #C_K]
    cmp x9, #1
    mov x11, #128
    ccmp x10, x11, #2, eq
    b.ls l_c_back_w_together
4:
    ldr x9, [x19, #C_MUCH]
    C_THREADS x4, x9, 0x40000
    adr x0, l_c_back_w_item
    mov x1, x19
    bl l_c_team
    ldp x29, x30, [sp], #16
    ret

    .p2align 4
l_c_back_w_item:
    C_SAVE
    sub sp, sp, #96                 // 32: the first channels and how many, in; 48: out; 64: where in
                                    // the gradient; 72: images to go
    mov x19, x0
    mov x20, x2
    ldp x9, x10, [x19, #C_PC]
    udiv x11, x1, x9
    msub x12, x11, x9, x1           // which part of the input channels,
    udiv x13, x11, x10              // the group,
    msub x14, x13, x10, x11         // which part of the output channels
    ldp x15, x16, [x19, #C_CG]
    mul x21, x12, x15
    add x22, x21, x15
    udiv x21, x21, x9
    udiv x22, x22, x9
    sub x22, x22, x21
    stp x21, x22, [sp, #32]
    mul x23, x14, x16
    add x24, x23, x16
    udiv x23, x23, x10
    udiv x24, x24, x10
    sub x24, x24, x23
    stp x23, x24, [sp, #48]
    ldp x9, x10, [x19, #C_K]
    madd x11, x13, x16, x23         // the first output channel of all
    mul x12, x11, x9
    madd x12, x21, x10, x12
    ldr x14, [x19, #C_GW]
    add x14, x14, x12, lsl #2
    str x14, [sp, #64]
    ldp x17, x12, [x19, #C_OHW]
    mul x11, x11, x17
    ldr x14, [x19, #C_Y]
    add x27, x14, x11, lsl #2       // the first image's gradient
    madd x11, x13, x15, x21
    mul x11, x11, x12
    ldr x14, [x19, #C_X]
    add x25, x14, x11, lsl #2       // and x
    mul x28, x22, x10               // rows of the table
    ldr x23, [sp, #64]
    ldr x9, [x19, #C_K]
    lsl x21, x9, #2
1:  mov x0, x23
    lsl x1, x28, #2
    bl _bzero
    add x23, x23, x21
    subs x24, x24, #1
    b.ne 1b
    ldr x9, [x19, #C_N]
    str x9, [sp, #72]
2:  mov x22, #0                     // an image: its pieces
3:  mov x0, x22
    bl l_c_piece
    mul x24, x4, x6
    ldr x9, [x19, #C_OW]
    madd x23, x3, x9, x5
    ldr x9, [x19, #C_PLAIN]
    cbz x9, 4f
    add x26, x25, x23, lsl #2
    ldr x8, [x19, #C_HW]
    b 5f
4:  mov x0, x20
    mov x1, x25
    ldr x2, [sp, #40]
    ldr x7, [x19, #C_PLANE]
    add x7, x20, x7
    mov x8, #0
    bl l_c_unfold
    mov x26, x20
    mov x8, x24
5:  mov x0, #101
    mov x1, #111
    mov x2, #112
    ldr x3, [sp, #56]
    mov x4, x28
    mov x5, x24
    add x6, x27, x23, lsl #2
    ldr x7, [x19, #C_OHW]
    stp x26, x8, [sp]
    ldr x9, [sp, #64]
    ldr x10, [x19, #C_K]
    stp x9, x10, [sp, #16]
    bl _pk_sgemm_more
    add x22, x22, #1
    ldp x9, x10, [x19, #C_CR]
    mul x9, x9, x10
    cmp x22, x9
    b.lo 3b
    ldp x9, x10, [x19, #C_OHW]
    ldr x11, [x19, #C_M]
    ldr x12, [x19, #C_C]
    mul x9, x9, x11
    add x27, x27, x9, lsl #2
    mul x10, x10, x12
    add x25, x25, x10, lsl #2
    ldr x9, [sp, #72]
    subs x9, x9, #1
    str x9, [sp, #72]
    b.ne 2b
    C_DONE
// The same with many images in one product. Going over to Accelerate's matrix unit and back takes as
// long as a small image's product does, and so does one table after the other in one thread. So if
// the table has few rows, the threads first make the tables of all images (of 8 MB of them at a
// time), both turned, a row for each window, those of one image after those of the one before;
// and then come one to four large products. (Goes on from l_c_back_w, with the room it found in x3)
    .p2align 4
l_c_back_w_together:
    stp x20, x21, [sp, #-32]!
    str x22, [sp, #16]
    ldr x9, [x19, #C_PLANE]
    sub x22, x3, x9                 // room for a padded image
    ldr x0, [x19, #C_GW]
    ldr x1, [x19, #C_M]
    ldr x9, [x19, #C_K]
    mul x1, x1, x9
    lsl x1, x1, #2
    bl _bzero
    ldr x9, [x19, #C_OHW]
    ldr x10, [x19, #C_LDT]
    ldr x11, [x19, #C_MG]
    mul x10, x9, x10                // the bytes of an image's table, and of its gradient
    mul x11, x9, x11
    add x12, x10, x11, lsl #2
    mov x13, #0x800000
    udiv x13, x13, x12
    cmp x13, #1
    csinc x13, x13, xzr, hi
    ldr x14, [x19, #C_N]
    cmp x13, x14
    csel x21, x13, x14, lo          // images at a time
    mul x20, x10, x21
    mul x0, x12, x21
    add x0, x0, #128
    mov x1, #1
    bl l_c_take
    str x0, [x19, #C_TT]
    add x9, x0, x20
    add x9, x9, #127
    and x9, x9, #-128
    str x9, [x19, #C_GT]
    ldp x9, x10, [x19, #C_K - 8]    // how many parts of 16 rows or columns the products may have
    add x9, x9, #15
    add x10, x10, #15
    lsr x9, x9, #4                  // (output channels,
    lsr x10, x10, #4                // rows of the table)
    cmp x9, x10
    csel x11, x9, x10, hi           // the longer side is cut
    mov x12, #4
    cmp x11, x12
    csel x11, x11, x12, lo
    cmp x9, x10
    cset x12, hi
    ldp x9, x10, [x19, #C_K - 8]    // but the last block may be a small one: too small?
    csel x13, x9, x10, hi
    csel x14, x10, x9, hi
    sub x13, x13, #1
    and x13, x13, #15
    add x13, x13, #1                // its rows or columns
    mul x9, x13, x14
    ldr x10, [x19, #C_OHW]
    mul x9, x9, x10
    ldr x10, [x19, #C_N]
    cmp x21, x10
    csinc x10, x10, xzr, hs
    mul x9, x9, x10
    mov x10, #26000
    cmp x13, #1
    ccmp x9, x10, #0, ne
    csinc x11, x11, xzr, hs
    stp x11, x12, [x19, #C_PC]
    mov x20, #0
1:  ldr x9, [x19, #C_N]
    sub x9, x9, x20
    cmp x9, x21
    csel x2, x9, x21, lo
    stp x20, x2, [x19, #C_FROM]
    add x20, x20, x2
    adr x0, l_c_back_w_table
    mov x1, x19
    mov x3, x22
    ldr x9, [x19, #C_MUCH]
    C_THREADS x4, x9, 0x40000
    bl l_c_team
    ldr x2, [x19, #C_PC]
    adr x0, l_c_back_w_part
    mov x1, x19
    mov x3, #0
    ldr x9, [x19, #C_MUCH]
    C_THREADS x4, x9, 0x400000
    bl l_c_team
    ldr x9, [x19, #C_N]
    cmp x20, x9
    b.lo 1b
    ldr x0, [x19, #C_TT]
    mov x1, #1
    bl l_c_give
    ldr x22, [sp, #16]
    ldp x20, x21, [sp], #32
    ldp x29, x30, [sp], #16
    ret

// both tables of one image
    .p2align 4
l_c_back_w_table:
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x0, #0
    bl l_c_piece
    ldp x9, x10, [x19, #C_OHW]
    ldr x8, [x19, #C_LDT]
    mul x11, x9, x8
    ldr x0, [x19, #C_TT]
    madd x0, x11, x20, x0
    ldr x12, [x19, #C_FROM]
    add x12, x12, x20
    ldr x2, [x19, #C_C]
    mul x10, x10, x2
    mul x10, x10, x12
    ldr x1, [x19, #C_X]
    add x1, x1, x10, lsl #2
    mov x7, x21
    bl l_c_unfold
    ldr x5, [x19, #C_OHW]
    ldr x4, [x19, #C_M]
    mul x9, x5, x4
    ldr x10, [x19, #C_FROM]
    add x10, x10, x20
    mul x10, x10, x9
    mul x11, x20, x9
    ldr x2, [x19, #C_Y]
    add x2, x2, x10, lsl #2
    ldr x0, [x19, #C_GT]
    add x0, x0, x11, lsl #2
    lsl x1, x4, #2
    lsl x3, x5, #2
    bl l_c_turn
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// and a part of their product
    .p2align 4
l_c_back_w_part:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    sub sp, sp, #32
    ldp x9, x10, [x0, #C_PC]        // parts, and of which side
    ldp x11, x12, [x0, #C_K - 8]
    cmp x10, #0
    csel x13, x11, x12, ne
    add x14, x13, #15
    lsr x14, x14, #4
    mul x15, x14, x1
    add x16, x15, x14
    udiv x15, x15, x9
    udiv x16, x16, x9
    lsl x15, x15, #4                // from here
    lsl x16, x16, #4
    cmp x16, x13
    csel x16, x16, x13, lo
    sub x16, x16, x15               // so many
    cmp x10, #0
    csel x17, x15, xzr, ne          // the first output channel and how many, the first row and how many
    csel x3, x16, x11, ne
    csel x8, xzr, x15, ne
    csel x4, x12, x16, ne
    ldr x9, [x0, #C_TT]
    add x9, x9, x8, lsl #2
    ldr x10, [x0, #C_LDT]
    lsr x10, x10, #2
    stp x9, x10, [sp]
    ldr x9, [x0, #C_GW]
    madd x10, x17, x12, x8
    add x9, x9, x10, lsl #2
    stp x9, x12, [sp, #16]
    ldr x6, [x0, #C_GT]
    add x6, x6, x17, lsl #2
    mov x7, x11
    ldr x5, [x0, #C_MANY]
    ldr x9, [x0, #C_OHW]
    mul x5, x5, x9
    mov x0, #101
    mov x1, #112
    mov x2, #111
    bl _pk_sgemm_more
    mov sp, x29
    ldp x29, x30, [sp], #16
    ret

// the gradient of the bias of one output channel: the sum of each image's numbers, one image
// after the other
    .p2align 4
l_c_back_b:
    stp x29, x30, [sp, #-64]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    str x23, [sp, #48]
    ldr x19, [x0, #C_GB]
    add x19, x19, x1, lsl #2
    str wzr, [x19]
    ldr x20, [x0, #C_N]
    ldr x22, [x0, #C_OHW]
    ldr x9, [x0, #C_Y]
    mul x10, x1, x22
    add x21, x9, x10, lsl #2
    ldr x9, [x0, #C_M]
    mul x9, x9, x22
    lsl x23, x9, #2
    ldr x9, [x0, #C_GATHER]
    cbz x9, 1f
    mov x10, x2                     // all together
    mov x11, x20
2:  mov x12, x21
    mov x13, x22
    C_COPY x10, x12, x13
    add x21, x21, x23
    subs x11, x11, #1
    b.ne 2b
    mov x21, x2
    mul x22, x22, x20
    mov x20, #1
1:  mov x0, x19
    mov x1, x21
    mov x2, x22
    bl _pk_s_row_f4
    add x21, x21, x23
    subs x20, x20, #1
    b.ne 1b
    ldr x23, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// ---- batch norm -----------------------------------------------------------------------------------
//
// PyTorch adds up each channel in float64, one number after the other, the mean first and then
// the squares of the float32 distances from the mean rounded to float32. Float64 has bits enough
// that the order is not seen in the float32 that comes out, so here several sums run side by
// side (in principle, one answer in many millions could round the other way).
//
// With one number to a sample and channel (L = 1: what BatchNorm1d gets from a linear layer) it
// is another matter: each of T threads adds up the rows it got in float32, and only those sums
// go into float64. T is an argument then: what PyTorch's get_num_threads would say.

.set C_BN_X, 0          // N, C, L
.set C_BN_Y, 8          // the answer, of the same shape (may be x)
.set C_BN_N, 16
.set C_BN_C, 24
.set C_BN_L, 32         // how many numbers of a channel lie together: the product of the rest
.set C_BN_W, 40         // the weights, or 0
.set C_BN_B, 48         // the bias, or 0
.set C_BN_RM, 56        // the running mean and variance, or 0 both: training moves them
.set C_BN_RV, 64
.set C_BN_MOM, 72       // momentum, a float64
.set C_BN_EPS, 80       // a float64
.set C_BN_TRAIN, 88     // 1: from the batch. 0: from the running statistics
.set C_BN_MEAN, 96      // C numbers each: the mean and 1 / deviation the answer was made with.
.set C_BN_INV, 104      // (the way back needs them after training)
.set C_BN_T, 112        // PyTorch's threads
.set C_BN_GY, 120       // on the way back: the gradient of the answer,
.set C_BN_GX, 128       // and where those of x, the weights and the bias go, or 0
.set C_BN_GW, 136
.set C_BN_GB, 144
.set C_BN_ARGS, 152

// the first 1 to 3 (in w-register k) numbers at `from` as a vector, zeros after them
.macro C_LOAD_PART r, from, k
    tbnz \k, #1, 77f
    ldr s\r, [\from]
    b 78f
77: ldr d\r, [\from]
    tbz \k, #0, 78f
    add x17, \from, #8
    ld1 {v\r\().s}[2], [x17]
78:
.endm

// the lanes of vector r together, as PyTorch does it for a run of `many`: into s-r, through t
.macro C_ACROSS r, t, many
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

// When there are many numbers to a sample and channel, memory is quicker if it is read on and on:
// so a few channels that lie side by side are worked on together, sample after sample.
// How many channels, into x9, for x11 numbers each, of x10 channels
.macro C_TOGETHER
    mov x9, #16384                  // 64 KB or so in a row, 16 channels at most,
    udiv x9, x9, x11
    add x12, x10, #7                // and 8 parts of all, if there are so many
    lsr x12, x12, #3
    cmp x9, x12
    csel x9, x9, x12, lo
    mov x12, #16
    cmp x9, x12
    csel x9, x9, x12, lo
    cmp x9, #1
    csinc x9, x9, xzr, hi
.endm
// the item x1 of those: channels from x20 on, x25 of them
.macro C_TOGETHER_ITEM
    ldr x10, [x19, #C_BN_C]
    ldr x11, [x19, #C_BN_L]
    C_TOGETHER
    mul x20, x1, x9
    sub x25, x10, x20
    cmp x25, x9
    csel x25, x25, x9, lo
.endm

// pk_c_batch_norm
    C_ENTER batch_norm
    C_SAVE
    mov x19, x0
    ldp x9, x10, [x19, #C_BN_N]
    ldr x11, [x19, #C_BN_L]
    mul x9, x9, x11
    mul x9, x9, x10
    cbz x9, 9f
    cmp x11, #1
    b.eq 2f
    mov x2, x10                     // items: channels
    mov x3, #320
    mov x13, x9
    C_THREADS x4, x13, 0xa000
    adr x0, l_c_bn_channel
    lsr x9, x11, #10
    cbz x9, 1f
    ldr x10, [x19, #C_BN_C]
    C_TOGETHER
    add x2, x2, x9
    sub x2, x2, #1
    udiv x2, x2, x9
    adr x0, l_c_bn_together
1:
    mov x1, x19
    bl l_c_team
9:  C_DONE
2:  adr x0, l_c_bn_rows
    bl l_c_columns
    C_DONE

// what a channel (x20) of the arguments (x19) is multiplied with and moved by, into s2 and s3. In
// training from its mean in s0 and its sum of squares in s1, which also go to the running
// statistics
    .p2align 4
l_c_bn_channel_by:
    fmov s16, #1.0
    fmov d17, #1.0
    ldr d18, [x19, #C_BN_EPS]
    ldp x13, x14, [x19, #C_BN_RM]
    ldr x9, [x19, #C_BN_TRAIN]
    cbz x9, 2f
    ldr x9, [x19, #C_BN_N]
    ldr x10, [x19, #C_BN_L]
    mul x9, x9, x10
    scvtf s4, x9
    fdiv s4, s1, s4                 // the variance, for the answer over the count
    fcvt d4, s4
    fadd d4, d4, d18
    fsqrt d4, d4
    fdiv d4, d17, d4
    fcvt s2, d4
    cbz x13, 3f
    sub x9, x9, #1                  // and for the running one over one less
    scvtf s5, x9
    fdiv s5, s1, s5
    ldr d6, [x19, #C_BN_MOM]
    fsub d7, d17, d6
    fcvt s6, d6
    fcvt s7, d7
    ldr s19, [x13, x20, lsl #2]
    fmul s19, s7, s19
    fmadd s19, s6, s0, s19
    str s19, [x13, x20, lsl #2]
    ldr s19, [x14, x20, lsl #2]
    fmul s19, s7, s19
    fmadd s19, s6, s5, s19
    str s19, [x14, x20, lsl #2]
    b 3f
2:  ldr s0, [x13, x20, lsl #2]
    ldr s2, [x14, x20, lsl #2]
    fcvt s18, d18
    fadd s2, s2, s18
    fsqrt s2, s2
    fdiv s2, s16, s2
3:  ldp x13, x14, [x19, #C_BN_MEAN]
    cbz x13, 4f
    str s0, [x13, x20, lsl #2]
    str s2, [x14, x20, lsl #2]
4:  ldp x13, x14, [x19, #C_BN_W]
    cbz x13, 5f
    ldr s4, [x13, x20, lsl #2]
    fmul s2, s2, s4
5:  fnmul s3, s0, s2
    cbz x14, 6f
    ldr s4, [x14, x20, lsl #2]
    fmsub s3, s0, s2, s4
6:  ret

// onto v0-v7 (float64), the sum of x21 numbers at x14, or of the squares of their distances from v30
.macro C_RUN_SUM squares
    subs x15, x21, #16
    b.lo 73f
    .p2align 4
72: ldp q16, q18, [x14], #32
    ldp q20, q22, [x14], #32
.if \squares
    fsub v16.4s, v16.4s, v30.4s
    fsub v18.4s, v18.4s, v30.4s
    fsub v20.4s, v20.4s, v30.4s
    fsub v22.4s, v22.4s, v30.4s
    fmul v16.4s, v16.4s, v16.4s
    fmul v18.4s, v18.4s, v18.4s
    fmul v20.4s, v20.4s, v20.4s
    fmul v22.4s, v22.4s, v22.4s
.endif
    fcvtl2 v17.2d, v16.4s
    fcvtl v16.2d, v16.2s
    fcvtl2 v19.2d, v18.4s
    fcvtl v18.2d, v18.2s
    fcvtl2 v21.2d, v20.4s
    fcvtl v20.2d, v20.2s
    fcvtl2 v23.2d, v22.4s
    fcvtl v22.2d, v22.2s
    fadd v0.2d, v0.2d, v16.2d
    fadd v1.2d, v1.2d, v17.2d
    fadd v2.2d, v2.2d, v18.2d
    fadd v3.2d, v3.2d, v19.2d
    fadd v4.2d, v4.2d, v20.2d
    fadd v5.2d, v5.2d, v21.2d
    fadd v6.2d, v6.2d, v22.2d
    fadd v7.2d, v7.2d, v23.2d
    subs x15, x15, #16
    b.hs 72b
73: adds x15, x15, #16
    b.eq 76f
74: subs x15, x15, #4
    b.lo 75f
    ldr q16, [x14], #16
.if \squares
    fsub v16.4s, v16.4s, v30.4s
    fmul v16.4s, v16.4s, v16.4s
.endif
    fcvtl2 v17.2d, v16.4s
    fcvtl v16.2d, v16.2s
    fadd v0.2d, v0.2d, v16.2d
    fadd v1.2d, v1.2d, v17.2d
    b.ne 74b
    b 76f
75: add x15, x15, #4
751: ldr s16, [x14], #4
.if \squares
    fsub s16, s16, s30
    fmul s16, s16, s16
.endif
    fcvt d16, s16
    fadd v2.2d, v2.2d, v16.2d
    subs x15, x15, #1
    b.ne 751b
76:
.endm
.macro C_RUN_ZERO
    movi v0.2d, #0
    movi v1.2d, #0
    movi v2.2d, #0
    movi v3.2d, #0
    movi v4.2d, #0
    movi v5.2d, #0
    movi v6.2d, #0
    movi v7.2d, #0
.endm
.macro C_RUN_ALL                    // together, into d0
    fadd v0.2d, v0.2d, v1.2d
    fadd v2.2d, v2.2d, v3.2d
    fadd v4.2d, v4.2d, v5.2d
    fadd v6.2d, v6.2d, v7.2d
    fadd v0.2d, v0.2d, v2.2d
    fadd v4.2d, v4.2d, v6.2d
    fadd v0.2d, v0.2d, v4.2d
    faddp d0, v0.2d
.endm
// x21 numbers at x13 times v30 plus v31, to x14; both move on
.macro C_RUN_OUT big
    subs x15, x21, #16
    b.lo 73f
    .p2align 4
72: ldp q0, q1, [x13], #32
    ldp q2, q3, [x13], #32
    fmul v0.4s, v0.4s, v30.4s
    fmul v1.4s, v1.4s, v30.4s
    fmul v2.4s, v2.4s, v30.4s
    fmul v3.4s, v3.4s, v30.4s
    fadd v0.4s, v0.4s, v31.4s
    fadd v1.4s, v1.4s, v31.4s
    fadd v2.4s, v2.4s, v31.4s
    fadd v3.4s, v3.4s, v31.4s
.if \big                            // past the cache
    stnp q0, q1, [x14]
    stnp q2, q3, [x14, #32]
    add x14, x14, #64
.else
    stp q0, q1, [x14], #32
    stp q2, q3, [x14], #32
.endif
    subs x15, x15, #16
    b.hs 72b
73: adds x15, x15, #16
    b.eq 76f
74: subs x15, x15, #4
    b.lo 75f
    ldr q0, [x13], #16
    fmul v0.4s, v0.4s, v30.4s
    fadd v0.4s, v0.4s, v31.4s
    str q0, [x14], #16
    b.ne 74b
    b 76f
75: add x15, x15, #4
751: ldr s0, [x13], #4
    fmul s0, s0, s30
    fadd s0, s0, s31
    str s0, [x14], #4
    subs x15, x15, #1
    b.ne 751b
76:
.endm

// where channel x20 of sample 0 is: in x (x22) and in y (x23); x21 numbers each, x24 bytes on to the
// next sample
.macro C_BN_WHERE
    ldp x9, x10, [x19, #C_BN_X]
    ldr x21, [x19, #C_BN_L]
    mul x11, x20, x21
    add x22, x9, x11, lsl #2
    add x23, x10, x11, lsl #2
    ldr x11, [x19, #C_BN_C]
    mul x11, x11, x21
    lsl x24, x11, #2
.endm

// one channel: its mean, its squares, its answers
    .p2align 4
l_c_bn_channel:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x19, x0
    mov x20, x1
    C_BN_WHERE
    ldr x9, [x19, #C_BN_TRAIN]
    cbz x9, 3f
    ldr x12, [x19, #C_BN_N]
    mov x13, x22
    C_RUN_ZERO
1:  mov x14, x13
    C_RUN_SUM 0
    add x13, x13, x24
    subs x12, x12, #1
    b.ne 1b
    C_RUN_ALL
    ldr x12, [x19, #C_BN_N]
    mul x9, x12, x21
    scvtf d1, x9
    fdiv d0, d0, d1
    fcvt s31, d0                    // the mean
    dup v30.4s, v31.s[0]
    mov x13, x22
    C_RUN_ZERO
2:  mov x14, x13
    C_RUN_SUM 1
    add x13, x13, x24
    subs x12, x12, #1
    b.ne 2b
    C_RUN_ALL
    fcvt s1, d0
    fmov s0, s31
3:  bl l_c_bn_channel_by
    dup v30.4s, v2.s[0]
    dup v31.4s, v3.s[0]
    ldr x12, [x19, #C_BN_N]
    ldr x9, [x19, #C_BN_C]
    mul x9, x9, x12
    mul x9, x9, x21
    lsr x9, x9, #18
4:  mov x13, x22                    // x * scale + shift
    mov x14, x23
    cbnz x9, 41f
    C_RUN_OUT 0
    b 42f
41: C_RUN_OUT 1
42:
    add x22, x22, x24
    add x23, x23, x24
    subs x12, x12, #1
    b.ne 4b
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

    .p2align 4
l_c_bn_together:
    C_SAVE
    mov x26, x2                     // the sums; at 128: the means; at 192 and 256: times and plus
    mov x19, x0
    C_TOGETHER_ITEM
    C_BN_WHERE
    ldr x9, [x19, #C_BN_TRAIN]
    cbz x9, 5f
    mov x27, #0                     // first the sums, then the squares
1:  stp xzr, xzr, [x26]
    stp xzr, xzr, [x26, #16]
    stp xzr, xzr, [x26, #32]
    stp xzr, xzr, [x26, #48]
    stp xzr, xzr, [x26, #64]
    stp xzr, xzr, [x26, #80]
    stp xzr, xzr, [x26, #96]
    stp xzr, xzr, [x26, #112]
    mov x13, x22
    ldr x12, [x19, #C_BN_N]
2:  mov x14, x13
    mov x16, #0
    add x17, x26, #128
3:  C_RUN_ZERO
    cbnz x27, 31f
    C_RUN_SUM 0
    b 32f
31: ld1r {v30.4s}, [x17], #4
    C_RUN_SUM 1
32: C_RUN_ALL
    ldr d1, [x26, x16, lsl #3]
    fadd d0, d0, d1
    str d0, [x26, x16, lsl #3]
    add x16, x16, #1
    cmp x16, x25
    b.ne 3b
    add x13, x13, x24
    subs x12, x12, #1
    b.ne 2b
    cbnz x27, 5f
    ldr x12, [x19, #C_BN_N]
    mul x9, x12, x21
    scvtf d1, x9
    add x17, x26, #128
    mov x16, #0
4:  ldr d0, [x26, x16, lsl #3]
    fdiv d0, d0, d1
    fcvt s0, d0
    str s0, [x17, x16, lsl #2]
    add x16, x16, #1
    cmp x16, x25
    b.ne 4b
    mov x27, #1
    b 1b
5:  mov x28, #0
    add x27, x26, #128
6:  ldr d1, [x26, x28, lsl #3]
    fcvt s1, d1
    ldr s0, [x27, x28, lsl #2]
    bl l_c_bn_channel_by
    add x9, x27, x28, lsl #2
    str s2, [x9, #64]
    str s3, [x9, #128]
    add x20, x20, #1
    add x28, x28, #1
    cmp x28, x25
    b.ne 6b
    ldr x12, [x19, #C_BN_N]
7:  mov x13, x22
    mov x14, x23
    add x16, x26, #192
    mov x17, x25
8:  add x9, x16, #64
    ld1r {v31.4s}, [x9]
    ld1r {v30.4s}, [x16], #4
    C_RUN_OUT 1
    subs x17, x17, #1
    b.ne 8b
    add x22, x22, x24
    add x23, x23, x24
    subs x12, x12, #1
    b.ne 7b
    C_DONE

// The sums down a run of columns, PyTorch's way with threads: every x7 rows of x5 have sums of
// their own, in float32, and those go into float64. Four rows are taken at a time.
// l_c_down_<what>(x0 where the sums go, x1 room for as many float32, x2 the means, x4 the first row of
// x, x8 that of the gradient, x5 rows, x6 bytes from row to row, x21 columns). What is added up:
// plain: x; squares: (x - mean) squared; products: (x - mean) * gradient. Uses x3, x9-x17
.macro C_DOWN_TWO WHAT, px, pg
    ldp q2, q3, [\px], #32
.if \WHAT
    fsub v2.4s, v2.4s, v30.4s
    fsub v3.4s, v3.4s, v31.4s
.endif
.if \WHAT == 1
    fmul v2.4s, v2.4s, v2.4s
    fmul v3.4s, v3.4s, v3.4s
.endif
.if \WHAT == 2
    ldp q4, q5, [\pg], #32
    fmul v2.4s, v2.4s, v4.4s
    fmul v3.4s, v3.4s, v5.4s
.endif
    fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
.endm
.macro C_DOWN_ONE WHAT, px, pg
    ldr s2, [\px], #4
.if \WHAT
    fsub s2, s2, s30
.endif
.if \WHAT == 1
    fmul s2, s2, s2
.endif
.if \WHAT == 2
    ldr s4, [\pg], #4
    fmul s2, s2, s4
.endif
    fadd s0, s0, s2
.endm
.macro C_DOWN_ROWS WHAT, ROWS
    mov x17, x1
    mov x3, x2
    subs x26, x21, #8
    b.lo 83f
82: ldp q0, q1, [x17]
.if \WHAT
    ldp q30, q31, [x3], #32
.endif
    C_DOWN_TWO \WHAT, x9, x13
.if \ROWS == 4
    C_DOWN_TWO \WHAT, x10, x14
    C_DOWN_TWO \WHAT, x11, x15
    C_DOWN_TWO \WHAT, x12, x16
.endif
    stp q0, q1, [x17], #32
    subs x26, x26, #8
    b.hs 82b
83: adds x26, x26, #8
    b.eq 85f
84: ldr s0, [x17]
.if \WHAT
    ldr s30, [x3], #4
.endif
    C_DOWN_ONE \WHAT, x9, x13
.if \ROWS == 4
    C_DOWN_ONE \WHAT, x10, x14
    C_DOWN_ONE \WHAT, x11, x15
    C_DOWN_ONE \WHAT, x12, x16
.endif
    str s0, [x17], #4
    subs x26, x26, #1
    b.ne 84b
85:
.endm
.macro C_DOWN name, WHAT
    .p2align 4
l_c_down_\name:
    stp x22, x23, [sp, #-48]!
    stp x24, x25, [sp, #16]
    str x26, [sp, #32]
    movi v7.2d, #0
    mov x9, x0
    mov x10, x21
1:  str d7, [x9], #8
    subs x10, x10, #1
    b.ne 1b
    mov x22, x5
    mov x24, x4
    mov x25, x8
2:  cmp x22, x7                     // the rows of a thread
    csel x23, x22, x7, lo
    sub x22, x22, x23
    mov x9, x1
    mov x10, x21
3:  str s7, [x9], #4
    subs x10, x10, #1
    b.ne 3b
4:  subs x23, x23, #4
    b.lo 5f
    mov x9, x24
    add x10, x9, x6
    add x11, x10, x6
    add x12, x11, x6
    add x24, x12, x6
    mov x13, x25
    add x14, x13, x6
    add x15, x14, x6
    add x16, x15, x6
    add x25, x16, x6
    C_DOWN_ROWS \WHAT, 4
    b 4b
5:  adds x23, x23, #4
    b.eq 7f
6:  mov x9, x24
    add x24, x24, x6
    mov x13, x25
    add x25, x25, x6
    C_DOWN_ROWS \WHAT, 1
    subs x23, x23, #1
    b.ne 6b
7:  mov x9, x1                      // into float64
    mov x10, x0
    mov x11, x21
8:  subs x11, x11, #4
    b.lo 9f
    ldr q0, [x9], #16
    ldp q2, q3, [x10]
    fcvtl v1.2d, v0.2s
    fcvtl2 v0.2d, v0.4s
    fadd v2.2d, v2.2d, v1.2d
    fadd v3.2d, v3.2d, v0.2d
    stp q2, q3, [x10], #32
    b 8b
9:  adds x11, x11, #4
    b.eq 11f
10: ldr s0, [x9], #4
    ldr d2, [x10]
    fcvt d0, s0
    fadd d2, d2, d0
    str d2, [x10], #8
    subs x11, x11, #1
    b.ne 10b
11: cbnz x22, 2b
    ldr x26, [sp, #32]
    ldp x24, x25, [sp, #16]
    ldp x22, x23, [sp], #48
    ret
.endm
    C_DOWN plain, 0
    C_DOWN squares, 1
    C_DOWN products, 2

// how many rows a thread gets, into x7, of x5 rows and x9 threads
.macro C_SHARE
    cmp x9, #1
    csinc x9, x9, xzr, hi
    cmp x9, x5
    csel x9, x9, x5, lo
    add x7, x5, x9
    sub x7, x7, #1
    udiv x7, x7, x9
.endm

// hands the columns to the threads: the item function in x0, the arguments in x19 (N, C at 16 and 24)
    .p2align 4
l_c_columns:
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    ldp x9, x10, [x19, #C_BN_N]
    mul x9, x9, x10
    mov x2, #1
    C_THREADS x4, x9, 0xc000
    cmp x10, #256
    csinc x4, x4, xzr, hs
    stp x19, x4, [sp, #16]          // each thread one part of the columns
    mov x2, x4
    add x3, x10, #16
    lsl x3, x3, #5                  // room for 8 numbers a column
    add x1, sp, #16
    bl l_c_team
    ldp x29, x30, [sp], #32
    ret
// an item's columns: the arguments into x19, from x20 on x21 columns
.macro C_COLUMNS
    ldp x19, x10, [x0]
    ldr x9, [x19, #C_BN_C]
    mul x20, x9, x1
    add x21, x20, x9
    udiv x20, x20, x10
    udiv x21, x21, x10
    and x20, x20, #-16
    add x1, x1, #1
    cmp x1, x10
    csel x21, x9, x21, hs
    and x11, x21, #-16
    csel x21, x21, x11, hs
    sub x21, x21, x20
.endm

// one number to a sample and channel: some of the channels
    .p2align 4
l_c_bn_rows:
    C_SAVE
    mov x22, x2                     // the sums; then float32: the means, the squares, what each
    C_COLUMNS                       // channel is multiplied with and what it is moved by
    cbz x21, 9f
    lsl x23, x21, #2
    ldp x4, x10, [x19, #C_BN_X]
    add x4, x4, x20, lsl #2
    add x24, x10, x20, lsl #2
    ldp x5, x6, [x19, #C_BN_N]
    lsl x6, x6, #2
    ldr x9, [x19, #C_BN_T]
    cmp x5, x9                      // as many threads as rows or more: PyTorch takes one
    csinc x9, x9, xzr, hi
    C_SHARE
    ldr x9, [x19, #C_BN_TRAIN]
    cbz x9, 4f
    mov x0, x22
    add x1, x22, x21, lsl #3
    bl l_c_down_plain
    scvtf d3, x5
    mov x9, x22
    add x2, x22, x21, lsl #3
    mov x10, x2
    mov x11, x21
1:  ldr d0, [x9], #8
    fdiv d0, d0, d3
    fcvt s0, d0
    str s0, [x10], #4
    subs x11, x11, #1
    b.ne 1b
    mov x0, x22
    add x1, x2, x23
    bl l_c_down_squares
    mov x9, x22
    add x10, x22, x21, lsl #3
    add x10, x10, x23
    mov x11, x21
2:  ldr d0, [x9], #8
    fcvt s0, d0
    str s0, [x10], #4
    subs x11, x11, #1
    b.ne 2b
4:  mov x25, x4
    mov x26, x5
    mov x27, x6
    add x28, x22, x21, lsl #3
5:  ldr s0, [x28]
    ldr s1, [x28, x23]
    bl l_c_bn_channel_by
    add x9, x28, x23, lsl #1
    str s2, [x9]
    str s3, [x9, x23]
    add x28, x28, #4
    add x20, x20, #1
    add x9, x22, x21, lsl #3
    add x9, x9, x23
    cmp x28, x9
    b.ne 5b
    add x22, x28, x23               // and x * scale + shift
6:  mov x9, x22
    add x10, x22, x23
    mov x12, x25
    mov x13, x24
    subs x11, x21, #8
    b.lo 73f
7:  ldp q0, q1, [x12], #32
    ldp q2, q3, [x9], #32
    ldp q4, q5, [x10], #32
    fmul v0.4s, v0.4s, v2.4s
    fmul v1.4s, v1.4s, v3.4s
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    stp q0, q1, [x13], #32
    subs x11, x11, #8
    b.hs 7b
73: adds x11, x11, #8
    b.eq 8f
71: ldr s0, [x12], #4
    ldr s2, [x9], #4
    ldr s4, [x10], #4
    fmul s0, s0, s2
    fadd s0, s0, s4
    str s0, [x13], #4
    subs x11, x11, #1
    b.ne 71b
8:  add x25, x25, x27
    add x24, x24, x27
    subs x26, x26, #1
    b.ne 6b
9:  C_DONE

// ---- the way back through a batch norm ----------------------------------------------------------------
//
// In training, with D the sum of (x - mean) * g over a channel and G the sum of g:
//     gweight = D / deviation      gbias = G
//     gx = (g - G / n - (x - mean) * (D / deviation / deviation / n)) / deviation * weight
// and from the running statistics just g / deviation * weight. PyTorch adds each sample's
// numbers up in four float32 lanes, and the samples' sums in float64. Every lane waits for the
// step before, so four samples go side by side.

// pk_c_batch_norm_back
    C_ENTER batch_norm_back
    C_SAVE
    mov x19, x0
    ldp x9, x10, [x19, #C_BN_N]
    ldr x11, [x19, #C_BN_L]
    mul x9, x9, x11
    mul x9, x9, x10
    cbz x9, 9f
    cmp x11, #1
    b.eq 2f
    mov x2, x10
    mov x3, #768
    mov x13, x9
    C_THREADS x4, x13, 0xa000
    adr x0, l_c_bnb_channels
    lsr x9, x11, #10
    cbz x9, 1f
    ldr x10, [x19, #C_BN_C]
    C_TOGETHER
    add x2, x2, x9
    sub x2, x2, #1
    udiv x2, x2, x9
1:
    mov x1, x19
    bl l_c_team
9:  C_DONE
2:  adr x0, l_c_bnb_rows
    bl l_c_columns
    C_DONE

// the sums of \W samples (4 or 1) side by side: x13 and x14 -> the numbers and the gradients, x24
// bytes from sample to sample, x21 numbers each; onto d10 and d11. The mean is in v12
.macro C_BNB_SUMS W
    mov x0, x13
    mov x4, x14
.if \W == 4
    add x1, x0, x24
    add x2, x1, x24
    add x3, x2, x24
    add x5, x4, x24
    add x6, x5, x24
    add x7, x6, x24
.endif
    movi v0.4s, #0x80, lsl #24    // from -0
    movi v1.4s, #0x80, lsl #24
    movi v2.4s, #0x80, lsl #24
    movi v3.4s, #0x80, lsl #24
    movi v4.4s, #0x80, lsl #24
    movi v5.4s, #0x80, lsl #24
    movi v6.4s, #0x80, lsl #24
    movi v7.4s, #0x80, lsl #24
    lsr x15, x21, #2
    cbz x15, 82f
81:
    ldr q16, [x0], #16
    ldr q20, [x4], #16
.if \W == 4
    ldr q17, [x1], #16
    ldr q18, [x2], #16
    ldr q19, [x3], #16
    ldr q21, [x5], #16
    ldr q22, [x6], #16
    ldr q23, [x7], #16
.endif
    C_BNB_STEP 0, 4, 16, 20
.if \W == 4
    C_BNB_STEP 1, 5, 17, 21
    C_BNB_STEP 2, 6, 18, 22
    C_BNB_STEP 3, 7, 19, 23
.endif
    subs x15, x15, #1
    b.ne 81b
82: ands x15, x21, #3
    b.eq 83f
    C_BNB_REST x0, x4, 0, 4
.if \W == 4
    C_BNB_REST x1, x5, 1, 5
    C_BNB_REST x2, x6, 2, 6
    C_BNB_REST x3, x7, 3, 7
.endif
83: C_BNB_END 0, 4
.if \W == 4
    C_BNB_END 1, 5
    C_BNB_END 2, 6
    C_BNB_END 3, 7
.endif
.endm
.macro C_BNB_STEP s, d, x, g
    fsub v\x\().4s, v\x\().4s, v12.4s
    fadd v\s\().4s, v\s\().4s, v\g\().4s
    fmul v\x\().4s, v\x\().4s, v\g\().4s
    fadd v\d\().4s, v\d\().4s, v\x\().4s
.endm
.macro C_BNB_REST px, pg, s, d      // the last 1 to 3: the other lanes stay
    C_LOAD_PART 16, \px, w15
    C_LOAD_PART 20, \pg, w15
    fsub v16.4s, v16.4s, v12.4s
    fmul v16.4s, v16.4s, v20.4s
    fadd v20.4s, v\s\().4s, v20.4s
    fadd v16.4s, v\d\().4s, v16.4s
    bit v\s\().16b, v20.16b, v13.16b
    bit v\d\().16b, v16.16b, v13.16b
.endm
.macro C_BNB_END s, d
    C_ACROSS \s, 24, x21
    C_ACROSS \d, 24, x21
    fcvt d\s, s\s
    fcvt d\d, s\d
    fadd d10, d10, d\s
    fadd d11, d11, d\d
.endm

// what the way back needs of channel x9: the mean in v12 and 1 / deviation in v14
.macro C_BNB_MOMENTS
    ldr x10, [x19, #C_BN_TRAIN]
    cbz x10, 71f
    ldp x10, x11, [x19, #C_BN_MEAN]
    ldr s12, [x10, x9, lsl #2]
    ldr s14, [x11, x9, lsl #2]
    b 72f
71: ldp x10, x11, [x19, #C_BN_RM]
    ldr s12, [x10, x9, lsl #2]
    ldr s14, [x11, x9, lsl #2]
    ldr d0, [x19, #C_BN_EPS]
    fcvt d14, s14
    fadd d14, d14, d0
    fsqrt d14, d14
    fmov d0, #1.0
    fdiv d14, d0, d14
    fcvt s14, d14
72: dup v12.4s, v12.s[0]
    dup v14.4s, v14.s[0]
.endm
// x21 numbers of gx at x15, from x at x13 and the gradient at x14, which move on. v12 the mean,
// v30 D / deviation / deviation / n, v31 G / n, v14 1 / deviation, v15 the weight
.macro C_BNB_OUT
    subs x17, x21, #16
    b.lo 73f
    .p2align 4
72: ldp q0, q1, [x13], #32
    ldp q2, q3, [x13], #32
    ldp q4, q5, [x14], #32
    ldp q6, q7, [x14], #32
    fsub v0.4s, v0.4s, v12.4s
    fsub v1.4s, v1.4s, v12.4s
    fsub v2.4s, v2.4s, v12.4s
    fsub v3.4s, v3.4s, v12.4s
    fsub v4.4s, v4.4s, v31.4s
    fsub v5.4s, v5.4s, v31.4s
    fsub v6.4s, v6.4s, v31.4s
    fsub v7.4s, v7.4s, v31.4s
    fmul v0.4s, v0.4s, v30.4s
    fmul v1.4s, v1.4s, v30.4s
    fmul v2.4s, v2.4s, v30.4s
    fmul v3.4s, v3.4s, v30.4s
    fsub v0.4s, v4.4s, v0.4s
    fsub v1.4s, v5.4s, v1.4s
    fsub v2.4s, v6.4s, v2.4s
    fsub v3.4s, v7.4s, v3.4s
    fmul v0.4s, v0.4s, v14.4s
    fmul v1.4s, v1.4s, v14.4s
    fmul v2.4s, v2.4s, v14.4s
    fmul v3.4s, v3.4s, v14.4s
    fmul v0.4s, v0.4s, v15.4s
    fmul v1.4s, v1.4s, v15.4s
    fmul v2.4s, v2.4s, v15.4s
    fmul v3.4s, v3.4s, v15.4s
    stnp q0, q1, [x15]
    stnp q2, q3, [x15, #32]
    add x15, x15, #64
    subs x17, x17, #16
    b.hs 72b
73: adds x17, x17, #16
    b.eq 75f
74: ldr s0, [x13], #4
    ldr s4, [x14], #4
    fsub s0, s0, s12
    fsub s4, s4, s31
    fmul s0, s0, s30
    fsub s0, s4, s0
    fmul s0, s0, s14
    fmul s0, s0, s15
    str s0, [x15], #4
    subs x17, x17, #1
    b.ne 74b
75:
.endm
// the same from the running statistics
.macro C_BNB_OUT_FIXED
    subs x17, x21, #8
    b.lo 73f
72: ldp q0, q1, [x14], #32
    fmul v0.4s, v0.4s, v14.4s
    fmul v1.4s, v1.4s, v14.4s
    fmul v0.4s, v0.4s, v15.4s
    fmul v1.4s, v1.4s, v15.4s
    stp q0, q1, [x15], #32
    subs x17, x17, #8
    b.hs 72b
73: adds x17, x17, #8
    b.eq 75f
74: ldr s0, [x14], #4
    fmul s0, s0, s14
    fmul s0, s0, s15
    str s0, [x15], #4
    subs x17, x17, #1
    b.ne 74b
75:
.endm

// some channels that lie side by side, or one: sample after sample, so that memory is read on and on
    .p2align 4
l_c_bnb_channels:
    C_SAVE
    sub sp, sp, #16
    mov x26, x2                     // for each channel, 48 bytes: G and D, then what C_BNB_OUT needs
    mov x19, x0
    ldr x9, [x19, #C_BN_L]
    lsr x9, x9, #10
    mov x20, x1
    mov x25, #1
    cbz x9, 1f
    C_TOGETHER_ITEM
1:  ldr x21, [x19, #C_BN_L]
    mul x11, x20, x21
    ldr x9, [x19, #C_BN_X]
    add x22, x9, x11, lsl #2
    ldp x9, x10, [x19, #C_BN_GY]
    add x23, x9, x11, lsl #2
    add x27, x10, x11, lsl #2
    cmp x10, #0
    csel x27, xzr, x27, eq
    ldr x11, [x19, #C_BN_C]
    mul x11, x11, x21
    lsl x24, x11, #2
    adrp x9, l_c_mask@PAGE
    add x9, x9, l_c_mask@PAGEOFF
    and x10, x21, #3
    add x9, x9, #64
    sub x9, x9, x10, lsl #2
    ldr q13, [x9]
    mov x12, #0
    mov x28, x26
2:  add x9, x20, x12
    C_BNB_MOMENTS
    stp xzr, xzr, [x28], #16
    str s12, [x28]
    str s14, [x28, #4]
    fmov s0, #1.0
    ldr x10, [x19, #C_BN_W]
    cbz x10, 21f
    ldr s0, [x10, x9, lsl #2]
21: str s0, [x28, #8]
    add x28, x28, #32
    add x12, x12, #1
    cmp x12, x25
    b.ne 2b
    ldr x9, [x19, #C_BN_TRAIN]
    ldp x10, x11, [x19, #C_BN_GW]
    orr x9, x9, x10
    orr x9, x9, x11
    cbz x9, 6f
    mov x13, x22
    mov x14, x23
    ldr x16, [x19, #C_BN_N]
3:  subs x16, x16, #4
    b.lo 4f
    mov x28, x26
    mov x12, x25
31: ldp d10, d11, [x28]
    add x9, x28, #16
    ld1r {v12.4s}, [x9]
    C_BNB_SUMS 4
    stp d10, d11, [x28], #48
    add x13, x13, x21, lsl #2
    add x14, x14, x21, lsl #2
    subs x12, x12, #1
    b.ne 31b
    mul x9, x25, x21
    sub x13, x13, x9, lsl #2
    sub x14, x14, x9, lsl #2
    add x13, x13, x24, lsl #2
    add x14, x14, x24, lsl #2
    b 3b
4:  adds x16, x16, #4
    b.eq 6f
5:  mov x28, x26
    mov x12, x25
51: ldp d10, d11, [x28]
    add x9, x28, #16
    ld1r {v12.4s}, [x9]
    C_BNB_SUMS 1
    stp d10, d11, [x28], #48
    add x13, x13, x21, lsl #2
    add x14, x14, x21, lsl #2
    subs x12, x12, #1
    b.ne 51b
    mul x9, x25, x21
    sub x13, x13, x9, lsl #2
    sub x14, x14, x9, lsl #2
    add x13, x13, x24
    add x14, x14, x24
    subs x16, x16, #1
    b.ne 5b
6:  ldp x10, x11, [x19, #C_BN_GW]
    ldr x16, [x19, #C_BN_N]
    mul x9, x16, x21
    scvtf s7, x9
    scvtf d6, x9
    mov x28, x26
    mov x12, x25
61: ldp d10, d11, [x28]
    ldr s14, [x28, #20]
    cbz x10, 62f
    fcvt d0, s14
    fmul d0, d11, d0
    fcvt s0, d0
    str s0, [x10, x20, lsl #2]
62: cbz x11, 63f
    fcvt s0, d10
    str s0, [x11, x20, lsl #2]
63: fcvt s0, d11
    fmul s0, s0, s14
    fmul s0, s0, s14
    fdiv s0, s0, s7
    fdiv d1, d10, d6
    fcvt s1, d1
    stp s0, s1, [x28, #28]
    add x28, x28, #48
    add x20, x20, #1
    subs x12, x12, #1
    b.ne 61b
    cbz x27, 99f
7:  mov x13, x22
    mov x14, x23
    mov x15, x27
    mov x28, x26
    mov x12, x25
71: add x9, x28, #16
    ld1r {v12.4s}, [x9], #4
    ld1r {v14.4s}, [x9], #4
    ld1r {v15.4s}, [x9], #4
    ld1r {v30.4s}, [x9], #4
    ld1r {v31.4s}, [x9]
    ldr x9, [x19, #C_BN_TRAIN]
    cbz x9, 80f
    C_BNB_OUT
    b 81f
80: C_BNB_OUT_FIXED
81: add x28, x28, #48
    subs x12, x12, #1
    b.ne 71b
    add x22, x22, x24
    add x23, x23, x24
    add x27, x27, x24
    subs x16, x16, #1
    b.ne 7b
99: C_DONE

// one number to a sample and channel: some of the channels
.macro C_BNB_ROW W                  // \W numbers (8 or 1) of a row of gx
.if \W == 8
    ldp q0, q1, [x9], #32
    ldp q2, q3, [x10], #32
    ldp q4, q5, [x11], #32          // the mean,
    ldp q6, q7, [x12], #32          // D / deviation / deviation / n,
    ldp q16, q17, [x13], #32        // G / n,
    ldp q18, q19, [x14], #32        // 1 / deviation
    ldp q20, q21, [x15], #32        // and the weight
    C_BNB_ONE 0, 2, 4, 6, 16, 18, 20
    C_BNB_ONE 1, 3, 5, 7, 17, 19, 21
    stp q0, q1, [x16], #32
.else
    ldr s0, [x9], #4
    ldr s2, [x10], #4
    ldr s4, [x11], #4
    ldr s6, [x12], #4
    ldr s16, [x13], #4
    ldr s18, [x14], #4
    ldr s20, [x15], #4
    C_BNB_ONE 0, 2, 4, 6, 16, 18, 20
    str s0, [x16], #4
.endif
.endm
.macro C_BNB_ONE x, g, m, p, q, i, w
    fsub v\x\().4s, v\x\().4s, v\m\().4s
    fsub v\g\().4s, v\g\().4s, v\q\().4s
    fmul v\x\().4s, v\x\().4s, v\p\().4s
    fsub v\x\().4s, v\g\().4s, v\x\().4s
    fmul v\x\().4s, v\x\().4s, v\i\().4s
    fmul v\x\().4s, v\x\().4s, v\w\().4s
.endm
    .p2align 4
l_c_bnb_rows:
    C_SAVE
    mov x22, x2                     // the sums; then float32, for each channel: the mean, D and what
    C_COLUMNS                       // becomes of it, G, 1 / deviation, the weight
    cbz x21, 9f
    lsl x23, x21, #2
    ldp x5, x6, [x19, #C_BN_N]
    lsl x6, x6, #2
    ldr x9, [x19, #C_BN_T]
    C_SHARE
    add x24, x22, x21, lsl #3       // the means
    add x25, x24, x23, lsl #1       // G
    add x26, x25, x23               // 1 / deviation
    ldr x9, [x19, #C_BN_TRAIN]
    ldp x10, x11, [x19, #C_BN_MEAN]
    ldp x12, x13, [x19, #C_BN_RM]
    cmp x9, #0
    csel x10, x10, x12, ne
    csel x11, x11, x13, ne
    add x10, x10, x20, lsl #2
    add x11, x11, x20, lsl #2
    ldr x12, [x19, #C_BN_W]
    add x13, x12, x20, lsl #2
    cmp x12, #0
    csel x12, xzr, x13, eq
    ldr d3, [x19, #C_BN_EPS]
    fmov d4, #1.0
    fmov s5, #1.0
    mov x14, #0
1:  ldr s0, [x10], #4
    str s0, [x24, x14]
    ldr s1, [x11], #4
    cbnz x9, 11f
    fcvt d1, s1
    fadd d1, d1, d3
    fsqrt d1, d1
    fdiv d1, d4, d1
    fcvt s1, d1
11: str s1, [x26, x14]
    cbz x12, 12f
    ldr s5, [x12], #4
12: add x15, x26, x23
    str s5, [x15, x14]
    add x14, x14, #4
    cmp x14, x23
    b.ne 1b
    mov x0, x22
    mov x1, x25
    ldr x4, [x19, #C_BN_GY]
    add x4, x4, x20, lsl #2
    bl l_c_down_plain
    bl l_c_bnb_narrow
    mov x0, x22
    add x1, x24, x23
    mov x2, x24
    mov x8, x4
    ldr x4, [x19, #C_BN_X]
    add x4, x4, x20, lsl #2
    bl l_c_down_products
    bl l_c_bnb_narrow
    ldp x9, x10, [x19, #C_BN_GW]
    add x9, x9, x20, lsl #2
    add x10, x10, x20, lsl #2
    cmp x9, x20, lsl #2
    cset x11, ne
    cmp x10, x20, lsl #2
    cset x12, ne
    scvtf s7, x5
    ldr x13, [x19, #C_BN_TRAIN]
    movi d16, #0
    mov x14, #0
    add x15, x24, x23
2:  ldr s0, [x15, x14]              // D
    ldr s1, [x26, x14]
    ldr s2, [x25, x14]              // G
    fmul s0, s0, s1
    cbz x11, 21f
    str s0, [x9, x14]
21: cbz x12, 22f
    str s2, [x10, x14]
22: fmul s0, s0, s1
    fdiv s0, s0, s7
    fdiv s2, s2, s7
    str s0, [x15, x14]
    str s2, [x25, x14]
    add x14, x14, #4
    cmp x14, x23
    b.ne 2b
    ldr x28, [x19, #C_BN_GX]
    cbz x28, 9f
    add x28, x28, x20, lsl #2
    ldr x27, [x19, #C_BN_TRAIN]
3:  mov x10, x8                     // the rows of gx
    add x14, x26, #0
    add x15, x26, x23
    mov x16, x28
    cbz x27, 6f
    mov x9, x4
    mov x11, x24
    add x12, x24, x23
    mov x13, x25
    subs x17, x21, #8
    b.lo 5f
4:  C_BNB_ROW 8
    subs x17, x17, #8
    b.hs 4b
5:  adds x17, x17, #8
    b.eq 8f
51: C_BNB_ROW 1
    subs x17, x17, #1
    b.ne 51b
    b 8f
6:  mov x17, x21
61: ldr s0, [x10], #4
    ldr s1, [x14], #4
    ldr s2, [x15], #4
    fmul s0, s0, s1
    fmul s0, s0, s2
    str s0, [x16], #4
    subs x17, x17, #1
    b.ne 61b
8:  add x4, x4, x6
    add x8, x8, x6
    add x28, x28, x6
    subs x5, x5, #1
    b.ne 3b
9:  C_DONE

// the x21 sums at x0 as float32 at x1
    .p2align 4
l_c_bnb_narrow:
    mov x9, x0
    mov x10, x1
    mov x11, x21
1:  ldr d0, [x9], #8
    fcvt s0, d0
    str s0, [x10], #4
    subs x11, x11, #1
    b.ne 1b
    ret

// ---- pooling --------------------------------------------------------------------------------------------
//
// PyTorch goes over each window from left to right and down. The largest number is the first of
// equal ones (0 and -0 are equal), and if there are numbers that are not, the last of those.
// Here eight or four windows go side by side, if they are one step or two apart. So that those at
// the left and the right edge can go with them, a plane is copied first with room around it, if
// any window is over an edge.

.set C_P_X, 0           // x: N, C, H, W
.set C_P_Y, 8           // the answer: N, C, OH, OW. On the way back, its gradient
.set C_P_AT, 16         // only for the largest: where in its H x W plane each was, as int64, or 0
.set C_P_N, 24
.set C_P_C, 32
.set C_P_H, 40
.set C_P_W, 48
.set C_P_OH, 56         // (with ceil_mode the last window may go over the edge)
.set C_P_OW, 64
.set C_P_KH, 72
.set C_P_KW, 80
.set C_P_SH, 88
.set C_P_SW, 96
.set C_P_PH, 104
.set C_P_PW, 112
.set C_P_DH, 120        // dilation, 1 for means
.set C_P_DW, 128
.set C_P_PAD, 136       // only for means: 1: count_include_pad
.set C_P_DIV, 144       // and divisor_override, or 0
.set C_P_GX, 152        // only on the way back: where the gradient of x goes
// worked out
.set C_P_L, 160         // the windows between the edges: from here
.set C_P_R, 168         // to before here
.set C_P_TWO, 176       // 1: 2 x 2 windows, two apart, none over the edge
.set C_P_OVER, 184       // the way back through means: what each window is divided by
.set C_P_WIDE, 192       // the width of a padded copy of a plane, 0: none is made
.set C_P_JOB, 208

// the job at x19 from the arguments at x0; then in x2 how many planes, in x9 how many numbers in
// all windows
    .p2align 4
l_c_pool_job:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    stp q0, q1, [x19]
    stp q2, q3, [x19, #32]
    stp q4, q5, [x19, #64]
    stp q6, q7, [x19, #96]
    stp q16, q17, [x19, #128]
    ldp x9, x10, [x19, #C_P_OW - 8]
    ldp x11, x12, [x19, #C_P_KH]
    ldp x13, x14, [x19, #C_P_SH]
    ldp x15, x16, [x19, #C_P_PH]
    ldr x17, [x19, #C_P_DW]
    ldr x8, [x19, #C_P_W]
    add x1, x16, x14
    sub x1, x1, #1
    udiv x1, x1, x14
    cmp x1, x10
    csel x1, x1, x10, lo            // ceil(padding / stride)
    sub x2, x12, #1
    mul x2, x2, x17
    add x3, x8, x16
    sub x3, x3, #1
    subs x3, x3, x2
    udiv x3, x3, x14
    csinc x3, xzr, x3, lt
    cmp x3, x10
    csel x3, x3, x10, lo
    cmp x3, x1
    csel x3, x3, x1, hi
    stp x1, x3, [x19, #C_P_L]
    cmp x11, #2
    ccmp x12, #2, #0, eq
    ccmp x13, #2, #0, eq
    ccmp x14, #2, #0, eq
    ccmp x15, #0, #0, eq
    ccmp x16, #0, #0, eq
    ldr x1, [x19, #C_P_DH]
    ccmp x1, #1, #0, eq
    ccmp x17, #1, #0, eq
    ldr x1, [x19, #C_P_H]
    lsr x1, x1, #1
    ccmp x9, x1, #2, eq
    lsr x1, x8, #1
    ccmp x10, x1, #2, ls
    cset x1, ls
    str x1, [x19, #C_P_TWO]
    str xzr, [x19, #C_P_WIDE]
    ldp x1, x2, [x19, #C_P_N]
    mul x2, x1, x2
    mul x9, x9, x10
    mul x9, x9, x11
    mul x9, x9, x12
    mul x9, x9, x2
    ret

// a plane's arrays (plane x1): x in x20, y in x21, the places in x22 (or 0)
.macro C_PLANE_WHERE
    ldp x9, x10, [x19, #C_P_H]
    ldp x11, x12, [x19, #C_P_OH]
    mul x9, x9, x10
    mul x9, x9, x1
    mul x11, x11, x12
    mul x11, x11, x1
    ldp x20, x21, [x19, #C_P_X]
    add x20, x20, x9, lsl #2
    add x21, x21, x11, lsl #2
    ldr x22, [x19, #C_P_AT]
    add x12, x22, x11, lsl #3
    cmp x22, #0
    csel x22, xzr, x12, eq
.endm

// of the windows along one dimension (number \at, step \s, padding \p, dilation \d, size \n, \k places):
// the first number in the image into \first, how many are in it into \many
.macro C_INSIDE first, many, at, s, p, d, n, k
    msub \first, \at, \s, \p        // (minus the start)
    cmp \first, #0
    csel x9, \first, xzr, gt
    add x9, x9, \d
    sub x9, x9, #1
    udiv x9, x9, \d                 // places before the edge
    neg \first, \first
    madd \first, x9, \d, \first
    sub \many, \k, x9
    sub x9, \n, \first
    add x9, x9, \d
    sub x9, x9, #1
    sdiv x9, x9, \d
    cmp x9, \many
    csel \many, x9, \many, lt
.endm

// the rows of the window of answers row x23: x24 the first, as a place in the plane; x25 how many
.macro C_WINDOW_ROWS
    ldr x10, [x19, #C_P_SH]
    ldr x11, [x19, #C_P_PH]
    ldr x12, [x19, #C_P_DH]
    ldp x13, x14, [x19, #C_P_H]
    ldr x15, [x19, #C_P_KH]
    C_INSIDE x24, x25, x23, x10, x11, x12, x13, x15
    mul x24, x24, x14
.endm
// the columns of window x26: x16 the first, x17 how many
.macro C_WINDOW_COLUMNS
    ldr x10, [x19, #C_P_SW]
    ldr x11, [x19, #C_P_PW]
    ldr x12, [x19, #C_P_DW]
    ldr x13, [x19, #C_P_W]
    ldr x15, [x19, #C_P_KW]
    C_INSIDE x16, x17, x26, x10, x11, x12, x13, x15
.endm

// the largest in window x26 of the row that x20-x25 are at, into y and the places
    .p2align 4
l_c_max_one:
    C_WINDOW_COLUMNS
    ldr x10, [x19, #C_P_W]
    ldr x11, [x19, #C_P_DH]
    mul x10, x10, x11               // places from row to row in the window
    add x11, x24, x16               // the first one
    mov x13, x11                    // where the largest is
    mov x14, x25


    mvni v0.2s, #0x7f, msl #16      // -infinity
    cmp x17, #0                     // (a dilated window may have no number of x at all)
    ccmp x25, #0, #4, gt
    b.le 41f
1:  mov x15, x11
    mov x9, x17
2:  ldr s1, [x20, x15, lsl #2]
    fcmp s1, s0
    b.gt 3f
    b.vc 4f
    fcmp s1, s1
    b.vc 4f
3:  fmov s0, s1
    mov x13, x15
4:  add x15, x15, x12
    subs x9, x9, #1
    b.gt 2b
    add x11, x11, x10
    subs x14, x14, #1
    b.gt 1b
41: str s0, [x21, x26, lsl #2]
    cbz x22, 5f
    str x13, [x22, x26, lsl #3]
5:  add x26, x26, #1
    ret

// what the loops below need of a plane, at sp: the first window that can go with others and the last
// but one; then where the plane starts and its width, or those of its padded copy, which this
// makes in the room at x2 with the number in v31 around it
.macro C_PADDED
    ldr x9, [x19, #C_P_WIDE]
    cbnz x9, 95f
    ldp x9, x10, [x19, #C_P_L]
    stp x9, x10, [sp]
    ldr x9, [x19, #C_P_W]
    stp x20, x9, [sp, #16]
    b 99f
95: ldr x10, [x19, #C_P_OW]
    stp xzr, x10, [sp]
    ldr x10, [x19, #C_P_PW]
    add x11, x2, x10, lsl #2
    stp x11, x9, [sp, #16]
    ldp x11, x12, [x19, #C_P_H]
    sub x9, x9, x12
    sub x9, x9, x10                 // how many on the right
    mov x13, x2
    mov x14, x20
96: mov x15, x10
    cbz x15, 98f
97: str s31, [x13], #4
    subs x15, x15, #1
    b.ne 97b
98: mov x15, x12
    C_COPY x13, x14, x15
    mov x15, x9
    C_ZEROS x13, x15
    subs x11, x11, #1
    b.ne 96b
99:
.endm
// the row that x24 is in: x28 -> the first number of its window 0, x5 bytes from row to row in a window.
// Uses x9-x13
.macro C_PADDED_ROW
    ldr x9, [x19, #C_P_W]
    udiv x10, x24, x9
    ldp x11, x12, [sp, #16]
    mul x10, x10, x12
    ldr x13, [x19, #C_P_PW]
    sub x10, x10, x13
    add x28, x11, x10, lsl #2
    ldr x13, [x19, #C_P_DH]
    mul x5, x12, x13
    lsl x5, x5, #2
.endm

// four numbers of windows next to each other from \p on, into v\r: one step apart or two (then
// through v\t, and not a number is read that no window has)
.macro C_FOUR r, t, p
    cbnz x6, 78f
    ldr q\r, [\p]
    b 79f
78: ldr q\r, [\p]
    ldur q\t, [\p, #12]
    uzp1 v\r\().4s, v\r\().4s, v\r\().4s
    uzp2 v\t\().4s, v\t\().4s, v\t\().4s
    mov v\r\().d[1], v\t\().d[0]
79:
.endm

// eight windows at a time, as many as there are: as the loop for four below, where the registers are
// explained. Two steps apart it reads one number after the last, so it stops where none may be
.macro C_MAX_EIGHT step
83: add x14, x26, #8 + \step - 1
    cmp x14, x27
    b.hi 87f
    mul x14, x26, x12
    add x13, x14, x11
    add x14, x28, x14, lsl #2
    mov v0.16b, v23.16b
    mov v1.16b, v23.16b
    dup v2.4s, w13
    dup v3.4s, w13
    mov v16.16b, v23.16b
    mov v17.16b, v23.16b
    mov x15, x25
84: mov x16, x14
    mov w17, w13
    mov x7, x8
85:
.if \step == 1
    ldp q4, q5, [x16]
.else
    ldp q4, q6, [x16]
    ldp q5, q7, [x16, #32]
    uzp1 v4.4s, v4.4s, v6.4s
    uzp1 v5.4s, v5.4s, v7.4s
.endif
    dup v20.4s, w17
    subs x7, x7, #1
    fcmgt v6.4s, v4.4s, v0.4s
    fcmgt v7.4s, v5.4s, v1.4s
    fmax v16.4s, v16.4s, v4.4s
    fmax v17.4s, v17.4s, v5.4s
    bit v0.16b, v4.16b, v6.16b
    bit v1.16b, v5.16b, v7.16b
    bit v2.16b, v20.16b, v6.16b
    bit v3.16b, v20.16b, v7.16b
    add x16, x16, x10, lsl #2
    add w17, w17, w10
    b.ne 85b
    add x14, x14, x5
    add w13, w13, w9
    subs x15, x15, #1
    b.ne 84b
    add x15, x21, x26, lsl #2
    stp q0, q1, [x15]
    fmax v19.4s, v19.4s, v16.4s
    fmax v19.4s, v19.4s, v17.4s
    fmin v18.4s, v18.4s, v0.4s
    fmin v18.4s, v18.4s, v1.4s
    cbz x22, 86f
    add v2.4s, v2.4s, v21.4s
    add v3.4s, v3.4s, v24.4s
    sshll v4.2d, v2.2s, #0
    sshll2 v5.2d, v2.4s, #0
    sshll v6.2d, v3.2s, #0
    sshll2 v7.2d, v3.4s, #0
    add x15, x22, x26, lsl #3
    stp q4, q5, [x15]
    stp q6, q7, [x15, #32]
86: add x26, x26, #8
    b 83b
87:
.endm

    .p2align 4
l_c_max_plane:
    C_SAVE
    mov x19, x0
    sub sp, sp, #32
    C_PLANE_WHERE
    mvni v31.4s, #0x7f, msl #16
    C_PADDED
    mov x23, #0
    adrp x9, l_c_0123@PAGE
    ldr q21, [x9, l_c_0123@PAGEOFF]
    ldr x9, [x19, #C_P_SW]
    dup v22.4s, w9
    mul v21.4s, v21.4s, v22.4s      // 0, 1, 2, 3 strides
    sub x6, x9, #1                  // 0: one step, 1: two
1:  C_WINDOW_ROWS
    mov x26, #0
    ldp x9, x27, [sp]
    cbz x9, 3f
2:  bl l_c_max_one
    ldr x9, [sp]
    cmp x26, x9
    b.lo 2b
3:  sub x9, x27, x26
    cmp x9, #4
    b.lo 8f
    cmp x6, #1
    b.hi 8f
    cmp x25, #0
    b.le 8f
    mvni v19.4s, #0x7f, msl #16     // the largest of all, to see if there is one that is no number,
    fneg v18.4s, v19.4s             // and the least answer
    ldr x9, [x19, #C_P_TWO]
    cbnz x9, 20f
    C_PADDED_ROW
    ldp x7, x8, [x19, #C_P_KH]
    ldp x9, x10, [x19, #C_P_DH]
    ldr x11, [x19, #C_P_W]
    mul x9, x9, x11                 // from row to row of a window
    ldr x11, [x19, #C_P_PW]
    sub x11, x24, x11               // the place of the first number of window 0
    ldr x12, [x19, #C_P_SW]
    mvni v23.4s, #0x7f, msl #16
    shl v24.4s, v22.4s, #2
    add v24.4s, v24.4s, v21.4s      // 4 to 7 strides
    cbnz x6, 41f
    C_MAX_EIGHT 1
    b 42f
41: C_MAX_EIGHT 2
42: cmp x26, x27
    b.eq 70f
    sub x15, x27, x26
    cmp x15, #4
    b.hs 4f
    sub x26, x27, #4
4:  mul x14, x26, x12               // four windows: their first place
    add x13, x14, x11
    add x14, x28, x14, lsl #2
    mov v0.16b, v23.16b             // the largest so far, where it is, and the same for v19
    dup v2.4s, w13
    mov v3.16b, v23.16b
    mov x15, x25
5:  mov x16, x14
    mov w17, w13
    mov x7, x8
6:  C_FOUR 4, 5, x16
    dup v6.4s, w17
    fcmgt v7.4s, v4.4s, v0.4s
    fmax v3.4s, v3.4s, v4.4s
    bit v0.16b, v4.16b, v7.16b
    bit v2.16b, v6.16b, v7.16b
    add x16, x16, x10, lsl #2
    add w17, w17, w10
    subs x7, x7, #1
    b.ne 6b
    add x14, x14, x5
    add w13, w13, w9
    subs x15, x15, #1
    b.ne 5b
    add x15, x21, x26, lsl #2
    str q0, [x15]
    fmax v19.4s, v19.4s, v3.4s
    fmin v18.4s, v18.4s, v0.4s
    cbz x22, 7f
    add v2.4s, v2.4s, v21.4s
    sshll v1.2d, v2.2s, #0
    sshll2 v2.2d, v2.4s, #0
    add x15, x22, x26, lsl #3
    stp q1, q2, [x15]
7:  add x26, x26, #4                // the last four may be done twice in part
    sub x15, x27, x26
    cbz x15, 70f
    cmp x15, #4
    b.hs 4b
    sub x26, x27, #4
    b 4b
70: fmaxp v19.4s, v19.4s, v19.4s
    fmaxp s19, v19.2s
    fminv s18, v18.4s
    fcmp s19, s19
    mvni v0.4s, #0x7f, msl #16
    fccmp s18, s0, #4, vc           // (where it is not a number, as if they were equal)
    b.ne 9f
    ldr x26, [sp]                   // not a number, or nothing but -infinity in some window (and the
                                    // place must not be in the padding): the row again, one by one
8:  cmp x26, x27
    b.hs 9f
81: bl l_c_max_one
    cmp x26, x27
    b.lo 81b
9:  ldr x9, [x19, #C_P_OW]          // the ones at the right edge
    cmp x26, x9
    b.hs 10f
    bl l_c_max_one
    b 9b
10: ldr x9, [x19, #C_P_OW]
    add x21, x21, x9, lsl #2
    cbz x22, 11f
    add x22, x22, x9, lsl #3
11: add x23, x23, #1
    ldr x9, [x19, #C_P_OH]
    cmp x23, x9
    b.lo 1b
    C_DONE

20: ldr x11, [x19, #C_P_W]          // 2 x 2
    dup v24.4s, w11
    add x13, x20, x24, lsl #2
    dup v20.4s, w24
    add v20.4s, v20.4s, v21.4s      // the places of the windows' first numbers
    movi v25.4s, #8
    mov x14, x21
    mov x15, x22
    mov x16, x27
21: add x12, x13, x11, lsl #2
    ld2 {v0.4s, v1.4s}, [x13], #32
    ld2 {v2.4s, v3.4s}, [x12]
    fcmgt v4.4s, v1.4s, v0.4s       // the first or the second above, the first or the second below,
    fcmgt v5.4s, v3.4s, v2.4s
    fmax v16.4s, v0.4s, v1.4s
    fmax v17.4s, v2.4s, v3.4s
    bit v0.16b, v1.16b, v4.16b
    bit v2.16b, v3.16b, v5.16b
    fmax v16.4s, v16.4s, v17.4s
    neg v4.4s, v4.4s
    sub v5.4s, v24.4s, v5.4s
    fcmgt v6.4s, v2.4s, v0.4s       // and of those two
    fmax v19.4s, v19.4s, v16.4s
    bit v0.16b, v2.16b, v6.16b
    bit v4.16b, v5.16b, v6.16b
    str q0, [x14], #16
    cbz x22, 22f
    add v4.4s, v4.4s, v20.4s
    sshll v5.2d, v4.2s, #0
    sshll2 v4.2d, v4.4s, #0
    stp q5, q4, [x15], #32
22: add v20.4s, v20.4s, v25.4s
    subs x16, x16, #4
    b.eq 23f
    cmp x16, #4
    b.hs 21b
    sub x16, x16, #4                // the last four: back by so many
    add x13, x13, x16, lsl #3
    add x14, x14, x16, lsl #2
    add x15, x15, x16, lsl #3
    lsl x16, x16, #1
    dup v4.4s, w16
    add v20.4s, v20.4s, v4.4s
    mov x16, #4
    b 21b
23: mov x26, x27
    b 70b

    .section __TEXT,__const
    .p2align 4
l_c_0123:
    .long 0, 1, 2, 3
    .section __TEXT,__text,regular,pure_instructions

// The way back: each number of the gradient goes to where the largest was. Windows next to each other
// often have the same largest, and the second has to wait for the first then; so eight planes go
// side by side
    .p2align 4
l_c_max_back_eight:
    C_SAVE
    mov x19, x0
    lsl x20, x1, #3                 // the first plane
    ldp x9, x10, [x19, #C_P_N]
    mul x9, x9, x10
    sub x21, x9, x20
    cmp x21, #8
    mov x9, #8
    csel x21, x21, x9, lo           // and how many
    ldp x9, x10, [x19, #C_P_H]
    mul x22, x9, x10
    ldp x9, x10, [x19, #C_P_OH]
    mul x23, x9, x10
    ldr x9, [x19, #C_P_GX]
    mul x10, x20, x22
    add x24, x9, x10, lsl #2
    ldp x9, x11, [x19, #C_P_Y]
    mul x10, x20, x23
    add x25, x9, x10, lsl #2
    add x26, x11, x10, lsl #3
    mov x0, x24
    mul x1, x21, x22
    lsl x1, x1, #2
    bl _bzero
    ldp x9, x10, [x19, #C_P_DH]
    add x9, x9, x10
    cmp x9, #2
    ccmp x21, #8, #0, eq
    b.lo 3f
    add x1, x24, x22, lsl #2        // the images,
    add x2, x1, x22, lsl #2
    add x3, x2, x22, lsl #2
    add x4, x3, x22, lsl #2
    add x5, x4, x22, lsl #2
    add x6, x5, x22, lsl #2
    add x7, x6, x22, lsl #2
    add x8, x23, x23                // how far the gradients of the others are, and the places: 2 to
    add x9, x8, x23                 // 7 planes on (1: x22)
    mov x22, x23
    add x10, x9, x22
    add x11, x10, x22
    add x12, x11, x22
    add x13, x12, x22
    .p2align 4
1:  ldr x14, [x26]
    ldr x15, [x26, x22, lsl #3]
    ldr x16, [x26, x8, lsl #3]
    ldr x17, [x26, x9, lsl #3]
    ldr x19, [x26, x10, lsl #3]
    ldr x20, [x26, x11, lsl #3]
    ldr x21, [x26, x12, lsl #3]
    ldr x27, [x26, x13, lsl #3]
    add x26, x26, #8
    ldr s0, [x25]
    ldr s1, [x25, x22, lsl #2]
    ldr s2, [x25, x8, lsl #2]
    ldr s3, [x25, x9, lsl #2]
    ldr s4, [x25, x10, lsl #2]
    ldr s5, [x25, x11, lsl #2]
    ldr s6, [x25, x12, lsl #2]
    ldr s7, [x25, x13, lsl #2]
    add x25, x25, #4
    ldr s16, [x24, x14, lsl #2]
    ldr s17, [x1, x15, lsl #2]
    ldr s18, [x2, x16, lsl #2]
    ldr s19, [x3, x17, lsl #2]
    ldr s20, [x4, x19, lsl #2]
    ldr s21, [x5, x20, lsl #2]
    ldr s22, [x6, x21, lsl #2]
    ldr s23, [x7, x27, lsl #2]
    fadd s16, s16, s0
    fadd s17, s17, s1
    fadd s18, s18, s2
    fadd s19, s19, s3
    fadd s20, s20, s4
    fadd s21, s21, s5
    fadd s22, s22, s6
    fadd s23, s23, s7
    subs x23, x23, #1
    str s16, [x24, x14, lsl #2]
    str s17, [x1, x15, lsl #2]
    str s18, [x2, x16, lsl #2]
    str s19, [x3, x17, lsl #2]
    str s20, [x4, x19, lsl #2]
    str s21, [x5, x20, lsl #2]
    str s22, [x6, x21, lsl #2]
    str s23, [x7, x27, lsl #2]
    b.ne 1b
    C_DONE
3:  mov x9, x23
4:  ldr x10, [x26], #8
    ldr s0, [x25], #4
    cmp x10, x22                    // (the place of a window without a number is not in the image)
    b.hs 5f
    ldr s1, [x24, x10, lsl #2]
    fadd s1, s1, s0
    str s1, [x24, x10, lsl #2]
5:  subs x9, x9, #1
    b.ne 4b
    add x24, x24, x22, lsl #2
    subs x21, x21, #1
    b.ne 3b
    C_DONE

// 2 x 2 windows side by side: each number of the gradient is one of four, and the rest are 0
    .p2align 4
l_c_max_back_plane:
    C_SAVE
    mov x19, x0
    C_PLANE_WHERE
    ldp x23, x24, [x19, #C_P_H]
    mul x25, x23, x24
    mul x9, x25, x1
    ldr x20, [x19, #C_P_GX]
    add x20, x20, x9, lsl #2
    ldp x26, x27, [x19, #C_P_OH]
    dup v24.4s, w24
    movi v25.4s, #1
    add v26.4s, v24.4s, v25.4s
    movi v27.4s, #8
    movi v31.2d, #0
    adrp x9, l_c_0123@PAGE
    ldr q28, [x9, l_c_0123@PAGEOFF]
    add v28.4s, v28.4s, v28.4s
    mov x28, #0                     // the place of the row of windows
5:  dup v20.4s, w28
    add v20.4s, v20.4s, v28.4s
    add x13, x20, x28, lsl #2
    add x12, x13, x24, lsl #2
    mov x14, x21
    mov x15, x22
    mov x16, x27
6:  ldp q1, q2, [x15], #32
    ldr q0, [x14], #16
    uzp1 v1.4s, v1.4s, v2.4s
    fadd v0.4s, v0.4s, v31.4s       // (onto 0: no -0 is left)
    sub v1.4s, v1.4s, v20.4s
    cmeq v2.4s, v1.4s, #0
    cmeq v3.4s, v1.4s, v25.4s
    cmeq v4.4s, v1.4s, v24.4s
    cmeq v5.4s, v1.4s, v26.4s
    and v2.16b, v2.16b, v0.16b
    and v3.16b, v3.16b, v0.16b
    and v4.16b, v4.16b, v0.16b
    and v5.16b, v5.16b, v0.16b
    add v20.4s, v20.4s, v27.4s
    st2 {v2.4s, v3.4s}, [x13], #32
    st2 {v4.4s, v5.4s}, [x12], #32
    subs x16, x16, #4
    b.eq 7f
    cmp x16, #4
    b.hs 6b
    sub x16, x16, #4
    add x13, x13, x16, lsl #3
    add x12, x12, x16, lsl #3
    add x14, x14, x16, lsl #2
    add x15, x15, x16, lsl #3
    lsl x16, x16, #1
    dup v4.4s, w16
    add v20.4s, v20.4s, v4.4s
    mov x16, #4
    b 6b
7:  bl l_c_two_rest
    add x21, x21, x27, lsl #2
    add x22, x22, x27, lsl #3
    add x28, x28, x24, lsl #1
    subs x26, x26, #1
    b.ne 5b
    bl l_c_two_last
    C_DONE

// zeros where no 2 x 2 window is: at the ends of the two rows that x13 and x12 have come to
// (width x24, x27 windows) ...
    .p2align 4
l_c_two_rest:
    sub x9, x24, x27, lsl #1
    cbz x9, 2f
1:  str wzr, [x13], #4
    str wzr, [x12], #4
    subs x9, x9, #1
    b.ne 1b
2:  ret
// ... and in the last rows of a plane at x20, of which x28 numbers are done and x25 there are
    .p2align 4
l_c_two_last:
    add x0, x20, x28, lsl #2
    subs x1, x25, x28
    lsl x1, x1, #2
    b.eq 1f
    b _bzero
1:  ret

// ---- means ---------------------------------------------------------------------------------------------

// what the sum of window x26 of the row that x23-x25 are at is divided by, into s\r (x17: how many
// columns it has in the image). Uses x9-x12
.macro C_OVER r
    ldp x9, x10, [x19, #C_P_PAD]
    cbnz x10, 72f
    mul x10, x25, x17
    cbz x9, 72f
    ldr x10, [x19, #C_P_SH]         // with the padding, but not what is beyond it
    ldr x11, [x19, #C_P_H]
    mul x10, x10, x23
    ldr x12, [x19, #C_P_PH]
    add x11, x11, x12, lsl #1
    sub x11, x11, x10
    ldr x10, [x19, #C_P_KH]
    cmp x10, x11
    csel x10, x10, x11, lo
    ldr x9, [x19, #C_P_SW]
    ldr x11, [x19, #C_P_W]
    mul x9, x9, x26
    ldr x12, [x19, #C_P_PW]
    add x11, x11, x12, lsl #1
    sub x11, x11, x9
    ldr x9, [x19, #C_P_KW]
    cmp x9, x11
    csel x9, x9, x11, lo
    mul x10, x10, x9
72: scvtf s\r, x10
.endm

// whether planes are copied with padding for the job at x19, and the room for that, into x3. Uses x9-x13
    .p2align 4
l_c_pool_room:
    mov x3, #0
    ldp x9, x10, [x19, #C_P_L]
    ldr x11, [x19, #C_P_OW]
    sub x10, x11, x10
    orr x9, x9, x10                 // does any window go over an edge?
    cbz x9, 1f
    ldr x12, [x19, #C_P_SW]
    cmp x12, #2
    ccmp x11, #4, #0, ls
    b.lo 1f
    sub x11, x11, #1
    mul x11, x11, x12
    ldr x9, [x19, #C_P_KW]
    sub x9, x9, #1
    ldr x10, [x19, #C_P_DW]
    madd x11, x9, x10, x11          // the last number of the last window,
    ldp x9, x10, [x19, #C_P_H]
    ldr x12, [x19, #C_P_PW]
    add x10, x10, x12
    cmp x10, x11
    csel x10, x10, x11, hi
    add x10, x10, #2                // and two to spare
    str x10, [x19, #C_P_WIDE]
    mul x3, x10, x9
    lsl x3, x3, #2
    add x3, x3, #64
1:  ret

// what each window of the job at x19 is divided by, the same for all planes, into memory of its own
    .p2align 4
l_c_pool_over:
    stp x29, x30, [sp, #-16]!
    ldp x9, x10, [x19, #C_P_OH]
    mul x0, x9, x10
    lsl x0, x0, #2
    mov x1, #1
    bl l_c_take
    str x0, [x19, #C_P_OVER]
    mov x27, x0
    mov x23, #0
2:  C_WINDOW_ROWS
    mov x26, #0
3:  C_WINDOW_COLUMNS
    fmov s0, #1.0
    cmp x17, #0
    ccmp x25, #0, #4, gt
    b.le 4f
    C_OVER 0
4:  str s0, [x27], #4
    add x26, x26, #1
    ldr x9, [x19, #C_P_OW]
    cmp x26, x9
    b.lo 3b
    add x23, x23, #1
    ldr x9, [x19, #C_P_OH]
    cmp x23, x9
    b.lo 2b
    ldp x29, x30, [sp], #16
    ret

    C_ENTER max_pool2d
    C_SAVE
    sub sp, sp, #C_P_JOB
    mov x19, sp
    bl l_c_pool_job
    cbz x2, 9f
    C_THREADS x4, x9, 0x8000
    bl l_c_pool_room
    adr x0, l_c_max_plane
    mov x1, x19
    bl l_c_team
9:  C_DONE

    C_ENTER avg_pool2d
    C_SAVE
    sub sp, sp, #C_P_JOB
    mov x19, sp
    bl l_c_pool_job
    cbz x2, 9f
    mov x20, x2
    C_THREADS x28, x9, 0x8000
    bl l_c_pool_room
    mov x21, x3
    cbz x3, 1f
    bl l_c_pool_over
1:  adr x0, l_c_avg_plane
    mov x1, x19
    mov x2, x20
    mov x3, x21
    mov x4, x28
    bl l_c_team
    ldr x9, [x19, #C_P_WIDE]
    cbz x9, 9f
    ldr x0, [x19, #C_P_OVER]
    mov x1, #1
    bl l_c_give
9:  C_DONE

    C_ENTER max_pool2d_back
    C_SAVE
    sub sp, sp, #C_P_JOB
    mov x19, sp
    bl l_c_pool_job
    cbz x2, 9f
    C_THREADS x4, x9, 0x8000
    mov x3, #0
    adr x0, l_c_max_back_plane
    ldr x9, [x19, #C_P_OW]
    cmp x9, #4
    ldr x9, [x19, #C_P_TWO]
    ccmp x9, #0, #4, hs
    b.ne 1f
    add x2, x2, #7
    lsr x2, x2, #3
    adr x0, l_c_max_back_eight
1:  mov x1, x19
    bl l_c_team
9:  C_DONE

    C_ENTER avg_pool2d_back
    C_SAVE
    sub sp, sp, #C_P_JOB
    mov x19, sp
    bl l_c_pool_job
    cbz x2, 9f
    mov x20, x2
    C_THREADS x28, x9, 0x8000
    mov x3, #0
    adr x0, l_c_avg_back_two
    ldr x9, [x19, #C_P_OW]
    cmp x9, #4
    ldr x9, [x19, #C_P_TWO]
    ccmp x9, #0, #4, hs
    b.ne 1f
    bl l_c_pool_over
    ldr x3, [x19, #C_P_OW]          // room for a row of the gradient, spread out, and zeros around
    ldr x9, [x19, #C_P_SW]
    mul x3, x3, x9
    ldr x9, [x19, #C_P_W]
    add x3, x3, x9
    ldr x9, [x19, #C_P_KW]
    add x3, x3, x9, lsl #1
    add x3, x3, #64
    lsl x3, x3, #2
    adr x0, l_c_avg_back_plane
1:  mov x1, x19
    mov x2, x20
    mov x4, x28
    bl l_c_team
    ldr x9, [x19, #C_P_OW]
    cmp x9, #4
    ldr x9, [x19, #C_P_TWO]
    ccmp x9, #0, #4, hs
    b.ne 9f
    ldr x0, [x19, #C_P_OVER]
    mov x1, #1
    bl l_c_give
9:  C_DONE

// (below) the mean of one window
    .p2align 4
l_c_avg_one:                        // as l_c_max_one
    C_WINDOW_COLUMNS
    ldr x10, [x19, #C_P_W]
    add x11, x24, x16
    add x11, x20, x11, lsl #2
    mov x14, x25
    movi d0, #0
    cmp x17, #0
    ccmp x25, #0, #4, gt
    b.le 4f                         // nothing of the image in it: 0
1:  mov x15, x11
    mov x9, x17
2:  ldr s1, [x15], #4
    fadd s0, s0, s1
    subs x9, x9, #1
    b.gt 2b
    add x11, x11, x10, lsl #2
    subs x14, x14, #1
    b.gt 1b
    C_OVER 2
    fdiv s0, s0, s2
    movi d1, #0
    fadd s0, s0, s1
4:  str s0, [x21, x26, lsl #2]
    add x26, x26, #1
    ret

// eight windows at a time, as many as there are, as in C_MAX_EIGHT
.macro C_AVG_EIGHT step
83: add x14, x26, #8 + \step - 1
    cmp x14, x27
    b.hi 87f
    mul x14, x26, x12
    add x14, x28, x14, lsl #2
    mov v23.16b, v22.16b
    cbz x4, 82f
    add x10, x4, x26, lsl #2
    ldp q22, q23, [x10]
82: movi v0.2d, #0
    movi v1.2d, #0
    mov x15, x25
84: mov x16, x14
    mov x7, x8
85:
.if \step == 1
    ldp q4, q5, [x16]
.else
    ldp q4, q6, [x16]
    ldp q5, q7, [x16, #32]
    uzp1 v4.4s, v4.4s, v6.4s
    uzp1 v5.4s, v5.4s, v7.4s
.endif
    subs x7, x7, #1
    add x16, x16, #4
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    b.ne 85b
    add x14, x14, x5
    subs x15, x15, #1
    b.ne 84b
    fdiv v0.4s, v0.4s, v22.4s
    fdiv v1.4s, v1.4s, v23.4s
    fadd v0.4s, v0.4s, v31.4s
    fadd v1.4s, v1.4s, v31.4s
    add x15, x21, x26, lsl #2
    stp q0, q1, [x15]
    add x26, x26, #8
    b 83b
87:
.endm

    .p2align 4
l_c_avg_plane:
    C_SAVE
    mov x19, x0
    sub sp, sp, #32
    C_PLANE_WHERE
    movi v31.2d, #0
    C_PADDED
    mov x23, #0
    ldr x9, [x19, #C_P_SW]
    sub x6, x9, #1
1:  C_WINDOW_ROWS
    mov x26, #0
    ldp x9, x27, [sp]
    cbz x9, 3f
2:  bl l_c_avg_one
    ldr x9, [sp]
    cmp x26, x9
    b.lo 2b
3:  sub x9, x27, x26
    cmp x9, #4
    b.lo 8f
    cmp x6, #1
    b.hi 8f
    cmp x25, #0
    b.le 8f
    ldr x17, [x19, #C_P_KW]
    C_OVER 22
    dup v22.4s, v22.s[0]            // the same for all of these
    movi v31.2d, #0
    C_PADDED_ROW
    ldr x8, [x19, #C_P_KW]
    ldr x9, [x19, #C_P_W]
    ldr x4, [x19, #C_P_WIDE]        // (or a table of their own for every window)
    cbz x4, 31f
    ldr x4, [x19, #C_P_OW]
    mul x4, x4, x23
    ldr x10, [x19, #C_P_OVER]
    add x4, x10, x4, lsl #2
31:
    ldr x12, [x19, #C_P_SW]
    ldr x10, [x19, #C_P_TWO]
    cbnz x10, 20f
    cbnz x6, 32f
    C_AVG_EIGHT 1
    b 33f
32: C_AVG_EIGHT 2
33: cmp x26, x27
    b.eq 8f
    sub x15, x27, x26
    cmp x15, #4
    b.hs 4f
    sub x26, x27, #4
4:  mul x14, x26, x12
    add x14, x28, x14, lsl #2
    cbz x4, 41f
    add x10, x4, x26, lsl #2
    ldr q22, [x10]
41: movi v0.2d, #0
    mov x15, x25
5:  mov x16, x14
    mov x7, x8
6:  C_FOUR 4, 5, x16
    fadd v0.4s, v0.4s, v4.4s
    add x16, x16, #4
    subs x7, x7, #1
    b.ne 6b
    add x14, x14, x5
    subs x15, x15, #1
    b.ne 5b
    fdiv v0.4s, v0.4s, v22.4s
    fadd v0.4s, v0.4s, v31.4s
    add x15, x21, x26, lsl #2
    str q0, [x15]
    add x26, x26, #4
    sub x15, x27, x26
    cbz x15, 8f
    cmp x15, #4
    b.hs 4b
    sub x26, x27, #4
    b 4b
20: add x13, x20, x24, lsl #2       // 2 x 2
    mov x14, x21
    mov x16, x27
21: add x12, x13, x9, lsl #2
    ld2 {v0.4s, v1.4s}, [x13], #32
    ld2 {v2.4s, v3.4s}, [x12]
    fadd v0.4s, v0.4s, v1.4s
    fadd v0.4s, v0.4s, v2.4s
    fadd v0.4s, v0.4s, v3.4s
    fdiv v0.4s, v0.4s, v22.4s
    fadd v0.4s, v0.4s, v31.4s
    str q0, [x14], #16
    subs x16, x16, #4
    b.eq 23f
    cmp x16, #4
    b.hs 21b
    sub x16, x16, #4
    add x13, x13, x16, lsl #3
    add x14, x14, x16, lsl #2
    mov x16, #4
    b 21b
23: mov x26, x27
8:  ldr x9, [x19, #C_P_OW]
    cmp x26, x9
    b.hs 10f
    bl l_c_avg_one
    b 8b
10: ldr x9, [x19, #C_P_OW]
    add x21, x21, x9, lsl #2
    add x23, x23, #1
    ldr x9, [x19, #C_P_OH]
    cmp x23, x9
    b.lo 1b
    C_DONE

// The way back: each number of the gradient, over what its window was divided by, is added to all
// numbers of the window, one window after the other. Seen from a row of the image, that is the
// divided row of the gradient, spread out so that each stands where its window starts, with zeros
// between, added KW times: from KW - 1 to the left first, to straight on last
    .p2align 4
l_c_avg_back_plane:
    C_SAVE
    mov x19, x0
    C_PLANE_WHERE
    mov x22, x2                     // the spread row
    ldp x23, x24, [x19, #C_P_H]
    mul x25, x23, x24
    mul x9, x25, x1
    ldr x20, [x19, #C_P_GX]
    add x20, x20, x9, lsl #2
    mov x0, x20
    lsl x1, x25, #2
    bl _bzero
    ldp x26, x27, [x19, #C_P_OH]
    ldr x28, [x19, #C_P_KW]
    ldr x9, [x19, #C_P_SW]
    madd x9, x27, x9, x24
    add x9, x9, x28, lsl #1
    add x9, x9, #32
    mov x10, x22
    movi v31.2d, #0
    C_ZEROS x10, x9
    ldr x4, [x19, #C_P_OVER]
    ldr x5, [x19, #C_P_PH]
    neg x5, x5                      // the row of the image where the windows start
1:  add x9, x22, x28, lsl #2        // the row of the gradient: the first number at KW - 1
    sub x9, x9, #4
    ldr x10, [x19, #C_P_SW]
    lsl x10, x10, #2
    mov x11, x27
    cmp x10, #4
    ccmp x11, #4, #0, eq
    b.lo 22f
21: ldr q0, [x21], #16
    ldr q1, [x4], #16
    fdiv v0.4s, v0.4s, v1.4s
    str q0, [x9], #16
    subs x11, x11, #4
    b.eq 3f
    cmp x11, #4
    b.hs 21b
    sub x11, x11, #4                // the last four again
    add x21, x21, x11, lsl #2
    add x4, x4, x11, lsl #2
    add x9, x9, x11, lsl #2
    mov x11, #4
    b 21b
22: ldr s0, [x21], #4
    ldr s1, [x4], #4
    fdiv s0, s0, s1
    str s0, [x9]
    add x9, x9, x10
    subs x11, x11, #1
    b.ne 22b
3:  ldr x6, [x19, #C_P_KH]
    mov x7, x5
4:  cmp x7, x23                     // outside of the image?
    b.hs 8f
    mul x9, x7, x24
    add x9, x20, x9, lsl #2
    ldr x10, [x19, #C_P_PW]
    add x10, x22, x10, lsl #2
    mov x11, x24
5:  subs x11, x11, #8
    b.lo 7f
    ldp q0, q1, [x9]
    mov x12, x10
    mov x13, x28
6:  ldp q2, q3, [x12]
    add x12, x12, #4
    subs x13, x13, #1
    fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    b.ne 6b
    add x10, x10, #32
    stp q0, q1, [x9], #32
    b 5b
7:  adds x11, x11, #8
    b.eq 8f
71: ldr s0, [x9]
    mov x12, x10
    mov x13, x28
72: ldr s2, [x12], #4
    subs x13, x13, #1
    fadd s0, s0, s2
    b.ne 72b
    add x10, x10, #4
    str s0, [x9], #4
    subs x11, x11, #1
    b.ne 71b
8:  add x7, x7, #1
    subs x6, x6, #1
    b.ne 4b
    ldr x9, [x19, #C_P_SH]
    add x5, x5, x9
    subs x26, x26, #1
    b.ne 1b
    C_DONE

// 2 x 2: each number twice, in two rows
    .p2align 4
l_c_avg_back_two:
    C_SAVE
    mov x19, x0
    C_PLANE_WHERE
    ldp x23, x24, [x19, #C_P_H]
    mul x25, x23, x24
    mul x9, x25, x1
    ldr x20, [x19, #C_P_GX]
    add x20, x20, x9, lsl #2
    ldp x26, x27, [x19, #C_P_OH]
    fmov s22, #4.0
    ldr x9, [x19, #C_P_DIV]
    cbz x9, 41f
    scvtf s22, x9
41: dup v22.4s, v22.s[0]
    movi v31.2d, #0
    mov x28, #0
5:  add x13, x20, x28, lsl #2
    add x12, x13, x24, lsl #2
    mov x16, x27
6:  ldr q0, [x21], #16
    fdiv v0.4s, v0.4s, v22.4s
    fadd v0.4s, v0.4s, v31.4s
    zip1 v1.4s, v0.4s, v0.4s
    zip2 v2.4s, v0.4s, v0.4s
    stp q1, q2, [x13], #32
    stp q1, q2, [x12], #32
    subs x16, x16, #4
    b.eq 7f
    cmp x16, #4
    b.hs 6b
    sub x16, x16, #4
    add x13, x13, x16, lsl #3
    add x12, x12, x16, lsl #3
    add x21, x21, x16, lsl #2
    mov x16, #4
    b 6b
7:  bl l_c_two_rest
    add x28, x28, x24, lsl #1
    subs x26, x26, #1
    b.ne 5b
    bl l_c_two_last
    C_DONE

// pk_c_mean_pool: the mean of each plane (what adaptive_avg_pool2d gives for an output size of 1):
// the sum in PyTorch's order, over H * W. The same arguments; of them x, y (N, C), N, C, H and W count
    C_ENTER mean_pool
    C_SAVE
    mov x19, x0
    ldp x9, x10, [x19, #C_P_N]
    mul x2, x9, x10
    cbz x2, 9f
    ldp x9, x10, [x19, #C_P_H]
    mul x9, x9, x10
    mul x9, x9, x2
    mov x3, #0
    C_THREADS x4, x9, 0x18000
    adr x0, l_c_mean_plane
    mov x1, x19
    bl l_c_team
9:  C_DONE
    .p2align 4
l_c_mean_plane:
    stp x29, x30, [sp, #-32]!
    stp x19, x20, [sp, #16]
    ldp x9, x10, [x0, #C_P_H]
    mul x2, x9, x10
    mov x20, x2
    ldp x9, x19, [x0, #C_P_X]
    mul x10, x2, x1
    add x19, x19, x1, lsl #2
    add x1, x9, x10, lsl #2
    str wzr, [x19]
    mov x0, x19
    bl _pk_s_row_f4
    ldr s0, [x19]
    scvtf s1, x20
    fdiv s0, s0, s1
    str s0, [x19]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

// pk_c_mean_pool_back: from its gradient (y: N, C) that of x (gx): each number over H * W, everywhere
    C_ENTER mean_pool_back
    C_SAVE
    mov x19, x0
    ldp x9, x10, [x19, #C_P_N]
    mul x2, x9, x10
    cbz x2, 9f
    ldp x9, x10, [x19, #C_P_H]
    mul x9, x9, x10
    mul x9, x9, x2
    mov x3, #0
    C_THREADS x4, x9, 0x40000
    adr x0, l_c_mean_back_plane
    mov x1, x19
    bl l_c_team
9:  C_DONE
    .p2align 4
l_c_mean_back_plane:
    ldp x9, x10, [x0, #C_P_H]
    mul x9, x9, x10
    ldr x10, [x0, #C_P_Y]
    ldr s31, [x10, x1, lsl #2]
    scvtf s0, x9
    fdiv s31, s31, s0
    dup v31.4s, v31.s[0]
    ldr x10, [x0, #C_P_GX]
    mul x11, x1, x9
    add x10, x10, x11, lsl #2
    C_ZEROS x10, x9
    ret

// ---- recurrent layers ---------------------------------------------------------------------------------
//
// One layer in one direction over a whole sequence. PyTorch works out what the input brings to all
// the gates of all steps in one product first, and then goes from step to step. The steps wait
// for each other, but the sequences of a batch do not: so each thread takes some sequences and
// goes through all their steps by itself. On the way back too; the gradients of the weights
// come after that, from what was kept of every step, a part of the weights to a thread. PyTorch
// makes the gradient of the hidden weights of each step by itself and adds them up from
// the last step to the first, and so does this.

.set C_R_X, 0           // the input: T, B, I
.set C_R_Y, 8           // the hidden state after each step: T, B, H
.set C_R_H0, 16         // the states before the first: B, H
.set C_R_C0, 24         // (LSTM)
.set C_R_WI, 32         // the weights: G * H, I
.set C_R_WH, 40         // and G * H, H, for G gates: LSTM 4 (in, forget, new, out), GRU 3 (reset,
.set C_R_BI, 48         // update, new), plain 1. The two biases, G * H, or 0; the first one's address plus 1
                        // says that it is added to the product of the input and the weights, not its start
.set C_R_BH, 56
.set C_R_T, 64
.set C_R_B, 72
.set C_R_I, 80
.set C_R_H, 88
.set C_R_WORK, 96       // what the way back needs, T * B * H * 6 (LSTM), 4 (GRU) or 1 (plain)
.set C_R_CN, 104        // where the last cell state goes: B, H, or 0 (LSTM)
.set C_R_GY, 112        // only on the way back: the gradient of y,
.set C_R_GHN, 120       // and of the last states beside that, or 0
.set C_R_GCN, 128
.set C_R_GX, 136        // and where the gradients go, or 0
.set C_R_GH0, 144
.set C_R_GC0, 152
.set C_R_GWI, 160
.set C_R_GWH, 168
.set C_R_GBI, 176
.set C_R_GBH, 184
.set C_R_ARGS, 192
// worked out
.set C_R_G, 192         // gates
.set C_R_STEP, 200      // what a step does
.set C_R_GHS, 208       // G * H
.set C_R_CH, 216        // 1: the product of a step may be cut, and its tables turned
.set C_R_CI, 224        // and the product of the input
.set C_R_WIT, 232       // the weights turned
.set C_R_WHT, 240
.set C_R_PARTS, 248     // of the batch
.set C_R_IPARTS, 256    // of the steps of all sequences, for the input's product
.set C_R_WPARTS, 264    // of the weights
.set C_R_GG, 272        // the gradient of what goes into the gates: T, B, G * H
.set C_R_GGI, 280       // for a GRU it is another for the input's part
.set C_R_THREADS, 288
.set C_R_JOB, 304

// part \\p of \\n of \\all things: from \\from on, \\many of them
.macro C_PART from, many, p, n, all
    mul \from, \p, \all
    add \many, \from, \all
    udiv \from, \from, \n
    udiv \many, \many, \n
    sub \many, \many, \from
.endm

// the job at x19 from the arguments at x0, x1 gates and x2 a step. Gives 0 in x0 if nothing is to do
    .p2align 4
l_c_rnn_job:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldp q18, q19, [x0, #160]
    stp q0, q1, [x19]
    stp q2, q3, [x19, #32]
    stp q4, q5, [x19, #64]
    stp q6, q7, [x19, #96]
    stp q16, q17, [x19, #128]
    stp q18, q19, [x19, #160]
    stp x1, x2, [x19, #C_R_G]
    ldp x9, x10, [x19, #C_R_T]
    ldp x11, x12, [x19, #C_R_I]
    mul x13, x1, x12
    str x13, [x19, #C_R_GHS]
    mov x17, #26000
    mul x14, x13, x12               // multiplications of one row
    mul x15, x14, x10               // and of a step
    cmp x15, x17
    ccmp x10, #1, #4, hs
    ccmp x12, #1, #4, ne
    cset x16, ne
    str x16, [x19, #C_R_CH]
    mov x8, #1                      // parts of the batch: two rows at least, and enough to do, and no
    cbz x16, 3f                     // numbers left over from whole vectors
    tst x12, #7
    b.ne 3f
    mov x8, #4
1:  cmp x8, #1
    b.eq 3f
    udiv x7, x10, x8
    mul x6, x7, x14
    cmp x7, #2
    ccmp x6, x17, #0, hs
    b.hs 3f
    sub x8, x8, #1
    b 1b
3:  str x8, [x19, #C_R_PARTS]
    mul x7, x9, x10                 // steps of all sequences
    mul x6, x13, x11
    mul x5, x6, x7
    cmp x5, x17
    ccmp x7, #1, #4, hs
    ccmp x13, #1, #4, ne
    ccmp x11, #1, #4, ne
    cset x16, ne
    str x16, [x19, #C_R_CI]
    mov x8, #1
    cbz x16, 6f
    mov x8, #8
4:  cmp x8, #1
    b.eq 6f
    udiv x4, x7, x8
    mul x3, x4, x6
    cmp x4, #2
    ccmp x3, x17, #0, hs
    b.hs 6f
    sub x8, x8, #1
    b 4b
6:  str x8, [x19, #C_R_IPARTS]
    mov x8, #1                      // parts of the weights: whole blocks of 32 columns of what
    ldp x3, x4, [x19, #C_R_CH]      // their sums are made of
    and x3, x3, x4
    cbz x3, 8f
    lsr x3, x13, #5
    mov x8, #4
    cmp x3, x8
    csel x8, x3, x8, lo
7:  cmp x8, #1
    b.ls 71f
    udiv x3, x13, x8
    sub x3, x3, #31
    mul x4, x3, x12
    mul x4, x4, x10
    mul x3, x3, x11
    mul x3, x3, x7
    cmp x4, x17
    ccmp x3, x17, #0, hs
    b.hs 8f
    sub x8, x8, #1
    b 7b
71: mov x8, #1
8:  str x8, [x19, #C_R_WPARTS]
    add x3, x11, x12
    mul x3, x3, x13
    mul x3, x3, x7                  // all multiplications
    C_THREADS x4, x3, 0x40000
    str x4, [x19, #C_R_THREADS]
    mul x0, x5, x12
    ret

// sigmoid of n numbers as PyTorch has it: those that fill no 8 go another way
// l_c_sigmoid(x0 to, x1 from, x2 n), for a row of a table
    .p2align 4
l_c_sigmoid:
    tst x2, #7
    b.eq _pk_m_sigmoid_f4
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    and x21, x2, #7
    and x2, x2, #-8
    add x19, x0, x2, lsl #2
    add x20, x1, x2, lsl #2
    cbz x2, 1f
    bl _pk_m_sigmoid_f4
1:  ldr s0, [x20], #4
    bl _pk_one_sigmoid_f4
    str s0, [x19], #4
    subs x21, x21, #1
    b.ne 1b
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// what the input brings to the gates: some rows of bias + x @ weights, into the work
    .p2align 4
l_c_rnn_input:
    C_SAVE
    sub sp, sp, #32
    mov x19, x0
    ldp x9, x10, [x19, #C_R_T]
    mul x9, x9, x10
    ldr x10, [x19, #C_R_IPARTS]
    C_PART x20, x21, x1, x10, x9
    ldr x22, [x19, #C_R_GHS]
    ldr x5, [x19, #C_R_I]
    ldr x6, [x19, #C_R_X]
    mul x9, x20, x5
    add x6, x6, x9, lsl #2
    ldr x23, [x19, #C_R_WORK]
    mul x9, x20, x22
    add x23, x23, x9, lsl #2
    ldr x9, [x19, #C_R_WIT]
    stp x9, x22, [sp]
    stp x23, x22, [sp, #16]
    mov x0, #101
    mov x1, #111
    mov x2, #111
    mov x3, x21
    mov x4, x22
    mov x7, x5
    ldr x9, [x19, #C_R_CI]
    cbnz x9, 1f
    mov x2, #112                    // small: the product PyTorch asks for
    ldr x9, [x19, #C_R_WI]
    stp x9, x5, [sp]
1:  ldr x24, [x19, #C_R_BI]
    cbz x24, 3f
    tbnz x24, #0, 4f
    mov x12, x21
2:  mov x9, x24
    mov x11, x22
    C_COPY x23, x9, x11
    subs x12, x12, #1
    b.ne 2b
    bl _pk_sgemm_more
    C_DONE
3:  bl _pk_sgemm
    C_DONE
4:  bl _pk_sgemm                    // the product first, and then the bias on every row of it
    sub x24, x24, #1
5:  mov x9, x24
    mov x10, x22
6:  ldr s0, [x23]
    ldr s1, [x9], #4
    fadd s0, s0, s1
    str s0, [x23], #4
    subs x10, x10, #1
    b.ne 6b
    subs x21, x21, #1
    b.ne 5b
    C_DONE

// weights (G * H rows, as many columns as the field `many` says) turned, into x0: the products go
// quickest with those
.macro C_TURN_WEIGHTS from, many
    ldr x2, [x19, #\from]
    ldr x4, [x19, #C_R_GHS]
    ldr x5, [x19, #\many]
    lsl x1, x4, #2
    lsl x3, x5, #2
    bl l_c_turn
.endm

// ---- the way there --------------------------------------------------------------------------------------

.macro C_RNN name, gates
    C_ENTER \name
    mov x1, #\gates
    adr x2, l_c_\name\()_step
    b l_c_rnn
    C_ENTER \name\()_back
    mov x1, #\gates
    adr x2, l_c_\name\()_back_step
    b l_c_rnn_back
.endm
    C_RNN lstm, 4
    C_RNN gru, 3
    C_RNN rnn_tanh, 1
    C_RNN rnn_relu, 1

    .p2align 4
l_c_rnn:
    C_SAVE
    sub sp, sp, #C_R_JOB
    mov x19, sp
    bl l_c_rnn_job
    cbz x0, 9f
    ldr x9, [x19, #C_R_GHS]
    ldp x10, x11, [x19, #C_R_I]
    add x10, x10, x11
    mul x0, x9, x10
    lsl x0, x0, #2
    add x0, x0, #256
    mov x1, #1
    bl l_c_take
    str x0, [x19, #C_R_WIT]
    ldr x9, [x19, #C_R_GHS]
    ldr x10, [x19, #C_R_I]
    mul x9, x9, x10
    add x9, x0, x9, lsl #2
    add x9, x9, #127
    and x9, x9, #-128
    str x9, [x19, #C_R_WHT]
    ldr x9, [x19, #C_R_CI]
    cbz x9, 1f
    C_TURN_WEIGHTS C_R_WI, C_R_I
1:  ldr x9, [x19, #C_R_CH]
    cbz x9, 2f
    ldr x0, [x19, #C_R_WHT]
    C_TURN_WEIGHTS C_R_WH, C_R_H
2:  adr x0, l_c_rnn_input
    mov x1, x19
    ldr x2, [x19, #C_R_IPARTS]
    mov x3, #0
    ldr x4, [x19, #C_R_THREADS]
    bl l_c_team
    ldr x2, [x19, #C_R_PARTS]
    ldr x9, [x19, #C_R_B]
    udiv x9, x9, x2
    add x9, x9, #1
    ldr x10, [x19, #C_R_GHS]
    mul x3, x9, x10
    lsl x3, x3, #2
    adr x0, l_c_rnn_rows
    mov x1, x19
    ldr x4, [x19, #C_R_THREADS]
    bl l_c_team
    ldr x0, [x19, #C_R_WIT]
    mov x1, #1
    bl l_c_give
9:  C_DONE

// some sequences of the batch, through all steps. For a step: x19 the job, x20 what the last state
// brings to the gates, x21 how many sequences, x23 what the input brings (and where the gates
// go), x24 the state before, x25 where the new one goes, x26 the step's place in the rest of the
// work, x27 the cell state before, x28 H * 4
    .p2align 4
l_c_rnn_rows:
    C_SAVE
    sub sp, sp, #32
    mov x19, x0
    mov x20, x2
    ldr x9, [x19, #C_R_PARTS]
    ldr x10, [x19, #C_R_B]
    C_PART x22, x21, x1, x9, x10
    ldr x28, [x19, #C_R_H]
    lsl x28, x28, #2
    mul x9, x22, x28
    ldr x24, [x19, #C_R_H0]
    add x24, x24, x9
    ldr x27, [x19, #C_R_C0]
    add x27, x27, x9
    ldr x25, [x19, #C_R_Y]
    add x25, x25, x9
    ldr x23, [x19, #C_R_WORK]
    ldr x10, [x19, #C_R_GHS]
    ldr x11, [x19, #C_R_T]
    ldr x12, [x19, #C_R_B]
    mul x13, x11, x12
    mul x13, x13, x10
    add x26, x23, x13, lsl #2
    add x26, x26, x9
    mul x13, x22, x10
    add x23, x23, x13, lsl #2
    mov x22, x11
1:  ldr x10, [x19, #C_R_GHS]
    mov x0, #101
    mov x1, #111
    mov x2, #111
    mov x3, x21
    mov x4, x10
    ldr x5, [x19, #C_R_H]
    mov x6, x24
    mov x7, x5
    ldr x9, [x19, #C_R_WHT]
    stp x9, x10, [sp]
    stp x20, x10, [sp, #16]
    ldr x9, [x19, #C_R_CH]
    cbnz x9, 2f
    mov x2, #112
    ldr x9, [x19, #C_R_WH]
    stp x9, x5, [sp]
2:  ldr x9, [x19, #C_R_BH]
    cbz x9, 4f
    mov x11, x20
    mov x12, x21
3:  mov x13, x9                     // the bias first
    mov x14, x10
    C_COPY x11, x13, x14
    subs x12, x12, #1
    b.ne 3b
    bl _pk_sgemm_more
    b 5f
4:  bl _pk_sgemm
5:  ldr x9, [x19, #C_R_STEP]
    blr x9
    ldr x9, [x19, #C_R_B]
    mul x10, x9, x28
    mov x24, x25
    add x25, x25, x10
    mov x27, x26
    add x26, x26, x10
    ldr x11, [x19, #C_R_G]
    madd x23, x10, x11, x23
    subs x22, x22, #1
    b.ne 1b
    C_DONE

// LSTM: in, forget and out by sigmoid, new by tanh; cell = forget * cell + in * new; state = out * tanh(cell)
    .p2align 4
l_c_lstm_step:
    stp x29, x30, [sp, #-64]!
    stp x20, x21, [sp, #16]
    stp x22, x23, [sp, #32]
    str x24, [sp, #48]
    mov x22, x26
    mov x24, x27
1:  mov x9, x20                     // one sequence
    mov x10, x23
    mov x11, x28                    // (4 * H numbers, as H * 4 bytes)
    C_ADD x10, x9, x11
    add x20, x20, x28, lsl #2
    tst x28, #31
    b.ne 2f
    mov x0, x23                     // in and forget at once
    mov x1, x23
    lsr x2, x28, #1
    bl _pk_m_sigmoid_f4
    b 3f
2:  mov x0, x23
    mov x1, x23
    lsr x2, x28, #2
    bl l_c_sigmoid
    add x0, x23, x28
    mov x1, x0
    lsr x2, x28, #2
    bl l_c_sigmoid
3:  add x0, x23, x28, lsl #1
    mov x1, x0
    lsr x2, x28, #2
    bl _pk_m_tanh_f4
    add x0, x28, x28, lsl #1
    add x0, x23, x0
    mov x1, x0
    lsr x2, x28, #2
    bl l_c_sigmoid
    mov x9, x23
    add x10, x9, x28
    add x11, x10, x28
    lsr x12, x28, #2
    subs x12, x12, #8
    b.lo 5f
4:  ldp q0, q1, [x9], #32           // in
    ldp q2, q3, [x10], #32          // forget
    ldp q4, q5, [x11], #32          // new
    ldp q6, q7, [x24], #32
    fmul v2.4s, v2.4s, v6.4s
    fmul v3.4s, v3.4s, v7.4s
    fmul v0.4s, v0.4s, v4.4s
    fmul v1.4s, v1.4s, v5.4s
    fadd v0.4s, v2.4s, v0.4s
    fadd v1.4s, v3.4s, v1.4s
    stp q0, q1, [x22], #32
    subs x12, x12, #8
    b.hs 4b
5:  adds x12, x12, #8
    b.eq 7f
6:  ldr s0, [x9], #4
    ldr s2, [x10], #4
    ldr s4, [x11], #4
    ldr s6, [x24], #4
    fmul s2, s2, s6
    fmul s0, s0, s4
    fadd s0, s2, s0
    str s0, [x22], #4
    subs x12, x12, #1
    b.ne 6b
7:  add x23, x23, x28, lsl #2
    subs x21, x21, #1
    b.ne 1b
    ldp x20, x21, [sp, #16]
    ldp x22, x23, [sp, #32]
    ldp x9, x10, [x19, #C_R_T]      // tanh of the cells, kept behind all the cells
    mul x9, x9, x10
    madd x24, x9, x28, x26
    mov x0, x24
    mov x1, x26
    mul x2, x21, x28
    lsr x2, x2, #2
    bl _pk_m_tanh_f4
    add x9, x28, x28, lsl #1
    add x9, x23, x9
    mov x10, x25
    mov x13, x21
8:  lsr x12, x28, #2
    subs x12, x12, #8
    b.lo 82f
81: ldp q0, q1, [x9], #32
    ldp q2, q3, [x24], #32
    fmul v0.4s, v0.4s, v2.4s
    fmul v1.4s, v1.4s, v3.4s
    stp q0, q1, [x10], #32
    subs x12, x12, #8
    b.hs 81b
82: adds x12, x12, #8
    b.eq 84f
83: ldr s0, [x9], #4
    ldr s2, [x24], #4
    fmul s0, s0, s2
    str s0, [x10], #4
    subs x12, x12, #1
    b.ne 83b
84: add x9, x9, x28
    add x9, x9, x28, lsl #1
    subs x13, x13, #1
    b.ne 8b
    ldr x10, [x19, #C_R_CN]         // the last cells are asked for
    cmp x22, #1
    ccmp x10, #0, #4, eq
    b.eq 9f
    ldr x9, [x19, #C_R_B]           // (which rows these are: from where this step's begin)
    ldr x11, [x19, #C_R_T]
    sub x11, x11, #1
    mul x11, x11, x9
    ldr x12, [x19, #C_R_WORK]
    mul x13, x9, x28
    ldr x14, [x19, #C_R_T]
    mul x13, x13, x14
    add x12, x12, x13, lsl #2
    madd x12, x11, x28, x12
    sub x12, x26, x12
    add x10, x10, x12
    mov x9, x26
    mul x11, x21, x28
    lsr x11, x11, #2
    C_COPY x10, x9, x11
9:  ldr x24, [sp, #48]
    ldp x29, x30, [sp], #64
    ret

// GRU: reset and update by sigmoid; new = tanh(input's + reset * hidden's); state = (state - new) * update + new.
// Kept beside the gates: the hidden state's part of new
    .p2align 4
l_c_gru_step:
    stp x29, x30, [sp, #-80]!
    stp x20, x21, [sp, #16]
    stp x22, x23, [sp, #32]
    stp x24, x25, [sp, #48]
    str x26, [sp, #64]
1:  mov x9, x20
    mov x10, x23
    lsr x11, x28, #1                // reset and update
    C_ADD x10, x9, x11
    tst x28, #31
    b.ne 2f
    mov x0, x23
    mov x1, x23
    lsr x2, x28, #1
    bl _pk_m_sigmoid_f4
    b 3f
2:  mov x0, x23
    mov x1, x23
    lsr x2, x28, #2
    bl l_c_sigmoid
    add x0, x23, x28
    mov x1, x0
    lsr x2, x28, #2
    bl l_c_sigmoid
3:  mov x9, x23
    add x10, x20, x28, lsl #1
    add x11, x23, x28, lsl #1
    lsr x12, x28, #2
    subs x12, x12, #4
    b.lo 5f
4:  ldr q0, [x9], #16
    ldr q1, [x10], #16
    ldr q2, [x11]
    str q1, [x26], #16
    fmul v0.4s, v1.4s, v0.4s
    fadd v0.4s, v2.4s, v0.4s
    str q0, [x11], #16
    subs x12, x12, #4
    b.hs 4b
5:  adds x12, x12, #4
    b.eq 7f
6:  ldr s0, [x9], #4
    ldr s1, [x10], #4
    ldr s2, [x11]
    str s1, [x26], #4
    fmul s0, s1, s0
    fadd s0, s2, s0
    str s0, [x11], #4
    subs x12, x12, #1
    b.ne 6b
7:  add x0, x23, x28, lsl #1
    mov x1, x0
    lsr x2, x28, #2
    bl _pk_m_tanh_f4
    add x9, x23, x28
    add x10, x9, x28
    lsr x12, x28, #2
    subs x12, x12, #4
    b.lo 82f
81: ldr q0, [x9], #16               // update
    ldr q1, [x10], #16              // new
    ldr q2, [x24], #16              // the state before
    fsub v2.4s, v2.4s, v1.4s
    fmul v2.4s, v2.4s, v0.4s
    fadd v2.4s, v2.4s, v1.4s
    str q2, [x25], #16
    subs x12, x12, #4
    b.hs 81b
82: adds x12, x12, #4
    b.eq 84f
83: ldr s0, [x9], #4
    ldr s1, [x10], #4
    ldr s2, [x24], #4
    fsub s2, s2, s1
    fmul s2, s2, s0
    fadd s2, s2, s1
    str s2, [x25], #4
    subs x12, x12, #1
    b.ne 83b
84: add x9, x28, x28, lsl #1
    add x20, x20, x9
    add x23, x23, x9
    subs x21, x21, #1
    b.ne 1b
    ldr x26, [sp, #64]
    ldp x24, x25, [sp, #48]
    ldp x22, x23, [sp, #32]
    ldp x20, x21, [sp, #16]
    ldp x29, x30, [sp], #80
    ret

// the plain ones: state = tanh or relu of the two parts together
    .p2align 4
l_c_rnn_tanh_step:
    mov x9, x20
    mov x10, x23
    mul x11, x21, x28
    lsr x11, x11, #2
    mov x2, x11
    C_ADD x10, x9, x11
    mov x0, x25
    mov x1, x23
    b _pk_m_tanh_f4
    .p2align 4
l_c_rnn_relu_step:
    mov x9, x20
    mov x10, x23
    mul x11, x21, x28
    lsr x11, x11, #2
    mov x2, x11
    C_ADD x10, x9, x11
    mov x0, x25
    mov x1, x23
    b _pk_n_relu

// ---- the way back ----------------------------------------------------------------------------------------

    .p2align 4
l_c_rnn_back:
    C_SAVE
    sub sp, sp, #C_R_JOB
    mov x19, sp
    bl l_c_rnn_job
    cbz x0, 9f
    ldp x9, x10, [x19, #C_R_T]
    mul x9, x9, x10
    ldr x10, [x19, #C_R_GHS]
    mul x9, x9, x10
    lsl x20, x9, #2
    ldr x9, [x19, #C_R_G]
    cmp x9, #3
    cinc x9, xzr, eq
    add x9, x9, #1
    mul x0, x20, x9
    mov x1, #1
    bl l_c_take
    str x0, [x19, #C_R_GG]
    ldr x9, [x19, #C_R_G]
    add x10, x0, x20
    cmp x9, #3
    csel x10, x10, x0, eq
    str x10, [x19, #C_R_GGI]
    ldr x2, [x19, #C_R_PARTS]
    ldr x9, [x19, #C_R_B]
    udiv x9, x9, x2
    add x9, x9, #1
    ldr x10, [x19, #C_R_H]
    mul x9, x9, x10
    add x9, x9, x9, lsl #1
    lsl x3, x9, #2                  // room for three states of these sequences
    adr x0, l_c_rnn_back_rows
    mov x1, x19
    ldr x4, [x19, #C_R_THREADS]
    bl l_c_team
    ldr x9, [x19, #C_R_WPARTS]      // then the weights', and the input's
    ldr x2, [x19, #C_R_IPARTS]
    add x2, x2, x9, lsl #1
    ldr x10, [x19, #C_R_GHS]
    udiv x10, x10, x9
    add x10, x10, #33
    ldr x11, [x19, #C_R_H]
    mul x3, x10, x11
    lsl x3, x3, #2
    adr x0, l_c_rnn_back_weights
    mov x1, x19
    ldr x4, [x19, #C_R_THREADS]
    bl l_c_team
    ldr x0, [x19, #C_R_GG]
    mov x1, #1
    bl l_c_give
9:  C_DONE

// some sequences, from the last step to the first. For a step: x19 the job, x20 the gradient of the
// state, and behind it of the cell (LSTM) or what goes straight to the state before (GRU), x21 how
// many sequences, x22 the step, x23 the gates, x24 the state before, x25 the state, x26 the step's
// place in the rest of the work, x27 where the gradient of the gates goes, x28 H * 4
    .p2align 4
l_c_rnn_back_rows:
    C_SAVE
    sub sp, sp, #48
    mov x19, x0
    mov x20, x2
    ldr x9, [x19, #C_R_PARTS]
    ldr x10, [x19, #C_R_B]
    C_PART x11, x21, x1, x9, x10
    ldr x28, [x19, #C_R_H]
    lsl x28, x28, #2
    mul x9, x11, x28
    str x9, [sp, #32]               // where these sequences are in a state
    ldr x22, [x19, #C_R_T]
    mul x12, x10, x28               // a step of states
    sub x13, x22, #1
    madd x14, x13, x12, x9
    ldr x25, [x19, #C_R_Y]
    add x25, x25, x14
    mul x15, x22, x12
    ldr x16, [x19, #C_R_G]
    ldr x23, [x19, #C_R_WORK]
    madd x26, x15, x16, x23
    add x26, x26, x14
    madd x23, x14, x16, x23
    ldr x27, [x19, #C_R_GG]
    madd x27, x14, x16, x27
    ldr x13, [x19, #C_R_GY]         // the gradient of the last state
    add x13, x13, x14
    mul x15, x21, x28
    add x14, x20, x15
    lsr x15, x15, #2
    mov x10, x20
    mov x16, x15
    C_COPY x10, x13, x16
    ldr x13, [x19, #C_R_GHN]
    cbz x13, 1f
    add x13, x13, x9
    mov x10, x20
    mov x16, x15
    C_ADD x10, x13, x16
1:  movi v31.2d, #0
    mov x10, x14
    mov x16, x15
    C_ZEROS x10, x16
    ldr x13, [x19, #C_R_GCN]
    cbz x13, 2f
    add x13, x13, x9
    mov x10, x14
    mov x16, x15
    C_COPY x10, x13, x16
2:  sub x22, x22, #1                // a step
    ldr x12, [x19, #C_R_B]
    mul x12, x12, x28
    sub x24, x25, x12
    cbnz x22, 3f
    ldr x24, [x19, #C_R_H0]
    ldr x9, [sp, #32]
    add x24, x24, x9
3:  ldr x9, [x19, #C_R_STEP]
    blr x9
    cbnz x22, 4f
    ldr x9, [x19, #C_R_GH0]
    cbz x9, 5f
4:  ldr x9, [x19, #C_R_WH]          // what the state before brought to the gates
    ldr x7, [x19, #C_R_GHS]
    ldr x4, [x19, #C_R_H]
    stp x9, x4, [sp]
    mul x9, x21, x28
    add x9, x20, x9, lsl #1
    stp x9, x4, [sp, #16]
    mov x0, #101
    mov x1, #111
    mov x2, #111
    mov x3, x21
    mov x5, x7
    mov x6, x27
    bl _pk_sgemm
5:  mul x9, x21, x28
    add x10, x20, x9                // second (GRU)
    add x11, x10, x9                // third: that product
    lsr x9, x9, #2
    ldr x13, [x19, #C_R_G]
    ldr x14, [sp, #32]
    cbz x22, 7f
    ldr x12, [x19, #C_R_B]          // and the gradient of the state before: what came from outside,
    mul x12, x12, x28
    ldr x15, [x19, #C_R_GY]
    add x15, x15, x14
    sub x16, x22, #1
    madd x15, x16, x12, x15
    mov x16, x20
    mov x17, x9
    C_COPY x16, x15, x17
    cmp x13, #3
    b.ne 6f
    mov x16, x20                    // what went straight there,
    mov x17, x9
    C_ADD x16, x10, x17
6:  mov x16, x20                    // and that
    C_ADD x16, x11, x9
    mov x25, x24
    sub x26, x26, x12
    ldr x13, [x19, #C_R_G]
    msub x23, x12, x13, x23
    msub x27, x12, x13, x27
    b 2b
7:  ldr x15, [x19, #C_R_GH0]        // the states before the first step
    cbz x15, 8f
    add x15, x15, x14
    mov x16, x15
    mov x17, x9
    C_COPY x16, x11, x17
    cmp x13, #3
    b.ne 8f
    mov x16, x15
    mov x17, x9
    mov x12, x10
    C_ADD x16, x12, x17
8:  ldr x15, [x19, #C_R_GC0]
    cmp x13, #4
    ccmp x15, #0, #4, eq
    b.eq 9f
    add x15, x15, x14
    C_COPY x15, x10, x9
9:  C_DONE

// PyTorch takes tanh's gradients 8 at a time, and what is left over of a run one by one, rounded
// once less. A step's cells are one run over the whole batch; the gate in the middle is a run for
// each sequence. (With H a multiple of 8 nothing is left over, and only then is a batch shared
// among threads.)

    .p2align 4
l_c_lstm_back_step:
    stp x29, x30, [sp, #-80]!
    stp x20, x21, [sp, #16]
    stp x22, x23, [sp, #32]
    stp x24, x26, [sp, #48]
    str x27, [sp, #64]
    ldp x9, x10, [x19, #C_R_T]      // the cell state before: of the step before, or the first
    mul x11, x10, x28
    sub x24, x26, x11
    cbnz x22, 1f
    ldr x24, [x19, #C_R_C0]
    ldr x12, [x19, #C_R_PARTS]
    cmp x12, #1
    b.eq 1f
    ldr x12, [x19, #C_R_WORK]       // (which rows these are)
    ldr x13, [x19, #C_R_GHS]
    mul x13, x13, x9
    mul x13, x13, x10
    add x12, x12, x13, lsl #2
    sub x12, x26, x12
    add x24, x24, x12
1:  mul x9, x9, x11
    add x9, x26, x9                 // tanh of the cells
    mul x10, x21, x28
    add x10, x20, x10               // the gradient of the cells
    lsr x22, x28, #2                // H
    mul x8, x21, x22
    and x8, x8, #-8                 // whole vectors of the batch
    fmov v31.4s, #1.0
2:  mov x1, x23                     // one sequence: the four gates,
    add x2, x1, x28
    add x3, x2, x28
    add x4, x3, x28
    mov x11, x27                    // and their gradients
    add x12, x11, x28
    add x13, x12, x28
    add x14, x13, x28
    subs x15, x22, #8
    b.lo 4f
    .p2align 4
3:  cmp x8, #8
    b.lt 4f
    ldp q0, q1, [x20], #32          // the state's
    ldp q2, q3, [x9], #32           // tanh of the cell
    ldp q4, q5, [x4], #32           // out
    ldp q6, q7, [x10]               // the cell's
    fmul v16.4s, v0.4s, v2.4s       // out: g * tanh(cell), then g * (1 - out) * out
    fmul v17.4s, v1.4s, v3.4s
    fsub v18.4s, v31.4s, v4.4s
    fsub v19.4s, v31.4s, v5.4s
    fmul v0.4s, v0.4s, v4.4s        // the cell: g * out * (1 - tanh(cell) squared), and more
    fmul v1.4s, v1.4s, v5.4s
    fmul v16.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v19.4s
    fmul v2.4s, v2.4s, v2.4s
    fmul v3.4s, v3.4s, v3.4s
    fmul v16.4s, v16.4s, v4.4s
    fmul v17.4s, v17.4s, v5.4s
    fsub v2.4s, v31.4s, v2.4s
    fsub v3.4s, v31.4s, v3.4s
    fmul v0.4s, v0.4s, v2.4s
    fmul v1.4s, v1.4s, v3.4s
    stp q16, q17, [x14], #32
    fadd v6.4s, v6.4s, v0.4s
    fadd v7.4s, v7.4s, v1.4s
    ldp q0, q1, [x1], #32           // in
    ldp q2, q3, [x2], #32           // forget
    ldp q4, q5, [x3], #32           // new
    ldp q16, q17, [x24], #32        // the cell before
    fmul v18.4s, v6.4s, v4.4s       // in: g * new * (1 - in) * in
    fmul v19.4s, v7.4s, v5.4s
    fsub v20.4s, v31.4s, v0.4s
    fsub v21.4s, v31.4s, v1.4s
    fmul v22.4s, v6.4s, v16.4s      // forget: g * cell before * (1 - forget) * forget
    fmul v23.4s, v7.4s, v17.4s
    fsub v24.4s, v31.4s, v2.4s
    fsub v25.4s, v31.4s, v3.4s
    fmul v26.4s, v6.4s, v0.4s       // new: g * in * (1 - new squared)
    fmul v27.4s, v7.4s, v1.4s
    fmul v4.4s, v4.4s, v4.4s
    fmul v5.4s, v5.4s, v5.4s
    fmul v18.4s, v18.4s, v20.4s
    fmul v19.4s, v19.4s, v21.4s
    fmul v22.4s, v22.4s, v24.4s
    fmul v23.4s, v23.4s, v25.4s
    fsub v4.4s, v31.4s, v4.4s
    fsub v5.4s, v31.4s, v5.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v1.4s
    fmul v22.4s, v22.4s, v2.4s
    fmul v23.4s, v23.4s, v3.4s
    fmul v26.4s, v26.4s, v4.4s
    fmul v27.4s, v27.4s, v5.4s
    fmul v6.4s, v6.4s, v2.4s        // and on to the cell before: g * forget
    fmul v7.4s, v7.4s, v3.4s
    stp q18, q19, [x11], #32
    stp q22, q23, [x12], #32
    stp q26, q27, [x13], #32
    stp q6, q7, [x10], #32
    sub x8, x8, #8
    subs x15, x15, #8
    b.hs 3b
4:  adds x15, x15, #8
    b.eq 6f
5:  ldr s0, [x20], #4               // the same, one by one
    ldr s2, [x9], #4
    ldr s4, [x4], #4
    ldr s6, [x10]
    fmul s16, s0, s2
    fsub s18, s31, s4
    fmul s0, s0, s4
    fmul s16, s16, s18
    fmul s16, s16, s4
    fmul s3, s2, s2
    fsub s3, s31, s3
    cmp x8, #0
    b.gt 51f
    fmsub s3, s2, s2, s31           // (what is left over of the batch)
51: sub x8, x8, #1
    fmul s0, s0, s3
    str s16, [x14], #4
    fadd s6, s6, s0
    ldr s0, [x1], #4
    ldr s2, [x2], #4
    ldr s4, [x3], #4
    ldr s16, [x24], #4
    fmul s18, s6, s4
    fsub s20, s31, s0
    fmul s22, s6, s16
    fsub s24, s31, s2
    fmul s26, s6, s0
    fmul s5, s4, s4
    fsub s5, s31, s5
    and x7, x22, #7
    cmp x15, x7
    b.hi 52f
    fmsub s5, s4, s4, s31           // (what is left over of the sequence)
52: fmov s4, s5
    fmul s18, s18, s20
    fmul s22, s22, s24
    fmul s18, s18, s0
    fmul s22, s22, s2
    fmul s26, s26, s4
    fmul s6, s6, s2
    str s18, [x11], #4
    str s22, [x12], #4
    str s26, [x13], #4
    str s6, [x10], #4
    subs x15, x15, #1
    b.ne 5b
6:  add x23, x23, x28, lsl #2
    add x27, x27, x28, lsl #2
    subs x21, x21, #1
    b.ne 2b
    ldr x27, [sp, #64]
    ldp x24, x26, [sp, #48]
    ldp x22, x23, [sp, #32]
    ldp x20, x21, [sp, #16]
    ldp x29, x30, [sp], #80
    ret

    .p2align 4
l_c_gru_back_step:
    stp x29, x30, [sp, #-80]!
    stp x20, x21, [sp, #16]
    stp x22, x23, [sp, #32]
    stp x24, x26, [sp, #48]
    str x27, [sp, #64]
    ldr x16, [x19, #C_R_GG]         // the other gradient, for the input's part
    ldr x17, [x19, #C_R_GGI]
    sub x16, x17, x16
    mul x10, x21, x28
    add x10, x20, x10               // what goes straight to the state before
    lsr x22, x28, #2
    mul x8, x21, x22
    and x8, x8, #-8
    fmov v31.4s, #1.0
2:  mov x1, x23                     // reset, update, new
    add x2, x1, x28
    add x3, x2, x28
    mov x11, x27
    add x12, x11, x28
    add x13, x12, x28
    subs x15, x22, #4
    b.lo 4f
3:  cmp x8, #4
    b.lt 4f
    ldr q0, [x20], #16              // g
    ldr q1, [x1], #16               // reset
    ldr q2, [x2], #16               // update
    ldr q3, [x3], #16               // new
    ldr q4, [x24], #16              // the state before
    ldr q5, [x26], #16              // the hidden state's part of new
    fmul v6.4s, v0.4s, v2.4s        // straight on: g * update
    fsub v7.4s, v4.4s, v3.4s
    fsub v16.4s, v0.4s, v6.4s       // new: what is left of g,
    fmul v7.4s, v0.4s, v7.4s        // update: g * (state before - new)
    fmul v17.4s, v3.4s, v3.4s
    fsub v18.4s, v31.4s, v2.4s
    fsub v17.4s, v31.4s, v17.4s
    fmul v7.4s, v7.4s, v18.4s
    fmul v16.4s, v16.4s, v17.4s     // * (1 - new squared)
    fmul v7.4s, v7.4s, v2.4s
    fmul v19.4s, v16.4s, v5.4s      // reset
    fsub v20.4s, v31.4s, v1.4s
    fmul v21.4s, v16.4s, v1.4s      // the hidden state's part
    fmul v19.4s, v19.4s, v20.4s
    fmul v19.4s, v19.4s, v1.4s
    str q6, [x10], #16
    str q19, [x11, x16]
    str q19, [x11], #16
    str q7, [x12, x16]
    str q7, [x12], #16
    str q16, [x13, x16]
    str q21, [x13], #16
    sub x8, x8, #4
    subs x15, x15, #4
    b.hs 3b
4:  adds x15, x15, #4
    b.eq 6f
5:  ldr s0, [x20], #4
    ldr s1, [x1], #4
    ldr s2, [x2], #4
    ldr s3, [x3], #4
    ldr s4, [x24], #4
    ldr s5, [x26], #4
    fmul s6, s0, s2
    fsub s7, s4, s3
    fsub s16, s0, s6
    fmul s7, s0, s7
    fmul s17, s3, s3
    fsub s18, s31, s2
    fsub s17, s31, s17
    cmp x8, #0
    b.gt 51f
    fmsub s17, s3, s3, s31
51: sub x8, x8, #1
    fmul s7, s7, s18
    fmul s16, s16, s17
    fmul s7, s7, s2
    fmul s19, s16, s5
    fsub s20, s31, s1
    fmul s21, s16, s1
    fmul s19, s19, s20
    fmul s19, s19, s1
    str s6, [x10], #4
    str s19, [x11, x16]
    str s19, [x11], #4
    str s7, [x12, x16]
    str s7, [x12], #4
    str s16, [x13, x16]
    str s21, [x13], #4
    subs x15, x15, #1
    b.ne 5b
6:  add x9, x28, x28, lsl #1
    add x23, x23, x9
    add x27, x27, x9
    subs x21, x21, #1
    b.ne 2b
    ldr x27, [sp, #64]
    ldp x24, x26, [sp, #48]
    ldp x22, x23, [sp, #32]
    ldp x20, x21, [sp, #16]
    ldp x29, x30, [sp], #80
    ret

    .p2align 4
l_c_rnn_tanh_back_step:
    mov x0, x27
    mov x1, x20
    mov x2, x25
    mul x3, x21, x28
    lsr x3, x3, #2
    b _pk_n_tanh_back
    .p2align 4
l_c_rnn_relu_back_step:
    mov x0, x27
    mov x1, x20
    mov x2, x25
    mul x3, x21, x28
    lsr x3, x3, #2
    b _pk_n_relu_back

// l_c_down(x0 to, x1 a table, x2 bytes from row to row, x3 rows, x4 columns): the sum of each
// column, in PyTorch's order, added to what is at `to`
    .p2align 4
l_c_down:
    stp x29, x30, [sp, #-64]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    str x23, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
1:  subs x23, x23, #32
    b.lo 2f
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    bl _pk_s_vecs_f4
    add x19, x19, #128
    add x20, x20, #128
    b 1b
2:  add x23, x23, #32
3:  subs x23, x23, #8
    b.lo 4f
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    bl _pk_s_vec_f4
    add x19, x19, #32
    add x20, x20, #32
    b 3b
4:  adds x23, x23, #8
    b.eq 6f
5:  mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    bl _pk_s_col_f4
    add x19, x19, #4
    add x20, x20, #4
    subs x23, x23, #1
    b.ne 5b
6:  ldr x23, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

// the gradients of the weights, part by part: first the hidden state's, then the input's, then x's
    .p2align 4
l_c_rnn_back_weights:
    C_SAVE
    sub sp, sp, #32
    mov x19, x0
    mov x20, x2
    ldr x9, [x19, #C_R_WPARTS]
    subs x10, x1, x9, lsl #1
    b.hs 20f
    cmp x1, x9
    cset x27, hs
    csel x10, x9, xzr, hs
    sub x10, x1, x10
    ldr x11, [x19, #C_R_GHS]
    C_PART x21, x22, x10, x9, x11   // from this gate on, so many
    add x12, x21, x22
    and x21, x21, #-32
    cmp x12, x11
    and x13, x12, #-32
    csel x12, x12, x13, eq
    sub x22, x12, x21
    cbnz x27, 10f
    ldr x23, [x19, #C_R_GWH]
    ldr x24, [x19, #C_R_GBH]
    ldr x28, [x19, #C_R_H]
    cbz x24, 1f
    add x24, x24, x21, lsl #2
    mov x0, x24
    lsl x1, x22, #2
    bl _bzero
1:  cbz x23, 2f
    mul x9, x21, x28
    add x23, x23, x9, lsl #2
2:  ldr x25, [x19, #C_R_T]
    mov x27, x23                    // the last step's goes straight there
3:  sub x25, x25, #1
    ldr x9, [x19, #C_R_B]
    mul x10, x25, x9
    ldr x11, [x19, #C_R_GHS]
    mul x10, x10, x11
    ldr x26, [x19, #C_R_GG]
    add x26, x26, x10, lsl #2
    add x26, x26, x21, lsl #2
    cbz x23, 6f
    ldr x10, [x19, #C_R_H0]
    cbz x25, 4f
    sub x10, x25, #1
    mul x10, x10, x9
    mul x10, x10, x28
    ldr x12, [x19, #C_R_Y]
    add x10, x12, x10, lsl #2
4:  stp x10, x28, [sp]
    stp x27, x28, [sp, #16]
    mov x0, #101
    mov x1, #112
    mov x2, #111
    mov x3, x22
    mov x4, x28
    mov x5, x9
    mov x6, x26
    mov x7, x11
    bl _pk_sgemm
    cmp x27, x23
    b.eq 5f
    mov x9, x23
    mov x10, x20
    mul x11, x22, x28
    C_ADD x9, x10, x11
5:  mov x27, x20
6:  cbz x24, 8f                     // the bias: each step's sum by itself, too
    ldr x0, [x19, #C_R_T]
    sub x0, x0, #1
    cmp x25, x0
    b.ne 62f
    mov x0, x24
    mov x1, x26
    ldr x2, [x19, #C_R_GHS]
    lsl x2, x2, #2
    ldr x3, [x19, #C_R_B]
    mov x4, x22
    bl l_c_down
    b 8f
62: mov x0, x20
    lsl x1, x22, #2
    bl _bzero
    mov x0, x20
    mov x1, x26
    ldr x2, [x19, #C_R_GHS]
    lsl x2, x2, #2
    ldr x3, [x19, #C_R_B]
    mov x4, x22
    bl l_c_down
    mov x9, x24
    mov x10, x20
    mov x11, x22
    C_ADD x9, x10, x11
8:  cbnz x25, 3b
    C_DONE
10: ldp x23, x24, [x19, #C_R_T]     // the input's: all steps in one
    mul x23, x23, x24
    ldr x26, [x19, #C_R_GGI]
    add x26, x26, x21, lsl #2
    ldr x9, [x19, #C_R_GWI]
    cbz x9, 11f
    ldr x4, [x19, #C_R_I]
    ldr x10, [x19, #C_R_X]
    stp x10, x4, [sp]
    mul x10, x21, x4
    add x9, x9, x10, lsl #2
    stp x9, x4, [sp, #16]
    mov x0, #101
    mov x1, #112
    mov x2, #111
    mov x3, x22
    mov x5, x23
    mov x6, x26
    ldr x7, [x19, #C_R_GHS]
    bl _pk_sgemm
11: ldr x24, [x19, #C_R_GBI]
    cbz x24, 12f
    add x24, x24, x21, lsl #2
    mov x0, x24
    lsl x1, x22, #2
    bl _bzero
    mov x0, x24
    mov x1, x26
    ldr x2, [x19, #C_R_GHS]
    lsl x2, x2, #2
    mov x3, x23
    mov x4, x22
    bl l_c_down
12: C_DONE
20: ldr x24, [x19, #C_R_GX]         // the input itself
    cbz x24, 21f
    ldp x9, x11, [x19, #C_R_T]
    mul x9, x9, x11
    ldr x11, [x19, #C_R_IPARTS]
    C_PART x21, x22, x10, x11, x9
    ldr x4, [x19, #C_R_I]
    ldr x7, [x19, #C_R_GHS]
    ldr x9, [x19, #C_R_WI]
    stp x9, x4, [sp]
    mul x9, x21, x4
    add x9, x24, x9, lsl #2
    stp x9, x4, [sp, #16]
    ldr x6, [x19, #C_R_GGI]
    mul x9, x21, x7
    add x6, x6, x9, lsl #2
    mov x0, #101
    mov x1, #111
    mov x2, #111
    mov x3, x22
    mov x5, x7
    bl _pk_sgemm
21: C_DONE
