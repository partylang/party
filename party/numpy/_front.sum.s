// Sums of float32 and float64 in PyTorch's order, so that the last bit is PyTorch's. (NumPy's
// order is another one: pk_pw in _front.types.s.)
//
// Four sums run side by side; after every 16 steps (more for long ones) each is put away into a
// sum of the next level, those after as many again into the next, four levels in all, so that a
// small number is never added to a large total. The four are then added together.

    .text

.macro S_ADDS V, R, a, b
    fadd \R\a, \R\a, \R\b
.endm

// Ls_four_<name>(x0 p, x1 from row to row, x2 from column to column, x3 how many rows): the sums
// of four columns one number wide, in v16 to v19.
.macro S_FOUR name, V, R, add
    .p2align 4
Ls_four_\name:
    movi v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    cbz x3, 9f
    movi v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0
    movi v24.2d, #0
    movi v25.2d, #0
    movi v26.2d, #0
    movi v27.2d, #0
    movi v28.2d, #0
    movi v29.2d, #0
    movi v30.2d, #0
    movi v31.2d, #0
    mov x9, #4                  // how many steps before a sum is put away: 2 to this
    cmp x3, #2
    b.ls 1f
    sub x10, x3, #1
    clz x10, x10
    mov x11, #64
    sub x10, x11, x10
    lsr x10, x10, #2
    cmp x10, x9
    csel x9, x10, x9, hi
1:  mov x10, #1
    lsl x10, x10, x9            // the steps
    sub x11, x10, #1
    lsl x11, x11, x9            // the mask of level 1
    lsl x16, x2, #1
    add x15, x2, x2, lsl #1     // three columns on
    mov x12, #0                 // rows done
2:  add x13, x12, x10
    cmp x13, x3
    b.hi 5f
    mov x14, x10
3:  ldr \R\()0, [x0]
    ldr \R\()1, [x0, x2]
    ldr \R\()2, [x0, x16]
    ldr \R\()3, [x0, x15]
    add x0, x0, x1
    \add \V, \R, 16, 0
    \add \V, \R, 17, 1
    \add \V, \R, 18, 2
    \add \V, \R, 19, 3
    subs x14, x14, #1
    b.ne 3b
    mov x12, x13
    \add \V, \R, 20, 16
    \add \V, \R, 21, 17
    \add \V, \R, 22, 18
    \add \V, \R, 23, 19
    movi v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    tst x12, x11
    b.ne 2b
    \add \V, \R, 24, 20
    \add \V, \R, 25, 21
    \add \V, \R, 26, 22
    \add \V, \R, 27, 23
    movi v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0
    lsl x14, x11, x9
    tst x12, x14
    b.ne 2b
    \add \V, \R, 28, 24
    \add \V, \R, 29, 25
    \add \V, \R, 30, 26
    \add \V, \R, 31, 27
    movi v24.2d, #0
    movi v25.2d, #0
    movi v26.2d, #0
    movi v27.2d, #0
    b 2b
5:  subs x14, x3, x12           // the rows left over
    b.eq 7f
6:  ldr \R\()0, [x0]
    ldr \R\()1, [x0, x2]
    ldr \R\()2, [x0, x16]
    ldr \R\()3, [x0, x15]
    add x0, x0, x1
    \add \V, \R, 16, 0
    \add \V, \R, 17, 1
    \add \V, \R, 18, 2
    \add \V, \R, 19, 3
    subs x14, x14, #1
    b.ne 6b
7:  \add \V, \R, 16, 20
    \add \V, \R, 17, 21
    \add \V, \R, 18, 22
    \add \V, \R, 19, 23
    \add \V, \R, 16, 24
    \add \V, \R, 17, 25
    \add \V, \R, 18, 26
    \add \V, \R, 19, 27
    \add \V, \R, 16, 28
    \add \V, \R, 17, 29
    \add \V, \R, 18, 30
    \add \V, \R, 19, 31
9:  ret

// Ls_one_<name>(x0 p, x1 from row to row, x3 how many rows): the sum of one column, in v16: four
// rows at a time are taken as four columns
    .p2align 4
Ls_one_\name:
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov x21, x1
    and x20, x3, #3
    lsr x3, x3, #2
    madd x19, x3, x1, x0
    madd x19, x3, x1, x19
    madd x19, x3, x1, x19
    madd x19, x3, x1, x19       // where the rows left over are
    mov x2, x1
    lsl x1, x1, #2
    bl Ls_four_\name
    cbz x20, 2f
1:  ldr \R\()0, [x19]
    add x19, x19, x21
    \add \V, \R, 16, 0
    subs x20, x20, #1
    b.ne 1b
2:  \add \V, \R, 16, 17
    \add \V, \R, 16, 18
    \add \V, \R, 16, 19
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
.endm

// The same with columns of 32 bytes, which is what PyTorch calls a vector: two registers each.
// Ls_wide_<V>(x0 p, x1 from row to row, x2 from column to column, x3 how many rows): the sums of
// four of them, in v16 to v23. The levels above the second are kept in memory.
.macro S_NIL a, b, c, d, e, f, g, h
    movi v\a\().2d, #0
    movi v\b\().2d, #0
    movi v\c\().2d, #0
    movi v\d\().2d, #0
    movi v\e\().2d, #0
    movi v\f\().2d, #0
    movi v\g\().2d, #0
    movi v\h\().2d, #0
.endm
.macro S_ROW V
    ldp q0, q1, [x0]
    ldp q2, q3, [x4]
    ldp q4, q5, [x5]
    ldp q6, q7, [x6]
    add x0, x0, x1
    add x4, x4, x1
    add x5, x5, x1
    add x6, x6, x1
    fadd v16.\V, v16.\V, v0.\V
    fadd v17.\V, v17.\V, v1.\V
    fadd v18.\V, v18.\V, v2.\V
    fadd v19.\V, v19.\V, v3.\V
    fadd v20.\V, v20.\V, v4.\V
    fadd v21.\V, v21.\V, v5.\V
    fadd v22.\V, v22.\V, v6.\V
    fadd v23.\V, v23.\V, v7.\V
.endm
// the eight sums from register `from` on added to those in memory at `at`, and back there
.macro S_PUT V, from, at
    ldp q0, q1, [sp, #\at]
    ldp q2, q3, [sp, #\at + 32]
    ldp q4, q5, [sp, #\at + 64]
    ldp q6, q7, [sp, #\at + 96]
    .if \from == 24
    fadd v0.\V, v0.\V, v24.\V
    fadd v1.\V, v1.\V, v25.\V
    fadd v2.\V, v2.\V, v26.\V
    fadd v3.\V, v3.\V, v27.\V
    fadd v4.\V, v4.\V, v28.\V
    fadd v5.\V, v5.\V, v29.\V
    fadd v6.\V, v6.\V, v30.\V
    fadd v7.\V, v7.\V, v31.\V
    .endif
    stp q0, q1, [sp, #\at]
    stp q2, q3, [sp, #\at + 32]
    stp q4, q5, [sp, #\at + 64]
    stp q6, q7, [sp, #\at + 96]
.endm
.macro S_GET V, at
    ldp q0, q1, [sp, #\at]
    ldp q2, q3, [sp, #\at + 32]
    ldp q4, q5, [sp, #\at + 64]
    ldp q6, q7, [sp, #\at + 96]
    fadd v16.\V, v16.\V, v0.\V
    fadd v17.\V, v17.\V, v1.\V
    fadd v18.\V, v18.\V, v2.\V
    fadd v19.\V, v19.\V, v3.\V
    fadd v20.\V, v20.\V, v4.\V
    fadd v21.\V, v21.\V, v5.\V
    fadd v22.\V, v22.\V, v6.\V
    fadd v23.\V, v23.\V, v7.\V
.endm
.macro S_ZERO at
    stp xzr, xzr, [sp, #\at]
    stp xzr, xzr, [sp, #\at + 16]
    stp xzr, xzr, [sp, #\at + 32]
    stp xzr, xzr, [sp, #\at + 48]
    stp xzr, xzr, [sp, #\at + 64]
    stp xzr, xzr, [sp, #\at + 80]
    stp xzr, xzr, [sp, #\at + 96]
    stp xzr, xzr, [sp, #\at + 112]
.endm
.macro S_WIDE V
    .p2align 4
Ls_wide_\V:
    S_NIL 16, 17, 18, 19, 20, 21, 22, 23
    cbz x3, 9f
    sub sp, sp, #256                // levels 2 and 3
    S_ZERO 0
    S_ZERO 128
    S_NIL 24, 25, 26, 27, 28, 29, 30, 31
    add x4, x0, x2
    add x5, x4, x2
    add x6, x5, x2
    mov x9, #4                      // as in Ls_four
    cmp x3, #2
    b.ls 1f
    sub x10, x3, #1
    clz x10, x10
    mov x11, #64
    sub x10, x11, x10
    lsr x10, x10, #2
    cmp x10, x9
    csel x9, x10, x9, hi
1:  mov x10, #1
    lsl x10, x10, x9
    sub x11, x10, #1
    lsl x11, x11, x9
    mov x12, #0
2:  add x13, x12, x10
    cmp x13, x3
    b.hi 5f
    mov x14, x10
3:  S_ROW \V
    subs x14, x14, #1
    b.ne 3b
    mov x12, x13
    fadd v24.\V, v24.\V, v16.\V
    fadd v25.\V, v25.\V, v17.\V
    fadd v26.\V, v26.\V, v18.\V
    fadd v27.\V, v27.\V, v19.\V
    fadd v28.\V, v28.\V, v20.\V
    fadd v29.\V, v29.\V, v21.\V
    fadd v30.\V, v30.\V, v22.\V
    fadd v31.\V, v31.\V, v23.\V
    S_NIL 16, 17, 18, 19, 20, 21, 22, 23
    tst x12, x11
    b.ne 2b
    S_PUT \V, 24, 0
    S_NIL 24, 25, 26, 27, 28, 29, 30, 31
    lsl x14, x11, x9
    tst x12, x14
    b.ne 2b
    ldp q24, q25, [sp]
    ldp q26, q27, [sp, #32]
    ldp q28, q29, [sp, #64]
    ldp q30, q31, [sp, #96]
    S_PUT \V, 24, 128
    S_ZERO 0
    S_NIL 24, 25, 26, 27, 28, 29, 30, 31
    b 2b
5:  subs x14, x3, x12
    b.eq 7f
6:  S_ROW \V
    subs x14, x14, #1
    b.ne 6b
7:  fadd v16.\V, v16.\V, v24.\V
    fadd v17.\V, v17.\V, v25.\V
    fadd v18.\V, v18.\V, v26.\V
    fadd v19.\V, v19.\V, v27.\V
    fadd v20.\V, v20.\V, v28.\V
    fadd v21.\V, v21.\V, v29.\V
    fadd v22.\V, v22.\V, v30.\V
    fadd v23.\V, v23.\V, v31.\V
    S_GET \V, 0
    S_GET \V, 128
    add sp, sp, #256
9:  ret

// Ls_wideone_<V>(x0 p, x1 from row to row, x3 how many rows): the sum of one such column, in v16 and v17
    .p2align 4
Ls_wideone_\V:
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov x21, x1
    and x20, x3, #3
    lsr x3, x3, #2
    lsl x19, x3, #2
    madd x19, x19, x1, x0           // where the rows left over are
    mov x2, x1
    lsl x1, x1, #2
    bl Ls_wide_\V
    cbz x20, 2f
1:  ldp q0, q1, [x19]
    add x19, x19, x21
    fadd v16.\V, v16.\V, v0.\V
    fadd v17.\V, v17.\V, v1.\V
    subs x20, x20, #1
    b.ne 1b
2:  fadd v16.\V, v16.\V, v18.\V
    fadd v17.\V, v17.\V, v19.\V
    fadd v16.\V, v16.\V, v20.\V
    fadd v17.\V, v17.\V, v21.\V
    fadd v16.\V, v16.\V, v22.\V
    fadd v17.\V, v17.\V, v23.\V
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
.endm

// the lanes of a register, one after the other, onto <R>1
.macro S_LANES v, R, per
    mov \R\()2, \v\().\R[0]
    fadd \R\()1, \R\()1, \R\()2
    mov \R\()2, \v\().\R[1]
    fadd \R\()1, \R\()1, \R\()2
    .if \per == 4
    mov \R\()2, \v\().\R[\per - 2]
    fadd \R\()1, \R\()1, \R\()2
    mov \R\()2, \v\().\R[\per - 1]
    fadd \R\()1, \R\()1, \R\()2
    .endif
.endm

.macro SUMS T, V, R, per, shift, size
    S_WIDE \V
    S_FOUR \T, \V, \R, S_ADDS

// pk_s_row_<kind>(x0 to, x1 p, x2 n): the sum of n numbers one after the other, added to [to]
    .globl _pk_s_row_\T
    .p2align 4
_pk_s_row_\T:
    stp x29, x30, [sp, #-48]!
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov x19, x0
    and x20, x2, #2 * \per - 1
    lsr x3, x2, #5 - \shift
    add x21, x1, x3, lsl #5
    mov x0, x1
    mov x1, #32
    bl Ls_wideone_\V
    movi d1, #0                     // first those left over, then the lanes one after the other
    cbz x20, 2f
1:  ldr \R\()0, [x21], #\size
    fadd \R\()1, \R\()1, \R\()0
    subs x20, x20, #1
    b.ne 1b
2:  S_LANES v16, \R, \per
    S_LANES v17, \R, \per
    ldr \R\()0, [x19]
    fadd \R\()0, \R\()0, \R\()1
    str \R\()0, [x19]
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// pk_s_col_<kind>(x0 to, x1 p, x2 from row to row, x3 rows): the sum down one column, added to [to]
    .globl _pk_s_col_\T
    .p2align 4
_pk_s_col_\T:
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x0
    mov x0, x1
    mov x1, x2
    bl Ls_one_\T
    ldr \R\()0, [x19]
    fadd \R\()0, \R\()0, \R\()16
    str \R\()0, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

// ... down the columns of one vector
    .globl _pk_s_vec_\T
    .p2align 4
_pk_s_vec_\T:
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x0
    mov x0, x1
    mov x1, x2
    bl Ls_wideone_\V
    ldp q0, q1, [x19]
    fadd v0.\V, v0.\V, v16.\V
    fadd v1.\V, v1.\V, v17.\V
    stp q0, q1, [x19]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

// ... of four vectors side by side
    .globl _pk_s_vecs_\T
    .p2align 4
_pk_s_vecs_\T:
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x0
    mov x0, x1
    mov x1, x2
    mov x2, #32
    bl Ls_wide_\V
    ldp q0, q1, [x19]
    ldp q2, q3, [x19, #32]
    fadd v0.\V, v0.\V, v16.\V
    fadd v1.\V, v1.\V, v17.\V
    fadd v2.\V, v2.\V, v18.\V
    fadd v3.\V, v3.\V, v19.\V
    stp q0, q1, [x19]
    stp q2, q3, [x19, #32]
    ldp q0, q1, [x19, #64]
    ldp q2, q3, [x19, #96]
    fadd v0.\V, v0.\V, v20.\V
    fadd v1.\V, v1.\V, v21.\V
    fadd v2.\V, v2.\V, v22.\V
    fadd v3.\V, v3.\V, v23.\V
    stp q0, q1, [x19, #64]
    stp q2, q3, [x19, #96]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

// ... of four columns that lie apart: x4 from column to column, x5 from one answer to the next
    .globl _pk_s_cols_\T
    .p2align 4
_pk_s_cols_\T:
    stp x29, x30, [sp, #-32]!
    stp x19, x20, [sp, #16]
    mov x19, x0
    mov x20, x5
    mov x0, x1
    mov x1, x2
    mov x2, x4
    bl Ls_four_\T
    .irp k, 16, 17, 18, 19
    ldr \R\()0, [x19]
    fadd \R\()0, \R\()0, \R\k
    str \R\()0, [x19]
    add x19, x19, x20
    .endr
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
.endm
    SUMS f4, 4s, s, 4, 2, 4
    SUMS f8, 2d, d, 2, 3, 8
