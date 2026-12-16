// The loop of party/yaml/_native.py that looks at every byte of a text first.

    .text

// pk_y_plain(p, n): how many of the n bytes at p, in steps of 16, are only printable ASCII and line feeds
    .globl _pk_y_plain
    .p2align 4
_pk_y_plain:
    mov x2, x0
    movi v4.16b, #10
    movi v5.16b, #32
    movi v6.16b, #95                // 32 ... 126 are the 95 printable ones
    movi v7.16b, #0
    subs x1, x1, #64
    b.lt 2f
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    sub v16.16b, v0.16b, v5.16b
    sub v17.16b, v1.16b, v5.16b
    sub v18.16b, v2.16b, v5.16b
    sub v19.16b, v3.16b, v5.16b
    cmhi v16.16b, v6.16b, v16.16b
    cmhi v17.16b, v6.16b, v17.16b
    cmhi v18.16b, v6.16b, v18.16b
    cmhi v19.16b, v6.16b, v19.16b
    cmeq v0.16b, v0.16b, v4.16b
    cmeq v1.16b, v1.16b, v4.16b
    cmeq v2.16b, v2.16b, v4.16b
    cmeq v3.16b, v3.16b, v4.16b
    orr v0.16b, v0.16b, v16.16b
    orr v1.16b, v1.16b, v17.16b
    orr v2.16b, v2.16b, v18.16b
    orr v3.16b, v3.16b, v19.16b
    and v0.16b, v0.16b, v1.16b
    and v2.16b, v2.16b, v3.16b
    and v0.16b, v0.16b, v2.16b
    uminv b0, v0.16b
    umov w3, v0.b[0]
    cbz w3, 2f
    add x0, x0, #64
    subs x1, x1, #64
    b.ge 1b
2:  add x1, x1, #64
3:  subs x1, x1, #16
    b.lt 4f
    ldr q0, [x0]
    sub v16.16b, v0.16b, v5.16b
    cmhi v16.16b, v6.16b, v16.16b
    cmeq v0.16b, v0.16b, v4.16b
    orr v0.16b, v0.16b, v16.16b
    uminv b0, v0.16b
    umov w3, v0.b[0]
    cbz w3, 4f
    add x0, x0, #16
    b 3b
4:  sub x0, x0, x2
    ret

// pk_y_hash(first, last, n)
    .globl _pk_y_hash
    .p2align 4
_pk_y_hash:
    movz x3, #0x7c15
    movk x3, #0x7f4a, lsl #16
    movk x3, #0x79b9, lsl #32
    movk x3, #0x9e37, lsl #48
    eor x0, x0, x1, ror #29
    add x0, x0, x2
    mul x0, x0, x3
    eor x0, x0, x0, lsr #32
    ret
