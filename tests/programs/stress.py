"""Pressure on the register allocator and the heap."""


def ident(x):
    return x


def many_live(a, b, c, d, e, f, g, h):
    # more values alive across calls than there are registers
    v1 = ident(a + 1)
    v2 = ident(b + 2)
    v3 = ident(c + 3)
    v4 = ident(d + 4)
    v5 = ident(e + 5)
    v6 = ident(f + 6)
    v7 = ident(g + 7)
    v8 = ident(h + 8)
    v9 = ident(v1 * 2)
    v10 = ident(v2 * 2)
    v11 = ident(v3 * 2)
    v12 = ident(v4 * 2)
    v13 = ident(v5 * 2)
    v14 = ident(v6 * 2)
    v15 = ident(v7 * 2)
    v16 = ident(v8 * 2)
    s1 = "s" + str(v1)
    s2 = "s" + str(v2)
    xs = [v1, v2, v3]
    total = a + b + c + d + e + f + g + h
    total += v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8
    total += v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16
    total += ident(v1 - v16) * ident(v2 - v15) + ident(v3 // v4) % ident(v5 + 1)
    print(s1, s2, xs, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    return total


def many_no_calls(a, b, c, d, e, f, g, h):
    # more values alive at once than there are registers, without calls
    t1 = a * b
    t2 = c * d
    t3 = e * f
    t4 = g * h
    t5 = a + c
    t6 = b + d
    t7 = e + g
    t8 = f + h
    t9 = a - h
    t10 = b - g
    t11 = c - f
    t12 = d - e
    t13 = t1 + t5
    t14 = t2 + t6
    t15 = t3 + t7
    t16 = t4 + t8
    t17 = t9 * t10
    t18 = t11 * t12
    return (t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8 + t9 + t10 + t11 + t12 + t13 + t14 + t15 + t16 + t17 + t18
            + a + b + c + d + e + f + g + h)


def depth(n):
    if n == 0:
        return ""
    return depth(n - 1) + str(n % 10)


def churn(rounds):
    # every round allocates and frees strings and lists of different sizes
    keep = []
    check = 0
    for i in range(rounds):
        s = str(i) * (i % 7 + 1)
        xs = [i] * (i % 50)
        xs.append(len(s))
        if i % 1000 == 0:
            keep.append(s)
        check += len(s) + len(xs) + xs[-1]
    return check + len(keep)


def big(n):
    xs = []
    for i in range(n):
        xs.append(i)
    total = 0
    for x in xs:
        total += x
    words = []
    for i in range(n // 100):
        words.append("w" + str(i))
    return total + len(words) + len(words[-1])


print(many_live(1, 2, 3, 4, 5, 6, 7, 8))
print(many_no_calls(1, 2, 3, 4, 5, 6, 7, 8), many_no_calls(-8, 7, -6, 5, -4, 3, -2, 1))
print(depth(300)[-20:], len(depth(900)))
print(churn(200000))
print(big(300000))
matrix = []
for i in range(60):
    row = []
    for j in range(60):
        row.append(i * j)
    matrix.append(row)
trace = 0
for i in range(60):
    trace += matrix[i][i]
print(trace, len(matrix), matrix[59][58:])
