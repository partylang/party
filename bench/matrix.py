"""Nested lists: matrix multiplication."""


def make(n, seed):
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            seed = (seed * 1103515245 + 12345) % 2147483648
            row.append(seed % 100)
        rows.append(row)
    return rows


def multiply(a, b):
    n = len(a)
    out = []
    for i in range(n):
        row = [0] * n
        ai = a[i]
        for k in range(n):
            aik = ai[k]
            bk = b[k]
            for j in range(n):
                row[j] += aik * bk[j]
        out.append(row)
    return out


n = 280
c = multiply(make(n, 1), make(n, 2))
trace = 0
for i in range(n):
    trace += c[i][i]
print(trace, c[n - 1][0])
