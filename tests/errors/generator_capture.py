# error: uses 'k', which changes later
def tables(n):
    made = []
    for k in range(n):
        made.append(x * k for x in range(3))
    return made


for t in tables(3):
    print(list(t))
