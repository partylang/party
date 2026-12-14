# error: uses 'i', which changes later
def make():
    fs = []
    for i in range(3):
        fs.append(lambda: i)
    return fs


make()
