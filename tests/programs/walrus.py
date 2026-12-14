# (name := value)
data = [3, 8, 1, 9, 4, 7]
if (n := len(data)) > 3:
    print("long", n)
while (last := data.pop()) != 8:
    print("popped", last)
print(last, data)
doubled = [y for v in [1, 5, 2, 9] if (y := v * 2) > 4]
print(doubled)


def first_long(words: list[str], least: int) -> str:
    for w in words:
        if (size := len(w)) >= least:
            return f"{w}:{size}"
    return "none"


def chunks(text: str, width: int) -> list[str]:
    out = []
    start = 0
    while (piece := text[start:start + width]) != "":
        out.append(piece)
        start += width
    return out


print(first_long(["a", "bcd", "efghi", "jk"], 3), first_long(["a"], 3), chunks("abcdefghij", 4))
total = 0
values = [(total := total + v) for v in range(1, 6)]
print(values, total)
line = "key = value"
if (at := line.find("=")) >= 0 and (name := line[:at].strip()) != "":
    print(name, "->", line[at + 1:].strip())
x = (half := 10 // 2) + half
print(x, half)
