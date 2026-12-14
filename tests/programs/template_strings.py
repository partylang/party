# template strings: t"..." (Python 3.14)
name = "World"
place = "PArty"
greeting = t"Hello {name}, welcome to {place!r:>8}!"
print(list(greeting.strings), len(greeting.interpolations), list(greeting.values))
for part in greeting.interpolations:
    print(part.expression, "=", part.value, "| conversion", part.conversion, "| spec", repr(part.format_spec))


def render(strings: list[str], values: list[str]) -> str:
    out = strings[0]
    for i in range(len(values)):
        out += values[i].upper() + strings[i + 1]
    return out


print(render(list(greeting.strings), list(greeting.values)))
plain = t"no fields here"
print(list(plain.strings), len(plain.interpolations))
adjacent = t"{name}{place}"
print(list(adjacent.strings), [p.expression for p in adjacent.interpolations])
