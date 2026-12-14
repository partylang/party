# try / except*
def risky(k: int) -> int:
    if k == 1:
        raise ValueError("bad value")
    if k == 2:
        raise ExceptionGroup("several", [ValueError("v1"), TypeError("t1"), ValueError("v2")])
    if k == 3:
        raise ExceptionGroup("keys", [KeyError("k")])
    if k == 4:
        raise TypeError("naked type error")
    return k * 10


for k in range(5):
    try:
        try:
            print("result", risky(k))
        except* ValueError as group:
            print("values:", group, [str(e) for e in group.exceptions])
        except* TypeError as group:
            print("types:", len(group.exceptions), group.exceptions[0])
        else:
            print("no error")
        finally:
            print("done", k)
    except ExceptionGroup as left:
        print("left over:", left, [str(e) for e in left.exceptions])

try:
    raise ExceptionGroup("top", [OSError("disk"), ValueError("x")])
except* (OSError, KeyError):
    print("os or key")
except* ValueError:
    print("value")
eg = ExceptionGroup("made", [ValueError("a")])
print(eg, eg.message, len(eg.exceptions), isinstance(eg, Exception))
