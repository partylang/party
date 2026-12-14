"""Files, with-statements, print(file=...) and the file functions of os."""
import os
import os.path
import sys


class Timer:
    def __init__(self, label):
        self.label = label
        self.events = []

    def __enter__(self):
        self.events.append("enter " + self.label)
        return self

    def __exit__(self, kind, error, trace):
        self.events.append("exit " + self.label + (" with an error" if error is not None else ""))


class Swallow:
    def __enter__(self):
        return 1

    def __exit__(self, kind, error, trace) -> bool:
        return error is not None


def count_lines(path):
    with open(path) as f:
        return len(f.readlines())


def first_word(path):
    with open(path) as f:
        for line in f:
            for word in line.split():
                return word
    return ""


base = os.path.join(os.environ.get("TMPDIR", "/tmp"), "party_files_test_" + str(os.getpid()))
os.mkdir(base)
notes = os.path.join(base, "notes.txt")

# writing and reading
with open(notes, "w") as f:
    print(f.write("first line\n"), f.write("zweite Zeile: äöü 日本\n"), f.closed, f.mode)
    f.writelines(["third\n", "fourth"])
print(f.closed, os.path.exists(notes), os.path.isfile(notes), os.path.isdir(notes), os.path.isdir(base), os.path.getsize(notes))
with open(notes) as f:
    text = f.read()
print(len(text), text.count("\n"), text.split("\n")[1], text.endswith("fourth"))
f = open(notes, "r")
print([f.readline(), f.readline()], f.read(3), f.read(), f.read() == "", f.readline() == "")
f.close()
print(count_lines(notes), first_word(notes), [line.strip() for line in open(notes)][2:])

# appending, print to a file, reading in pieces
with open(notes, "a") as f:
    f.write("\nappended\n")
    print("printed", 42, [1.5, 2.5], sep=" | ", file=f)
    print("no newline", end="", file=f)
lines = open(notes).readlines()
print(len(lines), lines[-3:], os.path.getsize(notes))
print("to stderr", file=sys.stderr)
print("to stdout", file=sys.stdout)

# line endings are normalised on reading
crlf = os.path.join(base, "crlf.txt")
with open(crlf, "w") as f:
    f.write("a\r\nb\rc\n")
print(open(crlf).read().split("\n"), os.path.getsize(crlf))

# many small writes, a large file
big = os.path.join(base, "big.txt")
with open(big, "w") as f:
    for i in range(20000):
        f.write(str(i) + "\n")
total = 0
with open(big) as f:
    for line in f:
        total += int(line)
print(total, os.path.getsize(big), count_lines(big))

# directories
os.mkdir(os.path.join(base, "sub"))
os.rename(crlf, os.path.join(base, "sub", "moved.txt"))
print(sorted(os.listdir(base)), os.listdir(os.path.join(base, "sub")), os.path.exists(crlf))

# errors
for attempt in range(5):
    try:
        if attempt == 0:
            open(os.path.join(base, "missing.txt"))
        elif attempt == 1:
            open(base)
        elif attempt == 2:
            open(notes, "x")
        elif attempt == 3:
            os.rmdir(base)
        else:
            open(notes).write("x")
    except FileNotFoundError:
        print(attempt, "FileNotFoundError")
    except IsADirectoryError:
        print(attempt, "IsADirectoryError")
    except FileExistsError:
        print(attempt, "FileExistsError")
    except OSError:
        print(attempt, "OSError")
closed = open(notes)
closed.close()
try:
    closed.read()
except ValueError as e:
    print("caught:", e)

# with-statements of the program's own classes, exceptions inside them
timer = Timer("outer")
with timer as t, Timer("inner") as inner:
    t.events.append("body")
print(timer.events, inner.events)
try:
    with Timer("failing") as failing:
        raise KeyError("boom")
except KeyError as e:
    print("caught:", e, failing.events)
with Swallow() as one:
    print("before", one)
    raise ValueError("this one is swallowed")
print("after swallow")
for i in range(3):
    with Timer(str(i)) as looped:
        if i == 1:
            continue
        if i == 2:
            break
    print("end of round", i, looped.events)
print(looped.events)

# cleaning up
os.remove(notes)
os.unlink(big)
os.remove(os.path.join(base, "sub", "moved.txt"))
os.rmdir(os.path.join(base, "sub"))
os.rmdir(base)
print(os.path.exists(base))
