"""Exceptions: raise, try/except/else/finally, built-in and user-defined."""


class ParseError(Exception):
    pass


class RangeError(ValueError):
    def __init__(self, value, limit):
        super().__init__(f"{value} is above {limit}")
        self.value = value
        self.limit = limit


def parse(text):
    if not text.isdigit():
        raise ParseError("not a number: " + text)
    value = int(text)
    if value > 100:
        raise RangeError(value, 100)
    return value


def safe_div(a, b):
    try:
        return a // b
    except ZeroDivisionError:
        return 0


def deep(n):
    if n == 0:
        raise RuntimeError("bottom")
    return deep(n - 1) + 1


def classify(text):
    try:
        value = parse(text)
    except ParseError as e:
        return "parse error: " + str(e)
    except RangeError as e:
        return f"range error: {e} ({e.value} > {e.limit})"
    else:
        return "ok " + str(value)
    finally:
        print("  checked", text)


def first_valid(texts):
    for text in texts:
        try:
            return parse(text)
        except Exception:
            continue
    return -1


def cleanup_order():
    log = []
    for i in range(3):
        try:
            if i == 1:
                continue
            log.append("body" + str(i))
        finally:
            log.append("finally" + str(i))
    return log


# catching built-in errors
print(safe_div(7, 2), safe_div(7, 0))
xs = [1, 2, 3]
try:
    print(xs[5])
except IndexError as e:
    print("caught:", e)
try:
    d = {"a": 1}
    print(d["b"])
except KeyError as e:
    print("caught:", e)
try:
    print(int("12x"))
except ValueError as e:
    print("caught:", e)
try:
    print(xs.index(99))
except ValueError:
    print("caught: not in list")
try:
    print([].pop())
except IndexError as e:
    print("caught:", e)
try:
    assert len(xs) == 4, "expected four"
except AssertionError as e:
    print("caught:", e)
try:
    nothing = None
    for x in xs:
        if x > 5:
            nothing = "big"
    print(nothing.upper())
except AttributeError:
    print("caught: no such attribute")
except Exception:
    print("caught: something else")

# user-defined exceptions, else and finally
for text in ["42", "abc", "250"]:
    print(classify(text))
print(first_valid(["x", "999", "7", "8"]), first_valid([]), cleanup_order())

# unwinding through many frames, and matching by base class
try:
    deep(50)
except (KeyError, RuntimeError) as e:
    print("caught:", e)
try:
    try:
        raise RangeError(5, 3)
    except KeyError:
        print("wrong handler")
    finally:
        print("inner finally")
except ValueError as e:
    print("outer caught:", e, isinstance(e, RangeError), isinstance(e, ValueError))

# re-raising, raising from a handler
try:
    try:
        parse("oops")
    except ParseError:
        print("logging, then re-raising")
        raise
except Exception as e:
    print("caught again:", e)
try:
    try:
        deep(3)
    except RuntimeError as e:
        raise ValueError("wrapped: " + str(e))
except ValueError as e:
    print("caught:", e)

# state changed inside try is kept, loops go on
count = 0
total = 0
for text in ["1", "two", "3", "400", "5"]:
    try:
        total += parse(text)
        count += 1
    except (ParseError, RangeError):
        total -= 1
print(count, total)
err = ValueError("stored")
print(err, repr(err), str(err) == "stored", ParseError("p"), [KeyError("k")], str(RuntimeError()) + "|")
print("before the end")
raise ParseError("uncaught at the end")
