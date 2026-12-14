# `yield from` (and a loop that yields) inside `finally:`, an `except:` handler
# and the `else:` of a try. Each inner generator function below is called for
# the first time from such a place, which is where the compiler first meets it:
# it must be compiled as an ordinary generator there, not as part of the code
# that runs when the outer generator is closed.


def steps_f(log, tag):
    log.append(tag + "1")
    yield 1
    log.append(tag + "2")
    yield 2
    log.append(tag + "3")


def steps_h(log, tag):
    log.append(tag + "1")
    yield 10
    log.append(tag + "2")
    yield 20
    log.append(tag + "3")
    return "handled"


def steps_e(log, tag):
    log.append(tag + "1")
    yield 100
    log.append(tag + "2")
    return len(log)


def steps_loop(log, tag):
    log.append(tag + "1")
    yield 7
    log.append(tag + "2")
    yield 8


def steps_w(log, tag):
    log.append(tag + "1")
    yield 5
    log.append(tag + "2")


def in_finally(log, fail):
    try:
        yield 0
        if fail:
            raise ValueError("body failed")
        yield -1
    finally:
        yield from steps_f(log, "f")
        log.append("finally done")


def in_handler(log, fail):
    try:
        yield 0
        if fail:
            raise ValueError("body failed")
        yield -1
    except ValueError:
        result = yield from steps_h(log, "h")
        log.append("handler done: " + result)
        raise
    log.append("after try")


def in_else(log, fail):
    try:
        yield 0
        if fail:
            raise ValueError("body failed")
    except ValueError as e:
        log.append("caught " + str(e))
        yield -2
    else:
        count = yield from steps_e(log, "e")
        log.append("else done: " + str(count))
    yield 999


def loop_in_finally(log, fail):
    try:
        yield 0
        if fail:
            raise KeyError("k")
    finally:
        for v in steps_loop(log, "l"):
            yield v
        log.append("loop done")


class Async:
    def __init__(self, log):
        self.log = log

    def leave(self):
        yield from steps_w(self.log, "w")
        self.log.append("left")


def like_async_with(log, fail):
    manager = Async(log)
    try:
        yield 0
        if fail:
            raise RuntimeError("inside")
        yield 1
    finally:
        yield from manager.leave()


def through_list(make, fail):
    log = []
    got = []
    try:
        got = list(make(log, fail))
        log.append("no error")
    except ValueError as e:
        log.append("error: " + str(e))
    except KeyError as e:
        log.append("key error: " + str(e))
    except RuntimeError as e:
        log.append("runtime error: " + str(e))
    print(got, log)


def through_for(make, fail):
    log = []
    got = []
    try:
        for v in make(log, fail):
            got.append(v)
        log.append("no error")
    except ValueError as e:
        log.append("error: " + str(e))
    except KeyError as e:
        log.append("key error: " + str(e))
    except RuntimeError as e:
        log.append("runtime error: " + str(e))
    print(got, log)


for fail in [False, True]:
    print("in finally, failing:", fail)
    through_list(in_finally, fail)
    through_for(in_finally, fail)
    print("in handler, failing:", fail)
    through_list(in_handler, fail)
    through_for(in_handler, fail)
    print("in else, failing:", fail)
    through_list(in_else, fail)
    through_for(in_else, fail)
    print("loop in finally, failing:", fail)
    through_list(loop_in_finally, fail)
    through_for(loop_in_finally, fail)
    print("like async with, failing:", fail)
    through_list(like_async_with, fail)
    through_for(like_async_with, fail)

# step by step, and closed while the inner generator waits
log = []
g = in_finally(log, False)
print(next(g), next(g), log)
print(next(g), log)
print(next(g), log)
print(next(g, -99), log)

log = []
g = in_finally(log, False)
print(next(g), next(g), next(g), log)
g.close()
print(next(g, -98), log)

log = []
g = in_handler(log, True)
print(next(g), next(g), log)
g = None
print(log)
