# Generators and exceptions: StopIteration, errors raised inside a generator
# and caught by whoever asked for the value, try/except/finally and with
# around a yield, throw(), and what close() and dropping a generator run.


def risky(n):
    for i in range(n):
        if i == 3:
            raise ValueError("three is bad")
        yield i


class Resource:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        print("open", self.name)
        return self

    def __exit__(self, kind, error, trace):
        print("shut", self.name)
        return False


# ---- StopIteration -----------------------------------------------------------

g = risky(2)
print(next(g), next(g))
try:
    next(g)
    print("not reached")
except StopIteration:
    print("stop")
try:
    next(g)
except StopIteration:
    print("stop again")
try:
    g.send(5)
except StopIteration:
    print("no one to send to")
empty = (x for x in [])
try:
    print(next(empty))
except StopIteration as stop:
    print("empty:", str(stop) == "")


def first(src):
    try:
        return next(src)
    except StopIteration:
        return -1


print(first(risky(1)), first(risky(0)), first(x for x in [7, 8]))

# ---- an exception raised inside reaches whoever asked ------------------------

try:
    for v in risky(10):
        print("got", v)
except ValueError as e:
    print("caught", e)

g = risky(10)
print(next(g), next(g), next(g))
try:
    next(g)
except ValueError as e:
    print("caught again:", e)
print(next(g, -1), list(g))     # a generator that raised is finished

try:
    print(sum(risky(5)))
except ValueError as e:
    print("in sum:", e)
try:
    print(list(v * 2 for v in risky(5)))
except ValueError as e:
    print("through a generator expression:", e)


def checked(n):
    def square(v):
        if v > 2:
            raise OverflowError("too big")
        return v * v
    for i in range(n):
        yield square(i)


try:
    print(sum(checked(10)))
except OverflowError as e:
    print("from a function it called:", e)
print(list(checked(3)))


def outer(n):
    for v in risky(n):
        yield v * 10


try:
    for v in outer(5):
        print(v, end=" ")
except ValueError as e:
    print("through two generators:", e)


def relay(n):
    yield from risky(n)
    yield 99


try:
    print(list(relay(2)), list(relay(9)))
except ValueError as e:
    print("through yield from:", e)

ratios = (10 // (3 - n) for n in range(5))
try:
    print(sum(ratios))
except ZeroDivisionError:
    print("division by zero inside a generator expression")
print(next(ratios, -1))

# ---- try / except / finally around a yield -----------------------------------

def guarded(xs):
    print("start")
    try:
        for x in xs:
            try:
                if x < 0:
                    raise ValueError("negative")
                yield 100 // x
            except ZeroDivisionError:
                print("zero skipped")
                yield -1
            finally:
                print("item done", x)
    finally:
        print("cleanup")


for v in guarded([5, 0, 20]):
    print(v)
try:
    for v in guarded([1, -2, 3]):
        print(v)
except ValueError as e:
    print("outer caught", e)

for v in guarded([1, 2, 3]):    # left early: the finally blocks run when the generator goes
    print(v)
    break
print("after break")

g = guarded([4, 5])
print(next(g))
g.close()
print("closed")
print(next(g, -5))
g.close()
unstarted = guarded([1])
unstarted.close()               # never ran: nothing to clean up
print(list(unstarted))


def layered(n):
    for i in range(n):
        try:
            with Resource("w" + str(i)):
                try:
                    if i == 1:
                        continue
                    if i == 3:
                        raise KeyError("three")
                    yield i
                    yield i * 10
                finally:
                    print("inner finally", i)
        except KeyError as e:
            print("handled", e)
            yield 333
        finally:
            print("outer finally", i)
        if i == 4:
            return
    print("not reached")


print(list(layered(6)))
g = layered(6)
print(next(g), next(g))
g = None
print("dropped in the middle")
g = layered(6)
for _ in range(5):
    next(g)
print(next(g))
g.close()
print("closed in the handler")


def reraiser():
    try:
        yield 1
        raise ValueError("inside")
    except ValueError as e:
        print("seen", e)
        raise
    finally:
        print("reraiser done")


try:
    for v in reraiser():
        print(v)
except ValueError as e:
    print("outside", e)


def failing_cleanup():
    try:
        yield 1
    finally:
        print("cleanup, then fail")
        raise RuntimeError("from finally")


try:
    for v in failing_cleanup():
        print(v)
except RuntimeError as e:
    print("got", e)
t = failing_cleanup()
next(t)
try:
    t.close()
except RuntimeError as e:
    print("close raised", e)


def yields_in_finally(n):
    try:
        yield n
    finally:
        yield n + 1
        print("really done")


print(list(yields_in_finally(1)))


def consumer(n):
    total = 0
    try:
        for v in risky(n):
            total += v
    except ValueError:
        total = -total
    yield total
    try:
        yield next(risky(0))
    except StopIteration:
        yield 1000


print(list(consumer(3)), list(consumer(8)))

# ---- throw -------------------------------------------------------------------

def catcher():
    n = 0
    while True:
        try:
            yield n
            n += 1
        except KeyError as err:
            print("generator caught", err)
            n = 100
        except IndexError:
            print("ending")
            return


c = catcher()
print(next(c), next(c))
print(c.throw(KeyError("k")))
print(next(c))
try:
    c.throw(IndexError("i"))
except StopIteration:
    print("finished by throw")
try:
    c.throw(TypeError("late"))
except TypeError as err:
    print("thrown at a finished generator:", err)
fresh = catcher()
try:
    fresh.throw(RuntimeError("early"))
except RuntimeError as err:
    print("thrown at a fresh generator:", err)
print(next(fresh, -1))
running = catcher()
next(running)
try:
    running.throw(RuntimeError("uncaught inside"))
except RuntimeError as err:
    print("came back out:", err)
print(next(running, -7))


class Rejected(Exception):
    pass


def worker():
    done = []
    while True:
        try:
            job = yield len(done)
            done.append(job)
        except Rejected as r:
            print("rejected:", r, "after", done)
            done = []


w = worker()
next(w)
print(w.send("a"), w.send("b"))
print(w.throw(Rejected("too many")))
print(w.send("c"))
w.close()

# ---- send to a generator that reads numbers needs send --------------------------

def running_sum():
    total = 0
    while True:
        total += yield total


r = running_sum()
print(next(r), r.send(5), r.send(7))
try:
    next(r)
except TypeError:
    print("this one has to be sent a number")
r2 = running_sum()
try:
    r2.send(1)
except TypeError as e:
    print(e)

# ---- recursion that goes too deep ------------------------------------------------

def nest(n):
    if n == 0:
        yield 0
    else:
        for v in nest(n - 1):
            yield v + 1


print(next(nest(300)))
try:
    print(next(nest(10000000)))
except RecursionError:
    print("recursion error")
