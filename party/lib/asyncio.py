"""asyncio, as far as Party has it: coroutines, run, sleep, gather, create_task.

A coroutine is compiled as a generator (see `Async` in party/vals.py): `await
x` is `yield from x`, and what a coroutine yields to the loop below is how
long it wants to be left alone: a number of seconds, or -1.0 for "until
something I wait for has happened".
"""
import time

_tasks = []         # every task that has not finished: a generator that yields waits
_wake = []          # when each one may run again, on the loop's clock; -1.0: it is waiting for another task
_clock = [0.0]
BLOCKED = -1.0
FINISHED = -2.0


def sleep(delay):
    yield 1.0 * delay


def _quiet(coro):
    """A coroutine run for what it does: its result is dropped."""
    yield from coro


def _spawn(coro, box):
    result = yield from coro
    box.append(result)


def _flag(coro, done):
    yield from coro
    done.append(True)


def _start(task):
    _tasks.append(task)
    _wake.append(_clock[0])


def create_task(coro):
    """Start a coroutine; awaiting what comes back gives its result."""
    box = []
    _start(_spawn(coro, box))
    return _join(box)


def _join(box):
    while len(box) == 0:
        yield BLOCKED
    return box[0]


def _task_quiet(coro):
    """create_task for a coroutine whose result nobody reads."""
    done = []
    _start(_flag(coro, done))
    return _wait(done)


def _wait(done):
    while len(done) == 0:
        yield BLOCKED


def gather(*coros):
    """Run coroutines at the same time; their results, in the order given."""
    boxes = []
    for coro in coros:
        box = []
        boxes.append(box)
        _start(_spawn(coro, box))
    results = []
    for box in boxes:
        while len(box) == 0:
            yield BLOCKED
        results.append(box[0])
    return results


def _gather_quiet(*coros):
    flags = []
    for coro in coros:
        done = []
        flags.append(done)
        _start(_flag(coro, done))
    for done in flags:
        while len(done) == 0:
            yield BLOCKED


def _gather_list(items):
    """gather(*items) for a list of coroutines or tasks."""
    boxes = []
    for item in items:
        box = []
        boxes.append(box)
        _start(_spawn(item, box))
    results = []
    for box in boxes:
        while len(box) == 0:
            yield BLOCKED
        results.append(box[0])
    return results


def _gather_list_quiet(items):
    flags = []
    for item in items:
        done = []
        flags.append(done)
        _start(_flag(item, done))
    for done in flags:
        while len(done) == 0:
            yield BLOCKED


def _loop(finished):
    """Run tasks, in turn, until the list `finished` has something in it."""
    while len(finished) == 0:
        progressed = False
        i = 0
        while i < len(_tasks):          # in the order they were started; one started now runs at the end of this round
            due = _wake[i]
            if due != FINISHED and due <= _clock[0]:
                wait = next(_tasks[i], FINISHED)
                if wait == FINISHED:
                    _wake[i] = FINISHED
                    progressed = True
                elif wait == BLOCKED:
                    _wake[i] = BLOCKED
                else:
                    _wake[i] = _clock[0] + wait
                    progressed = True
            i += 1
        if not progressed:              # everybody sleeps or waits: move the clock to the first sleeper
            earliest = -1.0
            for due in _wake:
                if due > _clock[0] and (earliest < 0.0 or due < earliest):
                    earliest = due
            if earliest < 0.0:
                raise RuntimeError("asyncio: every task is waiting for another one")
            time.sleep(earliest - _clock[0])
            _clock[0] = earliest
        k = 0
        for i in range(len(_tasks)):    # forget the finished ones
            if _wake[i] != FINISHED:
                _tasks[k] = _tasks[i]
                _wake[k] = _wake[i]
                k += 1
        while len(_tasks) > k:
            _tasks.pop()
            _wake.pop()


def run(main):
    """Run a coroutine, and the tasks it starts, to the end; gives its result."""
    box = []
    _start(_spawn(main, box))
    _loop(box)
    return box[0]


def _run_quiet(main):
    done = []
    _start(_flag(main, done))
    _loop(done)
