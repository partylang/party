"""time, as far as PArty has it."""


def time() -> float:
    return time_ns() / 1000000000.0


def perf_counter() -> float:
    return time_ns() / 1000000000.0


def monotonic() -> float:
    return time_ns() / 1000000000.0


def time_ns() -> int:
    return _rt_time_ns()


def perf_counter_ns() -> int:
    return _rt_time_ns()


def monotonic_ns() -> int:
    return _rt_time_ns()


def sleep(seconds):
    _rt_sleep_ms(int(seconds * 1000))
