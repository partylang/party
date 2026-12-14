"""functools, as far as Party has it."""


def wraps(wrapped):
    """In CPython this copies the name and docstring of the wrapped function
    to the wrapper. Compiled functions carry neither, so it changes nothing."""
    def keep(wrapper):
        return wrapper
    return keep


def cache(fn):
    """Remember every result: a second call with the same arguments looks it up."""
    memo = {}

    def wrapper(*args):
        if args in memo:
            return memo[args]
        result = fn(*args)
        memo[args] = result
        return result
    return wrapper


def lru_cache(fn):
    """The same as cache: nothing is ever dropped. Use it as @lru_cache, without arguments."""
    return cache(fn)


def reduce(fn, items, start):
    result = start
    for item in items:
        result = fn(result, item)
    return result
