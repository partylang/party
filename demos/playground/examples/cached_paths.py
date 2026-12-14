"""Decorators and functools.cache: lattice paths, remembered"""
import functools


@functools.cache
def paths(rows, cols):
    if rows == 0 or cols == 0:
        return 1
    return paths(rows - 1, cols) + paths(rows, cols - 1)


def slow_paths(rows, cols):
    if rows == 0 or cols == 0:
        return 1
    return slow_paths(rows - 1, cols) + slow_paths(rows, cols - 1)


print(paths(16, 16), slow_paths(13, 13))
