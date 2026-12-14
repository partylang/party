"""keyword: the reserved words of Python 3.15."""
kwlist = ['False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue', 'def', 'del', 'elif', 'else', 'except', 'finally', 'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal', 'not', 'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield']
softkwlist = ['_', 'case', 'lazy', 'match', 'type']


def iskeyword(s: str) -> bool:
    return s in kwlist


def issoftkeyword(s: str) -> bool:
    return s in softkwlist
