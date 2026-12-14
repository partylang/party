# error: **kwargs and keyword-only parameters are not supported
def describe(**options):
    return len(options)


print(describe(size=1))
