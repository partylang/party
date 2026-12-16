# party: system
"""The native front of party.numpy: the array type itself, and the scalars.

This is a system module: Python that Party compiles to assembly and that
reaches memory and CPython's own functions directly. What it makes are CPython
types whose instances CPython calls into without any Python in between:
`a + b` arrives here as two pointers and leaves as one. The loops are by hand,
in _front.s (the fastest ones, for float64) and _front.types.s (one for every
kind of number).

An array is a window on memory: where its first number is, its shape, and for
each dimension how many bytes apart its numbers are. A slice or a transpose is
another window on the same memory. The numbers are of one of 14 kinds, each
stored at its own size:

     0 bool      1 int8      2 uint8     3 int16     4 uint16    5 int32    6 uint32
     7 int64     8 uint64    9 float16  10 float32  11 float64  12 complex64  13 complex128

An array of kind 14 holds something else: text, Python objects, records, numbers whose bytes are in
the other order. Its dtype says how many bytes an element has and what they mean. This file moves
such elements about (windows, shapes, copies, picking by place) and leaves the rest to Python.

A scalar (numpy.float32(1.5), or what a[3] gives) is the same object without a
shape: its number is inside it. A float64 scalar is also a Python float and a
complex128 scalar a Python complex, and Python finds their number in the same
place.

What this file does not do itself it hands to Python functions it was given.

An array:   [count][type][value: 16 bytes][data][block][nd][size][kind][flags][dtype][item][base][shape * 8][step * 8][weak]
A scalar:   the same, up to `base`; its data is its value
A block:    [count][bytes][numbers ...]
"""

VALUE = 16          # a scalar's number
DATA = 32
BLOCK = 40          # 0: the memory is not a block of this file's (a scalar's own number, or `base` owns it)
ND = 48
SIZE = 56
TYPE = 64           # the kind of number, 0 to 13
FLAGS = 72          # 1: the numbers are one after the other in memory, in row order; 2: not to be written to; 4: they are Python objects
DTYPE = 80
ITEM = 88           # the bytes of one number
BASE = 96           # the object whose memory this is a window on, when it is not a block
SHAPE = 104
STEP = 168
WEAK = 232          # Python's weak references to the array
OBJECT = 240
SCALAR = 104
MOST = 8            # dimensions

B1, I1, U1, I2, U2, I4, U4, I8, U8, F2, F4, F8, C8, C16 = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13
WIDE = 14           # an element that is none of these
HELD = 4611686018427387904      # beside a block's size: the block holds Python objects, which are let go with it

# the state, in memory of its own
S_TYPE = 0          # the ndarray type
S_ARGS = 8          # room for 8 pointers
S_SLOW = 16         # slow(op, a, b, into): what Python does for an operator this file does not do
S_SLOW_METHOD = 24  # slow_method(name, self, *args, **kwargs)
S_SLOW_ITEM = 32    # slow_item(self, index)
S_SLOW_SET = 40     # slow_set(self, index, value)
S_SLOW_NEW = 48     # slow_new(type, *args, **kwargs): a scalar made by calling its type
S_ERROR = 56        # error(code, a, b, op): raises what NumPy raises
S_FREE = 64         # freed array objects kept for the next one: how many, then where they are
S_FREE_AT = 72
S_CACHE = 80        # freed big blocks kept warm: where the table is (8 of [block][bytes])
S_NAME_SUM = 88     # the names of methods, as Python strings, for slow_method
S_NAME_MEAN = 96
S_NAME_AXIS = 112
S_UNIQUE = 120      # CPython's own test for "nothing else can see this object", where it has one
S_NUM = 128         # a number just read from a Python object: 16 bytes
S_TMP = 144         # room for three whole numbers
S_FORKS = 168       # the child-process hook is in place
S_DEALLOC = 176     # what every type of this file frees its objects with: how one is known
S_NUM2 = 184        # two Python numbers as the loop's kind of number: 16 bytes each
S_SFREE = 216       # freed scalar objects kept
S_SFREE_AT = 224
S_UFUNC = 232       # the type of the functions
S_RFN = 240         # for a reduction: the loop that takes a whole row into one number
S_DTYPES = 512      # the dtype objects, by kind
S_SCALARS = 640     # the scalar types, by kind
S_ABSTRACT = 768    # generic, number, integer, signedinteger, unsignedinteger, inexact, floating, complexfloating
S_OUT = 1024        # the shape of a result
S_ZS = 1088         # the steps of the result, and of the two operands along the result's dimensions
S_XS = 1152
S_YS = 1216
S_XN = 1280         # the steps of an operand that was copied as another kind
S_YN = 1344
S_OPS = 1408        # the two operands of a loop: [pointer][nd][shape][steps][memory to free]
S_ND = 1536         # for _nd: shape, three sets of steps, where it is in each dimension
S_JOB = 1856        # a loop shared among the cores: what pk_job reads (152 bytes)
S_TENSOR = 2048     # the types party.torch made of its tensor, what does the rest for them, and whether operations are recorded
S_PARAM = 2056
S_TSLOW = 2064
S_GRADS = 2072
S_TREST = 2080
S_SIZE = 2088
S_NAME_VIEW = 2096
S_NAME_TRANSPOSE = 2104
S_NODE = 2112       # the type of a place in a graph, how many were made, and those waiting to be let go
S_COUNT = 2120
S_DYING = 2128
S_QUEUE = 2136
S_NAME_LEAF = 2144
S_NAME_WATCH = 2152
S_NAME_KEEP = 2160
S_THREADS = 2168    # how many threads PyTorch would have
S_TRENEW = 2176     # makes the history of a view anew, after its memory was changed in place
S_WORDS = 2184      # room for random words, kept
S_OP = 2192         # the type of party.torch's operations, the usual kind of float, and the name "dim"
S_FLOAT = 2200
S_NAME_DIM = 2208
S_GIVEN = 2216      # room for arguments passed on
S_TDTYPES = 2248    # party.torch's dtypes, by kind
S_RSTATE = 2376     # the state of its usual generator
S_FZERO = 2384      # 0.0 and 1.0 as Python has them, and more names
S_FONE = 2392
S_NAME_LOW = 2400
S_NAME_HIGH = 2408
S_SLICE = 2416      # a loop of _nd that is shared: what its pieces read (64 bytes)
S_ANYWAY = 2480     # whether a reduction may be put together from parts: the order does not matter to it
S_FIELDS = 2488     # the arguments of a loop that takes a row of them (40)
S_FREELY = 2808     # whether a product of floats may be put together from parts
STATE = 2816
S_WORK = 3072       # what one number of the next loop costs, in eightieths of a nanosecond (0: 8 of them)
S_SPAN = 3080       # something else that is shared among the cores: what its pieces read (64 bytes)
S_MIX = 3208        # for loops whose operands are cast on the way: see _mixed()
S_GOT = 3344        # the arguments of a draw, by name (W_SIZE ...)
S_WORDS_OF = 3400   # those names
S_NAME_BITS = 3456
S_NAME_MEM = 3464
S_DRAWN = 3472      # the methods the native draws took the place of
S_ZIGGURATS = 3480  # two tables
S_LITTLE = 3496     # small blocks let go and kept, by size
S_ENTRIES = 3504    # how far into a tuple its entries start
S_KEEP = 3232       # whether the reduction now asked for keeps its dimensions
S_NAME_KEEPDIMS = 3240
S_NAME_DTYPE = 3248
S_SPECS = 3256      # the dtypes by what names them: a dict of Python's
S_ONE_ARG = 3264    # room for one pointer
S_JOIN = 3336       # for a reduction: the loop that puts two answers together
S_PERM = 3272       # the dimensions in the order their numbers lie in memory, the farthest apart first
S_TASIDE = 4096     # what a run of gradients asks of Python, whether one is under way, and its number
S_WALKING = 4104
S_RUN = 4112
S_FP = 4200         # fp(what was noted, op): says what the processor noted in a loop, as the user wants it
S_FPMASK = 4208     # which of it anybody wants to know
S_DISPATCH = 4216   # dispatch(function, *args, **kwargs): a function called with something that may have its own version of it
S_FUNCTION = 4224   # the type of the module's functions
S_TRUTHS = 4240     # False and True as scalars, of which there is one each
S_SLOWED = 4232     # whether Python did the operation, and has said what there is to say about it
ROOM = 4320         # what is asked for, for all of the above

ADD, SUB, MUL, DIV, FLOORDIV, MOD, POW, MAXIMUM, MINIMUM = 1, 2, 3, 4, 5, 6, 7, 8, 9
EQ, NE, LT, LE, GT, GE, LAND, LOR, LXOR, ATAN2, HYPOT, BAND, BOR, BXOR = 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
SHL, SHR, FMAX, FMIN, COPYSIGN, FMOD, NEXTAFTER = 24, 25, 26, 27, 28, 29, 31
MATMUL = 30         # what slow() is told for @
TWOS = 32           # rows in the table of two-operand loops
NEG, ABS, SQRT, EXP, LOG, SIN, COS, TAN, TANH, RINT, SIGN, SQUARE, RECIP = 1, 2, 3, 4, 5, 8, 9, 10, 16, 20, 21, 22, 23
NOT, ISNAN, ISINF, ISFINITE, EXPM1, CBRT, POSITIVE, INVERT, CONJ, EXP2, ATANH, SIGNBIT = 24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 37, 38
ONES = 39           # rows in the table of one-operand loops

MAXINT = 9223372036854775807
MINUS_INF = -4503599627370496   # the bits of -inf, read as a whole number
SMALL = 48          # up to this many numbers are sorted by insertion,
RUN = 32            # up to MIDDLE in runs of RUN that are merged,
MIDDLE = 288        # and more than that by their bytes
PAR = 32768         # from this many numbers on, a loop is shared among the cores (PAR_MIN in _front.s)
KEEP = 32           # array objects kept
LITTLE = 4096       # blocks of up to so many bytes are kept, a few of each size
BIG = 65536         # blocks from this many bytes up are kept warm

ST = 0


def _state() -> int:
    return ST


# ---- the kinds of number -----------------------------------------------------------------

def _item(t: int) -> int:
    """The bytes of one number of kind t."""
    return __load8(__cstr("1112244882488@00") + t) - 48


def _cls(t: int) -> int:
    """The family of kind t: 0 true-or-false, 1 whole numbers, 2 whole numbers from 0, 3 floats, 4 complex."""
    return __load8(__cstr("0121212123334455") + t) - 48


def _order(t: int) -> int:
    """Where a kind stands when a result is written into an array of another kind: a kind may
    be written into its own family and those after it (bool, from 0, whole, float, complex)."""
    c = _cls(t)
    if c == 1:
        return 2
    if c == 2:
        return 1
    return c


def _promote(a: int, b: int) -> int:
    """The kind that holds both: NumPy's table."""
    return __load8(__cstr("abcdefghijklmnbbddffhhljklmncdcdefghijklmnddddffhhlkklmnefefefghikklmnffffffhhllllnnghghghghilllnnhhhhhhhhllllnnilililililllnnjjjkklllljklmnkkkkkllllkklmnllllllllllllnnmmmmmnnnnmmnmnnnnnnnnnnnnnnn") + a * 14 + b) - 97


def _float_of(t: int) -> int:
    """The float kind a function of floats works in, given numbers of kind t."""
    if t <= U1:
        return F2
    if t <= U2:
        return F4
    if t <= U8:
        return F8
    return t


def promote(a: int, b: int) -> int:
    return _promote(a, b)


# ---- memory ----------------------------------------------------------------------

def _block(nbytes: int) -> int:
    """A block with room for `nbytes`, and one holder. There is room past the end for a loop
    that writes a few numbers more than it keeps."""
    need = nbytes + 80
    if need <= LITTLE:
        need = (need + 15) // 16 * 16
        at = __load64(ST + S_LITTLE) + need     # by size: [the last one let go, which says where the one before is][how many]
        b = __load64(at)
        if b != 0:
            __store64(at, __load64(b))
            __store64(at + 8, __load64(at + 8) - 1)
            __store64(b, 1)
            return b
    if need >= BIG:
        table = __load64(ST + S_CACHE)
        for i in range(8):
            b = __load64(table + i * 16)
            if b != 0:
                have = __load64(table + i * 16 + 8)
                if have >= need and have <= need * 2:
                    __store64(table + i * 16, 0)
                    __store64(b, 1)
                    return b
        # the numbers, 16 bytes after the start of the block, begin on a line of the cache
        b = __c("aligned_alloc", 128, (need + 240) // 128 * 128) + 112
    elif need >= 512:               # the numbers where malloc itself would put them
        b = __c("malloc", need + 64) + 48
    else:
        b = __c("malloc", need)
    __store64(b, 1)
    __store64(b + 8, need)
    return b


def _let_go(b: int):
    count = __load64(b) - 1
    if count > 0:
        __store64(b, count)
        return
    have = __load64(b + 8)
    if have >= HELD:
        have -= HELD
        __store64(b + 8, have)
        for i in range((have - 80) // 8):
            p = __load64(b + 16 + i * 8)
            if p != 0:
                __c("Py_DecRef", p)
    if have >= BIG:
        table = __load64(ST + S_CACHE)
        for i in range(8):
            if __load64(table + i * 16) == 0:
                __store64(table + i * 16, b)
                __store64(table + i * 16 + 8, have)
                return
        # the table is full: the first block in it goes, this one takes its place
        __c("free", __load64(table) - 112)
        __store64(table, b)
        __store64(table + 8, have)
        return
    if have <= LITTLE:
        at = __load64(ST + S_LITTLE) + have
        if __load64(at + 8) < 8:
            __store64(b, __load64(at))
            __store64(at, b)
            __store64(at + 8, __load64(at + 8) + 1)
            return
    if have >= 512:
        b -= 48
    __c("free", b)


def _object() -> int:
    """An array object with nothing in it yet."""
    kept = __load64(ST + S_FREE)
    if kept > 0:
        o = __load64(__load64(ST + S_FREE_AT) + (kept - 1) * 8)
        __store64(ST + S_FREE, kept - 1)
        __store64(o, 1)                 # one holder; its type it still has
    else:
        o = __c("PyObject_Malloc", OBJECT)
        __c("PyObject_Init", o, __load64(ST + S_TYPE))
    __store64(o + WEAK, 0)
    return o


def _fields(o: int, data: int, block: int, nd: int, size: int, t: int):
    __store64(o + DATA, data)
    __store64(o + BLOCK, block)
    __store64(o + ND, nd)
    __store64(o + SIZE, size)
    __store64(o + TYPE, t)
    __store64(o + ITEM, _item(t))
    __store64(o + BASE, 0)
    d = __load64(ST + S_DTYPES + t * 8)
    __c("Py_IncRef", d)
    __store64(o + DTYPE, d)


def _scalar(t: int) -> int:
    """A scalar of kind t, its number zero."""
    kept = __load64(ST + S_SFREE)
    if kept > 0:
        o = __load64(__load64(ST + S_SFREE_AT) + (kept - 1) * 8)
        __store64(ST + S_SFREE, kept - 1)
    else:
        o = __c("PyObject_Malloc", SCALAR)
    __c("PyObject_Init", o, __load64(ST + S_SCALARS + t * 8))
    __store64(o + VALUE, 0)
    __store64(o + VALUE + 8, 0)
    _fields(o, o + VALUE, 0, 0, 1, t)
    __store64(o + FLAGS, 1)
    return o


def _truth(yes: bool) -> int:
    """True or False as a scalar: the one there is."""
    at = ST + S_TRUTHS + (8 if yes else 0)
    if __load64(at) == 0:
        o = _scalar(B1)
        __store8(o + VALUE, 1 if yes else 0)
        __store64(at, o)
    __c("Py_IncRef", __load64(at))
    return __load64(at)


def _settled(o: int) -> int:
    """A result; a scalar that is true or false becomes the one there is of it."""
    if __load64(o + 8) != __load64(ST + S_SCALARS + B1 * 8):
        return o
    yes = __load8(o + VALUE) != 0
    __c("Py_DecRef", o)
    return _truth(yes)


def _scalar_at(t: int, p: int) -> int:
    """A scalar with the number of kind t that is at p."""
    if t == B1:
        return _truth(__load8(p) != 0)
    o = _scalar(t)
    item = _item(t)
    if item == 8:
        __store64(o + VALUE, __load64(p))
    elif item == 4:
        __store32(o + VALUE, __load32(p))
    elif item == 1:
        __store8(o + VALUE, __load8(p))
    else:
        __c("memcpy", o + VALUE, p, item)
    return o


def dealloc(o: int):
    st = ST
    tp = __load64(o + 8)
    array = tp == __load64(st + S_TYPE)
    own = array or __load64(tp + 48) == __load64(st + S_DEALLOC)        # not of a type that a user derived
    if array or (not own and __c("PyType_IsSubtype", tp, __load64(st + S_TYPE)) != 0):
        if __load64(o + WEAK) != 0:
            __c("PyObject_ClearWeakRefs", o)
    b = __load64(o + BLOCK)
    if b != 0:
        _let_go(b)
    base = __load64(o + BASE)
    if base != 0:
        __c("Py_DecRef", base)
    __c("Py_DecRef", __load64(o + DTYPE))
    if array:
        kept = __load64(st + S_FREE)
        if kept < KEEP:
            __store64(__load64(st + S_FREE_AT) + kept * 8, o)
            __store64(st + S_FREE, kept + 1)
            return                          # (it goes on holding its type)
        else:
            __c("PyObject_Free", o)
    elif own:
        kept = __load64(st + S_SFREE)
        if kept < KEEP:
            __store64(__load64(st + S_SFREE_AT) + kept * 8, o)
            __store64(st + S_SFREE, kept + 1)
        else:
            __c("PyObject_Free", o)
    else:
        __c("pk_go", __c("PyType_GetSlot", tp, 74), o)          # Py_tp_free
    __c("Py_DecRef", tp)


def _as_wide(o: int, item: int, dt: int):
    """Makes o, just made, an array of kind WIDE with this dtype."""
    __store64(o + TYPE, WIDE)
    __store64(o + ITEM, item)
    __c("Py_IncRef", dt)
    __c("Py_DecRef", __load64(o + DTYPE))
    __store64(o + DTYPE, dt)


def _new_wide(nd: int, shape: int, item: int, dt: int, objects: bool) -> int:
    """A new array of elements that are not numbers of this file's, all their bytes zero."""
    o = _object()
    size = 1
    step = item
    for d in range(nd - 1, -1, -1):
        n = __load64(shape + d * 8)
        __store64(o + SHAPE + d * 8, n)
        __store64(o + STEP + d * 8, step)
        step *= n
        size *= n
    b = _block(size * item)
    _fields(o, b + 16, b, nd, size, B1)
    _as_wide(o, item, dt)
    have = __load64(b + 8)
    if objects:
        __c("memset", b + 16, 0, have - 80)
        __store64(b + 8, have + HELD)
        __store64(o + FLAGS, 5)
    else:
        __c("memset", b + 16, 0, size * item)
        __store64(o + FLAGS, 1)
    return o


def _new_as(a: int, nd: int, shape: int) -> int:
    """A new array of this shape with elements like a's."""
    t = __load64(a + TYPE)
    if t == WIDE:
        return _new_wide(nd, shape, __load64(a + ITEM), __load64(a + DTYPE), (__load64(a + FLAGS) & 4) != 0)
    return _new(nd, shape, t)


def _hold(o: int):
    """o's elements, just copied into it, are Python objects: one more holder for each."""
    if (__load64(o + FLAGS) & 4) == 0:
        return
    p = __load64(o + DATA)
    for i in range(__load64(o + SIZE)):
        x = __load64(p + i * 8)
        if x != 0:
            __c("Py_IncRef", x)


def _owned(a: int) -> bool:
    """Whether the memory a looks at lets go of the objects in it when it goes: an object put over another then lets go of that one.
    (An object in a field of a record is never let go of, for the records are copied as bytes.)"""
    b = __load64(a + BLOCK)
    return b != 0 and __load64(b + 8) >= HELD


def _put_object(p: int, x: int, owned: bool):
    """The object x into the place at p."""
    if x != 0:
        __c("Py_IncRef", x)
    old = __load64(p)
    __store64(p, x)
    if old != 0 and owned:
        __c("Py_DecRef", old)


def _new(nd: int, shape: int, t: int) -> int:
    """A new array of kind t with the shape at `shape`, on a block of its own, its numbers not yet set."""
    o = _object()
    item = _item(t)
    size = 1
    step = item
    for d in range(nd - 1, -1, -1):
        n = __load64(shape + d * 8)
        __store64(o + SHAPE + d * 8, n)
        __store64(o + STEP + d * 8, step)
        step *= n
        size *= n
    b = _block(size * item)
    _fields(o, b + 16, b, nd, size, t)
    __store64(o + FLAGS, 1)
    return o


def _like(a: int, t: int) -> int:
    """A new array of a's shape and kind t."""
    return _new(__load64(a + ND), a + SHAPE, t)


def make(nd: int, d0: int, d1: int, d2: int, d3: int, d4: int, d5: int, t: int) -> int:
    """For Python: a new array of the shape d0 ... (the first nd of them) and kind t, its numbers not yet set."""
    tmp = ST + S_OUT
    __store64(tmp, d0)
    __store64(tmp + 8, d1)
    __store64(tmp + 16, d2)
    __store64(tmp + 24, d3)
    __store64(tmp + 32, d4)
    __store64(tmp + 40, d5)
    return _new(nd, tmp, t)


def _view(a: int, data: int) -> int:
    """Another window on a's memory that starts at `data`, of a's kind; its shape and steps are still to be set."""
    o = _object()
    b = __load64(a + BLOCK)
    t = __load64(a + TYPE)
    if t == WIDE:
        _fields(o, data, b, 0, 0, B1)
        _as_wide(o, __load64(a + ITEM), __load64(a + DTYPE))
    else:
        _fields(o, data, b, 0, 0, t)
    __store64(o + FLAGS, __load64(a + FLAGS) & 6)
    if b != 0:
        __store64(b, __load64(b) + 1)
    else:
        base = __load64(a + BASE)
        if base == 0:
            base = a
        __c("Py_IncRef", base)
        __store64(o + BASE, base)
    return o


def _of(o: int, a: int) -> int:
    """o, a window that Python sees made from a: it says so (o.base), and keeps alive the array that the memory was made for."""
    if __load64(o + BLOCK) == 0 or __load64(o + BASE) != 0:
        return o
    base = __load64(a + BASE)
    if base == 0 or __load64(base + 8) != __load64(ST + S_TYPE):
        base = a
    __c("Py_IncRef", base)
    __store64(o + BASE, base)
    return o


def _finish(o: int, nd: int):
    """The size of a window, and whether its numbers are in order in memory, from its shape and steps."""
    __store64(o + ND, nd)
    size = 1
    want = __load64(o + ITEM)
    flat = 1
    for d in range(nd - 1, -1, -1):
        n = __load64(o + SHAPE + d * 8)
        if __load64(o + STEP + d * 8) != want and n != 1:
            flat = 0
        want *= n
        size *= n
    __store64(o + SIZE, size)
    __store64(o + FLAGS, (__load64(o + FLAGS) & 6) | flat)


def window(a: int, offset: int, nd: int, d0: int, d1: int, d2: int, d3: int, d4: int, d5: int,
           s0: int, s1: int, s2: int, s3: int, s4: int, s5: int, t: int) -> int:
    """For Python: another window on a's memory. It starts `offset` bytes after a's first number,
    has the shape d0 ... and the steps s0 ... (in bytes), and reads the memory as kind t.
    Nothing is checked: Python worked them out."""
    o = _view(a, __load64(a + DATA) + offset)
    if t != __load64(a + TYPE):
        __store64(o + TYPE, t)
        __store64(o + ITEM, _item(t))
        d = __load64(ST + S_DTYPES + t * 8)
        __c("Py_IncRef", d)
        __c("Py_DecRef", __load64(o + DTYPE))
        __store64(o + DTYPE, d)
    __store64(o + SHAPE, d0)
    __store64(o + SHAPE + 8, d1)
    __store64(o + SHAPE + 16, d2)
    __store64(o + SHAPE + 24, d3)
    __store64(o + SHAPE + 32, d4)
    __store64(o + SHAPE + 40, d5)
    __store64(o + STEP, s0)
    __store64(o + STEP + 8, s1)
    __store64(o + STEP + 16, s2)
    __store64(o + STEP + 24, s3)
    __store64(o + STEP + 32, s4)
    __store64(o + STEP + 40, s5)
    _finish(o, nd)
    return o


def scalar_of(a: int) -> int:
    """For Python: the scalar with the one number of a."""
    return _scalar_at(__load64(a + TYPE), __load64(a + DATA))


def _natural(to: int, nd: int, shape: int, item: int):
    """The steps of numbers that lie one after the other, for this shape, written at `to`."""
    step = item
    for d in range(nd - 1, -1, -1):
        __store64(to + d * 8, step)
        step *= __load64(shape + d * 8)


# ---- a loop over every row ---------------------------------------------------------------------

def _call(kind: int, fn: int, p0: int, p1: int, p2: int, n: int, a0: int, a1: int, a2: int):
    if kind == 2:
        __c("pk_go", fn, p0, p1, p2, n, a1, a2)
    elif kind == 3:
        if a0 == 0:                 # the answer stays where it is: the row is taken into it
            __c("pk_go", __load64(ST + S_RFN), p0, p1, n, a1)
        else:                       # an answer for each number of the row
            __c("pk_go", fn, p0, p0, p1, n, a0, a1)
    elif kind == 1:
        __c("pk_go", fn, p0, p1, n, a1)
    else:
        __c("pk_go", fn, p0, p1, n, a0, a1)


WORTH = 262144      # this much work (see S_WORK) is worth a second core


def _turned(size: int, p0: int, t0: int, p1: int, a1: int, rows: int, n: int) -> bool:
    """A table copied with rows for columns: p1's numbers lie one after the other down the columns."""
    fn = 0
    if size == 8:
        fn = __extern("pk_q_turn_8")
    elif size == 4:
        fn = __extern("pk_q_turn_4")
    elif size == 1:
        fn = __extern("pk_q_turn_1")
    elif size == 2:
        fn = __extern("pk_q_turn_2")
    elif size == 16:
        fn = __extern("pk_q_turn_16")
    else:
        return False
    if rows * n * size < WORTH or rows < 64:
        __c("pk_go", fn, p0, t0, p1, a1, rows, n)
        return True
    _job(fn, 4)
    _arg(0, p0, t0 * 16)                # sixteen rows of the answer to a step: each piece is a whole number of those
    _arg(1, t0, 0)
    _arg(2, p1, size * 16)
    _arg(3, a1, 0)
    _arg(5, n, 0)
    if __load64(__extern("pk_pool") + 104) == 0:
        _pool()
    rest = rows % 16
    __c("pk_share", __extern("pk_q_turn_job"), ST + S_JOB, rows // 16, rows // 256 + 1)
    if rest != 0:
        done = rows - rest
        __c("pk_go", fn, p0 + done * t0, t0, p1 + done * size, a1, rest, n)
    return True


def _nd(kind: int, fn: int, nd: int, shape: int, p0: int, s0: int, p1: int, s1: int, p2: int, s2: int):
    """Runs the loop fn over memory laid out by `shape` and, for each pointer, its steps along
    each dimension. kind 2: fn(p0, p1, p2, n, p1's step, p2's step). kind 1: fn(p0, p1, n, p1's
    step). kind 0, a cast: fn(p0, p1, n, p0's step, p1's step). kind 3, a reduction: p0 is the
    answer, which does not move along the dimensions that are reduced. The loop is called for as
    long a row as lies evenly in memory: once, when everything does; and on several cores when there
    is enough to do."""
    cost = __load64(ST + S_WORK)
    if cost == 0:                   # a cast, a copy or a reduction: by the bytes of the numbers it makes, or reads
        cost = 8
        if nd > 0:
            by = __load64((s1 if kind == 3 else s0) + nd * 8 - 8)
            if kind == 0 and __load64(s1 + nd * 8 - 8) > by:
                by = __load64(s1 + nd * 8 - 8)
            if by > 0 and by < 8:
                cost = by
    __store64(ST + S_WORK, 0)
    if nd == 0:
        _call(kind, fn, p0, p1, p2, 1, 0, 0, 0)
        return
    if nd == 1:
        n = __load64(shape)
        if n * cost < WORTH:
            if n != 0:
                _call(kind, fn, p0, p1, p2, n, __load64(s0), __load64(s1), __load64(s2) if kind == 2 else 0)
            return
    sh = ST + S_ND
    t0 = sh + 64
    t1 = sh + 128
    t2 = sh + 192
    cnt = sh + 256
    m = 0
    for d in range(nd):             # dimensions of one are left out
        n = __load64(shape + d * 8)
        if n == 0:
            return
        if n != 1:
            __store64(sh + m * 8, n)
            __store64(t0 + m * 8, __load64(s0 + d * 8))
            __store64(t1 + m * 8, __load64(s1 + d * 8))
            if kind == 2:
                __store64(t2 + m * 8, __load64(s2 + d * 8))
            m += 1
    if m == 0:
        _call(kind, fn, p0, p1, p2, 1, 0, 0, 0)
        return
    while m > 1:                    # rows that follow one another in memory are one longer row
        w = __load64(sh + m * 8 - 8)
        if __load64(t0 + m * 8 - 16) != __load64(t0 + m * 8 - 8) * w or __load64(t1 + m * 8 - 16) != __load64(t1 + m * 8 - 8) * w:
            break
        if kind == 2 and __load64(t2 + m * 8 - 16) != __load64(t2 + m * 8 - 8) * w:
            break
        __store64(sh + m * 8 - 16, __load64(sh + m * 8 - 16) * w)
        __store64(t0 + m * 8 - 16, __load64(t0 + m * 8 - 8))
        __store64(t1 + m * 8 - 16, __load64(t1 + m * 8 - 8))
        if kind == 2:
            __store64(t2 + m * 8 - 16, __load64(t2 + m * 8 - 8))
        m -= 1
    last = m - 1
    width = __load64(sh + last * 8)
    a0 = __load64(t0 + last * 8)
    a1 = __load64(t1 + last * 8)
    a2 = 0
    if kind == 2:
        a2 = __load64(t2 + last * 8)
    if m == 2 and kind == 0:
        rows = __load64(sh)
        if __load64(t1) == a0 and a1 >= a0 * rows and __load64(t0) >= a0 * width and rows > 3 and width > 3:
            # (a cast of numbers to their own kind is a copy of so many bytes each)
            if fn == __extern("pk_q_copy_16") and a0 == 16 or fn == __extern("pk_q_copy_8") and a0 == 8 or fn == __extern("pk_q_copy_4") and a0 == 4 or fn == __extern("pk_q_copy_1") and a0 == 1 or fn == __extern("pk_q_copy_2") and a0 == 2:
                if _turned(a0, p0, __load64(t0), p1, a1, rows, width):
                    return
        if __load64(t0) < a0 and __load64(t0) > 0:
            # written down the columns: the other way round, the numbers written lie one after the other
            __store64(sh, width)
            __store64(sh + 8, rows)
            __store64(t0 + 8, __load64(t0))
            __store64(t0, a0)
            __store64(t1 + 8, __load64(t1))
            __store64(t1, a1)
            width = rows
    size = width
    for d in range(last):
        size *= __load64(sh + d * 8)
    if size * cost >= WORTH and _nd_shared(kind, fn, m, size, cost, p0, p1, p2):
        return
    if m == 1:
        _call(kind, fn, p0, p1, p2, width, a0, a1, a2)
        return
    _nd_rows(kind, fn, sh, sh + 256, m, __load64(sh), p0, p1, p2)


def _nd_rows(kind: int, fn: int, sh: int, cnt: int, m: int, rows: int, p0: int, p1: int, p2: int):
    """The loop for every row of what _nd laid out at sh (shape, and the steps of three pointers), for the
    first `rows` places of the outermost dimension."""
    t0 = sh + 64
    t1 = sh + 128
    t2 = sh + 192
    last = m - 1
    width = __load64(sh + last * 8)
    a0 = __load64(t0 + last * 8)
    a1 = __load64(t1 + last * 8)
    a2 = 0
    if kind == 2:
        a2 = __load64(t2 + last * 8)
    if m == 2:
        if kind == 3 and a0 == 0:       # into one number each: called as a loop of one operand is
            __c("pk_q_table", __load64(ST + S_RFN), 1, p0, p1, 0, width, 0, a1, 0, rows, __load64(t0), __load64(t1), 0)
        else:
            __c("pk_q_table", fn, kind, p0, p1, p2, width, a0, a1, a2, rows, __load64(t0), __load64(t1), __load64(t2) if kind == 2 else 0)
        return
    for d in range(m):
        __store64(cnt + d * 8, 0)
    while True:
        _call(kind, fn, p0, p1, p2, width, a0, a1, a2)
        d = last - 1
        while d >= 0:
            c = __load64(cnt + d * 8) + 1
            n = __load64(sh + d * 8)
            if d == 0:
                n = rows
            p0 += __load64(t0 + d * 8)
            p1 += __load64(t1 + d * 8)
            if kind == 2:
                p2 += __load64(t2 + d * 8)
            if c < n:
                __store64(cnt + d * 8, c)
                break
            p0 -= __load64(t0 + d * 8) * n
            p1 -= __load64(t1 + d * 8) * n
            if kind == 2:
                p2 -= __load64(t2 + d * 8) * n
            __store64(cnt + d * 8, 0)
            d -= 1
        if d < 0:
            break


# A big loop is shared among the cores. No piece depends on another: each number of the result comes
# from one piece, which works as one core alone would. Only a reduction to one number is put together
# from several, and only where the order does not matter to the answer.
#   the job: [kind][loop][dimensions][p0][p1][p2][what the pieces found, 64 bytes each][how many to a piece]

def nd_line(j: int, first: int, count: int):
    """Part of one long row."""
    sh = ST + S_ND
    a0 = __load64(sh + 64)
    a1 = __load64(sh + 128)
    a2 = 0
    kind = __load64(j)
    if kind == 2:
        a2 = __load64(sh + 192)
    _call(kind, __load64(j + 8), __load64(j + 24) + first * a0, __load64(j + 32) + first * a1, __load64(j + 40) + first * a2, count, a0, a1, a2)


def nd_outer(j: int, first: int, count: int):
    """Some of the rows."""
    sh = ST + S_ND
    cnt = __c("malloc", 64)
    kind = __load64(j)
    p2 = __load64(j + 40)
    if kind == 2:
        p2 += first * __load64(sh + 192)
    _nd_rows(kind, __load64(j + 8), sh, cnt, __load64(j + 16), count, __load64(j + 24) + first * __load64(sh + 64), __load64(j + 32) + first * __load64(sh + 128), p2)
    __c("free", cnt)


def nd_columns(j: int, first: int, count: int):
    """Some of the columns, for a reduction that adds row after row to one row of answers."""
    sh = ST + S_ND
    a0 = __load64(sh + 72)
    a1 = __load64(sh + 136)
    p0 = __load64(j + 24) + first * a0
    p1 = __load64(j + 32) + first * a1
    for r in range(__load64(sh)):
        _call(3, __load64(j + 8), p0, p1, 0, count, a0, a1, 0)
        p1 += __load64(sh + 128)


def nd_found(j: int, first: int, count: int):
    """Part of a reduction to one number: into a place of its own."""
    a1 = __load64(ST + S_ND + 128)
    z = __load64(j + 48) + first // __load64(j + 56) * 64
    __c("pk_go", __load64(ST + S_RFN), z, __load64(j + 32) + first * a1, count, a1)


def _nd_shared(kind: int, fn: int, m: int, size: int, cost: int, p0: int, p1: int, p2: int) -> bool:
    """Shares what _nd laid out among the cores; False when one core has to do it."""
    sh = ST + S_ND
    j = ST + S_SLICE
    width = __load64(sh + m * 8 - 8)
    _helpers()
    if __load64(__extern("pk_pool") + 88) == 0:
        return False
    __store64(j, kind)
    __store64(j + 8, fn)
    __store64(j + 16, m)
    __store64(j + 24, p0)
    __store64(j + 32, p1)
    __store64(j + 40, p2)
    if m == 1:
        each = size // 24 // 64 * 64 + 64
        if each * cost < 65536:
            each = 65536 // cost // 64 * 64 + 64
        if kind != 3:
            __c("pk_share", __job("nd_line"), j, width, each)
            return True
        if __load64(sh + 64) != 0 or __load64(ST + S_ANYWAY) == 0:
            return False
        pieces = (width + each - 1) // each
        found = __c("malloc", pieces * 64)
        for i in range(pieces):         # each starts from what the whole starts from: nothing, or the first number
            __c("memcpy", found + i * 64, p0, 16)
        __store64(j + 48, found)
        __store64(j + 56, each)
        __c("pk_share", __job("nd_found"), j, width, each)
        for i in range(pieces):
            __c("pk_go", __load64(ST + S_JOIN), p0, p0, found + i * 64, 1, 0, 0)
        __c("free", found)
        return True
    if kind == 3 and __load64(sh + 64) == 0:
        if m != 2 or __load64(sh + 72) == 0 or width < 256:
            return False
        __c("pk_share", __job("nd_columns"), j, width, width // 12 // 64 * 64 + 64)
        return True
    if kind != 3 and __load64(sh + 64) == 0:
        return False
    rows = __load64(sh)
    if rows < 2:
        return False
    each = (rows + 23) // 24
    while each < rows and each * (size // rows) * cost < 65536:
        each *= 2
    __c("pk_share", __job("nd_outer"), j, rows, each)
    return True


def _cast_fn(src: int, dst: int) -> int:
    return __load64(__extern("pk_casts") + (src * 16 + dst) * 8)


def copy_piece(j: int, first: int, count: int):
    __c("memcpy", __load64(j) + first * 65536, __load64(j + 8) + first * 65536, count * 65536)


def _copy(to: int, x: int, bytes: int):
    """memcpy, on several cores when there is much."""
    whole = bytes // 65536
    if whole >= 16:
        _helpers()
        j = ST + S_SLICE
        __store64(j, to)
        __store64(j + 8, x)
        __c("pk_share", __job("copy_piece"), j, whole, whole // 24 + 1)
        to += whole * 65536
        x += whole * 65536
        bytes -= whole * 65536
    __c("memcpy", to, x, bytes)


def _walk(a: int, at: int, size: int, item: int, out: bool):
    """Every element of a, in row order, copied to the memory at `at`, or from there into a."""
    nd = __load64(a + ND)
    cnt = __c("calloc", MOST, 8)
    p = __load64(a + DATA)
    for i in range(size):
        if out:
            __c("memcpy", at, p, item)
        else:
            __c("memcpy", p, at, item)
        at += item
        d = nd - 1
        while d >= 0:
            c = __load64(cnt + d * 8) + 1
            p += __load64(a + STEP + d * 8)
            if c < __load64(a + SHAPE + d * 8):
                __store64(cnt + d * 8, c)
                break
            p -= __load64(a + STEP + d * 8) * c
            __store64(cnt + d * 8, 0)
            d -= 1
    __c("free", cnt)


def _row_order(a: int, dst: int, t: int):
    """a's numbers, in row order and as kind t, to the memory at dst."""
    size = __load64(a + SIZE)
    if size == 0:
        return
    ta = __load64(a + TYPE)
    if ta == t and (__load64(a + FLAGS) & 1) != 0:
        _copy(dst, __load64(a + DATA), size * __load64(a + ITEM))
        return
    nd = __load64(a + ND)
    if t == WIDE or ta == WIDE:
        _walk(a, dst, size, __load64(a + ITEM), True)
        return
    nat = ST + S_ZS
    _natural(nat, nd, a + SHAPE, _item(t))
    _nd(0, _cast_fn(ta, t), nd, a + SHAPE, dst, nat, __load64(a + DATA), a + STEP, 0, 0)


def read_as(a: int, dst: int, t: int):
    """For Python: a's numbers in row order, as kind t, to memory it owns."""
    _row_order(a, dst, t)


def write_as(a: int, src: int, t: int):
    """For Python: the numbers of kind t at src, in row order, into a's window as a's kind."""
    size = __load64(a + SIZE)
    if size == 0:
        return
    ta = __load64(a + TYPE)
    if ta == t and __load64(a + FLAGS) == 1:
        __c("memmove", __load64(a + DATA), src, size * __load64(a + ITEM))
        return
    nd = __load64(a + ND)
    nat = ST + S_ZS
    _natural(nat, nd, a + SHAPE, _item(t))
    _nd(0, _cast_fn(t, ta), nd, a + SHAPE, __load64(a + DATA), a + STEP, src, nat, 0, 0)


def fill_as(a: int, src: int, t: int):
    """For Python: the one number of kind t at src, into every place of a."""
    nd = __load64(a + ND)
    zero = ST + S_ZS
    for d in range(MOST):
        __store64(zero + d * 8, 0)
    _nd(0, _cast_fn(t, __load64(a + TYPE)), nd, a + SHAPE, __load64(a + DATA), a + STEP, src, zero, 0, 0)


def cast(a: int, t: int) -> int:
    """For Python: a new array with a's numbers as kind t."""
    ta = __load64(a + TYPE)
    if t == WIDE or ta == WIDE:
        if t != ta:
            return _error(2, a, 0, 100)
        o = _new_as(a, __load64(a + ND), a + SHAPE)
        _row_order(a, __load64(o + DATA), t)
        _hold(o)
        return o
    o = _like(a, t)
    _row_order(a, __load64(o + DATA), t)
    return o


def flags_of(a: int) -> int:
    return __load64(a + FLAGS)


def over_memory(p: int, size: int, holder: int, closed: int) -> int:
    """For Python: `size` bytes of memory that is somebody else's, which `holder` keeps there, as an array of uint8."""
    o = _object()
    _fields(o, p, 0, 1, size, U1)
    __c("Py_IncRef", holder)
    __store64(o + BASE, holder)
    __store64(o + SHAPE, size)
    __store64(o + STEP, 1)
    __store64(o + FLAGS, 3 if closed != 0 else 1)
    return o


def set_readonly(a: int, yes: int):
    """For Python: whether a may be written to."""
    __store64(a + FLAGS, (__load64(a + FLAGS) & 5) | (2 if yes != 0 else 0))


def _noted(op: int) -> int:
    """After a loop: what the processor noted in it, told as the user wants it. 0, or -1 with an error raised."""
    f = __c("pk_fp_take") & __load64(ST + S_FPMASK)
    if op % 400 == ABS + 100:           # a length always has an answer: the loop for complex numbers divides 0 by 0 and throws that away
        f = f & 14
    if f == 0:
        return 0
    args = __c("malloc", 16)
    __store64(args, __c("PyLong_FromLongLong", f))
    __store64(args + 8, __c("PyLong_FromLongLong", op))
    out = __c("PyObject_Vectorcall", __load64(ST + S_FP), args, 2, 0)
    __c("Py_DecRef", __load64(args))
    __c("Py_DecRef", __load64(args + 8))
    __c("free", args)
    if out == 0:
        return -1
    __c("Py_DecRef", out)
    return 0


def fp_setup(say: int, dispatch: int):
    """For Python: the functions that say what the processor noted, and that find another type's version of a function."""
    __c("Py_IncRef", say)
    __store64(ST + S_FP, say)
    __c("Py_IncRef", dispatch)
    __store64(ST + S_DISPATCH, dispatch)


def fp_mask(mask: int) -> int:
    """For Python: which of what the processor notes somebody wants to know (what it was, when -1)."""
    was = __load64(ST + S_FPMASK)
    if mask >= 0:
        __store64(ST + S_FPMASK, mask)
    return was


def fp_open():
    __c("pk_fp_open")


def fp_noted(op: int) -> int:
    """For Python: after what it did itself."""
    if _noted(op) < 0:
        return 0
    return _nothing()


def _cast_as_it_lies(a: int, t: int) -> int:
    """A new array with a's numbers as kind t that lie in memory the way a's do."""
    nd = __load64(a + ND)
    if nd < 2 or not _memory_order(nd, a + SHAPE, a + STEP, a + STEP):
        return cast(a, t)
    shape = ST + S_OUT
    steps = ST + S_XS
    for d in range(nd):
        __store64(shape + d * 8, __load64(a + SHAPE + d * 8))
        __store64(steps + d * 8, __load64(a + STEP + d * 8))
    _permute(nd, shape)
    _permute(nd, steps)
    out = _new(nd, shape, t)
    _natural(ST + S_ZS, nd, shape, _item(t))
    _put_back(out, nd)
    _nd(0, _cast_fn(__load64(a + TYPE), t), nd, shape, __load64(out + DATA), ST + S_ZS, __load64(a + DATA), steps, 0, 0)
    return out


def address(a: int) -> int:
    return __load64(a + DATA)


def in_order(a: int) -> int:
    return __load64(a + FLAGS) & 1


def _lies_by_columns(a: int) -> int:
    """Whether the numbers of several dimensions lie one after the other with the first dimension running fastest: a
    result then lies so too, which Python sees to."""
    nd = __load64(a + ND)
    if __load64(a + FLAGS) & 1 != 0 or nd < 2:
        return 0
    step = __load64(a + ITEM)
    for d in range(nd):
        n = __load64(a + SHAPE + d * 8)
        if n != 1:
            if __load64(a + STEP + d * 8) != step:
                return 0
            step = step * n
    return 1


def kind_of(a: int) -> int:
    return __load64(a + TYPE)


def same_block(a: int, b: int) -> int:
    """1 when the two are windows on the same memory."""
    ba = __load64(a + BLOCK)
    if ba != 0:
        return 1 if ba == __load64(b + BLOCK) else 0
    if __load64(b + BLOCK) != 0:
        return 0
    ra = __load64(a + BASE)
    if ra == 0:
        ra = a
    rb = __load64(b + BASE)
    if rb == 0:
        rb = b
    return 1 if ra == rb else 0


# ---- what Python is told about an array ------------------------------------------

def get_shape(a: int, closure: int) -> int:
    nd = __load64(a + ND)
    t = __c("PyTuple_New", nd)
    at = t + __load64(ST + S_ENTRIES)
    for d in range(nd):
        __store64(at + d * 8, __c("PyLong_FromLongLong", __load64(a + SHAPE + d * 8)))
    return t


def set_shape(a: int, value: int, closure: int) -> int:
    """a.shape = value: Python works out whether it can be done."""
    return _set(a, __cstr("_set_shape"), value)


def set_steps(a: int, value: int, closure: int) -> int:
    """a.strides = value."""
    return _set(a, __cstr("_set_strides"), value)


def set_dtype(a: int, value: int, closure: int) -> int:
    """a.dtype = value."""
    return _set(a, __cstr("_set_dtype"), value)


def _set(a: int, name: int, value: int) -> int:
    """Calls a's method of this name with the value an attribute is to have."""
    if value == 0:
        __c("PyErr_SetString", __load64(__extern("PyExc_AttributeError")), __cstr("Cannot delete array attribute"))
        return -1
    text = __c("PyUnicode_InternFromString", name)
    both = __c("calloc", 2, 8)
    __store64(both, a)
    __store64(both + 8, value)
    out = __c("PyObject_VectorcallMethod", text, both, 2, 0)
    __c("free", both)
    __c("Py_DecRef", text)
    if out == 0:
        return -1
    __c("Py_DecRef", out)
    return 0


def get_T(a: int, closure: int) -> int:
    """The same memory with its dimensions in the opposite order."""
    nd = __load64(a + ND)
    if __load64(__load64(a + 8) + 48) != __load64(ST + S_DEALLOC):
        return _wide(a, __cstr("transpose"))
    if nd < 2:
        __c("Py_IncRef", a)
        return a
    o = _of(_view(a, __load64(a + DATA)), a)
    for d in range(nd):
        __store64(o + SHAPE + d * 8, __load64(a + SHAPE + (nd - 1 - d) * 8))
        __store64(o + STEP + d * 8, __load64(a + STEP + (nd - 1 - d) * 8))
    _finish(o, nd)
    return o


def get_steps(a: int, closure: int) -> int:
    nd = __load64(a + ND)
    t = __c("PyTuple_New", nd)
    for d in range(nd):
        __c("PyTuple_SetItem", t, d, __c("PyLong_FromLongLong", __load64(a + STEP + d * 8)))
    return t


def get_ndim(a: int, closure: int) -> int:
    return __c("PyLong_FromLongLong", __load64(a + ND))


def get_size(a: int, closure: int) -> int:
    return __c("PyLong_FromLongLong", __load64(a + SIZE))


def get_itemsize(a: int, closure: int) -> int:
    return __c("PyLong_FromLongLong", __load64(a + ITEM))


def get_nbytes(a: int, closure: int) -> int:
    return __c("PyLong_FromLongLong", __load64(a + ITEM) * __load64(a + SIZE))


def get_dtype(a: int, closure: int) -> int:
    d = __load64(a + DTYPE)
    __c("Py_IncRef", d)
    return d


def get_base(a: int, closure: int) -> int:
    """What Python is shown as the owner of a window's memory: whether there is one is what matters."""
    b = __load64(a + BASE)
    if b == 0:
        b = __extern("_Py_NoneStruct")
    __c("Py_IncRef", b)
    return b


def length(a: int) -> int:
    if __load64(a + ND) == 0:
        __c("PyErr_SetString", __load64(__extern("PyExc_TypeError")), __cstr("len() of unsized object"))
        return -1
    return __load64(a + SHAPE)


def _format(t: int) -> int:
    """How Python's own buffers name kind t."""
    if t == WIDE:
        return 0
    if t == F8:
        return __cstr("d")
    if t == I8:
        return __cstr("l")
    if t == B1:
        return __cstr("?")
    if t == F4:
        return __cstr("f")
    if t == I4:
        return __cstr("i")
    if t == U1:
        return __cstr("B")
    if t == I1:
        return __cstr("b")
    if t == I2:
        return __cstr("h")
    if t == U2:
        return __cstr("H")
    if t == U4:
        return __cstr("I")
    if t == U8:
        return __cstr("L")
    if t == F2:
        return __cstr("e")
    if t == C8:
        return __cstr("Zf")
    return __cstr("Zd")


def getbuffer(a: int, view: int, flags: int) -> int:
    """Python's buffer protocol: the array's memory as it lies, with its shape and steps."""
    form = _format(__load64(a + TYPE))
    flat = (__load64(a + FLAGS) & 1) != 0
    closed = (__load64(a + FLAGS) & 2) != 0
    if form == 0:                   # the dtype has the text ready, or says that there is none
        text = __c("PyObject_GetAttrString", __load64(a + DTYPE), __cstr("_format"))
        if text == 0:
            return -1
        form = __c("PyBytes_AsString", text)
        __c("Py_DecRef", text)      # (the dtype keeps it)
        if form == 0:
            __c("PyErr_Clear")
            __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("cannot include dtype in a buffer"))
            return -1
    if (flags & 1) != 0 and closed:
        __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("buffer source array is read-only"))
        return -1
    if not flat and ((flags & 24) != 24 or (flags & 56) == 56):      # steps were not asked for, or rows after one another were
        __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("ndarray is not C-contiguous"))
        return -1
    if (flags & 88) == 88:
        t = get_T(a, 0)
        turned = __load64(t + FLAGS) & 1
        __c("Py_DecRef", t)
        if turned == 0:
            __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("ndarray is not Fortran contiguous"))
            return -1
    __store64(view, __load64(a + DATA))
    __c("Py_IncRef", a)
    __store64(view + 8, a)
    __store64(view + 16, __load64(a + SIZE) * __load64(a + ITEM))
    __store64(view + 24, __load64(a + ITEM))
    __store32(view + 32, 1 if closed else 0)
    __store32(view + 36, __load64(a + ND))
    __store64(view + 40, form)
    __store64(view + 48, a + SHAPE)
    __store64(view + 56, a + STEP)
    __store64(view + 64, 0)
    __store64(view + 72, 0)
    return 0


# ---- one number of an array, as Python's own ---------------------------------------------------

def _one_number(a: int) -> bool:
    if __load64(a + ND) == 0:
        return True
    __c("PyErr_SetString", __load64(__extern("PyExc_TypeError")), __cstr("only 0-dimensional arrays can be converted to Python scalars"))
    return False


def _as_python(t: int, p: int) -> int:
    """The number of kind t at p as a Python int, float, complex or bool."""
    c = _cls(t)
    tmp = ST + S_NUM
    if c == 3:
        __c("pk_cast", tmp, p, 1, 0, 0, t * 16 + F8)
        return __call("PyFloat_FromDouble", 1, 0, __loadf(tmp))
    if c == 1:
        __c("pk_cast", tmp, p, 1, 0, 0, t * 16 + I8)
        return __c("PyLong_FromLongLong", __load64(tmp))
    if c == 2:
        __c("pk_cast", tmp, p, 1, 0, 0, t * 16 + U8)
        return __c("PyLong_FromUnsignedLongLong", __load64(tmp))
    if c == 0:
        return __c("PyBool_FromLong", __load8(p))
    __c("pk_cast", tmp, p, 1, 0, 0, t * 16 + C16)
    return __call("PyComplex_FromDoubles", 2, 0, __loadf(tmp), __loadf(tmp + 8))


def item(a: int) -> int:
    """For Python: a's one number as a Python number."""
    return _as_python(__load64(a + TYPE), __load64(a + DATA))


def _wide(a: int, name: int) -> int:
    """What Python's method of this name gives for an array that is not of this file's numbers."""
    text = __c("PyUnicode_InternFromString", name)
    out = _slow_method(text, a, 0, 0, 0)
    __c("Py_DecRef", text)
    return out


def nb_float(a: int) -> int:
    if __load64(a + TYPE) == WIDE:
        return _wide(a, __cstr("_wide_float"))
    if not _one_number(a):
        return 0
    t = __load64(a + TYPE)
    tmp = ST + S_NUM
    __c("pk_cast", tmp, __load64(a + DATA), 1, 0, 0, t * 16 + F8)
    return __call("PyFloat_FromDouble", 1, 0, __loadf(tmp))


def nb_int(a: int) -> int:
    if __load64(a + TYPE) == WIDE:
        return _wide(a, __cstr("_wide_int"))
    if not _one_number(a):
        return 0
    t = __load64(a + TYPE)
    c = _cls(t)
    if c >= 3:
        f = nb_float(a)
        out = __c("PyNumber_Long", f)
        __c("Py_DecRef", f)
        return out
    if c == 0:
        return __c("PyLong_FromLongLong", __load8(__load64(a + DATA)))
    return _as_python(t, __load64(a + DATA))


def nb_index(a: int) -> int:
    c = _cls(__load64(a + TYPE))
    if c == 5:
        return _wide(a, __cstr("_wide_index"))
    if (c != 1 and c != 2) or __load64(a + ND) != 0:
        __c("PyErr_SetString", __load64(__extern("PyExc_TypeError")), __cstr("only integer scalar arrays can be converted to a scalar index"))
        return 0
    return _as_python(__load64(a + TYPE), __load64(a + DATA))


def nb_bool(a: int) -> int:
    size = __load64(a + SIZE)
    if size != 1:
        if size == 0:
            __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("The truth value of an empty array is ambiguous. Use `array.size > 0` to check that an array is not empty."))
        else:
            __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()"))
        return -1
    if __load64(a + TYPE) == WIDE:
        out = _wide(a, __cstr("_wide_bool"))
        if out == 0:
            return -1
        yes = __c("PyObject_IsTrue", out)
        __c("Py_DecRef", out)
        return yes & 1
    tmp = ST + S_NUM
    __c("pk_cast", tmp, __load64(a + DATA), 1, 0, 0, __load64(a + TYPE) * 16 + B1)
    return __load8(tmp)


def scalar_hash(a: int) -> int:
    """A scalar hashes as the Python number it equals."""
    n = _as_python(__load64(a + TYPE), __load64(a + DATA))
    if n == 0:
        return -1
    h = __c("PyObject_Hash", n)
    __c("Py_DecRef", n)
    return h


def _tuple1(a: int) -> int:
    t = __c("PyTuple_New", 1)
    __c("Py_IncRef", a)
    __c("PyTuple_SetItem", t, 0, a)
    return t


def _tuple2(a: int, b: int) -> int:
    t = __c("PyTuple_New", 2)
    __c("Py_IncRef", a)
    __c("PyTuple_SetItem", t, 0, a)
    __c("Py_IncRef", b)
    __c("PyTuple_SetItem", t, 1, b)
    return t


def scalar_new(tp: int, args: int, kwargs: int) -> int:
    """numpy.float32(3): of a plain number here, of anything else in Python."""
    if kwargs == 0 and __c("PyTuple_Size", args) == 1:
        x = __c("PyTuple_GetItem", args, 0)
        k = _kind(x)
        if k == 2 or k == 3:
            for t in range(I1, C8):
                if __load64(ST + S_SCALARS + t * 8) == tp:
                    if _cls(t) == 3 or k == 2:
                        if _python_number(x, k, t, ST + S_NUM2) == 0:
                            return _scalar_at(t, ST + S_NUM2)
                        __c("PyErr_Clear")
                    break
    first = _tuple1(tp)
    whole = __c("PySequence_Concat", first, args)
    __c("Py_DecRef", first)
    if whole == 0:
        return 0
    out = __c("PyObject_Call", __load64(ST + S_SLOW_NEW), whole, kwargs)
    __c("Py_DecRef", whole)
    return out


# ---- what Python does ---------------------------------------------------------------------------

def _slow(op: int, a: int, b: int, into: bool) -> int:
    """Python's way: slow(op, a, b, into)."""
    __store64(ST + S_SLOWED, 1)
    args = __load64(ST + S_ARGS)
    code = __c("PyLong_FromLongLong", op)
    __store64(args, code)
    __store64(args + 8, a)
    __store64(args + 16, b)
    __store64(args + 24, __extern("_Py_TrueStruct") if into else __extern("_Py_FalseStruct"))
    out = __c("PyObject_Vectorcall", __load64(ST + S_SLOW), args, 4, 0)
    __c("Py_DecRef", code)
    return out


def _error(code: int, a: int, b: int, op: int) -> int:
    """Python raises what NumPy raises. 1: the shapes do not go together. 2: there is no loop for
    these kinds of number. 3: the result cannot be written into the array as its kind. 4: a
    Python whole number that the kind cannot hold. 5: something that is not a number or an array."""
    args = __c("malloc", 32)
    c = __c("PyLong_FromLongLong", code)
    o = __c("PyLong_FromLongLong", op)
    none = __extern("_Py_NoneStruct")
    __store64(args, c)
    __store64(args + 8, a if a != 0 else none)
    __store64(args + 16, b if b != 0 else none)
    __store64(args + 24, o)
    out = __c("PyObject_Vectorcall", __load64(ST + S_ERROR), args, 4, 0)
    __c("free", args)
    __c("Py_DecRef", c)
    __c("Py_DecRef", o)
    if out != 0:                    # it must raise
        __c("Py_DecRef", out)
        __c("PyErr_SetString", __load64(__extern("PyExc_TypeError")), __cstr("party.numpy cannot do this operation"))
    return 0


def _fail(strict: bool, code: int, a: int, b: int, op: int) -> int:
    """What a loop that cannot be run gives back: -1 for "Python must look at this", or, when
    Python is the one asking, the error."""
    if strict:
        return _error(code, a, b, op)
    return -1


def _same_shape(a: int, b: int) -> bool:
    nd = __load64(a + ND)
    if __load64(b + ND) != nd:
        return False
    for d in range(nd):
        if __load64(a + SHAPE + d * 8) != __load64(b + SHAPE + d * 8):
            return False
    return True


def _kind(o: int) -> int:
    """What an operand is: 1 an array or scalar of this file's, 2 a Python whole number, 3 a
    float, 4 a complex number, 5 True or False, 0 anything else."""
    t = __load64(o + 8)
    if __load64(t + 48) == __load64(ST + S_DEALLOC):
        return 1 if __load64(o + TYPE) != WIDE else 0
    if t == __extern("PyFloat_Type"):
        return 3
    if t == __extern("PyLong_Type"):
        return 2
    if t == __extern("PyBool_Type"):
        return 5
    if t == __extern("PyComplex_Type"):
        return 4
    return 0


def _weak(kind: int, to: int) -> int:
    """The kind a Python number is taken as beside numbers of kind `to`: it takes theirs, unless
    theirs cannot say it (a float beside whole numbers is a float64)."""
    c = _cls(to)
    if kind == 5:
        return to
    if kind == 2:
        return I8 if c == 0 else to
    if kind == 3:
        return F8 if c <= 2 else to
    if c <= 2 or to == F8:
        return C16
    if to == F2 or to == F4:
        return C8
    return to


def _in_range(v: int, t: int, unsigned: bool) -> bool:
    """A Python whole number v (read as from 0 when `unsigned`) fits kind t."""
    if _cls(t) >= 3:
        return True
    if unsigned:
        return t == U8
    if t == I8:
        return True
    if t == U8:
        return v >= 0
    if t == I1:
        return v >= -128 and v <= 127
    if t == U1:
        return v >= 0 and v <= 255
    if t == I2:
        return v >= -32768 and v <= 32767
    if t == U2:
        return v >= 0 and v <= 65535
    if t == I4:
        return v >= -2147483648 and v <= 2147483647
    if t == U4:
        return v >= 0 and v <= 4294967295
    return v == 0 or v == 1


def _python_number(o: int, kind: int, lt: int, at: int) -> int:
    """Writes the Python number o at `at` as kind lt. 0, or -1 with the error raised."""
    tmp = ST + S_NUM
    if kind == 3:
        __store64(tmp, __load64(o + 16))
        __c("pk_cast", at, tmp, 1, 0, 0, F8 * 16 + lt)
        return 0
    if kind == 5:
        __store64(tmp, 1 if o == __extern("_Py_TrueStruct") else 0)
        __c("pk_cast", at, tmp, 1, 0, 0, I8 * 16 + lt)
        return 0
    if lt == B1 and kind != 4:          # any whole number is true but 0
        __store8(at, 1 if __c("PyObject_IsTrue", o) == 1 else 0)
        return 0
    if kind == 4:
        __store64(tmp, __load64(o + 16))
        __store64(tmp + 8, __load64(o + 24))
        __c("pk_cast", at, tmp, 1, 0, 0, C16 * 16 + lt)
        return 0
    __store32(tmp + 8, 0)
    v = __c("PyLong_AsLongLongAndOverflow", o, tmp + 8)
    over = __load32(tmp + 8)
    src = I8
    if over != 0:
        if over > 2147483647 or _cls(lt) < 2:      # below what 64 bits hold, or the kind is not from 0
            if _cls(lt) < 3:
                _error(4, o, 0, lt)
                return -1
            f = __call("PyLong_AsDouble", 0, 1, o)
            if f == -1.0 and __c("PyErr_Occurred") != 0:
                return -1
            __storef(tmp, f)
            __c("pk_cast", at, tmp, 1, 0, 0, F8 * 16 + lt)
            return 0
        v = __c("PyLong_AsUnsignedLongLong", o)
        if __c("PyErr_Occurred") != 0:
            if _cls(lt) < 3:
                __c("PyErr_Clear")
                _error(4, o, 0, lt)
                return -1
            __c("PyErr_Clear")
            f = __call("PyLong_AsDouble", 0, 1, o)
            if f == -1.0 and __c("PyErr_Occurred") != 0:
                return -1
            __storef(tmp, f)
            __c("pk_cast", at, tmp, 1, 0, 0, F8 * 16 + lt)
            return 0
        src = U8
    if not _in_range(v, lt, src == U8):
        _error(4, o, 0, lt)
        return -1
    __store64(tmp, v)
    __c("pk_cast", at, tmp, 1, 0, 0, src * 16 + lt)
    return 0


def _beyond(o: int, t: int) -> int:
    """Where the Python whole number o stands beside numbers of the whole-number kind t: 1 above
    every one of them, -1 below every one, 0 among them."""
    tmp = ST + S_NUM
    __store32(tmp + 8, 0)
    v = __c("PyLong_AsLongLongAndOverflow", o, tmp + 8)
    over = __load32(tmp + 8)
    if over != 0:
        if over > 2147483647:
            return -1
        if t != U8:
            return 1
        __c("PyLong_AsUnsignedLongLong", o)
        if __c("PyErr_Occurred") != 0:
            __c("PyErr_Clear")
            return 1
        return 0
    if _in_range(v, t, False):
        return 0
    return 1 if v > 0 else -1


def _operand(o: int, kind: int, t: int, lt: int, slot: int) -> int:
    """Makes operand `slot` of a loop over numbers of kind lt: a Python number is written out as
    one; an array of another kind is copied as that kind. 0, or -1 with the error raised."""
    st = ST
    rec = st + S_OPS + slot * 40
    __store64(rec + 32, 0)
    if kind != 1:
        at = st + S_NUM2 + slot * 16
        if _python_number(o, kind, lt, at) < 0:
            return -1
        __store64(rec, at)
        __store64(rec + 8, 0)
        __store64(rec + 16, 0)
        __store64(rec + 24, 0)
        return 0
    nd = __load64(o + ND)
    __store64(rec + 8, nd)
    __store64(rec + 16, o + SHAPE)
    if t == lt:
        __store64(rec, __load64(o + DATA))
        __store64(rec + 24, o + STEP)
        return 0
    item = _item(lt)
    if nd == 0:
        at = st + S_NUM2 + slot * 16
        __c("pk_cast", at, __load64(o + DATA), 1, 0, 0, t * 16 + lt)
        __store64(rec, at)
        __store64(rec + 24, 0)
        return 0
    temp = __c("malloc", __load64(o + SIZE) * item + 64)
    nat = st + S_XN + slot * 64
    _natural(nat, nd, o + SHAPE, item)
    _nd(0, _cast_fn(t, lt), nd, o + SHAPE, temp, nat, __load64(o + DATA), o + STEP, 0, 0)
    __store64(rec, temp)
    __store64(rec + 24, nat)
    __store64(rec + 32, temp)
    return 0


def _operand_as_it_is(o: int, kind: int, t: int, lt: int, slot: int) -> int:
    """As _operand, but an array of another kind is left as it is: what comes back is the cast it
    needs on the way to the loop. 0 when it needs none; -1 with the error raised."""
    if kind != 1 or t == lt or __load64(o + ND) == 0:
        return _operand(o, kind, t, lt, slot)
    rec = ST + S_OPS + slot * 40
    __store64(rec, __load64(o + DATA))
    __store64(rec + 8, __load64(o + ND))
    __store64(rec + 16, o + SHAPE)
    __store64(rec + 24, o + STEP)
    __store64(rec + 32, 0)
    return _cast_fn(t, lt)


def _mixed(ca: int, cb: int, fn: int, lt: int, ritem: int):
    """Sets up the loop that casts its operands some hundred at a time, and then calls fn."""
    at = __extern("pk_q_mix")
    __store64(at, ca)
    __store64(at + 8, cb)
    __store64(at + 16, fn)
    __store64(at + 24, _item(lt))
    __store64(at + 32, ritem)


def _work_of_two(op: int, t: int) -> int:
    """About what one number of a two-operand loop costs (see S_WORK)."""
    if t == F2:
        return 100
    if t >= C8:
        return 40 if op <= SUB else 60 if op == MUL else 3000 if op == POW else 200
    if op == FLOORDIV or op == MOD or op == FMOD:
        return 100 if t >= F2 else _item(t) * 6
    if op == POW:
        return 350 if t >= F2 else 100
    if (op >= LXOR and op <= HYPOT) or op == NEXTAFTER:
        return 500
    if op == DIV:
        return _item(t) * 2
    return _item(t)


def _work_of_one(op: int, t: int) -> int:
    if t == F2:
        return 200
    if t >= C8:
        return 40 if op == NEG or op == SQUARE or (op >= NOT and op <= ISFINITE) or op == POSITIVE or op == CONJ else 60 if op == ABS else 500 if op == SQRT else 1500
    if op == SQRT:
        return _item(t) * 4
    if (op >= EXP and op <= TANH) or op == EXPM1 or op == EXPM1 + 1 or op == CBRT or (op >= EXP2 and op <= ATANH):
        return 150
    return 40 if op == SIGN or op == SIGNBIT else _item(t)


def _spread(to: int, nd: int, xnd: int, xshape: int, xsteps: int):
    """An operand's steps along the nd dimensions of a result: 0 where it has one number for all."""
    off = nd - xnd
    for d in range(nd):
        s = 0
        if d >= off and __load64(xshape + (d - off) * 8) != 1:
            s = __load64(xsteps + (d - off) * 8)
        __store64(to + d * 8, s)


def _free_operands():
    st = ST
    t = __load64(st + S_OPS + 32)
    if t != 0:
        __c("free", t)
        __store64(st + S_OPS + 32, 0)
    t = __load64(st + S_OPS + 72)
    if t != 0:
        __c("free", t)
        __store64(st + S_OPS + 72, 0)


def _temp(o: int) -> bool:
    """True when the array is a value in the middle of an expression that nothing else can
    see, and its memory is its own: the result can be written over it."""
    b = __load64(o + BLOCK)
    if b == 0 or __load64(b) != 1:
        return False
    fn = __load64(ST + S_UNIQUE)
    if fn == 0:
        return False
    return (__call1(fn, o) & 255) != 0


def _reusable(o: int, nd: int, shape: int) -> bool:
    """The result, of this shape, can be written over the operand o."""
    if __load64(o + 8) != __load64(ST + S_TYPE) or __load64(o + FLAGS) != 1 or __load64(o + ND) != nd:
        return False
    for d in range(nd):
        if __load64(o + SHAPE + d * 8) != __load64(shape + d * 8):
            return False
    return _temp(o)


def _loop2(op: int, p: int, ta: int, tb: int) -> int:
    """The kind of number the loop of `op` works in, for operands of kinds ta and tb that
    promote to p."""
    c = _cls(p)
    if op == DIV:
        return F8 if c <= 2 else p
    if op == FLOORDIV or op == MOD or op == POW or op == FMOD or op == SHL or op == SHR:
        return I1 if c == 0 else p
    if op == ATAN2 or op == HYPOT or op == COPYSIGN or op == NEXTAFTER:
        return _promote(_float_of(ta), _float_of(tb))
    return p


def _flags(op: int) -> int:
    """After a loop: what it noted, as NumPy says it. 0, or -1 with an error raised."""
    at = __extern("pk_flags")
    f = __load64(at)
    if f == 0:
        return 0
    __store64(at, 0)
    if f & 8:
        __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("Integers to negative integer powers are not allowed."))
        return -1
    # a division by zero, or a quotient that does not fit, told with the rest
    __store64(__extern("pk_fp_shared"), __load64(__extern("pk_fp_shared")) | (2 if f & 1 else 0) | (f & 4))
    return _noted(op)


def _tells(op: int) -> bool:
    """Whether numpy says what the processor noted in the loop of this two-operand op: comparisons and the like never do."""
    return op <= POW or op == ATAN2 or op == HYPOT or op == FMOD or op == NEXTAFTER


def _alone(op: int, a: int, b: int) -> int:
    """The number under which an operation is told of: 400 more when no operand is an array."""
    t = __load64(ST + S_TYPE)
    return op if __load64(a + 8) == t or __load64(b + 8) == t else op + 400


def _any2(op: int, a: int, b: int, into: bool, strict: bool) -> int:
    """a op b for any two operands: arrays and scalars of any kind and shapes that go together,
    and Python numbers. The result is a new array, or a scalar when neither operand has a
    shape, or a itself when `into`. -1 (or the error, when `strict`) for what has no loop here."""
    st = ST
    ka = _kind(a)
    kb = _kind(b)
    if ka == 0 or kb == 0 or (ka != 1 and kb != 1):
        return _fail(strict, 5, a, b, op)
    ta = 0
    tb = 0
    if ka == 1:
        ta = __load64(a + TYPE)
    if kb == 1:
        tb = __load64(b + TYPE)
    if ka != 1:
        ta = _weak(ka, tb)
    if kb != 1:
        tb = _weak(kb, ta)
    if op >= 32:                    # an ordering of two scalars: complex ones have a loop of their own
        if _promote(ta, tb) < C8:
            op -= 20
    lt = _loop2(op, _promote(ta, tb), ta, tb)
    if lt == F8 and ka == 1 and kb == 1 and ((ta == U8 and _cls(tb) == 1) or (tb == U8 and _cls(ta) == 1)) and ((op >= EQ and op <= GE) or op >= 32):
        return _fail(strict, 2, a, b, op)       # floats do not hold these whole numbers apart: Python compares them
    fn = __load64(__extern("pk_twos") + (op * 16 + lt) * 8)
    if fn == 0:
        return _fail(strict, 2, a, b, op)
    if op >= EQ and op <= GE and _cls(lt) <= 2 and (ka == 2 or kb == 2):
        # a Python whole number that numbers of this kind cannot reach: the comparison is already settled
        side = _beyond(a if ka == 2 else b, lt)
        if side != 0:
            first_less = (ka != 2 and side == 1) or (ka == 2 and side == -1)
            truth = op == NE or (first_less and (op == LT or op == LE)) or (not first_less and (op == GT or op == GE))
            arr = b if ka == 2 else a
            if __load64(arr + ND) == 0:
                return _truth(truth)
            out = _like(arr, B1)
            __c("memset", __load64(out + DATA), 1 if truth else 0, __load64(out + SIZE))
            return out
    if into and (__load64(a + FLAGS) & 2) != 0:
        return _closed(__cstr("output array is read-only"))
    if not into and ta == lt and tb == lt and ka == 1 and kb == 1 and __load64(a + ND) != 0:
        out = _alike(op, fn, lt, a, b)
        if out != 0:
            return out
    ca = _operand_as_it_is(a, ka, ta, lt, 0)
    if ca < 0:
        return 0
    cb = _operand_as_it_is(b, kb, tb, lt, 1)
    if cb < 0:
        return 0
    rx = st + S_OPS
    ry = rx + 40
    xnd = __load64(rx + 8)
    ynd = __load64(ry + 8)
    nd = xnd if xnd > ynd else ynd
    shape = st + S_OUT
    size = 1
    for d in range(nd):
        da = 1
        db = 1
        if d >= nd - xnd:
            da = __load64(__load64(rx + 16) + (d - nd + xnd) * 8)
        if d >= nd - ynd:
            db = __load64(__load64(ry + 16) + (d - nd + ynd) * 8)
        if da != db and da != 1 and db != 1:
            return _fail(strict, 1, a, b, op)
        n = db if da == 1 else da
        __store64(shape + d * 8, n)
        size *= n
    rt = lt
    if (op >= EQ and op <= LXOR) or op >= 32:
        rt = B1
    ritem = _item(rt)
    held = 0            # the result, when it is written somewhere else first
    out = 0
    z = 0
    _spread(st + S_XS, nd, xnd, __load64(rx + 16), __load64(rx + 24))
    _spread(st + S_YS, nd, ynd, __load64(ry + 16), __load64(ry + 24))
    # operands that lie in memory another way round give an answer that lies as they do
    turned = nd > 1 and not into and _memory_order(nd, shape, st + S_XS, st + S_YS)
    if turned:
        _permute(nd, shape)
        _permute(nd, st + S_XS)
        _permute(nd, st + S_YS)
    if into:
        tt = __load64(a + TYPE)
        if nd != __load64(a + ND) or not _shape_is(a, shape):
            return _fail(strict, 1, a, b, op)
        if _order(rt) > _order(tt):
            return _fail(strict, 3, a, b, op)
        direct = rt == tt and __load64(a + FLAGS) == 1
        if direct and kb == 1 and same_block(a, b) == 1:
            # two windows on one memory: each number read may be one just written, unless they are the same window
            direct = tb == lt and __load64(a + DATA) == __load64(b + DATA) and __load64(b + FLAGS) == 1 and _same_shape(a, b)
        if direct:
            z = __load64(a + DATA)
        else:
            held = __c("malloc", size * ritem + 64)
            z = held
        out = a
        __c("Py_IncRef", a)
    elif nd == 0:
        out = _scalar(rt)
        z = out + VALUE
    else:
        if lt == rt and not turned:
            if ka == 1 and ta == lt and _reusable(a, nd, shape):
                out = a
            elif kb == 1 and tb == lt and _reusable(b, nd, shape):
                out = b
        if out != 0:
            __c("Py_IncRef", out)
        else:
            out = _new(nd, shape, rt)
        z = __load64(out + DATA)
    _natural(st + S_ZS, nd, shape, ritem)
    if turned:
        _put_back(out, nd)              # (uses the scratch of _nd, which comes after)
    cost = _work_of_two(op, lt)
    if (ca | cb) != 0:
        _mixed(ca, cb, fn, lt, ritem)
        fn = __extern("pk_q_mixed")
        cost += 16
    __store64(st + S_WORK, cost)
    _nd(2, fn, nd, shape, z, st + S_ZS, __load64(rx), st + S_XS, __load64(ry), st + S_YS)
    if held != 0:
        # into a as its own kind of number, wherever its numbers lie
        _natural(st + S_ZS, nd, a + SHAPE, ritem)
        _nd(0, _cast_fn(rt, __load64(a + TYPE)), nd, a + SHAPE, __load64(a + DATA), a + STEP, held, st + S_ZS, 0, 0)
        __c("free", held)
    if __load64(__extern("pk_flags")) != 0:
        if _flags(_alone(op, a, b)) < 0:
            __c("Py_DecRef", out)
            return 0
    return _settled(out) if nd == 0 and rt == B1 else out


def _by_columns(a: int) -> bool:
    """A table whose numbers lie one after the other down its columns."""
    return __load64(a + ND) == 2 and __load64(a + STEP) == __load64(a + ITEM) and __load64(a + STEP + 8) == __load64(a + ITEM) * __load64(a + SHAPE)


def _alike(op: int, fn: int, lt: int, a: int, b: int) -> int:
    """The commonest of _any2: two arrays of the loop's kind and one shape, both with their numbers in
    order, or both column after column: one row of numbers. 0 for anything else, and after an error
    of the loop's own, which _any2 then meets again."""
    flat = __load64(a + FLAGS) & __load64(b + FLAGS) & 1
    if not _same_shape(a, b) or (flat == 0 and not (_by_columns(a) and _by_columns(b))):
        return 0
    rt = lt
    if (op >= EQ and op <= LXOR) or op >= 32:
        rt = B1
    nd = __load64(a + ND)
    out = 0
    if flat != 0 and rt == lt:
        if _reusable(a, nd, a + SHAPE):
            out = a
        elif _reusable(b, nd, a + SHAPE):
            out = b
    if out != 0:
        __c("Py_IncRef", out)
    else:
        out = _like(a, rt)
        if flat == 0:
            item = _item(rt)
            __store64(out + STEP, item)
            __store64(out + STEP + 8, item * __load64(a + SHAPE))
            _finish(out, 2)
    n = __load64(a + SIZE)
    item = _item(lt)
    cost = _work_of_two(op, lt)
    if n * cost < WORTH:
        __c("pk_go", fn, __load64(out + DATA), __load64(a + DATA), __load64(b + DATA), n, item, item)
    else:
        steps = ST + S_ZS
        __store64(steps, _item(rt))
        __store64(steps + 8, item)
        __store64(steps + 16, n)
        __store64(ST + S_WORK, cost)
        _nd(2, fn, 1, steps + 16, __load64(out + DATA), steps, __load64(a + DATA), steps + 8, __load64(b + DATA), steps + 8)
    if __load64(__extern("pk_flags")) != 0:
        if _flags(op) < 0:
            __c("Py_DecRef", out)
            return 0
    return out


def _closed(text: int) -> int:
    """The error for writing to an array that is not to be written to."""
    __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), text)
    return 0


def _memory_order(nd: int, shape: int, xs: int, ys: int) -> bool:
    """Puts the dimensions (S_PERM) in the order NumPy goes through them: those whose numbers are
    farthest apart in memory first, by the steps of one operand or two; where they disagree, as they
    stand. False when that is as they stand anyway."""
    perm = ST + S_PERM
    if nd == 2:
        x0 = __load64(xs)
        x1 = __load64(xs + 8)
        y0 = __load64(ys)
        y1 = __load64(ys + 8)
        x0 = -x0 if x0 < 0 else x0
        x1 = -x1 if x1 < 0 else x1
        y0 = -y0 if y0 < 0 else y0
        y1 = -y1 if y1 < 0 else y1
        if __load64(shape) == 1 or __load64(shape + 8) == 1:
            return False
        know_x = x0 != 0 and x1 != 0
        know_y = y0 != 0 and y1 != 0
        if (know_x and x1 <= x0) or (know_y and y1 <= y0) or not (know_x or know_y):
            return False
        __store64(perm, 1)
        __store64(perm + 8, 0)
        return True
    moved = False
    for i in range(nd - 1, -1, -1):
        __store64(perm + i * 8, i)
        n = __load64(shape + i * 8)
        sx = __load64(xs + i * 8) if n != 1 else 0
        sy = __load64(ys + i * 8) if n != 1 else 0
        sx = -sx if sx < 0 else sx
        sy = -sy if sy < 0 else sy
        to = i
        for k in range(i + 1, nd):      # dimension i goes inside dimension perm[k] when its numbers are closer together
            d = __load64(perm + k * 8)
            one_ = __load64(shape + d * 8) == 1
            dx = 0 if one_ else __load64(xs + d * 8)
            dy = 0 if one_ else __load64(ys + d * 8)
            dx = -dx if dx < 0 else dx
            dy = -dy if dy < 0 else dy
            known = False
            swap = False
            if sx != 0 and dx != 0:
                swap = dx > sx
                known = True
            if sy != 0 and dy != 0:
                if dy <= sy:
                    swap = False
                elif not known:
                    swap = True
                known = True
            if known:
                if not swap:
                    break
                to = k
        if to != i:
            for k in range(i, to):
                __store64(perm + k * 8, __load64(perm + k * 8 + 8))
            __store64(perm + to * 8, i)
            moved = True
    return moved


def _permute(nd: int, at: int):
    """The nd numbers at `at` (one for each dimension) in the order of S_PERM."""
    if nd == 2:                         # (only called when they change places)
        was = __load64(at)
        __store64(at, __load64(at + 8))
        __store64(at + 8, was)
        return
    tmp = ST + S_ND
    for d in range(nd):
        __store64(tmp + d * 8, __load64(at + d * 8))
    for d in range(nd):
        __store64(at + d * 8, __load64(tmp + __load64(ST + S_PERM + d * 8) * 8))


def _put_back(o: int, nd: int):
    """Gives an array made with its dimensions in the order of S_PERM the order they had before."""
    if nd == 2:
        _permute(2, o + SHAPE)
        _permute(2, o + STEP)
        _finish(o, 2)
        return
    tmp = ST + S_ND
    for d in range(nd):
        at = __load64(ST + S_PERM + d * 8) * 8
        __store64(tmp + at, __load64(o + SHAPE + d * 8))
        __store64(tmp + 64 + at, __load64(o + STEP + d * 8))
    for d in range(nd):
        __store64(o + SHAPE + d * 8, __load64(tmp + d * 8))
        __store64(o + STEP + d * 8, __load64(tmp + 64 + d * 8))
    _finish(o, nd)


def _shape_is(a: int, shape: int) -> bool:
    for d in range(__load64(a + ND)):
        if __load64(a + SHAPE + d * 8) != __load64(shape + d * 8):
            return False
    return True


def two(op: int, a: int, b: int, into: int) -> int:
    """For Python: a op b, or the error NumPy raises for it."""
    if not _tells(op):
        return _any2(op, a, b, into != 0, True)
    __c("pk_fp_open")
    return _checked(_any2(op, a, b, into != 0, True), op)


# ---- arithmetic: the fastest ways first ----------------------------------------------------------

def _number(o: int) -> int:
    """Reads a Python float or whole number (not True or False), or a real scalar, into the
    state's scratch as a float64. 1 for a float, 2 for a whole number, 0 for anything else, -1
    when reading it failed."""
    to = __load64(o + 8)
    if to == __extern("PyFloat_Type"):
        __store64(ST + S_NUM, __load64(o + 16))
        return 1
    if to == __extern("PyLong_Type"):
        c = __call("PyLong_AsDouble", 0, 1, o)
        if c == -1.0 and __c("PyErr_Occurred") != 0:
            return -1
        __storef(ST + S_NUM, c)
        return 2
    if __load64(to + 48) == __load64(ST + S_DEALLOC) and __load64(o + ND) == 0 and __load64(o + TYPE) < C8:
        # a scalar of this file's (what a.mean() gives, say): beside float64 numbers it is a float64
        __c("pk_cast", ST + S_NUM, __load64(o + DATA), 1, 0, 0, __load64(o + TYPE) * 16 + F8)
        return 1
    return 0


def _pool():
    """Starts the helper threads, once: one for each fast core but the one this runs on, seven at
    most. (And once more in a child process, which starts without them.)"""
    pool = __extern("pk_pool")
    __store64(pool + 104, 1)
    if __load64(ST + S_FORKS) == 0:
        __store64(ST + S_FORKS, 1)
        __c("pthread_atfork", 0, 0, __extern("pk_forked"))
    tmp = ST + S_TMP
    __store64(tmp, 0)
    __store64(tmp + 8, 8)
    if (__c("sysctlbyname", __cstr("hw.perflevel0.logicalcpu"), tmp, tmp + 8, 0, 0) & 4294967295) != 0:
        return
    helpers = __load64(tmp) - 1
    if helpers > 7:
        helpers = 7
    started = 0
    for i in range(helpers):
        line = pool + 128 + i * 64
        __store64(line, 0)
        __store64(line + 8, __c("dispatch_semaphore_create", 0))
        if (__c("pthread_create", tmp, 0, __extern("pk_worker"), line) & 4294967295) != 0:
            break
        started += 1
    __store64(pool + 88, started)


def _go3(fn: int, z: int, x: int, y: int, n: int):
    """The loop fn(z, x, y, n), on several cores when n is big."""
    if n >= PAR and __load64(__extern("pk_pool") + 104) == 0:
        _pool()
    __c("pk_par", fn, 3, z, x, y, n)


def _go2(fn: int, c: float, z: int, x: int, more: int, n: int):
    """The loop fn(z, x, n, more; c), on several cores when n is big."""
    if n >= PAR and __load64(__extern("pk_pool") + 104) == 0:
        _pool()
    __call("pk_par", 1, 0, c, fn, 2, z, x, more, n)


def _go3b(fn: int, z: int, x: int, y: int, n: int):
    """As _go3, for a loop that writes a byte for each number."""
    if n >= PAR and __load64(__extern("pk_pool") + 104) == 0:
        _pool()
    __c("pk_par", fn, 7, z, x, y, n)


def _go2b(fn: int, c: float, z: int, x: int, more: int, n: int):
    if n >= PAR and __load64(__extern("pk_pool") + 104) == 0:
        _pool()
    __call("pk_par", 1, 0, c, fn, 6, z, x, more, n)


def _plain(a: int) -> bool:
    """An array (not a scalar) of float64 with a shape and its numbers in order."""
    return __load64(a + 8) == __load64(ST + S_TYPE) and __load64(a + TYPE) == F8 and __load64(a + FLAGS) == 1 and __load64(a + ND) != 0


def _two(op: int, a: int, b: int, into: bool) -> int:
    """a op b. First the commonest: + - * / of two float64 arrays of one shape with their
    numbers in order, or of one and a Python number. Then any operands at all; then Python."""
    if op <= DIV:
        t = __load64(ST + S_TYPE)
        ta = __load64(a + 8)
        tb = __load64(b + 8)
        if ta == t and tb == t:
            if _plain(a) and _plain(b) and _same_shape(a, b):
                out = 0
                if into:
                    # two windows on one memory that do not start together: each number read may be one just written
                    if __load64(a + BLOCK) != __load64(b + BLOCK) or __load64(a + DATA) == __load64(b + DATA):
                        out = a
                        __c("Py_IncRef", a)
                elif _temp(a):
                    out = a
                    __c("Py_IncRef", a)
                elif _temp(b):
                    out = b
                    __c("Py_IncRef", b)
                else:
                    out = _like(a, F8)
                if out != 0:
                    n = __load64(a + SIZE)
                    x = __load64(a + DATA)
                    y = __load64(b + DATA)
                    z = __load64(out + DATA)
                    if op == ADD:
                        _go3(__extern("pk_add"), z, x, y, n)
                    elif op == SUB:
                        _go3(__extern("pk_sub"), z, x, y, n)
                    elif op == MUL:
                        _go3(__extern("pk_mul"), z, x, y, n)
                    else:
                        _go3(__extern("pk_div"), z, x, y, n)
                    return out
        elif (ta == t and _plain(a)) or (tb == t and _plain(b)):
            arr = a if ta == t else b
            other = b if ta == t else a
            swapped = ta != t
            got = _number(other)
            if got < 0:
                return 0
            if got != 0 and not (into and swapped):
                c = __loadf(ST + S_NUM)
                if into or _temp(arr):
                    out = arr
                    __c("Py_IncRef", arr)
                else:
                    out = _like(arr, F8)
                n = __load64(arr + SIZE)
                x = __load64(arr + DATA)
                z = __load64(out + DATA)
                if op == ADD:
                    _go2(__extern("pk_adds"), c, z, x, 0, n)
                elif op == MUL:
                    _go2(__extern("pk_muls"), c, z, x, 0, n)
                elif op == SUB:
                    if swapped:
                        _go2(__extern("pk_rsubs"), c, z, x, 0, n)
                    else:
                        _go2(__extern("pk_adds"), -c, z, x, 0, n)
                elif swapped:
                    _go2(__extern("pk_rdivs"), c, z, x, 0, n)
                else:
                    _go2(__extern("pk_divs"), c, z, x, 0, n)
                return out
    out = _any2(op, a, b, into, False)
    if out == -1:
        return _slow(op, a, b, into)
    return out


def _checked(out: int, op: int) -> int:
    """A result, unless what the processor noted on the way to it is an error to the user."""
    if out > 0 and _noted(op) < 0:
        __c("Py_DecRef", out)
        return 0
    return out


def _in_64_bits(o: int, t: int) -> int:
    """A scalar's, or a Python whole number's, value in 64 bits, for arithmetic of kind t."""
    if _kind(o) != 1:
        return __c("PyLong_AsUnsignedLongLongMask", o)
    tmp = ST + S_NUM
    __c("pk_cast", tmp, __load64(o + DATA), 1, 0, 0, __load64(o + TYPE) * 16 + (U8 if _cls(t) == 2 else I8))
    return __load64(tmp)


def _spills(op: int, a: int, b: int, t: int) -> bool:
    """Whether the sum, difference or product of two whole-number scalars does not fit into their kind t."""
    if t < I1 or t > U8 or __load64(a + 8) == __load64(ST + S_TYPE) or __load64(b + 8) == __load64(ST + S_TYPE):
        return False
    return __c("pk_spills", op, t, _in_64_bits(a, t), _in_64_bits(b, t)) != 0


def _spilled(op: int, a: int, out: int) -> int:
    """The result of -a or abs(a), with a word when it did not fit into a's kind of whole number."""
    if out <= 0 or __load64(a + 8) == __load64(ST + S_TYPE):
        return out
    t = __load64(a + TYPE)
    if t < I1 or t > U8:
        return out
    v = _in_64_bits(a, t)
    if (op == ABS and (_cls(t) == 2 or v >= 0)) or __c("pk_spills", SUB, t, 0, v) == 0:
        return out
    __c("pk_fp_open")
    __store64(__extern("pk_fp_shared"), 4)
    return _checked(out, 500 + op)


def _told(op: int, a: int, b: int, into: bool) -> int:
    """a op b, with a word about what the processor noted: the arithmetic of NumPy's arrays."""
    __store64(ST + S_SLOWED, 0)
    __c("pk_fp_open")
    out = _two(op, a, b, into)
    if __load64(ST + S_SLOWED) != 0:        # Python has seen to it
        return out
    f = __c("pk_fp_take")
    if op <= MUL and out != 0 and __load64(out + 8) != __load64(ST + S_TYPE) and _spills(op, a, b, __load64(out + TYPE)):
        f = f | 4
    f = f & __load64(ST + S_FPMASK)
    if f == 0 or out == 0:
        return out
    __store64(__extern("pk_fp_shared"), f)
    return _checked(out, _alone(op, a, b))


def nb_add(a: int, b: int) -> int:
    return _told(ADD, a, b, False)


def nb_sub(a: int, b: int) -> int:
    return _told(SUB, a, b, False)


def nb_mul(a: int, b: int) -> int:
    return _told(MUL, a, b, False)


def nb_div(a: int, b: int) -> int:
    return _told(DIV, a, b, False)


def nb_floordiv(a: int, b: int) -> int:
    return _told(FLOORDIV, a, b, False)


def nb_mod(a: int, b: int) -> int:
    return _told(MOD, a, b, False)


def _halves(o: int) -> int:
    """A Python float that is 2, 0.5 or -1, in halves; 0 for any other."""
    bits = __load64(o + 16)
    if bits == 4611686018427387904:
        return 4
    if bits == 4602678819172646912:
        return 1
    return -2 if bits == -4616189618054758400 else 0


def nb_pow(a: int, b: int, c: int) -> int:
    __store64(ST + S_SLOWED, 0)
    __c("pk_fp_open")
    out = _power(a, b)
    if __load64(ST + S_SLOWED) != 0 or out <= 0:
        return out
    return _checked(out, _alone(POW, a, b))


def _power(a: int, b: int) -> int:
    k = _kind(b)
    if _array(a) and k != 0:
        t = __load64(a + TYPE)
        if t < F2:                      # whole numbers are raised as they are
            p = __c("PyLong_AsSsize_t", b) if k == 2 else 0
            if p == 2:
                return _any1(SQUARE, a, False)
            if p == 3 and t != B1:
                square = _any1(SQUARE, a, False)
                out = _any2(MUL, square, a, True, False)
                __c("Py_DecRef", square)
                return out
            if p == -1:
                __c("PyErr_Clear")
            if k == 2 or (k == 1 and __load64(b + TYPE) < F2):
                out = _any2(POW, a, b, False, False)
                if out != -1:
                    return out
        elif t < C8 and k == 3 or k == 2:       # 2 squares, 0.5 is a root, -1 the number turned over
            p = 0
            if k == 3:
                p = _halves(b)
            else:
                p = __c("PyLong_AsSsize_t", b) * 2
                if p == -2 and __c("PyErr_Occurred") != 0:
                    __c("PyErr_Clear")
                    p = 0
            op = SQUARE if p == 4 else SQRT if p == 1 else RECIP if p == -2 else 0
            out = -1
            if op != 0:
                out = _any1(op, a, False)
                if out > 0:
                    return _checked(out, op + 100)
            elif t < C8:
                out = _any2(POW, a, b, False, False)
            if out != -1:
                return out
        elif k == 1 and _array(b) and __load64(b + ND) != 0:
            out = _any2(POW, a, b, False, False)
            if out != -1:
                return out
    return _slow(POW, a, b, False)         # Python looks at the power first


def nb_and(a: int, b: int) -> int:
    return _two(BAND, a, b, False)


def nb_or(a: int, b: int) -> int:
    return _two(BOR, a, b, False)


def nb_xor(a: int, b: int) -> int:
    return _two(BXOR, a, b, False)


def nb_shl(a: int, b: int) -> int:
    return _two(SHL, a, b, False)


def nb_shr(a: int, b: int) -> int:
    return _two(SHR, a, b, False)


def nb_iadd(a: int, b: int) -> int:
    return _told(ADD, a, b, True)


def nb_isub(a: int, b: int) -> int:
    return _told(SUB, a, b, True)


def nb_imul(a: int, b: int) -> int:
    return _told(MUL, a, b, True)


def nb_idiv(a: int, b: int) -> int:
    return _told(DIV, a, b, True)


def nb_ifloordiv(a: int, b: int) -> int:
    return _told(FLOORDIV, a, b, True)


def nb_imod(a: int, b: int) -> int:
    return _told(MOD, a, b, True)


def nb_ipow(a: int, b: int, c: int) -> int:
    return _slow(POW, a, b, True)


def nb_iand(a: int, b: int) -> int:
    return _two(BAND, a, b, True)


def nb_ior(a: int, b: int) -> int:
    return _two(BOR, a, b, True)


def nb_ixor(a: int, b: int) -> int:
    return _two(BXOR, a, b, True)


def nb_ishl(a: int, b: int) -> int:
    return _two(SHL, a, b, True)


def nb_ishr(a: int, b: int) -> int:
    return _two(SHR, a, b, True)


# ---- one operand ---------------------------------------------------------------------------------

def _loop1(op: int, t: int) -> int:
    """The kind of number the loop of a one-operand `op` works in, for numbers of kind t. -1: none."""
    c = _cls(t)
    if op == NEG or op == SIGN or op == POSITIVE:
        return -1 if c == 0 else t
    if op == SQUARE or op == RECIP or op == CONJ:
        return I1 if c == 0 else t
    if (op >= SQRT and op <= TANH) or op == RINT or (op >= EXPM1 and op <= CBRT) or (op >= EXP2 and op <= ATANH):
        return _float_of(t)
    if (op >= ISNAN and op <= ISFINITE) or op == SIGNBIT:
        return _float_of(t)
    return t


def _tells_one(op: int) -> bool:
    """The same for a one-operand op."""
    return op == ABS or (op >= SQRT and op <= TANH) or op == RECIP or op == SQUARE or (op >= EXPM1 and op <= CBRT) or (op >= EXP2 and op <= ATANH)


def _any1(op: int, x: int, strict: bool) -> int:
    """op(x) for an array or scalar of any kind. -1 (or the error, when `strict`) for what has
    no loop here."""
    st = ST
    if _kind(x) != 1:
        return _fail(strict, 5, x, 0, op + 100)
    t = __load64(x + TYPE)
    lt = _loop1(op, t)
    fn = 0
    if lt >= 0:
        fn = __load64(__extern("pk_ones") + (op * 16 + lt) * 8)
    if fn == 0:
        return _fail(strict, 2, x, 0, op + 100)
    rt = lt
    if (op >= NOT and op <= ISFINITE) or op == SIGNBIT:
        rt = B1
    elif op == ABS and lt >= C8:
        rt = lt - 2
    cx = _operand_as_it_is(x, 1, t, lt, 0)
    rx = st + S_OPS
    nd = __load64(x + ND)
    cost = _work_of_one(op, lt)
    if cx != 0:
        _mixed(cx, 0, fn, lt, _item(rt))
        fn = __extern("pk_q_mixed_one")
        cost += 8
    if nd > 1 and _memory_order(nd, x + SHAPE, __load64(rx + 24), __load64(rx + 24)):
        # an operand that lies in memory another way round: the answer lies as it does
        shape = st + S_OUT
        for d in range(nd):
            __store64(shape + d * 8, __load64(x + SHAPE + d * 8))
            __store64(st + S_XS + d * 8, __load64(__load64(rx + 24) + d * 8))
        _permute(nd, shape)
        _permute(nd, st + S_XS)
        out = _new(nd, shape, rt)
        _natural(st + S_ZS, nd, shape, _item(rt))
        _put_back(out, nd)
        __store64(st + S_WORK, cost)
        _nd(1, fn, nd, shape, __load64(out + DATA), st + S_ZS, __load64(rx), st + S_XS, 0, 0)
        if op == TAN and lt == F8:
            _only_of_endless(x)
        return out
    if nd == 0:
        out = _scalar(rt)
        z = out + VALUE
    elif lt == rt and t == lt and _reusable(x, nd, x + SHAPE):
        out = x
        __c("Py_IncRef", x)
        z = __load64(x + DATA)
    else:
        out = _like(x, rt)
        z = __load64(out + DATA)
    _natural(st + S_ZS, nd, x + SHAPE, _item(rt))
    __store64(st + S_WORK, cost)
    _nd(1, fn, nd, x + SHAPE, z, st + S_ZS, __load64(rx), __load64(rx + 24), 0, 0)
    if op == TAN and lt == F8:
        _only_of_endless(x)
    return _settled(out) if rt == B1 and nd == 0 else out


def _only_of_endless(x: int):
    """The tangent's loop compares floats, which notes a nan as an invalid number; only an endless one is."""
    noted = __c("pk_fp_take")
    __c("pk_fp_open")
    if noted & 1 != 0:
        found = _any1(ISINF, x, False)
        if __c("memchr", __load64(found + DATA), 1, __load64(found + SIZE)) == 0:
            noted = noted & ~1
        __c("Py_DecRef", found)
    __store64(__extern("pk_fp_shared"), noted)


def one(op: int, x: int) -> int:
    """For Python: op(x), or the error NumPy raises for it."""
    if not _tells_one(op):
        return _any1(op, x, True)
    __c("pk_fp_open")
    return _checked(_any1(op, x, True), op + 100)


def _slow_method(name: int, a: int, args: int, nargs: int, kwnames: int) -> int:
    """Python's way: slow_method(name, self, *args, **kwargs)."""
    more = nargs
    if kwnames != 0:
        more += __c("PyTuple_Size", kwnames)
    room = __c("malloc", (more + 2) * 8)
    __store64(room, name)
    __store64(room + 8, a)
    for i in range(more):
        __store64(room + 16 + i * 8, __load64(args + i * 8))
    out = __c("PyObject_Vectorcall", __load64(ST + S_SLOW_METHOD), room, nargs + 2, kwnames)
    __c("free", room)
    return out


def _slow_one(op: int, x: int) -> int:
    """Python's way for a one-operand operator: slow(op + 100, x, None, False)."""
    return _slow(op + 100, x, __extern("_Py_NoneStruct"), False)


def nb_neg(a: int) -> int:
    if _plain(a):
        out = _like(a, F8)
        __c("pk_neg", __load64(out + DATA), __load64(a + DATA), __load64(a + SIZE))
        return out
    out = _any1(NEG, a, False)
    if out == -1:
        return _slow_one(NEG, a)
    return _spilled(NEG, a, out)


def nb_pos(a: int) -> int:
    out = _any1(POSITIVE, a, False)
    if out == -1:
        return _slow_one(POSITIVE, a)
    return out


def nb_abs(a: int) -> int:
    if _plain(a):
        out = _like(a, F8)
        __c("pk_abs", __load64(out + DATA), __load64(a + DATA), __load64(a + SIZE))
        return out
    t = __load64(a + TYPE)
    if t >= C8 and __load64(a + 8) != __load64(ST + S_TYPE):
        out = _scalar(t - 2)            # a complex scalar on its own: the C library's hypot
        __c("pk_go", __extern("pk_habs_c8") if t == C8 else __extern("pk_habs_c16"), out + VALUE, __load64(a + DATA), 1, 0)
        return out
    out = _any1(ABS, a, False)
    if out == -1:
        return _slow_one(ABS, a)
    return _spilled(ABS, a, out)


def nb_invert(a: int) -> int:
    out = _any1(INVERT, a, False)
    if out == -1:
        return _slow_one(INVERT, a)
    return out


# ---- a @ b ---------------------------------------------------------------------------

def _lay(a: int) -> int:
    """How a table's numbers lie in memory: 1 row after row, 2 column after column, 0 neither."""
    if __load64(a + FLAGS) == 1:
        return 1
    if __load64(a + STEP) == 8 and __load64(a + STEP + 8) == 8 * __load64(a + SHAPE):
        return 2
    return 0


def nb_matmul(a: int, b: int) -> int:
    """Two tables of float64: Accelerate's matrix product, called as NumPy calls it
    (a table times its own transpose is the symmetric product, done once and mirrored)."""
    t = __load64(ST + S_TYPE)
    if __load64(a + 8) == t and __load64(b + 8) == t and __load64(a + ND) == 2 and __load64(b + ND) == 2 and __load64(a + TYPE) == F8 and __load64(b + TYPE) == F8:
        m = __load64(a + SHAPE)
        k = __load64(a + SHAPE + 8)
        n = __load64(b + SHAPE + 8)
        la = _lay(a)
        lb = _lay(b)
        if __load64(b + SHAPE) == k and la != 0 and lb != 0 and m > 1 and n > 1 and k > 1:
            tmp = ST + S_OUT
            __store64(tmp, m)
            __store64(tmp + 8, n)
            out = _new(2, tmp, F8)
            x = __load64(a + DATA)
            y = __load64(b + DATA)
            z = __load64(out + DATA)
            if x == y and m == n and la != lb:
                # 101 row order, 121 the upper half, 111 as it lies / 112 transposed
                if la == 1:
                    __call("cblas_dsyrk", 2, 0, 1.0, 0.0, 101, 121, 111, n, k, x, k, z, n)
                else:
                    __call("cblas_dsyrk", 2, 0, 1.0, 0.0, 101, 121, 112, n, k, x, n, z, n)
                # the half below the diagonal mirrors the half above: two rows at a time
                row = n * 8
                j = 0
                while j + 1 < n:
                    __c("pk_take2", z + j * row, z + j * row + row, z + j * 8, j, row)
                    __store64(z + j * row + row + j * 8, __load64(z + j * row + j * 8 + 8))
                    j += 2
                if j < n:
                    __c("pk_take", z + j * row, z + j * 8, j, row)
            else:
                __call("cblas_dgemm", 2, 0, 1.0, 0.0, 101, 111 if la == 1 else 112, 111 if lb == 1 else 112, m, n, k,
                       x, k if la == 1 else m, y, n if lb == 1 else k, z, n)
            return out
    if __load64(a + 8) == t and __load64(b + 8) == t:
        out = _multiplied(a, b)
        if out == 0 and __load64(a + DATA) == __load64(b + DATA):
            out = _symmetric(a, b)
        if out == 0 and __load64(a + ND) == __load64(b + ND) and __load64(a + ND) == 2 and __load64(a + TYPE) < C8 and (__load64(a + SHAPE) > 1 or __load64(b + SHAPE + 8) > 1):
            out = _matmul(a, b)                 # (complex ones: _linalg.py knows how NumPy calls BLAS for them)
        if out != 0:
            return out
    return _slow(MATMUL, a, b, False)


def _table(a: int, at: int) -> int:
    """How the last two dimensions of a lie, for a matrix product: 111 row after row, 112 column
    after column (the distance between rows, or columns, goes to `at`), 0 when neither."""
    nd = __load64(a + ND)
    item = __load64(a + ITEM)
    rows = __load64(a + SHAPE + nd * 8 - 16)
    cols = __load64(a + SHAPE + nd * 8 - 8)
    down = __load64(a + STEP + nd * 8 - 16)
    along = __load64(a + STEP + nd * 8 - 8)
    if rows == 1:
        down = cols * item
        if along != item and cols != 1:
            if along >= item and along % item == 0:     # one row whose numbers are spread: a table of one column, turned
                __store64(at, along // item)
                return 112
            return 0
    if (along == item or cols == 1) and down >= cols * item and down % item == 0:
        __store64(at, down // item)
        return 111
    if down == item and along >= rows * item and along % item == 0:
        __store64(at, along // item)
        return 112
    return 0


def products(out: int, a: int, b: int) -> int:
    """For Python: the matrix products of the tables in a and b, floats or complex, into out
    (new, in order). All three have the same dimensions before the last two. 0 when done, 1 when
    the numbers do not lie so that Accelerate can take them."""
    tmp = ST + S_TMP
    la = _table(a, tmp)
    lda = __load64(tmp)
    lb = _table(b, tmp)
    ldb = __load64(tmp)
    if la == 0 or lb == 0:
        return 1
    nd = __load64(out + ND)
    m = __load64(a + SHAPE + nd * 8 - 16)
    k = __load64(a + SHAPE + nd * 8 - 8)
    n = __load64(b + SHAPE + nd * 8 - 8)
    if __load64(out + SIZE) == 0:
        return 0
    t = __load64(out + TYPE)
    size = m * n * __load64(out + ITEM)
    cnt = ST + S_ND + 256
    for d in range(nd):
        __store64(cnt + d * 8, 0)
    x = __load64(a + DATA)
    y = __load64(b + DATA)
    z = __load64(out + DATA)
    while True:
        if k == 0:
            __c("memset", z, 0, size)
        elif t == F4:
            _gemm(0, la, lb, m, n, k, x, lda, y, ldb, z)
        elif t >= C8:               # the two factors, 1 and 0, are read from memory
            one = ST + S_NUM2
            __store64(one, 1065353216 if t == C8 else 4607182418800017408)
            __store64(one + 8, 0)
            __store64(one + 16, 0)
            __store64(one + 24, 0)
            if t == C8:
                __c("cblas_cgemm", 101, la, lb, m, n, k, one, x, lda, y, ldb, one + 16, z, n)
            else:
                __c("cblas_zgemm", 101, la, lb, m, n, k, one, x, lda, y, ldb, one + 16, z, n)
        else:
            __call("cblas_dgemm", 2, 0, 1.0, 0.0, 101, la, lb, m, n, k, x, lda, y, ldb, z, n)
        z += size
        d = nd - 3
        while d >= 0:
            c = __load64(cnt + d * 8) + 1
            w = __load64(out + SHAPE + d * 8)
            x += __load64(a + STEP + d * 8)
            y += __load64(b + STEP + d * 8)
            if c < w:
                __store64(cnt + d * 8, c)
                break
            x -= __load64(a + STEP + d * 8) * w
            y -= __load64(b + STEP + d * 8) * w
            __store64(cnt + d * 8, 0)
            d -= 1
        if d < 0:
            break
    return 0


def nb_imatmul(a: int, b: int) -> int:
    return _slow(MATMUL, a, b, True)


# ---- comparisons ------------------------------------------------------------------------

def compare(a: int, b: int, op: int) -> int:
    """a < b and the rest (op: 0 <, 1 <=, 2 ==, 3 !=, 4 >, 5 >=): true and false."""
    code = LT
    if op == 1:
        code = LE
    elif op == 2:
        code = EQ
    elif op == 3:
        code = NE
    elif op == 4:
        code = GT
    elif op == 5:
        code = GE
    if _plain(a):
        # float64 with float64, or with a Python number: eight answers at a time, on several cores when there are many
        n = __load64(a + SIZE)
        x = __load64(a + DATA)
        if __load64(b + 8) == __load64(ST + S_TYPE):
            if _plain(b) and _same_shape(a, b):
                out = _like(a, B1)
                z = __load64(out + DATA)
                y = __load64(b + DATA)
                if op == 0:
                    _go3b(__extern("pk_gt"), z, y, x, n)
                elif op == 1:
                    _go3b(__extern("pk_ge"), z, y, x, n)
                elif op == 2:
                    _go3b(__extern("pk_eq"), z, x, y, n)
                elif op == 3:
                    _go3b(__extern("pk_ne"), z, x, y, n)
                elif op == 4:
                    _go3b(__extern("pk_gt"), z, x, y, n)
                else:
                    _go3b(__extern("pk_ge"), z, x, y, n)
                return out
        else:
            got = _number(b)
            if got < 0:
                return 0
            if got != 0:
                c = __loadf(ST + S_NUM)
                out = _like(a, B1)
                z = __load64(out + DATA)
                if op == 0:
                    _go2b(__extern("pk_lts"), c, z, x, 0, n)
                elif op == 1:
                    _go2b(__extern("pk_les"), c, z, x, 0, n)
                elif op == 2:
                    _go2b(__extern("pk_eqs"), c, z, x, 0, n)
                elif op == 3:
                    _go2b(__extern("pk_nes"), c, z, x, 0, n)
                elif op == 4:
                    _go2b(__extern("pk_gts"), c, z, x, 0, n)
                else:
                    _go2b(__extern("pk_ges"), c, z, x, 0, n)
                return out
    t = __load64(ST + S_TYPE)
    if code >= LT and __load64(a + 8) != t and __load64(b + 8) != t:
        out = _any2(code + 20, a, b, False, False)
    else:
        out = _any2(code, a, b, False, False)
    if out == -1:
        return _slow(code, a, b, False)
    return out


# ---- a[...] ------------------------------------------------------------------------------

def _basic(a: int, key: int) -> int:
    """The window a[key] when key is made of whole numbers, slices, None and one `...`.
    -1 when it is anything else, or wrong in a way Python will say."""
    st = ST
    nd = __load64(a + ND)
    count = 1
    whole = __load64(key + 8) == __extern("PyTuple_Type")
    entries = 0
    if whole:
        count = __load64(key + 16)
        entries = key + __load64(st + S_ENTRIES)
    long_t = __extern("PyLong_Type")
    slice_t = __extern("PySlice_Type")
    none = __extern("_Py_NoneStruct")
    dots = __extern("_Py_EllipsisObject")
    whole_numbers = 0
    slices = 0
    seen = 0
    more = 0
    for i in range(count):
        p = key
        if whole:
            p = __load64(entries + i * 8)
        tp = __load64(p + 8)
        if tp == long_t:
            whole_numbers += 1
        elif tp == slice_t:
            slices += 1
        elif p == none:
            more += 1
        elif p == dots:
            seen += 1
        else:
            return -1
    used = whole_numbers + slices
    if seen > 1 or used > nd or nd - whole_numbers + more > MOST:
        return -1
    data = __load64(a + DATA)
    o = _view(a, data)
    od = 0
    dim = 0
    tmp = st + S_TMP
    for i in range(count):
        p = key
        if whole:
            p = __load64(entries + i * 8)
        tp = __load64(p + 8)
        if tp == long_t:
            v = __c("PyLong_AsSsize_t", p)
            n = __load64(a + SHAPE + dim * 8)
            if v < 0:
                v += n
            if v < 0 or v >= n:         # out of range (or too big to read): Python says so
                __c("PyErr_Clear")
                __c("Py_DecRef", o)
                return -1
            data += v * __load64(a + STEP + dim * 8)
            dim += 1
        elif tp == slice_t:
            if __c("PySlice_Unpack", p, tmp, tmp + 8, tmp + 16) < 0:
                __c("PyErr_Clear")
                __c("Py_DecRef", o)
                return -1
            by = __load64(tmp + 16)
            n = __c("PySlice_AdjustIndices", __load64(a + SHAPE + dim * 8), tmp, tmp + 8, by)
            step = __load64(a + STEP + dim * 8)
            data += __load64(tmp) * step
            __store64(o + SHAPE + od * 8, n)
            __store64(o + STEP + od * 8, step * by)
            od += 1
            dim += 1
        elif p == none:
            __store64(o + SHAPE + od * 8, 1)
            __store64(o + STEP + od * 8, 0)
            od += 1
        else:
            for k in range(nd - used):
                __store64(o + SHAPE + od * 8, __load64(a + SHAPE + dim * 8))
                __store64(o + STEP + od * 8, __load64(a + STEP + dim * 8))
                od += 1
                dim += 1
    while dim < nd:
        __store64(o + SHAPE + od * 8, __load64(a + SHAPE + dim * 8))
        __store64(o + STEP + od * 8, __load64(a + STEP + dim * 8))
        od += 1
        dim += 1
    __store64(o + DATA, data)
    _finish(o, od)
    return o


def _slow_item(a: int, key: int) -> int:
    args = __load64(ST + S_ARGS)
    __store64(args, a)
    __store64(args + 8, key)
    return __c("PyObject_Vectorcall", __load64(ST + S_SLOW_ITEM), args, 2, 0)


def _vector(n: int, t: int) -> int:
    """A new row of n numbers of kind t."""
    tmp = ST + S_OUT
    __store64(tmp, n)
    return _new(1, tmp, t)


def subscript(a: int, key: int) -> int:
    """a[key]. Whole numbers, slices, None and `...` give a window on the same memory, or a
    scalar when nothing is left of the shape; an array of true and false of a's shape picks
    numbers. The rest is Python's."""
    tk = __load64(key + 8)
    nd = __load64(a + ND)
    if __load64(a + TYPE) == WIDE or __load64(__load64(a + 8) + 48) != __load64(ST + S_DEALLOC):
        return _slow_item(a, key)
    if tk == __extern("PyLong_Type") and nd == 1:
        i = __c("PyLong_AsSsize_t", key)
        n = __load64(a + SHAPE)
        if i < 0:
            i += n
        if i >= 0 and i < n:
            return _scalar_at(__load64(a + TYPE), __load64(a + DATA) + i * __load64(a + STEP))
        __c("PyErr_Clear")
        return _slow_item(a, key)
    if tk == __load64(ST + S_TYPE):
        if __load64(key + TYPE) == B1 and __load64(a + FLAGS) == 1 and __load64(key + FLAGS) == 1 and _same_shape(a, key) and nd > 0:
            # packed in one pass into room for all of them; a result under half of that moves to memory of its own size
            n = __load64(a + SIZE)
            t = __load64(a + TYPE)
            item = __load64(a + ITEM)
            o = _vector(n, t)
            count = __c("pk_pick", __load64(o + DATA), __load64(a + DATA), __load64(key + DATA), n, item)
            if count * 2 < n:
                fit = _vector(count, t)
                __c("memcpy", __load64(fit + DATA), __load64(o + DATA), count * item)
                __c("Py_DecRef", o)
                return fit
            __store64(o + SIZE, count)
            __store64(o + SHAPE, count)
            return o
        if __load64(a + 8) == __load64(ST + S_TYPE):
            o = _picked(a, key)
            if o != -1:
                return o
        return _slow_item(a, key)
    if nd > 0:
        o = _basic(a, key)
        if o != -1:
            if __load64(o + ND) == 0:
                s = _scalar_at(__load64(o + TYPE), __load64(o + DATA))
                __c("Py_DecRef", o)
                return s
            return _of(o, a)
    return _slow_item(a, key)


def _assign(to: int, value: int) -> int:
    """value into every place of the window `to`: an array or scalar whose shape goes with
    it, or a Python number. 0 done, -1 not something this does, -2 an error is raised."""
    st = ST
    k = _kind(value)
    if k == 0:
        return -1
    tt = __load64(to + TYPE)
    nd = __load64(to + ND)
    if (__load64(to + FLAGS) & 2) != 0:
        return _closed(__cstr("assignment destination is read-only")) - 2
    if tt == WIDE:
        return -1
    if k != 1:
        at = st + S_NUM2
        if _cls(tt) < 3 and k == 3:
            return -1                   # a float into whole numbers: Python says how
        if _cls(tt) < 4 and k == 4:
            return -1
        if _python_number(value, k, tt, at) < 0:
            return -2
        zero = st + S_XS
        for d in range(MOST):
            __store64(zero + d * 8, 0)
        _nd(0, _cast_fn(tt, tt), nd, to + SHAPE, __load64(to + DATA), to + STEP, at, zero, 0, 0)
        return 0
    vnd = __load64(value + ND)
    if vnd > nd:
        return -1
    for d in range(vnd):
        n = __load64(value + SHAPE + d * 8)
        if n != 1 and n != __load64(to + SHAPE + (d + nd - vnd) * 8):
            return -1
    tv = __load64(value + TYPE)
    if _cls(tv) == 4 and _cls(tt) < 4:
        return -1                       # Python warns that the imaginary half is dropped
    src = __load64(value + DATA)
    steps = value + STEP
    held = 0
    if same_block(to, value) == 1:
        # the same memory: what is read must not be what was just written
        held = __c("malloc", __load64(value + SIZE) * __load64(value + ITEM) + 64)
        _row_order(value, held, tv)
        src = held
        steps = st + S_YN
        _natural(steps, vnd, value + SHAPE, __load64(value + ITEM))
    _spread(st + S_XS, nd, vnd, value + SHAPE, steps)
    _nd(0, _cast_fn(tv, tt), nd, to + SHAPE, __load64(to + DATA), to + STEP, src, st + S_XS, 0, 0)
    if held != 0:
        __c("free", held)
    return 0


def assign(to: int, value: int) -> int:
    """For Python: value into every place of `to`; 0 when done, -1 when it is not something this does."""
    return _assign(to, value)


def ass_subscript(a: int, key: int, value: int) -> int:
    """a[key] = value."""
    if value != 0 and __load64(a + ND) > 0:
        if __load64(key + 8) == __load64(ST + S_TYPE) and _array(a) and (__load64(a + FLAGS) & 2) == 0:
            done = _put_picked(a, key, value)
            if done != 1:
                return done
        o = _basic(a, key)
        if o != -1:
            __c("pk_fp_open")
            done = _assign(o, value)
            __c("Py_DecRef", o)
            if done == 0:
                return _noted(300)
            if done == -2:
                return -1
    if value == 0:
        __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("cannot delete array elements"))
        return -1
    args = __load64(ST + S_ARGS)
    __store64(args, a)
    __store64(args + 8, key)
    __store64(args + 16, value)
    out = __c("PyObject_Vectorcall", __load64(ST + S_SLOW_SET), args, 3, 0)
    if out == 0:
        return -1
    __c("Py_DecRef", out)
    return 0


# ---- one number from many, or one for each row -----------------------------------------------

def reduce(op: int, a: int, mask: int, keep: int, want: int) -> int:
    """For Python: the sum (op 1), product (2), smallest (3), largest (4), any (6) or all (7) of a
    over the dimensions whose bit is set in `mask`. `want` is the kind of number to work in, or
    -1 for NumPy's own choice: small whole numbers are added up as 64-bit ones. The numbers are
    taken in the order NumPy takes them, so a sum of floats is NumPy's to the last bit."""
    st = ST
    t = __load64(a + TYPE)
    lt = t
    if want >= 0:
        lt = want
    elif op == 6 or op == 7:
        lt = B1
    elif op == 1 or op == 2:
        c = _cls(t)
        if c == 0 or (c == 1 and t < I8):
            lt = I8
        elif c == 2 and t < U8:
            lt = U8
    rfn = 0
    if t != WIDE:
        rfn = __load64(__extern("pk_reds") + (op * 16 + lt) * 8)
    if rfn == 0:
        return _error(2, a, 0, 200 + op)
    code = ADD
    if op == 2:
        code = MUL
    elif op == 3:
        code = MINIMUM
    elif op == 4:
        code = MAXIMUM
    elif op == 6:
        code = LOR
    elif op == 7:
        code = LAND
    fn = __load64(__extern("pk_twos") + (code * 16 + lt) * 8)
    src = a
    if op == 1 and lt >= F4 and lt <= F8 and __load64(a + SIZE) > 1024 and (t == lt or (lt == F8 and t < F2)) and (__load64(a + FLAGS) == 1 or __load64(a + ND) == 1) and mask == (1 << __load64(a + ND)) - 1:
        tmp = st + S_OUT
        for d in range(MOST):
            __store64(tmp + d * 8, 1)
        out = _new(__load64(a + ND), tmp, lt) if keep != 0 else _scalar(lt)
        _sum_long(lt, __load64(out + DATA), __load64(a + DATA), __load64(a + SIZE), __load64(a + STEP) if __load64(a + ND) == 1 else __load64(a + ITEM), 0 if t == lt else _cast_fn(t, lt), 0, 0)
        return out
    if op == 1 and lt >= F2 and __load64(a + ND) > 1 and __load64(a + FLAGS) != 1 and __load64(a + SIZE) > 0 and mask == (1 << __load64(a + ND)) - 1:
        return _sum_scattered(a, t, lt, rfn, keep)
    if op == 1 and t != lt and t < I8 and (lt == I8 or lt == U8) and want < 0:
        # small whole numbers go straight into a large one
        rfn = __load64(__extern("pk_q_wides") + t * 8)
        fn = __load64(__extern("pk_q_widens") + t * 8)
        __c("Py_IncRef", a)
    elif t != lt:
        src = _cast_as_it_lies(a, lt)
    else:
        __c("Py_IncRef", a)
    nd = __load64(src + ND)
    item = _item(lt)
    shape = st + S_OUT
    xs = st + S_XS
    od = 0
    count = 1
    for d in range(nd):
        if (mask >> d) & 1:
            if keep != 0:
                __store64(shape + od * 8, 1)
                __store64(xs + od * 8, 0)
                od += 1
        else:
            n = __load64(src + SHAPE + d * 8)
            __store64(shape + od * 8, n)
            __store64(xs + od * 8, __load64(src + STEP + d * 8))
            count *= n
            od += 1
    if od == 0:
        out = _scalar(lt)
        z = out + VALUE
    else:
        out = _new(od, shape, lt)
        z = __load64(out + DATA)
    tmp = st + S_NUM
    if op == 3 or op == 4:
        # the smallest and largest start from the first number along what is reduced
        _natural(st + S_ZS, od, shape, item)
        _nd(0, _cast_fn(lt, lt), od, shape, z, st + S_ZS, __load64(src + DATA), xs, 0, 0)
    elif op == 2 or op == 7:
        __store64(tmp, 1)
        __c("pk_cast", z, tmp, count, item, 0, I8 * 16 + lt)
    else:
        __c("memset", z, 0, count * item)
    # where the answer for each number of src is: it does not move along a reduced dimension
    zs = st + S_ZS
    step = item
    for d in range(nd - 1, -1, -1):
        if (mask >> d) & 1:
            __store64(zs + d * 8, 0)
        else:
            __store64(zs + d * 8, step)
            step *= __load64(src + SHAPE + d * 8)
    __store64(st + S_RFN, rfn)
    __store64(st + S_JOIN, __load64(__extern("pk_twos") + (code * 16 + lt) * 8))
    __store64(st + S_ANYWAY, 1 if op >= 3 or _cls(lt) <= 2 or __load64(st + S_FREELY) != 0 else 0)
    if nd > 1 and _memory_order(nd, src + SHAPE, src + STEP, src + STEP):
        # (the last bit of a sum of floats depends on the order they are added in)
        for d in range(nd):
            __store64(shape + d * 8, __load64(src + SHAPE + d * 8))
            __store64(xs + d * 8, __load64(src + STEP + d * 8))
        _permute(nd, shape)
        _permute(nd, xs)
        _permute(nd, zs)
        _answers_inside(nd, shape, zs, xs, item)
        _nd(3, fn, nd, shape, z, zs, __load64(src + DATA), xs, 0, 0)
    else:
        _nd(3, fn, nd, src + SHAPE, z, zs, __load64(src + DATA), src + STEP, 0, 0)
    __c("Py_DecRef", src)
    return _settled(out) if od == 0 and lt == B1 else out


def _sum_scattered(a: int, t: int, lt: int, rfn: int, keep: int) -> int:
    """The sum of all the floats of a window whose rows do not follow one another. NumPy copies them
    in the order they lie in memory, LEAF at a time, and adds up each such row; when they do follow
    one another that way round, and need no cast, it is one row."""
    nd = __load64(a + ND)
    flat = _cast_as_it_lies(a, lt)
    item = _item(lt)
    one_row = t == lt
    for d in range(nd):
        if __load64(a + SHAPE + d * 8) != 1 and __load64(a + STEP + d * 8) != __load64(flat + STEP + d * 8):
            one_row = False
    tmp = ST + S_OUT
    for d in range(nd):
        __store64(tmp + d * 8, 1)
    out = _new(nd, tmp, lt) if keep != 0 else _scalar(lt)
    z = __load64(out + DATA)
    __c("memset", z, 0, item)
    n = __load64(flat + SIZE)
    p = __load64(flat + DATA)
    if one_row:
        __c("pk_go", rfn, z, p, n, item)
    else:
        for i in range(0, n, LEAF):
            __c("pk_go", rfn, z, p + i * item, LEAF if n - i > LEAF else n - i, item)
    __c("Py_DecRef", flat)
    return out


def _answers_inside(nd: int, shape: int, zs: int, xs: int, item: int):
    """The loop along a row that has an answer for each number writes them one after the other: when the
    answers along the innermost dimension do not lie so, the dimension along which they do goes inside.
    Each answer still gets its numbers in the same order."""
    last = nd - 1
    while last > 0 and __load64(shape + last * 8) == 1:
        last -= 1
    step = __load64(zs + last * 8)
    if step == 0 or step == item:
        return
    k = last - 1
    while k >= 0 and (__load64(zs + k * 8) != item or __load64(shape + k * 8) == 1):
        k -= 1
    if k < 0:
        return
    n = __load64(shape + k * 8)
    along = __load64(xs + k * 8)
    for d in range(k, last):
        __store64(shape + d * 8, __load64(shape + d * 8 + 8))
        __store64(zs + d * 8, __load64(zs + d * 8 + 8))
        __store64(xs + d * 8, __load64(xs + d * 8 + 8))
    __store64(shape + last * 8, n)
    __store64(zs + last * 8, item)
    __store64(xs + last * 8, along)


def argreduce(op: int, a: int, axis: int) -> int:
    """For Python: where the smallest (op 8) or largest (9) number of a is: along dimension
    `axis`, or in all of a in row order when axis is -1."""
    st = ST
    t = __load64(a + TYPE)
    fn = __load64(__extern("pk_reds") + (op * 16 + t) * 8)
    if fn == 0:
        return _error(2, a, 0, 200 + op)
    nd = __load64(a + ND)
    if axis < 0 or nd == 1:
        src = a
        if __load64(a + FLAGS) == 1 or nd == 1:
            __c("Py_IncRef", a)
        else:
            src = cast(a, t)
        step = __load64(src + ITEM)
        if nd == 1:
            step = __load64(src + STEP)
        out = _scalar(I8)
        __store64(out + VALUE, __c("pk_go", fn, __load64(src + DATA), __load64(src + SIZE), step))
        __c("Py_DecRef", src)
        return out
    shape = st + S_OUT
    od = 0
    for d in range(nd):
        if d != axis:
            __store64(shape + od * 8, __load64(a + SHAPE + d * 8))
            od += 1
    out = _new(od, shape, I8)
    z = __load64(out + DATA)
    n = __load64(a + SHAPE + axis * 8)
    if nd == 2 and __load64(a + SIZE) > 0:
        rows = a
        if axis == 1:
            __c("Py_IncRef", a)
        else:                           # the columns: as the rows of the table turned over
            turned = get_T(a, 0)
            rows = cast(turned, t)
            __c("Py_DecRef", turned)
        many = __load64(rows + SHAPE)
        _job(__extern("pk_q_arg_rows"), 5)
        _arg(0, fn, 0)
        _arg(1, z, 8)
        _arg(2, __load64(rows + DATA), __load64(rows + STEP))
        _arg(3, n, 0)
        _arg(4, __load64(rows + STEP + 8), 0)
        _arg(6, __load64(rows + STEP), 0)
        _run_rows(many, n * __load64(rows + ITEM))
        __c("Py_DecRef", rows)
        return out
    step = __load64(a + STEP + axis * 8)
    cnt = st + S_ND + 256
    for d in range(nd):
        __store64(cnt + d * 8, 0)
    p = __load64(a + DATA)
    for k in range(__load64(out + SIZE)):
        __store64(z + k * 8, __c("pk_go", fn, p, n, step))
        d = nd - 1
        while d >= 0:
            if d != axis:
                c = __load64(cnt + d * 8) + 1
                size = __load64(a + SHAPE + d * 8)
                p += __load64(a + STEP + d * 8)
                if c < size:
                    __store64(cnt + d * 8, c)
                    break
                p -= __load64(a + STEP + d * 8) * size
                __store64(cnt + d * 8, 0)
            d -= 1
    return out


# ---- numbers by their places -------------------------------------------------------------------

def take_flat(a: int, idx: int) -> int:
    """For Python: the numbers of a (one dimension, in order) at the places in idx (64-bit whole
    numbers, in order), as an array of idx's shape. A place that a does not have is an error."""
    out = _new_as(a, __load64(idx + ND), idx + SHAPE)
    item = __load64(a + ITEM)
    n = __load64(idx + SIZE)
    have = __load64(a + SIZE)
    x = __load64(a + DATA)
    p = __load64(idx + DATA)
    z = __load64(out + DATA)
    bad = -1
    if __load64(a + TYPE) == WIDE:
        for i in range(n):
            at = __load64(p + i * 8)
            if at < 0:
                at += have
            if at < 0 or at >= have:
                bad = i
                break
            __c("memcpy", z + i * item, x + at * item, item)
        if bad < 0:
            _hold(out)
    elif n >= 32768 and __c("pk_q_within", p, n, have) != 0:
        _job(__load64(__extern("pk_q_pickats") + item * 8), 3)
        _arg(0, z, item)
        _arg(1, x, 0)
        _arg(2, p, 8)
        _arg(4, have, 0)
        _run_pieces(n, 16)
    elif item == 8:
        bad = __c("pk_pickat8", z, x, p, n, have)
    elif item == 4:
        bad = __c("pk_pickat4", z, x, p, n, have)
    elif item == 1:
        bad = __c("pk_pickat1", z, x, p, n, have)
    elif item == 2:
        bad = __c("pk_pickat2", z, x, p, n, have)
    else:
        bad = __c("pk_pickat16", z, x, p, n, have)
    if bad >= 0:
        __c("Py_DecRef", out)
        return _error(6, a, idx, bad)
    return out


def put_flat(a: int, idx: int, src: int) -> int:
    """For Python: the numbers of src (a's kind, in order; one for each place, or one for all)
    put into a (one dimension, in order) at the places in idx. 0, or an error for a place a
    does not have."""
    item = __load64(a + ITEM)
    n = __load64(idx + SIZE)
    have = __load64(a + SIZE)
    z = __load64(a + DATA)
    p = __load64(idx + DATA)
    x = __load64(src + DATA)
    step = item
    if __load64(src + SIZE) == 1:
        step = 0
    if (__load64(a + FLAGS) & 2) != 0:
        return _closed(__cstr("assignment destination is read-only")) - 1
    bad = -1
    if __load64(a + TYPE) == WIDE:
        held = (__load64(a + FLAGS) & 4) != 0
        owned = _owned(a)
        for i in range(n):
            at = __load64(p + i * 8)
            if at < 0:
                at += have
            if at < 0 or at >= have:
                bad = i
                break
            if held:
                _put_object(z + at * 8, __load64(x + i * step), owned)
            else:
                __c("memcpy", z + at * item, x + i * step, item)
    elif item == 8:
        bad = __c("pk_putat8", z, x, p, n, have, step)
    elif item == 4:
        bad = __c("pk_putat4", z, x, p, n, have, step)
    elif item == 1:
        bad = __c("pk_putat1", z, x, p, n, have, step)
    elif item == 2:
        bad = __c("pk_putat2", z, x, p, n, have, step)
    else:
        bad = __c("pk_putat16", z, x, p, n, have, step)
    if bad >= 0:
        _error(6, a, idx, bad)
        return -1
    return 0


def add_flat(a: int, idx: int, src: int) -> int:
    """For Python: the numbers of src (a's kind, in order; one for each place, or one for all)
    added to those of a (one dimension, in order) at the places in idx, which are all in range."""
    t = __load64(a + TYPE)
    fn = __load64(__extern("pk_addats") + t * 8)
    if fn == 0:
        return _error(2, a, 0, 200) - 1
    step = __load64(a + ITEM)
    if __load64(src + SIZE) == 1:
        step = 0
    __c("pk_go", fn, __load64(a + DATA), __load64(src + DATA), __load64(idx + DATA), __load64(idx + SIZE), step)
    return 0


def trues(mask: int) -> int:
    """For Python: the places, in row order, where an array of true and false (in order) is true."""
    n = __load64(mask + SIZE)
    o = _vector(n, I8)
    count = __c("pk_trues", __load64(o + DATA), __load64(mask + DATA), n)
    if count * 2 < n:
        fit = _vector(count, I8)
        __c("memcpy", __load64(fit + DATA), __load64(o + DATA), count * 8)
        __c("Py_DecRef", o)
        return fit
    __store64(o + SIZE, count)
    __store64(o + SHAPE, count)
    return o


# ---- methods ----------------------------------------------------------------------

def _f8(v: float) -> int:
    """A float64 scalar."""
    o = _scalar(F8)
    __storef(o + VALUE, v)
    return o


def _along(a: int, axis: int) -> int:
    """The sums of a float64 table's columns (axis 0) or rows (axis 1), added in the order NumPy adds them."""
    rows = __load64(a + SHAPE)
    cols = __load64(a + SHAPE + 8)
    x = __load64(a + DATA)
    if axis == 0 and cols == 1:         # one column: NumPy adds it up as it does a row
        o = _vector(1, F8)
        __storef(__load64(o + DATA), 0.0 + __call("pk_psum", 0, 1, x, rows))
        return o
    if axis == 0:
        o = _vector(cols, F8)
        z = __load64(o + DATA)
        __call("pk_fill", 1, 0, 0.0, z, cols, 8)
        fours = rows - rows % 4
        for r in range(0, fours, 4):
            __c("pk_add4", z, x + r * cols * 8, cols, cols * 8)
        for r in range(fours, rows):
            __c("pk_add", z, z, x + r * cols * 8, cols)
        return o
    o = _vector(rows, F8)
    z = __load64(o + DATA)
    for r in range(rows):
        __storef(z + r * 8, 0.0 + __call("pk_psum", 0, 1, x + r * cols * 8, cols))
    return o


def m_sum(a: int, args: int, nargs: int, kwnames: int) -> int:
    if __load64(a + TYPE) == F8 and __load64(a + FLAGS) == 1:
        if nargs == 0 and kwnames == 0:
            return _f8(0.0 + __call("pk_psum", 0, 1, __load64(a + DATA), __load64(a + SIZE)))
        if __load64(a + ND) == 2:
            single = nargs == 1 and kwnames == 0
            if nargs == 0 and kwnames != 0:
                single = __c("PyTuple_Size", kwnames) == 1 and __c("PyTuple_GetItem", kwnames, 0) == __load64(ST + S_NAME_AXIS)
            if single:
                given = __load64(args)
                if __load64(given + 8) == __extern("PyLong_Type"):
                    axis = __c("PyLong_AsSsize_t", given)
                    if axis == -1 or axis == -2:
                        axis += 2
                    if axis == 0 or axis == 1:
                        return _along(a, axis)
                    __c("PyErr_Clear")
    out = _reduced(1, a, args, nargs, kwnames)
    return out if out != 0 else _slow_method(__load64(ST + S_NAME_SUM), a, args, nargs, kwnames)


def m_mean(a: int, args: int, nargs: int, kwnames: int) -> int:
    size = __load64(a + SIZE)
    if nargs == 0 and kwnames == 0 and size > 0 and __load64(a + TYPE) == F8 and __load64(a + FLAGS) == 1:
        total = 0.0 + __call("pk_psum", 0, 1, __load64(a + DATA), size)
        return _f8(total / size)
    if _array(a):
        axis = _asked(a, args, nargs, kwnames)
        if axis != ALONG_OTHER:
            out = _mean(a, axis, __load64(ST + S_KEEP))
            if out != 0:
                return out
    return _slow_method(__load64(ST + S_NAME_MEAN), a, args, nargs, kwnames)


# ---- the functions of the module ------------------------------------------------------------
# sqrt, add and the rest are objects of a type of this file's. Called with arrays, scalars or
# numbers and nothing else, CPython comes straight here; anything more (out=, lists) goes to
# the Python function the object was given.
#
# A function:  [count][type][how CPython calls it][code][operands][python][name]

U_CALL = 16
U_CODE = 24
U_NIN = 32
U_PYTHON = 40
U_NAME = 48
UFUNC = 56


def _fast_one(code: int, x: int) -> int:
    """The functions of float64 arrays that are shared among the cores. The function itself is
    the C library's, as NumPy's is: the answers are the same to the last bit."""
    out = _like(x, F8)
    n = __load64(x + SIZE)
    src = __load64(x + DATA)
    dst = __load64(out + DATA)
    each = __extern("pk_libm")
    if code == SQRT:
        _go2(__extern("pk_sqrt"), 0.0, dst, src, 0, n)
    elif code == EXP:
        _go2(each, 0.0, dst, src, __extern("exp"), n)
    elif code == LOG:
        _go2(each, 0.0, dst, src, __extern("log"), n)
    elif code == SIN:
        _go2(each, 0.0, dst, src, __extern("sin"), n)
    else:
        _go2(each, 0.0, dst, src, __extern("cos"), n)
    return out


def uf_call(f: int, args: int, nargsf: int, kwnames: int) -> int:
    nargs = nargsf & MAXINT
    nin = __load64(f + U_NIN)
    code = __load64(f + U_CODE)
    if kwnames == 0 and nargs == nin and code < 64:         # 64 and up: functions that are Python alone
        __c("pk_fp_open")
        if nin == 1:
            x = __load64(args)
            if (code == SQRT or code == EXP or code == LOG or code == SIN or code == COS) and _plain(x):
                return _checked(_fast_one(code, x), code + 100)
            out = _any1(code, x, False)
            if out > 0:
                return _checked(out, code + 100) if _tells_one(code) else out
        else:
            out = _any2(code, __load64(args), __load64(args + 8), False, False)
            if out > 0:
                return _checked(out, code) if _tells(code) else out
        if out != -1:
            return out
    return __c("PyObject_Vectorcall", __load64(f + U_PYTHON), args, nargs, kwnames)


def uf_dealloc(f: int):
    __c("Py_DecRef", __load64(f + U_PYTHON))
    __c("Py_DecRef", __load64(f + U_NAME))
    tp = __load64(f + 8)
    __c("PyObject_Free", f)
    __c("Py_DecRef", tp)


def uf_name(f: int, closure: int) -> int:
    n = __load64(f + U_NAME)
    __c("Py_IncRef", n)
    return n


def uf_nin(f: int, closure: int) -> int:
    return __c("PyLong_FromLongLong", __load64(f + U_NIN))


def uf_code(f: int, closure: int) -> int:
    return __c("PyLong_FromLongLong", __load64(f + U_CODE))


def uf_python(f: int, closure: int) -> int:
    p = __load64(f + U_PYTHON)
    __c("Py_IncRef", p)
    return p


def ufunc(code: int, nin: int, python: int, name: int) -> int:
    """For Python: the function with this loop code and this many operands. `python` is what it
    calls for whatever it does not do itself."""
    f = __c("PyObject_Malloc", UFUNC)
    __c("PyObject_Init", f, __load64(ST + S_UFUNC))
    __store64(f + U_CALL, __fn("uf_call"))
    __store64(f + U_CODE, code)
    __store64(f + U_NIN, nin)
    __c("Py_IncRef", python)
    __store64(f + U_PYTHON, python)
    __c("Py_IncRef", name)
    __store64(f + U_NAME, name)
    return f


# ---- sort(x) ---------------------------------------------------------------------------------

def _sort(p: int, n: int):
    """Puts the n floats at p in order, NaN last. Numbers already in order, or in order
    backwards, are found in one pass. Up to SMALL: by insertion. Up to MIDDLE: runs sorted by
    insertion and merged. More: by their bytes, a pass for each byte that is not the same in
    all of them, which never compares two numbers."""
    if n < 2:
        return
    order = __c("pk_runs", p, n)
    if order & 1:
        return
    if order & 2:
        __c("pk_reverse", p, n)
        return
    if n <= MIDDLE:
        # as whole numbers that order the way the floats do
        for i in range(n):
            b = __load64(p + i * 8)
            if b < 0:
                __store64(p + i * 8, MAXINT if b > MINUS_INF else b ^ MAXINT)
        if n <= SMALL:
            __c("pk_insert", p, n)
        else:       # runs put in order by insertion, then merged two by two
            other = __c("malloc", n * 8)
            for start in range(0, n, RUN):
                __c("pk_insert", p + start * 8, RUN if n - start > RUN else n - start)
            width = RUN
            src = p
            dst = other
            while width < n:
                lo = 0
                while lo < n:
                    mid = lo + width
                    if mid > n:
                        mid = n
                    hi = mid + width
                    if hi > n:
                        hi = n
                    __c("pk_merge", dst + lo * 8, src + lo * 8, mid - lo, src + mid * 8, hi - mid)
                    lo = hi
                t = src
                src = dst
                dst = t
                width *= 2
            if src != p:
                __c("memcpy", p, src, n * 8)
            __c("free", other)
        for i in range(n):
            b = __load64(p + i * 8)
            if b < 0:
                __store64(p + i * 8, b ^ MAXINT)
        return
    counts = __c("calloc", 2048, 8)
    __c("pk_keys", p, n, counts)
    other = __c("malloc", n * 8)
    src = p
    dst = other
    for d in range(8):
        table = counts + d * 2048
        total = 0
        same = False
        for i in range(256):
            c = __load64(table + i * 8)
            if c == n:
                same = True
            __store64(table + i * 8, total)
            total += c
        if not same:
            __c("pk_scatter", dst, src, n, table, d * 8)
            t = src
            src = dst
            dst = t
    if src != p:
        __c("memcpy", p, src, n * 8)
    __c("pk_unkeys", p, n)
    __c("free", other)
    __c("free", counts)


def s_sort(python: int, args: int, nargs: int, kwnames: int) -> int:
    """sort(a): a sorted copy, along the last dimension."""
    if nargs == 1 and kwnames == 0:
        a = __load64(args)
        if __load64(a + 8) == __load64(ST + S_TYPE) and __load64(a + TYPE) < C8 and __load64(a + ND) > 0 and __load64(a + SIZE) > 0 and _lies_by_columns(a) == 0:
            t = __load64(a + TYPE)
            o = _like(a, t)
            p = __load64(o + DATA)
            _row_order(a, p, t)
            width = __load64(a + SHAPE + __load64(a + ND) * 8 - 8)
            _in_order(t, p, width, __load64(a + SIZE) // width)
            return o
    elif nargs > 0 and _array(__load64(args)):
        a = __load64(args)
        axis = _asked(a, args + 8, nargs - 1, kwnames)
        if axis >= 0 and __load64(ST + S_KEEP) == 0 and __load64(a + TYPE) < C8 and __load64(a + SIZE) > 0 and _lies_by_columns(a) == 0:
            if axis == __load64(a + ND) - 1:
                tmp = ST + S_ONE_ARG
                __store64(tmp, a)
                return s_sort(python, tmp, 1, 0)
            if __load64(a + ND) == 2:
                return _columns_in_order(a)
    return __c("PyObject_Vectorcall", python, args, nargs, kwnames)


def _columns_in_order(a: int) -> int:
    """A copy of a table, each column in order: short ones all at once, by exchanging whole rows; long
    ones as the rows of the table turned over."""
    t = __load64(a + TYPE)
    n = __load64(a + SHAPE)
    width = __load64(a + SHAPE + 8)
    if n <= 40 and width >= 4 and (t == I4 or t == U4 or t == F4 or t == I8 or t == U8 or t == F8):
        out = cast(a, t)
        p = __load64(out + DATA)
        size = n * width
        fn = __extern("pk_q_exchange_i8")
        if t == F8:
            fn = __extern("pk_q_exchange_f8")
            if __c("pk_q_nans_last_f8", p, size) != size:       # some are not numbers: from the beginning, the other way
                __c("Py_DecRef", out)
                return _turned_in_order(a, t)
        elif t != I8 and t != U8:
            fn = __extern("pk_q_exchange_i4")
        if t == F4:
            __c("pk_q_keys_f4", p, size)
        elif t == U4:
            __c("pk_q_flip4", p, size)
        elif t == U8:
            __c("pk_flip", p, size)
        _merge_rows(fn, p, n, width * __load64(a + ITEM))
        if t == F4:
            __c("pk_q_unkeys_f4", p, size)
        elif t == U4:
            __c("pk_q_flip4", p, size)
        elif t == U8:
            __c("pk_flip", p, size)
        return out
    return _turned_in_order(a, t)


def _turned_in_order(a: int, t: int) -> int:
    turned = get_T(a, 0)
    rows = cast(turned, t)
    __c("Py_DecRef", turned)
    _in_order(t, __load64(rows + DATA), __load64(rows + SHAPE + 8), __load64(rows + SHAPE))
    turned = get_T(rows, 0)
    __c("Py_DecRef", rows)
    out = cast(turned, t)
    __c("Py_DecRef", turned)
    return out


def _merge_rows(fn: int, p: int, n: int, by: int):
    """Batcher's odd-even merge sort of n rows, `by` bytes each: which rows are exchanged does not
    depend on what is in them, so every column is put in order at the same time."""
    half = 1
    while half < n:
        apart = half
        while apart > 0:
            j = apart % half
            while j + apart < n:
                # rows j, j + 1 ... with those `apart` further on, where both are in one pair of runs
                first = -1
                last = apart if apart < n - j - apart else n - j - apart
                for i in range(last + 1):
                    together = i < last and (i + j) // (half * 2) == (i + j + apart) // (half * 2)
                    if together and first < 0:
                        first = i
                    elif not together and first >= 0:
                        __c("pk_go", fn, p + (j + first) * by, p + (j + first + apart) * by, (i - first) * by)
                        first = -1
                j += apart * 2
            apart //= 2
        half *= 2


def _sort_keys(p: int, n: int):
    """Puts the n 64-bit whole numbers at p in order."""
    if n <= SMALL:
        __c("pk_insert", p, n)
        return
    other = __c("malloc", n * 8)
    counts = __c("calloc", 2048, 8)
    __c("pk_flip", p, n)
    __c("pk_counts", p, n, counts)
    src = p
    dst = other
    for d in range(8):
        table = counts + d * 2048
        if _places(table, n):
            __c("pk_scatter", dst, src, n, table, d * 8)
            t = src
            src = dst
            dst = t
    if src != p:
        __c("memcpy", p, src, n * 8)
    __c("pk_flip", p, n)
    __c("free", counts)
    __c("free", other)


# Rows of numbers of any kind are put in order where they are: short ones in vectors (pk_q_sort in
# _front.fast.s), by merging; long ones by their digits; numbers of one byte by counting them.

FEW4 = 1200         # from this many on, 32-bit numbers are sorted by their digits
FEW8 = 8192         # and 64-bit ones


def _half_room(n: int) -> int:
    """The bytes of half the room that sorting n numbers in vectors takes: a power of 2."""
    half = 256
    while half < n * 8:
        half *= 2
    return half


def _sort_room(t: int, n: int) -> int:
    """How many bytes _row_in_order wants to work in, for rows of n numbers of kind t."""
    if t == I2 or t == U2:
        return 2 * _half_room(n) + 262144 + n * 4 + 64
    return 2 * _half_room(n) + 4096 + n * 4 + 64


def _row_in_order(t: int, p: int, n: int, room: int):
    """Puts the n numbers of kind t at p in order, what is not a number last."""
    if n < 2:
        return
    if t == F8:
        order = __c("pk_runs", p, n)
        if order & 1:
            return
        if order & 2:
            __c("pk_reverse", p, n)
            return
        if n < FEW8:
            numbers = __c("pk_q_nans_last_f8", p, n)
            if numbers > 1:
                __c("pk_q_sort_f8", p, numbers, room, _half_room(n))
        else:
            _sort(p, n)
        return
    if t == I8 or t == U8:
        if t == U8:
            __c("pk_flip", p, n)
        if n <= 12:
            __c("pk_insert", p, n)
        elif n < FEW8:
            __c("pk_q_sort_i8", p, n, room, _half_room(n))
        else:
            _sort_keys(p, n)
        if t == U8:
            __c("pk_flip", p, n)
        return
    if t == I4 or t == U4 or t == F4:
        if t == F4:
            __c("pk_q_keys_f4", p, n)
        elif t == U4:
            __c("pk_q_flip4", p, n)
        _sort4(p, n, room)
        if t == F4:
            __c("pk_q_unkeys_f4", p, n)
        elif t == U4:
            __c("pk_q_flip4", p, n)
        return
    if t <= U1 and n > 160:
        __c("pk_q_sort_1", p, n, room, 128 if t == I1 else 0)
        return
    if (t == I2 or t == U2) and n > 20000:
        __c("pk_q_sort_2", p, n, room, 32768 if t == I2 else 0)
        return
    wide = F4 if t == F2 else I4        # smaller ones as 32-bit ones
    item = _item(t)
    q = room + 2 * _half_room(n) + 4096
    __c("pk_cast", q, p, n, 4, item, t * 16 + wide)
    _row_in_order(wide, q, n, room)
    __c("pk_cast", p, q, n, item, 4, wide * 16 + t)


def _sort4(p: int, n: int, room: int):
    """32-bit whole numbers in order."""
    if n <= 12:
        __c("pk_q_insert4", p, n)
        return
    if n < FEW4:
        __c("pk_q_sort_i4", p, n, room, _half_room(n))
        return
    __c("pk_q_flip4", p, n)
    __c("pk_q_digits4", p, n, room, room + 2 * _half_room(n))
    __c("pk_q_flip4", p, n)


def order_rows(j: int, first: int, count: int):
    """Some rows of a table, each put in order. j: [kind][the first row][numbers in a row]"""
    t = __load64(j)
    n = __load64(j + 16)
    by = n * _item(t)
    p = __load64(j + 8) + first * by
    if n < 2:
        return
    room = __c("malloc", _sort_room(t, n))
    if (t == I4 or t == U4 or t == F4) and n < FEW4 and count > 1:      # as keys all at once
        half = _half_room(n)
        if t == F4:
            __c("pk_q_keys_f4", p, n * count)
        elif t == U4:
            __c("pk_q_flip4", p, n * count)
        for r in range(count):
            if n <= 12:
                __c("pk_q_insert4", p + r * by, n)
            else:
                __c("pk_q_sort_i4", p + r * by, n, room, half)
        if t == F4:
            __c("pk_q_unkeys_f4", p, n * count)
        elif t == U4:
            __c("pk_q_flip4", p, n * count)
    else:
        for r in range(count):
            _row_in_order(t, p + r * by, n, room)
    __c("free", room)


def _in_order(t: int, p: int, n: int, rows: int):
    """Puts each of the rows of n numbers of kind t at p in order."""
    j = ST + S_SPAN
    __store64(j, t)
    __store64(j + 8, p)
    __store64(j + 16, n)
    if rows < 2 or rows * n < 2048:
        order_rows(j, 0, rows)
        return
    _helpers()
    each = 1024 // n + 1
    if rows > each * 64:
        each = rows // 64 + 1
    __c("pk_share", __job("order_rows"), j, rows, each)


def _places(table: int, n: int) -> bool:
    """Turns the counts of 256 bytes into where the first of each goes; False when all are the same."""
    total = 0
    for i in range(256):
        c = __load64(table + i * 8)
        if c == n:
            return False
        __store64(table + i * 8, total)
        total += c
    return True


def _keys_of(a: int, equal_zeros: int) -> int:
    """a's numbers, in row order, as 64-bit whole numbers that order the way they do: memory to be freed."""
    n = __load64(a + SIZE)
    p = __c("malloc", n * 8 + 64)
    t = __load64(a + TYPE)
    if _cls(t) == 3:
        _row_order(a, p, F8)
        __c("pk_fkeys", p, n, equal_zeros)
    elif t == U8:
        _row_order(a, p, U8)
        __c("pk_flip", p, n)
    else:
        _row_order(a, p, I8)
    return p


def b_sort(self: int, args: int, nargs: int) -> int:
    """sort(a): a new array, each row of a's last dimension in order. Any kind but complex."""
    a = __load64(args)
    t = __load64(a + TYPE)
    n = __load64(a + SHAPE + __load64(a + ND) * 8 - 8)
    size = __load64(a + SIZE)
    if size == 0:
        return cast(a, t)
    out = cast(a, t)
    _in_order(t, __load64(out + DATA), n, size // n)
    return out


def b_argsort(self: int, args: int, nargs: int) -> int:
    """argsort(a): where the numbers of each row of a's last dimension stood, in order; equal ones
    as they came."""
    a = __load64(args)
    n = __load64(a + SHAPE + __load64(a + ND) * 8 - 8)
    size = __load64(a + SIZE)
    out = _like(a, I8)
    if size == 0:
        return out
    rows = size // n
    flat = _in_row_order(a)
    j = ST + S_SPAN                     # (after that: a copy uses the same memory)
    __store64(j, flat)
    __store64(j + 8, out)
    if rows < 2 or size < 2048:
        place_rows(j, 0, rows)
    else:
        _helpers()
        each = 1024 // n + 1
        if rows > each * 64:
            each = rows // 64 + 1
        __c("pk_share", __job("place_rows"), j, rows, each)
    __c("Py_DecRef", flat)
    return out


def place_rows(j: int, first: int, count: int):
    """For argsort: some rows. j: [the array, in order][the array of places]"""
    a = __load64(j)
    out = __load64(j + 8)
    t = __load64(a + TYPE)
    item = __load64(a + ITEM)
    n = __load64(out + SHAPE + __load64(out + ND) * 8 - 8)
    few = n <= SMALL or n >= FEW8
    half = _half_room(n)
    room = __c("malloc", n * 16 + 2 * half + 256)
    for r in range(first, first + count):
        z = __load64(out + DATA) + r * n * 8
        p = __load64(a + DATA) + r * n * item
        # the keys: whole numbers of 64 bits that order as the numbers do, the two zeros alike
        if t == F8:
            __c("memcpy", room, p, n * 8)
            __c("pk_fkeys", room, n, 1)
        elif t == F4 or t == F2:
            __c("pk_cast", room, p, n, 8, item, t * 16 + F8)
            __c("pk_fkeys", room, n, 1)
        else:
            __c("pk_cast", room, p, n, 8, item, t * 16 + I8)
            if t == U8:
                __c("pk_flip", room, n)
        if few or not _placed_packed(z, room, n, room + n * 8, half):
            _placed_by_digits(z, room, n)
    __c("free", room)


def _placed_packed(z: int, keys: int, n: int, packed: int, half: int) -> bool:
    """Places in order by way of numbers that hold a key above its place. Where both do not fit in
    64 bits the lowest of the key are left out, and what that leaves undecided is settled after.
    False when too much is."""
    tmp = packed
    __store64(tmp, __load64(keys))
    __store64(tmp + 8, __load64(keys))
    __c("pk_go", __load64(__extern("pk_reds") + (3 * 16 + I8) * 8), tmp, keys, n, 8)
    __c("pk_go", __load64(__extern("pk_reds") + (4 * 16 + I8) * 8), tmp + 8, keys, n, 8)
    low = __load64(tmp)
    span = (__load64(tmp + 8) >> 1) - (low >> 1)        # half of how far apart they are: the whole may not fit
    place = 1
    while (1 << place) < n:
        place += 1
    drop = 0
    while (span >> (drop + 62 - place)) != 0:
        drop += 1
    __c("pk_q_pack", packed, keys, n, low, drop, place)
    __c("pk_q_sort_i8", packed, n, packed + n * 8 + 16, half)
    __c("pk_q_unpack", z, packed, n, place)
    return drop == 0 or __c("pk_q_settle", z, packed, n, keys, place) == 0


def _placed_by_digits(z: int, k: int, n: int):
    """Places in order: a few keys by insertion, many by their digits. The keys are lost."""
    __c("pk_q_count", z, n, 0, 1, 0, 8)
    if n <= SMALL:
        __c("pk_insert2", k, z, n)
        return
    counts = __c("calloc", 16384, 1)
    other = __c("malloc", n * 16)
    __c("pk_flip", k, n)
    __c("pk_counts", k, n, counts)
    sk = k
    si = z
    dk = other
    di = other + n * 8
    for d in range(8):
        if _places(counts + d * 2048, n):
            __c("pk_scatter2", dk, di, sk, si, n, counts + d * 2048, d * 8)
            v = sk
            sk = dk
            dk = v
            v = si
            si = di
            di = v
    if si != z:
        __c("memcpy", z, si, n * 8)
    __c("free", counts)
    __c("free", other)


def b_find(self: int, args: int, nargs: int) -> int:
    """find(a, v, after): where each number of v goes among those of a (one row, in order), before
    its equals or after them. Both are of one kind."""
    a = __load64(args)
    v = __load64(args + 8)
    return _found(a, v, _small(__load64(args + 16)))


def b_running(self: int, args: int, nargs: int) -> int:
    """running(op, a, axis, kind): the sums (op 0) or products (1) of each number of a with all before
    it along the dimension, worked out in that kind of number."""
    return _running(_small(__load64(args)), __load64(args + 8), _small(__load64(args + 16)), _small(__load64(args + 24)))


def _running(op: int, a: int, axis: int, t: int) -> int:
    out = cast(a, t)
    n = __load64(out + SHAPE + axis * 8)
    size = __load64(out + SIZE)
    if size == 0:
        return out
    step = __load64(out + STEP + axis * 8)
    item = __load64(out + ITEM)
    z = __load64(out + DATA)
    if step == item:
        run = __load64(__extern("pk_runs_of") + (op * 16 + t) * 8)
        for r in range(size // n):
            __c("pk_go", run, z + r * n * item, item, n)
        return out
    pair = __load64(__extern("pk_twos") + ((MUL if op == 1 else ADD) * 16 + t) * 8)
    width = step // item
    for r in range(size // (n * width)):
        p = z + r * n * step
        for i in range(1, n):
            __c("pk_go", pair, p + i * step, p + i * step - step, p + i * step, width, item, item)
    return out


def b_iota(self: int, args: int, nargs: int) -> int:
    """iota(start, step, n, kind): start, start + step ... for 64-bit whole numbers, as that kind."""
    return _iota(__c("PyLong_AsLongLong", __load64(args)), __c("PyLong_AsLongLong", __load64(args + 8)), _small(__load64(args + 16)), _small(__load64(args + 24)))


def function(code: int, python: int) -> int:
    """For Python: sort, as a function CPython calls directly; `python` does what it does not."""
    ml = __c("calloc", 1, 32)
    __store64(ml, __cstr("sort"))
    __store64(ml + 8, __fn("s_sort"))
    __store32(ml + 16, 130)             # METH_FASTCALL | METH_KEYWORDS
    return __c("PyCFunction_NewEx", ml, python, 0)


# ---- making and seeing arrays, called from Python without ctypes ---------------------------------

def _entry(seq: int, i: int) -> int:
    """Entry i of a tuple or list of whole numbers."""
    if __load64(seq + 8) == __extern("PyTuple_Type"):
        return __c("PyLong_AsSsize_t", __c("PyTuple_GetItem", seq, i))
    return __c("PyLong_AsSsize_t", __c("PyList_GetItem", seq, i))


def _entries(seq: int) -> int:
    return __c("PySequence_Size", seq)


def _too_many() -> int:
    __c("PyErr_SetString", __load64(__extern("PyExc_NotImplementedError")), __cstr("party.numpy does not have arrays of more than 8 dimensions"))
    return 0


def b_new(self: int, args: int, nargs: int) -> int:
    """new(shape, kind): an array, its numbers not yet set. new(shape, 14, bytes, dtype, objects): one of another dtype."""
    seq = __load64(args)
    nd = _entries(seq)
    if nd > MOST:
        return _too_many()
    shape = ST + S_OUT
    size = 1
    for d in range(nd):
        n = _entry(seq, d)
        if n < 0:
            if __c("PyErr_Occurred") == 0:
                __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("negative dimensions are not allowed"))
            return 0
        if n != 0 and size > MAXINT // 16 // n:
            __c("PyErr_SetString", __load64(__extern("PyExc_ValueError")), __cstr("array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size."))
            return 0
        size *= n
        __store64(shape + d * 8, n)
    if size > 1099511627776:
        __c("PyErr_SetString", __load64(__extern("PyExc_MemoryError")), __cstr("Unable to allocate that many numbers"))
        return 0
    if nargs > 2:
        return _new_wide(nd, shape, _small(__load64(args + 16)), __load64(args + 24), __load64(args + 32) == __extern("_Py_TrueStruct"))
    return _new(nd, shape, _small(__load64(args + 8)))


def b_adopt(self: int, args: int, nargs: int) -> int:
    """adopt(type, a): a window on all of a, or a scalar's number, as an instance of a type derived from its own."""
    tp = __load64(args)
    a = __load64(args + 8)
    o = __c("PyType_GenericAlloc", tp, 0)
    if o == 0:
        return 0
    if __c("PyType_IsSubtype", tp, __load64(ST + S_TYPE)) == 0:
        __store64(o + VALUE, __load64(a + VALUE))
        __store64(o + VALUE + 8, __load64(a + VALUE + 8))
        _fields(o, o + VALUE, 0, 0, 1, __load64(a + TYPE))
        __store64(o + FLAGS, 1)
        return o
    v = _of(_view(a, __load64(a + DATA)), a)
    for at in range(DATA, WEAK, 8):
        __store64(o + at, __load64(v + at))
    nd = __load64(a + ND)
    for d in range(nd):
        __store64(o + SHAPE + d * 8, __load64(a + SHAPE + d * 8))
        __store64(o + STEP + d * 8, __load64(a + STEP + d * 8))
    _finish(o, nd)
    # what the window held is the new object's: the window goes without letting go of it
    __store64(v + BLOCK, 0)
    __store64(v + BASE, 0)
    __c("Py_IncRef", __load64(v + DTYPE))
    __c("Py_DecRef", v)
    return o


def b_bare(self: int, args: int, nargs: int) -> int:
    """bare(a): an instance of a type derived from this file's as a plain array on the same memory, or a plain scalar."""
    a = __load64(args)
    if __c("PyType_IsSubtype", __load64(a + 8), __load64(ST + S_TYPE)) == 0:
        return _scalar_at(__load64(a + TYPE), __load64(a + DATA))
    o = _of(_view(a, __load64(a + DATA)), a)
    nd = __load64(a + ND)
    for d in range(nd):
        __store64(o + SHAPE + d * 8, __load64(a + SHAPE + d * 8))
        __store64(o + STEP + d * 8, __load64(a + STEP + d * 8))
    _finish(o, nd)
    return o


def b_window(self: int, args: int, nargs: int) -> int:
    """window(a, offset, shape, steps, kind): another window on a's memory. Nothing is checked. With kind 14 more
    arguments say what its elements are: (bytes, dtype, objects)."""
    a = __load64(args)
    seq = __load64(args + 16)
    steps = __load64(args + 24)
    t = _small(__load64(args + 32))
    nd = _entries(seq)
    if nd > MOST:
        return _too_many()
    o = _of(_view(a, __load64(a + DATA) + _small(__load64(args + 8))), a)
    if nargs > 5:
        _as_wide(o, _small(__load64(args + 40)), __load64(args + 48))
        __store64(o + FLAGS, (__load64(o + FLAGS) & 2) | (4 if __load64(args + 56) == __extern("_Py_TrueStruct") else 0))
    elif t != __load64(a + TYPE):
        __store64(o + FLAGS, __load64(o + FLAGS) & 2)
        __store64(o + TYPE, t)
        __store64(o + ITEM, _item(t))
        d = __load64(ST + S_DTYPES + t * 8)
        __c("Py_IncRef", d)
        __c("Py_DecRef", __load64(o + DTYPE))
        __store64(o + DTYPE, d)
    for d in range(nd):
        __store64(o + SHAPE + d * 8, _entry(seq, d))
        __store64(o + STEP + d * 8, _entry(steps, d))
    _finish(o, nd)
    return o


def b_reshape(self: int, args: int, nargs: int) -> int:
    """reshape(a, shape): a's numbers, which are in order, as another shape of the same size."""
    a = __load64(args)
    seq = __load64(args + 8)
    nd = _entries(seq)
    if nd > MOST:
        return _too_many()
    o = _of(_view(a, __load64(a + DATA)), a)
    for d in range(nd):
        __store64(o + SHAPE + d * 8, _entry(seq, d))
    _natural(o + STEP, nd, o + SHAPE, __load64(o + ITEM))
    __store64(o + ND, nd)
    __store64(o + SIZE, __load64(a + SIZE))
    __store64(o + FLAGS, __load64(o + FLAGS) | 1)
    return o


def b_transpose(self: int, args: int, nargs: int) -> int:
    """transpose(a, i, j): a with two of its dimensions changed over."""
    a = __load64(args)
    i = _small(__load64(args + 8)) * 8
    j = _small(__load64(args + 16)) * 8
    nd = __load64(a + ND)
    o = _of(_view(a, __load64(a + DATA)), a)
    for d in range(nd):
        __store64(o + SHAPE + d * 8, __load64(a + SHAPE + d * 8))
        __store64(o + STEP + d * 8, __load64(a + STEP + d * 8))
    n = __load64(o + SHAPE + i)
    __store64(o + SHAPE + i, __load64(o + SHAPE + j))
    __store64(o + SHAPE + j, n)
    n = __load64(o + STEP + i)
    __store64(o + STEP + i, __load64(o + STEP + j))
    __store64(o + STEP + j, n)
    _finish(o, nd)
    return o


def b_basic(self: int, args: int, nargs: int) -> int:
    """basic(a, index): the window a[index], also when nothing is left of the shape; None for an
    index that is more than whole numbers, slices, None and `...`, or that is wrong."""
    o = _basic(__load64(args), __load64(args + 8))
    if o == -1:
        return _nothing()
    return o


def b_cast(self: int, args: int, nargs: int) -> int:
    """cast(a, kind): a new array, in order."""
    return cast(__load64(args), _small(__load64(args + 8)))


def b_ordered(self: int, args: int, nargs: int) -> int:
    """ordered(a): a itself when its numbers are in order in memory, or a copy of it that is."""
    a = __load64(args)
    if (__load64(a + FLAGS) & 1) != 0 and __load64(a + 8) == __load64(ST + S_TYPE):
        __c("Py_IncRef", a)
        return a
    return cast(a, __load64(a + TYPE))


def _matmul(a: int, b: int) -> int:
    """The matrix product of two float or complex arrays of one kind and two or more dimensions: b a
    table, or tables for each of a's. 0 for anything else, or when Accelerate cannot take them as
    they lie."""
    t = __load64(a + TYPE)
    na = __load64(a + ND)
    nb = __load64(b + ND)
    if t < F4 or __load64(b + TYPE) != t or na < 2 or nb < 2 or __load64(a + SIZE) == 0 or __load64(b + SIZE) == 0:
        return 0
    m = __load64(a + SHAPE + na * 8 - 16)
    k = __load64(a + SHAPE + na * 8 - 8)
    n = __load64(b + SHAPE + nb * 8 - 8)
    if __load64(b + SHAPE + nb * 8 - 16) != k:
        return 0
    shape = ST + S_OUT
    if nb == 2 and na > 2:
        if __load64(a + FLAGS) != 1:
            return 0
        rows = __load64(a + SIZE) // k      # many tables times one: they are one long table
        flat = _view(a, __load64(a + DATA))
        __store64(flat + SHAPE, rows)
        __store64(flat + SHAPE + 8, k)
        __store64(flat + STEP, k * __load64(a + ITEM))
        __store64(flat + STEP + 8, __load64(a + ITEM))
        _finish(flat, 2)
        o = _matmul(flat, b)
        __c("Py_DecRef", flat)
        if o == 0:
            return 0
        for d in range(na - 1):
            __store64(o + SHAPE + d * 8, __load64(a + SHAPE + d * 8))
        __store64(o + SHAPE + na * 8 - 8, n)
        _natural(o + STEP, na, o + SHAPE, __load64(a + ITEM))
        _finish(o, na)
        return o
    if na != nb:
        return 0
    for d in range(na - 2):
        if __load64(a + SHAPE + d * 8) != __load64(b + SHAPE + d * 8):
            return 0
        __store64(shape + d * 8, __load64(a + SHAPE + d * 8))
    __store64(shape + na * 8 - 16, m)
    __store64(shape + na * 8 - 8, n)
    o = _new(na, shape, t)
    if products(o, a, b) != 0:
        __c("Py_DecRef", o)
        return 0
    return o


def _chains(a: int, b: int) -> int:
    """The products of small tables, two stacks of them, number by number in plain loops: what
    PyTorch does below 400 multiplications a table. 0 when it is not that."""
    t = __load64(a + TYPE)
    nd = __load64(a + ND)
    if nd != 3 or __load64(b + ND) != 3 or (t != F4 and t != F8) or __load64(b + TYPE) != t:
        return 0
    B = __load64(a + SHAPE)
    m = __load64(a + SHAPE + 8)
    k = __load64(a + SHAPE + 16)
    n = __load64(b + SHAPE + 16)
    if __load64(b + SHAPE) != B or __load64(b + SHAPE + 8) != k or m * n * k >= 400:
        return 0
    shape = ST + S_OUT
    __store64(shape, B)
    __store64(shape + 8, m)
    __store64(shape + 16, n)
    o = _new(3, shape, t)
    z = __load64(o + DATA)
    item = __load64(a + ITEM)
    chain = __extern("pk_chain_f4") if t == F4 else __extern("pk_chain_f8")
    for i in range(B):
        x = __load64(a + DATA) + i * __load64(a + STEP)
        y = __load64(b + DATA) + i * __load64(b + STEP)
        for r in range(m):
            for c in range(n):
                __c("pk_go", chain, z, x + r * __load64(a + STEP + 8), __load64(a + STEP + 16), y + c * __load64(b + STEP + 16), __load64(b + STEP + 8), k)
                z += item
    return o


def n_matmul(self: int, args: int, nargs: int) -> int:
    """matmul(a, b) the way PyTorch does it; None when it takes more thought."""
    o = _chains(__load64(args), __load64(args + 8))
    if o == 0:
        o = _matmul(__load64(args), __load64(args + 8))
    if o == 0:
        return _nothing()
    return o


def b_matmul(self: int, args: int, nargs: int) -> int:
    """matmul(a, b): the product, or None when it takes more thought than _matmul gives it."""
    o = _matmul(__load64(args), __load64(args + 8))
    if o == 0:
        return _nothing()
    return o


# A function of the module:  [count][type][how CPython calls it][the Python function][its attributes]
F_CALL = 16
F_PYTHON = 24
F_DICT = 32
FUNCTION = 40


def _foreign(o: int, inside: bool) -> bool:
    """Whether o may have its own version of NumPy's functions: it is of a class somebody wrote."""
    t = __load64(o + 8)
    if __load64(t + 48) == __load64(ST + S_DEALLOC):
        return False
    if (__load64(t + 168) & 512) == 0:          # a type of Python's own
        if not inside:
            return False
        n = 0
        if t == __extern("PyList_Type"):
            n = __c("PyList_Size", o)
        elif t == __extern("PyTuple_Type"):
            n = __c("PyTuple_Size", o)
        for i in range(n if n < 8 else 8):
            if _foreign(__c("PyList_GetItem", o, i) if t == __extern("PyList_Type") else __c("PyTuple_GetItem", o, i), False):
                return True
        return False
    return __load64(t + 256) != __load64(__load64(__load64(ST + S_DTYPES) + 8) + 256)       # a class of dtypes: they all have the same base


def fn_call(f: int, args: int, nargsf: int, kwnames: int) -> int:
    """A function of the module, called: straight on, unless an argument may have its own version of it."""
    nargs = nargsf & MAXINT
    n = nargs
    if kwnames != 0:
        n += __c("PyTuple_Size", kwnames)
    for i in range(n):
        if _foreign(__load64(args + i * 8), True):
            room = __c("malloc", (n + 1) * 8)
            __store64(room, f)
            __c("memcpy", room + 8, args, n * 8)
            out = __c("PyObject_Vectorcall", __load64(ST + S_DISPATCH), room, nargs + 1, kwnames)
            __c("free", room)
            return out
    return __c("PyObject_Vectorcall", __load64(f + F_PYTHON), args, nargs, kwnames)


def fn_get(f: int, o: int, kind: int) -> int:
    """As a method of a class."""
    if o == 0:
        __c("Py_IncRef", f)
        return f
    return __c("PyMethod_New", f, o)


def fn_dealloc(f: int):
    __c("Py_DecRef", __load64(f + F_PYTHON))
    __c("Py_DecRef", __load64(f + F_DICT))
    tp = __load64(f + 8)
    __c("PyObject_Free", f)
    __c("Py_DecRef", tp)


def fn_python(f: int, closure: int) -> int:
    p = __load64(f + F_PYTHON)
    __c("Py_IncRef", p)
    return p


def b_function(self: int, args: int, nargs: int) -> int:
    """function(python, attributes): the function of the module that `python` is the work of."""
    if __load64(ST + S_FUNCTION) == 0:
        members = __c("calloc", 3, 40)
        __store64(members, __cstr("__vectorcalloffset__"))
        __store32(members + 8, 19)
        __store64(members + 16, F_CALL)
        __store32(members + 24, 1)
        __store64(members + 40, __cstr("__dictoffset__"))
        __store32(members + 48, 19)
        __store64(members + 56, F_DICT)
        __store32(members + 64, 1)
        getters = __c("calloc", 2, 40)
        at = _getter(getters, __cstr("_implementation"), __fn("fn_python"), 0)
        slots = __c("calloc", 8, 16)
        at = _slot(slots, 52, __fn("fn_dealloc"))
        at = _slot(at, 72, members)
        at = _slot(at, 73, getters)
        at = _slot(at, 54, __fn("fn_get"))                  # Py_tp_descr_get
        at = _slot(at, 50, __extern("PyVectorcall_Call"))
        tp = _type(__cstr("party.numpy._ArrayFunctionDispatcher"), FUNCTION, 128 + 2048 + 131072, slots, 0)
        if tp == 0:
            return 0
        __store64(ST + S_FUNCTION, tp)
    f = __c("PyObject_Malloc", FUNCTION)
    __c("PyObject_Init", f, __load64(ST + S_FUNCTION))
    __store64(f + F_CALL, __fn("fn_call"))
    for i in range(2):
        __c("Py_IncRef", __load64(args + i * 8))
    __store64(f + F_PYTHON, __load64(args))
    __store64(f + F_DICT, __load64(args + 8))
    return f


def b_become(self: int, args: int, nargs: int) -> int:
    """become(a, b): a itself becomes a window on b's memory, with b's shape, steps and dtype."""
    a = __load64(args)
    w = __load64(args + 8)
    dt = __load64(a + DTYPE)
    b = __load64(a + BLOCK)
    base = __load64(a + BASE)
    if __load64(w + BLOCK) != b:
        new = __load64(w + BLOCK)
        if new != 0:
            __store64(new, __load64(new) + 1)
        __store64(a + BLOCK, new)
        if b != 0:
            _let_go(b)
    if __load64(w + BASE) != base and __load64(w + BASE) != a:
        new = __load64(w + BASE)
        if new != 0:
            __c("Py_IncRef", new)
        __store64(a + BASE, new)
        if base != 0:
            __c("Py_DecRef", base)
    __c("Py_IncRef", __load64(w + DTYPE))
    for at in [DATA, ND, SIZE, TYPE, FLAGS, DTYPE, ITEM]:
        __store64(a + at, __load64(w + at))
    for d in range(MOST):
        __store64(a + SHAPE + d * 8, __load64(w + SHAPE + d * 8))
        __store64(a + STEP + d * 8, __load64(w + STEP + d * 8))
    __c("Py_DecRef", dt)
    return _nothing()


def b_objects(self: int, args: int, nargs: int) -> int:
    """objects(a): the Python objects an array holds, in row order, as a list; None where nothing was put yet."""
    a = cast(__load64(args), WIDE)
    n = __load64(a + SIZE)
    p = __load64(a + DATA)
    out = __c("PyList_New", n)
    for i in range(n):
        x = __load64(p + i * 8)
        if x == 0:
            x = __extern("_Py_NoneStruct")
        __c("Py_IncRef", x)
        __c("PyList_SetItem", out, i, x)
    __c("Py_DecRef", a)
    return out


def b_put_objects(self: int, args: int, nargs: int) -> int:
    """put_objects(a, list): the objects of a list, one for each element in row order, into an array that holds objects."""
    a = __load64(args)
    row = __load64(args + 8)
    nd = __load64(a + ND)
    owned = _owned(a)
    cnt = __c("calloc", MOST, 8)
    p = __load64(a + DATA)
    for i in range(__load64(a + SIZE)):
        x = __c("PyList_GetItem", row, i)
        if x == 0:
            __c("free", cnt)
            return 0
        _put_object(p, x, owned)
        d = nd - 1
        while d >= 0:
            c = __load64(cnt + d * 8) + 1
            p += __load64(a + STEP + d * 8)
            if c < __load64(a + SHAPE + d * 8):
                __store64(cnt + d * 8, c)
                break
            p -= __load64(a + STEP + d * 8) * c
            __store64(cnt + d * 8, 0)
            d -= 1
    __c("free", cnt)
    return _nothing()


def builders() -> int:
    """For Python: the functions above, as a tuple of functions CPython calls directly."""
    t = __c("PyTuple_New", 19)
    at = _builtin(t, 0, __cstr("new"), __fn("b_new"))
    at = _builtin(t, at, __cstr("window"), __fn("b_window"))
    at = _builtin(t, at, __cstr("reshape"), __fn("b_reshape"))
    at = _builtin(t, at, __cstr("transpose"), __fn("b_transpose"))
    at = _builtin(t, at, __cstr("basic"), __fn("b_basic"))
    at = _builtin(t, at, __cstr("cast"), __fn("b_cast"))
    at = _builtin(t, at, __cstr("ordered"), __fn("b_ordered"))
    at = _builtin(t, at, __cstr("matmul"), __fn("b_matmul"))
    at = _builtin(t, at, __cstr("sort"), __fn("b_sort"))
    at = _builtin(t, at, __cstr("argsort"), __fn("b_argsort"))
    at = _builtin(t, at, __cstr("find"), __fn("b_find"))
    at = _builtin(t, at, __cstr("running"), __fn("b_running"))
    at = _builtin(t, at, __cstr("iota"), __fn("b_iota"))
    at = _builtin(t, at, __cstr("adopt"), __fn("b_adopt"))
    at = _builtin(t, at, __cstr("bare"), __fn("b_bare"))
    at = _builtin(t, at, __cstr("function"), __fn("b_function"))
    at = _builtin(t, at, __cstr("objects"), __fn("b_objects"))
    at = _builtin(t, at, __cstr("put_objects"), __fn("b_put_objects"))
    at = _builtin(t, at, __cstr("become"), __fn("b_become"))
    return t


# ---- methods and functions without any Python in between ---------------------------------------
# What is asked for most: a.max(), a.astype(t), np.where(m, a, b), np.zeros(n) ... Each looks at
# what it was given, does the plain cases (arrays, whole numbers, Python numbers), and hands
# anything else, errors included, to the Python function that does all of it: of the same name in
# _Methods for a method, and for a function the one it was made with (see native()).

def _array(o: int) -> bool:
    """An array of this file's numbers."""
    return __load64(o + 8) == __load64(ST + S_TYPE) and __load64(o + TYPE) != WIDE


def _rather(name: int, a: int, args: int, nargs: int, kwnames: int) -> int:
    """The method of this name, in Python."""
    s = __c("PyUnicode_InternFromString", name)
    out = _slow_method(s, a, args, nargs, kwnames)
    __c("Py_DecRef", s)
    return out


def _kind_named(o: int) -> int:
    """The kind of number a dtype object, a name or a type stands for; -1 for what Python has to look at."""
    st = ST
    for t in range(14):
        if __load64(st + S_DTYPES + t * 8) == o:
            return t
    tp = __load64(o + 8)
    if tp != __extern("PyUnicode_Type") and tp != __extern("PyType_Type"):
        return -1
    d = __c("PyDict_GetItem", __load64(st + S_SPECS), o)
    if d == 0:
        return -1
    for t in range(14):
        if __load64(st + S_DTYPES + t * 8) == d:
            return t
    return -1


ALONG_ALL = -1
ALONG_OTHER = -2


def _asked(a: int, args: int, nargs: int, kwnames: int) -> int:
    """Which axis a reduction was asked for: the axis, ALONG_ALL, or ALONG_OTHER for what Python
    sorts out. keepdims goes to S_KEEP."""
    st = ST
    __store64(st + S_KEEP, 0)
    axis = 0
    if nargs == 1:
        axis = __load64(args)
    elif nargs != 0:
        return ALONG_OTHER
    if kwnames != 0:
        for i in range(__c("PyTuple_Size", kwnames)):
            name = __c("PyTuple_GetItem", kwnames, i)
            value = __load64(args + (nargs + i) * 8)
            if name == __load64(st + S_NAME_AXIS) and axis == 0:
                axis = value
            elif name == __load64(st + S_NAME_KEEPDIMS):
                if value == __extern("_Py_TrueStruct"):
                    __store64(st + S_KEEP, 1)
                elif value != __extern("_Py_FalseStruct"):
                    return ALONG_OTHER
            else:
                return ALONG_OTHER
    if axis == 0 or axis == __extern("_Py_NoneStruct"):
        return ALONG_ALL
    if __load64(axis + 8) != __extern("PyLong_Type"):
        return ALONG_OTHER
    d = __c("PyLong_AsSsize_t", axis)
    nd = __load64(a + ND)
    if d < 0:
        d += nd
    if d < 0 or d >= nd:
        __c("PyErr_Clear")
        return ALONG_OTHER
    return d


def _reduced(op: int, a: int, args: int, nargs: int, kwnames: int) -> int:
    """sum, prod, min, max, any and all; 0 for what Python does."""
    if not _array(a):
        return 0
    t = __load64(a + TYPE)
    if (op == 3 or op == 4) and (__load64(a + SIZE) == 0 or t >= C8):
        return 0
    axis = _asked(a, args, nargs, kwnames)
    if axis == ALONG_OTHER:
        return 0
    mask = (1 << __load64(a + ND)) - 1
    if axis != ALONG_ALL:
        mask = 1 << axis
    __c("pk_fp_open")
    out = reduce(op, a, mask, __load64(ST + S_KEEP), -1)
    return _checked(out, 301) if op <= 2 else out


def m_prod(a: int, args: int, nargs: int, kwnames: int) -> int:
    out = _reduced(2, a, args, nargs, kwnames)
    return out if out != 0 else _rather(__cstr("prod"), a, args, nargs, kwnames)


def m_min(a: int, args: int, nargs: int, kwnames: int) -> int:
    out = _reduced(3, a, args, nargs, kwnames)
    return out if out != 0 else _rather(__cstr("min"), a, args, nargs, kwnames)


def m_max(a: int, args: int, nargs: int, kwnames: int) -> int:
    out = _reduced(4, a, args, nargs, kwnames)
    return out if out != 0 else _rather(__cstr("max"), a, args, nargs, kwnames)


def m_any(a: int, args: int, nargs: int, kwnames: int) -> int:
    out = _reduced(6, a, args, nargs, kwnames)
    return out if out != 0 else _rather(__cstr("any"), a, args, nargs, kwnames)


def m_all(a: int, args: int, nargs: int, kwnames: int) -> int:
    out = _reduced(7, a, args, nargs, kwnames)
    return out if out != 0 else _rather(__cstr("all"), a, args, nargs, kwnames)


def _placed(op: int, a: int, args: int, nargs: int, kwnames: int) -> int:
    """argmin (8) and argmax (9); 0 for what Python does."""
    if not _array(a) or __load64(a + SIZE) == 0 or __load64(a + TYPE) >= C8:
        return 0
    axis = _asked(a, args, nargs, kwnames)
    if axis == ALONG_OTHER or __load64(ST + S_KEEP) != 0:
        return 0
    return argreduce(op, a, axis)


def m_argmin(a: int, args: int, nargs: int, kwnames: int) -> int:
    out = _placed(8, a, args, nargs, kwnames)
    return out if out != 0 else _rather(__cstr("argmin"), a, args, nargs, kwnames)


def m_argmax(a: int, args: int, nargs: int, kwnames: int) -> int:
    out = _placed(9, a, args, nargs, kwnames)
    return out if out != 0 else _rather(__cstr("argmax"), a, args, nargs, kwnames)


def _over(t: int, n: int, out: int):
    """Every number of out, floats of kind t, divided by n as float64."""
    if t == F4:
        __call("pk_q_over_f4", 1, 0, n * 1.0, __load64(out + DATA), __load64(out + SIZE))
    else:
        __call("pk_q_over_f8", 1, 0, n * 1.0, __load64(out + DATA), __load64(out + SIZE))


def _mean(a: int, axis: int, keep: int) -> int:
    """The mean of whole numbers, float32 or float64, worked out as NumPy does: the sum, divided as
    float64 by how many there are. 0 for what Python does."""
    t = __load64(a + TYPE)
    if t == F2 or t >= C8:
        return 0
    n = __load64(a + SIZE)
    mask = (1 << __load64(a + ND)) - 1
    if axis != ALONG_ALL:
        n = __load64(a + SHAPE + axis * 8)
        mask = 1 << axis
    if n == 0:
        return 0
    lt = t if t == F4 else F8
    out = reduce(1, a, mask, keep, lt)
    if out != 0:
        _over(lt, n, out)
    return out


def _spread_of(a: int, axis: int, keep: int, root: bool) -> int:
    """var, and std with `root`: for float32 and float64 in order, all of it or along an axis of a
    table. The squares of the distances from the mean are added up in the order NumPy adds them.
    0 for what Python does."""
    t = __load64(a + TYPE)
    nd = __load64(a + ND)
    size = __load64(a + SIZE)
    if t == F2 or t >= C8 or size == 0 or (axis != ALONG_ALL and nd > 2) or __load64(a + FLAGS) != 1:
        return 0
    if t < F4:
        wide = cast(a, F8)
        out = _spread_of(wide, axis, keep, root)
        __c("Py_DecRef", wide)
        return out
    if axis != ALONG_ALL and nd == 1:
        axis = ALONG_ALL
    mean = _mean(a, axis, 1)
    if mean == 0:
        return 0
    item = __load64(a + ITEM)
    x = __load64(a + DATA)
    f4 = t == F4
    if axis == 0 and __load64(a + SHAPE + 8) == 1:      # one column: added up as a row is
        shape = ST + S_OUT
        __store64(shape, 1)
        __store64(shape + 8, 1)
        out = _new(2 if keep != 0 else 1, shape, t)
        _sum_apart(t, __load64(out + DATA), x, size, __load64(mean + DATA))
        count = size
    elif axis == 0:                     # row after row into the sums of the columns
        rows = __load64(a + SHAPE)
        n = __load64(a + SHAPE + 8)
        shape = ST + S_OUT
        __store64(shape, 1)
        __store64(shape + 8, n)
        out = _new(2, shape, t) if keep != 0 else _vector(n, t)
        z = __load64(out + DATA)
        __c("memset", z, 0, n * item)
        fn = __extern("pk_q_apart_add_f4") if f4 else __extern("pk_q_apart_add_f8")
        for r in range(rows):
            __c("pk_go", fn, z, x + r * n * item, __load64(mean + DATA), n)
        count = rows
    else:
        rows = 1
        n = size
        if axis == 1:
            rows = __load64(a + SHAPE)
            n = __load64(a + SHAPE + 8)
            shape = ST + S_OUT
            __store64(shape, rows)
            __store64(shape + 8, 1)
            out = _new(2 if keep != 0 else 1, shape, t)
        elif keep != 0:
            out = _like(mean, t)
        else:
            out = _scalar(t)
        z = __load64(out + DATA)
        m = __load64(mean + DATA)
        for r in range(rows):
            _sum_apart(t, z + r * item, x + r * n * item, n, m + r * item)
        count = n
    __c("Py_DecRef", mean)
    _over(t, count, out)
    if root:
        loop = __load64(__extern("pk_ones") + (SQRT * 16 + t) * 8)
        __c("pk_go", loop, __load64(out + DATA), __load64(out + DATA), __load64(out + SIZE), item)
    return out


def _spread_told(out: int) -> int:
    """What the processor noted, under the names NumPy has for the steps."""
    f = __c("pk_fp_take")
    if f & 1:
        __store64(__extern("pk_fp_shared"), 1)
        if _noted(SUB) < 0:
            __c("Py_DecRef", out)
            return 0
    if f & 4:
        __store64(__extern("pk_fp_shared"), 4)
        if _noted(SQUARE + 100) < 0:
            __c("Py_DecRef", out)
            return 0
    return out


def m_std(a: int, args: int, nargs: int, kwnames: int) -> int:
    if _array(a):
        axis = _asked(a, args, nargs, kwnames)
        if axis != ALONG_OTHER:
            __c("pk_fp_open")
            out = _spread_of(a, axis, __load64(ST + S_KEEP), True)
            if out != 0:
                return _spread_told(out)
    return _rather(__cstr("std"), a, args, nargs, kwnames)


def m_var(a: int, args: int, nargs: int, kwnames: int) -> int:
    if _array(a):
        axis = _asked(a, args, nargs, kwnames)
        if axis != ALONG_OTHER:
            __c("pk_fp_open")
            out = _spread_of(a, axis, __load64(ST + S_KEEP), False)
            if out != 0:
                return _spread_told(out)
    return _rather(__cstr("var"), a, args, nargs, kwnames)


# The sum of a long row of floats is the sum of its two halves, each a sum of two halves ... down
# to blocks of 128. Here the halves are taken apart down to pieces that fit the nearest memory,
# each piece is added up by itself (on any core, from numbers cast or squared on the way), and the
# sums are put together in the same order: the last bit is the same.

LEAF = 8192             # numbers in a piece, at most
L_FROM = 0              # a piece: where it starts, how many numbers, its sum
L_MANY = 8
L_SUM = 16
L_SIZE = 24


def _leaves_of(at: int, p: int, n: int, item: int) -> int:
    """Writes the pieces of n numbers at p, in order, and gives where the next one goes."""
    if n <= LEAF:
        __store64(at + L_FROM, p)
        __store64(at + L_MANY, n)
        return at + L_SIZE
    half = n // 2 // 8 * 8
    at = _leaves_of(at, p, half, item)
    return _leaves_of(at, p + half * item, n - half, item)


def _joined(at: int, n: int, add: int) -> int:
    """Adds up the sums of those pieces the way they were taken apart; the sum is left in the first."""
    if n <= LEAF:
        return at + L_SIZE
    half = n // 2 // 8 * 8
    second = _joined(at, half, add)
    end = _joined(second, n - half, add)
    __c("pk_go", add, at + L_SUM, at + L_SUM, second + L_SUM, 1, 0, 0)
    return end


def leaf_sums(j: int, first: int, count: int):
    """Adds up some pieces. j: [the pieces][sum loop][bytes of one][cast, or 0][distance loop, or 0]
    [-> the mean][bytes of one in the sum]; with a cast or a distance the numbers pass through memory of the thread's own."""
    loop = __load64(j + 8)
    item = __load64(j + 16)
    change = __load64(j + 24)
    apart = __load64(j + 32)
    for i in range(first, first + count):
        at = __load64(j) + i * L_SIZE
        __store64(at + L_SUM, 0)
        if change != 0 or apart != 0:
            __c("pk_q_leaf", loop, at + L_SUM, __load64(at + L_FROM), __load64(at + L_MANY), change if change != 0 else apart, __load64(j + 40), item, __load64(j + 48))
        else:
            __c("pk_go", loop, at + L_SUM, __load64(at + L_FROM), __load64(at + L_MANY), item)


def _sum_long(t: int, z: int, p: int, n: int, item: int, change: int, apart: int, mean: int):
    """z = the sum of the n numbers at p, `item` bytes from one to the next, in kind t. With a cast NumPy takes LEAF
    numbers at a time, and adds up those sums one after the other."""
    j = __c("malloc", 56 + (n // (LEAF // 4) + 2) * L_SIZE)
    leaves = j + 56
    count = 0
    in_turn = change != 0
    if change == 0 and apart == 0 and item != _item(t):
        change = _cast_fn(t, t)
        count = (_leaves_of(leaves, p, n, item) - leaves) // L_SIZE
    elif change != 0:
        count = (n + LEAF - 1) // LEAF
        for i in range(count):
            __store64(leaves + i * L_SIZE + L_FROM, p + i * LEAF * item)
            __store64(leaves + i * L_SIZE + L_MANY, LEAF if i < count - 1 else n - i * LEAF)
    else:
        count = (_leaves_of(leaves, p, n, item) - leaves) // L_SIZE
    __store64(j, leaves)
    __store64(j + 8, __load64(__extern("pk_reds") + (16 + t) * 8))
    __store64(j + 16, item)
    __store64(j + 24, change)
    __store64(j + 32, apart)
    __store64(j + 40, mean)
    __store64(j + 48, _item(t))
    if n < 32768:
        leaf_sums(j, 0, count)
    else:
        _helpers()
        __c("pk_share", __job("leaf_sums"), j, count, count // 32 + 1)
    add = __load64(__extern("pk_twos") + (16 + t) * 8)
    if in_turn:
        for i in range(1, count):
            __c("pk_go", add, leaves + L_SUM, leaves + L_SUM, leaves + i * L_SIZE + L_SUM, 1, 0, 0)
    else:
        _joined(leaves, n, add)
    __c("memcpy", z, leaves + L_SUM, _item(t))
    __c("free", j)


def _sum_apart(t: int, z: int, p: int, n: int, mean: int):
    """z = the sum of the squares of the distances of the n floats at p from the mean."""
    _sum_long(t, z, p, n, _item(t), 0, __extern("pk_q_apart_f4") if t == F4 else __extern("pk_q_apart_f8"), mean)


def m_astype(a: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 1 and kwnames == 0 and _array(a):
        t = _kind_named(__load64(args))
        if t >= 0 and (t >= C8 or __load64(a + TYPE) < C8) and _lies_by_columns(a) == 0:
            __c("pk_fp_open")
            return _checked(cast(a, t), 300)
    return _rather(__cstr("astype"), a, args, nargs, kwnames)


def m_copy(a: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 0 and kwnames == 0 and _array(a):
        return cast(a, __load64(a + TYPE))
    return _rather(__cstr("copy"), a, args, nargs, kwnames)


def _in_row_order(a: int) -> int:
    """a itself, or a copy of it whose numbers are in order."""
    if __load64(a + FLAGS) & 1 != 0:
        __c("Py_IncRef", a)
        return a
    return cast(a, __load64(a + TYPE))


def _reshaped(a: int, nd: int, shape: int) -> int:
    """a's numbers in another shape of the same size (the shape is checked)."""
    o = 0
    if __load64(a + FLAGS) & 1:
        o = _of(_view(a, __load64(a + DATA)), a)
    else:
        src = _in_row_order(a)
        o = _view(src, __load64(src + DATA))
        __c("Py_DecRef", src)
    for d in range(nd):
        __store64(o + SHAPE + d * 8, __load64(shape + d * 8))
    _natural(o + STEP, nd, shape, __load64(o + ITEM))
    __store64(o + ND, nd)
    __store64(o + SIZE, __load64(a + SIZE))
    __store64(o + FLAGS, __load64(o + FLAGS) | 1)
    return o


def _shape_given(args: int, nargs: int, shape: int) -> int:
    """Whole numbers, or one tuple or list of them, as a shape: how many dimensions; -1 for anything else."""
    count = nargs
    seq = 0
    long_t = __extern("PyLong_Type")
    if nargs == 1:
        tp = __load64(__load64(args) + 8)
        if tp == __extern("PyTuple_Type") or tp == __extern("PyList_Type"):
            seq = __load64(args)
            count = __load64(seq + 16)
    if count > MOST:
        return -1
    for d in range(count):
        o = 0
        if seq == 0:
            o = __load64(args + d * 8)
        elif __load64(seq + 8) == __extern("PyTuple_Type"):
            o = __load64(seq + __load64(ST + S_ENTRIES) + d * 8)
        else:
            o = __c("PyList_GetItem", seq, d)
        if __load64(o + 8) != long_t:
            return -1
        n = __c("PyLong_AsSsize_t", o)
        if n == -1 and __c("PyErr_Occurred") != 0:
            __c("PyErr_Clear")
            return -1
        __store64(shape + d * 8, n)
    return count


def m_reshape(a: int, args: int, nargs: int, kwnames: int) -> int:
    if kwnames == 0 and nargs > 0 and _array(a):
        shape = ST + S_OUT
        nd = _shape_given(args, nargs, shape)
        known = 1
        open_ = -1
        for d in range(nd):
            n = __load64(shape + d * 8)
            if n == -1 and open_ < 0:
                open_ = d
            elif n < 0 or n > 1099511627776:
                nd = -1
                break
            else:
                known *= n
        size = __load64(a + SIZE)
        if nd >= 0 and open_ >= 0:
            if known == 0 or size % known != 0:
                nd = -1
            else:
                __store64(shape + open_ * 8, size // known)
                known = size
        if nd >= 0 and known == size:
            if (__load64(a + FLAGS) & 1) == 0 and size > 0 and _steps_for(a, nd, shape):
                o = _of(_view(a, __load64(a + DATA)), a)
                for d in range(nd):
                    __store64(o + SHAPE + d * 8, __load64(shape + d * 8))
                    __store64(o + STEP + d * 8, __load64(ST + S_ZS + d * 8))
                _finish(o, nd)
                return o
            return _reshaped(a, nd, shape)
    return _rather(__cstr("reshape"), a, args, nargs, kwnames)


def _steps_for(a: int, nd: int, shape: int) -> bool:
    """The steps (S_ZS) with which a's memory, not in order, has another shape of the same size; False when it cannot be seen so."""
    to = ST + S_ZS
    dims = ST + S_XS
    steps = ST + S_YS
    old = 0
    for d in range(__load64(a + ND)):               # dimensions of one do not matter
        if __load64(a + SHAPE + d * 8) != 1:
            __store64(dims + old * 8, __load64(a + SHAPE + d * 8))
            __store64(steps + old * 8, __load64(a + STEP + d * 8))
            old += 1
    i = 0
    j = 0
    while i < old:
        have = __load64(dims + i * 8)
        want = __load64(shape + j * 8)
        i_end = i + 1
        j_end = j + 1
        while have != want:                         # the dimensions on both sides that hold as many numbers
            if want < have:
                want *= __load64(shape + j_end * 8)
                j_end += 1
            else:
                have *= __load64(dims + i_end * 8)
                i_end += 1
        for k in range(i, i_end - 1):
            if __load64(steps + k * 8) != __load64(dims + k * 8 + 8) * __load64(steps + k * 8 + 8):
                return False
        step = __load64(steps + i_end * 8 - 8)
        for k in range(j_end - 1, j - 1, -1):
            __store64(to + k * 8, step)
            step *= __load64(shape + k * 8)
        i = i_end
        j = j_end
    while j < nd:                                   # only dimensions of one are left
        __store64(to + j * 8, __load64(to + j * 8 - 8) if j > 0 else __load64(a + ITEM))
        j += 1
    return True


def m_ravel(a: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 0 and kwnames == 0 and _array(a):
        shape = ST + S_OUT
        __store64(shape, __load64(a + SIZE))
        return _reshaped(a, 1, shape)
    return _rather(__cstr("ravel"), a, args, nargs, kwnames)


def m_flatten(a: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 0 and kwnames == 0 and _array(a):
        out = cast(a, __load64(a + TYPE))
        n = __load64(out + SIZE)
        __store64(out + ND, 1)
        __store64(out + SHAPE, n)
        __store64(out + STEP, __load64(out + ITEM))
        return out
    return _rather(__cstr("flatten"), a, args, nargs, kwnames)


def m_transpose(a: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 0 and kwnames == 0 and _array(a):
        return get_T(a, 0)
    return _rather(__cstr("transpose"), a, args, nargs, kwnames)


def _clamped(a: int, low: int, high: int) -> int:
    """clip for an array in order and two Python numbers its kind can say. -1 with an error raised, 0 for
    anything else."""
    t = __load64(a + TYPE)
    kl = _kind(low)
    kh = _kind(high)
    if t >= C8 or t == F2 or t == B1 or __load64(a + FLAGS) & 1 == 0 or kl < 2 or kl > 3 or kh < 2 or kh > 3 or _weak(kl, t) != t or _weak(kh, t) != t:
        return 0
    at = ST + S_NUM2
    if _python_number(low, kl, t, at) < 0 or _python_number(high, kh, t, at + 16) < 0:
        return -1
    out = _like(a, t)
    item = __load64(a + ITEM)
    _job(__load64(__extern("pk_q_clamps") + t * 8), 2)
    _arg(0, __load64(out + DATA), item)
    _arg(1, __load64(a + DATA), item)
    _arg(3, at, 0)
    _arg(4, at + 16, 0)
    _run_pieces(__load64(a + SIZE), item)
    return out


def m_clip(a: int, args: int, nargs: int, kwnames: int) -> int:
    """clip(low, high): the larger of each number and low, then the smaller of that and high."""
    if nargs == 2 and kwnames == 0 and _array(a):
        low = __load64(args)
        high = __load64(args + 8)
        out = _clamped(a, low, high)
        if out != 0:
            return out if out > 0 else 0
        if _kind(low) != 0 and _kind(high) != 0 and __load64(a + TYPE) < C8:
            first = _any2(MAXIMUM, a, low, False, False)
            if first == 0:
                return 0
            if first != -1:
                # the second may be written over the first when it is of the same kind and shape
                kh = _kind(high)
                over = kh != 1 and _array(first) and _promote(__load64(first + TYPE), _weak(kh, __load64(first + TYPE))) == __load64(first + TYPE)
                out = _any2(MINIMUM, first, high, over, False)
                __c("Py_DecRef", first)
                if out != -1:
                    return out
    return _rather(__cstr("clip"), a, args, nargs, kwnames)


def _run_of(op: int, a: int, axis: int) -> int:
    """cumsum (op 0) and cumprod (1) in NumPy's own choice of kind; 0 for what Python does."""
    t = __load64(a + TYPE)
    c = _cls(t)
    to = t
    if c == 0 or (c == 1 and t < I8):
        to = I8
    elif c == 2 and t < U8:
        to = U8
    nd = __load64(a + ND)
    n = __load64(a + SIZE)
    if axis == ALONG_ALL and nd != 1:
        flat = _in_row_order(a)
        row = _view(flat, __load64(flat + DATA))
        __c("Py_DecRef", flat)
        __store64(row + SHAPE, n)
        __store64(row + STEP, __load64(row + ITEM))
        _finish(row, 1)
        out = _run_of(op, row, ALONG_ALL)
        __c("Py_DecRef", row)
        return out
    if axis == ALONG_ALL:
        axis = 0
    if op == 0 and axis == nd - 1 and __load64(a + FLAGS) == 1 and n > 0:
        fn = __load64(__extern("pk_q_sums_of") + t * 8)
        if fn != 0:                     # from a straight into the answer
            out = _like(a, to)
            width = __load64(a + SHAPE + axis * 8)
            for r in range(n // width):
                __c("pk_go", fn, __load64(out + DATA) + r * width * __load64(out + ITEM), __load64(a + DATA) + r * width * __load64(a + ITEM), width)
            return out
    return _running(op, a, axis, to)


def m_cumsum(a: int, args: int, nargs: int, kwnames: int) -> int:
    if _array(a) and _lies_by_columns(a) == 0:
        axis = _asked(a, args, nargs, kwnames)
        if axis != ALONG_OTHER and __load64(ST + S_KEEP) == 0:
            return _run_of(0, a, axis)
    return _rather(__cstr("cumsum"), a, args, nargs, kwnames)


def m_cumprod(a: int, args: int, nargs: int, kwnames: int) -> int:
    if _array(a) and _lies_by_columns(a) == 0:
        axis = _asked(a, args, nargs, kwnames)
        if axis != ALONG_OTHER and __load64(ST + S_KEEP) == 0:
            return _run_of(1, a, axis)
    return _rather(__cstr("cumprod"), a, args, nargs, kwnames)


def m_argsort(a: int, args: int, nargs: int, kwnames: int) -> int:
    if _array(a) and __load64(a + TYPE) < C8 and __load64(a + ND) > 0:
        if (nargs == 0 and kwnames == 0) or _asked(a, args, nargs, kwnames) == __load64(a + ND) - 1:
            tmp = ST + S_ONE_ARG
            __store64(tmp, a)
            return b_argsort(0, tmp, 1)
        if __load64(a + ND) == 2 and _asked(a, args, nargs, kwnames) == 0 and __load64(ST + S_KEEP) == 0:
            turned = get_T(a, 0)
            tmp = ST + S_ONE_ARG
            __store64(tmp, turned)
            places = b_argsort(0, tmp, 1)
            __c("Py_DecRef", turned)
            turned = get_T(places, 0)
            __c("Py_DecRef", places)
            out = cast(turned, I8)
            __c("Py_DecRef", turned)
            return out
    return _rather(__cstr("argsort"), a, args, nargs, kwnames)


# ---- functions ---------------------------------------------------------------------------------
# `python` is the function that does what these do not.

def _python(python: int, args: int, nargs: int, kwnames: int) -> int:
    return __c("PyObject_Vectorcall", python, args, nargs, kwnames)


def _of_method(method: int, python: int, args: int, nargs: int, kwnames: int) -> int:
    """np.sum(a, ...) as a.sum(...), when a is an array."""
    if nargs > 0 and _array(__load64(args)):
        return __c("pk_go", method, __load64(args), args + 8, nargs - 1, kwnames)
    return _python(python, args, nargs, kwnames)


def f_sum(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_sum"), python, args, nargs, kwnames)


def f_mean(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_mean"), python, args, nargs, kwnames)


def f_prod(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_prod"), python, args, nargs, kwnames)


def f_min(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_min"), python, args, nargs, kwnames)


def f_max(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_max"), python, args, nargs, kwnames)


def f_any(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_any"), python, args, nargs, kwnames)


def f_all(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_all"), python, args, nargs, kwnames)


def f_argmin(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_argmin"), python, args, nargs, kwnames)


def f_argmax(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_argmax"), python, args, nargs, kwnames)


def f_std(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_std"), python, args, nargs, kwnames)


def f_var(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_var"), python, args, nargs, kwnames)


def f_cumsum(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_cumsum"), python, args, nargs, kwnames)


def f_cumprod(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_cumprod"), python, args, nargs, kwnames)


def f_argsort(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_argsort"), python, args, nargs, kwnames)


def f_reshape(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 2:
        return _of_method(__fn("m_reshape"), python, args, nargs, kwnames)
    return _python(python, args, nargs, kwnames)


def f_ravel(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _of_method(__fn("m_ravel"), python, args, nargs, kwnames)


def f_copy(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs > 0 and _array(__load64(args)) and __load64(__load64(args) + FLAGS) & 1 == 0:
        return _python(python, args, nargs, kwnames)
    return _of_method(__fn("m_copy"), python, args, nargs, kwnames)


def f_transpose(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 1 and kwnames == 0:
        return _of_method(__fn("m_transpose"), python, args, nargs, kwnames)
    return _python(python, args, nargs, kwnames)


def f_clip(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 3 and kwnames == 0:
        return _of_method(__fn("m_clip"), python, args, nargs, kwnames)
    return _python(python, args, nargs, kwnames)


def _kind_asked(args: int, nargs: int, kwnames: int, place: int, usual: int) -> int:
    """The kind a function that makes an array was asked for: argument `place`, or dtype=; -1 for
    what Python sorts out."""
    if kwnames != 0:
        if nargs != place or __c("PyTuple_Size", kwnames) != 1 or __c("PyTuple_GetItem", kwnames, 0) != __load64(ST + S_NAME_DTYPE):
            return -1
    elif nargs == place:
        return usual
    elif nargs != place + 1:
        return -1
    given = __load64(args + place * 8)
    if given == __extern("_Py_NoneStruct"):
        return usual
    return _kind_named(given)


def _made(args: int, t: int) -> int:
    """A new array of the shape in the first argument; 0 for what Python does."""
    shape = ST + S_OUT
    nd = _shape_given(args, 1, shape)
    if t < 0 or nd < 0:
        return 0
    size = 1
    for d in range(nd):
        n = __load64(shape + d * 8)
        if n < 0 or n > 1099511627776:
            return 0
        size *= n
        if size > 1099511627776:
            return 0
    return _new(nd, shape, t)


def _clear(p: int, n: int):
    """n bytes of zeros."""
    if n < 1048576:
        __c("memset", p, 0, n)
        return
    _job(__extern("pk_q_clear"), 1)
    _arg(0, p, 1)
    _helpers()
    __c("pk_share", __extern("pk_job"), ST + S_JOB, n, 262144)


def f_zeros(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs > 0:
        out = _made(args, _kind_asked(args, nargs, kwnames, 1, F8))
        if out != 0:
            _clear(__load64(out + DATA), __load64(out + SIZE) * __load64(out + ITEM))
            return out
    return _python(python, args, nargs, kwnames)


def f_empty(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs > 0:
        out = _made(args, _kind_asked(args, nargs, kwnames, 1, F8))
        if out != 0:
            return out
    return _python(python, args, nargs, kwnames)


def _fill_one(out: int, at: int):
    """The number at `at`, of out's kind, into every place of out, which is in order."""
    t = __load64(out + TYPE)
    step = ST + S_XS
    to = ST + S_ZS
    __store64(step, 0)
    __store64(to, __load64(out + ITEM))
    count = ST + S_OUT
    __store64(count, __load64(out + SIZE))
    _nd(0, _cast_fn(t, t), 1, count, __load64(out + DATA), to, at, step, 0, 0)


def f_ones(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs > 0:
        out = _made(args, _kind_asked(args, nargs, kwnames, 1, F8))
        if out != 0:
            at = ST + S_NUM2
            __store64(at + 16, 1)
            __c("pk_cast", at, at + 16, 1, 0, 0, I8 * 16 + __load64(out + TYPE))
            _fill_one(out, at)
            return out
    return _python(python, args, nargs, kwnames)


def f_full(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs > 1:
        k = _kind(__load64(args + 8))
        usual = -1
        if k == 2:
            usual = I8
        elif k == 3:
            usual = F8
        elif k == 5:
            usual = B1
        t = _kind_asked(args, nargs, kwnames, 2, usual)
        if usual >= 0 and t >= 0 and (k != 3 or _cls(t) >= 3):
            out = _made(args, t)
            if out != 0:
                at = ST + S_NUM2
                if _python_number(__load64(args + 8), k, t, at) < 0:
                    __c("Py_DecRef", out)
                    return 0
                _fill_one(out, at)
                return out
    return _python(python, args, nargs, kwnames)


def _like_asked(python: int, args: int, nargs: int, kwnames: int) -> int:
    """For zeros_like and its like: a new array of the first argument's shape; 0 for what Python does."""
    if nargs == 0 or not _array(__load64(args)):
        return 0
    a = __load64(args)
    t = _kind_asked(args, nargs, kwnames, 1, __load64(a + TYPE))
    if t < 0 or (__load64(a + FLAGS) & 1 == 0 and __load64(a + ND) > 1):
        return 0
    return _like(a, t)


def f_zeros_like(python: int, args: int, nargs: int, kwnames: int) -> int:
    out = _like_asked(python, args, nargs, kwnames)
    if out == 0:
        return _python(python, args, nargs, kwnames)
    _clear(__load64(out + DATA), __load64(out + SIZE) * __load64(out + ITEM))
    return out


def f_empty_like(python: int, args: int, nargs: int, kwnames: int) -> int:
    out = _like_asked(python, args, nargs, kwnames)
    return out if out != 0 else _python(python, args, nargs, kwnames)


def f_ones_like(python: int, args: int, nargs: int, kwnames: int) -> int:
    out = _like_asked(python, args, nargs, kwnames)
    if out == 0:
        return _python(python, args, nargs, kwnames)
    at = ST + S_NUM2
    __store64(at + 16, 1)
    __c("pk_cast", at, at + 16, 1, 0, 0, I8 * 16 + __load64(out + TYPE))
    _fill_one(out, at)
    return out


def count_up(j: int, first: int, count: int):
    """start, start + step ... as kind t, from number `first` on. j: [to][start][step][the cast from
    64-bit whole numbers][bytes of one]"""
    item = __load64(j + 32)
    __c("pk_q_count", __load64(j) + first * item, count, __load64(j + 8) + first * __load64(j + 16), __load64(j + 16), __load64(j + 24), item)


def _iota(start: int, step: int, n: int, t: int) -> int:
    out = _vector(n, t)
    j = ST + S_SPAN
    __store64(j, __load64(out + DATA))
    __store64(j + 8, start)
    __store64(j + 16, step)
    __store64(j + 24, 0 if t == I8 or t == U8 else _cast_fn(I8, t))
    __store64(j + 32, __load64(out + ITEM))
    if n < 65536:
        count_up(j, 0, n)
    else:
        _helpers()
        __c("pk_share", __job("count_up"), j, n, 16384 if n < 1048576 else n // 4096 * 64)
    return out


def _whole(o: int, at: int) -> bool:
    """Writes a Python whole number of up to 62 bits at `at`; False for anything else."""
    if __load64(o + 8) != __extern("PyLong_Type"):
        return False
    tmp = ST + S_NUM
    __store32(tmp + 8, 0)
    v = __c("PyLong_AsLongLongAndOverflow", o, tmp + 8)
    if __load32(tmp + 8) != 0 or v > 2305843009213693952 or v < -2305843009213693952:
        return False
    __store64(at, v)
    return True


def f_arange(python: int, args: int, nargs: int, kwnames: int) -> int:
    """Of whole numbers: arange(stop), arange(start, stop), arange(start, stop, step), and a dtype."""
    tmp = ST + S_TMP
    many = nargs if nargs < 3 else 3
    t = _kind_asked(args, nargs, kwnames, many, I8) if nargs > 0 else -1
    if t >= 0 and t != F2 and t < C8 and t != B1:
        plain = True
        for i in range(many):
            if not _whole(__load64(args + i * 8), tmp + i * 8):
                plain = False
                break
        if plain:
            start = 0
            stop = __load64(tmp)
            step = 1
            if many > 1:
                start = stop
                stop = __load64(tmp + 8)
            if many > 2:
                step = __load64(tmp + 16)
            if step != 0:
                n = -((start - stop) // step)
                return _iota(start, step, n if n > 0 else 0, t)
    return _python(python, args, nargs, kwnames)


def line_up(j: int, first: int, count: int):
    """For linspace: i * step + start for the numbers from `first` on."""
    __call("pk_q_line", 2, 0, __loadf(j + 8), __loadf(j + 16), __load64(j) + first * 8, count, first)


def f_linspace(python: int, args: int, nargs: int, kwnames: int) -> int:
    """linspace(start, stop, n) of Python numbers: i * step + start, and stop itself at the end."""
    if nargs == 3 and kwnames == 0 and __load64(__load64(args + 16) + 8) == __extern("PyLong_Type"):
        n = __c("PyLong_AsSsize_t", __load64(args + 16))
        ka = _kind(__load64(args))
        kb = _kind(__load64(args + 8))
        if n > 1 and (ka == 2 or ka == 3) and (kb == 2 or kb == 3):
            start = __call("PyFloat_AsDouble", 0, 1, __load64(args))
            stop = __call("PyFloat_AsDouble", 0, 1, __load64(args + 8))
            if __c("PyErr_Occurred") != 0:
                __c("PyErr_Clear")
                return _python(python, args, nargs, kwnames)
            step = (stop - start) / (n - 1)
            if step != 0.0 and step == step:
                out = _vector(n, F8)
                j = ST + S_SPAN
                __store64(j, __load64(out + DATA))
                __storef(j + 8, step)
                __storef(j + 16, start)
                if n < 32768:
                    line_up(j, 0, n)
                else:
                    _helpers()
                    __c("pk_share", __job("line_up"), j, n, 8192 if n < 524288 else n // 4096 * 64)
                __storef(__load64(out + DATA) + n * 8 - 8, stop)
                return out
        __c("PyErr_Clear")
    return _python(python, args, nargs, kwnames)


def f_where(python: int, args: int, nargs: int, kwnames: int) -> int:
    """where(condition, x, y): for true and false in order, and x and y in order too and of one shape
    with it, or one number each."""
    st = ST
    if nargs == 3 and kwnames == 0 and _array(__load64(args)):
        cond = __load64(args)
        x = __load64(args + 8)
        y = __load64(args + 16)
        kx = _kind(x)
        ky = _kind(y)
        if __load64(cond + TYPE) == B1 and __load64(cond + FLAGS) == 1 and kx != 0 and ky != 0 and (kx == 1 or ky == 1) and _goes(x, kx, cond) and _goes(y, ky, cond):
            tx = __load64(x + TYPE) if kx == 1 else 0
            ty = __load64(y + TYPE) if ky == 1 else 0
            if kx != 1:
                tx = _weak(kx, ty)
            if ky != 1:
                ty = _weak(ky, tx)
            t = _promote(tx, ty)
            if _operand(x, kx, tx, t, 0) < 0:
                return 0
            if _operand(y, ky, ty, t, 1) < 0:
                _free_operands()
                return 0
            out = _like(cond, t)
            item = _item(t)
            n = __load64(cond + SIZE)
            rx = st + S_OPS
            ry = rx + 40
            _job(__load64(__extern("pk_q_choose") + item * 8), 6)
            _arg(0, __load64(out + DATA), item)
            _arg(1, __load64(cond + DATA), 1)
            sx = item if __load64(rx + 8) != 0 else 0
            sy = item if __load64(ry + 8) != 0 else 0
            _arg(2, __load64(rx), sx)
            _arg(3, __load64(ry), sy)
            _arg(4, sx, 0)
            _arg(5, sy, 0)
            _run_pieces(n, item)
            _free_operands()
            return out
    return _python(python, args, nargs, kwnames)


def _goes(x: int, k: int, cond: int) -> bool:
    """One number, or an array in order of cond's shape."""
    if k != 1 or __load64(x + ND) == 0:
        return True
    return __load64(x + FLAGS) == 1 and _same_shape(x, cond)


def _run_pieces(n: int, cost: int):
    """Runs the job at S_JOB over n numbers, shared when there are enough of them."""
    if n * cost < WORTH:
        __c("pk_job", ST + S_JOB, 0, n)
        return
    _helpers()
    each = (65536 // cost + 63) // 64 * 64
    if n > each * 64:
        each = (n // 64 + 63) // 64 * 64
    __c("pk_share", __extern("pk_job"), ST + S_JOB, n, each)


def _put_together(python: int, args: int, nargs: int, kwnames: int, new_axis: bool) -> int:
    """concatenate, and stack with `new_axis`: of arrays, along axis 0 or the one given."""
    st = ST
    if nargs < 1 or nargs > 2 or (nargs == 2 and kwnames != 0):
        return _python(python, args, nargs, kwnames)
    seq = __load64(args)
    tuple_ = __load64(seq + 8) == __extern("PyTuple_Type")
    if not tuple_ and __load64(seq + 8) != __extern("PyList_Type"):
        return _python(python, args, nargs, kwnames)
    many = __c("PySequence_Size", seq)
    axis = 0
    if nargs == 2 or kwnames != 0:
        if kwnames != 0 and (__c("PyTuple_Size", kwnames) != 1 or __c("PyTuple_GetItem", kwnames, 0) != __load64(st + S_NAME_AXIS)):
            return _python(python, args, nargs, kwnames)
        given = __load64(args + 8)
        if __load64(given + 8) != __extern("PyLong_Type"):
            return _python(python, args, nargs, kwnames)
        axis = __c("PyLong_AsSsize_t", given)
    if many < 1:
        return _python(python, args, nargs, kwnames)
    first = _entry_of(seq, 0)
    if not _array(first):
        return _python(python, args, nargs, kwnames)
    nd = __load64(first + ND)
    od = nd + 1 if new_axis else nd
    if axis < 0:
        axis += od
    if axis < 0 or axis >= od or od > MOST:
        __c("PyErr_Clear")
        return _python(python, args, nargs, kwnames)
    t = __load64(first + TYPE)
    total = 0
    for i in range(many):
        a = _entry_of(seq, i)
        if not _array(a) or __load64(a + ND) != nd:
            return _python(python, args, nargs, kwnames)
        for d in range(nd):
            if (new_axis or d != axis) and __load64(a + SHAPE + d * 8) != __load64(first + SHAPE + d * 8):
                return _python(python, args, nargs, kwnames)
        if not new_axis:
            total += __load64(a + SHAPE + axis * 8)
        t = _promote(t, __load64(a + TYPE))
    if _lies_by_columns(first) != 0:
        return _python(python, args, nargs, kwnames)
    shape = st + S_OUT
    at = 0
    for d in range(od):
        if d == axis:
            __store64(shape + d * 8, many if new_axis else total)
            if not new_axis:
                at += 1
        else:
            __store64(shape + d * 8, __load64(first + SHAPE + at * 8))
            at += 1
    out = _new(od, shape, t)
    steps = st + S_ZS                   # out's steps along the dimensions its parts have
    at = 0
    for d in range(od):
        if not (new_axis and d == axis):
            __store64(steps + at * 8, __load64(out + STEP + d * 8))
            at += 1
    z = __load64(out + DATA)
    by = __load64(out + STEP + axis * 8)
    for i in range(many):
        a = _entry_of(seq, i)
        if __load64(a + SIZE) != 0:
            _nd(0, _cast_fn(__load64(a + TYPE), t), nd, a + SHAPE, z, steps, __load64(a + DATA), a + STEP, 0, 0)
        z += by if new_axis else by * __load64(a + SHAPE + axis * 8)
    return out


def _entry_of(seq: int, i: int) -> int:
    if __load64(seq + 8) == __extern("PyTuple_Type"):
        return __c("PyTuple_GetItem", seq, i)
    return __c("PyList_GetItem", seq, i)


def f_concatenate(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _put_together(python, args, nargs, kwnames, False)


def f_stack(python: int, args: int, nargs: int, kwnames: int) -> int:
    return _put_together(python, args, nargs, kwnames, True)


def _picked(a: int, idx: int) -> int:
    """a[idx] for an array of whole numbers: the numbers, or the rows, of a at those places. 0 with the
    error raised, -1 for what Python does."""
    t = __load64(idx + TYPE)
    nd = __load64(a + ND)
    if t == B1 or t >= F2 or nd == 0 or __load64(idx + ND) == 0 or __load64(a + FLAGS) != 1:
        return -1
    picks = idx
    if t != I8 or __load64(idx + FLAGS) != 1:
        picks = cast(idx, I8)
    else:
        __c("Py_IncRef", idx)
    out = -1
    if nd == 1:
        out = take_flat(a, picks)
    elif __load64(picks + ND) + nd - 1 <= MOST:
        rows = __load64(a + SHAPE)
        width = __load64(a + STEP)
        n = __load64(picks + SIZE)
        p = __load64(picks + DATA)
        if __c("pk_q_within", p, n, rows) != 0:
            shape = ST + S_OUT
            at = __load64(picks + ND)
            for d in range(at):
                __store64(shape + d * 8, __load64(picks + SHAPE + d * 8))
            for d in range(1, nd):
                __store64(shape + (at + d - 1) * 8, __load64(a + SHAPE + d * 8))
            out = _new(at + nd - 1, shape, __load64(a + TYPE))
            _job(__extern("pk_q_rows"), 3)
            _arg(0, __load64(out + DATA), width)
            _arg(1, __load64(a + DATA), 0)
            _arg(2, p, 8)
            _arg(4, rows, 0)
            _arg(5, width, 0)
            _run_rows(n, width)
    __c("Py_DecRef", picks)
    return out


def _run_rows(rows: int, bytes_: int):
    """Runs the job at S_JOB over rows of so many bytes each, shared when that is worth it."""
    if rows * bytes_ < WORTH:
        __c("pk_job", ST + S_JOB, 0, rows)
        return
    _helpers()
    each = 65536 // (bytes_ + 1) + 1
    if rows > each * 64:
        each = rows // 64 + 1
    __c("pk_share", __extern("pk_job"), ST + S_JOB, rows, each)


def f_take(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 2 and kwnames == 0 and _array(__load64(args)) and _array(__load64(args + 8)) and __load64(__load64(args) + ND) == 1:
        out = _picked(__load64(args), __load64(args + 8))
        if out != -1:
            return out
    return _python(python, args, nargs, kwnames)


def _put_picked(a: int, key: int, value: int) -> int:
    """a[key] = value for an array of true and false of a's shape, or of places in a row: 0 when done,
    -1 with the error raised, 1 for what Python does."""
    k = _kind(value)
    t = __load64(a + TYPE)
    tk = __load64(key + TYPE)
    at = ST + S_NUM2
    if k == 0 or __load64(a + FLAGS) != 1 or (k != 1 and k != 2 and k != 5 and not (k == 3 and _cls(t) >= 3)):
        return 1
    one_ = k != 1 or __load64(value + ND) == 0
    if k == 1 and (__load64(value + TYPE) != t or same_block(a, value) != 0):
        return 1
    if k != 1:
        if _python_number(value, k, t, at) < 0:
            return -1
    elif one_:
        at = __load64(value + DATA)
    item = __load64(a + ITEM)
    if tk == B1:
        if not one_ or __load64(key + FLAGS) != 1 or not _same_shape(a, key):
            return 1
        _job(__load64(__extern("pk_q_choose") + item * 8), 6)
        _arg(0, __load64(a + DATA), item)
        _arg(1, __load64(key + DATA), 1)
        _arg(2, at, 0)
        _arg(3, __load64(a + DATA), item)
        _arg(4, 0, 0)
        _arg(5, item, 0)
        _run_pieces(__load64(a + SIZE), item)
        return 0
    if tk >= F2 or __load64(a + ND) != 1 or __load64(key + ND) == 0:
        return 1
    if not one_:
        if __load64(value + FLAGS) != 1 or not _same_shape(value, key) or same_block(a, value) == 1:
            return 1
        at = __load64(value + DATA)
    if same_block(a, key) == 1:
        return 1
    picks = key
    if tk != I8 or __load64(key + FLAGS) != 1:
        picks = cast(key, I8)
    else:
        __c("Py_IncRef", key)
    n = __load64(picks + SIZE)
    bad = __c("pk_go", __load64(__extern("pk_q_putats") + item * 8), __load64(a + DATA), at, __load64(picks + DATA), n, __load64(a + SIZE), 0 if one_ else item)
    if bad >= 0:
        _error(6, a, picks, bad)
        __c("Py_DecRef", picks)
        return -1
    __c("Py_DecRef", picks)
    return 0


def f_searchsorted(python: int, args: int, nargs: int, kwnames: int) -> int:
    """searchsorted(a, v): where each number of v goes among a's, before its equals."""
    if nargs == 2 and kwnames == 0 and _array(__load64(args)) and _array(__load64(args + 8)):
        a = __load64(args)
        v = __load64(args + 8)
        t = __load64(a + TYPE)
        if __load64(a + ND) == 1 and t < C8 and __load64(v + TYPE) == t and __load64(v + ND) > 0:
            return _found(a, v, 0)
    return _python(python, args, nargs, kwnames)


def _found(a: int, v: int, after: int) -> int:
    out = _like(v, I8)
    if __load64(v + SIZE) == 0:
        return out
    ka = _keys_of(a, 1)
    kv = _keys_of(v, 1)
    _job(__extern("pk_q_find"), 4)
    _arg(0, __load64(out + DATA), 8)
    _arg(1, ka, 0)
    _arg(2, __load64(a + SIZE), 0)
    _arg(3, kv, 8)
    _arg(5, after, 0)
    _run_pieces(__load64(v + SIZE), 64)
    __c("free", ka)
    __c("free", kv)
    return out


def f_nonzero(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 1 and kwnames == 0 and _array(__load64(args)):
        a = __load64(args)
        if __load64(a + ND) == 1 and __load64(a + TYPE) == B1 and __load64(a + FLAGS) == 1:
            found = trues(a)
            out = _tuple1(found)
            __c("Py_DecRef", found)
            return out
    return _python(python, args, nargs, kwnames)


def f_unique(python: int, args: int, nargs: int, kwnames: int) -> int:
    """unique(a): the distinct numbers of a, in order; what is not a number once."""
    if nargs == 1 and kwnames == 0 and _array(__load64(args)):
        a = __load64(args)
        t = __load64(a + TYPE)
        if t < C8 and __load64(a + SIZE) > 0:
            return _distinct(a, t)
    return _python(python, args, nargs, kwnames)


def _distinct(a: int, t: int) -> int:
    n = __load64(a + SIZE)
    out = _vector(n, t)
    z = __load64(out + DATA)
    _row_order(a, z, t)
    _in_order(t, z, n, 1)
    fn = __load64(__extern("pk_q_once") + t * 8)
    kept = __c("pk_go", fn, z, n)
    if kept * 2 < n:
        fit = _vector(kept, t)
        __c("memcpy", __load64(fit + DATA), z, kept * __load64(a + ITEM))
        __c("Py_DecRef", out)
        return fit
    __store64(out + SIZE, kept)
    __store64(out + SHAPE, kept)
    return out


def _inner(a: int, b: int) -> int:
    """The product of two rows of float32 or float64, by Accelerate as NumPy asks it."""
    n = __load64(a + SHAPE)
    item = __load64(a + ITEM)
    sa = __load64(a + STEP)
    sb = __load64(b + STEP)
    out = _scalar(__load64(a + TYPE))
    if n > 0 and item == 4:
        __c("pk_q_sdot", out + VALUE, n, __load64(a + DATA), sa // item, __load64(b + DATA), sb // item)
    elif n > 0:
        __storef(out + VALUE, 0.0 + __call("cblas_ddot", 0, 1, n, __load64(a + DATA), sa // item, __load64(b + DATA), sb // item))
    return out


def _times_row(a: int, b: int) -> int:
    """A table times a row of numbers, both floats: the same call of Accelerate as NumPy's. 0 when
    they do not lie so that it can take them."""
    tmp = ST + S_TMP
    lay = _table(a, tmp)
    lda = __load64(tmp)
    m = __load64(a + SHAPE)
    n = __load64(a + SHAPE + 8)
    item = __load64(a + ITEM)
    step = __load64(b + STEP)
    if lay == 0 or m < 2 or n < 2 or step < item or step % item != 0:
        return 0
    out = _vector(m, __load64(a + TYPE))
    order = 102 if lay == 111 else 101          # row after row: as a table of columns, turned
    if item == 4:
        __c("pk_q_sgemv", order, 112, n, m, __load64(a + DATA), lda, __load64(b + DATA), step // item, __load64(out + DATA), 1)
    else:
        __call("cblas_dgemv", 2, 0, 1.0, 0.0, order, 112, n, m, __load64(a + DATA), lda, __load64(b + DATA), step // item, __load64(out + DATA), 1)
    return out


def _symmetric(a: int, b: int) -> int:
    """a @ a.T of a float32 table, done once and mirrored, as NumPy does it. 0 for anything else."""
    if __load64(a + TYPE) != F4 or __load64(b + TYPE) != F4 or __load64(a + ND) != 2 or __load64(b + ND) != 2:
        return 0
    n = __load64(a + SHAPE)
    k = __load64(a + SHAPE + 8)
    if __load64(b + SHAPE) != k or __load64(b + SHAPE + 8) != n or __load64(a + STEP) != __load64(b + STEP + 8) or __load64(a + STEP + 8) != __load64(b + STEP) or n < 2 or k < 2:
        return 0
    tmp = ST + S_TMP
    lay = _table(a, tmp)
    lda = __load64(tmp)
    if lay == 0:
        return 0
    shape = ST + S_OUT
    __store64(shape, n)
    __store64(shape + 8, n)
    out = _new(2, shape, F4)
    z = __load64(out + DATA)
    # 101 row after row, 121 the upper half
    __c("pk_q_ssyrk", 101, 121, lay, n, k, __load64(a + DATA), lda, z, n)
    __c("pk_q_mirror4", z, n)
    return out


def _multiplied(a: int, b: int) -> int:
    """a @ b of two arrays of float32, or of float64, where one is a row; 0 for anything else."""
    t = __load64(a + TYPE)
    if (t != F4 and t != F8) or __load64(b + TYPE) != t:
        return 0
    na = __load64(a + ND)
    nb = __load64(b + ND)
    item = __load64(a + ITEM)
    if na == 1 and nb == 1 and __load64(a + SHAPE) == __load64(b + SHAPE):
        if __load64(a + STEP) % item == 0 and __load64(b + STEP) % item == 0 and __load64(a + STEP) > 0 and __load64(b + STEP) > 0:
            return _inner(a, b)
        return 0
    if na == 2 and nb == 1 and __load64(a + SHAPE + 8) == __load64(b + SHAPE):
        return _times_row(a, b)
    return 0


def f_dot(python: int, args: int, nargs: int, kwnames: int) -> int:
    if nargs == 2 and kwnames == 0 and _array(__load64(args)) and _array(__load64(args + 8)):
        a = __load64(args)
        b = __load64(args + 8)
        out = _multiplied(a, b)
        if out != 0:
            return out
        if __load64(a + ND) == 2 and __load64(b + ND) == 2 and (__load64(a + TYPE) == F8 or __load64(a + TYPE) == F4):
            if __load64(a + SHAPE) > 1 and __load64(a + SHAPE + 8) > 1 and __load64(b + SHAPE + 8) > 1:         # (dot has its own rules for rows and columns)
                return nb_matmul(a, b)
    return _python(python, args, nargs, kwnames)



def _row_item(row: int, i: int) -> int:
    """Item i of a list or a tuple."""
    if __load64(row + 8) == __extern("PyList_Type"):
        return __c("PyList_GetItem", row, i)
    return __c("PyTuple_GetItem", row, i)


def _row_length(x: int) -> int:
    """The length of a list or a tuple, -1 for anything else."""
    if __load64(x + 8) == __extern("PyList_Type"):
        return __c("PyList_Size", x)
    if __load64(x + 8) == __extern("PyTuple_Type"):
        return __c("PyTuple_Size", x)
    return -1


def _from_rows(x: int) -> int:
    """The array of a list of Python floats or whole numbers, or of lists of them of one length; 0 for anything else."""
    n = _row_length(x)
    if n <= 0:
        return 0
    m = _row_length(_row_item(x, 0))
    inside = m >= 0
    if not inside:
        m = 1
    if m == 0:
        return 0
    t = I8
    for i in range(n):
        row = x
        if inside:
            row = _row_item(x, i)
            if _row_length(row) != m:
                return 0
        for j in range(m):
            k = _kind(_row_item(row, j if inside else i))
            if k == 3:
                t = F8
            elif k != 2:
                return 0
    shape = ST + S_OUT
    __store64(shape, n)
    __store64(shape + 8, m)
    o = _new(2 if inside else 1, shape, t)
    p = __load64(o + DATA)
    for i in range(n):
        row = _row_item(x, i) if inside else x
        for j in range(m):
            v = _row_item(row, j if inside else i)
            if t == F8 and _kind(v) == 3:
                __store64(p, __load64(v + 16))
            elif t == F8:
                __storef(p, __call("PyLong_AsDouble", 0, 1, v))
            else:
                __store64(p, __c("PyLong_AsLongLong", v))
            p += 8
    if __c("PyErr_Occurred") != 0:              # a whole number that has no room: Python sees what holds it
        __c("PyErr_Clear")
        __c("Py_DecRef", o)
        return 0
    return o


def f_array(python: int, args: int, nargs: int, kwnames: int) -> int:
    """array(list of numbers), or array(a) of an array whose numbers are in order."""
    if nargs == 1 and kwnames == 0:
        x = __load64(args)
        if _array(x):
            if (__load64(x + FLAGS) & 1) != 0:
                return cast(x, __load64(x + TYPE))
        else:
            o = _from_rows(x)
            if o != 0:
                return o
    return _python(python, args, nargs, kwnames)


def native(which: int, python: int) -> int:
    """For Python: function `which` of the list in __init__.py (_NATIVE), which CPython calls directly;
    `python` does what it does not do itself, and gives it its name and its text."""
    fn = 0
    for i, f in [(0, __fn("f_sum")), (1, __fn("f_mean")), (2, __fn("f_prod")), (3, __fn("f_min")), (4, __fn("f_max")), (5, __fn("f_any")), (6, __fn("f_all")),
                 (7, __fn("f_argmin")), (8, __fn("f_argmax")), (9, __fn("f_std")), (10, __fn("f_var")), (11, __fn("f_cumsum")), (12, __fn("f_cumprod")),
                 (13, __fn("f_argsort")), (14, __fn("f_reshape")), (15, __fn("f_ravel")), (16, __fn("f_copy")), (17, __fn("f_transpose")), (18, __fn("f_clip")),
                 (19, __fn("f_zeros")), (20, __fn("f_empty")), (21, __fn("f_ones")), (22, __fn("f_full")), (23, __fn("f_zeros_like")), (24, __fn("f_empty_like")),
                 (25, __fn("f_ones_like")), (26, __fn("f_arange")), (27, __fn("f_linspace")), (28, __fn("f_where")), (29, __fn("f_concatenate")),
                 (30, __fn("f_stack")), (31, __fn("f_take")), (32, __fn("f_searchsorted")), (33, __fn("f_nonzero")), (34, __fn("f_unique")), (35, __fn("f_dot")),
                 (36, __fn("f_array"))]:
        if i == which:
            fn = f
    ml = __c("calloc", 1, 32)
    name = __c("PyObject_GetAttrString", python, __cstr("__name__"))
    __store64(ml, __c("PyUnicode_AsUTF8", name))
    __store64(ml + 8, fn)
    __store32(ml + 16, 130)             # METH_FASTCALL | METH_KEYWORDS
    text = __c("PyObject_GetAttrString", python, __cstr("__doc__"))
    if text != 0 and __load64(text + 8) == __extern("PyUnicode_Type"):
        __store64(ml + 24, __c("PyUnicode_AsUTF8", text))
    return __c("PyCFunction_NewEx", ml, python, 0)


# ---- random numbers ----------------------------------------------------------------------------
# numpy.random's most used draws. The rules are in _rng.py; the loops in _front.fast.s give the same
# numbers. A bit generator keeps its state in a bytearray, `_mem` (laid out as the loops want it), and
# a Generator or RandomState finds it through its attribute `bit_generator`. Each method does the
# plain cases: no size or a size, plain numbers for the rest. The method it took the place of does
# everything else (DRAWN holds those, by number).

W_SIZE, W_LOC, W_SCALE, W_LOW, W_HIGH, W_DTYPE, W_ENDPOINT = 0, 1, 2, 3, 4, 5, 6


def _named(which: int, args: int, nargs: int, kwnames: int) -> bool:
    """Sorts arguments into S_GOT by name: `which` is the names a function takes, as digits (W_SIZE ...),
    in their order. False when there are others, or one comes twice."""
    got = ST + S_GOT
    count = __c("strlen", which)
    if nargs > count:
        return False
    for i in range(7):
        __store64(got + i * 8, 0)
    for i in range(nargs):
        __store64(got + (__load8(which + i) - 48) * 8, __load64(args + i * 8))
    if kwnames != 0:
        for k in range(__c("PyTuple_Size", kwnames)):
            name = __c("PyTuple_GetItem", kwnames, k)
            found = False
            for i in range(count):
                w = __load8(which + i) - 48
                if __load64(ST + S_WORDS_OF + w * 8) == name:
                    if __load64(got + w * 8) != 0:
                        return False
                    __store64(got + w * 8, __load64(args + (nargs + k) * 8))
                    found = True
            if not found:
                return False
    return True


def _number_given(word: int, usual: float) -> bool:
    """The float among the arguments, or the usual one, to the state's scratch. False for anything that
    is not a Python float or whole number."""
    o = __load64(ST + S_GOT + word * 8)
    if o == 0:
        __storef(ST + S_NUM, usual)
        return True
    k = _kind(o)
    if k == 3:
        __store64(ST + S_NUM, __load64(o + 16))
        return True
    if k != 2:
        return False
    v = __call("PyLong_AsDouble", 0, 1, o)
    if v == -1.0 and __c("PyErr_Occurred") != 0:
        __c("PyErr_Clear")
        return False
    __storef(ST + S_NUM, v)
    return True


def _memory_of(o: int) -> int:
    """The state of the bit generator of a Generator or RandomState; 0 when it has none of this kind."""
    bg = __c("PyObject_GetAttr", o, __load64(ST + S_NAME_BITS))
    if bg == 0:
        __c("PyErr_Clear")
        return 0
    mem = __c("PyObject_GetAttr", bg, __load64(ST + S_NAME_MEM))
    __c("Py_DecRef", bg)
    if mem == 0:
        __c("PyErr_Clear")
        return 0
    at = 0
    if __load64(mem + 8) == __extern("PyByteArray_Type"):
        at = __c("PyByteArray_AsString", mem)
    __c("Py_DecRef", mem)               # (the generator holds it)
    return at


def _numbers_of_size(t: int) -> int:
    """A new array of the size in S_GOT, or a scalar's worth when there is none; 0 for what Python does."""
    o = __load64(ST + S_GOT + W_SIZE * 8)
    shape = ST + S_OUT
    nd = 0
    if o != 0 and o != __extern("_Py_NoneStruct"):
        if __load64(o + 8) != __extern("PyTuple_Type") and __load64(o + 8) != __extern("PyLong_Type"):
            return 0
        nd = _shape_given(ST + S_GOT + W_SIZE * 8, 1, shape)
        if nd <= 0:                     # (a size of () is an array without a shape)
            return 0
        size = 1
        for d in range(nd):
            n = __load64(shape + d * 8)
            if n < 0 or n > 1099511627776:
                return 0
            size *= n
            if size > 1099511627776:
                return 0
    if nd == 0:
        return _scalar(t)
    return _new(nd, shape, t)


def _as_drawn(out: int) -> int:
    """A result: an array as it is, one number as Python's own."""
    if __load64(out + 8) == __load64(ST + S_TYPE):
        return out
    o = _as_python(__load64(out + TYPE), out + VALUE)
    __c("Py_DecRef", out)
    return o


def _as_before(which: int, o: int, args: int, nargs: int, kwnames: int) -> int:
    """The method this one took the place of."""
    more = nargs
    if kwnames != 0:
        more += __c("PyTuple_Size", kwnames)
    room = __c("malloc", (more + 1) * 8)
    __store64(room, o)
    for i in range(more):
        __store64(room + 8 + i * 8, __load64(args + i * 8))
    out = __c("PyObject_Vectorcall", __load64(__load64(ST + S_DRAWN) + which * 8), room, nargs + 1, kwnames)
    __c("free", room)
    return out


def double_piece(j: int, first: int, count: int):
    """For many floats from PCG64: some of them, from a copy of the state that is moved on to where they
    start. j: [state][to]"""
    mem = __c("malloc", 64)
    __c("memcpy", mem, __load64(j), 56)
    __c("pk_q_pcg_jump", mem, first)
    __c("pk_q_doubles", mem, __load64(j + 8) + first * 8, count)
    __c("free", mem)


def _doubles(mem: int, to: int, n: int):
    """n floats from 0 up to 1."""
    if n < 32768 or __load64(mem) != 1:
        __c("pk_q_doubles", mem, to, n)
        return
    j = ST + S_SPAN
    __store64(j, mem)
    __store64(j + 8, to)
    _helpers()
    __c("pk_share", __job("double_piece"), j, n, 8192 if n < 524288 else n // 4096 * 64)
    __c("pk_q_pcg_jump", mem, n)


def _uniforms(which: int, o: int, args: int, nargs: int, kwnames: int, words: int, bounds: bool) -> int:
    """random(size) and uniform(low, high, size)."""
    if _named(words, args, nargs, kwnames):
        low = 0.0
        span = 1.0
        plain = True
        if bounds:
            plain = _number_given(W_LOW, 0.0)
            low = __loadf(ST + S_NUM)
            if plain:
                plain = _number_given(W_HIGH, 1.0)
                span = __loadf(ST + S_NUM) - low
                __storef(ST + S_NUM, span)
                plain = plain and span >= 0.0 and span < 1e300 and __load64(ST + S_NUM) >= 0
        mem = _memory_of(o) if plain else 0
        if mem != 0:
            out = _numbers_of_size(F8)
            if out != 0:
                _doubles(mem, __load64(out + DATA), __load64(out + SIZE))
                if bounds:
                    __call("pk_q_scaled", 2, 0, span, low, __load64(out + DATA), __load64(out + SIZE))
                return _as_drawn(out)
    return _as_before(which, o, args, nargs, kwnames)


def g_random(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _uniforms(12, o, args, nargs, kwnames, __cstr("0"), False)


def g_uniform(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _uniforms(1, o, args, nargs, kwnames, __cstr("340"), True)


def _tables(which: int) -> int:
    """The tables of a ziggurat, from Python the first time: 0 normal, 1 exponential. 0 with an error raised."""
    at = __load64(ST + S_ZIGGURATS + which * 8)
    if at != 0:
        return at
    made = __c("PyObject_CallNoArgs", __load64(__load64(ST + S_DRAWN)))
    if made == 0:
        return 0
    for k in range(2):
        raw = __c("PyTuple_GetItem", made, k)
        t = __c("malloc", 6240)
        __c("memcpy", t, __c("PyBytes_AsString", raw), 6160)
        __store64(ST + S_ZIGGURATS + k * 8, t)
    __c("Py_DecRef", made)
    return __load64(ST + S_ZIGGURATS + which * 8)


def _by_ziggurat(which: int, o: int, args: int, nargs: int, kwnames: int, words: int, normal: bool, scaled: bool) -> int:
    if _named(words, args, nargs, kwnames):
        loc = 0.0
        scale = 1.0
        plain = True
        if scaled:
            plain = _number_given(W_LOC, 0.0)
            loc = __loadf(ST + S_NUM)
            if plain:
                plain = _number_given(W_SCALE, 1.0)
                scale = __loadf(ST + S_NUM)
                plain = plain and scale >= 0.0 and __load64(ST + S_NUM) >= 0
        mem = _memory_of(o) if plain else 0
        if mem != 0:
            tables = _tables(0 if normal else 1)
            if tables == 0:
                return 0
            out = _numbers_of_size(F8)
            if out != 0:
                to = __load64(out + DATA)
                n = __load64(out + SIZE)
                if normal:
                    __c("pk_q_normals", mem, to, n, tables)
                else:
                    __c("pk_q_exponentials", mem, to, n, tables)
                if scaled and normal:
                    __call("pk_q_scaled", 2, 0, scale, loc, to, n)
                elif scaled:
                    __call("pk_muls", 1, 0, scale, to, to, n)
                return _as_drawn(out)
    return _as_before(which, o, args, nargs, kwnames)


def g_standard_normal(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _by_ziggurat(2, o, args, nargs, kwnames, __cstr("0"), True, False)


def g_normal(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _by_ziggurat(3, o, args, nargs, kwnames, __cstr("120"), True, True)


def g_standard_exponential(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _by_ziggurat(4, o, args, nargs, kwnames, __cstr("0"), False, False)


def g_exponential(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _by_ziggurat(5, o, args, nargs, kwnames, __cstr("20"), False, True)


def _wholes(which: int, o: int, args: int, nargs: int, kwnames: int, words: int, masked: bool) -> int:
    """integers(low, high, size) and randint: of 64 bits, from a range that a draw of 32 covers."""
    if nargs > 0 and _named(words, args, nargs, kwnames):
        tmp = ST + S_TMP
        got = ST + S_GOT
        low = 0
        high = 0
        plain = __load64(got + W_LOW * 8) != 0 and _whole(__load64(got + W_LOW * 8), tmp)
        t = I8
        if __load64(got + W_DTYPE * 8) != 0:
            t = _kind_named(__load64(got + W_DTYPE * 8))
        if plain:
            low = __load64(tmp)
            o2 = __load64(got + W_HIGH * 8)
            if o2 == 0 or o2 == __extern("_Py_NoneStruct"):
                high = low
                low = 0
            else:
                plain = _whole(o2, tmp)
                high = __load64(tmp)
        if plain and high > low and high - low < 4294967296 and (t == I8 or (t == I4 and low >= -2147483648 and high <= 2147483648)):
            mem = _memory_of(o)
            if mem != 0:
                out = _numbers_of_size(t)
                if out != 0:
                    if __load64(out + 8) != __load64(ST + S_TYPE):      # one number on its own: Python says as what
                        __c("Py_DecRef", out)
                        return _as_before(which, o, args, nargs, kwnames)
                    n = __load64(out + SIZE)
                    to = __load64(out + DATA)
                    wide = to
                    if t == I4:
                        wide = __c("malloc", n * 8 + 64)
                    if high - low == 1:     # nothing to pick from: nothing is drawn
                        __c("pk_q_count", wide, n, low, 0, 0, 8)
                    else:
                        room = __c("malloc", 1024)
                        if masked:
                            __c("pk_q_masked", mem, wide, n, high - low - 1, low, room)
                        else:
                            __c("pk_q_bounded", mem, wide, n, high - low - 1, low, room)
                        __c("free", room)
                    if t == I4:
                        __c("pk_cast", to, wide, n, 4, 8, I8 * 16 + I4)
                        __c("free", wide)
                    return out
    return _as_before(which, o, args, nargs, kwnames)


def g_integers(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _wholes(6, o, args, nargs, kwnames, __cstr("3405"), False)


def r_random_sample(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _uniforms(7, o, args, nargs, kwnames, __cstr("0"), False)


def r_uniform(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _uniforms(8, o, args, nargs, kwnames, __cstr("340"), True)


def r_randint(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _wholes(9, o, args, nargs, kwnames, __cstr("3405"), True)


def _polar(which: int, o: int, args: int, nargs: int, kwnames: int, words: int, scaled: bool) -> int:
    """The legacy normal numbers. The one kept back is in the state too, after MT19937's words."""
    if _named(words, args, nargs, kwnames):
        loc = 0.0
        scale = 1.0
        plain = True
        if scaled:
            plain = _number_given(W_LOC, 0.0)
            loc = __loadf(ST + S_NUM)
            if plain:
                plain = _number_given(W_SCALE, 1.0)
                scale = __loadf(ST + S_NUM)
                plain = plain and scale >= 0.0 and __load64(ST + S_NUM) >= 0
        mem = _memory_of(o) if plain else 0
        if mem != 0 and __load64(mem) == 3:
            out = _numbers_of_size(F8)
            if out != 0:
                __c("pk_q_polar", mem, __load64(out + DATA), __load64(out + SIZE), mem + 2528)
                if scaled:
                    __call("pk_q_scaled", 2, 0, scale, loc, __load64(out + DATA), __load64(out + SIZE))
                return _as_drawn(out)
    return _as_before(which, o, args, nargs, kwnames)


def r_standard_normal(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _polar(10, o, args, nargs, kwnames, __cstr("0"), False)


def r_normal(o: int, args: int, nargs: int, kwnames: int) -> int:
    return _polar(11, o, args, nargs, kwnames, __cstr("120"), True)


def _own_memory(o: int) -> int:
    """The state of a bit generator itself."""
    mem = __c("PyObject_GetAttr", o, __load64(ST + S_NAME_MEM))
    if mem == 0:
        return 0
    at = __c("PyByteArray_AsString", mem)
    __c("Py_DecRef", mem)
    return at


def w_next_uint64(o: int, args: int, nargs: int, kwnames: int) -> int:
    mem = _own_memory(o)
    if mem == 0:
        return 0
    __c("pk_q_words", mem, ST + S_NUM, 1)
    return __c("PyLong_FromUnsignedLongLong", __load64(ST + S_NUM))


def w_next_uint32(o: int, args: int, nargs: int, kwnames: int) -> int:
    mem = _own_memory(o)
    if mem == 0:
        return 0
    __c("pk_q_words32", mem, ST + S_NUM, 1)
    return __c("PyLong_FromLongLong", __load32(ST + S_NUM))


def w_next_double(o: int, args: int, nargs: int, kwnames: int) -> int:
    mem = _own_memory(o)
    if mem == 0:
        return 0
    __c("pk_q_doubles", mem, ST + S_NUM, 1)
    return __call("PyFloat_FromDouble", 1, 0, __loadf(ST + S_NUM))


def draw_method(which: int, type_: int, name: int, python: int) -> int:
    """For Python: method `which` of this list, for a class of _rng.py; `python` is the one it takes the
    place of. (Number 0 is none: `python` then makes the tables of the ziggurats.)"""
    st = ST
    if __load64(st + S_DRAWN) == 0:
        __store64(st + S_DRAWN, __c("calloc", 16, 8))
        for i, word in [(W_SIZE, __cstr("size")), (W_LOC, __cstr("loc")), (W_SCALE, __cstr("scale")), (W_LOW, __cstr("low")), (W_HIGH, __cstr("high")),
                        (W_DTYPE, __cstr("dtype")), (W_ENDPOINT, __cstr("endpoint"))]:
            __store64(st + S_WORDS_OF + i * 8, __c("PyUnicode_InternFromString", word))
        __store64(st + S_NAME_BITS, __c("PyUnicode_InternFromString", __cstr("bit_generator")))
        __store64(st + S_NAME_MEM, __c("PyUnicode_InternFromString", __cstr("_mem")))
    __c("Py_IncRef", python)
    __store64(__load64(st + S_DRAWN) + which * 8, python)
    fn = 0
    for i, f in [(1, __fn("g_uniform")), (2, __fn("g_standard_normal")), (3, __fn("g_normal")), (4, __fn("g_standard_exponential")),
                 (5, __fn("g_exponential")), (6, __fn("g_integers")), (7, __fn("r_random_sample")), (8, __fn("r_uniform")), (9, __fn("r_randint")),
                 (10, __fn("r_standard_normal")), (11, __fn("r_normal")), (12, __fn("g_random")), (13, __fn("w_next_uint64")), (14, __fn("w_next_uint32")),
                 (15, __fn("w_next_double"))]:
        if i == which:
            fn = f
    if fn == 0:
        return _nothing()
    ml = __c("calloc", 1, 32)
    __c("Py_IncRef", name)
    __store64(ml, __c("PyUnicode_AsUTF8", name))
    __store64(ml + 8, fn)
    __store32(ml + 16, 130)             # METH_FASTCALL | METH_KEYWORDS
    return __c("PyDescr_NewMethod", type_, ml)


# ---- what networks are made of, for party.torch ------------------------------------------------
# Fused operations on float32 arrays, each with its gradient. CPython calls them directly with
# arrays (and None, and Python numbers). What an argument must be is the caller's to see to
# (party/torch/_fast.py): kinds, shapes, and numbers in order in memory where it says so.

def _helpers():
    """Starts the helper threads, if they are not there yet."""
    if __load64(__extern("pk_pool") + 104) == 0:
        _pool()


def helpers():
    """The same, for _draws.py."""
    _helpers()


def _small(o: int) -> int:
    """A Python whole number known to be small."""
    return __c("PyLong_AsSsize_t", o)


def _f4_bits(o: int) -> int:
    """A Python float as the 32 bits of a float32."""
    tmp = ST + S_NUM
    __storef(tmp, __call("PyFloat_AsDouble", 0, 1, o))
    __c("pk_cast", tmp + 8, tmp, 1, 0, 0, F8 * 16 + F4)
    return __load32(tmp + 8)


def _given(o: int) -> bool:
    return o != __extern("_Py_NoneStruct")


def _nothing() -> int:
    o = __extern("_Py_NoneStruct")
    __c("Py_IncRef", o)
    return o


def _rows_f4(to: int, rows: int, n: int, row: int):
    """A row of n float32 numbers added to each of the rows at `to`."""
    for r in range(rows):
        __c("pk_add_f4", to + r * n * 4, to + r * n * 4, row, n, 4, 4)


# A matrix product shared among the cores. Accelerate gives one product to one of the machine's
# matrix units, unless it is very large; several threads, each with a part of the rows, use all
# of them. A part is a multiple of 128 rows: then every number is worked out exactly as in one
# call (checked: smaller parts change last bits).

G_A = 0
G_B = 8
G_Z = 16
G_TA = 24           # 111 as it lies, 112 turned
G_TB = 32
G_M = 40
G_N = 48
G_K = 56
G_LDA = 64
G_LDB = 72
G_EACH = 80
G_MORE = 88         # added to what is in z


PARTS = 4               # a big product is cut into so many


def gemm_piece(j: int, first: int, count: int):
    m = __load64(j + G_M)
    n = __load64(j + G_N)
    each = __load64(j + G_EACH)
    lda = __load64(j + G_LDA)
    for i in range(first, first + count):
        at = i * each
        rows = each
        if at + rows > m:
            rows = m - at
        move = at * lda * 4
        if __load64(j + G_TA) == 112:
            move = at * 4
        if __load64(j + G_MORE) != 0:
            __c("pk_sgemm_more", 101, __load64(j + G_TA), __load64(j + G_TB), rows, n, __load64(j + G_K), __load64(j + G_A) + move, lda,
                __load64(j + G_B), __load64(j + G_LDB), __load64(j + G_Z) + at * n * 4, n)
        else:
            __c("pk_sgemm", 101, __load64(j + G_TA), __load64(j + G_TB), rows, n, __load64(j + G_K), __load64(j + G_A) + move, lda,
                __load64(j + G_B), __load64(j + G_LDB), __load64(j + G_Z) + at * n * 4, n)


def gemm_columns(j: int, first: int, count: int):
    """Some of the columns of the result: [a][b][z][ta][tb][m][n][k][lda][ldb][columns to a piece][pieces][more]."""
    for i in range(first, first + count):
        each = __load64(j + 80)
        at = i * each
        wide = each
        if i == __load64(j + 88) - 1:           # the last one takes what is left, so that no piece is a small one
            wide = __load64(j + 48) - at
        b = __load64(j + 8) + at * 4
        if __load64(j + 32) == 112:
            b = __load64(j + 8) + at * __load64(j + 72) * 4
        if __load64(j + 96) != 0:
            __c("pk_sgemm_more", 101, __load64(j + 24), __load64(j + 32), __load64(j + 40), wide, __load64(j + 56), __load64(j), __load64(j + 64),
                b, __load64(j + 72), __load64(j + 16) + at * 4, __load64(j + 48))
        else:
            __c("pk_sgemm", 101, __load64(j + 24), __load64(j + 32), __load64(j + 40), wide, __load64(j + 56), __load64(j), __load64(j + 64),
                b, __load64(j + 72), __load64(j + 16) + at * 4, __load64(j + 48))


def _few_rows(more: int, ta: int, tb: int, m: int, n: int, k: int, a: int, lda: int, b: int, ldb: int, z: int) -> bool:
    """A few rows times a big table, as when a network writes one word after the other: nearly all of it is reading
    the table from memory, which several cores do faster than one. The result is cut by its columns. The bits stay
    those of the whole product where the cuts are multiples of 64 with b on its side (112), or of 512 (111), and the
    shape is one of those below; that was tried on thousands of shapes. False when one core does it."""
    _helpers()
    cores = __load64(__extern("pk_pool") + 88) + 1
    if tb == 112:
        if k > 2048:
            return False
        grain = 64
        parts = n * k // 100000
        if parts > n // 64:
            parts = n // 64
    else:
        if m == 1 and n % 512 != 0 and (k > 768 or n % 256 != 0):
            return False
        if m > 2 and n * k < 2000000:           # (so small a table is quicker on one matrix unit)
            return False
        grain = 512
        parts = n // 512
        if parts > 4:
            parts = 4
    if parts > cores:
        parts = cores
    if parts < 2:
        return False
    j = __c("malloc", 104)
    __store64(j, a)
    __store64(j + 8, b)
    __store64(j + 16, z)
    __store64(j + 24, ta)
    __store64(j + 32, tb)
    __store64(j + 40, m)
    __store64(j + 48, n)
    __store64(j + 56, k)
    __store64(j + 64, lda)
    __store64(j + 72, ldb)
    __store64(j + 80, n // parts // grain * grain)
    __store64(j + 88, parts)
    __store64(j + 96, more)
    __c("pk_share", __job("gemm_columns"), j, parts, 1)
    __c("free", j)
    return True


def _gemm(more: int, ta: int, tb: int, m: int, n: int, k: int, a: int, lda: int, b: int, ldb: int, z: int):
    """z = a @ b (or z += a @ b) for float32 tables, z in order."""
    if m < PARTS * 32 and n * k * m >= 1500000 and _few_rows(more, ta, tb, m, n, k, a, lda, b, ldb, z):
        return
    parts = PARTS                       # (two or three are slower than one: the matrix units are shared by several cores)
    if m < PARTS * 32 or m * n * k < 4000000 or (m < 512 and m * n * k < 12000000):
        if more != 0:
            __c("pk_sgemm_more", 101, ta, tb, m, n, k, a, lda, b, ldb, z, n)
        else:
            __c("pk_sgemm", 101, ta, tb, m, n, k, a, lda, b, ldb, z, n)
        return
    each = ((m + parts - 1) // parts + 15) // 16 * 16
    j = __c("malloc", 96)
    __store64(j + G_A, a)
    __store64(j + G_B, b)
    __store64(j + G_Z, z)
    __store64(j + G_TA, ta)
    __store64(j + G_TB, tb)
    __store64(j + G_M, m)
    __store64(j + G_N, n)
    __store64(j + G_K, k)
    __store64(j + G_LDA, lda)
    __store64(j + G_LDB, ldb)
    __store64(j + G_EACH, each)
    __store64(j + G_MORE, more)
    _helpers()
    __c("pk_share", __job("gemm_piece"), j, (m + each - 1) // each, 1)
    __c("free", j)


def _product(t: int, more: int, ta: int, tb: int, m: int, n: int, k: int, a: int, lda: int, b: int, ldb: int, z: int):
    """z = a @ b (or z += a @ b) for tables of float32 or float64, z in order."""
    if t == F4:
        _gemm(more, ta, tb, m, n, k, a, lda, b, ldb, z)
    elif more != 0:
        __call("cblas_dgemm", 2, 0, 1.0, 1.0, 101, ta, tb, m, n, k, a, lda, b, ldb, z, n)
    else:
        __call("cblas_dgemm", 2, 0, 1.0, 0.0, 101, ta, tb, m, n, k, a, lda, b, ldb, z, n)


def n_linear(self: int, args: int, nargs: int) -> int:
    """linear(x, w, b): x @ w.T + b. x is rows of n in order, w is m by n, b is m or None; all
    float32 or all float64. With two dimensions x may also lie on its side."""
    x = __load64(args)
    w = __load64(args + 8)
    b = __load64(args + 16)
    t = __load64(x + TYPE)
    item = __load64(x + ITEM)
    nd = __load64(x + ND)
    n = __load64(w + SHAPE + 8)
    m = __load64(w + SHAPE)
    tmp = ST + S_TMP
    lay = _table(w, tmp)
    ldw = __load64(tmp)
    shape = ST + S_OUT
    rows = 1
    for d in range(nd - 1):
        __store64(shape + d * 8, __load64(x + SHAPE + d * 8))
        rows *= __load64(x + SHAPE + d * 8)
    __store64(shape + nd * 8 - 8, m)
    out = _new(nd, shape, t)
    z = __load64(out + DATA)
    if rows == 0 or m == 0:
        return out
    turned = 112 if lay == 111 else 111
    side = 111
    ldx = n
    if nd == 2 and __load64(x + FLAGS) & 1 == 0:            # a table whose rows do not follow one another: on its side, or copied
        side = _table(x, tmp)
        ldx = __load64(tmp)
        if side == 0:
            x = cast(x, t)
            side = 111
            ldx = n
        else:
            __c("Py_IncRef", x)
    else:
        __c("Py_IncRef", x)
    if n == 0:
        __c("memset", z, 0, rows * m * item)
    elif _given(b):                         # PyTorch starts from the bias and adds the product to it
        row = __load64(b + DATA)
        for r in range(rows):
            __c("memcpy", z + r * m * item, row, m * item)
            if __load64(b + ND) == 2:       # (for addmm: a table to start from, not one row for all)
                row += m * item
        _product(t, 1, side, turned, rows, m, n, __load64(x + DATA), ldx, __load64(w + DATA), ldw, z)
    else:
        _product(t, 0, side, turned, rows, m, n, __load64(x + DATA), ldx, __load64(w + DATA), ldw, z)
    __c("Py_DecRef", x)
    return out


def n_linear_back(self: int, args: int, nargs: int) -> int:
    """linear_back(g, x, w, with_b, wants): the gradients (x, w, b) as a tuple; `wants` has bit 0
    for x, 1 for w, 2 for b, and the others are None. g and x are rows in order."""
    g = __load64(args)
    x = __load64(args + 8)
    w = __load64(args + 16)
    wants = _small(__load64(args + 24))
    tp = __load64(x + TYPE)
    item = __load64(x + ITEM)
    n = __load64(w + SHAPE + 8)
    m = __load64(w + SHAPE)
    rows = __load64(x + SIZE) // n
    tmp = ST + S_TMP
    lay = _table(w, tmp)
    ldw = __load64(tmp)
    t = __c("PyTuple_New", 3)
    gp = __load64(g + DATA)
    if wants & 1:
        gx = _like(x, tp)
        _product(tp, 0, 111, lay, rows, n, m, gp, m, __load64(w + DATA), ldw, __load64(gx + DATA))
        __c("PyTuple_SetItem", t, 0, gx)
    else:
        __c("PyTuple_SetItem", t, 0, _nothing())
    if wants & 2:
        gw = _like(w, tp)
        _product(tp, 0, 112, 111, m, n, rows, gp, m, __load64(x + DATA), n, __load64(gw + DATA))
        __c("PyTuple_SetItem", t, 1, gw)
    else:
        __c("PyTuple_SetItem", t, 1, _nothing())
    if wants & 4:
        gb = _vector(m, tp)
        z = __load64(gb + DATA)
        __c("memset", z, 0, m * item)
        _sum_two(tp, z, gp, m * item, item, 0, item, rows, m)
        __c("PyTuple_SetItem", t, 2, gb)
    else:
        __c("PyTuple_SetItem", t, 2, _nothing())
    return t


# what an attention is made of, as the threads that share it find it
Q_Z = 0             # where the results go, and how far apart those of two heads are
Q_Q = 8             # the three arrays: where each starts
Q_K = 16
Q_V = 24
Q_P = 32            # the probabilities: T by S for each head
Q_SHAPE = 40        # how many heads to a batch
Q_T = 48
Q_S = 56
Q_D = 64
Q_E = 72            # the width of v
Q_SCALE = 80        # -> the factor, a float32
Q_CAUSAL = 88
Q_QSTEPS = 96       # each array's steps: batch, head, row (in bytes), and how far apart rows are (in numbers)
Q_KSTEPS = 128
Q_VSTEPS = 160
Q_G = 192           # going back: the gradient, and where those of q, k and v go
Q_GQ = 200
Q_GK = 208
Q_GV = 216
QCTX = 224


def _att_array(ctx: int, at: int, steps: int, a: int):
    __store64(ctx + at, __load64(a + DATA))
    __store64(ctx + steps, __load64(a + STEP))
    __store64(ctx + steps + 8, __load64(a + STEP + 8))
    __store64(ctx + steps + 16, __load64(a + STEP + 16) // 4)


def _softmax_row(p: int, n: int):
    """Softmax of the n float32 numbers at p, where they are."""
    __c("pk_m_softmax_f4", p, p, n)


def attend(ctx: int, first: int, count: int):
    """The heads first ... of an attention: probabilities, and what they pick from v."""
    heads = __load64(ctx + Q_SHAPE)
    T = __load64(ctx + Q_T)
    S = __load64(ctx + Q_S)
    D = __load64(ctx + Q_D)
    E = __load64(ctx + Q_E)
    causal = __load64(ctx + Q_CAUSAL)
    for i in range(first, first + count):
        b = i // heads
        h = i - b * heads
        q = __load64(ctx + Q_Q) + b * __load64(ctx + Q_QSTEPS) + h * __load64(ctx + Q_QSTEPS + 8)
        k = __load64(ctx + Q_K) + b * __load64(ctx + Q_KSTEPS) + h * __load64(ctx + Q_KSTEPS + 8)
        v = __load64(ctx + Q_V) + b * __load64(ctx + Q_VSTEPS) + h * __load64(ctx + Q_VSTEPS + 8)
        p = __load64(ctx + Q_P) + i * T * S * 4
        __c("pk_sgemm", 101, 111, 112, T, S, D, q, __load64(ctx + Q_QSTEPS + 16), k, __load64(ctx + Q_KSTEPS + 16), p, S)
        __c("pk_scale_f4", p, p, T * S, __load64(ctx + Q_SCALE))
        for r in range(T):
            n = S
            row = p + r * S * 4
            if causal != 0 and r + 1 < S:       # what comes later has no probability, so it is not worked out
                n = r + 1
                __c("memset", row + n * 4, 0, (S - n) * 4)
            _softmax_row(row, n)
        __c("pk_sgemm", 101, 111, 111, T, E, S, p, S, v, __load64(ctx + Q_VSTEPS + 16), __load64(ctx + Q_Z) + i * T * E * 4, E)


def n_attention(self: int, args: int, nargs: int) -> int:
    """attention(q, k, v, scale, causal): (softmax(q @ k.T * scale) @ v, the probabilities). All are
    batches by heads by rows by width; the rows of each may lie apart."""
    q = __load64(args)
    k = __load64(args + 8)
    v = __load64(args + 16)
    ctx = __c("malloc", QCTX + 8)
    __store32(ctx + QCTX, _f4_bits(__load64(args + 24)))
    __store64(ctx + Q_SCALE, ctx + QCTX)
    __store64(ctx + Q_CAUSAL, _small(__load64(args + 32)))
    _att_array(ctx, Q_Q, Q_QSTEPS, q)
    _att_array(ctx, Q_K, Q_KSTEPS, k)
    _att_array(ctx, Q_V, Q_VSTEPS, v)
    B = __load64(q + SHAPE)
    H = __load64(q + SHAPE + 8)
    T = __load64(q + SHAPE + 16)
    S = __load64(k + SHAPE + 16)
    __store64(ctx + Q_SHAPE, H)
    __store64(ctx + Q_T, T)
    __store64(ctx + Q_S, S)
    __store64(ctx + Q_D, __load64(q + SHAPE + 24))
    __store64(ctx + Q_E, __load64(v + SHAPE + 24))
    shape = ST + S_OUT
    __store64(shape, B)
    __store64(shape + 8, H)
    __store64(shape + 16, T)
    __store64(shape + 24, S)
    p = _new(4, shape, F4)
    __store64(shape + 24, __load64(v + SHAPE + 24))
    out = _new(4, shape, F4)
    __store64(ctx + Q_P, __load64(p + DATA))
    __store64(ctx + Q_Z, __load64(out + DATA))
    _heads(__job("attend"), ctx, B * H, T * S)
    __c("free", ctx)
    t = __c("PyTuple_New", 2)
    __c("PyTuple_SetItem", t, 0, out)
    __c("PyTuple_SetItem", t, 1, p)
    return t


def _heads(fn: int, ctx: int, count: int, work: int):
    """fn over `count` heads, on all the cores when together they are worth it."""
    if count > 1 and count * work >= 16384:
        _helpers()
        __c("pk_share", fn, ctx, count, 1)
    else:
        __c("pk_go", fn, ctx, 0, count)


def attend_back(ctx: int, first: int, count: int):
    heads = __load64(ctx + Q_SHAPE)
    T = __load64(ctx + Q_T)
    S = __load64(ctx + Q_S)
    D = __load64(ctx + Q_D)
    E = __load64(ctx + Q_E)
    causal = __load64(ctx + Q_CAUSAL)
    room = __c("malloc", T * S * 4)
    for i in range(first, first + count):
        b = i // heads
        h = i - b * heads
        q = __load64(ctx + Q_Q) + b * __load64(ctx + Q_QSTEPS) + h * __load64(ctx + Q_QSTEPS + 8)
        k = __load64(ctx + Q_K) + b * __load64(ctx + Q_KSTEPS) + h * __load64(ctx + Q_KSTEPS + 8)
        v = __load64(ctx + Q_V) + b * __load64(ctx + Q_VSTEPS) + h * __load64(ctx + Q_VSTEPS + 8)
        p = __load64(ctx + Q_P) + i * T * S * 4
        g = __load64(ctx + Q_G) + i * T * E * 4
        __c("pk_sgemm", 101, 112, 111, S, E, T, p, S, g, E, __load64(ctx + Q_GV) + i * S * E * 4, E)
        __c("pk_sgemm", 101, 111, 112, T, S, E, g, E, v, __load64(ctx + Q_VSTEPS + 16), room, S)
        for r in range(T):
            n = S
            row = r * S * 4
            if causal != 0 and r + 1 < S:
                n = r + 1
                __c("memset", room + row + n * 4, 0, (S - n) * 4)
            __c("pk_softmax_back_f4", room + row, room + row, p + row, n)
        __c("pk_scale_f4", room, room, T * S, __load64(ctx + Q_SCALE))
        __c("pk_sgemm", 101, 111, 111, T, D, S, room, S, k, __load64(ctx + Q_KSTEPS + 16), __load64(ctx + Q_GQ) + i * T * D * 4, D)
        __c("pk_sgemm", 101, 112, 111, S, D, T, room, S, q, __load64(ctx + Q_QSTEPS + 16), __load64(ctx + Q_GK) + i * S * D * 4, D)
    __c("free", room)


def n_attention_back(self: int, args: int, nargs: int) -> int:
    """attention_back(g, q, k, v, p, scale, causal): the gradients (q, k, v). g is in order."""
    g = __load64(args)
    q = __load64(args + 8)
    k = __load64(args + 16)
    v = __load64(args + 24)
    p = __load64(args + 32)
    ctx = __c("malloc", QCTX + 8)
    __store32(ctx + QCTX, _f4_bits(__load64(args + 40)))
    __store64(ctx + Q_SCALE, ctx + QCTX)
    __store64(ctx + Q_CAUSAL, _small(__load64(args + 48)))
    _att_array(ctx, Q_Q, Q_QSTEPS, q)
    _att_array(ctx, Q_K, Q_KSTEPS, k)
    _att_array(ctx, Q_V, Q_VSTEPS, v)
    __store64(ctx + Q_P, __load64(p + DATA))
    __store64(ctx + Q_G, __load64(g + DATA))
    H = __load64(q + SHAPE + 8)
    T = __load64(q + SHAPE + 16)
    S = __load64(k + SHAPE + 16)
    __store64(ctx + Q_SHAPE, H)
    __store64(ctx + Q_T, T)
    __store64(ctx + Q_S, S)
    __store64(ctx + Q_D, __load64(q + SHAPE + 24))
    __store64(ctx + Q_E, __load64(v + SHAPE + 24))
    gq = _like(q, F4)
    gk = _like(k, F4)
    gv = _like(v, F4)
    __store64(ctx + Q_GQ, __load64(gq + DATA))
    __store64(ctx + Q_GK, __load64(gk + DATA))
    __store64(ctx + Q_GV, __load64(gv + DATA))
    _heads(__job("attend_back"), ctx, __load64(q + SHAPE) * H, T * S)
    __c("free", ctx)
    t = __c("PyTuple_New", 3)
    __c("PyTuple_SetItem", t, 0, gq)
    __c("PyTuple_SetItem", t, 1, gk)
    __c("PyTuple_SetItem", t, 2, gv)
    return t


def n_embed(self: int, args: int, nargs: int) -> int:
    """embed(w, idx): the rows of w (in order) that idx (64-bit whole numbers, in order) names; None
    when one is not there."""
    w = __load64(args)
    idx = __load64(args + 8)
    have = __load64(w + SHAPE)
    width = __load64(w + SHAPE + 8)
    nd = __load64(idx + ND)
    size = __load64(idx + SIZE)
    p = __load64(idx + DATA)
    for i in range(size):
        at = __load64(p + i * 8)
        if at < 0 or at >= have:
            return _nothing()
    shape = ST + S_OUT
    for d in range(nd):
        __store64(shape + d * 8, __load64(idx + SHAPE + d * 8))
    __store64(shape + nd * 8, width)
    out = _new(nd + 1, shape, __load64(w + TYPE))
    z = __load64(out + DATA)
    src = __load64(w + DATA)
    row = width * __load64(w + ITEM)
    for i in range(size):
        __c("memcpy", z + i * row, src + __load64(p + i * 8) * row, row)
    return out


def n_embed_back(self: int, args: int, nargs: int) -> int:
    """embed_back(g, idx, w): zeros like w (float32 or float64) with each row of g added to the row idx names."""
    g = __load64(args)
    idx = __load64(args + 8)
    w = __load64(args + 16)
    t = __load64(w + TYPE)
    item = __load64(w + ITEM)
    out = _like(w, t)
    z = __load64(out + DATA)
    width = __load64(out + SHAPE + 8)
    __c("memset", z, 0, __load64(out + SIZE) * item)
    p = __load64(idx + DATA)
    src = __load64(g + DATA)
    add = __extern("pk_add_f4") if t == F4 else __extern("pk_add_f8")
    for i in range(__load64(idx + SIZE)):
        row = z + __load64(p + i * 8) * width * item
        __c("pk_go", add, row, row, src + i * width * item, width, item, item)
    return out


def n_choose(self: int, args: int, nargs: int) -> int:
    """choose(mask, a, b): a where the mask is true and b where it is not, for arrays of one kind of
    number; a and b may also be arrays of one number. All three spread to one shape; None when
    they do not go together."""
    nd = 0
    shape = ST + S_OUT
    for d in range(MOST):
        __store64(shape + d * 8, 1)
    for i in range(3):
        n = __load64(__load64(args + i * 8) + ND)
        if n > nd:
            nd = n
    for i in range(3):
        a = __load64(args + i * 8)
        off = nd - __load64(a + ND)
        for d in range(__load64(a + ND)):
            n = __load64(a + SHAPE + d * 8)
            have = __load64(shape + (d + off) * 8)
            if have == 1:
                __store64(shape + (d + off) * 8, n)
            elif n != 1 and n != have:
                return _nothing()
    mask = __load64(args)
    x = __load64(args + 8)
    y = __load64(args + 16)
    out = _new(nd, shape, __load64(x + TYPE))
    if __load64(out + SIZE) == 0:
        return out
    steps = ST + S_XS
    _spread(steps, nd, __load64(y + ND), y + SHAPE, y + STEP)
    t = __load64(x + TYPE)
    _nd(0, _cast_fn(t, t), nd, out + SHAPE, __load64(out + DATA), out + STEP, __load64(y + DATA), steps, 0, 0)
    # then a over it, where the mask says so: the loop takes [to][mask][a]
    _spread(steps, nd, __load64(mask + ND), mask + SHAPE, mask + STEP)
    _spread(ST + S_YS, nd, __load64(x + ND), x + SHAPE, x + STEP)
    _nd(2, __load64(__extern("pk_puts") + __load64(x + ITEM) * 8), nd, out + SHAPE, __load64(out + DATA), out + STEP,
        __load64(mask + DATA), steps, __load64(x + DATA), ST + S_YS)
    return out


# Sums in PyTorch's order. It puts the dimensions in an order of its own (those that are summed
# first, then by how far apart their numbers are), makes one of those that follow one another,
# and adds up the first two at a time; which loop does that depends on which lies in order.

def _sum_two(t: int, z: int, x: int, xs0: int, xs1: int, zs0: int, zs1: int, n0: int, n1: int):
    """The innermost two dimensions: x's and z's steps along them, and their sizes."""
    item = _item(t)
    f4 = t == F4
    if zs0 != 0 and zs1 == 0:           # the one that is summed comes first
        xs0, xs1 = xs1, xs0
        zs0, zs1 = zs1, zs0
        n0, n1 = n1, n0
    if zs0 != 0:                        # nothing is summed: each number goes to one of its own
        for j in range(n1):
            for i in range(n0):
                p = z + j * zs1 + i * zs0
                __c("pk_go", __extern("pk_s_col_f4") if f4 else __extern("pk_s_col_f8"), p, x + j * xs1 + i * xs0, 0, 1)
        return
    lanes = 32 // item                  # what PyTorch takes for a vector
    if xs0 == item:
        row = __extern("pk_s_row_f4") if f4 else __extern("pk_s_row_f8")
        for j in range(n1):
            __c("pk_go", row, z + j * zs1, x + j * xs1, n0)
        return
    col = __extern("pk_s_col_f4") if f4 else __extern("pk_s_col_f8")
    j = 0
    if xs1 == item and zs1 == item:
        four = __extern("pk_s_vecs_f4") if f4 else __extern("pk_s_vecs_f8")
        one_ = __extern("pk_s_vec_f4") if f4 else __extern("pk_s_vec_f8")
        while j + 4 * lanes <= n1:
            __c("pk_go", four, z + j * item, x + j * item, xs0, n0)
            j += 4 * lanes
        while j + lanes <= n1:
            __c("pk_go", one_, z + j * item, x + j * item, xs0, n0)
            j += lanes
    elif not (xs0 < xs1):
        cols = __extern("pk_s_cols_f4") if f4 else __extern("pk_s_cols_f8")
        while j + 4 <= n1:
            __c("pk_go", cols, z + j * zs1, x + j * xs1, xs0, n0, xs1, zs1)
            j += 4
    while j < n1:
        __c("pk_go", col, z + j * zs1, x + j * xs1, xs0, n0)
        j += 1


def _sum_all(t: int, z: int, zstep: int, x: int, xstep: int, shape: int, nd: int):
    """Every number of x (its steps at `xstep`) added to the place in z its steps (at `zstep`, 0
    where it is summed) lead to. z holds zeros. The three lists are used up."""
    # the order: what is summed first, then by the steps of z, then by those of x
    for i in range(1, nd):
        k = i
        while k > 0:
            a = k - 1
            za = __load64(zstep + a * 8)
            zk = __load64(zstep + k * 8)
            xa = __load64(xstep + a * 8)
            xk = __load64(xstep + k * 8)
            swap = False
            if (za == 0) != (zk == 0):
                swap = zk == 0
            elif za != zk and za != 0:
                swap = za > zk
            elif xa != 0 and xk != 0 and xa != xk:
                swap = xa > xk
            elif xa == xk and __load64(shape + a * 8) > __load64(shape + k * 8):
                swap = True
            if not swap:
                break
            for at in [zstep, xstep, shape]:
                v = __load64(at + a * 8)
                __store64(at + a * 8, __load64(at + k * 8))
                __store64(at + k * 8, v)
            k = a
    # dimensions that follow one another are one
    m = 0
    for d in range(1, nd):
        n = __load64(shape + m * 8)
        w = __load64(shape + d * 8)
        one_ = n == 1 or w == 1
        if one_ or (n * __load64(zstep + m * 8) == __load64(zstep + d * 8) and n * __load64(xstep + m * 8) == __load64(xstep + d * 8)):
            if n == 1:
                __store64(zstep + m * 8, __load64(zstep + d * 8))
                __store64(xstep + m * 8, __load64(xstep + d * 8))
            __store64(shape + m * 8, n * w)
        else:
            m += 1
            __store64(shape + m * 8, w)
            __store64(zstep + m * 8, __load64(zstep + d * 8))
            __store64(xstep + m * 8, __load64(xstep + d * 8))
    nd = m + 1
    n1 = 1
    xs1 = 0
    zs1 = 0
    if nd > 1:
        n1 = __load64(shape + 8)
        xs1 = __load64(xstep + 8)
        zs1 = __load64(zstep + 8)
    count = [0] * 8
    while True:
        _sum_two(t, z, x, __load64(xstep), xs1, __load64(zstep), zs1, __load64(shape), n1)
        d = 2
        while d < nd:
            count[d] += 1
            n = __load64(shape + d * 8)
            x += __load64(xstep + d * 8)
            z += __load64(zstep + d * 8)
            if count[d] < n:
                break
            x -= __load64(xstep + d * 8) * n
            z -= __load64(zstep + d * 8) * n
            count[d] = 0
            d += 1
        if d >= nd:
            break


def sum_piece(j: int, first: int, count: int):
    """One thread's part of a long row (PyTorch gives each thread an equal one)."""
    each = __load64(j + 8)
    n = __load64(j + 16)
    for i in range(first, first + count):
        a = i * each
        b = a + each
        if b > n:
            b = n
        if a < b:
            __c("pk_go", __load64(j), __load64(j + 24) + i * __load64(j + 32), __load64(j + 40) + a * __load64(j + 32), b - a)


def n_sum(self: int, args: int, nargs: int) -> int:
    return _sum_over(__load64(args), _small(__load64(args + 8)), _small(__load64(args + 16)))


def _sum_over(x: int, mask: int, threads: int) -> int:
    """sum(x, mask, threads): x (float32 or float64) summed over the dimensions whose bit is set in
    `mask`, as PyTorch sums it when it has this many threads."""
    t = __load64(x + TYPE)
    item = __load64(x + ITEM)
    nd = __load64(x + ND)
    size = __load64(x + SIZE)
    room = __c("malloc", 320)           # shape, z's steps, x's steps: 8 of each; then a job
    od = 0
    shape = ST + S_OUT
    for d in range(nd):
        if (mask >> d) & 1 == 0:
            __store64(shape + od * 8, __load64(x + SHAPE + d * 8))
            od += 1
    out = _new(od, shape, t)
    z = __load64(out + DATA)
    __c("memset", z, 0, __load64(out + SIZE) * item)
    if size == 0:
        __c("free", room)
        return out
    if od == 0 and __load64(x + FLAGS) == 1:
        row = __extern("pk_s_row_f4") if t == F4 else __extern("pk_s_row_f8")
        if size < 32768 or threads < 2:
            __c("pk_go", row, z, __load64(x + DATA), size)
        else:
            parts = (size + 32767) // 32768
            if parts > threads:
                parts = threads
            sums = __c("calloc", threads + 4, item)
            job = room + 192
            __store64(job, row)
            __store64(job + 8, (size + parts - 1) // parts)
            __store64(job + 16, size)
            __store64(job + 24, sums)
            __store64(job + 32, item)
            __store64(job + 40, __load64(x + DATA))
            _helpers()
            __c("pk_share", __job("sum_piece"), job, parts, 1)
            __c("pk_go", row, z, sums, threads)
            __c("free", sums)
        __c("free", room)
        return out
    step = item
    for d in range(nd - 1, -1, -1):     # z's steps, as if the summed dimensions were not there
        __store64(room + d * 8, __load64(x + SHAPE + d * 8))
        __store64(room + 128 + d * 8, __load64(x + STEP + d * 8))
        if (mask >> d) & 1:
            __store64(room + 64 + d * 8, 0)
        else:
            __store64(room + 64 + d * 8, step)
            step *= __load64(x + SHAPE + d * 8)
    # PyTorch counts its dimensions from the last
    for d in range(nd // 2):
        for base in [room, room + 64, room + 128]:
            v = __load64(base + d * 8)
            __store64(base + d * 8, __load64(base + (nd - 1 - d) * 8))
            __store64(base + (nd - 1 - d) * 8, v)
    _sum_all(t, z, room + 64, __load64(x + DATA), room + 128, room, nd)
    __c("free", room)
    return out


# A loop shared among the cores: what each piece is told (pk_job in _front.types.s).

def _pick(t: int, f4: int, f8: int) -> int:
    """The loop for this kind of float."""
    return f4 if t == F4 else f8


def _job(fn: int, count_at: int):
    """Begins one: the loop, and which of its arguments is the count."""
    j = ST + S_JOB
    __store64(j, fn)
    __store64(j + 8, count_at)
    for i in range(16):
        __store64(j + 16 + i * 8, 0)
    __store64(j + 144, 0)


def _arg(i: int, base: int, step: int):
    """Argument i: where it starts, and how far it moves for each row."""
    __store64(ST + S_JOB + 16 + i * 8, base)
    __store64(ST + S_JOB + 80 + i * 8, step)


def _job_float(o: int, t: int):
    """The float a job hands to its loop, from a Python one, as the loop's kind."""
    if t == F4:
        __store64(ST + S_JOB + 144, _f4_bits(o))
    else:
        __storef(ST + S_JOB + 144, __call("PyFloat_AsDouble", 0, 1, o))


def _run_job(rows: int, work: int):
    """Runs it over `rows` rows, each `work` numbers' worth: on all the cores when that is enough."""
    total = rows * work
    if total < 8192 or rows < 2:
        __c("pk_job", ST + S_JOB, 0, rows)
        return
    _helpers()
    each = 4096 // work + 1             # rows to a piece
    if each * 12 < rows:
        each = rows // 12 + 1
    __c("pk_share", __extern("pk_job"), ST + S_JOB, rows, each)


def _net_loop(code: int, t: int) -> int:
    """The loop (to, x, n) of a function networks use, by number."""
    if code == 1:
        return _pick(t, __extern("pk_n_gelu"), __extern("pk_n_gelu_f8"))
    if code == 2:
        return __extern("pk_n_gelu_tanh")
    if code == 3:
        return _pick(t, __extern("pk_n_silu"), __extern("pk_n_silu_f8"))
    return _pick(t, __extern("pk_n_relu"), __extern("pk_n_relu_f8"))


def _net_back(code: int, t: int) -> int:
    """The loop (to, g, x or the result, n) of its gradient."""
    if code == 1:
        return _pick(t, __extern("pk_n_gelu_back"), __extern("pk_n_gelu_back_f8"))
    if code == 2:
        return __extern("pk_n_gelu_back_tanh")
    if code == 3:
        return _pick(t, __extern("pk_n_silu_back"), __extern("pk_n_silu_back_f8"))
    if code == 4:
        return _pick(t, __extern("pk_n_relu_back"), __extern("pk_n_relu_back_f8"))
    if code == 5:
        return _pick(t, __extern("pk_n_sigmoid_back"), __extern("pk_n_sigmoid_back_f8"))
    return _pick(t, __extern("pk_n_tanh_back"), __extern("pk_n_tanh_back_f8"))


def n_map(self: int, args: int, nargs: int) -> int:
    """map(code, x): the function with this number of every number of x, which is in order."""
    x = __load64(args + 8)
    t = __load64(x + TYPE)
    item = __load64(x + ITEM)
    out = _like(x, t)
    _job(_net_loop(_small(__load64(args)), t), 2)
    _arg(0, __load64(out + DATA), item)
    _arg(1, __load64(x + DATA), item)
    _run_numbers(__load64(x + SIZE), 4096, _small(__load64(args)) < 3)
    return out


def n_map_back(self: int, args: int, nargs: int) -> int:
    """map_back(code, g, x): its gradient; x is the operand or the result, as the loop has it."""
    g = __load64(args + 8)
    x = __load64(args + 16)
    t = __load64(x + TYPE)
    item = __load64(x + ITEM)
    out = _like(x, t)
    _job(_net_back(_small(__load64(args)), t), 3)
    _arg(0, __load64(out + DATA), item)
    _arg(1, __load64(g + DATA), item)
    _arg(2, __load64(x + DATA), item)
    _run_numbers(__load64(x + SIZE), 4096 if _small(__load64(args)) < 3 else 16384, False)
    return out


def _run_numbers(n: int, each: int, gelu: bool):
    """Runs a job over n numbers, in pieces of about `each` when there are enough of them. The loops
    work out the last few numbers of a piece (n % 8 of them) another way, as PyTorch's do, so where a
    piece ends shows in the last bit: a piece ends where PyTorch's threads' shares do, or at a
    multiple of 16 in between. (It gives gelu to all its threads at once.)"""
    if n < each * 2:
        __c("pk_job", ST + S_JOB, 0, n)
        return
    threads = __load64(ST + S_THREADS)
    shares = (n + 32767) // 32768
    if gelu and n > 16384:
        shares = threads
    if shares > threads:
        shares = threads
    _helpers()
    share = (n + shares - 1) // shares
    if shares == 1 or share % 16 == 0:
        if n > each * 16:
            each = n // 16 // 16 * 16 + 16
        if shares > 1 and share % each != 0:
            each = share
    else:
        each = share
    __c("pk_share", __extern("pk_job"), ST + S_JOB, n, each)


def _one_at_a_time(code: int, t: int) -> int:
    """For the functions whose last few numbers PyTorch leaves to the C library: that function."""
    if code == 12:
        return __extern("sinh")
    if code == 13:
        return __extern("cosh")
    if code == 15:
        return __extern("atanhf") if t == F4 else __extern("atanh")
    if code == 18:
        return __extern("exp2f") if t == F4 else __extern("exp2")
    if code == 19:
        return __extern("pk_one_sigmoid_f4") if t == F4 else __extern("pk_one_sigmoid_f8")
    return 0


def n_math(self: int, args: int, nargs: int) -> int:
    return _mathematics(_small(__load64(args)), __load64(args + 8))


def _mathematics(code: int, x: int) -> int:
    """math(code, x): the function with this number (the table pk_math) of every number of x,
    float32 or float64 and in order, as PyTorch has it."""
    t = __load64(x + TYPE)
    item = __load64(x + ITEM)
    out = _like(x, t)
    n = __load64(x + SIZE)
    _job(__load64(__extern("pk_math") + code * 16 + (0 if t == F4 else 8)), 2)
    _arg(0, __load64(out + DATA), item)
    _arg(1, __load64(x + DATA), item)
    one_ = _one_at_a_time(code, t)
    if one_ != 0:                       # what is left over of 32 bytes PyTorch does one number at a time
        last = n % (32 // item)
        n -= last
        each = __extern("pk_each_f4") if t == F4 else __extern("pk_each_f8")
        __c("pk_go", each, __load64(out + DATA) + n * item, __load64(x + DATA) + n * item, last, one_)
    if n < 8192:
        __c("pk_job", ST + S_JOB, 0, n)
    else:
        _helpers()
        __c("pk_share", __extern("pk_job"), ST + S_JOB, n, 4096 if n < 65536 else n // 16 // 16 * 16 + 16)
    return out


def soft_rows(j: int, first: int, count: int):
    n = __load64(j + 8)
    step = __load64(j + 16)
    for r in range(first, first + count):
        __c("pk_go", __load64(j), __load64(j + 24) + r * step, __load64(j + 32) + r * step, n)


def n_softmax(self: int, args: int, nargs: int) -> int:
    """softmax(x) along the last dimension of x, float32 or float64 and in order."""
    x = __load64(args)
    t = __load64(x + TYPE)
    n = __load64(x + SHAPE + __load64(x + ND) * 8 - 8)
    out = _like(x, t)
    j = ST + S_JOB
    __store64(j, __extern("pk_m_softmax_f4") if t == F4 else __extern("pk_m_softmax_f8"))
    __store64(j + 8, n)
    __store64(j + 16, n * __load64(x + ITEM))
    __store64(j + 24, __load64(out + DATA))
    __store64(j + 32, __load64(x + DATA))
    rows = __load64(x + SIZE) // n
    if rows * n < 16384 or rows < 2:
        soft_rows(j, 0, rows)
    else:
        _helpers()
        each = 4096 // n + 1
        if each * 12 < rows:
            each = rows // 12 + 1
        __c("pk_share", __job("soft_rows"), j, rows, each)
    return out


def n_threads(self: int, args: int, nargs: int) -> int:
    """threads(n): how many threads PyTorch would have. Some last bits depend on it."""
    __store64(ST + S_THREADS, _small(__load64(args)))
    return _nothing()


def n_log_softmax(self: int, args: int, nargs: int) -> int:
    """log_softmax(x) along the last dimension; x is in order."""
    x = __load64(args)
    n = __load64(x + SHAPE + __load64(x + ND) * 8 - 8)
    t = __load64(x + TYPE)
    out = _like(x, t)
    _log_softmax(t, __load64(out + DATA), __load64(x + DATA), __load64(x + SIZE) // n, n)
    return out


def _log_softmax(t: int, z: int, x: int, rows: int, n: int):
    item = _item(t)
    _job(_pick(t, __extern("pk_n_log_softmax"), __extern("pk_n_log_softmax_f8")), 2)
    _arg(0, z, n * item)
    _arg(1, x, n * item)
    _arg(3, n, 0)
    _run_job(rows, n)


def n_soft_back(self: int, args: int, nargs: int) -> int:
    """soft_back(log, g, y): the gradient of softmax (log 0) or log_softmax (1) from its result y."""
    g = __load64(args + 8)
    y = __load64(args + 16)
    n = __load64(y + SHAPE + __load64(y + ND) * 8 - 8)
    t = __load64(y + TYPE)
    item = __load64(y + ITEM)
    out = _like(y, t)
    _job(_pick(t, __extern("pk_n_log_softmax_back"), __extern("pk_n_log_softmax_back_f8")) if _small(__load64(args)) != 0 else _pick(t, __extern("pk_n_softmax_back"), __extern("pk_n_softmax_back_f8")), 3)
    _arg(0, __load64(out + DATA), n * item)
    _arg(1, __load64(g + DATA), n * item)
    _arg(2, __load64(y + DATA), n * item)
    _arg(4, n, 0)
    _run_job(__load64(y + SIZE) // n, n)
    return out


def n_cross_entropy(self: int, args: int, nargs: int) -> int:
    """cross_entropy(x, t, ignore, mean): (the loss, the log-probabilities, how many rows counted);
    None when a target names no class. x is rows of scores, t a 64-bit whole number for each."""
    x = __load64(args)
    rows = __load64(x + SHAPE)
    n = __load64(x + SHAPE + 8)
    t = __load64(x + TYPE)
    logp = _like(x, t)
    _log_softmax(t, __load64(logp + DATA), __load64(x + DATA), rows, n)
    loss = _new(0, 0, t)
    room = __load64(loss + DATA)
    count = __c("pk_go", _pick(t, __extern("pk_t_nll"), __extern("pk_t_nll_f8")), __load64(logp + DATA), __load64(__load64(args + 8) + DATA), rows, n, _small(__load64(args + 16)), room)
    if count < 0:
        __c("Py_DecRef", loss)
        __c("Py_DecRef", logp)
        return _nothing()
    if _small(__load64(args + 24)) != 0:
        __c("pk_go", _pick(t, __extern("pk_t_over"), __extern("pk_t_over_f8")), room, room, count)
    return _tuple3(loss, logp, __c("PyLong_FromLongLong", count))


def n_cross_entropy_back(self: int, args: int, nargs: int) -> int:
    """cross_entropy_back(logp, t, ignore, scale): the gradient for x."""
    logp = __load64(args)
    t = __load64(logp + TYPE)
    item = __load64(logp + ITEM)
    out = _like(logp, t)
    n = __load64(logp + SHAPE + 8)
    _job(_pick(t, __extern("pk_n_cross_entropy_back"), __extern("pk_n_cross_entropy_back_f8")), 3)
    _arg(0, __load64(out + DATA), n * item)
    _arg(1, __load64(logp + DATA), n * item)
    _arg(2, __load64(__load64(args + 8) + DATA), 8)
    _arg(4, n, 0)
    _arg(5, _small(__load64(args + 16)), 0)
    _job_float(__load64(args + 24), t)
    _run_job(__load64(logp + SHAPE), n)
    return out


def n_layer_norm(self: int, args: int, nargs: int) -> int:
    """layer_norm(x, width, weight, bias, eps): (the result, the mean of each row, 1 / its spread)."""
    x = __load64(args)
    n = _small(__load64(args + 8))
    w = __load64(args + 16)
    b = __load64(args + 24)
    rows = __load64(x + SIZE) // n
    t = __load64(x + TYPE)
    item = __load64(x + ITEM)
    out = _like(x, t)
    mean = _vector(rows, t)
    spread = _vector(rows, t)
    _job(_pick(t, __extern("pk_n_layer_norm"), __extern("pk_n_layer_norm_f8")), 2)
    _arg(0, __load64(out + DATA), n * item)
    _arg(1, __load64(x + DATA), n * item)
    _arg(3, n, 0)
    _arg(4, __load64(w + DATA) if _given(w) else 0, 0)
    _arg(5, __load64(b + DATA) if _given(b) else 0, 0)
    _arg(6, __load64(mean + DATA), item)
    _arg(7, __load64(spread + DATA), item)
    _job_float(__load64(args + 32), t)
    _run_job(rows, n)
    return _tuple3(out, mean, spread)


def _tuple3(a: int, b: int, c: int) -> int:
    t = __c("PyTuple_New", 3)
    __c("PyTuple_SetItem", t, 0, a)
    __c("PyTuple_SetItem", t, 1, b)
    __c("PyTuple_SetItem", t, 2, c)
    return t


def norm_piece(j: int, first: int, count: int):
    """One thread's rows of a layer norm's way back, with sums of its own for the weights and the bias."""
    n = __load64(j)
    item = __load64(j + 72)
    each = __load64(j + 8)
    rows = __load64(j + 16)
    for i in range(first, first + count):
        a = i * each
        b = a + each
        if b > rows:
            b = rows
        if a < b:
            own = j + 128 + i * 32
            __store64(own, __load64(j + 56) + a * item)
            __store64(own + 8, __load64(j + 64) + a * item)
            __c("pk_go", __load64(j + 80), __load64(j + 24) + a * n * item, __load64(j + 32) + a * n * item, __load64(j + 40) + a * n * item, b - a, n, __load64(j + 48), own)


def n_layer_norm_back(self: int, args: int, nargs: int) -> int:
    """layer_norm_back(g, x, width, weight, bias, mean, spread): the gradients (x, weight, bias)."""
    g = __load64(args)
    x = __load64(args + 8)
    n = _small(__load64(args + 16))
    w = __load64(args + 24)
    b = __load64(args + 32)
    t = __load64(x + TYPE)
    item = __load64(x + ITEM)
    out = _like(x, t)
    rows = __load64(x + SIZE) // n
    parts = __load64(ST + S_THREADS)        # each of PyTorch's threads adds up its own rows; then the sums are added
    if parts > rows:
        parts = rows
    j = __c("calloc", 1, 128 + parts * 32)
    __store64(j, n)
    __store64(j + 8, (rows + parts - 1) // parts)
    __store64(j + 72, item)
    __store64(j + 80, _pick(t, __extern("pk_n_layer_norm_back"), __extern("pk_n_layer_norm_back_f8")))
    add = _pick(t, __extern("pk_add_f4"), __extern("pk_add_f8"))
    __store64(j + 16, rows)
    __store64(j + 24, __load64(out + DATA))
    __store64(j + 32, __load64(g + DATA))
    __store64(j + 40, __load64(x + DATA))
    __store64(j + 48, __load64(w + DATA) if _given(w) else 0)
    __store64(j + 56, __load64(__load64(args + 40) + DATA))
    __store64(j + 64, __load64(__load64(args + 48) + DATA))
    sums = __c("calloc", parts * 2 * n + 16, item)
    for i in range(parts):
        if _given(w):
            __store64(j + 128 + i * 32 + 16, sums + i * 2 * n * item)
        if _given(b):
            __store64(j + 128 + i * 32 + 24, sums + (i * 2 + 1) * n * item)
    if rows * n < 16384:
        __c("pk_go", __job("norm_piece"), j, 0, parts)
    else:
        _helpers()
        __c("pk_share", __job("norm_piece"), j, parts, 1)
    gw = _nothing()
    gb = _nothing()
    if _given(w):
        gw = _vector(n, t)
        __c("memcpy", __load64(gw + DATA), sums, n * item)
        for i in range(1, parts):
            __c("pk_go", add, __load64(gw + DATA), __load64(gw + DATA), sums + i * 2 * n * item, n, item, item)
    if _given(b):
        gb = _vector(n, t)
        __c("memcpy", __load64(gb + DATA), sums + n * item, n * item)
        for i in range(1, parts):
            __c("pk_go", add, __load64(gb + DATA), __load64(gb + DATA), sums + (i * 2 + 1) * n * item, n, item, item)
    __c("free", sums)
    __c("free", j)
    return _tuple3(out, gw, gb)


def n_adam(self: int, args: int, nargs: int) -> int:
    """adam(p, g, m, v, largest or None, constants): one step, in place. The constants are bytes, as the loop has them."""
    top = __load64(args + 32)
    n = __load64(__load64(args) + SIZE)
    t = __load64(__load64(args) + TYPE)
    item = __load64(__load64(args) + ITEM)
    _job(_pick(t, __extern("pk_n_adam"), __extern("pk_n_adam_f8")), 5)
    for i in range(4):
        _arg(i, __load64(__load64(args + i * 8) + DATA), item)
    if _given(top):
        _arg(4, __load64(top + DATA), item)
    _arg(6, __c("PyBytes_AsString", __load64(args + 40)), 0)
    _run_numbers(n, 8192, False)
    return _nothing()


def n_sgd(self: int, args: int, nargs: int) -> int:
    """sgd(p, g, momentum or None, constants): one step, in place."""
    buf = __load64(args + 16)
    t = __load64(__load64(args) + TYPE)
    item = __load64(__load64(args) + ITEM)
    _job(_pick(t, __extern("pk_n_sgd"), __extern("pk_n_sgd_f8")), 3)
    _arg(0, __load64(__load64(args) + DATA), item)
    _arg(1, __load64(__load64(args + 8) + DATA), item)
    if _given(buf):
        _arg(2, __load64(buf + DATA), item)
    _arg(4, __c("PyBytes_AsString", __load64(args + 24)), 0)
    _run_numbers(__load64(__load64(args) + SIZE), 16384, False)
    return _nothing()


def n_fused(self: int, args: int, nargs: int) -> int:
    """fused(what, x, y, z, a): 0 x + a * y, 1 from x towards y by a, 2 x + a * y * z, each as
    PyTorch works it out. x, y and z are in order, of one shape, float32 or float64; z may be None."""
    what = _small(__load64(args))
    x = __load64(args + 8)
    y = __load64(args + 16)
    t = __load64(x + TYPE)
    out = _like(x, t)
    item = __load64(x + ITEM)
    room = __c("malloc", 32)
    a = __call("PyFloat_AsDouble", 0, 1, __load64(args + 32))
    __storef(room + 16, a)
    __c("pk_cast", room, room + 16, 1, 0, 0, F8 * 16 + t)
    z = __load64(out + DATA)
    n = __load64(x + SIZE)
    if what == 0:
        __c("pk_go", __extern("pk_axpy_f4") if t == F4 else __extern("pk_axpy_f8"), z, __load64(x + DATA), __load64(y + DATA), n, room)
    elif what == 1:                 # 1 - a is worked out in the numbers' own kind
        __c("pk_t_rest", room, t)
        __c("pk_go", __extern("pk_lerp_f4") if t == F4 else __extern("pk_lerp_f8"), z, __load64(x + DATA), __load64(y + DATA), n, room)
    else:
        __c("pk_go", __extern("pk_addcmul_f4") if t == F4 else __extern("pk_addcmul_f8"), z, __load64(x + DATA), __load64(y + DATA), __load64(__load64(args + 24) + DATA), n, room)
    __c("free", room)
    return out


def _builtin(t: int, at: int, name: int, fn: int) -> int:
    ml = __c("calloc", 1, 32)
    __store64(ml, name)
    __store64(ml + 8, fn)
    __store32(ml + 16, 128)             # METH_FASTCALL
    __c("PyTuple_SetItem", t, at, __c("PyCFunction_NewEx", ml, 0, 0))
    return at + 1


def net_loops() -> int:
    """For Python: the addresses of the loops of _front.conv.s, for net()."""
    t = __c("PyTuple_New", 19)
    __c("PyTuple_SetItem", t, 0, __c("PyLong_FromLongLong", __extern("pk_c_conv2d")))
    __c("PyTuple_SetItem", t, 1, __c("PyLong_FromLongLong", __extern("pk_c_conv2d_back")))
    __c("PyTuple_SetItem", t, 2, __c("PyLong_FromLongLong", __extern("pk_c_conv_transpose2d")))
    __c("PyTuple_SetItem", t, 3, __c("PyLong_FromLongLong", __extern("pk_c_batch_norm")))
    __c("PyTuple_SetItem", t, 4, __c("PyLong_FromLongLong", __extern("pk_c_batch_norm_back")))
    __c("PyTuple_SetItem", t, 5, __c("PyLong_FromLongLong", __extern("pk_c_max_pool2d")))
    __c("PyTuple_SetItem", t, 6, __c("PyLong_FromLongLong", __extern("pk_c_max_pool2d_back")))
    __c("PyTuple_SetItem", t, 7, __c("PyLong_FromLongLong", __extern("pk_c_avg_pool2d")))
    __c("PyTuple_SetItem", t, 8, __c("PyLong_FromLongLong", __extern("pk_c_avg_pool2d_back")))
    __c("PyTuple_SetItem", t, 9, __c("PyLong_FromLongLong", __extern("pk_c_mean_pool")))
    __c("PyTuple_SetItem", t, 10, __c("PyLong_FromLongLong", __extern("pk_c_mean_pool_back")))
    __c("PyTuple_SetItem", t, 11, __c("PyLong_FromLongLong", __extern("pk_c_lstm")))
    __c("PyTuple_SetItem", t, 12, __c("PyLong_FromLongLong", __extern("pk_c_lstm_back")))
    __c("PyTuple_SetItem", t, 13, __c("PyLong_FromLongLong", __extern("pk_c_gru")))
    __c("PyTuple_SetItem", t, 14, __c("PyLong_FromLongLong", __extern("pk_c_gru_back")))
    __c("PyTuple_SetItem", t, 15, __c("PyLong_FromLongLong", __extern("pk_c_rnn_tanh")))
    __c("PyTuple_SetItem", t, 16, __c("PyLong_FromLongLong", __extern("pk_c_rnn_tanh_back")))
    __c("PyTuple_SetItem", t, 17, __c("PyLong_FromLongLong", __extern("pk_c_rnn_relu")))
    __c("PyTuple_SetItem", t, 18, __c("PyLong_FromLongLong", __extern("pk_c_rnn_relu_back")))
    return t


def n_net(self: int, args: int, nargs: int) -> int:
    """net(loop, ...): calls the loop (its address) with one pointer, to a row of 64-bit fields: an array as
    the address of its numbers, None as 0, a whole number as it is, a float as float64."""
    room = ST + S_FIELDS
    for i in range(1, nargs):
        x = __load64(args + i * 8)
        t = __load64(x + 8)
        v = 0
        if t == __load64(ST + S_TYPE):
            v = __load64(x + DATA)
        elif t == __extern("PyLong_Type"):
            v = _small(x)
        elif t == __extern("PyFloat_Type"):
            __storef(ST + S_NUM, __call("PyFloat_AsDouble", 0, 1, x))
            v = __load64(ST + S_NUM)
        elif x == __extern("_Py_TrueStruct"):
            v = 1
        __store64(room + i * 8 - 8, v)
    _helpers()
    __call1(_small(__load64(args)), room)
    return _nothing()


def networks() -> int:
    """For Python: the operations above, as a tuple of functions CPython calls directly."""
    t = __c("PyTuple_New", 24)
    at = _builtin(t, 0, __cstr("linear"), __fn("n_linear"))
    at = _builtin(t, at, __cstr("linear_back"), __fn("n_linear_back"))
    at = _builtin(t, at, __cstr("attention"), __fn("n_attention"))
    at = _builtin(t, at, __cstr("attention_back"), __fn("n_attention_back"))
    at = _builtin(t, at, __cstr("embed"), __fn("n_embed"))
    at = _builtin(t, at, __cstr("embed_back"), __fn("n_embed_back"))
    at = _builtin(t, at, __cstr("fused"), __fn("n_fused"))
    at = _builtin(t, at, __cstr("sum"), __fn("n_sum"))
    at = _builtin(t, at, __cstr("map"), __fn("n_map"))
    at = _builtin(t, at, __cstr("map_back"), __fn("n_map_back"))
    at = _builtin(t, at, __cstr("layer_norm"), __fn("n_layer_norm"))
    at = _builtin(t, at, __cstr("layer_norm_back"), __fn("n_layer_norm_back"))
    at = _builtin(t, at, __cstr("adam"), __fn("n_adam"))
    at = _builtin(t, at, __cstr("sgd"), __fn("n_sgd"))
    at = _builtin(t, at, __cstr("threads"), __fn("n_threads"))
    at = _builtin(t, at, __cstr("log_softmax"), __fn("n_log_softmax"))
    at = _builtin(t, at, __cstr("soft_back"), __fn("n_soft_back"))
    at = _builtin(t, at, __cstr("cross_entropy"), __fn("n_cross_entropy"))
    at = _builtin(t, at, __cstr("cross_entropy_back"), __fn("n_cross_entropy_back"))
    at = _builtin(t, at, __cstr("math"), __fn("n_math"))
    at = _builtin(t, at, __cstr("softmax"), __fn("n_softmax"))
    at = _builtin(t, at, __cstr("matmul"), __fn("n_matmul"))
    at = _builtin(t, at, __cstr("net"), __fn("n_net"))
    at = _builtin(t, at, __cstr("choose"), __fn("n_choose"))
    return t


# ---- random numbers --------------------------------------------------------------------------------
# PyTorch's: mt19937 and what it makes of the words. The state of a generator is an array of uint32:
#   [624 words][left: 8 bytes][next: 8 bytes][a normal number is kept: 8 bytes][that number: 8 bytes]

R_LEFT = 2496           # how many draws until the next twist, plus one
R_NEXT = 2504           # which word is given out next
R_HAS = 2512            # normals made one at a time come in pairs: whether the second one is still to be given out
R_NORMAL = 2520
R_ROOM = 8192           # words drawn at a time


def _words(st: int, to: int, n: int):
    """The next n words of 32 bits."""
    while n > 0:
        have = __load64(st + R_LEFT) - 1
        if have == 0:
            __c("pk_r_twist", st)
            __store64(st + R_LEFT, 625)
            __store64(st + R_NEXT, 0)
            have = 624
        k = n
        if k > have:
            k = have
        at = __load64(st + R_NEXT)
        __c("pk_r_temper", to, st + at * 4, k)
        __store64(st + R_NEXT, at + k)
        __store64(st + R_LEFT, __load64(st + R_LEFT) - k)
        to += k * 4
        n -= k


def n_seed(self: int, args: int, nargs: int) -> int:
    """seed(state, seed): starts again from the seed's low 32 bits."""
    st = __load64(__load64(args) + DATA)
    last = __c("PyLong_AsUnsignedLongLongMask", __load64(args + 8)) & 4294967295
    __store32(st, last)
    for j in range(1, 624):
        last = (1812433253 * (last ^ (last >> 30)) + j) & 4294967295
        __store32(st + j * 4, last)
    __store64(st + R_LEFT, 1)
    __store64(st + R_NEXT, 0)
    __store64(st + R_HAS, 0)
    return _nothing()


def _float_at(to: int, o: int):
    __storef(to, __call("PyFloat_AsDouble", 0, 1, o))


def log1p_piece(what: int, first: int, count: int):
    to = __load64(what) + first * 8
    __c("pk_r_log1p", to, to, count, what + 8)


def normal_piece(what: int, first: int, count: int):
    """Blocks of 16 uniform numbers to normal ones."""
    if __load64(what + 24) == F4:
        __c("pk_r_normal_f4", __load64(what) + first * 64, count, what + 8)
    else:
        __c("pk_r_normal_f8", __load64(what) + first * 128, count, what + 8)


def _room(bytes: int) -> int:
    """Memory for words: kept, unless it is more than one piece needs."""
    if bytes > R_ROOM * 4:
        return __c("malloc", bytes)
    if __load64(ST + S_WORDS) == 0:
        __store64(ST + S_WORDS, __c("malloc", R_ROOM * 4))
    return __load64(ST + S_WORDS)


def _leave(room: int):
    if room != __load64(ST + S_WORDS):
        __c("free", room)


def _uniform(st: int, t: int, to: int, n: int, k: int):
    """n uniform numbers, with the constants at k as their kind has them."""
    w = _room(0)
    item = _item(t)
    each = R_ROOM * 4 // item
    while n > 0:
        m = n
        if m > each:
            m = each
        _words(st, w, m * item // 4)
        __call2(_pick(t, __extern("pk_r_uniform_f4"), __extern("pk_r_uniform_f8")), to, w, m, k)
        to += m * item
        n -= m


def _draw(st: int, what: int, o: int, a: int, b: int) -> int:
    """Fills the array o, whose numbers are in order. 0 when there is no native way for it."""
    t = __load64(o + TYPE)
    to = __load64(o + DATA)
    n = __load64(o + SIZE)
    k = ST + S_JOB                      # the constants, as the loops read them
    if what == 0 or what == 1:          # evenly spread from a to b, normal with mean a and deviation b
        if t != F4 and t != F8:
            return 0
        _float_at(k + 32, a)
        _float_at(k + 40, b)
        if what == 1:
            if n < 16:
                return _pairs(st, t, to, n, k + 32)
            __storef(k + 64, 0.0)
            __storef(k + 72, 1.0)
        else:
            __storef(k + 64, __loadf(k + 32))
            __storef(k + 72, __loadf(k + 40))
        if t == F4:
            for i in range(2):
                __c("pk_cast", k + 64 + i * 4, k + 64 + i * 8, 1, 0, 0, F8 * 16 + F4)
            __c("pk_sub_f4", k, k + 68, k + 64, 1, 0, 0)        # the span, the start, the end and what stands for it
            __store32(k + 4, __load32(k + 64))
            __store32(k + 8, __load32(k + 68))
            __store32(k + 12, __load32(k + 64))
        else:
            __storef(k, __loadf(k + 72) - __loadf(k + 64))
            __storef(k + 8, __loadf(k + 64))
            __storef(k + 16, __loadf(k + 72))
            __storef(k + 24, __loadf(k + 64))
        _uniform(st, t, to, n, k)
        if what == 1:
            _normal(st, t, to, n, k)
        return 1
    if what == 2:                       # b with the chance a, else 0
        if t != F4 and t != F8:
            return 0
        _float_at(k, a)
        _float_at(k + 8, b)
        w = _room(0)
        item = _item(t)
        while n > 0:
            m = n
            if m > R_ROOM // 2:
                m = R_ROOM // 2
            _words(st, w, m * 2)
            __call2(_pick(t, __extern("pk_r_below_f4"), __extern("pk_r_below_f8")), to, w, m, k)
            to += m * item
            n -= m
        return 1
    if what == 3:                       # 1 with its own chance, from the array a
        if t != F4 and t != F8:
            return 0
        w = _room(0)
        item = _item(t)
        p = __load64(a + DATA)
        while n > 0:
            m = n
            if m > R_ROOM // 2:
                m = R_ROOM // 2
            _words(st, w, m * item // 4)
            __call2(_pick(t, __extern("pk_r_chance_f4"), __extern("pk_r_chance_f8")), to, w, m, p)
            to += m * item
            p += m * item
            n -= m
        return 1
    if what == 4:                       # exponential, times a (-1 over the rate)
        if t != F4 and t != F8:
            return 0
        _float_at(k + 8, a)
        into = to
        if t == F4:
            into = _room(n * 8)
        _words(st, into, n * 2)
        __store64(k, into)
        if n >= 2048:
            _helpers()
            __c("pk_share", __job("log1p_piece"), k, n, 512)
        else:
            log1p_piece(k, 0, n)
        if t == F4:
            __c("pk_cast", to, into, n, 4, 8, F8 * 16 + F4)
            _leave(into)
        return 1
    if t != I8:
        return 0
    w = _room(0)
    if what == 5:                       # whole numbers: b + a word % a
        span = __c("PyLong_AsUnsignedLongLongMask", a)
        base = __c("PyLong_AsUnsignedLongLongMask", b)
        wide = span < 0 or span >= 268435456
        while n > 0:
            m = n
            if m > R_ROOM // 2:
                m = R_ROOM // 2
            if wide:
                _words(st, w, m * 2)
                __c("pk_r_whole64", to, w, m, span, base)
            else:
                _words(st, w, m)
                __c("pk_r_whole", to, w, m, span, base)
            to += m * 8
            n -= m
        return 1
    __c("pk_iota", to, n, 0, 1)         # 0 to n - 1, shuffled
    n -= 1
    while n > 0:
        m = n
        if m > R_ROOM:
            m = R_ROOM
        _words(st, w, m)
        __c("pk_r_swaps", to, w, m, n + 1)
        to += m * 8
        n -= m
    return 1


def _pairs(st: int, t: int, to: int, n: int, k: int) -> int:
    """Normal numbers made one at a time, every second one from the pair before it; the mean and
    the deviation are at k."""
    item = _item(t)
    u = k + 16
    for i in range(n):
        if __load64(st + R_HAS) != 0:
            z = __loadf(st + R_NORMAL)
            __store64(st + R_HAS, 0)
        else:
            _words(st, u, 4)            # two uniform float64
            __c("pk_r_uniform_f8", u, u, 2, __extern("pk_r_plain"))
            angle = 2.0 * 3.141592653589793 * __loadf(u)
            radius = __call("sqrt", 1, 1, -2.0 * __call("log1p", 1, 1, -__loadf(u + 8)))
            z = radius * __call("cos", 1, 1, angle)
            __storef(st + R_NORMAL, radius * __call("sin", 1, 1, angle))
            __store64(st + R_HAS, 1)
        __storef(u, __call("fma", 3, 1, z, __loadf(k + 8), __loadf(k)))
        if t == F4:
            __c("pk_cast", to, u, 1, 0, 0, F8 * 16 + F4)
        else:
            __storef(to, __loadf(u))
        to += item
    return 1


def _normal(st: int, t: int, to: int, n: int, k: int):
    """n uniform numbers to normal ones: in blocks of 16, and when some are left over the last 16 are drawn again."""
    __store64(k + 80, to)
    __storef(k + 88, __loadf(k + 32))
    __storef(k + 96, __loadf(k + 40))
    if t == F4:
        __c("pk_cast", k + 88, k + 32, 1, 0, 0, F8 * 16 + F4)
        __c("pk_cast", k + 92, k + 40, 1, 0, 0, F8 * 16 + F4)
    __store64(k + 104, t)
    blocks = n // 16
    if blocks >= 256:
        _helpers()
        __c("pk_share", __job("normal_piece"), k + 80, blocks, 64)
    else:
        normal_piece(k + 80, 0, blocks)
    if n % 16 != 0:
        last = to + (n - 16) * _item(t)
        _uniform(st, t, last, 16, k)
        __store64(k + 80, last)
        normal_piece(k + 80, 0, 1)


def n_rand(self: int, args: int, nargs: int) -> int:
    """rand(state, what, kind, sizes, a, b): a new array of random numbers; None where Python has to do it.
    `sizes` are the arguments as they were given: whole numbers, or one tuple or list of them."""
    seq = __load64(args + 24)
    nd = __c("PyTuple_Size", seq)
    if nd == 1:
        x = __c("PyTuple_GetItem", seq, 0)
        if __load64(x + 8) != __extern("PyLong_Type"):
            if __load64(x + 8) != __extern("PyTuple_Type") and __load64(x + 8) != __extern("PyList_Type") and __load64(x + 8) != __load64(ST + S_SIZE):
                return _nothing()
            seq = x
            nd = __c("PySequence_Size", seq)
    if nd > MOST:
        return _nothing()
    shape = ST + S_OUT
    for d in range(nd):
        if __load64(seq + 8) == __extern("PyList_Type"):
            x = __c("PyList_GetItem", seq, d)
        else:
            x = __c("PyTuple_GetItem", seq, d)
        if __load64(x + 8) != __extern("PyLong_Type"):
            return _nothing()
        size = __c("PyLong_AsSsize_t", x)
        if size < 0:
            __c("PyErr_Clear")
            return _nothing()
        __store64(shape + d * 8, size)
    o = _new(nd, shape, _small(__load64(args + 16)))
    if o == 0:
        return 0
    if _draw(__load64(__load64(args) + DATA), _small(__load64(args + 8)), o, __load64(args + 32), __load64(args + 40)) == 0:
        __c("Py_DecRef", o)
        return _nothing()
    return o


def n_fill(self: int, args: int, nargs: int) -> int:
    """fill(state, what, array, a, b): the same into an array; whether it was done."""
    o = __load64(args + 16)
    done = 0
    if __load64(o + FLAGS) == 1:
        done = _draw(__load64(__load64(args) + DATA), _small(__load64(args + 8)), o, __load64(args + 24), __load64(args + 32))
    out = __extern("_Py_TrueStruct")
    if done == 0:
        out = __extern("_Py_FalseStruct")
    __c("Py_IncRef", out)
    return out


def draws() -> int:
    t = __c("PyTuple_New", 3)
    at = _builtin(t, 0, __cstr("seed"), __fn("n_seed"))
    at = _builtin(t, at, __cstr("rand"), __fn("n_rand"))
    at = _builtin(t, at, __cstr("fill"), __fn("n_fill"))
    return t


# ---- the tensor of party.torch --------------------------------------------------------------------
# The part of a tensor that has to be quick: its fields, and what is done with tensors that are
# not part of a graph. party/torch/_tensor.py derives its Tensor from this type and does the rest.
#
#   [count][type][array][wants a gradient][grad][grad_fn][its place in a graph][version][base]

T_ARRAY = 16
T_WANTS = 24            # True or False (0 is False)
T_GRAD = 32             # 0 is None, here and in the rest
T_FN = 40
T_ACC = 48              # for a leaf: its place, while a graph holds it. Not counted: the place holds the leaf, and clears this when it goes
T_VERSION = 56          # a list of one number, shared by all that look at the same memory; made when first asked for
T_BASE = 64             # for a view: the tensor that has the memory (never a view itself)
T_STAMP = 72            # for a view: the version its history is right for; ONE_OF_MANY or NOT_RECORDED for one that may not be changed
T_HOOKED = 80           # for a leaf: somebody wants to know of its gradient (the functions are with the Python object)
TENSOR = 88
ONE_OF_MANY = -3        # it came from split, unbind ...
NOT_RECORDED = -2       # it was made under no_grad


def t_traverse(o: int, visit: int, arg: int) -> int:
    for at in range(T_ARRAY, T_STAMP, 8):
        x = __load64(o + at)
        if x != 0 and at != T_ACC:
            got = __call2(visit, x, arg) & 4294967295
            if got != 0:
                return got
    return __call2(visit, __load64(o + 8), arg) & 4294967295


def t_clear(o: int) -> int:
    for at in range(T_ARRAY, T_STAMP, 8):
        x = __load64(o + at)
        if x != 0:
            __store64(o + at, 0)
            if at != T_ACC:
                __c("Py_DecRef", x)
    return 0


def t_dealloc(o: int):
    tp = __load64(o + 8)
    __c("PyObject_GC_UnTrack", o)
    t_clear(o)
    __c("PyObject_GC_Del", o)
    __c("Py_DecRef", tp)


def _field(o: int, at: int) -> int:
    x = __load64(o + at)
    if x == 0:
        x = __extern("_Py_NoneStruct")
    __c("Py_IncRef", x)
    return x


def _set_field(o: int, at: int, value: int) -> int:
    was = __load64(o + at)
    if value == __extern("_Py_NoneStruct"):
        value = 0
    if value != 0:
        __c("Py_IncRef", value)
    __store64(o + at, value)
    if was != 0:
        __c("Py_DecRef", was)
    return 0


def t_get_a(o: int, closure: int) -> int:
    return _field(o, T_ARRAY)


def t_set_a(o: int, value: int, closure: int) -> int:
    return _set_field(o, T_ARRAY, value)


def t_get_wants(o: int, closure: int) -> int:
    x = __load64(o + T_WANTS)
    if x == 0:
        x = __extern("_Py_FalseStruct")
    __c("Py_IncRef", x)
    return x


def t_set_wants(o: int, value: int, closure: int) -> int:
    return _set_field(o, T_WANTS, value)


def t_get_grad(o: int, closure: int) -> int:
    return _field(o, T_GRAD)


def t_set_grad(o: int, value: int, closure: int) -> int:
    return _set_field(o, T_GRAD, value)


def _now(t: int) -> int:
    """The version of a tensor's memory."""
    v = __load64(t + T_VERSION)
    if v == 0:
        return 0
    return _small(__c("PyList_GetItem", v, 0))


def _renew(t: int) -> int:
    """A view whose memory was changed in place since: Python makes its history anew, from that of
    the tensor that has the memory."""
    base = __load64(t + T_BASE)
    if base == 0 or __load64(t + T_STAMP) < 0 or __load64(base + T_WANTS) != __extern("_Py_TrueStruct"):
        return 0
    if __load64(t + T_STAMP) == _now(t):
        return 0
    got = __c("PyObject_CallOneArg", __load64(ST + S_TRENEW), t)
    if got == 0:
        return -1
    __c("Py_DecRef", got)
    return 0


def _is_view(t: int, parent: int):
    """Notes that t is a view of `parent`: they share their version, and t knows who has the memory."""
    __store64(t + T_VERSION, t_get_version(parent, 0))
    base = __load64(parent + T_BASE)
    stamp = _now(parent)
    if base == 0:
        base = parent
    elif __load64(parent + T_STAMP) < 0:
        stamp = __load64(parent + T_STAMP)
    if __load64(ST + S_GRADS) == 0:
        stamp = NOT_RECORDED
    __c("Py_IncRef", base)
    __store64(t + T_BASE, base)
    __store64(t + T_STAMP, stamp)


def t_get_stamp(o: int, closure: int) -> int:
    return __c("PyLong_FromLongLong", __load64(o + T_STAMP))


def t_set_stamp(o: int, value: int, closure: int) -> int:
    __store64(o + T_STAMP, _small(value))
    return 0


def t_get_fn(o: int, closure: int) -> int:
    if _renew(o) != 0:
        return 0
    return _field(o, T_FN)


def t_set_fn(o: int, value: int, closure: int) -> int:
    return _set_field(o, T_FN, value)


def t_get_version(o: int, closure: int) -> int:
    if __load64(o + T_VERSION) == 0:
        made = __c("PyList_New", 1)
        __c("PyList_SetItem", made, 0, __c("PyLong_FromLongLong", 0))
        __store64(o + T_VERSION, made)
    return _field(o, T_VERSION)


def t_set_version(o: int, value: int, closure: int) -> int:
    return _set_field(o, T_VERSION, value)


def t_get_base(o: int, closure: int) -> int:
    return _field(o, T_BASE)


def t_set_base(o: int, value: int, closure: int) -> int:
    return _set_field(o, T_BASE, value)


def _tensor_of(a: int) -> int:
    """A tensor with the array a, which it takes over, and no history."""
    o = __c("PyType_GenericAlloc", __load64(ST + S_TENSOR), 0)
    __store64(o + T_ARRAY, a)
    return o


def t_wrap(self: int, args: int, nargs: int) -> int:
    """wrap(a): the array a as a tensor with no history."""
    a = __load64(args)
    if __load64(a + 8) != __load64(ST + S_TYPE):
        if _kind(a) != 1:
            __c("PyErr_SetString", __load64(__extern("PyExc_TypeError")), __cstr("a tensor is made from an array"))
            return 0
        n = _new(0, 0, __load64(a + TYPE))      # a scalar: an array of no dimensions with its number
        __c("memcpy", __load64(n + DATA), __load64(a + DATA), __load64(a + ITEM))
        return _tensor_of(n)
    __c("Py_IncRef", a)
    return _tensor_of(a)


def t_grad_mode(self: int, args: int, nargs: int) -> int:
    """grad_mode(on): whether operations are being recorded; the native ones look at it."""
    __store64(ST + S_GRADS, 1 if __load64(args) == __extern("_Py_TrueStruct") else 0)
    return _nothing()


def t_types(self: int, args: int, nargs: int) -> int:
    """types(Tensor, Parameter, slow, rest, Size, renew, aside): the types Python made of this one, and what does
    the rest of the operators and of the methods."""
    for i, at in [(0, S_TENSOR), (1, S_PARAM), (2, S_TSLOW), (3, S_TREST), (4, S_SIZE), (5, S_TRENEW), (6, S_TASIDE)]:
        x = __load64(args + i * 8)
        __c("Py_IncRef", x)
        __store64(ST + at, x)
    return _nothing()


def _loose(o: int) -> int:
    """The array of a tensor that is not part of a graph, or will not be recorded; 0 for anything else."""
    tp = __load64(o + 8)
    if tp != __load64(ST + S_TENSOR) and tp != __load64(ST + S_PARAM):
        return 0
    if __load64(o + T_WANTS) == __extern("_Py_TrueStruct") and __load64(ST + S_GRADS) != 0:
        return 0
    return __load64(o + T_ARRAY)


def _t_slow(op: int, a: int, b: int) -> int:
    args = __c("malloc", 24)
    code = __c("PyLong_FromLongLong", op)
    __store64(args, code)
    __store64(args + 8, a)
    __store64(args + 16, b)
    out = __c("PyObject_Vectorcall", __load64(ST + S_TSLOW), args, 3, 0)
    __c("free", args)
    __c("Py_DecRef", code)
    return out


def _t_two(op: int, a: int, b: int) -> int:
    """a op b: here for float tensors of one dtype, or one and a Python number, that are not
    recorded. Python does the rest: op, and 100 more for a comparison."""
    out = _t_try(op, a, b)
    if out != 0:
        return out
    return _t_slow(op, a, b)


def _t_try(op: int, a: int, b: int) -> int:
    x = _loose(a)
    y = _loose(b)
    code = op
    if op >= 100:
        code = op - 100
    out = 0
    if x != 0 and __load64(x + TYPE) >= F2 and __load64(x + ND) != 0:
        if y != 0:
            if __load64(y + TYPE) == __load64(x + TYPE):
                out = _t_do(op, code, x, y)
        else:
            tb = __load64(b + 8)
            if tb == __extern("PyFloat_Type") or tb == __extern("PyLong_Type"):
                out = _t_do(op, code, x, b)
    elif y != 0 and x == 0 and op < DIV and __load64(y + TYPE) >= F2 and __load64(y + ND) != 0:
        ta = __load64(a + 8)
        if ta == __extern("PyFloat_Type") or ta == __extern("PyLong_Type"):
            out = _t_do(op, code, a, y)
    if out != 0:
        return _tensor_of(out)
    __c("PyErr_Clear")                  # shapes that do not go together, say: Python says it PyTorch's way
    return 0


def _t_do(op: int, code: int, x: int, y: int) -> int:
    if op >= 100:
        return compare(x, y, code)
    return _two(code, x, y, False)


def t_add(a: int, b: int) -> int:
    return _t_two(ADD, a, b)


def t_sub(a: int, b: int) -> int:
    return _t_two(SUB, a, b)


def t_mul(a: int, b: int) -> int:
    return _t_two(MUL, a, b)


def t_div(a: int, b: int) -> int:
    return _t_two(DIV, a, b)


def t_matmul(a: int, b: int) -> int:
    x = _loose(a)
    y = _loose(b)
    if x != 0 and y != 0:
        o = _chains(x, y)
        if o == 0:
            o = _matmul(x, y)
        if o == 0:
            o = _t_vectors(x, y)
        if o != 0:
            return _tensor_of(o)
    return _t_slow(MATMUL, a, b)


def _t_seen(o: int, a: int) -> int:
    """A window a on the memory of tensor o, as a tensor: the two share their version."""
    t = _tensor_of(a)
    _is_view(t, o)
    return t


def _t_rest(name: int, o: int, args: int, nargs: int, kwnames: int) -> int:
    """A method as Python has it: slow(name, tensor, the arguments ...)."""
    more = nargs
    if kwnames != 0:
        more += __c("PyTuple_Size", kwnames)
    room = __c("malloc", (more + 2) * 8)
    __store64(room, name)
    __store64(room + 8, o)
    for i in range(more):
        __store64(room + 16 + i * 8, __load64(args + i * 8))
    out = __c("PyObject_Vectorcall", __load64(ST + S_TREST), room, nargs + 2, kwnames)
    __c("free", room)
    return out


def t_view(o: int, args: int, nargs: int, kwnames: int) -> int:
    """t.view(2, 3), t.view(-1, 4), when it is not recorded and its numbers are in order."""
    a = _loose(o)
    if a != 0 and kwnames == 0 and nargs > 0 and nargs <= MOST and __load64(a + FLAGS) == 1:
        shape = ST + S_OUT
        size = 1
        hole = -1
        ok = True
        for d in range(nargs):
            x = __load64(args + d * 8)
            if __load64(x + 8) != __extern("PyLong_Type"):
                ok = False
                break
            n = __c("PyLong_AsSsize_t", x)
            if n == -1 and hole < 0:
                hole = d
            elif n < 0:
                ok = False
                break
            else:
                size *= n
            __store64(shape + d * 8, n)
        have = __load64(a + SIZE)
        if ok and size > 0 and have > 0:
            if hole >= 0 and have % size == 0:
                __store64(shape + hole * 8, have // size)
                size = have
            if size == have:
                w = _view(a, __load64(a + DATA))
                for d in range(nargs):
                    __store64(w + SHAPE + d * 8, __load64(shape + d * 8))
                _natural(w + STEP, nargs, w + SHAPE, __load64(w + ITEM))
                __store64(w + ND, nargs)
                __store64(w + SIZE, size)
                __store64(w + FLAGS, 1)
                return _t_seen(o, w)
    return _t_rest(__load64(ST + S_NAME_VIEW), o, args, nargs, kwnames)


def t_transpose(o: int, args: int, nargs: int, kwnames: int) -> int:
    a = _loose(o)
    if a != 0 and kwnames == 0 and nargs == 2:
        x = __load64(args)
        y = __load64(args + 8)
        if __load64(x + 8) == __extern("PyLong_Type") and __load64(y + 8) == __extern("PyLong_Type"):
            nd = __load64(a + ND)
            i = _small(x)
            j = _small(y)
            if i < 0:
                i += nd
            if j < 0:
                j += nd
            if i >= 0 and j >= 0 and i < nd and j < nd:
                w = _view(a, __load64(a + DATA))
                for d in range(nd):
                    from_ = d
                    if d == i:
                        from_ = j
                    elif d == j:
                        from_ = i
                    __store64(w + SHAPE + d * 8, __load64(a + SHAPE + from_ * 8))
                    __store64(w + STEP + d * 8, __load64(a + STEP + from_ * 8))
                _finish(w, nd)
                return _t_seen(o, w)
    return _t_rest(__load64(ST + S_NAME_TRANSPOSE), o, args, nargs, kwnames)


def t_shape(o: int, closure: int) -> int:
    """t.shape: a Size."""
    sizes = get_shape(__load64(o + T_ARRAY), 0)
    out = __c("PyObject_CallOneArg", __load64(ST + S_SIZE), sizes)
    __c("Py_DecRef", sizes)
    return out


# One place in a graph: how a tensor was made.
#   [count][type][name][back][parents][out][watch][leaf][kept][order][kind of number][dimensions][8 of them]

N_NAME = 16
N_BACK = 24             # turns the gradient of the tensor into one for each parent; None once it was used and let go
N_PARENTS = 32          # the places of what it was made from, None for what wants no gradient
N_OUT = 40              # the result's array, for a `back` that uses it
N_WATCH = 48            # the versions `back` reads, each followed by what it was: (list, number, list, number ...)
N_LEAF = 56             # for the place of a leaf: the leaf
N_KEPT = 64             # the tensor, when it is to keep its gradient although it is no leaf
N_ORDER = 72
N_KIND = 80
N_DIMS = 88
N_SHAPE = 96
# and while gradients are being worked out:
N_WAITS = 160           # how many gradients are still to come
N_RUN = 168             # the run these belong to
N_GRAD = 176            # the gradient so far: a tensor, held
N_OWN = 184             # whether it was made by adding up, and may be added to in place
NODE = 192


def g_traverse(o: int, visit: int, arg: int) -> int:
    for at in range(N_NAME, N_ORDER, 8):
        x = __load64(o + at)
        if x != 0:
            got = __call2(visit, x, arg) & 4294967295
            if got != 0:
                return got
    return __call2(visit, __load64(o + 8), arg) & 4294967295


def g_clear(o: int) -> int:
    leaf = __load64(o + N_LEAF)
    if leaf != 0:
        __store64(leaf + T_ACC, 0)
    for at in range(N_NAME, N_ORDER, 8):
        x = __load64(o + at)
        if x != 0:
            __store64(o + at, 0)
            __c("Py_DecRef", x)
    return 0


def g_dealloc(o: int):
    """A long chain of places is let go one after the other, not one inside the other."""
    __c("PyObject_GC_UnTrack", o)
    if __load64(ST + S_DYING) != 0:         # inside another one's end: it waits its turn
        __store64(o + N_ORDER, __load64(ST + S_QUEUE))
        __store64(ST + S_QUEUE, o)
        return
    __store64(ST + S_DYING, 1)
    while o != 0:
        tp = __load64(o + 8)
        g_clear(o)
        __c("PyObject_GC_Del", o)
        __c("Py_DecRef", tp)
        o = __load64(ST + S_QUEUE)
        if o != 0:
            __store64(ST + S_QUEUE, __load64(o + N_ORDER))
    __store64(ST + S_DYING, 0)


def _node(name: int, a: int) -> int:
    """A place for a tensor with the array a."""
    o = __c("PyType_GenericAlloc", __load64(ST + S_NODE), 0)
    __c("Py_IncRef", name)
    __store64(o + N_NAME, name)
    count = __load64(ST + S_COUNT) + 1
    __store64(ST + S_COUNT, count)
    __store64(o + N_ORDER, -count)          # the later made, the sooner its gradient is worked out
    __store64(o + N_KIND, __load64(a + TYPE))
    nd = __load64(a + ND)
    __store64(o + N_DIMS, nd)
    for d in range(nd):
        __store64(o + N_SHAPE + d * 8, __load64(a + SHAPE + d * 8))
    return o


def _edge(t: int) -> int:
    """The place of tensor t in the graph (counted), or None when it wants no gradient."""
    if __load64(t + T_WANTS) != __extern("_Py_TrueStruct"):
        return _nothing()
    if _renew(t) != 0:
        return 0
    n = __load64(t + T_FN)
    if n == 0:
        n = __load64(t + T_ACC)
        if n == 0:
            n = _node(__load64(ST + S_NAME_LEAF), __load64(t + T_ARRAY))
            __store64(n + N_ORDER, __load64(n + N_ORDER) - 4611686018427387904)     # a leaf takes its gradient as soon as it is complete
            __c("Py_IncRef", t)
            __store64(n + N_LEAF, t)
            __store64(t + T_ACC, n)
            return n
    __c("Py_IncRef", n)
    return n


def t_edge(self: int, args: int, nargs: int) -> int:
    return _edge(__load64(args))


def t_made(self: int, args: int, nargs: int, kwnames: int) -> int:
    """made(a, name, parents, back, watch=(), keep=False, view=None): the array a as the tensor an
    operation made from the tensors `parents`. `back` turns the gradient of the result into one for
    each parent; with `keep` it is also given the result. `watch` are the tensors whose numbers
    `back` reads. `view` is the parent whose memory the result is a window on."""
    a = __load64(args)
    watch = 0
    keep = False
    view = 0
    if nargs > 4:
        watch = __load64(args + 32)
    if kwnames != 0:
        for i in range(__c("PyTuple_Size", kwnames)):
            name = __c("PyTuple_GetItem", kwnames, i)
            x = __load64(args + (nargs + i) * 8)
            if name == __load64(ST + S_NAME_WATCH):
                watch = x
            elif name == __load64(ST + S_NAME_KEEP):
                keep = x == __extern("_Py_TrueStruct")
            elif x != __extern("_Py_NoneStruct"):
                view = x
    t = t_wrap(0, args, 1)
    if t == 0:
        return 0
    a = __load64(t + T_ARRAY)
    if view != 0:
        _is_view(t, view)
    if __load64(ST + S_GRADS) == 0:
        return t
    parents = __load64(args + 16)
    count = __c("PyTuple_Size", parents)
    wanted = False
    for i in range(count):
        if __load64(__c("PyTuple_GetItem", parents, i) + T_WANTS) == __extern("_Py_TrueStruct"):
            wanted = True
            break
    if not wanted:
        return t
    if __load64(a + TYPE) < F2:
        return t
    __c("Py_IncRef", __extern("_Py_TrueStruct"))
    __store64(t + T_WANTS, __extern("_Py_TrueStruct"))
    n = _node(__load64(args + 8), a)
    __store64(t + T_FN, n)
    back = __load64(args + 24)
    __c("Py_IncRef", back)
    __store64(n + N_BACK, back)
    edges = __c("PyTuple_New", count)
    for i in range(count):
        __c("PyTuple_SetItem", edges, i, _edge(__c("PyTuple_GetItem", parents, i)))
    __store64(n + N_PARENTS, edges)
    seen = 0
    if watch != 0:
        seen = __c("PyTuple_Size", watch)
    more = seen
    if keep:
        more += 1
        __c("Py_IncRef", a)
        __store64(n + N_OUT, a)
    if more > 0:
        pairs = __c("PyTuple_New", more * 2)
        for i in range(more):
            w = t
            if i < seen:
                w = __c("PyTuple_GetItem", watch, i)
            v = t_get_version(w, 0)
            was = __c("PyList_GetItem", v, 0)
            __c("Py_IncRef", was)
            __c("PyTuple_SetItem", pairs, i * 2, v)
            __c("PyTuple_SetItem", pairs, i * 2 + 1, was)
        __store64(n + N_WATCH, pairs)
    return t


def g_get_name(o: int, closure: int) -> int:
    return _field(o, N_NAME)


def g_get_back(o: int, closure: int) -> int:
    return _field(o, N_BACK)


def g_set_back(o: int, value: int, closure: int) -> int:
    return _set_field(o, N_BACK, value)


def g_get_parents(o: int, closure: int) -> int:
    x = __load64(o + N_PARENTS)
    if x == 0:
        return __c("PyTuple_New", 0)
    __c("Py_IncRef", x)
    return x


def g_get_out(o: int, closure: int) -> int:
    return _field(o, N_OUT)


def g_set_out(o: int, value: int, closure: int) -> int:
    return _set_field(o, N_OUT, value)


def g_get_watch(o: int, closure: int) -> int:
    return _field(o, N_WATCH)


def g_set_watch(o: int, value: int, closure: int) -> int:
    return _set_field(o, N_WATCH, value)


def g_get_leaf(o: int, closure: int) -> int:
    return _field(o, N_LEAF)


def g_get_kept(o: int, closure: int) -> int:
    return _field(o, N_KEPT)


def g_set_kept(o: int, value: int, closure: int) -> int:
    return _set_field(o, N_KEPT, value)


def g_get_order(o: int, closure: int) -> int:
    return __c("PyLong_FromLongLong", __load64(o + N_ORDER))


def g_get_kind(o: int, closure: int) -> int:
    """The array type's dtype of the tensor that was made."""
    d = __load64(ST + S_DTYPES + __load64(o + N_KIND) * 8)
    __c("Py_IncRef", d)
    return d


def g_get_shape(o: int, closure: int) -> int:
    nd = __load64(o + N_DIMS)
    t = __c("PyTuple_New", nd)
    for d in range(nd):
        __c("PyTuple_SetItem", t, d, __c("PyLong_FromLongLong", __load64(o + N_SHAPE + d * 8)))
    return t


def node_type() -> int:
    """For Python: the type of a place in a graph. Python may derive from it nothing but names."""
    __store64(ST + S_NAME_LEAF, __c("PyUnicode_InternFromString", __cstr("AccumulateGrad")))
    __store64(ST + S_NAME_WATCH, __c("PyUnicode_InternFromString", __cstr("watch")))
    __store64(ST + S_NAME_KEEP, __c("PyUnicode_InternFromString", __cstr("keep")))
    g = __c("calloc", 14, 40)
    at = _getter(g, __cstr("_name"), __fn("g_get_name"), 0)
    at = _getter(at, __cstr("back"), __fn("g_get_back"), __fn("g_set_back"))
    at = _getter(at, __cstr("parents"), __fn("g_get_parents"), 0)
    at = _getter(at, __cstr("out"), __fn("g_get_out"), __fn("g_set_out"))
    at = _getter(at, __cstr("watch"), __fn("g_get_watch"), __fn("g_set_watch"))
    at = _getter(at, __cstr("leaf"), __fn("g_get_leaf"), 0)
    at = _getter(at, __cstr("kept"), __fn("g_get_kept"), __fn("g_set_kept"))
    at = _getter(at, __cstr("order"), __fn("g_get_order"), 0)
    at = _getter(at, __cstr("kind"), __fn("g_get_kind"), 0)
    at = _getter(at, __cstr("shape"), __fn("g_get_shape"), 0)
    slots = __c("calloc", 10, 16)
    at = _slot(slots, 52, __fn("g_dealloc"))
    at = _slot(at, 71, __fn("g_traverse"))
    at = _slot(at, 51, __fn("g_clear"))
    at = _slot(at, 73, g)
    tp = _type(__cstr("party.torch.Node"), NODE, 128 + 16384, slots, 0)
    __c("Py_IncRef", tp)
    __store64(ST + S_NODE, tp)
    return tp


def t_compare(a: int, b: int, op: int) -> int:
    return _t_two(100 + op, a, b)


def t_hash(o: int) -> int:
    return o >> 4


def t_subscript(o: int, key: int) -> int:
    """t[key] for whole numbers, slices, None and `...`, when it is not recorded."""
    a = _loose(o)
    if a != 0 and __load64(a + ND) > 0:
        made = _basic(a, key)
        if made != -1:
            # PyTorch has no steps below one: Python says so
            for d in range(__load64(made + ND)):
                if __load64(made + STEP + d * 8) < 0:
                    __c("Py_DecRef", made)
                    return _t_slow(200, o, key)
            return _t_seen(o, made)
        at = _loose(key)
        if at != 0:
            made = _op_pick(a, at)
            if made != 0:
                return _tensor_of(made)
            __c("PyErr_Clear")
    return _t_slow(200, o, key)


def tensor_type() -> int:
    """For Python: the type a Tensor is derived from."""
    __store64(ST + S_NAME_VIEW, __c("PyUnicode_InternFromString", __cstr("view")))
    __store64(ST + S_NAME_TRANSPOSE, __c("PyUnicode_InternFromString", __cstr("transpose")))
    methods = __c("calloc", 4, 32)
    at = _method(methods, __cstr("view"), __fn("t_view"))
    at = _method(at, __cstr("transpose"), __fn("t_transpose"))
    g = __c("calloc", 14, 40)
    at = _getter(g, __cstr("shape"), __fn("t_shape"), 0)
    at = _getter(at, __cstr("_hooked"), __fn("t_get_hooked"), __fn("t_set_hooked"))
    at = _getter(at, __cstr("_stamp"), __fn("t_get_stamp"), __fn("t_set_stamp"))
    at = _getter(at, __cstr("_a"), __fn("t_get_a"), __fn("t_set_a"))
    at = _getter(at, __cstr("_wants"), __fn("t_get_wants"), __fn("t_set_wants"))
    at = _getter(at, __cstr("grad"), __fn("t_get_grad"), __fn("t_set_grad"))
    at = _getter(at, __cstr("grad_fn"), __fn("t_get_fn"), __fn("t_set_fn"))
    at = _getter(at, __cstr("_version"), __fn("t_get_version"), __fn("t_set_version"))
    at = _getter(at, __cstr("_base"), __fn("t_get_base"), __fn("t_set_base"))
    slots = __c("calloc", 24, 16)
    at = _slot(slots, 52, __fn("t_dealloc"))
    at = _slot(at, 71, __fn("t_traverse"))          # Py_tp_traverse
    at = _slot(at, 51, __fn("t_clear"))             # Py_tp_clear
    at = _slot(at, 73, g)
    at = _slot(at, 64, methods)
    at = _slot(at, 75, __fn("t_matmul"))
    at = _slot(at, 59, __fn("t_hash"))
    at = _slot(at, 67, __fn("t_compare"))
    at = _slot(at, 5, __fn("t_subscript"))
    at = _slot(at, 7, __fn("t_add"))
    at = _slot(at, 36, __fn("t_sub"))
    at = _slot(at, 29, __fn("t_mul"))
    at = _slot(at, 37, __fn("t_div"))
    return _type(__cstr("party.torch.TensorBase"), TENSOR, 1024 + 16384, slots, 0)     # may be derived from; may be part of a cycle


def tensor_functions() -> int:
    t = __c("PyTuple_New", 5)
    at = _builtin(t, 0, __cstr("wrap"), __fn("t_wrap"))
    at = _builtin(t, at, __cstr("grad_mode"), __fn("t_grad_mode"))
    at = _builtin(t, at, __cstr("types"), __fn("t_types"))
    at = _builtin(t, at, __cstr("edge"), __fn("t_edge"))
    ml = __c("calloc", 1, 32)
    __store64(ml, __cstr("made"))
    __store64(ml + 8, __fn("t_made"))
    __store32(ml + 16, 130)             # METH_FASTCALL | METH_KEYWORDS
    __c("PyTuple_SetItem", t, at, __c("PyCFunction_NewEx", ml, 0, 0))
    return t


# Gradients worked out: the usual run, from one tensor to the leaves. (_tensor.py has the same in
# Python, for the other runs: gradients that are recorded themselves, tensors that are named.)

def _ready(heap: int, count: int, n: int) -> int:
    """Puts the place n among those that have all their gradients; the one made last is first."""
    at = count
    key = __load64(n + N_ORDER)
    while at > 0:
        up = (at - 1) // 2
        if __load64(__load64(heap + up * 8) + N_ORDER) <= key:
            break
        __store64(heap + at * 8, __load64(heap + up * 8))
        at = up
    __store64(heap + at * 8, n)
    return count + 1


def _next_ready(heap: int, count: int) -> int:
    """Takes the first of them out."""
    first = __load64(heap)
    count -= 1
    n = __load64(heap + count * 8)
    key = __load64(n + N_ORDER)
    at = 0
    while True:
        k = at * 2 + 1
        if k >= count:
            break
        if k + 1 < count and __load64(__load64(heap + k * 8 + 8) + N_ORDER) < __load64(__load64(heap + k * 8) + N_ORDER):
            k += 1
        if __load64(__load64(heap + k * 8) + N_ORDER) >= key:
            break
        __store64(heap + at * 8, __load64(heap + k * 8))
        at = k
    __store64(heap + at * 8, n)
    return first


def _ask(what: int, a: int, b: int, c: int) -> int:
    """Python's part of a run: aside(what, a, b, c)."""
    args = __c("malloc", 32)
    code = __c("PyLong_FromLongLong", what)
    __store64(args, code)
    __store64(args + 8, a)
    __store64(args + 16, b)
    __store64(args + 24, c)
    out = __c("PyObject_Vectorcall", __load64(ST + S_TASIDE), args, 4, 0)
    __c("free", args)
    __c("Py_DecRef", code)
    return out


def _to_leaf(t: int, g: int) -> int:
    """Adds the gradient g to t.grad. -1 for an error."""
    if __load64(t + T_HOOKED) != 0:
        done = _ask(0, t, g, t)
        if done == 0:
            return -1
        __c("Py_DecRef", done)
        return 0
    a = __load64(g + T_ARRAY)
    had = __load64(t + T_GRAD)
    if had == 0:
        b = __load64(a + BLOCK)
        if __load32(g) == 1 and __load32(a) == 1 and b != 0 and __load64(b) == 1 and __load64(a + FLAGS) == 1 and __load64(g + T_BASE) == 0 and __load64(a + BASE) == 0 and __load64(g + T_FN) == 0:
            __c("Py_IncRef", g)         # nobody else has it: the leaf keeps it as it is
            __store64(t + T_GRAD, g)
            return 0
        o = _tensor_of(cast(a, __load64(a + TYPE)))
        __store64(t + T_GRAD, o)
        return 0
    made = _any2(ADD, __load64(had + T_ARRAY), a, True, False)
    if made == -1 or made == 0:
        return -1
    __c("Py_DecRef", made)
    return 0


def _run_place(n: int, retain: bool) -> int:
    """Calls the function of the place n on its gradient: the gradients for its parents (a tuple or a
    list, held), or 0 for an error."""
    none = __extern("_Py_NoneStruct")
    if __load64(n + N_KEPT) != 0:       # hooks, or a tensor that keeps its gradient
        g = _ask(1, n, __load64(n + N_GRAD), none)
        if g == 0:
            return 0
        __c("Py_DecRef", __load64(n + N_GRAD))
        __store64(n + N_GRAD, g)
    back = __load64(n + N_BACK)
    watch = __load64(n + N_WATCH)
    if back == 0 or back == none:
        return _ask(2, n, none, none)
    if watch != 0 and watch != none:
        for i in range(0, __c("PyTuple_Size", watch), 2):
            if __c("PyList_GetItem", __c("PyTuple_GetItem", watch, i), 0) != __c("PyTuple_GetItem", watch, i + 1):
                if _small(__c("PyList_GetItem", __c("PyTuple_GetItem", watch, i), 0)) != _small(__c("PyTuple_GetItem", watch, i + 1)):
                    return _ask(3, n, __c("PyTuple_GetItem", watch, i), __c("PyTuple_GetItem", watch, i + 1))
    kept = __load64(n + N_OUT)
    if kept == none:
        kept = 0
    if kept != 0:
        __c("Py_IncRef", kept)
        out = _tensor_of(kept)
        yes = __extern("_Py_TrueStruct")
        __c("Py_IncRef", yes)
        __store64(out + T_WANTS, yes)
        __c("Py_IncRef", n)
        __store64(out + T_FN, n)
        pair = __c("malloc", 16)
        __store64(pair, __load64(n + N_GRAD))
        __store64(pair + 8, out)
        parts = __c("PyObject_Vectorcall", back, pair, 2, 0)
        __c("free", pair)
        __c("Py_DecRef", out)
    else:
        parts = __c("PyObject_CallOneArg", back, __load64(n + N_GRAD))
    if parts == 0:
        return 0
    if not retain and ((watch != 0 and watch != none) or kept != 0):
        _set_field(n, N_BACK, 0)
        _set_field(n, N_OUT, 0)
    if __load64(n + N_KEPT) != 0:
        after = _ask(4, n, parts, __load64(n + N_GRAD))
        __c("Py_DecRef", parts)
        parts = after
    return parts


def _give(p: int, g: int) -> int:
    """One more gradient for the place p. -1 for an error."""
    if g == __extern("_Py_NoneStruct"):
        return 0
    a = __load64(g + T_ARRAY)
    if __load64(a + TYPE) != __load64(p + N_KIND):
        g = _ask(5, p, g, g)
        if g == 0:
            return -1
        a = __load64(g + T_ARRAY)
    else:
        __c("Py_IncRef", g)
    had = __load64(p + N_GRAD)
    if had == 0:
        __store64(p + N_GRAD, g)
        return 0
    if __load64(p + N_OWN) != 0:
        made = _any2(ADD, __load64(had + T_ARRAY), a, True, False)
        __c("Py_DecRef", g)
        if made == -1 or made == 0:
            return -1
        __c("Py_DecRef", made)
        return 0
    made = _any2(ADD, __load64(had + T_ARRAY), a, False, False)
    __c("Py_DecRef", g)
    if made == -1 or made == 0:
        return -1
    __store64(p + N_GRAD, _as_tensor(made))
    __store64(p + N_OWN, 1)
    __c("Py_DecRef", had)
    return 0


def t_backward(self: int, args: int, nargs: int) -> int:
    """backward(tensor, gradient, retain): adds the gradients of the leaves to their .grad. False when
    another run is under way: then Python does it."""
    if __load64(ST + S_WALKING) != 0:
        no = __extern("_Py_FalseStruct")
        __c("Py_IncRef", no)
        return no
    retain = __load64(args + 16) == __extern("_Py_TrueStruct")
    root = _edge(__load64(args))
    if root == 0:
        return 0
    __store64(ST + S_WALKING, 1)
    run = __load64(ST + S_RUN) + 1
    __store64(ST + S_RUN, run)
    none = __extern("_Py_NoneStruct")
    room = 256
    seen = __c("malloc", room * 8)
    count = 1
    __store64(seen, root)
    __store64(root + N_RUN, run)
    __store64(root + N_WAITS, 0)
    g = __load64(args + 8)
    __c("Py_IncRef", g)
    __store64(root + N_GRAD, g)
    __store64(root + N_OWN, 0)
    at = 0
    while at < count:                   # how many gradients each place is to be given
        n = __load64(seen + at * 8)
        at += 1
        parents = __load64(n + N_PARENTS)
        if parents != 0:
            for i in range(__c("PyTuple_Size", parents)):
                p = __c("PyTuple_GetItem", parents, i)
                if p != none:
                    if __load64(p + N_RUN) == run:
                        __store64(p + N_WAITS, __load64(p + N_WAITS) + 1)
                    else:
                        __store64(p + N_RUN, run)
                        __store64(p + N_WAITS, 1)
                        __store64(p + N_GRAD, 0)
                        __store64(p + N_OWN, 0)
                        if count == room:
                            room *= 2
                            seen = __c("realloc", seen, room * 8)
                        __store64(seen + count * 8, p)
                        count += 1
    heap = __c("malloc", count * 8 + 8)
    waiting = _ready(heap, 0, root)
    fine = True
    while waiting > 0 and fine:
        n = _next_ready(heap, waiting)
        waiting -= 1
        parents = __load64(n + N_PARENTS)
        parts = 0
        if __load64(n + N_GRAD) != 0:
            leaf = __load64(n + N_LEAF)
            if leaf != 0:
                fine = _to_leaf(leaf, __load64(n + N_GRAD)) == 0
            else:
                parts = _run_place(n, retain)
                fine = parts != 0
            g = __load64(n + N_GRAD)
            __store64(n + N_GRAD, 0)
            __c("Py_DecRef", g)
        if not fine:
            break
        if parents != 0:
            listed = parts != 0 and __load64(parts + 8) == __extern("PyList_Type")
            for i in range(__c("PyTuple_Size", parents)):
                p = __c("PyTuple_GetItem", parents, i)
                if p != none:
                    if parts != 0:
                        if listed:
                            g = __c("PyList_GetItem", parts, i)
                        else:
                            g = __c("PyTuple_GetItem", parts, i)
                        if g == 0 or _give(p, g) != 0:
                            fine = False
                            break
                    left = __load64(p + N_WAITS) - 1
                    __store64(p + N_WAITS, left)
                    if left == 0:
                        waiting = _ready(heap, waiting, p)
        if parts != 0:
            __c("Py_DecRef", parts)
    if not fine:
        for i in range(count):
            n = __load64(seen + i * 8)
            g = __load64(n + N_GRAD)
            if g != 0:
                __store64(n + N_GRAD, 0)
                __c("Py_DecRef", g)
    __c("free", heap)
    __c("free", seen)
    __store64(ST + S_WALKING, 0)
    __c("Py_DecRef", root)
    if not fine:
        if __c("PyErr_Occurred") == 0:
            __c("PyErr_SetString", __load64(__extern("PyExc_RuntimeError")), __cstr("a gradient does not have the shape of what it belongs to"))
        return 0
    yes = __extern("_Py_TrueStruct")
    __c("Py_IncRef", yes)
    return yes


def t_get_hooked(o: int, closure: int) -> int:
    return __c("PyLong_FromLongLong", __load64(o + T_HOOKED))


def t_set_hooked(o: int, value: int, closure: int) -> int:
    __store64(o + T_HOOKED, _small(value))
    return 0


# An operation of party.torch as Python sees it, as a function and as a method: the usual case is
# done here, when nothing is recorded; everything else goes to the function Python has for it.
#   [count][type][how it is called][code][the Python function]

O_CALL = 16
O_CODE = 24
O_PYTHON = 32
OP = 40


def _as_tensor(o: int) -> int:
    """An array or scalar of party.numpy, which is taken over, as a tensor."""
    if o == 0:
        return 0
    if __load64(o + 8) == __load64(ST + S_TYPE):
        return _tensor_of(o)
    n = _new(0, 0, __load64(o + TYPE))
    __c("memcpy", __load64(n + DATA), __load64(o + DATA), __load64(o + ITEM))
    __c("Py_DecRef", o)
    return _tensor_of(n)


def _sizes(args: int, nargs: int, shape: int) -> int:
    """Sizes as they were given, whole numbers or one tuple or list of them, to the memory at `shape`:
    how many there are, or -1 when Python has to look at them."""
    long_t = __extern("PyLong_Type")
    if nargs == 1:
        x = __load64(args)
        t = __load64(x + 8)
        if t != long_t:
            if t == __extern("PyList_Type"):
                nargs = __c("PyList_Size", x)
            elif t == __extern("PyTuple_Type") or t == __load64(ST + S_SIZE):
                nargs = __c("PyTuple_Size", x)
            else:
                return -1
            if nargs > MOST:
                return -1
            for d in range(nargs):
                if t == __extern("PyList_Type"):
                    n = __c("PyList_GetItem", x, d)
                else:
                    n = __c("PyTuple_GetItem", x, d)
                if __load64(n + 8) != long_t:
                    return -1
                __store64(shape + d * 8, __c("PyLong_AsSsize_t", n))
            return nargs
    if nargs > MOST:
        return -1
    for d in range(nargs):
        n = __load64(args + d * 8)
        if __load64(n + 8) != long_t:
            return -1
        __store64(shape + d * 8, __c("PyLong_AsSsize_t", n))
    return nargs


def _dimension(o: int, nd: int) -> int:
    """A dimension as it was given, counted from the front; -1 when Python has to look at it."""
    if __load64(o + 8) != __extern("PyLong_Type"):
        return -1
    d = _small(o)
    if d < 0:
        d += nd
    if d < 0 or d >= nd:
        __c("PyErr_Clear")
        return -1
    return d


def _changed(o: int) -> int:
    """After a change in place: the version goes up by one, and the tensor is given back."""
    v = t_get_version(o, 0)
    __c("PyList_SetItem", v, 0, __c("PyLong_FromLongLong", _small(__c("PyList_GetItem", v, 0)) + 1))
    __c("Py_DecRef", v)
    __c("Py_IncRef", o)
    return o


def _op_window(code: int, o: int, a: int, args: int, nargs: int) -> int:
    """reshape, unsqueeze, squeeze, flatten, t, permute, expand: another window on a's memory."""
    nd = __load64(a + ND)
    shape = ST + S_OUT
    if code == 60 or code == 64:        # reshape, flatten
        if __load64(a + FLAGS) != 1 or __load64(a + SIZE) == 0 or nd == 0:
            return 0
        if code == 64:
            if nargs != 0:
                return 0
            if nd == 1:
                __c("Py_IncRef", o)
                return o
            n = 1
            __store64(shape, -1)
        else:
            n = _sizes(args, nargs, shape)
            if n < 0:
                return 0
        size = 1
        hole = -1
        for d in range(n):
            m = __load64(shape + d * 8)
            if m == -1 and hole < 0:
                hole = d
            elif m <= 0:
                return 0
            else:
                size *= m
        have = __load64(a + SIZE)
        if hole >= 0:
            if have % size != 0:
                return 0
            __store64(shape + hole * 8, have // size)
            size = have
        if size != have:
            return 0
        w = _view(a, __load64(a + DATA))
        for d in range(n):
            __store64(w + SHAPE + d * 8, __load64(shape + d * 8))
        _natural(w + STEP, n, w + SHAPE, __load64(w + ITEM))
        __store64(w + ND, n)
        __store64(w + SIZE, size)
        __store64(w + FLAGS, 1)
        return _t_seen(o, w)
    if code == 61:                      # unsqueeze
        if nargs != 1 or nd >= MOST:
            return 0
        at = _dimension(__load64(args), nd + 1)
        if at < 0:
            return 0
        w = _view(a, __load64(a + DATA))
        step = __load64(a + ITEM)
        if at < nd:
            step = __load64(a + STEP + at * 8) * __load64(a + SHAPE + at * 8)
        for d in range(nd + 1):
            k = d
            if d > at:
                k = d - 1
            if d == at:
                __store64(w + SHAPE + d * 8, 1)
                __store64(w + STEP + d * 8, step)
            else:
                __store64(w + SHAPE + d * 8, __load64(a + SHAPE + k * 8))
                __store64(w + STEP + d * 8, __load64(a + STEP + k * 8))
        _finish(w, nd + 1)
        return _t_seen(o, w)
    if code == 62:                      # squeeze
        only = -1
        if nargs == 1:
            only = _dimension(__load64(args), nd)
            if only < 0:
                return 0
        elif nargs != 0:
            return 0
        w = _view(a, __load64(a + DATA))
        k = 0
        for d in range(nd):
            n = __load64(a + SHAPE + d * 8)
            if n != 1 or (only >= 0 and d != only):
                __store64(w + SHAPE + k * 8, n)
                __store64(w + STEP + k * 8, __load64(a + STEP + d * 8))
                k += 1
        _finish(w, k)
        return _t_seen(o, w)
    if code == 63:                      # t
        if nargs != 0 or nd != 2:
            return 0
        __store64(shape, 1)
        __store64(shape + 8, 0)
        n = 2
    else:
        n = _sizes(args, nargs, shape)
        if n < nd or (code == 65 and n != nd):
            __c("PyErr_Clear")
            return 0
    if code == 66:                      # expand
        for d in range(n):
            m = __load64(shape + d * 8)
            k = d - (n - nd)
            if k < 0:
                if m < 0:
                    return 0
            elif m == -1:
                __store64(shape + d * 8, __load64(a + SHAPE + k * 8))
            elif m != __load64(a + SHAPE + k * 8) and (m < 0 or __load64(a + SHAPE + k * 8) != 1):
                return 0
        w = _view(a, __load64(a + DATA))
        for d in range(n):
            k = d - (n - nd)
            step = 0
            if k >= 0 and __load64(a + SHAPE + k * 8) == __load64(shape + d * 8):
                step = __load64(a + STEP + k * 8)
            __store64(w + SHAPE + d * 8, __load64(shape + d * 8))
            __store64(w + STEP + d * 8, step)
        _finish(w, n)
        return _t_seen(o, w)
    seen = 0                            # permute
    for d in range(n):
        k = __load64(shape + d * 8)
        if k < 0:
            k += nd
            __store64(shape + d * 8, k)
        if k < 0 or k >= nd:
            return 0
        seen = seen | (1 << k)
    if seen != (1 << nd) - 1:
        return 0
    w = _view(a, __load64(a + DATA))
    for d in range(n):
        k = __load64(shape + d * 8)
        __store64(w + SHAPE + d * 8, __load64(a + SHAPE + k * 8))
        __store64(w + STEP + d * 8, __load64(a + STEP + k * 8))
    _finish(w, n)
    return _t_seen(o, w)


def _op_over(code: int, a: int, args: int, nargs: int) -> int:
    """sum, mean, max, min, any, all, argmax, argmin: of everything, or (the first two) along one dimension."""
    t = __load64(a + TYPE)
    nd = __load64(a + ND)
    if __load64(a + SIZE) == 0 or nd == 0 or t == F2 or t > F8:
        return 0
    if code >= 48:
        if nargs != 0:
            return 0
        return _t_spread(code, a)
    mask = (1 << nd) - 1
    count = __load64(a + SIZE)
    if nargs != 0:
        if nargs != 1 or code > 41:
            return 0
        d = _dimension(__load64(args), nd)
        if d < 0:
            return 0
        mask = 1 << d
        count = __load64(a + SHAPE + d * 8)
    if code <= 41:
        if t < F2:
            if code == 41 or t == U8:
                return 0
            return _as_tensor(reduce(1, a, mask, 0, I8))
        s = _sum_over(a, mask, __load64(ST + S_THREADS))
        if code == 41:
            c = __c("PyLong_FromLongLong", count)
            m = _any2(DIV, s, c, True, False)
            __c("Py_DecRef", c)
            __c("Py_DecRef", s)
            s = m
        return _as_tensor(s)
    if code == 42:
        return _as_tensor(reduce(4, a, mask, 0, -1))
    if code == 43:
        return _as_tensor(reduce(3, a, mask, 0, -1))
    if code >= 46:
        if __load64(a + FLAGS) != 1 and nd != 1:
            return 0
        return _as_tensor(argreduce(9 if code == 46 else 8, a, -1))
    if t == U1:
        return 0
    return _as_tensor(reduce(6 if code == 44 else 7, a, mask, 0, -1))


def _op_into(code: int, o: int, a: int, args: int, nargs: int) -> int:
    """add_, sub_, mul_, div_, zero_, copy_: a change in place."""
    base = __load64(o + T_BASE)
    if base != 0 and __load64(ST + S_GRADS) != 0 and __load64(base + T_WANTS) == __extern("_Py_TrueStruct"):
        return 0
    if code == 75:                      # zero_
        if nargs != 0 or __load64(a + FLAGS) != 1:
            return 0
        __c("memset", __load64(a + DATA), 0, __load64(a + SIZE) * __load64(a + ITEM))
        return _changed(o)
    if code >= 77:
        return _t_draws(code, o, a, args, nargs)
    if nargs != 1:
        return 0
    other = __load64(args)
    y = _loose(other)
    t = __load64(a + TYPE)
    if code == 76:                      # copy_
        if y == 0 or __load64(y + TYPE) != t or __load64(a + FLAGS) != 1 or not _same_shape(a, y):
            return 0
        if __load64(y + BLOCK) == __load64(a + BLOCK):
            return 0
        _row_order(y, __load64(a + DATA), t)
        return _changed(o)
    if t != F4 and t != F8:
        return 0
    if y == 0:
        tb = __load64(other + 8)
        if tb != __extern("PyFloat_Type") and tb != __extern("PyLong_Type"):
            return 0
        y = other
    elif __load64(y + TYPE) != t:
        return 0
    made = _any2(code - 70, a, y, True, False)
    if made == -1 or made == 0:
        return 0
    __c("Py_DecRef", made)
    return _changed(o)


def _t_take(a: int, at: int, have: int) -> int:
    """The numbers of a, 4 or 8 bytes each and in order, at the places in `at`; 0 when one is not among the `have`."""
    n = __load64(at + SIZE)
    out = _like(at, __load64(a + TYPE))
    j = ST + S_SLICE
    __store64(j, __load64(out + DATA))
    __store64(j + 8, __load64(a + DATA))
    __store64(j + 16, __load64(at + DATA))
    __store64(j + 24, have)
    __store64(j + 32, __load64(a + ITEM))
    __store64(j + 40, 0)
    if n >= 16384:
        _helpers()
        __c("pk_share", __job("take_piece"), j, n, n // 24 // 1024 * 1024 + 1024)
    else:
        take_piece(j, 0, n)
    if __load64(j + 40) == 0:
        return out
    __c("Py_DecRef", out)
    return 0


def _op_pick(a: int, at: int) -> int:
    """a[at] for a tensor of whole numbers (rows of a) or of true and false (numbers of a); 0 when Python has to do it."""
    t = __load64(at + TYPE)
    item = __load64(a + ITEM)
    nd = __load64(a + ND)
    if __load64(a + FLAGS) != 1 or __load64(at + FLAGS) != 1 or nd == 0 or __load64(a + SIZE) == 0:
        return 0
    if t == B1:
        if not _same_shape(a, at):
            return 0
        places = trues(at)
        flat = _view(a, __load64(a + DATA))
        __store64(flat + SHAPE, __load64(a + SIZE))
        __store64(flat + STEP, item)
        _finish(flat, 1)
        out = take_flat(flat, places)
        __c("Py_DecRef", flat)
        __c("Py_DecRef", places)
        return out
    ad = __load64(at + ND)
    if t != I8 or ad + nd - 1 > MOST:
        return 0
    have = __load64(a + SHAPE)
    n = __load64(at + SIZE)
    p = __load64(at + DATA)
    if nd == 1 and (item == 4 or item == 8):
        out = _t_take(a, at, have)
        if out != 0:
            return out                  # otherwise one counts from the end, or is not there
    for i in range(n):
        k = __load64(p + i * 8)
        if k < -have or k >= have:
            return 0
    shape = ST + S_OUT
    for d in range(ad):
        __store64(shape + d * 8, __load64(at + SHAPE + d * 8))
    for d in range(1, nd):
        __store64(shape + (ad + d - 1) * 8, __load64(a + SHAPE + d * 8))
    out = _new(ad + nd - 1, shape, __load64(a + TYPE))
    if out == 0:
        return 0
    row = __load64(a + SIZE) // have * item
    to = __load64(out + DATA)
    x = __load64(a + DATA)
    for i in range(n):
        k = __load64(p + i * 8)
        if k < 0:
            k += have
        if row == 4:
            __store32(to + i * 4, __load32(x + k * 4))
        elif row == 8:
            __store64(to + i * 8, __load64(x + k * 8))
        else:
            __c("memcpy", to + i * row, x + k * row, row)
    return out


def _op_join(code: int, args: int, nargs: int) -> int:
    """cat and stack of tensors of one dtype."""
    seq = __load64(args)
    listed = __load64(seq + 8) == __extern("PyList_Type")
    if not listed and __load64(seq + 8) != __extern("PyTuple_Type"):
        return 0
    if listed:
        count = __c("PyList_Size", seq)
        first = __c("PyList_GetItem", seq, 0)
    else:
        count = __c("PyTuple_Size", seq)
        first = __c("PyTuple_GetItem", seq, 0)
    if count == 0 or nargs > 2:
        __c("PyErr_Clear")
        return 0
    a = _loose(first)
    if a == 0:
        return 0
    nd = __load64(a + ND)
    t = __load64(a + TYPE)
    item = __load64(a + ITEM)
    stacks = code == 81
    if nd == 0 and not stacks or (stacks and nd >= MOST):
        return 0
    at = 0
    if nargs == 2:
        at = _dimension(__load64(args + 8), nd + 1 if stacks else nd)
        if at < 0:
            return 0
    along = 0
    for i in range(count):
        x = __c("PyList_GetItem", seq, i) if listed else __c("PyTuple_GetItem", seq, i)
        x = _loose(x)
        if x == 0 or __load64(x + TYPE) != t or __load64(x + ND) != nd:
            return 0
        for d in range(nd):
            if (stacks or d != at) and __load64(x + SHAPE + d * 8) != __load64(a + SHAPE + d * 8):
                return 0
        if not stacks:
            along += __load64(x + SHAPE + at * 8)
            if nd == 1 and __load64(x + SIZE) == 0:
                return 0
    shape = ST + S_OUT
    outer = 1
    inner = item
    if stacks:
        for d in range(nd + 1):
            if d < at:
                n = __load64(a + SHAPE + d * 8)
                outer *= n
            elif d == at:
                n = count
            else:
                n = __load64(a + SHAPE + d * 8 - 8)
                inner *= n
            __store64(shape + d * 8, n)
        out = _new(nd + 1, shape, t)
        line = inner * count
    else:
        for d in range(nd):
            n = __load64(a + SHAPE + d * 8)
            if d < at:
                outer *= n
            elif d == at:
                n = along
            else:
                inner *= n
            __store64(shape + d * 8, n)
        out = _new(nd, shape, t)
        line = inner * along
    if out == 0:
        return 0
    to = __load64(out + DATA)
    for i in range(count):
        x = __c("PyList_GetItem", seq, i) if listed else __c("PyTuple_GetItem", seq, i)
        x = __load64(x + T_ARRAY)
        part = inner
        if not stacks:
            part = inner * __load64(x + SHAPE + at * 8)
        if outer == 1:
            _row_order(x, to, t)
        else:
            src = x
            if __load64(x + FLAGS) != 1:
                src = cast(x, t)
            p = __load64(src + DATA)
            if part <= 64 or outer * part >= 262144:
                j = ST + S_GIVEN
                __store64(j, outer)
                __store64(j + 8, part // item)
                __store64(j + 16, line)
                __store64(j + 24, item)
                __store64(ST + S_SLICE + 48, part)
                __store64(ST + S_SLICE + 56, item)
                _nd(0, _cast_fn(t, t), 2, j, to, j + 16, p, ST + S_SLICE + 48, 0, 0)
            else:
                for r in range(outer):
                    __c("memcpy", to + r * line, p + r * part, part)
            if src != x:
                __c("Py_DecRef", src)
        to += part
    return _tensor_of(out)


def fill_piece(j: int, first: int, count: int):
    __c("memset_pattern16", __load64(j) + first * 16, j + 8, count * 16)


def _fill_with(o: int, number: int):
    """Every number of o (in order) becomes the float64 at `number`."""
    t = __load64(o + TYPE)
    item = __load64(o + ITEM)
    bytes = __load64(o + SIZE) * item
    j = ST + S_SLICE
    __c("pk_cast", j + 8, number, 16 // item, item, 0, F8 * 16 + t)
    to = __load64(o + DATA)
    if bytes >= 262144:
        _helpers()
        __store64(j, to)
        __c("pk_share", __job("fill_piece"), j, bytes // 16, bytes // 16 // 24 // 1024 * 1024 + 1024)
        to += bytes // 16 * 16
        bytes = bytes % 16
    __c("memset_pattern16", to, j + 8, bytes)


def iota_piece(j: int, first: int, count: int):
    __c("pk_iota", __load64(j) + first * 8, count, __load64(j + 8) + first, 1)


def take_piece(j: int, first: int, count: int):
    """[to][from][places][how many there are][bytes of a number][a place that is not there]"""
    item = __load64(j + 32)
    to = __load64(j) + first * item
    p = __load64(j + 16) + first * 8
    if item == 4:
        bad = __c("pk_pickat4", to, __load64(j + 8), p, count, __load64(j + 24))
    else:
        bad = __c("pk_pickat8", to, __load64(j + 8), p, count, __load64(j + 24))
    if bad != -1:
        __store64(j + 40, 1)


def _op_make(code: int, args: int, nargs: int) -> int:
    """zeros, ones, empty, arange, tensor, in the usual kind of number."""
    if __load64(ST + S_FLOAT) < 0:      # new tensors go somewhere else
        return 0
    shape = ST + S_OUT
    if code <= 3:
        nd = _sizes(args, nargs, shape)
        if nd < 0:
            return 0
        for d in range(nd):
            if __load64(shape + d * 8) < 0:
                return 0
        t = __load64(ST + S_FLOAT)
        o = _new(nd, shape, t)
        if o == 0:
            return 0
        if code == 1:
            __c("memset", __load64(o + DATA), 0, __load64(o + SIZE) * __load64(o + ITEM))
        elif code == 2:
            __storef(ST + S_NUM, 1.0)
            _fill_with(o, ST + S_NUM)
        return _tensor_of(o)
    if nargs < 1 or nargs > 2:
        return 0
    x = __load64(args)
    if code == 4:                       # arange(n), arange(a, b)
        first = 0
        if __load64(x + 8) != __extern("PyLong_Type"):
            return 0
        last = _small(x)
        if nargs == 2:
            x = __load64(args + 8)
            if __load64(x + 8) != __extern("PyLong_Type"):
                return 0
            first = last
            last = _small(x)
        if last < first:
            return 0
        o = _vector(last - first, I8)
        if last - first >= PAR:
            _helpers()
            __store64(ST + S_SLICE, __load64(o + DATA))
            __store64(ST + S_SLICE + 8, first)
            __c("pk_share", __job("iota_piece"), ST + S_SLICE, last - first, (last - first) // 24 // 1024 * 1024 + 1024)
        else:
            __c("pk_iota", __load64(o + DATA), last - first, first, 1)
        return _tensor_of(o)
    if nargs != 1:                      # tensor: a number, a list of them, or a list of lists
        return 0
    float_t = __extern("PyFloat_Type")
    long_t = __extern("PyLong_Type")
    list_t = __extern("PyList_Type")
    nd = 0
    rows = 1
    n = 1
    if __load64(x + 8) == list_t:
        nd = 1
        n = __c("PyList_Size", x)
        if n == 0:
            return 0
        if __load64(__c("PyList_GetItem", x, 0) + 8) == list_t:
            nd = 2
            rows = n
            n = __c("PyList_Size", __c("PyList_GetItem", x, 0))
            if n == 0:
                return 0
    t = I8
    for r in range(rows):
        row = x
        if nd == 2:
            row = __c("PyList_GetItem", x, r)
            if __load64(row + 8) != list_t:
                return 0
            if __c("PyList_Size", row) != n:
                return 0
        for i in range(n):
            v = row
            if nd != 0:
                v = __c("PyList_GetItem", row, i)
            k = __load64(v + 8)
            if k == float_t:
                t = F8
            elif k != long_t:
                return 0
    if nd == 2:
        __store64(shape, rows)
        __store64(shape + 8, n)
    else:
        __store64(shape, n)
    o = _new(nd, shape, t)
    if o == 0:
        return 0
    to = __load64(o + DATA)
    for r in range(rows):
        row = x
        if nd == 2:
            row = __c("PyList_GetItem", x, r)
        for i in range(n):
            v = row
            if nd != 0:
                v = __c("PyList_GetItem", row, i)
            if t == I8:
                __store64(to, __c("PyLong_AsLongLong", v))
            else:
                __storef(to, __call("PyFloat_AsDouble", 0, 1, v))
            to += 8
    if __c("PyErr_Occurred") != 0:
        __c("Py_DecRef", o)
        return 0
    if t == F8 and __load64(ST + S_FLOAT) != F8:
        as_float = cast(o, __load64(ST + S_FLOAT))
        __c("Py_DecRef", o)
        o = as_float
    return _tensor_of(o)


def _t_gather(a: int, d: int, at: int) -> int:
    """For each place of `at` the number of a there, but with the place along dimension d that `at` says."""
    nd = __load64(a + ND)
    if __load64(at + TYPE) != I8 or __load64(at + FLAGS) != 1 or __load64(at + ND) != nd or __load64(at + SIZE) == 0:
        return 0
    for k in range(nd):
        if k != d and __load64(at + SHAPE + k * 8) > __load64(a + SHAPE + k * 8):
            return 0
    if nd == 1 and __load64(a + FLAGS) == 1 and (__load64(a + ITEM) == 4 or __load64(a + ITEM) == 8):
        return _t_take(a, at, __load64(a + SHAPE))
    have = __load64(a + SHAPE + d * 8)
    along = __load64(a + STEP + d * 8)
    item = __load64(a + ITEM)
    out = _like(at, __load64(a + TYPE))
    to = __load64(out + DATA)
    p = __load64(at + DATA)
    last = nd - 1
    n = __load64(at + SHAPE + last * 8)
    step = __load64(a + STEP + last * 8)
    if d == last:
        step = 0
    where = ST + S_XS                   # the row: where it is in each dimension but the last
    for k in range(nd):
        __store64(where + k * 8, 0)
    row = __load64(a + DATA)
    for r in range(__load64(at + SIZE) // n):
        for j in range(n):
            i = __load64(p)
            p += 8
            if i < 0 or i >= have:
                __c("Py_DecRef", out)
                return 0
            x = row + j * step + i * along
            if item == 4:
                __store32(to, __load32(x))
            elif item == 8:
                __store64(to, __load64(x))
            else:
                __c("memcpy", to, x, item)
            to += item
        k = last - 1
        while k >= 0:
            w = __load64(where + k * 8) + 1
            s = __load64(a + STEP + k * 8)
            if k == d:
                s = 0
            if w < __load64(at + SHAPE + k * 8):
                __store64(where + k * 8, w)
                row += s
                break
            __store64(where + k * 8, 0)
            row -= s * (w - 1)
            k -= 1
    return out


def n_best(self: int, args: int, nargs: int) -> int:
    """best(a, k): the k largest float32 or float64 of each row of a (in order), largest first, and their
    places; of equal ones the first first. None when one is not a number."""
    a = __load64(args)
    k = _small(__load64(args + 8))
    t = __load64(a + TYPE)
    nd = __load64(a + ND)
    n = __load64(a + SHAPE + nd * 8 - 8)
    shape = ST + S_OUT
    for d in range(nd - 1):
        __store64(shape + d * 8, __load64(a + SHAPE + d * 8))
    __store64(shape + nd * 8 - 8, k)
    where = _new(nd, shape, I8)
    best = _new(nd, shape, t)
    keys = __c("malloc", k * 8 + 8)
    x = __load64(a + DATA)
    p = __load64(where + DATA)
    top = 2139095040
    if t == F8:
        top = 9218868437227405312
    fine = True
    for r in range(__load64(a + SIZE) // n):
        have = 0
        i = -1
        while i < n - 1:
            i += 1
            if have == k and i % 16 == 0:       # past whole groups that have none
                if t == F4:
                    i += __c("pk_over_f4", x + i * 4, n - i, x + __load64(p + k * 8 - 8) * 4)
                else:
                    i += __c("pk_over_f8", x + i * 8, n - i, x + __load64(p + k * 8 - 8) * 8)
                if i >= n:
                    break
            if t == F4:                 # the bits as a whole number that orders as the number does
                b = __load32(x + i * 4)
                if b >= 2147483648:
                    b = 2147483648 - b
            else:
                b = __load64(x + i * 8)
                if b < 0:
                    b = -9223372036854775807 - 1 - b
            if b > top or b < -top:
                fine = False
                break
            if have == k:
                if b <= __load64(keys + k * 8 - 8):
                    continue
            else:
                have += 1
            j = have - 1
            while j > 0 and __load64(keys + j * 8 - 8) < b:
                __store64(keys + j * 8, __load64(keys + j * 8 - 8))
                __store64(p + j * 8, __load64(p + j * 8 - 8))
                j -= 1
            __store64(keys + j * 8, b)
            __store64(p + j * 8, i)
        if not fine:
            break
        x += n * __load64(a + ITEM)
        p += k * 8
    __c("free", keys)
    if fine:
        x = __load64(a + DATA)
        p = __load64(where + DATA)
        z = __load64(best + DATA)
        for r in range(__load64(a + SIZE) // n):
            for j in range(k):
                i = __load64(p)
                p += 8
                if t == F4:
                    __store32(z, __load32(x + i * 4))
                    z += 4
                else:
                    __store64(z, __load64(x + i * 8))
                    z += 8
            x += n * __load64(a + ITEM)
        out = __c("PyTuple_New", 2)
        __c("PyTuple_SetItem", out, 0, best)
        __c("PyTuple_SetItem", out, 1, where)
        return out
    __c("Py_DecRef", where)
    __c("Py_DecRef", best)
    return _nothing()


def _t_length(a: int) -> int:
    """The root of the sum of the squares of everything, for numbers in order; 0 when Python has to do it."""
    if __load64(a + FLAGS) & 1 == 0:
        return 0
    t = __load64(a + TYPE)
    o = _new(0, 0, t)
    if t == F4:
        __c("pk_norm_f4", __load64(o + DATA), __load64(a + DATA), __load64(a + SIZE))
    else:
        __c("pk_norm_f8", __load64(o + DATA), __load64(a + DATA), __load64(a + SIZE))
    return _tensor_of(o)


def _t_parts(code: int, o: int, a: int, args: int, nargs: int) -> int:
    """split, chunk, unbind: windows that lie one after the other along a dimension."""
    nd = __load64(a + ND)
    d = 0
    size = 0
    if code != 58:
        if nargs == 0:
            return 0
        x = __load64(args)
        if __load64(x + 8) != __extern("PyLong_Type"):
            return 0
        size = _small(x)
        if size <= 0:
            return 0
        args += 8
        nargs -= 1
    if nargs > 1 or nd == 0:
        return 0
    if nargs == 1:
        d = _dimension(__load64(args), nd)
        if d < 0:
            return 0
    n = __load64(a + SHAPE + d * 8)
    if n == 0:
        return 0
    if code == 57:
        size = (n + size - 1) // size
    if code == 58:
        size = 1
    count = (n + size - 1) // size
    step = __load64(a + STEP + d * 8)
    out = __c("PyTuple_New", count)
    for i in range(count):
        w = _view(a, __load64(a + DATA) + i * size * step)
        k = 0
        for j in range(nd):
            if j != d or code != 58:
                m = __load64(a + SHAPE + j * 8)
                if j == d:
                    m = size
                    if m > n - i * size:
                        m = n - i * size
                __store64(w + SHAPE + k * 8, m)
                __store64(w + STEP + k * 8, __load64(a + STEP + j * 8))
                k += 1
        _finish(w, k)
        t = _t_seen(o, w)
        __store64(t + T_STAMP, ONE_OF_MANY)
        __c("PyTuple_SetItem", out, i, t)
    return out


def _t_spread(code: int, a: int) -> int:
    """var (48) and std (49) of everything, in float64 as far as that goes."""
    t = __load64(a + TYPE)
    count = __load64(a + SIZE)
    if count < 2 or (t != F4 and t != F8):
        return 0
    mask = (1 << __load64(a + ND)) - 1
    wide = cast(a, F8)
    total = _as_tensor(reduce(1, wide, mask, 0, -1))
    of = count * 1.0
    centre = __loadf(__load64(__load64(total + T_ARRAY) + DATA)) / of
    __c("Py_DecRef", total)
    c = __call("PyFloat_FromDouble", 1, 0, centre)
    __c("Py_DecRef", _any2(SUB, wide, c, True, False))
    __c("Py_DecRef", c)
    __c("Py_DecRef", _any2(MUL, wide, wide, True, False))
    total = _as_tensor(reduce(1, wide, mask, 0, -1))
    __c("Py_DecRef", wide)
    out = _new(0, 0, t)
    tmp = ST + S_NUM
    __storef(tmp, __loadf(__load64(__load64(total + T_ARRAY) + DATA)) / (of - 1.0))
    __c("Py_DecRef", total)
    __c("pk_cast", __load64(out + DATA), tmp, 1, 0, 0, F8 * 16 + t)
    if code == 48:
        return _tensor_of(out)
    root = _any1(SQRT, out, False)
    __c("Py_DecRef", out)
    return _as_tensor(root)


def _t_other(code: int, o: int, a: int, args: int, nargs: int) -> int:
    """gather, equal, cumsum, clamp, masked_fill, to, split, chunk, unbind, item."""
    t = __load64(a + TYPE)
    nd = __load64(a + ND)
    if code == 59:
        if nargs != 0 or __load64(a + SIZE) != 1:
            return 0
        return _as_python(t, __load64(a + DATA))
    if code >= 56:
        return _t_parts(code, o, a, args, nargs)
    if code == 55:                      # to(dtype)
        if nargs != 1 or t >= C8:
            return 0
        for k in range(16):
            if __load64(args) == __load64(ST + S_TDTYPES + k * 8):
                if k == t:
                    __c("Py_IncRef", o)
                    return o
                return _tensor_of(cast(a, k))
        return 0
    if code == 53:                      # clamp(min, max): either may be None
        if nargs != 2 or (t != F4 and t != F8):
            return 0
        made = 0
        for i in range(2):
            x = __load64(args + i * 8)
            if x != __extern("_Py_NoneStruct"):
                if __load64(x + 8) != __extern("PyFloat_Type") and __load64(x + 8) != __extern("PyLong_Type"):
                    if made != 0:
                        __c("Py_DecRef", made)
                    return 0
                if made == 0:
                    made = _any2(MAXIMUM + i, a, x, False, False)
                    if made == -1 or made == 0:
                        return 0
                else:
                    __c("Py_DecRef", _any2(MAXIMUM + i, made, x, True, False))
        return _as_tensor(made)
    if nargs == 0 or __load64(a + SIZE) == 0 or nd == 0:
        return 0
    if code == 52:                      # cumsum: floats are added up as float64
        d = _dimension(__load64(args), nd)
        if nargs != 1 or d < 0 or (t != F4 and t != F8 and t != I8):
            return 0
        if t != F4:
            return _tensor_of(_running(0, a, d, t))
        wide = _running(0, a, d, F8)
        made = cast(wide, F4)
        __c("Py_DecRef", wide)
        return _tensor_of(made)
    if code == 51:                      # equal
        b = _loose(__load64(args))
        if nargs != 1 or b == 0 or __load64(b + TYPE) != t or not _same_shape(a, b):
            return 0
        made = _any2(EQ, a, b, False, False)
        if made == -1 or made == 0:
            return 0
        whole = _as_tensor(reduce(7, made, (1 << nd) - 1, 0, -1))
        __c("Py_DecRef", made)
        yes = __extern("_Py_FalseStruct")
        if __load8(__load64(__load64(whole + T_ARRAY) + DATA)) != 0:
            yes = __extern("_Py_TrueStruct")
        __c("Py_DecRef", whole)
        __c("Py_IncRef", yes)
        return yes
    if nargs != 2:
        return 0
    if code == 50:                      # gather
        d = _dimension(__load64(args), nd)
        at = _loose(__load64(args + 8))
        if d < 0 or at == 0:
            return 0
        made = _t_gather(a, d, at)
        if made == 0:
            return 0
        return _tensor_of(made)
    mask = _loose(__load64(args))       # masked_fill with a number
    x = __load64(args + 8)
    if mask == 0 or __load64(mask + TYPE) != B1 or (t != F4 and t != F8):
        return 0
    if __load64(x + 8) != __extern("PyFloat_Type") and __load64(x + 8) != __extern("PyLong_Type"):
        return 0
    one = _new(0, 0, t)
    _float_at(ST + S_NUM, x)
    __c("pk_cast", __load64(one + DATA), ST + S_NUM, 1, 0, 0, F8 * 16 + t)
    given = ST + S_GIVEN
    __store64(given, mask)
    __store64(given + 8, one)
    __store64(given + 16, a)
    made = n_choose(0, given, 3)
    __c("Py_DecRef", one)
    if made == 0:
        return 0
    if made == __extern("_Py_NoneStruct") or not _same_shape(made, a):
        __c("Py_DecRef", made)
        return 0
    return _tensor_of(made)


def _t_draws(code: int, o: int, a: int, args: int, nargs: int) -> int:
    """uniform_, normal_, bernoulli_ from the usual generator."""
    t = __load64(a + TYPE)
    if (t != F4 and t != F8) or __load64(a + FLAGS) != 1:
        return 0
    first = __load64(ST + S_FZERO)
    second = __load64(ST + S_FONE)
    if code == 79:
        if nargs != 1:
            return 0
        first = __load64(args)
    elif nargs == 2:
        first = __load64(args)
        second = __load64(args + 8)
    elif nargs != 0:
        return 0
    float_t = __extern("PyFloat_Type")
    long_t = __extern("PyLong_Type")
    if (__load64(first + 8) != float_t and __load64(first + 8) != long_t) or (__load64(second + 8) != float_t and __load64(second + 8) != long_t):
        return 0
    x = __call("PyFloat_AsDouble", 0, 1, first)
    y = __call("PyFloat_AsDouble", 0, 1, second)
    if not (x > -1.0e38 and x < 1.0e38 and y > -1.0e38 and y < 1.0e38):
        return 0
    if (code == 77 and x > y) or (code == 78 and y < 0.0) or (code == 79 and (x < 0.0 or x > 1.0)):
        return 0
    if _draw(__load64(__load64(ST + S_RSTATE) + DATA), code - 77, a, first, second) == 0:
        return 0
    return _changed(o)


def _t_vectors(a: int, b: int) -> int:
    """The products with a vector: as a table of one row, or one column."""
    na = __load64(a + ND)
    nb = __load64(b + ND)
    if na > 2 or nb > 2 or na == 0 or nb == 0 or (na == 2 and nb == 2):
        return 0
    x = a
    y = b
    t = __load64(a + TYPE)
    if na == 1 and nb == 1:
        n = __load64(a + SHAPE)
        item = __load64(a + ITEM)
        if (t != F4 and t != F8) or __load64(b + TYPE) != t or n != __load64(b + SHAPE) or n == 0 or __load64(a + STEP) <= 0 or __load64(b + STEP) <= 0:
            return 0
        o = _new(0, 0, t)
        if t == F4:
            __c("pk_dot_f4", __load64(o + DATA), n, __load64(a + DATA), __load64(a + STEP) // item, __load64(b + DATA), __load64(b + STEP) // item)
        else:
            __c("pk_dot_f8", __load64(o + DATA), n, __load64(a + DATA), __load64(a + STEP) // item, __load64(b + DATA), __load64(b + STEP) // item)
        return o
    if na == 1:
        x = _view(a, __load64(a + DATA))
        __store64(x + SHAPE, 1)
        __store64(x + SHAPE + 8, __load64(a + SHAPE))
        __store64(x + STEP, __load64(a + SHAPE) * __load64(a + STEP))
        __store64(x + STEP + 8, __load64(a + STEP))
        _finish(x, 2)
    if nb == 1:
        y = _view(b, __load64(b + DATA))
        __store64(y + SHAPE, __load64(b + SHAPE))
        __store64(y + SHAPE + 8, 1)
        __store64(y + STEP, __load64(b + STEP))
        __store64(y + STEP + 8, __load64(b + ITEM))
        _finish(y, 2)
    o = _matmul(x, y)
    if na == 1:
        __c("Py_DecRef", x)
    if nb == 1:
        __c("Py_DecRef", y)
    if o == 0:
        return 0
    k = 0
    if na == 2:
        __store64(o + SHAPE, __load64(a + SHAPE))
        k = 1
    elif nb == 2:
        __store64(o + SHAPE, __load64(b + SHAPE + 8))
        k = 1
    __store64(o + STEP, __load64(o + ITEM))
    _finish(o, k)
    return o


def _op_do(code: int, o: int, a: int, args: int, nargs: int) -> int:
    """The operation with this number for the tensor o, whose array is a, and the arguments after it."""
    t = __load64(a + TYPE)
    if code < 40:                       # number by number
        if nargs != 0 or (t != F4 and t != F8):
            return 0
        if code > 30:
            made = _any1(code - 30, a, False)
            if made == -1:
                return 0
            return _as_tensor(made)
        if __load64(a + FLAGS) != 1 or __load64(a + SIZE) == 0:
            return 0
        return _tensor_of(_mathematics(code - 10, a))
    if code < 50:
        return _op_over(code, a, args, nargs)
    if code < 60:
        return _t_other(code, o, a, args, nargs)
    if code < 70:
        return _op_window(code, o, a, args, nargs)
    if code < 80:
        return _op_into(code, o, a, args, nargs)
    if code < 90:
        return 0
    if code == 90:                      # softmax along the last dimension
        nd = __load64(a + ND)
        if nargs != 1 or (t != F4 and t != F8) or __load64(a + FLAGS) != 1 or __load64(a + SIZE) == 0 or nd == 0:
            return 0
        if _dimension(__load64(args), nd) != nd - 1:
            return 0
        __store64(ST + S_NUM, a)
        return _tensor_of(n_softmax(0, ST + S_NUM, 1))
    if code == 91:                      # clone
        if nargs != 0 or __load64(a + FLAGS) != 1:
            return 0
        return _tensor_of(cast(a, t))
    if code == 99:                      # prod
        if nargs != 0 or (t != F4 and t != F8 and t != I8) or __load64(a + SIZE) == 0 or __load64(a + ND) == 0:
            return 0
        __store64(ST + S_FREELY, 1)     # PyTorch too multiplies a long row in parts, one to a thread
        o = reduce(2, a, (1 << __load64(a + ND)) - 1, 0, -1)
        __store64(ST + S_FREELY, 0)
        return _as_tensor(o)
    if code == 98:                      # flip
        nd = __load64(a + ND)
        shape = ST + S_OUT
        n = _sizes(args, nargs, shape)
        if n < 1 or nd == 0 or __load64(a + SIZE) == 0:
            return 0
        seen = 0
        for d in range(n):
            k = __load64(shape + d * 8)
            if k < 0:
                k += nd
            if k < 0 or k >= nd or (seen >> k) & 1:
                return 0
            seen = seen | (1 << k)
        start = __load64(a + DATA)
        for d in range(nd):
            if (seen >> d) & 1:
                start += __load64(a + STEP + d * 8) * (__load64(a + SHAPE + d * 8) - 1)
        w = _view(a, start)
        for d in range(nd):
            step = __load64(a + STEP + d * 8)
            if (seen >> d) & 1:
                step = -step
            __store64(w + SHAPE + d * 8, __load64(a + SHAPE + d * 8))
            __store64(w + STEP + d * 8, step)
        _finish(w, nd)
        __store64(w + FLAGS, 0)
        o = cast(w, t)
        __c("Py_DecRef", w)
        return _tensor_of(o)
    if code == 92:                      # pow(2), pow(3), pow(0.5)
        if nargs != 1 or (t != F4 and t != F8):
            return 0
        k = __load64(args)
        if __load64(k + 8) == __extern("PyFloat_Type"):
            x = __call("PyFloat_AsDouble", 0, 1, k)
            if x != 0.5:
                return 0
            made = _any1(SQRT, a, False)
            if made == -1:
                return 0
            return _as_tensor(made)
        if __load64(k + 8) != __extern("PyLong_Type"):
            return 0
        power = _small(k)
        if power != 2 and power != 3:
            __c("PyErr_Clear")
            return 0
        made = _any2(MUL, a, a, False, False)
        if made == -1:
            return 0
        if power == 3:
            cube = _any2(MUL, made, a, False, False)
            __c("Py_DecRef", made)
            made = cube
        return _as_tensor(made)
    if code == 94:                      # norm
        if nargs != 0 or (t != F4 and t != F8) or __load64(a + SIZE) == 0 or __load64(a + ND) == 0:
            return 0
        return _t_length(a)
    if code == 93:                      # relu
        if nargs != 0 or (t != F4 and t != F8) or __load64(a + FLAGS) != 1 or __load64(a + SIZE) == 0:
            return 0
        k = __c("PyLong_FromLongLong", 4)
        __store64(ST + S_NUM, k)
        __store64(ST + S_NUM + 8, a)
        return _tensor_of(n_map(0, ST + S_NUM, 2))
    if nargs != 1:
        return 0
    other = __load64(args)
    if code >= 100:                     # two operands
        return _t_try(code - 100, o, other)
    b = _loose(other)                   # products
    if b == 0:
        return 0
    if code == 95 and (__load64(a + ND) != 2 or __load64(b + ND) != 2):
        return 0
    if code == 96 and (__load64(a + ND) != 3 or __load64(b + ND) != 3):
        return 0
    made = _chains(a, b)
    if made == 0:
        made = _matmul(a, b)
    if made == 0 and code == 97:
        made = _t_vectors(a, b)
    if made == 0:
        return 0
    return _tensor_of(made)


def op_raw(f: int, args: int, nargsf: int, kwnames: int) -> int:
    """The operation as if nothing were recorded, for the functions that record it themselves: its
    result, or None when it is not the usual case."""
    grads = __load64(ST + S_GRADS)
    __store64(ST + S_GRADS, 0)
    nargs = nargsf & MAXINT
    code = __load64(f + O_CODE)
    out = 0
    if kwnames == 0 and nargs > 0:
        if code == 80 or code == 81:
            out = _op_join(code, args, nargs)
        else:
            a = _loose(__load64(args))
            if a != 0:
                out = _op_do(code, __load64(args), a, args + 8, nargs - 1)
            elif code > 100 and nargs == 2:
                out = _t_try(code - 100, __load64(args), __load64(args + 8))
    __store64(ST + S_GRADS, grads)
    if out != 0 and out != -1:
        return out
    __c("PyErr_Clear")
    return _nothing()


def op_call(f: int, args: int, nargsf: int, kwnames: int) -> int:
    nargs = nargsf & MAXINT
    code = __load64(f + O_CODE)
    given = nargs
    if code == 53 and nargs > 0:        # clamp: min and max, in their places or by name
        o = __load64(args)
        a = _loose(o)
        if a != 0 and nargs <= 3:
            limits = ST + S_GIVEN
            __store64(limits, __extern("_Py_NoneStruct"))
            __store64(limits + 8, __extern("_Py_NoneStruct"))
            for i in range(nargs - 1):
                __store64(limits + i * 8, __load64(args + 8 + i * 8))
            fine = True
            if kwnames != 0:
                for i in range(__c("PyTuple_Size", kwnames)):
                    name = __c("PyTuple_GetItem", kwnames, i)
                    if name == __load64(ST + S_NAME_LOW) and nargs < 2:
                        __store64(limits, __load64(args + (nargs + i) * 8))
                    elif name == __load64(ST + S_NAME_HIGH) and nargs < 3:
                        __store64(limits + 8, __load64(args + (nargs + i) * 8))
                    else:
                        fine = False
            if fine:
                out = _t_other(code, o, a, limits, 2)
                if out != 0:
                    return out
                __c("PyErr_Clear")
        return __c("PyObject_Vectorcall", __load64(f + O_PYTHON), args, nargs, kwnames)
    if kwnames != 0:                    # dim=, where it stands in its place anyway
        if nargs != 1 or (code != 40 and code != 41 and code != 80 and code != 81 and code != 90 and code != 61 and code != 62):
            return __c("PyObject_Vectorcall", __load64(f + O_PYTHON), args, nargs, kwnames)
        if __c("PyTuple_Size", kwnames) != 1 or __c("PyTuple_GetItem", kwnames, 0) != __load64(ST + S_NAME_DIM):
            return __c("PyObject_Vectorcall", __load64(f + O_PYTHON), args, nargs, kwnames)
        given = 2
    out = 0
    if code < 10:
        out = _op_make(code, args, given)
    elif given > 0:
        if code == 80 or code == 81:
            out = _op_join(code, args, given)
        else:
            o = __load64(args)
            a = _loose(o)
            if a != 0:
                out = _op_do(code, o, a, args + 8, given - 1)
    if out != 0 and out != -1:
        return out
    __c("PyErr_Clear")
    return __c("PyObject_Vectorcall", __load64(f + O_PYTHON), args, nargs, kwnames)


def op_get(f: int, o: int, kind: int) -> int:
    """As a method."""
    if o == 0:
        __c("Py_IncRef", f)
        return f
    return __c("PyMethod_New", f, o)


def op_dealloc(f: int):
    __c("Py_DecRef", __load64(f + O_PYTHON))
    __c("PyObject_Free", f)


def op_python(f: int, closure: int) -> int:
    p = __load64(f + O_PYTHON)
    __c("Py_IncRef", p)
    return p


def op_name(f: int, closure: int) -> int:
    return __c("PyObject_GetAttrString", __load64(f + O_PYTHON), __cstr("__name__"))


def op_doc(f: int, closure: int) -> int:
    return __c("PyObject_GetAttrString", __load64(f + O_PYTHON), __cstr("__doc__"))


def t_op(self: int, args: int, nargs: int) -> int:
    """op(code, python): the operation with this number; `python` does what it leaves. Without it
    (None) the operation as if nothing were recorded."""
    f = __c("PyObject_Malloc", OP)
    __c("PyObject_Init", f, __load64(ST + S_OP))
    __store64(f + O_CALL, __fn("op_call"))
    __store64(f + O_CODE, _small(__load64(args)))
    p = __load64(args + 8)
    if p == __extern("_Py_NoneStruct"):
        __store64(f + O_CALL, __fn("op_raw"))
    __c("Py_IncRef", p)
    __store64(f + O_PYTHON, p)
    return f


def t_usual(self: int, args: int, nargs: int) -> int:
    """usual(kind): the kind of float that is meant when none is named. usual(state, dtypes): the
    state of the usual generator, and PyTorch's dtypes by kind."""
    if nargs == 2:
        x = __load64(args)
        __c("Py_IncRef", x)
        __store64(ST + S_RSTATE, x)
        for k in range(__c("PyTuple_Size", __load64(args + 8))):
            x = __c("PyTuple_GetItem", __load64(args + 8), k)
            __c("Py_IncRef", x)
            __store64(ST + S_TDTYPES + k * 8, x)
        return _nothing()
    __store64(ST + S_FLOAT, _small(__load64(args)))
    return _nothing()


def op_type() -> int:
    __store64(ST + S_FLOAT, F4)
    __store64(ST + S_NAME_DIM, __c("PyUnicode_InternFromString", __cstr("dim")))
    __store64(ST + S_NAME_LOW, __c("PyUnicode_InternFromString", __cstr("min")))
    __store64(ST + S_NAME_HIGH, __c("PyUnicode_InternFromString", __cstr("max")))
    __store64(ST + S_FZERO, __call("PyFloat_FromDouble", 1, 0, 0.0))
    __store64(ST + S_FONE, __call("PyFloat_FromDouble", 1, 0, 1.0))
    members = __c("calloc", 2, 40)
    __store64(members, __cstr("__vectorcalloffset__"))
    __store32(members + 8, 19)
    __store64(members + 16, O_CALL)
    __store32(members + 24, 1)
    g = __c("calloc", 4, 40)
    at = _getter(g, __cstr("__name__"), __fn("op_name"), 0)
    at = _getter(at, __cstr("__doc__"), __fn("op_doc"), 0)
    at = _getter(at, __cstr("__wrapped__"), __fn("op_python"), 0)
    slots = __c("calloc", 8, 16)
    at = _slot(slots, 52, __fn("op_dealloc"))
    at = _slot(at, 72, members)
    at = _slot(at, 73, g)
    at = _slot(at, 54, __fn("op_get"))              # Py_tp_descr_get
    at = _slot(at, 50, __extern("PyVectorcall_Call"))
    tp = _type(__cstr("party.torch.Operation"), OP, 128 + 2048 + 131072, slots, 0)      # called the fast way; a method as it is
    __store64(ST + S_OP, tp)
    t = __c("PyTuple_New", 4)
    at = _builtin(t, 0, __cstr("op"), __fn("t_op"))
    at = _builtin(t, at, __cstr("usual"), __fn("t_usual"))
    at = _builtin(t, at, __cstr("best"), __fn("n_best"))
    at = _builtin(t, at, __cstr("backward"), __fn("t_backward"))
    return t


# ---- the types -----------------------------------------------------------------------

def _slot(at: int, which: int, value: int) -> int:
    __store32(at, which)
    __store64(at + 8, value)
    return at + 16


def _getter(at: int, name: int, fn: int, setter: int) -> int:
    __store64(at, name)
    __store64(at + 8, fn)
    __store64(at + 16, setter)
    __store64(at + 24, 0)
    __store64(at + 32, 0)
    return at + 40


def _method(at: int, name: int, fn: int) -> int:
    __store64(at, name)
    __store64(at + 8, fn)
    __store32(at + 16, 130)             # METH_FASTCALL | METH_KEYWORDS
    __store64(at + 24, 0)
    return at + 32


def _type(name: int, size: int, flags: int, slots: int, bases: int) -> int:
    spec = __c("calloc", 1, 40)
    __store64(spec, name)
    __store32(spec + 8, size)
    __store32(spec + 16, flags)
    __store64(spec + 24, slots)
    return __c("PyType_FromSpecWithBases", spec, bases)


def abstract_new(tp: int, args: int, kwargs: int) -> int:
    """An instance of a class derived from one of these; they themselves have none."""
    for i in range(8):
        if tp == __load64(ST + S_ABSTRACT + i * 8):
            __c("PyErr_Format", __load64(__extern("PyExc_TypeError")), __cstr("cannot create this type's instances"))
            return 0
    return __c("PyType_GenericAlloc", tp, 0)


def _abstract(name: int, base: int) -> int:
    """A type nothing is an instance of directly: numpy.generic, numpy.floating ..."""
    slots = __c("calloc", 2, 16)
    bases = 0
    if base != 0:
        bases = _tuple1(base)
    _slot(slots, 65, __fn("abstract_new"))
    return _type(name, 0, 1024, slots, bases)


def _numbers(at: int) -> int:
    """The operators every array and scalar has."""
    at = _slot(at, 52, __fn("dealloc"))             # Py_tp_dealloc
    at = _slot(at, 1, __fn("getbuffer"))            # Py_bf_getbuffer
    at = _slot(at, 5, __fn("subscript"))            # Py_mp_subscript
    at = _slot(at, 67, __fn("compare"))             # Py_tp_richcompare
    at = _slot(at, 30, __fn("nb_neg"))              # Py_nb_negative
    at = _slot(at, 32, __fn("nb_pos"))              # Py_nb_positive
    at = _slot(at, 6, __fn("nb_abs"))               # Py_nb_absolute
    at = _slot(at, 27, __fn("nb_invert"))           # Py_nb_invert
    at = _slot(at, 75, __fn("nb_matmul"))           # Py_nb_matrix_multiply
    at = _slot(at, 7, __fn("nb_add"))               # Py_nb_add
    at = _slot(at, 36, __fn("nb_sub"))              # Py_nb_subtract
    at = _slot(at, 29, __fn("nb_mul"))              # Py_nb_multiply
    at = _slot(at, 37, __fn("nb_div"))              # Py_nb_true_divide
    at = _slot(at, 12, __fn("nb_floordiv"))         # Py_nb_floor_divide
    at = _slot(at, 34, __fn("nb_mod"))              # Py_nb_remainder
    at = _slot(at, 33, __fn("nb_pow"))              # Py_nb_power
    at = _slot(at, 8, __fn("nb_and"))               # Py_nb_and
    at = _slot(at, 31, __fn("nb_or"))               # Py_nb_or
    at = _slot(at, 38, __fn("nb_xor"))              # Py_nb_xor
    at = _slot(at, 28, __fn("nb_shl"))              # Py_nb_lshift
    at = _slot(at, 35, __fn("nb_shr"))              # Py_nb_rshift
    at = _slot(at, 11, __fn("nb_float"))            # Py_nb_float
    at = _slot(at, 26, __fn("nb_int"))              # Py_nb_int
    at = _slot(at, 13, __fn("nb_index"))            # Py_nb_index
    at = _slot(at, 9, __fn("nb_bool"))              # Py_nb_bool
    return at


def setup(slow: int, slow_method: int, slow_item: int, slow_set: int, slow_new: int, error: int, dtypes: int) -> int:
    """Makes the types, once. Python gives the functions for what is not done here and the
    dtype objects (a tuple, by kind); it gets the array type back."""
    global ST
    if ST != 0:
        t = __load64(ST + S_TYPE)
        __c("Py_IncRef", t)
        return t
    st = __c("calloc", 1, ROOM)
    __store64(st + S_ARGS, __c("malloc", 64))
    __store64(st + S_FREE_AT, __c("malloc", KEEP * 8))
    __store64(st + S_SFREE_AT, __c("malloc", KEEP * 8))
    __store64(st + S_CACHE, __c("calloc", 8, 16))
    __store64(st + S_LITTLE, __c("calloc", LITTLE // 16 + 1, 16))
    two_ = _tuple2(slow, error)             # where a tuple of this CPython has its entries
    at = 24
    while __load64(two_ + at) != slow or __load64(two_ + at + 8) != error:
        at += 8
    __store64(st + S_ENTRIES, at)
    __store64(st + S_DEALLOC, __fn("dealloc"))
    __store64(st + S_THREADS, 1)
    for at, what in [(S_SLOW, slow), (S_SLOW_METHOD, slow_method), (S_SLOW_ITEM, slow_item), (S_SLOW_SET, slow_set), (S_SLOW_NEW, slow_new), (S_ERROR, error)]:
        __c("Py_IncRef", what)
        __store64(st + at, what)
    for i in range(14):
        d = __c("PyTuple_GetItem", dtypes, i)
        __c("Py_IncRef", d)
        __store64(st + S_DTYPES + i * 8, d)
    __store64(st + S_FPMASK, 7)                     # all but what is too small
    __store64(st + S_NAME_SUM, __c("PyUnicode_InternFromString", __cstr("sum")))
    __store64(st + S_NAME_MEAN, __c("PyUnicode_InternFromString", __cstr("mean")))
    __store64(st + S_NAME_AXIS, __c("PyUnicode_InternFromString", __cstr("axis")))
    # CPython 3.14 and later can say that an operand is a value nothing else sees
    __store64(st + S_UNIQUE, __c("dlsym", -2, __cstr("PyUnstable_Object_IsUniqueReferencedTemporary")))

    __store64(st + S_NAME_KEEPDIMS, __c("PyUnicode_InternFromString", __cstr("keepdims")))
    __store64(st + S_NAME_DTYPE, __c("PyUnicode_InternFromString", __cstr("dtype")))
    __store64(st + S_SPECS, __c("PyObject_GetAttrString", __load64(__load64(st + S_DTYPES) + 8), __cstr("_specs")))

    getters = __c("calloc", 12, 40)
    at = _getter(getters, __cstr("shape"), __fn("get_shape"), __fn("set_shape"))
    at = _getter(at, __cstr("strides"), __fn("get_steps"), __fn("set_steps"))
    at = _getter(at, __cstr("ndim"), __fn("get_ndim"), 0)
    at = _getter(at, __cstr("size"), __fn("get_size"), 0)
    at = _getter(at, __cstr("itemsize"), __fn("get_itemsize"), 0)
    at = _getter(at, __cstr("nbytes"), __fn("get_nbytes"), 0)
    at = _getter(at, __cstr("dtype"), __fn("get_dtype"), __fn("set_dtype"))
    at = _getter(at, __cstr("T"), __fn("get_T"), 0)
    at = _getter(at, __cstr("_base"), __fn("get_base"), 0)
    methods = __c("calloc", 32, 32)
    at = _method(methods, __cstr("sum"), __fn("m_sum"))
    at = _method(at, __cstr("mean"), __fn("m_mean"))
    at = _method(at, __cstr("prod"), __fn("m_prod"))
    at = _method(at, __cstr("min"), __fn("m_min"))
    at = _method(at, __cstr("max"), __fn("m_max"))
    at = _method(at, __cstr("any"), __fn("m_any"))
    at = _method(at, __cstr("all"), __fn("m_all"))
    at = _method(at, __cstr("argmin"), __fn("m_argmin"))
    at = _method(at, __cstr("argmax"), __fn("m_argmax"))
    at = _method(at, __cstr("std"), __fn("m_std"))
    at = _method(at, __cstr("var"), __fn("m_var"))
    at = _method(at, __cstr("astype"), __fn("m_astype"))
    at = _method(at, __cstr("copy"), __fn("m_copy"))
    at = _method(at, __cstr("reshape"), __fn("m_reshape"))
    at = _method(at, __cstr("ravel"), __fn("m_ravel"))
    at = _method(at, __cstr("flatten"), __fn("m_flatten"))
    at = _method(at, __cstr("transpose"), __fn("m_transpose"))
    at = _method(at, __cstr("clip"), __fn("m_clip"))
    at = _method(at, __cstr("cumsum"), __fn("m_cumsum"))
    at = _method(at, __cstr("cumprod"), __fn("m_cumprod"))
    at = _method(at, __cstr("argsort"), __fn("m_argsort"))

    # the array
    slots = __c("calloc", 48, 16)
    at = _numbers(slots)
    at = _slot(at, 73, getters)                     # Py_tp_getset
    at = _slot(at, 64, methods)                     # Py_tp_methods
    at = _slot(at, 4, __fn("length"))               # Py_mp_length
    at = _slot(at, 3, __fn("ass_subscript"))        # Py_mp_ass_subscript
    at = _slot(at, 76, __fn("nb_imatmul"))          # Py_nb_inplace_matrix_multiply
    at = _slot(at, 14, __fn("nb_iadd"))             # Py_nb_inplace_add
    at = _slot(at, 23, __fn("nb_isub"))             # Py_nb_inplace_subtract
    at = _slot(at, 18, __fn("nb_imul"))             # Py_nb_inplace_multiply
    at = _slot(at, 24, __fn("nb_idiv"))             # Py_nb_inplace_true_divide
    at = _slot(at, 16, __fn("nb_ifloordiv"))        # Py_nb_inplace_floor_divide
    at = _slot(at, 21, __fn("nb_imod"))             # Py_nb_inplace_remainder
    at = _slot(at, 20, __fn("nb_ipow"))             # Py_nb_inplace_power
    at = _slot(at, 15, __fn("nb_iand"))             # Py_nb_inplace_and
    at = _slot(at, 19, __fn("nb_ior"))              # Py_nb_inplace_or
    at = _slot(at, 25, __fn("nb_ixor"))             # Py_nb_inplace_xor
    at = _slot(at, 17, __fn("nb_ishl"))             # Py_nb_inplace_lshift
    at = _slot(at, 22, __fn("nb_ishr"))             # Py_nb_inplace_rshift
    at = _slot(at, 65, __fn("scalar_new"))          # Py_tp_new
    weak = __c("calloc", 2, 40)
    __store64(weak, __cstr("__weaklistoffset__"))
    __store32(weak + 8, 19)
    __store64(weak + 16, WEAK)
    __store32(weak + 24, 1)
    at = _slot(at, 72, weak)                        # Py_tp_members
    t = _type(__cstr("party.numpy.ndarray"), OBJECT, 1024 + 32, slots, 0)       # others may be derived from it; `match` takes it apart like a list
    if t == 0:
        return 0
    __store64(st + S_TYPE, t)

    # numpy.generic and what derives from it
    generic = _abstract(__cstr("party.numpy.generic"), 0)
    number = _abstract(__cstr("party.numpy.number"), generic)
    integer = _abstract(__cstr("party.numpy.integer"), number)
    signed = _abstract(__cstr("party.numpy.signedinteger"), integer)
    unsigned = _abstract(__cstr("party.numpy.unsignedinteger"), integer)
    inexact = _abstract(__cstr("party.numpy.inexact"), number)
    floating = _abstract(__cstr("party.numpy.floating"), inexact)
    complexes = _abstract(__cstr("party.numpy.complexfloating"), inexact)
    if complexes == 0:
        return 0
    for i, what in [(0, generic), (1, number), (2, integer), (3, signed), (4, unsigned), (5, inexact), (6, floating), (7, complexes)]:
        __store64(st + S_ABSTRACT + i * 8, what)

    # the scalars: one type for each kind of number
    for i, name, base in [(B1, __cstr("party.numpy.bool"), generic), (I1, __cstr("party.numpy.int8"), signed),
                          (U1, __cstr("party.numpy.uint8"), unsigned), (I2, __cstr("party.numpy.int16"), signed),
                          (U2, __cstr("party.numpy.uint16"), unsigned), (I4, __cstr("party.numpy.int32"), signed),
                          (U4, __cstr("party.numpy.uint32"), unsigned), (I8, __cstr("party.numpy.int64"), signed),
                          (U8, __cstr("party.numpy.uint64"), unsigned), (F2, __cstr("party.numpy.float16"), floating),
                          (F4, __cstr("party.numpy.float32"), floating), (F8, __cstr("party.numpy.float64"), floating),
                          (C8, __cstr("party.numpy.complex64"), complexes), (C16, __cstr("party.numpy.complex128"), complexes)]:
        slots = __c("calloc", 40, 16)
        at = _numbers(slots)
        at = _slot(at, 73, getters)
        at = _slot(at, 64, methods)
        at = _slot(at, 65, __fn("scalar_new"))      # Py_tp_new
        at = _slot(at, 59, __fn("scalar_hash"))     # Py_tp_hash
        if i == F8:
            bases = _tuple2(base, __extern("PyFloat_Type"))
        elif i == C16:
            bases = _tuple2(base, __extern("PyComplex_Type"))
        else:
            bases = _tuple1(base)
        s = _type(name, SCALAR, 1024 if i != B1 else 0, slots, bases)
        if s == 0:
            return 0
        __store64(st + S_SCALARS + i * 8, s)

    # the functions
    members = __c("calloc", 2, 40)
    __store64(members, __cstr("__vectorcalloffset__"))
    __store32(members + 8, 19)                      # a Py_ssize_t
    __store64(members + 16, U_CALL)
    __store32(members + 24, 1)                      # read only
    fgetters = __c("calloc", 6, 40)
    at = _getter(fgetters, __cstr("__name__"), __fn("uf_name"), 0)
    at = _getter(at, __cstr("nin"), __fn("uf_nin"), 0)
    at = _getter(at, __cstr("_code"), __fn("uf_code"), 0)
    at = _getter(at, __cstr("_python"), __fn("uf_python"), 0)
    slots = __c("calloc", 8, 16)
    at = _slot(slots, 52, __fn("uf_dealloc"))
    at = _slot(at, 72, members)                     # Py_tp_members
    at = _slot(at, 73, fgetters)
    at = _slot(at, 50, __extern("PyVectorcall_Call"))   # Py_tp_call
    f = _type(__cstr("party.numpy.ufunc"), UFUNC, 128 + 2048, slots, 0)     # called the fast way
    if f == 0:
        return 0
    __store64(st + S_UFUNC, f)
    ST = st
    __c("Py_IncRef", t)
    return t


def scalar_type(i: int) -> int:
    """For Python: the scalar type of kind i."""
    t = __load64(ST + S_SCALARS + i * 8)
    __c("Py_IncRef", t)
    return t


def abstract_type(i: int) -> int:
    """For Python: generic (0), number, integer, signedinteger, unsignedinteger, inexact, floating, complexfloating (7)."""
    t = __load64(ST + S_ABSTRACT + i * 8)
    __c("Py_IncRef", t)
    return t


def ufunc_type() -> int:
    t = __load64(ST + S_UFUNC)
    __c("Py_IncRef", t)
    return t
