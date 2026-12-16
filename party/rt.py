"""The Party runtime library.

This file is Python, but CPython never runs it: Party compiles it into every
program, keeping only the functions that program needs. In here every value
is a raw 64-bit integer and memory is reached through intrinsics:

    __load64(a)  __load32(a)  __load8(a)        read memory
    __store64(a, v)  __store32  __store8        write memory
    __syscall(number, args...)                  a negative result is -errno
    __addr("text")                              address of a string object
    __exc("ValueError")                         address of a class record
    __call1(f, a)  __call2(f, a, b)             call compiled code through a pointer
    __umul(a, b)                                multiply, wrapping around
    __unwind(sp, fp, pc)                        jump into an exception handler

Heap objects start with a reference count and a kind:

    str     [count][0][length][code points, 4 bytes each ...]
    list    [count][1 or 2][length][capacity][pointer to 8-byte items]
    record  [count][3][slots][mask][slots, 8 bytes each ...]
    dict    [count][4][length][flags][entries][used][capacity][index][index size]
    generator [count][9][state][body][resume point][mode][passed in][drop][result][parameters, kept values ...]

A list of kind 2 holds heap objects. A record is a tuple or a class instance;
bit i of its mask says that slot i is a heap object, and slot 0 of an
instance points at its class record. A dict keeps its entries (hash, key,
value) in insertion order and finds them through an index table; bits 0 and
1 of its flags say that keys and values are heap objects. A negative
reference count marks an immortal object, such as a string literal. The
value None is a null pointer.

A generator's body is compiled code that is called once for every value. It
keeps what it needs between two calls in the generator object, and records
there where to go on (see party/ir.py). Its state is 0 while it can still be
asked for a value and 1 once it is finished (or running); the mode says why
it is being woken: 0 for next(), 1 to make it return (close(), or nobody
refers to it any more), 2 to raise the exception in "passed in" where it
waits (throw()), 3 for send(), whose value is in "passed in". "result" is what
its `return` gave, for the `yield from` that ran it.

Type descriptors, which tell the generic functions how to print, compare and
hash a value, are tables made by the compiler: [0] int, [1] bool, [2] str,
[3] None, [4, item] list, [5, key, value] dict, [6, n, items...] tuple,
[7] class instance, [8] float.

A float is the 64 bits of an IEEE double in an ordinary integer. Turning one
into text and back, and the functions of the math module, are done by the
system's C library (__dtoa, strtod, sin ...), the same code CPython relies
on, so the results are the same to the last digit. Intrinsics for that:

    __c(name, args...)      call a C function, integer result
    __cd(name, args...)     ... float result
    __dc(name, f, args...)  ... first argument a float
    __dd(name, f[, g])      ... float arguments and result
    __feq(a, b)  __flt(a, b)    compare two floats
    __ranges("alpha")           address of a table of code point ranges: where str.isalpha (or
                                "digit": isdigit, "alnum": isalnum, "printable": isprintable)
                                is true beyond ASCII, taken
                                from the Python that runs the compiler

Class records are [name][parent][flags][__str__][__repr__][__eq__][methods...];
flag bit 0 marks an exception class.
"""
KIND = 8
LEN = 16
CHARS = 24          # str
CAP = 24            # list
ITEMS = 32
MASK = 24           # record
FIELDS = 32
MESSAGE = 40        # slot 1 of an exception
FLAGS = 24          # dict
ENTRIES = 32
USED = 40
DCAP = 48
INDEX = 56
ISIZE = 64
G_STATE = 16        # generator
G_BODY = 24
G_PC = 32
G_MODE = 40
G_SENT = 48
G_DROP = 56
G_RESULT = 64
G_FRAME = 72
C_PARENT = 8        # class record
C_FLAGS = 16
C_STR = 24
C_REPR = 32
C_EQ = 40

CHUNK = 1048576     # small objects are carved out of chunks this big
SMALL = 1024        # blocks up to this size are kept, when freed, in a list for each size
MEDIUM = 65536      # ... and up to this size in a list for each multiple of SMALL; larger blocks get their own pages
PAGE = 16384
OUT_SIZE = 65536
BIG = 4611686018427387904

heap_cur = 0        # next free byte in the current chunk
heap_end = 0
heap_bins = 0       # table of free lists, one per block size
live = 0            # number of blocks handed out and not yet freed
out_buf = 0
out_len = 0
out_fd = 1
out_tty = 0
cap = 0             # buffer that collects output for str(), or 0
exc_top = 0         # innermost active exception handler
exc_cur = 0         # exception on its way to a handler
host_err = 0        # shared libraries: the exception that ended the last call from the host
HOSTED = 0          # 1 in a library that a Python calls into (set by the compiler): see list_sort
in_buf = 0
in_pos = 0
in_len = 0
stack_limit = 0     # a stack pointer below this means: recursion too deep
argc = 0            # what the system passed to the program
argv = 0
envp = 0


# ---- memory -------------------------------------------------------------

def map_pages(size):
    p = __syscall(197, 0, size, 3, 4098, -1, 0)    # mmap, read+write, private+anonymous
    if p < 0:
        raise_new(__exc("MemoryError"), __addr("out of memory"), 0)
    return p


def alloc(size):
    """A block of at least `size` bytes, 16-byte aligned. Its total size is
    stored in the 16 bytes in front of it.

    Three kinds of block. Up to SMALL bytes: carved out of a chunk, and when
    freed kept in a list of blocks of that very size. Up to MEDIUM bytes: the
    same, in sizes that are multiples of SMALL, so that a list of a few hundred
    items made and dropped in a loop costs two pointer moves and not two calls
    into the kernel. Above that: pages of its own, given back when freed. A
    block above SMALL is all zeros when handed out, as fresh pages are."""
    global heap_cur, heap_end, heap_bins, live
    live += 1
    total = size + 31
    total -= total % 16
    if heap_bins == 0:
        heap_bins = map_pages(CHUNK)
        heap_cur = heap_bins + 1024
        heap_end = heap_bins + CHUNK
    if total > MEDIUM:
        total += PAGE - 1
        total -= total % PAGE
        block = map_pages(total)
        __store64(block, total)
        return block + 16
    if total > SMALL:
        total += SMALL - 1
        total -= total % SMALL
        slot = heap_bins + 504 + total // 128       # after the lists of the small sizes: one for every multiple of SMALL
        block = __load64(slot)
        if block != 0:
            __store64(slot, __load64(block + 16))
            at = block + 16
            end = block + total
            while at < end:
                __store64(at, 0)
                at += 8
            return block + 16
    else:
        slot = heap_bins + total // 2
        block = __load64(slot)
        if block != 0:
            __store64(slot, __load64(block + 16))
            return block + 16
    if heap_cur + total > heap_end:
        heap_cur = map_pages(CHUNK)
        heap_end = heap_cur + CHUNK
    block = heap_cur
    heap_cur += total
    __store64(block, total)
    return block + 16


def free(p):
    global live
    live -= 1
    block = p - 16
    total = __load64(block)
    if total > MEDIUM:
        __syscall(73, block, total)                # munmap
    elif total > SMALL:
        slot = heap_bins + 504 + total // 128
        __store64(p, __load64(slot))
        __store64(slot, block)
    else:
        slot = heap_bins + total // 2
        __store64(p, __load64(slot))
        __store64(slot, block)


def incref(p):
    if p != 0:
        count = __load64(p)
        if count >= 0:
            __store64(p, count + 1)


def decref(p):
    """Drop one reference; free the object when it was the last. The last
    object a record refers to is freed in the loop instead of by a nested
    call, so a long linked list does not overflow the stack."""
    while p != 0:
        count = __load64(p)
        if count < 0:
            return
        if count > 1:
            __store64(p, count - 1)
            return
        follow = 0
        kind = __load64(p + KIND)
        if kind == 3:
            mask = __load64(p + MASK)
            slot = p + FIELDS
            while mask != 0:
                if mask % 2 == 1:
                    decref(follow)
                    follow = __load64(slot)
                mask //= 2
                slot += 8
        elif kind != 0:
            release_contents(p, kind)
        free(p)
        p = follow


def release_contents(p, kind):
    if kind == 1 or kind == 2:
        items = __load64(p + ITEMS)
        if kind == 2:
            end = items + __load64(p + LEN) * 8
            item = items
            while item < end:
                decref(__load64(item))
                item += 8
        if items != 0:
            free(items)
    elif kind == 4:
        flags = __load64(p + FLAGS)
        entry = __load64(p + ENTRIES)
        end = entry + __load64(p + USED) * 24
        while entry < end:
            if __load64(entry) != -1:
                if flags % 2 == 1:
                    decref(__load64(entry + 8))
                if flags >= 2:
                    decref(__load64(entry + 16))
            entry += 24
        free(__load64(p + ENTRIES))
        free(__load64(p + INDEX))
    elif kind == 9:
        __call1(__load64(p + G_DROP), p)    # gen_finish or gen_drop: only programs with generators contain them


def copy64(dst, src, n):
    end = src + n * 8
    while src < end:
        __store64(dst, __load64(src))
        src += 8
        dst += 8


def copy32(dst, src, n):
    end = src + n * 4
    while src < end:
        __store32(dst, __load32(src))
        src += 4
        dst += 4


def clamp(i, n):
    """A slice bound, the way Python normalises it."""
    if i < 0:
        i += n
        if i < 0:
            i = 0
    if i > n:
        i = n
    return i


def record_new(n, mask):
    p = alloc(FIELDS + n * 8)
    __store64(p, 1)
    __store64(p + KIND, 3)
    __store64(p + LEN, n)
    __store64(p + MASK, mask)
    slot = p + FIELDS
    end = slot + n * 8
    while slot < end:
        __store64(slot, 0)
        slot += 8
    return p


# ---- errors -------------------------------------------------------------

def fatal(msg):
    global out_fd, cap
    cap = 0
    flush()
    out_fd = 2
    print_str(msg)
    flush()
    __syscall(1, 1)                                # exit(1)


def leak_report():
    global out_fd
    if live != 0:
        flush()
        out_fd = 2
        print_str(__addr("Party leak check: blocks still allocated at exit: "))
        print_int(live)
        out_char(10)
        flush()
        __syscall(1, 3)


def try_push():
    """A new handler record: [stack pointer][frame pointer][handler][outer record]."""
    global exc_top
    rec = alloc(32)
    __store64(rec + 24, exc_top)
    exc_top = rec
    return rec


def try_pop():
    global exc_top
    rec = exc_top
    exc_top = __load64(rec + 24)
    free(rec)


def exc_take():
    global exc_cur
    exc = exc_cur
    exc_cur = 0
    return exc


def throw(exc, where):
    """Raise the exception object exc, which the caller hands over. Control
    moves straight to the innermost handler; without one the program ends."""
    global exc_top, exc_cur, out_fd, cap
    cap = 0
    if exc_top == 0:
        flush()
        out_fd = 2
        print_str(__load64(__load64(exc + FIELDS)))
        msg = __load64(exc + MESSAGE)
        if msg != 0:
            if __load64(msg + LEN) > 0:
                out_char(58)
                out_char(32)
                print_str(msg)
        if where != 0:
            print_str(where)
        out_char(10)
        flush()
        __syscall(1, 1)
    exc_cur = exc
    rec = exc_top
    exc_top = __load64(rec + 24)
    sp = __load64(rec)
    fp = __load64(rec + 8)
    pc = __load64(rec + 16)
    free(rec)
    __unwind(sp, fp, pc)


def raise_new(cls, msg, where):
    """Raise a new exception of class cls. Takes over the reference to msg."""
    exc = record_new(2, 2)
    __store64(exc + FIELDS, cls)
    __store64(exc + MESSAGE, msg)
    throw(exc, where)


# ---- generators -----------------------------------------------------------

def gen_new(body, drop):
    """The object behind a call of a generator function. The word in front
    of the body's code says how much room its values need."""
    p = alloc(G_FRAME + __load64(body - 8) * 8)
    __store64(p, 1)
    __store64(p + KIND, 9)
    __store64(p + G_STATE, 0)
    __store64(p + G_BODY, body)
    __store64(p + G_PC, 0)
    __store64(p + G_MODE, 0)
    __store64(p + G_SENT, 0)
    __store64(p + G_DROP, drop)
    __store64(p + G_RESULT, 0)
    return p


def gen_finish(g):
    """close(), and what happens when the last reference to a generator goes:
    if it has not started or waits at a `yield`, it is woken up to return
    from there, which runs its `finally` blocks and releases what it holds."""
    if __load64(g + G_STATE) == 0:
        __store64(g + G_MODE, 1)
        __call1(__load64(g + G_BODY), g)


def gen_drop(g):
    """What the last reference going means for a generator whose `return`
    value is a heap object: it may still hold one that nobody took."""
    gen_finish(g)
    decref(__load64(g + G_RESULT))


def gen_woken(g):
    """A generator runs this at a `yield` it was not woken from by next().
    For throw() the exception is raised here, inside the generator. The
    result is 1 if the generator has to return, 0 if a value was sent."""
    mode = __load64(g + G_MODE)
    if mode == 1:
        return 1
    __store64(g + G_MODE, 0)
    if mode == 2:
        exc = __load64(g + G_SENT)
        __store64(g + G_SENT, 0)
        throw(exc, 0)
    return 0


def try_detach(n):
    """A generator stops at a `yield` inside n `try` blocks: their handler
    records are its own business, not that of the code it returns to."""
    global exc_top
    while n > 0:
        exc_top = __load64(exc_top + 24)
        n -= 1


def try_attach(rec):
    """... and when it goes on, they are the innermost handlers again."""
    global exc_top
    __store64(rec + 24, exc_top)
    exc_top = rec


def stack_mark(limit):
    global stack_limit
    stack_limit = limit


def stack_overflow():
    raise_new(__exc("RecursionError"), __addr("maximum recursion depth exceeded"), 0)


def overflow():
    raise_new(__exc("OverflowError"), __addr("integer does not fit in 64 bits"), 0)


def none_attr():
    raise_new(__exc("AttributeError"), __addr("'NoneType' object has no such attribute"), 0)


def none_type():
    raise_new(__exc("TypeError"), __addr("'NoneType' object does not support this operation"), 0)


def is_instance(obj, cls):
    if obj == 0:
        return 0
    c = __load64(obj + FIELDS)
    while c != 0:
        if c == cls:
            return 1
        c = __load64(c + C_PARENT)
    return 0


# ---- output -------------------------------------------------------------

def flush():
    global out_len
    done = 0
    while done < out_len:
        n = __syscall(4, out_fd, out_buf + done, out_len - done)    # write
        if n <= 0:
            break
        done += n
    out_len = 0


def out_byte(b):
    global out_buf, out_len, out_tty
    if out_buf == 0:
        out_buf = map_pages(OUT_SIZE)
        # ioctl(1, TIOCGETA) only succeeds on a terminal: flush every line there
        if __syscall(54, 1, 1078490131, out_buf) == 0:
            out_tty = 1
    __store8(out_buf + out_len, b)
    out_len += 1
    if out_len > OUT_SIZE - 8:
        flush()
    elif b == 10 and out_tty:
        flush()


def out_char(c):
    """Write one code point: as UTF-8, or into the buffer that str() reads."""
    if cap != 0:
        capture_put(c)
    elif c < 128:
        out_byte(c)
    elif c < 2048:
        out_byte(192 + c // 64)
        out_byte(128 + c % 64)
    elif c < 65536:
        out_byte(224 + c // 4096)
        out_byte(128 + c // 64 % 64)
        out_byte(128 + c % 64)
    else:
        out_byte(240 + c // 262144)
        out_byte(128 + c // 4096 % 64)
        out_byte(128 + c // 64 % 64)
        out_byte(128 + c % 64)


def capture_begin():
    """Collect what is printed from here on: [outer buffer][length][capacity][code points]."""
    global cap
    buf = alloc(24 + 64 * 4)
    __store64(buf, cap)
    __store64(buf + 8, 0)
    __store64(buf + 16, 64)
    cap = buf


def capture_put(c):
    global cap
    n = __load64(cap + 8)
    if n == __load64(cap + 16):
        bigger = alloc(24 + n * 8)
        __store64(bigger, __load64(cap))
        __store64(bigger + 8, n)
        __store64(bigger + 16, n * 2)
        copy32(bigger + 24, cap + 24, n)
        free(cap)
        cap = bigger
    __store32(cap + 24 + n * 4, c)
    __store64(cap + 8, n + 1)


def capture_end():
    """The collected output as a new string."""
    global cap
    n = __load64(cap + 8)
    s = str_new(n)
    copy32(s + CHARS, cap + 24, n)
    buf = cap
    cap = __load64(buf)
    free(buf)
    return s


def print_str(s):
    if s == 0:
        s = __addr("None")
    p = s + CHARS
    end = p + __load64(s + LEN) * 4
    while p < end:
        out_char(__load32(p))
        p += 4


def print_digits(n):
    """Digits of -n, for n <= 0. Working below zero keeps the smallest
    integer, which has no positive counterpart, from being a special case."""
    q = (n + 9) // 10
    if q != 0:
        print_digits(q)
    out_char(48 + q * 10 - n)


def print_int(v):
    if v < 0:
        out_char(45)
        print_digits(v)
    else:
        print_digits(-v)


def print_repr(s):
    quote = 39
    if str_has(s, 39) and not str_has(s, 34):
        quote = 34
    out_char(quote)
    p = s + CHARS
    end = p + __load64(s + LEN) * 4
    while p < end:
        c = __load32(p)
        if c == 92 or c == quote:
            out_char(92)
            out_char(c)
        elif c == 10:
            out_char(92)
            out_char(110)
        elif c == 13:
            out_char(92)
            out_char(114)
        elif c == 9:
            out_char(92)
            out_char(116)
        elif c < 32 or c == 127:
            print_escape(c)
        elif c >= 128 and in_ranges(__ranges("printable"), c) == 0:
            print_escape(c)
        else:
            out_char(c)
        p += 4
    out_char(quote)


def print_escape(c):
    """A character repr() does not show as itself: \\xhh, \\uhhhh or \\Uhhhhhhhh."""
    out_char(92)
    digits = 8
    if c < 256:
        out_char(120)
        digits = 2
    elif c < 65536:
        out_char(117)
        digits = 4
    else:
        out_char(85)
    while digits > 0:
        digits -= 1
        nibble = (c >> (digits * 4)) % 16
        if nibble < 10:
            out_char(48 + nibble)
        else:
            out_char(87 + nibble)


def print_sep(first):
    if first == 0:
        out_char(44)
        out_char(32)


def print_val(v, d, quoted):
    """Print any value, given its type descriptor."""
    tag = __load64(d)
    if tag == 0:
        print_int(v)
    elif tag == 1:
        if v:
            print_str(__addr("True"))
        else:
            print_str(__addr("False"))
    elif tag == 8:
        print_float(v)
    elif tag == 3 or v == 0:
        print_str(__addr("None"))
    elif tag == 2:
        if quoted:
            print_repr(v)
        else:
            print_str(v)
    elif tag == 4:
        out_char(91)
        item = __load64(v + ITEMS)
        end = item + __load64(v + LEN) * 8
        first = 1
        while item < end:
            print_sep(first)
            first = 0
            print_val(__load64(item), __load64(d + 8), 1)
            item += 8
        out_char(93)
    elif tag == 5:
        out_char(123)
        entry = __load64(v + ENTRIES)
        end = entry + __load64(v + USED) * 24
        first = 1
        while entry < end:
            if __load64(entry) != -1:
                print_sep(first)
                first = 0
                print_val(__load64(entry + 8), __load64(d + 8), 1)
                out_char(58)
                out_char(32)
                print_val(__load64(entry + 16), __load64(d + 16), 1)
            entry += 24
        out_char(125)
    elif tag == 9:
        if __load64(v + LEN) == 0:
            print_str(__addr("set()"))
        else:
            out_char(123)
            entry = __load64(v + ENTRIES)
            end = entry + __load64(v + USED) * 24
            first = 1
            while entry < end:
                if __load64(entry) != -1:
                    print_sep(first)
                    first = 0
                    print_val(__load64(entry + 8), __load64(d + 8), 1)
                entry += 24
            out_char(125)
    elif tag == 6:
        out_char(40)
        n = __load64(d + 8)
        i = 0
        while i < n:
            print_sep(1 if i == 0 else 0)
            print_val(__load64(v + FIELDS + i * 8), __load64(d + 16 + i * 8), 1)
            i += 1
        if n == 1:
            out_char(44)
        out_char(41)
    else:
        print_object(v, quoted)


def print_object(v, quoted):
    cls = __load64(v + FIELDS)
    f = __load64(cls + C_REPR)
    if quoted == 0:
        if __load64(cls + C_STR) != 0:
            f = __load64(cls + C_STR)
    if f != 0:
        incref(v)
        s = __call1(f, v)
        print_str(s)
        decref(s)
    elif __load64(cls + C_FLAGS) % 2 == 1:
        msg = __load64(v + MESSAGE)
        if quoted:
            print_str(__load64(cls))
            out_char(40)
            if msg != 0:
                if is_instance(v, __exc("KeyError")):   # its message is the repr of the key already
                    print_str(msg)
                else:
                    print_repr(msg)
            out_char(41)
        elif msg != 0:
            print_str(msg)
    else:
        out_char(60)
        print_str(__load64(cls))
        print_str(__addr(" object>"))


def to_str(v, d, quoted):
    """str() or repr() of any value, as a new string."""
    capture_begin()
    print_val(v, d, quoted)
    return capture_end()


def read_byte():
    """Next byte of standard input, or -1 at the end."""
    global in_buf, in_pos, in_len
    if in_buf == 0:
        in_buf = map_pages(PAGE)
    if in_pos == in_len:
        in_len = __syscall(3, 0, in_buf, PAGE)     # read
        in_pos = 0
        if in_len <= 0:
            in_len = 0
            return -1
    in_pos += 1
    return __load8(in_buf + in_pos - 1)


def input_line(prompt):
    print_str(prompt)
    flush()
    capture_begin()
    count = 0
    while True:
        b = read_byte()
        if b == -1 or b == 10:
            break
        extra = 0                                  # decode UTF-8
        if b >= 240:
            b -= 240
            extra = 3
        elif b >= 224:
            b -= 224
            extra = 2
        elif b >= 192:
            b -= 192
            extra = 1
        while extra > 0:
            b = b * 64 + read_byte() % 64
            extra -= 1
        capture_put(b)
        count += 1
    s = capture_end()
    if b == -1 and count == 0:
        decref(s)
        raise_new(__exc("EOFError"), __addr("EOF when reading a line"), 0)
    return s


# ---- generic comparison and hashing -------------------------------------

def val_eq(a, b, d):
    tag = __load64(d)
    if tag == 8:
        return __feq(a, b)
    if a == b:
        return 1
    if tag < 2 or tag == 3:
        return 0
    if a == 0 or b == 0:
        return 0
    if tag == 2:
        if str_cmp(a, b) == 0:
            return 1
        return 0
    if tag == 4:
        n = __load64(a + LEN)
        if n != __load64(b + LEN):
            return 0
        pa = __load64(a + ITEMS)
        pb = __load64(b + ITEMS)
        end = pa + n * 8
        while pa < end:
            if val_eq(__load64(pa), __load64(pb), __load64(d + 8)) == 0:
                return 0
            pa += 8
            pb += 8
        return 1
    if tag == 5:
        if __load64(a + LEN) != __load64(b + LEN):
            return 0
        entry = __load64(a + ENTRIES)
        end = entry + __load64(a + USED) * 24
        while entry < end:
            if __load64(entry) != -1:
                other = dict_find(b, __load64(entry + 8), __load64(entry), __load64(d + 8))
                if other == 0:
                    return 0
                if val_eq(__load64(entry + 16), __load64(other + 16), __load64(d + 16)) == 0:
                    return 0
            entry += 24
        return 1
    if tag == 9:
        if __load64(a + LEN) != __load64(b + LEN):
            return 0
        return set_rel(a, b, __load64(d + 8), 0)
    if tag == 6:
        n = __load64(d + 8)
        i = 0
        while i < n:
            if val_eq(__load64(a + FIELDS + i * 8), __load64(b + FIELDS + i * 8), __load64(d + 16 + i * 8)) == 0:
                return 0
            i += 1
        return 1
    f = __load64(__load64(a + FIELDS) + C_EQ)
    if f != 0:
        incref(a)
        incref(b)
        return __call2(f, a, b)
    return 0


def val_cmp(a, b, d):
    """Negative, zero or positive: the order sorting uses."""
    tag = __load64(d)
    if tag == 8:
        if __flt(a, b):
            return -1
        if __flt(b, a):
            return 1
        return 0
    if tag < 2:
        if a < b:
            return -1
        if a > b:
            return 1
        return 0
    if tag == 2:
        return str_cmp(a, b)
    if tag == 4:
        na = __load64(a + LEN)
        nb = __load64(b + LEN)
        pa = __load64(a + ITEMS)
        pb = __load64(b + ITEMS)
        i = 0
        while i < na and i < nb:
            c = val_cmp(__load64(pa + i * 8), __load64(pb + i * 8), __load64(d + 8))
            if c != 0:
                return c
            i += 1
        return na - nb
    if tag == 6:
        n = __load64(d + 8)
        i = 0
        while i < n:
            c = val_cmp(__load64(a + FIELDS + i * 8), __load64(b + FIELDS + i * 8), __load64(d + 16 + i * 8))
            if c != 0:
                return c
            i += 1
    return 0


def val_hash(v, d):
    """A non-negative hash."""
    tag = __load64(d)
    h = v
    if tag == 2:
        h = 1469598103934665603
        p = v + CHARS
        end = p + __load64(v + LEN) * 4
        while p < end:
            h = __umul(h ^ __load32(p), 1099511628211)
            p += 4
    elif tag == 6:
        h = 3430008
        n = __load64(d + 8)
        i = 0
        while i < n:
            h = __umul(h ^ val_hash(__load64(v + FIELDS + i * 8), __load64(d + 16 + i * 8)), 1099511628211)
            i += 1
    h = __umul(h, -7046029254386353131)
    h = h ^ (h >> 29)
    return h & 9223372036854775807


# ---- integers -----------------------------------------------------------

def pow(base, exp):
    if exp < 0:
        raise_new(__exc("ValueError"), __addr("negative exponent (Party has no floats)"), 0)
    result = 1
    while exp > 0:
        if exp % 2 == 1:
            result *= base
        exp //= 2
        if exp > 0:
            base *= base
    return result


# ---- strings ------------------------------------------------------------

def str_new(n):
    """A string of n code points, contents not yet filled in."""
    p = alloc(CHARS + n * 4)
    __store64(p, 1)
    __store64(p + KIND, 0)
    __store64(p + LEN, n)
    return p


def str_char(c):
    if c < 0 or c > 1114111:
        raise_new(__exc("ValueError"), __addr("chr() arg not in range(0x110000)"), 0)
    p = str_new(1)
    __store32(p + CHARS, c)
    return p


def str_ord(s):
    if __load64(s + LEN) != 1:
        raise_new(__exc("TypeError"), __addr("ord() expected a character"), 0)
    return __load32(s + CHARS)


def str_concat(a, b):
    na = __load64(a + LEN)
    nb = __load64(b + LEN)
    p = str_new(na + nb)
    copy32(p + CHARS, a + CHARS, na)
    copy32(p + CHARS + na * 4, b + CHARS, nb)
    return p


def str_repeat(s, k):
    n = __load64(s + LEN)
    if k < 0:
        k = 0
    p = str_new(n * k)
    dst = p + CHARS
    while k > 0:
        copy32(dst, s + CHARS, n)
        dst += n * 4
        k -= 1
    return p


def str_index(s, i):
    n = __load64(s + LEN)
    if i < 0:
        i += n
    if i < 0 or i >= n:
        raise_new(__exc("IndexError"), __addr("string index out of range"), 0)
    return str_char(__load32(s + CHARS + i * 4))


def str_slice(s, lo, hi):
    n = __load64(s + LEN)
    lo = clamp(lo, n)
    hi = clamp(hi, n)
    if hi < lo:
        hi = lo
    p = str_new(hi - lo)
    copy32(p + CHARS, s + CHARS + lo * 4, hi - lo)
    return p


def str_cmp(a, b):
    """Negative, zero or positive, like a - b would be."""
    na = __load64(a + LEN)
    nb = __load64(b + LEN)
    n = na if na < nb else nb
    pa = a + CHARS
    pb = b + CHARS
    end = pa + n * 4
    while pa < end:
        d = __load32(pa) - __load32(pb)
        if d != 0:
            return d
        pa += 4
        pb += 4
    return na - nb


def str_eq(a, b):
    """Equality that also works when one side is None."""
    if a == b:
        return 1
    if a == 0 or b == 0:
        return 0
    n = __load64(a + LEN)
    if n != __load64(b + LEN):
        return 0
    pa = a + CHARS
    pb = b + CHARS
    end = pa + n * 4
    while pa < end:
        if __load32(pa) != __load32(pb):
            return 0
        pa += 4
        pb += 4
    return 1


def str_has(s, c):
    p = s + CHARS
    end = p + __load64(s + LEN) * 4
    while p < end:
        if __load32(p) == c:
            return 1
        p += 4
    return 0


def str_match(s, at, part):
    """Does part occur in s at index at?"""
    m = __load64(part + LEN)
    if at < 0 or at + m > __load64(s + LEN):
        return 0
    p = s + CHARS + at * 4
    q = part + CHARS
    end = q + m * 4
    while q < end:
        if __load32(p) != __load32(q):
            return 0
        p += 4
        q += 4
    return 1


def str_find(hay, needle, start):
    """Index of the first occurrence of needle at or after start, or -1."""
    last = __load64(hay + LEN) - __load64(needle + LEN)
    i = start
    while i <= last:
        if str_match(hay, i, needle):
            return i
        i += 1
    return -1


def str_startswith(s, part):
    return str_match(s, 0, part)


def str_endswith(s, part):
    return str_match(s, __load64(s + LEN) - __load64(part + LEN), part)


def str_count(s, part):
    m = __load64(part + LEN)
    if m == 0:
        return __load64(s + LEN) + 1
    count = 0
    i = str_find(s, part, 0)
    while i >= 0:
        count += 1
        i = str_find(s, part, i + m)
    return count


def str_replace(s, old, new):
    m = __load64(old + LEN)
    if m == 0:
        incref(s)
        return s
    capture_begin()
    n = __load64(s + LEN)
    i = 0
    while i < n:
        if str_match(s, i, old):
            print_str(new)
            i += m
        else:
            capture_put(__load32(s + CHARS + i * 4))
            i += 1
    return capture_end()


def is_space(c):
    """Whitespace as str.split() and str.strip() see it, Unicode included."""
    if c == 32 or (c >= 9 and c <= 13) or (c >= 28 and c <= 31):
        return 1
    if c < 128:
        return 0
    if c == 133 or c == 160 or c == 5760 or (c >= 8192 and c <= 8202):
        return 1
    if c == 8232 or c == 8233 or c == 8239 or c == 8287 or c == 12288:
        return 1
    return 0


def stripped(chars, c):
    """Does strip() take this character away? chars 0: white space; else the characters of that string."""
    if chars == 0:
        return is_space(c)
    p = chars + CHARS
    end = p + __load64(chars + LEN) * 4
    while p < end:
        if __load32(p) == c:
            return 1
        p += 4
    return 0


def str_strip(s, chars, left, right):
    lo = 0
    hi = __load64(s + LEN)
    if left:
        while lo < hi and stripped(chars, __load32(s + CHARS + lo * 4)):
            lo += 1
    if right:
        while hi > lo and stripped(chars, __load32(s + CHARS + hi * 4 - 4)):
            hi -= 1
    return str_slice(s, lo, hi)


def str_case(s, upper):
    """Upper or lower case. Covers ASCII, Latin-1, Greek and Cyrillic."""
    n = __load64(s + LEN)
    p = str_new(n)
    i = 0
    while i < n:
        c = __load32(s + CHARS + i * 4)
        if upper:
            if (c >= 97 and c <= 122) or (c >= 224 and c <= 254 and c != 247) or (c >= 945 and c <= 969 and c != 962) or (c >= 1072 and c <= 1103):
                c -= 32
            elif c >= 1104 and c <= 1119:
                c -= 80
        else:
            if (c >= 65 and c <= 90) or (c >= 192 and c <= 222 and c != 215) or (c >= 913 and c <= 937) or (c >= 1040 and c <= 1071):
                c += 32
            elif c >= 1024 and c <= 1039:
                c += 80
        __store32(p + CHARS + i * 4, c)
        i += 1
    return p


def in_ranges(table, c):
    """Is code point c in a table from __ranges: pairs of first and last code point, sorted?"""
    lo = 0
    hi = __load64(table + LEN) // 2
    while lo < hi:
        mid = (lo + hi) // 2
        if c < __load32(table + CHARS + mid * 8):
            hi = mid
        elif c > __load32(table + CHARS + mid * 8 + 4):
            lo = mid + 1
        else:
            return 1
    return 0


def str_all(s, table, digits, letters):
    """Is s non-empty and every character of the wanted kind? ASCII is decided
    here; for the rest of Unicode the table says what CPython says."""
    n = __load64(s + LEN)
    if n == 0:
        return 0
    i = 0
    while i < n:
        c = __load32(s + CHARS + i * 4)
        ok = 0
        if c >= 128:
            ok = in_ranges(table, c)
        elif c >= 48 and c <= 57:
            ok = digits
        elif (c >= 65 and c <= 90) or (c >= 97 and c <= 122):
            ok = letters
        if ok == 0:
            return 0
        i += 1
    return 1


def str_isdigit(s):
    return str_all(s, __ranges("digit"), 1, 0)


def str_isalpha(s):
    return str_all(s, __ranges("alpha"), 0, 1)


def str_isalnum(s):
    return str_all(s, __ranges("alnum"), 1, 1)


def str_isspace(s):
    n = __load64(s + LEN)
    if n == 0:
        return 0
    i = 0
    while i < n:
        if is_space(__load32(s + CHARS + i * 4)) == 0:
            return 0
        i += 1
    return 1


def str_split(s, sep):
    """sep == 0 splits on runs of whitespace, like split() without arguments."""
    out = list_new(0, 2)
    n = __load64(s + LEN)
    if sep == 0:
        i = 0
        while i < n:
            while i < n and is_space(__load32(s + CHARS + i * 4)):
                i += 1
            start = i
            while i < n and is_space(__load32(s + CHARS + i * 4)) == 0:
                i += 1
            if i > start:
                list_append(out, str_slice(s, start, i), 2)
        return out
    m = __load64(sep + LEN)
    if m == 0:
        raise_new(__exc("ValueError"), __addr("empty separator"), 0)
    start = 0
    i = str_find(s, sep, 0)
    while i >= 0:
        list_append(out, str_slice(s, start, i), 2)
        start = i + m
        i = str_find(s, sep, start)
    list_append(out, str_slice(s, start, n), 2)
    return out


def str_join(sep, xs):
    n = __load64(xs + LEN)
    items = __load64(xs + ITEMS)
    total = 0
    i = 0
    while i < n:
        total += __load64(__load64(items + i * 8) + LEN)
        i += 1
    m = __load64(sep + LEN)
    if n > 1:
        total += m * (n - 1)
    p = str_new(total)
    dst = p + CHARS
    i = 0
    while i < n:
        if i > 0:
            copy32(dst, sep + CHARS, m)
            dst += m * 4
        part = __load64(items + i * 8)
        k = __load64(part + LEN)
        copy32(dst, part + CHARS, k)
        dst += k * 4
        i += 1
    return p


def str_pad(s, width, align, fill):
    """Format-spec padding. align: 60 '<', 62 '>', 94 '^'."""
    n = __load64(s + LEN)
    if n >= width:
        incref(s)
        return s
    left = 0
    if align == 62:
        left = width - n
    elif align == 94:
        left = (width - n) // 2
    p = str_new(width)
    i = 0
    while i < width:
        __store32(p + CHARS + i * 4, fill)
        i += 1
    start = left
    if fill == 48 and align == 62 and n > 0:
        first = __load32(s + CHARS)
        if first == 45 or first == 43:              # zero padding goes after the sign
            __store32(p + CHARS, first)
            copy32(p + CHARS + (left + 1) * 4, s + CHARS + 4, n - 1)
            return p
    copy32(p + CHARS + start * 4, s + CHARS, n)
    return p


def str_from_int(v):
    n = v if v < 0 else -v      # work below zero, see print_digits
    digits = 1
    t = (n + 9) // 10
    while t != 0:
        digits += 1
        t = (t + 9) // 10
    sign = 1 if v < 0 else 0
    p = str_new(digits + sign)
    pos = p + CHARS + (digits + sign) * 4
    while digits > 0:
        q = (n + 9) // 10
        pos -= 4
        __store32(pos, 48 + q * 10 - n)
        n = q
        digits -= 1
    if sign:
        __store32(p + CHARS, 45)
    return p


def int_from_str(s):
    p = s + CHARS
    end = p + __load64(s + LEN) * 4
    while p < end and is_space(__load32(p)):
        p += 4
    negative = 0
    if p < end:
        c = __load32(p)
        if c == 45:
            negative = 1
        if c == 45 or c == 43:
            p += 4
    value = 0
    digits = 0
    while p < end:
        c = __load32(p)
        if c < 48 or c > 57:
            break
        value = value * 10 - (c - 48)   # accumulate below zero, see print_digits
        digits += 1
        p += 4
    while p < end and is_space(__load32(p)):
        p += 4
    if digits == 0 or p != end:
        capture_begin()
        print_str(__addr("invalid literal for int() with base 10: "))
        print_repr(s)
        raise_new(__exc("ValueError"), capture_end(), 0)
    return value if negative else -value


# ---- lists --------------------------------------------------------------

def list_new(cap_, kind):
    p = alloc(40)
    __store64(p, 1)
    __store64(p + KIND, kind)
    __store64(p + LEN, 0)
    __store64(p + CAP, cap_)
    items = 0
    if cap_ > 0:
        items = alloc(cap_ * 8)
    __store64(p + ITEMS, items)
    return p


def list_reserve(xs, extra):
    """Make room for `extra` more items."""
    n = __load64(xs + LEN)
    old_cap = __load64(xs + CAP)
    if n + extra <= old_cap:
        return
    new_cap = 4 if old_cap == 0 else old_cap * 2
    while new_cap < n + extra:
        new_cap *= 2
    items = __load64(xs + ITEMS)
    bigger = alloc(new_cap * 8)
    copy64(bigger, items, n)
    if items != 0:
        free(items)
    __store64(xs + CAP, new_cap)
    __store64(xs + ITEMS, bigger)


def list_append(xs, v, kind):
    """Takes over the caller's reference to v. A list that was created
    empty only learns here what kind of items it holds."""
    __store64(xs + KIND, kind)
    n = __load64(xs + LEN)
    if n == __load64(xs + CAP):
        list_reserve(xs, 1)
    __store64(__load64(xs + ITEMS) + n * 8, v)
    __store64(xs + LEN, n + 1)


def list_at(xs, i):
    """Address of item i, which may be negative; IndexError outside the list."""
    n = __load64(xs + LEN)
    if i < 0:
        i += n
    if i < 0 or i >= n:
        raise_new(__exc("IndexError"), __addr("list index out of range"), 0)
    return __load64(xs + ITEMS) + i * 8


def list_pop(xs, i):
    """Hands the list's reference to the item over to the caller."""
    n = __load64(xs + LEN)
    if n == 0:
        raise_new(__exc("IndexError"), __addr("pop from empty list"), 0)
    p = list_at(xs, i)
    v = __load64(p)
    end = __load64(xs + ITEMS) + n * 8 - 8
    while p < end:
        __store64(p, __load64(p + 8))
        p += 8
    __store64(xs + LEN, n - 1)
    return v


def list_insert(xs, i, v, kind):
    n = __load64(xs + LEN)
    i = clamp(i, n)
    list_append(xs, v, kind)
    items = __load64(xs + ITEMS)
    p = items + n * 8
    stop = items + i * 8
    while p > stop:
        __store64(p, __load64(p - 8))
        p -= 8
    __store64(stop, v)


def list_extend(xs, src, count, kind):
    """Append count items read from src, taking a new reference to each."""
    if count == 0:
        return
    __store64(xs + KIND, kind)
    list_reserve(xs, count)
    n = __load64(xs + LEN)
    dst = __load64(xs + ITEMS) + n * 8
    end = src + count * 8
    while src < end:
        v = __load64(src)
        if kind == 2:
            incref(v)
        __store64(dst, v)
        src += 8
        dst += 8
    __store64(xs + LEN, n + count)


def list_extend_list(xs, other):
    list_extend(xs, __load64(other + ITEMS), __load64(other + LEN), __load64(other + KIND))


def list_concat(a, b):
    na = __load64(a + LEN)
    nb = __load64(b + LEN)
    p = list_new(na + nb, 1)
    list_extend(p, __load64(a + ITEMS), na, __load64(a + KIND))
    list_extend(p, __load64(b + ITEMS), nb, __load64(b + KIND))
    return p


def list_repeat(xs, k):
    n = __load64(xs + LEN)
    if k < 0:
        k = 0
    p = list_new(n * k, 1)
    if n == 1 and k > 0:
        # One item, k times: how a list of a size is made ([0.0] * n). The system's own
        # routines fill memory many times faster than putting the items in one by one.
        kind = __load64(xs + KIND)
        v = __load64(__load64(xs + ITEMS))
        items = __load64(p + ITEMS)
        if v == 0:
            __c("bzero", items, k * 8)
        else:
            __store64(items, v)
            if k > 1:
                __c("memset_pattern8", items + 8, items, (k - 1) * 8)
            if kind == 2:
                i = 0
                while i < k:
                    incref(v)
                    i += 1
        __store64(p + KIND, kind)
        __store64(p + LEN, k)
        return p
    while k > 0:
        list_extend(p, __load64(xs + ITEMS), n, __load64(xs + KIND))
        k -= 1
    return p


def list_slice(xs, lo, hi):
    n = __load64(xs + LEN)
    lo = clamp(lo, n)
    hi = clamp(hi, n)
    if hi < lo:
        hi = lo
    p = list_new(hi - lo, 1)
    list_extend(p, __load64(xs + ITEMS) + lo * 8, hi - lo, __load64(xs + KIND))
    return p


def list_clear(xs):
    items = __load64(xs + ITEMS)
    if __load64(xs + KIND) == 2:
        p = items
        end = items + __load64(xs + LEN) * 8
        while p < end:
            decref(__load64(p))
            p += 8
    __store64(xs + LEN, 0)


def list_find(xs, v, d):
    """Index of the first item equal to v, or -1."""
    items = __load64(xs + ITEMS)
    n = __load64(xs + LEN)
    i = 0
    while i < n:
        if val_eq(__load64(items + i * 8), v, d):
            return i
        i += 1
    return -1


def list_index(xs, v, d):
    i = list_find(xs, v, d)
    if i < 0:
        raise_new(__exc("ValueError"), __addr("list.index(x): x not in list"), 0)
    return i


def list_remove(xs, v, d):
    i = list_find(xs, v, d)
    if i < 0:
        raise_new(__exc("ValueError"), __addr("list.remove(x): x not in list"), 0)
    old = list_pop(xs, i)
    if __load64(xs + KIND) == 2:
        decref(old)


def list_count(xs, v, d):
    items = __load64(xs + ITEMS)
    n = __load64(xs + LEN)
    count = 0
    i = 0
    while i < n:
        if val_eq(__load64(items + i * 8), v, d):
            count += 1
        i += 1
    return count


def list_reverse(xs):
    lo = __load64(xs + ITEMS)
    hi = lo + __load64(xs + LEN) * 8 - 8
    while lo < hi:
        t = __load64(lo)
        __store64(lo, __load64(hi))
        __store64(hi, t)
        lo += 8
        hi -= 8


def list_sort(xs, d, reverse):
    """Merge sort: stable, like Python's."""
    n = __load64(xs + LEN)
    if n < 2:
        return
    plain = 0
    if __load64(d) < 2:     # ints and bools are compared right here
        plain = 1
    items = __load64(xs + ITEMS)
    if HOSTED and __load64(d) == 8:
        # Floats with a nan among them have no one order: what comes out depends on which pairs the
        # sort compares, and Python's sort compares other pairs than this one. A Python that called
        # this code can run its own function instead, so tell it to.
        i = 0
        while i < n:
            x = __load64(items + i * 8)
            if __feq(x, x) == 0:
                raise_new(__exc("ValueError"), __addr("floats with nan among them cannot be sorted the way Python sorts them"), 0)
            i += 1
    a = items
    b = alloc(n * 8)
    width = 8
    size = n * 8
    while width < size:
        lo = 0
        while lo < size:
            mid = lo + width
            if mid > size:
                mid = size
            hi = mid + width
            if hi > size:
                hi = size
            pi = a + lo
            pj = a + mid
            pk = b + lo
            end_i = pj
            end_j = a + hi
            while pi < end_i and pj < end_j:
                x = __load64(pi)
                y = __load64(pj)
                if plain:
                    c = 0
                    if y < x:
                        c = -1
                    elif y > x:
                        c = 1
                else:
                    c = val_cmp(y, x, d)
                if reverse:
                    c = -c
                if c < 0:           # the right run only wins when it is strictly smaller
                    __store64(pk, y)
                    pj += 8
                else:
                    __store64(pk, x)
                    pi += 8
                pk += 8
            while pi < end_i:
                __store64(pk, __load64(pi))
                pi += 8
                pk += 8
            while pj < end_j:
                __store64(pk, __load64(pj))
                pj += 8
                pk += 8
            lo = hi
        t = a
        a = b
        b = t
        width *= 2
    if a != items:
        copy64(items, a, n)
        free(a)
    else:
        free(b)


def list_best(xs, d, sign):
    """min (sign -1) or max (sign 1) of a list; the item is borrowed."""
    n = __load64(xs + LEN)
    if n == 0:
        raise_new(__exc("ValueError"), __addr("min() or max() of an empty list"), 0)
    items = __load64(xs + ITEMS)
    best = __load64(items)
    i = 1
    while i < n:
        v = __load64(items + i * 8)
        if val_cmp(v, best, d) * sign > 0:
            best = v
        i += 1
    return best


def list_sum(xs):
    p = __load64(xs + ITEMS)
    end = p + __load64(xs + LEN) * 8
    total = 0
    while p < end:
        total += __load64(p)
        p += 8
    return total


def list_range(start, stop, step):
    if step == 0:
        raise_new(__exc("ValueError"), __addr("range() arg 3 must not be zero"), 0)
    out = list_new(0, 1)
    i = start
    while (step > 0 and i < stop) or (step < 0 and i > stop):
        list_append(out, i, 1)
        i += step
    return out


def list_chars(s):
    out = list_new(0, 2)
    n = __load64(s + LEN)
    i = 0
    while i < n:
        list_append(out, str_char(__load32(s + CHARS + i * 4)), 2)
        i += 1
    return out


def list_zip(a, b):
    """A list of pairs."""
    n = __load64(a + LEN)
    if __load64(b + LEN) < n:
        n = __load64(b + LEN)
    mask = 0
    if __load64(a + KIND) == 2:
        mask += 1
    if __load64(b + KIND) == 2:
        mask += 2
    out = list_new(n, 2)
    i = 0
    while i < n:
        pair = record_new(2, mask)
        x = __load64(__load64(a + ITEMS) + i * 8)
        y = __load64(__load64(b + ITEMS) + i * 8)
        if mask % 2 == 1:
            incref(x)
        if mask >= 2:
            incref(y)
        __store64(pair + FIELDS, x)
        __store64(pair + FIELDS + 8, y)
        list_append(out, pair, 2)
        i += 1
    return out


def unpack_least(xs, least):
    """a, *b = xs needs at least `least` items."""
    n = __load64(xs + LEN)
    if n < least:
        capture_begin()
        print_str(__addr("not enough values to unpack (expected at least "))
        print_int(least)
        print_str(__addr(", got "))
        print_int(n)
        capture_put(41)
        raise_new(__exc("ValueError"), capture_end(), 0)
    return n


def unpack_check(xs, n):
    if __load64(xs + LEN) != n:
        raise_new(__exc("ValueError"), __addr("wrong number of values to unpack"), 0)


# ---- dicts --------------------------------------------------------------

def dict_new():
    d = alloc(72)
    __store64(d, 1)
    __store64(d + KIND, 4)
    __store64(d + LEN, 0)
    __store64(d + FLAGS, 0)
    __store64(d + ENTRIES, alloc(8 * 24))
    __store64(d + USED, 0)
    __store64(d + DCAP, 8)
    __store64(d + INDEX, index_new(16))
    __store64(d + ISIZE, 16)
    return d


def index_new(size):
    index = alloc(size * 8)
    p = index
    end = index + size * 8
    while p < end:
        __store64(p, -1)
        p += 8
    return index


def dict_find(d, key, h, kd):
    """Address of the entry for key, or 0."""
    index = __load64(d + INDEX)
    mask = __load64(d + ISIZE) - 1
    entries = __load64(d + ENTRIES)
    i = h & mask
    while True:
        e = __load64(index + i * 8)
        if e == -1:
            return 0
        if e >= 0:
            p = entries + e * 24
            if __load64(p) == h:
                if __load64(p + 8) == key:      # same int, or the very same object
                    return p
                if val_eq(__load64(p + 8), key, kd):
                    return p
        i = (i + 1) & mask


def dict_lookup(d, key, kd):
    return dict_find(d, key, val_hash(key, kd), kd)


def dict_resize(d):
    """Drop deleted entries and make the tables fit the live ones twice over."""
    new_cap = 8
    while new_cap < __load64(d + LEN) * 2 + 2:
        new_cap *= 2
    size = new_cap * 2
    entries = alloc(new_cap * 24)
    index = index_new(size)
    old = __load64(d + ENTRIES)
    end = old + __load64(d + USED) * 24
    n = 0
    p = old
    while p < end:
        h = __load64(p)
        if h != -1:
            q = entries + n * 24
            __store64(q, h)
            __store64(q + 8, __load64(p + 8))
            __store64(q + 16, __load64(p + 16))
            i = h & (size - 1)
            while __load64(index + i * 8) != -1:
                i = (i + 1) & (size - 1)
            __store64(index + i * 8, n)
            n += 1
        p += 24
    free(old)
    free(__load64(d + INDEX))
    __store64(d + ENTRIES, entries)
    __store64(d + USED, n)
    __store64(d + DCAP, new_cap)
    __store64(d + INDEX, index)
    __store64(d + ISIZE, size)


def dict_set(d, key, val, kd, flags):
    """Takes over the caller's references to key and val."""
    __store64(d + FLAGS, flags)
    h = val_hash(key, kd)
    p = dict_find(d, key, h, kd)
    if p != 0:
        old = __load64(p + 16)
        __store64(p + 16, val)
        if flags >= 2:
            decref(old)
        if flags % 2 == 1:
            decref(key)
        return
    if __load64(d + USED) == __load64(d + DCAP):
        dict_resize(d)
    used = __load64(d + USED)
    p = __load64(d + ENTRIES) + used * 24
    __store64(p, h)
    __store64(p + 8, key)
    __store64(p + 16, val)
    __store64(d + USED, used + 1)
    __store64(d + LEN, __load64(d + LEN) + 1)
    index = __load64(d + INDEX)
    mask = __load64(d + ISIZE) - 1
    i = h & mask
    while __load64(index + i * 8) != -1:
        i = (i + 1) & mask
    __store64(index + i * 8, used)


def key_error(key, kd):
    raise_new(__exc("KeyError"), to_str(key, kd, 1), 0)


def dict_get(d, key, kd):
    """The value for key, borrowed; KeyError if it is missing."""
    p = dict_find(d, key, val_hash(key, kd), kd)
    if p == 0:
        key_error(key, kd)
    return __load64(p + 16)


def dict_remove(d, key, kd):
    """Delete key and hand its value over to the caller."""
    h = val_hash(key, kd)
    p = dict_find(d, key, h, kd)
    if p == 0:
        key_error(key, kd)
    e = (p - __load64(d + ENTRIES)) // 24
    index = __load64(d + INDEX)
    mask = __load64(d + ISIZE) - 1
    i = h & mask
    while __load64(index + i * 8) != e:
        i = (i + 1) & mask
    __store64(index + i * 8, -2)
    __store64(p, -1)
    if __load64(d + FLAGS) % 2 == 1:
        decref(__load64(p + 8))
    __store64(d + LEN, __load64(d + LEN) - 1)
    return __load64(p + 16)


def dict_list(d, what):
    """Keys (what 0), values (1) or (key, value) pairs (2) as a new list."""
    flags = __load64(d + FLAGS)
    kind = 1
    if what == 2 or (what == 0 and flags % 2 == 1) or (what == 1 and flags >= 2):
        kind = 2
    out = list_new(__load64(d + LEN), kind)
    p = __load64(d + ENTRIES)
    end = p + __load64(d + USED) * 24
    while p < end:
        if __load64(p) != -1:
            key = __load64(p + 8)
            val = __load64(p + 16)
            if what != 1:
                if flags % 2 == 1:
                    incref(key)
            if what != 0:
                if flags >= 2:
                    incref(val)
            item = key
            if what == 1:
                item = val
            elif what == 2:
                item = record_new(2, flags)
                __store64(item + FIELDS, key)
                __store64(item + FIELDS + 8, val)
            list_append(out, item, kind)
        p += 24
    return out


def dict_clear(d):
    p = __load64(d + ENTRIES)
    end = p + __load64(d + USED) * 24
    flags = __load64(d + FLAGS)
    while p < end:
        if __load64(p) != -1:
            if flags % 2 == 1:
                decref(__load64(p + 8))
            if flags >= 2:
                decref(__load64(p + 16))
            __store64(p, -1)
        p += 24
    __store64(d + LEN, 0)
    dict_resize(d)


def cell_set(c, v, kind):
    """Put v in a cell (a list of at most one item, see `nonlocal` in vals.py). Takes over v."""
    if __load64(c + LEN) == 0:
        list_append(c, v, kind)
    else:
        items = __load64(c + ITEMS)
        old = __load64(items)
        __store64(items, v)
        if kind == 2:
            decref(old)


def tuple_list(t, kind):
    """The items of a tuple as a new list."""
    n = __load64(t + LEN)
    out = list_new(n, kind)
    i = 0
    while i < n:
        item = __load64(t + FIELDS + i * 8)
        if kind == 2:
            incref(item)
        list_append(out, item, kind)
        i += 1
    return out


# ---- sets ---------------------------------------------------------------
# A set is a dict that only has keys: every value is 0. It keeps the order in
# which its items were added.

def dict_merge(d, other, kd, flags):
    """d.update(other): every entry of other is put into d."""
    p = __load64(other + ENTRIES)
    end = p + __load64(other + USED) * 24
    while p < end:
        if __load64(p) != -1:
            key = __load64(p + 8)
            val = __load64(p + 16)
            if flags % 2 == 1:
                incref(key)
            if flags >= 2:
                incref(val)
            dict_set(d, key, val, kd, flags)
        p += 24


def set_from(xs, kd, isref):
    """A new set with the items of a list."""
    return set_add_all(dict_new(), xs, kd, isref)


def set_add_all(s, xs, kd, isref):
    """Add the items of a list to set s; gives s back."""
    p = __load64(xs + ITEMS)
    end = p + __load64(xs + LEN) * 8
    while p < end:
        key = __load64(p)
        if isref:
            incref(key)
        dict_set(s, key, 0, kd, isref)
        p += 8
    return s


def set_take(s, src, other, kd, isref, want):
    """Add to s the items of src that are in `other` (want 1) or are not
    (want 0). Without `other` (0): all of them."""
    p = __load64(src + ENTRIES)
    end = p + __load64(src + USED) * 24
    while p < end:
        if __load64(p) != -1:
            key = __load64(p + 8)
            keep = 1
            if other != 0:
                found = 0
                if dict_find(other, key, __load64(p), kd) != 0:
                    found = 1
                if found != want:
                    keep = 0
            if keep:
                if isref:
                    incref(key)
                dict_set(s, key, 0, kd, isref)
        p += 24


def set_op(a, b, kd, isref, op):
    """A new set: a | b (op 0), a & b (1), a - b (2) or a ^ b (3)."""
    s = dict_new()
    if op == 0:
        set_take(s, a, 0, kd, isref, 0)
        set_take(s, b, 0, kd, isref, 0)
    elif op == 1:
        set_take(s, a, b, kd, isref, 1)
    elif op == 2:
        set_take(s, a, b, kd, isref, 0)
    else:
        set_take(s, a, b, kd, isref, 0)
        set_take(s, b, a, kd, isref, 0)
    return s


def set_assign(a, r, kd, isref):
    """Give set a the items of set r, and release r: how a |= b changes a itself."""
    dict_clear(a)
    set_take(a, r, 0, kd, isref, 0)
    decref(r)


def set_rel(a, b, kd, op):
    """a <= b (op 0), a < b (1), or a and b have nothing in common (2)."""
    if op == 0 and __load64(a + LEN) > __load64(b + LEN):
        return 0
    if op == 1 and __load64(a + LEN) >= __load64(b + LEN):
        return 0
    p = __load64(a + ENTRIES)
    end = p + __load64(a + USED) * 24
    while p < end:
        if __load64(p) != -1:
            found = dict_find(b, __load64(p + 8), __load64(p), kd)
            if op == 2:
                if found != 0:
                    return 0
            elif found == 0:
                return 0
        p += 24
    return 1


def set_discard(s, key, kd):
    if dict_lookup(s, key, kd) != 0:
        dict_remove(s, key, kd)


def set_pop(s):
    """Take out the item that was added first and hand it to the caller."""
    p = __load64(s + ENTRIES)
    end = p + __load64(s + USED) * 24
    while p < end:
        h = __load64(p)
        if h != -1:
            e = (p - __load64(s + ENTRIES)) // 24
            index = __load64(s + INDEX)
            mask = __load64(s + ISIZE) - 1
            i = h & mask
            while __load64(index + i * 8) != e:
                i = (i + 1) & mask
            __store64(index + i * 8, -2)
            __store64(p, -1)
            __store64(s + LEN, __load64(s + LEN) - 1)
            return __load64(p + 8)
        p += 24
    raise_new(__exc("KeyError"), __addr("'pop from an empty set'"), 0)


# ---- the operating system -----------------------------------------------
# Used by Party's own versions of standard library modules (party/lib).

def set_args(c, v, e):
    global argc, argv, envp
    argc = c
    argv = v
    envp = e


def c_len(p):
    n = 0
    while __load8(p + n) != 0:
        n += 1
    return n


def str_from_c(p):
    """A string from NUL-terminated UTF-8 bytes."""
    capture_begin()
    while True:
        b = __load8(p)
        if b == 0:
            break
        p += 1
        extra = 0
        if b >= 240:
            b -= 240
            extra = 3
        elif b >= 224:
            b -= 224
            extra = 2
        elif b >= 192:
            b -= 192
            extra = 1
        while extra > 0:
            b = b * 64 + __load8(p) % 64
            p += 1
            extra -= 1
        capture_put(b)
    return capture_end()


def c_string(s):
    """NUL-terminated UTF-8 bytes of a string, in a block the caller frees."""
    n = __load64(s + LEN)
    buf = alloc(n * 4 + 1)
    q = buf
    i = 0
    while i < n:
        c = __load32(s + CHARS + i * 4)
        if c < 128:
            __store8(q, c)
            q += 1
        elif c < 2048:
            __store8(q, 192 + c // 64)
            __store8(q + 1, 128 + c % 64)
            q += 2
        elif c < 65536:
            __store8(q, 224 + c // 4096)
            __store8(q + 1, 128 + c // 64 % 64)
            __store8(q + 2, 128 + c % 64)
            q += 3
        else:
            __store8(q, 240 + c // 262144)
            __store8(q + 1, 128 + c // 4096 % 64)
            __store8(q + 2, 128 + c // 64 % 64)
            __store8(q + 3, 128 + c % 64)
            q += 4
        i += 1
    __store8(q, 0)
    return buf


def argv_list():
    out = list_new(argc, 2)
    i = 0
    while i < argc:
        list_append(out, str_from_c(__load64(argv + i * 8)), 2)
        i += 1
    return out


def env_count():
    n = 0
    if envp == 0:       # a library loaded by Python is not handed the environment
        return 0
    while __load64(envp + n * 8) != 0:
        n += 1
    return n


def env_entry(i):
    return str_from_c(__load64(envp + i * 8))


def exit(code):
    flush()
    __syscall(1, code)


def write_fd(fd, s):
    """Write a string to a file descriptor; returns its length."""
    global out_fd
    if fd == 1:
        print_str(s)
    else:
        flush()
        out_fd = fd
        print_str(s)
        flush()
        out_fd = 1
    return __load64(s + LEN)


def time_ns():
    """Nanoseconds since 1970."""
    buf = alloc(16)
    # gettimeofday. On macOS the system call has a third argument, a place for
    # the kernel to write another clock: it must be 0, or whatever is in that
    # register gets written to.
    __syscall(116, buf, 0, 0)
    ns = __load64(buf) * 1000000000 + __load32(buf + 8) * 1000
    free(buf)
    return ns


def sleep_ms(ms):
    if ms > 0:
        buf = alloc(16)
        __store64(buf, ms // 1000)
        __store64(buf + 8, ms % 1000 * 1000)
        __syscall(93, 0, 0, 0, 0, buf)             # select with only a timeout
        free(buf)


def getpid():
    return __syscall(20)


def path_exists(s):
    p = c_string(s)
    r = __syscall(33, p, 0)                        # access(path, F_OK)
    free(p)
    if r == 0:
        return 1
    return 0


def getcwd():
    buf = alloc(1024)
    p = c_string(__addr("."))
    fd = __syscall(5, p, 0)                        # open(".")
    free(p)
    __syscall(92, fd, 50, buf)                     # fcntl(fd, F_GETPATH)
    __syscall(6, fd)                               # close
    s = str_from_c(buf)
    free(buf)
    return s


# ---- shared libraries ---------------------------------------------------
# When compiled code is loaded by a Python program (party/accel.py), an
# exception that leaves it is kept here for the host to pick up.

def host_error(exc):
    global host_err
    decref(host_err)
    host_err = exc


def cstring(s):
    """The text of a str as bytes that end in zero, in memory from malloc: what the system's
    functions take. A code point above 255 becomes a question mark."""
    n = __load64(s + LEN)
    p = __c("malloc", n + 1)
    i = 0
    while i < n:
        c = __load32(s + CHARS + i * 4)
        if c > 255:
            c = 63
        __store8(p + i, c)
        i += 1
    __store8(p + n, 0)
    return p


def host_error_python():
    """In a library that CPython itself calls into (a system module): the exception that was
    kept for the host becomes a Python exception of the same name, or a RuntimeError."""
    if host_err == 0:
        return
    name = cstring(host_error_class(0))
    message = host_error_message()
    text = cstring(message)
    decref(message)
    where = cstring(__addr("builtins"))
    module = __c("PyImport_ImportModule", where)
    cls = __c("PyObject_GetAttrString", module, name)
    if cls == 0:
        __c("PyErr_Clear")
        other = cstring(__addr("RuntimeError"))
        cls = __c("PyObject_GetAttrString", module, other)
        __c("free", other)
    __c("PyErr_SetString", cls, text)
    __c("Py_DecRef", cls)
    __c("Py_DecRef", module)
    __c("free", name)
    __c("free", text)
    __c("free", where)
    host_error_clear()


def host_error_class(depth):
    """Name of the pending exception's class (depth 0) or of its base
    classes (1, 2 ...); 0 past the last one."""
    if host_err == 0:
        return 0
    c = __load64(host_err + FIELDS)
    while depth > 0 and c != 0:
        c = __load64(c + C_PARENT)
        depth -= 1
    if c == 0:
        return 0
    return __load64(c)


def host_error_message():
    """str() of the pending exception, as a new string; None if there is none."""
    if host_err == 0:
        return 0
    capture_begin()
    print_object(host_err, 0)
    return capture_end()


def host_error_clear():
    global host_err
    decref(host_err)
    host_err = 0


# Containers cross to and from the host in bulk. A list of strings is one
# long string plus a list of lengths, a list of lists is one flat list plus
# lengths, a list of tuples is one list per field, and a dict is a list of
# keys and a list of values. So the host only ever fills and reads lists of
# plain words, which it can do with a single copy, and the functions below
# do the rest. Those that build something take over the lists they are given.

def host_lens(xs):
    """The length of every string, list, tuple or dict in a list, as a list
    of ints; -1 where the item is None."""
    n = __load64(xs + LEN)
    out = list_new(n, 1)
    src = __load64(xs + ITEMS)
    dst = __load64(out + ITEMS)
    i = 0
    while i < n:
        item = __load64(src + i * 8)
        size = -1
        if item != 0:
            size = __load64(item + LEN)
        __store64(dst + i * 8, size)
        i += 1
    __store64(out + LEN, n)
    return out


def host_flat(xs, how):
    """The lists (how 0) or the strings (1) in a list, joined into one new
    list or string. Items that are None add nothing. With how 2 the strings
    are joined with a NUL character between them, which the host can take
    apart faster than it can cut at given lengths; the result is None if
    that would not give the same strings back: the list is empty, or an
    item is None or has a NUL in it."""
    n = __load64(xs + LEN)
    src = __load64(xs + ITEMS)
    total = 0
    i = 0
    while i < n:
        item = __load64(src + i * 8)
        if item != 0:
            total += __load64(item + LEN)
        if how == 2:
            if item == 0:
                return 0
            p = item + CHARS
            end = p + __load64(item + LEN) * 4
            while p < end:
                if __load32(p) == 0:
                    return 0
                p += 4
        i += 1
    i = 0
    if how == 2:
        if n == 0:
            return 0
        total += n - 1
    if how != 0:
        out = str_new(total)
        at = out + CHARS
        while i < n:
            item = __load64(src + i * 8)
            if item != 0:
                m = __load64(item + LEN)
                copy32(at, item + CHARS, m)
                at += m * 4
            i += 1
            if how == 2 and i < n:
                __store32(at, 0)
                at += 4
        return out
    out = list_new(total, 1)
    while i < n:
        item = __load64(src + i * 8)
        if item != 0:
            list_extend(out, __load64(item + ITEMS), __load64(item + LEN), __load64(item + KIND))
        i += 1
    return out


def host_split(flat, lens):
    """The opposite of host_flat: cut a string or a list into pieces of the
    given lengths, which must add up to its length. Takes over both. Without
    lens (None), cut a string at its NUL characters."""
    if lens == 0:
        out = list_new(0, 2)
        start = flat + CHARS
        end = start + __load64(flat + LEN) * 4
        p = start
        while p <= end:
            stop = 0
            if p == end:
                stop = 1
            elif __load32(p) == 0:
                stop = 1
            if stop == 1:
                m = (p - start) // 4
                piece = str_new(m)
                copy32(piece + CHARS, start, m)
                list_append(out, piece, 2)
                start = p + 4
            p += 4
        decref(flat)
        return out
    n = __load64(lens + LEN)
    sizes = __load64(lens + ITEMS)
    out = list_new(n, 2)
    dst = __load64(out + ITEMS)
    kind = __load64(flat + KIND)
    src = flat + CHARS
    if kind != 0:
        src = __load64(flat + ITEMS)
    i = 0
    while i < n:
        m = __load64(sizes + i * 8)
        if kind == 0:
            piece = str_new(m)
            copy32(piece + CHARS, src, m)
            src += m * 4
        else:
            piece = list_new(m, kind)
            copy64(__load64(piece + ITEMS), src, m)     # the items move: no new references
            __store64(piece + LEN, m)
            src += m * 8
        __store64(dst + i * 8, piece)
        i += 1
        __store64(out + LEN, i)
    if kind != 0:
        __store64(flat + LEN, 0)
    decref(flat)
    decref(lens)
    return out


def host_zip(cols, n, mask):
    """A list of n tuples from a list of columns: one list of n items per
    field. Takes over cols and what the columns hold."""
    k = __load64(cols + LEN)
    out = list_new(n, 2)
    dst = __load64(out + ITEMS)
    i = 0
    while i < n:
        __store64(dst + i * 8, record_new(k, mask))
        i += 1
        __store64(out + LEN, i)
    j = 0
    while j < k:
        col = __load64(__load64(cols + ITEMS) + j * 8)
        src = __load64(col + ITEMS)
        i = 0
        while i < n:
            __store64(__load64(dst + i * 8) + FIELDS + j * 8, __load64(src + i * 8))
            i += 1
        __store64(col + LEN, 0)
        j += 1
    decref(cols)
    return out


def host_column(xs, i, kind):
    """Field i of every tuple in a list, as a new list of the given kind.
    Items that are None are left out."""
    n = __load64(xs + LEN)
    out = list_new(n, kind)
    src = __load64(xs + ITEMS)
    dst = __load64(out + ITEMS)
    count = 0
    j = 0
    while j < n:
        rec = __load64(src + j * 8)
        if rec != 0:
            v = __load64(rec + FIELDS + i * 8)
            if kind == 2:
                incref(v)
            __store64(dst + count * 8, v)
            count += 1
        j += 1
    __store64(out + LEN, count)
    return out


def host_dict_fill(d, keys, vals, n, kd, flags):
    """Store n keys and values, read from memory, in a dict. Their references move into it."""
    i = 0
    while i < n:
        dict_set(d, __load64(keys + i * 8), __load64(vals + i * 8), kd, flags)
        i += 1


def host_dict(keys, vals, lens, kd, flags):
    """A dict from a list of keys and a list of values. With lens (a list of
    ints) the result is a list of dicts instead, with that many entries
    each. Takes over all three lists."""
    ks = __load64(keys + ITEMS)
    vs = __load64(vals + ITEMS)
    if lens == 0:
        out = dict_new()
        host_dict_fill(out, ks, vs, __load64(keys + LEN), kd, flags)
    else:
        n = __load64(lens + LEN)
        out = list_new(n, 2)
        i = 0
        while i < n:
            m = __load64(__load64(lens + ITEMS) + i * 8)
            d = dict_new()
            list_append(out, d, 2)
            host_dict_fill(d, ks, vs, m, kd, flags)
            ks += m * 8
            vs += m * 8
            i += 1
        decref(lens)
    __store64(keys + LEN, 0)
    __store64(vals + LEN, 0)
    decref(keys)
    decref(vals)
    return out


def host_dict_flat(xs, what):
    """The keys (what 0) or the values (1) of every dict in a list, one dict
    after the other, as a new list. Items that are None add nothing."""
    n = __load64(xs + LEN)
    out = list_new(0, 1)
    i = 0
    while i < n:
        d = __load64(__load64(xs + ITEMS) + i * 8)
        if d != 0:
            part = dict_list(d, what)
            list_extend(out, __load64(part + ITEMS), __load64(part + LEN), __load64(part + KIND))
            decref(part)
        i += 1
    return out


# ---- floats -------------------------------------------------------------

def dtoa(bits, mode, ndigits, out):
    """Decimal digits of a float, from the C library: a C string to hand
    back to __freedtoa. out[0] gets the position of the decimal point (9999
    for inf and nan), out[1] whether the number is negative."""
    digits = __dc("__dtoa", bits, mode, ndigits, out, out + 8, 0)
    point = __load32(out)
    if point >= 2147483648:
        point -= 4294967296
    __store64(out, point)
    __store64(out + 8, __load32(out + 8))
    return digits


def put_special(digits, negative):
    if __load8(digits) == 73:       # "Infinity"
        if negative:
            capture_put(45)
        print_str(__addr("inf"))
    else:
        print_str(__addr("nan"))


def float_str(bits):
    """repr() of a float: the shortest digits that give the same float back."""
    out = alloc(16)
    digits = dtoa(bits, 0, 0, out)
    point = __load64(out)
    negative = __load64(out + 8)
    free(out)
    n = c_len(digits)
    capture_begin()
    if point == 9999:
        put_special(digits, negative)
    else:
        if negative:
            capture_put(45)
        if point > 16 or point < -3:
            capture_put(__load8(digits))
            if n > 1:
                capture_put(46)
                i = 1
                while i < n:
                    capture_put(__load8(digits + i))
                    i += 1
            capture_put(101)
            exp = point - 1
            if exp < 0:
                capture_put(45)
                exp = -exp
            else:
                capture_put(43)
            if exp < 10:
                capture_put(48)
            print_int(exp)
        else:
            if point <= 0:
                capture_put(48)
            i = 0
            while i < point:
                if i < n:
                    capture_put(__load8(digits + i))
                else:
                    capture_put(48)
                i += 1
            capture_put(46)
            if point >= n:
                capture_put(48)
            i = point
            while i < n:
                if i < 0:
                    capture_put(48)
                else:
                    capture_put(__load8(digits + i))
                i += 1
    __c("__freedtoa", digits)
    return capture_end()


def float_fixed(bits, places):
    """A float with a fixed number of decimals, correctly rounded: f"{x:.2f}"."""
    out = alloc(16)
    digits = dtoa(bits, 3, places, out)
    point = __load64(out)
    negative = __load64(out + 8)
    free(out)
    n = c_len(digits)
    capture_begin()
    if point == 9999:
        put_special(digits, negative)
    else:
        if negative:
            capture_put(45)
        if point <= 0:
            capture_put(48)
        i = 0
        while i < point:
            if i < n:
                capture_put(__load8(digits + i))
            else:
                capture_put(48)
            i += 1
        if places > 0:
            capture_put(46)
            i = point
            while i < point + places:
                if i >= 0 and i < n:
                    capture_put(__load8(digits + i))
                else:
                    capture_put(48)
                i += 1
    __c("__freedtoa", digits)
    return capture_end()


def float_sci(bits, places):
    """A float as d.ddde+XX with `places` digits after the point, correctly
    rounded: f"{x:.3e}". inf and nan come out as they are."""
    out = alloc(16)
    digits = dtoa(bits, 2, places + 1, out)
    point = __load64(out)
    negative = __load64(out + 8)
    free(out)
    n = c_len(digits)
    capture_begin()
    if point == 9999:
        put_special(digits, negative)
    else:
        if negative:
            capture_put(45)
        capture_put(__load8(digits))
        if places > 0:
            capture_put(46)
            i = 1
            while i <= places:
                if i < n:
                    capture_put(__load8(digits + i))
                else:
                    capture_put(48)
                i += 1
        capture_put(101)
        exp = point - 1
        if __load8(digits) == 48:       # zero
            exp = 0
        if exp < 0:
            capture_put(45)
            exp = -exp
        else:
            capture_put(43)
        if exp < 10:
            capture_put(48)
        print_int(exp)
    __c("__freedtoa", digits)
    return capture_end()


def float_round(bits, places):
    """round(x, places) as a float, the way CPython does it: the correctly
    rounded decimal digits, read back as a float."""
    out = alloc(16)
    digits = dtoa(bits, 3, places, out)
    point = __load64(out)
    negative = __load64(out + 8)
    free(out)
    if point == 9999:
        __c("__freedtoa", digits)
        return bits
    n = c_len(digits)
    capture_begin()
    if negative:
        capture_put(45)
    capture_put(48)
    i = 0
    while i < point:
        if i < n:
            capture_put(__load8(digits + i))
        else:
            capture_put(48)
        i += 1
    capture_put(46)
    i = point
    while i < n:
        if i < 0:
            capture_put(48)
        else:
            capture_put(__load8(digits + i))
        i += 1
    __c("__freedtoa", digits)
    s = capture_end()
    result = float_parse(s)
    decref(s)
    return result


def print_float(bits):
    s = float_str(bits)
    print_str(s)
    decref(s)


def float_parse(s):
    """float(str)"""
    n = __load64(s + LEN)
    lo = 0
    while lo < n and is_space(__load32(s + CHARS + lo * 4)):
        lo += 1
    hi = n
    while hi > lo and is_space(__load32(s + CHARS + hi * 4 - 4)):
        hi -= 1
    ok = 1
    if hi == lo:
        ok = 0
    i = lo
    while i < hi:
        c = __load32(s + CHARS + i * 4)
        if c == 120 or c == 88 or c == 112 or c == 80 or c == 40 or c > 127:    # no hex floats, no nan(...)
            ok = 0
        i += 1
    bits = 0
    if ok:
        part = str_slice(s, lo, hi)
        text = c_string(part)
        end = alloc(8)
        bits = __cd("strtod", text, end)
        if __load64(end) != text + c_len(text):
            ok = 0
        free(end)
        free(text)
        decref(part)
    if ok == 0:
        capture_begin()
        print_str(__addr("could not convert string to float: "))
        print_repr(s)
        raise_new(__exc("ValueError"), capture_end(), 0)
    return bits


def float_to_int(bits):
    """int(float): towards zero."""
    exponent = (bits >> 52) & 2047
    mantissa = bits & 4503599627370495
    if exponent == 2047:
        if mantissa != 0:
            raise_new(__exc("ValueError"), __addr("cannot convert float NaN to integer"), 0)
        raise_new(__exc("OverflowError"), __addr("cannot convert float infinity to integer"), 0)
    if exponent < 1023:
        return 0
    shift = exponent - 1075
    value = mantissa + 4503599627370496
    if shift >= 11:
        raise_new(__exc("OverflowError"), __addr("float is too large for a 64-bit integer"), 0)
    if shift >= 0:
        value = value << shift
    else:
        value = value >> (0 - shift)
    if bits < 0:
        return 0 - value
    return value


# ---- files --------------------------------------------------------------

def os_error(err, path):
    """Raise the OSError that Python raises for this errno; path may be 0."""
    capture_begin()
    print_str(__addr("[Errno "))
    print_int(err)
    print_str(__addr("] "))
    cls = __exc("OSError")
    if err == 2:
        cls = __exc("FileNotFoundError")
        print_str(__addr("No such file or directory"))
    elif err == 13:
        cls = __exc("PermissionError")
        print_str(__addr("Permission denied"))
    elif err == 1:
        cls = __exc("PermissionError")
        print_str(__addr("Operation not permitted"))
    elif err == 17:
        cls = __exc("FileExistsError")
        print_str(__addr("File exists"))
    elif err == 20:
        cls = __exc("NotADirectoryError")
        print_str(__addr("Not a directory"))
    elif err == 21:
        cls = __exc("IsADirectoryError")
        print_str(__addr("Is a directory"))
    elif err == 66:
        print_str(__addr("Directory not empty"))
    elif err == 9:
        print_str(__addr("Bad file descriptor"))
    elif err == 28:
        print_str(__addr("No space left on device"))
    else:
        print_str(__addr("Operating system error"))
    if path != 0:
        out_char(58)
        out_char(32)
        print_repr(path)
    raise_new(cls, capture_end(), 0)


def path_call(number, path, extra):
    """A system call that takes a path first; raises OSError if it fails."""
    p = c_string(path)
    r = __syscall(number, p, extra)
    free(p)
    if r < 0:
        os_error(0 - r, path)
    return r


def path_stat(path, offset, mask):
    """A field of the file's stat record, or -1 if there is no such file."""
    p = c_string(path)
    buf = alloc(160)
    r = __syscall(338, p, buf)                     # stat64
    value = -1
    if r == 0:
        value = __load64(buf + offset) & mask
    free(buf)
    free(p)
    return value


def path_kind(path):
    """0 nothing there, 1 a file, 2 a directory, 3 something else."""
    mode = path_stat(path, 4, 61440)               # st_mode, file type bits
    if mode < 0:
        return 0
    if mode == 32768:
        return 1
    if mode == 16384:
        return 2
    return 3


def path_size(path):
    size = path_stat(path, 96, 9223372036854775807)
    if size < 0:
        os_error(2, path)
    return size


def file_open(path, how):
    """how: 0 read, 1 write (truncate), 2 append, 3 create (must not exist)."""
    flags = 0
    if how == 1:
        flags = 1537                               # O_WRONLY | O_CREAT | O_TRUNC
    elif how == 2:
        flags = 521                                # O_WRONLY | O_CREAT | O_APPEND
    elif how == 3:
        flags = 2561                               # O_WRONLY | O_CREAT | O_EXCL
    if how == 0:
        if path_kind(path) == 2:
            os_error(21, path)
    p = c_string(path)
    fd = __syscall(5, p, flags, 438)               # open, mode 0666
    free(p)
    if fd < 0:
        os_error(0 - fd, path)
    return fd


def file_close(fd):
    __syscall(6, fd)


def str_from_bytes(p, n):
    """Text from n bytes of UTF-8, with every kind of line ending turned into \\n."""
    capture_begin()
    end = p + n
    while p < end:
        b = __load8(p)
        p += 1
        extra = 0
        if b >= 240:
            b -= 240
            extra = 3
        elif b >= 224:
            b -= 224
            extra = 2
        elif b >= 192:
            b -= 192
            extra = 1
        while extra > 0 and p < end:
            b = b * 64 + __load8(p) % 64
            p += 1
            extra -= 1
        if b == 13:
            b = 10
            if p < end:
                if __load8(p) == 10:
                    p += 1
        capture_put(b)
    return capture_end()


def file_read_all(fd):
    """Everything from here to the end of the file, as text."""
    size = 65536
    buf = alloc(size)
    n = 0
    while True:
        if n == size:
            bigger = alloc(size * 2)
            i = 0
            while i < n:
                __store64(bigger + i, __load64(buf + i))
                i += 8
            free(buf)
            buf = bigger
            size *= 2
        got = __syscall(3, fd, buf + n, size - n)  # read
        if got < 0:
            free(buf)
            os_error(0 - got, 0)
        if got == 0:
            break
        n += got
    s = str_from_bytes(buf, n)
    free(buf)
    return s


def file_write(fd, s):
    p = c_string(s)
    n = c_len(p)
    done = 0
    while done < n:
        r = __syscall(4, fd, p + done, n - done)   # write
        if r < 0:
            free(p)
            os_error(0 - r, 0)
        done += r
    free(p)


def list_dir(path):
    """Names in a directory, in the order the system gives them."""
    fd = path_call(5, path, 1048576)               # open, O_DIRECTORY
    out = list_new(0, 2)
    buf = alloc(8192)
    base = alloc(8)
    while True:
        got = __syscall(344, fd, buf, 8192, base)  # getdirentries64
        if got <= 0:
            break
        p = buf
        while p < buf + got:
            length = __load8(p + 16) + __load8(p + 17) * 256
            name = str_from_c(p + 21)
            skip = 0
            if str_eq(name, __addr(".")):
                skip = 1
            if str_eq(name, __addr("..")):
                skip = 1
            if skip:
                decref(name)
            else:
                list_append(out, name, 2)
            p += length
    free(base)
    free(buf)
    __syscall(6, fd)
    return out


def rename_path(old, new):
    a = c_string(old)
    b = c_string(new)
    r = __syscall(128, a, b)                       # rename
    free(a)
    free(b)
    if r < 0:
        os_error(0 - r, old)
