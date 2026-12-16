# party: system
"""The fast way through a YAML text, and from objects to one.

read() takes a text and gives the objects, without tokens, events or nodes in between. It knows the YAML that people and
programs write: block and flow collections, every kind of scalar, comments, anchors and aliases, << with one mapping,
several documents. What it is not sure about it does not try: a tag, a key that is a list, a tab between things,
anything that might be wrong. Then it says so, and the Python classes of this package read the text from the start,
with their errors and their places. So it never has to say what is wrong, only that something may be.

For loaders with constructors of their own it makes the tree of nodes instead (nodes()): the same reading, but each thing
becomes a node with its tag and its places, and tags are read too.

Columns are counted in bytes. That is right, because only spaces, "-" and signs can stand in front of where a block begins.
"""

# the state of one reading
S_LINE, S_POS, S_COL, S_MORE, S_MULTI, S_PEND, S_ANCHORS, S_TABLE, S_ASK, S_EMPTY, S_ASCII, S_DEPTH, S_BUF, S_LEN, S_ROOM = 0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112
S_NODES, S_TAG, S_FOUND, S_FROM, S_BASE, S_KINDS, S_TEXT = 960, 968, 976, 984, 992, 1000, 1008
S_OPEN = 128            # the collections that are not finished, from the outermost
DEEPEST = 100
S_ALL = 1088

MERGE = 1               # what _resolve gives for <<
MEMO = 512              # short strings that were made, so that the same key is made once: [string][length][first 8 bytes][last 8]
MEMO_SHORT = 16

TAB, LF, CR, SPACE, QUOTE, HASH, APOSTROPHE, PLUS, COMMA, DASH, DOT, ZERO, COLON, QUESTION, OPEN, BACKSLASH, CLOSE, BRACE, UNBRACE = 9, 10, 13, 32, 34, 35, 39, 43, 44, 45, 46, 48, 58, 63, 91, 92, 93, 123, 125

ST = 0
T_MEMO, T_DATA, T_STOPS, T_WORDS, T_KINDS, T_NULL, T_TRUE, T_FALSE, T_NAMES = 0, 8, 16, 24, 32, 40, 48, 56, 64     # in ST: the memo, where the characters of an ASCII string are in it, tables, words, names


def _new(o: int) -> int:
    __c("Py_IncRef", o)
    return o


def _drop(o: int):
    if o > MERGE:
        __c("Py_DecRef", o)


def _gap(c: int) -> bool:
    return c == SPACE or c == LF or c == CR or c == 0 or c == TAB


def _ends(c: int) -> bool:
    return c == LF or c == CR or c == 0


def _marker(p: int) -> bool:
    """Whether --- or ... stands alone here, at the beginning of a line."""
    c = __load8(p)
    return (c == DASH or c == DOT) and __load8(p + 1) == c and __load8(p + 2) == c and _gap(__load8(p + 3))


# ---------------------------------------------------------------- strings

def _string(s: int, p: int, n: int) -> int:
    """The n bytes at p as a str."""
    if n <= MEMO_SHORT:
        first = 0
        last = 0
        if n >= 8:
            first = __load64(p)
            last = __load64(p + n - 8)
        else:
            for i in range(n):
                first = first << 8 | __load8(p + i)
        m = __load64(ST + T_MEMO) + (__c("pk_y_hash", first, last, n) & MEMO - 1) * 32
        o = __load64(m)
        if o != 0 and __load64(m + 8) == n and __load64(m + 16) == first and __load64(m + 24) == last:
            return _new(o)
        made = __c("PyUnicode_FromStringAndSize", p, n)
        if made == 0:
            __c("PyErr_Clear")
            return 0
        _drop(o)
        __store64(m, _new(made))
        __store64(m + 8, n)
        __store64(m + 16, first)
        __store64(m + 24, last)
        return made
    if __load64(s + S_ASCII) != 0:
        o = __c("PyUnicode_New", n, 127)
        if o != 0:
            __c("memcpy", o + __load64(ST + T_DATA), p, n)
    else:
        o = __c("PyUnicode_FromStringAndSize", p, n)
    if o == 0:
        __c("PyErr_Clear")
    return o


def _put(s: int, p: int, n: int):
    """n bytes more in the buffer, for scalars that are put together. A NUL is always after them."""
    have = __load64(s + S_LEN)
    if have + n + 8 > __load64(s + S_ROOM):
        room = (have + n + 8) * 2 + 256
        __store64(s + S_BUF, __c("realloc", __load64(s + S_BUF), room))
        __store64(s + S_ROOM, room)
    to = __load64(s + S_BUF) + have
    __c("memcpy", to, p, n)
    __store8(to + n, 0)
    __store64(s + S_LEN, have + n)


def _put1(s: int, c: int):
    have = __load64(s + S_LEN)
    if have + 8 > __load64(s + S_ROOM):
        _put(s, s, 0)
    to = __load64(s + S_BUF) + have
    __store8(to, c)
    __store8(to + 1, 0)
    __store64(s + S_LEN, have + 1)


def _put_code(s: int, c: int):
    """A character by its number, in UTF-8."""
    if c < 128:
        _put1(s, c)
        return
    if c < 2048:
        _put1(s, 192 | c >> 6)
    else:
        if c < 65536:
            _put1(s, 224 | c >> 12)
        else:
            _put1(s, 240 | c >> 18)
            _put1(s, 128 | c >> 12 & 63)
        _put1(s, 128 | c >> 6 & 63)
    _put1(s, 128 | c & 63)
    __store64(s + S_ASCII, 0)


def _buffer(s: int) -> int:
    return _string(s, __load64(s + S_BUF), __load64(s + S_LEN))


# ---------------------------------------------------------------- nodes
#
# S_KINDS: a tuple with the classes ScalarNode, SequenceNode, MappingNode, and then tags (N_STR ...).
# S_TAG: the tag that stood in front of the node that comes; S_FROM: where its tag or anchor begins; S_FOUND: the tag
# that a scalar without quotes was found to have.

N_SCALAR, N_LIST, N_MAP, N_STR, N_INT, N_SEQ, N_MAPPING, N_PREFIX = 0, 1, 2, 3, 4, 5, 6, 7


def _kind(s: int, i: int) -> int:
    return __c("PyTuple_GetItem", __load64(s + S_KINDS), i)


def _set(o: int, name: int, v: int):
    """o.name = v, and v is given away. name: which of the names in ST."""
    __c("PyObject_GenericSetAttr", o, __load64(ST + T_NAMES + name * 8), v)
    __c("Py_DecRef", v)


def _span(s: int, o: int, p: int, e: int):
    """Says where a node begins and ends, as one number. Its marks are made from that when somebody looks at them (nodes.py)."""
    base = __load64(s + S_BASE)
    _set(o, 1, __c("PyLong_FromLongLong", p - base << 32 | e - base))


def _begins(s: int, p: int) -> int:
    """Where the node at p begins: at its anchor or tag, if it has one."""
    at = __load64(s + S_FROM)
    __store64(s + S_FROM, 0)
    return p if at == 0 else at


def _tagged(s: int, otherwise: int) -> int:
    """The tag that stood in front, or this one."""
    tag = __load64(s + S_TAG)
    if tag == 0:
        return _new(_kind(s, otherwise))
    __store64(s + S_TAG, 0)
    return tag


def _scalar(s: int, v: int, p: int, e: int, style: int, own: bool) -> int:
    """What was read from p to e: the object v, or a node for it. own: a tag or anchor in front is its own (and not that of a
    mapping it is the first key of)."""
    if v == 0 or __load64(s + S_NODES) == 0:
        return v
    found = __load64(s + S_FOUND)
    __store64(s + S_FOUND, 0)
    o = __c("PyType_GenericAlloc", _kind(s, N_SCALAR), 0)
    if own and __load64(s + S_TAG) != 0:
        _drop(found)
        tag = _tagged(s, N_STR)
    elif found != 0:
        tag = found
    else:
        tag = _new(_kind(s, N_STR))
    _set(o, 2, tag)
    _set(o, 3, v)
    _set(o, 0, _new(__load64(s + S_TEXT)))
    if own:
        p = _begins(s, p)
    _span(s, o, p, e)
    if style == 0:
        _set(o, 4, _new(__extern("_Py_NoneStruct")))
    else:
        __store8(s, style)
        _set(o, 4, _string(s, s, 1))
    return o


def _nothing(s: int, p: int) -> int:
    """What stands for nothing, at p."""
    if __load64(s + S_NODES) == 0:
        return _new(__load64(s + S_EMPTY))
    tag = __load64(s + S_FOUND)
    _drop(tag)
    __store64(s + S_FOUND, _new(__load64(s + S_EMPTY)))
    return _scalar(s, _string(s, p, 0), p, p, 0, False)


def _collection(s: int, flow: bool, map: bool) -> int:
    """A new list or dict, or the node for it."""
    if __load64(s + S_NODES) == 0:
        if map:
            return __c("PyDict_New")
        return __c("PyList_New", 0)
    o = __c("PyType_GenericAlloc", _kind(s, N_LIST + map), 0)
    _set(o, 2, _tagged(s, N_SEQ + map))
    _set(o, 3, __c("PyList_New", 0))
    _set(o, 0, _new(__load64(s + S_TEXT)))
    if flow:
        _set(o, 5, _new(__extern("_Py_TrueStruct")))
    else:
        _set(o, 5, _new(__extern("_Py_FalseStruct")))
    return o


def _under(s: int, o: int):
    """A list under its key says nothing about brackets (PyYAML leaves that None)."""
    if __load64(s + S_NODES) != 0:
        _set(o, 5, _new(__extern("_Py_NoneStruct")))


def _items(s: int, o: int) -> int:
    """Where the items of a collection go. (Somebody else holds it.)"""
    if __load64(s + S_NODES) == 0:
        return o
    v = __c("PyObject_GenericGetAttr", o, __load64(ST + T_NAMES + 24))
    __c("Py_DecRef", v)
    return v


def _ends_at(s: int, o: int, p: int, e: int) -> int:
    """The collection is complete: it goes from p to e."""
    if __load64(s + S_NODES) != 0:
        _span(s, o, p, e)
    return o


def _properties(s: int, p: int) -> int:
    """&anchor and !tag, in either order, each once. Where the last of them ends, or 0."""
    e = 0
    if __load64(s + S_FROM) != 0:
        return 0
    start = p
    while True:
        c = __load8(p)
        if c == 38:
            e = _name(p + 1)
            if e == p + 1 or __load64(s + S_PEND) != 0:
                return 0
            __store64(s + S_PEND, _string(s, p + 1, e - p - 1))
        elif c == 33 and __load64(s + S_NODES) != 0 and __load64(s + S_TAG) == 0:
            e = _tag(s, p)
            if e == 0:
                return 0
        else:
            break
        if not _gap(__load8(e)):
            return 0
        p = e
        while __load8(p) == SPACE:
            p += 1
    if __load64(s + S_NODES) != 0:
        __store64(s + S_FROM, start)
    return e


def _tag(s: int, p: int) -> int:
    """!name or !!name at p. Where it ends, or 0 for other ways to write one."""
    q = p + 1
    if __load8(q) == 33:
        q += 1
    start = q
    stops = __load64(ST + T_KINDS) + 768
    while __load8(stops + __load8(q)) != 0:
        q += 1
    if q == start or __load8(q) != SPACE and not _ends(__load8(q)):
        return 0
    __store64(s + S_LEN, 0)
    if start == p + 2:
        prefix = _kind(s, N_PREFIX)
        _put(s, __c("PyUnicode_AsUTF8", prefix), __c("PyUnicode_GetLength", prefix))
    else:
        _put1(s, 33)
    _put(s, start, q - start)
    __store64(s + S_TAG, _buffer(s))
    return q


def _plain_tag(s: int, p: int, n: int) -> int:
    """The tag of a scalar without quotes."""
    how = __load8(__load64(s + S_TABLE) + __load8(p))
    if how == 0:
        return _new(_kind(s, N_STR))
    if how == 1:
        c = __load8(p)
        if c >= PLUS and c <= 57:
            q = p
            end = p + n
            if c == PLUS or c == DASH:
                q += 1
            first = q
            while q < end and __load8(q) >= ZERO and __load8(q) <= 57:
                q += 1
            if q == end and q > first and (q - first == 1 or __load8(first) != ZERO):
                return _new(_kind(s, N_INT))
            words = __load64(ST + T_WORDS)
            for i in range(n):
                if __load8(words + __load8(p + i)) == 0:
                    return _new(_kind(s, N_STR))
        else:
            if n > 5:
                return _new(_kind(s, N_STR))
            w = 0
            for i in range(n):
                w |= __load8(p + i) << i * 8
            if not _known_word(w):
                return _new(_kind(s, N_STR))
    return _ask(s, p, n)


# ---------------------------------------------------------------- scalars without quotes

def _ask(s: int, p: int, n: int) -> int:
    """Python knows: the resolvers of the loader, and its constructors."""
    text = _string(s, p, n)
    if text == 0:
        return 0
    o = __c("PyObject_CallOneArg", __load64(s + S_ASK), text)
    __c("Py_DecRef", text)
    if o == 0:
        __c("PyErr_Clear")
    return o


def _number(s: int, p: int, n: int) -> int:
    """Something that begins like a number: whole, with a point, or to be asked for, or text after all."""
    end = p + n
    q = p
    c = __load8(q)
    if c == PLUS or c == DASH:
        q += 1
    first = q
    v = 0
    while q < end and q - first < 18:
        d = __load8(q) - ZERO
        if d < 0 or d > 9:
            break
        v = v * 10 + d
        q += 1
    if q == end:
        if q == first:
            return _string(s, p, n)
        if q - first == 1 or __load8(first) != ZERO:
            if c == DASH:
                v = -v
            return __c("PyLong_FromLongLong", v)
        return _ask(s, p, n)
    if __load8(q) == DOT and q > first:
        q += 1
        while q < end and __load8(q) >= ZERO and __load8(q) <= 57:
            q += 1
        if q < end:
            c = __load8(q)
            if c == DOT:                    # 1.2.3
                return _string(s, p, n)
            if (c == 101 or c == 69) and q + 2 < end and (__load8(q + 1) == PLUS or __load8(q + 1) == DASH):
                q += 2
                while q < end and __load8(q) >= ZERO and __load8(q) <= 57:
                    q += 1
        if q == end:                        # (what comes after it cannot belong to a number, so strtod stops there too)
            return _float(p)
    words = __load64(ST + T_WORDS)
    for i in range(n):                      # a character that no number, time or date has
        if __load8(words + __load8(p + i)) == 0:
            return _string(s, p, n)
    return _ask(s, p, n)


def _float(p: int) -> int:
    return __call("PyFloat_FromDouble", 1, 0, __call("strtod", 0, 1, p, 0))


def _resolve(s: int, p: int, n: int) -> int:
    """The object a scalar without quotes stands for. MERGE for <<. For nodes: the text, and S_FOUND is its tag."""
    if __load64(s + S_NODES) != 0:
        _drop(__load64(s + S_FOUND))
        found = _plain_tag(s, p, n)
        __store64(s + S_FOUND, found)
        if found == 0:
            return 0
        return _string(s, p, n)
    how = __load8(__load64(s + S_TABLE) + __load8(p))
    if how == 0:
        return _string(s, p, n)
    if how == 2:
        return _ask(s, p, n)
    c = __load8(p)
    if c >= PLUS and c <= 57:
        return _number(s, p, n)
    if n > 5:
        return _string(s, p, n)
    w = 0
    for i in range(n):
        w |= __load8(p + i) << i * 8
    if w == 7562617 or w == 7562585 or w == 5457241 or w == 1702195828 or w == 1702195796 or w == 1163219540 or w == 28271 or w == 28239 or w == 20047:        # yes Yes YES true True TRUE on On ON
        return _new(__extern("_Py_TrueStruct"))
    if w == 28526 or w == 28494 or w == 20302 or w == 435728179558 or w == 435728179526 or w == 297750249798 or w == 6710895 or w == 6710863 or w == 4605519:        # no No NO false False FALSE off Off OFF
        return _new(__extern("_Py_FalseStruct"))
    if w == 1819047278 or w == 1819047246 or w == 1280070990 or w == 126:        # null Null NULL ~
        return _new(__extern("_Py_NoneStruct"))
    if w == 15420:          # <<
        return MERGE
    if w == 61:             # =
        return 0
    return _string(s, p, n)


# ---------------------------------------------------------------- lines

def _line(s: int, q: int) -> bool:
    """From the beginning of a line to the next thing in the text: S_POS, S_LINE, S_COL. At the end of a document S_COL
    is -1, and S_MORE says whether it ends with --- or ... False: something that is not for us."""
    while True:
        start = q
        while __load8(q) == SPACE:
            q += 1
        c = __load8(q)
        if c == HASH:
            while c != LF and c != 0:
                q += 1
                c = __load8(q)
        if c == CR:
            q += 1
            c = LF
        if c == LF:
            q += 1
            continue
        if c == TAB:
            return False
        __store64(s + S_POS, q)
        __store64(s + S_LINE, start)
        __store64(s + S_COL, q - start)
        if c == 0:
            __store64(s + S_COL, -1)
            __store64(s + S_MORE, 0)
        elif q == start:
            if c == 37:                     # %: a directive
                return False
            if _marker(q):
                __store64(s + S_COL, -1)
                __store64(s + S_MORE, 1)
        return True


def _next(s: int, p: int) -> bool:
    """After something in a line: nothing but a comment may follow. Then on to the next thing."""
    q = p
    while __load8(q) == SPACE:
        q += 1
    c = __load8(q)
    if c == HASH:
        if q == p:
            return False
        while c != LF and c != 0:
            q += 1
            c = __load8(q)
    if not _ends(c):
        return False
    if c == CR:
        q += 1
    if c != 0:
        q += 1
    return _line(s, q)


# ---------------------------------------------------------------- anchors, and the collections that are open

def _known(s: int, o: int) -> bool:
    """The object belongs to the anchor that stood in front of it, if one did."""
    name = __load64(s + S_PEND)
    if name == 0:
        return True
    __store64(s + S_PEND, 0)
    anchors = __load64(s + S_ANCHORS)
    if anchors == 0:
        anchors = __c("PyDict_New")
        __store64(s + S_ANCHORS, anchors)
    fine = __c("PyDict_Contains", anchors, name) == 0 and __c("PyDict_SetItem", anchors, name, o) == 0
    __c("Py_DecRef", name)
    return fine


def _begin(s: int, o: int) -> bool:
    depth = __load64(s + S_DEPTH)
    if depth >= DEEPEST or not _known(s, o):
        return False
    __store64(s + S_OPEN + depth * 8, o)
    __store64(s + S_DEPTH, depth + 1)
    return True


def _end(s: int):
    __store64(s + S_DEPTH, __load64(s + S_DEPTH) - 1)


def _name(p: int) -> int:
    """Where the name of an anchor ends."""
    while True:
        c = __load8(p)
        if not (c >= 97 and c <= 122 or c >= 65 and c <= 90 or c >= ZERO and c <= 57 or c == DASH or c == 95):
            return p
        p += 1


def _alias(s: int, p: int) -> int:
    """*name: the very object."""
    e = _name(p + 1)
    anchors = __load64(s + S_ANCHORS)
    if e == p + 1 or anchors == 0 or __load64(s + S_PEND) != 0:
        return 0
    name = _string(s, p + 1, e - p - 1)
    o = __c("PyDict_GetItem", anchors, name)
    __c("Py_DecRef", name)
    __store64(s + S_POS, e)
    if o == 0:
        return 0
    if __load64(s + S_EMPTY) != __extern("_Py_NoneStruct"):     # BaseLoader cannot make what contains itself
        for i in range(__load64(s + S_DEPTH)):
            if __load64(s + S_OPEN + i * 8) == o:
                return 0
    return _new(o)


def _into(s: int, d: int, merge: int, key: int, v: int) -> int:
    """key: v for the mapping d. Gives `merge`, or v if the key is << (merge was 0), or -1. Takes key and v."""
    if __load64(s + S_NODES) != 0:
        pair = __c("PyTuple_New", 2)
        __c("PyTuple_SetItem", pair, 0, key)
        __c("PyTuple_SetItem", pair, 1, v)
        __c("PyList_Append", d, pair)
        __c("Py_DecRef", pair)
        return 0
    if key == MERGE:
        fine = merge == 0 and __load64(v + 8) == __extern("PyDict_Type")
        for i in range(__load64(s + S_DEPTH)):              # (one that is not finished yet cannot be merged)
            if __load64(s + S_OPEN + i * 8) == v:
                fine = False
        if fine:
            return v
        __c("Py_DecRef", v)
        return -1
    bad = __c("PyDict_SetItem", d, key, v)
    __c("Py_DecRef", key)
    __c("Py_DecRef", v)
    if bad != 0:                                            # a key that cannot be one
        __c("PyErr_Clear")
        return -1
    return merge


def _merged(d: int, merge: int) -> bool:
    """The items of `merge` in front, then those of d, which win."""
    own = __c("PyDict_Copy", d)
    __c("PyDict_Clear", d)
    bad = __c("PyDict_Update", d, merge) | __c("PyDict_Update", d, own)
    __c("Py_DecRef", own)
    __c("Py_DecRef", merge)
    return bad == 0


# ---------------------------------------------------------------- ' and "

def _hex(p: int, n: int) -> int:
    v = 0
    for i in range(n):
        c = __load8(p + i)
        if c >= ZERO and c <= 57:
            c -= ZERO
        elif c >= 65 and c <= 70:
            c -= 55
        elif c >= 97 and c <= 102:
            c -= 87
        else:
            return -1
        v = v << 4 | c
    return v


def _escape(s: int, q: int) -> int:
    """\\ and what follows it, in "...". Where it goes on, or 0."""
    c = __load8(q + 1)
    if c == 120 or c == 117 or c == 85:                     # x u U
        n = 2
        if c == 117:
            n = 4
        elif c == 85:
            n = 8
        v = _hex(q + 2, n)
        if v < 0 or v > 1114111 or v >= 55296 and v < 57344:
            return 0
        _put_code(s, v)
        return q + 2 + n
    if c == 110:
        _put1(s, LF)
    elif c == 116 or c == TAB:
        _put1(s, TAB)
    elif c == QUOTE or c == BACKSLASH or c == 47 or c == SPACE:
        _put1(s, c)
    elif c == 114:
        _put1(s, CR)
    elif c == ZERO:
        have = __load64(s + S_LEN)
        _put1(s, 0)
        __store64(s + S_LEN, have + 1)
    elif c == 97 or c == 98:
        _put1(s, c - 90)
    elif c == 118 or c == 102:
        _put1(s, 11 + (c == 102))
    elif c == 101:
        _put1(s, 27)
    elif c == 78:
        _put_code(s, 133)
    elif c == 95:
        _put_code(s, 160)
    elif c == 76 or c == 80:
        _put_code(s, 8232 + (c == 80))
    else:
        return 0
    return q + 2


def _folded(s: int, q: int, kept: bool) -> int:
    """At a line break in quotes: over it, the empty lines after it and the blanks in front of the next. One break is a
    space, of several the first goes; after a \\ (kept) it goes altogether. Where it goes on, or 0."""
    __store64(s + S_MULTI, 1)
    count = 0
    while True:
        c = __load8(q)
        if c == CR:
            q += 1
            c = LF
        if c != LF:
            break
        count += 1
        q += 1
        if _marker(q):
            return 0
        while __load8(q) == SPACE or __load8(q) == TAB:
            q += 1
    if count == 1 and not kept:
        _put1(s, SPACE)
    for i in range(count - 1):
        _put1(s, LF)
    return q


def _quoted(s: int, p: int) -> int:
    """'...' or "..." at p. S_POS is after it, and S_MULTI not 0 if it goes over lines."""
    quote = __load8(p)
    __store64(s + S_MULTI, 0)
    q = p + 1
    while True:
        c = __load8(q)
        if c == quote:
            if quote == APOSTROPHE and __load8(q + 1) == APOSTROPHE:
                break
            __store64(s + S_POS, q + 1)
            return _string(s, p + 1, q - p - 1)
        if c == BACKSLASH and quote == QUOTE or c < SPACE and c != TAB:
            break
        q += 1
    __store64(s + S_LEN, 0)                 # something in it is not what it stands for: put together in the buffer
    ascii = __load64(s + S_ASCII)
    start = p + 1
    while True:
        c = __load8(q)
        if c == quote:
            _put(s, start, q - start)
            if quote != APOSTROPHE or __load8(q + 1) != APOSTROPHE:
                break
            _put1(s, APOSTROPHE)
            q += 2
            start = q
        elif c == BACKSLASH and quote == QUOTE:
            _put(s, start, q - start)
            if _ends(__load8(q + 1)):
                if __load8(q + 1) == 0:
                    return 0
                q = _folded(s, q + 1, True)
            else:
                q = _escape(s, q)
            if q == 0:
                __store64(s + S_ASCII, ascii)
                return 0
            start = q
        elif c == LF or c == CR:
            e = q
            while e > start and (__load8(e - 1) == SPACE or __load8(e - 1) == TAB):
                e -= 1
            _put(s, start, e - start)
            q = _folded(s, q, False)
            if q == 0:
                __store64(s + S_ASCII, ascii)
                return 0
            start = q
        elif c == 0:
            __store64(s + S_ASCII, ascii)
            return 0
        else:
            q += 1
    o = _buffer(s)
    __store64(s + S_ASCII, ascii)
    __store64(s + S_POS, q + 1)
    return o


# ---------------------------------------------------------------- | and >

def _block(s: int, p: int, ind: int) -> int:
    """A text by lines, after a | or > at p. ind is the column of the collection around it."""
    fold = __load8(p) == 62
    q = p + 1
    chomp = 0                               # what becomes of the breaks at the end: 0 one stays, + all, - none
    inc = 0
    for i in range(2):
        c = __load8(q)
        if (c == PLUS or c == DASH) and chomp == 0:
            chomp = c
            q += 1
        elif c > ZERO and c <= 57 and inc == 0:
            inc = c - ZERO
            q += 1
    if __load8(q) != SPACE and not _ends(__load8(q)):
        return 0
    while __load8(q) == SPACE:
        q += 1
    if __load8(q) == HASH:
        while __load8(q) != LF and __load8(q) != 0:
            q += 1
    if __load8(q) == CR:
        q += 1
    if __load8(q) == LF:
        q += 1
    elif __load8(q) != 0:
        return 0
    least = ind + 1
    if least < 1:
        least = 1
    line = q
    breaks = 0
    wide = 0
    if inc == 0:                            # as far in as the first line that has something, or a longer empty one before it
        indent = least
        while True:
            q = line
            while __load8(q) == SPACE:
                q += 1
            wide = q - line
            if wide > indent:
                indent = wide
            if __load8(q) == CR:
                q += 1
            if __load8(q) != LF:
                break
            breaks += 1
            line = q + 1
    else:
        indent = least + inc - 1
        while True:
            q = line
            while q - line < indent and __load8(q) == SPACE:
                q += 1
            wide = q - line
            if __load8(q) == CR:
                q += 1
            if __load8(q) != LF:
                break
            breaks += 1
            line = q + 1
    __store64(s + S_LEN, 0)
    broken = False
    while wide == indent and __load8(q) != 0:
        for i in range(breaks):
            _put1(s, LF)
        c = __load8(q)
        flush = c != SPACE and c != TAB
        e = q
        while c != LF and c != 0:
            e += 1
            c = __load8(e)
        broken = c == LF
        n = e - q
        if broken and n > 0 and __load8(e - 1) == CR:
            n -= 1
        _put(s, q, n)
        breaks = 0
        line = e
        if not broken:
            break
        line = e + 1
        while True:
            q = line
            while q - line < indent and __load8(q) == SPACE:
                q += 1
            wide = q - line
            if __load8(q) == CR:
                q += 1
            if __load8(q) != LF:
                break
            breaks += 1
            line = q + 1
        c = __load8(q)
        if wide != indent or c == 0:
            break
        if fold and flush and c != SPACE and c != TAB:
            if breaks == 0:
                _put1(s, SPACE)
        else:
            _put1(s, LF)
    if broken and chomp != DASH:
        _put1(s, LF)
    if chomp == PLUS:
        for i in range(breaks):
            _put1(s, LF)
    o = _scalar(s, _buffer(s), p, line, __load8(p), True)
    if o != 0 and not _line(s, line):
        __c("Py_DecRef", o)
        return 0
    return o


# ---------------------------------------------------------------- [...] and {...}

def _over(s: int, q: int) -> int:
    """In brackets: over spaces, comments and line breaks. 0 if something is there that is not for us."""
    while True:
        c = __load8(q)
        if c == SPACE:
            q += 1
        elif c == LF or c == CR:
            if c == CR:
                q += 1
            q += 1
            if __load8(q) == 37 or _marker(q):
                return 0
        elif c == HASH:
            if __load8(q - 1) != SPACE and __load8(q - 1) != LF:
                return 0
            while __load8(q) != LF and __load8(q) != 0:
                q += 1
        elif c == TAB or c == 0:
            return 0
        else:
            return q


def _flow_stop(c: int) -> bool:
    return c == COMMA or c == OPEN or c == CLOSE or c == BRACE or c == UNBRACE


def _flow_end(q: int) -> int:
    """Where a scalar without quotes stops in its line, in brackets. 0 for what is not for us."""
    stops = __load64(ST + T_STOPS)
    while True:
        c = __load8(q)
        if __load8(stops + c) & 3 != 0:
            if c == COLON:
                after = __load8(q + 1)
                if _gap(after) or _flow_stop(after):
                    return q
            elif c == HASH:
                if __load8(q - 1) == SPACE:
                    return q
            elif c == TAB or c == QUESTION:
                return 0
            else:
                return q
        q += 1


def _flow_plain(s: int, p: int) -> int:
    """A scalar without quotes in brackets. S_POS is at what stopped it."""
    c = __load8(p)
    stops = __load64(ST + T_STOPS)
    if __load8(stops + c) & 4 != 0:                         # no scalar begins so
        if c != DASH or _gap(__load8(p + 1)):
            return 0
    __store64(s + S_MULTI, 0)
    q = _flow_end(p)
    if q == 0:
        return 0
    e = _trim(p, q)
    if e == p:
        return 0
    if not _ends(__load8(q)):
        __store64(s + S_POS, q)
        __store64(s + S_LINE, e)
        return _resolve(s, p, e - p)
    __store64(s + S_LEN, 0)                                 # it may go on in the next line
    while True:
        breaks = 0
        while True:
            c = __load8(q)
            if c == CR:
                q += 1
                c = LF
            if c == LF:
                breaks += 1
                q += 1
                if _marker(q) or __load8(q) == 37:
                    return 0
            elif c == SPACE:
                q += 1
            else:
                break
        if c == 0 or c == TAB or c == HASH:
            return 0
        end = _flow_end(q)
        if end == 0:
            return 0
        if end == q:
            if c == COLON:                                  # (a key and its colon are on one line)
                return 0
            break
        _put(s, p, e - p)
        if breaks == 1:
            _put1(s, SPACE)
        for i in range(breaks - 1):
            _put1(s, LF)
        __store64(s + S_MULTI, 1)
        p = q
        q = end
        e = _trim(p, q)
        if not _ends(__load8(q)):
            break
    __store64(s + S_POS, q)
    __store64(s + S_LINE, e)                                # (where it ends; in brackets nobody needs the line)
    if __load64(s + S_MULTI) == 0:
        return _resolve(s, p, e - p)
    _put(s, p, e - p)
    return _resolve(s, __load64(s + S_BUF), __load64(s + S_LEN))


def _flow_node(s: int, p: int) -> int:
    c = __load8(p)
    if c == 38 or c == 33:                                  # & !
        e = _properties(s, p)
        if e == 0:
            return 0
        p = _over(s, e)
        if p == 0:
            return 0
        c = __load8(p)
        if c == COMMA or c == CLOSE or c == UNBRACE or c == 42:
            return 0
    if c == OPEN:
        return _flow_list(s, p)
    if c == BRACE:
        return _flow_map(s, p)
    if c == 42:                                             # *
        o = _alias(s, p)
        if o != 0:
            c = __load8(__load64(s + S_POS))
            if not _gap(c) and c != COMMA and c != CLOSE and c != UNBRACE:
                __c("Py_DecRef", o)
                return 0
        return o
    if c == QUOTE or c == APOSTROPHE:
        o = _quoted(s, p)
        o = _scalar(s, o, p, __load64(s + S_POS), c, True)
    else:
        o = _flow_plain(s, p)
        if o == MERGE:
            return 0
        o = _scalar(s, o, p, __load64(s + S_LINE), 0, True)
    if o != 0 and not _known(s, o):
        __c("Py_DecRef", o)
        return 0
    return o


def _flow_list(s: int, p: int) -> int:
    start = _begins(s, p)
    o = _collection(s, True, False)
    if not _begin(s, o):
        __c("Py_DecRef", o)
        return 0
    l = _items(s, o)
    q = p + 1
    while True:
        q = _over(s, q)
        if q == 0:
            break
        if __load8(q) == CLOSE:
            __store64(s + S_POS, q + 1)
            _end(s)
            return _ends_at(s, o, start, q + 1)
        v = _flow_node(s, q)
        if v == 0:
            break
        __c("PyList_Append", l, v)
        __c("Py_DecRef", v)
        q = _over(s, __load64(s + S_POS))
        if q == 0:
            break
        c = __load8(q)
        if c == COMMA:
            q += 1
        elif c != CLOSE:
            break
    _end(s)
    __c("Py_DecRef", o)
    return 0


def _flow_map(s: int, p: int) -> int:
    start = _begins(s, p)
    o = _collection(s, True, True)
    if not _begin(s, o):
        __c("Py_DecRef", o)
        return 0
    d = _items(s, o)
    merge = 0
    q = p + 1
    while True:
        q = _over(s, q)
        if q == 0:
            break
        c = __load8(q)
        if c == UNBRACE:
            __store64(s + S_POS, q + 1)
            _end(s)
            if merge != 0 and not _merged(d, merge):
                __c("Py_DecRef", o)
                return 0
            return _ends_at(s, o, start, q + 1)
        if c == QUOTE or c == APOSTROPHE:
            key = _quoted(s, q)
            if key != 0:
                key = _scalar(s, key, q, __load64(s + S_POS), c, False)
        else:
            key = _flow_plain(s, q)
            if key > MERGE:
                key = _scalar(s, key, q, __load64(s + S_LINE), 0, False)
        if key == 0:
            break
        if __load64(s + S_MULTI) != 0:                      # (a key is on one line)
            _drop(key)
            break
        e = __load64(s + S_POS)
        while __load8(e) == SPACE:
            e += 1
        c = __load8(e)
        if e - q > 1000:
            _drop(key)
            break
        v = 0
        if c == COLON:
            q = _over(s, e + 1)
            if q == 0:
                _drop(key)
                break
            c = __load8(q)
            if c != COMMA and c != UNBRACE:
                v = _flow_node(s, q)
                if v == 0:
                    _drop(key)
                    break
                q = _over(s, __load64(s + S_POS))
                if q == 0:
                    _drop(key)
                    __c("Py_DecRef", v)
                    break
                c = __load8(q)
            else:
                v = _nothing(s, e + 1)
        else:
            q = _over(s, e)
            if q == 0:
                _drop(key)
                break
            c = __load8(q)
            v = _nothing(s, q)
        merge = _into(s, d, merge, key, v)
        if merge == -1:
            merge = 0
            break
        if c == COMMA:
            q += 1
        elif c != UNBRACE:
            break
    _end(s)
    _drop(merge)
    __c("Py_DecRef", o)
    return 0


# ---------------------------------------------------------------- collections by indentation

def _plain_end(p: int) -> int:
    """Where a scalar without quotes stops in its line: at ": ", " #" or the end of the line. 0 for a tab."""
    stops = __load64(ST + T_STOPS)
    while True:
        c = __load8(p)
        if __load8(stops + c) & 1 != 0:
            if c == COLON:
                if _gap(__load8(p + 1)):
                    return p
            elif c == HASH:
                if __load8(p - 1) == SPACE:
                    return p
            elif c == TAB:
                return 0
            else:
                return p
        p += 1


def _starts_plain(p: int) -> bool:
    c = __load8(p)
    if __load8(__load64(ST + T_STOPS) + c) & 4 == 0:
        return True
    return (c == DASH or c == QUESTION or c == COLON) and not _gap(__load8(p + 1))


def _trim(p: int, e: int) -> int:
    while e > p and __load8(e - 1) == SPACE:
        e -= 1
    return e


def _plain(s: int, p: int, e: int, ind: int) -> int:
    """A scalar without quotes that is no key: p to e in its line, and the lines further in than ind that follow."""
    first = p
    t = _trim(p, e)
    if t == p:
        return 0
    if not _next(s, t):
        return 0
    if __load8(e) == HASH or __load64(s + S_COL) <= ind:
        o = _resolve(s, p, t - p)
        if o == MERGE:
            return 0
        return _scalar(s, o, first, t, 0, True)
    __store64(s + S_LEN, 0)
    _put(s, p, t - p)
    while True:
        q = e                               # the empty lines in between; a comment there is an error
        breaks = 0
        line = __load64(s + S_LINE)
        while q < line:
            c = __load8(q)
            if c == HASH:
                return 0
            breaks += c == LF
            q += 1
        if breaks == 1:
            _put1(s, SPACE)
        for i in range(breaks - 1):
            _put1(s, LF)
        p = __load64(s + S_POS)
        e = _plain_end(p)
        if e == 0 or e == p or __load8(e) == COLON or __load8(p) == HASH:
            return 0
        t = _trim(p, e)
        _put(s, p, t - p)
        if not _next(s, t):
            return 0
        if __load64(s + S_COL) <= ind:
            break
        if __load8(e) == HASH:
            return 0
    o = _resolve(s, __load64(s + S_BUF), __load64(s + S_LEN))
    if o == MERGE:
        return 0
    return _scalar(s, o, first, t, 0, True)


def _prefixed(s: int, p: int, ind: int, keyed: bool) -> int:
    """&name or !tag at p and the node it is for."""
    e = _properties(s, p)
    if e == 0:
        return 0
    q = e
    while __load8(q) == SPACE:
        q += 1
    if not _ends(__load8(q)) and __load8(q) != HASH:
        return _inline(s, q, ind, keyed)
    if not _next(s, e):
        return 0
    col = __load64(s + S_COL)
    if col > ind:
        return _node(s, ind)
    if keyed and col == ind and _dash(s):
        return _list(s, col, True)
    if __load64(s + S_NODES) == 0:
        return 0
    if __load64(s + S_TAG) == 0:                            # an anchor for nothing, or a tag for an empty text
        _drop(__load64(s + S_FOUND))
        __store64(s + S_FOUND, _new(__load64(s + S_EMPTY)))
    o = _scalar(s, _string(s, e, 0), e, e, 0, True)
    if not _known(s, o):
        __c("Py_DecRef", o)
        return 0
    return o


def _inline(s: int, p: int, ind: int, keyed: bool) -> int:
    """A node that follows something in its line, so that it can be no mapping by indentation. keyed: after "key:"."""
    c = __load8(p)
    if c == QUOTE or c == APOSTROPHE:
        o = _quoted(s, p)
        o = _scalar(s, o, p, __load64(s + S_POS), c, True)
        if o != 0 and not _next(s, __load64(s + S_POS)):
            __c("Py_DecRef", o)
            return 0
    elif c == OPEN or c == BRACE:
        o = _flow_node(s, p)
        if o != 0 and not _next(s, __load64(s + S_POS)):
            __c("Py_DecRef", o)
            return 0
        return o
    elif c == 124 or c == 62:
        o = _block(s, p, ind)
    elif c == 38 or c == 33:
        return _prefixed(s, p, ind, keyed)
    elif c == 42:
        if __load64(s + S_FROM) != 0:
            return 0
        o = _alias(s, p)
        if o != 0 and not _next(s, __load64(s + S_POS)):
            __c("Py_DecRef", o)
            return 0
        return o
    else:
        if not _starts_plain(p):
            return 0
        e = _plain_end(p)
        if e == 0 or __load8(e) == COLON:
            return 0
        o = _plain(s, p, e, ind)
    if o != 0 and not _known(s, o):
        __c("Py_DecRef", o)
        return 0
    return o


def _dash(s: int) -> bool:
    p = __load64(s + S_POS)
    return __load8(p) == DASH and _gap(__load8(p + 1))


def _node(s: int, ind: int) -> int:
    """A node at the beginning of a line, or after "- ": it may be the first key of a mapping."""
    p = __load64(s + S_POS)
    col = __load64(s + S_COL)
    c = __load8(p)
    if c == DASH and _gap(__load8(p + 1)):
        return _list(s, col, False)
    if c == QUOTE or c == APOSTROPHE:
        o = _quoted(s, p)
        if o == 0:
            return 0
        q = __load64(s + S_POS)
        e = q
        while __load8(e) == SPACE:
            e += 1
        if __load8(e) == COLON:
            if __load64(s + S_MULTI) != 0 or not _gap(__load8(e + 1)) or e - p > 1000:
                __c("Py_DecRef", o)
                return 0
            __store64(s + S_POS, e)
            return _map(s, col, _scalar(s, o, p, q, c, False), p)
        o = _scalar(s, o, p, q, c, True)
        if not _next(s, q) or not _known(s, o):
            __c("Py_DecRef", o)
            return 0
        return o
    if c == OPEN or c == BRACE or c == 124 or c == 62 or c == 38 or c == 42 or c == 33 or not _starts_plain(p):
        return _inline(s, p, ind, False)
    e = _plain_end(p)
    if e == 0:
        return 0
    if __load8(e) == COLON:
        key = _key(s, p, e)
        if key == 0:
            return 0
        return _map(s, col, key, p)
    o = _plain(s, p, e, ind)
    if o != 0 and not _known(s, o):
        __c("Py_DecRef", o)
        return 0
    return o


def _key(s: int, p: int, e: int) -> int:
    """The key from p to the colon at e, without quotes."""
    t = _trim(p, e)
    if t == p or e - p > 1000:
        return 0
    __store64(s + S_POS, e)
    o = _resolve(s, p, t - p)
    if o == MERGE:
        return o
    return _scalar(s, o, p, t, 0, False)


def _map(s: int, col: int, key: int, start: int) -> int:
    """A mapping whose keys begin at column col. The first is at start; it is read, and S_POS is at its colon. Takes the key."""
    start = _begins(s, start)
    o = _collection(s, False, True)
    if not _begin(s, o):
        _drop(key)
        __c("Py_DecRef", o)
        return 0
    d = _items(s, o)
    merge = 0
    while True:
        p = __load64(s + S_POS) + 1
        q = p
        while __load8(q) == SPACE:
            q += 1
        c = __load8(q)
        if _ends(c) or c == HASH:
            v = 0
            if _next(s, p):
                c = __load64(s + S_COL)
                if c > col:
                    v = _node(s, col)
                elif c == col and _dash(s):
                    v = _list(s, col, True)
                else:
                    v = _nothing(s, p)
        else:
            v = _inline(s, q, col, True)
        if v == 0:
            _drop(key)
            break
        merge = _into(s, d, merge, key, v)
        if merge == -1:
            merge = 0
            break
        c = __load64(s + S_COL)
        if c < col:
            _end(s)
            if merge != 0 and not _merged(d, merge):
                __c("Py_DecRef", o)
                return 0
            return _ends_at(s, o, start, __load64(s + S_POS))
        if c > col:
            break
        p = __load64(s + S_POS)
        c = __load8(p)
        if c == QUOTE or c == APOSTROPHE:
            key = _quoted(s, p)
            if key == 0:
                break
            t = __load64(s + S_POS)
            e = t
            while __load8(e) == SPACE:
                e += 1
            if __load8(e) != COLON or not _gap(__load8(e + 1)) or __load64(s + S_MULTI) != 0 or e - p > 1000:
                __c("Py_DecRef", key)
                break
            __store64(s + S_POS, e)
            key = _scalar(s, key, p, t, c, False)
        else:
            if not _starts_plain(p):
                break
            e = _plain_end(p)
            if e == 0 or __load8(e) != COLON:
                break
            key = _key(s, p, e)
            if key == 0:
                break
    _end(s)
    _drop(merge)
    __c("Py_DecRef", o)
    return 0


def _list(s: int, col: int, under: bool) -> int:
    """A list whose dashes are at column col, the first at S_POS. under: it is the value of a key in the same column."""
    start = _begins(s, __load64(s + S_POS))
    o = _collection(s, False, False)
    if under:
        _under(s, o)
    if not _begin(s, o):
        __c("Py_DecRef", o)
        return 0
    l = _items(s, o)
    while True:
        p = __load64(s + S_POS) + 1
        q = p
        while __load8(q) == SPACE:
            q += 1
        c = __load8(q)
        v = 0
        if _ends(c) or c == HASH:
            if _next(s, p):
                if __load64(s + S_COL) > col:
                    v = _node(s, col)
                else:
                    v = _nothing(s, p)
        else:
            __store64(s + S_POS, q)
            __store64(s + S_COL, q - __load64(s + S_LINE))
            v = _node(s, col)
        if v == 0:
            break
        __c("PyList_Append", l, v)
        __c("Py_DecRef", v)
        c = __load64(s + S_COL)
        if c == col:
            if _dash(s):
                continue
            if not under:
                break
        elif c > col:
            break
        _end(s)
        return _ends_at(s, o, start, __load64(s + S_POS))
    _end(s)
    __c("Py_DecRef", o)
    return 0


# ---------------------------------------------------------------- the whole text

def _readable(p: int, n: int) -> bool:
    """Whether every character may be in a YAML text, and none is a line break other than \\n and \\r\\n."""
    at = 0
    while at < n:
        at += __c("pk_y_plain", p + at, n - at)
        stop = at + 16
        if stop > n:
            stop = n
        while at < stop:
            c = __load8(p + at)
            if c >= 127:
                d = __load8(p + at + 1)
                if c == 127 or c == 194 and d < 160:
                    return False
                if c == 226 and d == 128 and __load8(p + at + 2) | 1 == 169:            # U+2028, U+2029
                    return False
                if c == 239 and (d == 187 or d == 191) and __load8(p + at + 2) >= 190:  # U+FEFF, U+FFFE, U+FFFF
                    return False
            elif c < SPACE and c != LF and c != TAB:
                if c != CR or __load8(p + at + 1) != LF:
                    return False
            at += 1
    return True


def _document(s: int) -> int:
    """The document at S_POS; S_MORE is 1 if that is at --- or ..."""
    if __load64(s + S_MORE) != 0:
        p = __load64(s + S_POS)
        if __load8(p) != DASH:
            return 0
        __store64(s + S_MORE, 0)
        q = p + 3
        while __load8(q) == SPACE:
            q += 1
        if not _ends(__load8(q)) and __load8(q) != HASH:
            o = _inline(s, q, -1, False)
            if o != 0 and __load64(s + S_COL) != -1:
                __c("Py_DecRef", o)
                return 0
            return o
        if not _next(s, p + 3):
            return 0
        if __load64(s + S_COL) == -1:
            return _nothing(s, __load64(s + S_POS))
    o = _node(s, -1)
    if o != 0 and __load64(s + S_COL) != -1:
        __c("Py_DecRef", o)
        return 0
    return o


def _forget(s: int):
    """Between documents."""
    _drop(__load64(s + S_PEND))
    _drop(__load64(s + S_ANCHORS))
    _drop(__load64(s + S_TAG))
    _drop(__load64(s + S_FOUND))
    __store64(s + S_PEND, 0)
    __store64(s + S_ANCHORS, 0)
    __store64(s + S_TAG, 0)
    __store64(s + S_FOUND, 0)
    __store64(s + S_FROM, 0)


def _all(s: int, p: int) -> int:
    """A list of all documents, or 0."""
    l = __c("PyList_New", 0)
    if _line(s, p):
        while True:
            if __load64(s + S_COL) == -1:
                if __load64(s + S_MORE) == 0:
                    return l
                q = __load64(s + S_POS)
                if __load8(q) == DOT:                       # the end of a document, and only a comment after it
                    if __c("PyList_Size", l) == 0 or not _next(s, q + 3):
                        break
                    if __load64(s + S_COL) != -1:
                        break
                    continue
            o = _document(s)
            _forget(s)
            if o == 0:
                break
            __c("PyList_Append", l, o)
            __c("Py_DecRef", o)
    __c("Py_DecRef", l)
    return 0


def read(self: int, args: int, nargs: int) -> int:
    """(text, table, ask, empty): the documents of a text as a list, or NotImplemented. table: for every first byte of a
    scalar 0 if it is text, 1 if YAML's own rules hold for it, 2 if `ask` has to be asked. empty: what nothing stands for.
    With two more, (kinds, where), the documents are nodes: kinds as in S_KINDS, where for their marks; ask and empty then
    give tags."""
    size = __c("calloc", 1, S_ALL)
    s = size
    text = __load64(args)
    p = __c("PyUnicode_AsUTF8AndSize", text, s)
    o = 0
    if p == 0:
        __c("PyErr_Clear")
    else:
        n = __load64(s)
        __store64(s + S_ASCII, __c("PyUnicode_GetLength", text) == n)
        __store64(s + S_TABLE, __c("PyBytes_AsString", __load64(args + 8)))
        __store64(s + S_ASK, __load64(args + 16))
        __store64(s + S_EMPTY, __load64(args + 24))
        if nargs > 4:
            __store64(s + S_NODES, 1)
            __store64(s + S_KINDS, __load64(args + 32))
            __store64(s + S_TEXT, __load64(args + 40))
            __store64(s + S_BASE, p)
        elif n >= 3 and __load8(p) == 239 and __load8(p + 1) == 187 and __load8(p + 2) == 191:
            p += 3
            n -= 3
        if _readable(p, n):
            o = _all(s, p)
        _forget(s)
        __c("free", __load64(s + S_BUF))
    __c("free", s)
    if o == 0:
        return _new(__extern("_Py_NotImplementedStruct"))
    return o


# ================================================================ from objects to a text
#
# First the objects are looked through once, and a tape is made: a record for each, in the order they are written. That
# tells which come twice and get an anchor. Then the tape is written out.

# a record of the tape
N_KIND, N_WHAT, N_COUNT, N_ANCHOR, N_FLOW, N_TAG, RECORD = 0, 8, 16, 24, 32, 40, 48
K_TEXT, K_WORD, K_LIST, K_MAP, K_ALIAS, K_TUPLE, K_NODE = 1, 2, 3, 4, 5, 6, 7      # N_WHAT: str; str that needs no thought; -; -; record; -
# For K_WORD, N_COUNT is how long its tag would be, which counts for keys. K_NODE is a scalar that was a node: N_WHAT is its text, N_FLOW
# its style, and N_TAG its tag if that is not str. Lists and mappings that were nodes have an N_TAG if it is not their usual one.

# the state of one writing
W_TAPE, W_USED, W_TROOM, W_SEEN, W_SMASK, W_SUSED, W_KEEP, W_IDS, W_FLOWS, W_SORT, W_UNICODE, W_TABLE, W_ASK, W_WHEN, W_PYTHON = 0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112
W_OUT, W_LEN, W_ROOM, W_COL, W_BLANK, W_FRESH, W_INDENT, W_STEP, W_WIDTH, W_LEVEL, W_OPEN, W_DEEP, W_DATE, W_DATETIME, W_LESS, W_C, W_KINDS, W_TAGS, W_NODES, W_SHAPES = 128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 256, 264, 272, 280
W_PAIRS = 512           # (in front of it is room for a few numbers) the items of a small mapping while they are sorted
PAIRS = 24              # so many for each depth
W_ALL = 40960           # 512 + DEEPEST * PAIRS * 16, and some

A_FLOW, A_BLOCK, A_SINGLE, A_LINES, A_EMPTY, A_TEXT = 1, 2, 4, 8, 16, 32          # in which ways a text can be written, from _analyse
NONE = -1

C_ROOT, C_ITEM, C_VALUE, C_KEY = 0, 1, 2, 3


def _record(w: int, kind: int, what: int, count: int) -> int:
    """One more record. Gives its number."""
    i = __load64(w + W_USED)
    if i == __load64(w + W_TROOM):
        __store64(w + W_TROOM, i * 2 + 64)
        __store64(w + W_TAPE, __c("realloc", __load64(w + W_TAPE), (i * 2 + 64) * RECORD))
    r = __load64(w + W_TAPE) + i * RECORD
    __store64(r + N_KIND, kind)
    __store64(r + N_WHAT, what)
    __store64(r + N_COUNT, count)
    __store64(r + N_ANCHOR, 0)
    __store64(r + N_FLOW, 0)
    __store64(r + N_TAG, 0)
    __store64(w + W_USED, i + 1)
    return i


def _place(w: int, o: int) -> int:
    """Where in the table of objects that were met this one is, or would be: [object][its record]."""
    mask = __load64(w + W_SMASK)
    i = (o >> 4 ^ o >> 13) & mask
    while True:
        at = __load64(w + W_SEEN) + i * 16
        have = __load64(at)
        if have == 0 or have == o:
            return at
        i = i + 1 & mask


def _met(w: int, o: int) -> int:
    """The record of an object that was met before, or -1, and then the next record is its."""
    used = __load64(w + W_SUSED)
    mask = __load64(w + W_SMASK)
    if used * 2 >= mask:
        old = __load64(w + W_SEEN)
        __store64(w + W_SEEN, __c("calloc", (mask + 1) * 4, 16))
        __store64(w + W_SMASK, mask * 4 + 3)
        if old != 0:
            for i in range(mask + 1):
                if __load64(old + i * 16) != 0:
                    to = _place(w, __load64(old + i * 16))
                    __store64(to, __load64(old + i * 16))
                    __store64(to + 8, __load64(old + i * 16 + 8))
            __c("free", old)
    at = _place(w, o)
    if __load64(at) != 0:
        return __load64(at + 8)
    __store64(at, o)
    __store64(at + 8, __load64(w + W_USED))
    __store64(w + W_SUSED, used + 1)
    return NONE


def _again(w: int, i: int) -> bool:
    """One more time what record i is: it gets an anchor, if it has none."""
    r = __load64(w + W_TAPE) + i * RECORD
    if __load64(r + N_ANCHOR) == 0:
        __store64(w + W_IDS, __load64(w + W_IDS) + 1)
        __store64(r + N_ANCHOR, __load64(w + W_IDS))
    _record(w, K_ALIAS, i, 0)
    return True


def _kept(w: int, o: int) -> int:
    """An object that was made on the way: it lives until the text is done."""
    if o != 0:
        __c("PyList_Append", __load64(w + W_KEEP), o)
        __c("Py_DecRef", o)
    return o


def _look(w: int, o: int) -> bool:
    """Puts an object on the tape, with all that is in it. False: it is none of those we know."""
    t = __load64(o + 8)
    if t == __extern("PyUnicode_Type"):
        _record(w, K_TEXT, o, 0)
        return True
    if t == __extern("PyLong_Type"):
        text = _kept(w, __c("PyObject_Str", o))
        if text == 0:
            __c("PyErr_Clear")
            return False
        _record(w, K_WORD, text, 5)
        return True
    if t == __extern("PyFloat_Type"):
        return _look_float(w, o)
    if o == __extern("_Py_NoneStruct"):
        _record(w, K_WORD, __load64(ST + T_NULL), 6)
        return True
    if o == __extern("_Py_TrueStruct"):
        _record(w, K_WORD, __load64(ST + T_TRUE), 6)
        return True
    if o == __extern("_Py_FalseStruct"):
        _record(w, K_WORD, __load64(ST + T_FALSE), 6)
        return True
    if t == __extern("PyDict_Type"):
        return _look_dict(w, o)
    if t == __extern("PyList_Type") or t == __extern("PyTuple_Type"):
        return _look_list(w, o, t)
    if t == __load64(w + W_DATE) or t == __load64(w + W_DATETIME):
        i = _met(w, o)
        if i != NONE:
            return _again(w, i)
        text = __c("PyObject_CallOneArg", __load64(w + W_WHEN), o)
        if text == 0:
            __c("PyErr_Clear")
            return False
        _record(w, K_WORD, _kept(w, text), 11)
        return True
    return _look_object(w, o, t)


def _look_object(w: int, o: int, t: int) -> bool:
    """An object that is no more than its __dict__, under a tag with the name of its class. Python says for each class
    whether it is one of those, once for every text."""
    shapes = __load64(w + W_SHAPES)
    tag = __c("PyDict_GetItem", shapes, t)
    if tag == 0:
        tag = __c("PyObject_CallOneArg", __load64(w + W_TAGS), t)
        if tag == 0:
            __c("PyErr_Clear")
            return False
        __c("PyDict_SetItem", shapes, t, tag)
        __c("Py_DecRef", tag)
    i = _met(w, o)
    if i != NONE:
        return _again(w, i)
    d = _kept(w, __c("PyObject_GenericGetDict", o, 0))
    if d == 0:
        __c("PyErr_Clear")
        return False
    if __load64(d + 8) != __extern("PyDict_Type") or __c("PyDict_Contains", d, __load64(ST + T_NAMES + 48)) != 0 or __c("PyDict_Contains", d, __load64(ST + T_NAMES + 56)) != 0:
        return False
    return _look_pairs(w, d, tag)


def _part(o: int, name: int) -> int:
    """An attribute of a node, or 0. The node holds it."""
    v = __c("PyObject_GenericGetAttr", o, __load64(ST + T_NAMES + name * 8))
    if v == 0:
        __c("PyErr_Clear")
        return 0
    __c("Py_DecRef", v)
    return v


def _same(a: int, b: int) -> bool:
    return a == b or __c("PyUnicode_Compare", a, b) & 4294967295 == 0


def _look_node(w: int, o: int) -> bool:
    """The same for a tree of nodes. W_KINDS: (ScalarNode, SequenceNode, MappingNode, and the tags str, int, seq, map ...)."""
    kinds = __load64(w + W_KINDS)
    t = __load64(o + 8)
    i = _met(w, o)
    if i != NONE:
        return _again(w, i)
    tag = _part(o, 2)
    value = _part(o, 3)
    if tag == 0 or value == 0 or __load64(tag + 8) != __extern("PyUnicode_Type"):
        return False
    if t == __c("PyTuple_GetItem", kinds, 0):
        style = _part(o, 4)
        if style == 0 or __load64(value + 8) != __extern("PyUnicode_Type"):
            return False
        sign = 0
        if style != __extern("_Py_NoneStruct"):
            if __load64(style + 8) != __extern("PyUnicode_Type") or __c("PyUnicode_GetLength", style) > 1:
                return False
            sign = __load8(__c("PyUnicode_AsUTF8", style))
            if sign != 0 and sign != APOSTROPHE and sign != QUOTE and sign != 124 and sign != 62:
                return False
        i = _record(w, K_NODE, value, 0)
        r = __load64(w + W_TAPE) + i * RECORD
        __store64(r + N_FLOW, sign)
        if not _same(tag, __c("PyTuple_GetItem", kinds, 3)):
            __store64(r + N_TAG, tag)
        return True
    map = t == __c("PyTuple_GetItem", kinds, 2)
    if not map and t != __c("PyTuple_GetItem", kinds, 1) or __load64(value + 8) != __extern("PyList_Type"):
        return False
    flow = _part(o, 5)
    deep = __load64(w + W_DEEP)
    if flow == 0 or deep >= DEEPEST:
        return False
    __store64(w + W_DEEP, deep + 1)
    n = __c("PyList_Size", value)
    i = _record(w, K_LIST + map, o, n)
    r = __load64(w + W_TAPE) + i * RECORD
    __store64(r + N_FLOW, __c("PyObject_IsTrue", flow) & 1)
    if not _same(tag, __c("PyTuple_GetItem", kinds, 5 + map)):
        __store64(r + N_TAG, tag)
    for k in range(n):
        x = __c("PyList_GetItem", value, k)
        if map:
            if __load64(x + 8) != __extern("PyTuple_Type") or __c("PyTuple_Size", x) != 2:
                return False
            if not _look_node(w, __c("PyTuple_GetItem", x, 0)) or not _look_node(w, __c("PyTuple_GetItem", x, 1)):
                return False
        elif not _look_node(w, x):
            return False
    __store64(w + W_DEEP, deep)
    return True


def _tag_text(w: int, tag: int) -> int:
    """A tag as it is written, as a str that is kept: !!name, !name or !<...>. 0 if a character in it needs an escape."""
    p = __c("PyUnicode_AsUTF8", tag)
    if p == 0:
        __c("PyErr_Clear")
        return 0
    n = __c("strlen", p)
    if n == 0:
        return 0
    usual = __c("PyUnicode_AsUTF8", __c("PyTuple_GetItem", __load64(w + W_KINDS), 7))
    long = __c("strlen", usual)
    made = __c("malloc", n + 8)
    at = 0
    k = 0
    bang = False                            # whether a ! may be in the rest
    if n > long and __c("strncmp", p, usual, long) & 4294967295 == 0:
        __store8(made, 33)
        __store8(made + 1, 33)
        at = 2
        k = long
        bang = True
    elif __load8(p) == 33:
        __store8(made, 33)
        at = 1
        k = 1
    else:
        __store8(made, 33)
        __store8(made + 1, 60)
        at = 2
        bang = True
    closed = at == 2 and k == 0
    stops = __load64(ST + T_KINDS) + 768
    while k < n:
        c = __load8(p + k)
        if __load8(stops + c) == 0 and not (c == 33 and bang):
            __c("free", made)
            return 0
        __store8(made + at, c)
        at += 1
        k += 1
    if closed:
        __store8(made + at, 62)
        at += 1
    o = _kept(w, __c("PyUnicode_FromStringAndSize", made, at))
    __c("free", made)
    return o


def _found(w: int, o: int, tag: int, p: int, n: int) -> int:
    """Whether a reader finds the tag of a scalar by itself when it has no quotes. tag: 0 for str. -1 if asking went wrong."""
    if tag == 0:
        if n == 0:
            return 0
        return _is_text(w, o, p, n)
    if n > 0 and __load8(__load64(w + W_TABLE) + __load8(p)) == 1 and _same(tag, __c("PyTuple_GetItem", __load64(w + W_KINDS), 4)):
        digits = 0                          # a whole number, the plain way
        for i in range(n):
            c = __load8(p + i)
            digits += c >= ZERO and c <= 57
        if digits == n and (n == 1 or __load8(p) != ZERO):
            return 1
    got = __c("PyObject_CallOneArg", __load64(w + W_TAGS), o)
    if got == 0:
        __c("PyErr_Clear")
        return -1
    same = _same(got, tag)
    __c("Py_DecRef", got)
    return 1 if same else 0


def _look_float(w: int, o: int) -> bool:
    v = __call("PyFloat_AsDouble", 0, 1, o)
    if v != v or v > 1.7976931348623157e308 or v < -1.7976931348623157e308:
        text = __c("PyUnicode_FromString", _odd_float(v))
    else:
        text = __c("PyObject_Repr", o)
        if text != 0:
            p = __c("PyUnicode_AsUTF8", text)           # 1e+16 is written 1.0e+16, or it would be read as text
            n = __c("PyUnicode_GetLength", text)
            e = 0
            for i in range(n):
                c = __load8(p + i)
                if c == DOT:
                    e = 0
                    break
                if c == 101:
                    e = i
            if e > 0:
                made = __c("malloc", n + 8)
                __c("memcpy", made, p, e)
                __store8(made + e, DOT)
                __store8(made + e + 1, ZERO)
                __c("memcpy", made + e + 2, p + e, n - e)
                __c("Py_DecRef", text)
                text = __c("PyUnicode_FromStringAndSize", made, n + 2)
                __c("free", made)
    if text == 0:
        __c("PyErr_Clear")
        return False
    _record(w, K_WORD, _kept(w, text), 7)
    return True


def _odd_float(v: float) -> int:
    if v != v:
        return __cstr(".nan")
    if v > 0.0:
        return __cstr(".inf")
    return __cstr("-.inf")


def _bare(w: int, i: int) -> bool:
    """Whether what record i is may stand in a short list in brackets: a scalar."""
    r = __load64(w + W_TAPE) + i * RECORD
    if __load64(r) == K_ALIAS:
        r = __load64(w + W_TAPE) + __load64(r + N_WHAT) * RECORD
    return __load64(r) <= K_WORD


def _look_list(w: int, o: int, t: int) -> bool:
    kind = K_LIST
    if t == __extern("PyTuple_Type"):
        if __load64(w + W_PYTHON) != 0:
            kind = K_TUPLE
        n = __c("PyTuple_Size", o)
    else:
        n = __c("PyList_Size", o)
    if n != 0 or t != __extern("PyTuple_Type"):
        i = _met(w, o)
        if i != NONE:
            return _again(w, i)
    deep = __load64(w + W_DEEP)
    if deep >= DEEPEST:
        return False
    __store64(w + W_DEEP, deep + 1)
    i = _record(w, kind, o, n)
    bare = True
    for k in range(n):
        if kind == K_LIST and t != __extern("PyTuple_Type"):
            x = __c("PyList_GetItem", o, k)
        else:
            x = __c("PyTuple_GetItem", o, k)
        at = __load64(w + W_USED)
        if not _look(w, x):
            return False
        bare = bare and _bare(w, at)
    _flows(w, i, bare)
    __store64(w + W_DEEP, deep)
    return True


def _flows(w: int, i: int, bare: bool):
    how = __load64(w + W_FLOWS)
    if how == 2:
        how = 1 if bare else 0
    __store64(__load64(w + W_TAPE) + i * RECORD + N_FLOW, how)


def _look_dict(w: int, o: int) -> bool:
    i = _met(w, o)
    if i != NONE:
        return _again(w, i)
    return _look_pairs(w, o, 0)


def _look_pairs(w: int, o: int, tag: int) -> bool:
    """The items of a dict, and a record for what they are the items of."""
    n = __c("PyDict_Size", o)
    deep = __load64(w + W_DEEP)
    if deep >= DEEPEST:
        return False
    __store64(w + W_DEEP, deep + 1)
    i = _record(w, K_MAP, o, n)
    __store64(__load64(w + W_TAPE) + i * RECORD + N_TAG, tag)
    pairs = w + W_PAIRS + deep * PAIRS * 16
    sort = __load64(w + W_SORT) != 0 and n > 1
    texts = True
    place = w + W_PAIRS - 24                # [where PyDict_Next is][key][value]
    if sort:
        __store64(place, 0)
        while __c("PyDict_Next", o, place, place + 8, 0) != 0:
            if __load64(__load64(place + 8) + 8) != __extern("PyUnicode_Type"):
                texts = False
                if not _comparable(w, __load64(place + 8)):
                    return False
    items = 0
    if n <= PAIRS and (not sort or texts):
        __store64(place, 0)
        k = 0
        while __c("PyDict_Next", o, place, place + 8, place + 16) != 0:
            key = __load64(place + 8)
            at = k
            if sort:
                while at > 0 and _after(__load64(pairs + at * 16 - 16), key):
                    __store64(pairs + at * 16, __load64(pairs + at * 16 - 16))
                    __store64(pairs + at * 16 + 8, __load64(pairs + at * 16 - 8))
                    at -= 1
            __store64(pairs + at * 16, key)
            __store64(pairs + at * 16 + 8, __load64(place + 16))
            k += 1
    else:
        items = _kept(w, __c("PyDict_Items", o))
        if sort and __c("PyList_Sort", items) & 1 != 0:       # keys that cannot be compared: they stay in their order
            __c("PyErr_Clear")
            items = _kept(w, __c("PyDict_Items", o))
    bare = True
    for k in range(n):
        if items != 0:
            pair = __c("PyList_GetItem", items, k)
            key = __c("PyTuple_GetItem", pair, 0)
            value = __c("PyTuple_GetItem", pair, 1)
        else:
            key = __load64(pairs + k * 16)
            value = __load64(pairs + k * 16 + 8)
        at = __load64(w + W_USED)
        if not _look(w, key):
            return False
        bare = bare and _bare(w, at)
        at = __load64(w + W_USED)
        if not _look(w, value):
            return False
        bare = bare and _bare(w, at)
    _flows(w, i, bare)
    __store64(w + W_DEEP, deep)
    return True


def _after(a: int, b: int) -> bool:
    """Whether the text a comes after b. (C's int is 32 bits: a negative one has its highest bit.)"""
    got = __c("PyUnicode_Compare", a, b) & 4294967295
    return got != 0 and got < 2147483648


def _comparable(w: int, key: int) -> bool:
    """Whether comparing the key runs no code but Python's own. (Two keys of a mapping are never equal, so values are not compared;
    but a nan is equal to nothing, not even to itself.)"""
    t = __load64(key + 8)
    return (t == __extern("PyUnicode_Type") or t == __extern("PyLong_Type") or t == __extern("PyBool_Type") or key == __extern("_Py_NoneStruct")
            or t == __load64(w + W_DATE) or t == __load64(w + W_DATETIME))


# ---------------------------------------------------------------- writing

def _out(w: int, p: int, n: int):
    have = __load64(w + W_LEN)
    if have + n > __load64(w + W_ROOM):
        room = (have + n) * 2 + 1024
        __store64(w + W_OUT, __c("realloc", __load64(w + W_OUT), room))
        __store64(w + W_ROOM, room)
    to = __load64(w + W_OUT) + have
    if n <= 16:
        for i in range(n):
            __store8(to + i, __load8(p + i))
    else:
        __c("memcpy", to, p, n)
    __store64(w + W_LEN, have + n)


def _out1(w: int, c: int):
    have = __load64(w + W_LEN)
    if have + 1 > __load64(w + W_ROOM):
        _out(w, w, 0)
        __store64(w + W_ROOM, have * 2 + 1024)
        __store64(w + W_OUT, __c("realloc", __load64(w + W_OUT), have * 2 + 1024))
    __store8(__load64(w + W_OUT) + have, c)
    __store64(w + W_LEN, have + 1)


def _wide(p: int, n: int) -> int:
    """How many characters the n bytes of UTF-8 at p are."""
    k = 0
    for i in range(n):
        k += __load8(p + i) & 192 != 128
    return k


def _word(w: int, p: int, n: int):
    """Text of one line: the column moves on."""
    _out(w, p, n)
    __store64(w + W_COL, __load64(w + W_COL) + _wide(p, n))


def _sign(w: int, p: int, n: int, apart: bool, blank: bool, fresh: bool):
    """A sign or a name: a space in front of it if it has to stand apart. blank: what follows needs no space; fresh: the
    line may still begin something in a block."""
    col = __load64(w + W_COL) + n
    if apart and __load64(w + W_BLANK) == 0:
        _out1(w, SPACE)
        col += 1
    __store64(w + W_BLANK, blank)
    __store64(w + W_FRESH, __load64(w + W_FRESH) != 0 and fresh)
    __store64(w + W_OPEN, 0)
    __store64(w + W_COL, col)
    _out(w, p, n)


def _break(w: int):
    __store64(w + W_BLANK, 1)
    __store64(w + W_FRESH, 1)
    __store64(w + W_COL, 0)
    _out1(w, LF)


def _indent(w: int):
    """To the column of this block, in a new line if this one has something."""
    indent = __load64(w + W_INDENT)
    if indent < 0:
        indent = 0
    col = __load64(w + W_COL)
    if __load64(w + W_FRESH) == 0 or col > indent or col == indent and __load64(w + W_BLANK) == 0:
        _break(w)
        col = 0
    if col < indent:
        __store64(w + W_BLANK, 1)
        __store64(w + W_COL, indent)
        for i in range(indent - col):
            _out1(w, SPACE)


def _deeper(w: int, flow: bool) -> int:
    """One step further in. Gives where it was."""
    was = __load64(w + W_INDENT)
    step = __load64(w + W_STEP)
    if was != NONE:
        __store64(w + W_INDENT, was + step)
    elif flow:
        __store64(w + W_INDENT, step)
    else:
        __store64(w + W_INDENT, 0)
    return was


def _analyse(w: int, p: int, n: int) -> int:
    """In which ways the text can be written (A_...), or -1 if the long way has to see to it."""
    if n == 0:
        return A_EMPTY | A_SINGLE | A_BLOCK
    kinds = __load64(ST + T_KINDS)
    flow = False                            # signs that mean something in brackets
    block = False                           # and everywhere
    lines = False
    odd = False
    space_break = False
    break_space = False
    c = __load8(p)
    if _starting(c):
        flow = True
        block = True
    elif c == DASH or c == QUESTION or c == COLON:
        flow = c != DASH
        if n == 1 or _gap(__load8(p + 1)):
            flow = True
            block = True
    if n >= 3 and (c == DASH or c == DOT) and __load8(p + 1) == c and __load8(p + 2) == c:
        flow = True
        block = True
    before = 0
    for i in range(n):
        c = __load8(p + i)
        k = __load8(kinds + c)
        if k != 0:
            if k == 1:                      # , ? [ ] { }
                flow = True
            elif k == 2:                    # :
                flow = True
                if i + 1 == n or _gap(__load8(p + i + 1)):
                    block = True
            elif k == 3:                    # #
                if i > 0 and _gap(before):
                    flow = True
                    block = True
            elif k == 4:                    # a line break
                lines = True
                if before == SPACE:
                    space_break = True
            elif k == 5:                    # a space
                if before == LF:
                    break_space = True
            elif k == 6:                    # what cannot be seen
                odd = True
            elif k == 7:                    # the beginning of a character beyond ASCII
                d = __load8(p + i + 1)
                if c == 194 and d == 133 or c == 226 and d == 128 and __load8(p + i + 2) | 1 == 169:
                    return -1               # other line breaks
                if __load64(w + W_UNICODE) == 0 or c >= 240 and __load64(w + W_C) != 0:
                    odd = True
                elif c == 194 and d < 160 or c == 239 and (d == 187 or d == 191) and __load8(p + i + 2) >= 190:
                    if d != 187 or __load8(p + i + 2) == 191:
                        odd = True
                elif c == 244 and d == 143 and __load8(p + i + 2) == 191 and __load8(p + i + 3) == 191:
                    odd = True
        before = c
    how = 0
    c = __load8(p)
    edge = c == SPACE or c == LF or before == SPACE or before == LF
    if odd or space_break:
        if lines:
            return A_LINES
        return 0
    if lines:
        how = A_LINES
    elif not edge:
        if not flow:
            how = A_FLOW
        if not block:
            how |= A_BLOCK
    if not break_space:
        how |= A_SINGLE
    if before != SPACE:
        how |= A_TEXT
    return how


def _starting(c: int) -> bool:
    """Whether a text that begins so needs quotes everywhere."""
    return __load8(__load64(ST + T_KINDS) + 256 + c) != 0


def _is_text(w: int, o: int, p: int, n: int) -> int:
    """Whether a reader would take these characters for text. -1 if asking went wrong."""
    how = __load8(__load64(w + W_TABLE) + __load8(p))
    if how == 0:
        return 1
    if how == 1:
        c = __load8(p)
        if c >= PLUS and c <= 57:
            words = __load64(ST + T_WORDS)
            digits = 0
            dots = 0
            for i in range(n):
                c = __load8(p + i)
                if __load8(words + c) == 0:
                    return 1
                digits += c >= ZERO and c <= 57
                dots += c == DOT
            if dots > 1:
                return 1
            if digits == n and (n == 1 or __load8(p) != ZERO):
                return 0
        else:
            if n > 5:
                return 1
            v = 0
            for i in range(n):
                v |= __load8(p + i) << i * 8
            return 0 if _known_word(v) else 1
    got = __c("PyObject_CallOneArg", __load64(w + W_ASK), o)
    if got == 0:
        __c("PyErr_Clear")
        return -1
    __c("Py_DecRef", got)
    return 1 if got == __extern("_Py_TrueStruct") else 0


def _known_word(w: int) -> bool:
    """Whether a short text (its bytes as a number) means something else than itself."""
    return (w == 7562617 or w == 7562585 or w == 5457241 or w == 28526 or w == 28494 or w == 20302 or w == 1702195828 or w == 1702195796 or w == 1163219540 or w == 435728179558 or w == 435728179526 or w == 297750249798 or w == 28271 or w == 28239 or w == 20047 or w == 6710895 or w == 6710863 or w == 4605519 or w == 1819047278 or w == 1819047246 or w == 1280070990 or w == 126 or w == 15420 or w == 61)


def _write_plain(w: int, p: int, n: int, split: bool):
    if __load64(w + W_BLANK) == 0:
        _out1(w, SPACE)
        __store64(w + W_COL, __load64(w + W_COL) + 1)
    __store64(w + W_BLANK, 0)
    __store64(w + W_FRESH, 0)
    width = __load64(w + W_WIDTH)
    if not split or __load64(w + W_COL) + n <= width:       # (bytes are at least as many as characters)
        _word(w, p, n)
        return
    q = 0
    while q < n:
        e = q
        while e < n and __load8(p + e) != SPACE:
            e += 1
        _word(w, p + q, e - q)
        q = e
        while e < n and __load8(p + e) == SPACE:
            e += 1
        if e == q + 1 and __load64(w + W_COL) > width:      # one space in a line that is full: the text goes on in the next
            _indent(w)
            __store64(w + W_BLANK, 0)
            __store64(w + W_FRESH, 0)
        else:
            _word(w, p + q, e - q)
        q = e


def _write_single(w: int, p: int, n: int, split: bool):
    _sign(w, __cstr("'"), 1, True, False, False)
    width = __load64(w + W_WIDTH)
    q = 0
    while q < n:
        c = __load8(p + q)
        e = q
        if c == SPACE:
            while e < n and __load8(p + e) == SPACE:
                e += 1
            if e == q + 1 and __load64(w + W_COL) > width and split and q > 0 and e < n:
                _indent(w)
            else:
                _word(w, p + q, e - q)
        elif c == LF:
            while e < n and __load8(p + e) == LF:
                e += 1
            for i in range(e - q + 1):                      # one break would be read as a space
                _break(w)
            _indent(w)
        elif c == APOSTROPHE:
            e += 1
            _word(w, __cstr("''"), 2)
        else:
            while e < n and c != SPACE and c != LF and c != APOSTROPHE:
                e += 1
                c = __load8(p + e)
            _word(w, p + q, e - q)
        q = e
    _sign(w, __cstr("'"), 1, False, False, False)


def _write_escaped(w: int, p: int, size: int):
    """One character as \\n, \\x07, \\u263A ..."""
    c = __load8(p)
    _out1(w, BACKSLASH)
    if size == 2:
        c = (c & 31) << 6 | __load8(p + 1) & 63
    elif size == 3:
        c = (c & 15) << 12 | (__load8(p + 1) & 63) << 6 | __load8(p + 2) & 63
    elif size == 4:
        c = (c & 7) << 18 | (__load8(p + 1) & 63) << 12 | (__load8(p + 2) & 63) << 6 | __load8(p + 3) & 63
    short = 0
    if c < 128:
        short = __load8(__load64(ST + T_KINDS) + 512 + c)
    elif c == 160:
        short = 95
    if short != 0:
        _out1(w, short)
        __store64(w + W_COL, __load64(w + W_COL) + 2)
        return
    digits = 2
    sign = 120
    if c > 65535:
        digits = 8
        sign = 85
    elif c > 255:
        digits = 4
        sign = 117
    _out1(w, sign)
    for i in range(digits):
        _out1(w, __load8(__cstr("0123456789ABCDEF") + (c >> (digits - 1 - i) * 4 & 15)))
    __store64(w + W_COL, __load64(w + W_COL) + 2 + digits)


def _write_double(w: int, p: int, n: int, split: bool):
    _sign(w, __cstr('"'), 1, True, False, False)
    width = __load64(w + W_WIDTH)
    unicode = __load64(w + W_UNICODE) != 0
    start = 0                               # from here on nothing is written yet
    waiting = 0                             # so many characters
    last = n                                # where the last character begins
    while last > 0:
        last -= 1
        if __load8(p + last) & 192 != 128:
            break
    q = 0
    while q < n:
        c = __load8(p + q)
        size = 1
        if c >= 240:
            size = 4
        elif c >= 224:
            size = 3
        elif c >= 192:
            size = 2
        fine = c >= SPACE and c < 127 and c != QUOTE and c != BACKSLASH
        if c >= 128 and unicode and size < 4:
            fine = c != 194 or __load8(p + q + 1) > 160 or __load8(p + q + 1) == 160
            if c == 239 and (__load8(p + q + 1) == 187 and __load8(p + q + 2) == 191 or __load8(p + q + 1) == 191 and __load8(p + q + 2) >= 190):
                fine = False
        if not fine:
            _word(w, p + start, q - start)
            _write_escaped(w, p + q, size)
            start = q + size
            waiting = 0
        if q > 0 and q < last and (c == SPACE or start >= q) and split and __load64(w + W_COL) + (waiting if start <= q else -1) > width:
            if start < q:
                _word(w, p + start, q - start)
                start = q
            _word(w, __cstr("\\"), 1)
            waiting = 0
            _indent(w)
            __store64(w + W_BLANK, 0)
            __store64(w + W_FRESH, 0)
            if __load8(p + start) == SPACE:
                _word(w, __cstr("\\"), 1)
        if fine:
            waiting += 1
        q += size
    _word(w, p + start, n - start)
    _sign(w, __cstr('"'), 1, False, False, False)


def _write_double_c(w: int, p: int, n: int, split: bool):
    """The same as libyaml does it: lines are broken at single spaces only."""
    _sign(w, __cstr('"'), 1, True, False, False)
    width = __load64(w + W_WIDTH)
    unicode = __load64(w + W_UNICODE) != 0
    spaces = False
    q = 0
    while q < n:
        c = __load8(p + q)
        size = 1
        if c == SPACE:
            if split and not spaces and __load64(w + W_COL) > width and q > 0 and q < n - 1:
                _indent(w)
                if __load8(p + q + 1) == SPACE:
                    _word(w, __cstr("\\"), 1)
            else:
                _word(w, p + q, 1)
        else:
            if c >= 240:
                size = 4
            elif c >= 224:
                size = 3
            elif c >= 192:
                size = 2
            fine = c < 127 and c > SPACE and c != QUOTE and c != BACKSLASH
            if c >= 128 and unicode and size < 4:
                fine = c != 194 or __load8(p + q + 1) > 160
                if c == 239 and (__load8(p + q + 1) == 187 and __load8(p + q + 2) == 191 or __load8(p + q + 1) == 191 and __load8(p + q + 2) >= 190):
                    fine = False
            if fine:
                _word(w, p + q, size)
            else:
                _write_escaped(w, p + q, size)
        spaces = c == SPACE
        q += size
    _sign(w, __cstr('"'), 1, False, False, False)


def _write_text(w: int, p: int, n: int, sign: int):
    """After a | or >, by lines."""
    at = w + W_PAIRS - 64
    __store8(at, sign)
    k = 1
    c = __load8(p)
    last = __load8(p + n - 1)
    if c == SPACE or c == LF:               # hints: the indentation, if it cannot be seen; what becomes of the breaks at the end
        __store8(at + k, ZERO + __load64(w + W_STEP))
        k += 1
    more = last == LF and (n == 1 or __load8(p + n - 2) == LF)
    if last != LF or more:
        __store8(at + k, DASH if last != LF else PLUS)
        k += 1
    _sign(w, at, k, True, False, False)
    if more:
        __store64(w + W_OPEN, 1)
    _break(w)
    if sign == 124:
        q = 0
        while q < n:
            if __load8(p + q) == LF:
                _break(w)
                q += 1
                continue
            e = q
            while e < n and __load8(p + e) != LF:
                e += 1
            _indent(w)
            _out(w, p + q, e - q)
            q = e
            if q < n:
                _break(w)
                q += 1
        if last != LF:
            _break(w)
        return
    width = __load64(w + W_WIDTH)
    blank = True                            # whether the line began with a space: its break is kept as it is
    q = 0
    first = c != LF
    while q < n or first:
        c = LF if first else __load8(p + q)
        e = q
        if c == LF:
            while e < n and __load8(p + e) == LF:
                e += 1
            if not first and not blank and e < n and __load8(p + e) != SPACE:
                _break(w)
            blank = e < n and __load8(p + e) == SPACE
            for i in range(e - q):
                _break(w)
            if e < n:
                _indent(w)
            first = False
        elif c == SPACE:
            while e < n and __load8(p + e) == SPACE:
                e += 1
            if e == q + 1 and __load64(w + W_COL) > width:
                _indent(w)
            else:
                _word(w, p + q, e - q)
        else:
            while e < n and c != SPACE and c != LF:
                e += 1
                c = __load8(p + e)
            _word(w, p + q, e - q)
            if e == n:
                _break(w)
        q = e


def _write_node(w: int, r: int, role: int) -> bool:
    """A scalar that was a node, in its style if that can be."""
    o = __load64(r + N_WHAT)
    tag = __load64(r + N_TAG)
    style = __load64(r + N_FLOW)
    p = __c("PyUnicode_AsUTF8AndSize", o, w + W_PAIRS - 32)
    if p == 0:
        __c("PyErr_Clear")
        return False
    n = __load64(w + W_PAIRS - 32)
    how = _analyse(w, p, n)
    if how < 0:
        return False
    found = _found(w, o, tag, p, n)
    if found < 0:
        return False
    level = __load64(w + W_LEVEL) != 0
    key = role == C_KEY
    lines = how & A_LINES != 0
    sign = QUOTE
    if style != QUOTE:
        wanted = A_FLOW if level else A_BLOCK
        if style == 0 and (found == 1 or tag != 0 and __load64(w + W_C) != 0) and not (key and (n == 0 or lines)) and how & wanted != 0:
            sign = 0
        elif (style == 124 or style == 62) and not level and not key and how & A_TEXT != 0 and n > 0:
            sign = style
        elif (style == 0 or style == APOSTROPHE) and how & A_SINGLE != 0 and not (key and lines):
            sign = APOSTROPHE
    if tag != 0 and not (sign == 0 and found == 1):
        if found == 1 and __load64(w + W_C) != 0:
            _sign(w, __cstr("!"), 1, True, False, False)
        else:
            text = _tag_text(w, tag)
            if text == 0:
                return False
            _sign(w, __c("PyUnicode_AsUTF8", text), __c("PyUnicode_GetLength", text), True, False, False)
    was = _deeper(w, True)
    if sign == 0:
        if role == C_ROOT:
            __store64(w + W_OPEN, 1 - __load64(w + W_C))
        if n > 0:
            _write_plain(w, p, n, not key)
    elif sign == APOSTROPHE:
        _write_single(w, p, n, not key)
    elif sign != QUOTE:
        _write_text(w, p, n, sign)
    elif __load64(w + W_C) != 0:
        _write_double_c(w, p, n, not key)
    else:
        _write_double(w, p, n, not key)
    __store64(w + W_INDENT, was)
    return True


def _write_id(w: int, sign: int, id: int):
    """&id001 or *id001."""
    at = w + W_PAIRS - 64
    __store8(at + 31, 0)
    k = 31
    v = id
    while v > 0 or k > 28:
        k -= 1
        __store8(at + k, ZERO + v % 10)
        v = v // 10
    __store8(at + k - 1, 100)
    __store8(at + k - 2, 105)
    __store8(at + k - 3, sign)
    _sign(w, at + k - 3, 31 - k + 3, True, False, False)


def _id_length(id: int) -> int:
    n = 5
    while id > 999:
        n += 1
        id = id // 10
    return n


def _simple(w: int, i: int) -> int:
    """Whether what record i is can be a key in front of ": ". -1: the long way."""
    r = __load64(w + W_TAPE) + i * RECORD
    kind = __load64(r)
    n = 0
    if kind == K_ALIAS:
        return 1
    if __load64(r + N_ANCHOR) != 0:
        n = _id_length(__load64(r + N_ANCHOR))
    if kind == K_TEXT or kind == K_NODE:
        o = __load64(r + N_WHAT)
        tag = 5
        if kind == K_NODE and __load64(r + N_TAG) != 0:
            text = _tag_text(w, __load64(r + N_TAG))
            if text == 0:
                return -1
            tag = __c("PyUnicode_GetLength", text)
            if __load64(w + W_C) != 0:
                q = __c("PyUnicode_AsUTF8", o)
                if q == 0:
                    __c("PyErr_Clear")
                    return -1
                got = _found(w, o, __load64(r + N_TAG), q, __c("strlen", q))
                if got < 0:
                    return -1
                n += 0 if got == 1 else tag
        n += tag + __c("PyUnicode_GetLength", o)
        if n >= 128 and __load64(w + W_C) == 0:
            return 0
        p = __c("PyUnicode_AsUTF8AndSize", o, w + W_PAIRS - 32)
        if p == 0:
            __c("PyErr_Clear")
            return -1
        size = __load64(w + W_PAIRS - 32)
        if __load64(w + W_C) != 0:          # libyaml counts bytes, and no tag
            if size + n - tag - __c("PyUnicode_GetLength", o) > 128:
                return 0
            size = __load64(w + W_PAIRS - 32)
        elif size == 0:
            return 0
        for k in range(size):
            if __load8(p + k) == LF:
                return 0
        return 1
    if kind == K_WORD:
        return 1
    if __load64(r + N_COUNT) != 0:
        return 0
    if __load64(r + N_TAG) != 0:            # [] and {} are, if their tag is not too long
        text = _tag_text(w, __load64(r + N_TAG))
        if text == 0:
            return -1
        n += __c("PyUnicode_GetLength", text)
    return 1 if n < 120 else -1


def _write(w: int, i: int, role: int) -> int:
    """Writes what record i is. Gives the number of the record after it, or -1 for the long way."""
    r = __load64(w + W_TAPE) + i * RECORD
    kind = __load64(r)
    if kind == K_ALIAS:
        _write_id(w, 42, __load64(__load64(w + W_TAPE) + __load64(r + N_WHAT) * RECORD + N_ANCHOR))
        return i + 1
    if __load64(r + N_ANCHOR) != 0:
        _write_id(w, 38, __load64(r + N_ANCHOR))
    if kind == K_NODE:
        return i + 1 if _write_node(w, r, role) else -1
    if kind <= K_WORD:
        o = __load64(r + N_WHAT)
        p = __c("PyUnicode_AsUTF8AndSize", o, w + W_PAIRS - 32)
        if p == 0:                          # half of a pair: no such character
            __c("PyErr_Clear")
            return -1
        n = __load64(w + W_PAIRS - 32)
        plain = kind == K_WORD
        how = 0
        if not plain:
            how = _analyse(w, p, n)
            if how < 0:
                return -1
            wanted = A_FLOW if __load64(w + W_LEVEL) != 0 else A_BLOCK
            if how & wanted != 0 and n > 0:
                text = _is_text(w, o, p, n)
                if text < 0:
                    return -1
                plain = text == 1
        elif __load64(r + N_COUNT) == 11 and n > 10 and __load64(w + W_LEVEL) != 0:     # a time in brackets: it has colons
            if __load64(w + W_C) != 0:
                _sign(w, __cstr("!"), 1, True, False, False)
            else:
                _sign(w, __cstr("!!timestamp"), 11, True, False, False)
            plain = False
            how = A_SINGLE
        was = _deeper(w, True)
        if plain:
            if role == C_ROOT:
                __store64(w + W_OPEN, 1 - __load64(w + W_C))
            _write_plain(w, p, n, role != C_KEY)
        elif how & A_SINGLE != 0 and (role != C_KEY or how & A_LINES == 0):
            _write_single(w, p, n, role != C_KEY)
        elif __load64(w + W_C) != 0:
            _write_double_c(w, p, n, role != C_KEY)
        else:
            _write_double(w, p, n, role != C_KEY)
        __store64(w + W_INDENT, was)
        return i + 1
    if kind == K_TUPLE:
        _sign(w, __cstr("!!python/tuple"), 14, True, False, False)
    elif __load64(r + N_TAG) != 0:
        text = _tag_text(w, __load64(r + N_TAG))
        if text == 0:
            return -1
        _sign(w, __c("PyUnicode_AsUTF8", text), __c("PyUnicode_GetLength", text), True, False, False)
    n = __load64(r + N_COUNT)
    flow = __load64(w + W_LEVEL) != 0 or __load64(r + N_FLOW) != 0 or n == 0
    if kind == K_MAP:
        if flow:
            return _write_flow_map(w, i + 1, n)
        return _write_map(w, i + 1, n)
    if flow:
        return _write_flow_list(w, i + 1, n)
    return _write_list(w, i + 1, n, role)


def _write_list(w: int, i: int, n: int, role: int) -> int:
    was = __load64(w + W_INDENT)
    if not (role == C_VALUE and __load64(w + W_FRESH) == 0 and __load64(w + W_LESS) != 0):      # the dashes of a key's list are under the key
        _deeper(w, False)
    for k in range(n):
        _indent(w)
        _sign(w, __cstr("-"), 1, True, False, True)
        i = _write(w, i, C_ITEM)
        if i < 0:
            return i
    __store64(w + W_INDENT, was)
    return i


def _write_map(w: int, i: int, n: int) -> int:
    was = _deeper(w, False)
    for k in range(n):
        _indent(w)
        simple = _simple(w, i)
        if simple < 0:
            return -1
        if simple != 0:
            alias = __load64(__load64(w + W_TAPE) + i * RECORD) == K_ALIAS
            i = _write(w, i, C_KEY)
            if i < 0:
                return i
            if alias and __load64(w + W_C) != 0:            # *id001 : value
                _word(w, __cstr(" "), 1)
            _sign(w, __cstr(":"), 1, False, False, False)
        else:
            _sign(w, __cstr("?"), 1, True, False, True)
            i = _write(w, i, C_VALUE)
            if i < 0:
                return i
            _indent(w)
            _sign(w, __cstr(":"), 1, True, False, True)
        i = _write(w, i, C_VALUE)
        if i < 0:
            return i
    __store64(w + W_INDENT, was)
    return i


def _write_flow_list(w: int, i: int, n: int) -> int:
    _sign(w, __cstr("["), 1, True, True, False)
    __store64(w + W_LEVEL, __load64(w + W_LEVEL) + 1)
    was = _deeper(w, True)
    for k in range(n):
        if k > 0:
            _sign(w, __cstr(","), 1, False, False, False)
        if __load64(w + W_COL) > __load64(w + W_WIDTH):
            _indent(w)
        i = _write(w, i, C_ITEM)
        if i < 0:
            return i
    __store64(w + W_INDENT, was)
    __store64(w + W_LEVEL, __load64(w + W_LEVEL) - 1)
    _sign(w, __cstr("]"), 1, False, False, False)
    return i


def _write_flow_map(w: int, i: int, n: int) -> int:
    _sign(w, __cstr("{"), 1, True, True, False)
    __store64(w + W_LEVEL, __load64(w + W_LEVEL) + 1)
    was = _deeper(w, True)
    for k in range(n):
        if k > 0:
            _sign(w, __cstr(","), 1, False, False, False)
        if __load64(w + W_COL) > __load64(w + W_WIDTH):
            _indent(w)
        simple = _simple(w, i)
        if simple < 0:
            return -1
        if simple != 0:
            alias = __load64(__load64(w + W_TAPE) + i * RECORD) == K_ALIAS
            i = _write(w, i, C_KEY)
            if i < 0:
                return i
            if alias and __load64(w + W_C) != 0:            # *id001 : value
                _word(w, __cstr(" "), 1)
            _sign(w, __cstr(":"), 1, False, False, False)
        else:
            _sign(w, __cstr("?"), 1, True, False, False)
            i = _write(w, i, C_VALUE)
            if i < 0:
                return i
            if __load64(w + W_COL) > __load64(w + W_WIDTH):
                _indent(w)
            _sign(w, __cstr(":"), 1, True, False, False)
        i = _write(w, i, C_VALUE)
        if i < 0:
            return i
    __store64(w + W_INDENT, was)
    __store64(w + W_LEVEL, __load64(w + W_LEVEL) - 1)
    _sign(w, __cstr("}"), 1, False, False, False)
    return i


def _whole(w: int, documents: int, start: bool, end: bool) -> bool:
    for k in range(__c("PySequence_Size", documents)):
        o = __c("PySequence_GetItem", documents, k)
        __store64(w + W_USED, 0)
        __store64(w + W_IDS, 0)
        __store64(w + W_SUSED, 0)
        if __load64(w + W_SEEN) != 0:
            __c("bzero", __load64(w + W_SEEN), (__load64(w + W_SMASK) + 1) * 16)
        if __load64(w + W_NODES) != 0:
            fine = _look_node(w, o)
        else:
            fine = _look(w, o)
        __c("Py_DecRef", o)
        if not fine:
            return False
        if k > 0 or start:
            _indent(w)
            _sign(w, __cstr("---"), 3, True, False, False)
        if _write(w, 0, C_ROOT) < 0:
            return False
        _indent(w)
        if end:
            _sign(w, __cstr("..."), 3, True, False, False)
            _indent(w)
    if __load64(w + W_OPEN) != 0 and __load64(w + W_NODES) == 0:
        _sign(w, __cstr("..."), 3, True, False, False)
        _indent(w)
    return True


def write(self: int, args: int, nargs: int) -> int:
    """(documents, table, ask, when, (date, datetime), flow, sort, unicode, python, step, width, less, start, end, c, kinds, tag, nodes): the text, or
    NotImplemented. ask(str): whether a reader takes it for text; when(date): how it is written; flow: 0 blocks, 1 brackets, 2 brackets
    for what holds only scalars; python: tuples get their tag; less: dashes stand under the key they belong to; c: as libyaml does it;
    kinds: as in S_KINDS; tag(class): the tag for objects that are no more than their __dict__, an error for all others. nodes: not 0 if the
    documents are nodes; then tag(str) is that of a text without quotes, and the result is (text, whether a ... is missing at the end)."""
    w = __c("calloc", 1, W_ALL)
    __store64(w + W_KEEP, __c("PyList_New", 0))
    __store64(w + W_SMASK, 15)
    __store64(w + W_TABLE, __c("PyBytes_AsString", __load64(args + 8)))
    __store64(w + W_ASK, __load64(args + 16))
    __store64(w + W_WHEN, __load64(args + 24))
    __store64(w + W_DATE, __c("PyTuple_GetItem", __load64(args + 32), 0))
    __store64(w + W_DATETIME, __c("PyTuple_GetItem", __load64(args + 32), 1))
    __store64(w + W_FLOWS, __c("PyLong_AsLongLong", __load64(args + 40)))
    __store64(w + W_SORT, __c("PyLong_AsLongLong", __load64(args + 48)))
    __store64(w + W_UNICODE, __c("PyLong_AsLongLong", __load64(args + 56)))
    __store64(w + W_PYTHON, __c("PyLong_AsLongLong", __load64(args + 64)))
    __store64(w + W_STEP, __c("PyLong_AsLongLong", __load64(args + 72)))
    __store64(w + W_WIDTH, __c("PyLong_AsLongLong", __load64(args + 80)))
    __store64(w + W_LESS, __c("PyLong_AsLongLong", __load64(args + 88)))
    __store64(w + W_C, __c("PyLong_AsLongLong", __load64(args + 112)))
    __store64(w + W_KINDS, __load64(args + 120))
    __store64(w + W_TAGS, __load64(args + 128))
    __store64(w + W_NODES, __c("PyLong_AsLongLong", __load64(args + 136)))
    __store64(w + W_SHAPES, __c("PyDict_New"))
    __store64(w + W_SEEN, __c("calloc", 16, 16))
    __store64(w + W_BLANK, 1)
    __store64(w + W_FRESH, 1)
    __store64(w + W_INDENT, NONE)
    o = 0
    if _whole(w, __load64(args), __c("PyLong_AsLongLong", __load64(args + 96)) != 0, __c("PyLong_AsLongLong", __load64(args + 104)) != 0):
        o = __c("PyUnicode_FromStringAndSize", __load64(w + W_OUT), __load64(w + W_LEN))
        if o == 0:
            __c("PyErr_Clear")
        elif __load64(w + W_NODES) != 0:
            both = __c("PyTuple_New", 2)
            __c("PyTuple_SetItem", both, 0, o)
            __c("PyTuple_SetItem", both, 1, __c("PyBool_FromLong", __load64(w + W_OPEN)))
            o = both
    __c("Py_DecRef", __load64(w + W_KEEP))
    __c("Py_DecRef", __load64(w + W_SHAPES))
    __c("free", __load64(w + W_TAPE))
    __c("free", __load64(w + W_SEEN))
    __c("free", __load64(w + W_OUT))
    __c("free", w)
    if o == 0:
        return _new(__extern("_Py_NotImplementedStruct"))
    return o


def _method(name: int, f: int) -> int:
    ml = __c("calloc", 1, 32)
    __store64(ml, name)
    __store64(ml + 8, f)
    __store32(ml + 16, 128)                                 # METH_FASTCALL
    return __c("PyCFunction_NewEx", ml, 0, 0)


def begin(stops: int, words: int, kinds: int, ascii: int, names: int) -> int:
    """Called once. stops: for every byte, 1 if it may stop a scalar in a block, 2 in brackets, 4 if none begins with it;
    words: 1 for what numbers, dates and times are made of; kinds: for writing, what a byte is (see _analyse), whether a text that
    begins with it needs quotes, its short escape, and whether it can be in a tag; ascii: a str, to see where its characters are; names: those of the attributes of marks and nodes. Gives read() and write()."""
    global ST
    st = __c("calloc", 1, 256)
    __store64(st + T_MEMO, __c("calloc", MEMO, 32))
    own = __c("malloc", 1536)
    __c("memcpy", own, stops, 256)
    __c("memcpy", own + 256, words, 256)
    __c("memcpy", own + 512, kinds, 1024)
    __store64(st + T_STOPS, own)
    __store64(st + T_WORDS, own + 256)
    __store64(st + T_KINDS, own + 512)
    __store64(st + T_DATA, __c("PyUnicode_AsUTF8", ascii) - ascii)
    __store64(st + T_NULL, __c("PyUnicode_InternFromString", __cstr("null")))
    __store64(st + T_TRUE, __c("PyUnicode_InternFromString", __cstr("true")))
    __store64(st + T_FALSE, __c("PyUnicode_InternFromString", __cstr("false")))
    for i in range(8):
        __store64(st + T_NAMES + i * 8, _new(__c("PyTuple_GetItem", names, i)))
    ST = st
    both = __c("PyTuple_New", 2)
    __c("PyTuple_SetItem", both, 0, _method(__cstr("read"), __fn("read")))
    __c("PyTuple_SetItem", both, 1, _method(__cstr("write"), __fn("write")))
    return both
