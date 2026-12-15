"""Methods, compiled when they are first called on an object.

    class Swarm:
        def __init__(self, positions, speeds):
            self.positions = positions      # lists, numbers, NumPy arrays
            self.speeds = speeds
            self.best = 0.0

        def run(self, steps):               # a method with a loop in it
            for _ in range(steps):
                self.move()
            return self.best

An object lives in Python, and compiled code cannot reach into it. So when
`swarm.run(1000)` is called in a boosted program, Party takes what the method
uses of the object out of it (its numbers and strings, its lists of those,
its NumPy arrays), runs the compiled method on that, and puts what changed
back when the call has ended well. The compiled code works on copies: when
it raises, the object is as it was and the Python method runs.

The method is rewritten for that into a function, and every method of the
class that it calls into another, which share what was taken out of the
object:

    def Swarm__run__0(self_0f: list[float], self__positions: list[float], self__speeds: list[float], steps):
        for _ in range(steps):
            Swarm__move__0(self_0f, self__positions, self__speeds)
        return self_0f[0]

`self.best` is item 0 of a list of the object's floats; its ints, bools and
strings travel the same way, and each list or array on its own. From there on
it is a function like any other that Party picks by itself: the same rules
(auto.py), and for arrays the same rewriting (arrays.py), which is also what
compiles it, at the first call, for the kinds of value the object holds then.

What a method may do with the object: read and set the attributes it has,
change its lists and arrays in place, call its other methods. What leaves the
method to CPython: giving the object a new attribute or an attribute a new
list, handing the object itself or one of its lists to anything else,
attributes that are objects, dicts or empty lists, properties, `__slots__`,
a subclass.
"""
import ast
import copy
import os
import sys
import threading
import time

from . import arrays, auto
from .arrays import Refused
from .ir import MOST_PARAMS

PACKS = (("int", "i", "list[int]"), ("float", "f", "list[float]"), ("bool", "b", "list[bool]"), ("str", "s", "list[str]"))
LETTER = {kind: letter for kind, letter, _ in PACKS}
READERS = {"len", "sum", "min", "max", "sorted", "enumerate", "zip", "any", "all", "reversed", "list"}
READING = {"index", "count", "copy"}
CHANGING = {"append", "extend", "insert", "pop", "remove", "clear", "sort", "reverse"}
ARRAY = "__party_ndarray"       # what a parameter that is a NumPy array is annotated with
INT_MIN, INT_MAX = -2 ** 63, 2 ** 63 - 1
TRIALS, QUICK = 6, 0.0001


def list_kind(value, depth=0):
    """"list[int]", "list[list[float]]" ... for a list of one kind of number or text; None for the rest."""
    if not value:
        return None
    kinds = set(map(type, value))
    if len(kinds) != 1:
        return None
    kind = kinds.pop()
    if kind is int:
        return "list[int]" if INT_MIN <= min(value) and max(value) <= INT_MAX else None
    if kind is float:
        return "list[float]"
    if kind is bool:
        return "list[bool]"
    if kind is str:
        return "list[str]" if all(map(str.isascii, value)) else None
    if kind is list and depth == 0:
        inner = set(list_kind(row, 1) for row in value)
        if len(inner) == 1 and None not in inner:
            return f"list[{inner.pop()}]"
    return None


class Class:
    """What is known of one class from its source."""

    def __init__(self, node):
        self.node = node
        self.name = node.name
        self.methods = {st.name: st for st in node.body if isinstance(st, ast.FunctionDef)}
        self.constants = {}         # NAME = literal in the class body
        for st in node.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) \
                    and isinstance(st.value, ast.Constant) and type(st.value.value) in (int, float, str, bool):
                self.constants[st.targets[0].id] = st.value.value
        self.uses = {name: self.used(fn) for name, fn in self.methods.items()}

    def plain(self, fn):
        """Can this method be called the plain way? `self` first, nothing fancy."""
        a = fn.args
        return bool(a.args) and a.args[0].arg == "self" and not (fn.decorator_list or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults)

    def used(self, fn):
        """(attributes of the object the method touches, methods of the object it calls)."""
        attrs, calls = set(), set()
        called = {id(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}
        for node in ast.walk(fn):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
                if id(node) in called and node.attr in self.methods:
                    calls.add(node.attr)
                else:
                    attrs.add(node.attr)
        return attrs, calls

    def reach(self, name):
        """The methods a call of `name` can get to, itself included, and the attributes they touch."""
        methods, todo, attrs = [], [name], set()
        while todo:
            one = todo.pop()
            if one in methods:
                continue
            methods.append(one)
            attrs |= self.uses[one][0]
            todo.extend(sorted(self.uses[one][1]))
        return methods, attrs

    def busy(self):
        """The methods worth a call into compiled code: those that loop, and those that call one."""
        def loops(fn):
            return auto.works(fn) or any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and len(n.args) == 1
                                         and n.func.id in ("sum", "min", "max", "sorted", "any", "all") for n in ast.walk(fn))
        found = {name for name, fn in self.methods.items() if loops(fn)}
        changed = True
        while changed:
            changed = False
            for name in self.methods:
                if name not in found and self.uses[name][1] & found:
                    found.add(name)
                    changed = True
        return found


class Layout:
    """How what a method uses of an object travels: the kinds are those of one object, at one call."""

    def __init__(self, attrs):
        """attrs: [(attribute, kind)] with kind "int" "float" "bool" "str", "list[...]", or an array kind such as "d2"."""
        self.place = {}             # attribute -> (parameter, index) for the numbers and strings
        self.own = {}               # attribute -> parameter for a list or an array
        self.kind = dict(attrs)
        self.params = []            # [(parameter, annotation as source text, array kind or None)]
        self.packed = {}            # parameter -> [attributes], in order
        # An int or a float of the object may be a NumPy number: after the ints come as many tags, one for
        # every int and every float, 1 for a NumPy number. So there is a list of ints whenever there are floats.
        self.numbers = [a for a, k in attrs if k in ("int", "float")]
        ints = [a for a, k in attrs if k == "int"]
        self.tag_at = {a: len(ints) + i for i, a in enumerate(self.numbers)}
        for kind, letter, annotation in PACKS:
            names = [a for a, k in attrs if k == kind]
            if names or (kind == "int" and self.numbers):
                param = "self_0" + letter      # no attribute gives this name: theirs are self__<attribute>
                self.packed[param] = names
                self.params.append((param, annotation, None))
                for i, a in enumerate(names):
                    self.place[a] = (param, i)
        for a, k in attrs:
            if k not in LETTER:
                self.own[a] = "self__" + a
                self.params.append(("self__" + a, ARRAY if k in arrays.WORDS else k, k if k in arrays.WORDS else None))

    def state(self):
        return [ast.Name(param, ast.Load()) for param, _, _ in self.params]


class Flatten(ast.NodeTransformer):
    """Rewrites one method into a function of what was taken out of the object."""

    def __init__(self, cls, layout, constants, names):
        self.cls, self.layout, self.constants, self.names = cls, layout, constants, names
        self.stored = set()         # attributes that are numbers or strings and get a new value
        self.changed = set()        # attributes that are lists and may be changed in place

    def run(self, fn):
        new = copy.deepcopy(fn)
        new.name = self.names[fn.name]
        new.returns = None
        new.args.args = [ast.arg(param, ast.parse(annotation, mode="eval").body) for param, annotation, _ in self.layout.params] + new.args.args[1:]
        new.body = [self.visit(st) for st in new.body]
        for attr in {a for n in ast.walk(fn) for a in [self.attribute(n)] if a in self.layout.own}:
            if self.layout.kind[attr].startswith("list[list"):
                # A list of lists: a row can be changed through another name (row = self.rows[i]),
                # which is not followed here. So what the compiled code leaves is always put back.
                self.changed.add(attr)
        for node in ast.walk(new):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Name) and node.value.id in self.layout.own.values() \
                    and self.layout.kind[node.value.id[6:]] not in arrays.WORDS:
                raise Refused("it returns one of the object's lists")
        return ast.fix_missing_locations(new)

    def attribute(self, node):
        """The attribute name if `node` is self.name, else None."""
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            return node.attr
        return None

    def a_list(self, node):
        """The parameter that holds it, if `node` is one of the object's lists (not an array)."""
        attr = self.attribute(node)
        if attr in self.layout.own and self.layout.kind[attr] not in arrays.WORDS:
            return self.layout.own[attr]
        return None

    def visit_Name(self, node):
        if node.id == "self":
            raise Refused("a use of the object itself, other than of its attributes and methods")
        if node.id == self.cls.name:
            raise Refused(f"a use of the class {self.cls.name} itself")
        return node

    def visit_Attribute(self, node):
        attr = self.attribute(node)
        if attr is None:
            if isinstance(node.value, ast.Name) and node.value.id == self.cls.name and node.attr in self.constants and isinstance(node.ctx, ast.Load):
                return ast.Constant(self.constants[node.attr])
            return self.generic_visit(node)
        if attr in self.layout.place:
            param, at = self.layout.place[attr]
            if not isinstance(node.ctx, ast.Load):
                self.stored.add(attr)
            return ast.Subscript(ast.Name(param, ast.Load()), ast.Constant(at), node.ctx)
        if attr in self.layout.own:
            if not isinstance(node.ctx, ast.Load):
                raise Refused(f"it gives the object's attribute '{attr}' a new value")
            if self.layout.kind[attr] in arrays.WORDS:
                return ast.Name(self.layout.own[attr], ast.Load())      # arrays.py has its own rules for these
            raise Refused(f"a use of the object's list '{attr}' that Party does not compile")
        if attr in self.constants:
            if not isinstance(node.ctx, ast.Load):
                raise Refused(f"it gives the object an attribute '{attr}' of its own")
            return ast.Constant(self.constants[attr])
        if attr in self.cls.methods:
            raise Refused(f"a use of its method '{attr}' other than a call")
        raise Refused(f"an attribute '{attr}' that the object does not have, or of a kind Party cannot take out of it")

    def under(self, node):
        """The object's list that `node` is, or is an item of an item of: self.rows[i][j] -> "rows"."""
        while isinstance(node, ast.Subscript):
            node = node.value
        return self.attribute(node) if self.a_list(node) else None

    def visit_Subscript(self, node):
        if not isinstance(node.ctx, ast.Load) and self.under(node.value):
            self.changed.add(self.under(node.value))
        param = self.a_list(node.value)
        if param:
            return ast.Subscript(ast.Name(param, ast.Load()), self.visit(node.slice), node.ctx)
        return self.generic_visit(node)

    def visit_AugAssign(self, node):
        param = self.a_list(node.target)
        if param:               # self.items += [...]: the list itself grows, in Python too
            self.changed.add(self.attribute(node.target))
            return ast.AugAssign(ast.Name(param, ast.Store()), node.op, self.visit(node.value))
        return self.generic_visit(node)

    def visit_For(self, node):
        param = self.a_list(node.iter)
        if param:
            node.iter = ast.Name(param, ast.Load())
            node.target = self.visit(node.target)
            node.body = [self.visit(st) for st in node.body]
            node.orelse = [self.visit(st) for st in node.orelse]
            return node
        return self.generic_visit(node)

    def visit_comprehension(self, node):
        param = self.a_list(node.iter)
        if param:
            node.iter = ast.Name(param, ast.Load())
            node.target = self.visit(node.target)
            node.ifs = [self.visit(i) for i in node.ifs]
            return node
        return self.generic_visit(node)

    def visit_Compare(self, node):
        node.left = self.visit(node.left)
        for i, (op, right) in enumerate(zip(node.ops, node.comparators)):
            param = self.a_list(right) if isinstance(op, (ast.In, ast.NotIn)) else None
            node.comparators[i] = ast.Name(param, ast.Load()) if param else self.visit(right)
        return node

    def visit_Call(self, node):
        f = node.func
        attr = self.attribute(f)
        if attr is not None and attr in self.cls.methods:        # self.other(...): the function made of that method
            if node.keywords:
                raise Refused(f"a call of its method '{attr}' with keywords")
            return ast.Call(ast.Name(self.names[attr], ast.Load()), self.layout.state() + [self.visit(a) for a in node.args], [])
        if isinstance(f, ast.Attribute):
            if f.attr in CHANGING and self.under(f.value):       # self.rows[i].append(x) changes self.rows
                self.changed.add(self.under(f.value))
            param = self.a_list(f.value)
            if param:               # a method of one of the object's lists
                if f.attr not in READING and f.attr not in CHANGING:
                    raise Refused(f"'{f.attr}' of the object's list '{self.attribute(f.value)}'")
                if f.attr in CHANGING:
                    self.changed.add(self.attribute(f.value))
                return ast.Call(ast.Attribute(ast.Name(param, ast.Load()), f.attr, ast.Load()), [self.visit(a) for a in node.args],
                                [ast.keyword(k.arg, self.visit(k.value)) for k in node.keywords])
        if isinstance(f, ast.Name) and f.id in READERS:
            node.args = [ast.Name(self.a_list(a), ast.Load()) if self.a_list(a) else self.visit(a) for a in node.args]
            node.keywords = [ast.keyword(k.arg, self.visit(k.value)) for k in node.keywords]
            return node
        return self.generic_visit(node)


def install(module, source, path, shown, folder, every=False):
    """Puts a compiled version, made at the first call, in front of every method of the classes of
    `module` that loops (with `every`: of all the plain ones). Returns their names, as Class.method."""
    if "class " not in source:
        return []
    import types
    about = arrays.Module(source)
    about.direct.add(ARRAY)
    done = []
    for node in about.tree.body:
        if not isinstance(node, ast.ClassDef) or node.decorator_list or node.keywords:
            continue
        cls = module.__dict__.get(node.name)
        if not isinstance(cls, type) or cls.__module__ != module.__name__ or "__slots__" in cls.__dict__:
            continue
        if any(hook in vars(base) for base in cls.__mro__[:-1] for hook in ("__getattr__", "__getattribute__", "__setattr__", "__delattr__", "__slots__")):
            continue
        known = Class(node)
        for name in sorted(known.methods if every else known.busy()):
            plain = cls.__dict__.get(name)
            if not isinstance(plain, types.FunctionType) or name.startswith("__") or not known.plain(known.methods[name]):
                continue
            setattr(cls, name, dispatcher(plain, about, known, cls, name, path, shown, folder, trial=not every))
            done.append(f"{node.name}.{name}")
    return done


def dispatcher(plain, about, known, cls, name, path, shown, folder, trial=True):
    """The function that stands in front of the method `plain` of `cls`."""
    import functools
    from .autorun import fits
    method = known.methods[name]
    reached, attrs = known.reach(name)
    attrs = sorted(attrs)
    takes = about.takes(method)[1:]
    count = len(takes)
    possible = None not in takes and all(known.plain(known.methods[m]) for m in reached)
    originals = {m: getattr(cls.__dict__.get(m), "__wrapped__", cls.__dict__.get(m)) for m in reached}      # as written, not as fronted
    table, said, codes, serial = {}, set(), {}, [0]
    lock = threading.Lock()
    clock = time.perf_counter
    counts = [0, 0]
    missing = object()

    def report(text):
        if text not in said:
            said.add(text)
            print(f"[party] {shown}: {text}", file=sys.stderr, flush=True)

    def array_kind(v, numpy):
        if not codes:
            codes.update(arrays.CODES)
            if numpy.__version__.split(".")[0].isdigit() and int(numpy.__version__.split(".")[0]) >= 2:
                codes.update(arrays.NARROW_CODES)
        code = codes.get(v.dtype.str)
        if code is None or v.ndim not in (1, 2) or v.size == 0:
            return None
        return code + str(v.ndim)

    def kind_of(v, numpy):
        t = type(v)
        if t is bool:
            return "bool"
        if t is int:
            return "int" if INT_MIN <= v <= INT_MAX else None
        if t is float:
            return "float"
        if t is str:
            return "str" if v.isascii() else None
        if t is list:
            return list_kind(v)
        if numpy is not None:
            if t is numpy.ndarray:
                return array_kind(v, numpy)
            if t is numpy.float64:
                return "float"
            if t is numpy.int64:
                return "int"
        return None

    def build(key):
        with lock:
            if key in table:
                return table[key]
            state_kinds, arg_kinds, numpy_numbers = key
            what = f"{known.name}.{name}"
            began = clock()
            try:
                from . import accel
                constants = {a: known.constants[a] for a, k in state_kinds if k == "constant"}
                for a in constants:
                    for base in cls.__mro__:
                        if a in vars(base) and (base is not cls or type(vars(base)[a]) is not type(constants[a]) or vars(base)[a] != constants[a]):
                            raise Refused(f"its attribute '{a}' is not the one the class is written with")
                layout = Layout([(a, k) for a, k in state_kinds if k != "constant"])
                for a in layout.kind:
                    if any(a in vars(base) for base in cls.__mro__):
                        raise Refused(f"its attribute '{a}' is also something of the class")
                number = serial[0]
                serial[0] += 1
                names = {m: f"{known.name}__{m}__{number}" for m in reached}
                flatten = Flatten(known, layout, constants, names)
                state = {param for param, _, _ in layout.params}
                made_all = []
                for m in reached:
                    made = flatten.run(known.methods[m])
                    if len(made.args.args) > MOST_PARAMS:
                        raise Refused(f"it uses more of the object than Party can pass ({MOST_PARAMS} things, its own arguments included)")
                    made_all.append(made)
                for made in made_all:
                    about.functions[made.name] = made
                    about.candidates.add(made.name)
                    about.writable[made.name] = state
                    # No NumPy number may end up in the object's bools and strings, or in a list of its own
                    # that is put back: Python would keep the NumPy number there, and a list has no tags.
                    about.packed[made.name] = ({"self_0b", "self_0s"} & set(layout.packed)) | {layout.own[a] for a in flatten.changed}
                    # Its ints and floats are Python's own in this version, unless one of them was a NumPy
                    # number when the method was called: then what is read from them can be either.
                    about.tagged[made.name] = ({"self_0i", "self_0f"} & set(layout.packed)) if numpy_numbers else set()
                    about.tags[made.name] = ({layout.place[a]: layout.tag_at[a] for a in layout.numbers}, "self_0i")
                    if numpy_numbers or any(k for _, _, k in layout.params) or about.uses_numpy(made):
                        about.numeric.add(made.name)
                full = tuple(k for _, _, k in layout.params) + arg_kinds
                derived, export, writes, result, strict, flat = about.derived(names[name], full)
                stem = os.path.splitext(os.path.basename(path))[0]
                copy_path = os.path.join(folder, f"{stem}__{known.name}_{name}__{number}.py")
                try:
                    with open(copy_path, encoding="utf-8") as f:
                        same = f.read() == derived
                except OSError:
                    same = False
                if not same:
                    with open(copy_path, "w", encoding="utf-8") as f:
                        f.write(derived)
                library = accel.load(copy_path)
                spec = library._manifest["functions"].get(export)
                if spec is None:
                    raise Refused(library._manifest.get("skipped", {}).get(export, "Party could not compile it"))
                scalar = spec["rspec"][1] if result[0] == "tagged" else spec["rspec"]
                if result[0] in ("plain", "numpy", "tagged") and scalar not in ("int", "float", "bool") and (strict or result[0] != "plain"):
                    raise Refused("it returns something that is neither a number nor an array")
                if result[0] == "new" and spec["rspec"] != arrays.accel_list(result[1][0] + "1" if flat else result[1]):
                    raise Refused("the array it returns is not of one type")
                if result[0] in ("none", "param") and spec["rspec"] != "none":
                    raise Refused("it returns something on a path where Python gives None")
                kinds = [k if k in arrays.WORDS else None for k in full]
                position = {param: i for i, (param, _, _) in enumerate(layout.params)}
                back = {position[layout.place[a][0]] for a in flatten.stored} | {position[layout.own[a]] for a in flatten.changed}
                if any(a in layout.tag_at for a in flatten.stored):
                    back.add(position["self_0i"])           # the tags
                caller = arrays.guarded(library._array_caller(export, kinds, writes, result, flat, lists=back), writes, [i for i, k in enumerate(kinds) if k])
                # what to take out of the object for every parameter, and what to put back
                taking = [(layout.packed[param] if param in layout.packed else param[6:], param in layout.packed) for param, _, _ in layout.params]
                putting = [(position[param], [(i, a, layout.tag_at.get(a), "float64" if param == "self_0f" else "int64")
                                              for i, a in enumerate(names_) if a in flatten.stored])
                           for param, names_ in layout.packed.items() if any(a in flatten.stored for a in names_)]
                tags_at = position.get("self_0i")
                numbers = layout.numbers

                def fast(self, values, args):
                    given = [[values[a] for a in what_] if packs else values[what_] for what_, packs in taking]
                    if numbers:             # NumPy's numbers go in as Python's, and the tags say which they were
                        numpy = sys.modules.get("numpy")
                        tags = [0 if type(values[a]) in (int, float) else 1 for a in numbers]
                        if 1 in tags:
                            for at, (what_, packs) in enumerate(taking):
                                if packs and at != tags_at and what_ and layout.kind[what_[0]] == "float":
                                    given[at] = [float(v) for v in given[at]]
                            given[tags_at] = [int(v) for v in given[tags_at]]
                        given[tags_at] = given[tags_at] + tags
                    given.extend(args)
                    answer = caller(given)
                    for at, changed in putting:
                        row = given[at]
                        for i, a, tag, numpy_name in changed:
                            if tag is not None and given[tags_at][tag]:
                                values[a] = getattr(numpy, numpy_name)(row[i])
                            else:
                                values[a] = row[i]
                    return answer

                kinds_said = ", ".join(sorted({arrays.WORDS.get(k, k) for _, k in state_kinds if k != "constant"})) or "nothing of the object"
                if numpy_numbers:
                    kinds_said += ", NumPy numbers among them"
                report(f"compiled {what} for an object with {kinds_said} ({clock() - began:.2f} s)")
            except Refused as why:
                fast = None
                report(f"{what} stays with CPython ({why})")
            except Exception as e:
                fast = None
                report(f"{what} stays with CPython ({(str(e).splitlines() or [type(e).__name__])[0][:160]})")
            table[key] = fast
            return fast

    trials = {}
    rest = [0, 0]           # calls still to pass straight on to Python; calls in a row that ended there

    @functools.wraps(plain)
    def call(self, *args, **kwargs):
        # Looking at what the object holds costs microseconds, also when the answer is "Python": a small
        # method called a million times must not pay that. After twenty such calls in a row the next
        # thousand go straight to Python.
        if rest[0]:
            rest[0] -= 1
            return plain(self, *args, **kwargs)
        if trial:
            if rest[1] >= arrays.RESTING:
                rest[0], rest[1] = 1000, 0
            rest[1] += 1
        if possible and not kwargs and len(args) == count and type(self) is cls:
            numpy = sys.modules.get("numpy")
            values = self.__dict__
            state = []
            numpy_numbers = False
            for a in attrs:
                v = values.get(a, missing)
                if v is missing:
                    kind = "constant" if a in known.constants else None
                else:
                    kind = kind_of(v, numpy)
                    if kind in ("int", "float") and type(v) not in (int, float):
                        numpy_numbers = True
                if kind is None:
                    break
                state.append((a, kind))
            else:
                given = []
                for v, how in zip(args, takes):
                    if how == "array" or (how == "open" and numpy is not None and type(v) is numpy.ndarray):
                        kind = array_kind(v, numpy) if numpy is not None and type(v) is numpy.ndarray else None
                    elif how == "open":     # one of Python's own numbers: a NumPy number as an argument goes to Python
                        kind = kind_of(v, numpy) if type(v) in (int, float, bool) else None
                    else:
                        kind = "" if fits(v, how) else None
                    if kind is None:
                        break
                    given.append(kind or None)
                else:
                    if all(getattr(cls.__dict__.get(m), "__wrapped__", cls.__dict__.get(m)) is f for m, f in originals.items()):
                        key = (tuple(state), tuple(given), numpy_numbers)
                        fast = table[key] if key in table else build(key)
                        if fast is not None:
                            # As for functions over arrays: a quick call is timed against Python, and the faster kept.
                            mark = trials.get(key)
                            if type(mark) is list and mark[0] >= TRIALS:
                                mark = trials[key] = mark[1] < mark[2]
                            if mark is False and trial:
                                counts[1] += 1
                                return plain(self, *args, **kwargs)
                            if mark is True or not trial:
                                try:
                                    answer = fast(self, values, args)
                                    counts[0] += 1
                                    rest[1] = 0
                                    return answer
                                except Exception:
                                    counts[1] += 1
                                    return plain(self, *args, **kwargs)
                            if mark is None:
                                mark = trials[key] = [-2, float("inf"), float("inf")]
                            turn = mark[0]
                            mark[0] = turn + 1
                            began = clock()
                            if turn > 0 and turn % 2:
                                counts[1] += 1
                                answer = plain(self, *args, **kwargs)
                                mark[2] = min(mark[2], clock() - began)
                                return answer
                            try:
                                answer = fast(self, values, args)
                            except Exception:
                                counts[1] += 1
                                return plain(self, *args, **kwargs)
                            mark[1] = min(mark[1], clock() - began)
                            counts[0] += 1
                            rest[1] = 0
                            if turn == -1 and mark[1] >= QUICK:      # two compiled calls, neither quick: no need to ask Python
                                trials[key] = True
                            return answer
        counts[1] += 1
        return plain(self, *args, **kwargs)

    call.__party_calls__ = counts
    call.__party_methods__ = table
    return call
