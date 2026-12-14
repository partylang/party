"""match statements and type aliases.

A case is lowered as a list of conditions, each an ordinary expression about
the subject (`len(s) == 2`, `s[0] == "go"`, `isinstance(s, Point)`), followed
by the assignments its pattern makes. What can be decided from the subject's
type is decided while compiling: a case that can never match is left out.
"""
import ast

from .lower_class import CONTAINER, PRIMITIVE
from .typesys import BOOL, FLOAT, INT, STR, CompileError, DictT, ListT, ObjT, TupleT, Var, is_subclass, resolve, show
from .vals import Val


class MatchMixin:
    def stmt_Match(self, n):
        subject = n.subject         # a variable: vals.PrepareMatch put the subject there
        typ = self.expr(subject).type
        end = self.label()
        for case in n.cases:
            conds, binds = [], []
            if not self.pattern(case.pattern, subject, typ, conds, binds):
                continue
            fail = self.label()
            for cond in conds:
                self.jump_if(self.located(cond, case.pattern), fail, False)
            self.block([self.located(b, case.pattern) for b in binds])
            if case.guard is not None:
                self.jump_if(case.guard, fail, False)
            self.block(case.body)
            self.emit("jmp", extra=end)
            self.place(fail)
        self.place(end)

    def located(self, node, where):
        return ast.fix_missing_locations(ast.copy_location(node, where))

    def pattern(self, p, e, t, conds, binds):
        """Add to conds what must hold for expression e (of type t) to match
        pattern p, and to binds the assignments it then makes. False if it
        can never match."""
        t = resolve(t)
        if isinstance(p, ast.MatchAs):
            if p.pattern is not None and not self.pattern(p.pattern, e, t, conds, binds):
                return False
            if p.name is not None:
                binds.append(ast.Assign([ast.Name(p.name, ast.Store())], e))
            return True
        if isinstance(p, ast.MatchValue):
            if isinstance(p.value, (ast.Constant, ast.UnaryOp, ast.BinOp)) and not isinstance(t, Var):
                text = isinstance(p.value, ast.Constant) and isinstance(p.value.value, str)
                if (t is STR) != text or not (t is STR or t in (INT, BOOL, FLOAT)):
                    return False    # a number against text, or a literal against a container
            conds.append(ast.Compare(e, [ast.Eq()], [p.value]))
            return True
        if isinstance(p, ast.MatchSingleton):
            if p.value is None:
                if t in (INT, BOOL, FLOAT):
                    return False
                conds.append(ast.Compare(e, [ast.Is()], [ast.Constant(None)]))
            elif t is not BOOL:
                return False
            else:
                conds.append(e if p.value else ast.UnaryOp(ast.Not(), e))
            return True
        if isinstance(p, ast.MatchOr):
            options = []
            for alternative in p.patterns:
                c, b = [], []
                if not self.pattern(alternative, e, t, c, b):
                    continue
                if b:
                    raise CompileError("names bound inside a | pattern are not supported", p)
                if not c:
                    return True     # this alternative always matches
                options.append(c[0] if len(c) == 1 else ast.BoolOp(ast.And(), c))
            if options:
                conds.append(options[0] if len(options) == 1 else ast.BoolOp(ast.Or(), options))
            return bool(options)
        if isinstance(p, ast.MatchSequence):
            return self.sequence_pattern(p, e, t, conds, binds)
        if isinstance(p, ast.MatchMapping):
            if not isinstance(t, DictT):
                return False
            if p.rest:
                raise CompileError("**rest in a mapping pattern is not supported", p)
            for key, inner in zip(p.keys, p.patterns):
                conds.append(ast.Compare(key, [ast.In()], [e]))
                if not self.pattern(inner, ast.Subscript(e, key, ast.Load()), t.val, conds, binds):
                    return False
            return True
        if isinstance(p, ast.MatchClass):
            return self.class_pattern(p, e, t, conds, binds)
        raise CompileError(f"{type(p).__name__} patterns are not supported", p)

    def sequence_pattern(self, p, e, t, conds, binds):
        parts = p.patterns
        stars = [i for i, q in enumerate(parts) if isinstance(q, ast.MatchStar)]
        star = stars[0] if stars else len(parts)
        after = len(parts) - star - 1 if stars else 0
        fixed = len(parts) - len(stars)
        if isinstance(t, TupleT):   # the length is known: no test at run time
            n = len(t.elems)
            if n < fixed or (not stars and n != fixed):
                return False
            for i, q in enumerate(parts):
                if isinstance(q, ast.MatchStar):
                    if q.name:
                        middle = [ast.Subscript(e, ast.Constant(j), ast.Load()) for j in range(star, n - after)]
                        binds.append(ast.Assign([ast.Name(q.name, ast.Store())], ast.List(middle, ast.Load())))
                    continue
                at = i if i < star else n - (len(parts) - i)
                if not self.pattern(q, ast.Subscript(e, ast.Constant(at), ast.Load()), t.elems[at], conds, binds):
                    return False
            return True
        if not isinstance(t, ListT):
            if isinstance(t, Var):
                raise CompileError("the type of the matched value is not known here", p)
            return False            # text and dicts do not match a sequence pattern
        length = ast.Call(ast.Name("len", ast.Load()), [e], [])
        conds.append(ast.Compare(length, [ast.GtE() if stars else ast.Eq()], [ast.Constant(fixed)]))
        for i, q in enumerate(parts):
            if isinstance(q, ast.MatchStar):
                if q.name:
                    upper = ast.Constant(-after) if after else None
                    part = ast.Subscript(e, ast.Slice(ast.Constant(star), upper), ast.Load())
                    binds.append(ast.Assign([ast.Name(q.name, ast.Store())], part))
                continue
            at = i if i < star else -(len(parts) - i)
            if not self.pattern(q, ast.Subscript(e, ast.Constant(at), ast.Load()), t.elem, conds, binds):
                return False
        return True

    def class_pattern(self, p, e, t, conds, binds):
        if not isinstance(p.cls, ast.Name):
            raise CompileError("this class pattern is not supported: name the class directly", p)
        name = p.cls.id
        if name in PRIMITIVE or name in CONTAINER:      # int(), str() as s, list() ...
            if isinstance(t, Var):
                raise CompileError("the type of the matched value is not known here", p)
            if not (t in PRIMITIVE.get(name, ()) or (name in CONTAINER and isinstance(t, CONTAINER[name]))):
                return False
            if p.kwd_attrs or len(p.patterns) > 1:
                raise CompileError(f"{name}() takes at most one pattern", p)
            return not p.patterns or self.pattern(p.patterns[0], e, t, conds, binds)
        cls = self.classes.get(name)
        if cls is None:
            raise CompileError(f"name '{name}' is not a class", p)
        if not isinstance(t, ObjT) or not (is_subclass(cls, t.cls) or is_subclass(t.cls, cls)):
            return False
        positional = []
        owner = cls
        while owner is not None and not positional:
            positional = getattr(owner, "match_args", [])
            owner = owner.base
        if len(p.patterns) > len(positional):
            raise CompileError(f"{name}() accepts {len(positional)} positional patterns (its __match_args__), "
                               f"not {len(p.patterns)}", p)
        conds.append(ast.Call(ast.Name("isinstance", ast.Load()), [e, ast.Name(name, ast.Load())], []))
        narrowed = ast.Call(ast.Name("__cast", ast.Load()), [e, ast.Name(name, ast.Load())], [])
        for attr, inner in list(zip(positional, p.patterns)) + list(zip(p.kwd_attrs, p.kwd_patterns)):
            if attr not in cls.fields:
                raise CompileError(f"{name} has no field '{attr}'", p)
            if not self.pattern(inner, ast.Attribute(narrowed, attr, ast.Load()), cls.fields[attr], conds, binds):
                return False
        return True

    def builtin___nothing(self, n):
        """A None that can be passed where a value of any type is expected (see async with in vals.py)."""
        return Val(self.const(0), Var(nullable=True))

    def builtin___cast(self, n):
        """The value, known to be an instance of the class: only made after an isinstance test."""
        v = self.expr(n.args[0])
        cls = self.classes.get(n.args[1].id)
        t = resolve(v.type)
        if cls is None or not isinstance(t, ObjT) or not is_subclass(cls, t.cls):
            return v        # not a class of the program, or nothing narrower than what is known already
        return Val(v.reg, ObjT(cls, fixed=True), owned=v.owned)

    # ---- type aliases ---------------------------------------------------

    def stmt_TypeAlias(self, n):
        self.cur.__dict__.setdefault("type_aliases", {})[n.name.id] = n

    def alias_annotation(self, node):
        """The annotation an alias stands for, or None if `node` does not name one."""
        aliases = self.cur.__dict__.get("type_aliases", {})
        name = node.id if isinstance(node, ast.Name) else \
            node.value.id if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) else None
        alias = aliases.get(name)
        if alias is None:
            return None
        params = [tp.name for tp in alias.type_params]
        given = []
        if isinstance(node, ast.Subscript):
            given = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if len(given) != len(params):
            raise CompileError(f"{name} takes {len(params)} type arguments", node)
        filled = dict(zip(params, given))

        class Fill(ast.NodeTransformer):
            def visit_Name(self, inner):
                return filled.get(inner.id, inner)

        return Fill().visit(ast.parse(ast.unparse(alias.value), mode="eval").body)
