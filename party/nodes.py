"""Kinds of syntax that the ast of an older Python does not have (`match` since 3.10, `type X = ...` since 3.12): there, a
kind that no node is of, so that isinstance() can be asked about it on every Python that Party runs on."""
import ast


class Never(ast.AST):
    """No node is one of these."""


Match, MatchAs, MatchStar, MatchMapping, TypeAlias = (
    getattr(ast, name, Never) for name in ("Match", "MatchAs", "MatchStar", "MatchMapping", "TypeAlias"))
