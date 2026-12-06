"""The math parser is the attack surface: it must never evaluate arbitrary Python."""

from __future__ import annotations

import pytest
import sympy as sp

from backend.app.symbolic.parser import MathParseError, parse_math, parse_relation

x = sp.Symbol("x")

MALICIOUS = [
    "__import__('os').system('echo pwned')",
    "__import__('builtins').setattr(__import__('builtins'), 'HG_PWNED', 1)",
    "x.__class__.__mro__",
    "().__class__.__bases__[0].__subclasses__()",
    "lambda: 1",
    "exec('1')",
    "eval('1+1')",
    "open('/etc/passwd')",
    "globals()",
    "Symbol('x')",
    "x if x else x",
    "[i for i in range(10)]",
    "x; import os",
    "x\nimport os",
    "getattr(x, 'free_symbols')",
    "S.Reals",
    "x @ x",
]
_SAFE_FUNCS = (sp.sin, sp.cos, sp.tan, sp.sec, sp.csc, sp.cot, sp.asin, sp.acos, sp.atan, sp.sinh, sp.cosh, sp.tanh, sp.exp, sp.log, sp.Abs)


@pytest.mark.parametrize("text", MALICIOUS)
def test_never_executes_code(text):
    """Hostile input is either rejected or read as a harmless product of letters."""
    import builtins

    try:
        expr = parse_math(text)
    except MathParseError:
        expr = None
    assert not hasattr(builtins, "HG_PWNED")
    if expr is not None:
        assert isinstance(expr, sp.Expr)
        for node in sp.preorder_traversal(expr):
            assert isinstance(node, (sp.Symbol, sp.Number, sp.Add, sp.Mul, sp.Pow, sp.NumberSymbol, *_SAFE_FUNCS)), type(node)


@pytest.mark.parametrize(
    "text",
    [
        "9^9^9^9",  # tower that would hang or exhaust memory
        "2^100000",
        "1" * 60,  # absurdly long literal
        "(" * 300 + "x" + ")" * 300,
        "x" + "+x" * 400,
    ],
)
def test_rejects_resource_exhaustion(text):
    with pytest.raises(MathParseError):
        parse_math(text, frozenset({"x"}))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2x + 1", 2 * x + 1),
        ("3(x - 4)", 3 * x - 12),
        ("sin^2 x + cos^2 x", sp.sin(x) ** 2 + sp.cos(x) ** 2),
        ("e^(2x)", sp.exp(2 * x)),
        ("ln 2x", sp.log(2 * x)),
        ("sqrt(x)", sp.sqrt(x)),
        ("|x - 3|", sp.Abs(x - 3)),
        (".5x", sp.Rational(1, 2) * x),
        ("x²", x**2),
        ("−3x", -3 * x),
        ("\\frac{x}{2}", x / 2),
        ("2^10", 1024),
    ],
)
def test_parses_textbook_notation(text, expected):
    assert sp.simplify(parse_math(text, frozenset({"x"})) - expected) == 0


def test_e_is_euler_unless_a_variable():
    assert parse_math("e") == sp.E
    assert parse_math("e", frozenset({"e"})) == sp.Symbol("e")


def test_unknown_names_are_not_functions():
    expr = parse_math("foo(x)", frozenset({"x"}))
    assert not any(isinstance(n, sp.core.function.AppliedUndef) for n in sp.preorder_traversal(expr))


def test_parse_relation():
    lhs, rhs = parse_relation("2x + 3 = 7", frozenset({"x"}))
    assert lhs == 2 * x + 3
    assert rhs == 7
