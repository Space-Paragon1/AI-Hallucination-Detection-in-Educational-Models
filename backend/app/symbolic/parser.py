"""Safe parsing of untrusted math text into SymPy expressions.

``sympy.parse_expr`` is implemented with ``eval``. Passing raw user text to it is a remote
code execution vector (e.g. ``().__class__.__bases__[0].__subclasses__()``). This module
puts three independent barriers in front of it:

1. **Character whitelist**: only digits, ASCII letters, whitespace, ``+-*/^().,`` survive, and a
   comma only as an argument separator of ``binomial``/``gcd``/``lcm``/``log`` (never a tuple). No
   underscores, quotes, brackets, colons, or attribute access are possible.
2. **Identifier whitelist**: every letter run is split into known function/constant names
   and single-letter variables. No other name can reach ``eval``.
3. **Restricted namespace**: ``eval`` runs with an empty ``__builtins__`` and only the
   handful of SymPy constructors the parser emits.

It also bounds the work SymPy can be asked to do: input length, literal size, node count and
exponent magnitude, factorial and binomial arguments are all checked on an *unevaluated* tree before
anything is computed, so inputs like ``9^9^9`` or ``(10^9)!`` are rejected instead of hanging a worker.
"""

from __future__ import annotations

import functools
import re
from functools import lru_cache

import sympy as sp
from sympy.parsing.sympy_parser import (
    auto_number,
    auto_symbol,
    convert_xor,
    function_exponentiation,
    implicit_application,
    implicit_multiplication,
    parse_expr,
    repeated_decimals,
)

from backend.app.symbolic.normalize import normalize_expression

MAX_EXPR_CHARS = 400
MAX_NUMBER_DIGITS = 40
MAX_POW_EXPONENT = 200
MAX_NODES = 600
MAX_FACTORIAL_ARG = 1000


class MathParseError(ValueError):
    """Raised when text is not a safe, well-formed math expression."""


def _magnitude(value) -> float | None:
    value = sp.sympify(value)
    if not value.is_number:
        return None
    try:
        return abs(complex(sp.N(value, 15)))
    except (TypeError, ValueError) as exc:
        raise MathParseError("non-numeric argument") from exc


# Function calls are evaluated as soon as they are built (even in an "unevaluated" parse), so the
# combinatorial functions check their arguments before computing anything: (10^9)! must not run.
def _safe_factorial(n, **kwargs):
    m = _magnitude(n)
    if m is not None and m > MAX_FACTORIAL_ARG:
        raise MathParseError(f"factorial argument too large (> {MAX_FACTORIAL_ARG})")
    return sp.factorial(n, **kwargs)


MAX_GCD_ARG = 10**100


def _integer_args(name: str, args) -> list[sp.Integer]:
    """Arguments may arrive unevaluated (2^3, 10!): evaluate those that are numbers of bounded size."""
    values = []
    for a in args:
        a = sp.sympify(a)
        try:
            size = _magnitude(a)
        except (OverflowError, MathParseError):
            size = None
        if size is None or size > MAX_GCD_ARG:
            raise MathParseError(f"{name} needs two or more integers of at most 100 digits")
        values.append(sp.sympify(a.doit()))
    if len(values) < 2 or not all(v.is_Integer for v in values):
        raise MathParseError(f"{name} needs two or more integers")
    return values


# SymPy's gcd/lcm take (f, g, *generators): a third number would silently become a generator, and
# letters give polynomial gcds. Here they are the number-theory functions of any count of integers.
def _safe_gcd(*args):
    return sp.Integer(functools.reduce(sp.igcd, _integer_args("gcd", args)))


def _safe_lcm(*args):
    return sp.Integer(functools.reduce(sp.ilcm, _integer_args("lcm", args)))


def _safe_binomial(n, k, **kwargs):
    mn, mk = _magnitude(n), _magnitude(k)
    if mn is not None and mk is not None and (mn > 10**12 or min(mk, abs(mn - mk)) > MAX_FACTORIAL_ARG):
        raise MathParseError("binomial coefficient too large")
    return sp.binomial(n, k, **kwargs)


def _log10(x, **kwargs):
    return sp.log(x, 10, **kwargs)


FUNCTIONS: dict[str, sp.Basic] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sec": sp.sec,
    "csc": sp.csc,
    "cot": sp.cot,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "arcsin": sp.asin,
    "arccos": sp.acos,
    "arctan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "ln": sp.log,
    "log": sp.log,
    "lg": _log10,  # base 10; a plain "log" read as base 10 (logs.py)
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "factorial": _safe_factorial,
    "binomial": _safe_binomial,
    "gcd": _safe_gcd,
    "lcm": _safe_lcm,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "ceil": sp.ceiling,
}
_MULTI_ARG = ("binomial", "gcd", "lcm", "log")
CONSTANTS: dict[str, sp.Basic] = {"pi": sp.pi, "oo": sp.oo}
# Greek letters used as unknowns (angles): one symbol each, never a product of letters.
GREEK = ("theta", "alpha", "beta", "phi")

_KNOWN_NAMES = sorted([*FUNCTIONS, *CONSTANTS, *GREEK], key=len, reverse=True)
_FUNC_ALT = "|".join(sorted(FUNCTIONS, key=len, reverse=True))

_ALLOWED_CHARS = re.compile(r"^[0-9A-Za-z\s+\-*/^().,]*$")
_BAD_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")
_LONG_NUMBER = re.compile(rf"\d{{{MAX_NUMBER_DIGITS + 1},}}")
_ADJACENT_NUMBERS = re.compile(r"\d\.?\s+\.?\d")
_LETTER_RUN = re.compile(r"[A-Za-z]+")

# A "simple argument" that may follow a function name without parentheses: ``sin x``,
# ``ln 2x``, ``cos x^2``, ``sqrt 5``.
_SIMPLE_ARG = (
    r"(?:\d+(?:\.\d+)?\s*)?(?:theta|alpha|beta|phi|pi|[A-Za-z])(?![A-Za-z(])(?:\s*\^\s*(?:\d+|\([^()]*\)))?"
    r"|\d+(?:\.\d+)?(?![\d.])"
)
_FUNC_POW_SIMPLE = re.compile(
    rf"(?<![A-Za-z])({_FUNC_ALT})\s*\^\s*(\d+|\([^()]*\))\s+({_SIMPLE_ARG})"
)
_FUNC_POW_PAREN = re.compile(rf"(?<![A-Za-z])({_FUNC_ALT})\s*\^\s*(\d+|\([^()]*\))\s*\(")
_FUNC_SIMPLE = re.compile(rf"(?<![A-Za-z])({_FUNC_ALT})\s+({_SIMPLE_ARG})")

_TRANSFORMS = (
    auto_symbol,
    repeated_decimals,
    auto_number,
    convert_xor,
    implicit_multiplication,
    implicit_application,
    function_exponentiation,
)

_SAFE_GLOBALS_TEMPLATE = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
    "Add": sp.Add,
    "Mul": sp.Mul,
    "Pow": sp.Pow,
}


def _split_identifiers(text: str) -> str:
    """Split letter runs into known names and single-letter variables: ``xsinx`` -> ``x sin x``."""

    def split(m: re.Match) -> str:
        run = m.group(0)
        tokens: list[str] = []
        i = 0
        while i < len(run):
            for name in _KNOWN_NAMES:
                if run.startswith(name, i):
                    tokens.append(name)
                    i += len(name)
                    break
            else:
                tokens.append(run[i])
                i += 1
        return " " + " ".join(tokens) + " "

    return re.sub(r"\s+", " ", _LETTER_RUN.sub(split, text)).strip()


def _matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise MathParseError("unbalanced parentheses")


def _apply_function_conventions(text: str) -> str:
    """Make implicit function application explicit using textbook conventions.

    ``sin^2 x`` -> ``(sin(x))^(2)``, ``sin^2(x+1)`` -> ``(sin(x+1))^(2)``,
    ``sin x cos x`` -> ``sin(x) cos(x)``, ``ln 2x`` -> ``ln(2x)``.
    """
    text = _FUNC_POW_SIMPLE.sub(lambda m: f"({m.group(1)}({m.group(3)}))^({m.group(2)})", text)
    for _ in range(20):
        m = _FUNC_POW_PAREN.search(text)
        if not m:
            break
        open_idx = m.end() - 1
        close_idx = _matching_paren(text, open_idx)
        arg = text[open_idx + 1 : close_idx]
        text = (
            text[: m.start()] + f"({m.group(1)}({arg}))^({m.group(2)})" + text[close_idx + 1 :]
        )
    for _ in range(20):
        new = _FUNC_SIMPLE.sub(lambda m: f"{m.group(1)}({m.group(2)})", text)
        if new == text:
            break
        text = new
    return text


def _local_namespace(variables: frozenset[str]) -> dict[str, sp.Basic]:
    ns: dict[str, sp.Basic] = {}
    for letter in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
        ns[letter] = sp.Symbol(letter)
    if "e" not in variables:
        ns["e"] = sp.E
    ns.update(FUNCTIONS)
    ns.update(CONSTANTS)
    ns.update({name: sp.Symbol(name) for name in GREEK})
    return ns


def _guard_tree(expr: sp.Basic) -> None:
    """Reject expressions that would be expensive to evaluate. Runs on an unevaluated tree."""
    for count, node in enumerate(sp.postorder_traversal(expr), start=1):
        if count > MAX_NODES:
            raise MathParseError("expression too large")
        if isinstance(node, sp.Pow):
            exponent = node.exp
            if not exponent.free_symbols:
                try:
                    magnitude = abs(complex(sp.N(exponent, 15)))
                except (TypeError, ValueError) as exc:
                    raise MathParseError("non-numeric exponent") from exc
                if magnitude > MAX_POW_EXPONENT:
                    raise MathParseError(f"exponent too large (|{magnitude:g}| > {MAX_POW_EXPONENT})")


def prepare(text: str, variables: frozenset[str] = frozenset()) -> str:
    """Normalize and validate ``text``; return the string that is safe to hand to SymPy."""
    if text is None:
        raise MathParseError("empty expression")
    expr = normalize_expression(text)
    if not expr:
        raise MathParseError("empty expression")
    if len(expr) > MAX_EXPR_CHARS:
        raise MathParseError("expression too long")
    if "°" in expr:
        expr = _degrees_to_radians(expr)
    if not _ALLOWED_CHARS.match(expr):
        bad = sorted({c for c in expr if not re.match(r"[0-9A-Za-z\s+\-*/^().,]", c)})
        raise MathParseError(f"disallowed characters: {''.join(bad)!r}")
    if _BAD_DOT.search(expr):
        raise MathParseError("'.' is only allowed inside decimal numbers")
    if _LONG_NUMBER.search(expr):
        raise MathParseError("numeric literal too long")
    if _ADJACENT_NUMBERS.search(expr):
        # "2009 1005 - 2" is two numbers that prose extraction ran together, never a product.
        raise MathParseError("two numbers side by side")
    if "**" in expr:
        expr = expr.replace("**", "^")
    expr = _split_identifiers(expr)
    expr = _apply_function_conventions(expr)
    if expr.count("(") != expr.count(")"):
        raise MathParseError("unbalanced parentheses")
    _check_commas(expr)
    return expr


_DEGREE_OPERAND = re.compile(r"(?:\d+(?:\.\d+)?|(?<![A-Za-z])(?:theta|alpha|beta|phi|[A-Za-z]))\s*$")


def _degrees_to_radians(expr: str) -> str:
    """``30°`` -> ``(30*pi/180)``, ``x°`` -> ``(x*pi/180)``, ``(x + 30)°`` -> ``((x + 30)*pi/180)``."""
    while "°" in expr:
        at = expr.index("°")
        head = expr[:at].rstrip()
        if head.endswith(")"):
            depth, start = 0, len(head) - 1
            while start >= 0:
                depth += {")": 1, "(": -1}.get(head[start], 0)
                if depth == 0:
                    break
                start -= 1
            if start < 0:
                raise MathParseError("unbalanced parentheses")
        else:
            m = _DEGREE_OPERAND.search(head)
            if not m:
                raise MathParseError("degree sign without a number")
            start = m.start()
        expr = f"{head[:start]}({head[start:]}*pi/180){expr[at + 1:]}"
    return expr


def _check_commas(expr: str) -> None:
    """A comma may only separate the arguments of binomial / gcd / lcm (no tuples, no lists)."""
    stack: list[bool] = []
    for i, ch in enumerate(expr):
        if ch == "(":
            head = re.search(r"([A-Za-z]+)\s*$", expr[:i])
            stack.append(bool(head) and head.group(1) in _MULTI_ARG)
        elif ch == ")":
            if stack:
                stack.pop()
        elif ch == "," and not (stack and stack[-1]):
            raise MathParseError("comma outside a function's argument list")


@lru_cache(maxsize=4096)
def _parse_unevaluated(prepared: str, variables: frozenset[str]) -> sp.Basic:
    local_ns = _local_namespace(variables)
    try:
        unevaluated = parse_expr(
            prepared,
            local_dict=dict(local_ns),
            global_dict=dict(_SAFE_GLOBALS_TEMPLATE),
            transformations=_TRANSFORMS,
            evaluate=False,
        )
    except MathParseError:
        raise
    except Exception as exc:  # SyntaxError, TokenError, TypeError, SympifyError ...
        raise MathParseError(f"could not parse: {type(exc).__name__}") from exc
    if not isinstance(unevaluated, sp.Basic):
        raise MathParseError("not a math expression")
    _guard_tree(unevaluated)
    return unevaluated


@lru_cache(maxsize=4096)
def _parse_cached(prepared: str, variables: frozenset[str]) -> sp.Expr:
    local_ns = _local_namespace(variables)
    _parse_unevaluated(prepared, variables)
    try:
        result = parse_expr(
            prepared,
            local_dict=dict(local_ns),
            global_dict=dict(_SAFE_GLOBALS_TEMPLATE),
            transformations=_TRANSFORMS,
            evaluate=True,
        )
    except Exception as exc:
        raise MathParseError(f"could not evaluate: {type(exc).__name__}") from exc
    if not isinstance(result, sp.Expr):
        raise MathParseError("not a scalar expression")
    if any(isinstance(f, sp.core.function.AppliedUndef) for f in result.atoms(sp.Function)):
        raise MathParseError("unknown function")
    return result


def parse_math(text: str, variables: frozenset[str] | set[str] | tuple = frozenset()) -> sp.Expr:
    """Parse ``text`` into a SymPy expression, or raise ``MathParseError``.

    ``variables`` names letters that must be treated as variables even when they would
    otherwise be constants (only ``e`` is affected).
    """
    variables = frozenset(variables)
    return _parse_cached(prepare(text, variables), variables)


def parse_structure(text: str, variables: frozenset[str] | set[str] | tuple = frozenset()) -> sp.Basic:
    """The expression as written, without SymPy's automatic simplification: ``(x - 1)(x + 1)/(x - 1)``
    stays a quotient instead of becoming ``x + 1``. Used to tell written forms apart."""
    variables = frozenset(variables)
    return _parse_unevaluated(prepare(text, variables), variables)


_RELATION_SPLIT = re.compile(r"(?<![<>!=])=(?!=)")


def parse_relation(text: str, variables=frozenset()) -> tuple[sp.Expr, sp.Expr]:
    """Parse ``lhs = rhs`` into a pair of expressions."""
    parts = _RELATION_SPLIT.split(text)
    if len(parts) != 2:
        raise MathParseError("expected exactly one '='")
    lhs, rhs = parts
    return parse_math(lhs, variables), parse_math(rhs, variables)
