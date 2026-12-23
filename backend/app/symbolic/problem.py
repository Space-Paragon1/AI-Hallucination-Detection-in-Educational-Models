"""Understand the *question*: what kind of problem is it, and what is the ground truth?

Supported problem kinds
-----------------------
``equation``           one equation in one unknown (linear, quadratic, rational, ...), any letter
``system``             n equations in n unknowns
``derivative``         d/dx, "derivative of", "differentiate", f'(x), higher order, at a point
``integral``           indefinite integrals (∫ ... dx, "integral of", "antiderivative")
``definite_integral``  ∫_a^b, "from a to b"
``limit``              lim_{x->a}, "limit of ... as x approaches a", one-sided, at ±∞
``evaluate``           numeric expressions ("Evaluate 3(4-7)+2")
``simplify``           algebraic expressions to simplify / expand / factor
``inequality``         one inequality in one variable, or a system of them joined by "and" (see
                       ``verifiers/inequality.py``)
``trig``               a trigonometric equation, on an interval or in general, in radians or degrees
                       (see ``trig.py``)
``value``              one number computed from the question: number theory, goals on equations
                       and systems, function evaluation, extreme values (see ``value.py``)
``matrix``             a determinant, inverse, transpose, trace, rank, eigenvalues or matrix expression
                       (see ``matrix.py``)
``identity``           "Prove / show / verify that L = R" for an algebraic or trigonometric identity
                       (see ``verifiers/identity.py``)
``word``               a word problem with an accepted LLM translation into equations (see ``word.py``);
                       only ``core/analysis.py`` builds it, never ``parse_problem``
``unknown``            anything else (word problems, proofs, ...)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import sympy as sp

from backend.app.symbolic.extract import extract_math_spans
from backend.app.symbolic.normalize import normalize_text, strip_trailing_punctuation
from backend.app.symbolic.parser import (
    CONSTANTS,
    FUNCTIONS,
    GREEK,
    MathParseError,
    parse_math,
    parse_relation,
)

CALCULUS_KINDS = {"derivative", "integral", "definite_integral", "limit"}
ALGEBRA_KINDS = {"equation", "system", "simplify", "inequality", "trig", "matrix", "identity"}
INEQUALITY_OPS = ("<=", ">=", "<", ">")
_INEQUALITY_SPLIT = re.compile(r"(<=|>=|<|>)")


@dataclass(frozen=True)
class Problem:
    kind: str
    raw: str = ""
    variable: sp.Symbol | None = None
    variables: tuple[sp.Symbol, ...] = ()
    equations: tuple[tuple[sp.Expr, sp.Expr], ...] = ()
    expr: sp.Expr | None = None
    order: int = 1
    at_point: sp.Expr | None = None
    bounds: tuple[sp.Expr, sp.Expr] | None = None
    point: sp.Expr | None = None
    direction: str = "+-"
    note: str = ""
    goal: str = ""  # for expressions: evaluate | simplify | expand | factor
    letters: frozenset[str] = field(default_factory=frozenset)
    # Inequalities: (lhs, op, rhs) with op in INEQUALITY_OPS; a compound "a < x + 1 <= b" has two.
    relations: tuple[tuple[sp.Expr, str, sp.Expr], ...] = ()
    # A system of inequalities: how many of ``relations`` each inequality contributes, in order ((1, 2) for
    # "x > 0 and -3 < 2x + 1 <= 7"). Empty for a single inequality.
    groups: tuple[int, ...] = ()
    # Value problems: the expression whose value (or largest / smallest value) is asked for.
    target: sp.Expr | None = None
    # Trigonometric equations: the angle unit ("rad" or "deg"), the interval the solutions are restricted
    # to (None: every solution), and the equation and interval as written.
    unit: str = ""
    interval: sp.Interval | None = None
    text: str = ""
    # Kind-specific data that does not fit the fields above (matrices: a ``MatrixTask``).
    payload: object = field(default=None, compare=False, hash=False)

    @property
    def domain(self) -> str:
        if self.kind in CALCULUS_KINDS:
            return "calculus"
        if self.kind in ALGEBRA_KINDS:
            return "algebra"
        if self.kind == "evaluate":
            return "arithmetic"
        if self.kind == "word":
            return "word_problem"
        return "unknown"

    def describe(self) -> str:
        if self.kind == "equation":
            lhs, rhs = self.equations[0]
            return f"Solve {sp.sstr(lhs)} = {sp.sstr(rhs)} for {self.variable}"
        if self.kind == "system":
            return f"Solve a system of {len(self.equations)} equations"
        if self.kind == "inequality":
            texts, start = [], 0
            for n in self.groups or (len(self.relations),):
                group = self.relations[start : start + n]
                parts = [sp.sstr(group[0][0])]
                for _, op, rhs in group:
                    parts += [op, sp.sstr(rhs)]
                texts.append(" ".join(parts))
                start += n
            return f"Solve {'the system ' if self.groups else ''}{', '.join(texts)} for {self.variable}"
        if self.kind == "value":
            return f"Find the {self.goal}"
        if self.kind == "word":
            return f"Word problem, translated into equations{' by ' + self.note if self.note else ''}"
        if self.kind == "matrix":
            from backend.app.symbolic.matrix import describe_task

            return describe_task(self.payload)
        if self.kind == "identity":
            from backend.app.symbolic.equivalence import tidy_math

            return f"Prove {tidy_math(self.text)}"
        if self.kind == "trig":
            from backend.app.symbolic.equivalence import tidy_math
            from backend.app.symbolic.trig import interval_text

            where = f" for {interval_text(self.interval, self.variable.name, self.unit)}" if self.interval is not None else " (every solution)"
            return f"Solve {tidy_math(self.text)}{where}"
        if self.expr is not None:
            return f"{self.kind.replace('_', ' ').capitalize()} of {sp.sstr(self.expr)}"
        return self.kind


_WRT = r"(?:\s+(?:with\s+respect\s+to|w\.?r\.?t\.?)\s+(?P<v>[a-z]))?"
_TRAILING_PROSE = re.compile(
    r"\s*(?:[?.]|(?<![0-9)])!|,?\s+(?:and|then|please|show|explain|giving|using|by|for\s+all|where)\b.*)$", re.I
)


def _clean_expr_text(text: str) -> str:
    text = text.strip()
    text = strip_trailing_punctuation(_TRAILING_PROSE.sub("", text).strip())
    # f(x) = ..., y = ...  -> right-hand side
    m = re.match(r"^(?:[a-zA-Z]\s*\(\s*[a-z]\s*\)|y)\s*=\s*(.+)$", text)
    if m:
        text = m.group(1).strip()
    # Strip one layer of wrapping brackets: (expr) / [expr]
    if text[:1] in "([" and _wrapped(text):
        text = text[1:-1].strip()
    return text


def _wrapped(text: str) -> bool:
    depth = 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth == 0 and i != len(text) - 1:
                return False
    return depth == 0


def _symbol_for(expr: sp.Expr, preferred: str | None) -> sp.Symbol | None:
    if preferred:
        return sp.Symbol(preferred)
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    if len(syms) == 1:
        return syms[0]
    for name in ("x", "t", "u", "y"):
        if sp.Symbol(name) in expr.free_symbols:
            return sp.Symbol(name)
    return sp.Symbol("x") if not syms else None


def _parse_point(text: str) -> tuple[sp.Expr, str]:
    text = text.strip()
    while True:  # trailing punctuation and closing brackets, but never a factorial "!"
        trimmed = strip_trailing_punctuation(text).rstrip(")}")
        if trimmed == text:
            break
        text = trimmed
    direction = "+-"
    m = re.match(r"^(.*?)\s*\^?\s*\(?\s*([+-])\s*\)?$", text)
    if m and m.group(1) and not re.fullmatch(r"[+-]?\s*oo", text.replace(" ", "")):
        text, direction = m.group(1), m.group(2)
    return parse_math(text), direction


def _definition_expr(q: str) -> tuple[str, str | None] | None:
    """``f(x) = <expr>`` or ``y = <expr>`` defined somewhere in the question."""
    m = re.search(
        r"\b(?:[fghyFGH])\s*\(\s*(?P<v>[a-z])\s*\)\s*=\s*(?P<e>.+?)(?:[,;]|\.\s|\.$|\?|\s+(?:find|what|compute|determine|evaluate)\b|$)",
        q,
        re.I,
    )
    if m:
        return m.group("e"), m.group("v")
    m = re.search(r"\by\s*=\s*(?P<e>.+?)(?:[,;]|\.\s|\.$|\?|\s+(?:find|what|compute)\b|$)", q, re.I)
    if m:
        return m.group("e"), None
    return None


def _parse_derivative(q: str) -> Problem | None:
    ql = q.lower()
    if not re.search(r"derivative|differentiate|d\s*\^?\(?\d?\)?\s*/\s*d\s*[a-z]|f\s*'+\s*\(|y\s*'|\bdy\s*/\s*dx", ql):
        return None
    order = 1
    if re.search(r"second\s+derivative|d\s*\^\s*\(?2\)?\s*/|f\s*''\s*\(|y\s*''", ql):
        order = 2
    elif re.search(r"third\s+derivative|d\s*\^\s*\(?3\)?\s*/|f\s*'''\s*\(", ql):
        order = 3

    expr_text, var = None, None
    m = re.search(r"d\s*(?:\^\s*\(?\d\)?)?\s*/\s*d\s*(?P<v>[a-z])\s*(?:\^\s*\(?\d\)?)?\s*(?P<e>.+)$", q, re.I)
    if m and m.group("e").strip() and not re.match(r"^\s*(?:if|when|for|of)\b", m.group("e"), re.I):
        expr_text, var = m.group("e"), m.group("v")
    if expr_text is None:
        m = re.search(r"(?:derivative|differentiate)\s*(?:of)?\s*:?\s*(?P<e>.+?)" + _WRT + r"\s*[?.]?$", q, re.I)
        if m:
            expr_text, var = m.group("e"), m.group("v")
    if expr_text is not None:
        cleaned = _clean_expr_text(expr_text)
        # "derivative of f(x) if f(x) = ..."  -> use the definition
        if re.fullmatch(r"[a-zA-Z]\s*\(\s*[a-z]\s*\)|y", cleaned) or re.search(r"\b(?:if|when|where)\b", cleaned):
            definition = _definition_expr(q)
            if definition:
                expr_text, var = definition[0], var or definition[1]
                cleaned = _clean_expr_text(expr_text)
        expr_text = cleaned
    else:
        definition = _definition_expr(q)
        if not definition:
            return Problem("unknown", raw=q, note="derivative without a parseable expression")
        expr_text, var = _clean_expr_text(definition[0]), definition[1]

    at_point = None
    mp = re.search(r"\s+at\s+[a-z]\s*=\s*(?P<p>[^\s,?]+)\s*$", expr_text)
    if mp:
        expr_text = expr_text[: mp.start()]
    mp2 = re.search(r"\bat\s+[a-z]\s*=\s*(?P<p>-?[\w./()]+)", q) or re.search(
        r"\b[fgh]\s*'+\s*\(\s*(?P<p>-?[\d./]+)\s*\)", q
    )
    try:
        expr = parse_math(expr_text, {var} if var else set())
        if mp2:
            at_point = parse_math(mp2.group("p"))
    except MathParseError as exc:
        return Problem("unknown", raw=q, note=f"derivative expression: {exc}")
    symbol = _symbol_for(expr, var)
    if symbol is None:
        return Problem("unknown", raw=q, note="ambiguous differentiation variable")
    return Problem("derivative", raw=q, variable=symbol, expr=expr, order=order, at_point=at_point)


_BOUND = r"(?:\{(?P<{n}1>[^}]*)\}|\((?P<{n}2>[^)]*)\)|(?P<{n}3>-?[\w.]+))"


def _bound_pattern(name: str) -> str:
    return _BOUND.replace("{n}", name)


def _parse_integral(q: str) -> Problem | None:
    ql = q.lower()
    if not re.search(r"∫|integral|integrate|antiderivative|anti-derivative", ql):
        return None
    bounds = None
    rest = q
    m = re.search(r"∫\s*_\s*" + _bound_pattern("a") + r"\s*\^\s*" + _bound_pattern("b"), q)
    if m:
        a = next(g for g in (m.group("a1"), m.group("a2"), m.group("a3")) if g is not None)
        b = next(g for g in (m.group("b1"), m.group("b2"), m.group("b3")) if g is not None)
        bounds = (a, b)
        rest = q[m.end() :]
    else:
        mb = re.search(
            r"\b(?:from|between)\s+(?:[a-z]\s*=\s*)?(?P<a>-?[\w./()]+)\s+(?:to|and)\s+(?:[a-z]\s*=\s*)?(?P<b>-?[\w./()]+)|\bon\s+\[\s*(?P<c>[^,\]]+),\s*(?P<d>[^\]]+)\]",
            q,
            re.I,
        )
        if mb:
            bounds = (mb.group("a") or mb.group("c"), mb.group("b") or mb.group("d"))
            rest = q[: mb.start()] + q[mb.end() :]
        m2 = re.search(r"∫", rest)
        if m2:
            rest = rest[m2.end() :]
        else:
            m3 = re.search(r"(?:integral|integrate|antiderivative|anti-derivative)\s*(?:of)?\s*:?\s*", rest, re.I)
            rest = rest[m3.end() :] if m3 else rest

    var = None
    md = re.search(r"\s*\bd\s*(?P<v>[a-z])\b\s*(?:[?.,]|$|\s)", rest) or re.search(r"(?<=[\w)])d(?P<v>[a-z])\s*(?:[?.,]|$)", rest)
    if md:
        var = md.group("v")
        expr_text = rest[: md.start()]
    else:
        mw = re.search(r"\s+(?:with\s+respect\s+to|w\.?r\.?t\.?)\s+(?P<v>[a-z])", rest, re.I)
        if mw:
            var = mw.group("v")
            expr_text = rest[: mw.start()]
        else:
            expr_text = rest
    expr_text = _clean_expr_text(expr_text)
    try:
        expr = parse_math(expr_text, {var} if var else set())
        parsed_bounds = (parse_math(bounds[0]), parse_math(bounds[1])) if bounds else None
    except MathParseError as exc:
        return Problem("unknown", raw=q, note=f"integral: {exc}")
    symbol = _symbol_for(expr, var)
    if symbol is None:
        return Problem("unknown", raw=q, note="ambiguous integration variable")
    if parsed_bounds:
        return Problem("definite_integral", raw=q, variable=symbol, expr=expr, bounds=parsed_bounds)
    return Problem("integral", raw=q, variable=symbol, expr=expr)


_SYSTEM_SIZE = re.compile(r"\b\d\s*(?:x|×|\*|by|-by-)\s*\d\s+(?=(?:linear\s+)?system\b)", re.I)  # "the 3x3 linear system"
_PROSE_IN_EXPR = re.compile(r"\b(?:of|the|as|when|for|where|and|is|at|by|with)\b", re.I)


def _parse_limit(q: str) -> Problem | None:
    if not re.search(r"\blim(?:it)?(?![a-z])", q, re.I):
        return None
    patterns = [
        r"lim\s*_?\s*[{(]?\s*(?P<v>[a-z])\s*->\s*(?P<p>[^}\s]+?)\s*[})]?\s+(?:of\s+)?(?P<e>.+)$",
        r"lim\s*_?\s*\{\s*(?P<v>[a-z])\s*->\s*(?P<p>[^}]+)\}\s*(?:of\s+)?(?P<e>.+)$",
        r"limit\s+of\s+(?P<e>.+?)\s+as\s+(?P<v>[a-z])\s+(?:->|approaches|goes\s+to|tends\s+to)\s+(?P<p>.+?)\s*[?.]?$",
        r"limit\s+as\s+(?P<v>[a-z])\s+(?:->|approaches|goes\s+to|tends\s+to)\s+(?P<p>\S+?)\s*,?\s+of\s+(?P<e>.+)$",
    ]
    for pattern in patterns:
        m = re.search(pattern, q, re.I)
        if not m:
            continue
        expr_text = _clean_expr_text(m.group("e"))
        if _PROSE_IN_EXPR.search(expr_text):
            # "of", "the", "as" inside the expression would be parsed as products of letters (o*f).
            return Problem("unknown", raw=q, note="limit expression mixed with prose")
        try:
            var = m.group("v")
            expr = parse_math(expr_text, {var})
            point, direction = _parse_point(m.group("p"))
        except MathParseError as exc:
            return Problem("unknown", raw=q, note=f"limit: {exc}")
        return Problem("limit", raw=q, variable=sp.Symbol(var), expr=expr, point=point, direction=direction)
    return Problem("unknown", raw=q, note="limit without a parseable expression")


def _parse_evaluate(q: str) -> Problem | None:
    m = re.search(
        r"^(?:please\s+)?(?P<verb>evaluate|compute|calculate|simplify|expand|factor(?:\s+(?:completely|fully))?(?:\s+over\s+the\s+integers)?|rationalize(?:\s+the\s+denominator(?:\s+of)?)?|find\s+the\s+value\s+of|what\s+is)\s*(?:the\s+(?:expression|fraction))?\s*:?\s*(?P<e>.+?)\s*[?.]?$",
        q.strip(),
        re.I,
    )
    if not m:
        spans = [s for s in extract_math_spans(q) if "=" not in s and re.search(r"[-+*/^]", s)]
        if len(spans) != 1:
            return None
        expr_text, verb = spans[0], "evaluate"
    else:
        expr_text, verb = m.group("e"), m.group("verb").lower()
        expr_text = re.sub(r"^(?:and\s+(?:simplify|evaluate|combine\s+like\s+terms)\s*:?\s*)", "", expr_text.strip(), flags=re.I)
        spans = [s for s in extract_math_spans(expr_text) if s]
        if spans and " ".join(spans) != expr_text.strip().rstrip(".?"):
            core = max(spans, key=len)
            prose = re.sub(r"\s+", " ", expr_text.replace(core, " ")).strip(" .?:")
            # "What is the area of a circle with radius 3?" is a word problem, not an expression.
            if len(prose.split()) > 3 or not re.search(r"[-+*/^()]|sqrt|sin|cos|tan|ln|log|lg|exp", core):
                return None
            expr_text = core
    if "=" in expr_text:
        return None
    try:
        expr = parse_math(_clean_expr_text(expr_text))
    except MathParseError:
        return None
    if verb.startswith("rationalize") or re.search(r"\brationaliz", q, re.I):
        if expr.free_symbols:
            return Problem("unknown", raw=q, note="rationalizing an expression with letters")
        return Problem("evaluate", raw=q, expr=expr, goal="rationalize")
    goal = "factor" if verb.startswith("factor") else "expand" if verb == "expand" else "simplify"
    if expr.free_symbols:
        return Problem("simplify", raw=q, expr=expr, variables=tuple(sorted(expr.free_symbols, key=lambda s: s.name)), goal=goal)
    return Problem("evaluate", raw=q, expr=expr, goal="evaluate")


# What may separate the inequalities of a system: "x > 1 and x < 5", "x > 1, x < 5", a cases block.
_CONJUNCTION = re.compile(r"\s*(?:,|;|\\\\|&)?\s*(?:and\s+)?(?:&\s*)?", re.I)


def inequality_relations(text: str, spans: list[str]) -> tuple[sp.Symbol, tuple, tuple[int, ...]] | str:
    """The relations of one inequality or a system of them, written as ``spans`` of ``text``: (unknown,
    relations, relations per inequality), or the reason they cannot be read."""
    explicit = re.search(r"\b(?:for|solve\s+for)\s+(?P<v>[a-z])\b", text, re.I)
    letters = {explicit.group("v")} if explicit else set()
    relations: list[tuple[sp.Expr, str, sp.Expr]] = []
    groups: list[int] = []
    pos = 0
    for k, span in enumerate(spans):
        at = text.find(span, pos)
        if k and (at < 0 or not _CONJUNCTION.fullmatch(text[pos:at])):
            return "inequalities joined by something other than 'and'"
        pos = at + len(span) if at >= 0 else pos
        parts = _INEQUALITY_SPLIT.split(span)
        sides, ops = [p.strip() for p in parts[0::2]], parts[1::2]
        if len(ops) > 2 or not all(sides):
            return "inequality chain not supported"
        if len(ops) == 2 and {ops[0][0], ops[1][0]} != {"<"} and {ops[0][0], ops[1][0]} != {">"}:
            return "inequality chain in mixed directions"
        try:
            exprs = [parse_math(s, letters) for s in sides]
        except MathParseError as exc:
            return f"inequality: {exc}"
        if len(ops) == 2 and (exprs[0].free_symbols or exprs[2].free_symbols):
            return "compound inequality with the unknown outside the middle"
        relations += [(exprs[i], ops[i], exprs[i + 1]) for i in range(len(ops))]
        groups.append(len(ops))
    symbols = set().union(*((lhs - rhs).free_symbols for lhs, _, rhs in relations))
    if len(symbols) != 1 or (explicit and sp.Symbol(explicit.group("v")) not in symbols):
        return "inequality without a single unknown"
    return next(iter(symbols)), tuple(relations), tuple(groups) if len(groups) > 1 else ()


def _parse_inequality(q: str) -> Problem | None:
    """One inequality in one variable (``2x + 3 < 7``, ``|x - 1| >= 2``, ``-3 < 2x + 1 <= 7``), or a system
    of them joined by "and" (``x + 1 > 3 and 2x - 1 <= 9``)."""
    if _EQUATION_SIGN.search(q) or "->" in q:
        return None
    spans = [s for s in extract_math_spans(q) if _INEQUALITY_SPLIT.search(s)]
    if not spans:
        return None
    if len(spans) > 4:
        return Problem("unknown", raw=q, note="too many inequalities")
    read = inequality_relations(q, spans)
    if isinstance(read, str):
        return Problem("unknown", raw=q, note=read)
    var, relations, groups = read
    return Problem("inequality", raw=q, variable=var, variables=(var,), relations=relations, groups=groups)


def _parse_trig(q: str) -> Problem | None:
    """A trigonometric equation in one unknown, with or without an interval (see ``trig.py``)."""
    from backend.app.symbolic.trig import TRIG_NAME, TrigAbstain, read_equation

    if not TRIG_NAME.search(q) or not _EQUATION_SIGN.search(q):
        return None
    spans = [s for s in extract_math_spans(q) if _EQUATION_SIGN.search(s)]
    if len(spans) != 1:
        return None
    explicit = re.search(r"\b(?:for|solve\s+for)\s+(?P<v>theta|alpha|beta|phi|[a-z])\b(?!\s*=)", q, re.I)
    try:
        eq = read_equation(q, spans[0], explicit.group("v") if explicit else None)
    except (TrigAbstain, MathParseError, ValueError, TypeError) as exc:
        return Problem("unknown", raw=q, note=f"trigonometric equation: {exc}")
    if eq is None:
        return None
    goal = "interval" if eq.domain is not None else "general" if eq.general else "solve"
    return Problem(
        "trig", raw=q, variable=eq.var, variables=(eq.var,), equations=((eq.lhs, eq.rhs),), goal=goal, unit=eq.unit,
        interval=eq.domain.interval if eq.domain else None, note=eq.domain.text if eq.domain else "",
        text=re.sub(r"\s+", " ", strip_trailing_punctuation(spans[0].strip())),
    )


_PROVE = re.compile(
    r"^\s*(?:prove|show|verify|demonstrate|establish)\s+(?:that\s+|the\s+(?:following\s+)?(?:trigonometric\s+|algebraic\s+)?"
    r"identity\s*:?\s*(?:that\s+)?|the\s+following\s*:?\s*)?(?P<body>.+?)\s*"
    r"(?:,?\s*(?:for\s+(?:all|every|any)\s+(?:real\s+)?(?:numbers?\s+|values?\s+(?:of\s+)?)?[a-z](?:\s*(?:,|and)\s*[a-z])*"
    r"(?:\s+(?:where|for\s+which)\s+(?:both\s+sides\s+are|it\s+is|the\s+expressions?\s+(?:is|are))\s+defined)?"
    r"|(?:is|holds)\s+(?:an\s+identity|true|for\s+all\s+[a-z]))\s*)?[.!]?\s*$",
    re.I,
)


def _parse_identity(q: str) -> Problem | None:
    """"Prove that (a + b)^2 - (a - b)^2 = 4ab", "Verify the identity sin^2 x / (1 - cos x) = 1 + cos x"."""
    m = _PROVE.match(q)
    if not m:
        return None
    body = m.group("body").strip().rstrip(".:")
    if body.count("=") != 1 or re.search(r"[<>≠]|\b(?:if|then|when|where|is|are|integer|divisible|prime|odd|even)\b", body, re.I):
        return Problem("unknown", raw=q, note="proof of a statement that is not an identity between two expressions")
    lhs_text, rhs_text = body.split("=")
    try:
        lhs, rhs = parse_math(lhs_text), parse_math(rhs_text)
    except MathParseError as exc:
        return Problem("unknown", raw=q, note=f"identity: {exc}")
    symbols = tuple(sorted((lhs - rhs).free_symbols | lhs.free_symbols | rhs.free_symbols, key=lambda s: s.name))
    if not symbols or len(symbols) > 3:
        return Problem("unknown", raw=q, note="identity without one to three variables")
    if sp.Symbol("i") in symbols:
        return Problem("unknown", raw=q, note="complex numbers are not supported")
    return Problem("identity", raw=q, variables=symbols, variable=symbols[0] if len(symbols) == 1 else None,
                   equations=((lhs, rhs),), text=f"{lhs_text.strip()} = {rhs_text.strip()}")


def _parse_equations(q: str) -> Problem | None:
    if "=" not in q:
        return None
    explicit = re.search(r"\b(?:for|find|solve\s+for)\s+(?P<v>[a-z])\b(?!\s*=)", q, re.I)
    var_name = explicit.group("v") if explicit else None
    body = q.split(":", 1)[1] if q.count(":") == 1 and "=" in q.split(":", 1)[1] else q
    spans = [s for s in extract_math_spans(body) if re.search(r"(?<![<>!])=(?!=)", s)]
    if not spans:
        return None
    letters = {var_name} if var_name else set()
    equations = []
    for span in spans:
        sides = re.split(r"(?<![<>!=])=(?!=)", span)
        if len(sides) < 2:
            continue
        try:
            equations.append(parse_relation(f"{sides[0]} = {sides[-1]}", letters))
        except MathParseError as exc:
            return Problem("unknown", raw=q, note=f"equation: {exc}")
    if not equations:
        return None
    symbols = set()
    for lhs, rhs in equations:
        symbols |= (lhs - rhs).free_symbols
    symbols_sorted = tuple(sorted(symbols, key=lambda s: s.name))
    if len(equations) == 1:
        if var_name:
            var = sp.Symbol(var_name)
            if symbols - {var}:
                return Problem("unknown", raw=q, note="literal equation with several letters")
        elif len(symbols) == 1:
            var = next(iter(symbols))
        else:
            return Problem("unknown", raw=q, note="equation with no single unknown")
        return Problem("equation", raw=q, variable=var, variables=(var,), equations=tuple(equations))
    if len(symbols_sorted) == len(equations) <= 4:
        return Problem("system", raw=q, variables=symbols_sorted, equations=tuple(equations))
    return Problem("unknown", raw=q, note="system with mismatched unknowns")


@lru_cache(maxsize=2048)
def parse_problem(question: str) -> Problem:
    # Matrix notation does not survive normalization, so matrix questions are read from the raw text.
    from backend.app.symbolic.matrix import parse_matrix_question

    matrix = parse_matrix_question(question)
    if isinstance(matrix, tuple):
        return Problem("unknown", raw=normalize_text(question), note=matrix[1])
    if matrix is not None:
        return Problem("matrix", raw=normalize_text(question), goal=matrix.goal, payload=matrix)
    q = normalize_text(question)
    q = _SYSTEM_SIZE.sub("", q)
    q = re.sub(r"^\s*solve\s*:\s*(?=(?:differentiate|compute|evaluate|find|integrate)\b)", "", q, flags=re.I)
    if not q:
        return Problem("unknown", raw=question, note="empty question")
    problem = Problem("unknown", raw=q, note="unsupported problem type")
    for parser in (_parse_identity, _parse_limit, _parse_integral, _parse_derivative, _parse_inequality, _parse_trig, _parse_equations,
                   _parse_evaluate):
        parsed = parser(q)
        if parsed is not None:
            problem = _scope_gate(parsed, q)
            break
    if problem.kind != "unknown":
        return problem
    # Only questions no other kind claims are tried as "value" problems, so they never change an
    # existing verdict. Imported here: value.py builds on this module.
    from backend.app.symbolic.value import parse_value

    value = parse_value(q)
    if value is None:
        return problem
    if value.kind == "unknown" and problem.note != "unsupported problem type":
        return problem  # keep the more specific reason
    return value


# ---------------------------------------------------------------------------
# Scope gate
# ---------------------------------------------------------------------------
# A verifier that solves the wrong problem is worse than one that abstains: it blocks correct answers
# and approves wrong ones with the authority of a proof. So a parsed problem is accepted only if every
# prose word of the question belongs to the instruction vocabulary of its kind. Anything else ("the
# minimum value of", "in the interval", "Let T = 3", "the product of x and y", a story) is a condition
# the verifier does not model, and the question is reported as unsupported.

_MATH_WORDS = {*FUNCTIONS, *CONSTANTS, *GREEK, "lim", "infinity", "inf", "infty"}
_COMMON_WORDS = {
    "the", "an", "of", "find", "what", "is", "compute", "calculate", "evaluate", "determine", "value",
    "please", "exact", "answer", "give", "your", "and", "express", "simplest", "form",
}
_KIND_WORDS = {
    "equation": {"solve", "for", "if", "all", "real", "solution", "solutions", "root", "roots", "satisfies",
                 "satisfy", "equation", "values", "numbers", "number", "which", "that", "following", "over"},
    "system": {"solve", "for", "if", "system", "equations", "following", "solution", "pair", "ordered", "values",
               "simultaneous", "simultaneously", "linear", "satisfy", "satisfies", "both", "that", "which"},
    "derivative": {"derivative", "derivatives", "differentiate", "with", "respect", "to", "for", "if", "where",
                   "given", "first", "second", "third", "order", "at", "function", "when"},
    "integral": {"integral", "integrate", "antiderivative", "indefinite", "with", "respect", "to", "for", "if",
                 "where", "given", "function", "general"},
    "definite_integral": {"integral", "integrate", "definite", "from", "to", "with", "respect", "over", "between",
                          "on", "for", "if", "where", "given", "function"},
    "limit": {"limit", "as", "approaches", "goes", "tends", "to", "when", "from", "left", "right", "negative",
              "positive", "function"},
    "evaluate": {"evaluate", "simplify", "expression", "numerical", "following", "rationalize", "denominator", "fraction", "by",
                 "rationalizing"},
    "inequality": {"solve", "for", "inequality", "inequalities", "all", "real", "values", "numbers", "number",
                   "which", "that", "such", "satisfy", "satisfies", "satisfying", "solution", "solutions", "set",
                   "interval", "notation", "write", "using", "in", "following", "system", "both", "simultaneously",
                   "begin", "end", "cases", "compound"},
    "simplify": {"simplify", "expand", "factor", "completely", "fully", "expression", "following", "multiply",
                 "out", "over", "integers", "polynomial"},
    "trig": {"solve", "for", "if", "all", "real", "solution", "solutions", "general", "values", "angle", "angles",
             "equation", "in", "on", "over", "within", "interval", "between", "where", "with", "such", "that",
             "which", "satisfy", "satisfies", "satisfying", "degrees", "degree", "radians", "radian", "numbers",
             "number", "following"},
}
_EQUATION_SIGN = re.compile(r"(?<![<>!])=(?!=)")
_LETTERS_ONLY = re.compile(r"[\s(),]*(?:\b[a-zA-Z]\b[\s(),]*)+")


def unmodelled_words(kind: str, normalized_question: str) -> list[str]:
    """Prose words of the question that the verifier for ``kind`` does not understand."""
    allowed = _COMMON_WORDS | _KIND_WORDS.get(kind, set())
    words = {w.lower() for w in re.findall(r"[A-Za-z]{2,}", normalized_question)}
    return sorted(w for w in words if w not in allowed and w not in _MATH_WORDS and not re.fullmatch(r"d[a-z]", w))


def _scope_gate(problem: Problem, q: str) -> Problem:
    if problem.kind in ("unknown", "identity"):
        return problem  # an identity question is matched as a whole by _PROVE
    extra = unmodelled_words(problem.kind, q)
    if extra:
        return Problem("unknown", raw=q, note="question has conditions the verifier does not model: " + ", ".join(extra[:6]))
    if problem.kind == "inequality":
        # "If x > 0, what is ..." or "where y = 3": anything besides the inequality is an unmodelled condition.
        stray = [s for s in extract_math_spans(q) if not _INEQUALITY_SPLIT.search(s) and not _LETTERS_ONLY.fullmatch(s)]
        if stray:
            return Problem("unknown", raw=q, note=f"question uses expressions outside its inequality: {stray[0]}")
    if problem.kind == "trig":
        # Besides the equation and its interval, only the name of the unknown may appear.
        rest = q.replace(problem.note, " ") if problem.note else q
        stray = [s for s in extract_math_spans(rest) if not _EQUATION_SIGN.search(s) and not _LETTERS_ONLY.fullmatch(s)
                 and s.strip() not in GREEK]
        if stray:
            return Problem("unknown", raw=q, note=f"question uses expressions outside its equation: {stray[0]}")
    if problem.kind in ("equation", "system"):
        # "If x = 3, what is x^2 + 1?" is an evaluation, not the equation x = 3.
        stray = [s for s in extract_math_spans(q) if not _EQUATION_SIGN.search(s) and not _LETTERS_ONLY.fullmatch(s)]
        if stray:
            return Problem("unknown", raw=q, note=f"question uses expressions outside its equations: {stray[0]}")
    symbols: set[sp.Symbol] = set(problem.expr.free_symbols) if problem.expr is not None else set()
    for lhs, rhs in problem.equations:
        symbols |= (lhs - rhs).free_symbols
    for lhs, _, rhs in problem.relations:
        symbols |= (lhs - rhs).free_symbols
    if sp.Symbol("i") in symbols and problem.variable != sp.Symbol("i"):
        return Problem("unknown", raw=q, note="complex numbers are not supported")
    return problem
