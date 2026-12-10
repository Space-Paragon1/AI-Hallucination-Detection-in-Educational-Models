"""Trigonometric equations: periodic solution sets, in radians or degrees.

A trigonometric equation has infinitely many solutions: a union of families ``a + p k`` (``k`` an
integer). The question either restricts them to an interval ("for 0 <= x < 2pi", "on [0°, 360°)",
"between 0 and 2pi") or asks for all of them ("the general solution").

Angles are handled in the question's unit. In a question written in degrees the unknown counts degrees,
so every number is read in degrees and every trigonometric argument is scaled by pi/180 before SymPy
solves the equation; the solutions then come out in degrees. A question that mixes units (pi in a degree
question) is not claimed.

Two solution sets are compared through their residues modulo a common period: ``x = pi/6 + 2k pi or
x = 5pi/6 + 2k pi`` and ``x = (-1)^k pi/6 + k pi`` are the same set, ``x = pi/6 + k pi`` is not.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import sympy as sp

from backend.app.symbolic.equivalence import pretty, to_complex
from backend.app.symbolic.extract import extract_math_spans
from backend.app.symbolic.parser import MathParseError, parse_math

TRIG_FUNCS = (sp.sin, sp.cos, sp.tan, sp.sec, sp.csc, sp.cot)
TRIG_NAME = re.compile(r"(?<![A-Za-z])(?:sin|cos|tan|sec|csc|cot)(?![A-Za-z])")
MAX_SOLUTIONS = 120  # solutions listed in an interval before the question is refused
MAX_OPS = 60  # equations larger than this are not solved (SymPy can take very long)
_TOL = 1e-9


class TrigAbstain(Exception):
    """The equation or the answer cannot be read safely."""


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def degrees_in(text: str) -> bool:
    return "°" in text or bool(re.search(r"\bdeg(?:ree)?s?\b", text, re.I))


def read_angle(text: str, unit: str, letters: frozenset[str] = frozenset()) -> sp.Expr:
    """An angle (or angle expression) written in ``text``, in ``unit``. A text with a degree sign or the
    word "degrees" is in degrees and one with pi in radians; a bare number is in the question's unit."""
    has_deg = degrees_in(text)
    has_pi = bool(re.search(r"(?<![A-Za-z])pi(?![A-Za-z])", text))
    if has_deg and has_pi:
        raise TrigAbstain("an angle written in both degrees and radians")
    if has_deg:
        plain = re.sub(r"\s*\bdeg(?:ree)?s?\b", "", text.replace("°", ""), flags=re.I)
        value = parse_math(plain, letters)
        return value if unit == "deg" else value * sp.pi / 180
    value = parse_math(text, letters)
    return value * 180 / sp.pi if has_pi and unit == "deg" else value


def scale_arguments(expr: sp.Expr, unit: str) -> sp.Expr:
    """In degrees, every trigonometric argument counts degrees: sin(x) -> sin(pi x / 180)."""
    if unit == "rad":
        return expr
    return expr.replace(lambda e: isinstance(e, TRIG_FUNCS), lambda e: e.func(e.args[0] * sp.pi / 180))


def angle_text(value: sp.Expr, unit: str) -> str:
    v = sp.nsimplify(value) if value.is_Float else value
    if unit == "deg":
        return f"{pretty(v)}°"
    return pretty(v).replace("pi", "π")


# ---------------------------------------------------------------------------
# Periodic sets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Periodic:
    """``{r + k L : r in residues, k an integer}``, residues reduced to [0, L). Empty residues: no solution."""

    residues: tuple[sp.Expr, ...]
    period: sp.Expr

    @property
    def empty(self) -> bool:
        return not self.residues


def _f(v: sp.Expr) -> float:
    c = to_complex(v)
    if c is None or abs(c.imag) > 1e-9:
        raise TrigAbstain("not a real angle")
    return c.real


def _reduce(v: sp.Expr, period: sp.Expr) -> sp.Expr:
    q = math.floor(_f(v) / _f(period) + 1e-12)
    r = sp.nsimplify(v - q * period) if v.is_Float else sp.simplify(v - q * period)
    return r


def _ratio(a: sp.Expr, b: sp.Expr) -> Fraction:
    r = sp.nsimplify(sp.simplify(a / b))
    if not r.is_Rational:
        raise TrigAbstain("periods are not commensurable")
    return Fraction(int(r.p), int(r.q))


def _common_period(periods: list[sp.Expr]) -> sp.Expr:
    base = periods[0]
    num, den = 1, 0
    for p in periods:
        r = _ratio(p, base)
        num = r.numerator if den == 0 else math.lcm(num, r.numerator)
        den = r.denominator if den == 0 else math.gcd(den, r.denominator)
    return sp.simplify(base * sp.Rational(num, den))


def _close(a: float, b: float, period: float, tol: float) -> bool:
    d = abs(a - b) % period
    return min(d, period - d) <= tol


def periodic(families: list[tuple[tuple[sp.Expr, ...], sp.Expr]], period: sp.Expr | None = None) -> Periodic:
    """The union of families ``(bases, p)``: ``base + p k`` for each base."""
    if not families:
        return Periodic((), period if period is not None else sp.Integer(1))
    common = _common_period([p for _, p in families] + ([period] if period is not None else []))
    residues: list[sp.Expr] = []
    for bases, p in families:
        reps = _ratio(common, p)
        if reps.denominator != 1 or reps.numerator > 4 * MAX_SOLUTIONS:
            raise TrigAbstain("too many residues")
        for base in bases:
            for j in range(reps.numerator):
                r = _reduce(base + j * p, common)
                if not any(_close(_f(r), _f(s), _f(common), _TOL * max(1.0, _f(common))) for s in residues):
                    residues.append(r)
    residues.sort(key=_f)
    return Periodic(tuple(residues), common)


def lift(s: Periodic, period: sp.Expr) -> Periodic:
    return periodic([((r,), s.period) for r in s.residues], period) if s.residues else Periodic((), period)


def same_set(a: Periodic, b: Periodic, tol: float = _TOL) -> bool:
    if a.empty or b.empty:
        return a.empty and b.empty
    common = _common_period([a.period, b.period])
    a, b = lift(a, common), lift(b, common)
    if len(a.residues) != len(b.residues):
        return False
    L = _f(common)
    return all(any(_close(_f(x), _f(y), L, tol * max(1.0, L)) for y in b.residues) for x in a.residues)


def contains(s: Periodic, value: sp.Expr, tol: float = _TOL) -> bool:
    if s.empty:
        return False
    L = _f(s.period)
    return any(_close(_f(value), _f(r), L, tol * max(1.0, L)) for r in s.residues)


def subset(a: Periodic, b: Periodic) -> bool:
    if a.empty:
        return True
    if b.empty:
        return False
    common = _common_period([a.period, b.period])
    return all(contains(lift(b, common), r) for r in lift(a, common).residues)


def simplest(s: Periodic) -> list[tuple[sp.Expr, sp.Expr]]:
    """The fewest families describing ``s``: sin x = 0 is x = k pi, not x = 2k pi or x = pi + 2k pi."""
    n = len(s.residues)
    L = _f(s.period)
    for m in range(n, 0, -1):
        if n % m:
            continue
        shift = s.period / m
        if all(contains(s, r + shift) for r in s.residues):
            period = sp.simplify(shift)
            return [(r, period) for r in s.residues if _f(r) < _f(period) - _TOL * max(1.0, L)]
    return [(r, s.period) for r in s.residues]


def _period_term(period: sp.Expr, unit: str) -> str:
    """k times the period, as textbooks write it: 2kπ, kπ, kπ/2, 2kπ/3, 360°k, 180°k."""
    if unit == "deg":
        return f"{pretty(period)}°k"
    r = sp.nsimplify(period / sp.pi)
    if not r.is_Rational:
        return f"{pretty(period)}k"
    num = "" if r.p == 1 else str(r.p)
    return f"{num}kπ" + ("" if r.q == 1 else f"/{r.q}")


def describe_general(s: Periodic, var: str, unit: str) -> str:
    if s.empty:
        return "no solution"
    parts = []
    for base, period in simplest(s):
        term = _period_term(period, unit)
        parts.append(f"{var} = {term}" if _f(base) == 0 else f"{var} = {angle_text(base, unit)} + {term}")
    return " or ".join(parts) + " (k an integer)"


def interval_text(interval: sp.Interval, var: str, unit: str) -> str:
    """0 ≤ x < 2π, 0° ≤ x < 360°."""
    lo, hi = angle_text(interval.start, unit), angle_text(interval.end, unit)
    return f"{lo} {'<' if interval.left_open else '≤'} {var} {'<' if interval.right_open else '≤'} {hi}"


def describe_values(values: list[sp.Expr], var: str, unit: str) -> str:
    if not values:
        return "no solution"
    return " or ".join(f"{var} = {angle_text(v, unit)}" for v in values)


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------


@lru_cache(maxsize=512)
def solve_periodic(expr: sp.Expr, var: sp.Symbol, unit: str) -> Periodic | None:
    """The real solutions of ``expr = 0`` as a periodic set, or None if they are not a union of families
    (or SymPy cannot find them). ``expr`` is already scaled to the unit."""
    if sp.count_ops(expr) > MAX_OPS:
        return None
    try:
        sol = sp.solveset(sp.Eq(expr, 0), var, sp.S.Reals)
    except Exception:  # SymPy raises many types on unusual input; any of them means "cannot solve"
        return None
    if sol is sp.S.EmptySet:
        return Periodic((), sp.Integer(360) if unit == "deg" else 2 * sp.pi)
    families = []
    for part in sol.args if isinstance(sol, sp.Union) else (sol,):
        if not (isinstance(part, sp.ImageSet) and part.base_sets == (sp.S.Integers,) and len(part.lamda.variables) == 1):
            return None
        n = part.lamda.variables[0]
        e = sp.expand(part.lamda.expr)
        if not e.is_polynomial(n) or sp.degree(e, n) != 1:
            return None
        p, a = e.coeff(n), e.subs(n, 0)
        if p.free_symbols or a.free_symbols:
            return None
        families.append(((sp.simplify(a),), sp.Abs(sp.simplify(p))))
    try:
        result = periodic(families)
        for r in result.residues:
            if abs(_f(expr.subs(var, r))) > 1e-7:
                return None  # SymPy returned something that is not a solution
    except TrigAbstain:
        return None
    return result


def in_interval(s: Periodic, interval: sp.Interval) -> list[sp.Expr]:
    """The solutions of ``s`` inside ``interval``, in increasing order."""
    lo, hi = interval.start, interval.end
    if lo.is_infinite or hi.is_infinite:
        raise TrigAbstain("unbounded interval")
    L = _f(s.period)
    out: list[sp.Expr] = []
    for r in s.residues:
        k = math.floor((_f(lo) - _f(r)) / L) - 1
        while True:
            v = sp.simplify(r + k * s.period)
            fv = _f(v)
            if fv > _f(hi) + 1e-9:
                break
            at_lo, at_hi = abs(fv - _f(lo)) <= 1e-9, abs(fv - _f(hi)) <= 1e-9
            inside = (fv > _f(lo) or at_lo) and (fv < _f(hi) or at_hi)
            if inside and not (at_lo and interval.left_open) and not (at_hi and interval.right_open):
                out.append(v)
                if len(out) > MAX_SOLUTIONS:
                    raise TrigAbstain("too many solutions in the interval")
            k += 1
    return sorted(out, key=_f)


def family_of(g: sp.Expr, k: sp.Symbol) -> tuple[tuple[sp.Expr, ...], sp.Expr] | None:
    """``g(k)`` for integer ``k`` as a family: ``pi/6 + 2k pi``, ``(-1)^k pi/6 + k pi``, ``2k pi ± pi/3``."""
    for q in (1, 2):
        try:
            d = sp.simplify(sp.powsimp(g.subs(k, k + q) - g, force=True))
        except Exception:
            return None
        if d.free_symbols or d == 0:
            continue
        try:
            return tuple(sp.simplify(g.subs(k, j)) for j in range(q)), sp.Abs(d)
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# The question
# ---------------------------------------------------------------------------

_VAR = r"(?:theta|alpha|beta|phi|[a-z])"
_GENERAL = re.compile(
    r"\bgeneral\s+solutions?\b|\ball\s+(?:real\s+)?(?:solutions|values|numbers|angles)\b|\bfor\s+all\s+real\s+(?:theta|[a-z])\b", re.I
)
_BETWEEN = re.compile(r"\bbetween\s+(?P<a>\S+)\s+and\s+(?P<b>[^\s,?]+)", re.I)
_DEGREE_BOUNDS = {0, 90, 180, 270, 360, 450, 540, 720}


def interval_spans(text: str) -> list[tuple[int, int, str, str, str, str]]:
    """Interval notation ``[a, b)`` in ``text``: (start, end, open bracket, a, b, close bracket)."""
    out = []
    for m in re.finditer(r"[\[(]", text):
        depth, comma, j = 0, None, m.start() + 1
        while j < len(text):
            ch = text[j]
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch in ")]" and depth == 0:
                break
            elif ch == "," and depth == 0:
                if comma is not None:
                    break
                comma = j
            j += 1
        if j < len(text) and comma is not None and text[j] in ")]":
            out.append((m.start(), j + 1, text[m.start()], text[m.start() + 1 : comma].strip(), text[comma + 1 : j].strip(), text[j]))
    return out


def _bound(text: str, unit: str) -> sp.Expr:
    try:
        v = read_angle(text, unit)
    except (MathParseError, TrigAbstain) as exc:
        raise TrigAbstain(f"interval bound not understood: {text}") from exc
    if v.free_symbols or not v.is_real:
        raise TrigAbstain(f"interval bound not understood: {text}")
    return v


@dataclass(frozen=True)
class Domain:
    interval: sp.Interval
    text: str  # as written in the question
    ambiguous_ends: bool  # "between 0 and 2pi": endpoints may or may not be included


def find_domain(q: str, var: str, unit: str) -> Domain | None:
    """The interval the question restricts the unknown to, in ``unit``; None if there is none."""
    v = re.escape(var)
    for start, end, lb, a, b, rb in interval_spans(q):
        before = q[:start]
        if re.search(rf"(?:\b(?:on|in|over|for|within)\s+(?:the\s+)?(?:interval\s+)?|\b{v}\s+in\s+)$", before, re.I):
            interval = sp.Interval(_bound(a, unit), _bound(b, unit), lb == "(", rb == ")")
            return Domain(interval, q[start:end], False)
    for span in extract_math_spans(q):
        parts = re.split(r"(<=|>=|<|>)", span)
        sides, ops = [p.strip() for p in parts[0::2]], parts[1::2]
        if len(ops) == 2 and sides[1] == var and ops[0][0] == ops[1][0] == "<":
            lo, hi = _bound(sides[0], unit), _bound(sides[2], unit)
            return Domain(sp.Interval(lo, hi, ops[0] == "<", ops[1] == "<"), span, False)
        if len(ops) == 2 and sides[1] == var and ops[0][0] == ops[1][0] == ">":
            hi, lo = _bound(sides[0], unit), _bound(sides[2], unit)
            return Domain(sp.Interval(lo, hi, ops[1] == ">", ops[0] == ">"), span, False)
        if ops and var in sides:
            raise TrigAbstain("a condition on the unknown that is not an interval")
    m = _BETWEEN.search(q)
    if m:
        return Domain(sp.Interval(_bound(m.group("a"), unit), _bound(m.group("b"), unit)), m.group(0), True)
    return None


def question_unit(q: str, var: str) -> str:
    """'deg' if the question writes angles in degrees (a degree sign, the word, or bounds such as 0 and
    360 without pi), else 'rad'."""
    if degrees_in(q):
        return "deg"
    try:
        domain = find_domain(q, var, "rad")
    except TrigAbstain:
        return "rad"
    if domain is not None and "pi" not in domain.text:
        ends = {domain.interval.start, domain.interval.end}
        if all(e.is_Integer and int(e) in _DEGREE_BOUNDS for e in ends) and max(abs(int(e)) for e in ends) >= 90:
            return "deg"
    return "rad"


@dataclass(frozen=True)
class TrigEquation:
    var: sp.Symbol
    lhs: sp.Expr  # scaled to the unit
    rhs: sp.Expr
    unit: str
    domain: Domain | None
    general: bool  # the question asks for every solution
    solutions: Periodic


def read_equation(q: str, eq_span: str, var_hint: str | None) -> TrigEquation | None:
    """A trigonometric equation in one unknown, or None if ``eq_span`` is not one."""
    sides = re.split(r"(?<![<>!=])=(?!=)", eq_span)
    if len(sides) != 2 or not TRIG_NAME.search(eq_span):
        return None
    letters = frozenset({var_hint}) if var_hint else frozenset()
    try:
        raw = [parse_math(s.replace("°", ""), letters) for s in sides]
    except MathParseError:
        return None
    symbols = (raw[0] - raw[1]).free_symbols
    if len(symbols) != 1:
        return None
    var = next(iter(symbols))
    if not any(isinstance(f, TRIG_FUNCS) and var in f.free_symbols for f in (raw[0] - raw[1]).atoms(sp.Function)):
        return None
    unit = question_unit(q, var.name)
    if unit == "deg":
        if re.search(r"(?<![A-Za-z])pi(?![A-Za-z])", eq_span):
            raise TrigAbstain("pi in an equation written in degrees")
        outside = (raw[0] - raw[1]).replace(lambda f: isinstance(f, TRIG_FUNCS), lambda f: sp.Dummy())
        if var in outside.free_symbols:
            raise TrigAbstain("the unknown appears outside the trigonometric functions")
        lhs, rhs = (scale_arguments(e, "deg") for e in raw)
    else:
        if "°" in eq_span:
            raise TrigAbstain("degrees in an equation written in radians")
        lhs, rhs = raw
    domain = find_domain(q, var.name, unit)
    solutions = solve_periodic(lhs - rhs, var, unit)
    if solutions is None:
        return None
    if domain is not None and domain.ambiguous_ends:
        inside = in_interval(solutions, domain.interval)
        if any(abs(_f(v) - _f(e)) <= 1e-9 for v in inside for e in (domain.interval.start, domain.interval.end)):
            raise TrigAbstain("a solution lies on an endpoint of 'between'")
    general = domain is None and bool(_GENERAL.search(q))
    return TrigEquation(var, lhs, rhs, unit, domain, general, solutions)


__all__ = [
    "TRIG_FUNCS",
    "TRIG_NAME",
    "Periodic",
    "TrigAbstain",
    "TrigEquation",
    "angle_text",
    "contains",
    "describe_general",
    "describe_values",
    "family_of",
    "in_interval",
    "interval_text",
    "periodic",
    "read_angle",
    "read_equation",
    "same_set",
    "scale_arguments",
    "solve_periodic",
    "subset",
]
