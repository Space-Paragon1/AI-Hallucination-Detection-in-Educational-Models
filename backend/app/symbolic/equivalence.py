"""Expression equivalence and equation solution sets.

Equivalence uses randomized numeric testing at many points (fast and robust to
representation differences such as ``2(x+1)`` vs ``2x+2`` or trig identities). It falls
back to symbolic simplification only when too few sample points are usable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import sympy as sp

# Non-integer sample points of both signs and several magnitudes, so that coincidental
# agreement (e.g. at x = 0 or 1) is essentially impossible.
_SAMPLE_POINTS = [0.37, 1.13, 2.71, -0.53, -1.9, 3.3, 0.81, -2.45, 1.67, 4.1, -3.7, 0.29]
_MIN_VALID_POINTS = 4


def to_complex(expr: sp.Basic) -> complex | None:
    """Numerically evaluate a closed expression; ``None`` if undefined/non-finite."""
    try:
        value = complex(sp.N(expr, 15))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        return None
    return value


def _close(a: complex, b: complex, rel_tol: float, abs_tol: float) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def exprs_equivalent(
    a: sp.Expr,
    b: sp.Expr,
    *,
    rel_tol: float = 1e-7,
    abs_tol: float = 1e-9,
    real_only: bool = False,
) -> bool | None:
    """Return True/False if equivalence is decided, ``None`` if it cannot be determined.

    ``real_only`` restricts the comparison to sample points where both sides are real, which
    is the right notion for textbook answers (``ln x`` vs ``ln|x|`` on x > 0, etc.).
    """
    if a == b:
        return True
    symbols = sorted(a.free_symbols | b.free_symbols, key=lambda s: s.name)
    if not symbols:
        va, vb = to_complex(a), to_complex(b)
        if va is None or vb is None:
            if a.has(sp.oo, -sp.oo, sp.zoo) or b.has(sp.oo, -sp.oo, sp.zoo):
                return a == b
            return None
        return _close(va, vb, rel_tol, abs_tol)

    valid = disagreements = 0
    for k in range(len(_SAMPLE_POINTS)):
        subs = {
            sym: sp.Float(_SAMPLE_POINTS[(k + 5 * i) % len(_SAMPLE_POINTS)])
            for i, sym in enumerate(symbols)
        }
        try:
            va = to_complex(a.xreplace(subs))
            vb = to_complex(b.xreplace(subs))
        except Exception:
            continue
        if va is None or vb is None:
            continue
        if real_only and (abs(va.imag) > 1e-9 or abs(vb.imag) > 1e-9):
            continue
        valid += 1
        if not _close(va, vb, rel_tol, abs_tol):
            disagreements += 1
            if disagreements >= 2 or valid >= _MIN_VALID_POINTS:
                return False
    if valid >= _MIN_VALID_POINTS:
        return disagreements == 0
    # Too few usable points (restricted domain): try symbolic simplification.
    try:
        diff = sp.simplify(a - b)
    except Exception:
        return None
    if diff == 0:
        return True
    return None if disagreements == 0 else False


def decimals_in(text: str) -> int | None:
    """Number of decimal places in the last decimal literal of ``text`` (for rounding tolerance)."""
    import re

    matches = re.findall(r"\d\.(\d+)", text or "")
    return len(matches[-1]) if matches else None


def values_match(claimed: sp.Expr, truth: sp.Expr, decimals: int | None = None) -> bool | None:
    """Compare a claimed value with the truth, tolerating rounding to ``decimals`` places."""
    if decimals is not None and not claimed.free_symbols and not truth.free_symbols:
        vc, vt = to_complex(claimed), to_complex(truth)
        if vc is None or vt is None:
            return exprs_equivalent(claimed, truth)
        return abs(vc - vt) <= 0.51 * 10 ** (-decimals) + 1e-12
    return exprs_equivalent(claimed, truth)


# ---------------------------------------------------------------------------
# Equations
# ---------------------------------------------------------------------------

SolutionKind = Literal["finite", "all", "none", "unknown"]


@dataclass(frozen=True)
class SolutionSet:
    kind: SolutionKind
    values: tuple[sp.Expr, ...] = ()

    def __len__(self) -> int:
        return len(self.values)

    def describe(self, var: sp.Symbol) -> str:
        if self.kind == "all":
            return "all real numbers"
        if self.kind == "none":
            return "no real solution"
        if self.kind == "unknown":
            return "unknown"
        if len(self.values) == 1:
            return f"{var} = {pretty(self.values[0])}"
        return " or ".join(f"{var} = {pretty(v)}" for v in self.values)


def tidy_math(text: str) -> str:
    """Question text as a person writes it: ((1)/(2)) -> 1/2, 2^(4) -> 2^4, <= -> ≤."""
    import re

    for _ in range(3):
        text = re.sub(r"\(\((-?[\w.]+)\)/\((-?[\w.]+)\)\)", r"\1/\2", text)
    text = re.sub(r"\^\((-?[\w.]+)\)", r"^\1", text)
    text = re.sub(r"(?<![A-Za-z])pi(?![A-Za-z])", "π", text)
    return re.sub(r"\s+", " ", text.replace("<=", "≤").replace(">=", "≥")).strip()


def pretty(expr: sp.Basic) -> str:
    """Compact, student-facing rendering (``x^2``, ``sqrt(x)``, ``ln(x)``)."""
    import re

    s = sp.sstr(expr, order="grlex")
    s = s.replace("**", "^").replace("log(", "ln(").replace("exp(", "e^(")
    # A coefficient before a function name keeps a space ("2 sin(x)"); before a variable it does not ("2x").
    s = re.sub(r"(?<![\w.^])(\d+)\*(?=[a-zA-Z]{2,}\()", r"\1 ", s)
    s = re.sub(r"(?<![\w.^])(\d+)\*(?=[a-zA-Z(])", r"\1", s)
    s = s.replace(")*(", ")(")
    # A factor before a bracket is written without a sign: "x(x + 1)".
    s = re.sub(r"(?<=\b[A-Za-z])\*(?=\()", "", s)
    # Implicit products between symbols and functions read as textbooks do: "x cos(x)", "x^2 e^(x)".
    return re.sub(r"(?<=[A-Za-z0-9)])\*(?=[A-Za-z(])", " ", s)


def _real_finite(values) -> tuple[sp.Expr, ...]:
    out = []
    for v in values:
        c = to_complex(v)
        if c is not None and abs(c.imag) < 1e-12:
            out.append(sp.nsimplify(v) if v.is_Float else v)
    return tuple(sorted(out, key=lambda v: float(sp.N(v))))


def solve_equation(lhs: sp.Expr, rhs: sp.Expr, var: sp.Symbol) -> SolutionSet:
    """Real solution set of ``lhs = rhs`` in ``var``."""
    expr = lhs - rhs
    if var not in expr.free_symbols:
        val = to_complex(expr)
        if val is None:
            return SolutionSet("unknown")
        return SolutionSet("all") if abs(val) < 1e-12 else SolutionSet("none")
    if expr.free_symbols - {var}:
        return SolutionSet("unknown")
    try:
        sol = sp.solveset(sp.Eq(lhs, rhs), var, domain=sp.S.Reals)
    except Exception:
        return SolutionSet("unknown")
    if isinstance(sol, sp.FiniteSet):
        return SolutionSet("finite", _real_finite(sol)) if len(sol) else SolutionSet("none")
    if sol is sp.S.EmptySet:
        return SolutionSet("none")
    if sol == sp.S.Reals:
        return SolutionSet("all")
    if isinstance(sol, sp.Complement) and sol.args[0] == sp.S.Reals:
        return SolutionSet("all")  # identity except at removable points
    return SolutionSet("unknown")


def same_values(a: tuple[sp.Expr, ...], b: tuple[sp.Expr, ...]) -> bool:
    if len(a) != len(b):
        return False
    remaining = list(b)
    for va in a:
        for i, vb in enumerate(remaining):
            if exprs_equivalent(va, vb):
                remaining.pop(i)
                break
        else:
            return False
    return True


def subset_values(a: tuple[sp.Expr, ...], b: tuple[sp.Expr, ...]) -> bool:
    """Every value in ``a`` appears in ``b``."""
    return all(any(exprs_equivalent(va, vb) for vb in b) for va in a)


Relation = Literal["equivalent", "gained", "lost", "different", "unknown"]


def relate_solution_sets(prev: SolutionSet, cur: SolutionSet) -> Relation:
    """How does the solution set after a step relate to the one before it?

    - ``equivalent``: same solutions (a valid algebra step)
    - ``gained``: strictly more (e.g. squaring both sides; may be legitimate)
    - ``lost``: strictly fewer (e.g. dividing by an expression that can be zero)
    - ``different``: neither, i.e. an invalid step
    """
    if "unknown" in (prev.kind, cur.kind):
        return "unknown"
    if prev.kind == cur.kind and prev.kind in ("all", "none"):
        return "equivalent"
    if prev.kind == "all":
        return "lost"
    if cur.kind == "all" or prev.kind == "none":
        return "gained"
    if cur.kind == "none":
        return "lost"
    if same_values(prev.values, cur.values):
        return "equivalent"
    if subset_values(prev.values, cur.values):
        return "gained"
    if subset_values(cur.values, prev.values):
        return "lost"
    return "different"


def solve_system(
    equations: list[tuple[sp.Expr, sp.Expr]], variables: list[sp.Symbol]
) -> dict[sp.Symbol, sp.Expr] | None:
    """Unique solution of a (typically linear) system, or ``None``."""
    try:
        sols = sp.solve([sp.Eq(lhs, rhs) for lhs, rhs in equations], variables, dict=True)
    except Exception:
        return None
    if len(sols) != 1:
        return None
    sol = sols[0]
    if set(sol) != set(variables) or any(v.free_symbols for v in sol.values()):
        return None
    return sol
