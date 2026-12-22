"""Teacher-facing categories for the problems the verifiers find, and topics for problem kinds.

The verifiers decide *whether* an answer is wrong; this module only names *what kind* of mistake each
failing check describes, so that a class report can say "the tutor dropped solutions 12 times, mostly in
trigonometry". It reads the checks' names and the fixed wording of their messages and never changes a
verdict. It lives outside the verifier code on purpose: the risk model's version is a hash of the
verifiers, and naming mistakes must not invalidate it.

A category is assigned to every failing check (and to the warning about a missing ``+ C``), from the
most specific rule to the most general one, so each check gets exactly one category.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Category:
    code: str
    label: str
    explanation: str


CATEGORIES: dict[str, Category] = {
    c.code: c
    for c in (
        Category("sign_reversal", "Wrong side of a boundary",
                 "The answer describes the wrong region: an inequality sign not reversed after multiplying or dividing by a "
                 "negative number, or the inside of a region given for the outside."),
        Category("endpoint", "Wrong endpoint",
                 "An endpoint is included that should be excluded, or the reverse (strict versus non-strict inequality)."),
        Category("missing_solution", "Missing solutions",
                 "The answer drops solutions: a root, one case of an absolute value, a quadrant, or a family of a periodic equation."),
        Category("extra_solution", "Extra or out-of-range solutions",
                 "The answer includes values that are not solutions, or that lie outside the interval asked for."),
        Category("units", "Degrees and radians mixed up",
                 "Angles are given in degrees for a question in radians, or the reverse."),
        Category("matrix_rule", "Matrix rule misapplied",
                 "A rule of matrix algebra is broken: multiplying entry by entry or in the wrong order, ad + bc for a "
                 "determinant, an adjugate not divided by the determinant, or a product or inverse that does not exist."),
        Category("algebra_rule", "Algebra rule misapplied",
                 "A rule of algebra or trigonometry is applied wrongly: a power or square root split over a sum, sin 2x "
                 "written as 2 sin x, or 1/(a + b) as 1/a + 1/b."),
        Category("calculus_rule", "Differentiation or integration step",
                 "A step that differentiates or integrates is wrong: a dropped chain factor, a product rule applied as a product, a sign."),
        Category("missing_constant", "Missing + C",
                 "An indefinite integral is given without its constant of integration."),
        Category("arithmetic", "Arithmetic slip",
                 "A calculation in the working is false, such as 18 ÷ 3 = 5."),
        Category("invalid_step", "Invalid step",
                 "A step does not follow from the one before it, even if the final answer may still be right."),
        Category("wrong_answer", "Wrong final answer",
                 "The final answer is a wrong value, expression or set."),
    )
}

# Ordered from the most specific to the most general; the first rule that matches wins.
_RULES: list[tuple[str, frozenset[str] | None, re.Pattern]] = [
    ("missing_constant", frozenset({"constant"}), re.compile(r"constant of integration", re.I)),
    ("units", None, re.compile(r"\bin degrees\b.*\bin radians\b|\bin radians\b.*\bin degrees\b", re.I)),
    ("matrix_rule", None, re.compile(
        r"entry by entry|not commutative|ad − bc|cofactor signs|is the adjugate|adjugate is multiplied|"
        r"divided by the determinant, not|off-diagonal entries|matrix of reciprocals|transpose turns rows|"
        r"eigenvalues only of a triangular|sum of the diagonal entries only|\bis not defined, but\b|"
        r"so it has no inverse, but|has no (?:determinant|trace|powers), but", re.I)),
    ("algebra_rule", None, re.compile(
        r"power of a sum is not|square root does not split|double-angle formula|reciprocal of a sum", re.I)),
    ("sign_reversal", None, re.compile(r"wrong side of the boundar|sign must be reversed|reverses the inequality sign", re.I)),
    ("endpoint", None, re.compile(r"\bendpoint\b", re.I)),
    ("missing_solution", None, re.compile(
        r"^Incomplete\b|\bmisses\b|\bwere lost\b|lists particular solutions|\bdoes not list the solutions", re.I)),
    ("extra_solution", None, re.compile(
        r"lies outside|which is not a solution|more solutions than|that do not satisfy|extraneous", re.I)),
    ("calculus_rule", frozenset({"step"}), re.compile(r"antiderivative|\bd/dx\b|\bderivative\b", re.I)),
    ("arithmetic", frozenset({"arithmetic"}), re.compile(r"")),
    ("invalid_step", frozenset({"step"}), re.compile(r"")),
    ("wrong_answer", frozenset({"final_answer"}), re.compile(r"")),
]


def categorize_check(name: str, status: str, message: str) -> str | None:
    """The category of one check, or None for checks that found nothing wrong."""
    if status not in ("fail", "warn"):
        return None
    if status == "warn" and name != "constant":
        return None  # other warnings (squaring may add roots) are advice, not mistakes
    for code, names, pattern in _RULES:
        if names is not None and name not in names:
            continue
        if pattern.search(message):
            return code
    # A failing check of another kind (a future verifier) is still a mistake in the working.
    return "invalid_step" if status == "fail" else None


def categorize(checks: Iterable) -> list[str]:
    """Distinct categories of an answer's checks, in check order. ``checks`` are objects or dicts with
    ``name``, ``status`` and ``message``."""
    out: list[str] = []
    for c in checks:
        get = c.get if isinstance(c, dict) else lambda k, c=c: getattr(c, k)
        code = categorize_check(get("name"), get("status"), get("message"))
        if code and code not in out:
            out.append(code)
    return out


TOPICS: dict[str, str] = {
    "equation": "Equations",
    "system": "Systems of equations",
    "inequality": "Inequalities",
    "derivative": "Derivatives",
    "integral": "Integrals",
    "definite_integral": "Integrals",
    "limit": "Limits",
    "evaluate": "Arithmetic",
    "simplify": "Simplifying expressions",
    "value": "Number and value problems",
    "trig": "Trigonometric equations",
    "matrix": "Matrices",
    "identity": "Proofs of identities",
    "word": "Word problems",
    "unknown": "Other (not verified)",
}


def topic(kind: str) -> str:
    return TOPICS.get(kind, "Other (not verified)")
