from __future__ import annotations

import pytest
import sympy as sp

from backend.app.symbolic.problem import parse_problem


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("Solve 2x + 3 = 7", "equation"),
        ("Find a if 9a - 16 = 2.", "equation"),
        ("Solve for y: 3y^2 - 48 = 0", "equation"),
        ("Solve the system: 2x + y = 7 and x - y = 2.", "system"),
        ("Find the derivative of f(x) = x^3 - 4x", "derivative"),
        ("Differentiate y = sin(3x).", "derivative"),
        ("What is $\\frac{d}{dx}\\left[x^{4} e^{x}\\right]$?", "derivative"),
        ("Evaluate ∫ (6x^2 + 4) dx.", "integral"),
        ("Integrate cos(4x) with respect to x.", "integral"),
        ("Find the definite integral of -x from x = -2 to x = 4.", "definite_integral"),
        ("Compute $\\int_0^2 3x^2\\,dx$.", "definite_integral"),
        ("Find $\\lim_{x \\to 3} \\frac{x^2 - 9}{x - 3}$.", "limit"),
        ("Find the limit of (3x^2 + 2)/(6x^2 - x) as x approaches infinity.", "limit"),
        ("Evaluate 2 + 3 × 4² ÷ 8.", "evaluate"),
        ("Expand and simplify: (y+7)(y+1)", "simplify"),
        ("What is the area of a circle with radius 3?", "unknown"),
        ("A shirt costs $40 and is on sale for 25% off. What is the sale price?", "unknown"),
        ("Is 91 a prime number?", "unknown"),
    ],
)
def test_problem_kinds(question, kind):
    assert parse_problem(question).kind == kind


def test_problem_details():
    p = parse_problem("Find the definite integral of -x from x = -2 to x = 4.")
    assert p.bounds == (-2, 4)
    p = parse_problem("Solve for n: n^2 = 64")
    assert p.variable == sp.Symbol("n")
    p = parse_problem("Expand (x + 4)(x - 4).")
    assert p.goal == "expand"
    p = parse_problem("Find the second derivative of f(x) = x^4 - 3x^2.")
    assert p.order == 2
