"""Inequalities: problem parsing, solution sets, final claims and step checks."""

from __future__ import annotations

import pytest
import sympy as sp

from backend.app.core.analysis import analyze
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.problem import parse_problem
from backend.app.verifiers.inequality import (
    describe_set,
    interval_notation,
    parse_claim,
    solution_set,
)

x = sp.Symbol("x")


@pytest.mark.parametrize(
    "question, kind",
    [
        ("Solve 2x + 3 < 7.", "inequality"),
        ("Solve for x: -3x + 4 >= 10", "inequality"),
        (r"Solve $-3 < 2x + 1 \le 7$.", "inequality"),
        ("Solve |x - 2| > 3.", "inequality"),
        ("Solve x^2 - 5x + 6 < 0 and write the solution in interval notation.", "inequality"),
        # An integer condition on the inequality is a value problem (roadmap phase 11).
        ("Find the smallest integer x such that 3x > 7.", "value"),
        # Conditions the verifier does not model, or more than one unknown.
        ("Find the smallest integer x such that 3x > 7 and x is even.", "unknown"),
        ("If x > 0, find x^2.", "unknown"),
        ("Solve 2x + y > 3.", "unknown"),
        ("Solve 1 < x < 3 > 2.", "unknown"),
    ],
)
def test_parse_inequality(question, kind):
    assert parse_problem(question).kind == kind


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"$x \leqslant 3$", "x <= 3"),
        (r"$x \lt 3$", "x < 3"),
        (r"$(-\infty, 4) \cup [5, \infty)$", "(-oo, 4) ∪ [5, oo)"),
        (r"$\left(-\infty, \frac{1}{2}\right]$", "(-oo, ((1)/(2))]"),
    ],
)
def test_normalize_inequality_notation(text, expected):
    assert normalize_text(text) == expected


def test_solution_sets_and_descriptions():
    p = parse_problem("Solve x^2 - 5x + 6 >= 0.")
    s = solution_set(p)
    assert describe_set(s, x) == "x ≤ 2 or x ≥ 3"
    assert interval_notation(s) == "(-∞, 2] ∪ [3, ∞)"
    assert describe_set(solution_set(parse_problem(r"Solve $-3 < 2x + 1 \le 7$.")), x) == "-2 < x ≤ 3"
    assert describe_set(sp.S.EmptySet, x) == "no solution"
    assert describe_set(sp.S.Reals, x) == "all real numbers"


@pytest.mark.parametrize(
    "region, expected",
    [
        ("x < 2", sp.Interval.open(-sp.oo, 2)),
        ("-1 < x <= 3", sp.Interval.Lopen(-1, 3)),
        ("x < -2 or x > 3", sp.Union(sp.Interval.open(-sp.oo, -2), sp.Interval.open(3, sp.oo))),
        ("(-oo, 2] ∪ [3, oo)", sp.Union(sp.Interval(-sp.oo, 2), sp.Interval(3, sp.oo))),
        ("x in (-oo, ((1)/(2))]", sp.Interval(-sp.oo, sp.Rational(1, 2))),
        ("the critical points are x = 2 and x = 3, so the solution is 2 < x < 3", sp.Interval.open(2, 3)),
        ("x < 4, i.e. (-oo, 4)", sp.Interval.open(-sp.oo, 4)),
        ("all real numbers", sp.S.Reals),
        ("there is no solution", sp.S.EmptySet),
    ],
)
def test_parse_claim(region, expected):
    assert parse_claim(region, x).set == expected


def test_ambiguous_list_is_not_a_claim():
    assert parse_claim("x > 2, x < 5", x) is None


CASES = [
    # (question, answer, verdict)
    ("Solve 2x + 3 < 7.", "2x + 3 < 7\n2x < 4\nx < 2", "correct"),
    ("Solve 2x + 3 < 7.", "2x < 4\nx <= 2", "incorrect"),
    ("Solve -3x + 4 >= 10.", "-3x >= 6\nx >= -2", "incorrect"),
    ("Solve -3x + 4 >= 10.", "-3x >= 6\nx <= -2", "correct"),
    ("Solve -3x + 4 >= 10.", "-3x >= 6\nx >= -2\nWait, dividing by a negative flips it, so x <= -2.", "flawed_reasoning"),
    (r"Solve $-3 < 2x + 1 \le 7$.", r"Subtract 1: $-4 < 2x \le 6$, so $-2 < x \le 3$. Answer: $(-2, 3]$", "correct"),
    (r"Solve $-3 < 2x + 1 \le 7$.", r"$-2 < x < 3$", "incorrect"),
    (r"Solve $-3 < 2x + 1 \le 7$.", "2x + 1 > -3 gives x > -2, and 2x + 1 <= 7 gives x <= 3. So -2 < x <= 3.", "correct"),
    (r"Solve $-3 < 2x + 1 \le 7$.", "-4 < 2x <= 6\n-2 > x >= 3\nSo -2 < x <= 3.", "flawed_reasoning"),
    (r"Solve $-3 < 2x + 1 \le 7$.", "-4 < 2x <= 8\n-2 < x <= 3", "flawed_reasoning"),
    ("Solve |x - 2| > 3.", "x - 2 > 3 or x - 2 < -3, so x > 5 or x < -1.", "correct"),
    ("Solve |x - 2| > 3.", "Case 1: x - 2 > 3, so x > 5.\nCase 2: x - 2 < -3, so x < -1.\nSo x > 5 or x < -1.", "correct"),
    ("Solve |x - 2| > 3.", "x - 2 > 3 -> x > 5\nx - 2 < -3 -> x < -1\nSo x < -1 or x > 5.", "correct"),
    ("Solve |x - 2| > 3.", "x - 2 > 3 gives x > 5. The answer is x > 5.", "incorrect"),
    ("Solve |x - 2| > 3.", "Rewrite: -3 < x - 2 < 3\nSo x < -1 or x > 5.", "flawed_reasoning"),
    ("Solve |x - 2| < 3.", "x - 2 < 3 or x - 2 > -3\nSo -1 < x < 5.", "flawed_reasoning"),
    ("Solve x^2 - 5x + 6 < 0.", "(x - 2)(x - 3) < 0. Test x = 0: 6 > 0, not a solution. The solution is 2 < x < 3.", "correct"),
    ("Solve x^2 - 5x + 6 < 0.", r"Critical points x = 2 and x = 3. So $x \in (-\infty, 2) \cup (3, \infty)$.", "incorrect"),
    ("Solve x^2 - 5x + 6 < 0.", "Factor: (x + 2)(x + 3) < 0\nThe solution is 2 < x < 3.", "flawed_reasoning"),
    ("Solve x^2 - 4x - 45 >= 0.", "(x - 5)(x + 9) >= 0 -> x = -5 and x = 9 -> Answer: x <= -5 or x >= 9", "flawed_reasoning"),
    ("Solve x^2 - 5x + 6 >= 0 and write the solution in interval notation.", r"$\boxed{(-\infty, 2] \cup [3, \infty)}$", "correct"),
    ("Solve x^2 + 1 > 0.", "x^2 is never negative, so this holds for all real numbers.", "correct"),
    ("Solve x^2 + 1 < 0.", "There is no solution.", "correct"),
    ("Solve 2x + 3 < 7.", "We get x < 2.5.", "incorrect"),
    ("Solve 3x - 1 > 0.", "x > 0.333", "correct"),
    ("Solve 2x + 3 < 7.", "I think it's probably around 2.", "unverified"),
    # Rational: the denominator's zero is never included.
    ("Solve (x - 1)/(x + 2) >= 0.", "x < -2 or x >= 1", "correct"),
    ("Solve (x - 1)/(x + 2) >= 0.", "x <= -2 or x >= 1", "incorrect"),
    # Irrational endpoints, exact or rounded.
    ("Solve x^2 < 2.", r"$-\sqrt{2} < x < \sqrt{2}$", "correct"),
    ("Solve x^2 < 2.", "-1.414 < x < 1.414", "correct"),
    # Everything but a point.
    ("Solve x^2 - 6x + 9 > 0.", "All real numbers except 3: x < 3 or x > 3.", "correct"),
    ("Solve x^2 - 6x + 9 > 0.", "x ≠ 3", "correct"),
    ("Solve x^2 - 6x + 9 > 0.", "All real numbers except -3.", "incorrect"),
    ("Solve x^2 - 6x + 9 > 0.", "All real numbers.", "incorrect"),
    ("Solve x^2 - 6x + 9 <= 0.", "(x - 3)^2 <= 0, so x = 3.", "correct"),
    # Setup and conclusion in one sentence; a tested point is not the claim.
    ("Solve x^2 - 5x + 6 < 0.", "Critical points 2 and 3, so x < 2 or x > 3.", "incorrect"),
    ("Solve x^2 - 5x + 6 < 0.", "The critical points are 2 and 3, so 2 < x < 3.", "correct"),
    ("Solve x^2 - 5x + 6 < 0.", "2 < x < 3. Test x = 0: 6 > 0, so x = 0 is not a solution.", "correct"),
]


@pytest.mark.parametrize("question, answer, verdict", CASES)
def test_inequality_verdicts(question, answer, verdict):
    assert analyze(question, answer).verdict == verdict


def test_messages_name_the_mistake():
    flip = analyze("Solve -3x + 4 >= 10.", "x >= -2")
    assert flip.correction.startswith("x ≤ -2")
    assert any("reverses the inequality sign" in c.message for c in flip.checks)
    endpoint = analyze("Solve 2x + 3 < 7.", "x <= 2")
    assert any("endpoint x = 2 is not part of the solution" in c.message for c in endpoint.checks)
    assert endpoint.claimed == "x ≤ 2"


def test_limit_with_of_is_parsed_without_prose():
    p = parse_problem("Find lim x -> 0 of sin(x)/x")
    assert p.kind == "limit" and p.expr == sp.sin(x) / x
    assert parse_problem("Find lim x -> 0 of the function sin(x)/x").kind == "unknown"


def test_inequality_benchmark_is_deterministic_and_disjoint():
    from experiments.benchmark.inequalities import generate

    a, b = generate(seed=7, n_dev=3, n_test=3), generate(seed=7, n_dev=3, n_test=3)
    assert a == b
    dev = {r["problem_id"] for r in a["ineq_dev"]}
    assert dev.isdisjoint({r["problem_id"] for r in a["ineq_test"]})
    assert {r["question"] for r in a["ineq_dev"]}.isdisjoint({r["question"] for r in a["ineq_test"]})


# --- Systems of inequalities and integer conditions (v1.5) ------------------------------------------

SYSTEM_CASES = [
    ("Solve the system of inequalities x + 1 > 3 and 2x - 5 <= 7.", "x > 2 and x <= 6, so 2 < x <= 6.", "correct"),
    ("Solve the system of inequalities x + 1 > 3 and 2x - 5 <= 7.", "x > 2 and x <= 6, so (2, 6].", "correct"),
    ("Solve the system of inequalities x + 1 > 3 and 2x - 5 <= 7.", "x > 2 and x <= 6, so x > 2 or x <= 6.", "incorrect"),
    ("Solve the system of inequalities x + 1 > 3 and 2x - 5 <= 7.", "x > 2. So x > 2.", "incorrect"),
    ("Solve the system of inequalities x + 1 > 3 and 2x - 5 <= 7.", "x > 3 and x <= 6, so 2 < x <= 6.", "flawed_reasoning"),
    ("Solve the compound inequality -2y - 2 ≥ 2 and -2y - 1 < 2.", "y ≤ -2 and y > -3/2, so there is no solution.", "correct"),
    ("Find all x that satisfy both -3x + 1 < 7 and x - 4 ≤ 0.", "-3x < 6, so x > -2. x ≤ 4. So -2 < x ≤ 4.", "correct"),
    ("Find all x that satisfy both -3x + 1 < 7 and x - 4 ≤ 0.", "-3x < 6, so x < -2. x ≤ 4. So x < -2.", "incorrect"),
]

INTEGER_CASES = [
    ("What is the smallest integer x such that 3x > 7?", "x > 7/3, so the smallest integer is 3.", "correct"),
    ("What is the smallest integer x such that 3x > 7?", "x > 7/3 ≈ 2.33, so x = 2.", "incorrect"),
    ("What is the largest integer n such that 2n - 6 < -19?", "2n < -13, n < -13/2, so n = -7.", "correct"),
    ("What is the largest integer n such that 2n - 6 < -19?", "2n < -13, n < -13/2, so n = -6.", "incorrect"),
    ("What is the greatest integer x for which 2x + 8 < -6?", "2x < -14, x < -7, so the answer is -7.", "incorrect"),
    ("How many integers satisfy -23 ≤ 3n - 2 ≤ 13?", "-21 ≤ 3n ≤ 15, -7 ≤ n ≤ 5, so there are 13.", "correct"),
    ("How many integers satisfy -23 ≤ 3n - 2 ≤ 13?", "-21 ≤ 3n ≤ 15, -7 ≤ n ≤ 5, so 5 - (-7) = 12.", "incorrect"),
    ("How many positive integers x satisfy |x - 1| ≤ 13/2?", "-11/2 ≤ x ≤ 15/2, so x = 1, ..., 7: there are 7.", "correct"),
    ("Find the sum of all integers x such that |x - 4| ≤ 3.", "1 ≤ x ≤ 7, so 1 + 2 + ... + 7 = 28.", "correct"),
    ("Find the sum of all integers x such that |x - 4| ≤ 3.", "1 ≤ x ≤ 9, so 1 + 2 + ... + 7 = 28.", "flawed_reasoning"),
    ("Find the sum of the integer solutions of n^2 - 2n - 3 < 0.", "(n + 1)(n - 3) < 0, so -1 < n < 3: 0 + 1 + 2 = 3.", "correct"),
    ("Find the sum of the integer solutions of n^2 - 2n - 3 < 0.", "(n + 1)(n - 3) < 0, so -1 < n < 3: -1 + 0 + 1 + 2 + 3 = 5.", "incorrect"),
]


@pytest.mark.parametrize("question, answer, verdict", SYSTEM_CASES + INTEGER_CASES)
def test_systems_and_integer_conditions(question, answer, verdict):
    assert analyze(question, answer).verdict == verdict


def test_system_and_integer_condition_parsing():
    p = parse_problem("Solve the system of inequalities x + 1 > 3 and 2x - 5 <= 7.")
    assert p.kind == "inequality" and len(p.relations) == 2
    assert p.describe().startswith("Solve the system")
    p = parse_problem("How many positive integers x satisfy |x - 1| ≤ 13/2?")
    assert p.kind == "value" and p.relations
    assert parse_problem("What is the smallest integer x such that 3x > 7 and x is a multiple of 5?").kind == "unknown"


def test_integer_runs():
    from backend.app.symbolic.value import integer_runs

    assert integer_runs(sp.Interval.open(sp.Rational(7, 3), 6)) == [(3, 5)]
    assert integer_runs(sp.Interval(-2, 2) - sp.FiniteSet(0)) == [(-2, -1), (1, 2)]
    assert integer_runs(sp.Interval.Lopen(2, sp.oo)) == [(3, sp.oo)]
    assert integer_runs(sp.Interval.open(sp.Rational(1, 3), sp.Rational(2, 3))) == []


def test_superset_step_must_keep_the_boundary():
    # "one half" of |x - 3| <= 9/2 keeps a boundary point; an interval with a boundary of its own is wrong
    ok = analyze("Find the number of integers x such that |x - 3| ≤ 9/2.", "x ≥ -3/2 and x ≤ 15/2, so x = -1, ..., 7: there are 9.")
    assert ok.verdict == "correct"
    bad = analyze("Find the number of integers x such that |x - 3| ≤ 9/2.", "-3/2 ≤ x ≤ 19/2, so x = -1, ..., 7: there are 9.")
    assert bad.verdict == "flawed_reasoning"


@pytest.mark.parametrize("module, split", [("trig", "trig"), ("conditions", "cond")])
def test_v15_benchmarks_are_deterministic_and_disjoint(module, split):
    import importlib

    generate = importlib.import_module(f"experiments.benchmark.{module}").generate
    a, b = generate(seed=7, n_dev=3, n_test=3), generate(seed=7, n_dev=3, n_test=3)
    assert a == b
    dev, test = a[f"{split}_dev"], a[f"{split}_test"]
    assert {r["problem_id"] for r in dev}.isdisjoint({r["problem_id"] for r in test})
    assert {r["question"] for r in dev}.isdisjoint({r["question"] for r in test})
    assert {r["label_hallucinated"] for r in dev} == {0, 1}
