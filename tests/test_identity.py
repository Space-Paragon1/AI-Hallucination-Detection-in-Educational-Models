"""Proofs of identities: parsing, link checks, connection of the two sides, named slips (v1.7.0)."""

from __future__ import annotations

import pytest
import sympy as sp

from backend.app.core.analysis import analyze
from backend.app.core.categories import categorize
from backend.app.symbolic.parser import parse_math, parse_structure
from backend.app.symbolic.problem import parse_problem
from backend.app.verifiers.identity import counterexample, holds, name_slip

x, a, b = sp.symbols("x a b")
Q1 = "Prove that (a+b)^2 - (a-b)^2 = 4ab."
Q2 = r"Verify the identity $\frac{\sin^2 x}{1 - \cos x} = 1 + \cos x$."
Q3 = "Show that (x^2 - 1)/(x - 1) = x + 1 for all x where both sides are defined."
Q4 = "Prove that (x + 1)^2 = x^2 + 1."
Q5 = "Prove that sin(2x) = 2 sin x cos x."


@pytest.mark.parametrize(
    "question, lhs, rhs",
    [
        (Q1, "(a+b)^2 - (a-b)^2", "4ab"),
        (Q2, "sin(x)^2/(1 - cos(x))", "1 + cos(x)"),
        (Q3, "(x^2 - 1)/(x - 1)", "x + 1"),
        ("Prove the identity: tan x cos x = sin x", "tan(x) cos(x)", "sin(x)"),
        ("Show that x^3 - 1 = (x - 1)(x^2 + x + 1) is true.", "x^3 - 1", "(x - 1)(x^2 + x + 1)"),
        ("Demonstrate that e^(2x) = (e^x)^2 for every real x.", "e^(2x)", "(e^x)^2"),
    ],
)
def test_parse_identities(question, lhs, rhs):
    p = parse_problem(question)
    assert p.kind == "identity"
    assert p.equations[0] == (parse_math(lhs), parse_math(rhs))
    assert p.describe().startswith("Prove ")


@pytest.mark.parametrize(
    "question",
    [
        "Prove that n^3 - n is divisible by 6 for every integer n.",
        "Prove that if x > 0 then x + 1/x >= 2.",
        "Show that x = 2 is a solution of x^2 - 4 = 0.",
        "Prove that 1 + 2 + ... + n = n(n+1)/2.",
        "Prove that a^2 + b^2 >= 2ab.",
        "Prove that the square root of 2 is irrational.",
        "Prove that 2 + 2 = 4.",
    ],
)
def test_not_identities_are_unknown(question):
    assert parse_problem(question).kind == "unknown"


def test_other_kinds_untouched():
    assert parse_problem("Solve sin x = 1/2 for 0 <= x < 2pi").kind == "trig"
    assert parse_problem("Simplify (x^2 - 1)/(x - 1)").kind != "identity"


def test_holds():
    assert holds(parse_math("(a+b)^2"), parse_math("a^2 + 2ab + b^2")) is True
    assert holds(parse_math("(a+b)^2"), parse_math("a^2 + b^2")) is False
    assert holds(parse_math("sin(x)^2 + cos(x)^2"), sp.Integer(1)) is True
    assert holds(parse_math("(x^2 - 1)/(x - 1)"), parse_math("x + 1")) is True  # where both are defined
    assert holds(parse_math("ln(x^2)"), parse_math("2 ln(x)")) is True  # on the real domain of both


def test_counterexample_uses_simple_values():
    text = counterexample(parse_math("(x+1)^2"), parse_math("x^2 + 1"), (x,))
    assert text == "at x = 2, the left side is 9 and the right side is 5"
    assert "pi/6" in counterexample(parse_math("sin(2x)"), parse_math("2 sin(x)"), (x,))


@pytest.mark.parametrize(
    "lhs, rhs, phrase",
    [
        ("(a + b)^2", "a^2 + b^2", "power of a sum"),
        ("(a+b)^2 - (a-b)^2", "a^2 + b^2 - (a^2 + b^2)", "power of a sum"),
        ("sqrt(x^2 + 9)", "x + 3", "square root"),
        ("sin(2x)", "2 sin(x)", "sin 2u = 2 sin u cos u"),
        ("cos(2x)", "2cos(x)", "cos 2u"),
        ("1/(x + 1)", "1/x + 1", "reciprocal of a sum"),
        ("(a+b)^2", "a^2 + ab + b^2", ""),
    ],
)
def test_name_slip(lhs, rhs, phrase):
    got = name_slip(parse_math(lhs), parse_math(rhs))
    assert (phrase in got) if phrase else got == ""


def test_parse_structure_keeps_written_form():
    assert parse_structure("(x - 1)(x + 1)/(x - 1)") != parse_structure("x + 1")
    assert parse_math("(x - 1)(x + 1)/(x - 1)") == parse_math("x + 1")


@pytest.mark.parametrize(
    "question, answer",
    [
        (Q1, "(a+b)^2 - (a-b)^2 = (a^2 + 2ab + b^2) - (a^2 - 2ab + b^2) = 4ab, as required."),
        (Q1, "LHS = (a+b)^2 - (a-b)^2\n= (a^2 + 2ab + b^2) - (a^2 - 2ab + b^2)\n= 4ab = RHS"),
        (Q1, "Expanding: (a+b)^2 = a^2 + 2ab + b^2 and (a-b)^2 = a^2 - 2ab + b^2.\n"
             "So (a+b)^2 - (a-b)^2 = a^2 + 2ab + b^2 - a^2 + 2ab - b^2 = 4ab."),
        (Q2, r"$\frac{\sin^2 x}{1-\cos x} = \frac{1 - \cos^2 x}{1 - \cos x} = \frac{(1-\cos x)(1+\cos x)}{1-\cos x} = 1 + \cos x$"),
        (Q3, "(x^2 - 1)/(x - 1) = (x - 1)(x + 1)/(x - 1) = x + 1."),
        # The last expression simplifies to the right side as written.
        (Q1, "(a+b)^2 - (a-b)^2 = (a^2 + 2ab + b^2) - (a^2 - 2ab + b^2)"),
        (Q5, "Using the angle-sum formula, sin(2x) = sin(x + x) = sin x cos x + cos x sin x = 2 sin x cos x."),
        # Both sides reduced to a common expression.
        ("Prove that (x + 2)^2 - 4 = x(x + 4).", "LHS = (x+2)^2 - 4 = x^2 + 4x + 4 - 4 = x^2 + 4x.\nRHS = x(x+4) = x^2 + 4x.\nSo LHS = RHS."),
        (Q4, "(x+1)^2 = x^2 + 2x + 1, which is not x^2 + 1, so this is not an identity: at x = 1, 4 ≠ 2."),
    ],
)
def test_correct_proofs(question, answer):
    r = analyze(question, answer)
    assert r.verdict == "correct", [c.message for c in r.checks]


@pytest.mark.parametrize(
    "question, answer, verdict, phrase, category",
    [
        (Q1, "LHS = (a+b)^2 - (a-b)^2\n= a^2 + b^2 - (a^2 + b^2)\n= 4ab = RHS.", "flawed_reasoning", "power of a sum", "algebra_rule"),
        (Q2, r"$\frac{\sin^2 x}{1-\cos x} = \frac{1 + \cos^2 x}{1 - \cos x} = 1 + \cos x$", "flawed_reasoning",
         "does not hold", "invalid_step"),
        (Q5, "sin(2x) = 2 sin(x) = 2 sin x cos x", "flawed_reasoning", "double-angle", "algebra_rule"),
        (Q1, "(a+b)^2 - (a-b)^2 = (a^2 + 2ab + b^2) - (a^2 - 2ab - b^2) = 4ab + 2b^2. So the statement is false.",
         "incorrect", "is an identity", "wrong_answer"),
        (Q4, "(x+1)^2 = x^2 + 1^2 = x^2 + 1. Proved.", "incorrect", "not an identity", "wrong_answer"),
    ],
)
def test_wrong_proofs(question, answer, verdict, phrase, category):
    r = analyze(question, answer)
    assert r.verdict == verdict, [c.message for c in r.checks]
    assert any(phrase in c.message for c in r.checks), [c.message for c in r.checks]
    assert category in categorize(r.checks)


@pytest.mark.parametrize(
    "question, answer",
    [
        (Q1, "(a+b)^2 - (a-b)^2 = 4ab."),  # restating is not proving
        (Q2, "Check with x = pi/3: LHS = (3/4)/(1/2) = 3/2 and RHS = 3/2. So it holds."),  # an example is not a proof
        (Q2, "Multiply both sides by 1 - cos x: sin^2 x = (1 + cos x)(1 - cos x) = 1 - cos^2 x, which is true."),
        (Q1, "Expand and simplify; the terms cancel."),
        (Q2, "sin^2 x/(1 - cos x) = (1 - cos^2 x)/(1 - cos x)"),  # stops before the right side
    ],
)
def test_unconfirmed_proofs_are_unverified(question, answer):
    r = analyze(question, answer)
    assert r.verdict == "unverified", [c.message for c in r.checks]


def test_substitutions_are_not_judged():
    r = analyze(Q2, "Let u = cos x. Then sin^2 x/(1 - u) = (1 - u^2)/(1 - u) = 1 + u = 1 + cos x.")
    assert r.verdict != "flawed_reasoning"


def test_failing_step_is_marked():
    r = analyze(Q5, "sin(2x) = 2 sin(x)\n= 2 sin x cos x")
    assert r.steps[0].status == "fail"


def test_identity_in_api(client):
    body = client.post("/v1/score", json={"question": Q4, "model_answer": "(x+1)^2 = x^2 + 1. Done."}).json()
    assert body["verdict"] in ("incorrect", "flawed_reasoning")
    assert "algebra_rule" in body["categories"] or "wrong_answer" in body["categories"]
