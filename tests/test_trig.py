"""Trigonometric equations (v1.5): periodic solution sets, degrees, families with an integer parameter,
and step checks; plus arithmetic written in degrees."""

from __future__ import annotations

import pytest
import sympy as sp

from backend.app.core.analysis import analyze
from backend.app.symbolic.parser import parse_math
from backend.app.symbolic.problem import parse_problem
from backend.app.symbolic.trig import (
    TrigAbstain,
    describe_general,
    find_domain,
    periodic,
    question_unit,
    read_angle,
    same_set,
    solve_periodic,
    subset,
)

PI = sp.pi
x = sp.Symbol("x")


# --- Periodic sets ---------------------------------------------------------------------------------


def test_periodic_sets_compare_as_residues():
    two = periodic([((PI / 6, 5 * PI / 6), 2 * PI)])
    alternating = periodic([((PI / 6,), 2 * PI), ((5 * PI / 6,), 2 * PI)])
    assert same_set(two, alternating)
    assert not same_set(two, periodic([((PI / 6,), PI)]))  # the period halved is a different set
    assert subset(periodic([((PI / 6,), 2 * PI)]), two)
    assert same_set(periodic([((0,), PI)]), periodic([((0, PI), 2 * PI)]))


def test_solve_periodic_and_description():
    s = solve_periodic(2 * sp.cos(x) + 1, x, "rad")
    assert same_set(s, periodic([((2 * PI / 3, 4 * PI / 3), 2 * PI)]))
    assert describe_general(s, "x", "rad") == "x = 2π/3 + 2kπ or x = 4π/3 + 2kπ (k an integer)"
    assert solve_periodic(sp.sin(x) - 2, x, "rad").empty


# --- Units and domains -----------------------------------------------------------------------------


def test_degrees_in_expressions():
    assert parse_math("sin(30°)") == sp.sin(PI / 6)
    assert parse_math("(x + 30)°", {"x"}).equals((x + 30) * PI / 180)
    assert parse_math(r"30^{\circ}") == PI / 6


@pytest.mark.parametrize(
    "q, unit",
    [
        ("Solve 2cos(x) + 1 = 0 for 0° ≤ x < 360°.", "deg"),
        ("Solve sin x = 0.5 for 0 <= x <= 360", "deg"),
        ("Solve sin x = 1/2 for x between 0 and 180 degrees.", "deg"),
        ("Solve sin x = 1/2 for 0 <= x < 2pi.", "rad"),
    ],
)
def test_question_unit(q, unit):
    assert question_unit(q, "x") == unit


def test_angles_and_domains():
    assert read_angle("150", "deg") == 150  # degree questions are solved in degrees
    assert read_angle("5pi/6", "rad") == 5 * PI / 6
    with pytest.raises(TrigAbstain):
        read_angle("pi/6°", "deg")  # both units at once
    d = find_domain("Solve sin x = 0 on [0, 2pi).", "x", "rad")
    assert d.interval == sp.Interval.Ropen(0, 2 * PI)
    d = find_domain("Solve sin x = 0 for 0 < x <= pi.", "x", "rad")
    assert d.interval == sp.Interval.Lopen(0, PI)


@pytest.mark.parametrize(
    "q, needle",
    [
        ("Solve 2sin(x) - 1 = 0 for 0 <= x < 2pi.", "0 ≤ x < 2π"),
        ("Find the general solution of 2cos(x) + 1 = 0.", "every solution"),
        (r"Solve $2\sin\theta = 1$ for $0 \le \theta < 2\pi$.", "theta"),
    ],
)
def test_problem_kind_and_summary(q, needle):
    p = parse_problem(q)
    assert p.kind == "trig"
    assert needle in p.describe()


def test_out_of_scope_is_not_claimed():
    # a condition the trig verifier does not model
    assert analyze("Solve sin x = 1/2 for 0 <= x < 2pi, given that x is acute.", "x = pi/6").verdict == "unverified"
    # transcendental: not a trig problem; a numeric root is still checked by substitution
    assert parse_problem("Solve sin x + x = 1.").kind == "equation"
    assert analyze("Solve sin x + x = 1.", "x ≈ 0.511").verdict == "correct"
    assert analyze("Solve sin x + x = 1.", "x = pi/6").verdict == "incorrect"


# --- Final answers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "q, a, want",
    [
        ("Solve 2sin(x) - 1 = 0 for 0 <= x < 2pi.", "2sin x = 1, so sin x = 1/2. x = pi/6 or x = 5pi/6.", "correct"),
        ("Solve 2sin(x) - 1 = 0 for 0 <= x < 2pi.", "sin x = 1/2, so x = pi/6.", "incorrect"),
        ("Solve 2sin(x) - 1 = 0 for 0 <= x < 2pi.", "sin x = 1/2, so x = pi/3 or x = 2pi/3.", "incorrect"),
        ("Solve 2sin(x) - 1 = 0 for 0 <= x < 2pi.", "sin x = 1/2\nx = pi/6\nx = 5pi/6", "correct"),
        ("Solve 2sin(x) - 1 = 0 for 0 <= x < 2pi.", "sin x = 1/2, so x = 30, 150.", "incorrect"),  # degrees for radians
        ("Solve 2sin(x) - 1 = 0 for 0 <= x < 2pi.", "sin x = 1/2, so x = pi/6, 5pi/6, 13pi/6.", "incorrect"),
        ("Solve 2cos(x) + 1 = 0 for 0° ≤ x < 360°.", "cos x = -1/2, so x = 120° or x = 240°.", "correct"),
        ("Solve 2cos(x) + 1 = 0 for 0° ≤ x < 360°.", "cos x = -1/2, so x = 120° or x = 300°.", "incorrect"),
        ("Solve 2cos(x) + 1 = 0 for 0° ≤ x < 360°.", "cos x = -1/2. The solutions are 120 and 240 degrees.", "correct"),
        ("Solve 2cos(x) + 1 = 0 for 0° ≤ x < 360°.", "cos x = -1/2, so x = 2pi/3 or x = 4pi/3.", "correct"),
        ("Find the general solution of 2cos(x) + 1 = 0.", "cos x = -1/2, so x = 2pi/3 + 2kpi or x = 4pi/3 + 2kpi, k ∈ Z.", "correct"),
        ("Find the general solution of 2cos(x) + 1 = 0.", "cos x = -1/2, so x = ±2pi/3 + 2kpi, where k is an integer.", "correct"),
        ("Find the general solution of 2cos(x) + 1 = 0.", "cos x = -1/2, so x = 2pi/3 + kpi.", "incorrect"),
        ("Find the general solution of 2cos(x) + 1 = 0.", "x = 2pi/3 + 2kpi or x = 4pi/3 + 2kpi, k an integer.", "correct"),
        ("Find the general solution of 2cos(x) + 1 = 0.", "cos x = -1/2, so x = 2pi/3 + 2kpi.", "incorrect"),
        ("Find the general solution of 2cos(x) + 1 = 0.", "x = 2pi/3 or x = 4pi/3", "incorrect"),
        ("Solve sin(x) = 1/2.", "x = (-1)^n pi/6 + n pi, n ∈ Z", "correct"),
        ("Solve sin(x) = 1/2.", "x = pi/6", "unverified"),  # a partial list is not wrong when no interval is given
        ("Solve sin(x) = 1/2.", "x = pi/3", "incorrect"),
        ("Solve tan(2x) = 1 on [0, pi).", "2x = pi/4 + k pi, so x = pi/8 + k pi/2. In [0, pi): x = pi/8, 5pi/8.", "correct"),
        ("Solve sin(x) = 0 for 0 <= x <= 2pi.", "x = 0, pi, 2pi", "correct"),
        ("Solve sin(x) = 0 for 0 <= x < 2pi.", "x = 0, pi, 2pi", "incorrect"),
        ("Solve sin x = 2.", "No solution, since -1 <= sin x <= 1.", "correct"),
        (r"Solve 2\sin\theta = 1 for 0 \le \theta < 2\pi", r"$\sin\theta = \frac{1}{2}$, so $\theta = \frac{\pi}{6}$ or $\theta = \frac{5\pi}{6}$.", "correct"),
        ("Solve 2sin^2 x - sin x - 1 = 0 on [0, 2pi).",
         "(2sin x + 1)(sin x - 1) = 0. sin x = 1 gives x = pi/2. sin x = -1/2 gives x = 7pi/6 or x = 11pi/6. So x = pi/2, 7pi/6, 11pi/6.", "correct"),
        ("Solve 2sin^2 x - sin x - 1 = 0 on [0, 2pi).",
         "(2sin x + 1)(sin x - 1) = 0. sin x = 1 gives x = pi/2. sin x = 1/2 gives x = pi/6 or x = 5pi/6. So x = pi/2, pi/6, 5pi/6.", "incorrect"),
        ("Solve sin(2x + 30°) = 1/2 for 0° < x < 180°",
         "2x + 30 = 150, so 2x = 120 and x = 60°. The other angles fall outside the interval. So x = 60°.", "correct"),
        ("Solve tan x = 2 for 0 < x < pi", "x = arctan(2) ≈ 1.107", "correct"),
        ("Solve tan x = 2 for 0 < x < pi", "x = arctan(2) ≈ 1.25", "incorrect"),
        ("Solve sin x = 0.5 for 0 <= x <= 360", "x = 30 or x = 150", "correct"),
        ("Find all solutions of 2 tan x = -2*sqrt(3)/3 on [0, 2π).", "tan x = -sqrt(3)/3 -> x = 5π/6, 11π/6 -> Answer: x = 5π/6 or x = 11π/6",
         "correct"),
        ("Solve tan x = sqrt(3) for 0° <= x < 360°.", "x = 60° or x = 240° or x = 600° I'm not 100% sure, though.", "incorrect"),
        ("Solve tan x = sqrt(3)/3 for all real x.", "Answer: x = π/3 + kπ (k an integer)", "incorrect"),
    ],
)
def test_trig_final_answers(q, a, want):
    assert analyze(q, a).verdict == want


def test_feedback_names_the_mistake():
    r = analyze("Find the general solution of 2cos(x) + 1 = 0.", "cos x = -1/2, so x = 2pi/3 + kpi.")
    msg = " ".join(c.message for c in r.checks if c.name == "final_answer")
    assert "2π/3 + 2kπ" in msg and "4π/3 + 2kπ" in msg
    r = analyze("Solve 2sin(x) - 1 = 0 for 0 <= x < 2pi.", "sin x = 1/2, so x = 30, 150.")
    assert "degrees" in " ".join(c.message for c in r.checks)


# --- Steps -----------------------------------------------------------------------------------------


def test_wrong_step_with_right_final_answer():
    q = "Find all solutions of 2 sin^2 x + sin x = 0 for 0° ≤ x < 360°."
    a = "sin x(2sin x + 1) = 0. Solve sin x = 0: x = 0°, 180°. Solve sin x = 1/2: x = 30°, 150°. So x = 0°, 180°, 210°, 330°."
    r = analyze(q, a)
    assert r.verdict == "flawed_reasoning"
    good = "sin x(2sin x + 1) = 0. Solve sin x = 0: x = 0°, 180°. Solve sin x = -1/2: x = 210°, 330°. So x = 0°, 180°, 210°, 330°."
    assert analyze(q, good).verdict == "correct"


def test_wrong_isolation_step():
    q = "Solve 2 sin x = -sqrt(2) for 0° <= x < 360°."
    a = "Divide by 2: sin x = -sqrt(2)/2. Isolate the function: sin x = sqrt(2)/2. So x = 225° or x = 315°."
    assert analyze(q, a).verdict == "flawed_reasoning"


# --- Arithmetic in degrees -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "a, want",
    [
        ("The reference angle is 30°, so the other angle is 180° - 30° = 150°. So x = 30° or x = 150°.", "correct"),
        ("The reference angle is 30°, so the other angle is 180° - 30° = 140°. So x = 30° or x = 150°.", "flawed_reasoning"),
        ("sin 30 = 1/2, so x = 30° or x = 150°.", "correct"),  # sin of a bare number read in degrees
    ],
)
def test_degree_arithmetic(a, want):
    assert analyze("Solve 2 sin x = 1 for 0° ≤ x < 360°.", a).verdict == want
