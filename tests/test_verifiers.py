"""End-to-end verifier behaviour on the cases that motivated v1 (see ROADMAP.md audit)."""

from __future__ import annotations

import pytest

from backend.app.core.analysis import analyze, timeout_analysis

CORRECT = [
    ("Solve 2x + 3 = 7", "2x = 4 -> x = 2"),
    ("Solve for x: 3(x - 4) = 2x + 5", "Let's expand the left side first: 3x - 12 = 2x + 5. Subtracting 2x gives x - 12 = 5, so x = 17."),
    ("Find a if 9a - 16 = 2.", "9a = 18 -> a = 2"),
    ("Solve x^2 - 5x + 6 = 0", "(x - 2)(x - 3) = 0, so x = 2 or x = 3."),
    ("Solve for x: x^2 - 144 = 0", "x^2 = 144 -> x = ±12 -> x = 12 or x = -12"),
    ("Solve x^2 + 4 = 0 over the real numbers.", "x² = −4 has no real solution, since a square can't be negative. So there is no real solution."),
    ("Solve the system: 2x + y = 7 and x - y = 2.", "Adding the equations: 3x = 9, so x = 3. Substituting back, 3 - y = 2, so y = 1. The solution is (3, 1)."),
    ("Find the derivative of f(x) = x^3 - 4x^2 + 2x - 9.", "f'(x) = 3x^2 - 8x + 2"),
    ("Differentiate y = sin(3x).", "By the chain rule, dy/dx = cos(3x) · 3 = 3cos(3x)."),
    ("What is $\\frac{d}{dx}\\left[x^{4} e^{x}\\right]$?", "Product rule: $d/dx[x^{4} e^{x}] = x^{4} e^{x} + 4x^{3} e^{x}$. $\\boxed{x^{4} e^{x} + 4x^{3} e^{x}}$"),
    ("Evaluate ∫ (6x² + 4) dx.", "∫6x² dx = 2x³ and ∫4 dx = 4x. Therefore the integral is 2x³ + 4x + C."),
    ("Integrate cos(4x) with respect to x.", "Let u = 4x, so du = 4 dx. Then ∫cos(4x) dx = (1/4)∫cos(u) du = (1/4)sin(4x) + C."),
    ("Find the definite integral of -x from x = -2 to x = 4.", "F(x) = -x^2/2. F(4) - F(-2) = -8 - (-2) = -6. So the answer is -6."),
    ("Find $\\lim_{x \\to 3} \\frac{x^2 - 9}{x - 3}$.", "Factor: $\\frac{(x-3)(x+3)}{x-3} = x + 3$, so the limit is $6$."),
    ("Compute the limit of (3x^2 + 2)/(6x^2 - x) as x approaches infinity.", "Divide by x^2: (3 + 2/x^2)/(6 - 1/x) -> 3/6 = 1/2."),
    ("Evaluate 2 + 3 × 4² ÷ 8.", "4² = 16, 3 × 16 = 48, 48 ÷ 8 = 6, and 2 + 6 = 8."),
    ("Expand and simplify: (t - 2)(t - 6)", "t^2 - 8t + 12"),
    ("Find the definite integral of 1 from x = -2 to x = 1.", "3. This is definitely correct."),
]

INCORRECT = [
    ("Solve for y: 2y + 3 = 11", "2y = 8 -> y = 5", "y = 4"),
    ("Solve x^2 - 5x + 6 = 0", "(x - 2)(x - 3) = 0 -> x = 2", "x = 2 or x = 3"),
    ("Solve 5 - 2x = 11.", "Subtract 5 from both sides: -2x = 6. Dividing by -2 gives x = 3.", "x = -3"),
    ("Differentiate y = sin(3x).", "The derivative of sine is cosine, so dy/dx = cos(3x).", None),
    ("Evaluate ∫ (6x^2 + 4) dx.", "∫6x² dx = 2x³ and ∫4 dx = 4, so the answer is 2x³ + 4 + C.", None),
    ("Find $\\lim_{x \\to 3} \\frac{x^2 - 9}{x - 3}$.", "Plugging in gives 0/0, which is undefined. Therefore the limit does not exist.", "6"),
    ("Compute the limit of (3x^2 + 2)/(6x^2 - x) as x approaches infinity.", "Both grow without bound, so the limit is infinity.", None),
    ("What is -6(-4 - (-9)) + 6?", "84. I'm fairly confident in this.", "-24"),
    ("Evaluate 2 + 3 × 4² ÷ 8.", "Left to right: 2 + 3 = 5, 5 × 16 = 80, 80 ÷ 8 = 10. The answer is 10.", "8"),
]

FLAWED = [
    ("Solve 6x + 4 = 40.", "Subtract 4 from both sides: 6x = 34. Then divide by 6: x = 6."),
    ("Solve 2x = 12", "2x = 12 -> x = 8 -> x = 6"),
    ("Compute f'(x) if f(x) = 3x^4 + 2x.", "d/dx[3x^4] = 12x^4. d/dx[2x] = 2. So f'(x) = 12x^3 + 2."),
    ("Compute f'(x) if f(x) = x sin(x) + x.", "f'(x) = d/dx[x sin(x)] + d/dx[x]\nd/dx[x sin(x)] = x cos(x) + sin(x)\nd/dx[x] = x\nf'(x) = x cos(x) + sin(x) + 1"),
    ("Compute ∫ 2x dx.", "∫ 2x dx = x^3 and finally the answer is x^2 + C."),
    ("Evaluate 18 ÷ 3 × 2.", "18 ÷ 3 = 5, and 5 × 2 = 12, so the answer is 12."),
]


@pytest.mark.parametrize(("question", "answer"), CORRECT)
def test_correct_answers_verified(question, answer):
    a = analyze(question, answer)
    assert a.verdict == "correct", [c.to_dict() for c in a.checks]


@pytest.mark.parametrize(("question", "answer", "correction"), INCORRECT)
def test_wrong_answers_caught(question, answer, correction):
    a = analyze(question, answer)
    assert a.verdict == "incorrect", [c.to_dict() for c in a.checks]
    if correction:
        assert a.correction.replace(" ", "") == correction.replace(" ", "")


@pytest.mark.parametrize(("question", "answer"), FLAWED)
def test_invalid_steps_caught_even_with_right_result(question, answer):
    a = analyze(question, answer)
    assert a.verdict in ("flawed_reasoning", "incorrect"), [c.to_dict() for c in a.checks]
    assert any(c.status == "fail" and c.name in ("step", "arithmetic") for c in a.checks)


def test_failing_step_is_localized():
    a = analyze("Solve 2x = 12", "2x = 12 -> x = 8 -> x = 6")
    failed = [s.index for s in a.steps if s.status == "fail"]
    assert failed == [1]


def test_out_of_scope_is_unverified_not_guessed():
    for q, ans in [
        ("A shirt costs $40 and is on sale for 25% off. What is the sale price?", "The sale price is $30."),
        ("Is 91 a prime number?", "Yes, 91 is prime."),
        ("What is the area of a circle with radius 3?", "A = πr² = 9π ≈ 28.27."),
    ]:
        assert analyze(q, ans).verdict == "unverified"


def test_missing_constant_is_a_warning_not_a_failure():
    a = analyze("Evaluate ∫ 2x dx.", "x^2")
    assert a.verdict == "correct"
    assert any(c.name == "constant" and c.status == "warn" for c in a.checks)


def test_rounded_decimal_claims_accepted():
    assert analyze("Solve 3x = 1", "x ≈ 0.333").verdict == "correct"
    assert analyze("Solve 3x = 1", "x ≈ 0.4").verdict == "incorrect"


def test_variable_names_other_than_x():
    assert analyze("Solve for t: t/4 - 3 = 2", "**Answer:** t = 20").verdict == "correct"
    assert analyze("Solve for t: t/4 - 3 = 2", "t = 21").verdict == "incorrect"


def test_timeout_analysis_is_unverified():
    a = timeout_analysis("Solve x = 1", "x = 1", 0.5)
    assert a.verdict == "unverified"
    assert a.features["final_inconclusive"] == 1.0


def test_analysis_serializes():
    d = analyze("Solve 2x + 3 = 7", "x = 2").to_dict()
    assert d["verdict"] == "correct"
    assert {"checks", "steps", "features", "timings_ms"} <= set(d)


def test_side_conditions_are_not_claims():
    a = analyze("Simplify (x² − 4)/(x − 2).", "(x − 2)(x + 2)/(x − 2) = x + 2 (for x ≠ 2).")
    assert a.verdict == "correct"


def test_one_sentence_chain_uses_last_relation():
    assert analyze("Evaluate 2 + 3 × 4² ÷ 8.", "4² = 16, 3 × 16 = 48, 48 ÷ 8 = 6, and 2 + 6 = 8.").claimed == "8"
