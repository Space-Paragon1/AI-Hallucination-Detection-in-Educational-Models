"""Behaviour added for real LLM solutions (ProcessBench dev error analysis, v1.1).

Every rule here exists because a real solution produced a false alarm or a missed error; the
tests pin the intended behaviour so later changes cannot silently undo it.
"""

from __future__ import annotations

import pytest

from backend.app.core.analysis import analyze
from backend.app.core.scoring import EVIDENCE_BOUNDS
from backend.app.policy.decision import STUDENT_LEVELS, decide
from backend.app.symbolic.extract import split_steps, step_paragraphs
from backend.app.symbolic.normalize import normalize_expression, normalize_text
from backend.app.symbolic.parser import MathParseError, parse_math
from backend.app.symbolic.problem import parse_problem

WORD_PROBLEM = "A baker sells muffins in boxes. How many muffins does she sell in total?"


# --- Scope gate: only problems whose every condition the verifier models -----------------------


@pytest.mark.parametrize(
    "question, kind",
    [
        ("Solve 2x + 3 = 7.", "equation"),
        ("Solve for x: x^2 - 5x + 6 = 0", "equation"),
        ("Find the derivative of x^2 sin(x).", "derivative"),
        (r"Compute $\dbinom{182}{180}$.", "evaluate"),
        # A goal on top of the equation is a value problem (the goal is computed, not ignored) ...
        ("Find the sum of the solutions of x^2 - 5x + 6 = 0.", "value"),
        ("Find the positive integer x such that 4x^3 - 41x^2 + 10x = 1989.", "value"),
        ("Find the remainder when 2^100 is divided by 7.", "value"),
        # ... but a condition no pattern models is still not claimed.
        ("Find the sum of the positive solutions of x^2 - 5x + 6 = 0.", "unknown"),
        ("Find the sum of the solutions of x^2 - 5x + 6 = 0 in the interval [0, 2].", "unknown"),
        # The imaginary unit is not a real variable.
        ("Solve i^2 + x = 3.", "unknown"),
    ],
)
def test_scope_gate(question, kind):
    assert parse_problem(question).kind == kind


# --- Normalization of textbook notation ------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"4\frac{5}{8}", "(4 + 5/8)"),
        ("1,234,567 + 2,000", "1234567 + 2000"),
        ("(5,100)", "(5,100)"),
        ("1, 2, 3", "1, 2, 3"),
        (r"1{,}000", "1000"),
        (r"$8! = 40320$", "factorial(8) = 40320"),
        (r"$\dbinom{10}{3}$", "binomial(10,3)"),
        (r"$\lfloor 3.7 \rfloor$", "floor( 3.7 )"),
        ("The answer is 5!", "The answer is 5!"),  # exclamation, not converted
    ],
)
def test_normalize_notation(text, expected):
    assert normalize_text(text) == expected


def test_trailing_bang_after_number_is_kept_so_it_cannot_become_a_different_number():
    assert normalize_expression("5!?") == "5!"
    assert normalize_expression("x = 3.") == "x = 3"
    with pytest.raises(MathParseError):
        parse_math(normalize_expression("5!"))


def test_plain_text_factorial_question_is_not_misread():
    # "6! - 5!?" must not evaluate as 720 - 5.
    assert analyze("What is 6! - 5!?", "720 - 120 = 600").verdict == "unverified"
    assert analyze("What is $6! - 5!$?", "720 - 120 = 600").verdict == "correct"


# --- Parser: new functions are bounded --------------------------------------------------------


@pytest.mark.parametrize(
    "text, value",
    [
        ("factorial(8)", 40320),
        ("binomial(182,180)", 16471),
        ("gcd(180,168)", 12),
        ("lcm(4,6)", 12),
        ("floor(3.7)", 3),
        ("ceiling(-2.5)", -2),
        # More than two arguments: SymPy's lcm(4, 6, 8) reads 8 as a polynomial generator and returns 12.
        ("lcm(4,6,8)", 24),
        ("gcd(12,18,24)", 6),
        ("gcd(-12,18)", 6),
        ("gcd(2^3,12)", 4),
        ("lcm(2*3,4)", 12),
        ("gcd(6^2*10^2,15^4)", 225),
    ],
)
def test_bounded_functions(text, value):
    assert parse_math(text) == value


@pytest.mark.parametrize(
    "text",
    [
        "factorial(10^9)",
        "factorial(factorial(10))",
        "binomial(10^9, 5*10^8)",
        "factorial(2^(2^100))",
        "(1,2)",
        "sin(1,2)",
        "2009 1005",
        # gcd and lcm are the number-theory functions: integers only, no polynomial gcds.
        "gcd(x,6)",
        "gcd(2.5,5)",
        "lcm(4)",
        "gcd(6^210^2,15^4)",  # 6^(210^2) has 34,000 digits; LaTeX "6^210^2" usually means 6^2 * 10^2
        "gcd(2^(1/2),4)",
    ],
)
def test_parser_rejects(text):
    with pytest.raises(MathParseError):
        parse_math(text)


# --- Generic arithmetic mode (problems the verifier does not model) ---------------------------


@pytest.mark.parametrize(
    "answer, verdict",
    [
        ("Each box has 12 muffins and she sells 7 boxes, so 12 * 7 = 84 muffins.", "unverified"),
        ("Each box has 12 muffins and she sells 7 boxes, so 12 * 7 = 74 muffins.", "flawed_reasoning"),
        (r"There are $\binom{10}{3} = 130$ ways.", "flawed_reasoning"),
        ("There are 5! = 100 orders.", "flawed_reasoning"),
        # Approximate decimals within 0.1% are fine.
        ("The rate is 504.67 / 50.82 = 9.931 muffins per minute.", "unverified"),
        # Stated false, tested hypotheses, substitutions: the writer does not assert them.
        ("Check: 3 + 4 = 8 (False), so try again. 3 + 5 = 8.", "unverified"),
        ("Suppose 2 + 2 = 5; then we get a contradiction.", "unverified"),
        # Letters cancel or are unknown: not a numeric claim.
        ("f(6)/f(3) = 2, so 0 * x = 0.", "unverified"),
        # A bare number after an operator word ("g ∇ 6 = 45") is not a whole claim.
        ("Then g ∇ 6 = 45.", "unverified"),
        # "4sqrt(3) / 6sqrt(3)" is ambiguous: not checked.
        ("4sqrt(3) / 6sqrt(3) = 2/3", "unverified"),
    ],
)
def test_generic_arithmetic(answer, verdict):
    assert analyze(WORD_PROBLEM, answer).verdict == verdict


def test_modular_steps_are_not_read_as_arithmetic():
    # The final remainder is checked; "3 * 4 = 2 mod 5" is not an arithmetic error.
    result = analyze("Find the remainder when 17 is divided by 5.", "17 = 2 (mod 5), and 3 * 4 = 2 mod 5.")
    assert result.verdict == "correct"
    assert not [c for c in result.checks if c.name == "arithmetic"]


def test_integer_division_is_exempt_only_with_whole_count_language():
    # "100 / 7 = 14 full boxes" is integer division; a bare "2250 / 360 = 6" is an arithmetic error.
    assert analyze(WORD_PROBLEM, "There are 100 / 7 = 14 full boxes.").verdict == "unverified"
    assert analyze(WORD_PROBLEM, "She makes 2250 / 360 = 6 full boxes with 90 left.").verdict == "unverified"
    assert analyze(WORD_PROBLEM, "So the total is 2250 / 360 = 6.").verdict == "flawed_reasoning"


def test_claims_the_writer_disowns_are_not_flagged():
    assert analyze(WORD_PROBLEM, "This gives 1/8 = 1 which is not correct as written, so we start over.").verdict == "unverified"


# --- Equation steps: case enumeration is not a lost root --------------------------------------


def test_case_enumeration_across_lines_is_not_a_lost_root():
    answer = "(x - 6)(x - 3) = 0\nx - 6 = 0 gives x = 6\nx - 3 = 0 gives x = 3\nSo x = 3 or x = 6."
    assert analyze("Solve x^2 - 9x + 18 = 0.", answer).verdict == "correct"


def test_really_lost_root_is_still_reported():
    answer = "(x - 6)(x - 3) = 0\nso x = 3."
    assert analyze("Solve x^2 - 9x + 18 = 0.", answer).verdict == "incorrect"


# --- Display ------------------------------------------------------------------------------------


def test_pretty_reads_like_a_textbook_and_round_trips():
    import sympy as sp

    from backend.app.symbolic.equivalence import pretty

    x = sp.Symbol("x")
    cases = {
        x * (x * sp.cos(x) + 2 * sp.sin(x)): "x(x cos(x) + 2 sin(x))",
        2 * sp.sin(x): "2 sin(x)",
        x**2 * sp.cos(x) + 2 * x * sp.sin(x): "x^2 cos(x) + 2x sin(x)",
        (x + 1) * (x - 2): "(x - 2)(x + 1)",
    }
    for expr, text in cases.items():
        assert pretty(expr) == text
        assert sp.simplify(parse_math(text) - expr) == 0


# --- Paragraphs --------------------------------------------------------------------------------


def test_step_paragraphs_align_with_steps():
    text = "First line.\nSecond line.\n\nNew paragraph."
    steps, paragraphs = split_steps(text), step_paragraphs(text)
    assert len(steps) == len(paragraphs)
    assert paragraphs[0] == paragraphs[1] != paragraphs[-1]
    assert "New paragraph" in paragraphs[-1]


# --- Unverified answers always go to review ---------------------------------------------------


def test_unverified_risk_is_always_review_at_every_level():
    lo, hi = EVIDENCE_BOUNDS["unverified"]
    for level in [*STUDENT_LEVELS, None]:
        for risk in (lo, (lo + hi) / 2, hi):
            assert decide(risk, level).action == "ask_clarifying_or_verify", (level, risk)
