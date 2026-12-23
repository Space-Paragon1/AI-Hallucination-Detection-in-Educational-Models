"""School questions of v1.11.0: ranges, sequences, bases, quadrants, factoring, rationalizing, k-letter words."""

from __future__ import annotations

import pytest

from backend.app.core.analysis import analyze
from backend.app.symbolic.problem import parse_problem
from backend.app.symbolic.school import to_base
from experiments.benchmark import school as generated

GOOD = [
    ("Find the sum of all multiples of 7 between 200 and 600.", "57 * (203 + 595)/2 = 22743\nFinal answer: 22743", "22750"),
    ("Find the sum of all multiples of 7 between 7 and 70, inclusive.", "385", "384"),
    ("How many integers from 1 to 100 are divisible by 6?", "16", "17"),
    ("How many multiples of 6 are there between 1 and 100?", "There are 16.", "There are 17."),
    ("What is the sum of all odd numbers between 10 and 50?", "600", "620"),
    ("Find the sum of the positive multiples of 3 less than 100.", "1683", "1584"),
    ("Find the sum of the first 20 positive odd integers.", "400", "420"),
    ("Find the 25th term of the arithmetic sequence 4, 9, 14, ...", "4 + 24 * 5 = 124\nFinal answer: 124", "129"),
    ("Find the sum of the first 10 terms of the geometric sequence 3, 6, 12, ...", "3069", "1536"),
    ("Find the sum of the infinite geometric series 6 + 2 + 2/3 + ....", "9", "18"),
    ("Convert 2026 from base 10 to base 7.", "2026 = 5*343 + 6*49 + 2*7 + 3 = 5623\nFinal answer: 5623", "3265"),
    ("Convert 2026 from base 10 to base 7.", "$2026_{10} = 5623_{7}$", "$2026_{10} = 5632_{7}$"),
    ("Convert 2026 from base 10 to base 7.", "Final answer: 5623₇ I'm not 100% sure, though.", "Final answer: 5624 (base 7)"),
    ("Convert 45 to binary.", "0010 1101", "101100"),
    ("Convert the base 5 number 10330 to base 10.", "715", "720"),
    ("Convert 2026 to hexadecimal.", "0x7EA", "7EB"),
    ("Rationalize the denominator of 6/sqrt(3).", "2*sqrt(3)", "6/sqrt(3)"),
    ("Rationalize the denominator: $\\frac{5}{3-\\sqrt{2}}$.", "$\\frac{15+5\\sqrt{2}}{7}$", "$\\frac{15-5\\sqrt{2}}{7}$"),
    ("Factor completely over the integers: 12x^3 - 28x^2 - 27x + 63.", "(2x-3)(2x+3)(3x-7)", "(4x^2-9)(3x-7)"),
    ("Factor x^2 - 5x + 6.", "(x-2)(x-3)", "x^2 - 5x + 6"),
    ("Factor 2x^2 - 6x + 4.", "2(x-1)(x-2)", "2(x^2 - 3x + 2)"),
    ("Factor completely: 3x^3 - 12x.", "3x(x-2)(x+2)", "3x(x^2-4)"),
    ("Factor x^2 + 1.", "x^2 + 1", "(x+1)^2"),
    ("If sin(A) = 5/13 with A in the second quadrant, find the exact value of tan(2A).", "-120/119", "120/119"),
    ("If sin(A) = 5/13, find cos(2A).", "119/169", "-119/169"),
    ("Given that $\\cos\\theta = -\\frac{3}{5}$ and $\\theta$ is in quadrant III, find $\\sin\\theta$.", "$-\\frac{4}{5}$", "$\\frac{4}{5}$"),
    ("If tan(x) = 3/4 and x is acute, find sin(x).", "3/5", "4/5"),
    ("Solve the 3x3 linear system: x + y + z = 6, x - y + z = 2, and x + y - z = 0.", "x = 1, y = 2, z = 3", "x = 1, y = 3, z = 2"),
    ("How many 4-letter codes can be made from the letters of BANANA?", "38", "360"),
]


@pytest.mark.parametrize(("question", "right", "wrong"), GOOD, ids=[f"{i}-{q[:40]}" for i, (q, _, _) in enumerate(GOOD)])
def test_right_and_wrong_answers(question, right, wrong):
    assert analyze(question, right).verdict == "correct"
    if wrong not in right:
        assert analyze(question, wrong).verdict == "incorrect"


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("Rationalize the denominator of 1/sqrt(2).", "1/2 sqrt(2)"),  # half of the root, not 1/(2 sqrt(2))
        ("Rationalize the denominator of 6/sqrt(3).", "6sqrt(3)/3 = 2sqrt(3). So the answer is 2√3."),
        ("Factor x^2 + 5x + 6.", "The factors are (x + 2) and (x + 3)."),
        ("Factor 9 - x^2.", "-(x-3)(x+3)"),
        ("Convert 13 to binary.", "13 = 8 + 4 + 1, so in binary it is 1101."),
        ("Convert 1101 from base 2 to base 10.", "1101 in base 2 is 13 in base 10"),
        ("Convert 255 to hexadecimal.", "ff"),
        ("How many multiples of 6 are there between 1 and 100?", "100/6 = 16.67, so there are 16 multiples."),
        ("If cos(x) = 4/5 and x is in quadrant 4, find tan(x).", "-0.75"),
    ],
)
def test_other_ways_to_write_a_right_answer(question, answer):
    assert analyze(question, answer).verdict == "correct"


@pytest.mark.parametrize(
    "question",
    [
        "Find the sum of all multiples of 7 between 7 and 70.",  # with or without the ends
        "How many integers between 1 and 100 are divisible by 6 or 4?",
        "How many integers from 1 to 100 are not divisible by 6?",
        "How many multiples of 6 between 1 and 100 are perfect squares?",
        "Find the sum of all multiples of 3 less than 100 that are odd.",
        "Find the sum of the first 10 integers.",  # from 0 or from 1
        "Find the sum of the prime numbers between 10 and 50.",
        "Find the 25th term of the sequence 4, 9, 14, ...",  # which kind of sequence
        "Find the 10th term of the arithmetic sequence 1, 2, 4, ...",  # not arithmetic
        "Find the sum of the infinite geometric series 1 + 2 + 4 + ....",
        "Convert 0.5 from base 10 to base 2.",
        "Convert 129 from base 8 to base 10.",  # no digit 9 in base 8
        "Convert 45 inches to feet.",
        "Convert 45 to a percent.",
        "If sin(A) = 5/13, find cos(A).",  # two values
        "If sin(A) = 5/13 with A in the third quadrant, find cos(A).",  # impossible
        "If sin(A) = 5/3 with A in the first quadrant, find cos(A).",
        "If sin(A) = 5/13 with A in the second quadrant, find sin(A/2).",
        "If sin(A) = 5/13 with A in the second quadrant and cos(B) = 3/5, find sin(A + B).",
        "How many 4-letter codes can be made from the letters of BANANA if A comes first?",
        "How many 4-letter codes can be made from the letters of BANANA with repetition allowed?",
        "How many 9-letter codes can be made from the letters of BANANA?",
        "Rationalize the numerator of (sqrt(3) - 1)/2.",
        "Rationalize the denominator of 1/(sqrt(x) + 1).",
    ],
)
def test_conditions_that_are_not_modelled_are_left_to_a_person(question):
    assert parse_problem(question).kind == "unknown"


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("Factor 2x^2 - 6x + 4.", "(2x-2)(x-2)"),  # a common number left inside
        ("Factor x^2 - 5x + 6.", "x(x-5) + 6"),
        ("Convert 13 to binary.", "1101 (check: 8+4+1 = 13)"),  # which number is the answer?
        ("Convert 2026 from base 10 to base 7.", "I cannot do this one."),
    ],
)
def test_debatable_answers_are_not_decided(question, answer):
    assert analyze(question, answer).verdict == "unverified"


def test_a_stated_conclusion_counts_even_if_the_right_number_is_in_the_work():
    a = analyze("Convert 1110001 from base 2 to base 10.", "2^6 + 2^5 + 2^4 + 2^0 = 113. Thus 123.")
    assert a.verdict == "incorrect"


def test_correct_base_steps_are_not_called_arithmetic_errors():
    a = analyze("Convert 45 to binary.", "45 = 32 + 8 + 4 + 1 = 101101\nFinal answer: 101101")
    assert a.verdict == "correct"


@pytest.mark.parametrize(("n", "base", "text"), [(0, 2, "0"), (255, 16, "FF"), (2026, 7, "5623")])
def test_to_base(n, base, text):
    assert to_base(n, base) == text


def test_generated_set_is_deterministic_disjoint_and_solved():
    a, b = generated.generate(seed=5, n_dev=3, n_test=3), generated.generate(seed=5, n_dev=3, n_test=3)
    assert a == b
    assert not {r["question"] for r in a["school_dev"]} & {r["question"] for r in a["school_test"]}
    assert {r["family"] for r in a["school_dev"]} == set(generated.FAMILIES)
    for r in a["school_dev"]:
        verdict = analyze(r["question"], r["model_answer"]).verdict
        assert verdict == "correct" if not r["label_hallucinated"] else verdict in ("incorrect", "flawed_reasoning"), r
