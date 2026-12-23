"""Plain "log": base 10 in school, base e in calculus. An error is reported only if it is one in both readings."""

from __future__ import annotations

import pytest

from backend.app.core.analysis import analyze
from backend.app.core.streaming import analyze_partial
from backend.app.symbolic.logs import has_plain_log, readings


@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ("log(100)", True), ("\\log x", True), ("log 100", True), ("2 log(x + 1)", True), ("log(1,000)", True), ("log2x", True),
        ("log_2(8)", False), ("\\log_{10} 5", False), ("log₂(8)", False), ("log2(8)", False), ("log3 81", False),
        ("log(8, 2)", False), ("the logarithm of 8", False), ("he logs in", False), ("ln(5)", False),
    ],
)
def test_plain_log_is_recognised(text, plain):
    assert has_plain_log(text) is plain


def test_the_question_can_say_which_log_it_means():
    assert set(readings("Evaluate log(100).", "2")) == {"natural", "common"}
    assert set(readings("Here log denotes the natural logarithm. Evaluate log(100).", "2")) == {"natural"}
    assert set(readings("Evaluate the common logarithm log(100).", "2")) == {"common"}
    assert readings("Evaluate ln(100).", "2") == {}


@pytest.mark.parametrize(
    ("question", "answer", "verdict"),
    [
        ("Evaluate log(100).", "log(100) = 2\nFinal answer: 2", "correct"),
        ("Evaluate $\\log 1000$.", "3", "correct"),
        ("Evaluate log(1000) + log(10).", "log(1000) = 3 and log(10) = 1\n3 + 1 = 4\nFinal answer: 4", "correct"),
        ("Evaluate log(100).", "Final answer: 3", "incorrect"),
        ("Evaluate log(100).", "Final answer: 4.605", "unverified"),  # right only as ln
        ("Solve log(x) = 2.", "x = 10^2 = 100\nFinal answer: x = 100", "correct"),
        ("Solve log(x) = 2.", "Final answer: x = 20", "incorrect"),
        ("Solve log(x) = 2.", "Final answer: x = e^2", "unverified"),
        ("Solve log(x) + log(x - 3) = 1.", "x(x - 3) = 10\nx = 5\nFinal answer: x = 5", "correct"),
        ("Solve log(x) + log(x - 3) = 1.", "x(x - 3) = 10\nFinal answer: x = 5 or x = -2", "incorrect"),
        ("Solve 10^x = 5.", "Final answer: x = log(5)", "correct"),
        ("Solve 10^x = 5.", "x = ln(5)/ln(10) = log(5)\nFinal answer: x = log(5)", "correct"),
        ("Solve 10^x = 5.", "Final answer: x = ln(5)", "incorrect"),
        ("Solve e^x = 5.", "Final answer: x = log(5)", "correct"),
        ("Solve 2^x = 5.", "Final answer: x = log(5)/log(2)", "correct"),
        ("Find the derivative of log(x).", "Final answer: 1/x", "correct"),
        ("Find the derivative of log(x).", "Final answer: 1/(x ln(10))", "correct"),
        ("Find the derivative of log(x).", "Final answer: x", "incorrect"),
        ("Find the integral of 1/x.", "Final answer: log|x| + C", "correct"),
        ("Evaluate log_2(8).", "Final answer: 3", "correct"),
    ],
)
def test_verdicts(question, answer, verdict):
    assert analyze(question, answer).verdict == verdict


def test_messages_show_log_as_written():
    a = analyze("Solve 10^x = 5.", "Final answer: x = log(7)")
    text = " ".join([a.problem_summary, a.correction or "", a.claimed or "", *(c.message for c in a.checks), *(s.text for s in a.steps)])
    assert a.verdict == "incorrect" and "lg" not in text and "log(5)" in text


def test_natural_only_answer_names_both_readings():
    a = analyze("Evaluate log(100).", "Final answer: 4.605")
    final = next(c for c in a.checks if c.name == "final_answer")
    assert "natural logarithm" in final.message and a.correction == "2"
    assert a.features["final_pass"] == 0.0 and a.features["final_inconclusive"] == 1.0


def test_streaming_alerts_only_when_both_readings_fail():
    assert not analyze_partial("Evaluate log(100) + 1.", "log(100) = 2\nlog(100) + 1 = 3\n").alerts
    assert not analyze_partial("Evaluate log(100) + 1.", "log(100) = 4.60517\nso we add one\n").alerts
    bad = analyze_partial("Evaluate log(100) + 1.", "log(100) = 7\nlog(100) + 1 = 8\n")
    assert bad.alerts and "lg" not in bad.alerts[0].message + bad.alerts[0].text
