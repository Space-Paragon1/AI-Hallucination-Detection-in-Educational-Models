"""Teacher dashboard (v1.6): mistake categories and the class report."""

from __future__ import annotations

import pytest

from backend.app.core.categories import CATEGORIES, categorize, categorize_check, topic

# --- Categories ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, status, message, code",
    [
        ("final_answer", "fail", "The answer gives the wrong side of the boundary: the solution is t ≥ 9, but the answer claims t ≤ 9.", "sign_reversal"),
        ("step", "fail", "Invalid step: x <= -2 means x ≤ -2 ... The inequality sign must be reversed when multiplying or dividing by a negative number.",
         "sign_reversal"),
        ("final_answer", "fail", "The endpoint x = 3 is not part of the solution (strict inequality): the solution is 3 < x ≤ 5.", "endpoint"),
        ("final_answer", "fail", "Incomplete: the equation also has the solution x = 3 (full solution: x = 2 or x = 3).", "missing_solution"),
        ("final_answer", "fail", "The general solution is x = 2π/3 + 2kπ or x = 4π/3 + 2kπ; the answer's 2π/3 + 2kπ misses x = 4π/3.", "missing_solution"),
        ("final_answer", "fail", "Incomplete: the answer lists particular solutions, but the general solution is x = π/4 + kπ.", "missing_solution"),
        ("step", "fail", "Solutions were lost after x - 9 = 0 or x - 7 = 0: expected x = 9 or x = 7, got x = 9.", "missing_solution"),
        ("final_answer", "fail", "x = 660° solves the equation but lies outside 0° ≤ x < 360°. The solutions there are x = 120°.", "extra_solution"),
        ("final_answer", "fail", "The answer gives the angles in degrees (90, 270) for an equation in radians: the solutions are x = π/2.", "units"),
        ("step", "fail", "Invalid antiderivative: differentiating -36x^3 does not give back -9x^4.", "calculus_rule"),
        ("step", "fail", "Invalid rewrite: d/dx[x^(4) e^(x)] is not equal to 4x^(3) e^(x).", "calculus_rule"),
        ("constant", "warn", "The constant of integration (+ C) is missing.", "missing_constant"),
        ("arithmetic", "fail", "Arithmetic error: 4(40) - 13 = 147, not 157.", "arithmetic"),
        ("step", "fail", "Invalid step: 9t = 63 does not imply t = 54 (solution changes from t = 7 to t = 54).", "invalid_step"),
        ("final_answer", "fail", "The derivative is 2x sin(x) + x^2 cos(x), but the answer claims 2x cos(x).", "wrong_answer"),
        ("final_answer", "fail", "The remainder when 3^113 is divided by 13 is 9, but the answer claims 3.", "wrong_answer"),
    ],
)
def test_categorize_check(name, status, message, code):
    assert code in CATEGORIES
    assert categorize_check(name, status, message) == code


@pytest.mark.parametrize(
    "name, status, message",
    [
        ("final_answer", "pass", "Verified: x = 4."),
        ("final_answer", "inconclusive", "Could not read the final answer."),
        ("step", "warn", "(x - 2)^2 = 9 has more solutions than x - 2 = 3; extra solutions must be checked."),
        ("hedging", "warn", "The answer hedges."),
    ],
)
def test_nothing_wrong_has_no_category(name, status, message):
    assert categorize_check(name, status, message) is None


def test_categorize_keeps_check_order_and_dedupes():
    checks = [
        {"name": "arithmetic", "status": "fail", "message": "Arithmetic error: 2 + 2 = 4, not 5."},
        {"name": "final_answer", "status": "fail", "message": "The value should be 4, but the answer claims 5."},
        {"name": "arithmetic", "status": "fail", "message": "Arithmetic error: 3 + 3 = 6, not 7."},
    ]
    assert categorize(checks) == ["arithmetic", "wrong_answer"]


def test_topics():
    assert topic("trig") == "Trigonometric equations"
    assert topic("definite_integral") == topic("integral") == "Integrals"
    assert topic("something_new") == topic("unknown") == "Other (not verified)"


# --- API -------------------------------------------------------------------------------------------

ITEMS = [
    {"id": "1", "student": "Ana", "group": "Week 1", "question": "Solve 2x + 3 = 11.", "model_answer": "2x = 8, so x = 4."},
    {"id": "2", "student": "Ana", "group": "Week 1", "question": "Solve -3x + 4 >= 10.", "model_answer": "-3x >= 6, so x >= -2."},
    {"id": "3", "student": "Ben", "group": "Week 2", "question": "Solve x^2 - 5x + 6 = 0.", "model_answer": "(x - 2)(x - 3) = 0, so x = 2."},
    {"id": "4", "student": "Ben", "group": "Week 2", "question": "Solve x^2 - 5x + 6 = 0.", "model_answer": "(x - 2)(x - 3) = 0, so x = 3."},
    {"id": "5", "student": "Cy", "group": "Week 2", "question": "A train travels 180 miles at 60 mph. How long does it take?",
     "model_answer": "It takes 3 hours."},
    {"id": "6", "question": "Solve 2x + 3 = 11.", "model_answer": "2x = 8, so x = 5."},
]


def test_score_response_has_categories(client):
    body = client.post("/v1/score", json={"question": "Solve -3x + 4 >= 10.", "model_answer": "-3x >= 6, so x >= -2."}).json()
    assert body["categories"] == ["sign_reversal"]
    assert client.post("/v1/score", json={"question": "Solve 2x + 3 = 11.", "model_answer": "x = 4"}).json()["categories"] == []


def test_class_report(client):
    r = client.post("/v1/report", json={"items": ITEMS})
    assert r.status_code == 200
    rep = r.json()
    o = rep["overview"]
    assert (o["n"], o["n_questions"], o["verified_correct"], o["errors_found"], o["unverified"]) == (6, 4, 1, 4, 1)
    assert o["blocked"] + o["sent_to_review"] + o["allowed"] == 6

    topics = {t["topic"]: t for t in rep["topics"]}
    assert topics["Equations"]["n"] == 4 and topics["Equations"]["errors_found"] == 3
    assert topics["Equations"]["error_rate"] == 0.75
    assert topics["Other (not verified)"]["error_rate"] is None
    assert rep["topics"][-1]["topic"] == "Other (not verified)"

    cats = {c["code"]: c for c in rep["categories"]}
    assert cats["sign_reversal"]["count"] == 1 and cats["sign_reversal"]["topics"] == {"Inequalities": 1}
    assert cats["missing_solution"]["examples"][0]["student"] == "Ben"
    assert abs(sum(c["share_of_errors"] for c in rep["categories"]) - 1) < 1e-3
    assert rep["categories"][0]["count"] >= rep["categories"][-1]["count"]

    students = [s["name"] for s in rep["students"]]
    assert students[0] == "Ben" and "Cy" in students and len(students) == 3  # item 6 has no student
    assert [g["name"] for g in rep["groups"]] == ["Week 2", "Week 1"]
    assert [q["id"] for q in rep["review_queue"]] == ["5"]
    assert [x["id"] for x in rep["results"]] == [i["id"] for i in ITEMS]


def test_report_limits(client):
    assert client.post("/v1/report", json={"items": []}).status_code == 422
    assert client.post("/v1/report", json={"items": [{**ITEMS[0], "student": "s" * 101}]}).status_code == 422
    assert client.post("/v1/report", json={"items": [{**ITEMS[0], "question": "q" * 2001}]}).status_code == 413
    meta = client.get("/v1/meta").json()
    assert meta["limits"]["max_report_items"] == 500
    assert meta["categories"]["endpoint"]["label"] == "Wrong endpoint"


def test_report_limit_is_configurable(client, monkeypatch):
    from backend.app.core.config import get_settings

    monkeypatch.setenv("HG_MAX_REPORT_ITEMS", "2")
    get_settings.cache_clear()
    assert client.post("/v1/report", json={"items": ITEMS[:3]}).status_code == 413
