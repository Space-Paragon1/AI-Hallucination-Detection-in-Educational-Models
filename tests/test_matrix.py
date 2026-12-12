"""Matrices: literals, the expression evaluator, question parsing and verification (v1.7.0)."""

from __future__ import annotations

import pytest
import sympy as sp

from backend.app.core.analysis import analyze
from backend.app.core.categories import categorize
from backend.app.symbolic.matrix import (
    MatrixReadError,
    MatrixUndefined,
    evaluate,
    find_literals,
    mask,
    matrix_text,
    parse_matrix_question,
)
from backend.app.symbolic.problem import parse_problem

M = sp.ImmutableMatrix
A = M([[1, 2], [3, 4]])
B = M([[5, 6], [7, 8]])
QAB = "Compute AB, where A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]]."


# ---------------------------------------------------------------------------
# Literals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}",
        r"\begin{bmatrix}1&2\\3&4\end{bmatrix}",
        r"\left(\begin{array}{cc} 1 & 2 \\ 3 & 4 \end{array}\right)",
        "[[1, 2], [3, 4]]",
        "[[1,2],[3,4]]",
        "Matrix([[1, 2], [3, 4]])",
        "[1 2; 3 4]",
        "[1, 2; 3, 4]",
        "A = [1 2]\n    [3 4]",
    ],
)
def test_literal_notations(text):
    lits = find_literals(text)
    assert len(lits) == 1
    assert lits[0].matrix == A


def test_vmatrix_means_determinant():
    lit = find_literals(r"\begin{vmatrix} 1 & 2 \\ 3 & 4 \end{vmatrix}")[0]
    assert lit.det
    assert "det(§0§)" in mask(r"\begin{vmatrix} 1 & 2 \\ 3 & 4 \end{vmatrix}").text


def test_literal_entries_fractions_and_letters():
    lit = find_literals(r"\begin{pmatrix} \frac{1}{2} & x \\ -3 & \sqrt{2} \end{pmatrix}", frozenset({"x"}))[0]
    assert lit.matrix == M([[sp.Rational(1, 2), sp.Symbol("x")], [-3, sp.sqrt(2)]])


@pytest.mark.parametrize("text", ["[1, 3]", "(1, 2)", "[0, 2π)", "[[1, 2], [3]]", "x in [1, 2; 3]"])
def test_not_literals(text):
    assert find_literals(text) == []


def test_mask_keeps_prose():
    m = mask("So AB = [[19, 22], [43, 50]].")
    assert m.text.startswith("So AB = ") and "§0§" in m.text
    assert m.literals[0].matrix == M([[19, 22], [43, 50]])


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

ENV = {"A": A, "B": B, "§0§": M([[1, 0], [0, 2]])}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("AB", A * B),
        ("A*B", A * B),
        ("A B", A * B),
        ("BA", B * A),
        ("2A - B", 2 * A - B),
        ("A + B", A + B),
        ("A^2", A * A),
        ("A^(T)", A.T),
        ("A^T B", A.T * B),
        ("A^(-1)", A.inv()),
        ("A^-1", A.inv()),
        ("(1/(-2)) §0§", M([[sp.Rational(-1, 2), 0], [0, -1]])),
        ("-1/2 §0§", M([[sp.Rational(-1, 2), 0], [0, -1]])),
        ("det(A)", sp.Integer(-2)),
        ("|A|", sp.Integer(-2)),
        ("det A", sp.Integer(-2)),
        ("tr(A)", sp.Integer(5)),
        ("rank(A)", sp.Integer(2)),
        ("adj(A)", A.adjugate()),
        ("A I", A),
        ("A - 3I", A - 3 * sp.eye(2)),
        ("§0§/2", M([[sp.Rational(1, 2), 0], [0, 1]])),
    ],
)
def test_evaluate(text, expected):
    assert evaluate(text, ENV) == expected


def test_evaluate_undefined():
    env = {"A": M([[1, 2, 3], [4, 5, 6]]), "B": B}
    with pytest.raises(MatrixUndefined, match="not defined"):
        evaluate("AB", env)
    with pytest.raises(MatrixUndefined, match="singular"):
        evaluate("A^(-1)", {"A": M([[1, 2], [2, 4]])})
    with pytest.raises(MatrixUndefined):
        evaluate("A + B", env)


@pytest.mark.parametrize("text", ["C", "A +", "A / B", "A^x", "import os", "A.__class__", "2 + A"])
def test_evaluate_rejects(text):
    with pytest.raises((MatrixReadError, MatrixUndefined)):
        evaluate(text, ENV)


def test_matrix_text():
    assert matrix_text(M([[1, sp.Rational(1, 2)], [-3, 4]])) == "[[1, 1/2], [-3, 4]]"


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question, goal, truth",
    [
        (r"Find the determinant of A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}.", "determinant", -2),
        (QAB, "expression", A * B),
        ("If A = [1 2; 3 4] and B = [0 1; 1 0], find 2A - B.", "expression", 2 * A - M([[0, 1], [1, 0]])),
        (r"Find $A^{-1}$ if $A = \begin{bmatrix} 2 & 1 \\ 5 & 3 \end{bmatrix}$.", "inverse", M([[3, -1], [-5, 2]])),
        ("Find the transpose of A = [[1, 2, 3], [4, 5, 6]].", "transpose", M([[1, 4], [2, 5], [3, 6]])),
        ("Find the trace of the matrix [[1, 2], [3, 4]].", "trace", 5),
        ("Find the rank of A = [[1, 2], [2, 4]].", "rank", 1),
        ("Find the eigenvalues of A = [[2, 1], [1, 2]].", "eigenvalues", (1, 3)),
        (r"Evaluate the determinant \begin{vmatrix} 1 & 2 & 3 \\ 0 & 1 & 4 \\ 5 & 6 & 0 \end{vmatrix}.", "determinant", 1),
        ("Find the product of A and B, where A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]].", "expression", A * B),
        ("Multiply [[1, 2], [3, 4]] by [[2], [1]].", "expression", M([[4], [10]])),
        ("Let A = [[1, 2], [3, 4]]. Find det(A).", "determinant", -2),
        ("Find the determinant of A = [[x, 1], [2, x]].", "determinant", sp.Symbol("x") ** 2 - 2),
    ],
)
def test_parse_questions(question, goal, truth):
    p = parse_problem(question)
    assert p.kind == "matrix"
    assert p.goal == goal
    t = p.payload.truth
    assert (tuple(t) == tuple(truth)) if isinstance(truth, tuple) else (t == truth)


def test_undefined_truths():
    t = parse_matrix_question("Find the product AB where A = [[1, 2, 3], [4, 5, 6]] and B = [[1, 2], [3, 4]].")
    assert t.truth is None and "not defined" in t.undefined
    t = parse_matrix_question("Find the inverse of the matrix [[1, 2], [2, 4]], if it exists.")
    assert t.truth is None and "singular" in t.undefined


@pytest.mark.parametrize(
    "question",
    [
        "A matrix A = [[1,2],[3,4]] represents a rotation. Find its determinant.",
        "Find the determinant of the matrix whose rows are the coefficients.",
        "Find all x such that det([[x, 1], [1, x]]) = 0.",
        "Find the eigenvalues of A = [[0, -1], [1, 0]].",  # complex
        "Find the projection matrix onto [[1], [2]].",
    ],
)
def test_out_of_scope_is_unknown(question):
    assert parse_problem(question).kind == "unknown"


def test_non_matrix_questions_untouched():
    assert parse_matrix_question("Solve for x: 2x + 3 = 7") is None
    assert parse_problem("Solve x^2 - 5x + 6 = 0").kind == "equation"
    assert parse_problem("Solve 3x - 2 > 4 and write the answer in interval notation [a, b).").kind != "matrix"


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question, answer",
    [
        (QAB, "Row 1: 1*5 + 2*7 = 19, 1*6 + 2*8 = 22.\nRow 2: 3*5 + 4*7 = 43, 3*6 + 4*8 = 50.\nSo AB = [[19, 22], [43, 50]]."),
        (QAB, r"$$AB = \begin{pmatrix} 19 & 22 \\ 43 & 50 \end{pmatrix}$$"),
        (QAB, "AB =\n[19 22]\n[43 50]"),
        (QAB, r"The answer is $\boxed{\begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}}$."),
        (r"Find the determinant of A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}.", r"$\det(A) = (1)(4) - (2)(3) = -2$"),
        ("Find the inverse of A = [[4, 7], [2, 6]].", "det A = 10, so A^-1 = (1/10)[[6, -7], [-2, 4]] = [[0.6, -0.7], [-0.2, 0.4]]."),
        (r"Find $A^{-1}$ if $A = \begin{bmatrix} 2 & 1 \\ 5 & 3 \end{bmatrix}$.",
         "det(A) = 6 - 5 = 1.\n" r"$$A^{-1} = \begin{bmatrix} 3 & -1 \\ -5 & 2 \end{bmatrix}$$" "\nCheck: A A^{-1} = I."),
        ("Find the product AB where A = [[1, 2, 3], [4, 5, 6]] and B = [[1, 2], [3, 4]].",
         "A is 2x3 and B is 2x2, so AB is not defined."),
        ("Find the inverse of the matrix [[1, 2], [2, 4]], if it exists.", "det = 4 - 4 = 0, so the matrix is singular and has no inverse."),
        ("Find the eigenvalues of A = [[2, 1], [1, 2]].", "det(A - λI) = (2-λ)^2 - 1 = 0, so λ = 1 and λ = 3."),
        ("Find the eigenvalues of A = [[2, 1], [1, 2]].", "The eigenvalues are λ₁ = 3 and λ₂ = 1."),
        ("Find the transpose of A = [[1, 2, 3], [4, 5, 6]].", "A^T = [[1, 4], [2, 5], [3, 6]]"),
        ("Find the trace of the matrix [[1, 2], [3, 4]].", "tr = 1 + 4 = 5"),
        ("Find the rank of A = [[1, 2], [2, 4]].", "Row 2 is twice row 1, so the rank is 1."),
        ("Find A^2 if A = [[1, 1], [0, 1]].", "A^2 = [[1, 1], [0, 1]] [[1, 1], [0, 1]] = [[1, 2], [0, 1]]."),
        ("Find the determinant of A = [[x, 1], [2, x]].", "det A = x*x - 1*2 = x^2 - 2"),
    ],
)
def test_correct_answers(question, answer):
    r = analyze(question, answer)
    assert r.verdict == "correct", [c.message for c in r.checks]


@pytest.mark.parametrize(
    "question, answer, message, category",
    [
        (QAB, "AB = [[5, 12], [21, 32]].", "entry by entry", "matrix_rule"),
        (QAB, "AB = [[23, 34], [31, 46]].", "not commutative", "matrix_rule"),
        (QAB, "AB = [[19, 22], [43, 51]].", "Row 2, column 2 should be 50, not 51", "wrong_answer"),
        (r"Find the determinant of A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}.", "det(A) = 1*4 + 2*3 = 10", "ad − bc", "matrix_rule"),
        (r"Find the determinant of A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}.", "det(A) = 2*3 - 1*4 = 2", "wrong order", "matrix_rule"),
        ("Find the inverse of A = [[4, 7], [2, 6]].", "A^-1 = [[6, -7], [-2, 4]].", "adjugate", "matrix_rule"),
        ("Find the inverse of A = [[4, 7], [2, 6]].", "A^-1 = (1/10)[[6, 7], [2, 4]]", "not negated", "matrix_rule"),
        ("Find the inverse of A = [[4, 7], [2, 6]].", "A^-1 = (1/10)[[4, -7], [-2, 6]]", "not swapped", "matrix_rule"),
        ("Find the product AB where A = [[1, 2, 3], [4, 5, 6]] and B = [[1, 2], [3, 4]].", "AB = [[7, 10], [19, 28]]",
         "not defined", "matrix_rule"),
        ("Find the inverse of the matrix [[1, 2], [2, 4]], if it exists.", "The inverse is [[4, -2], [-2, 1]].",
         "no inverse", "matrix_rule"),
        (QAB, "The product is not defined.", "The value exists", "wrong_answer"),
        ("Find the eigenvalues of A = [[2, 1], [1, 2]].", "The eigenvalues are 2 and 2.", "triangular", "matrix_rule"),
        ("Find the eigenvalues of A = [[2, 1], [1, 2]].", "The eigenvalues are 1 and 4.", "misses 3", "missing_solution"),
        ("Find the transpose of A = [[1, 2], [3, 4]].", "A^T = [[1, 2], [3, 4]]", "unchanged", "matrix_rule"),
        ("Find the transpose of A = [[1, 2, 3], [4, 5, 6]].", "A^T = [[1, 2], [3, 4], [5, 6]]", "Row 1, column 2", "wrong_answer"),
        ("Find the trace of the matrix [[1, 2], [3, 4]].", "The trace is 1 + 2 + 3 + 4 = 10.", "diagonal entries only", "matrix_rule"),
        (r"Evaluate the determinant \begin{vmatrix} 1 & 2 & 3 \\ 0 & 1 & 4 \\ 5 & 6 & 0 \end{vmatrix}.",
         "= 1(0 - 24) + 2(0 - 20) + 3(0 - 5) = -79", "alternate", "matrix_rule"),
    ],
)
def test_wrong_answers(question, answer, message, category):
    r = analyze(question, answer)
    assert r.verdict == "incorrect", [c.message for c in r.checks]
    assert any(message in c.message for c in r.checks), [c.message for c in r.checks]
    assert category in categorize(r.checks)


def test_wrong_step_right_answer_is_flawed():
    r = analyze(QAB, "AB = [[19, 22], [43, 51]], so after fixing the last entry AB = [[19, 22], [43, 50]].")
    assert r.verdict == "flawed_reasoning"
    failed = [s.index for s in r.steps if s.status == "fail"]
    assert failed == [0]


def test_step_index_aligns_with_latex_lines():
    answer = "First multiply.\n" r"$$AB = \begin{pmatrix} 19 & 22 \\ 43 & 51 \end{pmatrix}$$" "\nThat is the product AB = [[19, 22], [43, 50]]."
    r = analyze(QAB, answer)
    fails = [s for s in r.steps if s.status == "fail"]
    assert fails and "AB" in fails[0].text


def test_no_final_claim_is_unverified():
    r = analyze(QAB, "Multiply each row of A by each column of B.")
    assert r.verdict == "unverified"


def test_check_lines_are_not_the_answer():
    r = analyze("Find the inverse of A = [[2, 1], [5, 3]].", "A^-1 = [[3, -1], [-5, 2]]. Check: A A^-1 = [[1, 0], [0, 1]].")
    assert r.verdict == "correct"
    assert r.claimed == "[[3, -1], [-5, 2]]"


def test_matrix_answers_in_api(client):
    r = client.post("/v1/score", json={"question": QAB, "model_answer": "AB = [[5, 12], [21, 32]]."})
    body = r.json()
    assert body["verdict"] == "incorrect"
    assert body["correction"] == "[[19, 22], [43, 50]]"
    assert body["categories"] == ["matrix_rule"]
