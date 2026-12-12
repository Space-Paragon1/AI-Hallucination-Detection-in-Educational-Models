"""Verify matrix answers: the final matrix or number, and every matrix relation in the work.

The final claim is the boxed expression, or else the value after the last ``=`` (or "is") of the last
step that states one, skipping check lines ("Check: A A^-1 = I"). An answer may also say that the value
does not exist ("AB is not defined", "A is singular, so it has no inverse").

When a claimed matrix or number is wrong, the feedback names the entries that differ and, when the
claim matches a known misconception exactly, the misconception: multiplying entry by entry, multiplying
in the wrong order, ``ad + bc`` for a 2×2 determinant, cofactor signs not alternated, an adjugate not
divided by the determinant, the diagonal entries given as eigenvalues of a non-triangular matrix.

Steps: every relation whose sides involve a matrix (``AB = [...]``, ``det(A) = 1·4 - 2·3``,
``A^-1 = 1/(-2) [...]``) must hold. Purely numeric relations are left to the arithmetic check.
"""

from __future__ import annotations

import itertools
import re

import sympy as sp

from backend.app.symbolic.equivalence import pretty, values_match
from backend.app.symbolic.extract import split_steps
from backend.app.symbolic.matrix import (
    MatrixReadError,
    MatrixTask,
    MatrixUndefined,
    evaluate,
    is_matrix,
    mask,
    size_text,
    value_text,
)
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.problem import Problem
from backend.app.verifiers.base import FAIL, INCONCLUSIVE, PASS, Check
from backend.app.verifiers.final_answer import FinalResult
from backend.app.verifiers.steps import StepReport, verify_arithmetic

_CHECK = re.compile(r"^\W*(?:check(?:ing)?|verif(?:y|ication|ying)|let'?s\s+(?:check|verify)|to\s+(?:check|verify)|as\s+a\s+check)\b", re.I)
_UNDEFINED = re.compile(
    r"\bnot\s+(?:be\s+)?defined\b|\bundefined\b|\bdoes\s*n[o']t\s+exist|\bcannot\s+be\s+(?:multiplied|computed|found|added|inverted|"
    r"calculated)|\bcan'?t\s+be\s+(?:multiplied|computed|found|added|inverted|calculated)|(?<!\bnot\s)\b(?:non-?)invertible\b|"
    r"\bnot\s+invertible\b|\bno\s+inverse\b|(?<!not\s)\b(?:is|matrix\s+is)\s+singular\b|\bnot\s+possible\b|\bimpossible\b",
    re.I,
)
_RELATION = re.compile(r"(?<![<>!=])=(?!=)")
_EIGEN_CLAIM = re.compile(r"eigen|(?:λ|lambda)\s*_?\s*\(?\d?\)?\s*=", re.I)
_EIGEN_LABEL = re.compile(r"(?:λ|lambda)\s*_?\s*\(?\d?\)?", re.I)
_MATRIX_GOALS = ("inverse", "transpose", "expression")


def _env(task: MatrixTask, masked) -> dict:
    env = dict(task.names)
    if not task.names and len(task.literals) == 1:
        env["A"] = task.literals[0]  # "Find the determinant of the matrix [...]": the answer calls it A
    env.update(masked.env)
    return env


_PROSE_TOKEN = re.compile(r"^(?:[A-Za-z']{2,}|I'\w*)[.,!?]?$")
_MATH_NAMES = {"det", "tr", "trace", "rank", "adj", "sqrt"}


def _lead_math(seg: str) -> str:
    """The math at the start of a segment, before trailing prose ("-18 I'm not sure")."""
    out = []
    for token in seg.split():
        bare = re.sub(r"\(.*$", "", token).lower()
        if _PROSE_TOKEN.match(token) and bare not in _MATH_NAMES:
            break
        out.append(token)
    return " ".join(out)


def _scalars(task: MatrixTask) -> frozenset[str]:
    out: set[str] = set()
    for m in task.literals:
        out |= {s.name for s in m.free_symbols}
    return frozenset(out)


def _try(text: str, env: dict, scalars: frozenset[str]):
    try:
        return evaluate(text, env, scalars)
    except MatrixUndefined:
        return None
    except (MatrixReadError, TypeError, ValueError, AttributeError, ZeroDivisionError, NotImplementedError,
            sp.ShapeError, sp.NonSquareMatrixError, RecursionError):
        return None


def _boxed(raw: str) -> str | None:
    starts = [m.end() for m in re.finditer(r"\\boxed\s*\{", raw)]
    if not starts:
        return None
    start, depth = starts[-1], 1
    for i in range(start, len(raw)):
        if raw[i] == "{":
            depth += 1
        elif raw[i] == "}":
            depth -= 1
            if depth == 0:
                return normalize_text(raw[start:i])
    return None


def _segments(step: str) -> list[str]:
    """Candidate claims in a step: after the last '=', after the last 'is/are/:', the whole step."""
    out = []
    parts = _RELATION.split(step)
    if len(parts) > 1:
        out.append(parts[-1])
    m = list(re.finditer(r"\b(?:is|are|equals|gives|get)\b|:", step, re.I))
    if m:
        out.append(step[m[-1].end():])
    out.append(step)
    cleaned = []
    for seg in out:
        seg = re.sub(r"^\s*(?:the\s+)?(?:matrix|result|answer)\s*", "", seg.strip(), flags=re.I)
        seg = seg.strip().rstrip(".!").strip()
        cleaned.append(seg)
        lead = _lead_math(seg).rstrip(".!,").strip()
        if lead and lead != seg:
            cleaned.append(lead)
    return cleaned


def _wants_matrix(task: MatrixTask) -> bool:
    if task.goal in ("inverse", "transpose"):
        return True
    if task.goal == "expression":
        return task.truth is None or is_matrix(task.truth)
    return False


def _read_claim(task: MatrixTask, answer: str):
    """(kind, value, text): kind is 'value', 'undefined' or None."""
    masked = mask(answer, _scalars(task))
    env, scalars = _env(task, masked), _scalars(task)
    boxed = _boxed(masked.raw)
    if boxed:
        v = _try(boxed.strip().rstrip("."), env, scalars)
        if v is not None:
            return "value", v, boxed
        if task.goal == "eigenvalues" and (vals := _eigen_list(boxed)):
            return "value", vals, boxed
        if _UNDEFINED.search(boxed):
            return "undefined", None, boxed
    steps = [s for s in split_steps(masked.text) if not _CHECK.search(s)]
    want_matrix = _wants_matrix(task)
    for step in reversed(steps):
        if task.goal == "eigenvalues":
            # A claim names the eigenvalues or sets λ equal to values; "(λ + 3)(λ - 2) = 0" is the equation.
            if _EIGEN_CLAIM.search(step) and (vals := _eigen_list(step)):
                return "value", vals, step
            continue
        has_ph = "§" in step
        for seg in _segments(step):
            if not seg:
                continue
            v = _try(seg, env, scalars)
            if v is None:
                continue
            if want_matrix and is_matrix(v) and "§" in seg:
                return "value", v, seg
            if not want_matrix and not is_matrix(v) and re.search(r"\d|[a-z]", seg):
                if task.goal in ("determinant", "trace", "rank") and not re.search(r"\d", seg) and not v.free_symbols:
                    continue
                return "value", v, seg
        if _UNDEFINED.search(step):
            return "undefined", None, step
        if want_matrix and has_ph:
            # A matrix with an unreadable label: take the last literal of the step.
            last = re.findall(r"§\d+§", step)[-1]
            return "value", env[last], last
    return None, None, ""


_LAMBDA_VALUE = re.compile(r"(?:λ|lambda)\s*_?\s*\(?\d?\)?\s*=\s*([^,;=]+?)(?=\s*(?:,|;|\band\b|\bor\b|\.\s|\.?$))", re.I)


def _eigen_list(text: str) -> tuple | None:
    labelled = _LAMBDA_VALUE.findall(text)
    if len(labelled) >= 2:  # "λ₁ = 1, λ₂ = 3"; a single label may head a list ("λ = 1, 3")
        text = "are " + ", ".join(labelled)
    else:
        text = re.split(r"\b(?:so|thus|therefore|hence)\b", text, flags=re.I)[-1]
    text = _EIGEN_LABEL.sub(" ", re.sub(r"(?i)\bwith\s+(?:algebraic\s+)?multiplicity\s+\d+", " ", text))
    head = re.search(r"(?i)\beigenvalues?\s+(?:of\s+\S+\s+)?(?:are|is)\b\s*:?", text)
    if head:
        body = text[head.end():]  # what follows "the eigenvalues are"; later prose is cut per value
    else:
        m = re.search(r"(?:\b(?:are|is)\b|=|:)\s*(.*)$", text)
        body = m.group(1) if m else text
    values = []
    for piece in re.split(r",|\band\b|\bor\b|=", body):
        piece = _lead_math(re.sub(r"^(?:[A-Za-z']+\s+)+", "", piece.strip())).rstrip(".").strip()
        if not piece:
            continue
        v = _try(piece, {}, frozenset())
        if v is None or is_matrix(v) or v.free_symbols:
            continue
        values.append(sp.nsimplify(v))
    return tuple(values) if values else None


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------


def _same(a, b) -> bool | None:
    if is_matrix(a) != is_matrix(b):
        return False
    if is_matrix(a):
        if a.shape != b.shape:
            return False
        results = [_same(x, y) for x, y in zip(a, b, strict=True)]
        if any(r is False for r in results):
            return False
        return None if any(r is None for r in results) else True
    if a.free_symbols or b.free_symbols:
        return sp.simplify(sp.expand(a - b)) == 0
    return values_match(b, a)


def _entry_differences(claim, truth, limit: int = 2) -> str:
    diffs = []
    for i in range(truth.rows):
        for j in range(truth.cols):
            if _same(claim[i, j], truth[i, j]) is False:
                diffs.append(f"row {i + 1}, column {j + 1} should be {pretty(truth[i, j])}, not {pretty(claim[i, j])}")
    if not diffs:
        return ""
    more = f" ({len(diffs)} entries differ)" if len(diffs) > limit else ""
    text = "; ".join(diffs[:limit])
    return text[0].upper() + text[1:] + more + "."


def _product_operands(task: MatrixTask) -> tuple | None:
    m = re.fullmatch(r"\s*([A-Z]|§\d+§)\s*\*?\s*([A-Z]|§\d+§)\s*", task.expr)
    if not m:
        return None
    env = task.env
    a, b = env.get(m.group(1)), env.get(m.group(2))
    if a is None or b is None:
        return None
    return a, b, m.group(1), m.group(2)


def _label(name: str) -> str:
    return "the first matrix" if name.startswith("§0") else ("the second matrix" if name.startswith("§") else name)


def diagnose(task: MatrixTask, claim) -> str:
    """The misconception a wrong claim matches exactly, or ''."""
    env = task.env
    operand = env.get(task.operands[0]) if task.operands else None
    if task.goal == "expression" and (ops := _product_operands(task)) and is_matrix(claim):
        a, b, na, nb = ops
        if a.shape == b.shape and claim.shape == a.shape and _same(claim, sp.ImmutableMatrix(a.multiply_elementwise(b))):
            return ("This multiplies entry by entry. In a matrix product, each entry is a row of the first matrix "
                    "times a column of the second, summed.")
        if b.cols == a.rows and _same(claim, sp.ImmutableMatrix(b * a)) and not _same(claim, task.truth):
            return (f"This is {_label(nb)}{_label(na)}, not {_label(na)}{_label(nb)}: matrix "
                    "multiplication is not commutative.")
    if operand is None or not is_matrix(operand) or not operand.is_square:
        return ""
    n = operand.rows
    if task.goal == "determinant" and not is_matrix(claim):
        if n == 2:
            a, b, c, d = operand
            if _same(claim, a * d + b * c) and b * c != 0:
                return "The determinant of a 2×2 matrix [[a, b], [c, d]] is ad − bc, not ad + bc."
            if _same(claim, b * c - a * d):
                return "The products are subtracted in the wrong order: the determinant is ad − bc, not bc − ad."
        if n == 3:
            no_signs = sum(operand[0, j] * operand.minor_submatrix(0, j).det() for j in range(3))
            if _same(claim, no_signs) and not _same(claim, task.truth):
                return "The cofactor signs must alternate (+, −, +) along the row: the middle term is subtracted."
    if task.goal == "inverse" and is_matrix(claim) and claim.shape == operand.shape:
        det = operand.det()
        adj = operand.adjugate()
        if det not in (0, 1) and _same(claim, sp.ImmutableMatrix(adj)):
            return f"This is the adjugate; the inverse divides it by the determinant, {pretty(det)}."
        if det not in (0, 1, -1) and _same(claim, sp.ImmutableMatrix(adj * det)):
            return f"The adjugate is multiplied by the determinant, {pretty(det)}; the inverse divides by it."
        if det != 0 and _same(claim, sp.ImmutableMatrix(-adj / det)) :
            return "The sign is wrong: the inverse is the adjugate divided by the determinant, not by its negative."
        if n == 2 and det != 0:
            a, b, c, d = operand
            if _same(claim, sp.ImmutableMatrix([[d, b], [c, a]]) / det):
                return "The diagonal entries are swapped but the off-diagonal entries are not negated."
            if _same(claim, sp.ImmutableMatrix([[a, -b], [-c, d]]) / det):
                return "The off-diagonal entries are negated but the diagonal entries are not swapped."
        if all(e != 0 for e in operand) and _same(claim, operand.applyfunc(lambda e: 1 / e)):
            return "The inverse of a matrix is not the matrix of reciprocals of its entries."
    if task.goal == "transpose" and is_matrix(claim) and _same(claim, operand) and not operand.is_symmetric():
        return "The matrix is unchanged; the transpose turns rows into columns."
    if task.goal == "eigenvalues" and isinstance(claim, tuple):
        diag = tuple(sorted({sp.nsimplify(operand[i, i]) for i in range(n)}, key=float))
        triangular = operand.is_upper or operand.is_lower
        if not triangular and set(claim) == set(diag):
            return "The diagonal entries are the eigenvalues only of a triangular matrix; solve det(A − λI) = 0."
    if task.goal == "trace" and not is_matrix(claim) and _same(claim, sum(operand)) and not _same(claim, task.truth):
        return "The trace is the sum of the diagonal entries only."
    return ""


def verify_matrix_final(problem: Problem, answer: str) -> FinalResult:
    task: MatrixTask = problem.payload
    kind, claim, _ = _read_claim(task, answer)
    correction = "not defined" if task.truth is None else _truth_text(task)
    if kind is None:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "The answer does not state a final matrix or value."),
                           correction=None)
    if task.truth is None:
        reason = task.undefined[0].upper() + task.undefined[1:] if task.undefined else "The value does not exist"
        if kind == "undefined":
            return FinalResult(Check("final_answer", PASS, f"Correct: the value does not exist ({task.undefined})."),
                               claimed="not defined")
        return FinalResult(
            Check("final_answer", FAIL, f"{reason}, but the answer gives {value_text(claim)}.", expected="not defined",
                  observed=value_text(claim)),
            correction="not defined", claimed=value_text(claim))
    if kind == "undefined":
        return FinalResult(
            Check("final_answer", FAIL, f"The value exists: it is {correction}, but the answer says it does not.",
                  expected=correction, observed="not defined"),
            correction=correction, claimed="not defined")
    claimed = _claim_text(claim)
    if task.goal == "eigenvalues":
        if not isinstance(claim, tuple):
            return FinalResult(Check("final_answer", INCONCLUSIVE, "The eigenvalues could not be read."))
        truth = set(task.truth)
        got = set(claim)
        if got == truth:
            return FinalResult(Check("final_answer", PASS, f"Correct: the eigenvalues are {correction}."),
                               claimed=claimed)
        missing = sorted(truth - got, key=float)
        extra = sorted(got - truth, key=float)
        why = diagnose(task, claim)
        parts = []
        if extra:
            parts.append(f"{', '.join(pretty(v) for v in extra)} {'is' if len(extra) == 1 else 'are'} not an eigenvalue")
        if missing:
            parts.append(f"the answer misses {', '.join(pretty(v) for v in missing)}")
        msg = f"Wrong eigenvalues: {'; '.join(parts)}. The eigenvalues are {correction}." + (f" {why}" if why else "")
        return FinalResult(Check("final_answer", FAIL, msg, expected=correction, observed=claimed), correction=correction,
                           claimed=claimed)
    same = _same(claim, task.truth)
    if same is None:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "The claimed value could not be compared."), claimed=claimed)
    if same:
        return FinalResult(Check("final_answer", PASS, f"Correct: {correction}."), claimed=claimed)
    why = diagnose(task, claim)
    if why:
        noun = "matrix" if is_matrix(claim) else (task.goal if task.goal != "expression" else "value")
        msg = f"Wrong {noun}: {why[0].lower() + why[1:]} The correct result is {correction}."
    elif is_matrix(task.truth) and is_matrix(claim):
        if claim.shape != task.truth.shape:
            detail = f"The answer is a {size_text(claim)} matrix, but the result is {size_text(task.truth)}."
        else:
            detail = _entry_differences(claim, task.truth)
        msg = f"Wrong matrix: {detail} The correct result is {correction}."
    elif is_matrix(task.truth) != is_matrix(claim):
        msg = f"The result should be {'a matrix' if is_matrix(task.truth) else 'a number'}: {correction}."
    else:
        msg = f"Wrong {task.goal if task.goal != 'expression' else 'value'}: {claimed}; it is {correction}."
    return FinalResult(Check("final_answer", FAIL, msg, expected=correction, observed=claimed), correction=correction,
                       claimed=claimed)


def _truth_text(task: MatrixTask) -> str:
    if task.goal == "eigenvalues":
        return ", ".join(pretty(v) for v in sorted(set(task.truth), key=float))
    return value_text(task.truth)


def _claim_text(claim) -> str:
    if isinstance(claim, tuple):
        return ", ".join(pretty(v) for v in claim)
    return value_text(claim)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

_INVOLVES_MATRIX = re.compile(r"§\d+§|\b(?:det|tr|trace|rank|adj)\b|(?<![A-Za-z])[A-Z](?![A-Za-z])|\|")


def _align(masked_steps: list[str], original_steps: list[str]) -> list[int]:
    """Index in ``original_steps`` of each masked step (matrix literals change how text splits)."""
    out, j = [], 0
    for step in masked_steps:
        key = re.sub(r"§\d+§|det\(|\s+", " ", step).strip()[:20].strip()
        found = None
        if key:
            for k in range(j, len(original_steps)):
                if key in re.sub(r"\s+", " ", original_steps[k]):
                    found = k
                    break
        if found is None:
            found = min(j, max(len(original_steps) - 1, 0))
        out.append(found)
        j = found
    return out


_CLAUSE = re.compile(r"[;,]\s+|\s(?:so|then|thus|therefore|hence|and|which|since|because)\s", re.I)
_LEAD = re.compile(r"^.*?(?:[:]|\b(?:we\s+get|gives|is|are|equals)\b)\s*", re.I)


def _relations(step: str) -> list[list[str]]:
    """The relation chains of a step: clauses split at commas and connectives, prose trimmed from the
    first side ("So AB = ...")."""
    out = []
    for clause in _CLAUSE.split(step):
        if not _RELATION.search(clause):
            continue
        sides = [s.strip().rstrip(".,") for s in _RELATION.split(clause)]
        first = sides[0]
        # Keep the trailing math of the first side: "the product AB" -> "AB".
        m = re.search(r"(?:\b(?:det|tr|trace|rank|adj)\b|[A-Z§|(\d-])[^a-z]*$|\b(?:det|tr|trace|rank|adj)\b.*$", first)
        sides[0] = m.group(0).strip() if m else _LEAD.sub("", first).strip()
        if all(sides) and len(sides) >= 2:
            out.append(sides)
    return out


def verify_matrix_steps(problem: Problem, answer: str) -> StepReport:
    task: MatrixTask = problem.payload
    masked = mask(answer, _scalars(task))
    env, scalars = _env(task, masked), _scalars(task)
    masked_steps = split_steps(masked.text)
    index = _align(masked_steps, split_steps(normalize_text(answer)))
    checks: list[Check] = []
    verified: set[int] = set()
    failed: set[int] = set()
    n_relations = n_checked = 0
    for k, step in enumerate(masked_steps):
        if _CHECK.search(step) or "=" not in step:
            continue
        idx = index[k]
        for sides in _relations(step):
            n_relations += 1
            for a_text, b_text in itertools.pairwise(sides):
                if not (_INVOLVES_MATRIX.search(a_text) or _INVOLVES_MATRIX.search(b_text)):
                    continue
                a, b = _try(a_text, env, scalars), _try(b_text, env, scalars)
                if a is None or b is None or is_matrix(a) != is_matrix(b):
                    continue
                n_checked += 1
                same = _same(a, b)
                if same is None:
                    continue
                if same:
                    verified.add(idx)
                    continue
                failed.add(idx)
                why = diagnose(task, b) if _evaluates_goal(task, a) else ""
                if is_matrix(a):
                    detail = (f"{_shown(a_text)} is a {size_text(a)} matrix, not {size_text(b)}." if a.shape != b.shape
                              else _entry_differences(b, a))
                    msg = f"Invalid step: {_shown(a_text)} = {value_text(a)}, not {value_text(b)}. {why or detail}"
                else:
                    msg = f"Invalid step: {_shown(a_text)} = {pretty(a)}, not {pretty(b)}." + (f" {why}" if why else "")
                checks.append(Check("step", FAIL, msg, step=idx, expected=value_text(a), observed=value_text(b)))
                break  # the rest of this chain builds on the wrong value
            if idx in failed:
                break
    report = StepReport(checks, verified - failed, failed, n_relations, n_checked)
    arithmetic = verify_arithmetic(masked.raw, problem.raw)
    remapped = StepReport(
        [Check(c.name, c.status, c.message, step=index[c.step] if c.step is not None and c.step < len(index) else c.step,
               expected=c.expected, observed=c.observed) for c in arithmetic.checks],
        {index[s] for s in arithmetic.verified_steps if s < len(index)},
        {index[s] for s in arithmetic.failed_steps if s < len(index)},
        arithmetic.n_relations,
        arithmetic.n_checked,
    )
    return StepReport(report.checks + remapped.checks,
                      (report.verified_steps | remapped.verified_steps) - report.failed_steps - remapped.failed_steps,
                      report.failed_steps | remapped.failed_steps, report.n_relations + remapped.n_relations,
                      report.n_checked + remapped.n_checked)


def _evaluates_goal(task: MatrixTask, value) -> bool:
    return task.truth is not None and not isinstance(task.truth, tuple) and _same(value, task.truth) is True


def _shown(text: str) -> str:
    """A side as the student wrote it, with literals shown as 'the matrix'."""
    text = re.sub(r"det\(\s*§\d+§\s*\)", "the determinant", text)
    text = re.sub(r"§\d+§", "[matrix]", text)
    return text.replace("^(-1)", "⁻¹").replace("^(T)", "ᵀ").replace("*", "·").strip()


__all__ = ["diagnose", "verify_matrix_final", "verify_matrix_steps"]
