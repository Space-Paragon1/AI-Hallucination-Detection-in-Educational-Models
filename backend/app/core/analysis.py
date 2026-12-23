"""The verification pipeline: question + answer -> evidence, verdict and model features.

This module is pure (no I/O, no globals mutated) so it can run in a worker process with a
hard timeout, in the training pipeline, or in a notebook.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from backend.app.features.text_features import text_features
from backend.app.symbolic.equivalence import pretty
from backend.app.symbolic.extract import split_steps
from backend.app.symbolic.logs import COMMON, NATURAL, has_plain_log, readings, shown
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.problem import CALCULUS_KINDS, Problem, parse_problem
from backend.app.symbolic.word import ProgramError, run_program
from backend.app.verifiers.base import FAIL, INCONCLUSIVE, PASS, WARN, Check
from backend.app.verifiers.final_answer import verify_final_answer
from backend.app.verifiers.steps import LOST_ROOTS, verify_steps

VERDICTS = ("correct", "incorrect", "flawed_reasoning", "unverified")


@dataclass
class StepTrace:
    index: int
    text: str
    status: str  # pass | fail | unchecked

    def to_dict(self) -> dict:
        return {"index": self.index, "text": self.text, "status": self.status}


@dataclass
class Analysis:
    problem_kind: str
    domain: str
    problem_summary: str
    verdict: str
    checks: list[Check]
    steps: list[StepTrace]
    correction: str | None
    claimed: str | None
    features: dict[str, float]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def final_status(self) -> str:
        for c in self.checks:
            if c.name == "final_answer":
                return c.status
        return INCONCLUSIVE

    def to_dict(self) -> dict:
        return {
            "problem_kind": self.problem_kind,
            "domain": self.domain,
            "problem_summary": self.problem_summary,
            "verdict": self.verdict,
            "checks": [c.to_dict() for c in self.checks],
            "steps": [s.to_dict() for s in self.steps],
            "correction": self.correction,
            "claimed": self.claimed,
            "features": self.features,
            "timings_ms": self.timings_ms,
        }


def _verdict(final: Check, checks: list[Check]) -> str:
    reasoning_failed = any(c.status == FAIL and c.name in ("step", "arithmetic") for c in checks)
    if final.status == FAIL:
        return "incorrect"
    if reasoning_failed:
        return "flawed_reasoning"
    if final.status == PASS:
        return "correct"
    return "unverified"


def verifier_features(final: Check, checks: list[Check], n_steps: int, n_checked: int, verified_steps: int, problem_supported: bool, claimed: bool) -> dict[str, float]:
    step_fails = sum(1 for c in checks if c.name == "step" and c.status == FAIL)
    arith_fails = sum(1 for c in checks if c.name == "arithmetic" and c.status == FAIL)
    return {
        "final_pass": float(final.status == PASS),
        "final_fail": float(final.status == FAIL),
        "final_inconclusive": float(final.status == INCONCLUSIVE),
        "step_fail": float(min(step_fails, 3)),
        "arithmetic_fail": float(min(arith_fails, 3)),
        "step_warn": float(any(c.name == "step" and c.status == WARN for c in checks)),
        "verified_step_frac": (verified_steps / n_steps) if n_steps else 0.0,
        "relations_checked": float(min(n_checked, 10)),
        "problem_supported": float(problem_supported),
        "answer_found": float(claimed),
        "missing_constant": float(any(c.name == "constant" for c in checks)),
        "approximate_claim": float(any(c.name == "hedging" for c in checks)),
    }


def timeout_analysis(question: str, answer: str, timeout_s: float, reason: str = "timed out") -> Analysis:
    """Evidence-free analysis used when symbolic verification could not finish in time."""
    final = Check("final_answer", INCONCLUSIVE, f"Symbolic verification {reason} after {timeout_s:g}s.")
    step_texts = split_steps(normalize_text(answer))
    features = {
        **verifier_features(final, [final], len(step_texts), 0, 0, problem_supported=False, claimed=False),
        **text_features(question, answer),
    }
    return Analysis(
        problem_kind="unknown",
        domain="unknown",
        problem_summary=f"verification {reason}",
        verdict="unverified",
        checks=[final],
        steps=[StepTrace(i, t, "unchecked") for i, t in enumerate(step_texts)],
        correction=None,
        claimed=None,
        features=features,
    )


def _formal_problem(problem: Problem, question: str, formal: dict) -> tuple[Problem, Check | None]:
    """A word problem with an accepted LLM translation (``services/formalizer.py``) becomes a value
    problem whose value is computed here, from the program, by ``symbolic/word.py``."""
    try:
        result = run_program(formal["program"], question)
    except (ProgramError, KeyError, TypeError, ValueError, ZeroDivisionError, NotImplementedError, RecursionError):
        return problem, None
    if not result.grounded:
        return problem, None
    word = Problem("word", raw=problem.raw, expr=result.value, goal="answer computed from the translated problem",
                   note=formal.get("model", ""))
    program = "; ".join(result.lines)
    check = Check(
        "formalization", PASS,
        f"An LLM translated the question into equations ({formal.get('agree', 1)} of {formal.get('samples', 1)} "
        f"translations agree); solving them gives {pretty(result.value)}: {program}",
        expected=pretty(result.value),
    )
    return word, check


_SEVERITY = {"correct": 0, "unverified": 1, "flawed_reasoning": 2, "incorrect": 3}


def analyze(question: str, answer: str, formal: dict | None = None) -> Analysis:
    """Verdict on one answer. A plain "log" is read as base 10 and as base e (``symbolic/logs.py``)."""
    texts = readings(question, answer)
    if not texts:
        return _analyze(question, answer, formal)
    results = {r: _analyze(q, a, formal, written=(question, answer)) for r, (q, a) in texts.items()}
    if COMMON in results:
        results[COMMON] = _as_written(results[COMMON])
    if len(results) == 1:
        return next(iter(results.values()))
    natural, common = results[NATURAL], results[COMMON]
    calculus = natural.problem_kind in CALCULUS_KINDS
    if natural.verdict == "correct" and common.verdict != "correct" and has_plain_log(question) and not calculus:
        return _only_natural(natural, common)
    first, second = (natural, common) if calculus else (common, natural)
    return first if _SEVERITY[first.verdict] <= _SEVERITY[second.verdict] else second


def _as_written(a: Analysis) -> Analysis:
    """The base-10 reading writes "lg"; show the student's own "log"."""
    return replace(
        a,
        problem_summary=shown(a.problem_summary),
        checks=[replace(c, message=shown(c.message), expected=shown(c.expected), observed=shown(c.observed)) for c in a.checks],
        steps=[replace(s, text=shown(s.text)) for s in a.steps],
        correction=shown(a.correction),
        claimed=shown(a.claimed),
    )


def _only_natural(natural: Analysis, common: Analysis) -> Analysis:
    """"log(100) = 4.605": right only if log means ln, which outside calculus is not the usual reading."""
    final = Check("final_answer", INCONCLUSIVE,
                  "Right only if log means the natural logarithm (ln). If it means base 10, the usual reading in school, "
                  f"the answer is {common.correction}." if common.correction else
                  "Right only if log means the natural logarithm (ln), not base 10.",
                  expected=common.correction, observed=natural.claimed)
    return replace(
        natural, verdict="unverified", correction=common.correction,
        checks=[final if c.name == "final_answer" else c for c in natural.checks],
        features={**natural.features, "final_pass": 0.0, "final_inconclusive": 1.0},
    )


def _analyze(question: str, answer: str, formal: dict | None = None, written: tuple[str, str] | None = None) -> Analysis:
    """``written``: the question and answer before a reading of "log" was made explicit (for the text features)."""
    t0 = time.perf_counter()
    problem = parse_problem(question)
    formal_check = None
    if formal and problem.kind == "unknown":
        problem, formal_check = _formal_problem(problem, question, formal)
    t1 = time.perf_counter()
    final = verify_final_answer(problem, answer)
    t2 = time.perf_counter()
    # Unknown problems still get their purely numeric claims checked (verifiers/steps.py).
    report = verify_steps(problem, answer)
    step_checks, failed, verified, n_checked = report.checks, report.failed_steps, report.verified_steps, report.n_checked
    t3 = time.perf_counter()

    if final.check.status == PASS:
        # The final answer has every root, so a step that kept only some of them was enumerating cases
        # ("x - 6 = 0 -> x = 6", then "x - 3 = 0 -> x = 3"), not losing a root. A root that is really lost
        # is missing from the final answer, where the final-answer check reports it.
        lost = [c for c in step_checks if c.status == FAIL and c.message.startswith(LOST_ROOTS)]
        if lost:
            step_checks = [c for c in step_checks if c not in lost]
            failed = {c.step for c in step_checks if c.status == FAIL and c.step is not None}
    checks = [final.check, *final.extra, *step_checks, *([formal_check] if formal_check else [])]
    step_texts = split_steps(normalize_text(answer))
    steps = [
        StepTrace(i, text, "fail" if i in failed else ("pass" if i in verified else "unchecked"))
        for i, text in enumerate(step_texts)
    ]
    features = {
        **verifier_features(
            final.check,
            checks,
            n_steps=len(step_texts),
            n_checked=n_checked,
            verified_steps=len(verified),
            problem_supported=problem.kind != "unknown",
            claimed=final.claimed is not None,
        ),
        **text_features(*(written or (question, answer))),
    }
    t4 = time.perf_counter()
    return Analysis(
        problem_kind=problem.kind,
        domain=problem.domain,
        problem_summary=problem.describe() if problem.kind != "unknown" else (problem.note or "unsupported"),
        verdict=_verdict(final.check, checks),
        checks=checks,
        steps=steps,
        correction=final.correction,
        claimed=final.claimed,
        features=features,
        timings_ms={
            "parse_problem": round((t1 - t0) * 1000, 2),
            "final_answer": round((t2 - t1) * 1000, 2),
            "steps": round((t3 - t2) * 1000, 2),
            "features": round((t4 - t3) * 1000, 2),
        },
    )
