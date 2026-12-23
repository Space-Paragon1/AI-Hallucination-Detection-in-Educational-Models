"""Streaming verification: check the steps of a tutor answer while it is still being written.

A tutor model streams its answer token by token. ``analyze_partial`` takes the text received so far,
keeps only the part made of *complete* steps (a step is complete once a line break, a sentence end, an
arrow or a semicolon follows it, and no bracket, ``$`` or LaTeX environment is left open), and runs the
step checks on it. The final-answer check is not run: the last step written so far is not the answer.

An alert is a step check that fails. It is *confirmed* once a later step is complete, because the
next sentence can still withdraw a line ("x = 8. That's not right, ...") or show that a root was only
set aside for the moment. In a paragraph that substitutes or checks values, a false equation is often
written down to be rejected a few lines later ("2 + 1 = 1 (False)"), so there an alert is confirmed
only when the paragraph has closed. A confirmed alert means the finished answer will be at least
``flawed_reasoning`` unless a later sentence rejects the line, so a tutoring system can stop the
generation and regenerate before the student sees anything. When the answer is finished
(``done=True``) the full pipeline (``analyze``) gives the verdict, as for any other answer.

Like ``analysis``, this module is pure, so it can run in a worker process with a timeout.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from backend.app.core.analysis import Analysis, StepTrace, analyze
from backend.app.symbolic.extract import _steps_with_paragraphs
from backend.app.symbolic.logs import readings, shown
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.problem import parse_problem
from backend.app.verifiers.base import FAIL
from backend.app.verifiers.steps import LOST_ROOTS, verify_steps

# Where a step can end. A sentence end needs whitespace after the mark, so "x = 1." received
# before its "5" (a decimal) is not complete yet.
_BOUNDARY = re.compile(r"\n|(?<=[.!?])[ \t]|[ \t](?:->|=>|→)[ \t]|;")
_OPEN = re.compile(r"(?<!\\)[(\[{]")
_CLOSE = re.compile(r"(?<!\\)[)\]}]")
_DOLLAR = re.compile(r"(?<!\\)\$")
_CHECKING = re.compile(r"\b(?:substitut\w*|plug\w*|check\w*|verif\w*|test\w*)\b", re.I)


def _balanced(text: str) -> bool:
    """No bracket, inline math or LaTeX environment is left open (an interval such as [0, 2π) counts
    as balanced: only the total of opening and closing brackets is compared)."""
    if len(_OPEN.findall(text)) > len(_CLOSE.findall(text)):
        return False
    if len(_DOLLAR.findall(text)) % 2:
        return False
    if text.count("\\[") > text.count("\\]") or text.count("\\(") > text.count("\\)"):
        return False
    return text.count("\\begin{") <= text.count("\\end{")


def complete_prefix(text: str) -> str:
    """The longest prefix of ``text`` that ends at a step boundary with nothing left open."""
    ends = [m.end() for m in _BOUNDARY.finditer(text)]
    for end in reversed(ends):
        prefix = text[:end]
        if _balanced(prefix):
            return prefix
    return ""


@dataclass
class Alert:
    step: int
    text: str
    message: str
    check: str  # "step" | "arithmetic"
    confirmed: bool

    def to_dict(self) -> dict:
        return {"step": self.step, "text": self.text, "message": self.message, "check": self.check,
                "confirmed": self.confirmed}


@dataclass
class PartialAnalysis:
    problem_kind: str
    problem_summary: str
    complete_chars: int  # how much of the received text was checked
    steps: list[StepTrace]
    alerts: list[Alert]
    done: bool = False
    final: Analysis | None = field(default=None, repr=False)
    domain: str = "unknown"

    @property
    def confirmed(self) -> list[Alert]:
        return [a for a in self.alerts if a.confirmed]

    def to_dict(self) -> dict:
        return {
            "problem_kind": self.problem_kind,
            "problem_summary": self.problem_summary,
            "complete_chars": self.complete_chars,
            "steps": [s.to_dict() for s in self.steps],
            "alerts": [a.to_dict() for a in self.alerts],
            "done": self.done,
        }


def _summary(problem) -> str:
    return problem.describe() if problem.kind != "unknown" else (problem.note or "unsupported")


def analyze_partial(question: str, text: str, done: bool = False) -> PartialAnalysis:
    """Step checks on the complete part of a partial answer; the full analysis once ``done``.

    A plain "log" is read as base 10 and as base e: a step is an alert only if it fails in both."""
    texts = {} if done else readings(question, text)
    if not texts:
        return _analyze_partial(question, text, done)
    results = [_analyze_partial(q, t) for q, t in texts.values()]
    bad = set.intersection(*({a.step for a in r.alerts} for r in results))
    kept = results[0]
    return replace(
        kept,
        complete_chars=len(complete_prefix(text)),
        problem_summary=shown(kept.problem_summary),
        alerts=[replace(a, text=shown(a.text), message=shown(a.message)) for a in kept.alerts if a.step in bad],
        steps=[replace(s, text=shown(s.text), status="unchecked" if s.status == "fail" and s.index not in bad else s.status)
               for s in kept.steps],
    )


def _analyze_partial(question: str, text: str, done: bool = False) -> PartialAnalysis:
    if done:
        full = analyze(question, text)
        alerts = [
            Alert(c.step, full.steps[c.step].text if c.step < len(full.steps) else "", c.message, c.name, True)
            for c in full.checks
            if c.status == FAIL and c.name in ("step", "arithmetic") and c.step is not None
        ]
        return PartialAnalysis(full.problem_kind, full.problem_summary, len(text), full.steps, alerts, True, full,
                               full.domain)

    problem = parse_problem(question)
    prefix = complete_prefix(text)
    if not prefix.strip():
        return PartialAnalysis(problem.kind, _summary(problem), 0, [], [], domain=problem.domain)
    report = verify_steps(problem, prefix)
    with_paragraphs = _steps_with_paragraphs(normalize_text(prefix))
    step_texts = [t for t, _ in with_paragraphs]
    para_of = [p for _, p in with_paragraphs]
    last = len(step_texts) - 1

    def confirmed(step: int) -> bool:
        if step >= last:
            return False  # nothing complete after it yet
        para = para_of[step]
        if para_of[-1] != para:
            return True  # its paragraph has closed
        text_so_far = " ".join(t for t, p in with_paragraphs if p == para)
        return not _CHECKING.search(text_so_far)

    alerts: list[Alert] = []
    failed: set[int] = set()
    for c in report.checks:
        if c.status != FAIL or c.step is None:
            continue
        # A lost root is a mistake only if the final answer misses it too ("x - 6 = 0, so x = 6", then
        # "x - 3 = 0, so x = 3" enumerates cases); the final-answer check decides that at the end.
        if c.message.startswith(LOST_ROOTS):
            continue
        failed.add(c.step)
        text_of = step_texts[c.step] if c.step < len(step_texts) else ""
        alerts.append(Alert(c.step, text_of, c.message, c.name, confirmed(c.step)))
    steps = [
        StepTrace(i, t, "fail" if i in failed else ("pass" if i in report.verified_steps else "unchecked"))
        for i, t in enumerate(step_texts)
    ]
    return PartialAnalysis(problem.kind, _summary(problem), len(prefix), steps, alerts, domain=problem.domain)
