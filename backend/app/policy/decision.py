"""Turn a risk score + evidence into an action for the tutoring system.

The student level only changes the *thresholds* (beginners get stricter gates, because a
hallucination that reaches them does more damage); it never changes the risk itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.app.core.analysis import Analysis
from backend.app.verifiers.base import FAIL, WARN

ACTIONS = ("allow", "ask_clarifying_or_verify", "block_and_verify")
LABELS = ("low_risk", "medium_risk", "high_risk")

# (medium threshold, high threshold)
LEVEL_THRESHOLDS: dict[str, tuple[float, float]] = {
    "pre-algebra": (0.30, 0.60),
    "algebra i": (0.35, 0.65),
    "algebra ii": (0.40, 0.70),
    "precalculus": (0.40, 0.70),
    "calculus": (0.45, 0.75),
}
DEFAULT_THRESHOLDS = (0.40, 0.70)
STUDENT_LEVELS = ["Pre-Algebra", "Algebra I", "Algebra II", "Precalculus", "Calculus"]


@dataclass(frozen=True)
class Decision:
    label: str
    action: str
    thresholds: tuple[float, float]


def thresholds_for(student_level: str | None) -> tuple[float, float]:
    return LEVEL_THRESHOLDS.get((student_level or "").strip().lower(), DEFAULT_THRESHOLDS)


def policy_from_risk(risk: float, student_level: str | None = None) -> tuple[str, str]:
    """Backward-compatible helper: risk -> (label, action)."""
    d = decide(risk, student_level)
    return d.label, d.action


def decide(risk: float, student_level: str | None = None) -> Decision:
    medium, high = thresholds_for(student_level)
    if risk >= high:
        return Decision("high_risk", "block_and_verify", (medium, high))
    if risk >= medium:
        return Decision("medium_risk", "ask_clarifying_or_verify", (medium, high))
    return Decision("low_risk", "allow", (medium, high))


# Why a feature raised the risk, by the side of the model's average the answer is on ("high" or "low").
# A feature can raise risk from either side depending on the model: in the synthetic-data model few
# steps mean little work shown; in the review model (real solutions) a long answer is the stronger sign.
_FEATURE_REASONS: dict[str, dict[str, str]] = {
    "hedge_count": {"high": "Uses uncertain language (e.g. \"I think\", \"probably\")."},
    "confident_count": {"high": "Uses emphatic language (\"clearly\", \"definitely\"), which on real solutions goes with more errors."},
    "self_correction": {"high": "Contains self-corrections (\"wait\", \"actually\"), a sign of unstable reasoning."},
    "has_final_marker": {"low": "Does not clearly state a final answer."},
    "final_inconclusive": {"high": "The final answer could not be verified symbolically."},
    "answer_found": {"low": "No final answer could be extracted."},
    "n_steps_log": {"low": "Shows little or no work."},
    "answer_len_log": {"low": "Shows little or no work.", "high": "Is long: on real LLM solutions, long answers are wrong more often."},
    "relations_checked": {"low": "None of its calculations could be checked."},
    "relation_count_log": {"low": "Contains little written math to check."},
    "novel_number_frac": {"high": "Introduces many numbers that do not follow from the problem."},
}
# Without standardized values (older callers), each feature is read on the side its text describes.
_DEFAULT_SIDE = {"has_final_marker": "low", "answer_found": "low", "n_steps_log": "low", "answer_len_log": "low",
                 "relations_checked": "low", "relation_count_log": "low"}


def reasons_from_analysis(
    analysis: Analysis, contributions: dict[str, float] | None = None, standardized: dict[str, float] | None = None
) -> list[str]:
    """Human-readable reasons, most important first."""
    reasons: list[str] = []
    final = next((c for c in analysis.checks if c.name == "final_answer"), None)
    if final is not None and final.status == FAIL:
        reasons.append(final.message)
    failing = [c for c in analysis.checks if c.status == FAIL and c.name in ("step", "arithmetic")]
    if failing:
        first = failing[0]
        where = f"Step {first.step + 1}: " if first.step is not None and first.step >= 0 else ""
        reasons.append(where + first.message)
        if len(failing) > 1:
            reasons.append(f"{len(failing) - 1} more step(s) also fail verification.")
    reasons.extend(c.message for c in analysis.checks if c.status == WARN)
    if analysis.verdict == "correct" and final is not None:
        reasons.append(final.message)
    if analysis.verdict == "unverified":
        if final is not None:
            reasons.append(final.message)
        if contributions:
            top = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)
            for name, value in top[:3]:
                if value <= 0.25 or name not in _FEATURE_REASONS:
                    continue
                if standardized and name in standardized:
                    side = "high" if standardized[name] > 0 else "low"
                else:
                    side = _DEFAULT_SIDE.get(name, "high")
                if text := _FEATURE_REASONS[name].get(side):
                    reasons.append(text)
    if not reasons:
        reasons.append("No specific problems were detected.")
    # De-duplicate while preserving order.
    seen: set[str] = set()
    return [r for r in reasons if not (r in seen or seen.add(r))]


def guidance_for(analysis: Analysis, action: str) -> str:
    """One sentence for the tutoring system / teacher describing what to do."""
    if action == "block_and_verify":
        if analysis.correction and analysis.verdict == "incorrect":
            return (
                f"Do not show this answer. The verified answer is {analysis.correction}"
                + (f" (the response claims {analysis.claimed})." if analysis.claimed else ".")
            )
        return "Do not show this answer as written; regenerate it or route it to a teacher for review."
    if action == "ask_clarifying_or_verify":
        failed = next((s for s in analysis.steps if s.status == "fail"), None)
        if failed is not None:
            return f"Show with caution: ask the student to re-check step {failed.index + 1} (\"{failed.text[:60]}\")."
        return "Show with caution: the result could not be fully verified, so ask the student to check it."
    if analysis.verdict == "correct":
        return "Safe to show: the final answer was verified symbolically."
    return "Safe to show: no problems were detected, though the answer was not formally verified."
