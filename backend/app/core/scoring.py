"""Combine symbolic evidence with the statistical model into one calibrated risk.

``risk`` estimates P(the answer is hallucinated: wrong result or invalid reasoning). It is a
property of the answer alone; the *student level* is applied later, by the policy, as a
threshold, so the number keeps its meaning across audiences.

Evidence bounds
---------------
The model is trained on synthetic data and can be miscalibrated out of distribution. Proofs are
not: when SymPy shows the final answer is wrong, that holds whatever the training data looked
like. The verdict therefore bounds the model's probability:

==================  ==========  ===============================================
verdict             bounds      rationale
==================  ==========  ===============================================
incorrect           [0.90, 1]   final claim contradicts the computed ground truth
flawed_reasoning    [0.60, 1]   right result, but a step or calculation is invalid
correct             [0, 0.25]   final claim verified and no step failed
unverified          [0.50, 0.59] no proof either way: always "review", never "allow" or "block"
==================  ==========  ===============================================

Why unverified is pinned to review: an answer that could not be checked must not be rated more
likely right than wrong (every review threshold is <= 0.45), and nothing but a proof may block it
(every block threshold is >= 0.60). Without evidence the model has only surface-text features, which
carry no measurable signal on any held-out set (AUROC 0.43-0.53), and on real tutor output they are
far outside their training range: on ProcessBench dev the unclipped model put unverifiable answers at a
median risk of 0.83, which would have blocked half of all correct answers.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.app.core.analysis import Analysis
from backend.app.core.risk_model import RiskModel

EVIDENCE_BOUNDS: dict[str, tuple[float, float]] = {
    "incorrect": (0.90, 1.00),
    "flawed_reasoning": (0.60, 1.00),
    "correct": (0.00, 0.25),
    "unverified": (0.50, 0.59),
}

# Used when no trained model is available (fresh checkout without models/, or a corrupt file).
EVIDENCE_PRIOR: dict[str, float] = {
    "incorrect": 0.95,
    "flawed_reasoning": 0.75,
    "correct": 0.05,
    "unverified": 0.50,
}


@dataclass
class RiskResult:
    risk: float
    model_risk: float | None
    bounds: tuple[float, float]
    contributions: dict[str, float]
    source: str  # "model+evidence" | "evidence-prior"


def score(analysis: Analysis, model: RiskModel | None) -> RiskResult:
    return score_parts(analysis.verdict, analysis.features, model)


def score_parts(verdict: str, features: dict[str, float], model: RiskModel | None) -> RiskResult:
    """``score`` on its inputs alone (used by the evaluation harness on cached analyses)."""
    lo, hi = EVIDENCE_BOUNDS[verdict]
    if model is None:
        prior = EVIDENCE_PRIOR[verdict]
        if verdict == "unverified":
            prior += 0.08 * min(features.get("hedge_count", 0.0), 3) - 0.1 * features.get("has_final_marker", 0.0)
        return RiskResult(round(min(max(prior, lo), hi), 4), None, (lo, hi), {}, "evidence-prior")
    pred = model.predict(features)
    risk = min(max(pred.probability, lo), hi)
    return RiskResult(round(risk, 4), round(pred.probability, 4), (lo, hi), pred.contributions, "model+evidence")
