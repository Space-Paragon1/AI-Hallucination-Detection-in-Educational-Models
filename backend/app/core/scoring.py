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
(every block threshold is >= 0.60). The risk model, trained on synthetic answers, is no guide here:
on ProcessBench dev it put unverifiable answers at a median risk of 0.83, which would have blocked
half of all correct answers, and among them it ranked no better than chance (AUROC 0.49).

Inside the band, the position orders the review queue. Since v1.4.0 a second model, trained on real LLM
solutions that the verifiers could not decide (``experiments/train_review.py``), estimates the
probability ``p`` that such an answer is wrong, and the risk is ``0.50 + 0.09 p``: the action never
changes, but the answers most likely to be wrong are reviewed first. Without that model the band
position comes from the risk model, clipped, as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    model_risk: float | None  # the model's probability before the evidence bounds
    bounds: tuple[float, float]
    contributions: dict[str, float]
    source: str  # "model+evidence" | "review-model+evidence" | "evidence-prior"
    standardized: dict[str, float] = field(default_factory=dict)  # feature values relative to the model's average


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
    if verdict == "unverified" and model.review is not None:
        pred = model.review.predict(features)
        risk = lo + (hi - lo) * pred.probability
        return RiskResult(round(risk, 4), round(pred.probability, 4), (lo, hi), pred.contributions, "review-model+evidence", pred.standardized)
    pred = model.predict(features)
    risk = min(max(pred.probability, lo), hi)
    return RiskResult(round(risk, 4), round(pred.probability, 4), (lo, hi), pred.contributions, "model+evidence", pred.standardized)
