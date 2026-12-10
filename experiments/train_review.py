"""Train the review model: the order in which unverified answers should be reviewed.

The risk model (``experiments/train.py``) learns from HG-Bench, where the verifiers decide every
answer. On real LLM solutions they decide about one in ten, and for the rest that model has nothing
to go on: on ProcessBench dev it gives the 855 unverified solutions three distinct scores (AUROC 0.49
among them). Their risk is pinned to the review band [0.50, 0.59] anyway, since nothing but a proof
may allow or block an answer, so the score's only job there is to order the review queue.

This module fits that order on real solutions. A logistic regression on the same features, trained
on the ProcessBench dev solutions the verifiers leave ``unverified`` (dev only; test is scored once
per release). Its probability ``p`` places the answer inside the band, ``0.50 + 0.09 p``, so no
action changes; only the order does.

Honest numbers come from cross-validation grouped by problem: every reported dev metric is computed
on predictions for problems the fold's model never saw. Calibration is Platt scaling fitted on those
out-of-fold predictions. The model is stored as the ``review`` section of ``risk_model.json``.

Run: ``python -m experiments.train_review`` (needs ``make processbench``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from backend.app.core.scoring import EVIDENCE_BOUNDS
from experiments.featurize import DATA_DIRS, featurize, load_rows
from experiments.train import FEATURES, MODEL_PATH, matrix, standardize

C = 0.3  # fixed a priori; grouped CV on dev gave the same AUROC (±0.002) for C from 0.05 to 1
N_FOLDS = 5
N_REPEATS = 5
SPLIT = "pb_dev"


def available() -> bool:
    return (DATA_DIRS[SPLIT] / f"{SPLIT}.jsonl").exists()


def _folds(groups: list[str], seed: int) -> np.ndarray:
    """A fold index per row; every row of a problem is in the same fold."""
    rng = np.random.RandomState(seed)
    names = sorted(set(groups))
    order = rng.permutation(len(names))
    fold_of = {names[i]: k % N_FOLDS for k, i in enumerate(order)}
    return np.array([fold_of[g] for g in groups])


def _fit(X: np.ndarray, y: np.ndarray) -> tuple[LogisticRegression, np.ndarray, np.ndarray]:
    mean, scale = standardize(X)
    return LogisticRegression(C=C, max_iter=5000).fit((X - mean) / scale, y), mean, scale


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in itertools.pairwise(edges):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return total / len(y)


def train_review(base_spec: dict | None = None) -> dict:
    """``base_spec``: the risk model the review section will join (default: the deployed one), used for the
    before/after comparison."""
    rows, recs = load_rows(SPLIT), featurize(SPLIT)
    all_y = np.array([r["label_hallucinated"] for r in rows])
    keep = [i for i, rec in enumerate(recs) if rec["verdict"] == "unverified"]
    u_rows, u_recs = [rows[i] for i in keep], [recs[i] for i in keep]
    X = matrix(u_recs, FEATURES)
    y = np.array([r["label_hallucinated"] for r in u_rows])
    groups = [r["problem_id"] for r in u_rows]
    sources = np.array([r["family"] for r in u_rows])

    # Out-of-fold predictions, averaged over repeated group-shuffled folds.
    oof = np.zeros(len(y))
    for seed in range(N_REPEATS):
        fold = _folds(groups, seed)
        for k in range(N_FOLDS):
            tr, te = fold != k, fold == k
            clf, mean, scale = _fit(X[tr], y[tr])
            oof[te] += clf.predict_proba((X[te] - mean) / scale)[:, 1] / N_REPEATS

    # Platt scaling on the out-of-fold predictions, stored as a monotone piecewise-linear map.
    platt = LogisticRegression(C=1e6, max_iter=5000).fit(_logit(oof).reshape(-1, 1), y)
    a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])
    if a <= 0:
        raise SystemExit("review model has no signal on dev (Platt slope <= 0); not exporting")
    grid = np.concatenate([[0.0], np.linspace(0.005, 0.995, 199), [1.0]])
    cal_y = 1 / (1 + np.exp(-(a * _logit(grid) + b)))
    p_oof = 1 / (1 + np.exp(-(a * _logit(oof) + b)))

    # System-level dev AUROC with the review model's out-of-fold band positions.
    lo, hi = EVIDENCE_BOUNDS["unverified"]
    band_oof = dict(zip(keep, lo + (hi - lo) * p_oof, strict=True))
    current = RiskModelProxy(base_spec)
    system_risk = np.array([band_oof[i] if i in band_oof else current.risk(rec) for i, rec in enumerate(recs)])

    clf, mean, scale = _fit(X, y)
    metrics = {
        "n": len(y),
        "n_problems": len(set(groups)),
        "error_rate": round(float(y.mean()), 4),
        "cv_auroc_unverified": round(float(roc_auc_score(y, oof)), 4),
        "cv_auroc_by_source": {
            s: round(float(roc_auc_score(y[sources == s], oof[sources == s])), 4) for s in sorted(set(sources.tolist()))
        },
        "cv_ece_unverified": round(_ece(y, p_oof), 4),
        "cv_auroc_system_dev": round(float(roc_auc_score(all_y, system_risk)), 4),
        "auroc_system_dev_before": round(float(roc_auc_score(all_y, [current.risk(rec) for rec in recs])), 4),
        "in_sample_auroc_unverified": round(float(roc_auc_score(y, clf.predict_proba((X - mean) / scale)[:, 1])), 4),
    }
    return {
        "features": FEATURES,
        "mean": [round(float(v), 8) for v in mean],
        "scale": [round(float(v), 8) for v in scale],
        "coef": [round(float(v), 8) for v in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 8),
        "calibration": {"x": [round(float(v), 8) for v in grid], "y": [round(float(v), 6) for v in cal_y]},
        "band": [lo, hi],
        "training": {
            "data": f"ProcessBench dev, solutions the verifiers leave unverified ({len(y)} from {len(set(groups))} problems)",
            "label_counts": {str(k): v for k, v in sorted(Counter(y.tolist()).items())},
            "regularization_C": C,
            "calibration": f"Platt scaling on {N_REPEATS}x{N_FOLDS}-fold out-of-fold predictions, grouped by problem",
            "data_sha256_16": hashlib.sha256((DATA_DIRS[SPLIT] / f"{SPLIT}.jsonl").read_bytes()).hexdigest()[:16],
        },
        "metrics": metrics,
    }


class RiskModelProxy:
    """Scoring by a risk model without its review section, for the before/after comparison."""

    def __init__(self, spec: dict | None = None) -> None:
        from backend.app.core.risk_model import RiskModel

        if spec is None and MODEL_PATH.exists():
            spec = json.loads(MODEL_PATH.read_text())
        spec = {k: v for k, v in spec.items() if k != "review"} if spec else None
        self.model = RiskModel(spec) if spec else None

    def risk(self, rec: dict) -> float:
        from backend.app.core.scoring import score_parts

        return score_parts(rec["verdict"], rec["features"], self.model).risk


def attach_review(spec: dict, current_path: Path = MODEL_PATH) -> dict:
    """Add the review section to a freshly trained risk-model spec.

    Trained from ProcessBench dev when it is downloaded; otherwise the deployed model's section is
    carried over (and said so), so retraining on teacher feedback does not drop it."""
    if available():
        spec["review"] = train_review(spec)
        return spec
    if current_path.exists():
        current = json.loads(current_path.read_text())
        if "review" in current:
            spec["review"] = current["review"]
            spec["review"]["training"]["note"] = "carried over: ProcessBench was not downloaded when this model was trained"
    return spec


def main() -> None:
    if not available():
        raise SystemExit("ProcessBench dev not found: run `make processbench` first")
    spec = json.loads(MODEL_PATH.read_text())
    spec["review"] = train_review()
    MODEL_PATH.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    m = spec["review"]["metrics"]
    print(f"review model on {m['n']} unverified dev solutions ({m['n_problems']} problems, error rate {m['error_rate']:.2f})")
    print(f"  grouped-CV AUROC among unverified: {m['cv_auroc_unverified']:.3f}  by source: {m['cv_auroc_by_source']}")
    print(f"  grouped-CV ECE (Platt): {m['cv_ece_unverified']:.3f}   in-sample AUROC: {m['in_sample_auroc_unverified']:.3f}")
    print(f"  system AUROC on dev: {m['auroc_system_dev_before']:.3f} -> {m['cv_auroc_system_dev']:.3f} (out of fold)")
    print("coefficients:")
    for name, c in sorted(zip(spec["review"]["features"], spec["review"]["coef"], strict=True), key=lambda t: -abs(t[1])):
        if abs(c) > 1e-6:
            print(f"  {name:22s} {c:+.3f}")
    print(f"review section -> {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
