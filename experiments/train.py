"""Train the risk model and export it as portable JSON (``backend/models/risk_model.json``).

Pipeline
--------
1. Features come from the cached verification pipeline (``experiments.featurize``), the same
   code the API runs.
2. **Verifier dropout.** Every training row is duplicated with its verifier evidence masked
   (the pattern produced when verification is unsupported or times out). Without this, the
   model would never see "no evidence" during training, because the verifiers decide every
   synthetic example, and its output on unverifiable answers would be arbitrary extrapolation.
3. Candidates (logistic regression, gradient boosting, random forest, text-only LR) are
   compared on ``dev`` and on a masked copy of ``dev``. Logistic regression is exported: it is
   the only candidate that is exactly portable to JSON and explainable per feature, and the
   comparison table shows what, if anything, that choice costs.
4. Isotonic calibration is fitted on ``dev`` (original + masked), never on training data.
5. The ``review`` section, which orders unverified answers, is trained on real solutions by
   ``experiments/train_review.py`` and attached (carried over if ProcessBench is not downloaded).

Run: ``python -m experiments.train``
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from backend.app import __version__
from backend.app.core.risk_model import FORMAT, RiskModel
from experiments.featurize import REPO, code_version, featurize

MODEL_PATH = REPO / "backend" / "models" / "risk_model.json"
RESULTS_DIR = REPO / "experiments" / "results"

VERIFIER_FEATURES = [
    "final_pass",
    "final_fail",
    "final_inconclusive",
    "step_fail",
    "arithmetic_fail",
    "step_warn",
    "verified_step_frac",
    "relations_checked",
    "problem_supported",
    "answer_found",
    "missing_constant",
    "approximate_claim",
]
TEXT_FEATURES = [
    "hedge_count",
    "confident_count",
    "self_correction",
    "mentions_check",
    "has_final_marker",
    "n_steps_log",
    "answer_len_log",
    "relation_count_log",
    "novel_number_frac",
]
FEATURES = VERIFIER_FEATURES + TEXT_FEATURES

# Verifier features as produced by an unsupported problem or a timeout (see analysis.timeout_analysis).
MASKED_EVIDENCE = {name: 0.0 for name in VERIFIER_FEATURES} | {"final_inconclusive": 1.0}


def matrix(records: list[dict], names: list[str], masked: bool = False) -> np.ndarray:
    rows = []
    for rec in records:
        feats = dict(rec["features"])
        if masked:
            feats.update(MASKED_EVIDENCE)
        rows.append([float(feats.get(n, 0.0)) for n in names])
    return np.asarray(rows, dtype=float)


def labels(records: list[dict]) -> np.ndarray:
    return np.asarray([r["label"] for r in records], dtype=int)


def with_dropout(records: list[dict], names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = np.vstack([matrix(records, names), matrix(records, names, masked=True)])
    y = np.concatenate([labels(records), labels(records)])
    return X, y


def standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-9] = 1.0
    return mean, scale


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    if len(set(y.tolist())) < 2:
        return {"n": len(y)}
    return {
        "n": len(y),
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "auprc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def fit_logreg(X: np.ndarray, y: np.ndarray, C: float, weights: np.ndarray | None = None) -> tuple[LogisticRegression, np.ndarray, np.ndarray]:
    mean, scale = standardize(X)
    clf = LogisticRegression(C=C, max_iter=5000)
    clf.fit((X - mean) / scale, y, sample_weight=weights)
    return clf, mean, scale


def train(C: float = 0.5, seed: int = 0, extra: list[dict] | None = None, extra_weight: float = 3.0) -> dict:
    """Train on HG-Bench ``train``; ``extra`` are featurized human-labelled records (feedback)."""
    train_recs = featurize("train")
    extra = extra or []
    dev_recs = featurize("dev")
    X_tr, y_tr = with_dropout(train_recs + extra, FEATURES)
    w_tr = np.ones(len(y_tr))
    if extra:
        n = len(train_recs) + len(extra)
        for half in (0, n):  # original and masked copies
            w_tr[half + len(train_recs) : half + n] = extra_weight
    X_dev, y_dev = matrix(dev_recs, FEATURES), labels(dev_recs)
    X_dev_m = matrix(dev_recs, FEATURES, masked=True)

    # --- candidate comparison (dev) -------------------------------------------------------
    comparison: dict[str, dict] = {}
    lr, mean, scale = fit_logreg(X_tr, y_tr, C, w_tr)
    candidates = {
        "logistic_regression": lambda X: lr.predict_proba((X - mean) / scale)[:, 1],
    }
    gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed).fit(X_tr, y_tr)
    candidates["gradient_boosting"] = lambda X: gbm.predict_proba(X)[:, 1]
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
    candidates["random_forest"] = lambda X: rf.predict_proba(X)[:, 1]
    text_idx = [FEATURES.index(n) for n in TEXT_FEATURES]
    lr_text, mean_t, scale_t = fit_logreg(X_tr[:, text_idx], y_tr, C)
    candidates["text_only_lr"] = lambda X: lr_text.predict_proba((X[:, text_idx] - mean_t) / scale_t)[:, 1]
    for name, predict in candidates.items():
        comparison[name] = {"dev": metrics(y_dev, predict(X_dev)), "dev_masked": metrics(y_dev, predict(X_dev_m))}

    # --- calibration on dev (original + masked) --------------------------------------------
    raw_dev = np.concatenate([candidates["logistic_regression"](X_dev), candidates["logistic_regression"](X_dev_m)])
    y_cal = np.concatenate([y_dev, y_dev])
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(raw_dev, y_cal)
    cal_x = [float(v) for v in iso.X_thresholds_]
    cal_y = [float(v) for v in iso.y_thresholds_]
    if cal_x[0] > 0.0:
        cal_x.insert(0, 0.0)
        cal_y.insert(0, cal_y[0])
    if cal_x[-1] < 1.0:
        cal_x.append(1.0)
        cal_y.append(cal_y[-1])

    spec = {
        "format": FORMAT,
        "version": f"{__version__}+{code_version()}",
        "created_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "features": FEATURES,
        "mean": [round(float(v), 8) for v in mean],
        "scale": [round(float(v), 8) for v in scale],
        "coef": [round(float(v), 8) for v in lr.coef_[0]],
        "intercept": round(float(lr.intercept_[0]), 8),
        "calibration": {"x": [round(v, 8) for v in cal_x], "y": [round(v, 6) for v in cal_y]},
        "training": {
            "data": "HG-Bench train (problem-disjoint), verifier dropout x2"
            + (f" + {len(extra)} feedback labels (weight {extra_weight:g})" if extra else ""),
            "n_train_rows": len(y_tr),
            "calibration": "isotonic on HG-Bench dev (original + masked)",
            "regularization_C": C,
            "verifier_code_version": code_version(),
            "benchmark_manifest_sha256_16": _manifest_digest(),
        },
    }
    model = RiskModel(spec)  # validates the layout
    p_dev = np.array([model.predict(dict(zip(FEATURES, row, strict=True))).probability for row in X_dev])
    p_dev_m = np.array([model.predict(dict(zip(FEATURES, row, strict=True))).probability for row in X_dev_m])
    spec["metrics"] = {
        "dev_calibrated": metrics(y_dev, p_dev),
        "dev_masked_calibrated": metrics(y_dev, p_dev_m),
        "candidates": comparison,
    }
    return spec


def _manifest_digest() -> str | None:
    import hashlib

    path = REPO / "data" / "benchmark" / "manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    spec = train(C=args.C)
    from experiments.train_review import attach_review

    spec = attach_review(spec)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "train_results.json").write_text(json.dumps(spec["metrics"], indent=2) + "\n", encoding="utf-8")

    print(f"{'candidate':22s} {'dev AUROC':>10s} {'dev Brier':>10s} {'masked AUROC':>13s}")
    for name, m in spec["metrics"]["candidates"].items():
        print(f"{name:22s} {m['dev'].get('auroc', float('nan')):10.4f} {m['dev'].get('brier', float('nan')):10.4f} {m['dev_masked'].get('auroc', float('nan')):13.4f}")
    print("exported logistic regression, calibrated:", spec["metrics"]["dev_calibrated"], "masked:", spec["metrics"]["dev_masked_calibrated"])
    if "review" in spec:
        m = spec["review"]["metrics"]
        print(f"review model: grouped-CV AUROC among unverified ProcessBench dev solutions {m['cv_auroc_unverified']:.3f}; "
              f"system AUROC on dev {m['auroc_system_dev_before']:.3f} -> {m['cv_auroc_system_dev']:.3f}"
              + (" (carried over)" if "note" in spec["review"]["training"] else ""))
    else:
        print("no review model: run `make processbench` to train one")
    print(f"model -> {args.out.relative_to(REPO)}")
    print("coefficients:")
    for name, c in sorted(zip(spec["features"], spec["coef"], strict=True), key=lambda t: -abs(t[1])):
        print(f"  {name:22s} {c:+.3f}")


if __name__ == "__main__":
    main()
