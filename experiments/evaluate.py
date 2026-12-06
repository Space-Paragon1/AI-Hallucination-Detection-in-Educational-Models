"""Evaluate Hallucination Guard v1 against baselines and ablations on held-out data.

Systems (all scored with the same deployed policy thresholds, per student level):

- ``legacy_v02``: the previous system (commit 7bc0add), rebuilt from git history
- ``text_only``: calibrated logistic regression on surface text features only
- ``final_answer_only``: verifier ablation with no step checking (final-answer verdict only)
- ``verifiers_only``: v1 verdicts mapped to fixed evidence priors, no learned model
- ``model_only``: v1 calibrated model without evidence bounds
- ``hybrid``: v1 as deployed (model probability clipped to verifier evidence bounds)

Metrics: AUROC, AUPRC, Brier, ECE, catch rate / false-alarm rate at the "flag" (warn) and
"block" thresholds, with 95% cluster-bootstrap intervals (resampling whole problems, since
each problem contributes several answers). Also per-family / per-error-type / per-style
breakdowns, verifier coverage, and end-to-end API latency.

Run: ``python -m experiments.evaluate``  (after ``experiments.featurize`` and ``experiments.train``)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from backend.app.core.risk_model import RiskModel
from backend.app.core.scoring import EVIDENCE_PRIOR, score_parts
from backend.app.policy.decision import thresholds_for
from experiments.baselines import legacy_v02
from experiments.featurize import REPO, featurize, load_rows
from experiments.train import MODEL_PATH, TEXT_FEATURES, matrix

RESULTS_DIR = REPO / "experiments" / "results"
EVAL_SPLITS = ["test", "test_ood", "challenge"]
SYSTEMS = ["legacy_v02", "text_only", "final_answer_only", "verifiers_only", "model_only", "hybrid"]


# ---------------------------------------------------------------------------- metrics


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(p)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]
    # Average precision with ties handled by grouping equal scores.
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    i = 0
    while i < len(y_sorted):
        j = i
        while j < len(y_sorted) and p_sorted[j] == p_sorted[i]:
            j += 1
        tp += int(y_sorted[i:j].sum())
        fp += int((j - i) - y_sorted[i:j].sum())
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return float(ap)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def threshold_rates(y: np.ndarray, p: np.ndarray, thr: np.ndarray) -> tuple[float, float]:
    flagged = p >= thr
    catch = float(flagged[y == 1].mean()) if (y == 1).any() else float("nan")
    false_alarm = float(flagged[y == 0].mean()) if (y == 0).any() else float("nan")
    return catch, false_alarm


def point_metrics(y: np.ndarray, p: np.ndarray, warn: np.ndarray, block: np.ndarray) -> dict[str, float]:
    catch_f, false_f = threshold_rates(y, p, warn)
    catch_b, false_b = threshold_rates(y, p, block)
    return {
        "auroc": auroc(y, p),
        "auprc": auprc(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": ece(y, p),
        "catch_flag": catch_f,
        "false_flag": false_f,
        "catch_block": catch_b,
        "false_block": false_b,
    }


def bootstrap(y, p, warn, block, clusters, n_boot: int, seed: int = 0) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    members = [np.asarray(v) for v in groups.values()]
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[k] for k in pick])
        m = point_metrics(y[idx], p[idx], warn[idx], block[idx])
        for k, v in m.items():
            samples[k].append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in samples.items()}


# ---------------------------------------------------------------------------- systems


def text_only_model() -> tuple[LogisticRegression, np.ndarray, np.ndarray, IsotonicRegression]:
    train, dev = featurize("train"), featurize("dev")
    X = matrix(train, TEXT_FEATURES)
    y = np.asarray([r["label"] for r in train])
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale < 1e-9] = 1.0
    clf = LogisticRegression(C=0.5, max_iter=5000).fit((X - mean) / scale, y)
    X_dev = matrix(dev, TEXT_FEATURES)
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(
        clf.predict_proba((X_dev - mean) / scale)[:, 1], [r["label"] for r in dev]
    )
    return clf, mean, scale, iso


def system_scores(split: str, model: RiskModel, text_model) -> tuple[list[dict], dict[str, np.ndarray]]:
    recs = featurize(split)
    rows = {r["id"]: r for r in load_rows(split)}
    legacy = legacy_v02.score_split(split)
    clf, mean, scale, iso = text_model
    X_text = (matrix(recs, TEXT_FEATURES) - mean) / scale
    text_p = iso.predict(clf.predict_proba(X_text)[:, 1])
    scores: dict[str, list[float]] = defaultdict(list)
    for i, rec in enumerate(recs):
        feats = rec["features"]
        scores["legacy_v02"].append(legacy[rec["id"]]["risk"])
        scores["text_only"].append(float(text_p[i]))
        final_verdict = {"fail": "incorrect", "pass": "correct"}.get(rec["final_status"], "unverified")
        scores["final_answer_only"].append(EVIDENCE_PRIOR[final_verdict])
        scores["verifiers_only"].append(score_parts(rec["verdict"], feats, None).risk)
        scores["model_only"].append(model.predict(feats).probability)
        scores["hybrid"].append(score_parts(rec["verdict"], feats, model).risk)
        rec["student_level"] = rows[rec["id"]].get("student_level")
        rec["cluster"] = rows[rec["id"]]["question"] if split == "challenge" else rows[rec["id"]].get("problem_id", rec["id"])
    return recs, {k: np.asarray(v, dtype=float) for k, v in scores.items()}


# ---------------------------------------------------------------------------- breakdowns


def breakdown(recs: list[dict], p: np.ndarray, block: np.ndarray, key: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        groups[str(r.get(key, "unknown"))].append(i)
    for g, idx in sorted(groups.items()):
        idx_a = np.asarray(idx)
        y = np.asarray([recs[i]["label"] for i in idx])
        flagged = p[idx_a] >= block[idx_a]
        out[g] = {
            "n": len(idx),
            "n_hallucinated": int(y.sum()),
            "catch_block": float(flagged[y == 1].mean()) if (y == 1).any() else None,
            "false_block": float(flagged[y == 0].mean()) if (y == 0).any() else None,
        }
    return out


def verifier_coverage(recs: list[dict]) -> dict:
    n = len(recs)
    decided = [r for r in recs if r["verdict"] != "unverified"]
    correct = sum(
        1
        for r in decided
        if (r["label"] == 1 and r["verdict"] in ("incorrect", "flawed_reasoning")) or (r["label"] == 0 and r["verdict"] == "correct")
    )
    verdicts: dict[str, dict[str, int]] = defaultdict(lambda: {"0": 0, "1": 0})
    for r in recs:
        verdicts[r["verdict"]][str(r["label"])] += 1
    lat = np.asarray([r["latency_ms"] for r in recs])
    return {
        "coverage": len(decided) / n if n else 0.0,
        "verdict_accuracy_when_decided": correct / len(decided) if decided else None,
        "verdict_by_label": dict(verdicts),
        "verification_latency_ms": {
            "p50": float(np.percentile(lat, 50)),
            "p95": float(np.percentile(lat, 95)),
            "p99": float(np.percentile(lat, 99)),
            "max": float(lat.max()),
        },
    }


# ---------------------------------------------------------------------------- latency


def api_latency(n: int = 300) -> dict:
    """End-to-end ``POST /v1/score`` latency through the real app in process mode."""
    os.environ["HG_VERIFY_MODE"] = "process"
    os.environ.setdefault("HG_FEEDBACK_PATH", str(REPO / "experiments" / "cache" / "feedback.eval.jsonl"))
    from fastapi.testclient import TestClient

    from backend.app.core.config import get_settings

    get_settings.cache_clear()
    from backend.app.main import create_app

    rows = load_rows("test")[:n]
    times = []
    with TestClient(create_app()) as client:
        for row in rows[:20]:  # warm-up (worker imports, caches)
            client.post("/v1/score", json={"question": row["question"], "model_answer": row["model_answer"]})
        for row in rows:
            t0 = time.perf_counter()
            r = client.post("/v1/score", json={"question": row["question"], "model_answer": row["model_answer"], "student_level": row.get("student_level")})
            times.append((time.perf_counter() - t0) * 1000)
            assert r.status_code == 200, r.text
    t = np.asarray(times)
    return {
        "n": len(t),
        "p50_ms": float(np.percentile(t, 50)),
        "p95_ms": float(np.percentile(t, 95)),
        "p99_ms": float(np.percentile(t, 99)),
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs, Python {platform.python_version()}",
        "note": "sequential single requests via TestClient after 20 warm-up requests; process-mode verification, 2 workers",
    }


# ---------------------------------------------------------------------------- main


def evaluate(splits: list[str], n_boot: int, with_latency: bool) -> dict:
    model = RiskModel.load(MODEL_PATH)
    if model is None:
        raise SystemExit("No risk model; run `python -m experiments.train` first.")
    text_model = text_only_model()
    results: dict = {"model_version": model.version, "systems": SYSTEMS, "splits": {}}
    for split in splits:
        recs, scores = system_scores(split, model, text_model)
        y = np.asarray([r["label"] for r in recs])
        thr = [thresholds_for(r.get("student_level")) for r in recs]
        warn = np.asarray([t[0] for t in thr])
        block = np.asarray([t[1] for t in thr])
        clusters = [r["cluster"] for r in recs]
        split_out: dict = {"n": len(recs), "n_hallucinated": int(y.sum()), "n_clusters": len(set(clusters)), "systems": {}}
        for name in SYSTEMS:
            p = scores[name]
            split_out["systems"][name] = {
                "point": point_metrics(y, p, warn, block),
                "ci95": bootstrap(y, p, warn, block, clusters, n_boot),
            }
        split_out["breakdown"] = {
            name: {key: breakdown(recs, scores[name], block, key) for key in ("family", "error_type", "style")}
            for name in ("hybrid", "legacy_v02")
        }
        split_out["verifier"] = verifier_coverage(recs)
        results["splits"][split] = split_out
        _write_predictions(split, recs, scores)
        _print_split(split, split_out)
    if with_latency:
        results["api_latency"] = api_latency()
        print("API latency:", {k: round(v, 1) if isinstance(v, float) else v for k, v in results["api_latency"].items()})
    return results


def _write_predictions(split: str, recs: list[dict], scores: dict[str, np.ndarray]) -> None:
    out_dir = RESULTS_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as f:
        for i, r in enumerate(recs):
            row = {k: r[k] for k in ("id", "label", "family", "style", "error_type", "verdict")}
            row.update({name: round(float(scores[name][i]), 4) for name in SYSTEMS})
            f.write(json.dumps(row) + "\n")


def _print_split(split: str, out: dict) -> None:
    print(f"\n== {split} (n={out['n']}, problems={out['n_clusters']}) coverage={out['verifier']['coverage']:.3f}")
    print(f"{'system':18s} {'AUROC':>7s} {'AUPRC':>7s} {'ECE':>6s} {'catch@block':>12s} {'false@block':>12s} {'catch@flag':>11s} {'false@flag':>11s}")
    for name, m in out["systems"].items():
        p = m["point"]
        print(
            f"{name:18s} {p['auroc']:7.3f} {p['auprc']:7.3f} {p['ece']:6.3f} {p['catch_block']:12.3f} "
            f"{p['false_block']:12.3f} {p['catch_flag']:11.3f} {p['false_flag']:11.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="*", default=EVAL_SPLITS)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--no-latency", action="store_true")
    args = parser.parse_args()
    results = evaluate(args.splits, args.n_boot, not args.no_latency)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "metrics.json"
    path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print(f"\nmetrics -> {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
