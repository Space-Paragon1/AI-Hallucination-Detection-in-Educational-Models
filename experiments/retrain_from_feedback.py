"""Fold teacher feedback (``POST /v1/feedback``) back into the risk model.

1. Load and de-duplicate feedback (latest label per question/answer pair wins).
2. Run the verification pipeline on it and list **disagreements**: answers the verifiers
   called ``correct`` that a teacher labelled hallucinated, or ``incorrect`` that a teacher
   labelled correct. Each one is either a verifier bug or a labelling error, so they are written
   to ``experiments/results/feedback_disagreements.jsonl`` for a human to triage. They are the
   most valuable examples the system collects.
3. Retrain with the feedback added (weighted, with verifier dropout like the main model) and
   write a **candidate** model. Its dev and challenge metrics are printed next to the current
   model's; ``--promote`` replaces the deployed model only when the candidate is no worse.

``--teacher-dev`` adds the gold labels of the teacher-labelled dev split (roadmap phase 12). The teacher
test split is never used here.

Run: ``python -m experiments.retrain_from_feedback [--feedback PATH] [--teacher-dev] [--promote]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from backend.app.core.config import get_settings
from backend.app.core.risk_model import RiskModel
from backend.app.core.runner import AnalysisRunner
from backend.app.core.scoring import score_parts
from experiments.featurize import featurize
from experiments.train import MODEL_PATH, RESULTS_DIR, metrics, train

CANDIDATE_PATH = MODEL_PATH.with_name("risk_model.candidate.json")


def load_feedback(path: Path) -> list[dict]:
    if not path.exists():
        return []
    latest: dict[tuple[str, str], dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                key = (rec["question"].strip(), rec["model_answer"].strip())
                int(rec["user_label_hallucinated"])
            except (json.JSONDecodeError, KeyError, ValueError, AttributeError):
                continue
            latest[key] = rec
    return list(latest.values())


def load_teacher_dev(path: Path | None = None) -> list[dict]:
    """Teacher gold labels (dev only) in the feedback format."""
    from experiments.featurize import split_path

    path = path or split_path("teacher_dev")
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [{"id": r["id"], "question": r["question"], "model_answer": r["model_answer"],
             "user_label_hallucinated": int(r["label_hallucinated"]), "notes": f"teacher gold: {r['error_type']}"} for r in rows]


def featurize_feedback(rows: list[dict]) -> list[dict]:
    runner = AnalysisRunner("process", workers=4, timeout_s=10.0)
    runner.start()
    try:
        analyses = runner.run_many([(r["question"], r["model_answer"]) for r in rows])
    finally:
        runner.shutdown()
    return [
        {
            "id": r.get("id", f"feedback-{i}"),
            "label": int(r["user_label_hallucinated"]),
            "verdict": a.verdict,
            "features": a.features,
            "question": r["question"],
            "model_answer": r["model_answer"],
            "notes": r.get("notes"),
            "messages": [c.message for c in a.checks if c.status in ("fail", "warn")][:3],
        }
        for i, (r, a) in enumerate(zip(rows, analyses, strict=True))
    ]


def disagreements(records: list[dict]) -> list[dict]:
    return [
        r
        for r in records
        if (r["verdict"] == "correct" and r["label"] == 1) or (r["verdict"] in ("incorrect", "flawed_reasoning") and r["label"] == 0)
    ]


def evaluate_model(model: RiskModel, split: str) -> dict:
    recs = featurize(split)
    y = np.asarray([r["label"] for r in recs])
    p = np.asarray([score_parts(r["verdict"], r["features"], model).risk for r in recs])
    return metrics(y, p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feedback", type=Path, default=get_settings().feedback_path)
    parser.add_argument("--weight", type=float, default=3.0, help="sample weight of a feedback label vs. a synthetic one")
    parser.add_argument("--teacher-dev", action="store_true", help="also train on the teacher-labelled dev split")
    parser.add_argument("--promote", action="store_true", help="replace the deployed model if the candidate is no worse")
    args = parser.parse_args()

    rows = load_feedback(args.feedback)
    print(f"{len(rows)} unique feedback labels in {args.feedback}")
    if args.teacher_dev:
        teacher = load_teacher_dev()
        print(f"{len(teacher)} gold labels from the teacher dev split")
        rows += teacher
    if not rows:
        print("Nothing to do. Collect labels with POST /v1/feedback (the UI's 'Was this right?' buttons).")
        return
    records = featurize_feedback(rows)
    disputed = disagreements(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "feedback_disagreements.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in disputed:
            f.write(json.dumps({k: r[k] for k in ("id", "label", "verdict", "question", "model_answer", "notes", "messages")}) + "\n")
    print(f"{len(disputed)} verifier/teacher disagreements -> {out} (triage these: verifier bug or label error?)")

    # Disputed records are excluded from training until triaged: a verifier bug should be fixed
    # in the verifier, not papered over by the model.
    usable = [r for r in records if r not in disputed]
    spec = train(extra=usable, extra_weight=args.weight)
    from experiments.train_review import attach_review

    spec = attach_review(spec)
    CANDIDATE_PATH.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    candidate = RiskModel(spec)
    current = RiskModel.load(MODEL_PATH)
    print(f"candidate -> {CANDIDATE_PATH}")
    print(f"{'split':10s} {'current AUROC':>14s} {'candidate AUROC':>16s} {'current Brier':>14s} {'candidate Brier':>16s}")
    no_worse = True
    for split in ("dev", "challenge"):
        mc = evaluate_model(current, split) if current else {}
        mn = evaluate_model(candidate, split)
        print(f"{split:10s} {mc.get('auroc', float('nan')):14.4f} {mn.get('auroc', float('nan')):16.4f} {mc.get('brier', float('nan')):14.4f} {mn.get('brier', float('nan')):16.4f}")
        if current and (mn["auroc"] < mc["auroc"] - 0.005 or mn["brier"] > mc["brier"] + 0.005):
            no_worse = False
    if args.promote:
        if no_worse:
            MODEL_PATH.write_text(CANDIDATE_PATH.read_text(), encoding="utf-8")
            print(f"promoted -> {MODEL_PATH}")
        else:
            print("not promoted: the candidate is worse than the deployed model on dev or challenge")


if __name__ == "__main__":
    main()
