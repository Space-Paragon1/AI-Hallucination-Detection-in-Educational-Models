"""Evaluate Hallucination Guard on ProcessBench (real LLM solutions, expert step labels).

Reports, per subset (gsm8k, math, olympiadbench, omnimath) and overall:

- coverage: share of solutions on which the verifiers reached a verdict
- precision of decided verdicts against the expert labels (does a proof-backed verdict hold up on
  real model output?)
- blocked / flagged rates on erroneous and correct solutions at the deployed default thresholds,
  and AUROC of the risk score, with 95% cluster-bootstrap CIs over problems
- ProcessBench's own metric: F1 of (accuracy on erroneous solutions, where the predicted earliest
  error step must match the label exactly) and (accuracy on correct solutions). Unverified solutions
  count as "no error found", so this metric punishes abstention.

Held-out discipline: ``pb_test`` is evaluated in aggregate only. ``--freeze TAG`` writes
``experiments/results/processbench_<split>_<TAG>.json`` once and refuses to overwrite it.

Run: ``python -m experiments.external.eval_processbench --split pb_dev``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict

import numpy as np

from backend.app.core.risk_model import RiskModel
from backend.app.core.scoring import score_parts
from backend.app.policy.decision import thresholds_for
from backend.app.symbolic.normalize import normalize_text
from experiments.evaluate import RESULTS_DIR, auroc, bootstrap
from experiments.featurize import REPO, code_version, featurize, load_rows, split_path

DECIDED = ("correct", "incorrect", "flawed_reasoning")
ERROR_VERDICTS = ("incorrect", "flawed_reasoning")
_WORD = re.compile(r"\w+")


def _locate(fail_text: str, norm_steps: list[str]) -> int:
    """Map one of our failing steps back to the ProcessBench step that contains it."""
    t = fail_text.strip()
    for j, s in enumerate(norm_steps):
        if t and t in s:
            return j
    toks = set(_WORD.findall(t))
    return max(range(len(norm_steps)), key=lambda j: (len(toks & set(_WORD.findall(norm_steps[j]))), -j))


def predicted_first_error(rec: dict, row: dict) -> int:
    """-1 if no error was found; otherwise the earliest step our checks flagged."""
    if rec["verdict"] not in ERROR_VERDICTS:
        return -1
    norm = [normalize_text(s) for s in row["steps"]]
    found = [_locate(t, norm) for t in rec.get("fail_steps", [])]
    if found:
        return min(found)
    return len(row["steps"]) - 1  # final answer contradicted, no step localized: blame the last step


def _rate(mask: np.ndarray, within: np.ndarray) -> float | None:
    return float(mask[within].mean()) if within.any() else None


def metrics(recs: list[dict], rows: list[dict], risk: np.ndarray, n_boot: int) -> dict:
    y = np.array([r["label_hallucinated"] for r in rows])
    verdict = np.array([r["verdict"] for r in recs])
    warn_t, block_t = thresholds_for(None)
    warn = np.full(len(y), warn_t)
    block = np.full(len(y), block_t)
    decided = np.isin(verdict, DECIDED)
    says_error = np.isin(verdict, ERROR_VERDICTS)
    says_ok = verdict == "correct"

    # Step location needs expert step labels (ProcessBench); generated data has none.
    located = all("first_error_step" in row and "steps" in row for row in rows)
    if located:
        pred = np.array([predicted_first_error(rec, row) for rec, row in zip(recs, rows, strict=True)])
        gold = np.array([row["first_error_step"] for row in rows])
        acc_err = float((pred[y == 1] == gold[y == 1]).mean()) if (y == 1).any() else float("nan")
        acc_cor = float((pred[y == 0] == -1).mean()) if (y == 0).any() else float("nan")
        f1 = 2 * acc_err * acc_cor / (acc_err + acc_cor) if (acc_err + acc_cor) > 0 else 0.0
    else:
        acc_err = acc_cor = f1 = None

    flagged_err = says_error & (y == 1)
    out = {
        "n": len(y),
        "n_problems": len({r["problem_id"] for r in rows}),
        "error_rate": float(y.mean()),
        "coverage": float(decided.mean()),
        "verdicts": {k: {"error": int(((verdict == k) & (y == 1)).sum()), "correct": int(((verdict == k) & (y == 0)).sum())} for k in (*DECIDED, "unverified")},
        # How often a proof-backed verdict agrees with the experts.
        "precision_error_verdict": _rate(y == 1, says_error),
        "precision_correct_verdict": _rate(y == 0, says_ok),
        "recall_error_verdict": _rate(says_error, y == 1),
        "blocked_error": _rate(risk >= block, y == 1),
        "blocked_correct": _rate(risk >= block, y == 0),
        "flagged_correct": _rate(risk >= warn, y == 0),
        "auroc": auroc(y, risk) if 0 < y.sum() < len(y) else None,
        "processbench_f1": f1,
        "processbench_acc_error": acc_err,
        "processbench_acc_correct": acc_cor,
        # Among errors we flagged, how often the flagged step is the experts' earliest error.
        "step_exact_when_flagged": _rate(pred == gold, flagged_err) if located and flagged_err.any() else None,
        "step_not_after_gold_when_flagged": _rate(pred <= gold, flagged_err) if located and flagged_err.any() else None,
    }
    if n_boot and 0 < y.sum() < len(y):
        ci = bootstrap(y, risk, warn, block, [r["problem_id"] for r in rows], n_boot)
        out["ci95"] = {"auroc": ci["auroc"], "blocked_error": ci["catch_block"], "blocked_correct": ci["false_block"], "flagged_correct": ci["false_flag"]}
    return out


def evaluate(split: str, n_boot: int = 1000) -> dict:
    rows = load_rows(split)
    recs = featurize(split)
    model = RiskModel.load(REPO / "backend" / "models" / "risk_model.json")
    risk = np.array([score_parts(r["verdict"], r["features"], model).risk for r in recs])
    by_subset: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_subset[row["family"]].append(i)
    result = {
        "split": split,
        # The teacher splits grow as labels arrive: the data hash says which version a frozen result scored.
        "data_sha256": hashlib.sha256(split_path(split).read_bytes()).hexdigest()[:12],
        "model_version": model.version,
        "verifier_code_version": code_version(),
        "thresholds": dict(zip(("warn", "block"), thresholds_for(None), strict=True)),
        "overall": metrics(recs, rows, risk, n_boot),
        "subsets": {
            name: metrics([recs[i] for i in idx], [rows[i] for i in idx], risk[idx], n_boot)
            for name, idx in sorted(by_subset.items())
        },
        "problem_kinds": dict(Counter(r["problem_kind"] for r in recs).most_common()),
    }
    if split == "pb_dev" and model.review is not None:
        # The review model is fitted on pb_dev, so the AUROC above is in-sample; quote the grouped-CV one.
        result["review_model_in_sample"] = True
        result["review_cv"] = {k: model.review.spec["metrics"][k] for k in ("cv_auroc_unverified", "cv_auroc_system_dev", "auroc_system_dev_before")}
    return result


def _fmt(v) -> str:
    return "  —  " if v is None else f"{v:5.3f}"


def print_summary(res: dict) -> None:
    cols = ["n", "coverage", "precision_error_verdict", "precision_correct_verdict", "recall_error_verdict", "blocked_error", "blocked_correct", "flagged_correct", "auroc", "processbench_f1"]
    head = ["n", "cover", "P(err)", "P(ok)", "R(err)", "blk_err", "blk_ok", "flag_ok", "AUROC", "PB-F1"]
    print(f"== {res['split']}  model {res['model_version']}  verifiers {res['verifier_code_version']}")
    print(f"{'subset':14}" + "".join(f"{h:>9}" for h in head))
    for name, m in [*res["subsets"].items(), ("ALL", res["overall"])]:
        print(f"{name:14}" + "".join(f"{m[c]:>9}" if c == "n" else f"{_fmt(m[c]):>9}" for c in cols))
    if res.get("review_model_in_sample"):
        cv = res["review_cv"]
        print(f"   note: the review model was trained on this split, so AUROC above is in-sample. Grouped-CV: "
              f"{cv['auroc_system_dev_before']:.3f} -> {cv['cv_auroc_system_dev']:.3f} (unverified only: {cv['cv_auroc_unverified']:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="pb_dev", choices=["pb_dev", "pb_test", "ineq_dev", "ineq_test", "value_dev", "value_test",
                                                              "trig_dev", "trig_test", "cond_dev", "cond_test", "matrix_dev",
                                                              "matrix_test", "identity_dev", "identity_test", "teacher_dev",
                                                              "teacher_test", "ai_dev", "ai_test", "school_dev",
                                                              "school_test"])
    parser.add_argument("--freeze", metavar="TAG", help="write a frozen, never-overwritten result file")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    if not split_path(args.split).exists():
        hint = " (labels are collected with `python -m experiments.teacher`, see docs/teacher_study.md)" if args.split.startswith(("teacher", "ai_")) else ""
        raise SystemExit(f"{split_path(args.split)} does not exist{hint}")
    res = evaluate(args.split, args.n_boot)
    print_summary(res)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = {"pb": "processbench", "ineq": "inequality", "value": "value", "trig": "trig", "cond": "conditions", "matrix": "matrix",
              "identity": "identity", "teacher": "teacher", "ai": "ai_labels", "school": "school"}[args.split.split("_")[0]]
    (RESULTS_DIR / f"{prefix}_{args.split}.json").write_text(json.dumps(res, indent=1) + "\n")
    if args.freeze:
        path = RESULTS_DIR / f"{prefix}_{args.split}_{args.freeze}.json"
        if path.exists():
            raise SystemExit(f"{path.name} already exists; frozen results are never overwritten")
        path.write_text(json.dumps(res, indent=1) + "\n")
        print(f"frozen -> {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
