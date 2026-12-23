"""Streaming verification, measured: replay each answer as if it were being written and record when the
first alert fires (``backend/app/core/streaming.py``).

Every answer is fed in growing prefixes, one per step boundary (the checked part of a partial answer
changes only there, so this is equivalent to feeding it character by character). For each answer we
record the first alert and the first *confirmed* alert (one that a later complete step has not
withdrawn), how much of the answer had been written at that point, and the verdict of the full
analysis on the finished answer.

Metrics, per split:

- ``early_catch``: share of hallucinated answers with a confirmed alert before the answer is finished;
- ``final_catch``: share of hallucinated answers whose finished verdict is ``incorrect`` or
  ``flawed_reasoning`` (the non-streaming result, for comparison);
- ``seen_at_alert``: median share of the answer's characters written when the confirmed alert fired;
- ``false_alert``: share of correct answers (by label) with a confirmed alert;
- ``alert_agrees``: share of confirmed alerts whose finished answer is also judged an error;
- the same three for the unconfirmed rule (``*_any``), to justify waiting for confirmation.

Run: ``python -m experiments.streaming_eval --split dev`` (several ``--split`` allowed). Test splits
are scored once per release with ``--freeze vX.Y.Z``, aggregate only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from backend.app.core.analysis import analyze
from backend.app.core.runner import AnalysisRunner
from backend.app.core.streaming import _BOUNDARY, analyze_partial, complete_prefix
from experiments.featurize import load_rows

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "experiments" / "results"
ERROR_VERDICTS = ("incorrect", "flawed_reasoning")
SPLITS = ["dev", "dev_ood", "challenge", "test", "test_ood", "pb_dev", "pb_test", "ineq_dev", "ineq_test", "value_dev",
          "value_test", "trig_dev", "trig_test", "cond_dev", "cond_test", "matrix_dev", "matrix_test", "identity_dev",
          "identity_test", "teacher_dev", "teacher_test", "ai_dev", "ai_test",
          "school_dev", "school_test"]


def prefixes(answer: str) -> list[str]:
    """The distinct checked prefixes a streamed answer goes through, in order."""
    out: list[str] = []
    for m in _BOUNDARY.finditer(answer):
        p = complete_prefix(answer[: m.end()])
        if p.strip() and (not out or p != out[-1]):
            out.append(p)
    return out


def replay(question: str, answer: str) -> dict:
    first_any = first_confirmed = None
    n = 0
    for p in prefixes(answer):
        n += 1
        pa = analyze_partial(question, p)
        if first_any is None and pa.alerts:
            first_any = len(p)
        if pa.confirmed:
            first_confirmed = len(p)
            break
    full = analyze(question, answer)
    return {"chars": len(answer), "prefixes": n, "first_any": first_any, "first_confirmed": first_confirmed,
            "verdict": full.verdict, "timed_out": False}


def _fallback(question: str, answer: str, reason: str) -> dict:
    return {"chars": len(answer), "prefixes": 0, "first_any": None, "first_confirmed": None, "verdict": "unverified",
            "timed_out": True}


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def metrics(records: list[dict]) -> dict:
    hall = [r for r in records if r["label"] == 1]
    ok = [r for r in records if r["label"] == 0]
    out: dict = {"n": len(records), "n_hallucinated": len(hall), "n_correct": len(ok),
                 "final_catch": _rate(sum(r["verdict"] in ERROR_VERDICTS for r in hall), len(hall)),
                 "timeouts": sum(r["timed_out"] for r in records)}
    for key, suffix in (("first_confirmed", ""), ("first_any", "_any")):
        caught = [r for r in hall if r[key] is not None]
        alerted = [r for r in records if r[key] is not None]
        out["early_catch" + suffix] = _rate(len(caught), len(hall))
        out["seen_at_alert" + suffix] = statistics.median(r[key] / r["chars"] for r in caught) if caught else None
        out["false_alert" + suffix] = _rate(sum(r[key] is not None for r in ok), len(ok))
        out["alert_agrees" + suffix] = _rate(sum(r["verdict"] in ERROR_VERDICTS for r in alerted), len(alerted))
    return out


ITEM_TIMEOUT_S = 60.0
CHUNK_WAVES = 4


def evaluate(split: str, workers: int = 7) -> dict:
    rows = load_rows(split)
    runner = AnalysisRunner("process", workers=workers, timeout_s=ITEM_TIMEOUT_S)
    items = [(r["question"], r["model_answer"]) for r in rows]
    # call_many gives a whole batch one deadline (timeout x waves), so one stuck item in a long split could
    # run for hours; batches of a few waves bound it.
    step = CHUNK_WAVES * workers
    t0 = time.time()
    results: list[dict] = []
    try:
        for i in range(0, len(items), step):
            results += runner.call_many(replay, items[i:i + step], _fallback)
    finally:
        runner.shutdown()
    records = [{**res, "label": int(r["label_hallucinated"]), "family": r.get("family") or r.get("source") or "all"}
               for r, res in zip(rows, results, strict=True)]
    families: dict[str, list[dict]] = {}
    for rec in records:
        families.setdefault(rec["family"], []).append(rec)
    return {"split": split, "seconds": round(time.time() - t0, 1), "overall": metrics(records),
            "subsets": {k: metrics(v) for k, v in sorted(families.items())}}


def _fmt(v) -> str:
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", action="append", choices=SPLITS, required=True)
    parser.add_argument("--freeze", metavar="TAG", help="write a frozen, never-overwritten result file")
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    cols = ["n", "final_catch", "early_catch", "seen_at_alert", "false_alert", "alert_agrees", "early_catch_any",
            "false_alert_any", "alert_agrees_any"]
    for split in args.split:
        res = evaluate(split, args.workers)
        print(f"== {split} ({res['seconds']}s, {res['overall']['timeouts']} timeouts)")
        print(f"{'subset':16}" + "".join(f"{c[:14]:>15}" for c in cols))
        for name, m in [*res["subsets"].items(), ("ALL", res["overall"])]:
            print(f"{name[:16]:16}" + "".join(f"{_fmt(m[c]):>15}" for c in cols))
        (RESULTS / f"streaming_{split}.json").write_text(json.dumps(res, indent=1) + "\n")
        if args.freeze:
            path = RESULTS / f"streaming_{split}_{args.freeze}.json"
            if path.exists():
                raise SystemExit(f"{path.name} already exists; frozen results are never overwritten")
            path.write_text(json.dumps(res, indent=1) + "\n")
            print(f"frozen -> {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
