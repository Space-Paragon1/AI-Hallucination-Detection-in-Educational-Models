"""Turn teachers' label files into agreement figures and the teacher-labelled dev/test splits.

A label is one of ``correct``, ``wrong_answer`` (the final answer is wrong), ``flawed_reasoning`` (the
final answer is right but a step is wrong) or ``unsure``, plus the first wrong step for the two error
labels. An answer gets a gold label when its (non-``unsure``) labels agree, label and first wrong step:
all of them with two annotators, a strict majority with three or more. Every other answer goes to an
adjudication queue; a label file in ``data/teacher/adjudicated/`` settles it.

Gold answers are split by problem, 30% dev and 70% test, by a hash, so an answer never changes split as
more labels arrive and two answers to the same problem never straddle the split. The rows have the
ProcessBench format, so ``eval_processbench`` and ``streaming_eval`` run on them unchanged.

Labels given by AI models are a separate set (``build(ai=True)``): they live in ``data/teacher/ai/``, carry
annotator codes starting with ``ai-`` and give the splits ``ai_dev`` and ``ai_test``. Each build ignores the
other kind of label, so a model's label can never count as a teacher's.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.teacher import pool as _pool
from experiments.teacher.agreement import krippendorff_alpha, pairwise, percent_agreement
from experiments.teacher.pool import _read_jsonl, load_pool

LABELS = ("correct", "wrong_answer", "flawed_reasoning", "unsure")
ERROR_LABELS = ("wrong_answer", "flawed_reasoning")
DEV_SHARE = 30  # percent
SPLIT_SALT = "hg-teacher-split-v1"
AI_PREFIX = "ai-"  # annotator codes of AI labellers


def split_of(problem_id: str) -> str:
    bucket = int(hashlib.sha256(f"{SPLIT_SALT}:{problem_id}".encode()).hexdigest(), 16) % 100
    return "teacher_dev" if bucket < DEV_SHARE else "teacher_test"


def _valid(rec: dict) -> bool:
    if not isinstance(rec.get("id"), str) or not isinstance(rec.get("annotator"), str) or rec.get("label") not in LABELS:
        return False
    step = rec.get("first_error_step")
    if rec["label"] in ERROR_LABELS:
        return isinstance(step, int) and not isinstance(step, bool) and step >= 0
    return step is None


def load_labels(label_dir: Path) -> tuple[dict[str, dict[str, dict]], int]:
    """item -> annotator -> label record (the latest by ``ts`` when a teacher relabelled); and #invalid."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    invalid = 0
    for path in sorted(label_dir.glob("*.jsonl")) if label_dir.exists() else []:
        for rec in _read_jsonl(path):
            if not _valid(rec):
                invalid += 1
                continue
            prev = out[rec["id"]].get(rec["annotator"])
            if prev is None or str(rec.get("ts", "")) >= str(prev.get("ts", "")):
                out[rec["id"]][rec["annotator"]] = rec
    return out, invalid


def _key(rec: dict) -> tuple[str, int | None]:
    return rec["label"], rec.get("first_error_step")


def resolve(labels: dict[str, dict], min_annotators: int = 2) -> tuple[str, tuple[str, int | None] | None, str]:
    """('gold', key, how) | ('queue', None, why) | ('waiting', None, why) for one item's labels."""
    votes = [_key(r) for r in labels.values() if r["label"] != "unsure"]
    if len(votes) < min_annotators:
        unsure = sum(r["label"] == "unsure" for r in labels.values())
        if unsure and len(labels) >= min_annotators:
            return "queue", None, "unsure"
        return "waiting", None, f"{len(votes)} of {min_annotators} labels"
    top, count = Counter(votes).most_common(1)[0]
    if count == len(votes):
        return "gold", top, "unanimous"
    if len(votes) >= 3 and count * 2 > len(votes):
        return "gold", top, "majority"
    same_label = len({v[0] for v in votes}) == 1
    return "queue", None, "step" if same_label else "label"


def gold_row(item: dict, key: tuple[str, int | None], n_annotators: int, how: str, ai: bool = False) -> dict:
    label, step = key
    kind = "ai" if ai else "teacher"
    split = split_of(item["problem_id"]).replace("teacher", kind)
    return {
        "id": f"{kind}-{item['id']}",
        "split": split,
        "problem_id": item["problem_id"],
        "family": item.get("source") or "unknown",
        "style": item.get("source") or "unknown",
        "question": item["question"],
        "model_answer": item["model_answer"],
        "steps": item["steps"],
        "label_hallucinated": int(label != "correct"),
        "first_error_step": -1 if label == "correct" else step,
        "final_answer_correct": label != "wrong_answer",
        "error_type": label,
        "severity": None,
        "student_level": item.get("student_level"),
        "topic": item.get("topic"),
        "n_annotators": n_annotators,
        "resolved_by": how,
    }


def agreement_report(labels: dict[str, dict[str, dict]]) -> dict:
    """Aggregate agreement only: annotators appear as A1, A2, ... and no text is included."""
    codes = {a: f"A{i + 1}" for i, a in enumerate(sorted({a for item in labels.values() for a in item}))}
    multi = {i: {a: r for a, r in item.items() if r["label"] != "unsure"} for i, item in labels.items()}
    multi = {i: item for i, item in multi.items() if len(item) >= 2}

    def units(fn):
        return [[fn(r) for r in item.values()] for item in multi.values()]

    binary = units(lambda r: r["label"] != "correct")
    three = units(lambda r: r["label"])
    by_annotator: dict[str, dict[str, object]] = defaultdict(dict)
    for i, item in multi.items():
        for a, r in item.items():
            by_annotator[codes[a]][i] = r["label"] != "correct"
    step_pairs = [(p["first_error_step"], q["first_error_step"]) for item in multi.values()
                  for p, q in _pairs([r for r in item.values() if r["label"] in ERROR_LABELS])]
    return {
        "annotators": len(codes),
        "labels": sum(len(item) for item in labels.values()),
        "labels_per_annotator": {codes[a]: n for a, n in sorted(Counter(a for item in labels.values() for a in item).items())},
        "unsure": sum(r["label"] == "unsure" for item in labels.values() for r in item.values()),
        "items_with_2plus_labels": len(multi),
        "wrong_vs_right": {"alpha": krippendorff_alpha(binary), "agreement": percent_agreement(binary),
                           "pairs": [{"pair": list(p["pair"]), "n": p["n"], "agreement": p["agreement"], "kappa": p["kappa"]}
                                     for p in pairwise(by_annotator)]},
        "three_way": {"alpha": krippendorff_alpha(three), "agreement": percent_agreement(three)},
        "first_wrong_step": {"pairs": len(step_pairs),
                             "exact": sum(p == q for p, q in step_pairs) / len(step_pairs) if step_pairs else None,
                             "within_one": sum(abs(p - q) <= 1 for p, q in step_pairs) / len(step_pairs) if step_pairs else None},
    }


def _pairs(items: list) -> list[tuple]:
    return [(items[i], items[j]) for i in range(len(items)) for j in range(i + 1, len(items))]


def _of_kind(labels: dict[str, dict[str, dict]], ai: bool) -> tuple[dict[str, dict[str, dict]], int]:
    """Only the labels given by AI models (``ai``) or only those given by people; and how many were left out."""
    kept: dict[str, dict[str, dict]] = {}
    dropped = 0
    for item_id, item in labels.items():
        same = {a: r for a, r in item.items() if a.lower().startswith(AI_PREFIX) == ai}
        dropped += len(item) - len(same)
        if same:
            kept[item_id] = same
    return kept, dropped


def build(teacher_dir: Path | None = None, min_annotators: int = 2, ai: bool = False) -> dict:
    teacher_dir = teacher_dir or _pool.TEACHER_DIR
    pool = {r["id"]: r for r in load_pool(teacher_dir / "pool.jsonl")}
    out_dir = teacher_dir / "ai" if ai else teacher_dir
    labels, invalid = load_labels(out_dir / "labels")
    adjudicated, invalid_adj = load_labels(out_dir / "adjudicated")
    labels, other = _of_kind(labels, ai)
    adjudicated, other_adj = _of_kind(adjudicated, ai)
    unknown = sorted(i for i in set(labels) | set(adjudicated) if i not in pool)
    kind = "ai" if ai else "teacher"
    rows: dict[str, list[dict]] = {f"{kind}_dev": [], f"{kind}_test": []}
    queue, waiting, how_counts = [], 0, Counter()
    for item_id, item in pool.items():
        if item_id in adjudicated:
            latest = max(adjudicated[item_id].values(), key=lambda r: str(r.get("ts", "")))
            if latest["label"] != "unsure":
                row = gold_row(item, _key(latest), len(labels.get(item_id, {})), "adjudicated", ai)
                rows[row["split"]].append(row)
                how_counts["adjudicated"] += 1
                continue
        if item_id not in labels:
            waiting += 1
            continue
        status, key, how = resolve(labels[item_id], min_annotators)
        if status == "gold":
            row = gold_row(item, key, len(labels[item_id]), how, ai)
            rows[row["split"]].append(row)
            how_counts[how] += 1
        elif status == "queue":
            queue.append({"id": item_id, "why": how, "question": item["question"], "steps": item["steps"],
                          "labels": [{"annotator": a, "label": r["label"], "first_error_step": r.get("first_error_step"),
                                      "note": r.get("note")} for a, r in sorted(labels[item_id].items())]})
        else:
            waiting += 1
    for split, items in rows.items():
        items.sort(key=lambda r: r["id"])
        _write_jsonl(out_dir / f"{split}.jsonl", items)
    _write_jsonl(out_dir / "adjudication_queue.jsonl", queue)
    gold = [r for items in rows.values() for r in items]
    return {
        "labelled_by": "AI models" if ai else "people",
        "pool": len(pool),
        "labelled_items": sum(1 for i in labels if i in pool),
        "invalid_label_lines": invalid + invalid_adj,
        "labels_for_unknown_items": len(unknown),
        "labels_of_the_other_kind_ignored": other + other_adj,
        "gold": {split: len(items) for split, items in rows.items()},
        "gold_resolved_by": dict(how_counts),
        "gold_wrong_share": (sum(r["label_hallucinated"] for r in gold) / len(gold)) if gold else None,
        "gold_by_label": dict(Counter(r["error_type"] for r in gold)),
        "adjudication_queue": len(queue),
        "adjudication_reasons": dict(Counter(q["why"] for q in queue)),
        "waiting_for_labels": waiting,
        "agreement": agreement_report({i: item for i, item in labels.items() if i in pool}),
        "min_annotators": min_annotators,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
