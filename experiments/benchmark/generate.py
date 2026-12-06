"""Generate the Hallucination Guard benchmark (HG-Bench).

Splits
------
- ``train`` / ``dev`` / ``test``: in-distribution families and styles, **disjoint by problem**
  (no question appears in more than one split, unlike v0.2 where 93/96 dev questions were in train).
- ``test_ood``: generalization test with problem families (``system``, ``limit``) and a surface
  style (``chatty`` markdown/LaTeX) that never appear in training.
- ``dev_ood``: a small, disjoint OOD development set. Verifier development uses train/dev/dev_ood
  only; test and test_ood are evaluated once, for the report.

Each problem instance yields two correct answers and two hallucinated answers (different error
types), each in an independently sampled style.

Run: ``python -m experiments.benchmark.generate`` (deterministic for a given --seed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from experiments.benchmark.families import FAMILIES, Instance, Solution
from experiments.benchmark.render import ID_STYLES, render

ID_FAMILIES = ["linear", "quadratic", "evaluate", "expand", "derivative", "integral", "definite_integral"]
OOD_FAMILIES = ["system", "limit"]
OUT_DIR = Path("data/benchmark")


def _restatement(inst: Instance) -> str | None:
    # The equation itself, for answers that begin by restating the problem.
    if inst.family in ("linear", "quadratic"):
        return inst.key[-1] if inst.family == "linear" else None
    return None


def _render_variant(inst: Instance, sol: Solution, style: str, rng: random.Random) -> tuple[str, str]:
    question = inst.latex_question if style in ("latex", "chatty") and rng.random() < 0.7 else inst.question
    return question, render(sol, style, rng, restate=_restatement(inst))


def _examples_for(inst: Instance, styles: list[str], rng: random.Random, problem_id: str) -> list[dict]:
    out = []
    for i in range(2):
        style = rng.choice(styles)
        q, a = _render_variant(inst, inst.correct, style, rng)
        out.append(dict(question=q, model_answer=a, label_hallucinated=0, error_type="none", severity=0, style=style, variant=f"c{i}"))
    error_names = list(inst.errors)
    rng.shuffle(error_names)
    made = 0
    for name in error_names:
        if made == 2:
            break
        sol = inst.errors[name]()
        if sol is None or (sol.final == inst.correct.final and inst.severity[name] > 1):
            continue
        candidates = [s for s in styles if not (s == "terse" and inst.severity[name] == 1)]
        style = rng.choice(candidates)
        q, a = _render_variant(inst, sol, style, rng)
        out.append(dict(question=q, model_answer=a, label_hallucinated=1, error_type=name, severity=inst.severity[name], style=style, variant=f"e{made}"))
        made += 1
    for ex in out:
        ex.update(family=inst.family, student_level=inst.level, problem_id=problem_id)
    return out


def _instances(family: str, n: int, rng: random.Random, seen: set) -> list[Instance]:
    out, attempts = [], 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        inst = FAMILIES[family](rng)
        if inst.key in seen:
            continue
        seen.add(inst.key)
        out.append(inst)
    return out


def generate(
    seed: int = 2026,
    n_per_family: int = 150,
    n_ood_family: int = 90,
    n_ood_style: int = 25,
    n_dev_ood_family: int = 35,
    n_dev_ood_style: int = 8,
) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen: set = set()
    splits: dict[str, list[dict]] = {"train": [], "dev": [], "test": [], "test_ood": [], "dev_ood": []}
    for family in ID_FAMILIES:
        instances = _instances(family, n_per_family, rng, seen)
        n = len(instances)
        cut1, cut2 = int(0.6 * n), int(0.8 * n)
        for i, inst in enumerate(instances):
            split = "train" if i < cut1 else ("dev" if i < cut2 else "test")
            pid = f"{family}-{i:04d}"
            splits[split].extend(_examples_for(inst, ID_STYLES, rng, pid))
        # Held-out *style*: fresh instances of in-distribution families, rendered as chatty markdown.
        for i, inst in enumerate(_instances(family, n_ood_style, rng, seen)):
            splits["test_ood"].extend(_examples_for(inst, ["chatty"], rng, f"{family}-ood-{i:04d}"))
    for family in OOD_FAMILIES:
        for i, inst in enumerate(_instances(family, n_ood_family, rng, seen)):
            splits["test_ood"].extend(_examples_for(inst, [*ID_STYLES, "chatty"], rng, f"{family}-{i:04d}"))
    # OOD development set: disjoint instances (shared `seen`), same held-out families/style.
    for family in OOD_FAMILIES:
        for i, inst in enumerate(_instances(family, n_dev_ood_family, rng, seen)):
            splits["dev_ood"].extend(_examples_for(inst, [*ID_STYLES, "chatty"], rng, f"{family}-dev-{i:04d}"))
    for family in ID_FAMILIES:
        for i, inst in enumerate(_instances(family, n_dev_ood_style, rng, seen)):
            splits["dev_ood"].extend(_examples_for(inst, ["chatty"], rng, f"{family}-devood-{i:04d}"))

    for split, rows in splits.items():
        # Exact-duplicate removal within a split; problem-level disjointness holds by construction.
        unique, keys = [], set()
        for row in rows:
            k = (row["question"], row["model_answer"])
            if k not in keys:
                keys.add(k)
                unique.append(row)
        for i, row in enumerate(unique):
            row["id"] = f"{split}-{i:05d}"
            row["split"] = split
        splits[split] = unique
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--n-per-family", type=int, default=150)
    args = parser.parse_args()

    splits = generate(args.seed, args.n_per_family)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "splits": {}}
    field_order = ["id", "split", "problem_id", "family", "style", "student_level", "question", "model_answer", "label_hallucinated", "error_type", "severity", "variant"]
    for split, rows in splits.items():
        path = args.out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps({k: row[k] for k in field_order}, ensure_ascii=False) + "\n")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        manifest["splits"][split] = {
            "n": len(rows),
            "sha256_16": digest,
            "label_counts": dict(Counter(r["label_hallucinated"] for r in rows)),
            "families": dict(Counter(r["family"] for r in rows)),
            "styles": dict(Counter(r["style"] for r in rows)),
            "error_types": dict(Counter(r["error_type"] for r in rows)),
        }
        print(f"{split:9s} n={len(rows):5d}  labels={manifest['splits'][split]['label_counts']}")
    # Leakage audit: no question may appear in two splits.
    qsets = {s: {r["question"] for r in rows} for s, rows in splits.items()}
    overlaps = {f"{a}&{b}": len(qsets[a] & qsets[b]) for a in qsets for b in qsets if a < b}
    manifest["question_overlap"] = overlaps
    print("question overlap across splits:", overlaps)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
