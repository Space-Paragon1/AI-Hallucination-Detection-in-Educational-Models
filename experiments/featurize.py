"""Run the verification pipeline over benchmark splits and cache the results.

The cache key includes a hash of the verifier source code, so results are recomputed
automatically whenever the symbolic layer changes.

Run: ``python -m experiments.featurize [--splits train dev test test_ood challenge]``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from backend.app.core.runner import AnalysisRunner

REPO = Path(__file__).resolve().parents[1]
DATA_DIRS = {
    "challenge": REPO / "data" / "challenge",
    # ProcessBench (real LLM solutions, expert labels); created by `python -m experiments.external.processbench`
    "pb_dev": REPO / "data" / "external",
    "pb_test": REPO / "data" / "external",
}
BENCH_DIR = REPO / "data" / "benchmark"
CACHE_DIR = REPO / "experiments" / "cache"
HG_SPLITS = ["train", "dev", "dev_ood", "test", "test_ood", "challenge"]
# ProcessBench (downloaded by `make processbench`, not committed) is featurized by eval_processbench.
SPLITS = [*HG_SPLITS, "pb_dev", "pb_test"]
_SOURCE_GLOBS = ["backend/app/symbolic/*.py", "backend/app/verifiers/*.py", "backend/app/features/*.py", "backend/app/core/analysis.py"]


def code_version() -> str:
    h = hashlib.sha256()
    for pattern in _SOURCE_GLOBS:
        for path in sorted(REPO.glob(pattern)):
            h.update(path.read_bytes())
    return h.hexdigest()[:12]


def split_path(split: str) -> Path:
    if split in DATA_DIRS:
        return DATA_DIRS[split] / f"{split}.jsonl"
    return BENCH_DIR / f"{split}.jsonl"


def load_rows(split: str) -> list[dict]:
    with split_path(split).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def featurize(split: str, workers: int = 7, timeout_s: float = 10.0, force: bool = False) -> list[dict]:
    version = code_version()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{split}.{version}.jsonl"
    rows = load_rows(split)
    if cache_path.exists() and not force:
        with cache_path.open(encoding="utf-8") as f:
            cached = [json.loads(line) for line in f]
        if len(cached) == len(rows) and all(c["id"] == r["id"] for c, r in zip(cached, rows, strict=True)):
            return cached

    runner = AnalysisRunner("process", workers=workers, timeout_s=timeout_s)
    runner.start()
    out: list[dict] = []
    failures = 0
    started = time.perf_counter()
    try:
        batch = workers * 25
        for i in range(0, len(rows), batch):
            chunk = rows[i : i + batch]
            analyses = runner.run_many([(r["question"], r["model_answer"]) for r in chunk])
            for row, analysis in zip(chunk, analyses, strict=True):
                failed = analysis.problem_summary.startswith("verification ")
                failures += failed
                out.append(
                    {
                        "id": row["id"],
                        "label": int(row["label_hallucinated"]),
                        "family": row.get("family", "unknown"),
                        "style": row.get("style", "unknown"),
                        "error_type": row.get("error_type", "unknown"),
                        "severity": int(row.get("severity", 0)),
                        "problem_kind": analysis.problem_kind,
                        "verdict": analysis.verdict,
                        "final_status": analysis.final_status,
                        "features": analysis.features,
                        "latency_ms": round(sum(analysis.timings_ms.values()), 3),
                        "messages": [f"{c.name}:{c.status}:{c.message}" for c in analysis.checks if c.status in ("fail", "warn", "inconclusive")][:4],
                        "fail_steps": [s.text for s in analysis.steps if s.status == "fail"],
                        "timed_out": failed,
                        "claimed": analysis.claimed,
                    }
                )
    finally:
        runner.shutdown()
    elapsed = time.perf_counter() - started
    print(f"  {split}: {len(out)} examples in {elapsed:.1f}s ({runner.restarts} worker restarts, {failures} timeouts/crashes)")
    # A run in which most examples failed means the workers themselves are broken. Isolated timeouts are
    # expected on real model output; they are cached (flagged ``timed_out``) only if they stay rare, since
    # whether an example times out depends on the machine as well as the code.
    if failures > len(out) // 2:
        raise RuntimeError(f"{split}: {failures}/{len(out)} analyses failed; verification workers are not running correctly")
    if failures > max(2, len(out) // 100):
        print(f"  {split}: not cached because {failures} analyses timed out or crashed (more than 1%)")
        return out
    for old in CACHE_DIR.glob(f"{split}.*.jsonl"):
        old.unlink()
    with cache_path.open("w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="*", default=HG_SPLITS, choices=SPLITS)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(f"verifier code version {code_version()}")
    for split in args.splits:
        if not split_path(split).exists():
            print(f"  {split}: missing, skipped")
            continue
        featurize(split, workers=args.workers, force=args.force)


if __name__ == "__main__":
    main()
