"""ProcessBench: real LLM solutions with expert step-level labels.

Zheng et al. (2024), *ProcessBench: Identifying Process Errors in Mathematical Reasoning*
(https://huggingface.co/datasets/Qwen/ProcessBench, Apache-2.0). 3,400 solutions written by 12 open
models (Llama 3/3.1, Qwen2/2.5) to GSM8K, MATH, OlympiadBench and Omni-MATH problems. Human experts
labelled each with the index of its earliest erroneous step, or -1 if every step is correct.

This module downloads a pinned revision, verifies its hashes and converts it to the HG-Bench record
format, split by problem:

    pb_dev   30% of problems: error analysis and verifier development
    pb_test  70% of problems: held out; evaluated in aggregate only, never inspected per example

A solution is labelled hallucinated if it has any erroneous step (``label != -1``), which matches
HG-Bench's definition (wrong result or invalid step).

Run: ``python -m experiments.external.processbench``
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REVISION = "3bdcd5371ed567559a78f559c01c13a6deee7604"
URL = "https://huggingface.co/datasets/Qwen/ProcessBench/resolve/{rev}/{name}"
SUBSETS = {
    "gsm8k": "fb1c59dfd1e83e1c",
    "math": "60cb0d7a69cbec98",
    "olympiadbench": "e9d801c9f3c03f94",
    "omnimath": "e8d7cf4512c82168",
}
RAW_DIR = REPO / "data" / "external" / "processbench"
OUT_DIR = REPO / "data" / "external"
DEV_SHARE = 0.3


def _sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def download(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for subset, expected in SUBSETS.items():
        path = RAW_DIR / f"{subset}.json"
        if force or not path.exists() or _sha16(path) != expected:
            url = URL.format(rev=REVISION, name=f"{subset}.json")
            with urllib.request.urlopen(url, timeout=60) as resp:
                path.write_bytes(resp.read())
        got = _sha16(path)
        if got != expected:
            raise RuntimeError(f"{path.name}: sha256 {got} != pinned {expected}")


def problem_id(problem: str) -> str:
    return hashlib.sha256(" ".join(problem.split()).encode()).hexdigest()[:12]


def split_of(pid: str) -> str:
    return "pb_dev" if int(pid, 16) % 1000 < DEV_SHARE * 1000 else "pb_test"


def convert() -> dict[str, int]:
    out: dict[str, list[dict]] = {"pb_dev": [], "pb_test": []}
    for subset in SUBSETS:
        for row in json.loads((RAW_DIR / f"{subset}.json").read_text(encoding="utf-8")):
            pid = problem_id(row["problem"])
            label = int(row["label"])
            hallucinated = label != -1
            final_ok = bool(row["final_answer_correct"])
            split = split_of(pid)
            out[split].append(
                {
                    "id": row["id"],
                    "split": split,
                    "problem_id": pid,
                    "family": subset,
                    "style": row["generator"],
                    "question": row["problem"],
                    "model_answer": "\n\n".join(s.strip() for s in row["steps"]),
                    "steps": row["steps"],
                    "label_hallucinated": int(hallucinated),
                    "first_error_step": label,
                    "final_answer_correct": final_ok,
                    "error_type": "none" if not hallucinated else ("process_error_correct_final" if final_ok else "wrong_final"),
                    "severity": 0 if not hallucinated else (1 if final_ok else 3),
                    "student_level": None,
                }
            )
    counts = {}
    for split, rows in out.items():
        rows.sort(key=lambda r: r["id"])
        with (OUT_DIR / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[split] = len(rows)
    return counts


def main() -> None:
    download()
    counts = convert()
    print(f"ProcessBench @ {REVISION[:12]}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
