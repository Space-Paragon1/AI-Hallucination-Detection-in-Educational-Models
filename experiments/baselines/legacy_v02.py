"""Baseline: the v0.2 system (commit 7bc0add), reproduced from git history.

The v0.2 code is exported with ``git archive`` into ``experiments/cache/legacy_v02/``, its own
pipeline is run (merge its datasets, then train with its own script, as ``run_all.sh`` did),
and its ``/score`` logic, ``max(ML risk, heuristic risk)``, is applied to our splits in a
subprocess. Nothing from v1 is imported into that process.

The v0.2 parser evaluates input with ``sympy.parse_expr`` (unsafe for untrusted text). That is
acceptable here only because the inputs are our own benchmark files; every example also runs
under a 5-second alarm because v0.2 had no timeouts.

Run: ``python -m experiments.baselines.legacy_v02 --splits test test_ood challenge``
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from experiments.featurize import CACHE_DIR, REPO, split_path

COMMIT = "7bc0add"
WORKDIR = CACHE_DIR / "legacy_v02"

_DRIVER = r'''
import json, signal, sys
sys.path.insert(0, ".")
from backend.app.core.scoring import build_features, heuristic_risk
from backend.app.core.model_store import load_artifacts

model, vec = load_artifacts()
STRING_FIELDS = {"eq_note", "step_note", "calc_note", "calc_kind"}


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


signal.signal(signal.SIGALRM, _alarm)
with open(sys.argv[1], encoding="utf-8") as f, open(sys.argv[2], "w", encoding="utf-8") as out:
    for line in f:
        row = json.loads(line)
        status = "ok"
        try:
            signal.alarm(5)
            feats = build_features(row["question"], row["model_answer"], student_level=row.get("student_level"))
            risk = heuristic_risk(feats, student_level=row.get("student_level"))
            if model is not None and vec is not None:
                X = vec.transform([{k: v for k, v in feats.items() if k not in STRING_FIELDS}])
                risk = max(float(model.predict_proba(X)[0, 1]), risk)
        except Timeout:
            risk, status = 0.5, "timeout"
        except Exception as exc:
            risk, status = 0.5, "error:" + type(exc).__name__
        finally:
            signal.alarm(0)
        out.write(json.dumps({"id": row["id"], "risk": float(risk), "status": status}) + "\n")
'''


def _run(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")


def prepare() -> Path:
    """Export v0.2 and train its model with its own pipeline (cached)."""
    marker = WORKDIR / ".trained"
    if marker.exists():
        return WORKDIR
    WORKDIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar") as tmp:
        _run(["git", "archive", "--format=tar", "-o", tmp.name, COMMIT, "backend", "experiments"], REPO)
        with tarfile.open(tmp.name) as tar:
            tar.extractall(WORKDIR, filter="data")
    _run([sys.executable, "experiments/merge_datasets.py"], WORKDIR)
    _run([sys.executable, "experiments/train.py"], WORKDIR)
    (WORKDIR / "score_driver.py").write_text(_DRIVER, encoding="utf-8")
    marker.write_text(COMMIT)
    return WORKDIR


def score_split(split: str) -> dict[str, dict]:
    workdir = prepare()
    out_path = WORKDIR / f"scores.{split}.jsonl"
    src = split_path(split)
    if not out_path.exists() or out_path.stat().st_mtime < src.stat().st_mtime:
        _run([sys.executable, "score_driver.py", str(src), str(out_path)], workdir)
    with out_path.open(encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="*", default=["test", "test_ood", "challenge"])
    args = parser.parse_args()
    for split in args.splits:
        scores = score_split(split)
        statuses: dict[str, int] = {}
        for r in scores.values():
            statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        print(f"  {split}: {len(scores)} scored {statuses}")


if __name__ == "__main__":
    main()
