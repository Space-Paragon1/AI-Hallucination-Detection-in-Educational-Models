"""Benchmark integrity and a regression gate on the development data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.core.analysis import analyze
from experiments.benchmark.generate import generate

DATA = Path(__file__).resolve().parents[1] / "data"


def _small(seed):
    return generate(seed=seed, n_per_family=6, n_ood_family=4, n_ood_style=2, n_dev_ood_family=2, n_dev_ood_style=1)


def test_generator_is_deterministic_and_problem_disjoint():
    a, b = _small(7), _small(7)
    assert a == b
    questions = {split: {r["question"] for r in rows} for split, rows in a.items()}
    splits = list(questions)
    for i, s in enumerate(splits):
        for t in splits[i + 1 :]:
            assert not questions[s] & questions[t], (s, t)
    for rows in a.values():
        assert {r["label_hallucinated"] for r in rows} <= {0, 1}


def test_ood_families_never_in_training():
    rows = _small(11)
    assert not {r["family"] for r in rows["train"]} & {"system", "limit"}
    assert {"chatty"} - {r["style"] for r in rows["test_ood"]} == set()
    assert "chatty" not in {r["style"] for r in rows["train"]}


def _load(path: Path, every: int = 1) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for i, line in enumerate(f) if i % every == 0]


def _agrees(row, verdict):
    return verdict == "correct" if row["label_hallucinated"] == 0 else verdict in ("incorrect", "flawed_reasoning")


@pytest.mark.skipif(not (DATA / "benchmark" / "dev.jsonl").exists(), reason="benchmark not generated")
def test_regression_gate_dev():
    rows = _load(DATA / "benchmark" / "dev.jsonl", every=4) + _load(DATA / "benchmark" / "dev_ood.jsonl", every=4)
    misses = [r["id"] for r in rows if not _agrees(r, analyze(r["question"], r["model_answer"]).verdict)]
    assert len(misses) <= 0.01 * len(rows), misses[:10]


@pytest.mark.skipif(not (DATA / "challenge" / "challenge.jsonl").exists(), reason="challenge set missing")
def test_challenge_never_blocks_correct_answers():
    for row in _load(DATA / "challenge" / "challenge.jsonl"):
        verdict = analyze(row["question"], row["model_answer"]).verdict
        if row["label_hallucinated"] == 0:
            assert verdict in ("correct", "unverified"), (row["id"], verdict)
