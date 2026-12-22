"""The LLM judge baseline and the hybrid (experiments/judge.py), with scripted replies."""

import json

import numpy as np
import pytest

from experiments import judge


def test_params_and_parsing():
    p = judge.judge_params("claude-haiku-5-5", " Q? ", ["a", "b"], "low")
    assert "Step 1: a\n\nStep 2: b" in p["messages"][0]["content"] and "temperature" not in p
    ok = json.dumps({"first_wrong_step": 2, "error_probability": 0.9})
    assert judge.parse_reply(ok, 2) == {"step": 1, "p": 0.9}
    assert judge.parse_reply('{"first_wrong_step": 0, "error_probability": 0}', 2) == {"step": -1, "p": 0.0}
    assert judge.parse_reply('{"first_wrong_step": 3, "error_probability": 1}', 1, whole=True) == {"step": 0, "p": 1.0}
    for bad in ["", "no", "[]", ok.replace("2", "3"), ok.replace("0.9", "1.5"), ok.replace("2", "true", 1)]:
        assert judge.parse_reply(bad, 2) is None


def _arrays():
    # wrong & decided, wrong & only the judge sees it, right & judge false alarm, right & verifier says correct
    return {
        "y": np.array([1, 1, 0, 0]), "gold": np.array([0, 2, -1, -1]), "group": np.array(["a", "b", "c", "d"]),
        "v_decided": np.array([True, False, False, True]), "v_caught": np.array([True, False, False, False]),
        "v_step": np.array([0, -1, -1, -1]), "j_ok": np.array([True] * 4),
        "j_step": np.array([-1, 2, 1, 0]), "j_p": np.array([0.2, 0.95, 0.6, 0.7]),
    }


def test_hybrid_trusts_the_verifiers_first():
    res = judge.systems(_arrays(), 0.9)
    assert (res["verifiers"]["blocked_error"], res["verifiers"]["blocked_correct"]) == (0.5, 0.0)
    assert (res["judge"]["blocked_error"], res["judge"]["blocked_correct"]) == (0.5, 1.0)
    assert (res["hybrid"]["blocked_error"], res["hybrid"]["blocked_correct"]) == (1.0, 0.5)
    assert (res["hybrid_strict"]["blocked_error"], res["hybrid_strict"]["blocked_correct"]) == (1.0, 0.0)
    assert res["hybrid"]["step_exact_when_caught"] == 1.0
    assert "hybrid_minus_judge" in judge.bootstrap(_arrays(), 0.9, n_boot=20)


def test_strict_threshold_limits_false_blocks():
    a = _arrays()
    t = judge.strict_threshold(a)
    assert t == 0.95 and judge.systems(a, t)["judge_strict"]["blocked_correct"] == 0
    a["j_p"] = np.array([0.2, 0.5, 0.6, 0.7])
    assert judge.systems(a, judge.strict_threshold(a))["judge_strict"]["blocked_error"] == 0


def test_collect_resumes_and_marks_unusable(tmp_path):
    rows = [{"id": f"x-{i}", "question": "q", "steps": ["s"]} for i in range(3)]
    sent = []

    def run(requests, purpose):
        sent.append(sorted(requests))
        good = json.dumps({"first_wrong_step": 1, "error_probability": 0.8})
        return {k: {"text": good if k != "x-1" else "", "stop_reason": "end_turn", "output_tokens": 5}
                for k in requests if len(sent) > 1 or k != "x-2"}  # x-2 errors the first time

    cache = judge.JudgeCache("pb_dev", "m", "low", tmp_path)
    judge.collect(rows, cache, "m", "low", run)
    assert cache.records["x-0"]["step"] == 0 and cache.records["x-1"]["p"] is None and "x-2" not in cache.records
    again = judge.JudgeCache("pb_dev", "m", "low", tmp_path)
    judge.collect(rows, again, "m", "low", run)
    assert sent[1] == ["x-2"] and len(again.records) == 3


@pytest.mark.parametrize("split", ["pb_test", "gen_test"])
def test_test_split_needs_freeze(split):
    with pytest.raises(SystemExit):
        judge.main(["--split", split])


def test_generated_sample():
    rows, _ = judge.load_split("gen_dev")
    assert len(rows) == 240 == len({r["id"] for r in rows}) and rows == judge.load_split("gen_dev")[0]
    assert {r["family"] for r in rows} == set(judge.GENERATED)
    assert all(r["first_error_step"] == (0 if r["label_hallucinated"] else -1) for r in rows)
    assert all(r["source_split"].endswith("_dev") for r in rows)
