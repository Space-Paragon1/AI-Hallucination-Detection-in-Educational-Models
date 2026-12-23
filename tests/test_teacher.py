"""Teacher-labelled real tutor answers (roadmap phase 12): pool, batches, agreement, gold splits."""

from __future__ import annotations

import json
import sys

import pytest

from experiments import featurize
from experiments.external import eval_processbench
from experiments.retrain_from_feedback import load_teacher_dev
from experiments.teacher import __main__ as cli
from experiments.teacher import gold, pool
from experiments.teacher.agreement import (
    cohen_kappa,
    krippendorff_alpha,
    pairwise,
    percent_agreement,
)

# --- pool ------------------------------------------------------------------------------------------


def test_scrub_removes_contact_details_and_listed_names_but_not_math():
    text = "Ask jane.doe@school.org or call 555-123-4567, see https://x.io/a. Maria: 3.14159265 * 1234567890 = ?"
    out = pool.scrub(text, redact=["maria"])
    assert "[email]" in out and "[phone]" in out and "[link]" in out and "[name]:" in out
    assert "3.14159265 * 1234567890" in out
    assert "Mariana" in pool.scrub("Mariana", redact=["Maria"])


def test_label_steps_paragraphs_or_lines():
    assert pool.label_steps("a = 1\nb = 2\n\n") == ["a = 1", "b = 2"]
    assert pool.label_steps("First,\nstill first\n\n  \nSecond") == ["First,\nstill first", "Second"]
    assert pool.label_steps("   ") == []


def test_records_from_aliases_skips_and_ids():
    rows = [{"problem": "Solve x+1=2", "response": "x = 1", "model": "m1", "grade": "Algebra I", "id": 7},
            {"question": "Solve x+1=2", "answer": "x = 1"},
            {"question": "no answer"}]
    recs, skipped = pool.records_from(rows, "import")
    assert skipped == 1
    assert recs[0]["source"] == "m1" and recs[0]["student_level"] == "Algebra I" and recs[0]["source_id"] == "7"
    assert recs[1]["source"] == "import"
    assert recs[0]["id"] == recs[1]["id"] and recs[0]["problem_id"] == pool.problem_id("solve   X+1=2")


def test_add_to_pool_deduplicates(tmp_path):
    path = tmp_path / "pool.jsonl"
    a = pool.make_record("Q1", "x = 1", source="s")
    b = pool.make_record("Q2", "x = 2", source="s")
    assert pool.add_to_pool([a, a], path) == 1
    assert pool.add_to_pool([a, b], path) == 1
    assert [r["id"] for r in pool.load_pool(path)] == [a["id"], b["id"]]


def test_read_records_formats(tmp_path):
    (tmp_path / "a.csv").write_text("question,answer\nQ,\"x = 1\ny = 2\"\n")
    (tmp_path / "b.json").write_text(json.dumps([{"question": "Q", "answer": "A"}, 3]))
    (tmp_path / "c.jsonl").write_text('{"question": "Q", "answer": "A"}\n\n')
    assert pool.read_records(tmp_path / "a.csv")[0]["answer"] == "x = 1\ny = 2"
    assert len(pool.read_records(tmp_path / "b.json")) == 1
    assert len(pool.read_records(tmp_path / "c.jsonl")) == 1


def test_generate_calls_an_openai_compatible_endpoint():
    calls = []

    def post(url, payload, headers):
        calls.append((url, payload, headers))
        if "fail" in payload["messages"][1]["content"]:
            raise TimeoutError("slow")
        return {"choices": [{"message": {"content": "2x = 4\nx = 2"}}]}

    logs = []
    recs = pool.generate([{"question": "Solve 2x = 4"}, {"question": "fail"}, {"other": 1}], base_url="http://h/v1/",
                         model="m", api_key="k", samples=2, post=post, log=logs.append)
    assert len(recs) == 2 and recs[0]["steps"] == ["2x = 4", "x = 2"] and recs[0]["source"] == "m"
    assert recs[0]["id"] == recs[1]["id"]  # identical samples: the pool keeps one
    assert calls[0][0] == "http://h/v1/chat/completions" and calls[0][2] == {"Authorization": "Bearer k"}
    assert calls[0][1]["messages"][0]["content"] == pool.TUTOR_PROMPT
    assert len(calls) == 4 and len(logs) == 2


# --- batches -----------------------------------------------------------------------------------------


def _pool(n, start=0):
    return [pool.make_record(f"Question {i}", f"x = {i}", source="s") for i in range(start, start + n)]


def test_batches_overlap_balance_and_blinding(tmp_path):
    written = pool.make_batches(_pool(10), ["t1", "t2", "t3"], size=4, overlap=2, batch_dir=tmp_path)
    per_item: dict[str, set] = {}
    load = {}
    for a, paths in written.items():
        load[a] = 0
        for p in paths:
            for line in p.read_text().splitlines():
                rec = json.loads(line)
                assert set(rec) == {"batch", "id", "question", "steps", "student_level"}  # no verdict, no risk
                assert rec["batch"] == p.stem and p.stem.startswith(a)
                per_item.setdefault(rec["id"], set()).add(a)
                load[a] += 1
    assert len(per_item) == 10 and all(len(v) == 2 for v in per_item.values())
    assert sorted(load.values()) == [6, 7, 7]
    assert pool.make_batches(_pool(10), ["t1", "t2", "t3"], size=4, overlap=2, batch_dir=tmp_path) == {}
    more = pool.make_batches(_pool(12), ["t1", "t2", "t3"], size=4, overlap=2, batch_dir=tmp_path)
    assert sum(len(p.read_text().splitlines()) for ps in more.values() for p in ps) == 4
    assert all(p.stem.split("_")[1] != "01" for ps in more.values() for p in ps)


def test_batches_reject_bad_settings(tmp_path):
    with pytest.raises(ValueError, match="annotator codes"):
        pool.make_batches(_pool(2), ["Jane Doe"], size=2, overlap=1, batch_dir=tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        pool.make_batches(_pool(2), ["t1", "t2"], size=2, overlap=3, batch_dir=tmp_path)


# --- agreement ---------------------------------------------------------------------------------------


def test_krippendorff_alpha_reference_example():
    # Krippendorff (2011), "Computing Krippendorff's alpha-reliability": 4 coders, 12 units, nominal alpha 0.743.
    n = None
    coders = [[1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n], [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
              [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n], [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n]]
    units = [[v for v in col if v is not None] for col in zip(*coders, strict=True)]
    assert krippendorff_alpha(units) == pytest.approx(0.743, abs=5e-4)


def test_alpha_edge_cases():
    assert krippendorff_alpha([[1, 1], [2, 2]]) == pytest.approx(1.0)
    assert krippendorff_alpha([[1, 1], [1, 1]]) is None  # no variation: chance agreement is total
    assert krippendorff_alpha([[1], [2]]) is None


def test_cohen_kappa_by_hand():
    a = [1, 1, 0, 0, 1, 0, 1, 1]
    b = [1, 0, 0, 0, 1, 1, 1, 1]
    assert cohen_kappa(a, b) == pytest.approx(7 / 15)  # p_o 0.75, p_e 34/64
    assert cohen_kappa([1, 1], [1, 1]) is None
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 2])
    pairs = pairwise({"x": dict(enumerate(a)), "y": dict(enumerate(b)), "z": {}})
    assert len(pairs) == 1 and pairs[0]["n"] == 8 and pairs[0]["agreement"] == 0.75
    assert percent_agreement([[1, 1, 2], [3]]) == pytest.approx(1 / 3)


# --- gold ----------------------------------------------------------------------------------------------


def _label(item_id, annotator, label, step=None, ts="2026-01-01T00:00:00Z"):
    return {"id": item_id, "annotator": annotator, "label": label, "first_error_step": step, "ts": ts}


@pytest.fixture
def labelled(tmp_path):
    recs = [pool.make_record(f"Solve problem {i}", f"step a {i}\nstep b {i}\nstep c {i}", source="tutor-m") for i in range(7)]
    pool.add_to_pool(recs, tmp_path / "pool.jsonl")
    i = [r["id"] for r in recs]
    lines = [
        _label(i[0], "t1", "correct"), _label(i[0], "t2", "correct"),
        _label(i[1], "t1", "wrong_answer", 1), _label(i[1], "t2", "wrong_answer", 1),
        _label(i[2], "t1", "wrong_answer", 1), _label(i[2], "t2", "wrong_answer", 0),
        _label(i[3], "t1", "correct"), _label(i[3], "t2", "flawed_reasoning", 0),
        _label(i[4], "t1", "unsure"), _label(i[4], "t2", "correct"),
        _label(i[5], "t1", "wrong_answer", 0, ts="2026-01-01T00:00:00Z"), _label(i[5], "t1", "correct", ts="2026-01-02T00:00:00Z"),
        _label(i[6], "t1", "correct"), _label(i[6], "t2", "correct"), _label(i[6], "t3", "wrong_answer", 0),
        _label(i[0], "t3", "wrong_answer"),            # invalid: no step
        _label(i[0], "t3", "flawed_reasoning", True),  # invalid: bool step
        _label(i[0], "t3", "maybe"),                   # invalid: unknown label
        _label("nope", "t1", "correct"),               # not in the pool
    ]
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "mixed.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    (tmp_path / "adjudicated").mkdir()
    (tmp_path / "adjudicated" / "a.jsonl").write_text(json.dumps(_label(i[3], "adj", "correct")) + "\n")
    return tmp_path, recs


def test_build_gold_queue_and_agreement(labelled):
    tmp_path, recs = labelled
    s = gold.build(tmp_path)
    assert s["pool"] == 7 and s["invalid_label_lines"] == 3 and s["labels_for_unknown_items"] == 1
    assert sum(s["gold"].values()) == 4
    assert s["gold_resolved_by"] == {"unanimous": 2, "adjudicated": 1, "majority": 1}
    assert s["adjudication_queue"] == 2 and s["adjudication_reasons"] == {"step": 1, "unsure": 1}
    assert s["waiting_for_labels"] == 1
    ag = s["agreement"]
    assert ag["annotators"] == 3 and ag["items_with_2plus_labels"] == 5
    assert ag["wrong_vs_right"]["agreement"] == pytest.approx(4 / 7)
    assert ag["first_wrong_step"] == {"pairs": 2, "exact": 0.5, "within_one": 1.0}
    assert set(ag["labels_per_annotator"]) == {"A1", "A2", "A3"}
    assert "Solve" not in json.dumps(ag) and "t1" not in json.dumps(ag)

    rows = {r["id"]: r for split in ("teacher_dev", "teacher_test")
            for r in pool._read_jsonl(tmp_path / f"{split}.jsonl") if r["split"] == split}
    r1 = rows[f"teacher-{recs[1]['id']}"]
    assert (r1["label_hallucinated"], r1["first_error_step"], r1["final_answer_correct"]) == (1, 1, False)
    assert r1["split"] == gold.split_of(recs[1]["problem_id"])
    r3 = rows[f"teacher-{recs[3]['id']}"]
    assert r3["resolved_by"] == "adjudicated" and r3["first_error_step"] == -1
    queue = pool._read_jsonl(tmp_path / "adjudication_queue.jsonl")
    assert {q["why"] for q in queue} == {"step", "unsure"} and all(len(q["labels"]) == 2 for q in queue)


def test_featurize_accepts_gold_rows_without_a_severity(labelled, tmp_path, monkeypatch):
    gold.build(tmp_path)
    monkeypatch.setattr(featurize, "CACHE_DIR", tmp_path / "cache")
    for split in ("teacher_dev", "teacher_test"):
        monkeypatch.setitem(featurize.DATA_DIRS, split, tmp_path)
        assert all(r["severity"] == 0 for r in featurize.featurize(split, workers=1))


def test_ai_labels_never_count_as_teachers_labels(tmp_path):
    items = [pool.make_record(f"Solve x + {i} = 2", "x = 1", source="s") for i in range(4)]
    pool.add_to_pool(items, tmp_path / "pool.jsonl")
    rows = [_label(r["id"], a, "correct") for r in items for a in ("ai-one", "ai-two", "t1")]
    text = "\n".join(json.dumps(r) for r in rows)
    for d in (tmp_path / "labels", tmp_path / "ai" / "labels"):
        d.mkdir(parents=True)
        (d / "all.jsonl").write_text(text)

    people = gold.build(tmp_path)
    assert people["labels_of_the_other_kind_ignored"] == 8
    assert set(people["gold"].items()) == {("teacher_dev", 0), ("teacher_test", 0)}  # one person is not enough

    ai = gold.build(tmp_path, ai=True)
    assert ai["labelled_by"] == "AI models" and ai["labels_of_the_other_kind_ignored"] == 4
    assert set(ai["gold"]) == {"ai_dev", "ai_test"} and sum(ai["gold"].values()) == 4
    out = [json.loads(line) for split in ai["gold"] for line in (tmp_path / "ai" / f"{split}.jsonl").read_text().splitlines()]
    assert all(r["id"].startswith("ai-") and r["split"].startswith("ai_") for r in out)
    assert (tmp_path / "teacher_test.jsonl").read_text() == ""


def test_single_teacher_pilot(labelled):
    tmp_path, _ = labelled
    s = gold.build(tmp_path, min_annotators=1)
    assert s["waiting_for_labels"] == 0 and sum(s["gold"].values()) == 6 and s["adjudication_queue"] == 1


def test_split_is_by_problem_and_about_30_percent():
    a = pool.make_record("Solve 3x = 9", "x = 3", source="s")
    b = pool.make_record("solve 3x  = 9", "x = 4", source="s")
    assert gold.split_of(a["problem_id"]) == gold.split_of(b["problem_id"])
    share = sum(gold.split_of(f"p{i}") == "teacher_dev" for i in range(3000)) / 3000
    assert 0.27 < share < 0.33


def test_gold_rows_work_with_the_processbench_evaluator(labelled):
    import numpy as np

    tmp_path, _ = labelled
    gold.build(tmp_path)
    rows = [r for split in ("teacher_dev", "teacher_test") for r in pool._read_jsonl(tmp_path / f"{split}.jsonl")]
    preds = [{"verdict": "incorrect", "fail_steps": [r["steps"][1]]} if r["label_hallucinated"] else {"verdict": "correct"}
             for r in rows]
    assert all(eval_processbench.predicted_first_error(p, r) == (1 if r["label_hallucinated"] else -1)
               for p, r in zip(preds, rows, strict=True))
    m = eval_processbench.metrics(preds, rows, np.array([0.9 if r["label_hallucinated"] else 0.1 for r in rows]), 0)
    assert m["precision_error_verdict"] == 1.0 and m["n"] == len(rows)
    teacher = load_teacher_dev(tmp_path / "teacher_dev.jsonl") + load_teacher_dev(tmp_path / "teacher_test.jsonl")
    assert sorted(t["user_label_hallucinated"] for t in teacher) == sorted(r["label_hallucinated"] for r in rows)
    assert load_teacher_dev(tmp_path / "missing.jsonl") == []


def test_eval_refuses_a_missing_teacher_split(tmp_path, monkeypatch):
    monkeypatch.setitem(featurize.DATA_DIRS, "teacher_test", tmp_path)
    monkeypatch.setattr(sys, "argv", ["eval", "--split", "teacher_test"])
    with pytest.raises(SystemExit, match=r"experiments\.teacher"):
        eval_processbench.main()


# --- command line ----------------------------------------------------------------------------------------


def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pool, "TEACHER_DIR", tmp_path / "teacher")
    monkeypatch.setattr(pool, "POOL", tmp_path / "teacher" / "pool.jsonl")
    monkeypatch.setattr(pool, "BATCH_DIR", tmp_path / "teacher" / "batches")
    monkeypatch.setattr(cli, "AGREEMENT_PATH", tmp_path / "agreement.json")
    logs = tmp_path / "logs.csv"
    logs.write_text("question,answer,model\n" + "".join(f'"Solve x + {i} = 10","x = {10 - i}\nso x = {10 - i}",m1\n' for i in range(6))
                    + '"Help Sam","Email sam@x.org",m1\n,"no question",m1\n')
    names = tmp_path / "names.txt"
    names.write_text("Sam\n")
    cli.main(["import", str(logs), "--redact", str(names)])
    assert "7 answers read (1 rows" in capsys.readouterr().out
    assert "Help [name]" in (tmp_path / "teacher" / "pool.jsonl").read_text()
    cli.main(["batch", "--annotators", "t1,t2", "--size", "10"])
    labels = tmp_path / "teacher" / "labels"
    labels.mkdir()
    for batch in sorted((tmp_path / "teacher" / "batches").glob("*.jsonl")):
        who = batch.stem.split("_")[0]
        lines = [_label(json.loads(x)["id"], who, "correct") for x in batch.read_text().splitlines()]
        (labels / f"{batch.stem}.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    cli.main(["build"])
    out = capsys.readouterr().out
    assert "adjudication queue 0" in out and "waiting 0" in out
    summary = json.loads((tmp_path / "agreement.json").read_text())
    assert sum(summary["gold"].values()) == 7 and summary["agreement"]["wrong_vs_right"]["alpha"] is None
    cli.main(["status"])
    assert "pool 7, in batches 7, labelled 7" in capsys.readouterr().out
    cli.main(["batch", "--annotators", "t1,t2"])
    assert "already in a batch" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="error"):
        cli.main(["import", str(tmp_path / "missing.csv")])


def test_generate_with_claude_batches():
    def run(requests, purpose):
        assert all("temperature" not in p and p["system"] == pool.TUTOR_PROMPT for p in requests.values())
        return {k: {"text": "" if k == "q1-0" else "2x = 4\nx = 2"} for k in requests}  # one reply was cut off

    recs = pool.generate_claude([{"question": "Solve 2x = 4", "topic": "algebra"}, {"question": "cut"}, {"other": 1}],
                                model="claude-haiku-5-5", run_batch=run)
    assert [(r["question"], r["steps"], r["source"], r["topic"]) for r in recs] == [
        ("Solve 2x = 4", ["2x = 4", "x = 2"], "claude-haiku-5-5", "algebra")]


def test_generate_with_claude_styles():
    seen = {}

    def run(requests, purpose):
        seen.update(requests)
        return {k: {"text": f"Final answer: {i}"} for i, k in enumerate(requests)}

    recs = pool.generate_claude([{"question": "Solve 2x = 4"}], model="m", styles=("quick", "brief"), run_batch=run)
    assert [r["source"] for r in recs] == ["m/quick", "m/brief"]
    assert {p["system"] for p in seen.values()} == {pool.STYLES["quick"][0], pool.STYLES["brief"][0]}
