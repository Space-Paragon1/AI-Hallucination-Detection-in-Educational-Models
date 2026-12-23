from __future__ import annotations

import json

from backend.app.core.config import get_settings

WRONG = {"question": "Solve for x: 2x + 3 = 11", "model_answer": "2x = 8 -> x = 5", "student_level": "Algebra I"}
RIGHT = {"question": "Solve for x: 2x + 3 = 11", "model_answer": "2x = 8 -> x = 4", "student_level": "Algebra I"}


def test_health_and_meta(client):
    health = client.get("/health").json()
    assert health["ok"] and health["model_loaded"] and health["verify_mode"] == "inline"
    meta = client.get("/v1/meta").json()
    assert meta["service"] == "hallucination-guard"
    assert set(meta["student_levels"]) >= {"Pre-Algebra", "Calculus"}
    assert meta["thresholds"]["Pre-Algebra"]["high"] == 0.6
    assert meta["limits"]["max_batch_items"] >= 1


def test_score_wrong_answer(client):
    r = client.post("/v1/score", json=WRONG)
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "incorrect"
    assert body["action"] == "block_and_verify"
    assert body["correction"] == "x = 4"
    assert body["risk"] >= 0.9
    assert any(c["name"] == "final_answer" and c["status"] == "fail" for c in body["checks"])
    assert r.headers["X-Request-ID"] == body["request_id"]
    assert "app;dur=" in r.headers["Server-Timing"]


def test_score_right_answer(client):
    body = client.post("/v1/score", json=RIGHT).json()
    assert body["verdict"] == "correct"
    assert body["action"] == "allow"
    assert body["risk"] <= 0.25
    assert [s["status"] for s in body["steps"]] == ["pass", "pass"]


def test_request_id_is_propagated(client):
    r = client.post("/v1/score", json=RIGHT, headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"


def test_batch(client):
    r = client.post("/v1/score/batch", json={"items": [{**WRONG, "id": "a"}, {**RIGHT, "id": "b"}]})
    assert r.status_code == 200
    body = r.json()
    assert [x["id"] for x in body["results"]] == ["a", "b"]
    assert body["summary"]["n"] == 2
    assert body["summary"]["by_verdict"] == {"incorrect": 1, "correct": 1}


def test_validation_and_limits(client):
    assert client.post("/v1/score", json={"question": "", "model_answer": "x"}).status_code == 422
    assert client.post("/v1/score", json={"question": "q"}).status_code == 422
    assert client.post("/v1/score", json={"question": "q" * 2001, "model_answer": "x"}).status_code == 413
    assert client.post("/v1/score", json={"question": "q", "model_answer": "x" * 6001}).status_code == 413
    assert client.post("/v1/score/batch", json={"items": [RIGHT] * 101}).status_code == 413
    assert client.post("/v1/score/batch", json={"items": []}).status_code == 422


def test_hostile_input_is_harmless(client):
    body = client.post(
        "/v1/score",
        json={"question": "Solve __import__('os').system('echo hi') = 1", "model_answer": "x = __import__('os')"},
    ).json()
    assert body["verdict"] in ("unverified", "incorrect", "correct")


def test_legacy_routes(client, feedback_path):
    r = client.post("/score", json=WRONG)
    assert r.status_code == 200 and r.json()["label"] == "high_risk"
    r = client.post("/feedback", json={**WRONG, "user_label_hallucinated": 1})
    assert r.status_code == 200
    assert feedback_path.exists()


def test_feedback_written_to_configured_path(client, feedback_path):
    r = client.post("/v1/feedback", json={**RIGHT, "user_label_hallucinated": 0, "notes": "fine", "risk_shown": 0.02})
    assert r.status_code == 200
    rec = json.loads(feedback_path.read_text().splitlines()[-1])
    assert rec["id"] == r.json()["id"]
    assert rec["user_label_hallucinated"] == 0 and rec["risk_shown"] == 0.02
    assert client.post("/v1/feedback", json={**RIGHT, "user_label_hallucinated": 2}).status_code == 422
    assert client.post("/v1/feedback", json={**RIGHT, "model_answer": "x" * 7000, "user_label_hallucinated": 0}).status_code == 413


def test_openapi_hides_legacy_routes(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/score" in paths and "/score" not in paths and "/feedback" not in paths


def test_feedback_can_be_switched_off(client, monkeypatch):
    assert client.get("/v1/meta").json()["feedback"] is True
    monkeypatch.setenv("HG_FEEDBACK", "off")
    get_settings.cache_clear()
    try:
        assert client.post("/v1/feedback", json={**RIGHT, "user_label_hallucinated": 0}).status_code == 403
    finally:
        get_settings.cache_clear()
