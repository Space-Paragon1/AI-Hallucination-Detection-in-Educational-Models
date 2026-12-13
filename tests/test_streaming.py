"""Streaming verification: complete prefixes, alerts while an answer is written, the API and the WebSocket."""

from __future__ import annotations

import random

import pytest
from starlette.websockets import WebSocketDisconnect

from backend.app.core.runner import AnalysisRunner
from backend.app.core.streaming import analyze_partial, complete_prefix

LINEAR = "Solve for x: 2x + 5 = 17"
WRONG = "Subtract 5 from both sides: 2x = 12.\nDivide by 2: x = 8.\nSo x = 8."
RIGHT = "Subtract 5 from both sides: 2x = 12.\nDivide by 2: x = 6.\nSo x = 6."


# ---------------------------------------------------------------------------
# Complete prefixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", ""),
        ("2x = 12", ""),  # no boundary yet
        ("2x = 12\nx", "2x = 12\n"),
        ("So x = 1.", ""),  # "1." may still become "1.5"
        ("So x = 1.5", ""),
        ("So x = 1.5. Then", "So x = 1.5. "),
        ("2x = 12 -> x = 6 -> ", "2x = 12 -> x = 6 -> "),
        ("a = 1; b", "a = 1;"),
        ("Then $x = \\frac{1}{2}.\n", ""),  # inline math still open
        ("Then $x = \\frac{1}{2}$.\nNext", "Then $x = \\frac{1}{2}$.\n"),
        ("A = [[1, 2],\n[3, 4]]", ""),  # a matrix split over lines is not complete
        ("A = [[1, 2],\n[3, 4]]\nSo", "A = [[1, 2],\n[3, 4]]\n"),
        ("x in [0, 2π).\nNext", "x in [0, 2π).\n"),  # a half-open interval counts as closed
        ("\\begin{pmatrix} 1 & 2 \\\\\n3 & 4\n", ""),
    ],
)
def test_complete_prefix(text, expected):
    assert complete_prefix(text) == expected


def test_complete_prefix_never_grows_past_the_text():
    rng = random.Random(0)
    for _ in range(200):
        cut = rng.randrange(len(WRONG) + 1)
        prefix = complete_prefix(WRONG[:cut])
        assert WRONG.startswith(prefix)
        assert len(prefix) <= cut


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------


def test_alert_is_provisional_until_a_later_step_completes():
    pa = analyze_partial(LINEAR, "Subtract 5 from both sides: 2x = 12.\nDivide by 2: x = 8.\n")
    assert [a.text for a in pa.alerts] == ["Divide by 2: x = 8."]
    assert not pa.alerts[0].confirmed and not pa.confirmed
    pa = analyze_partial(LINEAR, "Subtract 5 from both sides: 2x = 12.\nDivide by 2: x = 8.\nThat is the value of x.\n")
    assert pa.confirmed and pa.confirmed[0].check == "step"


def test_correct_answer_raises_no_alert_at_any_point():
    for cut in range(len(RIGHT) + 1):
        assert not analyze_partial(LINEAR, RIGHT[:cut]).alerts


def test_incomplete_text_is_not_checked():
    pa = analyze_partial(LINEAR, "Subtract 5 from both sides: 2x = 1")
    assert pa.complete_chars == 0 and not pa.steps and not pa.alerts


def test_done_runs_the_full_analysis():
    pa = analyze_partial(LINEAR, WRONG, done=True)
    assert pa.done and pa.final is not None and pa.final.verdict == "incorrect"
    assert all(a.confirmed for a in pa.alerts)


def test_checking_paragraph_waits_until_it_closes():
    q = "Solve sqrt(x - 2) + 2 = x - 2"
    text = (
        "Substitute x = 3 into the original equation:\n"
        "2 + sqrt(3 - 2) = 3 - 2\n"
        "2 + 1 = 1\n"
    )
    pa = analyze_partial(q, text)
    assert pa.alerts and not pa.confirmed  # may still be rejected in this paragraph
    pa = analyze_partial(q, text + "(False), so x = 3 is extraneous.\n\nSo x = 6.\n")
    assert not pa.confirmed


def test_lost_root_waits_for_the_final_answer():
    q = "Solve x^2 - 9x + 18 = 0"
    pa = analyze_partial(q, "Factor: (x - 6)(x - 3) = 0.\nx - 6 = 0, so x = 6.\nx - 3 = 0, so x = 3.\nSo")
    assert not pa.alerts


def test_alerts_do_not_depend_on_chunk_boundaries():
    def stream(chunks):
        text, last = "", None
        for ch in chunks:
            text += ch
            last = analyze_partial(LINEAR, text)
        return [(a.step, a.confirmed) for a in last.alerts]

    text = WRONG + "\nDone.\n"
    expected = stream([text])
    rng = random.Random(1)
    for _ in range(5):
        cuts = sorted(rng.sample(range(1, len(text)), 6))
        chunks = [text[i:j] for i, j in zip([0, *cuts], [*cuts, len(text)], strict=True)]
        assert stream(chunks) == expected


def test_runner_runs_partial_checks():
    pa = AnalysisRunner("inline").run_partial(LINEAR, WRONG + "\n")
    assert pa.alerts and pa.alerts[0].confirmed


# ---------------------------------------------------------------------------
# HTTP endpoint
# ---------------------------------------------------------------------------


def test_partial_endpoint_recommendations(client):
    r = client.post("/v1/score/partial", json={"question": LINEAR, "partial_answer": "Subtract 5"})
    assert r.status_code == 200 and r.json()["recommendation"] == "continue" and r.json()["checked_chars"] == 0
    text = "Subtract 5 from both sides: 2x = 12.\nDivide by 2: x = 8.\nThat is the value of x.\n"
    body = client.post("/v1/score/partial", json={"question": LINEAR, "partial_answer": text}).json()
    assert body["recommendation"] == "stop"
    assert body["alerts"][0]["confirmed"] and body["alerts"][0]["categories"]
    assert body["problem"]["kind"] == "equation" and body["score"] is None
    body = client.post(
        "/v1/score/partial", json={"question": LINEAR, "partial_answer": WRONG, "done": True, "student_level": "Algebra I"}
    ).json()
    assert body["recommendation"] == "finished" and body["score"]["verdict"] == "incorrect"
    assert body["score"]["action"] == "block_and_verify"


def test_partial_endpoint_limits(client):
    assert client.post("/v1/score/partial", json={"question": LINEAR, "partial_answer": " ", "done": True}).status_code == 422
    r = client.post("/v1/score/partial", json={"question": LINEAR, "partial_answer": "x" * 7000})
    assert r.status_code == 413


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------


def _messages(ws):
    out = []
    while True:
        m = ws.receive_json()
        out.append(m)
        if m["type"] in ("final", "error"):
            return out


def test_websocket_stream(client):
    with client.websocket_connect("/v1/stream") as ws:
        ws.send_json({"type": "start", "question": LINEAR, "student_level": "Algebra I"})
        for chunk in ["Subtract 5 from ", "both sides: 2x = 1", "2.\nDivide by 2: x", " = 8.", "\nThat is the value of x.\n", "So x = 8."]:
            ws.send_json({"type": "chunk", "text": chunk})
        ws.send_json({"type": "end"})
        msgs = _messages(ws)
    progress = [m for m in msgs if m["type"] == "progress"]
    assert [m["recommendation"] for m in progress] == ["continue", "stop"]  # the wrong line and the next one complete in one chunk
    assert msgs[-1]["type"] == "final" and msgs[-1]["score"]["verdict"] == "incorrect"


@pytest.mark.parametrize(
    "first, then, detail",
    [
        ({"type": "chunk", "text": "x"}, None, "first message"),
        ({"type": "start", "question": ""}, None, "first message"),
        ({"type": "start", "question": LINEAR, "student_level": 3}, None, "student_level"),
        ({"type": "start", "question": LINEAR}, {"type": "nope"}, "unknown message type"),
        ({"type": "start", "question": LINEAR}, {"type": "chunk", "text": 5}, "chunk"),
        ({"type": "start", "question": LINEAR}, {"type": "end"}, "empty"),
        ({"type": "start", "question": LINEAR}, {"type": "chunk", "text": "x" * 7000}, "exceeds"),
        ({"type": "start", "question": "q" * 3000}, None, "exceeds"),
    ],
)
def test_websocket_errors(client, first, then, detail):
    with client.websocket_connect("/v1/stream") as ws:
        ws.send_json(first)
        if then is not None:
            ws.send_json(then)
        msg = ws.receive_json()
        assert msg["type"] == "error" and detail in msg["detail"]
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_websocket_rejects_non_json(client):
    with client.websocket_connect("/v1/stream") as ws:
        ws.send_text("hello")
        assert ws.receive_json()["detail"] == "messages must be JSON objects"
