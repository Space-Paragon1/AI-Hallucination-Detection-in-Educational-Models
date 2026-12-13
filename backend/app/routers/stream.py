"""Streaming verification: check a tutor answer while it is being generated.

Two ways in, with the same checks (``core/streaming.py``):

- ``POST /v1/score/partial``: stateless. Send the text so far (for example at every line break); the
  response says which complete steps pass or fail and whether to ``stop`` the generation. Send it once
  more with ``done: true`` for the full score.
- ``/v1/stream`` (WebSocket): send ``{"type": "start", "question": ..., "student_level": ...}``, then
  ``{"type": "chunk", "text": ...}`` as tokens arrive, then ``{"type": "end"}``. The server answers with
  a ``progress`` message whenever a step is completed (the same body as the HTTP endpoint) and one
  ``final`` message with the full score, then closes. Errors are ``{"type": "error", "detail": ...}``.
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import get_settings
from backend.app.core.schemas import PartialRequest, PartialResponse
from backend.app.core.streaming import complete_prefix
from backend.app.services.scorer import Scorer

router = APIRouter(tags=["streaming"])

IDLE_TIMEOUT_S = 60.0
MAX_MESSAGES = 20_000


def _check_limits(question: str, answer: str) -> None:
    s = get_settings()
    if len(question) > s.max_question_chars:
        raise HTTPException(413, f"question exceeds {s.max_question_chars} characters")
    if len(answer) > s.max_answer_chars:
        raise HTTPException(413, f"partial_answer exceeds {s.max_answer_chars} characters")


@router.post("/v1/score/partial", response_model=PartialResponse, summary="Check a tutor answer while it is written")
def score_partial(req: PartialRequest, request: Request) -> PartialResponse:
    _check_limits(req.question, req.partial_answer)
    if req.done and not req.partial_answer.strip():
        raise HTTPException(422, "partial_answer is empty but done is true")
    scorer: Scorer = request.app.state.scorer
    return scorer.score_partial(
        req.question, req.partial_answer, req.student_level, req.done, getattr(request.state, "request_id", None)
    )


class _ProtocolError(Exception):
    pass


async def _receive(ws: WebSocket) -> dict:
    try:
        raw = await asyncio.wait_for(ws.receive_text(), timeout=IDLE_TIMEOUT_S)
    except asyncio.TimeoutError as exc:
        raise _ProtocolError(f"no message for {IDLE_TIMEOUT_S:g}s") from exc
    try:
        msg = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _ProtocolError("messages must be JSON objects") from exc
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise _ProtocolError('messages must be JSON objects with a "type"')
    return msg


@router.websocket("/v1/stream")
async def stream(ws: WebSocket) -> None:
    from backend.app.main import _init_state  # the app module imports this router

    _init_state(ws.app)
    scorer: Scorer = ws.app.state.scorer
    settings = get_settings()
    await ws.accept()
    try:
        start = await _receive(ws)
        question = start.get("question")
        level = start.get("student_level")
        if start["type"] != "start" or not isinstance(question, str) or not question.strip():
            raise _ProtocolError('the first message must be {"type": "start", "question": "..."}')
        if len(question) > settings.max_question_chars:
            raise _ProtocolError(f"question exceeds {settings.max_question_chars} characters")
        if level is not None and not isinstance(level, str):
            raise _ProtocolError("student_level must be a string")
        text, checked = "", ""
        for _ in range(MAX_MESSAGES):
            msg = await _receive(ws)
            if msg["type"] == "chunk":
                chunk = msg.get("text")
                if not isinstance(chunk, str):
                    raise _ProtocolError('a chunk is {"type": "chunk", "text": "..."}')
                text += chunk
                if len(text) > settings.max_answer_chars:
                    raise _ProtocolError(f"answer exceeds {settings.max_answer_chars} characters")
                prefix = complete_prefix(text)
                if prefix != checked:  # only a completed step changes what can be checked
                    checked = prefix
                    res = await run_in_threadpool(scorer.score_partial, question, prefix, level, False)
                    await ws.send_json({"type": "progress", **res.model_dump(mode="json")})
            elif msg["type"] == "end":
                if not text.strip():
                    raise _ProtocolError("the answer is empty")
                res = await run_in_threadpool(scorer.score_partial, question, text, level, True)
                await ws.send_json({"type": "final", **res.model_dump(mode="json")})
                await ws.close()
                return
            else:
                raise _ProtocolError(f'unknown message type "{msg["type"]}"')
        raise _ProtocolError(f"more than {MAX_MESSAGES} messages")
    except WebSocketDisconnect:
        return
    except _ProtocolError as exc:
        await ws.send_json({"type": "error", "detail": str(exc)})
        await ws.close(code=1008)
