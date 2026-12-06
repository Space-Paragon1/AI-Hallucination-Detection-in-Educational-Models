from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.app.core.config import get_settings
from backend.app.core.schemas import (
    BatchRequest,
    BatchResponse,
    BatchResult,
    ScoreRequest,
    ScoreResponse,
)
from backend.app.services.scorer import Scorer, summarize

router = APIRouter(tags=["scoring"])


def _check_limits(question: str, answer: str) -> None:
    s = get_settings()
    if len(question) > s.max_question_chars:
        raise HTTPException(413, f"question exceeds {s.max_question_chars} characters")
    if len(answer) > s.max_answer_chars:
        raise HTTPException(413, f"model_answer exceeds {s.max_answer_chars} characters")


def _scorer(request: Request) -> Scorer:
    return request.app.state.scorer


@router.post("/v1/score", response_model=ScoreResponse, summary="Score one tutor answer")
def score(req: ScoreRequest, request: Request) -> ScoreResponse:
    _check_limits(req.question, req.model_answer)
    return _scorer(request).score_one(
        req.question, req.model_answer, req.student_level, getattr(request.state, "request_id", None)
    )


@router.post("/v1/score/batch", response_model=BatchResponse, summary="Score many tutor answers")
def score_batch(req: BatchRequest, request: Request) -> BatchResponse:
    s = get_settings()
    if len(req.items) > s.max_batch_items:
        raise HTTPException(413, f"batch exceeds {s.max_batch_items} items")
    for item in req.items:
        _check_limits(item.question, item.model_answer)
    results = _scorer(request).score_many(
        [(i.question, i.model_answer, i.student_level) for i in req.items],
        getattr(request.state, "request_id", None),
    )
    return BatchResponse(
        results=[BatchResult(id=i.id, result=r) for i, r in zip(req.items, results, strict=True)],
        summary=summarize(results),
    )


# v0.2 compatibility: same contract, superset response.
router.add_api_route("/score", score, methods=["POST"], response_model=ScoreResponse, include_in_schema=False)
