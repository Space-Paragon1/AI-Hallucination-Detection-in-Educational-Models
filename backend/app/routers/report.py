from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.app.core.config import get_settings
from backend.app.core.schemas import ClassReport, ReportRequest
from backend.app.routers.score import _check_limits, _scorer
from backend.app.services.report import build_report

router = APIRouter(tags=["reports"])


@router.post(
    "/v1/report",
    response_model=ClassReport,
    summary="Score a class's tutor answers and aggregate them for a teacher",
    description=(
        "Scores every item like /v1/score/batch and returns, in addition, the topics and kinds of mistake found, "
        "per-student and per-group counts, and the unverified answers to review first. Nothing is stored."
    ),
)
def class_report(req: ReportRequest, request: Request) -> ClassReport:
    s = get_settings()
    if len(req.items) > s.max_report_items:
        raise HTTPException(413, f"report exceeds {s.max_report_items} items")
    for item in req.items:
        _check_limits(item.question, item.model_answer)
    results = _scorer(request).score_many(
        [(i.question, i.model_answer, i.student_level) for i in req.items],
        getattr(request.state, "request_id", None),
    )
    return build_report(req.items, results)
