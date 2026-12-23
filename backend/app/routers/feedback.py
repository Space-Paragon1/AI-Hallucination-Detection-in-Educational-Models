from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from backend.app.core.config import get_settings
from backend.app.core.schemas import FeedbackRequest, FeedbackResponse

router = APIRouter(tags=["feedback"])
_write_lock = threading.Lock()


@router.post("/v1/feedback", response_model=FeedbackResponse, summary="Record a human correctness label")
def feedback(req: FeedbackRequest) -> FeedbackResponse:
    settings = get_settings()
    if not settings.feedback_enabled:
        raise HTTPException(403, "feedback is not collected on this server")
    if len(req.question) > settings.max_question_chars or len(req.model_answer) > settings.max_answer_chars:
        raise HTTPException(413, "question or model_answer exceeds the configured size limit")
    path = settings.feedback_path
    record = req.model_dump()
    record["id"] = uuid.uuid4().hex
    record["ts"] = datetime.now(timezone.utc).isoformat()
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _write_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
    return FeedbackResponse(ok=True, id=record["id"])


router.add_api_route("/feedback", feedback, methods=["POST"], response_model=FeedbackResponse, include_in_schema=False)
