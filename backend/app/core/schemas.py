"""Public API schemas (v1). Field names of v0.2 (risk, label, action, reasons, features) are kept."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ScoreRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    question: str = Field(..., min_length=1, description="The math question posed to the tutor model.")
    model_answer: str = Field(..., min_length=1, description="The tutor model's full response.")
    student_level: str | None = Field(None, description="Pre-Algebra, Algebra I, Algebra II, Precalculus or Calculus.")


class CheckOut(BaseModel):
    name: str
    status: Literal["pass", "fail", "warn", "inconclusive"]
    message: str
    step: int | None = None
    expected: str | None = None
    observed: str | None = None


class StepOut(BaseModel):
    index: int
    text: str
    status: Literal["pass", "fail", "unchecked"]


class ProblemOut(BaseModel):
    kind: str
    domain: str
    summary: str


class ThresholdsOut(BaseModel):
    medium: float
    high: float


class ModelOut(BaseModel):
    source: str
    version: str | None = None
    model_risk: float | None = None
    evidence_bounds: tuple[float, float]


class ScoreResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    risk: float = Field(..., ge=0.0, le=1.0, description="Calibrated P(hallucinated).")
    label: Literal["low_risk", "medium_risk", "high_risk"]
    action: Literal["allow", "ask_clarifying_or_verify", "block_and_verify"]
    verdict: Literal["correct", "incorrect", "flawed_reasoning", "unverified"]
    reasons: list[str]
    guidance: str
    correction: str | None = Field(None, description="Verified answer computed by SymPy, when available.")
    claimed: str | None = Field(None, description="The final answer the response claims.")
    problem: ProblemOut
    checks: list[CheckOut]
    categories: list[str] = Field(
        default_factory=list, description="Kinds of mistake the checks found (see GET /v1/meta categories), most specific first."
    )
    steps: list[StepOut]
    thresholds: ThresholdsOut
    model: ModelOut
    contributions: dict[str, float] = Field(default_factory=dict, description="Per-feature logit contributions.")
    features: dict[str, float]
    latency_ms: float
    request_id: str | None = None


class PartialRequest(BaseModel):
    """The text a tutor model has produced so far (streaming verification)."""

    question: str = Field(..., min_length=1, description="The math question posed to the tutor model.")
    partial_answer: str = Field("", description="Everything the tutor model has written so far.")
    student_level: str | None = Field(None, description="Used for the final score once `done` is true.")
    done: bool = Field(False, description="True when the answer is finished: the full score is returned.")


class AlertOut(BaseModel):
    step: int
    text: str
    message: str
    check: Literal["step", "arithmetic"]
    confirmed: bool = Field(
        ..., description="A later step is complete (and, in a paragraph that checks values, the paragraph has closed)."
    )
    categories: list[str] = Field(default_factory=list)


class PartialResponse(BaseModel):
    done: bool
    recommendation: Literal["continue", "stop", "finished"] = Field(
        ...,
        description="`stop`: a confirmed alert, so the finished answer will at least have invalid reasoning; "
        "`finished`: `done` was true and `score` holds the full result.",
    )
    checked_chars: int = Field(..., description="Length of the prefix made of complete steps that was checked.")
    problem: ProblemOut
    steps: list[StepOut]
    alerts: list[AlertOut]
    score: ScoreResponse | None = None
    latency_ms: float
    request_id: str | None = None


class BatchItem(ScoreRequest):
    id: str | None = None


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1)


class BatchResult(BaseModel):
    id: str | None
    result: ScoreResponse


class BatchResponse(BaseModel):
    results: list[BatchResult]
    summary: dict[str, dict[str, int] | int]


# --- Class report (teacher dashboard) ---------------------------------------------------------------


class ReportItem(BatchItem):
    student: str | None = Field(None, max_length=100, description="A student or session label (not stored).")
    group: str | None = Field(None, max_length=100, description="An assignment, lesson or week (not stored).")


class ReportRequest(BaseModel):
    items: list[ReportItem] = Field(..., min_length=1)


class ReportOverview(BaseModel):
    n: int
    n_questions: int
    verified_correct: int
    errors_found: int
    right_answer_wrong_reasoning: int
    unverified: int
    blocked: int
    sent_to_review: int
    allowed: int


class ExampleRef(BaseModel):
    index: int
    id: str | None = None
    student: str | None = None
    question: str
    message: str


class CategoryRow(BaseModel):
    code: str
    label: str
    explanation: str
    count: int
    share_of_errors: float
    topics: dict[str, int]
    examples: list[ExampleRef]


class TopicRow(BaseModel):
    topic: str
    n: int
    verified_correct: int
    errors_found: int
    unverified: int
    error_rate: float | None = Field(None, description="Errors among the answers the verifiers decided; None if none decided.")


class GroupRow(BaseModel):
    name: str
    n: int
    errors_found: int
    blocked: int
    sent_to_review: int
    error_rate: float | None = None


class QueueRow(BaseModel):
    index: int
    id: str | None = None
    student: str | None = None
    question: str
    risk: float
    verdict: str
    action: str


class ClassReport(BaseModel):
    overview: ReportOverview
    topics: list[TopicRow]
    categories: list[CategoryRow]
    students: list[GroupRow]
    groups: list[GroupRow]
    review_queue: list[QueueRow]
    results: list[BatchResult]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    question: str = Field(..., min_length=1)
    model_answer: str = Field(..., min_length=1)
    student_level: str | None = None
    user_label_hallucinated: int = Field(..., ge=0, le=1)
    notes: str | None = Field(None, max_length=2000)
    risk_shown: float | None = Field(None, ge=0.0, le=1.0)


class FeedbackResponse(BaseModel):
    ok: bool
    id: str


class MetaResponse(BaseModel):
    service: str
    version: str
    model: dict
    student_levels: list[str]
    thresholds: dict[str, ThresholdsOut]
    problem_kinds: list[str]
    categories: dict[str, dict[str, str]] = Field(default_factory=dict)
    evidence_bounds: dict[str, tuple[float, float]]
    limits: dict[str, float | int | str]
    feedback: bool = Field(True, description="Whether POST /v1/feedback is accepted on this server.")
