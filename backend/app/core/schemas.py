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
    steps: list[StepOut]
    thresholds: ThresholdsOut
    model: ModelOut
    contributions: dict[str, float] = Field(default_factory=dict, description="Per-feature logit contributions.")
    features: dict[str, float]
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
    evidence_bounds: dict[str, tuple[float, float]]
    limits: dict[str, float | int | str]
