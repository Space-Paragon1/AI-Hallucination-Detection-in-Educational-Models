"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app import __version__
from backend.app.core.categories import CATEGORIES
from backend.app.core.config import get_settings
from backend.app.core.risk_model import RiskModel
from backend.app.core.runner import AnalysisRunner
from backend.app.core.schemas import MetaResponse, ThresholdsOut
from backend.app.core.scoring import EVIDENCE_BOUNDS
from backend.app.policy.decision import STUDENT_LEVELS, thresholds_for
from backend.app.routers.feedback import router as feedback_router
from backend.app.routers.report import router as report_router
from backend.app.routers.score import router as score_router
from backend.app.routers.stream import router as stream_router
from backend.app.services.formalizer import from_settings
from backend.app.services.scorer import Scorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("hallucination_guard")

PROBLEM_KINDS = [
    "equation",
    "system",
    "inequality",
    "derivative",
    "integral",
    "definite_integral",
    "limit",
    "evaluate",
    "simplify",
    "value",
    "trig",
    "matrix",
    "identity",
    "word",
]


def _init_state(app: FastAPI) -> None:
    if getattr(app.state, "scorer", None) is not None:
        return
    settings = get_settings()
    model = RiskModel.load(settings.model_path)
    runner = AnalysisRunner(settings.verify_mode, settings.verify_workers, settings.verify_timeout_s)
    app.state.model = model
    app.state.runner = runner
    app.state.formalizer = from_settings(settings)
    app.state.scorer = Scorer(runner, model, app.state.formalizer)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_state(app)
    app.state.runner.start()
    logger.info(
        "Hallucination Guard %s ready (model=%s, verify_mode=%s)",
        __version__,
        app.state.model.version if app.state.model else "none",
        app.state.runner.mode,
    )
    yield
    app.state.runner.shutdown()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Hallucination Guard",
        version=__version__,
        description=(
            "Detects hallucinated answers from AI math tutors using symbolic verification "
            "(SymPy) and a calibrated risk model, and recommends an action per student level."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["Server-Timing"] = f"app;dur={(time.perf_counter() - started) * 1000:.1f}"
        return response

    # Lazily initialize for clients that don't run the lifespan (e.g. a bare TestClient).
    @app.middleware("http")
    async def ensure_state(request: Request, call_next):
        _init_state(request.app)
        return await call_next(request)

    app.include_router(score_router)
    app.include_router(feedback_router)
    app.include_router(report_router)
    app.include_router(stream_router)

    @app.get("/health", tags=["ops"])
    def health(request: Request) -> dict:
        _init_state(request.app)
        model = request.app.state.model
        return {
            "ok": True,
            "version": __version__,
            "model_loaded": model is not None,
            "model_version": model.version if model else None,
            "verify_mode": request.app.state.runner.mode,
            "formalizer": getattr(getattr(request.app.state, "formalizer", None), "model", None),
        }

    @app.get("/v1/meta", response_model=MetaResponse, tags=["ops"])
    def meta(request: Request) -> MetaResponse:
        _init_state(request.app)
        model = request.app.state.model
        return MetaResponse(
            service="hallucination-guard",
            version=__version__,
            model=model.metadata if model else {"version": None, "kind": "evidence-prior"},
            student_levels=STUDENT_LEVELS,
            thresholds={
                level: ThresholdsOut(medium=m, high=h)
                for level in [*STUDENT_LEVELS, "default"]
                for m, h in [thresholds_for(level)]
            },
            problem_kinds=PROBLEM_KINDS,
            categories={c.code: {"label": c.label, "explanation": c.explanation} for c in CATEGORIES.values()},
            evidence_bounds=EVIDENCE_BOUNDS,
            feedback=settings.feedback_enabled,
            limits={
                "max_question_chars": settings.max_question_chars,
                "max_answer_chars": settings.max_answer_chars,
                "max_batch_items": settings.max_batch_items,
                "max_report_items": settings.max_report_items,
                "verify_timeout_s": settings.verify_timeout_s,
                "verify_mode": settings.verify_mode,
            },
        )

    return app


app = create_app()
