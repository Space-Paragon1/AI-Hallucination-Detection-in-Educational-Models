"""Central, environment-driven settings.

Every knob the service exposes lives here so deployments can be configured without code
changes. All variables use the ``HG_`` prefix.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    model_path: Path
    feedback_path: Path
    # Off where nothing written to disk lasts (a serverless host): better no question than a lost answer.
    feedback_enabled: bool = True
    cors_origins: list[str] = field(default_factory=list)
    max_question_chars: int = 2_000
    max_answer_chars: int = 6_000
    max_batch_items: int = 100
    max_report_items: int = 500
    # "process": verification runs in a worker pool and is killed after verify_timeout_s.
    # "inline": runs in the request thread (tests, notebooks, single-user CLI use).
    verify_mode: str = "process"
    verify_timeout_s: float = 5.0
    verify_workers: int = 2
    # Word problems via LLM formalization (services/formalizer.py): off unless a model is set.
    # A claude-* model needs no URL; any other needs an OpenAI-compatible one.
    formalizer_url: str = ""
    formalizer_model: str = ""
    formalizer_api_key: str = field(default="", repr=False)
    formalizer_samples: int = 3
    formalizer_min_agree: int = 3
    formalizer_timeout_s: float = 60.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        model_path=Path(os.getenv("HG_MODEL_PATH", BACKEND_DIR / "models" / "risk_model.json")),
        feedback_path=Path(os.getenv("HG_FEEDBACK_PATH", BACKEND_DIR / "data" / "feedback.jsonl")),
        feedback_enabled=os.getenv("HG_FEEDBACK", "on").strip().lower() not in ("off", "0", "false"),
        cors_origins=_env_list(
            "HG_CORS_ORIGINS",
            ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8080"],
        ),
        max_question_chars=_env_int("HG_MAX_QUESTION_CHARS", 2_000),
        max_answer_chars=_env_int("HG_MAX_ANSWER_CHARS", 6_000),
        max_batch_items=_env_int("HG_MAX_BATCH_ITEMS", 100),
        max_report_items=_env_int("HG_MAX_REPORT_ITEMS", 500),
        verify_mode=os.getenv("HG_VERIFY_MODE", "process").strip().lower(),
        verify_timeout_s=_env_float("HG_VERIFY_TIMEOUT_S", 5.0),
        verify_workers=_env_int("HG_VERIFY_WORKERS", 2),
        formalizer_url=os.getenv("HG_FORMALIZER_URL", "").strip(),
        formalizer_model=os.getenv("HG_FORMALIZER_MODEL", "").strip(),
        formalizer_api_key=os.getenv("HG_FORMALIZER_API_KEY", ""),
        formalizer_samples=_env_int("HG_FORMALIZER_SAMPLES", 3),
        formalizer_min_agree=_env_int("HG_FORMALIZER_MIN_AGREE", 3),
        formalizer_timeout_s=_env_float("HG_FORMALIZER_TIMEOUT_S", 60.0),
    )
