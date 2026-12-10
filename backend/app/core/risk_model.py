"""Portable risk model: calibrated logistic regression stored as JSON.

Why not a pickle? Pickles execute code on load (unsafe for shared artifacts), break across
scikit-learn versions, and are opaque in code review. A logistic regression is fully
described by a few arrays, so the model is a small JSON file that is versioned in git,
diffable, and evaluated with NumPy only. Isotonic calibration is a monotone
piecewise-linear map applied to the raw probability.

The JSON layout (written by ``experiments/train.py``)::

    {
      "format": "hallucination-guard/logreg-isotonic@1",
      "version": "...", "created_at": "...", "training": {...}, "metrics": {...},
      "features": ["final_fail", ...],
      "mean": [...], "scale": [...], "coef": [...], "intercept": 0.0,
      "calibration": {"x": [...], "y": [...]},
      "review": {...}            # optional, same layout (written by ``experiments/train_review.py``)
    }

The optional ``review`` section is a second model of the same kind, trained on real LLM solutions the
verifiers leave unverified. It only orders those answers inside their review band (see ``scoring``).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

FORMAT = "hallucination-guard/logreg-isotonic@1"


@dataclass
class Prediction:
    probability: float
    raw_probability: float
    contributions: dict[str, float]  # per-feature contribution to the logit
    standardized: dict[str, float] = field(default_factory=dict)  # (value - mean) / scale: above or below average


class RiskModel:
    def __init__(self, spec: dict):
        if spec.get("format") != FORMAT:
            raise ValueError(f"unsupported model format: {spec.get('format')!r}")
        self.spec = spec
        self.features: list[str] = list(spec["features"])
        self.mean = np.asarray(spec["mean"], dtype=float)
        self.scale = np.asarray(spec["scale"], dtype=float)
        self.coef = np.asarray(spec["coef"], dtype=float)
        self.intercept = float(spec["intercept"])
        cal = spec.get("calibration") or {}
        self.cal_x = np.asarray(cal.get("x", []), dtype=float)
        self.cal_y = np.asarray(cal.get("y", []), dtype=float)
        n = len(self.features)
        if not (len(self.mean) == len(self.scale) == len(self.coef) == n):
            raise ValueError("model arrays do not match the feature list")
        if np.any(self.scale <= 0):
            raise ValueError("model scale must be positive")
        review = spec.get("review")
        self.review: RiskModel | None = RiskModel({**review, "format": FORMAT, "version": self.version}) if review else None

    @property
    def version(self) -> str:
        return str(self.spec.get("version", "unknown"))

    @property
    def metadata(self) -> dict:
        return {
            "version": self.version,
            "kind": "logistic-regression+isotonic",
            "created_at": self.spec.get("created_at"),
            "n_features": len(self.features),
            "training": self.spec.get("training", {}),
            "metrics": self.spec.get("metrics", {}),
            "review": {k: self.spec["review"].get(k) for k in ("training", "metrics")} if self.review else None,
        }

    @classmethod
    def load(cls, path: Path) -> RiskModel | None:
        try:
            with Path(path).open(encoding="utf-8") as f:
                return cls(json.load(f))
        except FileNotFoundError:
            logger.warning("Risk model not found at %s; using evidence-only scoring.", path)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            logger.error("Risk model at %s is invalid (%s); using evidence-only scoring.", path, exc)
        return None

    def vectorize(self, features: dict[str, float]) -> np.ndarray:
        return np.array([float(features.get(name, 0.0)) for name in self.features])

    def predict(self, features: dict[str, float]) -> Prediction:
        x = (self.vectorize(features) - self.mean) / self.scale
        terms = self.coef * x
        logit = float(terms.sum() + self.intercept)
        raw = 1.0 / (1.0 + math.exp(-max(min(logit, 50.0), -50.0)))
        prob = float(np.interp(raw, self.cal_x, self.cal_y)) if len(self.cal_x) >= 2 else raw
        contributions = {name: float(t) for name, t in zip(self.features, terms, strict=True)}
        standardized = {name: float(v) for name, v in zip(self.features, x, strict=True)}
        return Prediction(min(max(prob, 0.0), 1.0), raw, contributions, standardized)
