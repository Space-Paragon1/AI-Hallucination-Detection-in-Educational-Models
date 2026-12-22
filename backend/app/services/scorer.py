"""Application service: request -> analysis -> risk -> decision -> response."""

from __future__ import annotations

import time
from collections import Counter

from backend.app.core.analysis import Analysis
from backend.app.core.categories import categorize, categorize_check
from backend.app.core.risk_model import RiskModel
from backend.app.core.runner import AnalysisRunner
from backend.app.core.schemas import (
    AlertOut,
    CheckOut,
    ModelOut,
    PartialResponse,
    ProblemOut,
    ScoreResponse,
    StepOut,
    ThresholdsOut,
)
from backend.app.core.scoring import score
from backend.app.policy.decision import decide, guidance_for, reasons_from_analysis
from backend.app.services.formalizer import Formalizer, check_program


class Scorer:
    def __init__(self, runner: AnalysisRunner, model: RiskModel | None, formalizer: Formalizer | None = None):
        self.runner = runner
        self.model = model
        self.formalizer = formalizer

    def _check_programs(self, pairs: list[tuple[str, str]]) -> list[dict]:
        return self.runner.call_many(check_program, pairs, lambda _q, _p, reason: {"status": "invalid", "error": reason})

    def formalized(self, question: str, answer: str, analysis: Analysis) -> Analysis:
        """Re-run the analysis of a question no verifier understood with an accepted LLM translation of it."""
        if self.formalizer is None or analysis.problem_kind != "unknown" or analysis.problem_summary.startswith("verification "):
            return analysis
        formal = self.formalizer.formalize(question, self._check_programs).for_analysis()
        return self.runner.run(question, answer, formal) if formal else analysis

    def build_response(self, analysis: Analysis, student_level: str | None, started: float, request_id: str | None) -> ScoreResponse:
        risk = score(analysis, self.model)
        decision = decide(risk.risk, student_level)
        top = dict(sorted(risk.contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8])
        return ScoreResponse(
            risk=risk.risk,
            label=decision.label,
            action=decision.action,
            verdict=analysis.verdict,
            # Feature reasons explain a high risk; when the model leans towards "right" there is none to explain.
            reasons=reasons_from_analysis(
                analysis, risk.contributions if (risk.model_risk is None or risk.model_risk >= 0.5) else None, risk.standardized
            ),
            guidance=guidance_for(analysis, decision.action),
            correction=analysis.correction,
            claimed=analysis.claimed,
            problem=ProblemOut(kind=analysis.problem_kind, domain=analysis.domain, summary=analysis.problem_summary),
            checks=[CheckOut(**c.to_dict()) for c in analysis.checks],
            categories=categorize(analysis.checks),
            steps=[StepOut(**s.to_dict()) for s in analysis.steps],
            thresholds=ThresholdsOut(medium=decision.thresholds[0], high=decision.thresholds[1]),
            model=ModelOut(
                source=risk.source,
                version=self.model.version if self.model else None,
                model_risk=risk.model_risk,
                evidence_bounds=risk.bounds,
            ),
            contributions={k: round(v, 4) for k, v in top.items()},
            features={k: round(float(v), 4) for k, v in analysis.features.items()},
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            request_id=request_id,
        )

    def score_one(self, question: str, answer: str, student_level: str | None, request_id: str | None = None) -> ScoreResponse:
        started = time.perf_counter()
        analysis = self.formalized(question, answer, self.runner.run(question, answer))
        return self.build_response(analysis, student_level, started, request_id)

    def score_partial(
        self, question: str, text: str, student_level: str | None, done: bool = False, request_id: str | None = None
    ) -> PartialResponse:
        """Streaming verification: step checks on the complete part of ``text``; the full score once ``done``."""
        started = time.perf_counter()
        pa = self.runner.run_partial(question, text, done)
        score_out = self.build_response(pa.final, student_level, started, request_id) if pa.done and pa.final else None
        recommendation = "finished" if done else ("stop" if pa.confirmed else "continue")
        return PartialResponse(
            done=done,
            recommendation=recommendation,
            checked_chars=pa.complete_chars,
            problem=ProblemOut(kind=pa.problem_kind, domain=pa.domain, summary=pa.problem_summary),
            steps=[StepOut(**s.to_dict()) for s in pa.steps],
            alerts=[
                AlertOut(**a.to_dict(), categories=[c for c in [categorize_check(a.check, "fail", a.message)] if c])
                for a in pa.alerts
            ],
            score=score_out,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            request_id=request_id,
        )

    def score_many(self, items: list[tuple[str, str, str | None]], request_id: str | None = None) -> list[ScoreResponse]:
        started = time.perf_counter()
        analyses = self.runner.run_many([(q, a) for q, a, _ in items])
        if self.formalizer is not None:
            analyses = [self.formalized(q, a, an) for an, (q, a, _) in zip(analyses, items, strict=True)]
        return [
            self.build_response(analysis, level, started, request_id)
            for analysis, (_, _, level) in zip(analyses, items, strict=True)
        ]


def summarize(results: list[ScoreResponse]) -> dict:
    return {
        "n": len(results),
        "by_action": dict(Counter(r.action for r in results)),
        "by_verdict": dict(Counter(r.verdict for r in results)),
    }
