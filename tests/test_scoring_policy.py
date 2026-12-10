from __future__ import annotations

import json

import pytest

from backend.app.core.analysis import analyze
from backend.app.core.config import get_settings
from backend.app.core.risk_model import FORMAT, RiskModel
from backend.app.core.scoring import EVIDENCE_BOUNDS, score, score_parts
from backend.app.policy.decision import (
    STUDENT_LEVELS,
    decide,
    guidance_for,
    policy_from_risk,
    reasons_from_analysis,
    thresholds_for,
)


def _spec(**overrides):
    spec = {
        "format": FORMAT,
        "version": "test",
        "features": ["final_fail", "hedge_count"],
        "mean": [0.0, 0.0],
        "scale": [1.0, 1.0],
        "coef": [4.0, 0.5],
        "intercept": -2.0,
        "calibration": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
    }
    spec.update(overrides)
    return spec


def test_risk_model_predicts_with_contributions():
    model = RiskModel(_spec())
    pred = model.predict({"final_fail": 1.0, "hedge_count": 2.0})
    assert 0.5 < pred.probability < 1.0
    assert pred.contributions == {"final_fail": 4.0, "hedge_count": 1.0}


@pytest.mark.parametrize(
    "bad",
    [
        {"format": "pickle"},
        {"coef": [1.0]},
        {"scale": [0.0, 1.0]},
    ],
)
def test_risk_model_rejects_invalid_specs(bad):
    with pytest.raises(ValueError):
        RiskModel(_spec(**bad))


def test_risk_model_load_failures_return_none(tmp_path):
    assert RiskModel.load(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert RiskModel.load(bad) is None
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_spec()))
    assert RiskModel.load(good).version == "test"


def test_shipped_model_matches_pipeline_features():
    """Guards against drift between the exported model and the features analyze() produces."""
    model = RiskModel.load(get_settings().model_path)
    assert model is not None, "backend/models/risk_model.json is missing; run `make train`"
    produced = set(analyze("Solve 2x + 3 = 7", "x = 2").features)
    assert set(model.features) <= produced
    assert model.metadata["kind"] == "logistic-regression+isotonic"


@pytest.mark.parametrize("verdict", list(EVIDENCE_BOUNDS))
def test_evidence_bounds_clip_model(verdict):
    lo, hi = EVIDENCE_BOUNDS[verdict]
    for intercept in (-50.0, 50.0):
        model = RiskModel(_spec(intercept=intercept, coef=[0.0, 0.0]))
        risk = score_parts(verdict, {}, model).risk
        assert lo <= risk <= hi


def test_evidence_prior_without_model():
    assert score_parts("incorrect", {}, None).risk >= 0.9
    assert score_parts("correct", {}, None).risk <= 0.25
    assert score_parts("unverified", {}, None).source == "evidence-prior"


def test_risk_is_independent_of_student_level():
    """Student level changes thresholds, never the risk itself (v0.2 counted it twice)."""
    model = RiskModel.load(get_settings().model_path)
    analysis = analyze("Solve 2x + 3 = 7", "x = 3")
    risk = score(analysis, model).risk
    decisions = {level: decide(risk, level) for level in STUDENT_LEVELS}
    assert all(d.action == "block_and_verify" for d in decisions.values())


def test_thresholds_get_stricter_for_younger_students():
    pre, calc = thresholds_for("Pre-Algebra"), thresholds_for("Calculus")
    assert pre[0] < calc[0] and pre[1] < calc[1]
    assert thresholds_for(None) == thresholds_for("unknown level") == (0.40, 0.70)
    assert thresholds_for(" pre-algebra ") == pre
    # Same risk, different action by audience.
    assert decide(0.62, "Pre-Algebra").action == "block_and_verify"
    assert decide(0.62, "Calculus").action == "ask_clarifying_or_verify"
    assert policy_from_risk(0.1) == ("low_risk", "allow")


def test_reasons_and_guidance_name_the_problem():
    analysis = analyze("Solve for y: 2y + 3 = 11", "2y = 8 -> y = 5")
    reasons = reasons_from_analysis(analysis)
    assert any("y = 4" in r or "satisfy" in r for r in reasons)
    guidance = guidance_for(analysis, "block_and_verify")
    assert "y = 4" in guidance
    ok = analyze("Solve for y: 2y + 3 = 11", "y = 4")
    assert "verified" in guidance_for(ok, "allow")


def test_unverified_answers_are_never_auto_allowed():
    model = RiskModel.load(get_settings().model_path)
    analysis = analyze("A shirt costs $40 and is 25% off. What is the sale price?", "The sale price is $30. Definitely correct.")
    assert analysis.verdict == "unverified"
    for m in (model, None, RiskModel(_spec(intercept=-50.0, coef=[0.0, 0.0]))):
        risk = score(analysis, m).risk
        for level in [*STUDENT_LEVELS, None]:
            assert decide(risk, level).action != "allow"


# --- Review section: orders unverified answers inside their band ---------------------------------


def _review(coef_len: float = 1.0) -> dict:
    return {
        "features": ["answer_len_log", "has_final_marker"],
        "mean": [5.0, 0.5],
        "scale": [1.0, 0.5],
        "coef": [coef_len, -0.5],
        "intercept": 0.5,
        "calibration": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
    }


def test_review_section_orders_unverified_answers_inside_the_band():
    model = RiskModel(_spec(review=_review()))
    assert model.review is not None and model.review.version == "test"
    lo, hi = EVIDENCE_BOUNDS["unverified"]
    short = score_parts("unverified", {"answer_len_log": 3.0, "has_final_marker": 1.0}, model)
    long = score_parts("unverified", {"answer_len_log": 8.0, "has_final_marker": 0.0}, model)
    assert lo <= short.risk < long.risk <= hi
    assert short.source == long.source == "review-model+evidence"
    assert long.risk == pytest.approx(lo + (hi - lo) * long.model_risk, abs=1e-4)
    # Verified answers are scored by the risk model, not the review section.
    assert score_parts("incorrect", {"final_fail": 1.0}, model).source == "model+evidence"
    # Without a review section, unverified answers are clipped into the band as before.
    plain = score_parts("unverified", {"answer_len_log": 8.0}, RiskModel(_spec()))
    assert plain.source == "model+evidence" and lo <= plain.risk <= hi


def test_review_section_never_changes_the_action():
    model = RiskModel(_spec(review=_review(coef_len=50.0)))
    for length in (0.0, 5.0, 20.0):
        risk = score_parts("unverified", {"answer_len_log": length}, model).risk
        for level in [*STUDENT_LEVELS, None]:
            assert decide(risk, level).action == "ask_clarifying_or_verify"


def test_shipped_review_section_is_trained_on_real_solutions():
    model = RiskModel.load(get_settings().model_path)
    assert model.review is not None
    assert "ProcessBench dev" in model.review.spec["training"]["data"]
    assert model.review.spec["metrics"]["cv_auroc_unverified"] > 0.6


def test_feature_reasons_follow_the_side_of_the_average():
    analysis = analyze("A shirt costs $40 and is 25% off. What is the sale price?", "The sale price is $30.")
    assert analysis.verdict == "unverified"
    long = reasons_from_analysis(analysis, {"answer_len_log": 1.0}, {"answer_len_log": 2.0})
    short = reasons_from_analysis(analysis, {"answer_len_log": 1.0}, {"answer_len_log": -2.0})
    assert any("long" in r for r in long) and not any("little or no work" in r for r in long)
    assert any("little or no work" in r for r in short)
    # Older callers without standardized values read each feature on the side its text describes.
    assert any("little or no work" in r for r in reasons_from_analysis(analysis, {"n_steps_log": 1.0}))


def test_attach_review_carries_the_section_over_without_processbench(tmp_path, monkeypatch):
    from experiments import train_review

    current = tmp_path / "risk_model.json"
    current.write_text(json.dumps(_spec(review={**_review(), "training": {"data": "ProcessBench dev"}, "metrics": {}})))
    monkeypatch.setattr(train_review, "available", lambda: False)
    spec = train_review.attach_review(_spec(), current)
    assert spec["review"]["coef"] == _review()["coef"]
    assert "carried over" in spec["review"]["training"]["note"]
