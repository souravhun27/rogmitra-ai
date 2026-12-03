"""End-to-end test of the real trained model. Skipped automatically if training has not been run."""
from __future__ import annotations

import pytest

from src import config


@pytest.fixture()
def engine(trained_files_exist: bool):
    if not trained_files_exist:
        pytest.skip("trained model not found; run the training scripts first")
    from src.engine import DiagnosisEngine

    return DiagnosisEngine()


def test_analyze_returns_three_calibrated_probabilities_in_order(engine) -> None:
    picks = engine.symptoms[:4]
    result = engine.analyze(picks)
    assert len(result.top) == config.TOP_K_DISPLAY
    probs = [d.prob for d in result.top]
    assert probs == sorted(probs, reverse=True)
    assert all(0.0 <= d.low <= d.prob <= d.high <= 1.0 for d in result.top)
    assert result.explanation_text and result.counterfactuals is not None


def test_empty_input_raises_a_clear_error(engine) -> None:
    with pytest.raises(ValueError):
        engine.analyze([])


def test_red_flag_overrides_even_without_a_model_symptom(engine) -> None:
    result = engine.analyze([], free_text="severe chest pain")
    assert result.emergency and result.top == []


def test_single_symptom_is_flagged_as_unsure(engine) -> None:
    assert engine.analyze(engine.symptoms[:1]).is_uncertain


def test_vague_input_is_not_reported_as_near_certain(engine) -> None:
    # Before the blend the MLP said "Bronchial asthma 100%" for cough + high fever.
    result = engine.analyze(["cough", "high fever", "fatigue"])
    assert result.top[0].prob < 0.8
    assert result.is_uncertain


def test_distinctive_input_stays_confident(engine) -> None:
    result = engine.analyze(["itching", "skin rash", "nodal skin eruptions"])
    assert result.top[0].disease == "Fungal infection" and result.top[0].prob > 0.8


def test_few_symptoms_switch_to_possible_conditions_with_questions(engine) -> None:
    result = engine.analyze(["cough", "high fever"])
    assert result.limited_input
    assert len(result.possible) == config.POSSIBLE_CONDITIONS_SHOWN
    assert any(f["expected_entropy_reduction"] > 0.01 for f in result.followups)
    assert not engine.analyze(["cough", "high fever", "fatigue"]).limited_input


def test_blend_keeps_full_accuracy_on_the_test_split(engine) -> None:
    from src.preprocess import load_split

    X, y = load_split("test")
    assert (engine.predict_proba(X).argmax(1) == y).mean() >= 0.95


def test_app_never_sharpens_with_temperature_below_one(engine) -> None:
    assert engine.temperature >= config.MIN_TEMPERATURE
