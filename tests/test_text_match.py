"""Free-text symptom matching on everyday wording (what an examiner is likely to type)."""
from __future__ import annotations

import json

import pytest

from src import config
from src.text_match import SYNONYMS, extract_symptoms

VOCAB = json.loads((config.MODELS_DIR / "symptoms.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("text, expected", [
    ("I have fever and headache since 3 days", {"high fever", "headache"}),
    ("my head hurts and i feel cold", {"headache", "chills"}),
    ("stomach pain and loose motions", {"stomach pain", "diarrhoea"}),
    ("cough and cold with body pain", {"cough", "runny nose", "muscle pain"}),
    ("I have a running nose and sore throat", {"runny nose", "throat irritation"}),
    ("feeling very weak and yellow eyes", {"fatigue", "yellowing of eyes"}),
    ("burning while peeing, peeing often", {"burning micturition", "polyuria"}),
    ("I have a temperature and my joints ache", {"high fever", "joint pain"}),
])
def test_everyday_phrases_are_recognised(text: str, expected: set[str]) -> None:
    assert set(extract_symptoms(text, VOCAB)) == expected


def test_mild_fever_is_not_also_high_fever() -> None:
    assert extract_symptoms("I have a slight fever", VOCAB) == ["mild fever"]
    assert extract_symptoms("mild fever", VOCAB) == ["mild fever"]


def test_negated_mentions_are_skipped() -> None:
    assert extract_symptoms("no fever, just a rash", VOCAB) == ["skin rash"]


def test_every_synonym_points_to_a_real_symptom() -> None:
    assert set(SYNONYMS.values()) <= set(VOCAB)
