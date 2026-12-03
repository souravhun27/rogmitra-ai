"""Unit tests for the count-based symptom-match model."""
from __future__ import annotations

import numpy as np

from src.symptom_match import blend, match_proba

FREQ = np.array([[1.0, 1.0, 0.0],   # disease A: symptoms 0 and 1
                 [1.0, 0.0, 1.0]])  # disease B: symptoms 0 and 2


def test_rows_are_probability_distributions() -> None:
    p = match_proba(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]]), FREQ)
    assert np.allclose(p.sum(1), 1.0) and (p >= 0).all()


def test_shared_symptom_is_a_tie_and_distinct_symptom_decides() -> None:
    p = match_proba(np.array([[1, 0, 0], [1, 1, 0]]), FREQ)
    assert np.isclose(p[0, 0], p[0, 1])   # unreported symptoms are unknown, not evidence
    assert p[1, 0] > 0.9


def test_blend_is_a_weighted_average() -> None:
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert np.allclose(blend(a, b, 0.5), [0.5, 0.5])
