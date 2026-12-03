"""Symptom-match model: a transparent, count-based second opinion for the neural network.

For every disease the dataset gives P(symptom | disease): the share of that disease's rows
that list the symptom (``data/processed/disease_symptom_map.json``). For a patient we multiply
these shares over the symptoms they REPORTED and normalise across diseases::

    score(d) = prod over reported s of ( P(s | d) + smoothing )
    P(d | symptoms) = score(d) / sum of all scores

This is naive Bayes with a uniform prior that looks only at reported symptoms. Unreported
symptoms are treated as unknown, not as absent. That is the key difference from the MLP,
which has learnt that "symptom not ticked" is evidence and therefore becomes very sure of
itself on short symptom lists (e.g. "cough + high fever" -> Bronchial asthma 100%, because
asthma is the disease with the fewest other symptoms). The app averages the two models.
"""
from __future__ import annotations

import numpy as np

from src import config


def match_proba(X: np.ndarray, freq: np.ndarray, smoothing: float = config.MATCH_SMOOTHING) -> np.ndarray:
    """Return ``(n_rows, n_classes)`` probabilities for 0/1 symptom rows ``X``.

    ``freq`` is the ``(n_classes, n_symptoms)`` matrix of P(symptom | disease). Computed in log
    space for numerical stability. A row with no symptoms gets a uniform distribution.
    """
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    log_lik = X @ np.log(freq + smoothing).T  # (n_rows, n_classes)
    log_lik -= log_lik.max(axis=1, keepdims=True)
    p = np.exp(log_lik)
    return p / p.sum(axis=1, keepdims=True)


def blend(p_mlp: np.ndarray, p_match: np.ndarray, w_mlp: float = config.ENSEMBLE_MLP_WEIGHT) -> np.ndarray:
    """Weighted average of the two models' probabilities (broadcasts over leading axes)."""
    return w_mlp * p_mlp + (1.0 - w_mlp) * p_match
