"""Tests pour le module de choix et d'évaluation du seuil de décision."""

import numpy as np
import pytest

from anomaly_qc.evaluation.threshold import (
    cost_optimal_threshold,
    error_rates,
    expected_cost,
)

SCORES = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
LABELS = np.array([0, 0, 0, 1, 1])


def test_error_rates_perfect_separation() -> None:
    """Un seuil à 0,5 sépare parfaitement les deux groupes."""
    fnr, fpr = error_rates(SCORES, LABELS, threshold=0.5)
    assert (fnr, fpr) == (0.0, 0.0)


def test_error_rates_missed_defect() -> None:
    """Un seuil à 0,85 rate le défaut à 0,8."""
    fnr, fpr = error_rates(SCORES, LABELS, threshold=0.85)
    assert fnr == 0.5
    assert fpr == 0.0


def test_error_rates_inclusive_threshold() -> None:
    """Un seuil à 0,2 rejette les normales à 0,2 et 0,3 (rappel : >=)."""
    fnr, fpr = error_rates(SCORES, LABELS, threshold=0.2)
    assert fnr == 0.0
    assert fpr == pytest.approx(2 / 3)


def test_expected_cost() -> None:
    """Avec seuil 0,85, prevalence=0.01 et cost_ratio=50, le coût vaut 0,25."""
    cost = expected_cost(
        SCORES,
        LABELS,
        threshold=0.85,
        prevalence=0.01,
        cost_ratio=50.0,
    )
    assert cost == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("scores", "labels"),
    [
        ([0.1, 0.2, 0.3], [0, 0, 0]),
        ([0.8, 0.9], [1, 1]),
    ],
)
def test_error_rates_rejects_single_class(
    scores: list[float], labels: list[int]
) -> None:
    """Une seule classe présente lève une ValueError explicite."""
    with pytest.raises(ValueError, match="au moins une"):
        error_rates(scores, labels, threshold=0.5)


@pytest.mark.parametrize("bad_prevalence", [0.0, 1.0, -0.1])
def test_expected_cost_rejects_invalid_prevalence(bad_prevalence: float) -> None:
    """Une prevalence hors de ]0, 1[ lève une ValueError explicite."""
    with pytest.raises(ValueError, match="prevalence"):
        expected_cost(
            SCORES,
            LABELS,
            threshold=0.5,
            prevalence=bad_prevalence,
            cost_ratio=50.0,
        )


def test_cost_optimal_threshold_separable() -> None:
    """Scores séparables : le seuil optimal est le milieu 0,55, pour un coût nul."""
    threshold, cost = cost_optimal_threshold(SCORES, LABELS)
    assert threshold == pytest.approx(0.55)
    assert cost == pytest.approx(0.0)


def test_cost_optimal_threshold_follows_cost_ratio() -> None:
    """Avec chevauchement, un coût élevé pour les défauts fait baisser le seuil."""
    scores = [0.1, 0.2, 0.6, 0.5, 0.9]
    labels = [0, 0, 0, 1, 1]

    low_ratio_threshold, _ = cost_optimal_threshold(
        scores, labels, prevalence=0.01, cost_ratio=1.0
    )
    high_ratio_threshold, _ = cost_optimal_threshold(
        scores, labels, prevalence=0.01, cost_ratio=1000.0
    )

    assert low_ratio_threshold == pytest.approx(0.75)
    assert high_ratio_threshold == pytest.approx(0.35)


@pytest.mark.parametrize("bad_prevalence", [0.0, 1.0, -0.1])
def test_cost_optimal_threshold_rejects_invalid_prevalence(
    bad_prevalence: float,
) -> None:
    """Une prévalence invalide remonte la ValueError de expected_cost."""
    with pytest.raises(ValueError, match="prevalence"):
        cost_optimal_threshold(
            SCORES,
            LABELS,
            prevalence=bad_prevalence,
            cost_ratio=50.0,
        )
