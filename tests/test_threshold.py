"""Tests pour le module de choix et d'évaluation du seuil de décision."""

import numpy as np
import pytest

from anomaly_qc.evaluation.threshold import (
    bootstrap_thresholds,
    cost_optimal_threshold,
    error_rates,
    expected_cost,
)

SCORES = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
LABELS = np.array([0, 0, 0, 1, 1])


def _bootstrap(
    scores: np.ndarray | list[float] = SCORES,
    labels: np.ndarray | list[int] = LABELS,
    **kwargs: int,
) -> np.ndarray:
    """Appelle bootstrap_thresholds avec l'hypothèse de coût principale."""
    return bootstrap_thresholds(
        scores, labels, prevalence=0.01, cost_ratio=50.0, **kwargs
    )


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


def test_bootstrap_thresholds_shape() -> None:
    """Renvoie autant de seuils que de tirages demandés."""
    thresholds = _bootstrap(n_resamples=50)
    assert thresholds.shape == (50,)


def test_bootstrap_thresholds_reproducible() -> None:
    """Deux appels avec la même graine donnent exactement les mêmes seuils."""
    first = _bootstrap(n_resamples=50, seed=42)
    second = _bootstrap(n_resamples=50, seed=42)
    np.testing.assert_array_equal(first, second)


def test_bootstrap_thresholds_perfect_separation() -> None:
    """Sur des scores séparés, tous les seuils restent entre 0,3 et 0,8."""
    thresholds = _bootstrap(n_resamples=100)
    assert np.all((thresholds > 0.3) & (thresholds < 0.8))


def test_bootstrap_thresholds_rejects_invalid_n_resamples() -> None:
    """Un nombre de tirages inférieur à 1 lève une ValueError explicite."""
    with pytest.raises(ValueError, match="n_resamples"):
        _bootstrap(n_resamples=0)


def test_bootstrap_thresholds_accepts_lists() -> None:
    """La fonction accepte des listes Python comme entrées."""
    thresholds = _bootstrap(SCORES.tolist(), LABELS.tolist(), n_resamples=50)
    assert thresholds.shape == (50,)
