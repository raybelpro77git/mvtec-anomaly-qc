"""Tests du bootstrap stratifié utilisé pour les intervalles de confiance."""

import numpy as np
import pytest

from anomaly_qc.evaluation.bootstrap import bootstrap_auroc, stratified_resample


def test_stratified_resample_keeps_class_counts() -> None:
    """Un tirage garde le nombre de normales et de défauts du vrai test."""

    labels = np.array([0, 0, 0, 1, 1])
    rng = np.random.default_rng(0)

    indices = stratified_resample(labels, rng)

    assert len(indices) == 5
    assert (labels[indices] == 0).sum() == 3
    assert (labels[indices] == 1).sum() == 2


def test_stratified_resample_is_reproducible() -> None:
    """La même seed donne exactement les mêmes positions."""
    labels = np.array([0, 0, 0, 1, 1])

    indices_a = stratified_resample(labels, np.random.default_rng(42))
    indices_b = stratified_resample(labels, np.random.default_rng(42))

    assert np.array_equal(indices_a, indices_b)


@pytest.mark.parametrize(
    "labels",
    [np.array([0, 0, 0]), np.array([1, 1, 1])],
    ids=["sans_defaut", "sans_normale"],
)
def test_stratified_resample_rejects_missing_class(labels: np.ndarray) -> None:
    """Un test sans défaut ou sans normale est refusé avec un message clair."""
    rng = np.random.default_rng(0)

    with pytest.raises(ValueError, match="au moins une normale"):
        stratified_resample(labels, rng)


def test_bootstrap_auroc_matches_hand_example() -> None:
    """Vérifie l'AUROC de base sur l'exemple calculé à la main (5/6)."""
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([[0.1, 0.3, 0.6, 0.5, 0.9]])

    result = bootstrap_auroc(labels, scores)

    assert result["auroc"] == pytest.approx(5 / 6)


def test_bootstrap_auroc_perfect_separation() -> None:
    """Vérifie qu'une séparation parfaite donne 1.0 pour l'AUROC et les bornes."""
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([[0.1, 0.2, 0.3, 0.8, 0.9]])

    result = bootstrap_auroc(labels, scores)

    assert result["auroc"] == 1.0
    assert result["ci_low"] == 1.0
    assert result["ci_high"] == 1.0


def test_bootstrap_auroc_averages_seeds() -> None:
    """Vérifie que l'AUROC est moyennée sur les lignes (une seed=1, une seed=0)."""
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array(
        [
            [0.1, 0.2, 0.3, 0.8, 0.9],  # AUROC = 1.0
            [0.9, 0.8, 0.7, 0.2, 0.1],  # AUROC = 0.0
        ]
    )

    result = bootstrap_auroc(labels, scores)

    assert result["auroc"] == 0.5


def test_bootstrap_auroc_accepts_1d_scores() -> None:
    """Vérifie qu'un tableau 1D donne exactement le même résultat que sa version 2D."""
    labels = np.array([0, 0, 0, 1, 1])
    scores_1d = np.array([0.1, 0.3, 0.6, 0.5, 0.9])
    scores_2d = np.array([[0.1, 0.3, 0.6, 0.5, 0.9]])

    res_1d = bootstrap_auroc(labels, scores_1d, seed=0)
    res_2d = bootstrap_auroc(labels, scores_2d, seed=0)

    assert res_1d == res_2d


def test_bootstrap_auroc_rejects_shape_mismatch() -> None:
    """Vérifie qu'une ValueError explicite est levée en cas de formes incompatibles."""
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([[0.1, 0.3, 0.6, 0.5]])

    with pytest.raises(ValueError, match="Formes incompatibles"):
        bootstrap_auroc(labels, scores)
