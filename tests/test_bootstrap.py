"""Tests du bootstrap stratifié : intervalles de confiance de l'AUROC et de la différence entre deux modèles."""

import numpy as np
import pandas as pd
import pytest

from anomaly_qc.evaluation.bootstrap import (
    bootstrap_auroc,
    bootstrap_auroc_difference,
    stack_seed_predictions,
    stratified_resample,
)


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
    """L'AUROC de base vaut 5/6 sur l'exemple calculé à la main."""
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([[0.1, 0.3, 0.6, 0.5, 0.9]])

    result = bootstrap_auroc(labels, scores, n_resamples=100)

    assert result["auroc"] == pytest.approx(5 / 6)


def test_bootstrap_auroc_perfect_separation() -> None:
    """Une séparation parfaite donne 1.0 pour l'AUROC et les deux bornes."""
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([[0.1, 0.2, 0.3, 0.8, 0.9]])

    result = bootstrap_auroc(labels, scores, n_resamples=100)

    assert result["auroc"] == 1.0
    assert result["ci_low"] == 1.0
    assert result["ci_high"] == 1.0


def test_bootstrap_auroc_averages_seeds() -> None:
    """L'AUROC est la moyenne des seeds : une seed à 1 et une à 0 donnent 0,5."""
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array(
        [
            [0.1, 0.2, 0.3, 0.8, 0.9],  # AUROC = 1.0
            [0.9, 0.8, 0.7, 0.2, 0.1],  # AUROC = 0.0
        ]
    )

    result = bootstrap_auroc(labels, scores, n_resamples=100)

    assert result["auroc"] == 0.5


def test_bootstrap_auroc_accepts_1d_scores() -> None:
    """Des scores en 1D donnent le même résultat que leur version en 2D."""
    labels = np.array([0, 0, 0, 1, 1])
    scores_1d = np.array([0.1, 0.3, 0.6, 0.5, 0.9])
    scores_2d = np.array([[0.1, 0.3, 0.6, 0.5, 0.9]])

    res_1d = bootstrap_auroc(labels, scores_1d, seed=0, n_resamples=100)
    res_2d = bootstrap_auroc(labels, scores_2d, seed=0, n_resamples=100)

    assert res_1d == res_2d


def test_bootstrap_auroc_rejects_shape_mismatch() -> None:
    """Des scores et des labels de tailles différentes sont refusés."""
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([[0.1, 0.3, 0.6, 0.5]])

    with pytest.raises(ValueError, match="Formes incompatibles"):
        bootstrap_auroc(labels, scores, n_resamples=100)


def test_stack_seed_predictions_aligns_images() -> None:
    """Les images sont filtrées sur le bon ensemble, triées et alignées entre seeds."""
    seed_1 = pd.DataFrame(
        {
            "set": ["test_unseen", "test_unseen", "test_seen"],
            "path": ["b.png", "a.png", "a.png"],
            "label": [1, 0, 0],
            "score": [0.9, 0.2, 0.3],
        }
    )
    seed_2 = pd.DataFrame(
        {
            "set": ["test_seen", "test_unseen", "test_unseen"],
            "path": ["a.png", "a.png", "b.png"],
            "label": [0, 0, 1],
            "score": [0.35, 0.25, 0.95],
        }
    )

    labels, scores = stack_seed_predictions([seed_1, seed_2], "test_unseen")

    assert scores.shape == (2, 2)
    np.testing.assert_array_equal(labels, np.array([0, 1]))
    np.testing.assert_array_equal(
        scores,
        np.array(
            [
                [0.2, 0.9],  # seed 1 : a.png puis b.png
                [0.25, 0.95],  # seed 2 : a.png puis b.png
            ]
        ),
    )


def test_stack_seed_predictions_rejects_different_images() -> None:
    """Des seeds qui n'ont pas les mêmes images sont refusées."""
    seed_1 = pd.DataFrame(
        {
            "set": ["test_unseen", "test_unseen"],
            "path": ["a.png", "b.png"],
            "label": [0, 1],
            "score": [0.2, 0.9],
        }
    )
    seed_2 = pd.DataFrame(
        {
            "set": ["test_unseen", "test_unseen"],
            "path": ["a.png", "c.png"],
            "label": [0, 1],
            "score": [0.25, 0.95],
        }
    )

    with pytest.raises(ValueError, match="diffèrent"):
        stack_seed_predictions([seed_1, seed_2], "test_unseen")


def test_stack_seed_predictions_rejects_unknown_set() -> None:
    """Un nom d'ensemble qui ne correspond à aucune ligne est refusé."""
    seed_1 = pd.DataFrame(
        {
            "set": ["test_unseen", "test_seen"],
            "path": ["a.png", "a.png"],
            "label": [0, 0],
            "score": [0.2, 0.3],
        }
    )

    with pytest.raises(ValueError, match="Aucune ligne"):
        stack_seed_predictions([seed_1], "test_unseeen")


def test_difference_of_identical_models_is_zero() -> None:
    """Vérifie que deux modèles identiques donnent une différence nulle à chaque tirage."""
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.5, 0.9])  # AUROC = 5/6

    result = bootstrap_auroc_difference(labels, scores, scores, n_resamples=100, seed=0)

    assert result["diff"] == 0.0
    assert result["ci_low"] == 0.0
    assert result["ci_high"] == 0.0
    assert result["prob_b_better"] == 0.0
    assert result["prob_a_better"] == 0.0


def test_difference_of_perfect_against_inverted() -> None:
    """Vérifie que parfait (1) contre inversé (0) donne une différence de 1 partout."""
    labels = np.array([0, 0, 0, 1, 1])
    scores_a = np.array([0.9, 0.8, 0.7, 0.2, 0.1])  # AUROC = 0
    scores_b = np.array([0.1, 0.2, 0.3, 0.8, 0.9])  # AUROC = 1

    result = bootstrap_auroc_difference(
        labels, scores_a, scores_b, n_resamples=100, seed=0
    )

    assert result["diff"] == 1.0
    assert result["ci_low"] == 1.0
    assert result["ci_high"] == 1.0
    assert result["prob_b_better"] == 1.0
    assert result["prob_a_better"] == 0.0


def test_difference_matches_hand_example() -> None:
    """Vérifie que parfait (1) - exemple à la main (5/6) vaut 1/6."""
    labels = np.array([0, 0, 0, 1, 1])
    scores_a = np.array([0.1, 0.4, 0.6, 0.5, 0.9])  # AUROC = 5/6
    scores_b = np.array([0.1, 0.2, 0.3, 0.8, 0.9])  # AUROC = 1

    result = bootstrap_auroc_difference(
        labels, scores_a, scores_b, n_resamples=100, seed=0
    )

    assert result["diff"] == pytest.approx(1 / 6)


def test_difference_averages_seeds() -> None:
    """Vérifie que les seeds de scores_a sont moyennées et que scores_b accepte du 1D."""
    labels = np.array([0, 0, 0, 1, 1])
    perfect = np.array([0.1, 0.2, 0.3, 0.8, 0.9])  # AUROC = 1
    inverted = np.array([0.9, 0.8, 0.7, 0.2, 0.1])  # AUROC = 0

    scores_a = np.stack([perfect, inverted, perfect])  # moyenne = 2/3
    scores_b = perfect  # 1D, AUROC = 1

    result = bootstrap_auroc_difference(
        labels, scores_a, scores_b, n_resamples=100, seed=0
    )

    assert result["diff"] == pytest.approx(1 / 3)


def test_difference_rejects_shape_mismatch() -> None:
    """Vérifie qu'une ValueError est levée si scores_b n'a pas le bon nombre de colonnes."""
    labels = np.array([0, 0, 0, 1, 1])
    scores_a = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    scores_b = np.array([0.1, 0.2, 0.3, 0.8])  # 4 colonnes pour 5 labels

    with pytest.raises(ValueError, match="Formes incompatibles"):
        bootstrap_auroc_difference(labels, scores_a, scores_b, n_resamples=100, seed=0)
