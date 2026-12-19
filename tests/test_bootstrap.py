"""Tests du bootstrap stratifié utilisé pour les intervalles de confiance."""

import numpy as np
import pytest

from anomaly_qc.evaluation.bootstrap import stratified_resample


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
def test_stratified_resample_rejects_missing_class(labels: list[int]) -> None:
    """Un test sans défaut est refusé avec un message clair."""
    labels = np.array([0, 0, 0])
    rng = np.random.default_rng(0)

    with pytest.raises(ValueError, match="au moins une normale"):
        stratified_resample(labels, rng)
