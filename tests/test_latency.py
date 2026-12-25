"""Tests unitaires pour le module anomaly_qc.evaluation.latency."""

import time

import numpy as np
import pytest

from anomaly_qc.evaluation.latency import measure_latency, summarize_latency


def test_measure_latency_counts_calls() -> None:
    """Vérifie que l'échauffement est exécuté mais exclu des mesures."""
    calls: list[int] = []
    times = measure_latency(lambda: calls.append(1), n_warmup=3, n_runs=5)

    assert len(calls) == 8
    assert times.shape == (5,)


def test_measure_latency_returns_milliseconds() -> None:
    """Vérifie que les durées renvoyées sont bien exprimées en millisecondes.

    Aucune borne haute n'est imposée : sous Linux/Windows, ``time.sleep``
    attend au moins la durée demandée, parfois davantage selon la charge
    système.
    """
    times = measure_latency(lambda: time.sleep(0.002), n_warmup=1, n_runs=5)

    assert np.median(times) >= 1.9


@pytest.mark.parametrize(
    ("n_warmup", "n_runs", "expected"),
    [(-1, 5, "n_warmup"), (0, 0, "n_runs")],
    ids=["warmup-negatif", "runs-nul"],
)
def test_measure_latency_rejects_invalid_counts(
    n_warmup: int, n_runs: int, expected: str
) -> None:
    """Vérifie qu'un nombre invalide d'échauffements ou de runs lève ValueError.

    Args:
        n_warmup: Nombre d'appels d'échauffement à tester.
        n_runs: Nombre d'appels mesurés à tester.
        expected: Sous-chaîne attendue dans le message d'erreur.
    """
    with pytest.raises(ValueError, match=expected):
        measure_latency(lambda: None, n_warmup=n_warmup, n_runs=n_runs)


def test_summarize_latency_known_values() -> None:
    """Vérifie la médiane et le 95e centile sur les entiers de 1 à 100.

    Sur ``[1, ..., 100]``, la médiane vaut 50,5 et le 95e centile interpolé
    linéairement se situe à l'indice 0,95 * 99 = 94,05, soit 95,05.
    """
    times = np.arange(1, 101, dtype=float)
    summary = summarize_latency(times)

    assert summary["median_ms"] == pytest.approx(50.5)
    assert summary["p95_ms"] == pytest.approx(95.05)


def test_summarize_latency_rejects_empty() -> None:
    """Vérifie qu'un tableau vide lève ValueError au lieu de renvoyer NaN."""
    with pytest.raises(ValueError):
        summarize_latency(np.array([]))
