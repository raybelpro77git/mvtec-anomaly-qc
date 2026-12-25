"""Mesure réutilisable de la latence d'exécution d'une fonction.

Ce module fournit des utilitaires pour chronométrer une fonction de manière
reproductible (avec échauffement) et résumer la distribution des temps par la
médiane et le 95e centile.
"""

import time
from collections.abc import Callable

import numpy as np


def measure_latency(
    fn: Callable[[], object],
    *,
    n_warmup: int,
    n_runs: int,
) -> np.ndarray:
    """Chronomètre ``fn`` sur plusieurs appels après une phase d'échauffement.

    Les premiers appels (échauffement) sont exécutés sans être mesurés afin
    d'écarter les coûts d'initialisation (allocations mémoire, choix
    d'algorithmes PyTorch, remplissage des caches CPU).

    ``time.perf_counter`` est utilisé plutôt que ``time.time`` car c'est
    l'horloge monotone la plus précise disponible : elle ne saute jamais si
    l'heure du système change pendant la mesure.

    Args:
        fn: Fonction sans argument à chronométrer.
        n_warmup: Nombre d'appels préalables non mesurés (>= 0).
        n_runs: Nombre d'appels mesurés (>= 1).

    Returns:
        Tableau NumPy 1D contenant les durées mesurées en millisecondes.

    Raises:
        ValueError: Si ``n_warmup < 0`` ou ``n_runs < 1``.
    """
    if n_warmup < 0:
        raise ValueError(f"n_warmup doit être >= 0 (reçu : {n_warmup}).")
    if n_runs < 1:
        raise ValueError(f"n_runs doit être >= 1 (reçu : {n_runs}).")

    # Échauffement : appels initiaux, plus lents que le régime normal.
    for _ in range(n_warmup):
        fn()

    times_ms = np.empty(n_runs, dtype=np.float64)
    for i in range(n_runs):
        start = time.perf_counter()
        fn()
        times_ms[i] = (time.perf_counter() - start) * 1000.0

    return times_ms


def summarize_latency(times_ms: np.ndarray) -> dict[str, float]:
    """Résume des temps d'exécution en millisecondes par médiane et 95e centile.

    La médiane décrit le cas typique sans être biaisée par un ralentissement
    ponctuel du système d'exploitation. Le 95e centile (p95) décrit le cas lent
    mais réaliste à respecter en production.

    Args:
        times_ms: Tableau des durées mesurées en millisecondes.

    Returns:
        Dictionnaire contenant ``median_ms`` et ``p95_ms`` en flottants Python.

    Raises:
        ValueError: Si ``times_ms`` est vide.
    """
    if times_ms.size == 0:
        raise ValueError("Aucune durée à résumer : times_ms est vide.")

    return {
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
    }
