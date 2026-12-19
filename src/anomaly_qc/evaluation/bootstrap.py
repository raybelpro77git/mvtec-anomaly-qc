"""Intervalles de confiance par bootstrap pour l'AUROC.

Les normales et les défauts sont tirés séparément (bootstrap stratifié) :
chaque échantillon garde la composition du vrai test, ce qui garantit
qu'on peut toujours y calculer une AUROC.
"""

import numpy as np


def stratified_resample(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tire avec remise un échantillon stratifié et renvoie ses positions.

    Les normales et les défauts sont tirés séparément, chacun en autant
    d'exemplaires que dans ``labels``. On renvoie des positions plutôt que
    des scores, pour appliquer le même tirage aux scores de plusieurs seeds
    avec ``scores[indices]``.

    Args:
        labels: Étiquettes du test (0 = normale, 1 = défaut).
        rng: Générateur NumPy, pour que le tirage soit reproductible.

    Returns:
        Positions tirées : d'abord les normales, puis les défauts.

    Raises:
        ValueError: Si l'une des deux classes est absente.
    """

    normal_indices = np.flatnonzero(labels == 0)
    defect_indices = np.flatnonzero(labels == 1)

    if len(normal_indices) == 0 or len(defect_indices) == 0:
        raise ValueError(
            "Le jeu de labels doit contenir au moins une normale (0) "
            "et au moins un défaut (1)."
        )

    sampled_normal = rng.choice(normal_indices, size=len(normal_indices), replace=True)
    sampled_defect = rng.choice(defect_indices, size=len(defect_indices), replace=True)

    return np.concatenate([sampled_normal, sampled_defect])
