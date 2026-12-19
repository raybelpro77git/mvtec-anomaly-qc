"""Intervalles de confiance par bootstrap pour l'AUROC.

Les normales et les défauts sont tirés séparément (bootstrap stratifié) :
chaque échantillon garde la composition du vrai test, ce qui garantit
qu'on peut toujours y calculer une AUROC.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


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


def bootstrap_auroc(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    n_resamples: int = 100,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Calcule l'AUROC moyenne sur les seeds et son intervalle de confiance.

    À chaque tirage, les mêmes positions sont appliquées aux scores de
    toutes les seeds, qui sont évaluées sur les mêmes images de test.
    L'intervalle reflète donc l'incertitude due à l'échantillon de test,
    pas celle due à l'entraînement.

    Args:
        labels: Étiquettes du test, de forme ``(n_images,)``.
        scores: Scores de forme ``(n_seeds, n_images)``, une ligne par seed.
            Un tableau à une dimension est traité comme une seule seed.
        n_resamples: Nombre de tirages avec remise.
        confidence: Niveau de l'intervalle (0.95 pour 95 %).
        seed: Seed du générateur, pour un intervalle reproductible.

    Returns:
        ``auroc`` (moyenne des seeds sur le vrai test), ``ci_low`` et
        ``ci_high`` (bornes de l'intervalle).

    Raises:
        ValueError: Si ``scores`` n'a pas autant de colonnes que ``labels``
            a d'éléments.
    """
    scores = np.atleast_2d(scores)
    if scores.shape[1] != len(labels):
        raise ValueError(
            f"Formes incompatibles : scores a {scores.shape[1]} colonnes "
            f"pour {len(labels)} labels."
        )

    base_auroc = np.mean([roc_auc_score(labels, row) for row in scores])

    rng = np.random.default_rng(seed)
    boot_aurocs = []
    for _ in range(n_resamples):
        indices = stratified_resample(labels, rng)
        mean_auroc = np.mean(
            [roc_auc_score(labels[indices], row[indices]) for row in scores]
        )
        boot_aurocs.append(mean_auroc)

    alpha = 1 - confidence
    ci_low, ci_high = np.quantile(boot_aurocs, [alpha / 2, 1 - alpha / 2])

    return {
        "auroc": float(base_auroc),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }
