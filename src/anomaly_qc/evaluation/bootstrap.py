"""Intervalles de confiance par bootstrap pour l'AUROC.

Les normales et les défauts sont tirés séparément (bootstrap stratifié) :
chaque échantillon garde la composition du vrai test, ce qui garantit
qu'on peut toujours y calculer une AUROC.
"""

import numpy as np
import pandas as pd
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


def _mean_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Calcule la moyenne des AUROC sur les lignes de ``scores`` (une par seed)."""
    scores = np.atleast_2d(scores)
    if scores.shape[1] != len(labels):
        raise ValueError(
            f"Formes incompatibles : scores a {scores.shape[1]} colonnes "
            f"pour {len(labels)} labels."
        )

    return float(np.mean([roc_auc_score(labels, row) for row in scores]))


def bootstrap_auroc(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    n_resamples: int = 1000,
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

    base_auroc = _mean_auroc(labels, scores)

    rng = np.random.default_rng(seed)
    boot_aurocs = []
    for _ in range(n_resamples):
        indices = stratified_resample(labels, rng)
        boot_aurocs.append(_mean_auroc(labels[indices], scores[:, indices]))

    alpha = 1 - confidence
    ci_low, ci_high = np.quantile(boot_aurocs, [alpha / 2, 1 - alpha / 2])

    return {
        "auroc": float(base_auroc),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def stack_seed_predictions(
    predictions: list[pd.DataFrame], set_name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Rassemble les prédictions de plusieurs seeds d'un même fold.

    Les lignes de ``set_name`` sont triées par chemin, pour que chaque colonne
    de ``scores`` corresponde à la même image pour toutes les seeds. On vérifie
    cet alignement au lieu de compter sur l'ordre des fichiers.

    Args:
        predictions: Un ``test_predictions.csv`` par seed, avec les colonnes
            ``set``, ``path``, ``label`` et ``score``.
        set_name: Ensemble à extraire (``"test_seen"`` ou ``"test_unseen"``).

    Returns:
        ``labels`` de forme ``(n_images,)`` et ``scores`` de forme
        ``(n_seeds, n_images)``.

    Raises:
        ValueError: Si la liste est vide, si ``set_name`` ne correspond à
            aucune ligne, ou si les seeds n'ont pas les mêmes images.
    """
    if not predictions:
        raise ValueError("La liste 'predictions' est vide.")

    filtered = [
        df[df["set"] == set_name].sort_values(by="path", ignore_index=True)
        for df in predictions
    ]

    if filtered[0].empty:
        raise ValueError(f"Aucune ligne trouvée pour le set '{set_name}'.")

    if not all(filtered[0]["path"].equals(df["path"]) for df in filtered[1:]):
        raise ValueError(f"Les colonnes 'path' diffèrent pour le set '{set_name}'.")

    labels = filtered[0]["label"].to_numpy()
    scores = np.stack([df["score"].to_numpy() for df in filtered])

    return labels, scores


def bootstrap_auroc_difference(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Calcule la différence d'AUROC entre deux modèles et son intervalle.

    Les deux modèles sont évalués sur les mêmes images, et chaque tirage
    applique les mêmes positions aux deux. Une image difficile pèse donc sur
    les deux à la fois, et cette variation commune s'annule dans la
    différence : l'intervalle est plus étroit, et plus juste, que la
    comparaison de deux intervalles séparés.

    Args:
        labels: Étiquettes du test, de forme ``(n_images,)``.
        scores_a: Scores du modèle de référence, ``(n_seeds_a, n_images)``.
        scores_b: Scores du modèle comparé, ``(n_seeds_b, n_images)``.
        n_resamples: Nombre de tirages avec remise.
        confidence: Niveau de l'intervalle (0.95 pour 95 %).
        seed: Seed du générateur, pour un intervalle reproductible.

    Returns:
        ``diff`` (AUROC moyenne de b moins celle de a, sur le vrai test),
        ``ci_low`` et ``ci_high`` (bornes de l'intervalle),
        ``prob_b_better`` (part des tirages où b fait strictement mieux) et
        ``prob_a_better`` (part des tirages où a fait strictement mieux).
        Les égalités ne comptent dans aucune des deux : leur part vaut
        ``1 - prob_b_better - prob_a_better``.

    Raises:
        ValueError: Si ``scores_a`` ou ``scores_b`` n'a pas autant de
            colonnes que ``labels`` a d'éléments.
    """
    scores_a = np.atleast_2d(scores_a)
    scores_b = np.atleast_2d(scores_b)

    base_diff = _mean_auroc(labels, scores_b) - _mean_auroc(labels, scores_a)

    rng = np.random.default_rng(seed)

    diffs: list[float] = []

    for _ in range(n_resamples):
        indices = stratified_resample(labels, rng)
        auroc_b = _mean_auroc(labels[indices], scores_b[:, indices])
        auroc_a = _mean_auroc(labels[indices], scores_a[:, indices])
        diffs.append(auroc_b - auroc_a)

    alpha = 1 - confidence
    diffs_array = np.array(diffs)
    ci_low, ci_high = np.quantile(diffs_array, [alpha / 2, 1 - alpha / 2])
    prob_a_better = np.mean(diffs_array < 0)
    prob_b_better = np.mean(diffs_array > 0)

    return {
        "diff": float(base_diff),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "prob_a_better": float(prob_a_better),
        "prob_b_better": float(prob_b_better),
    }
