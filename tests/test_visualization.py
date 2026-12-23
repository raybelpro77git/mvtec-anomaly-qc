"""Tests pour le module de visualisation des cartes de chaleur."""

import warnings

import numpy as np
import pytest

from anomaly_qc.visualization import heatmap_figure


def _make_sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construit une image, un masque avec un carré de défaut et une carte."""
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    mask = np.zeros((224, 224), dtype=bool)
    mask[80:140, 80:140] = True
    heatmap = np.random.default_rng(0).random((224, 224))
    return image, mask, heatmap


def test_heatmap_figure_layout() -> None:
    """Avec 2 lignes, la figure contient 6 cases plus 1 barre de couleur (7 axes)."""
    image, mask, heatmap = _make_sample()

    fig = heatmap_figure(
        [image, image],
        [mask, mask],
        [heatmap, heatmap],
        ["image 1", "image 2"],
        vmin=0.0,
        vmax=1.0,
        threshold=0.5,
    )

    assert len(fig.axes) == 7


def test_heatmap_figure_rejects_length_mismatch() -> None:
    """Vérifie qu'une ValueError est levée si les listes n'ont pas la même longueur."""
    image, mask, heatmap = _make_sample()

    with pytest.raises(ValueError, match="même longueur"):
        heatmap_figure(
            [image, image],
            [mask, mask],
            [heatmap, heatmap],
            ["un seul titre"],
            vmin=0.0,
            vmax=1.0,
        )


def test_heatmap_figure_rejects_empty() -> None:
    """Vérifie qu'une ValueError est levée si les listes sont vides."""
    with pytest.raises(ValueError, match="au moins"):
        heatmap_figure([], [], [], [], vmin=0.0, vmax=1.0)


def test_heatmap_figure_normal_image_without_warning() -> None:
    """Un masque vide et un seuil au-dessus du maximum n'émettent aucun avertissement."""
    image, _, heatmap = _make_sample()
    empty_mask = np.zeros((224, 224), dtype=bool)
    high_threshold = float(heatmap.max()) + 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # tout avertissement devient une erreur
        heatmap_figure(
            [image],
            [empty_mask],
            [heatmap],
            ["image normale"],
            vmin=0.0,
            vmax=1.0,
            threshold=high_threshold,
        )
