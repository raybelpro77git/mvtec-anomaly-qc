"""Tests unitaires du rendu des cartes de chaleur en images PNG."""

import io

import numpy as np
import pytest
from PIL import Image

from anomaly_qc.deployment.rendering import heatmap_to_png


def test_heatmap_to_png_returns_rgb_png_of_same_size() -> None:
    """Vérifie le format, le mode et les dimensions du PNG produit.

    On utilise une carte non carrée (20 lignes, 30 colonnes) parce que numpy
    exprime la forme en (hauteur, largeur) alors que PIL exprime ``size`` en
    (largeur, hauteur). Avec une carte carrée, une image tournée ou transposée
    par erreur passerait le test sans qu'on le voie.
    """
    heatmap = np.zeros((20, 30), dtype=np.float32)

    png = heatmap_to_png(heatmap, vmin=0.0, vmax=1.0)
    image = Image.open(io.BytesIO(png))

    assert image.format == "PNG"
    assert image.mode == "RGB"
    assert image.size == (30, 20)


def test_heatmap_to_png_uses_fixed_scale() -> None:
    """Vérifie l'application de l'échelle fixe et la saturation hors bornes.

    Les valeurs sous ``vmin`` doivent rester sombres, celles au-dessus de
    ``vmax`` doivent s'allumer, et le dépassement de ``vmax`` doit produire
    exactement le même PNG que la borne ``vmax`` elle-même (rôle de np.clip).
    """
    heatmap_10 = np.zeros((20, 30), dtype=np.float32)
    heatmap_10[5, 5] = 10.0

    png_10 = heatmap_to_png(heatmap_10, vmin=0.5, vmax=1.5)
    pixels = np.asarray(Image.open(io.BytesIO(png_10)))

    # Le pixel chaud (10.0, au-dessus de vmax) doit être plus clair qu'un
    # pixel normal (0.0, sous vmin).
    assert pixels[5, 5].sum() > pixels[0, 0].sum()

    # Une carte saturée exactement à vmax (1.5) doit donner un PNG identique.
    heatmap_15 = np.zeros((20, 30), dtype=np.float32)
    heatmap_15[5, 5] = 1.5
    png_15 = heatmap_to_png(heatmap_15, vmin=0.5, vmax=1.5)

    assert png_10 == png_15


def test_heatmap_to_png_rejects_non_2d() -> None:
    """Vérifie qu'une carte qui n'est pas en 2D lève une ValueError.

    Permet d'attraper l'erreur classique consistant à oublier le ``[0]``
    après ``upsample_maps`` (forme ``(1, 20, 30)`` au lieu de ``(20, 30)``).
    """
    heatmap = np.zeros((1, 20, 30), dtype=np.float32)

    with pytest.raises(ValueError, match="2D"):
        heatmap_to_png(heatmap, vmin=0.0, vmax=1.0)


@pytest.mark.parametrize(
    ("vmin", "vmax"),
    [(1.0, 1.0), (2.0, 1.0)],
    ids=["egales", "inversees"],
)
def test_heatmap_to_png_rejects_invalid_scale(vmin: float, vmax: float) -> None:
    """Vérifie qu'une échelle invalide (égales ou inversées) lève ValueError.

    Le cas des bornes inversées est le plus dangereux : sans cette vérification,
    il ne lèverait aucune erreur, et l'échelle à l'envers assombrirait les
    défauts sans que personne s'en rende compte.

    Args:
        vmin: Borne inférieure de l'échelle testée.
        vmax: Borne supérieure, égale à vmin ou plus petite que lui.
    """
    heatmap = np.zeros((20, 30), dtype=np.float32)

    with pytest.raises(ValueError, match="vmax"):
        heatmap_to_png(heatmap, vmin=vmin, vmax=vmax)
