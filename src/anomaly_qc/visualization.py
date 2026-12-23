"""Visualisation des cartes de chaleur et de la localisation des défauts."""

import numpy as np
from matplotlib.figure import Figure


def heatmap_figure(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    heatmaps: list[np.ndarray],
    titles: list[str],
    *,
    vmin: float,
    vmax: float,
    threshold: float | None = None,
) -> Figure:
    """Dessine une figure de comparaison avec une ligne par image et trois vues.

    L'échelle de couleur est la même pour toutes les lignes : une zone claire
    veut dire « anormal » sur chaque image, et une image normale reste sombre.

    Colonnes :
    1. L'image seule (ce que voit l'opérateur).
    2. L'image avec le contour du masque de vérité terrain (en vert).
    3. L'image avec la carte de chaleur en transparence, le contour optionnel
       du seuil (en blanc) et une croix cyan sur le pic de chaleur.

    Args:
        images: Tableaux RGB ``uint8`` de forme ``(224, 224, 3)``.
        masks: Masques booléens de forme ``(224, 224)``.
        heatmaps: Cartes de chaleur flottantes de forme ``(224, 224)``.
        titles: Titre affiché au-dessus de chaque ligne.
        vmin: Borne inférieure de l'échelle de couleur, commune à toutes les lignes.
        vmax: Borne supérieure de l'échelle de couleur, commune à toutes les lignes.
        threshold: Seuil optionnel à tracer en contour blanc sur la carte de chaleur.

    Returns:
        La figure Matplotlib indépendante (prête pour ``fig.savefig(...)``).

    Raises:
        ValueError: Si les quatre listes n'ont pas la même longueur ou sont vides.
    """
    n = len(images)
    if not (len(masks) == len(heatmaps) == len(titles) == n):
        raise ValueError(
            "Les quatre listes doivent avoir la même longueur : "
            f"images={n}, masks={len(masks)}, heatmaps={len(heatmaps)}, "
            f"titles={len(titles)}."
        )
    if n == 0:
        raise ValueError("Il faut au moins une image à afficher.")

    fig = Figure(figsize=(9, 3 * n), layout="constrained")
    axes = fig.subplots(n, 3, squeeze=False)

    im = None
    for i, (image, mask, heatmap, title) in enumerate(
        zip(images, masks, heatmaps, titles, strict=True)
    ):
        # Colonne 1 : image seule
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(title, loc="left", fontsize=9)

        # Colonne 2 : image + contour du masque (si présent)
        axes[i, 1].imshow(image)
        if mask.any():
            axes[i, 1].contour(mask, levels=[0.5], colors="lime", linewidths=1)

        # Colonne 3 : image + carte de chaleur + seuil éventuel + pic
        axes[i, 2].imshow(image)
        im = axes[i, 2].imshow(heatmap, cmap="inferno", alpha=0.5, vmin=vmin, vmax=vmax)
        if threshold is not None and heatmap.min() < threshold < heatmap.max():
            axes[i, 2].contour(
                heatmap, levels=[threshold], colors="white", linewidths=1
            )

        row, col = np.unravel_index(heatmap.argmax(), heatmap.shape)
        axes[i, 2].plot(col, row, "x", color="cyan", markersize=8)

        for ax in axes[i]:
            ax.axis("off")

    assert im is not None
    fig.colorbar(im, ax=axes[:, 2], label="distance au normal")

    return fig
