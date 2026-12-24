"""Rendu des cartes de chaleur d'anomalie en images PNG pour l'API.

Ce module convertit une carte numpy flottante en image PNG colorée en mémoire,
prête à être transportée en JSON ou affichée directement par une page de démo.
"""

import io

import matplotlib
import numpy as np
from PIL import Image

# Même palette que les figures de la V3 (visualization.py).
_COLORMAP = matplotlib.colormaps["inferno"]


def heatmap_to_png(heatmap: np.ndarray, vmin: float, vmax: float) -> bytes:
    """Convertit une carte de chaleur 2D en PNG coloré (palette inferno).

    La normalisation utilise une échelle fixe (vmin, vmax) propre à la catégorie
    plutôt que le min et le max de la carte : ainsi, une pièce sans défaut reste
    sombre et seul un vrai défaut s'allume.

    Args:
        heatmap: Carte de chaleur 2D (tableau numpy de flottants).
        vmin: Borne inférieure de l'échelle de couleur (médiane des pixels normaux).
        vmax: Borne supérieure de l'échelle de couleur (maximum observé en validation).

    Returns:
        Les octets (bytes) de l'image PNG colorée en RGB 8 bits.

    Raises:
        ValueError: Si ``heatmap`` n'est pas en 2D, ou si ``vmax <= vmin`` :
            égales, elles donneraient une division par zéro ; inversées, une
            échelle à l'envers qui assombrirait les défauts.
    """
    if heatmap.ndim != 2:
        raise ValueError(f"La carte doit être en 2D, reçu la forme {heatmap.shape}.")

    if vmax <= vmin:
        raise ValueError(
            f"vmax ({vmax}) doit être strictement supérieur à vmin ({vmin})."
        )

    # Normalisation sur l'échelle fixe [0, 1] de la catégorie.
    normalized = np.clip((heatmap - vmin) / (vmax - vmin), 0, 1)

    # Application de la palette inferno (RGBA de flottants dans [0, 1]).
    rgba = _COLORMAP(normalized)

    # Suppression du canal alpha et conversion en image RGB 8 bits.
    rgb_uint8 = (rgba[..., :3] * 255).astype(np.uint8)
    image = Image.fromarray(rgb_uint8)

    # Encodage en PNG directement en mémoire, sans écrire de fichier sur le disque.
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
