"""Fixation des seeds, pour rendre les entraînements reproductibles."""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fixe les seeds de Python, NumPy et PyTorch (CPU et GPU).

    Chaque bibliothèque a son propre générateur : les fixer tous garantit que
    l'initialisation des poids, le mélange du DataLoader et les augmentations
    tirent la même suite de nombres d'un lancement à l'autre. À appeler au
    début du script, avant de créer le modèle et les DataLoaders : la seed
    fixe une suite de tirages, et une opération aléatoire ajoutée avant
    décalerait tous les suivants.

    Limite : sur GPU, certaines opérations de cuDNN ne sont pas
    déterministes. Deux lancements donnent des résultats quasi identiques,
    pas forcément identiques au dernier chiffre. Le mode strictement
    déterministe ralentirait l'entraînement, ce qui n'en vaut pas la peine
    ici.

    Args:
        seed: La seed commune à tous les générateurs, enregistrée dans
            MLflow avec chaque run.
    """
    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed fixe aussi les GPU ; l'appel suivant le rend explicite
    # et ne fait rien sans GPU, par exemple dans la CI.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
