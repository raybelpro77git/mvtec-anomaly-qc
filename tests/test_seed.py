"""Tests de la fixation des seeds (seed.py)."""

import random

import numpy as np
import torch

from anomaly_qc.training.seed import set_seed


def test_set_seed_reproduces_draws() -> None:
    """La même seed redonne exactement les mêmes tirages, pour les 3 générateurs.

    Tolérance nulle pour PyTorch : la reproductibilité demande des tirages
    identiques, pas seulement proches.
    """
    set_seed(42)
    py_first = random.random()
    np_first = np.random.rand(5)
    torch_first = torch.rand(5)

    set_seed(42)
    py_second = random.random()
    np_second = np.random.rand(5)
    torch_second = torch.rand(5)

    # Les fonctions assert_* lèvent elles-mêmes l'erreur : pas d'assert devant.
    assert py_first == py_second
    np.testing.assert_array_equal(np_first, np_second)
    torch.testing.assert_close(torch_first, torch_second, rtol=0, atol=0)


def test_set_seed_depends_on_seed() -> None:
    """Deux seeds différentes donnent des tirages différents.

    Attrape une set_seed qui ignorerait son argument : elle passerait le test
    précédent, mais tous les runs auraient alors le même hasard, et les
    3 seeds par fold ne mesureraient plus rien.
    """
    set_seed(42)
    first = torch.rand(5)

    set_seed(7)
    second = torch.rand(5)

    assert not torch.equal(first, second)
