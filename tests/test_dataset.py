"""Tests du chargement des images : load_samples, MVTecDataset et transformations."""

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from anomaly_qc.data.dataset import MVTecDataset, load_samples
from anomaly_qc.data.transforms import build_transforms


@pytest.fixture
def fake_fold(tmp_path: Path) -> Path:
    """Écrit un mini fichier de fold et renvoie son chemin.

    Le test fabrique son propre fold : son contenu est connu à l'avance, et
    les tests restent valables même si les vrais folds de splits/ changent.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.

    Returns:
        Le chemin du fichier JSON écrit.
    """
    fold = {
        "category": "toy",
        "held_out": "cut",
        "seed": 42,
        "train_normal": ["toy/train/good/000.png", "toy/train/good/001.png"],
        "train_defect": ["toy/test/hole/000.png"],
    }
    split_path = tmp_path / "fold_cut.json"
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(fold, f)
    return split_path


def test_load_samples_labels(fake_fold: Path) -> None:
    """load_samples réunit les ensembles demandés et déduit l'étiquette du chemin.

    Args:
        fake_fold: Chemin du mini fichier de fold.
    """
    samples = load_samples(fake_fold, ["train_normal", "train_defect"])

    # Comparaison à la liste complète : vérifie d'un coup les étiquettes
    # (0 pour /good/, 1 sinon), le nombre d'images et l'ordre (les ensembles
    # sont mis bout à bout dans l'ordre demandé).
    assert samples == [
        ("toy/train/good/000.png", 0),
        ("toy/train/good/001.png", 0),
        ("toy/test/hole/000.png", 1),
    ]


# Les deux cas refusés : un nom qui n'existe pas (faute de frappe) et une
# métadonnée, qui existe dans le fichier mais n'est pas un ensemble d'images.
@pytest.mark.parametrize("set_name", ["train_defects", "seed"])
def test_load_samples_unknown_set_raises(fake_fold: Path, set_name: str) -> None:
    """Un nom qui ne désigne pas un ensemble d'images lève une erreur explicite.

    Args:
        fake_fold: Chemin du mini fichier de fold.
        set_name: Le nom invalide demandé.
    """
    with pytest.raises(ValueError, match="Ensemble inconnu") as exc_info:
        load_samples(fake_fold, [set_name])

    # On ne regarde que la liste des ensembles proposés : le début du message
    # cite le nom demandé, donc contient "seed" quand c'est lui qui est testé.
    available_part = str(exc_info.value).split("Ensembles disponibles : ")[1]
    assert "train_normal" in available_part
    assert "seed" not in available_part


def test_dataset_returns_rgb_tensor(tmp_path: Path) -> None:
    """MVTecDataset renvoie un tenseur RGB prêt pour le ResNet, même depuis du gris.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.
    """
    # Image en niveaux de gris ("L", 1 canal), comme celles de screw : c'est le
    # cas où l'oubli de convert("RGB") ferait planter le réseau pré-entraîné.
    img_path = tmp_path / "toy/train/good/000.png"
    img_path.parent.mkdir(parents=True)
    Image.new("L", (32, 32)).save(img_path)

    ds = MVTecDataset(
        tmp_path,
        [("toy/train/good/000.png", 0)],
        transform=build_transforms(train=False),
    )

    image, label = ds[0]

    assert len(ds) == 1
    # 3 canaux alors que le fichier n'en a qu'un, et redimensionnée à 224 px :
    # la forme exacte attendue par le ResNet.
    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32
    assert label == 0


def test_dataset_accepts_str_root(tmp_path: Path) -> None:
    """Accepte un root en str, converti en Path dès la création du dataset.

    Sans cette conversion, self.root / rel_path échouait avec un TypeError,
    et seulement au premier chargement d'image, dans un worker du DataLoader.
    """
    img_path = tmp_path / "toy/train/good/000.png"
    img_path.parent.mkdir(parents=True)
    Image.new("L", (32, 32)).save(img_path)

    ds = MVTecDataset(str(tmp_path), [("toy/train/good/000.png", 0)])

    image, label = ds[0]

    assert len(ds) == 1
    assert image.size == (32, 32)
    assert image.mode == "RGB"
    assert label == 0
