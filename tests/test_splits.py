"""Tests du découpage MVTec AD : partition, reproductibilité et absence de fuite.

Deux familles de tests :
- les tests du code (split_files, assign_roles, build_fold,
  build_production_split), sur des données synthétiques. Ceux d'assign_roles
  vérifient aussi le découpage par source : test/good est réparti entre
  entraînement, validation et test, et train/good
  ne va jamais au test, pour éviter le raccourci "dossier test/ = défaut" ;
- les tests des fichiers de splits/ réellement commités, qui tournent aussi
  dans la CI puisque les JSON sont versionnés (les images, elles, ne le sont pas).
"""

import json
from pathlib import Path

import pytest
from PIL import Image

from anomaly_qc.data.splits import (
    assign_roles,
    build_fold,
    build_production_split,
    split_files,
)

# Chemin calculé depuis ce fichier, et non depuis le dossier courant : les
# tests trouvent splits/ quel que soit l'endroit d'où pytest est lancé.
SPLITS_DIR = Path(__file__).resolve().parent.parent / "splits"
# Folds et fichiers de production sont testés séparément : seuls les folds
# ont un type tenu à l'écart (held_out).
SPLIT_FILES = sorted(SPLITS_DIR.glob("*/fold_*.json"))
PRODUCTION_FILES = sorted(SPLITS_DIR.glob("*/production.json"))


@pytest.fixture
def fake_mvtec_multi(tmp_path: Path) -> Path:
    """Crée une mini-catégorie MVTec AD avec trois types de défauts.

    Contrairement à fake_mvtec (conftest.py), elle a plusieurs types de
    défauts : un fold a besoin d'au moins un type vu et d'un type retiré.
    Pas de masques : assign_roles ne lit que les images.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.

    Returns:
        La racine du mini dataset, à utiliser avec la catégorie "toy".
    """
    toy = tmp_path / "toy"

    train_good = toy / "train" / "good"
    test_good = toy / "test" / "good"
    train_good.mkdir(parents=True)
    test_good.mkdir(parents=True)

    for i in range(10):
        Image.new("RGB", (8, 8)).save(train_good / f"{i:03d}.png")

    for i in range(4):
        Image.new("RGB", (8, 8)).save(test_good / f"{i:03d}.png")

    # 5 images par type : round(5 * 0.2) = 1, donc chaque type a au moins
    # une image en entraînement, en validation et en test.
    for defect in ("cut", "hole", "print"):
        defect_dir = toy / "test" / defect
        defect_dir.mkdir(parents=True)
        for i in range(5):
            Image.new("RGB", (8, 8)).save(defect_dir / f"{i:03d}.png")

    return tmp_path


def test_split_files_partition() -> None:
    """split_files répartit chaque fichier dans une et une seule partie."""
    files = [f"{i:03d}.png" for i in range(17)]
    train, val, test = split_files(files, val_frac=0.2, test_frac=0.2, seed=42)

    # 1. Les tailles attendues (round(17 * 0.2) = 3 pour val et test, reste 11 pour train)
    assert len(train) == 11
    assert len(val) == 3
    assert len(test) == 3

    # 2. Aucun chevauchement entre les trois ensembles
    train_set, val_set, test_set = set(train), set(val), set(test)
    assert not (train_set & val_set)
    assert not (train_set & test_set)
    assert not (val_set & test_set)

    # 3. Aucune perte : l'union redonne exactement la liste de départ.
    # Avec les tailles (11 + 3 + 3 = 17), cela exclut aussi tout doublon.
    assert (train_set | val_set | test_set) == set(files)


def test_split_files_is_deterministic() -> None:
    """Même graine, même découpage, quel que soit l'ordre de la liste reçue."""
    # Liste volontairement désordonnée : sur une liste déjà triée, un tri en
    # place (files.sort()) ne serait pas détecté par le point 3.
    files = [f"{i:03d}.png" for i in reversed(range(17))]
    original = list(files)

    first = split_files(files, val_frac=0.2, test_frac=0.2, seed=42)
    second = split_files(files, val_frac=0.2, test_frac=0.2, seed=42)
    other = split_files(files, val_frac=0.2, test_frac=0.2, seed=0)

    # 1. Même graine, même résultat (les 3 listes sont strictement identiques)
    assert first == second

    # 2. Graine différente, résultat différent (comparaison sur la liste de validation).
    # Prouve que la graine sert vraiment, et que le découpage n'est pas figé.
    assert first[1] != other[1]

    # 3. La liste passée en argument n'a pas été modifiée en place
    assert files == original

    # 4. L'ordre de la liste reçue n'influence pas le résultat : le découpage
    # est le même quel que soit l'ordre dans lequel le disque renvoie les images.
    assert split_files(sorted(files), val_frac=0.2, test_frac=0.2, seed=42) == first


# Un test par type retiré plutôt qu'une boucle : en cas d'échec, pytest
# indique quel fold fuit, et les autres sont quand même vérifiés.
@pytest.mark.parametrize("held_out", ["cut", "hole", "print"])
def test_build_fold_no_leakage(fake_mvtec_multi: Path, held_out: str) -> None:
    """Un fold n'utilise jamais une image de test pour apprendre.

    Args:
        fake_mvtec_multi: Racine du mini dataset à trois types de défauts.
        held_out: Le type de défaut retiré pour ce fold.
    """
    roles = assign_roles(fake_mvtec_multi, "toy", seed=42)
    fold = build_fold(roles, held_out)

    # 1. Rien de ce qui sert à apprendre (train/val) ne se retrouve en test
    learning = set(
        fold["train_normal"]
        + fold["val_normal"]
        + fold["train_defect"]
        + fold["val_defect"]
    )
    evaluation = set(fold["test_seen"] + fold["test_unseen"])
    assert not (learning & evaluation)

    # 2. Le type retiré n'apparaît nulle part ailleurs que dans test_unseen :
    # sinon, le « défaut jamais vu » aurait en partie été vu.
    seen_pools = fold["train_defect"] + fold["val_defect"] + fold["test_seen"]
    assert all(f"/test/{held_out}/" not in path for path in seen_pools)

    # 3. test_unseen contient exactement test/good et les 5 images du type retiré.
    # Comparaison d'ensembles complets : une image manquante comme une image
    # en trop font échouer le test.
    expected_unseen = set(roles["test_good"]) | {
        f"toy/test/{held_out}/{i:03d}.png" for i in range(5)
    }
    assert set(fold["test_unseen"]) == expected_unseen


def test_build_fold_unknown_type_raises(fake_mvtec_multi: Path) -> None:
    """Une faute de frappe sur le type retiré lève une erreur explicite.

    Args:
        fake_mvtec_multi: Racine du mini dataset à trois types de défauts.
    """
    roles = assign_roles(fake_mvtec_multi, "toy", seed=42)

    # "thred" simule une faute de frappe sur "thread" : sans erreur, on
    # obtiendrait un fold sans aucun défaut inconnu.
    with pytest.raises(ValueError, match="Type de défaut inconnu") as exc_info:
        build_fold(roles, held_out="thred")

    # Le message doit lister les types possibles, pour corriger immédiatement.
    message = str(exc_info.value)
    assert "cut" in message
    assert "hole" in message
    assert "print" in message


def test_all_folds_are_committed() -> None:
    """Les 14 folds (carpet 5, hazelnut 4, screw 5) sont bien dans splits/."""
    # Garde-fou du test suivant : si splits/ était vide, le test paramétré
    # ne tournerait sur aucun fichier et passerait sans rien vérifier.
    assert len(SPLIT_FILES) == 14


@pytest.mark.parametrize(
    "split_path", SPLIT_FILES, ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_committed_split_has_no_leakage(split_path: Path) -> None:
    """Chaque fichier de splits/ commité est cohérent et sans fuite.

    Vérifie les vrais fichiers utilisés pour l'entraînement : ils pourraient
    être faux sans bug dans le code (modification à la main, régénération
    partielle, fichier oublié d'une ancienne version).

    Args:
        split_path: Chemin d'un fichier JSON de splits/.
    """
    with open(split_path, encoding="utf-8") as f:
        data = json.load(f)

    # 1. Cohérence entre le nom du fichier et son contenu
    held_out = data["held_out"]
    assert split_path.stem == f"fold_{held_out}"

    # 2. Étanchéité stricte entre apprentissage et évaluation
    learning = set(
        data["train_normal"]
        + data["val_normal"]
        + data["train_defect"]
        + data["val_defect"]
    )
    evaluation = set(data["test_seen"] + data["test_unseen"])
    assert not (learning & evaluation)

    # 3. Le type retiré n'apparaît que dans test_unseen
    seen_pools = data["train_defect"] + data["val_defect"] + data["test_seen"]
    assert all(f"/test/{held_out}/" not in path for path in seen_pools)

    # 4. Découpage par source (raccourci du 18/12/2026) : au test, les
    # normales viennent toutes de test/good, prises dans les mêmes conditions
    # que les défauts. À l'entraînement, il y en a aussi, pour que le dossier
    # ne prédise plus l'étiquette ; en validation, pour qu'elle puisse
    # révéler un raccourci.
    test_normals = [
        path for path in data["test_seen"] + data["test_unseen"] if "/good/" in path
    ]
    assert all("/test/good/" in path for path in test_normals)
    assert any("/test/good/" in path for path in data["train_normal"])
    assert any("/test/good/" in path for path in data["val_normal"])


def test_assign_roles_splits_good_by_source(fake_mvtec_multi: Path) -> None:
    """test/good est découpé entre les rôles ; train/good n'est jamais au test.

    Garde-fou du raccourci mesuré le 18/12/2026 : avec des normales venues
    seulement de train/ et des défauts venus de test/, le classifieur de la V1
    reconnaissait le dossier, pas le défaut (validation 1,00, test_seen 0,59).
    Si test/good repartait entièrement au test, ce test échouerait.

    Effectifs attendus, pour 10 images de train/good et 4 de test/good :
        - train/good : 2 en validation (round(10 × 0,2)), 8 en entraînement ;
        - test/good : 1 en validation (round(4 × 0,2)), 2 au test
          (round(4 × 0,4)), 1 en entraînement.

    Args:
        fake_mvtec_multi: Racine du mini dataset à trois types de défauts.
    """
    roles = assign_roles(fake_mvtec_multi, "toy", seed=42)
    train_normal = roles["train_normal"]
    val_normal = roles["val_normal"]
    test_good = roles["test_good"]

    # 1. Le test ne contient que des normales de test/, prises dans les mêmes
    # conditions que les défauts.
    assert all("/test/good/" in path for path in test_good)

    # 2 et 3. Les normales de test/ sont présentes à l'entraînement et en
    # validation, dans les proportions prévues. On compte dans le résultat
    # d'assign_roles, sans refaire le découpage.
    assert sum("/test/good/" in path for path in train_normal) == 1
    assert sum("/test/good/" in path for path in val_normal) == 1
    assert len(test_good) == 2
    assert len(train_normal) == 9
    assert len(val_normal) == 3

    # 4. Chaque normale a exactement un rôle : aucun doublon, aucune perte.
    all_normals = train_normal + val_normal + test_good
    assert len(all_normals) == len(set(all_normals))
    expected = {f"toy/train/good/{i:03d}.png" for i in range(10)} | {
        f"toy/test/good/{i:03d}.png" for i in range(4)
    }
    assert set(all_normals) == expected


def test_build_production_split_is_a_partition(fake_mvtec_multi: Path) -> None:
    """Les trois ensembles sont disjoints et couvrent toutes les images des rôles.

    Args:
        fake_mvtec_multi: Racine du mini dataset à trois types de défauts.
    """
    roles = assign_roles(fake_mvtec_multi, "toy", seed=42)
    split = build_production_split(roles)

    train_normal = set(split["train_normal"])
    val_normal = set(split["val_normal"])
    val_defect = set(split["val_defect"])

    # Disjoints deux à deux : aucun doublon entre la banque et la validation
    assert not (train_normal & val_normal)
    assert not (train_normal & val_defect)
    assert not (val_normal & val_defect)

    # Union égale à toutes les images des rôles : aucune perte
    all_defects = {
        path
        for splits in roles["defects"].values()
        for paths in splits.values()
        for path in paths
    }
    expected = (
        set(roles["train_normal"])
        | set(roles["val_normal"])
        | set(roles["test_good"])
        | all_defects
    )
    assert (train_normal | val_normal | val_defect) == expected

    # Les set effacent les doublons internes : on vérifie aussi les tailles.
    n_listed = sum(len(paths) for paths in split.values())
    assert n_listed == len(expected)


def test_build_production_split_bank_has_no_defect(fake_mvtec_multi: Path) -> None:
    """La banque ne contient que des images saines, et val_normal les deux sources.

    Args:
        fake_mvtec_multi: Racine du mini dataset à trois types de défauts.
    """
    roles = assign_roles(fake_mvtec_multi, "toy", seed=42)
    split = build_production_split(roles)

    assert all("/good/" in path for path in split["train_normal"])
    assert all("/good/" in path for path in split["val_normal"])
    assert any("/train/good/" in path for path in split["val_normal"])
    assert any("/test/good/" in path for path in split["val_normal"])

    # Effectifs exacts de la fixture :
    # banque = 8 + 1 + 1 = 10 images, val_normal = 2 + 2 = 4 images
    assert len(split["train_normal"]) == 10
    assert len(split["val_normal"]) == 4
    assert len(split["val_defect"]) == 15


def test_build_production_split_without_defects_raises(fake_mvtec_multi: Path) -> None:
    """Des rôles sans aucun type de défaut lèvent une ValueError.

    Args:
        fake_mvtec_multi: Racine du mini dataset à trois types de défauts.
    """
    roles = assign_roles(fake_mvtec_multi, "toy", seed=42)
    roles["defects"] = {}

    with pytest.raises(ValueError, match="Aucun type de défaut"):
        build_production_split(roles)


def test_all_production_splits_are_committed() -> None:
    """Les 3 fichiers de production (carpet, hazelnut, screw) sont dans splits/."""
    # Garde-fou du test suivant : sans fichier, le test paramétré ne
    # tournerait sur aucun cas et passerait sans rien vérifier.
    assert len(PRODUCTION_FILES) == 3


@pytest.mark.parametrize("split_path", PRODUCTION_FILES, ids=lambda p: p.parent.name)
def test_committed_production_split_is_consistent(split_path: Path) -> None:
    """Chaque production.json commité est valide et cohérent avec les folds.

    La comparaison aux folds garantit que le modèle déployé utilise le même
    découpage que celui évalué par la V3 : une régénération avec une autre
    graine, ou une modification à la main, ferait échouer ce test.

    Args:
        split_path: Chemin d'un fichier production.json dans splits/.
    """
    with open(split_path, encoding="utf-8") as f:
        data = json.load(f)

    # 1. Métadonnées
    assert data["split"] == "production"
    assert data["category"] == split_path.parent.name

    # 2. Séparation saine / val_normal (qui contient maintenant aussi train/good)
    train_normal = data["train_normal"]
    val_normal = data["val_normal"]
    val_defect = data["val_defect"]
    assert all("/good/" in path for path in train_normal)
    assert all("/good/" in path for path in val_normal)

    # 3. Les trois listes sont disjointes
    train_normal_set = set(train_normal)
    val_normal_set = set(val_normal)
    val_defect_set = set(val_defect)
    assert not (train_normal_set & val_normal_set)
    assert not (train_normal_set & val_defect_set)
    assert not (val_normal_set & val_defect_set)

    # Les set effacent les doublons : chaque liste doit déjà être sans doublon.
    assert len(train_normal) == len(train_normal_set)
    assert len(val_normal) == len(val_normal_set)
    assert len(val_defect) == len(val_defect_set)

    # 4. Cohérence avec le premier fold de la même catégorie : tous les folds
    # partagent les mêmes rôles, un seul suffit.
    fold_path = min(split_path.parent.glob("fold_*.json"))
    with open(fold_path, encoding="utf-8") as f:
        fold = json.load(f)

    # La validation du fold mélange les deux sources : sa part de test/good
    # rejoint la banque, sa part de train/good reste pour le seuil.
    fold_val_from_test = {p for p in fold["val_normal"] if "/test/good/" in p}
    fold_val_from_train = {p for p in fold["val_normal"] if "/train/good/" in p}
    fold_test_good = {p for p in fold["test_seen"] if "/good/" in p}

    assert train_normal_set == set(fold["train_normal"]) | fold_val_from_test
    assert val_normal_set == fold_val_from_train | fold_test_good
    expected_defects = {
        path
        for path in (
            fold["train_defect"]
            + fold["val_defect"]
            + fold["test_seen"]
            + fold["test_unseen"]
        )
        if "/good/" not in path
    }
    assert val_defect_set == expected_defects
