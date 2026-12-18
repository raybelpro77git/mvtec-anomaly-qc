"""Tests de la traçabilité (tracking.py)."""

from pathlib import Path

from anomaly_qc.tracking import file_sha256, git_info


def test_file_sha256_known_vector(tmp_path: Path) -> None:
    """Vérifie l'empreinte de "abc" contre la valeur de référence de la norme.

    Comparer à une valeur officielle, et non à la sortie actuelle de la
    fonction, prouve que le calcul est juste, pas seulement qu'il est stable.
    Le chemin est aussi passé en str, comme le permet la signature.
    """
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    assert file_sha256(sample) == expected
    assert file_sha256(str(sample)) == expected


def test_git_info_format() -> None:
    """Vérifie la forme du commit et le type de dirty dans le vrai dépôt.

    Le commit change à chaque fois, sa forme non : 40 caractères
    hexadécimaux. Fonctionne aussi dans la CI, qui travaille dans un clone.
    """
    info = git_info()

    # Le type d'abord : sur autre chose qu'une chaîne, len() donnerait une
    # erreur moins claire.
    assert isinstance(info["commit"], str)
    assert len(info["commit"]) == 40
    assert set(info["commit"]) <= set("0123456789abcdef")
    assert isinstance(info["dirty"], bool)
