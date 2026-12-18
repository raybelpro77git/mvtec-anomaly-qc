"""Traçabilité des expériences : empreintes des données, version du code, MLflow."""

import hashlib
import subprocess
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier.

    Enregistrée dans chaque run MLflow, l'empreinte du JSON de split prouve
    sur quelles images le modèle a été entraîné : la moindre modification du
    fichier donne une empreinte complètement différente.

    Le fichier est lu en octets et non en texte : l'empreinte reflète ainsi
    le fichier exactement tel qu'il est sur le disque, sans conversion des
    fins de ligne. Il est lu en entier en mémoire, ce qui convient aux
    fichiers de split (quelques Ko), pas à des fichiers de plusieurs Go.

    Args:
        path: Le chemin du fichier.

    Returns:
        L'empreinte en hexadécimal : 64 caractères de 0-9 et a-f.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_git(*args: str) -> str:
    """Lance une commande git dans le dépôt du projet et renvoie sa sortie.

    cwd = le dossier de ce fichier : git remonte les dossiers parents jusqu'au
    dépôt, quel que soit le dossier depuis lequel le script est lancé.
    La commande est passée mot par mot dans une liste, sans shell : aucun
    caractère spécial ne peut être interprété par erreur.
    """
    return subprocess.run(
        ["git", *args],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def git_info() -> dict[str, str | bool]:
    """Renvoie la version du code : le commit actuel et l'état du dépôt.

    Enregistré dans chaque run MLflow, le commit permet de retrouver le code
    exact de l'entraînement avec git checkout. Mais si des fichiers suivis
    ont été modifiés sans être commités, le code exécuté n'est pas celui du
    commit : "dirty" le signale. Les fichiers exclus de git, comme les
    scratch_*.py, ne comptent pas.

    Returns:
        Un dictionnaire avec :
            - "commit" : l'empreinte complète du commit (40 caractères) ;
            - "dirty" : True si des fichiers suivis ont des modifications
              non commitées.

    Raises:
        subprocess.CalledProcessError: Si git échoue, par exemple hors d'un
            dépôt git.
    """
    commit = _run_git("rev-parse", "HEAD")
    # Sortie vide = aucun fichier modifié ; une chaîne vide vaut False.
    dirty = bool(_run_git("status", "--porcelain"))

    return {"commit": commit, "dirty": dirty}
