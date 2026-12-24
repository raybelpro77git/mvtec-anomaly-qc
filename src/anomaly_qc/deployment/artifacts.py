"""Sauvegarde et chargement des artefacts du modèle pour le déploiement.

La configuration est enregistrée dans un JSON séparé plutôt que dans le
fichier .pt : elle reste lisible et comparable (git diff, revue) sans Python
ni PyTorch, et le seuil se vérifie d'un coup d'œil.
"""

import json
from pathlib import Path

import torch


def save_category_artifacts(out_dir: Path, memory: torch.Tensor, config: dict) -> None:
    """Enregistre la banque de mémoire et la configuration d'une catégorie.

    Args:
        out_dir: Dossier de sortie où écrire memory.pt et config.json.
        memory: Tenseur 2D représentant la banque de mémoire des patchs normaux.
        config: Dictionnaire de configuration (doit inclure au moins "feature_dim").

    Raises:
        ValueError: Si memory n'est pas un tenseur à 2 dimensions ou si
            config["feature_dim"] est absent ou ne correspond pas à la banque.
    """
    if memory.ndim != 2:
        raise ValueError(
            f"memory doit être un tenseur à 2 dimensions, reçu {memory.ndim}D "
            f"(shape={tuple(memory.shape)})."
        )

    # Échouer à la construction plutôt qu'au démarrage de l'API : la config
    # doit décrire la banque qu'elle accompagne.
    if config.get("feature_dim") != memory.shape[1]:
        raise ValueError(
            f"config['feature_dim'] ({config.get('feature_dim')}) ne correspond pas "
            f"à la banque ({memory.shape[1]} colonnes)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    # clone() : torch.save enregistre tout le stockage sous le tenseur. Une
    # vue d'une banque plus grande ferait un fichier bien plus lourd que prévu.
    torch.save(memory.detach().cpu().clone(), out_dir / "memory.pt")

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_category_artifacts(
    category_dir: Path, device: torch.device
) -> tuple[torch.Tensor, dict]:
    """Recharge la banque de mémoire et la configuration d'une catégorie.

    Args:
        category_dir: Dossier contenant memory.pt et config.json.
        device: Périphérique cible pour la banque de mémoire.

    Returns:
        Le tuple (memory, config).

    Raises:
        FileNotFoundError: Si memory.pt ou config.json est absent.
        ValueError: Si la dimension des features ne correspond pas à config["feature_dim"].
    """
    memory_path = category_dir / "memory.pt"
    config_path = category_dir / "config.json"

    for path in (memory_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Artefact introuvable : {path}. Lancez build_artifacts.py pour les générer."
            )

    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    # torch.load utilise pickle, qui peut exécuter du code caché dans le fichier ;
    # weights_only=True n'accepte que des tenseurs et des types simples.
    # Indispensable pour un fichier téléchargé depuis une release.
    memory = torch.load(memory_path, map_location=device, weights_only=True)

    expected_dim = config["feature_dim"]
    if memory.ndim != 2 or memory.shape[1] != expected_dim:
        raise ValueError(
            f"Dimension incompatible pour {memory_path} : "
            f"shape={tuple(memory.shape)}, attendu (*, {expected_dim})."
        )

    return memory, config
