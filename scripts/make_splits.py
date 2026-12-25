"""Point d'entrée en ligne de commande pour générer les splits JSON MVTec AD.

Écrit un fichier JSON par fold et un fichier de production par catégorie dans
splits/<catégorie>/, à versionner dans git.

Exemple :

    uv run python scripts/make_splits.py --categories carpet --seed 42
"""

import argparse
from pathlib import Path

from anomaly_qc.data.splits import write_category_splits, write_production_split


def parse_args() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande.

    Returns:
        Les arguments : root et out_dir (Path), categories (liste de str)
        et seed (int).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Génère les fichiers JSON de découpage (folds et production) pour MVTec AD."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/mvtec_ad"),
        help="Dossier racine du dataset (défaut : data/mvtec_ad).",
    )
    # Les 3 catégories du projet : une texture (carpet), un objet simple
    # (hazelnut) et un objet difficile aux petits défauts (screw).
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["carpet", "hazelnut", "screw"],
        help="Catégories à découper (défaut : carpet hazelnut screw).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("splits"),
        help="Dossier de sortie des fichiers JSON (défaut : splits).",
    )
    # Changer la graine change tout le découpage : les résultats obtenus avec
    # une autre graine ne sont plus comparables.
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Graine du tirage aléatoire (défaut : 42).",
    )
    return parser.parse_args()


def main() -> None:
    """Génère les folds et le fichier de production de chaque catégorie.

    Raises:
        ValueError: Si une catégorie n'existe pas (propagée depuis
            write_category_splits).
    """
    args = parse_args()
    all_folds: list[Path] = []
    all_prod: list[Path] = []

    for category in args.categories:
        paths = write_category_splits(args.root, category, args.out_dir, args.seed)
        for path in paths:
            print(path)
        all_folds.extend(paths)

        prod_path = write_production_split(args.root, category, args.out_dir, args.seed)
        print(prod_path)
        all_prod.append(prod_path)

    print(
        f"{len(all_folds)} folds et {len(all_prod)} fichiers de production "
        f"écrits dans {args.out_dir}/"
    )


if __name__ == "__main__":
    main()
