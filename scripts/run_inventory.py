"""Point d'entrée en ligne de commande pour générer l'inventaire MVTec AD.

Affiche l'inventaire dans le terminal et l'écrit au format CSV.

Exemple :

    uv run python scripts/run_inventory.py --categories carpet screw
"""

import argparse
from pathlib import Path

from anomaly_qc.data.inventory import build_inventory


def parse_args() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande.

    Returns:
        Arguments analysés : ``root`` (Path), ``categories`` (list[str]) et
        ``output`` (Path).
    """
    parser = argparse.ArgumentParser(
        description="Génère l'inventaire du dataset MVTec AD."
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
        help="Catégories à inventorier (défaut : carpet hazelnut screw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/inventory.csv"),
        help="Chemin du fichier CSV de sortie (défaut : reports/inventory.csv).",
    )
    return parser.parse_args()


def main() -> None:
    """Construit l'inventaire, l'affiche puis l'écrit en CSV.

    Raises:
        ValueError: Propagée depuis ``build_inventory`` si le dataset est
            incomplet ou mal structuré.
    """
    args = parse_args()
    df = build_inventory(args.root, args.categories)

    print(df.to_string(index=False))

    # Les CSV de reports/ ne sont pas versionnés : après un clone, le dossier
    # n'existe pas forcément.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Inventaire écrit dans {args.output}")


if __name__ == "__main__":
    main()
