"""Entraîne le classifieur de la V1 sur tous les folds, avec plusieurs seeds.

Script mince : il lit les options, prépare la liste des runs, puis s'appuie
sur le paquet anomaly_qc pour l'entraînement et le suivi MLflow.
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Lit les options de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description=(
            "Entraîne le classifieur de la V1 sur chaque fold et chaque seed, "
            "et enregistre les runs dans MLflow."
        )
    )
    parser.add_argument(
        "--root",
        default="data/mvtec_ad",
        help="Dossier racine des images MVTec AD.",
    )
    parser.add_argument(
        "--splits-dir",
        default="splits",
        help="Dossier contenant les fichiers JSON des folds.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["carpet", "hazelnut", "screw"],
        help="Catégories à traiter.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Seeds à lancer pour chaque fold.",
    )
    parser.add_argument(
        "--experiment",
        default="v1-classifier",
        help="Nom de l'expérience MLflow.",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Gèle le backbone (ablation) ; penser alors à --lr 1e-3.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Taux d'apprentissage.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Nombre maximal d'époques.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Patience pour l'arrêt anticipé.",
    )
    return parser.parse_args()


def plan_runs(
    splits_dir: str | Path, categories: list[str], seeds: list[int]
) -> list[tuple[str, Path, int]]:
    """Liste les runs à faire : un par fold et par seed.

    Raises:
        ValueError: Si une catégorie demandée n'a aucun fichier de fold, par
            exemple à cause d'une faute de frappe : sans cette vérification,
            elle serait ignorée en silence.
    """
    runs = []
    for category in categories:
        # sorted : un ordre stable, le même à chaque lancement.
        fold_paths = sorted(Path(splits_dir, category).glob("fold_*.json"))
        if not fold_paths:
            raise ValueError(
                f"Aucun fold trouvé pour la catégorie '{category}' dans {splits_dir}."
            )
        for fold_path in fold_paths:
            for seed in seeds:
                runs.append((category, fold_path, seed))
    return runs


def main() -> None:
    """Prépare la configuration et affiche les runs prévus."""
    args = parse_args()

    # Un seul dict : passé à train_fold ET enregistré dans MLflow, pour que
    # les params enregistrés soient forcément ceux qui ont servi.
    config = {
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "freeze_backbone": args.freeze_backbone,
    }
    print(f"Configuration : {config}")
    print(f"Expérience MLflow : {args.experiment}\n")

    runs = plan_runs(args.splits_dir, args.categories, args.seeds)
    for i, (category, fold_path, seed) in enumerate(runs, start=1):
        print(f"[{i}/{len(runs)}] {category} / {fold_path.stem} / seed {seed}")

    print(f"\n{len(runs)} runs prévus.")


if __name__ == "__main__":
    main()
