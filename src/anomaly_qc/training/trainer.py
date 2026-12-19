"""Entraînement du classifieur de la V1 : loss pondérée, époques, évaluation."""

import copy
from collections import Counter

import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader


def compute_class_weights(
    samples: list[tuple[str, int]], num_classes: int = 2
) -> torch.Tensor:
    """Calcule les poids de classes "balanced" à partir des étiquettes.

    Chaque classe reçoit le poids total / (num_classes × effectif de la classe),
    la même formule que class_weight="balanced" de scikit-learn. Passés à
    nn.CrossEntropyLoss(weight=...), ces poids compensent le déséquilibre :
    sans eux, le modèle aurait intérêt à répondre presque toujours "normal".

    Args:
        samples: Les couples (chemin, étiquette) de l'ensemble d'entraînement.
        num_classes: Nombre de classes ; 2 pour la V1 (normal, défaut).

    Returns:
        Un tenseur float32 de taille num_classes. Par exemple, pour carpet avec
        cut retiré (224 normales, 44 défauts) : tensor([0.5982, 3.0455]).

    Raises:
        ValueError: Si une étiquette sort de 0..num_classes-1, ou si une classe
            n'a aucune image (son poids serait infini).
    """
    counts = Counter(label for _, label in samples)
    total = len(samples)

    # Une étiquette hors limites serait ignorée par la boucle ci-dessous, mais
    # comptée dans total : elle fausserait tous les poids sans rien signaler.
    unexpected = set(counts) - set(range(num_classes))
    if unexpected:
        raise ValueError(f"Étiquettes inattendues : {sorted(unexpected)}")

    weights = []
    for cls in range(num_classes):
        count = counts.get(cls, 0)
        if count == 0:
            raise ValueError(
                f"La classe {cls} n'a aucune image dans samples ; impossible de calculer son poids."
            )
        weights.append(total / (num_classes * count))

    # float32 : le type attendu par CrossEntropyLoss, qui refuserait du float64.
    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    freeze_backbone: bool = False,
) -> float:
    """Entraîne le modèle sur une époque et renvoie la loss moyenne de l'époque.

    Args:
        model: Le classifieur à entraîner, déjà sur device.
        loader: Le DataLoader d'entraînement, qui renvoie (images, étiquettes).
        criterion: La loss, par exemple nn.CrossEntropyLoss avec poids de classes.
        optimizer: L'optimiseur des paramètres entraînables.
        device: Le périphérique de calcul (cuda ou cpu).
        freeze_backbone: True si le backbone est gelé ; le modèle reste alors
            en mode eval() pour que les BatchNorm ne bougent pas.

    Returns:
        La moyenne des loss de batch, pondérée par la taille des batchs. Avec
        des poids de classes, chaque loss de batch est elle-même une moyenne
        pondérée par classe : la valeur sert à suivre l'apprentissage, pas à
        donner une loss exacte par image.
    """
    # Backbone gelé : en mode train(), les BatchNorm mettraient à jour leurs
    # statistiques à chaque batch, et le backbone "gelé" changerait quand même.
    # En eval(), les gradients circulent toujours vers fc, qui n'a ni
    # BatchNorm ni dropout : seule la dernière couche apprend.
    if freeze_backbone:
        model.eval()
    else:
        model.train()

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        # non_blocking : avec pin_memory=True dans le DataLoader, le transfert
        # vers le GPU se fait pendant que le CPU prépare le batch suivant.
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # set_to_none : supprime les gradients au lieu de les remettre à zéro,
        # ce qui évite une écriture mémoire inutile.
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        # Pondération par la taille du batch : le dernier batch est souvent plus
        # petit, et une moyenne des moyennes lui donnerait trop de poids.
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Évalue le modèle sans l'entraîner : loss, AUROC, scores et étiquettes.

    Args:
        model: Le classifieur à évaluer, déjà sur device.
        loader: Le DataLoader de validation ou de test, sans mélange.
        criterion: La même loss qu'à l'entraînement, pour des valeurs comparables.
        device: Le périphérique de calcul (cuda ou cpu).

    Returns:
        Un dictionnaire avec :
            - "loss" : la moyenne des loss de batch, pondérée par leur taille ;
            - "auroc" : l'AUROC image, calculée sur l'ensemble complet ;
            - "scores" : la probabilité de défaut de chaque image (numpy) ;
            - "labels" : les vraies étiquettes, dans le même ordre (numpy).
    """
    # eval() : les BatchNorm utilisent leurs statistiques mémorisées.
    # no_grad() : aucun gradient calculé, puisqu'on mesure sans apprendre.
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_scores: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    with torch.no_grad():
        for images, labels in loader:
            # Étiquettes gardées sur le CPU : elles sortent déjà du DataLoader
            # sur le CPU, inutile de les ramener du GPU après coup.
            all_labels.append(labels)

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            # Score de défaut : la probabilité de la classe 1 après softmax.
            probs = torch.softmax(logits, dim=1)[:, 1]
            all_scores.append(probs.cpu())

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    scores = torch.cat(all_scores).numpy()
    labels_np = torch.cat(all_labels).numpy()
    # AUROC calculée une seule fois sur l'ensemble complet : c'est une mesure
    # de classement entre toutes les paires (défaut, normale). Par batch, elle
    # serait indéfinie dès qu'un batch n'a qu'une classe.
    auroc = float(roc_auc_score(labels_np, scores))

    return {
        "loss": total_loss / total_samples,
        "auroc": auroc,
        "scores": scores,
        "labels": labels_np,
    }


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    epochs: int,
    patience: int = 3,
    freeze_backbone: bool = False,
) -> dict:
    """Entraîne le modèle en le validant à chaque époque, et garde le meilleur.

    La meilleure époque est celle qui a l'AUROC de validation la plus haute ;
    à AUROC égale, celle qui a la loss de validation la plus basse. Cette
    deuxième règle compte parce que l'AUROC atteint vite 1.0 et ne peut plus
    départager les époques, alors que la loss continue d'évoluer.

    L'entraînement s'arrête avant epochs si aucune époque ne bat la meilleure
    pendant patience époques consécutives (early stopping). En sortie, le
    modèle contient les poids de la meilleure époque, et non ceux de la
    dernière.

    Args:
        model: Le classifieur à entraîner, déjà sur device.
        train_loader: Le DataLoader d'entraînement (mélangé).
        val_loader: Le DataLoader de validation (non mélangé).
        criterion: La loss, la même pour l'entraînement et la validation.
        optimizer: L'optimiseur qui met à jour les poids entraînables.
        device: Le périphérique de calcul (cuda ou cpu).
        epochs: Le nombre maximal d'époques, au moins 1.
        patience: Le nombre d'époques sans amélioration toléré avant
            l'arrêt, au moins 1. Une valeur trop basse arrêterait sur une
            simple fluctuation de la validation.
        freeze_backbone: Si True, le backbone reste en mode eval pendant
            l'entraînement (BatchNorm figées), seule la tête apprend.

    Returns:
        Un dictionnaire avec :
            - "history" : une entrée par époque effectuée (epoch,
              train_loss, val_loss, val_auroc) ;
            - "best_epoch" : le numéro de la meilleure époque ;
            - "best_val_auroc" : son AUROC de validation ;
            - "best_val_loss" : sa loss de validation ;
            - "epochs_run" : le nombre d'époques effectivement réalisées ;
            - "stopped_early" : True si l'entraînement s'est arrêté avant
              epochs.

    Raises:
        ValueError: Si epochs ou patience est inférieur à 1.
    """
    if epochs < 1:
        raise ValueError(f"epochs doit valoir au moins 1, reçu {epochs}.")
    if patience < 1:
        raise ValueError(f"patience doit valoir au moins 1, reçu {patience}.")

    history: list[dict] = []
    best_val_auroc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights: dict | None = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        # Étape 1 : un passage complet sur les données d'entraînement.
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            freeze_backbone=freeze_backbone,
        )

        # Étape 2 : mesure sur la validation, sans mise à jour des poids.
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )
        val_loss = val_metrics["loss"]
        val_auroc = val_metrics["auroc"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auroc": val_auroc,
            }
        )

        # Étape 3 : garder les poids si l'époque est la meilleure jusqu'ici.
        # == entre floats : deux AUROC égales en théorie peuvent différer au
        # dernier chiffre (somme de floats dans sklearn). Sans conséquence ici :
        # on départagerait alors sur un écart d'arrondi au lieu de la loss,
        # entre deux époques quasi identiques.
        is_better = val_auroc > best_val_auroc or (
            val_auroc == best_val_auroc and val_loss < best_val_loss
        )
        if is_better:
            best_val_auroc = val_auroc
            best_val_loss = val_loss
            best_epoch = epoch
            # deepcopy : state_dict() renvoie des références vers les poids,
            # qui continueraient de changer pendant les époques suivantes.
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        marker = " *" if is_better else ""
        print(
            f"Époque {epoch}/{epochs} : train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_auroc={val_auroc:.4f}{marker}"
        )

        # Étape 4 : arrêt anticipé. >= plutôt que == par prudence : le seuil
        # ne peut pas être sauté, même si l'incrémentation change un jour.
        # epoch < epochs : à la dernière époque, la boucle finit de toute façon,
        # il n'y a rien à interrompre.
        if epochs_without_improvement >= patience and epoch < epochs:
            print(
                f"Arrêt anticipé à l'époque {epoch} : aucune amélioration "
                f"depuis {patience} époques (meilleure : {best_epoch})."
            )
            break

    # Étape 5 : le modèle repart avec les poids de la meilleure époque.
    # best_weights ne peut pas être None : epochs >= 1, et la première époque
    # bat toujours l'AUROC initiale de -1.
    model.load_state_dict(best_weights)

    # Le nombre d'époques réalisées dit à lui seul s'il y a eu arrêt anticipé,
    # sans flag à tenir à jour dans la boucle.
    epochs_run = len(history)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_auroc": best_val_auroc,
        "best_val_loss": best_val_loss,
        "epochs_run": epochs_run,
        "stopped_early": epochs_run < epochs,
    }
