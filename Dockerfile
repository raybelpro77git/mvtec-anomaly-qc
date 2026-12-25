# Image de l'API de contrôle qualité : PyTorch CPU, artefacts et poids inclus.
# Python 3.12 comme en développement ; trixie fixe aussi la version de Debian.
FROM python:3.12-slim-trixie

# Même version de uv que sur la machine de développement.
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

# Bytecode compilé à l'installation (démarrage plus rapide), copie depuis le
# cache monté (autre système de fichiers), pas de pytest ni de ruff.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

WORKDIR /app

# 1) Dépendances seules : cette couche ne change que si pyproject.toml ou
# uv.lock changent. Modifier le code ne réinstalle donc pas PyTorch.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --extra cpu

ENV PATH="/app/.venv/bin:$PATH"

# 2) Poids ResNet-18 ImageNet téléchargés pendant la construction : le
# conteneur démarre ensuite sans accès à internet.
ENV TORCH_HOME=/opt/torch
RUN python -c "from torchvision.models import ResNet18_Weights, resnet18; resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)"

# 3) Artefacts avant le code : ils changent moins souvent.
COPY artifacts/ /app/artifacts/

# 4) Le projet lui-même, puis son installation dans l'environnement.
COPY pyproject.toml uv.lock .python-version README.md /app/
COPY src/ /app/src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --extra cpu

# Le serveur ne tourne pas en root : un utilisateur sans droits particuliers.
RUN useradd --create-home api
USER api

EXPOSE 8000

# Docker interroge /health toutes les 30 s pour savoir si l'API répond.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# --host 0.0.0.0 : écoute hors du conteneur (127.0.0.1 resterait interne).
CMD ["uvicorn", "anomaly_qc.deployment.serve:app", "--host", "0.0.0.0", "--port", "8000"]
