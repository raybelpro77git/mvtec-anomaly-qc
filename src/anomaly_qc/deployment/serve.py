"""Point d'entrée Uvicorn exposant l'application FastAPI ``app``.

L'import de ce module charge les vrais artefacts et instancie le détecteur une
seule fois afin qu'Uvicorn puisse servir ``app`` immédiatement. La lecture des
réglages vit dans ``settings.py``, testé à part : personne ne doit importer ce
module, sauf Uvicorn.
"""

import os

from anomaly_qc.deployment.api import create_app
from anomaly_qc.deployment.predictor import AnomalyDetector
from anomaly_qc.deployment.settings import settings_from_env

# Construit à l'import du module pour qu'Uvicorn charge le détecteur une seule fois.
artifacts_dir, categories, device = settings_from_env(os.environ)
app = create_app(AnomalyDetector(artifacts_dir, categories, device))
