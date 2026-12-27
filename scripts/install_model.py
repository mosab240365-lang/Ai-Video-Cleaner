"""Installs the AI model from the command line: install_model.py [MODELS_FOLDER]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cleanframe.models.manager import ModelManager  # noqa: E402

manager = ModelManager(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
for model_id in manager.models:
    if manager.status(model_id) != "installed" or not manager.verify(model_id):
        manager.install(model_id)
    if not manager.verify(model_id):
        sys.exit(f"{model_id}: verification failed")
    print(f"{model_id}: installed and verified in {manager.folder}")
