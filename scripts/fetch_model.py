"""Обёртка над `app.fetch_model` для CI и builder-стадии Docker.

    python scripts/fetch_model.py [model_dir]

Та же логика (фиксированная ревизия HF + проверка sha256) используется
Kubernetes-Job `model-download`, который кладёт модель на PVC:
    python -m app.fetch_model --dest /models/mnist
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.fetch_model import main  # noqa: E402

model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "model")
sys.exit(main(["--dest", str(model_dir), "--metadata", str(model_dir / "metadata.json")]))
