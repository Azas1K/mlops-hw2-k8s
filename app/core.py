"""Общая логика для REST и gRPC: метаданные, ограничение конкурентности, инференс."""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

from . import __version__
from .features import CLIENT_PARAM, FeatureError, FeatureStore, apply_features
from .model import (
    BUILD_VERSION,
    INPUT_DATATYPE,
    INPUT_NAME,
    INPUT_SHAPE,
    MODEL_NAME,
    MODEL_VERSION,
    OUTPUTS,
    PLATFORM,
    SERVED_MODEL_NAMES,
    MnistModel,
)

log = logging.getLogger("mnist.core")

SERVER_NAME = "mnist-oip-server"
MAX_INFLIGHT = int(os.environ.get("MAX_INFLIGHT", "4"))
QUEUE_TIMEOUT_S = float(os.environ.get("QUEUE_TIMEOUT_S", "2.0"))


class Overloaded(Exception):
    """Слот инференса не освободился за QUEUE_TIMEOUT_S → 503 / RESOURCE_EXHAUSTED."""


class UnknownModel(Exception):
    pass


def server_metadata() -> dict:
    # version — версия сборки образа: по ней видно обновление и откат (доп. задание 6).
    return {"name": SERVER_NAME, "version": BUILD_VERSION, "extensions": []}


def model_metadata(model: MnistModel | None = None, features: FeatureStore | None = None) -> dict:
    """Метаданные модели OIP + properties (map<string,string> в gRPC-контракте)."""
    properties = {
        "build_version": BUILD_VERSION,
        "app_version": __version__,
        "model_name": MODEL_NAME,
        "served_names": ",".join(SERVED_MODEL_NAMES),
        "feature_store": "enabled" if (features and features.enabled) else "disabled",
    }
    if model is not None:
        properties.update(
            {
                "model_path": str(model.model_path),
                "model_source": model.source,  # image | volume
                "model_sha256": model.sha256,
                "hf_repo": str(model.metadata.get("hf_repo", "")),
                "hf_revision": str(model.metadata.get("hf_revision", "")),
            }
        )
    return {
        "name": MODEL_NAME,
        "versions": [MODEL_VERSION],
        "platform": PLATFORM,
        "inputs": [{"name": INPUT_NAME, "datatype": INPUT_DATATYPE, "shape": list(INPUT_SHAPE)}],
        "outputs": [
            {"name": name, "datatype": dt, "shape": list(shape)} for name, (dt, shape) in OUTPUTS.items()
        ],
        "properties": properties,
    }


def check_model(name: str, version: str | None) -> None:
    if name not in SERVED_MODEL_NAMES:
        raise UnknownModel(f"model '{name}' is not served; available: {', '.join(repr(n) for n in SERVED_MODEL_NAMES)}")
    if version not in (None, "", MODEL_VERSION):
        raise UnknownModel(f"model '{name}' has no version '{version}'; available: '{MODEL_VERSION}'")


class InferenceEngine:
    def __init__(
        self,
        model: MnistModel,
        max_inflight: int = MAX_INFLIGHT,
        queue_timeout: float = QUEUE_TIMEOUT_S,
        features: FeatureStore | None = None,
    ):
        self.model = model
        self.features = features if features is not None else FeatureStore()
        self._slots = threading.BoundedSemaphore(max_inflight)
        self._timeout = queue_timeout

    def infer(self, pixels: np.ndarray) -> dict[str, np.ndarray]:
        """pixels: уже провалидированный float32 массив из 784 значений в [0,1]."""
        x = pixels.reshape(INPUT_SHAPE)
        if not self._slots.acquire(timeout=self._timeout):
            raise Overloaded("inference capacity exhausted, retry later")
        try:
            return self.model.predict(x)
        finally:
            self._slots.release()

    def infer_with_features(
        self, pixels: np.ndarray, client_id: str | None = None
    ) -> tuple[dict[str, np.ndarray], dict]:
        """Инференс с предобработкой по признакам клиента из базы.

        Возвращает (выходы модели, параметры ответа). Без client_id поведение
        идентично ДЗ1 и параметры пустые. Недоступная база не ломает запрос:
        в параметрах окажется features_applied=false и причина.
        """
        if client_id is None:
            return self.infer(pixels), {}
        params: dict[str, object] = {"client_id": client_id}
        try:
            feats = self.features.fetch(client_id)
        except FeatureError as e:
            log.info("features not applied for client_id=%r: %s", client_id, e)
            return self.infer(pixels), {**params, "features_applied": False, "features_status": str(e)[:256]}
        prepared = apply_features(pixels, feats)
        params.update(
            {
                "features_applied": True,
                "features_source": f"postgres:{self.features.table}",
                "feature_scale": float(feats["scale"]),
                "feature_bias": float(feats["bias"]),
                "feature_invert": bool(feats["invert"]),
            }
        )
        return self.infer(prepared), params


def request_client_id(parameters: dict | None) -> str | None:
    """Достаёт client_id из parameters запроса OIP (REST или gRPC)."""
    if not parameters:
        return None
    value = parameters.get(CLIENT_PARAM)
    if value is None:
        return None
    if isinstance(value, bool):  # bool наследует int — отдельным случаем
        return str(value).lower()
    if isinstance(value, (int, float)):
        return str(value)
    return str(value)


def service_info(model: MnistModel | None, features: FeatureStore | None) -> dict:
    """Сводка для GET /v2/info: что именно загружено и применяются ли признаки."""
    return {
        "server": SERVER_NAME,
        "build_version": BUILD_VERSION,
        "app_version": __version__,
        "ready": model is not None,
        "model": {
            "name": MODEL_NAME,
            "served_names": list(SERVED_MODEL_NAMES),
            "version": MODEL_VERSION,
            "path": str(model.model_path) if model else None,
            "source": model.source if model else None,
            "sha256": model.sha256 if model else None,
            "hf_repo": (model.metadata.get("hf_repo") if model else None),
            "hf_revision": (model.metadata.get("hf_revision") if model else None),
        },
        "feature_store": (features.status() if features is not None else {"enabled": False}),
    }


def select_outputs(requested: list[str] | None) -> list[str]:
    if not requested:
        return list(OUTPUTS)
    seen: list[str] = []
    for n in requested:
        if n not in seen:
            seen.append(n)
    return seen
