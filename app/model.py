"""Загрузка ONNX-модели MNIST и инференс.

Инференс выполняется встроенным в пакет `onnx` эталонным исполнителем
(`onnx.reference.ReferenceEvaluator`, чистый numpy) — onnxruntime и torch
не входят в список разрешённых зависимостей образа.

ДЗ2: имя модели, путь к артефакту и версия сборки задаются окружением
(в Kubernetes прилетают из ConfigMap), модель может лежать как внутри
образа (режим ДЗ1), так и на смонтированном томе (режим ДЗ2).

Переменные окружения:
  MODEL_NAME     имя модели в метаданных и в путях OIP (по умолчанию "mnist")
  MODEL_PATH     путь к файлу .onnx или к каталогу с ним на томе;
                 если не задан — модель берётся из образа (MODEL_DIR)
  MODEL_DIR      каталог модели внутри образа (по умолчанию <пакет>/../model)
  MODEL_VERSION  версия модели в метаданных OIP (по умолчанию "1")
  BUILD_VERSION / APP_VERSION  версия сборки образа (видна в метаданных)
  MODEL_NAME_COMPAT  1 (по умолчанию) — старое имя "mnist" остаётся рабочим
                 алиасом в путях OIP даже после смены MODEL_NAME
  MODEL_WAIT_TIMEOUT_S  сколько секунд ждать появления файла модели на томе
                 перед тем, как считать загрузку неудачной (по умолчанию 0)
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from . import __version__

# ---------------------------------------------------------------- конфигурация
DEFAULT_MODEL_NAME = "mnist"  # имя из ДЗ1, остаётся алиасом для обратной совместимости

MODEL_DIR = Path(os.environ.get("MODEL_DIR") or (Path(__file__).resolve().parent.parent / "model"))
MODEL_PATH = (os.environ.get("MODEL_PATH") or "").strip() or None
MODEL_NAME = (os.environ.get("MODEL_NAME") or "").strip() or DEFAULT_MODEL_NAME
MODEL_VERSION = (os.environ.get("MODEL_VERSION") or "").strip() or "1"
BUILD_VERSION = (
    (os.environ.get("BUILD_VERSION") or "").strip()
    or (os.environ.get("APP_VERSION") or "").strip()
    or __version__
)
MODEL_NAME_COMPAT = (os.environ.get("MODEL_NAME_COMPAT") or "1") == "1"
MODEL_WAIT_TIMEOUT_S = float(os.environ.get("MODEL_WAIT_TIMEOUT_S") or "0")

# Имена, по которым сервис отвечает в путях /v2/models/<name>/...
# Первое — каноническое (оно же в метаданных и в ответах).
SERVED_MODEL_NAMES: tuple[str, ...] = (MODEL_NAME,)
if MODEL_NAME_COMPAT and MODEL_NAME != DEFAULT_MODEL_NAME:
    SERVED_MODEL_NAMES = (MODEL_NAME, DEFAULT_MODEL_NAME)

# Публичный контракт (имена тензоров и границы значений) — часть API.
PLATFORM = "onnx_onnxv1"
INPUT_NAME = "input"
INPUT_DATATYPE = "FP32"
INPUT_SHAPE = (1, 1, 28, 28)
INPUT_SIZE = 1 * 1 * 28 * 28
PIXEL_MIN, PIXEL_MAX = 0.0, 1.0  # README модели: яркость масштабирована в [0, 1]
OUTPUT_LOGITS = "logits"
OUTPUT_PROBS = "probabilities"
OUTPUT_LABEL = "label"
OUTPUTS = {
    OUTPUT_LOGITS: ("FP32", (1, 10)),
    OUTPUT_PROBS: ("FP32", (1, 10)),
    OUTPUT_LABEL: ("INT64", (1,)),
}


class ModelLoadError(RuntimeError):
    pass


@dataclass
class MnistModel:
    model_path: Path
    metadata: dict
    sha256: str
    source: str  # "image" или "volume"
    proto: onnx.ModelProto
    onnx_input: str
    onnx_output: str
    _local: threading.local = field(default_factory=threading.local, repr=False)

    def _evaluator(self) -> ReferenceEvaluator:
        # ReferenceEvaluator не документирован как потокобезопасный —
        # держим по экземпляру на поток (модель весит 26 КБ).
        ev = getattr(self._local, "ev", None)
        if ev is None:
            ev = ReferenceEvaluator(self.proto)
            self._local.ev = ev
        return ev

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """x: float32 [1,1,28,28] в диапазоне [0,1]."""
        (logits,) = self._evaluator().run([self.onnx_output], {self.onnx_input: x})
        logits = np.asarray(logits, dtype=np.float32).reshape(1, 10)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)
        label = np.argmax(logits, axis=1).astype(np.int64)
        return {OUTPUT_LOGITS: logits, OUTPUT_PROBS: probs, OUTPUT_LABEL: label}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_reference_metadata() -> dict:
    """metadata.json из образа — эталон: ревизия HF, имя файла и ожидаемый sha256."""
    try:
        return json.loads((MODEL_DIR / "metadata.json").read_text())
    except (OSError, ValueError) as e:  # pragma: no cover — ломается только битый образ
        raise ModelLoadError(f"cannot read reference metadata {MODEL_DIR/'metadata.json'}: {e}") from e


def _wait_for(path: Path, timeout_s: float) -> None:
    """Том от Job может подъехать на пару секунд позже самого Pod."""
    if timeout_s <= 0 or path.exists():
        return
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(0.5)
        if path.exists():
            return


def resolve_model_file() -> tuple[Path, dict, str]:
    """Возвращает (файл модели, metadata-эталон, источник: image|volume).

    MODEL_PATH задан → модель обязана быть именно там: тихо откатываться на
    модель из образа нельзя, иначе пункт «обе реплики читают модель с тома»
    невозможно проверить. Отсутствие файла — ошибка загрузки (readiness=false).
    """
    reference = _read_reference_metadata()
    if MODEL_PATH is None:
        return MODEL_DIR / reference["file"], reference, "image"

    p = Path(MODEL_PATH)
    _wait_for(p, MODEL_WAIT_TIMEOUT_S)
    if p.is_dir():
        sidecar = p / "metadata.json"
        meta = reference
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text())
            except ValueError as e:
                raise ModelLoadError(f"cannot parse {sidecar}: {e}") from e
        candidate = p / meta.get("file", reference["file"])
        if not candidate.is_file():
            onnx_files = sorted(x for x in p.glob("*.onnx") if x.is_file())
            if len(onnx_files) != 1:
                raise ModelLoadError(
                    f"MODEL_PATH={p} is a directory without {meta.get('file', reference['file'])} "
                    f"and with {len(onnx_files)} *.onnx files (expected exactly 1)"
                )
            candidate = onnx_files[0]
        return candidate, meta, "volume"

    if p.is_file():
        sidecar = p.parent / "metadata.json"
        meta = reference
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text())
            except ValueError as e:
                raise ModelLoadError(f"cannot parse {sidecar}: {e}") from e
        return p, meta, "volume"

    raise ModelLoadError(f"MODEL_PATH={p} does not exist (expected a .onnx file or a directory with one)")


def load_model() -> MnistModel:
    """Проверяет артефакт (sha256) и делает прогрев. Любая ошибка — ошибка старта."""
    model_path, metadata, source = resolve_model_file()
    try:
        digest = _sha256(model_path)
    except OSError as e:
        raise ModelLoadError(f"cannot read model artifact {model_path}: {e}") from e
    expected = metadata.get("sha256")
    if not expected:
        raise ModelLoadError(f"metadata for {model_path} has no sha256")
    if digest != expected:
        raise ModelLoadError(f"sha256 mismatch for {model_path}: {digest} != {expected}")

    proto = onnx.load(str(model_path))
    onnx.checker.check_model(proto)
    model = MnistModel(
        model_path=model_path,
        metadata=metadata,
        sha256=digest,
        source=source,
        proto=proto,
        onnx_input=proto.graph.input[0].name,
        onnx_output=proto.graph.output[0].name,
    )
    # прогрев + контрольный пример: пустое изображение даёт конечные логиты
    out = model.predict(np.zeros(INPUT_SHAPE, dtype=np.float32))
    if not np.all(np.isfinite(out[OUTPUT_LOGITS])):
        raise ModelLoadError("warmup produced non-finite output")
    return model
