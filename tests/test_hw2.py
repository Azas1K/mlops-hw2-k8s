"""Тесты доработок ДЗ2: конфигурация из окружения, версия сборки, признаки.

Кластер и база не нужны: проверяется поведение самого сервиса, включая
деградацию без базы признаков.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
from conftest import infer_body  # noqa: E402


def test_info_endpoint(client):
    d = client.get("/v2/info").json()
    assert d["ready"] is True
    assert d["model"]["name"] == "mnist"
    assert d["model"]["source"] in ("image", "volume")
    assert d["model"]["sha256"] and len(d["model"]["sha256"]) == 64
    assert d["feature_store"]["enabled"] is False  # без DB_HOST
    assert "password" not in json.dumps(d).lower()


def test_model_metadata_has_build_version(client):
    props = client.get("/v2/models/mnist").json()["properties"]
    assert props["build_version"]
    assert props["model_name"] == "mnist"
    assert props["model_source"] in ("image", "volume")
    assert len(props["model_sha256"]) == 64
    assert props["feature_store"] == "disabled"


def test_features_degrade_without_db(client, samples):
    _, data = samples[0]
    body = infer_body(data, parameters={"client_id": "whoever"})
    r = client.post("/v2/models/mnist/infer", json=body)
    assert r.status_code == 200
    p = r.json()["parameters"]
    assert p["features_applied"] is False
    assert "not configured" in p["features_status"]


def test_no_parameters_without_client_id(client, samples):
    _, data = samples[0]
    r = client.post("/v2/models/mnist/infer", json=infer_body(data))
    assert "parameters" not in r.json()  # поведение ДЗ1 не изменилось


# ------------------------------------------------- отдельный процесс: своё окружение
def _run(code: str, **env) -> str:
    e = {**os.environ, "GRPC_PORT": "0", "PYTHONPATH": str(ROOT), **env}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=e, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip()


CHECK_NAME = """
import json
from fastapi.testclient import TestClient
from app.http_server import app
with TestClient(app) as c:
    print(json.dumps({
        "meta": c.get("/v2/models/mnist-prod").json()["name"],
        "alias": c.get("/v2/models/mnist").json()["name"],
        "server_version": c.get("/v2").json()["version"],
        "infer_model_name": c.post("/v2/models/mnist-prod/infer", json={
            "inputs": [{"name": "input", "shape": [1,1,28,28], "datatype": "FP32", "data": [0.0]*784}]
        }).json()["model_name"],
        "unknown": c.get("/v2/models/zzz").status_code,
    }))
"""


def test_model_name_from_env_affects_metadata_and_paths():
    d = json.loads(_run(CHECK_NAME, MODEL_NAME="mnist-prod", BUILD_VERSION="v2"))
    assert d["meta"] == "mnist-prod"
    assert d["alias"] == "mnist-prod", "старое имя остаётся рабочим алиасом"
    assert d["infer_model_name"] == "mnist-prod"
    assert d["server_version"] == "v2"
    assert d["unknown"] == 404


def test_model_path_points_to_volume(tmp_path):
    import shutil

    vol = tmp_path / "models" / "mnist"
    vol.mkdir(parents=True)
    meta = json.loads((ROOT / "model" / "metadata.json").read_text())
    shutil.copyfile(ROOT / "model" / meta["file"], vol / meta["file"])
    shutil.copyfile(ROOT / "model" / "metadata.json", vol / "metadata.json")
    code = """
import json
from app.core import service_info
from app.features import FeatureStore
from app.model import load_model
m = load_model()
print(json.dumps(service_info(m, FeatureStore())["model"]))
"""
    for path in (str(vol / meta["file"]), str(vol)):  # файл и каталог
        d = json.loads(_run(code, MODEL_PATH=path))
        assert d["source"] == "volume"
        assert d["path"] == str(vol / meta["file"])
        assert d["sha256"] == meta["sha256"]


def test_missing_model_path_fails_startup():
    code = """
from app.model import ModelLoadError, load_model
try:
    load_model()
    print("LOADED")
except ModelLoadError as e:
    print("ERROR", e)
"""
    out = _run(code, MODEL_PATH="/nonexistent/mnist.onnx", MODEL_WAIT_TIMEOUT_S="0")
    assert out.startswith("ERROR"), out
    assert "does not exist" in out


def test_sha256_mismatch_fails_startup(tmp_path):
    import shutil

    vol = tmp_path / "bad"
    vol.mkdir()
    meta = json.loads((ROOT / "model" / "metadata.json").read_text())
    shutil.copyfile(ROOT / "model" / "metadata.json", vol / "metadata.json")
    (vol / meta["file"]).write_bytes(b"not an onnx model")
    code = """
from app.model import ModelLoadError, load_model
try:
    load_model(); print("LOADED")
except ModelLoadError as e:
    print("ERROR", e)
"""
    out = _run(code, MODEL_PATH=str(vol))
    assert out.startswith("ERROR") and "sha256 mismatch" in out


def test_feature_transform_math():
    import numpy as np

    from app.features import apply_features

    x = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    assert np.allclose(apply_features(x, {"scale": 1.0, "bias": 0.0, "invert": True}), [1.0, 0.5, 0.0])
    assert np.allclose(apply_features(x, {"scale": 0.0, "bias": 0.0, "invert": False}), [0.0, 0.0, 0.0])
    # выход всегда остаётся в допустимом для модели диапазоне
    y = apply_features(x, {"scale": 10.0, "bias": 1.0, "invert": False})
    assert y.min() >= 0.0 and y.max() <= 1.0


def test_fetch_model_is_idempotent(tmp_path, capsys):
    """Повторный запуск не качает модель заново (критерий 4)."""
    import shutil

    from app.fetch_model import main

    meta = json.loads((ROOT / "model" / "metadata.json").read_text())
    dest = tmp_path / "vol"
    dest.mkdir()
    shutil.copyfile(ROOT / "model" / meta["file"], dest / meta["file"])
    assert main(["--dest", str(dest), "--metadata", str(ROOT / "model" / "metadata.json")]) == 0
    out = capsys.readouterr().out
    assert "already present" in out and "downloading" not in out
    assert (dest / "metadata.json").is_file()


@pytest.mark.parametrize("path", ["/v2/models/mnist", "/v2/models/mnist/versions/1"])
def test_metadata_backward_compatible(client, path):
    """Контракт ДЗ1 не сломан: те же поля на месте."""
    m = client.get(path).json()
    assert m["name"] == "mnist" and m["versions"] == ["1"] and m["platform"] == "onnx_onnxv1"
    assert m["inputs"] == [{"name": "input", "datatype": "FP32", "shape": [1, 1, 28, 28]}]
    assert {o["name"] for o in m["outputs"]} == {"logits", "probabilities", "label"}
