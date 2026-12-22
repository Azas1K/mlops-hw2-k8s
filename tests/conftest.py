import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("GRPC_PORT", "0")  # gRPC поднимаем в тестах отдельно

DATA = Path(__file__).parent / "data" / "mnist_samples.json"


@pytest.fixture(scope="session")
def samples():
    raw = json.loads(DATA.read_text())["samples"]
    return [(s["label"], [p / 255.0 for p in s["pixels_uint8"]]) for s in raw]


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.http_server import app

    with TestClient(app) as c:
        yield c


def infer_body(data, **extra):
    body = {"inputs": [{"name": "input", "shape": [1, 1, 28, 28], "datatype": "FP32", "data": data}]}
    body.update(extra)
    return body
