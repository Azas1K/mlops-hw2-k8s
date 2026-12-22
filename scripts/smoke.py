"""Смоук-тест запущенного сервиса по REST и gRPC на 10 реальных цифрах MNIST.

    python scripts/smoke.py --http http://localhost:8080 --grpc localhost:8081
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLES = json.loads((ROOT / "tests/data/mnist_samples.json").read_text())["samples"]


def check_http(base: str) -> None:
    for path in ["/v2/health/live", "/v2/health/ready", "/v2", "/v2/models/mnist", "/v2/models/mnist/ready"]:
        with urllib.request.urlopen(base + path, timeout=5) as r:
            assert r.status == 200, path
    for s in SAMPLES:
        body = {
            "id": str(s["label"]),
            "inputs": [{"name": "input", "shape": [1, 1, 28, 28], "datatype": "FP32",
                        "data": [p / 255 for p in s["pixels_uint8"]]}],
        }
        req = urllib.request.Request(
            base + "/v2/models/mnist/infer", data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            out = {o["name"]: o for o in json.load(r)["outputs"]}
        assert out["label"]["data"] == [s["label"]], (s["label"], out["label"])
    print(f"REST ok: {len(SAMPLES)}/{len(SAMPLES)} digits recognised")


def check_grpc(target: str) -> None:
    import grpc

    from app.grpc_gen import open_inference_grpc_pb2 as pb
    from app.grpc_gen import open_inference_grpc_pb2_grpc as pb_grpc

    stub = pb_grpc.GRPCInferenceServiceStub(grpc.insecure_channel(target))
    assert stub.ServerLive(pb.ServerLiveRequest(), timeout=5).live
    assert stub.ServerReady(pb.ServerReadyRequest(), timeout=5).ready
    assert stub.ModelReady(pb.ModelReadyRequest(name="mnist"), timeout=5).ready
    for s in SAMPLES:
        t = pb.ModelInferRequest.InferInputTensor(name="input", datatype="FP32", shape=[1, 1, 28, 28])
        t.contents.fp32_contents.extend(p / 255 for p in s["pixels_uint8"])
        resp = stub.ModelInfer(pb.ModelInferRequest(model_name="mnist", inputs=[t]), timeout=5)
        label = {o.name: o for o in resp.outputs}["label"].contents.int64_contents[0]
        assert label == s["label"], (s["label"], label)
    print(f"gRPC ok: {len(SAMPLES)}/{len(SAMPLES)} digits recognised")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", default="http://localhost:8080")
    ap.add_argument("--grpc", default="localhost:8081")
    a = ap.parse_args()
    check_http(a.http)
    check_grpc(a.grpc)
