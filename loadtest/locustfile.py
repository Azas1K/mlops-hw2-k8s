"""Нагрузочный тест: REST и gRPC инференс на реальных цифрах MNIST.

REST:  locust -f loadtest/locustfile.py RestUser --host http://localhost:8080
gRPC:  locust -f loadtest/locustfile.py GrpcUser --host localhost:8081
"""
import json
import random
import sys
import time
from pathlib import Path

from locust import User, between, events, task  # noqa: F401
from locust import FastHttpUser

import grpc.experimental.gevent as grpc_gevent

# без этого синхронный grpc-клиент блокирует gevent-цикл locust, и все «пользователи» идут по одному
grpc_gevent.init_gevent()

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_SAMPLES = json.loads((ROOT / "tests/data/mnist_samples.json").read_text())["samples"]
PIXELS = [[p / 255 for p in s["pixels_uint8"]] for s in _SAMPLES]
BODIES = [
    json.dumps({"inputs": [{"name": "input", "shape": [1, 1, 28, 28], "datatype": "FP32", "data": px}]})
    for px in PIXELS
]


class RestUser(FastHttpUser):
    wait_time = between(0, 0)  # закрытая модель нагрузки: пользователь шлёт запрос сразу после ответа

    @task
    def infer(self):
        with self.client.post(
            "/v2/models/mnist/infer",
            data=random.choice(BODIES),
            headers={"content-type": "application/json"},
            name="POST /v2/models/mnist/infer",
            catch_response=True,
        ) as r:
            if r.status_code != 200:
                r.failure(f"status {r.status_code}")


class GrpcUser(User):
    wait_time = between(0, 0)

    def on_start(self):
        import grpc

        from app.grpc_gen import open_inference_grpc_pb2 as pb
        from app.grpc_gen import open_inference_grpc_pb2_grpc as pb_grpc

        self.grpc = grpc
        self.channel = grpc.insecure_channel(self.host)
        self.stub = pb_grpc.GRPCInferenceServiceStub(self.channel)
        self.requests = []
        for px in PIXELS:
            t = pb.ModelInferRequest.InferInputTensor(name="input", datatype="FP32", shape=[1, 1, 28, 28])
            t.contents.fp32_contents.extend(px)
            self.requests.append(pb.ModelInferRequest(model_name="mnist", inputs=[t]))

    def on_stop(self):
        self.channel.close()

    @task
    def infer(self):
        start = time.perf_counter()
        exc = None
        try:
            self.stub.ModelInfer(random.choice(self.requests), timeout=10)
        except self.grpc.RpcError as e:
            exc = e
        self.environment.events.request.fire(
            request_type="grpc",
            name="ModelInfer",
            response_time=(time.perf_counter() - start) * 1000,
            response_length=0,
            exception=exc,
        )
