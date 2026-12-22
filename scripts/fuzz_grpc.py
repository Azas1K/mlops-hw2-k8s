"""Мини-фаззер gRPC: случайные байты и случайно заполненные ModelInferRequest.
Сервер не должен отвечать UNKNOWN/INTERNAL и не должен падать.
    python scripts/fuzz_grpc.py localhost:8081 [N]
"""
import os
import random
import sys
from collections import Counter
from pathlib import Path

import grpc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.grpc_gen import open_inference_grpc_pb2 as pb  # noqa: E402
from app.grpc_gen import open_inference_grpc_pb2_grpc as pb_grpc  # noqa: E402

target = sys.argv[1] if len(sys.argv) > 1 else "localhost:8081"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
ch = grpc.insecure_channel(target)
stub = pb_grpc.GRPCInferenceServiceStub(ch)
raw_infer = ch.unary_unary("/inference.GRPCInferenceService/ModelInfer")  # без сериализации
rnd = random.Random(42)
codes = Counter()


def rnd_str():
    return rnd.choice(["", "mnist", "input", "FP32", "1", "x" * rnd.randint(0, 300), "\u0000￿"])


def rnd_float():
    return rnd.choice([0.0, 1.0, 0.5, -1.0, 2.0, float("nan"), float("inf"), -float("inf"), 1e-45, rnd.random()])


def rnd_request():
    r = pb.ModelInferRequest(model_name=rnd.choice(["mnist", rnd_str()]), model_version=rnd.choice(["", "1", rnd_str()]), id=rnd_str())
    for _ in range(rnd.choice([0, 1, 1, 1, 2])):
        t = r.inputs.add(name=rnd.choice(["input", rnd_str()]), datatype=rnd.choice(["FP32", "INT64", rnd_str()]))
        t.shape.extend(rnd.choice([[1, 1, 28, 28], [], [-1, 1, 28, 28], [2**62, 2**62], [rnd.randint(-5, 50) for _ in range(rnd.randint(0, 6))]]))
        k = rnd.choice([784, 784, 0, 1, 783, 785, 5000])
        if rnd.random() < 0.7:
            t.contents.fp32_contents.extend(rnd_float() for _ in range(k))
        if rnd.random() < 0.2:
            t.contents.int64_contents.extend(rnd.randint(-9, 9) for _ in range(rnd.randint(0, 10)))
        t.parameters["p"].string_param = rnd_str()
    if rnd.random() < 0.2:
        r.raw_input_contents.append(os.urandom(rnd.choice([0, 3136, 3135, 100])))
    for _ in range(rnd.choice([0, 0, 1, 3])):
        r.outputs.add(name=rnd.choice(["logits", "label", "probabilities", rnd_str()]))
    return r


for i in range(n):
    try:
        if i % 4 == 0:
            raw_infer(os.urandom(rnd.randint(0, 4000)), timeout=5)
        else:
            stub.ModelInfer(rnd_request(), timeout=5)
        codes["OK"] += 1
    except grpc.RpcError as e:
        codes[e.code().name] += 1

assert stub.ServerReady(pb.ServerReadyRequest(), timeout=5).ready, "server not ready after fuzzing"
print(f"{n} requests:", dict(codes))
bad = codes["UNKNOWN"] + codes["INTERNAL"] + codes["UNAVAILABLE"]
sys.exit(1 if bad else 0)
