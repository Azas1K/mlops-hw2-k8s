import socket

import grpc
import numpy as np
import pytest

from app.core import InferenceEngine
from app.grpc_gen import open_inference_grpc_pb2 as pb
from app.grpc_gen import open_inference_grpc_pb2_grpc as pb_grpc
from app.grpc_server import start_grpc_server
from app.model import load_model


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def stub():
    port = _free_port()
    server = start_grpc_server(InferenceEngine(load_model()), port)
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    yield pb_grpc.GRPCInferenceServiceStub(channel)
    channel.close()
    server.stop(0)


def _req(data=None, raw=None, **kw):
    t = pb.ModelInferRequest.InferInputTensor(
        name=kw.pop("name", "input"), datatype=kw.pop("datatype", "FP32"), shape=kw.pop("shape", [1, 1, 28, 28])
    )
    if data is not None:
        t.contents.fp32_contents.extend(data)
    r = pb.ModelInferRequest(model_name=kw.pop("model_name", "mnist"), inputs=[t], **kw)
    if raw is not None:
        r.raw_input_contents.append(raw)
    return r


def test_health_and_metadata(stub):
    assert stub.ServerLive(pb.ServerLiveRequest()).live
    assert stub.ServerReady(pb.ServerReadyRequest()).ready
    assert stub.ModelReady(pb.ModelReadyRequest(name="mnist")).ready
    md = stub.ModelMetadata(pb.ModelMetadataRequest(name="mnist", version="1"))
    assert md.inputs[0].name == "input" and list(md.inputs[0].shape) == [1, 1, 28, 28]
    assert stub.ServerMetadata(pb.ServerMetadataRequest()).name


def test_infer_real_digits(stub, samples):
    for label, data in samples:
        resp = stub.ModelInfer(_req(data, id=f"d{label}"))
        out = {o.name: o for o in resp.outputs}
        assert resp.id == f"d{label}"
        assert list(out["label"].contents.int64_contents) == [label]
        assert len(out["logits"].contents.fp32_contents) == 10


def test_infer_raw(stub, samples):
    label, data = samples[7]
    resp = stub.ModelInfer(_req(raw=np.asarray(data, dtype="<f4").tobytes(), outputs=[{"name": "label"}]))
    assert [o.name for o in resp.outputs] == ["label"]
    assert list(resp.outputs[0].contents.int64_contents) == [label]


Z = [0.0] * 784


@pytest.mark.parametrize(
    "req,code",
    [
        (_req(Z, model_name="other"), grpc.StatusCode.NOT_FOUND),
        (_req(Z, model_version="9"), grpc.StatusCode.NOT_FOUND),
        (_req(Z[:10]), grpc.StatusCode.INVALID_ARGUMENT),
        (_req(Z, shape=[2, 1, 28, 28]), grpc.StatusCode.INVALID_ARGUMENT),
        (_req(Z, datatype="INT8"), grpc.StatusCode.INVALID_ARGUMENT),
        (_req(Z, name="x"), grpc.StatusCode.INVALID_ARGUMENT),
        (_req([float("nan")] + Z[1:]), grpc.StatusCode.INVALID_ARGUMENT),
        (_req([5.0] + Z[1:]), grpc.StatusCode.INVALID_ARGUMENT),
        (_req(raw=b"\x00" * 7), grpc.StatusCode.INVALID_ARGUMENT),
        (_req(Z, raw=b"\x00" * 3136), grpc.StatusCode.INVALID_ARGUMENT),
        (pb.ModelInferRequest(model_name="mnist"), grpc.StatusCode.INVALID_ARGUMENT),
        (_req(Z, outputs=[{"name": "zzz"}]), grpc.StatusCode.INVALID_ARGUMENT),
    ],
)
def test_bad_requests(stub, req, code):
    with pytest.raises(grpc.RpcError) as e:
        stub.ModelInfer(req)
    assert e.value.code() == code


def test_unknown_model_metadata(stub):
    with pytest.raises(grpc.RpcError) as e:
        stub.ModelMetadata(pb.ModelMetadataRequest(name="x"))
    assert e.value.code() == grpc.StatusCode.NOT_FOUND
