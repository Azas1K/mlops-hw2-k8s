"""gRPC-часть Open Inference Protocol v2 (inference.GRPCInferenceService)."""
from __future__ import annotations

import logging
import os
from concurrent import futures

import grpc
import numpy as np

from .core import (
    InferenceEngine,
    Overloaded,
    UnknownModel,
    check_model,
    model_metadata,
    request_client_id,
    select_outputs,
    server_metadata,
)
from .grpc_gen import open_inference_grpc_pb2 as pb
from .grpc_gen import open_inference_grpc_pb2_grpc as pb_grpc
from .model import (
    INPUT_DATATYPE,
    INPUT_NAME,
    INPUT_SHAPE,
    INPUT_SIZE,
    MODEL_NAME,
    MODEL_VERSION,
    OUTPUTS,
    PIXEL_MAX,
    PIXEL_MIN,
)

log = logging.getLogger("mnist.grpc")

MAX_MESSAGE_BYTES = int(os.environ.get("GRPC_MAX_MESSAGE_BYTES", str(1024 * 1024)))
GRPC_THREADS = int(os.environ.get("GRPC_THREADS", "8"))
GRPC_MAX_CONCURRENT_RPCS = int(os.environ.get("GRPC_MAX_CONCURRENT_RPCS", "64"))


class _BadRequest(Exception):
    pass


def _param_value(p: "pb.InferParameter"):
    which = p.WhichOneof("parameter_choice")
    return getattr(p, which) if which else None


def _plain_parameters(parameters) -> dict:
    """map<string, InferParameter> -> обычный dict для request_client_id()."""
    return {k: _param_value(v) for k, v in parameters.items()}


def _validate_and_extract(request: pb.ModelInferRequest) -> np.ndarray:
    if len(request.inputs) != 1:
        raise _BadRequest(f"expected exactly 1 input tensor '{INPUT_NAME}', got {len(request.inputs)}")
    tensor = request.inputs[0]
    if tensor.name != INPUT_NAME:
        raise _BadRequest(f"unexpected input '{tensor.name[:64]}', expected '{INPUT_NAME}'")
    if tensor.datatype != INPUT_DATATYPE:
        raise _BadRequest(f"input datatype must be {INPUT_DATATYPE}, got '{tensor.datatype[:16]}'")
    if tuple(tensor.shape) != INPUT_SHAPE:
        raise _BadRequest(f"input shape must be {list(INPUT_SHAPE)}, got {list(tensor.shape)[:8]}")

    c = tensor.contents
    other_contents = (
        len(c.bool_contents) + len(c.int_contents) + len(c.int64_contents) + len(c.uint_contents)
        + len(c.uint64_contents) + len(c.fp64_contents) + len(c.bytes_contents)
    )
    if other_contents:
        raise _BadRequest("for FP32 input only contents.fp32_contents (or raw_input_contents) is allowed")

    raw = request.raw_input_contents
    if raw and len(c.fp32_contents):
        raise _BadRequest("use either contents.fp32_contents or raw_input_contents, not both")
    if raw:
        if len(raw) != 1:
            raise _BadRequest(f"expected 1 raw_input_contents entry, got {len(raw)}")
        if len(raw[0]) != INPUT_SIZE * 4:
            raise _BadRequest(f"raw input must be {INPUT_SIZE * 4} bytes (little-endian FP32), got {len(raw[0])}")
        x = np.frombuffer(raw[0], dtype="<f4").astype(np.float32)
    else:
        if len(c.fp32_contents) != INPUT_SIZE:
            raise _BadRequest(f"expected {INPUT_SIZE} fp32 values, got {len(c.fp32_contents)}")
        x = np.asarray(c.fp32_contents, dtype=np.float32)

    if not np.all(np.isfinite(x)):
        raise _BadRequest("input contains NaN or Inf")
    if x.min() < PIXEL_MIN or x.max() > PIXEL_MAX:
        raise _BadRequest(f"pixel values must be within [{PIXEL_MIN}, {PIXEL_MAX}]")
    return x


class InferenceServicer(pb_grpc.GRPCInferenceServiceServicer):
    def __init__(self, engine: InferenceEngine):
        self.engine = engine

    def ServerLive(self, request, context):
        return pb.ServerLiveResponse(live=True)

    def ServerReady(self, request, context):
        return pb.ServerReadyResponse(ready=self.engine is not None)

    def ModelReady(self, request, context):
        try:
            check_model(request.name, request.version)
        except UnknownModel as e:
            context.abort(grpc.StatusCode.NOT_FOUND, str(e)[:256])
        return pb.ModelReadyResponse(ready=self.engine is not None)

    def ServerMetadata(self, request, context):
        return pb.ServerMetadataResponse(**server_metadata())

    def ModelMetadata(self, request, context):
        try:
            check_model(request.name, request.version)
        except UnknownModel as e:
            context.abort(grpc.StatusCode.NOT_FOUND, str(e)[:256])
        meta = model_metadata(getattr(self.engine, "model", None), getattr(self.engine, "features", None))
        return pb.ModelMetadataResponse(
            name=meta["name"],
            versions=meta["versions"],
            platform=meta["platform"],
            properties=meta["properties"],
            inputs=[pb.ModelMetadataResponse.TensorMetadata(**t) for t in meta["inputs"]],
            outputs=[pb.ModelMetadataResponse.TensorMetadata(**t) for t in meta["outputs"]],
        )

    def ModelInfer(self, request, context):
        try:
            check_model(request.model_name, request.model_version)
        except UnknownModel as e:
            context.abort(grpc.StatusCode.NOT_FOUND, str(e)[:256])
        try:
            x = _validate_and_extract(request)
            requested = [o.name for o in request.outputs]
            for name in requested:
                if name not in OUTPUTS:
                    raise _BadRequest(f"unknown output '{name[:64]}'; available: {list(OUTPUTS)}")
        except _BadRequest as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        client_id = request_client_id(_plain_parameters(request.parameters))
        if client_id is None and request.inputs:
            client_id = request_client_id(_plain_parameters(request.inputs[0].parameters))
        try:
            result, params = self.engine.infer_with_features(x, client_id)
        except Overloaded as e:
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(e))

        resp = pb.ModelInferResponse(model_name=MODEL_NAME, model_version=MODEL_VERSION, id=request.id)
        for key, value in params.items():
            if isinstance(value, bool):
                resp.parameters[key].bool_param = value
            elif isinstance(value, int):
                resp.parameters[key].int64_param = value
            elif isinstance(value, float):
                resp.parameters[key].double_param = value
            else:
                resp.parameters[key].string_param = str(value)
        for name in select_outputs(requested):
            dt, shape = OUTPUTS[name]
            out = resp.outputs.add(name=name, datatype=dt, shape=list(shape))
            if dt == "FP32":
                out.contents.fp32_contents.extend(result[name].ravel().tolist())
            else:
                out.contents.int64_contents.extend(result[name].ravel().tolist())
        return resp


_METHODS = {
    "ServerLive": (pb.ServerLiveRequest, pb.ServerLiveResponse),
    "ServerReady": (pb.ServerReadyRequest, pb.ServerReadyResponse),
    "ModelReady": (pb.ModelReadyRequest, pb.ModelReadyResponse),
    "ServerMetadata": (pb.ServerMetadataRequest, pb.ServerMetadataResponse),
    "ModelMetadata": (pb.ModelMetadataRequest, pb.ModelMetadataResponse),
    "ModelInfer": (pb.ModelInferRequest, pb.ModelInferResponse),
}


class _Undecodable:
    pass


def _safe_handlers(servicer: InferenceServicer) -> grpc.GenericRpcHandler:
    """Как сгенерированный add_..._to_server, но битый protobuf → INVALID_ARGUMENT, а не INTERNAL."""

    def make(name, req_cls, resp_cls):
        impl = getattr(servicer, name)

        def deserialize(data: bytes):
            try:
                return req_cls.FromString(data)
            except Exception:  # google.protobuf.message.DecodeError и пр.
                return _Undecodable()

        def handler(request, context):
            if isinstance(request, _Undecodable):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"cannot decode {req_cls.__name__}")
            return impl(request, context)

        return grpc.unary_unary_rpc_method_handler(
            handler, request_deserializer=deserialize, response_serializer=resp_cls.SerializeToString
        )

    return grpc.method_handlers_generic_handler(
        "inference.GRPCInferenceService", {n: make(n, *types) for n, types in _METHODS.items()}
    )


def start_grpc_server(engine: InferenceEngine, port: int) -> grpc.Server:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=GRPC_THREADS, thread_name_prefix="grpc"),
        maximum_concurrent_rpcs=GRPC_MAX_CONCURRENT_RPCS,
        options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
            # несколько процессов uvicorn делят один порт gRPC (балансирует ядро)
            ("grpc.so_reuseport", 1),
        ],
    )
    server.add_generic_rpc_handlers((_safe_handlers(InferenceServicer(engine)),))
    if server.add_insecure_port(f"0.0.0.0:{port}") == 0:
        raise RuntimeError(f"cannot bind gRPC port {port}")
    server.start()
    log.info("gRPC server listening on :%d", port)
    return server
