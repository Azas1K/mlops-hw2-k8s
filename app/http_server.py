"""REST-часть Open Inference Protocol v2 (FastAPI)."""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .core import (
    InferenceEngine,
    Overloaded,
    model_metadata,
    request_client_id,
    select_outputs,
    server_metadata,
    service_info,
)
from .features import FeatureStore
from .model import (
    BUILD_VERSION,
    MODEL_NAME,
    MODEL_VERSION,
    OUTPUTS,
    SERVED_MODEL_NAMES,
    load_model,
)
from .schemas import (
    ErrorResponse,
    InferenceRequest,
    InferenceResponse,
    LiveResponse,
    ModelMetadataResponse,
    ModelReadyResponse,
    ReadyResponse,
    ServerMetadataResponse,
)

log = logging.getLogger("mnist.http")
if not logging.getLogger().handlers:  # worker-процессы uvicorn не наследуют basicConfig родителя
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "info").upper(),
        format="%(asctime)s %(levelname)s %(name)s [pid %(process)d] %(message)s",
    )

MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", str(256 * 1024)))
GRPC_PORT = int(os.environ.get("GRPC_PORT", "8081"))

# Имя модели берётся из MODEL_NAME (ConfigMap), поэтому Literal строится в рантайме.
# При MODEL_NAME_COMPAT=1 старое имя "mnist" остаётся рабочим алиасом.
ModelName = Literal[SERVED_MODEL_NAMES]  # type: ignore[valid-type]
ModelVersion = Literal[MODEL_VERSION]  # type: ignore[valid-type]

ERR = {"model": ErrorResponse}
COMMON_ERRORS = {400: {**ERR, "description": "Bad Request"}, 404: {**ERR, "description": "Unknown model or version"}}
INFER_ERRORS = {
    **COMMON_ERRORS,
    413: {**ERR, "description": "Request body too large"},
    503: {**ERR, "description": "Inference capacity exhausted / model not ready"},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ошибка загрузки/проверки артефакта = ошибка старта (процесс не поднимется),
    # поэтому /v2/health/ready отдаёт 200 только после загрузки и прогрева модели.
    app.state.model = None
    app.state.features = FeatureStore()
    model = load_model()
    app.state.model = model
    app.state.engine = InferenceEngine(model, features=app.state.features)
    grpc_server = None
    if GRPC_PORT > 0:
        from .grpc_server import start_grpc_server

        grpc_server = start_grpc_server(app.state.engine, GRPC_PORT)
    log.info(
        "model %s v%s loaded from %s (%s, sha256=%s), build=%s, feature store %s",
        MODEL_NAME,
        MODEL_VERSION,
        model.model_path,
        model.source,
        model.sha256[:12],
        BUILD_VERSION,
        "enabled" if app.state.features.enabled else "disabled",
    )
    try:
        yield
    finally:
        if grpc_server is not None:
            grpc_server.stop(grace=5).wait()
        app.state.engine = None
        app.state.model = None


app = FastAPI(
    title="MNIST Open Inference Protocol server",
    version=BUILD_VERSION,
    description=(
        "KServe Open Inference Protocol (v2) REST API для модели "
        "[onnxmodelzoo/mnist-12](https://huggingface.co/onnxmodelzoo/mnist-12). "
        "gRPC-версия того же протокола доступна на порту 8081."
    ),
    lifespan=lifespan,
)


# ---------- защита от слишком больших тел запроса ----------
class BodySizeLimitMiddleware:
    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        for k, v in scope.get("headers", []):
            if k == b"content-length":
                try:
                    too_big = int(v) > self.max_bytes
                except ValueError:
                    too_big = False
                if too_big:
                    return await _send_413(send, self.max_bytes)
        received = 0
        response_started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge()
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if not response_started:
                await _send_413(send, self.max_bytes)


class _BodyTooLarge(Exception):
    pass


async def _send_413(send, limit):
    body = JSONResponse({"error": f"request body exceeds {limit} bytes"}).body
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": body})


app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_BODY_BYTES)


# ---------- единый формат ошибок OIP: {"error": "..."} ----------
def _format_validation(exc: RequestValidationError) -> str:
    parts = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(p) for p in err.get("loc", ()))
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    more = len(exc.errors()) - 5
    if more > 0:
        parts.append(f"... and {more} more errors")
    return "; ".join(parts) or "invalid request"


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    path_error = any(e.get("loc", ("",))[0] == "path" for e in exc.errors())
    if path_error:
        return JSONResponse(
            {
                "error": "unknown model or version; available: "
                + ", ".join(SERVED_MODEL_NAMES)
                + f" v{MODEL_VERSION}"
            },
            status_code=404,
        )
    return JSONResponse({"error": _format_validation(exc)}, status_code=400)


@app.exception_handler(StarletteHTTPException)
async def http_exc_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code, headers=exc.headers)


@app.exception_handler(Overloaded)
async def overloaded_handler(request: Request, exc: Overloaded):
    return JSONResponse({"error": str(exc)}, status_code=503, headers={"Retry-After": "1"})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    log.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse({"error": "internal server error"}, status_code=500)


def _engine(request: Request) -> InferenceEngine | None:
    return getattr(request.app.state, "engine", None)


def _model(request: Request):
    return getattr(request.app.state, "model", None)


def _features(request: Request):
    return getattr(request.app.state, "features", None)


# ---------- health ----------
@app.get("/v2/health/live", response_model=LiveResponse, tags=["health"])
def server_live():
    return {"live": True}


@app.get(
    "/v2/health/ready",
    response_model=ReadyResponse,
    tags=["health"],
    responses={503: {"model": ReadyResponse, "description": "Not ready"}},
)
def server_ready(request: Request):
    ready = _engine(request) is not None
    return JSONResponse({"ready": ready}, status_code=200 if ready else 503)


def _model_ready(request: Request, model_name: str):
    ready = _engine(request) is not None
    return JSONResponse({"name": model_name, "ready": ready}, status_code=200 if ready else 503)


@app.get(
    "/v2/models/{model_name}/ready",
    response_model=ModelReadyResponse,
    tags=["health"],
    responses={**COMMON_ERRORS, 503: {"model": ModelReadyResponse, "description": "Not ready"}},
)
def model_ready(model_name: ModelName, request: Request):
    return _model_ready(request, model_name)


@app.get(
    "/v2/models/{model_name}/versions/{model_version}/ready",
    response_model=ModelReadyResponse,
    tags=["health"],
    responses={**COMMON_ERRORS, 503: {"model": ModelReadyResponse, "description": "Not ready"}},
)
def model_version_ready(model_name: ModelName, model_version: ModelVersion, request: Request):
    return _model_ready(request, model_name)


# ---------- metadata ----------
@app.get("/v2", response_model=ServerMetadataResponse, tags=["metadata"])
def server_meta():
    return server_metadata()


@app.get("/v2/", include_in_schema=False)
def server_meta_slash():
    return server_metadata()


@app.get("/v2/info", tags=["metadata"])
def service_info_endpoint(request: Request):
    """Не часть OIP: сводка по сборке, источнику модели и базе признаков (ДЗ2)."""
    return service_info(_model(request), _features(request))


@app.get("/v2/models/{model_name}", response_model=ModelMetadataResponse, tags=["metadata"], responses=COMMON_ERRORS)
def model_meta(model_name: ModelName, request: Request):
    return model_metadata(_model(request), _features(request))


@app.get(
    "/v2/models/{model_name}/versions/{model_version}",
    response_model=ModelMetadataResponse,
    tags=["metadata"],
    responses=COMMON_ERRORS,
)
def model_version_meta(model_name: ModelName, model_version: ModelVersion, request: Request):
    return model_metadata(_model(request), _features(request))


# ---------- inference ----------
def _infer(request: Request, body: InferenceRequest) -> JSONResponse:
    engine = _engine(request)
    if engine is None:
        return JSONResponse({"error": "model is not ready"}, status_code=503)
    t0 = time.perf_counter()
    pixels = np.asarray(body.inputs[0].data, dtype=np.float32)
    client_id = request_client_id(body.parameters) or request_client_id(body.inputs[0].parameters)
    result, params = engine.infer_with_features(pixels, client_id)
    names = select_outputs([o.name for o in body.outputs] if body.outputs else None)
    outputs = []
    for name in names:
        dt, shape = OUTPUTS[name]
        outputs.append({"name": name, "datatype": dt, "shape": list(shape), "data": result[name].ravel().tolist()})
    payload: dict = {"model_name": MODEL_NAME, "model_version": MODEL_VERSION, "outputs": outputs}
    if body.id is not None:
        payload["id"] = body.id
    if params:
        payload["parameters"] = params
    log.debug("infer id=%s label=%s %.2fms", body.id, int(result["label"][0]), (time.perf_counter() - t0) * 1e3)
    return JSONResponse(payload)


@app.post(
    "/v2/models/{model_name}/infer",
    response_model=InferenceResponse,
    tags=["inference"],
    responses=INFER_ERRORS,
)
def infer(model_name: ModelName, body: InferenceRequest, request: Request):
    return _infer(request, body)


@app.post(
    "/v2/models/{model_name}/versions/{model_version}/infer",
    response_model=InferenceResponse,
    tags=["inference"],
    responses=INFER_ERRORS,
)
def infer_version(model_name: ModelName, model_version: ModelVersion, body: InferenceRequest, request: Request):
    return _infer(request, body)
