"""Pydantic-схемы Open Inference Protocol (REST, v2) для модели mnist.

Схемы намеренно строгие (strict + extra=forbid + точные enum/const):
OpenAPI, который видит фаззер, в точности совпадает с тем, что сервер
принимает. Всё, что валидно по схеме, — обрабатывается (200);
всё, что невалидно, — отклоняется с 4xx до вызова модели.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictBool, StrictInt, StrictStr

from .model import INPUT_SIZE, PIXEL_MAX, PIXEL_MIN

FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
ParamValue = Union[StrictBool, StrictInt, FiniteFloat, StrictStr]
Parameters = Annotated[
    dict[Annotated[str, Field(max_length=128)], ParamValue],
    Field(max_length=32, description="Произвольные параметры key/value (сервер их игнорирует)"),
]
Pixel = Annotated[float, Field(strict=True, ge=PIXEL_MIN, le=PIXEL_MAX, allow_inf_nan=False)]


def _shape_list(v):
    # FastAPI валидирует уже распарсенный JSON (list), а strict-tuple list не принимает.
    # bool отклоняем явно: в JSON Schema true != 1 (а в Python True == 1).
    if type(v) is list:
        if any(isinstance(i, bool) for i in v):
            raise ValueError("shape must contain integers")
        return tuple(v)
    return v


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class RequestInput(_Strict):
    name: Literal["input"] = Field(description="Имя входного тензора")
    shape: Annotated[
        tuple[Literal[1], Literal[1], Literal[28], Literal[28]],
        BeforeValidator(lambda v: _shape_list(v)),
    ] = Field(
        description="Форма тензора: ровно [1, 1, 28, 28]"
    )
    datatype: Literal["FP32"]
    parameters: Optional[Parameters] = None
    data: Annotated[list[Pixel], Field(min_length=INPUT_SIZE, max_length=INPUT_SIZE)] = Field(
        description="784 значения яркости в [0, 1], row-major, плоский массив; "
        "фон чёрный (0), цифра белая (1)"
    )


class RequestOutput(_Strict):
    name: Literal["logits", "probabilities", "label"]
    parameters: Optional[Parameters] = None


class InferenceRequest(_Strict):
    id: Optional[Annotated[str, Field(max_length=256)]] = None
    parameters: Optional[Parameters] = None
    inputs: Annotated[list[RequestInput], Field(min_length=1, max_length=1)]
    outputs: Optional[Annotated[list[RequestOutput], Field(max_length=8)]] = None

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "id": "42",
                    "inputs": [
                        {
                            "name": "input",
                            "shape": [1, 1, 28, 28],
                            "datatype": "FP32",
                            "data": [0.0] * INPUT_SIZE,
                        }
                    ],
                }
            ]
        },
    )


class ResponseOutput(BaseModel):
    name: str
    shape: list[int]
    datatype: str
    parameters: Optional[dict[str, Union[bool, int, float, str]]] = None
    data: list[Union[int, float]]


class InferenceResponse(BaseModel):
    model_name: str
    model_version: Optional[str] = None
    id: Optional[str] = None
    parameters: Optional[dict[str, Union[bool, int, float, str]]] = None
    outputs: list[ResponseOutput]


class ErrorResponse(BaseModel):
    error: str


class LiveResponse(BaseModel):
    live: bool


class ReadyResponse(BaseModel):
    ready: bool


class ModelReadyResponse(BaseModel):
    name: str
    ready: bool


class ServerMetadataResponse(BaseModel):
    name: str
    version: str
    extensions: list[str]


class TensorMetadata(BaseModel):
    name: str
    datatype: str
    shape: list[int]


class ModelMetadataResponse(BaseModel):
    name: str
    versions: list[str]
    platform: str
    inputs: list[TensorMetadata]
    outputs: list[TensorMetadata]
    # ДЗ2: свободные свойства модели (в gRPC-контракте — map<string,string> properties):
    # версия сборки образа, путь и sha256 артефакта, источник (image|volume).
    properties: dict[str, str] = {}
