import math

import pytest

from conftest import infer_body

INFER = "/v2/models/mnist/infer"


def test_health(client):
    assert client.get("/v2/health/live").json() == {"live": True}
    assert client.get("/v2/health/ready").json() == {"ready": True}
    assert client.get("/v2/models/mnist/ready").json() == {"name": "mnist", "ready": True}
    assert client.get("/v2/models/mnist/versions/1/ready").status_code == 200


def test_metadata(client):
    s = client.get("/v2").json()
    assert s["name"] and s["version"] and s["extensions"] == []
    assert client.get("/v2/").status_code == 200
    m = client.get("/v2/models/mnist").json()
    assert m["inputs"] == [{"name": "input", "datatype": "FP32", "shape": [1, 1, 28, 28]}]
    assert {o["name"] for o in m["outputs"]} == {"logits", "probabilities", "label"}
    assert client.get("/v2/models/mnist/versions/1").json() == m


@pytest.mark.parametrize("path", ["/v2/models/nope", "/v2/models/mnist/versions/2", "/v2/models/x/ready"])
def test_unknown_model(client, path):
    r = client.get(path)
    assert r.status_code == 404 and "error" in r.json()


def test_predicts_real_digits(client, samples):
    for label, data in samples:
        r = client.post(INFER, json=infer_body(data, id=f"digit-{label}"))
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["id"] == f"digit-{label}"
        assert body["model_name"] == "mnist" and body["model_version"] == "1"
        out = {o["name"]: o for o in body["outputs"]}
        assert out["label"]["data"] == [label]
        assert out["label"]["datatype"] == "INT64"
        assert out["logits"]["shape"] == [1, 10]
        assert math.isclose(sum(out["probabilities"]["data"]), 1.0, rel_tol=1e-4)


def test_versioned_infer_and_output_filter(client, samples):
    r = client.post("/v2/models/mnist/versions/1/infer", json=infer_body(samples[3][1], outputs=[{"name": "label"}]))
    assert r.status_code == 200
    assert [o["name"] for o in r.json()["outputs"]] == ["label"]


ZEROS = [0.0] * 784


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"inputs": []},
        {"inputs": "x"},
        [1, 2, 3],
        infer_body(ZEROS[:-1]),
        infer_body(ZEROS + [0.0]),
        infer_body([2.0] + ZEROS[1:]),
        infer_body([-0.1] + ZEROS[1:]),
        infer_body([True] + ZEROS[1:]),
        infer_body(["0.5"] + ZEROS[1:]),
        infer_body([None] + ZEROS[1:]),
        infer_body([[0.0] * 28] * 28),
        infer_body(ZEROS, extra_field=1),
        infer_body(ZEROS, outputs=[{"name": "nope"}]),
        infer_body(ZEROS, id=123),
        infer_body(ZEROS, parameters={"a": [1]}),
        {"inputs": [{"name": "input", "shape": [2, 1, 28, 28], "datatype": "FP32", "data": ZEROS}]},
        {"inputs": [{"name": "input", "shape": [1, 1, 28, 28], "datatype": "FP64", "data": ZEROS}]},
        {"inputs": [{"name": "img", "shape": [1, 1, 28, 28], "datatype": "FP32", "data": ZEROS}]},
        {"inputs": [{"name": "input", "shape": [True, 1, 28, 28], "datatype": "FP32", "data": ZEROS}]},
    ],
)
def test_bad_requests_are_400(client, body):
    r = client.post(INFER, json=body)
    assert r.status_code == 400, (body if not isinstance(body, dict) else list(body), r.text)
    assert isinstance(r.json()["error"], str)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{",
        b"not json",
        b"[" * 50000 + b"]" * 50000,
        ('{"inputs":[{"name":"input","shape":[1,1,28,28],"datatype":"FP32","data":[NaN' + ",0" * 783 + "]}]}").encode(),
        ('{"inputs":[{"name":"input","shape":[1,1,28,28],"datatype":"FP32","data":[1e999' + ",0" * 783 + "]}]}").encode(),
        ('{"inputs":[{"name":"input","shape":[1,1,28,28],"datatype":"FP32","data":[' + "9" * 5000 + ",0" * 783 + "]}]}").encode(),
        "{\"id\": \"\udcff\"}".encode("utf-8", "surrogatepass"),
        b"\xff\xfe\x00",
    ],
)
def test_malformed_bodies_are_4xx(client, raw):
    r = client.post(INFER, content=raw, headers={"content-type": "application/json"})
    assert 400 <= r.status_code < 500, r.text
    assert "error" in r.json()


def test_body_too_large(client):
    r = client.post(INFER, content=b"0" * (2 * 1024 * 1024), headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_wrong_method_and_path(client):
    assert client.post("/v2/health/live").status_code == 405
    assert client.get("/nope").status_code == 404
    assert "error" in client.get("/nope").json()


def test_openapi_is_strict(client):
    spec = client.get("/openapi.json").json()
    req = spec["components"]["schemas"]["RequestInput"]
    assert req["additionalProperties"] is False
    assert req["properties"]["data"]["minItems"] == 784


def test_shape_float_integral_is_valid_like_json_schema(client):
    # по JSON Schema 28.0 == const 28, значит такой запрос валиден
    body = {"inputs": [{"name": "input", "shape": [1, 1, 28, 28.0], "datatype": "FP32", "data": ZEROS}]}
    assert client.post(INFER, json=body).status_code == 200
