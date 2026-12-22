# syntax=docker/dockerfile:1.7
ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# ---------- builder: зависимости, gRPC-стабы, модель ----------
FROM ${PYTHON_IMAGE} AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src

# runtime-зависимости ставим в отдельный venv, его же копируем в финальный образ
COPY requirements.txt .
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-deps -r requirements.txt \
 && /opt/venv/bin/pip check \
 && /opt/venv/bin/pip uninstall -y pip \
 && find /opt/venv -name '__pycache__' -prune -exec rm -rf {} + \
 && find /opt/venv -name 'tests' -path '*/site-packages/*/tests' -prune -exec rm -rf {} +

# grpcio-tools нужен только для генерации кода — в финальный образ не попадает
COPY requirements-build.txt .
RUN pip install -r requirements-build.txt
COPY proto/ proto/
COPY scripts/ scripts/
COPY app/ app/
RUN sh scripts/gen_proto.sh

# модель с Hugging Face по зафиксированной ревизии + проверка sha256
COPY model/metadata.json model/
RUN python scripts/fetch_model.py model

# ---------- runtime ----------
FROM ${PYTHON_IMAGE} AS runtime
# Версия сборки: попадает в GET /v2 и в properties метаданных модели.
# Два тега образа для проверки обновления и откага (ДЗ2, доп. задание 6):
#   docker build --build-arg BUILD_VERSION=v1 -t mnist-oip:v1 .
#   docker build --build-arg BUILD_VERSION=v2 -t mnist-oip:v2 .
ARG BUILD_VERSION=dev
LABEL org.opencontainers.image.version="${BUILD_VERSION}"
LABEL org.opencontainers.image.title="mnist-oip-server" \
      org.opencontainers.image.description="MNIST (onnxmodelzoo/mnist-12) behind KServe Open Inference Protocol v2: REST :8080, gRPC :8081" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PATH=/opt/venv/bin:$PATH \
    HTTP_PORT=8080 GRPC_PORT=8081 WORKERS=4 LOG_LEVEL=info \
    BUILD_VERSION=${BUILD_VERSION}

# pip/setuptools/wheel базового образа не нужны в рантайме — убираем их из SBOM
RUN python -m pip uninstall -y pip setuptools wheel 2>/dev/null || true \
 && rm -rf /usr/local/lib/python3.*/ensurepip \
 && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app

WORKDIR /srv
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /src/app ./app
COPY --from=builder /src/model ./model

# COPY сохраняет права файлов из контекста сборки. На машине разработчика исходники
# могут лежать с правами 600 — тогда процесс под uid 10001 не сможет их прочитать
# (`PermissionError: /srv/app/__init__.py`). Выставляем права явно: читать всем,
# в каталоги заходить всем. Запись не даётся никому, кроме root.
RUN chmod -R a+rX /srv/app /srv/model

USER 10001
EXPOSE 8080 8081
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/v2/health/ready', timeout=2).status == 200 else 1)"]
STOPSIGNAL SIGTERM
CMD ["python", "-m", "app.main"]
