"""Точка входа контейнера: HTTP (uvicorn) + gRPC в каждом worker-процессе.

Переменные окружения:
  HTTP_PORT (8080), GRPC_PORT (8081, 0 — выключить), WORKERS (кол-во процессов),
  LOG_LEVEL (info), MAX_INFLIGHT, QUEUE_TIMEOUT_S, MAX_BODY_BYTES.
"""
import logging
import os

import uvicorn


def main() -> None:
    level = os.environ.get("LOG_LEVEL", "info").lower()
    logging.basicConfig(level=level.upper(), format="%(asctime)s %(levelname)s %(name)s [pid %(process)d] %(message)s")
    uvicorn.run(
        "app.http_server:app",
        host="0.0.0.0",
        port=int(os.environ.get("HTTP_PORT", "8080")),
        workers=int(os.environ.get("WORKERS", "2")),
        log_level=level,
        access_log=os.environ.get("ACCESS_LOG", "0") == "1",
        timeout_graceful_shutdown=10,
        limit_concurrency=int(os.environ.get("LIMIT_CONCURRENCY", "256")),
    )


if __name__ == "__main__":
    main()
