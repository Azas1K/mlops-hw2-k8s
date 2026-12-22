"""Опциональная база признаков (PostgreSQL) — доп. задание 8 ДЗ2.

Смысл. В таблице `client_features` хранятся параметры предобработки входа
для каждого клиента: сервис один, а предобработка у клиентов разная
(разная калибровка сканера/камеры). Запрос с параметром `client_id`
получает эти коэффициенты из базы и применяет их к картинке ДО модели:

    u  = 1 - x        если invert, иначе u = x
    x' = clip(scale * u + bias, 0, 1)

Поэтому ответ модели детерминированно зависит от строк в базе: достаточно
сделать UPDATE для client_id — и тот же самый inference-запрос вернёт
другой label/probabilities. Факт применения признаков виден в ответе
(поле `parameters`) и в сводке `GET /v2/info`.

Учётные данные приходят из переменных окружения (в Kubernetes — из Secret
`inference-db`): DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD.
Если DB_HOST не задан, база недоступна или строки нет — сервис работает
как в ДЗ1 (деградация, не падение), а причина видна в ответе и в /v2/info.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time

import numpy as np

log = logging.getLogger("mnist.features")

CLIENT_PARAM = "client_id"

DB_HOST = (os.environ.get("DB_HOST") or "").strip()
DB_PORT = (os.environ.get("DB_PORT") or "5432").strip()
DB_NAME = (os.environ.get("DB_NAME") or "features").strip()
DB_USER = (os.environ.get("DB_USER") or "").strip()
DB_PASSWORD = os.environ.get("DB_PASSWORD") or ""
DB_TABLE = (os.environ.get("DB_TABLE") or "client_features").strip()
DB_CONNECT_TIMEOUT_S = int(float(os.environ.get("DB_CONNECT_TIMEOUT_S") or "3"))
DB_STATEMENT_TIMEOUT_MS = int(float(os.environ.get("DB_STATEMENT_TIMEOUT_MS") or "2000"))
# 0 — без кеша: изменение строки в базе видно в следующем же запросе
# (именно это проверяет критерий «изменение признаков меняет ответ»).
FEATURE_CACHE_TTL_S = float(os.environ.get("FEATURE_CACHE_TTL_S") or "0")

# Границы, в которых коэффициенты из базы имеют смысл: защита от мусора в таблице.
SCALE_MIN, SCALE_MAX = 0.0, 10.0
BIAS_MIN, BIAS_MAX = -1.0, 1.0

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


class FeatureError(Exception):
    """Признаки не удалось применить. Инференс продолжается без них."""


class FeatureStore:
    """Ленивое подключение к PostgreSQL, по соединению на поток."""

    def __init__(self) -> None:
        self.enabled = bool(DB_HOST)
        self.table = DB_TABLE if _IDENT.match(DB_TABLE) else "client_features"
        self._local = threading.local()
        self._cache: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()
        self._last_error: str | None = None
        self._driver_ok = True
        self._ever_connected = False
        if self.enabled:
            try:
                import psycopg  # noqa: F401
            except Exception as e:  # драйвера нет в образе — честно деградируем
                self._driver_ok = False
                self._last_error = f"psycopg import failed: {e}"
                log.warning("feature store disabled: %s", self._last_error)

    # ------------------------------------------------------------- соединение
    def _conninfo(self) -> str:
        parts = {
            "host": DB_HOST,
            "port": DB_PORT,
            "dbname": DB_NAME,
            "user": DB_USER,
            "password": DB_PASSWORD,
            "connect_timeout": str(DB_CONNECT_TIMEOUT_S),
            "application_name": "mnist-oip-server",
        }
        return " ".join(f"{k}='{v}'" for k, v in parts.items() if v != "")

    def _conn(self):
        import psycopg

        conn = getattr(self._local, "conn", None)
        if conn is not None and not conn.closed:
            return conn
        conn = psycopg.connect(self._conninfo(), autocommit=True)
        with conn.cursor() as cur:
            cur.execute(f"SET statement_timeout = {DB_STATEMENT_TIMEOUT_MS}")
        self._local.conn = conn
        self._ever_connected = True
        return conn

    def _drop_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ чтение
    def fetch(self, client_id: str) -> dict:
        """Коэффициенты клиента. Бросает FeatureError, если применить нельзя."""
        if not self.enabled:
            raise FeatureError("feature store is not configured (DB_HOST is empty)")
        if not self._driver_ok:
            raise FeatureError(self._last_error or "postgres driver unavailable")
        if not client_id or len(client_id) > 128:
            raise FeatureError("client_id must be a non-empty string of at most 128 chars")

        if FEATURE_CACHE_TTL_S > 0:
            hit = self._cache.get(client_id)
            if hit and time.monotonic() - hit[0] < FEATURE_CACHE_TTL_S:
                return hit[1]

        sql = f"SELECT scale, bias, invert FROM {self.table} WHERE client_id = %s"
        for attempt in (1, 2):  # второй заход — на случай оборванного соединения
            try:
                with self._conn().cursor() as cur:
                    cur.execute(sql, (client_id,))
                    row = cur.fetchone()
                break
            except Exception as e:
                self._drop_conn()
                self._last_error = f"{type(e).__name__}: {e}"
                if attempt == 2:
                    raise FeatureError(f"feature store unavailable: {self._last_error}") from e
        if row is None:
            raise FeatureError(f"no features for client_id '{client_id}'")

        scale, bias, invert = row
        feats = {
            "scale": _clip(float(scale if scale is not None else 1.0), SCALE_MIN, SCALE_MAX),
            "bias": _clip(float(bias if bias is not None else 0.0), BIAS_MIN, BIAS_MAX),
            "invert": bool(invert),
        }
        self._last_error = None
        if FEATURE_CACHE_TTL_S > 0:
            with self._lock:
                self._cache[client_id] = (time.monotonic(), feats)
        return feats

    # ------------------------------------------------------------------ статус
    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "driver": "psycopg" if self._driver_ok else "missing",
            "host": DB_HOST or None,
            "port": DB_PORT if self.enabled else None,
            "database": DB_NAME if self.enabled else None,
            "user": DB_USER or None,  # пароль наружу не отдаём никогда
            "table": self.table,
            "cache_ttl_s": FEATURE_CACHE_TTL_S,
            "ever_connected": self._ever_connected,
            "last_error": self._last_error,
            "request_parameter": CLIENT_PARAM,
        }


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def apply_features(pixels: np.ndarray, feats: dict) -> np.ndarray:
    """u = 1-x при invert, затем x' = clip(scale*u + bias, 0, 1)."""
    x = pixels.astype(np.float32, copy=True)
    if feats.get("invert"):
        x = 1.0 - x
    x = x * np.float32(feats.get("scale", 1.0)) + np.float32(feats.get("bias", 0.0))
    return np.clip(x, np.float32(0.0), np.float32(1.0)).astype(np.float32)
