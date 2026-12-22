"""Скачивает модель с Hugging Face по зафиксированной ревизии и сверяет SHA256.

Живёт внутри пакета `app`, поэтому доступен и в рантайм-образе: именно так
Kubernetes-Job `model-download` кладёт артефакт на PVC `inference-data`.
Только стандартная библиотека.

    python -m app.fetch_model --dest /models/mnist
    python -m app.fetch_model --dest /models/mnist --metadata /srv/model/metadata.json

Идемпотентность: если файл уже на месте и sha256 совпадает, скачивания нет
(повторный запуск Job ничего не перекачивает — именно это проверяет критерий
«новая реплика использует те же файлы без повторной загрузки»).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_METADATA = Path(__file__).resolve().parent.parent / "model" / "metadata.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, timeout: float, retries: int) -> bytes:
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last = e
            backoff = min(2 ** attempt, 30)
            print(f"attempt {attempt}/{retries} failed: {e}; retry in {backoff}s", flush=True)
            if attempt < retries:
                time.sleep(backoff)
    raise SystemExit(f"download failed after {retries} attempts: {last}")


def copy_metadata(src: Path, dst: Path) -> None:
    """Кладёт metadata.json рядом с моделью. В builder-стадии Docker источник и
    приёмник — один и тот же файл (dest == каталог модели в образе), поэтому
    копирование пропускается, иначе shutil.copyfile бросает SameFileError."""
    try:
        if src.resolve() == dst.resolve():
            return
    except OSError:
        pass
    shutil.copyfile(src, dst)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="fetch the pinned MNIST ONNX artifact")
    ap.add_argument("--dest", required=True, help="каталог, куда положить модель (том PVC)")
    ap.add_argument("--metadata", default=str(DEFAULT_METADATA), help="metadata.json с ревизией и sha256")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--retries", type=int, default=5)
    a = ap.parse_args(argv)

    meta_src = Path(a.metadata)
    meta = json.loads(meta_src.read_text())
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / meta["file"]
    meta_dst = dest / "metadata.json"

    if target.is_file():
        digest = sha256_file(target)
        if digest == meta["sha256"]:
            print(f"{target} already present, sha256 ok — nothing to download", flush=True)
            if not meta_dst.is_file():
                copy_metadata(meta_src, meta_dst)
            print(f"model ready: {target} ({target.stat().st_size} bytes)", flush=True)
            return 0
        print(f"{target} present but sha256 differs ({digest}), re-downloading", flush=True)

    url = f"https://huggingface.co/{meta['hf_repo']}/resolve/{meta['hf_revision']}/{meta['file']}"
    print(f"downloading {url}", flush=True)
    data = download(url, a.timeout, a.retries)
    digest = hashlib.sha256(data).hexdigest()
    if digest != meta["sha256"]:
        raise SystemExit(f"sha256 mismatch: got {digest}, expected {meta['sha256']}")

    tmp = dest / f".{meta['file']}.part"
    tmp.write_bytes(data)
    os.replace(tmp, target)  # атомарная публикация: реплики не увидят недокачанный файл
    try:
        os.chmod(target, 0o444)
    except OSError:
        pass
    copy_metadata(meta_src, meta_dst)
    print(f"saved {target} ({len(data)} bytes), sha256 ok", flush=True)
    print(f"metadata copied to {meta_dst}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
