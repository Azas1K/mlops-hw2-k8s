#!/usr/bin/env bash
# Собирает два тега образа: v1 и v2. Версия сборки попадает в метаданные
# (GET /v2 → version, properties.build_version), поэтому обновление и откат
# в кластере видны по ответу сервиса.
#
#   ./scripts/build_images.sh            # собрать оба тега, если их нет
#   FORCE=1 ./scripts/build_images.sh    # пересобрать принудительно
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE_REPO="${IMAGE_REPO:-mnist-oip}"
TAGS="${TAGS:-v1 v2}"
FORCE="${FORCE:-0}"

command -v docker >/dev/null || { echo "docker не найден: запусти Docker Desktop" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "демон docker недоступен: запусти Docker Desktop" >&2; exit 1; }

for tag in $TAGS; do
  ref="${IMAGE_REPO}:${tag}"
  if [ "$FORCE" != "1" ] && docker image inspect "$ref" >/dev/null 2>&1; then
    echo "== $ref уже собран, пропускаю (FORCE=1 чтобы пересобрать)"
    continue
  fi
  echo "== собираю $ref (BUILD_VERSION=$tag)"
  docker build --build-arg "BUILD_VERSION=${tag}" -t "$ref" .
done

docker image ls "${IMAGE_REPO}" --format '  {{.Repository}}:{{.Tag}}  {{.Size}}'
