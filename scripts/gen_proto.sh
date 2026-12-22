#!/usr/bin/env sh
# Генерирует Python-стабы gRPC из proto/open_inference_grpc.proto в app/grpc_gen/
set -eu
cd "$(dirname "$0")/.."
mkdir -p app/grpc_gen
python -m grpc_tools.protoc -I proto \
  --python_out=app/grpc_gen --pyi_out=app/grpc_gen --grpc_python_out=app/grpc_gen \
  proto/open_inference_grpc.proto
# сгенерированный код импортирует модуль абсолютно — делаем импорт относительным.
# правим через python, а не `sed -i`: у GNU и BSD/macOS sed несовместимый -i
python - <<'PY'
from pathlib import Path
p = Path("app/grpc_gen/open_inference_grpc_pb2_grpc.py")
old = "import open_inference_grpc_pb2 as"
new = "from . import open_inference_grpc_pb2 as"
lines = p.read_text().splitlines(keepends=True)
out = [(new + ln[len(old):] if ln.startswith(old) else ln) for ln in lines]
p.write_text("".join(out))
PY
touch app/grpc_gen/__init__.py
