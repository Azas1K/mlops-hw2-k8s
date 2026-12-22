#!/usr/bin/env bash
# Готовит локальный кластер для ДЗ2: kind + metrics-server + образы в кластере.
# Идемпотентен: повторный запуск ничего не ломает и ничего не удаляет
# за пределами кластера kind-"$CLUSTER".
#
#   ./scripts/bootstrap_cluster.sh
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER="${CLUSTER:-mlops-hw2}"
IMAGE_REPO="${IMAGE_REPO:-mnist-oip}"
TAGS="${TAGS:-v1 v2}"
METRICS_SERVER_VERSION="${METRICS_SERVER_VERSION:-v0.7.2}"

need() { command -v "$1" >/dev/null || { echo "нет $1: brew install $2" >&2; exit 1; }; }
need docker docker
need kind kind
need kubectl kubectl
docker info >/dev/null 2>&1 || { echo "демон docker недоступен: запусти Docker Desktop" >&2; exit 1; }

# ---------- 1. кластер ----------
if kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  echo "== кластер kind '$CLUSTER' уже есть"
else
  echo "== создаю кластер kind '$CLUSTER'"
  kind create cluster --config scripts/kind-cluster.yaml --wait 180s
fi
kubectl config use-context "kind-${CLUSTER}"
kubectl cluster-info
echo "== права в кластере (нужны админские):"
kubectl auth can-i '*' '*' --all-namespaces || true

# ---------- 2. metrics-server (нужен для HPA) ----------
if kubectl -n kube-system get deploy metrics-server >/dev/null 2>&1; then
  echo "== metrics-server уже установлен"
else
  echo "== ставлю metrics-server ${METRICS_SERVER_VERSION}"
  kubectl apply -f "https://github.com/kubernetes-sigs/metrics-server/releases/download/${METRICS_SERVER_VERSION}/components.yaml"
fi
# в kind сертификаты kubelet самоподписанные — без этого флага metrics-server не стартует
echo "== включаю --kubelet-insecure-tls"
kubectl -n kube-system patch deploy metrics-server --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]' 2>/dev/null \
  || echo "   (флаг уже стоит)"
kubectl -n kube-system rollout status deploy/metrics-server --timeout=180s

echo "== ждём первые метрики (до 2 минут)"
for _ in $(seq 1 24); do
  if kubectl top nodes >/dev/null 2>&1; then echo "   метрики доступны"; break; fi
  sleep 5
done
kubectl top nodes || echo "   ВНИМАНИЕ: kubectl top пока не отвечает, HPA начнёт работать позже"

# ---------- 3. образы ----------
./scripts/build_images.sh
for tag in $TAGS; do
  ref="${IMAGE_REPO}:${tag}"
  echo "== загружаю $ref в кластер"
  kind load docker-image "$ref" --name "$CLUSTER"
done
echo
echo "Готово. Дальше: ./scripts/deploy.sh"
