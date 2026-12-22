#!/usr/bin/env bash
# Применяет манифесты ДЗ2 в namespace (по умолчанию mlops-hw2) и ждёт готовности.
# Идемпотентен, ничего не удаляет. Namespace можно задать переменной NS —
# манифесты от него не зависят.
#
#   ./scripts/deploy.sh
#   NS=hw2-check ./scripts/deploy.sh
set -euo pipefail
cd "$(dirname "$0")/.."

NS="${NS:-mlops-hw2}"
k() { kubectl -n "$NS" "$@"; }

command -v kubectl >/dev/null || { echo "нет kubectl" >&2; exit 1; }
echo "== контекст: $(kubectl config current-context)   namespace: $NS"

kubectl get ns "$NS" >/dev/null 2>&1 || kubectl create ns "$NS"

echo "== 1/5 конфигурация, креды, том"
k apply -f k8s/00-configmap.yaml -f k8s/01-secret-inference-db.yaml -f k8s/02-pvc.yaml

echo "== 2/5 тестовая база признаков"
k apply -f k8s/03-feature-db.yaml
k rollout status deploy/feature-db --timeout=180s

echo "== 3/5 Job model-download (кладёт модель на PVC)"
# Job иммутабелен: если он уже есть и завершился — повторно не применяем
if k get job model-download >/dev/null 2>&1; then
  echo "   Job model-download уже существует"
else
  k apply -f k8s/04-job-model-download.yaml
fi
k wait --for=condition=complete job/model-download --timeout=300s
echo "   логи Job:"; k logs job/model-download --tail=5 | sed 's/^/     /'

echo "== 4/5 Deployment, Service, HPA"
k apply -f k8s/05-deployment.yaml -f k8s/06-service.yaml -f k8s/07-hpa.yaml
k rollout status deploy/inference --timeout=300s

echo "== 5/5 итог"
k get deploy,svc,pvc,job,hpa,cm,secret -o wide 2>/dev/null | sed 's/^/  /'
k get pods -o wide | sed 's/^/  /'
echo
echo "Проверка: ./scripts/verify.sh   (NS=$NS)"
echo "Доступ руками:  kubectl -n $NS port-forward svc/inference 8080:8080"
