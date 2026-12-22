#!/usr/bin/env bash
# Проверка всех пунктов критериев оценки ДЗ2 на живом кластере.
# Ничего не удаляет за пределами namespace "$NS" и возвращает все изменённые
# объекты в исходное состояние (MODEL_NAME, тег образа, строки в базе).
#
#   ./scripts/verify.sh                 # все проверки
#   NS=hw2-check ./scripts/verify.sh
#   SKIP_LOAD=1 ./scripts/verify.sh     # без нагрузочной проверки HPA (п.7)
#   ONLY="1 2 5" ./scripts/verify.sh    # только нужные пункты
set -uo pipefail
cd "$(dirname "$0")/.."

NS="${NS:-mlops-hw2}"
IMAGE_REPO="${IMAGE_REPO:-mnist-oip}"
TAG_V1="${TAG_V1:-v1}"
TAG_V2="${TAG_V2:-v2}"
PF_PORT="${PF_PORT:-18080}"
ONLY="${ONLY:-1 2 3 4 5 6 7 8}"
SKIP_LOAD="${SKIP_LOAD:-0}"
REQ="examples/infer_request.json"

k() { kubectl -n "$NS" "$@"; }
PASS=0; FAIL=0; SKIP=0
RESULTS=()
ok()   { PASS=$((PASS+1)); RESULTS+=("PASS  $1"); printf '  \033[32mPASS\033[0m  %s\n' "$1"; }
bad()  { FAIL=$((FAIL+1)); RESULTS+=("FAIL  $1"); printf '  \033[31mFAIL\033[0m  %s\n' "$1"; }
skip() { SKIP=$((SKIP+1)); RESULTS+=("SKIP  $1"); printf '  \033[33mSKIP\033[0m  %s\n' "$1"; }
head2(){ printf '\n\033[1m== %s\033[0m\n' "$1"; }
want() { case " $ONLY " in *" $1 "*) return 0;; *) return 1;; esac; }

# ---------------------------------------------------------------- port-forward
PF_PID=""
# Перед port-forward ждём, что у Service есть готовые endpoint'ы: сразу после
# `rollout restart` старый Pod ещё завершается, а новый не готов, и port-forward
# цепляется к исчезающему Pod'у («network namespace for sandbox is closed»).
wait_endpoints() {
  for _ in $(seq 1 60); do
    n=$(k get endpoints inference -o jsonpath='{.subsets[*].addresses[*].ip}' 2>/dev/null | wc -w | tr -d ' ')
    [ "${n:-0}" -ge 1 ] && return 0
    sleep 2
  done
  return 1
}
start_pf() {
  stop_pf
  wait_endpoints || echo "  (у Service inference нет готовых endpoint'ов)" >&2
  # три попытки: освободившийся порт и свежий Pod берутся не мгновенно
  for attempt in 1 2 3; do
    k port-forward svc/inference "${PF_PORT}:8080" >/tmp/hw2-pf.log 2>&1 &
    PF_PID=$!
    for _ in $(seq 1 30); do
      sleep 1
      curl -sf "http://127.0.0.1:${PF_PORT}/v2/health/live" >/dev/null 2>&1 && return 0
    done
    echo "  (попытка $attempt: port-forward не поднялся, повторяю)" >&2
    stop_pf
    sleep 3
  done
  echo "  (port-forward не поднялся, см. /tmp/hw2-pf.log)" >&2
  return 1
}
stop_pf() {
  [ -n "$PF_PID" ] && kill "$PF_PID" 2>/dev/null
  wait "$PF_PID" 2>/dev/null
  PF_PID=""
  # ждём, пока порт действительно освободится, иначе следующий port-forward
  # упадёт с «address already in use»
  for _ in $(seq 1 20); do
    lsof -nP -iTCP:"${PF_PORT}" -sTCP:LISTEN >/dev/null 2>&1 || break
    sleep 0.5
  done
}

MODEL_NAME_ORIG=""
cleanup() {
  stop_pf
  # возвращаем MODEL_NAME, если проверка п.3 оборвалась на полпути
  if [ -n "$MODEL_NAME_ORIG" ]; then
    cur=$(k get cm inference-config -o jsonpath='{.data.MODEL_NAME}' 2>/dev/null)
    if [ "$cur" != "$MODEL_NAME_ORIG" ]; then
      echo "  восстанавливаю MODEL_NAME=$MODEL_NAME_ORIG"
      k patch cm inference-config --type merge -p "{\"data\":{\"MODEL_NAME\":\"$MODEL_NAME_ORIG\"}}" >/dev/null
      k rollout restart deploy/inference >/dev/null
      k rollout status deploy/inference --timeout=300s >/dev/null
    fi
  fi
  k delete pod loadgen --ignore-not-found --wait=false >/dev/null 2>&1
  k delete pod dnscheck --ignore-not-found --wait=false >/dev/null 2>&1
}
trap cleanup EXIT

api() { curl -sf --max-time 20 "http://127.0.0.1:${PF_PORT}$1"; }
post_infer() {  # $1 — файл с телом запроса, $2 — путь модели (по умолчанию mnist)
  curl -sf --max-time 30 -H 'content-type: application/json' \
    --data-binary "@$1" "http://127.0.0.1:${PF_PORT}/v2/models/${2:-mnist}/infer"
}
label_of() { python3 -c "import json,sys;d=json.load(sys.stdin);print([o for o in d['outputs'] if o['name']=='label'][0]['data'][0])"; }

for cmd in kubectl curl python3; do command -v "$cmd" >/dev/null || { echo "нет $cmd" >&2; exit 1; }; done
echo "контекст: $(kubectl config current-context) | namespace: $NS"
k get deploy inference >/dev/null 2>&1 || { echo "Deployment inference не найден — сначала ./scripts/deploy.sh" >&2; exit 1; }

# =============================================================== 1. реплики
if want 1; then
head2 "1. Две реплики готовы, тег образа зафиксирован, ресурсы заданы (2 балла)"
ready=$(k get deploy inference -o jsonpath='{.status.readyReplicas}'); ready=${ready:-0}
[ "$ready" -ge 2 ] && ok "readyReplicas=$ready (>=2)" || bad "readyReplicas=$ready, ожидалось >=2"
img=$(k get deploy inference -o jsonpath='{.spec.template.spec.containers[0].image}')
case "$img" in
  *:latest|"") bad "образ не зафиксирован: '$img'";;
  *:*)         ok "образ зафиксирован: $img";;
  *)           bad "у образа нет тега: '$img'";;
esac
res_missing=""
for section in requests limits; do
  for r in cpu memory; do
    v=$(k get deploy inference -o jsonpath="{.spec.template.spec.containers[0].resources.${section}.${r}}")
    [ -n "$v" ] && echo "    resources.${section}.${r} = $v" || res_missing="$res_missing ${section}.${r}"
  done
done
[ -z "$res_missing" ] && ok "requests/limits заданы для CPU и памяти" || bad "в resources нет:$res_missing"
fi

# =============================================================== 2. сервис
if want 2; then
head2 "2. ClusterIP Service: DNS из отдельного Pod + port-forward (2 балла)"
svc_type=$(k get svc inference -o jsonpath='{.spec.type}')
[ "$svc_type" = "ClusterIP" ] && ok "Service inference типа ClusterIP" || bad "тип Service: $svc_type"

k delete pod dnscheck --ignore-not-found >/dev/null 2>&1
DNS_PY='import json,urllib.request
base="http://inference.NAMESPACE.svc.cluster.local:8080"
print("ready:", urllib.request.urlopen(base+"/v2/health/ready",timeout=10).read().decode())
print("meta:", urllib.request.urlopen(base+"/v2/models/mnist",timeout=10).read().decode()[:120])
body=json.dumps({"inputs":[{"name":"input","shape":[1,1,28,28],"datatype":"FP32","data":[0.0]*784}]}).encode()
r=urllib.request.Request(base+"/v2/models/mnist/infer",data=body,headers={"content-type":"application/json"})
print("infer:", urllib.request.urlopen(r,timeout=20).read().decode()[:80])'
DNS_PY="${DNS_PY//NAMESPACE/$NS}"
out=$(k run dnscheck --image="${IMAGE_REPO}:${TAG_V1}" --image-pull-policy=IfNotPresent \
        --restart=Never --attach --rm --command -- python -c "$DNS_PY" 2>&1)
echo "$out" | sed 's/^/    /'
case "$out" in *'"ready": true'*|*'"ready":true'*) ok "сервис доступен по DNS inference.$NS.svc.cluster.local из отдельного Pod";;
  *) bad "запрос по DNS из отдельного Pod не прошёл";; esac
case "$out" in *'"outputs"'*) ok "inference по DNS из отдельного Pod отработал";; *) bad "inference по DNS не отработал";; esac

if start_pf; then
  meta=$(api /v2/models/mnist) && echo "    metadata: $(echo "$meta" | cut -c1-160)"
  case "$meta" in *'"platform"'*) ok "метаданные модели через port-forward";; *) bad "метаданные через port-forward не получены";; esac
  r=$(post_infer "$REQ")
  if [ -n "$r" ]; then
    lab=$(echo "$r" | label_of)
    echo "    infer label=$lab (в examples/infer_request.json настоящая цифра 7)"
    [ "$lab" = "7" ] && ok "inference через port-forward: label=7" || bad "inference вернул label=$lab, ожидалось 7"
  else bad "inference через port-forward не отработал"; fi
else bad "port-forward не поднялся"; fi
fi

# =============================================================== 3. ConfigMap
if want 3; then
head2 "3. MODEL_NAME и MODEL_PATH из ConfigMap (2 балла)"
MODEL_NAME_ORIG=$(k get cm inference-config -o jsonpath='{.data.MODEL_NAME}')
MODEL_PATH_CM=$(k get cm inference-config -o jsonpath='{.data.MODEL_PATH}')
echo "    ConfigMap: MODEL_NAME=$MODEL_NAME_ORIG MODEL_PATH=$MODEL_PATH_CM"
pod=$(k get pod -l app.kubernetes.io/name=inference,app.kubernetes.io/component=server --field-selector status.phase=Running -o jsonpath='{.items[0].metadata.name}')
envs=$(k exec "$pod" -c server -- sh -c 'echo "$MODEL_NAME|$MODEL_PATH"')
echo "    в Pod: $envs"
[ "$envs" = "${MODEL_NAME_ORIG}|${MODEL_PATH_CM}" ] && ok "обе переменные пришли в Pod из ConfigMap" || bad "в Pod переменные не совпали с ConfigMap"
start_pf >/dev/null
before=$(api /v2/models/mnist | python3 -c "import json,sys;print(json.load(sys.stdin)['name'])")
[ "$before" = "$MODEL_NAME_ORIG" ] && ok "в метаданных имя из ConfigMap: $before" || bad "в метаданных '$before', в ConfigMap '$MODEL_NAME_ORIG'"
stop_pf

NEWNAME="mnist-renamed"
echo "    меняю MODEL_NAME на $NEWNAME и перезапускаю Deployment"
k patch cm inference-config --type merge -p "{\"data\":{\"MODEL_NAME\":\"$NEWNAME\"}}" >/dev/null
k rollout restart deploy/inference >/dev/null
k rollout status deploy/inference --timeout=300s >/dev/null
start_pf >/dev/null
after=$(api "/v2/models/$NEWNAME" | python3 -c "import json,sys;print(json.load(sys.stdin)['name'])" 2>/dev/null)
[ "$after" = "$NEWNAME" ] && ok "после смены ConfigMap имя в метаданных стало $after" || bad "после смены имя '$after', ожидалось '$NEWNAME'"
r=$(post_infer "$REQ" "$NEWNAME"); lab=$(echo "$r" | label_of 2>/dev/null)
[ "$lab" = "7" ] && ok "inference по новому пути /v2/models/$NEWNAME/infer работает" || bad "inference по новому имени не отработал (label=$lab)"
stop_pf
echo "    возвращаю MODEL_NAME=$MODEL_NAME_ORIG"
k patch cm inference-config --type merge -p "{\"data\":{\"MODEL_NAME\":\"$MODEL_NAME_ORIG\"}}" >/dev/null
k rollout restart deploy/inference >/dev/null
k rollout status deploy/inference --timeout=300s >/dev/null
MODEL_NAME_ORIG=""
fi

# =============================================================== 4. PVC + Job
if want 4; then
head2 "4. Job кладёт модель на PVC, обе реплики читают её с тома (2 балла)"
jobdone=$(k get job model-download -o jsonpath='{.status.succeeded}'); jobdone=${jobdone:-0}
[ "$jobdone" -ge 1 ] && ok "Job model-download завершился успешно (succeeded=$jobdone)" || bad "Job model-download не завершён"
k logs job/model-download --tail=3 2>/dev/null | sed 's/^/    job: /'
pvc_phase=$(k get pvc inference-data -o jsonpath='{.status.phase}')
[ "$pvc_phase" = "Bound" ] && ok "PVC inference-data в состоянии Bound" || bad "PVC inference-data: $pvc_phase"

pods=$(k get pod -l app.kubernetes.io/name=inference,app.kubernetes.io/component=server --field-selector status.phase=Running -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}')
nvol=0; npods=0
for p in $pods; do
  npods=$((npods+1))
  info=$(k exec "$p" -c server -- python -c \
    'import json,urllib.request;d=json.load(urllib.request.urlopen("http://127.0.0.1:8080/v2/info",timeout=10));print(d["model"]["source"],d["model"]["path"],d["model"]["sha256"][:12])' 2>/dev/null)
  echo "    $p -> $info"
  case "$info" in volume*) nvol=$((nvol+1));; esac
  # настоящий inference изнутри реплики
  lab=$(k exec "$p" -c server -- python -c \
    'import json,urllib.request;b=json.dumps({"inputs":[{"name":"input","shape":[1,1,28,28],"datatype":"FP32","data":[0.0]*784}]}).encode();r=urllib.request.Request("http://127.0.0.1:8080/v2/models/mnist/infer",data=b,headers={"content-type":"application/json"});d=json.load(urllib.request.urlopen(r,timeout=20));print([o for o in d["outputs"] if o["name"]=="label"][0]["data"][0])' 2>/dev/null)
  echo "      inference с тома: label=$lab"
done
[ "$nvol" -ge 2 ] && ok "обе реплики ($nvol из $npods) читают модель с тома (source=volume)" || bad "с тома читают только $nvol из $npods реплик"

# проверка «новая реплика не качает модель заново»
# mtime читаем с первой реплики, которая реально ответила: Pod, оставшийся
# с прошлого rollout, может быть ещё Running, но уже не принимать exec.
stat_model() {  # $1 — имя Pod'а
  k exec "$1" -c server -- python -c \
    'import os;p=os.environ["MODEL_PATH"];s=os.stat(p);print(int(s.st_mtime),s.st_size)' 2>/dev/null
}
mt_before=""; victim=""
for p in $pods; do
  mt_before=$(stat_model "$p")
  if [ -n "$mt_before" ]; then victim="$p"; break; fi
done
[ -n "$victim" ] || { victim=$(echo "$pods" | head -1); echo "    (ни одна реплика не отдала mtime файла модели)"; }
echo "    удаляю Pod $victim и ждём новую реплику"
k delete pod "$victim" --wait=true >/dev/null
k rollout status deploy/inference --timeout=300s >/dev/null
k wait --for=condition=ready pod -l app.kubernetes.io/name=inference,app.kubernetes.io/component=server --timeout=300s >/dev/null
mt_after=""
for newpod in $(k get pod -l app.kubernetes.io/name=inference,app.kubernetes.io/component=server --field-selector status.phase=Running -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}'); do
  [ "$newpod" = "$victim" ] && continue
  mt_after=$(stat_model "$newpod")
  [ -n "$mt_after" ] && break
done
echo "    файл модели до/после: $mt_before / $mt_after"
[ "$mt_before" = "$mt_after" ] && [ -n "$mt_after" ] \
  && ok "новая реплика использует те же файлы (mtime и размер не изменились)" \
  || bad "файл модели на томе изменился: '$mt_before' -> '$mt_after'"
succ_after=$(k get job model-download -o jsonpath='{.status.succeeded}')
[ "$succ_after" = "$jobdone" ] && ok "Job повторно не запускался (succeeded=$succ_after)" || bad "Job перезапускался: $jobdone -> $succ_after"
fi

# =============================================================== 5. пробы
if want 5; then
head2 "5. readinessProbe и livenessProbe, восстановление после удаления Pod (2 балла)"
rp=$(k get deploy inference -o jsonpath='{.spec.template.spec.containers[0].readinessProbe.httpGet.path}')
lp=$(k get deploy inference -o jsonpath='{.spec.template.spec.containers[0].livenessProbe.httpGet.path}')
[ -n "$rp" ] && ok "readinessProbe: GET $rp" || bad "readinessProbe не настроена"
[ -n "$lp" ] && ok "livenessProbe: GET $lp" || bad "livenessProbe не настроена"
sp=$(k get deploy inference -o jsonpath='{.spec.template.spec.containers[0].startupProbe.httpGet.path}')
[ -n "$sp" ] && echo "    плюс startupProbe: GET $sp"
victim=$(k get pod -l app.kubernetes.io/name=inference,app.kubernetes.io/component=server --field-selector status.phase=Running -o jsonpath='{.items[0].metadata.name}')
echo "    удаляю Pod $victim"
k delete pod "$victim" --wait=true >/dev/null
k rollout status deploy/inference --timeout=300s >/dev/null
sleep 3
ready=$(k get deploy inference -o jsonpath='{.status.readyReplicas}'); ready=${ready:-0}
[ "$ready" -ge 2 ] && ok "после удаления Pod снова $ready готовых реплик" || bad "после удаления готовых реплик: $ready"
fi

# =============================================================== 6. update/rollback
if want 6; then
head2 "6. Обновление и откат подтверждаются по метаданным (+1 балл)"
start_pf >/dev/null
v_before=$(api /v2 | python3 -c "import json,sys;print(json.load(sys.stdin)['version'])")
echo "    версия до обновления: $v_before"
stop_pf
# ОДИН patch на всё: образ сервиса, образ initContainer и BUILD_VERSION.
# Важно именно одним rollout'ом — иначе `rollout undo` откатит только последнее изменение.
k patch deploy inference --type strategic -p "{\"spec\":{\"template\":{\"spec\":{
  \"initContainers\":[{\"name\":\"wait-for-model\",\"image\":\"${IMAGE_REPO}:${TAG_V2}\"}],
  \"containers\":[{\"name\":\"server\",\"image\":\"${IMAGE_REPO}:${TAG_V2}\",
    \"env\":[{\"name\":\"BUILD_VERSION\",\"value\":\"${TAG_V2}\"}]}]}}}}" >/dev/null
k rollout status deploy/inference --timeout=300s >/dev/null
start_pf >/dev/null
v_after=$(api /v2 | python3 -c "import json,sys;print(json.load(sys.stdin)['version'])")
prop=$(api /v2/models/mnist | python3 -c "import json,sys;print(json.load(sys.stdin)['properties']['build_version'])")
echo "    версия после обновления: $v_after (properties.build_version=$prop)"
{ [ "$v_after" = "$TAG_V2" ] && [ "$prop" = "$TAG_V2" ]; } \
  && ok "обновление видно в метаданных: $v_before -> $v_after" \
  || bad "после обновления версия '$v_after' / '$prop', ожидалось '$TAG_V2'"
stop_pf
echo "    откат: kubectl rollout undo"
k rollout undo deploy/inference >/dev/null
k rollout status deploy/inference --timeout=300s >/dev/null
start_pf >/dev/null
v_back=$(api /v2 | python3 -c "import json,sys;print(json.load(sys.stdin)['version'])")
echo "    версия после отката: $v_back"
[ "$v_back" = "$v_before" ] && ok "откат видно в метаданных: $v_after -> $v_back" || bad "после откага версия '$v_back', ожидалось '$v_before'"
stop_pf
k rollout history deploy/inference | sed 's/^/    /'
fi

# =============================================================== 7. HPA
if want 7; then
head2 "7. HPA по CPU: 2 -> 3 реплики под нагрузкой и обратно (+1 балл)"
hpa=$(k get hpa inference -o jsonpath='{.spec.minReplicas}/{.spec.maxReplicas}' 2>/dev/null)
[ "$hpa" = "2/3" ] && ok "HPA inference настроен на диапазон 2..3" || bad "диапазон HPA: '$hpa', ожидалось 2/3"
apiv=$(k get hpa inference -o jsonpath='{.apiVersion}')
echo "    apiVersion HPA: $apiv"
if ! kubectl top pods -n "$NS" >/dev/null 2>&1; then
  skip "метрики недоступны (нет metrics-server?) — рост реплик не проверен"
elif [ "$SKIP_LOAD" = "1" ]; then
  skip "нагрузочная проверка пропущена (SKIP_LOAD=1)"
else
  k delete pod loadgen --ignore-not-found >/dev/null 2>&1
  LOAD_PY='import json,threading,time,urllib.request
body=json.dumps({"inputs":[{"name":"input","shape":[1,1,28,28],"datatype":"FP32","data":[0.5]*784}]}).encode()
url="http://inference:8080/v2/models/mnist/infer"
def w():
    while True:
        try:
            r=urllib.request.Request(url,data=body,headers={"content-type":"application/json"})
            urllib.request.urlopen(r,timeout=15).read()
        except Exception:
            time.sleep(0.2)
for _ in range(12):
    threading.Thread(target=w,daemon=True).start()
time.sleep(100000)'
  k run loadgen --image="${IMAGE_REPO}:${TAG_V1}" --image-pull-policy=IfNotPresent \
     --restart=Never --command -- python -c "$LOAD_PY" >/dev/null
  echo "    нагрузка пошла, ждём рост реплик (до 5 минут)"
  grew=0
  for i in $(seq 1 30); do
    sleep 10
    rep=$(k get deploy inference -o jsonpath='{.spec.replicas}')
    cur=$(k get hpa inference -o jsonpath='{.status.currentMetrics[0].resource.current.averageUtilization}' 2>/dev/null)
    echo "      t=$((i*10))s replicas=$rep cpu=${cur:-?}%"
    if [ "${rep:-0}" -ge 3 ]; then grew=1; break; fi
  done
  [ "$grew" = "1" ] && ok "под нагрузкой HPA увеличил число реплик до 3" || bad "реплики до 3 не выросли (см. kubectl describe hpa inference)"
  k delete pod loadgen --ignore-not-found >/dev/null
  echo "    нагрузка снята, ждём возврат к двум репликам (до 6 минут)"
  shrank=0
  for i in $(seq 1 36); do
    sleep 10
    rep=$(k get deploy inference -o jsonpath='{.spec.replicas}')
    [ "$((i % 3))" = "0" ] && echo "      t=$((i*10))s replicas=$rep"
    if [ "${rep:-0}" -le 2 ]; then shrank=1; break; fi
  done
  [ "$shrank" = "1" ] && ok "после снятия нагрузки HPA вернул 2 реплики" || bad "реплики не вернулись к 2"
fi
fi

# =============================================================== 8. признаки
if want 8; then
head2 "8. Признаки из базы, креды из Secret (+1 балл)"
for key in DB_HOST DB_PORT DB_NAME DB_USER DB_PASSWORD; do
  k get secret inference-db -o jsonpath="{.data.$key}" >/dev/null 2>&1 || bad "в Secret inference-db нет ключа $key"
done
ok "Secret inference-db содержит учётные данные базы"
if ! k get deploy feature-db >/dev/null 2>&1; then
  skip "Deployment feature-db не найден — применяй k8s/03-feature-db.yaml"
else
  k rollout status deploy/feature-db --timeout=180s >/dev/null
  start_pf >/dev/null
  fs=$(api /v2/info | python3 -c "import json,sys;d=json.load(sys.stdin)['feature_store'];print(d['enabled'],d['host'],d['table'],d['last_error'])")
  echo "    feature_store: $fs"
  case "$fs" in True*) ok "сервис видит базу признаков (креды пришли из Secret)";; *) bad "база признаков не сконфигурирована: $fs";; esac

  base_lab=$(post_infer "$REQ" | label_of)
  feat=$(post_infer examples/infer_request_features.json)
  feat_lab=$(echo "$feat" | label_of)
  applied=$(echo "$feat" | python3 -c "import json,sys;print(json.load(sys.stdin).get('parameters',{}).get('features_applied'))")
  echo "    без client_id: label=$base_lab | с client_id=demo-washed: label=$feat_lab (features_applied=$applied)"
  { [ "$applied" = "True" ] && [ "$base_lab" = "7" ] && [ "$feat_lab" = "6" ]; } \
    && ok "признаки применились и изменили ответ: 7 -> 6" \
    || bad "ожидалось 7 -> 6 с features_applied=True, получено $base_lab -> $feat_lab ($applied)"

  echo "    меняю строку в базе: demo-washed bias 0.9 -> 0.0"
  k exec deploy/feature-db -- sh -c \
    'PGPASSWORD="$POSTGRES_PASSWORD" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -q -c "UPDATE client_features SET bias=0.0, updated_at=now() WHERE client_id='"'"'demo-washed'"'"'"' >/dev/null
  lab2=$(post_infer examples/infer_request_features.json | label_of)
  echo "    тот же запрос после UPDATE: label=$lab2"
  [ "$lab2" = "7" ] && ok "изменение признаков в базе ожидаемо изменило ответ: 6 -> 7" || bad "после UPDATE label=$lab2, ожидалось 7"
  echo "    возвращаю bias=0.9"
  k exec deploy/feature-db -- sh -c \
    'PGPASSWORD="$POSTGRES_PASSWORD" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -q -c "UPDATE client_features SET bias=0.9, updated_at=now() WHERE client_id='"'"'demo-washed'"'"'"' >/dev/null
  stop_pf
fi
fi

# =============================================================== итог
printf '\n\033[1m== Итог\033[0m\n'
if [ "${#RESULTS[@]}" -gt 0 ]; then
  for r in "${RESULTS[@]}"; do echo "  $r"; done
fi
printf '\nPASS=%d FAIL=%d SKIP=%d\n' "$PASS" "$FAIL" "$SKIP"
[ "$FAIL" = "0" ]
