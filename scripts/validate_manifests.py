"""Статическая проверка манифестов k8s/ без кластера.

Ловит то, что иначе выяснится только при kubectl apply: расхождения имён,
селекторов, ключей ConfigMap/Secret, ссылок на тома и портов.

    python3 scripts/validate_manifests.py
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("нужен pyyaml: pip install pyyaml")

ROOT = Path(__file__).resolve().parent.parent
K8S = ROOT / "k8s"

REQUIRED = {  # имена, заданные условием ДЗ2
    ("Deployment", "inference"),
    ("Service", "inference"),
    ("ConfigMap", "inference-config"),
    ("PersistentVolumeClaim", "inference-data"),
    ("Job", "model-download"),
    ("Secret", "inference-db"),
    ("HorizontalPodAutoscaler", "inference"),
}
APIVERSIONS = {
    "Deployment": "apps/v1",
    "Service": "v1",
    "ConfigMap": "v1",
    "Secret": "v1",
    "PersistentVolumeClaim": "v1",
    "Job": "batch/v1",
    "HorizontalPodAutoscaler": "autoscaling/v2",
}

errors: list[str] = []
warns: list[str] = []


def err(msg: str) -> None:
    errors.append(msg)


def warn(msg: str) -> None:
    warns.append(msg)


# ------------------------------------------------------------------ загрузка
docs: list[dict] = []
for path in sorted(K8S.glob("*.yaml")):
    try:
        loaded = list(yaml.safe_load_all(path.read_text()))
    except yaml.YAMLError as e:
        err(f"{path.name}: YAML не парсится: {e}")
        continue
    for d in loaded:
        if d is None:
            continue
        if not isinstance(d, dict) or "kind" not in d or "metadata" not in d:
            err(f"{path.name}: документ без kind/metadata")
            continue
        d["__file"] = path.name
        docs.append(d)

by_kind: dict[tuple[str, str], dict] = {}
for d in docs:
    key = (d["kind"], d["metadata"]["name"])
    if key in by_kind:
        err(f"дубликат ресурса {key[0]}/{key[1]} ({d['__file']} и {by_kind[key]['__file']})")
    by_kind[key] = d

print(f"найдено {len(docs)} ресурсов в {len(list(K8S.glob('*.yaml')))} файлах:")
for d in docs:
    print(f"  {d['__file']:32} {d['kind']:26} {d['metadata']['name']}")

# ------------------------------------------------------- обязательные имена
for key in sorted(REQUIRED):
    if key not in by_kind:
        err(f"нет обязательного ресурса {key[0]} с именем '{key[1]}'")

for d in docs:
    want = APIVERSIONS.get(d["kind"])
    if want and d["apiVersion"] != want:
        err(f"{d['__file']}: {d['kind']}/{d['metadata']['name']} apiVersion={d['apiVersion']}, ожидался {want}")
    if d["metadata"].get("namespace"):
        err(f"{d['__file']}: у {d['kind']}/{d['metadata']['name']} зашит namespace — манифест должен быть namespace-независимым")

cm = by_kind.get(("ConfigMap", "inference-config"), {}).get("data", {})
secret = by_kind.get(("Secret", "inference-db"), {})
secret_keys = set(secret.get("stringData", {})) | set(secret.get("data", {}))

for key in ("MODEL_NAME", "MODEL_PATH"):
    if key not in cm:
        err(f"в ConfigMap inference-config нет ключа {key} (пункт 3 условия)")

# ------------------------------------------------------------------ Deployment
dep = by_kind.get(("Deployment", "inference"))
if dep:
    spec = dep["spec"]
    tpl = spec["template"]
    sel = spec["selector"]["matchLabels"]
    labels = tpl["metadata"]["labels"]
    if not all(labels.get(k) == v for k, v in sel.items()):
        err(f"Deployment inference: selector {sel} не совпадает с labels Pod {labels}")
    if spec.get("replicas") != 2:
        err(f"Deployment inference: replicas={spec.get('replicas')}, условие требует 2")

    pod = tpl["spec"]
    containers = pod["containers"]
    if len(containers) != 1:
        warn(f"Deployment inference: контейнеров {len(containers)}")
    c = containers[0]

    image = c.get("image", "")
    if ":" not in image or image.endswith(":latest"):
        err(f"Deployment inference: тег образа не зафиксирован: '{image}'")
    tag = image.split(":")[-1]

    res = c.get("resources", {})
    for section in ("requests", "limits"):
        for r in ("cpu", "memory"):
            if r not in res.get(section, {}):
                err(f"Deployment inference: нет resources.{section}.{r}")

    port_names = {p["name"] for p in c.get("ports", []) if "name" in p}
    for probe in ("readinessProbe", "livenessProbe"):
        if probe not in c:
            err(f"Deployment inference: нет {probe} (пункт 5 условия)")
        else:
            hg = c[probe].get("httpGet", {})
            if hg.get("port") not in port_names:
                err(f"Deployment inference: {probe}.httpGet.port='{hg.get('port')}' нет среди портов {port_names}")
    rp = c.get("readinessProbe", {}).get("httpGet", {}).get("path")
    if rp and cm.get("MODEL_NAME", "") and cm["MODEL_NAME"] in str(rp):
        err(f"readinessProbe зависит от MODEL_NAME ({rp}) — смена имени в ConfigMap сломает пробу")

    # ConfigMap и Secret как источники переменных
    sources = {"configMap": set(), "secret": set()}
    for ef in c.get("envFrom", []):
        if "configMapRef" in ef:
            name = ef["configMapRef"]["name"]
            if ("ConfigMap", name) not in by_kind:
                err(f"Deployment inference: envFrom ссылается на несуществующий ConfigMap '{name}'")
            else:
                sources["configMap"].add(name)
        if "secretRef" in ef:
            name = ef["secretRef"]["name"]
            if ("Secret", name) not in by_kind and not ef["secretRef"].get("optional"):
                err(f"Deployment inference: envFrom ссылается на несуществующий Secret '{name}'")
            else:
                sources["secret"].add(name)
    if "inference-config" not in sources["configMap"]:
        err("Deployment inference: MODEL_NAME/MODEL_PATH не приходят из ConfigMap inference-config")
    if "inference-db" not in sources["secret"]:
        warn("Deployment inference: Secret inference-db не подключён (доп. задание 8)")

    # BUILD_VERSION задаётся ТОЛЬКО образом (ARG/ENV в Dockerfile). Если задать её
    # здесь, значение из манифеста перекроет образ, сервис будет отдавать одну и ту
    # же версию на любом теге, и обновление с откатом станут неразличимы.
    env_names = {e["name"] for e in c.get("env", [])}
    if "BUILD_VERSION" in env_names:
        err("Deployment inference: BUILD_VERSION задан в манифесте и перекроет версию "
            "из образа — обновление и откат (доп. задание 6) не будут видны в метаданных")

    # том с моделью: смонтирован readOnly в контейнер сервиса
    vols = {v["name"]: v for v in pod.get("volumes", [])}
    pvc_vols = {n: v for n, v in vols.items() if "persistentVolumeClaim" in v}
    if not pvc_vols:
        err("Deployment inference: нет тома из PVC (пункт 4 условия)")
    for n, v in pvc_vols.items():
        claim = v["persistentVolumeClaim"]["claimName"]
        if ("PersistentVolumeClaim", claim) not in by_kind:
            err(f"Deployment inference: том {n} ссылается на несуществующий PVC '{claim}'")
    mounts = {m["name"]: m for m in c.get("volumeMounts", [])}
    for n in pvc_vols:
        if n not in mounts:
            err(f"Deployment inference: том {n} не смонтирован в контейнер сервиса")
        elif not mounts[n].get("readOnly"):
            err(f"Deployment inference: том {n} смонтирован не в режиме readOnly (пункт 4 условия)")
    for m in c.get("volumeMounts", []):
        if m["name"] not in vols:
            err(f"Deployment inference: volumeMount '{m['name']}' без соответствующего volume")

    # MODEL_PATH должен лежать внутри точки монтирования тома
    mp = cm.get("MODEL_PATH", "")
    mount_paths = [mounts[n]["mountPath"] for n in pvc_vols if n in mounts]
    if mp and mount_paths and not any(mp.startswith(p.rstrip("/") + "/") for p in mount_paths):
        err(f"MODEL_PATH={mp} не находится внутри точек монтирования тома {mount_paths}")

    # initContainer, ждущий модель
    inits = pod.get("initContainers", [])
    if not inits:
        warn("Deployment inference: нет initContainer, ожидающего модель на томе")
    for ic in inits:
        if ic.get("image", "").split(":")[-1] != tag:
            err(f"initContainer {ic['name']}: тег образа '{ic.get('image')}' не совпадает с тегом сервиса '{tag}'")
        for m in ic.get("volumeMounts", []):
            if m["name"] not in vols:
                err(f"initContainer {ic['name']}: volumeMount '{m['name']}' без volume")
        for e in ic.get("env", []):
            ref = e.get("valueFrom", {}).get("configMapKeyRef")
            if ref and ref["key"] not in cm:
                err(f"initContainer {ic['name']}: ключа '{ref['key']}' нет в ConfigMap {ref['name']}")

# ------------------------------------------------------------------- Service
svc = by_kind.get(("Service", "inference"))
if svc and dep:
    if svc["spec"].get("type") != "ClusterIP":
        err(f"Service inference: type={svc['spec'].get('type')}, условие требует ClusterIP")
    ssel = svc["spec"]["selector"]
    plabels = dep["spec"]["template"]["metadata"]["labels"]
    if not all(plabels.get(k) == v for k, v in ssel.items()):
        err(f"Service inference: selector {ssel} не выбирает Pod'ы Deployment {plabels}")
    cport_names = {p["name"] for p in dep["spec"]["template"]["spec"]["containers"][0].get("ports", [])}
    for p in svc["spec"]["ports"]:
        tp = p.get("targetPort")
        if isinstance(tp, str) and tp not in cport_names:
            err(f"Service inference: targetPort '{tp}' нет среди портов контейнера {cport_names}")

# ----------------------------------------------------------------------- Job
job = by_kind.get(("Job", "model-download"))
if job and dep:
    jpod = job["spec"]["template"]["spec"]
    jc = jpod["containers"][0]
    jvols = {v["name"]: v for v in jpod.get("volumes", [])}
    claims = [v["persistentVolumeClaim"]["claimName"] for v in jvols.values() if "persistentVolumeClaim" in v]
    if "inference-data" not in claims:
        err("Job model-download: не монтирует PVC inference-data")
    for m in jc.get("volumeMounts", []):
        if m["name"] not in jvols:
            err(f"Job model-download: volumeMount '{m['name']}' без volume")
        if m["name"] in jvols and "persistentVolumeClaim" in jvols[m["name"]] and m.get("readOnly"):
            err("Job model-download: том модели смонтирован readOnly — Job не сможет записать модель")
    if jc.get("image") != dep["spec"]["template"]["spec"]["containers"][0]["image"]:
        warn(f"Job использует образ {jc.get('image')}, а сервис — "
             f"{dep['spec']['template']['spec']['containers'][0]['image']}")
    for e in jc.get("env", []):
        ref = e.get("valueFrom", {}).get("configMapKeyRef")
        if ref and ref["key"] not in cm:
            err(f"Job model-download: ключа '{ref['key']}' нет в ConfigMap {ref['name']}")
    # каталог, куда Job кладёт модель, и MODEL_PATH должны сойтись
    vol_dir = cm.get("MODEL_VOLUME_DIR")
    mp = cm.get("MODEL_PATH", "")
    if vol_dir and mp and not mp.startswith(vol_dir.rstrip("/") + "/"):
        err(f"MODEL_PATH={mp} не лежит в MODEL_VOLUME_DIR={vol_dir}: Job положит модель не туда, где её ищет сервис")
    jmounts = [m["mountPath"] for m in jc.get("volumeMounts", []) if m["name"] in claims or True]
    if vol_dir and not any(vol_dir.startswith(m.rstrip("/") + "/") or vol_dir == m.rstrip("/") for m in jmounts):
        err(f"Job model-download: MODEL_VOLUME_DIR={vol_dir} вне точек монтирования {jmounts}")

# ----------------------------------------------------------------------- PVC
pvc = by_kind.get(("PersistentVolumeClaim", "inference-data"))
if pvc:
    modes = pvc["spec"].get("accessModes", [])
    if not modes:
        err("PVC inference-data: не задан accessModes")
    elif modes != ["ReadWriteOnce"]:
        warn(f"PVC inference-data: accessModes={modes} (в kind доступен только ReadWriteOnce)")
    if not pvc["spec"].get("resources", {}).get("requests", {}).get("storage"):
        err("PVC inference-data: не задан размер")

# ----------------------------------------------------------------------- HPA
hpa = by_kind.get(("HorizontalPodAutoscaler", "inference"))
if hpa:
    s = hpa["spec"]
    tgt = s["scaleTargetRef"]
    if (tgt["kind"], tgt["name"]) != ("Deployment", "inference"):
        err(f"HPA inference: scaleTargetRef {tgt} должен указывать на Deployment/inference")
    if (s.get("minReplicas"), s.get("maxReplicas")) != (2, 3):
        err(f"HPA inference: диапазон {s.get('minReplicas')}..{s.get('maxReplicas')}, условие требует 2..3")
    metrics = s.get("metrics", [])
    if not any(m.get("resource", {}).get("name") == "cpu" for m in metrics):
        err("HPA inference: метрика cpu не настроена")
    for m in metrics:
        if m.get("resource", {}).get("name") == "cpu":
            t = m["resource"]["target"]
            if t.get("type") == "Utilization" and dep:
                reqs = dep["spec"]["template"]["spec"]["containers"][0].get("resources", {}).get("requests", {})
                if "cpu" not in reqs:
                    err("HPA по Utilization требует requests.cpu у контейнера")

# --------------------------------------------------------- база признаков
fdb = by_kind.get(("Deployment", "feature-db"))
fsvc = by_kind.get(("Service", "feature-db"))
if fdb and fsvc:
    plabels = fdb["spec"]["template"]["metadata"]["labels"]
    if not all(plabels.get(k) == v for k, v in fsvc["spec"]["selector"].items()):
        err("Service feature-db: selector не выбирает Pod'ы Deployment feature-db")
    fc = fdb["spec"]["template"]["spec"]["containers"][0]
    fport_names = {p["name"] for p in fc.get("ports", [])}
    for p in fsvc["spec"]["ports"]:
        if isinstance(p.get("targetPort"), str) and p["targetPort"] not in fport_names:
            err(f"Service feature-db: targetPort '{p['targetPort']}' нет среди портов {fport_names}")
    for e in fc.get("env", []):
        ref = e.get("valueFrom", {}).get("secretKeyRef")
        if ref:
            if ("Secret", ref["name"]) not in by_kind:
                err(f"feature-db: Secret '{ref['name']}' не описан в манифестах")
            elif ref["key"] not in secret_keys:
                err(f"feature-db: ключа '{ref['key']}' нет в Secret {ref['name']} (есть: {sorted(secret_keys)})")
    # init-скрипт схемы
    vol_names = {v["name"]: v for v in fdb["spec"]["template"]["spec"].get("volumes", [])}
    init_cm = None
    for v in vol_names.values():
        if "configMap" in v:
            init_cm = v["configMap"]["name"]
    if init_cm and ("ConfigMap", init_cm) not in by_kind:
        err(f"feature-db: ConfigMap '{init_cm}' с init-скриптом не описан")
    if init_cm:
        data = by_kind[("ConfigMap", init_cm)].get("data", {})
        sql = "\n".join(data.values())
        table = secret.get("stringData", {}).get("DB_TABLE", "client_features")
        if table not in sql:
            err(f"init-скрипт не создаёт таблицу '{table}' из Secret.DB_TABLE")
        for col in ("client_id", "scale", "bias", "invert"):
            if col not in sql:
                err(f"init-скрипт не содержит колонку '{col}'")
    for m in fc.get("volumeMounts", []):
        if m["name"] not in vol_names:
            err(f"feature-db: volumeMount '{m['name']}' без volume")

# ------------------------------------------------- Secret: нужные приложению ключи
app_db_keys = {"DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"}
missing = app_db_keys - secret_keys
if secret and missing:
    err(f"в Secret inference-db нет ключей, которые читает сервис: {sorted(missing)}")

# ------------------------------------------------------------------ check.yaml
check_path = ROOT / "check.yaml"
if not check_path.is_file():
    err("нет check.yaml")
else:
    try:
        chk = yaml.safe_load(check_path.read_text())
    except yaml.YAMLError as e:
        err(f"check.yaml не парсится: {e}")
        chk = {}
    for key in ("transport", "port", "request"):
        if key not in chk:
            err(f"check.yaml: нет обязательного поля '{key}'")
    if chk.get("transport") not in ("http", "grpc"):
        err(f"check.yaml: transport='{chk.get('transport')}', ожидался http или grpc")
    req = chk.get("request")
    if req and not (ROOT / req).is_file():
        err(f"check.yaml: файла с примером запроса нет: {req}")
    if dep:
        cport = {p["name"]: p["containerPort"] for p in dep["spec"]["template"]["spec"]["containers"][0]["ports"]}
        expected = cport.get("http" if chk.get("transport") == "http" else "grpc")
        if chk.get("port") != expected:
            err(f"check.yaml: port={chk.get('port')}, а контейнер слушает {expected} для {chk.get('transport')}")
    # Схема check.yaml проверена на самой программе курса: в режиме -manifests она
    # разбирает файл строго и на любом неизвестном поле прерывает проверку, не
    # выставляя оценку. Допустимы ровно эти поля.
    allowed = {"transport", "port", "request", "db"}
    for key in sorted(set(chk) - allowed):
        err(f"check.yaml: поле '{key}' программа курса не понимает и прервёт проверку")
    db = chk.get("db") or {}
    if not isinstance(db, dict):
        err("check.yaml: db должен быть словарём")
    else:
        for key in sorted(set(db) - {"request"}):
            err(f"check.yaml: в db поле '{key}' недопустимо (разрешено только request)")
        dbreq = db.get("request")
        if dbreq and not (ROOT / dbreq).is_file():
            err(f"check.yaml: файла запроса с признаками нет: {dbreq}")
    if dep and tag == "latest":
        err("Deployment inference: тег latest недопустим")

# ---------------------------------------------- примеры inference-запросов
import json  # noqa: E402

for name, expect_params in (("examples/infer_request.json", False), ("examples/infer_request_features.json", True)):
    p = ROOT / name
    if not p.is_file():
        err(f"нет файла {name}")
        continue
    try:
        body = json.loads(p.read_text())
    except ValueError as e:
        err(f"{name}: не парсится: {e}")
        continue
    ins = body.get("inputs") or []
    if len(ins) != 1:
        err(f"{name}: ожидался ровно 1 входной тензор")
        continue
    t = ins[0]
    if t.get("name") != "input":
        err(f"{name}: имя тензора '{t.get('name')}', ожидалось 'input'")
    if t.get("shape") != [1, 1, 28, 28]:
        err(f"{name}: shape={t.get('shape')}, ожидалось [1, 1, 28, 28]")
    if t.get("datatype") != "FP32":
        err(f"{name}: datatype={t.get('datatype')}, ожидалось FP32")
    data = t.get("data") or []
    if len(data) != 784:
        err(f"{name}: {len(data)} значений, ожидалось 784")
    elif not all(isinstance(v, (int, float)) and 0.0 <= v <= 1.0 for v in data):
        err(f"{name}: есть значения вне диапазона [0, 1]")
    if expect_params and not (body.get("parameters") or {}).get("client_id"):
        err(f"{name}: нет parameters.client_id для проверки признаков")

# -------------------------------------------------------------------- вывод
print()
for w in warns:
    print(f"  ПРЕДУПРЕЖДЕНИЕ: {w}")
if errors:
    print(f"\nОШИБОК: {len(errors)}")
    for e in errors:
        print(f"  ОШИБКА: {e}")
    sys.exit(1)
print(f"Всё сошлось: {len(docs)} ресурсов, ошибок нет"
      + (f", предупреждений {len(warns)}" if warns else ""))
