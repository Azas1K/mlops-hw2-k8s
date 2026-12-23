# MLOps ДЗ2 — сервис инференса MNIST в Kubernetes

Кругликов Глеб Александрович, GitHub [Azas1K](https://github.com/Azas1K). Дедлайн 19.12.2026.

Сервис из ДЗ1 (модель **[onnxmodelzoo/mnist-12](https://huggingface.co/onnxmodelzoo/mnist-12)**
по контракту **[KServe Open Inference Protocol v2](https://github.com/kserve/open-inference-protocol)**,
REST на `:8080`, gRPC на `:8081`) развёрнут в Kubernetes: две реплики, ConfigMap,
PVC с моделью, Job-загрузчик, пробы, ClusterIP Service, HPA и база признаков.

> Работа прогнана на живом кластере kind 10.12.2026. Итог `./scripts/verify.sh`:
> **29 проверок пройдено, 0 провалов** — все восемь пунктов критериев, включая три
> дополнительных задания. Места с фактическим выводом прогона помечены строкой
> `> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]**`.

---

## Содержание

1. [Что лежит в папке](#что-лежит-в-папке)
2. [Быстрый старт](#быстрый-старт)
3. [Архитектура развёртывания](#архитектура-развёртывания)
4. [Что изменилось в коде по сравнению с ДЗ1](#что-изменилось-в-коде-по-сравнению-с-дз1)
5. [Конфигурация сервиса](#конфигурация-сервиса)
6. [PVC и режим доступа](#pvc-и-режим-доступа)
7. [База признаков](#база-признаков)
8. [Примеры запросов и ответов](#примеры-запросов-и-ответов)
9. [Критерии оценки: как выполняется и как проверить](#критерии-оценки-как-выполняется-и-как-проверить)
10. [Статическая проверка без кластера](#статическая-проверка-без-кластера)

---

## Что лежит в папке

```
mlops-hw2/
├── app/                     сервис (доработанный код ДЗ1)
│   ├── model.py             MODEL_NAME / MODEL_PATH / BUILD_VERSION, загрузка с тома
│   ├── features.py          НОВОЕ: признаки клиента из PostgreSQL
│   ├── fetch_model.py       НОВОЕ: загрузчик модели, его запускает Job model-download
│   ├── core.py              метаданные (properties), инференс с признаками
│   ├── http_server.py       REST OIP + GET /v2/info
│   ├── grpc_server.py       gRPC OIP (properties и parameters в ответах)
│   ├── schemas.py, main.py
├── k8s/                     манифесты (применяются в любой namespace)
│   ├── 00-configmap.yaml            ConfigMap inference-config
│   ├── 01-secret-inference-db.yaml  Secret inference-db
│   ├── 02-pvc.yaml                  PVC inference-data
│   ├── 03-feature-db.yaml           тестовый PostgreSQL + схема признаков
│   ├── 04-job-model-download.yaml   Job model-download
│   ├── 05-deployment.yaml           Deployment inference (2 реплики)
│   ├── 06-service.yaml              Service inference (ClusterIP)
│   └── 07-hpa.yaml                  HPA inference (2..3 по CPU)
├── examples/
│   ├── infer_request.json           настоящая цифра 7, 784 значения
│   └── infer_request_features.json  тот же запрос + parameters.client_id
├── scripts/
│   ├── build_images.sh              сборка тегов v1 и v2
│   ├── bootstrap_cluster.sh         kind + metrics-server + kind load
│   ├── deploy.sh                    применение манифестов в нужном порядке
│   ├── verify.sh                    проверка всех восьми пунктов критериев
│   ├── validate_manifests.py        статическая проверка манифестов
│   ├── kind-cluster.yaml            конфиг кластера kind
│   ├── fetch_model.py, smoke.py, gen_proto.sh, fuzz_grpc.py   (из ДЗ1)
├── tests/                   68 тестов: 56 из ДЗ1 + 12 на доработки ДЗ2
├── check.yaml               что проверять скрипту курса
├── Dockerfile               + ARG BUILD_VERSION
└── requirements.txt         + psycopg (единственная новая зависимость)
```

## Быстрый старт

```bash
# 0. Docker Desktop запущен, установлены kubectl и kind
brew install kubectl kind

# 1. кластер kind + metrics-server + образы mnist-oip:v1 и mnist-oip:v2 внутри кластера
./scripts/bootstrap_cluster.sh

# 2. применить манифесты и дождаться готовности
./scripts/deploy.sh

# 3. прогнать все проверки критериев
./scripts/verify.sh

# доступ руками
kubectl -n mlops-hw2 port-forward svc/inference 8080:8080
curl -s localhost:8080/v2/models/mnist | python3 -m json.tool
curl -s -H 'content-type: application/json' \
  --data-binary @examples/infer_request.json \
  localhost:8080/v2/models/mnist/infer | python3 -m json.tool
```

Namespace задаётся переменной: `NS=hw2-check ./scripts/deploy.sh`. В манифестах namespace
не зашит, поэтому проверяющий скрипт курса может применить их во временный namespace.

## Архитектура развёртывания

```
                 ConfigMap inference-config          Secret inference-db
                 MODEL_NAME, MODEL_PATH, ...         DB_HOST/PORT/NAME/USER/PASSWORD
                        │                                    │
                        │ envFrom                            │ envFrom (optional)
                        ▼                                    ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │ Deployment inference (replicas: 2, image mnist-oip:v1)            │
   │                                                                   │
   │  initContainer wait-for-model  ── ждёт файл $MODEL_PATH на томе   │
   │  container server              ── REST :8080, gRPC :8081          │
   │     readinessProbe  GET /v2/health/ready   (200 только после      │
   │                                             загрузки и прогрева)  │
   │     livenessProbe   GET /v2/health/live                           │
   │     volumeMount /models  readOnly: true                           │
   └───────────────────────────────────────────────────────────────────┘
          ▲                      │                         │
          │ scale 2..3           │ PVC inference-data       │ SQL
   HPA inference (CPU 60%)       │ (ReadWriteOnce)          ▼
                                 │                  Service feature-db
                        Job model-download           Deployment feature-db
                        качает модель с HF            (postgres:16.6-alpine,
                        и сверяет sha256              схема из ConfigMap
                        → /models/mnist/              feature-db-init)
                                 ▲
                                 │
   Service inference (ClusterIP, http 8080 / grpc 8081)
   DNS: inference.<namespace>.svc.cluster.local
```

Порядок, в котором всё поднимается, не зависит от порядка применения манифестов:
Job пишет модель на том, а реплики не стартуют, пока `initContainer wait-for-model`
не увидит файл по `MODEL_PATH` (ждёт до 300 с). Поэтому `kubectl apply -f k8s/`
одной командой тоже работает.

## Что изменилось в коде по сравнению с ДЗ1

| Файл | Изменение | Зачем |
|---|---|---|
| `app/model.py` | `MODEL_NAME`, `MODEL_PATH`, `MODEL_VERSION`, `BUILD_VERSION` читаются из окружения; `resolve_model_file()` поддерживает модель в образе и на томе; `sha256` проверяется всегда | пункты 3, 4 условия |
| `app/features.py` | новый модуль: признаки клиента из PostgreSQL, деградация без базы | доп. задание 8 |
| `app/fetch_model.py` | новый модуль: идемпотентная загрузка модели с Hugging Face по фиксированной ревизии; лежит внутри пакета, поэтому доступен в рантайм-образе | Job `model-download` |
| `app/core.py` | `properties` в метаданных модели (версия сборки, путь, sha256, источник); `infer_with_features()`; `service_info()` | доп. задания 6, 8 |
| `app/http_server.py` | путь `/v2/models/<MODEL_NAME>` строится из окружения; новый `GET /v2/info`; `parameters` в ответе инференса; версия сборки в `GET /v2` | пункты 3, доп. 6, 8 |
| `app/grpc_server.py` | `properties` в `ModelMetadata`, `parameters` в `ModelInfer`, `client_id` из параметров запроса | то же по gRPC |
| `Dockerfile` | `ARG BUILD_VERSION` → `ENV BUILD_VERSION` и OCI-метка версии | два тега для обновления и откага |
| `requirements.txt` | **добавлена ровно одна прямая зависимость**: `psycopg==3.3.10` (+ колесо `psycopg-binary`) | база признаков |

Обратная совместимость сохранена: все 56 тестов ДЗ1 проходят без изменений.

* Старое имя `mnist` остаётся **рабочим алиасом** в путях OIP даже после смены
  `MODEL_NAME` (`MODEL_NAME_COMPAT=1`). То есть `/v2/models/mnist/infer` работает
  всегда, а в ответе и метаданных возвращается настоящее имя из ConfigMap.
  Отключается `MODEL_NAME_COMPAT=0`.
* Без `MODEL_PATH` сервис ведёт себя как в ДЗ1: берёт модель из образа
  (`/srv/model/mnist-12.onnx`), источник в метаданных — `image`.
* Без `client_id` в запросе ответ побайтово такой же, как в ДЗ1: поля `parameters`
  в ответе нет.

> Решение про алиас `mnist`. Плюс: смена `MODEL_NAME` в ConfigMap
> не ломает ни пример запроса в `check.yaml`, ни пробы, ни `scripts/smoke.py` из ДЗ1.
> Минус: формально сервис отвечает по двум именам. Если курс требует строго одно имя —
> поставь `MODEL_NAME_COMPAT: "0"` в `k8s/00-configmap.yaml`.

## Конфигурация сервиса

Всё — через переменные окружения; в кластере приходят из ConfigMap `inference-config`
и Secret `inference-db`.

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `MODEL_NAME` | `mnist` | имя модели в метаданных и в путях `/v2/models/<name>` |
| `MODEL_PATH` | — | путь к `.onnx` или к каталогу с ним на томе; если пусто — модель из образа |
| `MODEL_VOLUME_DIR` | `/models/mnist` | каталог на томе; его используют Job и `initContainer` |
| `MODEL_VERSION` | `1` | версия модели в метаданных OIP |
| `MODEL_NAME_COMPAT` | `1` | оставить `mnist` рабочим алиасом |
| `MODEL_WAIT_TIMEOUT_S` | `0` (в кластере `60`) | сколько ждать появления файла модели |
| `BUILD_VERSION` | `__version__` | версия сборки: видна в `GET /v2` и в `properties` |
| `WORKERS` | `4` (в кластере `1`) | процессов uvicorn на Pod |
| `DB_HOST`/`DB_PORT`/`DB_NAME`/`DB_USER`/`DB_PASSWORD` | — | база признаков; пустой `DB_HOST` = признаки выключены |
| `DB_TABLE` | `client_features` | таблица признаков |
| `FEATURE_CACHE_TTL_S` | `0` | `0` = без кеша, правка в базе видна сразу |

`MODEL_PATH` задан, но файла нет → загрузка модели падает, Pod не становится Ready.
Это сознательно: тихий откат на модель из образа сделал бы пункт «обе реплики читают
модель с тома» непроверяемым.

## PVC и режим доступа

PVC `inference-data` — `ReadWriteOnce`, 1 Gi, StorageClass по умолчанию
(в kind это `standard`, провизионер `local-path`, режим `WaitForFirstConsumer`).

* В kind одна нода, обе реплики и Job живут на ней же, поэтому RWO хватает:
  ограничение RWO — «один **узел**», а не «один Pod».
* `kind-cluster.yaml` сознательно описывает кластер **из одной ноды**.
  На многонодовом кластере два варианта: том `ReadWriteMany` (NFS/подходящий CSI)
  либо `initContainer`, копирующий модель с общего источника в `emptyDir` каждой реплики.
* Том смонтирован в реплики с `readOnly: true`, писать на него может только Job.
* Job работает с `fsGroup: 10001`: каталог тома создаётся root'ом, иначе процессу
  под UID 10001 некуда писать.

## База признаков

> Схему и смысл признаков придумал я — это самое «авторское»
> место в ДЗ. Если захочешь другую логику, менять надо в трёх местах:
> SQL в `k8s/03-feature-db.yaml`, формулу в `app/features.py` и ожидания в
> `check.yaml` и `scripts/verify.sh`.

**Идея.** Сервис один, а клиенты присылают картинки с разной калибровкой
(сканер, камера, фон). Параметры предобработки для каждого клиента лежат в базе,
а не в коде. Запрос приносит `parameters.client_id`, сервис достаёт строку и
применяет её к картинке **до** модели:

```
u  = 1 - x        если invert, иначе u = x
x' = clip(scale * u + bias, 0, 1)
```

**Схема** (создаётся init-скриптом из ConfigMap `feature-db-init`):

```sql
CREATE TABLE client_features (
    client_id  TEXT PRIMARY KEY,
    scale      DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    bias       DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    invert     BOOLEAN          NOT NULL DEFAULT FALSE,
    note       TEXT,
    updated_at TIMESTAMPTZ      NOT NULL DEFAULT now()
);
```

Значения ограничиваются в коде (`scale ∈ [0, 10]`, `bias ∈ [-1, 1]`), результат
клиппится в `[0, 1]` — то есть мусор в таблице не ломает контракт модели.

**Предзаполненные клиенты** и их проверенный эффект на `examples/infer_request.json`
(настоящая цифра 7):

| `client_id` | scale | bias | invert | label | p(label) | что демонстрирует |
|---|---|---|---|---|---|---|
| — (без `client_id`) | — | — | — | 7 | 1.0000 | поведение ДЗ1 |
| `demo-default` | 1.0 | 0.0 | false | 7 | 1.0000 | нейтральные признаки |
| `demo-inverted` | 1.0 | 0.0 | true | 7 | 0.9859 | инверсия; на цифре 7 метка выживает, на цифре 0 даёт 5 |
| `demo-blank` | 0.0 | 0.0 | false | **5** | 0.1147 | вход занулён → ответ модели на пустую картинку |
| `demo-faded` | 0.25 | 0.0 | false | 7 | 0.8046 | слабый контраст: метка та же, уверенность ниже |
| `demo-washed` | 1.0 | 0.9 | false | **6** | 0.2929 | засветка фона → метка меняется |

Числа посчитаны на той же модели и том же примере запроса (локальный прогон модели,
не кластер), поэтому в кластере должны совпасть до последнего знака.

**Доказательство зависимости от базы** (это и проверяет `verify.sh`, пункт 8):

```bash
NS=mlops-hw2
label() { curl -s -H 'content-type: application/json' --data-binary "@$1" \
  localhost:8080/v2/models/mnist/infer |
  python3 -c 'import json,sys;d=json.load(sys.stdin);print([o for o in d["outputs"] if o["name"]=="label"][0]["data"][0], d.get("parameters"))'; }

# 1. пока bias = 0.9 → label 6
label examples/infer_request_features.json

# 2. меняем одну строку в базе (psql внутри Pod'а, креды берутся из его окружения)
kubectl -n $NS exec deploy/feature-db -- sh -c \
  'PGPASSWORD="$POSTGRES_PASSWORD" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" \
   -c "UPDATE client_features SET bias=0.0 WHERE client_id='"'"'demo-washed'"'"'"'

# 3. тот же самый запрос → label 7
label examples/infer_request_features.json

# 4. вернуть как было
kubectl -n $NS exec deploy/feature-db -- sh -c \
  'PGPASSWORD="$POSTGRES_PASSWORD" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" \
   -c "UPDATE client_features SET bias=0.9 WHERE client_id='"'"'demo-washed'"'"'"'
```

**Деградация.** Нет `DB_HOST`, база недоступна, нет строки для `client_id`, нет
драйвера — запрос всё равно обслуживается без признаков, а в ответе видно почему:

```json
"parameters": {"client_id": "demo-washed", "features_applied": false,
               "features_status": "feature store unavailable: OperationalError: ..."}
```

Состояние подключения видно в `GET /v2/info` → `feature_store`
(`enabled`, `host`, `table`, `last_error`; пароль не отдаётся никогда).

> Пароль в `k8s/01-secret-inference-db.yaml` — временный
> (`hw2-temp-7Yk2qf`), годится только для локального kind. В Secret он лежит в
> `stringData` открытым текстом, потому что так читается ревьюером; для чего-то
> настоящего это надо заменить на внешний секрет-менеджер.

## Примеры запросов и ответов

### Метаданные модели

```bash
curl -s localhost:8080/v2/models/mnist | python3 -m json.tool
```

```json
{
  "name": "mnist",
  "versions": ["1"],
  "platform": "onnx_onnxv1",
  "inputs":  [{"name": "input", "datatype": "FP32", "shape": [1, 1, 28, 28]}],
  "outputs": [{"name": "logits", "datatype": "FP32", "shape": [1, 10]},
              {"name": "probabilities", "datatype": "FP32", "shape": [1, 10]},
              {"name": "label", "datatype": "INT64", "shape": [1]}],
  "properties": {
    "build_version": "v1",
    "app_version": "1.0.0",
    "model_name": "mnist",
    "served_names": "mnist",
    "feature_store": "enabled",
    "model_path": "/models/mnist/mnist-12.onnx",
    "model_source": "volume",
    "model_sha256": "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd",
    "hf_repo": "onnxmodelzoo/mnist-12",
    "hf_revision": "1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5"
  }
}
```

> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический ответ `GET /v2/info` с живого кластера:

```json
{
    "server": "mnist-oip-server",
    "build_version": "v1",
    "app_version": "1.0.0",
    "ready": true,
    "model": {
        "name": "mnist",
        "served_names": [
            "mnist"
        ],
        "version": "1",
        "path": "/models/mnist/mnist-12.onnx",
        "source": "volume",
        "sha256": "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd",
        "hf_repo": "onnxmodelzoo/mnist-12",
        "hf_revision": "1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5"
    },
    "feature_store": {
        "enabled": true,
        "driver": "psycopg",
        "host": "feature-db",
        "port": "5432",
        "database": "features",
        "user": "inference",
        "table": "client_features",
        "cache_ttl_s": 0.0,
        "ever_connected": true,
        "last_error": null,
        "request_parameter": "client_id"
    }
}
```


### Инференс

```bash
curl -s -H 'content-type: application/json' \
  --data-binary @examples/infer_request.json \
  localhost:8080/v2/models/mnist/infer | python3 -m json.tool
```

Ответ (сокращённо, проверено локально на этой же модели):

```json
{
  "model_name": "mnist",
  "model_version": "1",
  "id": "hw2-digit-7",
  "outputs": [
    {"name": "logits",        "datatype": "FP32",  "shape": [1, 10], "data": ["..."]},
    {"name": "probabilities", "datatype": "FP32",  "shape": [1, 10], "data": ["..."]},
    {"name": "label",         "datatype": "INT64", "shape": [1],     "data": [7]}
  ]
}
```

> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический ответ на `examples/infer_request.json` с живого кластера:

```json
{
    "model_name": "mnist",
    "model_version": "1",
    "outputs": [
        {
            "name": "logits",
            "datatype": "FP32",
            "shape": [
                1,
                10
            ],
            "data": [
                -1.2567133903503418,
                0.6275826096534729,
                8.64272403717041,
                9.42894458770752,
                -13.740070343017578,
                -6.045695781707764,
                -23.486740112304688,
                28.33995246887207,
                -6.791492462158203,
                3.94199275970459
            ]
        },
        {
            "name": "probabilities",
            "datatype": "FP32",
            "shape": [
                1,
                10
            ],
            "data": [
                1.400654901307155e-13,
                9.2187206219424e-13,
                2.7899909049722282e-09,
                6.12426598323168e-09,
                5.307346940480845e-19,
                1.1654759366866202e-15,
                3.1042323486389096e-23,
                1.0,
                5.528489814313436e-16,
                2.5357143468296428e-11
            ]
        },
        {
            "name": "label",
            "datatype": "INT64",
            "shape": [
                1
            ],
            "data": [
                7
            ]
        }
    ],
    "id": "hw2-digit-7"
}
```


### Инференс с признаками из базы

```bash
curl -s -H 'content-type: application/json' \
  --data-binary @examples/infer_request_features.json \
  localhost:8080/v2/models/mnist/infer | python3 -m json.tool
```

```json
{
  "model_name": "mnist", "model_version": "1", "id": "hw2-digit-7-features",
  "outputs": [{"name": "label", "datatype": "INT64", "shape": [1], "data": [6]}],
  "parameters": {
    "client_id": "demo-washed", "features_applied": true,
    "features_source": "postgres:client_features",
    "feature_scale": 1.0, "feature_bias": 0.9, "feature_invert": false
  }
}
```

> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактически с живого кластера. Запрос `examples/infer_request_features.json`
(`client_id=demo-washed`, в базе `bias=0.9`):

```json
{
  "parameters": {
    "client_id": "demo-washed",
    "features_applied": true,
    "features_source": "postgres:client_features",
    "feature_scale": 1.0,
    "feature_bias": 0.9,
    "feature_invert": false
  },
  "label": [
    6
  ]
}
```

После `UPDATE client_features SET bias=0.0 WHERE client_id='demo-washed'` тот же запрос
даёт `label=7` — строка из прогона `verify.sh`:

```text
без client_id: label=7 | с client_id=demo-washed: label=6 (features_applied=True)
меняю строку в базе: demo-washed bias 0.9 -> 0.0
тот же запрос после UPDATE: label=7
```


### gRPC

Тот же контракт на порту 8081, та же модель, те же `properties` (в `ModelMetadata`)
и `parameters` (в `ModelInfer`):

```bash
kubectl -n mlops-hw2 port-forward svc/inference 8081:8081
python scripts/smoke.py --http http://localhost:8080 --grpc localhost:8081
```

> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический вывод по кластеру (через `kubectl port-forward`):

```text
REST ok: 10/10 digits recognised
gRPC ok: 10/10 digits recognised
```


## Критерии оценки: как выполняется и как проверить

Всё это автоматически проходит `./scripts/verify.sh`; ниже — что именно он делает
и где смотреть результат руками. `NS` по умолчанию `mlops-hw2`.

### 1. Две реплики готовы, версия образа зафиксирована, ресурсы заданы — 2 балла

* `k8s/05-deployment.yaml`: `replicas: 2`, `image: mnist-oip:v1` (не `latest`),
  `requests {cpu 200m, memory 256Mi}`, `limits {cpu 1, memory 512Mi}`.
* Проверка: `kubectl -n mlops-hw2 get deploy inference` → `READY 2/2`;
  `kubectl -n mlops-hw2 get deploy inference -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}{.spec.template.spec.containers[0].resources}'`

> `requests.cpu=200m` выбран не только по потреблению, но и
> потому, что от него HPA считает порог (60% = 120m). Память 256Mi/512Mi — с запасом
> на `numpy` + `onnx.reference` при `WORKERS=1`.
>
> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический вывод:

```text
NAME                         READY   UP-TO-DATE   AVAILABLE   AGE   CONTAINERS   IMAGES                 SELECTOR
deployment.apps/feature-db   1/1     1            1           49m   postgres     postgres:16.6-alpine   app.kubernetes.io/name=feature-db
deployment.apps/inference    2/2     2            2           39m   server       mnist-oip:v1           app.kubernetes.io/name=inference

NAME                              READY   STATUS      RESTARTS   AGE     IP            NODE                      NOMINATED NODE   READINESS GATES
pod/feature-db-59fdc5596b-qnlb8   1/1     Running     0          49m     10.244.0.7    mlops-hw2-control-plane   <none>           <none>
pod/inference-dcf5d966b-fpfns     1/1     Running     0          4m34s   10.244.0.45   mlops-hw2-control-plane   <none>           <none>
pod/inference-dcf5d966b-fqztj     1/1     Running     0          4m38s   10.244.0.44   mlops-hw2-control-plane   <none>           <none>
pod/model-download-7zt8l          0/1     Completed   0          39m     10.244.0.11   mlops-hw2-control-plane   <none>           <none>
```


### 2. Сервис доступен по DNS из отдельного Pod; через port-forward работают метаданные и inference — 2 балла

* `k8s/06-service.yaml`: ClusterIP, порты `http 8080` и `grpc 8081`.
* DNS: `inference.<namespace>.svc.cluster.local`.
* `verify.sh` запускает отдельный Pod `dnscheck` (тот же образ, в нём есть python),
  дёргает из него `/v2/health/ready`, `/v2/models/mnist` и `/v2/models/mnist/infer`.
* Руками:
  ```bash
  kubectl -n mlops-hw2 run dnscheck --rm -it --image=mnist-oip:v1 --image-pull-policy=IfNotPresent \
    --restart=Never --command -- python -c \
    'import urllib.request;print(urllib.request.urlopen("http://inference:8080/v2/health/ready").read())'
  kubectl -n mlops-hw2 port-forward svc/inference 8080:8080
  ```

> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический вывод Pod'а `dnscheck` (обращение по DNS из отдельного Pod):

```text
ready: {"ready":true}
meta: {"name":"mnist","versions":["1"],"platform":"onnx_onnxv1","inputs":[{"name":"input","datatype":"FP32","shape":[1,1,28,28
infer: {"model_name":"mnist","model_version":"1","outputs":[{"name":"logits","datatype"
PASS  сервис доступен по DNS inference.mlops-hw2.svc.cluster.local из отдельного Pod
PASS  inference по DNS из отдельного Pod отработал
PASS  inference через port-forward: label=7
```


### 3. MODEL_NAME и MODEL_PATH из ConfigMap; после смены имени и перезапуска оно меняется в метаданных — 2 балла

* `k8s/00-configmap.yaml` → `envFrom.configMapRef` в Deployment.
* Код: `app/model.py` строит имя и путь из окружения, `http_server.py` строит из
  них путь эндпоинта.
* Проверка:
  ```bash
  kubectl -n mlops-hw2 patch cm inference-config --type merge -p '{"data":{"MODEL_NAME":"mnist-renamed"}}'
  kubectl -n mlops-hw2 rollout restart deploy/inference
  kubectl -n mlops-hw2 rollout status deploy/inference
  curl -s localhost:8080/v2/models/mnist-renamed | python3 -m json.tool   # name: mnist-renamed
  # вернуть обратно
  kubectl -n mlops-hw2 patch cm inference-config --type merge -p '{"data":{"MODEL_NAME":"mnist"}}'
  kubectl -n mlops-hw2 rollout restart deploy/inference
  ```
  `verify.sh` делает это и возвращает имя назад сам (в том числе если упадёт на полпути).

> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический прогон (вывод `verify.sh`, пункт 3):

```text
ConfigMap: MODEL_NAME=mnist MODEL_PATH=/models/mnist/mnist-12.onnx
в Pod: mnist|/models/mnist/mnist-12.onnx
PASS  обе переменные пришли в Pod из ConfigMap
PASS  в метаданных имя из ConfigMap: mnist
меняю MODEL_NAME на mnist-renamed и перезапускаю Deployment
PASS  после смены ConfigMap имя в метаданных стало mnist-renamed
PASS  inference по новому пути /v2/models/mnist-renamed/infer работает
возвращаю MODEL_NAME=mnist
```


### 4. Job кладёт модель на PVC; обе реплики читают её с тома; новая реплика не качает заново — 2 балла

* `k8s/04-job-model-download.yaml` → `python -m app.fetch_model --dest /models/mnist`:
  скачивает с Hugging Face по **той же зафиксированной ревизии**
  `1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5`, сверяет `sha256`, пишет атомарно
  (`.part` + `rename`), копирует рядом `metadata.json`.
* Идемпотентность: если файл на месте и хеш совпадает — скачивания нет.
* Реплики монтируют том `readOnly: true`; `initContainer wait-for-model` ждёт файл.
* Проверка:
  ```bash
  kubectl -n mlops-hw2 logs job/model-download
  kubectl -n mlops-hw2 get pvc inference-data
  # источник модели в каждой реплике
  for p in $(kubectl -n mlops-hw2 get pod -l app.kubernetes.io/name=inference -o name); do
    kubectl -n mlops-hw2 exec "$p" -c server -- python -c \
      'import json,urllib.request;d=json.load(urllib.request.urlopen("http://127.0.0.1:8080/v2/info"));print(d["model"]["source"],d["model"]["path"])'
  done
  # новая реплика: удалить Pod и сравнить mtime файла на томе
  ```

> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический прогон. Логи Job `model-download`:

```text
downloading https://huggingface.co/onnxmodelzoo/mnist-12/resolve/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5/mnist-12.onnx
saved /models/mnist/mnist-12.onnx (26143 bytes), sha256 ok
metadata copied to /models/mnist/metadata.json
```

Обе реплики читают модель с тома, файл не перекачивался (вывод `verify.sh`, пункт 4):

```text
inference-77f4547fbc-bdlf9 -> volume /models/mnist/mnist-12.onnx 5c688690f8ba
inference-77f4547fbc-z5c9c -> volume /models/mnist/mnist-12.onnx 5c688690f8ba
PASS  обе реплики (2 из 2) читают модель с тома (source=volume)
удаляю Pod inference-77f4547fbc-bdlf9 и ждём новую реплику
файл модели до/после: 1796860296 26143 / 1796860296 26143
PASS  новая реплика использует те же файлы (mtime и размер не изменились)
PASS  Job повторно не запускался (succeeded=1)
```


### 5. Обе пробы настроены; после удаления Pod Deployment восстанавливает две готовые реплики — 2 балла

* `readinessProbe GET /v2/health/ready` — 200 только когда `lifespan` собрал
  `InferenceEngine`, то есть **после** загрузки артефакта, проверки `sha256` и прогрева.
* `livenessProbe GET /v2/health/live`, плюс `startupProbe` на тот же `ready`
  (до 2 минут на старт, чтобы liveness не убивал Pod во время загрузки).
* Пути проб намеренно **не зависят** от `MODEL_NAME`: смена имени в ConfigMap не ломает пробы.
* Проверка:
  ```bash
  kubectl -n mlops-hw2 delete pod -l app.kubernetes.io/name=inference --wait=false
  kubectl -n mlops-hw2 get pods -w      # снова 2/2 Running Ready
  ```

> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический прогон (вывод `verify.sh`, пункт 5):

```text
PASS  readinessProbe: GET /v2/health/ready
PASS  livenessProbe: GET /v2/health/live
плюс startupProbe: GET /v2/health/ready
удаляю Pod inference-dcf5d966b-vc27k
PASS  после удаления Pod снова 2 готовых реплик
```


### 6. Обновление и откат подтверждаются по метаданным — +1 балл

* `Dockerfile`: `ARG BUILD_VERSION` → `ENV BUILD_VERSION`; два образа
  `mnist-oip:v1` и `mnist-oip:v2` собираются из одного и того же кода
  (`scripts/build_images.sh`), различаются только версией сборки.
* Версия видна в `GET /v2` → `version` и в `GET /v2/models/mnist` →
  `properties.build_version`.
* Проверка:
  ```bash
  curl -s localhost:8080/v2                      # version: v1

  # один patch на образ сервиса, образ initContainer и BUILD_VERSION:
  # важно сделать это ОДНИМ rollout'ом, иначе rollout undo откатит
  # только последнее из нескольких изменений
  kubectl -n mlops-hw2 patch deploy inference --type strategic -p '{"spec":{"template":{"spec":{
    "initContainers":[{"name":"wait-for-model","image":"mnist-oip:v2"}],
    "containers":[{"name":"server","image":"mnist-oip:v2",
      "env":[{"name":"BUILD_VERSION","value":"v2"}]}]}}}}'
  kubectl -n mlops-hw2 rollout status deploy/inference
  curl -s localhost:8080/v2                      # version: v2
  kubectl -n mlops-hw2 rollout undo deploy/inference
  curl -s localhost:8080/v2                      # version: v1
  ```

> Версия приходит из `env BUILD_VERSION` в Deployment, а не
> только из образа: так `kubectl set image` + `set env` дают один rollout, а
> `rollout undo` возвращает и образ, и переменную. Если хочешь, чтобы версия шла
> исключительно из образа, убери `env BUILD_VERSION` из `k8s/05-deployment.yaml` —
> тогда `Dockerfile` останется единственным источником (и `verify.sh` надо упростить).
>
> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический прогон (вывод `verify.sh`, пункт 6):

```text
версия до обновления: v1
версия после обновления: v2 (properties.build_version=v2)
PASS  обновление видно в метаданных: v1 -> v2
откат: kubectl rollout undo
версия после отката: v1
PASS  откат видно в метаданных: v2 -> v1
```


### 7. Под нагрузкой HPA увеличивает число реплик до трёх, после снятия — возвращает к двум — +1 балл

* `k8s/07-hpa.yaml`: `autoscaling/v2`, `minReplicas 2`, `maxReplicas 3`,
  CPU `averageUtilization 60`, `scaleDown.stabilizationWindowSeconds: 60`
  (по умолчанию было бы 300 с — слишком долго для демонстрации).
* Нужен metrics-server: ставится `bootstrap_cluster.sh` с `--kubelet-insecure-tls`.
* Проверка: `verify.sh` поднимает Pod `loadgen` (12 потоков инференса через Service),
  ждёт роста, удаляет Pod, ждёт возврата. Руками:
  ```bash
  kubectl -n mlops-hw2 get hpa inference -w
  kubectl -n mlops-hw2 top pods
  ```

> Порог 60% от `requests.cpu` = 120m на Pod. Ниже — реплики
> могут «дышать» от фоновых проб, выше — под нагрузкой можно не добраться до третьей.
>
> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический прогон (вывод `verify.sh`, пункт 7):

```text
PASS  HPA inference настроен на диапазон 2..3
apiVersion HPA: autoscaling/v2
нагрузка пошла, ждём рост реплик (до 5 минут)
  t=10s replicas=2 cpu=2%
  t=20s replicas=2 cpu=2%
  t=30s replicas=2 cpu=25%
  t=40s replicas=2 cpu=25%
  t=50s replicas=3 cpu=418%
PASS  под нагрузкой HPA увеличил число реплик до 3
нагрузка снята, ждём возврат к двум репликам (до 6 минут)
  t=30s replicas=3
  t=60s replicas=3
  t=90s replicas=3
PASS  после снятия нагрузки HPA вернул 2 реплики
```

Состояние HPA в покое:

```text
NAME        REFERENCE              TARGETS       MINPODS   MAXPODS   REPLICAS   AGE
inference   Deployment/inference   cpu: 2%/60%   2         3         2          39m
```


### 8. Сервис подключается к базе с временными учётными данными из Secret; изменение признаков меняет ответ — +1 балл

* Secret `inference-db` → `envFrom.secretRef` (с `optional: true`, чтобы без Secret
  сервис просто работал без признаков). Тот же Secret инициализирует PostgreSQL.
* Схема, таблица ожидаемых ответов и команда проверки — в разделе
  [База признаков](#база-признаков).
* Проверка: `curl .../v2/info` → `feature_store.enabled: true`; запрос
  `examples/infer_request_features.json` → `label 6`, `features_applied: true`;
  `UPDATE client_features SET bias=0.0 WHERE client_id='demo-washed'` → тот же
  запрос даёт `label 7`.

> **[ПРОГОН 10.12.2026, kind, PASS=29 FAIL=0]** Фактический `feature_store` из `GET /v2/info` живого кластера:

```json
{
  "enabled": true,
  "driver": "psycopg",
  "host": "feature-db",
  "port": "5432",
  "database": "features",
  "user": "inference",
  "table": "client_features",
  "cache_ttl_s": 0.0,
  "ever_connected": true,
  "last_error": null,
  "request_parameter": "client_id"
}
```

Ответ с признаками до и после `UPDATE` (вывод `verify.sh`, пункт 8):

```text
PASS  Secret inference-db содержит учётные данные базы
feature_store: True feature-db client_features None
PASS  сервис видит базу признаков (креды пришли из Secret)
без client_id: label=7 | с client_id=demo-washed: label=6 (features_applied=True)
PASS  признаки применились и изменили ответ: 7 -> 6
меняю строку в базе: demo-washed bias 0.9 -> 0.0
тот же запрос после UPDATE: label=7
PASS  изменение признаков в базе ожидаемо изменило ответ: 6 -> 7
возвращаю bias=0.9
```


### Админские права в кластере

Проверяющий скрипт смотрит, что студент — админ кластера.

```bash
kubectl auth can-i '*' '*' --all-namespaces      # yes
kubectl config current-context                   # kind-mlops-hw2
```

Локальный kind это даёт: контекст `kind-mlops-hw2` работает от
`kubernetes-admin` в группе `system:masters`.

> Права администратора нужны самой проверяющей программе: она создаёт и удаляет
> временные ресурсы (под с Redis, служебные поды, временную копию Deployment).
> Локальный kind их даёт. Отдельного поля в `check.yaml` для этого нет — ранняя
> версия файла содержала выдуманное `cluster_admin: true`, см. раздел
> [Проверяющая программа курса](#проверяющая-программа-курса).

## Статическая проверка без кластера

Кластера при подготовке ДЗ не было, поэтому всё, что ловится чтением, проверено скриптом:

```bash
python3 scripts/validate_manifests.py     # нужен pyyaml
python3 -m pytest tests/ -q               # 68 тестов
```

`validate_manifests.py` проверяет: парсинг YAML, обязательные имена ресурсов,
`apiVersion` (в т.ч. `autoscaling/v2` у HPA), отсутствие зашитого namespace,
совпадение `selector` с метками Pod у обоих Service, наличие `requests`/`limits`
по CPU и памяти, наличие и корректность портов у проб, независимость пути
readiness от `MODEL_NAME`, существование ключей `ConfigMap`/`Secret`, на которые
ссылаются `envFrom`/`configMapKeyRef`/`secretKeyRef`, совпадение `claimName` с PVC,
`readOnly` тома в репликах и его отсутствие в Job, вложенность `MODEL_PATH` в
`MODEL_VOLUME_DIR` и в точку монтирования, совпадение тега образа в Deployment,
initContainer, **отсутствие** `BUILD_VERSION` в env Deployment (версия должна
приходить из образа), допустимость полей `check.yaml` по реальной схеме, диапазон HPA,
наличие колонок в init-скрипте базы и валидность обоих примеров запроса
(784 значения в `[0, 1]`, shape, datatype).

На живом кластере остаётся проверить то, что статикой не проверяется: фактический
`kind load` образа, работу metrics-server и реальный рост реплик, права на запись
на том под `fsGroup`, и сетевой доступ Job к huggingface.co из кластера.


## Проверяющая программа курса

23.12.2026 курс прислал бинарник автопроверки (Go, macOS ARM64). Он запускается
из каталога работы, сам создаёт в кластере временные ресурсы, считает баллы и
отправляет отчёт в хранилище курса. Засчитывается последняя попытка.

```
без флагов     полная проверка с отправкой и номером попытки
-no-upload     локальный прогон, попытку не тратит
-manifests     проверка манифестов во временном namespace
-retry <файл>  дослать сохранённый отчёт
```

**Результат: 12 из 13 баллов.**

| Проверка | Балл |
|---|---|
| Deployment, реплики и ресурсы | 2/2 |
| Service, DNS и inference | 2/2 |
| Пробы и восстановление реплик | 2/2 |
| Загрузка и сохранность модели на PVC | 2/2 |
| ConfigMap и смена имени модели | 2/2 |
| Обновление и откат | 1/1 |
| Масштабирование HPA | 1/1 |
| База признаков и Secret | пропущено |

### Что это изменило в решении

**1. `BUILD_VERSION` больше не задаётся в манифесте.** Раньше Deployment
выставлял `BUILD_VERSION: "v1"` явным env, и это значение перекрывало версию,
зашитую в образ. Сервис сообщал `v1` на любом теге, поэтому обновление и откат
были неразличимы по метаданным и проверка их не засчитывала. Теперь версия
приходит только из образа (`ARG`/`ENV BUILD_VERSION` в Dockerfile), а
`validate_manifests.py` следит, чтобы её не вернули в манифест.

**2. `check.yaml` приведён к реальной схеме.** Программа в режиме `-manifests`
разбирает файл строго и на любом неизвестном поле прерывает проверку, не
выставляя оценку вообще. Допустимы ровно четыре поля:

```yaml
transport: http
port: 8080
request: examples/infer_request.json
db:
  request: examples/infer_request_features.json
```

Прежняя версия файла содержала выдуманные разделы (`resources`, `endpoints`,
`extra`, `image`, `cluster`, `cluster_admin`, `manifests`,
`namespace_independent`, `resources_requests_limits`) — на ней проверка
обрывалась с ошибкой `unknown field "cluster"`.

### Непройденный пункт

«База признаков и Secret» пропускается, а не проваливается. Программа понимает
под базой признаков **Redis**: поднимает под `hw2-check-redis` на образе
`redis:7.4.2-alpine` с `--requirepass` и работает через `redis-cli`; слов
`postgres` и порта `5432` в ней нет вовсе. Доп. задание 8 здесь сделано на
PostgreSQL, поэтому пункт не засчитывается.

Чем именно он включается, установить не удалось: объявление `db.request`,
добавление ключа `password` в Secret `inference-db` и явные `secretKeyRef`
вместо общего `envFrom` поведение не изменили. К бинарнику не приложили
описания задания, а формат ключа в Redis и способ передачи адреса сервису из
него не выводятся.
