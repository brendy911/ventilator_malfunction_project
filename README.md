[![GitHub](https://img.shields.io/badge/GitHub-repository-181717?logo=github)](https://github.com/brendy911/ventilator_malfunction_project)

# 🫁 Ventilator Hidden Malfunction & Patient–Ventilator Deterioration Detection

ML-система для раннего выявления скрытых неисправностей аппарата ИВЛ и критического рассогласования «пациент–аппарат» по данным **RAMIC-I**.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-green)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-blue)
![Kafka](https://img.shields.io/badge/Kafka-4.3-black)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![Tests](https://img.shields.io/badge/tests-19%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-88%25-brightgreen)

---

## 📌 Постановка задачи

| Параметр | Значение |
| :--- | :--- |
| **Задача** | Бинарная классификация риска скрытой неисправности / асинхронии |
| **Целевая переменная** | `target_future_6w_ai10` (появление `AI ≥ 10%` в следующие 6 окон / 1 час) |
| **Бизнес-ограничения** | Recall ≥ 0.85, FPR < 0.15, latency < 50 мс |
| **Основной датасет** | RAMIC-I: 155 пациентов, 100 459 10-минутных окон, 5 таблиц |
| **Вспомогательный** | Clarus v0.4 (концептуальная валидация «границы ухудшения») |

---

## 📊 Результаты финальной модели

Финальная модель — **`HistGradientBoostingClassifier`**:

| Метрика | Значение |
| :--- | :---: |
| ROC-AUC | **0.913** |
| PR-AUC | **0.838** |
| Brier Score | **0.077** |
| Recall (threshold 0.21, FPR < 0.15) | **0.810** |
| FPR (threshold 0.21) | **0.134** |
| Recall (threshold 0.16, Recall ≥ 0.85) | **0.851** |
| Latency p95 | **33.1 мс** (< 50 мс ✅) |
| Ablation без аппаратных признаков | PR-AUC ↓ с 0.838 до 0.310 (Δ = 0.528) |

> **Ключевой вывод:** аппаратные признаки и асинхрония (`AI`, `AI_roll1h_mean`, `peak_press`, `compliance`) критичны — их удаление обрушивает качество модели, что подтверждает гипотезу H3.

---

## 🏗 Архитектура

```text
RAMIC-I (.tab) ──► ETL (load_to_postgres.py)
                        │
                        ▼
          PostgreSQL: raw → cleaned → features → enriched
                        │
        ┌───────────────┼────────────────┐
        ▼               ▼                ▼
  Offline Feature   Online Feature   Kafka Stream
  (PostgreSQL)      (Redis)          Producer/Consumer
        │               │                │
        └───────────────┼────────────────┘
                        ▼
              FastAPI + SHAP
          (/predict, /explain, /health)
                        │
                        ▼
           Docker Compose (весь стек)

Схема: docs/architecture.png

Описание: docs/architecture.md

---

## 📁 Структура проекта
ventilator_malfunction_project/
├── api/                     # FastAPI: schemas, model_service, main
├── src/
│   ├── data/                # load_data, EDA, build_layers, feature_store, checks
│   └── models/              # baseline, experiments, final_model, load_and_predict
├── streaming/               # Kafka producer / consumer
├── sql/                     # schema.sql, feature_store.sql
├── deployment/              # docker-compose.kafka.yml, docker-compose.yml
├── tests/                   # unit + интеграционные тесты
├── docs/                    # architecture, eda, ml-метрики, отчёт, презентация
├── models/                  # final_histgradientboosting.joblib + metadata
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── requirements.txt
└── README.md

---

## 🚀 Быстрый старт

bash
# 1. Окружение
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt

# 2. Загрузка сырых данных в PostgreSQL (Raw Layer)
python src/data/load_to_postgres.py

# 3. EDA
python src/data/eda.py

# 4. Слои Cleaned / Features / Enriched
python src/data/build_layers.py

# 5. Feature Store (PostgreSQL + Redis)
python src/data/feature_store.py

# 6. Обучение
python src/models/baseline.py
python src/models/experiments.py
python src/models/final_model.py

# 7. API
uvicorn api.main:app --host 127.0.0.1 --port 8000
Swagger UI: http://localhost:8000/docs

---

## 🐳 Docker Compose (весь стек)
bash
docker compose -f deployment/docker-compose.yml up -d --build
Поднимает: PostgreSQL, Redis, Kafka, FastAPI.

---

## Проверка:

bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info
Остановка:

bash
docker compose -f deployment/docker-compose.yml down
🧪 Тесты
bash
python -m pytest -v
Покрытие > 60% (фактически ~88%).

---

## ⚠️ Ограничения
Система — исследовательский прототип CDSS, не заменяет клиническое решение врача.

Clarus v0.4 — синтетический датасет, используется только для концептуальной валидации.

Демографические категориальные признаки в RAMIC-I анонимизированы (NaN), в модели используются только числовые.

---

## 💙 Поддержать проект

Проект создан на основе многолетнего практического опыта в области медицинского оборудования и решает реальную задачу отделений реанимации: предупредить о скрытой неисправности аппарата ИВЛ и рассогласовании «пациент–аппарат» до того, как это навредит пациенту.

Поддержка идёт на внешнюю валидацию модели, публикацию датасета/признаков, развитие API и проспективные исследования:

👉 **[Поддержать на Boosty](https://boosty.to/korleon)**

---

## 👤 Автор
курс «Инженер-архитектор в сфере искусственного интеллекта»
КОРНИЛОВ ЛЕОНИД АНАТОЛЬЕВИЧ, инженер отдела разработки 

https://github.com/brendy911/ventilator_malfunction_project.git