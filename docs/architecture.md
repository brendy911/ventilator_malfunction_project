flowchart TB
    subgraph SRC["1. Источники данных"]
        RAMIC["RAMIC-I (.tab)<br/>respiratory, asynchrony,<br/>daily, demographic, analytical"]
        CLARUS["Clarus v0.4 (csv)<br/>концептуальная валидация"]
        SENSORS["Поток датчиков ИВЛ / пациента<br/>(эмуляция real-time)"]
    end

    subgraph ING["2. Загрузка и сырой слой"]
        LOADER["Python ETL<br/>src/data/load_data.py"]
        RAWFS["data/raw/<br/>исходные файлы"]
    end

    subgraph PG["3. PostgreSQL — слои данных"]
        RAW["Raw Layer<br/>сырые таблицы"]
        CLEAN["Cleaned Layer<br/>очистка, типы, фильтры"]
        FEAT["Features Layer<br/>10-мин агрегаты + rolling windows"]
        ENRICH["Enriched Layer<br/>индексы диссонанса, тренды"]
    end

    subgraph STREAM["4. Потоковая обработка"]
        PROD["Kafka Producer<br/>маршрутизация, retry"]
        TOPIC["Kafka Topic<br/>ventilator-events"]
        CONS["Kafka Consumer Group<br/>at-least-once, commit после записи"]
    end

    subgraph FS["5. Feature Store"]
        OFFLINE["Offline Store<br/>PostgreSQL Features"]
        ONLINE["Online Store<br/>Redis (materialized)"]
    end

    subgraph ML["6. ML Pipeline"]
        SPLIT["Train/Test Split<br/>по patient_id (без утечки)"]
        BASE["Baseline<br/>Logistic Regression"]
        EXP["Эксперименты<br/>RF / CatBoost / GBDT / MLP"]
        TUNE["Hyperparameter Tuning<br/>CV"]
        FINAL["Финальная модель<br/>+ калибровка"]
        ART["Артефакты модели<br/>.pkl / .joblib + версии"]
    end

    subgraph SERVE["7. Сервинг"]
        API["FastAPI<br/>/predict, /explain, /health<br/>latency < 50 ms"]
        SHAP["SHAP Explainer<br/>top-k факторов"]
    end

    subgraph MON["8. Мониторинг и оценка"]
        EVAL["Оценка качества<br/>Recall ≥ 0.85, FPR < 0.15,<br/>PR-AUC, Brier"]
        DRIFT["Data/Concept Drift<br/>Evidently"]
        PROM["Prometheus + Grafana<br/>latency, alerts, drift"]
    end

    RAMIC --> RAWFS
    CLARUS --> RAWFS
    RAWFS --> LOADER
    LOADER --> RAW
    RAW --> CLEAN --> FEAT --> ENRICH

    SENSORS --> PROD --> TOPIC --> CONS
    CONS --> ONLINE
    CONS --> RAW

    FEAT --> OFFLINE
    OFFLINE --> ONLINE
    ONLINE --> API

    FEAT --> SPLIT
    SPLIT --> BASE --> EXP --> TUNE --> FINAL
    FINAL --> ART
    ART --> API

    API --> SHAP
    API --> PROM
    EVAL --> MON
    FINAL --> EVAL
    API --> DRIFT --> PROM


Слой / Компонент	Технология	Назначение
Источники данных	RAMIC-I (.tab), Clarus v0.4 (.csv), эмулятор потока	Основные реальные клинические данные + концептуальный датасет ухудшения + поток для демонстрации real-time
Загрузка / ETL	Python (pandas, src/data/load_data.py)	Автоопределение разделителя (; / \t), очистка типов, парсинг UTC, физиологический фильтр (ADMISSIBLE_RANGES), join по (patient_id, time)
PostgreSQL: Raw Layer	PostgreSQL 15	Исходные таблицы RAMIC/Clarus без изменений (аудит, воспроизводимость)
PostgreSQL: Cleaned Layer	PostgreSQL	Очищенные данные: исправленные типы, NaN23, rass_16h > 4, delirium → 0/1, cum_fluid_balance
PostgreSQL: Features Layer	PostgreSQL / SQL	10-минутные агрегаты (mean/std/min/max, rolling windows 1h/6h/24h), суточные агрегаты из daily_clinical, режимы ИВЛ (vm_mode), доли асинхроний (dt_breath…pc_breath)
PostgreSQL: Enriched Layer	PostgreSQL	Сконструированные признаки: индекс диссонанса «аппарат–пациент», тренды/скорости изменения давления и податливости, rolling AI, лаги, индикаторы пропусков
Kafka / Pulsar	Kafka + Docker	Потоковая обработка: Producer (повторы, async), Topic ventilator-events, Consumer Group с ручным коммитом offset после записи в БД/Redis
Offline Feature Store	PostgreSQL	Исторические окна для обучения и батч-инференса
Online Feature Store	Redis	Материализация последних значений признаков по patient_id для быстрого инференса (< 50 мс)
ML Pipeline	scikit-learn, CatBoost/LightGBM, SHAP	Split по patient_id, baseline LogisticRegression, сравнение RF/GBDT/CatBoost/MLP, CV-тюнинг, калибровка вероятностей, сохранение .pkl + requirements_versions.txt
REST API	FastAPI + Pydantic	/predict (вероятность + бинарный флаг), /explain (SHAP top-k), /health, /model-info; валидация входа, асинхронная обработка
Объяснимость	SHAP	Для каждого алерта — top-3–5 вкладов признаков с клиническими названиями датчиков/параметров
Мониторинг	Prometheus + Grafana + Evidently	Latency, доля ошибок, распределение предсказаний, Recall/FPR на валидации, data drift по ключевым признакам (AI, peak_press, compliance, sp02), алерты
Контейнеризация	Docker + Docker Compose	PostgreSQL, Redis, Kafka (+ Zookeeper), FastAPI, Prometheus, Grafana — единый стек