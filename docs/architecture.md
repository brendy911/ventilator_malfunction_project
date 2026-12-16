
# Архитектура решения

## Диаграмма системы

![Архитектура решения](architecture.png)

## Поток данных

1. **Источники:** RAMIC-I (`.tab`), Clarus v0.4 (`.csv`), эмуляция потока датчиков ИВЛ.
2. **ETL:** `src/data/load_data.py` — автоопределение разделителя, парсинг UTC, физиологический фильтр, join по `(patient_id, time)`.
3. **PostgreSQL (слои):** `Raw → Cleaned → Features → Enriched`.
4. **Потоковая обработка:** Kafka Producer → Topic `ventilator-events` → Consumer Group (commit после записи).
5. **Feature Store:** Offline — PostgreSQL, Online — Redis.
6. **ML Pipeline:** split по `patient_id` → baseline → эксперименты (RF/CatBoost/GBDT/MLP) → тюнинг → финальная модель + калибровка.
7. **Сервинг:** FastAPI (`/predict`, `/explain`, `/health`) + SHAP.
8. **Мониторинг:** Prometheus + Grafana + Evidently (latency, Recall/FPR, drift).

## Компоненты и технологии

| Компонент | Технология | Назначение |
| :--- | :--- | :--- |
| Загрузка данных | Python (`pandas`) | Очистка, парсинг времени, фильтр выбросов |
| Raw / Cleaned / Features / Enriched | PostgreSQL | Логические слои данных |
| Потоковая обработка | Kafka + Docker | Приём и обработка событий в реальном времени |
| Offline / Online Feature Store | PostgreSQL / Redis | Исторические и оперативные признаки |
| ML | scikit-learn, CatBoost/LightGBM, SHAP | Обучение, сравнение, объяснимость |
| REST API | FastAPI + Pydantic | Инференс < 50 мс, валидация |
| Мониторинг | Prometheus, Grafana, Evidently | Метрики, алерты, дрейф |
| Контейнеризация | Docker Compose | Воспроизводимый запуск стека |