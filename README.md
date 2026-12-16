# Ventilator Hidden Malfunction & Patient–Ventilator Deterioration Detection

ML-проект для раннего выявления скрытых неисправностей аппарата ИВЛ и критического рассогласования «пациент–аппарат».

## Данные
- RAMIC-I (основной датасет) — `data/raw/ramic/`
- Clarus v0.4 (концептуальная валидация / smoke-test) — `data/raw/clarus/`

## Структура
- `src/data/inspect_ramic.py` — проверка структуры данных
- `notebooks/` — EDA и эксперименты
- `sql/` — слои Raw / Cleaned / Features
- `api/`, `streaming/`, `deployment/` — дополнительные блоки
- `docs/` — отчёт и презентация