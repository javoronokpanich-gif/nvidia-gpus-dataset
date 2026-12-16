# NVIDIA GeForce GPUs Open Dataset (2016–2025)

Открытый табличный датасет по видеокартам **NVIDIA GeForce** (desktop и laptop GPU) за 2016–2025 годы: поколения **Pascal**, **Turing**, **Ampere**, **Ada Lovelace** и **Blackwell**.

Репозиторий содержит готовый очищенный датасет, справочник аппаратных характеристик, пайплайн сборки и расчёта производных метрик на `pandas`, модуль валидации, генератор графиков (`matplotlib`) и автотесты `pytest`.

## Структура проекта

```text
nvidia-gpus-dataset/
├── charts/
│   ├── architecture_performance_efficiency.png
│   ├── tdp_vs_performance.png
│   └── top10_value_per_100usd.png
├── data/
│   ├── reference/
│   │   └── gpus_reference.csv         # Исходный справочник моделей и спецификаций
│   └── processed/
│       └── nvidia_gpus.csv            # Итоговый очищенный датасет (UTF-8)
├── src/
│   ├── build_dataset.py               # Очистка, приведение типов и расчёт метрик
│   ├── validate.py                    # Проверка схемы, диапазонов и дубликатов
│   └── plot_charts.py                 # Построение графиков (matplotlib)
├── tests/
│   └── test_dataset.py                # Автотесты на pytest
├── run_pipeline.py                    # Точка запуска пайплайна
├── requirements.txt
├── LICENSE
└── README.md
```

## Описание столбцов (Schema)

| Колонка | Тип | Описание |
| --- | --- | --- |
| `gpu_id` | `string` | Уникальный идентификатор модели (slug) |
| `model_name` | `string` | Официальное название видеокарты |
| `series` | `string` | Линейка (`GeForce GTX 10`, `GeForce RTX 40`, `GeForce RTX 50 Laptop` и др.) |
| `architecture` | `string` | Микроархитектура: `Pascal`, `Turing`, `Ampere`, `Ada Lovelace`, `Blackwell` |
| `form_factor` | `string` | Форм-фактор: `desktop` или `laptop` |
| `release_year` | `int` | Год выхода модели (`2016–2025`) |
| `die_codename` | `string` | Кодовое имя графического кристалла (`GP102`, `GA102`, `AD102`, `GB202` и др.) |
| `vram_gb` | `int` | Объём видеопамяти в ГБ (`2–32`) |
| `memory_type` | `string` | Тип памяти (`GDDR5`, `GDDR5X`, `GDDR6`, `GDDR6X`, `GDDR7`) |
| `memory_bus_bit` | `int` | Ширина шины памяти в битах (`96–512`) |
| `memory_bandwidth_gbps` | `float` | Пропускная способность памяти, ГБ/с |
| `cuda_cores` | `int` | Количество ядер CUDA |
| `tdp_watts` | `int` | Теплопакет (TDP / TGP), Вт |
| `msrp_usd` | `int (nullable)` | Рекомендованная цена на старте (USD); `NaN` для ноутбучных GPU и моделей без официальной MSRP |
| `rel_perf_index` | `float` | Относительный индекс производительности (`GeForce RTX 4090 = 100.0`) |
| `perf_per_100w` | `float` | Расчётная энергоэффективность: `rel_perf_index / (tdp_watts / 100)` |
| `perf_per_100usd` | `float (nullable)` | Расчётное соотношение производительности к цене: `rel_perf_index / (msrp_usd / 100)` |

## Установка и запуск

```bash
pip install -r requirements.txt
```

### Пересобрать и провалидировать датасет:

```bash
python run_pipeline.py
```

### Пересобрать датасет и сгенерировать графики в папку `charts/`:

```bash
python run_pipeline.py --charts
```

### Запустить автотесты:

```bash
pytest -v
```

## Пример загрузки в Python

```python
import pandas as pd

df = pd.read_csv("data/processed/nvidia_gpus.csv")
print(df.head())
print(df.groupby("architecture")[["rel_perf_index", "perf_per_100w"]].mean().round(2))
```

## Визуализация

![Performance and Efficiency by Architecture](charts/architecture_performance_efficiency.png)

## Ограничения и лицензия

- Для `13` из `60` моделей (преимущественно ноутбучных GPU и отдельных ревизий без фиксированной розничной цены) значения `msrp_usd` и производного `perf_per_100usd` оставлены как `NaN` без искусственного заполнения.
- `rel_perf_index` является агрегированным относительным ориентиром внутри таблицы (`RTX 4090 = 100.0`) для сравнения поколений и не заменяет профильные бенчмарки в конкретных играх или рабочих задачах.
- Код распространяется под лицензией **MIT**, табличный датасет открыт для учебных и исследовательских задач (**CC BY 4.0**).

---

## Краткая сводка для проверки

- **Объём:** `60` записей (`49` desktop, `11` laptop), `17` признаков, `5` архитектур (`2016–2025`).
- **Полнота данных:** дубликатов по `gpu_id` нет; все технические характеристики (`vram_gb`, `cuda_cores`, `tdp_watts`, `memory_bandwidth_gbps`, `rel_perf_index`, `perf_per_100w`) заполнены на `100%`; `msrp_usd` и `perf_per_100usd` заполнены для `47` из `60` моделей (`13` пропусков `NaN` обоснованы).
- **Воспроизводимость и контроль качества:** сборка и проверка выполняются через `python run_pipeline.py`, графики строятся через `python run_pipeline.py --charts`, правила целостности проверяются в `src/validate.py` и `tests/test_dataset.py`.
