# Логирование экспериментов

Для ручного `log_run` каждый запуск сохраняется в отдельный JSON в `experiments/runs/`; отдельные файлы уменьшают конфликты при мерже. Единый baseline сохраняет свои логи в `<output>/runs/` вместе с manifest и остальными артефактами. Проверенная компактная сводка опубликована в `experiments/baseline-val/`. Обучение выполнялось до публикационного коммита, поэтому исходные логи не переписываются задним числом.

## Как залогировать запуск

```python
import sys; sys.path.insert(0, "../..")   # из notebooks/<имя>/ - путь до корня репозитория
from src.tracking import log_run

log_run(
    model="lgbm",                 # короткое имя модели
    horizon="1d",                 # "1d" | "1w"
    split="val",                  # "cv" | "val" | "test"
    metrics={"roc_auc": 0.534, "brier": 0.247, "mae": 0.0121},
    params=model.get_params(),
    data_version="v2.1",          # или переменная окружения DATA_VERSION
    features="price+peer+macro",  # группа признаков или список колонок
    notes="добавил peer_*",
)
```

Автоматически записываются: автор, время, коммит и ветка git (`*` у коммита означает, что в рабочей копии были незакоммиченные изменения), версии Python и импортированных библиотек.

Автор берётся из переменной `PROJECT_AUTHOR`, затем из `git config user.name`. Удобно один раз задать латиницей: `setx PROJECT_AUTHOR mikhail` (Windows).

## Договорённости

- **Имена метрик** - как в `src/metrics.py`: `mae`, `rmse`, `sign_acc`, `roc_auc`, `accuracy`, `brier`, `log_loss`, `ece`. Одинаковые имена у всех - иначе в таблице будут разные колонки.
- **Имена моделей**: `baseline_zero`, `baseline_up`, `logreg`, `linreg`, `lgbm`, `catboost`, `rp_gcn`, `rp_gcn_hybrid`.
- **test** логируем только для финальной оценки выбранной модели (функция предупреждает).
- Лог должен честно фиксировать фактический код и dirty-статус; не приписывайте незакоммиченному прогону чистый commit. Для текущей передачи без коммита используйте архив и его SHA256, manifest и исходный SHA256.
- Неудачные запуски тоже логируем: в отчёте важно, что не сработало.

## Сводная таблица

```bash
python scripts/collect_runs.py                                   # всё → experiments/results.md + .csv
python scripts/collect_runs.py --split val --horizon 1d --sort roc_auc
python scripts/collect_runs.py --data-version v2.1 --sort brier --best   # лучший запуск на (модель, горизонт, выборку)
```

## Текущий единый baseline: статус и сопоставимость

Исправленный источник `CuML_hourly_2026-11-28_prefixfix_72cab430.parquet` готов, SHA256 `72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534`. Полный локальный экспорт — `artifacts/dataset-prefixfix/labeled.parquet` (402297 × 132), рядом supervised train/val/test по горизонтам. `target_dir_*` — бинарные ответы; выход модели `p_up` — вероятность, которую оценивают Brier/log-loss и калибровка.

Полный GPU val-прогон завершён удалённо: код `C:/ml/CuML-baseline-20261129`, Python `.venv/Scripts/python.exe`, вход `dataset.parquet`, результат `artifacts/baseline-val`. До него выполнены модельные тесты и реальный GPU-smoke; последняя версия прошла 150 тестов (1 необязательный LightGBM пропущен). Задание `CuML-CatBoost-Baseline-20261130` завершилось с exit code 0. Все 8 полных CatBoost checkpoint дали совпадающие после загрузки прогнозы; 4 константных baseline посчитаны на тех же наблюдениях. Test не использовался. Smoke хранится отдельно. Последний `33ffe45` не изменил входы/прогнозы, доказательство - `artifacts/latest_eda_parity.json`. Управление - в `docs/BASELINE_RUN.md`; локальный fit запрещён.

Матвей завершил передачу anomaly-методов из `notebooks/matvey/Поиск_аномалий (4).ipynb` (main `8fd06ca`); реализация интегрирована в `src/anomalies.py`. Robust MAD z-score (3.5) и IsolationForest (300 деревьев, seed 0, contamination = доля robust-флагов train) — диагностические методы; параметры fit только по train. Сравнение вмешательства — **keep против winsorized**, без удаления строк и реальных шоков. `AnomalyCleaner` ограничивает 12 выбранных входных признаков train-квантилями 0.005/0.995 отдельно по тикерам, без изменения сырых цен/целей; те же границы применяются к val и сохраняются с моделью. Старые числа ноутбука Матвея получены на старом датасете и остаются исторической справкой, не новыми финальными метриками.

Для сопоставимости фиксируются горизонт, признаки, `anomaly_method`, split, train cutoff, политика и издержки. Frozen train cutoff — `2023-01-01`, даже для подотрезка val; свеча с observation_time == end остаётся контекстом метки, но прогнозы только `[start,end)`. CPU остаётся default; полный удалённый fit использует `--task-type GPU`. CEM оценивает среднюю прибыль закрытой виртуальной ненулевой позиции; с нулевыми издержками это gross paper-сценарий, не доходность портфеля. Вместе обязательны число сделок, прибыль на входной номинал и вероятностные метрики. Нельзя подбирать варианты по test.

