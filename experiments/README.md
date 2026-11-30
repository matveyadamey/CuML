# Логирование экспериментов

Каждый запуск `log_run` сохраняется в отдельный JSON в `experiments/runs/`, поэтому конфликтов при мерже нет. Пайплайн baseline пишет свои логи в `<output>/runs/` рядом с остальными результатами.

## Как залогировать запуск

```python
import sys; sys.path.insert(0, "../..")   # из notebooks/<имя>/ - путь до корня репозитория
from src.tracking import log_run

log_run(
    model="catboost",             # короткое имя модели
    horizon="1d",                 # "1d" | "1w"
    split="val",                  # "cv" | "val" | "test"
    metrics={"roc_auc": 0.534, "brier": 0.247, "cem": 5.5},
    params=model.get_params(),
    data_version="v2.1",          # или переменная окружения DATA_VERSION
    features="price+peer+macro",  # группа признаков или список колонок
    notes="добавил peer_*",
)
```

Автоматически записываются: автор, время, коммит и ветка git (`*` у коммита означает, что в рабочей копии были незакоммиченные изменения), версии Python и импортированных библиотек.

Автор берётся из переменной `PROJECT_AUTHOR`, затем из `git config user.name`. Удобно один раз задать латиницей: `setx PROJECT_AUTHOR mikhail` (Windows).

## Договорённости

- **Имена метрик** - как в `src/metrics.py` и `src/profit.py`: `roc_auc`, `accuracy`, `brier`, `log_loss`, `ece`, `cem`, `n_trades`, `profit_per_entry_notional`. Одинаковые имена у всех - иначе в таблице будут разные колонки.
- **Имена моделей**: `baseline_up`, `baseline_prior`, `logreg`, `catboost`, `ensemble`, `rp_gcn`, `rp_gcn_hybrid`.
- **test** логируем только для финальной оценки выбранной модели (функция предупреждает).
- Перед запуском коммитим код: тогда коммит в логе описывает код запуска (`*` - были незакоммиченные изменения).
- Неудачные запуски тоже логируем: в отчёте важно, что не сработало.

## Сводная таблица

```bash
python scripts/collect_runs.py                                   # всё: experiments/results.md + .csv
python scripts/collect_runs.py --split val --horizon 1d --sort roc_auc
python scripts/collect_runs.py --data-version v2.1 --sort brier --best   # лучший запуск на (модель, горизонт, выборку)
```

## Baseline

Результат полного прогона CatBoost на val - в [`baseline-val/`](baseline-val/README.md), запуск - в [`docs/BASELINE_RUN.md`](../docs/BASELINE_RUN.md).

Для сопоставимости запусков фиксируются горизонт, признаки, `anomaly_method`, split, граница первого обучения, политика сделок и издержки. CEM сравнивается только внутри одного горизонта и политики и вместе с числом сделок, прибылью на входной номинал и Brier / log-loss. Варианты по test не подбираются.
