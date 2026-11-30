# Логирование экспериментов

Каждый запуск `log_run` сохраняется в отдельный JSON в `experiments/runs/`. Baseline и block experiments по умолчанию пишут в этот общий журнал; `runs_dir` / `--runs-dir` позволяют выбрать другой каталог.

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

## Calendar-block experiments

Один entrypoint `scripts/run_experiments.py` и presets `compare.json`, `auc.json`, `optuna.json`. Без `--train` выполняется только preflight, с генерацией причинных features, без fit и без импорта Optuna. `--output` всегда должен указывать новую папку, существующая не перезаписывается.

```powershell
.\.venv\Scripts\python.exe scripts/run_experiments.py compare --data dataset.parquet --output artifacts/compare-preflight-new
.\.venv\Scripts\python.exe scripts/run_experiments.py auc --data dataset.parquet --output artifacts/auc-preflight-new --horizon 1d --threads 16
.\.venv\Scripts\python.exe scripts/run_experiments.py optuna --data dataset.parquet --output artifacts/optuna-preflight-new --horizon 1w --blocks 12
```

Обучение только на утверждённом удалённом ноутбуке. Планирование использует существующий wrapper, не historical runner:

```powershell
C:/ml/CuML-baseline-20261129/.venv/Scripts/python.exe scripts/training_job.py --expected-python C:/ml/CuML-baseline-20261129/.venv/Scripts/python.exe --experiment optuna --config experiments/optuna.json --data dataset.parquet --output artifacts/ap-1d-new --job-dir artifacts/job-ap-1d-new --child-argv-json '["--horizon","1d","--threads","16"]'
```

Для двух параллельных 16-thread процессов запустить второй job с `1w` и **другими** output/job-dir. У каждого horizon/blocks отдельный SQLite study; общий team log поддерживает конкурентную публикацию. Не включать несколько процессов в один output. Полный preset - 20 trials на horizon, TPE seed42, последовательные trials внутри study.

### Исправленный protocol

- Compare содержит 5 cases/horizon, всего 10: frozen один раз, refit_6, continue_6, refit_12, continue_12.
- Общие calendar cuts для всех tickers: 6 blocks по два года 2011-2023 или 12 годовых. Train принимает только mature labels до cutoff, включая ранее наблюдённые строки, созревшие позднее; пересекающие границы метки purged.
- Refit заново fit cleaner на mature past каждого шага; continue фиксирует cleaner первого mature training block навсегда. Один transform используется для fit/predict. Цены и labels не обрезаются.
- Compare поддерживает CPU/GPU initial/refit (preset GPU devices0; `--task-type CPU` для CPU); append всегда CPU и удаляет GPU-only params. AUC/Optuna фиксированы на CPU. Explicit experiment params и актуальные team `prepare_features` / `label_weights` задают **новый protocol**, не точное повторение старого unweighted эксперимента и не изменение baseline.
- AUC: шесть configs (25/6, 50/6, 100/6, 300/6, 100/4, 300/8); среди finite pooled CV ROC-AUC в пределах .001 от максимума выбираются минимальные iterations/depth, затем исходный order. Winner final refit только до 2023.
- Optuna objective - `average_precision` (AP), step-weighted PR summary из sklearn, **не** trapezoidal `auc(recall,precision)`. Base trees10..200, depth3..7, LR.02...2 log; append trees10..100, LR.01...1 log. Selection/final используют один blocks config; 6 и 12 - отдельные studies.
- 6-block CV оценивает [2013,2023), 12-block CV [2012,2023), соответственно 5/11 folds. Pooled scores нельзя сравнивать как качество на одинаковых строках. Scored boundaries, fold metrics и trajectories сохраняются.
- Val [2023,2025) многократно использовался, не является untouched. Test с 2025 не читается для selection и не используется для новых fit.

Артефакты: атомарно публикуемый lifecycle до чтения config, manifest с input/config/module/source-bundle SHA256, candidate folds, predictions/trades/metrics, final native `.cbm` и schema `.json` с preprocessing/cutoffs/events/effective params/фактическим tree_count. `OnlineModel` читает этот checkpoint. Duration у case/candidate относится к своей стадии, whole-run duration хранится отдельно в lifecycle. Optuna дополнительно сохраняет SQLite и raw `trials.json` (COMPLETE/FAIL, objective, params, folds, timing/error), не только winner. Failed до fit получает честные null metrics, не fake score.

Manifest/lifecycle обновляют `training_attempted`, `fit_attempt_count`, `fit_count`, phase до/после каждого native fit. `training_performed=false` означает, что попыток ещё не было; `null` - fit начат, но его успешный возврат не подтверждён; `true` - хотя бы один native fit успешно вернулся. Поздняя ошибка сохраняет true и частичные artifacts, а не выдаёт весь запуск за no-training. CLI не принимает сокращения аргументов (`--out`, `--conf`): wrapper-owned пути не могут незаметно подменяться abbreviated flags.

### Historical evidence и logging

Byte-exact original sources/results: [`walkforward-history/`](walkforward-history/INDEX.md), SHA256 и ограничения в manifest. Historical CV имел future-cleaner leakage и cleaned-fit/raw-predict mismatch; Optuna переносил selection6 -> final12, AUC tolerance не работал. Сохранённые цифры **не** качество исправленного protocol. Отсутствующие trial ledger/models не восстанавливаются. Нового полного rerun в рамках интеграции нет.

Явный non-training import:

```powershell
.\.venv\Scripts\python.exe scripts/run_experiments.py history --runs-dir artifacts/historical-import-new
python scripts/collect_runs.py --include-historical --include-failed --include-smoke
```

Schema-v1 не меняется: `extra.status`, `evidence_kind`, `variant`, `protocol_id`, `run_id`, preprocessing/trajectory/artifact links. Top-level timestamp/git/env historical records относятся **только к импорту**; original execution provenance отдельно unknown. Collector по умолчанию исключает historical/failed/smoke и предпочитает variant перед legacy anomaly_method. Полный pytest содержит fits и запускается только remote; локально только явно выбранные no-fit tests.

### Проверка интеграции 2026-11-30

Локально в проверенной isolated venv: **30 passed, 13 remote-fit skips**, syntax и реальные preflight всех трёх presets без fit; Optuna при preflight не импортировался. После подтверждения готовности ноутбука проверены hostname `DESKTOP-MD09P0K`, абсолютный `C:/ml/CuML-baseline-20261129/.venv/Scripts/python.exe`, venv prefix и RTX5070. Никакого local fit не выполнялось.

Удалённо из новых immutable snapshots: targeted engine/search **29 passed** (включая все 13 actual native-fit tests и реальный Optuna COMPLETE/FAIL), затем полная suite **273 passed, 24 warnings, 25.48s**, без skips. Первый real-data запуск честно завершился failed до fit из-за отсутствующего `arch`; после установки объявленных `arch`/`statsmodels` только в asserted remote venv новый snapshot прошёл smoke. Первый full-suite пакет не включал required `instrument_lineage.json` и остановился с двумя collection errors; исправлен только внешний packager, в новом snapshot suite прошла, код репозитория не обходил ошибку.

Real-data smoke прошёл CPU и GPU compare для обоих horizons и 6/12 blocks, AUC с двумя короткими candidates для обоих grids, Optuna с **двумя**, не 20 trials/horizon/grid. Все **28 final native checkpoints** восстановлены через `OnlineModel`: 67,431 validation predictions каждого совпали с сохранёнными (rtol0, atol1e-14). Четыре GPU-initial -> CPU-append continuation models имеют фактические 13/25 trees. Четыре SQLite studies содержат восемь COMPLETE trials с 5/11 fold records и durations; failed-trial persistence проверена отдельным actual-fit test. Все 64 smoke team records помечены smoke/completed и не попадают в default leaderboard.

Повторная проверка: только на утверждённом ноутбуке с absolute venv guard, `CUML_REMOTE_FIT_TESTS=1`, `python -m pytest -q` из нового snapshot; `python` здесь означает только указанный абсолютный interpreter, не PATH/global. Полный 20-trial rerun нового protocol не выполнялся и остаётся отдельной задачей прежде любых утверждений о новом качестве. Historical metric/model limitations этим smoke не исправляются.
