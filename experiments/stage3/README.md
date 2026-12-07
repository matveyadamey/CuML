# Stage3: запуск и replay

Stage3 — отдельный fixed-cohort workflow для сравнения моделей на бинарных направлениях цены `1d`/`1w`. Данные после заморозки идентифицируются SHA256 `72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534`; study protocol фиксирует общие maturity-purged cohorts, causal warm-up и случаи каждой модели. Все validation-метрики относятся к сохранённым прогнозам с одними `row_id`; test-строки с 2025 года не используются для отбора.

## Состояние исполнения

Идёт удалённый шардированный прогон. Уже измерено и опубликовано в `results/run2-partial/`:

- baseline и константы, деревья и абляции (72 кейса), отбор признаков MI/mRMR/SHAP (96 кейсов), статистические модели (32 кейса) - полностью;
- линейные L1/L2/ElasticNet/Ridge/smooth - полностью (40 кейсов); графовые - полностью (24 кейса); стат-признаки - 12 из 40;
- итоговая сводка: 276 кейсов, 0 сбоев по всем завершённым шардам;
- HPO (Optuna, 20+20 trials) для деревьев и линейных - запущен отдельными шардами.

Победители по ROC-AUC на validation (protocol-cohort, seed 42):

| Горизонт | Победитель | ROC-AUC | Δ к baseline | Brier |
|---|---|---:|---:|---:|
| 1d | logistic-l2 (liblinear, C=1) | 0.5500 | +0.0328 | 0.2501 |
| 1w | cb-no-causal-decomposition (второй по месту cb-shap128 - тоже 0.5479) | 0.5479 | +0.0447 | 0.2742 |

Baseline в протокольном раннере: 1d 0.5172, 1w 0.5032 (значения ранней driver-оценки 1w 0.5107 заменены протокольными).

Лучшие представители семейств на `1d`/`1w` (val): logistic-l2 0.5500/0.5408, CatBoost 0.5427/0.5445, гибрид RP-GCN+CatBoost 0.5395/0.5292,
RP-GCN weighted/binary 1d 0.5284/0.5278, 1w 0.5004/0.5004, mRMR-128 0.5338/0.5079, SHAP-128 0.5223/0.5479, XGBoost 0.5292/0.5247,
LightGBM 0.5246/0.5358, ARIMA 0.5185/0.5277, SARIMA 0.4924/0.5260, SARIMAX 0.4944/0.4816,
ExpSmoothing 0.4963/0.4950.

Полная таблица, CEM и число сделок по каждому arm: `results/run2-partial/comparison.md`.
Победитель - только по validation; test 2025+ не читался.

## Где обучать

Модели разрешено fit-ить только на отдельно подтверждённой физической remote-машине, её изолированном venv и свежей проверенной source/data snapshot. Для любой команды с `--train` замените placeholders только после operator verification:

```powershell
$RemotePython = 'C:/verified/remote/venv/Scripts/python.exe'
$Data = 'C:/verified/remote/path/CuML_hourly_2026-11-28_prefixfix_72cab430.parquet'
$Runs = 'C:/verified/remote/path/stage3-runs'
$Output = 'C:/verified/remote/path/stage3-preflight-unique'
& $RemotePython scripts/run_study.py preflight --config experiments/stage3/core.json --data $Data --output $Output
```

Сверьте в `preflight.json` актуальную protocol version, input SHA, cohort counts/ID hashes, cutoff/warm-up exclusions и resolved arms. Каждый `--output` должен быть новым каталогом. Runtime unauthorized или mismatch — остановка, не причина ослаблять guard.

После успешных preflight, remote hardware/build inventory и отдельного разрешения на обучение sealed CLI принимает:

```powershell
$Comparison = 'C:/verified/remote/path/stage3-comparison-unique'
& $RemotePython scripts/run_study.py run --train --config experiments/stage3/core.json --data $Data --output $Comparison --runs-dir $Runs
```

Другие реально реализованные фазы (использовать новые уникальные outputs; fitting по-прежнему только remote и только при `--train`):

```powershell
$Search = 'C:/verified/remote/path/stage3-search-unique'
& $RemotePython scripts/run_study.py search --train --config experiments/stage3/core.json --data $Data --output $Search --runs-dir $Runs
& $RemotePython scripts/run_study.py search --train --resume --stage2 --config experiments/stage3/core.json --data $Data --output $Search --runs-dir $Runs
$Temporal = 'C:/verified/remote/path/stage3-temporal-search-unique'
& $RemotePython scripts/run_study.py temporal-search --train --config experiments/stage3/core.json --data $Data --study-dir $Search --output $Temporal --runs-dir $Runs
$Final = 'C:/verified/remote/path/stage3-final-unique'
& $RemotePython scripts/run_study.py finalize --train --config experiments/stage3/core.json --data $Data --study-dir $Search --output $Final --runs-dir $Runs
$TrainDiagnostics = 'C:/verified/remote/path/stage3-train-diagnostics-unique'
& $RemotePython scripts/run_study.py diagnostics --train --config experiments/stage3/core.json --data $Data --output $TrainDiagnostics
```

`search --resume --stage2` продолжает ту же exact source/config/data identity и не создаёт независимый stage2 root. Train-only diagnostics содержат реальные detector/MI/SHAP артефакты только при успешном запуске; отсутствующий файл не заменяется нулями/флагами «нормально». `finalize` пишет per-horizon child roots, перечисленные в coordinator `manifest.json`; replay запускать на соответствующем реальном child study root.

CLI-поведение и аргументы сверены с `scripts/run_study.py --help`. До remote authorization разрешены только guarded no-fit preflight/replay и выбранные pure tests.

## Replay существующего run

Replay читает manifests, locked `cohort.csv` и predictions CSV; он не открывает модельные веса и не вызывает fit/predict. Создайте новый report output:

```powershell
$ActualChildRun = 'C:/verified/remote/path/stage3-final-unique/1d'
$Report = 'C:/verified/local-or-remote/path/stage3-report-unique'
& $RemotePython scripts/run_study.py replay --study-dir $ActualChildRun --output $Report
```

На replay разрешён только стабильный существующий asserted interpreter; сеть/удалённый доступ для самого replay не нужны, если study artifacts доступны локально. Отчёт проверяет exact IDs и locked row values, повторно вычисляет metrics, показывает incomplete/failure cases. Неполный fixed run не получает ranking. Даже complete fixed-run validation ranking остаётся descriptive: HPO/finalist gates и overall winner из него не следуют.

## Общая методика и ограничения

- Inner selection ограничен train до 2023; validation 2023–2024 уже используется для выбора и не считается untouched test. Детали cutoffs, common cohorts и exclusions читаются из актуальных `protocol.json`/`preflight.json`, а не воспроизводятся захардкоженными числами.
- Common cohort фиксируется до fit. Warm-up/поздняя история не даёт arm права выбрасывать сложные scored rows; failure записывается как failure.
- Достаточная зрелая история обязательна для статистических и графических arm; causal stat initialization и графическое partition-local окно — разные exclusions. Числа читаются из manifests.
- ROC-AUC — основной criterion; AP, Brier, log-loss, accuracy, ECE и economics берутся из той же prediction table. Calibration и train-only selection state читаются только если соответствующий artifact реально присутствует.
- Fixed-threshold CEM описывает независимые закрытые сделки. Общего капитала, лотов, риска исполнения, portfolio overlap, dynamic exits или доходности портфеля здесь нет.
- Не заявлять, что эксперименты «не помогли», если arm failed/отсутствует. Не переносить исторические метрики с другого protocol и не строить фиктивный champion.
- Out of scope: RL, дополнительные Polymarket/news/numeric-IFRS corpora, новые horizon/targets, capital/portfolio simulator и dynamic exits.

## Notebook

`notebooks/stepan/stage3_model_selection.ipynb` читает completed/partial artifacts и использует общие replay/diagnostic функции. Путь задаётся в верхней config-ячейке (`CUML_STAGE3_STUDY_DIR` либо editable `Path`). По умолчанию notebook выводит, что artifacts отсутствуют; он не содержит fixture scores. Явно переданные metadata/anomaly files должны иметь точные aligned `row_id`; отсутствие их будет показано как «не доступно». Fixture-only smoke, если он выполнялся, хранится во внешнем scratch и не является исследовательским результатом.

Исполненный ноутбук с реальными результатами прогона: `notebooks/stepan/stage3_model_selection_executed.ipynb` (12 ячеек, 0 ошибок, таблицы метрик шарда `linear5`).
