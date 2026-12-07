# Stage3: запуск и replay

Stage3 — отдельный fixed-cohort workflow для сравнения моделей на бинарных направлениях цены `1d`/`1w`. Данные после заморозки идентифицируются SHA256 `72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534`; study protocol фиксирует общие maturity-purged cohorts, causal warm-up и случаи каждой модели. Все validation-метрики относятся к сохранённым прогнозам с одними `row_id`; test-строки с 2025 года не используются для отбора.

## Состояние исполнения

Идёт удалённый шардированный прогон. Уже измерено и опубликовано в `results/run2-partial/`:

- baseline и константы, деревья и абляции (72 кейса), отбор признаков MI/mRMR/SHAP (96 кейсов), статистические модели (32 кейса) - полностью;
- линейные L1/L2/ElasticNet/Ridge/smooth - полностью (40 кейсов); графовые - полностью (24 кейса); стат-признаки - 12 из 40;
- итоговая сводка: 276 кейсов, 0 сбоев по всем завершённым шардам;
- HPO деревьев stage1 завершён: 360/360 внутренних обучений, без отказов; выбранные шесть tree-конфигураций теперь прошли final validation в short finish ниже. Stage2 отложен по текущему owner approval.
- Лёгкий stat-feature шард (ARIMA, ES, matched comparator) завершён: 24/24 кейса, 8478/8478 внутренних fit-операций. Его результаты ниже приведены отдельно от опубликованной сводки 276 кейсов; дублирующиеся кейсы не суммируются.
- Линейные search4 workers заморожены для согласованного short finish; использованы только полностью завершённые trials. Полный первоначальный HPO-объём не объявляется выполненным.

### Текущий согласованный short finish

Пользователь **явно утвердил сокращённое завершение 2026-12-07**. Его четыре отдельные обязательные проверки: (1) final validation выбранных полностью завершённых HPO-конфигураций на той же locked когорте; (2) CEM и абсолютная Δ к baseline при неизменных 0+0 / 5+5 / 10+10 bps на сторону; (3) seeds 42/1729/2026 для уникальных per-horizon ROC-финалистов и, если отличается, экономического кандидата, плюс period/ticker stability по сохранённым прогнозам; (4) честные raw/Platt/isotonic probability metrics **и CEM**, с calibrator fit/audit только по зрелым train-OOF.

Используются все 11 акций, горизонты 1d/1w и locked validation 63698/62681 строк; test 2025+ не читается. Повторное обучение всех inner folds не требуется: их реальные OOF artifacts переиспользуются с provenance. После этих проверок нужны reload финальных весов/препроцессинга/калибраторов и реально исполненный сводный notebook/report. ROC-AUC остаётся primary; не выбирается лучший случайный seed и не подстраивается threshold на validation.

Все четыре проверки выполнены: 8 выбранных final base fits, 8 дополнительных seed fits, 16 scalar calibration fits и **0 новых OOF fits**. [Сводный отчёт](results/short-finish/report.md), [полная точность/acceptance](results/short-finish/short-finish-summary.json), [portable weights ZIP](results/short-finish/weights/short-finish-portable-weights.zip) и [manifest](results/short-finish/weights/manifest.json). Проверены 80 raw seed-provenance записей; неизвестных/несогласованных stochastic seeds нет. Paired bootstrap ограничен 200 повторениями и является описательной неопределённостью, не significance proof.

| Горизонт | Raw ROC-финалист, seed42 | ROC-AUC | CEM при5+5 | Абсолютная Δ CEM | Сделки |
|---|---|---:|---:|---:|---:|
| 1d | SGD ElasticNet, selected trial15 | 0.559841305 | 17.105876713 | +25.407522083 | 10355 |
| 1w | cb-no-causal-decomposition | 0.547898621 | 94.274647788 | +20.495270682 | 40690 |

Это выбор **raw-моделей**. Отдельно train-OOF audit выбрал Platt для daily SGD и isotonic для weekly CatBoost; при неизменном threshold0.6 оба этих calibrated-варианта дают **0 сделок**, поэтому их CEM/Δ — `null`, не ноль и не обещание торгового улучшения. Все raw/Platt/isotonic варианты показаны, но не выбирались по validation. Descriptive smooth counterpart имеет выше raw CEM при5+5 (169.636375/375.266647), но лишь689/1732 сделки; это не портфельный чемпион. Native weights + preprocessing + composed maps проверены на фактическом inference с допуском1e-12; один isotonic CSV-vs-native replay исправлен без refit карт и без изменения train-audit выбора.

Новый SGD не объявляется универсально стабильным: его raw CEM при5+5 меняется примерно от5.613 до20.647 между seeds42/1729/2026. Primary остаётся seed42, лучший случайный seed не выбирается.

По **текущему явному owner approval отложены**, а не объявлены неудачными или выполненными: stage2, дополнительный graph/stat/smooth/ridge HPO, SARIMA/SARIMAX как признаки, refit/append/recency/dyadic/stack/odd-even/reset/correctors и полная последовательная ablation. Сохранённые результаты остаются доступными. Это завершение сокращённого объёма, не исходной полной исследовательской матрицы; публикация нового increment требует отдельного director review.

Исторические лидеры опубликованной 276-case сводки до selected-HPO short finish (protocol-cohort, seed42):

| Горизонт | Победитель | ROC-AUC | Δ к baseline | Brier |
|---|---|---:|---:|---:|
| 1d | logistic-l2 (liblinear, C=1) | 0.5500 | +0.0328 | 0.2501 |
| 1w | cb-no-causal-decomposition (cb-shap128 немного ниже: 0.5478671) | 0.5479 | +0.0447 | 0.2742 |

Baseline в протокольном раннере: 1d 0.5172, 1w 0.5032 (значения ранней driver-оценки 1w 0.5107 заменены протокольными).

Лучшие представители семейств на `1d`/`1w` (val): logistic-l2 0.5500/0.5408, CatBoost 0.5427/0.5445, гибрид RP-GCN+CatBoost 0.5395/0.5292,
RP-GCN weighted/binary 1d 0.5284/0.5278, 1w 0.5004/0.5004, mRMR-128 0.5338/0.5079, SHAP-128 0.5223/0.5479, XGBoost 0.5292/0.5247,
LightGBM 0.5246/0.5358, ARIMA 0.5185/0.5277, SARIMA 0.4924/0.5260, SARIMAX 0.4944/0.4816,
ExpSmoothing 0.4963/0.4950.

Полная таблица, CEM и число сделок по каждому arm: `results/run2-partial/comparison.md`.
Отдельный replay CEM для 16 validation-кейсов с абсолютными Δ к общему baseline и отдельным matched comparator: [`cem-comparison.md`](results/run2-partial/cem-comparison.md), полная точность и provenance — [`cem-comparison.json`](results/run2-partial/cem-comparison.json). На weekly текущий CatBoost имеет более высокий CEM, чем лидер ROC-AUC `cb-no-causal-decomposition`; weekly Logistic L2 повышает ROC-AUC относительно baseline, но уступает ему по CEM при всех трёх издержках. Сравнения относятся к фиксированным независимым сделкам на той же когорте, не к портфельной доходности и не к завершённому исследованию.
Победитель - только по validation; test 2025+ не читался.

### Диагностика длительного запуска и исправление

Проверено 2026-12-07 на физическом remote: Ryzen 9 8945HX, 16 ядер / 32 потока, 31.3 GiB RAM.
Во время замера было свободно 15.24 GiB RAM и 600.8 GiB диска; GPU простаивал, оба оставшихся worker использовали примерно по одному CPU-ядру.
Наличие PID или старого `status=running` не считается доказательством прогресса: нужны изменения CPU-времени, fit-events и завершённые fold/trial artifacts.

Причина задержки линейного HPO: он использовал старый source snapshot, где смешанный поиск L1/L2/ElasticNet назывался `logistic-l2` и попадал на многочасовой L1/liblinear fit с лимитом 5000 итераций.
Исправленный запуск использует уже реализованный SGD, явное имя `logistic-regularized-sgd` и новые outputs для каждого горизонта.
Это другой оптимизатор, а не заявление об идентичности коэффициентов; старые результаты сохранены отдельно, без изменения source identity или смешивания trial scores.
Объём данных, признаки, временные фолды и бюджет 20 trials на вариант/горизонт сохранены. Предупреждение о несходимости переводит trial в failed, а не в успешный результат.

Smoke на том же полном проблемном фолде: 117322 строки, 1236 признаков, L1 с C=4.689400963537685.
SGD завершился за 59.03 s, 86 итераций; внутренний fold2 ROC-AUC 0.507323 - это проверка исполнения, не новый чемпион.
После запуска первый полный trial прошёл три фолда за 154.28 s (1d) и 133.14 s (1w), без отказов. Полный HPO и его итоговая validation ещё не закончены.

### Статистические прогнозы как признаки: завершённый лёгкий шард

Все значения ниже - validation на тех же cohort rows: 63698 для 1d, 62681 для 1w.

| Вариант | 1d ROC-AUC | 1w ROC-AUC |
|---|---:|---:|
| Matched comparator без статистического прогноза | 0.524989 | 0.517928 |
| + ARIMA | 0.532486 | 0.538974 |
| + Exponential smoothing | 0.532190 | 0.533252 |

Оба признака улучшили соответствующий matched comparator **по ROC-AUC**, но не превзошли лидеров общей опубликованной validation-таблицы. Это не означает улучшение CEM: weekly ES уступает matched comparator по CEM при всех трёх сценариях издержек (абсолютная Δ: −1.863583 / −2.061165 / −2.258747 для 0+0 / 5+5 / 10+10 bps на сторону), несмотря на более высокий ROC-AUC. Рост ROC-AUC не гарантирует рост средней денежной прибыли на независимую сделку.
SARIMA/SARIMAX как признаки остаются частичным экспериментом; этот лёгкий шард не заменяет недосчитанные варианты.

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

В каждом validation economic-сценарии отчёт обязан показывать CEM, `baseline_cem` и абсолютную `cem_delta_vs_baseline = CEM − baseline_cem`. Сопоставление — только с `baseline-reference-current-protocol` того же горизонта и с точно той же policy, включая комиссию, проскальзывание, threshold и sizing; inner-fold CEM не вычитается из validation baseline. Отсутствующий baseline или отсутствие сделок на одной стороне даёт неопределённую Δ (`null`/«—»), а не ноль. CEM baseline остаётся доступен, если сделки отсутствуют только у сравниваемой модели. Процентная Δ не используется, в том числе для отрицательного baseline. CEM — средняя денежная прибыль на независимую сделку после заданных издержек, не доходность портфеля; число сделок и нормировки на номинал/оборот сохраняются рядом. CEM и его абсолютная Δ обязательны наряду с quality metrics; ROC-AUC остаётся согласованным primary criterion, пока пользователь явно не изменит objective.

## Общая методика и ограничения

- Inner selection ограничен train до 2023; validation 2023–2024 уже используется для выбора и не считается untouched test. Детали cutoffs, common cohorts и exclusions читаются из актуальных `protocol.json`/`preflight.json`, а не воспроизводятся захардкоженными числами.
- Common cohort фиксируется до fit. Warm-up/поздняя история не даёт arm права выбрасывать сложные scored rows; failure записывается как failure.
- Достаточная зрелая история обязательна для статистических и графических arm; causal stat initialization и графическое partition-local окно — разные exclusions. Числа читаются из manifests.
- ROC-AUC — основной criterion; AP, Brier, log-loss, accuracy, ECE и economics берутся из той же prediction table. Calibration и train-only selection state читаются только если соответствующий artifact реально присутствует.
- Fixed-threshold CEM описывает независимые закрытые сделки. Общего капитала, лотов, риска исполнения, portfolio overlap, dynamic exits или доходности портфеля здесь нет.
- Не заявлять, что эксперименты «не помогли», если arm failed/отсутствует. Не переносить исторические метрики с другого protocol и не строить фиктивный champion.
- Out of scope: RL, дополнительные Polymarket/news/numeric-IFRS corpora, новые horizon/targets, capital/portfolio simulator и dynamic exits.

## Notebook

`notebooks/stepan/stage3_model_selection.ipynb` сначала использует `CUML_STAGE3_STUDY_DIR`, затем repository-relative `experiments/stage3/results/short-finish`, если опубликованные агрегаты присутствуют. Cached short-finish branch работает без удалённых prediction CSV/датасета и читает проверенные summary/diagnostics; обычный study по-прежнему допускает replay исходных CSV. Отсутствующие metadata/anomaly artifacts не подменяются фиктивными результатами.

`notebooks/stepan/stage3_model_selection_executed.ipynb` теперь является фактически исполненным **сводным short-finish** notebook: 12 ячеек, 6 code cells, 0 ошибок, 7.17s. [Execution proof](results/short-finish/notebook-execution-proof.json) связывает source, итоговый summary и executed SHA256. Дополнительно все шесть cached cells прошли guarded local no-fit smoke: 100 case rows/4 finalist diagnostics при отсутствии всех100 исходных remote CSV paths.
