# Передача и запуск baseline

## Статус

Локальное обучение запрещено, включая маленькие тесты с fit. После согласования с main публикуемая версия проверена в отдельной чистой папке на удалённом ноутбуке: **260 passed, 1 skipped** (необязательный LightGBM). Компиляция Python-модулей, CLI и исполнение отчёта без датасета также проверены. Сохранённые метрики обучения не пересчитывались. Публикацией датасета занимается отдельный чат.

Полный GPU val-прогон **завершён** как Windows Scheduled Task `CuML-CatBoost-Baseline-20261130`: `status=completed`, `exit_code=0`, 29.11.2026 21:15:10-21:23:10 UTC. Проверена работа после разрыва запускавшей SSH-сессии. Сохранены 8 CatBoost-моделей по 300 деревьев и 4 константных baseline; у всех 8 моделей прогнозы совпали после повторной загрузки. Полные результаты находятся в `artifacts/baseline-val`. Это val-оценка, test не использовался. После интеграции последнего `33ffe45` train/val признаки и прогнозы совпали, поэтому переобучение не требуется; доказательство - `artifacts/latest_eda_parity.json`.

Дополнительные переданные свидетельства: удалённый `pip check` завершился с `No broken requirements found`, точный snapshot окружения — `artifacts/environment.txt`. Используется **новое изолированное** окружение в корне кода `.venv`, не старое `C:/ml/.venv`: старое окружение было занято, попытка uv junction завершилась ошибкой, его `pyvenv.cfg` восстановлен, чужие процессы не останавливались. Эти сведения описывают подготовку среды, не заменяют метрики эксперимента.

## Фактические пути

- SSH: `ssh cuml-laptop`.
- Удалённый код: `C:/ml/CuML-baseline-20261129`.
- Удалённый Python: `C:/ml/CuML-baseline-20261129/.venv/Scripts/python.exe`.
- Удалённые данные: `C:/ml/CuML-baseline-20261129/dataset.parquet`.
- Локальный исправленный исходник: `C:/Users/terno/VS code projects/CuML/Data/DatasetLocal/CuML_hourly_2026-11-28_prefixfix_72cab430.parquet`.
- SHA256 обоих исходников: `72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534`.
- Полный локальный экспорт меток: `artifacts/dataset-prefixfix/labeled.parquet`, 402297 строк × 132 колонки; рядом supervised train/val/test отдельно по горизонтам и manifest. Исходный Parquet не перезаписывается. `target_dir_1d`/`target_dir_1w` — бинарные ответы; `p_up` — вероятность из модели, не готовый target.
- Удалённый полный размеченный master: `C:/ml/CuML-baseline-20261129/artifacts/dataset-prefixfix/labeled.parquet`.
- Результат полного удалённого прогона: `C:/ml/CuML-baseline-20261129/artifacts/baseline-val`.
- Состояние и лог задания: `artifacts/jobs/baseline-val/state.json` и `artifacts/jobs/baseline-val/training.log` относительно удалённого корня.
- Фактически переданный data-free архив кода на удалённой машине: `source.zip`; датасет и веса в него не входят. Лог обучения записывается в UTF-8.

## Проверка состояния задания

После `ssh cuml-laptop` выполняйте в удалённом PowerShell:

```powershell
Set-Location C:/ml/CuML-baseline-20261129
Get-ScheduledTask -TaskName 'CuML-CatBoost-Baseline-20261130' | Select-Object TaskName,State
Get-ScheduledTaskInfo -TaskName 'CuML-CatBoost-Baseline-20261130'
Get-Content artifacts/jobs/baseline-val/state.json
Get-Content artifacts/jobs/baseline-val/training.log -Tail 60
```

`state.json` содержит PID дочернего процесса (`child_pid`) и статус wrapper; лог содержит вывод обучения. Для подтверждения успеха нужны `status=completed`, нулевой `exit_code` и завершённый `manifest.json` результата, а не только завершение Scheduled Task. Не запускайте вторую копию эксперимента в эти же каталоги.

Для **намеренной остановки**, не для обычной проверки:

```powershell
Stop-ScheduledTask -TaskName 'CuML-CatBoost-Baseline-20261130'
$JobState = Get-Content artifacts/jobs/baseline-val/state.json -Raw | ConvertFrom-Json
$Child = Get-CimInstance Win32_Process -Filter "ProcessId=$($JobState.child_pid)" -ErrorAction SilentlyContinue
if ($Child -and $Child.CommandLine -like '*CuML-baseline-20261129*scripts*run_baseline.py*') {
    taskkill /PID $Child.ProcessId /T /F
}
```

Проверяйте актуальный `child_pid`, не используйте PID из старого сообщения. После принудительной остановки промежуточные артефакты не являются результатом; файл состояния может остаться `running`, если wrapper был остановлен до записи финального статуса. Scheduled Task, а не интерактивный SSH-процесс, удерживает долгий запуск при разрыве соединения. Windows bash `nohup` здесь не используется.

## Воспроизводимый новый запуск

Окружение уже создано; переустанавливать его ради просмотра результатов не нужно. Следующие команды - образец **отдельного нового** запуска на удалённой машине, не команда повторить завершённый:

```powershell
Set-Location C:/ml/CuML-baseline-20261129
$Python = 'C:/ml/CuML-baseline-20261129/.venv/Scripts/python.exe'
$Data = 'C:/ml/CuML-baseline-20261129/dataset.parquet'
& $Python scripts/run_baseline.py --data $Data --output artifacts/preflight-new
& $Python -m pytest -q --allow-training
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_training_task.ps1 -Python $Python -Data $Data -Output artifacts/baseline-val-new -JobDir artifacts/jobs/baseline-val-new -TaskName CuML-CatBoost-Baseline-New -TaskType GPU
```

Сначала проверяйте `$LASTEXITCODE` preflight и тестов. Для нового прогона обязательны новые output/job-каталоги и имя задания: существующие отвергаются. `scripts/training_job.py` проверяет точный Python, сохраняет состояние и лог и вызывает CLI с `--train`. Прямой запуск CLI с `--train --task-type GPU` допустим только при отдельно обеспеченной устойчивости процесса.

`-ExecutionPolicy Bypass` действует только на этот процесс с проверенным локальным скриптом; постоянная политика Windows не меняется.

## Перенос без коммита

Передача текущей рабочей копии уже выполнена. Для последующих обновлений без коммита `scripts/package_baseline.py` включает незакоммиченные правки из белого списка:

```powershell
.\.venv\Scripts\python.exe scripts/package_baseline.py --output artifacts/CuML-baseline-ready-new.zip
scp artifacts/CuML-baseline-ready-new.zip cuml-laptop:CuML-baseline-ready-new.zip
scp artifacts/CuML-baseline-ready-new.sha256 cuml-laptop:CuML-baseline-ready-new.sha256
```

Сверьте SHA256 архива до распаковки; исходник данных передаётся отдельно и проверяется своим SHA256. Не копируйте `.venv`, `.git`, `.env`, ключи и рабочую папку сборщика; архив не содержит данные и веса. Не используйте `git archive HEAD`: незакоммиченных правок в нём нет. Не заменяйте файлы активного эксперимента: обновление кода и следующий прогон должны оставаться воспроизводимыми.

## CPU/GPU, время и аномалии

CPU остаётся default `baseline.json`; полный удалённый запуск явно использует `--task-type GPU`. GPU уже проверен smoke-прогоном. Добавление деревьев через `init_model` остаётся CPU. Не меняйте одновременно backend, данные и признаки при оценке эффекта EDA.

`baseline.json` задаёт:
- 1d и 1w; начальный train cutoff **2023-01-01**, в frozen он не сдвигается к началу выбранного подотрезка val; ещё неизвестные к cutoff ответы исключаются;
- val 2023–2024; frozen без Optuna; прогнозы `[start,end)` по observation_time; свеча с observation_time == end остаётся только контекстом для меток, не прогнозируется;
- base и base+eda;
- **keep и winsorized**, без удаления строк или реальных рыночных шоков;
- CEM при threshold 0.6 и confidence sizing, с одинаковой политикой для всех вариантов.

Завершённая передача Матвея из `notebooks/matvey/Поиск_аномалий (4).ipynb` (main `8fd06ca`) интегрирована в `src/anomalies.py`: robust MAD z-score, threshold 3.5, и IsolationForest, 300 деревьев, seed 0, contamination = доля robust-флагов train. Параметры детекторов оцениваются только на train. `AnomalyCleaner` для winsorized ограничивает 12 выбранных входных признаков отдельно по тикерам train-квантилями 0.005/0.995 и применяет сохранённые границы к val без переоценки. Исходные цены, цели и строки не меняются. Состояние cleaner сохраняется с моделью и автоматически применяется в `OnlineModel`. Числа исходного ноутбука Матвея относятся к старому датасету, а не к новому финальному прогону.

CEM — средняя прибыль закрытой ненулевой **виртуальной** позиции. Нулевые издержки означают gross paper-сценарий, не портфельную доходность: позиции перекрываются, общего капитального бюджета нет. Вместе нужны `n_trades`, `profit_per_entry_notional`, Brier/log-loss/ROC-AUC. Для реалистичного сценария используйте известные комиссии/проскальзывание в новом сопоставимом прогоне, не выдуманный тариф.

Test выполняется один раз после выбора на val: отдельный JSON, один набор признаков и метод аномалий, split=test, даты с 2025, `--allow-test`. Test не используется для подбора.

## Что сохранить для LMS

- `manifest.json`: хеш входа, конфигурация, признаки, версии и завершённость полного запуска;
- `comparison.json` и `report.md`: фактическое качество именно выбранного прогона;
- `anomalies_*.parquet`: флаги обоих методов и принадлежность начальному train;
- каталог каждого варианта: predictions/trades, metrics, slices, training_events и checkpoint с preprocessing;
- `state.json` и `training.log`: свидетельства удалённого задания;
- `notebooks/stepan/baseline_report.ipynb`: только отчёт, без fit и запуска pipeline.

Задайте `CUML_RESULTS_DIR` либо используйте `artifacts/baseline-val`. До завершения полного прогона notebook показывает отсутствие завершённых артефактов выбранного каталога. Подстановка smoke-каталога даёт smoke-метрики, не финальный отчёт.

## Границы интеграции

- Пересборка датасета, исходные парсеры и настройка SSH не изменены в этой работе; готовый исправленный файл используется явно.
- `run_full_eda()` Руслана не вызывается в pipeline: ARMA-order selection и RL используют полный переданный ряд; подключены только причинные циклические и технические признаки.
- Исторический самостоятельный эксперимент с удалением z-score/IsolationForest строк заменён передачей Матвея и сравнением keep/winsorized; удаления в текущем контракте нет.
- Торговля, внешние API, деплой, dashboard и live-сборщик не запускаются.
