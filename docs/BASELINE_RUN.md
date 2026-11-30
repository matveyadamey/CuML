# Запуск baseline на удалённом ноутбуке

Обучение идёт на удалённом ноутбуке с GPU (`ssh cuml-laptop`). Локально достаточно preflight и `pytest`.

Результат последнего полного прогона на val (CatBoost, GPU, 29.11.2026) - в [`experiments/baseline-val`](../experiments/baseline-val/README.md).

## Перенос кода

Код на удалённой машине обновляется через git, туда попадает только закоммиченное:

```powershell
ssh cuml-laptop
Set-Location $Root
git pull
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Датасет в git не хранится и передаётся отдельно (`scp`); после копирования сверяется SHA-256, у текущего снимка он `72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534`.

## Запуск

```powershell
Set-Location $Root
$Python = "$Root/.venv/Scripts/python.exe"
$Data = "$Root/dataset.parquet"
& $Python scripts/run_baseline.py --data $Data --output artifacts/preflight
& $Python -m pytest -q
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_training_task.ps1 -Python $Python -Data $Data -Output artifacts/baseline-val -JobDir artifacts/jobs/baseline-val -TaskName $TaskName -TaskType GPU
```

Обучение запускается задачей планировщика Windows, поэтому переживает разрыв SSH. `scripts/training_job.py` проверяет интерпретатор, пишет `state.json` и `training.log` в `-JobDir` и вызывает `run_baseline.py --train`. Для каждого запуска нужны новые папки `-Output`, `-JobDir` и новое `-TaskName`: существующие не перезаписываются. `-ExecutionPolicy Bypass` действует только на этот процесс.

## Проверка и остановка

```powershell
Get-ScheduledTaskInfo -TaskName $TaskName
Get-Content artifacts/jobs/baseline-val/state.json
Get-Content artifacts/jobs/baseline-val/training.log -Tail 60
```

Запуск успешен, если в `state.json` `status=completed` и `exit_code=0`, а `manifest.json` результата помечен `completed`.

Остановить:

```powershell
Stop-ScheduledTask -TaskName $TaskName
$Job = Get-Content artifacts/jobs/baseline-val/state.json -Raw | ConvertFrom-Json
taskkill /PID $Job.child_pid /T /F
```

После остановки промежуточные артефакты результатом не считаются.

## Конфигурация

`baseline.json`:
- горизонты 1d и 1w, val 2023-2024, первое обучение на train до 2023-01-01;
- frozen: одна модель без дообучения на val;
- признаки `base` и `base+eda`, обработка аномалий `keep` и `winsorized`;
- CEM при пороге 0.6 и размере позиции по уверенности, одна политика для всех вариантов;
- CatBoost по умолчанию на CPU, полный удалённый запуск - с `--task-type GPU`; дообучение `append` всегда на CPU.

Test запускается один раз после выбора модели на val: отдельный конфиг с `split: "test"`, датами с 2025 года и флагом `--allow-test`.

## Что сохранять

- `manifest.json` - хеш входа, конфигурация, признаки, версии;
- `comparison.json`, `report.md` - качество вариантов;
- `anomalies_*.parquet` - флаги методов аномалий;
- папка каждого варианта - predictions, trades, metrics, slices, training_events и модель с границами обрезки;
- `state.json`, `training.log` - состояние задачи.

Ноутбук `notebooks/stepan/baseline_report.ipynb` читает результаты из `CUML_RESULTS_DIR` или `artifacts/baseline-val` и сам не обучает.
