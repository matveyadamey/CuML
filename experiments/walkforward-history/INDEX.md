# Historical walk-forward evidence

Четыре original source `.py.txt` (не entrypoints) и четыре original aggregate JSON сохранены byte-exact; SHA256 и ограничения в [manifest.json](manifest.json).

- `walkforward_experiment.py.txt`, `results.json`: frozen один раз, refit/continue по 6/12 blocks; 5 cases/horizon, всего 10.
- `walkforward_auc.py.txt`, `results_auc.json`: шесть complexity candidates; историческое tolerance-правило не было реализовано.
- `walkforward_continue_optuna.py.txt`, `results_optuna_1d.json`, `results_optuna_1w.json`: recorded AP winners; полного trial ledger/SQLite нет.
- `runner.py.txt`: исторический runner, не использовать вместо текущего `scripts/training_job.py`.

- `weights/INDEX.md`, `weights/manifest.json`: 10 фактически сохранённых финальных CBM (compare frozen/refit-6/refit-12, AUC winners, Optuna winners) и восемь существующих sidecar JSON, скопированных byte-exact. В sidecar отсутствует состояние cleaner/preprocessing; у Optuna final CBM нет sidecar JSON. Финальные модели compare continue не были сохранены и намеренно не подменены начальными весами. Baseline weights — отдельные артефакты и сюда не включены.

CV содержит future-cleaner leakage и cleaned-fit/raw-predict mismatch. Optuna выбирал 6-block trajectory, а final строил 12-block. 6-block CV оценивает [2013,2023), 12-block [2012,2023): pooled scores не описывают одинаковую выборку. Val многократно использовался, не untouched. Original execution commit/env/data SHA/remote artifacts неизвестны; top-level team log после explicit history import относится только к импорту. Эти результаты не являются оценкой исправленного protocol.

