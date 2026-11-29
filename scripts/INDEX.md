# Скрипты

- prepare_dataset.py - экспорт бинарных таргетов без обучения и изменения исходника.
- run_baseline.py - preflight по умолчанию; --train разрешён только на удалённом ноутбуке.
- package_baseline.py - исходный ZIP по белому списку, без данных/секретов/окружения.
- start_training_task.ps1 - устойчивый запуск через Windows Task Scheduler.
- training_job.py - изолированный Python, лог, PID, состояние и итоговый exit code задания.
- collect_runs.py - историческая сводка экспериментов из experiments/runs.
