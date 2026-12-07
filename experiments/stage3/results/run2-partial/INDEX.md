# run2-partial: измеренное сравнение моделей

- `final-report.md` / `final-summary.json` - победители по ROC-AUC на validation и топ-10 по горизонтам.
- `comparison.md` / `comparison.json` - сводная таблица 222 кейсов (метрики, CEM, число сделок, ошибки).

Это частичный прогон: завершены baseline, деревья/абляции и отбор признаков; статистические,
линейные, графовые модели, стат-признаки и HPO продолжаются. Полный отчёт по завершении заменит этот каталог.
- `replay-gpu-core.md` / `replay-gpu-core.json` - replay реального шарда gpu_core: 72 кейса, пересчёт метрик по сохранённым прогнозам, сверка с cohort.csv (complete_fixed_run=true).
- `diagnostics.md` / `diagnostics.json` - калибровка Platt/isotonic на train-фолдах, разнородное среднее, meta-label гейт, уверенность vs величина движения и дрейф валовой прибыли по месяцам.
