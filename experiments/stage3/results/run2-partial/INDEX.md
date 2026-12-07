# run2-partial: измеренное сравнение моделей

- `final-report.md` / `final-summary.json` - победители по ROC-AUC на validation и топ-10 по горизонтам.
- `comparison.md` / `comparison.json` - сводное фиксированное сравнение на 276 кейсах (метрики, CEM, число сделок, ошибки).

Это частичный прогон: завершены fixed-run baseline, деревья/абляции, отбор признаков, линейные, статистические и графовые модели. Лёгкий stat-feature прогон завершён отдельно (24/24 кейса, 8478/8478 внутренних подгонок, 0 сбоев); он не добавляется к 276 кейсам из-за возможного пересечения.
Это историческая partial-сводка. Текущий явно owner-approved [short finish](../short-finish/INDEX.md) завершён отдельно: search4 заморожен, использованы только завершённые trials; дополнительные HPO/temporal варианты и tree stage2 отложены, а не объявлены выполненными. Исторические таблицы ниже не подменяются новыми метриками.
- `replay-gpu-core.md` / `replay-gpu-core.json` - replay реального шарда gpu_core: 72 кейса, пересчёт метрик по сохранённым прогнозам, сверка с cohort.csv (complete_fixed_run=true).
- `diagnostics.md` / `diagnostics.json` - калибровка Platt/isotonic на train-фолдах, разнородное среднее, meta-label гейт, уверенность vs величина движения и дрейф валовой прибыли по месяцам.
- `diversity.md` / `diversity.json` - корреляции прогнозов, пересечение ошибок и стабильность рангов по половинам недель.

- `cem-comparison.md` / `cem-comparison.json` - CEM-vs-baseline replay for 16 saved validation cases across 1d/1w at 0+0, 5+5, and 10+10 bps per side; same-row checks, ROC-AUC, CEM deltas, trade counts, entry-notional ratios, and artifact hashes. This is a partial evidence report and does not alter prior comparison/final-summary results.
