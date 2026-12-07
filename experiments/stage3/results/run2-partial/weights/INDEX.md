# Представительные веса Stage3 (validation)

Отобраны победители горизонтов и по одному представителю каждого семейства.
Метрики и предсказания - в `../comparison.md`, сверка по `metrics.json` рядом.

- `winner-1d-logistic-l2` - logistic-l2 (1d/val, шард `linear5`)
- `winner-1w-catboost-no-decomp` - cb-no-causal-decomposition (1w/val, шард `gpu_core`)
- `family-catboost-1d` - catboost-current-default (1d/val, шард `gpu_core`)
- `family-graph-hybrid-1d` - frozen-graph-catboost-hybrid (1d/val, шард `graph`)
- `family-rp-gcn-weighted-1d` - rp-gcn-weighted (1d/val, шард `graph`)
- `family-arima-1w` - arima (1w/val, шард `stat`)
- `family-lightgbm-1w` - lightgbm (1w/val, шард `gpu_core`)
- `family-logistic-smooth-1w` - logistic-temporal-smooth (1w/val, шард `linear5`)
