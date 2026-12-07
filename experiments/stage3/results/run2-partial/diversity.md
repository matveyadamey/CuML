# Stage3: разнообразие моделей на val

Корреляция вероятностей, пересечение ошибок (Jaccard) и смена рангов на нечётных/чётных неделях.

## 1d (63698 строк)

Наименее связанные пары: logistic-l2|arima (-0.035); frozen-graph-catboost-hybrid|arima (-0.032); arima|logistic-temporal-smooth (-0.013).

Наименьшее пересечение ошибок: logistic-l2|arima (0.355); lightgbm|arima (0.450); catboost-current-default|arima (0.451).

Смена рангов между половинами недель: logistic-l2: [0, 1]; catboost-current-default: [1, 0]; frozen-graph-catboost-hybrid: [2, 3]; lightgbm: [5, 4]; arima: [4, 5]; logistic-temporal-smooth: [3, 2].

## 1w (62681 строк)

Наименее связанные пары: catboost-current-default|arima (-0.136); cb-no-causal-decomposition|arima (-0.129); arima|lightgbm (-0.128).

Наименьшее пересечение ошибок: arima|lightgbm (0.336); logistic-temporal-smooth|lightgbm (0.382); cb-no-causal-decomposition|logistic-temporal-smooth (0.420).

Смена рангов между половинами недель: cb-no-causal-decomposition: [2, 1]; catboost-current-default: [1, 2]; logistic-temporal-smooth: [3, 0]; arima: [4, 3]; lightgbm: [0, 4].
