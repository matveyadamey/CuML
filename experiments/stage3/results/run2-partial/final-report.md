# Stage3: итоги сравнения (sharded run2)

## 1d

Победитель по ROC-AUC (val): **logistic-l2** — 0.5500
Δ к baseline: +0.0328
Валидированных кейсов: 33

| место | arm | ROC-AUC | AP | Brier |
|---:|---|---:|---:|---:|
| 1 | logistic-l2 | 0.5500 | 0.5207 | 0.2501 |
| 2 | catboost-current-default | 0.5427 | 0.5131 | 0.2536 |
| 3 | frozen-graph-catboost-hybrid | 0.5395 | 0.5002 | 0.2585 |
| 4 | logistic-l1 | 0.5381 | 0.4969 | 0.3660 |
| 5 | logistic-temporal-smooth | 0.5372 | 0.5036 | 0.2478 |
| 6 | cb-mrmr128 | 0.5338 | 0.4858 | 0.2520 |
| 7 | cb-mrmr256 | 0.5337 | 0.4861 | 0.2581 |
| 8 | cb-winsorized | 0.5328 | 0.5045 | 0.2562 |
| 9 | cb-price-only | 0.5324 | 0.4931 | 0.2490 |
| 10 | cb-shap256 | 0.5301 | 0.4996 | 0.2608 |

Лучший представитель по семействам:

| семейство | arm | ROC-AUC |
|---|---|---:|
| arima | arima | 0.5185267072272081 |
| baseline | baseline-reference-current-protocol | 0.5172262155934688 |
| catboost | catboost-current-default | 0.5426859461034336 |
| cb | cb-mrmr128 | 0.5338397383119686 |
| exponential | exponential-smoothing | 0.4963255975559315 |
| frozen | frozen-graph-catboost-hybrid | 0.5395201409825678 |
| lightgbm | lightgbm | 0.5246192290202628 |
| logistic | logistic-l2 | 0.550048134415599 |
| rp | rp-gcn-weighted | 0.5284137602116435 |
| sarima | sarima | 0.4923599399048443 |
| sarimax | sarimax | 0.49442114403447934 |
| time | time-series-ridge | 0.46388160165441367 |
| xgboost | xgboost-additional | 0.5292094901604505 |

## 1w

Победитель по ROC-AUC (val): **cb-no-causal-decomposition** — 0.5479
Δ к baseline: +0.0447
Валидированных кейсов: 30

| место | arm | ROC-AUC | AP | Brier |
|---:|---|---:|---:|---:|
| 1 | cb-no-causal-decomposition | 0.5479 | 0.5479 | 0.2742 |
| 2 | cb-shap128 | 0.5479 | 0.5562 | 0.2808 |
| 3 | logistic-temporal-smooth | 0.5452 | 0.5406 | 0.2480 |
| 4 | catboost-current-default | 0.5445 | 0.5476 | 0.2706 |
| 5 | logistic-l2 | 0.5408 | 0.5376 | 0.2607 |
| 6 | lightgbm | 0.5358 | 0.5398 | 0.2918 |
| 7 | cb-price-only | 0.5329 | 0.5216 | 0.2515 |
| 8 | cb-shap64 | 0.5320 | 0.5350 | 0.2876 |
| 9 | cb-price-peer | 0.5288 | 0.5275 | 0.2701 |
| 10 | arima | 0.5277 | 0.5081 | 0.2500 |

Лучший представитель по семействам:

| семейство | arm | ROC-AUC |
|---|---|---:|
| arima | arima | 0.527689852061858 |
| baseline | baseline-reference-current-protocol | 0.5031754535432758 |
| catboost | catboost-current-default | 0.5444952468817831 |
| cb | cb-no-causal-decomposition | 0.5478986205624747 |
| exponential | exponential-smoothing | 0.4949522422742637 |
| lightgbm | lightgbm | 0.5357778117304646 |
| logistic | logistic-temporal-smooth | 0.5451666894330225 |
| sarima | sarima | 0.5259874703182109 |
| sarimax | sarimax | 0.4816205316037745 |
| time | time-series-ridge | 0.4566725663702398 |
| xgboost | xgboost-additional | 0.5247064504457482 |
