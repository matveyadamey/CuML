# Stage3: итоги сравнения (sharded run2)

## 1d

Победитель по ROC-AUC (val): **catboost-current-default** — 0.5427
Δ к baseline: +0.0255
Валидированных кейсов: 28

| место | arm | ROC-AUC | AP | Brier |
|---:|---|---:|---:|---:|
| 1 | catboost-current-default | 0.5427 | 0.5131 | 0.2536 |
| 2 | frozen-graph-catboost-hybrid | 0.5395 | 0.5002 | 0.2585 |
| 3 | cb-mrmr128 | 0.5338 | 0.4858 | 0.2520 |
| 4 | cb-mrmr256 | 0.5337 | 0.4861 | 0.2581 |
| 5 | cb-winsorized | 0.5328 | 0.5045 | 0.2562 |
| 6 | cb-price-only | 0.5324 | 0.4931 | 0.2490 |
| 7 | cb-shap256 | 0.5301 | 0.4996 | 0.2608 |
| 8 | cb-no-causal-decomposition | 0.5299 | 0.5003 | 0.2557 |
| 9 | xgboost-additional | 0.5292 | 0.4980 | 0.2718 |
| 10 | rp-gcn-weighted | 0.5284 | 0.4959 | 0.2491 |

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
| rp | rp-gcn-weighted | 0.5284137602116435 |
| sarima | sarima | 0.4923599399048443 |
| sarimax | sarimax | 0.49442114403447934 |
| xgboost | xgboost-additional | 0.5292094901604505 |

## 1w

Победитель по ROC-AUC (val): **cb-no-causal-decomposition** — 0.5479
Δ к baseline: +0.0447
Валидированных кейсов: 25

| место | arm | ROC-AUC | AP | Brier |
|---:|---|---:|---:|---:|
| 1 | cb-no-causal-decomposition | 0.5479 | 0.5479 | 0.2742 |
| 2 | cb-shap128 | 0.5479 | 0.5562 | 0.2808 |
| 3 | catboost-current-default | 0.5445 | 0.5476 | 0.2706 |
| 4 | lightgbm | 0.5358 | 0.5398 | 0.2918 |
| 5 | cb-price-only | 0.5329 | 0.5216 | 0.2515 |
| 6 | cb-shap64 | 0.5320 | 0.5350 | 0.2876 |
| 7 | cb-price-peer | 0.5288 | 0.5275 | 0.2701 |
| 8 | arima | 0.5277 | 0.5081 | 0.2500 |
| 9 | cb-winsorized | 0.5268 | 0.5293 | 0.2800 |
| 10 | sarima | 0.5260 | 0.5065 | 0.2500 |

Лучший представитель по семействам:

| семейство | arm | ROC-AUC |
|---|---|---:|
| arima | arima | 0.527689852061858 |
| baseline | baseline-reference-current-protocol | 0.5031754535432758 |
| catboost | catboost-current-default | 0.5444952468817831 |
| cb | cb-no-causal-decomposition | 0.5478986205624747 |
| exponential | exponential-smoothing | 0.4949522422742637 |
| lightgbm | lightgbm | 0.5357778117304646 |
| sarima | sarima | 0.5259874703182109 |
| sarimax | sarimax | 0.4816205316037745 |
| xgboost | xgboost-additional | 0.5247064504457482 |
