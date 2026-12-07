# Saved-prediction CEM comparison (run2 partial)

This comparison replays the actual saved validation `predictions.csv` files in the remote run using the source `src.study_report.evaluate_predictions`; it does not fit or predict. The seven candidates are compared with the per-horizon `gpu_core/baseline-reference-current-protocol` using precisely matched eligible rows (row IDs and canonical UTC timestamps, target, entry/exit prices, and eligibility). No cohort intersection or silent row dropping was used. All candidates matched; 1d has 63,698 rows and 1w has 62,681.

CEM is cumulative profit divided by number of trades under the fixed independent-trade policy. Policy in every case: threshold 0.6, max_shares 100, confidence sizing, allow_short=true; costs are 0+0, 5+5, or 10+10 bps per side (commission+slippage). `Profit / entry notional` is shown as a raw ratio, not converted to a percentage. It is not a portfolio simulation or profitability claim. Delta is candidate CEM minus that horizon's baseline CEM for the same cost scenario; it is an absolute CEM-unit difference. All scenarios have trades in this replay, so CEM/deltas are defined.

The output JSON contains all-precision metrics, prediction and cohort SHA-256 hashes, row counts, policies, and search evidence. Hashes are per saved prediction file/cohort and are invariant across its cost scenarios.

## Horizon 1d

Baseline ROC-AUC: 0.517226; baseline CEM by scenario: 9.242779 / -8.301645 / -25.846069.

### 0 bps commission + 0 bps slippage per side

| Case | ROC-AUC | CEM | Baseline CEM | Δ CEM vs baseline | Trades | Profit / entry notional |
|---|---:|---:|---:|---:|---:|---:|
| baseline-reference-current-protocol | 0.517226 | 9.242779 | 9.242779 | 0.000000 | 31,486 | 0.001053 |
| linear5 / logistic-l2 | 0.550048 | 31.206837 | 9.242779 | +21.964058 | 16,543 | 0.004450 |
| gpu_core / catboost-current-default | 0.542686 | 20.850879 | 9.242779 | +11.608100 | 27,313 | 0.002256 |
| gpu_core / cb-no-causal-decomposition | 0.529860 | 14.924147 | 9.242779 | +5.681368 | 26,113 | 0.001559 |
| selectors / cb-shap128 | 0.522261 | 9.275107 | 9.242779 | +0.032328 | 32,535 | 0.000977 |
| statfeat-light / cb-stat-matched-without-forecast | 0.524989 | 9.490686 | 9.242779 | +0.247908 | 29,299 | 0.000993 |
| statfeat-light / cb-plus-arima | 0.532486 | 14.831276 | 9.242779 | +5.588497 | 28,974 | 0.001479 |
| statfeat-light / cb-plus-es | 0.532190 | 18.186988 | 9.242779 | +8.944209 | 30,178 | 0.001862 |

### 5 bps commission + 5 bps slippage per side

| Case | ROC-AUC | CEM | Baseline CEM | Δ CEM vs baseline | Trades | Profit / entry notional |
|---|---:|---:|---:|---:|---:|---:|
| baseline-reference-current-protocol | 0.517226 | -8.301645 | -8.301645 | 0.000000 | 31,486 | -0.000946 |
| linear5 / logistic-l2 | 0.550048 | 17.186385 | -8.301645 | +25.488030 | 16,543 | 0.002451 |
| gpu_core / catboost-current-default | 0.542686 | 2.379079 | -8.301645 | +10.680725 | 27,313 | 0.000257 |
| gpu_core / cb-no-causal-decomposition | 0.529860 | -4.213098 | -8.301645 | +4.088548 | 26,113 | -0.000440 |
| selectors / cb-shap128 | 0.522261 | -9.692246 | -8.301645 | -1.390600 | 32,535 | -0.001021 |
| statfeat-light / cb-stat-matched-without-forecast | 0.524989 | -9.612155 | -8.301645 | -1.310510 | 29,299 | -0.001006 |
| statfeat-light / cb-plus-arima | 0.532486 | -5.205357 | -8.301645 | +3.096288 | 28,974 | -0.000519 |
| statfeat-light / cb-plus-es | 0.532190 | -1.329612 | -8.301645 | +6.972034 | 30,178 | -0.000136 |

### 10 bps commission + 10 bps slippage per side

| Case | ROC-AUC | CEM | Baseline CEM | Δ CEM vs baseline | Trades | Profit / entry notional |
|---|---:|---:|---:|---:|---:|---:|
| baseline-reference-current-protocol | 0.517226 | -25.846069 | -25.846069 | 0.000000 | 31,486 | -0.002944 |
| linear5 / logistic-l2 | 0.550048 | 3.165932 | -25.846069 | +29.012002 | 16,543 | 0.000451 |
| gpu_core / catboost-current-default | 0.542686 | -16.092720 | -25.846069 | +9.753349 | 27,313 | -0.001741 |
| gpu_core / cb-no-causal-decomposition | 0.529860 | -23.350342 | -25.846069 | +2.495727 | 26,113 | -0.002439 |
| selectors / cb-shap128 | 0.522261 | -28.659598 | -25.846069 | -2.813529 | 32,535 | -0.003020 |
| statfeat-light / cb-stat-matched-without-forecast | 0.524989 | -28.714997 | -25.846069 | -2.868927 | 29,299 | -0.003005 |
| statfeat-light / cb-plus-arima | 0.532486 | -25.241990 | -25.846069 | +0.604080 | 28,974 | -0.002518 |
| statfeat-light / cb-plus-es | 0.532190 | -20.846211 | -25.846069 | +4.999858 | 30,178 | -0.002135 |

## Horizon 1w

Baseline ROC-AUC: 0.503175; baseline CEM by scenario: 92.353169 / 73.779377 / 55.205585.

### 0 bps commission + 0 bps slippage per side

| Case | ROC-AUC | CEM | Baseline CEM | Δ CEM vs baseline | Trades | Profit / entry notional |
|---|---:|---:|---:|---:|---:|---:|
| baseline-reference-current-protocol | 0.503175 | 92.353169 | 92.353169 | 0.000000 | 33,753 | 0.009922 |
| linear5 / logistic-l2 | 0.540785 | 84.741643 | 92.353169 | -7.611526 | 34,105 | 0.010261 |
| gpu_core / catboost-current-default | 0.544495 | 134.959171 | 92.353169 | +42.606002 | 36,722 | 0.011680 |
| gpu_core / cb-no-causal-decomposition | 0.547899 | 118.031177 | 92.353169 | +25.678007 | 40,690 | 0.009905 |
| selectors / cb-shap128 | 0.547867 | 119.977836 | 92.353169 | +27.624666 | 42,664 | 0.009913 |
| statfeat-light / cb-stat-matched-without-forecast | 0.517928 | 99.995783 | 92.353169 | +7.642614 | 43,874 | 0.008528 |
| statfeat-light / cb-plus-arima | 0.538974 | 130.818531 | 92.353169 | +38.465362 | 42,147 | 0.010514 |
| statfeat-light / cb-plus-es | 0.533252 | 98.132200 | 92.353169 | +5.779030 | 43,818 | 0.008296 |

### 5 bps commission + 5 bps slippage per side

| Case | ROC-AUC | CEM | Baseline CEM | Δ CEM vs baseline | Trades | Profit / entry notional |
|---|---:|---:|---:|---:|---:|---:|
| baseline-reference-current-protocol | 0.503175 | 73.779377 | 73.779377 | 0.000000 | 33,753 | 0.007926 |
| linear5 / logistic-l2 | 0.540785 | 68.241654 | 73.779377 | -5.537724 | 34,105 | 0.008263 |
| gpu_core / catboost-current-default | 0.544495 | 111.931957 | 73.779377 | +38.152580 | 36,722 | 0.009687 |
| gpu_core / cb-no-causal-decomposition | 0.547899 | 94.274648 | 73.779377 | +20.495271 | 40,690 | 0.007912 |
| selectors / cb-shap128 | 0.547867 | 95.817582 | 73.779377 | +22.038205 | 42,664 | 0.007917 |
| statfeat-light / cb-stat-matched-without-forecast | 0.517928 | 76.586697 | 73.779377 | +2.807320 | 43,874 | 0.006531 |
| statfeat-light / cb-plus-arima | 0.538974 | 106.014023 | 73.779377 | +32.234646 | 42,147 | 0.008521 |
| statfeat-light / cb-plus-es | 0.533252 | 74.525532 | 73.779377 | +0.746155 | 43,818 | 0.006300 |

### 10 bps commission + 10 bps slippage per side

| Case | ROC-AUC | CEM | Baseline CEM | Δ CEM vs baseline | Trades | Profit / entry notional |
|---|---:|---:|---:|---:|---:|---:|
| baseline-reference-current-protocol | 0.503175 | 55.205585 | 55.205585 | 0.000000 | 33,753 | 0.005931 |
| linear5 / logistic-l2 | 0.540785 | 51.741664 | 55.205585 | -3.463921 | 34,105 | 0.006265 |
| gpu_core / catboost-current-default | 0.544495 | 88.904743 | 55.205585 | +33.699158 | 36,722 | 0.007694 |
| gpu_core / cb-no-causal-decomposition | 0.547899 | 70.518119 | 55.205585 | +15.312534 | 40,690 | 0.005918 |
| selectors / cb-shap128 | 0.547867 | 71.657329 | 55.205585 | +16.451744 | 42,664 | 0.005921 |
| statfeat-light / cb-stat-matched-without-forecast | 0.517928 | 53.177612 | 55.205585 | -2.027973 | 43,874 | 0.004535 |
| statfeat-light / cb-plus-arima | 0.538974 | 81.209515 | 55.205585 | +26.003930 | 42,147 | 0.006527 |
| statfeat-light / cb-plus-es | 0.533252 | 50.918865 | 55.205585 | -4.286720 | 43,818 | 0.004305 |

## Stat-feature arms vs their matched no-forecast comparator

These deltas are a separate comparison against `cb-stat-matched-without-forecast`, not the global baseline. Values below are Δ CEM (ARIMA / ES) for 0+0, 5+5, then 10+10 bps per side:

| Horizon | 0+0 bps | 5+5 bps | 10+10 bps |
|---|---:|---:|---:|
| 1d ARIMA | +5.340589 | +4.406798 | +3.473007 |
| 1d ES | +8.696302 | +8.282543 | +7.868785 |
| 1w ARIMA | +30.822748 | +29.427326 | +28.031903 |
| 1w ES | -1.863583 | -2.061165 | -2.258747 |

## Findings and boundaries

- Daily Logistic L2 has the highest AUC in this subset (0.550048) and improves CEM over baseline at all costs: +21.964058 / +25.488030 / +29.012002; the corresponding observed CEMs are 31.206837 / 17.186385 / 3.165932.
- Weekly ranking is not the same by metric. `cb-no-causal-decomposition` has the highest ROC-AUC (0.547899), but current-default CatBoost has higher CEM: 134.959171 vs 118.031177 gross and 111.931957 vs 94.274648 at 5+5 bps. Thus highest AUC is not the highest observed CEM here.
- Weekly SHAP128 is close to the AUC leader (0.547867) and gives CEM 119.977836 gross / 95.817582 at 5+5 bps. Stat-feature ARIMA also gives sizable measured CEM gains versus both the global baseline and its matched no-forecast comparator; ES is stronger on daily, but weekly ES is lower than the comparator at all costs.
- The existing Platt Brier result is probability-quality evidence only. No recalibrated saved predictions/CEM were measured here; this report makes no calibration-as-trading-improvement claim.
- Not every better-than-baseline weekly CEM means higher `profit_per_entry_notional`, and neither metric establishes a portfolio result. Values describe this fixed validation cohort and independent-trade formula only.
- These are partial Stage3 evidence and do not close the full agreed Stage3 scope. This does not amend prior comparison/final-summary figures.

## Search snapshot status (informational)

Counts are ledger payload trial statuses (not stale parent lifecycle fields). Latest trial lifecycle artifact timestamps are UTC.

| Search | Ledger payload rows | Completed | Failed | Running | Latest trial lifecycle artifact (UTC) |
|---|---:|---:|---:|---:|---|
| search4-s_linear-1d | 18 | 15 | 2 | 1 | 2026-12-07 14:30:31.819 |
| search4-s_linear-1w | 11 | 9 | 1 | 1 | 2026-12-07 14:14:38.253 |

Failure payloads identify one failure mode: `ConvergenceWarning: Maximum number of iteration reached before convergence. Consider increasing max_iter to improve the fit.` The failed daily trials are `1d/logistic-regularized-sgd` trial 1 and trial 10, both at `fold1`; the failed weekly trial is `1w/logistic-regularized-sgd` trial 1 at `fold2`. These are failed fits, not evidence of convergence. No retries or process changes were made.

The old `search3-s_linear` is interrupted (20 fits started, 19 completed, 1 interrupted); `search3-s_trees` completed stage 1 (360/360 fits, zero failures), produced `selected.json`, and did not execute stage 2. No search processes were changed.

Hashes and exact replay provenance are recorded in `cem-comparison.json`. No saved predictions were rewritten.