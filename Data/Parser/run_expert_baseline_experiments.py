#!/usr/bin/env python3
"""Offline Ridge/LightGBM ablation example using externally labeled Parquets.

This example assumes externally prepared 1d = next trading-day close and
1w = end of next calendar week labels. Their construction is NOT verified or
performed here. The collected label-free hourly dataset is not training input.
Classifier probabilities are raw, not calibrated or production-certified.
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

HORIZONS = ("1d", "1w")
INDEX_TICKERS = {"IMOEX", "MOEXFN"}

# Feature Sets definition
FEATURES_A = [
    "return_1h", "return_4h", "return_1d", "return_1w",
    "rsi_14", "natr_14", "dist_sma_20", "dist_sma_50",
    "bollinger_pct_b", "volume_ratio_20", "feat_tech_trend_strength"
]

FEATURES_B = FEATURES_A + [
    "peer_banks_return_1h", "peer_banks_return_4h", "peer_relative_lag_1h",
    "peer_count_active", "tod_volume_ratio", "return_from_day_open",
    "opening_gap", "hour"
]

FEATURES_C = FEATURES_B + [
    "ofz_yield_1y", "ofz_yield_10y", "ofz_curve_slope_10y_1y",
    "ofz_slope_change_5d", "ofz_yield_1y_change_5d", "key_rate_pct"
]

def bank_rows(frame):
    """Exclude market-index context rows, retaining all bank instruments."""
    if "ticker" not in frame:
        raise ValueError("Labeled data must include ticker to distinguish banks from index context.")
    mask = ~frame["ticker"].isin(INDEX_TICKERS)
    if "share_class" in frame:
        mask &= ~frame["share_class"].eq("INDEX").fillna(False)
    if "issuer" in frame:
        mask &= ~frame["issuer"].eq("INDEX").fillna(False)
    return frame.loc[mask].copy()


def validate_labeled_frame(frame, split, horizons=HORIZONS, require_usable_targets=True):
    """Validate externally supplied targets before importing optional ML packages."""
    required = [f"target_{kind}_{horizon}" for horizon in horizons for kind in ("return", "dir")]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(
            f"{split}: missing externally supplied target columns: {', '.join(missing)}. "
            "Use --labeled-dir with separately labeled train/val/test Parquets; "
            "the collected hourly feature store is intentionally label-free. No labels are generated here."
        )
    frame = bank_rows(frame)
    if frame.empty:
        raise ValueError(f"{split}: no bank rows remain after excluding index context.")
    for column in required:
        converted = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & (converted.isna() | ~np.isfinite(converted))
        if invalid.any():
            raise ValueError(f"{split}: {column} must contain finite numeric labels or missing values.")
        if column.startswith("target_dir_") and not converted.dropna().isin([0, 1]).all():
            raise ValueError(f"{split}: {column} must contain binary 0/1 labels.")
        frame[column] = converted
    for horizon in horizons:
        usable = frame[f"target_return_{horizon}"].notna() & frame[f"target_dir_{horizon}"].notna()
        if require_usable_targets and not usable.any():
            raise ValueError(f"{split}: no usable externally labeled bank rows for horizon {horizon}.")
        if split == "train" and require_usable_targets and frame.loc[usable, f"target_dir_{horizon}"].nunique() < 2:
            raise ValueError(f"{split}: target_dir_{horizon} needs both 0 and 1 classes for this classifier example.")
    return frame


def validate_features(frame, split, features=FEATURES_C):
    missing = [column for column in features if column not in frame]
    if missing:
        raise ValueError(f"{split}: missing model-example features: {', '.join(missing)}")
    for column in features:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if (frame[column].notna() & (converted.isna() | ~np.isfinite(converted))).any():
            raise ValueError(f"{split}: feature {column} contains nonnumeric or nonfinite values.")
        frame[column] = converted
    return frame


def load_labeled_split(labeled_dir, split, require_usable_targets=True):
    if labeled_dir is None:
        raise ValueError("An explicit --labeled-dir containing externally labeled Parquets is required.")
    path = Path(labeled_dir) / f"{split}.parquet"
    if not path.is_file():
        raise ValueError(f"Externally labeled split does not exist: {path}")
    frame = validate_labeled_frame(pd.read_parquet(path), split, require_usable_targets=require_usable_targets)
    return validate_features(frame, split)


def training_medians(frame, features=FEATURES_C):
    medians = frame[list(features)].median()
    missing = medians.index[medians.isna()].tolist()
    if missing:
        raise ValueError(f"Training features have no observed values for median imputation: {', '.join(missing)}")
    return medians


def load_data(labeled_dir):
    """Read explicit offline splits; impute features only using training medians."""
    train_df = load_labeled_split(labeled_dir, "train")
    val_df = load_labeled_split(labeled_dir, "val")
    medians = training_medians(train_df)
    train_df[FEATURES_C] = train_df[FEATURES_C].fillna(medians)
    val_df[FEATURES_C] = val_df[FEATURES_C].fillna(medians)
    print(f"Offline train: {len(train_df):,} bank rows | validation: {len(val_df):,} bank rows", flush=True)
    return train_df, val_df

def run_experiment_for_horizon(horizon="1d", train_df=None, val_df=None):
    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported example horizon: {horizon}")
    train_df = validate_labeled_frame(train_df, "train", (horizon,))
    val_df = validate_labeled_frame(val_df, "val", (horizon,))
    validate_features(train_df, "train")
    validate_features(val_df, "val")
    try:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, brier_score_loss, log_loss
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError("Offline fitting requires optional scikit-learn and lightgbm packages; use --validate-only to check labeled inputs without them.") from exc
    print("\n" + "=" * 75)
    print(f"OFFLINE EXAMPLE: {horizon.upper()} externally supplied labels (assumed {'next trading-day close' if horizon == '1d' else 'end of next calendar week'})")
    print("=" * 75, flush=True)
    target_ret_col = f"target_return_{horizon}"
    target_dir_col = f"target_dir_{horizon}"

    # Filter out any rows where target is NaN or invalid
    tr = train_df[train_df[target_ret_col].notna() & train_df[target_dir_col].notna()].copy()
    va = val_df[val_df[target_ret_col].notna() & val_df[target_dir_col].notna()].copy()

    y_train_ret = tr[target_ret_col].values
    y_val_ret = va[target_ret_col].values
    y_train_dir = tr[target_dir_col].values
    y_val_dir = va[target_dir_col].values

    # 1. Zero-Return Benchmark (predict return = 0)
    zero_pred = np.zeros_like(y_val_ret)
    zero_mae_bps = mean_absolute_error(y_val_ret, zero_pred) * 10000
    zero_rmse_bps = np.sqrt(mean_squared_error(y_val_ret, zero_pred)) * 10000

    # 2. Base-Rate Benchmark (predict constant train mean probability)
    base_prob = np.mean(y_train_dir)
    base_preds_prob = np.full_like(y_val_dir, base_prob, dtype=float)
    base_preds_dir = np.full_like(y_val_dir, 1.0 if base_prob > 0.5 else 0.0)
    base_acc = accuracy_score(y_val_dir, base_preds_dir) * 100
    base_brier = brier_score_loss(y_val_dir, base_preds_prob)
    base_logloss = log_loss(y_val_dir, base_preds_prob, labels=[0, 1])
    base_conf = max(base_prob, 1 - base_prob) * 100

    results = []
    results.append({
        "Model": "0. Benchmark (Zero / Base-Rate)",
        "Features": "None (r=0, p=base)",
        "MAE (bps)": round(zero_mae_bps, 1),
        "MAE Gain (%)": 0.0,
        "RMSE (bps)": round(zero_rmse_bps, 1),
        "Accuracy (%)": round(base_acc, 2),
        "Brier Score": round(base_brier, 4),
        "Log Loss": round(base_logloss, 4),
        "Mean raw max probability (%)": round(base_conf, 1)
    })

    feature_sets = [
        ("Model A (Price & Tech Indicators)", FEATURES_A),
        ("Model B (+ Cross-Bank & TOD Volume)", FEATURES_B),
        ("Model C (+ OFZ Yield Curve & Macro)", FEATURES_C)
    ]

    for model_name, feat_list in feature_sets:
        X_train = tr[feat_list].values
        X_val = va[feat_list].values

        # A. Regression (Ridge)
        reg = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=100.0))])
        reg.fit(X_train, y_train_ret)
        pred_ret = reg.predict(X_val)

        mae_bps = mean_absolute_error(y_val_ret, pred_ret) * 10000
        rmse_bps = np.sqrt(mean_squared_error(y_val_ret, pred_ret)) * 10000
        mae_gain = ((zero_mae_bps - mae_bps) / zero_mae_bps) * 100 if zero_mae_bps else np.nan

        # B. Classification (raw, uncalibrated LightGBM probabilities)
        clf = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=-1
        )
        clf.fit(X_train, y_train_dir)
        pred_prob = clf.predict_proba(X_val)[:, 1]
        pred_dir = (pred_prob > 0.5).astype(float)

        acc = accuracy_score(y_val_dir, pred_dir) * 100
        brier = brier_score_loss(y_val_dir, pred_prob)
        ll = log_loss(y_val_dir, pred_prob, labels=[0, 1])
        # Raw max-class probability is not calibrated confidence.
        conf = np.maximum(pred_prob, 1.0 - pred_prob) * 100
        mean_conf = np.mean(conf)

        results.append({
            "Model": model_name,
            "Features": f"{len(feat_list)} features",
            "MAE (bps)": round(mae_bps, 1),
            "MAE Gain (%)": round(mae_gain, 2),
            "RMSE (bps)": round(rmse_bps, 1),
            "Accuracy (%)": round(acc, 2),
            "Brier Score": round(brier, 4),
            "Log Loss": round(ll, 4),
            "Mean raw max probability (%)": round(mean_conf, 1)
        })

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    return res_df

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled-dir", type=Path, required=True, help="Explicit directory of externally labeled train.parquet and val.parquet.")
    parser.add_argument("--output-dir", type=Path, help="Default: LABELED_DIR/offline_baseline_results")
    parser.add_argument("--validate-only", action="store_true", help="Validate labels/features without importing ML packages or fitting models.")
    args = parser.parse_args(argv)
    train_df, val_df = load_data(args.labeled_dir)
    if args.validate_only:
        return 0
    results = {horizon: run_experiment_for_horizon(horizon, train_df, val_df) for horizon in HORIZONS}
    output_dir = args.output_dir or args.labeled_dir / "offline_baseline_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Offline externally labeled ablation example", "",
        f"Input directory: `{args.labeled_dir.resolve()}`.",
        f"Train bank rows: {len(train_df):,}; validation bank rows: {len(val_df):,}.",
        "Assumptions: 1d labels represent next trading-day close; 1w labels represent end of next calendar week. Label provenance and horizons must be checked by the data supplier.",
        "Raw classifier probabilities are not calibrated confidence. This is not an online collection or production model.", "",
    ]
    for horizon, result in results.items():
        result.to_csv(output_dir / f"{horizon}_metrics.csv", index=False)
        lines.extend([f"## {horizon}", "", "```text", result.to_string(index=False), "```", ""])
    out_path = output_dir / "EXPERT_ABLATION_EXPERIMENT_RESULTS.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved offline experimental report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
