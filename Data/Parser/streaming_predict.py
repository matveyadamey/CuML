#!/usr/bin/env python3
"""Offline replay of the existing two-horizon Ridge/LightGBM example.

Reads explicitly supplied externally labeled train/val/test Parquets. The assumed
label definitions are next trading-day close (1d) and end of next calendar week
(1w); this script neither constructs nor verifies those definitions. It does not
collect candles, recompute hourly features, run an online service, or calibrate
probabilities. All predictions use historical feature rows supplied by the user.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_expert_baseline_experiments import (
    FEATURES_B, FEATURES_C, HORIZONS, load_labeled_split, training_medians,
)

FEATURES_1D = FEATURES_B
FEATURES_1W = FEATURES_C


def load_data(labeled_dir):
    """Validate offline inputs before optional ML imports or model construction."""
    splits = {}
    for split in ("train", "val", "test"):
        frame = load_labeled_split(labeled_dir, split, require_usable_targets=split == "train")
        missing = [column for column in ("begin", "close") if column not in frame]
        if missing:
            raise ValueError(f"{split}: missing replay columns: {', '.join(missing)}")
        frame["begin"] = pd.to_datetime(frame["begin"], errors="coerce")
        if frame["begin"].isna().any():
            raise ValueError(f"{split}: begin must contain valid historical candle timestamps.")
        prices = pd.to_numeric(frame["close"], errors="coerce")
        if (prices.isna() | ~np.isfinite(prices) | prices.le(0)).any():
            raise ValueError(f"{split}: close must contain finite positive historical prices.")
        frame["close"] = prices
        splits[split] = frame
    training_medians(splits["train"])
    return splits


class StreamingEngine:
    """Historical replay example; the legacy class name does not imply live input."""

    def __init__(self, labeled_dir):
        splits = load_data(labeled_dir)
        self.train_df = splits["train"]
        self.val_df = splits["val"]
        self.test_df = splits["test"]
        self._fit_models()

    def _fit_models(self):
        try:
            from sklearn.linear_model import Ridge
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            import lightgbm as lgb
        except ImportError as exc:
            raise RuntimeError("Offline fitting requires optional scikit-learn and lightgbm packages; use --validate-only to check labeled inputs without them.") from exc
        print(f"Fitting offline example models on {len(self.train_df):,} externally labeled bank rows...", flush=True)
        tr = self.train_df.copy()
        self.medians = training_medians(tr)
        tr[FEATURES_1W] = tr[FEATURES_1W].fillna(self.medians)
        for horizon, features in (("1d", FEATURES_1D), ("1w", FEATURES_1W)):
            labeled = tr[tr[f"target_return_{horizon}"].notna() & tr[f"target_dir_{horizon}"].notna()]
            values = labeled[features].values
            regressor = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=100.0))])
            regressor.fit(values, labeled[f"target_return_{horizon}"].values)
            classifier = lgb.LGBMClassifier(
                n_estimators=100, learning_rate=0.03, max_depth=4, num_leaves=15,
                subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1,
            )
            classifier.fit(values, labeled[f"target_dir_{horizon}"].values)
            setattr(self, f"reg_{horizon}", regressor)
            setattr(self, f"clf_{horizon}", classifier)
        print("Offline models fitted. Probabilities are raw and uncalibrated.")

    def predict_latest(self, ticker="SBER"):
        """Predict on the latest historical test row (validation fallback), not a feed."""
        split = "test"
        sub = self.test_df[self.test_df["ticker"] == ticker].sort_values("begin")
        if sub.empty:
            split = "val"
            sub = self.val_df[self.val_df["ticker"] == ticker].sort_values("begin")
        if sub.empty:
            print(f"No historical bank rows for ticker {ticker}")
            return None
        row = sub.iloc[-1]
        current_price = float(row["close"])
        result = {
            "mode": "offline_historical_replay",
            "ticker": ticker,
            "sec_name": str(row.get("sec_name", ticker)),
            "split": split,
            "begin": row["begin"].isoformat(),
            "observed_close": current_price,
            "probabilities_calibrated": False,
            "horizons": {},
        }
        for horizon, features in (("1d", FEATURES_1D), ("1w", FEATURES_1W)):
            vector = row[features].fillna(self.medians).to_numpy(dtype=float).reshape(1, -1)
            predicted_return = float(getattr(self, f"reg_{horizon}").predict(vector)[0])
            up_probability = float(getattr(self, f"clf_{horizon}").predict_proba(vector)[0, 1])
            raw_max_probability = max(up_probability, 1 - up_probability)
            # Original thresholds retained solely as an unvalidated display heuristic.
            heuristic = "neutral" if raw_max_probability < .54 else "moderate" if raw_max_probability < .62 else "strong"
            result["horizons"][horizon] = {
                "assumed_external_label": "next trading-day close" if horizon == "1d" else "end of next calendar week",
                "predicted_return": predicted_return,
                "predicted_price": current_price * (1 + predicted_return),
                "direction": "UP" if up_probability >= .5 else "DOWN",
                "raw_up_probability": up_probability,
                "raw_max_class_probability": raw_max_probability,
                "unvalidated_probability_band": heuristic,
            }
        # Context values are snapshots, not computed feature attributions.
        context_columns = ("peer_banks_return_1h", "peer_relative_lag_1h", "tod_volume_ratio", "ofz_curve_slope_10y_1y", "key_rate_pct")
        result["observed_feature_snapshot"] = {column: float(row[column]) if pd.notna(row[column]) else None for column in context_columns}
        print(f"\nOFFLINE HISTORICAL REPLAY: {ticker} at {result['begin']} ({split})")
        print(f"Observed close: {current_price:.2f}; raw probabilities are not calibrated confidence.")
        for horizon, prediction in result["horizons"].items():
            print(f"{horizon} ({prediction['assumed_external_label']} assumption): price {prediction['predicted_price']:.2f}, return {prediction['predicted_return']:+.2%}, {prediction['direction']}, raw P(up) {prediction['raw_up_probability']:.2%}")
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled-dir", type=Path, required=True, help="Explicit directory of externally labeled train/val/test.parquet files.")
    parser.add_argument("--output-dir", type=Path, help="Default: LABELED_DIR/offline_replay_results")
    parser.add_argument("--tickers", nargs="+", help="Bank tickers to replay; default: all banks observed in the supplied test/validation data.")
    parser.add_argument("--validate-only", action="store_true", help="Validate labels/features without importing ML packages or fitting models.")
    args = parser.parse_args(argv)
    if args.validate_only:
        splits = load_data(args.labeled_dir)
        print("Validated offline labeled bank rows: " + ", ".join(f"{split}={len(frame):,}" for split, frame in splits.items()))
        return 0
    engine = StreamingEngine(args.labeled_dir)
    tickers = args.tickers or sorted(set(engine.test_df.ticker.dropna()) | set(engine.val_df.ticker.dropna()))
    results = [prediction for ticker in tickers if (prediction := engine.predict_latest(ticker)) is not None]
    output_dir = args.output_dir or args.labeled_dir / "offline_replay_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "historical_predictions.json"
    path.write_text(json.dumps({"labeled_dir": str(args.labeled_dir.resolve()), "predictions": results}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved offline historical predictions to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
