#!/usr/bin/env python3
"""Audit every observed row of the label-free hourly master, without a trading calendar.

No expected-session coverage or corporate-event dates are inferred. JSON null means
unknown/unavailable, not zero. Run with --dataset-dir pointing to a collected dataset.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "DatasetLocal"
RETURN_COLUMNS = ("return_1h", "return_4h", "return_1d", "return_1w")
MACRO_VALUES = {
    "rgbi": ["rgbi_close", "rgbi_return_1h", "rgbi_return_1d"],
    "cny": ["cny_close", "cny_return_1h", "cny_return_1d"],
    "gold": ["gold_close", "gold_return_1h", "gold_return_1d"],
    "zcyc": ["ofz_yield_1y", "ofz_yield_2y", "ofz_yield_3y", "ofz_yield_5y", "ofz_yield_10y", "ofz_curve_slope_10y_1y", "ofz_slope_change_5d", "ofz_yield_1y_change_5d"],
    "key_rate": ["key_rate_pct"],
    "liquidity": ["liquidity_deficit_surplus_bln_rub"],
}


def _moscow_times(values):
    def convert(value):
        if pd.isna(value):
            return pd.NaT
        try:
            timestamp = pd.Timestamp(value)
            return timestamp.tz_localize("Europe/Moscow") if timestamp.tzinfo is None else timestamp.tz_convert("Europe/Moscow")
        except (TypeError, ValueError):
            return pd.NaT
    return pd.Series(pd.DatetimeIndex([convert(value) for value in values], tz="Europe/Moscow"), index=values.index)


def _numeric(frame, column):
    if column not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)


def _measurements(values):
    count = int(values.notna().sum())
    return {
        "observed_rows": count,
        "missing_rows": int(values.isna().sum()),
        "missing_pct": float(values.isna().mean() * 100) if len(values) else None,
        "min": float(values.min()) if count else None,
        "max": float(values.max()) if count else None,
        "mean": float(values.mean()) if count else None,
    }


def _returns(frame):
    result = {}
    for column in RETURN_COLUMNS:
        values = _numeric(frame, column)
        observed = values.dropna()
        result[column] = {
            "column_present": column in frame,
            **_measurements(values),
            "zero_pct_observed": float(observed.eq(0).mean() * 100) if len(observed) else None,
        }
    return result


def _coverage(frame):
    observed = frame["_begin"].dropna()
    return {
        "rows": len(frame),
        "observed_hours": int(observed.nunique()),
        "observed_dates": int(observed.dt.normalize().nunique()),
        "first_record": observed.min().isoformat() if len(observed) else None,
        "last_record": observed.max().isoformat() if len(observed) else None,
        "returns": _returns(frame),
    }


def _ohlcv_faults(frame):
    prices = ["open", "high", "low", "close"]
    present_prices = [column for column in prices if column in frame]
    numeric = {column: _numeric(frame, column) for column in prices + ["volume", "value"]}
    complete = pd.concat([numeric[column] for column in prices], axis=1).notna().all(axis=1)
    bounds = ((numeric["high"] < numeric["low"]) |
              (numeric["high"] < numeric["open"]) | (numeric["high"] < numeric["close"]) |
              (numeric["low"] > numeric["open"]) | (numeric["low"] > numeric["close"]))
    return {
        "missing_or_nonfinite_rows": {column: int(numeric[column].isna().sum()) if column in frame else None for column in numeric},
        "nonpositive_price_rows": int(pd.concat([numeric[column].le(0) for column in present_prices], axis=1).any(axis=1).sum()) if any(numeric[column].notna().any() for column in present_prices) else None,
        "price_bounds_rows": int((bounds & complete).sum()) if complete.any() else None,
        "price_bounds_checked_rows": int(complete.sum()),
        "negative_volume_rows": int(numeric["volume"].lt(0).sum()) if numeric["volume"].notna().any() else None,
        "negative_value_rows": int(numeric["value"].lt(0).sum()) if numeric["value"].notna().any() else None,
    }


def _macro(frame):
    suffixes = ("_available_from", "_age_hours", "_is_missing")
    prefixes = set(MACRO_VALUES)
    prefixes.update(column[:-len(suffix)] for column in frame for suffix in suffixes if column.endswith(suffix) and not column.startswith("fundamental"))
    observation_time = _moscow_times(frame["observation_time"]) if "observation_time" in frame else frame["_begin"] + pd.Timedelta(hours=1)
    result = {}
    for prefix in sorted(prefixes):
        columns = set(column for column in MACRO_VALUES.get(prefix, []) if column in frame)
        columns.update(column for column in frame if column.startswith(prefix + "_") and pd.api.types.is_numeric_dtype(frame[column]) and not any(column.endswith(suffix) for suffix in suffixes))
        available_column = prefix + "_available_from"
        age_column = prefix + "_age_hours"
        flag_column = prefix + "_is_missing"
        if not columns and not any(column in frame for column in (available_column, age_column, flag_column)):
            continue
        item = {"values": {column: _measurements(_numeric(frame, column)) for column in sorted(columns)}}
        if available_column in frame:
            available = _moscow_times(frame[available_column])
            age = (observation_time - available).dt.total_seconds() / 3600
            item["availability_unknown_rows"] = int(available.isna().sum())
            item["future_availability_rows"] = int(age.lt(0).sum())
            item["age_hours"] = _measurements(age)
        elif age_column in frame:
            age = _numeric(frame, age_column)
            item["age_hours"] = _measurements(age)
            item["future_availability_rows"] = int(age.lt(0).sum())
        else:
            item["age_hours"] = None
        if flag_column in frame:
            flags = frame[flag_column]
            known = flags.isin([True, False])
            item["missing_flag"] = {
                "true_rows": int((known & flags.eq(True)).sum()),
                "unknown_rows": int((~known).sum()),
                "true_pct_observed": float(flags[known].eq(True).mean() * 100) if known.any() else None,
            }
        else:
            item["missing_flag"] = None
        result[prefix] = item
    return result


def audit_frame(frame):
    """Return JSON-serializable coverage/quality facts; never deduplicate input rows."""
    missing = {"ticker", "begin"} - set(frame.columns)
    if missing:
        raise ValueError(f"Hourly master is missing required columns: {', '.join(sorted(missing))}")
    frame = frame.copy()
    frame["_begin"] = _moscow_times(frame["begin"])
    frame["_year"] = frame["_begin"].dt.year
    valid_keys = frame["ticker"].notna() & frame["_begin"].notna()
    keys = frame.loc[valid_keys, ["ticker", "_begin"]]
    result = {
        **_coverage(frame),
        "tickers": sorted(str(ticker) for ticker in frame.ticker.dropna().unique()),
        "ticker_count": int(frame.ticker.nunique()),
        "invalid_begin_rows": int(frame["_begin"].isna().sum()),
        "missing_ticker_rows": int(frame.ticker.isna().sum()),
        "duplicate_key_rows": int(keys.duplicated(keep=False).sum()),
        "duplicate_extra_rows": int(keys.duplicated().sum()),
        "ohlcv_faults": _ohlcv_faults(frame),
        "macro": _macro(frame),
        "coverage": [],
        "daily_coverage": [],
        "coverage_basis": "Observed Moscow candle begins only; no expected sessions, target resolution, or corporate-event dates inferred.",
    }
    for (ticker, year), group in frame.groupby(["ticker", "_year"], dropna=False, sort=True):
        result["coverage"].append({"ticker": str(ticker) if pd.notna(ticker) else None, "year": int(year) if pd.notna(year) else None, **_coverage(group)})
    frame["_date"] = frame["_begin"].dt.strftime("%Y-%m-%d")
    for date, group in frame.loc[frame["_date"].notna()].groupby("_date", sort=True):
        result["daily_coverage"].append({"date": date, "rows": len(group), "observed_hours": int(group["_begin"].nunique()), "ticker_count": int(group.ticker.nunique())})
    return result


def run_audit(dataset_dir=DEFAULT_DATASET_DIR):
    dataset_dir = Path(dataset_dir)
    master = dataset_dir / "feature_store_v2" / "moex_banks_v2_feature_store.parquet"
    result = audit_frame(pd.read_parquet(master))
    result["source"] = str(master.resolve())
    json_path = dataset_dir / "DATA_COVERAGE_AUDIT.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Observed hourly coverage and quality audit", "", result["coverage_basis"], "", f"Source: `{result['source']}`", f"Rows: {result['rows']:,}; tickers: {result['ticker_count']}; observed dates: {result['observed_dates']}; observed hour timestamps: {result['observed_hours']}.", f"First record: {result['first_record']}; last record: {result['last_record']}.", f"Duplicate-key rows: {result['duplicate_key_rows']} (extra rows: {result['duplicate_extra_rows']}).", "", "| Ticker | Year | Rows | Dates | Hours | First record | Last record |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for record in result["coverage"]:
        lines.append("| " + " | ".join(str(record[key]) if record[key] is not None else "unknown" for key in ("ticker", "year", "rows", "observed_dates", "observed_hours", "first_record", "last_record")) + " |")
    lines.extend(["", "## Quality details", "", "Full return missingness, OHLCV faults, macro freshness and daily coverage are in the accompanying JSON. Null denotes unknown, not zero.", "", "```json", json.dumps({key: result[key] for key in ("returns", "ohlcv_faults", "macro")}, ensure_ascii=False, indent=2, allow_nan=False), "```", ""])
    (dataset_dir / "DATA_COVERAGE_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Audited {result['rows']:,} observed rows; reports: {json_path}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    args = parser.parse_args(argv)
    run_audit(args.dataset_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
