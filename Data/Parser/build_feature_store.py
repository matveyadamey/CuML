#!/usr/bin/env python3
"""Build a complete, label-free hourly price/context dataset.

All timestamps are naive Moscow time. An hourly observation is usable after
begin + one hour; MOEX `end` is the last trade, not a known candle-close time.
The same pure feature calculation serves historical builds and source updates.
"""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from build_moex_banks_dataset import calculate_ml_features
from dataset_io import atomic_json, atomic_parquet, closed_candles, normalize_msk
if __package__:
    from .key_rate_availability import correct_key_rate_prefix
else:
    from key_rate_availability import correct_key_rate_prefix

DATASET_DIR = Path(__file__).resolve().parents[1] / "DatasetLocal"
MACRO_DIR = DATASET_DIR / "macro"
FS_V2_DIR = DATASET_DIR / "feature_store_v2"
LINEAGE = json.loads(Path(__file__).with_name("instrument_lineage.json").read_text(encoding="utf-8"))

INSTRUMENT_METADATA = {
    "SBER": ("SBER", "COMMON"), "SBERP": ("SBER", "PREFERRED"),
    "VTBR": ("VTBR", "COMMON"), "T": ("TCS", "COMMON"),
    "BSPB": ("BSPB", "COMMON"), "BSPBP": ("BSPB", "PREFERRED"),
    "CBOM": ("CBOM", "COMMON"), "SVCB": ("SVCB", "COMMON"),
    "USBN": ("USBN", "COMMON"), "ROSB": ("ROSB", "COMMON"),
    "AVAN": ("AVAN", "COMMON"), "IMOEX": ("INDEX", "INDEX"),
    "MOEXFN": ("INDEX", "INDEX"),
}
RAW_COLS = ["open", "close", "high", "low", "value", "volume", "begin", "end", "ticker", "sec_name"]
FUNDAMENTAL_COLS = ["net_profit_bln", "roe_pct", "pe_ratio", "pb_ratio"]
ZCYC_COLS = [
    "ofz_yield_1y", "ofz_yield_2y", "ofz_yield_5y", "ofz_yield_10y",
    "ofz_curve_slope_10y_1y", "ofz_slope_change_1d", "ofz_slope_change_5d",
    "ofz_curve_butterfly_spread", "ofz_yield_1y_change_5d",
]


def canonicalize_instruments(hourly):
    """Apply a versioned archive normalization, stable even on history prefixes.

    Keep original ticker and scale. Prefer successor at a duplicate hour, not
    at all hours of a day: sparse legacy-only observations must not disappear.
    Raw volume is already on the same basis in the verified overlap.
    """
    df = hourly.copy()
    df["begin"] = pd.to_datetime(df.begin)
    df["end"] = pd.to_datetime(df.end)
    df = df.sort_values(["ticker", "begin"]).reset_index(drop=True)
    if df.duplicated(["ticker", "begin"]).any():
        raise ValueError("Duplicate source candles (ticker, begin)")
    df["source_ticker"] = df.ticker
    df["price_scale_factor"] = 1.0
    df["instrument_switch"] = False
    for old, policy in LINEAGE.items():
        old_mask = df.source_ticker.eq(old)
        df.loc[old_mask, ["open", "high", "low", "close"]] *= policy["price_factor"]
        df.loc[old_mask, "price_scale_factor"] = policy["price_factor"]
        if policy["volume_factor"] != 1 and "volume" in df:
            df["volume"] = df.volume.astype(float)
            df.loc[old_mask, "volume"] *= policy["volume_factor"]
        df.loc[old_mask, "ticker"] = policy["canonical_ticker"]
        switch = df.source_ticker.eq(policy["preferred_source"]) & df.begin.eq(pd.Timestamp(policy["switch_time"]))
        df.loc[switch, "instrument_switch"] = True
        df["_source_priority"] = df.source_ticker.eq(policy["preferred_source"]).astype(int)
        df = df.sort_values("_source_priority").drop_duplicates(["ticker", "begin"], keep="last").drop(columns="_source_priority")
    df.loc[df.ticker.eq("T"), "sec_name"] = "Т-Банк / Т-Технологии"
    df["date"] = df.begin.dt.normalize()
    df["observation_time"] = df.begin + pd.Timedelta(hours=1)
    df["issuer_id"] = df.ticker.map(lambda t: INSTRUMENT_METADATA.get(t, (t, "COMMON"))[0])
    df["share_class"] = df.ticker.map(lambda t: INSTRUMENT_METADATA.get(t, (t, "COMMON"))[1])
    return df.sort_values(["ticker", "begin"]).reset_index(drop=True)


def _daily_prices(df):
    # Retain a missing final close rather than silently taking an earlier trade.
    return df.groupby(["ticker", "date"], sort=False).tail(1)[["ticker", "date", "close"]]


def add_session_features(df):
    """Elapsed observed time only; no fabricated historic session schedule."""
    df["hour"] = df.begin.dt.hour
    first = df.groupby(["ticker", "date"])["begin"].transform("first")
    df["minutes_since_first_bar_today"] = (df.end - first).dt.total_seconds() / 60
    return df


def add_sector_features(df):
    stocks = df[df.share_class.ne("INDEX")]
    for horizon in ["1h", "4h"]:
        # Equal issuer weighting: ordinary/preferred classes do not double a bank.
        issuers = stocks.groupby(["begin", "issuer_id"])[f"return_{horizon}"].mean()
        totals = issuers.groupby(level="begin").agg(["sum", "count"])
        own = issuers.reindex(pd.MultiIndex.from_frame(df[["begin", "issuer_id"]]))
        count = df.begin.map(totals["count"]).fillna(0).to_numpy() - own.notna().to_numpy()
        total = df.begin.map(totals["sum"]).to_numpy() - own.fillna(0).to_numpy()
        df[f"peer_banks_return_{horizon}"] = np.divide(total, count, out=np.full(len(df), np.nan), where=count > 0)
        if horizon == "1h":
            df["peer_count_active"] = count.astype("int64")
    df["peer_relative_lag_1h"] = df.return_1h - df.peer_banks_return_1h
    prices = df.pivot(index="begin", columns="ticker", values="close")
    for common, preferred, name in [("SBER", "SBERP", "sber_pref_spread"), ("BSPB", "BSPBP", "bspb_pref_spread")]:
        spread = (prices[common] - prices[preferred]) / prices[common] if {common, preferred} <= set(prices) else pd.Series(dtype=float)
        df[name] = df.begin.map(spread)
    for ticker, prefix in [("IMOEX", "imoex"), ("MOEXFN", "moexfn")]:
        source = df[df.ticker.eq(ticker)].set_index("begin")
        df[f"{prefix}_return_1h"] = df.begin.map(source.return_1h)
        df[f"{prefix}_is_missing"] = df[f"{prefix}_return_1h"].isna()
    df["return_vs_imoex_1h"] = df.return_1h - df.imoex_return_1h
    df["tod_vol_baseline_20d"] = df.groupby(["ticker", "hour"])["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=3).mean())
    df["tod_volume_ratio"] = df.volume / df.tod_vol_baseline_20d.replace(0, np.nan)
    day_open = df.groupby(["ticker", "date"])["open"].transform("first")
    df["return_from_day_open"] = df.close / day_open - 1.0
    daily = _daily_prices(df).sort_values(["ticker", "date"])
    daily["prev_day_close"] = daily.groupby("ticker").close.shift(1)
    previous = daily.set_index(["ticker", "date"]).prev_day_close
    df["prev_day_close"] = previous.reindex(pd.MultiIndex.from_frame(df[["ticker", "date"]])).to_numpy()
    df["opening_gap"] = day_open / df.prev_day_close - 1.0
    df["volatility_24h"] = np.nan
    for _, part in df.groupby("ticker", sort=False):
        df.loc[part.index, "volatility_24h"] = part.set_index("begin").return_1h.rolling("24h", min_periods=3).std().to_numpy()
    return df


def _source_versions(path):
    if not path.exists():
        raise FileNotFoundError(f"Required source is missing: {path}")
    revisions = path.with_name(path.stem + "_revisions.parquet")
    return pd.read_parquet(revisions if revisions.exists() else path).copy()


def _point_in_time_curve(source, available):
    """Derive curves from published levels known at each availability event.

    Derived changes are not source revisions. A newly discovered baseline can
    repair its old lookbacks; a genuinely revised yield enters only at its own
    recorded availability, including when it revises an older reference date.
    """
    from bisect import insort
    dates, known, events = [], {}, []
    for stamp, group in source.sort_values([available, "date"]).groupby(available, sort=True):
        for row in group.to_dict("records"):
            date = row["date"]
            if date not in known:
                insort(dates, date)
            known[date] = row
        latest = known[dates[-1]].copy()
        one, five, ten = (latest.get(f"ofz_yield_{n}y", np.nan) for n in (1, 5, 10))
        slope = ten - one
        latest["ofz_curve_slope_10y_1y"] = slope
        latest["ofz_curve_butterfly_spread"] = 2 * five - one - ten
        for count, column in [(1, "ofz_slope_change_1d"), (5, "ofz_slope_change_5d")]:
            previous = known[dates[-count - 1]] if len(dates) > count else {}
            latest[column] = slope - (previous.get("ofz_yield_10y", np.nan) -
                                      previous.get("ofz_yield_1y", np.nan))
        previous = known[dates[-6]] if len(dates) > 5 else {}
        latest["ofz_yield_1y_change_5d"] = one - previous.get("ofz_yield_1y", np.nan)
        latest[available] = stamp
        events.append(latest)
    return pd.DataFrame(events) if events else source


def merge_daily_macro(df, path, columns, prefix, publication_lag):
    source = _source_versions(path)
    source["date"] = pd.to_datetime(source.date)
    available = f"{prefix}_available_from"
    fallback = source.date + pd.Timedelta(days=publication_lag)
    source[available] = pd.to_datetime(source["available_from"]).fillna(fallback) if "available_from" in source else fallback
    if prefix == "zcyc":
        source = _point_in_time_curve(source, available)
    if prefix == "key_rate" and "revision_observed_at" in source:
        revised = pd.to_datetime(source["revision_observed_at"])
        source[available] = source[available].where(revised.isna() | source[available].ge(revised), revised)
        source["key_rate_revision_observed_at"] = revised
    # A later revision of an OLD date cannot replace a newer day's known level.
    source = source.sort_values([available, "date"])
    source = source[source.date.eq(source.date.cummax())]
    for col in columns:
        if col not in source:
            source[col] = np.nan
    source = source.drop_duplicates(available, keep="last").rename(columns={"date": f"{prefix}_source_date"})
    extra = ["key_rate_revision_observed_at"] if prefix == "key_rate" and "key_rate_revision_observed_at" in source else []
    df = pd.merge_asof(df.sort_values("observation_time"), source[[available, f"{prefix}_source_date"] + columns + extra],
                       left_on="observation_time", right_on=available, direction="backward")
    df[f"{prefix}_age_hours"] = (df.observation_time - df[f"{prefix}_source_date"]).dt.total_seconds() / 3600
    df[f"{prefix}_is_missing"] = df[columns].isna().all(axis=1)
    return df


def merge_hourly_macro(df, path, prefix):
    source = _source_versions(path)
    source["begin"] = pd.to_datetime(source.begin)
    nominal = source.begin + pd.Timedelta(hours=1)
    source["available_from"] = pd.to_datetime(source.available_from).fillna(nominal) if "available_from" in source else nominal
    source["available_from"] = source.available_from.where(source.available_from >= nominal, nominal)
    if "revision_observed_at" in source:
        revised = pd.to_datetime(source.revision_observed_at)
        source["available_from"] = source.available_from.where(revised.isna() | (source.available_from >= revised), revised)
    source = source.sort_values(["available_from", "begin"]).drop_duplicates(["begin", "available_from"], keep="last")
    grid = pd.DataFrame({"begin": sorted(df.begin.unique())})
    grid["observation_time"] = grid.begin + pd.Timedelta(hours=1)
    # Old-hour corrections must not displace a more recent market observation.
    levels = source[source.begin.eq(source.begin.cummax())]
    observations = levels[["available_from", "begin", "close"]].rename(columns={"begin": "source_begin"})
    aligned = pd.merge_asof(grid, observations, left_on="observation_time", right_on="available_from", direction="backward")

    def reference_close(reference_begin):
        query = pd.DataFrame({"reference_begin": reference_begin, "query_time": grid.observation_time})
        query["_row"] = query.index
        query = query.dropna(subset=["reference_begin"])
        result = np.full(len(grid), np.nan)
        if not query.empty:
            versions = source[["begin", "available_from", "close"]].rename(columns={"begin": "reference_begin"})
            matches = pd.merge_asof(
                query.sort_values("query_time"), versions,
                left_on="query_time", right_on="available_from",
                by="reference_begin", direction="backward",
            )
            result[matches._row.to_numpy()] = matches.close.to_numpy()
        return result

    previous_hour = reference_close(grid.begin - pd.Timedelta(hours=1))
    # Previous source day, not previous stock-observation day. A revised closing
    # price is selected only if its revision was already available at this row.
    daily = source.assign(source_date=source.begin.dt.normalize()).groupby("source_date", as_index=False).begin.max()
    daily = daily.rename(columns={"begin": "reference_begin"})
    dates = pd.DataFrame({"date": sorted(grid.begin.dt.normalize().unique())})
    prior_days = pd.merge_asof(dates, daily, left_on="date", right_on="source_date",
                               direction="backward", allow_exact_matches=False)
    reference_begin = grid.begin.dt.normalize().map(prior_days.set_index("date").reference_begin)
    previous_day = reference_close(reference_begin)
    missing = aligned.source_begin.ne(aligned.begin) | aligned.close.isna()
    aligned["return_1h"] = (aligned.close / previous_hour - 1).where(~missing)
    aligned["return_1d"] = (aligned.close / previous_day - 1).where(~missing)
    aligned[f"{prefix}_is_missing"] = missing
    aligned[f"{prefix}_age_hours"] = (aligned.observation_time - aligned.source_begin - pd.Timedelta(hours=1)).dt.total_seconds() / 3600
    rename = {"close": f"{prefix}_close", "available_from": f"{prefix}_available_from", "source_begin": f"{prefix}_source_begin",
              "return_1h": f"{prefix}_return_1h", "return_1d": f"{prefix}_return_1d"}
    aligned = aligned.rename(columns=rename)
    cols = ["begin"] + list(rename.values()) + [f"{prefix}_is_missing", f"{prefix}_age_hours"]
    return df.merge(aligned[cols], on="begin", how="left", validate="many_to_one")


def merge_fundamentals(df, path):
    fund = _source_versions(path)
    fund["ticker"] = fund.ticker.replace({"TCSG": "T"})
    fund["report_date"] = pd.to_datetime(fund.get("report_date", pd.Series(pd.NaT, index=fund.index)))
    fallback = pd.to_datetime((fund.year + 1).astype(str) + "-04-01")
    fallback = (fund.report_date + pd.Timedelta(days=1)).fillna(fallback)
    fund["available_from"] = pd.to_datetime(fund.available_from).fillna(fallback) if "available_from" in fund else fallback
    fund = fund[fund.available_from.dt.year > fund.year].copy()
    fund = fund.sort_values(["available_from", "year"])
    fund = fund[fund.year.eq(fund.groupby("ticker").year.cummax())]
    for col in FUNDAMENTAL_COLS:
        if col not in fund:
            fund[col] = np.nan
    fund = fund.rename(columns={"year": "fundamental_year", "available_from": "fundamental_available_from", "report_date": "fundamental_report_date"})
    fund = fund.sort_values("fundamental_available_from").drop_duplicates(["ticker", "fundamental_available_from"], keep="last")
    cols = ["ticker", "fundamental_year", "fundamental_available_from", "fundamental_report_date"] + FUNDAMENTAL_COLS
    for source_col in ["availability_basis", "source_url", "report_url", "net_profit_definition", "observed_at", "revision_observed_at", "revision_count"]:
        if source_col in fund:
            name = f"fundamental_{source_col}"
            fund = fund.rename(columns={source_col: name})
            cols.append(name)
    df = pd.merge_asof(df.sort_values("observation_time"), fund[cols], left_on="observation_time", right_on="fundamental_available_from", by="ticker", direction="backward")
    df["fundamental_is_missing"] = df[FUNDAMENTAL_COLS].isna().all(axis=1)
    df["fundamental_historical_vintage_verified"] = False
    return df


def validate_feature_store(df):
    if any(c.startswith("target_") for c in df):
        raise ValueError("The hourly dataset must not select a forecast target")
    if df.duplicated(["ticker", "begin"]).any():
        raise ValueError("Duplicate hourly observations")
    stocks = df[df.share_class.ne("INDEX")]
    if stocks.duplicated(["issuer_id", "share_class", "begin"]).any():
        raise ValueError("Duplicate canonical issuer/share class observations")
    if df.close.isna().any() or (df.close <= 0).any():
        raise ValueError("Invalid closing prices")
    if (df.end < df.begin).any() or (df.end >= df.observation_time).any():
        raise ValueError("Source candle timestamps exceed their hourly interval")
    if (df[["volume", "value"]] < 0).any().any():
        raise ValueError("Negative trading volume or turnover")
    if np.isinf(df.select_dtypes(include="number").to_numpy()).any():
        raise ValueError("Infinite numeric feature")
    for prefix in ["gold", "cny", "rgbi"]:
        if df.groupby("begin")[f"{prefix}_close"].nunique().gt(1).any():
            raise ValueError(f"Inconsistent {prefix} values at the same observation time")
    for col in [c for c in df if c.endswith("_available_from")]:
        if (df[col].notna() & df[col].gt(df.observation_time)).any():
            raise ValueError(f"Future information in {col}")


def chronological_partitions(df):
    """Convenience time partitions, NOT labeled or horizon-purged ML splits."""
    return {
        "train": df[df.date < "2023-01-01"],
        "val": df[(df.date >= "2023-01-01") & (df.date < "2025-01-01")],
        "test": df[df.date >= "2025-01-01"],
    }


def build_features(hourly, macro_dir, fundamentals_path, as_of=None):
    raw_columns = RAW_COLS + [c for c in ["observed_at", "revision_observed_at", "revision_count"] if c in hourly]
    hourly = hourly[[c for c in raw_columns if c in hourly]].copy()
    if as_of is not None:
        hourly = closed_candles(hourly, normalize_msk(as_of))
    if hourly.empty:
        raise ValueError("No completed hourly observations to build")
    df = canonicalize_instruments(hourly)
    df["ohlc_is_valid"] = (
        (df.low <= df.high) & (df.low <= df.open) & (df.low <= df.close) &
        (df.high >= df.open) & (df.high >= df.close) & (df.low > 0)
    )
    # Preserve raw source bars separately. Unsupported index ranges must not feed
    # ATR/ADX as if valid; never invent a larger high or lower low.
    df.loc[~df.ohlc_is_valid, ["high", "low"]] = np.nan
    df = pd.concat([calculate_ml_features(part) for _, part in df.groupby("ticker", sort=False)], ignore_index=True)
    df = df.sort_values(["ticker", "begin"]).reset_index(drop=True)
    df = add_sector_features(add_session_features(df))
    macro_dir = Path(macro_dir)
    df = merge_daily_macro(df, macro_dir / "cbr_ofz_zcyc_daily.parquet", ZCYC_COLS, "zcyc", 1)
    df = merge_daily_macro(df, macro_dir / "cbr_key_rate_daily.parquet", ["key_rate_pct"], "key_rate", 0)
    df, key_rate_audit = correct_key_rate_prefix(df)
    # Real late source versions must remain auditable after serialization and a
    # subsequent load_source correction. Do not add a wholly empty field to the
    # legacy schema when no revision was observed in this build.
    if "key_rate_revision_observed_at" in df and not df["key_rate_revision_observed_at"].notna().any():
        df = df.drop(columns="key_rate_revision_observed_at")
    df.attrs["key_rate_correction"] = key_rate_audit
    df = merge_daily_macro(df, macro_dir / "cbr_banking_liquidity_daily.parquet", ["liquidity_deficit_surplus_bln_rub"], "liquidity", 1)
    for asset, prefix in [("RGBI", "rgbi"), ("CNYRUB_TOM", "cny"), ("GLDRUB_TOM", "gold")]:
        df = merge_hourly_macro(df, macro_dir / f"{asset}_hourly.parquet", prefix)
    df = merge_fundamentals(df, Path(fundamentals_path))
    # Keep disclosure metadata, but isolate unverified current-page numeric
    # history from the model-facing table. Complete reports are exported aside.
    df = df.drop(columns=FUNDAMENTAL_COLS)
    if "trend_strength_confidence" in df:
        df = df.rename(columns={"trend_strength_confidence": "feat_tech_trend_strength"})
    df["year"] = df.date.dt.year
    df["bar_gap_hours"] = (df.hours_since_prev_bar - 1).clip(lower=0)
    df = df.sort_values(["ticker", "begin"]).reset_index(drop=True)
    validate_feature_store(df)
    df.attrs["key_rate_correction"] = key_rate_audit
    return df


def _write_csv(df, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".csv.gz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        df.to_csv(temporary, index=False, compression={"method": "gzip", "mtime": 0})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_v2_feature_store(dataset_dir=None, output_dir=None, as_of=None):
    root = Path(dataset_dir) if dataset_dir is not None else DATASET_DIR
    macro = root / "macro" if dataset_dir is not None else MACRO_DIR
    output = Path(output_dir) if output_dir is not None else (root / "feature_store_v2" if dataset_dir is not None else FS_V2_DIR)
    print("Building complete label-free hourly history...", flush=True)
    hourly = pd.read_parquet(root / "moex_banks_hourly_master.parquet")
    df = build_features(hourly, macro, root / "smartlab/smartlab_bank_fundamentals_history.parquet", as_of=as_of)
    output.mkdir(parents=True, exist_ok=True)
    fundamental_source = root / "smartlab/smartlab_bank_fundamentals_history.parquet"
    atomic_parquet(_source_versions(fundamental_source), output / "fundamentals_unverified.parquet")
    atomic_parquet(df, output / "moex_banks_v2_feature_store.parquet")
    _write_csv(df, output / "moex_banks_v2_feature_store.csv.gz")
    slices = chronological_partitions(df)
    for name, part in slices.items():
        atomic_parquet(part, output / f"{name}.parquet")
        print(f"{name}: {len(part):,} unlabelled rows, {part.date.min()} to {part.date.max()}", flush=True)
    calendar = df.groupby("date", as_index=False).agg(
        observed_instruments=("ticker", "nunique"), first_bar=("begin", "min"), last_trade=("end", "max")
    )
    atomic_parquet(calendar, output / "observed_trading_calendar.parquet")
    excluded = set(FUNDAMENTAL_COLS + ["price_scale_factor", "instrument_switch", "ohlc_is_valid", "observed_at", "revision_count"])
    features = [c for c in df.select_dtypes(include=["number", "bool"]) if c not in excluded and not c.startswith("fundamental_")]
    atomic_json({"features": features, "excluded_unverified_fundamentals": FUNDAMENTAL_COLS,
                 "note": "Candidate past-only numeric inputs; choose model features after defining labels. No forecast target is included."}, output / "recommended_features.json")
    summary = {"rows": len(df), "columns": len(df.columns), "date_min": str(df.begin.min()),
               "date_max": str(df.begin.max()), "instruments": df.groupby("ticker").size().to_dict(),
               "partitions": {k: len(v) for k, v in slices.items()}, "label_free": True,
               "source_range_anomalies": int((~df.ohlc_is_valid).sum()),
               "macro_missing": {p: int(df[f"{p}_is_missing"].sum()) for p in ["gold", "cny", "rgbi"]},
               "checks": "passed: unique observations, backward availability, consistent macro, valid temporal bounds, finite prices, no targets",
               "fundamental_vintage_verified": False,
               "key_rate_correction": df.attrs.get("key_rate_correction"),
               "removed_fields": ["target_*", "session_minute_now", "minutes_left_today", "minutes_to_target_1d"] + FUNDAMENTAL_COLS,
               "limitations": ["Observed calendar is not a complete official session/admission calendar.",
                               "No-trade hours are not synthesized. High/low source inconsistencies remain in raw data and are missing in derived data.",
                               "Current Smart-Lab history is not an archived point-in-time vintage and mixes profit definitions; numeric reports are preserved separately in fundamentals_unverified.parquet."]}
    atomic_json(summary, output / "build_audit.json")
    print(f"Saved {len(df):,} rows x {len(df.columns)} columns to {output}", flush=True)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--as-of", help="Only completed candles at this Moscow/offset timestamp")
    args = parser.parse_args()
    build_v2_feature_store(args.dataset_dir, args.output_dir, args.as_of)
