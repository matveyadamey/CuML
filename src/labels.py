"""Point-in-time binary labels from the union of observed market dates.

The input price history is never filled, rescaled, or filtered. UNAVAILABLE means
that the requested market horizon is not yet observable/final; MISSING means a
mature horizon has no valid entry or exact-date closing quote for this ticker.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .data import CANDLE, HORIZONS, check_horizon, normalize_timestamp, prepare


def build_labels(
    df: pd.DataFrame,
    horizons: tuple[str, ...] = HORIZONS,
    as_of=None,
) -> pd.DataFrame:
    """Return sorted candles with exact-date, mature daily/weekly targets.

    Naive timestamps are Moscow wall time. Aware timestamps are converted to
    Moscow and made naive. An hourly candle is observed at begin + one hour.
    The default cutoff is the latest observation, so an unfinished final day or
    week cannot acquire a provisional closing target. Supplying a later as_of
    explicitly declares that time elapsed beyond the supplied history.

    The daily horizon is the next date observed for *any* instrument, including
    indices. The weekly horizon is the last observed market date in the next
    Monday-Sunday week, never the next week in which this ticker happens to trade.
    Daily labels mature at midnight after their date; weekly labels mature at
    midnight on the Monday after the target week. Only candles observed by
    as_of contribute either calendar dates or closing prices.
    """
    horizons = tuple(horizons)
    for horizon in horizons:
        check_horizon(horizon)
    if len(set(horizons)) != len(horizons):
        raise ValueError("Label horizons must be unique")
    if "close" not in df:
        raise ValueError("Label construction requires the 'close' price column")
    result = prepare(df)
    result["observation_time"] = result["begin"] + CANDLE
    cutoff = (
        result["observation_time"].max()
        if as_of is None else normalize_timestamp(as_of)
    )
    if as_of is not None and pd.isna(cutoff):
        raise ValueError("as_of must be a valid timestamp")
    observed = result["observation_time"] <= cutoff
    day = result["begin"].dt.normalize()
    market_dates = pd.DatetimeIndex(day.loc[observed].unique()).sort_values()
    prices = pd.to_numeric(result["close"], errors="coerce")
    valid_entry = np.isfinite(prices) & prices.gt(0)

    # prepare() sorted each ticker by begin, so keep='last' means the actual last
    # candle, even if its close is invalid. Never fall back to an earlier close.
    quotes = pd.DataFrame({
        "ticker": result.loc[observed, "ticker"],
        "date": day.loc[observed],
        "price": prices.loc[observed],
    }).drop_duplicates(["ticker", "date"], keep="last")
    closes = quotes.set_index(["ticker", "date"])["price"]
    next_dates = pd.Series(market_dates[1:], index=market_dates[:-1])
    market_week = market_dates - pd.to_timedelta(market_dates.dayofweek, unit="D")
    week_closes = pd.Series(market_dates, index=market_week).groupby(level=0).max()
    current_week = day - pd.to_timedelta(day.dt.dayofweek, unit="D")

    for horizon in horizons:
        if horizon == "1d":
            candidate_date = day.map(next_dates)
            known_at = candidate_date + pd.Timedelta(days=1)
        else:
            target_week = current_week + pd.Timedelta(days=7)
            candidate_date = target_week.map(week_closes)
            known_at = target_week + pd.Timedelta(days=7)
        mature = observed & candidate_date.notna() & (known_at <= cutoff)
        target_date = candidate_date.where(mature)
        lookup = pd.MultiIndex.from_arrays(
            [result["ticker"], target_date], names=["ticker", "date"],
        )
        exit_price = pd.Series(closes.reindex(lookup).to_numpy(), index=result.index)
        valid_exit = np.isfinite(exit_price) & exit_price.gt(0)
        valid = mature & valid_entry & valid_exit
        status = pd.Series("UNAVAILABLE", index=result.index, dtype="object")
        status.loc[mature] = "MISSING"
        status.loc[valid] = "OK"
        direction = pd.Series(np.nan, index=result.index, dtype="float64")
        direction.loc[valid] = exit_price.loc[valid].gt(prices.loc[valid]).astype(float)
        result[f"target_dir_{horizon}"] = direction
        result[f"target_price_{horizon}"] = exit_price.where(mature & valid_exit)
        result[f"target_date_{horizon}"] = target_date
        result[f"target_known_at_{horizon}"] = known_at.where(mature)
        result[f"target_status_{horizon}"] = status
    return result


def export_labeled_dataset(source: str | Path, output_dir: str | Path) -> Path:
    """Write a labeled master and horizon-specific purged splits without fitting.

    The source is immutable. Full history (including unknown targets and index
    context) remains in labeled.parquet; supervised splits contain stocks only.
    """
    from .data import evaluable_mask, feature_columns, load_dataset

    source, output = Path(source).resolve(), Path(output_dir).resolve()
    if not source.is_file() or source.suffix.lower() != ".parquet":
        raise ValueError("Source must be the corrected master Parquet")
    raw = load_dataset("full", data_path=source)
    if any(c.startswith("target_") for c in raw):
        raise ValueError("Export expects an unlabelled master, not an existing export")
    with source.open("rb") as handle:
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    labeled = build_labels(raw)
    cutoff = labeled["observation_time"].max()
    stocks = ~labeled["ticker"].isin(["IMOEX", "MOEXFN"])
    boundaries = [
        ("train", None, pd.Timestamp("2023-01-01")),
        ("val", pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")),
        ("test", pd.Timestamp("2025-01-01"), None),
    ]
    output.mkdir(parents=True, exist_ok=False)
    master = output / "labeled.parquet"
    labeled.to_parquet(master, index=False, compression="zstd")
    counts = {}
    for horizon in HORIZONS:
        for split, begin, end in boundaries:
            now = cutoff if end is None else min(cutoff, end)
            mask = stocks & evaluable_mask(labeled, horizon, now=now)
            if begin is not None:
                mask &= labeled["observation_time"] >= begin
            if end is not None:
                mask &= labeled["observation_time"] < end
            frame = labeled.loc[mask].copy()
            frame[f"target_dir_{horizon}"] = frame[f"target_dir_{horizon}"].astype("int8")
            name = f"{split}_{horizon}.parquet"
            frame.to_parquet(output / name, index=False, compression="zstd")
            # Do not inspect test distributions or use them to make decisions.
            counts[name] = {"rows": len(frame), "target": f"target_dir_{horizon}",
                            "labels_known_by": str(now)}
    files = {}
    for path in sorted(output.glob("*.parquet")):
        with path.open("rb") as handle:
            files[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest = {
        "source": str(source), "source_sha256": source_hash,
        "master_rows": len(labeled), "master_columns": len(labeled.columns),
        "as_of": str(cutoff), "training_performed": False,
        "targets": {"target_dir_1d": "1 if next observed market day's close > current close else 0",
                    "target_dir_1w": "1 if last observed close of next calendar week > current close else 0"},
        "prediction": "CatBoost predict_proba -> p_up in [0,1]; training targets are binary, not probabilities",
        "features": feature_columns(labeled), "splits": counts, "sha256": files,
        "unknown_targets": "Retained as NaN in master; excluded from supervised splits. No price filling.",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return output
