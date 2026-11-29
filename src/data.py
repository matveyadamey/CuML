from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "Data" / "DatasetLocal" / "feature_store_v2"
MODELS_DIR = REPO_ROOT / "models"

Horizon = Literal["1d", "1w"]
HORIZONS: tuple[str, ...] = ("1d", "1w")

CANDLE = pd.Timedelta(hours=1)

SERVICE_COLS = [
    "begin", "end", "date", "year", "ticker", "sec_name", "issuer_id", "share_class",
    "observation_time", "observed_at", "source_ticker", "instrument_switch",
    "ohlc_is_valid", "price_scale_factor",
]
DATETIME_COLS = ["begin", "end", "date", "observation_time", "observed_at"]
TARGET_PREFIX = "target_"
# Publication/vintage information for these fundamentals is not verified.
# Corrected point-in-time macro prices and returns are deliberately allowed.
LEAKY_COLS = [
    "net_profit_bln", "roe_pct", "pe_ratio", "pb_ratio", "nim_pct", "n1_0_pct",
]


def normalize_timestamp(value) -> pd.Timestamp:
    """Interpret naive timestamps as Moscow wall time; convert aware timestamps."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("Europe/Moscow").tz_localize(None)
    return timestamp


def normalize_datetimes(values: pd.Series) -> pd.Series:
    """Normalize a datetime column, including mixed-offset source strings."""
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        return values.dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    if pd.api.types.is_datetime64_dtype(values.dtype):
        return pd.to_datetime(values)
    # A mixed column may contain naive Moscow values as well as aware values.
    # utc=True would reinterpret the naive entries, so normalize scalars here.
    return pd.to_datetime(values.map(normalize_timestamp))


def load_dataset(
    split: Literal["train", "val", "test", "full"] = "train",
    data_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load a label-free or labeled Parquet file, or a named dataset split."""
    if split not in ("train", "val", "test", "full"):
        raise ValueError(f"Unknown dataset split: {split!r}")
    location = DATA_DIR if data_path is None else Path(data_path)
    if location.is_file():
        if location.suffix.lower() != ".parquet":
            raise ValueError("Explicit dataset file must be Parquet")
        return prepare(pd.read_parquet(location))
    path = location / f"{'moex_banks_v2_feature_store' if split == 'full' else split}.parquet"
    if path.exists():
        return prepare(pd.read_parquet(path))
    if split == "full" and path.with_suffix(".csv.gz").exists():
        return prepare(pd.read_csv(path.with_suffix(".csv.gz")))
    raise FileNotFoundError(f"Dataset not found: {path}")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Copy, normalize Moscow timestamps, validate keys and sort hourly candles."""
    missing = {"ticker", "begin"} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset requires candle keys: {sorted(missing)}")
    df = df.copy()
    for col in df.columns:
        if (
            col in DATETIME_COLS
            or col.startswith(("target_date_", "target_known_at_"))
            or pd.api.types.is_datetime64_any_dtype(df[col])
        ):
            try:
                df[col] = normalize_datetimes(df[col])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid datetime column {col!r}: {exc}") from exc
    if df["ticker"].isna().any() or df["ticker"].astype(str).str.strip().eq("").any():
        raise ValueError("Dataset ticker keys must be nonmissing")
    if df["begin"].isna().any():
        raise ValueError("Dataset begin keys must be nonmissing")
    if df.duplicated(["ticker", "begin"]).any():
        raise ValueError("Dataset has duplicate (ticker, begin) candle keys")
    if "observation_time" not in df:
        df["observation_time"] = df["begin"] + CANDLE
    return df.sort_values(["ticker", "begin"], kind="stable").reset_index(drop=True)


def target_column(horizon: Horizon) -> str:
    """
    Вход: horizon
    Выход: имя колонки таргета target_dir_{horizon}
    """
    check_horizon(horizon)
    return f"target_dir_{horizon}"


def feature_columns(df: pd.DataFrame, exclude_leaky: bool = True) -> list[str]:
    """Select past numeric predictors, never labels or source bookkeeping."""
    drop = set(SERVICE_COLS) | (set(LEAKY_COLS) if exclude_leaky else set())

    def is_metadata(name: str) -> bool:
        lower = name.lower()
        parts = lower.split("_")
        return (
            lower in {"source", "provenance", "revision", "scaling"}
            or lower.startswith(("target_", "source_", "provenance_", "fundamental_"))
            or lower.endswith(("_source", "_source_id", "_source_url"))
            or "revision" in parts
            or "scaling" in parts
            or "scale" in parts
        )

    return [
        col for col in df.columns
        if col not in drop
        and not is_metadata(col)
        and pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_datetime64_any_dtype(df[col])
    ]


def observed_mask(df: pd.DataFrame, now: pd.Timestamp) -> pd.Series:
    """Select candles whose observation time is at or before the cutoff."""
    observed = df["observation_time"] if "observation_time" in df else df["begin"] + CANDLE
    return normalize_datetimes(observed) <= normalize_timestamp(now)


def label_known_at(df: pd.DataFrame, horizon: Horizon) -> pd.Series:
    """Use explicit label maturity; weekly labels do not mature after Friday."""
    check_horizon(horizon)
    column = f"target_known_at_{horizon}"
    if column not in df:
        raise ValueError(f"Missing label contract column {column!r}; call build_labels first")
    return normalize_datetimes(df[column])


def _valid_targets(df: pd.DataFrame, horizon: Horizon) -> pd.Series:
    check_horizon(horizon)
    columns = [f"target_status_{horizon}", target_column(horizon), f"target_known_at_{horizon}"]
    missing = [col for col in columns if col not in df]
    if missing:
        raise ValueError(f"Missing label contract columns {missing}; call build_labels first")
    target = df[target_column(horizon)]
    numeric = pd.to_numeric(target, errors="coerce")
    return (
        df[f"target_status_{horizon}"].eq("OK")
        & target.isin([0, 1])
        & np.isfinite(numeric)
        & label_known_at(df, horizon).notna()
    ).fillna(False)


def trainable_mask(df: pd.DataFrame, now: pd.Timestamp, horizon: Horizon) -> pd.Series:
    """Require a valid binary target and both candle and label availability."""
    return (
        _valid_targets(df, horizon)
        & observed_mask(df, now)
        & (label_known_at(df, horizon) <= normalize_timestamp(now))
    )


def evaluable_mask(
    df: pd.DataFrame, horizon: Horizon, now: pd.Timestamp | None = None,
) -> pd.Series:
    """Require valid, mature labels, optionally at an explicit evaluation cutoff."""
    valid = _valid_targets(df, horizon)
    if now is None:
        observed = df["observation_time"] if "observation_time" in df else df["begin"] + CANDLE
        now = normalize_datetimes(observed).max()
    return valid & observed_mask(df, now) & (label_known_at(df, horizon) <= normalize_timestamp(now))


def check_horizon(horizon: str) -> None:
    if horizon not in HORIZONS:
        raise ValueError(f"horizon={horizon!r}, ожидается один из {HORIZONS}")
