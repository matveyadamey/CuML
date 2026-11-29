from pathlib import Path
from typing import Literal

import pandas as pd

from .targets import add_targets

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "Data" / "DatasetLocal" / "feature_store_v2"
MODELS_DIR = REPO_ROOT / "models"

Horizon = Literal["1d", "1w"]
HORIZONS: tuple[str, ...] = ("1d", "1w")

CANDLE = pd.Timedelta(hours=1)
INDICES = ["IMOEX", "MOEXFN"]

SERVICE_COLS = ["begin", "end", "date", "year", "ticker", "sec_name", "issuer_id", "share_class"]
DATETIME_COLS = ["begin", "end", "date", "target_date_1d", "target_date_1w"]
TARGET_PREFIX = "target_"
LEAKY_COLS = ["net_profit_bln", "roe_pct", "pe_ratio", "pb_ratio"]


def load_dataset(split: Literal["train", "val", "test", "full"] = "train") -> pd.DataFrame:
    """
    Вход: split - train | val | test | full
    Выход: акции из DATA_DIR после prepare() с таргетами add_targets(); у последних строк split таргеты PENDING
    """
    path = DATA_DIR / f"{'moex_banks_v2_feature_store' if split == 'full' else split}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
    elif split == "full" and path.with_suffix(".csv.gz").exists():
        df = pd.read_csv(path.with_suffix(".csv.gz"))
    else:
        raise FileNotFoundError(f"Нет {path}. Скачайте датасет по ссылке из README")

    df = add_targets(prepare(df))
    return df[~df["ticker"].isin(INDICES)].reset_index(drop=True)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: df
    Выход: копия с датами в datetime, отсортированная по (ticker, begin)
    """
    df = df.copy()
    for col in DATETIME_COLS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df.sort_values(["ticker", "begin"], kind="stable").reset_index(drop=True)


def target_column(horizon: Horizon) -> str:
    """
    Вход: horizon
    Выход: имя колонки таргета target_dir_{horizon}
    """
    check_horizon(horizon)
    return f"target_dir_{horizon}"


def feature_columns(df: pd.DataFrame, exclude_leaky: bool = True) -> list[str]:
    """
    Вход: df, exclude_leaky - убрать LEAKY_COLS
    Выход: числовые колонки без служебных и таргетов
    """
    drop = set(SERVICE_COLS) | (set(LEAKY_COLS) if exclude_leaky else set())
    return [c for c in df.columns if c not in drop and not c.startswith(TARGET_PREFIX) and pd.api.types.is_numeric_dtype(df[c])]


def observed_mask(df: pd.DataFrame, now: pd.Timestamp) -> pd.Series:
    """
    Вход: df, now
    Выход: маска свечей, закрытых к now
    """
    return df["begin"] + CANDLE <= now


def label_known_at(df: pd.DataFrame, horizon: Horizon) -> pd.Series:
    """
    Вход: df, horizon
    Выход: момент, когда таргет известен - полночь после target_date
    """
    check_horizon(horizon)
    return df[f"target_date_{horizon}"].dt.normalize() + pd.Timedelta(days=1)


def trainable_mask(df: pd.DataFrame, now: pd.Timestamp, horizon: Horizon) -> pd.Series:
    """
    Вход: df, now, horizon
    Выход: маска строк для обучения - свеча закрыта, статус OK, таргет известен к now
    """
    return observed_mask(df, now) & (df[f"target_status_{horizon}"] == "OK") & (label_known_at(df, horizon) <= now)


def evaluable_mask(df: pd.DataFrame, horizon: Horizon) -> pd.Series:
    """
    Вход: df, horizon
    Выход: маска строк для метрик - статус OK
    """
    check_horizon(horizon)
    return df[f"target_status_{horizon}"] == "OK"


def check_horizon(horizon: str) -> None:
    if horizon not in HORIZONS:
        raise ValueError(f"horizon={horizon!r}, ожидается один из {HORIZONS}")
