"""Общие функции для данных: загрузка, признаки, таргет и правила «что известно в момент now».

Пользуются все части пайплайна. Менять — только через PR с ревью.

Главное правило: в момент времени `now` модель видит только закрытые свечи (observed_mask)
и учится только на строках, у которых таргет уже известен (trainable_mask).
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "Data" / "DatasetLocal" / "feature_store_v2"
MODELS_DIR = REPO_ROOT / "models"   # в git не хранится

Horizon = Literal["1d", "1w"]
HORIZONS: tuple[str, ...] = ("1d", "1w")

CANDLE = pd.Timedelta(hours=1)

# Служебные колонки: не признаки.
SERVICE_COLS = ["begin", "end", "date", "year", "ticker", "sec_name", "issuer_id", "share_class"]
DATETIME_COLS = ["begin", "end", "date", "target_date_1d", "target_date_1w"]
TARGET_PREFIX = "target_"

# Признаки с утечкой в v2 (Data/CODE_FIXES.md, п. 1–2). Убрать из списка после исправлений Степы.
LEAKY_COLS = [
    "net_profit_bln", "roe_pct", "pe_ratio", "pb_ratio",          # фундаментал по календарному году
    "rgbi_close", "rgbi_return_1h", "rgbi_return_1d",             # ffill между тикерами
    "cny_close", "cny_return_1h", "cny_return_1d",
    "gold_close", "gold_return_1h", "gold_return_1d",
]


def load_dataset(split: Literal["train", "val", "test", "full"] = "train") -> pd.DataFrame:
    """Загружает выборку из Data/DatasetLocal и приводит типы через prepare()."""
    name = "moex_banks_v2_feature_store" if split == "full" else split
    path = DATA_DIR / f"{name}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
    elif split == "full" and path.with_suffix(".csv.gz").exists():
        df = pd.read_csv(path.with_suffix(".csv.gz"))
    else:
        raise FileNotFoundError(f"Нет {path}. Скачайте датасет по ссылке из Data/Data description.md")
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Даты → datetime, сортировка по (ticker, begin). Возвращает копию."""
    df = df.copy()
    for col in DATETIME_COLS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df.sort_values(["ticker", "begin"], kind="stable").reset_index(drop=True)


def target_column(horizon: Horizon) -> str:
    """Таргет модели: 1, если цена на горизонте выше close свечи."""
    check_horizon(horizon)
    return f"target_dir_{horizon}"


def feature_columns(df: pd.DataFrame, exclude_leaky: bool = True) -> list[str]:
    """Числовые колонки, кроме служебных, таргетов и (по умолчанию) колонок с утечкой.

    Это единый список признаков для всех моделей. Новые признаки из фичер-инжиниринга
    попадают сюда автоматически, если они числовые и не начинаются с "target_".
    """
    drop = set(SERVICE_COLS) | (set(LEAKY_COLS) if exclude_leaky else set())
    return [
        c for c in df.columns
        if c not in drop
        and not c.startswith(TARGET_PREFIX)
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def observed_mask(df: pd.DataFrame, now: pd.Timestamp) -> pd.Series:
    """Свеча закрыта к моменту now (часовая свеча известна в begin + 1 час)."""
    return (df["begin"] + CANDLE) <= now


def label_known_at(df: pd.DataFrame, horizon: Horizon) -> pd.Series:
    """Момент, когда таргет становится известен.

    Цена закрытия дня таргета известна после окончания торгов; берём с запасом —
    полночь следующего дня после target_date.
    """
    check_horizon(horizon)
    return df[f"target_date_{horizon}"].dt.normalize() + pd.Timedelta(days=1)


def trainable_mask(df: pd.DataFrame, now: pd.Timestamp, horizon: Horizon) -> pd.Series:
    """Строки, на которых можно учиться в момент now: свеча закрыта, статус OK, таргет уже известен."""
    return (
        observed_mask(df, now)
        & (df[f"target_status_{horizon}"] == "OK")
        & (label_known_at(df, horizon) <= now)
    )


def evaluable_mask(df: pd.DataFrame, horizon: Horizon) -> pd.Series:
    """Строки, по которым считаем метрики: таргет корректный (статус OK)."""
    check_horizon(horizon)
    return df[f"target_status_{horizon}"] == "OK"


def check_horizon(horizon: str) -> None:
    if horizon not in HORIZONS:
        raise ValueError(f"horizon={horizon!r}, ожидается один из {HORIZONS}")
