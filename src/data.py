from pathlib import Path
from typing import Literal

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
LEAKY_COLS = ["net_profit_bln", "roe_pct", "pe_ratio", "pb_ratio", "nim_pct", "n1_0_pct"]


def normalize_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    """
    Вход: value - время, наивное считается московским
    Выход: наивное московское время
    """
    t = pd.Timestamp(value)
    return t.tz_convert("Europe/Moscow").tz_localize(None) if t.tzinfo is not None else t


def normalize_datetimes(values: pd.Series) -> pd.Series:
    """
    Вход: values - колонка времени, возможно со смешанными часовыми поясами
    Выход: наивное московское время
    """
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        return values.dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    if pd.api.types.is_datetime64_dtype(values.dtype):
        return pd.to_datetime(values)
    return pd.to_datetime(values.map(normalize_timestamp))


def load_dataset(split: Literal["train", "val", "test", "full"] = "train", data_path: str | Path | None = None) -> pd.DataFrame:
    """
    Вход: split - train | val | test | full, data_path - Parquet-файл или папка (иначе DATA_DIR)
    Выход: датасет после prepare()
    """
    location = DATA_DIR if data_path is None else Path(data_path)
    path = location if location.is_file() else location / f"{'moex_banks_v2_feature_store' if split == 'full' else split}.parquet"

    if not path.exists() and split == "full" and path.with_suffix(".csv.gz").exists():
        return prepare(pd.read_csv(path.with_suffix(".csv.gz")))
    return prepare(pd.read_parquet(path))


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: df со свечами
    Выход: копия с московским временем, observation_time и сортировкой по (ticker, begin); без ticker / begin или с дублями ключей - ValueError
    """
    missing = {"ticker", "begin"} - set(df.columns)
    if missing:
        raise ValueError(f"нет ключей свечи: {sorted(missing)}")

    df = df.copy()
    for col in df.columns:
        if col in DATETIME_COLS or col.startswith(("target_date_", "target_known_at_")) or pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = normalize_datetimes(df[col])

    if df["begin"].isna().any():
        raise ValueError("пустой begin")
    if df.duplicated(["ticker", "begin"]).any():
        raise ValueError("duplicate (ticker, begin)")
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
    """
    Вход: df, exclude_leaky - убрать LEAKY_COLS
    Выход: числовые признаки без служебных колонок, таргетов, LEAKY_COLS и метаданных источников (source, revision, scale, fundamental_)
    """
    drop = set(SERVICE_COLS) | (set(LEAKY_COLS) if exclude_leaky else set())

    def meta(name: str) -> bool:
        """
        Вход: name - имя колонки
        Выход: True для метаданных источника
        """
        low, parts = name.lower(), name.lower().split("_")
        return (
            low in {"source", "provenance", "revision", "scaling"}
            or low.startswith((TARGET_PREFIX, "source_", "provenance_", "fundamental_"))
            or low.endswith(("_source", "_source_id", "_source_url"))
            or bool({"revision", "scaling", "scale"} & set(parts))
        )

    return [c for c in df.columns if c not in drop and not meta(c) and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])]


def observed_mask(df: pd.DataFrame, now: pd.Timestamp) -> pd.Series:
    """
    Вход: df после prepare(), now
    Выход: маска свечей, закрытых к now
    """
    return df["observation_time"] <= normalize_timestamp(now)


def label_known_at(df: pd.DataFrame, horizon: Horizon) -> pd.Series:
    """
    Вход: df после build_labels(), horizon
    Выход: момент, когда таргет становится известен (target_known_at_{horizon})
    """
    check_horizon(horizon)
    col = f"target_known_at_{horizon}"
    if col not in df:
        raise ValueError(f"нет {col}, сначала вызовите build_labels")
    return df[col]


def valid_targets(df: pd.DataFrame, horizon: Horizon) -> pd.Series:
    """
    Вход: df после build_labels(), horizon
    Выход: маска строк со статусом OK, таргетом 0 / 1 и известным моментом созревания
    """
    known = label_known_at(df, horizon)
    return df[f"target_status_{horizon}"].eq("OK") & df[target_column(horizon)].isin([0, 1]) & known.notna()


def trainable_mask(df: pd.DataFrame, now: pd.Timestamp, horizon: Horizon) -> pd.Series:
    """
    Вход: df после build_labels(), now, horizon
    Выход: маска строк для обучения - таргет валиден, свеча закрыта и таргет известен к now
    """
    return valid_targets(df, horizon) & observed_mask(df, now) & (label_known_at(df, horizon) <= normalize_timestamp(now))


def evaluable_mask(df: pd.DataFrame, horizon: Horizon, now: pd.Timestamp | None = None) -> pd.Series:
    """
    Вход: df после build_labels(), horizon, now (иначе последняя observation_time)
    Выход: маска строк для метрик - то же, что trainable_mask() в момент now
    """
    return trainable_mask(df, df["observation_time"].max() if now is None else now, horizon)


def check_horizon(horizon: str) -> None:
    """
    Вход: horizon
    Выход: None; неизвестный горизонт - ValueError
    """
    if horizon not in HORIZONS:
        raise ValueError(f"horizon={horizon!r}, ожидается один из {HORIZONS}")
