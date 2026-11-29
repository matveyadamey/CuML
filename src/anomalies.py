import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

COLS = ["ret_n", "gap_first", "log_vol"]
IF_COLS = COLS + ["return_4h", "natr_14", "peer_relative_lag_1h", "log_gap"]


def errors(df: pd.DataFrame) -> pd.Series:
    """
    Вход: df со свечами
    Выход: маска ошибок данных - close вне [low, high], объём <= 0, дубли (ticker, begin)
    """
    return (df["close"] > df["high"] * 1.0001) | (df["close"] < df["low"] * 0.9999) | (df["volume"] <= 0) | df.duplicated(["ticker", "begin"])


def anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: df, отсортированный по (ticker, begin)
    Выход: копия с gap_hours, ret_n - доходность за час / √разрыва внутри дня, gap_first - гэп первой свечи дня, log_vol, log_gap
    """
    df = df.copy()
    prev = df.groupby("ticker")["begin"].shift()
    df["gap_hours"] = (df["begin"] - prev).dt.total_seconds() / 3600
    same_day = df["begin"].dt.normalize() == prev.dt.normalize()

    df["ret_n"] = (df["return_1h"] / np.sqrt(df["gap_hours"].where(df["gap_hours"] > 0))).where(same_day)
    df["gap_first"] = df["opening_gap"].where(~same_day)
    df["log_vol"] = np.log(df["tod_volume_ratio"].where(df["tod_volume_ratio"] > 0))
    df["log_gap"] = np.log1p(df["gap_hours"])

    return df.replace([np.inf, -np.inf], np.nan)


def stat_anomalies(df: pd.DataFrame, thr: float = 3.5) -> pd.Series:
    """
    Вход: df после anomaly_features, thr - порог робастного z-score
    Выход: маска - |z| > thr хотя бы по одному из COLS, z через медиану и MAD по тикеру
    """
    med = df.groupby("ticker")[COLS].transform("median")
    mad = (df[COLS] - med).abs().groupby(df["ticker"]).transform("median").replace(0, np.nan)
    z = (df[COLS] - med) / (1.4826 * mad)

    return (z.abs() > thr).any(axis=1)


def ml_anomalies(df: pd.DataFrame, contamination: float, seed: int = 0) -> pd.Series:
    """
    Вход: df после anomaly_features, contamination - доля аномалий, seed
    Выход: маска аномалий IsolationForest на IF_COLS, отмасштабированных медианой и IQR по тикеру
    """
    g = df[IF_COLS].groupby(df["ticker"])
    X = ((df[IF_COLS] - g.transform("median")) / (g.transform("quantile", 0.75) - g.transform("quantile", 0.25))).fillna(0).clip(-50, 50)
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed, n_jobs=-1).fit(X)

    return pd.Series(iso.predict(X) == -1, index=df.index)


def anomaly_type(df: pd.DataFrame, anom: pd.Series) -> pd.Series:
    """
    Вход: df с gap_hours, anom - маска аномалий
    Выход: normal | market_shock - в этот час аномальны >= 3 и >= половины бумаг | illiquid_gap - разрыв > 24 ч | single_stock
    """
    n_anom = anom.groupby(df["begin"]).transform("sum")
    n_act = df.groupby("begin")["ticker"].transform("count")
    shock = (n_anom >= 3) & (n_anom >= 0.5 * n_act)

    return pd.Series(np.select([~anom, shock, df["gap_hours"] > 24], ["normal", "market_shock", "illiquid_gap"], "single_stock"), index=df.index)


def fit_clip(df: pd.DataFrame, cols: list[str], q: tuple[float, float] = (0.005, 0.995)) -> dict[str, pd.DataFrame]:
    """
    Вход: df - обучающая часть, cols, q - квантили
    Выход: {lo, hi} - квантили cols по тикеру, без ошибок данных
    """
    g = df[~errors(df)].groupby("ticker")[cols]
    return {"lo": g.quantile(q[0]), "hi": g.quantile(q[1])}


def clip(df: pd.DataFrame, bounds: dict[str, pd.DataFrame], drop_errors: bool = False) -> pd.DataFrame:
    """
    Вход: df, bounds из fit_clip, drop_errors - убрать ошибки данных
    Выход: копия с колонками bounds, обрезанными по квантилям тикера; для нового тикера - медиана границ
    """
    df = df[~errors(df)].copy() if drop_errors else df.copy()
    cols = list(bounds["lo"].columns)
    lo, hi = (b.reindex(df["ticker"]).fillna(b.median()).to_numpy() for b in (bounds["lo"], bounds["hi"]))
    df[cols] = df[cols].clip(lo, hi, axis=1)

    return df
