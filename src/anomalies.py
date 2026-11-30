from io import StringIO

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

CLEAN_FEATURES = [
    "return_1h", "return_4h", "return_1d", "peer_banks_return_1h", "peer_relative_lag_1h", "tod_volume_ratio",
    "return_from_day_open", "opening_gap", "ofz_curve_slope_10y_1y", "key_rate_pct", "rsi_14", "natr_14",
]
COLS = ["ret_n", "gap_first", "log_vol"]
IF_COLS = COLS + ["return_4h", "natr_14", "peer_relative_lag_1h", "log_gap"]


def errors(df: pd.DataFrame) -> pd.Series:
    """
    Вход: df со свечами акций (у индексов объёма нет, их убрать заранее)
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
    Вход: df, bounds из fit_clip(), drop_errors - убрать ошибки данных
    Выход: копия с колонками bounds, обрезанными по квантилям тикера; для нового тикера - медиана границ
    """
    df = df[~errors(df)].copy() if drop_errors else df.copy()
    cols = list(bounds["lo"].columns)
    lo, hi = (b.reindex(df["ticker"]).fillna(b.median()).to_numpy() for b in (bounds["lo"], bounds["hi"]))
    df[cols] = df[cols].clip(lo, hi, axis=1)

    return df


class AnomalyCleaner:
    """
    Вход: cols - обрезаемые признаки, q - квантили
    Выход: fit / transform как fit_clip() / clip(); to_dict / from_dict - сохранение границ вместе с моделью
    """

    def __init__(self, cols: list[str], q: tuple[float, float] = (0.005, 0.995)):
        self.cols, self.q = list(cols), tuple(q)

    def fit(self, d: pd.DataFrame) -> "AnomalyCleaner":
        """
        Вход: d - обучающая часть
        Выход: self с границами lo_, hi_ из fit_clip()
        """
        b = fit_clip(d, self.cols, self.q)
        self.lo_, self.hi_ = b["lo"], b["hi"]
        return self

    def transform(self, d: pd.DataFrame, drop_errors: bool = False) -> pd.DataFrame:
        """
        Вход: d, drop_errors
        Выход: clip() по сохранённым границам
        """
        return clip(d, {"lo": self.lo_, "hi": self.hi_}, drop_errors)

    def to_dict(self) -> dict:
        """
        Вход: -
        Выход: границы в JSON-совместимом словаре для метаданных модели
        """
        return {"type": "ticker_winsorization", "cols": self.cols, "q": list(self.q), "lo": self.lo_.to_json(orient="split"), "hi": self.hi_.to_json(orient="split")}

    @classmethod
    def from_dict(cls, value: dict) -> "AnomalyCleaner":
        """
        Вход: value из to_dict()
        Выход: AnomalyCleaner с восстановленными границами
        """
        obj = cls(value["cols"], value["q"])
        obj.lo_ = pd.read_json(StringIO(value["lo"]), orient="split")
        obj.hi_ = pd.read_json(StringIO(value["hi"]), orient="split")
        return obj


class AnomalyDetectors:
    """
    Вход: threshold - порог робастного z-score, seed, n_jobs
    Выход: fit(train) - медианы, MAD и IQR по тикеру и IsolationForest с долей аномалий как у z-score;
           flags(frame) - statistical_score, statistical, isolation_forest_score, isolation_forest; новый тикер - медианы по тикерам
    """

    def __init__(self, threshold: float = 3.5, seed: int = 0, n_jobs: int = 4):
        self.threshold, self.seed, self.n_jobs = threshold, seed, n_jobs

    @staticmethod
    def inputs(df: pd.DataFrame) -> pd.DataFrame:
        """
        Вход: df со свечами
        Выход: IF_COLS из anomaly_features() в порядке строк df
        """
        return anomaly_features(df.sort_values(["ticker", "begin"], kind="stable"))[IF_COLS].reindex(df.index)

    @staticmethod
    def align(stats: pd.DataFrame, ticker: pd.Series) -> pd.DataFrame:
        """
        Вход: stats - статистики по тикеру, ticker - тикер каждой строки
        Выход: статистики для каждой строки; новый тикер - медиана по тикерам
        """
        return stats.reindex(ticker).fillna(stats.median()).set_axis(ticker.index)

    def robust_score(self, x: pd.DataFrame, ticker: pd.Series) -> pd.Series:
        """
        Вход: x - inputs(), ticker
        Выход: максимальный |z| по COLS через медиану и MAD train
        """
        med = self.align(self.median[COLS], ticker)
        mad = self.align(self.mad, ticker).replace(0, np.nan)
        return ((x[COLS] - med) / (1.4826 * mad)).abs().max(axis=1).fillna(0)

    def scaled(self, x: pd.DataFrame, ticker: pd.Series) -> pd.DataFrame:
        """
        Вход: x - inputs(), ticker
        Выход: x, отмасштабированный медианой и IQR train, в [-50, 50]
        """
        return ((x - self.align(self.median, ticker)) / self.align(self.iqr, ticker)).fillna(0).clip(-50, 50)

    def fit(self, train: pd.DataFrame, contamination: float | None = None) -> "AnomalyDetectors":
        """
        Вход: train, contamination - доля аномалий (иначе доля флагов z-score)
        Выход: self с медианами, MAD, IQR и обученным IsolationForest
        """
        x = self.inputs(train)
        g = x.groupby(train["ticker"])
        self.median = g.median()
        self.iqr = g.quantile(0.75) - g.quantile(0.25)
        self.mad = (x[COLS] - self.align(self.median[COLS], train["ticker"])).abs().groupby(train["ticker"]).median()

        self.contamination = float((self.robust_score(x, train["ticker"]) > self.threshold).mean()) if contamination is None else float(contamination)
        self.forest = IsolationForest(n_estimators=300, contamination=self.contamination, random_state=self.seed, n_jobs=self.n_jobs)
        self.forest.fit(self.scaled(x, train["ticker"]))

        return self

    def flags(self, frame: pd.DataFrame) -> pd.DataFrame:
        """
        Вход: frame - любые свечи
        Выход: statistical_score, statistical, isolation_forest_score, isolation_forest
        """
        x = self.inputs(frame)
        score = self.robust_score(x, frame["ticker"])
        s = self.scaled(x, frame["ticker"])

        return pd.DataFrame({
            "statistical_score": score,
            "statistical": score > self.threshold,
            "isolation_forest_score": -self.forest.score_samples(s),
            "isolation_forest": self.forest.predict(s) == -1,
        }, index=frame.index)


def stat_anomalies(df: pd.DataFrame, thr: float = 3.5) -> pd.Series:
    """
    Вход: df после anomaly_features(), thr - порог робастного z-score
    Выход: маска - |z| > thr хотя бы по одному из COLS, z через медиану и MAD по тикеру
    """
    med = df.groupby("ticker")[COLS].transform("median")
    mad = (df[COLS] - med).abs().groupby(df["ticker"]).transform("median").replace(0, np.nan)
    z = (df[COLS] - med) / (1.4826 * mad)

    return (z.abs() > thr).any(axis=1)


def ml_anomalies(df: pd.DataFrame, contamination: float, seed: int = 0) -> pd.Series:
    """
    Вход: df - только обучающая часть, contamination - доля аномалий, seed
    Выход: маска аномалий IsolationForest из AnomalyDetectors
    """
    return AnomalyDetectors(seed=seed).fit(df, contamination=contamination).flags(df)["isolation_forest"]
