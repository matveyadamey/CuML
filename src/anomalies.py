"""Matvey's anomaly API (main 33ffe45) with persisted train/holdout state.

The upstream notebook and extracted functions share one implementation here.
Real shocks are retained. The intervention is feature winsorization, not deletion.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

CLEAN_FEATURES = ['return_1h', 'return_4h', 'return_1d', 'peer_banks_return_1h',
                  'peer_relative_lag_1h', 'tod_volume_ratio', 'return_from_day_open',
                  'opening_gap', 'ofz_curve_slope_10y_1y', 'key_rate_pct', 'rsi_14', 'natr_14']
COLS = ['ret_n', 'gap_first', 'log_vol']
IF_COLS = COLS + ['return_4h', 'natr_14', 'peer_relative_lag_1h', 'log_gap']


def errors(df: pd.DataFrame) -> pd.Series:
    """Upstream error mask; indices with undefined volume must be excluded first."""
    return ((df['close'] > df['high'] * 1.0001) | (df['close'] < df['low'] * 0.9999)
            | (df['volume'] <= 0) | df.duplicated(['ticker', 'begin']))


def anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Upstream causal anomaly inputs; caller supplies ticker/begin order."""
    df = df.copy()
    prev = df.groupby('ticker')['begin'].shift()
    df['gap_hours'] = (df['begin'] - prev).dt.total_seconds() / 3600
    same_day = df['begin'].dt.normalize() == prev.dt.normalize()
    df['ret_n'] = (df['return_1h'] / np.sqrt(df['gap_hours'].where(df['gap_hours'] > 0))).where(same_day)
    df['gap_first'] = df['opening_gap'].where(~same_day)
    df['log_vol'] = np.log(df['tod_volume_ratio'].where(df['tod_volume_ratio'] > 0))
    df['log_gap'] = np.log1p(df['gap_hours'])
    return df.replace([np.inf, -np.inf], np.nan)


def anomaly_type(df: pd.DataFrame, anom: pd.Series) -> pd.Series:
    """normal, market_shock, illiquid_gap or single_stock, as in upstream."""
    n_anom = anom.groupby(df['begin']).transform('sum')
    n_act = df.groupby('begin')['ticker'].transform('count')
    shock = (n_anom >= 3) & (n_anom >= .5 * n_act)
    return pd.Series(np.select([~anom, shock, df['gap_hours'] > 24],
                               ['normal', 'market_shock', 'illiquid_gap'], 'single_stock'), index=df.index)


def fit_clip(df: pd.DataFrame, cols: list[str], q=(.005, .995)) -> dict[str, pd.DataFrame]:
    """Estimate the upstream per-ticker quantiles on training rows only."""
    valid = df.loc[~errors(df)]
    if valid.empty:
        raise ValueError('No valid training rows for winsorization')
    groups = valid.groupby('ticker')[cols]
    return {'lo': groups.quantile(q[0]), 'hi': groups.quantile(q[1])}


def clip(df: pd.DataFrame, bounds: dict[str, pd.DataFrame], drop_errors=False) -> pd.DataFrame:
    """Apply upstream saved bounds; unseen tickers use median training bounds."""
    df = df.loc[~errors(df)].copy() if drop_errors else df.copy()
    cols = list(bounds['lo'].columns)
    lo, hi = (b.reindex(df['ticker']).fillna(b.median()).to_numpy() for b in (bounds['lo'], bounds['hi']))
    df[cols] = df[cols].clip(lo, hi, axis=1)
    return df


class AnomalyCleaner:
    """Per-ticker train quantiles from Matvey's experiment; no prices/labels clipped."""
    def __init__(self, cols, q=(0.005, 0.995)):
        self.cols, self.q = list(cols), tuple(q)

    def fit(self, d):
        bounds = fit_clip(d, self.cols, self.q)
        self.lo_, self.hi_ = bounds['lo'], bounds['hi']
        return self

    def transform(self, d, drop_errors=False):
        return clip(d, {'lo': self.lo_, 'hi': self.hi_}, drop_errors)

    def to_dict(self):
        return {'type': 'ticker_winsorization', 'cols': self.cols, 'q': list(self.q),
                'lo': self.lo_.to_json(orient='split'), 'hi': self.hi_.to_json(orient='split')}

    @classmethod
    def from_dict(cls, value):
        from io import StringIO
        if value['type'] != 'ticker_winsorization':
            raise ValueError('Unknown preprocessing type')
        obj = cls(value['cols'], value['q'])
        obj.lo_ = pd.read_json(StringIO(value['lo']), orient='split')
        obj.hi_ = pd.read_json(StringIO(value['hi']), orient='split')
        return obj


class AnomalyDetectors:
    """Robust MAD flags and equally frequent IsolationForest flags on train."""
    def __init__(self, threshold=3.5, seed=0, n_jobs=4):
        self.threshold, self.seed, self.n_jobs = threshold, seed, n_jobs

    @staticmethod
    def inputs(df):
        return anomaly_features(df.sort_values(['ticker', 'begin'], kind='stable'))[IF_COLS].reindex(df.index)

    @staticmethod
    def _align(stats, ticker):
        return stats.reindex(ticker).fillna(stats.median()).set_axis(ticker.index)

    def _robust_score(self, x, ticker):
        median = self._align(self.median[COLS], ticker)
        mad = self._align(self.mad, ticker).replace(0, np.nan)
        return ((x[COLS] - median) / (1.4826 * mad)).abs().max(axis=1).fillna(0)

    def _scaled(self, x, ticker):
        median = self._align(self.median, ticker)
        scale = self._align(self.iqr, ticker)
        return ((x - median) / scale).fillna(0).clip(-50, 50)

    def fit(self, train, contamination=None):
        x = self.inputs(train)
        groups = x.groupby(train['ticker'])
        self.median = groups.median()
        self.iqr = groups.quantile(.75) - groups.quantile(.25)
        absolute = (x[COLS] - self._align(self.median[COLS], train['ticker'])).abs()
        self.mad = absolute.groupby(train['ticker']).median()
        rate = float((self._robust_score(x, train['ticker']) > self.threshold).mean()) if contamination is None else float(contamination)
        if not 0 < rate <= .5:
            raise ValueError(f'Robust anomaly share {rate:g} cannot define IsolationForest contamination')
        self.contamination = rate
        self.forest = IsolationForest(n_estimators=300, contamination=rate,
                                      random_state=self.seed, n_jobs=self.n_jobs)
        self.forest.fit(self._scaled(x, train['ticker']))
        return self

    def flags(self, frame):
        x = self.inputs(frame)
        score = self._robust_score(x, frame['ticker'])
        scaled = self._scaled(x, frame['ticker'])
        return pd.DataFrame({'statistical_score': score, 'statistical': score > self.threshold,
                             'isolation_forest_score': -self.forest.score_samples(scaled),
                             'isolation_forest': self.forest.predict(scaled) == -1}, index=frame.index)


def stat_anomalies(df: pd.DataFrame, thr: float = 3.5) -> pd.Series:
    """Standalone training-only robust flags from the upstream API."""
    med = df.groupby('ticker')[COLS].transform('median')
    mad = (df[COLS] - med).abs().groupby(df['ticker']).transform('median').replace(0, np.nan)
    z = (df[COLS] - med) / (1.4826 * mad)
    return (z.abs() > thr).any(axis=1)


def ml_anomalies(df: pd.DataFrame, contamination: float, seed: int = 0) -> pd.Series:
    """Standalone training-only IF flags; never call this to refit on val/test."""
    detector = AnomalyDetectors(seed=seed).fit(df, contamination=contamination)
    return detector.flags(df)['isolation_forest']
