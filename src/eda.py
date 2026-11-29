"""
EDA и feature engineering для датасета банковского сектора Мосбиржи.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OneHotEncoder
from numpy.lib.stride_tricks import sliding_window_view

from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
import pmdarima as pm
from arch import arch_model


class DatasetEDA:
    """EDA и генерация признаков для датасета банковского сектора."""

    SERVICE_COLS = [
        "ticker", "sec_name", "issuer_id", "share_class",
        "source_ticker", "instrument_switch",
        "begin", "end", "observation_time", "date", "year", "hour",
        "observed_at", "revision_observed_at", "revision_count",
        "ohlc_is_valid", "price_scale_factor",
        "fundamental_year", "fundamental_available_from",
        "fundamental_report_date", "fundamental_availability_basis",
        "fundamental_net_profit_definition", "fundamental_source_url",
        "fundamental_report_url", "fundamental_revision_count",
        "fundamental_is_missing", "fundamental_historical_vintage_verified",
        "imoex_is_missing", "moexfn_is_missing",
    ]

    def __init__(self, df: pd.DataFrame, ticker_col: str = "ticker"):
        """Сохраняет датафрейм, сортирует по тикеру и времени."""
        self.df = df.copy()
        self.ticker_col = ticker_col
        self.cat_cols = [
            "ticker", "sec_name", "issuer_id", "share_class",
            "source_ticker", "instrument_switch",
        ]
        self.df["begin"] = pd.to_datetime(self.df["begin"], errors="coerce")
        self.df = self.df.sort_values([ticker_col, "begin"]).reset_index(drop=True)
        self.arima_orders: dict[str, tuple[int, int]] = {}

    def basic_info(self) -> None:
        """Печатает размер, число тикеров, типы."""
        print(f"{self.df.shape[0]:,} строк × {self.df.shape[1]:,} колонок, "
              f"{self.df[self.ticker_col].nunique()} тикеров")
        print(self.df.dtypes.value_counts())

    def missing_values_report(self, top_n: int = 20) -> pd.DataFrame:
        """Возвращает таблицу пропусков по колонкам."""
        miss = self.df.isna().mean().sort_values(ascending=False)
        return pd.DataFrame({
            "missing_share": miss,
            "missing_count": self.df.isna().sum(),
        }).head(top_n)

    def plot_missing_heatmap(self, top_n: int = 40) -> None:
        """Строит heatmap пропусков по топ-N колонкам."""
        top_cols = self.df.isna().mean().sort_values(ascending=False).head(top_n).index
        plt.figure(figsize=(14, 6))
        sns.heatmap(self.df[top_cols].isna(), cbar=False, yticklabels=False)
        plt.title(f"Пропуски: топ-{top_n} колонок")
        plt.tight_layout()
        plt.show()

    def categorical_summary(self) -> None:
        """Печатает число уникальных значений для категориальных колонок."""
        for col in self.cat_cols:
            if col in self.df.columns:
                print(f"  {col}: {self.df[col].nunique()} уникальных")

    def plot_ticker_distribution(self) -> None:
        """Строит bar chart распределения строк по тикерам."""
        counts = self.df[self.ticker_col].value_counts()
        plt.figure(figsize=(12, 4))
        counts.plot(kind="bar")
        plt.title("Количество часовых строк по тикерам")
        plt.tight_layout()
        plt.show()

    def check_time_coverage(self, date_col: str = "begin") -> None:
        """Печатает временной диапазон и число дубликатов по (ticker, begin)."""
        print(f"  диапазон: {self.df[date_col].min()} — {self.df[date_col].max()}")
        print(f"  дубликатов по ({self.ticker_col}, {date_col}): "
              f"{self.df.duplicated(subset=[self.ticker_col, date_col]).sum()}")

    def describe_numeric(self, top_n: int = 20) -> pd.DataFrame:
        """Возвращает describe по числовым колонкам, топ по range."""
        num = self.df.select_dtypes(include=[np.number])
        desc = num.describe().T
        desc["range"] = desc["max"] - desc["min"]
        return desc.sort_values("range", ascending=False).head(top_n)

    def encode_categoricals(
        self,
        ohe_cols: Optional[Sequence[str]] = None,
        drop_first: bool = True,
    ) -> pd.DataFrame:
        """One-Hot Encoding для низкокардинальных колонок."""
        if ohe_cols is None:
            ohe_cols = ["share_class", "instrument_switch"]
        ohe_cols = [c for c in ohe_cols if c in self.df.columns]
        enc = OneHotEncoder(
            sparse_output=False,
            drop="first" if drop_first else None,
            handle_unknown="ignore",
        )
        arr = enc.fit_transform(self.df[ohe_cols].astype(str))
        new_cols = enc.get_feature_names_out(ohe_cols)
        self.df = pd.concat(
            [self.df, pd.DataFrame(arr, columns=new_cols, index=self.df.index)],
            axis=1,
        )
        return self.df

    def add_cyclical_time(self) -> pd.DataFrame:
        """Добавляет sin/cos часа и дня недели."""
        hour = self.df["begin"].dt.hour + self.df["begin"].dt.minute / 60.0
        dow = self.df["begin"].dt.dayofweek
        self.df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        self.df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        self.df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        self.df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
        return self.df

    def select_arima_orders(
        self,
        ret_col: str = "return_1h",
        max_p: int = 3,
        max_q: int = 3,
    ) -> None:
        """Подбирает ARMA(p,q) по AIC для каждого тикера, сохраняет в self.arima_orders."""
        for tic, g in self.df.groupby(self.ticker_col):
            y = g[ret_col].replace([np.inf, -np.inf], np.nan).dropna().values
            if len(y) < 200:
                self.arima_orders[tic] = (1, 1)
                continue
            m = pm.auto_arima(
                y, start_p=0, start_q=0,
                max_p=max_p, max_q=max_q,
                d=0, seasonal=False,
                information_criterion="aic",
                stepwise=True, suppress_warnings=True, error_action="ignore",
            )
            self.arima_orders[tic] = (m.order[0], m.order[2])
        print(f"ARMA-порядки выбраны для {len(self.arima_orders)} тикеров.")

    @staticmethod
    def _arma_filter(y: np.ndarray, ar: np.ndarray, ma: np.ndarray, const: float):
        """Рекурсивная фильтрация ARMA по фиксированным параметрам."""
        n = len(y)
        p, q = len(ar), len(ma)
        fc = np.empty(n)
        resid = np.zeros(n)
        fc[0] = const
        resid[0] = y[0] - fc[0]
        for t in range(1, n):
            pred = const
            for i in range(p):
                if t - i - 1 >= 0:
                    pred += ar[i] * y[t - i - 1]
            for j in range(q):
                if t - j - 1 >= 0:
                    pred += ma[j] * resid[t - j - 1]
            fc[t] = pred
            resid[t] = y[t] - pred
        return fc, resid

    def add_statistical_features(
        self,
        ret_col: str = "return_1h",
        exog_col: str = "imoex_return_1h",
        refit_bars: int = 1000,
        diag_window: int = 250,
        garch_window: int = 500,
        season_period: int = 9,
    ) -> pd.DataFrame:
        """Добавляет ARMA, SARIMAX(beta), GARCH, диагностику на refit-точках."""
        if not self.arima_orders:
            self.select_arima_orders(ret_col=ret_col)

        new_cols = [
            "arma_forecast_1h", "arma_resid", "arma_resid_zscore",
            "arma_ar1", "arma_ma1", "arma_aic",
            "sarimax_forecast_1h", "sarimax_resid", "sarimax_exog_beta",
            "garch_cond_vol", "garch_forecast_1h", "garch_alpha", "garch_beta",
            "adf_pvalue", "kpss_pvalue", "hurst_exponent",
            "autocorr_lag1", "autocorr_lag5", "autocorr_lag20",
            "stl_trend", "stl_seasonal", "stl_resid",
        ]
        for c in new_cols:
            self.df[c] = np.nan

        for tic, g in self.df.groupby(self.ticker_col):
            g = g.sort_values("begin")
            y = g[ret_col].replace([np.inf, -np.inf], np.nan).values
            exog = g[exog_col].values if exog_col in g.columns else None
            n = len(y)
            if n < refit_bars + 10:
                continue

            p, q = self.arima_orders.get(tic, (1, 1))

            for start in range(refit_bars, n, refit_bars):
                end = min(start + refit_bars, n)
                y_train = y[start - refit_bars:start]
                if np.isnan(y_train).sum() > refit_bars * 0.5:
                    continue

                fit_ar = ARIMA(y_train, order=(p, 0, q), trend="c").fit(
                    method_kwargs={"maxiter": 50}
                )
                ar = np.asarray(fit_ar.arparams) if p > 0 else np.array([])
                ma = np.asarray(fit_ar.maparams) if q > 0 else np.array([])
                const = float(fit_ar.params[0]) if fit_ar.params.ndim else 0.0
                fc_all, resid_all = self._arma_filter(y, ar, ma, const)

                beta = np.nan
                sarimax_fc = np.full(end - start, np.nan)
                sarimax_res = np.full(end - start, np.nan)
                if exog is not None:
                    sx = ARIMA(
                        y_train, order=(p, 0, q), trend="c",
                        exog=exog[start - refit_bars:start],
                    ).fit(method_kwargs={"maxiter": 50})
                    beta = float(sx.params[-1])
                    sx_fc = sx.get_forecast(
                        steps=end - start,
                        exog=exog[start:end].reshape(-1, 1),
                    ).predicted_mean
                    sarimax_fc = np.asarray(sx_fc)
                    sarimax_res = y[start:end] - sarimax_fc

                garch_vol = np.full(end - start, np.nan)
                garch_fc = np.full(end - start, np.nan)
                garch_a, garch_b = np.nan, np.nan
                if len(y_train) >= garch_window:
                    y_g = np.clip(y_train[-garch_window:], -0.1, 0.1) * 100
                    am = arch_model(y_g, vol="GARCH", p=1, q=1, dist="normal")
                    res = am.fit(disp="off", show_warning=False, update_freq=0)
                    cond_vol = res.conditional_volatility / 100
                    garch_a = float(res.params["alpha[1]"])
                    garch_b = float(res.params["beta[1]"])
                    f = res.forecast(horizon=1, start=None, reindex=False)
                    garch_vol[:] = cond_vol[-1] if len(cond_vol) else np.nan
                    garch_fc[:] = np.sqrt(f.variance.values[-1, 0]) / 100

                y_diag = y_train[-diag_window:]
                adf_p = adfuller(y_diag, autolag="AIC")[1]
                kpss_p = kpss(y_diag, regression="c", nlags="auto")[1]

                hurst = np.nan
                lags = np.arange(2, min(diag_window // 2, 100))
                rs = []
                for lag in lags:
                    chunks = len(y_diag) // lag
                    if chunks < 2:
                        continue
                    rs_lag = []
                    for k in range(chunks):
                        seg = y_diag[k * lag:(k + 1) * lag]
                        dev = np.cumsum(seg - seg.mean())
                        R = dev.max() - dev.min()
                        S = seg.std()
                        if S > 0:
                            rs_lag.append(R / S)
                    if rs_lag:
                        rs.append(np.mean(rs_lag))
                if len(rs) > 2:
                    hurst = np.polyfit(np.log(lags[:len(rs)]), np.log(rs), 1)[0]

                ac = acf(y_diag, nlags=20, fft=True)
                ac1, ac5, ac20 = float(ac[1]), float(ac[5]), float(ac[20])

                stl_trend = stl_seasonal = stl_resid = np.nan
                if len(y_diag) >= 2 * season_period:
                    stl = STL(y_diag, period=season_period, robust=True).fit()
                    stl_trend = float(stl.trend[-1])
                    stl_seasonal = float(stl.seasonal[-1])
                    stl_resid = float(stl.resid[-1])

                idx = g.index[start:end]
                self.df.loc[idx, "arma_forecast_1h"] = fc_all[start:end]
                self.df.loc[idx, "arma_resid"] = resid_all[start:end]
                self.df.loc[idx, "sarimax_forecast_1h"] = sarimax_fc
                self.df.loc[idx, "sarimax_resid"] = sarimax_res
                self.df.loc[idx, "sarimax_exog_beta"] = beta
                self.df.loc[idx, "garch_cond_vol"] = garch_vol
                self.df.loc[idx, "garch_forecast_1h"] = garch_fc
                self.df.loc[idx, "garch_alpha"] = garch_a
                self.df.loc[idx, "garch_beta"] = garch_b
                self.df.loc[idx, "adf_pvalue"] = adf_p
                self.df.loc[idx, "kpss_pvalue"] = kpss_p
                self.df.loc[idx, "hurst_exponent"] = hurst
                self.df.loc[idx, "autocorr_lag1"] = ac1
                self.df.loc[idx, "autocorr_lag5"] = ac5
                self.df.loc[idx, "autocorr_lag20"] = ac20
                self.df.loc[idx, "stl_trend"] = stl_trend
                self.df.loc[idx, "stl_seasonal"] = stl_seasonal
                self.df.loc[idx, "stl_resid"] = stl_resid
                self.df.loc[idx, "arma_ar1"] = ar[0] if len(ar) else np.nan
                self.df.loc[idx, "arma_ma1"] = ma[0] if len(ma) else np.nan
                self.df.loc[idx, "arma_aic"] = float(fit_ar.aic)

        self.df["arma_resid_zscore"] = (
            self.df.groupby(self.ticker_col)["arma_resid"]
            .transform(lambda s: (s - s.rolling(50).mean()) / (s.rolling(50).std() + 1e-9))
        )
        print(f"Статистические признаки добавлены ({len(new_cols)} колонок).")
        return self.df

    @staticmethod
    def _aroon(h: np.ndarray, l: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Считает Aroon Up и Aroon Down по окну n."""
        hw = sliding_window_view(h, n)
        lw = sliding_window_view(l, n)
        up = 100 * (n - 1 - np.argmax(hw, axis=1)) / (n - 1)
        dn = 100 * (n - 1 - np.argmin(lw, axis=1)) / (n - 1)
        pad = np.full(n - 1, np.nan)
        return np.concatenate([pad, up]), np.concatenate([pad, dn])

    @staticmethod
    def _supertrend(c: pd.Series, upper: pd.Series, lower: pd.Series) -> pd.Series:
        """Направление Supertrend (+1/-1) по последовательности close и полос."""
        direction = pd.Series(1, index=c.index)
        for i in range(1, len(c)):
            if c.iloc[i] > upper.iloc[i - 1]:
                direction.iloc[i] = 1
            elif c.iloc[i] < lower.iloc[i - 1]:
                direction.iloc[i] = -1
            else:
                direction.iloc[i] = direction.iloc[i - 1]
        return direction

    def _tech_per_ticker(self, g: pd.DataFrame) -> pd.DataFrame:
        """Считает технические индикаторы для одного тикера."""
        g = g.sort_values("begin").copy()
        o, h, l, c, v = g["open"], g["high"], g["low"], g["close"], g["volume"]
        eps = 1e-12

        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        g["macd"] = macd
        g["macd_signal"] = macd.ewm(span=9, adjust=False).mean()
        g["macd_hist"] = g["macd"] - g["macd_signal"]
        ema20 = c.ewm(span=20, adjust=False).mean()
        g["ema_slope"] = ema20.diff(3) / (ema20.shift(3).abs() + eps)

        aroon_up, aroon_dn = self._aroon(h.values.astype(float), l.values.astype(float), 25)
        g["aroon_up"], g["aroon_down"] = aroon_up, aroon_dn
        g["aroon_osc"] = aroon_up - aroon_dn

        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        g["vortex_plus"] = (h - l.shift(1)).abs().rolling(14).sum() / (tr.rolling(14).sum() + eps)
        g["vortex_minus"] = (l - h.shift(1)).abs().rolling(14).sum() / (tr.rolling(14).sum() + eps)

        ema1 = c.ewm(span=15, adjust=False).mean()
        ema2 = ema1.ewm(span=15, adjust=False).mean()
        ema3 = ema2.ewm(span=15, adjust=False).mean()
        g["trix"] = ema3.pct_change(1) * 100

        low14, high14 = l.rolling(14).min(), h.rolling(14).max()
        g["stoch_k"] = 100 * (c - low14) / (high14 - low14 + eps)
        g["stoch_d"] = g["stoch_k"].rolling(3).mean()
        g["williams_r"] = -100 * (high14 - c) / (high14 - low14 + eps)

        tp = (h + l + c) / 3
        sma_tp = tp.rolling(20).mean()
        mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
        g["cci"] = (tp - sma_tp) / (0.015 * mad + eps)

        mf = tp * v
        pos = mf.where(tp > tp.shift(1), 0).rolling(14).sum()
        neg = mf.where(tp < tp.shift(1), 0).rolling(14).sum()
        g["mfi"] = 100 - 100 / (1 + pos / (neg + eps))

        diff_c = c.diff()
        g["tsi"] = 100 * diff_c.ewm(span=25, adjust=False).mean() / (
            diff_c.abs().ewm(span=25, adjust=False).mean() + eps
        )

        bp = c - pd.concat([l, c.shift(1)], axis=1).min(axis=1)
        tr_uo = pd.concat([h, c.shift(1)], axis=1).max(axis=1) - pd.concat(
            [l, c.shift(1)], axis=1
        ).min(axis=1)
        a7 = bp.rolling(7).sum() / (tr_uo.rolling(7).sum() + eps)
        a14 = bp.rolling(14).sum() / (tr_uo.rolling(14).sum() + eps)
        a28 = bp.rolling(28).sum() / (tr_uo.rolling(28).sum() + eps)
        g["ultimate_osc"] = 100 * (4 * a7 + 2 * a14 + a28) / 7

        mfm = ((c - l) - (h - c)) / (h - l + eps)
        g["cmf"] = (mfm * v).rolling(20).sum() / (v.rolling(20).sum() + eps)

        ema13 = c.ewm(span=13, adjust=False).mean()
        g["elder_bull"] = h - ema13
        g["elder_bear"] = l - ema13

        mid = (h + l) / 2
        mm, mx = mid.rolling(10).min(), mid.rolling(10).max()
        x = (2 * ((mid - mm) / (mx - mm + eps) - 0.5)).clip(-0.999, 0.999)
        g["fisher"] = 0.5 * np.log((1 + x) / (1 - x))

        g["donchian_pos"] = (c - l.rolling(20).min()) / (
            h.rolling(20).max() - l.rolling(20).min() + eps
        )
        kc_mid = c.ewm(span=20, adjust=False).mean()
        kc_atr = (h - l).rolling(20).mean()
        g["keltner_pos"] = (c - kc_mid) / (2 * kc_atr + eps)
        g["parkinson_vol"] = np.sqrt(
            (1 / (4 * np.log(2))) * (np.log(h / l + eps) ** 2).rolling(20).mean()
        )
        log_ho = np.log(h / o + eps)
        log_lo = np.log(l / o + eps)
        log_co = np.log(c / o + eps)
        log_oc_prev = np.log(o / c.shift(1) + eps)
        sigma_o = log_oc_prev.rolling(20).var()
        sigma_c = log_co.rolling(20).var()
        sigma_rs = (log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)).rolling(20).mean()
        g["yang_zhang_vol"] = np.sqrt(sigma_o + 0.5 * sigma_rs + sigma_c)

        atr14 = tr.rolling(14).mean()
        hl2 = (h + l) / 2
        upper = hl2 + 3 * atr14
        lower = hl2 - 3 * atr14
        g["supertrend_dir"] = self._supertrend(c, upper, lower)

        g["obv"] = (np.sign(c.diff()) * v).cumsum()
        g["obv_slope"] = g["obv"].diff(5) / (g["obv"].shift(5).abs() + eps)
        vwap = (tp * v).cumsum() / (v.cumsum() + eps)
        g["vwap_dist"] = (c - vwap) / (atr14 + eps)
        g["volume_delta"] = v * (2 * (c - l) / (h - l + eps) - 1)
        g["force_index"] = c.diff() * v
        g["emv"] = ((h + l) / 2 - (h.shift(1) + l.shift(1)) / 2) * (h - l) / (v + eps)
        if "value" in g.columns:
            g["amihud"] = c.pct_change().abs() / (g["value"] + eps)
        ret = c.pct_change()
        cov = ret.rolling(20).cov(ret.shift(1))
        g["roll_spread"] = 2 * np.sqrt((-cov).clip(lower=0))

        return g

    def add_technical_indicators(self) -> pd.DataFrame:
        """Добавляет технические индикаторы по группам ticker."""
        parts = [
            self._tech_per_ticker(g)
            for _, g in self.df.groupby(self.ticker_col, sort=False)
        ]
        self.df = pd.concat(parts, axis=0).sort_index()
        print("Технические индикаторы добавлены (~34 колонки).")
        return self.df

    def add_rl_features(
        self,
        return_col: str = "return_1h",
        vol_col: str = "volatility_24h",
        n_vol_bins: int = 3,
        gamma: float = 0.9,
        alpha: float = 0.1,
        epsilon: float = 0.2,
        n_episodes: int = 5,
    ) -> pd.DataFrame:
        """Обучает табличный Q-learning и добавляет Q-value / Value / Advantage."""
        actions = np.array([-1, 0, 1])
        vol = self.df[vol_col].values
        vol_valid = vol[~np.isnan(vol)]
        if len(vol_valid) == 0:
            return self.df
        bins = np.quantile(vol_valid, np.linspace(0, 1, n_vol_bins + 1))
        bins[0], bins[-1] = -np.inf, np.inf
        vol_bin = np.digitize(vol, bins[1:-1])
        ret = self.df[return_col].values
        ret_sign_bin = np.where(ret < -0.005, 0, np.where(ret > 0.005, 2, 1))
        state = ret_sign_bin * n_vol_bins + vol_bin
        n_states = 3 * n_vol_bins

        Q = np.zeros((n_states, len(actions)))
        for _, g in self.df.groupby(self.ticker_col):
            idx = self.df.index.get_indexer(g.index)
            s_seq = state[idx]
            r_seq = np.nan_to_num(ret[idx], nan=0.0)
            for _ in range(n_episodes):
                for t in range(len(s_seq) - 1):
                    s, s_next = int(s_seq[t]), int(s_seq[t + 1])
                    if np.isnan(s) or np.isnan(s_next):
                        continue
                    if np.random.rand() < epsilon:
                        a_idx = np.random.randint(len(actions))
                    else:
                        a_idx = int(np.argmax(Q[s]))
                    r = actions[a_idx] * r_seq[t + 1]
                    Q[s, a_idx] += alpha * (r + gamma * np.max(Q[s_next]) - Q[s, a_idx])

        q_sell, q_hold, q_buy = Q[state, 0], Q[state, 1], Q[state, 2]
        value = np.max(Q[state], axis=1)
        self.df["rl_q_sell"] = q_sell
        self.df["rl_q_hold"] = q_hold
        self.df["rl_q_buy"] = q_buy
        self.df["rl_value"] = value
        self.df["rl_advantage_buy"] = q_buy - value
        self.df["rl_advantage_sell"] = q_sell - value
        self.df["rl_policy"] = actions[np.argmax(Q[state], axis=1)]
        print("RL-признаки добавлены (7 колонок).")
        return self.df

    def run_full_eda(self, add_features: bool = True) -> pd.DataFrame:
        """Запускает EDA и (опционально) все генераторы признаков."""
        self.basic_info()
        self.categorical_summary()
        self.check_time_coverage()
        if add_features:
            self.encode_categoricals()
            self.add_cyclical_time()
            self.add_technical_indicators()
            self.add_statistical_features()
            self.add_rl_features()
        return self.df