import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: df с begin, share_class
    Выход: копия с hour_sin, hour_cos, dow_sin, dow_cos и one-hot share_class
    """
    df = df.copy()
    hour = df["begin"].dt.hour + df["begin"].dt.minute / 60
    dow = df["begin"].dt.dayofweek

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    return pd.concat([df, pd.get_dummies(df["share_class"], prefix="share", dtype=float)], axis=1)


def tech(g: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: g - свечи одного тикера по возрастанию begin
    Выход: копия с техническими индикаторами по прошлым свечам
    """
    g = g.copy()
    o, h, l, c, v = g["open"], g["high"], g["low"], g["close"], g["volume"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    tp = (h + l + c) / 3
    mid = (h + l) / 2
    ret = c / c.shift() - 1

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    g["macd"] = macd
    g["macd_signal"] = macd.ewm(span=9, adjust=False).mean()
    g["macd_hist"] = macd - g["macd_signal"]
    ema20 = c.ewm(span=20, adjust=False).mean()
    g["ema_slope"] = ema20.diff(3) / ema20.shift(3)

    g["aroon_up"] = 100 * h.rolling(25).apply(np.argmax, raw=True) / 24
    g["aroon_down"] = 100 * l.rolling(25).apply(np.argmin, raw=True) / 24
    g["aroon_osc"] = g["aroon_up"] - g["aroon_down"]
    g["vortex_plus"] = (h - l.shift()).abs().rolling(14).sum() / tr.rolling(14).sum()
    g["vortex_minus"] = (l - h.shift()).abs().rolling(14).sum() / tr.rolling(14).sum()

    e1 = c.ewm(span=15, adjust=False).mean()
    e2 = e1.ewm(span=15, adjust=False).mean()
    e3 = e2.ewm(span=15, adjust=False).mean()
    g["trix"] = 100 * (e3 / e3.shift() - 1)

    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    g["stoch_k"] = 100 * (c - lo14) / (hi14 - lo14)
    g["stoch_d"] = g["stoch_k"].rolling(3).mean()
    g["williams_r"] = -100 * (hi14 - c) / (hi14 - lo14)

    mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    g["cci"] = (tp - tp.rolling(20).mean()) / (0.015 * mad)
    mf = tp * v
    g["mfi"] = 100 - 100 / (1 + mf.where(tp > tp.shift(), 0).rolling(14).sum() / mf.where(tp < tp.shift(), 0).rolling(14).sum())
    dc = c.diff()
    g["tsi"] = 100 * dc.ewm(span=25, adjust=False).mean() / dc.abs().ewm(span=25, adjust=False).mean()

    lo_c = pd.concat([l, c.shift()], axis=1).min(axis=1)
    hi_c = pd.concat([h, c.shift()], axis=1).max(axis=1)
    a7, a14, a28 = ((c - lo_c).rolling(k).sum() / (hi_c - lo_c).rolling(k).sum() for k in (7, 14, 28))
    g["ultimate_osc"] = 100 * (4 * a7 + 2 * a14 + a28) / 7
    g["cmf"] = (((c - l) - (h - c)) / (h - l)).fillna(0).mul(v).rolling(20).sum() / v.rolling(20).sum()

    ema13 = c.ewm(span=13, adjust=False).mean()
    g["elder_bull"] = h - ema13
    g["elder_bear"] = l - ema13
    x = (2 * (mid - mid.rolling(10).min()) / (mid.rolling(10).max() - mid.rolling(10).min()) - 1).clip(-0.999, 0.999)
    g["fisher"] = 0.5 * np.log((1 + x) / (1 - x))

    g["donchian_pos"] = (c - l.rolling(20).min()) / (h.rolling(20).max() - l.rolling(20).min())
    g["keltner_pos"] = (c - ema20) / (2 * (h - l).rolling(20).mean())
    g["parkinson_vol"] = np.sqrt((np.log(h / l) ** 2).rolling(20).mean() / (4 * np.log(2)))
    log_ho, log_lo, log_co = np.log(h / o), np.log(l / o), np.log(c / o)
    rs = (log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)).rolling(20).mean()
    g["yang_zhang_vol"] = np.sqrt(np.log(o / c.shift()).rolling(20).var() + 0.5 * rs + log_co.rolling(20).var())

    up, dn = mid + 3 * atr14, mid - 3 * atr14
    g["supertrend_dir"] = pd.Series(np.select([c > up.shift(), c < dn.shift()], [1, -1], np.nan), index=g.index).ffill().fillna(1)

    day = g["begin"].dt.normalize()
    g["obv"] = (np.sign(dc) * v).cumsum()
    g["obv_slope"] = g["obv"].diff(5) / g["obv"].shift(5).abs()
    g["vwap_dist"] = (c - (tp * v).groupby(day).cumsum() / v.groupby(day).cumsum()) / atr14
    g["volume_delta"] = v * (2 * (c - l) / (h - l) - 1)
    g["force_index"] = dc * v
    g["emv"] = mid.diff() * (h - l) / v
    g["amihud"] = ret.abs() / g["value"]
    g["roll_spread"] = 2 * np.sqrt((-ret.rolling(20).cov(ret.shift())).clip(lower=0))

    return g.replace([np.inf, -np.inf], np.nan)


def add_tech_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: df с ticker, begin, open, high, low, close, volume, value
    Выход: копия с tech() по каждому тикеру; деление на ноль - NaN
    """
    return pd.concat([tech(g.sort_values("begin")) for _, g in df.groupby("ticker", sort=False)]).loc[df.index]


def hurst(w: np.ndarray) -> float:
    """
    Вход: w - доходности без NaN
    Выход: показатель Хёрста по R/S на отрезках 8, 16, 32, 64
    """
    lags = [8, 16, 32, 64]
    rs = []
    for lag in lags:
        x = w[:len(w) // lag * lag].reshape(-1, lag)
        d = np.cumsum(x - x.mean(axis=1, keepdims=True), axis=1)
        rs.append(np.nanmean((d.max(axis=1) - d.min(axis=1)) / x.std(axis=1)))

    return np.polyfit(np.log(lags), np.log(rs), 1)[0]


def stat(g: pd.DataFrame, max_p: int, max_q: int, window: int, refit: int, diag_window: int, diag_every: int, season: int) -> pd.DataFrame:
    """
    Вход: g - свечи одного тикера по возрастанию begin, max_p / max_q - перебор порядка ARMA по AIC, window - окно обучения,
          refit - шаг переобучения, diag_window / diag_every - окно и шаг диагностики, season - период STL
    Выход: копия с ARMA, SARIMAX по imoex_return_1h, GARCH, диагностикой ряда, beta_imoex, autocorr_1/5/20
    """
    g = g.copy()
    y = g["return_1h"].to_numpy()
    m = np.nan_to_num(g["imoex_return_1h"].to_numpy())
    n = len(y)
    cols = ["arma_pred", "arma_next", "arma_ar1", "arma_ma1", "arma_aic", "sarimax_pred", "sarimax_beta",
            "garch_vol_next", "garch_alpha", "garch_beta", "adf_pvalue", "kpss_pvalue", "hurst", "stl_trend", "stl_seasonal", "stl_resid"]
    out = {c: np.full(n, np.nan) for c in cols}

    for t in range(window, n, refit):
        end = min(t + refit, n)
        lo, hi = t - window, min(end + 1, n)
        arma = min((ARIMA(y[lo:t], order=(p, 0, q), trend="c").fit() for p in range(max_p + 1) for q in range(max_q + 1)), key=lambda r: r.aic)
        f = arma.apply(y[lo:hi]).fittedvalues
        out["arma_pred"][t:end] = f[window:window + end - t]
        out["arma_next"][t:end] = np.append(f[window + 1:], np.nan)[:end - t]
        out["arma_ar1"][t:end] = arma.arparams[0] if len(arma.arparams) else np.nan
        out["arma_ma1"][t:end] = arma.maparams[0] if len(arma.maparams) else np.nan
        out["arma_aic"][t:end] = arma.aic

        sx = ARIMA(y[lo:t], exog=m[lo:t], order=arma.model.order, trend="c").fit()
        out["sarimax_pred"][t:end] = sx.apply(y[lo:end], exog=m[lo:end]).fittedvalues[window:]
        out["sarimax_beta"][t:end] = sx.params[1]

        e = np.clip(np.nan_to_num(y[lo:end]), -0.1, 0.1) * 100
        gp = arch_model(e[:window], vol="GARCH", p=1, q=1).fit(disp="off").params
        res = arch_model(e, vol="GARCH", p=1, q=1).fix(gp)
        s2 = gp["omega"] + gp["alpha[1]"] * res.resid[window:] ** 2 + gp["beta[1]"] * res.conditional_volatility[window:] ** 2
        out["garch_vol_next"][t:end] = np.sqrt(s2) / 100
        out["garch_alpha"][t:end], out["garch_beta"][t:end] = gp["alpha[1]"], gp["beta[1]"]

    for t in range(diag_window, n, diag_every):
        w = y[t - diag_window:t]
        w = w[~np.isnan(w)]
        stl = STL(w, period=season, robust=True).fit()
        out["adf_pvalue"][t:t + diag_every] = adfuller(w, autolag="AIC")[1]
        out["kpss_pvalue"][t:t + diag_every] = kpss(w, regression="c", nlags="auto")[1]
        out["hurst"][t:t + diag_every] = hurst(w)
        out["stl_trend"][t:t + diag_every] = stl.trend[-1]
        out["stl_seasonal"][t:t + diag_every] = stl.seasonal[-1]
        out["stl_resid"][t:t + diag_every] = stl.resid[-1]

    for c in cols:
        g[c] = out[c]
    g["arma_resid"] = g["return_1h"] - g["arma_pred"]
    r = g["arma_resid"].rolling(50)
    g["arma_resid_z"] = (g["arma_resid"] - r.mean()) / r.std()
    g["sarimax_resid"] = g["return_1h"] - g["sarimax_pred"]

    ret, mr = g["return_1h"], g["imoex_return_1h"]
    g["beta_imoex"] = ret.rolling(250, min_periods=50).cov(mr) / mr.rolling(250, min_periods=50).var()
    for k in (1, 5, 20):
        g[f"autocorr_{k}"] = ret.rolling(250, min_periods=50).corr(ret.shift(k))

    return g


def add_stat_features(
    df: pd.DataFrame,
    max_p: int = 2,
    max_q: int = 2,
    window: int = 1000,
    refit: int = 1000,
    diag_window: int = 250,
    diag_every: int = 50,
    season: int = 9,
) -> pd.DataFrame:
    """
    Вход: df с ticker, begin, return_1h, imoex_return_1h; параметры - как в stat()
    Выход: копия с stat() по каждому тикеру; модели и порядок ARMA подбираются только на прошлых window свечах тикера,
           прогноз на свечу t строится по данным до t - 1 (SARIMAX ещё по IMOEX за тот же час), arma_next и garch_vol_next -
           прогноз на следующую свечу, диагностика - по прошлым diag_window свечам
    """
    return pd.concat([stat(g.sort_values("begin"), max_p, max_q, window, refit, diag_window, diag_every, season) for _, g in df.groupby("ticker", sort=False)]).loc[df.index]


def add_rl_features(df: pd.DataFrame, n_vol_bins: int = 3, gamma: float = 0.9, alpha: float = 0.1) -> pd.DataFrame:
    """
    Вход: df с ticker, begin, return_1h; n_vol_bins - число корзин волатильности, gamma, alpha - параметры Q-learning
    Выход: копия с rl_q_sell / hold / buy, rl_value, rl_advantage_buy / sell, rl_policy;
           состояние - знак доходности и ранг волатильности за прошлые 500 свечей тикера,
           общая Q-таблица обучается онлайн по времени, значения в строке t учитывают только переходы до t включительно
    """
    df = df.copy()
    a = np.array([-1, 0, 1])
    ret = df["return_1h"]
    vol = ret.groupby(df["ticker"]).transform(lambda x: x.rolling(24, min_periods=3).std())
    rank = vol.groupby(df["ticker"]).transform(lambda x: x.rolling(500, min_periods=50).rank(pct=True))
    s = (np.select([ret < -0.005, ret > 0.005], [0, 2], 1) * n_vol_bins + np.minimum((rank.fillna(0.5) * n_vol_bins).astype(int), n_vol_bins - 1)).to_numpy()
    r = ret.fillna(0).to_numpy()
    tick = df["ticker"].to_numpy()

    Q = np.zeros((3 * n_vol_bins, 3))
    q = np.zeros((len(df), 3))
    prev = {}
    for i in np.argsort(df["begin"].to_numpy(), kind="stable"):
        if tick[i] in prev:
            k = prev[tick[i]]
            Q[k] += alpha * (a * r[i] + gamma * Q[s[i]].max() - Q[k])
        prev[tick[i]] = s[i]
        q[i] = Q[s[i]]

    df["rl_q_sell"], df["rl_q_hold"], df["rl_q_buy"] = q[:, 0], q[:, 1], q[:, 2]
    df["rl_value"] = q.max(axis=1)
    df["rl_advantage_buy"] = df["rl_q_buy"] - df["rl_value"]
    df["rl_advantage_sell"] = df["rl_q_sell"] - df["rl_value"]
    df["rl_policy"] = a[q.argmax(axis=1)]

    return df
