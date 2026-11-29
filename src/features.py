import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: df с begin
    Выход: копия с hour_sin, hour_cos, dow_sin, dow_cos
    """
    df = df.copy()
    hour = df["begin"].dt.hour + df["begin"].dt.minute / 60
    dow = df["begin"].dt.dayofweek

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    return df


def aroon(h: np.ndarray, l: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Вход: h, l - high и low, n - окно
    Выход: aroon_up, aroon_down: свежий экстремум 100, старый 0, при равенстве берётся последний; окно с невалидной ценой - NaN
    """
    if len(h) < n:
        return np.full(len(h), np.nan), np.full(len(h), np.nan)
    hw, lw = sliding_window_view(h, n), sliding_window_view(l, n)
    ok = np.isfinite(hw).all(axis=1) & np.isfinite(lw).all(axis=1) & (hw > 0).all(axis=1) & (lw > 0).all(axis=1) & (hw >= lw).all(axis=1)

    up = 100 * (n - 1 - np.argmax(hw[:, ::-1], axis=1)) / (n - 1)
    dn = 100 * (n - 1 - np.argmin(lw[:, ::-1], axis=1)) / (n - 1)
    pad = np.full(n - 1, np.nan)
    return np.concatenate([pad, np.where(ok, up, np.nan)]), np.concatenate([pad, np.where(ok, dn, np.nan)])


def supertrend(c: pd.Series, upper: pd.Series, lower: pd.Series) -> pd.Series:
    """
    Вход: c - close, upper, lower - базовые полосы
    Выход: направление +1 / -1 с трейлинг-полосами; пока полос нет или цена невалидна - NaN
    """
    d = np.full(len(c), np.nan)
    fu = fl = prev_c = prev_d = np.nan

    for i, (x, hi, lo) in enumerate(zip(c.to_numpy(float), upper.to_numpy(float), lower.to_numpy(float))):
        if not (np.isfinite(x) and np.isfinite(hi) and np.isfinite(lo)):
            prev_d = np.nan
            continue
        if np.isnan(prev_d):
            fu, fl, cur = hi, lo, 1.0
        else:
            fu = hi if hi < fu or prev_c > fu else fu
            fl = lo if lo > fl or prev_c < fl else fl
            cur = 1.0 if prev_d < 0 and x > fu else -1.0 if prev_d > 0 and x < fl else prev_d
        d[i] = cur
        prev_c, prev_d = x, cur

    return pd.Series(d, index=c.index)


def tech(g: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: g - свечи одного тикера по возрастанию begin
    Выход: копия с техническими индикаторами по прошлым свечам; на строке с невалидными OHLC (или ohlc_is_valid=False) все индикаторы NaN,
           невалидный объём - NaN только в объёмных; деление на ноль - NaN
    """
    g = g.copy()
    px = g[["open", "high", "low", "close"]].astype(float).replace([np.inf, -np.inf], np.nan)
    valid = px.gt(0).all(axis=1) & px["high"].ge(px[["open", "close", "low"]].max(axis=1)) & px["low"].le(px[["open", "close", "high"]].min(axis=1))
    if "ohlc_is_valid" in g:
        valid &= g["ohlc_is_valid"].eq(True)
    px = px.where(valid, axis=0)
    o, h, l, c = px["open"], px["high"], px["low"], px["close"]
    v = g["volume"].astype(float)
    v = v.where(np.isfinite(v) & v.ge(0) & valid)
    cols = set(g.columns)

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).where(valid)
    atr14 = tr.rolling(14).mean()
    tp = (h + l + c) / 3
    mid = (h + l) / 2
    dc = c.diff()
    ret = c / c.shift() - 1

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    g["macd"] = macd
    g["macd_signal"] = macd.ewm(span=9, adjust=False).mean()
    g["macd_hist"] = macd - g["macd_signal"]
    ema20 = c.ewm(span=20, adjust=False).mean()
    g["ema_slope"] = ema20.diff(3) / ema20.shift(3).abs()

    g["aroon_up"], g["aroon_down"] = aroon(h.to_numpy(float), l.to_numpy(float), 25)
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
    mf = (tp * v).where(tp.shift().notna())
    pos = mf.where(tp > tp.shift(), 0).where(mf.notna()).rolling(14).sum()
    neg = mf.where(tp < tp.shift(), 0).where(mf.notna()).rolling(14).sum()
    g["mfi"] = 100 * pos / (pos + neg)
    s1 = dc.ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean()
    s2 = dc.abs().ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean()
    g["tsi"] = 100 * s1 / s2

    lo_c = pd.concat([l, c.shift()], axis=1).min(axis=1)
    hi_c = pd.concat([h, c.shift()], axis=1).max(axis=1)
    a7, a14, a28 = ((c - lo_c).rolling(k).sum() / (hi_c - lo_c).rolling(k).sum() for k in (7, 14, 28))
    g["ultimate_osc"] = 100 * (4 * a7 + 2 * a14 + a28) / 7
    mfm = ((c - l) - (h - c)) / (h - l)
    g["cmf"] = ((mfm * v).rolling(20, min_periods=10).sum() / v.where(mfm.notna()).rolling(20, min_periods=10).sum()).where(v.notna())

    ema13 = c.ewm(span=13, adjust=False).mean()
    g["elder_bull"] = h - ema13
    g["elder_bear"] = l - ema13
    x = (2 * (mid - mid.rolling(10).min()) / (mid.rolling(10).max() - mid.rolling(10).min()) - 1).clip(-0.999, 0.999)
    g["fisher"] = 0.5 * np.log((1 + x) / (1 - x))

    g["donchian_pos"] = (c - l.rolling(20).min()) / (h.rolling(20).max() - l.rolling(20).min())
    g["keltner_pos"] = (c - ema20) / (2 * tr.rolling(20).mean())
    g["parkinson_vol"] = np.sqrt((np.log(h / l) ** 2).rolling(20).mean() / (4 * np.log(2)))
    log_ho, log_lo, log_co = np.log(h / o), np.log(l / o), np.log(c / o)
    rs = (log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)).rolling(20).mean()
    k = 0.34 / (1.34 + 21 / 19)
    g["yang_zhang_vol"] = np.sqrt(np.log(o / c.shift()).rolling(20).var() + k * log_co.rolling(20).var() + (1 - k) * rs)

    g["supertrend_dir"] = supertrend(c, mid + 3 * atr14, mid - 3 * atr14)

    day = g["begin"].dt.normalize()
    g["obv"] = (np.sign(dc) * v).cumsum().where(v.notna())
    g["obv_slope"] = g["obv"].diff(5) / g["obv"].shift(5).abs()
    g["vwap_dist"] = (c - (tp * v).groupby(day).cumsum() / v.groupby(day).cumsum()) / atr14
    g["volume_delta"] = v * (2 * (c - l) / (h - l) - 1)
    g["force_index"] = dc * v
    g["emv"] = mid.diff() * (h - l) / v
    if "value" in g:
        value = g["value"].astype(float)
        g["amihud"] = ret.abs() / value.where(np.isfinite(value) & value.gt(0))
    g["roll_spread"] = 2 * np.sqrt((-ret.rolling(20).cov(ret.shift())).clip(lower=0))

    new = [col for col in g.columns if col not in cols]
    g[new] = g[new].replace([np.inf, -np.inf], np.nan)
    g.loc[~valid, new] = np.nan

    return g


def add_tech_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: df с ticker, begin, open, high, low, close, volume (value - для amihud) и уникальным индексом
    Выход: копия с tech() по каждому тикеру
    """
    return pd.concat([tech(g.sort_values("begin", kind="stable")) for _, g in df.groupby("ticker", sort=False)]).loc[df.index]


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Вход: df со свечами
    Выход: копия, отсортированная по (ticker, begin), с add_time_features и add_tech_features, и имена новых колонок;
           признак строки t зависит только от свечей тикера до t включительно
    """
    out = df.sort_values(["ticker", "begin"], kind="stable").reset_index(drop=True)
    out = add_tech_features(add_time_features(out))
    return out, [col for col in out.columns if col not in df.columns]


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
