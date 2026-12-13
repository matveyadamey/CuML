import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import feature_bank
from .feature_descriptions import LABELS
from .feature_bank import add_rl_features
from .feature_forecasts import add_stat_features, hurst, stat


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


GROUPS = ("eda", "quotes", "rl", "forecast", "ofz", "macro", "stats", "interactions")


def feature_groups(groups):
    """Canonical order and dependencies for one set of predictors."""
    if isinstance(groups, str):
        groups = groups.split("+")
    selected = set(groups)
    if "expanded" in selected:
        selected.remove("expanded")
        selected.update(GROUPS)
    if "interactions" in selected:
        selected.update(("ofz", "macro", "stats"))
    if selected.difference(GROUPS):
        raise ValueError(f"Unknown feature groups: {selected.difference(GROUPS)}")
    return [key for key in GROUPS if key in selected]


def prepare_features(df: pd.DataFrame, *, groups=("eda",), forecast_options=None,
                     rl_options=None, catalog=None, output_start=None) -> tuple[pd.DataFrame, list[str]]:
    """Return sorted candles and names added, preserving the original EDA default.

    groups="expanded" includes all families. For partial runs pass e.g.
    groups=["ofz", "macro", "rl"]. Use a full historical prefix (all tickers)
    and only closed candles. Pass a dict as catalog for per-column metadata.
    output_start limits returned rows by observation time while keeping the
    full history for rolling calculations and forecasts.
    """
    selected = feature_groups(groups)
    frame = df.sort_values(["ticker", "begin"], kind="stable").reset_index(drop=True)
    if set(selected) - {"eda"}:
        if frame.empty or frame.duplicated(["ticker","begin"]).any() or frame[["ticker","begin"]].isna().any().any():
            raise ValueError("Expanded features require unique, nonempty ticker/begin keys")
        if "observation_time" in frame and not frame.observation_time.eq(frame.begin + pd.Timedelta(hours=1)).all():
            raise ValueError("Expected completed hourly candles")
    output = frame
    if output_start is not None:
        observed = frame["observation_time"] if "observation_time" in frame else frame.begin + pd.Timedelta(hours=1)
        output = frame.loc[observed.ge(pd.Timestamp(output_start))]
    names = []
    blocks = {}
    for group in selected:
        descriptions = {}
        if group == "eda":
            technical = add_tech_features(add_time_features(frame))
            block = technical[[k for k in technical if k not in frame]]
            del technical
        elif group == "rl":
            descriptions = feature_bank.RL
            block = add_rl_features(frame, **(rl_options or {}))[list(descriptions)]
        elif group == "forecast":
            from .feature_forecasts import DESCRIPTIONS
            descriptions = DESCRIPTIONS
            block = add_stat_features(frame, **(forecast_options or {}))[list(descriptions)]
        elif group == "interactions":
            # Only narrow, already generated inputs are needed for cross-products.
            block = feature_bank.interactions(output, blocks, descriptions)
        else:
            block = getattr(feature_bank, group)(frame, descriptions)
        expected = output.index if group == "interactions" else frame.index
        if not block.index.equals(expected):
            raise ValueError(f"Row order changed in {group}")
        if output_start is not None and group != "interactions":
            block = block.loc[output.index]
        if group != "eda":
            block = block.astype("float32").replace([np.inf, -np.inf], np.nan)
        for col in block:
            if col in frame or col in names or col.startswith("target_"):
                raise ValueError(f"Invalid or duplicate feature: {col}")
            if catalog is not None:
                catalog[col] = {"group":group, "description":descriptions.get(col, LABELS.get(col, col))}
            names.append(col)
        blocks[group] = block
    result = pd.concat([output, *blocks.values()], axis=1)
    if output_start is not None:
        result.index = pd.RangeIndex(len(result))
    return result, names
