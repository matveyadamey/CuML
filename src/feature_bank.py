"""Causal feature families. No target discovery, learned global statistics or backward fill."""
from itertools import combinations, combinations_with_replacement
from math import factorial

import numpy as np
import pandas as pd

TENORS = (1, 2, 5, 10)
MARKETS = {"gold": "gold_close", "cny": "cny_close", "rgbi": "rgbi_close",
           "liquidity": "liquidity_deficit_surplus_bln_rub", "key_rate": "key_rate_pct"}
RL = {
    "rl_q_sell": "Q состояния для короткой позиции", "rl_q_hold": "Q для нулевой позиции",
    "rl_q_buy": "Q для длинной позиции", "rl_value": "Максимум трёх Q",
    "rl_advantage_buy": "Q покупки минус лучший Q", "rl_advantage_sell": "Q продажи минус лучший Q",
    "rl_policy": "Лучшее действие −1/0/+1, при ничьей 0",
    "rl_edge": "Q покупки минус Q продажи", "rl_visits": "Число переходов из текущего состояния",
}


def add_rl_features(df, n_vol_bins=3, gamma=0.9, alpha=0.1, cost_bps=20.0):
    """Synchronous one-hour actions. cost_bps is round-trip friction on entry notional.

    For a frictionless comparison set cost_bps=0. The default approximates
    5 bps commission + 5 bps slippage on each side of a round trip.
    """
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be finite and nonnegative")
    if not isinstance(n_vol_bins, int) or n_vol_bins < 1 or not (0 < alpha <= 1 and 0 <= gamma < 1):
        raise ValueError("Invalid RL settings")
    if df.duplicated(["ticker", "begin"]).any() or df[["ticker","begin"]].isna().any().any():
        raise ValueError("Invalid candle keys")
    data = df.reset_index(drop=True).sort_values(["begin","ticker"], kind="stable")
    ret = data.return_1h.astype(float).replace([np.inf, -np.inf], np.nan)
    if "ohlc_is_valid" in data:
        ret = ret.where(data.ohlc_is_valid.eq(True))
    tick = data.ticker
    vol = ret.groupby(tick).transform(lambda x: x.rolling(24, min_periods=3).std())
    rank = vol.groupby(tick).transform(lambda x: x.rolling(500, min_periods=50).rank(pct=True))
    direction = np.select([ret < -.005, ret > .005], [0, 2], 1)
    state = direction * n_vol_bins + np.minimum((rank.fillna(.5)*n_vol_bins).astype(int), n_vol_bins-1)
    state = state.where(ret.notna(), -1)
    valid_gap = data.begin.groupby(tick).diff().eq(pd.Timedelta(hours=1))
    prev = state.groupby(tick).shift(fill_value=-1).where(valid_gap, -1).to_numpy(int)
    state, reward = state.to_numpy(int), ret.to_numpy()
    actions = np.array([-1., 0., 1.])
    cost = abs(actions) * (cost_bps / 10000)
    table = np.zeros((3*n_vol_bins, 3))
    counts = np.zeros(len(table))
    q = np.full((len(data), 3), np.nan)
    visits = np.full(len(data), np.nan)
    for idx in data.groupby("begin", sort=False).indices.values():
        obs = idx[state[idx] >= 0]
        trans = obs[prev[obs] >= 0]
        if len(trans):
            k = prev[trans]
            targets = reward[trans, None]*actions - cost + gamma*table[state[trans]].max(axis=1, keepdims=True)
            n = np.bincount(k, minlength=len(table))
            totals = np.zeros_like(table)
            np.add.at(totals, k, targets)
            used = n > 0
            table[used] += alpha*(totals[used]/n[used,None] - table[used])
            counts += n
        q[obs] = table[state[obs]]
        visits[obs] = counts[state[obs]]
    best = q.max(axis=1)
    unique = (q == best[:,None]).sum(axis=1) == 1
    policy = np.where(unique, actions[q.argmax(axis=1)], 0.)
    policy[state < 0] = np.nan
    values = np.column_stack([q, best, q[:,2]-best, q[:,0]-best, policy, q[:,2]-q[:,0], visits])
    result = df.copy()
    result[list(RL)] = values[np.argsort(data.index)]
    return result


def _ratio(a, b):
    return a / b.where(b.abs() > 1e-12)


def _events(df, prefix, fields):
    """One observation per publication, mapped to candles by exact known timestamp."""
    col = prefix + "_available_from"
    when = df[col]
    observed = df["observation_time"] if "observation_time" in df else df.begin + pd.Timedelta(hours=1)
    if (when > observed).any() or (when.isna() & df[fields].notna().any(axis=1)).any():
        raise ValueError(f"Unknown or premature {prefix} publication")
    if not when.loc[observed.sort_values().index].dropna().is_monotonic_increasing:
        raise ValueError(f"Out-of-order {prefix} publication")
    x = df.loc[when.notna(), [col,*fields]]
    if x.groupby(col)[fields].nunique(dropna=False).gt(1).any().any():
        raise ValueError(f"Conflicting values for the same {prefix} publication")
    return x.drop_duplicates(col).set_index(col).sort_index().astype(float), when


def _windows(values, docs, name, x, source, horizons, omit=()):
    for n in horizons:
        r = x.rolling(n, min_periods=max(3,n//2))
        delta = x.diff(n)
        for suffix, v, desc in [
            ("delta", delta, "разность с лагом"), ("std", r.std(), "стандартное отклонение"),
            ("z", _ratio(x-r.mean(), r.std()), "z-оценка"), ("rank", r.rank(pct=True), "процентиль"),
            ("ema_gap", x-x.ewm(span=n, adjust=False, min_periods=n).mean(), "отклонение от EMA"),
            ("range", r.max()-r.min(), "максимум минус минимум"),
        ]:
            if (suffix, n) in omit:
                continue
            key = f"{name}_{suffix}_{n}"
            values[key] = v.where(x.notna())
            docs[key] = f"{source} · {desc}, окно {n}"


def _map(values, when, index):
    frame = pd.DataFrame(values).reindex(when)
    frame.index = index
    return frame.astype("float32")


def ofz(df, docs):
    cols = [f"ofz_yield_{k}y" for k in TENORS]
    events, when = _events(df, "zcyc", cols)
    y = dict(zip(TENORS, (events[k] for k in cols)))
    level = events.mean(axis=1, skipna=False)
    slope = y[10]-y[1]
    bend = 2*y[5]-y[1]-y[10]
    values = {}

    def add(name, v, description):
        values["yc_"+name] = v
        docs["yc_"+name] = description

    add("level", level, "Среднее четырёх доходностей")
    add("dispersion", events.std(axis=1, skipna=False), "Разброс доходностей по четырём срокам")
    add("span", events.max(axis=1,skipna=False)-events.min(axis=1,skipna=False), "Размах четырёх ставок")
    add("inverted", (slope < 0).astype(float).where(slope.notna()), "Инверсия 10 лет против 1 года")
    add("twist", (y[10]-y[5])-(y[2]-y[1]), "Разница дальнего и ближнего спредов")
    for a,b in combinations(TENORS,2):
        spread = y[b]-y[a]
        if (a,b) != (1,10):
            add(f"spread_{b}_{a}",spread,f"Доходность {b} лет минус {a} лет, п.п.")
        add(f"forward_{a}_{b}", (b*y[b]-a*y[a])/(b-a), f"Форвардная ставка {a}–{b} при непрерывном начислении")
        add(f"corr_{a}_{b}",y[a].diff().rolling(60,min_periods=30).corr(y[b].diff()).clip(-1,1),
            f"Корреляция изменений {a} и {b} лет, 60 публикаций")
    for a,b,c in combinations(TENORS,3):
        add(f"belly_{a}_{b}_{c}",y[b]-((c-b)*y[a]+(b-a)*y[c])/(c-a),
            f"Отклонение {b} лет от прямой между {a} и {c} годами")
    for n in TENORS:
        shock = -n*y[n].diff()/100
        total = 0
        for k in range(1,5):
            term = shock**k / factorial(k)
            total += term
            add(f"discount_{n}y_t{k}",term*1e4,f"Член {k} при x=−{n}·Δy/100, 10000·x^{k}/{k}!")
        add(f"discount_{n}y_taylor4",total*1e4,f"Сумма T1…T4, изменение дисконт-фактора {n} лет, б.п.")
        add(f"discount_{n}y_exact",np.expm1(shock)*1e4,f"10000·expm1(−{n}·Δy/100), непрерывная ставка")
    factors = {"level":level,"slope":slope,"bend":bend}
    for key,x in {**factors, **{f"y{n}":y[n] for n in TENORS},
                  "short":y[2]-y[1], "long":y[10]-y[5]}.items():
        add(key+"_accel",x.diff().diff(),f"{key} · вторая разность по публикациям")
        for lag in (1, 2):
            if not (key=="slope" and lag==1):
                add(f"{key}_diff_{lag}",x.diff(lag),f"{key} · изменение за {lag} публикаций")
        omit = [("delta",5)] if key in {"slope","y1"} else []
        _windows(values, docs, "yc_"+key, x, key+" ОФЗ", (5,10,20,60,120), omit)
    norm = {key:values["yc_"+key+"_z_60"] for key in factors}
    for degree in (2,3,4):
        for terms in combinations_with_replacement(norm, degree):
            v = 1
            for factor in terms:
                v = v*norm[factor]
            add("poly_"+"_".join(terms),v,"Произведение z за 60 публикаций · "+" × ".join(terms))
    return _map(values, when, df.index)


def macro(df, docs):
    blocks = []
    for prefix,col in MARKETS.items():
        events, when = _events(df, prefix, [col])
        x = events[col]
        values = {}
        _windows(values, docs, "mx_"+prefix, x, col, (5,20,60,120))
        for lag in (1, 3):
            name = f"mx_{prefix}_move_{lag}"
            values[name] = x.diff(lag)
            docs[name] = f"{col} · разность с лагом {lag} публикаций"
        for k in (2,3,4):
            key = f"mx_{prefix}_z60_pow{k}"
            values[key] = values[f"mx_{prefix}_z_60"]**k
            docs[key] = f"{col} · степень {k} z за 60 публикаций"
        blocks.append(_map(values, when, df.index))
    result = pd.concat(blocks, axis=1)
    for a,b in combinations(MARKETS,2):
        name = f"mx_{a}_x_{b}"
        result[name] = result[f"mx_{a}_z_60"]*result[f"mx_{b}_z_60"]
        docs[name] = f"Произведение z за 60 собственных публикаций · {a} × {b}"
    return result


LOCAL = ("return_1h", "value", "volume", "rsi_14", "natr_14", "sber_pref_spread",
         "peer_relative_lag_1h", "tod_volume_ratio", "bollinger_pct_b")


def _stock(g, docs):
    values = {}
    r = g["return_1h"].astype(float)
    for name in LOCAL:
        x = g[name].astype(float)
        _windows(values, docs, "ts_"+name, x, name, (8,24,100,200))
        for lag in (1,5,14,60):
            key = f"ts_{name}_lag{lag}"
            values[key] = x.shift(lag)
            docs[key] = f"{name} · лаг {lag} свечей"
    for n in (24,100,200):
        price = g.close.where(g.close > 0)
        window = r.rolling(n, min_periods=n//2)
        size = window.count()
        lower, upper = window.quantile(.05), window.quantile(.95)
        stats = {
            "mean": window.mean(), "skew":window.skew(), "kurtosis":window.kurt(),
            "q05": lower, "q95":upper, "tail_width":upper-lower,
            "downside":np.sqrt(r.clip(upper=0).pow(2).rolling(n,min_periods=n//2).mean()),
            "upside":np.sqrt(r.clip(lower=0).pow(2).rolling(n,min_periods=n//2).mean()),
            "positive_share":r.gt(0).where(r.notna()).rolling(n,min_periods=n//2).mean(),
            "drawdown":price/price.rolling(n,min_periods=n//2).max()-1,
            "obs_share":size/n,
            "vol_min":g.volume.rolling(n,min_periods=n//2).min(),
        }
        for lag in (1,5,9):
            stats["acf"+str(lag)] = window.corr(r.shift(lag)).clip(-1,1)
        for field in ("imoex_return_1h","moexfn_return_1h","peer_banks_return_1h","rgbi_return_1h","cny_return_1h","gold_return_1h"):
            paired = g[field].where(r.notna()).rolling(n,min_periods=n//2)
            stats["corr_"+field] = paired.corr(r).clip(-1,1)
            beta = _ratio(paired.cov(r),paired.var())
            stats["beta_"+field] = beta
            stats["resid_"+field] = r - beta.shift(1)*g[field]
        for key,v in stats.items():
            name = f"ts_{key}_{n}"
            values[name] = v
            description = {
                "mean":"Средняя часовая доходность","skew":"Асимметрия доходности",
                "kurtosis":"Эксцесс доходности", "q05":"Квантиль 5% доходности", "q95":"Квантиль 95% доходности",
                "tail_width":"Квантиль 95% минус 5%", "downside":"Среднеквадратический размер отрицательных доходностей с нулями для роста",
                "upside":"Среднеквадратический размер положительных доходностей с нулями для падения",
                "positive_share":"Доля положительных доходностей", "drawdown":"Цена / локальный максимум закрытия − 1",
                "obs_share":"Число валидных доходностей / размер окна","vol_min":"Минимальный объём",
            }.get(key)
            if not description:
                if key.startswith("acf"):
                    description = "Автокорреляция часовой доходности, лаг "+key[3:]
                else:
                    kind, target = key.split("_",1)
                    description = {"corr":"Корреляция с ","beta":"Бета к ",
                                   "resid":"Доходность минус бета предыдущей свечи × "}[kind]+target
            docs[name] = f"{description} · окно {n} свечей тикера"
    for a,b in combinations(("return_1h","rsi_14","natr_14","sber_pref_spread","value"),2):
        name = f"ts_{a}_x_{b}"
        values[name] = values[f"ts_{a}_z_100"]*values[f"ts_{b}_z_100"]
        docs[name] = f"Произведение z за 100 свечей · {a} × {b}"
    return pd.DataFrame(values, index=g.index).astype("float32")


def stats(df, docs):
    return pd.concat([_stock(g, docs) for _,g in df.groupby("ticker", sort=False)]).reindex(df.index)


def interactions(df, blocks, docs):
    """Requires the ofz, macro and stats blocks already built by prepare_features."""
    values = {}
    for n in TENORS:
        name = f"mix_y{n}_policy"
        values[name] = df[f"ofz_yield_{n}y"] - df.key_rate_pct
        docs[name] = f"Доходность ОФЗ {n} лет минус ключевая ставка, п.п."
    for factor in ("level","slope","bend","y1","y10"):
        lhs = f"yc_{factor}_z_60"
        for rhs in [f"mx_{key}_z_60" for key in MARKETS]+[f"ts_{name}_z_100" for name in LOCAL]:
            key = f"mix_{factor}_x_{rhs}"
            values[key] = blocks["ofz"][lhs]*blocks["macro" if rhs.startswith("mx_") else "stats"][rhs]
            docs[key] = f"{lhs} × {rhs}"
    return pd.DataFrame(values,index=df.index).astype("float32")


QUOTE_LAGS = (*range(1, 9), 12, 24)
QUOTE_FIELDS = ("open", "high", "low", "close", "volume", "value")


def quotes(df: pd.DataFrame, docs: dict) -> pd.DataFrame:
    """Exact wall-clock lags of already closed candles, joined within each ticker."""
    fields = [name for name in QUOTE_FIELDS if name in df]
    prices = df[fields].astype(float).replace([np.inf, -np.inf], np.nan)
    for field in fields:
        valid = prices[field].ge(0) if field in ("volume", "value") else prices[field].gt(0)
        if "ohlc_is_valid" in df and field in ("open", "high", "low", "close"):
            valid &= df.ohlc_is_valid.eq(True)
        prices[field] = prices[field].where(valid)
    times = pd.MultiIndex.from_frame(df[["ticker", "begin"]])
    prices.index = times
    values = {}
    for lag in QUOTE_LAGS:
        # All candles are one hour long, so begin and observation_time differ
        # by the same offset for the lookup and the current row.
        lookup = pd.MultiIndex.from_arrays([df.ticker, df.begin - pd.Timedelta(hours=lag)])
        past = prices.reindex(lookup)
        for field in fields:
            name = f"quote_{field}_lag_{lag}h"
            values[name] = past[field].to_numpy()
            docs[name] = f"{field} свечи той же бумаги ровно {lag} ч назад"
        close = past["close"].to_numpy()
        name = f"quote_missing_lag_{lag}h"
        values[name] = np.isnan(close)
        docs[name] = f"Нет валидной цены закрытия ровно {lag} ч назад"
        if f"return_{lag}h" not in df:
            name = f"quote_return_{lag}h"
            with np.errstate(invalid="ignore", divide="ignore"):
                values[name] = prices["close"].to_numpy() / close - 1
            docs[name] = f"Текущее закрытие / закрытие ровно {lag} ч назад − 1"
    return pd.DataFrame(values, index=df.index, dtype="float32")
