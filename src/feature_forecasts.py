"""Rolling time-series features. Parameter fits never see the block being scored."""
from itertools import product
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

DESCRIPTIONS = {
    "arma_pred": "Прогноз return_1h на текущую свечу до наблюдения её доходности",
    "arma_next": "Прогноз return_1h на следующую свечу по истории до текущей включительно",
    "arma_ar1": "Первый AR коэффициент, если он есть",
    "arma_ma1": "Первый MA коэффициент, если он есть",
    "arma_aic": "AIC выбранной ARMA на доходностях в процентах",
    "arma_p": "Выбранное число AR лагов", "arma_q": "Выбранное число MA лагов",
    "sarimax_pred": "Условный прогноз доходности при известной доходности IMOEX текущего часа (ARIMAX)",
    "sarimax_beta": "Коэффициент при IMOEX в ARIMAX",
    "garch_vol_next": "Волатильность следующей свечи GARCH(1,1), в долях",
    "garch_alpha": "Вес квадрата шока GARCH", "garch_beta": "Вес предыдущей дисперсии GARCH",
    "adf_pvalue": "p-value ADF, нулевая гипотеза о единичном корне",
    "kpss_pvalue": "p-value KPSS, нулевая гипотеза о стационарности уровня",
    "hurst": "Наклон log(R/S) по log(размер блока)",
    "stl_trend": "Последний тренд STL из прошлого окна", "stl_seasonal": "Последняя сезонная компонента STL",
    "stl_resid": "Последний остаток STL",
    "arima_next_logret": "Прогноз следующего изменения log(close), ARIMA(p,1,q) без дрейфа",
    "sarima_next_logret": "То же с сезонным AR(1) и периодом season в свечах",
    "arima_order_p": "Порядок p для log(close)", "arima_order_q": "Порядок q для log(close)",
    "sarima_order_p": "Порядок p сезонной модели", "sarima_order_q": "Порядок q сезонной модели",
    "sarima_aic_gain": "AIC ARIMA минус AIC SARIMA на одних и тех же первых разностях",
    "best_next_logret": "Прогноз модели log(close) с меньшим AIC в прошлом окне",
    "arma_resid": "return_1h минус arma_pred", "arma_resid_z": "Стандартизованная ошибка ARMA за 50 свечей",
    "sarimax_resid": "return_1h минус sarimax_pred", "beta_imoex": "Бета к IMOEX за 250 свечей по парным данным",
    **{f"autocorr_{k}": f"Корреляция return_1h с лагом {k} за 250 свечей" for k in (1, 5, 20)},
}


def hurst(w):
    """R/S only on non-degenerate subseries."""
    points = []
    for lag in (8, 16, 32, 64):
        blocks = w[:len(w) // lag * lag].reshape(-1, lag)
        blocks = blocks[blocks.std(axis=1) > 0]
        if len(blocks):
            path = np.cumsum(blocks - blocks.mean(axis=1, keepdims=True), axis=1)
            ratio = np.mean(np.ptp(path, axis=1) / blocks.std(axis=1))
            if ratio > 0:
                points.append((lag, ratio))
    return np.polyfit(*np.log(points).T, 1)[0] if len(points) >= 2 else np.nan


NUMERIC_ERRORS = (ValueError, np.linalg.LinAlgError, FloatingPointError, ZeroDivisionError, OverflowError)


def _best(y, orders, seasonal=0, exog=None, trend="c"):
    valid = y[np.isfinite(y)]
    if len(valid) < max(20, len(y) // 2, 3 * seasonal) or np.std(valid) < 1e-9:
        return None
    best = None
    for p, q in orders:
        try:
            order = (1, 0, 0, seasonal) if seasonal else (0, 0, 0, 0)
            model = ARIMA(y, exog=exog, order=(p, 0, q), seasonal_order=order, trend=trend)
            res = model.fit(method_kwargs={"maxiter": 50}, cov_type="none")
            if res.mle_retvals.get("converged") and np.isfinite(res.aic):
                if best is None or res.aic < best.aic:
                    best = res
        except NUMERIC_ERRORS:
            continue
    return best


def _filtered(model, block):
    # Filtering, not smoothing. The extra *missing* observation asks for a real
    # next-step forecast even at the rightmost edge of the available dataset.
    return model.extend(np.r_[block, np.nan]).filter_results.forecasts[0] / 100


def _garch(y, t, end, window, out):
    history = y[t-window:t]
    train = history[np.isfinite(history)]
    if len(train) < max(window // 2, 30) or train.std() < 1e-8:
        return
    spec = arch_model(train, vol="GARCH", p=1, q=1, rescale=False)
    fit = spec.fit(disp="off", show_warning=False)
    if fit.convergence_flag:
        return
    mu, omega, a, b = fit.params.to_numpy()
    var = fit.conditional_volatility[0] ** 2
    for i in range(t-window, end):
        # At an unobserved return use conditional expected squared shock.
        shock = (y[i]-mu)**2 if np.isfinite(y[i]) else var
        var = omega + a * shock + b * var
        if i >= t:
            out["garch_vol_next"][i] = np.sqrt(var) / 100
    out["garch_alpha"][t:end] = a
    out["garch_beta"][t:end] = b


def stat(g, max_p, max_q, window, refit, diag_window, diag_every, season):
    """One sorted ticker. A failed fit leaves NaN only for that component."""
    if min(window, refit, diag_window, diag_every) < 1 or season < 2 or min(max_p, max_q) < 0:
        raise ValueError("Invalid rolling forecast settings")
    y = g["return_1h"].to_numpy(float, na_value=np.nan, copy=True) * 100
    y[~np.isfinite(y)] = np.nan
    m = g.get("imoex_return_1h", pd.Series(np.nan, index=g.index)).astype(float) * 100
    m = m.where(np.isfinite(m))
    logret = np.full(len(g), np.nan)
    if "close" in g:
        price = g["close"].astype(float)
        logret = np.log(price.where(price.gt(0) & np.isfinite(price))).diff().to_numpy() * 100
    out = {k: np.full(len(g), np.nan) for k in DESCRIPTIONS}
    orders = list(product(range(max_p + 1), range(max_q + 1)))
    # First differences of log prices: ARIMA(p,1,q) and SARIMA(p,1,q)x(1,0,0).
    price_orders = [(p,q) for p,q in orders if p+q <= 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (UserWarning, RuntimeWarning))
        for t in range(window, len(g), refit):
            end = min(t + refit, len(g))
            train, block = slice(t-window, t), slice(t, end)
            arma = _best(y[train], orders)
            if arma is not None:
                pred = _filtered(arma, y[block])
                out["arma_pred"][block], out["arma_next"][block] = pred[:-1], pred[1:]
                p, _, q = arma.model.order
                out["arma_p"][block], out["arma_q"][block] = p, q
                out["arma_aic"][block] = arma.aic
                if p:
                    out["arma_ar1"][block] = arma.arparams[0]
                if q:
                    out["arma_ma1"][block] = arma.maparams[0]
                x = m.iloc[train]
                if x.count() >= 20 and x.std() > 1e-9:
                    # Missing market return masks the observation as well as the output.
                    yy = np.where(x.notna(), y[train], np.nan)
                    sx = _best(yy, [(p,q)], exog=x.fillna(0).to_numpy())
                    if sx is not None:
                        xb = m.iloc[block]
                        obs = np.where(xb.notna(), y[block], np.nan)
                        # Include the varied train exog when filtering, otherwise statsmodels
                        # treats a constant block (including a single new bar) as a second intercept.
                        market = m.iloc[t-window:end].fillna(0).to_numpy()
                        res = sx.apply(np.r_[yy, obs], exog=market)
                        out["sarimax_pred"][block] = np.where(xb.notna(), res.forecasts[0,window:]/100, np.nan)
                        out["sarimax_beta"][block] = sx.params[1]
            scores = {}
            for name, period in [("arima", 0), ("sarima", season)]:
                fit = _best(logret[train], price_orders, period, trend="n")
                if fit is None:
                    continue
                scores[name] = fit.aic
                out[name+"_next_logret"][block] = _filtered(fit, logret[block])[1:]
                out[name+"_order_p"][block], _, out[name+"_order_q"][block] = fit.model.order
            if len(scores) == 2:
                out["sarima_aic_gain"][block] = scores["arima"] - scores["sarima"]
            if scores:
                out["best_next_logret"][block] = out[min(scores,key=scores.get)+"_next_logret"][block]
            try:
                _garch(y, t, end, window, out)
            except NUMERIC_ERRORS:
                pass

        for t in range(diag_window, len(g), diag_every):
            w = y[t-diag_window:t] / 100
            w = w[np.isfinite(w)]
            if len(w) < max(20, diag_window//2) or np.std(w) < 1e-10:
                continue
            idx = slice(t, t+diag_every)
            for key, fn in (("adf_pvalue", lambda: adfuller(w, autolag="AIC")[1]),
                            ("kpss_pvalue", lambda: kpss(w, regression="c", nlags="auto")[1]),
                            ("hurst", lambda: hurst(w))):
                try:
                    out[key][idx] = fn()
                except NUMERIC_ERRORS:
                    continue
            if len(w) >= 3 * season:
                stl = STL(w, period=season, robust=True).fit()
                for key in ("trend", "seasonal", "resid"):
                    out["stl_"+key][idx] = getattr(stl, key)[-1]

    ret = pd.Series(y/100, index=g.index)
    out["arma_resid"] = ret - out["arma_pred"]
    r = out["arma_resid"].rolling(50, min_periods=20)
    out["arma_resid_z"] = (out["arma_resid"] - r.mean()) / r.std().replace(0, np.nan)
    out["sarimax_resid"] = ret - out["sarimax_pred"]
    paired = (m/100).where(ret.notna())
    pair = paired.rolling(250, min_periods=50)
    out["beta_imoex"] = pair.cov(ret) / pair.var().where(pair.var() > 1e-18)
    for k in (1, 5, 20):
        out[f"autocorr_{k}"] = ret.rolling(250, min_periods=50).corr(ret.shift(k)).clip(-1,1)
    return pd.DataFrame(out, index=g.index).replace([np.inf,-np.inf], np.nan)


def add_stat_features(df, max_p=1, max_q=1, window=1000, refit=1000,
                      diag_window=250, diag_every=50, season=9):
    """Fit historical windows per ticker. No target columns are used."""
    if df.duplicated(["ticker", "begin"]).any() or df[["ticker","begin"]].isna().any().any():
        raise ValueError("Invalid candle keys")
    data = df.reset_index(drop=True)
    frames = [stat(g.sort_values("begin"), max_p, max_q, window, refit, diag_window, diag_every, season)
              for _, g in data.groupby("ticker", sort=False)]
    values = pd.concat(frames).reindex(data.index) if frames else pd.DataFrame(columns=DESCRIPTIONS, dtype=float)
    result = pd.concat([data.drop(columns=values.columns, errors="ignore"), values], axis=1)
    result.index = df.index
    return result
