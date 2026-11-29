import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def position(p_up: np.ndarray, price: np.ndarray, threshold: float = 0.6, max_shares: float = 100, max_notional: float | None = None, sizing: str = "confidence", allow_short: bool = True) -> np.ndarray:
    """
    Вход: p_up, price - цена входа, threshold - минимальная уверенность max(p, 1 - p) для сделки,
          max_shares, max_notional - лимит позиции в бумагах и в деньгах, sizing - confidence | fixed, allow_short
    Выход: число бумаг со знаком: max_shares * (2p - 1) при confidence, +-max_shares при fixed, 0 без сделки
    """
    p = np.asarray(p_up, dtype=float)
    limit = max_shares if max_notional is None else np.minimum(max_shares, max_notional / np.asarray(price, dtype=float))
    signal = 2 * p - 1 if sizing == "confidence" else np.sign(p - 0.5)

    q = limit * signal
    q = np.where(np.maximum(p, 1 - p) < threshold, 0, q)
    return np.where((p < 0.5) & (not allow_short), 0, q)


def settle(t: pd.DataFrame, commission_bps: float = 0, slippage_bps: float = 0, **policy) -> pd.DataFrame:
    """
    Вход: t с p_up, entry_price, exit_price, exit_time; commission_bps, slippage_bps - издержки за каждую сторону сделки; policy - параметры position()
    Выход: копия с quantity, gross_profit, turnover, cost, profit, traded и по порядку exit_time - cumulative_profit, n_trades, cem, mean_profit_per_signal
    """
    t = t.copy()
    t["quantity"] = position(t["p_up"], t["entry_price"], **policy)
    t["gross_profit"] = t["quantity"] * (t["exit_price"] - t["entry_price"])
    t["turnover"] = t["quantity"].abs() * (t["entry_price"] + t["exit_price"])
    t["cost"] = t["turnover"] * (commission_bps + slippage_bps) / 10000
    t["profit"] = t["gross_profit"] - t["cost"]
    t["traded"] = t["quantity"] != 0

    t = t.sort_values("exit_time", kind="stable").reset_index(drop=True)
    t["cumulative_profit"] = t["profit"].cumsum()
    t["n_trades"] = t["traded"].cumsum()
    t["cem"] = t["cumulative_profit"] / t["n_trades"].replace(0, np.nan)
    t["mean_profit_per_signal"] = t["profit"].expanding().mean()

    return t


def utc(x: pd.Series) -> pd.Series:
    """
    Вход: x - время, наивное считается московским
    Выход: время в UTC
    """
    x = pd.to_datetime(x)
    return (x.dt.tz_localize("Europe/Moscow") if x.dt.tz is None else x).dt.tz_convert("UTC")


def evaluate_profit(preds: pd.DataFrame, policy: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Вход: preds с ticker, begin, observation_time, p_up, target, target_known_at, entry_price, exit_price, eligible; policy - параметры settle()
    Выход: (сделки, profit_summary()); в расчёт идут eligible строки с конечными таргетом и ценами > 0 и target_known_at позже observation_time,
           время входа и выхода в UTC, forecast_id - номер строки во входе
    """
    num = pd.DataFrame({c: pd.to_numeric(preds[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan) for c in ("target", "entry_price", "exit_price")}, index=preds.index)
    entry, exit = utc(preds["observation_time"]), utc(preds["target_known_at"])
    ok = preds["eligible"].eq(True).fillna(False) & np.isfinite(num).all(axis=1) & num["entry_price"].gt(0) & num["exit_price"].gt(0) & (exit > entry)

    t = preds[ok].assign(**num[ok], entry_time=entry[ok], exit_time=exit[ok], forecast_id=[f"baseline:{i}" for i in np.flatnonzero(ok)])
    t = settle(t, **(policy or {}))
    return t, profit_summary(t)


def profit_summary(t: pd.DataFrame, min_trades: int = 30) -> dict[str, float | None]:
    """
    Вход: t из settle(), min_trades - минимум сделок для выводов
    Выход: {n_signals, n_trades, cumulative_profit, cem, enough_trades, mean_profit_per_signal, profit_per_entry_notional, profit_per_turnover, win_rate, brier};
           неопределённое значение - None
    """
    traded = t[t["traded"]]
    total = float(t["profit"].sum())
    notional = float((traded["quantity"].abs() * traded["entry_price"]).sum())

    return {
        "n_signals": len(t),
        "n_trades": len(traded),
        "cumulative_profit": total,
        "cem": total / len(traded) if len(traded) else None,
        "enough_trades": len(traded) >= min_trades,
        "mean_profit_per_signal": total / len(t) if len(t) else None,
        "profit_per_entry_notional": total / notional if notional else None,
        "profit_per_turnover": total / float(traded["turnover"].sum()) if len(traded) else None,
        "win_rate": float((traded["profit"] > 0).mean()) if len(traded) else None,
        "brier": float(((t["p_up"] - t["target"]) ** 2).mean()) if len(t) and "target" in t else None,
    }


def plot_profit(t: pd.DataFrame) -> None:
    """
    Вход: t из settle()
    Выход: None; графики накопленной прибыли по времени выхода и средней прибыли на сделку по числу сделок
    """
    plt.plot(t["exit_time"], t["cumulative_profit"], label="накопленная прибыль")
    plt.title("Накопленная прибыль виртуальных сделок")
    plt.xlabel("Время выхода")
    plt.ylabel("Прибыль")
    plt.legend()
    plt.show()

    traded = t[t["traded"]]
    plt.plot(traded["n_trades"], traded["cem"], label="средняя прибыль на сделку")
    plt.title("Средняя прибыль на сделку")
    plt.xlabel("Число сделок")
    plt.ylabel("Прибыль на сделку")
    plt.legend()
    plt.show()
