import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import Horizon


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
    return np.where((p < 0.5) & ~allow_short, 0, q)


def trades(preds: pd.DataFrame, df: pd.DataFrame, horizon: Horizon, cost_bps: float = 0, **policy) -> pd.DataFrame:
    """
    Вход: preds из validate(), df с close и target_price/target_date горизонта, cost_bps - комиссия и проскальзывание за сторону,
          policy - параметры position()
    Выход: виртуальная сделка на каждый прогноз с известной ценой выхода: quantity, entry/exit price, gross_profit, cost, profit,
           по порядку exit_date - cumulative_profit, n_trades, cem (средняя прибыль на сделку), mean_profit_per_signal
    """
    cols = ["ticker", "begin", "close", f"target_price_{horizon}", f"target_date_{horizon}"]
    t = preds.merge(df[cols], on=["ticker", "begin"]).rename(columns={"close": "entry_price", f"target_price_{horizon}": "exit_price", f"target_date_{horizon}": "exit_date"})
    t = t.dropna(subset=["exit_price"])

    t["quantity"] = position(t["p_up"], t["entry_price"], **policy)
    t["gross_profit"] = t["quantity"] * (t["exit_price"] - t["entry_price"])
    t["turnover"] = t["quantity"].abs() * (t["entry_price"] + t["exit_price"])
    t["cost"] = t["turnover"] * cost_bps / 10000
    t["profit"] = t["gross_profit"] - t["cost"]
    t["traded"] = t["quantity"] != 0

    t = t.sort_values(["exit_date", "begin", "ticker"], kind="stable").reset_index(drop=True)
    t["cumulative_profit"] = t["profit"].cumsum()
    t["n_trades"] = t["traded"].cumsum()
    t["cem"] = t["cumulative_profit"] / t["n_trades"].replace(0, np.nan)
    t["mean_profit_per_signal"] = t["profit"].expanding().mean()

    return t


def profit_summary(t: pd.DataFrame, min_trades: int = 30) -> dict[str, float]:
    """
    Вход: t из trades(), min_trades - минимум сделок для выводов
    Выход: {n_signals, n_trades, cumulative_profit, cem, enough_trades, mean_profit_per_signal, profit_per_entry_notional, profit_per_turnover, win_rate}
    """
    traded = t[t["traded"]]
    total = t["profit"].sum()

    return {
        "n_signals": len(t),
        "n_trades": len(traded),
        "cumulative_profit": float(total),
        "cem": float(total / len(traded)) if len(traded) else np.nan,
        "enough_trades": len(traded) >= min_trades,
        "mean_profit_per_signal": float(t["profit"].mean()),
        "profit_per_entry_notional": float(total / (traded["quantity"].abs() * traded["entry_price"]).sum()) if len(traded) else np.nan,
        "profit_per_turnover": float(total / traded["turnover"].sum()) if len(traded) else np.nan,
        "win_rate": float((traded["profit"] > 0).mean()) if len(traded) else np.nan,
    }


def plot_profit(t: pd.DataFrame) -> None:
    """
    Вход: t из trades()
    Выход: None; графики накопленной прибыли по дате выхода и средней прибыли на сделку по числу сделок
    """
    plt.plot(t["exit_date"], t["cumulative_profit"], label="накопленная прибыль")
    plt.title("Накопленная прибыль виртуальных сделок")
    plt.xlabel("Дата выхода")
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
