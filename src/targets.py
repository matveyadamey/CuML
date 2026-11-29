import numpy as np
import pandas as pd

MAX_GAP = {"1d": pd.Timedelta(days=7), "1w": pd.Timedelta(days=21)}


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: df - часовые свечи, отсортированные по (ticker, begin)
    Выход: копия с target_date / price / return / dir / status для 1d и 1w:
           1d - закрытие следующего торгового дня, 1w - последнего торгового дня следующей недели;
           торговые дни - даты, когда торговался хоть один инструмент, последний день и последняя неделя данных считаются незавершёнными;
           status: OK | PENDING - дата таргета ещё не наступила | MARKET_HALT - до неё больше MAX_GAP или на следующей неделе не было торгов | NO_DATA - бумага в этот день не торговалась
    """
    df = df.copy()
    date = df["begin"].dt.normalize()
    days = np.sort(date.unique())
    week = date.dt.to_period("W")

    cal = days[:-1]
    i = np.searchsorted(cal, date.to_numpy(), side="right")
    t_1d = pd.Series(np.append(cal, np.datetime64("NaT"))[i], index=df.index)

    last_week = pd.Timestamp(days[-1]).to_period("W")
    week_last = pd.Series(cal).groupby(pd.Series(cal).dt.to_period("W")).max()
    t_1w = (week + 1).map(week_last[week_last.index < last_week])
    late = {"1d": i == len(cal), "1w": week + 1 >= last_week}

    close_d = df.groupby([df["ticker"], date])["close"].last()
    for h, t in [("1d", t_1d), ("1w", t_1w)]:
        price = close_d.reindex(pd.MultiIndex.from_arrays([df["ticker"], t])).to_numpy()
        ret = price / df["close"] - 1
        df[f"target_date_{h}"] = t
        df[f"target_price_{h}"] = price
        df[f"target_return_{h}"] = ret
        df[f"target_dir_{h}"] = (ret > 0).astype(float).where(ret.notna())
        df[f"target_status_{h}"] = np.select([late[h], t.isna() | (t - date > MAX_GAP[h]), ret.isna()], ["PENDING", "MARKET_HALT", "NO_DATA"], "OK")

    return df
