"""Time-based price returns shared by collectors and the feature store."""

import numpy as np
import pandas as pd


RETURN_COLUMNS = (
    "return_1h", "return_4h", "return_1d", "return_1w", "hours_since_prev_bar",
)


def add_time_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted by ticker/time, retaining all existing columns.

    Hourly data uses ``begin``; aggregate data uses ``date`` or the legacy
    weekly collector's ``week_begin``. Without ticker, all rows form one series.
    The hourly return requires an adjacent bar exactly one hour earlier; the
    four-hour return requires an exact timestamp reference (not four bars).
    Daily returns reference the previous observed date's final close. Weekly
    returns reference the final close on or before the date seven days earlier.
    Aggregate inputs can only reference the closes present in that aggregate.
    Missing closes and unavailable references remain NaN, never forward-filled.
    """
    result = df.copy()
    for column in RETURN_COLUMNS:
        result[column] = np.nan
    if result.empty:
        return result

    time_column = next((name for name in ("begin", "date", "week_begin")
                        if name in result.columns), None)
    if time_column is None:
        raise ValueError("Temporal returns require begin, date, or week_begin")
    result[time_column] = pd.to_datetime(result[time_column])
    sort_columns = (["ticker"] if "ticker" in result.columns else []) + [time_column]
    result = result.sort_values(sort_columns, kind="stable").reset_index(drop=True)
    groups = (result.groupby("ticker", sort=False, dropna=False).indices.values()
              if "ticker" in result.columns else [np.arange(len(result))])

    for positions in groups:
        bars = result.iloc[positions]
        times = pd.DatetimeIndex(bars[time_column])
        close = bars["close"]
        elapsed = bars[time_column].diff().dt.total_seconds() / 3600
        result.loc[positions, "hours_since_prev_bar"] = elapsed.to_numpy()
        result.loc[positions, "return_1h"] = (
            close.div(close.shift(1)).sub(1).where(elapsed.eq(1)).to_numpy()
        )

        by_time = pd.Series(close.to_numpy(), index=times)
        four_hour_close = by_time.reindex(times - pd.Timedelta(hours=4)).to_numpy()
        result.loc[positions, "return_4h"] = close.to_numpy() / four_hour_close - 1

        days = times.normalize()
        # tail(1), unlike groupby.last(), retains a missing final close.
        daily_rows = bars.assign(_return_date=days).groupby(
            "_return_date", sort=True, dropna=False
        ).tail(1)
        daily_close = pd.Series(
            daily_rows["close"].to_numpy(),
            index=pd.DatetimeIndex(daily_rows["_return_date"]),
        )
        previous_close = daily_close.shift(1).reindex(days).to_numpy()
        week_close = daily_close.reindex(
            days - pd.Timedelta(days=7), method="ffill"
        ).to_numpy()
        result.loc[positions, "return_1d"] = close.to_numpy() / previous_close - 1
        result.loc[positions, "return_1w"] = close.to_numpy() / week_close - 1

    return result
