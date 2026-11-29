"""Evaluate independent paper positions with the team's existing profit metric.

CEM is mean currency profit per closed nonzero virtual position, not portfolio
return. Positions may overlap and have no shared capital budget. Zero commission
and slippage describe a gross-only scenario, not executable trading performance.
"""

import numpy as np
import pandas as pd

from notebooks.mikhail.ml_pipeline_v2.metrics import ProfitMetric, TradingPolicy


__all__ = ["ProfitMetric", "TradingPolicy", "evaluate_profit"]


def _moscow_time(value):
    """Localize naive dataset timestamps explicitly before metric UTC handling."""
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return pd.NaT
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("Europe/Moscow")
    return timestamp.tz_convert("UTC")


def evaluate_profit(predictions: pd.DataFrame, policy=None) -> tuple[pd.DataFrame, dict]:
    """Settle eligible, finite labels and actual positive prices only.

    Required columns are ticker, begin, observation_time, p_up, target,
    target_known_at, entry_price, exit_price and boolean eligible. The caller
    marks eligibility against its reporting cutoff. observation_time is entry
    time; target_known_at is settlement time. Naive times are Moscow local time.
    Pending/missing outcomes are excluded, never filled with a tail price.

    Each source row's positional ordinal gives a deterministic unique forecast
    ID, including when input indices repeat. Eligible no-trade signals remain
    in the metric's signal/calibration counts. All arithmetic, costs, CEM and
    normalized summaries come unchanged from ProfitMetric and TradingPolicy.
    """
    metric = ProfitMetric(policy if policy is not None else TradingPolicy())
    if predictions.empty:
        return metric.frame(), metric.summary()

    numeric = predictions[["target", "entry_price", "exit_price"]].apply(
        pd.to_numeric, errors="coerce"
    )
    valid = (
        predictions["eligible"].eq(True).fillna(False)
        & np.isfinite(numeric).all(axis=1)
        & numeric["entry_price"].gt(0)
        & numeric["exit_price"].gt(0)
        & numeric.notna().all(axis=1)
    ).fillna(False)
    for position in np.flatnonzero(valid.to_numpy(dtype=bool)):
        row = predictions.iloc[position]
        entry_time = _moscow_time(row["observation_time"])
        exit_time = _moscow_time(row["target_known_at"])
        if pd.isna(entry_time) or pd.isna(exit_time) or exit_time <= entry_time:
            continue
        forecast = dict(
            row.to_dict(),
            forecast_id=f"baseline:{position}",
            entry_time=entry_time,
            entry_price=float(numeric.iloc[position]["entry_price"]),
        )
        market = dict(forecast, price=forecast["entry_price"], timestamp=entry_time)
        forecast.update(metric.open(forecast, market))
        metric.settle(forecast, float(numeric.iloc[position]["exit_price"]), exit_time)
    return metric.frame(), metric.summary()
