import numpy as np
import pandas as pd
import pytest

from src.profit import TradingPolicy, evaluate_profit


def predictions():
    return pd.DataFrame({
        "ticker": ["LONG", "SHORT", "FLAT"],
        "begin": pd.to_datetime(["2024-01-10 10:00"] * 3),
        "observation_time": pd.to_datetime(["2024-01-10 11:00"] * 3),
        "p_up": [0.8, 0.2, 0.55],
        "target": [1.0, 0.0, 1.0],
        "target_known_at": pd.to_datetime(["2024-01-12 00:00"] * 3),
        "entry_price": [100.0, 200.0, 100.0],
        "exit_price": [110.0, 180.0, 105.0],
        "eligible": [True, True, True],
    })


def test_long_short_round_trip_costs_and_normalized_profit():
    source = predictions()
    trades, summary = evaluate_profit(
        source, TradingPolicy(commission_bps=10, slippage_bps=5)
    )

    assert len(source) == len(trades) == summary["n_signals"] == 3
    assert summary["n_trades"] == 2
    np.testing.assert_allclose(trades["quantity"], [60.0, -60.0, 0.0])
    np.testing.assert_allclose(trades["gross_profit"], [600.0, 1200.0, 0.0])
    np.testing.assert_allclose(trades["cost"], [18.9, 34.2, 0.0])
    np.testing.assert_allclose(trades["profit"], [581.1, 1165.8, 0.0])
    assert summary["cumulative_profit"] == pytest.approx(1746.9)
    assert summary["cem"] == pytest.approx(873.45)
    assert summary["profit_per_entry_notional"] == pytest.approx(1746.9 / 18000)
    assert summary["profit_per_turnover"] == pytest.approx(1746.9 / 35400)
    assert summary["brier"] == pytest.approx(0.2825 / 3)
    pd.testing.assert_frame_equal(source, predictions())


def test_default_policy_keeps_independent_nominal_positions_across_tickers():
    trades, summary = evaluate_profit(predictions())

    np.testing.assert_allclose(trades["quantity"], [60.0, -60.0, 0.0])
    assert summary["cumulative_profit"] == pytest.approx(1800.0)
    assert summary["cem"] == pytest.approx(900.0)
    assert trades["cost"].eq(0).all()


def test_no_trade_and_empty_summaries_leave_cem_undefined():
    source = predictions().assign(p_up=0.5)
    trades, summary = evaluate_profit(source)

    assert len(trades) == summary["n_signals"] == 3
    assert summary["n_trades"] == 0
    assert summary["cumulative_profit"] == 0
    assert summary["cem"] is None
    assert summary["profit_per_entry_notional"] is None
    assert trades["cem"].isna().all()

    trades, summary = evaluate_profit(source.iloc[:0])
    assert trades.empty
    assert summary["n_signals"] == summary["n_trades"] == 0
    assert summary["cem"] is None


def test_pending_missing_labels_prices_and_times_are_never_settled():
    valid = predictions().iloc[[0]]
    excluded = pd.concat([valid] * 10, ignore_index=True)
    excluded.loc[0, "eligible"] = False
    excluded.loc[1, "target"] = np.nan
    excluded.loc[2, "target"] = np.inf
    excluded.loc[3, "exit_price"] = np.nan
    excluded.loc[4, "exit_price"] = np.inf
    excluded.loc[5, "exit_price"] = 0
    excluded.loc[6, "target_known_at"] = pd.NaT
    excluded.loc[7, "observation_time"] = pd.NaT
    excluded.loc[8, "target_known_at"] = excluded.loc[8, "observation_time"]
    excluded.loc[9, "entry_price"] = -1
    source = pd.concat([valid, excluded], ignore_index=True)

    trades, summary = evaluate_profit(source)

    assert len(source) == 11
    assert len(trades) == summary["n_signals"] == summary["n_trades"] == 1
    assert summary["cumulative_profit"] == pytest.approx(600.0)
    pending, pending_summary = evaluate_profit(excluded)
    assert pending.empty
    assert pending_summary["cem"] is None
    assert pending_summary["n_signals"] == 0


def test_naive_moscow_times_are_localized_before_metric_utc_conversion():
    source = predictions().iloc[[0]]
    trades, _ = evaluate_profit(source)

    assert trades.loc[0, "entry_time"] == pd.Timestamp("2024-01-10 08:00", tz="UTC")
    assert trades.loc[0, "exit_time"] == pd.Timestamp("2024-01-11 21:00", tz="UTC")
    assert trades.loc[0, "begin"] == source.iloc[0]["begin"]

    aware = source.copy()
    for column in ("observation_time", "target_known_at"):
        aware[column] = aware[column].dt.tz_localize("Europe/Moscow").dt.tz_convert("UTC")
    aware_trades, _ = evaluate_profit(aware)
    assert aware_trades.loc[0, "entry_time"] == trades.loc[0, "entry_time"]
    assert aware_trades.loc[0, "exit_time"] == trades.loc[0, "exit_time"]


def test_nullable_label_and_price_values_are_not_treated_as_finite():
    source = predictions()
    for column in ("target", "entry_price", "exit_price"):
        source[column] = source[column].astype("Float64")
    source.loc[0, "target"] = pd.NA
    source.loc[1, "exit_price"] = pd.NA
    source.loc[2, "entry_price"] = pd.NA

    trades, summary = evaluate_profit(source)

    assert trades.empty
    assert summary["n_signals"] == 0
    assert summary["cem"] is None


def test_duplicate_input_indices_still_get_deterministic_unique_forecast_ids():
    source = pd.concat([predictions(), predictions()])
    first, _ = evaluate_profit(source)
    second, _ = evaluate_profit(source)

    assert len(first) == len(source) == 6
    assert first["forecast_id"].is_unique
    assert first["forecast_id"].tolist() == second["forecast_id"].tolist()
