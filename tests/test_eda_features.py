import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.eda import DatasetEDA, prepare_eda_features


def candles(n=60, ticker="SBER", scale=1.0):
    step = np.arange(n, dtype=float)
    close = scale * (100 + step / 4 + np.sin(step))
    return pd.DataFrame({
        "ticker": ticker,
        "begin": pd.date_range("2023-01-02 10:00", periods=n, freq="h"),
        "open": close - 0.2 * scale,
        "high": close + scale,
        "low": close - scale,
        "close": close,
        "volume": 100 + step,
        "value": (100 + step) * close,
    })


def test_future_rows_do_not_change_feature_prefix():
    history = candles(70)
    history.loc[15, "close"] = np.nan
    history.loc[20, "volume"] = 0
    prefix, prefix_names = prepare_eda_features(history.iloc[:40])
    full, full_names = prepare_eda_features(history)

    assert prefix_names == full_names
    assert_frame_equal(prefix[prefix_names], full.loc[:39, full_names])


@pytest.mark.parametrize("n", [1, 24, 25])
def test_short_histories_keep_rows_and_aroon_warmup(n):
    source = candles(n)
    result, names = prepare_eda_features(source)

    assert len(result) == n
    assert_frame_equal(result[source.columns], source)
    assert result.loc[:min(n, 24) - 1, ["aroon_up", "aroon_down", "aroon_osc"]].isna().all().all()
    if n == 25:
        assert np.isfinite(result.loc[24, ["aroon_up", "aroon_down"]].astype(float)).all()
    assert names


@pytest.mark.parametrize(
    "high, low, expected",
    [
        ([3, 4, 5], [3, 2, 1], (100, 100)),
        ([5, 4, 3], [1, 2, 3], (0, 0)),
        ([5, 4, 5], [1, 2, 1], (100, 100)),
        ([5, 5, 4], [1, 1, 2], (50, 50)),
    ],
)
def test_aroon_orientation_and_latest_tie(high, low, expected):
    up, down = DatasetEDA._aroon(np.array(high, dtype=float), np.array(low, dtype=float), 3)
    assert np.isnan(up[:2]).all()
    assert np.isnan(down[:2]).all()
    assert (up[-1], down[-1]) == expected


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 0, -1])
def test_aroon_invalid_observations_invalidate_window(bad):
    high = np.array([3, bad, 5], dtype=float)
    low = np.array([1, 2, 3], dtype=float)
    up, down = DatasetEDA._aroon(high, low, 3)
    assert np.isnan(up).all()
    assert np.isnan(down).all()


def test_ticker_groups_are_isolated_and_order_is_stable():
    a, b = candles(45, "AAA"), candles(30, "BBB", scale=10)
    combined = pd.concat([b, a], ignore_index=True).sample(frac=1, random_state=7)
    result, names = prepare_eda_features(combined)
    expected_keys = combined.sort_values(["ticker", "begin"], kind="stable").reset_index(drop=True)
    assert_frame_equal(result[combined.columns], expected_keys)

    for ticker, source in [("AAA", a), ("BBB", b)]:
        separate, separate_names = prepare_eda_features(source)
        assert names == separate_names
        actual = result.loc[result["ticker"].eq(ticker), names].reset_index(drop=True)
        assert_frame_equal(actual, separate[names])


def test_generated_names_are_numeric_deterministic_and_input_is_unchanged():
    source = candles(35).iloc[::-1].copy()
    source.index = np.arange(len(source)) * 3
    source["row_id"] = np.arange(len(source))
    source["target_dir_1d"] = 1
    source["observation_time"] = source["begin"] + pd.Timedelta(hours=1)
    source["ohlc_is_valid"] = True
    duplicate = source.iloc[[0]].copy()
    duplicate["row_id"] = 999
    source = pd.concat([source, duplicate])
    original = source.copy(deep=True)

    result, names = prepare_eda_features(source)
    again, again_names = prepare_eda_features(source)

    assert_frame_equal(source, original)
    assert_frame_equal(result, again)
    assert names == again_names
    assert names == [column for column in result if column not in source.columns]
    assert len(names) == len(set(names))
    assert all(pd.api.types.is_numeric_dtype(result[column]) for column in names)
    assert not set(names).intersection(DatasetEDA.SERVICE_COLS)
    assert not any(column.startswith(("target_", "rl_", "arma_")) for column in names)
    assert_frame_equal(
        result[source.columns],
        source.sort_values(["ticker", "begin"], kind="stable").reset_index(drop=True),
    )


@pytest.mark.parametrize(
    "column, bad",
    [("high", np.inf), ("close", np.nan), ("low", 0), ("open", -1), ("high", 1)],
)
def test_invalid_ohlc_is_missing_without_modifying_input(column, bad):
    source = candles(55)
    source.loc[30, column] = bad
    original = source.copy(deep=True)
    result, names = prepare_eda_features(source)
    technical = [name for name in names if name not in {"hour_sin", "hour_cos", "dow_sin", "dow_cos"}]

    assert result.loc[30, technical].isna().all()
    assert result.loc[30:54, ["aroon_up", "aroon_down"]].isna().all().all()
    assert not np.isinf(result[names].to_numpy(dtype=float)).any()
    assert_frame_equal(source, original)


def test_zero_volume_does_not_invent_liquidity_measurements():
    source = candles(35)
    source["volume"] = 0.0
    source["value"] = 0.0
    result, _ = prepare_eda_features(source)

    assert result[["emv", "vwap_dist", "cmf", "mfi", "amihud"]].isna().all().all()
    assert result.loc[1:, "force_index"].eq(0).all()


def test_tsi_uses_both_smoothing_periods():
    source = candles(3)
    source["close"] = [100.0, 102.0, 101.0]
    source["open"] = source["close"]
    source["high"] = source["close"] + 1
    source["low"] = source["close"] - 1
    result, _ = prepare_eda_features(source)

    assert result.loc[2, "tsi"] == pytest.approx(100 * 179 / 181)


def test_yang_zhang_weights_overnight_and_intrabar_components():
    source = candles(25)
    source["open"] = source["close"] = 100.0
    source["high"], source["low"] = 110.0, 90.0
    result, _ = prepare_eda_features(source)
    k = 0.34 / (1.34 + 21 / 19)
    expected = np.sqrt((1 - k) * (np.log(1.1) ** 2 + np.log(0.9) ** 2))

    assert result.loc[24, "yang_zhang_vol"] == pytest.approx(expected)


def test_supertrend_keeps_trailing_band_until_reversal():
    close = pd.Series([10.0, 11.0, 10.0, 9.5, 8.0])
    upper = pd.Series([12.0, 13.0, 12.0, 11.5, 10.0])
    lower = pd.Series([8.0, 9.0, 8.0, 7.5, 6.0])

    assert DatasetEDA._supertrend(close, upper, lower).tolist() == [1, 1, 1, 1, -1]


def test_supertrend_does_not_claim_direction_before_atr_exists():
    result, _ = prepare_eda_features(candles(20))
    assert result.loc[:12, "supertrend_dir"].isna().all()
    assert result.loc[13:, "supertrend_dir"].isin([-1, 1]).all()


def test_keltner_width_includes_overnight_gap():
    source = candles(20)
    source["open"] = source["close"] = [100.0] * 10 + [110.0] * 10
    source["high"] = source["close"] + 1
    source["low"] = source["close"] - 1
    result, _ = prepare_eda_features(source)
    ema = 100.0
    for _ in range(10):
        ema += (110 - ema) * 2 / 21
    # One true range of 11 and nineteen ranges of 2, not twenty ranges of 2.
    expected = (110 - ema) / (2 * 49 / 20)
    assert result.loc[19, "keltner_pos"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "close, expected",
    [
        (np.arange(25, dtype=float) + 100, (100, 0)),
        (np.arange(25, dtype=float)[::-1] + 100, (0, 100)),
        (np.full(25, 100.0), (100, 100)),
    ],
)
def test_public_aroon_25_bar_extrema(close, expected):
    source = candles(25)
    source["open"] = source["close"] = close
    source["high"], source["low"] = close + 1, close - 1
    result, _ = prepare_eda_features(source)
    assert (result.loc[24, "aroon_up"], result.loc[24, "aroon_down"]) == expected


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1])
def test_bad_volume_is_missing_but_does_not_invalidate_price_features(bad):
    source = candles(35)
    source.loc[30, "volume"] = bad
    result, _ = prepare_eda_features(source)
    assert result.loc[30, ["force_index", "emv", "volume_delta", "obv", "cmf", "mfi"]].isna().all()
    assert np.isfinite(result.loc[30, "macd"])


def test_flat_price_ranges_are_undefined_not_extreme_oscillators():
    source = candles(35)
    source[["open", "high", "low", "close"]] = 100.0
    result, _ = prepare_eda_features(source)
    undefined = ["stoch_k", "stoch_d", "williams_r", "cci", "tsi", "cmf", "fisher", "donchian_pos", "keltner_pos"]
    assert result[undefined].isna().all().all()


def test_explicit_invalid_ohlc_flag_is_respected():
    source = candles(35)
    source["ohlc_is_valid"] = True
    source.loc[30, "ohlc_is_valid"] = False
    result, _ = prepare_eda_features(source)
    assert result.loc[30, ["macd", "aroon_up", "force_index", "supertrend_dir"]].isna().all()
