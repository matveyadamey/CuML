"""Calendar labels and the data contract, without model fitting."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.data import (
    evaluable_mask, feature_columns, label_known_at, load_dataset, observed_mask,
    prepare, trainable_mask,
)
from src.labels import build_labels


def candles(rows):
    return pd.DataFrame(rows, columns=["ticker", "begin", "close"])


def at(df, ticker, begin):
    return df.loc[(df["ticker"] == ticker) & (df["begin"] == pd.Timestamp(begin))].iloc[0]


def test_union_calendar_uses_index_day_not_next_ticker_quote():
    raw = candles([
        ("SBER", "2022-02-25 18:00", 100),
        ("IMOEX", "2022-03-24 18:00", 2000),
        ("SBER", "2022-03-25 18:00", 110),
    ])
    result = build_labels(raw, as_of="2022-03-26")
    first = at(result, "SBER", "2022-02-25 18:00")
    assert first.target_date_1d == pd.Timestamp("2022-03-24")
    assert first.target_status_1d == "MISSING"
    assert pd.isna(first.target_dir_1d)
    assert pd.isna(first.target_price_1d)


def test_market_closure_uses_next_observed_date_and_last_actual_close():
    result = build_labels(candles([
        ("SBER", "2022-02-25 18:00", 100),
        ("SBER", "2022-03-24 10:00", 105),
        ("SBER", "2022-03-24 18:00", 110),
    ]), as_of="2022-03-25")
    first = result.iloc[0]
    assert first.target_date_1d == pd.Timestamp("2022-03-24")
    assert first.target_price_1d == 110
    assert first.target_dir_1d == 1
    assert first.target_status_1d == "OK"
    assert first.target_known_at_1d == pd.Timestamp("2022-03-25")


def test_equal_close_is_class_zero():
    result = build_labels(candles([
        ("SBER", "2023-01-09 18:00", 100),
        ("SBER", "2023-01-10 18:00", 100),
    ]), as_of="2023-01-11")
    assert result.iloc[0].target_dir_1d == 0
    assert result.iloc[0].target_status_1d == "OK"


def test_week_tail_is_not_finalized_until_following_monday():
    raw = candles([
        ("SBER", "2023-01-06 18:00", 100),
        ("SBER", "2023-01-09 18:00", 110),
        ("SBER", "2023-01-13 18:00", 120),
    ])
    partial = build_labels(raw, as_of="2023-01-12")
    assert partial.iloc[0].target_status_1w == "UNAVAILABLE"
    assert pd.isna(partial.iloc[0].target_price_1w)
    assert pd.isna(partial.iloc[0].target_date_1w)
    friday = build_labels(raw, as_of="2023-01-13 23:59")
    assert friday.iloc[0].target_status_1w == "UNAVAILABLE"
    complete = build_labels(raw, as_of="2023-01-16")
    assert complete.iloc[0].target_date_1w == pd.Timestamp("2023-01-13")
    assert complete.iloc[0].target_known_at_1w == pd.Timestamp("2023-01-16")
    assert complete.iloc[0].target_price_1w == 120
    assert complete.iloc[0].target_status_1w == "OK"


def test_week_target_uses_market_week_tail_even_when_ticker_missing():
    result = build_labels(candles([
        ("SBER", "2023-01-06 18:00", 100),
        ("SBER", "2023-01-12 18:00", 110),
        ("MOEXFN", "2023-01-13 18:00", 200),
    ]), as_of="2023-01-16")
    first = at(result, "SBER", "2023-01-06 18:00")
    assert first.target_status_1w == "MISSING"
    assert first.target_date_1w == pd.Timestamp("2023-01-13")
    assert pd.isna(first.target_price_1w)


def test_weekly_target_does_not_skip_an_entire_unobserved_calendar_week():
    result = build_labels(candles([
        ("SBER", "2023-01-06 18:00", 100),
        ("SBER", "2023-01-20 18:00", 120),
    ]), as_of="2023-01-23")
    assert result.iloc[0].target_status_1w == "UNAVAILABLE"
    assert pd.isna(result.iloc[0].target_date_1w)
    assert pd.isna(result.iloc[0].target_dir_1w)


def test_partial_day_and_future_candle_cannot_resolve_daily_label():
    raw = candles([
        ("SBER", "2023-01-09 18:00", 100),
        ("SBER", "2023-01-10 10:00", 110),
        ("SBER", "2023-01-10 18:00", 120),
    ])
    partial = build_labels(raw, as_of="2023-01-10 12:00")
    assert partial.iloc[0].target_status_1d == "UNAVAILABLE"
    assert pd.isna(partial.iloc[0].target_price_1d)
    assert partial.iloc[-1].target_status_1d == "UNAVAILABLE"
    default = build_labels(raw)
    assert default.iloc[0].target_status_1d == "UNAVAILABLE"
    complete = build_labels(raw, as_of="2023-01-11")
    assert complete.iloc[0].target_price_1d == 120


def test_observation_closure_is_begin_plus_hour_in_moscow():
    result = build_labels(candles([
        ("SBER", "2023-01-09T15:00:00Z", 100),
        ("SBER", "2023-01-10T15:00:00Z", 110),
    ]), as_of=pd.Timestamp("2023-01-10T21:00:00Z"))
    assert result.iloc[0].begin == pd.Timestamp("2023-01-09 18:00")
    assert result.iloc[0].observation_time == pd.Timestamp("2023-01-09 19:00")
    assert observed_mask(result, pd.Timestamp("2023-01-09T15:59:00Z")).tolist() == [False, False]
    assert observed_mask(result, pd.Timestamp("2023-01-09T16:00:00Z")).tolist() == [True, False]
    assert result.iloc[0].target_status_1d == "OK"


def test_cross_year_training_purges_weekly_label_until_mature():
    result = build_labels(candles([
        ("SBER", "2022-12-30 18:00", 100),
        ("SBER", "2023-01-06 18:00", 110),
    ]), as_of="2023-01-09")
    assert not trainable_mask(result, pd.Timestamp("2023-01-01"), "1w").any()
    assert not evaluable_mask(result, "1w", now=pd.Timestamp("2023-01-08 23:59")).any()
    assert trainable_mask(result, pd.Timestamp("2023-01-09"), "1w").tolist() == [True, False]
    assert label_known_at(result, "1w").iloc[0] == pd.Timestamp("2023-01-09")


def test_sorting_and_labeling_do_not_mutate_input_or_drop_rows():
    raw = candles([
        ("VTBR", "2023-01-10 18:00", 10),
        ("SBER", "2023-01-09 18:00", 100),
        ("SBER", "2023-01-10 18:00", 110),
    ])
    raw["source_id"] = [3, 1, 2]
    original = raw.copy(deep=True)
    result = build_labels(raw, as_of="2023-01-11")
    assert_frame_equal(raw, original)
    assert len(result) == len(raw)
    assert result.source_id.tolist() == [1, 2, 3]
    assert result.close.tolist() == [100, 110, 10]


@pytest.mark.parametrize("bad_price", [0, -1, np.inf, -np.inf, np.nan])
def test_invalid_entry_or_final_close_never_forms_a_valid_label(bad_price):
    result = build_labels(candles([
        ("SBER", "2023-01-09 18:00", 100),
        ("SBER", "2023-01-10 18:00", bad_price),
        ("SBER", "2023-01-11 18:00", 120),
    ]), as_of="2023-01-12")
    assert result.target_status_1d.iloc[:2].tolist() == ["MISSING", "MISSING"]
    assert result.target_dir_1d.iloc[:2].isna().all()
    assert not evaluable_mask(result, "1d", now=pd.Timestamp("2023-01-12")).any()


def test_prepare_normalizes_all_contract_datetimes_without_mutation():
    raw = candles([("SBER", "2023-01-09T15:00:00+00:00", 100)])
    raw["observation_time"] = ["2023-01-09T16:00:00+00:00"]
    raw["target_known_at_1d"] = ["2023-01-10T21:00:00+00:00"]
    result = prepare(raw)
    assert result.iloc[0].observation_time == pd.Timestamp("2023-01-09 19:00")
    assert result.iloc[0].target_known_at_1d == pd.Timestamp("2023-01-11")
    assert isinstance(raw.iloc[0].begin, str)


def test_source_metadata_not_predictors_but_past_gap_and_macro_are():
    df = pd.DataFrame({
        "ticker": ["SBER"], "begin": pd.to_datetime(["2023-01-09"]),
        "close": [100.0], "target_dir_1d": [1], "source_id": [1],
        "source_ticker": [4], "instrument_switch": [1], "revision_count": [2],
        "price_scale_factor": [1.0], "ohlc_is_valid": [True],
        "fundamental_is_missing": [False], "net_profit_bln": [4.0],
        "roe_pct": [5.0], "pe_ratio": [6.0], "pb_ratio": [7.0],
        "nim_pct": [8.0], "n1_0_pct": [9.0],
        "rgbi_close": [100.0], "cny_return_1d": [0.01], "gold_close": [2000.0],
        "gap_hours": [24], "opening_gap": [0.02], "rgbi_is_missing": [False],
    })
    assert feature_columns(df) == [
        "close", "rgbi_close", "cny_return_1d", "gold_close", "gap_hours",
        "opening_gap", "rgbi_is_missing",
    ]


@pytest.mark.parametrize("value", [np.nan, np.inf, -1, 2, "1"])
def test_masks_reject_invalid_binary_targets(value):
    df = prepare(candles([("SBER", "2023-01-09 18:00", 100)]))
    df["target_status_1d"] = "OK"
    df["target_dir_1d"] = value
    df["target_known_at_1d"] = pd.Timestamp("2023-01-10")
    assert not trainable_mask(df, pd.Timestamp("2023-01-11"), "1d").any()
    assert not evaluable_mask(df, "1d", now=pd.Timestamp("2023-01-11")).any()


def test_missing_label_contract_reports_actionable_error():
    raw = candles([("SBER", "2023-01-09 18:00", 100)])
    with pytest.raises(ValueError, match="build_labels"):
        trainable_mask(prepare(raw), pd.Timestamp("2023-01-11"), "1d")
    with pytest.raises(ValueError, match="target_known_at_1d"):
        label_known_at(prepare(raw), "1d")


def test_duplicate_or_missing_candle_keys_are_rejected():
    raw = candles([("SBER", "2023-01-09 18:00", 100)] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        build_labels(raw)
    with pytest.raises(ValueError, match="ticker"):
        prepare(raw.drop(columns="ticker"))
    with pytest.raises(ValueError, match="begin"):
        prepare(candles([("SBER", None, 100)]))


def test_load_dataset_accepts_parquet_file_and_preserves_directory_split(tmp_path):
    raw = candles([("SBER", "2023-01-09 18:00", 100)])
    path = tmp_path / "hourly.parquet"
    raw.to_parquet(path, index=False)
    assert load_dataset(data_path=path).iloc[0].close == 100
    raw.to_parquet(tmp_path / "val.parquet", index=False)
    assert load_dataset("val", data_path=tmp_path).iloc[0].begin == pd.Timestamp("2023-01-09 18:00")
    with pytest.raises(FileNotFoundError):
        load_dataset("test", data_path=tmp_path)


def test_last_invalid_candle_does_not_fall_back_to_earlier_valid_price():
    result = build_labels(candles([
        ("SBER", "2023-01-09 18:00", 100),
        ("SBER", "2023-01-10 10:00", 110),
        ("SBER", "2023-01-10 18:00", np.nan),
    ]), as_of="2023-01-11")
    assert result.iloc[0].target_status_1d == "MISSING"
    assert pd.isna(result.iloc[0].target_price_1d)


def test_mixed_timezone_representations_identify_duplicate_candle_keys():
    raw = candles([
        ("SBER", "2023-01-09T15:00:00Z", 100),
        ("SBER", "2023-01-09 18:00:00", 110),
    ])
    with pytest.raises(ValueError, match="duplicate"):
        build_labels(raw)


def test_empty_input_has_a_complete_empty_label_contract():
    result = build_labels(candles([]))
    assert result.empty
    assert "target_known_at_1d" in result
    assert not trainable_mask(result, pd.Timestamp("2023-01-11"), "1d").any()


def test_horizon_and_missing_price_validation_is_clear():
    raw = candles([("SBER", "2023-01-09 18:00", 100)])
    with pytest.raises(ValueError, match="horizon"):
        build_labels(raw, horizons=("2d",))
    with pytest.raises(ValueError, match="close"):
        build_labels(raw.drop(columns="close"))
