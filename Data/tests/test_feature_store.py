from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import build_feature_store as builder


@pytest.fixture
def built_store(tmp_path, monkeypatch):
    """All actual hours survive an index outage and an unresolved data tail."""
    root = tmp_path / "inputs"
    macro = root / "macro"
    out = root / "feature_store_v2"
    macro.mkdir(parents=True)
    out.mkdir()
    days = pd.to_datetime([
        "2022-12-29", "2022-12-30", "2023-01-03", "2023-01-04",
        "2023-01-05", "2024-12-30", "2025-01-03", "2025-01-06", "2025-01-07",
    ])
    rows = []
    for ticker in ["SBER", "VTBR", "IMOEX"]:
        for day_number, day in enumerate(days):
            if ticker == "IMOEX" and day == pd.Timestamp("2023-01-04"):
                continue
            for hour in [10, 11, 18]:
                begin = day + pd.Timedelta(hours=hour)
                close = 100.0 + day_number + hour
                rows.append(dict(ticker=ticker, sec_name=ticker, begin=begin,
                                 end=begin + pd.Timedelta(minutes=59), open=close,
                                 close=close, high=close, low=close, volume=10,
                                 value=10 * close, return_1h=0.01, return_4h=0.02))
    hourly = pd.DataFrame(rows)
    hourly.to_parquet(root / "moex_banks_hourly_master.parquet", index=False)
    daily = hourly.assign(date=hourly.begin.dt.normalize()).groupby(["ticker", "date"]).agg(
        close=("close", "last"), day_begin=("begin", "min"), day_end=("end", "max")
    ).reset_index()
    daily.to_parquet(root / "moex_banks_daily_master.parquet", index=False)
    zcyc = pd.DataFrame({"date": days, "ofz_yield_1y": 5.0})
    zcyc.to_parquet(macro / "cbr_ofz_zcyc_daily.parquet", index=False)
    asset = pd.DataFrame([
        {"begin": day + pd.Timedelta(hours=hour), "close": float(hour * 10),
         "end": day + pd.Timedelta(hours=hour, minutes=59)}
        for day in days for hour in [10, 18]
    ])
    for name in ["GLDRUB_TOM", "CNYRUB_TOM", "RGBI"]:
        asset.to_parquet(macro / f"{name}_hourly.parquet", index=False)
    pd.DataFrame({"date": [days[0]], "key_rate_pct": [7.5]}).to_parquet(
        macro / "cbr_key_rate_daily.parquet", index=False)
    pd.DataFrame({"date": [days[0]], "liquidity_deficit_surplus_bln_rub": [50.0]}).to_parquet(
        macro / "cbr_banking_liquidity_daily.parquet", index=False)
    fund_dir = root / "smartlab"
    fund_dir.mkdir()
    pd.DataFrame({"ticker": ["SBER", "SBER"], "year": [2022, 2023],
                  "report_date": pd.to_datetime(["2023-03-01", "2024-03-01"]),
                  "available_from": pd.to_datetime(["2023-03-02", "2024-03-02"]),
                  "net_profit_bln": [10.0, 20.0]}).to_parquet(
        fund_dir / "smartlab_bank_fundamentals_history.parquet", index=False)
    monkeypatch.setattr(builder, "DATASET_DIR", root)
    monkeypatch.setattr(builder, "MACRO_DIR", macro)
    monkeypatch.setattr(builder, "FS_V2_DIR", out)
    return builder.build_v2_feature_store()


def test_every_hour_is_preserved_without_selecting_a_target(built_store, tmp_path):
    assert not any(column.startswith("target_") for column in built_store)
    original = pd.read_parquet(tmp_path / "inputs" / "moex_banks_hourly_master.parquet")
    pd.testing.assert_frame_equal(
        built_store[["ticker", "begin", "close"]].reset_index(drop=True),
        original.sort_values(["ticker", "begin"])[["ticker", "begin", "close"]].reset_index(drop=True),
    )
    slices = pd.concat([
        pd.read_parquet(tmp_path / "inputs" / "feature_store_v2" / f"{name}.parquet")
        for name in ["train", "val", "test"]
    ])
    pd.testing.assert_frame_equal(
        slices.sort_values(["ticker", "begin"]).reset_index(drop=True),
        built_store.reset_index(drop=True),
    )


def test_macro_fill_never_uses_a_later_hour_from_another_ticker(built_store):
    rows = built_store[built_store.begin == pd.Timestamp("2023-01-04 11:00")]
    assert rows.gold_close.tolist() == [100.0] * len(rows)


def test_annual_report_is_not_visible_before_publication(built_store):
    row = built_store[(built_store.ticker == "SBER") &
                      (built_store.begin == pd.Timestamp("2023-01-03 10:00"))].iloc[0]
    assert pd.isna(row.fundamental_available_from)


def test_first_day_opening_gap_is_unknown_not_zero(built_store):
    first = built_store[built_store.date == pd.Timestamp("2022-12-29")]
    assert first.opening_gap.isna().all()


def test_hourly_prefix_matches_full_batch_without_future_information(built_store, tmp_path):
    root = tmp_path / "inputs"
    hourly = pd.read_parquet(root / "moex_banks_hourly_master.parquet")
    for time in sorted(hourly.begin.unique()):
        cutoff = pd.Timestamp(time) + pd.Timedelta(hours=1)
        online = builder.build_features(
            hourly, root / "macro",
            root / "smartlab/smartlab_bank_fundamentals_history.parquet", as_of=cutoff,
        )
        expected = built_store[built_store.observation_time <= cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(online, expected)


def test_unfinished_hour_is_not_published(built_store, tmp_path):
    root = tmp_path / "inputs"
    hourly = pd.read_parquet(root / "moex_banks_hourly_master.parquet")
    result = builder.build_features(
        hourly, root / "macro", root / "smartlab/smartlab_bank_fundamentals_history.parquet",
        as_of="2023-01-04T11:30:00+03:00",
    )
    assert result.begin.max() == pd.Timestamp("2023-01-04 10:00")
    assert (result.observation_time <= pd.Timestamp("2023-01-04 11:30")).all()


def test_source_range_fault_is_flagged_not_invented(built_store, tmp_path):
    root = tmp_path / "inputs"
    hourly = pd.read_parquet(root / "moex_banks_hourly_master.parquet")
    hourly.loc[0, "high"] = hourly.loc[0, "close"] - 1
    result = builder.build_features(
        hourly, root / "macro", root / "smartlab/smartlab_bank_fundamentals_history.parquet"
    )
    row = result[(result.ticker == "SBER") & (result.begin == hourly.iloc[0].begin)].iloc[0]
    assert not row.ohlc_is_valid
    assert pd.isna(row.high) and pd.isna(row.low)
    assert row.close == hourly.iloc[0].close


def test_new_build_preserves_real_key_rate_revision_through_source_readback(built_store, tmp_path):
    from src.data import load_source

    root = tmp_path / "inputs"
    macro = root / "macro"
    source = pd.DataFrame({
        "date": pd.to_datetime(["2022-12-29", "2022-12-29"]),
        "key_rate_pct": [7.5, 7.6],
        "available_from": pd.to_datetime(["2022-12-29 00:00:00", "2022-12-30 12:00:00"]),
        "revision_observed_at": pd.to_datetime([None, "2022-12-30 12:00:00"]),
    })
    source.to_parquet(macro / "cbr_key_rate_daily_revisions.parquet", index=False)
    hourly = pd.read_parquet(root / "moex_banks_hourly_master.parquet")
    hourly = hourly.loc[hourly.begin < pd.Timestamp("2023-01-01")]
    result = builder.build_features(
        hourly, macro, root / "smartlab/smartlab_bank_fundamentals_history.parquet"
    )
    assert "key_rate_revision_observed_at" in result
    at11 = result.loc[result.observation_time.eq(pd.Timestamp("2022-12-30 11:00"))]
    at12 = result.loc[result.observation_time.eq(pd.Timestamp("2022-12-30 12:00"))]
    assert at11.key_rate_pct.eq(7.5).all()
    assert at12.key_rate_pct.eq(7.6).all()
    assert at12.key_rate_revision_observed_at.eq(pd.Timestamp("2022-12-30 12:00")).all()
    path = tmp_path / "new-source-with-real-revision.parquet"
    result.to_parquet(path, index=False)
    restored = load_source(path, until="2023-01-01")
    pd.testing.assert_frame_equal(
        restored[result.columns].reset_index(drop=True), result.reset_index(drop=True)
    )


def test_new_build_without_real_rate_revisions_does_not_add_empty_column(built_store):
    assert "key_rate_revision_observed_at" not in built_store


def test_unverified_financial_numbers_are_not_exposed_as_model_inputs(built_store):
    assert not set(builder.FUNDAMENTAL_COLS).intersection(built_store.columns)
    assert not built_store.fundamental_historical_vintage_verified.any()
