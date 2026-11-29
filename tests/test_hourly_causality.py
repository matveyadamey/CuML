import numpy as np
import pandas as pd
import pytest

import build_v2_expert_feature_store as builder


def bars(ticker, times, prices):
    frame = pd.DataFrame({"begin": pd.to_datetime(times), "close": prices})
    frame["end"] = frame.begin + pd.Timedelta(minutes=59)
    frame["ticker"] = ticker
    frame["sec_name"] = ticker
    for col in ["open", "high", "low"]:
        frame[col] = frame.close
    frame["volume"] = 100
    frame["value"] = frame.close * 100
    return frame


def test_lineage_scale_is_stable_before_successor_history_arrives():
    old = bars("TCSG", ["2023-12-29 10:00", "2023-12-29 11:00"], [1000., 1100.])
    before = builder.canonicalize_instruments(old)
    newer = bars("T", ["2024-01-03 09:00"], [120.])
    after = builder.canonicalize_instruments(pd.concat([old, newer], ignore_index=True))
    assert before.ticker.tolist() == ["T", "T"]
    assert before.close.tolist() == [100., 110.]
    assert before.volume.tolist() == [100, 100]
    pd.testing.assert_frame_equal(before, after.iloc[:2].reset_index(drop=True))


def test_overlapping_lineage_deduplicates_but_keeps_old_only_hours():
    old = bars("TCSG", ["2024-01-03 09:00", "2024-01-03 10:00"], [1000., 1100.])
    new = bars("T", ["2024-01-03 09:00"], [100.])
    result = builder.canonicalize_instruments(pd.concat([old, new], ignore_index=True))
    assert result.source_ticker.tolist() == ["T", "TCSG"]
    assert result.close.tolist() == [100., 110.]
    assert result.volume.tolist() == [100, 100]
    assert result.instrument_switch.tolist() == [True, False]


def test_macro_daily_return_uses_last_source_hour_even_without_stock_trade(tmp_path):
    source = bars("GOLD", ["2023-01-02 10:00", "2023-01-02 23:00", "2023-01-03 10:00"], [90., 100., 110.])
    path = tmp_path / "gold.parquet"
    source.to_parquet(path, index=False)
    frame = builder.canonicalize_instruments(bars("SBER", ["2023-01-03 10:00", "2023-01-03 11:00"], [10., 11.]))
    result = builder.merge_hourly_macro(frame, path, "gold")
    assert result.iloc[0].gold_return_1d == pytest.approx(0.1)
    assert result.iloc[1].gold_age_hours == 1
    assert bool(result.iloc[1].gold_is_missing)
    assert pd.isna(result.iloc[1].gold_return_1h)


def test_hourly_macro_unknown_history_remains_missing(tmp_path):
    source = bars("GOLD", ["2023-01-03 12:00"], [100.])
    path = tmp_path / "gold.parquet"
    source.to_parquet(path, index=False)
    frame = builder.canonicalize_instruments(bars("SBER", ["2023-01-03 10:00"], [10.]))
    row = builder.merge_hourly_macro(frame, path, "gold").iloc[0]
    assert pd.isna(row.gold_close)
    assert pd.isna(row.gold_return_1h)
    assert pd.isna(row.gold_return_1d)
    assert bool(row.gold_is_missing)


def test_observed_session_elapsed_does_not_use_future_last_trade():
    frame = builder.canonicalize_instruments(bars("SBER", ["2025-02-03 06:00", "2025-02-03 23:00"], [10., 11.]))
    result = builder.add_session_features(frame)
    assert result.minutes_since_first_bar_today.tolist() == [59., 1079.]
    assert "minutes_left_today" not in result
    assert "minutes_to_target_1d" not in result


def test_fundamental_report_changes_use_availability_not_candle_year(tmp_path):
    path = tmp_path / "fund.parquet"
    pd.DataFrame({"ticker": ["SBER", "SBER"], "year": [2021, 2022],
                  "report_date": pd.to_datetime(["2022-03-02", "2023-03-09"]),
                  "available_from": pd.to_datetime(["2022-03-03", "2023-03-10"]),
                  "net_profit_bln": [10., 20.]}).to_parquet(path, index=False)
    frame = builder.canonicalize_instruments(bars("SBER", ["2023-03-09 10:00", "2023-03-10 10:00"], [100., 110.]))
    result = builder.merge_fundamentals(frame, path)
    assert result.net_profit_bln.tolist() == [10., 20.]
    assert result.fundamental_year.tolist() == [2021, 2022]


def test_peer_basket_counts_issuers_not_share_classes():
    frames = [bars(ticker, ["2023-01-03 10:00"], [100.])
              for ticker in ["SBER", "SBERP", "VTBR", "BSPB"]]
    frame = builder.canonicalize_instruments(pd.concat(frames, ignore_index=True))
    frame["return_1h"] = frame.ticker.map({"SBER": 0.1, "SBERP": 0.2, "VTBR": 0.3, "BSPB": 0.5})
    frame["return_4h"] = frame.return_1h
    result = builder.add_sector_features(builder.add_session_features(frame))
    vtb = result[result.ticker.eq("VTBR")].iloc[0]
    assert vtb.peer_banks_return_1h == pytest.approx(0.325)
    assert vtb.peer_count_active == 2


def test_late_revision_of_old_daily_observation_does_not_replace_newer_level(tmp_path):
    path = tmp_path / "rate.parquet"
    source = pd.DataFrame({
        "date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-01"]),
        "available_from": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"]),
        "key_rate_pct": [10., 11., 9.],
    })
    source.to_parquet(path, index=False)
    source.to_parquet(tmp_path / "rate_revisions.parquet", index=False)
    frame = builder.canonicalize_instruments(bars("SBER", ["2023-01-03 10:00"], [100.]))
    result = builder.merge_daily_macro(frame, path, ["key_rate_pct"], "key_rate", 0)
    assert result.iloc[0].key_rate_pct == 11.


def test_fundamental_revision_is_visible_only_when_observed(tmp_path):
    path = tmp_path / "fund.parquet"
    source = pd.DataFrame({
        "ticker": ["SBER", "SBER"], "year": [2022, 2022],
        "report_date": pd.to_datetime(["2023-03-01", "2023-03-01"]),
        "available_from": pd.to_datetime(["2023-03-02", "2023-04-01"]),
        "net_profit_bln": [10., 12.],
    })
    source.iloc[-1:].to_parquet(path, index=False)
    source.to_parquet(tmp_path / "fund_revisions.parquet", index=False)
    frame = builder.canonicalize_instruments(bars("SBER", ["2023-03-10 10:00", "2023-04-03 10:00"], [100., 100.]))
    result = builder.merge_fundamentals(frame, path)
    assert result.net_profit_bln.tolist() == [10., 12.]


def test_late_macro_revision_cannot_rewrite_earlier_return_reference(tmp_path):
    path = tmp_path / "gold.parquet"
    original = bars("GOLD", ["2023-01-02 23:00", "2023-01-03 10:00"], [100., 110.])
    original["revision_observed_at"] = pd.NaT
    revised = original.iloc[[0]].copy()
    revised["close"] = 200.
    revised["revision_observed_at"] = pd.Series(
        pd.Timestamp("2023-01-04 10:00"), index=revised.index, dtype="datetime64[ns]"
    )
    pd.concat([revised, original.iloc[[1]]]).to_parquet(path, index=False)
    pd.concat([original, revised], ignore_index=True).to_parquet(
        tmp_path / "gold_revisions.parquet", index=False
    )
    frame = builder.canonicalize_instruments(bars("SBER", ["2023-01-03 10:00"], [10.]))
    row = builder.merge_hourly_macro(frame, path, "gold").iloc[0]
    assert row.gold_return_1d == pytest.approx(0.1)
    assert row.gold_close == 110.


def test_later_index_only_hour_does_not_change_prior_feature_schema():
    early = bars("SBER", ["2023-01-03 10:00", "2023-01-03 11:00"], [100., 101.])
    later = bars("IMOEX", ["2023-01-03 12:00"], [2000.])
    def sector(raw):
        frame = builder.canonicalize_instruments(raw)
        frame["return_1h"] = 0.01
        frame["return_4h"] = 0.02
        return builder.add_sector_features(builder.add_session_features(frame))
    prefix = sector(early)
    full = sector(pd.concat([early, later], ignore_index=True))
    pd.testing.assert_series_equal(
        prefix.peer_count_active.reset_index(drop=True),
        full[full.ticker.eq("SBER")].peer_count_active.reset_index(drop=True),
    )
