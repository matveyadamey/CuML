import pandas as pd
import pytest
import json

import requests

import build_moex_banks_dataset as sequential
import run_parallel_collector as parallel
import download_moex_macro as macro
from market_time import add_time_returns


@pytest.fixture
def candles():
    rows = []
    for day in range(4):
        for hour in range(6, 23):
            begin = pd.Timestamp("2023-01-02") + pd.Timedelta(days=day, hours=hour)
            price = float(100 + 10 * day + hour)
            rows.append(dict(ticker="SBER", sec_name="SBER", begin=begin,
                             end=begin + pd.Timedelta(minutes=59), open=price,
                             close=price, high=price, low=price, volume=100))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_daily_return_uses_previous_session_close(collector, candles):
    result = collector.calculate_ml_features(candles)
    row = result[result.begin == pd.Timestamp("2023-01-03 06:00")].iloc[0]
    assert row.return_1d == pytest.approx(116 / 122 - 1)


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_hourly_return_does_not_span_overnight_gap(collector, candles):
    result = collector.calculate_ml_features(candles)
    row = result[result.begin == pd.Timestamp("2023-01-03 06:00")].iloc[0]
    assert pd.isna(row.return_1h)


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_weekly_return_needs_a_week_of_history(collector, candles):
    result = collector.calculate_ml_features(candles)
    assert result.return_1w.isna().all()


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_short_inputs_still_receive_temporal_features(collector, candles):
    result = collector.calculate_ml_features(candles.iloc[:18])
    assert result.iloc[-1].return_1d == pytest.approx(116 / 122 - 1)
    assert result.iloc[-1].hours_since_prev_bar == 8
    assert pd.isna(result.iloc[-1].return_1h)


def test_exact_four_hour_reference_does_not_require_four_adjacent_bars():
    frame = pd.DataFrame({
        "begin": ["2023-01-03 14:00", "2023-01-03 10:00", "2023-01-03 13:00"],
        "close": [120.0, 100.0, 110.0],
        "note": ["last", "first", "middle"],
    })
    result = add_time_returns(frame)
    assert result.note.tolist() == ["first", "middle", "last"]
    assert result.iloc[-1].return_4h == pytest.approx(0.2)
    assert result.iloc[-1].return_1h == pytest.approx(120 / 110 - 1)
    assert pd.isna(result.iloc[1].return_1h)
    assert pd.isna(result.iloc[1].return_4h)
    assert frame.note.tolist() == ["last", "first", "middle"]


def test_weekly_return_uses_daily_close_on_or_before_calendar_cutoff():
    frame = pd.DataFrame({
        "ticker": ["SBER"] * 5,
        "begin": ["2023-01-06 10:00", "2023-01-06 22:00", "2023-01-09 22:00",
                  "2023-01-15 10:00", "2023-01-15 22:00"],
        "close": [90.0, 100.0, 150.0, 120.0, 130.0],
    })
    result = add_time_returns(frame)
    # Sunday Jan 8 has no observations: use Friday Jan 6's last close,
    # not its first hour, Monday Jan 9, or a 50-bar lag.
    assert result.iloc[-2].return_1w == pytest.approx(0.2)
    assert result.iloc[-1].return_1w == pytest.approx(0.3)
    assert result.iloc[-2].return_1d == pytest.approx(120 / 150 - 1)
    assert result.iloc[:3].return_1w.isna().all()


def test_returns_are_sorted_and_isolated_by_ticker():
    frame = pd.DataFrame({
        "ticker": ["B", "A", "B", "A"],
        "begin": ["2023-01-03 11:00", "2023-01-03 10:00",
                  "2023-01-03 10:00", "2023-01-03 11:00"],
        "close": [220.0, 10.0, 200.0, 12.0],
    })
    result = add_time_returns(frame)
    assert result.ticker.tolist() == ["A", "A", "B", "B"]
    assert result.iloc[1].return_1h == pytest.approx(0.2)
    assert result.iloc[3].return_1h == pytest.approx(0.1)
    assert result.iloc[[0, 2]].hours_since_prev_bar.isna().all()
    assert result.return_1d.isna().all()


def test_daily_aggregates_use_dates_and_preserve_missing_closes():
    frame = pd.DataFrame({
        "date": ["2023-01-06", "2023-01-09", "2023-01-10", "2023-01-13"],
        "close": [100.0, float("nan"), 120.0, 130.0],
    })
    result = add_time_returns(frame)
    assert result.return_1h.isna().all()
    assert result.return_4h.isna().all()
    assert pd.isna(result.iloc[2].return_1d)
    assert result.iloc[-1].return_1w == pytest.approx(0.3)
    assert result.iloc[1].hours_since_prev_bar == 72


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_weekly_aggregate_frames_keep_existing_timestamp_schema(collector):
    frame = pd.DataFrame({
        "ticker": ["SBER", "SBER"],
        "week_begin": pd.to_datetime(["2023-01-02 10:00", "2023-01-09 10:00"]),
        "week_end": pd.to_datetime(["2023-01-06 22:59", "2023-01-13 22:59"]),
        "close": [100.0, 120.0],
    })
    result = collector.calculate_ml_features(frame)
    assert result.iloc[-1].return_1w == pytest.approx(0.2)
    assert result.iloc[-1].hours_since_prev_bar == 168
    assert pd.isna(result.iloc[-1].return_1h)


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_empty_inputs_still_receive_temporal_schema(collector):
    result = collector.calculate_ml_features(pd.DataFrame())
    assert result.empty
    assert {"return_1h", "return_4h", "return_1d", "return_1w",
            "hours_since_prev_bar"} <= set(result.columns)


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_collectors_do_not_generate_a_forecast_horizon(collector, candles):
    result = collector.calculate_ml_features(candles)
    assert not any(column.startswith("target_") for column in result)
    assert result.close.tolist() == candles.close.tolist()


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_indicators_are_available_before_fifty_bars(collector, candles):
    result = collector.calculate_ml_features(candles.iloc[:10])
    assert result.iloc[-1].sma_10 == pytest.approx(110.5)
    assert result.iloc[0].ema_10 == 106.0


class CandleSession:
    """HTTP boundary double: real Requests responses, keyed by ISS offset."""

    def __init__(self, pages):
        self.pages = pages
        self.headers = {}

    def get(self, url, *, params, timeout, verify):
        assert url.startswith("https://iss.moex.com/")
        assert verify is not False
        page = self.pages[params["start"]]
        if isinstance(page, Exception):
            raise page
        response = requests.Response()
        response.status_code = 200
        response.url = url
        if isinstance(page, requests.Response):
            return page
        response._content = json.dumps(page).encode("utf-8")
        return response


def candle_page(rows):
    return {"candles": {"columns": ["begin", "close"], "data": rows}}


def fetch_month_for(collector, session):
    if collector is macro:
        return collector.fetch_month(session, macro.INSTRUMENTS[0], 2023, 1)
    sec = {"ticker": "SBER", "name": "Sberbank", "engine": "stock",
           "market": "shares", "board": "TQBR", "start_year": 2023}
    if collector is sequential:
        return collector.fetch_month_candles(session, sec, 2023, 1)
    return collector.fetch_month(session, sec, 2023, 1)


@pytest.mark.parametrize("collector", [sequential, parallel, macro])
def test_month_pagination_continues_after_short_pages_until_empty(collector):
    session = CandleSession({
        0: candle_page([["2023-01-03 10:00", 100], ["2023-01-03 11:00", 101]]),
        2: candle_page([["2023-01-03 12:00", 102]]),
        3: candle_page([]),
    })
    result = fetch_month_for(collector, session)
    assert result.close.tolist() == [100, 101, 102]
    assert result.begin.iloc[-1] == "2023-01-03 12:00"


@pytest.mark.parametrize("collector", [sequential, parallel, macro])
@pytest.mark.parametrize("failure", [
    requests.ConnectionError("disconnected"),
    requests.Timeout("read timed out"),
])
def test_failed_later_page_is_not_returned_as_a_partial_month(collector, failure):
    session = CandleSession({
        0: candle_page([["2023-01-03 10:00", 100]]),
        1: failure,
    })
    with pytest.raises(type(failure)):
        fetch_month_for(collector, session)


@pytest.mark.parametrize("collector", [sequential, parallel, macro])
def test_http_error_is_not_an_empty_month(collector):
    response = requests.Response()
    response.status_code = 503
    response.url = "https://iss.moex.com/"
    with pytest.raises(requests.HTTPError):
        fetch_month_for(collector, CandleSession({0: response}))


@pytest.mark.parametrize("collector", [sequential, parallel, macro])
def test_missing_candles_block_is_an_error_not_a_completed_month(collector):
    with pytest.raises((KeyError, ValueError)):
        fetch_month_for(collector, CandleSession({0: {"error": "upstream failure"}}))


@pytest.mark.parametrize("collector", [sequential, parallel, macro])
def test_transport_failure_never_saves_successful_raw_cache(collector, monkeypatch, tmp_path):
    session = CandleSession({
        0: candle_page([["2023-01-03 10:00", 100]]),
        1: requests.ConnectionError("connection lost after first page"),
    })
    sec = {"ticker": "SBER", "name": "Sberbank", "engine": "stock",
           "market": "shares", "start_year": 2023}
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)
    if collector is macro:
        monkeypatch.setattr(macro, "MACRO_DIR", tmp_path)
        monkeypatch.setattr(macro, "INSTRUMENTS", [dict(macro.INSTRUMENTS[0], start_year=2023)])
        monkeypatch.setattr(macro, "create_moex_session", lambda: session)
        download = lambda: macro.download_all(current_year=2023, current_month=1)
    else:
        monkeypatch.setattr(collector, "RAW_DIR", tmp_path)
        if collector is sequential:
            download = lambda: sequential.download_security_history(
                session, sec, current_year=2023, current_month=1)
        else:
            monkeypatch.setattr(parallel, "make_session", lambda: session)
            download = lambda: parallel.download_ticker_task(
                sec, current_year=2023, current_month=1)
    with pytest.raises(requests.ConnectionError):
        download()
    assert not list(tmp_path.iterdir())


def test_parallel_main_propagates_worker_failure(monkeypatch, tmp_path):
    for name in ("OUTPUT_DIR", "RAW_DIR", "HOURLY_DIR", "DAILY_DIR", "WEEKLY_DIR"):
        monkeypatch.setattr(parallel, name, tmp_path / name)
    monkeypatch.setattr(parallel, "SECURITIES_TO_DOWNLOAD", [{"ticker": "SBER"}])

    def fail_download(sec):
        raise requests.ConnectionError("failed worker")

    monkeypatch.setattr(parallel, "download_ticker_task", fail_download)
    with pytest.raises(RuntimeError, match="SBER"):
        parallel.main()


@pytest.mark.parametrize("collector", [sequential, parallel, macro])
def test_nonempty_candles_without_columns_are_not_an_empty_month(collector):
    malformed = {"candles": {"columns": [], "data": [["2023-01-03 10:00", 100]]}}
    with pytest.raises(ValueError):
        fetch_month_for(collector, CandleSession({0: malformed, 1: candle_page([])}))


def test_missing_final_daily_close_is_not_replaced_by_earlier_intraday_close():
    frame = pd.DataFrame({
        "begin": ["2023-01-02 10:00", "2023-01-02 22:00", "2023-01-03 10:00"],
        "close": [100.0, float("nan"), 120.0],
    })
    result = add_time_returns(frame)
    assert pd.isna(result.iloc[-1].return_1d)


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_short_indicator_schema_keeps_unknown_values_missing(collector):
    frame = pd.DataFrame({"begin": pd.to_datetime(["2023-01-03 10:00", "2023-01-03 11:00"]),
                          "close": [100.0, 101.0]})
    result = collector.calculate_ml_features(frame)
    assert {"sma_10", "sma_20", "sma_50", "ema_10", "ema_20", "dist_sma_20",
            "dist_sma_50", "ma_trend_cross", "bollinger_width", "bollinger_pct_b",
            "atr_14", "natr_14", "rsi_14", "adx_14", "trend_strength_confidence",
            "volume_ratio_20"} <= set(result)
    assert result.ma_trend_cross.isna().all()
    assert result.volume_ratio_20.isna().all()
    assert result.atr_14.isna().all()
    assert "volume" not in result


def test_collectors_share_one_indicator_implementation():
    assert parallel.calculate_ml_features is sequential.calculate_ml_features


def test_indicators_do_not_mix_instruments(candles):
    second = candles.assign(ticker="VTBR", close=candles.close * 10,
                            high=candles.high * 10, low=candles.low * 10)
    combined = sequential.calculate_ml_features(pd.concat([candles, second], ignore_index=True))
    reference = sequential.calculate_ml_features(second)
    pd.testing.assert_frame_equal(combined[combined.ticker.eq("VTBR")].reset_index(drop=True), reference)


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_empty_audit_and_aggregation_are_supported(collector):
    assert collector.validate_and_audit(pd.DataFrame(), "SBER")["status"] == "EMPTY"
    daily, weekly = collector.aggregate_daily_and_weekly(pd.DataFrame())
    assert daily.empty and weekly.empty


@pytest.mark.parametrize("collector", [sequential, parallel])
def test_aggregation_does_not_invent_missing_volume_or_replace_final_close(collector):
    frame = pd.DataFrame({
        "ticker": ["SBER", "SBER"], "sec_name": ["Sberbank", "Sberbank"],
        "begin": pd.to_datetime(["2023-01-03 10:00", "2023-01-03 11:00"]),
        "end": pd.to_datetime(["2023-01-03 10:59", "2023-01-03 11:59"]),
        "open": [100.0, 101.0], "high": [101.0, 102.0], "low": [99.0, 100.0],
        "close": [100.0, float("nan")],
    })
    daily, weekly = collector.aggregate_daily_and_weekly(frame)
    for result in (daily, weekly):
        assert result.volume.isna().all()
        assert result.value.isna().all()
        assert result.close.isna().all()
        assert result.hourly_bars.tolist() == [2]
