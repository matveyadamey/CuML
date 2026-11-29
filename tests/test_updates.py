"""Deterministic update boundaries; HTTP is replaced only at source boundaries."""
import json

import pandas as pd
import pytest
import requests

import dataset_io as io
import restore_dataset_inputs as restore
import update_dataset as updater


def candle(begin, close=100.0):
    stamp = pd.Timestamp(begin)
    return dict(ticker="SBER", sec_name="Sberbank", begin=stamp,
                end=stamp + pd.Timedelta(minutes=59, seconds=59),
                open=close, close=close, high=close, low=close, volume=0.0, value=0.0)


def test_closed_candles_use_nominal_hour_and_moscow_timezone():
    rows = pd.DataFrame([candle("2023-01-03 10:00"), candle("2023-01-03 11:00")])
    rows.loc[1, "end"] = pd.Timestamp("2023-01-03 11:02")
    result = io.closed_candles(rows, "2023-01-03T08:30:00Z")
    assert result.begin.tolist() == [pd.Timestamp("2023-01-03 10:00")]


def test_upsert_preserves_untouched_rows_and_noop_provenance():
    original = pd.DataFrame([candle("2023-01-03 10:00"), candle("2023-01-03 11:00")])
    first = io.upsert_observations(pd.DataFrame(), original, ["ticker", "begin"], "2023-01-04")
    repeat = io.upsert_observations(first, original.iloc[:1], ["ticker", "begin"], "2023-01-05")
    pd.testing.assert_frame_equal(first, repeat)
    changed = io.upsert_observations(first, pd.DataFrame([candle("2023-01-03 11:00", 105)]),
                                     ["ticker", "begin"], "2023-01-06")
    assert changed.close.tolist() == [100, 105]
    assert changed.revision_count.tolist() == [0, 1]
    assert changed.iloc[-1].revision_observed_at == pd.Timestamp("2023-01-06")
    assert changed.iloc[-1].observed_at == pd.Timestamp("2023-01-04")


def test_cache_closed_month_reuses_completed_response_but_current_month_refetches(tmp_path, monkeypatch):
    calls = []
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(restore, "create_moex_session", Session)
    def fetch(session, sec, year, month):
        calls.append((year, month))
        return pd.DataFrame([candle(f"{year}-{month:02d}-03 10:00")])
    monkeypatch.setattr(restore, "fetch_month_candles", fetch)
    sec = dict(ticker="SBER")
    restore.fetch_cached_month(tmp_path, sec, 2023, 1, as_of="2023-02-10")
    restore.fetch_cached_month(tmp_path, sec, 2023, 1, as_of="2023-02-10")
    restore.fetch_cached_month(tmp_path, sec, 2023, 2, as_of="2023-02-10")
    restore.fetch_cached_month(tmp_path, sec, 2023, 2, as_of="2023-02-11")
    assert calls == [(2023, 1), (2023, 2), (2023, 2)]


def test_failed_month_does_not_create_cache(tmp_path, monkeypatch):
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(restore, "create_moex_session", Session)
    def fail(*args): raise requests.ConnectionError("lost later page")
    monkeypatch.setattr(restore, "fetch_month_candles", fail)
    with pytest.raises(requests.ConnectionError):
        restore.fetch_cached_month(tmp_path, dict(ticker="SBER"), 2023, 1, as_of="2023-02-10")
    assert not list(tmp_path.iterdir())


def test_source_range_uses_checkpoint_not_stale_last_trade_and_caps_inactive():
    sec = dict(ticker="SBER", start_year=2011)
    old = pd.DataFrame([candle("2023-01-03 10:00")])
    start, stop = updater.source_range(sec, old, "2023-02-10 15:00", "2023-02-10 16:00", 48)
    assert start == pd.Timestamp("2023-02-08 15:00")
    assert stop == pd.Timestamp("2023-02-10 16:00")
    inactive = dict(sec, active_until="2023-01-04")
    assert updater.source_range(inactive, old, "2023-02-10", "2023-02-11", 48) is None


def test_source_update_duplicate_cutoff_revision_and_failure_resume(tmp_path, monkeypatch):
    path = tmp_path / "raw.parquet"
    io.atomic_parquet(pd.DataFrame([candle("2023-01-03 10:00")]), path)
    sec = dict(ticker="SBER", start_year=2023)
    calls = []
    responses = [pd.DataFrame([candle("2023-01-03 10:00", 101), candle("2023-01-03 11:00", 102),
                               candle("2023-01-03 12:00", 103)])]
    def fetch(*args):
        calls.append(args)
        return responses[0]
    monkeypatch.setattr(updater, "fetch_source_range", fetch)
    state = {}
    updater.update_hourly_source(sec, path, state, "2023-01-03 12:30", 48)
    first = pd.read_parquet(path)
    assert first.close.tolist() == [101, 102]
    updater.update_hourly_source(sec, path, state, "2023-01-03 12:30", 48)
    pd.testing.assert_frame_equal(first, pd.read_parquet(path))
    assert state["SBER"] == "2023-01-03T12:30:00"
    def fail(*args): raise requests.ConnectionError("offline")
    monkeypatch.setattr(updater, "fetch_source_range", fail)
    with pytest.raises(requests.ConnectionError):
        updater.update_hourly_source(sec, path, state, "2023-01-03 13:00", 48)
    assert state["SBER"] == "2023-01-03T12:30:00"
    pd.testing.assert_frame_equal(first, pd.read_parquet(path))
    monkeypatch.setattr(updater, "fetch_source_range", fetch)
    updater.update_hourly_source(sec, path, state, "2023-01-03 13:30", 48)
    assert pd.read_parquet(path).close.tolist() == [101, 102, 103]
    assert state["SBER"] == "2023-01-03T13:30:00"


def test_revised_daily_snapshot_not_backdated_and_previous_snapshot_retained(tmp_path):
    path = tmp_path / "daily.parquet"
    old = pd.DataFrame([dict(date=pd.Timestamp("2023-01-03"), rate=5.0)])
    restore.persist_daily_source(old, path, "2023-01-04 12:00")
    restore.persist_daily_source(old.assign(rate=6.0), path, "2023-01-05 12:00")
    current = pd.read_parquet(path)
    snapshots = pd.read_parquet(path.with_name(path.stem + "_revisions.parquet"))
    assert current.iloc[0].available_from == pd.Timestamp("2023-01-05 12:00")
    assert snapshots.rate.tolist() == [5.0, 6.0]


def test_cbr_curve_header_handles_current_source_maturity_row():
    html = '<table class="data"><tr><th rowspan="2">Дата</th><th colspan="3">Срок</th></tr>' \
           '<tr><th>1</th><th>5</th><th>10</th></tr><tr><td>03.01.2023</td>' \
           '<td>7,1</td><td>8,2</td><td>9,3</td></tr></table>'
    result = restore.parse_curve_html(html)
    assert result.iloc[0].ofz_yield_10y == 9.3


def test_orchestrator_never_builds_features_after_failed_source(tmp_path, monkeypatch):
    io.atomic_parquet(pd.DataFrame([candle("2023-01-03 10:00")]), tmp_path / "moex_banks_hourly_master.parquet")
    monkeypatch.setattr(updater, "SECURITIES_TO_DOWNLOAD", [dict(ticker="SBER", start_year=2023)])
    def fail(*args, **kwargs): raise requests.ConnectionError("offline")
    monkeypatch.setattr(updater, "update_hourly_source", fail)
    with pytest.raises(requests.ConnectionError):
        updater.update_dataset(tmp_path, "2023-01-03 12:00", workers=1)
    assert not (tmp_path / "update_state.json").exists()


def test_source_range_initialization_and_existing_candle_are_dynamic():
    sec = dict(ticker="SBER", start_year=2030)
    start, stop = updater.source_range(sec, pd.DataFrame(), None, "2031-02-10", 48)
    assert start == pd.Timestamp("2030-01-01")
    assert stop == pd.Timestamp("2031-02-10")
    rows = pd.DataFrame([candle("2031-02-08 13:00")])
    assert updater.source_range(sec, rows, None, "2031-02-10", 48)[0] == pd.Timestamp("2031-02-06 13:00")


def test_atomic_parquet_failure_leaves_previous_file_intact(tmp_path, monkeypatch):
    path = tmp_path / "source.parquet"
    io.atomic_parquet(pd.DataFrame({"value": [1]}), path)
    def fail(self, path, **kwargs):
        path.write_bytes(b"incomplete")
        raise OSError("disk failure")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    with pytest.raises(OSError):
        io.atomic_parquet(pd.DataFrame({"value": [2]}), path)
    assert pd.read_parquet(path).value.tolist() == [1]
    assert [item.name for item in tmp_path.iterdir()] == ["source.parquet"]


def test_fundamental_refresh_retains_missing_reports_and_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(restore, "TARGET_BANKS", ["SBER"])
    records = [dict(ticker="SBER", year=2022, available_from=pd.Timestamp("2023-04-01"), profit=100.0),
               dict(ticker="SBER", year=2023, available_from=pd.Timestamp("2024-04-01"), profit=200.0)]
    calls = []
    def fetch(ticker, **kwargs):
        calls.append(ticker)
        return records
    monkeypatch.setattr(restore, "parse_bank_fundamentals", fetch)
    restore.refresh_fundamentals(tmp_path, "2024-05-01", observed_at="2024-06-01")
    restore.refresh_fundamentals(tmp_path, "2024-05-01", observed_at="2024-06-02")
    assert calls == ["SBER"]
    records[:] = [dict(records[0], profit=110.0)]
    result = restore.refresh_fundamentals(tmp_path, "2024-05-02", observed_at="2024-06-02")
    assert result.year.tolist() == [2022, 2023]
    assert result.profit.tolist() == [110.0, 200.0]
    assert result.iloc[0].available_from == pd.Timestamp("2024-06-02")
    versions = pd.read_parquet(tmp_path / "smartlab_bank_fundamentals_history_revisions.parquet")
    assert versions[versions.year.eq(2022)].profit.tolist() == [100.0, 110.0]


def test_successful_orchestrator_passes_explicit_moscow_cutoff_to_v2(tmp_path, monkeypatch):
    import build_v2_expert_feature_store as v2
    io.atomic_parquet(pd.DataFrame([candle("2023-01-03 10:00")]), tmp_path / "moex_banks_hourly_master.parquet")
    monkeypatch.setattr(updater, "SECURITIES_TO_DOWNLOAD", [dict(ticker="SBER", start_year=2023)])
    monkeypatch.setattr(updater, "MACRO_SECURITIES", [])
    monkeypatch.setattr(updater, "fetch_source_range", lambda *args: pd.DataFrame([candle("2023-01-03 11:00")]))
    calls = []
    monkeypatch.setattr(updater, "restore_cbr", lambda path, cutoff, **kwargs: calls.append(("cbr", cutoff)))
    monkeypatch.setattr(updater, "refresh_fundamentals", lambda path, cutoff: calls.append(("fund", cutoff)))
    def build(**kwargs):
        calls.append(("v2", kwargs["as_of"]))
        assert kwargs["dataset_dir"] == tmp_path
        return pd.read_parquet(tmp_path / "moex_banks_hourly_master.parquet")
    monkeypatch.setattr(v2, "build_v2_feature_store", build)
    result = updater.update_dataset(tmp_path, "2023-01-03T09:00:00Z", workers=1)
    assert result.begin.tolist() == list(pd.to_datetime(["2023-01-03 10:00", "2023-01-03 11:00"]))
    assert calls == [(name, pd.Timestamp("2023-01-03 12:00")) for name in ("cbr", "fund", "v2")]
    state = json.loads((tmp_path / "update_state.json").read_text())
    assert state["last_complete_cutoff"] == "2023-01-03T12:00:00"


def test_partial_month_refresh_keeps_rows_missing_from_later_response(tmp_path, monkeypatch):
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(restore, "create_moex_session", Session)
    response = [candle("2023-01-03 10:00"), candle("2023-01-04 10:00")]
    monkeypatch.setattr(restore, "fetch_month_candles", lambda *args: pd.DataFrame(response))
    sec = dict(ticker="SBER")
    restore.fetch_cached_month(tmp_path, sec, 2023, 1, as_of="2023-01-10")
    response[:] = [candle("2023-01-03 10:00", 105)]
    result = restore.fetch_cached_month(tmp_path, sec, 2023, 1, as_of="2023-01-11")
    assert result.close.tolist() == [105, 100]
    metadata = json.loads((tmp_path / "SBER_2023-01.json").read_text())
    assert metadata["complete"] is False
    assert metadata["checked_until"] is None


def test_initial_key_rate_availability_is_effective_date(tmp_path):
    source = pd.DataFrame([dict(date=pd.Timestamp("2023-01-03"), key_rate_pct=5.0)])
    result = restore.persist_daily_source(source, tmp_path / "cbr_key_rate_daily.parquet", "2023-01-04")
    assert result.iloc[0].available_from == pd.Timestamp("2023-01-03")


def test_checkpoint_never_rewinds_when_building_an_older_cutoff(tmp_path, monkeypatch):
    path = tmp_path / "raw.parquet"
    io.atomic_parquet(pd.DataFrame([candle("2023-01-03 10:00")]), path)
    state = {"SBER": "2023-01-03T14:00:00"}
    monkeypatch.setattr(updater, "fetch_source_range", lambda *args: pd.DataFrame([candle("2023-01-03 10:00")]))
    updater.update_hourly_source(dict(ticker="SBER", start_year=2023), path, state, "2023-01-03 12:00")
    assert state["SBER"] == "2023-01-03T14:00:00"


def test_hourly_macro_snapshots_append_only_new_or_changed_keys(tmp_path):
    path = tmp_path / "RGBI_hourly.parquet"
    original = pd.DataFrame([candle("2023-01-03 10:00"), candle("2023-01-03 11:00")]).assign(ticker="RGBI")
    restore.persist_hourly_source(original, path, "2023-01-03 12:00")
    restore.persist_hourly_source(original, path, "2023-01-04 12:00")
    versions_path = tmp_path / "RGBI_hourly_revisions.parquet"
    assert len(pd.read_parquet(versions_path)) == 2
    revision = pd.DataFrame([candle("2023-01-03 10:00", 105)]).assign(ticker="RGBI")
    current = restore.persist_hourly_source(revision, path, "2023-01-05 12:00")
    versions = pd.read_parquet(versions_path)
    assert len(versions) == 3
    first_hour = versions[versions.begin.eq(pd.Timestamp("2023-01-03 10:00"))]
    assert first_hour.close.tolist() == [100, 105]
    assert first_hour.available_from.tolist() == [pd.Timestamp("2023-01-03 11:00"), pd.Timestamp("2023-01-05 12:00")]
    assert current[current.begin.eq(pd.Timestamp("2023-01-03 11:00"))].close.tolist() == [100]


def test_cache_failed_data_write_cannot_leave_a_completed_watermark(tmp_path, monkeypatch):
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(restore, "create_moex_session", Session)
    monkeypatch.setattr(restore, "fetch_month_candles", lambda *args: pd.DataFrame([candle("2023-01-03 10:00")]))
    def fail(*args): raise OSError("disk full")
    monkeypatch.setattr(restore, "atomic_parquet", fail)
    with pytest.raises(OSError):
        restore.fetch_cached_month(tmp_path, dict(ticker="SBER"), 2023, 1, as_of="2023-02-10")
    state = json.loads((tmp_path / "SBER_2023-01.json").read_text())
    assert state["complete"] is False
    assert state["checked_until"] is None
    assert not (tmp_path / "SBER_2023-01.parquet").exists()


def test_orchestrator_preserves_repaired_master_hours_when_raw_cache_exists(tmp_path, monkeypatch):
    import build_v2_expert_feature_store as v2
    complete = pd.DataFrame([candle("2023-01-02 10:00", 90), candle("2023-01-03 10:00", 100)])
    io.atomic_parquet(complete, tmp_path / "moex_banks_hourly_master.parquet")
    io.atomic_parquet(complete.iloc[-1:], tmp_path / "raw/SBER_hourly_raw.parquet")
    monkeypatch.setattr(updater, "SECURITIES_TO_DOWNLOAD", [dict(ticker="SBER", start_year=2023)])
    monkeypatch.setattr(updater, "MACRO_SECURITIES", [])
    monkeypatch.setattr(updater, "fetch_source_range", lambda *args: complete.iloc[-1:])
    monkeypatch.setattr(updater, "restore_cbr", lambda *args, **kwargs: None)
    monkeypatch.setattr(updater, "refresh_fundamentals", lambda *args: None)
    monkeypatch.setattr(v2, "build_v2_feature_store", lambda **kwargs: pd.read_parquet(
        kwargs["dataset_dir"] / "moex_banks_hourly_master.parquet"))
    result = updater.update_dataset(tmp_path, "2023-01-03 12:00", workers=1)
    assert result.close.tolist() == [90, 100]
    assert pd.read_parquet(tmp_path / "raw/SBER_hourly_raw.parquet").close.tolist() == [90, 100]


def test_zero_overlap_keeps_previously_unfinished_boundary_hour(tmp_path, monkeypatch):
    path = tmp_path / "raw.parquet"
    io.atomic_parquet(pd.DataFrame([candle("2023-01-03 11:00")]), path)
    state = {"SBER": "2023-01-03T12:30:00"}
    monkeypatch.setattr(updater, "fetch_source_range", lambda *args: pd.DataFrame([candle("2023-01-03 12:00", 105)]))
    result = updater.update_hourly_source(dict(ticker="SBER", start_year=2023), path, state,
                                          "2023-01-03 13:30", overlap_hours=0)
    assert result.close.tolist() == [100, 105]


def test_revision_recovery_preserves_version_after_current_file_write_failure(tmp_path, monkeypatch):
    path = tmp_path / "daily.parquet"
    source = pd.DataFrame({"date": [pd.Timestamp("2023-01-01")], "rate": [1.]})
    restore.persist_daily_source(source, path, "2023-01-02")
    original_write = restore.atomic_parquet
    def fail_current(frame, destination):
        if destination == path:
            raise OSError("current write interrupted after snapshots")
        original_write(frame, destination)
    monkeypatch.setattr(restore, "atomic_parquet", fail_current)
    with pytest.raises(OSError):
        restore.persist_daily_source(source.assign(rate=2.), path, "2023-01-03")
    monkeypatch.setattr(restore, "atomic_parquet", original_write)
    restore.persist_daily_source(source.assign(rate=3.), path, "2023-01-04")
    versions = pd.read_parquet(tmp_path / "daily_revisions.parquet")
    assert versions.rate.tolist() == [1., 2., 3.]
    assert versions.revision_count.tolist() == [0, 1, 2]
    assert pd.read_parquet(path).iloc[0].rate == 3.


class PrefixSession:
    """Only external HTTP is replaced; caches, versions and joins stay real."""
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def get(self, url, **kwargs):
        class Response:
            def raise_for_status(self): pass
            def json(self):
                return {"borders": {"columns": ["begin", "end", "interval"],
                                    "data": [["2013-10-21 16:00:00", "2026-11-27 18:59:59", 60]]}}
        return Response()


@pytest.mark.parametrize("cold", [False, True])
def test_current_checkpoint_repairs_hourly_prefix_and_reuses_complete_months(tmp_path, monkeypatch, cold):
    import build_v2_expert_feature_store as v2
    path = tmp_path / "macro/GLDRUB_TOM_hourly.parquet"
    sec = dict(ticker="GLDRUB_TOM", engine="currency", market="selt")
    if not cold:
        restore.persist_hourly_source(pd.DataFrame([candle("2014-01-09 11:00", 1400)]).assign(
            ticker="GLDRUB_TOM"), path, "2014-01-10")
    monkeypatch.setattr(restore, "create_moex_session", PrefixSession)
    calls = []
    def fetch(session, security, year, month):
        calls.append((year, month))
        if (year, month) == (2013, 10):
            return pd.DataFrame([candle("2013-10-21 16:00", 1350.75),
                                 candle("2013-10-21 17:00", 1352.10)]).assign(ticker="GLDRUB_TOM")
        if (year, month) == (2014, 1):
            return pd.DataFrame([candle("2014-01-09 11:00", 1400)]).assign(ticker="GLDRUB_TOM")
        return pd.DataFrame()
    monkeypatch.setattr(restore, "fetch_month_candles", fetch)
    def unexpected(*args): raise AssertionError("newer source range must not be refetched")
    monkeypatch.setattr(updater, "fetch_source_range", unexpected)
    state = {"GLDRUB_TOM": "2014-02-01T00:00:00"}
    result = updater.update_hourly_source(sec, path, state, "2014-02-01", 0, history_start="2011-11-17")
    assert result.close.tolist() == [1350.75, 1352.10, 1400]
    versions = pd.read_parquet(path.with_name("GLDRUB_TOM_hourly_revisions.parquet"))
    assert versions.revision_count.tolist() == [0, 0, 0]
    grid = pd.DataFrame({"begin": pd.to_datetime(["2013-10-21 15:00", "2013-10-21 16:00",
                                                  "2013-10-21 17:00", "2013-10-21 18:00"])})
    joined = v2.merge_hourly_macro(grid, path, "gold")
    assert pd.isna(joined.iloc[0].gold_close)
    assert joined.gold_close.iloc[1:].tolist() == [1350.75, 1352.10, 1352.10]
    assert joined.iloc[2].gold_return_1h == pytest.approx(1352.10 / 1350.75 - 1)
    assert pd.isna(joined.iloc[3].gold_return_1h)
    assert joined.iloc[1].gold_available_from == pd.Timestamp("2013-10-21 17:00")
    first_calls = list(calls)
    repeat = updater.update_hourly_source(sec, path, state, "2014-02-01", 0, history_start="2011-11-17")
    pd.testing.assert_frame_equal(result, repeat)
    pd.testing.assert_frame_equal(versions, pd.read_parquet(path.with_name("GLDRUB_TOM_hourly_revisions.parquet")))
    assert calls == first_calls
    assert all(year < 2014 or month == 1 for year, month in calls)


def test_hourly_prefix_failure_does_not_mark_coverage_complete(tmp_path, monkeypatch):
    path = tmp_path / "macro/GLDRUB_TOM_hourly.parquet"
    old = pd.DataFrame([candle("2014-01-09 11:00", 1400)]).assign(ticker="GLDRUB_TOM")
    restore.persist_hourly_source(old, path, "2014-01-10")
    monkeypatch.setattr(restore, "create_moex_session", PrefixSession)
    calls = []
    broken = [True]
    def fetch(session, sec, year, month):
        calls.append((year, month))
        if month == 11 and broken[0]:
            raise requests.ConnectionError("prefix second month interrupted")
        return pd.DataFrame([candle(f"{year}-{month:02d}-22 16:00", 1350)]).assign(ticker="GLDRUB_TOM")
    monkeypatch.setattr(restore, "fetch_month_candles", fetch)
    sec = dict(ticker="GLDRUB_TOM", engine="currency", market="selt")
    state = {"GLDRUB_TOM": "2014-02-01"}
    with pytest.raises(requests.ConnectionError):
        updater.update_hourly_source(sec, path, state, "2014-02-01", 0, history_start="2011-11-17")
    assert pd.read_parquet(path).close.tolist() == [1400]
    broken[0] = False
    result = updater.update_hourly_source(sec, path, state, "2014-02-01", 0, history_start="2011-11-17")
    assert result.begin.min() == pd.Timestamp("2013-10-22 16:00")
    assert calls.count((2013, 10)) == 1
    assert calls.count((2013, 11)) == 2
    assert not result.duplicated(["ticker", "begin"]).any()


def test_ofz_prefix_repairs_first_master_derivatives_without_backdating_revised_yields(tmp_path, monkeypatch):
    import build_v2_expert_feature_store as v2
    path = tmp_path / "cbr_ofz_zcyc_daily.parquet"
    later = pd.DataFrame({"date": pd.to_datetime(["2014-01-06", "2014-01-07"]),
                          "ofz_yield_1y": [7., 8.], "ofz_yield_5y": [8., 9.], "ofz_yield_10y": [9., 10.]})
    later["source_url"] = "https://www.cbr.ru/hd_base/zcyc_params/"
    # Legacy caches contain truncated derived warmup, not revised source yields.
    later["ofz_yield_1y_change_5d"] = float("nan")
    restore.persist_daily_source(later, path, "2014-01-08")
    restore.persist_daily_source(later.iloc[:1].assign(ofz_yield_1y=70.), path, "2026-11-29")
    revisions_before = pd.read_parquet(tmp_path / "cbr_ofz_zcyc_daily_revisions.parquet")
    io.atomic_json({name: "2026-11-28" for name in ("KeyRate", "bliquidity", "zcyc_params")},
                   tmp_path / "cbr_source_state.json")
    for name in ("cbr_key_rate_daily.parquet", "cbr_banking_liquidity_daily.parquet"):
        io.atomic_parquet(pd.DataFrame({"date": [pd.Timestamp("2014-01-01")]}), tmp_path / name)
    interrupted = [True]
    dates = list(pd.bdate_range("2011-10-01", "2011-11-16")) + [pd.Timestamp("2013-12-30")]
    calls = []
    class Session(PrefixSession):
        def get(self, url, params, **kwargs):
            lower = pd.to_datetime(params["UniDbQuery.From"], format="%d.%m.%Y")
            upper = pd.to_datetime(params["UniDbQuery.To"], format="%d.%m.%Y")
            calls.append((lower, upper))
            if lower.year == 2012 and interrupted[0]:
                raise requests.ConnectionError("OFZ prefix interrupted before final chunk")
            rows = "".join(f"<tr><td>{d:%d.%m.%Y}</td><td>{i + 1}</td><td>{i + 2}</td><td>{i + 3}</td></tr>"
                           for i, d in enumerate(dates) if lower <= d <= upper)
            class Response:
                text = '<table class="data"><tr><th>Дата</th><th>1</th><th>5</th><th>10</th></tr>' + rows + '</table>'
                def raise_for_status(self): pass
            return Response()
    monkeypatch.setattr(restore, "create_moex_session", Session)
    with pytest.raises(requests.ConnectionError):
        restore.restore_cbr(tmp_path, "2026-11-28", history_start="2011-11-17", observed_at="2026-11-29")
    assert "ofz_history_start" not in json.loads((tmp_path / "cbr_source_state.json").read_text())
    pd.testing.assert_frame_equal(revisions_before, pd.read_parquet(tmp_path / "cbr_ofz_zcyc_daily_revisions.parquet"))
    interrupted[0] = False
    restore.restore_cbr(tmp_path, "2012-01-01", history_start="2011-11-17", observed_at="2026-11-29")
    restore.restore_cbr(tmp_path, "2026-11-28", history_start="2011-11-17", observed_at="2026-11-29")
    assert pd.Timestamp("2013-12-30") in pd.read_parquet(path).date.tolist()
    grid = pd.DataFrame({"observation_time": pd.to_datetime(["2011-11-16 23:00", "2011-11-17 10:00",
                                                            "2014-01-07 10:00", "2026-11-29 12:00"])})
    result = v2.merge_daily_macro(grid, path, v2.ZCYC_COLS, "zcyc", 1)
    assert result.iloc[1].ofz_yield_1y == dates.index(pd.Timestamp("2011-11-16")) + 1
    assert result.iloc[1].ofz_yield_1y_change_5d == 5.
    assert result.iloc[1].zcyc_source_date == pd.Timestamp("2011-11-16")
    assert result.iloc[0].zcyc_source_date < pd.Timestamp("2011-11-16")
    assert result.iloc[2].ofz_yield_1y == 7.
    assert pd.notna(result.iloc[2].ofz_yield_1y_change_5d)
    assert result.iloc[3].ofz_yield_1y == 8.
    assert result.iloc[3].ofz_slope_change_1d == 63.
    versions = pd.read_parquet(tmp_path / "cbr_ofz_zcyc_daily_revisions.parquet")
    pd.testing.assert_frame_equal(revisions_before, versions[versions.date.ge(pd.Timestamp("2014-01-01"))].reset_index(drop=True))
    first_calls = list(calls)
    restore.restore_cbr(tmp_path, "2026-11-28", history_start="2011-11-17", observed_at="2026-11-30")
    assert calls == first_calls
    pd.testing.assert_frame_equal(versions, pd.read_parquet(tmp_path / "cbr_ofz_zcyc_daily_revisions.parquet"))


def test_hourly_prefix_resumes_after_increasing_historical_cutoff(tmp_path, monkeypatch):
    path = tmp_path / "macro/GLDRUB_TOM_hourly.parquet"
    restore.persist_hourly_source(pd.DataFrame([candle("2014-01-09 11:00", 1400)]).assign(
        ticker="GLDRUB_TOM"), path, "2014-01-10")
    monkeypatch.setattr(restore, "create_moex_session", PrefixSession)
    def fetch(session, sec, year, month):
        return pd.DataFrame([candle(f"{year}-{month:02d}-22 16:00", month)]).assign(ticker="GLDRUB_TOM")
    monkeypatch.setattr(restore, "fetch_month_candles", fetch)
    sec = dict(ticker="GLDRUB_TOM", engine="currency", market="selt")
    restore.restore_hourly_prefix(sec, path, tmp_path / "collection_cache", "2011-11-17", "2013-11-01")
    result = restore.restore_hourly_prefix(sec, path, tmp_path / "collection_cache", "2011-11-17", "2014-02-01")
    assert result.close.tolist() == [10, 11, 12, 1400]


def test_current_metadata_is_not_erased_by_equal_revision_snapshot(tmp_path):
    path = tmp_path / "macro.parquet"
    restore.persist_daily_source(pd.DataFrame({"date": [pd.Timestamp("2023-01-01")], "rate": [1.]}),
                                 path, "2023-01-02")
    current = pd.read_parquet(path)
    current["source_url"] = "https://source.example/history"
    io.atomic_parquet(current, path)
    result = restore.persist_versioned_source(pd.DataFrame(), path, ["date"], "2023-01-03")
    assert result.iloc[0].source_url == "https://source.example/history"
