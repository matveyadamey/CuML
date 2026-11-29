"""Behavior boundaries for label-free audits and opt-in offline model examples."""
import importlib
import json

import numpy as np
import pandas as pd
import pytest

import generate_coverage_audit as audit
import run_expert_baseline_experiments as baseline
import streaming_predict as replay


def _hourly():
    return pd.DataFrame({
        "ticker": ["SBER", "SBER", "SBER", "IMOEX"],
        "begin": pd.to_datetime(["2024-01-02 10:00", "2024-01-02 11:00", "2024-01-02 11:00", "2024-01-03 10:00"]),
        "open": [10., 11., 11., 100.], "high": [11., 12., 10., 101.],
        "low": [9., 10., 10., 99.], "close": [10., 11., 11., 100.],
        "volume": [1., 0., -1., 2.], "value": [10., 0., -11., 200.],
        "return_1h": [np.nan, 0., np.nan, .1],
        "rgbi_close": [100., 100., np.nan, 101.],
        "rgbi_available_from": pd.to_datetime(["2024-01-02 11:00", "2024-01-02 11:00", None, "2024-01-03 11:00"]),
        "rgbi_is_missing": [False, True, None, False],
    })


def _write_splits(path, frame):
    path.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        frame.to_parquet(path / f"{split}.parquet", index=False)


def _labeled():
    frame = pd.DataFrame({feature: [1., 2., 3.] for feature in baseline.FEATURES_C})
    frame["ticker"] = ["SBER", "SBER", "IMOEX"]
    frame["begin"] = pd.date_range("2024-01-01 10:00", periods=3, freq="h")
    frame["close"] = [100., 101., 999.]
    frame["sec_name"] = ["Sber", "Sber", "Index"]
    for horizon in ("1d", "1w"):
        frame[f"target_return_{horizon}"] = [-.01, .02, .99]
        frame[f"target_dir_{horizon}"] = [0., 1., 1.]
    return frame


def test_audit_counts_every_hour_without_targets_and_preserves_unknowns():
    result = audit.audit_frame(_hourly())
    assert result["rows"] == 4
    assert result["observed_dates"] == 2
    assert result["observed_hours"] == 3
    assert result["duplicate_key_rows"] == 2
    assert result["duplicate_extra_rows"] == 1
    assert result["first_record"] == "2024-01-02T10:00:00+03:00"
    assert result["last_record"] == "2024-01-03T10:00:00+03:00"
    sber = next(row for row in result["coverage"] if row["ticker"] == "SBER")
    assert sber["rows"] == 3
    assert sber["observed_hours"] == 2
    assert sber["returns"]["return_1h"]["missing_rows"] == 2
    assert sber["returns"]["return_1h"]["zero_pct_observed"] == 100.
    assert result["ohlcv_faults"]["price_bounds_rows"] == 1
    assert result["ohlcv_faults"]["negative_volume_rows"] == 1
    assert result["macro"]["rgbi"]["values"]["rgbi_close"]["missing_pct"] == 25.
    assert result["macro"]["rgbi"]["missing_flag"]["unknown_rows"] == 1
    assert result["macro"]["rgbi"]["missing_flag"]["true_pct_observed"] == pytest.approx(100 / 3)
    assert result["macro"]["rgbi"]["age_hours"]["mean"] == pytest.approx(1 / 3)


def test_audit_absent_measurements_are_unknown_not_zero():
    frame = _hourly().drop(columns=["return_1h", "volume", "value"])
    result = audit.audit_frame(frame)
    assert result["returns"]["return_1h"]["missing_rows"] == len(frame)
    assert result["returns"]["return_1h"]["zero_pct_observed"] is None
    assert result["ohlcv_faults"]["negative_volume_rows"] is None
    assert result["ohlcv_faults"]["negative_value_rows"] is None


def test_audit_writes_machine_readable_report_at_requested_dataset(tmp_path):
    store = tmp_path / "feature_store_v2"
    store.mkdir()
    _hourly().to_parquet(store / "moex_banks_v2_feature_store.parquet", index=False)
    result = audit.run_audit(tmp_path)
    saved = json.loads((tmp_path / "DATA_COVERAGE_AUDIT.json").read_text(encoding="utf-8"))
    assert saved["rows"] == result["rows"] == 4
    assert saved["coverage"] == result["coverage"]
    assert (tmp_path / "DATA_COVERAGE_AUDIT.md").exists()


@pytest.mark.parametrize("loader", [baseline.load_data, replay.StreamingEngine])
def test_model_examples_reject_label_free_parquets_before_fitting(tmp_path, loader):
    _write_splits(tmp_path, _hourly())
    with pytest.raises(ValueError, match="target_return_1d"):
        loader(tmp_path)


def test_offline_loader_excludes_indices_without_dropping_bank_rows(tmp_path):
    frame = _labeled()
    frame.loc[0, "return_1h"] = np.nan
    _write_splits(tmp_path, frame)
    train, val = baseline.load_data(tmp_path)
    assert train.ticker.tolist() == ["SBER", "SBER"]
    assert val.ticker.tolist() == ["SBER", "SBER"]
    assert train.return_1h.tolist() == [2., 2.]
    assert "target_return_1d" in train


def test_model_validation_rejects_nonbinary_external_labels(tmp_path):
    frame = _labeled()
    frame.loc[0, "target_dir_1d"] = 2.
    _write_splits(tmp_path, frame)
    with pytest.raises(ValueError, match="target_dir_1d"):
        baseline.load_data(tmp_path)


def test_model_validation_rejects_empty_labeled_horizon(tmp_path):
    frame = _labeled()
    frame["target_return_1w"] = np.nan
    _write_splits(tmp_path, frame)
    with pytest.raises(ValueError, match="1w"):
        baseline.load_data(tmp_path)


@pytest.mark.parametrize("module_name", ["run_expert_baseline_experiments", "streaming_predict"])
def test_cli_requires_explicit_labeled_directory_and_can_validate_without_ml(tmp_path, module_name):
    module = importlib.import_module(module_name)
    with pytest.raises(SystemExit) as help_exit:
        module.main(["--help"])
    assert help_exit.value.code == 0
    with pytest.raises(SystemExit) as missing_exit:
        module.main([])
    assert missing_exit.value.code == 2
    _write_splits(tmp_path, _labeled())
    assert module.main(["--labeled-dir", str(tmp_path), "--validate-only"]) == 0
    assert not (tmp_path / "offline_baseline_results").exists()
    assert not (tmp_path / "offline_replay_results").exists()


def test_audit_uses_hour_close_availability_and_moscow_dates():
    frame = _hourly().iloc[[0]].copy()
    frame["begin"] = pd.to_datetime(["2024-01-01 22:00Z"])
    frame["observation_time"] = pd.to_datetime(["2024-01-01 23:00Z"])
    frame["rgbi_available_from"] = pd.to_datetime(["2024-01-01 21:00Z"])
    frame["fundamental_available_from"] = pd.to_datetime(["2020-01-01"])
    result = audit.audit_frame(frame)
    assert result["first_record"] == "2024-01-02T01:00:00+03:00"
    assert result["daily_coverage"][0]["date"] == "2024-01-02"
    assert result["macro"]["rgbi"]["age_hours"]["mean"] == 2.
    assert "fundamental" not in result["macro"]


def test_audit_all_missing_ohlcv_is_not_reported_as_clean_zero_faults():
    frame = _hourly()
    frame[["open", "high", "low", "close", "volume", "value"]] = np.nan
    faults = audit.audit_frame(frame)["ohlcv_faults"]
    assert faults["price_bounds_rows"] is None
    assert faults["nonpositive_price_rows"] is None
    assert faults["negative_volume_rows"] is None
    assert faults["price_bounds_checked_rows"] == 0


def test_replay_validation_preserves_bank_rows_and_rejects_bad_prices(tmp_path):
    frame = _labeled()
    _write_splits(tmp_path, frame)
    splits = replay.load_data(tmp_path)
    assert splits["test"].ticker.tolist() == ["SBER", "SBER"]
    frame.loc[0, "close"] = -1.
    frame.to_parquet(tmp_path / "test.parquet", index=False)
    with pytest.raises(ValueError, match="close"):
        replay.load_data(tmp_path)


def test_unknown_instrument_metadata_does_not_silently_remove_bank_rows(tmp_path):
    frame = _labeled()
    frame["share_class"] = pd.Series([None, "COMMON", "INDEX"], dtype="string")
    frame["issuer"] = pd.Series([None, "SBER", "INDEX"], dtype="string")
    _write_splits(tmp_path, frame)
    train, _ = baseline.load_data(tmp_path)
    assert train.ticker.tolist() == ["SBER", "SBER"]
