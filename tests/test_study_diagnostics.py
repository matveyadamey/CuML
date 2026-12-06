import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.study_diagnostics import build_prediction_diagnostics


def prediction_rows():
    return pd.DataFrame({
        "row_id": ["a1", "a2", "b1", "b2"],
        "ticker": ["A", "B", "A", "B"],
        "begin": pd.to_datetime(["2024-01-02 10:00", "2024-01-02 10:00",
                                  "2024-01-03 10:00", "2024-01-03 10:00"]),
        "observation_time": pd.to_datetime(["2024-01-02 11:00", "2024-01-02 11:00",
                                             "2024-01-03 11:00", "2024-01-03 11:00"]),
        "target_known_at": pd.to_datetime(["2024-01-03", "2024-01-03", "2024-01-04", "2024-01-04"]),
        "target": [1, 0, 1, 0],
        "entry_price": [100.0, 200.0, 100.0, 200.0],
        "exit_price": [110.0, 180.0, 90.0, 220.0],
        "eligible": [True, True, True, True],
        "p_up": [0.9, 0.4, 0.55, 0.5],
    })


def test_confidence_thresholds_and_magnitude_use_actual_horizon_returns():
    report = build_prediction_diagnostics(prediction_rows())

    at_055 = report["confidence_thresholds"]["0.55"]
    assert at_055["count"] == 3
    assert at_055["coverage"] == pytest.approx(0.75)
    assert at_055["directional_accuracy"] == pytest.approx(1.0)
    assert at_055["mean_absolute_price_return"] == pytest.approx(0.1)
    assert report["confidence_bins"][0]["count"] == 1
    assert report["confidence_bins"][8]["count"] == 1


def test_raw_probability_calibration_and_reliability_are_observed_values():
    report = build_prediction_diagnostics(prediction_rows())

    assert report["probability_quality"]["brier"] == pytest.approx(np.mean((np.array([.9, .4, .55, .5]) - [1, 0, 1, 0]) ** 2))
    assert report["probability_quality"]["log_loss"] is not None
    assert sum(point["count"] for point in report["reliability_curve"]) == 4
    assert report["reliability_curve"][4]["mean_predicted_probability"] == pytest.approx(.4)


def test_paired_bootstrap_resamples_shared_calendar_days_and_is_reproducible():
    candidate = prediction_rows()
    reference = candidate.copy()
    reference["p_up"] = [.1, .9, .9, .1]

    result = build_prediction_diagnostics(candidate, reference=reference, seed=7, bootstrap_replicates=80)
    repeated = build_prediction_diagnostics(candidate, reference=reference, seed=7, bootstrap_replicates=80)

    bootstrap = result["reference_comparison"]
    assert bootstrap["resampled_unit"] == "calendar_day"
    assert bootstrap["defined_replicates"] == 80
    assert bootstrap["undefined_replicates"] == 0
    assert bootstrap["ci95"] == repeated["reference_comparison"]["ci95"]
    assert bootstrap["observed_auc_delta"] == pytest.approx(0.5)
    assert bootstrap["ci95"]["lower"] == pytest.approx(0.0)
    assert bootstrap["ci95"]["upper"] == pytest.approx(1.0)

def test_bootstrap_omits_single_class_day_resamples_and_has_no_ci_when_none_are_defined():
    rows = prediction_rows().iloc[:2].copy()
    rows.loc[0, "target"] = rows.loc[1, "target"] = 1
    rows.loc[0, "target_known_at"] = rows.loc[1, "target_known_at"] = pd.Timestamp("2024-01-03")
    candidate = rows
    reference = candidate.assign(p_up=[.2, .8])

    bootstrap = build_prediction_diagnostics(
        candidate, reference=reference, bootstrap_replicates=50
    )["reference_comparison"]

    assert bootstrap["defined_replicates"] == 0
    assert bootstrap["undefined_replicates"] == 50
    assert bootstrap["ci95"] is None


def test_target_outcome_is_not_used_before_its_known_at_time():
    rows = prediction_rows().iloc[:1].copy()
    rows["target_known_at"] = rows["observation_time"]

    with pytest.raises(ValueError):
        build_prediction_diagnostics(rows)


def test_reference_ids_and_targets_must_match_exactly():
    candidate = prediction_rows()
    reference = candidate.iloc[:-1].copy()
    with pytest.raises(ValueError):
        build_prediction_diagnostics(candidate, reference=reference)
    reference = candidate.copy()
    reference.loc[0, "target"] = 0
    with pytest.raises(ValueError):
        build_prediction_diagnostics(candidate, reference=reference)


def test_rolling_profit_is_visible_only_at_target_maturity():
    rows = prediction_rows().iloc[:1].copy()
    report = build_prediction_diagnostics(rows)

    curve = report["matured_profit_curve"]
    assert curve[0]["known_at"] == "2024-01-02T21:00:00+00:00"
    assert curve[0]["cumulative_gross_profit"] != 0
    assert report["maturity_policy"] == "target_known_at"

def test_naive_moscow_timestamps_convert_to_utc_and_profit_is_never_backdated():
    rows = prediction_rows().iloc[:1].copy()
    rows["observation_time"] = pd.Timestamp("2024-01-02 11:00")
    rows["target_known_at"] = pd.Timestamp("2024-01-03 15:30")

    report = build_prediction_diagnostics(rows)

    assert report["matured_profit_curve"][0]["known_at"] == "2024-01-03T12:30:00+00:00"
    assert report["matured_profit_curve"][0]["cumulative_gross_profit"] == pytest.approx(800.0)


def test_metadata_and_anomaly_flags_require_exact_row_id_alignment():
    rows = prediction_rows()
    with pytest.raises(ValueError):
        build_prediction_diagnostics(rows, metadata=pd.DataFrame({"row_id": ["a1"], "share_class": ["ordinary"]}))
    flags = pd.DataFrame({"row_id": rows.row_id, "statistical": [True, False, False, False],
                          "isolation_forest": [True, False, False, False]})
    with pytest.raises(ValueError):
        build_prediction_diagnostics(rows, anomaly_flags=flags.iloc[:-1])


def test_available_metadata_and_flags_are_reported_without_ticker_name_inference():
    rows = prediction_rows()
    metadata = pd.DataFrame({"row_id": rows.row_id, "share_class": ["ordinary", "pref", "ordinary", "pref"],
                             "liquidity": ["high", "low", "high", "low"],
                             "market_period": ["regime-a"] * 4})
    flags = pd.DataFrame({"row_id": rows.row_id, "statistical": [True, False, False, False],
                          "isolation_forest": [True, False, True, False]})

    report = build_prediction_diagnostics(rows, metadata=metadata, anomaly_flags=flags)

    assert {row["ticker"] for row in report["ticker_slices"]} == {"A", "B"}
    assert {row["year"] for row in report["year_slices"]} == {2024}
    assert len(report["metadata_slices"]["share_class"]) == 2
    assert report["anomalies"]["status"] == "available"
    assert report["anomalies"]["intersection_count"] == 1
    assert report["anomalies"]["union_count"] == 2
    assert report["anomalies"]["flagged_vs_normal"]["flagged"]["count"] == 2


def test_missing_anomaly_artifact_is_not_treated_as_all_normal():
    report = build_prediction_diagnostics(prediction_rows())

    assert report["anomalies"] == {"status": "not_available"}
