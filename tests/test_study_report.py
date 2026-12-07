import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.study_report import average_precision, build_report, evaluate_predictions


def predictions():
    return pd.DataFrame({
        "row_id": ["row-a", "row-b", "row-c", "row-outside"],
        "ticker": ["SBER", "VTBR", "SBERP", "AVAN"],
        "begin": pd.to_datetime(["2024-01-10 10:00", "2024-01-11 10:00", "2024-01-12 10:00", "2024-01-13 10:00"]),
        "observation_time": pd.to_datetime(["2024-01-10 11:00", "2024-01-11 11:00", "2024-01-12 11:00", "2024-01-13 11:00"]),
        "step_time": pd.to_datetime(["2024-01-10 11:00", "2024-01-11 11:00", "2024-01-12 11:00", "2024-01-13 11:00"]),
        "target_known_at": pd.to_datetime(["2024-01-12", "2024-01-13", "2024-01-14", "2024-01-15"]),
        "target": [1, 0, 1, np.nan],
        "entry_price": [100.0, 200.0, 50.0, 25.0],
        "exit_price": [110.0, 180.0, 55.0, 30.0],
        "eligible": [True, True, True, False],
        "p_up": [0.9, 0.8, 0.8, 0.01],
        "case": ["arm-a"] * 4,
    })


def write_predictions(tmp_path, frame):
    path = tmp_path / "predictions.csv"
    frame.to_csv(path, index=False)
    return path


def test_replay_scores_only_one_eligible_prediction_cohort_and_hashes_its_ids(tmp_path):
    path = write_predictions(tmp_path, predictions())

    result = evaluate_predictions(path, [{}])

    assert result["rows"] == result["evaluated_rows"] == 3
    assert result["total_rows"] == 4
    assert result["metrics"]["roc_auc"] == pytest.approx(0.75)
    assert result["metrics"]["accuracy"] == pytest.approx(2 / 3)
    assert result["metrics"]["brier"] == pytest.approx(0.23)
    assert result["metrics"]["average_precision"] == pytest.approx(average_precision_score([1, 0, 1], [0.9, 0.8, 0.8]))
    assert result["metrics"]["average_precision"] == pytest.approx(5 / 6)
    expected_ids = hashlib.sha256(json.dumps(["row-a", "row-b", "row-c"], separators=(",", ":")).encode()).hexdigest()
    assert result["evaluated_row_id_sha256"] == expected_ids
    assert result["economics"][0]["metrics"]["n_signals"] == 3
    assert result["economics"][0]["metrics"]["n_trades"] == 3
    assert result["prediction_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_evaluated_id_hash_and_scores_are_independent_of_artifact_row_order(tmp_path):
    frame = predictions()
    first = evaluate_predictions(write_predictions(tmp_path, frame), [{}])
    other = tmp_path / "reordered.csv"
    frame.iloc[::-1].to_csv(other, index=False)

    second = evaluate_predictions(other, [{}])

    assert second["evaluated_row_id_sha256"] == first["evaluated_row_id_sha256"]
    assert second["metrics"] == pytest.approx(first["metrics"])
    assert second["prediction_sha256"] != first["prediction_sha256"]


def test_nonfinite_probability_on_any_saved_cohort_row_is_an_error(tmp_path):
    frame = predictions()
    frame.loc[3, "p_up"] = np.nan
    path = write_predictions(tmp_path, frame)

    with pytest.raises(ValueError):
        evaluate_predictions(path, [{}])


def test_invalid_target_in_eligible_row_is_an_error_not_a_filtered_metric(tmp_path):
    frame = predictions()
    frame.loc[1, "target"] = np.nan

    with pytest.raises(ValueError):
        evaluate_predictions(write_predictions(tmp_path, frame), [{}])


def test_duplicate_row_id_or_duplicate_ticker_begin_key_is_rejected(tmp_path):
    duplicate_id = predictions()
    duplicate_id.loc[1, "row_id"] = duplicate_id.loc[0, "row_id"]
    with pytest.raises(ValueError):
        evaluate_predictions(write_predictions(tmp_path, duplicate_id), [{}])

    duplicate_key = predictions()
    duplicate_key.loc[1, "ticker"] = duplicate_key.loc[0, "ticker"]
    duplicate_key.loc[1, "begin"] = duplicate_key.loc[0, "begin"]
    with pytest.raises(ValueError):
        evaluate_predictions(write_predictions(tmp_path, duplicate_key), [{}])


def test_non_boolean_or_missing_eligibility_is_rejected_explicitly(tmp_path):
    frame = predictions()
    frame["eligible"] = frame["eligible"].astype(object)
    frame.loc[3, "eligible"] = "unknown"

    with pytest.raises(ValueError):
        evaluate_predictions(write_predictions(tmp_path, frame), [{}])


def test_zero_trade_policy_preserves_null_cem_and_notional_metrics(tmp_path):
    frame = predictions().iloc[:3].copy()

    result = evaluate_predictions(write_predictions(tmp_path, frame), [{"threshold": 1.0}])
    economics = result["economics"][0]["metrics"]

    assert economics["n_signals"] == 3
    assert economics["n_trades"] == 0
    assert economics["cumulative_profit"] == 0.0
    assert economics["cem"] is None
    assert economics["profit_per_entry_notional"] is None
    assert economics["profit_per_turnover"] is None


def test_empty_or_all_ineligible_prediction_cohort_is_not_reported_as_a_score(tmp_path):
    empty = predictions().iloc[:0]
    with pytest.raises(ValueError):
        evaluate_predictions(write_predictions(tmp_path, empty), [{}])

    all_ineligible = predictions().assign(eligible=False)
    with pytest.raises(ValueError):
        evaluate_predictions(write_predictions(tmp_path, all_ineligible), [{}])
def create_study(root, *, expected_arms=("baseline-reference-current-protocol", "arm-b")):
    root.mkdir()
    cohort = predictions().iloc[:3].copy()
    cohort["case"] = "unused"
    ids = cohort["row_id"].tolist()
    splits = ("fold0", "fold1", "fold2", "val")
    arms = [{"name": arm, "family": "test", "params": {"tag": arm}} for arm in expected_arms]
    (root / "config.json").write_text(json.dumps({"policies": [{}], "arms": arms}), encoding="utf-8")
    cohort_manifest = {"common_rows": len(ids), "cohort_sha256": hashlib.sha256(
        json.dumps(ids, sort_keys=True, allow_nan=False).encode()).hexdigest()}
    (root / "protocol.json").write_text(json.dumps({"cohorts": {"1d": {
        split: cohort_manifest for split in splits}}}), encoding="utf-8")
    result_cases = [{"horizon": "1d", "split": split, "case": arm}
                    for split in splits for arm in expected_arms]
    (root / "results.json").write_text(json.dumps({"results": result_cases, "failures": []}),
                                       encoding="utf-8")
    (root / "lifecycle.json").write_text(json.dumps({"status": "completed", "training_performed": True}),
                                         encoding="utf-8")
    for split in splits:
        split_dir = root / "1d" / split
        split_dir.mkdir(parents=True)
        cohort.to_csv(split_dir / "cohort.csv", index=False)
        for arm in expected_arms:
            case_dir = split_dir / arm
            case_dir.mkdir()
            frame = cohort.copy()
            frame["case"] = arm
            frame["p_up"] = [0.9, 0.8, 0.8] if arm.startswith("baseline") else [0.8, 0.9, 0.8]
            frame["step_time"] = frame["observation_time"]
            frame.to_csv(case_dir / "predictions.csv", index=False)
    return root


def test_build_report_recomputes_complete_fixed_run_and_only_ranks_descriptively(tmp_path):
    study_dir = create_study(tmp_path / "study")

    report_path = build_report(study_dir, tmp_path / "report")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    markdown = (tmp_path / "report" / "report.md").read_text(encoding="utf-8")

    assert report["complete_fixed_run"] is True
    assert len(report["predictions"]) == 8
    assert all(row["metrics"]["roc_auc"] is not None for row in report["predictions"])
    assert report["predictions"][-1]["val_roc_auc_delta_vs_baseline"] is not None
    assert "descriptive_val_ranking" in report["descriptive_rankings"][0]
    assert "no HPO/champion claim" in report["selection"]
    assert "Экономика по validation-когорте" in markdown
    assert "CEM" in markdown


def test_report_rejects_prediction_target_tampering_for_same_locked_ids(tmp_path):
    study_dir = create_study(tmp_path / "study")
    path = study_dir / "1d" / "val" / "arm-b" / "predictions.csv"
    saved = pd.read_csv(path)
    saved.loc[0, "target"] = 0
    saved.to_csv(path, index=False)

    with pytest.raises(ValueError):
        build_report(study_dir, tmp_path / "report")


def test_missing_required_arm_and_recorded_failure_mark_report_incomplete(tmp_path):
    study_dir = create_study(tmp_path / "study")
    missing_case = study_dir / "1d" / "fold1" / "arm-b" / "predictions.csv"
    missing_case.unlink()
    results_path = study_dir / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    results["results"] = [item for item in results["results"]
                          if not (item["split"] == "fold1" and item["case"] == "arm-b")]
    results["failures"] = [{"horizon": "1d", "split": "fold1", "case": "arm-b",
                            "error": "remote fit failed", "duration_sec": 12.5}]
    results_path.write_text(json.dumps(results), encoding="utf-8")

    report_path = build_report(study_dir, tmp_path / "report")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["complete_fixed_run"] is False
    assert report["failures"] == results["failures"]
    assert report["missing_cases"] == ["1d/fold1/arm-b: predictions.csv"]
    assert report["descriptive_rankings"] == []


def test_no_saved_predictions_is_not_reported_as_complete_or_successful(tmp_path):
    study_dir = create_study(tmp_path / "study")
    for path in study_dir.glob("*/*/*/predictions.csv"):
        path.unlink()

    report_path = build_report(study_dir, tmp_path / "report")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["complete_fixed_run"] is False
    assert not report["predictions"]
    assert not report["descriptive_rankings"]

def test_untrained_fixture_predictions_cannot_claim_complete_or_get_validation_rankings(tmp_path):
    study_dir = create_study(tmp_path / "study")
    (study_dir / "lifecycle.json").write_text(
        json.dumps({"status": "completed", "training_performed": False}), encoding="utf-8"
    )

    report_path = build_report(study_dir, tmp_path / "report")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["complete_fixed_run"] is False
    assert report["descriptive_rankings"] == []

def test_report_consumes_actual_lock_cohort_and_prediction_table_contract(tmp_path):
    protocol_tests = __import__("runpy").run_path("tests/test_study_protocol.py")
    module = protocol_tests["study"]()
    cohort, _ = module.lock_cohort(
        protocol_tests["labeled"](), "1d", "2023-01-01", "2025-01-01",
        graph_warmup=2, stat_warmup=0,
    )
    assert "step_time" not in cohort.columns
    arms = [{"name": "baseline-reference-current-protocol", "family": "test", "params": {}}]
    study_dir = tmp_path / "study"
    study_dir.mkdir()
    (study_dir / "config.json").write_text(json.dumps({"policies": [{}], "arms": arms}), encoding="utf-8")
    ids = cohort.row_id.tolist()
    split_names = ("fold0", "fold1", "fold2", "val")
    split_contract = {"common_rows": len(ids), "cohort_sha256": hashlib.sha256(
        json.dumps(ids, sort_keys=True, allow_nan=False).encode()).hexdigest()}
    (study_dir / "protocol.json").write_text(json.dumps({"cohorts": {"1d": {
        split: split_contract for split in split_names}}}), encoding="utf-8")
    (study_dir / "results.json").write_text(json.dumps({"results": [
        {"horizon": "1d", "split": split, "case": arms[0]["name"]} for split in split_names
    ], "failures": []}), encoding="utf-8")
    (study_dir / "lifecycle.json").write_text(json.dumps({"status": "completed", "training_performed": True}),
                                              encoding="utf-8")
    for split in split_names:
        split_dir = study_dir / "1d" / split
        split_dir.mkdir(parents=True)
        cohort.to_csv(split_dir / "cohort.csv", index=False)
        case_dir = split_dir / arms[0]["name"]
        case_dir.mkdir()
        predictions = module.prediction_table(cohort, np.array([0.2, 0.8]), arms[0]["name"])
        predictions.to_csv(case_dir / "predictions.csv", index=False)

    report_path = build_report(study_dir, tmp_path / "report")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["complete_fixed_run"] is True
    assert report["predictions"][0]["metrics"]["roc_auc"] == 1.0
    assert "no HPO/champion claim" in report["selection"]


def test_report_compares_cem_to_same_cost_baseline_even_when_baseline_is_negative(tmp_path):
    study_dir = create_study(tmp_path / "study")
    config_path = study_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["policies"] = [
        {"commission_bps": 5, "slippage_bps": 5},
        {"commission_bps": 0, "slippage_bps": 0},
        {"commission_bps": 10, "slippage_bps": 10},
    ]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    report = json.loads(build_report(study_dir, tmp_path / "report").read_text(encoding="utf-8"))

    for row in report["predictions"]:
        for economic in row["economics"]:
            if row["split"] != "val":
                assert economic["baseline_cem"] is None
                assert economic["cem_delta_vs_baseline"] is None
                continue
            rate = sum(economic["policy"].values()) / 10000
            # Baseline positions are 80/60/60 shares; candidate positions 60/80/60.
            baseline = (-100 - 45900 * rate) / 3
            candidate = baseline if row["case"].startswith("baseline") else (-700 - 49300 * rate) / 3
            assert economic["metrics"]["cem"] == pytest.approx(candidate)
            assert economic["baseline_cem"] == pytest.approx(baseline)
            assert economic["cem_delta_vs_baseline"] == pytest.approx(candidate - baseline)


@pytest.mark.parametrize("no_trade_arm", ["baseline-reference-current-protocol", "arm-b"])
def test_report_does_not_invent_cem_delta_when_either_side_has_no_trades(tmp_path, no_trade_arm):
    study_dir = create_study(tmp_path / "study")
    path = study_dir / "1d" / "val" / no_trade_arm / "predictions.csv"
    frame = pd.read_csv(path)
    frame["p_up"] = 0.5
    frame.to_csv(path, index=False)

    report = json.loads(build_report(study_dir, tmp_path / "report").read_text(encoding="utf-8"))
    candidate = next(row for row in report["predictions"] if row["split"] == "val" and row["case"] == "arm-b")
    economic = candidate["economics"][0]

    assert economic["cem_delta_vs_baseline"] is None
    if no_trade_arm.startswith("baseline"):
        assert economic["baseline_cem"] is None
        assert economic["metrics"]["cem"] is not None
    else:
        assert economic["baseline_cem"] == pytest.approx(-100 / 3)
        assert economic["metrics"]["cem"] is None


@pytest.mark.parametrize("missing_baseline", ["unregistered", "missing-validation"])
def test_report_leaves_cem_comparison_undefined_without_validation_baseline(tmp_path, missing_baseline):
    arms = ("arm-b",) if missing_baseline == "unregistered" else (
        "baseline-reference-current-protocol", "arm-b")
    study_dir = create_study(tmp_path / "study", expected_arms=arms)
    if missing_baseline == "missing-validation":
        (study_dir / "1d" / "val" / "baseline-reference-current-protocol" / "predictions.csv").unlink()

    report = json.loads(build_report(study_dir, tmp_path / "report").read_text(encoding="utf-8"))

    candidate = next(row for row in report["predictions"] if row["split"] == "val" and row["case"] == "arm-b")
    assert candidate["economics"][0]["metrics"]["cem"] == pytest.approx(-700 / 3)
    assert candidate["economics"][0]["baseline_cem"] is None
    assert candidate["economics"][0]["cem_delta_vs_baseline"] is None


def test_report_cem_comparison_uses_each_horizons_own_validation_baseline(tmp_path):
    study_dir = create_study(tmp_path / "study")
    weekly = create_study(tmp_path / "weekly")
    for path in (weekly / "1d").rglob("*.csv"):
        frame = pd.read_csv(path)
        frame[["entry_price", "exit_price"]] *= 2
        frame.to_csv(path, index=False)
    (weekly / "1d").rename(study_dir / "1w")
    protocol_path = study_dir / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol["cohorts"]["1w"] = protocol["cohorts"]["1d"]
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    results_path = study_dir / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    results["results"] += [{**row, "horizon": "1w"} for row in results["results"]]
    results_path.write_text(json.dumps(results), encoding="utf-8")

    report = json.loads(build_report(study_dir, tmp_path / "report").read_text(encoding="utf-8"))

    assert report["complete_fixed_run"] is True
    for row in report["predictions"]:
        if row["split"] != "val":
            continue
        scale = 1 if row["horizon"] == "1d" else 2
        economic = row["economics"][0]
        assert economic["baseline_cem"] == pytest.approx(-100 / 3 * scale)
        expected_delta = 0 if row["case"].startswith("baseline") else -200 * scale
        assert economic["cem_delta_vs_baseline"] == pytest.approx(expected_delta)


def test_report_matches_baseline_by_full_policy_not_only_transaction_costs(tmp_path):
    study_dir = create_study(tmp_path / "study")
    config_path = study_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["policies"] = [{}, {"sizing": "fixed"}, {"threshold": 0.85}]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    report = json.loads(build_report(study_dir, tmp_path / "report").read_text(encoding="utf-8"))

    candidate = next(row for row in report["predictions"] if row["split"] == "val" and row["case"] == "arm-b")
    # Confidence sizing: baseline -100 / 3; fixed: (1000 - 2000 + 500) / 3.
    # At threshold .85 each arm trades only its .9 signal: +800 versus -1600.
    for economic, baseline_cem, delta in zip(
        candidate["economics"], [-100 / 3, -500 / 3, 800], [-200, 0, -2400]
    ):
        assert economic["baseline_cem"] == pytest.approx(baseline_cem)
        assert economic["cem_delta_vs_baseline"] == pytest.approx(delta)
