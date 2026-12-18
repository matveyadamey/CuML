from __future__ import annotations

import pandas as pd
import pytest

from src.stage4.metrics import evaluate


def _predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": ["a", "b", "c", "d"],
            "ticker": ["AAA", "AAA", "BBB", "BBB"],
            "begin": pd.date_range("2024-07-01", periods=4, freq="D"),
            "observation_time": pd.date_range("2024-07-01", periods=4, freq="D"),
            "target_known_at": pd.date_range("2024-07-02", periods=4, freq="D"),
            "target": [1, 0, 1, 1],
            "entry_price": [10.0, 10.0, 20.0, 20.0],
            "exit_price": [11.0, 9.0, 22.0, 21.0],
            "eligible": [True, True, True, True],
            "horizon": ["1d"] * 4,
            "group": ["plain"] * 4,
            "arm": ["1d_lr"] * 4,
            "split": ["val"] * 4,
            "p_final": [0.9, 0.4, 0.8, 0.2],
            "period": ["p1", "p1", "p2", "p2"],
            "liquidity_bucket": ["high", "high", "low", "low"],
            "shock_bucket": ["none", "shock", "none", "shock"],
        }
    )


def test_ensemble_bootstrap_respects_ties_and_no_trade_pairs():
    from src.stage4.ensemble_metrics import calculate, paired_comparisons

    frame = _predictions()
    frame['observation_time'] = pd.to_datetime(['2025-01-03', '2025-01-04', '2025-02-01', '2025-02-02'])
    frame['target_known_at'] = frame.observation_time + pd.Timedelta(days=1)
    frame['target_status'] = 'OK'
    policy = {'threshold': .6, 'max_shares': 100, 'sizing': 'confidence', 'allow_short': True}
    plain, left = calculate(frame, '1d_lr', 'test', '2025-03-01', policy)
    pm, right = calculate(frame.assign(p_final=.5), '1d_lr__short', 'test', '2025-03-01', policy)
    assert plain['roc_auc'] == pytest.approx(2/3)
    assert plain['economics']['5+5bps']['cem'] == pytest.approx((160 - 7.04) / 4)
    assert pm['uncertainty']['ci95'] == [.5, .5]
    assert pm['directions']['up'] == 4 and pm['directions']['flat'] == 4
    reports = {'1d_lr': plain, '1d_lr__short': pm}
    samples = {'1d_lr': left, '1d_lr__short': right}
    pair = paired_comparisons(reports, samples)['1d_lr']
    assert pair['delta_pooled_auc'] == pytest.approx(-1/6)
    assert pair['delta_cem_5_5'] is None
    pm['cohort']['row_id_sha256'] = 'different rows'
    with pytest.raises(ValueError, match='cannot pair'):
        paired_comparisons(reports, samples)


def test_ensemble_validation_does_not_replace_mean_quarterly_auc_by_pooled_auc():
    from src.stage4.ensemble_metrics import calculate

    quarters = []
    for i, month in enumerate((1, 4, 7, 10)):
        start = pd.Timestamp(2025, month, 1)
        frame = _predictions().iloc[:2].copy()
        frame['row_id'] = [f'{i}a', f'{i}b']
        frame['observation_time'] = start
        frame['target_known_at'] = start + pd.Timedelta(days=1)
        frame['target_status'] = 'OK'
        frame['fold'] = start.isoformat()
        frame['p_final'] = [.15 + i*.2, .10 + i*.2]
        quarters.append(frame)
    result, _ = calculate(pd.concat(quarters, ignore_index=True), '1d_lr', 'validation',
                          '2025-11-28', {'threshold': .6, 'allow_short': True})
    assert result['mean_fold_roc_auc'] == 1.
    assert result['roc_auc'] == pytest.approx(10/16)


def test_evaluate_returns_pooled_classification_and_exact_cost_scenarios():
    result = evaluate(_predictions(), horizon="1d", n_bootstrap=0)

    assert result["horizon"] == "1d"
    assert result["n_rows"] == 4
    assert result["roc_auc"] == pytest.approx(2 / 3)
    assert set(result["economics"]) == {"0+0bps", "5+5bps", "10+10bps"}
    zero = result["economics"]["0+0bps"]
    assert zero["n_trades"] == 4
    assert zero["coverage"] == pytest.approx(1.0)
    assert zero["gross_profit"] == pytest.approx(160.0)
    assert zero["entry_notional"] == pytest.approx(3400.0)
    assert zero["turnover"] == pytest.approx(7040.0)
    assert zero["profit_per_entry_notional"] == pytest.approx(160.0 / 3400.0)
    assert zero["profit_per_turnover"] == pytest.approx(160.0 / 7040.0)
    assert set(result["slices"]) >= {"ticker", "month", "period", "liquidity", "shock"}


def test_baseline_delta_requires_exact_cohort_and_is_undefined_without_trades():
    candidate = _predictions()
    baseline = candidate.copy()
    baseline["p_final"] = 0.5
    matched = evaluate(candidate, baseline, horizon="1d", n_bootstrap=0)
    assert matched["comparison"]["baseline_cem"] is None
    assert matched["comparison"]["absolute_delta_cem"] is None

    unmatched = baseline.iloc[:-1].copy()
    with pytest.raises(ValueError, match="same cohort"):
        evaluate(candidate, unmatched, horizon="1d", n_bootstrap=0)


def test_baseline_delta_is_signed_cem_currency_difference_for_each_cost_scenario():
    candidate = _predictions()
    candidate["p_final"] = 0.1
    baseline = candidate.copy()
    baseline["p_final"] = 0.2

    result = evaluate(candidate, baseline, horizon="1d", n_bootstrap=0)
    assert result["comparison"]["by_cost"]["0+0bps"]["absolute_delta_cem"] == pytest.approx(-15.0)
    assert result["comparison"]["by_cost"]["5+5bps"]["absolute_delta_cem"] == pytest.approx(-15.615)
    assert result["comparison"]["by_cost"]["10+10bps"]["absolute_delta_cem"] == pytest.approx(-16.23)


def test_baseline_auc_comparison_is_paired_by_actual_period_blocks():
    candidate = _predictions()
    baseline = candidate.copy()
    baseline["p_final"] = [0.8, 0.6, 0.7, 0.3]
    result = evaluate(candidate, baseline, horizon="1d", block_col="period", n_bootstrap=0)
    paired = result["comparison"]["paired_roc_auc"]
    assert set(paired["by_block"]) == {"p1", "p2"}
    assert paired["method"] == "paired_temporal_block_bootstrap"
    assert paired["by_block"]["p1"]["n_rows"] == 2


def test_baseline_requires_same_eligibility_mask_and_horizon():
    candidate = _predictions()
    baseline = candidate.copy()
    baseline.loc[0, "eligible"] = False
    with pytest.raises(ValueError, match="eligibility"):
        evaluate(candidate, baseline, horizon="1d", n_bootstrap=0)

    baseline = candidate.copy()
    baseline["horizon"] = "1w"
    with pytest.raises(ValueError, match="horizon"):
        evaluate(candidate, baseline, horizon="1d", n_bootstrap=0)


def test_invalid_or_duplicate_prediction_rows_are_rejected():
    predictions = _predictions()
    predictions.loc[0, "row_id"] = predictions.loc[1, "row_id"]
    with pytest.raises(ValueError, match="row_id"):
        evaluate(predictions, horizon="1d", n_bootstrap=0)

    predictions = _predictions()
    predictions.loc[0, "p_final"] = 1.5
    with pytest.raises(ValueError, match="probabilities"):
        evaluate(predictions, horizon="1d", n_bootstrap=0)


def test_undefined_binary_quality_metrics_are_none_for_one_class_slice():
    predictions = _predictions()
    predictions["target"] = 1
    result = evaluate(predictions, horizon="1d", n_bootstrap=0)
    assert result["roc_auc"] is None
    assert result["average_precision"] is None
    assert result["precision"] is None
    assert result["recall"] is None
    assert result["f1"] is None


@pytest.mark.parametrize("column,value", [
    ("target", 0), ("entry_price", 11.0), ("exit_price", 12.0),
    ("observation_time", pd.Timestamp("2024-06-30")),
    ("target_known_at", pd.Timestamp("2024-07-05")), ("ticker", "OTHER"),
])
def test_baseline_delta_rejects_changed_row_identity(column, value):
    candidate = _predictions()
    baseline = candidate.copy()
    baseline.loc[0, column] = value
    with pytest.raises(ValueError, match="match cohort"):
        evaluate(candidate, baseline, horizon="1d", n_bootstrap=0)


def test_no_predicted_positives_gives_undefined_precision_not_a_quality_zero():
    predictions = _predictions()
    predictions["p_final"] = 0.1
    result = evaluate(predictions, horizon="1d", n_bootstrap=0)
    assert result["precision"] is None
    assert result["recall"] == 0.0


def test_constant_training_covariate_shift_and_outside_support_have_nonzero_psi():
    from src.stage4.report import covariate_drift

    training = pd.DataFrame({"constant": [1.0] * 8, "range": list(range(8))})
    scored = pd.DataFrame({"constant": [2.0] * 8, "range": list(range(100, 108))})
    drift = covariate_drift(training, scored)
    assert drift["features"]["constant"]["psi"] > 0
    assert drift["features"]["range"]["psi"] > 0


def test_real_family_replacements_preserve_pm_presence_quote_and_missingness():
    import numpy as np
    from src.stage4.interpretation import FamilyMaskPredictor, feature_families

    observed = pd.DataFrame({
        "pm_contract_present": [1], "pm_contract_p": [0.8],
        "close": [10.0], "category": ["observed"],
    })
    background = pd.DataFrame({
        "pm_contract_present": [0, 1], "pm_contract_p": [np.nan, 0.2],
        "close": [8.0, 9.0], "category": ["a", "b"],
    })
    def complete_prediction(frame):
        present = frame["pm_contract_present"].eq(1)
        assert frame.loc[present, "pm_contract_p"].between(0, 1).all()
        assert frame.loc[~present, "pm_contract_p"].isna().all()
        return np.full(len(frame), 0.7)

    groups = feature_families(observed.columns)
    game = FamilyMaskPredictor(complete_prediction, observed, background, groups)
    masks = np.array([[0, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=float)
    assert game(masks).tolist() == [0.7, 0.7, 0.7]


def test_local_lime_identifies_additive_family_contributions_and_heldout_fidelity():
    import numpy as np
    from src.stage4.interpretation import FamilyMaskPredictor, _lime

    row = pd.DataFrame({"first": [1.0], "second": [1.0]})
    background = pd.DataFrame({"first": [0.0], "second": [0.0]})
    def complete_prediction(frame):
        return 0.1 + 0.2 * frame["first"].to_numpy() + 0.3 * frame["second"].to_numpy()
    game = FamilyMaskPredictor(complete_prediction, row, background, {"first": ["first"], "second": ["second"]})
    local = _lime(game, samples=128, seed=42)
    assert local["intercept"] == pytest.approx(0.1)
    assert local["coefficients"] == pytest.approx([0.2, 0.3])
    assert local["surrogate_prediction"] == pytest.approx(0.6)
    assert local["fidelity_weighted_r2"] == pytest.approx(1.0)
    assert local["weighted_design_rank"] == 3


def test_family_comparison_rejects_same_ids_with_different_labels():
    from src.stage4.interpretation import compare_families

    candidate = _predictions()
    second = candidate.copy()
    second.loc[0, "target"] = 0
    with pytest.raises(ValueError, match="match cohort"):
        compare_families({"candidate": candidate, "second_family": second}, horizon="1d")


def test_test_artifacts_require_release_before_any_parquet_read(tmp_path):
    from src.stage4.report import read_prediction_artifact

    with pytest.raises(ValueError, match="release proof"):
        read_prediction_artifact(tmp_path / "does-not-exist.parquet", split="test")


def test_genuine_final_callable_shap_is_additive_on_grouped_raw_rows():
    import numpy as np
    from src.stage4.interpretation import explain_saved_state

    background = pd.DataFrame({"close": [0.0, 0.0], "volume": [0.0, 0.0]})
    rows = pd.DataFrame({"row_id": ["example"], "close": [1.0], "volume": [1.0]})
    def complete_prediction(frame):
        return 0.1 + 0.2 * frame["close"].to_numpy() + 0.3 * frame["volume"].to_numpy()
    result = explain_saved_state(
        complete_prediction, background, rows, ["close", "volume"],
        family="lr", model_version="snapshot-1", snapshot_id="event-1",
    )
    contributions = dict(zip(result["shap"]["feature_names"], result["shap"]["values"][0]))
    assert contributions["prices"] == pytest.approx(0.2)
    assert contributions["liquidity"] == pytest.approx(0.3)
    assert result["shap"]["base_values"] == pytest.approx([0.1])
    assert result["shap"]["additivity_mae"] < 1e-8
    assert result["lime"][0]["fidelity_weighted_rmse"] < 1e-8
    assert result["query_budget"][0]["unique_family_masks"] <= 4


def test_primary_economic_comparison_is_signed_5_plus_5_with_baseline_counts():
    candidate = _predictions()
    baseline = candidate.copy()
    candidate["p_final"] = 0.1
    baseline["p_final"] = 0.2
    result = evaluate(candidate, baseline, horizon="1d", n_bootstrap=0)
    assert result["comparison"]["primary_scenario"] == "5+5bps"
    assert result["comparison"]["absolute_delta_cem"] == pytest.approx(-15.615)
    assert result["comparison"]["by_cost"]["5+5bps"]["candidate_n_trades"] == 4
    assert result["comparison"]["by_cost"]["5+5bps"]["baseline_n_trades"] == 4


def test_group_economics_compare_same_ticker_rows_not_unmatched_confidence_bands():
    candidate = _predictions()
    baseline = candidate.copy()
    baseline["p_final"] = [0.8, 0.3, 0.7, 0.3]
    result = evaluate(candidate, baseline, horizon="1d", n_bootstrap=0)
    ticker = result["slices"]["ticker"]["AAA"]
    assert ticker["comparison"]["5+5bps"]["candidate_n_trades"] == 2
    assert ticker["comparison"]["5+5bps"]["baseline_n_trades"] == 2
    assert "comparison" not in next(iter(result["slices"]["confidence"].values()))


def test_training_background_proof_rejects_future_rows_and_wrong_snapshot():
    from src.stage4.replay import _training_background

    frame = pd.DataFrame({
        "row_id": ["a"], "observation_time": [pd.Timestamp("2024-01-01")],
        "target_known_at": [pd.Timestamp("2024-01-02")], "sample_weight": [1.0],
    })
    state = {"snapshot_id": "event", "pretrain_end": "2023-01-01", "pretrain_row_ids": ["a"]}
    proof = {"snapshot_id": "event", "source": "pretrain", "training_end": "2023-01-01", "row_ids": ["a"]}
    with pytest.raises(ValueError, match="post-pretrain"):
        _training_background(frame, state, proof)
    proof["snapshot_id"] = "different-event"
    with pytest.raises(ValueError, match="bind"):
        _training_background(frame, state, proof)


def test_v2_scoring_excludes_labels_equal_to_cutoff_and_reports_pending():
    predictions = _predictions()
    predictions.loc[3, "target_known_at"] = pd.Timestamp("2024-07-06")
    result = evaluate(predictions, horizon="1d", cutoff="2024-07-06", n_bootstrap=0)
    assert result["n_rows"] == 3
    assert result["n_pending"] == 1
    assert result["cohort"]["weight_sum"] == 3.0


def test_v2_weighted_auc_and_reliability_use_the_saved_row_weights():
    predictions = _predictions()
    predictions["target"] = [0, 1, 0, 1]
    predictions["p_final"] = [0.1, 0.4, 0.35, 0.8]
    predictions["sample_weight"] = [1.0, 2.0, 3.0, 4.0]
    result = evaluate(predictions, horizon="1d", n_bootstrap=0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["brier"] == pytest.approx((.01 + .36 + .1225 + .04) / 4)
    assert result["classification"]["weighted_diagnostics"]["brier"] == pytest.approx((.01 + 2*.36 + 3*.1225 + 4*.04) / 10)
    assert sum(row["weight_sum"] for row in result["classification"]["reliability"]) == 10.0


def test_v2_joined_oof_compares_members_and_mean_only_on_saved_meta_fold_rows():
    from src.stage4.metrics import evaluate_joined_oof

    full = _predictions().assign(sample_weight=1.0)
    stack = full.iloc[[0, 1]].copy().assign(fold="fold1", p_final=[.8, .2])
    second = full.copy()
    second["p_final"] = [.7, .3, .1, .9]
    result = evaluate_joined_oof(
        {"fast": full, "slow": second}, stack, horizon="1d", cutoff="2024-08-01",
        baseline=stack.copy(), n_bootstrap=0,
    )
    assert result["stack"]["n_rows"] == 2
    assert result["members"]["slow"]["roc_auc"] == 1.0
    assert result["mean"]["n_rows"] == 2
    assert result["mean_fold_roc_auc"] == 1.0
    assert result["selection_metric"] == "mean_fold_roc_auc"


def test_v2_joined_oof_never_drops_missing_member_rows():
    from src.stage4.metrics import evaluate_joined_oof

    frame = _predictions().assign(fold="f1")
    with pytest.raises(ValueError, match="missing.*member|member.*missing"):
        evaluate_joined_oof({"missing": frame.iloc[:-1]}, frame, horizon="1d", cutoff="2024-08-01")


def test_v2_row_weights_never_replace_the_unweighted_selection_auc():
    frame = _predictions()
    frame["target"] = [0, 0, 1, 1]
    frame["p_final"] = [0.1, 0.4, 0.35, 0.8]
    frame["sample_weight"] = [1.0, 9.0, 1.0, 1.0]
    result = evaluate(frame, horizon="1d", n_bootstrap=0)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["classification"]["weighted_roc_auc"] == pytest.approx(0.55)


def test_v2_common_fold_rows_require_the_same_fold_not_only_row_id():
    from src.stage4.metrics import common_scored_rows

    plain = _predictions().assign(fold=["f1", "f1", "f2", "f2"])
    pm = plain.copy()
    pm.loc[3, "fold"] = "different"
    aligned, coverage = common_scored_rows({"plain": plain, "pm": pm}, horizon="1d", cutoff="2024-08-01")
    assert aligned["plain"]["row_id"].tolist() == ["a", "b", "c"]
    assert aligned["pm"]["row_id"].tolist() == ["a", "b", "c"]
    assert coverage["plain"]["excluded_rows"] == 1


def test_v2_quarterly_meta_blocks_use_strict_label_end_and_start_ids():
    from src.stage4.report import validate_meta_fold_rows

    starts = pd.to_datetime(["2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01"])
    frame = pd.DataFrame({
        "fold": starts.astype(str),
        "observation_time": starts + pd.Timedelta(days=1),
        "target_known_at": starts + pd.Timedelta(days=2),
    })
    validate_meta_fold_rows(frame, {"B": "2025-11-28T15:00:00"})
    frame.loc[0, "target_known_at"] = pd.Timestamp("2025-04-01")
    with pytest.raises(ValueError, match="strict label"):
        validate_meta_fold_rows(frame, {"B": "2025-11-28T15:00:00"})


def test_v2_raw_missing_values_produce_reproducible_complete_stack_attributions():
    import numpy as np
    from pandas.testing import assert_frame_equal
    from src.stage4.interpretation import explain_saved_state

    background = pd.DataFrame({
        "observation_time": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "close": [np.nan, 2.0], "category": ["a", None],
        "sample_weight": [1.0, 3.0],
    })
    rows = pd.DataFrame({
        "row_id": ["r"], "observation_time": [pd.Timestamp("2025-01-10")],
        "close": [4.0], "category": [None],
    })
    original = background.copy(deep=True)
    def full_saved_stack(frame):
        assert frame.observation_time.eq(pd.Timestamp("2025-01-10")).all()
        return .1 + .1 * frame.close.fillna(0).to_numpy() + .1 * frame.category.isna().to_numpy()
    kwargs = dict(
        feature_names=["close", "category"], family="lr",
        model_version="static-polynomial", snapshot_id="at-time", seed=42,
    )
    left = explain_saved_state(full_saved_stack, background, rows, **kwargs)
    right = explain_saved_state(full_saved_stack, background, rows, **kwargs)
    assert left["shap"] == right["shap"]
    assert left["lime"] == right["lime"]
    assert left["shap"]["additivity_mae"] < 1e-8
    assert_frame_equal(background, original)


def test_v2_diagnostic_p_mean_is_never_an_extra_member_predictor():
    from src.stage4.metrics import evaluate_joined_oof

    frame = _predictions().assign(fold="f1", p_mean=0.99)
    second = frame.copy().assign(p_final=[.7, .3, .7, .3])
    result = evaluate_joined_oof(
        {"one": frame, "two": second}, frame,
        horizon="1d", cutoff="2024-08-01", n_bootstrap=0,
    )
    expected = frame.copy()
    expected["p_final"] = (frame["p_final"] + second["p_final"]) / 2
    assert result["mean"]["brier"] == pytest.approx(evaluate(expected, horizon="1d", n_bootstrap=0)["brier"])


def test_v2_identical_unavailable_nat_tail_matches_baseline_and_counts_pending():
    import numpy as np

    frame = _predictions()
    frame["target_status"] = ["OK", "OK", "MISSING", "UNAVAILABLE"]
    frame["sample_weight"] = [1.0, 1.0, np.nan, np.nan]
    frame.loc[2:, "eligible"] = False
    frame.loc[2:, "target"] = np.nan
    frame.loc[2:, "exit_price"] = np.nan
    frame.loc[3, "target_known_at"] = pd.NaT
    result = evaluate(frame, frame.copy(), horizon="1d", cutoff="2024-08-01", n_bootstrap=0)
    assert result["n_rows"] == 2
    assert result["n_pending"] == 1
    assert result["n_missing"] == 1
    assert result["n_unknown_label_metadata"] == 0
    assert result["comparison"]["absolute_delta_cem"] == pytest.approx(0.0)


@pytest.mark.parametrize("with_status", [False, True])
def test_v2_eligible_label_without_known_time_fails_closed(with_status):
    frame = _predictions()
    frame.loc[0, "target_known_at"] = pd.NaT
    if with_status:
        frame["target_status"] = "OK"
    with pytest.raises(ValueError, match="eligible.*known"):
        evaluate(frame, horizon="1d", cutoff="2024-08-01", n_bootstrap=0)


def test_v2_undocumented_nat_is_unknown_not_falsely_declared_pending():
    import numpy as np

    frame = _predictions()
    frame.loc[3, "eligible"] = False
    frame.loc[3, "target_known_at"] = pd.NaT
    frame.loc[3, "target"] = np.nan
    result = evaluate(frame, horizon="1d", cutoff="2024-08-01", n_bootstrap=0)
    assert result["n_pending"] == 0
    assert result["n_unknown_label_metadata"] == 1


def test_v2_portable_notebook_embeds_json_without_literal_newline_source_tokens():
    from src.stage4.report import _portable_notebook

    bundle = {"status": "not_run", "limitations": ["Строка один\nСтрока два"], "reports": {}}
    notebook = _portable_notebook(bundle)
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assignments = [line for cell in code_cells for line in cell["source"] if line.startswith("bundle = json.loads(")]
    assert len(assignments) == 1
    assert "stage4_report.json" not in assignments[0]
    assert assignments[0].endswith("\n")
    for cell in code_cells:
        source = "".join(cell["source"])
        compile(source, "<portable-notebook>", "exec")


def test_v2_training_background_rejects_label_at_exact_pretrain_boundary():
    from src.stage4.replay import _training_background

    frame = pd.DataFrame({
        "row_id": ["a"], "observation_time": [pd.Timestamp("2023-12-30")],
        "target_known_at": [pd.Timestamp("2024-01-01")], "sample_weight": [1.0],
    })
    state = {"snapshot_id": "event", "pretrain_end": "2024-01-01", "pretrain_row_ids": ["a"]}
    proof = {"snapshot_id": "event", "source": "pretrain", "training_end": "2024-01-01", "row_ids": ["a"]}
    with pytest.raises(ValueError, match="post-pretrain"):
        _training_background(frame, state, proof)
