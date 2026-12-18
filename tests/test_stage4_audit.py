from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.stage4.audit import AuditBlocked, _verify_key_rate_reference, run_g0_audit
from src.stage4.gates import MOEX_DATA_SHA256, STAGE4_BASE_COMMIT


def _frame():
    times = pd.date_range('2024-07-01 10:00', periods=8, freq='h')
    frame = pd.DataFrame({'ticker': ['A', 'B'] * 4, 'begin': times - pd.Timedelta(hours=1), 'observation_time': times, 'close': [10., 20., 11., 21., 12., 22., 13., 23.], 'macro': [None, 1., 1., 2., 2., 3., 3., 4.], 'row_id': [f'r{i}' for i in range(8)]})
    for h in ('1d', '1w'):
        frame[f'target_dir_{h}'] = [0, 1] * 4
        frame[f'target_known_at_{h}'] = times + pd.Timedelta(days=1 if h == '1d' else 7)
    frame.loc[7, 'target_known_at_1w'] = pd.NaT
    return frame


def _config():
    return {
        'source_timezone': 'Europe/Moscow',
        'required_columns': ['ticker', 'begin', 'observation_time', 'row_id', 'close'],
        'feature_columns': ['close'], 'lineage': {'close': 'pinned source'},
        'probe_columns': ['ticker', 'begin', 'observation_time', 'close', 'macro', 'target_dir_1d', 'target_dir_1w'],
        'macro_columns': [], 'perturb_columns': ['close', 'macro', 'target_dir_1d'],
        'label_definition_evidence': {'verified': True, 'n_compared': 16, 'observed_mismatches': 0},
        'policy': {},
    }


def _source():
    return {'base_git_commit': STAGE4_BASE_COMMIT, 'expected_data_sha256': MOEX_DATA_SHA256, 'moex_data_sha256_prefix': '72cab430'}


def test_vectorized_audit_accepts_pandas_timestamps_missing_values_and_independent_cohorts(tmp_path: Path):
    path = tmp_path / 'fixture.bin'
    path.write_bytes(b'not the production data; must remain blocked')
    frame = _frame()

    def features(sample):
        return pd.DataFrame({'x': sample.close.to_numpy(), 'missing': sample['macro'].to_numpy()})

    audit = run_g0_audit(path, frame=frame, source_declaration=_source(), config=_config(), feature_fn=features)
    assert audit['audit_status'] == 'BLOCKED'  # fixture cannot pass production source identity
    assert audit['causal_checks']['prefix_invariance']
    assert audit['causal_checks']['future_perturbation']
    assert audit['cohort_details']['plain']['1d']['n_rows'] == 8
    assert audit['cohort_details']['plain']['1w']['n_rows'] == 7
    assert audit['cohort_hashes']['plain']['1d'] != audit['cohort_hashes']['plain']['1w']
    assert audit['read_contract']['until'] == "2025-11-28T15:00:00"


def test_independent_truncation_catches_future_leaking_features(tmp_path: Path):
    path = tmp_path / 'fixture.bin'
    path.write_bytes(b'fixture')

    def features(sample):
        return pd.DataFrame({'leak': [sample.close.iloc[-1]] * len(sample)})

    audit = run_g0_audit(path, frame=_frame(), source_declaration=_source(), config=_config(), feature_fn=features)
    assert audit['causal_checks']['prefix_invariance'] is False
    assert any(item['code'] == 'CAUSAL_PROBE' and item['blocking'] for item in audit['unknowns'])


def test_future_macro_probe_creates_new_publication_preserves_nulls_and_binary_targets(tmp_path: Path):
    from src.feature_bank import _events

    path = tmp_path / "fixture.bin"
    path.write_bytes(b"fixture")
    frame = _frame()
    frame["zcyc_available_from"] = pd.Timestamp("2024-06-30")
    frame["ofz_yield_1y"] = 10.0
    frame["unavailable"] = float("nan")
    cfg = _config()
    cfg["probe_columns"] += ["zcyc_available_from", "ofz_yield_1y", "unavailable"]
    cfg["perturb_columns"] += ["ofz_yield_1y", "unavailable"]
    cfg["availability_columns"] = {"ofz_yield_1y": "zcyc_available_from"}
    seen = []

    def features(sample):
        # Contradictory values under an existing publication ID must raise.
        _events(sample, "zcyc", ["ofz_yield_1y"])
        assert sample["unavailable"].isna().all()
        assert sample["target_dir_1d"].isin([0, 1]).all()
        seen.append(sample["zcyc_available_from"].max())
        return sample[["ofz_yield_1y"]].reset_index(drop=True)

    audit = run_g0_audit(path, frame=frame, source_declaration=_source(), config=cfg, feature_fn=features)
    assert audit["causal_checks"]["status"] == "PASS"
    assert max(seen) > pd.Timestamp("2024-06-30")


def test_closed_holdout_frame_is_refused_before_probe(tmp_path: Path):
    path = tmp_path / 'fixture.bin'
    path.write_bytes(b'fixture')
    frame = _frame()
    frame.loc[0, 'observation_time'] = pd.Timestamp('2025-11-28 15:00')
    with pytest.raises(AuditBlocked, match='at/after B'):
        run_g0_audit(path, frame=frame, source_declaration=_source(), config=_config(), feature_fn=lambda _: pytest.fail('must not probe holdout'))


def test_g0_accepts_dev_2025_rows_before_actual_B_and_purges_labels_equal_B(tmp_path):
    path = tmp_path / "fixture.bin"; path.write_bytes(b"synthetic not production")
    frame = _frame()
    delta = pd.Timestamp("2025-11-20 10:00") - frame.observation_time.min()
    for column in ("begin", "observation_time", "target_known_at_1d", "target_known_at_1w"):
        frame[column] = frame[column] + delta
    frame.loc[0, "target_known_at_1d"] = pd.Timestamp("2025-11-28 15:00")
    audit = run_g0_audit(path, frame=frame, source_declaration=_source(), config=_config(),
                         feature_fn=lambda sample: sample[["close"]].reset_index(drop=True))
    assert audit["read_contract"]["test_rows_materialized"] == 0
    assert audit["cohort_details"]["plain"]["1d"]["n_rows"] == 7
    assert audit["target_checks"]["known_at_rule"] == "<"


def _august_rate_prefix():
    times = pd.to_datetime(["2023-08-14 23:00", "2023-08-15 00:00",
                            "2023-08-15 10:00", "2023-08-15 11:00"])
    dates = pd.to_datetime(["2023-08-14"] + ["2023-08-15"] * 3)
    return pd.DataFrame({
        "ticker": ["SBER", "CBOM", "SBER", "SBER"],
        "begin": times - pd.Timedelta(hours=1),
        "observation_time": times,
        "key_rate_pct": [8.5, 12.0, 12.0, 12.0],
        "key_rate_source_date": dates,
        "key_rate_available_from": dates,
        "key_rate_age_hours": (times - dates).total_seconds() / 3600,
        "key_rate_is_missing": [False] * 4,
    })


def test_reference_rejects_nominal_midnight_even_when_available_before_observation():
    raw = _august_rate_prefix()
    assert raw.key_rate_available_from.le(raw.observation_time).all()
    result = _verify_key_rate_reference(raw, raw, cutoff="2025-01-01")
    assert result["status"] == "FAIL"
    assert result["mismatched_rows"] == 3
    assert result["changed_by_column"]["key_rate_pct"] == 2
    assert result["changed_by_column"]["key_rate_available_from"] == 3
    assert result["helper_status"] == "PASS"


def test_reference_matches_corrected_prefix_by_key_and_binds_registry_identities():
    from Data.Parser.key_rate_availability import correct_key_rate_prefix, correction_identity

    raw = _august_rate_prefix()
    corrected, _ = correct_key_rate_prefix(raw, cutoff="2025-01-01")
    result = _verify_key_rate_reference(raw, corrected.iloc[::-1], cutoff="2025-01-01")
    assert result["status"] == "PASS"
    assert result["mismatched_cells"] == 0
    assert result["compared_cells"] == 5 * len(raw)
    identity = correction_identity()
    for field in ("registry_file_sha256", "registry_canonical_sha256", "source_sha256"):
        assert result["identity"][field] == identity[field]
    pd.testing.assert_frame_equal(raw, _august_rate_prefix())


@pytest.mark.parametrize("column", [
    "key_rate_pct", "key_rate_source_date", "key_rate_available_from",
    "key_rate_age_hours", "key_rate_is_missing",
])
def test_reference_rejects_each_corrupted_source_field_without_future_timestamp(column):
    from Data.Parser.key_rate_availability import correct_key_rate_prefix

    raw = _august_rate_prefix()
    corrected, _ = correct_key_rate_prefix(raw, cutoff="2025-01-01")
    bad = corrected.copy()
    corruptions = {
        "key_rate_pct": 12.0,
        "key_rate_source_date": pd.Timestamp("2023-08-15"),
        "key_rate_available_from": pd.Timestamp("2023-08-15"),
        "key_rate_age_hours": 0.0,
        "key_rate_is_missing": True,
    }
    bad.loc[2, column] = corruptions[column]
    assert bad.key_rate_available_from.le(bad.observation_time).all()
    result = _verify_key_rate_reference(raw, bad, cutoff="2025-01-01")
    assert result["status"] == "FAIL"
    assert result["changed_by_column"][column] == 1
    assert result["mismatched_cells"] == 1


def test_reference_missing_key_blocks_instead_of_aligning_by_position():
    from Data.Parser.key_rate_availability import correct_key_rate_prefix

    raw = _august_rate_prefix()
    corrected, _ = correct_key_rate_prefix(raw, cutoff="2025-01-01")
    different_key = corrected.copy()
    different_key.loc[2, "ticker"] = "UNKNOWN"
    result = _verify_key_rate_reference(raw, different_key, cutoff="2025-01-01")
    assert result["status"] == "BLOCKED"
    assert result["missing_reference_keys"] == 1
    assert result["compared_cells"] == 0


def test_reference_missing_source_field_blocks_instead_of_skipping_comparison():
    from Data.Parser.key_rate_availability import correct_key_rate_prefix

    raw = _august_rate_prefix()
    corrected, _ = correct_key_rate_prefix(raw, cutoff="2025-01-01")
    result = _verify_key_rate_reference(
        raw, corrected.drop(columns="key_rate_age_hours"), cutoff="2025-01-01",
    )
    assert result["status"] == "BLOCKED"
    assert result["missing_frame_columns"] == ["key_rate_age_hours"]
    assert result["compared_cells"] == 0


def test_probe_keeps_complete_cross_section_at_equal_timestamp(tmp_path: Path):
    path = tmp_path / 'fixture.bin'
    path.write_bytes(b'fixture')
    frame = pd.concat([_frame(), _frame().assign(ticker='C', row_id=lambda x: x.row_id + 'c')], ignore_index=True)
    counts = []

    def features(sample):
        counts.append(sample.groupby('observation_time').size().tolist())
        return sample[['close']].reset_index(drop=True)

    audit = run_g0_audit(path, frame=frame, source_declaration=_source(), config=_config(), feature_fn=features)
    assert audit['causal_checks']['samples'] > 0
    assert all(all(n == 2 for n in sample_counts) for sample_counts in counts)
