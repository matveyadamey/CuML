"""Synthetic v2 prefix/continuation checks; no production files or model fits."""
import numpy as np
import pandas as pd
import pytest

from src.labels import sha256
from src.stage4 import gates
from src.stage4.data_features import HOLDOUT, SNAPSHOT_END, PM_FEATURES, load_inputs, mature_rows
from src.stage4.holdout import (_load_inputs, _test_end, load_test_inputs,
                               test_horizon_frame as released_horizon_frame)


def synthetic_raw(tmp_path):
    times = pd.to_datetime(['2025-11-27 11:00', '2025-11-28 14:00',
                            '2025-11-28 15:00', '2025-11-29 11:00', '2025-11-30 11:00'])
    raw = pd.DataFrame({'ticker': ['A'] * len(times), 'begin': times - pd.Timedelta(hours=1),
                        'observation_time': times, 'close': [10., 11., 12., 13., 14.]})
    path = tmp_path / 'synthetic-only.parquet'; raw.to_parquet(path, index=False)
    proof = {'selection': {'protocol': {'B': HOLDOUT.isoformat(), 'E': SNAPSHOT_END.isoformat()},
                           '_integrity': {'sha256': 'a' * 64}}, 'release_hash': 'b' * 64}
    return raw, path, proof


def test_release_artifacts_are_mandatory_before_any_data_read(tmp_path):
    with pytest.raises((ValueError, gates.GateError)):
        load_test_inputs(tmp_path / 'never-opened.parquet', expected_sha256='a' * 64,
            selection_path=tmp_path / 'missing-lock.json', release_path=tmp_path / 'missing-release.json',
            risk_report={}, evidence={}, audit={}, protocol={}, source_hash='b' * 64,
            until='2026-01-01')


def test_v2_test_window_cannot_move_B_or_extend_beyond_snapshot_E():
    assert _test_end('2026-01-01', HOLDOUT) == (HOLDOUT, pd.Timestamp('2026-01-01'))
    for start, end in [('2025-01-01', '2026-01-01'),
                       (HOLDOUT, '2026-11-28 15:00:00.000000001'),
                       (HOLDOUT, HOLDOUT)]:
        with pytest.raises(ValueError):
            _test_end(end, start)


def test_released_input_keeps_pre_B_ids_and_strict_test_score_maturity(tmp_path):
    raw, path, proof = synthetic_raw(tmp_path)
    prefix = load_inputs(path, expected_sha256=sha256(path))
    released = _load_inputs(path, sha256(path), proof, pd.Timestamp('2025-12-01'), None, None)
    assert released.row_id.iloc[:len(prefix)].tolist() == prefix.row_id.tolist()
    assert len(prefix) == 2
    assert released.attrs['test_rows_materialized'] == 3
    view = released_horizon_frame(released, '1d', '2025-12-01')
    assert view.eligible.tolist() == [False, False, True, False, False]
    # November29 target is known exactly on Dec1; strict known_at<T excludes it.
    assert view.target_known_at.iloc[3] == pd.Timestamp('2025-12-01')
    assert mature_rows(released, '1d', '2025-12-01').observation_time.max() == pd.Timestamp('2025-11-28 15:00')
    with pytest.raises(ValueError, match='holdout'):
        load_inputs(path, expected_sha256=sha256(path), until='2025-12-01')


def test_released_reader_rejects_missing_post_inception_pm_match(tmp_path, monkeypatch):
    raw, path, proof = synthetic_raw(tmp_path)
    pm = raw[['ticker', 'begin', 'observation_time']].iloc[:-1].copy()
    block = {c: (np.zeros(len(pm), dtype='uint8') if c.endswith('_present') else np.full(len(pm), np.nan))
             for c in PM_FEATURES}
    pm = pd.concat([pm, pd.DataFrame(block)], axis=1)
    sidecar = tmp_path / 'synthetic-pm.parquet'; pm.to_parquet(sidecar, index=False)
    monkeypatch.setattr(gates, 'R05_PM_MEMBER_SHA256', sha256(sidecar))
    with pytest.raises(ValueError, match='missing required MOEX rows'):
        _load_inputs(path, sha256(path), proof, pd.Timestamp('2025-12-01'), sidecar, sha256(sidecar))
