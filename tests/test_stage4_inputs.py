"""Synthetic ZIP only: pinned-member preservation without heldout row loading."""
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.labels import sha256
from src.stage4 import inputs
from src.stage4.data_features import KEYS, PM_FEATURES


def test_prepare_keeps_verified_member_bytes_but_validates_only_pre2025(tmp_path, monkeypatch):
    raw = pd.DataFrame({'ticker': ['A'] * 3,
        'begin': pd.to_datetime(['2024-12-29 10:00', '2024-12-30 10:00', '2025-01-02 10:00']),
        'opening_gap': [0., .1, .2], 'peer_relative_lag_1h': [.2, .3, .4]})
    raw['observation_time'] = raw.begin + pd.Timedelta(hours=1)
    raw_path = tmp_path / 'fixture-moex.parquet'; raw.to_parquet(raw_path, index=False)
    values = {name: (np.zeros(len(raw), dtype='uint8') if name.endswith('_present')
                     else np.full(len(raw), np.nan)) for name in PM_FEATURES}
    pm = pd.concat([raw[KEYS], pd.DataFrame(values)], axis=1)
    # Deliberately invalid only beyond the allowed read cutoff. Preparation may
    # preserve these file bytes, but cannot load/validate their records pre-release.
    pm.loc[2, 'pm_fed_present'] = 7
    member = tmp_path / 'fixture-member.parquet'; pm.to_parquet(member, index=False)
    original = member.read_bytes()
    archive_path = tmp_path / 'fixture.zip'
    with ZipFile(archive_path, 'w') as archive:
        archive.write(member, inputs.PM_MEMBER)
        archive.writestr('CuML_PM_1_1/rebuild.py', 'raise RuntimeError("never execute archive scripts")')
    # This fixture supplies its own pinned bytes; production constants are not weakened.
    monkeypatch.setattr(inputs, 'MOEX_SHA256', sha256(raw_path))
    monkeypatch.setattr(inputs, 'PM_ARCHIVE_SHA256', sha256(archive_path))
    monkeypatch.setattr(inputs, 'PM_MEMBER_SHA256', sha256(member))
    output = tmp_path / 'prepared'
    metadata = inputs.prepare_release_inputs(raw_path, archive_path, output, until='2025-01-01')
    assert (output / 'pm_bank_features.parquet').read_bytes() == original
    assert metadata['pm_sha256'] == sha256(member)
    assert metadata['validated_prefix_rows'] == 2
    assert metadata['test_rows_materialized'] == 0
    assert metadata['member_bytes_preserved'] is True
    assert sorted(p.name for p in output.iterdir()) == ['inputs.json', 'pm_bank_features.parquet']
