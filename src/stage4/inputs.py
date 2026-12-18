"""Prepare verified feature-only release input; never execute archive scripts."""
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ..labels import sha256
from .data_features import (HOLDOUT, KEYS, MOEX_SHA256, PM_ARCHIVE_SHA256, PM_FEATURES, PM_TOPICS,
                            _cutoff, _read_prefix)
from .runtime import save_json

PM_MEMBER = 'CuML_PM_1_1/pm_bank_features.parquet'
PM_MEMBER_SHA256 = '528cfc0e65ae03ddb9667d25b2191b52c51c44e93528b60222afc127b7c6817b'


def prepare_release_inputs(moex_path, pm_archive_path, output_dir, *, until=HOLDOUT):
    """Verify pinned bytes and preserve the exact feature-only sidecar identity.

    This is data preparation, not model fitting. No network request, eval, import
    or subprocess of archive content exists. Whole source hashes inspect bytes,
    not heldout Parquet records. Arrow filters run before pandas materialization.
    """
    end = _cutoff(until)
    moex_path, pm_archive_path, output_dir = Path(moex_path), Path(pm_archive_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError('release input output must be a new directory')
    if sha256(moex_path) != MOEX_SHA256:
        raise ValueError('pinned corrected MOEX SHA256 mismatch')
    if sha256(pm_archive_path) != PM_ARCHIVE_SHA256:
        raise ValueError('pinned Polymarket archive SHA256 mismatch')
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + '-', dir=output_dir.parent))
    try:
        extracted = staging / 'pm_bank_features.parquet'
        with ZipFile(pm_archive_path) as archive:
            info = archive.getinfo(PM_MEMBER)
            if info.is_dir() or info.file_size > 64 * 1024 * 1024:
                raise ValueError('unexpected feature-only member metadata')
            with archive.open(info) as source, extracted.open('xb') as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
        if sha256(extracted) != PM_MEMBER_SHA256:
            raise ValueError('verified Polymarket feature-only member SHA256 mismatch')
        import pyarrow.parquet as pq
        schema = pq.ParquetFile(extracted).schema_arrow.names
        if set(schema) != set(KEYS + PM_FEATURES):
            raise ValueError('release sidecar is not the exact feature-only 153-column schema')
        pm = _read_prefix(extracted, end, KEYS + PM_FEATURES)
        if pm.duplicated(KEYS).any():
            raise ValueError('duplicate verified sidecar keys')
        raw = _read_prefix(moex_path, end, KEYS + ['opening_gap', 'peer_relative_lag_1h'])
        matched = pm.merge(raw, on=KEYS, how='left', validate='one_to_one', indicator='_raw_match')
        if not matched['_raw_match'].eq('both').all():
            raise ValueError('release sidecar keys do not belong to pinned MOEX prefix')
        stock = ~matched.ticker.isin(['IMOEX', 'MOEXFN'])
        checks = {}
        for topic in PM_TOPICS:
            present = matched[f'pm_{topic}_present']
            quote = matched[f'pm_{topic}_p']
            if not present.isin([0, 1]).all() or (present.eq(0) & quote.notna()).any():
                raise ValueError(f'PM structural absence is inconsistent for {topic}')
            if (present.eq(1) & (~quote.between(0, 1) | quote.isna())).any():
                raise ValueError(f'PM available quote is invalid for {topic}')
            for suffix, driver in [('gap', 'opening_gap'), ('peerlag', 'peer_relative_lag_1h')]:
                name = f'pm_{topic}_qd24h_x_{suffix}'
                expected = (matched[f'pm_{topic}_qd24h'] * matched[driver]).where(stock)
                if not np.allclose(matched[name], expected, atol=1e-6, rtol=1e-5, equal_nan=True):
                    raise ValueError(f'causal PM-bank interaction does not match pinned raw prefix: {name}')
                checks[name] = 'PASS'
        # Keep the verified member bytes unchanged: runner/G0 and final release
        # bind to the same pinned sidecar. Validation above materialized only the
        # allowed pre-B rows; retained file bytes are not model-row access.
        output = extracted
        metadata = {'moex_path': str(moex_path.resolve()), 'moex_sha256': MOEX_SHA256,
                    'archive_sha256': PM_ARCHIVE_SHA256, 'member_sha256': PM_MEMBER_SHA256,
                    'pm_path': str((output_dir / output.name).resolve()), 'pm_sha256': PM_MEMBER_SHA256,
                    'validation_cutoff': end.isoformat(), 'selection_end': end.isoformat(),
                    'test_rows_materialized': 0, 'validated_prefix_rows': len(pm),
                    'member_bytes_preserved': True,
                    'first_observation': pm.observation_time.min().isoformat(),
                    'last_observation': pm.observation_time.max().isoformat(),
                    'interaction_prefix_recalculation': checks,
                    'limitations': ['historical trade availability reconstructed, not independently archived receipt time',
                                    'full contract/lag regeneration not performed by this feature-only input seam',
                                    'PIT/source-universe limitations still require R04/R05/R36 gate decisions']}
        save_json(staging / 'inputs.json', metadata)
        staging.rename(output_dir)
        return metadata
    finally:
        if staging.exists():
            shutil.rmtree(staging)
