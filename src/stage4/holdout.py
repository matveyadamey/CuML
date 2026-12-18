"""Released test continuation using the authoritative gates trust chain.

Selection readers remain unchanged and closed at 2025. Only this module can
read an extended prefix, after frozen-selection, one-shot marker and real P0
proofs are verified. No caller-supplied boolean/dict substitutes for artifacts.
"""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import feature_columns, prepare, target_column, trainable_mask
from ..labels import build_labels, sha256
from . import gates
from .data_features import (HOLDOUT, SNAPSHOT_END, KEYS, PM_FEATURES, PM_FIRST_SIGNAL, PM_TOPICS,
                            RATIO_WINDOWS, FEATURE_POLICY_VERSION, MACRO_PUBLICATION_POLICY,
                            add_price_ratios, available_mask, stable_row_ids)
from .runtime import require_remote, save_json
from Data.Parser.key_rate_availability import correct_key_rate_prefix, correction_identity


def _mapping_artifact(value, label):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise gates.GateBlocked(f'{label} must be a JSON artifact/object')
    return value


def validate_release(selection_path, release_path, *, source_hash, data_hash,
                     risk_report, evidence, audit, protocol):
    """Delegate all gate/evidence/selection/marker policy to its sole owner."""
    frozen = gates.verify_test_release(
        release_path, selection_path,
        report=_mapping_artifact(risk_report, 'risk report'),
        evidence=_mapping_artifact(evidence, 'evidence'),
        audit=_mapping_artifact(audit, 'audit'),
        protocol=_mapping_artifact(protocol, 'protocol'),
        source_hash=source_hash, data_hash=data_hash)
    return {'selection': frozen, 'release_hash': gates.sha256_file(release_path),
            'gate_bindings': frozen['gate_bindings']}


def _test_end(until, test_start):
    end = pd.Timestamp(until)
    if end.tzinfo is not None:
        end = end.tz_convert('Europe/Moscow').tz_localize(None)
    start = pd.Timestamp(test_start)
    if start.tzinfo is not None:
        start = start.tz_convert('Europe/Moscow').tz_localize(None)
    if start != HOLDOUT or end <= start or end > SNAPSHOT_END:
        raise ValueError('released continuation requires exact B and an end in (B,E]')
    return start, end


def _read_released_prefix(path, end, columns=None):
    import pyarrow.parquet as pq
    if 'observation_time' not in pq.ParquetFile(path).schema_arrow.names:
        raise ValueError('released input requires observation_time for Arrow pushdown')
    frame = pq.read_table(path, columns=columns,
                          filters=[('observation_time', '<', end)]).to_pandas()
    if not frame.observation_time.lt(end).all():
        raise gates.IntegrityError('released reader crossed requested end')
    return frame


def _load_inputs(data_path, expected_sha256, proof, end, pm_path, pm_sha256):
    path = Path(data_path)
    if sha256(path) != expected_sha256:
        raise gates.IntegrityError('released MOEX input SHA256 mismatch')
    raw = _read_released_prefix(path, end)
    raw = raw.drop(columns=[c for c in raw if c.startswith('target_')])
    raw = prepare(raw)
    if not raw.observation_time.eq(raw.begin + pd.Timedelta(hours=1)).all():
        raise ValueError('released input requires completed hourly candles')
    raw, key_rate_audit = correct_key_rate_prefix(raw, cutoff=end)
    # Indices contribute only to the same canonical calendar, never scored rows.
    frame = build_labels(raw, as_of=end)
    frame = frame.loc[~frame.ticker.isin(['IMOEX', 'MOEXFN'])].reset_index(drop=True)
    base_columns = feature_columns(frame)
    pm_columns = []
    if pm_path is not None:
        if pm_sha256 != gates.R05_PM_MEMBER_SHA256 or sha256(Path(pm_path)) != pm_sha256:
            raise gates.IntegrityError('released PM sidecar must match the pinned member bound by G0')
        import pyarrow.parquet as pq
        if set(pq.ParquetFile(pm_path).schema_arrow.names) != set(KEYS + PM_FEATURES):
            raise ValueError('released PM sidecar must contain exactly keys and 153 features, no targets/masks')
        sidecar = prepare(_read_released_prefix(pm_path, end, KEYS + PM_FEATURES))
        if sidecar.duplicated(KEYS).any():
            raise ValueError('duplicate released PM sidecar key')
        raw_keys = pd.MultiIndex.from_frame(frame[KEYS])
        stock_sidecar = sidecar.loc[~sidecar.ticker.isin(['IMOEX', 'MOEXFN'])]
        if not pd.MultiIndex.from_frame(stock_sidecar[KEYS]).isin(raw_keys).all():
            raise ValueError('released PM sidecar has stock rows absent from pinned raw input')
        for topic in PM_TOPICS:
            present, quote = sidecar[f'pm_{topic}_present'], sidecar[f'pm_{topic}_p']
            if not present.isin([0, 1]).all():
                raise ValueError(f'invalid released PM presence: {topic}')
            if (present.eq(1) & (quote.isna() | ~quote.between(0, 1))).any():
                raise ValueError(f'invalid released PM quote: {topic}')
            if (present.eq(0) & quote.notna()).any():
                raise ValueError(f'absent released PM contract has a quote: {topic}')
        before = len(frame)
        frame = frame.merge(sidecar, on=KEYS, how='left', validate='one_to_one',
                            sort=False, indicator='_pm_join')
        if len(frame) != before:
            raise ValueError('released PM join changed cohort cardinality')
        if (frame['_pm_join'].ne('both') & frame.observation_time.ge(PM_FIRST_SIGNAL)).any():
            raise ValueError('released PM sidecar missing required MOEX rows after first signal')
        frame = frame.drop(columns='_pm_join')
        for topic in PM_TOPICS:
            name = f'pm_{topic}_present'
            frame[name] = frame[name].fillna(0).astype('uint8')
        pm_columns = list(PM_FEATURES)
    frame['row_id'] = stable_row_ids(frame)
    if not frame.row_id.is_unique:
        raise ValueError('duplicate released row IDs')
    test_start, _ = _test_end(end, proof['selection']['protocol']['B'])
    frame.attrs.update(data_sha256=expected_sha256, pm_sha256=pm_sha256,
        base_feature_columns=base_columns, pm_feature_columns=pm_columns,
        selection_end=HOLDOUT.isoformat(), loaded_end=end.isoformat(),
        evaluation_start=test_start.isoformat(), release_hash=proof['release_hash'],
        frozen_selection_hash=proof['selection']['_integrity']['sha256'],
        test_rows_materialized=int(frame.observation_time.ge(test_start).sum()),
        key_rate_correction=key_rate_audit, feature_policy_version=FEATURE_POLICY_VERSION,
        macro_publication_policy=MACRO_PUBLICATION_POLICY)
    return frame


def load_test_inputs(data_path, *, expected_sha256, selection_path, release_path,
                     risk_report, evidence, audit, protocol, source_hash, until,
                     pm_path=None, pm_sha256=None):
    proof = validate_release(selection_path, release_path, source_hash=source_hash,
        data_hash=expected_sha256, risk_report=risk_report, evidence=evidence,
        audit=audit, protocol=protocol)
    _, end = _test_end(until, proof['selection']['protocol']['B'])
    return _load_inputs(data_path, expected_sha256, proof, end, pm_path, pm_sha256)


def test_horizon_frame(frame, horizon, end, *, test_start=None):
    """Lightweight metadata view; update eligibility remains mature-only per time.

    Online code receives the full prefix for causal state/history, and scores only
    rows at/after evaluation_start. The teacher/preprocessor must be restored,
    never fitted by this helper.
    """
    boundary = test_start or frame.attrs.get('evaluation_start')
    if boundary is None or 'release_hash' not in frame.attrs:
        raise gates.GateBlocked('test horizon view requires an already released frame')
    start, cutoff = _test_end(end, boundary)
    if cutoff > pd.Timestamp(frame.attrs['loaded_end']):
        raise ValueError('requested test horizon exceeds loaded released prefix')
    out = frame.copy(deep=False)
    out['target'] = out[target_column(horizon)]
    out['known_at'] = out[f'target_known_at_{horizon}']
    out['target_known_at'] = out['known_at']
    out['entry_price'] = out.close
    out['exit_price'] = out[f'target_price_{horizon}']
    out['eligible'] = available_mask(out, horizon, cutoff) & out.observation_time.ge(start)
    out.attrs.update(frame.attrs)
    return out


def load_test_continuation(data_path, cache_dir, *, expected_sha256, selection_path, release_path,
                       risk_report, evidence, audit, protocol, source_hash, until,
                       pm_path=None, pm_sha256=None, feature_groups=('expanded',),
                       forecast_options=None, rl_options=None, runtime=None):
    proof = validate_release(selection_path, release_path, source_hash=source_hash,
        data_hash=expected_sha256, risk_report=risk_report, evidence=evidence,
        audit=audit, protocol=protocol)
    _, end = _test_end(until, proof['selection']['protocol']['B'])
    from ..features import feature_groups as normalize_groups, prepare_features
    groups = normalize_groups(feature_groups)
    if {'forecast', 'rl'} & set(groups):
        require_remote(runtime)
    sources = [Path(__file__), Path(__file__).with_name('data_features.py')]
    sources.extend(Path(__file__).parents[1] / name for name in
                   ['features.py', 'feature_bank.py', 'feature_forecasts.py', 'labels.py', 'data.py'])
    identity = {'source_hash': source_hash, 'source_files': {p.name: sha256(p) for p in sources},
        'data_sha256': expected_sha256, 'pm_sha256': pm_sha256, 'until': end.isoformat(),
        'groups': groups, 'forecast_options': forecast_options, 'rl_options': rl_options,
        'release_hash': proof['release_hash'],
        'frozen_selection_hash': proof['selection']['_integrity']['sha256'],
        'key_rate_correction': correction_identity(),
        'feature_policy_version': FEATURE_POLICY_VERSION,
        'macro_publication_policy': MACRO_PUBLICATION_POLICY}
    key = gates.canonical_hash(identity)
    root = Path(cache_dir); root.mkdir(parents=True, exist_ok=True)
    destination = root / key
    if destination.exists():
        metadata = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
        if metadata['identity'] != identity or sha256(destination / 'features.parquet') != metadata['output_sha256']:
            raise gates.IntegrityError('released feature cache integrity mismatch')
        if sha256(Path(data_path)) != expected_sha256 or (pm_path and sha256(Path(pm_path)) != pm_sha256):
            raise gates.IntegrityError('released feature cache source identity mismatch')
        frame = _read_released_prefix(destination / 'features.parquet', end)
        frame.attrs.update(metadata['frame_attrs'])
        return frame, metadata
    frame = _load_inputs(data_path, expected_sha256, proof, end, pm_path, pm_sha256)
    attrs = dict(frame.attrs)
    generated, added = prepare_features(frame, groups=groups,
        forecast_options=forecast_options, rl_options=rl_options)
    generated = add_price_ratios(generated)
    generated.attrs.update(attrs)
    columns = (attrs['base_feature_columns'] + added
               + [f'price_ratio_{name}' for name in RATIO_WINDOWS] + attrs['pm_feature_columns'])
    metadata = {'identity': identity, 'cache_key': key, 'released': True,
        'feature_columns': columns, 'pm_feature_columns': attrs['pm_feature_columns'],
        'feature_groups': groups, 'rows': len(generated), 'frame_attrs': attrs,
        'test_rows_materialized': attrs['test_rows_materialized'],
        'evaluation_start': attrs['evaluation_start'], 'loaded_end': end.isoformat(),
        'direction': 'bound frozen selection/evidence -> immutable test release -> causal full-prefix continuation'}
    staging = Path(tempfile.mkdtemp(prefix=key + '-', dir=root))
    try:
        generated.to_parquet(staging / 'features.parquet', index=False, compression='zstd')
        metadata['output_sha256'] = sha256(staging / 'features.parquet')
        save_json(staging / 'manifest.json', metadata)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return generated, metadata

