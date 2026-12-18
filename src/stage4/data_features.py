"""Pre-2025 filtered input, causal calendar ratios and immutable transforms.

PM absence is a structural, documented representation, never an invented quote.
No function calls the baseline full-file reader or trusts release target masks.
"""
import hashlib
import importlib.metadata
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import feature_columns, prepare, target_column, trainable_mask
from ..labels import build_labels, sha256
from .runtime import object_hash, require_remote, save_json
from Data.Parser.key_rate_availability import correct_key_rate_prefix, correction_identity

MOEX_SHA256 = '72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534'
PM_ARCHIVE_SHA256 = 'cabf658dd45bb2ec34d80d4e8c350cc096b00bc19cdf61ada54c05d0636d58b3'
HOLDOUT = pd.Timestamp('2025-11-28 15:00:00')
SNAPSHOT_END = pd.Timestamp('2026-11-28 15:00:00')
FEATURE_POLICY_VERSION = 'stage4-v2-strict-domain-no-history-v1'
MACRO_PUBLICATION_POLICY = {
    'ofz': 'next calendar day 00:00 nominal bound, owner-approved',
    'liquidity': 'next calendar day 00:00 nominal bound, owner-approved',
    'key_rate': 'corrected official event calendar plus real late source availability',
    'hourly_sources': 'closed hour available at begin+1h, recorded revisions respected',
    'historical_pit_vintages': 'not established; nominal bounds are not factual publication/vintage proof',
}
KEYS = ['ticker', 'begin', 'observation_time']
PM_TOPICS = ('peace', 'sanctions', 'sanctions_lift', 'negotiations', 'cbr', 'escalation', 'oil', 'fed', 'recession')
PM_FIELDS = ('present', 'p', 'days_left', 'd3h', 'd24h', 'd7d', 'dlogit24h', 'age_h',
             'log_usd24h', 'fills24h', 'wallets24h', 'neff24h', 'top1_24h', 'quality', 'qd24h',
             'qd24h_x_gap', 'qd24h_x_peerlag')
PM_FEATURES = [f'pm_{topic}_{field}' for topic in PM_TOPICS for field in PM_FIELDS]
PM_FIRST_SIGNAL = pd.Timestamp('2022-12-22 18:00:00')
RATIO_WINDOWS = {'1w': pd.DateOffset(weeks=1), '2w': pd.DateOffset(weeks=2),
                 **{f'{n}m': pd.DateOffset(months=n) for n in (1, 2, 4, 8)}}


def _cutoff(until):
    value = pd.Timestamp(until)
    if value.tzinfo is not None:
        value = value.tz_convert('Europe/Moscow').tz_localize(None)
    if value > HOLDOUT:
        raise ValueError('protected holdout requires separately released final-test reader; selection stops at B=2025-11-28T15:00:00 MSK')
    return value


def _read_prefix(path, until, columns=None):
    import pyarrow.parquet as pq
    schema = pq.ParquetFile(path).schema_arrow
    if 'observation_time' not in schema.names:
        raise ValueError('Parquet requires observation_time for strict pre-read temporal filtering')
    # Predicate executes in Arrow, before conversion to pandas/application rows.
    raw = pq.read_table(path, columns=columns, filters=[('observation_time', '<', _cutoff(until))]).to_pandas()
    if not raw.observation_time.lt(_cutoff(until)).all():
        raise ValueError('filtered input crossed selection cutoff')
    return raw


def stable_row_ids(frame):
    return [hashlib.sha256(f'{ticker}|{pd.Timestamp(begin).isoformat()}'.encode()).hexdigest()
            for ticker, begin in zip(frame.ticker, frame.begin)]


def load_inputs(data_path, *, expected_sha256=MOEX_SHA256, until=HOLDOUT, pm_path=None, pm_sha256=None):
    end = _cutoff(until)
    path = Path(data_path)
    if sha256(path) != expected_sha256:
        raise ValueError('MOEX input SHA256 mismatch')
    raw = _read_prefix(path, end)
    raw = raw.drop(columns=[c for c in raw if c.startswith('target_')])
    raw = prepare(raw)
    if raw.duplicated(['ticker', 'begin']).any():
        raise ValueError('duplicate raw ticker/begin')
    if not raw.observation_time.eq(raw.begin + pd.Timedelta(hours=1)).all():
        raise ValueError('only completed hourly candles are supported')
    raw, key_rate_audit = correct_key_rate_prefix(raw, cutoff=end)
    frame = build_labels(raw, as_of=end)
    # Index rows remain until build_labels has constructed the canonical market calendar.
    frame = frame.loc[~frame.ticker.isin(['IMOEX', 'MOEXFN'])].reset_index(drop=True)
    base_columns = feature_columns(frame)
    pm_columns = []
    if pm_path is not None:
        if not pm_sha256 or sha256(Path(pm_path)) != pm_sha256:
            raise ValueError('PM sidecar requires independently verified member SHA256')
        import pyarrow.parquet as pq
        names = pq.ParquetFile(pm_path).schema_arrow.names
        if any(c.startswith('target_') for c in names):
            raise ValueError('PM feature-only sidecar must not contain targets or legacy split masks')
        unexpected = sorted(set(names) - set(KEYS) - set(PM_FEATURES))
        missing = sorted(set(KEYS + PM_FEATURES) - set(names))
        if missing or unexpected:
            raise ValueError(f'PM schema must contain exactly 153 declared features: missing={missing}, unexpected={unexpected}')
        pm_columns = list(PM_FEATURES)
        sidecar = _read_prefix(pm_path, end, KEYS + pm_columns)
        sidecar = prepare(sidecar)
        if sidecar.duplicated(KEYS).any():
            raise ValueError('duplicate PM sidecar key')
        stock_sidecar = sidecar.loc[~sidecar.ticker.isin(['IMOEX', 'MOEXFN'])]
        raw_keys = pd.MultiIndex.from_frame(frame[KEYS])
        if not pd.MultiIndex.from_frame(stock_sidecar[KEYS]).isin(raw_keys).all():
            raise ValueError('PM sidecar contains stock keys absent from pinned raw input')
        for topic in PM_TOPICS:
            if not sidecar[f'pm_{topic}_present'].isin([0, 1]).all():
                raise ValueError(f'invalid PM presence indicator: {topic}')
        before = len(frame)
        frame = frame.merge(sidecar[KEYS + pm_columns], on=KEYS, how='left',
                            validate='one_to_one', sort=False, indicator='_pm_join')
        if len(frame) != before:
            raise ValueError('PM join changed raw row cardinality')
        unmatched = frame['_pm_join'].ne('both')
        if (unmatched & frame.observation_time.ge(PM_FIRST_SIGNAL)).any():
            raise ValueError('PM sidecar is missing required MOEX rows after first PM signal')
        frame = frame.drop(columns='_pm_join')
        for topic in PM_TOPICS:
            present = f'pm_{topic}_present'
            # Only known pre-inception hours can be unmatched. Raw quote NaNs remain.
            frame[present] = frame[present].fillna(0).astype('uint8')
    frame['row_id'] = stable_row_ids(frame)
    frame.attrs.update(data_sha256=expected_sha256, pm_sha256=pm_sha256,
                       base_feature_columns=base_columns, pm_feature_columns=pm_columns,
                       selection_end=end.isoformat(), test_rows_materialized=0,
                       key_rate_correction=key_rate_audit,
                       feature_policy_version=FEATURE_POLICY_VERSION,
                       macro_publication_policy=MACRO_PUBLICATION_POLICY)
    return frame


def available_mask(frame, horizon, cutoff):
    """Strict v2 availability; an extended T requires a released frame."""
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert('Europe/Moscow').tz_localize(None)
    if cutoff > HOLDOUT:
        if ('release_hash' not in frame.attrs or cutoff > SNAPSHOT_END
                or cutoff > pd.Timestamp(frame.attrs.get('loaded_end', HOLDOUT))):
            raise ValueError('protected holdout labels require a released frame and bounded end')
    return (trainable_mask(frame, cutoff, horizon)
            & frame.observation_time.lt(cutoff)
            & frame[f'target_known_at_{horizon}'].lt(cutoff))


def mature_rows(frame, horizon, cutoff, start=None):
    mask = available_mask(frame, horizon, cutoff)
    if start is not None:
        mask &= frame.observation_time.ge(pd.Timestamp(start))
    return frame.loc[mask]


def label_weights(frame, horizon):
    """Weights computed only on the already selected mature fit batch."""
    if frame.empty:
        raise ValueError('label weights require nonempty selected training rows')
    period = frame.begin.dt.to_period('D' if horizon == '1d' else 'W')
    weights = 1. / frame.groupby([frame.ticker, period]).begin.transform('size').to_numpy()
    return weights / weights.mean()


def horizon_frame(frame, horizon, end=HOLDOUT):
    out = frame.copy(deep=False)
    out['target'] = out[target_column(horizon)]
    out['known_at'] = out[f'target_known_at_{horizon}']
    out['target_known_at'] = out['known_at']
    out['entry_price'] = out.close
    out['exit_price'] = out[f'target_price_{horizon}']
    out['eligible'] = available_mask(out, horizon, _cutoff(end))
    return out


def adjacent_pairs(frame):
    if frame.duplicated(['ticker', 'observation_time']).any():
        raise ValueError('TS adjacency requires unique ticker/time')
    positions = pd.DataFrame({'ticker': frame.ticker.to_numpy(), 'time': frame.observation_time.to_numpy(),
                              'position': np.arange(len(frame))})
    pairs = []
    for _, g in positions.groupby('ticker', sort=False):
        p = g.sort_values('time', kind='stable').position.to_numpy()
        if len(p) > 1:
            pairs.append(np.column_stack([p[:-1], p[1:]]))
    return np.concatenate(pairs).astype('int64', copy=False) if pairs else np.empty((0, 2), dtype='int64')


def add_price_ratios(frame, *, min_observations=5, require_full_window=True):
    if min_observations < 1:
        raise ValueError('min_observations must be positive')
    out = frame.copy()
    for name in RATIO_WINDOWS:
        out[f'price_ratio_{name}'] = np.nan
    for _, g in frame.groupby('ticker', sort=False):
        g = g.sort_values('observation_time', kind='stable')
        times = pd.DatetimeIndex(g.observation_time)
        x = g.close.to_numpy(dtype=float)
        valid = np.isfinite(x) & (x > 0)
        if 'ohlc_is_valid' in g:
            valid &= g.ohlc_is_valid.eq(True).to_numpy()
        sums = np.r_[0., np.cumsum(np.where(valid, x, 0.))]
        counts = np.r_[0, np.cumsum(valid)]
        right = np.arange(1, len(g) + 1)
        for name, window in RATIO_WINDOWS.items():
            lower = times - window
            left = times.searchsorted(lower, side='right')
            n = counts[right] - counts[left]
            total = sums[right] - sums[left]
            good = valid & (n >= min_observations) & (total > 0)
            if require_full_window:
                good &= (lower >= times[0])
            values = np.full(len(g), np.nan)
            values[good] = x[good] * n[good] / total[good]
            out.loc[g.index, f'price_ratio_{name}'] = values
    return out


def _pm_spec(name):
    for topic in sorted(PM_TOPICS, key=len, reverse=True):
        prefix = f'pm_{topic}_'
        if name.startswith(prefix):
            field = name[len(prefix):]
            if field not in PM_FIELDS:
                raise ValueError(f'undeclared PM feature: {name}')
            # Fixed semantic domains, never estimated from a future available topic.
            return f'{prefix}present', field, (.5 if field == 'p' else 0.), (.5 if field == 'p' else 1.)
    return None


def no_history_policy(name):
    """Exact owner-approved domain set; never a blanket empty-column imputer."""
    if name == 'bspb_pref_spread':
        return 'dimensionless_identity'
    if name in {f'quote_{field}_lag_12h' for field in ('open', 'high', 'low', 'close')}:
        return 'available_lag_price_over_current_close_minus_one'
    if name in ('quote_volume_lag_12h', 'quote_value_lag_12h'):
        return 'signed_log1p'
    if name == 'quote_return_12h':
        return 'dimensionless_identity'
    if name in {f'ts_{kind}_gold_return_1h_{n}' for kind in ('corr', 'beta', 'resid') for n in (24, 100, 200)}:
        return 'signed_log1p' if name.startswith('ts_beta_') else 'dimensionless_identity'
    return None


@dataclass
class Preprocessor:
    columns: list
    states: dict
    feature_names: list
    metadata: dict

    @classmethod
    def fit(cls, frame, columns, *, cutoff, horizon, scale=True):
        cutoff = _cutoff(cutoff)  # no preprocessing fit in released test
        train = mature_rows(frame, horizon, cutoff)
        if train.empty:
            raise ValueError('no mature preprocessing rows')
        if len(set(columns)) != len(columns):
            raise ValueError('duplicate predictor names')
        allowed = set(feature_columns(frame))
        forbidden = [c for c in columns if c.startswith(('target_', 'fundamental_')) or c in
                     {'target', 'known_at', 'entry_price', 'exit_price', 'eligible', 'row_id', 'ticker', 'begin', 'observation_time'}]
        if forbidden:
            raise ValueError(f'forbidden predictors: {forbidden}')
        states, names = {}, []
        for c in columns:
            if c not in frame:
                raise ValueError(f'missing predictor: {c}')
            pm = _pm_spec(c)
            if pm:
                present, field, center, factor = pm
                if present not in frame:
                    raise ValueError(f'missing PM availability indicator: {present}')
                has_missing = field != 'present' and bool((train[present].eq(1) & train[c].isna()).any())
                states[c] = {'kind': 'pm', 'present': present, 'field': field,
                             'center': center, 'scale': factor, 'missing_indicator': has_missing,
                             'active_train_rows': int(train[present].eq(1).sum())}
                names.append(c)
                if has_missing:
                    names.append(c + '__missing')
            elif pd.api.types.is_numeric_dtype(frame[c]):
                if c not in allowed:
                    raise ValueError(f'undeclared numeric predictor: {c}')
                values = train[c].astype(float).replace([np.inf, -np.inf], np.nan)
                if values.notna().sum() == 0:
                    policy = no_history_policy(c)
                    if policy is None:
                        raise ValueError(f'no mature train statistics for unknown non-PM predictor: {c}')
                    if policy == 'available_lag_price_over_current_close_minus_one' and 'close' not in frame:
                        raise ValueError(f'no-history price domain requires causal current close: {c}')
                    states[c] = {'kind': 'no_history', 'policy': policy,
                        'statistics_estimated': False, 'observed_finite_train': 0,
                        'missing_indicator': True, 'missing_contribution': 0.}
                    names.extend([c, c + '__missing'])
                    continue
                median = float(values.median())
                filled = values.fillna(median)
                std = float(filled.std(ddof=0)) if scale else 1.
                has_missing = bool(values.isna().any())
                states[c] = {'kind': 'numeric', 'median': median,
                             'center': float(filled.mean()) if scale else 0.,
                             'scale': std if std > 0 else 1., 'missing_indicator': has_missing}
                names.append(c)
                if has_missing:
                    names.append(c + '__missing')
            else:
                values = train[c].dropna().astype(str)
                if values.empty:
                    raise ValueError(f'no mature train categories for {c}')
                categories = sorted(values.unique().tolist())
                states[c] = {'kind': 'categorical', 'categories': categories}
                names.extend([f'{c}__category_{i}' for i in range(len(categories))] + [c + '__unknown'])
        if len(set(names)) != len(names):
            raise ValueError('expanded feature-name collision')
        ids = train.row_id.tolist() if 'row_id' in train else stable_row_ids(train)
        metadata = {'cutoff': pd.Timestamp(cutoff).isoformat(), 'horizon': horizon, 'rows': len(train),
                    'max_observation_time': train.observation_time.max().isoformat(),
                    'max_known_at': train[f'target_known_at_{horizon}'].max().isoformat(),
                    'fit_row_id_sha256': object_hash(ids), 'feature_schema_hash': object_hash(names),
                    'direction': 'mature_train -> frozen_transform -> later_observation',
                    'pm_representation': 'fixed signed probability deviation/value times presence; separate missing flags; raw quotes unchanged',
                    'feature_policy_version': FEATURE_POLICY_VERSION,
                    'structural_no_history': {c: dict(s) for c, s in states.items() if s['kind'] == 'no_history'},
                    'fit_statistics_scope': 'strict observation_time<cutoff AND target_known_at<cutoff, valid selected train only'}
        return cls(list(columns), states, names, metadata)

    def transform(self, frame):
        out = np.empty((len(frame), len(self.feature_names)), dtype='float64')
        j = 0
        for c in self.columns:
            state = self.states[c]
            if state['kind'] == 'pm':
                present = frame[state['present']].fillna(0).eq(1).to_numpy()
                values = frame[c].to_numpy(dtype=float, na_value=np.nan)
                if np.isinf(values).any():
                    raise ValueError(f'infinite PM input {c}')
                if state['field'] == 'present':
                    out[:, j] = present; j += 1
                else:
                    if state['field'] == 'p' and (present & (~np.isfinite(values) | (values < 0) | (values > 1))).any():
                        raise ValueError(f'present PM contract lacks a valid quote: {c}')
                    valid = present & np.isfinite(values)
                    out[:, j] = np.where(valid, (values - state['center']) / state['scale'], 0.)
                    j += 1
                    if state['missing_indicator']:
                        out[:, j] = present & ~np.isfinite(values)
                        j += 1
            elif state['kind'] == 'no_history':
                values = frame[c].to_numpy(dtype=float, na_value=np.nan)
                valid = np.isfinite(values)
                if state['policy'] == 'available_lag_price_over_current_close_minus_one':
                    close = frame.close.to_numpy(dtype=float, na_value=np.nan)
                    valid &= (values > 0) & np.isfinite(close) & (close > 0)
                    transformed = np.zeros(len(frame))
                    np.divide(values, close, out=transformed, where=valid)
                    transformed[valid] -= 1.
                elif state['policy'] == 'signed_log1p':
                    transformed = np.sign(values) * np.log1p(np.abs(values))
                else:
                    transformed = values
                out[:, j] = np.where(valid, transformed, 0.)
                out[:, j + 1] = ~valid
                j += 2
            elif state['kind'] == 'numeric':
                values = frame[c].to_numpy(dtype=float, na_value=np.nan)
                missing = ~np.isfinite(values)
                out[:, j] = (np.where(missing, state['median'], values) - state['center']) / state['scale']
                j += 1
                if state['missing_indicator']:
                    out[:, j] = missing
                    j += 1
            else:
                values = frame[c].astype('string')
                known = np.zeros(len(frame), dtype=bool)
                for category in state['categories']:
                    equal = values.eq(category).fillna(False).to_numpy(dtype=bool)
                    out[:, j] = equal; known |= equal; j += 1
                out[:, j] = ~known; j += 1
        if not np.isfinite(out).all():
            raise ValueError('nonfinite frozen transform output')
        return out

    def save(self, path):
        save_json(path, {'columns': self.columns, 'states': self.states,
                         'feature_names': self.feature_names, 'metadata': self.metadata})

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))


def audit_frame(frame, columns, trajectories, *, horizon, group, decisions=None):
    decisions = decisions or {}
    blockers, stages = [], {}
    # Owner accepts nominal OFZ/liquidity lags with disclosed vintage limitation.
    # This records protocol acceptance, never a factual PIT guarantee.
    if frame.observation_time.ge(HOLDOUT).any():
        blockers.append({'risk_id': 'R04', 'reason': 'selection frame contains protected holdout'})
    if frame.duplicated(['ticker', 'begin']).any():
        blockers.append({'risk_id': 'R08', 'reason': 'duplicate ticker/begin'})
    for c in frame:
        if c.endswith('_available_from') and (frame[c].notna() & frame[c].gt(frame.observation_time)).any():
                blockers.append({'risk_id': 'R03', 'field': c, 'reason': 'publication after observation'})
    for trajectory in trajectories:
        name = trajectory['name']
        for stage, lo, hi in [('teacher', trajectory['teacher_start'], trajectory['pretrain_start']),
                              ('pretrain', trajectory['pretrain_start'], trajectory['pretrain_end'])]:
            selected = mature_rows(frame, horizon, hi, lo)
            empty = [c for c in columns if c not in selected or selected[c].notna().sum() == 0]
            genuine = [c for c in empty if _pm_spec(c) is None and no_history_policy(c) is None]
            if genuine:
                blockers.append({'risk_id': 'R07', 'stage': f'{name}/{stage}', 'fields': genuine,
                                 'reason': 'genuine unavailable non-PM train statistics'})
            topics = {}
            for topic in PM_TOPICS:
                col = f'pm_{topic}_present'
                if col in selected:
                    available = selected[col].eq(1)
                    topics[topic] = {'rows': int(available.sum()),
                                     'hours': int(selected.loc[available, 'observation_time'].nunique()),
                                     'active': bool(available.any())}
            classes = sorted(selected[target_column(horizon)].dropna().unique().tolist())
            if len(classes) != 2:
                blockers.append({'risk_id': 'R10' if stage == 'teacher' else 'R04',
                                 'stage': f'{name}/{stage}', 'reason': 'empty or single-class mature training segment'})
            stages[f'{name}/{stage}'] = {'rows': len(selected), 'empty_columns': empty,
                'unknown_empty_columns': genuine,
                'structural_no_history': {c: {'policy': no_history_policy(c), 'statistics_estimated': False,
                    'observed_finite_train': 0, 'missing_indicator': True}
                    for c in empty if no_history_policy(c) is not None},
                'structural_pm_empty_columns': [c for c in empty if _pm_spec(c)], 'topics': topics,
                'min_time': selected.observation_time.min().isoformat() if len(selected) else None,
                'max_known_at': selected[f'target_known_at_{horizon}'].max().isoformat() if len(selected) else None}
    return {'status': 'BLOCKED' if blockers else 'PASS', 'group': group, 'horizon': horizon,
            'blockers': blockers, 'stages': stages, 'test_rows_materialized': 0,
            'structural_pm_exception': 'absent contract => defined zero contribution with preserved schema, never an imputed quote',
            'feature_policy_version': FEATURE_POLICY_VERSION,
            'macro_publication_policy': MACRO_PUBLICATION_POLICY}


def load_or_build_features(data_path, cache_dir, *, expected_sha256=MOEX_SHA256, until=HOLDOUT,
                           pm_path=None, pm_sha256=None, feature_groups=('expanded',), forecast_options=None,
                           rl_options=None, runtime=None):
    from ..features import feature_groups as normalize_groups, prepare_features
    groups = normalize_groups(feature_groups)
    end = _cutoff(until)
    if {'forecast', 'rl'} & set(groups):
        require_remote(runtime)
    source_paths = [Path(__file__), Path(__file__).with_name('runtime.py')]
    source_paths.extend(Path(__file__).parents[1] / n for n in
                        ['features.py', 'feature_bank.py', 'feature_forecasts.py', 'labels.py', 'data.py'])
    identity = {'data_sha256': expected_sha256, 'pm_sha256': pm_sha256, 'until': end.isoformat(),
                'groups': groups, 'forecast_options': forecast_options, 'rl_options': rl_options,
                'source_hashes': {p.name: sha256(p) for p in source_paths},
                'key_rate_correction': correction_identity(),
                'feature_policy_version': FEATURE_POLICY_VERSION,
                'macro_publication_policy': MACRO_PUBLICATION_POLICY,
                'versions': {name: importlib.metadata.version(name) for name in ('numpy', 'pandas', 'pyarrow')}}
    key = object_hash(identity)
    root = Path(cache_dir); root.mkdir(parents=True, exist_ok=True)
    destination = root / key
    if destination.exists():
        meta = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
        if meta['identity'] != identity or sha256(destination / 'features.parquet') != meta['output_sha256']:
            raise ValueError('feature cache identity/integrity mismatch')
        # Revalidate input identities even on a hit: an alias path is not a hash.
        if sha256(Path(data_path)) != expected_sha256 or (pm_path and sha256(Path(pm_path)) != pm_sha256):
            raise ValueError('cache input identity mismatch')
        frame = _read_prefix(destination / 'features.parquet', end)
        frame.attrs.update(meta['frame_attrs'])
        return frame, meta
    frame = load_inputs(data_path, expected_sha256=expected_sha256, until=end,
                        pm_path=pm_path, pm_sha256=pm_sha256)
    attrs = dict(frame.attrs)
    generated, added = prepare_features(frame, groups=groups, forecast_options=forecast_options, rl_options=rl_options)
    frame = add_price_ratios(generated)
    frame.attrs.update(attrs)
    columns = attrs['base_feature_columns'] + added + [f'price_ratio_{k}' for k in RATIO_WINDOWS] + attrs['pm_feature_columns']
    meta = {'identity': identity, 'cache_key': key, 'feature_columns': columns,
            'pm_feature_columns': attrs['pm_feature_columns'], 'rows': len(frame),
            'max_observation_time': frame.observation_time.max().isoformat(), 'test_rows_materialized': 0,
            'frame_attrs': attrs, 'direction': 'filtered raw prefix -> causal features -> immutable full-prefix cache',
            'pm_raw_values_preserved': True}
    staging = Path(tempfile.mkdtemp(prefix=key + '-', dir=root))
    try:
        frame.to_parquet(staging / 'features.parquet', index=False, compression='zstd')
        meta['output_sha256'] = sha256(staging / 'features.parquet')
        save_json(staging / 'manifest.json', meta)
        try:
            staging.rename(destination)
        except FileExistsError:
            # A compatible concurrent builder won publication. Its output must match our identity.
            existing = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
            if existing['identity'] != identity or existing['output_sha256'] != meta['output_sha256']:
                raise ValueError('concurrent feature cache disagrees')
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return frame, meta
