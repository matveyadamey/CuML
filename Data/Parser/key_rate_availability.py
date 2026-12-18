"""Causal key-rate repair using official release events, not candle jumps.

Input/output timestamps are naive Moscow wall time. Registry timestamps may be
conservative upper bounds, not asserted publication instants. Original files are
never written. The caller supplies complete permitted antecedent context.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ALGORITHM_VERSION = 'key-rate-event-availability-v1'
MUTABLE_COLUMNS = ['key_rate_pct', 'key_rate_source_date', 'key_rate_available_from',
                   'key_rate_age_hours', 'key_rate_is_missing']
REGISTRY_PATH = Path(__file__).with_name('key_rate_releases.json')


class KeyRateAvailabilityBlocked(ValueError):
    """Unknown release, contradictory versions or missing antecedent context."""


def load_release_registry(path=None):
    data = json.loads(Path(path or REGISTRY_PATH).read_text(encoding='utf-8'))
    if not isinstance(data, list) or not data:
        raise KeyRateAvailabilityBlocked('key-rate release registry must be a nonempty top-level list')
    return data


def _identity(entries, registry_file_sha256=None):
    payload = json.dumps(entries, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(',', ':')).encode()
    return {'algorithm_version': ALGORITHM_VERSION,
            'registry_canonical_sha256': hashlib.sha256(payload).hexdigest(),
            'registry_file_sha256': registry_file_sha256,
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def correction_identity(releases=None):
    if releases is not None:
        return _identity(releases)
    payload = REGISTRY_PATH.read_bytes()
    entries = json.loads(payload)
    return _identity(entries, hashlib.sha256(payload).hexdigest())


def _timestamp(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert('Europe/Moscow').tz_localize(None)
    return stamp


def _calendar(releases):
    entries = []
    for item in releases:
        if not isinstance(item, dict) or not all(item.get(k) for k in
                ('effective_date', 'published_at_msk', 'url', 'basis')):
            raise KeyRateAvailabilityBlocked('release requires effective_date, published_at_msk, url and basis')
        date = _timestamp(item['effective_date']).normalize()
        effective = _timestamp(item.get('effective_at_msk', date))
        if effective.normalize() != date:
            raise KeyRateAvailabilityBlocked('intraday effective timestamp must belong to effective_date')
        bound = _timestamp(item['published_at_msk'])
        entries.append({'date': date, 'effective': effective, 'release': bound,
                        'available': max(effective, bound), 'basis': item['basis'], 'url': item['url']})
    calendar = pd.DataFrame(entries).sort_values('date', kind='stable').reset_index(drop=True)
    if calendar.date.duplicated().any():
        raise KeyRateAvailabilityBlocked('duplicate release effective date')
    return calendar


def correct_key_rate_prefix(frame, releases=None, *, cutoff=None):
    """Return a corrected copy and audit, preserving rows/schema/order/dtypes.

    Repeated daily source dates retain their original metadata unless their
    availability precedes the event bound. Before that bound the latest globally
    known source observation (all five fields) is carried, not a ticker-local
    prior row. Unregistered changes block; they are never assigned midnight.
    """
    if releases is None:
        payload = REGISTRY_PATH.read_bytes()
        registry = json.loads(payload)
        registry_file_sha = hashlib.sha256(payload).hexdigest()
    else:
        registry, registry_file_sha = releases, None
    if not isinstance(registry, list) or not registry:
        raise KeyRateAvailabilityBlocked('key-rate registry must be a nonempty top-level list')
    identity = _identity(registry, registry_file_sha)
    audit = {**identity, 'status': 'PASS', 'rows': len(frame), 'changed_rows': 0,
             'changed_cells': 0, 'changed_by_column': {c: 0 for c in MUTABLE_COLUMNS},
             'mutable_columns': MUTABLE_COLUMNS.copy(), 'events': [], 'blocked_changes': []}
    if 'key_rate_pct' not in frame:
        audit['status'] = 'SKIPPED_NO_KEY_RATE'
        return frame, audit
    missing = set(MUTABLE_COLUMNS + ['observation_time']) - set(frame)
    if missing:
        raise KeyRateAvailabilityBlocked(f'incomplete raw key-rate schema: {sorted(missing)}')
    if not frame.columns.is_unique or not frame.index.is_unique:
        raise KeyRateAvailabilityBlocked('correction requires unique columns/index')
    obs = pd.to_datetime(frame.observation_time)
    if cutoff is not None and not obs.lt(_timestamp(cutoff)).all():
        raise KeyRateAvailabilityBlocked('input crosses caller-authorized cutoff; correction never filters rows')
    if obs.isna().any():
        raise KeyRateAvailabilityBlocked('missing observation timestamp')
    calendar = _calendar(registry)
    revision_column = 'key_rate_revision_observed_at'
    source_columns = MUTABLE_COLUMNS[:3] + ([revision_column] if revision_column in frame else [])
    source = frame[source_columns].copy()
    source['_obs'] = obs.to_numpy()
    source = source.loc[source.key_rate_pct.notna()]
    if source.empty:
        return frame.copy(), audit
    source['key_rate_source_date'] = pd.to_datetime(source.key_rate_source_date)
    source['key_rate_available_from'] = pd.to_datetime(source.key_rate_available_from)
    if source[MUTABLE_COLUMNS[1:3]].isna().any().any():
        raise KeyRateAvailabilityBlocked('rate value without source date/availability')
    if not np.isfinite(source.key_rate_pct.to_numpy(dtype=float)).all():
        raise KeyRateAvailabilityBlocked('nonfinite rate value')
    source['_day'] = source.key_rate_source_date.dt.normalize()
    dates = calendar.date.to_numpy(dtype='datetime64[ns]')
    event = np.searchsorted(dates, source['_day'].to_numpy(dtype='datetime64[ns]'), side='right') - 1
    if (event < 0).any():
        raise KeyRateAvailabilityBlocked('rate source predates the first verified release event')
    source['_event'] = event
    conflicts = source.groupby(['key_rate_source_date', 'key_rate_available_from']).key_rate_pct.nunique()
    if conflicts.gt(1).any():
        raise KeyRateAvailabilityBlocked('conflicting key-rate values for the same source date/availability')
    bound = calendar.available.iloc[event].set_axis(source.index)
    source['_bound'] = bound
    clocks = [source.key_rate_available_from, source.key_rate_source_date, bound]
    if revision_column in source:
        source[revision_column] = pd.to_datetime(source[revision_column])
        clocks.append(source[revision_column])
    source['_available'] = pd.concat(clocks, axis=1).max(axis=1)
    for idx, group in source.groupby('_event', sort=True):
        first_day = group['_day'].min()
        baseline = group.loc[group['_day'].eq(first_day)].sort_values('_available', kind='stable')
        initial = baseline.key_rate_pct.iloc[0]
        # Non-midnight availability alone is not evidence of a source revision.
        # Only an explicitly observed rate-source revision can add a new version.
        changed = group.key_rate_pct.ne(initial)
        confirmed_revision = (group[revision_column].notna()
            & group.key_rate_available_from.ge(group[revision_column])
            & group[revision_column].gt(group['_day'])) if revision_column in group else pd.Series(False, index=group.index)
        unregistered = changed & ~confirmed_revision
        if unregistered.any():
            days = sorted(group.loc[unregistered, '_day'].dt.strftime('%Y-%m-%d').unique().tolist())
            raise KeyRateAvailabilityBlocked(f'unregistered key-rate change inside release interval: {days}')
        item = calendar.iloc[int(idx)]
        audit['events'].append({'effective_date': item.date.isoformat(),
            'effective_at': item.effective.isoformat(), 'published_at_bound': item.release.isoformat(),
            'available_bound': item.available.isoformat(), 'basis': item.basis, 'url': item.url})
    # Compute repairs on ORIGINAL row metadata. Existing source NaNs, flags and
    # ordinals are never filled merely because an earlier observation exists.
    original_source = pd.to_datetime(frame.key_rate_source_date)
    original_available = pd.to_datetime(frame.key_rate_available_from)
    target_available = original_available.copy()
    target_available.loc[source.index] = source['_available']
    has_value = frame.key_rate_pct.notna()
    need_bound = has_value & target_available.gt(original_available)
    not_yet_known = has_value & target_available.gt(obs)
    version_keys = ['key_rate_source_date', 'key_rate_available_from', 'key_rate_pct']
    first_observed = source.groupby(version_keys, sort=False)['_obs'].transform('min')
    # A prior source state must actually occur in the permitted antecedent rows,
    # not exist solely in a later candle whose stale source metadata looks old.
    # This lookup clock never replaces the true source availability metadata.
    source['_query_available'] = pd.concat([source['_available'], first_observed], axis=1).max(axis=1)
    source = source.drop_duplicates(version_keys)
    source = source.sort_values(['_query_available', 'key_rate_source_date'], kind='stable')
    source = source.loc[source.key_rate_source_date.eq(source.key_rate_source_date.cummax())]
    source = source.drop_duplicates('_query_available', keep='last')
    query = pd.DataFrame({'_obs': obs.to_numpy(), '_position': np.arange(len(frame))}).sort_values('_obs', kind='stable')
    columns = ['_query_available', '_available', 'key_rate_pct', 'key_rate_source_date']
    aligned = pd.merge_asof(query, source[columns].sort_values('_query_available'),
                            left_on='_obs', right_on='_query_available', direction='backward')
    aligned = aligned.sort_values('_position', kind='stable')
    delayed_positions = np.flatnonzero(not_yet_known.to_numpy())
    replacement = {name: frame[name].to_numpy(copy=True) for name in MUTABLE_COLUMNS}
    # Once released, only premature availability metadata needs adjustment.
    replacement['key_rate_available_from'][need_bound.to_numpy()] = target_available.loc[need_bound].to_numpy()
    if len(delayed_positions):
        selected = aligned.iloc[delayed_positions]
        missing_previous = selected.key_rate_pct.isna().to_numpy()
        original_events = np.searchsorted(dates, original_source.iloc[delayed_positions].dt.normalize().to_numpy(dtype='datetime64[ns]'), side='right') - 1
        if np.any(missing_previous & (original_events > 0)):
            raise KeyRateAvailabilityBlocked('missing antecedent key-rate context before delayed release')
        replacement['key_rate_pct'][delayed_positions] = selected.key_rate_pct.to_numpy()
        replacement['key_rate_source_date'][delayed_positions] = selected.key_rate_source_date.to_numpy()
        replacement['key_rate_available_from'][delayed_positions] = selected['_available'].to_numpy()
        replacement['key_rate_age_hours'][delayed_positions] = (
            obs.iloc[delayed_positions].to_numpy() - selected.key_rate_source_date.to_numpy()) / np.timedelta64(1, 'h')
        replacement['key_rate_is_missing'][delayed_positions] = missing_previous
    changed_rows = np.zeros(len(frame), dtype=bool)
    for name in MUTABLE_COLUMNS:
        old = frame[name].reset_index(drop=True)
        new = pd.Series(replacement[name], dtype=old.dtype)
        different = ~(old.eq(new) | (old.isna() & new.isna()))
        audit['changed_by_column'][name] = int(different.sum())
        changed_rows |= different.to_numpy(dtype=bool)
    audit['changed_rows'] = int(changed_rows.sum())
    audit['changed_cells'] = sum(audit['changed_by_column'].values())
    if audit['changed_rows'] and any(c.startswith(('mx_', 'mix_')) for c in frame):
        raise KeyRateAvailabilityBlocked('correct raw source before rebuilding existing mx_/mix_ derivatives')
    out = frame.copy(deep=False)
    for name in MUTABLE_COLUMNS:
        out[name] = pd.Series(replacement[name], index=frame.index, dtype=frame[name].dtype)
    out.attrs.update(frame.attrs)
    out.attrs['key_rate_correction'] = audit
    return out, audit
