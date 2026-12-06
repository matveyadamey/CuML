"""Mature chronological calibration, stacking, and native temporal trajectories.

Uses existing Scheduler calendar semantics and existing family adapters rather
than legacy DyadicEnsemble's unweighted/missing-member fallback behavior.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .data import target_column
from .scheduler import Scheduler
from .study import attach_features, mature_train, object_hash, preprocessing_cutoff, require_remote, save_json
from .study_features import fit_transformer, load_features
from .study_models import FittedModel, catboost_settings, fit_event, fit_model, load_model, logistic_fit, training_weights


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def mature_oof(records, cutoff):
    records = records.copy()
    for name in ['observation_time', 'target_known_at', 'base_fit_cutoff']:
        records[name] = pd.to_datetime(records[name])
    if records.base_fit_cutoff.gt(records.observation_time).any():
        raise ValueError('records are not out-of-training chronological predictions')
    cutoff = pd.Timestamp(cutoff)
    return records.loc[records.observation_time.lt(cutoff) & records.target_known_at.le(cutoff)
                       & records.target.isin([0, 1])].copy()


@dataclass
class ProbabilityMap:
    method: str
    state: dict
    proof: dict

    def predict(self, probabilities):
        p = np.asarray(probabilities, dtype=float)
        if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
            raise ValueError('invalid calibration probabilities')
        if self.method == 'raw':
            return p
        if self.method == 'platt':
            return expit(self.state['coef'][0] * logit(p) + self.state['intercept'])
        if self.method == 'isotonic':
            return np.interp(p, self.state['x'], self.state['y'])
        raise ValueError('unknown calibration method')

    def save(self, path):
        payload = {'format_version': 1, 'method': self.method, 'state': self.state, 'proof': self.proof}
        save_json(Path(path), {**payload, 'state_sha256': object_hash(payload)})


def load_map(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    digest = value.pop('state_sha256')
    if object_hash(value) != digest or value.pop('format_version') != 1:
        raise ValueError('calibrator hash/version mismatch')
    return ProbabilityMap(**value)


def fit_probability_map(records, method, cutoff, params):
    require_remote(params.get('runtime', {}))
    frame = mature_oof(records, cutoff)
    if frame.empty or frame.target.nunique() != 2:
        raise ValueError('calibration requires two-class earlier mature OOF records')
    p = frame.p_up.to_numpy(float)
    y = frame.target.to_numpy(int)
    proof = {'cutoff': str(cutoff), 'rows': len(frame), 'max_observation_time': str(frame.observation_time.max()),
             'max_known_at': str(frame.target_known_at.max()), 'row_id_sha256': object_hash(frame.row_id.tolist())}
    weights = training_weights(frame, params.get('horizon', '1d'), {**params, 'cutoff': cutoff})
    if method == 'raw':
        return ProbabilityMap('raw', {}, proof)
    if method == 'platt':
        state = logistic_fit(logit(p).reshape(-1, 1), y, weights, {**params, 'l1_ratio': 0, 'C': 1e6,
                                                                   'solver': 'lbfgs', 'max_iter': 20000})
    elif method == 'isotonic':
        from sklearn.isotonic import IsotonicRegression
        fitted = fit_event(params, 'isotonic-calibration', lambda: IsotonicRegression(out_of_bounds='clip').fit(p, y, sample_weight=weights))
        state = {'x': fitted.X_thresholds_.tolist(), 'y': fitted.y_thresholds_.tolist()}
    else:
        raise ValueError('unknown calibration method')
    return ProbabilityMap(method, state, proof)


def fit_meta(records, columns, cutoff, params, *, gate=False):
    require_remote(params.get('runtime', {}))
    mature = mature_oof(records, cutoff)
    if mature.empty or not np.isfinite(mature[columns].to_numpy()).all():
        raise ValueError('meta requires complete finite mature OOF records for every member')
    target = mature.target.to_numpy(int)
    if gate:
        target = ((mature.p_up.to_numpy() >= .5) == target).astype(int)
    if np.unique(target).size != 2:
        raise ValueError('meta target undefined/single class')
    state = logistic_fit(mature[columns], target, training_weights(mature, params.get('horizon', '1d'), {**params, 'cutoff': cutoff}), params)
    return {'columns': list(columns), 'state': state, 'gate': gate, 'cutoff': str(cutoff),
            'rows': len(mature), 'row_id_sha256': object_hash(mature.row_id.tolist())}


def meta_predict(state, frame):
    x = frame[state['columns']].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError('missing heterogeneous/dyadic member predictions')
    return expit(x @ np.asarray(state['state']['coef']) + state['state']['intercept'])


@dataclass
class CorrectionState:
    base: object
    corrections: list = field(default_factory=list)
    max_members: int = 8

    def add(self, correction):
        if self.max_members < 1:
            raise ValueError('max correction members must be positive')
        if len(self.corrections) >= self.max_members:
            raise RuntimeError('correction capacity requires full base refit, never discard dependent prefix')
        self.corrections.append(correction)

    def reset(self):
        self.corrections.clear()

    def predict(self, base_probability, x, *, rate):
        if not self.corrections:
            return np.asarray(base_probability)
        total = sum(np.asarray(x) @ np.asarray(c['coef']) + c['intercept'] for c in self.corrections)
        return expit(logit(base_probability) + rate * total)


def validate_temporal(arm):
    temporal = arm.get('temporal', {})
    mode = temporal.get('mode', 'frozen')
    if mode not in ('frozen', 'refit', 'append', 'dyadic_mean', 'dyadic_stack', 'corrector'):
        raise ValueError(f'unknown temporal mode {mode}')
    if mode == 'append' and arm['family'] != 'catboost':
        raise ValueError('native append is implemented only for CatBoost; no refit alias')
    if mode != 'frozen' and arm['family'] not in ('catboost', 'lightgbm', 'xgboost', 'logistic', 'logistic_smooth', 'linear_return'):
        raise ValueError('temporal sweep restricted to genuine tabular adapters')
    return temporal


def sample_diversity(frame, spec):
    scheme = spec.get('diversity', 'all')
    if scheme == 'all':
        return frame
    if scheme in ('odd_weeks', 'even_weeks'):
        parity = 1 if scheme == 'odd_weeks' else 0
        return frame.loc[frame.begin.dt.isocalendar().week.astype(int).mod(2).eq(parity)]
    if scheme == 'three_of_five':
        days = spec.get('weekdays')
        if days is None or len(set(days)) != 3 or not set(days).issubset(range(5)):
            raise ValueError('three_of_five requires exactly3 distinct weekdays0..4')
        return frame.loc[frame.begin.dt.dayofweek.isin(days)]
    raise ValueError('unknown diversity arm')


def _fresh_dir(path: Path) -> Path:
    """Unique directory for a checkpoint; repeated fits in one event get a suffix, never overwrite."""
    path = Path(path)
    target, suffix = path, 0
    while target.exists():
        suffix += 1
        target = path.with_name(f'{path.name}-{suffix}')
    target.mkdir(parents=True, exist_ok=False)
    return target


@dataclass
class Member:
    transformer: object
    model: object
    cutoff: str

    def predict(self, context, indices):
        transformed = self.transformer.transform(context)
        frame = attach_features(context.loc[indices], transformed.loc[indices], self.transformer.features)
        return self.model.predict_proba(frame)

    def save(self, path):
        path = _fresh_dir(Path(path))
        self.transformer.save(path / 'features.json')
        self.model.save(path / 'model')
        save_json(path / 'member.json', {'cutoff': self.cutoff})
        self.path = path


def load_member(path):
    path = Path(path)
    return Member(load_features(path / 'features.json'), load_model(path / 'model'),
                  json.loads((path / 'member.json').read_text())['cutoff'])


def fit_member(frame, cutoff, arm, horizon, config, output, *, window_weeks=None):
    train = mature_train(frame, horizon, cutoff)
    temporal = arm.get('temporal', {})
    if window_weeks is not None:
        train = train.loc[train.observation_time.ge(pd.Timestamp(cutoff) - pd.Timedelta(weeks=window_weeks))]
    elif temporal.get('window_weeks'):
        train = train.loc[train.observation_time.ge(pd.Timestamp(cutoff) - pd.Timedelta(weeks=temporal['window_weeks']))]
    train = sample_diversity(train, temporal)
    if train.empty or train[target_column(horizon)].nunique() != 2:
        raise ValueError('temporal mature window lacks a complete two-class training population')
    feature_cutoff = preprocessing_cutoff(arm, train, horizon, cutoff)
    params = {**arm.get('params', {}), 'runtime': config['runtime'], 'cutoff': str(cutoff),
              'threads': config.get('threads', 4), 'events_path': str(Path(output) / 'fit-events.jsonl'),
              'preprocessing_cutoff': str(feature_cutoff)}
    spec = {**config.get('features', {}), **arm.get('features', {}), 'cutoff': str(feature_cutoff),
            'runtime': config['runtime'], 'events_path': params['events_path']}
    context = frame.loc[frame.observation_time.lt(pd.Timestamp(cutoff))]
    transformer = fit_transformer(train, spec, horizon, context=context)
    transformed = transformer.transform(context)
    train_x = attach_features(train, transformed.loc[train.index], transformer.features)
    model = fit_model(arm['family'], train_x, transformer.features, horizon, params, None)
    member = Member(transformer, model, str(cutoff))
    member.save(output)
    return member


def append_member(member, frame, cutoff, arm, horizon, config, output):
    """Real CatBoost continuation with original preprocessing, never silent refit."""
    require_remote(config['runtime'])
    if member.model.family != 'catboost':
        raise ValueError('append requires CatBoost native continuation')
    from catboost import CatBoostClassifier, Pool
    temporal = arm['temporal']
    mature = mature_train(frame, horizon, cutoff)
    mature = mature.loc[mature.observation_time.ge(pd.Timestamp(cutoff) - pd.Timedelta(weeks=temporal.get('window_weeks', 8)))]
    if mature.empty or mature[target_column(horizon)].nunique() != 2:
        raise ValueError('append window lacks both mature classes')
    context = frame.loc[frame.observation_time.lt(pd.Timestamp(cutoff))]
    transformed = member.transformer.transform(context).loc[mature.index]
    params = {**arm.get('params', {}), 'runtime': config['runtime'], 'cutoff': str(cutoff),
              'threads': config.get('threads', 4), 'events_path': str(Path(output) / 'fit-events.jsonl')}
    settings = catboost_settings(params)
    # Genuine CPU continuation avoids unsupported GPU categorical/feature modes;
    # actual CPU eligibility is explicit, never advertised as a GPU fit.
    settings.update(task_type='CPU', iterations=int(temporal.get('append_trees', 3)))
    for name in ('devices', 'gpu_ram_part', 'pinned_memory_size', 'data_partition'):
        settings.pop(name, None)
    before = member.model.estimator.tree_count_
    estimator = fit_event(params, 'catboost-native-append', lambda: CatBoostClassifier(**settings).fit(
        Pool(transformed, mature[target_column(horizon)].to_numpy(int), weight=training_weights(mature, horizon, params)), init_model=member.model.estimator))
    if estimator.tree_count_ <= before:
        raise RuntimeError('native append added no trees')
    model = FittedModel('catboost', member.model.features, horizon, params,
                        {'effective_params': settings, 'trees_before': before, 'trees_after': estimator.tree_count_,
                         'initial_preprocessing_cutoff': member.transformer.training['cutoff']}, estimator)
    result = Member(member.transformer, model, str(cutoff))
    result.save(output)
    return result


@dataclass
class TrajectoryModel:
    members: dict
    meta: dict | None
    corrections: list
    correction_rate: float
    mode: str

    def predict_proba(self, context, indices):
        table = pd.DataFrame({name: member.predict(context, indices) for name, member in self.members.items()}, index=indices)
        p = meta_predict(self.meta, table) if self.meta is not None else table.mean(axis=1).to_numpy()
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError('incomplete saved trajectory members')
        if self.corrections:
            base = next(iter(self.members.values()))
            x = base.transformer.transform(context).loc[indices].to_numpy()
            p = CorrectionState(base, list(self.corrections), len(self.corrections)).predict(p, x, rate=self.correction_rate)
        return p

    def save(self, path):
        from .labels import sha256
        path = _fresh_dir(Path(path))
        for i, member in enumerate(self.members.values()):
            member.save(path / f'member-{i}')
        files = {str(p.relative_to(path)): sha256(p) for p in path.rglob('*') if p.is_file()}
        state = {'format_version': 1, 'names': list(self.members), 'meta': self.meta,
                 'corrections': self.corrections, 'correction_rate': self.correction_rate, 'mode': self.mode, 'files': files}
        save_json(path / 'trajectory-model.json', {**state, 'manifest_sha256': object_hash(state)})


def load_trajectory(path):
    from .labels import sha256
    path = Path(path)
    state = json.loads((path / 'trajectory-model.json').read_text())
    digest = state.pop('manifest_sha256')
    if object_hash(state) != digest or state['format_version'] != 1:
        raise ValueError('trajectory hash/version mismatch')
    for name, digest in state['files'].items():
        file = (path / name).resolve()
        if not file.is_relative_to(path.resolve()) or sha256(file) != digest:
            raise ValueError('trajectory native state hash/path mismatch')
    members = {name: load_member(path / f'member-{i}') for i, name in enumerate(state['names'])}
    return TrajectoryModel(members, state['meta'], state['corrections'], state['correction_rate'], state['mode'])


def run_trajectory(frame, cohort, arm, horizon, start, end, config, output):
    """Prequential trajectory, all model/meta updates gated by label-known-at.

    A training-only warm-up year precedes scored time for honest dyadic stack
    records. Scored output never silently falls back when a member/meta is absent.
    """
    require_remote(config.get('runtime', {}))
    temporal = validate_temporal(arm)
    mode = temporal.get('mode', 'frozen')
    root = Path(output)
    # The study runner already owns this unique case directory; trajectory output lives inside it.
    root.mkdir(parents=True, exist_ok=True)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    warm = start - pd.DateOffset(years=1) if mode == 'dyadic_stack' else start
    interval = pd.DateOffset(months=1) if temporal.get('frequency', 'weekly') == 'monthly' else pd.Timedelta(weeks=1)
    if mode in ('append', 'corrector'):
        scheduler = Scheduler(retrain_every=pd.DateOffset(months=1) if temporal.get('reset_monthly') else None,
                              pretrain_window=None, update_every=pd.Timedelta(days=1))
    else:
        scheduler = Scheduler(retrain_every=None if mode == 'frozen' else interval, pretrain_window=None, update_every=None)
    steps = list(scheduler.steps(warm, end))
    predictions = pd.Series(np.nan, index=cohort.index)
    oof = []
    current, meta, corrections = {}, None, None
    weeks = temporal.get('weeks', [1, 2, 4, 8, 16, 32, 64]) if mode.startswith('dyadic') else [None]
    for number, step in enumerate(steps):
        stop = steps[number + 1].time if number + 1 < len(steps) else end
        event_root = root / f'event-{number:05d}'
        event_root.mkdir()
        if step.action == 'pretrain' or not current:
            current = {week: fit_member(frame, step.time, arm, horizon, config, event_root / str(week), window_weeks=week) for week in weeks}
            if mode == 'corrector':
                corrections = CorrectionState(current[None], max_members=int(temporal.get('max_corrections', 8)))
        elif mode == 'append':
            current[None] = append_member(current[None], frame, step.time, arm, horizon, config, event_root / 'append')
        elif mode == 'corrector' and len(corrections.corrections) >= corrections.max_members:
            current[None] = fit_member(frame, step.time, arm, horizon, config, event_root / 'capacity-full-refit')
            corrections = CorrectionState(current[None], max_members=corrections.max_members)
        elif mode == 'corrector':
            from sklearn.linear_model import Ridge
            mature = mature_train(frame, horizon, step.time)
            mature = mature.loc[mature.observation_time.ge(step.time - pd.Timedelta(weeks=temporal.get('window_weeks', 8)))]
            context = frame.loc[frame.observation_time.lt(step.time)]
            x = corrections.base.transformer.transform(context).loc[mature.index]
            base_p = corrections.base.predict(context, mature.index)
            current_p = corrections.predict(base_p, x.to_numpy(), rate=float(temporal.get('corrector_rate', .1)))
            residual = mature[target_column(horizon)].to_numpy(float) - current_p
            params = {**arm.get('params', {}), 'events_path': str(event_root / 'fit-events.jsonl'), 'cutoff': str(step.time)}
            correction = fit_event(params, 'bounded-gradient-corrector', lambda: Ridge(alpha=float(temporal.get('corrector_l2', 10))).fit(
                                   x, residual, sample_weight=training_weights(mature, horizon, params)))
            corrections.add({'coef': correction.coef_.tolist(), 'intercept': float(correction.intercept_)})
        context = frame.loc[frame.observation_time.lt(stop)]
        block = frame.loc[frame.observation_time.ge(step.time) & frame.observation_time.lt(stop)]
        if block.empty:
            continue
        columns = [f'p_up_{w}w' for w in weeks]
        table = pd.DataFrame({column: current[week].predict(context, block.index) for week, column in zip(weeks, columns)}, index=block.index)
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError('incomplete temporal member probabilities; no missing-member mean fallback')
        if mode == 'dyadic_stack':
            if oof:
                records = pd.concat(oof, ignore_index=True)
                matured = mature_oof(records, step.time)
                if matured.target.nunique() == 2 and len(matured) >= int(temporal.get('min_meta_rows', 200)):
                    meta = fit_meta(records, columns, step.time, {**arm.get('params', {}), 'runtime': config['runtime'],
                                    'horizon': horizon, 'events_path': str(event_root / 'fit-events.jsonl')})
            if meta is None and stop > start:
                raise ValueError('dyadic stack has no mature earlier OOF meta; scored fallback forbidden')
            p = meta_predict(meta, table) if meta is not None else table.mean(axis=1).to_numpy()
        else:
            p = table.mean(axis=1).to_numpy()
        if mode == 'corrector' and corrections.corrections:
            x = corrections.base.transformer.transform(context).loc[block.index].to_numpy()
            p = corrections.predict(p, x, rate=float(temporal.get('corrector_rate', .1)))
        records = block[['ticker', 'begin', 'observation_time', f'target_known_at_{horizon}', target_column(horizon)]].rename(
            columns={f'target_known_at_{horizon}': 'target_known_at', target_column(horizon): 'target'})
        records = records.join(table).assign(p_up=p, base_fit_cutoff=step.time, row_id=[str(i) for i in block.index])
        oof.append(records)
        selected = cohort.index.intersection(block.index)
        predictions.loc[selected] = pd.Series(p, index=block.index).loc[selected]
        save_json(event_root / 'trajectory.json', {'time': str(step.time), 'action': step.action, 'mode': mode,
                  'stop': str(stop), 'member_cutoffs': {str(k): v.cutoff for k, v in current.items()}, 'meta': meta,
                  'corrections': corrections.corrections if corrections else [], 'scored_rows': len(selected)})
        checkpoint = TrajectoryModel(dict(zip(columns, current.values())), meta,
                                     list(corrections.corrections) if corrections else [],
                                     float(temporal.get('corrector_rate', .1)), mode)
        checkpoint.save(event_root / 'checkpoint')
        replay = load_trajectory(event_root / 'checkpoint').predict_proba(context, block.index)
        if not np.allclose(p, replay, atol=1e-12, rtol=0):
            raise ValueError('trajectory native checkpoint reload mismatch')
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError('temporal trajectory missing locked cohort rows')
    checkpoint.save(root / 'final')
    return predictions.to_numpy()
