"""Frozen prior-history teachers and signed raw-logit cross-family SHAP.

No teacher sees a consumer label, no cyclic teacher inputs, no SHAP selection.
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

from ..data import target_column
from ..labels import sha256
from .data_features import Preprocessor, _cutoff, label_weights, mature_rows, stable_row_ids
from .models import fit_initial, load_model
from .runtime import object_hash, require_remote, save_json


FLOAT32_PRECISION_POLICY = {
    'version': 'signed-shap-float32-rounding-v1',
    'storage_dtype': 'float32',
    'validation_dtype': 'float64',
    'unit_roundoff': float(np.finfo(np.float32).eps / 2),
    'subnormal_absolute_bound': float(np.nextafter(np.float32(0), np.float32(1))),
    'native_additivity_atol': 1e-8,
    'native_additivity_rtol': 1e-8,
    'margin_bound': '1e-8+1e-8*abs(raw)+u32*sum(abs(phi64))+p*tiny32+8*eps64*p*(sum(abs(phi64))+abs(base)+abs(raw))',
    'prediction_replay_atol': 1e-8,
}


def _stored_precision(phi, base, raw, stored):
    """Check actual stored values with O(chunk_rows) validation scratch.

    Round-to-nearest float32 contributes at most u32*abs(phi) per normal
    contribution, plus a conservative smallest-subnormal absolute allowance.
    Sum that bound per row in float64, adding the unchanged native additivity
    tolerance and conservative float64 accumulation allowance. This is a
    SHAP-cache representation bound, never a relaxed prediction replay bound.
    """
    if (phi.ndim != 2 or stored.shape != phi.shape or stored.dtype != np.float32
            or np.shape(base) != (len(phi),) or np.shape(raw) != (len(phi),)):
        raise ValueError('float32 signed SHAP validation schema mismatch')
    if not np.isfinite(base).all() or not np.isfinite(raw).all():
        raise ValueError('teacher base and actual raw margins must be finite')
    u = FLOAT32_PRECISION_POLICY['unit_roundoff']
    tiny = FLOAT32_PRECISION_POLICY['subnormal_absolute_bound']
    sum_abs = np.zeros(len(phi), dtype=np.float64)
    max_phi_error = 0.
    for j in range(phi.shape[1]):
        reference, actual = phi[:, j], stored[:, j]
        if not np.isfinite(reference).all() or not np.isfinite(actual).all():
            raise ValueError('stored and native signed SHAP contributions must be finite')
        magnitude = np.abs(reference)
        error = np.abs(actual - reference)
        if np.any(error > u * magnitude + tiny):
            raise ValueError('stored signed SHAP exceeds float32 per-contribution rounding bound')
        sum_abs += magnitude
        max_phi_error = max(max_phi_error, float(error.max(initial=0.)))
    p = phi.shape[1]
    margin_error = np.abs(stored.sum(axis=1, dtype=np.float64) + base - raw)
    bound = (1e-8 + 1e-8 * np.abs(raw) + u * sum_abs + p * tiny
             + 8 * np.finfo(np.float64).eps * p * (sum_abs + np.abs(base) + np.abs(raw)))
    if np.any(margin_error > bound):
        raise ValueError('stored float32 signed SHAP reconstructed margin exceeds its rounding bound')
    return {
        'max_abs_phi_error': max_phi_error,
        'max_abs_margin_error': float(margin_error.max(initial=0.)),
        'max_margin_error_bound': float(bound.max(initial=0.)),
        'max_margin_bound_ratio': float(np.max(margin_error / bound, initial=0.)),
    }


@dataclass
class TeacherPair:
    transform: Preprocessor
    cb: object
    lr: object
    background: np.ndarray
    metadata: dict

    @property
    def feature_names(self):
        return self.transform.feature_names

    def raw_predict(self, frame, family):
        X = self.transform.transform(frame)
        if family == 'lr':
            return self.lr.logits(X)
        if family == 'cb':
            return np.asarray(self.cb.predict(X, prediction_type='RawFormulaVal',
                thread_count=int(self.metadata['cb_params']['thread_count'])), dtype=float).reshape(-1)
        raise ValueError(f'unknown teacher family: {family}')

    def _explain_array(self, X, family, *, return_raw=False):
        if family == 'lr':
            phi = (X - self.background) * self.lr.theta
            base = np.full(len(X), self.lr.bias + self.background @ self.lr.theta)
            raw = self.lr.logits(X)
        elif family == 'cb':
            from catboost import Pool
            threads = int(self.metadata['cb_params']['thread_count'])
            pool = Pool(X, feature_names=self.feature_names, thread_count=threads)
            values = np.asarray(self.cb.get_feature_importance(
                pool, type='ShapValues', thread_count=threads), dtype=float)
            if values.shape != (len(X), X.shape[1] + 1):
                raise ValueError('native CatBoost SHAP schema differs from frozen teacher')
            phi, base = values[:, :-1], values[:, -1]
            raw = np.asarray(self.cb.predict(pool, prediction_type='RawFormulaVal',
                                             thread_count=threads), dtype=float).reshape(-1)
        else:
            raise ValueError(f'unknown teacher family: {family}')
        if not np.isfinite(phi).all() or not np.isfinite(base).all() or not np.isfinite(raw).all():
            raise ValueError('teacher signed SHAP, base and actual raw margins must be finite')
        if not np.allclose(phi.sum(axis=1) + base, raw, atol=1e-8, rtol=1e-8):
            raise ValueError('teacher signed raw-logit SHAP additivity failed')
        return (phi, base, raw) if return_raw else (phi, base)

    def explain(self, frame, family, chunk_size=4096):
        if frame.observation_time.lt(pd.Timestamp(self.metadata['cutoff'])).any():
            raise ValueError('consumer SHAP rows precede frozen teacher cutoff')
        if chunk_size < 1:
            raise ValueError('positive SHAP chunk size required')
        phi = np.empty((len(frame), len(self.feature_names)), dtype='float64')
        base = np.empty(len(frame), dtype='float64')
        for start in range(0, len(frame), chunk_size):
            stop = min(start + chunk_size, len(frame))
            X = self.transform.transform(frame.iloc[start:stop])
            phi[start:stop], base[start:stop] = self._explain_array(X, family)
        return phi, base

    def augment(self, frame, consumer_family, chunk_size=4096):
        cutoff = pd.Timestamp(self.metadata['cutoff'])
        if frame.observation_time.lt(cutoff).any():
            raise ValueError('consumer SHAP rows precede frozen teacher cutoff')
        if consumer_family not in ('lr', 'cb'):
            raise ValueError('cross-family consumer must be lr or cb')
        teacher_family = 'cb' if consumer_family == 'lr' else 'lr'
        names = [f'shap_{teacher_family}__{name}' for name in self.feature_names]
        if any(c.startswith(('shap_cb__', 'shap_lr__')) for c in frame):
            raise ValueError('teacher inputs may not contain cyclic or duplicate SHAP columns')
        if chunk_size < 1:
            raise ValueError('positive SHAP chunk size required')
        # One float32 output allocation; only one bounded float64 explanation block.
        values = np.empty((len(frame), len(names)), dtype='float32')
        precision = {'policy': dict(FLOAT32_PRECISION_POLICY), 'chunks': 0, 'rows': len(frame),
                     'max_abs_phi_error': 0., 'max_abs_margin_error': 0.,
                     'max_margin_error_bound': 0., 'max_margin_bound_ratio': 0.}
        for start in range(0, len(frame), chunk_size):
            stop = min(start + chunk_size, len(frame))
            X = self.transform.transform(frame.iloc[start:stop])
            phi, base, raw = self._explain_array(X, teacher_family, return_raw=True)
            values[start:stop] = phi
            measured = _stored_precision(phi, base, raw, values[start:stop])
            precision['chunks'] += 1
            for key, value in measured.items():
                precision[key] = max(precision[key], value)
        out = pd.concat([frame, pd.DataFrame(values, index=frame.index, columns=names)], axis=1)
        out.attrs.update(frame.attrs)
        out.attrs['teacher_transform'] = {'teacher_identity': self.metadata['identity'],
            'consumer_family': consumer_family, 'source_family': teacher_family,
            'teacher_cutoff': self.metadata['cutoff'], 'schema_hash': object_hash(names),
            'precision': precision,
            'direction': f'frozen_{teacher_family}_teacher -> signed_SHAP -> final_{consumer_family}'}
        return out

    def save(self, directory):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        self.transform.save(directory / 'transform.json')
        self.lr.save(directory / 'lr')
        self.cb.save_model(str(directory / 'cb.cbm'))
        save_json(directory / 'background.json', self.background.tolist())
        checksums = {str(p.relative_to(directory)): sha256(p) for p in
                     [directory / 'transform.json', directory / 'background.json',
                      directory / 'lr' / 'model.json', directory / 'cb.cbm']}
        save_json(directory / 'teacher.json', {'metadata': self.metadata, 'checksums': checksums})

    @classmethod
    def load(cls, directory):
        from catboost import CatBoostClassifier
        directory = Path(directory)
        state = json.loads((directory / 'teacher.json').read_text(encoding='utf-8'))
        for relative, expected in state['checksums'].items():
            if sha256(directory / relative) != expected:
                raise ValueError(f'teacher checkpoint integrity mismatch: {relative}')
        cb = CatBoostClassifier(); cb.load_model(str(directory / 'cb.cbm'))
        return cls(Preprocessor.load(directory / 'transform.json'), cb, load_model(directory / 'lr'),
                   np.asarray(json.loads((directory / 'background.json').read_text(encoding='utf-8')), dtype=float),
                   state['metadata'])


def fit_teachers(frame, columns, *, horizon, teacher_start, pretrain_start, params, runtime, output=None):
    require_remote(runtime)
    from catboost import CatBoostClassifier, Pool
    if any(c.startswith(('shap_cb__', 'shap_lr__')) for c in columns):
        raise ValueError('teacher may only learn source predictors and price ratios, never SHAP')
    pretrain_start = _cutoff(pretrain_start)
    train = mature_rows(frame, horizon, pretrain_start, teacher_start)
    if len(train) < int(params.get('min_rows', 1000)):
        raise ValueError('insufficient mature teacher rows')
    if train.observation_time.max() - train.observation_time.min() < pd.Timedelta(days=float(params.get('min_days', 180))):
        raise ValueError('insufficient teacher chronological prehistory')
    if train[target_column(horizon)].nunique() != 2:
        raise ValueError('teacher needs both classes before pretrain starts')
    transform = Preprocessor.fit(train, columns, cutoff=pretrain_start, horizon=horizon)
    X = transform.transform(train)
    y = train[target_column(horizon)].to_numpy(dtype=float)
    w = label_weights(train, horizon)
    cb_params = {'iterations': 300, 'depth': 6, 'learning_rate': .05, 'l2_leaf_reg': 10,
                 'loss_function': 'Logloss', 'random_seed': 42, 'thread_count': 2,
                 'task_type': 'CPU', 'allow_writing_files': False, 'verbose': False}
    cb_params.update(params.get('cb', {}))
    # No eval_set: teachers cannot tune on their consumer rows.
    if int(cb_params['thread_count']) < 1:
        raise ValueError('teacher thread_count must be a positive leased limit')
    cb = CatBoostClassifier(**cb_params)
    cb.fit(Pool(X, label=y, weight=w, feature_names=transform.feature_names,
                thread_count=int(cb_params['thread_count'])))
    lr_params = {'alpha': .00105, 'rho': .5, 'pretrain_steps': 500, 'eta_start': .1, 'tol': 1e-6}
    lr_params.update(params.get('lr', {})); lr_params['gamma'] = 0.
    lr = fit_initial('lr', X, y, w, pairs=np.empty((0, 2), dtype='int64'), params=lr_params,
                     runtime=runtime, feature_names=transform.feature_names)
    background = X.mean(axis=0)
    model_response = np.asarray(cb.predict(X, prediction_type='RawFormulaVal',
        thread_count=int(cb_params['thread_count'])), dtype='float64')
    response_hash = hashlib.sha256(memoryview(model_response)).hexdigest()
    metadata = {'horizon': horizon, 'teacher_start': pd.Timestamp(teacher_start).isoformat(),
                'cutoff': pd.Timestamp(pretrain_start).isoformat(), 'rows': len(train),
                'max_observation_time': train.observation_time.max().isoformat(),
                'max_known_at': train[f'target_known_at_{horizon}'].max().isoformat(),
                'fit_row_id_sha256': object_hash(train.row_id.tolist() if 'row_id' in train else stable_row_ids(train)),
                'transform': transform.metadata, 'cb_params': cb_params, 'lr_params': lr_params,
                'transform_state_sha256': object_hash({'columns': transform.columns, 'states': transform.states,
                    'feature_names': transform.feature_names}),
                'background_sha256': hashlib.sha256(memoryview(background)).hexdigest(),
                'strict_maturity': 'observation_time<T0 AND target_known_at<T0',
                'cb_training_margin_sha256': response_hash,
                'lr_coefficients_sha256': object_hash({'theta': lr.theta.tolist(), 'bias': lr.bias}),
                'source_hashes': {p.name: sha256(p) for p in [Path(__file__), Path(__file__).with_name('models.py'),
                                  Path(__file__).with_name('losses.py'), Path(__file__).with_name('data_features.py')]},
                'versions': {p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'catboost')},
                'direction': 'strict prior teacher labels -> frozen transform/background -> individual-member pretrain/Walk-forward/released-test'}
    metadata['identity'] = object_hash(metadata)
    pair = TeacherPair(transform, cb, lr, background, metadata)
    if output is not None:
        pair.save(output)
    return pair


def cached_augment(pair, frame, consumer_family, cache_dir, *, dataset_hash, fold_id, chunk_size=4096):
    if frame.observation_time.lt(pd.Timestamp(pair.metadata['cutoff'])).any():
        raise ValueError('consumer SHAP rows precede frozen teacher cutoff')
    if consumer_family not in ('lr', 'cb'):
        raise ValueError('cross-family consumer must be lr or cb')
    if any(c.startswith(('shap_cb__', 'shap_lr__')) for c in frame):
        raise ValueError('teacher inputs may not contain cyclic or duplicate SHAP columns')
    ids = frame.row_id.tolist() if 'row_id' in frame else stable_row_ids(frame)
    identity = {'dataset_hash': dataset_hash, 'fold_id': fold_id, 'horizon': pair.metadata['horizon'],
                'teacher_hash': pair.metadata['identity'], 'feature_schema_hash': pair.transform.metadata['feature_schema_hash'],
                'row_ids_hash': object_hash(ids), 'consumer_family': consumer_family,
                'source_sha256': sha256(Path(__file__)), 'teacher_cutoff': pair.metadata['cutoff']}
    key = object_hash(identity)
    root = Path(cache_dir); root.mkdir(parents=True, exist_ok=True)
    destination = root / key
    if destination.exists():
        meta = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
        if meta['identity'] != identity or sha256(destination / 'shap.parquet') != meta['output_sha256']:
            raise ValueError('teacher SHAP cache identity/integrity mismatch')
        values = pd.read_parquet(destination / 'shap.parquet')
        if values.row_id.tolist() != ids:
            raise ValueError('SHAP cache row alignment mismatch')
        if list(values.columns) != meta['feature_columns'] + ['row_id']:
            raise ValueError('SHAP cache feature order mismatch')
        block = values.drop(columns='row_id').set_axis(frame.index)
        for column in block:
            if block[column].dtype != np.dtype('float32') or not np.isfinite(block[column].to_numpy()).all():
                raise ValueError('SHAP cache must preserve finite float32 signed contributions')
        out = pd.concat([frame, block], axis=1)
        out.attrs.update(frame.attrs)
        out.attrs['teacher_transform'] = meta['teacher_transform']
        return out, meta
    augmented = pair.augment(frame, consumer_family, chunk_size=chunk_size)
    names = [c for c in augmented if c not in frame]
    staging = Path(tempfile.mkdtemp(prefix=key + '-', dir=root))
    try:
        block = augmented[names].copy(deep=False)
        block = block.assign(row_id=ids)
        block.to_parquet(staging / 'shap.parquet', index=False, compression='zstd')
        meta = {'identity': identity, 'feature_columns': names, 'rows': len(frame),
                'output_sha256': sha256(staging / 'shap.parquet'),
                'teacher_transform': augmented.attrs['teacher_transform'],
                'direction': augmented.attrs['teacher_transform']}
        save_json(staging / 'manifest.json', meta)
        try:
            staging.rename(destination)
        except FileExistsError:
            existing = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
            if existing['identity'] != identity or existing['output_sha256'] != meta['output_sha256']:
                raise ValueError('concurrent SHAP cache disagrees')
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return augmented, meta
