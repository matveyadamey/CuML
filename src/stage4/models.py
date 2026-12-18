"""Proximal Elastic Net and real external one-tree CatBoost gradient boosting.

Neither family replaces TS/UPD by an evaluation metric. All learned operations,
including tiny fits, require explicit authorization.
"""
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .losses import (coalesced_union, objective_from_logits, sigmoid,
                     smooth_objective_grad, union_objective_grad, _data)
from .runtime import require_remote, save_json
from ..labels import sha256


def _design(X, y, w, pairs):
    X = np.asarray(X, dtype='float64')
    if X.ndim != 2 or not X.shape[1] or not np.isfinite(X).all():
        raise ValueError('finite nonempty two-dimensional frozen design required')
    y, w, pairs = _data(y, w, pairs, len(X))
    if np.unique(y).size != 2:
        raise ValueError('learned fit requires both classes; caller must preserve pending labels')
    return X, y, w, pairs


def _anchor(anchor, p):
    result = np.asarray(anchor, dtype='float64')
    if result.ndim != 2 or result.shape[1] != p or not len(result) or not np.isfinite(result).all():
        raise ValueError('nonempty finite anchor with frozen feature schema required')
    return result


def _diagnostics(before, after, before_parts, after_parts, old, new, steps, iterations, gradient_norm, trees, started, stop):
    delta = np.asarray(new) - np.asarray(old)
    stationary = stop in ('stationary_proximal_step', 'zero_gradient')
    return {'status': 'updated' if steps else ('converged_noop' if stationary else 'no_descent'), 'stop_reason': stop,
            'accepted_steps': len(steps), 'loss_before': float(before), 'loss_after': float(after),
            'components_before': before_parts, 'components_after': after_parts,
            'anchor_mean_abs_delta': float(np.abs(delta).mean()) if len(delta) else 0.,
            'anchor_rms_delta': float(np.sqrt(np.mean(delta ** 2))) if len(delta) else 0.,
            'anchor_p95_abs_delta': float(np.quantile(np.abs(delta), .95)) if len(delta) else 0.,
            'anchor_direction_flip_rate': float(np.mean((np.asarray(new) >= .5) != (np.asarray(old) >= .5))) if len(delta) else 0.,
            'gradient_norm': float(gradient_norm), 'step_sizes': steps, 'iterations': iterations,
            'tree_count': trees, 'elapsed_seconds': time.perf_counter() - started}


def _fit_parameters(params, initial):
    """Freeze explicit pretrain/online optimizer conventions per member."""
    values = dict(params)
    values.setdefault('alpha', .00105)
    values.setdefault('rho', .5)
    values.setdefault('gamma', 0.)
    values.setdefault('lambda', 1.)
    for name in ('alpha', 'rho', 'gamma', 'lambda'):
        if not np.isfinite(float(values[name])):
            raise ValueError(f'nonfinite model parameter {name}')
    if float(values['alpha']) < 0 or not 0 <= float(values['rho']) <= 1 or float(values['gamma']) < 0:
        raise ValueError('invalid Elastic Net/TS parameters')
    if not initial and float(values['lambda']) <= 0:
        raise ValueError('all incremental arms require strictly positive lambda')
    if int(values.get('max_backtracks', 24)) < 1:
        raise ValueError('positive backtracking budget required')
    if int(values.get('threads', 1)) < 1:
        raise ValueError('positive leased native thread count required')
    return values


def _names(names, p):
    result = list(names) if names is not None else [f'x{i}' for i in range(p)]
    if len(result) != p or len(set(result)) != p:
        raise ValueError('feature names must be unique and aligned with frozen design')
    return result


@dataclass
class LogisticModel:
    theta: np.ndarray
    bias: float
    feature_names: list
    params: dict = field(default_factory=dict)
    last_diagnostics: dict = field(default_factory=dict)

    def logits(self, X):
        X = np.asarray(X, dtype='float64')
        if X.ndim != 2 or X.shape[1] != len(self.theta):
            raise ValueError('frozen LR feature schema mismatch')
        return X @ self.theta + self.bias

    def predict_proba(self, X):
        return sigmoid(self.logits(X))

    def clone(self):
        return LogisticModel(self.theta.copy(), self.bias, self.feature_names.copy(), self.params.copy(), self.last_diagnostics.copy())

    def _fit(self, X, y, w, pairs, params, anchor=None, initial=False):
        params = _fit_parameters(params, initial)
        started = time.perf_counter()
        alpha, rho, gamma = float(params.get('alpha', .00105)), float(params.get('rho', .5)), float(params.get('gamma', 0.))
        stability = 0. if initial else float(params.get('lambda', 1.))
        if not initial and stability <= 0:
            raise ValueError('all incremental arms require strictly positive lambda')
        old = self.predict_proba(anchor) if anchor is not None else np.empty(0)
        n_steps = int(params.get('pretrain_steps', 500) if initial else params.get('update_steps', 30))
        step_key = 'eta_start' if initial else 'eta_online'
        eta_start = float(params.get(step_key, params.get('eta', .1)))
        tolerance = float(params.get('tol', 1e-6))
        if n_steps < 1 or eta_start <= 0 or tolerance < 0:
            raise ValueError('invalid optimizer budget or step')

        def value(theta, bias):
            loss, parts = objective_from_logits(X @ theta + bias, y, w, pairs, gamma=gamma,
                stability=stability, z_anchor=anchor @ theta + bias if anchor is not None else None, p_old=old)
            parts.update(l1=alpha * rho * float(np.abs(theta).sum()),
                         l2=alpha * (1-rho)/2 * float(theta @ theta))
            return sum(parts.values()), parts

        before, before_parts = value(self.theta, self.bias)
        current, current_parts = before, before_parts
        steps, iterations, norm, stop = [], 0, 0., 'iteration_limit'
        for iteration in range(n_steps):
            iterations = iteration + 1
            _, gt, gb, _ = smooth_objective_grad(self.theta, self.bias, X, y, w, pairs,
                alpha=alpha, rho=rho, gamma=gamma, stability=stability,
                anchor=anchor, p_old=old, validate=False)
            norm = float(np.sqrt(gt @ gt + gb * gb))
            eta = eta_start
            accepted = False
            for _ in range(int(params.get('max_backtracks', 24))):
                forward = self.theta - eta * gt
                candidate = np.sign(forward) * np.maximum(np.abs(forward) - eta * alpha * rho, 0.)
                bias = self.bias - eta * gb
                movement = float(np.dot(candidate-self.theta, candidate-self.theta) + (bias-self.bias)**2)
                if movement == 0:
                    stop = 'stationary_proximal_step'
                    break
                trial, parts = value(candidate, bias)
                if np.isfinite(trial) and trial <= current - 1e-4 * movement / eta:
                    improvement = current - trial
                    self.theta, self.bias = candidate, float(bias)
                    current, current_parts = trial, parts
                    steps.append(float(eta))
                    accepted = True
                    break
                eta *= .5
            if not accepted:
                if stop != 'stationary_proximal_step':
                    stop = 'no_descent'
                break
            if improvement <= tolerance * max(1., abs(current)):
                stop = 'objective_converged'
                break
        self.params = dict(params)
        new = self.predict_proba(anchor) if anchor is not None else np.empty(0)
        self.last_diagnostics = _diagnostics(before, current, before_parts, current_parts, old, new,
                                            steps, iterations, norm, 0, started, stop)
        return self.last_diagnostics

    def update(self, X, y, w, *, pairs, anchor, params, runtime, row_ids=None, anchor_row_ids=None):
        require_remote(runtime)
        X, y, w, pairs = _design(X, y, w, pairs)
        anchor = _anchor(anchor, len(self.theta))
        if X.shape[1] != len(self.theta):
            raise ValueError('LR update feature schema mismatch')
        # LR computes D/A gradients separately; overlapping row contributions add without materializing a union.
        if row_ids is not None or anchor_row_ids is not None:
            if row_ids is None or anchor_row_ids is None or len(row_ids) != len(X) or len(anchor_row_ids) != len(anchor):
                raise ValueError('both aligned row-ID arrays required')
            lookup = {str(r): i for i, r in enumerate(row_ids)}
            for j, r in enumerate(anchor_row_ids):
                index = lookup.get(str(r))
                if index is not None and not np.array_equal(X[index], anchor[j]):
                    raise ValueError('overlapping row ID has different frozen predictors')
        return self._fit(X, y, w, pairs, params, anchor=anchor)

    def save(self, directory, *, tree_store=None):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        save_json(directory / 'model.json', {'family': 'lr', 'theta': self.theta.tolist(), 'bias': self.bias,
            'feature_names': self.feature_names, 'params': self.params, 'last_diagnostics': self.last_diagnostics})


@dataclass
class ExternalCatBoost:
    bias: float
    feature_names: list
    trees: list = field(default_factory=list)
    etas: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    last_diagnostics: dict = field(default_factory=dict)
    _tree_files: dict = field(default_factory=dict, repr=False)

    def _logits_pool(self, pool, threads):
        result = np.full(pool.num_row(), self.bias)
        for tree, eta in zip(self.trees, self.etas):
            result += eta * np.asarray(tree.predict(pool, thread_count=threads), dtype=float)
        return result

    def logits(self, X):
        from catboost import Pool
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError('frozen CB feature schema mismatch')
        # Native Pool parses/quantizes the wide matrix once, not once per old tree.
        pool = Pool(X, feature_names=self.feature_names,
                    thread_count=int(self.params.get('threads', 1)))
        return self._logits_pool(pool, int(self.params.get('threads', 1)))

    def predict_proba(self, X):
        return sigmoid(self.logits(X))

    def clone(self):
        # Native trees are immutable once accepted; only the per-member list is mutated.
        return ExternalCatBoost(self.bias, self.feature_names.copy(), self.trees.copy(), self.etas.copy(),
                                self.params.copy(), self.last_diagnostics.copy(), self._tree_files.copy())

    def _fit(self, X, y, w, pairs, params, anchor=None, initial=False, row_ids=None, anchor_row_ids=None):
        from catboost import CatBoostRegressor, Pool
        params = _fit_parameters(params, initial)
        started = time.perf_counter()
        gamma = float(params.get('gamma', 0.))
        stability = 0. if initial else float(params.get('lambda', 1.))
        if not initial and stability <= 0:
            raise ValueError('all incremental arms require strictly positive lambda')
        if initial:
            union, di, ai = X, np.arange(len(X)), np.empty(0, dtype='int64')
            old = np.empty(0)
        else:
            union, di, ai = coalesced_union(X, anchor, row_ids, anchor_row_ids)
        threads = int(params.get('threads', 1))
        prediction_pool = Pool(union, feature_names=self.feature_names, thread_count=threads)
        z = self._logits_pool(prediction_pool, threads)
        old = sigmoid(z[ai]) if len(ai) else np.empty(0)
        kwargs = dict(gamma=gamma, stability=stability, p_old=old, data_indices=di, anchor_indices=ai)
        before, gradient, before_parts = union_objective_grad(z, y, w, pairs, len(X), **kwargs)
        current, current_parts = before, before_parts
        limit = int(params.get('pretrain_trees', 100) if initial else params.get('update_trees', 3))
        step_key = 'eta_start' if initial else 'eta_online'
        eta_start = float(params.get(step_key, params.get('eta', .1)))
        tolerance = float(params.get('tol', 1e-6))
        if limit < 1 or eta_start <= 0 or tolerance < 0:
            raise ValueError('invalid tree budget or line-search step')
        steps, norm, iterations, stop = [], 0., 0, 'tree_limit'
        for step in range(limit):
            iterations = step + 1
            norm = float(np.linalg.norm(gradient))
            if norm == 0:
                stop = 'zero_gradient'; break
            tree = CatBoostRegressor(iterations=1, loss_function='RMSE', learning_rate=1., boost_from_average=False,
                depth=int(params.get('depth', 4)), l2_leaf_reg=float(params.get('l2_leaf_reg', 10.)),
                random_seed=int(params.get('seed', 42)) + len(self.trees),
                thread_count=int(params.get('threads', 1)), bootstrap_type='No',
                task_type='CPU', verbose=False, allow_writing_files=False)
            residual = -len(union) * gradient
            tree.fit(Pool(union, label=residual, feature_names=self.feature_names, thread_count=threads))
            # Unit weights: BCE weights are already in gradient.
            direction = np.asarray(tree.predict(prediction_pool, thread_count=threads), dtype=float)
            directional = float(np.dot(gradient, direction))
            if directional >= 0:
                stop = 'weak_learner_not_descent'; break
            eta, accepted = eta_start, False
            for _ in range(int(params.get('max_backtracks', 24))):
                trial_z = z + eta * direction
                trial, _, trial_parts = union_objective_grad(trial_z, y, w, pairs, len(X), **kwargs)
                if np.isfinite(trial) and trial <= current + 1e-4 * eta * directional:
                    improvement = current - trial
                    self.trees.append(tree); self.etas.append(float(eta)); steps.append(float(eta))
                    z, current, current_parts = trial_z, trial, trial_parts
                    accepted = True; break
                eta *= .5
            if not accepted:
                stop = 'no_descent'; break
            if improvement <= tolerance * max(1., abs(current)):
                stop = 'objective_converged'; break
            _, gradient, _ = union_objective_grad(z, y, w, pairs, len(X), **kwargs)
        self.params = dict(params)
        new = sigmoid(z[ai]) if len(ai) else np.empty(0)
        self.last_diagnostics = _diagnostics(before, current, before_parts, current_parts, old, new,
                                            steps, iterations, norm, len(self.trees), started, stop)
        return self.last_diagnostics

    def update(self, X, y, w, *, pairs, anchor, params, runtime, row_ids=None, anchor_row_ids=None):
        require_remote(runtime)
        X, y, w, pairs = _design(X, y, w, pairs)
        anchor = _anchor(anchor, len(self.feature_names))
        if X.shape[1] != len(self.feature_names):
            raise ValueError('CB update feature schema mismatch')
        return self._fit(X, y, w, pairs, params, anchor=anchor,
                         row_ids=row_ids, anchor_row_ids=anchor_row_ids)

    def save(self, directory, *, tree_store=None):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        store = Path(tree_store) if tree_store is not None else directory / 'native-trees'
        store.mkdir(parents=True, exist_ok=True)
        records = []
        for tree in self.trees:
            cached = self._tree_files.get(id(tree))
            if cached is not None and Path(cached['path']).parent.resolve() == store.resolve():
                target, digest = Path(cached['path']), cached['sha256']
            else:
                temporary = store / f'.tree-{uuid.uuid4().hex}.cbm'
                tree.save_model(str(temporary))
                digest = sha256(temporary)
                target = store / f'{digest}.cbm'
                if target.exists():
                    if sha256(target) != digest:
                        temporary.unlink()
                        raise ValueError('shared native tree store integrity mismatch')
                    temporary.unlink()
                else:
                    os.replace(temporary, target)
                self._tree_files[id(tree)] = {'path': str(target.resolve()), 'sha256': digest}
            records.append({'path': os.path.relpath(target, directory), 'sha256': digest})
        save_json(directory / 'model.json', {'family': 'cb_external', 'bias': self.bias, 'etas': self.etas,
            'trees': records, 'feature_names': self.feature_names, 'params': self.params,
            'last_diagnostics': self.last_diagnostics,
            'leaf_l2_semantics': 'regularized one-tree weak learner, not a global leaf-L2 objective'})


def fit_initial(family, X, y, w, *, pairs, params, runtime, feature_names=None):
    require_remote(runtime)
    X, y, w, pairs = _design(X, y, w, pairs)
    names = _names(feature_names, X.shape[1])
    prior = float(np.clip(np.dot(w, y) / w.sum(), 1e-8, 1-1e-8))
    bias = float(np.log(prior / (1-prior)))
    if family == 'lr':
        model = LogisticModel(np.zeros(X.shape[1]), bias, names)
    elif family == 'cb':
        model = ExternalCatBoost(bias, names)
    else:
        raise ValueError(f'unknown Stage4 family: {family}')
    model._fit(X, y, w, pairs, params, initial=True)
    return model


def load_model(directory):
    directory = Path(directory)
    state = json.loads((directory / 'model.json').read_text(encoding='utf-8'))
    family = state.pop('family')
    if family == 'lr':
        state['theta'] = np.asarray(state['theta'], dtype='float64')
        return LogisticModel(**state)
    if family != 'cb_external':
        raise ValueError('unknown persisted Stage4 model family')
    from catboost import CatBoostRegressor
    trees, cache = [], {}
    records = state.pop('trees')
    if len(records) != len(state['etas']):
        raise ValueError('native tree/eta manifest cardinality mismatch')
    for record in records:
        path = (directory / record['path']).resolve()
        if sha256(path) != record['sha256']:
            raise ValueError('native tree checkpoint integrity mismatch')
        tree = CatBoostRegressor(); tree.load_model(str(path)); trees.append(tree)
        cache[id(tree)] = {'path': str(path), 'sha256': record['sha256']}
    state.pop('leaf_l2_semantics')
    return ExternalCatBoost(trees=trees, _tree_files=cache, **state)
