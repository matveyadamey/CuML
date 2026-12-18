"""Normalized BCE + neighbour-logit TS + anchor-probability UPD derivatives."""
import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype='float64')
    result = np.empty_like(z)
    positive = z >= 0
    result[positive] = 1. / (1. + np.exp(-z[positive]))
    e = np.exp(z[~positive])
    result[~positive] = e / (1. + e)
    return result


def _data(y, w, pairs, n):
    y, w = np.asarray(y, dtype='float64'), np.asarray(w, dtype='float64')
    pairs = np.asarray(pairs, dtype='int64').reshape(-1, 2)
    if y.shape != (n,) or w.shape != (n,) or n == 0:
        raise ValueError('objective requires aligned nonempty labels and weights')
    if not np.isin(y, [0., 1.]).all() or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('binary labels and positive finite weights required')
    if pairs.size and (pairs.min() < 0 or pairs.max() >= n or np.any(pairs[:, 0] == pairs[:, 1])):
        raise ValueError('TS pairs must reference distinct current-data positions')
    return y, w, pairs


def components(z, y, w, pairs, gamma):
    z = np.asarray(z, dtype='float64')
    y, w, pairs = _data(y, w, pairs, len(z))
    if not np.isfinite(gamma) or gamma < 0 or not np.isfinite(z).all():
        raise ValueError('nonnegative TS coefficient and finite logits required')
    bce = float(np.dot(w, np.logaddexp(0., z) - y * z) / w.sum())
    ts = float(gamma * np.mean((z[pairs[:, 1]] - z[pairs[:, 0]]) ** 2)) if len(pairs) else 0.
    return {'bce': bce, 'ts': ts, 'upd': 0.}


def union_objective_grad(z, y, w, pairs, n_data, *, gamma, stability, p_old=None,
                         data_indices=None, anchor_indices=None):
    """Union gradient; explicit indices coalesce row-ID overlaps in D and A.

    Defaults support the disjoint [D; A] layout. TS pairs remain positions in D,
    never union indices, and are mapped exactly once. BCE weights are applied here
    and MUST NOT be reapplied as CatBoost tree-fit weights.
    """
    z = np.asarray(z, dtype='float64')
    y, w, pairs = _data(y, w, pairs, n_data)
    if not np.isfinite(gamma) or not np.isfinite(stability) or gamma < 0 or stability < 0 or not np.isfinite(z).all():
        raise ValueError('finite logits and nonnegative penalties required')
    di = np.arange(n_data) if data_indices is None else np.asarray(data_indices, dtype='int64')
    if di.shape != (n_data,) or (di < 0).any() or (di >= len(z)).any():
        raise ValueError('invalid data-to-union indices')
    ai = np.arange(n_data, len(z)) if anchor_indices is None else np.asarray(anchor_indices, dtype='int64')
    if ai.ndim != 1 or (ai < 0).any() or (ai >= len(z)).any():
        raise ValueError('invalid anchor-to-union indices')
    zd = z[di]
    parts = components(zd, y, w, pairs, gamma)
    gradient = np.zeros_like(z)
    np.add.at(gradient, di, w * (sigmoid(zd) - y) / w.sum())
    if len(pairs):
        delta = 2 * gamma * (zd[pairs[:, 1]] - zd[pairs[:, 0]]) / len(pairs)
        np.add.at(gradient, di[pairs[:, 0]], -delta)
        np.add.at(gradient, di[pairs[:, 1]], delta)
    if stability:
        old = np.asarray(p_old, dtype='float64')
        if not len(ai) or old.shape != (len(ai),) or not np.isfinite(old).all() or ((old < 0) | (old > 1)).any():
            raise ValueError('UPD needs a nonempty aligned frozen old-anchor probability vector')
        probability = sigmoid(z[ai])
        difference = probability - old
        parts['upd'] = float(stability * np.mean(difference ** 2))
        np.add.at(gradient, ai, 2 * stability * difference * probability * (1 - probability) / len(ai))
    return sum(parts.values()), gradient, parts


def objective_from_logits(z, y, w, pairs, *, gamma, stability=0., z_anchor=None, p_old=None):
    """Scalar line-search objective: never copy or revalidate a design matrix."""
    parts = components(z, y, w, pairs, gamma)
    if not np.isfinite(stability) or stability < 0:
        raise ValueError('finite nonnegative stability required')
    if stability:
        probability = sigmoid(z_anchor)
        if p_old is None or probability.shape != np.shape(p_old) or not len(probability):
            raise ValueError('UPD needs aligned old anchor probabilities')
        parts['upd'] = float(stability * np.mean((probability - p_old) ** 2))
    return sum(parts.values()), parts


def smooth_objective_grad(theta, b, X, y, w, pairs, *, alpha, rho, gamma,
                          stability=0., anchor=None, p_old=None, validate=True):
    """Full objective, smooth gradient; L1 is handled by the proximal step.

    Public calls validate inputs. Fitting validates once before iterations and
    calls validate=False: no X/A copies and no repeated finite-design scans.
    """
    theta = np.asarray(theta, dtype='float64')
    X = np.asarray(X, dtype='float64')
    if X.ndim != 2 or theta.shape != (X.shape[1],):
        raise ValueError('aligned design and coefficients required')
    if validate and not np.isfinite(X).all():
        raise ValueError('finite design required')
    y, w, pairs = _data(y, w, pairs, len(X))
    if not np.isfinite(alpha) or not np.isfinite(rho) or alpha < 0 or not 0 <= rho <= 1:
        raise ValueError('invalid Elastic Net coefficients')
    z = X @ theta + b
    loss, parts = objective_from_logits(z, y, w, pairs, gamma=gamma)
    gz = w * (sigmoid(z) - y) / w.sum()
    if len(pairs):
        delta = 2 * gamma * (z[pairs[:, 1]] - z[pairs[:, 0]]) / len(pairs)
        np.add.at(gz, pairs[:, 0], -delta)
        np.add.at(gz, pairs[:, 1], delta)
    gradient = X.T @ gz
    gb = float(gz.sum())
    if stability:
        anchor = np.asarray(anchor, dtype='float64')
        if anchor.ndim != 2 or anchor.shape[1] != X.shape[1]:
            raise ValueError('anchor schema differs from frozen design')
        if validate and not np.isfinite(anchor).all():
            raise ValueError('finite anchor required')
        probability = sigmoid(anchor @ theta + b)
        old = np.asarray(p_old, dtype='float64')
        if old.shape != probability.shape or not len(old):
            raise ValueError('UPD needs aligned old probabilities')
        difference = probability - old
        parts['upd'] = float(stability * np.mean(difference ** 2))
        ga = 2 * stability * difference * probability * (1 - probability) / len(anchor)
        gradient += anchor.T @ ga
        gb += float(ga.sum())
    parts.update(l2=alpha * (1 - rho) / 2 * float(theta @ theta),
                 l1=alpha * rho * float(np.abs(theta).sum()))
    gradient += alpha * (1 - rho) * theta
    return sum(parts.values()), gradient, gb, parts


def coalesced_union(X, anchor, row_ids=None, anchor_row_ids=None):
    """Retain one design row per stable row ID; labels and anchor penalties add."""
    X, anchor = np.asarray(X, dtype='float64'), np.asarray(anchor, dtype='float64')
    if row_ids is None and anchor_row_ids is None:
        return np.concatenate([X, anchor]), np.arange(len(X)), np.arange(len(X), len(X) + len(anchor))
    if row_ids is None or anchor_row_ids is None or len(row_ids) != len(X) or len(anchor_row_ids) != len(anchor):
        raise ValueError('both aligned row-ID arrays are required for coalescing')
    if len(set(row_ids)) != len(row_ids) or len(set(anchor_row_ids)) != len(anchor_row_ids):
        raise ValueError('duplicate IDs inside data or anchor')
    lookup = {str(r): i for i, r in enumerate(row_ids)}
    additions, ai = [], []
    for r, value in zip(anchor_row_ids, anchor):
        key = str(r)
        if key in lookup:
            index = lookup[key]
            if not np.array_equal(X[index], value):
                raise ValueError(f'overlapping row ID has different frozen predictors: {key}')
        else:
            index = len(X) + len(additions)
            lookup[key] = index
            additions.append(value)
        ai.append(index)
    union = np.concatenate([X, np.asarray(additions).reshape(-1, X.shape[1])]) if additions else X
    return union, np.arange(len(X)), np.asarray(ai, dtype='int64')
