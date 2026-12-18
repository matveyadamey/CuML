"""Score final probabilities and estimate paired AUC uncertainty by calendar month."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import metrics, stacking
from .report import _jsonable


def rank_bootstrap(y, p, month):
    """Count correctly ranked positive/negative pairs by month, including half ties."""
    labels, block = np.unique(month, return_inverse=True)
    n = len(labels)
    ranks, index = np.unique(p, return_inverse=True)
    cells = index.reshape(-1) * n + block.reshape(-1)
    size = n * len(ranks)
    pos = np.bincount(cells[y == 1], minlength=size).reshape(-1, n).astype(float)
    neg = np.bincount(cells[y == 0], minlength=size).reshape(-1, n).astype(float)
    wins = pos.T @ (np.cumsum(neg, axis=0) - .5 * neg)
    pairs = np.outer(pos.sum(axis=0), neg.sum(axis=0))
    if n < 2 or not pairs.sum() or abs(wins.sum() / pairs.sum() - roc_auc_score(y, p)) > 1e-12:
        raise ValueError('calendar blocks do not reproduce the pooled ROC-AUC')
    # The same seed and ordered months give matching draws for plain and PM.
    counts = np.random.default_rng(42).multinomial(n, [1/n] * n, size=1000)
    correct = ((counts @ wins) * counts).sum(axis=1)
    total = ((counts @ pairs) * counts).sum(axis=1)
    draws = np.divide(correct, total, out=np.full(len(counts), np.nan), where=total > 0)
    return draws, {
        'method': 'paired calendar-month bootstrap of unweighted pooled ROC-AUC',
        'seed': 42, 'n_bootstrap': len(counts), 'n_success': int(np.isfinite(draws).sum()),
        'ci95': np.nanpercentile(draws, [2.5, 97.5]).tolist(), 'blocks': labels.tolist(),
        'pair_wins': wins.tolist(), 'pair_count': pairs.tolist(),
    }


def calculate(frame, arm, split, cutoff, policy):
    """Read only eligible labels, keeping missing and pending observations in coverage."""
    horizon = arm[:2]
    valid = (frame.target.isin([0, 1]) & frame.target_known_at.lt(pd.Timestamp(cutoff))
             & frame.target_status.eq('OK'))
    if not valid.eq(frame.eligible).all() or not frame.p_final.between(0, 1).all():
        raise ValueError(f'{arm}: invalid eligibility or probabilities')
    scored = frame.loc[valid]
    if not scored.target_known_at.gt(scored.observation_time).all() or scored.target.nunique() != 2:
        raise ValueError(f'{arm}: invalid label timing or single-class period')
    y = scored.target.to_numpy(int)
    p = scored.p_final.to_numpy(float)
    if not np.array_equal(y, (scored.exit_price > scored.entry_price).to_numpy(int)):
        raise ValueError(f'{arm}: label and price movement disagree')
    rules = {k: v for k, v in policy.items() if k != 'costs_bps'}
    result = metrics.evaluate(frame, horizon=horizon, cutoff=cutoff, policy=rules, n_bootstrap=0)
    if result['n_rows'] != len(scored) or abs(result['roc_auc'] - stacking._auc(y, p)) > 1e-12:
        raise ValueError(f'{arm}: inconsistent scored population')
    long = p >= rules['threshold']
    short = (1 - p >= rules['threshold']) & rules['allow_short']
    result['directions'] = {
        'up': int((p >= .5).sum()), 'down': int((p < .5).sum()), 'exact_half': int((p == .5).sum()),
        'long': int(long.sum()), 'short': int(short.sum()), 'flat': int((~(long | short)).sum()),
    }
    result['probability'] = {
        'minimum': p.min(), 'maximum': p.max(), 'std': p.std(), 'distinct': len(np.unique(p)),
        'mean': p.mean(), 'positive_rate': y.mean(),
    }
    result['total_predictions'] = len(frame)
    result['first_observation'] = frame.observation_time.min().isoformat()
    result['last_observation'] = frame.observation_time.max().isoformat()
    result['max_scored_known_at'] = scored.target_known_at.max().isoformat()
    months = scored.observation_time.dt.to_period('M').astype(str).to_numpy()
    draws, result['uncertainty'] = rank_bootstrap(y, p, months)
    if split == 'validation':
        scores = [item['classification']['roc_auc'] for _, item in sorted(result['slices']['fold'].items())]
        if len(scores) != 4 or any(value is None for value in scores):
            raise ValueError('four two-class validation blocks are required')
        result['fold_auc'] = scores
        result['mean_fold_roc_auc'] = float(np.mean(scores))
    return _jsonable(result), draws


def paired_comparisons(scores, draws):
    """PM minus plain on the very same scored rows and calendar partitions."""
    result = {}
    for arm, plain in scores.items():
        if arm.endswith('__short'):
            continue
        name = arm + '__short'
        pm = scores[name]
        if (plain['cohort']['row_id_sha256'] != pm['cohort']['row_id_sha256'] or
                plain['uncertainty']['blocks'] != pm['uncertainty']['blocks']):
            raise ValueError(f'{arm}: cannot pair different observations or months')
        delta = draws[name] - draws[arm]
        left = plain['economics']['5+5bps']['cem']
        right = pm['economics']['5+5bps']['cem']
        result[arm] = {
            'plain': arm, 'pm': name, 'delta_pooled_auc': pm['roc_auc'] - plain['roc_auc'],
            'ci95_delta_pooled_auc': np.nanpercentile(delta, [2.5, 97.5]).tolist(),
            'paired_month_draws': int(np.isfinite(delta).sum()),
            'delta_cem_5_5': None if left is None or right is None else right - left,
        }
    return result
