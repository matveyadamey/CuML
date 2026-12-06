"""Pure diagnostics over saved prediction artifacts; never fits or predicts."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .metrics import compute_metrics
from .profit import evaluate_profit, utc
from .study_report import average_precision, eligible_prediction_rows


def _eligible_rows(frame: pd.DataFrame) -> pd.DataFrame:
    selected = eligible_prediction_rows(frame)
    for column in ('begin', 'observation_time', 'target_known_at'):
        selected[column] = utc(selected[column])
    if selected[['begin', 'observation_time', 'target_known_at']].isna().any().any():
        raise ValueError('prediction timestamps must be valid')
    if (selected['target_known_at'] <= selected['observation_time']).any():
        raise ValueError('eligible targets must mature after observation_time')
    prices = selected[['entry_price', 'exit_price']].apply(
        pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError('eligible prices must be finite and positive')
    selected['entry_price'] = prices[:, 0]
    selected['exit_price'] = prices[:, 1]
    return selected.reset_index(drop=True)


def _quality(frame: pd.DataFrame) -> dict:
    y = frame['target'].to_numpy(dtype=int)
    p = frame['p_up'].to_numpy(dtype=float)
    return {'count': len(frame), **compute_metrics(y, p),
            'average_precision': average_precision(y, p)}


def _group_slices(frame: pd.DataFrame, column: str) -> list[dict]:
    rows = []
    for value, group in frame.groupby(column, dropna=False, sort=True):
        rows.append({column: None if pd.isna(value) else value, **_quality(group)})
    return rows


def _day_block_bootstrap(frame: pd.DataFrame, reference: pd.DataFrame, seed: int,
                         replicates: int) -> dict:
    if replicates < 0:
        raise ValueError('bootstrap_replicates must be nonnegative')
    days = frame['observation_time'].dt.tz_convert('Europe/Moscow').dt.normalize()
    unique_days = days.drop_duplicates().to_numpy()
    groups = {day: np.flatnonzero(days.to_numpy() == day) for day in unique_days}
    y = frame['target'].to_numpy(dtype=int)
    candidate_p = frame['p_up'].to_numpy(dtype=float)
    reference_p = reference['p_up'].to_numpy(dtype=float)
    observed_delta = None
    if np.unique(y).size == 2:
        observed_delta = float(roc_auc_score(y, candidate_p) - roc_auc_score(y, reference_p))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(replicates):
        sampled_days = rng.choice(unique_days, size=len(unique_days), replace=True)
        indices = np.concatenate([groups[day] for day in sampled_days])
        if np.unique(y[indices]).size != 2:
            continue
        deltas.append(float(roc_auc_score(y[indices], candidate_p[indices])
                            - roc_auc_score(y[indices], reference_p[indices])))
    ci = None if not deltas else {'lower': float(np.quantile(deltas, .025)),
                                  'upper': float(np.quantile(deltas, .975))}
    return {'resampled_unit': 'calendar_day', 'observed_auc_delta': observed_delta,
            'requested_replicates': replicates, 'defined_replicates': len(deltas),
            'undefined_replicates': replicates - len(deltas), 'ci95': ci}


def _aligned_artifact(frame: pd.DataFrame, artifact: pd.DataFrame, label: str) -> pd.DataFrame:
    if not isinstance(artifact, pd.DataFrame) or 'row_id' not in artifact:
        raise ValueError(f'{label} must contain row_id')
    ids = artifact['row_id']
    if ids.isna().any() or ids.duplicated().any() or set(ids.astype(str)) != set(frame.row_id.astype(str)):
        raise ValueError(f'{label} row_id values must exactly match eligible predictions')
    aligned = artifact.assign(row_id=ids.astype(str)).set_index('row_id').loc[frame.row_id.astype(str)]
    return aligned.reset_index()


def _anomaly_comparison(frame: pd.DataFrame, anomaly_flags: pd.DataFrame | None) -> dict:
    if anomaly_flags is None:
        return {'status': 'not_available'}
    aligned = _aligned_artifact(frame, anomaly_flags, 'anomaly_flags')
    required = {'statistical', 'isolation_forest'}
    if not required.issubset(aligned.columns):
        raise ValueError('anomaly_flags require statistical and isolation_forest columns')
    for column in required:
        if aligned[column].isna().any() or not pd.api.types.is_bool_dtype(aligned[column]):
            raise ValueError(f'anomaly flag {column} must contain booleans')
    statistical = aligned['statistical'].to_numpy(dtype=bool)
    isolation = aligned['isolation_forest'].to_numpy(dtype=bool)
    union = statistical | isolation
    intersection = statistical & isolation
    selected = frame.copy()
    quality = {}
    for label, mask in [('flagged', union), ('normal', ~union)]:
        quality[label] = _quality(selected.loc[mask]) if mask.any() else {
            'count': 0, 'roc_auc': None, 'brier': None, 'log_loss': None, 'average_precision': None}
    return {'status': 'available', 'count': len(frame),
            'statistical_count': int(statistical.sum()),
            'isolation_forest_count': int(isolation.sum()),
            'intersection_count': int(intersection.sum()), 'union_count': int(union.sum()),
            'flagged_vs_normal': quality}


def build_prediction_diagnostics(predictions: pd.DataFrame, *, reference: pd.DataFrame | None = None,
                                 metadata: pd.DataFrame | None = None,
                                 anomaly_flags: pd.DataFrame | None = None, seed: int = 42,
                                 bootstrap_replicates: int = 1000) -> dict:
    """Summarize observed predictions, uncertainty, maturity, metadata and actual flags."""
    frame = _eligible_rows(predictions)
    y = frame['target'].to_numpy(dtype=int)
    p = frame['p_up'].to_numpy(dtype=float)
    confidence = np.maximum(p, 1 - p)
    correct = ((p >= .5) == y)
    absolute_return = frame.exit_price.to_numpy(dtype=float) / frame.entry_price.to_numpy(dtype=float) - 1
    thresholds = {}
    for threshold in (.5, .55, .6, .65, .7):
        selected = confidence >= threshold
        thresholds[f'{threshold:.2f}'] = {
            'count': int(selected.sum()), 'coverage': float(selected.mean()),
            'directional_accuracy': float(correct[selected].mean()) if selected.any() else None,
            'mean_absolute_price_return': float(np.abs(absolute_return[selected]).mean()) if selected.any() else None,
        }
    bins = []
    edges = np.linspace(.5, 1, 11)
    for low, high in zip(edges[:-1], edges[1:]):
        selected = (confidence >= low) & ((confidence < high) if high < 1 else (confidence <= high))
        bins.append({'lower': float(low), 'upper': float(high), 'count': int(selected.sum()),
                     'coverage': float(selected.mean()),
                     'directional_accuracy': float(correct[selected].mean()) if selected.any() else None,
                     'mean_absolute_price_return': float(np.abs(absolute_return[selected]).mean()) if selected.any() else None})
    calibrated = compute_metrics(y, p)
    reliability = []
    probability_edges = np.linspace(0, 1, 11)
    for low, high in zip(probability_edges[:-1], probability_edges[1:]):
        selected = (p >= low) & ((p < high) if high < 1 else (p <= high))
        reliability.append({'lower': float(low), 'upper': float(high), 'count': int(selected.sum()),
                            'mean_predicted_probability': float(p[selected].mean()) if selected.any() else None,
                            'observed_positive_rate': float(y[selected].mean()) if selected.any() else None})

    reference_result = {'status': 'not_available'}
    if reference is not None:
        reference_rows = _eligible_rows(reference)
        if set(reference_rows.row_id.astype(str)) != set(frame.row_id.astype(str)):
            raise ValueError('reference row_id values must exactly match eligible predictions')
        reference_rows = reference_rows.set_index(reference_rows.row_id.astype(str)).loc[
            frame.row_id.astype(str)].reset_index(drop=True)
        if not np.array_equal(reference_rows.target.to_numpy(dtype=int), y):
            raise ValueError('reference targets differ for the same row_id values')
        reference_result = {'status': 'available', **_day_block_bootstrap(
            frame, reference_rows, seed, bootstrap_replicates)}

    local_observation = frame['observation_time'].dt.tz_convert('Europe/Moscow')
    slices = {'ticker': _group_slices(frame, 'ticker'),
              'year': _group_slices(frame.assign(year=local_observation.dt.year), 'year')}
    metadata_slices = {'liquidity': {'status': 'not_available'},
                       'share_class': {'status': 'not_available'},
                       'market_period': {'status': 'not_available'}}
    if metadata is not None:
        aligned = _aligned_artifact(frame, metadata, 'metadata')
        for column in metadata_slices:
            if column in aligned:
                scoped = frame.copy()
                scoped[column] = aligned[column].to_numpy()
                metadata_slices[column] = {'status': 'available', 'groups': _group_slices(scoped, column)}

    trades, profit = evaluate_profit(frame, {})
    event_profit = trades.groupby('exit_time', sort=True)['profit'].sum()
    cumulative = event_profit.cumsum()
    matured_profit = [{'known_at': timestamp.isoformat(),
                       'newly_known_gross_profit': float(event_profit.loc[timestamp]),
                       'cumulative_gross_profit': float(cumulative.loc[timestamp])}
                      for timestamp in event_profit.index]
    return {
        'rows': len(frame), 'evaluated_row_ids': sorted(frame.row_id.astype(str).tolist()),
        'probability_quality': {'brier': calibrated['brier'], 'log_loss': calibrated['log_loss'],
                                'roc_auc': calibrated['roc_auc'], 'average_precision': average_precision(y, p)},
        'reliability_curve': reliability, 'confidence_thresholds': thresholds, 'confidence_bins': bins,
        'reference_comparison': reference_result, 'ticker_slices': slices['ticker'],
        'year_slices': slices['year'], 'metadata_slices': metadata_slices,
        'anomalies': _anomaly_comparison(frame, anomaly_flags),
        'maturity_policy': 'target_known_at', 'matured_profit_curve': matured_profit,
        'matured_profit_policy': {'threshold': .6, 'max_shares': 100, 'sizing': 'confidence',
                                  'allow_short': True, 'commission_bps': 0, 'slippage_bps': 0},
        'gross_profit_total': profit['cumulative_profit'],
    }
