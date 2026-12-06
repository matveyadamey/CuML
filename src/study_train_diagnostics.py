"""Remote-only learned diagnostics; never consume validation/test labels.

This produces actual fitted-detector flags, bounded train-day MI null/lead-lag/
drift estimates, and ticker/horizon SHAP aggregates for report consumers.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .anomalies import AnomalyDetectors
from .data import target_column
from .study import load_selection, mature_train, object_hash, require_remote, row_ids, save_json
from .study_features import binned_mi, diagnostic_sample, fit_transformer, generate, permute_day_blocks
from .study_models import fit_event, training_weights


def diagnostics(config, data_path, output, *, _reserved=False):
    require_remote(config.get('runtime', {}))
    root = Path(output)
    if not _reserved:
        root.mkdir(parents=True, exist_ok=False)
    save_json(root / 'lifecycle.json', {'status': 'running', 'phase': 'train-diagnostics', 'training_performed': False})
    try:
        # Filter train only at Arrow scan, not post-load validation removal.
        frame = load_selection(Path(data_path), selection_end='2023-01-01')
        for horizon in config.get('horizons', ['1d', '1w']):
            destination = root / horizon
            destination.mkdir()
            train = mature_train(frame, horizon, '2023-01-01')
            params = {'runtime': config['runtime'], 'cutoff': '2023-01-01', 'threads': config.get('threads', 4),
                      'events_path': str(destination / 'fit-events.jsonl'), 'seed': 42}
            detectors = fit_event(params, 'train-anomaly-detectors', lambda: AnomalyDetectors(seed=42, n_jobs=config.get('threads', 4)).fit(train))
            flags = detectors.flags(train)
            flags.insert(0, 'row_id', row_ids(train))
            flags.to_csv(destination / 'anomaly-flags.csv', index=False)
            spec = {**config.get('features', {}), 'selection': 'all', 'cutoff': '2023-01-01',
                    'runtime': config['runtime'], 'events_path': params['events_path']}
            state = fit_transformer(train, spec, horizon, context=frame)
            state.save(destination / 'features.json')
            transformed = state.transform(frame).loc[train.index]
            sample = diagnostic_sample(train, spec)
            sample_x = transformed.loc[sample.index]
            # Train-only fixed quantile bins; diagnostics are not input features.
            codes = np.asarray([np.searchsorted(np.unique(np.quantile(sample_x[c], np.linspace(0, 1, 9)[1:-1])), sample_x[c], side='right')
                                for c in sample_x], dtype=np.int16).T
            y = sample[target_column(horizon)].to_numpy(int)
            relevance = binned_mi(codes, y)
            nulls = [binned_mi(codes, permute_day_blocks(sample, horizon, 43 + i)).tolist() for i in range(100)]
            lead_lag = {}
            for lag in (-4, -2, -1, 0, 1, 2, 4):
                # Shift the FULL causal train chronology before day sampling.
                shifted = transformed.groupby(train.ticker, sort=False).shift(lag).loc[sample.index]
                valid = shifted.notna().all(axis=1)
                local = shifted.loc[valid]
                local_codes = np.asarray([np.searchsorted(np.unique(np.quantile(sample_x[c], np.linspace(0, 1, 9)[1:-1])), local[c], side='right')
                                          for c in local], dtype=np.int16).T
                lead_lag[str(lag)] = {'rows': len(local), 'mi': dict(zip(local, binned_mi(local_codes, y[valid.to_numpy()]).tolist()))}
            drift = {}
            for year, block in sample.groupby(sample.begin.dt.year):
                positions = sample.index.get_indexer(block.index)
                drift[str(year)] = {'rows': len(block), 'mi': dict(zip(sample_x, binned_mi(codes[positions], y[positions]).tolist()))}
            save_json(destination / 'mi.json', {'estimator': 'train-only8quantile-bin plug-in MI nats',
                'sample_days': sample.begin.dt.normalize().nunique(), 'sample_rows': len(sample),
                'sample_id_sha256': object_hash(row_ids(sample)), 'relevance': dict(zip(sample_x, relevance.tolist())),
                'null_scores': nulls, 'null_scheme': 'whole ticker-day vectors stratified by size',
                'lead_lag': lead_lag, 'lead_warning': 'negative lag intentionally probes future train-only predictors; never fed to a fitted model', 'drift': drift})
            from catboost import CatBoostClassifier, Pool
            import shap
            estimator = fit_event(params, 'shap-train-diagnostic', lambda: CatBoostClassifier(iterations=300, depth=6, learning_rate=.05,
                random_seed=42, thread_count=config.get('threads', 4), verbose=False, allow_writing_files=False).fit(
                Pool(sample_x, y, weight=training_weights(sample, horizon, params))))
            values = np.asarray(shap.TreeExplainer(estimator).shap_values(sample_x))
            if values.shape != sample_x.shape:
                raise ValueError('unexpected binary SHAP diagnostic shape')
            by_ticker = {}
            for ticker, group in sample.groupby('ticker', sort=True):
                positions = sample.index.get_indexer(group.index)
                by_ticker[str(ticker)] = {'rows': len(group), 'mean_abs_shap': dict(zip(sample_x, np.abs(values[positions]).mean(axis=0).tolist()))}
            save_json(destination / 'shap.json', {'horizon': horizon, 'cutoff': '2023-01-01', 'sample_rows': len(sample),
                                                'fit_rows': len(sample), 'seed': 42, 'by_ticker': by_ticker})
        from .study import fit_journal_summary
        save_json(root / 'lifecycle.json', {'status': 'completed', 'phase': 'train-diagnostics', **fit_journal_summary(root)})
        return root
    except Exception as error:
        from .study import fit_journal_summary
        save_json(root / 'lifecycle.json', {'status': 'failed', 'phase': 'train-diagnostics', 'error': repr(error), **fit_journal_summary(root)})
        raise
